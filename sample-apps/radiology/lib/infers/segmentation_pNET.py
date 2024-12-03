# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Callable, Sequence

from monai.inferers import Inferer, SlidingWindowInferer
from monai.transforms import (
    Activationsd,
    AsDiscreted,
    EnsureChannelFirstd,
    EnsureTyped,
    KeepLargestConnectedComponentd,
    LoadImaged,
    Orientationd,
    ScaleIntensityd,
    ScaleIntensityRanged,
    Spacingd,
)

from monailabel.interfaces.tasks.infer_v2 import InferType
from monailabel.tasks.infer.basic_infer import BasicInferTask
from monailabel.transform.post import Restored

import copy
import logging
import os
import time
from abc import abstractmethod
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from monai.data import decollate_batch
from monai.inferers import Inferer, SimpleInferer, SlidingWindowInferer
from monai.utils import deprecated

from monailabel.interfaces.exception import MONAILabelError, MONAILabelException
from monailabel.interfaces.tasks.infer_v2 import InferTask, InferType
from monailabel.interfaces.utils.transform import dump_data, run_transforms
from monailabel.transform.cache import CacheTransformDatad
from monailabel.transform.writer import ClassificationWriter, DetectionWriter, Writer
from monailabel.utils.others.generic import device_list, device_map, name_to_device, strtobool
from monailabel.tasks.infer.basic_infer import CallBackTypes
import torch.nn.functional as F
import numpy as np
logger = logging.getLogger(__name__)

from monai.transforms import (
    Activations,
    EnsureChannelFirst,
    AsDiscrete,
    Compose,
    LoadImage,
    RandRotate90,
    ScaleIntensity,
    KeepLargestConnectedComponent
)

class SegmentationPNET(BasicInferTask):
    """
    This provides Inference Engine for pre-trained spleen segmentation (UNet) model over MSD Dataset.
    """

    def __init__(
        self,
        path,
        network=None,
        target_spacing=(1.0, 1.0, 1.0),
        type=InferType.SEGMENTATION,
        labels=None,
        dimension=3,
        description="A pre-trained model for volumetric (3D) segmentation of the spleen from CT image",
        skip_writer=True,
        **kwargs,
    ):
        super().__init__(
            path=path,
            network=network,
            type=type,
            labels=labels,
            dimension=dimension,
            description=description,
            load_strict=False,
            **kwargs,
        )
        self.target_spacing = target_spacing

        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])


    def pre_transforms(self, data=None) -> Sequence[Callable]:
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        return [
            LoadImaged(keys="image"),
            EnsureTyped(keys="image", device=data.get("device") if data else None),
            EnsureChannelFirstd(keys="image"),
            Orientationd(keys="image", axcodes="RAS"),
            Spacingd(keys="image", pixdim=self.target_spacing, allow_missing_keys=True),
            ScaleIntensityRanged(keys="image", a_min=-75, a_max=175, b_min=0.0, b_max=1.0, clip=True),
            # ScaleIntensityd(keys="image", minv=-1.0, maxv=1.0),
            # RandSpatialCrop(
            #             output_size=(self.roi_size[0], self.roi_size[1], self.Z_size), 
            #             crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
            #             slice_dict=None, 
            #         ),
            # RandSpatialCrop((self.roi_size[0], self.roi_size[1], 1), random_size=False),
        ]

    def inferer(self, data=None) -> Inferer:
        # return SlidingWindowInferer(
        #     roi_size=[160, 160, 160],
        #     sw_batch_size=1,
        #     overlap=0.25,
        # )
        b, c, orih, oriw, s = data.shape
        h, w = self.roi_size[0], self.roi_size[1]
        self.network.eval()

        data = F.interpolate(data, size=(h, w, s), mode="trilinear", align_corners=False)
        pred: torch.Tensor = torch.zeros_like(data)

        for i in range(0, s, 32-2-2):
            start = min(i, s-32) #max(0, i - 2)
            end = start+32 #min(i+32, s)
            
            
            input_slice = data[:, :, :, :, start:end]
            
            input_slice = input_slice.reshape(b * input_slice.shape[-1], c, h, w)
            
            # Forward pass
            val_outputs, _ = self.network(input_slice, test=True) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
            val_outputs_main = self.post_trans(val_outputs["main"])
            val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])

            ## 1 is pNET, 2 is pancreas
            val_outputs_main = torch.where((val_outputs_main==0)&(val_outputs_pancreas>0), 2., val_outputs_main)
            
            val_outputs_main = val_outputs_main.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
            
            # Update prediction
            if start==0:
                pred[..., start:start+30] = val_outputs_main[..., :32-2]  ## discard the end 2 slices
            elif end==s:
                pred[..., start+2:start+32] = val_outputs_main[..., 2:]  ## discard the leading 2 slices
            else:
                pred[..., start+2:start+30] = val_outputs_main[..., 2: 32-2]     ## discard both leading and end 2 slices

        pred = F.interpolate(pred, size=(orih, oriw, s), mode="trilinear", align_corners=False)
        
        pred = pred[0]

        ## reshape from [b*d, c, 512, 512] to [c, 512, 512, d]
        image_np =  (pred.detach().cpu().numpy()).astype(np.int32)
        # import itk
        # image_np = itk.Image[itk.RGBPixel[itk.UC], int].New(image_np)

        return image_np


    def inverse_transforms(self, data=None):
        return []

    def post_transforms(self, data=None) -> Sequence[Callable]:
        return []
        # return [
        #     EnsureTyped(keys="pred", device=data.get("device") if data else None),
        #     Activationsd(keys="pred", softmax=True),
        #     AsDiscreted(keys="pred", argmax=True),
        #     # KeepLargestConnectedComponentd(keys="pred"),
        #     # Restored(keys="pred", ref_image="image"),
        # ]
    

    def run_inferer(self, data: Dict[str, Any], convert_to_batch=True, device="cuda"):
        """
        Run Inferer over pre-processed Data.  Derive this logic to customize the normal behavior.
        In some cases, you want to implement your own for running chained inferers over pre-processed data

        :param data: pre-processed data
        :param convert_to_batch: convert input to batched input
        :param device: device type run load the model and run inferer
        :return: updated data with output_key stored that will be used for post-processing
        """

        # inferer = self.inferer(data)
        # logger.info(f"Inferer:: {device} => {inferer.__class__.__name__} => {inferer.__dict__}")

        self.network = self._get_network(device, data)
        if self.network:
            inputs = data[self.input_key]
            inputs = inputs if torch.is_tensor(inputs) else torch.from_numpy(inputs)
            inputs = inputs[None] if convert_to_batch else inputs
            inputs = inputs.to(torch.device(device))

            with torch.no_grad():
                # need to be without batch dim
                print(f"[lib.infers.SegmentationPNET] shape of input: {inputs.shape} {type(inputs)}")
                outputs = self.inferer(data=inputs)

            if device.startswith("cuda"):
                torch.cuda.empty_cache()

            # if convert_to_batch:
            #     if isinstance(outputs, dict):
            #         outputs_d = decollate_batch(outputs)
            #         outputs = outputs_d[0]
            #     else:
            #         outputs = outputs[0]

            data[self.output_label_key] = outputs
        else:
            # consider them as callable transforms
            pass #data = run_transforms(data, inferer, log_prefix="INF", log_name="Inferer")
        return data
    

    def __call__(
        self, request, callbacks: Union[Dict[CallBackTypes, Any], None] = None
    ) -> Tuple[Union[str, None], Dict]:
        """
        It provides basic implementation to run the following in order
            - Run Pre Transforms
            - Run Inferer
            - Run Invert Transforms
            - Run Post Transforms
            - Run Writer to save the label mask and result params

        You can provide callbacks which can be useful while writing pipelines to consume intermediate outputs
        Callback function should consume data and return data (modified/updated) e.g. `def my_cb(data): return data`

        Returns: Label (File Path) and Result Params (JSON)
        """
        begin = time.time()
        req = copy.deepcopy(self._config)
        req.update(request)

        # device
        device = name_to_device(req.get("device", "cuda"))
        req["device"] = device

        logger.setLevel(req.get("logging", "INFO").upper())
        if req.get("image") is not None and isinstance(req.get("image"), str):
            logger.info(f"Infer Request (final): {req}")
            data = copy.deepcopy(req)
            data.update({"image_path": req.get("image")})
        else:
            dump_data(req, logger.level)
            data = req

        # callbacks useful in case of pipeliens to consume intermediate output from each of the following stages
        # callback function should consume data and returns data (modified/updated)
        callbacks = callbacks if callbacks else {}
        callback_run_pre_transforms = callbacks.get(CallBackTypes.PRE_TRANSFORMS)
        callback_run_inferer = callbacks.get(CallBackTypes.INFERER)
        callback_run_invert_transforms = callbacks.get(CallBackTypes.INVERT_TRANSFORMS)
        callback_run_post_transforms = callbacks.get(CallBackTypes.POST_TRANSFORMS)
        callback_writer = callbacks.get(CallBackTypes.WRITER)

        start = time.time()
        pre_transforms = self.pre_transforms(data)
        data = self.run_pre_transforms(data, pre_transforms)
        if callback_run_pre_transforms:
            data = callback_run_pre_transforms(data)
        latency_pre = time.time() - start

        start = time.time()
        if self.type == InferType.DETECTION:
            data = self.run_detector(data, device=device)
        else:
            data = self.run_inferer(data, device=device)

        if callback_run_inferer:
            data = callback_run_inferer(data)
        latency_inferer = time.time() - start

        start = time.time()
        # data = self.run_invert_transforms(data, pre_transforms, self.inverse_transforms(data))
        # if callback_run_invert_transforms:
        #     data = callback_run_invert_transforms(data)
        latency_invert = time.time() - start

        start = time.time()
        # data = self.run_post_transforms(data, self.post_transforms(data))
        # if callback_run_post_transforms:
        #     data = callback_run_post_transforms(data)
        latency_post = time.time() - start

        if self.skip_writer or strtobool(data.get("skip_writer")):
            return None, dict(data)

        start = time.time()
        print(data.keys())
        print(f"[lib.infers.SegmentationPNET] shape of data: {data['pred'].shape} {type(data['pred'])}")
        result_file_name, result_json = self.writer(data)
        if callback_writer:
            data = callback_writer(data)
        latency_write = time.time() - start

        latency_total = time.time() - begin
        logger.info(
            "++ Latencies => Total: {:.4f}; "
            "Pre: {:.4f}; Inferer: {:.4f}; Invert: {:.4f}; Post: {:.4f}; Write: {:.4f}".format(
                latency_total,
                latency_pre,
                latency_inferer,
                latency_invert,
                latency_post,
                latency_write,
            )
        )

        result_json["label_names"] = self.labels
        result_json["latencies"] = {
            "pre": round(latency_pre, 2),
            "infer": round(latency_inferer, 2),
            "invert": round(latency_invert, 2),
            "post": round(latency_post, 2),
            "write": round(latency_write, 2),
            "total": round(latency_total, 2),
            "transform": data.get("latencies"),
        }

        # Add Centroids to the result json to consume in OHIF v3
        centroids = data.get("centroids", None)
        if centroids is not None:
            centroids_dict = dict()
            for c in centroids:
                all_items = list(c.items())
                centroids_dict[all_items[0][0]] = [str(i) for i in all_items[0][1]]  # making it json compatible
            result_json["centroids"] = centroids_dict
        else:
            result_json["centroids"] = dict()

        if result_file_name is not None and isinstance(result_file_name, str):
            logger.info(f"Result File: {result_file_name}")
        logger.info(f"Result Json Keys: {list(result_json.keys())}")
        return result_file_name, result_json
