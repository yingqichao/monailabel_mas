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
    Resized,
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
from monai.data import MetaTensor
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
from tqdm import tqdm
from seg_pancreas_2p5d import (seg_pancreas_2p5d, Batch_data)
from seg_pancreas import seg_pancreas_base


class SegmentationPNET(BasicInferTask, seg_pancreas_2p5d):
    """
    This provides Inference Engine for pre-trained spleen segmentation (UNet) model over MSD Dataset.
    """

    def __init__(
        self,
        path,             ## this is model pt path (xxx/xxx.pt)
        network=None,
        target_spacing=(1.0, 1.0, 1.0),
        type=InferType.SEGMENTATION,
        labels=None,
        dimension=3,
        description="A pre-trained model for volumetric (3D) segmentation of the spleen from CT image",
        skip_writer=True,
        **kwargs,
    ):
        BasicInferTask.__init__(
            self, 
            path=path,
            network=network,
            type=type,
            labels=labels,
            dimension=dimension,
            description=description,
            load_strict=False,
            **kwargs,
        )
        # self.model_dir = model_dir
        seg_pancreas_2p5d.__init__(self)
        self.target_spacing = target_spacing

        """
        settings from seg 2p5d
        """
        self.pos_thresh = 0.5
        self.val_spatial_size = 512 #512 or 384
        self.val_crop_size = 448
        self.Z_size = None

    def pre_transforms(self, data=None) -> Sequence[Callable]:
        # from modified_monai.transforms.rand_slice_crop import (
        #     RandSpatialCrop
        # )

        return [
            LoadImaged(keys="image"),
            EnsureTyped(keys="image", device=data.get("device") if data else None),
            EnsureChannelFirstd(keys="image"),
            # Orientationd(keys="image", axcodes="RAS"),    ## why this should be commented ???
            Spacingd(keys="image", pixdim=self.target_spacing, allow_missing_keys=True),
            ScaleIntensityRanged(keys="image", a_min=-75, a_max=175, b_min=0.0, b_max=1.0, clip=True),
            # ScaleIntensityd(keys="image", minv=-1.0, maxv=1.0),
            # RandSpatialCrop(
            #             output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
            #             crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
            #             slice_dict=None, 
            #         ),
            # RandSpatialCrop((self.roi_size[0], self.roi_size[1], 1), random_size=False),
        ]
    

    def inverse_transforms(self, data=None):
        return []

    def post_transforms(self, data=None) -> Sequence[Callable]:
        # return []
        return [
            EnsureTyped(keys="pred", device=data.get("device") if data else None),
            Activationsd(keys="pred", sigmoid=True),
            AsDiscreted(keys="pred", threshold=self.pos_thresh),
            KeepLargestConnectedComponentd(keys="pred"),
            Restored(keys="pred", ref_image="image"),
        ]


    def inferer(self, data=None) -> Inferer:
        # return SlidingWindowInferer(
        #     roi_size=[160, 160, 160],
        #     sw_batch_size=1,
        #     overlap=0.25,
        # )
        b, c, orih, oriw, s = data.shape
        # h, w = self.roi_size[0], self.roi_size[1]
        self.network.eval()

        print(f"[inferer debug before inference] {data.max()} {data.min()} {data.shape}")

        # (data,) = self.window_adjust(inputs=[data])
        """
        since UNET downsampled five times with stride 2, 2-D shape should be divisable by 32
        """
        newh = (orih//32+1)*32
        neww = (oriw//32+1)*32
        h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        h, w = newh, neww

        data = F.pad(data, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))
        # data = F.interpolate(data, size=(h, w, s), mode="trilinear", align_corners=False)

        print(f"{data.min()} {data.max()}")
        pred_main: MetaTensor = data.clone().zero_()
        pred_pancreas: MetaTensor = data.clone().zero_()
        slices_main_posneg = torch.zeros((s,1),device=data.device)
        slices_pancreas_posneg = torch.zeros((s,1),device=data.device)

        slices_per_inference = 32
        while slices_per_inference>=8:
            try:
                for i in tqdm(range(0, s, slices_per_inference-2-2)):
                    start = min(i, s-slices_per_inference) #max(0, i - 2)
                    end = start+slices_per_inference #min(i+slices_per_inference, s)
                    
                    
                    input_slice = data[:, :, :, :, start:end]
                    
                    input_slice = input_slice.permute(0,4,1,2,3).reshape(b * input_slice.shape[-1], c, h, w)
                    
                    # Forward pass
                    val_outputs, aux_outputs = self.network(input_slice, test=True) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
                    val_outputs_main = val_outputs["main"]
                    val_outputs_pancreas = val_outputs["pancreas"]
                    outputs_classification = aux_outputs["pos_neg"][0]
                    outputs_bin_pancreas = aux_outputs["pos_neg"][1]
                    outputs_slice_idx = aux_outputs["pos_neg"][2]
                    lowres_predictions = aux_outputs["lowres_predictions"]

                    # val_outputs_main = self.post_trans(val_outputs_main)
                    # print(f"Number of pred_main: {(val_outputs_main>0).sum()}")
                    # val_outputs_pancreas = self.post_trans(val_outputs_pancreas)
                    # print(f"Number of pred_pancreas: {(val_outputs_pancreas>0).sum()}")
                    
                    val_outputs_main = val_outputs_main.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
                    val_outputs_pancreas = val_outputs_pancreas.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
                    
                    # Update prediction
                    if start==0:
                        pred_main.data[..., start:start+slices_per_inference-2] = val_outputs_main[..., :slices_per_inference-2]  ## discard the end 2 slices
                        pred_pancreas.data[..., start:start+slices_per_inference-2] = val_outputs_pancreas[..., :slices_per_inference-2]
                        slices_main_posneg[start:start+slices_per_inference-2, :] = outputs_classification[:slices_per_inference-2, :]
                        slices_pancreas_posneg[start:start+slices_per_inference-2, :] = outputs_bin_pancreas[:slices_per_inference-2, :]
                    elif end==s:
                        pred_main.data[..., start+2:start+slices_per_inference] = val_outputs_main[..., 2:]  ## discard the leading 2 slices
                        pred_pancreas.data[..., start+2:start+slices_per_inference] = val_outputs_pancreas[..., 2:]
                        slices_main_posneg[start+2:start+slices_per_inference, :] = outputs_classification[2:, :]
                        slices_pancreas_posneg[start+2:start+slices_per_inference, :] = outputs_bin_pancreas[2:, :]
                    else:
                        pred_main.data[..., start+2:start+slices_per_inference-2] = val_outputs_main[..., 2: slices_per_inference-2]     ## discard both leading and end 2 slices
                        pred_pancreas.data[..., start+2:start+slices_per_inference-2] = val_outputs_pancreas[..., 2: slices_per_inference-2]
                        slices_main_posneg[start+2:start+slices_per_inference-2, :] = outputs_classification[2: slices_per_inference-2, :]
                        slices_pancreas_posneg[start+2:start+slices_per_inference-2, :] = outputs_bin_pancreas[2: slices_per_inference-2, :]
                break
            except torch.cuda.OutOfMemoryError as e:
                print(f"[SegmentationPNET inferer OOM] reduce from {slices_per_inference} to {slices_per_inference//2}")
                slices_per_inference = slices_per_inference//2

        ## rescale, post_trans and merge mask
        # pred_main = F.interpolate(pred_main, size=(orih, oriw, s), mode="trilinear", align_corners=False)
        # pred_pancreas = F.interpolate(pred_pancreas, size=(orih, oriw, s), mode="trilinear", align_corners=False)
        # print("----------------------------------------------------")
        # ## 1 is pNET, 2 is pancreas
        # pred = torch.where((pred_main==0)&(pred_pancreas>0), 2., pred_main)
        
        # # pred = pred[0, 0]

        # # ## reshape from [b*d, c, 512, 512] to [c, 512, 512, d]
        # # image_np =  (pred.detach().cpu()) #.numpy()).astype(np.int32)

        
        # # import itk
        # # image_np = itk.Image[itk.RGBPixel[itk.UC], int].New(image_np)

        """
        redo the interpolation
        """
        pred_main = pred_main[..., h_left:-h_right, w_left:-w_right, :]
        pred_pancreas = pred_pancreas[..., h_left:-h_right, w_left:-w_right, :]
        data = data[..., h_left:-h_right, w_left:-w_right, :]

        """
        for debugging
        """
        self.slices_main_posneg = slices_main_posneg.squeeze()
        self.slices_pancreas_posneg = slices_pancreas_posneg.squeeze()
        score_list = [f"{item:3f}" for item in self.slices_main_posneg.cpu().tolist()]
        score_list_pancreas = [f"{item:3f}" for item in self.slices_pancreas_posneg.cpu().tolist()]
        print(f"------------------------------------------------------")
        print(f"[inferer debug pos_neg score] {score_list}")
        print(f"------------------------------------------------------")
        print(f"[inferer debug pos_neg score pancreas] {score_list_pancreas}")
        print(f"------------------------------------------------------")
        self.batch_data = Batch_data()
        print(f"[inferer debug after inference data] {data.max()} {data.min()} {data.shape}")
        print(f"[inferer debug after inference pred_main] {pred_main.max()} {pred_main.min()} {pred_main.shape}")
        print(f"[inferer debug after inference pred_pancreas] {pred_pancreas.max()} {pred_pancreas.min()} {pred_pancreas.shape}")
        # print(f"shape: {(b, c, orih, oriw, s )}")
        self.batch_data.inputs.main = data.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw)
        self.batch_data.outputs.main = self.post_trans(pred_main.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        self.batch_data.outputs.pancreas = self.post_trans(pred_pancreas.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        log_image_dir = os.path.join(os.getcwd(), "apps", "radiology", "logs")
        print(f"[CWD LOG] {log_image_dir}")
        self.plot_results(0, 0, interval=100, rank="", batch_slicing=slice(None, None, 8), 
                          log_image_dir=log_image_dir, name="debug.png", batch_data=self.batch_data)

        pred_main.data = torch.cat([pred_main, pred_pancreas], dim=1)
        return pred_main[0]
    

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
        req["result_extension"] = ".seg.nrrd"
        print(f"[lib.infers.SegmentationPNET] request: {request}")

        # device
        device = name_to_device(req.get("device", "cuda"))
        req["device"] = device

        logger.setLevel(logging.DEBUG) #req.get("logging", "INFO").upper())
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

        # print(f"[lib.infers.SegmentationPNET] BEFORE PRE-PROCESS: shape/min/max/dtype : {data['image'].shape} {data['image'].min()} {data['image'].max()} {data['image'].dtype}")
        start = time.time()
        print("------------------------------------------ running pre transform ------------------------------------")
        pre_transforms = self.pre_transforms(data)
        data = self.run_pre_transforms(data, pre_transforms)
        print(f"data keys: {data.keys()}")
        for k, v in data.items():
            print(f"key: {k}, v: {type(v)}")
        print(f"[lib.infers.SegmentationPNET] AFTER PRE-PROCESS: shape/min/max/dtype : {data['image'].shape} {data['image'].min()} {data['image'].max()} {data['image'].dtype}")
        
        if callback_run_pre_transforms:
            data = callback_run_pre_transforms(data)
        latency_pre = time.time() - start

        start = time.time()
        print("------------------------------------------ running inference ------------------------------------")
        if self.type == InferType.DETECTION:
            data = self.run_detector(data, device=device)
        else:
            data = self.run_inferer(data, device=device)

        print(f"[lib.infers.SegmentationPNET] INFERENCE: shape/min/max/dtype : {data['pred'].shape} {data['pred'].min()} {data['pred'].max()} {data['pred'].dtype}")

        if callback_run_inferer:
            data = callback_run_inferer(data)
        latency_inferer = time.time() - start

        start = time.time()
        # data = self.run_invert_transforms(data, pre_transforms, self.inverse_transforms(data))
        # if callback_run_invert_transforms:
        #     data = callback_run_invert_transforms(data)
        latency_invert = time.time() - start

        start = time.time()
        print("------------------------------------------ running post transform ------------------------------------")
        data = self.run_post_transforms(data, self.post_transforms(data))
        if callback_run_post_transforms:
            data = callback_run_post_transforms(data)
        latency_post = time.time() - start
        raw_pred_pnet = data['pred'].data[0]
        raw_pred_pancreas = data['pred'].data[1]


        sum_raw_pnet = (raw_pred_pnet>0).sum()
        sum_raw_pancreas = (raw_pred_pancreas>0).sum()
        print(f"[lib.infers.SegmentationPNET] AFTER POSTPROCESS: shape/min/max/dtype : {data['pred'].shape} {data['pred'].min()} {data['pred'].max()} {data['pred'].dtype}")
        print(f"[RAW Output] Number of pred_main: {sum_raw_pnet}")
        print(f"[RAW Output] Number of pred_pancreas: {sum_raw_pancreas}")
        
        
        """
        postprocess: 1. main prediction according to pos-neg
        """
        orih, oriw, _ = data['pred'].data[0].shape
        condition = (self.slices_main_posneg >= self.pos_thresh)[None, None].repeat(orih, oriw, 1)
        pred_pnet = torch.where(condition, raw_pred_pnet, torch.zeros_like(raw_pred_pnet))
        ## class 4: FP_PNET_slicewise
        pred_fp_pnet_slicewise = torch.where(condition, torch.zeros_like(raw_pred_pnet), raw_pred_pnet)

        condition = (self.slices_pancreas_posneg >= self.pos_thresh)[None, None].repeat(orih, oriw, 1)
        pred_pancreas = torch.where(condition, raw_pred_pancreas, torch.zeros_like(raw_pred_pancreas))
        ## class 5: FP_pancreas_slicewise
        pred_fp_pancreas_slicewise = torch.where(condition, torch.zeros_like(raw_pred_pancreas), raw_pred_pancreas)
        """
        postprocess: 2. main should be within pancreas, and hide pncreas if overlapped with main
        """
        ## class 1: pnet recall
        pred_pnet = torch.where((pred_pnet>0)&(pred_pancreas>0), pred_pnet, 0.)
        ## class 2: pancreas recall
        pred_pancreas_no_pnet = torch.where((pred_pnet==0)&(pred_pancreas>0), pred_pancreas, 0.)
        ## class 3: pnet fp
        pred_fp_pnet = torch.where((pred_pnet>0)&(pred_pancreas==0), pred_pnet, 0.)

        sum_pred_pnet = (pred_pnet>0).sum()
        sum_pred_pancreas_no_pnet = (pred_pancreas_no_pnet>0).sum()
        sum_pred_fp_pnet = (pred_fp_pnet>0).sum()
        sum_pred_fp_pnet_slicewise = (pred_fp_pnet_slicewise>0).sum()
        sum_pred_fp_pancreas_slicewise = (pred_fp_pancreas_slicewise>0).sum()
        print(f"[ACTUAL Output] Number of pred_pnet: {sum_pred_pnet} {100*sum_pred_pnet/sum_raw_pnet}%")
        print(f"[ACTUAL Output] Number of pred_pancreas_no_pnet: {sum_pred_pancreas_no_pnet}  {100*sum_pred_pancreas_no_pnet/sum_raw_pancreas}%")
        print(f"[ACTUAL Output] Number of pred_fp_pnet: {sum_pred_fp_pnet}  {100*sum_pred_fp_pnet/sum_raw_pnet}%")
        print(f"[ACTUAL Output] Number of pred_fp_pnet_slicewise: {sum_pred_fp_pnet_slicewise}  {100*sum_pred_fp_pnet_slicewise/sum_raw_pnet}%")
        print(f"[ACTUAL Output] Number of pred_fp_pancreas_slicewise: {sum_pred_fp_pancreas_slicewise}  {100*sum_pred_fp_pancreas_slicewise/sum_raw_pancreas}%")


        """
        aggregation of all channels into one
        """
        data['pred'].data = pred_pnet
        data['pred'].data += pred_pancreas_no_pnet*2
        data['pred'].data += pred_fp_pnet*3
        data['pred'].data += pred_fp_pnet_slicewise*4
        data['pred'].data += pred_fp_pancreas_slicewise*5
        if self.skip_writer or strtobool(data.get("skip_writer")):
            return None, dict(data)

        start = time.time()
        print(data.keys())
        print(f"[lib.infers.SegmentationPNET] shape of data: {data['pred'].shape} {type(data['pred'])}")
        result_file_name, result_json = self.writer(data)
        print(f"[lib.infers.SegmentationPNET] result_file_name: {result_file_name}")
        print(f"[lib.infers.SegmentationPNET] result_json: {result_json}")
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
