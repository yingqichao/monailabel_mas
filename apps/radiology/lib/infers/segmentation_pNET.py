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
from monai.data.image_reader import NibabelReader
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
from options.base_args import Args
from argparse import Namespace
from typing import Dict, List, Set
import seg_pancreas_argparse

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args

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
# from seg_pancreas_2p5d import (seg_pancreas_2p5d, Batch_data)
from seg_pancreas_2p5d_pe_sdf import (seg_pancreas_2p5d_pe, Batch_data)
from seg_pancreas import seg_pancreas_base
from multiprocessing import freeze_support
import threading
from utils.util import OrderedYaml, get_local_rank

class ReturnValueThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.result = None

    def run(self):
        self.result = self._target(*self._args, **self._kwargs)

    def join(self, *args, **kwargs):
        super().join(*args, **kwargs)
        return self.result


class SegmentationPNET(BasicInferTask, seg_pancreas_2p5d_pe):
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
        seg_pancreas_2p5d_pe.__init__(self)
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
            LoadImaged(keys="image", reader=NibabelReader),
            EnsureTyped(keys="image", device=data.get("device") if data else None),
            EnsureChannelFirstd(keys="image"),
            # Orientationd(keys="image", axcodes="RAS"),    ## why this should be commented ???
            # Spacingd(keys="image", pixdim=self.target_spacing, allow_missing_keys=True),
            ScaleIntensityRanged(keys="image", a_min=-75, a_max=175, b_min=0.0, b_max=1.0, clip=True),
            # ScaleIntensityd(keys="image", minv=-1.0, maxv=1.0),
            # RandSpatialCrop(
            #             output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
            #             crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
            #             slice_dict=None, 
            #         ),
            # RandSpatialCrop((self.roi_size[0], self.roi_size[1], 1), random_size=False),
        ]
    
    def pre_transforms_mask(self, data=None) -> Sequence[Callable]:
        # from modified_monai.transforms.rand_slice_crop import (
        #     RandSpatialCrop
        # )

        return [
            LoadImaged(keys="image", reader=NibabelReader),
            EnsureTyped(keys="image", device=data.get("device") if data else None),
            EnsureChannelFirstd(keys="image"),
            # Orientationd(keys="image", axcodes="RAS"),    ## why this should be commented ???
            # Spacingd(keys="image", pixdim=self.target_spacing, allow_missing_keys=True),
            # ScaleIntensityRanged(keys="image", a_min=-75, a_max=175, b_min=0.0, b_max=1.0, clip=True),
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
            # KeepLargestConnectedComponentd(keys="pred"),
            Restored(keys="pred", ref_image="image"),
        ]


    def inferer(self, data: MetaTensor=None, labels_main: MetaTensor=None, seg_img: torch.Tensor=None) -> Inferer:
        pred = seg_pancreas_2p5d_pe.inferer(self, data=data, labels_main=labels_main, seg_img=seg_img)
        return pred
    

    def run_inferer(self, data: Dict[str, Any], label_data: Dict[str, Any]=None, convert_to_batch=True, device="cuda", seg_img=None):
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

        # self.network = self._get_network(device, data)
        # if self.network:
        print(f"[DEBUG] input/output key: {self.input_key} {self.output_label_key}")
        inputs = data[self.input_key]
        inputs = inputs if torch.is_tensor(inputs) else torch.from_numpy(inputs)
        inputs = inputs[None] if convert_to_batch else inputs
        inputs = inputs.to(torch.device(device))

        labels_main = None
        if label_data is not None:
            labels_main = label_data[self.input_key]
            labels_main = labels_main if torch.is_tensor(labels_main) else torch.from_numpy(labels_main)
            labels_main = labels_main[None] if convert_to_batch else labels_main
            labels_main = labels_main.to(torch.device(device))

        with torch.no_grad():
            # need to be without batch dim
            print(f"[lib.infers.SegmentationPNET] shape of input: {inputs.shape} {type(inputs)}")
            outputs, aux_outputs = self.inferer(data=inputs, labels_main=labels_main, seg_img=seg_img)

        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        # if convert_to_batch:
        #     if isinstance(outputs, dict):
        #         outputs_d = decollate_batch(outputs)
        #         outputs = outputs_d[0]
        #     else:
        #         outputs = outputs[0]

        data[self.output_label_key] = outputs
        # else:
        #     # consider them as callable transforms
        #     pass #data = run_transforms(data, inferer, log_prefix="INF", log_name="Inferer")
        return data, aux_outputs
    
    def run_totalsegmentator(self, input_path, output_path="/media/yingqichao/T7/monailabel/test.nii.gz"):
        from nibabel.nifti1 import Nifti1Image
        
        # logger.info(f"\n\n\n--------------IN RUN TOTALSEGMENTATOR--------------\n\n\n")
        
        logger.info(f"input_path:{input_path}")
        logger.info(f"input_path:{output_path}")
        
        # input_path = "/home/yingqichao/monailabel/datasets/207file_normalized/images_A2/100_A2_0.nii.gz"
        # output_path = "/home/yingqichao/Downloads/try12.nii.gz"
        
        # seg_img: Nifti1Image = totalsegmentator(input_path, output_path, ml=True, roi_subset=['pancreas'])
        # seg_img: Nifti1Image = totalsegmentator(input_path, output_path, ml=True, 
        #                                         roi_subset=['pancreas'])
        from totalsegmentator.python_api import totalsegmentator
        seg_img: Nifti1Image = totalsegmentator(input_path, output_path, ml=True, roi_subset=['pancreas'], verbose=True)
        
        print(f"type: {type(seg_img)}")
        print(f"shape: {seg_img.shape}")

        seg_img: np.ndarray =  seg_img.get_fdata().astype(np.float32)  ## numpy 

        ### normalize to [0,1]
        seg_img = seg_img / seg_img.max()

        print(f"[TotalSegmentator finish] seg_img max: {seg_img.max()} shape: {seg_img.shape}")
        return seg_img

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


        logger.info("\n\n------------------------------------------ data1 print ------------------------------------")
        logger.info(f"data keys: {data.keys()}")
        # logger.info(f"data key&value: {data}")
        logger.info("\n------------------------------------------ end of data1 ------------------------------------\n\n")
        """
        run totalsegmentor in the background
        """
        # self.thread = None
        self.thread = ReturnValueThread(target=self.run_totalsegmentator, args=(req.get("image"),))
        self.thread.start()
        print(f"image path from request: {req.get('image')}")
        # from nibabel.nifti1 import Nifti1Image
        # seg_img: Nifti1Image = self.run_totalsegmentator(input_path=req.get("image"))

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
        # import pdb;pdb.set_trace()
        #### check if we can get the GT for debugging
        label_data = copy.deepcopy(data)
        mask_path_list = label_data["image"].split("/")

        #### mask_path_list from -3 to -1: datasetname, maskname, imagename
        #### three options for maskname: Mask_A, Mask_A_golden, Mask_A_golden_SDF_nifti_normed
        if "207file" in mask_path_list[-3]:
            maskname = "Mask_A_golden"
        else:
            maskname = "Mask_A"
        if args.enable_sdf:
            mask_path_list[-2] = maskname
        else:
            mask_path_list[-2] = maskname + "_SDF_nifti_normed"
        
        label_data["image"] = "/".join(mask_path_list)
        if os.path.exists(label_data["image"]):
            logger.info(f"[lib.infers.SegmentationPNET] we found the GT of {data['image']} as {label_data['image']}. loading it for debugging...")
            if not args.enable_sdf:
                pre_transforms = self.pre_transforms_mask(label_data)
                label_data = self.run_pre_transforms(label_data, pre_transforms)
        else:
            logger.info(f"[lib.infers.SegmentationPNET] we did not find the GT of {data['image']}...")
            label_data = None

        #### prepare image data
        pre_transforms = self.pre_transforms(data)
        data = self.run_pre_transforms(data, pre_transforms)

        
        # inputs: MetaTensor = data[self.input_key]
        # inputs = inputs if torch.is_tensor(inputs) else torch.from_numpy(inputs)
        # inputs = inputs[None].to(torch.device(device))
        # self.batch_data: Batch_data = Batch_data()
        # self.batch_data.inputs.main = inputs
        # filename = inputs.meta['filename_or_obj']
        # self.plot_results(idx=0, interval=5, rank=str(get_local_rank()), batch_slicing=slice(None, None, 2), 
        #                   name=f"{filename}_pretransform.{args.img_ext}")

        # import pdb;pdb.set_trace()
        # print(f"data keys: {data.keys()}")
        # for k, v in data.items():
        #     print(f"key: {k}, v: {type(v)}")
        # print(f"[lib.infers.SegmentationPNET] AFTER PRE-PROCESS: shape/min/max/dtype : {data['image'].shape} {data['image'].min()} {data['image'].max()} {data['image'].dtype}")
        
        if callback_run_pre_transforms:
            data = callback_run_pre_transforms(data)
        latency_pre = time.time() - start
        
        # logger.info("\n\n------------------------------------------ data2 print ------------------------------------")
        # logger.info(f"data keys: {data.keys()}")
        # # logger.info(f"data key&value: {data}")
        # logger.info("\n------------------------------------------ end of data2 ------------------------------------\n\n")

        start = time.time()
        print("------------------------------------------ running inference ------------------------------------")
        seg_img = self.thread.join()
        pancreas_from_totalseg = torch.from_numpy(seg_img).to(device=device)
        
        slices_main_posneg, slices_pancreas_posneg = None, None

        if self.type == InferType.DETECTION:
            data = self.run_detector(data, device=device)
        else:
            data, aux_outputs = self.run_inferer(data, label_data, device=device, seg_img=pancreas_from_totalseg) ## do not affect tumor pred. Otherwise, set thread=self.thread
            if aux_outputs is not None:
                pancreas_from_totalseg, slices_main_posneg, slices_pancreas_posneg = aux_outputs

        print(f"[lib.infers.SegmentationPNET] INFERENCE: shape/dtype : {data['pred'].shape} {data['pred'].dtype}")
 
        if callback_run_inferer:
            data = callback_run_inferer(data)
        latency_inferer = time.time() - start

        # logger.info("\n\n------------------------------------------ data3 print ------------------------------------")
        # print(f"[lib.infers.SegmentationPNET] INFERENCE: shape/dtype : {data['pred'].shape} {data['pred'].dtype}")
        # logger.info("\n------------------------------------------ end of data3 ------------------------------------\n\n")

        start = time.time()
        # data = self.run_invert_transforms(data, pre_transforms, self.inverse_transforms(data))
        # if callback_run_invert_transforms:
        #     data = callback_run_invert_transforms(data)
        latency_invert = time.time() - start

        start = time.time()
        print("------------------------------------------ running post transform ------------------------------------")
        data = self.run_post_transforms(data, self.post_transforms(data))
        
        # logger.info("\n\n------------------------------------------ data*** print ------------------------------------")
        # logger.info(f"data keys: {data.keys()}")
        # # logger.info(f"data key&value: {data}")
        # logger.info("\n------------------------------------------ end of data*** ------------------------------------\n\n")
        
        if callback_run_post_transforms:
            data = callback_run_post_transforms(data)
        
        """
        consumes the outputs
        """
        # zero with shape of data['pred']
        # pancreas_from_totalseg = torch.zeros_like(data['pred'].data[0])
        
        latency_post = time.time() - start
        
        # logger.info("\n\n------------------------------------------ data4 print ------------------------------------")
        # logger.info(f"data keys: {data.keys()}")
        # # logger.info(f"data key&value: {data}")
        # logger.info("\n------------------------------------------ end of data4 ------------------------------------\n\n")
        
        if data['pred'].dim()<4:
            ## reserve the first channel for different classes.
            data['pred'].data = data['pred'].data[None]

        
        


        raw_pred_pnet = data['pred'].data[0]
        sum_raw_pnet = (raw_pred_pnet>0).sum()
        sum_raw_pancreas_totalseg = (pancreas_from_totalseg>0).sum()
        print(f"[lib.infers.SegmentationPNET] AFTER POSTPROCESS: shape/min/max/dtype : {data['pred'].shape} {data['pred'].min()} {data['pred'].max()} {data['pred'].dtype}")
        print(f"[RAW Output] Number of pred_main: {sum_raw_pnet}")
        print(f"[RAW Output] Number of pancreas_from_totalseg: {sum_raw_pancreas_totalseg}")

        
        """
        postprocess
        """
        orih, oriw, oris = data['pred'].data[0].shape
        
        pred_pancreas = pancreas_from_totalseg
        slices_totalseg_positive = torch.sum(pred_pancreas, dim=tuple(range(pred_pancreas.dim()-1))).unsqueeze(0).unsqueeze(0).expand(orih, oriw, oris)>0
        
        pred_pnet = torch.where((raw_pred_pnet>0), 1, 0)

        pred_pancreas_no_pnet = torch.where((pred_pnet==0)&(pred_pancreas>0), 1, 0)
       
        pred_fp_pnet = torch.where((pred_pnet>0)&(~slices_totalseg_positive), pred_pnet, 0.)
        pred_pnet = torch.where((pred_pnet>0)&(slices_totalseg_positive), pred_pnet, 0.)

        sum_pred_pnet = (pred_pnet>0).sum()
        sum_pred_pancreas_no_pnet = (pred_pancreas_no_pnet>0).sum()
        sum_pred_fp_pnet = (pred_fp_pnet>0).sum()
        print(f"[ACTUAL Output] Number of pred_pnet: {sum_pred_pnet} {100*sum_pred_pnet/sum_raw_pnet}%")
        print(f"[ACTUAL Output] Number of pred_fp_pnet: {sum_pred_fp_pnet}  {100*sum_pred_fp_pnet/sum_raw_pnet}%")


        """
        aggregation of all channels into one
        """
        data['pred'].data = pred_pnet
        data['pred'].data += pred_pancreas_no_pnet*2
        data['pred'].data += pred_fp_pnet*3
        # data['pred'].data = torch.where(pred_fp_pnet_slicewise>0, pred_fp_pnet_slicewise*4, data['pred'].data)
        # data['pred'].data = torch.where(pred_fp_pancreas_slicewise>0, pred_fp_pancreas_slicewise*5, data['pred'].data)
        if self.skip_writer or strtobool(data.get("skip_writer")):
            return None, dict(data)

        start = time.time()
       
        print(f"[lib.infers.SegmentationPNET] shape of data: {data['pred'].shape} {type(data['pred'])}")
        result_file_name, result_json = self.writer(data)
        print(f"[lib.infers.SegmentationPNET] result_file_name: {result_file_name}")
        print(f"[lib.infers.SegmentationPNET] result_json: {result_json}")
        if callback_writer:
            data = callback_writer(data)
        latency_write = time.time() - start
        
        # change print into logger
        logger.info("\n\n------------------------------------------ data print ------------------------------------")
        logger.info(f"data keys: {data.keys()}")
        logger.info(f"data['pred'] shape: {data['pred'].shape}")
        logger.info(f"data['pred'].data shape: {data['pred'].data.shape}")
        # logger.info(f"data key&value: {data}")
        logger.info("\n------------------------------------------ end of data ------------------------------------\n\n")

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
