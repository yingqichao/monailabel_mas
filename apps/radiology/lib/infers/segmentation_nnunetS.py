import copy
import time
from typing import Callable, Sequence, Union, Dict, Any, Tuple
import logging
import os
from monai.transforms import (
    Activationsd,
    AsDiscreted,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
)
from monailabel.interfaces.tasks.infer_v2 import InferTask, InferType
from monailabel.interfaces.utils.transform import dump_data
from monailabel.tasks.infer.basic_infer import BasicInferTask, CallBackTypes
from monailabel.transform.post import Restored
from totalsegmentator.python_api import totalsegmentator
import nibabel as nib
import numpy as np
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from batchgenerators.utilities.file_and_folder_operations import join

from monailabel.utils.others.generic import name_to_device
from monai.data import MetaTensor

import threading

class ReturnValueThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.result = None

    def run(self):
        self.result = self._target(*self._args, **self._kwargs)

    def join(self, *args, **kwargs):
        super().join(*args, **kwargs)
        return self.result

logger = logging.getLogger(__name__)

class SegmentationNNUnetS(BasicInferTask):
    """
    This provides Inference Engine for pre-trained nnUNet models
    """
    def __init__(
        self,
        path="/home/yingqichao/monailabel_mas/apps/radiology/model/segmentation_nnunet",
        network=None,
        target_spacing=(1.0, 1.0, 1.0),
        type=InferType.SEGMENTATION,
        labels=None,
        dimension=3,
        description="A pre-trained nnUNet model for volumetric (3D) segmentation",
        **kwargs,
    ):
        super().__init__(
            path=path,
            network=network,
            type=type,
            labels=labels,
            dimension=dimension,
            description=description,
            **kwargs,
        )
        self.target_spacing = target_spacing
        # Initialize nnUNet predictor
        self.predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device('cuda', 0),
            verbose=True,
            allow_tqdm=True
        )
        self.predictor.initialize_from_trained_model_folder(
            path,  # Using the path parameter passed to the class
            use_folds='all',
            checkpoint_name='checkpoint_best.pth',
        )

    def pre_transforms(self, data=None) -> Sequence[Callable]:
        return [
            LoadImaged(keys="image"),
            EnsureTyped(keys="image", device=data.get("device") if data else None),
            # EnsureChannelFirstd(keys="image"),
            # Orientationd(keys="image", axcodes="RAS"),
            # Spacingd(keys="image", pixdim=self.target_spacing, allow_missing_keys=True),
            # ScaleIntensityRanged(keys="image", a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),
        ]

    def inverse_transforms(self, data=None) -> Sequence[Callable]:
        return []

    def post_transforms(self, data=None) -> Sequence[Callable]:
        return [
            # EnsureTyped(keys="pred", device=data.get("device") if data else None),
            # Activationsd(keys="pred", softmax=True),
            AsDiscreted(keys="pred", threshold=0.5),
            Restored(keys="pred", ref_image="image"),
        ]
    
    def run_nnunet(self, input_path, output_path="temp.nii.gz"):
        from nibabel.nifti1 import Nifti1Image
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
        from batchgenerators.utilities.file_and_folder_operations import join
        import SimpleITK as sitk
        import numpy as np
        
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device('cuda', 0),
            verbose=True,
            allow_tqdm=True
        )
        
        # logger.info(f"Model PATH:{self.path}")
        # logger.info(f"image PATH:{input_path}")
        if len(self.path)==1:
            folder_path = self.path[0]
        
        predictor.initialize_from_trained_model_folder(
            folder_path,
            use_folds='all',
            checkpoint_name='checkpoint_best.pth',
        )

        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
        
        logger.info(f"\n\n\n\n input: {input_path}\n\n")
        file_name = os.path.basename(input_path)
        
        # tmp for quick access to result
        folder_path = "/media/yingqichao/T7/monailabel_pred_cache"
        # Construct the full file path
        full_file_path = os.path.join(folder_path, file_name)

        # Check if the file exists
        if os.path.exists(full_file_path):
        # if False:
            # Load the NIfTI file
            nii_image = nib.load(full_file_path)
            
            # Get the data array from the NIfTI image
            data_array = nii_image.get_fdata()
            
            # Convert to numpy array and reshape if necessary; assuming z,y,x shape is required
            ret = np.array(data_array)
            ret = np.transpose(ret,(2,1,0))
            logger.info(f"\n\n\n\n ret: {ret.shape} {type(ret)}\n\n")
        else:
            img, props = SimpleITKIO().read_images([input_path])
            ret = predictor.predict_single_npy_array(img, props, None, None, False)
            logger.info(f"\n\n\n\n ret shape: {ret.shape} {type(ret)}\n\n")
        
        logger.info(f"[nnunet finish] ret max: {ret.max()}")
        return ret
        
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
        logger.info(f"[lib.infers.SegmentationPNET] request: {request}")
        
        data = {
            "device": None,  # <class 'str'>
            "model": None,  # <class 'str'>
            "image": MetaTensor(torch.empty(0)),  # <class 'monai.data.meta_tensor.MetaTensor'>
            "result_extension": None,  # <class 'str'>
            "result_dtype": None,  # <class 'str'>
            "client_id": None,  # <class 'str'>
            "description": None,  # <class 'str'>
            "image_path": None,  # <class 'str'>
            "latencies": {},  # <class 'dict'>
            "pred": None,  # <class 'monai.data.meta_tensor.MetaTensor'>
            "pred_meta_dict": {},  # <class 'dict'>
            "labels": {},  # <class 'dict'>
            "logging": "INFO",  # <class 'str'>
        }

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

        thread = ReturnValueThread(target=self.run_nnunet, args=(req.get("image"),))
        thread.start()
        logger.info(f"[lib.infers.SegmentationPNET] running nnunet in the bg. path: {req.get('image')}")


        start = time.time()
        pre_transforms = self.pre_transforms(data)
        data = self.run_pre_transforms(data, pre_transforms)
        latency_pre = time.time() - start


        start = time.time()
        # data = self.run_invert_transforms(data, pre_transforms, self.inverse_transforms(data))
        latency_invert = time.time() - start
        
        # initialize data['pred'] as metatensor
        data['pred'] = MetaTensor(torch.empty(0))
        
        seg_img = thread.join()
        result = torch.from_numpy(seg_img).to(device=data['pred'].device)
        # change from (d,h,w) to (h,w,d)
        result = result.permute(2, 1, 0)
        data['pred'].data = result
        
        start = time.time()
        data = self.run_post_transforms(data, self.post_transforms(data))
        latency_post = time.time() - start

        start = time.time()
        # log writer entry
        logger.info(f"[lib.infers.SegmentationNNUnet] writer entry: {data}")
        data["logging"] = "DEBUG"
        result_file_name, result_json = self.writer(data)
        latency_write = time.time() - start
        
        """
        consumes the outputs
        """


        

        # logger.info(
        #     "++ Latencies => Total: {:.4f}; "
        #     "Pre: {:.4f}; Inferer: {:.4f}; Invert: {:.4f}; Post: {:.4f}; Write: {:.4f}".format(
        #         latency_pre,
        #         latency_invert,
        #         latency_post,
        #         latency_write,
        #     )
        # )

        result_json["label_names"] = self.labels
        result_json["latencies"] = {
            "pre": round(latency_pre, 2),
            "invert": round(latency_invert, 2),
            "post": round(latency_post, 2),
            "write": round(latency_write, 2),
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