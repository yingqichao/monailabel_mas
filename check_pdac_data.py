import os
import pickle
import numpy as np
from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg
import torch
import nibabel as nib
from typing import List, Dict
import torch.nn.functional as F
import logging
import sys
from tqdm import tqdm
from glob import glob
import ignite.distributed as idist
import ignite.distributed.utils as idistuils
import argparse
# with tempfile.TemporaryDirectory() as tempdir:
import seg_pancreas
from options.base_args import Args
from argparse import Namespace
import seg_pancreas_argparse
from monai.transforms import (
        Activations,
        EnsureChannelFirst,
        AsDiscrete,
        Compose,
        LoadImage,
        RandRotate90,
        ScaleIntensity,
    )
args: Args = seg_pancreas_argparse.args

mode=args.mode
disable_tb=args.disable_tb

idist.initialize(backend="nccl", init_method="env://")

if __name__ == "__main__":
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Console logger setup
    logger_main = logging.getLogger('main')
    logger_main.setLevel(logging.INFO)
    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(console_formatter)
    logger_main.addHandler(console_handler)
    logger_main.propagate = False

    # File logger setup
    logger_debug = logging.getLogger('debug')
    logger_debug.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler("./sanity_check_beijingold_new.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False


    # image_dirs = [
    #     # "/raid/datasets/part2503/100norm/nnunet_nifti/A_phase_heart_kidney_liver",
    #     # "/raid/datasets/part2503/nnunet_changhai_norm/A_heart_kidney_liver",
    #     "/raid/datasets/part2503/nnunet_changhai_pdac/A_heart_kidney_liver",
    #     "/raid/datasets/part2503/nnunet_fudan_pdac/A_heart_kidney_liver",
    #     ]
    # mask_dirs = [
    #     "/raid/datasets/origin/Mask_V",
    #     # "/raid/datasets/184file_SDF_nitfi_normed",
    #     # "/raid/datasets/207file_SDF_nitfi_normed"
    #     ]

    # new_scale: List[float] = [0.7, 0.7, 1]
    from data_factory.three_d_slices_factory import DataFactory
    data_factory = DataFactory(
        # image_train_dir=[
        #     "changhai_norm",
        #     "changhai_pdac",
        #     "fudan_pdac",
        #     "100norm",
        # ],
        # mask_pancreas_dir = [
        #     "changhai_norm",
        #     "changhai_pdac",
        #     "fudan_pdac",
        #     "100norm",
        # ]
    )
    from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )
    imtrans=EnsureChannelFirst()
    transform = RandSpatialCrop(
                            output_size=(args.spatial_size, args.spatial_size, args.Z_size), 
                            # crop_size=(self.crop_size, self.crop_size, args.Z_size),
                            # gt_pancreas_location=Z_location, 
                            has_gt=True,
                            # stride_slice=self.stride_slice,
                            # with_slice_ids = args.with_slice_ids,
                            # get_negative = args.get_negative_sample,
                            # rand_rotate=True,
                            # rand_flip=True,
                            # rand_Z_flip=args.rand_Z_flip,
                            rescale_niftii=True,
                            # downscale_2d=args.downscale_2d,
                            new_scale=[0.7,0.7,1],
                        )
    
    data_factory.prepare_data_typical_3d() #prefetch_factor=0, train_val_rate=0.9, 
                                        #  imtrans=EnsureChannelFirst()
                            # )
    loader = LoadImage(image_only=True)
    from monai.data import MetaTensor
    ### error info
    # 2025-03-18 23:40:21,475 - ERROR - Error in get_main_image /raid/datasets/part2503/nnunet_changhai_norm/A_heart_kidney_liver/case_0023_0000.nii.gz. 
    # Expected 4D or 5D (batch mode) tensor with possibly 0 batch size and other non-zero dimensions for input, but got: [1, 384, 384, 0]
    # for idx_train, batch_data in enumerate(tqdm(data_factory.train_loader)):
    
    for mask_folder, image_folder in zip([
        "/raid/datasets/nc_val_sets/beijingold/Mask_A_SDF_nifti_normed",
        # "/raid/datasets/part2503/nnunet_changhai_norm/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_changhai_pdac/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_fudan_pdac/A_heart_kidney_liver",
    ],[
        "/raid/datasets/nc_val_sets/beijingold/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_changhai_norm/A",
        # "/raid/datasets/part2503/nnunet_changhai_pdac/A",
        # "/raid/datasets/part2503/nnunet_fudan_pdac/A",
    ]):
        basenames = sorted([os.path.basename(f) for f in glob(os.path.join(mask_folder, f"*.nii.gz"))])
        
        for basename in basenames:
            file_paths = [
            f"{mask_folder}/{basename}",
            f"{image_folder}/{basename}"
            ]
            for file_path in file_paths:
                data = loader(file_path)
                meta_tensor = MetaTensor(data, meta=data.meta)
                # import pdb; pdb.set_trace()
                # filename = batch_data[0].meta["filename_or_obj"][0]
                # item_size = [item.shape for item in batch_data]
                # import pdb; pdb.set_trace()
                transformed_data = imtrans(meta_tensor)
                logger_debug.info(f"{file_path}: {transformed_data.shape}")
                try:
                    item1 = transform(transformed_data)
                    logger_debug.info(f"{file_path} after transform: {item1[0].shape}")
                # item2 = transform(batch_data[0])
                except Exception as e:
                    logger_debug.info(f"{file_path} has error! {e}")

    idistuils.finalize()

