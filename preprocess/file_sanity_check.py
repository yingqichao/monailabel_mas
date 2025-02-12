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
    file_handler = logging.FileHandler("./sanity_check_V_adjust.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False

    def compute_sdf(img_gt: np.ndarray, out_shape=None):
        """
        compute the signed distance map of binary mask
        input: segmentation, shape = (batch_size, x, y, z)
        output: the Signed Distance Map (SDM)
        sdf(x) = 0; x in segmentation boundary
                -inf|x-y|; x in segmentation
                +inf|x-y|; x out of segmentation
        normalize sdf to [-1,1]
        """

        img_gt = img_gt.astype(np.uint8)
        out_shape = img_gt.shape
        normalized_sdf = -20*np.ones(out_shape)

        for b in range(out_shape[0]): # batch size
            posmask = img_gt[b]
            for d in range(out_shape[-1]):
                posmask = img_gt[b, ..., d:d+1].astype(bool)
                if posmask.any():
                    negmask = ~posmask
                    posdis = distance(posmask)
                    negdis = distance(negmask)
                    logger_debug.info(f"slice {d} - max posdis: {posdis.max()}. max negdis: {negdis.max()}")
                    # import pdb;pdb.set_trace()
                    posdis = np.clip(posdis, 0, 20)
                    negdis = np.clip(negdis, 0, 20)
                    boundary = skimage_seg.find_boundaries(posmask, mode='inner').astype(np.uint8)
                    # sdf = (negdis-np.min(negdis))/(np.max(negdis)-np.min(negdis)) - (posdis-np.min(posdis))/(np.max(posdis)-np.min(posdis))
                    sdf = posdis-negdis
                    logger_debug.info(f"slice {d} - max sdf: {sdf.max()}. min sdf: {sdf.min()}")
                    
                    sdf[boundary==1] = 0
                    normalized_sdf[b, ..., d:d+1] = sdf
                    # assert np.min(sdf) == -1.0, logger_debug.info(np.min(posdis), np.max(posdis), np.min(negdis), np.max(negdis))
                    # assert np.max(sdf) ==  1.0, logger_debug.info(np.min(posdis), np.min(negdis), np.max(posdis), np.max(negdis))

        return normalized_sdf
    

    image_dirs = [
        "/raid/datasets/origin/images_V",
        # "/raid/datasets/207_mask_part",
        # "/raid/datasets/184file/images_A",
        # "/raid/datasets/207file/images_A2",
        ]
    mask_dirs = [
        "/raid/datasets/origin/Mask_V",
        # "/raid/datasets/184file_SDF_nitfi_normed",
        # "/raid/datasets/207file_SDF_nitfi_normed"
        ]

    # new_scale: List[float] = [0.7, 0.7, 1]

    for image_dir, mask_dir in zip(image_dirs, mask_dirs):
        filenames = ["52V.nii.gz"]
        # filenames = sorted([os.path.basename(f) for f in glob(os.path.join(image_dir, f"*.nii.gz"))])
        for filename in tqdm(filenames):
            filepath = os.path.join(image_dir, filename) #"/raid/datasets/origin/Mask_A/13A.nii.gz"
            filepath_mask = os.path.join(mask_dir, filename)

            logger_debug.info(f"[BEGIN] processing {filepath}...")
            passed_affine, passed_shape = False, False

            try:
                image = nib.load(filepath)
                mask = nib.load(filepath_mask)
                passed_affine, passed_shape = False, False

                affine_image: np.array = image.affine
                affine_mask: np.ndarray = mask.affine
                affine_image_list = [abs(affine_image[0,0].item()), abs(affine_image[1,1].item()), abs(affine_image[2,2].item())]
                affine_mask_list = [abs(affine_mask[0,0].item()), abs(affine_mask[1,1].item()), abs(affine_mask[2,2].item())]
                logger_debug.info(f"[{filepath}]: AFFINE {affine_image_list} -> {affine_mask_list}")

                if all([abs(a-b)<0.1 for a, b in zip(affine_image_list, affine_mask_list)]):
                     logger_debug.info(f"[{filepath}]: Passed AFFINE sanity check")
                     passed_affine = True
                else:
                    logger_debug.info(f"[{filepath}]: FATAL ERROR in AFFINE sanity check !!!")
                
                # image = image.get_fdata()[None]
                # mask = mask.get_fdata()[None]
                image_shape = image.shape
                mask_shape = mask.shape
                logger_debug.info(f"[{filepath}]: SHAPE {image_shape} -> {mask_shape}")

                if all([abs(a-b)<1 for a, b in zip(image_shape, mask_shape)]):
                     logger_debug.info(f"[{filepath}]: Passed SHAPE sanity check")
                     passed_shape = True
                else:
                    logger_debug.info(f"[{filepath}]: FATAL ERROR in SHAPE sanity check !!!")

            except Exception as e:
                logger_debug.info(f"{filepath} has error! {e}")

            if (not passed_shape) or (not passed_affine):
                affine_mask[2,2] = affine_image[2,2]
                mask_numpy = mask.get_fdata()
                new_mask = nib.Nifti1Image(mask_numpy, affine_mask)
                # import pdb;pdb.set_trace()
                nib.save(new_mask, filepath_mask)
                logger_debug.info(f"[END] saved {filepath_mask}")
                
            

