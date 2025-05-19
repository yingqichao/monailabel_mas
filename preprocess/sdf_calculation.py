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
    file_handler = logging.FileHandler("./archived_logs/preprocess/sdf_beijing_A.log", mode='w')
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
        "/raid/datasets/nc_val_sets/beijing/masks_A",
        # "/raid/datasets/207_mask_part",
        # "/raid/datasets/184file/images_A",
        # "/raid/datasets/207file/images_A2",
        ]
    out_dirs = [
        "/raid/datasets/nc_val_sets/beijing/A_SDF_nifti_normed",
        # "/raid/datasets/184file_SDF_nitfi_normed",
        # "/raid/datasets/207file_SDF_nitfi_normed"
        ]

    new_scale: List[float] = [0.7, 0.7, 1]

    for image_dir, out_dir in zip(image_dirs, out_dirs):
        os.makedirs(out_dir, exist_ok=True)
        # filenames = ["52V.nii.gz"]
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(image_dir, f"*.nii.gz"))])
        for filename in tqdm(filenames):
            filepath = os.path.join(image_dir, filename) #"/raid/datasets/origin/Mask_A/13A.nii.gz"
            output_path = os.path.join(out_dir, filename)

            logger_debug.info(f"[BEGIN] processing {filepath}...")
            # if os.path.exists(output_path):
            #     logger_debug.info(f"already had {output_path}, skip.")
            #     continue
            try:
                mask = nib.load(filepath)
                affine: np.ndarray = mask.affine
                original_scale = [abs(affine[0,0].item()), abs(affine[1,1].item()), abs(affine[2,2].item())]
                logger_debug.info(f"Scale: {original_scale} -> {new_scale}")
                
                mask = mask.get_fdata()[None]
                ori_shape = mask.shape
                
                scale_factor = [o/n for o, n in zip(original_scale, new_scale)]
                mask = F.interpolate(torch.from_numpy(mask)[None], scale_factor=tuple(scale_factor), mode='trilinear', align_corners=False)
                mask = torch.where(mask>0.5, 1, 0)[0].numpy()
                new_shape = mask.shape
                logger_debug.info(f"Shape: {ori_shape} -> {new_shape}")

                # import pdb;pdb.set_trace()
                normalized_sdf: np.ndarray = compute_sdf(img_gt=mask)[0].astype(float)

                affine[0,0] *= (new_scale[0]/abs(affine[0,0]))
                affine[1,1] *= (new_scale[1]/abs(affine[1,1]))
                affine[2,2] *= (new_scale[2]/abs(affine[2,2]))

                new_img = nib.Nifti1Image(normalized_sdf, affine)
                # import pdb;pdb.set_trace()
                nib.save(new_img, output_path)
                logger_debug.info(f"[END] saved {output_path}")
            except Exception as e:
                logger_debug.info(f"{filepath} has error! {e}")

