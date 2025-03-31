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
    file_handler = logging.FileHandler("./mask_error_beijing_new.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False

    def get_roi(img: torch.Tensor):
        """
        input shape should be C, H, W, S, without batch!
        """
        thresh = 20

        collapsed_mask = img[0]
        # Find the first and last indices in each dimension where the sum is >= threshold
        h_sum = collapsed_mask.sum(dim=(1, 2))
        w_sum = collapsed_mask.sum(dim=(0, 2))
        s_sum = collapsed_mask.sum(dim=(0, 1))

        h_indices = torch.nonzero(h_sum >= thresh).squeeze()
        w_indices = torch.nonzero(w_sum >= thresh).squeeze()
        s_indices = torch.nonzero(s_sum >= thresh).squeeze()

        # Get the first and last indices for each dimension
        h_min, h_max = h_indices[0].item(), h_indices[-1].item()
        w_min, w_max = w_indices[0].item(), w_indices[-1].item()
        s_min, s_max = s_indices[0].item(), s_indices[-1].item()

        if h_max-h_min<=8:
            logger_debug.info(f"not enough h: {h_max} {h_min}")
        if w_max-w_min<=8:
            logger_debug.info(f"not enough w: {w_max} {w_min}")
        if s_max-s_min<=8:
            logger_debug.info(f"not enough s: {s_max} {s_min}")
        assert (h_max-h_min>8) and (w_max-w_min>8) and (s_max-s_min>8), "consider delete sample"
        return (h_min, h_max), (w_min, w_max), (s_min, s_max)

    

    image_dirs = [
        # "/raid/datasets/origin/Mask_A",
        # "/raid/datasets/207_mask_part",
        "/raid/datasets/origin/Mask_V_SDF_nifti_normed",
        # "/raid/datasets/207_mask_part_SDF_nifti_normed",
        ]
    out_dirs = [
        "/raid/datasets/207_mask_part_SDF_nifti_normed",
        # "/raid/datasets/184file_SDF_nitfi_normed",
        # "/raid/datasets/207file_SDF_nitfi_normed"
        ]

    new_scale: List[float] = [0.7, 0.7, 1]

    for image_dir, out_dir in zip(image_dirs, out_dirs):
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(image_dir, f"*.nii.gz"))])
        for filename in tqdm(filenames):
            filepath = os.path.join(image_dir, filename) #"/raid/datasets/origin/Mask_A/13A.nii.gz"
            output_path = os.path.join(out_dir, filename)
            try:
                mask = nib.load(filepath)
                mask = torch.from_numpy(mask.get_fdata()[None])
                mask = torch.sigmoid(mask)
                get_roi(img=mask)
            except Exception as e:
                logger_debug.info(f"[MASK ERROR] {filepath}: {e}")

