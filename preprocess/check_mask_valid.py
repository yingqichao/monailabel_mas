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
    file_handler = logging.FileHandler("./debug.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False


    def get_roi(img):
        """
        input shape should be C, H, W, S, without batch!
        """

        collapsed_mask = img[0]
        # Find the first and last indices in each dimension where the sum is >= threshold
        h_sum = collapsed_mask.sum(dim=(1, 2))
        w_sum = collapsed_mask.sum(dim=(0, 2))
        s_sum = collapsed_mask.sum(dim=(0, 1))

        thresh = 10 #args.min_tumor_size_required
        h_indices = torch.nonzero(h_sum >= thresh).squeeze()
        w_indices = torch.nonzero(w_sum >= thresh).squeeze()
        s_indices = torch.nonzero(s_sum >= thresh).squeeze()

        # Get the first and last indices for each dimension
        h_min, h_max = h_indices[0].item(), h_indices[-1].item()
        w_min, w_max = w_indices[0].item(), w_indices[-1].item()
        s_min, s_max = s_indices[0].item(), s_indices[-1].item()

        return (h_min, h_max), (w_min, w_max), (s_min, s_max)


    def rescale_nifti(img: torch.Tensor, new_scale: List[float], original_scale: List[float] = None, filename: str="PATH_NOT_PROVIDED"):
        """
        input shape should be B, C, H, W, S
        """
        img_size = img.shape
        
        scale_factor = [o/n for o, n in zip(original_scale, new_scale)]
        img.data = F.interpolate(img.data, scale_factor=tuple(scale_factor), mode='trilinear', align_corners=False)
        ori_shape = img_size
        new_shape = img.data.shape[-3:]

        logger_debug.info(f"{filename} ori_scale: {original_scale}. new_scale: {new_scale}. ori_size: {ori_shape}. new_size: {new_shape}")


        return img


    image_dirs = [
        "/raid/datasets/207file/A_hrt_kid_liv_pan",
        # "/raid/datasets/184file/A_hrt_kid_liv_pan",
        # "/raid/datasets/origin/A_hrt_kid_liv_pan",
        # "/raid/datasets/207file/images_A2",
        ]
    # mask_dirs = [
    #     "/raid/datasets/origin/Mask_V",
    #     # "/raid/datasets/184file_SDF_nitfi_normed",
    #     # "/raid/datasets/207file_SDF_nitfi_normed"
    #     ]

    # new_scale: List[float] = [0.7, 0.7, 1]

    for image_dir in image_dirs:
        logger_debug.info(f"Start evaluating: {image_dir}")
        filenames = ["136A.nii.gz"]
        # filenames = sorted([os.path.basename(f) for f in glob(os.path.join(image_dir, f"*.nii.gz"))])
        for filename in tqdm(filenames):
            filepath = os.path.join(image_dir, filename) #"/raid/datasets/origin/Mask_A/13A.nii.gz"
            
            logger_debug.info(f"[BEGIN] processing {filepath}...")
            passed_affine, passed_shape = False, False

            try:
                nib_image = nib.load(filepath)
                affine = nib_image.affine
                original_scale = [abs(affine[0,0].item()), abs(affine[1,1].item()), abs(affine[2,2].item())]
                new_scale: List[float] = [0.7, 0.7, 1]
                image = torch.from_numpy(nib_image.get_fdata())
                img_size = image.shape
                image = image.unsqueeze(0)
                image = torch.where(image==7, 1., 0.)
                # import pdb; pdb.set_trace()
                image_flip = torch.flip(image.clone(), dims=[-1])
                for idx, image in enumerate([image, image_flip]):
                    image_rescale = rescale_nifti(img=image[None], 
                                                    original_scale=original_scale,
                                                    new_scale=new_scale, filename=filepath)
                    image_rescale = image_rescale[0]

                    roi = get_roi(image_rescale)
                    logger_debug.info(f"[{filepath}]: idx {idx}: ROI - {roi}")
            except Exception as e:
                logger_debug.info(f"{filepath} has error! {e}")
            

                
                
            

