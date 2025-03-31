from nibabel.nifti1 import Nifti1Image
import torch
import numpy as np
from totalsegmentator.python_api import totalsegmentator
import os
from glob import glob
from tqdm import tqdm
import nibabel as nib
import logging
import sys

if __name__ == '__main__':
    import argparse
    # with tempfile.TemporaryDirectory() as tempdir:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log_file",
        type=str,
        default="debug",
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        required=False,
        help="Force disable tensorboard for debugging",
    )
    args = parser.parse_args()
    print(f"log_file is {args.log_file}")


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
    file_handler = logging.FileHandler(f"./{args.log_file}.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False

    # base_dirs = [
    #     "/raid/datasets/184file",
    #     "/raid/datasets/207file",
    #     "/raid/datasets/origin",
    #     ]
    image_dirs = [
        # "/raid/datasets/part2503/100norm/nnunet_nifti/A_phase",
        "/raid/datasets/dataset_beijing/beizhong_old/images_A",
        # "/raid/datasets/part2503/nnunet_changhai_norm/A",
        # "/raid/datasets/part2503/nnunet_changhai_pdac/A",
        # "/raid/datasets/part2503/nnunet_fudan_pdac/A",
        ]
    # mask_dir = os.path.join(base_dir, 'Mask_A2')
    out_dirs = [
        # "/raid/datasets/part2503/100norm/nnunet_nifti/A_phase_heart_kidney_liver",
        "/raid/datasets/dataset_beijing/beizhong_old/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_changhai_norm/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_changhai_pdac/A_heart_kidney_liver",
        # "/raid/datasets/part2503/nnunet_fudan_pdac/A_heart_kidney_liver",
        ]

    for image_dir, out_dir in zip(image_dirs, out_dirs):
        os.makedirs(out_dir, exist_ok=True)
        try:
            filenames = sorted([os.path.basename(f) for f in glob(os.path.join(image_dir, f"*.nii.gz"))])
            # images = [os.path.join(image_dir, filename) for filename in filenames]

            values = {
                    'heart': 51,
                    'spleen': 1,
                    'kidney_right': 2,
                    'kidney_left': 3,
                    'pancreas': 7,
                }
            with open(f"{out_dir}/location_and_intensity.txt", "w") as f:
                # f.writelines(['heart_loc','spleen_loc','kidney_right_loc','kidney_left_loc',
                #               'heart_inten','spleen_inten','kidney_right_inten','kidney_left_inten'])
                f.writelines(['filename,bbx,intensity\n'])
                for filename in tqdm(filenames):
                    input_path = os.path.join(image_dir, filename)
                    output_path = os.path.join(out_dir, filename)
                    if not args.resume or not os.path.exists(output_path):
                        seg_img: Nifti1Image = totalsegmentator(input_path, 
                                                                output_path, 
                                                                ml=True, 
                                                                device="gpu:0",
                                                                roi_subset=list(values.keys()), 
                                                                verbose=True)
                        logger_debug.info(f"processed {input_path}. saved at {output_path}")
                    
                    ## save results in file
                    img: torch.Tensor = torch.from_numpy(nib.load(input_path).get_fdata()).cuda()
                    mask: torch.Tensor = torch.from_numpy(nib.load(output_path).get_fdata()).cuda()
                    
                    info_dict = {}
                    for k, v in values.items():
                        try:
                            threshold = 10
                            # Find the first and last indices in each dimension where the sum is >= threshold
                            h_sum = (mask==v).sum(dim=(1, 2))
                            w_sum = (mask==v).sum(dim=(0, 2))
                            s_sum = (mask==v).sum(dim=(0, 1))

                            h_indices = torch.nonzero(h_sum >= threshold).squeeze()
                            w_indices = torch.nonzero(w_sum >= threshold).squeeze()
                            s_indices = torch.nonzero(s_sum >= threshold).squeeze()

                            # Get the first and last indices for each dimension
                            h_min, h_max = h_indices[0].item(), h_indices[-1].item()
                            w_min, w_max = w_indices[0].item(), w_indices[-1].item()
                            s_min, s_max = s_indices[0].item(), s_indices[-1].item()

                            intensity: torch.Tensor = (img[mask==v]).sum()/(mask==v).sum()
                            intensity = intensity.item()

                            info_dict[k] = [(h_min, h_max), (w_min, w_max), (s_min, s_max), intensity]
                        except Exception as e:
                            logger_debug.info(f"[ERROR] {filename} {k} has error. info: {e}")

                    bbx_inten_info = f"{filename},{info_dict}"
                    f.writelines([f"{bbx_inten_info}\n"])
                    logger_debug.info(f"writed record {bbx_inten_info}")
        except Exception as e:
            logger_debug.info(f"[ERROR in the whole process please check] dir: {image_dir}. file: {filename}. Error info: {e}")
            continue










