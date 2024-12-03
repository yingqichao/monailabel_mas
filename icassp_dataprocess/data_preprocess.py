import os

from PIL import Image
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
# import cv2
# print(cv2.__version__)
import torch.nn as nn
import torchvision
import nibabel as nib
import torch.nn.functional as F
from tqdm import tqdm
import pandas as pd
## max~min: 3071~-1024
## liquid: -10~10
## air: -1000
## fat: -10~-90
## tissue: 20-50
## bone: >300
from scipy.ndimage import zoom

def window_adjust(data, w_width=250, w_center=50):
    val_min = w_center - (w_width / 2)
    val_max = w_center + (w_width / 2)

    data_adjusted = data.copy()
    data_adjusted[data < val_min] = val_min
    data_adjusted[data > val_max] = val_max

    return data_adjusted


def get_nifti_info(file_path):
    img = nib.load(file_path)
    dimensions = img.shape
    voxel_sizes = tuple(nib.affines.voxel_sizes(img.affine))
    return dimensions, voxel_sizes


def rescale_nifti(folder_path, output_path, scale_factors=[0.75, 0.75, 1.], remove_flag=False, skip_existing=False):
    if not remove_flag:
        remove_set = set()
    else:
        Z_location, remove_set = get_Z_location(folder_path)

    nifti_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
    
    for file_name in tqdm(nifti_files, desc="Processing files"):
        input_path = os.path.join(folder_path, file_name)
        basename = os.path.basename(input_path)
        save_path = os.path.join(output_path, basename)
        if basename in remove_set:
            if os.path.exists(save_path):
                print(f"found {save_path} that should be excluded, remove...")
                os.remove(save_path)
            continue
        else:
            
            if not skip_existing and os.path.exists(save_path):
                print(f"already exist {save_path}, skip...")
                continue
            else:
                if os.path.exists(save_path):
                    # print(f"found {save_path} that should be excluded, remove...")
                    os.remove(save_path)
                    
                # Load the NIfTI image
                img = nib.load(input_path)
                dimensions = img.shape
                voxel_sizes = tuple(nib.affines.voxel_sizes(img.affine))
                scale_factor = [scale_factors[idx]/item for idx, item in enumerate(voxel_sizes)]
                if dimensions[-1]==1:
                    scale_factor[-1] = 1
                # Get the data and the affine transformation
                data = img.get_fdata()
                affine = img.affine

                # Convert data to PyTorch tensor and move to GPU
                data_tensor = torch.from_numpy(data).unsqueeze(0).unsqueeze(0).float().cuda()

                # Resample the data using PyTorch
                resampled_data = F.interpolate(data_tensor, scale_factor=tuple(scale_factor), mode='trilinear', align_corners=False)
                
                # Move back to CPU and convert to numpy
                resampled_data = resampled_data.squeeze().cpu().numpy()
                
                # Create the new affine transformation
                new_affine = affine.copy()
                for idx in range(3):
                    new_affine[idx:idx+1, idx:idx+1] *= scale_factor[idx]
                
                # Create a new image with the scaled data and new affine
                new_img = nib.Nifti1Image(resampled_data, new_affine)
                
                # Save the new image
                nib.save(new_img, save_path)


def process_nifti_folder(folder_path, output_path="./image_info.csv"):
    if "origin" in folder_path:
        remove_set = set()
    else:
        Z_location, remove_set = get_Z_location(folder_path)

    data = []
    nifti_files = [f for f in os.listdir(folder_path) if f.endswith('.nii.gz')]
    
    for file_name in tqdm(nifti_files, desc="Processing files"):
        file_path = os.path.join(folder_path, file_name)
        basename = os.path.basename(file_name)
        if basename in remove_set:
            continue
        else:
            dimensions, voxel_sizes = get_nifti_info(file_path)
            data.append({
                'Filename': basename,
                'Dimensions': dimensions,
                'Pixel Dimensions': voxel_sizes
            })
    
    df = pd.DataFrame(data)

    df.to_csv(output_path, index=False)
    print(f"CSV file has been saved to {output_path}")


def get_Z_location(image_dir, csv_path='/raid/datasets/origin/Z_location.csv', remove_list_path="/raid/datasets/origin/delete_samples.txt"):
    remove_set = None
    with open(remove_list_path, "r") as f:
            files = f.readlines()
            remove_set = set([item.strip()+f"{'A' if 'A' in image_dir else 'V'}.nii.gz" for item in files])

    df = pd.read_csv(csv_path, sep=',')
    Z_location = {}
    for index, row in df.iterrows():
        columns = ['Mask X location', 'Mask Y location', 'Mask Z location']
        Z_location[row['Filename']] = {}
        for col in columns:
            z_col = row[col][1:-1]
            z_col = z_col.split(",")
            start_idx, end_idx = int(z_col[0]), int(z_col[1])
            interval = end_idx+1-start_idx
            if interval<=0:
                print(f"[Error in mask] {row}. skip..")
            else:
                Z_location[row['Filename']][col] = (start_idx, end_idx, interval)
    
    return Z_location, remove_set


def store_Z_location(image_dir='/raid/datasets/origin_normalized/Mask_A', output_path='./Z_location.csv', remove_list_path="/raid/datasets/origin/delete_samples.txt"):
    remove_set = None
    with open(remove_list_path, "r") as f:
            files = f.readlines()
            remove_set = set([item.strip()+f"{'A' if 'A' in image_dir else 'V'}.nii.gz" for item in files])

    data = []
    nifti_files = [f for f in os.listdir(image_dir) if f.endswith('.nii.gz')]
    
    for file_name in tqdm(nifti_files, desc="Processing files"):
        file_path = os.path.join(image_dir, file_name)
        basename = os.path.basename(file_name)
        if basename in remove_set:
            continue
        else:
            img = nib.load(file_path)
            dimensions = img.shape
            img = img.get_fdata()
            # voxel_sizes = tuple(nib.affines.voxel_sizes(img.affine))
            X_min = dimensions[0]
            for idx in range(dimensions[0]):
                if img[idx,...].sum()>0:
                    X_min = idx
                    break
            X_max = 0
            for idx in range(dimensions[0]-1,-1,-1):
                if img[idx,...].sum()>0:
                    X_max = idx
                    break
            Y_min = dimensions[1]
            for idx in range(dimensions[1]):
                if img[:, idx,...].sum()>0:
                    Y_min = idx
                    break
            Y_max = 0
            for idx in range(dimensions[1]-1,-1,-1):
                if img[:, idx,...].sum()>0:
                    Y_max = idx
                    break
            Z_min = dimensions[2]
            for idx in range(dimensions[2]):
                if img[:, :,  idx].sum()>0:
                    Z_min = idx
                    break
            Z_max = 0
            for idx in range(dimensions[2]-1,-1,-1):
                if img[:, :, idx].sum()>0:
                    Z_max = idx
                    break


            data.append({
                'Filename': basename,
                'Mask X location': (X_min, X_max),
                'Mask Y location': (Y_min, Y_max),
                'Mask Z location': (Z_min, Z_max),
                'Mask X Range': X_max-X_min,
                'Mask Y Range': Y_max-Y_min,
                'Mask Z Range': Z_max-Z_min,
                'Mask X percent': (X_max-X_min)/512,
                'Mask Y percent': (Y_max-Y_min)/512,
                'Mask Z percent': (Z_max-Z_min)/dimensions[-1],
            })
    
    df = pd.DataFrame(data)

    df.to_csv(output_path, index=False)
    print(f"CSV file has been saved to {output_path}")


def nii_gz_2_png_save_negative_slices(source_dir, sample_name, save_dir, type, valid_idx):
    res = []
    path = os.path.join(source_dir, sample_name)
    original_img = nib.load(path)

    original_np = original_img.get_fdata()
    if type == 'image':
        original_np = window_adjust(original_np)

    # import pdb;pdb.set_trace()
    positive_slices= set(valid_idx)

    for index in range(original_np.shape[2]):
        sliced_np = original_np[:, :, index:index+1]

        # Normalize data to 0-255 for image saving
        if index in positive_slices:
            # print(f"max==min in {path}. skip!")
            continue
        else:
            # norm_slice = (
            #         (slice - slice.min()) / (slice.max() - slice.min()) * 255).astype(
            #     np.uint8)

            # # Save slice as PNG image
            # norm_slice = Image.fromarray(norm_slice)
            # norm_slice.save(os.path.join(save_dir, f'{sample_name}_{index}.png'))
           
            ## only get index according to mask
            new_img = nib.Nifti1Image(sliced_np, affine=original_img.affine, header=original_img.header)
            new_img.header['dim'][3] = sliced_np.shape[2]

            nib.save(new_img, os.path.join(save_dir, f'{sample_name}_{index}.nii.gz'))
            res.append(index)
    
    return res

def nii_gz_2_png(source_dir, sample_name, save_dir, type, valid_idx: list=None, no_saving=False):

    res = []
    path = os.path.join(source_dir, sample_name)
    original_img = nib.load(path)

    original_np = original_img.get_fdata()
    if type == 'image':
        original_np = window_adjust(original_np)


    if valid_idx is None:
        valid_idx = range(original_np.shape[2])

    for index in valid_idx:
        sliced_np = original_np[:, :, index:index+1]

        # Normalize data to 0-255 for image saving
        if sliced_np.max()==sliced_np.min():
            # print(f"max==min in {path}. skip!")
            continue
        else:
            # norm_slice = (
            #         (slice - slice.min()) / (slice.max() - slice.min()) * 255).astype(
            #     np.uint8)

            # # Save slice as PNG image
            # norm_slice = Image.fromarray(norm_slice)
            # norm_slice.save(os.path.join(save_dir, f'{sample_name}_{index}.png'))
            if not no_saving:
                ## only get index according to mask
                new_img = nib.Nifti1Image(sliced_np, affine=original_img.affine, header=original_img.header)
                new_img.header['dim'][3] = sliced_np.shape[2]

                nib.save(new_img, os.path.join(save_dir, f'{sample_name}_{index}.nii.gz'))
            res.append(index)
    
    return res


# def nii_gz_crop_slices(source_dir, sample_name, save_dir, Z_location):

#     res = []
#     path = os.path.join(source_dir, sample_name)
#     original_img = nib.load(path)

#     original_np = original_img.get_fdata()

#     if valid_idx is None:
#         valid_idx = range(original_np.shape[2])


#     new_img = nib.Nifti1Image(sliced_np, affine=original_img.affine, header=original_img.header)
#     new_img.header['dim'][3] = sliced_np.shape[2]

#     nib.save(new_img, os.path.join(save_dir, f'{sample_name}'))
          


if __name__ == '__main__':
    import argparse
    # with tempfile.TemporaryDirectory() as tempdir:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--get_stat",
        action="store_true",
        required=False,
        help="Get stat from nibabel files",
    )
    parser.add_argument(
        "--gen_2d",
        action="store_true",
        required=False,
        help="Generate 2d slices in .nii.gz format",
    )
    parser.add_argument(
        "--no_mask",
        action="store_true",
        required=False,
        help="No mask",
    )
    parser.add_argument(
        "--normalize_3d",
        action="store_true",
        required=False,
        help="Normalize 3d.",
    )
    args = parser.parse_args()
    
    # An example for loading nii.gz file
    image_dir = "/raid/datasets/origin/images_A"
    mask_dir = "/raid/datasets/origin/Mask_A"
    
    Z_location, remove_set = get_Z_location(image_dir)

    ## main functions
    if args.gen_2d:
        print("Generating 2d data. please wait...")
        image_save_dir = '/raid/datasets/origin_negative_2d_slices/images_A'
        mask_save_dir = '/raid/datasets/origin_negative_2d_slices/Mask_A'
        if image_save_dir is not None:
            os.makedirs(image_save_dir, exist_ok=True)
        if mask_save_dir is not None:
            os.makedirs(mask_save_dir, exist_ok=True)

        for sample_name in tqdm(os.listdir(image_dir)):
            # import pdb;pdb.set_trace()
            valid_index = None
            if (not sample_name not in remove_set):
                if (mask_dir is not None):
                    valid_index = nii_gz_2_png(mask_dir, sample_name, mask_save_dir, 'mask', no_saving=True)
                nii_gz_2_png_save_negative_slices(image_dir, sample_name, image_save_dir, 'image', valid_idx=valid_index)


    if args.get_stat:
        print("Get stats. please wait...")
        store_Z_location()
        # process_nifti_folder(folder_path="/raid/datasets/184file/images_A")


    if args.normalize_3d:
        print("normalize_3d. please wait...")
        # rescale_nifti(remove_flag=False, folder_path="/raid/datasets/184file/images_A", output_path="/raid/datasets/184file_normalized/images_A")
        # rescale_nifti(remove_flag=False, folder_path="/raid/datasets/207file/images_A2", output_path="/raid/datasets/207file_normalized/images_A2")
        # rescale_nifti(remove_flag=True, folder_path="/raid/datasets/origin/images_A", output_path="/raid/datasets/origin_normalized/images_A")
        # rescale_nifti(remove_flag=True, folder_path="/raid/datasets/origin/Mask_A", output_path="/raid/datasets/origin_normalized/Mask_A")
        rescale_nifti(remove_flag=True, skip_existing=True, folder_path="/raid/datasets/origin_negative_2d_slices/images_A", output_path="/raid/datasets/origin_negative_normalized/images_A")
        # rescale_nifti(remove_flag=False, folder_path="/raid/datasets/184_origin_organ_segmentation", output_path="/raid/datasets/184file_normalized_organ_segmentation")
        # rescale_nifti(remove_flag=False, folder_path="/raid/datasets/425_origin_organ_segmentation", output_path="/raid/datasets/425file_normalized_organ_segmentation")


        # base_dir = '/raid/datasets/origin_slice_cropped'
        # os.makedirs(base_dir, exist_ok=True)
        # image_save_dir = os.path.join(base_dir, 'images_A')
        # os.makedirs(image_save_dir, exist_ok=True)

        # for sample_name in tqdm(os.listdir(image_dir)):
        #     if sample_name not in remove_set:
        #         nii_gz_crop_slices(mask_dir, sample_name, image_save_dir)




    





