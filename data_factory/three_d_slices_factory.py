import time
import logging
import os
import sys
import tempfile
from glob import glob
import math
from monai.data.meta_tensor import MetaTensor
import monai.losses
import nibabel as nib
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import monai
from monai.data import (
    # ImageDataset, 
    ArrayDataset, create_test_image_3d, decollate_batch, DataLoader
)
from modified_monai.dataset.dataset import ArrayDataset
from monai.inferers import sliding_window_inference
from monai.metrics import (
    DiceMetric, MeanIoU
)
from monai.transforms import (
    Activations,
    EnsureChannelFirst,
    AsDiscrete,
    Compose,
    LoadImage,
    RandRotate90,
    ScaleIntensity,
)
from monai.data.image_reader import (
    ImageReader,
    ITKReader,
    NibabelReader,
    NrrdReader,
    NumpyReader,
    PILReader,
    PydicomReader,
)
from monai.visualize import plot_2d_or_3d_image

from tqdm import tqdm
# import torch.distributed as dist
import ignite.distributed as idist
import ignite.distributed.utils as idistuils
from ignite.metrics import Accuracy
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from options.base_args import Args
from argparse import Namespace
import shutil
import seg_pancreas_argparse
from typing import Dict, List, Set
import copy
from modified_monai.utils.utils import (
    stitch_images, postprocess, copy_layer_params, compute_gaussian, compute_steps_for_sliding_window
)
from sample_factory.sample import (
    Batch_data
)
from modified_monai.dataset.image_dataset import (
    ImageDataset
)
import pandas as pd

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args


class DataFactory():

    def __init__(
        self
    ) -> None:
        """
        everything should be defined in args. so nothing needs to be passed
        """
        self.train_ds = None
        self.train_sampler = None 
        self.train_loader = None
        
        self.val_ds = None 
        self.val_loader = None
        
        self.test_ds = None
        self.test_loader = None
        
        self.negative_train_ds = None
        self.negative_train_loader = None
        self.negative_iter = None

        self.test_sample_interval = 10
        self.file_format="nii.gz"
        base_dir_default = os.path.join(args.dataset_basedir, "datasets/origin")
        self.training_image_dir = base_dir_default #if base_dir is None else base_dir

        ###### training materials
        ### GET IMAGE
        self.image_train_dir = os.path.join(self.training_image_dir, f'images_{args.phase}')

        ### GET MASK
        self.mask_train_dir = os.path.join(self.training_image_dir, f'Mask_{args.phase}')
        if args.enable_sdf:
            self.mask_train_dir = self.mask_train_dir + "_SDF_nifti_normed"
        # self.negative_dir='/raid/datasets/origin_negative_2d_slices/images_A'

        ### GET organ (here pancreas) MASK
        mask_pancreas_dir_default = os.path.join(self.training_image_dir, f"{args.phase}_hrt_kid_liv_pan")
        self.mask_pancreas_dir = mask_pancreas_dir_default
        
        self.image_test_dir=[
                os.path.join(args.dataset_basedir, f"datasets/184file/images_{args.phase}"),
                os.path.join(args.dataset_basedir, f"datasets/207file/images_{args.phase}"),
            ]
        
        self.mask_pancreas_test_dir = [
            os.path.join(args.dataset_basedir, f"datasets/184file/{args.phase}_hrt_kid_liv_pan"),
            os.path.join(args.dataset_basedir, f"datasets/207file/{args.phase}_hrt_kid_liv_pan"),
        ]

        #### DEFINE SAMPLES
        self.use_kpi_dataset = False
        self.kpi_dataset = {
            428, 432, 433, 
            434, 436, 437, 
            439, 442, 444,
            447, 450, 451, 
            453, 455, 457, 
            459, 460, 462,
            464, 465, 467, 
            468, 469,
        } if self.use_kpi_dataset else {}
        self.kpi_dataset = {str(item)+f"{args.phase}.{self.file_format}" for item in self.kpi_dataset}
        self.tumor_too_small_dataset = {
            434, 454, 79,
            101, 397, 454,
        }
        self.tumor_too_small_dataset = {str(item)+f"{args.phase}.{self.file_format}" for item in self.tumor_too_small_dataset}
        self.sample_error_dataset = {
            "A": {
                274, 87, 36, 69, 85, 111, 112, 116, 127, 184, 193, 205, 257, 271, 441, 443, 449, 
                231, 166, 284, 34, 72, 107, 351, 370, 376, 383, 385
            },
            "V": {
                6, 227,
                274, 87, 36, 69, 85, 111, 112, 116, 127, 184, 193, 205, 257, 271, 441, 443, 449, 
                231, 166, 284, 34, 72, 107, 351, 370, 376, 383, 385
            }
        }
        self.sample_error_dataset["A"] = {str(item)+f"A.{self.file_format}" for item in self.sample_error_dataset["A"]}
        self.sample_error_dataset["V"] = {str(item)+f"V.{self.file_format}" for item in self.sample_error_dataset["V"]}
        self.sample_ood_dataset = {
            1, 8, 9, 10, 23, 25, 33, 40, 42, 48, 49, 55, 56,
            58, 61, 65, 70, 71, 74, 78, 79, 81, 83, 86, 100,
            101, 104, 109, 134, 136, 
            164, 168, 177, 178, 186, 191, 199,
            208, 226, 228, 232, 234, 240, 244, 249,
            252, 254, 261, 265, 267, 268, 282, 287, 288, 290, 298, 300,
            308, 309, 316, 326, 331, 332, 336, 338, 341, 343, 344, 
            353, 355, 356, 367, 368, 374, 375, 377, 381, 382, 386, 388, 395, 398, 400,
            401, 403, 404, 405, 414, 419, 427, 429, 430, 431, 434, 440, 445, 446, 448,
            454, 458, 463, 466, 468,
        }
        self.sample_ood_dataset_207 = {
            124, 128, 214, 215, 218
        }
        self.sample_ood_dataset_184 = {
            
        }
        self.sample_ood_dataset = {str(item)+f"{args.phase}.{self.file_format}" for item in self.sample_ood_dataset}
        self.sample_ood_dataset_207 = {str(item)+f"{args.phase}.{self.file_format}" for item in self.sample_ood_dataset_207}
        self.sample_ood_dataset_184 = {str(item)+f"{args.phase}.{self.file_format}" for item in self.sample_ood_dataset_184}

        self.kpi_dataset_207 = {
            # "6A", "8A", "9A", "17A", "27A", "28A", "31A",
            122, 129, 173, 197, 214,
            123, 144, 174, 201, 215,
            124, 160, 182, 203, 218,
            128, 166, 195, 207, 223,
        } if args.phase=='A' else {}
        self.kpi_dataset_207 = {str(item)+f"{args.phase}.{self.file_format}" for item in self.kpi_dataset_207}

        

    def prepare_data_typical_3d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        """
        dataset preparation (train/val dataset all come from Z_location now because some files should not be included.)
        """
        # Z_location, remove_set = self.get_Z_location()
        # Z_location: Dict[str, str]
        remove_set: set
        
        ### SPLIT origin INTO TRAINING and KPI DATASET
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_train_dir, f"*.{self.file_format}"))])
        logger.info(f"GOT MASKS: {len(filenames)}")
        # filenames = list(filter(lambda x: x in set(Z_location.keys()) and x not in remove_set, filenames))    ## remove files that are not in Z_location or in remove_set
        filenames = list(filter(lambda x: x not in self.sample_ood_dataset, filenames))    ## remove files that are considered ood
        logger.info(f"REMOVED SAMPLES due to OOD: {self.sample_ood_dataset}. REMAINING: {len(filenames)}")
        filenames = list(filter(lambda x: x not in self.sample_error_dataset[args.phase], filenames))    ## remove files that are considered ood
        logger.info(f"REMOVED SAMPLES due to IN DELETE TEXT: {self.sample_error_dataset[args.phase]}. REMAINING: {len(filenames)}")
        filenames = list(filter(lambda x: x not in self.tumor_too_small_dataset, filenames))    ## remove files that are considered ood
        logger.info(f"REMOVED SAMPLES due to IN TUMOR TOO SMALL: {self.tumor_too_small_dataset}. REMAINING: {len(filenames)}")


        
        images = [os.path.join(self.image_train_dir, filename) for filename in filenames]
        segs = [os.path.join(self.mask_train_dir, filename) for filename in filenames]
        segs_pancreas = [os.path.join(self.mask_pancreas_dir, filename) for filename in filenames]
        assert len(segs_pancreas)==len(segs), (f"check mask length: {len(segs_pancreas)} vs {len(segs)}")
        # segs_pancreas_train, segs_pancreas_val = segs_pancreas[:split_index], segs_pancreas[split_index:]
        images_train, images_val, segs_train, segs_val = [], [], [], []
        segs_pancreas_train, segs_pancreas_val = [], []

        logger.info(f"[DATASET GENERATION] PREPARING TRAINING SET AND EVAL SET FROM 425 (ORIGIN)...")
        for idx, filename in enumerate(filenames):
            if self.use_kpi_dataset:
                is_val = filename in self.kpi_dataset
            else:
                is_val = idx>0.9*len(filenames)
            if is_val:
                images_val.append(os.path.join(self.image_train_dir, filename))
                segs_val.append(os.path.join(self.mask_train_dir, filename))
                segs_pancreas_val.append(os.path.join(self.mask_pancreas_dir, filename))
            else:
                images_train.append(os.path.join(self.image_train_dir, filename))
                segs_train.append(os.path.join(self.mask_train_dir, filename))
                segs_pancreas_train.append(os.path.join(self.mask_pancreas_dir, filename))


        ### ADDITIONALLY ADDING KPI DATASET FROM TEST (GOLDEN)
        logger.info(f"[DATASET GENERATION] ADDING 207 GOLDEN SAMPLES INTO EVAL SET...")
        for filename in self.kpi_dataset_207:
            if filename in self.sample_ood_dataset_207:
                logger.info(f"SAMPLES is OOD: {filename}. Removed from eval set...")
                continue

            images_val.append(os.path.join(args.dataset_basedir, f"datasets/207file/images_{args.phase}", filename))
            if args.enable_sdf:
                segs_val.append(os.path.join(args.dataset_basedir, f"datasets/207file/Mask_{args.phase}_golden_SDF_nifti_normed", filename))
            else:
                segs_val.append(os.path.join(args.dataset_basedir, f"datasets/207file/Mask_{args.phase}_golden", filename))
            segs_pancreas_val.append(os.path.join(args.dataset_basedir, f"datasets/207file/{args.phase}_hrt_kid_liv_pan", filename))


        ### packing seg masks (main, pancreas)
        segs_train_list, segs_val_list = [], []
        segs_train_list.append(segs_train[:])
        segs_val_list.append(segs_val[:])
        if args.pancreas:
            segs_train_list.append(segs_pancreas_train[:])
            segs_val_list.append(segs_pancreas_val[:])


        ### PREPARING TEST DATASET
        if self.image_test_dir is not None:
            logger.info(f"[DATASET GENERATION] PREPARING TEST SET...")
            images_test = []
            segs_pancreas_test = []
            segs_test_list = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for (image_test_dir, mask_pancreas_test_dir) in zip(self.image_test_dir, self.mask_pancreas_test_dir):
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*.{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

                ## pancreas mask
                segs_pancreas_test += [os.path.join(mask_pancreas_test_dir, filename) for filename in filenames_test]

            assert len(segs_pancreas_test)==len(images_test), (f"check mask length: {len(segs_pancreas_test)} vs {len(images_test)}")
            
            ## support a list of seg as masks: pancreas, tumor, etc.
            segs_test_list = []
            segs_test_list.append(segs_pancreas_test)


        logger.info(f"[DATASET GENERATION] PREPARING DATA LOADERS...")
        if (args.task==args.TRAIN) or (args.task==args.EVAL):
            """
            training data loading. Include data aug
            """
            train_imtrans = Compose(
                [
                    # ScaleIntensity(),
                    EnsureChannelFirst(),
                    # RandSpatialCrop((args.spatial_size, args.spatial_size, 64), random_size=False),
                    # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
                    RandSpatialCrop(
                            output_size=(args.spatial_size, args.spatial_size, args.Z_size), 
                            # crop_size=(self.crop_size, self.crop_size, args.Z_size),
                            # gt_pancreas_location=Z_location, 
                            has_gt=True,
                            # stride_slice=self.stride_slice,
                            with_slice_ids = args.with_slice_ids,
                            get_negative = args.get_negative_sample,
                            rand_rotate=True,
                            rand_flip=True,
                            rand_Z_flip=args.rand_Z_flip,
                            rescale_niftii=True,
                            downscale_2d=args.downscale_2d,
                        ),
                ]
            )
            # train_segtrans = Compose(
            #     [
            #         EnsureChannelFirst(),
            #         # RandSpatialCrop((args.spatial_size, args.spatial_size, 64), random_size=False),
            #         # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            #         RandSpatialCrop(
            #                 output_size=(args.spatial_size, args.spatial_size, args.Z_size), 
            #                 # crop_size=(self.crop_size, self.crop_size, args.Z_size),
            #                 gt_pancreas_location=Z_location, 
            #                 stride_slice=self.stride_slice,
            #                 rand_rotate=True,
            #                 rand_flip=True,
            #             ),
            #     ]
            # )
            val_imtrans = Compose(
                [
                    # ScaleIntensity(), 
                    EnsureChannelFirst(),
                    RandSpatialCrop(
                            output_size=(args.val_spatial_size, args.val_spatial_size, args.Z_size), 
                            # crop_size=(self.val_crop_size, self.val_crop_size, args.Z_size), 
                            # gt_pancreas_location=Z_location, # if get_local_rank()==0 else None, 
                            has_gt=True,
                            # stride_slice=self.stride_slice, # if get_local_rank()==0 else None, 
                            rescale_niftii=True,
                        ),
                ]
            )
            # val_segtrans = Compose(
            #     [
            #         EnsureChannelFirst(),
            #         RandSpatialCrop(
            #                 output_size=(args.val_spatial_size, args.val_spatial_size, args.Z_size), 
            #                 # crop_size=(self.val_crop_size, self.val_crop_size, args.Z_size), 
            #                 gt_pancreas_location=Z_location, # if get_local_rank()==0 else None, 
            #                 stride_slice=self.stride_slice, # if get_local_rank()==0 else None, 
            #             ),
            #     ]
            # )

            ## if only eval, please also input whatever something for training ds.
            train_ds = ImageDataset(images_train[:], segs_train_list, transform=train_imtrans, seg_transform=train_imtrans)
            train_sampler = DistributedSampler(train_ds)
            # train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available())
            train_loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=2,
                pin_memory=True,
                sampler=train_sampler,
                drop_last=True,
                prefetch_factor=2
            )
            # create a validation data loader
            val_ds = ImageDataset(images_val[:], segs_val_list, transform=val_imtrans, seg_transform=val_imtrans)
            val_loader = DataLoader(
                val_ds, 
                batch_size=1, 
                num_workers=2, 
                pin_memory=torch.cuda.is_available(),
                prefetch_factor=2
            )

            if self.image_test_dir is not None:

                # from monai.transforms import RandSpatialCrop
                test_imtrans = Compose(
                    [
                        # ScaleIntensity(), 
                        EnsureChannelFirst(),
                        # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
                        RandSpatialCrop(
                            output_size=(args.val_spatial_size, args.val_spatial_size, args.Z_size), 
                            # crop_size=(self.val_crop_size, self.val_crop_size, args.Z_size), 
                            # gt_pancreas_location=None, 
                            has_gt=False,
                            rescale_niftii=True,
                        ),
                    ]
                )
                # test_ds = ImageDataset(images_test[::self.test_sample_interval], transform=test_imtrans)
                test_ds = ImageDataset(images_test[::self.test_sample_interval], [item[::self.test_sample_interval] for item in segs_test_list], transform=test_imtrans, seg_transform=test_imtrans)
                test_loader = DataLoader(
                    test_ds, 
                    batch_size=1, 
                    num_workers=2, 
                    pin_memory=torch.cuda.is_available(),
                    prefetch_factor=2
            )

        else:
            """
            data loading for visualization. No data aug
            """
            from monai.data.utils import pad_list_data_collate

            test_imtrans = Compose(
                [
                    EnsureChannelFirst(),
                    RandSpatialCrop(
                        output_size=(args.val_spatial_size, args.val_spatial_size, args.Z_size), 
                        # gt_pancreas_location=None, 
                        has_gt=False,
                        rescale_niftii=True,
                        visualize_all_clips=True
                    ),
                ]
            )
            train_ds = ImageDataset(images_train[::5], [item[::5] for item in segs_train_list], transform=test_imtrans, seg_transform=test_imtrans)
            train_sampler = DistributedSampler(train_ds)
            train_loader = DataLoader(
                train_ds,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                # pin_memory=True,
                sampler=train_sampler,
                drop_last=True,
                # prefetch_factor=2,
                collate_fn=pad_list_data_collate
            )
            val_ds = ImageDataset(images_val[::2], [item[::2] for item in segs_val_list], transform=test_imtrans, seg_transform=test_imtrans)
            val_sampler = DistributedSampler(val_ds)
            val_loader = DataLoader(
                val_ds,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                # pin_memory=True,
                sampler=val_sampler,
                drop_last=True,
                # prefetch_factor=2,
                collate_fn=pad_list_data_collate
            )
            test_ds = ImageDataset(images_test[::10], [item[::10] for item in segs_test_list], transform=test_imtrans, seg_transform=test_imtrans)
            test_sampler = DistributedSampler(test_ds)
            test_loader = DataLoader(
                test_ds,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                # pin_memory=True,
                sampler=test_sampler,
                drop_last=True,
                # prefetch_factor=2,
                collate_fn=pad_list_data_collate
            )



        logger.info(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        

        self.train_ds = train_ds
        self.train_sampler = train_sampler 
        self.train_loader = train_loader
        
        self.val_ds = val_ds 
        self.val_loader = val_loader
        
        self.test_ds = test_ds
        self.test_loader = test_loader
        
        self.negative_train_ds = negative_train_ds
        self.negative_train_loader = negative_train_loader

        if self.negative_train_loader is not None:
            logger.info("init negative iterator")
            self.negative_iter = iter(self.negative_train_loader)
        else:
            self.negative_iter = None

    
    def get_Z_location(self) -> tuple[Dict[str, str], Set[str]]:
        """
        get csv file specifying the filenames and related info, and the txt file specifying samples to exclude
        """
        # csv_path='/raid/datasets/origin/Z_location.csv', remove_list_path="/raid/datasets/origin/delete_samples.txt"
        csv_path = os.path.join(self.training_image_dir, "Z_location.csv")
        remove_list_path = os.path.join(self.training_image_dir, "delete_samples.txt")

        
        remove_set = None
        with open(remove_list_path, "r") as f:
                files = f.readlines()
                remove_set = set([item.strip()+f"{'A' if 'A' in self.image_train_dir else 'V'}.nii.gz" for item in files])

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


    """
    [deprecated] please load 3d as a whole and slice them as 2d
    """
    # def prepare_data_typical_2d(self):
    #     test_loader, test_ds = None, None
    #     negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
    #     negative_val_ds, negative_val_loader = None, None
        
    #     from monai.transforms import (
    #         RandSpatialCrop
    #     )
    #     reader = None if ".nii.gz" in self.file_format else PILReader

    #     filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_train_dir, f"*{self.file_format}"))])


    #     logger.info("train/val split according to patient id...")
    #     batch_names = set()
    #     for file in filenames:
    #         patient_id = file.split(".nii.gz")[0]
    #         batch_names.add(patient_id)

    #     sorted_batches = sorted(list(batch_names))
    #     split_index = math.ceil(len(sorted_batches) * args.train_rate)
    #     training_batches = set(sorted_batches[:split_index])
    #     test_batches = set(sorted_batches[split_index:])
        
    #     images_train, images_val, segs_train, segs_val = [], [], [], []
    #     for file in filenames:
    #         patient_id = file.split(".nii.gz")[0]
    #         if patient_id in training_batches:
    #             images_train.append(os.path.join(self.image_train_dir, file))
    #             segs_train.append(os.path.join(self.mask_train_dir, file))
    #         else:
    #             images_val.append(os.path.join(self.image_train_dir, file))
    #             segs_val.append(os.path.join(self.mask_train_dir, file))



    #     ## support a list of seg as masks: pancreas, tumor, etc.
    #     segs_train_list = []
    #     segs_train_list.append(segs_train)
    #     segs_val_list = []
    #     segs_val_list.append(segs_val)

    #     # images = [os.path.join(image_dir, filename) for filename in filenames]
    #     # segs = [os.path.join(mask_dir, filename) for filename in filenames]
    #     train_imtrans = Compose(
    #         [
    #             LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
    #             # ScaleIntensity(),
    #             RandSpatialCrop((args.spatial_size, args.spatial_size, 1), random_size=False),
    #             # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
    #         ]
    #     )
    #     train_segtrans = Compose(
    #         [
    #             LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
    #             # ScaleIntensity(),
    #             RandSpatialCrop((args.spatial_size, args.spatial_size, 1), random_size=False),
    #             # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
    #         ]
    #     )
    #     val_imtrans = Compose([
    #         LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
    #         # ScaleIntensity()
    #         ])
    #     val_segtrans = Compose([
    #         LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
    #         # ScaleIntensity()
    #         ])

    #     ## if only eval, please also input whatever something for training ds.
    #     train_ds = ArrayDataset(images_train, train_imtrans, segs_train_list, train_segtrans)
    #     train_sampler = DistributedSampler(train_ds)
    #     train_loader = DataLoader(
    #         train_ds, 
    #         batch_size=args.batch_size, 
    #         shuffle=False, 
    #         num_workers=2, 
    #         pin_memory=True,
    #         sampler=train_sampler,
    #         drop_last=True,
    #         prefetch_factor=2
    #         )
    #     val_ds = ArrayDataset(images_val, val_imtrans, segs_val_list, val_segtrans)
    #     val_loader = DataLoader(val_ds, batch_size=1, num_workers=2, pin_memory=torch.cuda.is_available())
       
    #     if self.negative_dir is not None:
    #         nagative_filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.negative_dir, f"*{self.file_format}"))])
    #         # nagative_filenames = list(set(nagative_filenames) - set(filenames))
    #         # import pdb;pdb.set_trace()
    #         negative_train, negative_val = [], []

    #         for file in nagative_filenames:
    #             patient_id = file.split(".nii.gz")[0]
    #             if patient_id in test_batches:
    #                 negative_val.append(os.path.join(self.negative_dir, file))
    #             else:
    #                 negative_train.append(os.path.join(self.negative_dir, file))

    #         negative_train_ds = ArrayDataset(negative_train, train_imtrans)
    #         negative_train_loader = DataLoader(
    #             negative_train_ds, 
    #             batch_size=args.batch_size, 
    #             shuffle=True, 
    #             num_workers=2, 
    #             pin_memory=True,
    #             drop_last=True,
    #             prefetch_factor=2
    #             )
    #         negative_val_ds = ArrayDataset(negative_val, val_imtrans)
    #         negative_val_loader = DataLoader(negative_val_ds, batch_size=1, num_workers=2, pin_memory=torch.cuda.is_available())

    #     if self.image_test_dir is not None:
    #         ###### testing
    #         images_test = []
    #         if type(self.image_test_dir)==str:
    #             self.image_test_dir = [self.image_test_dir]

    #         for image_test_dir in self.image_test_dir:
    #             filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
    #             images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

    #         test_ds = ArrayDataset(images_test[::1000], val_imtrans)
    #         test_loader = DataLoader(test_ds, batch_size=1, num_workers=2, pin_memory=torch.cuda.is_available())

    #     logger.info(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
    #     return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (negative_val_ds, negative_val_loader)

    

