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

import json
from utils.util import read_json_to_dict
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
        from data_factory.sample_manager import SampleManager
        self.sample_manager = SampleManager()

        self.image_train_dir = [
            # "beijing", 
            "beijing", 
            # "207"
        ]

        # self.mask_train_dir = [
        #     os.path.join(self.training_image_dir, f'Mask_{args.phase}')
        # ]

        # self.mask_pancreas_dir = [
        #     "425", 
        #     # "184", 
        #     # "207"
        # ]
        

        ###### validation materials
        self.image_val_dir=[
            #    "184", 
            #    "207"
            ]
        
        # self.mask_pancreas_val_dir = [
        #     "184", 
        #     "207"
        # ]
        
        ###### testing materials
        self.image_test_dir=[
            #    "184", "207"
            ]
        
        # self.mask_pancreas_test_dir = [
        #     # "184", "207"
        # ]

        ## TODO: kuosan / should be a novel class

        self.gt_json = {
            "425": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_425_metadata_true.json"),
            "184": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_184_metadata_true.json"),
            "207": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_207_metadata.json"),
            "beijing": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_beijing_metadata_updated.json"),
            "guangzhou": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_guangzhou_metadata_updated.json"),

        }

        

    def prepare_data_typical_3d(self, 
                                use_same_distribution: bool = False,
                                train_val_rate: float = 1.):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        self.use_kpi_dataset = True

        """
        dataset preparation (train/val dataset all come from Z_location now because some files should not be included.)
        """
       
        remove_set: set
        
        ### SPLIT origin INTO TRAINING and KPI DATASET
        images_train, images_val = [], []
        # segs_train, segs_val = [], []
        segs_pancreas_train, segs_pancreas_val = [], []

        logger.info(f"[DATASET GENERATION] PREPARING TRAINING SET AND EVAL SET FROM 425 (ORIGIN)...")
        
        ### get train material (or train+val if we use the same distribution)
        image_train_val_dir = self.image_train_dir
        if use_same_distribution:
            image_train_val_dir += self.image_val_dir

        for idx_dataset, dataset_name in enumerate(image_train_val_dir):
            # folder_name = self.sample_manager.image_path[dataset_name]
            
            # filenames = sorted([os.path.basename(f) for f in glob(os.path.join(folder_name, f"*.{self.file_format}"))])
            filenames = sorted([os.path.join(self.sample_manager.image_path[item["set"] if item["set"] not in ["beijingold", "setxiehe"] else "beijing"],item["original_name"]) for item in self.gt_json[dataset_name].values()])
            pancreas_filenames = sorted([os.path.join(self.sample_manager.mask_pancreas_path[item["set"] if item["set"] not in ["beijingold", "setxiehe"] else "beijing"],item["original_name"]) for item in self.gt_json[dataset_name].values()])
            logger.info(f"GOT IMAGES: {len(filenames)}")
            # filenames = list(filter(lambda x: x not in self.sample_manager.ood_sample[dataset_name], filenames))    ## remove files that are considered ood
            # filenames = list(filter(lambda x: x not in self.sample_manager.error_sample[dataset_name][args.phase], filenames))    ## remove files that are considered ood
            # filenames = list(filter(lambda x: x not in self.sample_manager.tumor_too_small_sample[dataset_name], filenames))    ## remove files that are considered ood

            for idx, (filename, pancreas_filename) in enumerate(zip(filenames,pancreas_filenames)):
                # if self.use_kpi_dataset:
                #     is_val = filename in self.sample_manager.kpi_sample[dataset_name]
                # else:
                #     is_val = idx>0.5*len(filenames)
              
                is_val = (idx>train_val_rate*len(filenames)) and use_same_distribution
                if is_val:
                    images_val.append(filename)
                    # segs_val.append(os.path.join(self.sample_manager.mask_path[dataset_name], filename))
                    segs_pancreas_val.append(pancreas_filename)
                else:
                    images_train.append(filename)
                    # segs_train.append(os.path.join(self.sample_manager.mask_path[dataset_name], filename))
                    segs_pancreas_train.append(pancreas_filename)

        if not use_same_distribution:
            for idx, dataset_name in enumerate(self.image_val_dir):
                # folder_name = self.sample_manager.image_path[dataset_name]
                
                # filenames = sorted([os.path.basename(f) for f in glob(os.path.join(folder_name, f"*.{self.file_format}"))])
                filenames = sorted([os.path.join(self.sample_manager.image_path[item["set"] if item["set"] not in ["beijingold", "setxiehe"] else "beijing"],item["original_name"]) for item in self.gt_json[dataset_name].values()])
                pancreas_filenames = sorted([os.path.join(self.sample_manager.mask_pancreas_path[item["set"] if item["set"] not in ["beijingold", "setxiehe"] else "beijing"],item["original_name"]) for item in self.gt_json[dataset_name].values()])
                logger.info(f"GOT IMAGES: {len(filenames)}")
                # filenames = list(filter(lambda x: x not in self.sample_manager.ood_sample[dataset_name], filenames))    ## remove files that are considered ood
                # filenames = list(filter(lambda x: x not in self.sample_manager.error_sample[dataset_name][args.phase], filenames))    ## remove files that are considered ood
                # filenames = list(filter(lambda x: x not in self.sample_manager.tumor_too_small_sample[dataset_name], filenames))    ## remove files that are considered ood

                for idx, (filename, pancreas_filename) in enumerate(zip(filenames,pancreas_filenames)):
                    images_val.append(filename)
                    # segs_val.append(os.path.join(self.sample_manager.mask_path[dataset_name], filename))
                    segs_pancreas_val.append(pancreas_filename)
                    
        ### for debugging
        # images_train = images_train[:10]
        # images_val = images_val[:10]
        ### packing seg masks (main, pancreas)
        segs_train_list, segs_val_list = [], []
        # segs_train_list.append(segs_train[:])
        # segs_val_list.append(segs_val[:])
        if args.pancreas:
            segs_train_list.append(segs_pancreas_train[:])
            segs_val_list.append(segs_pancreas_val[:])


        ### PREPARING TEST DATASET
        # if self.image_test_dir:
        #     logger.info(f"[DATASET GENERATION] PREPARING TEST SET...")
        #     images_test = []
        #     segs_pancreas_test = []
        #     segs_test_list = []
        #     if type(self.image_test_dir)==str:
        #         self.image_test_dir = [self.image_test_dir]

        #     for (image_test_dir, mask_pancreas_test_dir) in zip(self.image_test_dir, self.mask_pancreas_test_dir):
        #         filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*.{self.file_format}"))])
        #         images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

        #         ## pancreas mask
        #         segs_pancreas_test += [os.path.join(mask_pancreas_test_dir, filename) for filename in filenames_test]

        #     assert len(segs_pancreas_test)==len(images_test), (f"check mask length: {len(segs_pancreas_test)} vs {len(images_test)}")
            
        #     ## support a list of seg as masks: pancreas, tumor, etc.
        #     segs_test_list = []
        #     segs_test_list.append(segs_pancreas_test)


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
                            # with_slice_ids = args.with_slice_ids,
                            # get_negative = args.get_negative_sample,
                            # rand_rotate=True,
                            # rand_flip=True,
                            # rand_Z_flip=args.rand_Z_flip,
                            rescale_niftii=True,
                            # downscale_2d=args.downscale_2d,
                        ),
                ]
            )
        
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

            # if self.image_test_dir:

            #     # from monai.transforms import RandSpatialCrop
            #     test_imtrans = Compose(
            #         [
            #             # ScaleIntensity(), 
            #             EnsureChannelFirst(),
            #             # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            #             RandSpatialCrop(
            #                 output_size=(args.val_spatial_size, args.val_spatial_size, args.Z_size), 
            #                 # crop_size=(self.val_crop_size, self.val_crop_size, args.Z_size), 
            #                 # gt_pancreas_location=None, 
            #                 has_gt=False,
            #                 rescale_niftii=True,
            #             ),
            #         ]
            #     )
            #     # test_ds = ImageDataset(images_test[::self.test_sample_interval], transform=test_imtrans)
            #     test_ds = ImageDataset(images_test[::self.test_sample_interval], [item[::self.test_sample_interval] for item in segs_test_list], transform=test_imtrans, seg_transform=test_imtrans)
            #     test_loader = DataLoader(
            #         test_ds, 
            #         batch_size=1, 
            #         num_workers=2, 
            #         pin_memory=torch.cuda.is_available(),
            #         prefetch_factor=2
            # )


        logger.info(f"found training/val {len(images_train)}/{len(images_val)} images. mask can be zero, so len(masks) <= len(images).")
        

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
