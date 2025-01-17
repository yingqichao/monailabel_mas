# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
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

from modified_monai.utils.utils import (
    stitch_images, postprocess, copy_layer_params, divisable_2d, window_adjust, permute_2d,
    Batch_data, postprocess_overlay
)
import pandas as pd
from icassp_dataprocess.data_preprocess import get_Z_location

from modified_monai.dataset.image_dataset import (
    ImageDataset
)
import argparse
from torch.amp import autocast, GradScaler
from modified_monai.nets.Unet import UNet
from modified_monai.metrics.dce import DCE
from modified_monai.nets.util import (
    Wrap2p5D, WrapUpsample, WrapDownsample
)
import torch.nn.functional as F
import deepspeed
from deepspeed import DeepSpeedEngine
import shutil
from modified_monai.losses.focal_loss import FocalLoss
import options.options as option
from options.base_args import Args
import importlib
from utils.util import OrderedYaml, get_local_rank
from monai.data import NibabelWriter
import seg_pancreas_argparse
logger = seg_pancreas_argparse.logger
logger_debug = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
try:
    args: Args = seg_pancreas_argparse.args
    initial_args = seg_pancreas_argparse.initial_args
except Exception as e:
    from options.two_p5d.two_p5d_pe_448 import Args
    args = Args()
    initial_args = None
"""
exampled cmd for torchrun:
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port 10055 ./seg_pancreas.py --mode 3d --disable_tb --signature meta+norm+panc --normalized --metadata --pancreas
"""


import logging

class seg_pancreas_base():

    def init(
        self, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        
        print(f"[seg_pancreas_base Pseudo INIT] did nothing.")

    def __init__(
        self
    ) -> None:
        # Create the logger
        self.time_dict = {'rank': get_local_rank()}
        # torch.cuda.set_device(device)
        self.file_format=".nii.gz"
        if not args.disable_tb:
            self.writer = SummaryWriter()
        # self.bce_loss = nn.BCELoss().to(device)
        self.is_master_process = get_local_rank() == 0
        self.optimizers = []
        """
        task-related variables
        """
        self.global_training_step = 0
        self.float_type = torch.bfloat16 if args.enable_bf16 else torch.float16
        self.batch_data = Batch_data()
        self.base_dir = None
        self.image_dir = None
        self.mask_dir = None
        self.image_test_dir = None
        self.mask_pancreas_dir = None
        self.mask_pancreas_test_dir = None
        self.negative_dir = None
        self.learning_rate = None
        self.val_print_interval = None
        self.metadata_path = None

        self.tumor_wait_epochs = -1
        # self.stride_slice = 1
        self.test_sample_interval = 10
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

        """
        deepspeed related variables
        """
        self.client_sd = {}
        self.training_model_engine: DeepSpeedEngine = None
        self.val_mode_engine: DeepSpeedEngine = None


    def prepare_data(self):
        return self.prepare_data_typical_3d()
    

    def prepare_model(self):
        #### we need to in most times retain the shape of b*d, c, h, w to save casting
        """
        define normal model without any wrapper (e.g., deepspeed)
        """
        self.model = self.get_pytorch_model()
        
        # 只在训练时使用DDP，导出ONNX时不需要
        if not args.skip_data_prep:
            self.model = DistributedDataParallel(
                self.model.to(device), 
                device_ids=[device], 
                bucket_cap_mb=100, 
                find_unused_parameters=True
            )
        else:
            self.model = self.model.to(device)

        """
        loading ckpt for normal ckpt
        """
        # ckpt_loaded = False
        # import pdb;pdb.set_trace()
        ###### NOTE loading pytorch model using torch.load is useless, as it will be omitted by the deepspeed training engine
        # if (not args.enable_deepspeed) and (args.pretrain is not None and isinstance(args.pretrain, str)): 
        #    ckpt_loaded = self.load_model(torch_load=True)


        """
        using deepspeed
        """
        if args.enable_deepspeed:
            self.model = self.init_deepspeed_engine(mode="train" if not args.eval else "eval",
                                                    tag=args.pretrain)

        """
        init kpi
        """
        self.best_metric = 0.4
        self.best_metric_epoch = -1
        if args.pretrain is not None:
            try:
                if "forcesave" not in args.pretrain:
                    pretrain_metric = args.pretrain.split("_")[4]
                    self.best_metric = float(pretrain_metric)
                    logger.info(f"best metric set as {self.best_metric}")
                else:
                    self.best_metric = args.best_metric_manual
                    logger.info(f"best metric set as {self.best_metric}")
            except Exception as e:
                logger.info(f"best metric set error: {args.pretrain}. Forced save?")
               
        return self.model
    

    def prepare_losses(self):
        self.bce_with_logit_loss = nn.BCEWithLogitsLoss()#.to(device)
        self.l2_loss = nn.MSELoss()#.to(device)
        self.l1_loss = nn.L1Loss()#.to(device)
        self.focal_loss = FocalLoss(gamma=2.0, alpha=0.8)#.to(device)
        self.focal_masked_loss = FocalLoss(gamma=2.0, alpha=0.8)#.to(device)
        self.class_loss = self.bce_with_logit_loss 
        self.seg_loss = monai.losses.DiceLoss(sigmoid=True)#.to(device)
    
    def prepare_metadata(self):
        self.metadata_path = os.path.join(self.base_dir, "processed_test.csv")

        if os.path.exists(self.metadata_path):
            df = pd.read_csv(self.metadata_path, sep=',')  # Skip the second row

            labels_size, labels_G, labels_diag_kw = {}, {}, {}
            with open(os.path.join(self.base_dir, "key_words.txt"), "r") as f:
                res = f.readlines()
                key_words = res[0].split(",")

            for (key, size, G, labels) in zip(df.iloc[:, 1],df.iloc[:, 6],df.iloc[:, 7],df.iloc[:, 9].apply(lambda x: [int(item) for item in x.split(",")])):
                # logger.info(f"{key}, {size}, {G}, {labels}")
                try:
                    labels_size[key] = float(size)
                except ValueError as e:
                    labels_size[key] = 0.
                labels_G[key] = int(G)-1
                kw_dict = {}
                for idx, kw in enumerate(key_words):
                    kw_dict[kw] = float(labels[idx])
                labels_diag_kw[key] = kw_dict

            logger.info(f"[seg_pancreas_base.prepare_metadata] FILE FOUND: {self.metadata_path}.")

            return labels_size, labels_G, labels_diag_kw, key_words
        else:
            logger.info(f"[seg_pancreas_base.prepare_metadata] FILE NOT FOUND: {self.metadata_path}. RETURN NOTHING.")

            return None, None, None, None

    def prepare_optimizers(self):
        """
        optimizers for torchrun. deepspeed handles optimizers for you!
        """
        main_params, aux_params, pancreas_param, backbone_params = [], [], [], []
        for name, param in self.model.named_parameters():
            # logger.info(name)
            if "aux_" in name:
                aux_params.append(param)
            elif "pancreas" in name:
                pancreas_param.append(param)
            elif "main" in name:
                main_params.append(param)
            else:
                backbone_params.append(param)

        self.optimizers = []
        self.model_params = []
        self.scaler = GradScaler()
        if len(main_params)!=0:
            self.optimizer_main = torch.optim.Adam(main_params, self.learning_rate)
            self.model_params.append(main_params)
            # self.scaler_main = GradScaler()
            self.optimizers.append(self.optimizer_main)
            # self.scalers.append(self.scaler_main)
        if len(aux_params)!=0:
            self.optimizer_aux = torch.optim.Adam(aux_params, self.learning_rate)
            self.model_params.append(aux_params)
            # self.scaler_aux = GradScaler()
            self.optimizers.append(self.optimizer_aux)
            # self.scalers.append(self.scaler_aux)
        if len(pancreas_param)!=0:
            self.optimizer_pancreas = torch.optim.Adam(pancreas_param, self.learning_rate)
            self.model_params.append(pancreas_param)
            # self.scaler_pancreas = GradScaler()
            self.optimizers.append(self.optimizer_pancreas)
            # self.scalers.append(self.scaler_pancreas)
        if len(backbone_params)!=0:
            self.optimizer_backbone = torch.optim.Adam(backbone_params, self.learning_rate)
            self.model_params.append(backbone_params)
            # self.scaler_pancreas = GradScaler()
            self.optimizers.append(self.optimizer_backbone)
            # self.scalers.append(self.scaler_pancreas)
    
    def prepare_training_materials(self):
        """
        prepare :
        - dataset and loader
        - metric
        - post transform
        - loss
        - optimizers
        - model 
        NOTE: if prepare_training_materials is not called, please call prepare_model
        """
        base_dir_default = os.path.join(args.dataset_basedir, "datasets/origin_normalized" if args.normalized else "datasets/origin")
        self.base_dir = base_dir_default #if base_dir is None else base_dir

        self.image_dir = os.path.join(self.base_dir, 'images_A')
        self.mask_dir = os.path.join(self.base_dir, 'Mask_A')
        # self.negative_dir='/raid/datasets/origin_negative_2d_slices/images_A'

        mask_pancreas_dir_default = os.path.join(args.dataset_basedir, "datasets/425file_normalized_organ_segmentation" if args.normalized else "datasets/425_origin_organ_segmentation")
        self.mask_pancreas_dir = mask_pancreas_dir_default #if mask_pancreas_dir is None else mask_pancreas_dir

        self.file_format=".nii.gz"
        
        if args.normalized:
            self.image_test_dir=[
                    os.path.join(args.dataset_basedir, "datasets/184file_normalized/images_A"),
                    os.path.join(args.dataset_basedir, "datasets/207file_normalized/images_A2"),
                ]
            
            self.mask_pancreas_test_dir = [
                os.path.join(args.dataset_basedir, "datasets/184file_normalized_organ_segmentation"),
                os.path.join(args.dataset_basedir, "datasets/207file_normalized_organ_segmentation"),
            ]
        else:
            self.image_test_dir=[
                    os.path.join(args.dataset_basedir, "datasets/184file/images_A"),
                    os.path.join(args.dataset_basedir, "datasets/207file/images_A2"),
                ]
            
            self.mask_pancreas_test_dir = [
                os.path.join(args.dataset_basedir, "datasets/184_origin_organ_segmentation"),
                os.path.join(args.dataset_basedir, "datasets/207_origin_organ_segmentation"),
            ]

        """
        metadata
        """
        if args.metadata:
            self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
            logger.info(f"[seg_pancreas_2d INIT] meta_key_words {self.meta_key_words}")

        """
        dataset and data_loaders
        """
        positive_training_stuff, positive_val_stuff, test_stuff, negative_training_stuff, negative_val_stuff = self.prepare_data()
        self.train_ds, self.train_sampler, self.train_loader = positive_training_stuff
        self.val_ds, self.val_loader = positive_val_stuff
        self.test_ds, self.test_loader = test_stuff
        self.negative_train_ds, self.negative_train_loader = negative_training_stuff
        self.negative_val_ds, self.negative_val_loader = negative_val_stuff

        if self.negative_train_loader is not None:
            logger.info("init negative iterator")
            self.negative_iter = iter(self.negative_train_loader)
        else:
            self.negative_iter = None

        """
        metrices
        """
        self.dice_metric = {
            'main': DCE(include_background=True, reduction="mean", get_not_nans=False)
        }
        if args.pancreas:
            self.dice_metric['pancreas'] = DCE(include_background=True, reduction="mean", get_not_nans=False)

        self.model = self.prepare_model()

        """
        optimizers and losses
        """
        if not args.enable_deepspeed:
            self.prepare_optimizers()

        self.prepare_losses()   
        

    def window_adjust(self, inputs: list, w_width=250, w_min=-75, w_max=175):
        # import pdb;pdb.set_trace()
        for idx, item in enumerate(inputs):
            inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
            inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
            inputs[idx] = (inputs[idx]-w_min)/w_width
        
        return tuple(inputs)
    
    def divisable_2d(self,inputs: list):
        import torch.nn.functional as F

        for idx, item in enumerate(inputs):
            b, c, orih, oriw, s = inputs[idx].shape
            
            if orih%32!=0 or oriw%32!=0:
                newh = math.ceil(orih/32)*32
                neww = math.ceil(oriw/32)*32
                h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
                w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
                h, w = newh, neww

                inputs[idx] = F.pad(inputs[idx], (0,0,w_left,w_right,h_left,h_right,0,0,0,0), mode="replicate")

        return tuple(inputs)

    
    

    def window_adjust(self, inputs: list, w_width=250, w_min=-75, w_max=175):
        # import pdb;pdb.set_trace()
        for idx, item in enumerate(inputs):
            inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
            inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
            inputs[idx] = (inputs[idx]-w_min)/w_width
        
        return tuple(inputs)
    
    def divisable_2d(self,inputs: list):
        import torch.nn.functional as F

        for idx, item in enumerate(inputs):
            b, c, orih, oriw, s = inputs[idx].shape
            
            if orih%32!=0 or oriw%32!=0:
                newh = math.ceil(orih/32)*32
                neww = math.ceil(oriw/32)*32
                h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
                w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
                h, w = newh, neww

                inputs[idx] = F.pad(inputs[idx], (0,0,w_left,w_right,h_left,h_right,0,0,0,0), mode="replicate")

        return tuple(inputs)

    
    def nii_to_2d(self, inputs: list):
        for idx, item in enumerate(inputs):
            inputs[idx] = inputs[idx][..., 0]
        return tuple(inputs)
    

    def preprocessing(self, batch_data: list):
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=False)


    def preprocessing_with_labels(self, batch_data: list):
        # start_time = time.time()
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=True)
        # end_time1 = time.time()
        # self.time_dict['preprocess'] = end_time1-start_time
    

    """
        Output: loss, outputs, info
    """
    def inference_for_training(self, epoch):
        raise NotImplementedError("please implement inference_for_training")
    
    def inference_for_visualization(self, epoch):
        raise NotImplementedError("please implement inference_for_training")
    
    def inference_for_training_negative(self, epoch):
        raise NotImplementedError("please implement inference_for_training_negative")
    
    """
        Output: val_outputs (dice_metric automatically consumes metric)
    """
    def inference_for_validation(self):
        raise NotImplementedError("please implement inference_for_validation")
    
    """
        Output: test_outputs 
    """
    def inference_for_testing(self):
        raise NotImplementedError("please implement inference_for_testing")
    

    def plot_results(self, idx, epoch, suffix="", interval=10, rank="", batch_slicing=slice(None, None, 4), 
                     log_image_dir=None, name=None, batch_data=None):
        # import pdb;pdb.set_trace()
        # if kwargs is not None and len(kwargs)>0:
        #     kwargs = {k:v[::4] for k,v in kwargs.items()}
        self.plot_results_2d(idx=idx, epoch=epoch, suffix=suffix, interval=interval, 
                             batch_slicing=batch_slicing, rank=rank, log_image_dir=log_image_dir, name=name, batch_data=batch_data)


    ## deprecated
    # def next_negative_sample(self):
    #     try:
    #         negative_samples = next(self.negative_iter).to(device)
    #         if negative_samples.shape[0] != args.batch_size:
    #             logger.info("throw stop iteration")
    #             raise StopIteration("end of negative samples")
    #     except StopIteration as e:
    #         logger.info("refresh negative loader")
    #         self.negative_iter = iter(self.negative_train_loader)
    #         negative_samples = next(self.negative_iter).to(device)
    #         logger.info(f"refresh:{negative_samples.shape[0]}")
        
    #     return negative_samples
    
    def test_loop(self, epoch="infer"):
        logger.info(f"start testing for epoch {epoch}")
        self.model.eval()
        try:
            for idx_test, batch_data in enumerate(tqdm(self.test_loader, disable=not self.is_master_process)):
                # import pdb;pdb.set_trace()
                batch_data: list = [item.to(device) for item in batch_data]

                self.preprocessing(batch_data)

                self.inference_for_testing()

                # if get_local_rank() == 0:
                # import pdb;pdb.set_trace()
                self.plot_results(idx_test, epoch, interval=1, suffix="_test", rank=str(get_local_rank()))
                # dist.barrier()
        except Exception as e:
                logger.warn(e)
                logger.warn(f"TEST FAILED!! Epoch: {epoch}. Skip and continue..")


    def eval_loop(self, epoch=None):
        """
        change model engine to inference engine
        """
        if args.enable_deepspeed:
            self.model = self.init_deepspeed_engine(mode="eval", tag=None)
            self.model: DeepSpeedEngine

        logger.info(f"start evaluating for epoch {epoch}")
        self.model.eval()
        self.kpi_evalset: dict = {}

        ###### validation
        val_images = None
        val_labels = None
        val_outputs = None
        try:
            for idx_val, batch_data in enumerate(tqdm(self.val_loader, disable=not self.is_master_process)):
                batch_data: list = [item.to(device) for item in batch_data]

                self.preprocessing_with_labels(batch_data)

                self.inference_for_validation()
                # import pdb;pdb.set_trace()
                # if get_local_rank() == 0:
                self.plot_results(idx_val, epoch, interval=5, rank=str(get_local_rank()))
                    
                # dist.barrier()

            ## aggregate the final mean dice result
            # import pdb;pdb.set_trace()
            new_best_metric = 0. #torch.tensor([False],device=device)
            # if get_local_rank()==0:
            # try:
            # metrices = [self.dice_metric['main'].aggregate().item()] #, self.dice_metric['pancreas'].aggregate().item()]
            metrices = {k: sum(v)/(len(v)+1e-6) for k,v in self.kpi_evalset.items()}
            logger.info(f"epoch {epoch} metric: {metrices}")
            metric = metrices["dice_main"]
            # metric_pancreas = metrices[1]

            new_best_metric = 1. if (metric>args.test_metric_thresh and metric>self.best_metric) else 0.
            new_best_metric = torch.tensor(new_best_metric, device=device)

            # if get_local_rank()==0:
            if metric > self.best_metric:
                self.best_metric = metric
                self.best_metric_epoch = epoch
                if get_local_rank()==0:
                    model_name = f"best_{args.mode}_{args.model}_{args.signature}_{self.best_metric:.5f}_{self.best_metric_epoch}.pth"
                    log_ckpt_dir = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode)

                    self.save_model(log_ckpt_dir, model_name, epoch=epoch, torch_save=True)

                    logger.info("saved new best metric model")
            
            logger.info(
                "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                    epoch, metric, self.best_metric, self.best_metric_epoch
                )
            )
            if not args.disable_tb:
                self.writer.add_scalar("val_mean_dice", metric, epoch)
        
            # logger.info(f"Rank {get_local_rank()} reaching barrier.")
            # idist.barrier()
            # logger.info(f"Rank {get_local_rank()} passed barrier.")
            
            # dist.broadcast(new_best_metric, src=0)

            
            # gathered_results = [torch.zeros(1) for _ in range(dist.get_world_size())]
            # dist.all_gather(gathered_results, new_best_metric)
            # logger.info(f"Rank {get_local_rank()} gathered results: {[r.item() for r in gathered_results]}")

            # reset the status for next validation round
            for k, v in self.dice_metric.items():
                v.reset()

        except Exception as e:
            logger.warn(e)
            logger.warn(f"EVAL FAILED!! Epoch: {epoch}. Skip and continue..")

        ######### test - if have 
        if type(epoch)!=str and epoch%10==9:#new_best_metric.item()>0:
            self.test_loop(epoch=epoch)
        
        return metric


    @torch.enable_grad()
    def train_loop(self):
        epoch_loss_values = list()
        metric_values = list()
        start_time = time.time()
        ## for debug to ensure eval and test have no bug
        # logger.info("PRE-EVAL...")
        # if args.pretrain is not None:
        #     self.eval_loop(epoch="Debug")
        # # dist.barrier()
        # logger.info("PRE-TESTING...")
        # self.test_loop(epoch=-1)
    

        for epoch in range(args.num_epoch):
            logger.info(f"start training for epoch {epoch}")
            self.on_train_epoch_start(epoch=epoch)

        
            ###### training code
            logger.info(f"epoch {epoch}/{args.num_epoch}")
            self.model.train()
            
            epoch_loss = 0
            step = 0
            for idx_train, batch_data in enumerate(tqdm(self.train_loader, disable=not self.is_master_process)):
                ## get data loading time
                end_time1 = time.time()
                self.time_dict['load'] = end_time1-start_time

                step += 1
                # import pdb;pdb.set_trace()
                batch_data: list = [item.to(device) for item in batch_data]

                self.preprocessing_with_labels(batch_data=batch_data)
                ## check data correctness
                # logger.info(f"{self.batch_data.labels.pancreas.min()} {self.batch_data.labels.pancreas.max()}")
                # import pdb;pdb.set_trace()
                loss, info = self.inference_for_training(epoch=epoch)
                # tqdm.write(f"Epoch: {epoch}, {info}")

                end_time2 = time.time()

                end_time3 = time.time()
                self.time_dict['back'] = end_time3-end_time2
                
                epoch_loss += loss.item()
                epoch_len = len(self.train_ds) // self.train_loader.batch_size
                if not args.disable_tb:
                    self.writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)

                start_time=time.time()

                self.plot_results(idx_train, epoch, interval=20, suffix="_train", rank=str(get_local_rank()))
                
            epoch_loss /= step
            epoch_loss_values.append(epoch_loss)
            logger.info(f"epoch {epoch} average loss: {epoch_loss:.4f}")
            # metrices = [self.dice_metric['main'].aggregate().item(), self.dice_metric['pancreas'].aggregate().item()]
            # logger.info(f"epoch {epoch} metric: {metrices}")

            self.on_train_epoch_end(epoch=epoch, metric_values=metric_values)


                
        logger.info(f"train completed, best_metric: {self.best_metric:.4f} at epoch: {self.best_metric_epoch}")
        if not args.disable_tb:
            self.writer.close()

        return epoch_loss_values, metric_values
    
    def on_train_epoch_start(self, epoch=None):
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        for k, v in self.dice_metric.items():
            v.reset()

        """ 
        reset status dict of data loader
        """
        Z_location, remove_set = get_Z_location(self.image_dir, 
                                                base_dir=args.dataset_basedir,
                                                csv_path=os.path.join(self.base_dir, "Z_location.csv"))
        for loader in [self.train_loader, self.val_loader]:
            loader: DataLoader
            dataset: ImageDataset = loader.dataset
            compose: Compose = dataset.transform
            transforms = compose.transforms
            for transform in transforms:
                if isinstance(transform, RandSpatialCrop):
                    transform: RandSpatialCrop
                    transform.state_dict = {}
                    break

        # if epoch==self.tumor_wait_epochs and args.pancreas and args.pretrain is None:
        #     logger.info("main tumor loss enabled. copy params of pancreas prediction branch to tumor prediction branch")
        #     copy_layer_params(module_dict=self.model.module.prediction_layer, source_key="pancreas", target_key="main")

        ###### training code
        self.train_sampler.set_epoch(epoch)
        logger.info("-" * 10)

        if args.enable_deepspeed:
            self.model = self.training_model_engine
            self.model: DeepSpeedEngine

    def load_model(self, torch_load=False, tag=None):
        if tag is None:
            tag = args.pretrain

        load_path = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode, tag)
        logger.info(f"loading pretrain from: {load_path}")
        ckpt_loaded = False
        if torch_load or not args.enable_deepspeed:
            try:
                data = torch.load(load_path, map_location=f'{device}')
                self.model.load_state_dict(data, strict=args.strict_load)
                ckpt_loaded = True
                logger.info(f"loaded pretrain (torch load): {load_path}")
            except Exception as e:
                logger.warn(e)
                logger.warn(f"loading ckpt from pytorch failed: {load_path}")
        else:
            try:
                load_dir = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode)
                _, self.client_sd = self.model.load_checkpoint(load_dir=load_dir, tag=tag)
                if 'step' in self.client_sd:
                    self.epoch = self.client_sd['step']
                ckpt_loaded = True
                logger.info(f"loaded pretrain (deepspeed load): {tag}")
            except Exception as e:
                logger.warn(e)
                logger.warn(f"loading ckpt for deepspeed failed: {load_dir} {tag}")
        
        return ckpt_loaded

    def save_model(self, log_ckpt_dir, model_name, epoch=None, torch_save=False):
        os.makedirs(log_ckpt_dir, exist_ok=True)
        ### check existence and delete if exist, this is because deepspeed saves ckpt as dir
        ckpt_name = os.path.join(log_ckpt_dir, model_name)
        if os.path.exists(ckpt_name):
            logger.info(f"Found {ckpt_name}. Removing it...")
            if os.path.isfile(ckpt_name):
                try:
                    os.remove(ckpt_name)
                except FileNotFoundError:
                    logger.warn(f"{ckpt_name} REMOVE FAILED!!")
            elif os.path.isdir(ckpt_name):
                shutil.rmtree(ckpt_name, ignore_errors=True)

        if torch_save or not args.enable_deepspeed:
            torch.save(self.model.state_dict(), ckpt_name)
        else:
            self.model: DeepSpeedEngine
            if epoch is not None:
                self.client_sd['step'] = epoch
            self.model.save_checkpoint(save_dir=log_ckpt_dir, tag=model_name, client_state = self.client_sd)

        logger.info(f"force saved model at epoch {epoch}")


    def get_pytorch_model(self):
        raise NotImplementedError("please implement get_pytorch_model")


    def init_deepspeed_engine(self, mode, tag=None):

        if mode=="train":
            self.training_model_engine, self.optimizer, _, _ = deepspeed.initialize(args=initial_args,
                                                            model=self.model,
                                                            model_parameters=self.model.parameters())
            logger.info("deepspeed TRAINING engine created.")

            self.model = self.training_model_engine

            if (args.pretrain is not None and isinstance(tag, str)):  # 确保pretrain是字符串
                self.load_model(torch_load=False)

            return self.training_model_engine
        else:   
            ## inference engine. reload model and load ckpt from saved Inference.pth
            log_ckpt_dir = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode)
            # ds_engine = deepspeed.init_inference(model,
            #                         # tensor_parallel={"tp_size": 2},
            #                         dtype=torch.float16,
            #                         mp_size=1,
            #                         checkpoint='./checkpoint.json', #os.path.join(log_ckpt_dir, args.checkpoint_json)
            #                         # replace_with_kernel_inject=True)
            # )
            # self.val_mode_engine = ds_engine.module
            # logger.info("deepspeed INFERENCE engine created.")
            # return self.val_mode_engine

            model = self.model_engine_to_module(log_ckpt_dir=log_ckpt_dir, tag=tag)

            return model

    def model_engine_to_module(self, log_ckpt_dir, tag="Inference.pth"):
        from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

        model: torch.nn.Module = self.get_pytorch_model().to(device)

        # Convert the DeepSpeed checkpoint to a single fp32 state dict
        consolidate_dir = os.path.join(log_ckpt_dir, f"consolidated_checkpoint_{get_local_rank()}")
        convert_zero_checkpoint_to_fp32_state_dict(
            checkpoint_dir=log_ckpt_dir,
            tag=tag,
            output_dir=consolidate_dir,
        )
        print(f"convert_zero_checkpoint_to_fp32_state_dict SUCCESS: {consolidate_dir}")

        test_model_path = os.path.join(consolidate_dir, "pytorch_model.bin")
        state_dict = torch.load(test_model_path, map_location="cpu")

        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if "module." in k:
                name = k[7:]  # Remove 'module.' prefix
            new_state_dict[name] = v
        model.load_state_dict(new_state_dict, strict=args.strict_load)
        print(f"test model loaded SUCCESS: {test_model_path}")
        model.eval()

        return model
            
    
    def on_train_epoch_end(self, epoch=None, metric_values=[]):
        """
        force save model ckpt
        """ 
        log_ckpt_dir = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode)
        model_name = f"best_{args.mode}_{args.model}_{args.signature}_forcesave_{epoch}.pth"   
        if epoch % args.val_interval == (args.val_interval-1):
            self.save_model(log_ckpt_dir, model_name, epoch=epoch)

        """
        create inference engine and trigger inference and testing
        """
        if epoch % args.val_interval == (args.val_interval-1):
            # self.best_metric = metric
            # self.best_metric_epoch = epoch
            if args.enable_deepspeed:
                self.training_model_engine = self.model
                self.save_model(log_ckpt_dir, "Inference.pth", epoch=epoch)

            if (not args.no_eval) and (epoch>args.val_epoch_thresh):

                metric = self.eval_loop(epoch=epoch) ## contain test_loop inside (when eval metric > thresh)
                metric_values.append(metric)
    


    @torch.no_grad()
    def visualize_all_predictions(self):
            log_ckpt_dir = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode)
            ckpts_list = args.pretrain
            # [
            #     "best_2d_default_ds_gpu2_no_panc_pred_448_64_forcesave_69.pth",
            #     # "best_2p5d_default_1207pred_forcesave_19.pth",
            #     # "best_2p5d_dual_default_dual_forcesave_59.pth",
            #     # "best_2p5d_dual_default_dual_forcesave_109.pth",

            # ]
            for ckpt_path in ckpts_list:
                """
                model loading
                """
                print(f"working for model: {ckpt_path}")
                # load_path = os.path.join(args.dataset_basedir, "monai_ckpt", args.mode, ckpt)
                # logger.info(f"loading pretrain from: {load_path}")
                # data = torch.load(load_path, map_location=f'{device}')
                # self.model.load_state_dict(data, strict=False)
                self.load_model(torch_load=False, tag=ckpt_path)
                self.model = self.model_engine_to_module(log_ckpt_dir, tag=ckpt_path)


                ckpt_base = ckpt_path.split(".")[0]
                self.model.eval()


                logger.info(f"start visualizing training set")
                epoch = "Train"
                for idx_train, batch_data in enumerate(tqdm(self.train_loader, disable=not self.is_master_process)):
                    # try:
                        batch_data: list = [item.to(device) for item in batch_data]
                        self.preprocessing_with_labels(batch_data)
                        self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_train)
                        self.plot_results_2d(idx_train, epoch, interval=1, suffix=f"_train_all_{ckpt_base}", rank=str(get_local_rank()),
                                             save_niftii=True)
                    # except Exception as e:
                    #     logger.info(f"An error occurred: {e}")


                logger.info(f"start visualizing validation set")
                epoch = "Val"
                for idx_val, batch_data in enumerate(tqdm(self.val_loader, disable=not self.is_master_process)):
                    # try:
                        batch_data: list = [item.to(device) for item in batch_data]
                        self.preprocessing_with_labels(batch_data)
                        # logger.info("start inference")
                        self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_val)
                        self.plot_results_2d(idx_val, epoch, interval=1, suffix=f"_val_all_{ckpt_base}" , rank=str(get_local_rank()),
                                             save_niftii=True)
                    # except Exception as e:
                        # logger.info(f"An error occurred: {e}")


                logger.info(f"start visualizing test set")
                epoch = "Test"
                for idx_test, batch_data in enumerate(tqdm(self.test_loader, disable=not self.is_master_process)):
                    # try:
                        batch_data: list = [item.to(device) for item in batch_data]
                        self.preprocessing(batch_data)
                        self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_test)
                        self.plot_results_2d(idx_test, epoch, interval=1, suffix=f"_test_all_{ckpt_base}", rank=str(get_local_rank()),
                                             save_niftii=True)
                    # except Exception as e:
                        # logger.info(f"An error occurred: {e}")
                
    
    """
    below provides typical implementations
    """
    def prepare_data_typical_3d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        """
        dataset preparation
        """
        Z_location, remove_set = get_Z_location(self.image_dir, 
                                                base_dir=args.dataset_basedir,
                                                csv_path=os.path.join(self.base_dir, "Z_location.csv"))

        # import pdb;pdb.set_trace()
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])
        filenames = list(filter(lambda x: x in set(Z_location.keys()) and x not in remove_set, filenames))

        images = [os.path.join(self.image_dir, filename) for filename in filenames]
        segs = [os.path.join(self.mask_dir, filename) for filename in filenames]
        split_index = math.ceil(len(segs) * args.train_rate)
        images_train, images_val, segs_train, segs_val = images[:split_index], images[split_index:], segs[:split_index], segs[split_index:]
        
        ## pancreas mask
        segs_pancreas = [os.path.join(self.mask_pancreas_dir, filename) for filename in filenames]
        segs_pancreas_train, segs_pancreas_val = segs_pancreas[:split_index], segs_pancreas[split_index:]
        assert len(segs_pancreas)==len(segs), (f"check mask length: {len(segs_pancreas)} vs {len(segs)}")
        
        ## support a list of seg as masks: pancreas, tumor, etc.
        segs_train_list, segs_val_list = [], []
        segs_train_list.append(segs_train)
        segs_val_list.append(segs_val[:])
        if args.pancreas:
            segs_train_list.append(segs_pancreas_train)
            segs_val_list.append(segs_pancreas_val[:])


        if self.image_test_dir is not None:
            ###### testing
            images_test = []
            segs_pancreas_test = []
            segs_test_list = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for (image_test_dir, mask_pancreas_test_dir) in zip(self.image_test_dir, self.mask_pancreas_test_dir):
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

                ## pancreas mask
                segs_pancreas_test += [os.path.join(mask_pancreas_test_dir, filename) for filename in filenames_test]

            assert len(segs_pancreas_test)==len(images_test), (f"check mask length: {len(segs_pancreas)} vs {len(segs)}")
            
            ## support a list of seg as masks: pancreas, tumor, etc.
            segs_test_list = []
            segs_test_list.append(segs_pancreas_test)


        if not args.eval:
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
                            rescale_niftii=True,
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
            train_ds = ImageDataset(images_train, segs_train_list, transform=train_imtrans, seg_transform=train_imtrans)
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
                prefetch_factor=1
            )
            # create a validation data loader
            val_ds = ImageDataset(images_val[:], segs_val_list, transform=val_imtrans, seg_transform=val_imtrans)
            val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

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
                test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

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
            train_ds = ImageDataset(images_train[::10], [item[::10] for item in segs_train_list], transform=test_imtrans, seg_transform=test_imtrans)
            train_sampler = DistributedSampler(train_ds)
            train_loader = DataLoader(
                train_ds,
                batch_size=1,
                shuffle=False,
                num_workers=2,
                # pin_memory=True,
                sampler=train_sampler,
                drop_last=True,
                # prefetch_factor=1,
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
                # prefetch_factor=1,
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
                # prefetch_factor=1,
                collate_fn=pad_list_data_collate
            )



        logger.info(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (None, None)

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

    #     filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])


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
    #             images_train.append(os.path.join(self.image_dir, file))
    #             segs_train.append(os.path.join(self.mask_dir, file))
    #         else:
    #             images_val.append(os.path.join(self.image_dir, file))
    #             segs_val.append(os.path.join(self.mask_dir, file))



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
    #         prefetch_factor=1
    #         )
    #     val_ds = ArrayDataset(images_val, val_imtrans, segs_val_list, val_segtrans)
    #     val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())
       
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
    #             prefetch_factor=1
    #             )
    #         negative_val_ds = ArrayDataset(negative_val, val_imtrans)
    #         negative_val_loader = DataLoader(negative_val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

    #     if self.image_test_dir is not None:
    #         ###### testing
    #         images_test = []
    #         if type(self.image_test_dir)==str:
    #             self.image_test_dir = [self.image_test_dir]

    #         for image_test_dir in self.image_test_dir:
    #             filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
    #             images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

    #         test_ds = ArrayDataset(images_test[::1000], val_imtrans)
    #         test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

    #     logger.info(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
    #     return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (negative_val_ds, negative_val_loader)

    
    def save_result_niftii(self, metatensor: MetaTensor, log_image_dir:str = None):
        if metatensor.dim==5:
            ## remove the batch dimension
            metatensor = metatensor[0]

        if log_image_dir is None:
            log_image_dir_default = os.path.join(args.dataset_basedir, "monai_outputs/runs", f"{args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default
        os.makedirs(log_image_dir, exist_ok=True)
        ### get file name 
        full_filepath = metatensor.meta.get('filename_or_obj')
        if type(full_filepath)==list:
            full_filepath = full_filepath[0]
        filename = os.path.basename(full_filepath)
        ### get metadata and parse
        affine = metatensor.meta.get('affine', None)
        if affine is not None:
            if affine.ndim == 3:
                affine = affine.squeeze()  # Remove singleton dimensions
            if affine.shape != (4, 4):
                raise ValueError(f"Unexpected affine shape: {affine.shape}")
        corrected_meta = metatensor.meta.copy()
        corrected_meta['affine'] = affine

        writer = NibabelWriter(output_dtype=torch.float32)
        writer.set_data_array(metatensor.array, channel_dim=0)
        writer.set_metadata(corrected_meta, resample=False)
        name = os.path.join(log_image_dir, filename)
        logger.info('\nsaving results in nitfi: ' + name)
        writer.write(name)


    def plot_results_3d(self, idx, epoch, suffix="", interval=100, batch_slicing=slice(None, None, 1), rank=""):

        log_image_dir = os.path.join(args.dataset_basedir, "monai_outputs/runs", f"{args.mode}{suffix}_output")
        os.makedirs(log_image_dir, exist_ok=True)

        name = os.path.join(log_image_dir, f"{epoch}_{idx}_{args.mode}_{args.model}_{args.signature}_{rank}.{args.img_ext}")
        # import pdb;pdb.set_trace()
        if idx % interval == 0:
            # random_slices_idx = [np.random.randint(0,self.batch_data.inputs.shape[-1]) for _ in range(4)]
            ori_img = self.batch_data.inputs.main.as_tensor()[..., batch_slicing].permute(3, 0, 1, 2)
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=v[..., batch_slicing].permute(3, 0, 1, 2)) for v in self.batch_data if v is not None],
                img_per_row=1
            )
            logger.info('\nsaving sample: ' + name)
            images.save(name)


    def plot_results_2d(self, idx, epoch, suffix="", interval=1, batch_slicing=slice(None, None, 1), rank="", 
                        log_image_dir=None, name=None, batch_data=None, save_niftii: bool = False):
        
        ### create dir if non-exist
        if log_image_dir is None:
            log_image_dir_default = os.path.join(args.dataset_basedir, "monai_outputs/runs", f"{args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default
        os.makedirs(log_image_dir, exist_ok=True)

        if name is None:
            name_default = os.path.join(log_image_dir, f"{epoch}_{idx}_{args.mode}_{args.model}_{args.signature}_{rank}.{args.img_ext}")
            name = os.path.join(log_image_dir, name_default)
        else:
            name = os.path.join(log_image_dir, name)

        if batch_data is None:
            batch_data = self.batch_data

        if save_niftii:
            assert isinstance(self.batch_data.outputs.main, MetaTensor), "in order to save nifti, self.batch_data.outputs.main must be MetaTensor!"
            self.save_result_niftii(metatensor=self.batch_data.outputs.main, log_image_dir=log_image_dir)
        
        batch_data.permute_2d(slice_limit=500)

        if isinstance(idx, str) or idx % interval == 0:
            # import pdb;pdb.set_trace()
            ori_img = batch_data.inputs.main.as_tensor()[batch_slicing]
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=(v.as_tensor() if isinstance(v, MetaTensor) else v)[batch_slicing]) for v in batch_data if v is not None], # customized iterate over labels and outputs
                img_per_row=1
            )
            logger.info('\nsaving sample: ' + name)
            images.save(name)


    """
    the following provides some loss prototypes (slice-based, meaning the outputs and labels should be in B*D,C,H,W)
    """
    ## TODO: requires code polish
    def predict_metadata(self, loss, info, inputs, aux_outputs, hyperparam=0.01):
        meta = aux_outputs["meta"]
        G = aux_outputs["G"]
        tumor_size = aux_outputs["size"]

        ## prepare GT
        filenames = [int(item.split("/")[-1].split("A.nii.gz")[0]) for item in inputs.meta['filename_or_obj']]
        labels_size = torch.cat([torch.tensor([self.labels_size[item]], device=device) for item in filenames],dim=0)[..., None]
        labels_G = torch.cat([torch.tensor([self.labels_G[item]], device=device) for item in filenames],dim=0).long()
        labels_meta = {}
        for key in self.meta_key_words:
            res = []
            for item in filenames:
                res.append(self.labels_diag_kw[item][key])

            labels_meta[key] = torch.cat([torch.tensor(res, device=device)], dim=0)[..., None]


        loss_aux = 0
        loss_size = self.l2_loss(tumor_size, labels_size)
        loss_G = self.cross_entropy(G, labels_G)
        loss_meta = 0
        for key in self.meta_key_words:
            loss_meta += self.bce_with_logit_loss(meta[key], labels_meta[key])
            meta[key] = F.sigmoid(meta[key])

        loss_aux += loss_meta #/len(self.meta_key_words)
        loss_aux += loss_G
        loss_aux += loss_size

        ### aggregate to total loss
        loss += hyperparam*loss_aux
        info += f",    size: {loss_size.item():.4f}, G: {loss_G.item():.4f}, meta aggregate: {loss_meta.item():.4f}"
        return loss, info
    

    def classificate_positive_negative_slices(self, loss, info, output_classification, labels, hyperparam=0.1,
                                              slices=None):
        indices_main = torch.sum(labels, dim=tuple(range(labels.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        
        ## downsample slices if needed
        if slices is not None:
            output_classification = output_classification[slices]
            indices_main = indices_main[slices]

        class_labels = indices_main[..., None].float()
        loss_class = self.class_loss(output_classification, class_labels)

        ### aggregate to total loss
        loss += (1 if args.detach_neg else hyperparam)*loss_class
        info += f",    class: {loss_class.item():.4f}"
        return loss, info


    def slicewise_segment(self, loss, info, outputs: MetaTensor, labels: MetaTensor, positive_only=False,
                                signature="main", hyperparam=1., loss_fn=None, slicewise_weight=None,
                                slices=None):
        ## downsample slices if needed
        if slices is not None:
            outputs = outputs[..., slices]
            labels = labels[..., slices]
            if slicewise_weight is not None:
                slicewise_weight = slicewise_weight[slices]

        # indices = torch.sum(labels, dim=tuple(range(labels.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        indices_pancreas = torch.sum(labels, dim=tuple(range(self.batch_data.labels.pancreas.dim()-1)))>args.min_tumor_size_required
        # labels_metric = labels #labels[..., indices]
        # outputs_metric = outputs #outputs[..., indices]
        
        loss_seg = 0
        ## per slice weighting
        min_required_slice = 10
        valid_slice = 0
        for i in range(outputs.shape[-1]):
            slice_w = slicewise_weight[i] if slicewise_weight is not None else 1
            if indices_pancreas[i]:
                ## if we disable dice
                loss_seg += 1*self.seg_loss(outputs[..., i:i+1], labels[..., i:i+1])*slice_w
                if signature=="main":
                    ## additional bce loss within pancreas region to encourage correct pnet prediction
                    loss_seg += self.focal_masked_loss(outputs[..., i:i+1], labels[..., i:i+1], weight=self.batch_data.labels.pancreas[..., i:i+1])*slice_w
                    loss_seg /= 2
                valid_slice += 1
            else:
                if valid_slice<min_required_slice:
                    loss_seg += args.hyperparam_negative*self.bce_with_logit_loss(outputs[..., i:i+1], labels[..., i:i+1])*slice_w
                    valid_slice += 1
        logger_debug.debug(f"total seg loss: {loss_seg}")
        loss_seg /= (valid_slice+1e-6) #indices.sum() #outputs.shape[-1]
        loss_seg += hyperparam*loss_seg

        ### aggregate to total loss
        loss += loss_seg
        info += f",    {signature}: {loss_seg.item():.4f}"
        # if signature=="main":
        #     info += f",    pos_main: {indices.sum().item():.1f}"
        return loss, info

    ### MARKED AS DEPRECATED
    # def slicewise_pancreas_not_tumor_supervision(self, loss, info, outputs_main, hyperparam=0.1):
    #     inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
    #     indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
    #     indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
    #     indices_pancreas_not_main = torch.logical_and(indices_pancreas, torch.logical_not(indices_main))

    #     loss_PnT = 0
    #     if indices_pancreas_not_main.sum()>0:
    #         labels_PnT = labels_main[indices_pancreas_not_main]
    #         outputs_PnT = outputs_main[indices_pancreas_not_main]
    #         loss_PnT += self.bce_with_logit_loss(outputs_PnT[:], labels_PnT)
    #         info += f",    PnT: {loss_PnT.item():.4f}"
        
    #     ### aggregate to total loss
    #     loss += hyperparam * loss_PnT
    #     info += f",    pos_PnT: {indices_pancreas_not_main.sum().item():.1f}"
    #     return loss, info
