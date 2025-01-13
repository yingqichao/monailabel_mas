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
from logging import Logger
import os
import sys
import tempfile
from glob import glob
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
    # RandSpatialCrop,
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
import torch.distributed as dist
import ignite.distributed as idist
from ignite.metrics import Accuracy
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from modified_monai.utils.utils import (
    stitch_images, postprocess, copy_layer_params, divisable_2d, window_adjust, permute_2d,
    Batch_data, compute_gaussian, compute_steps_for_sliding_window
)
import pandas as pd
from icassp_dataprocess.data_preprocess import get_Z_location
import math

from modified_monai.metrics.dce import DCE
import seg_pancreas
from seg_pancreas import (
    seg_pancreas_base, #Batch_data, Inputs, Outputs, Labels
)
from modified_monai.nets.util import (
    Wrap2p5D, WrapUpsample, WrapDownsample, WrapLightweight3D, WrapDataCollection
)
import torch.nn.functional as F
import deepspeed
from deepspeed import DeepSpeedEngine
from torch.amp import autocast, GradScaler
from typing import Union, Tuple, List
from modified_monai.metrics.dce import compute_iou
from options.base_args import Args
from utils.util import OrderedYaml, get_local_rank

import seg_pancreas_argparse
logger = seg_pancreas_argparse.logger
logger_debug = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
try:
    args: Args = seg_pancreas_argparse.args
    initial_args = seg_pancreas_argparse.initial_args
except Exception as e:
    from options.three_d.three_d_256 import Args
    args = Args()
    initial_args = None

class seg_pancreas_3d(seg_pancreas_base):

    def init(
        self, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        
        self.base_dir = base_dir
        seg_pancreas_base.init(self, base_dir=base_dir)
        
        # self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
        # print(f"[seg_pancreas_3d Pseudo INIT] meta_key_words {self.meta_key_words}")

    def __init__(
        self, base_dir=None, mask_pancreas_dir=None,
    ) -> None:

        super().__init__()

        """
        task-related variables
        """
        self.batch_data = Batch_data()

        base_dir_default = os.path.join(args.dataset_basedir, "datasets/origin_normalized" if args.normalized else "datasets/origin")
        self.base_dir = base_dir_default if base_dir is None else base_dir

        self.image_dir = os.path.join(self.base_dir, 'images_A')
        self.mask_dir = os.path.join(self.base_dir, 'Mask_A')
        # self.negative_dir='/raid/datasets/origin_negative_2d_slices/images_A'

        mask_pancreas_dir_default = os.path.join(args.dataset_basedir, "datasets/425file_normalized_organ_segmentation" if args.normalized else "datasets/425_origin_organ_segmentation")
        self.mask_pancreas_dir = mask_pancreas_dir_default if mask_pancreas_dir is None else mask_pancreas_dir

        self.file_format=".nii.gz"
        
        logger.info("dir paths set")
        # self.image_test_dir='/raid/datasets/origin_normalized/images_A' ## for debugging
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
        prepare dataset and model
        """

        # self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
        # logger.info(f"[seg_pancreas_3d INIT] meta_key_words {self.meta_key_words}")
        # 添加检查，如果设置了skip_data_prep标志，就跳过数据准备
        if not args.skip_data_prep:
            print("Preparing everything...")
            self.prepare_training_materials()

            ## TODO discover training with deepspeed
            # self.ds_config = {
            #     "tensor_parallel": {
            #         "tp_size": 4  # Number of GPUs for tensor parallelism
            #     },
            #     "dtype": self.float_type,  # Use mixed precision for memory efficiency
            # }
        
        """
        valid slices are only the 1/3 slices in the middle of each inference
        """
        self.valid_slices = slice(args.Z_size//4, args.Z_size-args.Z_size//4, 1)

            


    def prepare_data(self):
        return self.prepare_data_typical_3d()
    
    def get_pytorch_model(self):
        from modified_monai.nets.Unet import UNet
        return UNet(
            spatial_dims=3,
            input_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2, 2),
            num_res_units=2,
            kernel_size=5,
            classification=[], #1,1],
            upsample_wrapper=WrapUpsample,
            downsample_wrapper=WrapDownsample,
            residual_wrapper=WrapDataCollection,
            batch_size=args.batch_size,
            detach_sub_task=args.detach_neg,
            metadata_classification=[] if not args.metadata else self.meta_key_words,
            predict_targets = {'main'},
        )


    def prepare_model(self):
        #### we need to in most times retain the shape of b*d, c, h, w to save casting
        """
        define normal model without any wrapper (e.g., deepspeed)
        """
        self.model = self.get_pytorch_model()
        
        # 只在训练时使用DDP，导出ONNX时不需要
        if not hasattr(args, 'skip_data_prep') or not args.skip_data_prep:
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
        ckpt_loaded = False
        # import pdb;pdb.set_trace()
        ###### NOTE loading pytorch model using torch.load is useless, as it will be omitted by the deepspeed training engine
        if (not args.enable_deepspeed) and (args.pretrain is not None and isinstance(args.pretrain, str)): 
           ckpt_loaded = self.load_model(torch_load=True)


        """
        using deepspeed
        """
        if args.enable_deepspeed:
            self.model = self.init_deepspeed_engine(mode="train")
        
        else:
            self.prepare_optimizers()

        """
        loading ckpt for deepspeed
        """
        if not ckpt_loaded and (args.pretrain is not None and isinstance(args.pretrain, str)):  # 确保pretrain是字符串
            self.load_model(torch_load=False)
               
        return self.model

    
    @torch.no_grad()
    def inference_for_validation(self):
        # with autocast(device_type='cuda', dtype=self.float_type):
        # self.model.eval()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        val_outputs, _ = self.model(inputs, predict_targets={"main"}) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
        val_outputs_main = self.post_trans(val_outputs["main"])
        # val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")

        ## filter out zero masks (use 2d metric)
        # import pdb;pdb.set_trace()
        labels_main = torch.where(labels_main>0.5, 1., 0.)
        indices_main = torch.sum(labels_main, dim=tuple(range(labels_main.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        # indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(labels_pancreas.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        labels_metric = labels_main[..., indices_main]
        val_outputs_metric = val_outputs_main[..., indices_main]
        # labels_metric_pancreas = labels_pancreas[..., indices_pancreas]
        # val_outputs_metric_pancreas = val_outputs_pancreas[..., indices_pancreas]
        
        # import pdb;pdb.set_trace()
        # compute metric for current iteration
        Dce, Intersect = None, None
        if labels_metric.sum()>0:
            # self.dice_metric['main'](y_pred=val_outputs_metric[:], y=labels_metric)
            Dce, Intersect = compute_iou(y_pred=val_outputs_metric[..., self.valid_slices], 
                                         y=labels_metric[..., self.valid_slices], 
                                         ignore_empty=False,
                                         get_intersect=True)
            Dce, Intersect = Dce.item(), Intersect.item()
            logger.info(f"RANK {get_local_rank()}: PNET: DCE {Dce} Intersect {Intersect}") # pancreas: {metric_pancreas}")

            kpi_sample = {
                "dice_main": Dce,
                "intersect_main": Intersect,
            }

            for k, v in kpi_sample.items():
                if k not in self.kpi_evalset.keys():
                    self.kpi_evalset[k] = []
                self.kpi_evalset[k].append(v)
        # if labels_metric_pancreas.sum()>0:
        #     self.dice_metric['pancreas'](y_pred=val_outputs_metric_pancreas[:], y=labels_metric_pancreas)


        self.batch_data.outputs.main = val_outputs_main
        # self.batch_data.outputs.pancreas = val_outputs_pancreas

        # import pdb;pdb.set_trace()
        

    @torch.no_grad()
    def inference_for_testing(self):
        # with autocast(device_type='cuda', dtype=self.float_type):
        # self.model.eval()
        inputs, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.pancreas
        val_outputs, _ = self.model(inputs, predict_targets={"main"}) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
        # import pdb;pdb.set_trace()
        val_outputs_main = self.post_trans(val_outputs["main"])
        # val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")
        # import pdb;pdb.set_trace()

        self.batch_data.outputs.main = val_outputs_main
        # self.batch_data.outputs.pancreas = val_outputs_pancreas

        # import pdb;pdb.set_trace()
    

    @torch.enable_grad()
    def index_l1_prediction(self, loss, info, outputs_idx, labels_idx):
        outputs_idx = F.sigmoid(outputs_idx)
        l1_loss = self.l1_loss(outputs_idx, labels_idx)
        loss += l1_loss
        info += f",    idx: {l1_loss.item():.4f}"
        return loss, info

    @torch.enable_grad()
    def inference_for_training(self, epoch):
        # self.model.train()
        loss_aggregate = 0
        # inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        # labels_idx = self.batch_data.labels.main_idx
        # b, c, h, w = self.batch_data.labels.main.shape
        input_images = [
            self.batch_data.inputs.main,
            self.batch_data.inputs.negative,
        ]
        labels_pancreas = [
            self.batch_data.labels.pancreas, 
            self.batch_data.labels.negative_pancreas
        ]
        labels_idx_pancreas = [
            self.batch_data.labels.main_idx, self.batch_data.labels.negative_idx
        ]
        labels_main=[
            self.batch_data.labels.main, 
            self.batch_data.labels.negative
        ]
        labels_idx_main=[
            self.batch_data.labels.main_idx, 
            self.batch_data.labels.negative_idx
        ]
        info_prefix = ["++", "--"]
        hyperparams = [1, 1]

        num_samples = 1 #2 if self.global_training_step % 5 == 4 else 1
        
        for idx in range(num_samples):
            """
            input image and zero, predict pancreas
            REQ:
                epoch, inputs_list, 
                labels_list, labels_pancreas_list, 
                labels_idx_list=None, labels_pancreas_idx_list=None, 
                info="", hyperparam=1, 
                slicewise_weight_main=None, slicewise_weight_pancreas=None
            """
            loss_aggregate, info, outputs_main, outputs_pancreas = self.one_pass(
                                                        inputs_list=[input_images[idx], None],
                                                        labels_list=[labels_main[idx], None], 
                                                        labels_pancreas_list=[labels_pancreas[idx], None], 
                                                        labels_idx_list=[labels_idx_main[idx], None],
                                                        labels_pancreas_idx_list=[labels_idx_pancreas[idx], None],
                                                        info=f"[ {info_prefix[idx]} pred ] ",
                                                        hyperparam=hyperparams[idx],
                                                        slicewise_weight_main=None, #self.batch_data.slice_wt_main,
                                                        slicewise_weight_pancreas=None, #self.batch_data.slice_wt_pancreas,
                                                    )
            logger.info(f"RANK {get_local_rank()} EPOCH {epoch} BEST {self.best_metric} ({self.best_metric_epoch}).  {info}")
            # if args.enable_deepspeed:
            #     self.model.step()
            # else:
            #     for optimizer, params in zip(self.optimizers, self.model_params):
            #         # optimizer.step()
            #         try:
            #             self.scaler.unscale_(optimizer)
            #             nn.utils.clip_grad_norm_(params, 10)
            #             self.scaler.step(optimizer) 
            #             optimizer.zero_grad()
            #         except AssertionError as e:
            #             logger.info(f"An error occurred: {e}")
                
            #     self.scaler.update()

            """
            collect results
            """
            if idx==0:
                self.batch_data.outputs.main = self.post_trans(outputs_main)
                # self.batch_data.outputs.pancreas = self.post_trans(outputs_pancreas)
                loss_main, info_main = loss_aggregate, info
            else:
                self.batch_data.outputs.negative_main = self.post_trans(outputs_main)
                # self.batch_data.outputs.negative_pancreas = self.post_trans(outputs_pancreas)
        

        """
        step after two-passes * two-samples
        """
        if args.enable_deepspeed:
            self.model.step()
        else:
            for optimizer, params in zip(self.optimizers, self.model_params):
                # optimizer.step()
                try:
                    self.scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(params, 10)
                    self.scaler.step(optimizer) 
                    optimizer.zero_grad()
                except AssertionError as e:
                    logger.info(f"An error occurred: {e}")

            self.scaler.update()

        self.global_training_step += 1

        """
        get metric also in training
        """
        self.batch_data.labels.main = torch.where(self.batch_data.labels.main>0.5, 1., 0.)  ## convert soft label to hard
        indices_main = torch.sum(self.batch_data.labels.main, dim=tuple(range(self.batch_data.labels.main.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        # indices_pancreas = torch.sum(self.batch_data.labels.pancreas, dim=tuple(range(self.batch_data.labels.pancreas.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
        labels_metric = self.batch_data.labels.main[..., indices_main]
        val_outputs_metric = self.batch_data.outputs.main[..., indices_main]
        # labels_metric_pancreas = self.batch_data.labels.pancreas[..., indices_pancreas]
        # val_outputs_metric_pancreas = self.batch_data.outputs.pancreas[..., indices_pancreas]
        if labels_metric.sum()>0:
            Dce, Intersect = compute_iou(y_pred=val_outputs_metric[..., self.valid_slices], 
                                         y=labels_metric[..., self.valid_slices], 
                                         ignore_empty=False,
                                         get_intersect=True)
        # if labels_metric_pancreas.sum()>0:
        #     self.dice_metric['pancreas'](y_pred=val_outputs_metric_pancreas[:], y=labels_metric_pancreas)

            # metrices = [self.dice_metric['main'].aggregate().item()] #, self.dice_metric['pancreas'].aggregate().item()]
            # metric = metrices[0]
            # metric_pancreas = metrices[1]
            logger.info(f"RANK {get_local_rank()}: PNET: DCE {Dce.item()} Intersect {Intersect.item()}") # pancreas: {metric_pancreas}")
        # for k, v in self.dice_metric.items():
        #     v.reset()

        return loss_main, info_main
    

    @torch.no_grad()
    def sliding_window_slicewise_infer(self, model: nn.Module, data: MetaTensor, input_aux: torch.Tensor=None):
        model.eval()
        slices_per_inference = args.Z_size
        slices_stride = slices_per_inference//3
        b, c, h, w, s = data.shape
        pred_main: MetaTensor = data.clone().zero_()
        pred_main.meta = data.meta.copy()
        # pred_pancreas: MetaTensor = data.clone().zero_()
        slices_main_posneg = torch.zeros((s,1),device=data.device)

        max_slices = s ## if we only want to infer some slices
        begin_idx = max(0,(s-max_slices)//2)
        end_idx = min(s, begin_idx+max_slices)

        for i in tqdm(range(begin_idx, end_idx, slices_stride)):
            start = min(i, s-slices_per_inference) #max(0, i - 2)
            end = start+slices_per_inference #min(i+slices_per_inference, s)
            
            
            data_slices = data[:, :, :, :, start:end]
            input_slice = data_slices

            
            # Forward pass
            val_outputs, aux_outputs = model(input_slice, predict_targets={"main"}) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
            val_outputs_main: torch.Tensor = val_outputs["main"]
            # val_outputs_pancreas = val_outputs["pancreas"]
            # outputs_classification = aux_outputs["pos_neg"][0]
            # outputs_slice_idx = aux_outputs["pos_neg"][1]
            # lowres_predictions = aux_outputs["lowres_predictions"]

            # val_outputs_main = self.post_trans(val_outputs_main)
            # print(f"Number of pred_main: {(val_outputs_main>0).sum()}")
            
            # val_outputs_main = val_outputs_main.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
            # val_outputs_pancreas = val_outputs_pancreas.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
            
            """
            Update prediction
            """
            pred_main.data[..., start+slices_stride:start+2*slices_stride] = val_outputs_main[..., slices_stride:2*slices_stride].detach()
            del val_outputs_main
            torch.cuda.empty_cache()
                # slices_main_posneg[start+2:start+slices_per_inference-2, :] = outputs_classification[2: slices_per_inference-2, :]
        
        # slices_main_posneg = slices_main_posneg.squeeze()

        # print(f"[DEBUG] size of slices_main_posneg: {slices_main_posneg.shape}")
        print(f"[DEBUG] size of pred_main: {pred_main.shape}")
        self.batch_data.outputs.main = self.post_trans(pred_main)

        return pred_main #slices_main_posneg



    @torch.no_grad()
    def inference_for_visualization(self, data: MetaTensor, input_aux: MetaTensor=None, idx=None):
        """
        we [!!! no longer] need to revert the permute to get original 3D format
        """
        # _, c, h, w = data.shape
        # data = data.reshape(self.batch_size, -1, c, h, w).permute(0,2,3,4,1)
        # if input_aux is not None:
            # input_aux = input_aux.reshape(self.batch_size, -1, c, h, w).permute(0,2,3,4,1)

        # b, c, orih, oriw, s = data.shape

        """
        since UNET downsampled five times with stride 2, 2-D shape should be divisable by 32
        """
        # newh = (orih//32+1)*32
        # neww = (oriw//32+1)*32
        # h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        # w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        # h, w = newh, neww

        # data = F.pad(data, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))
        # input_aux = F.pad(input_aux, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))

        # h, w = self.roi_size[0], self.roi_size[1]
        logger.info(f"datashape: {data.shape} {input_aux.shape}")
        self.model.eval()
        """
        first input image and zeros, predict pancreas
        """
        pred_main = self.sliding_window_slicewise_infer(model=self.model, data=data, input_aux=None)

        """
        redo the interpolation
        """
        # pred_main = pred_main[..., h_left:-h_right, w_left:-w_right, :]
        # pred_pancreas = pred_pancreas[..., h_left:-h_right, w_left:-w_right, :]
        # data = data[..., h_left:-h_right, w_left:-w_right, :]

        #### post processing is done in sliding_window_slicewise_infer because of gaussian weighting
        # self.batch_data.outputs.main = pred_main.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw)
        # self.batch_data.outputs.pancreas = pred_pancreas.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw)


    @torch.no_grad()
    def inferer(self, data: MetaTensor, model: nn.Module):
       
        b, c, orih, oriw, s = data.shape
        # h, w = self.roi_size[0], self.roi_size[1]
        model.eval()

        logger.info(f"[inferer debug before inference] {data.max()} {data.min()} {data.shape}")

        # (data,) = self.window_adjust(inputs=[data])
        """
        since UNET downsampled five times with stride 2, 2-D shape should be divisable by 32
        """
        newh = math.ceil(orih/32)*32
        neww = math.ceil(oriw/32)*32
        h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        h, w = newh, neww

        data = F.pad(data, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))
        # data = F.interpolate(data, size=(h, w, s), mode="trilinear", align_corners=False)

        logger.info(f"{data.min()} {data.max()}")
        pred_main: MetaTensor = data.clone().zero_()
        pred_main.meta = data.meta.copy()
        # pred_pancreas: MetaTensor = data.clone().zero_()
        # self.slices_main_posneg = torch.zeros((s,1),device=data.device)
        # self.slices_pancreas_posneg = torch.zeros((s,1),device=data.device)

        pred_main = self.sliding_window_slicewise_infer(model=self.model, data=data, input_aux=None)

        """
        redo the interpolation
        """
        pred_main = pred_main[..., h_left:-h_right, w_left:-w_right, :]
        # pred_pancreas = pred_pancreas[..., h_left:-h_right, w_left:-w_right, :]
        data = data[..., h_left:-h_right, w_left:-w_right, :]

        """
        for debugging
        """
        # self.slices_main_posneg = slices_main_posneg.squeeze()
        # self.slices_pancreas_posneg = slices_pancreas_posneg.squeeze()
        # score_list = [f"{item:3f}" for item in self.slices_main_posneg.cpu().tolist()]
        # score_list_pancreas = [f"{item:3f}" for item in self.slices_pancreas_posneg.cpu().tolist()]
        # logger.info(f"------------------------------------------------------")
        # logger.info(f"[inferer debug pos_neg score] {score_list}")
        # logger.info(f"------------------------------------------------------")
        # logger.info(f"[inferer debug pos_neg score pancreas] {score_list_pancreas}")
        # logger.info(f"------------------------------------------------------")
        # self.batch_data = Batch_data(logger_debug=logger_debug)
        # logger.info(f"[inferer debug after inference data] {data.max()} {data.min()} {data.shape}")
        # logger.info(f"[inferer debug after inference pred_main] {pred_main.max()} {pred_main.min()} {pred_main.shape}")
        # logger.info(f"[inferer debug after inference pred_pancreas] {pred_pancreas.max()} {pred_pancreas.min()} {pred_pancreas.shape}")
        # # logger.info(f"shape: {(b, c, orih, oriw, s )}")
        # self.batch_data.inputs.main = data.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw)
        # self.batch_data.outputs.main = self.post_trans(pred_main.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        # self.batch_data.outputs.pancreas = self.post_trans(pred_pancreas.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        # log_image_dir = os.path.join(os.getcwd(), "apps", "radiology", "logs")
        # logger.info(f"[CWD LOG] {log_image_dir}")
        # self.plot_results(0, 0, interval=100, rank="", batch_slicing=slice(None, None, 8), 
        #                   log_image_dir=log_image_dir, name="debug.png", batch_data=self.batch_data)

        pred_main.data = pred_main
        return pred_main[0]


    def one_pass(self, inputs_list, 
                 labels_list, labels_pancreas_list, 
                 labels_idx_list=None, labels_pancreas_idx_list=None, 
                 info="", hyperparam=1, 
                 slicewise_weight_main=None, slicewise_weight_pancreas=None, epoch=None,
                 loss_aggregate=0):
        # self.model.train()
        ## training speed debug
        with autocast(device_type='cuda', dtype=self.float_type):
            positive_inputs, negative_inputs = inputs_list[0], inputs_list[1]
            positive_labels, negative_labels = labels_list[0], labels_list[1]
            positive_pancreas_labels, negative_pancreas_labels = labels_pancreas_list[0], labels_pancreas_list[1]
            positive_labels_idx, negative_labels_idx = labels_idx_list[0], labels_idx_list[1]
            positive_pancreas_labels_idx, negative_pancreas_labels_idx = labels_pancreas_idx_list[0], labels_pancreas_idx_list[1]
            """
            one pass for positive sample
            """
            # b, c, h, w = positive_inputs.shape

            outputs, aux_outputs = self.model(positive_inputs, predict_targets={"main"})
            outputs_main = outputs["main"]
            # outputs_pancreas = outputs["pancreas"]
            # outputs_bin_main = aux_outputs["pos_neg"][0]
            # outputs_bin_pancreas = aux_outputs["pos_neg"][1]
            # outputs_slice_idx_main = aux_outputs["pos_neg"][1]
            # outputs_slice_idx_pancreas = aux_outputs["pos_neg"][2]
            # lowres_predictions = aux_outputs["lowres_predictions"]
            ## investigate diff between predictions
            output_main_temp = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            gt_main_mean, gt_pancreas_mean = positive_labels.mean(), positive_pancreas_labels.mean()
            pred_main_mean = output_main_temp.mean() #, output_pancreas_temp.mean()
            # output_diff = (output_main_temp-output_pancreas_temp).abs().mean()


            loss = 0
            info += f"main_gt:{100*gt_main_mean.item():.5f}/{100*pred_main_mean.item():.5f}" #, panc_gt:{100*gt_pancreas_mean.item():.5f}/{100*pred_pancreas_mean.item():.5f}"

            ## filter out zero masks (use 2d metric)
            """
            segmenting PNET loss (containing classify pos and neg)
            """
            loss, info = self.slicewise_segment(loss, info, 
                                                outputs=outputs_main, 
                                                labels=positive_labels, 
                                                signature="main",
                                                hyperparam=1, slicewise_weight=slicewise_weight_main,
                                                slices=self.valid_slices)
            
            # loss, info = self.classificate_positive_negative_slices(loss, info, 
            #                                                         output_classification=outputs_bin_main, 
            #                                                         labels=positive_labels, 
            #                                                         slices=self.valid_slices)
            
            # loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx_main[:1], positive_labels_idx)
            # """
            # segmenting PANCREAS loss (containing classify pos and neg)
            # """
            # loss, info = self.slicewise_segment(loss, info, 
            #                                     outputs=outputs_pancreas, 
            #                                     labels=positive_pancreas_labels, 
            #                                     signature="pancreas",
            #                                     hyperparam=1, slicewise_weight=slicewise_weight_pancreas)
            # loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_pancreas, positive_pancreas_labels)
            # loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx_pancreas[:1], positive_pancreas_labels_idx)

            # loss /= 2

            # if lowres_predictions is not None:
            #     for idx in range(len(lowres_predictions)):
            #         _, _, htmp, wtmp = lowres_predictions[idx][predict_targets].shape
            #         labels_down = F.interpolate(positive_labels, size=(htmp, wtmp), mode="bilinear", align_corners=False)
            #         loss, info = self.slicewise_segment(loss, info, 
            #                                             outputs=lowres_predictions[idx][predict_targets], 
            #                                             labels=labels_down, 
            #                                             signature=f"lr_{idx}", 
            #                                             hyperparam=0.5)

            loss *= hyperparam

        
            # loss.backward()#retain_graph=True)
        

        # """
        # inference for training negative (disabled. see inference_for_training)
        # """
        # _, info_neg = self.inference_for_training_negative(epoch=epoch, 
        #                                                    inputs=negative_inputs, 
        #                                                    labels=negative_labels, 
        #                                                    labels_idx=negative_labels_idx,
        #                                                    hyperparam=self.hyperparam_negative*hyperparam,
        #                                                    predict_targets=predict_targets)
        # logger.info(info_neg)
        loss_aggregate += loss
        # import pdb;pdb.set_trace()
        if args.enable_deepspeed:
            self.model.backward(loss_aggregate)
        else:
            self.scaler.scale(loss_aggregate).backward() 

        return loss_aggregate, info, outputs_main, None #outputs_pancreas


    # @torch.enable_grad()
    # def inference_for_training_negative(self, epoch, hyperparam=0.5):
    #     """
    #     training negative. 
    #     skip optimizer zero_grad
    #     """
    #     self.model.train()
    #     # import pdb;pdb.set_trace()
    #     inputs, labels_main, labels_pancreas = self.batch_data.inputs.negative, torch.zeros_like(self.batch_data.labels.main), torch.zeros_like(self.batch_data.labels.pancreas)
    #     labels_idx = self.batch_data.labels.negative_idx
    #     b, c, h, w = labels_main.shape

    #     outputs, aux_outputs = self.model(inputs)
    #     outputs_main = outputs["main"]
    #     outputs_pancreas = outputs["pancreas"]
    #     outputs_bin_main = aux_outputs["pos_neg"][0]
    #     outputs_bin_pancreas = aux_outputs["pos_neg"][1]
    #     outputs_slice_idx = aux_outputs["pos_neg"][2]
    #     lowres_predictions = aux_outputs["lowres_predictions"]

    #     loss, info = 0, "-- [log for negative] -- "

    #     enable_main_losses = (args.pretrain is not None or epoch>=self.tumor_wait_epochs)
    #     ## filter out zero masks (use 2d metric)
    #     """
    #     segmenting tumor loss (containing classify pos and neg)
    #     """
    #     if enable_main_losses:
    #         loss, info = self.slicewise_tumor_segment(loss, info, outputs_main,
    #                                                   loss_fn=self.bce_with_logit_loss)
    #         loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_main, labels_main)
    #         loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_pancreas, labels_pancreas)

    #         loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx[:1], labels_idx)

    #         if lowres_predictions is not None:
    #             for idx in range(len(lowres_predictions)):
    #                 _, _, htmp, wtmp = lowres_predictions[idx]["main"].shape
    #                 labels_down = F.interpolate(labels_main, size=(htmp, wtmp), mode="bilinear", align_corners=False)
    #                 loss, info = self.slicewise_tumor_segment(loss, info, lowres_predictions[idx]["main"], 
    #                                             signature=f"main_{idx}", labels=labels_down, hyperparam=0.5,
    #                                             loss_fn=self.bce_with_logit_loss)
    #     """
    #     segmenting pancreas loss (train all the time)
    #     """
    #     if args.pancreas:
    #         loss, info = self.slicewise_pancreas_segment(loss, info, outputs_pancreas, hyperparam=1,
    #                                                      loss_fn=self.bce_with_logit_loss)
    #         if lowres_predictions is not None:
    #             for idx in range(len(lowres_predictions)):
    #                 _, _, htmp, wtmp = lowres_predictions[idx]["pancreas"].shape
    #                 labels_down = F.interpolate(labels_pancreas, size=(htmp, wtmp), mode="bilinear", align_corners=False)
    #                 loss, info = self.slicewise_pancreas_segment(loss, info, lowres_predictions[idx]["pancreas"],
    #                                             signature=f"pan_{idx}", labels=labels_down, hyperparam=0.5,
    #                                             loss_fn=self.bce_with_logit_loss)

    #         # ## positive in pancreas but negative in tumor, add this loss as supervision
    #         # loss, info = self.slicewise_pancreas_not_tumor_supervision(loss, info, outputs_pancreas)
        
    #     """
    #     metadata classification (commented out for negative training)
    #     """
    #     # if args.metadata and enable_main_losses:
    #     #     loss, info = self.predict_metadata(loss, info, inputs, aux_outputs)


    #     # self.scaler.scale(loss).backward()
    #     # self.scaler.step(self.optimizer) 
    #     loss *= hyperparam
    #     loss.backward()#retain_graph=True)

    #     return loss, info

    def preprocessing(self, batch_data: list):
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=False)


    def preprocessing_with_labels(self, batch_data: list):
        start_time = time.time()
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=True)
        end_time1 = time.time()
        self.time_dict['preprocess'] = end_time1-start_time

    
    def plot_results(self, idx, epoch, suffix="", interval=10, rank="", batch_slicing=slice(None, None, 4), 
                     log_image_dir=None, name=None, batch_data=None):
        # import pdb;pdb.set_trace()
        # if kwargs is not None and len(kwargs)>0:
        #     kwargs = {k:v[::4] for k,v in kwargs.items()}
        self.plot_results_2d(idx=idx, epoch=epoch, suffix=suffix, interval=interval, 
                             batch_slicing=batch_slicing, rank=rank, log_image_dir=log_image_dir, name=name, batch_data=batch_data)

if __name__ == "__main__":
    steps = compute_steps_for_sliding_window(image_size=[544, 544], tile_size=(256, 256), tile_step_size=0.5)
    print(steps)
    steps = compute_steps_for_sliding_window(image_size=[547,], tile_size=(96,), tile_step_size=0.5)
    print(steps)

    gaussian = compute_gaussian(tile_size=(256, 256), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device('cpu'))
    print(gaussian)
    print(gaussian.shape)