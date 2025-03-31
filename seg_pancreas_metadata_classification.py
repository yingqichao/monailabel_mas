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
    stitch_images, postprocess, copy_layer_params, compute_gaussian, compute_steps_for_sliding_window
)
from sample_factory.sample import (
    Batch_data
)
import pandas as pd
import math

from modified_monai.metrics.dce import DCE
import seg_pancreas
from seg_pancreas import (
    seg_pancreas_base, #Batch_data, Inputs, Outputs, Labels
)
from modified_monai.nets.util import (
    Wrap2p5D, WrapUpsample, WrapDownsample, WrapLightweight3D
)
import torch.nn.functional as F
import deepspeed
from deepspeed import DeepSpeedEngine
from torch.amp import autocast, GradScaler
from typing import Union, Tuple, List, Dict
from modified_monai.metrics.dce import compute_iou
from options.base_args import Args
from utils.util import OrderedYaml, get_local_rank
import seg_pancreas_argparse
from options.base_args import Args
from argparse import Namespace
from metric_factory.accuracy_factory import MetricSample
logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args

def collect_params(model: torch.nn.Module, keywords:set):
    params_list = []
    for name, param in model.named_parameters():
        if not any(keyword in name for keyword in keywords):
            params_list.append(name)
    return params_list

class seg_pancreas_metadata_classification(seg_pancreas_base):

    # def init(
    #     self, base_dir=None, mask_pancreas_dir=None,
    # ) -> None:
        
    #     self.base_dir = base_dir
    #     seg_pancreas_base.init(self, base_dir=base_dir)
        
    #     # self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
    #     # logger.info(f"[seg_pancreas_2p5d Pseudo INIT] meta_key_words {self.meta_key_words}")

    def __init__(
        self #, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        self.num_classes_G_phase = 3
        self.num_classes_kuosan = 3

        super().__init__()

        if not args.skip_data_prep:
            logger.info("Preparing training materials...")
            # self.prepare_training_materials()
            from data_factory.metadata_classification_factory import DataFactory
            self.data_factory = DataFactory()
            self.data_factory.prepare_data_typical_3d(use_same_distribution=args.use_same_distribution)
            from metric_factory.accuracy_factory import MetricFactory
            self.metric_factory = MetricFactory()
            ## prepare backbone_model
            from model_preparation.model_factory import ModelFactory
            self.backbone_model_factory = ModelFactory()
            backbone_model_torch = self.get_backbone_pytorch_model()
            self.backbone_model_factory.prepare_model(
                model_torch=backbone_model_torch, 
                fixed_params=[], #collect_params(model_torch, set(['meta_G_phase', 'meta_kuosan']))
            )
            self.backbone_model_factory.switch_to_inference_model()

            ## model 
            model_torch = self.get_pytorch_model()
            best_metric = self.model_factory.prepare_model(
                model_torch=model_torch, 
                fixed_params=[], #collect_params(model_torch, set(['meta_G_phase', 'meta_kuosan']))
            )
            if best_metric is not None:
                self.best_metric = best_metric
            # from loss_factory.slicewise_loss_factory import LossFactory
            # self.loss_factory = LossFactory()   
            self.cross_entropy = nn.CrossEntropyLoss()
            self.l1loss = nn.L1Loss()
            
            from metadata_factory.diagnosis_factory import DiagnosisFactory
            self.diagnosis_factory = DiagnosisFactory()
            self.labels_G, self.labels_zhuanyi = self.diagnosis_factory.prepare_metadata_G_zhuanyi()

        else:
            logger.info("Preparing model... (not preparing other training materials)")
            best_metric = self.model_factory.prepare_model(model_torch=self.get_pytorch_model())
            if best_metric is not None:
                self.best_metric = best_metric
        
        """
        valid slices are only the 1/3 slices in the middle of each inference
        """
        self.valid_inference_slices = slice(args.Z_size//3, args.Z_size-args.Z_size//3, 1)
        # self.slices_stride = args.Z_size//3
    
    def get_backbone_pytorch_model(self):
        from modified_monai.nets.Unet import UNet
        return UNet(
            spatial_dims=2,
            input_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2, 2),
            num_res_units=2,
            kernel_size=5,
            classification=[1],
            upsample_wrapper=WrapUpsample,
            downsample_wrapper=WrapDownsample,
            residual_wrapper=Wrap2p5D,
            batch_size=args.batch_size,
            detach_sub_task=args.detach_neg,
            metadata_classification=[] if not args.metadata else self.metadata_factory.meta_key_words,
            predict_targets = {'main'},
            fuse_all=True,
            pe=True
        )
    
    def get_pytorch_model(self):
        from modified_monai.nets.Unet import UNet
        return UNet(
            spatial_dims=2,
            input_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2, 2),
            num_res_units=2,
            kernel_size=5,
            classification=[],
            upsample_wrapper=WrapUpsample,
            downsample_wrapper=WrapDownsample,
            residual_wrapper=Wrap2p5D,
            batch_size=args.batch_size,
            detach_sub_task=args.detach_neg,
            metadata_classification=[
                    ['meta_G_phase', self.num_classes_G_phase], 
                    ['meta_kuosan', self.num_classes_kuosan]
                ],
            predict_targets = {'main'},
            fuse_all=True,
            pe=True
        )
    
    # def on_val_epoch_start(self):
    #     super().on_val_epoch_start()
    #     if args.enable_deepspeed:
    #         self.backbone_model_factory.switch_to_inference_model()

    # def on_train_epoch_start(self):
    #     super().on_train_epoch_start()
    #     if args.enable_deepspeed:
    #         self.backbone_model_factory.switch_to_training_model()
    
    @torch.no_grad()
    def inference_for_validation(self):
        label_G = self.labels_G[self.batch_data.dataset_name][self.batch_data.image_name]
        label_kuosan = self.labels_zhuanyi[self.batch_data.dataset_name][self.batch_data.image_name]
        
        label_G = torch.tensor([label_G], device=self.batch_data.inputs.main.device)
        label_kuosan = torch.tensor([label_kuosan], device=self.batch_data.inputs.main.device)

        self.model_factory.model.eval()
        input_image = self.batch_data.inputs.main
        with autocast(device_type='cuda', dtype=torch.float32):
            
            outputs, aux_outputs = self.backbone_model_factory.model(input_image, predict_targets={"main"})
            outputs_main = outputs["main"]
            subtask_input = aux_outputs["subtask_input"]
            self.batch_data.outputs.main = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            
            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"}, subtask_input=subtask_input.detach())
            output_meta_G = aux_outputs["meta"]["meta_G_phase"]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"]
            
            loss: torch.Tensor = 0
            info = ""
            loss_G = self.cross_entropy(output_meta_G, label_G)
            # loss_G += self.l1loss(output_meta_G, label_G.float())
            info = f"loss_G: {loss_G.item():.4f}"
            # loss_kuosan = self.cross_entropy(output_meta_kuosan, label_kuosan)
            # loss_kuosan = self.l1loss(output_meta_kuosan, label_kuosan.float())
            # info = f"loss_kuosan: {loss_kuosan.item():.4f}"

            loss += loss_G
            # loss += loss_kuosan
            losses = {"main": loss.item(), 
                      "G": loss_G.item(), 
                    #   "kuosan": loss_kuosan.item()
                      }

        
        self.metric_factory.update_metrics(filename=self.batch_data.image_full_name, 
                                           period=args.EVAL,
                                           outputs={"main": output_meta_G, "kuosan": output_meta_kuosan},
                                           labels={"main": label_G, "kuosan": label_kuosan},
                                           losses=losses,
                                           )

        

    @torch.no_grad()
    def inference_for_testing(self):
        self.model_factory.model.eval()
        with autocast(device_type='cuda', dtype=torch.float32):
            inputs, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.pancreas
            val_outputs, _ = self.model_factory.model(inputs, predict_targets={"main"}) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)

            val_outputs_main = self.post_trans(val_outputs["main"])
            
            self.batch_data.outputs.main = val_outputs_main
    

    @torch.enable_grad()
    def inference_for_training(self):
        # import pdb; pdb.set_trace()
        logger.info(f"dataset_name: {self.batch_data.dataset_name}. image_name: {self.batch_data.image_name}")
        label_G = self.labels_G[self.batch_data.dataset_name][self.batch_data.image_name]
        label_kuosan = self.labels_zhuanyi[self.batch_data.dataset_name][self.batch_data.image_name]

        logger.info(f"label_G: {label_G}. label_kuosan: {label_kuosan}")
        
        label_G = torch.tensor([label_G], device=self.batch_data.inputs.main.device)
        label_kuosan = torch.tensor([label_kuosan], device=self.batch_data.inputs.main.device)

        self.model_factory.model.train()

        input_image = self.batch_data.inputs.main
        losses: Dict[str, float] = None
        with autocast(device_type='cuda', dtype=self.float_type):

            outputs, aux_outputs = self.backbone_model_factory.model(input_image, predict_targets={"main"})
            outputs_main = outputs["main"]
            subtask_input = aux_outputs["subtask_input"]
            self.batch_data.outputs.main = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            
            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"}, subtask_input=subtask_input.detach())
            output_meta_G = aux_outputs["meta"]["meta_G_phase"]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"]
            
            self.batch_data.outputs.main = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            
            loss: torch.Tensor = 0
            info = ""
            loss_G = self.cross_entropy(output_meta_G, label_G)
            # loss_G += self.l1loss(output_meta_G, label_G.float())
            info = f"loss_G: {loss_G.item():.4f}"
            # # loss_kuosan = self.cross_entropy(output_meta_kuosan, label_kuosan)
            # loss_kuosan = self.l1loss(output_meta_kuosan, label_kuosan.float())
            # info = f"loss_kuosan: {loss_kuosan.item():.4f}"

            loss += loss_G
            # loss += loss_kuosan
            losses = {"main": loss.item(), 
                      "G": loss_G.item(), 
                    #   "kuosan": loss_kuosan.item()
                      }

            logger_debug.info(f"epoch: {self.epoch}. loss: {loss.item()}. loss_G: {loss_G.item()}.") # loss_kuosan: {loss_kuosan.item()}")
        
        
        if args.enable_deepspeed:
            self.model_factory.model.backward(loss)
        else:
            self.model_factory.scaler.scale(loss).backward() 

        """
        step after two-passes * two-samples
        """
        if args.enable_deepspeed:
            self.model_factory.model.step()
        else:
            for optimizer, params in zip(self.model_factory.optimizers, self.model_factory.model_params):
                # optimizer.step()
                try:
                    self.model_factory.scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(params, 10)
                    self.model_factory.scaler.step(optimizer) 
                    optimizer.zero_grad()
                except AssertionError as e:
                    logger.info(f"An error occurred: {e}")

            self.model_factory.scaler.update()

        self.global_training_step += 1

        
        ## get metric also in training
        self.metric_factory.update_metrics(filename=self.batch_data.image_full_name, 
                                           period=args.TRAIN,
                                           outputs={"main": output_meta_G, "kuosan": output_meta_kuosan},
                                           labels={"main": label_G, "kuosan": label_kuosan},
                                           losses=losses,
                                           )

        return loss.item(), info
    
    @torch.no_grad()
    def visualize_all_predictions(self):
        # log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt", args.mode)
        ckpts_list = [args.pretrain]

        for ckpt_path in ckpts_list:
            """
            model loading
            """
            print(f"working for model: {ckpt_path}")

            self.model_factory.switch_to_inference_model(tag=ckpt_path)
            ckpt_base = ckpt_path.split(".")[0]



            logger.info(f"start visualizing validation set")
            for idx_val, batch_data in enumerate(tqdm(self.data_factory.val_loader, disable=not self.is_master_process)):
                batch_data: list = [item.to(device) for item in batch_data]
                self.preprocessing_with_labels(batch_data, mode=args.EVAL)
                self.inference_for_validation()

            result_metrices: Dict[str, Dict[str, float]] = self.metric_factory.get_epoch_metrics(period=args.EVAL)
            # metric: float = result_metrices["main"]["average"]
            per_sample: Dict[str, MetricSample] = result_metrices["main"]["per_sample"]
            confusion_matrix_G = np.zeros((self.num_classes_G_phase, self.num_classes_G_phase))
            confusion_matric_kuosan = np.zeros((self.num_classes_kuosan, self.num_classes_kuosan))
            acc_main, acc_kuosan = 0, 0
            for filename, metric_sample in per_sample.items():
                metric_sample: MetricSample
                for k in ["main", "kuosan"]:
                    is_correct = metric_sample.metrices[k][-1]
                    item = metric_sample.metrices[f"{k}_detail"][-1]
                    pred, gt = item[0], item[1]
                    if k == "main":
                        confusion_matrix_G[gt, pred] += 1
                        acc_main += is_correct
                    else:
                        confusion_matric_kuosan[gt, pred] += 1
                        acc_kuosan += is_correct
            
            acc_main /= len(per_sample)
            acc_kuosan /= len(per_sample)
            logger_debug.info("confusion_matrix_G:")
            logger_debug.info(f"{confusion_matrix_G}")
            logger_debug.info("confusion_matrix_kuosan:")
            logger_debug.info(f"{confusion_matric_kuosan}")
            logger_debug.info(f"[Validation Epoch Kpi] Epoch {self.epoch}. validation kpi G: {acc_main}. validation kpi kuosan: {acc_kuosan}")
            self.metric_factory.print_sample_kpis(period=args.EVAL, epoch="VISUALIZE")


        