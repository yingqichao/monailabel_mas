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
    KeepLargestConnectedComponent,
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
        self.num_classes_G_phase = 2
        self.num_classes_kuosan = 2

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
                tag=args.backbone_pretrain,
                fixed_params=[], #collect_params(model_torch, set(['meta_G_phase', 'meta_kuosan']))
            )
            log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt", args.mode, args.signature)                   ### force save training model
            self.backbone_model_factory.save_model(log_ckpt_dir, "Inference.pth", epoch=self.epoch)       ### STORE A TEMP MODEL FOR INFERENCE
            self.backbone_model_factory.switch_to_inference_model()

            ## model 
            model_torch = self.get_pytorch_model()
            best_metric = self.model_factory.prepare_model(
                model_torch=model_torch, 
                tag=args.pretrain,
                fixed_params=[], #collect_params(model_torch, set(['meta_G_phase', 'meta_kuosan']))
            )
            if best_metric is not None:
                self.best_metric = best_metric
            # from loss_factory.slicewise_loss_factory import LossFactory
            # self.loss_factory = LossFactory()   
            self.cross_entropy = nn.CrossEntropyLoss()
            self.binary_cross_entropy_with_logit = nn.BCEWithLogitsLoss()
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
        self.post_trans_pred = Compose(
                [
                    Activations(sigmoid=True), 
                    AsDiscrete(threshold=0.5),
                    KeepLargestConnectedComponent(
                        applied_labels=[1],  # Apply to label 1 (e.g., tumor)
                        connectivity=3,      # 3D connectivity for volumetric data
                        num_components=1     # Keep only the largest component),
                    )
                ]
            )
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
            pe=True,
            enable_hack=False,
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
                    ['meta_G_phase', self.num_classes_G_phase, 4],  # last digit denote aux_input, which is 3d bbx
                    ['meta_kuosan', self.num_classes_kuosan, 4]
                ],
            predict_targets = {'main'},
            fuse_all=True,
            pe=True,
            enable_hack=True,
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
            max_sdf_value = outputs_main.max().item()
            last_feat = aux_outputs["subtask_input"]
            self.batch_data.outputs.main = self.post_trans_pred(outputs_main)

            if args.feat_crop:
                subtask_input, bbx_info = self.get_roi(feat=last_feat.detach(),
                                            masks=[
                                                self.batch_data.outputs.main,
                                                self.batch_data.labels.pancreas,
                                                ],
                                            max_sdf_value=max_sdf_value,
                                            )
                bbx_info = torch.tensor(bbx_info, device=self.batch_data.inputs.main.device).unsqueeze(0)
            else:
                subtask_input = last_feat.detach()

            del last_feat
            import gc
            gc.collect()  # Force garbage collection
            torch.cuda.empty_cache()  # Release unused GPU memory
            
            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"}, subtask_input=subtask_input, 
                                                            aux_input={"meta_G_phase": bbx_info, "meta_kuosan": bbx_info})
            output_meta_G = aux_outputs["meta"]["meta_G_phase"][:,:1]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"][:,:1]
            output_meta_G_direct = aux_outputs["meta_direct"]["meta_G_phase"][:,:1]
            output_meta_kuosan_direct = aux_outputs["meta_direct"]["meta_kuosan"][:,:1]
            
            loss: torch.Tensor = 0
            info = ""
            label_G = label_G.unsqueeze(-1).float()
            label_kuosan = label_kuosan.unsqueeze(-1).float()
            loss_G = self.binary_cross_entropy_with_logit(output_meta_G, label_G)
            loss_G_direct = self.binary_cross_entropy_with_logit(output_meta_G_direct, label_G)
            info = f"loss_G: {loss_G.item():.4f}"
            info = f"loss_G_direct: {loss_G_direct.item():.4f}"
            loss_kuosan = self.binary_cross_entropy_with_logit(output_meta_kuosan, label_kuosan)
            loss_kuosan_direct = self.binary_cross_entropy_with_logit(output_meta_kuosan_direct, label_kuosan)
            info = f"loss_kuosan: {loss_kuosan.item():.4f}"
            info = f"loss_kuosan_direct: {loss_kuosan_direct.item():.4f}"

            output_meta_G = torch.sigmoid(output_meta_G)
            output_meta_kuosan = torch.sigmoid(output_meta_kuosan)
            output_meta_G_direct = torch.sigmoid(output_meta_G_direct)
            output_meta_kuosan_direct = torch.sigmoid(output_meta_kuosan_direct)

            loss += loss_G
            #### add hyperparam to weight the loss for linba balance
            loss += (0.2 if label_kuosan==0 else 1.) * loss_kuosan 
            losses = {"main": loss.item(), 
                      "G": loss_G.item(), 
                      "kuosan": loss_kuosan.item(),
                      "G_direct": loss_G_direct.item(),
                      "kuosan_direct": loss_kuosan_direct.item(),
                      }

        info = bbx_info
        self.metric_factory.update_metrics(filename=self.batch_data.image_full_name, 
                                           period=args.EVAL,
                                           outputs={"main": output_meta_G, "kuosan": output_meta_kuosan, 
                                                    "main_direct": output_meta_G_direct, "kuosan_direct": output_meta_kuosan_direct},
                                           labels={"main": label_G, "kuosan": label_kuosan,
                                                    "main_direct": label_G, "kuosan_direct": label_kuosan},
                                           losses=losses,
                                           info=info,
                                           )

        

    @torch.no_grad()
    def inference_for_testing(self):
        self.model_factory.model.eval()
        with autocast(device_type='cuda', dtype=torch.float32):
            inputs, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.pancreas
            val_outputs, _ = self.model_factory.model(inputs, predict_targets={"main"}) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)

            val_outputs_main = self.post_trans_pred(val_outputs["main"])
            
            self.batch_data.outputs.main = val_outputs_main
    

    def get_roi(self, feat: MetaTensor, masks: List[MetaTensor], 
                output_size: List[int]=(128,128,64), scale: List[float] = [0.7, 0.7, 1],
                max_sdf_value: int = 0):
        """
        differences with that in rand_crop
        - mask here is B C H W S -> C H W S
        - mask is post sigmoid
        """
        # import pdb; pdb.set_trace()
        # max_sdf_value = 0
        bbx_info = [(0,0,0,0), (0,0,0,0), (0,0,0,0)]
        for idx_mask, mask in enumerate(masks):
            
            ## remove batch dimension
            mask = mask[0]
            ## remove channel dimension
            collapsed_mask = mask[0]
            # Find the first and last indices in each dimension where the sum is >= threshold
            h_sum = collapsed_mask.sum(dim=(1, 2))
            w_sum = collapsed_mask.sum(dim=(0, 2))
            s_sum = collapsed_mask.sum(dim=(0, 1))

            thresh = 20 #args.min_tumor_size_required
            h_indices = torch.nonzero(h_sum >= thresh).squeeze()
            w_indices = torch.nonzero(w_sum >= thresh).squeeze()
            s_indices = torch.nonzero(s_sum >= thresh).squeeze()

            # Get the first and last indices for each dimension
            try:
                h_min, h_max = h_indices[0].item(), h_indices[-1].item()
                w_min, w_max = w_indices[0].item(), w_indices[-1].item()
                s_min, s_max = s_indices[0].item(), s_indices[-1].item()
            except Exception as e:
                logger.info("no tumor detected. use pancreas mask.")
                continue

            # (h_min, h_max), (w_min, w_max), (s_min, s_max)
            idx_info = [
                (h_min, h_max, (h_min+h_max)//2, h_max-h_min),
                (w_min, w_max, (w_min+w_max)//2, w_max-w_min),
                (s_min, s_max, (s_min+s_max)//2, s_max-s_min)
            ]
            if idx_mask==0:
                bbx_info = idx_info

            #### crop
            mask_size = mask.shape[1:] 
            rnd_begin = [0, 0, 0]
            ## for x-y, crop a random size within original shape and required roi size
            ## and then interpolate to the roi size
            bbx, bbx_cropped = [], []

            for idx in range(3):      
                """
                maximally ensure that the roi is centered in the input
                the np.random.randint part is a perturbation
                """
                idx_start, idx_end, idx_center, interval = idx_info[idx]
                bbx.append((idx_start,idx_end))
                rnd_center = np.random.randint(idx_center-output_size[idx]//8, 
                                            idx_center+output_size[idx]//8)
                
                rnd_begin[idx] = max(0, idx_center-output_size[idx]//2)
                
                rnd_begin[idx] = min(mask_size[idx]-output_size[idx], rnd_begin[idx])
                rnd_begin[idx] = max(0, rnd_begin[idx])
                bbx_cropped.append((rnd_begin[idx], rnd_begin[idx]+output_size[idx]))

            logger.info(f"RANK {get_local_rank()} [MetaCrop] Size {mask_size} rnd_begin: {rnd_begin} Cropped: {bbx_cropped} Bbx: {bbx}")
            
            ## feat is in shape S C H W
            feat_cropped = feat.as_tensor()[
                                    rnd_begin[2]:rnd_begin[2]+output_size[2],
                                    :,
                                    rnd_begin[0]:rnd_begin[0]+output_size[0],
                                    rnd_begin[1]:rnd_begin[1]+output_size[1],
                                    ]

            scaled_bbx = [item[-1]*s for item, s in zip(bbx_info, scale)]
            aux_info = scaled_bbx + [max_sdf_value]
            logger.info(f"RANK {get_local_rank()} [MetaAuxInfo] : {aux_info}")
            return feat_cropped, aux_info
        
        raise NotImplementedError("Error in the masks provided in get_roi (meta_classification)")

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
            max_sdf_value = outputs_main.max().item()
            last_feat = aux_outputs["subtask_input"]
            self.batch_data.outputs.main = self.post_trans_pred(outputs_main)

            if args.feat_crop:
                subtask_input, bbx_info = self.get_roi(feat=last_feat.detach(),
                                            masks=[
                                                self.batch_data.outputs.main,
                                                self.batch_data.labels.pancreas,
                                                ],
                                            max_sdf_value=max_sdf_value,
                                            )
                bbx_info = torch.tensor(bbx_info, device=self.batch_data.inputs.main.device).unsqueeze(0)
            else:
                subtask_input = last_feat.detach()

            del last_feat
            import gc
            gc.collect()  # Force garbage collection
            torch.cuda.empty_cache()  # Release unused GPU memory
            
            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"}, subtask_input=subtask_input, 
                                                            aux_input={"meta_G_phase": bbx_info, "meta_kuosan": bbx_info})
            output_meta_G = aux_outputs["meta"]["meta_G_phase"][:,:1]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"][:,:1]
            output_meta_G_direct = aux_outputs["meta_direct"]["meta_G_phase"][:,:1]
            output_meta_kuosan_direct = aux_outputs["meta_direct"]["meta_kuosan"][:,:1]
            
            loss: torch.Tensor = 0
            info = ""
            label_G = label_G.unsqueeze(-1).float()
            label_kuosan = label_kuosan.unsqueeze(-1).float()
            loss_G = self.binary_cross_entropy_with_logit(output_meta_G, label_G)
            loss_G_direct = self.binary_cross_entropy_with_logit(output_meta_G_direct, label_G)
            info = f"loss_G: {loss_G.item():.4f}"
            info = f"loss_G_direct: {loss_G_direct.item():.4f}"
            loss_kuosan = self.binary_cross_entropy_with_logit(output_meta_kuosan, label_kuosan)
            loss_kuosan_direct = self.binary_cross_entropy_with_logit(output_meta_kuosan_direct, label_kuosan)
            info = f"loss_kuosan: {loss_kuosan.item():.4f}"
            info = f"loss_kuosan_direct: {loss_kuosan_direct.item():.4f}"

            output_meta_G = torch.sigmoid(output_meta_G)
            output_meta_kuosan = torch.sigmoid(output_meta_kuosan)
            output_meta_G_direct = torch.sigmoid(output_meta_G_direct)
            output_meta_kuosan_direct = torch.sigmoid(output_meta_kuosan_direct)

            loss += loss_G
            #### add hyperparam to weight the loss for linba balance
            loss += (0.2 if label_kuosan==0 else 1.) * loss_kuosan 
            losses = {"main": loss.item(), 
                      "G": loss_G.item(), 
                      "kuosan": loss_kuosan.item(),
                      "G_direct": loss_G_direct.item(),
                      "kuosan_direct": loss_kuosan_direct.item(),
                      }

            logger_debug.info(f"epoch: {self.epoch}. loss: {loss.item()}. loss_G: {loss_G.item()}. loss_kuosan: {loss_kuosan.item()}")
        
        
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

        info = bbx_info
        ## get metric also in training
        self.metric_factory.update_metrics(filename=self.batch_data.image_full_name, 
                                           period=args.TRAIN,
                                           outputs={"main": output_meta_G, "kuosan": output_meta_kuosan, 
                                                    "main_direct": output_meta_G_direct, "kuosan_direct": output_meta_kuosan_direct},
                                           labels={"main": label_G, "kuosan": label_kuosan,
                                                    "main_direct": label_G, "kuosan_direct": label_kuosan},
                                           losses=losses,
                                           info=info,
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


        