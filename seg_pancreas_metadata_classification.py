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

        super().__init__()

        if not args.skip_data_prep:
            logger.info("Preparing training materials...")
            # self.prepare_training_materials()
            from data_factory.metadata_classification_factory import DataFactory
            self.data_factory = DataFactory()
            self.data_factory.prepare_data_typical_3d(use_same_distribution=args.use_same_distribution)
            from metric_factory.accuracy_factory import MetricFactory
            self.metric_factory = MetricFactory()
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
            metadata_classification=[['meta_G_phase',3], ['meta_kuosan',3]],
            predict_targets = {'main'},
            fuse_all=True,
            pe=True
        )


    
    @torch.no_grad()
    def inference_for_validation(self):
        label_G = self.labels_G[self.batch_data.dataset_name][self.batch_data.image_name]
        label_kuosan = self.labels_zhuanyi[self.batch_data.dataset_name][self.batch_data.image_name]
        
        label_G = torch.tensor([label_G], device=self.batch_data.inputs.main.device)
        label_kuosan = torch.tensor([label_kuosan], device=self.batch_data.inputs.main.device)

        self.model_factory.model.eval()
        input_image = self.batch_data.inputs.main
        with autocast(device_type='cuda', dtype=torch.float32):
            
            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"})
            outputs_main = outputs["main"]
            self.batch_data.outputs.main = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            output_meta_G = aux_outputs["meta"]["meta_G_phase"]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"]
            
            loss: torch.Tensor = 0
            info = ""
            loss_G = self.cross_entropy(output_meta_G, label_G)
            info = f"loss_G: {loss_G.item():.4f}"
            loss_kuosan = self.cross_entropy(output_meta_kuosan, label_kuosan)
            info = f"loss_kuosan: {loss_kuosan.item():.4f}"

            loss += loss_G
            loss += loss_kuosan
            losses = {"main": loss.item(), "G": loss_G.item(), "kuosan": loss_kuosan.item()}

            logger_debug.info(f"epoch: {self.epoch}. loss: {loss.item()}. loss_G: {loss_G.item()}. loss_kuosan: {loss_kuosan.item()}")
            
        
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

            outputs, aux_outputs = self.model_factory.model(input_image, predict_targets={"main"})
            outputs_main = outputs["main"]
            output_meta_G = aux_outputs["meta"]["meta_G_phase"]
            output_meta_kuosan = aux_outputs["meta"]["meta_kuosan"]
            
            self.batch_data.outputs.main = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            
            loss: torch.Tensor = 0
            info = ""
            loss_G = self.cross_entropy(output_meta_G, label_G)
            info = f"loss_G: {loss_G.item():.4f}"
            loss_kuosan = self.cross_entropy(output_meta_kuosan, label_kuosan)
            info = f"loss_kuosan: {loss_kuosan.item():.4f}"

            loss += loss_G
            loss += loss_kuosan
            losses = {"main": loss.item(), "G": loss_G.item(), "kuosan": loss_kuosan.item()}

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

        
        ## get metric also in training
        self.metric_factory.update_metrics(filename=self.batch_data.image_full_name, 
                                           period=args.TRAIN,
                                           outputs={"main": output_meta_G, "kuosan": output_meta_kuosan},
                                           labels={"main": label_G, "kuosan": label_kuosan},
                                           losses=losses,
                                           )

        return loss.item(), info
    

    @torch.no_grad()
    def sliding_window_slicewise_infer(self, model: nn.Module, data: MetaTensor, input_aux: torch.Tensor=None, slices_roi: List[int] = None):
        # self.valid_inference_slices = slice(args.Z_size//4, args.Z_size-args.Z_size//4, 1)
        model.eval()
        slices_per_inference = args.Z_size
        slices_stride = args.Z_size//3                                                               ## KEEP IT FIXED. only inference center 1/3
        b, c, h, w, s = data.shape
        pred_main: MetaTensor = data.clone().zero_()
        pred_main.data = pred_main.data-10                                                           ## -10 is because if the tensors are zero, after sigmoid they will become thresh
        pred_main.meta = data.meta.copy()
        h_start = max(0,(h-args.val_spatial_size)//2)
        w_start = max(0,(w-args.val_spatial_size)//2)
        # pred_pancreas: MetaTensor = data.clone().zero_()
        # slices_main_posneg = torch.zeros((s,1),device=data.device)

        ####### for now we infer all slices. because pancreas pred may have OOD
        # if slices_roi is None:
        ## infer all slices
        max_slices = s ## if we only want to infer some slices
        begin_idx = max(0,(s-max_slices)//2)
        end_idx = min(s, begin_idx+max_slices)
        # else:
        #     s_begin, s_end = slices_roi
        #     s_center = (s_begin+s_end)//2
        #     begin_idx = s_begin-slices_stride
        #     end_idx = s_end+slices_stride

        #     begin_idx = max(0, begin_idx)
        #     end_idx = min(s, end_idx)


        for i in tqdm(range(begin_idx, end_idx, slices_stride)):
            start = min(i, s-slices_per_inference) #max(0, i - 2)
            end = start+slices_per_inference #min(i+slices_per_inference, s)
            
            
            data_slices = data[:, :, h_start:h_start+args.val_spatial_size, w_start:w_start+args.val_spatial_size, start:end]
            input_slice = data_slices

            
            # Forward pass
            val_outputs, aux_outputs = model(input_slice, predict_targets={"main"}) 
            val_outputs_main: torch.Tensor = val_outputs["main"]
          
            
            """
            Update prediction
            """
            pred_main.data[..., h_start:h_start+args.val_spatial_size, w_start:w_start+args.val_spatial_size, start+slices_stride:end-slices_stride] = val_outputs_main[..., slices_stride:-slices_stride].detach()
            del val_outputs_main
            torch.cuda.empty_cache()
        

        logger.info(f"[DEBUG] size of pred_main: {pred_main.shape}")

        return pred_main #slices_main_posneg



    @torch.no_grad()
    def inference_for_visualization(self, data: MetaTensor, input_aux: MetaTensor=None, idx=None):
        
        logger.info(f"datashape: {data.shape} {input_aux.shape}")
        self.model_factory.model.eval()
        """
        first input image and zeros, predict pancreas
        """
        pred_main = self.sliding_window_slicewise_infer(model=self.model_factory.model, data=data, input_aux=None)
        self.batch_data.outputs.main = self.post_trans(pred_main)
        

    @torch.no_grad()
    def inferer(self, data: MetaTensor, labels_main: MetaTensor=None, model: nn.Module=None, new_scale: List[float] = [0.7, 0.7, 1], seg_img: torch.Tensor=None):
        """
        inputs:
        data
        seg_img: from totalsegmentator, shape would be H W S, without B and C
        """
        # import pdb;pdb.set_trace()
        label_pancreas: MetaTensor = data.clone().zero_()
        label_pancreas.meta = data.meta.copy()
        label_pancreas.data = seg_img[None, None]

        filename = data.meta['filename_or_obj']
        from modified_monai.transforms.rand_slice_crop import rescale_nifti, get_roi
        if model is None:
            model = self.model_factory.model

        b, c, h_unscale, w_unscale, s_unscale = data.shape
        model.eval()
        logger.info(f"[inferer debug before inference] {data.max()} {data.min()} {data.shape}")

        # (data,) = self.window_adjust(inputs=[data])
        self.batch_data: Batch_data = Batch_data()
        self.batch_data.inputs.main = data
        self.batch_data.labels.pancreas = label_pancreas
        if labels_main is not None:
            self.batch_data.labels.main = self.post_trans(labels_main)
        # self.plot_results(idx=0, interval=5, rank=str(get_local_rank()), batch_slicing=slice(None, None, 2), 
        #                   name=f"{filename}_origin.{args.img_ext}")


        ###### rescale niftii and prepare roi from pancreas mask

        affine: torch.Tensor = data.meta.get('affine', None)
        original_scale = [abs(affine[0,0].item()), abs(affine[1,1].item()), abs(affine[2,2].item())]
        data = rescale_nifti(img=data, new_scale=new_scale, original_scale=original_scale, filename=filename)
        label_pancreas = rescale_nifti(img=label_pancreas, new_scale=new_scale, original_scale=original_scale, filename=filename)
        # if labels_main is not None:
            # labels_main = rescale_nifti(img=labels_main, new_scale=new_scale, original_scale=original_scale, filename=filename)

        (h_min, h_max), (w_min, w_max), (s_min, s_max) = get_roi(img=label_pancreas[0])
        h_center, w_center, s_center = (h_min+h_max)//2, (s_min+s_max)//2, (s_min+s_max)//2
        # s_max, s_min = int((s_max*original_scale[-1])/new_scale[-1]), int((s_min*original_scale[-1])/new_scale[-1])

        ###### since UNET downsampled five times with stride 2, 2-D shape should be divisable by 32

        b, c, orih, oriw, s = data.shape
        newh = math.ceil(orih/32)*32
        neww = math.ceil(oriw/32)*32
        h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        h, w = newh, neww

        data = F.pad(data, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))
        # data = F.interpolate(data, size=(h, w, s), mode="trilinear", align_corners=False)

        logger.info(f"{data.min()} {data.max()}")
        
        # pred_pancreas: MetaTensor = data.clone().zero_()
        # self.slices_main_posneg = torch.zeros((s,1),device=data.device)
        # self.slices_pancreas_posneg = torch.zeros((s,1),device=data.device)

        pred_main: MetaTensor = self.sliding_window_slicewise_infer(model=self.model_factory.model, data=data, input_aux=None, slices_roi=(s_min, s_max))

        """
        redo the interpolation
        """
        if h_right>0:
            pred_main = pred_main[..., h_left:-h_right, :, :]
            data = data[..., h_left:-h_right, :, :]
        if w_right>0:
            pred_main = pred_main[..., :, w_left:-w_right, :]
            data = data[..., :, w_left:-w_right, :]
        # pred_pancreas = pred_pancreas[..., h_left:-h_right, w_left:-w_right, :]
        # data = data[..., h_left:-h_right, w_left:-w_right, :]

        """
        for local debugging
        """
        # import pdb;pdb.set_trace()
        self.batch_data: Batch_data = Batch_data()
        self.batch_data.inputs.main = data
        self.batch_data.outputs.main = self.post_trans(pred_main)
        self.batch_data.labels.pancreas = label_pancreas
            
        self.plot_results(idx=0, interval=5, rank=str(get_local_rank()), batch_slicing=slice(None, None, 2), 
                          name=f"{filename}.{args.img_ext}")

        """
        redo rescaling of the niftii
        """
        # import pdb;pdb.set_trace()
        pred_main = F.interpolate(pred_main, size=tuple([h_unscale, w_unscale, s_unscale]), mode='trilinear', align_corners=False)
        # data = F.interpolate(data, size=tuple([h_unscale, w_unscale, s_unscale]), mode='trilinear', align_corners=False)
    

        return pred_main[0], None


    def one_pass(self, inputs_list: List[MetaTensor], 
                 labels_list: List[MetaTensor], labels_pancreas_list: List[MetaTensor], 
                 labels_idx_list: List[MetaTensor]=None, labels_pancreas_idx_list: List[MetaTensor]=None, 
                 info: str="", hyperparam=1, 
                 slicewise_weight_main: List[MetaTensor]=None, slicewise_weight_pancreas: List[MetaTensor]=None):
        # self.model_factory.model.train()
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

            outputs, aux_outputs = self.model_factory.model(positive_inputs, predict_targets={"main"})
            outputs_main = outputs["main"]
            # outputs_pancreas = outputs["pancreas"]
            # outputs_bin_main = aux_outputs["pos_neg"][0]
            # outputs_bin_pancreas = aux_outputs["pos_neg"][1]
            # outputs_slice_idx_main = aux_outputs["pos_neg"][1]
            # outputs_slice_idx_pancreas = aux_outputs["pos_neg"][2]
            # lowres_predictions = aux_outputs["lowres_predictions"]
            ## investigate diff between predictions
            output_main_temp: MetaTensor = self.post_trans(outputs_main) #, self.post_trans(outputs_pancreas)
            positive_labels_temp: MetaTensor = positive_labels if not args.enable_sdf else self.post_trans(positive_labels)
            gt_main_mean = positive_labels_temp.mean()
            gt_pancreas_mean = positive_pancreas_labels.mean()
            pred_main_mean = output_main_temp.mean() #, output_pancreas_temp.mean()
            # output_diff = (output_main_temp-output_pancreas_temp).abs().mean()


            loss: torch.Tensor = 0
            info += f"main_gt:{100*gt_main_mean.item():.5f}/{100*pred_main_mean.item():.5f}, panc_gt:{100*gt_pancreas_mean.item():.5f}"

            """
            segmenting PNET loss (containing classify pos and neg)
            """
            loss, info, (loss_dice, loss_focal) = self.loss_factory.slicewise_segment(loss=loss, info=info, 
                                                outputs=outputs_main, 
                                                labels=positive_labels, 
                                                labels_pancreas=positive_pancreas_labels,
                                                signature="main",
                                                hyperparam=1, slicewise_weight=slicewise_weight_main,
                                                slices=self.valid_inference_slices,
                                                use_dice_loss=True)
            # loss, info = self.loss_factory.classificate_positive_negative_slices(loss=loss, info=info, 
            #                                                         output_classification=outputs_bin_main, 
            #                                                         labels=positive_labels, 
            #                                                         slices=self.valid_inference_slices)
            # loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx_main[:1], positive_labels_idx)
           

            loss *= hyperparam
        

        loss_aggregate: torch.Tensor = loss
        if args.enable_deepspeed:
            self.model_factory.model.backward(loss_aggregate)
        else:
            self.model_factory.scaler.scale(loss_aggregate).backward() 

        losses: Dict[str, float] = {}
        losses["main"] = loss_aggregate.item()
        losses["dice"] = loss_dice.item()
        losses["focal"] = loss_focal.item()
        return losses, info, outputs_main, None #outputs_pancreas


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


if __name__ == "__main__":
    steps = compute_steps_for_sliding_window(image_size=[544, 544], tile_size=(256, 256), tile_step_size=0.5)
    print(steps)
    steps = compute_steps_for_sliding_window(image_size=[547,], tile_size=(96,), tile_step_size=0.5)
    print(steps)

    gaussian = compute_gaussian(tile_size=(256, 256), sigma_scale=1. / 8, value_scaling_factor=10, device=torch.device('cpu'))
    print(gaussian)
    print(gaussian.shape)