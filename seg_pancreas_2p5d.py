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
    stitch_images, postprocess, copy_layer_params
)
import pandas as pd
from icassp_dataprocess.data_preprocess import get_Z_location


from modified_monai.metrics.dce import DCE
from seg_pancreas import (
    seg_pancreas_base, #Batch_data, Inputs, Outputs, Labels
)
from modified_monai.nets.util import (
    Wrap2p5D, WrapUpsample, WrapDownsample
)
import torch.nn.functional as F
import deepspeed

class Inputs():
    def __init__(self):
        self.main: MetaTensor = None
        self.negative: MetaTensor = None

    def reset(self):
        self.main = None
        self.negative = None

class Outputs():
    def __init__(self):
        self.main: MetaTensor = None
        self.pancreas: MetaTensor = None

    def reset(self):
        self.main = None
        self.pancreas = None

class Labels():
    def __init__(self):
        self.main: MetaTensor = None
        self.pancreas: MetaTensor = None
        self.main_idx: MetaTensor = None
        self.negative_idx: MetaTensor = None

    def reset(self):
        self.main = None
        self.pancreas = None
        self.main_idx: MetaTensor = None
        self.negative_idx: MetaTensor = None

class Batch_data():
    """inputs, outputs, labels of model"""
    def __init__(self):
        self.inputs: Inputs = Inputs()
        self.outputs: Outputs = Outputs()
        self.labels: Labels = Labels()

    def __iter__(self):
        # first tumor then pancreas
        res = []
        if self.labels.main is not None:
            res += [self.labels.main,]
        if self.outputs.main is not None:
            res += [self.outputs.main,]
        if self.labels.pancreas is not None:    
            res += [self.labels.pancreas,]
        if self.outputs.pancreas is not None:    
            res += [self.outputs.pancreas,]
        yield from res

    def __getitem__(self, key):
        return None

    def reset(self):
        self.inputs.reset()
        self.outputs.reset()
        self.labels.reset()

class Args:
    mode = "2p5d"
    pretrain = ""
    model = "default"
    signature = "2p5d_latest"
    disable_tb = True
    detach_neg = True
    normalized = True
    pancreas = True
    metadata = True
    eval = None
    skip_data_prep = True  ## skip if using it in monailabel

class seg_pancreas_2p5d(seg_pancreas_base):

    def init(
        self, args=None, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        
        self.base_dir = base_dir
        seg_pancreas_base.init(self, base_dir=base_dir)
        
        self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
        print(f"[seg_pancreas_2p5d Pseudo INIT] meta_key_words {self.meta_key_words}")

    def __init__(
        self, args=None, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        if args is None:
            print("[seg_pancreas_2p5d] USING DEFAULT ARGS")
            args = Args()

        super().__init__(args=args)
        self.args = args

        """
        task-related variables
        """
        self.batch_data = Batch_data()
        self.spatial_size = 448 #512 or 384
        self.crop_size = 384
        self.val_spatial_size = 448 #512 or 384
        self.val_crop_size = 448
        self.batch_size = 1
        self.class_labels = None
        self.learning_rate = 5e-3
        self.stride_slice = 1
        self.test_metric_thresh = 0.5
        self.val_epoch_thresh = 50 if self.args.pretrain is None else -1
        self.test_sample_interval = 10

        self.num_epoch  = 1000
        self.num_epoch = self.num_epoch if self.args.eval is False else 1

        base_dir_default = "/raid/datasets/origin_normalized" if self.args.normalized else "/raid/datasets/origin"
        self.base_dir = base_dir_default if base_dir is None else base_dir

        self.image_dir = os.path.join(self.base_dir, 'images_A')
        self.mask_dir = os.path.join(self.base_dir, 'Mask_A')
        # self.negative_dir='/raid/datasets/origin_negative_2d_slices/images_A'

        mask_pancreas_dir_default = "/raid/datasets/425file_normalized_organ_segmentation"
        self.mask_pancreas_dir = mask_pancreas_dir_default if mask_pancreas_dir is None else mask_pancreas_dir

        self.file_format=".nii.gz"
        self.Z_size = 32
        self.Z_kernel = 3
        # self.roi_size = (512, 512, self.Z_size)
        self.val_print_interval = 1

        print("dir paths set")
        # self.image_test_dir='/raid/datasets/origin_normalized/images_A' ## for debugging
        self.image_test_dir=[
                '/raid/datasets/184file_normalized/images_A',
                 '/raid/datasets/207file_normalized/images_A2',
            ]

        """
        prepare dataset and model
        """
        self.cross_entropy = nn.CrossEntropyLoss().to(self.device)

        self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
        print(f"[seg_pancreas_2p5d INIT] meta_key_words {self.meta_key_words}")
        # 添加检查，如果设置了skip_data_prep标志，就跳过数据准备
        if not hasattr(self.args, 'skip_data_prep') or not self.args.skip_data_prep:
            self.prepare_everything()

            ## TODO discover training with deepspeed
            # self.ds_config = {
            #     "tensor_parallel": {
            #         "tp_size": 4  # Number of GPUs for tensor parallelism
            #     },
            #     "dtype": torch.float16,  # Use mixed precision for memory efficiency
            # }

            # model_engine, optimizer, _, _ = deepspeed.initialize(args=cmd_args,
            #                                          model=model,
            #                                          model_parameters=params)

            


    def prepare_data(self):
        return self.prepare_data_typical_3d()
    

    def prepare_model(self, pretrain=None):
        #### we need to in most times retain the shape of b*d, c, h, w to save casting
        
        from modified_monai.nets.Unet import UNet
        self.model = UNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2, 2),
            num_res_units=2,
            kernel_size=5,
            classification=[1,1,1],
            upsample_wrapper=WrapUpsample,
            downsample_wrapper=WrapDownsample,
            residual_wrapper=Wrap2p5D,
            batch_size=self.batch_size,
            detach_sub_task=self.args.detach_neg,
            metadata_classification=[] if not self.args.metadata else self.meta_key_words,
            predict_targets = {'main', 'pancreas'}
        )

        # 只在训练时使用DDP，导出ONNX时不需要
        if not hasattr(self.args, 'skip_data_prep') or not self.args.skip_data_prep:
            self.model = DistributedDataParallel(
                self.model.to(self.device), 
                device_ids=[self.device], 
                bucket_cap_mb=100, 
                find_unused_parameters=True
            )
        else:
            self.model = self.model.to(self.device)

        if pretrain is not None and isinstance(pretrain, str):  # 确保pretrain是字符串
            load_path = os.path.join("/raid/monai_ckpt", self.args.mode, pretrain)
            print(f"loading pretrain from: {load_path}")
            data = torch.load(load_path, map_location=f'{self.device}')
            self.model.load_state_dict(data, strict=False)
        else:
            copy_layer_params(module_dict=self.model.module.prediction_layer, source_key="pancreas", target_key="main")

        """
        prepare optimizers
        """
        main_params, aux_params, pancreas_param = [], [], []
        for name, param in self.model.named_parameters():
            # print(name)
            if "aux_" in name:
                
                aux_params.append(param)
            elif "pancreas" in name:
                
                pancreas_param.append(param)
            else:
                
                main_params.append(param)

        self.optimizer = torch.optim.Adam(main_params, self.learning_rate)
        self.optimizer_aux = torch.optim.Adam(aux_params, self.learning_rate)
        self.optimizer_pancreas = torch.optim.Adam(pancreas_param, self.learning_rate)
        self.optimizers = [self.optimizer_pancreas, self.optimizer, self.optimizer_aux]

        return self.model

    def prepare_losses(self):
        loss = monai.losses.DiceLoss(sigmoid=True).to(self.device)

        return loss
    
    @torch.no_grad()
    def inference_for_validation(self):
        self.model.eval()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        val_outputs, _ = self.model(inputs) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
        val_outputs_main = self.post_trans(val_outputs["main"])
        val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")

        ## filter out zero masks (use 2d metric)
        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        labels_metric = labels_main[indices_main]
        val_outputs_metric = val_outputs_main[indices_main]
        labels_metric_pancreas = labels_pancreas[indices_pancreas]
        val_outputs_metric_pancreas = val_outputs_pancreas[indices_pancreas]
        
        # import pdb;pdb.set_trace()
        # compute metric for current iteration
        if labels_metric.sum()>0:
            self.dice_metric['main'](y_pred=val_outputs_metric[:], y=labels_metric)
        if labels_metric_pancreas.sum()>0:
            self.dice_metric['pancreas'](y_pred=val_outputs_metric_pancreas[:], y=labels_metric_pancreas)

        
        self.batch_data.outputs.main = val_outputs_main
        self.batch_data.outputs.pancreas = val_outputs_pancreas

    @torch.no_grad()
    def inferer(self, data: MetaTensor=None):
        # return SlidingWindowInferer(
        #     roi_size=[160, 160, 160],
        #     sw_batch_size=1,
        #     overlap=0.25,
        # )
        b, c, orih, oriw, s = data.shape
        # h, w = self.roi_size[0], self.roi_size[1]
        self.network.eval()

        print(f"[inferer debug before inference] {data.max()} {data.min()} {data.shape}")

        # (data,) = self.window_adjust(inputs=[data])
        """
        since UNET downsampled five times with stride 2, 2-D shape should be divisable by 32
        """
        newh = (orih//32+1)*32
        neww = (oriw//32+1)*32
        h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        h, w = newh, neww

        data = F.pad(data, (0,0,w_left,w_right,h_left,h_right,0,0,0,0))
        # data = F.interpolate(data, size=(h, w, s), mode="trilinear", align_corners=False)

        print(f"{data.min()} {data.max()}")
        pred_main: MetaTensor = data.clone().zero_()
        pred_pancreas: MetaTensor = data.clone().zero_()
        slices_main_posneg = torch.zeros((s,1),device=data.device)
        slices_pancreas_posneg = torch.zeros((s,1),device=data.device)

        slices_per_inference = 32
        while slices_per_inference>=8:
            try:
                for i in tqdm(range(0, s, slices_per_inference-2-2)):
                    start = min(i, s-slices_per_inference) #max(0, i - 2)
                    end = start+slices_per_inference #min(i+slices_per_inference, s)
                    
                    
                    input_slice = data[:, :, :, :, start:end]
                    
                    input_slice = input_slice.permute(0,4,1,2,3).reshape(b * input_slice.shape[-1], c, h, w)
                    
                    # Forward pass
                    val_outputs, aux_outputs = self.network(input_slice, test=True) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
                    val_outputs_main = val_outputs["main"]
                    val_outputs_pancreas = val_outputs["pancreas"]
                    outputs_classification = aux_outputs["pos_neg"][0]
                    outputs_bin_pancreas = aux_outputs["pos_neg"][1]
                    outputs_slice_idx = aux_outputs["pos_neg"][2]
                    lowres_predictions = aux_outputs["lowres_predictions"]

                    # val_outputs_main = self.post_trans(val_outputs_main)
                    # print(f"Number of pred_main: {(val_outputs_main>0).sum()}")
                    # val_outputs_pancreas = self.post_trans(val_outputs_pancreas)
                    # print(f"Number of pred_pancreas: {(val_outputs_pancreas>0).sum()}")
                    
                    val_outputs_main = val_outputs_main.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
                    val_outputs_pancreas = val_outputs_pancreas.reshape(b, -1, 1, h, w).permute(0, 2, 3, 4, 1)
                    
                    # Update prediction
                    if start==0:
                        pred_main.data[..., start:start+slices_per_inference-2] = val_outputs_main[..., :slices_per_inference-2]  ## discard the end 2 slices
                        pred_pancreas.data[..., start:start+slices_per_inference-2] = val_outputs_pancreas[..., :slices_per_inference-2]
                        slices_main_posneg[start:start+slices_per_inference-2, :] = outputs_classification[:slices_per_inference-2, :]
                        slices_pancreas_posneg[start:start+slices_per_inference-2, :] = outputs_bin_pancreas[:slices_per_inference-2, :]
                    elif end==s:
                        pred_main.data[..., start+2:start+slices_per_inference] = val_outputs_main[..., 2:]  ## discard the leading 2 slices
                        pred_pancreas.data[..., start+2:start+slices_per_inference] = val_outputs_pancreas[..., 2:]
                        slices_main_posneg[start+2:start+slices_per_inference, :] = outputs_classification[2:, :]
                        slices_pancreas_posneg[start+2:start+slices_per_inference, :] = outputs_bin_pancreas[2:, :]
                    else:
                        pred_main.data[..., start+2:start+slices_per_inference-2] = val_outputs_main[..., 2: slices_per_inference-2]     ## discard both leading and end 2 slices
                        pred_pancreas.data[..., start+2:start+slices_per_inference-2] = val_outputs_pancreas[..., 2: slices_per_inference-2]
                        slices_main_posneg[start+2:start+slices_per_inference-2, :] = outputs_classification[2: slices_per_inference-2, :]
                        slices_pancreas_posneg[start+2:start+slices_per_inference-2, :] = outputs_bin_pancreas[2: slices_per_inference-2, :]
                break
            except torch.cuda.OutOfMemoryError as e:
                print(f"[SegmentationPNET inferer OOM] reduce from {slices_per_inference} to {slices_per_inference//2}")
                slices_per_inference = slices_per_inference//2

        ## rescale, post_trans and merge mask
        # pred_main = F.interpolate(pred_main, size=(orih, oriw, s), mode="trilinear", align_corners=False)
        # pred_pancreas = F.interpolate(pred_pancreas, size=(orih, oriw, s), mode="trilinear", align_corners=False)
        # print("----------------------------------------------------")
        # ## 1 is pNET, 2 is pancreas
        # pred = torch.where((pred_main==0)&(pred_pancreas>0), 2., pred_main)
        
        # # pred = pred[0, 0]

        # # ## reshape from [b*d, c, 512, 512] to [c, 512, 512, d]
        # # image_np =  (pred.detach().cpu()) #.numpy()).astype(np.int32)

        
        # # import itk
        # # image_np = itk.Image[itk.RGBPixel[itk.UC], int].New(image_np)

        """
        redo the interpolation
        """
        pred_main = pred_main[..., h_left:-h_right, w_left:-w_right, :]
        pred_pancreas = pred_pancreas[..., h_left:-h_right, w_left:-w_right, :]
        data = data[..., h_left:-h_right, w_left:-w_right, :]

        """
        for debugging
        """
        self.slices_main_posneg = slices_main_posneg.squeeze()
        self.slices_pancreas_posneg = slices_pancreas_posneg.squeeze()
        score_list = [f"{item:3f}" for item in self.slices_main_posneg.cpu().tolist()]
        score_list_pancreas = [f"{item:3f}" for item in self.slices_pancreas_posneg.cpu().tolist()]
        print(f"------------------------------------------------------")
        print(f"[inferer debug pos_neg score] {score_list}")
        print(f"------------------------------------------------------")
        print(f"[inferer debug pos_neg score pancreas] {score_list_pancreas}")
        print(f"------------------------------------------------------")
        self.batch_data = Batch_data()
        print(f"[inferer debug after inference data] {data.max()} {data.min()} {data.shape}")
        print(f"[inferer debug after inference pred_main] {pred_main.max()} {pred_main.min()} {pred_main.shape}")
        print(f"[inferer debug after inference pred_pancreas] {pred_pancreas.max()} {pred_pancreas.min()} {pred_pancreas.shape}")
        # print(f"shape: {(b, c, orih, oriw, s )}")
        self.batch_data.inputs.main = data.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw)
        self.batch_data.outputs.main = self.post_trans(pred_main.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        self.batch_data.outputs.pancreas = self.post_trans(pred_pancreas.permute(0,4,1,2,3).reshape(b * s, c, orih, oriw))
        log_image_dir = os.path.join(os.getcwd(), "apps", "radiology", "logs")
        print(f"[CWD LOG] {log_image_dir}")
        self.plot_results(0, 0, interval=100, rank="", batch_slicing=slice(None, None, 8), 
                          log_image_dir=log_image_dir, name="debug.png", batch_data=self.batch_data)

        pred_main.data = torch.cat([pred_main, pred_pancreas], dim=1)
        return pred_main[0]

    @torch.no_grad()
    def inference_for_testing(self):
        self.model.eval()
        inputs = self.batch_data.inputs.main
        val_outputs, _ = self.model(inputs, test=True) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
        # import pdb;pdb.set_trace()
        val_outputs_main = self.post_trans(val_outputs["main"])
        val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")
        # import pdb;pdb.set_trace()

        self.batch_data.outputs.main = val_outputs_main
        self.batch_data.outputs.pancreas = val_outputs_pancreas
    

    @torch.enable_grad()
    def index_l1_prediction(self, loss, info, outputs_idx, labels_idx):

        l1_loss = self.l1_loss(outputs_idx, labels_idx)
        loss += l1_loss
        info += f",    idx: {l1_loss.item():.4f}"
        return loss, info


    @torch.enable_grad()
    def inference_for_training(self, epoch):
        self.model.train()
        ## training speed debug
        start_time = time.time()

        self.optimizer.zero_grad()
        self.optimizer_aux.zero_grad()
        self.optimizer_pancreas.zero_grad()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        labels_idx = self.batch_data.labels.main_idx
        b, c, h, w = labels_main.shape

        outputs, aux_outputs = self.model(inputs)
        outputs_main = outputs["main"]
        outputs_pancreas = outputs["pancreas"]
        outputs_bin_main = aux_outputs["pos_neg"][0]
        outputs_bin_pancreas = aux_outputs["pos_neg"][1]
        outputs_slice_idx = aux_outputs["pos_neg"][2]
        lowres_predictions = aux_outputs["lowres_predictions"]
        ## investigate diff between predictions
        output_diff = (self.post_trans(outputs_main)-self.post_trans(outputs_pancreas)).abs().sum()/(b*c*h*w)

        end_time1 = time.time()
        self.time_dict['infer'] = end_time1-start_time

        loss, info = 0, f"diff: {output_diff.item():.5f}"

        enable_main_losses = (self.args.pretrain is not None or epoch>=self.tumor_wait_epochs)
        ## filter out zero masks (use 2d metric)
        """
        segmenting tumor loss (containing classify pos and neg)
        """
        if enable_main_losses:
            loss, info = self.slicewise_tumor_segment(loss, info, outputs_main)
            loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_main, labels_main)
            loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_pancreas, labels_pancreas)

            loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx[:1], labels_idx)

            if lowres_predictions is not None:
                for idx in range(len(lowres_predictions)):
                    _, _, htmp, wtmp = lowres_predictions[idx]["main"].shape
                    labels_down = F.interpolate(labels_main, size=(htmp, wtmp), mode="bilinear", align_corners=False)
                    loss, info = self.slicewise_tumor_segment(loss, info, lowres_predictions[idx]["main"], 
                                                signature=f"main_{idx}", labels=labels_down, hyperparam=0.5)
        """
        segmenting pancreas loss (train all the time)
        """
        if self.args.pancreas:
            loss, info = self.slicewise_pancreas_segment(loss, info, outputs_pancreas, hyperparam=1)
            if lowres_predictions is not None:
                for idx in range(len(lowres_predictions)):
                    _, _, htmp, wtmp = lowres_predictions[idx]["pancreas"].shape
                    labels_down = F.interpolate(labels_pancreas, size=(htmp, wtmp), mode="bilinear", align_corners=False)
                    loss, info = self.slicewise_pancreas_segment(loss, info, lowres_predictions[idx]["pancreas"],
                                                signature=f"pan_{idx}", labels=labels_down, hyperparam=0.5)

            # ## positive in pancreas but negative in tumor, add this loss as supervision
            # loss, info = self.slicewise_pancreas_not_tumor_supervision(loss, info, outputs_pancreas)
        
        """
        metadata classification
        """
        if self.args.metadata and enable_main_losses:
            loss, info = self.predict_metadata(loss, info, inputs, aux_outputs)


        # self.scaler.scale(loss).backward()
        # self.scaler.step(self.optimizer)  
        loss.backward()#retain_graph=True)
        
        
        end_time2 = time.time()
        self.time_dict['getloss'] = end_time2-end_time1

        self.batch_data.outputs.main = outputs_main
        self.batch_data.outputs.pancreas = outputs_pancreas

        return loss, info


    @torch.enable_grad()
    def inference_for_training_negative(self, epoch, hyperparam=0.5):
        """
        training negative. 
        skip optimizer zero_grad
        """
        self.model.train()
        # import pdb;pdb.set_trace()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.negative, torch.zeros_like(self.batch_data.labels.main), torch.zeros_like(self.batch_data.labels.pancreas)
        labels_idx = self.batch_data.labels.negative_idx
        b, c, h, w = labels_main.shape

        outputs, aux_outputs = self.model(inputs)
        outputs_main = outputs["main"]
        outputs_pancreas = outputs["pancreas"]
        outputs_bin_main = aux_outputs["pos_neg"][0]
        outputs_bin_pancreas = aux_outputs["pos_neg"][1]
        outputs_slice_idx = aux_outputs["pos_neg"][2]
        lowres_predictions = aux_outputs["lowres_predictions"]

        loss, info = 0, "-- [log for negative] -- "

        enable_main_losses = (self.args.pretrain is not None or epoch>=self.tumor_wait_epochs)
        ## filter out zero masks (use 2d metric)
        """
        segmenting tumor loss (containing classify pos and neg)
        """
        if enable_main_losses:
            loss, info = self.slicewise_tumor_segment(loss, info, outputs_main,
                                                      loss_fn=self.bce_with_logit_loss)
            loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_main, labels_main)
            loss, info = self.classificate_positive_negative_slices(loss, info, outputs_bin_pancreas, labels_pancreas)

            loss, info = self.index_l1_prediction(loss, info, outputs_slice_idx[:1], labels_idx)

            if lowres_predictions is not None:
                for idx in range(len(lowres_predictions)):
                    _, _, htmp, wtmp = lowres_predictions[idx]["main"].shape
                    labels_down = F.interpolate(labels_main, size=(htmp, wtmp), mode="bilinear", align_corners=False)
                    loss, info = self.slicewise_tumor_segment(loss, info, lowres_predictions[idx]["main"], 
                                                signature=f"main_{idx}", labels=labels_down, hyperparam=0.5,
                                                loss_fn=self.bce_with_logit_loss)
        """
        segmenting pancreas loss (train all the time)
        """
        if self.args.pancreas:
            loss, info = self.slicewise_pancreas_segment(loss, info, outputs_pancreas, hyperparam=1,
                                                         loss_fn=self.bce_with_logit_loss)
            if lowres_predictions is not None:
                for idx in range(len(lowres_predictions)):
                    _, _, htmp, wtmp = lowres_predictions[idx]["pancreas"].shape
                    labels_down = F.interpolate(labels_pancreas, size=(htmp, wtmp), mode="bilinear", align_corners=False)
                    loss, info = self.slicewise_pancreas_segment(loss, info, lowres_predictions[idx]["pancreas"],
                                                signature=f"pan_{idx}", labels=labels_down, hyperparam=0.5,
                                                loss_fn=self.bce_with_logit_loss)

            # ## positive in pancreas but negative in tumor, add this loss as supervision
            # loss, info = self.slicewise_pancreas_not_tumor_supervision(loss, info, outputs_pancreas)
        
        """
        metadata classification (commented out for negative training)
        """
        # if self.args.metadata and enable_main_losses:
        #     loss, info = self.predict_metadata(loss, info, inputs, aux_outputs)


        # self.scaler.scale(loss).backward()
        # self.scaler.step(self.optimizer) 
        loss *= hyperparam
        loss.backward()#retain_graph=True)

        return loss, info

    def preprocessing(self, batch_data: list):
        self.batch_data.reset()
        inputs = batch_data[0]
        (inputs,) = self.window_adjust(inputs=[inputs])
        b1, c1, h1, w1, d1  = inputs.shape
        self.batch_data.inputs.main = inputs.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)


    def preprocessing_with_labels(self, batch_data: list):
        start_time = time.time()

        self.batch_data.reset()
        if len(batch_data)==6:
            self.batch_data.inputs.main, self.batch_data.labels.main_idx, self.batch_data.inputs.negative, self.batch_data.labels.negative_idx, self.batch_data.labels.main, self.batch_data.labels.pancreas = batch_data
        else:
            self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas = batch_data
        self.pancreas_label_adjustment()

        (self.batch_data.inputs.main,) = self.window_adjust(inputs=[self.batch_data.inputs.main])
        b1, c1, h1, w1, d1  = self.batch_data.inputs.main.shape
        self.batch_data.inputs.main = self.batch_data.inputs.main.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        self.batch_data.labels.main = self.batch_data.labels.main.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        self.batch_data.labels.pancreas = self.batch_data.labels.pancreas.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)

        if len(batch_data)==6:
            (self.batch_data.inputs.negative,) = self.window_adjust(inputs=[self.batch_data.inputs.negative])
            self.batch_data.inputs.negative = self.batch_data.inputs.negative.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)

        end_time1 = time.time()
        self.time_dict['preprocess'] = end_time1-start_time

    
    def plot_results(self, idx, epoch, suffix="", interval=10, rank="", batch_slicing=slice(None, None, 8), 
                     log_image_dir=None, name=None, batch_data=None):
        # import pdb;pdb.set_trace()
        # if kwargs is not None and len(kwargs)>0:
        #     kwargs = {k:v[::4] for k,v in kwargs.items()}
        self.plot_results_2d(idx=idx, epoch=epoch, suffix=suffix, interval=interval, 
                             batch_slicing=batch_slicing, rank=rank, log_image_dir=log_image_dir, name=name, batch_data=batch_data)

