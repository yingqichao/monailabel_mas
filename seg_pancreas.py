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
# import torch.distributed as dist
import ignite.distributed as idist
import ignite.distributed.utils as idistuils
from ignite.metrics import Accuracy
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from modified_monai.utils.utils import (
    stitch_images, postprocess, copy_layer_params, compute_gaussian, compute_steps_for_sliding_window, postprocess_overlay
)
from sample_factory.sample import (
    Batch_data
)
import pandas as pd

from modified_monai.dataset.image_dataset import (
    ImageDataset
)
import argparse
from torch.amp import autocast, GradScaler
from modified_monai.nets.Unet import UNet
from metric_factory.dce_factory import MetricFactory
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
from model_preparation.model_factory import ModelFactory
from data_factory.three_d_slices_factory import DataFactory
from loss_factory.slicewise_loss_factory import LossFactory
import seg_pancreas_argparse
from options.base_args import Args
from argparse import Namespace
from typing import Dict, List, Set

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args
"""
exampled cmd for torchrun:
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port 10055 ./seg_pancreas.py --mode 3d --disable_tb --signature meta+norm+panc --normalized --metadata --pancreas
"""


import logging

class seg_pancreas_base():

    # def init(
    #     self #, base_dir=None, mask_pancreas_dir=None,
    # ) -> None:
        
    #     print(f"[seg_pancreas_base Pseudo INIT] did nothing.")

    def __init__(
        self
    ) -> None:
        """
        now the init function only create model_factory, batch_data and post_trans.
        Training stuffs are handled in prepare_training stuff, called by method class
        """
        self.time_dict = {'rank': get_local_rank()}
        if not args.disable_tb:
            self.writer = SummaryWriter()
        # self.bce_loss = nn.BCELoss().to(device)
        self.is_master_process = get_local_rank() == 0
        
        self.global_training_step = 0
        self.epoch = "NOTSET"
        self.best_metric = 0.4
        self.best_metric_epoch = -1


        self.float_type = torch.bfloat16 if args.enable_bf16 else torch.float16
        self.batch_data = Batch_data()
        self.model_factory = ModelFactory()
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
        self.post_trans_soft = Compose([Activations(sigmoid=True)])

        if args.metadata:
            from metadata_factory.diagnosis_factory import DiagnosisFactory
            self.metadata_factory = DiagnosisFactory()

        ### deepspeed related variables
        self.client_sd = {}
    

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
        self.data_factory = DataFactory()
        self.data_factory.prepare_data_typical_3d()

        self.metric_factory = MetricFactory()
        ## model 
        best_metric = self.model_factory.prepare_model(model_torch=self.get_pytorch_model())
        if best_metric is not None:
            self.best_metric = best_metric
        self.loss_factory = LossFactory()   
    

    def preprocessing(self, batch_data: list):
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=args.TEST)


    def preprocessing_with_labels(self, batch_data: list, mode: str):
        # start_time = time.time()
        self.batch_data = Batch_data()
        self.batch_data.consume(batch_data=batch_data, with_gt=mode)
        # end_time1 = time.time()
        # self.time_dict['preprocess'] = end_time1-start_time
    

    def get_pytorch_model(self):
        raise NotImplementedError("please implement get_pytorch_model")

    def inference_for_training(self):
        raise NotImplementedError("please implement inference_for_training")
    
    def inference_for_visualization(self):
        raise NotImplementedError("please implement inference_for_training")
    
    def inference_for_training_negative(self):
        raise NotImplementedError("please implement inference_for_training_negative")
    
    """
        Output: val_outputs (dice_metric automatically consumes metric)
    """
    def inference_for_validation(self):
        raise NotImplementedError("please implement inference_for_validation")
    
    def inference_for_testing(self):
        raise NotImplementedError("please implement inference_for_testing")
    

    def plot_results(self, idx, suffix="", interval=10, rank="", batch_slicing=slice(None, None, 4), 
                     log_image_dir=None, name=None, batch_data=None):
        # import pdb;pdb.set_trace()
        # if kwargs is not None and len(kwargs)>0:
        #     kwargs = {k:v[::4] for k,v in kwargs.items()}
        self.plot_results_2d(idx=idx, suffix=suffix, interval=interval, 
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

    def debug_func(self):
        raise NotImplementedError("this func is reserved for debugging issue. please implement debug_func.")

    def on_test_epoch_start(self):
        pass

    
    def test_loop(self, epoch="infer"):
        logger.info(f"start testing for epoch {self.epoch}")
        self.on_test_epoch_start()
        self.model_factory.model.eval()
        # try:
        for idx_test, batch_data in enumerate(tqdm(self.data_factory.test_loader, disable=not self.is_master_process)):

            batch_data: list = [item.to(device) for item in batch_data]

            self.preprocessing(batch_data)

            self.inference_for_testing()


            self.plot_results(idx_test, interval=1, suffix=f"_{args.signature}_test", rank=str(get_local_rank()))
         

        logger.info(f"Testing for epoch {self.epoch} Completed!")
        self.on_test_epoch_end()

    
    def on_test_epoch_end(self):
        pass

    
    def on_val_epoch_start(self):
        """
        change model engine to inference engine
        """
        if args.enable_deepspeed:
            self.model_factory.switch_to_inference_model()                        ### Inference.pth is stored during on_train_epoch_end, intentially for model validation.


    def eval_loop(self):
        

        logger.info(f"start evaluating for epoch {self.epoch}")
        self.on_val_epoch_start()
        self.model_factory.model.eval()
        self.kpi_evalset: dict = {}

        ###### validation
        val_images = None
        val_labels = None
        val_outputs = None
        # try:
        for idx_val, batch_data in enumerate(tqdm(self.data_factory.val_loader, disable=not self.is_master_process)):
            batch_data: list = [item.to(device) for item in batch_data]

            self.preprocessing_with_labels(batch_data, mode=args.EVAL)

            self.inference_for_validation()
            self.plot_results(idx_val, interval=5, suffix=f"_{args.signature}_eval", rank=str(get_local_rank()))
                
            
        result_metrices: Dict[str, Dict[str, float]] = self.metric_factory.get_epoch_metrics(period=args.EVAL)
        metric: float = result_metrices["main"]["average"]
        logger_debug.info(f"[Validation Epoch Kpi] Epoch {self.epoch} validation kpi: {metric}")
        self.metric_factory.print_sample_kpis(period=args.EVAL, epoch=self.epoch)

        # if get_local_rank()==0:
        if metric > self.best_metric:
            self.best_metric = metric
            self.best_metric_epoch = self.epoch
            if get_local_rank()==0:
                model_name = f"best_{args.mode}_{args.model}_{args.signature}_{self.best_metric:.5f}_{self.best_metric_epoch}.pth"
                log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt", args.mode, args.signature)
                os.makedirs(log_ckpt_dir, exist_ok=True)
                self.model_factory.save_model(log_ckpt_dir, model_name, epoch=self.epoch, torch_save=True)

                logger.info("saved new best metric model")
        
        logger.info(
            "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                self.epoch, metric, self.best_metric, self.best_metric_epoch
            )
        )
        if not args.disable_tb:
            self.writer.add_scalar("val_mean_dice", metric, self.epoch)

            # reset the status for next validation round
            # self.metric_factory.reset()

        # except Exception as e:
        #     logger.warn(e)
        #     logger.warn(f"EVAL FAILED!! Epoch: {self.epoch}. Skip and continue..")

        logger.info(f"Evaluating for epoch {self.epoch} Completed!")
        self.on_val_epoch_end()
    

    def on_val_epoch_end(self):
        pass
    

    def on_train_epoch_start(self):
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        ### NO LONGER RESET the metrics to maintain results for all epochs (both training and eval)
        # self.metric_factory.reset(period)

        """ 
        reset status dict of data loader
        """
        # Z_location, remove_set = get_Z_location(self.image_dir, 
        #                                         base_dir=args.dataset_basedir,
        #                                         csv_path=os.path.join(self.base_dir, "Z_location.csv"))
        for loader in [self.data_factory.train_loader, self.data_factory.val_loader]:
            loader: DataLoader
            dataset: ImageDataset = loader.dataset
            compose: Compose = dataset.transform
            transforms = compose.transforms
            for transform in transforms:
                if isinstance(transform, RandSpatialCrop):
                    transform: RandSpatialCrop
                    transform.state_dict = {}
                    break

        self.data_factory.train_sampler.set_epoch(self.epoch)
        logger.info("-" * 10)

        if args.enable_deepspeed:
            self.model_factory.switch_to_training_model()


    @torch.enable_grad()
    def train_loop(self):

        start_time = time.time()
        ## for debug to ensure eval and test have no bug
        # if args.pretrain is not None:
        # self.epoch = "EVAL" #args.val_interval-1
        # self.on_train_epoch_end()
        # logger.info("PRE-TESTING...")
        # self.test_loop()
    

        for epoch in range(args.num_epoch):
            self.epoch = epoch
            logger.info(f"start training for epoch {self.epoch}")
            self.on_train_epoch_start()

        
            ###### training code
            logger.info(f"start training of epoch {self.epoch}/{args.num_epoch}")
            self.model_factory.model.train()
            
            
            for idx_train, batch_data in enumerate(tqdm(self.data_factory.train_loader, disable=not self.is_master_process)):
                ## get data loading time
                end_time1 = time.time()
                self.time_dict['load'] = end_time1-start_time

                self.global_training_step += 1
                batch_data: list = [item.to(device) for item in batch_data]

                self.preprocessing_with_labels(batch_data=batch_data, mode=args.TRAIN)

                loss, info = self.inference_for_training()


                end_time2 = time.time()

                end_time3 = time.time()
                self.time_dict['back'] = end_time3-end_time2
                

                # if not args.disable_tb:
                #     self.writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)

                start_time=time.time()

                self.plot_results(idx_train, interval=20, suffix=f"_{args.signature}_train", rank=str(get_local_rank()))
                
            

            self.on_train_epoch_end()

                
        logger.info(f"train completed, best_metric: {self.best_metric:.4f} at epoch: {self.best_metric_epoch}")
        if not args.disable_tb:
            self.writer.close()
            
    
    def on_train_epoch_end(self):

        log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt", args.mode, args.signature)                   ### force save training model
        os.makedirs(log_ckpt_dir, exist_ok=True)
        model_name = f"best_{args.mode}_{args.model}_{args.signature}_forcesave_{self.epoch}.pth"   
        if self.epoch=="EVAL" or self.epoch=="TEST" or self.epoch % args.val_interval == (args.val_interval-1):
            self.model_factory.save_model(log_ckpt_dir, model_name, epoch=self.epoch)


        result_metrices: Dict[str, Dict[str, float]] = self.metric_factory.get_epoch_metrics(period=args.TRAIN)  ### get training kpis and store in file logger
        metric: float = result_metrices["main"]["average"]
        logger_debug.info(f"[Training Epoch Kpi] Epoch {self.epoch} training kpi: {metric}")
        self.metric_factory.print_sample_kpis(period=args.TRAIN, epoch=self.epoch)
        
        if args.val_interval>0 and (self.epoch=="EVAL" or self.epoch=="TEST" or (self.epoch % args.val_interval == (args.val_interval-1))):                                       

            if args.enable_deepspeed:
                self.model_factory.save_model(log_ckpt_dir, "Inference.pth", epoch=self.epoch)       ### STORE A TEMP MODEL FOR INFERENCE

            if (not args.no_eval) and (self.epoch=="EVAL" or self.epoch>args.val_epoch_thresh):

                self.eval_loop()                                                                     ### trigger validation loop
        

        if args.test_interval>0 and self.epoch % args.test_interval == (args.test_interval-1):                                ### trigger testing loop
            
            if (not args.no_eval) and (self.epoch=="TEST" or self.epoch>args.test_epoch_thresh):
                self.test_loop()
    


    @torch.no_grad()
    def visualize_all_predictions(self):
            # log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt", args.mode)
            ckpts_list = [args.pretrain]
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
                # load_path = os.path.join(args.model_basedir, "monai_ckpt", args.mode, ckpt)
                # logger.info(f"loading pretrain from: {load_path}")
                # data = torch.load(load_path, map_location=f'{device}')
                # self.model.load_state_dict(data, strict=False)
                self.model_factory.switch_to_inference_model(tag=ckpt_path)
                ckpt_base = ckpt_path.split(".")[0]


                # logger.info(f"start visualizing training set")

                # for idx_train, batch_data in enumerate(tqdm(self.data_factory.train_loader, disable=not self.is_master_process)):
                #     # try:
                #         batch_data: list = [item.to(device) for item in batch_data]
                #         self.preprocessing_with_labels(batch_data, mode=args.EVAL)
                #         self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_train)
                #         self.plot_results_2d(idx_train, interval=1, suffix=f"_{args.signature}_train_all_{ckpt_base}", rank=str(get_local_rank()),
                #                              save_niftii=True)
                    # except Exception as e:
                    #     logger.info(f"An error occurred: {e}")


                logger.info(f"start visualizing validation set")
                for idx_val, batch_data in enumerate(tqdm(self.data_factory.val_loader, disable=not self.is_master_process)):
                    # try:
                        batch_data: list = [item.to(device) for item in batch_data]
                        self.preprocessing_with_labels(batch_data, mode=args.EVAL)
                        # logger.info("start inference")
                        self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_val)
                        self.plot_results_2d(idx_val, interval=1, suffix=f"_{args.signature}_val_all_{ckpt_base}" , rank=str(get_local_rank()),
                                             save_niftii=True)
                    # except Exception as e:
                        # logger.info(f"An error occurred: {e}")


                # logger.info(f"start visualizing test set")
                # for idx_test, batch_data in enumerate(tqdm(self.data_factory.test_loader, disable=not self.is_master_process)):
                #     # try:
                #         batch_data: list = [item.to(device) for item in batch_data]
                #         self.preprocessing(batch_data)
                #         self.inference_for_visualization(data=self.batch_data.inputs.main, input_aux=self.batch_data.labels.pancreas, idx=idx_test)
                #         self.plot_results_2d(idx_test, interval=1, suffix=f"_{args.signature}_test_all_{ckpt_base}", rank=str(get_local_rank()),
                #                              save_niftii=True)
                    # except Exception as e:
                        # logger.info(f"An error occurred: {e}")
                

    def save_result_niftii(self, metatensor: MetaTensor, log_image_dir:str = None):
        if metatensor.dim()==5:
            ## remove the batch dimension
            metatensor = metatensor[0]

        if log_image_dir is None:
            log_image_dir_default = os.path.join(args.model_basedir, "monai_outputs/runs", f"{args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default
        os.makedirs(log_image_dir, exist_ok=True)
        ### get file name 
        full_filepath = metatensor.meta.get('filename_or_obj')
        if type(full_filepath)==list:
            full_filepath = full_filepath[0]
        filename = os.path.basename(full_filepath)
        ### get metadata and parse
        affine: np.ndarray = metatensor.meta.get('affine', None)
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


    def plot_results_2d(self, idx, suffix="", interval=1, batch_slicing=slice(None, None, 1), rank="", 
                        log_image_dir=None, name=None, batch_data=None, save_niftii: bool = False):
        
        if args.enable_sdf and self.batch_data.labels.main is not None:
            self.batch_data.labels.main = self.post_trans(self.batch_data.labels.main)
        ### create dir if non-exist
        if log_image_dir is None:
            log_image_dir_default = os.path.join(args.model_basedir, "monai_outputs/runs", f"{args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default

        ## add folder name
        log_image_dir = os.path.join(log_image_dir, self.batch_data.folder_name)
        
        os.makedirs(log_image_dir, exist_ok=True)

        if name is None:
            # name_default = f"{self.epoch}_{idx}_{args.mode}_{args.model}_{args.signature}_{rank}.{args.img_ext}"
            name_default = f"{self.batch_data.image_name}_{self.epoch}_{args.mode}_{args.model}_{args.signature}_{rank}.{args.img_ext}"
            name = os.path.join(log_image_dir, name_default)
        else:
            name = os.path.join(log_image_dir, name)

        if batch_data is None:
            batch_data = self.batch_data

        if save_niftii:
            assert isinstance(self.batch_data.outputs.main, MetaTensor), "in order to save nifti, self.batch_data.outputs.main must be MetaTensor!"
            ## save niftii for pred
            self.save_result_niftii(metatensor=self.batch_data.outputs.main, log_image_dir=os.path.join(log_image_dir, "pred"))
            ## save nitfii for pred_soft
            if self.batch_data.outputs.main_soft is not None:
                self.save_result_niftii(metatensor=self.batch_data.outputs.main_soft, log_image_dir=os.path.join(log_image_dir, "pred_soft"))
            ## save niftii for gt
            self.save_result_niftii(metatensor=self.batch_data.labels.main, log_image_dir=os.path.join(log_image_dir, "gt"))

        
        batch_data.permute_2d(slice_limit=None)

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
