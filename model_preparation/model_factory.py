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
import logging
import seg_pancreas_argparse
import deepspeed
from deepspeed import DeepSpeedEngine
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler
from options.base_args import Args
from argparse import Namespace
import shutil
from utils.util import OrderedYaml, get_local_rank
from torch.amp import autocast, GradScaler

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args

class ModelFactory():

    def __init__(
        self
    ) -> None:
        
        self.model_torch: torch.nn.Module = None                                                     ## this only reserve a copy of model architecture
        self.training_model_engine: DeepSpeedEngine = None                                           ## reserve the model training engine to continue after inference

        self.model = None    
        self.trainable_params = None                                                                        ## use for model calling
        ## not used 
        # self.inference_model_engine: DeepSpeedEngine = None
        
        ## only if we train without deepspeed
        self.optimizers = []
        self.model_params = []
        self.scaler = GradScaler()
        self.learning_rate = 1e-3
        self.fixed_params = None


    def prepare_model(self, model_torch: torch.nn.Module = None, fixed_params: list = []):
        #### we need to in most times retain the shape of b*d, c, h, w to save casting
        """
        define normal model without any wrapper (e.g., deepspeed)
        """
        self.model_torch = model_torch ## store a version or raw torch model
        self.fixed_params = set(fixed_params)
        self.model = model_torch
        
        # 只在训练时使用DDP，导出ONNX时不需要
        if not args.skip_data_prep and not args.enable_deepspeed:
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
            self.init_deepspeed_engine(mode="train" if (args.task==args.TRAIN) else "eval",
                                                    tag=args.pretrain)

        """
        init kpi (not loading model)
        """
        best_metric = None
        if args.pretrain is not None:
            try:
                if "forcesave" not in args.pretrain:
                    pretrain_metric = args.pretrain.split("_")[4]
                    best_metric = float(pretrain_metric)
                    logger.info(f"best metric set as {best_metric}")
            except Exception as e:
                logger.info(f"best metric set error: {args.pretrain}. Forced save?")

        return best_metric

    
    def switch_to_training_model(self):
        self.model = self.training_model_engine
        self.model.train()

    
    def switch_to_inference_model(self, tag=None):
        self.init_deepspeed_engine(mode="eval", tag=tag)
        self.model.eval()


    def init_deepspeed_engine(self, mode, tag: str=None):
        torch_load = False
        ## preprocess tag
        # if "#" in tag:
        #     tag = tag.split("#")[0]
        #     cmd = tag.split("#")[1]
        #     if cmd=="torch":
        #         torch_load = True
        
        if mode=="train":
            if torch_load:
                self.load_model(torch_load=True)

            self.training_model_engine, self.optimizer, _, _ = deepspeed.initialize(args=initial_args,
                                                            model=self.model,
                                                            model_parameters=self.model.parameters())
            logger.info("deepspeed TRAINING engine created.")

            self.model = self.training_model_engine                                     

            if not torch_load and (args.pretrain is not None and isinstance(tag, str)):  # 确保pretrain是字符串
                self.load_model(torch_load=False)

            if self.fixed_params is not None:
                for name, param in self.model.named_parameters():
                    if name in self.fixed_params:  # Define parameters_to_update
                        # logger[].info(f"param {name} is fixed.")
                        param.requires_grad = False

        else:   
            #### inference engine. reload model and load ckpt from saved Inference.pth
            #### NOTE for loading ckpt and loading from training engine the logic is the same: 
            ####      parsing a training model engine's ckpt to normal one using model_engine_to_module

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
            log_ckpt_dir = os.path.join(args.model_basedir, "monai_ckpt")
            self.model = self.model_engine_to_module(log_ckpt_dir=log_ckpt_dir, tag=tag)


    def model_engine_to_module(self, log_ckpt_dir, tag=None):
        if tag is None:
            tag = f"{args.mode}/{args.signature}/Inference.pth"
        logger.info(f"model_engine_to_module: {log_ckpt_dir} {tag}")

        from deepspeed.utils.zero_to_fp32 import convert_zero_checkpoint_to_fp32_state_dict

        model: torch.nn.Module = self.model_torch.to(device)

        # Convert the DeepSpeed checkpoint to a single fp32 state dict
        consolidate_dir = os.path.join(log_ckpt_dir, f"consolidated_checkpoint_{get_local_rank()}")
        convert_zero_checkpoint_to_fp32_state_dict(
            checkpoint_dir=log_ckpt_dir,
            tag=tag,
            output_dir=consolidate_dir,
        )
        logger.info(f"convert_zero_checkpoint_to_fp32_state_dict SUCCESS: {consolidate_dir}")

        test_model_path = os.path.join(consolidate_dir, "pytorch_model.bin")
        state_dict = torch.load(test_model_path, map_location="cpu")

        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            if k[:7] == "module.":
                k = k[7:]  # Remove 'module.' prefix
            new_state_dict[k] = v
        
        # import pdb;pdb.set_trace()
        model.load_state_dict(new_state_dict, strict=args.strict_load)                               ## weights are loaded in float32
        logger.info(f"test model loaded SUCCESS: {test_model_path}")
        model.eval()

        return model


    def load_model(self, torch_load=False, tag=None):
        """
        loading training model
        NOTE this function would be only triggered on init (loading training model from init_deepspeed_engine(mode="train"))
        model loading in eval is not handled by this function !!!
        """
        if tag is None:
            tag = args.pretrain

        ### NOTE: removed arg.mode to enable cross-mode data loading
        load_path = os.path.join(args.model_basedir, "monai_ckpt", tag)
        logger.info(f"loading pretrain from: {load_path}")
        ckpt_loaded = False
        if torch_load or not args.enable_deepspeed:
            # try:
                data = torch.load(load_path, map_location=f'{device}')
                self.model.load_state_dict(data, strict=args.strict_load)
                ckpt_loaded = True
                logger.info(f"loaded pretrain (torch load): {load_path}")
            # except Exception as e:
            #     logger.warn(e)
            #     logger.warn(f"loading ckpt from pytorch failed: {load_path}")
        else:
            # try:
                load_dir = os.path.join(args.model_basedir, "monai_ckpt")
                _, self.client_sd = self.model.load_checkpoint(load_dir=load_dir, tag=tag,
                                                               load_module_strict=args.strict_load)
                if 'step' in self.client_sd:
                    self.epoch = self.client_sd['step']
                ckpt_loaded = True
                logger.info(f"loaded pretrain (deepspeed load): {tag}")
            # except Exception as e:
            #     logger.warn(e)
            #     logger.warn(f"loading ckpt for deepspeed failed: {load_dir} {tag}")
        
        return ckpt_loaded


    def save_model(self, log_ckpt_dir, model_name, epoch=None, torch_save=False):
        os.makedirs(log_ckpt_dir, exist_ok=True)
        ### check existence and delete if exist, this is because deepspeed saves ckpt as dir
        ckpt_name = os.path.join(log_ckpt_dir, model_name)
        if os.path.exists(ckpt_name):
            logger.info(f"Found {ckpt_name}. Removing it...")
            if os.path.isfile(ckpt_name):
                # try:
                    os.remove(ckpt_name)
                # except FileNotFoundError:
                #     logger.warn(f"{ckpt_name} REMOVE FAILED!!")
            elif os.path.isdir(ckpt_name):
                shutil.rmtree(ckpt_name, ignore_errors=True)

        if torch_save or not args.enable_deepspeed:
            torch.save(self.model.state_dict(), ckpt_name)
        else:
            self.model: DeepSpeedEngine
            client_sd = {}
            if epoch is not None:
                client_sd['step'] = epoch

            self.model.save_checkpoint(save_dir=log_ckpt_dir, tag=model_name, client_state = client_sd)

        logger.info(f"force saved model at epoch {epoch}")

    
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