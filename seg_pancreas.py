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
    create_test_image_3d, decollate_batch, DataLoader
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
    stitch_images, postprocess, postprocess_overlay, copy_layer_params
)
import pandas as pd
from icassp_dataprocess.data_preprocess import get_Z_location

from modified_monai.dataset.image_dataset import (
    ImageDataset
)

from torch.cuda.amp import autocast, GradScaler
from modified_monai.nets.Unet import UNet
from modified_monai.metrics.dce import DCE

class Inputs():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Outputs():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Labels():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Batch_data():
    """inputs, outputs, labels of model"""
    def __init__(self):
        self.inputs: Inputs = Inputs()
        self.outputs: Outputs = Outputs()
        self.labels: Labels = Labels()

    def __iter__(self):
        # first tumor then pancreas
        res = []
        if self.outputs.main is not None:
            res += [self.labels.main, self.outputs.main,]
        yield from res

    def __getitem__(self, key):
        return None

    def reset(self):
        self.inputs.reset()
        self.outputs.reset()
        self.labels.reset()


"""
exampled cmd:
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port 10055 ./seg_pancreas.py --mode 3d --disable_tb --signature meta+norm+panc --normalized --metadata --pancreas
"""

def get_local_rank():
    return int(os.environ["LOCAL_RANK"])

class seg_pancreas_base():

    def init(
        self, args=None, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        
        print(f"[seg_pancreas_base Pseudo INIT] did nothing.")

    def __init__(
        self, args
    ) -> None:
        """
        for debugging'
        """
        # print(idist.get_backend())
        self.time_dict = {'rank': idist.get_local_rank()}
        """
        relatively-fixed variables
        """
        self.args = args
        self.device = torch.device(f"cuda:{idist.get_local_rank()}")
        torch.cuda.set_device(self.device)
        self.val_interval = 1
        self.val_epoch_thresh = -1
        self.test_metric_thresh = 0.5
        self.file_format=".nii.gz"

        if not self.args.disable_tb:
            self.writer = SummaryWriter()
        self.bce_loss = nn.BCELoss().to(self.device)
        self.bce_with_logit_loss = nn.BCEWithLogitsLoss().to(self.device)
        self.l2_loss = nn.MSELoss().to(self.device)
        self.l1_loss = nn.L1Loss().to(self.device)
        self.is_master_process = idist.get_local_rank() == 0
        self.train_rate = 0.9
        self.optimizers = []
        """
        task-related variables
        """
        self.batch_data = Batch_data()
        self.spatial_size = 448
        self.crop_size = 384
        self.val_spatial_size = 512 #512 or 384
        self.val_crop_size = 448
        self.Z_size = 32
        self.batch_size = 4
        self.num_epoch  = 100
        self.num_epoch = self.num_epoch if self.args.eval is False else 1

        self.base_dir = None
        self.image_dir = None
        self.mask_dir = None
        self.image_test_dir = None
        self.negative_dir = None
        self.learning_rate = None
        self.val_print_interval = None
        self.scaler = GradScaler()
        self.metadata_path = None

        self.tumor_wait_epochs = -1
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])


    def prepare_data(self):
        raise NotImplementedError("please implement prepare_data")

    def prepare_model(self, pretrain=None):
        raise NotImplementedError("please implement prepare_model")

    def prepare_losses(self):
        raise NotImplementedError("please implement prepare_losses")
    
    def prepare_metadata(self):
        self.metadata_path = os.path.join(self.base_dir, "processed_test.csv")

        if os.path.exists(self.metadata_path):
            df = pd.read_csv(self.metadata_path, sep=',')  # Skip the second row

            labels_size, labels_G, labels_diag_kw = {}, {}, {}
            with open(os.path.join(self.base_dir, "key_words.txt"), "r") as f:
                res = f.readlines()
                key_words = res[0].split(",")

            for (key, size, G, labels) in zip(df.iloc[:, 1],df.iloc[:, 6],df.iloc[:, 7],df.iloc[:, 9].apply(lambda x: [int(item) for item in x.split(",")])):
                # print(f"{key}, {size}, {G}, {labels}")
                try:
                    labels_size[key] = float(size)
                except ValueError as e:
                    labels_size[key] = 0.
                labels_G[key] = int(G)-1
                kw_dict = {}
                for idx, kw in enumerate(key_words):
                    kw_dict[kw] = float(labels[idx])
                labels_diag_kw[key] = kw_dict

            print(f"[seg_pancreas_base.prepare_metadata] FILE FOUND: {self.metadata_path}.")

            return labels_size, labels_G, labels_diag_kw, key_words
        else:
            print(f"[seg_pancreas_base.prepare_metadata] FILE NOT FOUND: {self.metadata_path}. RETURN NOTHING.")

            return None, None, None, None

    
    def prepare_everything(self):
        """
        prepare :
        - dataset and loader
        - metric
        - post transform
        - model
        - loss
        """
        positive_training_stuff, positive_val_stuff, test_stuff, negative_training_stuff, negative_val_stuff = self.prepare_data()
        self.train_ds, self.train_sampler, self.train_loader = positive_training_stuff
        self.val_ds, self.val_loader = positive_val_stuff
        self.test_ds, self.test_loader = test_stuff
        self.negative_train_ds, self.negative_train_loader = negative_training_stuff
        self.negative_val_ds, self.negative_val_loader = negative_val_stuff

        if self.negative_train_loader is not None:
            print("init negative iterator")
            self.negative_iter = iter(self.negative_train_loader)
        else:
            self.negative_iter = None

        self.dice_metric = {
            'main' :DCE(include_background=False, reduction="mean", get_not_nans=False)
        }
        if self.args.pancreas:
            self.dice_metric['pancreas'] = DCE(include_background=False, reduction="mean", get_not_nans=False)

        self.model: UNet = self.prepare_model(pretrain=self.args.pretrain)
        self.best_metric = -1
        self.best_metric_epoch = -1
        if self.args.pretrain is not None:
            pretrain_metric = self.args.pretrain.split("_")[4]
            try:
                self.best_metric = float(pretrain_metric)
                print(f"best metric set as {self.best_metric}")
            except ValueError as e:
                print(f"best metric set error: {pretrain_metric}. Forced save?")
            ## eval to confirm (optional)
            # self.eval_loop(epoch=self.best_metric_epoch)

        self.seg_loss = self.prepare_losses()     
        self.class_loss = self.bce_loss 
        

    def window_adjust(self, inputs: list, w_width=250, w_min=-75, w_max=175):
        # import pdb;pdb.set_trace()
        for idx, item in enumerate(inputs):
            inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
            inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
            inputs[idx] = (inputs[idx]-w_min)/w_width
        
        return tuple(inputs)

    
    def nii_to_2d(self, inputs: list):
        for idx, item in enumerate(inputs):
            inputs[idx] = inputs[idx][..., 0]
        return tuple(inputs)
    
    """
        Output: inputs 
    """
    def preprocessing(self, batch_data: list):
        raise NotImplementedError("please implement preprocessing")
    
    """
        Output: inputs, labels [, others]
    """
    def preprocessing_with_labels(self, batch_data: list):
        raise NotImplementedError("please implement preprocessing")
    
    """
        Output: loss, outputs, info
    """
    def inference_for_training(self, epoch):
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
    
    def plot_results(self, idx, epoch, inputs, outputs, interval, rank):
        raise NotImplementedError("please implement plot_results")

    def next_negative_sample(self):
        try:
            negative_samples = next(self.negative_iter).to(self.device)
            if negative_samples.shape[0] != self.batch_size:
                print("throw stop iteration")
                raise StopIteration("end of negative samples")
        except StopIteration as e:
            print("refresh negative loader")
            self.negative_iter = iter(self.negative_train_loader)
            negative_samples = next(self.negative_iter).to(self.device)
            print(f"refresh:{negative_samples.shape[0]}")
        
        return negative_samples
    
    def test_loop(self, epoch="infer"):
        print(f"start testing for epoch {epoch}")
        self.model.eval()
        for idx_test, test_data in enumerate(tqdm(self.test_loader, disable=not self.is_master_process)):
            # import pdb;pdb.set_trace()
            test_images = test_data.to(self.device)

            self.preprocessing(batch_data=[test_images])
            # with autocast():
            self.inference_for_testing()

            # if idist.get_local_rank() == 0:
            # import pdb;pdb.set_trace()
            self.plot_results(idx_test, epoch, interval=1, suffix="_test", rank=str(idist.get_local_rank()))
            # dist.barrier()

    def eval_loop(self, epoch=None):
        print(f"start evaluating for epoch {epoch}")
        self.model.eval()
        with torch.no_grad():
            ###### validation
            val_images = None
            val_labels = None
            val_outputs = None
            for idx_val, batch_data in enumerate(tqdm(self.val_loader, disable=not self.is_master_process)):
                batch_data: list = [item.to(self.device) for item in batch_data]

                self.preprocessing_with_labels(batch_data)
                # with autocast():
                self.inference_for_validation()
                # import pdb;pdb.set_trace()
                # if idist.get_local_rank() == 0:
                self.plot_results(idx_val, epoch, interval=100, rank=str(idist.get_local_rank()))
                    
                # dist.barrier()

            ## aggregate the final mean dice result
            # import pdb;pdb.set_trace()
            new_best_metric = 0. #torch.tensor([False],device=self.device)
            # if idist.get_local_rank()==0:
            try:
                metrices = [self.dice_metric['main'].aggregate().item(), self.dice_metric['pancreas'].aggregate().item()]
            except Exception as e:
                metrices = [0, 0]
            print(f"epoch {epoch + 1} metric: {metrices}")
            metric = metrices[0]
            metric_pancreas = metrices[1]

            new_best_metric = 1. if (metric>self.test_metric_thresh and metric>self.best_metric) else 0.
            new_best_metric = torch.tensor(new_best_metric, device=self.device)

            # if idist.get_local_rank()==0:
            if metric > self.best_metric:
                self.best_metric = metric
                self.best_metric_epoch = epoch + 1
                if idist.get_local_rank()==0:
                    model_name = f"best_{self.args.mode}_{self.args.model}_{self.args.signature}_{self.best_metric:.5f}_{metric_pancreas:.5f}_{self.best_metric_epoch}.pth"
                    torch.save(self.model.state_dict(), os.path.join("/raid/monai_ckpt", self.args.mode, model_name))
                    print("saved new best metric model")
            
            print(
                "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                    epoch + 1, metric, self.best_metric, self.best_metric_epoch
                )
            )
            if not self.args.disable_tb:
                self.writer.add_scalar("val_mean_dice", metric, epoch + 1)
           
            # print(f"Rank {idist.get_local_rank()} reaching barrier.")
            # idist.barrier()
            # print(f"Rank {idist.get_local_rank()} passed barrier.")
            
            # dist.broadcast(new_best_metric, src=0)

            
            # gathered_results = [torch.zeros(1) for _ in range(dist.get_world_size())]
            # dist.all_gather(gathered_results, new_best_metric)
            # print(f"Rank {idist.get_local_rank()} gathered results: {[r.item() for r in gathered_results]}")

            # reset the status for next validation round
            for k, v in self.dice_metric.items():
                v.reset()

            ######### test - if have 
            if epoch%10==9:#new_best_metric.item()>0:
                self.test_loop(epoch=epoch)
        
        return metric

    def train_loop(self):
        epoch_loss_values = list()
        metric_values = list()
        start_time = time.time()
        ## for debug
        # if self.args.pretrain is not None:
        # # #     ## pretest the loaded ckpt
        #     # if self.is_master_process:
        #     print("PRE-EVAL...")
        #     # self.eval_loop(epoch=-1)
        #     # dist.barrier()
        #     print("PRE-TESTING...")
        #     self.test_loop(epoch=-1)
    

        for epoch in range(self.num_epoch):
            print(f"start training for epoch {epoch}")
            if epoch==self.tumor_wait_epochs and self.args.pancreas and self.args.pretrain is None:
                print("main tumor loss enabled. copy params of pancreas prediction branch to tumor prediction branch")
                copy_layer_params(module_dict=self.model.module.prediction_layer, source_key="pancreas", target_key="main")

            ###### training code
            self.train_sampler.set_epoch(epoch)
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.num_epoch}")
            self.model.train()
            with torch.enable_grad():
                epoch_loss = 0
                step = 0
                for idx_train, batch_data in enumerate(tqdm(self.train_loader, disable=not self.is_master_process)):
                    ## get data loading time
                    end_time1 = time.time()
                    self.time_dict['load'] = end_time1-start_time

                    step += 1
                    # import pdb;pdb.set_trace()
                    batch_data: list = [item.to(self.device) for item in batch_data]

                    self.preprocessing_with_labels(batch_data=batch_data)
                    ## check data correctness
                    # print(f"{self.batch_data.labels.pancreas.min()} {self.batch_data.labels.pancreas.max()}")
                    # import pdb;pdb.set_trace()
                    loss, info = self.inference_for_training(epoch=epoch)
                    tqdm.write(f"Epoch: {epoch}, {info}")
                    _, info = self.inference_for_training_negative(epoch=epoch, hyperparam=0.25)
                    """
                    grad clip and step
                    """
                    end_time2 = time.time()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 10)
                    for optimizer in self.optimizers:
                        optimizer.step()

                    end_time3 = time.time()
                    self.time_dict['back'] = end_time3-end_time2
                    
                    epoch_loss += loss.item()
                    epoch_len = len(self.train_ds) // self.train_loader.batch_size
                    if not self.args.disable_tb:
                        self.writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)

                    start_time=time.time()
                    print(f"{info}")
                
                epoch_loss /= step
                epoch_loss_values.append(epoch_loss)
                print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
                # metrices = [self.dice_metric['main'].aggregate().item(), self.dice_metric['pancreas'].aggregate().item()]
                # print(f"epoch {epoch + 1} metric: {metrices}")
                for k, v in self.dice_metric.items():
                    v.reset()
            
            if epoch%10==9:
                # self.best_metric = metric
                # self.best_metric_epoch = epoch + 1
                model_name = f"best_{self.args.mode}_{self.args.model}_{self.args.signature}_forcesave_{epoch}.pth"
                torch.save(self.model.state_dict(), os.path.join("/raid/monai_ckpt", self.args.mode, model_name))
                print(f"force saved model at epoch {epoch}")

            ###### inference code
            if self.args.eval or (epoch>self.val_epoch_thresh and (epoch + 1) % self.val_interval == 0):
                metric = self.eval_loop(epoch=epoch) ## contain test_loop inside (when eval metric > thresh)
                metric_values.append(metric)


                
        print(f"train completed, best_metric: {self.best_metric:.4f} at epoch: {self.best_metric_epoch}")
        if not self.args.disable_tb:
            self.writer.close()

        idistuils.finalize()

        return epoch_loss_values, metric_values
    
    """
    below provides typical implementations
    """
    def prepare_data_typical_3d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        Z_location, remove_set = get_Z_location(self.image_dir, csv_path=os.path.join(self.base_dir, "Z_location.csv"))

        # import pdb;pdb.set_trace()
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])
        filenames = list(filter(lambda x: x in set(Z_location.keys()) and x not in remove_set, filenames))

        images = [os.path.join(self.image_dir, filename) for filename in filenames]
        segs = [os.path.join(self.mask_dir, filename) for filename in filenames]
        split_index = math.ceil(len(segs) * self.train_rate)
        images_train, images_val, segs_train, segs_val = images[:split_index], images[split_index:], segs[:split_index], segs[split_index:]
        
        ## pancreas mask
        segs_pancreas = [os.path.join(self.mask_pancreas_dir, filename) for filename in filenames]
        segs_pancreas_train, segs_pancreas_val = segs_pancreas[:split_index], segs_pancreas[split_index:]
        assert len(segs_pancreas)==len(segs), (f"check mask length: {len(segs_pancreas)} vs {len(segs)}")
        
        ## support a list of seg as masks: pancreas, tumor, etc.
        segs_train_list, segs_val_list = [], []
        segs_train_list.append(segs_train)
        segs_val_list.append(segs_val[:])
        if self.args.pancreas:
            segs_train_list.append(segs_pancreas_train)
            segs_val_list.append(segs_pancreas_val[:])


        train_imtrans = Compose(
            [
                # ScaleIntensity(),
                EnsureChannelFirst(),
                # RandSpatialCrop((self.spatial_size, self.spatial_size, 64), random_size=False),
                RandRotate90(prob=0.5, spatial_axes=(0, 1)),
                RandSpatialCrop(
                        output_size=(self.spatial_size, self.spatial_size, self.Z_size), 
                        # crop_size=(self.crop_size, self.crop_size, self.Z_size),
                        slice_dict=Z_location, 
                        stride_slice=self.stride_slice,
                        num_masks=len(segs_train_list),
                        with_slice_ids = True,
                        get_negative = 1
                    ),
            ]
        )
        train_segtrans = Compose(
            [
                EnsureChannelFirst(),
                # RandSpatialCrop((self.spatial_size, self.spatial_size, 64), random_size=False),
                RandRotate90(prob=0.5, spatial_axes=(0, 1)),
                RandSpatialCrop(
                        output_size=(self.spatial_size, self.spatial_size, self.Z_size), 
                        # crop_size=(self.crop_size, self.crop_size, self.Z_size),
                        slice_dict=Z_location, 
                        stride_slice=self.stride_slice,
                        num_masks=len(segs_train_list)
                    ),
            ]
        )
        val_imtrans = Compose(
            [
                # ScaleIntensity(), 
                EnsureChannelFirst(),
                RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        # crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=Z_location, # if idist.get_local_rank()==0 else None, 
                        stride_slice=self.stride_slice, # if idist.get_local_rank()==0 else None, 
                        num_masks=len(segs_train_list), # if idist.get_local_rank()==0 else None, 
                        skip_cropping=True,
                    ),
            ]
        )
        val_segtrans = Compose(
            [
                EnsureChannelFirst(),
                RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        # crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=Z_location, # if idist.get_local_rank()==0 else None, 
                        stride_slice=self.stride_slice, # if idist.get_local_rank()==0 else None, 
                        num_masks=len(segs_train_list), # if idist.get_local_rank()==0 else None, 
                        skip_cropping=True,
                    ),
            ]
        )

        ## if only eval, please also input whatever something for training ds.
        train_ds = ImageDataset(images_train, segs_train_list, transform=train_imtrans, seg_transform=train_imtrans)
        train_sampler = DistributedSampler(train_ds)
        # train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            prefetch_factor=4
        )
        # create a validation data loader
        val_ds = ImageDataset(images_val[:], segs_val_list, transform=val_imtrans, seg_transform=val_imtrans)
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        if self.image_test_dir is not None:
            ###### testing
            images_test = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for image_test_dir in self.image_test_dir:
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

            # from monai.transforms import RandSpatialCrop
            from modified_monai.transforms.rand_slice_crop import (
                RandSpatialCrop
            )
            test_imtrans = Compose(
                [
                    # ScaleIntensity(), 
                    EnsureChannelFirst(),
                    # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
                    RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        # crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=None, 
                    ),
                ]
            )
            test_ds = ImageDataset(images_test[::self.test_sample_interval], transform=test_imtrans)
            test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())


        print(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (None, None)


    def prepare_data_typical_2d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        negative_val_ds, negative_val_loader = None, None
        
        from monai.transforms import (
            RandSpatialCrop
        )
        reader = None if ".nii.gz" in self.file_format else PILReader

        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])


        print("train/val split according to patient id...")
        batch_names = set()
        for file in filenames:
            patient_id = file.split(".nii.gz")[0]
            batch_names.add(patient_id)

        sorted_batches = sorted(list(batch_names))
        split_index = math.ceil(len(sorted_batches) * self.train_rate)
        training_batches = set(sorted_batches[:split_index])
        test_batches = set(sorted_batches[split_index:])
        
        images_train, images_val, segs_train, segs_val = [], [], [], []
        for file in filenames:
            patient_id = file.split(".nii.gz")[0]
            if patient_id in training_batches:
                images_train.append(os.path.join(self.image_dir, file))
                segs_train.append(os.path.join(self.mask_dir, file))
            else:
                images_val.append(os.path.join(self.image_dir, file))
                segs_val.append(os.path.join(self.mask_dir, file))



        ## support a list of seg as masks: pancreas, tumor, etc.
        segs_train_list = []
        segs_train_list.append(segs_train)
        segs_val_list = []
        segs_val_list.append(segs_val)

        # images = [os.path.join(image_dir, filename) for filename in filenames]
        # segs = [os.path.join(mask_dir, filename) for filename in filenames]
        train_imtrans = Compose(
            [
                LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
                # ScaleIntensity(),
                RandSpatialCrop((self.spatial_size, self.spatial_size, 1), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            ]
        )
        train_segtrans = Compose(
            [
                LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
                # ScaleIntensity(),
                RandSpatialCrop((self.spatial_size, self.spatial_size, 1), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            ]
        )
        val_imtrans = Compose([
            LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
            # ScaleIntensity()
            ])
        val_segtrans = Compose([
            LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
            # ScaleIntensity()
            ])

        ## if only eval, please also input whatever something for training ds.
        train_ds = ArrayDataset(images_train, train_imtrans, segs_train_list, train_segtrans)
        train_sampler = DistributedSampler(train_ds)
        train_loader = DataLoader(
            train_ds, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4, 
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            prefetch_factor=4
            )
        val_ds = ArrayDataset(images_val, val_imtrans, segs_val_list, val_segtrans)
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())
       
        if self.negative_dir is not None:
            nagative_filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.negative_dir, f"*{self.file_format}"))])
            # nagative_filenames = list(set(nagative_filenames) - set(filenames))
            # import pdb;pdb.set_trace()
            negative_train, negative_val = [], []

            for file in nagative_filenames:
                patient_id = file.split(".nii.gz")[0]
                if patient_id in test_batches:
                    negative_val.append(os.path.join(self.negative_dir, file))
                else:
                    negative_train.append(os.path.join(self.negative_dir, file))

            negative_train_ds = ArrayDataset(negative_train, train_imtrans)
            negative_train_loader = DataLoader(
                negative_train_ds, 
                batch_size=self.batch_size, 
                shuffle=True, 
                num_workers=4, 
                pin_memory=True,
                drop_last=True,
                prefetch_factor=4
                )
            negative_val_ds = ArrayDataset(negative_val, val_imtrans)
            negative_val_loader = DataLoader(negative_val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        if self.image_test_dir is not None:
            ###### testing
            images_test = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for image_test_dir in self.image_test_dir:
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

            test_ds = ArrayDataset(images_test[::1000], val_imtrans)
            test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        print(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (negative_val_ds, negative_val_loader)


    def plot_results_3d(self, idx, epoch, suffix="", interval=100, batch_slicing=slice(None, None, 1), rank=""):
        if self.val_print_interval is not None:
            interval = self.val_print_interval

        log_image_dir = os.path.join("/raid/monai_outputs/runs", f"{self.args.mode}{suffix}_output")
        os.makedirs(log_image_dir, exist_ok=True)

        name = os.path.join(log_image_dir, f"{epoch}_{idx}_{self.args.mode}_{self.args.model}_{self.args.signature}_{rank}.png")
        # import pdb;pdb.set_trace()
        if idx % interval == 0:
            # random_slices_idx = [np.random.randint(0,self.batch_data.inputs.shape[-1]) for _ in range(4)]
            ori_img = self.batch_data.inputs.main.as_tensor()[..., batch_slicing].permute(3, 0, 1, 2)
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=v[..., batch_slicing].permute(3, 0, 1, 2)) for v in self.batch_data],
                img_per_row=1
            )
            print('\nsaving sample: ' + name)
            images.save(name)


    def plot_results_2d(self, idx, epoch, suffix="", interval=1, batch_slicing=slice(None, None, 1), rank="", 
                        log_image_dir=None, name=None, batch_data=None):
        # if self.val_print_interval is not None:
        #     interval = self.val_print_interval
        
        ### create dir if non-exist
        if log_image_dir is None:
            log_image_dir_default = os.path.join("/raid/monai_outputs/runs", f"{self.args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default
        os.makedirs(log_image_dir, exist_ok=True)

        if name is None:
            name_default = os.path.join(log_image_dir, f"{epoch}_{idx}_{self.args.mode}_{self.args.model}_{self.args.signature}_{rank}.png")
            name = os.path.join(log_image_dir, name_default)
        else:
            name = os.path.join(log_image_dir, name)

        if batch_data is None:
            batch_data = self.batch_data

        if idx % interval == 0:
            # import pdb;pdb.set_trace()
            ori_img = batch_data.inputs.main.as_tensor()[batch_slicing]
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=v.as_tensor()[batch_slicing]) for v in batch_data], # customized iterate over labels and outputs
                img_per_row=1
            )
            print('\nsaving sample: ' + name)
            images.save(name)

    """
    label adjustment
    """
    def pancreas_label_adjustment(self):
        pancreas_mask = self.batch_data.labels.pancreas
        ## make pancreas mask range in [0, 1]
        max_label = (pancreas_mask).max()
        min_label = (pancreas_mask).min()
        if min_label==max_label:
            max_label = 1.
        # print(max_label)
        pancreas_mask = pancreas_mask/max_label

        ## check tumor mask within pancreas mask
        tumor_mask = self.batch_data.labels.main

        intersect = torch.where((pancreas_mask>0)&(tumor_mask>0), 1., 0.).sum()
        intersect_rate = intersect/tumor_mask.sum()

        if intersect_rate<0.5:
            ## pancreas have very few interset with the marked tumor. reject the pancreas mask
            pancreas_mask = torch.zeros_like(pancreas_mask)
        
        pancreas_mask = torch.where((pancreas_mask>0)|(tumor_mask>0), 1., 0.)
        
        self.batch_data.labels.pancreas = pancreas_mask

    """
    the following provides some loss prototypes (slice-based, meaning the outputs and labels should be in B*D,C,H,W)
    """
    def predict_metadata(self, loss, info, inputs, aux_outputs, hyperparam=0.01):
        meta = aux_outputs["meta"]
        G = aux_outputs["G"]
        tumor_size = aux_outputs["size"]

        ## prepare GT
        filenames = [int(item.split("/")[-1].split("A.nii.gz")[0]) for item in inputs.meta['filename_or_obj']]
        labels_size = torch.cat([torch.tensor([self.labels_size[item]], device=self.device) for item in filenames],dim=0)[..., None]
        labels_G = torch.cat([torch.tensor([self.labels_G[item]], device=self.device) for item in filenames],dim=0).long()
        labels_meta = {}
        for key in self.meta_key_words:
            res = []
            for item in filenames:
                res.append(self.labels_diag_kw[item][key])

            labels_meta[key] = torch.cat([torch.tensor(res, device=self.device)], dim=0)[..., None]


        loss_aux = 0
        loss_size = self.l2_loss(tumor_size, labels_size)
        loss_G = self.cross_entropy(G, labels_G)
        loss_meta = 0
        for key in self.meta_key_words:
            loss_meta += self.bce_loss(meta[key], labels_meta[key])

        loss_aux += loss_meta #/len(self.meta_key_words)
        loss_aux += loss_G
        loss_aux += loss_size

        ### aggregate to total loss
        loss += hyperparam*loss_aux
        info += f",    size: {loss_size.item():.4f}, G: {loss_G.item():.4f}, meta aggregate: {loss_meta.item():.4f}"
        return loss, info
    

    def classificate_positive_negative_slices(self, loss, info, output_classification, labels, hyperparam=0.01):
        indices_main = torch.sum(labels, dim=tuple(range(1, labels.dim())))>10 ## exceeds 10 pixels
        class_labels = indices_main[..., None].float()
        loss_class = self.class_loss(output_classification, class_labels)

        ### aggregate to total loss
        loss += (1 if self.args.detach_neg else hyperparam)*loss_class
        info += f",    class: {loss_class.item():.4f}"
        return loss, info


    def slicewise_tumor_segment(self, loss, info, outputs_main, positive_only=False,
                                signature="main", labels=None, hyperparam=1.,
                                loss_fn=None):
        if loss_fn is None:
            loss_fn = self.seg_loss

        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        if labels is not None:
            ## in case we downsample the labels
            labels_main = labels

        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        labels_main_metric = labels_main[indices_main]
        outputs_metric = outputs_main[indices_main]
        
        loss_seg = 0
        if positive_only:
            if indices_main.sum()>0:
                loss_main_seg = loss_fn(outputs_metric[:], labels_main_metric)
                loss_seg += hyperparam*loss_main_seg
            else:
                # import pdb;pdb.set_trace()
                loss_main_seg = self.bce_with_logit_loss(outputs_main, labels_main)
                loss_seg += hyperparam*0.2*loss_main_seg
        else:
            loss_main_seg = 0
            loss_main_seg += 0.5*loss_fn(outputs_main[:], labels_main)
            loss_main_seg += 0.5*self.bce_with_logit_loss(outputs_main[:], labels_main)
            loss_seg += hyperparam*loss_main_seg

        ### aggregate to total loss
        loss += loss_seg
        info += f",    {signature}: {loss_seg.item():.4f}"
        if signature=="main":
            info += f",    pos_main: {indices_main.sum().item():.1f}"
        return loss, info
    

    def slicewise_pancreas_segment(self, loss, info, outputs_pancreas, hyperparam=1., positive_only=False,
                                   signature="panc", labels=None, 
                                   loss_fn=None):
        if loss_fn is None:
            loss_fn = self.seg_loss
        
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        if labels is not None:
            ## in case we downsample the labels
            labels_pancreas = labels
        
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        labels_pancreas_metric = labels_pancreas[indices_pancreas]
        outputs_metric_pancreas = outputs_pancreas[indices_pancreas]

        loss_panc = 0
        if positive_only:
            if indices_pancreas.sum()>0:
                loss_panc_seg = loss_fn(outputs_metric_pancreas[:], labels_pancreas_metric)
                loss_panc += loss_panc_seg
            else:
                # import pdb;pdb.set_trace()
                loss_panc_seg = self.bce_with_logit_loss(outputs_pancreas, labels_pancreas)
                loss_panc += 0.2*loss_panc_seg
        else:
            loss_panc_seg = 0
            loss_panc_seg += 0.5*loss_fn(outputs_pancreas[:], labels_pancreas)
            loss_panc_seg += 0.5*self.bce_with_logit_loss(outputs_pancreas[:], labels_pancreas)
            loss_panc += loss_panc_seg
        
        ### aggregate to total loss
        loss += hyperparam*loss_panc
        info += f",    {signature}: {loss_panc.item():.4f}"
        if signature=="panc":
            info += f",    pos_tumor: {indices_pancreas.sum().item():.1f}"
        return loss, info


    def slicewise_pancreas_not_tumor_supervision(self, loss, info, outputs_main, hyperparam=0.1):
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        indices_pancreas_not_main = torch.logical_and(indices_pancreas, torch.logical_not(indices_main))

        loss_PnT = 0
        if indices_pancreas_not_main.sum()>0:
            labels_PnT = labels_main[indices_pancreas_not_main]
            outputs_PnT = outputs_main[indices_pancreas_not_main]
            loss_PnT += self.bce_with_logit_loss(outputs_PnT[:], labels_PnT)
            info += f",    PnT: {loss_PnT.item():.4f}"
        
        ### aggregate to total loss
        loss += hyperparam * loss_PnT
        info += f",    pos_PnT: {indices_pancreas_not_main.sum().item():.1f}"
        return loss, info
    

if __name__ == "__main__":
    import argparse
    # with tempfile.TemporaryDirectory() as tempdir:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="3d",
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        default=None,
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="default",
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--signature",
        type=str,
        default="default",
        required=False,
        help="signature",
    )
    parser.add_argument(
        "--disable_tb",
        action="store_true",
        required=False,
        help="Force disable tensorboard for debugging",
    )
    parser.add_argument(
        "--detach_neg",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--pancreas",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--metadata",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        required=False,
        help="Eval Mode",
    )
    args = parser.parse_args()
    print(f"mode is {args.mode}")

    mode=args.mode
    disable_tb=args.disable_tb

    monai.config.print_config()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    # initialize the distributed training process, every GPU runs in a process
    idist.initialize(backend="nccl", init_method="env://")

    if args.mode=="2d":
        from seg_pancreas_2d import seg_pancreas_2d
        pancreas_module = seg_pancreas_2d(args=args)
        print("seg_pancreas_2d created")
    elif args.mode=="2d_sam":
        from seg_pancreas_2d_sam2 import seg_pancreas_2d_sam2
        pancreas_module = seg_pancreas_2d_sam2(args=args)
        print("seg_pancreas_2d created")
    elif args.mode=="3d":
        from seg_pancreas_3d import seg_pancreas_3d
        pancreas_module = seg_pancreas_3d(args=args)
        print("seg_pancreas_3d created")
    elif args.mode=="2p5d":
        from seg_pancreas_2p5d import seg_pancreas_2p5d
        pancreas_module = seg_pancreas_2p5d(args=args)
        print("seg_pancreas_2p5d created")
    else:
        pancreas_module = seg_pancreas_base(args=args)

    if not args.eval:
        epoch_loss_values, metric_values = pancreas_module.train_loop()
        print(f"epoch_loss_values: {epoch_loss_values}")
        print(f"metric_values: {metric_values}")
    else:
        pancreas_module.test_loop()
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
    create_test_image_3d, decollate_batch, DataLoader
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
    stitch_images, postprocess, postprocess_overlay, copy_layer_params
)
import pandas as pd
from icassp_dataprocess.data_preprocess import get_Z_location

from modified_monai.dataset.image_dataset import (
    ImageDataset
)

from torch.cuda.amp import autocast, GradScaler
from modified_monai.nets.Unet import UNet
from modified_monai.metrics.dce import DCE

class Inputs():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Outputs():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Labels():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

class Batch_data():
    """inputs, outputs, labels of model"""
    def __init__(self):
        self.inputs: Inputs = Inputs()
        self.outputs: Outputs = Outputs()
        self.labels: Labels = Labels()

    def __iter__(self):
        # first tumor then pancreas
        res = []
        if self.outputs.main is not None:
            res += [self.labels.main, self.outputs.main,]
        yield from res

    def __getitem__(self, key):
        return None

    def reset(self):
        self.inputs.reset()
        self.outputs.reset()
        self.labels.reset()


"""
exampled cmd:
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port 10055 ./seg_pancreas.py --mode 3d --disable_tb --signature meta+norm+panc --normalized --metadata --pancreas
"""

def get_local_rank():
    return int(os.environ["LOCAL_RANK"])

class seg_pancreas_base():

    def init(
        self, args=None, base_dir=None, mask_pancreas_dir=None,
    ) -> None:
        
        print(f"[seg_pancreas_base Pseudo INIT] did nothing.")

    def __init__(
        self, args
    ) -> None:
        """
        for debugging'
        """
        # print(idist.get_backend())
        self.time_dict = {'rank': idist.get_local_rank()}
        """
        relatively-fixed variables
        """
        self.args = args
        self.device = torch.device(f"cuda:{idist.get_local_rank()}")
        torch.cuda.set_device(self.device)
        self.val_interval = 1
        self.val_epoch_thresh = -1
        self.test_metric_thresh = 0.5
        self.file_format=".nii.gz"

        if not self.args.disable_tb:
            self.writer = SummaryWriter()
        self.bce_loss = nn.BCELoss().to(self.device)
        self.bce_with_logit_loss = nn.BCEWithLogitsLoss().to(self.device)
        self.l2_loss = nn.MSELoss().to(self.device)
        self.l1_loss = nn.L1Loss().to(self.device)
        self.is_master_process = idist.get_local_rank() == 0
        self.train_rate = 0.9
        """
        task-related variables
        """
        self.batch_data = Batch_data()
        self.spatial_size = 448
        self.crop_size = 384
        self.val_spatial_size = 512 #512 or 384
        self.val_crop_size = 448
        self.Z_size = 32
        self.batch_size = 4
        self.num_epoch  = 100
        self.num_epoch = self.num_epoch if self.args.eval is False else 1

        self.base_dir = None
        self.image_dir = None
        self.mask_dir = None
        self.image_test_dir = None
        self.negative_dir = None
        self.learning_rate = None
        self.val_print_interval = None
        self.scaler = GradScaler()
        self.metadata_path = None

        self.tumor_wait_epochs = -1
        self.post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])


    def prepare_data(self):
        raise NotImplementedError("please implement prepare_data")

    def prepare_model(self, pretrain=None):
        raise NotImplementedError("please implement prepare_model")

    def prepare_losses(self):
        raise NotImplementedError("please implement prepare_losses")
    
    def prepare_metadata(self):
        self.metadata_path = os.path.join(self.base_dir, "processed_test.csv")

        if os.path.exists(self.metadata_path):
            df = pd.read_csv(self.metadata_path, sep=',')  # Skip the second row

            labels_size, labels_G, labels_diag_kw = {}, {}, {}
            with open(os.path.join(self.base_dir, "key_words.txt"), "r") as f:
                res = f.readlines()
                key_words = res[0].split(",")

            for (key, size, G, labels) in zip(df.iloc[:, 1],df.iloc[:, 6],df.iloc[:, 7],df.iloc[:, 9].apply(lambda x: [int(item) for item in x.split(",")])):
                # print(f"{key}, {size}, {G}, {labels}")
                try:
                    labels_size[key] = float(size)
                except ValueError as e:
                    labels_size[key] = 0.
                labels_G[key] = int(G)-1
                kw_dict = {}
                for idx, kw in enumerate(key_words):
                    kw_dict[kw] = float(labels[idx])
                labels_diag_kw[key] = kw_dict

            print(f"[seg_pancreas_base.prepare_metadata] FILE FOUND: {self.metadata_path}.")

            return labels_size, labels_G, labels_diag_kw, key_words
        else:
            print(f"[seg_pancreas_base.prepare_metadata] FILE NOT FOUND: {self.metadata_path}. RETURN NOTHING.")

            return None, None, None, None

    
    def prepare_everything(self):
        """
        prepare :
        - dataset and loader
        - metric
        - post transform
        - model
        - loss
        """
        positive_training_stuff, positive_val_stuff, test_stuff, negative_training_stuff, negative_val_stuff = self.prepare_data()
        self.train_ds, self.train_sampler, self.train_loader = positive_training_stuff
        self.val_ds, self.val_loader = positive_val_stuff
        self.test_ds, self.test_loader = test_stuff
        self.negative_train_ds, self.negative_train_loader = negative_training_stuff
        self.negative_val_ds, self.negative_val_loader = negative_val_stuff

        if self.negative_train_loader is not None:
            print("init negative iterator")
            self.negative_iter = iter(self.negative_train_loader)
        else:
            self.negative_iter = None

        self.dice_metric = {
            'main' :DCE(include_background=False, reduction="mean", get_not_nans=False)
        }
        if self.args.pancreas:
            self.dice_metric['pancreas'] = DCE(include_background=False, reduction="mean", get_not_nans=False)

        self.model: UNet = self.prepare_model(pretrain=self.args.pretrain)
        self.best_metric = -1
        self.best_metric_epoch = -1
        if self.args.pretrain is not None:
            pretrain_metric = self.args.pretrain.split("_")[4]
            try:
                self.best_metric = float(pretrain_metric)
                print(f"best metric set as {self.best_metric}")
            except ValueError as e:
                print(f"best metric set error: {pretrain_metric}. Forced save?")
            ## eval to confirm (optional)
            # self.eval_loop(epoch=self.best_metric_epoch)

        self.seg_loss = self.prepare_losses()     
        self.class_loss = self.bce_loss 
        

    def window_adjust(self, inputs: list, w_width=250, w_min=-75, w_max=175):
        # import pdb;pdb.set_trace()
        for idx, item in enumerate(inputs):
            inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
            inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
            inputs[idx] = (inputs[idx]-w_min)/w_width
        
        return tuple(inputs)

    
    def nii_to_2d(self, inputs: list):
        for idx, item in enumerate(inputs):
            inputs[idx] = inputs[idx][..., 0]
        return tuple(inputs)
    
    """
        Output: inputs 
    """
    def preprocessing(self, batch_data: list):
        raise NotImplementedError("please implement preprocessing")
    
    """
        Output: inputs, labels [, others]
    """
    def preprocessing_with_labels(self, batch_data: list):
        raise NotImplementedError("please implement preprocessing")
    
    """
        Output: loss, outputs, info
    """
    def inference_for_training(self, epoch):
        raise NotImplementedError("please implement inference_for_training")
    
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
    
    def plot_results(self, idx, epoch, inputs, outputs, interval, rank):
        raise NotImplementedError("please implement plot_results")

    def next_negative_sample(self):
        try:
            negative_samples = next(self.negative_iter).to(self.device)
            if negative_samples.shape[0] != self.batch_size:
                print("throw stop iteration")
                raise StopIteration("end of negative samples")
        except StopIteration as e:
            print("refresh negative loader")
            self.negative_iter = iter(self.negative_train_loader)
            negative_samples = next(self.negative_iter).to(self.device)
            print(f"refresh:{negative_samples.shape[0]}")
        
        return negative_samples
    
    def test_loop(self, epoch="infer"):
        print(f"start testing for epoch {epoch}")
        self.model.eval()
        for idx_test, test_data in enumerate(self.test_loader):
            # import pdb;pdb.set_trace()
            test_images = test_data.to(self.device)

            self.preprocessing(batch_data=[test_images])
            # with autocast():
            self.inference_for_testing()

            # if idist.get_local_rank() == 0:
            # import pdb;pdb.set_trace()
            self.plot_results(idx_test, epoch, interval=1, suffix="_test", rank=str(idist.get_local_rank()))
            # dist.barrier()

    def eval_loop(self, epoch=None):
        print(f"start evaluating for epoch {epoch}")
        self.model.eval()
        with torch.no_grad():
            ###### validation
            val_images = None
            val_labels = None
            val_outputs = None
            for idx_val, batch_data in enumerate(self.val_loader):
                batch_data: list = [item.to(self.device) for item in batch_data]

                self.preprocessing_with_labels(batch_data)
                # with autocast():
                self.inference_for_validation()
                # import pdb;pdb.set_trace()
                # if idist.get_local_rank() == 0:
                self.plot_results(idx_val, epoch, interval=100, rank=str(idist.get_local_rank()))
                    
                # dist.barrier()

            ## aggregate the final mean dice result
            # import pdb;pdb.set_trace()
            new_best_metric = 0. #torch.tensor([False],device=self.device)
            # if idist.get_local_rank()==0:
            try:
                metrices = [self.dice_metric['main'].aggregate().item(), self.dice_metric['pancreas'].aggregate().item()]
            except Exception as e:
                metrices = [0, 0]
            print(f"epoch {epoch + 1} metric: {metrices}")
            metric = metrices[0]
            metric_pancreas = metrices[1]

            new_best_metric = 1. if (metric>self.test_metric_thresh and metric>self.best_metric) else 0.
            new_best_metric = torch.tensor(new_best_metric, device=self.device)

            # if idist.get_local_rank()==0:
            if metric > self.best_metric:
                self.best_metric = metric
                self.best_metric_epoch = epoch + 1
                if idist.get_local_rank()==0:
                    model_name = f"best_{self.args.mode}_{self.args.model}_{self.args.signature}_{self.best_metric:.5f}_{metric_pancreas:.5f}_{self.best_metric_epoch}.pth"
                    torch.save(self.model.state_dict(), os.path.join("/raid/monai_ckpt", self.args.mode, model_name))
                    print("saved new best metric model")
            
            print(
                "current epoch: {} current mean dice: {:.4f} best mean dice: {:.4f} at epoch {}".format(
                    epoch + 1, metric, self.best_metric, self.best_metric_epoch
                )
            )
            if not self.args.disable_tb:
                self.writer.add_scalar("val_mean_dice", metric, epoch + 1)
           
            # print(f"Rank {idist.get_local_rank()} reaching barrier.")
            # idist.barrier()
            # print(f"Rank {idist.get_local_rank()} passed barrier.")
            
            # dist.broadcast(new_best_metric, src=0)

            
            # gathered_results = [torch.zeros(1) for _ in range(dist.get_world_size())]
            # dist.all_gather(gathered_results, new_best_metric)
            # print(f"Rank {idist.get_local_rank()} gathered results: {[r.item() for r in gathered_results]}")

            # reset the status for next validation round
            for k, v in self.dice_metric.items():
                v.reset()

            ######### test - if have 
            if epoch%10==9:#new_best_metric.item()>0:
                self.test_loop(epoch=epoch)
        
        return metric

    def train_loop(self):
        epoch_loss_values = list()
        metric_values = list()
        start_time = time.time()
        ## for debug
        # if self.args.pretrain is not None:
        # # #     ## pretest the loaded ckpt
        #     # if self.is_master_process:
        #     print("PRE-EVAL...")
        #     # self.eval_loop(epoch=-1)
        #     # dist.barrier()
        #     print("PRE-TESTING...")
        #     self.test_loop(epoch=-1)
    

        for epoch in range(self.num_epoch):
            print(f"start training for epoch {epoch}")
            if epoch==self.tumor_wait_epochs and self.args.pancreas and self.args.pretrain is None:
                print("main tumor loss enabled. copy params of pancreas prediction branch to tumor prediction branch")
                copy_layer_params(module_dict=self.model.module.prediction_layer, source_key="pancreas", target_key="main")

            ###### training code
            self.train_sampler.set_epoch(epoch)
            print("-" * 10)
            print(f"epoch {epoch + 1}/{self.num_epoch}")
            self.model.train()
            with torch.enable_grad():
                epoch_loss = 0
                step = 0
                for batch_data in tqdm(self.train_loader, disable=not self.is_master_process):
                    ## get data loading time
                    end_time1 = time.time()
                    self.time_dict['load'] = end_time1-start_time

                    step += 1
                    batch_data: list = [item.to(self.device) for item in batch_data]

                    self.preprocessing_with_labels(batch_data=batch_data)
                    ## check data correctness
                    # print(f"{self.batch_data.labels.pancreas.min()} {self.batch_data.labels.pancreas.max()}")
                    # import pdb;pdb.set_trace()
                    loss, info = self.inference_for_training(epoch=epoch)
                    
                    epoch_loss += loss.item()
                    epoch_len = len(self.train_ds) // self.train_loader.batch_size
                    tqdm.write(f"Epoch: {epoch}, {info}")
                    if not self.args.disable_tb:
                        self.writer.add_scalar("train_loss", loss.item(), epoch_len * epoch + step)

                    start_time=time.time()
                    print(f"{self.time_dict}")
                
                epoch_loss /= step
                epoch_loss_values.append(epoch_loss)
                print(f"epoch {epoch + 1} average loss: {epoch_loss:.4f}")
                # metrices = [self.dice_metric['main'].aggregate().item(), self.dice_metric['pancreas'].aggregate().item()]
                # print(f"epoch {epoch + 1} metric: {metrices}")
                for k, v in self.dice_metric.items():
                    v.reset()
            
            if epoch%10==9:
                # self.best_metric = metric
                # self.best_metric_epoch = epoch + 1
                model_name = f"best_{self.args.mode}_{self.args.model}_{self.args.signature}_forcesave_{epoch}.pth"
                torch.save(self.model.state_dict(), os.path.join("/raid/monai_ckpt", self.args.mode, model_name))
                print(f"force saved model at epoch {epoch}")

            ###### inference code
            if self.args.eval or (epoch>self.val_epoch_thresh and (epoch + 1) % self.val_interval == 0):
                metric = self.eval_loop(epoch=epoch) ## contain test_loop inside (when eval metric > thresh)
                metric_values.append(metric)


                
        print(f"train completed, best_metric: {self.best_metric:.4f} at epoch: {self.best_metric_epoch}")
        if not self.args.disable_tb:
            self.writer.close()

        idistuils.finalize()

        return epoch_loss_values, metric_values
    
    """
    below provides typical implementations
    """
    def prepare_data_typical_3d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        
        from modified_monai.transforms.rand_slice_crop import (
            RandSpatialCrop
        )

        Z_location, remove_set = get_Z_location(self.image_dir, csv_path=os.path.join(self.base_dir, "Z_location.csv"))

        # import pdb;pdb.set_trace()
        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])
        filenames = list(filter(lambda x: x in set(Z_location.keys()) and x not in remove_set, filenames))

        images = [os.path.join(self.image_dir, filename) for filename in filenames]
        segs = [os.path.join(self.mask_dir, filename) for filename in filenames]
        split_index = math.ceil(len(segs) * self.train_rate)
        images_train, images_val, segs_train, segs_val = images[:split_index], images[split_index:], segs[:split_index], segs[split_index:]
        
        ## pancreas mask
        segs_pancreas = [os.path.join(self.mask_pancreas_dir, filename) for filename in filenames]
        segs_pancreas_train, segs_pancreas_val = segs_pancreas[:split_index], segs_pancreas[split_index:]
        assert len(segs_pancreas)==len(segs), (f"check mask length: {len(segs_pancreas)} vs {len(segs)}")
        
        ## support a list of seg as masks: pancreas, tumor, etc.
        segs_train_list, segs_val_list = [], []
        segs_train_list.append(segs_train)
        segs_val_list.append(segs_val[:])
        if self.args.pancreas:
            segs_train_list.append(segs_pancreas_train)
            segs_val_list.append(segs_pancreas_val[:])


        train_imtrans = Compose(
            [
                # ScaleIntensity(),
                EnsureChannelFirst(),
                # RandSpatialCrop((self.spatial_size, self.spatial_size, 64), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 2)),
                RandSpatialCrop(
                        output_size=(self.spatial_size, self.spatial_size, self.Z_size), 
                        crop_size=(self.crop_size, self.crop_size, self.Z_size),
                        slice_dict=Z_location, 
                        stride_slice=self.stride_slice,
                        num_masks=len(segs_train_list)
                    ),
            ]
        )
        train_segtrans = Compose(
            [
                EnsureChannelFirst(),
                # RandSpatialCrop((self.spatial_size, self.spatial_size, 64), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 2)),
                RandSpatialCrop(
                        output_size=(self.spatial_size, self.spatial_size, self.Z_size), 
                        crop_size=(self.crop_size, self.crop_size, self.Z_size),
                        slice_dict=Z_location, 
                        stride_slice=self.stride_slice,
                        num_masks=len(segs_train_list)
                    ),
            ]
        )
        val_imtrans = Compose(
            [
                # ScaleIntensity(), 
                EnsureChannelFirst(),
                RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=Z_location, # if idist.get_local_rank()==0 else None, 
                        stride_slice=self.stride_slice, # if idist.get_local_rank()==0 else None, 
                        num_masks=len(segs_train_list), # if idist.get_local_rank()==0 else None, 
                        skip_cropping=True,
                    ),
            ]
        )
        val_segtrans = Compose(
            [
                EnsureChannelFirst(),
                RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=Z_location, # if idist.get_local_rank()==0 else None, 
                        stride_slice=self.stride_slice, # if idist.get_local_rank()==0 else None, 
                        num_masks=len(segs_train_list), # if idist.get_local_rank()==0 else None, 
                        skip_cropping=True,
                    ),
            ]
        )

        ## if only eval, please also input whatever something for training ds.
        train_ds = ImageDataset(images_train, segs_train_list, transform=train_imtrans, seg_transform=train_imtrans)
        train_sampler = DistributedSampler(train_ds)
        # train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            prefetch_factor=4
        )
        # create a validation data loader
        val_ds = ImageDataset(images_val[:], segs_val_list, transform=val_imtrans, seg_transform=val_imtrans)
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        if self.image_test_dir is not None:
            ###### testing
            images_test = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for image_test_dir in self.image_test_dir:
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

            # from monai.transforms import RandSpatialCrop
            from modified_monai.transforms.rand_slice_crop import (
                RandSpatialCrop
            )
            test_imtrans = Compose(
                [
                    # ScaleIntensity(), 
                    EnsureChannelFirst(),
                    RandSpatialCrop(
                        output_size=(self.val_spatial_size, self.val_spatial_size, self.Z_size), 
                        crop_size=(self.val_crop_size, self.val_crop_size, self.Z_size), 
                        slice_dict=None, 
                    ),
                ]
            )
            test_ds = ImageDataset(images_test[::self.test_sample_interval], transform=test_imtrans)
            test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())


        print(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (None, None)


    def prepare_data_typical_2d(self):
        test_loader, test_ds = None, None
        negative_train_ds, negative_train_sampler, negative_train_loader = None, None, None
        negative_val_ds, negative_val_loader = None, None
        
        from monai.transforms import (
            RandSpatialCrop
        )
        reader = None if ".nii.gz" in self.file_format else PILReader

        filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.mask_dir, f"*{self.file_format}"))])


        print("train/val split according to patient id...")
        batch_names = set()
        for file in filenames:
            patient_id = file.split(".nii.gz")[0]
            batch_names.add(patient_id)

        sorted_batches = sorted(list(batch_names))
        split_index = math.ceil(len(sorted_batches) * self.train_rate)
        training_batches = set(sorted_batches[:split_index])
        test_batches = set(sorted_batches[split_index:])
        
        images_train, images_val, segs_train, segs_val = [], [], [], []
        for file in filenames:
            patient_id = file.split(".nii.gz")[0]
            if patient_id in training_batches:
                images_train.append(os.path.join(self.image_dir, file))
                segs_train.append(os.path.join(self.mask_dir, file))
            else:
                images_val.append(os.path.join(self.image_dir, file))
                segs_val.append(os.path.join(self.mask_dir, file))



        ## support a list of seg as masks: pancreas, tumor, etc.
        segs_train_list = []
        segs_train_list.append(segs_train)
        segs_val_list = []
        segs_val_list.append(segs_val)

        # images = [os.path.join(image_dir, filename) for filename in filenames]
        # segs = [os.path.join(mask_dir, filename) for filename in filenames]
        train_imtrans = Compose(
            [
                LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
                # ScaleIntensity(),
                RandSpatialCrop((self.spatial_size, self.spatial_size, 1), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            ]
        )
        train_segtrans = Compose(
            [
                LoadImage(reader=reader, image_only=True, ensure_channel_first=True),
                # ScaleIntensity(),
                RandSpatialCrop((self.spatial_size, self.spatial_size, 1), random_size=False),
                # RandRotate90(prob=0.5, spatial_axes=(0, 1)),
            ]
        )
        val_imtrans = Compose([
            LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
            # ScaleIntensity()
            ])
        val_segtrans = Compose([
            LoadImage(reader=reader,image_only=True, ensure_channel_first=True), 
            # ScaleIntensity()
            ])

        ## if only eval, please also input whatever something for training ds.
        train_ds = ArrayDataset(images_train, train_imtrans, segs_train_list, train_segtrans)
        train_sampler = DistributedSampler(train_ds)
        train_loader = DataLoader(
            train_ds, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=4, 
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            prefetch_factor=4
            )
        val_ds = ArrayDataset(images_val, val_imtrans, segs_val_list, val_segtrans)
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())
       
        if self.negative_dir is not None:
            nagative_filenames = sorted([os.path.basename(f) for f in glob(os.path.join(self.negative_dir, f"*{self.file_format}"))])
            # nagative_filenames = list(set(nagative_filenames) - set(filenames))
            # import pdb;pdb.set_trace()
            negative_train, negative_val = [], []

            for file in nagative_filenames:
                patient_id = file.split(".nii.gz")[0]
                if patient_id in test_batches:
                    negative_val.append(os.path.join(self.negative_dir, file))
                else:
                    negative_train.append(os.path.join(self.negative_dir, file))

            negative_train_ds = ArrayDataset(negative_train, train_imtrans)
            negative_train_loader = DataLoader(
                negative_train_ds, 
                batch_size=self.batch_size, 
                shuffle=True, 
                num_workers=4, 
                pin_memory=True,
                drop_last=True,
                prefetch_factor=4
                )
            negative_val_ds = ArrayDataset(negative_val, val_imtrans)
            negative_val_loader = DataLoader(negative_val_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        if self.image_test_dir is not None:
            ###### testing
            images_test = []
            if type(self.image_test_dir)==str:
                self.image_test_dir = [self.image_test_dir]

            for image_test_dir in self.image_test_dir:
                filenames_test = sorted([os.path.basename(f) for f in glob(os.path.join(image_test_dir, f"*{self.file_format}"))])
                images_test += [os.path.join(image_test_dir, filename) for filename in filenames_test]

            test_ds = ArrayDataset(images_test[::1000], val_imtrans)
            test_loader = DataLoader(test_ds, batch_size=1, num_workers=1, pin_memory=torch.cuda.is_available())

        print(f"found training/val/test {len(images_train)}/{len(images_val)}/{len(images_test)} images and training/val {len(segs_train)}/{len(segs_val)} masks. mask can be zero, so len(masks) <= len(images).")
        return (train_ds, train_sampler, train_loader), (val_ds, val_loader), (test_ds, test_loader), (negative_train_ds, negative_train_loader), (negative_val_ds, negative_val_loader)


    def plot_results_3d(self, idx, epoch, suffix="", interval=100, batch_slicing=slice(None, None, 1), rank=""):
        if self.val_print_interval is not None:
            interval = self.val_print_interval

        log_image_dir = os.path.join("/raid/monai_outputs/runs", f"{self.args.mode}{suffix}_output")
        os.makedirs(log_image_dir, exist_ok=True)

        name = os.path.join(log_image_dir, f"{epoch}_{idx}_{self.args.mode}_{self.args.model}_{self.args.signature}_{rank}.png")
        # import pdb;pdb.set_trace()
        if idx % interval == 0:
            # random_slices_idx = [np.random.randint(0,self.batch_data.inputs.shape[-1]) for _ in range(4)]
            ori_img = self.batch_data.inputs.main.as_tensor()[..., batch_slicing].permute(3, 0, 1, 2)
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=v[..., batch_slicing].permute(3, 0, 1, 2)) for v in self.batch_data],
                img_per_row=1
            )
            print('\nsaving sample: ' + name)
            images.save(name)


    def plot_results_2d(self, idx, epoch, suffix="", interval=1, batch_slicing=slice(None, None, 1), rank="", 
                        log_image_dir=None, name=None, batch_data=None):
        # if self.val_print_interval is not None:
        #     interval = self.val_print_interval
        
        ### create dir if non-exist
        if log_image_dir is None:
            log_image_dir_default = os.path.join("/raid/monai_outputs/runs", f"{self.args.mode}{suffix}_output")
            log_image_dir = log_image_dir_default
        os.makedirs(log_image_dir, exist_ok=True)

        if name is None:
            name_default = os.path.join(log_image_dir, f"{epoch}_{idx}_{self.args.mode}_{self.args.model}_{self.args.signature}_{rank}.png")
            name = os.path.join(log_image_dir, name_default)
        else:
            name = os.path.join(log_image_dir, name)

        if batch_data is None:
            batch_data = self.batch_data

        if idx % interval == 0:
            # import pdb;pdb.set_trace()
            ori_img = batch_data.inputs.main.as_tensor()[batch_slicing]
            images = stitch_images(
                postprocess(ori_img),
                *[postprocess_overlay(img=ori_img, mask=v.as_tensor()[batch_slicing]) for v in batch_data], # customized iterate over labels and outputs
                img_per_row=1
            )
            print('\nsaving sample: ' + name)
            images.save(name)

    """
    label adjustment
    """
    def pancreas_label_adjustment(self):
        pancreas_mask = self.batch_data.labels.pancreas
        ## make pancreas mask range in [0, 1]
        max_label = (pancreas_mask).max()
        min_label = (pancreas_mask).min()
        if min_label==max_label:
            max_label = 1.
        # print(max_label)
        pancreas_mask = pancreas_mask/max_label

        ## check tumor mask within pancreas mask
        tumor_mask = self.batch_data.labels.main

        intersect = torch.where((pancreas_mask>0)&(tumor_mask>0), 1., 0.).sum()
        intersect_rate = intersect/tumor_mask.sum()

        if intersect_rate<0.5:
            ## pancreas have very few interset with the marked tumor. reject the pancreas mask
            pancreas_mask = torch.zeros_like(pancreas_mask)
        
        pancreas_mask = torch.where((pancreas_mask>0)|(tumor_mask>0), 1., 0.)
        
        self.batch_data.labels.pancreas = pancreas_mask

    """
    the following provides some loss prototypes (slice-based, meaning the outputs and labels should be in B*D,C,H,W)
    """
    def predict_metadata(self, loss, info, inputs, aux_outputs, hyperparam=0.01):
        meta = aux_outputs["meta"]
        G = aux_outputs["G"]
        tumor_size = aux_outputs["size"]

        ## prepare GT
        filenames = [int(item.split("/")[-1].split("A.nii.gz")[0]) for item in inputs.meta['filename_or_obj']]
        labels_size = torch.cat([torch.tensor([self.labels_size[item]], device=self.device) for item in filenames],dim=0)[..., None]
        labels_G = torch.cat([torch.tensor([self.labels_G[item]], device=self.device) for item in filenames],dim=0).long()
        labels_meta = {}
        for key in self.meta_key_words:
            res = []
            for item in filenames:
                res.append(self.labels_diag_kw[item][key])

            labels_meta[key] = torch.cat([torch.tensor(res, device=self.device)], dim=0)[..., None]


        loss_aux = 0
        loss_size = self.l2_loss(tumor_size, labels_size)
        loss_G = self.cross_entropy(G, labels_G)
        loss_meta = 0
        for key in self.meta_key_words:
            loss_meta += self.bce_loss(meta[key], labels_meta[key])

        loss_aux += loss_meta #/len(self.meta_key_words)
        loss_aux += loss_G
        loss_aux += loss_size

        ### aggregate to total loss
        loss += hyperparam*loss_aux
        info += f",    size: {loss_size.item():.4f}, G: {loss_G.item():.4f}, meta aggregate: {loss_meta.item():.4f}"
        return loss, info
    

    def classificate_positive_negative_slices(self, loss, info, output_classification, indices_main, hyperparam=0.01):

        class_labels = indices_main[..., None].float()
        loss_class = self.class_loss(output_classification[0], class_labels)

        ### aggregate to total loss
        loss += (1 if self.args.detach_neg else hyperparam)*loss_class
        info += f",    class_loss: {loss_class.item():.4f}"
        return loss, info


    def slicewise_tumor_segment(self, loss, info, outputs_main, output_classification, classify=True, positive_only=False,
                                signature="train_loss", labels=None, hyperparam=1.):
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        if labels is not None:
            ## in case we downsample the labels
            labels_main = labels

        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        labels_main_metric = labels_main[indices_main]
        outputs_metric = outputs_main[indices_main]
        
        loss_seg = 0
        if positive_only:
            if indices_main.sum()>0:
                loss_main_seg = self.seg_loss(outputs_metric[:], labels_main_metric)
                loss_seg += hyperparam*loss_main_seg
            else:
                # import pdb;pdb.set_trace()
                loss_main_seg = self.bce_with_logit_loss(outputs_main, labels_main)
                loss_seg += hyperparam*0.2*loss_main_seg
        else:
            loss_main_seg = 0
            loss_main_seg += 0.5*self.seg_loss(outputs_main[:], labels_main)
            loss_main_seg += 0.5*self.bce_with_logit_loss(outputs_main[:], labels_main)
            loss_seg += hyperparam*loss_main_seg

        ### aggregate to total loss
        loss += loss_seg
        info += f",    {signature}: {loss_seg.item():.4f}"
        if signature=="train_loss":
            info += f",    pos_main: {indices_main.sum().item():.1f}"
        if classify:
            loss, info = self.classificate_positive_negative_slices(loss, info, output_classification, indices_main)
        return loss, info
    

    def slicewise_pancreas_segment(self, loss, info, outputs_pancreas, hyperparam=1., positive_only=False,
                                   signature="panc_loss", labels=None):
        
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        if labels is not None:
            ## in case we downsample the labels
            labels_pancreas = labels
        
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        labels_pancreas_metric = labels_pancreas[indices_pancreas]
        outputs_metric_pancreas = outputs_pancreas[indices_pancreas]

        loss_panc = 0
        if positive_only:
            if indices_pancreas.sum()>0:
                loss_panc_seg = self.seg_loss(outputs_metric_pancreas[:], labels_pancreas_metric)
                loss_panc += loss_panc_seg
            else:
                # import pdb;pdb.set_trace()
                loss_panc_seg = self.bce_with_logit_loss(outputs_pancreas, labels_pancreas)
                loss_panc += 0.2*loss_panc_seg
        else:
            loss_panc_seg = 0
            loss_panc_seg += 0.5*self.seg_loss(outputs_pancreas[:], labels_pancreas)
            loss_panc_seg += 0.5*self.bce_with_logit_loss(outputs_pancreas[:], labels_pancreas)
            loss_panc += loss_panc_seg
        
        ### aggregate to total loss
        loss += hyperparam*loss_panc
        info += f",    {signature}: {loss_panc.item():.4f}"
        if signature=="panc_loss":
            info += f",    pos_tumor: {indices_pancreas.sum().item():.1f}"
        return loss, info


    def slicewise_pancreas_not_tumor_supervision(self, loss, info, outputs_main, hyperparam=0.1):
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        indices_pancreas_not_main = torch.logical_and(indices_pancreas, torch.logical_not(indices_main))

        loss_PnT = 0
        if indices_pancreas_not_main.sum()>0:
            labels_PnT = labels_main[indices_pancreas_not_main]
            outputs_PnT = outputs_main[indices_pancreas_not_main]
            loss_PnT += self.bce_with_logit_loss(outputs_PnT[:], labels_PnT)
            info += f",    PnT_loss: {loss_PnT.item():.4f}"
        
        ### aggregate to total loss
        loss += hyperparam * loss_PnT
        info += f",    pos_PnT: {indices_pancreas_not_main.sum().item():.1f}"
        return loss, info
    

if __name__ == "__main__":
    import argparse
    # with tempfile.TemporaryDirectory() as tempdir:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default="3d",
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--pretrain",
        type=str,
        default=None,
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="default",
        required=False,
        help="Model definition",
    )
    parser.add_argument(
        "--signature",
        type=str,
        default="default",
        required=False,
        help="signature",
    )
    parser.add_argument(
        "--disable_tb",
        action="store_true",
        required=False,
        help="Force disable tensorboard for debugging",
    )
    parser.add_argument(
        "--detach_neg",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--normalized",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--pancreas",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--metadata",
        action="store_true",
        required=False,
        help="detach negative classification from seg",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        required=False,
        help="Eval Mode",
    )
    args = parser.parse_args()
    print(f"mode is {args.mode}")

    mode=args.mode
    disable_tb=args.disable_tb

    monai.config.print_config()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    # initialize the distributed training process, every GPU runs in a process
    idist.initialize(backend="nccl", init_method="env://")

    if args.mode=="2d":
        from seg_pancreas_2d import seg_pancreas_2d
        pancreas_module = seg_pancreas_2d(args=args)
        print("seg_pancreas_2d created")
    elif args.mode=="2d_sam":
        from seg_pancreas_2d_sam2 import seg_pancreas_2d_sam2
        pancreas_module = seg_pancreas_2d_sam2(args=args)
        print("seg_pancreas_2d created")
    elif args.mode=="3d":
        from seg_pancreas_3d import seg_pancreas_3d
        pancreas_module = seg_pancreas_3d(args=args)
        print("seg_pancreas_3d created")
    elif args.mode=="2p5d":
        from seg_pancreas_2p5d import seg_pancreas_2p5d
        pancreas_module = seg_pancreas_2p5d(args=args)
        print("seg_pancreas_2p5d created")
    else:
        pancreas_module = seg_pancreas_base(args=args)

    if not args.eval:
        epoch_loss_values, metric_values = pancreas_module.train_loop()
        print(f"epoch_loss_values: {epoch_loss_values}")
        print(f"metric_values: {metric_values}")
    else:
        pancreas_module.test_loop()
