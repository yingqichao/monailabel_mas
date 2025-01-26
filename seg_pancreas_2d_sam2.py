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

from sam2.modeling.sam2_base import SAM2Base
from sam2.utils.transforms import SAM2Transforms


class Inputs():
    def __init__(self):
        self.main: MetaTensor = None

    def reset(self):
        self.main = None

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

    def reset(self):
        self.main = None
        self.pancreas = None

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


class seg_pancreas_2d_sam2(seg_pancreas_base):

    def __init__(
        self, args
    ) -> None:
        super().__init__(args=args)

        """
        task-related variables
        """
        self.batch_data = Batch_data()
        self.spatial_size = 512 #512 or 384
        self.crop_size = 448
        self.val_spatial_size = 512 #512 or 384
        self.val_crop_size = 448
        self.batch_size = 4
        self.class_labels = None
        self.learning_rate = 5e-3
        self.stride_slice = 1
        self.test_metric_thresh = 0.5
        self.val_epoch_thresh = 50 if self.args.pretrain is None else -1
        self.test_sample_interval = 10

        self.num_epoch  = 1000
        self.num_epoch = self.num_epoch if self.args.eval is False else 1

        self.base_dir = "/raid/datasets/origin_generated_2d_slices" if self.args.normalized else "/raid/datasets/origin_generated_2d_slices"

        self.image_dir = os.path.join(self.base_dir, 'images_A')
        self.mask_dir = os.path.join(self.base_dir, 'Mask_A')
        self.negative_dir=None #'/raid/datasets/origin_negative_2d_slices/images_A'
        self.mask_pancreas_dir = "/raid/datasets/425file_normalized_organ_segmentation"
        self.file_format=".nii.gz"
        self.Z_size = 32
        self.Z_kernel = 3
        # self.roi_size = (512, 512, self.Z_size)
        self.val_print_interval = 1

        print("dir paths set")
        # self.image_test_dir='/raid/datasets/origin_normalized/images_A' ## for debugging
        self.image_test_dir=[
                '/raid/datasets/207file_generated_2d_slices/images_A'
            ]

        """
        prepare dataset and model
        """
        self.cross_entropy = nn.CrossEntropyLoss().to(self.device)
        
        # self.labels_size, self.labels_G, self.labels_diag_kw, self.meta_key_words = self.prepare_metadata()
        self.prepare_everything()


    def prepare_data(self):
        return self.prepare_data_typical_2d()
    
    def forward_image(self, input_image, point_coords=None, point_labels=None, box=None, mask_input=None, normalize_coords=None):
        with torch.enable_grad():
            ## image encoder
            backbone_out = self.model.module.forward_image(input_image)
            _, vision_feats, _, _ = self.model.module._prepare_backbone_features(backbone_out)
            # Add no_mem_embed, which is added to the lowest rest feat. map during training on videos
            if self.model.module.directly_add_no_mem_embed:
                vision_feats[-1] = vision_feats[-1] + self.model.module.no_mem_embed

            # import pdb;pdb.set_trace()
            feats = [
                feat.permute(1, 2, 0).reshape(self.batch_size, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
            ][::-1]
            self._features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        
            ## predict
            concat_points = None
            
            sparse_embeddings, dense_embeddings = self.model.module.sam_prompt_encoder(
                points=concat_points,
                boxes=None,
                masks=mask_input,
            )
            # import pdb;pdb.set_trace()

            # Predict masks
            # img_idx = -1
            multimask_output = False
            return_logits = False

            batched_mode = True
            # batched_mode = (
            #     concat_points is not None and concat_points[0].shape[0] > 1
            # )  # multi object prediction
            high_res_features = [
                feat_level
                for feat_level in self._features["high_res_feats"]
            ]
            low_res_masks, iou_predictions, _, _ = self.model.module.sam_mask_decoder(
                image_embeddings=self._features["image_embed"],
                image_pe=self.model.module.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=multimask_output,
                repeat_image=batched_mode,
                high_res_features=high_res_features,
            )

            # Upscale the masks to the original image resolution
            # import pdb;pdb.set_trace()
            b,c,h,w = input_image.shape
            self._orig_hw = (h, w)

            masks = self.sam_transforms.postprocess_masks(
                low_res_masks, self._orig_hw
            )
            # low_res_masks = torch.clamp(low_res_masks, -32.0, 32.0)
            # if not return_logits:
            #     masks = masks > self.mask_threshold

        return masks #, iou_predictions, low_res_masks
    

    def prepare_model(self, pretrain=None):
        #### we need to in most times retain the shape of b*d, c, h, w to save casting
        from sam2.build_sam import build_sam2
        # checkpoint = "sam2/checkpoints/sam2.1_hiera_large.pt"
        checkpoint = None
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        self.model: SAM2Base = build_sam2(model_cfg, checkpoint)

        self.mask_threshold=0.0
        self.max_hole_area=0.0
        self.max_sprinkle_area=0.0
        self._bb_feat_sizes = [
            # (128, 256),
            (128, 128), ## if image size is 512
            (64, 64),
            (32,32)
        ]
        self.sam_transforms: SAM2Transforms = SAM2Transforms(
            resolution=self.model.image_size,
            mask_threshold=self.mask_threshold,
            max_hole_area=self.max_hole_area,
            max_sprinkle_area=self.max_sprinkle_area,
        )
        
        # from modified_monai.nets.Unet import UNet
        # self.model = UNet(
        #     spatial_dims=2,
        #     in_channels=1,
        #     out_channels=1,
        #     channels=(16, 32, 64, 128, 256, 512),
        #     strides=(2, 2, 2, 2, 2),
        #     num_res_units=2,
        #     kernel_size=5,
        #     classification=[1],
        #     upsample_wrapper=WrapUpsample,
        #     downsample_wrapper=WrapDownsample,
        #     residual_wrapper=Wrap2p5D,
        #     batch_size=self.batch_size,
        #     detach_sub_task=self.args.detach_neg,
        #     metadata_classification=[] if not self.args.metadata else self.meta_key_words,
        #     predict_targets = {'main', 'pancreas'}
        # )

        # import pdb;pdb.set_trace()

        self.model = DistributedDataParallel(self.model.to(self.device), device_ids=[self.device], bucket_cap_mb=100, find_unused_parameters=True)
        if pretrain is not None:
            load_path = os.path.join("/raid/monai_ckpt", self.args.mode, pretrain)
            print(f"loading pretrain from: {load_path}")
            data = torch.load(load_path, map_location=f'{self.device}')
            self.model.load_state_dict(data, strict=False)

        self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate)
      
        return self.model

    def prepare_losses(self):
        loss = monai.losses.DiceLoss(sigmoid=True).to(self.device)

        return loss
    
    @torch.no_grad()
    def inference_for_validation(self):
        self.model.eval()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        val_outputs = self.forward_image(inputs) #seg.forward_image(input_tensor)
        val_outputs_main = self.post_trans(val_outputs)
        # val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")

        ## filter out zero masks (use 2d metric)
        indices_main = torch.sum(labels_main, dim=tuple(range(1, labels_main.dim())))>10 ## exceeds 10 pixels
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(1, labels_pancreas.dim())))>10 ## exceeds 10 pixels
        labels_metric = labels_main[indices_main]
        val_outputs_metric = val_outputs_main[indices_main]
        labels_metric_pancreas = labels_pancreas[indices_pancreas]
        # val_outputs_metric_pancreas = val_outputs_pancreas[indices_pancreas]
        
        # import pdb;pdb.set_trace()
        # compute metric for current iteration
        if labels_metric.sum()>0:
            self.dice_metric['main'](y_pred=val_outputs_metric[:], y=labels_metric)
        # if labels_metric_pancreas.sum()>0:
        #     self.dice_metric['pancreas'](y_pred=val_outputs_metric_pancreas[:], y=labels_metric_pancreas)

        
        self.batch_data.outputs.main = val_outputs_main
        # self.batch_data.outputs.pancreas = val_outputs_pancreas

    @torch.no_grad()
    def inference_for_testing(self):
        self.model.eval()
        inputs = self.batch_data.inputs.main
        val_outputs = self.forward_image(inputs) #sliding_window_inference(val_images, roi_size, sw_batch_size, model)
        # import pdb;pdb.set_trace()
        val_outputs_main = self.post_trans(val_outputs)
        # val_outputs_pancreas = self.post_trans(val_outputs["pancreas"])
        # output_diff = (val_outputs_main-val_outputs_pancreas).sum()
        # print(f"prediction diff: {output_diff.item()}")
        # import pdb;pdb.set_trace()

        self.batch_data.outputs.main = val_outputs_main
        # self.batch_data.outputs.pancreas = val_outputs_pancreas
    

    @torch.enable_grad()
    def inference_for_training(self, epoch):
        self.model.train()
        loss, info = 0, f""
        ## training speed debug
        start_time = time.time()

        self.optimizer.zero_grad()
        inputs, labels_main, labels_pancreas = self.batch_data.inputs.main, self.batch_data.labels.main, self.batch_data.labels.pancreas
        b, c, h, w = labels_main.shape
        # import pdb;pdb.set_trace()
        outputs = self.forward_image(inputs)
        outputs_main = outputs
        # outputs_pancreas = outputs["pancreas"]
        # outputs_classification = aux_outputs["pos_neg"]
        # lowres_predictions = aux_outputs["lowres_predictions"]
        # ## investigate diff between predictions
        # output_diff = (self.post_trans(outputs_main)-self.post_trans(outputs_pancreas)).abs().sum()/(b*c*h*w)

        end_time1 = time.time()
        self.time_dict['infer'] = end_time1-start_time

        # loss, info = 0, f"diff: {output_diff.item():.5f}"

        enable_main_losses = (self.args.pretrain is not None or epoch>=self.tumor_wait_epochs)
        ## filter out zero masks (use 2d metric)
        """
        segmenting tumor loss (containing classify pos and neg)
        """
        # import pdb;pdb.set_trace()
        if enable_main_losses:
            loss, info = self.slicewise_tumor_segment(loss, info, outputs_main, None, classify=False)
            # if lowres_predictions is not None:
            #     for idx in range(len(lowres_predictions)):
            #         _, _, htmp, wtmp = lowres_predictions[idx]["main"].shape
            #         labels_down = F.interpolate(labels_main, size=(htmp, wtmp), mode="bilinear", align_corners=False)
            #         loss, info = self.slicewise_tumor_segment(loss, info, lowres_predictions[idx]["main"], None, classify=False, 
            #                                      signature=f"main_{idx}", labels=labels_down, hyperparam=0.5)
        """
        segmenting pancreas loss (train all the time)
        """
        # if self.args.pancreas:
        #     loss, info = self.slicewise_pancreas_segment(loss, info, outputs_pancreas, hyperparam=1)
        #     if lowres_predictions is not None:
        #         for idx in range(len(lowres_predictions)):
        #             _, _, htmp, wtmp = lowres_predictions[idx]["pancreas"].shape
        #             labels_down = F.interpolate(labels_pancreas, size=(htmp, wtmp), mode="bilinear", align_corners=False)
        #             loss, info = self.slicewise_pancreas_segment(loss, info, lowres_predictions[idx]["pancreas"],
        #                                          signature=f"pan_{idx}", labels=labels_down, hyperparam=0.5)

        #     # ## positive in pancreas but negative in tumor, add this loss as supervision
        #     # loss, info = self.slicewise_pancreas_not_tumor_supervision(loss, info, outputs_pancreas)
        
        """
        metadata classification
        """
        # if self.args.metadata and enable_main_losses:
        #     loss, info = self.predict_metadata(loss, info, inputs, aux_outputs)


        # self.scaler.scale(loss).backward()
        # self.scaler.step(self.optimizer)  
        end_time2 = time.time()
        self.time_dict['getloss'] = end_time2-end_time1

        loss.backward()#retain_graph=True)
        # ###  gradient_clipping
        nn.utils.clip_grad_norm_(self.model.parameters(), 10)
        self.optimizer.step()
        # self.optimizer.zero_grad()
        # self.optimizer_aux.zero_grad()
        # loss_aux.backward()
        # self.optimizer_aux.step()
        # self.optimizer_pancreas.step()
        self.batch_data.outputs.main = outputs_main
        # self.batch_data.outputs.pancreas = outputs_pancreas

        end_time3 = time.time()
        self.time_dict['back'] = end_time3-end_time2

        return loss, info
    

    def preprocessing(self, batch_data: list):
        self.batch_data.reset()
        inputs = batch_data[0]
        (inputs,) = self.window_adjust(inputs=[inputs])
        (inputs,) = self.nii_to_2d(inputs=[inputs])
        # b1, c1, h1, w1, d1  = inputs.shape
        # self.batch_data.inputs.main = inputs.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        self.batch_data.inputs.main = inputs


    def preprocessing_with_labels(self, batch_data: list):
        start_time = time.time()

        self.batch_data.reset()
        self.batch_data.inputs.main, self.batch_data.labels.main = batch_data

        # self.pancreas_label_adjustment()

        (self.batch_data.inputs.main,) = self.window_adjust(inputs=[self.batch_data.inputs.main])
        (self.batch_data.inputs.main,self.batch_data.labels.main) = self.nii_to_2d(inputs=[self.batch_data.inputs.main, 
                                                                                           self.batch_data.labels.main])
        # b1, c1, h1, w1, d1  = self.batch_data.inputs.main.shape
        # self.batch_data.inputs.main = self.batch_data.inputs.main.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        # self.batch_data.labels.main = self.batch_data.labels.main.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        # self.batch_data.labels.pancreas = self.batch_data.labels.pancreas.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)

        end_time1 = time.time()
        self.time_dict['preprocess'] = end_time1-start_time

    
    def plot_results(self, idx, epoch, suffix="", interval=100, rank=""):
        # import pdb;pdb.set_trace()
        # if kwargs is not None and len(kwargs)>0:
        #     kwargs = {k:v[::4] for k,v in kwargs.items()}
        self.plot_results_2d(idx=idx, epoch=epoch, suffix=suffix, interval=interval, rank=rank)

if __name__ == "__main__":
    import ignite.distributed.utils as idistuils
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


    seg = seg_pancreas_2d_sam2(args=args)


    input_tensor = torch.rand((1,3,512,512)).cuda()
    seg.prepare_model()
    mask = seg.forward_image(input_tensor)

    print(mask.shape)

    idistuils.finalize()