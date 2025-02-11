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
from modified_monai.metrics.dce import DCE
import torch.nn.functional as F

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args

if args.enable_sdf:
    from modified_monai.losses.sdf_focal_loss import FocalLoss
    from modified_monai.losses.sdf_dice import DiceLoss
else:
    from modified_monai.losses.focal_loss import FocalLoss
    from modified_monai.losses.dice import DiceLoss

class LossFactory():

    def __init__(
            self
        ) -> None:

        self.loss_per_sample = {}
        self.bce_with_logit_loss = nn.BCEWithLogitsLoss()#.to(device)
        self.l2_loss = nn.MSELoss()#.to(device)
        self.l1_loss = nn.L1Loss()#.to(device)
        self.focal_loss = FocalLoss(gamma=2.0, alpha=0.8)#.to(device)
        self.focal_masked_loss = FocalLoss(gamma=2.0, alpha=0.8)#.to(device)
        self.class_loss = self.bce_with_logit_loss 
        self.seg_loss = DiceLoss(sigmoid=True)#.to(device)


    def reset(self,):
        self.loss_per_sample = {}


    def classificate_positive_negative_slices(self, 
                                              loss: torch.Tensor, 
                                              info: str, 
                                              output_classification: MetaTensor, 
                                              labels: MetaTensor, 
                                              hyperparam=0.1,
                                              slices: slice=None):
        """
        Calculate slice-wise binary classification loss (whether the slice contain pnet)

        inputs:
         - loss: previous loss aggregated
         - info: information aggregated
         - output_classification: predictions, raw digits
         - labels: label for pnet
         - labels_pancreas: label for pancreas
         - slices: range of slices to calculate loss
        
         outputs:
         - loss: updated loss
         - info: updated info

        """
        ## only perform loss calculation on center slices if needed
        if slices is not None:
            output_classification = output_classification[slices]
            labels = labels[..., slices]

        indices_main = torch.sum(labels if not args.enable_sdf else torch.sigmoid(labels), dim=tuple(range(labels.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels

        class_labels = indices_main[..., None].float()
        loss_class: torch.Tensor = self.class_loss(output_classification, class_labels)

        ### aggregate to total loss
        loss += (1 if args.detach_neg else hyperparam)*loss_class
        info += f",    class: {loss_class.item():.4f}"
        return loss, info


    def slicewise_segment(self, 
                          loss: torch.Tensor, 
                          info: str, 
                          outputs: MetaTensor, 
                          labels: MetaTensor, 
                          labels_pancreas: MetaTensor=None,
                          signature="main", 
                          hyperparam=1., 
                          loss_fn=None, 
                          slicewise_weight=None,
                          slices: slice=None, 
                          use_dice_loss: bool = True):
        """
        Calculate slice-wise seg loss based on improved focal loss, dce loss (and bce loss)

        inputs:
         - loss: previous loss aggregated
         - info: information aggregated
         - outputs: predictions, should be pre-sigmoid !!
         - labels: label for pnet
         - labels_pancreas: label for pancreas
         - signature: used for determining using what combinations of lossed
         - loss_fn: (deprecated, removed in future versions)
         - slicewise_weight: weights of each slice
         - slices: range of slices to calculate loss
        
         outputs:
         - loss: updated loss
         - info: updated info

        """
        ## only perform loss calculation on center slices if needed
        if slices is not None:
            outputs = outputs[..., slices]
            labels = labels[..., slices]
            labels_pancreas = labels_pancreas[..., slices]
            if slicewise_weight is not None:
                slicewise_weight = slicewise_weight[slices]

        slices_sum = outputs.shape[-1]
        indices_main = torch.sum(labels if not args.enable_sdf else torch.sigmoid(labels), dim=tuple(range(labels.dim()-1)))>args.min_tumor_size_required
        true_indices = torch.nonzero(indices_main, as_tuple=True)[0].tolist()
        indices_pancreas = torch.sum(labels_pancreas, dim=tuple(range(labels_pancreas.dim()-1)))>args.min_tumor_size_required
        pancreas_indices = torch.nonzero(indices_pancreas, as_tuple=True)[0].tolist()
        K = len(indices_pancreas)
        # ### ideally we want num of pos/neg slices as 1:1
        # slices_num_required = min(slices_sum, 2*max(8,K))
        # num_samples = max(0, slices_num_required - K)
        # if num_samples > 0:
        #     # Get indices where mask is False
        #     false_indices = torch.nonzero(~indices_pancreas, as_tuple=True)[0]
        #     # Randomly sample without replacement
        #     perm = torch.randperm(false_indices.size(0))
        #     sampled_false = false_indices[perm[:num_samples]].tolist()
        # else:
        #     sampled_false = []
        final_indices = pancreas_indices #+ sampled_false

        loss_seg: torch.Tensor = torch.Tensor([0]).to(outputs.device)
        loss_dice: torch.Tensor = torch.Tensor([0]).to(outputs.device)
        loss_focal: torch.Tensor = torch.Tensor([0]).to(outputs.device)
        if len(true_indices)>0:
            loss_dice = 1*self.seg_loss(input=outputs[..., true_indices], 
                                        target=labels[..., true_indices])
            loss_seg += 1*loss_dice
            info += f",    {signature}/dice: {loss_dice.item():.4f}"
        else:
            logger.info(f"RANK {get_local_rank()} ERROR in GT: {torch.sum(labels if not args.enable_sdf else torch.sigmoid(labels), dim=tuple(range(labels.dim()-1)))}")

        loss_focal = self.focal_masked_loss(input=outputs[..., final_indices], 
                                           target=labels[..., final_indices], 
                                           weight=labels_pancreas[..., final_indices])
        loss_seg += 1*loss_focal
        info += f",    {signature}/focal: {loss_focal.item():.4f}"

        # if loss_focal.item()>2:
        # import pdb;pdb.set_trace()

        loss_seg *= hyperparam

        ### aggregate to total loss
        loss += loss_seg
        
        return loss, info, (loss_dice, loss_focal)
    

    @torch.enable_grad()
    def index_l1_prediction(self, loss: torch.Tensor, info: str, outputs_idx: MetaTensor, labels_idx: torch.Tensor):
        """
        Calculate L1 loss of index prediction

        inputs:
         - loss: previous loss aggregated
         - info: information aggregated
         - outputs_idx: predictions, should be pre-sigmoid !!
         - labels: label for pnet
         - labels_idx: label for pancreas
        
         outputs:
         - loss: updated loss
         - info: updated info

        """
        outputs_idx = torch.sigmoid(outputs_idx)
        l1_loss: torch.Tensor = self.l1_loss(outputs_idx, labels_idx)
        loss += l1_loss
        info += f",    idx: {l1_loss.item():.4f}"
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


    
