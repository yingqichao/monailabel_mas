import os
import random
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import math
import torch
import torch.nn as nn
from PIL import Image
import torch.nn.functional as F
# y_table = np.array(
#     [[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60,
#                                         55], [14, 13, 16, 24, 40, 57, 69, 56],
#      [14, 17, 22, 29, 51, 87, 80, 62], [18, 22, 37, 56, 68, 109, 103,
#                                         77], [24, 35, 55, 64, 81, 104, 113, 92],
#      [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]],
#     dtype=np.float32).T
#
# y_table = nn.Parameter(torch.from_numpy(y_table))
# #
# c_table = np.empty((8, 8), dtype=np.float32)
# c_table.fill(99)
# c_table[:4, :4] = np.array([[17, 18, 24, 47], [18, 21, 26, 66],
#                             [24, 26, 56, 99], [47, 66, 99, 99]]).T
# c_table = nn.Parameter(torch.from_numpy(c_table))
#
#
# def diff_round(x):
#     """ Differentiable rounding function
#     Input:
#         x(tensor)
#     Output:
#         x(tensor)
#     """
#     return torch.round(x) + (x - torch.round(x))**3
#
#
# def quality_to_factor(quality):
#     """ Calculate factor corresponding to quality
#     Input:
#         quality(float): Quality for jpeg compression
#     Output:
#         factor(float): Compression factor
#     """
#     if quality < 50:
#         quality = 5000. / quality
#     else:
#         quality = 200. - quality*2
#     return quality / 100.

import logging
from logging import Logger
from monai.data.meta_tensor import MetaTensor
from typing import Union, Tuple, List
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
    from options.three_d.three_d_448 import Args
    args = Args()
    initial_args = None



def window_adjust(inputs: list, w_width=250, w_min=-75, w_max=175):
    """
    window adjust by clamping
    """
    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue

        # inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
        # inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
        inputs[idx] = torch.clamp(inputs[idx], min=w_min, max=w_max)
        inputs[idx] = (inputs[idx]-w_min)/w_width
    
    return tuple(inputs)

def permute_2d(inputs: list, slice_limit: int=None):
    """
    permute the input from (b c h w d) to (b*d c h w)
    """
    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue
        
        b, c, orih, oriw, s = inputs[idx].shape
        if slice_limit is not None:
            begin_idx = (s-slice_limit)//2
            begin_idx = max(0, begin_idx)
            end_idx = begin_idx + slice_limit
            inputs[idx] = inputs[idx][..., begin_idx: end_idx]
            b, c, orih, oriw, s = inputs[idx].shape
        inputs[idx] = inputs[idx].permute(0, 4, 1, 2, 3).reshape(b*s, c, orih, oriw)

    return tuple(inputs)

def sloped_mask(inputs:list):
    """
    get sloped mask by aggregating k*k region and get the percent of 1's
    """

    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue

        item = torch.where(item>0.5, 1., 0.)
        b, c, h, w, d = item.shape
        item = item.permute(0, 4, 1, 2, 3).reshape(b*d, c, h, w)
        conv=F.conv2d(item, torch.ones((1,1,5,5), device=item.device),stride=1,padding=5//2)
        conv /= (5*5)
        item = item.reshape(b, d, c, h, w).permute(0, 2, 3, 4, 1)
        inputs[idx] = item

    return tuple(inputs)

def divisable_2d(inputs: list, permute=True):
    """
    make the input divisable by 32 in H and W dimension
    it is to ensure UNet doesnot get error in skip connection
    """

    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue

        b, c, orih, oriw, s = inputs[idx].shape
        
        if orih%32!=0 or oriw%32!=0:
            newh = math.ceil(orih/32)*32
            neww = math.ceil(oriw/32)*32
            h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
            w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
            h, w = newh, neww

            inputs[idx] = F.pad(inputs[idx], (0,0,w_left,w_right,h_left,h_right,0,0,0,0)) #, mode="replicate")

        if permute:
            b, c, orih, oriw, s = inputs[idx].shape
            inputs[idx] = inputs[idx].permute(0, 4, 1, 2, 3).reshape(b*s, c, orih, oriw)

    return tuple(inputs)


class Inputs():
    def __init__(self):
        self.main: MetaTensor = None
        # self.pancreas: MetaTensor = None
        self.negative: MetaTensor = None

class Outputs():
    def __init__(self):
        self.main: MetaTensor = None
        self.pancreas: MetaTensor = None
        self.main_soft: MetaTensor = None

        self.negative_main: MetaTensor = None
        self.negative_pancreas: MetaTensor = None

class Labels():
    def __init__(self):
        self.main: MetaTensor = None
        self.negative: MetaTensor = None
        self.pancreas: MetaTensor = None
        self.negative_pancreas: MetaTensor = None
        self.main_idx: MetaTensor = None
        self.negative_idx: MetaTensor = None

import pandas as pd
import ast
class Batch_data():
    """inputs, outputs, labels of model"""
    def __init__(self): #, logger_debug=None, hyperparam_negative=0.2, min_tumor_size_required=20, visualize_negative=False):
        self.image_name: str = None

        self.inputs: Inputs = Inputs()
        self.outputs: Outputs = Outputs()
        self.labels: Labels = Labels()

        self.slice_wt_pancreas = None
        self.slice_wt_main = None

        self.min_tumor_size_required = args.min_tumor_size_required
        self.hyperparam_negative = args.hyperparam_negative
        self.visualize_negative = args.visualize_negative

        out_dirs = {
            args.TEST: [
                os.path.join(args.dataset_basedir, f"datasets/184file/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
                os.path.join(args.dataset_basedir, f"datasets/207file/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
            ],
            args.TRAIN: [
                os.path.join(args.dataset_basedir, f"datasets/origin/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
            ],
            args.EVAL: [
                os.path.join(args.dataset_basedir, f"datasets/origin/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
                os.path.join(args.dataset_basedir, f"datasets/207file/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
            ]
        }
        self.key_organs = {'heart','spleen','kidney_left','kidney_right','pancreas'}
        self.filename_bbx_inten_dict = {}
        self.avg_inten_organ = {}
        self.count_inten_organ = {}
        for period in [args.TRAIN, args.EVAL, args.TEST]:
            self.filename_bbx_inten_dict[period] = {}
            self.avg_inten_organ[period] = {}
            self.count_inten_organ[period] = {}
            for organ in self.key_organs:
                self.avg_inten_organ[period][organ] = 0
                self.count_inten_organ[period][organ] = 0

            for sample_csv in out_dirs[period]:
                # avg_heart, avg_spleen, avg_pan, avg_kid_left, avg_kid_right = 0,0,0,0,0
                # num_heart, num_spleen, num_pan, num_kid_left, num_kid_right = 0,0,0,0,0
                with open(sample_csv, 'r') as file:
                    lines = file.readlines()

                    for line in lines[1:]:
                        line = line.strip()
                        comma_index = line.find(',')
                        if comma_index != -1: 
                            key = line[:comma_index].strip()
                            value = line[comma_index + 1:].strip()
                            value = eval(value)
                            self.filename_bbx_inten_dict[period][key] = value

                            for organ in self.key_organs:
                                if organ in value:
                                    self.avg_inten_organ[period][organ] += value[organ][-1]
                                    self.count_inten_organ[period][organ] += 1
                    
            for organ in self.key_organs:
                self.avg_inten_organ[period][organ] /= (self.count_inten_organ[period][organ]+1e-6)


    def __iter__(self):
        # first tumor then pancreas
        res = [self.labels.main, self.outputs.main, self.labels.pancreas, self.outputs.pancreas]
        if self.visualize_negative:
            res += [self.inputs.negative, self.labels.negative, self.outputs.negative_main, self.labels.negative_pancreas, self.outputs.negative_pancreas]
        yield from res
    
    def get_sloped_masks(self):
        res = [self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas]

        self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas = sloped_mask(res)
    
    def window_adjust(self, with_gt: str):
        ## load average spleen intensity of the sample
        is_normed = False
        if args.norm_intensity:
            for with_gt in [args.TRAIN, args.EVAL, args.TEST]:
                if self.image_name in self.filename_bbx_inten_dict[with_gt]:
                    info_dict = self.filename_bbx_inten_dict[with_gt][self.image_name]
                    
                    if 'spleen' in info_dict:
                        avg_sample: float = info_dict['spleen'][-1]
                        avg_dataset: float = self.avg_inten_organ[args.TRAIN]['spleen']
                        self.inputs.main *= (avg_dataset/avg_sample)
                        # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} spleen {avg_sample} -> {avg_dataset}")
                        is_normed = True
                        break
                    elif 'kidney_left' in info_dict:
                        avg_sample: float = info_dict['kidney_left'][-1]
                        avg_dataset: float = self.avg_inten_organ[args.TRAIN]['kidney_left']
                        self.inputs.main *= (avg_dataset/avg_sample)
                        # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} kidney_left {avg_sample} -> {avg_dataset}")
                        is_normed = True
                        break
                    elif 'kidney_right' in info_dict:
                        avg_sample: float = info_dict['kidney_right'][-1]
                        avg_dataset: float = self.avg_inten_organ[args.TRAIN]['kidney_right']
                        self.inputs.main *= (avg_dataset/avg_sample)
                        # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} kidney_right {avg_sample} -> {avg_dataset}")
                        is_normed = True
                        break
                    elif 'heart' in info_dict:
                        avg_sample: float = info_dict['heart'][-1]
                        avg_dataset: float = self.avg_inten_organ[args.TRAIN]['heart']
                        self.inputs.main *= (avg_dataset/avg_sample)
                        # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} heart {avg_sample} -> {avg_dataset}")
                        is_normed = True
                        break
                    else:
                        # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} cannot normalize for sample: {self.image_name}")
                        is_normed = True
                        break
            if not is_normed:
                pass
                # logger.info(f"[SAMPLE NORM] RANK {get_local_rank()} NOT FOUND: {self.image_name}")
        
        res = [self.inputs.main, self.inputs.negative]
        
        self.inputs.main, self.inputs.negative = window_adjust(res)
    
    def divisable_2d(self, permute=False):
        res = [self.inputs.main, self.inputs.negative]
        self.inputs.main, self.inputs.negative = divisable_2d(res, permute=permute)
        res = [self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas]
        self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas = divisable_2d(res, permute=permute)

    def permute_2d(self,slice_limit=None):
        res = [self.inputs.main, self.inputs.negative]
        self.inputs.main, self.inputs.negative = permute_2d(res,slice_limit=slice_limit)
        res = [self.outputs.main, self.outputs.pancreas]
        self.outputs.main, self.outputs.pancreas = permute_2d(res,slice_limit=slice_limit)
        res = [self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas]
        self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas = permute_2d(res,slice_limit=slice_limit)

        res = [self.outputs.negative_main, self.outputs.negative_pancreas]
        self.outputs.negative_main, self.outputs.negative_pancreas = permute_2d(res,slice_limit=slice_limit)

   
    def label_adjustments(self, 
                          label_main: MetaTensor, 
                          label_pancreas: MetaTensor,
                          ):
        """
        label adjustment do the following, please watch carefully
        - norm label_main and label_pancreas to range [0,1]
        - align the shape of label_main and label_pancreas by interpolating label_pancreas
        - add main mask to pancreas mask
        """
        ### make the mask range in [0, 1] (pancreas mask may range differently)
        if not args.enable_sdf and label_main is not None:
                
                max_label = (label_main).max()
                min_label = (label_main).min()
                if min_label==max_label:
                    max_label = 1.
                
                label_main = label_main/max_label

        if label_pancreas is not None:
            max_label = (label_pancreas).max()
            min_label = (label_pancreas).min()
            if min_label==max_label:
                max_label = 1.
            
            label_pancreas = label_pancreas/max_label

        ### reject totalsegmentator output if overlap with PNET is smaller than 0.5
        # intersect = torch.where((label_pancreas>0)&(label_main>0), 1., 0.).sum()
        # intersect_rate = intersect/label_main.sum()

        # if intersect_rate<0.5:
            ## pancreas have very few interset with the marked tumor. reject the pancreas mask
            # label_pancreas = torch.zeros_like(label_pancreas)
            
            
        ### sometimes the shape of label_pancreas and that of pnet are not identical
        if label_pancreas is not None and label_main is not None:
            _, _, hp, wp, sp = label_pancreas.shape
            _, _, ht, wt, st = label_main.shape

            if hp!=ht or wp!=wt or sp!=st:
                logger.info(f"[!!! Warning] pancreas shape different from pnet: {label_pancreas.shape} {label_main.shape}")
                label_pancreas = F.interpolate(label_pancreas, size=(ht, wt, st), mode="trilinear", align_corners=False)

        ### get weighting of the sample and adjust pancreas mask
        if label_main is not None and label_pancreas is not None:
            # intersect_rate_tumor, intersect_rate_pancreas, sum_rate_tumor, sum_rate_pancreas = calc_slicewise_intersect(label_pancreas=label_pancreas, 
            #                                                                         label_main=label_main)
            # # logger_debug.debug(f"intersect_rate_tumor: {intersect_rate_tumor}")
            # # logger_debug.debug(f"intersect_rate_pancreas: {intersect_rate_pancreas}")
            # # logger_debug.debug(f"sum_rate_tumor: {sum_rate_tumor}")
            # # logger_debug.debug(f"sum_rate_pancreas: {sum_rate_pancreas}")
            # ### normal weight
            # # slicewise_weight = torch.ones_like(intersect_rate_tumor)
            # self.slice_wt_main = 2.5*(1-intersect_rate_pancreas)*torch.ones_like(intersect_rate_tumor)
            # self.slice_wt_main = torch.where(self.slice_wt_main>2, 2*torch.ones_like(self.slice_wt_main), self.slice_wt_main)
            # self.slice_wt_main = torch.where(self.slice_wt_main<1, torch.ones_like(self.slice_wt_main), self.slice_wt_main)
            # ### tumor intersect==0, downsample
            # self.slice_wt_main = torch.where((sum_rate_tumor>self.min_tumor_size_required), self.slice_wt_main, self.hyperparam_negative*torch.ones_like(self.slice_wt_main))
            
            # # logger_debug.debug(f"slice_wt_main: {self.slice_wt_main}")
            # ### rescale back to 1 (not recommended)
            # # self.slice_wt_main = self.slice_wt_main / self.slice_wt_main.sum() * self.slice_wt_main.shape[-1]

            # self.slice_wt_pancreas = torch.ones_like(intersect_rate_tumor)
            # self.slice_wt_pancreas = torch.where((sum_rate_pancreas>self.min_tumor_size_required), self.slice_wt_pancreas, self.hyperparam_negative*torch.ones_like(self.slice_wt_pancreas))

            # # logger_debug.debug(f"slice_wt_pancreas: {self.slice_wt_pancreas}")
            # ### rescale back to 1 (not recommended)
            # # self.slice_wt_pancreas = self.slice_wt_pancreas / self.slice_wt_pancreas.sum() * self.slice_wt_pancreas.shape[-1]

            #### add tumor to pancreas
            label_main_sigmoid = torch.where(torch.sigmoid(label_main)>0.5, 1., 0.) if args.enable_sdf else label_main
            label_pancreas = torch.where((label_pancreas==0)&(label_main_sigmoid>0), label_main_sigmoid, label_pancreas)
            #### if we allow soft label for BCE and DCE?
            # label_pancreas = torch.where((label_pancreas>=0.2), 1., 0.)

        return label_main, label_pancreas


    def process(self, batch_data: list, with_gt: str):
        """
        parse the dataloader sample from list to member variables
        NOTE: this part of logic is hard to be automatic! 
        please modify it by hand every time you change dataloader!
        e.g., after changing get_negative_sample, with_slice_ids, etc.

        MAX CASE: img generates (img, neg), mask generated (mask, idx, mask_neg, neg_idx), mask_p generates (mask_p, mask_neg_p)
        """
        # if len(batch_data)==8: 
        #     self.inputs.main, self.inputs.negative, self.labels.main, self.labels.main_idx, self.labels.negative, self.labels.negative_idx, self.labels.pancreas, self.labels.negative_pancreas = batch_data
        # import pdb;pdb.set_trace()
        if with_gt!=args.TEST: 
            if with_gt==args.TRAIN and args.get_negative_sample>0:
                self.inputs.main, self.inputs.negative, self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas = batch_data
            elif len(batch_data)==3:
                self.inputs.main, self.labels.main, self.labels.pancreas = batch_data
            else:
                self.inputs.main, self.labels.pancreas = batch_data
        else:
            self.inputs.main, self.labels.pancreas = batch_data

        filename = self.inputs.main.meta["filename_or_obj"][0]
        paths = filename.split("/")
        self.image_name = paths[-1] #os.path.basename(filename)
        self.folder_name = paths[-3]
        self.phase_name = paths[-2]
        self.image_full_name = filename

        ### hard-coded dataset_name. please consider modify it
        if "origin" in self.folder_name:
            self.dataset_name = "425" 
        elif "184" in self.folder_name:
            self.dataset_name = "184"
        elif "207" in self.folder_name:
            self.dataset_name = "207"
        elif "pdac" in self.folder_name:
            self.dataset_name = "pdac"
        elif "norm" in self.folder_name:
            self.dataset_name = "normal"
        elif "beijing" in self.folder_name:
            self.dataset_name = "beijing"
        elif "guangzhou" in self.folder_name:
            self.dataset_name = "guangzhou"
        else:
            self.dataset_name = "unknown"
            logger.info(f"[!!! Warning] unknown dataset: {filename}")
        

    def consume(self, batch_data: list, with_gt: str):
        self.process(batch_data=batch_data, with_gt=with_gt)
        self.window_adjust(with_gt=with_gt)
        self.labels.main, self.labels.pancreas = self.label_adjustments(label_main=self.labels.main, label_pancreas=self.labels.pancreas)
        self.labels.negative, self.labels.negative_pancreas = self.label_adjustments(label_main=self.labels.negative, label_pancreas=self.labels.negative_pancreas)
        
        if not args.enable_sdf:
            self.get_sloped_masks()
        else:
            ## the sdf GT are in the range of [-20,20]
            ## we downsample it to [-10,10] by /2
            res = [self.labels.main, self.labels.negative]
            for idx, item in enumerate(res):
                if item is not None:
                    res[idx] = torch.clamp(item, min=-10., max=10.)
            self.labels.main, self.labels.negative = res

        # import pdb;pdb.set_trace()
        self.divisable_2d()

    def __getitem__(self, key):
        return None


def calc_slicewise_intersect(label_pancreas: MetaTensor, label_main: MetaTensor):
    intersect_rate_tumor = torch.zeros((label_pancreas.shape[-1]), device=label_pancreas.device)
    intersect_rate_pancreas = torch.zeros((label_pancreas.shape[-1]), device=label_pancreas.device)
    sum_rate_tumor = torch.zeros((label_pancreas.shape[-1]), device=label_pancreas.device)
    sum_rate_pancreas = torch.zeros((label_pancreas.shape[-1]), device=label_pancreas.device)
    for i in range(label_pancreas.shape[-1]):
        sum_rate_tumor[i] = label_main[..., i].sum()
        sum_rate_pancreas[i] = label_pancreas[..., i].sum()
        intersect = torch.where((label_pancreas[...,i]>0)&(label_main[..., i]>0), 1., 0.).sum()
        intersect_rate_tumor[i] = intersect/(label_main[..., i].sum()+1e-6)
        intersect_rate_pancreas[i] = intersect/(label_pancreas[..., i].sum()+1e-6)

    return intersect_rate_tumor, intersect_rate_pancreas, sum_rate_tumor, sum_rate_pancreas


# [keyang] original code from nnunetv2, can be found in nnunetv2/inference/sliding_window_prediction.py
# [keyang] compute the steps for sliding window
def compute_steps_for_sliding_window(image_size: Tuple[int, ...], tile_size: Tuple[int, ...], tile_step_size: float) -> \
    List[List[int]]:
    assert [i >= j for i, j in zip(image_size, tile_size)], "image size must be as large or larger than patch_size"
    assert 0 < tile_step_size <= 1, 'step_size must be larger than 0 and smaller or equal to 1'

    # our step width is patch_size*step_size at most, but can be narrower. For example if we have image size of
    # 110, patch size of 64 and step_size of 0.5, then we want to make 3 steps starting at coordinate 0, 23, 46
    target_step_sizes_in_voxels = [i * tile_step_size for i in tile_size]

    num_steps = [int(np.ceil((i - k) / j)) + 1 for i, j, k in zip(image_size, target_step_sizes_in_voxels, tile_size)]

    steps = []
    for dim in range(len(tile_size)):
        # the highest step value for this dimension is
        max_step_value = image_size[dim] - tile_size[dim]
        if num_steps[dim] > 1:
            actual_step_size = max_step_value / (num_steps[dim] - 1)
        else:
            actual_step_size = 99999999999  # does not matter because there is only one step at 0

        steps_here = [int(np.round(actual_step_size * i)) for i in range(num_steps[dim])]

        steps.append(steps_here)

    return steps

# [keyang] compute the gaussian importance map
# [keyang] referred nnunetv2/inference/sliding_window_prediction.py

def compute_gaussian(tile_size: Union[Tuple[int, ...], List[int]], sigma_scale: float = 1. / 8,
                    value_scaling_factor: float = 1, dtype=torch.float16, device=torch.device('cuda', 0)) \
    -> torch.Tensor:
    tmp = np.zeros(tile_size)
    center_coords = [i // 2 for i in tile_size]
    sigmas = [i * sigma_scale for i in tile_size]
    tmp[tuple(center_coords)] = 1
    from scipy.ndimage import gaussian_filter
    gaussian_importance_map = gaussian_filter(tmp, sigmas, 0, mode='constant', cval=0)

    gaussian_importance_map = torch.from_numpy(gaussian_importance_map)

    gaussian_importance_map /= (torch.max(gaussian_importance_map) / value_scaling_factor)
    gaussian_importance_map = gaussian_importance_map.to(device=device, dtype=dtype)
    # gaussian_importance_map cannot be 0, otherwise we may end up with nans!
    mask = gaussian_importance_map == 0
    gaussian_importance_map[mask] = torch.min(gaussian_importance_map[~mask])
    return gaussian_importance_map


import math
from sample_factory.basic_func import (
    cuda_frustrum_depthwise_conv
)
@torch.no_grad()
def get_closest_distance(self, mask: torch.Tensor, k_size: int):
    """
        get the distance of closest nonzero point using convolution
    """
    kernel = np.zeros((1,k_size,k_size),dtype=np.float32)
    for itmp in range(k_size):
        for jtmp in range(k_size):
            tmp = k_size-np.floor(np.sqrt((itmp-k_size//2)**2+(jtmp-k_size//2)**2))
            kernel[0,itmp,jtmp] = 10**(2*(tmp))
    kernel[0,k_size//2,k_size//2] = 0

    value = cuda_frustrum_depthwise_conv(frustrum=mask, kernel=kernel)[0]

    res = torch.zeros_like(mask)
    for itmp in range(1,int(math.ceil(math.sqrt(2)*(k_size//2)))):
        weigh = 10**(2*(k_size-itmp))
        req = (res==0)&(value/weigh>=1)
        # import pdb;pdb.set_trace()
        res[req] = itmp

    return res

if __name__ == "__main__":
    # batch = Batch_data()
    # Read the CSV file, treating the first row as the header
    csv_name = os.path.join(args.dataset_basedir, f"datasets/origin/{args.phase}_hrt_kid_liv_pan/location_and_intensity.txt"),
            
    df = pd.read_csv(csv_name)

    # Convert the 'bbx' column from string to dictionary
    df['bbx'] = df['bbx'].apply(ast.literal_eval)

    # Create a dictionary with 'filename' as keys and 'bbx' as values
    filename_bbx_dict = df.set_index('filename')['bbx'].to_dict()

    # Display the resulting dictionary
    print(filename_bbx_dict)
    import pdb;pdb.set_trace()
