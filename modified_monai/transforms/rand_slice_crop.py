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
"""
A collection of "vanilla" transforms for crop and pad operations.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from itertools import chain
from math import ceil
from typing import Any, Dict, List
import time
import numpy as np
import torch

from monai.config import IndexSelection
from monai.config.type_definitions import NdarrayOrTensor
from monai.data.meta_obj import get_track_meta
from monai.data.meta_tensor import MetaTensor
from monai.data.utils import get_random_patch, get_valid_patch_size
from monai.transforms.croppad.functional import crop_func, pad_func
from monai.transforms.inverse import InvertibleTransform, TraceableTransform
from monai.transforms.traits import MultiSampleTrait
from monai.transforms.transform import LazyTransform, Randomizable, Transform
from monai.transforms.utils import (
    compute_divisible_spatial_size,
    generate_label_classes_crop_centers,
    generate_pos_neg_label_crop_centers,
    generate_spatial_bounding_box,
    is_positive,
    map_binary_to_indices,
    map_classes_to_indices,
    weighted_patch_samples,
)
from monai.utils import ImageMetaKey as Key
from monai.utils import (
    LazyAttr,
    Method,
    PytorchPadMode,
    TraceKeys,
    TransformBackends,
    convert_data_type,
    convert_to_tensor,
    deprecated_arg_default,
    ensure_tuple,
    ensure_tuple_rep,
    fall_back_tuple,
    look_up_option,
    pytorch_after,
)
from utils.util import OrderedYaml, get_local_rank
from monai.transforms.croppad.array import (
    Crop, CenterSpatialCrop
)
import ignite.distributed as idist
import os
import torch.nn.functional as F
from options.base_args import Args
from utils.util import OrderedYaml, get_local_rank
import seg_pancreas_argparse
from typing import List, Dict
args: Args = seg_pancreas_argparse.args
initial_args = seg_pancreas_argparse.initial_args
logger = seg_pancreas_argparse.logger
logger_debug = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device


def rescale_nifti(img: MetaTensor, new_scale: List[float], original_scale: List[float] = None, filename: str="PATH_NOT_PROVIDED"):
    """
    input shape should be B, C, H, W, S
    """
    img_size = img.shape[1:]
    ###### prepare affine
    if original_scale is None:
        affine: torch.Tensor = img.meta.get('affine', None)
        original_scale = [abs(affine[0,0].item()), abs(affine[1,1].item()), abs(affine[2,2].item())]

    if hasattr(args, "absolute_reshape") and args.absolute_reshape:
        ## convert the whole sample into shape [C, args.spatial_size, args.spatial_size, args.Z_size]
        h, w = img_size[0], img_size[1]
        if h>448 and w>448:
            img_size = [448, 448, img_size[-1]]
            begin_h, begin_w = (h-448)//2, (w-448)//2
            img = img[..., begin_h:begin_h+448, begin_w:begin_w+448, :]

        ori_shape = img_size
        new_shape = [args.spatial_size, args.spatial_size, args.Z_size]
        new_scale = [o_scale*o_shape/n_shape for o_scale, o_shape, n_shape in zip(original_scale, ori_shape, new_shape)]
        img.data = F.interpolate(img.data, size=tuple(new_shape), mode='trilinear', align_corners=False)
    
    else:
        scale_factor = [o/n for o, n in zip(original_scale, new_scale)]
        img.data = F.interpolate(img.data, scale_factor=tuple(scale_factor), mode='trilinear', align_corners=False)
        ori_shape = img_size
        new_shape = img.data.shape[-3:]

    # logger.info(f"RANK {get_local_rank()}  {filename} ori_scale: {original_scale}. new_scale: {new_scale}. ori_size: {ori_shape}. new_size: {new_shape}")


    return img


def get_roi(img: MetaTensor):
    """
    input shape should be C, H, W, S, without batch!
    """
    # import pdb; pdb.set_trace()
    if args.enable_sdf:
        img = torch.sigmoid(img)

    collapsed_mask = img[0]
    # Find the first and last indices in each dimension where the sum is >= threshold
    h_sum = collapsed_mask.sum(dim=(1, 2))
    w_sum = collapsed_mask.sum(dim=(0, 2))
    s_sum = collapsed_mask.sum(dim=(0, 1))

    thresh = 10 #args.min_tumor_size_required
    h_indices = torch.nonzero(h_sum >= thresh).squeeze()
    w_indices = torch.nonzero(w_sum >= thresh).squeeze()
    s_indices = torch.nonzero(s_sum >= thresh).squeeze()

    # Get the first and last indices for each dimension
    h_min, h_max = h_indices[0].item(), h_indices[-1].item()
    w_min, w_max = w_indices[0].item(), w_indices[-1].item()
    s_min, s_max = s_indices[0].item(), s_indices[-1].item()

    return (h_min, h_max), (w_min, w_max), (s_min, s_max)


class RandSpatialCrop(Randomizable, Crop):
    """
    Crop image with random size or specific size ROI. It can crop at a random position as center
    or at the image center. And allows to set the minimum and maximum size to limit the randomly generated ROI.

    Note: even `random_size=False`, if a dimension of the expected ROI size is larger than the input image size,
    will not crop that dimension. So the cropped result may be smaller than the expected ROI, and the cropped results
    of several images may not have exactly the same shape.

    This transform is capable of lazy execution. See the :ref:`Lazy Resampling topic<lazy_resampling>`
    for more information.

    Args:
        output_size: if `random_size` is True, it specifies the minimum crop region.
            if `random_size` is False, it specifies the expected ROI size to crop. e.g. [224, 224, 128]
            if a dimension of ROI size is larger than image size, will not crop that dimension of the image.
            If its components have non-positive values, the corresponding size of input image will be used.
            for example: if the spatial size of input data is [40, 40, 40] and `output_size=[32, 64, -1]`,
            the spatial size of output data will be [32, 40, 40].
        max_output_size: if `random_size` is True and `output_size` specifies the min crop region size, `max_output_size`
            can specify the max crop region size. if None, defaults to the input image size.
            if its components have non-positive values, the corresponding size of input image will be used.
        random_center: crop at random position as center or the image center.
        random_size: crop with random size or specific size ROI.
            if True, the actual size is sampled from `randint(output_size, max_output_size + 1)`.
        lazy: a flag to indicate whether this transform should execute lazily or not. Defaults to False.
    """

    def __init__(
        self,
        output_size: Sequence[int] | int,
        # gt_pancreas_location: dict = None,
        has_gt: bool = False,
        # max_output_size: Sequence[int] | int | None = None,
        # random_center: bool = True,
        # random_size: bool = False,
        lazy: bool = False,
        stride_slice: int = 1,
        with_slice_ids: bool = False,
        get_negative: int = 0,
        rand_rotate: bool = False,
        rand_flip: bool = False,
        rand_Z_flip: bool = False,
        visualize_all_clips: bool = False,
        rescale_niftii: bool = False,
        new_scale: List[float] = [0.7, 0.7, 1],
        downscale_2d: bool = False,
        # crop_size: Sequence[int] | int = None
    ) -> None:
        super().__init__(lazy)
        self.output_size = output_size
        self.gt_tumor_roi_loc: Dict[str, List[float]] = {}
        self.stride_slice = stride_slice
        ## if we have gt then we train and eval in RoI
        ## otherwise we evenly split slices into GPUs for eval
        self.has_gt = has_gt
        self.get_negative = get_negative # if all_clips is not None else self.output_size[-1]
        self.with_slice_ids = with_slice_ids
        self.rand_rotate = rand_rotate
        self.rand_flip = rand_flip
        self.rand_Z_flip = rand_Z_flip
        self.visualize_all_clips = visualize_all_clips
        self.rescale_niftii = rescale_niftii  
        self.state_dict: Dict[str, Dict] = {}   ## store the idx and occurence of method calling to see which call is pancreas mask 
        # self.crop_size = output_size if crop_size is None else crop_size

        self.image_name: str = None
        self.image_full_name: str = None
        self.new_scale = new_scale
        self.downscale_2d = downscale_2d

        self.image_type: str = "image"


    def pad(self, img: MetaTensor):
        """
        padding if img_size is smaller than the required unified size
        """
        img_size = img.shape[1:]
        ## pad if needed
        newh, neww = self.output_size[0], self.output_size[1]
        orih, oriw = img_size[0], img_size[1]
        if newh>orih:
            h_left, h_right = (newh-orih)//2, (newh-orih)-(newh-orih)//2
        else:
            h_left, h_right = 0, 0
        if neww>oriw:
            w_left, w_right = (neww-oriw)//2, (neww-oriw)-(neww-oriw)//2
        else:
            w_left, w_right = 0, 0
        h, w = newh, neww

        # logger.info(f"RANK {get_local_rank()} [PAD] {self.image_full_name} Size {img_size} Pad: {h_left, h_right, w_left, w_right}")
        # if w_left+w_right+h_left+h_right>0:
        #     import pdb; pdb.set_trace()
        img = F.pad(img, (0,0,w_left,w_right,h_left,h_right), mode="replicate")
        
        # ## crop (should only be available for testing since cropping should be handled with label)
        # if can_random_crop:
        #     idx_x = np.random.randint(0,max(1, img_size[0]-self.output_size[0]))
        #     idx_y = np.random.randint(0,max(1, img_size[1]-self.output_size[1]))
        #     img = img[..., 
        #         idx_x:idx_x+self.output_size[0],
        #         idx_y:idx_y+self.output_size[1],
        #         :]

        return img
    

    def do_random_Z_flip(self, img):
        """
        get rand_k
        """
        idx_info: dict = self.curr_sample_info
        if 'Z_flip' in idx_info.keys():
            ## GET
            rand_k = idx_info['Z_flip']
            is_rnd_setter = "GET"
        else:
            rand_k = np.random.random()>0.5
            ## SET
            idx_info['Z_flip'] = rand_k
            is_rnd_setter = "SET"


        if rand_k==False:
            return img
        
        out = torch.flip(img, dims=[-1]) # img[..., ::-1]

        return out

    
    def do_random_rotate(self, img: MetaTensor, key=""):
        """
        get rand_k
        """
        idx_info: dict = self.curr_sample_info
        if key in idx_info.keys() and 'rotate' in idx_info[key].keys():
            ## GET
            rand_k = idx_info[key]['rotate']
            is_rnd_setter = "GET"
        else:
            rand_k = np.random.randint(0,4)
            ## SET
            idx_info[key]['rotate'] = rand_k
            is_rnd_setter = "SET"


        if rand_k==0:
            return img
        
        from monai.transforms.spatial.array import Rotate90
        # rand_k = np.random.randint(0,4)
        xform = Rotate90(rand_k, (0, 1), lazy=None)
        out = xform(img)

        return out

    def do_random_flip(self, img: MetaTensor, key="main"):
        """
        get spatial_axis
        """
        idx_info: dict = self.curr_sample_info
        if key in idx_info.keys() and 'flip' in idx_info[key].keys():
            ## GET
            rand_k = idx_info[key]['flip']
            is_rnd_setter = "GET"
        else:
            rand_f = np.random.rand()
            if rand_f<0.25:
                rand_k = (-3, -2)
            elif rand_f<0.5:
                rand_k = (-3,)
            elif rand_f<0.75:
                rand_k = (-2,)
            else:
                rand_k = ()
            ## SET
            idx_info[key]['flip'] = rand_k
            is_rnd_setter = "SET"

        if len(rand_k)==0:
            return img
        
        from monai.transforms.spatial.array import Flip
        flipper = Flip(spatial_axis=rand_k, lazy=None)
        out = flipper(img, lazy=None)

        return out

    def get_negative_image(self, img: MetaTensor, img_list: list=[]):
        img_size = img.shape[1:] ## update
        idx_info: dict = self.curr_sample_info
        if "negative" not in idx_info.keys():
            idx_info['negative'] = {}
        """
        first, get 3d cropping according to maximum non-pancreas area
        """
        if '3d_idx' in idx_info['negative'].keys():
            ## GET
            rnd_begin = idx_info['negative']['3d_idx']
            is_rnd_setter = "GET"
        else:
            """
            get two candidates as the slices before and after the tumor slices        
            """
            rnd_begin_main = idx_info['main']['3d_idx']
            idx_tumor_start, idx_tumor_end = rnd_begin_main[-1], rnd_begin_main[-1]+self.output_size[-1]
            interval1 = idx_tumor_start-0
            interval2 = img_size[-1]-idx_tumor_end
            # valid_1, valid_2 = interval1>=self.output_size[-1], interval2>=self.output_size[-1]

            idx_start_1 = np.random.randint(0,max(1,idx_tumor_start-self.output_size[-1]))
            min_req_idx = img_size[-1]-self.output_size[-1]
            idx_start_2 = np.random.randint(min(idx_tumor_end, min_req_idx),min(idx_tumor_end+self.output_size[-1],img_size[-1]-self.output_size[-1])+1)
            throw_coin = (interval1>interval2)#np.random.random()>0.5
            # apply_1 = valid_1 and ((not valid_2) or (throw_coin))
            idx_start =  idx_start_1 if throw_coin else idx_start_2

            rnd_begin = [np.random.randint(0,max(1,img_size[0]-self.output_size[0])), np.random.randint(0,max(1,img_size[1]-self.output_size[1]))]
            rnd_begin = rnd_begin+[idx_start]

            ## SET
            idx_info['negative']['3d_idx'] = rnd_begin
            is_rnd_setter = "SET"

        img_neg = img[...,
                        rnd_begin[0]:rnd_begin[0]+min(self.output_size[0],img_size[0]),
                        rnd_begin[1]:rnd_begin[1]+min(self.output_size[1],img_size[1]),
                        rnd_begin[2]:rnd_begin[2]+self.output_size[-1]
                     ]

        """
        pad or crop at the end
        """
        img_neg = self.pad(img_neg) #, can_random_crop=True)

        # """
        # rotate
        # """
        # if self.rand_rotate:
        #     if self.has_gt:
        #         img_neg = self.do_random_rotate(img_neg, key="negative")

        # """
        # flip
        # """
        # if self.rand_flip:
        #     if self.has_gt:
        #         img_neg = self.do_random_flip(img_neg, key="negative")

        img_list.append(img_neg)

        if self.image_type=="mask" and self.with_slice_ids:     ## 0 stands for loading image, not mask
            slice_id = torch.ones((1),device=img.device)*((rnd_begin[-1])/img_size[-1])
            img_list.append(slice_id)

        return img_list
    

    def get_roi_from_gt(self, img: MetaTensor):
        ## HINT: img shape: [C, H, W, S]
        # columns = ['Mask X location', 'Mask Y location', 'Mask Z location']
        if self.image_name in self.gt_tumor_roi_loc:
            return

        (h_min, h_max), (w_min, w_max), (s_min, s_max) = get_roi(img=img)

        self.gt_tumor_roi_loc[self.image_name] = {}
        self.gt_tumor_roi_loc[self.image_name]['Mask X location'] = (h_min, h_max, (h_min+h_max)//2, h_max-h_min)
        self.gt_tumor_roi_loc[self.image_name]['Mask Y location'] = (w_min, w_max, (w_min+w_max)//2, w_max-w_min)
        self.gt_tumor_roi_loc[self.image_name]['Mask Z location'] = (s_min, s_max, (s_min+s_max)//2, s_max-s_min)
        # logger.info(f"RANK {get_local_rank()}  {self.image_full_name} GT: {self.gt_tumor_roi_loc[self.image_name]}")


    def crop_roi(self, img: MetaTensor):
        img_size = img.shape[1:] ## update
        idx_info: dict = self.gt_tumor_roi_loc[self.image_name]
        columns = ['Mask X location', 'Mask Y location', 'Mask Z location']
        rnd_begin = [0, 0, 0]
        ## for x-y, crop a random size within original shape and required roi size
        ## and then interpolate to the roi size
        bbx, bbx_cropped = [], []

        for idx in range(3):      
            """
            maximally ensure that the roi is centered in the input
            the np.random.randint part is a perturbation
            """
            idx_start, idx_end, idx_center, interval = idx_info[columns[idx]]
            bbx.append((idx_start,idx_end))
            rnd_center = np.random.randint(idx_center-self.output_size[idx]//8, 
                                           idx_center+self.output_size[idx]//8)
            
            rnd_begin[idx] = max(0, idx_center-self.output_size[idx]//2)
            
            rnd_begin[idx] = min(img_size[idx]-self.output_size[idx], rnd_begin[idx])
            rnd_begin[idx] = max(0, rnd_begin[idx])
            bbx_cropped.append((rnd_begin[idx], rnd_begin[idx]+self.output_size[idx]))

        # logger.info(f"RANK {get_local_rank()} [SET] {self.image_full_name} Size {img_size} rnd_begin: {rnd_begin} Cropped: {bbx_cropped} Bbx: {bbx}")
        return rnd_begin
    

    def do_rescale_niftii(self, img: MetaTensor): #, new_scale_min=[0.67, 0.67, 0.67], new_scale_max=[1., 1., 1.]):
        """
        get rand_k. default scale_factors=[0.75, 0.75, 1.]
        """
        ori_img_size = img.shape[1:]

        idx_info: dict = self.curr_sample_info
        if 'rescale_niftii' in idx_info.keys():
            ## GET
            new_scale = idx_info['rescale_niftii']
            is_rnd_setter = "GET"
        else:
            new_scale = self.new_scale
            # new_scale[0] = new_scale_min[0]+(new_scale_max[0]-new_scale_min[0])*np.random.rand()
            # new_scale[1] = new_scale[0]
            # new_scale[2] = new_scale_min[2]+(new_scale_max[2]-new_scale_min[2])*np.random.rand()
            ## SET
            if not self.downscale_2d:
                idx_info['rescale_niftii'] = self.new_scale 
            else:
                idx_info['rescale_niftii'] = [self.new_scale[0]*2, self.new_scale[1]*2, self.new_scale[2]]
            is_rnd_setter = "SET"
            new_scale = idx_info['rescale_niftii']

        img_size = img.shape[1:]
        affine: torch.Tensor = img.meta.get('affine', None)
        original_scale = [abs(affine[0,0].item()), abs(affine[1,1].item()), abs(affine[2,2].item())]
        img = rescale_nifti(img=img[None], new_scale=new_scale, filename=self.image_full_name)
        
        img.data = img.data[0]
        ## update meta
        affine[0,0] *= new_scale[0]/original_scale[0]
        affine[1,1] *= new_scale[1]/original_scale[1]
        affine[2,2] *= new_scale[2]/original_scale[2]
        corrected_meta = img.meta.copy()
        corrected_meta['affine'] = affine
        img.meta = corrected_meta

        new_img_size = img.shape[1:]

        # logger.info(f"RANK {get_local_rank()} [{is_rnd_setter}] {self.image_full_name} ori_size: {ori_img_size} new_img_size: {new_img_size}")

        return img


    def get_main_image(self, img: MetaTensor, img_list: list = []):
        ## [ADD] added in image_dataset
        # num_slices = self.output_size[-1]
        img_size = img.shape[1:] ## shape is actually [C, H, W, S]
        
        idx_info, is_rnd_setter = self.curr_sample_info, None
        if "main" not in idx_info.keys():
            idx_info['main'] = {}

        if not (hasattr(args, "absolute_reshape") and args.absolute_reshape):
            """
            first, get 3d cropping location 1) according to ROI if training or validation 2) else do not crop
            """
            if "3d_idx" in idx_info['main'].keys():
                ## GET
                rnd_begin = idx_info['main']['3d_idx']
                is_rnd_setter = "GET"

                # logger.info(f"RANK {get_local_rank()} [GET] {self.image_full_name} Size {img_size} rnd_begin: {rnd_begin}")
            else:
                if self.has_gt:
                    rnd_begin = self.crop_roi(img)
                else:
                    rnd_begin = [
                                    np.random.randint(0,max(1,img_size[0]-self.output_size[0])), 
                                    np.random.randint(0,max(1,img_size[1]-self.output_size[1])),
                                    -1
                                ]
                
                    rank_gpu = get_local_rank()
                    num_gpus = torch.cuda.device_count()
                    ## print slices according to gpu rank
                    rnd_begin[-1] = (img_size[-1]//num_gpus)*rank_gpu
                    rnd_begin[-1] = min(rnd_begin[-1], img_size[-1]-self.output_size[-1])

                ## SET
                idx_info['main']['3d_idx'] = rnd_begin
                is_rnd_setter = "SET"
                
            if not self.visualize_all_clips:
                img_main = img[..., 
                                rnd_begin[0]:rnd_begin[0]+self.output_size[0],
                                rnd_begin[1]:rnd_begin[1]+self.output_size[1],
                                rnd_begin[2]:rnd_begin[2]+self.output_size[2]
                                ]

                ###### provably synchronized  
                # print("----------")
                # print(img_size)
                # print(idx_info)
                # print([(rnd_begin[0], rnd_begin[0]+self.output_size[0]), (rnd_begin[1], rnd_begin[1]+self.output_size[1]), (rnd_begin[2], rnd_begin[2]+self.output_size[2])])
                # print(img.shape)
                # print(f"Cropping info: {is_rnd_setter}")
                # print("----------")

            else:
                ### NO LONGER everything unchanges. still crop for visualization (GPU mem concern)
                # img_main = img
                img_main = img[..., 
                                :, #rnd_begin[0]:rnd_begin[0]+self.output_size[0],
                                :, #rnd_begin[1]:rnd_begin[1]+self.output_size[1],
                                :
                            ]
        else:
            """
            skip cropping since the whole image is reshaped to the input size by absolute_reshape=True
            """
            img_main = img


        """
        pad or crop at the end
        """
        img_main = self.pad(img_main) #, can_random_crop=(not self.visualize_all_clips) and (is_rnd_setter==None))

        img_list.append(img_main)

        if self.image_type=="mask" and self.with_slice_ids:         ## 0 stands for loading image, not mask
            slice_id = torch.ones((1),device=img.device)*(rnd_begin[-1]/img_size[-1])
            img_list.append(slice_id)

        return img_list, idx_info, is_rnd_setter


    def __call__(self, img: MetaTensor, randomize: bool = True, lazy: bool | None = None) -> MetaTensor:  # type: ignore
        """
        Apply the transform to `img`, assuming `img` is channel-first and
        slicing doesn't apply to the channel dim.
        """
        
        self.image_full_name: str = img.meta["filename_or_obj"]
        
        self.dataset_name = self.image_full_name.split("/")[-3]
        
        skip_rescale_nifti = False
        self.image_type = "image"
        self.image_name: str = os.path.basename(self.image_full_name)
        
        self.curr_dataset_info = self.state_dict.setdefault(self.dataset_name, {})
        self.curr_sample_info = self.curr_dataset_info.setdefault(self.image_name, {})


        img_size = img.shape[1:]
        # logger.info(f"RANK {get_local_rank()} {self.image_full_name} Size {img_size}")


        ### GET IMAGE TYPE and preprocess: image or mask or organs
        if "Mask" in self.image_full_name:
            self.image_type = "mask"
            ## represents SDF pNET label
            if "SDF" in self.image_full_name:
                # logger.info(f"[Skip rescale nifti] {self.image_full_name}")
                skip_rescale_nifti = True
        elif "hrt_kid_liv_pan" in self.image_full_name:
            self.image_type = "organs"
            img = torch.where(img==7, 1., 0.)


        img_list = []

        """
        if we flip the data in Z axis for augmentation
        """
        if self.rand_Z_flip:
            img = self.do_random_Z_flip(img)

        """
        rotate
        """
        if self.rand_rotate:
            if self.has_gt:
                img = self.do_random_rotate(img, key="main")

        """
        flip
        """
        if self.rand_flip:
            if self.has_gt:
                img = self.do_random_flip(img, key="main")

        
        """
        rescale nifti and store the roi of tumor mask
        """
        if self.rescale_niftii:
            if not skip_rescale_nifti:
                img = self.do_rescale_niftii(img=img)
            if not (hasattr(args, "absolute_reshape") and args.absolute_reshape):
                self.get_roi_from_gt(img=img)

        """
        main entry for retrieving image (or mask)
        """
        try:
            img_list, idx_info, is_rnd_setter = self.get_main_image(img=img, img_list=img_list)
        except Exception as e:
            logger.error(f"Error in get_main_image {self.image_full_name}. {e}")
            raise e
        # img = F.interpolate(img[None], size=self.output_size, mode="trilinear", align_corners=False)[0]
        # print(f"{img.shape} {self.output_size} {img_size} {rnd_begin} {is_rnd_setter}")

        """
        to get negative image. only during loading image. labels skip this step.
        is_rnd_setter=="SET" is only true when loading the main image (not labels)
        """
        if self.get_negative>0:
            img_list = self.get_negative_image(img=img, img_list=img_list)
        
        return img_list
    

    def clear_status(self,):
        self.state_dict = {}
