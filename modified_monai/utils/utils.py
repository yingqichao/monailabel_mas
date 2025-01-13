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
    from options.three_d.three_d_256 import Args
    args = Args()
    initial_args = None


def window_adjust(inputs: list, w_width=250, w_min=-75, w_max=175):
    # import pdb;pdb.set_trace()
    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue

        inputs[idx] = torch.where(inputs[idx]>=w_max, w_max, inputs[idx])
        inputs[idx] = torch.where(inputs[idx]<=w_min, w_min, inputs[idx])
        inputs[idx] = (inputs[idx]-w_min)/w_width
    
    return tuple(inputs)

def permute_2d(inputs: list, slice_limit: int=None):

    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue
        
        b, c, orih, oriw, s = inputs[idx].shape
        if slice_limit is not None:
            begin_idx = (s-slice_limit)//2
            end_idx = begin_idx + slice_limit
            inputs[idx] = inputs[idx][..., begin_idx: end_idx]
            b, c, orih, oriw, s = inputs[idx].shape
        inputs[idx] = inputs[idx].permute(0, 4, 1, 2, 3).reshape(b*s, c, orih, oriw)

    return tuple(inputs)

def sloped_mask(inputs:list):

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

    for idx, item in enumerate(inputs):
        if item is None:
            inputs[idx] = None
            continue

        b, c, orih, oriw, s = inputs[idx].shape
        # print(f"{orih} {oriw}")
        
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


def copy_layer_params(module_dict: nn.ModuleDict, source_key, target_key):
    source_layer = module_dict[source_key]
    target_layer = module_dict[target_key]
    
    with torch.no_grad():
        for (source_name, source_param), (target_name, target_param) in zip(
            source_layer.named_parameters(), target_layer.named_parameters()
        ):
            if source_name == target_name:
                target_param.data.copy_(source_param.data)


def create_dir(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)


def create_mask(width, height, mask_width, mask_height, x=None, y=None):
    mask = np.zeros((height, width))
    mask_x = x if x is not None else random.randint(0, width - mask_width)
    mask_y = y if y is not None else random.randint(0, height - mask_height)
    mask[mask_y:mask_y + mask_height, mask_x:mask_x + mask_width] = 1
    return mask

def postprocess(img: torch.Tensor):
    # [0, 1] => [0, 255]
    img = img * 255.0
    img = img.permute(0, 2, 3, 1)
    return img.int()

def postprocess_overlay(img: torch.Tensor, mask: torch.Tensor):
    img = img.permute(0, 2, 3, 1).repeat(1,1,1,3)
    mask = mask.permute(0, 2, 3, 1).repeat(1,1,1,3)
    mask[..., 1].zero_()
    mask[..., 2].zero_()
    # import pdb;pdb.set_trace()
    img = torch.where(mask>0.5, 0.5*img+0.5*mask, img)

    img = img * 255.0

    return img.int()

def stitch_images(inputs, *outputs, img_per_row=2):
    gap = 5
    columns = len(outputs) + 1

    width, height = inputs[0][:, :, 0].shape
    img = Image.new('RGB', (width * img_per_row * columns + gap * (img_per_row - 1), height * int(len(inputs) / img_per_row)))
    images = [inputs, *outputs]

    for ix in range(len(inputs)):
        xoffset = int(ix % img_per_row) * width * columns + int(ix % img_per_row) * gap
        yoffset = int(ix / img_per_row) * height

        for cat in range(len(images)):
            im = np.array((images[cat][ix]).cpu()).astype(np.uint8).squeeze()
            im = Image.fromarray(im)
            img.paste(im, (xoffset + cat * width, yoffset))

    return img


def imshow(img, title=''):
    fig = plt.gcf()
    fig.canvas.set_window_title(title)
    plt.axis('off')
    plt.imshow(img, interpolation='none')
    plt.show()


def imsave(img, path):
    im = Image.fromarray(img.cpu().numpy().astype(np.uint8).squeeze())
    im.save(path)


class Progbar(object):
    """Displays a progress bar.

    Arguments:
        target: Total number of steps expected, None if unknown.
        width: Progress bar width on screen.
        verbose: Verbosity mode, 0 (silent), 1 (verbose), 2 (semi-verbose)
        stateful_metrics: Iterable of string names of metrics that
            should *not* be averaged over time. Metrics in this list
            will be displayed as-is. All others will be averaged
            by the progbar before display.
        interval: Minimum visual progress update interval (in seconds).
    """

    def __init__(self, target, width=25, verbose=1, interval=0.05,
                 stateful_metrics=None):
        self.target = target
        self.width = width
        self.verbose = verbose
        self.interval = interval
        if stateful_metrics:
            self.stateful_metrics = set(stateful_metrics)
        else:
            self.stateful_metrics = set()

        self._dynamic_display = ((hasattr(sys.stdout, 'isatty') and
                                  sys.stdout.isatty()) or
                                 'ipykernel' in sys.modules or
                                 'posix' in sys.modules)
        self._total_width = 0
        self._seen_so_far = 0
        # We use a dict + list to avoid garbage collection
        # issues found in OrderedDict
        self._values = {}
        self._values_order = []
        self._start = time.time()
        self._last_update = 0

    def update(self, current, values=None):
        """Updates the progress bar.

        Arguments:
            current: Index of current step.
            values: List of tuples:
                `(name, value_for_last_step)`.
                If `name` is in `stateful_metrics`,
                `value_for_last_step` will be displayed as-is.
                Else, an average of the metric over time will be displayed.
        """
        values = values or []
        for k, v in values:
            if k not in self._values_order:
                self._values_order.append(k)
            if k not in self.stateful_metrics:
                if k not in self._values:
                    self._values[k] = [v * (current - self._seen_so_far),
                                       current - self._seen_so_far]
                else:
                    self._values[k][0] += v * (current - self._seen_so_far)
                    self._values[k][1] += (current - self._seen_so_far)
            else:
                self._values[k] = v
        self._seen_so_far = current

        now = time.time()
        info = ' - %.0fs' % (now - self._start)
        if self.verbose == 1:
            if (now - self._last_update < self.interval and
                    self.target is not None and current < self.target):
                return

            prev_total_width = self._total_width
            if self._dynamic_display:
                sys.stdout.write('\b' * prev_total_width)
                sys.stdout.write('\r')
            else:
                sys.stdout.write('\n')

            if self.target is not None:
                numdigits = int(np.floor(np.log10(self.target))) + 1
                barstr = '%%%dd/%d [' % (numdigits, self.target)
                bar = barstr % current
                prog = float(current) / self.target
                prog_width = int(self.width * prog)
                if prog_width > 0:
                    bar += ('=' * (prog_width - 1))
                    if current < self.target:
                        bar += '>'
                    else:
                        bar += '='
                bar += ('.' * (self.width - prog_width))
                bar += ']'
            else:
                bar = '%7d/Unknown' % current

            self._total_width = len(bar)
            sys.stdout.write(bar)

            if current:
                time_per_unit = (now - self._start) / current
            else:
                time_per_unit = 0
            if self.target is not None and current < self.target:
                eta = time_per_unit * (self.target - current)
                if eta > 3600:
                    eta_format = '%d:%02d:%02d' % (eta // 3600,
                                                   (eta % 3600) // 60,
                                                   eta % 60)
                elif eta > 60:
                    eta_format = '%d:%02d' % (eta // 60, eta % 60)
                else:
                    eta_format = '%ds' % eta

                info = ' - ETA: %s' % eta_format
            else:
                if time_per_unit >= 1:
                    info += ' %.0fs/step' % time_per_unit
                elif time_per_unit >= 1e-3:
                    info += ' %.0fms/step' % (time_per_unit * 1e3)
                else:
                    info += ' %.0fus/step' % (time_per_unit * 1e6)

            for k in self._values_order:
                info += ' - %s:' % k
                if isinstance(self._values[k], list):
                    avg = np.mean(self._values[k][0] / max(1, self._values[k][1]))
                    if abs(avg) > 1e-3:
                        info += ' %.6f' % avg
                    else:
                        info += ' %.6e' % avg
                else:
                    info += ' %s' % self._values[k]

            self._total_width += len(info)
            if prev_total_width > self._total_width:
                info += (' ' * (prev_total_width - self._total_width))

            if self.target is not None and current >= self.target:
                info += '\n'

            sys.stdout.write(info)
            sys.stdout.flush()

        elif self.verbose == 2:
            if self.target is None or current >= self.target:
                for k in self._values_order:
                    info += ' - %s:' % k
                    avg = np.mean(self._values[k][0] / max(1, self._values[k][1]))
                    if avg > 1e-3:
                        info += ' %.6f' % avg
                    else:
                        info += ' %.6e' % avg
                info += '\n'

                sys.stdout.write(info)
                sys.stdout.flush()

        self._last_update = now

        return self._values

    def add(self, n, values=None):
        self.update(self._seen_so_far + n, values)


class Inputs():
    def __init__(self):
        self.main: MetaTensor = None
        # self.pancreas: MetaTensor = None
        self.negative: MetaTensor = None

class Outputs():
    def __init__(self):
        self.main: MetaTensor = None
        self.pancreas: MetaTensor = None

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

class Batch_data():
    """inputs, outputs, labels of model"""
    def __init__(self): #, logger_debug=None, hyperparam_negative=0.2, min_tumor_size_required=20, visualize_negative=False):
        self.inputs: Inputs = Inputs()
        self.outputs: Outputs = Outputs()
        self.labels: Labels = Labels()

        self.slice_wt_pancreas = None
        self.slice_wt_main = None

        self.min_tumor_size_required = args.min_tumor_size_required
        self.hyperparam_negative = args.hyperparam_negative
        self.visualize_negative = args.visualize_negative

    def __iter__(self):
        # first tumor then pancreas
        res = [self.labels.main, self.outputs.main, self.labels.pancreas, self.outputs.pancreas]
        if self.visualize_negative:
            res += [self.inputs.negative, self.labels.negative, self.outputs.negative_main, self.labels.negative_pancreas, self.outputs.negative_pancreas]
        yield from res
    
    def get_sloped_masks(self):
        res = [self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas]

        self.labels.main, self.labels.negative, self.labels.pancreas, self.labels.negative_pancreas = sloped_mask(res)
    
    def window_adjust(self):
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

    """
    label adjustment
    """
    def label_adjustments(self, label_main, label_pancreas):
        # import pdb;pdb.set_trace()
        if label_main is not None:
            ## make pancreas mask range in [0, 1]
            max_label = (label_main).max()
            min_label = (label_main).min()
            if min_label==max_label:
                max_label = 1.
            # logger.info(max_label)
            label_main = label_main/max_label
            #### if we allow soft label for BCE and DCE?
            # label_main = torch.where((label_main>=0.2), 1., 0.) 

        if label_pancreas is not None:
            ## make pancreas mask range in [0, 1]
            max_label = (label_pancreas).max()
            min_label = (label_pancreas).min()
            if min_label==max_label:
                max_label = 1.
            # logger.info(max_label)
            label_pancreas = label_pancreas/max_label

            """
            reject totalsegmentator output if overlap with PNET is smaller than 0.5
            """
            # intersect = torch.where((label_pancreas>0)&(label_main>0), 1., 0.).sum()
            # intersect_rate = intersect/label_main.sum()

            # if intersect_rate<0.5:
                ## pancreas have very few interset with the marked tumor. reject the pancreas mask
                # label_pancreas = torch.zeros_like(label_pancreas)
            
            """
            sometimes the shape of label_pancreas and that of pnet are not identical
            """
            if label_main is not None:
                _, _, hp, wp, sp = label_pancreas.shape
                _, _, ht, wt, st = label_main.shape

                if hp!=ht or wp!=wt or sp!=st:
                    print(f"[!!! Warning] pancreas shape different from pnet: {label_pancreas.shape} {label_main.shape}")
                    label_pancreas = F.interpolate(label_pancreas, size=(ht, wt, st), mode="trilinear", align_corners=False)

        """
        get weighting of the sample and adjust pancreas mask
        """
        if label_main is not None and label_pancreas is not None:
            intersect_rate_tumor, intersect_rate_pancreas, sum_rate_tumor, sum_rate_pancreas = calc_slicewise_intersect(label_pancreas=label_pancreas, 
                                                                                    label_main=label_main)
            logger_debug.debug(f"intersect_rate_tumor: {intersect_rate_tumor}")
            logger_debug.debug(f"intersect_rate_pancreas: {intersect_rate_pancreas}")
            logger_debug.debug(f"sum_rate_tumor: {sum_rate_tumor}")
            logger_debug.debug(f"sum_rate_pancreas: {sum_rate_pancreas}")
            ### normal weight
            # slicewise_weight = torch.ones_like(intersect_rate_tumor)
            self.slice_wt_main = 2.5*(1-intersect_rate_pancreas)*torch.ones_like(intersect_rate_tumor)
            self.slice_wt_main = torch.where(self.slice_wt_main>2, 2*torch.ones_like(self.slice_wt_main), self.slice_wt_main)
            self.slice_wt_main = torch.where(self.slice_wt_main<1, torch.ones_like(self.slice_wt_main), self.slice_wt_main)
            ### tumor intersect==0, downsample
            self.slice_wt_main = torch.where((sum_rate_tumor>self.min_tumor_size_required), self.slice_wt_main, self.hyperparam_negative*torch.ones_like(self.slice_wt_main))
            
            logger_debug.debug(f"slice_wt_main: {self.slice_wt_main}")
            ### rescale back to 1 (not recommended)
            # self.slice_wt_main = self.slice_wt_main / self.slice_wt_main.sum() * self.slice_wt_main.shape[-1]

            self.slice_wt_pancreas = torch.ones_like(intersect_rate_tumor)
            self.slice_wt_pancreas = torch.where((sum_rate_pancreas>self.min_tumor_size_required), self.slice_wt_pancreas, self.hyperparam_negative*torch.ones_like(self.slice_wt_pancreas))

            logger_debug.debug(f"slice_wt_pancreas: {self.slice_wt_pancreas}")
            ### rescale back to 1 (not recommended)
            # self.slice_wt_pancreas = self.slice_wt_pancreas / self.slice_wt_pancreas.sum() * self.slice_wt_pancreas.shape[-1]

            #### add tumor to pancreas
            label_pancreas = torch.where((label_pancreas==0)&(label_main>0), label_main, label_pancreas)
            #### if we allow soft label for BCE and DCE?
            # label_pancreas = torch.where((label_pancreas>=0.2), 1., 0.)

        return label_main, label_pancreas


    def process(self, batch_data: list, with_gt: bool):
        """
        this part of logic is hard to be automatic! 
        please modify it by hand every time you change dataloader!
        e.g., after changing get_negative_sample, with_slice_ids, etc.
        """
        # if len(batch_data)==8: # img generates (img, neg), mask generated (mask, idx, mask_neg, neg_idx), mask_p generates (mask_p, mask_neg_p)
        #     self.inputs.main, self.inputs.negative, self.labels.main, self.labels.main_idx, self.labels.negative, self.labels.negative_idx, self.labels.pancreas, self.labels.negative_pancreas = batch_data
        # import pdb;pdb.set_trace()
        if with_gt: # img generates (img, neg), mask generated (mask, idx, mask_neg, neg_idx), mask_p generates (mask_p, mask_neg_p)
            self.inputs.main, self.labels.main, self.labels.pancreas = batch_data
        else:
            self.inputs.main, self.labels.pancreas = batch_data
        

    def consume(self, batch_data: list, with_gt: bool):
        self.process(batch_data=batch_data, with_gt=with_gt)
        self.window_adjust()
        self.labels.main, self.labels.pancreas = self.label_adjustments(label_main=self.labels.main, label_pancreas=self.labels.pancreas)
        self.labels.negative, self.labels.negative_pancreas = self.label_adjustments(label_main=self.labels.negative, label_pancreas=self.labels.negative_pancreas)
        self.get_sloped_masks()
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
from modified_monai.utils.basic_func import (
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
