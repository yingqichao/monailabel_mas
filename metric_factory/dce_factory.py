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
from typing import Dict, List
from modified_monai.metrics.dce import compute_iou
from metric_factory.hd_asd_jaccard import compute_3d_metrics, compute_jaccard

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args


class MetricSample:
    max_stack_len = 10

    def __init__(
            self, filename, period
    ) -> None:
        self.losses: Dict[str, List] = {}
        self.metrices: Dict[str, List] = {}
        self.period: str = period                                                                    ## train and eval
        self.filename: str = filename

    def add(self, period:str, metrices: Dict[str, float]=None, losses: Dict[str, float]=None):
        """
        add the metric and loss (optional) to the corresponding stack of the sample
        """
        if self.period is None:
            self.period = period
        else:
            assert self.period==period, f"[Metrics update error] for file {self.filename}, given {period} does not match that given during init: {self.period}!"

        if metrices is not None:
            for k, v in metrices.items():
                if k not in self.metrices.keys():
                    self.metrices[k] = []

                v_stack = self.metrices[k]
                while len(v_stack)>=self.max_stack_len:
                    v_stack.pop(0)
                v_stack.append(v)

        ## the below code for loss recording is the same as above
        if losses is not None:
            for k, v in losses.items():
                if k not in self.losses.keys():
                    self.losses[k] = []

                v_stack = self.losses[k]
                while len(v_stack)>=self.max_stack_len:
                    v_stack.pop(0)
                v_stack.append(v)
    

    def __str__(self):
        """
        print the metrices and losses in the format of csv
        """
        return f"{self.filename},{self.period},{self.metrices},{self.losses}"

    def __repr__(self):
        return self.__str__()  # Optionally, you can also use __str__ for repr


class MetricFactory():
    """
    provides averaged metric for each epoch or run, and for each sample over several epochs
    
    functions:
    update_metrics: UPDATE PER-SAMPLE METRICS according to file name and sample type ("train" or "eval")
    get_epoch_metrics: AVERAGE the last element of all samples


    variables:
    metrices_per_sample: store per-sample metrices. STRUCT: metrices_per_sample[<file name>][<metric name>]
    metrices:        store per-epoch metrices.  STRUCT: metrices[<metric name>]
    
    """

    def __init__(
            self
        ) -> None:

        self.metrices_per_sample: Dict[str, MetricSample] = {}
        self.metric_function = {
            "main",
            "hd",
            "hd95",
            "asd",
            "jaccard",
        }
        # if args.pancreas:
        #     self.metric_function["pancreas"] = DCE(include_background=True, reduction="mean", get_not_nans=False)


    def reset(self, period: List):

        self.metrices_per_sample: Dict[MetricSample] = {}


    def print_sample_kpis(self, period: str, epoch: int):

        logger_debug.info("------------------------------------")
        logger_debug.info(f"samplewise kpi for period {period} epoch {epoch}")
        logger_debug.info("filename,period,metrices,losses")


        for filename, metrice_sample in self.metrices_per_sample.items():
            metrice_sample: MetricSample
            if metrice_sample.period==period:
                logger_debug.info(f"{metrice_sample}")
        
        logger_debug.info("------------------------------------")


    def get_epoch_metrics(self, period: str):
        # import pdb;pdb.set_trace()

        result_metrices = {k: {
                                    "average": 0, 
                                    "length" : 0,
                                    "per_sample": {}
                            } for k in self.metric_function
                        }

        for filename, metrice_sample in self.metrices_per_sample.items():
            metrice_sample: MetricSample
            if metrice_sample.period==period:
                for k in self.metric_function:
                    ## get the latest metric of each samle
                    if k not in metrice_sample.metrices:
                        logger.info(f"metric_sample {filename} does not have metric named {k}!")
                    else:
                        result_metrices[k]["average"] += metrice_sample.metrices[k][-1]              ## get the last metric for calculation. the list maintains kpis for previous epochs
                        result_metrices[k]["per_sample"][filename] = metrice_sample

        for k in self.metric_function:
            result_metrices[k]["length"]  = len(result_metrices[k]["per_sample"])
            result_metrices[k]["average"] /= (result_metrices[k]["length"]+1e-6)

        logger.info(f"[dce factory] got samples {result_metrices['main']['length']}. Dice: {result_metrices['main']['average']}  HD95 {result_metrices['hd95']['average']:.4f} jac {result_metrices['jaccard']['average']:.4f} ASD {result_metrices['asd']['average']:.4f}")

        return result_metrices


    def update_metrics(self, filename: str, period: str, outputs: Dict[str, MetaTensor], 
                       labels: Dict[str, MetaTensor], labels_pancreas: MetaTensor, losses: Dict[str, float]=None, 
                       valid_inference_slices: Dict[str, slice]=None):
        """
        update metric of a sample, store it in self.metrices_per_sample
        EXAMPLE: provide the inputs as follows: filename <str>, outputs {'main': Tensor}, labels {'main': Tensor}
        e.g., 
            outputs={"main": self.batch_data.outputs.main},
            labels={"main": self.batch_data.labels.main},
        """
        for k, v_label in labels.items():
            if filename not in self.metrices_per_sample:
                    self.metrices_per_sample[filename] = MetricSample(filename=filename, period=period)
                
            metric_sample: MetricSample = self.metrices_per_sample[filename]
            updated_metrices, updated_losses = None, None

            ### UPDATE METRIC
            v_pred = outputs[k]
            valid_slices = valid_inference_slices[k]
            if valid_slices is not None:
                v_pred = v_pred[..., valid_slices]
                v_label = v_label[..., valid_slices]
                v_pancreas = labels_pancreas[..., valid_slices]

            v_label = torch.where(v_label>0.5, 1., 0.)  ## convert soft label to hard
            
            indices_main = torch.sum(v_pancreas, dim=tuple(range(v_pancreas.dim()-1)))>args.min_tumor_size_required ## exceeds 10 pixels
            v_metric = v_label[..., indices_main]
            v_pred_metric = v_pred[..., indices_main]
            
            if v_metric.sum()>0:                                                                    
                Dce, Intersect = compute_iou(y_pred=v_pred_metric, 
                                            y=v_metric, 
                                            ignore_empty=False,
                                            get_intersect=True)
                ## HD, HD95, ASD
                metrics = compute_3d_metrics(v_pred_metric, v_metric, voxelspacing=(1,1,1))
                jaccard = compute_jaccard(v_pred_metric, v_metric)
            
                ## result stored in self.metrices_per_sample
                updated_metrices = {"main": Dce.item(), 
                                    "main_intersect": Intersect.item(),
                                    "hd":  metrics['hd'].item(),
                                    "hd95":  metrics['hd95'].item(),
                                    "asd":  metrics['asd'].item(),
                                    "jaccard": jaccard.item(),
                                    }
                
                logger.info(f"RANK {get_local_rank()}: PNET: DCE {Dce.item():.4f} Intersect {Intersect.item():.4f} HD95 {metrics['hd95'].item():.4f} jac {jaccard.item():.4f} ASD {metrics['asd'].item():.4f}") 
            else:
                logger.info(f"RANK {get_local_rank()}: PNET: GET DCE ERROR please check...") 
            
            ### UPDATE LOSSES
            if losses is not None:                                                                   
                updated_losses = losses
            

            metric_sample.add(period=period, metrices=updated_metrices, losses=updated_losses)

    
