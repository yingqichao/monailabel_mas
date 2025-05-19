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
        self.info = ""

    def add(self, period:str, metrices: Dict[str, float]=None, losses: Dict[str, float]=None, info=""):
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
            
        self.info = info
    

    def __str__(self):
        """
        print the metrices and losses in the format of csv
        """
        return f"{self.filename},{self.period},{self.metrices},{self.losses},INFO:{self.info}"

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
            "kuosan",
            "main_direct",
            "kuosan_direct",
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

        logger.info(f"[dce factory] got samples {result_metrices['main']['length']}. Main: {result_metrices['main']['average']}.")

        return result_metrices


    def update_metrics(self, filename: str, period: str, outputs: Dict[str, MetaTensor], 
                       labels: Dict[str, MetaTensor], losses: Dict[str, float]=None, info=""):
       
        for k, v_label in labels.items():
            if filename not in self.metrices_per_sample:
                self.metrices_per_sample[filename] = MetricSample(filename=filename, period=period)
                
            metric_sample: MetricSample = self.metrices_per_sample[filename]
            updated_metrices, updated_losses = None, None

            ### UPDATE METRIC
            if outputs[k].shape[1] != 1:
                predicted_labels = torch.argmax(outputs[k], dim=1)
            else:
                predicted_labels = torch.round(outputs[k]).int().squeeze()
            correct_predictions = (predicted_labels == v_label).int()
            num_correct = torch.sum(correct_predictions)

            ## result stored in self.metrices_per_sample
            updated_metrices = {
                k: num_correct.item(), 
                f"{k}_detail": [int(predicted_labels.item()), int(v_label.item())],
                                }

            
            ### UPDATE LOSSES
            if losses is not None:                                                                   
                updated_losses = losses
            

            metric_sample.add(period=period, metrices=updated_metrices, losses=updated_losses, info=info)
        
            logger_debug.info(f"period: {period}. updated_losses: {updated_losses}. updated_metrices: {updated_metrices}. info: {info}.")
            
    
