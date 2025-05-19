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
import pandas as pd
import torch.nn.functional as F
from options.base_args import Args
from argparse import Namespace
import csv
from utils.util import read_json_to_dict

logger: logging.Logger = seg_pancreas_argparse.logger
logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
device = seg_pancreas_argparse.device
args: Args = seg_pancreas_argparse.args
initial_args: Namespace = seg_pancreas_argparse.initial_args


class DiagnosisFactory():

    def __init__(
        self
    ) -> None:
        
        self.labels_size: dict = {}
        self.labels_G: dict = {}
        self.labels_diag_kw: dict = {}
        self.meta_key_words: dict = {}
    
    def prepare_metadata_G_zhuanyi(self):
        file_paths = {
            # "425": os.path.join(args.dataset_basedir, "datasets/origin/diag_origin.csv"),
            # "184": os.path.join(args.dataset_basedir, "datasets/184file/diag_184.csv"),
            # "207": os.path.join(args.dataset_basedir, "datasets/207file/diag_207.csv"),
            "425": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_425_metadata_true.json"),
            "184": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_184_metadata_true.json"),
            "207": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_207_metadata.json"),
            "beijing": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_beijing_metadata_updated.json"),
            "guangzhou": read_json_to_dict("/raid/datasets/nc_val_sets/metadata/nc_guangzhou_metadata_updated.json"),

        }
        file_format="nii.gz"

        labels_G, labels_zhuanyi = {}, {}
        for dataset_name, item in file_paths.items():
            # result_G, result_zhuanyi = {}, {}

            # with open(file_path, mode='r') as file:
            #     csv_reader = csv.reader(file)
                
            #     for row in csv_reader:
            #         key = row[0]+ args.phase + "." + file_format

            #         G_phase = int(row[1])-1 if row[1].strip() and "/" not in row[1] else 0

            #         G_phase = min(G_phase, 1)

            #         Z_phase = (0 if int(row["linba_bool"])==0 else 1) if row["linba_bool"].strip() and "/" not in row["linba_bool"] else 0
                    
            #         result_G[key] = G_phase
            #         result_zhuanyi[key] = Z_phase
            for row in item.values():
                key = row["original_name"]
                G_phase = row["grading"]-1 if isinstance(row["grading"], int) else 0
                G_phase = min(G_phase, 1)
                Z_phase = row["linba_bool"] if isinstance(row["linba_bool"], int) else 0
                Z_phase = min(Z_phase, 1)
                dataset = row["set"]

                ## due to that beijingold and setxiehe are merged as beijing
                ## doing a refator here
                if dataset == "beijingold" or dataset == "setxiehe":
                    dataset = "beijing"

                result_G = labels_G.setdefault(dataset, {})
                result_zhuanyi = labels_zhuanyi.setdefault(dataset, {})

                result_G[key] = G_phase
                result_zhuanyi[key] = Z_phase

            # labels_G[dataset_name] = result_G
            # labels_zhuanyi[dataset_name] = result_zhuanyi
        
        # import pdb; pdb.set_trace()
        return labels_G, labels_zhuanyi
    

    def prepare_metadata(self):
        base_dir = args.dataset_basedir
        ### first we reset all values 
        self.labels_size: dict = {}
        self.labels_G: dict = {}
        self.labels_diag_kw: dict = {}
        self.meta_key_words: dict = {}

        self.metadata_path = os.path.join(base_dir, "processed_test.csv")
        if os.path.exists(self.metadata_path):
            df = pd.read_csv(self.metadata_path, sep=',')  # Skip the second row

            labels_size, labels_G, labels_diag_kw = {}, {}, {}
            with open(os.path.join(base_dir, "key_words.txt"), "r") as f:
                res = f.readlines()
                key_words = res[0].split(",")

            for (key, size, G, labels) in zip(df.iloc[:, 1],df.iloc[:, 6],df.iloc[:, 7],df.iloc[:, 9].apply(lambda x: [int(item) for item in x.split(",")])):
                # logger.info(f"{key}, {size}, {G}, {labels}")
                try:
                    labels_size[key] = float(size)
                except ValueError as e:
                    labels_size[key] = 0.
                labels_G[key] = int(G)-1
                kw_dict = {}
                for idx, kw in enumerate(key_words):
                    kw_dict[kw] = float(labels[idx])
                labels_diag_kw[key] = kw_dict

            logger.info(f"[seg_pancreas_base.prepare_metadata] FILE FOUND: {self.metadata_path}.")

            self.labels_size = labels_size
            self.labels_G = labels_G 
            self.labels_diag_kw = labels_diag_kw 
            self.meta_key_words = key_words

            logger.info(f"[seg_pancreas_2d INIT] meta_key_words {self.meta_key_words}")
            
        else:
            logger.info(f"[seg_pancreas_base.prepare_metadata] FILE NOT FOUND: {self.metadata_path}. RETURN NOTHING.")


    """
    implementation of prediction of metadata for seg_pancreas
    """
    def predict_metadata(self, loss, info, inputs, aux_outputs, hyperparam=0.01):
        meta = aux_outputs["meta"]
        G = aux_outputs["G"]
        tumor_size = aux_outputs["size"]

        ## prepare GT
        filenames = [int(item.split("/")[-1].split("A.nii.gz")[0]) for item in inputs.meta['filename_or_obj']]
        labels_size = torch.cat([torch.tensor([self.labels_size[item]], device=device) for item in filenames],dim=0)[..., None]
        labels_G = torch.cat([torch.tensor([self.labels_G[item]], device=device) for item in filenames],dim=0).long()
        labels_meta = {}
        for key in self.meta_key_words:
            res = []
            for item in filenames:
                res.append(self.labels_diag_kw[item][key])

            labels_meta[key] = torch.cat([torch.tensor(res, device=device)], dim=0)[..., None]


        loss_aux = 0
        loss_size = self.l2_loss(tumor_size, labels_size)
        loss_G = self.cross_entropy(G, labels_G)
        loss_meta = 0
        for key in self.meta_key_words:
            loss_meta += self.bce_with_logit_loss(meta[key], labels_meta[key])
            meta[key] = torch.sigmoid(meta[key])

        loss_aux += loss_meta #/len(self.meta_key_words)
        loss_aux += loss_G
        loss_aux += loss_size

        ### aggregate to total loss
        loss += hyperparam*loss_aux
        info += f",    size: {loss_size.item():.4f}, G: {loss_G.item():.4f}, meta aggregate: {loss_meta.item():.4f}"
        return loss, info
