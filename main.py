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

from modified_monai.dataset.image_dataset import (
    ImageDataset
)

from torch.amp import autocast, GradScaler
from modified_monai.nets.Unet import UNet
from modified_monai.metrics.dce import DCE
import deepspeed
from deepspeed import DeepSpeedEngine
import torch.nn.functional as F
from seg_pancreas import seg_pancreas_base

import argparse
# with tempfile.TemporaryDirectory() as tempdir:
import seg_pancreas
from options.base_args import Args
from argparse import Namespace
import seg_pancreas_argparse
args: Args = seg_pancreas_argparse.args

mode=args.mode
disable_tb=args.disable_tb

monai.config.print_config()
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
"""
initialize the distributed training process, every GPU runs in a process
"""
if not args.enable_deepspeed:
    idist.initialize(backend="nccl", init_method="env://")
else:
    deepspeed.init_distributed()

if args.mode=="2d":
    from seg_pancreas_2d import seg_pancreas_2d
    pancreas_module = seg_pancreas_2d()
    print("seg_pancreas_2d created")
# elif args.mode=="2d_sam":
#     from seg_pancreas_2d_sam2 import seg_pancreas_2d_sam2
#     pancreas_module = seg_pancreas_2d_sam2()
#     print("seg_pancreas_2d created")
elif args.mode=="3d":
    from seg_pancreas_3d import seg_pancreas_3d
    pancreas_module = seg_pancreas_3d()
    print("seg_pancreas_3d created")
elif args.mode=="2p5d":
    from seg_pancreas_2p5d import seg_pancreas_2p5d
    pancreas_module = seg_pancreas_2p5d()
    print("seg_pancreas_2p5d created")
elif args.mode=="2p5d_dual":
    from seg_pancreas_2p5d_dual import seg_pancreas_2p5d_dual
    pancreas_module = seg_pancreas_2p5d_dual()
    print("seg_pancreas_2p5d_dual created")
elif args.mode=="2p5d_pe":
    from seg_pancreas_2p5d_pe import seg_pancreas_2p5d_pe
    pancreas_module = seg_pancreas_2p5d_pe()
    print("seg_pancreas_2p5d_pe created")
elif args.mode=="2p5d_pe_sdf":
    from seg_pancreas_2p5d_pe_sdf import seg_pancreas_2p5d_pe
    pancreas_module = seg_pancreas_2p5d_pe()
    print("seg_pancreas_2p5d_pe_sdf created")
elif args.mode=="3d_ddpm":
    from seg_pancreas_ddpm import seg_pancreas_ddpm
    pancreas_module = seg_pancreas_ddpm()
    print("seg_pancreas_ddpm created")
elif args.mode=="metadata_class":
    from seg_pancreas_metadata_classification import seg_pancreas_metadata_classification
    pancreas_module = seg_pancreas_metadata_classification()
    print("seg_pancreas_metadata_classification created")
elif args.mode=="type_class":
    from seg_pancreas_type_classification import seg_pancreas_type_classification
    pancreas_module = seg_pancreas_type_classification()
    print("seg_pancreas_type_classification created")
else:
    raise NotImplementedError("mode not found. check config!")
    # pancreas_module = seg_pancreas_base()

if (args.task==args.TRAIN):
        ### we need to expose all bugs in the training loop
    # try:
    epoch_loss_values, metric_values = pancreas_module.train_loop()
    print(f"epoch_loss_values: {epoch_loss_values}")
    print(f"metric_values: {metric_values}")
    # except Exception as e:
    #     """
    #     emergency save model if the exception is not catched in test/eval loop
    #     """
    #     print(e)
    #     print("conducting emergency saving...")
    #     model_name = f"emergency_save.pth"
    #     log_ckpt_dir = os.path.join(pancreas_module.args.dataset_basedir, "monai_ckpt", pancreas_module.args.mode)

    #     pancreas_module.save_model(log_ckpt_dir, model_name, epoch=None)
    #     print(f"emergency saved {model_name}")
elif (args.task==args.EVAL):
    # pancreas_module.on_val_epoch_start()
    # pancreas_module.eval_loop()
    # pancreas_module.on_val_epoch_end()
    pancreas_module.visualize_all_predictions()
# else:
#     """
#     generate all prediction results on train/val/test set
#     """
#     pancreas_module.visualize_all_predictions()

# if not args.enable_deepspeed:
idistuils.finalize()