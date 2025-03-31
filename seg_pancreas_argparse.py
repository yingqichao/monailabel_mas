import argparse
import deepspeed
import importlib
import os
import logging
import sys
import torch
from utils.util import get_local_rank
from argparse import Namespace
from options.base_args import Args

device = torch.device(f"cuda:{get_local_rank()}")

def get_class(module_name, class_name):
    module = importlib.import_module(module_name)
    return getattr(module, class_name)

def setup_logger(debug_logger=False, args: Args=None):
    if args is not None:
        logger_debug_filename = f"{args.mode}_{args.signature}_{get_local_rank()}.log"
    else:
        logger_debug_filename = f"debug_{get_local_rank()}.log"
    if debug_logger:
        filepath = os.path.join(os.getcwd(), logger_debug_filename)
    else:
        filepath = '/dev/null'
    # Create formatters
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Console logger setup
    logger_main = logging.getLogger('main')
    logger_main.setLevel(logging.INFO)
    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(console_formatter)
    logger_main.addHandler(console_handler)
    logger_main.propagate = False

    # File logger setup
    logger_debug = logging.getLogger('debug')
    logger_debug.setLevel(logging.DEBUG)
    file_handler = logging.FileHandler(filepath, mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False

    return logger_main, logger_debug


    # Arguments were provided
parser = argparse.ArgumentParser()
parser = deepspeed.add_config_arguments(parser)
parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--pnet_model_config', type=str, default="two_p5d.two_p5d_pe_sdf_eval")
parser.add_argument('--pnet_model_task', type=str, default="train")
# parser.add_argument('--logger_debug', type=str, default="debug.log")

"""
NOTE:  here initial_agrs would give 'deepspeed=False', 
It does not imply that DeepSpeed isn’t activated. 
Instead, the DeepSpeed launcher sets up the environment 
and passes the configuration via other arguments—most notably through the presence of a valid 
'deepspeed_config' so DeepSpeed is in fact in use despite the boolean flag remaining at its default value.
"""
initial_args: Namespace = parser.parse_known_args()[0]

"""
update args from config yaml
"""
module_name = f"options.{initial_args.pnet_model_config}"
class_name = "Args"

ArgsClass = get_class(module_name, class_name)
args = ArgsClass()

args.task = initial_args.pnet_model_task

logger, logger_debug = setup_logger(debug_logger=True, args=args)
logger.info(f"initial_args: {initial_args}")
logger.info(f"args class: {args}")

