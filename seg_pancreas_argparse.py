import argparse
import deepspeed
import importlib
import os
import logging
import sys
import torch
from utils.util import get_local_rank
from argparse import Namespace

def get_class(module_name, class_name):
    module = importlib.import_module(module_name)
    return getattr(module, class_name)

def setup_logger(debug_logger=False):
    if debug_logger:
        filepath = os.path.join(os.getcwd(), 'debug.log')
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

logger, logger_debug = setup_logger(debug_logger=True)
device = torch.device(f"cuda:{get_local_rank()}")

    # Arguments were provided
parser = argparse.ArgumentParser()
parser.add_argument('--local_rank', type=int, default=-1)
parser.add_argument('--pnet_model_config', type=str, default="two_p5d.two_p5d_pe_448_eval")
parser = deepspeed.add_config_arguments(parser)
initial_args: Namespace = parser.parse_known_args()[0]
logger.info(f"initial_args: {initial_args}")

"""
update args from config yaml
"""
module_name = f"options.{initial_args.pnet_model_config}"
class_name = "Args"

ArgsClass = get_class(module_name, class_name)
args = ArgsClass()
logger.info(f"args class: {args}")

