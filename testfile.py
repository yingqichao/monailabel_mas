# Copyright (c) 2021-2024 NVIDIA CORPORATION.  All rights reserved.

"""Trainer."""

import contextlib
import functools
import inspect
import logging
from typing import Any, Callable, List, Literal, Mapping, Optional, Tuple, Union

import torch
from torch.cuda.amp import autocast, GradScaler
from torch.distributed import fsdp
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import fp16_compress_hook
from torch.distributed.fsdp import sharded_grad_scaler

from auto.torch import sample
from auto.torch.data import round_robin_dataloader
from auto.torch.metrics import metric as metrics_sdk, metric_entry as metric_entry_sdk
import auto.torch.nn.modules.model_ema as model_ema
from auto.torch.structure import apply_to_structure
from auto.torch.train.callbacks import Callback, CallbackList, ConsoleLogger
from auto.torch.train.checkpoint import (
    Checkpoint,
    CheckpointKeys,
    FSDPOptimizerCheckpointable,
)
#### YING import some modules to use multiprocessing
from auto.torch.train.distributed import all_reduce_mean
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading
from threading import Thread
import queue
import multiprocessing
from multiprocessing import Pool
from logging.handlers import QueueHandler, QueueListener
import time
from concurrent import futures
from auto.torch.train import (summarizer_pb2, summarizer_pb2_grpc)
import pickle
import grpc
import numpy as np
# import pathos
logger = logging.getLogger("auto.torch.train.trainer")

instance_state = {}
global_callbacks = None


def get_random_port():
    timestamp = time.time()
    random_number = 20000 + int(timestamp * 1000000) % 36384 
    return random_number

PORT_GRPC = get_random_port()
logger.info(f"[GRPC log perf] using PORT_GRPC: {PORT_GRPC}")
PORTS_GRPC = [PORT_GRPC, PORT_GRPC+1, PORT_GRPC+2] #, PORT_GRPC+3, PORT_GRPC+4]
device_in_batch: list = [] #torch.device = torch.device('cpu')

##### used in multiprocess
def _configure_worker_logger(queue):
    """Create worker-specific logger"""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(QueueHandler(queue))
    return logger

##### used in multiprocess
def _init_worker(log_queue):
    """Worker initializer that recreates instance state"""
    global instance_state
    instance_state = {
        # 'shared_data': shared_data,
        'logger': _configure_worker_logger(log_queue)
    }

##### used in multiprocess
def setup_logger(queue):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(QueueHandler(queue))
    return logger

import sys
##### used in multiprocess
def logger_process(queue):
    """Central logging handler process"""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    while True:
        try:
            record = queue.get()
            if record is None:  # Termination sentinel
                break
            logger = logging.getLogger(record.name)
            logger.handle(record)
        except Exception:
            import traceback
            print("Logger Process Error:", file=sys.stderr)
            traceback.print_exc()

# --------------- Callback Code ---------------
def _callback_in_each_step(batch, predictions, total_steps, callbacks, global_step, device=None):
    # global instance_state
    # if 'logger' in instance_state:
    #     logger = instance_state['logger']
    logger = logging.getLogger()
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)

    if device is not None:
        ## that means the method is called from grpc. we load numpy back to tensor on device
        global device_in_batch
        device_in_batch = device
        batch = convert_arrays_to_tensors_inplace(obj=batch)
        predictions = convert_arrays_to_tensors_inplace(obj=predictions)


    try:
        inputs, targets, labels, metadata, sample_weights = sample.parse_batch(batch)

        ckpt_time = time.time()
        with torch._dynamo.disable():      
            # import pdb;pdb.set_trace()                                                                                      #### YING temp comment out dynamo
            logger.warning(f"       [LOG PERF] time for torch._dynamo.disable: {(time.time()-ckpt_time):.6f} seconds.")                                  ### very very little time
            ckpt_time = time.time()                               ### very very little time
            logger.warning(f"               [LOG PERF] timestamp calling all callbacks: {(ckpt_time):.6f}") 
            callbacks(
                global_step=global_step,
                inputs=inputs,
                predictions=predictions,
                total_steps=total_steps,
                metadata=metadata,
                sample_weights=sample_weights,
                targets=targets,
                labels=labels,
                local_batch_metrics=[{}],
            )
            ckpt_end_time = time.time()
            logger.warning(f"       [LOG PERF] callbacks with torch._dynamo.disable???: {(ckpt_end_time-ckpt_time):.6f} seconds.")                                
            logger.warning(f"               [LOG PERF] timestamp after all callbacks: {(ckpt_end_time):.6f}") 
            ckpt_time = time.time()

        # return predictions, metadata
    
    except Exception as e:
        logger.error(f"Processing failed: {str(e)} {callbacks}", exc_info=True)
        raise  # Re-raise to propagate error
# --------------- Callback Code End ---------------

# from auto.torch.train import (
#     callbacks as maglev_torch_callbacks,
# )
# from dlav.autonet_v2.sdk.train import callbacks as anv2_sdk_train_callbacks

# --------------- Server Code ---------------
MAX_MESSAGE_LENGTH = 512 * 1024 * 1024 ## denotes 512MB for max message

class ImageSummarizerServicer(summarizer_pb2_grpc.ImageSummarizerServicer):
    def __init__(self):
        # Process pool for CPU work
        global global_callbacks
        self.callbacks = global_callbacks
        self.executor = ThreadPoolExecutor(max_workers=10) 
        self.futures = []
        self.final_step = None
        self.lock = threading.Lock()
        self.shutdown_event = threading.Event()
        self.current_step = 0
        self.num_steps = 1000

    def Summarize(self, request, context):
        try:
            # Deserialize pickled data
            print(f"start pickle.loads......")
            batch = pickle.loads(request.batch)
            predictions = pickle.loads(request.predictions)
            total_steps = request.num_steps
            self.num_steps = total_steps
            callbacks = self.callbacks
            # callbacks = pickle.loads(request.callback_list)
            global_step = request.global_step
            current_step = request.current_step
            self.current_step = current_step
            device = pickle.loads(request.device)
            print(f"pickle ends")

            # import pdb;pdb.set_trace()
            # Submit task and track future
            future = self.executor.submit(
                _callback_in_each_step,
                batch, predictions, total_steps, callbacks, global_step, device
            )
                
            
            with self.lock:
                self.futures.append(future)
                future.add_done_callback(self._check_shutdown_condition)
                # Track final step condition
                if self.current_step+len(PORTS_GRPC) >= self.num_steps:  # does not exist the next request for this server
                    self.final_step = request.num_steps
                    logging.info(f"Final request received at step {request.current_step}")
            
            return summarizer_pb2.SummaryResponse(
                success=True,
                message=f"Task {request.current_step} queued"
            )
        except Exception as e:
            return summarizer_pb2.SummaryResponse(
                success=False,
                message=f"Error: {str(e)}"
            )

    # def _process_batch(self, batch, predictions, steps, callbacks, global_step):
    #     # Your processing logic here
    #     print(f"Received predictions type: {type(predictions)}")
    #     print(f"Callbacks contains: {[type(cb) for cb in callbacks]}")
    #     return "Success"

    def _check_shutdown_condition(self, _):
        with self.lock:
            # Check if all tasks completed after final request
            if self.final_step is not None:
                logging.info("I assume that there is no subsequent request for me, but i have to wait for all tasks to finish...")
                completed = all(f.done() for f in self.futures)
                if completed and self.current_step+len(PORTS_GRPC) >= self.num_steps:
                    logging.info("All tasks completed, initiating shutdown")
                    self.shutdown_event.set()

    def await_completion(self):
        """Block until all tasks finish and shutdown executor"""
        if self.final_step is not None:
            logging.info("Waiting for remaining tasks...")
            for future in self.futures:
                future.result()
            self.executor.shutdown(wait=True)
            logging.info("All tasks completed")


def run_server(port=50001):
    # Configure logging
    servers = []

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler()]  # ← Critical for terminal output
    )
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=[('grpc.max_receive_message_length', 512 * 1024 * 1024)]
    )
    service = ImageSummarizerServicer()
    summarizer_pb2_grpc.add_ImageSummarizerServicer_to_server(service, server)
    
    server.add_insecure_port(f'[::]:{port}')
    server.start()
    logging.info(f"Server started on port {port}")

    try:
        
        while not service.shutdown_event.is_set():
            service.shutdown_event.wait(0.5)  # Check every 500ms
    finally:
        service.await_completion()
        server.stop(5)  # 5 second grace period
        logging.info("Server shutdown complete")

# --------------- Server Code End ---------------
def convert_tensors_to_numpy_inplace(obj):
    """Recursively converts all torch.Tensors in the object to numpy arrays in-place.
    
    Handles:
    - Direct tensors
    - Lists, tuples, and dictionaries containing tensors
    - Class instances with tensor attributes
    - Nested combinations of the above
    
    Args:
        obj: The object to convert (modified in-place)
        
    Returns:
        The modified object with tensors converted to numpy arrays
    """
    global device_in_batch
    if isinstance(obj, np.ndarray):
        # logger.warning(f"contain np.ndarray !!!!")
        device_in_batch.append(-2) ## -2 represents numpy
    
    elif isinstance(obj, torch.Tensor):
        # Convert tensor to numpy array
        if obj.device != torch.device('cpu'):
            # device_in_batch = obj.device
            device_in_batch.append(obj.device.index)
            # logger.warning(f"contain GPU tensor !!!! {obj.device}")
        else:
            device_in_batch.append(-1) ## -1 represents cpu
            # logger.warning(f"contain CPU tensor !!!! {obj.device}")
        # logger.info(f"detach().cpu().numpy() !!!! {obj.device}")
        return obj.detach().cpu().numpy()
    
    # Handle NamedTuples (which don't have __dict__)
    elif isinstance(obj, tuple) and hasattr(obj, '_fields'):
        # Convert to dictionary of converted values
        converted = {
            field: convert_tensors_to_numpy_inplace(getattr(obj, field))
            for field in obj._fields
        }
        # Create new instance of the same NamedTuple type
        return type(obj)(**converted)
        
    elif isinstance(obj, list):
        # logger.info("list detected !!!!")
        for i in range(len(obj)):
            obj[i] = convert_tensors_to_numpy_inplace(obj[i])
        return obj
            
    elif isinstance(obj, dict):
        # logger.info("dict detected !!!!")
        for k in obj:
            obj[k] = convert_tensors_to_numpy_inplace(obj[k])
        return obj
    
    elif isinstance(obj, tuple):
        # Convert tuples to lists for in-place modification
        # (or return new tuple if immutability is required)
        as_list = list(obj)
        for i in range(len(as_list)):
            as_list[i] = convert_tensors_to_numpy_inplace(as_list[i])
        return tuple(as_list)
            
    elif hasattr(obj, '__dict__'):
        # logger.info("class detected !!!!")
        # Handle class instances by modifying their attributes
        for attr_name in vars(obj):
            attr_value = getattr(obj, attr_name)
            converted = convert_tensors_to_numpy_inplace(attr_value)
            setattr(obj, attr_name, converted)
        return obj
            
    # Return unchanged for other types (None, primitives, etc.)
    return obj


def convert_arrays_to_tensors_inplace(obj):
    """Recursively converts all numpy arrays in the object to torch tensors in-place.
    
    Handles:
    - Direct numpy arrays
    - Existing torch tensors (moved to device)
    - Lists, tuples, and dictionaries
    - Class instances with array/tensor attributes
    - Nested combinations of the above
    
    Args:
        obj: The object to convert (modified in-place)
        device: Target device for tensors (e.g., 'cuda:0' or torch.device('cpu'))

    NOTE: torch.device instances can be safely pickled/unpickled if PyTorch is installed on both ends.
        
    Returns:
        The modified object with arrays converted to tensors
    """
    global device_in_batch
    # Handle tensors and arrays
    if isinstance(obj, np.ndarray):
        # Convert numpy array to tensor on target device
        a = device_in_batch.pop(0)
        if a == -2:
            pass
        elif a == -1:
            device = torch.device('cpu')
            return torch.from_numpy(obj).to(device)
        else:  # a >= 0
            device = torch.device(f'cuda:{a}')
            return torch.from_numpy(obj).to(device)
        
    elif isinstance(obj, torch.Tensor):
        # Move existing tensors to target device
        a = device_in_batch.pop(0)
        if a == -2:
            raise NotImplementedError("trying to convert a tensor to numpy is an error")
        elif a == -1:
            device = torch.device('cpu')
            return obj.to(device)
        else:  # a >= 0
            device = torch.device(f'cuda:{a}')
            return obj.to(device)
    
    elif isinstance(obj, tuple) and hasattr(obj, '_fields'):
        # Convert to dictionary of converted values
        converted = {
            field: convert_arrays_to_tensors_inplace(getattr(obj, field))
            for field in obj._fields
        }
        # Create new instance of the same NamedTuple type
        return type(obj)(**converted)
        
    # Handle containers
    elif isinstance(obj, list):
        for i in range(len(obj)):
            obj[i] = convert_arrays_to_tensors_inplace(obj[i])
        return obj
            
    elif isinstance(obj, dict):
        for k in obj:
            obj[k] = convert_arrays_to_tensors_inplace(obj[k])
        return obj
    
    elif isinstance(obj, tuple):
        # Convert tuples to lists for in-place modification
        # (or return new tuple if immutability is required)
        as_list = list(obj)
        for i in range(len(as_list)):
            as_list[i] = convert_arrays_to_tensors_inplace(as_list[i])
        return tuple(as_list)
            
    # Handle class instances
    elif hasattr(obj, '__dict__'):
        for attr_name in vars(obj):
            attr_value = getattr(obj, attr_name)
            converted = convert_arrays_to_tensors_inplace(attr_value)
            setattr(obj, attr_name, converted)
        return obj
            
    # Return unchanged for other types (None, primitives, etc.)
    return obj


def enable_dynamo_ctx_manager(func):
    """Enable dynamo ctx manager on a function or generator.

    This context manager does the following things:
        - import torch._dynamo
        - Set raise_on_ctx_manager_usage so torch._dynamo.disable() can be used
          as a context manager
        - clear the torch._dynamo internal states after the decorated function finishes.

    It is supposed to apply on functions in which the compiled function (by torch.compile())
    will be called.
    """

    def _before_torch_dynamo():
        import torch._dynamo

        old_value = torch._dynamo.config.raise_on_ctx_manager_usage
        torch._dynamo.config.raise_on_ctx_manager_usage = False
        return old_value

    def _after_torch_dynamo(old_value):
        torch._dynamo.config.raise_on_ctx_manager_usage = old_value
        torch._dynamo.reset()

    if inspect.isgeneratorfunction(func):

        @functools.wraps(func)
        def wrapped_generator(*args, **kwargs):
            old_value = _before_torch_dynamo()
            try:
                yield from func(*args, **kwargs)
            finally:
                _after_torch_dynamo(old_value)

        return wrapped_generator
    else:

        @functools.wraps(func)
        def wrapped_function(*args, **kwargs):
            old_value = _before_torch_dynamo()
            try:
                return func(*args, **kwargs)
            finally:
                _after_torch_dynamo(old_value)

        return wrapped_function


class Trainer:
    """Trainer class supporting training, evaluaton and inference."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Union[str, torch.device],
        loss_fn: Optional[Callable[[Any, Any], Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        metrics: Optional[List[metrics_sdk.Metric]] = None,
        loss_reduction_fn: Optional[Callable[[Any], torch.Tensor]] = None,
        grad_clip: Optional[float] = None,
        lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
        lr_scheduler_mode: Optional[str] = None,
        disable_amp: bool = False,
        disable_nhwc: bool = False,
        disable_grad_compression: bool = False,
        enable_ema: bool = False,
        torch_compile_mode: Optional[
            Literal["reduce-overhead", "max-autotune", "default"]
        ] = None,
    ):
        """Constructor.

        The Trainer class provides three main functions training, evaluation and inference, where
        each of these functions requires a different set of optional arguments. In all cases, the
        `model` and `device` arguments are required for Trainer instantiation. The `dataloader`
        is provided directly to the following three functions.

        train(): `result_dir`, `loss_fn`, and `optimizer` must be specified during Trainer
            instantiation to use this function.
        evaluate(): `result_dir`, `loss_fn`, and `metrics` must be specified during Trainer
            instantiation to use this function.
        inferrer(): No additional optional arguments required.

        Args:
            model: The model to use for training, evaluation or inference.
                If `model` accepts `sample_weights` by keyword argument, and the dataloader produces
                it, it will be forwarded along appropriately.
            device: Device on which the process should be run. If it is a string, it will be used to
                instantiate a `torch.device` instance.
            loss_fn: Loss function with which to train, or evaluate the model. Required if `train`
                or `evaluate` method is used. It is expected to have the following signature:

                    def loss_fn(predictions, targets, **kwargs):
                           return loss

                where `predictions` and `targets` are in that order (but not necessarily with those
                names). The returned loss can be a scalar loss or ideally a sample-wise loss so that
                it can be used in metrics calculation, visualization, etc. A loss reduction function
                will further reduce the sample-wise loss to a scalar tensor. There are no
                restrictions on what `predictions` and `targets` should look like, so long as they
                are compatible with the provided `dataloader` and `model`.

                If `loss_fn` accepts `sample_weights` as an argument (keyword or positional), and
                the dataloader produces it, it will be forwarded along appropriately.
            optimizer: Optimizer with which to update model parameters. Required if `train` method
                is used.
            metrics: List of objects implementing `MetricsInterface`. Required if `evaluate`
                method is used.
            loss_reduction_fn: If the `loss_fn` doesn't return a scalar loss, `loss_reduction_fn` is
                required to reduce the loss to a scalar for training / eval.

                    loss = loss_fn(predictions, targets)
                    reduced_loss = loss_reduction_fn(loss)

            grad_clip: If not `None`, trainer clips gradient norm of the model params.
            lr_scheduler: Optional learning rate scheduler. If provided, `lr_scheduler_mode` must
                also be provided. Default value is `None`.
            lr_scheduler_mode: Optional step incrementation mode for the learning rate
                scheduler. Only makes sense to be provided along with `lr_scheduler`.
                Accepted modes are "step" (every training step) and "epoch" (every epoch).
                Default value is `None`.
            disable_amp: If `True`, disables automatic mixed precision training.
            disable_nhwc: Flag to disable NHWC memory conversion. To run in an optimized setup NHWC
                should be enabled when AMP is enabled.
            disable_grad_compression: If `True`, disable PyTorch's built-in gradient compression for
                better distributed training performance. Currently configured to use technique that
                casts gradient tensors to fp16 before all-reducing them, and then recasting them to
                higher precision after the allreduce.
            enable_ema (bool): If 'True', enables the exponential moving average of weights
                for the faster convergence.
            torch_compile_mode: The mode of torch.compile() to apply to training/eval/infer step:
                `reduce-overhead`: It tries to wrap the compiled graph under cuda
                    graph to reduce the overhead of kernel launch.
                `max-autotune`: It compiles for a long time, but tries to give you the fastest code
                    it can generate.
                `default`: Tries to trike a balance between reduce-overhead and max-autotune.
                Defaults to None, which skip the torch.compile().
                Note:
                    - It uses TorchInductor as backend for codegen since this is the most matured
                        backend.
                    - The torch.compile() feature is still at experimental phase, please be aware
                        of the risks, e.g., crashing during training or regressed KPIs.
                    - It currently only applies to training, but will be exteneded to eval and
                        inference.
        Raises:
            ValueError: If `lr_scheduler` is provided without `lr_scheduler_mode`, or vice versa.
            ValueError: If `lr_scheduler_mode` is not one of the accepted values.
        """

        if (lr_scheduler is None) ^ (lr_scheduler_mode is None):
            raise ValueError(
                "`lr_scheduler` and `lr_scheduler_mode` must both provided, or, "
                "neither should be provided."
            )
        if lr_scheduler_mode is not None:
            if lr_scheduler_mode not in ("step", "epoch"):
                raise ValueError(
                    "`lr_scheduler_mode` must be one of 'step' or 'epoch', got "
                    f"{lr_scheduler_mode}"
                )

        if isinstance(device, str):
            device = torch.device(device)
        self._device = device

        self._enable_ema = enable_ema

        self._model = model
        self._model_accepts_sample_weights = function_accepts_arg(
            fn=model, arg_name="sample_weights"
        )
        self._is_fsdp = isinstance(model, fsdp.FullyShardedDataParallel)
        self._disable_nhwc = disable_nhwc
        if not self._disable_nhwc:
            self._model.to(self._device, memory_format=torch.channels_last)
        else:
            self._model.to(self._device)

        if self._enable_ema:
            if not isinstance(self._model, model_ema.EMAModel):
                self._model = model_ema.EMAModel(self._model)

        # This was completely undocumented from the PyTorch tutorials / docs.
        # Found here:
        # https://github.com/huggingface/accelerate/blob/main/src/accelerate/accelerator.py#L422
        self._scaler = (
            GradScaler(enabled=(not disable_amp))
            if not self._is_fsdp
            else sharded_grad_scaler.ShardedGradScaler(enabled=(not disable_amp))
        )

        self._loss_fn = loss_fn
        # Move `loss_fn` and `loss_reduction_fn` to the provided device if applicable.
        if isinstance(self._loss_fn, torch.nn.Module):
            self._loss_fn.to(self._device)

        if loss_reduction_fn is not None:
            self._loss_reduction_fn = loss_reduction_fn
        else:
            # Use identity function if reduction function is not provided.
            self._loss_reduction_fn = torch.nn.Identity()
        if isinstance(self._loss_reduction_fn, torch.nn.Module):
            self._loss_reduction_fn.to(self._device)

        if self._loss_fn is not None:
            self._loss_fn_accepts_sample_weights = function_accepts_arg(
                fn=self._loss_fn, arg_name="sample_weights"
            )

        # Wrap model, loss_fn, and loss_reduction_fn with DDP if they have trainable parameters.
        if torch.distributed.is_initialized():
            (
                self._model,
                self._loss_fn,
                self._loss_reduction_fn,
            ) = self._distribute_modules(
                self._model, self._loss_fn, self._loss_reduction_fn
            )

            if isinstance(self._model, torch.nn.parallel.DistributedDataParallel):
                # Register hook.
                # TODO: Figure out how to make this work for FSDP. Perhaps it's not necessary
                # given that `fsdp.MixedPrecision` has a `reduce_dtype`?
                if not disable_grad_compression:
                    self._model.register_comm_hook(state=None, hook=fp16_compress_hook)

        # Default metrics to an empty list so eval still runs without it.
        if metrics is None:
            metrics = []
        self._metrics = metrics

        self._dataloader = None
        self._optimizer = optimizer
        self._lr_scheduler = lr_scheduler
        # If there start being more modes of scheduler step updates, store the value.
        self._stepwise_lr_scheduler = lr_scheduler_mode == "step"

        # Distributed training settings.
        self._rank, self._world_size = 0, 1
        if torch.distributed.is_initialized():
            self._rank = torch.distributed.get_rank()
            # Computation is only done on rank 0 for EMA, otherwise each GPU repeats
            # same computation. Checkpoint is based on rank 0, so we only do update there.
            if enable_ema and self._rank > 0:
                self._get_non_distributed_module(self._model).remove_ema_hook()
            self._world_size = torch.distributed.get_world_size()

        # We are making the global step a torch.Tensor in order to allow
        # passing it by reference to the checkpoint handler.
        self._global_step = torch.tensor(0, dtype=torch.int64)

        # In the case of gradient accumulation, we distinguish between a 'step' and
        # an 'effective step', which refers to the sum of steps
        # that make up the effective batch size.
        # If, e.g. the number of gradient accumulation steps is 4,
        # the effective step will increase every 4 global steps.
        self._effective_step = 0
        self._grad_clip = grad_clip

        if torch_compile_mode is not None:
            logger.warning(
                "torch.compile() feature is is still at experimental phase, "
                "please be aware of the risks, e.g., crashing during training "
                "or regressed KPIs."
            )
            # Note, by default we disable dynamic shape tracing (dynamic=True) because
            # this doesn't work with cudagraph hence the `reduce-overhead` mode.
            self._train_one_step = torch.compile(
                self._train_one_step,
                mode=torch_compile_mode,
            )
            self._evaluate_one_step = torch.compile(
                self._evaluate_one_step,
                mode=torch_compile_mode,
            )
            self._infer_one_step = torch.compile(
                self._infer_one_step,
                mode=torch_compile_mode,
            )

    @property
    def global_step(self) -> int:
        """Returns the current global training step.

        Global step is incremented on every training / optimization step this
        trainer performs.
        Returns:
            Current global training step.
        """
        return self._global_step.item()

    @global_step.setter
    def global_step(self, global_step: int):
        """Set the current global training step.

        Args:
            global_step: global training step.
        """

        logger.warning(
            "Trainer global step {} is overridden by user input {}".format(
                self.global_step, global_step
            ),
        )
        self._global_step = torch.tensor(global_step, dtype=torch.int64)

    @property
    def checkpoint(self) -> Checkpoint:
        """Return a checkpoint of the current Trainer state."""
        # For "regular" DDP or non-distributed training, using the base, unwrapped model's
        # `state_dict` is preferable, since the parameters won't have any DDP-related prefixes
        # in their keys.
        # However, for FSDP, the `FSDP.state_dict` method will yield the full, unsharded model's
        # state dict, without any prefixes, whereas the wrappee model will only return this rank's
        # local parameters.
        ckpt_kwargs = {
            CheckpointKeys.MODEL: self._get_non_distributed_module(self._model)
            if not self._is_fsdp
            else self._model,
            CheckpointKeys.GLOBAL_STEP: self._global_step,
        }

        if self._is_fsdp:
            optim_value = FSDPOptimizerCheckpointable(
                optimizer=self._optimizer, model=self._model
            )
        else:
            optim_value = self._optimizer
        ckpt_kwargs[CheckpointKeys.OPTIMIZER] = optim_value
        if isinstance(self._loss_fn, torch.nn.Module):
            ckpt_kwargs[
                CheckpointKeys.LOSS_FUNCTION
            ] = self._get_non_distributed_module(self._loss_fn)
        if isinstance(self._loss_reduction_fn, torch.nn.Module):
            ckpt_kwargs[
                CheckpointKeys.LOSS_REDUCTION_FUNCTION
            ] = self._get_non_distributed_module(self._loss_reduction_fn)
        ckpt_kwargs[CheckpointKeys.LR_SCHEDULER] = self._lr_scheduler
        ckpt_kwargs[CheckpointKeys.GRAD_SCALER] = self._scaler
        return Checkpoint(**ckpt_kwargs)

    @property
    def model(self) -> torch.nn.Module:
        """Returns the model in its current state.

        Generally, the same `model` variable passed to the initializer can be used to access this,
        but in cases where `model` gets wrapped by another implementation, that is no longer
        possible e.g. when using EMAModels.
        """
        return self._model

    @enable_dynamo_ctx_manager
    def train(
        self,
        dataloader: Union[
            torch.utils.data.DataLoader, round_robin_dataloader.RoundRobinDataLoader
        ],
        start_epoch: int,
        num_epochs: int = 1,
        callbacks: Optional[List[Callback]] = None,
        optimizer_step_period: int = 1,
        num_steps: Optional[int] = None,
        discard_first_n_steps: int = 0,
    ):
        """Train for a specified number of epochs.

        Args:
            dataloader: The dataloader which will produce samples with which to train on.
                It is expected to either produce (1) an instance of `Batch`, whose fields
                are such, that:

                    for batch in dataloader:
                        inputs = batch.inputs
                        targets = batch.targets
                        predictions = model(inputs)
                        loss = loss_fn(predictions, targets)

                or (2) a 2-tuple containing inputs and targets like so:

                    for batch in dataloader:
                        inputs, targets = batch

                Its `metadata` field, when provided, will be forwarded to `callbacks`, and can be an
                arbitrary type. If the batch contains a `sample_weights` attribute whose value is
                not `None`, and if the `loss_fn` and `model` accept `sample_weights` as an argument,
                it will be forwarded along.
                See the full definition under `auto/torch/sample.py`.
            start_epoch: Starting epoch.
            num_epochs: Number of epochs to train for. Must be greater than 0. Note that, when
                the length of the `dataloader` cannot be determined, this is forcibly set to 1.
            callbacks: Optional list of `Callback` implementations. Default value is `None`,
                which corresponds to the `ConsoleLogger` being instantiated with a
                `log_interval=100`.
            optimizer_step_period: How many steps in between each call to the optimizer's
                `step()` method. Gradients will be accumulated over this many steps, effectively
                increasing the batch size by this factor. Default value is 1.
                Notes:
                * Learning rate is not automatically scaled by this factor, so it is up to the user
                  to scale the learning rate appropriately.
                * This also governs how often the learning rate scheduler (if provided) has its
                  `step()` method called.
                * Callbacks are still called every forward pass (i.e. they are called as many times
                  regardless of the value `optimizer_step_period`).
            num_steps: The number of steps to train for. This takes precedence over `num_epochs`.
                When `None` (the default), the behavior is to exhaust the dataloader `num_epochs`
                times. Notes:
                * when the dataloader's length cannot be determined, this argument is required.
                * if the dataloader is exhausted `num_epochs` times, but `num_steps` has not been
                  reached, this equates to `num_steps` having no effect.
            discard_first_n_steps: The number of initial steps to skip at the start of the first
                epoch, allowing for the training to begin from a later point of an epoch. This
                parameter applies only for the first epoch (epoch == start_epoch) and must be
                smaller than the number of steps of an epoch.

        Raises:
            RuntimeError: if missing parameters during Trainer instantiation.
            ValueError: If `num_epochs` is less than 1.
            ValueError: If the dataloader has no length, but `num_steps` is not provided.
            ValueError: If `discard_first_n_steps` is greater than the length of dataloader.
        """
        if not self._loss_fn or not self._optimizer:
            raise RuntimeError(
                "loss_fn, optimizer must be specified during Trainer instantiation"
                "to use the train function."
            )
        if num_epochs <= 0:
            raise ValueError("num_epochs must be positive.")

        total_batches, num_epochs = self._get_total_batches_and_num_epochs(
            dataloader=dataloader, num_epochs=num_epochs, num_steps=num_steps
        )

        self._dataloader = dataloader

        self._model.train()
        if isinstance(self._loss_fn, torch.nn.Module):
            self._loss_fn.train()
        self._optimizer.zero_grad(set_to_none=True)

        if self._lr_scheduler is not None:
            # NOTE: We override the lr scheduler last epoch with the start epoch arg.
            # This is because the last_epoch restored from the checkpoint is no longer
            # accurate when resume with different number of gpu, dataset ...etc.
            if not self._stepwise_lr_scheduler:
                self._lr_scheduler.last_epoch = start_epoch
            else:
                num_batches_per_epoch = total_batches // num_epochs
                # Division by `optimizer_step_period` is needed because the LR scheduler `step()`
                # would have been called only once every `optimizer_step_period` number of steps.
                self._lr_scheduler.last_epoch = (
                    start_epoch * num_batches_per_epoch // optimizer_step_period
                )

        if callbacks is None:
            callbacks = [ConsoleLogger(log_interval=100)]
        callback_list: CallbackList = CallbackList(callbacks)
        callback_list.trainer = self
        callback_list.optimizer = self._optimizer
        callback_list.model = self._get_non_distributed_module(self._model)
        callback_list.learning_rate_scheduler = self._lr_scheduler
        callback_list.dataloader = self._dataloader
        _set_callbacks_local_batch_size(self._dataloader, callback_list)
        callback_list.loss_fn = self._loss_fn
        callback_list.loss_reduction_fn = self._loss_reduction_fn

        # This batch object could be reused in case of imbalanced datasets across ranks
        # (e.g. in WebDataset)
        batch = None
        exit_training_loop = False
        # NOTE: we are deliberately _not_ comparing against `global_step`, as we specifically want
        # the current `train` call complete in at most `num_steps`.
        steps_taken = 0
        with callback_list.on_phase(phase="train") as phase_context:
            callback_list.on_phase_start(phase="train")
            for epoch in range(num_epochs):
                if exit_training_loop:
                    break
                with callback_list.on_epoch(
                    phase=phase_context, epoch=epoch, max_epochs=num_epochs
                ) as epoch_context:
                    callback_list.on_epoch_start(
                        phase="train", epoch=epoch, max_epochs=num_epochs
                    )
                    _set_epoch(self._dataloader, start_epoch + epoch)

                    try:
                        num_batches: int = len(self._dataloader)
                    # This is the case when no the dataloader does not have a notion of length.
                    except TypeError:
                        # NOTE: although we technically set the `num_epochs` to 1 forcefully in
                        # `_get_total_batches_and_num_epochs`, to prevent accidental manipulations
                        # of `num_epochs` after that call, we check it again here.
                        if num_epochs != 1:
                            raise ValueError(
                                "Trying to use a value other than 1 for `num_epochs`: "
                                f"{num_epochs}. This is not supported for dataset implementations "
                                "that do not have a length."
                            ) from None
                        if num_steps is None:
                            raise ValueError(
                                "The dataloader does not have a predefined length, and num_steps "
                                "is set to None. Please provide a value for `num_steps`."
                            ) from None
                        num_batches = num_steps

                    # The reason we are doing this instead of a simple
                    # `for batch in self._dataloader` is to be able to profile the
                    # dataloading portion via callbacks.
                    # However, this comes with a major drawback (see notes at the end of
                    # an epoch below).
                    dataloader_iter = iter(self._dataloader)

                    if num_batches > 0:
                        batch = next(dataloader_iter)

                    start_step = 0
                    # When using this feature, ensure that all training states, such as learning
                    # rate scheduler and optimizer states, are correctly set or loaded, ensuring
                    # that the adjustment does not adversely affect the training's progression.
                    if epoch == 0 and discard_first_n_steps > 0:
                        if discard_first_n_steps >= len(self._dataloader):
                            raise ValueError(
                                f"discard_first_n_steps ({discard_first_n_steps}) must be smaller"
                                f" than the length of the data loader ({len(self._dataloader)})."
                            )
                        for skip_step in range(discard_first_n_steps):
                            batch = next(dataloader_iter)
                            if skip_step % 500 == 0:
                                logger.info(
                                    "Discarding first %d steps. Skipped %d / %d steps so far.",
                                    discard_first_n_steps,
                                    skip_step,
                                    discard_first_n_steps,
                                )
                        start_step = discard_first_n_steps
                        if torch.distributed.is_initialized():
                            torch.distributed.barrier()

                    for step in range(start_step, num_batches):
                        if num_steps is not None and steps_taken >= num_steps:
                            logger.info(
                                "Reached `num_steps`: %d - exiting early.", num_steps
                            )
                            # Although we could have used a `return` statement here, explicitly
                            # breaking the outer loop allows any and all potential post-epoch
                            # calls to complete (e.g. LR scheduler incrementations).
                            exit_training_loop = True
                            break
                        with callback_list.on_step(
                            phase=phase_context,
                            epoch=epoch_context,
                            step=step,
                            max_steps=num_batches,
                        ):
                            callback_list.on_step_start(
                                phase="train",
                                epoch=epoch,
                                step=step,
                                max_steps=num_batches,
                            )
                            is_sync_point = (
                                self._effective_step + 1
                            ) % optimizer_step_period == 0
                            # Data parallel training implementation will by default trigger
                            # synchronization during fprop and bprop. Synchronization is expensive
                            # and can be skipped when we are accumulating gradients.
                            maybe_sync_context = contextlib.nullcontext
                            if not is_sync_point and hasattr(self._model, "no_sync"):
                                maybe_sync_context = self._model.no_sync

                            with maybe_sync_context():
                                self._train_one_step(
                                    batch=batch,
                                    callbacks=callback_list,
                                    optimizer_step_period=optimizer_step_period,
                                    epoch=epoch,
                                    step=step,
                                    total_steps=total_batches,
                                )

                            self._global_step += 1
                            steps_taken += 1

                            callback_list.on_step_end(
                                phase="train",
                                epoch=epoch,
                                step=step,
                                max_steps=num_batches,
                            )

                            if step < num_batches - 1:
                                try:
                                    batch = next(dataloader_iter)
                                # Although unlikely in practice, this can happen when the dataloader
                                # is exhausted in less iterations than `num_steps` (e.g. due to a
                                # faulty implementation of a sampler or dataset's `__len__` method).
                                except StopIteration:
                                    logger.warning(
                                        "The dataloader was exhausted, even though more"
                                        " training steps were requested."
                                    )
                                    break

                    _ensure_dataloader_iter_complete(dataloader_iter)
                    callback_list.on_epoch_end(
                        phase="train", epoch=epoch, max_epochs=num_epochs
                    )

                if self._lr_scheduler is not None and not self._stepwise_lr_scheduler:
                    self._lr_scheduler.step()

            callback_list.on_phase_end(phase="train")

    @enable_dynamo_ctx_manager
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: torch.utils.data.DataLoader,
        epoch: int = 0,
        callbacks: Optional[List[Callback]] = None,
        use_ema_weights: bool = False,
        num_steps: Optional[int] = None,
    ) -> Mapping[str, metric_entry_sdk.MetricEntry]:
        """Evaluate.

        Args:
            dataloader: The dataloader which will produce samples with which to evaluate on.
                It is expected to either produce (1) an instance of `Batch`, whose fields
                are such, that:

                    for batch in dataloader:
                        inputs = batch.inputs
                        targets = batch.targets
                        predictions = model(inputs)
                        loss = loss_fn(predictions, targets)

                or (2) a 2-tuple containing inputs and targets like so:

                    for batch in dataloader:
                        inputs, targets = batch

                Its `metadata` field, when provided, will be forwarded to `callbacks`, and can be an
                arbitrary type. If the batch contains a `sample_weights` attribute whose value is
                not `None`, and if the `loss_fn` and `model` accept `sample_weights` as an argument,
                it will be forwarded along.
                See the full definition under `auto/torch/sample.py`.
            epoch: index of epoch to start from. This index is passed to the dataloader
                and may be useful to replicate random operations (such as data augmentations)
                from the corresponding epoch of the training script.
            callbacks: Optional list of `Callback` implementations. Default value is `None`,
                which corresponds to the `ConsoleLogger` being instantiated with a
                `log_interval=100`.
            use_ema_weights: Whether to use EMA weight in evaluation when enable_ema = True.
            num_steps: The number of steps for which the evaluation should be conducted.
                * If set to None (default), evaluation continues until the dataloader is exhausted.
                * Otherwise, evaluation runs for the lesser of num_steps or the dataloader's length.

        Returns:
            A list of (name, value) tuples representing the final metrics.

        Raises:
            RuntimeError: if missing parameters during Trainer instantiation.
            TypeError: if metrics do not return a dictionary.
            ValueError: if num_steps < 0.
        """
        if not self._loss_fn:
            raise RuntimeError(
                "loss_fn must be specified during Trainer instantiation to use"
                " the evaluate function."
            )

        if not self._metrics:
            logger.warning("No metrics provided, there will be no evaluation results.")

        self._dataloader = dataloader
        # Move metrics to the provided device is applicable.
        for metric_fn in self._metrics:
            if isinstance(metric_fn, torch.nn.Module):
                metric_fn.to(self._device)

        if self._enable_ema and use_ema_weights:
            self._get_non_distributed_module(self._model).use_ema_weights()

        self._model.eval()
        if isinstance(self._loss_fn, torch.nn.Module):
            self._loss_fn.eval()

        if num_steps is not None and num_steps < 0:
            raise ValueError("num_steps must be greater than or equal to 0.")

        # For datasets without a defined length, like an iterable dataset, assign None as the value.
        try:
            total_steps = len(self._dataloader)
        except TypeError:
            total_steps = None

        if total_steps is None and num_steps is None:
            logger.warning(
                "The dataloader does not have a predefined length, and num_steps is set to None. "
                "If the dataloader has an infinite number of batches, this evaluation will not "
                "stop!!!"
            )

        if total_steps is not None:
            num_steps = (
                total_steps if num_steps is None else min(num_steps, total_steps)
            )

        if hasattr(self._dataloader.sampler, "set_epoch"):
            # In the case of torch's `DistributedSampler`, this affects the way samples
            # are shuffled for an epoch. If not set, the samples will always be seen in the same
            # order. Note that, if `persistent_workers=True` was provided to the dataloader,
            # then this will have no effect, since forked processes will not have the change
            # reflected.
            self._dataloader.sampler.set_epoch(epoch)

        if callbacks is None:
            callbacks = [ConsoleLogger(log_interval=100)]
        callback_list: CallbackList = CallbackList(callbacks)
        callback_list.model = self._get_non_distributed_module(self._model)
        _set_callbacks_local_batch_size(self._dataloader, callback_list)
        callback_list.loss_fn = self._loss_fn
        callback_list.loss_reduction_fn = self._loss_reduction_fn

        with callback_list.on_phase(phase="evaluate") as phase_context:
            callback_list.on_phase_start(phase="evaluate")
            with callback_list.on_epoch(
                phase=phase_context, epoch=epoch, max_epochs=1
            ) as epoch_context:
                callback_list.on_epoch_start(
                    phase="evaluate", epoch=epoch, max_epochs=1
                )
                dataloader_iter = iter(self._dataloader)
                try:
                    batch = next(dataloader_iter)
                except StopIteration:
                    logger.warning("No data to evaluate.")
                    return {}

                step = 0
                while num_steps is None or step < num_steps:
                    with callback_list.on_step(
                        phase=phase_context,
                        epoch=epoch_context,
                        step=step,
                        max_steps=num_steps,
                    ):
                        callback_list.on_step_start(
                            phase="evaluate",
                            epoch=epoch,
                            step=step,
                            max_steps=num_steps,
                        )

                        self._evaluate_one_step(
                            batch, callback_list, epoch, step, num_steps
                        )

                        callback_list.on_step_end(
                            phase="evaluate",
                            epoch=epoch,
                            step=step,
                            max_steps=num_steps,
                        )

                        # Fetch next batch. This is placed at the end of the loop to satisfy
                        # (1) `on_step` should be called once for each _evaluate_one_step call, and
                        # (2) `next(dataloader_iter)` should be located inside of the `on_step():`
                        #     callback context so that it can be profiled by the callback.
                        try:
                            batch = next(dataloader_iter)
                        except StopIteration:
                            break
                    step += 1
                _ensure_dataloader_iter_complete(dataloader_iter)
                callback_list.on_epoch_end(phase="evaluate", epoch=epoch, max_epochs=1)

            # Collect final metric summaries.
            # Note: some callback implementations do something with the final computed
            # metrics (i.e. the result of `Metric.compute()`). In order for those to be
            # available to the callbacks, this line is within the phase context.
            logger.info("Completed evaluation. Final metrics:")
            metric_entries = compute_final_metrics(self._metrics)
            logger.info("\n" + _format_metric_entries_grouped(metric_entries))
            callback_list.on_phase_end(phase="evaluate")

        return metric_entries

    ##### used in ThreadPoolExecutor
    def submit_task(self, batch, predictions, num_steps, callback_list, global_step):
        logger.warning(f"[LOG PERF ThreadPoolExecutor] submit_task...")
                        
        future = self.executor.submit(_callback_in_each_step, batch, predictions, num_steps, callback_list, global_step)
        self.futures.append(future)
        logger.warning(f"[LOG PERF ThreadPoolExecutor] submit_task completed")

    ##### used in multiprocess
    def submit_task_multiprocess(self, batch, predictions, num_steps, callback_list, global_step):
        """Submit task with self-context to pool"""
        logger.warning(f"[LOG PERF multiprocess] submit_task...")
        async_result = self.pool.apply_async(
            self._worker_wrapper,
            (batch, predictions, num_steps, callback_list, global_step)
        )
        self.results.append(async_result)
        logger.warning(f"[LOG PERF multiprocess] submit_task completed")
    
    ##### used in multiprocess
    def _worker_wrapper(self, batch, predictions, num_steps, callback_list, global_step):
        """Wrapper that handles instance context"""
        return _callback_in_each_step(batch, predictions, num_steps, callback_list, global_step)


    ##### used in ThreadPoolExecutor
    def await_completion(self):
        logger.warning(f"[LOG PERF ThreadPoolExecutor] await_completion......")
        for future in self.futures:
            future.result()  # Block until all tasks complete
        self.executor.shutdown()
        logger.warning(f"[LOG PERF ThreadPoolExecutor] await_completion completed")

    ##### used in multiprocess
    def await_completion_multiprocess(self):
        logger.warning(f"[LOG PERF multiprocess] await_completion......")
        """Handle results with error propagation"""
        try:
            return [r.get() for r in self.results]
        except Exception as e:
            logging.error("Error in worker process", exc_info=True)
            raise
        finally:
            self.pool.close()
            self.pool.join()
            self.log_queue.put(None)
            self.log_listener.join()
        logger.warning(f"[LOG PERF multiprocess] await_completion completed")

    ##### used in multiprocess
    def _setup_processing(self):
        """Initialize multiprocessing infrastructure"""
        self.log_queue = multiprocessing.Queue()
        self.log_listener = multiprocessing.Process(
            target=logger_process, args=(self.log_queue,)
        )
        self.log_listener.start()
        
        self.pool = multiprocessing.Pool(
            processes=5,
            initializer=setup_logger,
            initargs=(self.log_queue,)
        )
        self.results = []


    @enable_dynamo_ctx_manager
    @torch.no_grad()
    def inferrer(
        self,
        dataloader: torch.utils.data.DataLoader,
        callbacks: Optional[List[Callback]] = None,
        use_ema_weights: bool = False,
        use_sample_weights: bool = False,
        num_steps: Optional[int] = None,
    ):
        """Returns predictions of a single batch.

        Args:
            dataloader: The dataloader which will produce samples with which to infer on.
                It is expected to either produce (1) an instance of `Batch`, whose fields
                are such, that:

                    for batch in dataloader:
                        inputs = batch.inputs
                        targets = batch.targets
                        predictions = model(inputs)
                        loss = loss_fn(predictions, targets)

                or (2) a 2-tuple where the first value represents the inputs:

                    for batch in dataloader:
                        inputs, _ = batch

                Its `metadata` field, when provided, will be forwarded to `callbacks`, and can be an
                arbitrary type. If the batch contains a `sample_weights` attribute whose value is
                not `None`, and if the `loss_fn` and `model` accept `sample_weights` as an argument,
                it will be forwarded along.
                See the full definition under `auto/torch/sample.py`.
            callbacks: Optional list of `Callback` implementations.
            use_sample_weights: Optional. Determine whether to use the sample weights.
                If the inference process is to run only for the data that contains GT,
                    use_sample_weights should be set to True.
                Default: the inference process does not consider
                    whether the data contains GT or not.
            num_steps: The number of steps for which the inference should be conducted.
                * If set to None (default), inference continues until the dataloader is exhausted.
                * Otherwise, inference runs for the lesser of num_steps or the dataloader's length.

        Yields:
            Tuple containing (predictions, metadata) from the batch.
        """
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(processName)s - %(levelname)s - %(message)s'
        )

        use_threadpool = False
        use_multiprocess = False
        use_grpc = True
        ##### used in multiprocess_pool
        # self.multiprocess_pool = Pool(processes=5)

        if self._enable_ema and use_ema_weights:
            self._get_non_distributed_module(self._model).use_ema_weights()
        self._model.eval()

        self._dataloader = dataloader

        if num_steps is not None and num_steps < 0:
            raise ValueError("num_steps must be greater than or equal to 0.")

        # For datasets without a defined length, like an iterable dataset, assign None as the value.
        try:
            total_steps = len(self._dataloader)
            logger.warning(f"[LOG PERF] length dataloader: {total_steps}")
        except TypeError:
            total_steps = None

        if total_steps is None and num_steps is None:
            logger.warning(
                "The dataloader does not have a predefined length, and num_steps is set to None. "
                "If the dataloader has an infinite number of batches, this inference will not "
                "stop!!!"
            )

        if total_steps is not None:
            num_steps = (
                total_steps if num_steps is None else min(num_steps, total_steps)
            )

        if callbacks is None:
            callbacks = []
        callback_list: CallbackList = CallbackList(callbacks)
        callback_list.model = self._get_non_distributed_module(self._model)
        ## this line cannot be removed
        _set_callbacks_local_batch_size(self._dataloader, callback_list)

        logger.warning(f"[LOG PERF] Start inference...")
        ckpt_time = time.time()
        start_inference_time = time.time()
        num_data_loaded = 0

        global global_callbacks
        global_callbacks = callback_list

        ##### prepare for parallism
        if use_threadpool:
            self.executor = ThreadPoolExecutor(max_workers=5)
            self.futures = []
        elif use_multiprocess:
            self._setup_processing()
        elif use_grpc:
            server_threads = []
            for port in PORTS_GRPC:
                server_thread = threading.Thread(
                    target=run_server, 
                    args=(port,),
                    daemon=True
                )
                server_thread.start()
                server_threads.append(server_thread)


            channels, stubs = [], []
            for port_id in PORTS_GRPC:
                channel = grpc.insecure_channel(
                    f'localhost:{port_id}',
                    options=[
                        ('grpc.max_receive_message_length', MAX_MESSAGE_LENGTH),
                        ('grpc.max_send_message_length', MAX_MESSAGE_LENGTH)
                    ]
                )
                stub = summarizer_pb2_grpc.ImageSummarizerStub(channel)
                channels.append(channel)
                stubs.append(stub)
        

        with callback_list.on_phase(phase="infer") as phase_context:
            callback_list.on_phase_start(phase="infer")
            with callback_list.on_epoch(
                phase=phase_context, epoch=0, max_epochs=1
            ) as epoch_context:
                callback_list.on_epoch_start(phase="infer", epoch=0, max_epochs=1)
                dataloader_iter = iter(self._dataloader)
                # import pdb;pdb.set_trace()
                # Fetch the first batch.
                try:
                    batch = next(dataloader_iter)
                    logger.warning(f"[LOG PERF] loaded data / frame: {(time.time()-ckpt_time):.6f} seconds. loaded data num: {num_data_loaded}")
                    ckpt_time = time.time()
                    num_data_loaded += 1
                except StopIteration:
                    logger.warning("No data to infer.")
                    return
                step = 0
                while num_steps is None or step < num_steps:
                    with callback_list.on_step(
                        phase=phase_context,
                        epoch=epoch_context,
                        step=step,
                        max_steps=num_steps,
                    ):  
                        ckpt_time = time.time() 
                        callback_list.on_step_start(
                            phase="infer", epoch=0, step=step, max_steps=num_steps
                        )
                        logger.warning(f"[LOG PERF] callback_list.on_step_start: {(time.time()-ckpt_time):.6f} seconds.")                               ### very very little time
                        ckpt_time = time.time()

                        predictions, metadata = self._infer_one_step(
                            batch=batch,
                            callbacks=callback_list,
                            step=step,
                            total_steps=num_steps,
                            use_sample_weights=use_sample_weights,
                        )

        
                        # self.multiprocess_pool.apply_async(_callback_in_each_step, args=(batch, predictions, 
                        #                                         num_steps, callback_list))
                        # num_processes = self.multiprocess_pool._processes
                        # logger.warning(f"[LOG PERF] The pool has launched {num_processes} subprocesses.")

                        ##### used in ThreadPoolExecutor
                        if use_threadpool:
                            self.submit_task(batch, predictions, num_steps, callback_list, self.global_step)
                        elif use_multiprocess:
                            self.submit_task_multiprocess(batch, predictions, num_steps, callback_list, self.global_step)
                        elif use_grpc:
                            ###### convert all tensors to numpy.ndarray
                            ## test code for mount and unmount
                            # ckpt_time = time.time()
                            # import pdb;pdb.set_trace()
                            global device_in_batch
                            device_in_batch = []
                            batch = convert_tensors_to_numpy_inplace(obj=batch)
                            predictions = convert_tensors_to_numpy_inplace(obj=predictions)
                            # logger.warning(f"[LOG PERF DEBUG] convert_tensors_to_numpy_inplace: {(time.time()-ckpt_time):.6f} seconds.")
                            # ckpt_time = time.time()
                            # import pdb;pdb.set_trace()
                            pickled_batch = pickle.dumps(batch)
                            pickled_predictions = pickle.dumps(predictions)

                            # import pdb;pdb.set_trace()

                            # pickled_callback_list = pickle.dumps(callback_list)
                            pickled_device = pickle.dumps(device_in_batch)
                            # device_ = pickle.loads(pickled)
                            # pickled = pickle.dumps(batch_numpy)
                            # batch_numpy = pickle.loads(pickled)
                            # logger.warning(f"[LOG PERF DEBUG] pickle dump and load: {(time.time()-ckpt_time):.6f} seconds.")
                            # ckpt_time = time.time()

                            # batch_tensor = convert_arrays_to_tensors_inplace(obj=batch_numpy, device=device_in_batch)
                            # logger.warning(f"[LOG PERF DEBUG] convert_arrays_to_tensors_inplace: {(time.time()-ckpt_time):.6f} seconds.")
                            # ckpt_time = time.time()
                            

                            selected_stub = stubs[step%len(PORTS_GRPC)]
                            logger.info(f"Request submitted to server no. {step%len(PORTS_GRPC)}")
                            response = selected_stub.Summarize(summarizer_pb2.SummaryRequest(
                                batch=pickled_batch,
                                predictions=pickled_predictions,
                                num_steps=num_steps,
                                # callback_list=pickled_callback_list,
                                global_step=self.global_step,
                                current_step=step,
                                device=pickled_device,
                            ))
                            logger.info(f"Response {step}: {response.message}")
                        else:
                            # import pdb;pdb.set_trace()

                            _callback_in_each_step(batch=batch, predictions=predictions, total_steps=num_steps, callbacks=callback_list, global_step=self.global_step,
                            )
                            


                        logger.warning(f"[LOG PERF] infered the result: {(time.time()-ckpt_time):.6f} seconds. loaded data num: {num_data_loaded}")
                        ckpt_time = time.time()
                        yield predictions, metadata                                                                                                      ### YING yield result,      

                        ckpt_time = time.time() 
                        callback_list.on_step_end(
                            phase="infer", epoch=0, step=step, max_steps=num_steps
                        )
                        logger.warning(f"[LOG PERF] callback_list.on_step_end: {(time.time()-ckpt_time):.6f} seconds.")                                  ### very very little time
                        ckpt_time = time.time()

                        # Fetch next batch. This is placed at the end of the loop to satisfy
                        # (1) `on_step` callback should be called once for each _infer_one_step call
                        # (2) `next(dataloader_iter)` should be located inside of the `on_step():`
                        #     callback context so that it can be profiled by the callback.
                        try:
                            batch = next(dataloader_iter)
                            logger.warning(f"[LOG PERF] loaded data / frame: {(time.time()-ckpt_time):.6f} seconds. loaded data num: {num_data_loaded}")
                            ckpt_time = time.time()
                            num_data_loaded += 1
                        except StopIteration:
                            logger.warning(f"[LOG PERF] loaded data ended. loaded data num: {num_data_loaded}")
                            break
                    step += 1
                
                ##### used in ThreadPoolExecutor
                if use_threadpool:
                    self.await_completion()
                elif use_multiprocess:
                    self.await_completion_multiprocess()
                elif use_grpc:
                    for server_thread in server_threads:
                        server_thread.join()

                ##### used in multiprocess_pool
                # self.multiprocess_pool.close()
                # logger.warning(f"[LOG PERF] waiting for callback subprocess to join......")
                # self.multiprocess_pool.join()
                # logger.warning(f"[LOG PERF] waiting for callback subprocess has joined!!!")
                logger.warning(f"[LOG PERF] ENDED inference...")
                end_inference_time = time.time()
                logger.warning(f"[LOG PERF] Whole inference: {(end_inference_time-start_inference_time):.6f} seconds.")
                ckpt_time = time.time()       

                _ensure_dataloader_iter_complete(dataloader_iter)                                                                                        ### very very little time

                logger.warning(f"[LOG PERF] After _ensure_dataloader_iter_complete: {(time.time()-ckpt_time):.6f} seconds.")
                ckpt_time = time.time()     
                callback_list.on_epoch_end(phase="infer", epoch=0, max_epochs=1)                                                                           ### very very little time
                logger.warning(f"[LOG PERF] After callback_list.on_epoch_end(phase='infer', epoch=0, max_epochs=1): {(time.time()-ckpt_time):.6f} seconds.")
                ckpt_time = time.time()     

            callback_list.on_phase_end(phase="infer")                                                                                                        ### very very little time
            logger.warning(f"[LOG PERF] After callback_list.on_phase_end(phase='infer'): {(time.time()-ckpt_time):.6f} seconds.")
            ckpt_time = time.time()   

        logger.warning(f"[LOG PERF] After callback_list.on_phase(phase='infer'): {(time.time()-ckpt_time):.6f} seconds.")
        ckpt_time = time.time()      

    def _to_device(self, structure):
        """Helper method that helps transfer tensors to the GPU."""

        def leaf_function(x: torch.Tensor):
            if not self._disable_nhwc and x.dim == 4:
                return x.to(self._device, memory_format=torch.channels_last)
            else:
                return x.to(self._device)

        return apply_to_structure(
            structure=structure,
            # A dict whose key type is a class type (e.g., torch.Tensor) doesn't
            # work with torch.compile(). WAR here is to use string type name.
            leaf_functions={"Tensor": leaf_function},
            # The following is so that primitive python types such as int / float / str
            # do not raise errors.
            pass_through_unhandled=True,
        )

    def _get_non_distributed_module(self, module: torch.nn.Module) -> torch.nn.Module:
        if isinstance(
            module,
            (torch.nn.parallel.DistributedDataParallel, fsdp.FullyShardedDataParallel),
        ):
            return module.module

        return module

    def _distribute_modules(
        self,
        model: torch.nn.Module,
        loss_fn: Optional[Callable[[Any, Any], Any]] = None,
        loss_reduction_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    ):
        """Distribute model, loss_fn, and loss_reduction_fn if possible.

        This function should only be called if `torch.distributed` is already initialized.
        If not already wrapped with DistributedDataParallel, this function will wrap the
        model as well as the loss function and loss reduction function if they have
        trainable parameters.
        """
        assert torch.distributed.is_initialized()
        # The torch docs' entry for DDP's `device_ids` argument states:
        # This should only be provided when the input module resides on a single
        # CUDA device. (...) For multi-device modules and CPU modules, device_ids
        # must be None or an empty list
        if self._device.type == "cpu":
            device_ids = None
            output_device = None
        else:
            # Can only be "cuda" in this case.
            device_ids = [self._device]
            output_device = self._device

        if not isinstance(
            model,
            (
                torch.nn.parallel.DistributedDataParallel,
                fsdp.FullyShardedDataParallel,
            ),
        ):
            model = torch.nn.parallel.DistributedDataParallel(
                module=model,
                device_ids=device_ids,
                output_device=output_device,
                find_unused_parameters=True,
            )

        if (
            loss_fn is not None
            and isinstance(loss_fn, torch.nn.Module)
            and not isinstance(
                loss_fn,
                (
                    torch.nn.parallel.DistributedDataParallel,
                    fsdp.FullyShardedDataParallel,
                ),
            )
            and _has_trainable_params(loss_fn)
        ):
            loss_fn = torch.nn.parallel.DistributedDataParallel(
                module=loss_fn,
                device_ids=device_ids,
                output_device=output_device,
                find_unused_parameters=True,
            )

        if (
            loss_reduction_fn is not None
            and isinstance(loss_reduction_fn, torch.nn.Module)
            and not isinstance(
                loss_reduction_fn,
                (
                    torch.nn.parallel.DistributedDataParallel,
                    fsdp.FullyShardedDataParallel,
                ),
            )
            and _has_trainable_params(loss_reduction_fn)
        ):
            loss_reduction_fn = torch.nn.parallel.DistributedDataParallel(
                module=loss_reduction_fn,
                device_ids=device_ids,
                output_device=output_device,
                find_unused_parameters=True,
            )

        return model, loss_fn, loss_reduction_fn

    def _train_one_step(
        self,
        batch,
        callbacks,
        optimizer_step_period,
        epoch,
        step,
        total_steps,
        grad_acc_scaling_factor=1,
    ):
        """Helper function that trains for a single step.

        Mostly here for readability reasons, since the various context managers and for
        loops in the `train` method lead to too much indentation.
        """
        inputs, targets, labels, metadata, sample_weights = sample.parse_batch(batch)

        # Note that `self._to_device` will not make copies of the tensors if those are
        # already on the GPU.
        inputs = self._to_device(inputs)
        targets = self._to_device(targets)
        if sample_weights is not None:
            sample_weights = self._to_device(sample_weights)

        with autocast(enabled=self._scaler.is_enabled()):
            callbacks.on_model_forward_start(
                phase="train", epoch=epoch, step=step, max_steps=total_steps
            )

            if sample_weights is not None and self._model_accepts_sample_weights:
                predictions = self._model(inputs, sample_weights=sample_weights)
            else:
                predictions = self._model(inputs)

            callbacks.on_model_forward_end(
                phase="train", epoch=epoch, step=step, max_steps=total_steps
            )

            if sample_weights is not None and self._loss_fn_accepts_sample_weights:
                loss = self._loss_fn(
                    predictions, targets, sample_weights=sample_weights
                )
            else:
                loss = self._loss_fn(predictions, targets)

            # Reduce loss across samples or multiple losses to a scalar
            reduced_loss = self._loss_reduction_fn(loss)

        if torch.any(~torch.isfinite(reduced_loss)):
            raise FloatingPointError("Loss is non-finite!")

        # scale loss here to make gradient averaging equivalent
        # to the case when 'grad_acc_scaling_factor==1'
        reduced_loss_ga = self._scaler.scale(reduced_loss) / grad_acc_scaling_factor
        reduced_loss_ga.backward()

        # Gradient clipping
        if (self._global_step + 1) % grad_acc_scaling_factor == 0 and (
            self._effective_step + 1
        ) % optimizer_step_period == 0:
            if self._grad_clip is not None:
                # Unscales the gradients of optimizer's assigned params in-place
                self._scaler.unscale_(self._optimizer)
                if self._is_fsdp:
                    # This is needed since computing the maximum of gradient norms requires
                    # distributed collectives.
                    self._model.clip_grad_norm_(max_norm=self._grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self._model.parameters(), self._grad_clip
                    )

        # Disable torch.compile() on callbacks/.item() which always breaks the graph.
        with torch._dynamo.disable():
            # we call `reduced_loss.item()`). It is unlikely that this is a perf bottleneck,
            # but alternatives will need to be thought of if that changes.

            # Callbacks are called in every step, so this should also be called in every step
            # Since this is the true loss per mini-batch, we leave it unscaled.
            average_reduced_loss = all_reduce_mean(reduced_loss).item()

            # To ensure callbacks' model weights and optimizer params are at the correct
            # global_step, we need to call them:
            # * after the gradients have been populated (via `loss.backward()`)
            # * before the weights have been updated
            # e.g. at `global_step=0`, weights are randomly initialized, and we should have
            # the gradients from the first backward pass. The learning rate, inputs, etc.
            # should all correspond to the values at `global_step=0`.
            callbacks(                                                                                  #### YING this indeed calls callback and should not be removed
                global_step=self.global_step,
                inputs=inputs,
                targets=targets,
                labels=labels,
                predictions=predictions,
                loss=loss,
                reduced_loss=average_reduced_loss,
                total_steps=total_steps,
                metadata=metadata,
                sample_weights=sample_weights,
                # Pass the effective step for the CheckpointCallback
                effective_step=self._effective_step,
            )

        # optimize per 'optimizer_step_period' effective steps
        if (self._effective_step + 1) % optimizer_step_period == 0:
            # Ideally we wouldn't have to differentiate between these 2 cases, but
            # it seems that calling `self._scaler.step()` when not doing AMP training
            # comes with a ~20% performance hit.
            if self._scaler.is_enabled():
                self._scaler.step(self._optimizer)
                self._scaler.update()
            else:
                self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
            if self._lr_scheduler is not None and self._stepwise_lr_scheduler:
                try:
                    self._lr_scheduler.step()
                except Exception as e:
                    raise e

        # effective step should increase when a full batch is seen,
        # so do it after they have synchronized
        self._effective_step += 1

    def _evaluate_one_step(self, batch, callbacks, epoch, step, total_steps):
        """Helper function that evaluates for a single step.

        Mostly here for readability reasons, since the various context managers and for
        loops in the `evaluate` method lead to too much indentation.
        """
        inputs, targets, labels, metadata, sample_weights = sample.parse_batch(batch)
        # Note that `self._to_device` will not make copies of the tensors if those are
        # already on the GPU.
        inputs = self._to_device(inputs)
        targets = self._to_device(targets)
        if sample_weights is not None:
            sample_weights = self._to_device(sample_weights)

        callbacks.on_model_forward_start(
            phase="evaluate", epoch=epoch, step=step, max_steps=total_steps
        )

        if sample_weights is not None and self._model_accepts_sample_weights:
            predictions = self._model(inputs, sample_weights=sample_weights)
        else:
            predictions = self._model(inputs)

        callbacks.on_model_forward_end(
            phase="evaluate", epoch=epoch, step=step, max_steps=total_steps
        )

        if sample_weights is not None and self._loss_fn_accepts_sample_weights:
            loss = self._loss_fn(predictions, targets, sample_weights=sample_weights)
        else:
            loss = self._loss_fn(predictions, targets)
        # Reduce loss across samples or multiple losses to a scalar
        reduced_loss = self._loss_reduction_fn(loss)

        with torch._dynamo.disable():
            # This incurs a ring all reduce across GPUs, and syncing the value back to CPU
            # (when we call `average_loss.item()`). It is unlikely that this is a perf
            # bottleneck, but alternatives will need to be thought of if that changes.
            average_loss = all_reduce_mean(reduced_loss).item()

            # Currently we are providing raw predictions to the metrics, we are assuming
            # that metrics will do any required post-processing if needed.
            # TODO(@gheinrich): we should design a framework that allows for post-processing
            # to happen outside of metrics.

            # We will be accumulating metric (name, value) tuples into this list.
            # TODO(@gheinrich): do we need to disambiguate equally-named metrics? Maybe
            # by introducing a concept of metric "name spaces"?
            reduced_metrics = []
            local_batch_metrics, local_batch_predictions_associations = [], []

            for metric in self._metrics:
                if isinstance(metric, metrics_sdk.Metric):
                    args = []
                    # TODO(@gheinrich): retrieve labels from dataset in order to pass them
                    # to metrics.
                    kwargs = {
                        "labels": labels,
                        "predictions": predictions,
                        "targets": targets,
                        "loss": loss,
                        "metadatas": metadata,
                        # It is not recommended to have metrics implementations rely on the model
                        # inputs. However, inputs are injected into metrics because some metric
                        # implementations (e.g., WCP) output visualizations besides the actual
                        # metrics because these visualizations also require metric output
                        # information as input (IoU, TPs, FPs etc.). It is not executed separately
                        # in order to avoid computational efforts and avoid
                        # duplicated calculations.
                        "inputs": inputs,
                    }
                else:
                    args = [predictions, targets]
                    kwargs = {}
                metrics_results = metric(*args, **kwargs)
                if isinstance(metrics_results, tuple):
                    metrics, predictions_associations = metrics_results
                    local_batch_predictions_associations.append(
                        predictions_associations
                    )
                else:
                    metrics = metrics_results

                local_batch_metrics.append(metrics)
                if isinstance(metric, metrics_sdk.Metric) and metrics is not None:
                    if not isinstance(metrics, dict):
                        raise TypeError(
                            f"metrics should return a dict but got type {type(metrics)}"
                        )
                    for key, metric_value in metrics.items():
                        reduced_metrics.append((key, metric.reduce(metric_value)))

            callbacks(
                global_step=self.global_step,
                inputs=inputs,
                targets=targets,
                labels=labels,
                predictions=predictions,
                prediction_associations=local_batch_predictions_associations,
                reduced_loss=average_loss,
                total_steps=total_steps,
                local_batch_metrics=local_batch_metrics,
                local_reduced_metrics=reduced_metrics,
                metadata=metadata,
                sample_weights=sample_weights,
                loss=loss,
            )

    def _infer_one_step(self, batch, callbacks, step, total_steps, use_sample_weights):
        """Helper function that infers for a single step.

        Mostly here for readability reasons, since the various context managers and for
        loops in the `inferrer` method lead to too much indentation.
        """

        inputs, targets, labels, metadata, sample_weights = sample.parse_batch(batch)

        # Note that `self._to_device` will not make copies of the tensors if
        # those are already on the GPU.
        inputs = self._to_device(inputs)

        if not use_sample_weights:
            sample_weights = None

        if sample_weights is not None:
            sample_weights = self._to_device(sample_weights)

        ckpt_time = time.time()
        callbacks.on_model_forward_start(
            phase="infer", epoch=0, step=step, max_steps=total_steps
        )
        logger.warning(f"       [LOG PERF] callback_list.on_model_forward_start: {(time.time()-ckpt_time):.6f} seconds.")                                  ### very very little time
        ckpt_time = time.time()

        ckpt_time = time.time()
        if sample_weights is not None and self._model_accepts_sample_weights:
            predictions = self._model(inputs, sample_weights=sample_weights)
        else:
            predictions = self._model(inputs)
        logger.warning(f"       [LOG PERF] real model forward: {(time.time()-ckpt_time):.6f} seconds.")                                  ### very very little time
        ckpt_time = time.time()

        ckpt_time = time.time()
        callbacks.on_model_forward_end(
            phase="infer", epoch=0, step=step, max_steps=total_steps
        )
        logger.warning(f"       [LOG PERF] callback_list.on_model_forward_end: {(time.time()-ckpt_time):.6f} seconds.")                                  ### very very little time
        ckpt_time = time.time()

        return predictions, metadata


    # TODO: Add a proper protocol for `dataloader`, as it is currently ill-declared as
    # `torch.utils.data.DataLoader` in the public API, even though it accepts various wrapper
    # implementations.
    def _get_total_batches_and_num_epochs(
        self, dataloader, num_epochs: int, num_steps: Optional[int]
    ) -> Tuple[int, int]:
        # When does a `dataloader` have a length?
        # 1. if its `dataset` is a map-style dataset (in which case, either the `sampler`
        #    length is used, or the `dataset`'s own implementation of `__len__`.
        # 2. if its `dataset` is an iterable dataset, AND has a `__len__` implemented.
        try:
            total_batches = len(dataloader) * num_epochs
        except TypeError:
            if num_steps is None:
                raise ValueError(
                    "When the dataloader has no length, `num_steps` should be provided."
                )
            total_batches = num_steps
            # If there is no length, then we train for one "epoch", for `num_steps` (
            # unless the dataset is depleted before `num_steps` is reached, which we
            # cannot know ahead of time, given that there is no `__len__` implemented).
            logger.warning(
                "Since no length could be calculated from the dataloader, `num_epochs` "
                "will be set to 1."
            )
            num_epochs = 1

        return total_batches, num_epochs


def compute_final_metrics(
    metrics: List[metrics_sdk.Metric],
) -> Mapping[str, metric_entry_sdk.MetricEntry]:
    """For the given metric objects, compute the final metrics, print them, and return the results.

    Final metrics are computed by calling the `compute` method on the passed `metrics`. Any float
    metrics entries returned by these functions will be converted to `MetricEntry`s, where the entry
    name will be set to the entry ID (dictionary key in the dictionary returned by `compute`).

    Args:
        metrics: Metric objects to process.
    Returns:
        All computed aggregate metric entries in the form of a dictionary mapping from metric IDs to
        metric entries.
    Raises:
        RuntimeError: If any of the metric entries produced have identical IDs or metadata.
    """
    metric_entries = {}
    for metric in metrics:
        # Compute aggregate results for this metric.
        summary = metric.compute()

        # Process metric entries and add them to the list of all entries.
        new_metric_entries = {}
        for metric_id, metric_entry in summary.items():
            if metric_id in metric_entries.keys():
                raise RuntimeError(f"Duplicate metric ID {metric_id}")

            if not isinstance(metric_entry, metric_entry_sdk.MetricEntry):
                metric_entry = metric_entry_sdk.MetricEntry(
                    group="", name=metric_id, value=metric_entry, unit=""
                )

            new_metric_entries[metric_id] = metric_entry

        metric_entries.update(new_metric_entries)

    duplicate_metadata = metric_entry_sdk.get_metric_entries_duplicate_metadata(
        metric_entries.values()
    )
    if duplicate_metadata:
        raise RuntimeError(
            "There are multiple metrics with the same metadata: "
            f"{duplicate_metadata}"
        )

    return metric_entries


def _format_metric_entries_grouped(
    metric_entries: Mapping[str, metric_entry_sdk.MetricEntry]
) -> str:
    # """Format multiple metric entries for printing, grouping them based on their entry group."""
    groups = {}
    for entry_id, entry in metric_entries.items():
        if entry.group not in groups:
            groups[entry.group] = {}

        groups[entry.group][entry_id] = entry

    output = ""
    for group, group_entries in groups.items():
        if group == "":
            output += "No group:\n"
        else:
            output += f"Group: {group}\n"
        output += "-----\n"

        for entry_id, entry in group_entries.items():
            output += f"{entry.name}"
            if entry.attributes:
                output += f" (attributes: {entry.attributes})"
            output += f": {entry.value}"
            if entry.unit:
                output += f" ({entry.unit})"
            output += "\n"
        output += "\n"

    return output


def function_accepts_arg(fn: Callable, arg_name: str) -> bool:
    """Helper function to help determine whether a function accepts a given named argument.

    Args:
        fn (Callable): Function or callable.
        arg_name (str): Argument name.

    Returns:
        (bool): Whether `fn` accepts `arg_name` as an input.
    """
    # Since `nn.Module` instances have `forward` wrapped in a generic
    # `__call__(self, inputs, **kwargs)`, we have to check the `forward` method for its signature
    # instead.
    if isinstance(fn, torch.nn.Module):
        fn = fn.forward
    signature = inspect.signature(fn)
    if arg_name not in signature.parameters:
        return False

    param = signature.parameters[arg_name]
    return param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)


def _has_trainable_params(module: torch.nn.Module):
    """Checks if the module has params with requires_grad=True` to be wrapped with DDP.

    We check if the module contains parameters that requires gradients, because DDP will raise an
    error if none of the parameters in the module require gradients.
    """
    for param in module.parameters():
        if param.requires_grad:
            return True
    return False


def _ensure_dataloader_iter_complete(dataloader_iter):
    # If the dataloader is implemented as a generator (using `yield` statements), then
    # the lines of code following the last `yield` statement will NOT be executed,
    # unless `next` is called again. However, that will almost always raise a
    # `StopIteration`.
    try:
        next(dataloader_iter)
    except StopIteration:
        # Expected, so do nothing.
        pass


def _set_callbacks_local_batch_size(dataloader, callbacks):
    local_batch_size = dataloader.batch_size
    # The `batch_size` attribute of the dataloader becomes `None` when using a batch sampler.
    if local_batch_size is None:
        batch_sampler = getattr(dataloader, "batch_sampler", None)
        local_batch_size = getattr(batch_sampler, "batch_size", None)
        if local_batch_size is None:
            logger.warning(
                "The dataloader's batch size is not set. Callbacks relying on the "
                "`local_batch_size` property may not function as intended. This is "
                "usually a sign that a `batch_sampler` was passed to the dataloader"
                " instead of a regular sampler. To fix this, consider adding a "
                "`batch_size` property to your `batch_sampler` implementation."
            )
    callbacks.local_batch_size = local_batch_size


def _set_epoch(dataloader, new_epoch):
    # In the case of torch's `DistributedSampler` or `IterableDataset`, this
    # affects the way samples are shuffled for an epoch. If not set, the samples
    # will always be seen in the same order. Note that, if
    # `persistent_workers=True` was provided to the dataloader, then this will have
    # no effect, since forked processes will not have the change reflected.
    if hasattr(dataloader, "dataloaders"):  # e.g., RoundRobinDataLoader
        dataloaders = dataloader.dataloaders
    else:
        dataloaders = [dataloader]
    for dataloader_ in dataloaders:
        if hasattr(dataloader_.sampler, "set_epoch"):
            dataloader_.sampler.set_epoch(new_epoch)
        if hasattr(dataloader_.dataset, "set_epoch"):
            dataloader_.dataset.set_epoch(new_epoch)
