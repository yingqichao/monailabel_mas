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

import logging
import os
from typing import Any, Dict, Optional, Union
import torch
import lib.infers
import lib.trainers

from monailabel.interfaces.config import TaskConfig
from monailabel.interfaces.tasks.infer_v2 import InferTask
from monailabel.interfaces.tasks.scoring import ScoringMethod
from monailabel.interfaces.tasks.strategy import Strategy
from monailabel.interfaces.tasks.train import TrainTask
from monailabel.tasks.activelearning.epistemic import Epistemic
from monailabel.tasks.scoring.dice import Dice
from monailabel.tasks.scoring.epistemic import EpistemicScoring
from monailabel.tasks.scoring.sum import Sum
from monailabel.utils.others.generic import download_file, strtobool

from modified_monai.utils.utils import (
    stitch_images, postprocess, copy_layer_params
)
from modified_monai.metrics.dce import DCE
# from seg_pancreas import (
#     seg_pancreas_base, #Batch_data, Inputs, Outputs, Labels
# )
from modified_monai.nets.util import (
    Wrap2p5D, WrapUpsample, WrapDownsample
)
from seg_pancreas import seg_pancreas_base
from seg_pancreas_2p5d import (seg_pancreas_2p5d, Args)

logger = logging.getLogger(__name__)


class SegmentationPNET(TaskConfig, seg_pancreas_2p5d):
    def __init__(self):
        TaskConfig.__init__(self)
        seg_pancreas_2p5d.__init__(self)

        self.epistemic_enabled = None
        self.epistemic_samples = None

    def init(self, name: str, model_dir: str, conf: Dict[str, str], planner: Any, **kwargs):
        print(f"[SegmentationPNET init] Calling Pseudo init...")
        TaskConfig.init(self, name, model_dir, conf, planner, **kwargs)
        print(f"[seg_pancreas_2p5d init] Calling Pseudo init...")
        seg_pancreas_2p5d.init(self, base_dir=model_dir)

        print(f"[lib.configs.SegmentationPNET] name is: {name}")                   # segmentation_pnet
        print(f"[lib.configs.SegmentationPNET] model_dir is: {model_dir}")         # /home/yingqichao/monailabel/apps/radiology/model
        print(f"[lib.configs.SegmentationPNET] conf is: {conf}")                   # {'models': 'segmentation_pnet'}
        
        ## update info
        self.model_dir = model_dir

        # Labels
        self.labels = {
            "PNET": 1,
            "pancreas_no_pnet": 2,
            "FP_PNET":3,
            "FP_PNET_slicewise": 4,
            "FP_pancreas_slicewise": 5,

        }

        """
        Model Files
        """
        model_name = "best_2p5d_default_1207pred_forcesave_59.pth"
        # model_name = "best_2p5d_default_1207pred_0.62806_0.61002_299.pth"



        self.path = [
            os.path.join(self.model_dir, model_name),  # pretrained
            os.path.join(self.model_dir, model_name),  # published ## high priority
        ]

        ## remove the ddp "module." prefix
        state_dict = torch.load(self.path[0], map_location="cpu")
        from collections import OrderedDict

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k  # Remove 'module.' prefix
            new_state_dict[name] = v

        torch.save(new_state_dict, self.path[0])

        for path in self.path:
            print(f"[lib.configs.SegmentationPNET] model path is: {path} {os.path.exists(path)}")  

        # Download PreTrained Model
        # if strtobool(self.conf.get("use_pretrained_model", "true")):
        #     url = f"{self.conf.get('pretrained_path', self.PRE_TRAINED_PATH)}"
        #     url = f"{url}/radiology_segmentation_unet_spleen_total_seg.pt"
        #     download_file(url, self.path[0])

        self.target_spacing = (1.0, 1.0, 1.0)  # target space for image
        # Setting ROI size - This is for the image padding
        self.roi_size = (448, 448, 32)
        

        # Network
        # from monai.networks.nets import UNet
        # self.network = UNet(
        #     spatial_dims=3,
        #     in_channels=1,
        #     out_channels=2,
        #     channels=[16, 32, 64, 128, 256],
        #     strides=[2, 2, 2, 2],
        #     num_res_units=2,
        #     norm="batch",
        # )
        from modified_monai.nets.Unet import UNet
        print(f"[lib.configs.SegmentationPNET] loading from modified_monai.nets.Unet import UNet ")
        self.network = UNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128, 256, 512),
            strides=(2, 2, 2, 2, 2),
            num_res_units=2,
            kernel_size=5,
            classification=[1,1,1],
            upsample_wrapper=WrapUpsample,
            downsample_wrapper=WrapDownsample,
            residual_wrapper=Wrap2p5D,
            batch_size=self.batch_size,
            detach_sub_task=self.args.detach_neg,
            metadata_classification=[] if not self.args.metadata else self.meta_key_words,
            predict_targets = {'main', 'pancreas'}
        )

        # Others
        self.epistemic_enabled = strtobool(conf.get("epistemic_enabled", "false"))
        self.epistemic_samples = int(conf.get("epistemic_samples", "5"))
        logger.info(f"EPISTEMIC Enabled: {self.epistemic_enabled}; Samples: {self.epistemic_samples}")

    def infer(self) -> Union[InferTask, Dict[str, InferTask]]:
        print("[PNET LOG] infer in configs triggered.")
        task: InferTask = lib.infers.SegmentationPNET(
            path=self.path,
            network=self.network,
            roi_size=self.roi_size,
            target_spacing=self.target_spacing,
            labels=self.labels,
            preload=strtobool(self.conf.get("preload", "false")),
            # skip_writer=True
        )
        return task

    def trainer(self) -> Optional[TrainTask]:
        output_dir = os.path.join(self.model_dir, self.name)
        load_path = self.path[0] if os.path.exists(self.path[0]) else self.path[1]

        task: TrainTask = lib.trainers.SegmentationPNET(
            model_dir=output_dir,
            network=self.network,
            roi_size=self.roi_size,
            target_spacing=self.target_spacing,
            description="Train Spleen Segmentation Model",
            load_path=load_path,
            publish_path=self.path[1],
            labels=self.labels,
            disable_meta_tracking=False,
        )
        return task

    def strategy(self) -> Union[None, Strategy, Dict[str, Strategy]]:
        strategies: Dict[str, Strategy] = {}
        if self.epistemic_enabled:
            strategies[f"{self.name}_epistemic"] = Epistemic()
        return strategies

    def scoring_method(self) -> Union[None, ScoringMethod, Dict[str, ScoringMethod]]:
        methods: Dict[str, ScoringMethod] = {
            "dice": Dice(),
            "sum": Sum(),
        }

        if self.epistemic_enabled:
            methods[f"{self.name}_epistemic"] = EpistemicScoring(
                model=self.path,
                network=UNet(
                    spatial_dims=3,
                    in_channels=1,
                    out_channels=2,
                    channels=[16, 32, 64, 128, 256],
                    strides=[2, 2, 2, 2],
                    num_res_units=2,
                    norm="batch",
                    dropout=0.2,
                ),
                transforms=lib.infers.SegmentationPNET(None).pre_transforms(),
                num_samples=self.epistemic_samples,
            )
        return methods
