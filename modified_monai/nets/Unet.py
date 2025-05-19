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

from __future__ import annotations

import warnings
from collections.abc import Sequence

import torch
import torch.nn as nn
from typing import List, Dict
from monai.networks.blocks.convolutions import (
    ResidualUnit #, Convolution
)
from monai.networks.layers.factories import Act, Norm
from monai.networks.layers.simplelayers import SkipConnection
from antialiased_cnns import BlurPool
import torch.nn.functional as F
from modified_monai.nets.util import (
    WrapDownsample, Wrap2p5D, WrapUpsample, WrapDataCollection, WrapReshape
)
from monai.data.meta_tensor import MetaTensor
from modified_monai.nets.convolutions import Convolution
from monai.networks.nets import diffusion_model_unet, spade_diffusion_model_unet, basic_unetplusplus

__all__ = ["UNet", "Unet"]

class UNet(nn.Module):
    """
    Enhanced version of UNet which has residual units implemented with the ResidualUnit class.
    The residual part uses a convolution to change the input dimensions to match the output dimensions
    if this is necessary but will use nn.Identity if not.
    Refer to: https://link.springer.com/chapter/10.1007/978-3-030-12029-0_40.

    Each layer of the network has a encode and decode path with a skip connection between them. Data in the encode path
    is downsampled using strided convolutions (if `strides` is given values greater than 1) and in the decode path
    upsampled using strided transpose convolutions. These down or up sampling operations occur at the beginning of each
    block rather than afterwards as is typical in UNet implementations.

    To further explain this consider the first example network given below. This network has 3 layers with strides
    of 2 for each of the middle layers (the last layer is the bottom connection which does not down/up sample). Input
    data to this network is immediately reduced in the spatial dimensions by a factor of 2 by the first convolution of
    the residual unit defining the first layer of the encode part. The last layer of the decode part will upsample its
    input (data from the previous layer concatenated with data from the skip connection) in the first convolution. this
    ensures the final output of the network has the same shape as the input.

    Padding values for the convolutions are chosen to ensure output sizes are even divisors/multiples of the input
    sizes if the `strides` value for a layer is a factor of the input sizes. A typical case is to use `strides` values
    of 2 and inputs that are multiples of powers of 2. An input can thus be downsampled evenly however many times its
    dimensions can be divided by 2, so for the example network inputs would have to have dimensions that are multiples
    of 4. In the second example network given below the input to the bottom layer will have shape (1, 64, 15, 15) for
    an input of shape (1, 1, 240, 240) demonstrating the input being reduced in size spatially by 2**4.

    Args:
        spatial_dims: number of spatial dimensions.
        in_channels: number of input channels.
        out_channels: number of output channels.
        channels: sequence of channels. Top block first. The length of `channels` should be no less than 2.
        strides: sequence of convolution strides. The length of `stride` should equal to `len(channels) - 1`.
        kernel_size: convolution kernel size, the value(s) should be odd. If sequence,
            its length should equal to dimensions. Defaults to 3.
        up_kernel_size: upsampling convolution kernel size, the value(s) should be odd. If sequence,
            its length should equal to dimensions. Defaults to 3.
        num_res_units: number of residual units. Defaults to 0.
        act: activation type and arguments. Defaults to PReLU.
        norm: feature normalization type and arguments. Defaults to instance norm.
        dropout: dropout ratio. Defaults to no dropout.
        bias: whether to have a bias term in convolution blocks. Defaults to True.
            According to `Performance Tuning Guide <https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html>`_,
            if a conv layer is directly followed by a batch norm layer, bias should be False.
        adn_ordering: a string representing the ordering of activation (A), normalization (N), and dropout (D).
            Defaults to "NDA". See also: :py:class:`monai.networks.blocks.ADN`.

    Examples::

        from monai.networks.nets import UNet

        # 3 layer network with down/upsampling by a factor of 2 at each layer with 2-convolution residual units
        net = UNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=(4, 8, 16),
            strides=(2, 2),
            num_res_units=2
        )

        # 5 layer network with simple convolution/normalization/dropout/activation blocks defining the layers
        net=UNet(
            spatial_dims=2,
            in_channels=1,
            out_channels=1,
            channels=(4, 8, 16, 32, 64),
            strides=(2, 2, 2, 2),
        )

    Note: The acceptable spatial size of input data depends on the parameters of the network,
        to set appropriate spatial size, please check the tutorial for more details:
        https://github.com/Project-MONAI/tutorials/blob/master/modules/UNet_input_size_constrains.ipynb.
        Typically, when using a stride of 2 in down / up sampling, the output dimensions are either half of the
        input when downsampling, or twice when upsampling. In this case with N numbers of layers in the network,
        the inputs must have spatial dimensions that are all multiples of 2^N.
        Usually, applying `resize`, `pad` or `crop` transforms can help adjust the spatial size of input data.

    """

    def __init__(
        self,
        spatial_dims: int,
        input_dims: int,
        in_channels: int,
        out_channels: int,
        channels: Sequence[int] = (16, 32, 64, 128, 256, 512),
        strides: Sequence[int] = 2,
        kernel_size: Sequence[int] | int = 3,
        up_kernel_size: Sequence[int] | int = 3,
        num_res_units: int = 0,
        act: tuple | str = Act.PRELU,
        norm: tuple | str = Norm.INSTANCE,
        dropout: float = 0.0,
        bias: bool = True,
        adn_ordering: str = "NDA",
        classification: list = [],
        dilation: int = 1,
        upsample_wrapper=WrapUpsample,
        downsample_wrapper=WrapDownsample,
        residual_wrapper=WrapDataCollection,
        batch_size=None,
        detach_sub_task=False,
        metadata_classification: list = [],
        predict_targets: set = {'main'},
        lowres_prediction: bool = False,
        fuse_all: bool = False,
        pe: bool = False,
        enable_hack: bool = False, ### this hack is only for G-phase and lymph please remove in the future!
    ) -> None:
        super().__init__()
        self.output_encoder = []
        self.output_decoder = []
        self.dilation = dilation # if self.dimensions==2 else [dilation, dilation, 1]
        self.upsample_wrapper = upsample_wrapper
        self.downsample_wrapper = downsample_wrapper
        self.residual_wrapper = residual_wrapper
        self.batch_size = batch_size
        self.detach_sub_task = detach_sub_task
        self.predict_targets = predict_targets
        self.lowres_prediction = lowres_prediction
        self.pe = pe

        if len(channels) < 2:
            raise ValueError("the length of `channels` should be no less than 2.")
        delta = len(strides) - (len(channels) - 1)
        if delta < 0:
            raise ValueError("the length of `strides` should equal to `len(channels) - 1`.")
        if delta > 0:
            warnings.warn(f"`len(strides) > len(channels) - 1`, the last {delta} values of strides will not be used.")
        if isinstance(kernel_size, Sequence) and len(kernel_size) != spatial_dims:
            raise ValueError("the length of `kernel_size` should equal to `dimensions`.")
        if isinstance(up_kernel_size, Sequence) and len(up_kernel_size) != spatial_dims:
            raise ValueError("the length of `up_kernel_size` should equal to `dimensions`.")

        self.dimensions = spatial_dims
        self.input_dims = input_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.strides = strides
        self.kernel_size = kernel_size
        self.up_kernel_size = up_kernel_size
        self.num_res_units = num_res_units
        self.act = act
        self.norm = norm
        self.dropout = dropout
        self.bias = bias
        self.adn_ordering = adn_ordering
        self.fuse_all = fuse_all
        self.enable_hack = enable_hack

        def _create_block(
            inc: int, outc: int, channels: Sequence[int], strides: Sequence[int], is_top: bool
        ) -> nn.Module:
            """
            Builds the UNet structure from the bottom up by recursing down to the bottom block, then creating sequential
            blocks containing the downsample path, a skip connection around the previous block, and the upsample path.

            Args:
                inc: number of input channels.
                outc: number of output channels.
                channels: sequence of channels. Top block first.
                strides: convolution stride.
                is_top: True if this is the top block.
            """
            c = channels[0]
            s = strides[0]
            layers = []

            down = self._get_down_layer(inc, c, s, is_top, data_collection=self.output_encoder)  # create layer in downsampling path
            layers.append(down)
            subblock: nn.Module

            if len(channels) > 2:
                subblock = _create_block(c, c, channels[1:], strides[1:], False)  # continue recursion down
                upc = c * 2
            else:
                # the next layer is the bottom so stop recursion, create the bottom layer as the sublock for this layer
                subblock = self._get_bottom_layer(c, channels[1])
                upc = c + channels[1]
            layers.append(subblock)
            
            no_res = False
            if outc==self.out_channels:
                ## skip resblock in the last block
                outc = self.channels[0]
                no_res = True

            up = self._get_up_layer(upc, outc, s, is_top, data_collection=self.output_decoder,
                                    no_res=no_res)  # create layer in upsampling path
            layers.append(up)

            return self._get_connection_block(*layers)

        """
        backbone: feature extraction
        """
        self.model = _create_block(in_channels, out_channels, self.channels, self.strides, True)
        
        """
        final layer: independent according to tasks
        """
        self.prediction_layer = self._get_final_layer(self.channels[0], out_channels, 1, True, data_collection=None)
        if self.lowres_prediction:
            self.lowres_prediction_layer = nn.ModuleList(
                [self._get_final_layer(self.channels[idx], out_channels, 1, True, data_collection=None) 
                for idx in range(3, -1, -1)]
            )

        """
        binary classification for pos/neg in the below
        """
        print("[MODEL CONSTRUCT] creating submodule for posneg class")
        self.classification = classification
        self.class_channels = self.channels[0]
        if len(self.classification)>0:
            ds_blocks = []
            for idx_subclass in range(4):
                ds_blocks.append(
                    Convolution(
                        self.dimensions,
                        self.class_channels*(2**(idx_subclass)),
                        self.class_channels*(2**(idx_subclass+1)),
                        strides=2 if self.dimensions<3 else [2,2,1],
                        kernel_size=self.kernel_size,
                        act=self.act,
                        norm=self.norm,
                        dropout=self.dropout,
                        bias=self.bias,
                        adn_ordering=self.adn_ordering,
                    )
                )
                if isinstance(self.residual_wrapper, Wrap2p5D):
                    print("[DEBUG] we add Wrap2p5D in downsample layers for aux classification task.")
                    ds_blocks.append(
                        Wrap2p5D(
                            layer=nn.Identity(),
                            in_channels=self.class_channels*(2**(idx_subclass+1)),
                            out_channels=self.class_channels*(2**(idx_subclass+1)),
                            batch_size=self.batch_size,
                            num_res_units=1
                        )
                    )

            self.aux_pos_neg_class_mlp = nn.ModuleList([])
            for idx in range(len(self.classification)):
                self.aux_pos_neg_class_mlp.append(
                            nn.Sequential(
                                *ds_blocks,
                                WrapReshape(
                                    dim=self.dimensions, 
                                    layer=[
                                        nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(1, 1)),nn.Flatten(),),
                                    ],
                                    batch_size=self.batch_size
                                ),
                                
                                nn.Linear(self.class_channels*(2**4), self.class_channels),
                                nn.SiLU(),
                                nn.Linear(self.class_channels, self.classification[idx]),
                                # nn.Sigmoid()
                            )
                        )
        """
        for metadata
        """
        print("[MODEL CONSTRUCT] creating submodule for metadata")
        self.metadata_classification = metadata_classification
        self.meta_class_channels = self.channels[0]
        if len(self.metadata_classification)>0:
            ds_blocks = []
            for idx_subclass in range(4):
                ds_blocks.append(
                    Convolution(
                        self.dimensions,
                        self.class_channels*(1**(idx_subclass)),
                        self.class_channels*(1**(idx_subclass+1)),
                        strides=2 if self.dimensions<3 else [2,2,1],
                        kernel_size=self.kernel_size,
                        act=self.act,
                        norm=self.norm,
                        dropout=self.dropout,
                        bias=self.bias,
                        adn_ordering=self.adn_ordering,
                    )
                )
                if isinstance(self.residual_wrapper, Wrap2p5D):
                    print("[DEBUG] we add Wrap2p5D in downsample layers for aux classification task.")
                    ds_blocks.append(
                        Wrap2p5D(
                            layer=nn.Identity(),
                            in_channels=self.class_channels*(1**(idx_subclass+1)),
                            out_channels=self.class_channels*(1**(idx_subclass+1)),
                            batch_size=self.batch_size,
                            num_res_units=1
                        )
                    )

            self.aux_meta_class_mlp = nn.Sequential(
                                *ds_blocks,  ## downsampling blocks
                                WrapReshape(
                                    dim=self.dimensions, 
                                    layer=[
                                        nn.Sequential(nn.AdaptiveAvgPool2d(output_size=(1, 1)),nn.Flatten(),),
                                        nn.Sequential(nn.AdaptiveAvgPool1d(output_size=(1)),nn.Flatten(),),
                                        ],
                                    batch_size=self.batch_size,
                                    to_dim="channel"
                                )
                            )

            self.aux_metadata_characteristics_imagebackbone = nn.ModuleDict({
                item[0]: nn.Sequential(
                    nn.Linear(self.meta_class_channels*(1**4), self.meta_class_channels),
                    nn.SiLU(),
                ) for item in metadata_classification
            })

            self.aux_metadata_characteristics_final = nn.ModuleDict({
                item[0]: nn.Sequential(
                    nn.Linear(self.meta_class_channels+int(item[2]), int(item[2])),
                    nn.SiLU(),
                    nn.Linear(int(item[2]), int(item[1])),
                ) for item in metadata_classification
            })


            #### hack only for G-phase and lymph please remove in the future!
            if self.enable_hack:
                self.aux_metadata_characteristics_direct = nn.ModuleDict({
                    item[0]: nn.Sequential(
                        nn.Linear(int(item[2]), int(item[2])),
                        nn.SiLU(),
                        nn.Linear(int(item[2]), int(item[1])),
                    ) for item in metadata_classification
                })

        """
        for fuse layer
        """
        self.lowres_refine_layer = nn.ModuleList([
            Convolution(
                    self.dimensions,
                    self.channels[0]*(2**idx_ref),
                    self.channels[0],
                    strides=1, #strides,
                    kernel_size=1,
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    adn_ordering=self.adn_ordering,
                ) for idx_ref in range(2,-1,-1)])
        self.fuse_layer = Convolution(
                        self.dimensions,
                        self.channels[0]+self.channels[0]+self.channels[0]+self.channels[0],
                        self.channels[0],
                        strides=1, #strides,
                        kernel_size=1,
                        act=self.act,
                        norm=self.norm,
                        dropout=self.dropout,
                        bias=self.bias,
                        adn_ordering=self.adn_ordering,
                    )
        """
        positional encoding for slice information as supplement to 2d
        """
        if self.pe:
            self.slicewise_encoding = nn.Parameter(torch.randn(1, 1, 1, 1, self.batch_size))
        """
        print model for investigation
        """
        # print("---------- model summary -------------")
        # print(self)
        # print("--------------------------------------")

    def _get_connection_block(self, down_path: nn.Module, subblock: nn.Module, up_path: nn.Module) -> nn.Module:
        """
        Returns the block object defining a layer of the UNet structure including the implementation of the skip
        between encoding (down) and decoding (up) sides of the network.

        Args:
            down_path: encoding half of the layer
            up_path: decoding half of the layer
            subblock: block defining the next layer in the network.
        Returns: block for this layer: `nn.Sequential(down_path, SkipConnection(subblock), up_path)`
        """
        return nn.Sequential(down_path, SkipConnection(subblock), up_path)

    def _get_down_layer(self, in_channels: int, out_channels: int, strides: int, is_top: bool, data_collection: list=None) -> nn.Module:
        """
        Returns the encoding (down) part of a layer of the network. This typically will downsample data at some point
        in its structure. Its output is used as input to the next layer down and is concatenated with output from the
        next layer to form the input for the decode (up) part of the layer.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            strides: convolution stride.
            is_top: True if this is the top block.
        """

        """
        strides are replaced by maxpool+avgpool
        in_channels are replaced by 2*in_channels as we use maxpool+blurpool
        """
        conv: Convolution | nn.Sequential # mod: nn.Module
        ru = None
        if self.num_res_units > 0:
            ru = self.residual_wrapper(
                    layer=nn.Sequential(
                        *[ResidualUnit(
                            self.dimensions,
                            in_channels if idx==0 else out_channels,
                            out_channels,
                            strides=1, #strides,
                            kernel_size=self.kernel_size,
                            subunits=1, #self.num_res_units,
                            act=self.act,
                            norm=self.norm,
                            dropout=self.dropout,
                            bias=self.bias,
                            adn_ordering=self.adn_ordering,
                            dilation=self.dilation**(idx) if self.dimensions==2 else [self.dilation**(idx),self.dilation**(idx),1],
                        )
                        for idx in range(self.num_res_units)],
                ),
                data_collection=data_collection, #self.output_encoder
                in_channels=in_channels,
                out_channels=out_channels,
                stride=strides,
                batch_size=self.batch_size,
            )
        
        conv = self.downsample_wrapper(
                layer=Convolution(
                    self.dimensions,
                    out_channels,
                    out_channels,
                    strides=1, #strides,
                    kernel_size=self.kernel_size,
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    adn_ordering=self.adn_ordering,
                    ),
                data_collection=data_collection,
                in_channels=in_channels,
                out_channels=out_channels,
                stride=strides,
                batch_size=self.batch_size,
            )
        
        return conv if ru is None else nn.Sequential(ru, conv)

    def _get_bottom_layer(self, in_channels: int, out_channels: int) -> nn.Module:
        """
        Returns the bottom or bottleneck layer at the bottom of the network linking encode to decode halves.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
        """
        return self._get_down_layer(in_channels, out_channels, 1, False, data_collection=self.output_decoder)

    def _get_up_layer(self, in_channels: int, out_channels: int, strides: int, is_top: bool, data_collection: list=None, no_res=False) -> nn.Module:
        """
        Returns the decoding (up) part of a layer of the network. This typically will upsample data at some point
        in its structure. Its output is used as input to the next layer up.

        Args:
            in_channels: number of input channels.
            out_channels: number of output channels.
            strides: convolution stride.
            is_top: True if this is the top block.
        """

        """
        replace convT with bilinear upsample+conv
        """
        conv: Convolution | nn.Sequential

        wrapper1 = self.upsample_wrapper
        wrapper2 = self.residual_wrapper

        conv = wrapper1(
            layer=Convolution(
            self.dimensions,
            in_channels,
            out_channels,
            strides=1, #strides,
            kernel_size=self.up_kernel_size,
            act=self.act,
            norm=self.norm,
            dropout=self.dropout,
            bias=self.bias,
            conv_only=is_top and self.num_res_units == 0,
            is_transposed=True,
            adn_ordering=self.adn_ordering,
             ),
            data_collection=data_collection, 
            in_channels=in_channels,
            out_channels=out_channels,
            stride=strides,
            batch_size=self.batch_size,               
        )

        if not no_res and self.num_res_units > 0:
            ru = wrapper2(
                layer=ResidualUnit(
                    self.dimensions,
                    out_channels, # originally out_channels
                    out_channels,
                    strides=1,
                    kernel_size=self.kernel_size,
                    subunits=1,   # originally 1
                    act=self.act,
                    norm=self.norm,
                    dropout=self.dropout,
                    bias=self.bias,
                    last_conv_only=is_top,
                    adn_ordering=self.adn_ordering,
                    ),
                data_collection=data_collection, 
                in_channels=in_channels,
                out_channels=out_channels,
                stride=strides,
                batch_size=self.batch_size,               
            )
            conv = nn.Sequential(conv, ru)
        else:
            ## further wrap a data collection layer
            conv = WrapDataCollection(
                layer=conv,
                data_collection=data_collection
            )
        
        return conv
    

    """
    layers for prediction
    """
    def _get_final_layer(self, in_channels: int, out_channels: int, strides: int, is_top: bool, data_collection: list=None) -> nn.Module:
        print(f"predicts: {self.predict_targets}")
        rus = nn.ModuleDict({
            name: self.residual_wrapper(
                layer=nn.Sequential(
                        *[ResidualUnit(
                            self.dimensions,
                            in_channels, # originally out_channels
                            in_channels,
                            strides=1,
                            kernel_size=self.kernel_size,
                            subunits=1,   # originally 1
                            act=self.act,
                            norm=self.norm,
                            dropout=self.dropout,
                            bias=self.bias,
                            last_conv_only=is_top,
                            adn_ordering=self.adn_ordering,
                        ) for _ in range(self.num_res_units)],
                        Convolution(
                            self.dimensions,
                            in_channels,
                            out_channels,
                            strides=1, #strides,
                            kernel_size=self.kernel_size,
                            act=self.act,
                            norm=self.norm,
                            dropout=self.dropout,
                            bias=self.bias,
                            conv_only=is_top,
                            adn_ordering=self.adn_ordering,
                            )
                    ),
                data_collection=data_collection, 
                in_channels=out_channels,
                out_channels=out_channels,
                stride=strides,
                batch_size=self.batch_size,               
            )
            for name in self.predict_targets}
        )
        
        return rus
    
    def convert_shape(self, x_masks):
        if self.input_dims==3 and self.dimensions==2:
            bs, c, h, w = x_masks.shape
            b, s = self.batch_size, bs//self.batch_size
            x_masks = x_masks.reshape(b, s, c, h, w).permute(0, 2, 3, 4, 1)
        # elif self.input_dims==2 and self.dimensions==3:
        #     b1, c1, h1, w1, d1  = x_masks.shape
        #     x_masks = x_masks.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)
        return x_masks

    def forward(self, x: torch.Tensor, test=False, predict_targets: set=None,
                subtask_input=None, aux_input: Dict[str, torch.Tensor]=None) -> torch.Tensor:
        """
        permute 5d (b, c, h, w, s) into 4d (b*s, c, h, w) is done in model
        """
        b1, c1, h1, w1, d1  = x.shape
        aux_output = {}
        x_masks = {}
        if subtask_input is None:
            if self.pe:
                x = x + self.slicewise_encoding

            if self.dimensions<3:
                x = x.permute(0, 4, 1, 2, 3).reshape(b1*d1, c1, h1, w1)

            if predict_targets is None:
                predict_targets = self.predict_targets

            self.output_encoder.clear()
            self.output_decoder.clear()
            x = self.model(x)
            """
            lowres shape -> output_decoder: 512*12*12, {{128*24*24, 64*48*48, 32*96*96, 16*192*192}}, 16*384*384
            """
            if self.fuse_all:
                ## ref: https://blog.csdn.net/yumaomi/article/details/125376320
                assert not self.lowres_prediction, "cannot use fuse_all and lowres_prediction the same time!"
                lowres_input = self.output_decoder[2:-1]
                fuse_features = [x]
                for idx in range(len(lowres_input)): 
                    feat_up = self.lowres_refine_layer[idx](lowres_input[idx])
                    feat_up = F.interpolate(feat_up, x.shape[-2:], mode="bilinear", align_corners=False)
                    fuse_features.append(feat_up)
                
                x = torch.cat(fuse_features, dim=1) ## typically shaped (96, 16, 384, 384)
                aux_output["subtask_input"] = x
                x = self.fuse_layer(x)
                subtask_input = x
                

            elif self.lowres_prediction:
                lowres_input = self.output_decoder[1:-1]
                lowres_predictions = []
                for idx in range(len(lowres_input)): 
                    prediction_layer = self.lowres_prediction_layer[idx]
                    x_masks: dict = {
                        name: self.convert_shape(prediction_layer[name](lowres_input[idx]))
                        for name in predict_targets
                    }
                    lowres_predictions.append(x_masks)
            
                aux_output["lowres_predictions"] = lowres_predictions

                subtask_input = None

            # import pdb;pdb.set_trace()

            """
            independent last layers for different tasks
            """
            # import pdb;pdb.set_trace()
            x_masks: dict = {
                name: self.convert_shape(self.prediction_layer[name](x))
                for name in predict_targets
            }

        else:
            ### directly use the hierarchical features from the backbone
            subtask_input = self.fuse_layer(subtask_input)


        
        ## training mode
        if len(self.classification)>0:
            # import pdb;pdb.set_trace()
            classification = []
            for idx in range(len(self.classification)):
                # subtask_input = self.output_decoder[-1]
                # subtask_input = subtask_input #.detach() if self.detach_sub_task else subtask_input
                classification.append(self.aux_pos_neg_class_mlp[idx](subtask_input))
            # return x, classification
            aux_output["pos_neg"] = classification

        if len(self.metadata_classification)>0:
            # import pdb;pdb.set_trace()
            # subtask_input = self.output_decoder[-1]
            # subtask_input = subtask_input.detach() if self.detach_sub_task else subtask_input
            # import pdb;pdb.set_trace()
            aux_mlp_feat = self.aux_meta_class_mlp(subtask_input)
            metadata_classification, metadata_classification_direct = {}, {}
            for name in self.aux_metadata_characteristics_imagebackbone:
                ### downsample image features
                metaclass_input = self.aux_metadata_characteristics_imagebackbone[name](aux_mlp_feat)
                ### concatenate it with aux info
                if name in aux_input:
                    metaclass_input = torch.cat([aux_input[name], metaclass_input], dim=1)
                else:
                    metaclass_input = metaclass_input
                ### final one-layered mlp
                metadata_classification[name] = self.aux_metadata_characteristics_final[name](metaclass_input)
                if self.enable_hack:
                    metadata_classification_direct[name] = self.aux_metadata_characteristics_direct[name](aux_input[name])
            # return x, classification
            aux_output["meta"] = metadata_classification
            aux_output["meta_direct"] = metadata_classification_direct


        return x_masks, aux_output


Unet = UNet
