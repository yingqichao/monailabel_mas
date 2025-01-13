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

from monai.networks.blocks.convolutions import Convolution, ResidualUnit
from monai.networks.layers.factories import Act, Norm
from monai.networks.layers.simplelayers import SkipConnection
from antialiased_cnns import BlurPool
import torch.nn.functional as F


class WrapReshape(nn.Module):
    def __init__(self, dim=2, to_dim="batch", layer=nn.Identity(), in_channels=None, out_channels=None, stride=None, data_collection: list=None, batch_size=None, num_res_units=3):
        super(WrapReshape, self).__init__()
        self.data_collection = data_collection  # Store a reference to the main model
        self.layer = layer
        self.batch_size = batch_size
        self.dim = dim
        self.to_dim=to_dim

    def forward(self, x: torch.Tensor):
        # import pdb;pdb.set_trace()
        if self.dim==2 and self.batch_size!=x.shape[0] and self.to_dim!="batch":  ## 2p5d
            bd, c, h, w = x.shape
            # import pdb;pdb.set_trace()
            # x = x.permute(0, 4, 1, 2, 3).reshape(b*d, c, h, w)
            x = self.layer[0](x) # shape: b*d, c, 1
            x = x.reshape(self.batch_size, bd//self.batch_size, c).permute(0, 2, 1)
            return self.layer[1](x) # shape: b, c, 1
        elif x.dim()>4 and self.to_dim!="batch":
            b, c, h, w, d = x.shape
            x = x.permute(0, 4, 1, 2, 3).reshape(b*d, c, h, w)
            x = self.layer[0](x) # shape b*d, c, 1
            x = x.reshape(b, d, c).permute(0, 2, 1)
            return self.layer[1](x) # shape: b, c, 1
        elif x.dim()>4:
            b, c, h, w, d = x.shape
            x = x.permute(0, 4, 1, 2, 3).reshape(b*d, c, h, w)
            return self.layer[0](x)
        else:
            return self.layer[0](x)

class WrapLightweight3D(nn.Module):
    def __init__(self, layer, in_channels=None, out_channels=None, stride=None, data_collection: list=None, batch_size=None, num_res_units=1):
        super(WrapLightweight3D, self).__init__()
        self.data_collection = data_collection  # Store a reference to the main model
        self.layer = layer
        self.batch_size = batch_size
        self.conv1d = nn.Sequential(
                        *[ResidualUnit(
                            spatial_dims=3,
                            in_channels=out_channels, # if idx==0 else 2*out_channels,
                            out_channels=out_channels, # if idx!=num_res_units-1 else out_channels,
                            strides=1,
                            kernel_size=5,
                            subunits=1,
                            act=Act.PRELU,
                            norm=Norm.INSTANCE,
                            dropout=0.0,
                            bias=True,
                            adn_ordering="NDA",
                        )
                        for idx in range(num_res_units)]
                    )

    def forward(self, x):
        
        x = self.layer(x)
        b1, c1, h1, w1  = x.shape
        b, d = self.batch_size, b1//self.batch_size
        ## convert 2d to 3d
        x = x.reshape(b, d, c1, h1, w1).permute(0, 2, 3, 4, 1)  # from (b, d, c, h, w) to (b, c, h, w, d)
        ## enable residual learning
        x = self.conv1d(x)
        ## convert 3d to 2d 
        x = x.permute(0, 4, 1, 2, 3)  # from (b, c, h, w, d) to (b, d, c, h, w)
        x = x.reshape(b1, c1, h1, w1)
        if self.data_collection is not None:
            self.data_collection.append(x)

        return x

class Wrap2p5D(nn.Module):
    def __init__(self, layer, in_channels=None, out_channels=None, stride=None, data_collection: list=None, batch_size=None, num_res_units=2, pe=True):
        super(Wrap2p5D, self).__init__()
        self.data_collection = data_collection  # Store a reference to the main model
        self.layer = layer
        self.pe = pe
        self.batch_size = batch_size
        self.conv1d = nn.Sequential(
                        *[ResidualUnit(
                            spatial_dims=1,
                            in_channels=out_channels, # if idx==0 else 2*out_channels,
                            out_channels=out_channels, # if idx!=num_res_units-1 else out_channels,
                            strides=1,
                            kernel_size=5,
                            subunits=1,
                            act=Act.PRELU,
                            norm=Norm.INSTANCE,
                            dropout=0.0,
                            bias=True,
                            adn_ordering="NDA",
                        )
                        for idx in range(num_res_units)]
                    )
        if self.pe:
            self.slicewise_encoding = nn.Parameter(torch.randn(1, 1, 1, 1, self.batch_size))

    def forward(self, x):
        
        x = self.layer(x)
        b1, c1, h1, w1  = x.shape
        b, d = self.batch_size, b1//self.batch_size
        ## convert 2d to 3d
        x = x.reshape(b, d, c1, h1, w1)
        ## add positional encoding for slices
        if self.pe:
            x = x.permute(0, 2, 3, 4, 1)  # to (b, c, h, w, d)
            x = x + self.slicewise_encoding
            x = x.permute(0, 2, 3, 1, 4)  # to (b, h, w, c, d)
        else:
            x = x.permute(0, 3, 4, 2, 1)  # to (b, h, w, c, d)
        ## convert 3d to 1d for 1d conv in slice dimension (batch dimension does not affect)
        x = x.reshape(b*h1*w1, c1, d)
        x = self.conv1d(x)
        ## convert 1d to 2d 
        x = x.reshape(b, h1, w1, c1, d).permute(0, 4, 3, 1, 2)
        x = x.reshape(b1, c1, h1, w1)
        if self.data_collection is not None:
            self.data_collection.append(x)

        return x
    
class WrapDataCollection(nn.Module):
    def __init__(self, layer=nn.Identity(), in_channels=None, out_channels=None, stride=None, data_collection: list=None, **kwargs):
        super(WrapDataCollection, self).__init__()
        self.data_collection = data_collection  # Store a reference to the main model
        self.layer = layer

    def forward(self, x):
        x = self.layer(x)
        if self.data_collection is not None:
            self.data_collection.append(x)  # Collect output directly in the main model 
        return x


class WrapUpsample(nn.Module):
    def __init__(self, layer, in_channels=None, out_channels=None, stride=None, data_collection: list=None, **kwargs):
        super(WrapUpsample, self).__init__()
        if type(stride)==list:
            stride = stride[0]
        self.stride = stride
        self.layer = layer

    def forward(self, x):
        if self.stride>1:
            if len(x.shape)==4:
                ## 2d data
                x_out = F.interpolate(x, scale_factor=self.stride, mode='bilinear', align_corners=False) #self.blurpool(x)
            else:
                # blurpooled = torch.empty(tuple(new_shape),device=x.device)
                # maxpooled = torch.empty(tuple(new_shape),device=x.device)
                b, c, h, w, d = x.shape
                x = x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
                x = F.interpolate(x, scale_factor=self.stride, mode='bilinear', align_corners=False)
                _, _, h1, w1  = x.shape
                x_out = x.reshape(b, d, c, h1, w1).permute(0, 2, 3, 4, 1)

            out = self.layer(x_out) #(torch.cat([blurpooled, maxpooled], dim=1))  # Example operation
        else:
            out = self.layer(x)

        return out
    
class WrapDownsample(nn.Module):
    def __init__(self, layer, in_channels=None, out_channels=None, stride=None, data_collection: list=None, **kwargs):
        super(WrapDownsample, self).__init__()
        if type(stride)==list:
            stride = stride[0]
        self.stride = stride
        self.layer = layer

        # self.maxpool = nn.MaxPool2d(stride)
        # self.avgpool = nn.AvgPool2d(2)
        # if self.stride>1:
        #     self.blurpool = BlurPool(channel, stride=stride)
        # else:
        #     self.blurpool = nn.Identity()

    def forward(self, x):
        if self.stride>1:
            if len(x.shape)==4:
                ## 2d data
                x_out = F.interpolate(x, scale_factor=1/self.stride, mode='bilinear', align_corners=False) #self.blurpool(x)

            else:
                # blurpooled = torch.empty(tuple(new_shape),device=x.device)
                # maxpooled = torch.empty(tuple(new_shape),device=x.device)
                b, c, h, w, d = x.shape
                x = x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)
                x = F.interpolate(x, scale_factor=1/self.stride, mode='bilinear', align_corners=False)
                _, _, h1, w1  = x.shape
                x_out = x.reshape(b, d, c, h1, w1).permute(0, 2, 3, 4, 1)

            out = self.layer(x_out) #(torch.cat([blurpooled, maxpooled], dim=1))  # Example operation
        else:
            out = self.layer(x)

        return out
