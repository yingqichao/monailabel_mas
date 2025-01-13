import torch
import torch.nn as nn
from typing import Sequence, Union, Tuple
from monai.networks.blocks import Convolution
from monai.networks.layers.factories import Act, Norm
from monai.utils import ensure_tuple_rep

class NNUnetBlock(nn.Module):
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[Sequence[int], int] = 3,
        stride: Union[Sequence[int], int] = 1,
        norm_name: Union[Tuple, str] = "INSTANCE",
        act_name: Union[Tuple, str] = "LEAKYRELU",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv1 = Convolution(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            strides=stride,
            act=act_name,
            norm=norm_name,
            dropout=dropout,
        )
        self.conv2 = Convolution(
            spatial_dims,
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            strides=1,
            act=act_name,
            norm=norm_name,
            dropout=dropout,
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class NNUnet(nn.Module):
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        features: Sequence[int] = (32, 64, 128, 256, 320, 320),
        kernel_size: Union[Sequence[int], int] = 3,
        strides: Sequence[int] = (2, 2, 2, 2, 2),
        norm_name: str = "INSTANCE",
        act_name: str = "LEAKYRELU",
        dropout: float = 0.0,
        num_res_units: int = 0,
        data_collection: list = None,
        batch_size: int = None
    ):
        super().__init__()
        self.data_collection = data_collection
        self.batch_size = batch_size
        
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        
        # Encoder path
        in_ch = in_channels
        for feat in features:
            encoder = NNUnetBlock(
                spatial_dims,
                in_ch,
                feat,
                kernel_size,
                1,
                norm_name,
                act_name,
                dropout
            )
            self.encoders.append(encoder)
            in_ch = feat
            
        # Decoder path
        for feat in reversed(features[:-1]):
            decoder = NNUnetBlock(
                spatial_dims,
                feat * 2,
                feat,
                kernel_size,
                1,
                norm_name,
                act_name,
                dropout
            )
            self.decoders.append(decoder)
            self.upsamples.append(nn.Upsample(scale_factor=2, mode='bilinear'))
            
        # Output layer
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
        
    def forward(self, x):
        # Store encoder outputs for skip connections
        encoder_outputs = []
        
        # Encoder path
        for encoder in self.encoders:
            x = encoder(x)
            encoder_outputs.append(x)
            x = nn.MaxPool2d(kernel_size=2)(x)
            
        # Reverse encoder outputs for decoder path
        encoder_outputs.reverse()
        
        # Remove last encoder output as it's already used
        x = encoder_outputs[0]
        encoder_outputs = encoder_outputs[1:]
        
        # Decoder path
        for decoder, upsample, skip in zip(self.decoders, self.upsamples, encoder_outputs):
            x = upsample(x)
            x = torch.cat([x, skip], dim=1)
            x = decoder(x)
            
        # Final convolution
        x = self.final_conv(x)
        
        if self.data_collection is not None:
            self.data_collection.append(x)
            
        return x