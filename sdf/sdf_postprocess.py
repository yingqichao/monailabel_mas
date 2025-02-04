import torch
import numpy as np
from typing import List

def create_spherical_kernel(radius: int, device='cpu', sigma=0.5) -> torch.Tensor:
    """Create a 2D spherical kernel with 1s within given radius"""
    diameter = 2 * radius + 1
    y, x = torch.meshgrid(
        torch.arange(diameter, device=device) - radius,
        torch.arange(diameter, device=device) - radius,
        # torch.arange(diameter, device=device) - radius,
        indexing='ij'
    )
    distance = torch.sqrt(x.float()**2 + y.float()**2)
    kernel = (distance <= radius).float()
    # kernel = torch.sigmoid((radius - distance) / sigma)  # Soft threshold
    return kernel.unsqueeze(0).unsqueeze(0)  # (1,1,D,H,W)

def sdf_to_binary_mask(pred: torch.Tensor, threshold=0.5) -> torch.Tensor:
    """
    Convert SDF tensor to binary mask using belief region accumulation
    Args:
        pred: (B, C, D, H, W) tensor of SDF values
        threshold: Final threshold for binarization
    Returns:
        binary_mask: (B, C, D, H, W) tensor of 0s and 1s
    """
    device = pred.device
    BD, C, H, W = pred.shape
    
    # Initialize accumulation tensor
    accumulated = torch.zeros_like(pred)
    
    # Get unique radii (sorted descending)
    unique_radii = torch.unique(pred[pred != 0].int()).sort(descending=True)[0]
    # import pdb;pdb.set_trace()
    for radius in unique_radii:
        # Create mask for current radius
        radius_mask = (pred == radius).float()  # (B,C,D,H,W)
        sign = 1 if radius>0 else -1
        radius = abs(radius.item())
        radius = max(0, int(radius-1))
        
        
        # Create spherical kernel for this radius
        kernel = create_spherical_kernel(radius, device)
        
        
        # Convolve using grouped convolution for batch/channel independence
        conv_output = torch.nn.functional.conv2d(
            input=radius_mask,
            weight=kernel,
            padding=radius,
            groups=BD*C  # Treat each batch-channel as separate
        )
        conv_output *= sign
        
        # Accumulate results
        accumulated += conv_output
    
    # Normalize by maximum possible value (optional)
    # accumulated /= len(unique_radii)  # Uncomment for average
    
    # Threshold to get final binary mask
    binary_mask = (accumulated > threshold).float()
    
    return binary_mask

# Example usage
if __name__ == "__main__":
    # Sample 3D SDF prediction (B=1, C=1, D=5, H=5, W=5)
    pred = torch.tensor([[
        [
            [[0,0,0,0,0],
             [0,1,1,1,0],
             [0,1,6,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
            [[-3,0,0,0,0],
             [0,1,1,1,0],
             [0,1,2,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
            [[-4,0,0,0,0],
             [0,1,1,1,0],
             [0,1,0,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
        ]
    ]]).float().cuda().permute(0,1,3,4,2) #.reshape(3,1,5,5)  B C H W D
    print(pred.shape)
    binary_mask = torch.zeros_like(pred)
    for i in range(pred.shape[-1]):
        binary_mask[..., i] = sdf_to_binary_mask(pred[..., i], threshold=0.5)

        print(f"Final binary mask ({i}):\n", binary_mask[..., i])  # Show middle slice
