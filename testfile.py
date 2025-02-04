import torch
import numpy as np
from typing import List

def create_spherical_kernel(radius: int, device='cpu') -> torch.Tensor:
    """Create a 3D spherical kernel with 1s within given radius"""
    diameter = 2 * radius + 1
    z, y, x = torch.meshgrid(
        torch.arange(diameter, device=device) - radius,
        torch.arange(diameter, device=device) - radius,
        torch.arange(diameter, device=device) - radius,
        indexing='ij'
    )
    distance = torch.sqrt(x.float()**2 + y.float()**2 + z.float()**2)
    kernel = (distance <= radius).float()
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
    B, C, D, H, W = pred.shape
    
    # Initialize accumulation tensor
    accumulated = torch.zeros_like(pred)
    
    # Get unique radii (sorted descending)
    unique_radii = torch.unique(pred[pred > 0].int()).sort(descending=True)[0]
    
    for radius in unique_radii:
        radius = radius.item()
        
        # Create spherical kernel for this radius
        kernel = create_spherical_kernel(radius, device)
        
        # Create mask for current radius
        radius_mask = (pred == radius).float()  # (B,C,D,H,W)
        
        # Convolve using grouped convolution for batch/channel independence
        conv_output = torch.nn.functional.conv3d(
            input=radius_mask,
            weight=kernel,
            padding=radius,
            groups=B*C  # Treat each batch-channel as separate
        )
        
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
             [0,1,3,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
            [[0,0,0,0,0],
             [0,1,1,1,0],
             [0,1,3,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
            [[0,0,0,0,0],
             [0,1,1,1,0],
             [0,1,3,1,0],
             [0,1,1,1,0],
             [0,0,0,0,0]],
        ]
    ]]).float().cuda()

    binary_mask = sdf_to_binary_mask(pred, threshold=0.5)
    print("Final binary mask:\n", binary_mask[0,0,2])  # Show middle slice
