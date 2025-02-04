import torch
import torch.nn.functional as F

def create_2d_circular_kernel(radius, sigma=0.5, device='cpu'):
    """Create differentiable circular kernel for 2D accumulation"""
    diameter = 2 * radius + 1
    y, x = torch.meshgrid(
        torch.arange(diameter, device=device) - radius,
        torch.arange(diameter, device=device) - radius,
        indexing='ij'
    )
    distance = torch.sqrt(x.float()**2 + y.float()**2)
    kernel = torch.sigmoid((radius - distance) / sigma)
    return kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

def planar_sdf_accumulation(pred_sdf, sigma=0.5):
    """
    Differentiable 2D planar accumulation for 5D input
    Args:
        pred_sdf: (B, C, H, W, D) tensor of SDF values
        sigma: controls softness of circular boundaries
    Returns:
        accumulated: (B, C, H, W, D) tensor in [0,1]
    """
    device = pred_sdf.device
    B, C, H, W, D = pred_sdf.shape
    
    # Reshape for 2D processing: (B*C*D, 1, H, W)
    pred_2d = pred_sdf.permute(0, 4, 1, 2, 3).reshape(-1, 1, H, W)
    accumulated = torch.zeros_like(pred_2d)
    
    # Get unique radii per batch/channel/depth
    radii = torch.unique(pred_2d.int()).sort(descending=True)[0]
    
    for radius in radii:
        radius_val = radius.item()
        if radius_val <= 0: continue
        
        # Create circular kernel
        kernel = create_2d_circular_kernel(radius_val, sigma, device)
        pad = radius_val
        
        # Differentiable masking per 2D slice
        radius_mask = torch.sigmoid((pred_2d - radius_val) * 10)
        
        # 2D convolution with circular kernel
        radius_mask = F.pad(radius_mask, (pad, pad, pad, pad), mode='constant')
        conv_out = F.conv2d(radius_mask, kernel, padding=0)
        
        # Decayed accumulation
        accumulated += conv_out #* torch.sigmoid(-radius_val/5)

    # Normalize and reshape back to original dimensions
    max_val = accumulated.max()
    normalized = accumulated / (max_val + 1e-8)
    return normalized.view(B, D, C, H, W).permute(0, 2, 3, 4, 1)  # (B, C, H, W, D)

if __name__ == "__main__":
    
    # Usage Example
    B, C, H, W, D = 1, 1, 5, 5, 3
    # pred_sdf = torch.randn(B, C, H, W, D, requires_grad=True)
    pred_sdf = torch.tensor([[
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
    ]], requires_grad=True).float().cuda().permute(0,1,3,4,2) #.reshape(3,1,5,5)  B C H W D
    # gt_mask = torch.randint(0, 2, (B, C, H, W, D)).float()
    gt_mask = torch.zeros_like(pred_sdf)

    # Process through differentiable 2D accumulation
    accumulated = planar_sdf_accumulation(pred_sdf)

    # Calculate BCE loss
    loss = F.binary_cross_entropy(accumulated, gt_mask)
    loss.backward()

    print("Input shape:", pred_sdf.shape)
    print("Output shape:", accumulated.shape)
    print("Loss:", loss.item())
    print("Gradients flow:", pred_sdf.grad.abs().sum().item() > 0)
