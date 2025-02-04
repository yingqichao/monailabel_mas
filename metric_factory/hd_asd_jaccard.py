import numpy as np
import torch
from medpy.metric.binary import hd, hd95, asd

def compute_3d_metrics(pred_mask, gt_mask, voxelspacing=(1,1,1)):
    """
    Compute HD, HD95, and ASD for 3D segmentation masks
    Args:
        pred_mask: (B, C, H, W, S) tensor
        gt_mask: (B, C, H, W, S) tensor
        voxelspacing: tuple with 3 elements for spatial resolution
    Returns:
        metrics: dict of (B, C) arrays containing metrics
    """
    device = pred_mask.device
    B, C = pred_mask.shape[:2]
    
    # Convert to numpy and threshold at 0.5
    pred_np = (pred_mask.cpu().numpy() > 0.5).astype(np.uint8)
    gt_np = (gt_mask.cpu().numpy() > 0.5).astype(np.uint8)
    
    # Initialize metrics
    metrics = {
        'hd': np.zeros((B, C)),
        'hd95': np.zeros((B, C)),
        'asd': np.zeros((B, C))
    }
    
    for b in range(B):
        for c in range(C):
            pred_vol = pred_np[b, c]
            gt_vol = gt_np[b, c]
            
            # Skip empty cases
            if np.all(pred_vol == gt_vol):
                metrics['hd'][b,c] = 0.0
                metrics['hd95'][b,c] = 0.0
                metrics['asd'][b,c] = 0.0
                continue
                
            if np.sum(pred_vol) == 0 or np.sum(gt_vol) == 0:
                # Handle empty predictions
                metrics['hd'][b,c] = np.nan
                metrics['hd95'][b,c] = np.nan
                metrics['asd'][b,c] = np.nan
                continue
                
            try:
                metrics['hd'][b,c] = hd(pred_vol, gt_vol, voxelspacing)
                metrics['hd95'][b,c] = hd95(pred_vol, gt_vol, voxelspacing)
                metrics['asd'][b,c] = asd(pred_vol, gt_vol, voxelspacing)
            except:
                metrics['hd'][b,c] = np.nan
                metrics['hd95'][b,c] = np.nan
                metrics['asd'][b,c] = np.nan
    
    # Convert back to torch tensors
    return {k: torch.from_numpy(v).to(device) for k,v in metrics.items()}


def compute_jaccard(pred_mask, gt_mask, eps=1e-7):
    """
    Compute Jaccard Index (IoU) for 3D masks
    Args:
        pred_mask: (B, C, H, W, S) tensor
        gt_mask: (B, C, H, W, S) tensor
        eps: epsilon to avoid division by zero
    Returns:
        jaccard: (B, C) tensor of IoU scores
    """
    # Threshold and flatten
    pred_flat = (pred_mask > 0.5).flatten(start_dim=2)  # (B, C, H*W*S)
    gt_flat = (gt_mask > 0.5).flatten(start_dim=2)
    
    intersection = (pred_flat & gt_flat).sum(dim=2)      # (B, C)
    union = (pred_flat | gt_flat).sum(dim=2)             # (B, C)
    
    jaccard = (intersection + eps) / (union + eps)       # (B, C)
    return jaccard


if __name__ == "__main__":
    batch_size = 2
    channels = 1
    shape = (128, 128, 64)
    pred = torch.sigmoid(torch.randn(batch_size, channels, *shape))
    gt = torch.randint(0, 2, (batch_size, channels, *shape)).float()

    # Compute metrics
    metrics = compute_3d_metrics(pred, gt, voxelspacing=(1,1,1))

    print(f"HD: {metrics['hd']}")
    print(f"HD95: {metrics['hd95']}") 
    print(f"ASD: {metrics['asd']}")

    jaccard = compute_jaccard(pred, gt)
    print(f"Jaccard: {jaccard}")