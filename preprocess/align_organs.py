import torch
import torch.nn as nn
import torch.nn.functional as F
from nibabel.nifti1 import Nifti1Image
import numpy as np
from totalsegmentator.python_api import totalsegmentator
import os
from glob import glob
from tqdm import tqdm
import nibabel as nib
import logging
import sys
from scipy.spatial import cKDTree

if __name__ == '__main__':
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
    file_handler = logging.FileHandler("./debug_align.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False
    

    class SoftIoULoss(nn.Module):
        def __init__(self, organs=[1,2,3,4], eps=1e-6):
            super().__init__()
            self.organs = organs
            self.eps = eps

        def forward(self, pred_masks, target_masks):
            """
            pred_masks: Transformed venous mask [N, D, H, W]
            target_masks: Arterial mask [N, D, H, W]
            """
            total_iou = 0
            valid_organs = 0
            
            # for organ in self.organs:
            #     # Create binary masks for current organ
            #     pred_organ = torch.where((pred_masks == organ), pred_masks/organ, 0)
            #     target_organ = torch.where((target_masks == organ), target_masks/organ, 0)

                # if pred_organ.sum()<100 or target_organ.sum()<100:
                #     logger_debug.info(f"organ {organ} too small.. skip")
                #     continue

                # Calculate soft intersection and union
            intersection = (pred_masks * target_masks).sum(dim=(1,2,3))
            union = (pred_masks + target_masks).sum(dim=(1,2,3)) - intersection

            # Compute organ-specific IoU
            iou = (intersection + self.eps) / (union + self.eps)
            total_iou += iou.mean()  # Average over batch
            valid_organs += 1

            return 1 - total_iou #(total_iou / valid_organs)  # Soft-IoU loss

    class CTAlignment(nn.Module):
        def __init__(self):
            super().__init__()
            # Initialize rotation (Euler angles) and translation
            self.rotation = nn.Parameter(torch.zeros(3))  # [rx, ry, rz]
            self.translation = nn.Parameter(torch.zeros(3))  # [tx, ty, tz]

        def forward(self, x: torch.Tensor):
            """Applies 3D affine transformation"""
            R = self.euler_to_matrix(self.rotation)
            affine = self._create_affine(R, self.translation).to(x.device)
            # import pdb;pdb.set_trace()
            grid = F.affine_grid(affine, x.unsqueeze(0).unsqueeze(0).size(), align_corners=False)
            grid = F.grid_sample(x.unsqueeze(0).unsqueeze(0).float(), grid, align_corners=False).squeeze()

            return grid

        def euler_to_matrix(self, angles):
            """Convert Euler angles to rotation matrix (ZYX order)"""
            rx, ry, rz = torch.split(angles, 1)
            
            R_x = torch.tensor([[1, 0, 0],
                            [0, torch.cos(rx), -torch.sin(rx)],
                            [0, torch.sin(rx), torch.cos(rx)]])
            
            R_y = torch.tensor([[torch.cos(ry), 0, torch.sin(ry)],
                            [0, 1, 0],
                            [-torch.sin(ry), 0, torch.cos(ry)]])
            
            R_z = torch.tensor([[torch.cos(rz), -torch.sin(rz), 0],
                            [torch.sin(rz), torch.cos(rz), 0],
                            [0, 0, 1]])
            
            return R_z @ R_y @ R_x

        def _create_affine(self, R, t):
            """Create 3D affine matrix"""
            affine = torch.eye(4)
            affine[:3, :3] = R
            affine[:3, 3] = t
            return affine[:3, :].unsqueeze(0)  # (1, 3, 4)
        
    
    def pad_tensor(tensor, target_size):
        current_size = tensor.size()
        padding = []
        for t, c in zip(reversed(target_size), reversed(current_size)):
            padding.extend([0, max(0, t - c)])
        return F.pad(tensor, tuple(padding), mode='constant', value=0)
        
    import kornia
    import math
    def gaussian_kernel_3d(kernel_size, sigma):
        kernel = torch.zeros(kernel_size, kernel_size, kernel_size)
        center = kernel_size // 2
        
        for x in range(kernel_size):
            for y in range(kernel_size):
                for z in range(kernel_size):
                    x0 = x - center
                    y0 = y - center
                    z0 = z - center
                    kernel[x, y, z] = math.exp(-(x0**2 + y0**2 + z0**2) / (2 * sigma**2))
        
        kernel = kernel / kernel.sum()
        return kernel.double().cuda()
    

    def gaussian_blur_3d(tensor, kernel_size, sigma):
        C, D, H, W = tensor.shape
        kernel = gaussian_kernel_3d(kernel_size, sigma)
        
        # Reshape kernel for grouped convolution
        kernel = kernel.view(1, 1, kernel_size, kernel_size, kernel_size)
        kernel = kernel.repeat(C, 1, 1, 1, 1)
        
        # Pad the input tensor
        pad_size = kernel_size // 2
        padded_tensor = F.pad(tensor.unsqueeze(0), (pad_size,)*6, mode='reflect')
        
        # Apply 3D convolution
        blurred = F.conv3d(padded_tensor, kernel, groups=C)
        
        return blurred.squeeze(0)


    def align_volumes(M_A, M_V, organs=[1,2,3,4], epochs=100):
        model = CTAlignment().cuda()
        criterion = SoftIoULoss(organs=organs)
        # import pdb;pdb.set_trace()
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        loss, epoch = 1, 0
        M_A = M_A[None].repeat(4,1,1,1)
        for idx, intensity in enumerate([51,1,2,3]):
            M_A[idx] = torch.where((M_A[idx]==intensity), M_A[idx]/intensity, 0.)
        M_A = gaussian_blur_3d(M_A, kernel_size=9, sigma=1.0)
        
        while loss>0.1: #for epoch in range(epochs):
            opt.zero_grad()
            
            # Transform venous mask
            M_V_trans = model(M_V)
            # import pdb;pdb.set_trace()
            
            # Calculate soft-IoU loss
            M_V_trans = M_V_trans[None].repeat(4,1,1,1)
            for idx, intensity in enumerate([51,1,2,3]):
                M_V_trans[idx] = torch.where((M_V_trans[idx]==intensity), M_V_trans[idx]/intensity, 0.)


            loss = criterion(M_V_trans, M_A)
            logger_debug.info(f"iteration {epoch} -- loss {loss.item()}")
            
            loss.backward()
            opt.step()
            epoch += 1
            
            print(f"Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")
        
        return model.rotation.detach(), model.translation.detach()


    masks_A_dir = [
        "/raid/datasets/184file_heart_kidney_liver",
        "/raid/datasets/207file_heart_kidney_liver",
        "/raid/datasets/origin_heart_kidney_liver"
        ]
    masks_V_dir = [
        "/raid/datasets/184file_V_heart_kidney_liver",
        "/raid/datasets/207file_V_heart_kidney_liver",
        "/raid/datasets/origin_V_heart_kidney_liver"
        ]
    
    for masks_A, masks_V in zip(masks_A_dir, masks_V_dir):
        with open(f"{masks_A}/rotation_translation.txt", "w") as f:
            f.writelines(['filename_A,filename_V,rotation,translation\n'])
            ## get paired paths
            filenames = [os.path.basename(f) for f in glob(os.path.join(masks_A, f"*.nii.gz"))]
            filenames_A = {item[:item.index("A")]: os.path.join(masks_A, item) for item in filenames}
            filenames = [os.path.basename(f) for f in glob(os.path.join(masks_V, f"*.nii.gz"))]
            filenames_V = {item[:item.index("V")]: os.path.join(masks_V, item) for item in filenames}

            ## for each pair we get the rotation matrix
            # import pdb;pdb.set_trace()
            for k in filenames_A.keys():
                if k in filenames_A and k in filenames_V and os.path.exists(filenames_A[k]) and os.path.exists(filenames_V[k]):
                    logger_debug.info(f"processing {filenames_A[k]} {filenames_V[k]}")
                    M_A, M_V = torch.from_numpy(nib.load(filenames_A[k]).get_fdata()).cuda(), torch.from_numpy(nib.load(filenames_V[k]).get_fdata()).cuda()
                    M_A, M_V = M_A.permute(2, 0, 1), M_V.permute(2, 0, 1)

                    d1, h1, w1 = M_A.shape
                    d2, h2, w2 = M_V.shape
                    target_size = (max(d1, d2),max(h1, h2),max(w1,w2))
                    M_A, M_V = pad_tensor(M_A, target_size), pad_tensor(M_V, target_size)

                    rotation, translation = align_volumes(M_A, M_V, organs=[51,1,2,3], epochs=100)

                    bbx_inten_info = f"{filenames_A[k]},{filenames_V[k]},{rotation},{translation}"
                    f.writelines([f"{bbx_inten_info}\n"])
                    logger_debug.info(f"writed record {bbx_inten_info}")
                # else:
                #     logger_debug.info(f"NOT FOUND {filenames_A[k]} {filenames_V[k]}")

    


