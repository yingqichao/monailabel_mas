import torch
import torch.nn as nn
import numpy as np
from scipy.spatial import cKDTree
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

class MultiClassICPAligner(nn.Module):
    def __init__(self, max_iterations=50, tolerance=1e-6):
        super().__init__()
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.rotation = nn.Parameter(torch.eye(3))
        self.translation = nn.Parameter(torch.zeros(3))

    def point_cloud_from_mask(self, mask):
        points = torch.nonzero(mask).float()
        classes = mask[mask > 0]
        return points, classes

    def forward(self, source, target):
        source_points, source_classes = self.point_cloud_from_mask(source)
        target_points, target_classes = self.point_cloud_from_mask(target)
        import pdb;pdb.set_trace()
        
        source = source_points.cpu().numpy()
        target = target_points.cpu().numpy()
        source_classes = source_classes.cpu().numpy()
        target_classes = target_classes.cpu().numpy()
        
        unique_classes = np.unique(np.concatenate([source_classes, target_classes]))
        
        prev_error = np.inf
        
        for _ in range(self.max_iterations):
            all_distances = []
            all_source_indices = []
            all_target_indices = []
            
            for cls in unique_classes:
                source_cls_mask = source_classes == cls
                target_cls_mask = target_classes == cls
                
                if np.sum(source_cls_mask) == 0 or np.sum(target_cls_mask) == 0:
                    continue
                
                source_cls = source[source_cls_mask]
                target_cls = target[target_cls_mask]
                
                tree = cKDTree(target_cls)
                distances, indices = tree.query(source_cls)
                
                all_distances.extend(distances)
                all_source_indices.extend(np.where(source_cls_mask)[0])
                all_target_indices.extend(target_cls_mask.nonzero()[0][indices])
            
            if len(all_distances) == 0:
                break
            
            all_distances = np.array(all_distances)
            all_source_indices = np.array(all_source_indices)
            all_target_indices = np.array(all_target_indices)
            
            # Compute centroids
            source_centroid = np.mean(source[all_source_indices], axis=0)
            target_centroid = np.mean(target[all_target_indices], axis=0)
            
            # Center the point clouds
            source_centered = source[all_source_indices] - source_centroid
            target_centered = target[all_target_indices] - target_centroid
            
            # Compute rotation using SVD
            H = np.dot(source_centered.T, target_centered)
            U, _, Vt = np.linalg.svd(H)
            R = np.dot(Vt.T, U.T)
            
            # Ensure right-handed coordinate system
            if np.linalg.det(R) < 0:
                Vt[-1,:] *= -1
                R = np.dot(Vt.T, U.T)
            
            # Compute translation
            t = target_centroid - np.dot(R, source_centroid)
            
            # Apply transformation
            source = np.dot(R, source.T).T + t
            
            # Compute error
            mean_error = np.mean(all_distances)
            if np.abs(prev_error - mean_error) < self.tolerance:
                break
            prev_error = mean_error
        
        self.rotation.data = torch.from_numpy(R).float()
        self.translation.data = torch.from_numpy(t).float()
        
        return self.transform(source_points)

    def transform(self, points):
        return torch.matmul(self.rotation, points.T).T + self.translation

from tqdm import tqdm
def align_volumes(M_A, M_V, epochs=50):
    model = MultiClassICPAligner(max_iterations=epochs)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in tqdm(range(epochs)):
        optimizer.zero_grad()
        
        # Apply ICP transformation
        M_V_trans = model(M_V, M_A)
        
        # Compute mean squared error as a proxy for alignment quality
        loss = torch.mean((M_V_trans - M_A[M_A > 0]) ** 2)
        
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}/{epochs} Loss: {loss.item():.4f}")
    
    return model.rotation.detach(), model.translation.detach()

def pad_tensor(tensor, target_size):
    current_size = tensor.size()
    padding = []
    for t, c in zip(reversed(target_size), reversed(current_size)):
        padding.extend([0, max(0, t - c)])
    return F.pad(tensor, tuple(padding), mode='constant', value=0)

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
                # M_A, M_V = M_A.permute(2, 0, 1), M_V.permute(2, 0, 1)
                h1, w1, d1 = M_A.shape
                h2, w2, d2 = M_V.shape
                target_size = (max(h1, h2),max(w1,w2),max(d1, d2))
                M_A, M_V = pad_tensor(M_A, target_size), pad_tensor(M_V, target_size)

                M_A, M_V = M_A[None].repeat(4,1,1,1), M_V[None].repeat(4,1,1,1)
                for idx, intensity in enumerate([51,1,2,3]):
                    M_A[idx] = (M_A[idx]==intensity)

                rotation, translation = align_volumes(M_A, M_V)
                print("Final Rotation:", rotation)
                print("Final Translation:", translation)