import subprocess
import os

image_root = '/groupshare_1/cancer_public_dataset/Medical_Segmentation_Decathlon/Task07_Pancreas/Dataset007_Pancreas/imagesTr'
seg_root = '/groupshare_1/cancer_public_dataset/Medical_Segmentation_Decathlon/TotalSegmentator_result'
env_path = '/root/anaconda3/envs/medical/bin/python'

filenames = os.listdir(image_root)
filenames  = sorted(filenames)
# images = sorted([os.path.join(image_root, filename) for filename in filenames])
for filename in filenames:
    image = os.path.join(image_root, filename)
    seg = os.path.join(seg_root, filename)
    # exit(0)
    command_to_run = f"TotalSegmentator -i {image} -o {seg} --ml -rs pancreas"
    print(command_to_run)
