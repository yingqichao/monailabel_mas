import time
import logging
import os
import sys
import tempfile
from glob import glob
import math

import monai.losses
import nibabel as nib

import monai
import logging
import csv
import re
from glob import glob

def extract_leading_numbers(filename):
    # Regular expression to match leading digits
    regex = re.compile(r'^\d+')
    match = regex.search(filename)
    
    if match:
        return match.group(0)
    else:
        return None


file_paths = {
    "425": os.path.join("/raid/datasets/origin/diag_425.csv"),
    "184": os.path.join("/raid/datasets/184file/diag_184.csv"),
    "207": os.path.join("/raid/datasets/207file/diag_207.csv"),
}
folder_path = {
    "425": os.path.join("/raid/datasets/origin/images_"),
    "184": os.path.join("/raid/datasets/184file/images_"),
    "207": os.path.join("/raid/datasets/207file/images_"),
}
file_format="nii.gz"


for dataset_name, file_path in file_paths.items():


    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        
        files = set()
        for row in csv_reader:
            key = row[0]
            files.add(key)
        # import pdb; pdb.set_trace()
        for phase in ["A", "V"]:
            for filename in glob(os.path.join(f"{folder_path[dataset_name]}{phase}", f"*.{file_format}")):
                # import pdb; pdb.set_trace()
                basename = os.path.basename(filename)
                leading_numbers = extract_leading_numbers(basename)
                
                if leading_numbers not in files:
                    print(f"{leading_numbers} {filename} does not exist in {file_path}")
            
            # phases = ['A', 'V']
            # suffices = [
            #     ('_A2_0' if dataset_name=='207' else 'A') + "." + file_format,
            #     ('_V_0' if dataset_name=='207' else 'V') + "." + file_format
            # ]


            # ## check existence of the file
            # for phase, suffix in zip(phases, suffices):
            #     file_full_path = os.path.join(f"{folder_path[dataset_name]}{phase}", f"{key}{suffix}")
            #     if not os.path.exists(file_full_path):
            #         print(f"{file_full_path} does not exist")

# import pdb; pdb.set_trace()