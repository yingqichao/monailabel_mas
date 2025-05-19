import seg_pancreas_argparse
from options.base_args import Args
from argparse import Namespace
import logging
import os

class SampleManager:

    def __init__(self):
        logger: logging.Logger = seg_pancreas_argparse.logger
        logger_debug: logging.Logger = seg_pancreas_argparse.logger_debug
        device = seg_pancreas_argparse.device
        args: Args = seg_pancreas_argparse.args
        initial_args: Namespace = seg_pancreas_argparse.initial_args
        file_format="nii.gz"

        self.image_path = {
            "425": os.path.join(args.dataset_basedir, f"datasets/origin/images_{args.phase}"),
            # "184": os.path.join(args.dataset_basedir, f"datasets/184file/images_{args.phase}"),
            # "207": os.path.join(args.dataset_basedir, f"datasets/207file/images_{args.phase}"),

            "100norm": os.path.join(args.dataset_basedir, f"datasets/part2503/100norm/nnunet_nifti/A_phase"), # 100
            "changhai_norm": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_changhai_norm/A"), # 200
            "changhai_pdac": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_changhai_pdac/A"), # 200
            "fudan_pdac": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_fudan_pdac/A"), # 145
            #### new data  from nc_val_sets
            "184": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/184/images_{args.phase}"),
            "207": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/207/images_{args.phase}"),
            "beijing": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijing/images_{args.phase}"),
            "guangzhou": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/guangzhou/images_{args.phase}"),
            "setxiehe": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/xiehe/images_{args.phase}"),
            "beijingold": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijingold/images_{args.phase}"),
        }

        self.mask_path = {
            "425": os.path.join(args.dataset_basedir, f"datasets/origin/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            # "184": os.path.join(args.dataset_basedir, f"datasets/184file/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            # "207": os.path.join(args.dataset_basedir, f"datasets/207file/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            #### new data  from nc_val_sets
            "184": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/184/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            "207": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/207/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            "beijing": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijing/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            "guangzhou": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/guangzhou/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            "setxiehe": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/xiehe/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
            "beijingold": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijingold/Mask_{args.phase}{'_SDF_nifti_normed' if args.enable_sdf else ''}"),
        }

        self.mask_pancreas_path = {
            "425": os.path.join(args.dataset_basedir, f"datasets/origin/{args.phase}_hrt_kid_liv_pan"),
            # "184": os.path.join(args.dataset_basedir, f"datasets/184file/{args.phase}_hrt_kid_liv_pan"),
            # "207": os.path.join(args.dataset_basedir, f"datasets/207file/{args.phase}_hrt_kid_liv_pan"),
            "100norm": os.path.join(args.dataset_basedir, f"datasets/part2503/100norm/nnunet_nifti/A_phase_heart_kidney_liver"),
            "changhai_norm": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_changhai_norm/A_heart_kidney_liver"),
            "changhai_pdac": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_changhai_pdac/A_heart_kidney_liver"),
            "fudan_pdac": os.path.join(args.dataset_basedir, f"datasets/part2503/nnunet_fudan_pdac/A_heart_kidney_liver"),
            #### new data  from nc_val_sets
            "184": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/184/{args.phase}_heart_kidney_liver"),
            "207": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/207/{args.phase}_heart_kidney_liver"),
            "beijing": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijing/{args.phase}_heart_kidney_liver"),
            "guangzhou": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/guangzhou/{args.phase}_heart_kidney_liver"),
            "setxiehe": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/xiehe/{args.phase}_heart_kidney_liver"),
            "beijingold": os.path.join(args.dataset_basedir, f"datasets/nc_val_sets/beijingold/{args.phase}_heart_kidney_liver"),
        }

        self.kpi_sample = {
            "425": {str(item)+f"{args.phase}.{file_format}" for item in {
                428, 432, 433, 
                434, 436, 437, 
                439, 442, 444,
                447, 450, 451, 
                453, 455, 457, 
                459, 460, 462,
                464, 465, 467, 
                468, 469,
            }},
            "207": {str(item)+f"{args.phase}.{file_format}" for item in {
                # 122, 129, 173, 197, 214,
                # 123, 144, 174, 201, 215,
                # 124, 160, 182, 203, 218,
                # 128, 166, 195, 207, 223,
            }},
            "184": {str(item)+f"{args.phase}.{file_format}" for item in {

            }},
            "beijing":{},
            "guangzhou":{},
        }

        self.tumor_too_small_sample = {
            "425": {str(item)+f"{args.phase}.{file_format}" for item in {
                434, 454, 79,
                101, 397, 454,
            }},
            "207": {str(item)+f"{args.phase}.{file_format}" for item in {

            }},
            "184": {str(item)+f"{args.phase}.{file_format}" for item in {

            }},
            "beijing":{},
            "guangzhou":{},
        }

        self.error_sample = {
            "425": {
                "A": {str(item)+f"A.{file_format}" for item in {
                    43, 241, 361, 213, 15, 129, 17, 19, 130, 144, 151, 342, 347, 
                    350, 312, 335, 274, 87, 36, 69, 85, 111, 112, 116, 127, 184, 193, 205, 257, 271, 441, 443, 449,
                    231, 166, 284, 34, 72, 107, 351, 370, 376, 383, 385
                }},
                "V": {str(item)+f"V.{file_format}" for item in {
                    6, 227,
                    43, 241, 361, 213, 15, 129, 17, 19, 130, 144, 151, 342, 347, 
                    350, 312, 335, 274, 87, 36, 69, 85, 111, 112, 116, 127, 184, 193, 205, 257, 271, 441, 443, 449,
                    231, 166, 284, 34, 72, 107, 351, 370, 376, 383, 385
                }},
            },
            "207": {
                "A":{str(item)+f"A.{file_format}" for item in {
                    # 86, 134, 156, 136,
                }},
                "V":{str(item)+f"V.{file_format}" for item in {
                    # 86, 134, 156, 136,
                }},
            },
            "184": {
                "A":{str(item)+f"{args.phase}.{file_format}" for item in {
                    # 171, 172, 173, 174, 175,
                    1, 
                }},
                "V":{str(item)+f"{args.phase}.{file_format}" for item in {
                    # 171, 172, 173, 174, 175,
                }},
            },
            "changhai_norm":{
                "A":{},
                "V":{},
            },
            "changhai_pdac":{
                "A":{},
                "V":{},
            },
            "fudan_pdac":{
                "A":{},
                "V":{},
            },
            "100norm":{
                "A":{},
                "V":{},
            },
            "beijing":{
                "A":{},
                "V":{},
            },
            "guangzhou":{
                "A":{},
                "V":{},
            },
        }

        self.ood_sample = {
            "425": {str(item)+f"{args.phase}.{file_format}" for item in {
                1, 8, 9, 10, 23, 25, 33, 40, 42, 48, 49, 55, 56,
                58, 61, 65, 70, 71, 74, 78, 79, 81, 83, 86, 100,
                101, 104, 109, 134, 136, 
                164, 168, 177, 178, 186, 191, 199,
                208, 226, 228, 232, 234, 240, 244, 249,
                252, 254, 261, 265, 267, 268, 282, 287, 288, 290, 298, 300,
                308, 309, 316, 326, 331, 332, 336, 338, 341, 343, 344, 
                353, 355, 356, 367, 368, 374, 375, 377, 381, 382, 386, 388, 395, 398, 400,
                401, 403, 404, 405, 414, 419, 427, 429, 430, 431, 434, 440, 445, 446, 448,
                454, 458, 463, 466, 468,
            }},
            "207": {str(item)+f"{args.phase}.{file_format}" for item in {
                124, 128, 214, 215, 218,
                41, 133, 145, 158,
            }},
            "184": {str(item)+f"{args.phase}.{file_format}" for item in {
                
            }},
            "beijing":{},
            "guangzhou":{},
        }

