from nnunetv2.imageio.base_reader_writer import BaseReaderWriter
from typing import Tuple, List, Union, Optional
from nnunetv2.configuration import default_num_processes
import multiprocessing
import os
from copy import deepcopy
from multiprocessing import Pool
from typing import Tuple, List, Union, Optional
from batchgenerators.utilities.file_and_folder_operations import (
    subfiles,
    join,
    save_json,
    load_json,
    isfile,
)
from nnunetv2.utilities.json_export import recursive_fix_for_json_export
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
import numpy as np
from tqdm import tqdm


def calculate_accuracy(cases, thresholds, region_or_label):
    accuracy_results = {threshold: 0 for threshold in thresholds}
    total_cases = len(cases)
    for threshold in thresholds:
        accurate_cases = sum(
            1 for case in cases if case["metrics"][region_or_label]["Dice"] >= threshold
        )
        accuracy_results[threshold] = (
            accurate_cases / total_cases if total_cases > 0 else 0
        )
    return accuracy_results


def compute_tp_fp_fn_tn(
    mask_ref: np.ndarray, mask_pred: np.ndarray, ignore_mask: np.ndarray = None
):
    if ignore_mask is None:
        use_mask = np.ones_like(mask_ref, dtype=bool)
    else:
        use_mask = ~ignore_mask
    tp = np.sum((mask_ref & mask_pred) & use_mask)
    fp = np.sum(((~mask_ref) & mask_pred) & use_mask)
    fn = np.sum((mask_ref & (~mask_pred)) & use_mask)
    tn = np.sum(((~mask_ref) & (~mask_pred)) & use_mask)
    return tp, fp, fn, tn


def label_or_region_to_key(label_or_region: Union[int, Tuple[int]]):
    return str(label_or_region)


def key_to_label_or_region(key: str):
    try:
        return int(key)
    except ValueError:
        key = key.replace("(", "")
        key = key.replace(")", "")
        split = key.split(",")
        return tuple([int(i) for i in split if len(i) > 0])


def region_or_label_to_mask(
    segmentation: np.ndarray, region_or_label: Union[int, Tuple[int, ...]]
) -> np.ndarray:
    if np.isscalar(region_or_label):
        return segmentation == region_or_label
    else:
        mask = np.zeros_like(segmentation, dtype=bool)
        for r in region_or_label:
            mask[segmentation == r] = True
    return mask


def compute_metrics(
    reference_file: str,
    prediction_file: str,
    image_reader_writer: BaseReaderWriter,
    labels_or_regions: Union[List[int], List[Union[int, Tuple[int, ...]]]],
    ignore_label: int = None,
) -> dict:
    # load images
    seg_ref, seg_ref_dict = image_reader_writer.read_seg(reference_file)
    seg_pred, seg_pred_dict = image_reader_writer.read_seg(prediction_file)
    ignore_mask = seg_ref == ignore_label if ignore_label is not None else None
    results = {}
    results["reference_file"] = reference_file
    results["prediction_file"] = prediction_file
    results["metrics"] = {}
    for r in labels_or_regions:
        results["metrics"][r] = {}
        mask_ref = region_or_label_to_mask(seg_ref, r)
        mask_pred = region_or_label_to_mask(seg_pred, r)
        tp, fp, fn, tn = compute_tp_fp_fn_tn(mask_ref, mask_pred, ignore_mask)
        if tp + fp + fn == 0:
            results["metrics"][r]["Dice"] = np.nan
            results["metrics"][r]["IoU"] = np.nan
        else:
            results["metrics"][r]["Dice"] = 2 * tp / (2 * tp + fp + fn)
            results["metrics"][r]["IoU"] = tp / (tp + fp + fn)
        results["metrics"][r]["FP"] = fp
        results["metrics"][r]["TP"] = tp
        results["metrics"][r]["FN"] = fn
        results["metrics"][r]["TN"] = tn
        results["metrics"][r]["n_pred"] = fp + tp
        results["metrics"][r]["n_ref"] = fn + tp
    return results


def save_summary_json(results: dict, output_file: str):
    """
    json does not support tuples as keys (why does it have to be so shitty) so we need to convert that shit
    ourselves
    """
    results_converted = deepcopy(results)
    # convert keys in mean metrics
    results_converted["mean"] = {
        label_or_region_to_key(k): results["mean"][k] for k in results["mean"].keys()
    }
    # convert metric_per_case
    for i in range(len(results_converted["metric_per_case"])):
        results_converted["metric_per_case"][i]["metrics"] = {
            label_or_region_to_key(k): results["metric_per_case"][i]["metrics"][k]
            for k in results["metric_per_case"][i]["metrics"].keys()
        }
    # sort_keys=True will make foreground_mean the first entry and thus easy to spot
    save_json(results_converted, output_file, sort_keys=True)


def compute_metrics_on_folder(
    folder_ref: str,
    folder_pred: str,
    output_file: str,
    image_reader_writer: BaseReaderWriter,
    file_ending: str,
    regions_or_labels: Union[List[int], List[Union[int, Tuple[int, ...]]]],
    ignore_label: int = None,
    num_processes: int = default_num_processes,
    chill: bool = True,
    thresholds: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9],
) -> dict:
    """
    output_file must end with .json; can be None
    """
    if output_file is not None:
        assert output_file.endswith(".json"), "output_file should end with .json"
    # Check if folder_ref is a file or folder
    if os.path.isfile(folder_ref):
        files_ref = [folder_ref]
    else:
        files_ref = subfiles(folder_ref, suffix=file_ending, join=False)
    if os.path.isfile(folder_pred):
        files_pred = [folder_pred]
    else:
        files_pred = subfiles(folder_pred, suffix=file_ending, join=False)
    if not chill:
        present = [isfile(join(folder_pred, i)) for i in files_ref]
        assert all(present), "Not all files in folder_ref exist in folder_pred"
    files_ref = (
        [join(folder_ref, i) for i in files_pred]
        if not os.path.isfile(folder_ref)
        else [folder_ref]
    )
    files_pred = (
        [join(folder_pred, i) for i in files_pred]
        if not os.path.isfile(folder_pred)
        else [folder_pred]
    )
    with multiprocessing.get_context("spawn").Pool(num_processes) as pool:
        results = list(
            tqdm(
                pool.starmap(
                    compute_metrics,
                    list(
                        zip(
                            files_ref,
                            files_pred,
                            [image_reader_writer] * len(files_pred),
                            [regions_or_labels] * len(files_pred),
                            [ignore_label] * len(files_pred),
                        )
                    ),
                ),
                total=len(files_pred),
                desc="Evaluating metrics",
            )
        )
    # mean metric per class
    metric_list = list(results[0]["metrics"][regions_or_labels[0]].keys())
    means = {}
    for r in regions_or_labels:
        means[r] = {}
        for m in metric_list:
            means[r][m] = np.nanmean([i["metrics"][r][m] for i in results])
    # foreground mean
    foreground_mean = {}
    for m in metric_list:
        values = []
        for k in means.keys():
            if k == 0 or k == "0":
                continue
            values.append(means[k][m])
        foreground_mean[m] = np.mean(values)
    [recursive_fix_for_json_export(i) for i in results]
    recursive_fix_for_json_export(means)
    recursive_fix_for_json_export(foreground_mean)
    accuracy_results = {}
    for r in regions_or_labels:
        accuracy_results[r] = calculate_accuracy(results, thresholds, r)
    # make accuracy_results a list of dicts, with two keys: 'region_or_label' and 'accuracy'
    accuracy_results = [
        {"region_or_label": r, "accuracy": accuracy_results[r]}
        for r in regions_or_labels
    ]
    result = {
        "metric_per_case": results,
        "mean": means,
        "foreground_mean": foreground_mean,
        "sample_wise_accuracy": accuracy_results,
    }
    if output_file is not None:
        save_summary_json(result, output_file)
    return result


def labels_to_list_of_regions(labels: List[int]):
    return [i for i in labels]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='医学图像分割评估工具')
    parser.add_argument('--pred_dir', required=True, help='分割结果目录')
    parser.add_argument('--gt_dir', required=True, help='真值标签目录')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--prob_dir', default=None, help='概率图目录（用于ROC和PR曲线）')
    parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值')
    parser.add_argument('--save_individual', action='store_true', help='保存每个案例的单独评估结果')
    
    args = parser.parse_args()
    # nnUNetv2_evaluate_folder
    # -djfile /raid/datasets/nnUNet_results/Dataset088_PNET/nnunet_320_96/dataset.json
    # -pfile /raid/datasets/nnUNet_results/Dataset088_PNET/nnunet_320_96/plans.json
    # /raid/datasets/nnUNet_raw/Dataset088_PNET/labelsTs
    # /raid/datasets/nnUNet_infers/nnunet_320_96/val/
    # -np 32
    
    # train089
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset089_PNET0/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset089_PNET0/nnUNetTrainer_250epochs__nnUNetResEncUNetLPlans__3d_fullres/fold_all/validation"
    
    # train090
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset090_PNET01/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset090_PNET01/nnUNetTrainer_250epochs__nnUNetResEncUNetLPlans__3d_fullres/fold_all/validation"

    # val089
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset089_PNET0/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default/val_425"
    
    # val090
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset090_PNET01/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset090/default/val_425"
    
    # val089 on 207gt5
    # folder_ref = "/raid/datasets/val207_15/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default/val_207gt"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default/val207gt_summary.json"
    
    # val090 on 207gt
    # folder_ref = "/raid/datasets/val207_15/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset090/default/val_207gt"
    # output_file = "/raid/datasets/nnUNet_infers/dataset090/default/val207gt_summary.json"
    
    # val089 on 090 set
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset090_PNET01/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default/whole_sub"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default/val090subset_summary.json"
    
    # val089 on 090whole set
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset090_PNET01/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default/whole_090"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default/val090_summary.json"
    
    # val091 on 091 set
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset091_PNET01V/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset091/default/val425"
    # output_file = "/raid/datasets/nnUNet_infers/dataset091/default/val091_summary.json"
    
    # train091
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset091_PNET01V/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset091_PNET01V/nnUNetTrainer_250epochs__nnUNetResEncUNetLPlans__3d_fullres/fold_all/validation"
    # output_file = "/raid/datasets/nnUNet_infers/dataset091/default/trainset_summary.json"
    
    # testmonailabel
    # folder_ref = "/raid/datasets/test_monailabel_nnunet_folder/masks"
    # folder_pred = "/raid/datasets/test_monailabel_nnunet_folder/masksGt"
    # output_file = "/raid/datasets/test_monailabel_nnunet_folder/summary.json"
    
    # totalmonailabel
    # folder_ref = "/raid/datasets/total_monailabel_nnunet_folder/masks"
    # folder_pred = "/raid/datasets/total_monailabel_nnunet_folder/masksGt"
    # output_file = "/raid/datasets/total_monailabel_nnunet_folder/summary.json"
    
    # masks365gt
    # folder_ref = "/raid/datasets/masks365gt/gt"
    # folder_pred = "/raid/datasets/masks365gt/pred"
    # output_file = "/raid/datasets/masks365gt/summary.json"
    
    # # val088
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset088_PNETwhole/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset088/nnunet_320_96/val"
    # output_file = "/raid/datasets/nnUNet_infers/dataset088/nnunet_320_96/val_summary.json"
    
    # train088
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset088_PNETwhole/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset088_PNET/nnunet_320_96/fold_all/validation"
    # output_file = "/raid/datasets/nnUNet_infers/dataset088/nnunet_320_96/train_summary.json"
    
    # val 092
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset092_PNET0V/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset092/default/val425"
    # output_file = "/raid/datasets/nnUNet_infers/dataset092/default/val092_summary.json"
    
    # val 093
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset093_PNET0AV/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset093/default/val425"
    # output_file = "/raid/datasets/nnUNet_infers/dataset093/default/val093_summary.json"
    
    # val 094  
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset094_PNET01AV/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset094/default/val425"
    # output_file = "/raid/datasets/nnUNet_infers/dataset094/default/val094_summary.json"
    
    # val 089 defautl_32G_4batch
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset089_PNET0/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default_32G_4batch/val425"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default_32G_4batch/val089_summary.json"
    
    # train 093
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset093_PNET0AV/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset093_PNET0AV/nnUNetTrainer_250epochs__nnUNetResEncUNetPlans_32G__3d_fullres/fold_all/validation"
    # output_file = "/raid/datasets/nnUNet_infers/dataset093/default/trainset_summary.json" 
    
    # train 094
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset094_PNET01AV/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset094_PNET01AV/nnUNetTrainer_250epochs__nnUNetResEncUNetPlans_32G__3d_fullres/fold_all/validation"
    # output_file = "/raid/datasets/nnUNet_infers/dataset094/default/trainset_summary.json" 
    
    # # train 089 default_32G_4batch
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset089_PNET0/labelsTr"
    # folder_pred = "/raid/datasets/nnUNet_results/Dataset089_PNET0/nnUNetTrainer_250epochs__nnUNetResEncUNetPlans_32G__3d_fullres_bs8/fold_all/validation"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default_32G_4batch/trainset_summary.json"
    
    # val 093 on gt20
    # folder_ref = "/raid/datasets/val207_20AV/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset093/default/val_gt20"
    # output_file = "/raid/datasets/nnUNet_infers/dataset093/default/val_gt20_summary.json"
    
    # val 094 on gt20
    # folder_ref = "/raid/datasets/val207_20AV/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset094/default/val_gt20"
    # output_file = "/raid/datasets/nnUNet_infers/dataset094/default/val_gt20_summary.json"
    
    # val 089 on gt20
    # folder_ref = "/raid/datasets/val207_20/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset089/default_32G_4batch/val_gt"
    # output_file = "/raid/datasets/nnUNet_infers/dataset089/default_32G_4batch/val_gt20_summary.json"
    
    # val 095
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset095_PUB_all/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset095/default/val_tube"
    # output_file = "/raid/datasets/nnUNet_infers/dataset095/default/val_tube_summary_all.json"
    
    # val 096
    # folder_ref = "/raid/datasets/nnUNet_raw/Dataset096_PUB_single_tube/labelsTs"
    # folder_pred = "/raid/datasets/nnUNet_infers/dataset096/default/val_tube"
    # output_file = "/raid/datasets/nnUNet_infers/dataset096/default/val_tube_summary_all.json"
    
    # val beijing
    folder_ref = args.gt_dir #"/raid/monai_outputs/runs/2p5d_pe_sdf_2p5d_384_sdf_val_all_2p5d_pe_sdf/2p5d_384_sdf/best_2p5d_pe_sdf_default_2p5d_384_sdf_forcesave_104_output/207file/gt"
    folder_pred = args.pred_dir #"/raid/monai_outputs/runs/2p5d_pe_sdf_2p5d_384_sdf_val_all_2p5d_pe_sdf/2p5d_384_sdf/best_2p5d_pe_sdf_default_2p5d_384_sdf_forcesave_104_output/207file/pred"
    output_file = args.output_dir + "/dual_eval.json" #"/raid/monai_outputs/runs/2p5d_pe_sdf_2p5d_384_sdf_val_all_2p5d_pe_sdf/2p5d_384_sdf/best_2p5d_pe_sdf_default_2p5d_384_sdf_forcesave_104_output/207file/metrics/dual_eval.json"
    
    # folder_ref = '/raid/datasets/nnUNet_raw/Dataset088_PNET/labelsTr/case_0200.nii.gz'
    # folder_pred = '/raid/datasets/nnUNet_results/Dataset088_PNET/nnunet_320_96/fold_all/validation/case_0200.nii.gz'
    image_reader_writer = SimpleITKIO()
    file_ending = ".nii.gz"
    # labels_to_evaluate = [1,2,3,4,5,6]
    labels_to_evaluate = [1]
    regions = labels_to_list_of_regions(labels_to_evaluate)
    ignore_label = None
    num_processes = 48
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    compute_metrics_on_folder(
        folder_ref,
        folder_pred,
        output_file,
        image_reader_writer,
        file_ending,
        regions,
        ignore_label,
        num_processes,
        thresholds,
    )
    print(load_json(output_file))
