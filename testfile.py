import numpy as np
from typing import Tuple
import os
import pickle
import logging
import sys

def nms(
        confidence_map: np.ndarray,
        cluster_idx: Tuple[np.ndarray, np.ndarray],
        radius: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Non-maximum suppression for a cluster of points.

        Time complexity: O(n^2), where n is the number of active points in the cluster.

        Args:
            confidence_map: confidence map of the cluster. [H, W]
            cluster_idx: index of the cluster.
            radius: radius of the non-maximum suppression range.

        Returns:
            valid_index: index of the valid points after non-maximum suppression.
        """

        confidence_score_list = confidence_map[cluster_idx]
        # get the index of the sorted confidence score
        sorted_index = np.argsort(confidence_score_list)[::-1]
        # mark the visited points for non-maximum suppression
        visited = np.zeros_like(confidence_score_list)

        valid_index1 = []
        valid_index2 = []

        for i in range(len(sorted_index)):
            if visited[i] == 1:
                continue

            visited[i] = 1
            x_i = cluster_idx[0][sorted_index[i]]
            y_i = cluster_idx[1][sorted_index[i]]
            valid_index1.append(x_i)
            valid_index2.append(y_i)

            for j in range(i + 1, len(sorted_index)):
                if visited[j] == 1:
                    continue
                x_j = cluster_idx[0][sorted_index[j]]
                y_j = cluster_idx[1][sorted_index[j]]

                # filter out the points within the radius
                if np.sqrt((x_i - x_j) ** 2 + (y_i - y_j) ** 2) < radius:
                    visited[j] = 1

        valid_index = (valid_index1, valid_index2)
        
        return valid_index

if __name__ == "__main__":
    ##### loggers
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
    file_handler = logging.FileHandler("./sdf_origin_V_1.log", mode='w')
    file_handler.setFormatter(file_formatter)
    logger_debug.addHandler(file_handler)
    logger_debug.propagate = False

    nms_save_dir = "/home/yingqichao/Downloads/input_output_nms"
    idx_clip = len(os.listdir(nms_save_dir))

    for idx in range(1, idx_clip+1):
        result_dir = os.path.join(nms_save_dir, str(idx))
        confidence_map: np.ndarray
        cluster_idx: Tuple[np.ndarray, np.ndarray]
        valid_index: Tuple[np.ndarray, np.ndarray]
        with open(os.path.join(result_dir, "confidence_map.pkl"), "rb") as f:
            confidence_map = pickle.load(f)
        with open(os.path.join(result_dir, "cluster_idx.pkl"), "rb") as f:
            cluster_idx = pickle.load(f)
        with open(os.path.join(result_dir, "valid_index.pkl"), "rb") as f:
            valid_index = pickle.load(f)

        logger_debug.info(f"[TESTING] {idx} start ...")
        valid_index_cmp = nms(confidence_map=confidence_map, cluster_idx=cluster_idx)

        ### sanity test
        for idx_i, (item, item_cmp) in enumerate(zip(valid_index, valid_index_cmp)):
            import pdb;pdb.set_trace()
            correct_count = sum([i==j for i,j in zip(item, item_cmp)])
            logger_debug.info(f"sanity check {idx_i}: pass rate {correct_count} / {len(item)}")