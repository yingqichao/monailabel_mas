import json
import numpy as np
import re
import ast
from collections import defaultdict
import os
import sys

import math

def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))

def compute_logits(loss: float, target_class: int) -> float:
    """
    Compute raw logits from CrossEntropyLoss for binary classification.
    
    Args:
        loss: CrossEntropyLoss value (L > 0).
        target_class: 0 or 1 (one-hot encoded target).
        
    Returns:
        Tuple of logits (z0, z1).
    """
    if target_class not in (0, 1):
        raise ValueError("Target class must be 0 or 1")
    
    delta = -math.log(math.exp(loss) - 1)
    
    # if target_class == 0:
    #     return (sigmoid(delta), 0.0)
    # else:
    #     return (0.0, sigmoid(delta))
    
    return sigmoid(delta) if target_class == 1 else 1-sigmoid(delta)

# # Example usage
# loss_value = 0.5  # Example loss value
# target = 0         # One-hot encoded target class (0 or 1)

# z0, z1 = compute_logits(loss_value, target)
# print(f"Raw logits: ({z0:.4f}, {z1:.4f})")


def process_log_file(log_file_path, matrix_size=2):
    """
    Process the log file and generate confusion matrices for each type and folder.
    
    Args:
        log_file_path (str): Path to the log file
        matrix_size (int): Size of the confusion matrices (default: 2)
        
    Returns:
        dict: Dictionary containing confusion matrices for each type and folder
    """
    # Dictionaries to store confusion matrices for each type and folder
    type_folders = {
        "184": defaultdict(lambda: {"G": np.zeros((matrix_size, matrix_size), dtype=int),
                                   "kuosan": np.zeros((matrix_size, matrix_size), dtype=int),
                                   "G_soft": [],
                                   "kuosan_soft": [],
                                 
                                   }),
        "207": defaultdict(lambda: {"G": np.zeros((matrix_size, matrix_size), dtype=int),
                                   "kuosan": np.zeros((matrix_size, matrix_size), dtype=int),
                                   "G_soft": [],
                                   "kuosan_soft": [],
                                  
                                   }),
        "origin": defaultdict(lambda: {"G": np.zeros((matrix_size, matrix_size), dtype=int),
                                      "kuosan": np.zeros((matrix_size, matrix_size), dtype=int),
                                        "G_soft": [],
                                   "kuosan_soft": [],
                                 
                                        }),
    }
    
    # Statistics counters
    stats = {
        "total_lines": 0,
        "processed_lines": 0,
        "skipped_lines": 0,
        "parsing_errors": 0,
        "index_errors": 0,
        "type_counts": {"184": 0, "207": 0, "origin": 0, "unknown": 0}
    }
    
    with open(log_file_path, 'r') as f:
        for line_count, line in enumerate(f, 1):
            stats["total_lines"] += 1
            
            if line_count <= 2:  # Skip the first two lines
                continue
            
            # Find the position of the first three commas
            comma_positions = []
            start_pos = 0
            for _ in range(3):
                pos = line.find(',', start_pos)
                if pos == -1:
                    break
                comma_positions.append(pos)
                start_pos = pos + 1
            
            if len(comma_positions) < 3:
                stats["skipped_lines"] += 1
                continue  # Skip lines with fewer than 3 commas
            
            # Extract file path (substring before the first comma)
            file_path_str = line[:comma_positions[0]].strip()
            
            # Extract the dict part (substring after the third comma)
            dict_str = line[comma_positions[1] + 1:].strip()
            
            # Try to parse the dict
            eval_str = eval(dict_str)
            data_dict = eval_str[0]
            loss_dict = eval_str[1]
            
            # Determine the type of this row
            if "nc_val_sets/184" in file_path_str:
                row_type = "184"
                stats["type_counts"]["184"] += 1
            elif "nc_val_sets/207" in file_path_str:
                row_type = "207"
                stats["type_counts"]["207"] += 1
            elif "origin" in file_path_str:
                row_type = "origin"
                stats["type_counts"]["origin"] += 1
            else:
                stats["type_counts"]["unknown"] += 1
                stats["skipped_lines"] += 1
                continue  # Skip rows that don't match any type
            
            # Extract folder from file path
            folder_match = re.search(r'(.*)/[^/]*$', file_path_str)
            folder = folder_match.group(1) if folder_match else "unknown_folder"
            
            # Update confusion matrices if required fields exist
            if 'main_detail' in data_dict and 'kuosan_detail' in data_dict:
                # try:
                    # Check if main_detail and kuosan_detail are lists with at least one element
                    if (isinstance(data_dict['main_detail'], list) and 
                        len(data_dict['main_detail']) > 0 and 
                        isinstance(data_dict['kuosan_detail'], list) and 
                        len(data_dict['kuosan_detail']) > 0):
                        
                        # Get the last element of main_detail
                        main_detail = data_dict['main_detail'][-1]
                        if (isinstance(main_detail, (list, tuple)) and 
                            len(main_detail) >= 2 and 
                            0 <= main_detail[0] < matrix_size and 
                            0 <= main_detail[1] < matrix_size):
                            
                            type_folders[row_type][folder]["G"][main_detail[0], main_detail[1]] += 1
                        else:
                            raise NotImplementedError("index_errors") #stats["index_errors"] += 1
                        
                        # Get the last element of kuosan_detail
                        kuosan_detail = data_dict['kuosan_detail'][-1]
                        if (isinstance(kuosan_detail, (list, tuple)) and 
                            len(kuosan_detail) >= 2 and 
                            0 <= kuosan_detail[0] < matrix_size and 
                            0 <= kuosan_detail[1] < matrix_size):
                            
                            type_folders[row_type][folder]["kuosan"][kuosan_detail[0], kuosan_detail[1]] += 1
                        else:
                            raise NotImplementedError("index_errors") #stats["index_errors"] += 1
                        # import pdb;pdb.set_trace()
                        G_soft = compute_logits(loss=loss_dict["G"][-1], target_class=main_detail[1])
                        kuosan_soft = compute_logits(loss=loss_dict["kuosan"][-1], target_class=main_detail[1])
                        type_folders[row_type][folder]["G_soft"].append([G_soft, main_detail[1]])
                        type_folders[row_type][folder]["kuosan_soft"].append([kuosan_soft, main_detail[1]])
                

                        stats["processed_lines"] += 1
                    else:
                        stats["skipped_lines"] += 1
                # except (IndexError, TypeError):
                #     stats["index_errors"] += 1
                #     continue  # Skip if there's an issue accessing the details
            else:
                stats["skipped_lines"] += 1
    
    # Print processing statistics
    print("\nProcessing Statistics:")
    print(f"Total lines in file: {stats['total_lines']}")
    print(f"Lines successfully processed: {stats['processed_lines']}")
    print(f"Lines skipped: {stats['skipped_lines']}")
    print(f"Dict parsing errors: {stats['parsing_errors']}")
    print(f"Index or type errors: {stats['index_errors']}")
    print("\nRow type counts:")
    for type_name, count in stats["type_counts"].items():
        print(f"  {type_name}: {count}")
    
    return type_folders

def print_results(type_folders):
    """
    Print the summary of confusion matrices for each type and folder.
    
    Args:
        type_folders (dict): Dictionary containing confusion matrices for each type and folder
    """
    for type_name, folders in type_folders.items():
        if not folders:  # Skip if no folders for this type
            continue
            
        print(f"\nType: {type_name}")
        print("=" * 40)
        
        for folder, matrices in folders.items():
            # Skip folders with empty matrices
            if np.sum(matrices["G"]) == 0 and np.sum(matrices["kuosan"]) == 0:
                continue
                
            print(f"Folder: {folder}")
            print("-" * 30)

            
            all_soft_preds_G = [item[0] for item in matrices["G_soft"]]
            all_GTs_G = [item[1] for item in matrices["G_soft"]]
            print(f"[G phase] all_soft_preds: {all_soft_preds_G}")
            print(f"[G phase] all_GTs: {all_GTs_G}")

            all_soft_preds_kuosan = [item[0] for item in matrices["kuosan_soft"]]
            all_GTs_kuosan = [item[1] for item in matrices["kuosan_soft"]]
            print(f"[kuosan phase] all_soft_preds: {all_soft_preds_kuosan}")
            print(f"[kuosan phase] all_GTs: {all_GTs_kuosan}")
            
            # Print G confusion matrix
            print("G Confusion Matrix:")
            g_matrix = matrices["G"]
            print(g_matrix)
            if np.sum(g_matrix) > 0:
                print(f"Total: {np.sum(g_matrix)}")
                print(f"Trace (correct predictions): {np.trace(g_matrix)}")
                print(f"Accuracy: {np.trace(g_matrix) / np.sum(g_matrix):.4f}")
            
            # Print Kuosan confusion matrix
            print("\nKuosan Confusion Matrix:")
            k_matrix = matrices["kuosan"]
            print(k_matrix)
            if np.sum(k_matrix) > 0:
                print(f"Total: {np.sum(k_matrix)}")
                print(f"Trace (correct predictions): {np.trace(k_matrix)}")
                print(f"Accuracy: {np.trace(k_matrix) / np.sum(k_matrix):.4f}")
            
            print("-" * 30)

def main(log_file_path, matrix_size=2):
    """
    Main function to process the log file and print the results.
    
    Args:
        log_file_path (str): Path to the log file
        matrix_size (int): Size of the confusion matrices (default: 2)
    """
    print(f"Processing log file: {log_file_path}")
    print(f"Using matrix size: {matrix_size}x{matrix_size}")
    print("-" * 40)
    
    type_folders = process_log_file(log_file_path, matrix_size)
    print_results(type_folders)

if __name__ == "__main__":
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python script.py <log_file_path> [matrix_size]")
        sys.exit(1)
    
    log_file_path = sys.argv[1]
    
    if not os.path.exists(log_file_path):
        print(f"Error: File '{log_file_path}' does not exist")
        sys.exit(1)
    
    matrix_size = 2
    if len(sys.argv) > 2:
        try:
            matrix_size = int(sys.argv[2])
            if matrix_size <= 0:
                raise ValueError("Matrix size must be positive")
        except ValueError as e:
            print(f"Error: {e}")
            print("Using default matrix size: 2")
            matrix_size = 2
    
    main(log_file_path, matrix_size)
