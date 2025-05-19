import json
import re
input_json_file = "/raid/datasets/nc_val_sets/metadata/nc_beijing_metadata.json"
# Suppose your JSON data is loaded into a variable called json_data
# For example, loading from a file:
with open(input_json_file, 'r') as f:
    json_data = json.load(f)

# json_data = {
#     "case_0000_0002.nii.gz": {
#         "original_name": "Bao Hai Xin",
#         "original_number": 0,
#         "image_path": "case_0000_0002.nii.gz",
#         "mask_path": "case_0000.nii.gz",
#         "index": "2253446",
#         "sex": 0,
#         "age": 55.0,
#         "tumor_size": None,
#         "size_after_surgery": None,
#         "grading": 3,
#         "location": None,
#         "linba_bool": 0,
#         "linba_pos": None,
#         "linba_total": None,
#         "gan": 1,
#         "set": "guangzhou",
#         "f_pnet": 0,
#         "surgery": 1,
#         "mask_bool": 1
#     },
#     "case_0001_0002.nii.gz": {
#         "original_name": "Another Name",
#         "original_number": 1,
#         "image_path": "case_0001_0002.nii.gz",
#         "mask_path": "case_0001.nii.gz",
#         "index": "2253447",
#         "sex": 1,
#         "age": 60.0,
#         "tumor_size": None,
#         "size_after_surgery": None,
#         "grading": 2,
#         "location": None,
#         "linba_bool": 1,
#         "linba_pos": None,
#         "linba_total": None,
#         "gan": 0,
#         "set": "guangzhou",
#         "f_pnet": 1,
#         "surgery": 0,
#         "mask_bool": 0
#     }
# }

# Function to extract the integer between the first and second underscore in image_path
def extract_int_from_image_path(image_path):
    match = re.search(r'case_(\d+)_', image_path)
    if match:
        return int(match.group(1))  # convert to int to remove leading zeros
    return None

# Modify the original_name for each item
for key, value in json_data.items():
    int_value = extract_int_from_image_path(value['image_path'])
    if int_value is not None:
        value['original_name'] = f"{int_value}A.nii.gz"
        print(f"Modified {key}: {value['original_name']}")  # Print the modified name for verification

# Write the modified JSON to a new file
output_filename = '/raid/datasets/nc_val_sets/metadata/nc_beijing_metadata_updated.json'
with open(output_filename, 'w') as f:
    json.dump(json_data, f, indent=4)

print(f"Modified JSON saved to {output_filename}")
