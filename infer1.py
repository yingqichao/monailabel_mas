import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from batchgenerators.utilities.file_and_folder_operations import join
import SimpleITK as sitk
import numpy as np
# Define paths
dataset_id = '088'  # Replace with your dataset ID, e.g., '300'
index = 383
input_image_path = join('/raid/datasets/nnUNet_raw', f'Dataset{dataset_id}_PNET/imagesTs', f'case_{index:04d}_0000.nii.gz')  # Replace with your test image filename
output_image_path = join('/raid/datasets/infer_folder/test_infer_result', f'case_{index:04d}.nii.gz')  # Output path for prediction

predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=torch.device('cuda', 0),
        verbose=True,
        allow_tqdm=True
        )
predictor.initialize_from_trained_model_folder(
    join("/home/qying/monailabel_mas/apps/radiology/model", 'infer_folder'),
    use_folds='all',
    checkpoint_name='checkpoint_best.pth',
)

from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

img, props = SimpleITKIO().read_images([input_image_path])
print(img.shape)
ret = predictor.predict_single_npy_array(img, props, None, None, False)
np.save('tmp.npy', ret)


# import numpy as np

# # Load the numpy array
# prediction = np.load('tmp.npy')

# # Check if array contains any non-zero values
# is_all_black = np.all(prediction == 0)

# # Print results
# print(f"Array shape: {prediction.shape}")
# print(f"Is all black (all zeros): {is_all_black}")
# print(f"Unique values in array: {np.unique(prediction)}")