export nnUNet_preprocessed="/home/yingqichao/.totalsegmentator/nnunet/results"
export nnUNet_results="/home/yingqichao/.totalsegmentator/nnunet/results"
export nnUNet_raw="/home/yingqichao/.totalsegmentator/nnunet/results"
export RESULTS_FOLDER="/media/yingqichao/T7/totalsegmentator_results/nnUNet"
monailabel start_server --app /media/yingqichao/T7/monailabel/apps/radiology --studies /media/yingqichao/T7/monailabel/datasets/origin/images_A/ --conf models segmentation_pnet --port 10555
# /media/yingqichao/T7/monailabel/datasets/207file/images_A2/