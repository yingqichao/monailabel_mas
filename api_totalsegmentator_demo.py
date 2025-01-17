from totalsegmentator.python_api import totalsegmentator
from multiprocessing import freeze_support

def main():
    input_path = "/media/yingqichao/T7/monailabel/datasets/207file_normalized/images_A2/167A.nii.gz"
    output_path = "/media/yingqichao/T7/monailabel/test.nii.gz"
    result = totalsegmentator(input_path, output_path, ml=True, roi_subset=['pancreas'], verbose=True)
    print(type(result))
    print(result)

if __name__ == '__main__':
    # freeze_support()
    main()
