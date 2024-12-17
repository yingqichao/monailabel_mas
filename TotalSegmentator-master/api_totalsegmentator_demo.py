from totalsegmentator.python_api import totalsegmentator

from multiprocessing import freeze_support

def main():
    input_path = "/groupshare_1/med_pnet/207file/images_A2/100_A2_0.nii.gz"
    output_path = "/groupshare_1/med_pnet/try12.nii.gz"
    totalsegmentator(input_path, output_path, ml=True, roi_subset=['pancreas'])

if __name__ == '__main__':
    freeze_support()
    main()
