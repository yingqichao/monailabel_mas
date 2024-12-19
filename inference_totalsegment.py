from totalsegmentator.python_api import totalsegmentator
import threading
# from multiprocessing import freeze_support

class ReturnValueThread(threading.Thread):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.result = None

    def run(self):
        self.result = self._target(*self._args, **self._kwargs)

    def join(self, *args, **kwargs):
        super().join(*args, **kwargs)
        return self.result

def run_totalsegmentator(input_path, output_path):
    
    seg_img = totalsegmentator(input_path, output_path, ml=True, roi_subset=['pancreas'])
    return seg_img


if __name__ == '__main__':
    # freeze_support()
    input_path = "/home/yingqichao/monailabel/datasets/207file_normalized/images_A2/100_A2_0.nii.gz"
    output_path = "/home/yingqichao/Downloads/try12.nii.gz"
    thread = ReturnValueThread(target=run_totalsegmentator, args=(input_path, output_path))
    thread.start()
    print("This will execute immediately without waiting for totalsegmentator to finish")
    seg_img = thread.join()  # Wait for the thread to complete
    print("This will execute immediately without waiting for totalsegmentator to finish")
    print(f"type: {type(seg_img)}")
    print(f"shape: {seg_img.shape}")

