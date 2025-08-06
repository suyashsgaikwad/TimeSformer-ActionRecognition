import os
import shutil
import random
from glob import glob
from tqdm import tqdm

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def stratified_split_and_move(src_root, dst_root, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5
    random.seed(seed)

    class_names = sorted(os.listdir(src_root))

    for class_name in tqdm(class_names, desc="Processing classes"):
        class_path = os.path.join(src_root, class_name)
        if not os.path.isdir(class_path):
            continue

        video_folders = sorted([f for f in os.listdir(class_path) if os.path.isdir(os.path.join(class_path, f))])
        random.shuffle(video_folders)

        n = len(video_folders)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        splits = {
            "train": video_folders[:n_train],
            "val": video_folders[n_train:n_train + n_val],
            "test": video_folders[n_train + n_val:]
        }

        for split_name, video_list in splits.items():
            for video_name in video_list:
                src_video_path = os.path.join(class_path, video_name)
                dst_class_dir = os.path.join(dst_root, split_name, class_name)
                dst_video_path = os.path.join(dst_class_dir, video_name)

                create_dir(dst_class_dir)
                shutil.copytree(src_video_path, dst_video_path)

if __name__ == "__main__":
    original_root = "C:\\Users\\suyas\\Desktop\\Projects\\Action Recognition\\HMDB_simp"          
    new_root = "C:\\Users\\suyas\\Desktop\\Projects\\Action Recognition\\Dataset Split"         

    stratified_split_and_move(original_root, new_root)
    print("Dataset splited successfully.")
