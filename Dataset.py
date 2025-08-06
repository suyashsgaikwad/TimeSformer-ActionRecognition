import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import AutoImageProcessor
import torchvision.transforms as T
import random

class FrameFolderDataset(Dataset):
    def __init__(self, video_dirs, labels, num_frames=8, processor_name="facebook/timesformer-base-finetuned-k400", augment=False):
        self.video_dirs = video_dirs
        self.labels = labels
        self.num_frames = num_frames
        self.processor = AutoImageProcessor.from_pretrained(processor_name)
        self.augment = augment

        self.augmentation_transforms = T.Compose([
            T.Resize((224, 224)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            T.RandomRotation(degrees=10),
            T.RandomGrayscale(p=0.1),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        ])

    def __len__(self):
        return len(self.video_dirs)

    def _load_frames_from_folder(self, folder_path):
        frame_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        total_frames = len(frame_files)
        if total_frames < self.num_frames:
            raise ValueError(f"Not enough frames in {folder_path}")

        indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
        selected_files = [frame_files[i] for i in indices]

        frames = [Image.open(os.path.join(folder_path, fname)).convert("RGB") for fname in selected_files]
        return frames

    def __getitem__(self, idx):
        folder_path = self.video_dirs[idx]
        label = self.labels[idx]

        frames = self._load_frames_from_folder(folder_path)

        if self.augment:
            seed = random.randint(0, 99999)
            augmented_frames = []
            for frame in frames:
                random.seed(seed)
                torch.manual_seed(seed)
                augmented_frames.append(self.augmentation_transforms(frame))
            frames = augmented_frames

        inputs = self.processor(frames, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0), label

