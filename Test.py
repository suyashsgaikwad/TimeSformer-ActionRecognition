import torch
from transformers import TimesformerForVideoClassification, AutoImageProcessor
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from Dataset import FrameFolderDataset


def main():
    dataset_root = "C:\\Users\\suyas\\Desktop\\Projects\\Action Recognition\\Dataset Split"
    MODEL_PATH = "Models/best_model_2025-07-07_10-09-37.pth"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_frames = 8
    batch_size = 4
    NUM_CLASSES=25
    model_name = "facebook/timesformer-base-finetuned-k400"

    def collect_video_paths(root_dir):
        video_dirs = []
        labels = []
        class_names = sorted(os.listdir(root_dir))
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        for class_name in class_names:
            class_path = os.path.join(root_dir, class_name)
            for video_folder in os.listdir(class_path):
                folder_path = os.path.join(class_path, video_folder)
                if os.path.isdir(folder_path):
                    video_dirs.append(folder_path)
                    labels.append(class_to_idx[class_name])
        return video_dirs, labels


    model = TimesformerForVideoClassification.from_pretrained(
        "facebook/timesformer-base-finetuned-k400",
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True
    )
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.to(DEVICE)
    model.eval()


    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.45, 0.45, 0.45], [0.225, 0.225, 0.225])
    ])

    test_paths, test_labels   = collect_video_paths(os.path.join(dataset_root, "test"))
    test_dataset  = FrameFolderDataset(test_paths, test_labels, num_frames=num_frames, processor_name=model_name,augment=False)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    correct = 0
    total = 0

    with torch.no_grad():
        for videos, labels in tqdm(test_loader, desc="Evaluating"):
            videos = videos.to(DEVICE)   # shape: (B, C, T, H, W)
            labels = labels.to(DEVICE)

            outputs = model(videos).logits
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"\n Test Accuracy: {accuracy:.2f}%")

if __name__ == "__main__":
    main()