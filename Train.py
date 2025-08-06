import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import TimesformerForVideoClassification
from torch.optim.lr_scheduler import CosineAnnealingLR
from Dataset import FrameFolderDataset
from datetime import datetime
import time
import copy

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

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_root = "C:\\Users\\suyas\\Desktop\\Projects\\Action Recognition\\Dataset Split"
    num_frames = 8
    batch_size = 4
    num_epochs = 20
    num_classes = 25
    learning_rate = 5e-5
    model_name = "facebook/timesformer-base-finetuned-k400"

    train_paths, train_labels = collect_video_paths(os.path.join(dataset_root, "train"))
    val_paths, val_labels     = collect_video_paths(os.path.join(dataset_root, "val"))
    

    train_dataset = FrameFolderDataset(train_paths, train_labels, num_frames=num_frames, processor_name=model_name, augment=True)
    val_dataset   = FrameFolderDataset(val_paths, val_labels, num_frames=num_frames, processor_name=model_name, augment=False)
    

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    

    model = TimesformerForVideoClassification.from_pretrained(model_name,num_labels=num_classes,ignore_mismatched_sizes=True).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=20)

    os.makedirs("logs", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = os.path.join("logs", f"train_log_{timestamp}.txt")

    with open(log_path, "w") as log_file:
        log_file.write(f"Training Log - Started at {timestamp}\n\n")
        num_epochs = 20
        patience = 5
        best_val_acc = 0.0
        patience_counter = 0

        best_checkpoint = {
            'epoch': 0,
            'model_state': None,
            'optimizer_state': None,
            'scheduler_state': None,
            'val_acc': 0.0
        }

        for epoch in range(num_epochs):
            start_time = time.time()

            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for videos, labels in train_loader:
                videos = videos.to(device)  # Shape: [B, 3, T, 224, 224]
                labels = labels.to(device)

                optimizer.zero_grad()
                outputs = model(pixel_values=videos).logits
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            scheduler.step()
            acc = 100 * correct / total
            epoch_time = time.time() - start_time
            formatted_time = time.strftime("%H:%M:%S", time.gmtime(epoch_time))
            log_line = f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss:.4f} - Acc: {acc:.2f}% - Time: {formatted_time}"
            print(log_line)
            log_file.write(log_line + "\n")

            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for videos, labels in val_loader:
                    videos = videos.to(device)
                    labels = labels.to(device)
                    outputs = model(pixel_values=videos).logits
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            val_acc = 100 * correct / total
            val_log_line = f"\nValidation Accuracy: {val_acc:.2f}%"
            print(val_log_line)
            log_file.write(val_log_line + "\n")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0

                best_checkpoint = {
                    'epoch': epoch,
                    'model_state': copy.deepcopy(model.state_dict()),
                    'optimizer_state': copy.deepcopy(optimizer.state_dict()),
                    'scheduler_state': copy.deepcopy(scheduler.state_dict()),
                    'val_acc': val_acc
                }

                torch.save(best_checkpoint, f"Models\\best_model_{timestamp}.pth")
                print(f"Model improved. Saved checkpoint at epoch {epoch} (Val Acc: {val_acc:.2f}%)")

            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f" Early stopping triggered. Best Val Acc: {best_val_acc:.2f}% at epoch {best_checkpoint['epoch']}")
                    break
    checkpoint = torch.load(f"Models\\best_model_{timestamp}.pth")
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer_state'])
    scheduler.load_state_dict(checkpoint['scheduler_state'])
    print(f"Best model from epoch {checkpoint['epoch']} restored with Val Acc: {checkpoint['val_acc']:.2f}%")    
if __name__ == "__main__":
    main()
