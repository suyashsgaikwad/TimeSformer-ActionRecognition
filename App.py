import gradio as gr
import torch
import os
import numpy as np
import cv2
from PIL import Image
from transformers import TimesformerForVideoClassification, AutoImageProcessor


MODEL_PATH = "Models/best_model_2025-07-07_10-09-37.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 25
NUM_FRAMES = 8
MODEL_NAME = "facebook/timesformer-base-finetuned-k400"


CLASS_NAMES = sorted(os.listdir("C:/Users/suyas/Desktop/Projects/Action Recognition/Dataset Split/train"))


model = TimesformerForVideoClassification.from_pretrained(
    MODEL_NAME,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True
)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state"])
model.to(DEVICE)
model.eval()

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)


def extract_frames(video_path, num_frames=NUM_FRAMES):
    """Extract evenly spaced frames from a video"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frame_indices = np.linspace(0, total_frames - 1, num_frames).astype(int)
    frames = []
    
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i in frame_indices:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    
    cap.release()
    return frames


def predict_action(video_path):
    frames = extract_frames(video_path, NUM_FRAMES)
    inputs = processor(frames, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs).logits
        pred_class = torch.argmax(outputs, dim=1).item()
        confidence = torch.softmax(outputs, dim=1)[0, pred_class].item() * 100

    return f"Predicted Action: {CLASS_NAMES[pred_class]} ({confidence:.2f}% confidence)"



interface = gr.Interface(
    fn=predict_action,
    inputs=gr.Video(label="Upload a Video"),
    outputs="text",
    title="Action Recognition Demo",
    description="Upload a video and the TimeSformer model will predict the action."
)

if __name__ == "__main__":
    interface.launch()
