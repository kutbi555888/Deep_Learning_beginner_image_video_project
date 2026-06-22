from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from PIL import Image

from dataset import build_eval_transform
from model import SimpleVideoClassifier
from utils import MODELS_DIR, PREDICTIONS_DIR, TEST_DIR, list_image_files, load_json, make_dirs


def find_default_sequence_folder() -> Path:
    class_dirs = sorted([p for p in TEST_DIR.iterdir() if p.is_dir()]) if TEST_DIR.exists() else []
    for class_dir in class_dirs:
        for sequence_folder in sorted([p for p in class_dir.iterdir() if p.is_dir()]):
            if list_image_files(sequence_folder):
                return sequence_folder
    raise FileNotFoundError("No test sequence found. Run the full pipeline first.")


def extract_sequence_from_video(video_path: Path, temp_dir: Path, sequence_length: int = 8) -> Path:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frames = []
    while True:
        success, frame = cap.read()
        if not success:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < sequence_length:
        raise RuntimeError("Video does not have enough frames")

    indices = [round(i * (len(frames) - 1) / (sequence_length - 1)) for i in range(sequence_length)]
    seq_dir = temp_dir / "sequence"
    seq_dir.mkdir(parents=True, exist_ok=True)
    for i, idx in enumerate(indices):
        cv2.imwrite(str(seq_dir / f"frame_{i:03d}.jpg"), frames[idx])
    return seq_dir


def load_sequence_tensor(sequence_folder: Path, image_size: int = 128) -> torch.Tensor:
    transform = build_eval_transform(image_size)
    frame_paths = list_image_files(sequence_folder)
    frames = []
    for frame_path in frame_paths:
        image = Image.open(frame_path).convert("RGB")
        frames.append(transform(image))
    return torch.stack(frames, dim=0).unsqueeze(0)  # [1, T, C, H, W]


def save_preview(sequence_folder: Path, output_path: Path, title: str) -> None:
    frame_paths = list_image_files(sequence_folder)
    preview_frames = frame_paths[:8]
    plt.figure(figsize=(12, 3))
    for idx, frame_path in enumerate(preview_frames):
        image = Image.open(frame_path).convert("RGB")
        plt.subplot(1, len(preview_frames), idx + 1)
        plt.imshow(image)
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one video or one prepared sequence folder.")
    parser.add_argument("--video_path", type=str, default=None)
    parser.add_argument("--sequence_folder", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--sequence_length", type=int, default=8)
    args = parser.parse_args()

    make_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class_info = load_json(MODELS_DIR / "class_names.json")
    class_names = class_info["class_names"]

    model = SimpleVideoClassifier(num_classes=len(class_names)).to(device)
    model_path = MODELS_DIR / "best_video_model.pth"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    temp_dir_obj = None
    if args.video_path:
        temp_dir_obj = tempfile.TemporaryDirectory()
        sequence_folder = extract_sequence_from_video(Path(args.video_path), Path(temp_dir_obj.name), args.sequence_length)
        source_name = Path(args.video_path).stem
    elif args.sequence_folder:
        sequence_folder = Path(args.sequence_folder)
        source_name = sequence_folder.name
    else:
        sequence_folder = find_default_sequence_folder()
        source_name = sequence_folder.name

    tensor = load_sequence_tensor(sequence_folder, args.image_size).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        confidence, pred_index = torch.max(probs, dim=0)

    pred_class = class_names[pred_index.item()]
    confidence_value = confidence.item()

    print("Source:", source_name)
    print("Prediction:", pred_class)
    print("Confidence:", round(confidence_value, 4))

    preview_path = PREDICTIONS_DIR / f"video_prediction_{source_name}.png"
    save_preview(sequence_folder, preview_path, f"Prediction: {pred_class} ({confidence_value:.2f})")
    print("Saved prediction preview:", preview_path)

    if temp_dir_obj is not None:
        temp_dir_obj.cleanup()


if __name__ == "__main__":
    main()
