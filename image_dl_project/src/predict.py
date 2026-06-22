from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image

from dataset import build_eval_transform
from model import SimpleCNN
from utils import MODELS_DIR, PREDICTIONS_DIR, TEST_DIR, list_image_files, load_json, make_dirs


def find_default_image() -> Path:
    images = list_image_files(TEST_DIR)
    if not images:
        raise FileNotFoundError("No test image found. Run download_data.py, prepare_data.py, and train.py first.")
    return images[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict one image with the trained CNN model.")
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--image_size", type=int, default=128)
    args = parser.parse_args()

    make_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    class_info = load_json(MODELS_DIR / "class_names.json")
    class_names = class_info["class_names"]

    model = SimpleCNN(num_classes=len(class_names)).to(device)
    model_path = MODELS_DIR / "best_cnn_model.pth"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    image_path = Path(args.image_path) if args.image_path else find_default_image()
    image = Image.open(image_path).convert("RGB")
    transform = build_eval_transform(args.image_size)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        confidence, pred_index = torch.max(probs, dim=0)

    pred_class = class_names[pred_index.item()]
    confidence_value = confidence.item()

    print("Image:", image_path)
    print("Prediction:", pred_class)
    print("Confidence:", round(confidence_value, 4))

    plt.figure(figsize=(5, 5))
    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Prediction: {pred_class} ({confidence_value:.2f})")
    output_path = PREDICTIONS_DIR / f"prediction_{image_path.stem}.png"
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print("Saved prediction preview:", output_path)


if __name__ == "__main__":
    main()
