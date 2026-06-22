from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from dataset import build_loaders
from model import SimpleVideoClassifier
from utils import MODELS_DIR, PLOTS_DIR, make_dirs, plot_confusion_matrix, save_json


def main() -> None:
    make_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, _, test_loader, class_names = build_loaders(batch_size=2, image_size=128, num_workers=0)
    model = SimpleVideoClassifier(num_classes=len(class_names)).to(device)

    model_path = MODELS_DIR / "best_video_model.pth"
    if not model_path.exists():
        raise FileNotFoundError("Model not found. Run: python src/train.py")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    matrix = np.zeros((len(class_names), len(class_names)), dtype=int)

    with torch.no_grad():
        for videos, labels in test_loader:
            videos = videos.to(device)
            labels = labels.to(device)
            outputs = model(videos)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

            for true_label, pred_label in zip(labels.cpu().numpy(), preds.cpu().numpy()):
                matrix[true_label, pred_label] += 1

    test_loss = total_loss / max(total_samples, 1)
    test_acc = total_correct / max(total_samples, 1)

    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print("Confusion matrix:")
    print(matrix)

    plot_confusion_matrix(matrix, class_names, PLOTS_DIR / "confusion_matrix.png")
    save_json({"test_loss": test_loss, "test_accuracy": test_acc}, PLOTS_DIR / "test_metrics.json")


if __name__ == "__main__":
    main()
