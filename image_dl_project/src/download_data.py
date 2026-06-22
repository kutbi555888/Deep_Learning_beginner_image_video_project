from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from utils import CLASS_NAMES, RAW_DIR, clear_dir, make_dirs, seed_everything


def _save_rgb_image(image_array: np.ndarray, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), bgr)


def _try_download_cifar10(max_per_class: int = 300) -> bool:
    try:
        from torchvision.datasets import CIFAR10
    except Exception as exc:
        print(f"torchvision import failed: {exc}")
        return False

    try:
        dataset = CIFAR10(root=str(RAW_DIR / "cifar_cache"), train=True, download=False)
    except Exception as exc:
        print(f"CIFAR-10 download failed: {exc}")
        return False

    label_to_name = {4: "deer", 7: "horse"}
    counts = {name: 0 for name in CLASS_NAMES}
    output_all_dir = RAW_DIR / "all"
    clear_dir(output_all_dir)

    for image, label in tqdm(dataset, desc="Saving CIFAR-10 subset"):
        if label not in label_to_name:
            continue

        class_name = label_to_name[label]
        if counts[class_name] >= max_per_class:
            continue

        image_array = np.array(image.convert("RGB"))
        save_path = output_all_dir / class_name / f"{class_name}_{counts[class_name]:04d}.png"
        _save_rgb_image(image_array, save_path)
        counts[class_name] += 1

        if all(count >= max_per_class for count in counts.values()):
            break

    print("Saved CIFAR-10 subset:", counts)
    return all(count > 0 for count in counts.values())


def _draw_deer(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int) -> None:
    cx = int(rng.integers(40, size - 40))
    cy = int(rng.integers(45, size - 45))
    body_len = int(rng.integers(45, 70))
    wing = int(rng.integers(20, 35))
    color = tuple(int(x) for x in rng.integers(60, 230, size=3))

    draw.polygon([
        (cx - body_len // 2, cy),
        (cx + body_len // 2, cy - 8),
        (cx + body_len // 2 + 10, cy),
        (cx + body_len // 2, cy + 8),
    ], fill=color)
    draw.polygon([(cx - 5, cy), (cx - 25, cy - wing), (cx + 12, cy - 5)], fill=color)
    draw.polygon([(cx - 5, cy), (cx - 25, cy + wing), (cx + 12, cy + 5)], fill=color)
    draw.polygon([(cx - body_len // 2, cy), (cx - body_len // 2 - 14, cy - 13), (cx - body_len // 2 + 5, cy - 2)], fill=color)


def _draw_horse(draw: ImageDraw.ImageDraw, rng: np.random.Generator, size: int) -> None:
    x1 = int(rng.integers(25, 50))
    y1 = int(rng.integers(65, 85))
    w = int(rng.integers(55, 85))
    h = int(rng.integers(25, 40))
    color = tuple(int(x) for x in rng.integers(60, 230, size=3))

    draw.rounded_rectangle((x1, y1, x1 + w, y1 + h), radius=8, fill=color)
    draw.polygon([(x1 + 15, y1), (x1 + 30, y1 - 20), (x1 + 55, y1 - 20), (x1 + 70, y1)], fill=color)
    draw.ellipse((x1 + 10, y1 + h - 5, x1 + 25, y1 + h + 10), fill=(20, 20, 20))
    draw.ellipse((x1 + w - 25, y1 + h - 5, x1 + w - 10, y1 + h + 10), fill=(20, 20, 20))
    draw.rectangle((x1 + 32, y1 - 16, x1 + 52, y1 - 2), fill=(190, 220, 255))


def _create_synthetic_dataset(num_per_class: int = 300, image_size: int = 128) -> None:
    print("Creating synthetic fallback image dataset...")
    output_all_dir = RAW_DIR / "all"
    clear_dir(output_all_dir)
    rng = np.random.default_rng(42)

    for class_name in CLASS_NAMES:
        class_dir = output_all_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for index in tqdm(range(num_per_class), desc=f"Creating {class_name}"):
            bg = tuple(int(x) for x in rng.integers(215, 256, size=3))
            image = Image.new("RGB", (image_size, image_size), color=bg)
            draw = ImageDraw.Draw(image)

            # light noise dots make the synthetic task less perfectly clean
            for _ in range(60):
                x = int(rng.integers(0, image_size))
                y = int(rng.integers(0, image_size))
                shade = int(rng.integers(180, 255))
                draw.point((x, y), fill=(shade, shade, shade))

            if class_name == "deer":
                _draw_deer(draw, rng, image_size)
            else:
                _draw_horse(draw, rng, image_size)

            save_path = class_dir / f"{class_name}_{index:04d}.png"
            image.save(save_path)


def main() -> None:
    seed_everything(42)
    make_dirs()

    success = _try_download_cifar10(max_per_class=300)
    if not success:
        _create_synthetic_dataset(num_per_class=300, image_size=128)

    print("Raw image dataset is ready in:", RAW_DIR / "all")


if __name__ == "__main__":
    main()
