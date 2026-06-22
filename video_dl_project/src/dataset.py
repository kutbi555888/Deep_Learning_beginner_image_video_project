from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils import CLASS_NAMES, TEST_DIR, TRAIN_DIR, VAL_DIR, list_image_files


def build_train_transform(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


def build_eval_transform(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


class VideoSequenceDataset(Dataset):
    def __init__(self, root_dir: Path, transform: Callable | None = None, class_names: List[str] | None = None) -> None:
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.class_names = class_names or CLASS_NAMES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.samples: list[tuple[Path, int]] = []

        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for sequence_folder in sorted([p for p in class_dir.iterdir() if p.is_dir()]):
                if list_image_files(sequence_folder):
                    self.samples.append((sequence_folder, self.class_to_idx[class_name]))

        if not self.samples:
            raise RuntimeError(f"No sequence samples found in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sequence_folder, label = self.samples[index]
        frame_paths = list_image_files(sequence_folder)

        frames = []
        for frame_path in frame_paths:
            image = Image.open(frame_path).convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
            frames.append(image)

        video_tensor = torch.stack(frames, dim=0)  # [T, C, H, W]
        return video_tensor, torch.tensor(label, dtype=torch.long)


def build_datasets(image_size: int = 128):
    train_dataset = VideoSequenceDataset(TRAIN_DIR, transform=build_train_transform(image_size), class_names=CLASS_NAMES)
    val_dataset = VideoSequenceDataset(VAL_DIR, transform=build_eval_transform(image_size), class_names=CLASS_NAMES)
    test_dataset = VideoSequenceDataset(TEST_DIR, transform=build_eval_transform(image_size), class_names=CLASS_NAMES)
    return train_dataset, val_dataset, test_dataset


def build_loaders(batch_size: int = 2, image_size: int = 128, num_workers: int = 0):
    train_dataset, val_dataset, test_dataset = build_datasets(image_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, CLASS_NAMES
