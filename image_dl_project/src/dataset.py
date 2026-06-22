from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils import TEST_DIR, TRAIN_DIR, VAL_DIR


def build_train_transform(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


def build_eval_transform(image_size: int = 128) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])


def build_datasets(image_size: int = 128):
    train_dataset = datasets.ImageFolder(root=str(TRAIN_DIR), transform=build_train_transform(image_size))
    val_dataset = datasets.ImageFolder(root=str(VAL_DIR), transform=build_eval_transform(image_size))
    test_dataset = datasets.ImageFolder(root=str(TEST_DIR), transform=build_eval_transform(image_size))
    return train_dataset, val_dataset, test_dataset


def build_loaders(batch_size: int = 16, image_size: int = 128, num_workers: int = 0):
    train_dataset, val_dataset, test_dataset = build_datasets(image_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_dataset.classes
