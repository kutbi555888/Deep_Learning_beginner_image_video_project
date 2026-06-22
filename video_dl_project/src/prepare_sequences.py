from __future__ import annotations

import random
import shutil
from pathlib import Path

from tqdm import tqdm

from utils import (
    CLASS_NAMES,
    EXTRACTED_FRAMES_DIR,
    SEQUENCES_DIR,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
    clear_dir,
    list_image_files,
    make_dirs,
    seed_everything,
)


SEQUENCE_LENGTH = 8
STRIDE = 2
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15


def copy_sequence_frames(frame_files: list[Path], sequence_folder: Path) -> None:
    sequence_folder.mkdir(parents=True, exist_ok=True)

    for index, frame_path in enumerate(frame_files):
        target_path = sequence_folder / f"frame_{index:03d}.jpg"
        shutil.copy2(frame_path, target_path)


def build_sequence_folders() -> None:
    all_sequences_dir = SEQUENCES_DIR / "all"
    clear_dir(all_sequences_dir)

    for class_name in CLASS_NAMES:
        class_frames_root = EXTRACTED_FRAMES_DIR / class_name
        class_sequences_root = all_sequences_dir / class_name
        class_sequences_root.mkdir(parents=True, exist_ok=True)

        if not class_frames_root.exists():
            print("Frame folder not found:", class_frames_root)
            continue

        video_folders = sorted([p for p in class_frames_root.iterdir() if p.is_dir()])

        sequence_count = 0

        for video_folder in tqdm(video_folders, desc=f"Building {class_name} sequences"):
            frames = list_image_files(video_folder)

            if len(frames) < SEQUENCE_LENGTH:
                print("Skipping, not enough frames:", video_folder)
                continue

            for start_index in range(0, len(frames) - SEQUENCE_LENGTH + 1, STRIDE):
                selected_frames = frames[start_index : start_index + SEQUENCE_LENGTH]

                sequence_name = f"{video_folder.name}_seq_{sequence_count:04d}"
                sequence_folder = class_sequences_root / sequence_name

                copy_sequence_frames(selected_frames, sequence_folder)

                sequence_count += 1

        print(f"{class_name}: created {sequence_count} sequences")


def split_one_class(class_name: str, sequence_folders: list[Path]) -> None:
    random.shuffle(sequence_folders)

    total = len(sequence_folders)

    if total == 0:
        print(class_name, "train:", 0, "val:", 0, "test:", 0)
        return

    if total == 1:
        train_folders = sequence_folders
        val_folders = []
        test_folders = []

    elif total == 2:
        train_folders = sequence_folders[:1]
        val_folders = []
        test_folders = sequence_folders[1:]

    else:
        train_end = max(1, int(total * TRAIN_RATIO))
        val_end = train_end + max(1, int(total * VAL_RATIO))

        if val_end >= total:
            val_end = total - 1

        train_folders = sequence_folders[:train_end]
        val_folders = sequence_folders[train_end:val_end]
        test_folders = sequence_folders[val_end:]

    splits = {
        TRAIN_DIR: train_folders,
        VAL_DIR: val_folders,
        TEST_DIR: test_folders,
    }

    for split_root, folders in splits.items():
        for folder in folders:
            target = split_root / class_name / folder.name
            target.parent.mkdir(parents=True, exist_ok=True)

            if target.exists():
                shutil.rmtree(target)

            shutil.copytree(folder, target)

    print(
        class_name,
        "train:", len(train_folders),
        "val:", len(val_folders),
        "test:", len(test_folders),
    )


def split_sequences() -> None:
    clear_dir(TRAIN_DIR)
    clear_dir(VAL_DIR)
    clear_dir(TEST_DIR)

    all_sequences_dir = SEQUENCES_DIR / "all"

    for class_name in CLASS_NAMES:
        class_sequences_dir = all_sequences_dir / class_name

        if not class_sequences_dir.exists():
            print("Sequence folder not found:", class_sequences_dir)
            continue

        sequence_folders = sorted([p for p in class_sequences_dir.iterdir() if p.is_dir()])

        split_one_class(class_name, sequence_folders)


def main() -> None:
    seed_everything(42)
    make_dirs()

    build_sequence_folders()
    split_sequences()

    print("Sequence dataset is ready:")
    print("Train:", TRAIN_DIR)
    print("Val:", VAL_DIR)
    print("Test:", TEST_DIR)


if __name__ == "__main__":
    main()