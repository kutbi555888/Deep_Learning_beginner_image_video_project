from __future__ import annotations

import random
import shutil
from pathlib import Path

from utils import CLASS_NAMES, RAW_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR, clear_dir, list_image_files, make_dirs, seed_everything


def split_files(files: list[Path], train_ratio: float = 0.70, val_ratio: float = 0.15) -> tuple[list[Path], list[Path], list[Path]]:
    files = files.copy()
    random.shuffle(files)

    total = len(files)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]
    return train_files, val_files, test_files


def copy_files(files: list[Path], target_folder: Path) -> None:
    target_folder.mkdir(parents=True, exist_ok=True)
    for file_path in files:
        shutil.copy2(file_path, target_folder / file_path.name)


def main() -> None:
    seed_everything(42)
    make_dirs()

    raw_all_dir = RAW_DIR / "all"
    if not raw_all_dir.exists():
        raise FileNotFoundError("Raw dataset not found. Run: python src/download_data.py")

    clear_dir(TRAIN_DIR)
    clear_dir(VAL_DIR)
    clear_dir(TEST_DIR)

    for class_name in CLASS_NAMES:
        class_files = list_image_files(raw_all_dir / class_name)
        if not class_files:
            raise RuntimeError(f"No images found for class: {class_name}")

        train_files, val_files, test_files = split_files(class_files)

        copy_files(train_files, TRAIN_DIR / class_name)
        copy_files(val_files, VAL_DIR / class_name)
        copy_files(test_files, TEST_DIR / class_name)

        print(
            class_name,
            "train:", len(train_files),
            "val:", len(val_files),
            "test:", len(test_files),
        )

    print("Prepared image dataset folders:")
    print("Train:", TRAIN_DIR)
    print("Val:", VAL_DIR)
    print("Test:", TEST_DIR)


if __name__ == "__main__":
    main()
