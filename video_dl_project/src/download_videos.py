from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from tqdm import tqdm

from utils import CLASS_NAMES, RAW_VIDEO_DIR, clear_dir, make_dirs, seed_everything


def draw_stick_figure(frame: np.ndarray, center_x: int, center_y: int, phase: float, speed_type: str) -> np.ndarray:
    color = (20, 20, 20)
    thickness = 3

    head_center = (center_x, center_y - 45)
    body_top = (center_x, center_y - 30)
    body_bottom = (center_x, center_y + 15)

    leg_swing = int(18 * np.sin(phase))
    arm_swing = int(16 * np.sin(phase + np.pi))

    if speed_type == "playing_golf":
        leg_swing = int(28 * np.sin(phase))
        arm_swing = int(24 * np.sin(phase + np.pi))

    left_hand = (center_x - 18, center_y - 8 + arm_swing)
    right_hand = (center_x + 18, center_y - 8 - arm_swing)
    left_foot = (center_x - 12 + leg_swing, center_y + 50)
    right_foot = (center_x + 12 - leg_swing, center_y + 50)

    cv2.circle(frame, head_center, 13, color, thickness)
    cv2.line(frame, body_top, body_bottom, color, thickness)
    cv2.line(frame, (center_x, center_y - 15), left_hand, color, thickness)
    cv2.line(frame, (center_x, center_y - 15), right_hand, color, thickness)
    cv2.line(frame, body_bottom, left_foot, color, thickness)
    cv2.line(frame, body_bottom, right_foot, color, thickness)

    return frame


def create_video(save_path: Path, class_name: str, index: int, width: int = 160, height: int = 128, fps: int = 12, total_frames: int = 72) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(save_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {save_path}")

    rng = np.random.default_rng(42 + index)
    speed = 1.0 if class_name == "playing_basketball" else 2.4
    start_x = 25 + int(rng.integers(-4, 5))

    for frame_idx in range(total_frames):
        frame = np.full((height, width, 3), 245, dtype=np.uint8)
        cv2.line(frame, (0, height - 18), (width, height - 18), (120, 120, 120), 2)

        center_x = start_x + int(frame_idx * speed)
        center_x = min(max(center_x, 25), width - 25)
        center_y = height - 65
        phase_speed = 0.22 if class_name == "playing_basketball" else 0.50
        phase = frame_idx * phase_speed

        frame = draw_stick_figure(frame, center_x, center_y, phase, class_name)

        label_text = class_name
        cv2.putText(frame, label_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 50, 50), 1)
        writer.write(frame)

    writer.release()


def main() -> None:
    seed_everything(42)
    make_dirs()
#   clear_dir(RAW_VIDEO_DIR)

    videos_per_class = 10
    for class_name in CLASS_NAMES:
        class_dir = RAW_VIDEO_DIR / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for index in tqdm(range(videos_per_class), desc=f"Creating {class_name} videos"):
            save_path = class_dir / f"{class_name}_{index:02d}.mp4"
            create_video(save_path, class_name, index)

    print("Synthetic video dataset is ready in:", RAW_VIDEO_DIR)


if __name__ == "__main__":
    main()
