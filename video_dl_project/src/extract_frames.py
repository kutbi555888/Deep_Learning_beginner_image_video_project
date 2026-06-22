from __future__ import annotations

import cv2
from tqdm import tqdm

from utils import EXTRACTED_FRAMES_DIR, RAW_VIDEO_DIR, clear_dir, list_video_files, make_dirs


def extract_frames_from_video(video_path, output_folder, save_every_n: int = 1) -> int:
    output_folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_index = 0
    saved_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_index % save_every_n == 0:
            save_path = output_folder / f"frame_{frame_index:05d}.jpg"
            cv2.imwrite(str(save_path), frame)
            saved_count += 1

        frame_index += 1

    cap.release()
    return saved_count


def main() -> None:
    make_dirs()
    videos = list_video_files(RAW_VIDEO_DIR)
    if not videos:
        raise FileNotFoundError("No videos found. Run: python src/download_videos.py")

    clear_dir(EXTRACTED_FRAMES_DIR)

    for video_path in tqdm(videos, desc="Extracting frames"):
        class_name = video_path.parent.name
        video_name = video_path.stem
        output_folder = EXTRACTED_FRAMES_DIR / class_name / video_name
        saved_count = extract_frames_from_video(video_path, output_folder, save_every_n=1)
        print(f"{video_path.name}: saved {saved_count} frames")

    print("Extracted frames are ready in:", EXTRACTED_FRAMES_DIR)


if __name__ == "__main__":
    main()
