from __future__ import annotations

import cv2

from utils import RAW_VIDEO_DIR, list_video_files, make_dirs


def inspect_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print("Could not open:", video_path)
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps else 0
    cap.release()

    print("Video:", video_path)
    print("  total frames:", total_frames)
    print("  fps:", round(fps, 2))
    print("  width:", width)
    print("  height:", height)
    print("  duration seconds:", round(duration, 2))


def main() -> None:
    make_dirs()
    videos = list_video_files(RAW_VIDEO_DIR)
    if not videos:
        raise FileNotFoundError("No videos found. Run: python src/download_videos.py")

    for video_path in videos:
        inspect_video(video_path)


if __name__ == "__main__":
    main()
