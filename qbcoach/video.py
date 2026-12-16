"""Reading video files with OpenCV."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    fps_was_guessed: bool = False


def video_info(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    info = VideoInfo(
        fps=fps,
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    cap.release()
    # Read the real frame rate from the file; never assume 30.
    # Some files report nonsense, so fall back to 30 and say so.
    if not (1.0 <= fps <= 1000.0):
        info.fps, info.fps_was_guessed = 30.0, True
    return info


_ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_frame(frame: np.ndarray, rotation: int) -> np.ndarray:
    return cv2.rotate(frame, _ROTATE[rotation]) if rotation else frame


def iter_frames(path: str | Path, max_frames: int | None = None,
                rotation: int = 0) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame), rotated clockwise by `rotation` degrees (0/90/180/270)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, rotate_frame(frame, rotation)
            i += 1
            if max_frames is not None and i >= max_frames:
                break
    finally:
        cap.release()
