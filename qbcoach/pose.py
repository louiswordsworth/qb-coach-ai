"""Pose extraction with MediaPipe Pose Landmarker (Tasks API).

Output is a PoseSequence: plain numpy arrays, so everything downstream is easy
to test without running MediaPipe. Sequences can be cached to .npz so you only
run the (slow) pose model once per clip.

Handles two real-world problems found in the dataset:
- several people in frame: detect up to `num_poses` people per frame and
  follow the target (e.g. the darkest-dressed person) through the clip
- phone held upside down or sideways: with rotation="auto", try each
  orientation on a few frames and use the one where people stand upright
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .people import Candidate, describe, select_track
from .video import iter_frames, rotate_frame, video_info

N_LANDMARKS = 33
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "pose_landmarker_full.task"


@dataclass
class PoseSequence:
    """Landmarks for every frame of a clip. Missing detections are NaN.

    image:      (T, 33, 2) pixel coordinates (after rotation), x to the right, y DOWN the image
    world:      (T, 33, 3) metres, origin between the hips, y DOWN (MediaPipe convention)
    visibility: (T, 33)    0..1, how confident MediaPipe is that the point is visible
    rotation:   degrees clockwise the video frames were rotated to make people upright
    """

    image: np.ndarray
    world: np.ndarray
    visibility: np.ndarray
    fps: float
    width: int
    height: int
    rotation: int = 0

    @property
    def n_frames(self) -> int:
        return self.image.shape[0]

    @property
    def detected(self) -> np.ndarray:
        return np.isfinite(self.image[:, 0, 0])

    def copy(self) -> "PoseSequence":
        return PoseSequence(self.image.copy(), self.world.copy(), self.visibility.copy(),
                            self.fps, self.width, self.height, self.rotation)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, image=self.image, world=self.world, visibility=self.visibility,
                            meta=np.array([self.fps, self.width, self.height, self.rotation], dtype=float))

    @classmethod
    def load(cls, path: str | Path) -> "PoseSequence":
        d = np.load(path)
        meta = list(d["meta"]) + [0.0] * (4 - len(d["meta"]))
        fps, w, h, rot = meta[:4]
        return cls(d["image"], d["world"], d["visibility"], float(fps), int(w), int(h), int(rot))


def _landmarker(model_path: Path, video_mode: bool, num_poses: int, min_detection: float, min_tracking: float):
    from mediapipe.tasks.python import BaseOptions, vision

    if not model_path.exists():
        raise FileNotFoundError(
            f"Pose model not found at {model_path}. Run `python -m qbcoach download-model` first.")
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection,
        min_pose_presence_confidence=min_detection,
        min_tracking_confidence=min_tracking,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _mp_image(frame_bgr):
    import cv2
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))


def detect_rotation(video_path: str | Path, model_path: Path, samples: int = 6) -> int:
    """Try 0/180/90/270 degrees on a few frames; return the one where people look most upright."""
    info = video_info(video_path)
    picks = set(np.linspace(0, max(info.frame_count - 1, 0), samples).astype(int))
    frames = [f for i, f in iter_frames(video_path) if i in picks]
    best, best_score = 0, -1
    with _landmarker(model_path, False, 1, 0.5, 0.5) as lm:
        for rot in (0, 180, 90, 270):
            score = 0
            for f in frames:
                res = lm.detect(_mp_image(rotate_frame(f, rot)))
                if res.pose_landmarks:
                    p = res.pose_landmarks[0]
                    upright = p[0].y < (p[23].y + p[24].y) / 2 < (p[27].y + p[28].y) / 2
                    score += 2 if upright else 1
            if score > best_score:
                best, best_score = rot, score
            if rot == 0 and score >= 2 * len(frames) - 2:   # clearly upright already: skip the rest
                break
    return best


def save_candidates(path, per_frame: list[list[Candidate]], meta: dict) -> None:
    """Every detected person in every frame, so person selection can be re-run without MediaPipe."""
    T, K = len(per_frame), max([len(f) for f in per_frame] + [1])
    img = np.full((T, K, N_LANDMARKS, 2), np.nan); wld = np.full((T, K, N_LANDMARKS, 3), np.nan)
    vis = np.zeros((T, K, N_LANDMARKS)); dark = np.full((T, K), np.nan); count = np.zeros(T, int)
    for t, f in enumerate(per_frame):
        count[t] = len(f)
        for k, c in enumerate(f):
            img[t, k], wld[t, k], vis[t, k], dark[t, k] = c.image, c.world, c.visibility, c.darkness
    np.savez_compressed(path, image=img, world=wld, visibility=vis, darkness=dark, count=count,
                        meta=np.array([meta["fps"], meta["width"], meta["height"], meta["rotation"]], float))


def load_candidates(path) -> tuple[list[list[Candidate]], dict]:
    d = np.load(path)
    fps, w, h, rot = d["meta"]
    per_frame = []
    for t, n in enumerate(d["count"]):
        frame = []
        for k in range(n):
            c = Candidate(d["image"][t, k], d["world"][t, k], d["visibility"][t, k], float(d["darkness"][t, k]))
            c.centre = (c.image[23] + c.image[24]) / 2
            ys = c.image[[0, 27, 28], 1]
            c.height = float(np.nanmax(ys) - np.nanmin(ys)) if np.all(np.isfinite(ys)) else 0.0
            frame.append(c)
        per_frame.append(frame)
    return per_frame, {"fps": float(fps), "width": int(w), "height": int(h), "rotation": int(rot)}


def sequence_from_candidates(per_frame: list[list[Candidate]], meta: dict, num_poses: int,
                             target: str) -> PoseSequence:
    choice = select_track(per_frame, meta["width"], target) if num_poses > 1 else \
        [0 if c else None for c in per_frame]
    T = len(per_frame)
    image = np.full((T, N_LANDMARKS, 2), np.nan)
    world = np.full((T, N_LANDMARKS, 3), np.nan)
    vis = np.zeros((T, N_LANDMARKS))
    for t, k in enumerate(choice):
        if k is not None:
            c = per_frame[t][k]
            image[t], world[t], vis[t] = c.image, c.world, c.visibility
    return PoseSequence(image, world, vis, meta["fps"], meta["width"], meta["height"], meta["rotation"])


def extract_pose(
    video_path: str | Path,
    model_path: str | Path | None = None,
    min_detection: float = 0.5,
    min_tracking: float = 0.5,
    max_frames: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    num_poses: int = 1,
    target: str = "darkest",
    rotation: int | str = 0,
    candidates_cache: str | Path | None = None,
) -> PoseSequence:
    """Run MediaPipe on every frame of a video and return one person's landmarks.

    num_poses > 1: detect several people and follow `target` ("darkest" clothing,
    or "largest" = nearest the camera) through the clip.
    rotation: 0/90/180/270, or "auto" to detect it.
    candidates_cache: .npz path; if it exists, MediaPipe is skipped and only the
    person selection is re-run. If not, it's written for next time.
    """
    if candidates_cache and Path(candidates_cache).exists():
        per_frame, meta = load_candidates(candidates_cache)
        return sequence_from_candidates(per_frame, meta, num_poses, target)

    model_path = Path(model_path or DEFAULT_MODEL)
    info = video_info(video_path)
    rot = detect_rotation(video_path, model_path) if rotation == "auto" else int(rotation)
    width, height = (info.height, info.width) if rot in (90, 270) else (info.width, info.height)

    per_frame: list[list[Candidate]] = []
    with _landmarker(model_path, True, num_poses, min_detection, min_tracking) as landmarker:
        for i, frame in iter_frames(video_path, max_frames, rot):
            result = landmarker.detect_for_video(_mp_image(frame), int(round(i * 1000.0 / info.fps)))
            cands = []
            for pl, wl in zip(result.pose_landmarks, result.pose_world_landmarks):
                c = Candidate(
                    image=np.array([(p.x * width, p.y * height) for p in pl], dtype=float),
                    world=np.array([(p.x, p.y, p.z) for p in wl], dtype=float),
                    visibility=np.array([p.visibility if p.visibility is not None else 1.0 for p in pl]),
                )
                cands.append(describe(frame, c) if num_poses > 1 else c)
            per_frame.append(cands)
            if progress:
                progress(i + 1, info.frame_count)

    meta = {"fps": info.fps, "width": width, "height": height, "rotation": rot}
    if candidates_cache:
        Path(candidates_cache).parent.mkdir(parents=True, exist_ok=True)
        save_candidates(candidates_cache, per_frame, meta)
    return sequence_from_candidates(per_frame, meta, num_poses, target)
