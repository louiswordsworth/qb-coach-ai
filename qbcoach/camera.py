"""Camera-motion compensation, so the tool works when the phone pans, zooms or shakes.

Foot plant and release are found from how fast the ankle and wrist move in
the image. If the camera pans, everything in the image moves, so a planted
foot looks like it's moving. To undo that:

1. For each pair of consecutive frames, find corners on the BACKGROUND
   (the thrower is masked out) and track them with optical flow.
2. Fit a similarity transform (shift + zoom + small rotation) to how those
   points moved. RANSAC ignores points that don't fit, e.g. other players
   running past.
3. Chain the frame-to-frame transforms so every frame maps back onto the
   first frame's coordinates.
4. Apply that to the tracked joints. The result is where each joint would
   have been if the camera had stayed exactly where it started.

Assumption: the phone pans/zooms/shakes from roughly one spot. If the person
filming walks alongside the thrower, near and far parts of the background
move by different amounts (parallax), and a single transform can't undo that
exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .pose import PoseSequence
from .video import iter_frames


@dataclass
class CameraMotion:
    transforms: np.ndarray   # (T, 3, 3): maps a pixel in frame t to frame 0's coordinates
    tracked: np.ndarray      # (T,) True if frame t's movement was measured (not assumed)
    width: int

    @property
    def n_frames(self) -> int:
        return len(self.transforms)

    @property
    def tracked_frac(self) -> float:
        return float(self.tracked[1:].mean()) if self.n_frames > 1 else 1.0

    @property
    def max_shift_frac(self) -> float:
        """Furthest the view drifted from where it started, as a fraction of frame width."""
        centre = np.array([self.width / 2, 0, 1.0])
        moved = np.array([np.linalg.norm((m @ centre)[:2] - centre[:2]) for m in self.transforms])
        return float(moved.max() / self.width)

    @property
    def max_zoom(self) -> float:
        """Largest zoom in or out relative to the first frame (1.0 = none)."""
        scales = np.sqrt(np.abs(np.linalg.det(self.transforms[:, :2, :2])))
        return float(max(scales.max(), 1 / scales.min()))

    @classmethod
    def still(cls, n_frames: int, width: int) -> "CameraMotion":
        return cls(np.tile(np.eye(3), (n_frames, 1, 1)), np.ones(n_frames, bool), width)


def _person_mask(image_f: np.ndarray, shape: tuple[int, int], scale: float, margin: float = 0.25) -> np.ndarray:
    """255 everywhere except a padded box around the thrower (so their movement isn't mistaken for the camera's)."""
    mask = np.full(shape, 255, np.uint8)
    pts = image_f[np.all(np.isfinite(image_f), axis=1)] * scale
    if len(pts):
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        pw, ph = (x1 - x0) * margin + 10, (y1 - y0) * margin + 10
        cv2.rectangle(mask, (int(x0 - pw), int(y0 - ph * 2)), (int(x1 + pw), int(y1 + ph)), 0, -1)
    return mask


def _to3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0.0, 0.0, 1.0]])


def estimate_camera_motion(video_path: str | Path, seq: PoseSequence, work_width: int = 640,
                           min_points: int = 15) -> CameraMotion:
    """Measure the camera's movement between every pair of frames and chain it back to frame 0."""
    s = work_width / seq.width
    S, S_inv = np.diag([s, s, 1.0]), np.diag([1 / s, 1 / s, 1.0])
    transforms, tracked = [np.eye(3)], [True]
    prev = None
    for i, frame in iter_frames(video_path, rotation=seq.rotation):
        if i >= seq.n_frames:
            break
        small = cv2.resize(frame, (work_width, int(round(seq.height * s))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            step, ok = np.eye(3), False   # if we can't measure it, assume the camera didn't move
            mask = _person_mask(seq.image[i - 1], prev.shape, s)
            p_prev = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=8, mask=mask)
            if p_prev is not None and len(p_prev) >= min_points:
                p_cur, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, p_prev, None)
                good = st.ravel() == 1
                if good.sum() >= min_points:
                    # transform that takes points in THIS frame back to where they were in the previous one
                    m, inliers = cv2.estimateAffinePartial2D(p_cur[good], p_prev[good], method=cv2.RANSAC,
                                                             ransacReprojThreshold=2.0)
                    if m is not None and inliers is not None and inliers.sum() >= min_points:
                        step, ok = S_inv @ _to3(m) @ S, True   # back to full-resolution pixels
            transforms.append(transforms[-1] @ step)
            tracked.append(ok)
        prev = gray
    n = len(transforms)
    if n < seq.n_frames:  # video shorter than landmarks (shouldn't happen): pad with the last transform
        transforms += [transforms[-1]] * (seq.n_frames - n)
        tracked += [False] * (seq.n_frames - n)
    return CameraMotion(np.array(transforms[:seq.n_frames]), np.array(tracked[:seq.n_frames]), seq.width)


def stabilize(seq: PoseSequence, motion: CameraMotion) -> PoseSequence:
    """Copy of seq with image coordinates moved into frame 0's view. World (3D) coordinates
    are relative to the body, so camera movement doesn't affect them and they're left alone."""
    out = seq.copy()
    pts = np.concatenate([seq.image, np.ones(seq.image.shape[:2] + (1,))], axis=2)   # (T, 33, 3)
    out.image = np.einsum("tij,tkj->tki", motion.transforms, pts)[:, :, :2]
    return out
