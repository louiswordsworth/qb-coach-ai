"""Checks that a clip can be trusted before giving coaching.

Any camera angle works (the measurements use MediaPipe's 3D body landmarks;
see phases.py), and a moving camera is fine as long as we could follow it
(camera.py). A clip is held back when:
- the camera moved but we couldn't measure its movement in most frames, or
- the thrower was lost for a large part of the clip.
The view (side-on / behind / in front / angled) is reported for information.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .camera import CameraMotion
from .config import Config
from .landmarks import Sides
from .pose import PoseSequence


@dataclass
class FootageCheck:
    depth_scale_ratio: float = float("nan")  # how much the body's size on screen changes (info only)
    camera_shift_frac: float = 0.0           # furthest the camera panned, as a fraction of frame width (compensated)
    camera_zoom: float = 1.0                 # largest zoom relative to the first frame (compensated)
    camera_tracked_frac: float = 1.0         # share of frames where the camera's movement was measured
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def camera_moved(self) -> bool:
        return self.camera_shift_frac > 0.02 or self.camera_zoom > 1.03

    def to_dict(self) -> dict:
        return {**asdict(self), "ok": self.ok, "camera_moved": self.camera_moved}


# ---------- 1. camera angle ----------

def depth_scale_ratio(image: np.ndarray) -> float:
    """How much the body's size on screen changes over the clip (90th / 10th percentile)."""
    torso = np.linalg.norm((image[:, 11] + image[:, 12]) / 2 - (image[:, 23] + image[:, 24]) / 2, axis=1)
    torso = torso[np.isfinite(torso) & (torso > 0)]
    if torso.size < 10:
        return float("nan")
    lo, hi = np.percentile(torso, [10, 90])
    return float(hi / lo)


# ---------- combined ----------

def check_footage(stable: PoseSequence, sides: Sides, cfg: Config,
                  motion: CameraMotion | None = None) -> FootageCheck:
    """Any camera angle is fine now (see phases.py); what can still make a clip
    untrustworthy is camera movement we couldn't follow, or losing the thrower."""
    fc = FootageCheck()
    fc.depth_scale_ratio = depth_scale_ratio(stable.image)   # reported, not judged
    if stable.detected.mean() < cfg.min_detected_frac:
        fc.problems.append(
            f"The thrower was only found in {100 * stable.detected.mean():.0f}% of frames. "
            "Keep their whole body in shot and avoid people walking in front of the camera.")
    if motion is not None:
        fc.camera_shift_frac = motion.max_shift_frac
        fc.camera_zoom = motion.max_zoom
        fc.camera_tracked_frac = motion.tracked_frac
        if fc.camera_moved and fc.camera_tracked_frac < cfg.camera_min_tracked_frac:
            fc.problems.append(
                f"The camera moved, but its movement could only be measured in {100 * fc.camera_tracked_frac:.0f}% of "
                "frames (too little visible background, or too much blur), so the measurements can't be corrected. "
                "Keep more of the field in shot, or hold the phone steadier.")
    return fc
