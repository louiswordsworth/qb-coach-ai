"""All tunable numbers in one place.

IMPORTANT: the threshold values below are PLACEHOLDERS so the pipeline runs
end to end. They are not coaching truth. Run `python -m qbcoach calibrate` on
your coach-labelled dataset to replace the C/U ones with values learned from
real throws, and check the others against your data before trusting them.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # ---------- signal processing ----------
    min_visibility: float = 0.5      # a landmark must be this visible to be measured
    interp_visibility: float = 0.3   # below this, a landmark is treated as missing and interpolated
    max_gap_frames: int = 4          # longest gap (frames) we fill by interpolation
    smooth_window: int = 5           # Savitzky-Golay window (odd). 5 frames = 0.17 s at 30 fps

    # ---------- phase detection ----------
    min_release_speed: float = 2.0   # throwing wrist must reach this 3D speed (m/s, relative to hips) to count as a throw
    glitch_speed: float = 2.5        # shoulders/hips/knees moving faster than this (median, m/s) = tracking glitch
    plant_speed: float = 0.5         # in front/behind: gap between the feet changing slower than this (m/s) = planted
    plant_image_speed: float = 0.6   # side-on/angled: lead ankle slower than this (torso lengths/s, stabilised image) = planted
    release_search_s: float = 0.6    # look for foot plant up to this long before release
    plant_after_loaded_frames: int = 3   # the front foot lands no later than this many frames after the loaded position
    cu_window_frames: int = 1        # average the C/U cues over loaded frame +/- this many frames

    # ---------- thresholds (PLACEHOLDERS until calibrated) ----------
    arm_slot_min_deg: float = 15.0   # below this = overhead (his 3/4 throws in the dataset: 18-79 deg, median 53)
    arm_slot_max_deg: float = 80.0   # above this = sidearm

    cu_palm_tilt_split_deg: float = 45.0   # palm tilt from horizontal
    cu_palm_tilt_u_below: bool = True      # tilt below split -> hand flat -> U
    cu_wrist_bend_split_deg: float = 40.0  # angle between forearm and hand
    cu_wrist_bend_u_above: bool = True     # bend above split -> wrist cocked back -> U
    cu_max_jitter_deg: float = 20.0        # cues noisier than this across the window -> "unclear"

    feet_level_plant_max: float = 0.10     # |foot height difference (3D)| / leg length at foot plant
    feet_level_release_max: float = 0.20   # looser at release: the back heel naturally comes up
    stride_ratio_min: float = 0.8          # stride (3D ankle to ankle) / leg length
    hip_shoulder_sep_min_deg: float = 15.0
    elbow_height_min: float = -0.15        # (shoulder height - elbow height) / torso length; negative = elbow below shoulder

    # ---------- footage checks (hold back feedback if the clip can't be trusted) ----------
    min_detected_frac: float = 0.6        # thrower must be found in at least 60% of frames
    stabilize: bool = True                 # undo camera pans/zooms/shake before measuring (needs the video)
    camera_min_tracked_frac: float = 0.9   # if the camera moved, its motion must be measured in 90% of frames

    calibrated: bool = False               # set True by the calibrate command

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        if path is None:
            return cls()
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
