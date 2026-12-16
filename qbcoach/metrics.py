"""Measurements taken at the key moments of the throw.

Everything here uses MediaPipe's 3D world landmarks (metres, centred on the
hips, y pointing DOWN), so it works from any camera angle: from behind, a
foot further from the camera looks higher in the image, but its 3D height is
unaffected. Only visibility comes from the image.

Every measurement comes back as a Measurement with ok=False and a reason when
the landmarks weren't visible enough to trust. The app then says "couldn't
assess" instead of guessing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import Config
from .landmarks import Sides
from .phases import Phases, image_speed, leg_length, torso_length
from .pose import PoseSequence

UP = np.array([0.0, -1.0, 0.0])  # world "up" (MediaPipe y points down)


@dataclass
class Measurement:
    value: float = float("nan")
    std: float = 0.0           # spread across the frames averaged (jitter check)
    frame: int | None = None
    ok: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _missing(reason: str, frame: int | None = None) -> Measurement:
    return Measurement(frame=frame, ok=False, reason=reason)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or not (np.isfinite(na) and np.isfinite(nb)):
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


# ---------- single-frame geometry (pure functions, easy to unit test) ----------

def wrist_bend_deg(world_f: np.ndarray, sides: Sides) -> float:
    """Angle between forearm (elbow->wrist) and hand (wrist->knuckles). 0 = straight wrist."""
    elbow, wrist = world_f[sides.t("elbow")], world_f[sides.t("wrist")]
    knuckles = (world_f[sides.t("index")] + world_f[sides.t("pinky")]) / 2
    return angle_deg(wrist - elbow, knuckles - wrist)


def palm_tilt_deg(world_f: np.ndarray, sides: Sides) -> float:
    """How far the hand is tilted away from flat (parallel to the floor).

    The palm normal is the cross product of wrist->index and wrist->pinky.
    We measure the angle between that normal LINE and vertical:
      ~0 deg  = hand flat, palm up under the ball  -> U
      ~90 deg = hand on its side / behind the ball -> C
    """
    wrist = world_f[sides.t("wrist")]
    n = np.cross(world_f[sides.t("index")] - wrist, world_f[sides.t("pinky")] - wrist)
    a = angle_deg(n, UP)
    return float(min(a, 180.0 - a)) if np.isfinite(a) else a


def hip_shoulder_separation_deg(world_f: np.ndarray, sides: Sides) -> float:
    """Difference in rotation (seen from above) between the hip line and shoulder line."""
    def yaw(a, b):
        v = world_f[b] - world_f[a]
        return np.degrees(np.arctan2(v[2], v[0]))
    d = yaw(sides.l("hip"), sides.t("hip")) - yaw(sides.l("shoulder"), sides.t("shoulder"))
    d = (d + 180.0) % 360.0 - 180.0
    return float(abs(d))


def arm_slot_deg(world_f: np.ndarray, sides: Sides, throw_dir: np.ndarray) -> float:
    """Arm angle from vertical, looking down the line of the throw.

    The part of shoulder->wrist along the throw direction is removed (reaching
    towards the target shouldn't count), leaving up/down and sideways:
      ~0 deg = overhead, ~45 deg = 3/4, ~90 deg = sidearm.
    """
    v = world_f[sides.t("wrist")] - world_f[sides.t("shoulder")]
    v = v - np.dot(v, throw_dir) * throw_dir
    return angle_deg(v, UP)


def ground_y(world_f: np.ndarray, sides: Sides, lead: bool) -> float:
    """Lowest point of a foot (largest y, since world y points down)."""
    pick = sides.l if lead else sides.t
    return float(np.nanmax([world_f[pick("heel"), 1], world_f[pick("foot_index"), 1]]))


def feet_diff(world_f: np.ndarray, sides: Sides) -> float:
    """lead-foot ground height minus back-foot, in metres. Positive = back foot higher."""
    return ground_y(world_f, sides, True) - ground_y(world_f, sides, False)


# ---------- sequence-level measurements ----------

def _visible(seq: PoseSequence, frames: list[int], landmarks: list[int], min_vis: float) -> bool:
    return bool(np.all(seq.visibility[np.ix_(frames, landmarks)] >= min_vis))


def _window(f: int, half: int, n: int) -> list[int]:
    return [i for i in range(f - half, f + half + 1) if 0 <= i < n]


def feet_baseline(stable: PoseSequence, sides: Sides, plant: int | None) -> float:
    """MediaPipe's 3D feet aren't perfectly level even when both are planted.
    Measure the offset during the stance BEFORE the throw (frames before the
    stride, where both feet are still in the image) and subtract it.
    Returns 0 if there aren't enough such frames."""
    if plant is None:
        return 0.0
    end = max(0, plant - int(round(0.4 * stable.fps)))   # well before the stride lands
    scale = torso_length(stable.image, sides)
    a = image_speed(stable.image, stable.fps, sides.l("ankle"), scale)[:end]
    b = image_speed(stable.image, stable.fps, sides.t("ankle"), scale)[:end]
    still = np.flatnonzero((a < 0.5) & (b < 0.5))
    if still.size < 5:
        return 0.0
    vals = np.array([feet_diff(stable.world[f], sides) for f in still])
    vals = vals[np.isfinite(vals)]
    return float(np.median(vals)) if vals.size else 0.0


FOOT_POINTS = ["heel", "foot_index", "ankle"]
HAND_POINTS = ["elbow", "wrist", "index", "pinky"]


def compute_metrics(seq: PoseSequence, raw: PoseSequence, phases: Phases, sides: Sides,
                    cfg: Config) -> dict[str, Measurement]:
    """seq = cleaned + camera-stabilised; raw = original, used for visibility checks."""
    m: dict[str, Measurement] = {}
    n = seq.n_frames
    W = seq.world
    torso = torso_length(W, sides)
    leg = leg_length(W, sides)
    plant, cocked, release = phases.foot_plant, phases.cocked, phases.release

    def vis(frames, parts, both_sides=False):
        lms = [sides.t(p) for p in parts] + ([sides.l(p) for p in parts] if both_sides else [])
        return _visible(raw, frames, lms, cfg.min_visibility)

    # --- C vs U at the loaded position (averaged over a few frames to cut jitter) ---
    if cocked is None:
        for k in ("wrist_bend_deg", "palm_tilt_deg"):
            m[k] = _missing("Loaded position not found.")
    else:
        frames = _window(cocked, cfg.cu_window_frames, n)
        if not vis(frames, HAND_POINTS):
            for k in ("wrist_bend_deg", "palm_tilt_deg"):
                m[k] = _missing("Throwing hand not clearly visible at the loaded position.", cocked)
        else:
            for k, fn in (("wrist_bend_deg", wrist_bend_deg), ("palm_tilt_deg", palm_tilt_deg)):
                vals = np.array([fn(W[f], sides) for f in frames])
                m[k] = Measurement(float(np.nanmean(vals)), float(np.nanstd(vals)), cocked, True)

    # --- Measurements at foot plant ---
    if plant is None:
        for k in ("stride_ratio", "feet_level_plant", "hip_shoulder_sep_deg", "elbow_height"):
            m[k] = _missing("Foot plant not found.")
    else:
        if vis([plant], FOOT_POINTS, both_sides=True):
            stride = np.linalg.norm(W[plant, sides.l("ankle")] - W[plant, sides.t("ankle")]) / leg
            m["stride_ratio"] = Measurement(float(stride), 0.0, plant, True)
            base = feet_baseline(seq, sides, plant)
            m["feet_level_plant"] = Measurement((feet_diff(W[plant], sides) - base) / leg, 0.0, plant, True)
        else:
            m["stride_ratio"] = _missing("Feet not clearly visible at foot plant.", plant)
            m["feet_level_plant"] = _missing("Feet not clearly visible at foot plant.", plant)

        if vis([plant], ["hip", "shoulder"], both_sides=True):
            m["hip_shoulder_sep_deg"] = Measurement(hip_shoulder_separation_deg(W[plant], sides), 0.0, plant, True)
        else:
            m["hip_shoulder_sep_deg"] = _missing("Hips/shoulders not clearly visible at foot plant.", plant)

        if vis([plant], ["shoulder", "elbow"]):
            m["elbow_height"] = Measurement(
                float((W[plant, sides.t("shoulder"), 1] - W[plant, sides.t("elbow"), 1]) / torso), 0.0, plant, True)
        else:
            m["elbow_height"] = _missing("Throwing elbow not clearly visible at foot plant.", plant)

    # --- Measurements at release ---
    if release is None:
        for k in ("release_height", "arm_slot_deg", "feet_level_release"):
            m[k] = _missing("Release not found.")
    else:
        top = phases.arm_top if phases.arm_top is not None else release
        if vis([top], ["shoulder", "wrist"]):
            m["release_height"] = Measurement(
                float((W[top, sides.t("shoulder"), 1] - W[top, sides.t("wrist"), 1]) / torso), 0.0, top, True)
            if phases.throw_dir is not None:
                m["arm_slot_deg"] = Measurement(arm_slot_deg(W[top], sides, phases.throw_dir), 0.0, top, True)
            else:
                m["arm_slot_deg"] = _missing("Throw direction unknown.", top)
        else:
            m["release_height"] = _missing("Throwing arm not clearly visible at release.", top)
            m["arm_slot_deg"] = _missing("Throwing arm not clearly visible at release.", top)

        if vis([release], FOOT_POINTS, both_sides=True):
            base = feet_baseline(seq, sides, plant)
            m["feet_level_release"] = Measurement((feet_diff(W[release], sides) - base) / leg, 0.0, release, True)
        else:
            m["feet_level_release"] = _missing("Feet not clearly visible at release.", release)

    return m
