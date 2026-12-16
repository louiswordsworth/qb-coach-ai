"""Finding the key moments of a throw: release, foot plant, loaded (cocked) position.

Works from any camera angle (side-on, behind, in front, angled). The trick is
MediaPipe's 3D "world" landmarks: they're measured in metres from the centre
of the hips, so walking or dropping back doesn't move them, and speeds and
directions in that space don't depend on where the camera is.

Order:
  1. Release: the throwing wrist's peak 3D speed relative to the body. The arm
     whip is the fastest thing in the clip from any angle. Refined to sub-frame
     time, since at 30 fps release often falls between frames.
  2. Throw direction: which way the chest faces just after release (QBs square
     their shoulders to the target as the ball comes out). Replaces the old
     assumption that the throw goes left to right across the image, and tells
     us the camera angle.
  3. Loaded position: in the window before release, where the throwing hand is
     furthest back along the throw direction. The arm briefly slows here, which
     is why C vs U is judged at this moment.
  4. Foot plant: the moment the stride stopped (lead ankle still in the image for
     side-on/angled views; the 3D gap between the feet for in-front/behind
     views), at the latest just after the loaded position, since the front foot
     lands before the arm comes through. Not guessed if the signal never settles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .landmarks import LEFT, RIGHT, Sides


@dataclass
class Phases:
    throw_dir: np.ndarray | None = None   # unit vector in world coords (horizontal) the ball was thrown along
    view: str = "unknown"                 # side-on | behind | in front | angled | unknown
    view_angle_deg: float = float("nan")  # 0 = throw goes across the frame, 90 = straight away/towards camera
    foot_plant: int | None = None
    cocked: int | None = None
    release: int | None = None
    release_time_s: float | None = None
    arm_top: int | None = None             # highest point of the throwing hand around release (where the ball comes out)
    peak_wrist_speed: float = float("nan")  # m/s, relative to the hips
    warnings: list[str] = field(default_factory=list)


def _nanmedian(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def _mid(a: np.ndarray, i: int, j: int) -> np.ndarray:
    return (a[:, i] + a[:, j]) / 2


def torso_length(points: np.ndarray, sides: Sides) -> float:
    """Median mid-shoulder to mid-hip distance (pixels for image coords, metres for world)."""
    sh = _mid(points, sides.t("shoulder"), sides.l("shoulder"))
    hip = _mid(points, sides.t("hip"), sides.l("hip"))
    return _nanmedian(np.linalg.norm(sh - hip, axis=1))


def leg_length(points: np.ndarray, sides: Sides) -> float:
    lens = [np.linalg.norm(points[:, sides.t("hip")] - points[:, sides.t("ankle")], axis=1),
            np.linalg.norm(points[:, sides.l("hip")] - points[:, sides.l("ankle")], axis=1)]
    return _nanmedian(np.concatenate(lens))


def wrist_speed(world: np.ndarray, fps: float, side: str) -> np.ndarray:
    """3D speed of a wrist relative to the hips, m/s."""
    from .landmarks import idx
    w = world[:, idx("wrist", side)]
    return np.linalg.norm(np.gradient(w, axis=0), axis=1) * fps


BODY_CORE = [0, 11, 12, 23, 24, 25, 26]   # nose, shoulders, hips, knees: these never whip like a wrist


def glitch_frames(world: np.ndarray, fps: float, limit: float) -> np.ndarray:
    """Frames where the whole skeleton jumps (MediaPipe briefly latched onto the wrong
    shape, e.g. in a crowd). Shoulders, hips and knees relative to the hips can't
    really move that fast, so a big median speed there means a tracking glitch."""
    core = np.linalg.norm(np.gradient(world[:, BODY_CORE], axis=0), axis=2) * fps   # (T, 7)
    med = np.full(len(core), np.nan)
    has = np.isfinite(core).any(axis=1)
    med[has] = np.nanmedian(core[has], axis=1)
    bad = med > limit
    bad = bad | np.isnan(core).all(axis=1)
    return bad | np.roll(bad, 1) | np.roll(bad, -1)   # neighbours of a glitch are suspect too


def release_candidates(world: np.ndarray, visibility: np.ndarray | None, fps: float, side: str,
                       cfg: Config) -> np.ndarray:
    """Wrist speed with impossible release frames masked out (NaN):
    - the first/last 2 frames (speeds there are one-sided estimates)
    - tracking glitches
    - wrist not clearly visible
    - hand not above the shoulder within +/-2 frames (a real release happens with the arm up)
    """
    from .landmarks import idx
    spd = wrist_speed(world, fps, side)
    ok = np.ones(len(spd), bool)
    ok[:2] = ok[-2:] = False
    ok &= ~glitch_frames(world, fps, cfg.glitch_speed)
    if visibility is not None:
        ok &= visibility[:, idx("wrist", side)] >= cfg.min_visibility
    above = world[:, idx("wrist", side), 1] - world[:, idx("shoulder", side), 1]   # negative = wrist higher
    near_up = np.array([np.nanmin(above[max(0, t - 2):t + 3]) < 0 if np.any(np.isfinite(above[max(0, t - 2):t + 3]))
                        else False for t in range(len(spd))])
    ok &= near_up
    return np.where(ok, spd, np.nan)


def choose_arm(world: np.ndarray, fps: float, visibility: np.ndarray | None = None,
               cfg: Config | None = None) -> str:
    """The throwing arm is the one with the faster believable release."""
    cfg = cfg or Config()
    peaks = {}
    for s_ in (LEFT, RIGHT):
        cand = release_candidates(world, visibility, fps, s_, cfg)
        peaks[s_] = float(np.nanmax(cand)) if np.any(np.isfinite(cand)) else -1.0
    return max(peaks, key=peaks.get)


def image_speed(image: np.ndarray, fps: float, lm: int, scale: float) -> np.ndarray:
    """Speed of one landmark in the (stabilised) image, in torso lengths per second."""
    return np.linalg.norm(np.gradient(image[:, lm], axis=0), axis=1) * fps / scale


def detect_release(world, visibility, fps, sides, cfg: Config, warnings):
    spd = release_candidates(world, visibility, fps, sides.throw, cfg)
    if np.all(np.isnan(spd)):
        warnings.append("No believable release found (throwing hand never clearly visible above the shoulder).")
        return None, None, float("nan")
    k = int(np.nanargmax(spd))
    if spd[k] < cfg.min_release_speed:
        warnings.append(f"No clear throw found: the throwing wrist never moved faster than {cfg.min_release_speed} m/s.")
        return None, None, float(spd[k])
    raw = wrist_speed(world, fps, sides.throw)   # unmasked, for the sub-frame refinement
    offset = 0.0
    if 0 < k < len(raw) - 1 and np.all(np.isfinite(raw[k - 1:k + 2])):
        y0, y1, y2 = raw[k - 1:k + 2]
        denom = y0 - 2 * y1 + y2
        if denom != 0:
            offset = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return k, (k + offset) / fps, float(spd[k])


def facing_direction(world_f: np.ndarray) -> np.ndarray | None:
    """Horizontal direction the chest faces, from the shoulder line.

    With y pointing down, down x (left shoulder - right shoulder) points out of
    the chest. The nose is always in front of the shoulders, which settles
    the sign if MediaPipe has mixed up left and right.
    """
    across = world_f[11] - world_f[12]                    # right shoulder -> left shoulder
    f = np.cross(np.array([0.0, 1.0, 0.0]), across)
    f[1] = 0.0
    n = np.linalg.norm(f)
    if not np.isfinite(n) or n < 1e-6:
        return None
    f /= n
    nose = world_f[0] - (world_f[11] + world_f[12]) / 2
    if np.isfinite(nose).all() and np.dot(nose, f) < 0:
        f = -f
    return f


def throw_direction(world, sides, release) -> np.ndarray | None:
    """Direction of the throw = where the chest faces just after release (shoulders square
    up to the target as the ball comes out). Averaged over a few frames to cut noise.

    Not the wrist's velocity: at release the hand is mostly sweeping ACROSS the body,
    which made front-on clips look side-on."""
    frames = range(release, min(len(world), release + 4))
    dirs = [d for d in (facing_direction(world[f]) for f in frames) if d is not None]
    if not dirs:
        return None
    m = np.mean(dirs, axis=0)
    n = np.linalg.norm(m)
    return m / n if n > 1e-6 else None


def describe_view(d: np.ndarray | None) -> tuple[str, float]:
    """MediaPipe world axes follow the camera: x across the image, z away from the camera."""
    if d is None:
        return "unknown", float("nan")
    angle = float(np.degrees(np.arctan2(abs(d[2]), abs(d[0]))))
    if angle < 30:
        return "side-on", angle
    if angle > 60:
        return ("behind" if d[2] > 0 else "in front"), angle
    return "angled", angle


def stride_speed(world: np.ndarray, fps: float, sides: Sides) -> np.ndarray:
    """How fast the distance between the two ankles is changing, m/s (3D).

    The gap between the feet grows during the stride and stops growing when the
    front foot lands. Because it's a distance between two body points, it doesn't
    depend on where the camera is or on the body moving across the ground, so it
    works from in front and behind, where the stride goes towards or away from
    the camera and barely moves in the image."""
    gap = np.linalg.norm(world[:, sides.l("ankle")] - world[:, sides.t("ankle")], axis=1)
    return np.gradient(gap) * fps


def detect_foot_plant(image, world, fps, sides, release, view, scale, cfg: Config, warnings,
                      latest: int | None = None) -> int | None:
    """Working back from release, the first frame of the run where the stride had stopped.

    Which signal depends on the camera angle:
    - side-on / angled: the lead ankle's position in the (camera-stabilised) image.
      The stride crosses the frame, and 2D tracking is much steadier than 3D depth.
    - in front / behind: the stride goes towards/away from the camera and barely
      moves in the image, so use the 3D gap between the feet, smoothed harder
      because MediaPipe's foot depth is noisy.
    If the signal never settles before release, return None rather than guess:
    the measurements that depend on foot plant then say "not assessed".
    `latest`: the front foot lands before (or as) the arm reaches the loaded
    position, so the search stops a few frames after it.
    """
    from .signals import smooth_1d
    lo = max(0, release - int(round(cfg.release_search_s * fps)))
    end_at = release if latest is None else min(release, latest)
    if view in ("side-on", "angled"):
        spd = image_speed(image, fps, sides.l("ankle"), scale)          # torso lengths / s
        limit = cfg.plant_image_speed
    else:
        spd = np.abs(smooth_1d(stride_speed(world, fps, sides), 9))     # m/s
        limit = cfg.plant_speed
    window = spd[lo:end_at + 1]
    if np.all(np.isnan(window)):
        warnings.append("Feet not tracked before release, so foot plant couldn't be found.")
        return None
    still = window < limit
    if not still[-1]:
        # allow the plant to finish a frame or two before release
        idx = np.flatnonzero(still)
        if idx.size == 0 or idx[-1] < len(still) - 4:
            warnings.append("Couldn't find a clear foot plant (feet tracking too noisy around release), "
                            "so the checks that depend on it weren't judged.")
            return None
        end = idx[-1]
    else:
        end = len(still) - 1
    f = end
    while f - 1 >= 0 and still[f - 1]:
        f -= 1
    return lo + f


def detect_cocked(world, fps, sides, d, release, cfg: Config) -> int | None:
    """Furthest-back point of the throwing hand along the throw direction, in the
    window before release."""
    if d is None:
        return None
    lo = max(0, release - int(round(cfg.release_search_s * fps)))
    rel = world[lo:release + 1, sides.t("wrist")] - world[lo:release + 1, sides.t("shoulder")]
    along = rel @ d
    if np.all(np.isnan(along)):
        return None
    return lo + int(np.nanargmin(along))


def detect_arm_top(world, sides, cocked, release) -> int | None:
    """Frame where the throwing hand is highest relative to the shoulder, between the loaded
    position and just after peak wrist speed. Peak speed often lands a frame or two after the
    ball has gone, when the arm is already coming down, so arm slot and release height are
    measured here instead."""
    lo = cocked if cocked is not None else max(0, release - 5)
    frames = list(range(lo, min(len(world), release + 3)))
    h = world[frames, sides.t("shoulder"), 1] - world[frames, sides.t("wrist"), 1]   # y is down
    if np.all(np.isnan(h)):
        return release
    return frames[int(np.nanargmax(h))]


def detect_phases(image: np.ndarray, world: np.ndarray, fps: float, sides: Sides, cfg: Config,
                  visibility: np.ndarray | None = None) -> Phases:
    """image = camera-stabilised pixel coords; world = MediaPipe 3D, hip-centred;
    visibility = raw MediaPipe visibility (before gap filling)."""
    ph = Phases()
    scale = torso_length(image, sides)
    if not np.isfinite(scale) or scale <= 0:
        ph.warnings.append("Body not detected reliably enough to measure anything.")
        return ph
    ph.release, ph.release_time_s, ph.peak_wrist_speed = detect_release(world, visibility, fps, sides, cfg, ph.warnings)
    if ph.release is None:
        return ph
    ph.throw_dir = throw_direction(world, sides, ph.release)
    ph.view, ph.view_angle_deg = describe_view(ph.throw_dir)
    ph.cocked = detect_cocked(world, fps, sides, ph.throw_dir, ph.release, cfg)
    latest = None if ph.cocked is None else ph.cocked + cfg.plant_after_loaded_frames
    ph.foot_plant = detect_foot_plant(image, world, fps, sides, ph.release, ph.view, scale, cfg, ph.warnings, latest)
    ph.arm_top = detect_arm_top(world, sides, ph.cocked, ph.release)
    return ph
