"""Turning measurements into labels and coaching feedback.

Rules, not a trained model: with a few hundred throws, explainable thresholds
on a handful of measurements are more reliable, and they let the app say WHY
a throw was flagged. `calibrate` compares them against a learned classifier.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .config import Config
from .metrics import Measurement

OK, FLAG, INFO, NOT_ASSESSED = "ok", "flag", "info", "not_assessed"


@dataclass
class Finding:
    key: str
    title: str
    status: str      # ok | flag | info | not_assessed
    value: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- arm slot gate ----------

def arm_slot_in_scope(m: dict[str, Measurement], cfg: Config) -> tuple[bool | None, str]:
    """Rules are tuned for a 3/4 arm slot. Returns (in_scope, description); None = unknown."""
    a = m.get("arm_slot_deg")
    if a is None or not a.ok:
        return None, "unknown"
    if a.value < cfg.arm_slot_min_deg:
        return False, "overhead"
    if a.value > cfg.arm_slot_max_deg:
        return False, "sidearm"
    return True, "3/4"


# ---------- C vs U ----------

def cu_votes(tilt: float, bend: float, cfg: Config) -> tuple[str, str]:
    """Each cue votes C or U on its own."""
    tilt_u = (tilt < cfg.cu_palm_tilt_split_deg) == cfg.cu_palm_tilt_u_below
    bend_u = (bend > cfg.cu_wrist_bend_split_deg) == cfg.cu_wrist_bend_u_above
    return ("U" if tilt_u else "C"), ("U" if bend_u else "C")


def classify_cu(m: dict[str, Measurement], cfg: Config) -> tuple[str, str]:
    """Returns (label, reason). label is 'C', 'U', 'unclear' or 'not_assessed'.

    Both cues must agree before we commit to a label. If they disagree, or the
    landmarks jumped around too much across the frames we averaged, we say
    'unclear' instead of guessing.
    """
    tilt, bend = m.get("palm_tilt_deg"), m.get("wrist_bend_deg")
    if tilt is None or bend is None or not (tilt.ok and bend.ok):
        reason = (tilt.reason if tilt and not tilt.ok else bend.reason if bend else "") or "Hand not measured."
        return "not_assessed", reason
    if max(tilt.std, bend.std) > cfg.cu_max_jitter_deg:
        return "unclear", "Hand landmarks too jittery around the loaded position. Try better light."
    v_tilt, v_bend = cu_votes(tilt.value, bend.value, cfg)
    if v_tilt != v_bend:
        return "unclear", f"Palm angle says {v_tilt} but wrist bend says {v_bend}."
    return v_tilt, "Palm angle and wrist bend agree."


CU_MESSAGES = {
    "C": "C shape at the loaded position: your hand is behind the ball. That keeps the nose of the "
         "ball level, so it holds its spiral and cuts through wind. Keep it up.",
    "U": "U shape at the loaded position: the ball is sitting on your palm with the wrist bent back. "
         "That tends to tip the nose of the ball up, so it balloons and gets pushed around by wind. "
         "Try to get your hand behind the ball in a C.",
}


# ---------- feedback ----------

def _fmt(x: float, unit: str = "", digits: int = 2) -> str:
    return f"{x:.{digits}f}{unit}" if np.isfinite(x) else "n/a"


def build_findings(m: dict[str, Measurement], cfg: Config) -> tuple[list[Finding], str]:
    """Returns (findings, cu_label)."""
    out: list[Finding] = []
    in_scope, slot = arm_slot_in_scope(m, cfg)

    # Arm slot first: it decides whether the arm checks are meaningful.
    a = m.get("arm_slot_deg")
    if in_scope is False:
        out.append(Finding("arm_slot", "Arm slot", INFO, _fmt(a.value, "°", 0),
                           f"This looks like a {slot} throw. The arm checks are built for a 3/4 arm slot, "
                           "so C/U, elbow and release-height checks were skipped for this throw."))
    elif in_scope is None:
        out.append(Finding("arm_slot", "Arm slot", NOT_ASSESSED, "n/a",
                           "Couldn't measure the arm slot, so the arm checks assume a 3/4 throw."))
    else:
        out.append(Finding("arm_slot", "Arm slot", OK, _fmt(a.value, "°", 0), "3/4 arm slot."))

    # C vs U
    cu_label = "skipped"
    if in_scope is not False:
        cu_label, reason = classify_cu(m, cfg)
        tilt, bend = m.get("palm_tilt_deg"), m.get("wrist_bend_deg")
        val = f"palm tilt {_fmt(tilt.value, '°', 0)}, wrist bend {_fmt(bend.value, '°', 0)}" if tilt and tilt.ok else "n/a"
        if cu_label in ("C", "U"):
            out.append(Finding("cu", "Release shape (C vs U)", OK if cu_label == "C" else FLAG, val,
                               CU_MESSAGES[cu_label]))
        else:
            status = NOT_ASSESSED
            out.append(Finding("cu", "Release shape (C vs U)", status, val,
                               f"Couldn't call C or U: {reason}"))

    # Feet level: catches throws made off one leg.
    fp = m.get("feet_level_plant")
    if fp is not None and fp.ok:
        if fp.value > cfg.feet_level_plant_max:
            out.append(Finding("feet_plant", "Both feet down at foot plant", FLAG, _fmt(fp.value),
                               "Your back foot was off the ground when your front foot landed, so you're "
                               "throwing off one leg. Keep both feet down at foot plant so the power comes "
                               "up from the ground through your hips."))
        elif fp.value < -cfg.feet_level_plant_max:
            out.append(Finding("feet_plant", "Both feet down at foot plant", FLAG, _fmt(fp.value),
                               "Your front foot was still in the air at what looked like foot plant. Get the "
                               "front foot down before the arm comes through."))
        else:
            out.append(Finding("feet_plant", "Both feet down at foot plant", OK, _fmt(fp.value),
                               "Both feet on the ground at foot plant."))
    elif fp is not None:
        out.append(Finding("feet_plant", "Both feet down at foot plant", NOT_ASSESSED, "n/a", fp.reason))

    fr = m.get("feet_level_release")
    if fr is not None and fr.ok:
        if fr.value < -cfg.feet_level_release_max:
            out.append(Finding("feet_release", "Feet at release", FLAG, _fmt(fr.value),
                               "Your front foot came off the ground as you released, which usually means "
                               "falling away or throwing off your back foot. Drive onto a firm front leg."))
        elif fr.value > cfg.feet_level_release_max:
            out.append(Finding("feet_release", "Feet at release", FLAG, _fmt(fr.value),
                               "Your back foot was well off the ground before release, so the throw came "
                               "off your front leg alone. Some back-heel lift is normal; this was more than that."))
        else:
            out.append(Finding("feet_release", "Feet at release", OK, _fmt(fr.value), "Feet grounded through release."))
    elif fr is not None:
        out.append(Finding("feet_release", "Feet at release", NOT_ASSESSED, "n/a", fr.reason))

    # Stride
    s = m.get("stride_ratio")
    if s is not None and s.ok:
        if s.value < cfg.stride_ratio_min:
            out.append(Finding("stride", "Stride length", FLAG, _fmt(s.value, " × leg"),
                               "Short stride. A longer step toward the target gives the hips room to turn."))
        else:
            out.append(Finding("stride", "Stride length", OK, _fmt(s.value, " × leg"), "Good stride length."))

    # Hip-shoulder separation
    h = m.get("hip_shoulder_sep_deg")
    if h is not None and h.ok:
        if h.value < cfg.hip_shoulder_sep_min_deg:
            out.append(Finding("separation", "Hip–shoulder separation", FLAG, _fmt(h.value, "°", 0),
                               "Hips and shoulders turned together. Let the hips lead and the shoulders "
                               "follow a moment later. That gap is where a lot of velocity comes from."))
        else:
            out.append(Finding("separation", "Hip–shoulder separation", OK, _fmt(h.value, "°", 0),
                               "Hips are leading the shoulders."))

    # Elbow height (arm-slot dependent)
    e = m.get("elbow_height")
    if in_scope is not False and e is not None and e.ok:
        if e.value < cfg.elbow_height_min:
            out.append(Finding("elbow", "Elbow height at foot plant", FLAG, _fmt(e.value),
                               "Elbow is below the shoulder at foot plant. A low elbow usually means a "
                               "lower release and makes the U shape more likely."))
        else:
            out.append(Finding("elbow", "Elbow height at foot plant", OK, _fmt(e.value), "Elbow up."))

    # Release height is reported but not judged until it has a calibrated target.
    r = m.get("release_height")
    if in_scope is not False and r is not None and r.ok:
        out.append(Finding("release_height", "Release height", INFO, _fmt(r.value, " × torso"),
                           "Wrist height above the shoulder at release, in torso lengths."))

    return out, cu_label
