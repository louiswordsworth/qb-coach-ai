"""The full analysis: video -> pose -> stabilise -> clean -> phases -> metrics -> findings."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .camera import CameraMotion, estimate_camera_motion, stabilize
from .config import Config
from .footage import FootageCheck, check_footage
from .landmarks import Sides
from .metrics import Measurement, compute_metrics
from .phases import Phases, choose_arm, detect_phases
from .pose import PoseSequence, extract_pose
from .rules import NOT_ASSESSED, Finding, build_findings
from .signals import clean_sequence


@dataclass
class AnalysisResult:
    arm: str
    fps: float
    n_frames: int
    phases: Phases
    metrics: dict[str, Measurement]
    findings: list[Finding]
    cu_label: str
    warnings: list[str] = field(default_factory=list)
    footage: FootageCheck = field(default_factory=FootageCheck)
    clean: PoseSequence | None = None   # original-pixel landmarks, for drawing the overlay; not serialised

    def to_dict(self) -> dict:
        p = self.phases
        return {
            "arm": self.arm,
            "fps": self.fps,
            "n_frames": self.n_frames,
            "cu_label": self.cu_label,
            "view": p.view,
            "phases": {
                "foot_plant": p.foot_plant,
                "cocked": p.cocked,
                "release": p.release,
                "release_time_s": p.release_time_s,
                "arm_top": p.arm_top,
                "peak_wrist_speed_mps": p.peak_wrist_speed,
                "view_angle_deg": p.view_angle_deg,
            },
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "footage": self.footage.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "warnings": self.warnings,
        }

    def flat_features(self) -> dict:
        """One row per throw for the features CSV used by `calibrate`."""
        p = self.phases
        row = {"arm_detected": self.arm, "cu_label_auto": self.cu_label, "footage_ok": self.footage.ok,
               "view": p.view, "view_angle_deg": p.view_angle_deg,
               "camera_shift_frac": self.footage.camera_shift_frac, "camera_zoom": self.footage.camera_zoom,
               "foot_plant": p.foot_plant, "cocked": p.cocked, "release": p.release,
               "release_time_s": p.release_time_s, "peak_wrist_speed_mps": p.peak_wrist_speed}
        for k, v in self.metrics.items():
            row[k] = v.value if v.ok else np.nan
            row[f"{k}_std"] = v.std if v.ok else np.nan
        return row


def hold_back(findings: list[Finding], reasons: list[str]) -> list[Finding]:
    """Footage failed a check: keep the numbers for reference, but don't judge them."""
    note = "Not judged, because this clip can't be trusted: " + " ".join(reasons)
    return [Finding(f.key, f.title, NOT_ASSESSED, f.value, note) for f in findings]


def analyze_sequence(raw: PoseSequence, arm: str = "auto", cfg: Config | None = None,
                     video_path: str | Path | None = None,
                     motion: CameraMotion | None = None) -> AnalysisResult:
    """Analyse landmarks for one throw.

    arm: "left", "right" or "auto" (the wrist that moves fastest).
    If video_path is given (and cfg.stabilize), the camera's movement is measured
    from the video and undone before measuring. You can also pass a precomputed
    `motion`. Without either, the camera is assumed to be still.
    """
    cfg = cfg or Config()
    warnings: list[str] = []
    if not cfg.calibrated:
        warnings.append("Using placeholder thresholds. Run `calibrate` on labelled throws before trusting the flags.")

    if motion is None and video_path is not None and cfg.stabilize:
        motion = estimate_camera_motion(video_path, raw)

    # Two cleaned copies: original pixel positions (to draw on the video) and
    # camera-compensated positions (to measure from).
    clean = clean_sequence(raw, cfg.interp_visibility, cfg.max_gap_frames, cfg.smooth_window)
    stable_raw = stabilize(raw, motion) if motion is not None else raw
    stable = clean_sequence(stable_raw, cfg.interp_visibility, cfg.max_gap_frames, cfg.smooth_window)

    if arm == "auto":
        arm = choose_arm(stable.world, stable.fps, raw.visibility, cfg)
    sides = Sides.for_arm(arm)

    footage = check_footage(stable, sides, cfg, motion)
    if footage.ok and footage.camera_moved:
        warnings.append(f"The camera moved (panned up to {100 * footage.camera_shift_frac:.0f}% of the frame, "
                        f"zoom up to {footage.camera_zoom:.2f}×). This was corrected for before measuring.")
    phases = detect_phases(stable.image, stable.world, stable.fps, sides, cfg, raw.visibility)
    metrics = compute_metrics(stable, raw, phases, sides, cfg)
    findings, cu_label = build_findings(metrics, cfg)
    if not footage.ok:
        findings, cu_label = hold_back(findings, footage.problems), "not_assessed"
        warnings = footage.problems + warnings
    return AnalysisResult(arm, raw.fps, raw.n_frames, phases, metrics, findings, cu_label,
                          warnings + phases.warnings, footage, clean)


def analyze_video(video_path: str | Path, arm: str = "auto", cfg: Config | None = None,
                  model_path: str | Path | None = None, pose_cache: str | Path | None = None,
                  progress=None, num_poses: int = 1, target: str = "darkest",
                  rotation: int | str = 0) -> tuple[AnalysisResult, PoseSequence]:
    """Runs MediaPipe (or loads cached landmarks) and analyses the throw.

    num_poses > 1 picks `target` ("darkest" clothing or "largest") when several people are in frame.
    rotation: 0/90/180/270 or "auto" for clips filmed sideways or upside down.
    """
    if pose_cache and Path(pose_cache).exists():
        raw = PoseSequence.load(pose_cache)
    else:
        raw = extract_pose(video_path, model_path, progress=progress, num_poses=num_poses,
                           target=target, rotation=rotation)
        if pose_cache:
            Path(pose_cache).parent.mkdir(parents=True, exist_ok=True)
            raw.save(pose_cache)
    return analyze_sequence(raw, arm, cfg, video_path), raw
