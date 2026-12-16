"""Draws the skeleton overlay video: the demo output.

- skeleton on every frame, throwing arm highlighted
- foot plant / loaded / release labels, with the throw slowed down
- a summary card at the end listing the findings
"""
from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import cv2
import numpy as np

from .landmarks import CONNECTIONS, Sides
from .pipeline import AnalysisResult
from .rules import FLAG, OK
from .video import iter_frames

WHITE, ORANGE, GREEN, RED, GREY = (255, 255, 255), (0, 165, 255), (80, 200, 80), (60, 60, 230), (170, 170, 170)


def _pt(p) -> tuple[int, int] | None:
    return (int(p[0]), int(p[1])) if np.all(np.isfinite(p)) else None


def draw_skeleton(frame: np.ndarray, pts: np.ndarray, sides: Sides) -> None:
    throw_arm = {sides.t(p) for p in ("shoulder", "elbow", "wrist", "index", "pinky", "thumb")}
    thick = max(2, frame.shape[1] // 400)
    for a, b in CONNECTIONS:
        pa, pb = _pt(pts[a]), _pt(pts[b])
        if pa and pb:
            colour = ORANGE if (a in throw_arm and b in throw_arm) else WHITE
            cv2.line(frame, pa, pb, colour, thick, cv2.LINE_AA)
    for i in range(11, 33):
        p = _pt(pts[i])
        if p:
            cv2.circle(frame, p, thick + 1, ORANGE if i in throw_arm else GREEN, -1, cv2.LINE_AA)


def _banner(frame: np.ndarray, text: str, colour=ORANGE) -> None:
    scale = frame.shape[1] / 900
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(frame, (10, 10), (30 + tw, 30 + th), (0, 0, 0), -1)
    cv2.putText(frame, text, (20, 20 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def summary_card(width: int, height: int, result: AnalysisResult) -> np.ndarray:
    card = np.zeros((height, width, 3), np.uint8)
    scale = width / 1400
    y = int(50 * scale) + 20
    cv2.putText(card, "QB Throwing Coach: summary", (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.3, WHITE, 2, cv2.LINE_AA)
    y += int(60 * scale) + 10
    if any("placeholder" in w.lower() for w in result.warnings):
        cv2.putText(card, "Thresholds not calibrated yet - treat FIX flags as provisional", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale * 0.8, ORANGE, 2, cv2.LINE_AA)
        y += int(40 * scale) + 6
    if not result.footage.ok:
        cv2.putText(card, "Footage check failed - feedback held back:", (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, RED, 2, cv2.LINE_AA)
        y += int(40 * scale) + 6
        for problem in result.footage.problems:
            for wrapped in textwrap.wrap(problem, 95):
                cv2.putText(card, wrapped, (60, y), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, GREY, 1, cv2.LINE_AA)
                y += int(30 * scale) + 4
        y += 10
    for f in result.findings:
        colour = {OK: GREEN, FLAG: RED}.get(f.status, GREY)
        mark = {OK: "OK", FLAG: "FIX"}.get(f.status, "--")
        line = f"[{mark}] {f.title}: {f.value}"
        cv2.putText(card, line, (30, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
        y += int(40 * scale) + 6
        if f.status == FLAG:
            for wrapped in textwrap.wrap(f.message, 95)[:3]:
                cv2.putText(card, wrapped, (60, y), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, GREY, 1, cv2.LINE_AA)
                y += int(30 * scale) + 4
        if y > height - 30:
            break
    return card


def _to_h264(src: Path, dst: Path) -> bool:
    """Browsers can't play OpenCV's mp4v output, so re-encode with ffmpeg if it's installed."""
    if not shutil.which("ffmpeg"):
        return False
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                        "-preset", "veryfast", "-pix_fmt", "yuv420p", str(dst)])
    return r.returncode == 0


def render_overlay(video_path: str | Path, result: AnalysisResult, out_path: str | Path,
                   slowmo: int = 3, label_hold_s: float = 0.4, summary_s: float = 4.0) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sides = Sides.for_arm(result.arm)
    seq, ph, fps = result.clean, result.phases, result.fps
    hold = max(1, int(round(label_hold_s * fps)))

    # Each label shows from its event until the next event (or `hold` frames); events on the
    # same frame are combined, so e.g. foot plant can't hide the release.
    names = {}
    for frame_idx, text in ((ph.foot_plant, "FOOT PLANT"),
                            (ph.cocked, f"LOADED: {result.cu_label} SHAPE" if result.cu_label in ("C", "U") else "LOADED"),
                            (ph.release, "RELEASE")):
        if frame_idx is not None:
            names.setdefault(frame_idx, []).append(text)
    events = sorted(names.items())
    labels = {}
    for k, (frame_idx, texts) in enumerate(events):
        end = frame_idx + hold
        if k + 1 < len(events):
            end = min(end, events[k + 1][0])
        for f in range(frame_idx, max(end, frame_idx + 1)):
            labels[f] = " + ".join(texts)

    # Slow down the part of the clip from just before foot plant to just after release.
    marks = [x for x in (ph.foot_plant, ph.cocked, ph.release) if x is not None]
    slow = range(min(marks) - int(0.2 * fps), max(marks) + int(0.3 * fps)) if marks else range(0)

    tmp = out_path.with_suffix(".tmp.mp4")
    writer = None
    for i, frame in iter_frames(video_path, rotation=seq.rotation):
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if i < seq.n_frames:
            draw_skeleton(frame, seq.image[i], sides)
        if i in labels:
            _banner(frame, labels[i], RED if "U SHAPE" in labels[i] else ORANGE)
        for _ in range(slowmo if i in slow else 1):
            writer.write(frame)
    if writer is None:
        raise ValueError(f"No frames read from {video_path}")
    card = summary_card(w, h, result)
    for _ in range(int(summary_s * fps)):
        writer.write(card)
    writer.release()

    if _to_h264(tmp, out_path):
        tmp.unlink()
    else:
        tmp.replace(out_path)
    return out_path
