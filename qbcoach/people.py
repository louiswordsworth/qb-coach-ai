"""Picking the right person when several are in frame.

MediaPipe can find several people per frame, but it doesn't know which one
is the quarterback. We choose by clothing: for each detected person we sample
the pixels on their torso and legs and measure how dark they are. Then we
follow one person through the clip, preferring dark clothing but penalising
jumps between far-apart people from one frame to the next (Viterbi path), so
a dark-clothed receiver running past for a frame can't steal the track.

`target="darkest"` is what this dataset needs (the QB wears all black).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    image: np.ndarray       # (33, 2) pixels
    world: np.ndarray       # (33, 3) metres
    visibility: np.ndarray  # (33,)
    darkness: float = 0.5   # 0 = black clothing, 1 = white
    centre: np.ndarray | None = None  # mid-hip, pixels
    height: float = 0.0     # nose-to-ankle size in pixels


TORSO = [11, 12, 24, 23]
LEG_SEGMENTS = [(23, 25), (25, 27), (24, 26), (26, 28)]


def clothing_darkness(frame_bgr: np.ndarray, pts: np.ndarray) -> float:
    """Mean brightness (HSV value, 0..1) of the torso and legs."""
    h, w = frame_bgr.shape[:2]
    scale = 480 / w
    small = cv2.resize(frame_bgr, (480, int(h * scale)), interpolation=cv2.INTER_AREA)
    value = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2]
    mask = np.zeros(value.shape, np.uint8)
    p = pts * scale
    if np.all(np.isfinite(p[TORSO])):
        cv2.fillPoly(mask, [p[TORSO].astype(np.int32)], 255)
    torso_len = np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2) if np.all(np.isfinite(p[[11, 12, 23, 24]])) else 10
    thick = max(2, int(torso_len * 0.15))
    for a, b in LEG_SEGMENTS:
        if np.all(np.isfinite(p[[a, b]])):
            cv2.line(mask, tuple(p[a].astype(int)), tuple(p[b].astype(int)), 255, thick)
    if mask.sum() == 0:
        return 0.5
    return float(value[mask > 0].mean() / 255.0)


def describe(frame_bgr: np.ndarray, cand: Candidate) -> Candidate:
    cand.darkness = clothing_darkness(frame_bgr, cand.image)
    cand.centre = (cand.image[23] + cand.image[24]) / 2
    ys = cand.image[[0, 27, 28], 1]
    cand.height = float(np.nanmax(ys) - np.nanmin(ys)) if np.all(np.isfinite(ys)) else 0.0
    return cand


def _viterbi(frames: list[list[Candidate]], width: int, unary, none_cost: float,
             jump_weight: float, switch_cost: float = 0.3) -> list[int | None]:
    """Cheapest path through the candidates, one state per detected person plus a
    'not in this frame' state costing none_cost. A high none_cost means 'only drop
    out when nobody is detected'; a lower one lets the track drop out instead of
    jumping to the wrong person."""
    T = len(frames)
    if T == 0:
        return []
    states = [list(range(len(f))) + [None] for f in frames]

    def u(t, k):
        return none_cost if k is None else unary(frames[t][k], frames[t])

    def jump(t, kp, kc):  # state kp at t-1 -> state kc at t
        if kp is None and kc is None:
            return 0.0
        if kp is None or kc is None:
            return switch_cost
        a, b = frames[t - 1][kp].centre, frames[t][kc].centre
        return float(np.linalg.norm(a - b) / width * jump_weight)

    cost = np.array([u(0, k) for k in states[0]])
    back = []
    for t in range(1, T):
        prev = states[t - 1]
        c, bk = np.empty(len(states[t])), np.empty(len(states[t]), int)
        for i, kc in enumerate(states[t]):
            tot = cost + np.array([jump(t, kp, kc) for kp in prev])
            bk[i] = int(tot.argmin())
            c[i] = tot[bk[i]] + u(t, kc)
        cost = c
        back.append(bk)
    i = int(cost.argmin())
    path = [states[-1][i]]
    for t in range(T - 1, 0, -1):
        i = int(back[t - 1][i])
        path.append(states[t - 1][i])
    return path[::-1]


def select_track(frames: list[list[Candidate]], width: int, target: str = "darkest",
                 jump_weight: float = 4.0, dropout_margin: float = 0.08) -> list[int | None]:
    """Choose one candidate index per frame (None if the target isn't there).

    darkest: per-frame cost = clothing brightness (prefer black clothing).
             The target's typical brightness in THIS clip (lighting varies a
             lot between clips) is the median of the darkest person per frame.
             The track drops out rather than accept anyone more than
             `dropout_margin` lighter than that, e.g. a grey-hoodie QB after
             the target walks out of shot.
    largest: per-frame cost = 1 - relative size (prefer the person nearest the camera).
    Jump penalty = distance moved between frames / frame width * jump_weight.
    """
    def unary(c: Candidate, cands: list[Candidate]) -> float:
        if target == "largest":
            biggest = max(x.height for x in cands) or 1.0
            return 1.0 - c.height / biggest
        return c.darkness

    if target != "darkest":
        return _viterbi(frames, width, unary, 10.0, jump_weight)
    # The target's typical brightness in THIS clip: the darkest person in each frame, median over frames.
    darkest = [min(c.darkness for c in f) for f in frames if f]
    if not darkest:
        return [None] * len(frames)
    return _viterbi(frames, width, unary, float(np.median(darkest)) + dropout_margin, jump_weight)
