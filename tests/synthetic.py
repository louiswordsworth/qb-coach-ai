"""Synthetic throws with a known answer, for testing without real footage.

A right-handed QB is built in 3D "ground" coordinates (metres, y DOWN, x =
towards the target, z = sideways), then filmed by a camera from any angle:
  view_deg=0   side-on (throw goes left to right across the image)
  view_deg=90  from in front (throw comes towards the camera)
  view_deg=-90 from behind (throw goes away from the camera)
The MediaPipe-style outputs are produced the same way MediaPipe does:
- world: hip-centred metres in the camera's orientation
- image: perspective projection to pixels

Timeline (30 fps, 60 frames):
- lead (left) foot strides towards the target between frames 10 and 25 -> foot plant ~25
- throwing hand drifts back to its furthest point at frame 27 (loaded),
  then whips forward, fastest around frame 31-32 (release)
- hips and then shoulders rotate to face the target around release
"""
from __future__ import annotations

import numpy as np

from qbcoach.pose import N_LANDMARKS, PoseSequence

FPS, T, W, H = 30.0, 60, 1280, 720
PLANT_TRUE, COCKED_TRUE, RELEASE_TRUE = 25, 27, 31.5
CAM_DIST, FOCAL = 8.0, 1400.0

_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + [(a, a + 1) for a in range(11, 33, 2)]


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _yaw(v, deg):
    """Rotate points about the vertical (y) axis."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return v @ R.T


def body_motion(shape="C", one_leg=False, fade_away=False):
    """(T, 33, 3) ground coordinates of a right-handed throw towards +x."""
    t = np.arange(T, dtype=float)
    g = np.zeros((T, N_LANDMARKS, 3))
    hip_x = 0.25 * _smooth((t - 10) / 20)                  # body moves forward with the stride
    hip_yaw = -70 * _smooth((t - 20) / 12)                 # hips open towards the target...
    sh_yaw = -90 * _smooth((t - 24) / 8)                   # ...shoulders follow later (separation), square by release
    for f in range(T):
        c = np.array([hip_x[f], 0.0, 0.0])
        # side-on stance: lead (left) side towards +x, chest facing -z
        g[f, 23] = c + _yaw(np.array([0.12, 0, 0]), hip_yaw[f])     # left hip (lead)
        g[f, 24] = c + _yaw(np.array([-0.12, 0, 0]), hip_yaw[f])    # right hip
        sc = c + np.array([0, -0.5, 0])
        g[f, 11] = sc + _yaw(np.array([0.18, 0, 0]), sh_yaw[f])     # left shoulder
        g[f, 12] = sc + _yaw(np.array([-0.18, 0, 0]), sh_yaw[f])    # right shoulder (throwing)
        g[f, 0] = sc + _yaw(np.array([0.0, -0.25, -0.08]), sh_yaw[f])   # nose, in front of the shoulders

    # feet: back foot fixed, lead foot strides forward then plants
    lead_x = 0.25 + 0.5 * _smooth((t - 10) / 15)
    g[:, 27] = np.stack([lead_x, np.full(T, 0.9), np.zeros(T)], 1)
    g[:, 29] = g[:, 27] + (-0.05, 0.05, 0)
    g[:, 31] = g[:, 27] + (0.15, 0.05, 0)
    g[:, 28] = (-0.35, 0.9, 0)
    g[:, 30] = (-0.40, 0.95, 0)
    g[:, 32] = (-0.20, 0.95, 0)
    g[:, 25] = (g[:, 23] + g[:, 27]) / 2
    g[:, 26] = (g[:, 24] + g[:, 28]) / 2
    if one_leg:                                   # back foot lifted from just before plant
        g[23:, [28, 30, 32], 1] -= 0.15
    if fade_away:                                 # front foot comes up around release
        g[29:, [27, 29, 31], 1] -= 0.25

    # throwing arm: hand drifts back to frame 27 then whips forward, held up at ~3/4 slot
    off = np.where(t <= COCKED_TRUE, -0.05 - 0.35 * _smooth(t / COCKED_TRUE),
                   -0.40 + 0.95 * _smooth((t - COCKED_TRUE) / 9))
    wrist = g[:, 12] + np.stack([off, np.full(T, -0.25), np.full(T, -0.25)], 1)
    g[:, 16] = wrist
    g[:, 14] = wrist + (0, 0.25, 0)               # forearm vertical
    if shape == "U":                               # hand bent back flat, palm up under the ball
        g[:, 20], g[:, 18] = wrist + (-0.08, 0, 0.03), wrist + (-0.08, 0, -0.03)
    else:                                          # hand in line with the forearm, behind the ball
        g[:, 20], g[:, 18] = wrist + (0, -0.08, 0.03), wrist + (0, -0.08, -0.03)
    g[:, 22] = wrist + (0.02, -0.04, 0)
    # lead arm tucked
    g[:, 13] = g[:, 11] + (0.1, 0.25, -0.1)
    g[:, 15] = g[:, 11] + (0.15, 0.45, -0.15)
    g[:, 17] = g[:, 19] = g[:, 21] = g[:, 15] + (0.02, 0.05, 0)
    for k in range(1, 11):                         # unused face points near the nose
        g[:, k] = g[:, 0]
    return g


def film(g: np.ndarray, view_deg: float = 0.0, arm: str = "right") -> PoseSequence:
    """Turn ground coordinates into what MediaPipe would report from a camera at view_deg."""
    g = g.copy()
    if arm == "left":                              # mirror: left-hander, labels swapped
        g[:, :, 2] *= -1
        perm = np.arange(N_LANDMARKS)
        for a, b in _PAIRS:
            perm[a], perm[b] = b, a
        g = g[:, perm]
    cam = _yaw(g.reshape(-1, 3), view_deg).reshape(g.shape)     # rotate the scene into the camera's view
    mid = (cam[:, 23] + cam[:, 24]) / 2
    world = cam - mid[:, None, :]
    depth = CAM_DIST + cam[:, :, 2]
    image = np.stack([W / 2 + FOCAL * cam[:, :, 0] / depth, H * 0.55 + FOCAL * cam[:, :, 1] / depth], -1)
    return PoseSequence(image, world, np.ones((T, N_LANDMARKS)), FPS, W, H)


def make_throw(shape="C", one_leg=False, fade_away=False, view_deg=0.0, arm="right") -> PoseSequence:
    return film(body_motion(shape, one_leg, fade_away), view_deg, arm)
