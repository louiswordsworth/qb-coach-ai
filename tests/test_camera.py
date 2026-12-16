"""Moving-camera support: synthetic videos where the camera pans, zooms and shakes by known amounts."""
import cv2
import numpy as np
import pytest

from qbcoach import analyze_sequence
from qbcoach.camera import CameraMotion, estimate_camera_motion, stabilize

from synthetic import make_throw

W, H = 1280, 720


def camera_path(n, pan=0.0, zoom=0.0, shake=0.0, seed=0):
    """M_i maps frame-0 pixel coordinates to where that scene point appears in frame i."""
    rng = np.random.default_rng(seed)
    ms = []
    for i in range(n):
        z = 1 + zoom * i
        jx, jy = rng.normal(0, shake, 2) if i else (0, 0)
        zoom_about_centre = np.array([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2], [0, 0, 1]])
        shift = np.array([[1, 0, -pan * i + jx], [0, 1, jy], [0, 0, 1]])
        ms.append(shift @ zoom_about_centre)
    return np.array(ms)


def render(path, ms):
    """Background texture seen through the moving camera."""
    rng = np.random.default_rng(1)
    off = np.array([600, 400])
    tex = cv2.GaussianBlur((rng.random((H + 2 * off[1], W + 2 * off[0])) * 255).astype(np.uint8), (7, 7), 0)
    tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    to_frame0 = np.array([[1, 0, -off[0]], [0, 1, -off[1]], [0, 0, 1.0]])
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for m in ms:
        vw.write(cv2.warpAffine(tex, (m @ to_frame0)[:2], (W, H)))
    vw.release()


def filmed_with(seq, ms):
    """The same throw, as the moving camera would see it."""
    out = seq.copy()
    pts = np.concatenate([seq.image, np.ones(seq.image.shape[:2] + (1,))], axis=2)
    out.image = np.einsum("tij,tkj->tki", ms, pts)[:, :, :2]
    return out


MOVES = {
    "pan": dict(pan=6.0),                          # follows the thrower: ~28% of the frame over the clip
    "pan_zoom_shake": dict(pan=4.0, zoom=0.004, shake=1.5),
}


@pytest.mark.parametrize("move", MOVES)
def test_motion_is_measured_and_undone(tmp_path, move):
    truth = make_throw("U", one_leg=True)
    ms = camera_path(truth.n_frames, **MOVES[move])
    render(tmp_path / "v.mp4", ms)
    seen = filmed_with(truth, ms)

    motion = estimate_camera_motion(tmp_path / "v.mp4", seen)
    assert motion.tracked_frac > 0.95
    err = np.abs(stabilize(seen, motion).image - truth.image)
    assert np.nanmax(err) < 6        # pixels, after up to ~350 px of camera movement


@pytest.mark.parametrize("move", MOVES)
def test_moving_camera_gives_same_answer_as_still_camera(tmp_path, move):
    truth = make_throw("U", one_leg=True)
    ms = camera_path(truth.n_frames, **MOVES[move])
    render(tmp_path / "v.mp4", ms)
    seen = filmed_with(truth, ms)

    still = analyze_sequence(truth, "right")
    moving = analyze_sequence(seen, "right", video_path=tmp_path / "v.mp4")
    assert moving.footage.ok and moving.footage.camera_moved
    assert abs(moving.phases.foot_plant - still.phases.foot_plant) <= 1
    assert abs(moving.phases.release - still.phases.release) <= 1
    assert moving.cu_label == still.cu_label == "U"
    assert {f.key: f.status for f in moving.findings} == {f.key: f.status for f in still.findings}
    assert any("corrected" in w for w in moving.warnings)


def test_pan_only_matters_for_image_based_phases(tmp_path):
    """Release and the loaded position come from 3D body measurements, so a pan can't
    move them. Foot plant on a side-on clip uses the image, so an uncorrected pan
    breaks it, and compensation fixes it."""
    truth = make_throw()
    ms = camera_path(truth.n_frames, pan=6.0)
    render(tmp_path / "v.mp4", ms)
    seen = filmed_with(truth, ms)
    still = analyze_sequence(truth, "right")
    uncorrected = analyze_sequence(seen, "right")                          # no video -> no compensation
    corrected = analyze_sequence(seen, "right", video_path=tmp_path / "v.mp4")
    for k in ("cocked", "release"):
        assert getattr(uncorrected.phases, k) == getattr(still.phases, k)
    assert uncorrected.phases.foot_plant != still.phases.foot_plant
    assert abs(corrected.phases.foot_plant - still.phases.foot_plant) <= 1


def test_untrackable_camera_movement_holds_back_feedback():
    seq = make_throw()
    n = seq.n_frames
    ms = camera_path(n, pan=6.0)
    motion = CameraMotion(ms, np.r_[True, np.zeros(n - 1, bool)], W)   # moved, but couldn't follow it
    r = analyze_sequence(filmed_with(seq, ms), "right", motion=motion)
    assert not r.footage.ok
    assert all(f.status == "not_assessed" for f in r.findings)


def test_still_camera_is_not_reported_as_moving(tmp_path):
    seq = make_throw()
    render(tmp_path / "still.mp4", camera_path(seq.n_frames))
    r = analyze_sequence(seq, "right", video_path=tmp_path / "still.mp4")
    assert r.footage.ok and not r.footage.camera_moved
