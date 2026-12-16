import numpy as np
import pytest

from qbcoach import Config, analyze_sequence
from qbcoach.landmarks import Sides
from qbcoach.metrics import palm_tilt_deg, wrist_bend_deg
from qbcoach.phases import describe_view
from qbcoach.signals import interpolate_1d

from synthetic import COCKED_TRUE, PLANT_TRUE, RELEASE_TRUE, make_throw

R = Sides.for_arm("right")
VIEWS = {"side-on": 0, "angled": 45, "in front": 90, "behind": -90}


def finding(result, key):
    return next(f for f in result.findings if f.key == key)


# ---------- geometry ----------

def test_palm_tilt_and_wrist_bend():
    u, c = make_throw("U").world[COCKED_TRUE], make_throw("C").world[COCKED_TRUE]
    assert palm_tilt_deg(u, R) == pytest.approx(0, abs=2)
    assert palm_tilt_deg(c, R) == pytest.approx(90, abs=2)
    assert wrist_bend_deg(u, R) == pytest.approx(90, abs=2)
    assert wrist_bend_deg(c, R) == pytest.approx(0, abs=2)


def test_interpolation_fills_short_gaps_only():
    y = np.arange(10, dtype=float)
    valid = np.ones(10, bool)
    valid[[3, 4]] = False
    assert np.allclose(interpolate_1d(y, valid, 2), y)
    valid[3:8] = False
    assert np.isnan(interpolate_1d(y, valid, 2)[5])


# ---------- any camera angle ----------

@pytest.mark.parametrize("view", VIEWS)
def test_phases_found_from_any_angle(view):
    r = analyze_sequence(make_throw(view_deg=VIEWS[view]), "right")
    assert abs(r.phases.foot_plant - PLANT_TRUE) <= 3
    assert abs(r.phases.cocked - COCKED_TRUE) <= 2
    assert abs(r.phases.release_time_s * 30 - RELEASE_TRUE) <= 1.5
    assert r.phases.view == view


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("shape", ["C", "U"])
def test_cu_label_from_any_angle(view, shape):
    assert analyze_sequence(make_throw(shape, view_deg=VIEWS[view]), "right").cu_label == shape


@pytest.mark.parametrize("view", VIEWS)
def test_same_feedback_from_any_angle(view):
    side = analyze_sequence(make_throw("U", one_leg=True), "right")
    other = analyze_sequence(make_throw("U", one_leg=True, view_deg=VIEWS[view]), "right")
    assert {f.key: f.status for f in other.findings} == {f.key: f.status for f in side.findings}


def test_view_names():
    assert describe_view(np.array([1.0, 0, 0]))[0] == "side-on"
    assert describe_view(np.array([0.0, 0, 1]))[0] == "behind"
    assert describe_view(np.array([0.0, 0, -1]))[0] == "in front"


# ---------- arms ----------

def test_auto_arm_detects_thrower():
    assert analyze_sequence(make_throw(), "auto").arm == "right"
    assert analyze_sequence(make_throw(arm="left"), "auto").arm == "left"


def test_left_hander_gives_same_answer():
    right = analyze_sequence(make_throw("U", one_leg=True), "right")
    left = analyze_sequence(make_throw("U", one_leg=True, arm="left"), "left")
    assert left.phases.foot_plant == right.phases.foot_plant
    assert left.cu_label == right.cu_label == "U"
    assert {f.key: f.status for f in left.findings} == {f.key: f.status for f in right.findings}


# ---------- robustness ----------

def test_survives_short_tracking_dropout():
    seq = make_throw("C")
    seq.image[29:31, 16] = np.nan
    seq.world[29:31, 16] = np.nan
    seq.visibility[29:31, 16] = 0.0
    assert analyze_sequence(seq, "right").phases.release is not None


def test_tracking_glitch_is_not_mistaken_for_release():
    """A garbled skeleton (e.g. MediaPipe briefly latching onto someone else) makes
    a huge fake wrist speed. It must be ignored, not taken as the release."""
    seq = make_throw("C")
    rng = np.random.default_rng(0)
    seq.world[50] += rng.normal(0, 0.4, seq.world[50].shape)
    r = analyze_sequence(seq, "right")
    assert abs(r.phases.release_time_s * 30 - RELEASE_TRUE) <= 1.5


def test_hand_below_shoulder_is_not_a_release():
    """Fast arm swings with the hand low (walking, underhand tosses) aren't passes."""
    seq = make_throw("C")
    seq.world[:, [16, 18, 20, 22], 1] += 0.6     # hand always well below the shoulder
    r = analyze_sequence(seq, "right")
    assert r.phases.release is None


def test_hidden_hand_is_not_assessed_rather_than_guessed():
    seq = make_throw("U")
    seq.visibility[:, [16, 18, 20]] = 0.2
    assert analyze_sequence(seq, "right").cu_label == "not_assessed"


def test_cues_disagreeing_gives_unclear():
    seq = make_throw("C")
    wrist = seq.world[:, 16]
    seq.world[:, 20] = wrist + (-0.08, 0.03, 0)   # bent back (U-like) but on its side (C-like)
    seq.world[:, 18] = wrist + (-0.08, -0.03, 0)
    assert analyze_sequence(seq, "right").cu_label == "unclear"


def test_sidearm_skips_arm_checks():
    seq = make_throw("U")
    hand = [16, 18, 20, 22]
    shift = np.zeros_like(seq.world[:, hand])
    shift[..., 1] = seq.world[:, [12], 1] - 0.02 - seq.world[:, [16], 1]   # barely above the shoulder...
    shift[..., 2] = seq.world[:, [12], 2] - 0.6 - seq.world[:, [16], 2]    # ...and well out to the side
    seq.world[:, hand] += shift
    r = analyze_sequence(seq, "right")
    assert r.cu_label == "skipped"
    assert finding(r, "arm_slot").status == "info"


# ---------- feet level (one-leg throws) ----------

def test_normal_throw_feet_ok():
    r = analyze_sequence(make_throw(), "right")
    assert finding(r, "feet_plant").status == "ok"
    assert finding(r, "feet_release").status == "ok"


@pytest.mark.parametrize("view", VIEWS)
def test_one_leg_throw_is_flagged_from_any_angle(view):
    """From behind, perspective makes the far foot look higher in the image; the 3D check isn't fooled."""
    r = analyze_sequence(make_throw(one_leg=True, view_deg=VIEWS[view]), "right")
    f = finding(r, "feet_plant")
    assert f.status == "flag" and "back foot" in f.message
    assert finding(analyze_sequence(make_throw(view_deg=VIEWS[view]), "right"), "feet_plant").status == "ok"


def test_fading_away_is_flagged_at_release():
    f = finding(analyze_sequence(make_throw(fade_away=True), "right"), "feet_release")
    assert f.status == "flag" and "front foot" in f.message.lower()


def test_uncalibrated_config_warns():
    r = analyze_sequence(make_throw(), "right", Config())
    assert any("placeholder" in w.lower() for w in r.warnings)
