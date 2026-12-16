"""Footage checks and person selection."""
import numpy as np

from qbcoach import analyze_sequence
from qbcoach.people import Candidate, select_track

from synthetic import make_throw


def test_clean_clip_passes():
    r = analyze_sequence(make_throw(), "right")
    assert r.footage.ok


def test_thrower_lost_for_most_of_clip_holds_back_feedback():
    seq = make_throw("U", one_leg=True)
    seq.image[:40] = np.nan
    seq.world[:40] = np.nan
    seq.visibility[:40] = 0
    r = analyze_sequence(seq, "right")
    assert not r.footage.ok
    assert all(f.status == "not_assessed" for f in r.findings)


def _cand(x, darkness):
    c = Candidate(np.zeros((33, 2)), np.zeros((33, 3)), np.ones(33), darkness)
    c.centre = np.array([x, 500.0])
    return c


def test_follows_darkest_person():
    frames = [[_cand(1500, 0.35), _cand(300 + 10 * t, 0.2)] for t in range(10)]
    assert select_track(frames, 1920) == [1] * 10


def test_drops_out_instead_of_switching_to_lighter_person():
    """Target walks out of shot; a grey-hoodie QB stays. Don't follow the wrong person."""
    frames = [[_cand(200 + 20 * t, 0.2), _cand(1500, 0.35)] for t in range(10)] + \
             [[_cand(1500, 0.35)] for _ in range(5)]
    assert select_track(frames, 1920) == [0] * 10 + [None] * 5


def test_dark_receiver_flashing_past_does_not_steal_track():
    frames = [[_cand(200 + 20 * t, 0.2), _cand(1500, 0.35)] for t in range(10)]
    frames[4].append(_cand(1800, 0.15))
    assert select_track(frames, 1920) == [0] * 10
