import numpy as np
import pandas as pd
import pytest

from qbcoach import Config, analyze_sequence
from qbcoach.calibrate import best_threshold, evaluate, wilson_interval
from qbcoach.storage import connect, player_history, save_throw

from synthetic import make_throw


def fake_features(seed=0, n_per_player=20, players=("P1", "P2", "P3", "P4")):
    """C throws: high palm tilt, low wrist bend. U throws: the opposite. Some noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in players:
        for i in range(n_per_player):
            label = "C" if i % 2 else "U"
            tilt = rng.normal(70 if label == "C" else 25, 10)
            bend = rng.normal(20 if label == "C" else 60, 10)
            rows.append({"player": p, "coach_label": label, "palm_tilt_deg": tilt, "wrist_bend_deg": bend})
    return pd.DataFrame(rows)


def test_best_threshold_finds_the_gap():
    values = np.array([10, 20, 30, 70, 80, 90.0])
    labels = np.array(["U", "U", "U", "C", "C", "C"])
    t = best_threshold(values, labels, "palm_tilt_deg")
    assert 30 < t.value < 70 and t.u_below and t.balanced_accuracy == 1.0


def test_wilson_interval_contains_estimate():
    lo, hi = wilson_interval(85, 100)
    assert lo < 0.85 < hi
    assert hi - lo == pytest.approx(0.14, abs=0.02)


def test_evaluate_holds_out_players(tmp_path):
    report = evaluate(fake_features(), ["P4"], Config(), tmp_path)
    assert report["test_players"] == ["P4"]
    assert "P4" not in report["train_players"]
    assert report["rule"]["accuracy_on_labelled"] > 0.85
    assert (tmp_path / "config_calibrated.json").exists()
    assert (tmp_path / "cu_distributions.png").exists()
    assert Config.load(tmp_path / "config_calibrated.json").calibrated


def test_storage_round_trip(tmp_path):
    con = connect(tmp_path / "t.db")
    save_throw(con, "QB1", analyze_sequence(make_throw("U"), "right"))
    save_throw(con, "QB1", analyze_sequence(make_throw("C"), "right"))
    hist = player_history(con, "QB1")
    assert [h["cu_label"] for h in hist] == ["U", "C"]
    assert "palm_tilt_deg" in hist[0]
