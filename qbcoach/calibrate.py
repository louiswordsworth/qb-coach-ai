"""Learn the C/U thresholds from coach-labelled throws, and test them honestly.

Input: the features CSV made by `python -m qbcoach batch`, which has one row
per throw, the measurements, the player and the coach's C/U label.

What this does:
1. Splits by PLAYER, not by throw. Held-out players are never used to pick
   thresholds, so the accuracy reflects how the tool does on someone new.
2. For each cue (palm tilt, wrist bend), picks the threshold that best
   separates the coach's C and U labels on the training players.
3. Tests the rule (both cues must agree, otherwise "unclear") on the held-out
   players: accuracy on the throws it labels, plus coverage (how many it labels).
4. Trains logistic regression and a depth-2 decision tree on the same two
   measurements for comparison.
5. Saves plots of each measurement split by label, and a calibrated config.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .rules import cu_votes

FEATURES = ["palm_tilt_deg", "wrist_bend_deg"]


@dataclass
class Threshold:
    feature: str
    value: float
    u_below: bool            # True: values below the threshold mean U
    balanced_accuracy: float


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    recalls = [np.mean(y_pred[y_true == c] == c) for c in ("C", "U") if np.any(y_true == c)]
    return float(np.mean(recalls)) if recalls else float("nan")


def best_threshold(values: np.ndarray, labels: np.ndarray, feature: str) -> Threshold:
    """Try a cut between every pair of neighbouring values, in both directions."""
    v = np.sort(np.unique(values))
    candidates = (v[:-1] + v[1:]) / 2 if len(v) > 1 else v
    best = Threshold(feature, float("nan"), True, -1.0)
    for t in candidates:
        for u_below in (True, False):
            pred = np.where((values < t) == u_below, "U", "C")
            ba = balanced_accuracy(labels, pred)
            if ba > best.balanced_accuracy:
                best = Threshold(feature, float(t), u_below, ba)
    return best


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy of k correct out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def apply_thresholds(cfg: Config, tilt: Threshold, bend: Threshold) -> Config:
    cfg.cu_palm_tilt_split_deg = tilt.value
    cfg.cu_palm_tilt_u_below = tilt.u_below
    cfg.cu_wrist_bend_split_deg = bend.value
    cfg.cu_wrist_bend_u_above = not bend.u_below
    cfg.calibrated = True
    return cfg


def rule_predict(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    preds = []
    for tilt, bend in zip(df["palm_tilt_deg"], df["wrist_bend_deg"]):
        a, b = cu_votes(tilt, bend, cfg)
        preds.append(a if a == b else "unclear")
    return np.array(preds)


def load_labelled(features_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(features_csv)
    df["coach_label"] = df["coach_label"].astype(str).str.strip().str.upper()
    df = df[df["coach_label"].isin(["C", "U"])].dropna(subset=FEATURES)
    if "footage_ok" in df.columns:  # clips filmed wrong would teach the thresholds the wrong thing
        df = df[df["footage_ok"].astype(str).str.lower().isin(["true", "1"])]
    if df.empty:
        raise ValueError("No usable rows: need coach_label C/U and measured palm_tilt_deg and wrist_bend_deg.")
    return df


def evaluate(df: pd.DataFrame, test_players: list[str], base_cfg: Config, out_dir: Path) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text

    out_dir.mkdir(parents=True, exist_ok=True)
    train = df[~df["player"].astype(str).isin(test_players)]
    test = df[df["player"].astype(str).isin(test_players)]
    if train.empty or test.empty:
        raise ValueError("Train or test split is empty. Check the --test-players names match the 'player' column.")

    y_train, y_test = train["coach_label"].to_numpy(), test["coach_label"].to_numpy()
    tilt = best_threshold(train["palm_tilt_deg"].to_numpy(), y_train, "palm_tilt_deg")
    bend = best_threshold(train["wrist_bend_deg"].to_numpy(), y_train, "wrist_bend_deg")
    cfg = apply_thresholds(Config(**vars(base_cfg)), tilt, bend)

    # Rule: both cues must agree.
    pred = rule_predict(test, cfg)
    labelled = pred != "unclear"
    k, n = int(np.sum(pred[labelled] == y_test[labelled])), int(labelled.sum())
    report = {
        "n_train": len(train), "n_test": len(test),
        "train_players": sorted(train["player"].astype(str).unique().tolist()),
        "test_players": sorted(test["player"].astype(str).unique().tolist()),
        "thresholds": {t.feature: {"value": round(t.value, 2), "u_below": t.u_below,
                                   "train_balanced_accuracy": round(t.balanced_accuracy, 3)} for t in (tilt, bend)},
        "rule": {"accuracy_on_labelled": k / n if n else float("nan"),
                 "accuracy_95ci": wilson_interval(k, n), "coverage": n / len(test),
                 "n_labelled": n},
    }

    # Learned models on the same two measurements.
    X_train, X_test = train[FEATURES].to_numpy(), test[FEATURES].to_numpy()
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "decision_tree_depth2": DecisionTreeClassifier(max_depth=2, random_state=0),
    }
    report["models"] = {}
    for name, model in models.items():
        if len(set(y_train)) < 2:
            break
        model.fit(X_train, y_train)
        p = model.predict(X_test)
        kk = int(np.sum(p == y_test))
        report["models"][name] = {"accuracy": kk / len(test), "accuracy_95ci": wilson_interval(kk, len(test))}
        if name == "decision_tree_depth2":
            report["models"][name]["rules"] = export_text(model, feature_names=FEATURES)

    _plot(train, tilt, bend, out_dir / "cu_distributions.png")
    cfg.save(out_dir / "config_calibrated.json")
    return report


def _plot(df: pd.DataFrame, tilt: Threshold, bend: Threshold, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, t in zip(axes, (tilt, bend)):
        bins = np.linspace(df[t.feature].min(), df[t.feature].max(), 20)
        for label, colour in (("C", "#2a7ab9"), ("U", "#d1495b")):
            ax.hist(df.loc[df["coach_label"] == label, t.feature], bins=bins, alpha=0.6, label=f"coach: {label}", color=colour)
        ax.axvline(t.value, color="black", linestyle="--", label=f"threshold {t.value:.1f}")
        ax.set_xlabel(t.feature.replace("_", " "))
        ax.set_ylabel("throws")
        ax.legend()
    fig.suptitle("C vs U measurements on training players")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def format_report(r: dict) -> str:
    def pct(x):
        return "n/a" if x != x else f"{100 * x:.1f}%"
    lines = [
        f"Train: {r['n_train']} throws from {', '.join(r['train_players'])}",
        f"Test:  {r['n_test']} throws from {', '.join(r['test_players'])} (never used to set thresholds)",
        "",
        "Thresholds learned on training players:",
    ]
    for f, t in r["thresholds"].items():
        side = "below" if t["u_below"] else "above"
        lines.append(f"  {f}: U if {side} {t['value']}  (train balanced accuracy {pct(t['train_balanced_accuracy'])})")
    ru = r["rule"]
    lo, hi = ru["accuracy_95ci"]
    lines += ["", "Rule (both cues must agree) on held-out players:",
              f"  accuracy on throws it labelled: {pct(ru['accuracy_on_labelled'])}  (95% CI {pct(lo)} to {pct(hi)})",
              f"  coverage: labelled {ru['n_labelled']} of {r['n_test']} throws ({pct(ru['coverage'])}), the rest 'unclear'"]
    for name, mres in r["models"].items():
        lo, hi = mres["accuracy_95ci"]
        lines.append(f"  {name}: accuracy {pct(mres['accuracy'])}  (95% CI {pct(lo)} to {pct(hi)}), labels every throw")
    if "decision_tree_depth2" in r["models"]:
        lines += ["", "Decision tree splits (compare with the rule thresholds):", r["models"]["decision_tree_depth2"]["rules"]]
    return "\n".join(lines)
