"""Command line entry points.

  python -m qbcoach download-model
  python -m qbcoach analyze throw.mp4 --out results/
  python -m qbcoach analyze throw.mov --num-poses 4 --target darkest --rotation auto
  python -m qbcoach batch clip_log.csv --videos footage/ --out features.csv
  python -m qbcoach calibrate features.csv --test-players P07,P08
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

from .config import Config
from .pipeline import analyze_video
from .pose import DEFAULT_MODEL, MODEL_URL


def _progress(done: int, total: int) -> None:
    if total and (done % 10 == 0 or done == total):
        print(f"\r  pose: {done}/{total} frames", end="", file=sys.stderr, flush=True)
        if done == total:
            print(file=sys.stderr)


def _rotation(value: str):
    return value if value == "auto" else int(value)


def _add_person_args(p) -> None:
    p.add_argument("--num-poses", type=int, default=1,
                   help="people to detect per frame; set >1 when others are in shot (default 1)")
    p.add_argument("--target", default="darkest", choices=["darkest", "largest"],
                   help="who to follow when several people are detected (default: darkest clothing)")
    p.add_argument("--rotation", default="0", choices=["0", "90", "180", "270", "auto"],
                   help="rotate frames clockwise; 'auto' detects sideways/upside-down clips")


def cmd_download_model(args) -> None:
    DEFAULT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose model to {DEFAULT_MODEL} ...")
    urllib.request.urlretrieve(MODEL_URL, DEFAULT_MODEL)
    print("Done.")


def cmd_analyze(args) -> None:
    from .overlay import render_overlay
    from .storage import connect, save_throw

    cfg = Config.load(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.video).stem
    result, _ = analyze_video(args.video, args.arm, cfg, args.model,
                              pose_cache=out / f"{stem}.pose.npz", progress=_progress,
                              num_poses=args.num_poses, target=args.target, rotation=_rotation(args.rotation))
    (out / f"{stem}.json").write_text(json.dumps(result.to_dict(), indent=2, default=float))

    p = result.phases
    print(f"\nThrowing arm: {result.arm} | camera view: {p.view}")
    if p.release_time_s is not None:
        print(f"Release at {p.release_time_s:.2f}s (wrist {p.peak_wrist_speed:.1f} m/s)")
    print(f"C/U: {result.cu_label}")
    for f in result.findings:
        print(f"  [{f.status.upper():>12}] {f.title}: {f.value}")
        if f.status in ("flag", "info", "not_assessed"):
            print(f"                 {f.message}")
    for w in result.warnings:
        print(f"  warning: {w}")

    if not args.no_video:
        path = render_overlay(args.video, result, out / f"{stem}_overlay.mp4")
        print(f"\nOverlay video: {path}")
    if args.player:
        con = connect(args.db)
        save_throw(con, args.player, result, str(args.video))
        print(f"Saved to {args.db} for player {args.player}")


def cmd_batch(args) -> None:
    """Analyse every clip in the clip log and write one feature row per throw."""
    cfg = Config.load(args.config)
    log = pd.read_csv(args.clip_log)
    if "use" in log.columns:   # optional column: set to "no" to skip a clip
        log = log[log["use"].fillna("yes").astype(str).str.lower() != "no"]
    videos, cache = Path(args.videos), Path(args.cache)
    rows = []
    for _, r in log.iterrows():
        video = videos / str(r["file"])
        if not video.exists():
            print(f"  skip {r['clip_id']}: {video} not found", file=sys.stderr)
            continue
        print(f"  {r['clip_id']} ({r['player']})", file=sys.stderr)
        try:
            arm = str(r["arm"]) if "arm" in r and str(r["arm"]) in ("left", "right") else "auto"
            result, _ = analyze_video(video, arm, cfg, args.model, pose_cache=cache / f"{r['clip_id']}.pose.npz",
                                      num_poses=args.num_poses, target=args.target, rotation=_rotation(args.rotation))
        except Exception as e:  # keep going: one bad clip shouldn't stop the batch
            print(f"    failed: {e}", file=sys.stderr)
            continue
        rows.append({**r.to_dict(), **result.flat_features()})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Wrote {len(rows)} rows to {args.out}")


def cmd_calibrate(args) -> None:
    from .calibrate import evaluate, format_report, load_labelled

    df = load_labelled(args.features)
    test_players = [p.strip() for p in args.test_players.split(",") if p.strip()]
    report = evaluate(df, test_players, Config.load(args.config), Path(args.out))
    print(format_report(report))
    (Path(args.out) / "calibration_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nSaved calibrated config, plot and report to {args.out}/")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="qbcoach", description="AI quarterback throwing coach")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download-model", help="download the MediaPipe pose model").set_defaults(func=cmd_download_model)

    a = sub.add_parser("analyze", help="analyse one throw video")
    a.add_argument("video")
    a.add_argument("--arm", default="auto", choices=["left", "right", "auto"], help="throwing arm (default: auto)")
    a.add_argument("--out", default="results")
    a.add_argument("--config", help="config JSON (e.g. from calibrate)")
    a.add_argument("--model", help="path to pose_landmarker .task file")
    a.add_argument("--player", help="save the result to the database under this player")
    a.add_argument("--db", default="qbcoach.db")
    a.add_argument("--no-video", action="store_true", help="skip rendering the overlay video")
    _add_person_args(a)
    a.set_defaults(func=cmd_analyze)

    b = sub.add_parser("batch", help="analyse every clip in a clip log, write features CSV")
    b.add_argument("clip_log")
    b.add_argument("--videos", required=True, help="folder the clip log's 'file' paths are relative to")
    b.add_argument("--out", default="features.csv")
    b.add_argument("--cache", default="pose_cache", help="folder for cached landmarks")
    b.add_argument("--config")
    b.add_argument("--model")
    _add_person_args(b)
    b.set_defaults(func=cmd_batch)

    c = sub.add_parser("calibrate", help="learn C/U thresholds and test on held-out players")
    c.add_argument("features")
    c.add_argument("--test-players", required=True, help="comma-separated player IDs to hold out")
    c.add_argument("--out", default="calibration")
    c.add_argument("--config")
    c.set_defaults(func=cmd_calibrate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
