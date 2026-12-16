"""Streamlit demo: upload a throw, get the overlay video and feedback.

Run with:  streamlit run app.py
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from qbcoach import Config, analyze_video
from qbcoach.overlay import render_overlay
from qbcoach.storage import connect, player_history, save_throw

st.set_page_config(page_title="QB Throwing Coach", layout="wide")
st.title("QB Throwing Coach")
st.caption("Any camera angle works; side-on or angled shows the hand best for C vs U. "
           "Keep the thrower's whole body in shot. Panning to follow them is fine if you stay in one spot. "
           "3/4 arm slot only for now.")

with st.sidebar:
    player = st.text_input("Player name (to track progress)", "")
    arm = st.radio("Throwing arm", ["auto", "right", "left"], horizontal=True)
    crowded = st.checkbox("Other people in shot (follow the darkest-dressed player)", value=True)
    cfg_file = st.file_uploader("Calibrated config (optional)", type="json")

cfg = Config()
if cfg_file:
    tmp_cfg = Path(tempfile.mkdtemp()) / "config.json"
    tmp_cfg.write_bytes(cfg_file.getvalue())
    cfg = Config.load(tmp_cfg)

video = st.file_uploader("Throw video", type=["mp4", "mov", "m4v", "avi"])
if video and st.button("Analyse throw", type="primary"):
    work = Path(tempfile.mkdtemp())
    src = work / video.name
    src.write_bytes(video.getvalue())

    bar = st.progress(0.0, "Finding the body in each frame...")
    result, _ = analyze_video(src, arm, cfg, progress=lambda d, t: bar.progress(min(d / max(t, 1), 1.0)),
                              num_poses=4 if crowded else 1, target="darkest", rotation="auto")
    bar.progress(1.0, "Drawing overlay...")
    out = render_overlay(src, result, work / "overlay.mp4")
    bar.empty()

    left, right = st.columns([3, 2])
    with left:
        st.video(str(out))
    with right:
        label = {"C": "C shape ✅", "U": "U shape ⚠️"}.get(result.cu_label, result.cu_label.replace("_", " "))
        st.metric("Release shape", label)
        for f in result.findings:
            icon = {"ok": "✅", "flag": "⚠️", "info": "ℹ️"}.get(f.status, "❔")
            with st.expander(f"{icon} {f.title}: {f.value}", expanded=f.status == "flag"):
                st.write(f.message)
        for w in result.warnings:
            st.warning(w)

    if player:
        con = connect()
        save_throw(con, player, result, video.name)
        st.success(f"Saved to {player}'s history.")

if player:
    hist = player_history(connect(), player)
    if hist:
        st.subheader(f"{player}'s progress")
        df = pd.DataFrame(hist)
        st.dataframe(df[["analysed_at", "cu_label", "flags"]], hide_index=True)
        cols = [c for c in ("palm_tilt_deg", "wrist_bend_deg", "hip_shoulder_sep_deg") if c in df]
        if cols and len(df) > 1:
            st.line_chart(df.set_index("analysed_at")[cols])
