"""Saving each analysed throw to SQLite so players can track progress over time."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .pipeline import AnalysisResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS throws (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    player      TEXT NOT NULL,
    analysed_at TEXT NOT NULL,
    video       TEXT,
    arm         TEXT NOT NULL,
    cu_label    TEXT,
    flags       INTEGER NOT NULL,       -- number of findings flagged to fix
    result_json TEXT NOT NULL           -- full AnalysisResult.to_dict()
);
CREATE INDEX IF NOT EXISTS idx_throws_player ON throws(player, analysed_at);
"""


def connect(db_path: str | Path = "qbcoach.db") -> sqlite3.Connection:
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    return con


def save_throw(con: sqlite3.Connection, player: str, result: AnalysisResult, video: str | None = None) -> int:
    flags = sum(f.status == "flag" for f in result.findings)
    cur = con.execute(
        "INSERT INTO throws (player, analysed_at, video, arm, cu_label, flags, result_json) VALUES (?,?,?,?,?,?,?)",
        (player, datetime.now(timezone.utc).isoformat(timespec="seconds"), video, result.arm,
         result.cu_label, flags, json.dumps(result.to_dict(), default=float)),
    )
    con.commit()
    return cur.lastrowid


def player_history(con: sqlite3.Connection, player: str) -> list[dict]:
    rows = con.execute(
        "SELECT id, analysed_at, cu_label, flags, result_json FROM throws WHERE player = ? ORDER BY analysed_at",
        (player,),
    ).fetchall()
    out = []
    for rid, at, cu, flags, js in rows:
        metrics = json.loads(js)["metrics"]
        out.append({"id": rid, "analysed_at": at, "cu_label": cu, "flags": flags,
                    **{k: v["value"] for k, v in metrics.items() if v["ok"]}})
    return out
