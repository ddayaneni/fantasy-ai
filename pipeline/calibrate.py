# pipeline/calibrate.py
# Teaches the Boom/Bust math how real games actually turn out.
# For each past week this season, it rebuilds the projections using ONLY the games before that week,
# then compares them with what really happened. The result is saved in data/calibration.json.
# Run by GitHub Actions after each data update. If it fails, the old file is kept.

import os
import sys
import json
import copy
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import settings
from engine import data_loader, model

DATA_DIR = os.path.join(ROOT, "data")
PROBS = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
         0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.925, 0.95, 0.97, 0.98, 0.99]
FIRST_WEEK = 5          # need a few games of history before predicting
MIN_TYPICAL = 6.0       # only players who matter in fantasy
MIN_SAMPLES = 600       # below this we do not trust a calibration
MIN_POSITION_SAMPLES = 150   # a position gets its own table only with this many games


def truncated(data, week, calibration):
    d = dict(data)
    w = data["weekly"]
    cur = settings.CURRENT_SEASON
    d["weekly"] = w[(w["season"] < cur) | ((w["season"] == cur) & (w["week"] < week))].copy()
    meta = dict(data["meta"])
    meta["last_week"] = week - 1
    meta["next_week"] = week
    d["meta"] = meta
    players = data["players"].copy()
    players.loc[players["status"] == "RES", "status"] = "ACT"     # we do not know who was hurt back then
    d["players"] = players
    d["injuries"] = data["injuries"].iloc[0:0]
    d["consensus"] = data["consensus"].iloc[0:0]
    d["calibration"] = calibration
    d["overrides"] = None          # personal calls must not bend the calibration
    return d


def backtest_rows(data, calibration=None, first_week=FIRST_WEEK, last_week=None):
    league = model.make_league()
    cur = settings.CURRENT_SEASON
    last_week = last_week or data["meta"]["last_week"]
    actual = model.add_points(data["weekly"], league)
    actual = actual[actual["season"] == cur]
    rows = []
    for week in range(first_week, last_week + 1):
        m = model.build_model(truncated(data, week, calibration), league)
        df = m["players"]
        played = actual[actual["week"] == week].set_index("player_id")
        for pid, r in df.iterrows():
            if r["next_opp"] == "BYE" or r["next_median"] < MIN_TYPICAL or pid not in played.index:
                continue
            rows.append({"week": week, "player_id": pid, "pos": r["position"], "median": r["next_median"],
                         "sigma": r["sigma"], "bust_thr": r["next_bust_thr"], "boom_thr": r["next_boom_thr"],
                         "bust_pct": r["next_bust_pct"], "boom_pct": r["next_boom_pct"],
                         "actual": float(played.loc[pid, "pts_raw"])})
    return pd.DataFrame(rows)


def make_table(rows):
    log_ratio = np.log((rows["actual"] / rows["median"]).clip(lower=0.02))
    median_scale = float(np.exp(np.median(log_ratio)))
    u = (log_ratio - math.log(median_scale)) / rows["sigma"]
    quantiles = np.quantile(u, PROBS)
    for i in range(1, len(quantiles)):
        quantiles[i] = max(quantiles[i], quantiles[i - 1] + 1e-3)
    return {"median_scale": round(median_scale, 4), "probs": PROBS, "u": [round(float(x), 4) for x in quantiles],
            "samples": int(len(rows))}


def build_calibration(data):
    rows = backtest_rows(data, calibration=None)
    if len(rows) < MIN_SAMPLES:
        raise RuntimeError("Only " + str(len(rows)) + " past games to learn from. Keeping the old calibration.")
    tables = {"ALL": make_table(rows)}
    for pos in ["QB", "RB", "WR", "TE"]:
        part = rows[rows["pos"] == pos]
        if len(part) >= MIN_POSITION_SAMPLES:
            tables[pos] = make_table(part)
    return {"tables": tables, "samples": int(len(rows)),
            "weeks": [FIRST_WEEK, int(data["meta"]["last_week"])],
            "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")}


def main():
    data = data_loader.load_all()
    cal = build_calibration(data)
    path = os.path.join(DATA_DIR, "calibration.json")
    old = None
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        old.pop("built_utc", None)
    new_compare = dict(cal)
    new_compare.pop("built_utc", None)
    if old == new_compare:
        print("Calibration unchanged.")
        return
    with open(path + ".tmp", "w") as f:
        json.dump(cal, f, indent=1)
    os.replace(path + ".tmp", path)
    print("Calibration saved:", cal["samples"], "games,", ", ".join([k + " " + str(v["median_scale"]) for k, v in cal["tables"].items()]))


if __name__ == "__main__":
    main()
