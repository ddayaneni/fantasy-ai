# tests/robustness_test.py  -- run: python tests/robustness_test.py
# Unusual leagues, odd trades, strange input, and what happens when data is missing or the season is over.
import copy
import os
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from engine import data_loader, model, trade, names, llm

failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


data = data_loader.load_all()

# ---- unusual leagues
leagues = [
    ("standard scoring, 8 teams", model.make_league(ppr=0.0, teams=8)),
    ("half PPR, 6-point pass TDs, 10 teams", model.make_league(ppr=0.5, pass_td=6, teams=10)),
    ("20 teams", model.make_league(teams=20)),
    ("2QB with superflex", model.make_league(qb=2, superflex=1)),
    ("no flex, 3 RB", model.make_league(rb=3, flex=0)),
    ("no RB slots, 3 WR, 3 flex", model.make_league(rb=0, wr=3, flex=3)),
    ("no TE slot", model.make_league(te=0)),
]
for label, lg in leagues:
    try:
        m = model.build_model(data, lg)
        d = m["players"]
        ok = (not d["trade_value"].isna().any()) and d["trade_value"].between(1, 100).all() and d["trade_value"].max() >= 90
        check("League: " + label, ok, "top value " + str(d["trade_value"].max()))
    except Exception as e:
        check("League: " + label, False, str(e)[:100])

m = model.build_model(data, model.make_league())
df = m["players"]
index = names.build_index(df)
top = list(df.sort_values("trade_value", ascending=False).index)
ir = list(df[df["status"] == "IR"].index)

# ---- odd trades
def run_trade(roster, give, get):
    try:
        r = trade.analyze_trade(roster, give, get, df, m["league"], m["slots"])
        text = trade.trade_summary_text(r, [df.loc[p, "name"] for p in give], [df.loc[p, "name"] for p in get])
        return r["verdict"] in ("ACCEPT", "REJECT", "CLOSE CALL") and len(text) > 0
    except Exception as e:
        print("   error:", str(e)[:120])
        return False

check("Trade with no roster", run_trade([], [top[0]], [top[1]]))
check("Trade with a roster missing a QB", run_trade([p for p in top[:25] if df.loc[p, "position"] != "QB"], [top[3]], [top[4]]))
check("Same player on both sides", run_trade(top[:12], [top[2]], [top[2]]))
check("Trade for an injured-reserve player", len(ir) > 0 and run_trade(top[:12], [top[2]], [ir[0]]))
check("Four-for-one trade", run_trade(top[:20], top[5:9], [top[0]]))
check("Giving a player who is not on the roster list", run_trade(top[10:20], [top[0]], [top[1]]))
check("Huge roster (60 players)", run_trade(top[:60], [top[3]], [top[40]]))
mid = [p for p in top[18:60] if df.loc[p, "position"] in ("RB", "WR")][:2]
star = trade.analyze_trade(top[1:15] + mid, mid, [top[0]], df, m["league"], m["slots"])
# a roster with only one QB must notice that trading him away leaves a hole
qb = [p for p in top if df.loc[p, "position"] == "QB"][0]
hole = trade.analyze_trade([p for p in top[1:15] if df.loc[p, "position"] != "QB"] + [qb], [qb], [top[0]], df, m["league"], m["slots"])
check("Trading away your only QB is caught as a lineup hole", hole["lineup_gain"] < -5 and hole["verdict"] == "REJECT", "lineup " + str(round(hole["lineup_gain"], 1)))
check("Two decent players for one superstar is not a clear win for the giver", star["value_gain"] > 0 and star["verdict"] != "REJECT", "gain " + str(round(star["value_gain"], 1)))

# ---- odd input
for text in ["", "   ", "!!!???", "x" * 600, "Ünïcödé Plàyer", "1. Josh Allen (BUF)\n- AJ Brown [WR]\n* kenneth walker iii"]:
    try:
        ids, missing, notes = trade.parse_players(text, df, index)
        llm.find_mentioned_players(text, df)
        ok = True
    except Exception as e:
        ok = False
    check("Odd input handled: " + repr(text[:20]), ok)
ids, missing, notes = trade.parse_players("1. Josh Allen (BUF)\n- AJ Brown [WR]\n* kenneth walker iii", df, index)
check("Bullets, numbers, and team tags are cleaned up", len(ids) >= 2 and len(missing) == 0, str(missing))

# ---- weekly points cap
w = m["weekly"]
check("Single-game spikes are capped for projections but kept for the spread", (w["pts"] <= w["pts_raw"]).all() and (w["pts_raw"] > w["pts"]).any())

# ---- analyst override file problems must never crash the model
import pandas as pd
for label, bad in [("empty file", pd.DataFrame(columns=["name", "position", "adjust_pct", "note"])),
                   ("missing columns", pd.DataFrame({"foo": [1]})),
                   ("text instead of a number", pd.DataFrame([{"name": "Brock Bowers", "position": "TE", "adjust_pct": "lots", "note": "x"}])),
                   ("unknown player", pd.DataFrame([{"name": "Nobody Real", "position": "WR", "adjust_pct": 10, "note": "x"}])),
                   ("blank note", pd.DataFrame([{"name": "Brock Bowers", "position": "TE", "adjust_pct": 5, "note": None}]))]:
    try:
        d_bad = dict(data)
        d_bad["overrides"] = bad
        model.build_model(d_bad, model.make_league())
        check("Override file problem handled: " + label, True)
    except Exception as e:
        check("Override file problem handled: " + label, False, str(e)[:80])

# ---- app behavior when data is missing, broken, or the season is over
import streamlit as st
from streamlit.testing.v1 import AppTest

def run_app(patches):
    st.cache_data.clear()
    stack = [mock.patch(target, **kw) for target, kw in patches]
    for p in stack:
        p.start()
    try:
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120)
        at.run()
        return at
    finally:
        for p in stack:
            p.stop()

at = run_app([("engine.data_loader.data_exists", {"return_value": False})])
check("Missing data shows a friendly error", len(at.exception) == 0 and len(at.error) == 1)

at = run_app([("engine.data_loader.load_all", {"side_effect": RuntimeError("boom")})])
check("Broken data shows a friendly error, not a crash", len(at.exception) == 0 and len(at.error) >= 1)

late = copy.deepcopy(data)
late["meta"]["next_week"] = 18
at = run_app([("engine.data_loader.load_all", {"return_value": late})])
check("After the fantasy season the app explains instead of showing zeros", len(at.exception) == 0 and len(at.info) >= 1)

old = copy.deepcopy(data)
old["meta"]["updated_utc"] = "2026-01-01 00:00"
at = run_app([("engine.data_loader.load_all", {"return_value": old})])
check("Old data shows a stale-data warning", len(at.exception) == 0 and any("days ago" in w.value for w in at.warning))

st.cache_data.clear()
print()
if len(failures) == 0:
    print("ALL ROBUSTNESS CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
