# tests/smoke_test.py  -- run: python tests/smoke_test.py
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from engine import data_loader, model

pd.set_option("display.width", 200)
data = data_loader.load_all()
league = model.make_league()
m = model.build_model(data, league)
df = m["players"]
cols = ["name", "team", "position", "next_bust_thr", "next_median", "next_boom_thr", "next_bust_pct", "next_boom_pct", "trade_value", "injury_risk", "edge_gap"]
print(len(df), "players")
for pos in ["QB", "RB", "WR", "TE"]:
    print(df[df["position"] == pos].sort_values("trade_value", ascending=False).head(8)[cols].round(1).to_string())
