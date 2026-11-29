# tests/boom_bust_test.py  -- run: python tests/boom_bust_test.py
# Checks the Boom/Bust numbers: sensible lines, sensible percentages, framework effects, and clean hand-offs
# to the trade helper, the AI helper, and the app.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from engine import data_loader, model, trade, llm
import settings

failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


data = data_loader.load_all()
check("A calibration file from real past games is loaded", data["calibration"] is not None and "ALL" in data["calibration"]["tables"])
m = model.build_model(data, model.make_league())
df = m["players"]
live = df[df["next_opp"] != "BYE"]

# ---- every field exists and is sane
need = ["next_median", "next_bust_thr", "next_boom_thr", "next_bust_pct", "next_boom_pct", "cv", "sigma"]
check("Boom/Bust fields exist for every player", all(c in df.columns for c in need) and not df[need].isna().any().any())
check("No leftover floor/ceiling fields", not any(c in df.columns for c in ["next_floor", "next_ceiling", "floor_ratio", "ceil_ratio"]))
ordered = (live["next_bust_thr"] > 0) & (live["next_bust_thr"] < live["next_median"]) & (live["next_median"] < live["next_boom_thr"])
check("Bust line < typical week < boom line for everyone playing", ordered.all(), str(int((~ordered).sum())) + " broken")
check("Percentages are realistic (3% to 60%) and never add past 100",
      live["next_bust_pct"].between(3, 60).all() and live["next_boom_pct"].between(3, 60).all() and ((live["next_bust_pct"] + live["next_boom_pct"]) < 100).all(),
      "bust " + str(round(live["next_bust_pct"].min(), 1)) + "-" + str(round(live["next_bust_pct"].max(), 1))
      + ", boom " + str(round(live["next_boom_pct"].min(), 1)) + "-" + str(round(live["next_boom_pct"].max(), 1)))
byes = df[df["next_opp"] == "BYE"]
check("Bye-week players show zeros, not junk", (byes["next_bust_pct"] == 0).all() and (byes["next_boom_thr"] == 0).all())

# ---- thresholds scale with the player and the position
ratio_bust = live["next_bust_thr"] / live["next_median"]
ratio_boom = live["next_boom_thr"] / live["next_median"]
check("Bust line is about 65-70% of the typical week", ratio_bust.between(0.64, 0.71).all(), str(round(ratio_bust.min(), 2)) + "-" + str(round(ratio_bust.max(), 2)))
check("Boom line is about 140-155% of the typical week", ratio_boom.between(1.39, 1.56).all(), str(round(ratio_boom.min(), 2)) + "-" + str(round(ratio_boom.max(), 2)))
for pos, deep in [("RB", 40), ("WR", 60)]:
    part = live[live["position"] == pos].sort_values("next_median", ascending=False)
    star = part.iloc[0]
    depth = part.iloc[min(deep, len(part) - 1)]
    check("Top " + pos + " has a much higher bust line than a deep " + pos, star["next_bust_thr"] >= 1.6 * depth["next_bust_thr"],
          star["name"] + " " + str(round(star["next_bust_thr"], 1)) + " vs " + depth["name"] + " " + str(round(depth["next_bust_thr"], 1)))

# ---- framework effects on bust and boom odds
wr = live[live["position"] == "WR"]
steady = wr[wr["consolidation"] >= 0.4]
crowded = wr[wr["cannibalization"] >= 0.4]
check("Target consolidation lowers bust chance versus a crowded room", len(steady) >= 3 and steady["next_bust_pct"].mean() < crowded["next_bust_pct"].mean() - 3,
      str(round(steady["next_bust_pct"].mean(), 1)) + "% vs " + str(round(crowded["next_bust_pct"].mean(), 1)) + "%")
check("Target cannibalization raises boom volatility (higher swingy-ness)", crowded["cv"].mean() > steady["cv"].mean(), str(round(crowded["cv"].mean(), 2)) + " vs " + str(round(steady["cv"].mean(), 2)))

# ---- hand-offs: AI card, start/sit text, plan table
star = df.sort_values("trade_value", ascending=False).iloc[0]
card = model.player_card(star)
check("AI card carries the exact bust and boom numbers", all(k in card for k in ["bust_line_points", "bust_chance_percent", "boom_line_points", "boom_chance_percent", "next_week_typical_points"]))
check("AI prompt tells the model to quote bust and boom", "bust line" in llm.SYSTEM_PROMPT and "boom line" in llm.SYSTEM_PROMPT)
ids = list(live.sort_values("trade_value", ascending=False).head(3).index)
text = trade.start_sit_text(trade.rank_for_week(ids, df))
check("Start/sit text names the safest and the highest-upside player", "Safest" in text and "upside" in text, text[:120])
plan_ok = all(("bust_pct" in p and "boom_pct" in p and "bust_thr" in p) for pl in df["plan"].head(40) for p in pl)
check("Week-by-week plans carry bust and boom for every week", plan_ok)
ctx = llm.build_context("Should I start " + star["name"] + "?", m, [])
check("The AI context includes his bust and boom chances", "bust_chance_percent" in ctx and "boom_chance_percent" in ctx)

# ---- other league settings still work
for lg in [model.make_league(ppr=0.0), model.make_league(superflex=1, pass_td=6)]:
    d2 = model.build_model(data, lg)["players"]
    l2 = d2[d2["next_opp"] != "BYE"]
    check("Boom/Bust works for another league setup", ((l2["next_bust_thr"] < l2["next_median"]) & (l2["next_median"] < l2["next_boom_thr"])).all())

# ---- app screens
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
at.run()
for ti in at.text_input:
    if ti.key == "player_search":
        ti.set_value(star["name"].split(" ")[-1])
at.run()
html = " ".join([md.value for md in at.markdown])
check("Player card shows Typical, Bust and Boom badges", "Typical week" in html and "Bust (&lt;" in html and "Boom (" in html and "chance of a big game" in html)
for ms in at.multiselect:
    if ms.key == "compare_picks":
        ms.set_value(ids[:2])
at.run()
html = " ".join([md.value for md in at.markdown])
check("Compare tab shows bust and boom for both players", html.count("Boom (") >= 2 and len(at.exception) == 0, str([e.value for e in at.exception]))

print()
if len(failures) == 0:
    print("ALL BOOM/BUST CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
