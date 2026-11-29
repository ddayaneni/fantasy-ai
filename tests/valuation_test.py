# tests/valuation_test.py  -- run: python tests/valuation_test.py
# Sanity checks on rankings, the trade value curve, the player pool, and name matching.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import data_loader, model, trade, names
import settings

data = data_loader.load_all()
m = model.build_model(data, model.make_league())
df = m["players"]
index = names.build_index(df)
failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


def rank_of(name):
    r = df[df["name"] == name]
    return None if len(r) == 0 else r.iloc[0]


# ---- elite floor protection
bowers = rank_of("Brock Bowers")
likely = rank_of("Isaiah Likely")
if bowers is not None and likely is not None:
    check("Bowers ranks above Likely (rest of season)", bowers["ros_rank"] < likely["ros_rank"],
          "Bowers TE" + str(int(bowers["ros_rank"])) + " vs Likely TE" + str(int(likely["ros_rank"])))
ov = data.get("overrides")
if ov is not None and "Brock Bowers" in set(ov["name"]):
    tes = df[df["position"] == "TE"].sort_values("ros_rank")
    check("Bowers is TE1 rest of season (the owner's call)", tes.iloc[0]["name"] == "Brock Bowers",
          "TE1 is " + tes.iloc[0]["name"])
    b_rules = df[df["name"] == "Brock Bowers"].iloc[0]["rules"]
    check("The analyst call is labeled in his reasons", any(r.startswith("Analyst call") for r in b_rules))
    check("Every analyst call matched a real player", all(((df["name"].apply(lambda n: n.lower().replace(".", "")) == str(n).lower().replace(".", "")) & (df["position"] == p)).any()
                                                           for n, p in zip(ov["name"], ov["position"])))
proven_bad = []
for pid, r in df[df["proven"] & (df["status"] != "IR") & (df["games_cur"] >= 4)].iterrows():
    cap = {"QB": 24, "RB": 40, "WR": 45, "TE": 18}[r["position"]]
    if r["ros_rank"] > cap:
        proven_bad.append(r["name"] + " " + r["position"] + str(int(r["ros_rank"])))
check("Healthy proven producers are never buried", len(proven_bad) == 0, ", ".join(proven_bad[:5]))

# ---- trade value curve
vals = sorted(df["trade_value"].tolist(), reverse=True)
check("Top trade value is 100", vals[0] == 100)
check("Two 35s do not equal one 90", trade.side_value([35, 35]) < 90, str(round(trade.side_value([35, 35]), 1)))
check("Two 50s do not equal one 90", trade.side_value([50, 50]) < 90, str(round(trade.side_value([50, 50]), 1)))
check("Three 30s do not equal one 80", trade.side_value([30, 30, 30]) < 80, str(round(trade.side_value([30, 30, 30]), 1)))
top6 = vals[:6]
check("The top six players are all close in value", top6[0] - top6[5] <= 20, str(top6))
for pos in ["RB", "WR", "TE"]:
    best = df[df["position"] == pos]["trade_value"].max()
    check("The best " + pos + " is valued as a star (75+)", best >= 75, str(best))
ordered = df.sort_values("vorp", ascending=False)["trade_value"].tolist()
check("Value never goes up as a player's edge goes down", all(ordered[i] >= ordered[i + 1] for i in range(len(ordered) - 1)))
check("Value spreads sensibly down the list", 10 <= (df["trade_value"] >= 50).sum() <= 35 and (df["trade_value"] >= 10).sum() >= 40,
      "50+: " + str(int((df["trade_value"] >= 50).sum())) + ", 10+: " + str(int((df["trade_value"] >= 10).sum())))
msf = model.build_model(data, model.make_league(superflex=1))
qb_1 = df[df["position"] == "QB"]["trade_value"].max()
qb_sf = msf["players"][msf["players"]["position"] == "QB"]["trade_value"].max()
check("Superflex makes QBs worth more", qb_sf >= qb_1 + 10, str(qb_1) + " -> " + str(qb_sf))
top_wr = df[df["position"] == "WR"].sort_values("ros_rank").head(2)
check("The top two WRs are worth at least 80", (top_wr["trade_value"] >= 80).all(), str(list(zip(top_wr["name"], top_wr["trade_value"]))))

live = df[df["next_opp"] != "BYE"]
caps = {"QB": 27, "RB": 30, "WR": 28, "TE": 22}
too_high = live[live["next_median"] > live["position"].map(caps)]
check("No typical-week projection is unrealistically high", len(too_high) == 0, ", ".join(too_high["name"].head(4)))

# ---- player pool
pool = df[df["in_pool"]]
check("Pool is 250 to 320 players", 250 <= len(pool) <= 320, str(len(pool)) + " of " + str(len(df)))
for pos in ["QB", "RB", "WR", "TE"]:
    check("Pool has enough " + pos + "s", len(pool[pool["position"] == pos]) >= 25, str(len(pool[pool["position"] == pos])))
check("Injured stars are kept in the pool", int(((pool["status"] == "IR")).sum()) >= 5, str(int((pool["status"] == "IR").sum())) + " on IR")
top_ids = df.sort_values("trade_value", ascending=False).head(60).index
check("Top 60 by value are all in the pool", all(df.loc[top_ids, "in_pool"]))
hidden = df[df["ecr_pos_rank"].notna() & ~df["in_pool"] & (df["ecr_pos_rank"] <= df["position"].map(settings.POOL_CAPS))]
check("Every player the experts rank inside the position limits is in the pool", len(hidden) == 0, ", ".join(hidden["name"].head(5)))
check("Experts' top-9 TE (nickname match) is matched to a consensus rank", df[df["name"].str.contains("Okonkwo")]["ecr_pos_rank"].notna().all() if df["name"].str.contains("Okonkwo").any() else True)
bernard = df[df["name"] == "Germie Bernard"]
if len(bernard) > 0:
    check("Deeper relevant players like Germie Bernard are in the pool", bool(bernard.iloc[0]["in_pool"]))
no_role = pool[(pool["ecr"].isna()) & (pool["status"] != "IR") & (pool["games_cur"] < 4)
               & (pool["track_ppg"].isna() | (pool["track_ppg"] < settings.POOL_HISTORY_PPG))]
check("Pool has no unranked players with almost no games and no history", len(no_role) == 0, ", ".join(no_role["name"].head(5)))
backups = df[(df["games_cur"] == 0) & df["track_ppg"].isna() & (df["status"] != "IR")]
check("Players who have not played all season are valued as backups", (backups["base_ppg"] <= 6).all(),
      ", ".join(backups[backups["base_ppg"] > 6]["name"].head(5)))
big_gap = df[df["edge_gap"].notna() & (df["week_rank"] <= 18) & (df["edge_gap"] >= 15)]
check("Every big disagreement with the experts in our top 18 carries a visible callout",
      (big_gap["edge"] != "").all() or (big_gap["news_doubt"]).any() or len(big_gap) == 0,
      ", ".join(big_gap[big_gap["edge"] == ""]["name"].head(5)))
check("Callouts name both rankings", all(("they have him at" in e) for e in df[df["edge"] != ""]["edge"]))
doubted = df[df["news_doubt"]]
check("Players the experts bury get a news warning and a lower chance of playing", len(doubted) > 0 and (doubted["next_avail"] <= 0.5).all(), str(len(doubted)) + " flagged")

# ---- name matching
cases = [
    ("AJ Brown", "A.J. Brown"), ("A.J. Brown", "A.J. Brown"), ("aj brown", "A.J. Brown"),
    ("Kenneth Walker", "Kenneth Walker III"), ("Kenneth Walker III", "Kenneth Walker III"), ("K. Walker", "Kenneth Walker III"),
    ("Ken Walker", "Kenneth Walker III"), ("Pat Mahomes", "Patrick Mahomes"), ("CMC", "Christian McCaffrey"),
    ("Chris McCaffrey", "Christian McCaffrey"), ("JSN", "Jaxon Smith-Njigba"), ("Jaxon Smith Njigba", "Jaxon Smith-Njigba"),
    ("Cee Dee Lamb", "CeeDee Lamb"), ("Amon Ra St Brown", "Amon-Ra St. Brown"), ("Gibbs", "Jahmyr Gibbs"),
    ("Jamar Chase", "Ja'Marr Chase"), ("Marvin Harrison", "Marvin Harrison Jr."), ("Brian Thomas", "Brian Thomas Jr."),
]
for typed, expected in cases:
    pid, note = names.resolve(typed, index)
    got = df.loc[pid, "name"] if pid is not None else None
    if expected not in set(df["name"]):
        print("SKIP  " + typed + " (" + expected + " not in this season's data)")
        continue
    check("Name match: " + typed + " -> " + expected, got == expected, "got " + str(got))
check("Search finds partial names", len(names.search("smith njig", index)) > 0)

print()
if len(failures) == 0:
    print("ALL VALUATION CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
