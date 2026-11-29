# engine/trade.py
# Roster parsing, best-lineup math, the trade analyzer, and start/sit ranking.

import re

import settings
from engine import names

SLOT_ORDER = ["QB", "RB", "WR", "TE"]


def build_name_index(df):
    return names.build_index(df)


def split_names(text):
    parts = re.split(r"[\n,;]+", text)
    found = []
    for part in parts:
        part = re.sub(r"[\(\[].*?[\)\]]", "", part)    # drop "(TEN)" or "[RB]"
        part = re.sub(r"^\s*[-*\d.]+\s+", "", part)    # drop bullets or numbering
        part = part.strip()
        if part != "":
            found.append(part)
    return found


def parse_players(text, df, index):
    # Returns (player ids, names that could not be matched, notes about fuzzy matches)
    ids = []
    missing = []
    notes = []
    for typed in split_names(text):
        pid, note = names.resolve(typed, index)
        if pid is None or pid not in df.index:
            missing.append(typed)
        else:
            if pid not in ids:
                ids.append(pid)
            if note != "":
                notes.append(note)
    return ids, missing, notes


def side_value(values):
    # In a multi-player deal the best piece counts fully and the rest count less,
    # because you can only start so many players. Two mid-value players never equal one star.
    ordered = sorted(values, reverse=True)
    weights = settings.TRADE_DEPTH_WEIGHTS
    total = 0.0
    for i in range(len(ordered)):
        w = weights[i] if i < len(weights) else weights[-1]
        total += ordered[i] * w
    return total


def best_lineup(ids, df, league, column="exp_ppg_ros"):
    # Fill dedicated slots first, then FLEX, then SUPERFLEX. Restricted slots first is optimal.
    pool = df.loc[[i for i in ids if i in df.index]].sort_values(column, ascending=False)
    used = set()
    lineup = []

    def fill(allowed, count, slot):
        taken = 0
        for pid, r in pool.iterrows():
            if taken >= count:
                break
            if pid in used or r["position"] not in allowed:
                continue
            used.add(pid)
            lineup.append({"slot": slot, "player_id": pid, "name": r["name"], "position": r["position"], "points": float(r[column])})
            taken += 1
        while taken < count:
            lineup.append({"slot": slot, "player_id": None, "name": "(empty)", "position": slot, "points": 0.0})
            taken += 1

    fill(["QB"], league["qb"], "QB")
    fill(["RB"], league["rb"], "RB")
    fill(["WR"], league["wr"], "WR")
    fill(["TE"], league["te"], "TE")
    fill(["RB", "WR", "TE"], league["flex"], "FLEX")
    fill(["QB", "RB", "WR", "TE"], league["superflex"], "SUPERFLEX")
    total = sum([x["points"] for x in lineup])
    return {"slots": lineup, "total": total}


def position_grades(lineup, df, league, slots):
    # Compare your starters at each position with the average starter in the league
    grades = {}
    for pos in SLOT_ORDER:
        league_n = max(1, int(round(slots[pos])))
        top = df[df["position"] == pos].sort_values("exp_ppg_ros", ascending=False).head(league_n)
        league_avg = top["exp_ppg_ros"].mean() if len(top) > 0 else 0.0
        mine = [x["points"] for x in lineup["slots"] if x["position"] == pos and x["player_id"] is not None]
        mine_avg = sum(mine) / len(mine) if len(mine) > 0 else 0.0
        ratio = mine_avg / league_avg if league_avg > 0 else 1.0
        if len(mine) == 0:
            label = "empty"
        elif ratio >= 1.10:
            label = "stacked"
        elif ratio <= 0.90:
            label = "weak"
        else:
            label = "average"
        grades[pos] = {"ratio": ratio, "label": label}
    return grades


def analyze_trade(roster_ids, give_ids, get_ids, df, league, slots):
    result = {}
    give = df.loc[give_ids]
    get = df.loc[get_ids]
    result["value_give_raw"] = float(give["trade_value"].sum())
    result["value_get_raw"] = float(get["trade_value"].sum())
    result["value_give"] = side_value(list(give["trade_value"]))
    result["value_get"] = side_value(list(get["trade_value"]))
    result["value_gain"] = result["value_get"] - result["value_give"]
    result["ros_give"] = float(give["ros_total"].sum())
    result["ros_get"] = float(get["ros_total"].sum())

    if len(roster_ids) > 0:
        roster = list(roster_ids)
        for pid in give_ids:
            if pid not in roster:
                roster.append(pid)
        before = best_lineup(roster, df, league)
        after_ids = [i for i in roster if i not in give_ids]
        for pid in get_ids:
            if pid not in after_ids:
                after_ids.append(pid)
        after = best_lineup(after_ids, df, league)
        result["has_roster"] = True
        result["lineup_before"] = before
        result["lineup_after"] = after
        result["lineup_gain"] = after["total"] - before["total"]
        result["grades_before"] = position_grades(before, df, league, slots)
        result["grades_after"] = position_grades(after, df, league, slots)

        # bye conflicts for the new lineup
        byes = {}
        for x in after["slots"]:
            if x["player_id"] is not None:
                week = int(df.loc[x["player_id"], "bye_week"])
                byes.setdefault(week, []).append(x["name"])
        conflicts = []
        for pid in get_ids:
            week = int(df.loc[pid, "bye_week"])
            if week > 0 and len(byes.get(week, [])) >= 3:
                conflicts.append("Week " + str(week) + " bye: " + ", ".join(byes[week]))
        result["bye_conflicts"] = conflicts
    else:
        result["has_roster"] = False
        result["lineup_gain"] = None

    # playoff schedule (weeks 15-17) of what comes in versus what goes out
    def weighted_sos(part):
        total = part["ros_total"].sum()
        if total <= 0:
            return 1.0
        return float((part["playoff_sos"] * part["ros_total"]).sum() / total)

    result["playoff_sos_give"] = weighted_sos(give)
    result["playoff_sos_get"] = weighted_sos(get)
    result["byes_get"] = [(df.loc[p, "name"], int(df.loc[p, "bye_week"])) for p in get_ids]
    result["injury_flags"] = [df.loc[p, "name"] + " (" + (df.loc[p, "status"] or "healthy") + ", risk "
                              + str(int(round(df.loc[p, "injury_risk"]))) + ")" for p in get_ids
                              if df.loc[p, "injury_risk"] >= 45]

    # verdict
    gain = result["lineup_gain"]
    vg = result["value_gain"]
    if gain is not None:
        if gain >= settings.TRADE_ACCEPT_GAIN and vg >= -settings.TRADE_VALUE_TOLERANCE:
            verdict = "ACCEPT"
        elif gain <= -settings.TRADE_ACCEPT_GAIN or vg <= settings.TRADE_REJECT_VALUE:
            verdict = "REJECT"
        else:
            verdict = "CLOSE CALL"
    else:
        if vg >= settings.TRADE_VALUE_TOLERANCE:
            verdict = "ACCEPT"
        elif vg <= settings.TRADE_REJECT_VALUE:
            verdict = "REJECT"
        else:
            verdict = "CLOSE CALL"
    result["verdict"] = verdict
    return result


def trade_summary_text(result, give_names, get_names):
    # Plain, rule-based explanation used when no AI is available
    parts = []
    if result["verdict"] == "ACCEPT":
        parts.append("This looks like a good trade for you.")
    elif result["verdict"] == "REJECT":
        parts.append("I would pass on this one.")
    else:
        parts.append("This one is close.")
    parts.append("You give " + ", ".join(give_names) + " and get " + ", ".join(get_names) + ".")
    parts.append("Trade value goes from " + str(int(round(result["value_give"]))) + " to "
                 + str(int(round(result["value_get"]))) + " (multi-player deals count the best player most).")
    if result["has_roster"]:
        gain = result["lineup_gain"]
        if abs(gain) < 0.3:
            parts.append("Your best lineup barely changes.")
        else:
            parts.append("Your best lineup gets about " + str(round(abs(gain), 1)) + " points per week "
                         + ("better." if gain > 0 else "worse."))
        needs = []
        for pos in SLOT_ORDER:
            before = result["grades_before"][pos]["label"]
            after = result["grades_after"][pos]["label"]
            if before != after:
                needs.append(pos + " goes from " + before + " to " + after)
        if len(needs) > 0:
            parts.append("Team balance: " + "; ".join(needs) + ".")
    diff = result["playoff_sos_get"] - result["playoff_sos_give"]
    if abs(diff) >= 0.03:
        parts.append("The fantasy-playoff schedule (Weeks 15-17) is " + ("easier" if diff > 0 else "tougher") + " for the players you get.")
    return " ".join(parts)


def rank_for_week(ids, df):
    # Start/sit ordering: expected points next game (median times chance of playing)
    part = df.loc[ids].sort_values("next_exp", ascending=False)
    return part


def start_sit_text(part):
    rows = [r for _, r in part.iterrows()]
    if len(rows) < 2:
        return ""
    top = rows[0]
    second = rows[1]
    if top["next_exp"] <= 0:
        return "Nobody here has a game or is available next week."
    diff = top["next_exp"] - second["next_exp"]
    if diff >= 1.0:
        text = ("Start " + top["name"] + ": " + str(round(top["next_exp"], 1)) + " typical points vs "
                + str(round(second["next_exp"], 1)) + " for " + second["name"] + " (+" + str(round(diff, 1)) + ").")
    else:
        text = "Toss-up: " + top["name"] + " and " + second["name"] + " are within " + str(round(diff, 1)) + " points."
    playing = [r for r in rows if r["next_exp"] > 0]
    safest = min(playing, key=lambda r: r["next_bust_pct"])
    upside = max(playing, key=lambda r: r["next_boom_pct"])
    text += (" Safest: " + safest["name"] + " (" + str(int(round(safest["next_bust_pct"]))) + "% bust below "
             + str(round(safest["next_bust_thr"], 1)) + " pts).")
    if upside["name"] != safest["name"] or len(playing) > 1:
        text += (" Most upside: " + upside["name"] + " (" + str(int(round(upside["next_boom_pct"]))) + "% boom at "
                 + str(round(upside["next_boom_thr"], 1)) + "+ pts).")
    return text
