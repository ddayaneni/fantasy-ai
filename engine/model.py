# engine/model.py
# The math layer. Takes the CSV data plus league settings and builds one
# table with a projection, trade value, and triggered framework rules per player.

import datetime
import math
import numpy as np
import pandas as pd

import settings
from engine.utils import clip, clean_name, clean_team, safe

SKILL = ["QB", "RB", "WR", "TE"]


# ---------------------------------------------------------------- league

def make_league(ppr=1.0, pass_td=4, teams=12, qb=1, rb=2, wr=2, te=1, flex=1, superflex=0):
    return {"ppr": ppr, "pass_td": pass_td, "teams": teams, "qb": qb, "rb": rb,
            "wr": wr, "te": te, "flex": flex, "superflex": superflex}


def starter_slots(league):
    # How many players at each position are starters across the whole league
    teams = league["teams"]
    flex = league["flex"]
    sf = league["superflex"]
    slots = {}
    slots["QB"] = teams * (league["qb"] + sf * settings.SUPERFLEX_QB_SHARE)
    for pos in ["RB", "WR", "TE"]:
        split = settings.FLEX_SPLIT[pos]
        slots[pos] = teams * (league[pos.lower()] + flex * split
                              + sf * (1 - settings.SUPERFLEX_QB_SHARE) * split)
    return slots


# ---------------------------------------------------------------- scoring and windows

def add_points(weekly, league):
    weekly = weekly.copy()
    weekly["rec_pts"] = (weekly["receptions"] * league["ppr"] + weekly["receiving_yards"] * 0.1
                         + weekly["receiving_tds"] * 6)
    weekly["rush_pts"] = weekly["rushing_yards"] * 0.1 + weekly["rushing_tds"] * 6
    weekly["pts"] = (weekly["passing_yards"] * 0.04 + weekly["passing_tds"] * league["pass_td"]
                     - weekly["passing_interceptions"] * 2 + weekly["rec_pts"] + weekly["rush_pts"]
                     - weekly["fumbles_lost"] * 2 + weekly["two_pt"] * 2)
    # One monster game should not set a player's level. Projections use capped weekly scores,
    # while the floor/ceiling spread still uses the real (uncapped) scores.
    weekly["pts_raw"] = weekly["pts"]
    weekly["pts"] = weekly["pts"].clip(upper=weekly["position"].map(settings.WEEKLY_PTS_CAP))
    weekly["team_targets"] = weekly.groupby(["team", "season", "week"])["targets"].transform("sum")
    weekly["team_carries"] = weekly.groupby(["team", "season", "week"])["carries"].transform("sum")
    return weekly


def window_stats(weekly, season, week_low, week_high):
    part = weekly[(weekly["season"] == season) & (weekly["week"] >= week_low)
                  & (weekly["week"] <= week_high)]
    g = part.groupby("player_id")
    out = pd.DataFrame(index=g.size().index)
    out["games"] = g["week"].count()
    out["pts"] = g["pts"].sum()
    out["targets"] = g["targets"].sum()
    out["team_targets"] = g["team_targets"].sum()
    out["carries"] = g["carries"].sum()
    out["rz_targets"] = g["rz_targets"].sum()
    out["inside10"] = g["inside10_carries"].sum()
    out["attempts"] = g["attempts"].sum()
    out["rush_yards"] = g["rushing_yards"].sum()
    out["rec_pts"] = g["rec_pts"].sum()
    out["rush_pts"] = g["rush_pts"].sum()
    out["snap"] = g["snap_pct"].mean()
    out["ppg"] = out["pts"] / out["games"]
    out["tgt_share"] = out["targets"] / out["team_targets"].replace(0, np.nan)
    out["tgt_pg"] = out["targets"] / out["games"]
    out["carries_pg"] = out["carries"] / out["games"]
    out["rz_tgt_pg"] = out["rz_targets"] / out["games"]
    out["inside10_pg"] = out["inside10"] / out["games"]
    out["attempts_pg"] = out["attempts"] / out["games"]
    out["rush_ypg"] = out["rush_yards"] / out["games"]
    return out


def blend3(recent, season, prior, recent_games=None):
    # 60% recent / 40% season. If one is missing, use what exists. If this season is missing, use last season.
    # If he played only 1 or 2 of the last 4 games (injury), the recent window is a tiny sample, so it counts for less.
    base = np.where(season.notna(), season, prior)
    recent_weight = np.full(len(recent), settings.RECENT_WEIGHT)
    if recent_games is not None:
        scale = recent_games.fillna(0).apply(lambda g: settings.RECENT_SAMPLE_SCALE.get(int(g), 1.0))
        recent_weight = settings.RECENT_WEIGHT * scale.values
    mixed = np.where(recent.notna() & season.notna(),
                     recent_weight * recent + (1 - recent_weight) * season, base)
    return pd.Series(mixed, index=recent.index)


def draft_bucket(pick):
    if pick is None or pick != pick:
        return 4
    if pick <= 32:
        return 0
    if pick <= 64:
        return 1
    if pick <= 100:
        return 2
    if pick <= 170:
        return 3
    return 4


def qb_concentration(weekly):
    # How much of a QB's passing goes to his top target, averaged over team-seasons where he was the starter
    per = weekly.groupby(["team", "season", "player_id"])["targets"].sum().reset_index()
    per["share"] = per["targets"] / per.groupby(["team", "season"])["targets"].transform("sum")
    top = per.groupby(["team", "season"])["share"].max()
    qbs = weekly[weekly["position"] == "QB"].groupby(["player_id", "team", "season"])["attempts"].sum().reset_index()
    qbs = qbs[qbs["attempts"] >= 150]
    result = {}
    for pid, grp in qbs.groupby("player_id"):
        total = 0.0
        weight = 0.0
        for _, row in grp.iterrows():
            share = top.get((row["team"], row["season"]), np.nan)
            if share == share:
                total += share * row["attempts"]
                weight += row["attempts"]
        if weight > 0:
            result[pid] = total / weight
    return result


def normal_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def outcome_cdf(x, calibration):
    # Chance a game lands below a point, where x = ln(point / typical week) / how swingy the player is.
    # If we have a calibration table built from real past games (data/calibration.json), use it. It captures
    # things a simple bell curve misses, like benchings and partial games. Otherwise use a bell curve in log space.
    if calibration is not None and len(calibration.get("u", [])) > 5:
        return float(np.interp(x, calibration["u"], calibration["probs"], left=0.003, right=0.997))
    return normal_cdf(x)


def injury_risk(pos, age, missed_rate, status, include_status):
    risk = settings.INJURY_BASE[pos]
    if age == age and age > settings.INJURY_AGE_START:
        risk += (age - settings.INJURY_AGE_START) * settings.INJURY_AGE_STEP[pos]
    risk += missed_rate * settings.INJURY_MISSED_WEIGHT
    if include_status:
        if status == "IR":
            risk = 100
        elif status in settings.INJURY_STATUS_ADD:
            risk += settings.INJURY_STATUS_ADD[status]
    return clip(risk, 0, 100)


# ---------------------------------------------------------------- game environment

def week_factor(pos, team, week, sched, def_ratio):
    game = sched.get((team, week))
    if game is None:
        return None
    opp = game["opponent"]
    ratio = def_ratio.get((opp, pos), 1.0)
    matchup = clip(1 + settings.MATCHUP_WEIGHT * (ratio - 1), 0.90, 1.10)

    env = 1.0
    implied = game["implied_total"]
    if implied == implied and implied is not None:
        env = clip(1 + settings.TOTAL_SENSITIVITY * (implied - settings.LEAGUE_AVG_TEAM_TOTAL), 0.90, 1.12)

    script = 1.0
    spread = game["spread"]
    if spread == spread and spread is not None:
        if pos == "RB":
            script = clip(1 + settings.RB_SPREAD_SENS * (-spread), 0.94, 1.06)
        elif pos == "QB":
            script = clip(1 + settings.QB_SPREAD_SENS * spread, 0.97, 1.03)
        else:
            script = clip(1 + settings.PASS_SPREAD_SENS * spread, 0.96, 1.04)

    weather = 1.0
    flags = []
    wind = game["wind"]
    roof = str(game["roof"])
    if wind == wind and wind is not None and roof not in ("dome", "closed") and wind >= settings.WIND_FLAG_MPH:
        flags.append("High wind " + str(int(wind)) + " mph")
        if pos != "RB":
            weather = settings.WIND_PASS_PENALTY
    temp = game["temp"]
    if temp == temp and temp is not None and roof not in ("dome", "closed") and temp <= settings.COLD_FLAG_F:
        flags.append("Extreme cold " + str(int(temp)) + " F")

    combined = clip(matchup * env * script * weather, settings.ENV_MULT_RANGE[0], settings.ENV_MULT_RANGE[1])
    return {"mult": combined, "opp": opp, "home": game["home"],
            "ratio": ratio, "implied": implied, "spread": spread, "flags": flags}


# ---------------------------------------------------------------- injury redistribution

def redistribution(t, injury_status):
    # When a starter is out, part of his targets and carries move to healthy teammates.
    # "newness" avoids double counting: if he has already missed games, the recent stats of his
    # teammates already contain part of the boost.
    bump_next = {}
    bump_ros = {}
    for team, group in t.groupby("team_clean"):
        vacated_next = {"tgt": 0.0, "car": 0.0}
        vacated_ros = {"tgt": 0.0, "car": 0.0}
        vacated_ids = []
        for pid, p in group.iterrows():
            status = "IR" if p["status"] == "RES" else injury_status.get(pid, "")
            if status == "IR":
                weight_next = 1.0
                weight_ros = settings.IR_BUMP_ROS_WEIGHT   # injured players may come back, so only part of the boost lasts
            elif status in settings.STATUS_VACATE_WEIGHT:
                weight_next = settings.STATUS_VACATE_WEIGHT[status]
                weight_ros = 0.0
            else:
                continue
            if p["position"] not in ("WR", "TE", "RB"):
                continue
            vacated_ids.append(pid)
            played = clip(safe(p["r_games"]) / settings.RECENT_GAMES, 0, 1)
            newness = 1 - settings.RECENT_WEIGHT * (1 - played)
            tgt = safe(p["s_tgt_pg"], safe(p["p_tgt_pg"]))
            car = safe(p["s_carries_pg"], safe(p["p_carries_pg"])) if p["position"] == "RB" else 0.0
            vacated_next["tgt"] += weight_next * newness * tgt
            vacated_next["car"] += weight_next * newness * car
            vacated_ros["tgt"] += weight_ros * newness * tgt
            vacated_ros["car"] += weight_ros * newness * car
        if len(vacated_ids) == 0:
            continue
        healthy = group[~group.index.isin(vacated_ids)]
        healthy = healthy[healthy["status"] != "RES"]
        healthy = healthy[healthy["position"].isin(["WR", "TE", "RB"])]
        share_sum = healthy["b_tgt_share"].fillna(0).sum()
        carry_sum = healthy[healthy["position"] == "RB"]["b_carries_pg"].fillna(0).sum()
        for pid, p in healthy.iterrows():
            share = safe(p["b_tgt_share"])
            extra_t_next = settings.REDISTRIBUTE_TARGETS * vacated_next["tgt"] * (share / share_sum if share_sum > 0 else 0)
            extra_t_ros = settings.REDISTRIBUTE_TARGETS * vacated_ros["tgt"] * (share / share_sum if share_sum > 0 else 0)
            extra_c_next = 0.0
            extra_c_ros = 0.0
            if p["position"] == "RB" and carry_sum > 0:
                c_share = safe(p["b_carries_pg"]) / carry_sum
                extra_c_next = settings.REDISTRIBUTE_CARRIES * vacated_next["car"] * c_share
                extra_c_ros = settings.REDISTRIBUTE_CARRIES * vacated_ros["car"] * c_share
            ppt = clip(safe(p["ppt"], 1.4), 0.8, 2.6)
            ppc = clip(safe(p["ppc"], 0.8), 0.4, 1.2)
            bump_next[pid] = {"pts": extra_t_next * ppt + extra_c_next * ppc, "tgt": extra_t_next, "car": extra_c_next}
            bump_ros[pid] = extra_t_ros * ppt + extra_c_ros * ppc
    return bump_next, bump_ros


# ---------------------------------------------------------------- main model

def build_model(data, league):
    meta = data["meta"]
    cur = settings.CURRENT_SEASON
    last_week = meta["last_week"]
    next_week = meta["next_week"]
    first_recent = last_week - settings.RECENT_GAMES + 1

    weekly = add_points(data["weekly"], league)
    recent = window_stats(weekly, cur, first_recent, last_week).add_prefix("r_")
    season = window_stats(weekly, cur, 1, last_week).add_prefix("s_")
    prior = window_stats(weekly, cur - 1, 1, 18).add_prefix("p_")
    prior2 = window_stats(weekly, cur - 2, 1, 18).add_prefix("q_")

    t = data["players"].copy()
    t = t[t["position"].isin(SKILL)].rename(columns={"gsis_id": "player_id"}).set_index("player_id")
    t = t.join(recent).join(season).join(prior).join(prior2)
    t["team_clean"] = t["team"].apply(clean_team)

    # blended (60/40) versions of the key metrics
    for name in ["ppg", "tgt_share", "tgt_pg", "carries_pg", "rz_tgt_pg", "inside10_pg",
                 "snap", "rush_ypg", "attempts_pg"]:
        t["b_" + name] = blend3(t["r_" + name], t["s_" + name], t["p_" + name], t["r_games"])
    t["ppt"] = np.where(t["s_targets"] > 0, t["s_rec_pts"] / t["s_targets"], t["p_rec_pts"] / t["p_targets"])
    t["ppc"] = np.where(t["s_carries"] > 0, t["s_rush_pts"] / t["s_carries"], t["p_rush_pts"] / t["p_carries"])

    # track record over the last two seasons (the season before last counts a bit less)
    old_w = settings.TRACK_OLD_SEASON_WEIGHT
    t["track_g"] = t["p_games"].fillna(0) + old_w * t["q_games"].fillna(0)
    t["track_pts"] = t["p_pts"].fillna(0) + old_w * t["q_pts"].fillna(0)
    t["track_ppg"] = np.where(t["track_g"] > 0, t["track_pts"] / t["track_g"].replace(0, np.nan), np.nan)
    t["track_raw_games"] = t["p_games"].fillna(0) + t["q_games"].fillna(0)
    proven = {}
    for pos in SKILL:
        part = t[(t["position"] == pos) & (t["track_raw_games"] >= settings.PROVEN_MIN_GAMES)]
        ranks = part["track_ppg"].rank(ascending=False, method="first")
        for pid, value in ranks.items():
            if value <= settings.PROVEN_TOP[pos]:
                proven[pid] = value

    # lookups
    teams = data["teams"].copy()
    teams["team"] = teams["team"].apply(clean_team)
    team_stats = teams.set_index("team").to_dict("index")
    def_ratio = {}
    for _, row in teams.iterrows():
        for pos in SKILL:
            value = row.get("def_" + pos)
            if value == value:
                def_ratio[(row["team"], pos)] = value

    sched_df = data["schedule"].copy()
    sched_df["team"] = sched_df["team"].apply(clean_team)
    sched_df["opponent"] = sched_df["opponent"].apply(clean_team)
    sched = {}
    for _, row in sched_df.iterrows():
        sched[(row["team"], int(row["week"]))] = row.to_dict()
    team_weeks = {}
    for (team, week) in sched.keys():
        team_weeks.setdefault(team, []).append(week)

    inj = data["injuries"]
    injury_status = {}
    injury_detail = {}
    for _, row in inj.iterrows():
        status = row["report_status"] if row["report_status"] == row["report_status"] else ""
        injury_status[row["gsis_id"]] = status
        injury_detail[row["gsis_id"]] = row["report_primary_injury"] if row["report_primary_injury"] == row["report_primary_injury"] else ""

    cons = data["consensus"].copy()
    cons["key"] = cons["player_name"].apply(clean_name) + "|" + cons["pos"]
    cons = cons.drop_duplicates(subset="key")
    cons["ecr_pos_rank"] = cons.groupby("pos")["ecr"].rank(method="first")
    cons_map = cons.set_index("key").to_dict("index")
    # second chance for name differences: same last name, same position, same team, first names start alike
    cons_loose = {}
    for key, row in cons_map.items():
        parts = key.split("|")[0].split(" ")
        cons_loose.setdefault(parts[-1] + "|" + key.split("|")[1] + "|" + clean_team(row["team"]), []).append((parts[0], row))

    qb_conc = qb_concentration(weekly)
    calibration = data.get("calibration")
    # Your own calls (analyst_overrides.csv): a percent change to a player's baseline, shown in the app as an "Analyst call"
    analyst = {}
    overrides = data.get("overrides")
    if overrides is not None:
        for _, row in overrides.iterrows():
            try:
                analyst[clean_name(row["name"]) + "|" + str(row["position"]).strip().upper()] = (
                    float(row["adjust_pct"]) / 100.0, str(row.get("note", "") if row.get("note", "") == row.get("note", "") else ""))
            except Exception:
                continue
    series = {}
    usage_series = {}
    ordered = weekly.sort_values(["season", "week"])
    for pid, grp in ordered.groupby("player_id"):
        series[pid] = list(grp["pts_raw"].tail(12))
        if grp["position"].iloc[-1] == "QB":
            used = grp["attempts"]
        elif grp["position"].iloc[-1] == "RB":
            used = grp["carries"] + grp["targets"]
        else:
            used = grp["targets"]
        usage_series[pid] = list(used.tail(8))

    # primary QB per team and QB quality
    primary_qb = {}
    for pid, p in t[t["position"] == "QB"].iterrows():
        attempts = safe(p["r_attempts"], safe(p["s_attempts"]))
        team = p["team_clean"]
        if team not in primary_qb or attempts > primary_qb[team][0]:
            primary_qb[team] = (attempts, pid)
    qb_factor = {}
    qb_out = {}
    for team, (attempts, pid) in primary_qb.items():
        ts = team_stats.get(team, {})
        quality = clip((safe(ts.get("pass_epa"), -0.05) + 0.10) / 0.30, 0, 1)
        volume = clip((safe(ts.get("dropbacks_pg"), 34) - 30) / 10, 0, 1)
        conc = clip((qb_conc.get(pid, settings.LEAGUE_AVG_TOP1_SHARE) - 0.22) / 0.10, 0, 1)
        qb_factor[team] = 0.5 * quality + 0.3 * volume + 0.2 * conc
        qstatus = "IR" if t.loc[pid, "status"] == "RES" else injury_status.get(pid, "")
        qb_out[team] = qstatus in ("IR", "Out")

    # pass-catching rooms
    rooms = {}
    for pid, p in t.iterrows():
        if p["position"] in ("WR", "TE", "RB") and p["status"] != "RES":
            rooms.setdefault(p["team_clean"], []).append(
                {"pid": pid, "pos": p["position"], "share": safe(p["b_tgt_share"]), "ppg": safe(p["b_ppg"])})

    # production rank by position (used to protect outliers)
    rank_ppg = {}
    for pos in SKILL:
        part = t[(t["position"] == pos) & (t["s_games"].fillna(0) >= settings.OUTLIER_MIN_GAMES)]
        ranks = part["b_ppg"].rank(ascending=False, method="first")
        for pid, value in ranks.items():
            rank_ppg[pid] = value

    bump_next, bump_ros = redistribution(t, injury_status)

    today = datetime.date.today()
    rows = []
    for pid, p in t.iterrows():
        pos = p["position"]
        team = p["team_clean"]
        name = p["full_name"]
        rules = []

        status = "IR" if p["status"] == "RES" else injury_status.get(pid, "")
        age = np.nan
        if p["birth_date"] == p["birth_date"] and p["birth_date"] is not None:
            born = datetime.date.fromisoformat(str(p["birth_date"])[:10])
            age = (today - born).days / 365.25
        years_exp = safe(p["years_exp"])
        games_cur = safe(p["s_games"])
        games_prior = safe(p["p_games"])

        # ---- base points per game: this season blended with his track record
        bucket = draft_bucket(p["draft_number"])
        track_ppg = p["track_ppg"]
        track_raw = safe(p["track_raw_games"])
        has_track = track_raw >= settings.TRACK_MIN_GAMES and track_ppg == track_ppg
        cur_ppg = safe(p["b_ppg"], np.nan)
        rookie_ppg = settings.ROOKIE_PRIOR_PPG[pos][bucket]
        if games_cur == 0 or cur_ppg != cur_ppg:
            if has_track:
                base_ppg = track_ppg
                rules.append("No games this season yet, so the projection uses his last two seasons (" + str(round(track_ppg, 1)) + " points per game).")
            elif last_week >= settings.BENCH_AFTER_WEEK:
                base_ppg = settings.BENCH_PPG[pos]
                rules.append("Has not played this season, so he is treated as a backup until he shows a role.")
            else:
                base_ppg = rookie_ppg
                rules.append("No NFL games to go on yet, so the projection uses where he was drafted.")
        elif has_track:
            weight = games_cur / (games_cur + settings.TRACK_K)
            base_ppg = weight * cur_ppg + (1 - weight) * track_ppg
            if cur_ppg - track_ppg >= 3 and weight < 0.75:
                rules.append("Breakout not fully trusted yet: " + str(round(cur_ppg, 1)) + " points per game this year vs "
                             + str(round(track_ppg, 1)) + " over his last two seasons.")
            elif games_cur < settings.SMALL_SAMPLE_GAMES:
                rules.append("Only " + str(int(games_cur)) + " games this season, so his projection leans on his history ("
                             + str(round(track_ppg, 1)) + " points per game).")
        else:
            weight = games_cur / (games_cur + settings.SMALL_SAMPLE_K)
            base_ppg = weight * cur_ppg + (1 - weight) * rookie_ppg
            if weight < 0.85:
                rules.append("Young player with little NFL history (" + str(int(games_cur)) + " games), so his projection also leans on where he was drafted.")
        # analyst call: the owner's own judgment, applied openly and labeled
        call = analyst.get(clean_name(name) + "|" + pos)
        analyst_pct = 0.0
        if call is not None:
            analyst_pct = call[0]
            base_ppg = base_ppg * (1 + analyst_pct)
            rules.insert(0, "Analyst call: " + ("+" if analyst_pct >= 0 else "") + str(round(analyst_pct * 100, 1)) + "% to his baseline"
                         + (" (" + call[1] + ")" if call[1] != "" else "") + ".")
        # elite floor protection: proven producers cannot be dragged down by a small or noisy sample
        if pid in proven and has_track:
            floor_value = settings.PROVEN_FLOOR * track_ppg
            if base_ppg < floor_value:
                base_ppg = floor_value
                rules.append("Proven producer: one of the top " + str(settings.PROVEN_TOP[pos]) + " "
                             + pos + "s over two seasons, so a slow stretch will not sink his value.")

        share = safe(p["b_tgt_share"])
        snap = safe(p["b_snap"])
        tgt_pg = safe(p["b_tgt_pg"])
        carries_pg = safe(p["b_carries_pg"])
        ts = team_stats.get(team, {})

        fw = 0.0
        cv_adj = 0.0
        consolidation = 0.0
        cannibalization = 0.0

        # ---- WR / TE: consolidation vs cannibalization
        te_elite = pos == "TE" and share >= settings.TE_ELITE_SHARE
        if pos == "WR" or te_elite:
            scale = settings.TE_SHARE_SCALE if pos == "TE" else 1.0
            others = [r for r in rooms.get(team, []) if r["pid"] != pid]
            shares = sorted([r["share"] for r in others], reverse=True)
            top2 = sum(shares[:2])
            second = shares[0] if len(shares) > 0 else 0.0
            viable = 0
            for r in others:
                if r["share"] >= settings.VIABLE_SHARE[r["pos"]]:
                    viable += 1
            top_other_ppg = max([r["ppg"] for r in others]) if len(others) > 0 else 0.0
            producing = base_ppg >= settings.ALPHA_MIN_PPG[pos]
            if pos == "WR":
                producing = producing and base_ppg >= top_other_ppg - 0.5

            start = settings.CONSOLIDATION_START * scale
            full = settings.CONSOLIDATION_FULL * scale
            share_score = clip((share - start) / (full - start), 0, 1)
            gap_score = clip((share - second - 0.04) / 0.10, 0, 1)
            core = 0.7 * share_score + 0.3 * gap_score
            if not producing and core > 0:
                core = core * settings.NO_PRODUCTION_PENALTY
                if share_score > 0.5:
                    rules.append("Gets a big share of the targets (" + str(int(round(share * 100))) + "%) but only scores "
                                 + str(round(base_ppg, 1)) + " points per game, so the boost is cut in half.")
            qf = qb_factor.get(team, 0.5)
            consolidation = core * (0.5 + 0.5 * qf)
            if share < settings.ALPHA_SHARE * scale:
                cannibalization = (0.7 * clip((top2 - settings.CANNIB_START) / settings.CANNIB_RANGE, 0, 1)
                                   + 0.3 * clip((viable - 2) / 2, 0, 1))
            fw += settings.CONSOLIDATION_MEDIAN_BOOST * consolidation - settings.CANNIBALIZATION_MEDIAN_PENALTY * cannibalization
            cv_adj += settings.CANNIBALIZATION_CV_ADD * cannibalization - settings.CONSOLIDATION_CV_CUT * consolidation
            if consolidation >= 0.25:
                if qf >= 0.65:
                    qb_word = "a strong QB throwing a lot"
                elif qf >= 0.40:
                    qb_word = "an okay QB"
                else:
                    qb_word = "a weaker QB situation"
                if share - second >= 0.06:
                    lead = "Clear number one target: " + str(int(round(share * 100))) + "% of his team's targets (next best has "
                    lead += str(int(round(second * 100))) + "%)"
                else:
                    lead = ("One of his team's main targets: " + str(int(round(share * 100))) + "% of targets, but a teammate is close at "
                            + str(int(round(second * 100))) + "%")
                rules.append(lead + ", with " + qb_word + ". Boost +"
                             + str(round(settings.CONSOLIDATION_MEDIAN_BOOST * consolidation * 100, 1)) + "% and steadier weeks.")
            if cannibalization >= 0.15:
                rules.append("Crowded passing game: two teammates take " + str(int(round(top2 * 100))) + "% of the targets and "
                             + str(viable) + " others get real looks. Expect up-and-down weeks (-"
                             + str(round(settings.CANNIBALIZATION_MEDIAN_PENALTY * cannibalization * 100, 1)) + "%).")
            elif share >= settings.ALPHA_SHARE * scale and second >= 0.18:
                rules.append("Crowded offense, but his " + str(int(round(share * 100))) + "% share of targets is big enough that he is not penalized.")

        # ---- TE (non-elite): red zone and routes proxy
        if pos == "TE" and not te_elite:
            role = (0.6 * clip(safe(p["b_rz_tgt_pg"]) / settings.TE_RZ_FULL, 0, 1)
                    + 0.4 * clip((snap - 0.6) / 0.3, 0, 1))
            fw += settings.TE_ROLE_ADJ * (role - 0.5) * 2
            cv_adj += settings.TE_CV_ADD
            rules.append("Tight end role " + str(int(round(role * 100))) + "/100: "
                         + str(round(safe(p["b_rz_tgt_pg"]), 2)) + " red-zone targets per game and on the field for "
                         + str(int(round(snap * 100))) + "% of snaps. His scoring depends a lot on touchdowns, so his weeks swing more.")

        # ---- RB usage
        if pos == "RB":
            lo, hi = settings.RB_SNAP_RANGE
            snap_score = clip((snap - lo) / (hi - lo), 0, 1)
            goal = clip(safe(p["b_inside10_pg"]) / settings.RB_INSIDE10_FULL, 0, 1)
            catch = clip(share / settings.RB_TARGET_SHARE_FULL, 0, 1)
            lo2, hi2 = settings.RB_OL_RUSH_SUCCESS
            line = clip((safe(ts.get("rush_success"), 0.42) - lo2) / (hi2 - lo2), 0, 1)
            usage = 0.35 * snap_score + 0.25 * goal + 0.25 * catch + 0.15 * line
            fw += settings.RB_USAGE_ADJ * (usage - 0.5) * 2
            cv_adj -= settings.RB_CV_CUT_PASSCATCH * catch
            if usage >= 0.65:
                rules.append("Workhorse role " + str(int(round(usage * 100))) + "/100: on the field for "
                             + str(int(round(snap * 100))) + "% of snaps, "
                             + str(round(safe(p["b_inside10_pg"]), 1)) + " goal-line carries per game, "
                             + str(int(round(share * 100))) + "% of his team's targets.")
            elif usage <= 0.30:
                rules.append("Thin role (" + str(int(round(usage * 100))) + "/100): not many snaps or goal-line carries.")
            if age == age and age >= settings.RB_AGE_LIMIT and safe(p["career_touches"]) >= settings.RB_CAREER_TOUCHES_LIMIT:
                touches_pg = carries_pg + tgt_pg
                exempt = (touches_pg >= settings.RB_WORKHORSE_TOUCHES
                          or (share >= settings.RB_RECEIVING_EXEMPT[0] and snap >= settings.RB_RECEIVING_EXEMPT[1]))
                if exempt:
                    rules.append("Age " + str(int(age)) + " usually means a fade, but " + str(round(touches_pg, 1))
                                 + " touches per game keeps him a workhorse, so no penalty.")
                else:
                    fw -= settings.RB_AGE_PENALTY
                    rules.append("Age " + str(int(age)) + " with " + str(int(p["career_touches"]))
                                 + " career touches and no locked-in role: -" + str(int(settings.RB_AGE_PENALTY * 100)) + "%.")

        # ---- QB rushing floor and volume
        if pos == "QB":
            rush = safe(p["b_rush_ypg"])
            cv_adj -= settings.QB_RUSH_CV_CUT * clip(
                (rush - settings.QB_RUSH_FLOOR_START) / (settings.QB_RUSH_FLOOR_FULL - settings.QB_RUSH_FLOOR_START), 0, 1)
            volume = clip((safe(ts.get("dropbacks_pg"), 34) - 30) / 10, 0, 1)
            fw += settings.QB_VOLUME_ADJ * (volume - 0.5) * 2
            if rush >= 30:
                rules.append("Runs a lot (about " + str(int(round(rush))) + " rushing yards per game), which gives him steadier weekly scores.")
            if volume >= 0.75:
                rules.append("His team throws a lot (" + str(round(safe(ts.get("dropbacks_pg")), 1)) + " pass plays per game).")

        # ---- second-year boost and PPR volume (pass catchers)
        if pos in ("WR", "TE") and years_exp == 1:
            rising = safe(p["r_ppg"], 0) >= safe(p["s_ppg"], 0)
            boost = settings.SECOND_YEAR_BOOST if rising else settings.SECOND_YEAR_BOOST_NO_TREND
            fw += boost
            rules.append("Second-year player" + (" on the rise" if rising else "") + ": +" + str(int(round(boost * 100))) + "%.")
        if pos in ("WR", "TE", "RB") and league["ppr"] > 0 and tgt_pg >= settings.PPR_VOLUME_TARGETS:
            boost = settings.PPR_VOLUME_BOOST * league["ppr"]
            fw += boost
            rules.append("Gets " + str(round(tgt_pg, 1)) + " targets per game, which is extra valuable when catches score points (+" + str(round(boost * 100, 1)) + "%).")

        # ---- outlier protection, then cap
        is_outlier = rank_ppg.get(pid, 999) <= settings.OUTLIER_RANK[pos]
        if fw < -0.01 and is_outlier:
            fw = fw * settings.OUTLIER_DAMPEN
            rules.append("Top-" + str(settings.OUTLIER_RANK[pos]) + " producer at his position, so any penalty is cut in half.")
        fw = clip(fw, -settings.MAX_FRAMEWORK_SWING, settings.MAX_FRAMEWORK_SWING)
        fw_mult = 1 + fw
        base_mean = base_ppg * fw_mult

        # ---- how swingy is he? (spread of weekly scores, steadiness of targets and touches, and framework rules)
        values = series.get(pid, [])
        cv = settings.CV_BASE[pos]
        if len(values) >= 4 and float(np.mean(values)) >= 2:
            w_s = len(values) / (len(values) + settings.CV_SAMPLE_K)
            cv = w_s * (float(np.std(values, ddof=1)) / float(np.mean(values))) + (1 - w_s) * cv
        used = usage_series.get(pid, [])
        if len(used) >= 4 and float(np.mean(used)) >= 1:
            usage_cv = float(np.std(used, ddof=1)) / float(np.mean(used))
            cv = cv * clip(1 + settings.USAGE_CV_WEIGHT * (usage_cv - settings.USAGE_CV_BASE[pos]),
                           settings.USAGE_CV_CLIP[0], settings.USAGE_CV_CLIP[1])
        cv = clip(cv + cv_adj, settings.CV_MIN, settings.CV_MAX)
        sigma = math.sqrt(math.log(1 + cv * cv))
        # a player with a few huge games has a typical week well below his average week
        median_factor = settings.MEDIAN_FACTOR
        if len(values) >= 6 and float(np.mean(values)) >= 2:
            w = len(values) / (len(values) + settings.RATIO_SAMPLE_K)
            median_factor = clip(w * (float(np.median(values)) / float(np.mean(values))) + (1 - w) * settings.MEDIAN_FACTOR, 0.82, 1.0)
        cal = None
        if calibration is not None:
            cal = calibration["tables"].get(pos) or calibration["tables"].get("ALL")
        median_factor = median_factor * (cal["median_scale"] if cal is not None else 1.0)

        # ---- consensus (used only to spot news we cannot see, and for the "us vs experts" note)
        c = cons_map.get(clean_name(name) + "|" + pos)
        if c is None:
            mine = clean_name(name).split(" ")
            for first, row in cons_loose.get(mine[-1] + "|" + pos + "|" + team, []):
                if first.startswith(mine[0]) or mine[0].startswith(first):
                    c = row
        news_doubt = False
        if (c is not None and c["ecr_pos_rank"] >= settings.NEWS_DEEP_RANK[pos] and base_mean >= settings.NEWS_MIN_PPG[pos]
                and status != "IR"):
            news_doubt = True
            rules.insert(0, "Heads up: the experts rank him much lower than his stats suggest. He may be inactive, benched, or in a new role. Check the latest news.")

        # ---- injury risk
        team_games = safe(ts.get("games"), last_week)
        possible = team_games + (17 if years_exp >= 1 else 0)
        played = games_cur + games_prior
        missed_rate = clip(1 - played / possible, 0, 1) if possible > 0 else 0
        risk_base = injury_risk(pos, age, missed_rate, status, False)
        risk_now = injury_risk(pos, age, missed_rate, status, True)

        # ---- week by week plan
        bye_weeks = [w for w in range(1, 19) if w not in team_weeks.get(team, [])]
        plan = []
        ros_total = 0.0
        ros_healthy = 0.0
        games_sched = 0
        ir_games_left = settings.IR_GAMES_OUT if status == "IR" else 0
        next_info = None
        playoff_ratios = []
        for week in range(next_week, settings.FANTASY_END_WEEK + 1):
            f = week_factor(pos, team, week, sched, def_ratio)
            if f is None:
                plan.append({"week": week, "opp": "BYE", "median": 0.0, "bust_thr": 0.0, "boom_thr": 0.0, "bust_pct": 0.0,
                         "boom_pct": 0.0, "avail": 0.0, "notes": ""})
                continue
            games_sched += 1
            mult = f["mult"]
            bump = 0.0
            notes = list(f["flags"])
            if week == next_week:
                b = bump_next.get(pid)
                if b is not None and b["pts"] > 0.05:
                    bump = b["pts"]
                    notes.append("Vacated volume: +" + str(round(b["tgt"], 1)) + " tgt, +" + str(round(b["car"], 1)) + " carries")
                if qb_out.get(team) and pos in ("WR", "TE"):
                    mult = mult * (1 - settings.QB_OUT_PENALTY)
                    notes.append("Starting QB out")
            else:
                bump = bump_ros.get(pid, 0.0)
            bump = min(bump, settings.MAX_BUMP_SHARE[pos] * base_mean, settings.MAX_BUMP_POINTS[pos])
            if not has_track and games_cur < settings.SMALL_SAMPLE_GAMES + 2:
                bump = bump * settings.YOUNG_BUMP_TRUST          # a young player's new role is less certain
            # rule boosts and matchup boosts together cannot lift a week more than MAX_TOTAL_SWING above his base level
            mean_w = min((base_mean + bump) * mult, (base_ppg + bump) * settings.MAX_TOTAL_SWING)
            median_w = mean_w * median_factor
            avail = 1.0
            if week == next_week and status in settings.STATUS_AVAILABILITY:
                avail = settings.STATUS_AVAILABILITY[status]
            if news_doubt:
                avail = avail * (settings.NEWS_DOUBT_NEXT if week == next_week else settings.NEWS_DOUBT_ROS)
            if ir_games_left > 0:
                avail = 0.0
                ir_games_left -= 1
            if status == "IR" and week == next_week:
                avail = 0.0
            ros_total += mean_w * avail * (1 - settings.INJURY_VALUE_HAIRCUT * risk_base / 100)
            ros_healthy += mean_w * (1 - settings.INJURY_VALUE_HAIRCUT * risk_base / 100)
            if week >= 15:
                playoff_ratios.append(f["ratio"])
            # bust and boom lines scale with this week's typical score; higher-scoring games are a bit steadier
            sigma_w = sigma
            if f["implied"] == f["implied"] and f["implied"] is not None:
                sigma_w = sigma * clip(1 + settings.ENV_CV_SENS * (settings.LEAGUE_AVG_TEAM_TOTAL - f["implied"]), 0.95, 1.06)
            bust_thr = settings.BUST_FRAC[pos] * median_w
            boom_thr = settings.BOOM_FRAC[pos] * median_w
            bust_pct = 100 * outcome_cdf(math.log(settings.BUST_FRAC[pos]) / sigma_w, cal)
            boom_pct = 100 * (1 - outcome_cdf(math.log(settings.BOOM_FRAC[pos]) / sigma_w, cal))
            entry = {"week": week, "opp": ("vs " if f["home"] == 1 else "@ ") + str(f["opp"]),
                     "median": median_w, "bust_thr": bust_thr, "boom_thr": boom_thr,
                     "bust_pct": bust_pct, "boom_pct": boom_pct,
                     "avail": avail, "notes": "; ".join(notes)}
            plan.append(entry)
            if week == next_week:
                next_info = entry

        playoff_sos = float(np.mean(playoff_ratios)) if len(playoff_ratios) > 0 else 1.0
        if next_info is None:
            next_median, next_avail, next_opp, next_notes = 0.0, 0.0, "BYE", ""
            next_bust_thr, next_boom_thr, next_bust_pct, next_boom_pct = 0.0, 0.0, 0.0, 0.0
        else:
            next_median = next_info["median"]
            next_bust_thr = next_info["bust_thr"]
            next_boom_thr = next_info["boom_thr"]
            next_bust_pct = next_info["bust_pct"]
            next_boom_pct = next_info["boom_pct"]
            next_avail = next_info["avail"]
            next_opp = next_info["opp"]
            next_notes = next_info["notes"]


        trend = np.nan
        if safe(p["s_ppg"]) > 0 and p["r_ppg"] == p["r_ppg"]:
            trend = p["r_ppg"] / p["s_ppg"] - 1

        rows.append({
            "player_id": pid, "name": name, "team": team, "position": pos, "status": status,
            "injury": injury_detail.get(pid, ""), "age": age, "years_exp": years_exp,
            "base_ppg": base_ppg, "fw_mult": fw_mult, "consolidation": consolidation,
            "cannibalization": cannibalization, "rules": rules,
            "cv": cv, "sigma": sigma,
            "next_opp": next_opp, "next_median": next_median, "next_bust_thr": next_bust_thr,
            "next_boom_thr": next_boom_thr, "next_bust_pct": next_bust_pct, "next_boom_pct": next_boom_pct,
            "next_avail": next_avail, "next_notes": next_notes,
            "next_exp": next_median * next_avail,
            "ros_total": ros_total, "games_sched": games_sched,
            "exp_ppg_ros": ros_total / games_sched if games_sched > 0 else 0.0,
            "exp_ppg_healthy": ros_healthy / games_sched if games_sched > 0 else 0.0,
            "playoff_sos": playoff_sos, "bye_week": bye_weeks[0] if len(bye_weeks) > 0 else 0,
            "injury_risk": risk_now, "injury_risk_base": risk_base,
            "tgt_share": share, "tgt_pg": tgt_pg, "carries_pg": carries_pg, "snap": snap,
            "rz_tgt_pg": safe(p["b_rz_tgt_pg"]), "inside10_pg": safe(p["b_inside10_pg"]),
            "rush_ypg": safe(p["b_rush_ypg"]), "ppg_recent": p["r_ppg"], "ppg_season": p["s_ppg"],
            "games_cur": games_cur, "trend": trend, "plan": plan,
            "ecr": c["ecr"] if c else np.nan, "ecr_pos_rank": c["ecr_pos_rank"] if c else np.nan,
            "owned": c["player_owned_avg"] if c else np.nan,
            "headshot": p["headshot_url"], "track_ppg": track_ppg,
            "draft_pick": p["draft_number"], "proven": pid in proven, "news_doubt": news_doubt,
            "analyst_pct": analyst_pct * 100,
        })

    df = pd.DataFrame(rows).set_index("player_id")
    df = df[(df["base_ppg"] >= 2.5) | (df["ecr"].notna() & (df["base_ppg"] >= 0.5))]

    # ---- replacement level, value over replacement, trade value score
    slots = starter_slots(league)
    repl = {}
    for pos in SKILL:
        part = df[(df["position"] == pos) & (df["games_sched"] > 0)].sort_values("exp_ppg_ros", ascending=False)
        n = max(1, int(round(slots[pos])))
        repl[pos] = float(part["exp_ppg_ros"].iloc[min(n, len(part)) - 1]) if len(part) > 0 else 0.0
    # Value is per-game quality times the weeks left. Bye weeks are shown as a flag instead of lowering value,
    # so a player with a bye still ahead is not ranked below a worse player who already had his.
    weeks_left = max(1, settings.FANTASY_END_WEEK - next_week + 1)
    df["vorp"] = df.apply(lambda r: max(0.0, r["exp_ppg_ros"] - repl[r["position"]]) * weeks_left, axis=1)
    # An injured star still has real trade value (he may return for the fantasy playoffs), so he keeps part of his healthy value
    healthy = df.apply(lambda r: max(0.0, r["exp_ppg_healthy"] - repl[r["position"]]) * weeks_left, axis=1)
    good_history = df["proven"] | (df["track_ppg"] >= df["position"].map(settings.POOL_STASH_PPG))
    stash_share = np.where(good_history, settings.IR_STASH_SHARE, settings.IR_STASH_SHARE_LOW)
    is_ir = df["status"] == "IR"
    df.loc[is_ir, "vorp"] = np.maximum(df.loc[is_ir, "vorp"], (stash_share * healthy)[is_ir.values])
    # Trade value (1 to 100) blends two views of the same question: how does he rank among ALL players
    # (a smooth curve that is flat at the very top and falls off steadily), and how big is his edge over a
    # replacement player (so a huge gap still shows). One outlier season can no longer squash everyone else.
    df["vorp_rank"] = df["vorp"].rank(ascending=False, method="first")
    ref = max(df["vorp"].sort_values(ascending=False).head(settings.VALUE_REF_TOP).mean(), 1.0)
    steps = ((df["vorp_rank"] - 1) / settings.VALUE_RANK_L).clip(lower=0)
    rank_part = 100 * np.exp(-(steps ** settings.VALUE_RANK_P))
    rank_part = rank_part.where(df["vorp"] > 0, 0.0)
    mag_part = 100 * (df["vorp"] / ref).clip(lower=0, upper=1) ** settings.VALUE_MAG_EXP
    blended = settings.VALUE_RANK_WEIGHT * rank_part + (1 - settings.VALUE_RANK_WEIGHT) * mag_part
    df["trade_value"] = blended.clip(lower=1, upper=100).round(0)

    df["ros_rank"] = df.groupby("position")["exp_ppg_ros"].rank(ascending=False, method="first")
    live = df[df["next_exp"] > 0]
    df["week_rank"] = live.groupby("position")["next_exp"].rank(ascending=False, method="first")
    df["edge_gap"] = df["ecr_pos_rank"] - df["week_rank"]
    df["edge"] = ""
    for pid, r in df.iterrows():
        gap = r["edge_gap"]
        if gap == gap and abs(gap) >= settings.EDGE_GAP[r["position"]] and min(r["ecr_pos_rank"], r["week_rank"]) <= 36:
            direction = "higher" if gap > 0 else "lower"
            text = ("Where we disagree with the experts: we have him at " + r["position"] + str(int(r["week_rank"]))
                    + " this week and they have him at " + r["position"] + str(int(r["ecr_pos_rank"]))
                    + " (we like him " + ("more" if gap > 0 else "less") + ").")
            if abs(gap) >= settings.EDGE_NEWS_GAP:
                text += " A gap this big usually means the experts know about an injury or role change we do not. Check the latest news."
            df.loc[pid, "edge"] = text

    # ---- fantasy-relevant pool (what the app shows in lists and search)
    pool = []
    for pid, r in df.iterrows():
        pos = r["position"]
        cap = settings.POOL_CAPS[pos]
        keep = False
        if r["ecr_pos_rank"] == r["ecr_pos_rank"] and r["ecr_pos_rank"] <= cap:
            keep = True
        has_role = (r["games_cur"] >= settings.POOL_MIN_GAMES or r["ecr"] == r["ecr"]
                    or (r["track_ppg"] == r["track_ppg"] and r["track_ppg"] >= settings.POOL_HISTORY_PPG))
        if r["status"] != "IR" and r["ros_rank"] <= cap and has_role:
            keep = True
        if r["status"] == "IR":
            high_pick = r["draft_pick"] == r["draft_pick"] and r["draft_pick"] <= 64 and r["years_exp"] <= 2
            good_history = r["track_ppg"] == r["track_ppg"] and r["track_ppg"] >= settings.POOL_STASH_PPG[pos]
            if high_pick or good_history or r["ecr"] == r["ecr"]:
                keep = True
        if (r["status"] != "IR" and pos != "QB" and r["games_cur"] >= settings.POOL_MIN_GAMES
                and (r["tgt_share"] >= settings.POOL_USAGE_TGT_SHARE or r["carries_pg"] >= settings.POOL_USAGE_CARRIES
                     or (r["snap"] >= settings.POOL_USAGE_SNAP and pos != "TE"))):
            keep = True
        pool.append(keep)
    df["in_pool"] = pool

    # ---- headline verdicts
    headlines = []
    for pid, r in df.iterrows():
        n = slots[r["position"]]
        rank = r["ros_rank"]
        if r["status"] == "IR":
            tier = "On injured reserve: stash only"
        elif rank <= 0.5 * n:
            tier = "Top-tier starter"
        elif rank <= n:
            tier = "Solid starter"
        elif rank <= 1.5 * n:
            tier = "Flex or bench depth"
        else:
            tier = "Waiver wire level"
        if r["trend"] == r["trend"] and r["trend"] >= 0.15 and r["games_cur"] >= 3:
            tier += ", getting hotter"
        elif r["trend"] == r["trend"] and r["trend"] <= -0.15 and r["games_cur"] >= 3:
            tier += ", cooling off"
        reason = r["rules"][0] if len(r["rules"]) > 0 else "His recent production and role back this up."
        headlines.append(tier + ". " + reason)
    df["headline"] = headlines

    return {"players": df, "league": league, "meta": meta, "repl": repl, "slots": slots,
            "weekly": weekly}


# ---------------------------------------------------------------- views

def waiver_radar(df, max_owned):
    part = df[df["owned"].notna() & (df["owned"] <= max_owned) & (df["games_sched"] > 0)]
    part = part[part["status"] != "IR"]
    return part.sort_values("vorp", ascending=False)


def player_card(r):
    # Compact facts handed to the AI. It may only use these numbers.
    card = {
        "name": r["name"], "team": r["team"], "pos": r["position"], "status": r["status"] or "healthy",
        "next_opponent": r["next_opp"],
        "next_week_typical_points": round(r["next_median"], 1),
        "bust_line_points": round(r["next_bust_thr"], 1), "bust_chance_percent": int(round(r["next_bust_pct"])),
        "boom_line_points": round(r["next_boom_thr"], 1), "boom_chance_percent": int(round(r["next_boom_pct"])),
        "trade_value_1_to_100": int(r["trade_value"]), "season_position_rank": int(r["ros_rank"]),
        "injury_risk_0_to_100": int(round(r["injury_risk"])), "bye_week": int(r["bye_week"]),
        "playoff_schedule_ratio": round(r["playoff_sos"], 2),
        "target_share": round(r["tgt_share"], 3), "snap_share": round(r["snap"], 2),
        "framework_rules": r["rules"][:5], "framework_edge": r["edge"],
        "headline": r["headline"],
    }
    if r["next_notes"]:
        card["next_week_notes"] = r["next_notes"]
    return card
