# engine/model.py
# The math layer. Takes the CSV data plus league settings and builds one
# table with a projection, trade value, and triggered framework rules per player.

import datetime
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


def blend3(recent, season, prior):
    # 60% recent / 40% season. If one is missing, use what exists. If this season is missing, use last season.
    base = np.where(season.notna(), season, prior)
    mixed = np.where(recent.notna() & season.notna(),
                     settings.RECENT_WEIGHT * recent + settings.SEASON_WEIGHT * season, base)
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
                weight_ros = 1.0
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

    t = data["players"].copy()
    t = t[t["position"].isin(SKILL)].rename(columns={"gsis_id": "player_id"}).set_index("player_id")
    t = t.join(recent).join(season).join(prior)
    t["team_clean"] = t["team"].apply(clean_team)

    # blended (60/40) versions of the key metrics
    for name in ["ppg", "tgt_share", "tgt_pg", "carries_pg", "rz_tgt_pg", "inside10_pg",
                 "snap", "rush_ypg", "attempts_pg"]:
        t["b_" + name] = blend3(t["r_" + name], t["s_" + name], t["p_" + name])
    t["ppt"] = np.where(t["s_targets"] > 0, t["s_rec_pts"] / t["s_targets"], t["p_rec_pts"] / t["p_targets"])
    t["ppc"] = np.where(t["s_carries"] > 0, t["s_rush_pts"] / t["s_carries"], t["p_rush_pts"] / t["p_carries"])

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

    qb_conc = qb_concentration(weekly)
    series = {}
    ordered = weekly.sort_values(["season", "week"])
    for pid, grp in ordered.groupby("player_id"):
        series[pid] = list(grp["pts"].tail(12))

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

        # ---- base points per game, with small-sample protection
        bucket = draft_bucket(p["draft_number"])
        if games_prior >= settings.SMALL_SAMPLE_GAMES and p["p_ppg"] == p["p_ppg"]:
            prior_ppg = p["p_ppg"]
            prior_label = "last season"
        else:
            prior_ppg = settings.ROOKIE_PRIOR_PPG[pos][bucket]
            prior_label = "draft-capital baseline"
        cur_ppg = safe(p["b_ppg"], np.nan)
        if games_cur == 0 or cur_ppg != cur_ppg:
            base_ppg = prior_ppg
            if games_cur == 0:
                rules.append("No games this season: projection uses " + prior_label)
        else:
            weight = min(1.0, games_cur / settings.SMALL_SAMPLE_GAMES)
            base_ppg = weight * cur_ppg + (1 - weight) * prior_ppg
            if weight < 1:
                rules.append("Small sample (" + str(int(games_cur)) + " games): " + str(int(round(weight * 100)))
                             + "% this season, rest " + prior_label)

        share = safe(p["b_tgt_share"])
        snap = safe(p["b_snap"])
        tgt_pg = safe(p["b_tgt_pg"])
        carries_pg = safe(p["b_carries_pg"])
        ts = team_stats.get(team, {})

        fw = 0.0
        floor_adj = 0.0
        ceil_adj = 0.0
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
            producing = base_ppg >= settings.ALPHA_MIN_PPG[pos] and base_ppg >= top_other_ppg - 0.5

            start = settings.CONSOLIDATION_START * scale
            full = settings.CONSOLIDATION_FULL * scale
            share_score = clip((share - start) / (full - start), 0, 1)
            gap_score = clip((share - second - 0.04) / 0.10, 0, 1)
            core = 0.7 * share_score + 0.3 * gap_score
            if not producing and core > 0:
                core = core * settings.NO_PRODUCTION_PENALTY
                if share_score > 0.5:
                    rules.append("Alpha-sized share (" + str(int(round(share * 100))) + "%) but production ("
                                 + str(round(base_ppg, 1)) + " ppg) does not back it up: bonus cut in half")
            qf = qb_factor.get(team, 0.5)
            consolidation = core * (0.5 + 0.5 * qf)
            if share < settings.ALPHA_SHARE * scale:
                cannibalization = (0.7 * clip((top2 - settings.CANNIB_START) / settings.CANNIB_RANGE, 0, 1)
                                   + 0.3 * clip((viable - 2) / 2, 0, 1))
            fw += settings.CONSOLIDATION_MEDIAN_BOOST * consolidation - settings.CANNIBALIZATION_MEDIAN_PENALTY * cannibalization
            floor_adj += settings.CONSOLIDATION_FLOOR_BOOST * consolidation - settings.CANNIBALIZATION_FLOOR_PENALTY * cannibalization
            ceil_adj += settings.CONSOLIDATION_CEIL_BOOST * consolidation
            if consolidation >= 0.25:
                rules.append("Target Consolidation +" + str(round(settings.CONSOLIDATION_MEDIAN_BOOST * consolidation * 100, 1))
                             + "%: " + str(int(round(share * 100))) + "% target share, "
                             + str(int(round(second * 100))) + "% for next option, QB environment "
                             + str(int(round(qf * 100))) + "/100")
            if cannibalization >= 0.15:
                rules.append("Target Cannibalization -" + str(round(settings.CANNIBALIZATION_MEDIAN_PENALTY * cannibalization * 100, 1))
                             + "%: top two teammates hold " + str(int(round(top2 * 100))) + "% of targets, "
                             + str(viable) + " viable options")
            elif share >= settings.ALPHA_SHARE * scale and second >= 0.18:
                rules.append("Cannibalization overridden: " + str(int(round(share * 100))) + "% share beats a crowded room")

        # ---- TE (non-elite): red zone and routes proxy
        if pos == "TE" and not te_elite:
            role = (0.6 * clip(safe(p["b_rz_tgt_pg"]) / settings.TE_RZ_FULL, 0, 1)
                    + 0.4 * clip((snap - 0.6) / 0.3, 0, 1))
            fw += settings.TE_ROLE_ADJ * (role - 0.5) * 2
            floor_adj -= settings.TE_FLOOR_PENALTY
            rules.append("TE role score " + str(int(round(role * 100))) + "/100: "
                         + str(round(safe(p["b_rz_tgt_pg"]), 2)) + " red-zone targets/gm, "
                         + str(int(round(snap * 100))) + "% snaps (touchdown-dependent floor)")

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
            floor_adj += settings.RB_FLOOR_PASSCATCH_BOOST * catch
            if usage >= 0.65:
                rules.append("RB workload lock " + str(int(round(usage * 100))) + "/100: "
                             + str(int(round(snap * 100))) + "% snaps, "
                             + str(round(safe(p["b_inside10_pg"]), 1)) + " inside-10 carries/gm, "
                             + str(int(round(share * 100))) + "% target share")
            elif usage <= 0.30:
                rules.append("RB thin role " + str(int(round(usage * 100))) + "/100: limited snaps and goal-line work")
            if age == age and age >= settings.RB_AGE_LIMIT and safe(p["career_touches"]) >= settings.RB_CAREER_TOUCHES_LIMIT:
                touches_pg = carries_pg + tgt_pg
                exempt = (touches_pg >= settings.RB_WORKHORSE_TOUCHES
                          or (share >= settings.RB_RECEIVING_EXEMPT[0] and snap >= settings.RB_RECEIVING_EXEMPT[1]))
                if exempt:
                    rules.append("Age fade waived (outlier workload): age " + str(int(age)) + ", "
                                 + str(round(touches_pg, 1)) + " touches/gm")
                else:
                    fw -= settings.RB_AGE_PENALTY
                    rules.append("Aging RB fade -" + str(int(settings.RB_AGE_PENALTY * 100)) + "%: age " + str(int(age))
                                 + ", " + str(int(p["career_touches"])) + " career touches, no locked-in role")

        # ---- QB rushing floor and volume
        if pos == "QB":
            rush = safe(p["b_rush_ypg"])
            boost = settings.QB_RUSH_FLOOR_BOOST * clip(
                (rush - settings.QB_RUSH_FLOOR_START) / (settings.QB_RUSH_FLOOR_FULL - settings.QB_RUSH_FLOOR_START), 0, 1)
            floor_adj += boost
            volume = clip((safe(ts.get("dropbacks_pg"), 34) - 30) / 10, 0, 1)
            fw += settings.QB_VOLUME_ADJ * (volume - 0.5) * 2
            if rush >= 30:
                rules.append("Rushing floor: " + str(int(round(rush))) + " rush yds/gm adds +" + str(int(round(boost * 100))) + " pts of floor ratio")
            if volume >= 0.75:
                rules.append("High pass volume: " + str(round(safe(ts.get("dropbacks_pg")), 1)) + " dropbacks/gm")

        # ---- second-year boost and PPR volume (pass catchers)
        if pos in ("WR", "TE") and years_exp == 1:
            rising = safe(p["r_ppg"], 0) >= safe(p["s_ppg"], 0)
            boost = settings.SECOND_YEAR_BOOST if rising else settings.SECOND_YEAR_BOOST_NO_TREND
            fw += boost
            rules.append("Second-year boost +" + str(int(round(boost * 100))) + "%" + (" (trending up)" if rising else ""))
        if pos in ("WR", "TE", "RB") and league["ppr"] > 0 and tgt_pg >= settings.PPR_VOLUME_TARGETS:
            boost = settings.PPR_VOLUME_BOOST * league["ppr"]
            fw += boost
            rules.append("High-volume pass catcher in reception scoring +" + str(round(boost * 100, 1)) + "% (" + str(round(tgt_pg, 1)) + " targets/gm)")

        # ---- outlier protection, then cap
        is_outlier = rank_ppg.get(pid, 999) <= settings.OUTLIER_RANK[pos]
        if fw < -0.01 and is_outlier:
            fw = fw * settings.OUTLIER_DAMPEN
            rules.append("Outlier protection: top-" + str(settings.OUTLIER_RANK[pos]) + " producer, penalties cut in half")
        fw = clip(fw, -settings.MAX_FRAMEWORK_SWING, settings.MAX_FRAMEWORK_SWING)
        fw_mult = 1 + fw
        base_mean = base_ppg * fw_mult

        # ---- floor and ceiling ratios from the player's own weekly spread
        values = series.get(pid, [])
        floor_ratio = settings.FLOOR_RATIO_BASE[pos]
        ceil_ratio = settings.CEIL_RATIO_BASE[pos]
        if len(values) >= 4:
            med = float(np.median(values))
            if med >= 2:
                w = len(values) / (len(values) + settings.RATIO_SAMPLE_K)
                floor_ratio = w * (np.percentile(values, 15) / med) + (1 - w) * floor_ratio
                ceil_ratio = w * (np.percentile(values, 90) / med) + (1 - w) * ceil_ratio
        floor_ratio = clip(floor_ratio + floor_adj, 0.15, 0.95)
        ceil_ratio = clip(ceil_ratio + ceil_adj, 1.10, settings.CEIL_RATIO_MAX)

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
        games_sched = 0
        ir_games_left = settings.IR_GAMES_OUT if status == "IR" else 0
        next_info = None
        playoff_ratios = []
        for week in range(next_week, settings.FANTASY_END_WEEK + 1):
            f = week_factor(pos, team, week, sched, def_ratio)
            if f is None:
                plan.append({"week": week, "opp": "BYE", "median": 0.0, "floor": 0.0, "ceiling": 0.0, "avail": 0.0, "notes": ""})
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
            mean_w = (base_mean + bump) * mult
            median_w = mean_w * settings.MEDIAN_FACTOR
            avail = 1.0
            if week == next_week and status in settings.STATUS_AVAILABILITY:
                avail = settings.STATUS_AVAILABILITY[status]
            if ir_games_left > 0:
                avail = 0.0
                ir_games_left -= 1
            if status == "IR" and week == next_week:
                avail = 0.0
            ros_total += mean_w * avail * (1 - settings.INJURY_VALUE_HAIRCUT * risk_base / 100)
            if week >= 15:
                playoff_ratios.append(f["ratio"])
            entry = {"week": week, "opp": ("vs " if f["home"] == 1 else "@ ") + str(f["opp"]),
                     "median": median_w, "floor": median_w * floor_ratio, "ceiling": median_w * ceil_ratio,
                     "avail": avail, "notes": "; ".join(notes)}
            plan.append(entry)
            if week == next_week:
                next_info = entry

        playoff_sos = float(np.mean(playoff_ratios)) if len(playoff_ratios) > 0 else 1.0
        if next_info is None:
            next_median, next_floor, next_ceiling, next_avail, next_opp, next_notes = 0.0, 0.0, 0.0, 0.0, "BYE", ""
        else:
            next_median = next_info["median"]
            next_floor = next_info["floor"]
            next_ceiling = next_info["ceiling"]
            next_avail = next_info["avail"]
            next_opp = next_info["opp"]
            next_notes = next_info["notes"]

        # ---- consensus
        c = cons_map.get(clean_name(name) + "|" + pos)

        trend = np.nan
        if safe(p["s_ppg"]) > 0 and p["r_ppg"] == p["r_ppg"]:
            trend = p["r_ppg"] / p["s_ppg"] - 1

        rows.append({
            "player_id": pid, "name": name, "team": team, "position": pos, "status": status,
            "injury": injury_detail.get(pid, ""), "age": age, "years_exp": years_exp,
            "base_ppg": base_ppg, "fw_mult": fw_mult, "consolidation": consolidation,
            "cannibalization": cannibalization, "rules": rules,
            "floor_ratio": floor_ratio, "ceil_ratio": ceil_ratio,
            "next_opp": next_opp, "next_median": next_median, "next_floor": next_floor,
            "next_ceiling": next_ceiling, "next_avail": next_avail, "next_notes": next_notes,
            "next_exp": next_median * next_avail,
            "ros_total": ros_total, "games_sched": games_sched,
            "exp_ppg_ros": ros_total / games_sched if games_sched > 0 else 0.0,
            "playoff_sos": playoff_sos, "bye_week": bye_weeks[0] if len(bye_weeks) > 0 else 0,
            "injury_risk": risk_now, "injury_risk_base": risk_base,
            "tgt_share": share, "tgt_pg": tgt_pg, "carries_pg": carries_pg, "snap": snap,
            "rz_tgt_pg": safe(p["b_rz_tgt_pg"]), "inside10_pg": safe(p["b_inside10_pg"]),
            "rush_ypg": safe(p["b_rush_ypg"]), "ppg_recent": p["r_ppg"], "ppg_season": p["s_ppg"],
            "games_cur": games_cur, "trend": trend, "plan": plan,
            "ecr": c["ecr"] if c else np.nan, "ecr_pos_rank": c["ecr_pos_rank"] if c else np.nan,
            "owned": c["player_owned_avg"] if c else np.nan,
            "headshot": p["headshot_url"],
        })

    df = pd.DataFrame(rows).set_index("player_id")
    df = df[(df["base_ppg"] >= 2.5) | df["ecr"].notna()]

    # ---- replacement level, value over replacement, trade value score
    slots = starter_slots(league)
    repl = {}
    for pos in SKILL:
        part = df[(df["position"] == pos) & (df["games_sched"] > 0)].sort_values("exp_ppg_ros", ascending=False)
        n = max(1, int(round(slots[pos])))
        repl[pos] = float(part["exp_ppg_ros"].iloc[min(n, len(part)) - 1]) if len(part) > 0 else 0.0
    df["vorp"] = df.apply(lambda r: r["ros_total"] - repl[r["position"]] * r["games_sched"], axis=1)
    top = max(df["vorp"].max(), 1.0)
    df["trade_value"] = (1 + 99 * df["vorp"] / top).clip(lower=1, upper=100).round(0)

    df["ros_rank"] = df.groupby("position")["ros_total"].rank(ascending=False, method="first")
    live = df[df["next_exp"] > 0]
    df["week_rank"] = live.groupby("position")["next_exp"].rank(ascending=False, method="first")
    df["edge_gap"] = df["ecr_pos_rank"] - df["week_rank"]
    df["edge"] = ""
    for pid, r in df.iterrows():
        gap = r["edge_gap"]
        if gap == gap and abs(gap) >= settings.EDGE_GAP[r["position"]] and min(r["ecr_pos_rank"], r["week_rank"]) <= 36:
            direction = "higher" if gap > 0 else "lower"
            text = ("Framework Edge: we rank " + r["position"] + str(int(r["week_rank"])) + " this week, consensus has "
                    + r["position"] + str(int(r["ecr_pos_rank"])) + " (we are " + direction + ")")
            if abs(gap) >= settings.EDGE_NEWS_GAP:
                text += ". Gap this large usually means consensus knows injury or role news that our data does not yet. Check the latest report."
            df.loc[pid, "edge"] = text

    # ---- headline verdicts
    headlines = []
    for pid, r in df.iterrows():
        n = slots[r["position"]]
        rank = r["ros_rank"]
        if r["status"] == "IR":
            tier = "Injured reserve: stash only"
        elif rank <= 0.5 * n:
            tier = "Elite starter"
        elif rank <= n:
            tier = "Solid starter"
        elif rank <= 1.5 * n:
            tier = "Flex or bench depth"
        else:
            tier = "Waiver-level"
        if r["trend"] == r["trend"] and r["trend"] >= 0.15 and r["games_cur"] >= 3:
            tier += ", trending up"
        elif r["trend"] == r["trend"] and r["trend"] <= -0.15 and r["games_cur"] >= 3:
            tier += ", trending down"
        reason = r["rules"][0] if len(r["rules"]) > 0 else "Production and role match his recent results"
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
    # Compact facts handed to the LLM. The model may only use these numbers.
    card = {
        "name": r["name"], "team": r["team"], "pos": r["position"], "status": r["status"] or "healthy",
        "next_opponent": r["next_opp"],
        "next_week_floor_median_ceiling": [round(r["next_floor"], 1), round(r["next_median"], 1), round(r["next_ceiling"], 1)],
        "trade_value_1_to_100": int(r["trade_value"]), "ros_position_rank": int(r["ros_rank"]),
        "injury_risk_0_to_100": int(round(r["injury_risk"])), "bye_week": int(r["bye_week"]),
        "playoff_schedule_ratio": round(r["playoff_sos"], 2),
        "target_share": round(r["tgt_share"], 3), "snap_share": round(r["snap"], 2),
        "framework_rules": r["rules"][:5], "framework_edge": r["edge"],
        "headline": r["headline"],
    }
    if r["next_notes"]:
        card["next_week_notes"] = r["next_notes"]
    return card
