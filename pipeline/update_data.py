# pipeline/update_data.py
# Pulls free, open nflverse data and writes small CSV files into /data.
# Run by GitHub Actions on a schedule. No scraping, no API keys.

import os
import sys
import json
from datetime import datetime, timezone

import pandas as pd
import nflreadpy as nfl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import settings

DATA_DIR = os.path.join(ROOT, "data")
SKILL = ["QB", "RB", "WR", "TE"]


def seasons_list():
    first = settings.CURRENT_SEASON - settings.HISTORY_SEASONS + 1
    return list(range(first, settings.CURRENT_SEASON + 1))


def build_pbp_tables(seasons):
    # Play-by-play is big, so keep only the columns we need.
    cols = ["season", "week", "season_type", "posteam", "qb_dropback", "rush_attempt",
            "pass_attempt", "epa", "success", "sack", "yardline_100",
            "rusher_player_id", "receiver_player_id"]
    pbp = nfl.load_pbp(seasons=seasons).select(cols).to_pandas()
    pbp = pbp[pbp["season_type"] == "REG"]

    # Red-zone targets (inside the 20)
    passes = pbp[(pbp["pass_attempt"] == 1) & pbp["receiver_player_id"].notna()]
    rz_t = passes[passes["yardline_100"] <= 20]
    rz_t = rz_t.groupby(["season", "week", "receiver_player_id"]).size().reset_index(name="rz_targets")
    rz_t = rz_t.rename(columns={"receiver_player_id": "player_id"})

    # Red-zone carries and inside-the-10 carries
    rushes = pbp[(pbp["rush_attempt"] == 1) & pbp["rusher_player_id"].notna()]
    rz_c = rushes[rushes["yardline_100"] <= 20]
    rz_c = rz_c.groupby(["season", "week", "rusher_player_id"]).size().reset_index(name="rz_carries")
    rz_c = rz_c.rename(columns={"rusher_player_id": "player_id"})
    in10 = rushes[rushes["yardline_100"] <= 10]
    in10 = in10.groupby(["season", "week", "rusher_player_id"]).size().reset_index(name="inside10_carries")
    in10 = in10.rename(columns={"rusher_player_id": "player_id"})

    # Team offense table for the current season
    current = pbp[pbp["season"] == settings.CURRENT_SEASON]
    rows = []
    for team, grp in current.groupby("posteam"):
        games = grp["week"].nunique()
        dropbacks = grp[grp["qb_dropback"] == 1]
        runs = grp[grp["rush_attempt"] == 1]
        total_plays = len(dropbacks) + len(runs)
        rows.append({
            "team": team,
            "games": games,
            "dropbacks_pg": len(dropbacks) / games,
            "rushes_pg": len(runs) / games,
            "pass_rate": len(dropbacks) / total_plays if total_plays > 0 else 0.5,
            "pass_epa": dropbacks["epa"].mean(),
            "rush_epa": runs["epa"].mean(),
            "rush_success": runs["success"].mean(),
            "sack_rate": dropbacks["sack"].sum() / len(dropbacks) if len(dropbacks) > 0 else 0.07,
        })
    teams = pd.DataFrame(rows)
    return rz_t, rz_c, in10, teams


def build_weekly(seasons, rz_t, rz_c, in10):
    stats = nfl.load_player_stats(seasons=seasons).to_pandas()
    stats = stats[(stats["season_type"] == "REG") & stats["position"].isin(SKILL)].copy()

    count_cols = ["attempts", "passing_yards", "passing_tds", "passing_interceptions",
                  "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
                  "receiving_yards", "receiving_tds", "receiving_air_yards",
                  "rushing_fumbles_lost", "receiving_fumbles_lost", "sack_fumbles_lost",
                  "passing_2pt_conversions", "rushing_2pt_conversions", "receiving_2pt_conversions"]
    for col in count_cols:
        stats[col] = stats[col].fillna(0)
    stats["fumbles_lost"] = (stats["rushing_fumbles_lost"] + stats["receiving_fumbles_lost"]
                             + stats["sack_fumbles_lost"])
    stats["two_pt"] = (stats["passing_2pt_conversions"] + stats["rushing_2pt_conversions"]
                       + stats["receiving_2pt_conversions"])

    keep = ["season", "week", "player_id", "player_display_name", "position", "team",
            "opponent_team", "attempts", "passing_yards", "passing_tds", "passing_interceptions",
            "carries", "rushing_yards", "rushing_tds", "receptions", "targets",
            "receiving_yards", "receiving_tds", "receiving_air_yards", "fumbles_lost", "two_pt",
            "fantasy_points_ppr", "air_yards_share", "wopr"]
    weekly = stats[keep].rename(columns={"player_display_name": "name"})

    # Snap share: snap counts use PFR ids, so map them to the GSIS ids used everywhere else
    rosters = nfl.load_rosters(seasons=seasons).to_pandas()
    id_map = rosters[["pfr_id", "gsis_id"]].dropna().drop_duplicates()
    pfr_to_gsis = dict(zip(id_map["pfr_id"], id_map["gsis_id"]))
    snaps = nfl.load_snap_counts(seasons=seasons).to_pandas()
    snaps = snaps[snaps["game_type"] == "REG"].copy()
    snaps["player_id"] = snaps["pfr_player_id"].map(pfr_to_gsis)
    snaps = snaps.dropna(subset=["player_id"])
    snaps = snaps.groupby(["season", "week", "player_id"])["offense_pct"].max().reset_index()
    snaps = snaps.rename(columns={"offense_pct": "snap_pct"})

    weekly = weekly.merge(snaps, on=["season", "week", "player_id"], how="left")
    weekly = weekly.merge(rz_t, on=["season", "week", "player_id"], how="left")
    weekly = weekly.merge(rz_c, on=["season", "week", "player_id"], how="left")
    weekly = weekly.merge(in10, on=["season", "week", "player_id"], how="left")
    for col in ["rz_targets", "rz_carries", "inside10_carries"]:
        weekly[col] = weekly[col].fillna(0)
    return weekly


def build_defense_vs_position(weekly):
    # Fantasy points each defense allows per game to each position, as a ratio to league average
    current = weekly[weekly["season"] == settings.CURRENT_SEASON]
    per_game = current.groupby(["opponent_team", "position", "week"])["fantasy_points_ppr"].sum().reset_index()
    avg = per_game.groupby(["opponent_team", "position"])["fantasy_points_ppr"].mean().reset_index()
    league = avg.groupby("position")["fantasy_points_ppr"].mean()
    avg["ratio"] = avg.apply(lambda row: row["fantasy_points_ppr"] / league[row["position"]], axis=1)
    table = avg.pivot(index="opponent_team", columns="position", values="ratio").reset_index()
    table = table.rename(columns={"opponent_team": "team", "QB": "def_QB", "RB": "def_RB",
                                  "WR": "def_WR", "TE": "def_TE"})
    return table


def build_players(seasons):
    rosters = nfl.load_rosters(seasons=[settings.CURRENT_SEASON]).to_pandas()
    rosters = rosters[rosters["position"].isin(SKILL)]
    rosters = rosters[rosters["status"].isin(["ACT", "RES", "INA"])]
    rosters = rosters.sort_values("week").drop_duplicates(subset="gsis_id", keep="last")

    # Career touches (carries + receptions) back to CAREER_START_SEASON
    career_seasons = list(range(settings.CAREER_START_SEASON, settings.CURRENT_SEASON + 1))
    career = nfl.load_player_stats(seasons=career_seasons).select(
        ["player_id", "season_type", "carries", "receptions"]).to_pandas()
    career = career[career["season_type"] == "REG"].copy()
    career["touches"] = career["carries"].fillna(0) + career["receptions"].fillna(0)
    career = career.groupby("player_id")["touches"].sum().reset_index()
    career = career.rename(columns={"player_id": "gsis_id", "touches": "career_touches"})

    keep = ["gsis_id", "full_name", "team", "position", "birth_date", "years_exp",
            "draft_number", "status", "headshot_url"]
    players = rosters[keep].merge(career, on="gsis_id", how="left")
    players["career_touches"] = players["career_touches"].fillna(0)
    return players


def build_schedule():
    sched = nfl.load_schedules(seasons=[settings.CURRENT_SEASON]).to_pandas()
    sched = sched[sched["game_type"] == "REG"]
    rows = []
    for _, g in sched.iterrows():
        spread = g["spread_line"]      # positive means the home team is favored
        total = g["total_line"]
        home_spread = -spread if pd.notna(spread) else None
        away_spread = spread if pd.notna(spread) else None
        home_total = None
        away_total = None
        # implied totals: the favorite gets the larger share of the game total
        if pd.notna(spread) and pd.notna(total):
            home_total = (total + spread) / 2
            away_total = (total - spread) / 2
        base = {"week": g["week"], "game_id": g["game_id"], "gameday": g["gameday"],
                "game_total": total, "roof": g["roof"], "wind": g["wind"], "temp": g["temp"]}
        home = dict(base)
        home.update({"team": g["home_team"], "opponent": g["away_team"], "home": 1,
                     "spread": home_spread, "implied_total": home_total})
        away = dict(base)
        away.update({"team": g["away_team"], "opponent": g["home_team"], "home": 0,
                     "spread": away_spread, "implied_total": away_total})
        rows.append(home)
        rows.append(away)
    return pd.DataFrame(rows)


def build_injuries():
    inj = nfl.load_injuries(seasons=[settings.CURRENT_SEASON]).to_pandas()
    inj = inj[inj["position"].isin(SKILL)]
    latest = inj["week"].max()
    inj = inj[inj["week"] == latest]
    keep = ["gsis_id", "full_name", "team", "position", "report_status", "practice_status",
            "report_primary_injury", "week"]
    return inj[keep]


def build_consensus():
    ranks = nfl.load_ff_rankings(type="week").to_pandas()
    ranks = ranks[ranks["pos"].isin(SKILL)]
    keep = ["player_name", "pos", "team", "rank", "ecr", "player_owned_avg", "player_bye_week", "scrape_date"]
    return ranks[keep]


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    seasons = seasons_list()
    print("Loading play-by-play...")
    rz_t, rz_c, in10, teams = build_pbp_tables(seasons)
    print("Loading weekly stats and snaps...")
    weekly = build_weekly(seasons, rz_t, rz_c, in10)
    defense = build_defense_vs_position(weekly)
    teams = teams.merge(defense, on="team", how="left")
    print("Loading rosters, schedule, injuries, consensus...")
    players = build_players(seasons)
    schedule = build_schedule()
    injuries = build_injuries()
    consensus = build_consensus()

    current = weekly[weekly["season"] == settings.CURRENT_SEASON]
    last_week = int(current["week"].max())
    meta = {
        "season": settings.CURRENT_SEASON,
        "last_week": last_week,
        "next_week": min(last_week + 1, 18),
        "injuries_week": int(injuries["week"].max()),
        "consensus_date": str(consensus["scrape_date"].max()),
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }

    weekly.to_csv(os.path.join(DATA_DIR, "weekly.csv"), index=False)
    teams.to_csv(os.path.join(DATA_DIR, "teams.csv"), index=False)
    players.to_csv(os.path.join(DATA_DIR, "players.csv"), index=False)
    schedule.to_csv(os.path.join(DATA_DIR, "schedule.csv"), index=False)
    injuries.to_csv(os.path.join(DATA_DIR, "injuries.csv"), index=False)
    consensus.to_csv(os.path.join(DATA_DIR, "consensus.csv"), index=False)
    with open(os.path.join(DATA_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("Done:", meta)


if __name__ == "__main__":
    main()
