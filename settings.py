# settings.py
# Every weight and threshold in the framework lives here.
# Change a number, rerun the app, and the whole model follows.

import datetime


def pick_current_season():
    # The new season's data is used from mid-September (after Week 1). Before that, last season is "current".
    today = datetime.date.today()
    if today >= datetime.date(today.year, 9, 15):
        return today.year
    return today.year - 1


CURRENT_SEASON = pick_current_season()
HISTORY_SEASONS = 3          # seasons of weekly data kept for trends
CAREER_START_SEASON = 2016   # used for career touch counts
FANTASY_END_WEEK = 17        # last week that counts for fantasy

# ---------- Rolling blend ----------
RECENT_GAMES = 4
RECENT_WEIGHT = 0.60
SEASON_WEIGHT = 0.40
SMALL_SAMPLE_GAMES = 6       # below this many games this season, blend with last season or draft-capital prior
MEDIAN_FACTOR = 0.95         # median outcome is a bit below the mean outcome

# ---------- Floor / ceiling ----------
FLOOR_RATIO_BASE = {"QB": 0.62, "RB": 0.50, "WR": 0.45, "TE": 0.40}
CEIL_RATIO_BASE = {"QB": 1.40, "RB": 1.55, "WR": 1.65, "TE": 1.70}
RATIO_SAMPLE_K = 6           # games of history that equal one "unit" of trust in a player's own spread

# ---------- Rookies / small samples: expected points per game by draft slot ----------
# Buckets: picks 1-32, 33-64, 65-100, 101-170, later or undrafted
ROOKIE_PRIOR_PPG = {
    "QB": [14.0, 11.0, 8.0, 6.0, 4.0],
    "RB": [12.0, 9.5, 7.5, 5.5, 4.0],
    "WR": [11.0, 8.5, 6.5, 5.0, 3.5],
    "TE": [8.0, 6.0, 4.5, 3.5, 2.5],
}

# ---------- Target consolidation (WR / TE) ----------
ALPHA_SHARE = 0.28               # target share that makes a player an undisputed alpha
CONSOLIDATION_START = 0.22       # share where the bonus starts
CONSOLIDATION_FULL = 0.32        # share where the bonus is maxed
ALPHA_MIN_PPG = {"WR": 11.0, "TE": 8.5}   # production check (the A.J. Brown guard)
NO_PRODUCTION_PENALTY = 0.5      # bonus is cut by this factor if production does not back up the share
LEAGUE_AVG_TOP1_SHARE = 0.25
CONSOLIDATION_MEDIAN_BOOST = 0.10
CONSOLIDATION_FLOOR_BOOST = 0.05
CONSOLIDATION_CEIL_BOOST = 0.06

# ---------- Target cannibalization ----------
VIABLE_SHARE = {"WR": 0.15, "TE": 0.15, "RB": 0.12}   # teammate counts as a viable option above this
CANNIB_START = 0.30              # combined share of the top two other targets where the penalty starts
CANNIB_RANGE = 0.20
CANNIBALIZATION_MEDIAN_PENALTY = 0.08
CANNIBALIZATION_FLOOR_PENALTY = 0.07

# ---------- Tight ends ----------
TE_ELITE_SHARE = 0.18            # at or above this, a TE is treated like a WR
TE_SHARE_SCALE = 0.75            # TE target-share thresholds are the WR thresholds times this
TE_RZ_FULL = 1.0                 # red-zone targets per game that earn the full TE bonus
TE_ROLE_ADJ = 0.06
TE_FLOOR_PENALTY = 0.05

# ---------- Running backs ----------
RB_SNAP_RANGE = (0.40, 0.80)
RB_INSIDE10_FULL = 1.5           # inside-the-10 carries per game that max the goal-line score
RB_TARGET_SHARE_FULL = 0.14
RB_OL_RUSH_SUCCESS = (0.35, 0.50)
RB_USAGE_ADJ = 0.10
RB_FLOOR_PASSCATCH_BOOST = 0.10
RB_AGE_LIMIT = 28
RB_CAREER_TOUCHES_LIMIT = 1800
RB_AGE_PENALTY = 0.07
RB_WORKHORSE_TOUCHES = 15.0      # touches per game that exempt an older RB (the Derrick Henry rule)
RB_RECEIVING_EXEMPT = (0.12, 0.55)   # (target share, snap share) that exempt an older RB

# ---------- Quarterbacks ----------
QB_RUSH_FLOOR_START = 15.0       # rush yards per game where the floor boost starts
QB_RUSH_FLOOR_FULL = 40.0
QB_RUSH_FLOOR_BOOST = 0.10
QB_VOLUME_ADJ = 0.04
QB_OUT_PENALTY = 0.08            # pass catchers lose this much when the starting QB is out

# ---------- Other beliefs ----------
SECOND_YEAR_BOOST = 0.05
SECOND_YEAR_BOOST_NO_TREND = 0.02
PPR_VOLUME_BOOST = 0.02          # high-volume pass catchers in PPR formats
PPR_VOLUME_TARGETS = 8.0
MAX_FRAMEWORK_SWING = 0.20       # all rule adjustments together stay within +/- this
OUTLIER_RANK = {"QB": 8, "RB": 12, "WR": 12, "TE": 6}   # top producers keep their results
OUTLIER_DAMPEN = 0.50            # negative rule adjustments are cut by this for outliers
OUTLIER_MIN_GAMES = 5

# ---------- Injuries ----------
REDISTRIBUTE_TARGETS = 0.65      # share of a vacated player's targets that go to teammates
REDISTRIBUTE_CARRIES = 0.80
STATUS_VACATE_WEIGHT = {"Out": 1.0, "Doubtful": 0.75, "Questionable": 0.20}
STATUS_AVAILABILITY = {"Out": 0.0, "Doubtful": 0.25, "Questionable": 0.85}
IR_GAMES_OUT = 4
INJURY_BASE = {"QB": 12, "RB": 22, "WR": 16, "TE": 16}
INJURY_AGE_START = 27
INJURY_AGE_STEP = {"QB": 1.0, "RB": 3.0, "WR": 1.5, "TE": 1.5}
INJURY_MISSED_WEIGHT = 50
INJURY_STATUS_ADD = {"Questionable": 15, "Doubtful": 35, "Out": 100}
INJURY_VALUE_HAIRCUT = 0.25      # a 100 risk score costs this share of rest-of-season value

# ---------- Matchups and game environment ----------
LEAGUE_AVG_TEAM_TOTAL = 22.5
MATCHUP_WEIGHT = 0.50
TOTAL_SENSITIVITY = 0.012
RB_SPREAD_SENS = 0.005           # per point of favorite spread
PASS_SPREAD_SENS = 0.003         # per point of underdog spread
QB_SPREAD_SENS = 0.002
WIND_FLAG_MPH = 20
COLD_FLAG_F = 20
WIND_PASS_PENALTY = 0.95
ENV_MULT_RANGE = (0.88, 1.12)    # matchup, total, script, and weather together stay inside this
CEIL_RATIO_MAX = 2.2

# ---------- Value and consensus ----------
FLEX_SPLIT = {"RB": 0.40, "WR": 0.45, "TE": 0.15}   # how flex spots are filled in a typical league
SUPERFLEX_QB_SHARE = 0.80
EDGE_GAP = {"QB": 4, "RB": 6, "WR": 8, "TE": 4}      # rank gap vs consensus that triggers Framework Edge
WAIVER_MAX_OWNED = 50.0
EDGE_NEWS_GAP = 20               # a gap this big is flagged as probable news we do not have

# ---------- Trades ----------
TRADE_ACCEPT_GAIN = 0.5          # points per week gained in your best lineup
TRADE_VALUE_TOLERANCE = 5        # trade-value points you can lose and still accept
TRADE_REJECT_VALUE = -15

# ---------- LLM (free tiers) ----------
GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile"
CHAT_LIMIT_PER_SESSION = 15
CHAT_LIMIT_PER_DAY = 250
