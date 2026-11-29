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
RECENT_SAMPLE_SCALE = {1: 0.25, 2: 0.5}   # if he played only this many of the last 4 games, the recent window counts for less
RECENT_WEIGHT = 0.60
SEASON_WEIGHT = 0.40
SMALL_SAMPLE_K = 4           # for players with no track record, trust grows with games: games / (games + this)
SMALL_SAMPLE_GAMES = 6       # below this many games this season, blend with last season or draft-capital prior
WEEKLY_PTS_CAP = {"QB": 40.0, "RB": 34.0, "WR": 34.0, "TE": 30.0}   # a single game counts for at most this much when setting his level
MEDIAN_FACTOR = 0.95         # median outcome is a bit below the mean outcome

# ---------- Boom and bust ----------
RATIO_SAMPLE_K = 6           # games of history that equal one "unit" of trust in a player's own spread

# Bust and boom lines are a share of his projected typical week, so they scale with the player and the position.
BUST_FRAC = {"QB": 0.70, "RB": 0.67, "WR": 0.65, "TE": 0.65}
BOOM_FRAC = {"QB": 1.40, "RB": 1.50, "WR": 1.55, "TE": 1.55}
# How spread out weekly scores usually are (standard deviation divided by average) before we look at the player himself
CV_BASE = {"QB": 0.38, "RB": 0.55, "WR": 0.62, "TE": 0.68}
CV_SAMPLE_K = 6                  # games of his own history that equal one unit of trust
CV_MIN = 0.25
CV_MAX = 1.10
# Steady targets and touches mean steadier scores
USAGE_CV_BASE = {"QB": 0.18, "RB": 0.30, "WR": 0.40, "TE": 0.45}
USAGE_CV_WEIGHT = 0.5
USAGE_CV_CLIP = (0.88, 1.12)
# Framework rules change how swingy a player is (added to the spread number above)
CONSOLIDATION_CV_CUT = 0.10      # a clear number-one target has steadier weeks
CANNIBALIZATION_CV_ADD = 0.12    # a crowded passing game means up-and-down weeks
TE_CV_ADD = 0.06                 # tight ends outside the elite group live on touchdowns
RB_CV_CUT_PASSCATCH = 0.07       # a back who catches passes has a steadier floor
ENV_CV_SENS = 0.004              # per point of implied team total below or above average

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
ALPHA_MIN_PPG = {"WR": 11.0, "TE": 10.0}   # production check (the A.J. Brown guard)
NO_PRODUCTION_PENALTY = 0.5      # bonus is cut by this factor if production does not back up the share
LEAGUE_AVG_TOP1_SHARE = 0.25
CONSOLIDATION_MEDIAN_BOOST = 0.10

# ---------- Target cannibalization ----------
VIABLE_SHARE = {"WR": 0.15, "TE": 0.15, "RB": 0.12}   # teammate counts as a viable option above this
CANNIB_START = 0.30              # combined share of the top two other targets where the penalty starts
CANNIB_RANGE = 0.20
CANNIBALIZATION_MEDIAN_PENALTY = 0.08

# ---------- Tight ends ----------
TE_ELITE_SHARE = 0.18            # at or above this, a TE is treated like a WR
TE_SHARE_SCALE = 0.75            # TE target-share thresholds are the WR thresholds times this
TE_RZ_FULL = 1.0                 # red-zone targets per game that earn the full TE bonus
TE_ROLE_ADJ = 0.06

# ---------- Running backs ----------
RB_SNAP_RANGE = (0.40, 0.80)
RB_INSIDE10_FULL = 1.5           # inside-the-10 carries per game that max the goal-line score
RB_TARGET_SHARE_FULL = 0.14
RB_OL_RUSH_SUCCESS = (0.35, 0.50)
RB_USAGE_ADJ = 0.10
RB_AGE_LIMIT = 28
RB_CAREER_TOUCHES_LIMIT = 1800
RB_AGE_PENALTY = 0.07
RB_WORKHORSE_TOUCHES = 15.0      # touches per game that exempt an older RB (the Derrick Henry rule)
RB_RECEIVING_EXEMPT = (0.12, 0.55)   # (target share, snap share) that exempt an older RB

# ---------- Quarterbacks ----------
QB_RUSH_FLOOR_START = 15.0       # rush yards per game where the floor boost starts
QB_RUSH_FLOOR_FULL = 40.0
QB_RUSH_CV_CUT = 0.06           # a running QB has steadier weekly scores
QB_VOLUME_ADJ = 0.04
QB_OUT_PENALTY = 0.08            # pass catchers lose this much when the starting QB is out

# ---------- Other beliefs ----------
SECOND_YEAR_BOOST = 0.05
SECOND_YEAR_BOOST_NO_TREND = 0.02
PPR_VOLUME_BOOST = 0.02          # high-volume pass catchers in PPR formats
PPR_VOLUME_TARGETS = 8.0
MAX_BUMP_SHARE = {"QB": 0.0, "RB": 0.40, "WR": 0.35, "TE": 0.35}   # injured teammates can add at most this share of a player's base...
MAX_BUMP_POINTS = {"QB": 0.0, "RB": 6.0, "WR": 4.0, "TE": 4.0}   # ...and at most this many points per game (a backup RB who becomes the lead back can jump more)
YOUNG_BUMP_TRUST = 0.5           # unproven players with few games get only this share of any injury-volume boost
MAX_TOTAL_SWING = 1.15           # framework rules + matchup + game script together stay under this multiple of his base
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
IR_STASH_SHARE = 0.30            # an injured star keeps at least this share of his healthy value (proven players)
IR_STASH_SHARE_LOW = 0.12
IR_BUMP_ROS_WEIGHT = 0.6         # share of an injured-reserve teammate's volume that lasts the rest of the season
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


# ---------- Track record and elite floor protection ----------
TRACK_MIN_GAMES = 8              # games over the last two seasons needed to count as a track record
TRACK_K = 6                      # this-season games that equal one "unit" of trust versus track record
TRACK_OLD_SEASON_WEIGHT = 0.6    # the season before last counts a bit less
PROVEN_MIN_GAMES = 14
PROVEN_TOP = {"QB": 10, "RB": 14, "WR": 16, "TE": 6}   # top producers over two seasons are "proven"
PROVEN_FLOOR = 0.88              # a proven player's base cannot fall below this share of his track record

BENCH_AFTER_WEEK = 4            # after this week, a player with zero games and no history is treated as a backup
BENCH_PPG = {"QB": 4.0, "RB": 3.0, "WR": 3.0, "TE": 2.5}

# ---------- Player pool shown in the app (the engine still scores everyone) ----------
POOL_CAPS = {"QB": 34, "RB": 80, "WR": 100, "TE": 36}
POOL_STASH_PPG = {"QB": 15.0, "RB": 10.0, "WR": 10.0, "TE": 7.0}   # injured players above this are kept
POOL_USAGE_TGT_SHARE = 0.13
POOL_USAGE_CARRIES = 7.0
POOL_USAGE_SNAP = 0.60
POOL_MIN_GAMES = 4
POOL_HISTORY_PPG = 8.0           # two-year average that counts as real history

# ---------- Trade value curve ----------
# Value = 65% "where does he rank among all players" + 35% "how big is his edge over a replacement player".
VALUE_RANK_L = 34                # how quickly value falls as rank gets worse (bigger = slower)
VALUE_RANK_P = 1.3               # above 1 keeps the very top players close together
VALUE_RANK_WEIGHT = 0.65
VALUE_MAG_EXP = 0.75             # below 1 softens the gap between a monster season and everyone else
VALUE_REF_TOP = 3                # the edge is measured against the average of the top 3
TRADE_DEPTH_WEIGHTS = [1.0, 0.55, 0.30, 0.15]   # in a multi-player deal, the best piece counts fully, the rest less

# ---------- Value and consensus ----------
FLEX_SPLIT = {"RB": 0.40, "WR": 0.45, "TE": 0.15}   # how flex spots are filled in a typical league
SUPERFLEX_QB_SHARE = 0.80
EDGE_GAP = {"QB": 4, "RB": 6, "WR": 8, "TE": 4}      # rank gap vs consensus that triggers Framework Edge
WAIVER_MAX_OWNED = 50.0
EDGE_NEWS_GAP = 20               # a gap this big is flagged as probable news we do not have

# ---------- News safety net ----------
# Our data cannot see benchings, suspensions, or last-minute news. If the experts rank a player far lower than
# his stats suggest, we assume something is going on. Expert ranks are used only for this warning, never to rank players.
NEWS_DEEP_RANK = {"QB": 30, "RB": 55, "WR": 80, "TE": 30}
NEWS_MIN_PPG = {"QB": 10.0, "RB": 7.0, "WR": 7.0, "TE": 6.0}
NEWS_DOUBT_NEXT = 0.5            # chance-he-plays next week is cut to this share
NEWS_DOUBT_ROS = 0.8

# ---------- Trades ----------
TRADE_ACCEPT_GAIN = 0.5          # points per week gained in your best lineup
TRADE_VALUE_TOLERANCE = 5        # trade-value points you can lose and still accept
TRADE_REJECT_VALUE = -15

# ---------- LLM (free tiers) ----------
# Gemini 2.5 Flash free tier is roughly 10 requests per minute and 250 per day per project.
# Limits change without warning, so the app tries the models in this order and falls back to Groq.
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
GROQ_MODEL = "llama-3.3-70b-versatile"
CHAT_LIMIT_PER_SESSION = 15
CHAT_LIMIT_PER_DAY = 200         # stays under the free daily cap so the app never hits a hard wall
CHAT_LIMIT_PER_MINUTE = 8        # stays under the free per-minute cap
CHAT_MAX_CHARS = 500
LLM_TIMEOUT_SECONDS = 30
