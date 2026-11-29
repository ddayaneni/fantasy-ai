# app.py  -- the web app (Streamlit)
#
# Privacy and safety notes:
# - API keys are read only from environment variables or st.secrets. They are never shown or stored.
# - Everything a person types (roster, chat, trade) lives in st.session_state, which belongs to
#   that one browser tab. Two friends using the link at the same time never see each other's data.
# - The only shared thing is a counter that protects the free AI quota.

import os
import time
import threading
import datetime

import pandas as pd
import streamlit as st

import settings
from engine import data_loader, model, trade, llm, names

st.set_page_config(page_title="Fantasy Advisor", page_icon="🏈", layout="wide")
st.markdown(
    "<style>[data-testid='stMetricValue']{font-size:1.5rem;} .block-container{padding-top:1.5rem;}</style>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data, model, shared counter

@st.cache_data(ttl=3600)
def load_data():
    return data_loader.load_all()


@st.cache_data(ttl=3600, max_entries=12)
def get_model(league):
    return model.build_model(load_data(), league)


@st.cache_data(ttl=3600, max_entries=12)
def get_index(league):
    return names.build_index(get_model(league)["players"])


@st.cache_resource
def usage_state():
    # Shared by everyone, and holds only counts. No names, rosters, or questions.
    return {"lock": threading.Lock(), "day": "", "day_count": 0, "recent": []}


def get_keys():
    keys = {}
    for name, secret in [("gemini", "GEMINI_API_KEY"), ("groq", "GROQ_API_KEY")]:
        value = os.environ.get(secret, "")
        if value == "":
            try:
                value = st.secrets[secret]
            except Exception:
                value = ""
        if value != "":
            keys[name] = value
    return keys


def chat_allowed():
    state = usage_state()
    today = datetime.date.today().isoformat()
    now = time.time()
    with state["lock"]:
        if state["day"] != today:
            state["day"] = today
            state["day_count"] = 0
        state["recent"] = [t for t in state["recent"] if now - t < 60]
        if st.session_state.get("ai_count", 0) >= settings.CHAT_LIMIT_PER_SESSION:
            return False, "You have used all your AI answers for this visit. Refresh the page to start over."
        if state["day_count"] >= settings.CHAT_LIMIT_PER_DAY:
            return False, "The free AI is used up for today. Everything else in the app still works."
        if len(state["recent"]) >= settings.CHAT_LIMIT_PER_MINUTE:
            return False, "A lot of people are asking right now. Try again in a minute."
    return True, ""


def record_ai_use():
    state = usage_state()
    with state["lock"]:
        state["day_count"] += 1
        state["recent"].append(time.time())
    st.session_state["ai_count"] = st.session_state.get("ai_count", 0) + 1


# ---------------------------------------------------------------- display helpers

def pct0(value):
    return str(int(round(value))) + "%"


def badge(label, big, small, color, compact=False):
    size = "18px" if compact else "22px"
    return ('<div style="flex:1;min-width:' + ("0" if compact else "110px") + ';padding:8px 10px;border-radius:10px;background:' + color + ';">'
            '<div style="font-size:12px;opacity:0.8;">' + label + '</div>'
            '<div style="font-size:' + size + ';font-weight:700;line-height:1.25;">' + big + '</div>'
            '<div style="font-size:12px;opacity:0.8;">' + small + '</div></div>')


def outlook_badges(r, compact=False):
    # The three numbers every player shows: typical points, bust line and chance, boom line and chance
    typical = badge("Typical week", str(round(r["next_median"], 1)) + " pts", "median projection", "rgba(13,110,253,0.20)", compact)
    bust = badge("Bust (&lt; " + str(round(r["next_bust_thr"], 1)) + " pts)", pct0(r["next_bust_pct"]), "chance of a bad game", "rgba(220,53,69,0.20)", compact)
    boom = badge("Boom (" + str(round(r["next_boom_thr"], 1)) + "+ pts)", pct0(r["next_boom_pct"]), "chance of a big game", "rgba(25,135,84,0.20)", compact)
    direction = "column" if compact else "row"
    return '<div style="display:flex;flex-direction:' + direction + ';flex-wrap:wrap;gap:8px;margin:6px 0;">' + typical + bust + boom + '</div>'


def odds_bar(r):
    bust = max(0.0, min(100.0, r["next_bust_pct"]))
    boom = max(0.0, min(100.0, r["next_boom_pct"]))
    middle = max(0.0, 100.0 - bust - boom)
    return (
        '<div style="display:flex;height:16px;border-radius:8px;overflow:hidden;margin:4px 0;">'
        '<div style="width:' + str(round(bust, 1)) + '%;background:rgba(220,53,69,0.75);"></div>'
        '<div style="width:' + str(round(middle, 1)) + '%;background:rgba(128,128,128,0.35);"></div>'
        '<div style="width:' + str(round(boom, 1)) + '%;background:rgba(25,135,84,0.75);"></div></div>'
        '<div style="font-size:12px;opacity:0.8;">Bust ' + pct0(bust) + ' | In the middle ' + pct0(middle) + ' | Boom ' + pct0(boom) + '</div>'
    )


def usage_trend(weekly, pid, pos):
    part = weekly[(weekly["player_id"] == pid) & (weekly["season"] == settings.CURRENT_SEASON)]
    part = part.sort_values("week").tail(4)
    if len(part) == 0:
        return None
    if pos == "QB":
        values = part["attempts"]
        label = "Pass attempts"
    elif pos == "RB":
        values = part["carries"] + part["targets"]
        label = "Touches (runs + passes thrown his way)"
    else:
        values = part["targets"]
        label = "Targets (passes thrown his way)"
    return pd.DataFrame({label: values.values}, index=["Wk " + str(int(w)) for w in part["week"]])


def injury_text(r):
    if r["status"] == "IR":
        return "On injured reserve"
    if r["status"] != "":
        text = r["status"]
        if r["injury"] != "":
            text += " (" + r["injury"] + ")"
        return text
    return "Not on the injury report"


def player_label(df, pid):
    r = df.loc[pid]
    return r["name"] + " (" + r["team"] + " " + r["position"] + ")"


def pct(value):
    return str(int(round(value * 100))) + "%"


def show_player(pid, m, key):
    df = m["players"]
    r = df.loc[pid]
    st.subheader(r["name"])
    st.caption(r["team"] + " | " + r["position"])
    st.markdown("**" + r["headline"] + "**")
    if r["analyst_pct"] != 0:
        st.caption("Includes a hand-made analyst adjustment of " + ("+" if r["analyst_pct"] >= 0 else "") + str(round(r["analyst_pct"], 1)) + "% (see the reasons below).")

    if r["next_opp"] == "BYE":
        st.warning("Bye week. No game in Week " + str(m["meta"]["next_week"]) + ".")
        c1, c2 = st.columns(2)
        c1.metric("Trade value (1-100)", int(r["trade_value"]))
        c2.metric("Rest-of-season rank", r["position"] + str(int(r["ros_rank"])))
    else:
        st.markdown(outlook_badges(r), unsafe_allow_html=True)
        st.markdown(odds_bar(r), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Trade value (1-100)", int(r["trade_value"]))
        c2.metric("Season rank", r["position"] + str(int(r["ros_rank"])))
        st.caption("Week " + str(m["meta"]["next_week"]) + " " + r["next_opp"]
                   + ". Chances assume he plays. A bust is a game well below his typical week, and a boom is a game well above it. "
                   + "Both lines move with his own typical score.")

    if r["next_notes"]:
        st.caption(r["next_notes"])
    if r["news_doubt"]:
        st.warning("Experts rank him much lower than his stats suggest. He may be inactive, benched, or in a new role. Check the latest news before you start him.")
    if r["edge"] != "":
        st.info(r["edge"])

    st.caption("Injury risk: " + str(int(round(r["injury_risk"]))) + " out of 100 (" + injury_text(r)
               + "). Based on age, games missed before and the latest report.")
    st.progress(min(max(r["injury_risk"] / 100, 0.0), 1.0))

    st.markdown("**Why we like him (or not)**")
    if len(r["rules"]) == 0:
        st.write("- Nothing unusual. The projection follows his recent production.")
    for rule in r["rules"][:4]:
        st.write("- " + rule)

    trend = usage_trend(m["weekly"], pid, r["position"])
    if trend is not None:
        st.line_chart(trend, height=110)

    if st.toggle("Deep dive (more stats)", key="deep_" + key):
        if len(r["rules"]) > 4:
            st.markdown("**More reasons**")
            for rule in r["rules"][4:]:
                st.write("- " + rule)
        k1, k2 = st.columns(2)
        with k1:
            st.markdown("**How he is used**")
            used = {
                "Share of team targets": pct(r["tgt_share"]),
                "Targets per game": round(r["tgt_pg"], 1),
                "Runs per game": round(r["carries_pg"], 1),
                "Share of snaps": pct(r["snap"]),
                "Red-zone targets per game": round(r["rz_tgt_pg"], 2),
                "Goal-line carries per game": round(r["inside10_pg"], 2),
                "Points per game, last 4 weeks": "n/a" if r["ppg_recent"] != r["ppg_recent"] else round(r["ppg_recent"], 1),
                "Points per game, this season": "n/a" if r["ppg_season"] != r["ppg_season"] else round(r["ppg_season"], 1),
                "Points per game, last two years": "n/a" if r["track_ppg"] != r["track_ppg"] else round(r["track_ppg"], 1),
            }
            st.table(pd.DataFrame({"Value": [str(v) for v in used.values()]}, index=list(used.keys())))
        with k2:
            st.markdown("**Value and schedule**")
            info = {
                "Rest-of-season rank": r["position"] + str(int(r["ros_rank"])),
                "Projected points, rest of season": round(r["ros_total"], 1),
                "Bye week": int(r["bye_week"]),
                "Playoff schedule (1.00 = average)": round(r["playoff_sos"], 2),
                "Experts' rank this week": "n/a" if r["ecr_pos_rank"] != r["ecr_pos_rank"] else r["position"] + str(int(r["ecr_pos_rank"])),
                "Our rank this week": "n/a" if r["week_rank"] != r["week_rank"] else r["position"] + str(int(r["week_rank"])),
                "Rostered in (%)": "n/a" if r["owned"] != r["owned"] else str(round(r["owned"])) + "%",
                "How swingy his scores are": "steady" if r["cv"] < 0.5 else ("average" if r["cv"] < 0.7 else "very swingy"),
            }
            st.table(pd.DataFrame({"Value": [str(v) for v in info.values()]}, index=list(info.keys())))
            st.caption("Playoff schedule is Weeks 15-17. Above 1.00 means softer matchups.")
        plan = pd.DataFrame(r["plan"])
        if len(plan) > 0:
            plan = plan[["week", "opp", "median", "bust_thr", "bust_pct", "boom_thr", "boom_pct", "avail", "notes"]]
            plan = plan.rename(columns={"week": "Week", "opp": "Opponent", "median": "Typical", "bust_thr": "Bust below",
                                        "bust_pct": "Bust %", "boom_thr": "Boom at", "boom_pct": "Boom %",
                                        "avail": "Chance he plays", "notes": "Notes"})
            for col in ["Typical", "Bust below", "Boom at", "Bust %", "Boom %"]:
                plan[col] = plan[col].round(1 if "%" not in col else 0)
            st.markdown("**Week by week**")
            st.dataframe(plan, hide_index=True)


# ---------------------------------------------------------------- start

if not data_loader.data_exists():
    st.error("No data found yet. Run `python pipeline/update_data.py` once, or start the GitHub Action called Update data.")
    st.stop()

st.title("🏈 Fantasy Advisor")
st.caption("Ask who to start, who to trade for, and who to pick up. Built on one simple idea: "
           "look at who actually gets the ball, not just last week's points.")

try:
    meta0 = load_data()["meta"]
except Exception:
    st.error("The data files could not be read. Please try again in a few minutes.")
    st.stop()
if meta0["next_week"] > settings.FANTASY_END_WEEK:
    st.info("The fantasy season is over for this year. Rankings and trade help come back in mid-September when the new season starts.")
    st.stop()
try:
    age_days = (datetime.datetime.utcnow() - datetime.datetime.strptime(meta0["updated_utc"], "%Y-%m-%d %H:%M")).days
    if age_days >= 9:
        st.warning("The data was last updated " + str(age_days) + " days ago, so some injuries and matchups may be out of date.")
except Exception:
    pass

with st.expander("New here? Read this first (30 seconds)"):
    st.write("1. Set your scoring below (most leagues use PPR).")
    st.write("2. Open the **My Team** tab and type your players, one per line.")
    st.write("3. Use **Trade**, **Compare**, or **Ask** to get advice that fits your team.")
    st.write("4. Use **Rankings** to find waiver pickups. Everything is an estimate, not a guarantee.")
    st.markdown("**Quick glossary**")
    st.write("- **Bad week / Typical week / Big week:** a low, middle, and high result for one game.")
    st.write("- **Value (1 to 100):** how much a player is worth in a trade. Stars are worth far more than the middle of the pack.")
    st.write("- **Injury risk:** 0 means very safe, 100 means out. It uses age, games missed before, and the latest report.")
    st.write("- **Waiver wire:** players still available to add in most leagues.")
    st.write("- **Targets:** passes thrown to a player. More targets usually means more points.")

with st.expander("League settings (scoring and lineup)"):
    s1, s2 = st.columns(2)
    scoring = s1.radio("Points per catch", ["PPR (1 point)", "Half-PPR", "Standard (0)"], key="scoring_pick")
    pass_td = s2.radio("Passing touchdown", [4, 6], horizontal=True, key="pass_td_pick")
    l1, l2, l3 = st.columns(3)
    teams = l1.number_input("Teams in league", 6, 20, 12, key="teams_pick")
    superflex_on = l2.checkbox("Superflex league", value=False, key="sf_pick")
    flex_n = l3.number_input("FLEX spots", 0, 3, 1, key="flex_pick")
    q1, q2, q3, q4 = st.columns(4)
    slot_qb = q1.number_input("QB", 1, 2, 1, key="qb_pick")
    slot_rb = q2.number_input("RB", 0, 4, 2, key="rb_pick")
    slot_wr = q3.number_input("WR", 0, 4, 2, key="wr_pick")
    slot_te = q4.number_input("TE", 0, 2, 1, key="te_pick")

ppr_value = {"PPR (1 point)": 1.0, "Half-PPR": 0.5, "Standard (0)": 0.0}[scoring]
league = model.make_league(ppr=ppr_value, pass_td=int(pass_td), teams=int(teams), qb=int(slot_qb), rb=int(slot_rb),
                           wr=int(slot_wr), te=int(slot_te), flex=int(flex_n), superflex=1 if superflex_on else 0)

try:
    m = get_model(league)
    index = get_index(league)
except Exception:
    st.error("Something went wrong while loading the data. Please try again in a few minutes.")
    st.stop()
df = m["players"]
pool = df[df["in_pool"]]
meta = m["meta"]

roster_text = st.session_state.get("roster_text", "")
roster_ids, roster_missing, roster_notes = trade.parse_players(roster_text, df, index)

st.caption("Data through Week " + str(meta["last_week"]) + ", looking ahead to Week " + str(meta["next_week"])
           + ". Updated " + meta["updated_utc"] + " UTC.")
if meta["injuries_week"] < meta["next_week"]:
    st.caption("The injury report is from Week " + str(meta["injuries_week"]) + ". Check game-day inactives before you lock your lineup.")

tab_rank, tab_player, tab_compare, tab_trade, tab_ask, tab_team = st.tabs(
    ["Rankings", "Player", "Compare", "Trade", "Ask", "My Team"])

pool_ids = list(pool.sort_values("trade_value", ascending=False).index)

# ---------------------------------------------------------------- rankings
with tab_rank:
    query = st.text_input("Search for a player", key="rank_search", placeholder="Type a name, like Gibbs or AJ Brown")
    c1, c2 = st.columns([3, 1])
    pos_pick = c1.radio("Position", ["All", "QB", "RB", "WR", "TE"], horizontal=True, key="rank_pos")
    waiver_on = c2.checkbox("Waiver wire", key="rank_waiver")
    if query.strip() != "":
        hits = names.search(query, index, 25)
        table = df.loc[[h for h in hits if h in df.index]]
        st.caption("Showing matches for \"" + query.strip() + "\".")
    elif waiver_on:
        max_owned = st.slider("Only players on fewer than this % of rosters", 5, 100, int(settings.WAIVER_MAX_OWNED), step=5, key="rank_owned")
        table = model.waiver_radar(pool, max_owned)
        st.caption("Best available pickups, ranked by how much they add over a replacement player.")
    else:
        table = pool.sort_values("trade_value", ascending=False)
    if pos_pick != "All":
        table = table[table["position"] == pos_pick]
    top_n = 25 if query.strip() == "" else 25
    more = st.checkbox("Show more columns", key="rank_more")
    table = table.head(60 if more else top_n)
    heads_up = []
    for _, r in table.iterrows():
        if r["status"] != "":
            heads_up.append(r["status"])
        elif r["next_opp"] == "BYE":
            heads_up.append("Bye week")
        elif r["news_doubt"]:
            heads_up.append("Check news: experts rank him much lower")
        elif r["edge_gap"] == r["edge_gap"] and abs(r["edge_gap"]) >= settings.EDGE_NEWS_GAP:
            heads_up.append("Check news: experts differ a lot")
        elif r["analyst_pct"] != 0:
            heads_up.append("Analyst call")
        else:
            heads_up.append("")
    show = pd.DataFrame({
        "Player": table["name"] + " (" + table["team"] + " " + table["position"] + ")",
        "Value": table["trade_value"],
        "Typical": table["next_median"].round(1),
        "Bust %": table["next_bust_pct"].round(0),
        "Boom %": table["next_boom_pct"].round(0),
        "Heads up": heads_up,
    })
    if waiver_on and query.strip() == "":
        show["Rostered %"] = table["owned"].round(0)
    if more:
        show["Season rank"] = table["position"] + table["ros_rank"].astype(int).astype(str)
        show["Injury risk"] = table["injury_risk"].round(0)
        show["Our rank (week)"] = table["position"] + table["week_rank"].fillna(0).astype(int).astype(str)
        show["Experts' rank"] = table["position"] + table["ecr_pos_rank"].fillna(0).astype(int).astype(str)
        show.loc[table["ecr_pos_rank"].isna().values, "Experts' rank"] = ""
        show.loc[table["week_rank"].isna().values, "Our rank (week)"] = ""
    st.dataframe(show, hide_index=True,
                 column_config={"Value": st.column_config.ProgressColumn("Value", min_value=0, max_value=100, format="%d")})
    st.caption("Typical is his median score. Bust % is the chance of a game well below it, and Boom % the chance of one well above it. "
               "A zero means a bye week. Open the Player tab for the exact bust and boom lines.")

# ---------------------------------------------------------------- player
with tab_player:
    q = st.text_input("Search for a player", key="player_search", placeholder="Type a name")
    if q.strip() != "":
        option_ids = [h for h in names.search(q, index, 15) if h in df.index]
        if len(option_ids) == 0:
            st.info("No match. Try just the last name.")
    else:
        option_ids = pool_ids[:40]
        st.caption("Showing the top 40 players. Type a name above to find anyone else.")
    if len(option_ids) > 0:
        pick = st.selectbox("Pick a player", option_ids, format_func=lambda pid: player_label(df, pid), key="player_pick")
        show_player(pick, m, "player")

# ---------------------------------------------------------------- compare
with tab_compare:
    st.write("Pick 2 to 4 players to see who to start.")
    picks = st.multiselect("Players (type to search)", pool_ids, max_selections=4,
                           format_func=lambda pid: player_label(df, pid), key="compare_picks")
    if len(picks) >= 2:
        part = trade.rank_for_week(picks, df)
        st.success(trade.start_sit_text(part))
        columns = st.columns(len(picks))
        for i, (pid, r) in enumerate(part.iterrows()):
            with columns[i]:
                st.markdown("**" + r["name"] + "**")
                st.caption(r["team"] + " " + r["position"] + " | " + r["next_opp"])
                if r["next_opp"] == "BYE":
                    st.warning("Bye week")
                else:
                    st.markdown(outlook_badges(r, compact=True), unsafe_allow_html=True)
                    st.markdown(odds_bar(r), unsafe_allow_html=True)
                st.metric("Trade value", int(r["trade_value"]))
                st.write("Injury risk: " + str(int(round(r["injury_risk"]))) + "/100")
                for rule in r["rules"][:2]:
                    st.caption("- " + rule)
        if st.toggle("Deep dive (more stats)", key="deep_compare"):
            rows = {}
            for pid, r in part.iterrows():
                rows[r["name"]] = {
                    "Share of team targets": pct(r["tgt_share"]), "Share of snaps": pct(r["snap"]),
                    "Season rank": r["position"] + str(int(r["ros_rank"])),
                    "Playoff schedule": round(r["playoff_sos"], 2), "Bye week": int(r["bye_week"]),
                }
            st.dataframe(pd.DataFrame(rows))
    else:
        st.info("Choose at least two players.")

# ---------------------------------------------------------------- trade
with tab_trade:
    st.write("Type the players on each side, one per line. Add your team in **My Team** for advice that fits your roster.")
    t1, t2 = st.columns(2)
    give_text = t1.text_area("You give", height=120, key="give_text", placeholder="Player A\nPlayer B")
    get_text = t2.text_area("You get", height=120, key="get_text", placeholder="Player C")
    use_ai = st.checkbox("Write it up in plain English with AI", value=True, key="trade_ai")
    if st.button("Check this trade", type="primary", key="trade_go"):
        give_ids, give_missing, give_notes = trade.parse_players(give_text, df, index)
        get_ids, get_missing, get_notes = trade.parse_players(get_text, df, index)
        out = {"error": "", "notes": give_notes + get_notes, "missing": give_missing + get_missing}
        if len(give_ids) == 0 or len(get_ids) == 0:
            out["error"] = "Type at least one player on each side."
        else:
            result = trade.analyze_trade(roster_ids, give_ids, get_ids, df, league, m["slots"])
            give_names = [df.loc[p, "name"] for p in give_ids]
            get_names = [df.loc[p, "name"] for p in get_ids]
            text = None
            ai_note = ""
            if use_ai and len(get_keys()) > 0:
                ok, why = chat_allowed()
                if ok:
                    with st.spinner("Writing it up..."):
                        text, error = llm.explain_trade(result, give_names, get_names, m, get_keys(), give_ids, get_ids)
                    if text is not None:
                        record_ai_use()
                    else:
                        ai_note = error
                else:
                    ai_note = why
            if text is None:
                text = trade.trade_summary_text(result, give_names, get_names)
            out.update({"result": result, "text": text, "ai_note": ai_note, "give_names": give_names, "get_names": get_names})
        st.session_state["trade_out"] = out

    out = st.session_state.get("trade_out")
    if out is not None:
        for note in out["notes"]:
            st.caption(note)
        if len(out["missing"]) > 0:
            st.warning("Could not find: " + ", ".join(out["missing"]) + ". Try the full name.")
        if out["error"] != "":
            st.error(out["error"])
        else:
            result = out["result"]
            if result["verdict"] == "ACCEPT":
                st.success("Verdict: Take the deal")
            elif result["verdict"] == "REJECT":
                st.error("Verdict: Pass on it")
            else:
                st.warning("Verdict: Close call")
            st.write(out["text"])
            if out["ai_note"] != "":
                st.caption("AI note: " + out["ai_note"])
            k1, k2, k3 = st.columns(3)
            k1.metric("Value you give", int(round(result["value_give"])))
            k2.metric("Value you get", int(round(result["value_get"])), delta=int(round(result["value_gain"])))
            if result["lineup_gain"] is not None:
                k3.metric("Your lineup, points per week", ("+" if result["lineup_gain"] >= 0 else "") + str(round(result["lineup_gain"], 1)))
            st.caption("When a deal has several players, the best one counts most, because you can only start so many.")
            for conflict in result["bye_conflicts"]:
                st.warning("Bye-week pile-up: " + conflict)
            for flag in result["injury_flags"]:
                st.warning("Injury worry: " + flag)
            if st.toggle("Deep dive (more stats)", key="deep_trade"):
                if result["has_roster"]:
                    balance = []
                    for pos in trade.SLOT_ORDER:
                        balance.append({"Position": pos, "Before": result["grades_before"][pos]["label"],
                                        "After": result["grades_after"][pos]["label"]})
                    st.markdown("**How your team balance changes**")
                    st.dataframe(pd.DataFrame(balance), hide_index=True)
                    after_rows = [{"Slot": x["slot"], "Player": x["name"], "Points per game": round(x["points"], 1)}
                                  for x in result["lineup_after"]["slots"]]
                    st.markdown("**Your best lineup after the trade**")
                    st.dataframe(pd.DataFrame(after_rows), hide_index=True)
                st.caption("Fantasy-playoff schedule (Weeks 15-17, 1.00 is average): you give "
                           + str(round(result["playoff_sos_give"], 2)) + ", you get " + str(round(result["playoff_sos_get"], 2)) + ".")

# ---------------------------------------------------------------- ask
with tab_ask:
    keys = get_keys()
    if len(keys) == 0:
        st.info("The AI helper is not turned on for this app yet. You can still ask about a player and get the numbers.")
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if len(st.session_state["messages"]) == 0:
        st.caption("Try: \"Should I start Chuba Hubbard or Tony Pollard?\" or \"Any good waiver pickups at running back?\"")
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    question = st.chat_input("Ask about a start/sit, a trade, or a pickup", key="chat_box")
    if question:
        question = question.strip()[:settings.CHAT_MAX_CHARS]
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            answer = None
            if len(keys) > 0:
                ok, why = chat_allowed()
                if ok:
                    with st.spinner("Thinking..."):
                        answer, error = llm.answer_question(question, m, roster_ids, keys)
                    if answer is not None:
                        record_ai_use()
                    else:
                        st.caption(error + " Here are the numbers instead.")
                else:
                    st.caption(why + " Here are the numbers instead.")
            if answer is None:
                mentioned = llm.find_mentioned_players(question, df)
                lines = []
                for pid in mentioned:
                    r = df.loc[pid]
                    lines.append("**" + r["name"] + "** (" + r["team"] + " " + r["position"] + "): " + r["headline"]
                                 + " Next week: typical " + str(round(r["next_median"], 1)) + " pts, bust (under "
                                 + str(round(r["next_bust_thr"], 1)) + ") " + pct0(r["next_bust_pct"]) + ", boom ("
                                 + str(round(r["next_boom_thr"], 1)) + "+) " + pct0(r["next_boom_pct"])
                                 + ". Trade value " + str(int(r["trade_value"])) + ".")
                if len(lines) > 0:
                    answer = "\n\n".join(lines)
                else:
                    answer = "I could not find a player name in that question. Try the full name, like \"Jahmyr Gibbs\"."
            st.write(answer)
        st.session_state["messages"].append({"role": "assistant", "content": answer})
    if len(st.session_state["messages"]) > 0 and st.button("Clear chat", key="clear_chat"):
        st.session_state["messages"] = []
        st.rerun()

# ---------------------------------------------------------------- my team
with tab_team:
    st.write("Type your players, one per line (or separated by commas). Nicknames and small typos are fine.")
    st.text_area("My roster", height=220, key="roster_text", placeholder="Josh Allen\nJahmyr Gibbs\nCeeDee Lamb\nTrey McBride")
    st.caption("Your roster stays in this browser tab only. It is never saved or shared.")
    for note in roster_notes:
        st.caption(note)
    if len(roster_missing) > 0:
        st.warning("Could not find: " + ", ".join(roster_missing) + ". Try the full name.")
    if len(roster_ids) == 0:
        st.info("Add players above and your lineup, strengths, and weak spots show up here.")
    else:
        lineup = trade.best_lineup(roster_ids, df, league)
        grades = trade.position_grades(lineup, df, league, m["slots"])
        words = {"stacked": "Strong", "average": "About average", "weak": "Weak spot", "empty": "Nobody"}
        c = st.columns(4)
        for i, pos in enumerate(trade.SLOT_ORDER):
            c[i].metric(pos, words[grades[pos]["label"]])
        rows = []
        for pid in roster_ids:
            r = df.loc[pid]
            rows.append({"Player": r["name"], "Pos": r["position"], "Team": r["team"], "Value": int(r["trade_value"]),
                         "Typical week": round(r["next_median"], 1), "Injury status": r["status"] if r["status"] != "" else "OK"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        bye_now = [df.loc[p, "name"] for p in roster_ids if df.loc[p, "next_opp"] == "BYE"]
        if len(bye_now) > 0:
            st.warning("On a bye in Week " + str(meta["next_week"]) + ": " + ", ".join(bye_now))
        hurt = [df.loc[p, "name"] + " (" + df.loc[p, "status"] + ")" for p in roster_ids if df.loc[p, "status"] != ""]
        if len(hurt) > 0:
            st.warning("Injury report: " + ", ".join(hurt))
        week_lineup = trade.best_lineup(roster_ids, df, league, column="next_exp")
        st.markdown("**Best lineup for Week " + str(meta["next_week"]) + "**")
        week_rows = []
        for x in week_lineup["slots"]:
            if x["player_id"] is None:
                week_rows.append({"Slot": x["slot"], "Player": "(empty)", "Typical": 0.0, "Bust %": 0, "Boom %": 0})
            else:
                pr = df.loc[x["player_id"]]
                week_rows.append({"Slot": x["slot"], "Player": pr["name"], "Typical": round(pr["next_median"], 1),
                                  "Bust %": int(round(pr["next_bust_pct"])), "Boom %": int(round(pr["next_boom_pct"]))})
        st.dataframe(pd.DataFrame(week_rows), hide_index=True)
        st.caption("Ranked by typical points and chance of playing. Check bust % if you want a safe week, boom % if you need a big one.")
        if st.toggle("Deep dive (best lineup)", key="deep_team"):
            lineup_rows = [{"Slot": x["slot"], "Player": x["name"], "Points per game": round(x["points"], 1)} for x in lineup["slots"]]
            st.dataframe(pd.DataFrame(lineup_rows), hide_index=True)
            st.caption("This lineup uses average projected points for the rest of the season, not just this week.")

st.divider()
st.caption("Stats, schedules, and Vegas lines come from nflverse open data. Expert rankings (FantasyPros consensus, shared through nflverse) are shown "
           "for comparison and to warn about news this app cannot see. All numbers are estimates for fun and are not betting advice.")
