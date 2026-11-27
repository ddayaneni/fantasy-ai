# app.py  -- the web app (Streamlit)

import os
import datetime

import pandas as pd
import streamlit as st

import settings
from engine import data_loader, model, trade, llm

st.set_page_config(page_title="Framework Fantasy Advisor", page_icon="🏈", layout="wide")


# ---------------------------------------------------------------- data and model

@st.cache_data(ttl=3600)
def load_data():
    return data_loader.load_all()


@st.cache_data(ttl=3600)
def get_model(league):
    return model.build_model(load_data(), league)


@st.cache_resource
def usage_counter():
    return {}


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
    today = datetime.date.today().isoformat()
    if st.session_state.get("chat_count", 0) >= settings.CHAT_LIMIT_PER_SESSION:
        return False, "You hit the limit for this session. Refresh the page to start a new one."
    if usage_counter().get(today, 0) >= settings.CHAT_LIMIT_PER_DAY:
        return False, "The shared AI quota is used up for today. The dashboard and Trade Analyzer still work."
    return True, ""


def record_chat_use():
    today = datetime.date.today().isoformat()
    counter = usage_counter()
    counter[today] = counter.get(today, 0) + 1
    st.session_state["chat_count"] = st.session_state.get("chat_count", 0) + 1


# ---------------------------------------------------------------- display helpers

def range_bar(floor, median, ceiling, scale_max):
    if scale_max <= 0:
        scale_max = 1.0
    left = floor / scale_max * 100
    width = (ceiling - floor) / scale_max * 100
    mid = median / scale_max * 100
    html = (
        '<div style="position:relative;height:22px;background:rgba(128,128,128,0.25);border-radius:11px;margin:6px 0;">'
        '<div style="position:absolute;left:' + str(round(left, 1)) + '%;width:' + str(round(width, 1)) + '%;height:22px;'
        'background:rgba(13,110,253,0.45);border-radius:11px;"></div>'
        '<div style="position:absolute;left:' + str(round(mid, 1)) + '%;width:4px;height:22px;background:#0d6efd;"></div></div>'
        '<div style="font-size:12px;opacity:0.7;">Floor ' + str(round(floor, 1)) + ' | Median ' + str(round(median, 1))
        + ' | Ceiling ' + str(round(ceiling, 1)) + '</div>'
    )
    return html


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
        label = "Touches (carries + targets)"
    else:
        values = part["targets"]
        label = "Targets"
    frame = pd.DataFrame({label: values.values}, index=["Wk " + str(int(w)) for w in part["week"]])
    return frame


def status_text(r):
    if r["status"] == "IR":
        return "On injured reserve"
    if r["status"] != "":
        text = r["status"]
        if r["injury"] != "":
            text += " (" + r["injury"] + ")"
        return text
    return "No injury designation"


def show_player(pid, m, key_prefix=""):
    df = m["players"]
    r = df.loc[pid]
    st.subheader(r["name"] + "  |  " + r["team"] + "  " + r["position"])
    st.markdown("**" + r["headline"] + "**")

    if r["next_opp"] == "BYE":
        st.warning("Bye week next. Week " + str(m["meta"]["next_week"]) + " projection is zero.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Floor", round(r["next_floor"], 1))
        c2.metric("Median", round(r["next_median"], 1))
        c3.metric("Ceiling", round(r["next_ceiling"], 1))
        c4.metric("Trade Value", int(r["trade_value"]))
        st.caption("Week " + str(m["meta"]["next_week"]) + " " + r["next_opp"] + ". Projections assume he plays.")
        st.markdown(range_bar(r["next_floor"], r["next_median"], r["next_ceiling"], max(r["next_ceiling"] * 1.1, 1)),
                    unsafe_allow_html=True)

    if r["next_notes"]:
        st.caption(r["next_notes"])
    if r["edge"] != "":
        st.info(r["edge"])

    st.caption("Availability risk (age, history, report status): " + str(int(round(r["injury_risk"]))) + "/100. " + status_text(r))
    st.progress(min(max(r["injury_risk"] / 100, 0.0), 1.0))

    st.markdown("**Applied framework rules**")
    if len(r["rules"]) == 0:
        st.write("No special rules triggered. Projection follows recent production.")
    for rule in r["rules"]:
        st.write("- " + rule)

    trend = usage_trend(m["weekly"], pid, r["position"])
    if trend is not None:
        st.line_chart(trend, height=130)

    with st.expander("Show Deep Dive"):
        k1, k2 = st.columns(2)
        with k1:
            st.markdown("**Key metrics (60% last 4 weeks, 40% season)**")
            metrics = {
                "Target share": str(round(r["tgt_share"] * 100, 1)) + "%",
                "Targets per game": round(r["tgt_pg"], 1),
                "Carries per game": round(r["carries_pg"], 1),
                "Snap share": str(int(round(r["snap"] * 100))) + "%",
                "Red-zone targets per game": round(r["rz_tgt_pg"], 2),
                "Inside-10 carries per game": round(r["inside10_pg"], 2),
                "Points per game, last 4": "n/a" if r["ppg_recent"] != r["ppg_recent"] else round(r["ppg_recent"], 1),
                "Points per game, season": "n/a" if r["ppg_season"] != r["ppg_season"] else round(r["ppg_season"], 1),
            }
            st.table(pd.DataFrame({"Value": [str(v) for v in metrics.values()]}, index=list(metrics.keys())))
        with k2:
            st.markdown("**Value and schedule**")
            info = {
                "Rest-of-season position rank": "#" + str(int(r["ros_rank"])),
                "Rest-of-season projected points": round(r["ros_total"], 1),
                "Bye week": int(r["bye_week"]),
                "Playoff schedule (Wk 15-17, 1.00 = average)": round(r["playoff_sos"], 2),
                "Consensus weekly rank": "n/a" if r["ecr_pos_rank"] != r["ecr_pos_rank"] else r["position"] + str(int(r["ecr_pos_rank"])),
                "Rostered (consensus source)": "n/a" if r["owned"] != r["owned"] else str(round(r["owned"])) + "%",
            }
            st.table(pd.DataFrame({"Value": [str(v) for v in info.values()]}, index=list(info.keys())))
        plan = pd.DataFrame(r["plan"])
        if len(plan) > 0:
            plan = plan.rename(columns={"week": "Week", "opp": "Opponent", "median": "Median", "floor": "Floor",
                                        "ceiling": "Ceiling", "avail": "Chance active", "notes": "Notes"})
            for col in ["Median", "Floor", "Ceiling"]:
                plan[col] = plan[col].round(1)
            st.markdown("**Week-by-week plan**")
            st.dataframe(plan, hide_index=True)


def player_label(df, pid):
    r = df.loc[pid]
    return r["name"] + " (" + r["team"] + " " + r["position"] + ")"


# ---------------------------------------------------------------- start

if not data_loader.data_exists():
    st.error("No data found. Run `python pipeline/update_data.py` once, or trigger the GitHub Action called Update data.")
    st.stop()

st.title("Framework Fantasy Advisor")
st.caption("Evaluations built on one analytical framework: target consolidation, target cannibalization, "
           "role-based RB and TE logic, rushing-floor QBs, and dynamic injury redistribution.")

# ---- sidebar: league settings and roster
st.sidebar.header("League settings")
scoring = st.sidebar.radio("Scoring", ["PPR", "Half-PPR", "Standard"], horizontal=True)
pass_td = st.sidebar.radio("Passing TD", [4, 6], horizontal=True)
teams = st.sidebar.number_input("Teams", min_value=6, max_value=20, value=12, step=1)
superflex_on = st.sidebar.checkbox("Superflex", value=False)
with st.sidebar.expander("Lineup slots"):
    slot_qb = st.number_input("QB", 1, 2, 1)
    slot_rb = st.number_input("RB", 0, 4, 2)
    slot_wr = st.number_input("WR", 0, 4, 2)
    slot_te = st.number_input("TE", 0, 2, 1)
    slot_flex = st.number_input("FLEX (RB/WR/TE)", 0, 3, 1)
    slot_sf = st.number_input("SUPERFLEX slots", 0, 2, 1 if superflex_on else 0)

ppr_value = {"PPR": 1.0, "Half-PPR": 0.5, "Standard": 0.0}[scoring]
league = model.make_league(ppr=ppr_value, pass_td=int(pass_td), teams=int(teams), qb=int(slot_qb), rb=int(slot_rb),
                           wr=int(slot_wr), te=int(slot_te), flex=int(slot_flex),
                           superflex=int(slot_sf) if superflex_on else 0)

st.sidebar.header("My roster")
roster_text = st.sidebar.text_area("One player per line (or comma separated)", height=220,
                                   placeholder="Josh Allen\nJahmyr Gibbs\nCeeDee Lamb\n...")

m = get_model(league)
df = m["players"]
name_index = trade.build_name_index(df)
roster_ids, roster_missing = trade.parse_players(roster_text, df, name_index)
if len(roster_ids) > 0:
    st.sidebar.success(str(len(roster_ids)) + " players matched")
if len(roster_missing) > 0:
    st.sidebar.warning("Could not match: " + ", ".join(roster_missing))

meta = m["meta"]
st.caption("Data through Week " + str(meta["last_week"]) + ", projecting Week " + str(meta["next_week"])
           + ". Updated " + meta["updated_utc"] + " UTC. Consensus as of " + meta["consensus_date"] + ".")
if meta["injuries_week"] < meta["next_week"]:
    st.caption("Injury report is from Week " + str(meta["injuries_week"]) + ". Recheck statuses before kickoff.")

tab_rank, tab_eval, tab_compare, tab_trade, tab_chat = st.tabs(
    ["Rankings & Waivers", "Player Evaluator", "Compare", "Trade Analyzer", "Chat Advisor"])

# ---------------------------------------------------------------- rankings
with tab_rank:
    c1, c2, c3 = st.columns([2, 1, 1])
    pos_pick = c1.radio("Position", ["All", "QB", "RB", "WR", "TE"], horizontal=True)
    top_n = c2.slider("Show top", 10, 100, 40, step=5)
    radar_on = c3.checkbox("Waiver radar")
    if radar_on:
        max_owned = st.slider("Max rostered %", 5, 100, int(settings.WAIVER_MAX_OWNED), step=5)
        table = model.waiver_radar(df, max_owned)
        st.caption("Players below the rostered threshold, ranked by rest-of-season value over replacement.")
    else:
        table = df.sort_values("trade_value", ascending=False)
    if pos_pick != "All":
        table = table[table["position"] == pos_pick]
    table = table.head(top_n)
    show = pd.DataFrame({
        "Player": table["name"], "Team": table["team"], "Pos": table["position"],
        "Trade Value": table["trade_value"], "ROS Rank": table["ros_rank"].astype(int),
        "Floor": table["next_floor"].round(1), "Median": table["next_median"].round(1),
        "Ceiling": table["next_ceiling"].round(1), "Risk": table["injury_risk"].round(0),
        "Status": table["status"], "Edge": table["edge"].str.slice(0, 60),
    })
    st.dataframe(show, hide_index=True,
                 column_config={"Trade Value": st.column_config.ProgressColumn("Trade Value", min_value=0, max_value=100, format="%d")})
    st.caption("Floor, median, and ceiling are for Week " + str(meta["next_week"]) + ". A zero means bye week.")

# ---------------------------------------------------------------- evaluator
with tab_eval:
    ordered_ids = list(df.sort_values("trade_value", ascending=False).index)
    pick = st.selectbox("Player", ordered_ids, format_func=lambda pid: player_label(df, pid), key="eval_pick")
    show_player(pick, m)

# ---------------------------------------------------------------- compare
with tab_compare:
    picks = st.multiselect("Pick 2 to 4 players", ordered_ids, max_selections=4,
                           format_func=lambda pid: player_label(df, pid), key="compare_picks")
    if len(picks) >= 2:
        part = trade.rank_for_week(picks, df)
        scale = max(part["next_ceiling"].max() * 1.1, 1)
        columns = st.columns(len(picks))
        for i, (pid, r) in enumerate(part.iterrows()):
            with columns[i]:
                st.markdown("**" + r["name"] + "**")
                st.caption(r["team"] + " " + r["position"] + " | " + r["next_opp"])
                st.markdown(range_bar(r["next_floor"], r["next_median"], r["next_ceiling"], scale), unsafe_allow_html=True)
                st.metric("Trade Value", int(r["trade_value"]))
                st.write("ROS rank: " + r["position"] + str(int(r["ros_rank"])))
                st.write("Target share: " + str(round(r["tgt_share"] * 100, 1)) + "%")
                st.write("Risk: " + str(int(round(r["injury_risk"]))) + "/100")
                rules = r["rules"][:2]
                for rule in rules:
                    st.caption("- " + rule)
        st.success(trade.start_sit_text(part))
    else:
        st.info("Select at least two players.")

# ---------------------------------------------------------------- trade analyzer
with tab_trade:
    st.write("Enter the players on each side. Add your roster in the sidebar for roster-aware advice.")
    t1, t2 = st.columns(2)
    give_text = t1.text_area("You give", height=120, placeholder="Player A\nPlayer B")
    get_text = t2.text_area("You get", height=120, placeholder="Player C")
    use_ai = st.checkbox("Add AI analysis", value=True)
    if st.button("Analyze trade", type="primary"):
        give_ids, give_missing = trade.parse_players(give_text, df, name_index)
        get_ids, get_missing = trade.parse_players(get_text, df, name_index)
        if len(give_missing) + len(get_missing) > 0:
            st.warning("Could not match: " + ", ".join(give_missing + get_missing))
        if len(give_ids) == 0 or len(get_ids) == 0:
            st.error("Enter at least one player on each side.")
        else:
            result = trade.analyze_trade(roster_ids, give_ids, get_ids, df, league, m["slots"])
            give_names = [df.loc[p, "name"] for p in give_ids]
            get_names = [df.loc[p, "name"] for p in get_ids]
            if result["verdict"] == "ACCEPT":
                st.success("Verdict: ACCEPT")
            elif result["verdict"] == "REJECT":
                st.error("Verdict: REJECT")
            else:
                st.warning("Verdict: CLOSE CALL")
            k1, k2, k3 = st.columns(3)
            k1.metric("Trade value out", int(round(result["value_give"])))
            k2.metric("Trade value in", int(round(result["value_get"])), delta=int(round(result["value_gain"])))
            if result["lineup_gain"] is not None:
                k3.metric("Lineup change per week", round(result["lineup_gain"], 1))
            text = None
            if use_ai and chat_allowed()[0] and len(get_keys()) > 0:
                with st.spinner("Writing analysis..."):
                    text, error = llm.explain_trade(result, give_names, get_names, m, get_keys(), give_ids, get_ids)
                if text is not None:
                    record_chat_use()
            if text is None:
                text = trade.trade_summary_text(result, give_names, get_names)
            st.write(text)

            if result["has_roster"]:
                st.markdown("**Roster balance**")
                balance = []
                for pos in trade.SLOT_ORDER:
                    balance.append({"Position": pos, "Before": result["grades_before"][pos]["label"],
                                    "After": result["grades_after"][pos]["label"]})
                st.dataframe(pd.DataFrame(balance), hide_index=True)
                after_rows = [{"Slot": x["slot"], "Player": x["name"], "Proj. pts/gm": round(x["points"], 1)}
                              for x in result["lineup_after"]["slots"]]
                st.markdown("**Best lineup after the trade**")
                st.dataframe(pd.DataFrame(after_rows), hide_index=True)
                for conflict in result["bye_conflicts"]:
                    st.warning("Bye-week stack: " + conflict)
            for flag in result["injury_flags"]:
                st.warning("Availability risk: " + flag)
            diff = result["playoff_sos_get"] - result["playoff_sos_give"]
            st.caption("Playoff schedule (Weeks 15-17), 1.00 is average: giving " + str(round(result["playoff_sos_give"], 2))
                       + ", getting " + str(round(result["playoff_sos_get"], 2)) + ".")

# ---------------------------------------------------------------- chat
with tab_chat:
    keys = get_keys()
    if len(keys) == 0:
        st.info("The AI chat needs a free Gemini or Groq key (see the README). Without one, you still get "
                "the data cards for any player you mention.")
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
    question = st.chat_input("Ask about a trade, start/sit, or waiver pickup")
    if question:
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            ok, why = chat_allowed()
            answer = None
            if len(keys) > 0 and ok:
                with st.spinner("Thinking..."):
                    answer, error = llm.answer_question(question, m, roster_ids, keys)
                if answer is not None:
                    record_chat_use()
                else:
                    st.caption("AI unavailable right now (" + str(error) + "). Showing raw framework cards instead.")
            elif len(keys) > 0 and not ok:
                st.caption(why)
            if answer is None:
                mentioned = llm.find_mentioned_players(question, df)
                lines = []
                for pid in mentioned:
                    r = df.loc[pid]
                    lines.append("**" + r["name"] + "** (" + r["team"] + " " + r["position"] + "): " + r["headline"]
                                 + " Next week " + str(round(r["next_floor"], 1)) + " / " + str(round(r["next_median"], 1))
                                 + " / " + str(round(r["next_ceiling"], 1)) + ". Trade value " + str(int(r["trade_value"])) + ".")
                answer = "\n\n".join(lines) if len(lines) > 0 else "I could not find a player name in that question. Try the full name."
            st.write(answer)
        st.session_state["messages"].append({"role": "assistant", "content": answer})
