# engine/llm.py
# The reasoning layer. The math is already done by the engine. The LLM only
# explains it, in an analyst voice, using the numbers it is handed.
# Works with a free Gemini key or a free Groq key. No key means the app falls back to plain rule-based text.

import json
import requests

import settings
from engine import model
from engine.utils import clean_name

SYSTEM_PROMPT = """You are a sharp, direct fantasy football analyst. You work for one analytical framework and no other.

FRAMEWORK
- Target Consolidation: an undisputed alpha receiver with a good QB gets a big target share and a high floor and ceiling.
- Target Cannibalization: a talented receiver in a crowded passing game has a volatile floor, unless his own target share is huge.
- RBs are judged by snaps, goal-line work, receiving role, offensive line, and game script. Older RBs fade unless their workload is locked in.
- QBs gain floor from rushing. Skill positions only.

RULES
- Use ONLY the numbers and facts in the DATA block. Never invent a stat, injury, or news item.
- If something you need is not in the DATA block, say so in one short sentence.
- Lead with the verdict in the first sentence. Then give two to four short reasons that cite the triggered framework rules and the numbers.
- If a player has a framework_edge, mention it.
- If you are given the user's roster, use positional strength and weakness to decide.
- Be concise. No filler, no hedging paragraphs, no emojis."""


def call_gemini(key, system_text, user_text):
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + settings.GEMINI_MODEL + ":generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 900},
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    response = requests.post(url, headers=headers, json=body, timeout=45)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_groq(key, system_text, user_text):
    url = "https://api.groq.com/openai/v1/chat/completions"
    body = {
        "model": settings.GROQ_MODEL,
        "messages": [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
        "temperature": 0.3,
        "max_tokens": 900,
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
    response = requests.post(url, headers=headers, json=body, timeout=45)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def ask_llm(keys, user_text):
    # keys is a dict like {"gemini": "...", "groq": "..."}. Returns (text, error).
    errors = []
    if keys.get("gemini"):
        try:
            return call_gemini(keys["gemini"], SYSTEM_PROMPT, user_text), None
        except Exception as e:
            errors.append("Gemini: " + str(e)[:120])
    if keys.get("groq"):
        try:
            return call_groq(keys["groq"], SYSTEM_PROMPT, user_text), None
        except Exception as e:
            errors.append("Groq: " + str(e)[:120])
    if len(errors) == 0:
        return None, "No LLM key is set."
    return None, " | ".join(errors)


def find_mentioned_players(question, df, limit=8):
    q = " " + clean_name(question) + " "
    hits = []
    ordered = df.sort_values("trade_value", ascending=False)
    for pid, r in ordered.iterrows():
        full = clean_name(r["name"])
        if " " + full + " " in q:
            hits.append(pid)
    if len(hits) == 0:
        # last names, only for players who are fantasy-relevant, and only if the last name is unique
        top = ordered.head(150)
        last_names = {}
        for pid, r in top.iterrows():
            last = clean_name(r["name"]).split(" ")[-1]
            last_names.setdefault(last, []).append(pid)
        for last, pids in last_names.items():
            if len(last) >= 4 and len(pids) == 1 and " " + last + " " in q:
                hits.append(pids[0])
    return hits[:limit]


def build_context(question, m, roster_ids):
    df = m["players"]
    lines = []
    lines.append("LEAGUE: " + json.dumps(m["league"]))
    lines.append("DATA AS OF: week " + str(m["meta"]["last_week"]) + " results, projecting week " + str(m["meta"]["next_week"])
                 + ". Injury report is from week " + str(m["meta"]["injuries_week"]) + ".")
    mentioned = find_mentioned_players(question, df)
    cards = [model.player_card(df.loc[pid]) for pid in mentioned]
    lines.append("PLAYERS MENTIONED: " + json.dumps(cards))

    q = question.lower()
    if "waiver" in q or "pick up" in q or "pickup" in q or "add" in q.split():
        radar = model.waiver_radar(df, settings.WAIVER_MAX_OWNED).head(10)
        lines.append("WAIVER RADAR (owned under " + str(int(settings.WAIVER_MAX_OWNED)) + "%): "
                     + json.dumps([model.player_card(r) for _, r in radar.iterrows()]))

    if len(roster_ids) > 0:
        from engine import trade
        lineup = trade.best_lineup(roster_ids, df, m["league"])
        grades = trade.position_grades(lineup, df, m["league"], m["slots"])
        roster_lines = []
        for pid in roster_ids:
            if pid in df.index:
                r = df.loc[pid]
                roster_lines.append(r["name"] + " " + r["position"] + " TV " + str(int(r["trade_value"]))
                                    + " next " + str(round(r["next_median"], 1)))
        lines.append("USER ROSTER: " + "; ".join(roster_lines))
        lines.append("USER POSITION STRENGTH: " + json.dumps({k: v["label"] for k, v in grades.items()}))
    return "\n".join(lines)


def answer_question(question, m, roster_ids, keys):
    context = build_context(question, m, roster_ids)
    prompt = "DATA\n" + context + "\n\nQUESTION\n" + question
    return ask_llm(keys, prompt)


def explain_trade(result, give_names, get_names, m, keys, give_ids, get_ids):
    df = m["players"]
    facts = {
        "verdict_from_math": result["verdict"],
        "value_given": round(result["value_give"]), "value_received": round(result["value_get"]),
        "lineup_change_points_per_week": None if result["lineup_gain"] is None else round(result["lineup_gain"], 1),
        "playoff_schedule_ratio_given": round(result["playoff_sos_give"], 2),
        "playoff_schedule_ratio_received": round(result["playoff_sos_get"], 2),
        "bye_weeks_received": result["byes_get"],
        "injury_flags_received": result["injury_flags"],
        "give": [model.player_card(df.loc[p]) for p in give_ids],
        "get": [model.player_card(df.loc[p]) for p in get_ids],
    }
    if result["has_roster"]:
        facts["position_strength_before"] = {k: v["label"] for k, v in result["grades_before"].items()}
        facts["position_strength_after"] = {k: v["label"] for k, v in result["grades_after"].items()}
        facts["bye_conflicts"] = result["bye_conflicts"]
    prompt = ("DATA\nLEAGUE: " + json.dumps(m["league"]) + "\nTRADE ANALYSIS: " + json.dumps(facts)
              + "\n\nQUESTION\nShould the user accept this trade? Keep the math verdict unless the data clearly contradicts it.")
    return ask_llm(keys, prompt)
