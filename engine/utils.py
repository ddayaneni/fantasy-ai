# engine/utils.py
import re

TEAM_ALIASES = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "ARZ": "ARI", "BLT": "BAL",
                "CLV": "CLE", "HST": "HOU", "SD": "LAC", "STL": "LA", "OAK": "LV",
                "LVR": "LV", "NWE": "NE", "GNB": "GB", "KAN": "KC", "SFO": "SF",
                "TAM": "TB", "NOR": "NO"}


def clean_team(team):
    if team is None or team != team:
        return ""
    team = str(team).upper()
    return TEAM_ALIASES.get(team, team)


def clean_name(name):
    name = str(name).lower()
    name = name.replace(".", "").replace("'", "").replace("-", " ")
    name = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", name)
    name = re.sub(r"[^a-z ]", "", name)
    return " ".join(name.split())


def clip(value, low, high):
    if value is None or value != value:
        return low
    return max(low, min(high, value))


def safe(value, default=0.0):
    if value is None or value != value:
        return default
    return value
