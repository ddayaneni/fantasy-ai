# engine/names.py
# Forgiving player-name matching: punctuation, suffixes, nicknames, initials, typos.

import difflib

from engine.utils import clean_name

NAME_GROUPS = [
    ["pat", "patrick"], ["mike", "michael"], ["chris", "christian", "christopher"],
    ["matt", "matthew"], ["josh", "joshua"], ["will", "william", "billy"],
    ["zach", "zachary", "zack"], ["tom", "thomas"], ["dave", "david"],
    ["jon", "jonathan"], ["ken", "kenny", "kenneth"], ["tony", "anthony"],
    ["rob", "robert", "bobby", "bob"], ["nick", "nicholas"], ["alex", "alexander"],
    ["andy", "andrew", "drew"], ["ben", "benjamin"], ["dan", "daniel", "danny"],
    ["tim", "timothy"], ["joe", "joseph"], ["jim", "james", "jimmy"],
    ["cam", "cameron"], ["jake", "jacob"], ["sam", "samuel"], ["zeke", "ezekiel"],
]

NICKNAMES = {
    "cmc": "christian mccaffrey", "jsn": "jaxon smith njigba", "arsb": "amon ra st brown",
    "hollywood brown": "marquise brown", "juju": "juju smith schuster", "tank": "tank dell",
    "mahomes": "patrick mahomes", "gibbs": "jahmyr gibbs", "kupp": "cooper kupp",
}


def squash(key):
    return key.replace(" ", "")


def name_variants(key):
    parts = key.split(" ")
    variants = [key]
    if len(parts) >= 2:
        for group in NAME_GROUPS:
            if parts[0] in group:
                for other in group:
                    if other != parts[0]:
                        variants.append(" ".join([other] + parts[1:]))
    return variants


def build_index(df):
    # Highest priority = in the relevant pool, then higher trade value
    entries = []
    for pid, r in df.iterrows():
        key = clean_name(r["name"])
        priority = (1 if r.get("in_pool", True) else 0, float(r["trade_value"]))
        entries.append({"pid": pid, "key": key, "tokens": key.split(" "), "priority": priority, "name": r["name"]})
    entries.sort(key=lambda e: e["priority"], reverse=True)
    exact = {}
    squashed = {}
    for e in entries:
        if e["key"] not in exact:
            exact[e["key"]] = e
        if squash(e["key"]) not in squashed:
            squashed[squash(e["key"])] = e
    return {"entries": entries, "exact": exact, "squashed": squashed}


def resolve(text, index):
    # Returns (player_id or None, note). The note explains any non-exact match.
    key = clean_name(text)
    if key == "":
        return None, ""
    key = NICKNAMES.get(key, key)
    exact = index["exact"]

    for variant in name_variants(key):
        if variant in exact:
            e = exact[variant]
            note = "" if variant == key else "Matched \"" + text.strip() + "\" to " + e["name"]
            return e["pid"], note

    if squash(key) in index["squashed"]:
        e = index["squashed"][squash(key)]
        return e["pid"], ""

    parts = key.split(" ")
    entries = index["entries"]

    # "K Walker" style: first initial plus last name
    if len(parts) >= 2 and len(parts[0]) == 1:
        hits = [e for e in entries if e["tokens"][-1] == parts[-1] and e["tokens"][0].startswith(parts[0])]
        if len(hits) > 0:
            return hits[0]["pid"], "Matched \"" + text.strip() + "\" to " + hits[0]["name"]

    # one word: last name or first name
    if len(parts) == 1:
        hits = [e for e in entries if e["tokens"][-1] == key or e["tokens"][0] == key]
        if len(hits) > 0:
            note = "Matched \"" + text.strip() + "\" to " + hits[0]["name"]
            if len(hits) > 1:
                note += " (picked the most valuable of " + str(len(hits)) + " matches; type the full name to change it)"
            return hits[0]["pid"], note

    # every word typed appears in the name
    hits = [e for e in entries if all(p in e["tokens"] for p in parts)]
    if len(hits) > 0:
        return hits[0]["pid"], "Matched \"" + text.strip() + "\" to " + hits[0]["name"]

    # typos
    close = difflib.get_close_matches(key, list(exact.keys()), n=1, cutoff=0.78)
    if len(close) > 0:
        e = exact[close[0]]
        return e["pid"], "Matched \"" + text.strip() + "\" to " + e["name"]
    return None, ""


def search(text, index, limit=10):
    # Live search: every typed fragment must appear somewhere in the name
    key = clean_name(text)
    if key == "":
        return []
    key = NICKNAMES.get(key, key)
    fragments = key.split(" ")
    hits = []
    for e in index["entries"]:
        joined = e["key"]
        if all(f in joined for f in fragments):
            hits.append(e["pid"])
        if len(hits) >= limit:
            break
    if len(hits) == 0:
        close = difflib.get_close_matches(key, list(index["exact"].keys()), n=limit, cutoff=0.6)
        hits = [index["exact"][c]["pid"] for c in close]
    return hits
