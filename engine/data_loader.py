# engine/data_loader.py
import os
import json
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def data_exists():
    return os.path.exists(os.path.join(DATA_DIR, "weekly.csv"))


def load_all():
    data = {}
    for name in ["weekly", "players", "teams", "schedule", "injuries", "consensus"]:
        data[name] = pd.read_csv(os.path.join(DATA_DIR, name + ".csv"))
    with open(os.path.join(DATA_DIR, "meta.json")) as f:
        data["meta"] = json.load(f)
    return data
