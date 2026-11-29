# tests/calibration_test.py  -- run: python tests/calibration_test.py
# Proves the Boom/Bust percentages match what really happened in past weeks this season.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
import calibrate
from engine import data_loader

failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


data = data_loader.load_all()
rows = calibrate.backtest_rows(data, calibration=data["calibration"])
rows["bust"] = rows["actual"] < rows["bust_thr"]
rows["boom"] = rows["actual"] >= rows["boom_thr"]
rows["below"] = rows["actual"] < rows["median"]
check("Enough past games to judge", len(rows) >= 600, str(len(rows)) + " games")
check("About half of games land below the typical-week projection", 0.45 <= rows["below"].mean() <= 0.55, str(round(rows["below"].mean(), 3)))
bust_gap = abs(rows["bust_pct"].mean() - 100 * rows["bust"].mean())
boom_gap = abs(rows["boom_pct"].mean() - 100 * rows["boom"].mean())
check("Predicted bust % is within 3 points of reality", bust_gap <= 3, "predicted " + str(round(rows["bust_pct"].mean(), 1)) + " vs actual " + str(round(100 * rows["bust"].mean(), 1)))
check("Predicted boom % is within 3 points of reality", boom_gap <= 3, "predicted " + str(round(rows["boom_pct"].mean(), 1)) + " vs actual " + str(round(100 * rows["boom"].mean(), 1)))
for pos in ["QB", "RB", "WR", "TE"]:
    part = rows[rows["pos"] == pos]
    gap_b = abs(part["bust_pct"].mean() - 100 * part["bust"].mean())
    gap_o = abs(part["boom_pct"].mean() - 100 * part["boom"].mean())
    check(pos + " bust and boom are each within 6 points of reality", gap_b <= 6 and gap_o <= 6, "bust gap " + str(round(gap_b, 1)) + ", boom gap " + str(round(gap_o, 1)) + " (" + str(len(part)) + " games)")

print()
if len(failures) == 0:
    print("ALL CALIBRATION CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
