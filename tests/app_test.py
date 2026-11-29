# tests/app_test.py  -- run: python tests/app_test.py
# Runs the app headless, clicks through it, and proves two visitors never share data.
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from streamlit.testing.v1 import AppTest

failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


def new_session():
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=180)
    at.run()
    return at


def text_area(at, key):
    for ta in at.text_area:
        if ta.key == key:
            return ta
    return None


alice = new_session()
check("App loads with no errors", len(alice.exception) == 0, str([e.value for e in alice.exception]))
check("Six tabs exist", len(alice.tabs) == 6, str([t.label for t in alice.tabs]))

# --- two visitors, different rosters
bob = new_session()
text_area(alice, "roster_text").set_value("Josh Allen\nJahmyr Gibbs\nAJ Brown\nKenneth Walker").run()
text_area(bob, "roster_text").set_value("Patrick Mahomes\nCMC").run()
check("Alice roster saved", text_area(alice, "roster_text").value.startswith("Josh Allen"))
check("Bob roster is his own", text_area(bob, "roster_text").value.startswith("Patrick Mahomes"))
alice.run()
check("Alice still has her own roster after Bob typed", text_area(alice, "roster_text").value.startswith("Josh Allen"))

# --- chat history isolation
alice.chat_input[0].set_value("How good is Jahmyr Gibbs?").run()
check("Alice chat works", len(alice.session_state["messages"]) == 2, str(len(alice.session_state["messages"])))
bob.run()
check("Bob has no chat history", "messages" not in bob.session_state or len(bob.session_state["messages"]) == 0)

# --- trade with fuzzy names, then the result survives a rerun
text_area(alice, "give_text").set_value("AJ Brown").run()
text_area(alice, "get_text").set_value("Kenneth Walker").run()
for b in alice.button:
    if b.key == "trade_go":
        b.click()
alice.run()
check("Trade runs with no errors", len(alice.exception) == 0, str([e.value for e in alice.exception]))
check("Trade result stored for Alice only", "trade_out" in alice.session_state and "trade_out" not in bob.session_state)

# --- search box on the Player tab
for ti in alice.text_input:
    if ti.key == "player_search":
        ti.set_value("aj brown")
alice.run()
check("Player search runs with no errors", len(alice.exception) == 0)

print()
if len(failures) == 0:
    print("ALL APP CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
