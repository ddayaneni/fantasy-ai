# tests/app_test.py  -- run: python tests/app_test.py   (runs the app headless and clicks through it)
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120)
at.run()
print("exceptions on load:", [e.value for e in at.exception])

# fill roster and a trade, then click Analyze
at.sidebar.text_area[0].set_value("Josh Allen\nJahmyr Gibbs\nCeeDee Lamb\nTrey McBride\nTerry McLaurin\nDerrick Henry\nTee Higgins")
at.run()
print("roster message:", [s.value for s in at.sidebar.success])
tab_texts = at.text_area
for ta in tab_texts:
    if ta.label == "You give":
        ta.set_value("Terry McLaurin\nDerrick Henry")
    if ta.label == "You get":
        ta.set_value("Chuba Hubbard")
at.run()
for b in at.button:
    if b.label == "Analyze trade":
        b.click()
at.run()
print("exceptions after trade:", [e.value for e in at.exception])
print([s.value for s in at.success], [w.value for w in at.warning], [e.value for e in at.error])
print([m.label + "=" + str(m.value) for m in at.metric][:12])
for md in at.markdown[-6:]:
    print("MD:", md.value[:150])
