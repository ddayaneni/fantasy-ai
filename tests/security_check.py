# tests/security_check.py  -- run: python tests/security_check.py
# Makes sure no API key can leak into a public GitHub repo.
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
problems = []

# 1. .gitignore must block secrets
ignore = open(os.path.join(ROOT, ".gitignore")).read()
for needed in [".streamlit/secrets.toml", ".env"]:
    if needed not in ignore:
        problems.append(".gitignore is missing " + needed)

# 2. No real-looking keys anywhere in the project files
patterns = {"Google key": r"AIza[0-9A-Za-z_\-]{30,}", "Groq key": r"gsk_[0-9A-Za-z]{20,}",
            "Generic long secret": r"(?i)(api[_-]?key|secret|token)\s*=\s*[\"'][A-Za-z0-9_\-]{30,}[\"']"}
skip_dirs = {".git", ".venv", "__pycache__", "data"}
code_files = []
for folder, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in skip_dirs]
    for name in files:
        if name.endswith((".py", ".toml", ".yml", ".md", ".txt", ".example")) or name == ".gitignore":
            code_files.append(os.path.join(folder, name))
for path in code_files:
    if path.endswith("security_check.py"):
        continue
    text = open(path, errors="ignore").read()
    for label, pattern in patterns.items():
        if label == "Generic long secret":
            text_to_scan = text.replace("paste-your-free-gemini-key-here", "").replace("paste-your-free-groq-key-here", "")
        else:
            text_to_scan = text
        if re.search(pattern, text_to_scan):
            problems.append(label + " pattern found in " + os.path.relpath(path, ROOT))

# 3. A real secrets file must never be in the folder you upload
real_secret = os.path.join(ROOT, ".streamlit", "secrets.toml")
if os.path.exists(real_secret):
    print("NOTE: .streamlit/secrets.toml exists locally. That is fine because .gitignore blocks it.")

# 4. Keys are read only from env vars or st.secrets, and never printed or displayed
app = open(os.path.join(ROOT, "app.py")).read()
llm = open(os.path.join(ROOT, "engine", "llm.py")).read()
if "os.environ.get(secret" not in app or "st.secrets[secret]" not in app:
    problems.append("app.py should read keys from os.environ and st.secrets")
for label, text in [("app.py", app), ("llm.py", llm)]:
    if re.search(r"(print|st\.write|st\.text|st\.caption|st\.error|st\.info)\([^)]*(key|KEY)[^)]*\)", text):
        for line in text.splitlines():
            if re.search(r"(print|st\.write|st\.text|st\.caption|st\.error|st\.info)\(", line) and re.search(r"\bkeys?\b", line):
                problems.append(label + " may display a key: " + line.strip()[:80])
if "redact(" not in llm:
    problems.append("llm.py should redact keys from error messages")
if "x-goog-api-key" not in llm:
    problems.append("Gemini key should be sent in a header, not in the URL")

# 5. The test must also prove redact() works
sys.path.insert(0, ROOT)
from engine import llm as llm_module
cleaned = llm_module.redact("failed with key SECRET123 in text", {"gemini": "SECRET123"})
if "SECRET123" in cleaned:
    problems.append("redact() did not hide the key")

if len(problems) == 0:
    print("SECURITY CHECK PASSED (" + str(len(code_files)) + " files scanned)")
else:
    print("SECURITY CHECK FAILED")
    for p in problems:
        print(" -", p)
    sys.exit(1)
