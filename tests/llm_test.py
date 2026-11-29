# tests/llm_test.py  -- run: python tests/llm_test.py
# Fakes the network to prove rate limits, timeouts, and bad replies never crash the app.
import os
import sys
from unittest import mock

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import llm

failures = []


def check(label, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + ("  " + detail if detail else ""))
    if not ok:
        failures.append(label)


class FakeResponse:
    def __init__(self, status, body=None, headers=None):
        self.status_code = status
        self._body = body or {}
        self.headers = headers or {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError("HTTP " + str(self.status_code))


good_gemini = {"candidates": [{"content": {"parts": [{"text": "Start him."}]}}]}
good_groq = {"choices": [{"message": {"content": "Groq says start him."}}]}
keys = {"gemini": "SECRETKEY1", "groq": "SECRETKEY2"}

with mock.patch("engine.llm.time.sleep"):
    # 1. normal success
    with mock.patch("engine.llm.requests.post", return_value=FakeResponse(200, good_gemini)) as post:
        text, error = llm.ask_llm(keys, "hi")
        body = post.call_args.kwargs["json"]
        check("Gemini success returns text", text == "Start him." and error is None)
        check("Key is sent in a header, not the URL", "SECRETKEY1" not in post.call_args.args[0]
              and post.call_args.kwargs["headers"]["x-goog-api-key"] == "SECRETKEY1")
        check("Thinking is turned off for flash", body["generationConfig"]["thinkingConfig"]["thinkingBudget"] == 0)

    # 2. rate limited everywhere (429) -> friendly message, no crash
    with mock.patch("engine.llm.requests.post", return_value=FakeResponse(429, headers={"Retry-After": "1"})):
        text, error = llm.ask_llm(keys, "hi")
        check("429 everywhere gives a friendly error", text is None and "busy" in error.lower())
        check("Error never contains a key", "SECRETKEY" not in error)

    # 3. timeouts -> friendly message, no crash
    with mock.patch("engine.llm.requests.post", side_effect=requests.exceptions.Timeout("slow")):
        text, error = llm.ask_llm(keys, "hi")
        check("Timeouts do not crash", text is None and error is not None)

    # 4. Gemini rate limited, Groq works -> falls back
    def flaky(url, **kwargs):
        if "googleapis" in url:
            return FakeResponse(429)
        return FakeResponse(200, good_groq)
    with mock.patch("engine.llm.requests.post", side_effect=flaky):
        text, error = llm.ask_llm(keys, "hi")
        check("Falls back to Groq when Gemini is limited", text == "Groq says start him.")

    # 5. first Gemini model missing (404), lighter model works
    calls = []
    def model_missing(url, **kwargs):
        calls.append(url)
        if "gemini-2.5-flash:" in url:
            return FakeResponse(404)
        return FakeResponse(200, good_gemini)
    with mock.patch("engine.llm.requests.post", side_effect=model_missing):
        text, error = llm.ask_llm({"gemini": "SECRETKEY1"}, "hi")
        check("Tries the next Gemini model when one is rejected", text == "Start him." and len(calls) == 2)

    # 6. empty or blocked reply -> handled
    with mock.patch("engine.llm.requests.post", return_value=FakeResponse(200, {"candidates": [{"finishReason": "SAFETY"}]})):
        text, error = llm.ask_llm({"gemini": "SECRETKEY1"}, "hi")
        check("Empty replies do not crash", text is None and error is not None)

    # 7. no keys at all
    text, error = llm.ask_llm({}, "hi")
    check("No key gives a clear message", text is None and "not set up" in error)

# 8. the full question-to-prompt path carries the bust and boom numbers
from engine import data_loader, model
data = data_loader.load_all()
m = model.build_model(data, model.make_league())
star = m["players"].sort_values("trade_value", ascending=False).iloc[0]
with mock.patch("engine.llm.time.sleep"), mock.patch("engine.llm.requests.post", return_value=FakeResponse(200, good_gemini)) as post:
    text, error = llm.answer_question("Should I start " + star["name"] + " this week?", m, [], {"gemini": "SECRETKEY1"})
    sent = post.call_args.kwargs["json"]
    prompt = sent["contents"][0]["parts"][0]["text"]
    system = sent["systemInstruction"]["parts"][0]["text"]
    check("The prompt sent to the AI includes his bust and boom numbers", "bust_chance_percent" in prompt and "boom_line_points" in prompt and star["name"] in prompt)
    check("The system prompt asks the AI to quote bust and boom lines", "bust line" in system and "boom line" in system and "safer" in system)

print()
if len(failures) == 0:
    print("ALL LLM CHECKS PASSED")
else:
    print(str(len(failures)) + " CHECK(S) FAILED")
    sys.exit(1)
