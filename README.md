# Framework Fantasy Advisor

A free fantasy football tool that evaluates players with one analytical framework
(target consolidation, target cannibalization, role-based RB/TE logic, rushing-floor QBs,
injury redistribution) instead of consensus rankings. Costs $0 to build, host, and run.

## What is in here

| Path | What it does |
|---|---|
| `settings.py` | Every weight and threshold in the framework. Edit a number, rerun. |
| `pipeline/update_data.py` | Pulls free nflverse data into `data/*.csv`. No scraping, no keys. |
| `engine/model.py` | Math layer: projections, floor/median/ceiling, trade value, framework rules. |
| `engine/trade.py` | Roster parsing, best-lineup math, trade analyzer, start/sit. |
| `engine/llm.py` | LLM layer (free Gemini or Groq). Explains the math, never invents numbers. |
| `app.py` | The web app. Five tabs. |
| `.github/workflows/update-data.yml` | Refreshes data Tuesday morning, Sunday morning, Sunday midday. |
| `tests/` | `smoke_test.py` checks the model, `app_test.py` clicks through the app headlessly. |

## Metrics the engine uses, ranked by weight

1. **Tier 1:** target share, snap share, air-yards share and WOPR, red-zone target share, RB opportunity (snaps, inside-10 carries, receiving role), team pass rate and volume, Vegas implied team total and spread.
2. **Tier 2:** QB EPA/play and target concentration, competition index (viable teammates, top-two share), defense versus position (strength of schedule), team rush success (offensive line proxy), injury status and games missed, age and career touches.
3. **Tier 3:** weather, draft capital and years in league, bye week, Weeks 15-17 schedule, consensus rank (only used to flag a Framework Edge, never as an input).

## Known limits (honest list)

- Routes run and targets per route run are not in free data. Snap share stands in for them.
- Shadow-CB matchups are paywalled. Matchups use defense-versus-position results instead.
- The injury-risk bar is a transparent heuristic (position, age, games missed, report status), not a medical prediction.
- The consensus feed is weekly. Edge flags compare next-week ranks, not rest-of-season.
- Injury reports update when nflverse posts them. Check inactives before kickoff.
- Hot players are projected hot because recent weeks get 60% weight. Change `RECENT_WEIGHT` in `settings.py` if you want it calmer.
- In the offseason the app shows last season's final data until mid-September.

## Deployment checklist (Mac, all free)

**A. Run it on your Mac first**
1. Install Python 3.11+ from python.org if you do not have it. Open Terminal.
2. `cd` into this folder, then:
   `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. `python pipeline/update_data.py` (takes a minute or two)
4. `streamlit run app.py` and open the link it prints.

**B. Put it on GitHub**
1. Make a new **public** repo on github.com (no README, no license).
2. In Terminal inside this folder:
   `git init && git add . && git commit -m "First version"`
   `git branch -M main`
   `git remote add origin https://github.com/YOUR-NAME/YOUR-REPO.git`
   `git push -u origin main`
3. On GitHub: Settings, Actions, General, Workflow permissions, choose **Read and write permissions**, Save.
4. Actions tab, **Update data**, **Run workflow** once to confirm it works.

**C. Get a free AI key (Gemini)**
1. Go to aistudio.google.com, sign in, click **Get API key**, create one. No card needed.
2. Optional backup: a free key from console.groq.com.

**D. Host it for free on Streamlit Community Cloud**
1. Go to share.streamlit.io and sign in with GitHub.
2. **Create app**, pick your repo, branch `main`, main file `app.py`.
3. **Advanced settings, Secrets**, paste:
   `GEMINI_API_KEY = "your-key"`
4. Deploy. You get a public link to send to friends.

**E. After that it runs itself**
GitHub Actions refreshes the data on schedule and Streamlit redeploys on each commit.
Free AI limits are shared by everyone using the link. The app caps each session at 15 questions and
the whole app at 250 per day (change `CHAT_LIMIT_*` in `settings.py`). The dashboard, comparisons,
and Trade Analyzer verdicts do not need the AI at all.

Never paste a key into a file in the repo. Keys go only in Streamlit Secrets.
