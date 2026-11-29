# Framework Fantasy Advisor

A free fantasy football tool that evaluates players with one analytical framework
(target consolidation, target cannibalization, role-based RB/TE logic, rushing-floor QBs,
injury redistribution) instead of consensus rankings. Costs $0 to build, host, and run.

## What is in here

| Path | What it does |
|---|---|
| `settings.py` | Every weight and threshold in the framework. Edit a number, rerun. |
| `pipeline/update_data.py` | Pulls free nflverse data into `data/*.csv`. No scraping, no keys. |
| `pipeline/calibrate.py` | Checks Boom/Bust odds against real past games and saves `data/calibration.json`. |
| `engine/model.py` | Math layer: typical week, bust and boom odds, trade value, framework rules. |
| `engine/trade.py` | Best-lineup math, trade analyzer (best player counts most), start/sit. |
| `engine/names.py` | Forgiving name matching (AJ Brown, Kenneth Walker, CMC, typos). |
| `engine/llm.py` | LLM layer (free Gemini or Groq). Explains the math, never invents numbers. |
| `app.py` | The web app. Five tabs. |
| `.github/workflows/update-data.yml` | Refreshes data Tuesday morning, Sunday morning, Sunday midday. |
| `tests/` | Safety nets. See Quality checks below. |

## Metrics the engine uses, ranked by weight

1. **Tier 1:** target share, snap share, air-yards share and WOPR, red-zone target share, RB opportunity (snaps, inside-10 carries, receiving role), team pass rate and volume, Vegas implied team total and spread.
2. **Tier 2:** QB EPA/play and target concentration, competition index (viable teammates, top-two share), defense versus position (strength of schedule), team rush success (offensive line proxy), injury status and games missed, age and career touches.
3. **Tier 3:** weather, draft capital and years in league, bye week, Weeks 15-17 schedule, consensus rank (only used to flag a Framework Edge, never as an input).

## Your own calls (analyst_overrides.csv)

The file `analyst_overrides.csv` lets you put your own judgment into the numbers. Each row is a player, his position, a percent change to his baseline, and a short note. The app labels it clearly as an **Analyst call** so friends know it is a human adjustment.

```
name,position,adjust_pct,note
Brock Bowers,TE,23,owner's call: best tight end when healthy and he is averaging 18.7 this season
```

- Use a plus number to raise a player and a minus number to lower him.
- Keep notes free of commas.
- After you edit the file, run the checks and push it (`git add . && git commit -m "Update analyst calls" && git push`).
- Calls do not change the Boom/Bust calibration, which only learns from real games.

## Boom and bust (how every player's week is shown)

Every player shows three numbers for next week:

1. **Typical week** (median projected points).
2. **Bust:** a line at about 65-70% of his typical week, and the chance he finishes below it.
3. **Boom:** a line at about 140-155% of his typical week, and the chance he finishes at or above it.

The lines scale with the player and the position. An elite RB with a 21-point typical week has a bust line near 14, while a WR2 with an 8-point week has one near 5.6.

The chances come from three things: how spread out his real weekly scores have been, how steady his targets or touches are, and the framework rules. A clear number-one target gets steadier weeks. A crowded passing game, or a tight end who lives on touchdowns, gets swingier weeks.

The percentages are checked against real games. `pipeline/calibrate.py` rebuilds past weeks using only the games before each week, compares the predictions with what happened, and saves `data/calibration.json`. It runs after every data update. This season's check: about 30% of games finish below the bust line and about 27% reach the boom line, matching the predictions within 1 point.

## How trade value (1 to 100) works

- It blends two things: where a player ranks among ALL players by how many points he adds over a replacement player for the rest of the season (65%), and how big that edge is (35%).
- The ranking curve is flat at the very top, so a handful of true stars sit close together, then it falls steadily.
- One monster game cannot set a player's level: single-game scores are capped when setting his average, and his typical week is lower than his average week if he has a few huge games.
- When a trade has several players, the best one counts fully and the rest count less (100%, 55%, 30%, 15%). Two mid-value players never equal one star.
- Superflex and 2QB leagues make quarterbacks worth more automatically.
- All the numbers live in `settings.py`.

## How updates work

- GitHub Actions refreshes the data about nine times a week: Tuesday morning (last week's final stats), Wednesday through Friday (injury reports), Sunday (morning, after inactives for the 1 PM games, and before the late games), and Monday morning.
- Each refresh pulls stats, snap counts, the schedule with Vegas lines and weather, injury reports, and expert ranks. Runs that find nothing new commit nothing.
- The app recalculates every projection, matchup, and ranking from the newest files each time it loads. Streamlit Cloud restarts the app after every data commit, so nobody has to do anything.
- To refresh on demand: GitHub, Actions tab, Update data, Run workflow.
- On your Mac, run `git pull` to get the newest data, or `python pipeline/update_data.py`.
- GitHub scheduled runs are best effort and can start late. Game-day inactives and breaking news can lag, so check the news before you lock a lineup.

## Quality checks (run before you share)

```
python tests/security_check.py    # no keys in the repo, .gitignore is right
python tests/valuation_test.py    # rankings, trade value curve, player pool, name matching
python tests/llm_test.py          # rate limits and timeouts never crash the app
python tests/boom_bust_test.py    # Boom/Bust lines, odds, and hand-offs to the AI and the app
python tests/calibration_test.py  # Boom/Bust odds match what really happened
python tests/app_test.py          # clicks through the app and proves two visitors never share data
```

## Known limits (honest list)

- The app cannot see benchings or last-minute news. When the experts rank a player far lower than his stats suggest, the app shows a warning and cuts his chance of playing. Expert ranks (FantasyPros consensus, shared through nflverse) are shown for comparison and used for that warning, never to rank players.
- Routes run and targets per route run are not in free data. Snap share stands in for them.
- Shadow-CB matchups are paywalled. Matchups use defense-versus-position results instead.
- The injury-risk bar is a transparent heuristic (position, age, games missed, report status), not a medical prediction.
- The consensus feed is weekly. Edge flags compare next-week ranks, not rest-of-season.
- Injury reports update when nflverse posts them. Check inactives before kickoff.
- Hot players are projected hot because recent weeks get 60% weight. Change `RECENT_WEIGHT` in `settings.py` if you want it calmer.
- In the offseason the app shows last season's final data until mid-September.
- Free Gemini limits (about 10 requests a minute and 250 a day on 2.5 Flash) are shared by everyone using your link. The app caps itself below that. Google can change free limits without warning. If a model name stops working, edit `GEMINI_MODELS` in `settings.py`.
- The player list in the app shows about 290 fantasy-relevant players. You can still type any other player into a roster or trade.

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
