# BeatNFL

DraftKings NFL Classic lineups plus game and player-prop research, with historical tests that show whether the predictions help. It runs on your own computer. It is read-only: no bets, no sportsbook logins, no contest entry.

## Updates

In the app: **App updates** (sidebar) → **Check for updates** → **Install update**, then restart the app.
- Code comes from github.com/macm1z/beatnfl.
- Your data, keys and Python setup are kept.
- If the new version fails its self-tests, the previous version is restored.

## Setup (once)

**Mac:** unzip, then double-click **Install BeatNFL.command**. If macOS blocks it, right-click → Open → Open.
Or in Terminal: `cd ~/Downloads/BeatNFL && bash "Install BeatNFL.command"`

**Windows:** double-click **Install BeatNFL.bat**.

The installer does four things:
1. Fetches a private Python 3.13 through `uv`, so it never touches your system Python.
2. Installs pinned package versions.
3. Runs the self-tests.
4. Runs the **doctor**, which checks every data source live from your network and explains any failure.

**What setup installs:**
- **uv 0.11.32:** pinned version, installed in your user folder.
- **Python 3.13:** a private copy for this app only.
- **47 packages from PyPI:** each locked to an exact version and SHA-256 checksum. Setup stops if any file doesn't match.

Setup needs no admin rights, changes no system settings and adds nothing to startup. Prefer Homebrew? Run `brew install uv` first and setup skips the uv download.

Setup also creates a **BeatNFL** app in your Applications folder. Open it from Launchpad or drag it to the Dock. It starts BeatNFL in the background (no Terminal window) and opens your browser; if it's already running, it just opens the page. To stop it, run `bash launch.sh stop` in the BeatNFL folder, or restart the Mac.

You can also open the app with **Start BeatNFL.command** (or `.bat`). It opens in your browser.

## Each week

Tabs: **This week** (pool and lineups) · **Ask** (questions in plain English, answered from the app's data) · **Saved lineups** (rename, delete, remove duplicates, filter by player) · **Games** (spread, moneyline and total chances: market vs model) · **Props** · **My Yahoo team** · **Evidence** · **Load data** · **Data status**.

1. **⟳ Refresh** (top right). This loads and checks the slate, then injuries, lines and projections, then blends them into the **Combined** projection and freezes the forecast. Anything that needs attention shows in a fold-out on *This week*; the full step log is on *Load data*, which is also where you pick a different slate, upload a salary file or paste your own projections.
2. **Review the pool.** Filter by position or team, lock or exclude players. Hover a column name to see what it means.
3. Pick the **Contest** type above the build controls. **Cash** (50/50, double-up, head-to-head) gives the highest-projected lineup with no stack required; **Single-entry tournament** (the default) is the same with a QB stack. Both return your best lineup as #1 plus two backups that change 2+ players, for late news. **Multi-entry tournament** builds a varied set (20 lineups, 35% max exposure, 3 changes, randomness). Your choice is remembered.
   **⚙ Build lineups**, then **💾 Save** if you want to keep them. Lineups are ranked best projection first. Saving writes the DK upload CSV and a readable CSV to `~/BeatNFL/exports`; an identical set is never saved twice. Download buttons work without saving.
4. Upload `DK_upload_….csv` on DraftKings yourself (Upload Lineups).

**FantasyPros API (recommended if you're an MVP/HOF member):** paste your production key from secure.fantasypros.com/api-keys into **Settings → FantasyPros API key**. Every Refresh then pulls FantasyPros' weekly projections and converts their projected stats to DraftKings points for the **Yours** column — no pasting. A table you paste on *Load data* replaces them for that refresh. A free (sample-data) key is detected and reported, never used as if complete.

**Tested weights (Evidence → Run the source test):** scores FantasyPros', Sleeper's and the model's past weekly projections against what actually happened and picks the best blend for each position, plus how much of FantasyPros' stat lines to mix into the props forecasts. **Use for DraftKings** applies the position weights to the Combined projection; **Use for Props too** also mixes FantasyPros' stat lines into the props forecasts (separate, because the picks calibration was built on the model alone); **Back to simple weights** undoes it. If your key can't fetch past weeks, the test runs on Sleeper and the model, and FantasyPros is graded live instead: every Refresh freezes the numbers, and after 3 finished weeks *Live check → Grade live weights* suggests weights from those real pregame projections.

**Optional inputs, all dropped in `~/BeatNFL/inbox`:**
- **Paid projections:** drop your site's DK projection CSV in the inbox. Columns are detected and shown.
- **Fallback slate:** if DraftKings blocks the automatic download, drop `DKSalaries.csv` in the inbox. The app uses it automatically and says so. To get it: DraftKings → any NFL Classic contest → Export to CSV.
- **Odds API key** (free at the-odds-api.com): add it in Settings for live lines and props. Without it, lineups still work.

**Sportsbook lines in the model (step 4d):** with the Odds API key set, each Refresh reads the books' player prop lines (yards, receptions, anytime TD) for the slate and moves the model's DraftKings projection toward them — the *Book lines* column shows by how much. On unseen 2025 weeks the lines out-predicted the model on every yardage stat, and folding them in lowered the DK-points miss. About 5 credits per game, reused for 3 hours. Turn off in Settings.

**Ask:** type a question on the *Ask* tab — "best value RBs under $6K?", "why is Bijan projected so high?", "build my cash lineup with Bo Nix locked", "how did my lineups do last week?". Claude answers from what the app has loaded (pool, projection sources, injuries, lines, props, saved lineups and grades, Evidence) and says when something isn't loaded. Lineups it builds can be sent to *This week* to save or download. Needs an Anthropic API key (platform.claude.com/settings/keys, Default workspace) in Settings; billed per question by Anthropic, and each answer shows its cost. Choose the model in Settings (Sonnet 5.5 default; Haiku 5.5 is cheapest).

**BettingPros (optional):** with your BettingPros Consumer API key in Settings, *Props → Load BettingPros props* shows their projection, recommended side and 1–5★ rating for every prop next to BeatNFL's forecast (each load is also saved as a pre-game snapshot). *Evidence → BettingPros track record* grades their picks on real results at the best and the consensus price, by star rating, market and model, and tests whether their win chances know more than the sportsbook line (the same test BeatNFL's own model failed). BettingPros is used for props only — it is not part of the DraftKings projection — from their archive of finished weeks and from your own snapshots (which can't be revised). Requests are limited per day (100 on Plus, 1,000 on Elite; resets 8 PM Eastern), so the archive grows a few weeks per day; the evening automatic check does it for you. Personal use only, per their terms. Ask can answer questions about BettingPros' picks and their record.

**Best odds (line shopping):** Settings → *My sportsbooks* lists where you can bet (US-licensed books by default; offshore books left out). Games shows the best price for every side among those books (and which book), Props shows the best Over and Under, and Picks are priced at the best of your books. Slips in the all-books views open the best-odds book. When books tie, all of them are listed ("FanDuel = BetMGM") and the slip opens the one that gives a link, else the first in your My sportsbooks order. No extra Odds API credits — it uses the prices already downloaded.

**Started games:** Games, Props, Picks and Ask show only games that haven't kicked off (a note says how many are hidden; *Include games already started* shows them). The Parlay tab flags any leg whose game has started.

**Parlays:** tick rows on *Props* or *Games* (left edge of the table) and click **➕ Add to parlay**. The *Parlay* tab lists the legs (switch a prop's side or remove it), prices the parlay at each of your sportsbooks, best payout first with ties marked (legs offered and which aren't, combined odds, payout on $10, market and model chance of all legs winning, value vs each), warns about same-game legs (correlated — the book's own same-game price differs), and gives each leg's betslip link at the book you choose: open them in order, pick Parlay in the book, check the price and place it yourself.

**Bet slips (one-tap handoff):** Games (Chances table), Props and Picks have a link for the side the model leans to (none when it doesn't lean) that opens the sportsbook with that bet added to its betslip — from the Odds API's bookmaker deep links, where the book provides them (the best-odds book among yours in the all-books view; pick a sportsbook to use its exact line). You review and place the bet in the book yourself; BeatNFL never places bets. The per-book table on Games links to each game's page.

## 2.0 — runs itself

- **Moves itself out of Downloads:** double-click *Install BeatNFL.command*; if the folder is in Downloads, Desktop or Documents it moves to your home folder as “BeatNFL App” (macOS blocks background jobs in those folders) and re-registers everything. Your data folder (~/BeatNFL) isn't touched.
- **Always on** (sidebar → Always on · phone): the app runs from login and restarts itself if it stops.
- **Morning refresh** every day 8:30 AM: slate, injuries, projections, lines.
- **Wind** (5b): forecast wind at kickoff for outdoor stadiums (Open-Meteo, free). 10–14 mph and 15+ mph trim QB/WR/TE (and a little RB) projections by half of the 2015–2025 effect (15+ mph: QB −8.6%, WR −7.1%, TE −8.6%, RB −3.7% vs their average).
- **Sunday 11:50 update**: re-projects with the latest news, injury list and wind; if a lineup projects 3+ points more than your saved single-entry/cash lineup, it's saved with a new DK upload file and you're alerted (Settings: Update my lineup with Sunday-morning news).
- **Credit saver**: the morning refresh skips the sportsbook player lines Monday–Thursday.
- **Sunday auto late swap** (single-entry / cash): when a player in your newest saved lineup is ruled out after inactives, the lineup is rebuilt without him (players already playing stay in), saved, the DK upload file written, and you're alerted.
- **Phone alerts** through the free ntfy app (private topic; *Send test* in the sidebar).
- **Phone access from anywhere** through Tailscale (private network between your devices — nothing exposed to the internet), with a PIN for any visit that isn't from the Mac.
- **Health** (Data status tab): version, always-on, automatic checks, and every job's last run and result.

**Props model update (2.4, from results):** graded every model lean from weeks 6–7 of 2026 with both sides' real prices (461 props): gaps of 4–8 points were break-even or worse, 8+ points won 62% (ROI +16% ± 5), 15+ the most (Unders +29%, Overs +36%), and Overs did as well as Unders; the model's chances were also more accurate than the market's (Brier .2365 vs .2456). 2025's full season showed the same order (4+ −1.4%, 8+ +0.2%, 10+ +2.6%). Changes: a lean now starts at **8 points** (★ at 15); the Picks rule logs **Overs and Unders** at 10+ with FantasyPros agreeing, and the track record shows each side separately. Two weeks can be luck — the weekly review keeps testing it.

**Props edge engine:**
- *Off-market prices* (Props tab, and in the Wednesday alert): for each prop line quoted by 4+ books, the fair chance is the median of the other books with their margin removed; any of your books paying 3%+ more than that is flagged with its slip and a quarter-Kelly stake (max 2% of the bankroll you set; 0 hides stakes). No model needed — this is line shopping, and it's logged as “off-market” so closing-line value grades it.
- *Consensus*: the Props table shows FantasyPros' and BettingPros' projections next to the model, and how many of the three agree with the bet.
- *Track record by rule*: Picks shows the model Unders rule and off-market prices separately (record, ROI, CLV).

**🎲 Simulate & pick** (This week → Build, cash and single-entry): simulates the slate thousands of times — players on the same team and in the same game move together, each with a full range of outcomes — and ranks ~40 good lineups by their chance to cash (beat the middle of the field) or reach the top 10% (single-entry money). Shows each lineup's average, bad day and big day. Not yet proven to beat simply taking the highest projection (weeks 6–7 replayed: a wash), so the Weekly review tracks the simulated pick against the highest-projected lineup every week.

**Today** (first tab, built for the phone): next kickoff, your newest saved lineup with each player's latest status (from the morning refresh) and its DK upload file, the prop picks still to play, and any automatic job that failed. It reads what's already saved, so it opens instantly.

**Where to keep the app folder:** not in Downloads, Desktop or Documents — macOS blocks background jobs from opening those, so the automatic checks can't run there. Keep it in your home folder, named “BeatNFL App” (the home folder already has a BeatNFL folder with your data — never replace it); after moving it, run Install BeatNFL.command once (it rebuilds its Python environment for the new place) and switch Automatic checks off and on. The Automatic checks panel shows the last background run and says if it failed.

**Weekly review:** *Evidence → Weekly review → 📋 Review this week* grades a whole week in one place — saved lineup sets (and which projection source would have done best), prop picks (one per prop, by stat, with CLV), the game model against the closing line, and BettingPros' pre-game ratings on the box scores — with a copy-as-text version.

Week 7 2026 review → changes: game sides are no longer recommended (no game bet slips; the game model's misses were larger than the market's again and its 3+ point disagreements went 1-7 over weeks 6–7, matching the multi-season test); the Picks record also counts each prop once (alternate lines were double-counted); BettingPros prop markets are now labeled correctly and graded from box scores without using requests. Projection weights unchanged: on the 117 players all three sources covered, every source and blend was within 0.1 pt of each other — no evidence for a change.

**Grade your lineups:** *Saved lineups → open a set → 📊 Grade against actual results* (after the games are final, usually Tuesday) shows each lineup's real DraftKings points vs projection, every player's real score and how many lineups he was in, and the best lineup that was possible on that slate in hindsight.

**Game-day check:** after you save lineups, *This week* flags any player in them who is later ruled out (or Questionable). With Automatic checks on (sidebar), the Mac re-checks after each inactive list posts (Thu 7 PM, Sun 11:50 AM / 3:10 PM / 7 PM, Mon 7 PM) and notifies you. CLI: `python -m beatnfl gamecheck`. Practice reports were tested as model inputs and did not help (Evidence), so they aren't used.

**Picks (research only, experimental):** the 2025 backtest on real lines found no proven edge for the model on props. The one hint — Unders where the model is 10+ points below the market — is what *Picks → Find this week's picks* now logs (FantasyPros must agree when your key is set), at the best price across books, so the rule is tested on games it has never seen. Each pick is logged at that price and graded after the games: result, units at 1 per pick, and **closing-line value** (your price vs the market's last price before kickoff — the quick, honest test of whether an edge is real). On a Mac, turn on *Automatic checks* to run the list Wednesday 7 PM (with a notification) and record closing prices before Thursday, Sunday and Monday games. Nothing is ever bet. CLI: `python -m beatnfl midweek`, `python -m beatnfl close`.

**Props backtest on real lines (paid Odds API plan):** *Evidence → Props on real sportsbook lines* replays a past season with the model as it stood before that season, using each prop's real Wednesday-evening and closing prices from every US book. It reports the Picks rule's record, ROI and closing-line value at 4/6/8/10-point thresholds. 2025 with pass/rush/receiving yards costs about 16,000 credits; a credit floor (default 4,000) pauses it before weekly use is starved, and a paused run resumes later without paying twice. Credits left show under Settings. CLI: `python -m beatnfl backtest-props --season 2025`.

**Yahoo (optional, read-only):** the **My Yahoo team** tab walks through a one-time setup. Create a Yahoo app with Redirect URI `https://localhost:8000` and Fantasy Sports Read access, paste the keys in Settings, sign in, and after approving copy the whole address the browser lands on (`https://localhost:8000/?code=…` — the page itself won't load, that's expected) into the app. The Redirect URI on the tab must match the one in your Yahoo app exactly; if Yahoo says "Something went wrong", they don't match or the Client ID is wrong. After that:
- My Yahoo team shows your roster with projections and start/sit suggestions.
- Yahoo's injury tags join DraftKings' and Sleeper's in every run; the most serious status wins.
- Research adds % rostered on Yahoo.

Nothing is ever changed on Yahoo.

Headless option: `python -m beatnfl run` does the whole week and writes the files.

## Data sources

| What | Source | If it fails |
|---|---|---|
| Slate, salaries, IDs | DraftKings lobby + draftables JSON → DK CSV endpoint | Inbox `DKSalaries.csv` (always works) |
| Injuries, depth charts | Sleeper (free) + DraftKings' own status tags | DK tags only, flagged |
| Projections | FantasyPros API (or pasted/CSV table), Sleeper, in-house model (blend weights in Settings) | Remaining sources renormalized |
| History, lines, results | nflverse (GitHub releases) | Cached copy, shown as STALE |
| Live lines, props | The Odds API | nflverse lines; props hidden |

Rules:
- Missing data is never treated as 0.
- Old salary files are refused rather than swapped in silently.
- Cached data is always labeled stale.
- DK export IDs from the JSON route stay "unverified" until checked against an official CSV in the inbox.

## In-house model (pm-1.6)

Gradient-boosted forecasts of DK points and of each prop stat:
- **Player inputs:** recent form (exponentially weighted), target and rush share, snap share (pm-1.3), the starting QB — who's listed to start, whether it's a change, and his record (pm-1.4; expected starter from Sleeper's depth chart before games) — efficiency, and opportunity vacated by inactive teammates.
- **Game inputs:** team pace, game line (implied total and spread), and opponent defense.

Settings (pm-1.6) were picked by scoring 19 variants on 2022–2025: history back to 2012, smaller trees and a 20% blend with a linear model won on every target, every season.

Each player also gets his own **Floor** and **Ceiling** (15th/85th percentile, pm-1.5) — boom-or-bust players get wider ranges.

DK points come from DraftKings scoring code, including yardage bonuses. Prop probabilities come from out-of-sample error distributions, recalibrated so they are not overconfident.

## Evidence (bundled in `evidence/backtest_baseline.json`, re-run from the Evidence tab)

Retrospective test: each season 2022–2026 is forecast by a model trained only on earlier seasons, and every input uses only earlier games.

**DK points, mean absolute error** (lower is better):

| | Model | Recent-form average | Season average |
|---|---|---|---|
| QB | **6.26** | 6.63 | 6.73 |
| RB | **4.51** | 4.57 | 4.59 |
| WR | **4.71** | 4.76 | 4.86 |
| TE | **3.62** | 3.68 | 3.75 |

**Decision test:** each week, take the top-N players at each position and measure the actual points they scored.

| | Model's top picks | Season-average picks | Model better in |
|---|---|---|---|
| QB top 12 | 20.2 | 19.4 | 70% of weeks |
| WR top 36 | 14.3 | 13.9 | 74% of weeks |
| TE top 12 | 11.4 | 10.7 | 66% of weeks |
| RB top 24 | 15.3 | 15.0 | 58% of weeks |

Other results:
- **DST:** the model ranks defenses with about twice the rank correlation of recent form (0.18–0.34 vs 0.10–0.17).
- **Prop stats:** the model beats the recent-form baseline on every stat, and its probabilities are calibrated. This test used baseline-derived lines, not real sportsbook lines, so it is not evidence of beating a book. The app saves every real line it pulls and grades those prospectively (`python -m beatnfl grade`).
- **Matchup stats:** team efficiency per play, success rate, pass rate over expected, explosive plays and red zone, all from free play-by-play. They're shown in Research. As model inputs they made forecasts slightly worse (4 of 5 seasons), so the model doesn't use them; see `evidence/matchup_ab_test.json`.
- **Games:** the model does **not** beat closing lines. Margin error is 10.18 for the model vs 9.81 for the market. Against the spread it wins 49.8–51.9%, below the 52.4% break-even. Treat game-model numbers as context only.

Two checks only run on your computer, because their sources were blocked from the build machine:
- `python -m beatnfl backtest --sleeper` compares Sleeper's published projections with the model and picks blend weights from that evidence.
- After each slate, `python -m beatnfl grade` grades the frozen pregame forecasts per source and suggests weights.

## Not yet verified (needs your network)

- DraftKings automatic import: the community-documented endpoints were blocked from the build machine. The doctor tests them on yours. If they fail, the inbox CSV fallback takes over.
- Exact export-ID mapping from the JSON route. Settled the first week you also drop the official CSV in the inbox.
- Sleeper response formats (schema-checked at runtime).

## Folders

- `~/BeatNFL/inbox` — files you drop in
- `~/BeatNFL/exports` — files to upload
- `~/BeatNFL/beatnfl.db` — slates, frozen forecasts, saved lineups, prop quotes
- `~/BeatNFL/evidence` — test results
- `~/BeatNFL/beatnfl.log` — technical detail for any failure

Tests: `.venv/bin/python -m pytest -q tests` (49 offline tests; `BEATNFL_FULL=1` adds 6 end-to-end tests that click every button).
