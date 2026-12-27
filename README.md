# Big 5 Moneyball Analytics

I built a scouting and valuation tool for Europe's five biggest football leagues, covering eight seasons from 2017-18 to 2024-25. It describes how a player plays, estimates what a player with that profile usually costs, and then tests whether those estimates were any good a year later.

**Live demo: [big5-moneyball-analytics.streamlit.app](https://big5-moneyball-analytics.streamlit.app)**

> **Scope.** Everything here comes from public data. The prices are Transfermarkt's crowd-estimated market values, not figures from inside clubs. This is a non-commercial research and portfolio project, and its estimates are not financial or transfer advice.

**The short answer:** the model helps you choose between similar players. Does it work as a standalone shopping list? It doesn't, and the app says so on its first screen.

## What this actually does

Judging a footballer from numbers is harder than it looks. Raw statistics mislead, because defenders in a team that rarely has the ball make more clearances, and leagues differ too. Transfermarkt prices are slow to react, and any model that is allowed to peek at future prices will look brilliant for the wrong reason. So I built the project in five steps, and most of the effort went into the checking.

**1. Building a clean Big 5 warehouse.** FBref, Transfermarkt and Understat each use their own player IDs, and a wrong match would quietly corrupt everything built on it. Names are not enough: two different Portuguese players called Vitinha were both born in 2000. I therefore accept a link to Transfermarkt only when the club and the minutes or line-ups agree as well. That links 6,631 of 6,638 outfield players, and 99.99% of the seasons with 900 or more minutes (I call these players "regulars"). The result is one SQLite database with 19,741 outfield seasons, 11,963 of them by regulars, and 1,634 goalkeeper seasons, 956 of them by regulars.

**2. Separating tactical style from volume and possession.** "Midfielder" says little about how someone plays. I score every regular on the roles that fit their position, out of 18 in-possession roles such as Ball-Playing Centre-Back or Poacher, always against players of the same league, season and position. A second layer describes the defensive job, for example whether a centre-back steps out or holds the line. Defending is adjusted for how much of the ball the opponents had. Passing and carrying volume is not, so high scores there partly reflect the team. Goalkeepers have their own model for passing, sweeping and shot-stopping. Small samples are pulled towards the average for the position, so three good games do not make a star.

**3. Estimating fair value and age curves.** The model learns what the market usually pays for a given profile: age, position, performance, minutes, club and league. The gap between that fair value and the listed price is the raw signal. I also traced how players change with age by following the same players from one season to the next. Comparing today's 33-year-olds with today's 25-year-olds would only show the 33-year-olds who were good enough to stay.

I tested extra information before trusting it, and kept what the results supported:
- **Injury history** cut the pricing error by 1.4%, so it stayed.
- **Set-piece statistics** added nothing on top of injuries. They stayed only because the rule I had fixed in advance allowed a tie.
- **Understat shot data** improved the price model by less than the random variation between training runs, so I left it out. The app uses it to describe players, not to price them.
- **Heavy minutes at a young age** did not hold up as a cause of later injuries, so the app has no burnout warning.

**4. Checking if the signals actually hold up without peeking ahead.** Each season is judged with what was known on 30 June of its final year. Every season from 2020-21 on is priced by a model that was trained on earlier seasons only, and the code that prepares its data is blocked from reading future prices and transfers. The player clusters it uses are relearned inside each training window, because the stored ones were built from all seasons. Then I look at what happened to the price a year later, and compare each player with others of similar age and price. I also checked real transfer fees, winter against summer deals, and the cases the model gets wrong.

**5. Turning it into a scouting workbench.** The [Streamlit app](https://big5-moneyball-analytics.streamlit.app) runs from a 4.67 MB bundle of prepared files and four small reports. It never opens the database, and the bundle contains no player's future price. It does hold contract dates from a July 2026 snapshot, which are shown on 2024-25 player cards and used in no calculation.

| Tab | What you can do |
|---|---|
| **Tactical scout** | Rank players by role, or build your own role with sliders |
| **Moneyball twins** | Find players with a similar style who are cheaper or younger |
| **Player dossier** | See one player's roles, fair-value range, five matched peers, minutes, injuries and a transfer-fee estimate |
| **Evidence and limits** | Read the tests behind the numbers, including the ones that failed |

The interface is in English by default. A switch at the top of the page changes it to Turkish.

## Key results

Ranges in brackets are 95% confidence intervals. If a range includes zero, the data does not settle the question. Price growth is measured on a log scale, where +0.10 means roughly 10% more growth.

### How good is the price model?

On 7,478 seasons of regulars from 2020-21 to 2024-25, it explains 87% of the variation in (log) prices, with a median error of 27%. A simple baseline of age, position, league and minutes explains 45%. I chose some settings by looking at these same seasons, so these figures are slightly optimistic.

Market value peaks at age 26.6. Performance per 90 minutes peaks earlier, at about 24.

### Does "undervalued" mean anything?

I took the picks from 2020-21 to 2023-24 and checked their prices one year later.

- **Between similar players, yes.** The app compares each player with five peers of the same season and position and of similar age and price. The ones it marks *Favoured* grew **+0.098** more than those peers (0.061 to 0.136; 776 of 5,840 signals).
- **As a shopping list, no.** The model's 814 *Strong Value* players lost to "buy every regular aged 22 or younger" by 0.233 (0.187 to 0.278). They also lost by **0.062** (0.023 to 0.100) to the biggest bargains according to a simple regression on age, position, league and minutes.
- **For predicting fees, no.** Across 844 paid deals, the listed price came closer to the real fee than my fair value did (log error 0.710 against 0.836; lower is better). Part of that is timing, because the listed price is the last one before the deal. But the listed price from the same date as my estimate also wins (0.743).
- **For goalkeepers, no.** The signal had no predictive value: a rank correlation of **−0.01** (−0.10 to 0.08) over 464 cases, where 0 means no relationship.

**Why you may see a higher number.** The backtest also reports **+0.158** (0.122 to 0.195) for the 814 *Strong Value* players. That test is easier. Its peers exclude everyone the model also calls undervalued, and the players were about 9% cheaper than those peers to begin with. Against the app's own peers, the same 814 players gain +0.090 (0.055 to 0.125). The app's figure is the one to use for the app.

**Young players are not a proven edge.** For *Favoured* players aged 22 or younger the result is +0.072, but the range runs from −0.068 to 0.217 with only **80** players. The backtest shows +0.257 for this age group, from **84** players. They were 0.75 years younger than their peers, which matters a lot at that age, and the interval of the median touches zero.

### Did it hold up on a fresh season?

The seasons above were also the ones I used while designing the app's signal. So I ran one more test: the 2024-25 picks against Transfermarkt prices of June 2026. I wrote the rules down and committed them before computing any result.

| 2024-25 picks, one year later | Extra growth | Players | Verdict |
|---|---|---|---|
| Main test: *Strong Value* against similar players | **+0.100** (0.038 to 0.166) | 237 | Confirmed |
| Second test: *Favoured* against the app's own peers | **+0.090** (0.032 to 0.151) | 225 | Confirmed |

- **Still not a shopping list.** *Strong Value* players again lost to "buy every regular aged 22 or younger", by 0.233 (0.146 to 0.322). Against the simple regression the result is undecided this time: 0.045 behind, with a range that includes zero (−0.117 to +0.022).
- **Not equally strong everywhere.** Taken one league at a time, every range includes zero. For ages 23 to 26 the result is undecided (+0.042, −0.088 to +0.168). The *Strong Value* players were also about 14% cheaper than their peers. A stricter comparison inside groups of the same age, price and position gives +0.061, and its range includes zero (−0.013 to +0.134).
- **Most prices fell.** Only 24% of the *Strong Value* players were worth more a year later. The signal means "fell less than similar players" more often than "went up".
- **For goalkeepers, still no.** The rank correlation is −0.03 (−0.21 to 0.15) over 113 cases.

### Is January a good time to buy?

These figures come from paid deals between 2022-23 and 2024-25. They compare each fee with the player's listed price just before the deal.

- **Fringe or injured players, combined:** fees are **18% lower** in winter than in summer (−30% to −5%; 191 winter and 702 summer deals). The app applies this discount.
- **Where that is unproven:** injured players alone (−13%, −46% to +12%, only 30 winter deals) and players priced at €5m or more (−10%, −29% to +2%). Both ranges include zero.
- **Healthy regulars:** about 9% more expensive in winter, but the range touches zero (0% to +30%). The app shows this and never applies it.
- **Use the January price, not the June one.** Prices move in between. The median winter fee was 0.65 times the June price for fringe or injured players and 1.22 times for healthy regulars. Starting from the June price would put the estimate about 21% too high for the first group and 25% too low for the second. The dossier has a field for the current price and warns you while it still holds the June one.

### Three popular beliefs, tested

- **"Too many minutes before 21 cause injuries."** Not supported. Among 663 players, the quarter with the most early minutes had higher odds of a later muscle injury (odds ratio 1.86, where 1 means no difference). Between comparable players the difference disappears (1.01, 0.65 to 1.56). Days lost to muscle injuries remain undecided, and effects after age 28 cannot be seen yet.
- **"Good shot-stopping lasts."** Barely. Goals prevented per 90 (PSxG+/-) has a correlation of only 0.17 with the next season. A goalkeeper's passing style is far more stable, at 0.75.
- **"Clinical finishing lasts."** It doesn't. Goals minus expected goals repeats at 0.04. The expected goals a player gets from open play per 90 minutes repeat at 0.50.

## Where it falls short

- **A correct signal is not a profit.** Transfermarkt prices are crowd estimates. A hit means the crowd later moved towards the model.
- **Fair value means "at this club".** Part of a player's value at an elite side comes from the side, and a buyer does not get that part.
- **Player statistics end at 2024-25.** That is the last full Opta season on FBref: on 20 January 2026, FBref removed its advanced statistics after Opta ended the data agreement. Without expected goals, passing and possession data, a 2025-26 season cannot be scored the same way. So 2025-26 is not a new season in this project. It serves only as an out-of-sample check of the 2024-25 picks against June 2026 prices.
- **Two planned tests were never run:** the 2022-23 and 2023-24 picks after two years. The raw data has the prices, but I computed no results for them.
- **The app's signal has had one fresh test.** It passed on 2024-25, but one season is not a track record.
- **Some prices are out of date.** In 2024-25, **35 outfield regulars and 2 goalkeepers** had a listed price more than 180 days old. The app hides them by default, marks them when shown, and gives them no value signal.
- **Possession data for 2024-25 is partial.** The match files stop on **2-3 February 2025**, so team possession and possession-adjusted defending for that season rest on matches up to then. Player totals cover the full season.
- **One season breaks the 30 June rule.** 2019-20 finished late because of COVID, so its outfield totals include matches played after that date.
- **The first three seasons are not real forecasts.** For 2017-18 to 2019-20 there are too few earlier seasons to learn from, so their fair values are marked as diagnostic and left out of the accuracy figures and backtests.
- **Similar means similar in style, not in quality.** The twins tab shows both.
- **Not in the data:** wages, past contract lengths, release clauses, off-ball movement, sprint speed, and the value of loans and free transfers.

[NOTES.md](NOTES.md) has the full tables, sensitivity checks and rejected ideas.

## Quick start

You need Python 3.12 and Git. A fresh clone runs straight from `outputs/`, so apart from the Python packages there is nothing else to download: no raw data, no database, no API keys.

**Windows (PowerShell)**

```powershell
git clone https://github.com/CanBagirhanUmit/big5-moneyball-analytics.git
cd big5-moneyball-analytics
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

**macOS / Linux**

```bash
git clone https://github.com/CanBagirhanUmit/big5-moneyball-analytics.git
cd big5-moneyball-analytics
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address localhost
```

The app opens at `http://localhost:8501`. The `--server.address localhost` part keeps it private to your computer; without it, Streamlit listens on every network interface.

To host your own copy on Streamlit Community Cloud, set the main file to `app.py` and choose Python 3.12. It needs no secrets.

<details>
<summary><b>Rebuilding everything from raw data</b> (not needed for the app)</summary>

The raw files are not included. Place them under `data/raw/`:

| Folder | Content |
|---|---|
| `fbref/`, `fbref_extra/` | FBref season tables, goalkeeper and team possession files (partly from `worldfootballR_data`) |
| `transfermarkt/` | `davidcariboo/player-scores` snapshot, July 2026 |
| `tm_extended/` | Injuries and career minutes, September 2025 |
| `understat/` | Shot files from `worldfootballR_data`, September 2025 |

Install `requirements-dev.txt`, then run these modules in order with `python -m src.<name>`, using the Python of the virtual environment:

`build_warehouse`, `roles_and_conversion`, `player_history`, `understat_shots`, `valuation_and_age_curves`, `league_calibration`, `history_ablation`, `understat_ablation`, `gk_pipeline`, `gk_valuation`, `team_possession_oop`, `ip_roles`, `backtest_and_audit`, `backtest_2024_25`, `build_app_data`.

`build_warehouse` replaces the whole database, so every later step has to run again after it.

</details>

<details>
<summary><b>The 387 automated checks</b> (they need the local database and raw files)</summary>

Run each suite with `python -m src.<name>` after installing `requirements-dev.txt`.

| Suite | Checks | What it covers |
|---|---|---|
| `check_warehouse` | 61 | Row counts, player matching, date cutoffs, injuries, shots |
| `check_roles` | 52 | Small-sample correction, clusters, position-change model |
| `check_valuation` | 44 | Forward testing, future-data leaks, price ranges; also runs the two suites above |
| `check_gk_and_oop` | 77 | Goalkeepers, possession adjustment, role recipes, unchanged tables |
| `check_backtest` | 40 | Return signals, fees, winter discount, early workload |
| `check_backtest_2024_25` | 24 | 2024-25 picks against June 2026 prices, rehearsal on published figures, unchanged predictions |
| `check_app` | 69 | Bundle matches the database and stays under 5 MB, app runs without the database, stale prices, fee rules, all four tabs |
| `check_i18n` | 20 | English and Turkish texts match key by key, both pages show the same elements and numbers, switching keeps every filter and the open tab; needs only the app bundle |

One check deletes the later seasons, replaces the held-out prices with noise, and requires the fair values to stay the same. Run `check_warehouse` and `check_valuation` one after the other, because both write the same report.

</details>

## Repo map

| Path | What is inside |
|---|---|
| `app.py`, `src/workbench/` | The Streamlit app and its four tabs |
| `src/` | The data pipeline, the models and the `check_*.py` test suites |
| `outputs/app_data/` | The 4.67 MB bundle the app reads |
| `outputs/reports/` | The JSON and CSV reports behind the numbers on this page |
| `sql/01_kpis.sql` | Summary queries on the database |
| `NOTES.md` | Working log: methods, edge cases, failed ideas |
| `SPEC.md` | The original plan, with a list of what changed |

Built with Python 3.12, SQLite, scikit-learn, LightGBM, Streamlit and Plotly.

## Data attribution and licence

| Source | Used for |
|---|---|
| [FBref](https://fbref.com) (Opta) | Season statistics, goalkeeper and possession data |
| [Transfermarkt](https://www.transfermarkt.com) | Prices, transfers, injuries, line-ups, minutes |
| [Understat](https://understat.com) | Shot data |

Some of the files came through the public collections `davidcariboo/player-scores` and `worldfootballR_data`. This project is not affiliated with or endorsed by any of these providers.

The code is under the [MIT License](LICENSE). The licence does not cover the data: the files in `outputs/` contain data derived from the sources above, which keep their rights. Check their terms before you reuse it.
