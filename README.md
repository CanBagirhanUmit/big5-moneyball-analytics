# Big 5 Moneyball Analytics

A scouting and valuation workbench for Europe's Big 5 leagues, 2017-18 to 2024-25. It finds players by tactical role, compares their price with similar players, and shows how far each number can be trusted.

The valuation model was backtested against later market prices and real transfer fees. **It helps to choose between similar players. It does not work as a standalone buy list**, and the app is built around that result.

| | |
|---|---|
| Outfield | 19,741 player-seasons, 11,963 of them with 900+ minutes |
| Goalkeepers | 1,634 player-seasons, 956 with 900+ minutes |
| Data | FBref/Opta season stats, Transfermarkt prices, transfers and injuries, Understat shots |
| Stack | Python 3.12, SQLite, scikit-learn, LightGBM, Streamlit, Plotly |

## Run the app

The app needs the local database `data/processed/football.db`. It is not in the repository (see [Rebuild](#rebuild)).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

It opens at `http://localhost:8501`, reachable from your own machine only.

| Tab | What it does |
|---|---|
| **Tactical scout** | Ranks players by in-possession role, out-of-possession role or goalkeeper axis, or by a role you weight yourself |
| **Moneyball twins** | Finds players with a similar role profile who are cheaper or younger |
| **Player dossier** | Roles, fair-value band, five matched peers, minutes, injuries and a transfer-fee range for one player |
| **Evidence & limits** | The backtests behind the numbers, including the ones that failed |

## What the data says

**Valuation**
- On five forward seasons (7,478 player-seasons), the model reaches R² 0.87 and a median error of 27%. A baseline of age, position, league and minutes reaches R² 0.45. Some settings were chosen on these same seasons, so the figures are slightly optimistic.
- Player value peaks at 26.6 years, performance per 90 at about 24.

**Does "undervalued" mean anything?** (5,840 signals, price one year later, log scale)
- **Yes, between similar players.** Undervalued players beat five peers of the same age, price, position and season by **+0.158** (95% interval 0.122 to 0.195). Up to age 22 the figure is +0.257, from only 84 players.
- **No, as a shopping list.** It loses to "buy every regular aged 22 or younger" by 0.233.
- **Not as a fee forecast.** The listed price predicts real fees better than the model's fair value (log error 0.710 against 0.836).
- **Not for goalkeepers.** The signal is worth nothing there (Spearman −0.01).

**Transfer timing** (paid deals, 2022-23 to 2024-25)
- Fringe or injured players sell for **18% less** in winter than in summer, relative to their price (−30% to −5%). The fee estimator applies this.
- Healthy regulars cost about 9% more in winter, but the interval touches zero (0% to +30%). The app shows it as a suggestion and never applies it.

**Common beliefs the data does not support**
- **Heavy minutes before 21 cause injuries:** the raw link with muscle injuries (odds ratio 1.86) disappears between comparable players (1.01, 0.65 to 1.56). Days lost to muscle injuries stay undecided. The app has no burnout flag. Effects after 28 cannot be seen yet.
- **Shot-stopping form lasts:** a goalkeeper's PSxG+/- per 90 barely repeats next season (0.17), while passing style does (0.75).
- **Finishing form lasts:** goals minus xG repeats at 0.04, open-play xG per 90 at 0.50.

Full tables, sensitivity checks and rejected ideas are in [NOTES.md](NOTES.md).

## How leakage is prevented

Every season is judged with what was known on 30 June of its final year.

- **Separate access.** Feature code reads the database through a connection that refuses future prices, transfer outcomes and contract snapshots. The app has the same kind of guard, and opens the database read-only.
- **Forward folds.** Each season from 2020-21 on is priced by a model trained on earlier seasons only. Seasons 2017-18 to 2019-20 are cross-fitted, labelled as diagnostic, and left out of the valuation results and backtests.
- **Refitted roles.** The valuation model does not use the stored role clusters, which saw every season. It refits them inside each training window.
- **Tested, not assumed.** One gate deletes later seasons, replaces the held-out prices with noise, and requires unchanged fair values.
- **Known exception.** 2019-20 finished after 30 June 2020, so its outfield totals include later matches.

Small samples are shrunk towards position averages (Empirical Bayes), and defensive volume is adjusted for possession.

```text
data/raw ──> build_warehouse ──> football.db ──> roles, history, shots, goalkeepers, possession
                                     │                          │
                                     │                          └──> valuation (forward folds)
                                     │                                        │
                                     └──> app.py (read-only) <── outputs/reports <── backtest
```

## Tests

```powershell
.venv\Scripts\python.exe -m src.check_warehouse
.venv\Scripts\python.exe -m src.check_roles
.venv\Scripts\python.exe -m src.check_valuation
.venv\Scripts\python.exe -m src.check_gk_and_oop
.venv\Scripts\python.exe -m src.check_backtest
.venv\Scripts\python.exe -m src.check_app
```

| Suite | Gates | Covers |
|---|---|---|
| `check_warehouse` | 61 | Row counts, player matching, date cutoffs, injuries, shots |
| `check_roles` | 52 | Shrinkage, clusters, position-conversion model |
| `check_valuation` | 44 | Forward folds, leakage test, intervals; also runs the two suites above |
| `check_gk_and_oop` | 77 | Goalkeepers, possession adjustment, role recipes, table hashes |
| `check_backtest` | 40 | Return signals, fees, winter premium, workload |
| `check_app` | 47 | Read-only access, stale prices, fee rules, all four tabs run headless, database unchanged |

The suites need the local database. Run `check_valuation` and `check_warehouse` one after the other, because both write the same report.

## Rebuild

The raw files are not included. Place them under `data/raw/`:

| Folder | Content |
|---|---|
| `fbref/`, `fbref_extra/` | FBref season tables, goalkeeper and team possession files (partly from `worldfootballR_data`) |
| `transfermarkt/` | `davidcariboo/player-scores` snapshot, July 2026 |
| `tm_extended/` | Injuries and career minutes, September 2025 |
| `understat/` | Shot files from `worldfootballR_data`, September 2025 |

Then run the modules in this order with `python -m src.<name>`:

`build_warehouse`, `roles_and_conversion`, `player_history`, `understat_shots`, `valuation_and_age_curves`, `league_calibration`, `history_ablation`, `understat_ablation`, `gk_pipeline`, `gk_valuation`, `team_possession_oop`, `ip_roles`, `backtest_and_audit`.

`build_warehouse` replaces the whole database, so every later step must be run again after it.

## Limits

- **Transfermarkt prices are crowd estimates.** A correct signal means the crowd later moved towards the model. It is not proof of profit.
- **Fair value means "at this club".** Part of the value of a player at an elite side comes from the side.
- **Stale prices mislead.** In 2024-25, 35 outfield regulars have a price older than 180 days. The app hides them by default and marks them when shown.
- **Not in the data:** wages, historical contract lengths and release clauses, off-ball positioning, sprint speed, and loan or free-transfer value.
- **Similar means similar in style, not in quality.** The twins tab shows both.
