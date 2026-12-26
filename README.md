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

The app needs Python 3.12 and nothing outside this repository: it reads the 4.7 MB bundle in `outputs/app_data/` and three report files.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

It opens at `http://localhost:8501`. With `--server.address localhost` only your own machine can reach it; without it, Streamlit listens on every network interface.

**Streamlit Community Cloud:** create an app from the repository, set the main file to `app.py` and choose Python 3.12 under *Advanced settings*. It installs `requirements.txt`, which holds the five packages of the app. No secrets or database are needed.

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

**Does "undervalued" mean anything?** (seasons 2020-21 to 2023-24, price one year later, log scale)
- **Yes, between similar players.** The app compares each player with five peers of similar age and price, same position and season. Players it marks as *Favoured* then grew **+0.098** more than those peers (95% interval 0.061 to 0.136, n = 776 of 5,840 signals). Up to age 22 it was +0.072 and undecided (−0.068 to 0.217, n = 80).
- **The backtest figure is higher because its peers differ.** The 814 *Strong Value* players beat their peers by +0.158 (0.122 to 0.195). Those peers exclude everyone the model also calls undervalued, and the players were about 9% cheaper than them. Against the app's peers the same 814 gain +0.090. The backtest's +0.257 up to age 22 comes from 84 players who were 0.75 years younger than their peers, and the interval of its median touches zero.
- **No, as a shopping list.** The 814 Strong Value players lose to "buy every regular aged 22 or younger" by 0.233, and to the largest gaps of a simple age, position, league and minutes regression by 0.062 (0.023 to 0.100).
- **Not as a fee forecast.** In 844 paid deals the listed price predicts the fee better than the model's fair value (log error 0.710 against 0.836).
- **Not for goalkeepers.** The signal is worth nothing there (Spearman −0.01, n = 464).

**Planned but not evaluated.** The backtest uses nothing dated after 30 June 2025, the end of the last season with player statistics. That rules out two comparisons of the original plan: 2024-25 picks against June 2026 prices, and 2023-24 picks after two years. The third, 2022-23 picks after two years (June 2025), was inside the cutoff but only one-year outcomes were measured. The prices for all three are in the raw data, but no result was computed or examined, so 2024-25 remains an untouched test for later.

**Transfer timing** (paid deals, 2022-23 to 2024-25)
- Fringe or injured players sell for **18% less** in winter than in summer, relative to their price just before the deal (−30% to −5%; 191 winter and 702 summer deals). The fee estimator applies this. It is uncertain for prices of €5m or more (−10%, −29% to +2%) and for injured players alone (−13%, −46% to +12%).
- Healthy regulars cost about 9% more in winter, but the interval touches zero (0% to +30%). The app shows it as a suggestion and never applies it.
- **The base price matters in winter.** Prices move between 30 June and January. The median winter fee was 0.65 times the June price for fringe or injured players and 1.22 times for healthy regulars, so using the June price puts the estimate about 21% too high or 25% too low. The dossier therefore has a field for the current price, and warns while it still holds the June price.

**Common beliefs the data does not support**
- **Heavy minutes before 21 cause injuries:** the raw link with muscle injuries (odds ratio 1.86) disappears between comparable players (1.01, 0.65 to 1.56). Days lost to muscle injuries stay undecided. The app has no burnout flag. Effects after 28 cannot be seen yet.
- **Shot-stopping form lasts:** a goalkeeper's PSxG+/- per 90 barely repeats next season (0.17), while passing style does (0.75).
- **Finishing form lasts:** goals minus xG repeats at 0.04, open-play xG per 90 at 0.50.

Full tables, sensitivity checks and rejected ideas are in [NOTES.md](NOTES.md).

## How leakage is prevented

Every season is judged with what was known on 30 June of its final year.

- **Separate access.** Feature code reads the database through a connection that refuses future prices, transfer outcomes and contract snapshots. The app never opens the database: its bundle holds no future price, and the one contract date (July 2026 snapshot) sits in a separate file, shown on 2024-25 cards only.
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
                                     └──> build_app_data <── outputs/reports <── backtest
                                                │
                                                └──> outputs/app_data (4.7 MB) ──> app.py
```

## Tests

```bash
python -m pip install -r requirements-dev.txt      # pipeline and models, on top of the app
python -m src.check_warehouse
python -m src.check_roles
python -m src.check_valuation
python -m src.check_gk_and_oop
python -m src.check_backtest
python -m src.check_app
```

| Suite | Gates | Covers |
|---|---|---|
| `check_warehouse` | 61 | Row counts, player matching, date cutoffs, injuries, shots |
| `check_roles` | 52 | Shrinkage, clusters, position-conversion model |
| `check_valuation` | 44 | Forward folds, leakage test, intervals; also runs the two suites above |
| `check_gk_and_oop` | 77 | Goalkeepers, possession adjustment, role recipes, table hashes |
| `check_backtest` | 40 | Return signals, fees, winter premium, workload |
| `check_app` | 68 | Bundle under 5 MB and equal to the database cell by cell, app runs without the database, stale prices, fee rules, all four tabs headless, database unchanged |

The suites need the local database and raw files (see [Rebuild](#rebuild)). Run `check_valuation` and `check_warehouse` one after the other, because both write the same report.

## Rebuild

Not needed for the app. The raw files are not included. Place them under `data/raw/`:

| Folder | Content |
|---|---|
| `fbref/`, `fbref_extra/` | FBref season tables, goalkeeper and team possession files (partly from `worldfootballR_data`) |
| `transfermarkt/` | `davidcariboo/player-scores` snapshot, July 2026 |
| `tm_extended/` | Injuries and career minutes, September 2025 |
| `understat/` | Shot files from `worldfootballR_data`, September 2025 |

Then run the modules in this order with `python -m src.<name>`:

`build_warehouse`, `roles_and_conversion`, `player_history`, `understat_shots`, `valuation_and_age_curves`, `league_calibration`, `history_ablation`, `understat_ablation`, `gk_pipeline`, `gk_valuation`, `team_possession_oop`, `ip_roles`, `backtest_and_audit`, `build_app_data`.

`build_warehouse` replaces the whole database, so every later step must be run again after it, up to `build_app_data`, which writes the bundle of the app.

## Limits

- **Transfermarkt prices are crowd estimates.** A correct signal means the crowd later moved towards the model. It is not proof of profit.
- **Fair value means "at this club".** Part of the value of a player at an elite side comes from the side.
- **Stale prices mislead.** In 2024-25, 35 outfield regulars and 2 goalkeepers have a price older than 180 days. The app hides them by default and marks them when shown.
- **2024-25 possession is partial.** The match file ends on 2-3 February 2025, so team possession and the possession-adjusted defending of that season rest on matches up to then. Player totals cover the full season.
- **Not in the data:** wages, historical contract lengths and release clauses, off-ball positioning, sprint speed, and loan or free-transfer value.
- **Similar means similar in style, not in quality.** The twins tab shows both.

## Data credits and licence

| Source | Used for |
|---|---|
| [FBref](https://fbref.com) (Opta) | Season statistics, goalkeeper and possession data |
| [Transfermarkt](https://www.transfermarkt.com) | Prices, transfers, injuries, line-ups, minutes |
| [Understat](https://understat.com) | Shot data |

Part of the files came through the public collections `davidcariboo/player-scores` and `worldfootballR_data`.

This is a **non-commercial, educational portfolio project**. It is not affiliated with or endorsed by these providers. Its estimates are not financial or transfer advice.

The code is under the [MIT License](LICENSE). The licence does not cover the data: the files in `outputs/` contain data derived from the sources above, which keep their rights. Check their terms before you reuse it.
