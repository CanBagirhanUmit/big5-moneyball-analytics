# Big 5 Moneyball Analytics — Project Specification

> **This is the original plan, kept as written before the work started.** It is not a description of the finished project: see [README.md](README.md) for that and [NOTES.md](NOTES.md) for the reasons. Main differences:
>
> - **Backtest cohorts:** only one-year outcomes were measured. The main backtest uses no outcome after 30 June 2025. `2024/25` picks to June 2026 were tested later on their own (NOTES.md, Session 7). Every `+2y` comparison below was **not evaluated**.
> - **Goalkeepers** were excluded here and later added with their own tables, roles and price model.
> - **More sources:** injuries, career minutes, Understat shots, goalkeeper and team possession files.
> - **Names:** `train_valuation.py` became `valuation_and_age_curves.py`, `backtest_moneyball.py` became `backtest_and_audit.py`, and `views/` became `src/workbench/`.
> - **App:** the Opportunity Hunt and Positional Conversion Lab pages were not built. The four tabs are scout, twins, dossier and evidence. The conversion model exists in the pipeline only.
> - **Twins** use Euclidean distance between standardized role fits, not cosine or Mahalanobis distance.
> - **App bundle:** built in Session 6 instead of Session 5.

## 1. Objective
Build a leakage-audited football scouting, player valuation, tactical role-discovery, and positional-conversion engine across Europe's Big 5 leagues (`2017/18`–`2024/25`), validated out-of-sample against future Transfermarkt market valuations and realized transfers through June 2026.

## 2. Frozen Data Scope & Schema Decisions
- **Performance universe (`data/raw/fbref/Top5_League_Players_2017to2024_dataset.csv`):**
  - 8 completed Big 5 seasons (`1718` through `2425`), semicolon-delimited, comma-decimal, 178 Opta/FBref columns (99.9%–100.0% non-null coverage across core expected, progression, passing, defensive, possession, and aerial families).
  - **Outfield players only (`pos_ != 'GK'`):** Dedicated goalkeeper shot-stopping metrics (`PSxG`, `Save%`) are absent from this table; goalkeepers are explicitly excluded.
  - **Known raw anomaly:** `season=1718, team=Milan, player=Emanuele Torrasi` (1 MP, 6 minutes) has 512 duplicated rows from upstream multi-table merge. Resolved deterministically during ingestion.
  - **Mid-season multi-club stints:** Preserved in raw stint table; aggregated to 1 canonical row per `(player, season)` for modeling (summing counting stats, recomputing per-90 rates/ratios, assigning primary club by max minutes, setting `multi_club_season=1`).
- **Valuation, transfer, workload & metadata universe (`data/raw/transfermarkt/`):**
  - `davidcariboo/player-scores` snapshot frozen July 2026: `players.csv`, `player_valuations.csv` (through `2026-06-12`), `transfers.csv`, `clubs.csv`, `competitions.csv`, `games.csv`, `appearances.csv` (through `2026-06-28`), and `game_lineups.csv`.
  - **Cross-competition workload:** `appearances.csv` + `competitions.csv` provide per-season UEFA European competition minutes (UCL/UEL/UECL), domestic cup minutes, and total official match load to capture European stage exposure in valuation.
  - **Match-level position & leadership:** `game_lineups.csv` provides match-level starting positions and captaincy counts to cross-check positional versatility and historical positional switches.
- **Explicitly excluded from feature pipeline:**
  - Single-season 2025/26 FBref files lacked Opta advanced tables (`npxG`, `xAG`, `PrgP`, `Touches`, `SCA`) and were dropped. Instead, `2017/18`–`2024/25` forms the uniform feature universe while Transfermarkt `2025/26` valuations and transfers serve as strictly out-of-sample future outcomes for the `2024/25` cohort.

## 3. Leakage & Methodology Guardrails (Non-Negotiable)
1. **No snapshot contract leakage:** `players.csv` stores `contract_expiration_date` as a July 2026 snapshot, not historical dates. It is strictly excluded from historical valuation training and backtests, and surfaced only as a live context flag on the `2024/25` scouting view.
2. **Time-invariant demographics only:** `date_of_birth`, `height_in_cm`, and `foot` are safe across seasons. Player age is computed consistently as of `July 1` of the season start year (or `June 30` end-of-season valuation cutoff).
3. **Valuation cutoff alignment:** Season `t` (e.g., `2022/23`) entry valuation is the latest Transfermarkt valuation on or before `June 30` of `t+1`. Future `+1y` and `+2y` outcomes use valuations as of `June 30` of `t+2` and `t+3`, strictly after the scouting cutoff.
4. **Team-context & minutes adjustment:** Raw per-90 rates are stabilized via **Empirical Bayes shrinkage** toward position-group priors (learned from data) and adjusted for team dominance/possession proxies so elite-club players do not artificially dominate scouting rankings.
5. **Proxy honesty:** Transfermarkt valuations are crowd-sourced estimates, not realized transfer fees. Backtests evaluate both future valuation growth and realized transfer fees (`transfers.csv`), and explicitly audit blind spots (injuries, expiring contracts, lack of physical sprint/tracking data).

## 4. Session Plan & Acceptance Gates

### Session 1 — SQL Warehouse & Entity Resolution
- **Scripts:** `src/build_warehouse.py`, `src/check_warehouse.py`, `sql/01_kpis.sql`
- **Deliverables:**
  - Clean SQLite warehouse (`data/processed/football.db`) containing raw FBref stints, canonical outfield player-seasons, Transfermarkt core tables, season-level UEFA/cup workload features, match-level lineup versatility/captaincy summaries, and a verified `fbref_tm_bridge` mapping table.
  - Deterministic + fuzzy entity resolution (`FBref <-> Transfermarkt`) using normalized name, birth year, league, club, and cross-checked season minutes/goals from `appearances.csv`.
- **Gate:** >=95% match rate for outfield players with `>=900` minutes; 0 duplicate `(player_key, season)` rows; match-audit log documenting unmatched edge cases and ambiguous pairs.

### Session 2 — Empirical Bayes, Tactical Roles & Positional Conversion
- **Scripts:** `src/roles_and_conversion.py`, `src/check_roles.py`
- **Deliverables:**
  - Data-driven Empirical Bayes per-90 metrics + team-dominance adjusted features.
  - Unsupervised tactical role discovery (PCA + GMM/clustering) across outfield players with `>=900` minutes.
  - **Tactical Twin** similarity engine (standardized role-vector cosine/Mahalanobis distance with top-3 feature explanations).
  - **Positional Conversion** model using zone-agnostic on-ball/defensive style features + `foot` + `height_in_cm` to output soft role probabilities and flag viable secondary roles (`>=25%` probability outside listed position), cross-referenced against `game_lineups.csv` position history.
  - **Historical Conversion Validation:** Back-check documented real-world switches (e.g., Joelinton, Valverde, Camavinga, Marcos Llorente, Zinchenko, Alphonso Davies) in seasons *prior* to their switch.
- **Gate:** Stable cluster separation metrics; reproducible similarity scores; honest historical validation table (including misses).

### Session 3 — Valuation Model, Age Curves & Moneyball Signals
- **Scripts:** `src/train_valuation.py`, `src/check_valuation.py`
- **Deliverables:**
  - Expanding-window temporal valuation models predicting `log(market_value_eur)`: Ridge baseline, LightGBM point model, and Quantile Regression (`P20` / `P50` / `P80` uncertainty bands), incorporating Opta performance, age, league, and UEFA/cup workload.
  - Role-specific spline **Age Curves** estimating peak valuation age and marginal next-season value slope.
  - Core Moneyball signals: **Opportunity Gap** (`predicted_fair_value / actual_value - 1`), **Confidence Score** (minutes & shrinkage reliability), and **Sell-High / Peak Signal** (valuation surplus + negative age slope).
- **Gate:** Strict temporal splits (`train <= t-1`, score `t`); zero future columns in feature matrix; calibrated quantile coverage check.

### Session 4 — Temporal Backtest & Blind-Spot Audit
- **Scripts:** `src/backtest_moneyball.py`, `src/check_backtest.py`
- **Deliverables:**
  - Frozen out-of-sample evaluation across 3 cohorts:
    - `2022/23` picks -> `+1y` (`June 2024`) and `+2y` (`June 2025`) outcomes
    - `2023/24` picks -> `+1y` (`June 2025`) and `+2y` (`June 2026`) outcomes
    - `2024/25` picks -> `+1y` (`June 2026`) outcome
  - Comparison of Opportunity Zone picks vs age-and-price matched control peers on median valuation return, `+30%`/`+50%` breakout rate, and realized upward transfers (`transfers.csv`).
  - Explicit failure/blind-spot audit (injuries, low minutes next season, relegation, contract expiry).
- **Gate:** All backtest numbers derived purely from frozen out-of-sample predictions; honest reporting even where signals underperform.

### Session 5 — Interactive Scouting Workbench & Verification Suite
- **Scripts:** `src/build_app_data.py`, `app.py`, `views/`, `src/check_app.py`
- **Deliverables:**
  - Compact `outputs/app_data/` bundle (`<5 MB`) enabling full isolation from `data/raw/` and `football.db`.
  - 4-mode Streamlit workbench:
    1. **Opportunity Hunt (Fırsat Avı):** Interactive log-cost vs performance market curve with Opportunity Zone quadrant.
    2. **Tactical Twin:** Find cheaper role-matched replacements for any target player with feature-level explanations.
    3. **Positional Conversion Lab:** Secondary-role probabilities, scarcity arbitrage, and historical switch validation.
    4. **Peak & Sell-High + Backtest Proof:** Age curves, sell-high candidates, and transparent out-of-sample backtest results.
- **Gate:** `python -m src.check_app` passes 100% (artifact parity, zero dead links, isolated page smoke tests, byte budgets).

### Session 6 — Adversarial Audit & Publication
- **Deliverables:** Methodological stress-test, concise English `README.md` and `NOTES.md`, GitHub push, and live Streamlit deployment.
