# Project Notes & Methodological Log

Running record of empirical findings, edge cases, and limits observed across sessions.

## Session 0 — Data Freeze & Diagnostic Findings
- Verified `Top5_League_Players_2017to2024_dataset.csv` (`;`-delimited, `,`-decimal): 22,929 raw rows, 178 Opta/FBref columns, 8 full seasons (`1718`–`2425`), 99.9%–100.0% non-null coverage on core expected/progression metrics.
- Spot-checked `2023/24` and `2024/25` stars (Salah, Haaland, Kane) against Transfermarkt `appearances.csv`; minutes and goals match, confirming `2425` is a full completed season.
- Isolated a single upstream duplication defect: `1718` Milan player `Emanuele Torrasi` (1 MP, 6 minutes) appears 512 times; all other 22,417 rows are unique on `(season, league, team, player)`.
- Dropped single-season 2025/26 FBref files lacking Opta advanced tables (`npxG`, `xAG`, `PrgP`, `Touches`, `SCA`) and unused Transfermarkt lookup/event tables (`club_games`, `countries`, `national_teams`, `game_events`). Retained `appearances.csv`, `games.csv`, `competitions.csv`, and `game_lineups.csv` for UEFA/cup workload, captaincy, and match-level position verification.
- **Player performance data ends at 2024-25 on purpose: it is the last full Opta/FBref season.** FBref removed its advanced statistics on 20 January 2026, after Opta ended the data agreement. 2025-26 files made since then have no xG, passing, possession or advanced goalkeeper tables: a season file checked in December 2026 has 102 columns, against 267 for 2024-25. The role fits and fair values cannot be computed from that. 2025-26 is therefore not a feature season. It is used only as an out-of-sample price check of the 2024-25 picks in June 2026 (Session 7).
- Excluded `contract_expiration_date` from historical model features because Transfermarkt `players.csv` stores only a July 2026 snapshot.

## Session 1 — Warehouse & Entity Resolution Audit
Rebuild with `python -m src.build_warehouse` (~25 s), verify with `python -m src.check_warehouse` (61/61 gates pass; the 14 on injuries, workload and set pieces need `python -m src.player_history` first, the 19 on Understat need `python -m src.understat_shots`). Full numbers: `outputs/reports/warehouse_audit.json`; edge cases: `outputs/reports/unmatched_audit.csv`.

**Scope.** 22,929 raw FBref rows − 511 Torrasi duplicates − 1,658 GK rows = 20,760 outfield stints → 19,741 player-seasons (6,638 players, 11,963 player-seasons with >=900 min, "regulars"). `football.db` was 156 MB after this session and is 309 MB with all later tables. The Torrasi rows were two variants (256 with the Opta block, 256 with it NULL); the complete one is kept.

**Entity resolution.** 6,631 of 6,638 players linked; regulars 99.99% overall, worst season 99.93% (2020-21).

| Tier | Players | Nationality agrees |
|---|---|---|
| 1 exact name + birth year | 6,090 | 97.3% |
| 2 exact name, relaxed birth year | 13 | 100% |
| 3 fuzzy name + context | 419 | 92.8% |
| 4 nickname / mononym | 109 | 93.5% |

- Nationality was never used for matching, so it is an independent precision check (chance level 5.6%; dual nationals explain at least part of the gap to 100%). Every link also has club agreement plus minutes or line-up-start agreement. Tiers 3-4 were spot-read by hand, not exhaustively labelled.
- Median |FBref − TM| league minutes for regulars: 4; 99.2% are within 30.
- The FBref→TM club map (149/149 clubs) is learned from exact-name matches, not hand-written. `match_confidence` is a heuristic evidence score, not a probability.
- **Name + birth year + nation is not a unique key.** Two Vitinhas (both 2000, POR) would have merged into one 50+ match player. The build splits a uid when its stints map to different TM players (`vitinha_2000_por`, `vitinha_2000_por#2`); this is the only such case found.
- **Unmatched regular (1):** Vagner Gonçalves, Metz 2020-21, 967 min. Probably TM 353211 "Vágner Dias" (962 min, same goals), but the birth years conflict (1996 vs 1994), so no override was added. The TM player with his exact name and birth year is someone else (Dnipro-1). Six more players are unmatched, all under 900 min.

**Source defects handled**
- `games.season` is wrong for national-team tournaments and the EFL Cup (World Cup Nov-2022 is labelled 2021, which would leak past the June-2022 cutoff). Implausible labels are re-derived from the match date; Big 5 and UEFA labels needed no correction.
- `appearances.csv` lacks all rows for 341 matched player-seasons (282 in 2021-22), 28 of them regulars, e.g. Benzema, Modrić, Kroos and De Jong in 2020-21. Workload is NULL there (`tm_workload_available = 0`): unknown, **not zero**. `game_lineups.csv` supplied the match evidence instead. Johan Vásquez 2021-22 and Yan Valery 2018-19 have partial gaps (977 and 423 min).

**Limits for later sessions**
- **Outcome attrition is not random (Session 4).** Missing `target_mv_plus1y` among regulars is 0.3-0.8% through 2021-22, then 3.2%, 9.3% and 4.5%. In 2023-24 it is 48% for players valued <= EUR 1m vs 1.6% above EUR 10m, and 38% for players who left the Big 5 dataset. Dropping these rows would bias backtests, so report them explicitly.
- **2019-20 cutoff.** 221 Big 5 matches were played after 30 June 2020, so 2019-20 features contain post-cutoff football, and `mv_entry` is mostly the April-2020 COVID markdown. Flag or exclude it in valuation training.
- **TM `position` / `sub_position` are July-2026 snapshots** (Joelinton is a midfielder there even for his striker seasons). They stay in `tm_players` only; use `primary_lineup_position` for season-true roles.
- `intl_tournament_*` is NULL for every FBref season: `appearances.csv` only covers national teams in 2025-26.
- The EFL Cup (`CGB`) is absent from `competitions.csv` and only present from 2023-24, so it goes to `uncatalogued_minutes`, not `domestic_cup_minutes`. It still counts in `total_official_minutes`, which therefore has a small break for English clubs.
- `mv_entry` is NULL when the latest valuation is over 540 days old (50 cases). The +2y target for 2024-25 is NULL by design.
- `sca_p90` uses min/90; FBref's own SCA90 skips matches without event data, so 99 of 11,268 one-club regular seasons differ slightly.

## Session 2 — Empirical Bayes, Tactical Roles & Positional Conversion
Rebuild with `python -m src.roles_and_conversion`, verify with `python -m src.check_roles` (52/52 gates). The parquet copies and the GMM cache stay in `data/processed/` (git-ignored). Every number below is in `outputs/reports/roles_audit.json` unless marked *exploratory*. `build_warehouse` replaces the whole database, so **rerun this step after any Session 1 rebuild**.

**Leakage design**
- EB priors and team-context slopes applied to season `t` are learned from seasons `<= t`. The gate deletes every season after 2022-23 and gets identical features. A SQLite read log confirms that no valuation or snapshot-position column is read.
- **Exception:** the PCA/GMM role geometry is fitted on all seasons, as specified. For backtests use `role_name_fit_2017_2021`, which is fitted on 2017-21 only.
- Stored conversion probabilities are out-of-fold by player *and* trained only on seasons `<= t`. Cost of the time restriction: log-loss 0.278 vs 0.270.

**Empirical Bayes**
- Prior strength `k` is learned (in 90s): touches 0.3-0.4, SCA 1.9-2.8, tackles+interceptions 2.6-4.5, shots 3-6, blocks 8-16. EB beats raw rates at predicting next season in 30/30 metric x minutes buckets.
- **npxG and xAG are not Poisson counts.** Unit-count variance gave a *negative* between-player variance. The sampling variance is scaled by a shot-level dispersion factor learned from the data (about 0.2-0.3).
- Limit: Poisson noise understates match-to-match variance for touches and passes, so their reliability weights are close to 1 after one match. `w_composite` averages over metrics; Session 3 should not use the touch or pass weights alone.
- Two 1-minute rows have no Opta block. They get the prior mean with weight 0 (`stats_missing = 1`).

**Team context**
- Slopes are within-player (same player, different team context). Cross-sectional slopes would also remove talent, since better players join better teams: for forwards' touches 0.67 across players vs 0.27 within. 2017-18 and 2018-19 have too little history and fall back to cross-sectional slopes.
- Rank correlation with team touch dominance, before -> after: DF touches 0.75 -> 0.10, MF 0.62 -> 0.15, FW 0.38 -> 0.20; DF clearances -0.27 -> -0.04. Raw EB and adjusted versions are both stored.
- The adjustment reorders defenders' passing volume a lot (rank correlation raw vs adjusted 0.67; the 0.6 gate was set after seeing this). Tackles, blocks and recoveries were barely team-driven to begin with (|r| <= 0.17).
- Opponent touches are not in the data; `opp_touch_ratio` assumes own + opponent = 2x the league mean.

**Tactical roles.** 24 season-centred features (recoveries per 90 fall from 5.2 to 4.0 by 2024-25, which looks like a definition change), 8 PCs = 89.7% of variance, full-covariance GMM, **K = 10**.
- BIC alone does not decide: K=9 and K=10 differ by 4 points. K=10 was kept because its seeds agree (min pairwise ARI 0.845 with 30 restarts; 0.70 with 12, so restarts matter). *Exploratory:* K=9 and K=11 fell to 0.61 and 0.75 with 30 restarts.
- Temporal: fitted on 2017-21 and scored on 2022-24, ARI 0.83 and 91.6% same role. Across five refit seeds ARI is 0.69-0.83; the reported refit is the one with the best likelihood, not the best agreement.
- Silhouette is only 0.13: roles are regions of a continuum, not separate islands. Use the soft probabilities. The Inside / Second Forward cluster is 40% centre-forwards.
- Role names are assigned from cluster z-scores, and the build fails if a name's claims are false.

**Tactical twins.** Euclidean distance in standardized feature space, not PCA space. Test: does it find a player's own next season among all regulars? Top-10 rate 61% vs 58% cosine, 48% PCA-Euclidean, 38% Mahalanobis.
- `similarity_score` = % of players whose own next season is at least that far away. 50 is "as alike as a typical player is to himself a year later". Outliers score low by design: Yamal's best twin is 18, Van Dijk's is 96.
- Twins come from the same season, so a 2022-23 query never sees later seasons. `TwinIndex.find(player, season, pool=...)` covers other pools. Rodri has too few 2024-25 minutes, so Pedri is the spot check.

**Positional conversion**
- Regularized logistic regression narrowly beats LightGBM (log-loss 0.270 vs 0.282; macro-F1 0.899 vs 0.896). Stored version: log-loss 0.278, macro-F1 0.897, calibration error 0.006. Features are centred on the league-season mean since the calibration pass below.
- **Position-group EB priors leak the label.** A centre-back with three shots gets exactly the defender prior for SoT%. Using them "improves" log-loss from 0.270 to 0.208. The conversion model therefore uses its own pooled priors.
- `PrgP` and `PrgC` exclude the defensive 40% of the pitch by definition, so these two requested features carry a trace of zone information.
- **Transfermarkt has no wing-back label.** It files wing-backs as Left/Right Midfield. Decision: when FBref lists such a player as a defender first that season, he is `FB`, and so are his wide-midfield starts that season. This relabels 821 player-seasons, 532 of the 765 wide-midfield regulars. Compared with the literal mapping, log-loss improves from 0.334 to 0.278 and FB F1 from 0.829 to 0.916.
- Limits of that rule: it needs an FBref season, so wing-back starts outside the Big 5 still count as `AM_W`. Wide midfielders FBref does not list as defenders first (Philipp Treu, 2024-25) stay `AM_W`; if the model says FB they get `wingback_label_artifact`, not `untapped_candidate` (43 regulars, down from 353).
- Statuses added to the two specified: `limited_exposure` (1-2 starts), `wingback_label_artifact`, `history_unknown`, `macro_pos_unresolved`, `not_flagged`. Line-up history starts in 2016-17, so "0 starts" means none since then.
- Fallback without line-ups is used only where an FBref label is at least 80% pure (`MF`, `MF,FW`). 1,035 player-seasons stay unresolved, one of them a regular.

**Does it predict real switches?** P(future position) of switchers vs players who stayed, same origin, 2017-23 -> t+1. Excluded: 149 changes without a majority position, and 27 relabels where the player keeps the same Left/Right Midfield slot and only FBref's listing order flips (Doherty, Solly March).

| Cohort | n | Median P, switchers / stayers | AUROC (95% CI) | Best alternative right | Naive guess | P >= 0.25 |
|---|---|---|---|---|---|---|
| All genuine switches | 583 | 0.195 / 0.008 | 0.83 (0.82-0.85) | 81% | 63% | 46% |
| Under 20% of starts there in `t` | 262 | 0.071 / 0.006 | 0.75 (0.72-0.78) | 69% | 53% | 27% |
| First time (< 3 career starts there) | 81 | 0.020 / 0.004 | 0.69 (0.63-0.75) | 57% | 63% | 22% |

- **Why first-time AUROC falls from 0.73 (literal mapping) to 0.69 (0.692).** Not because an artifact had inflated the 0.73: back-three/back-four relabels were already excluded from that test. The set of switches changed.
  - On the 56 switches both versions contain, the new labels are slightly *better*: 0.713 -> 0.731.
  - 25 switches become visible that the literal mapping hid inside `AM_W`. 19 are `AM_W -> FB`, typically a winger turned wing-back (Kostić, Ritchie, Dønnum). They score only 0.604.
  - 5 switches that existed only under the literal mapping, which scored 0.883, disappear.
  - So 0.69 is the more honest number: the old labels left out some of the hardest conversions. The cohorts are small and the confidence intervals overlap.
- For first-time moves the ranking signal is real but weak, and naming the destination (57%) is *worse* than always guessing the most common one (63%). Part of the headline AUROC is players who were already part-time in the new position.
- **"Untapped" is a shortlist, not a forecast.** 16 of 245 flags (6.5%) had 3+ starts there next season, vs 1.8% for unflagged players (3.7x lift).
- Named cases, last regular season at the origin position (4 hits, 2 partial, 4 misses, 2 untestable):
  - **Hits:** Saka FB->AM_W 0.55, Valverde DM_CM->FB 0.48, Llorente AM_W->FB 0.38 and DM_CM->AM_W 0.38. Only Valverde had fewer than 3 earlier starts in the new position.
  - **Partial** (no flag, but the right alternative and above 80% of stayers): Joelinton CF->AM_W 0.19, Koundé 0.04.
  - **Misses:** Joelinton CF->DM_CM 0.002, Gvardiol under 0.001, Camavinga 0.03, Valverde DM_CM->AM_W 0.03.
  - **Untestable:** Davies (80 minutes before the switch) and Zinchenko (already a left-back in his first season here).
- Moves into full-back are the weakest common ones: AM_W->FB AUROC 0.78 (median P 0.05, n=45), CB->FB 0.78 (0.08, n=49). A player's numbers show the job he is given, not what he could do elsewhere.

## Session 3 — Intrinsic Valuation, Age Curves & Moneyball Signals
Rebuild with `python -m src.valuation_and_age_curves` (~2 min; ~20 s when identical fits are cached in `data/processed/`), verify with `python -m src.check_valuation` (44/44 gates, including the Session 1 and 2 gates). Run it after any Session 1 or 2 rebuild. Figures below are for the model with injury and set-piece features (last section). Numbers are in `outputs/reports/valuation_audit.json` unless marked *exploratory*.

**Leakage design**
- Training data comes through a SQLite connection that refuses `target_mv_*`, `snapshot_*`, `tm_transfers`, contract fields and `tm_players.position`. The only raw file read is `games.csv` (results up to 30 June, for league tables and UEFA stage).
- The gate reruns the 2022-23 chain with later seasons deleted and the 2022-23 prices replaced by noise. Fair values do not change.
- **Session 2 role probabilities are not causal** (geometry fitted on all seasons). PCA and GMM are refitted inside each training window here. Cost: none (RMSE 0.429 both ways).
- Player workload stays NULL where appearance data is missing, with a `workload_missing` flag. Club-level UEFA stage covers those rows.
- `big5_seasons_to_date` is capped at 3 because history starts in 2016-17.
- 2017-2019 rows are cross-fitted by player inside 2017-2019 and flagged `crossfit_diagnostic_2017_2019`. They are not forward predictions.

**Accuracy**, forward folds 2020-21 to 2024-25, 7,478 regulars, log EUR

| Model | RMSE | MAE | R² | Spearman | MdAPE |
|---|---|---|---|---|---|
| Baseline (age, position, league, minutes) | 0.883 | 0.721 | 0.448 | 0.650 | 59% |
| Full Ridge | 0.447 | 0.353 | 0.859 | 0.930 | 29% |
| LightGBM L2 | 0.429 | 0.338 | 0.870 | 0.931 | 28% |
| LightGBM P50 | 0.436 | 0.344 | 0.866 | 0.928 | 28% |
| **P50 + drift correction (stored)** | **0.427** | **0.335** | **0.871** | **0.931** | **27%** |
| Market-anchored P50 (diagnostic) | 0.322 | 0.244 | 0.927 | 0.962 | 19% |

- LightGBM is only about 4% better than the Full Ridge. The gain over the baseline comes from the features, not the algorithm.
- **Price inertia:** adding last year's price removes 46% of the remaining squared error. Last year's price alone reaches R² 0.62.
- **Market level.** Without a season term, fair values are 8% too low on average. The model uses a constant-quality price index, extrapolated from past seasons. Using the last known level instead is almost as accurate (0.430 vs 0.429).
- **COVID.** Dropping 2019-20 makes results worse (0.438 vs 0.429); down-weighting or flagging it does not help either (0.431, 0.429). It stays in.
- **Training threshold.** `>= 450` and `>= 900` minutes are close (0.427 and 0.429); all minutes gives 0.434. `>= 900` is used. Players under 900 minutes have their own model (RMSE about 0.70) and are not rated.
- **Drift correction.** Uncorrected forward values were about 15% too high for ages 29-32 in every season, and too low for teenagers and the Premier League. Deleting each player's own past rows left the bias unchanged, so it is not memorised price history. Recency weights did not fix it either (these three checks are *exploratory*). The correction learns from the errors of earlier folds only.
- The correction, market level and thresholds were chosen by looking at these same folds, so the accuracy figures are slightly optimistic.
- **Duan smearing** gives a mean of EUR 16.0m against an actual 15.3m (14.7m without smearing). `fair_value_mid_eur` is a median, `fair_value_mean_eur` a mean; signals use the median.

**Intervals.** Raw P20-P80 quantiles cover 52% instead of 60%. Offsets from earlier folds raise that to 65% (58-69% by season; 2022-23 is lowest, with 26% of prices above P80). Coverage by *actual* price is lopsided by construction: 33% of players above EUR 40m are priced over P80. By *predicted* price it is 61-75%.

**Age curves** (7,029 value and 6,270 performance transitions, 95% bootstrap)

| | Performance peak | Value peak | Value change per year after peak |
|---|---|---|---|
| All | 24.0 (23.2-24.9) | 26.6 (26.3-26.9) | -16% |
| CB | 24.2 | 26.8 | -17% |
| FB | 23.6 | 26.7 | -17% |
| DM_CM | 23.6 | 26.5 | -16% |
| AM_W | 24.1 | 26.7 | -17% |
| CF | 24.0 | 26.5 | -16% |

- Value peaks about 2.6 years after per-90 performance. Performance is flat from 23 to 26, so its exact peak age is soft.
- **Survivorship.** From 27 to 34 the cross-section shows a performance loss of 0.16 SD; the same players lose 0.77 SD. For value: -1.31 vs -1.89 log points.
- Differences between positions are mostly within noise, so position and role curves are shrunk strongly towards the pooled curve. Similar role peaks reflect that shrinkage and are not evidence that roles age alike.
- The performance index is a price-free composite of same-season z-scores by position. A market-weighted version is steadier from year to year but uses prices, so it could not be compared with the value curve fairly. It peaks at 24.6.
- Performance transitions need the same position in both seasons. Otherwise wingers relabelled as full-backs appear to improve because the comparison group changes; this first produced a false winger peak at 32 (*exploratory*).
- Value changes are net of the price index. Removing the COVID transitions leaves the peak at 26.5. The value curves for 2017-2021 and 2022-2024 correlate at 0.99, and the largest peak shift is 0.5 years. The performance curve is less stable: 0.90, with the pooled peak moving from 23.5 to 24.4.
- Requiring 900 minutes in both seasons still hides players who lost their place. Counting anyone with Big 5 minutes the next season moves the value peak to 25.9, so `expected_val_retention_*` is somewhat optimistic.

**Signals**
- `confidence_score` = 40% EB reliability (touch and pass weights excluded), 40% interval tightness, 20% data completeness. It is cut below 900 minutes and for prices older than 180 days. Median error falls from 0.38 in the lowest band to 0.25 in the highest.
- SHAP values are LightGBM's built-in exact TreeSHAP (`pred_contrib`), the routine `shap.TreeExplainer` calls for LightGBM; the `shap` package is not installed.
- `gca` has no Empirical Bayes version in Session 2, so shot-creating actions stand in for it.

**Limits for later sessions**
- **Fair value means "at this club".** Club and league are the main driver for 42% of `Strong Value` players (this and the next figure are *exploratory*). Gündoğan, Lucas Vázquez and Javi Galán look cheap because the model credits them with an elite club, and a buyer would not acquire that premium. Average bias by club tier is close to zero, so this affects interpretation rather than calibration.
- 67% of `Strong Value` players from 2020-21 on are at ages where value is expected to fall. Session 4 should compare them with controls of the same age and price.
- Winter movers mix two clubs: Khusanov is scored mostly on Lens but priced as a Manchester City player.
- `Sell-High` flags also catch what the data cannot see: agreed transfers (Zubimendi), reputation, leadership (Van Dijk) and contracts.
- **Session 4 must use the `as_of_*` curves** and the stored `expected_val_retention_*` columns. The `2017-2024` and `2022-2024` curves contain prices up to June 2025, which are backtest outcomes. The stability check has already shown their average shape. For 2017-18 no earlier transition exists, so its retention is not causal.

## League-Season Calibration (between Sessions 3 and 4)
Run order after any rebuild: `roles_and_conversion`, `player_history`, `understat_shots`, `valuation_and_age_curves`, `league_calibration` (~1 min with cached fits, several minutes without), `history_ablation`, `understat_ablation`, then the checks. Numbers: `outputs/reports/league_calibration_audit.json`.

**What was added**
- `league_season_baselines`: minute-weighted mean and SD of 52 EB metrics per season, league and position (240 rows; smallest cell 30 players).
- `player_season_features_eb`: `*_vs_lg` (metric minus own league-season mean) for all 52 metrics and `*_lg_pos_pct` (percentile among the league's regulars in that position) for 32. 449 player-seasons split between two leagues use minute-weighted baselines. Existing columns are unchanged.
- **Additive, not multiplicative.** Both remove the league effect. Scaling by season mean / league mean leaves the season drift in place (take-on success: 25% of variance before and after); subtraction removes both. For rates the spread does grow with the mean, which favours scaling, but a signed difference in per-90 units is easier to read and is never presented as a rate, so negative values are not negative counts.
- Changing or deleting later seasons leaves earlier baselines bit-identical. **Exception to the 30 June rule:** FBref gives season totals only, so 2019-20 baselines include the matches played after 30 June 2020.

**How much do league and season matter?** Share of variance (eta squared), 11,963 regulars
- League: at most 2.7% (fouls), then switches 2.2%, carries 2.1%, blocks 2.1%. Within the same position the largest are middle-third touch share 4.2%, blocks 3.4% and fouls 3.2%.
- Season matters more for a few metrics: take-on success 25%, recoveries 6%, switches 3.6%, tackle success 3.5%.
- 2017-18 Bundesliga recoveries average 4.5 per 90 against 5.3-5.5 elsewhere; by 2024-25 the gap is gone. This looks like a coding change rather than football.

**What happens to players who change league?** 636 switches with 900+ minutes in both seasons. The adjusted figures use the 448 without a season split between leagues, against 6,220 pairs who stayed, controlling for own level, position, age, season and changing club.

| Joining (n) | npxG | xAG | SCA | Prog. passes | Prog. carries | Tkl+Int | Pass % |
|---|---|---|---|---|---|---|---|
| Premier League (147) | -10%* | -11%* | -8%* | -12%* | -9%* | +6%* | -1.7 pp* |
| La Liga (76) | +9% | -6% | -4% | -9%* | +6% | -9%* | +0.5 pp |
| Serie A (98) | -5% | 0% | +15%* | +3% | +7% | 0% | +1.4 pp* |
| Bundesliga (53) | +14% | +21%* | +10%* | +10% | +5% | -2% | -1.8 pp* |
| Ligue 1 (74) | +11% | +11%* | +1% | +20%* | +6% | +2% | +2.6 pp* |

\* false discovery rate below 5%.
- The Premier League is the only league where all five attacking and progression metrics fall.
- Single routes are small: 4 of 20 have 30 or more adjusted cases, La Liga -> Bundesliga has 4. Largest route: Ligue 1 -> Premier League, n=47, progressive passes -19%, npxG -20%.
- League explains 4-19% of the variation between movers. These are averages, not forecasts for one player. Only 74% of league movers were regulars the next season (72% for club moves inside a league), so failed moves are missing.
- **A league average is not a league difficulty.** Movers absorb the gap between two league averages for SCA (slope 1.0) and progressive passes (1.5), but not reliably for npxG (0.2), xAG (0.1) or progressive carries (0.1). There the averages also reflect who plays in the league, so centring can remove talent.
- Stored in `league_transfer_translation`. It is fitted on all years, so it is context only and must not become a feature. It was not tested in the valuation model.

**Session 2: season-centred (before) vs league-season centred (after)**

| | Before | After | Kept |
|---|---|---|---|
| Role seed ARI, mean / min of 8 seeds | 0.925 / 0.845 | 0.768 / 0.592 | before |
| Role ARI on unseen 2022-24 | 0.83 | 0.63 | before |
| League chi2 over roles (36 df) | 182 | 160 | |
| League chi2 per df inside positions | 3.98 | 4.09 | |
| Own next season in top 10, all / league movers | 60.7% / 37.9% | 60.0% / 39.6% | before |
| Conversion log-loss | 0.2806 | 0.2780 | after |
| Conversion macro-F1 / FB F1 | 0.896 / 0.913 | 0.897 / 0.916 | after |
| Switch AUROC, all / first-time | 0.832 / 0.685 | 0.833 / 0.692 | after |

- **Roles and twins stay season-centred.** League skew was weak to begin with (Cramer's V 0.06) and hardly fell, while the roles became much less reproducible: no full-covariance model passed the seed gate. Removing only the league difference at a fixed position mix did not help (mean ARI 0.78).
- The gain for league movers in the twin test is within noise (+1.7 points, 95% CI -0.6 to +4.2). The loss over all players is small but real (-0.7, CI -1.3 to -0.1). Twins now carry `same_league_flag` and `league_context_note`, and `TwinIndex.find(..., league="same")` searches one league.
- **Conversion uses league-season centring.** The log-loss gain is 1% (difference CI -0.0050 to -0.0004); AUROC changes are within noise. Not everything improved: position shares within a league are slightly less well calibrated (largest gap 3.1 vs 2.2 points), the "untapped" lift fell from 4.1x to 3.7x, and first-time destinations are named correctly 57% instead of 59% of the time.

**Session 3: three variants in the same forward folds.** A = before; B = metrics centred by league-season; C = A plus 10 `_vs_lg` and 10 `_lg_pos_pct` features

| | A | B | C (adopted) | Control |
|---|---|---|---|---|
| RMSE | 0.4337 | 0.4331 | 0.4332 | 0.4331 |
| RMSE, mean of 6 refits | 0.4347 | 0.4339 | 0.4326 | 0.4318 |
| Largest league bias, mean of 6 refits | 0.067 | 0.065 | 0.062 | 0.064 |
| Mean absolute league bias, mean of 6 refits | 0.029 | 0.031 | 0.028 | 0.030 |

- The player bootstrap cannot separate the variants (every RMSE difference CI includes 0). Across refits with other seeds C beat A in all 36 pairings on RMSE and on the largest bias, so it was adopted. The gain is about 0.5%.
- **The accuracy gain is not a league effect.** The control adds the same percentiles computed over all five leagues together and does at least as well. League information only makes the per-league bias slightly smaller.
- The Premier League is still undervalued by 6% and La Liga overvalued by 5%. `Sell-High` therefore remains more common in the Premier League (28% vs 14-19% elsewhere): compare within a league, or control for it in Session 4.
- 14% of regulars changed tier against the previous version (gap correlation 0.99).

## Injuries, Career Workload & Set Pieces (between Sessions 3 and 4)
Build with `python -m src.player_history` (~10 s), test the valuation with `python -m src.history_ablation` (~30 s with cached fits, ~7 min without). Numbers: `outputs/reports/injury_workload_setpiece_audit.json` unless marked *exploratory*.

**Sources** (`data/raw/tm_extended/`, Transfermarkt snapshot of about 14 September 2025; 2024-25 is complete)
- `player_national_performances.csv` is **rejected and never opened**. It holds career totals per national team as of the snapshot, so every past season would contain future caps. Its debut column is empty and only 9 of 11,825 debut match ids can be dated. 807 of 3,485 capped players are missing, Bellingham among them.
- 334 of 6,631 matched players are in neither remaining file (Theo Hernandez, Milinkovic-Savic, Romagnoli). Their 622 player-seasons are NULL with `injury_data_missing = 1` / `workload_data_missing = 1`; the 10 player-seasons without a Transfermarkt match are treated the same way.
- 757 covered players have no injury record. They count as 0 days, with `has_injury_record = 0`: "none recorded" cannot be told apart from "never injured".

**Injury tables** (`tm_injuries_clean`, `player_season_injuries`)
- 111 duplicate rows and 2 undatable rows are removed. Overlapping records are merged inside each class, which removes 10,674 double-counted days.
- Spells belong to the season of `from_date` (`season_name` disagrees in 721 rows). **Days are counted where they fall**: a May-August injury gives May and June to season `t`, the rest to `t+1`. `inj_days_season_carryover` isolates that rest.
- `_prev_2y` and `_prev_3y` are windows that end on 30 June `t+1` and include season `t`. An injury is severe once it has lasted 60 days *by the cutoff*.
- Classes by exact label: `covid` (Corona virus, Quarantine), `non_injury` (Fitness, Rest), `illness` (61 labels such as Ill, flu, heart problems), everything else `medical`, including "unknown injury" (the most common label) and "Muscle fatigue". The muscle subset is a text rule. Full lists are in the audit file.
- `games_missed` cannot be split at a cutoff and is not stored.
- 342 injuries have no end date. They run to the snapshot, or to the end of their season if the player appeared later. This cannot change a capped value.
- **Recording drifts.** Player-seasons with a medical injury rise from 48% in 2017-18 to 59% in 2024-25. `*_vs_season_mean` and `*_pct_in_season` compare within a season. Records added to old seasons later cannot be detected.

**The `minutes_played` defect** (`player_career_workload_asof`)
- The column is **minutes per goal**, rounded up, and blank without a goal: Salah's 3,377 league minutes in 2024-25 appear as 117. Used as it stands, it would be wrong in every row except one-goal seasons.
- Rebuilt as (value - 0.5) x goals for scorers. Others get 89.9 per full match, 70.7 when subbed off and 16.5 when subbed on, learned from non-scorers in 2017-21.

| Tested on 7,747 league rows, 2022-24 | Mean abs. error | Bias, scorers | Bias, non-scorers |
|---|---|---|---|
| One regression for everybody | 44.8 | -2.3 | +14.4 |
| Hybrid, same regression for non-scorers | 20.7 | +2.1 | +14.4 |
| **Hybrid, non-scorer weights (stored)** | **19.9** | **+0.4** | **+3.8** |

- Outside the Big 5 only scorers can be checked (typical error 2-3%, *exploratory*).
- Senior, reserve (B teams, U21-U23) and youth (U20 and younger) minutes are separate, by team name first and competition second.
- A calendar-year season such as "2019" ends in December, so it counts from the 2019-20 cutoff on. 1,172 rows are held back by this rule. 2019-20 still contains the matches played after 30 June 2020.
- Pre-21 totals split the season of the 21st birthday by date. `pre21_senior_min_full_seasons` leaves that season out.

**Does heavy senior football before 21 lead to injuries later?** Outcomes are seasons 2018-19 to 2024-25 that start between the 21st and 27th birthday. The primary cohort is everyone with Big 5 minutes *before* 21 (1,519 players, 5,409 seasons), followed to any club; seasons without football count as 0 minutes.

| Senior minutes before 21 | Players | Injury days / season | Seasons with a 60+ day injury | Senior minutes / season | Seasons < 900 min |
|---|---|---|---|---|---|
| < 1,500 | 700 | 26.7 | 11.1% | 1,457 | 33% |
| 1,500-3,000 | 310 | 36.5 | 15.6% | 1,741 | 23% |
| 3,000-5,000 | 295 | 38.4 | 14.7% | 1,863 | 21% |
| 5,000+ | 214 | 42.1 | 17.8% | 2,294 | 13% |

| 5,000+ against < 1,500 (95% CI, clustered by player) | Season, age, position | + price and league at 21 | + injuries and other minutes before 21 |
|---|---|---|---|
| Injury days per season | +15.0 (9.2 to 20.9), p < 0.001 | +4.2 (-3.0 to 11.3), p = 0.25 | +3.7 (-3.8 to 11.1), p = 0.33 |
| 60+ day injury, odds ratio | 1.70 (1.31 to 2.19), p < 0.001 | 1.33 (0.97 to 1.84), p = 0.08 | 1.35 (0.96 to 1.90), p = 0.08 |
| Injuries per minute played, ratio | 1.32 (1.14 to 1.52), p < 0.001 | 0.93 (0.77 to 1.11), p = 0.42 | 0.94 (0.77 to 1.14), p = 0.52 |
| Senior minutes per season | +789 (660 to 918), p < 0.001 | +361 (205 to 516), p < 0.001 | +402 (236 to 568), p < 0.001 |

- **Verdict: not supported as delayed damage, but a modest effect is not excluded.** The raw link is real. It is no longer significant once players of similar price and league are compared, and the per-minute injury rate is then not raised. Per 1,000 extra minutes: +2.2 days raw (p < 0.001), +0.5 adjusted (p = 0.37).
- Injuries before 21 explain almost none of the link (+14.6 days with only that control added). Price does. Valuable players play more, and their injuries are probably recorded more completely. Price at 21 is itself partly a result of early minutes, so the adjusted figure may be too low.
- **The wide cohort disagrees in part.** All 4,308 matched players still show +7.2 days (3.8 to 10.6) after every control. Most of them have no price at 21, and those who reached the Big 5 later are in the data because their careers went well, so this is the weaker test.
- **Availability: the opposite of the hypothesis.** Heavy early minutes go with more minutes at 21-26. Their growth from 21-22 to 24-26 is smaller (-53 minutes per 1,000, from a higher start); at equal minutes at 21-22 the difference is +30 (p = 0.045).
- **Pedri and Gavi cannot decide it.** Pedri (about 11,400 minutes before 21) has one season that starts after 21: 42 injury days, about 4,500 minutes. Gavi (about 9,300) has none.
- **Club football only.** National-team minutes are missing, and they matter most for this kind of player. No correction for multiple outcomes was made.

**Set pieces** (`player_set_piece_profile`, season `t` only)
- `open_play_sca_p90` + `dead_ball_sca_p90` = total SCA. `dead_ball_sca_share` is shrunk by 6-9 pseudo-actions towards the position-group share of the same season.
- FBref also counts throw-ins, goal kicks and kick-offs as dead balls. Full-backs with many throw-ins therefore have some share without taking set pieces.
- `set_piece_taker_flag`: 1+ corner per 90, 0.25+ direct free-kick shots per 90, or 2+ penalties. 24% of regulars.
- `open_play_pct_gap` shows what a creator loses without set pieces. 2024-25: Yanis Zouaoui falls from the 93rd to the 27th percentile of Ligue 1 full-backs, Leif Davis from the 90th to the 53rd in the Premier League, Sergi Darder from the 56th to the 8th among La Liga wide and attacking midfielders.

**Session 3 ablation**, same forward folds, 7,478 regulars. The shuffled control gives every player somebody else's values.

| | Baseline (C) | + Injury | + Set-piece | **+ Both (stored)** | Shuffled |
|---|---|---|---|---|---|
| RMSE | 0.4332 | 0.4259 | 0.4319 | 0.4269 | 0.4338 |
| RMSE, mean of 6 refits | 0.4326 | 0.4265 | 0.4316 | 0.4265 | 0.4337 |
| Refit pairs better than baseline | | 100% | 92% | 100% | |
| P20-P80 coverage | 64.6% | 64.6% | 64.2% | 65.3% | 65.1% |
| Largest league bias, mean of 6 refits | 0.062 | 0.061 | 0.063 | 0.063 | 0.059 |

- Adoption rule, fixed before the results: lowest refit RMSE among variants that improve or tie, with coverage of 50-70% in every season and at most 0.002 more league bias. It selects both blocks.
- **The gain comes from injuries (1.4%).** Set-piece features help slightly alone and add nothing on top of injuries (difference 0.00002, refit SD 0.0006). They are kept because a tie is allowed and they cost nothing.
- **Injuries raise fair value, they do not lower it.** The old model read few minutes as lack of quality. Players who missed more than 120 days were priced 0.25 log points above their fair value on average; that gap is now 0.14. Their `Sell-High` rate falls from 35% to 27%. The model does not price injury *risk*, so Session 4 should look at that separately.
- Not only fame (*exploratory*): the number of injury records to date, a proxy for how closely a player is followed, brings about a quarter of the gain, and the injury block still adds the rest on top. The missing-data flag has no effect.
- 17% of regulars changed tier (gap correlation 0.98).

## Understat Shot Origin: Set Pieces & Aerial Threat (between Sessions 3 and 4)
Build with `python -m src.understat_shots` (~20 s, needs `pyreadr`), test the valuation with `python -m src.understat_ablation`. Numbers: `outputs/reports/understat_setpiece_audit.json`. Tables: `player_understat_shots` (19,741 rows) and `fbref_understat_bridge` (5,704 links).

**Source and time window.** Five `.rds` files (`worldfootballR_data`, September 2025), 502,406 shots from 2014-15 on.
- Dropped: 137,072 shots before 2017-18, all 4,284 of 2025-26, and 5,629 from the 221 matches played after 30 June 2020. Kept: 355,421 rows, 1,179 of them own goals, which are not counted as shots.
- **2019-20 is handled differently from the other sources.** `fbref_stints` and `player_performances` are season totals and still contain the 221 late matches. Shots have dates, so here they are cut.
- **The minutes are cut too.** Dividing cut shots by full-season minutes would lower 2019-20 rates by about 17% in the Premier League, 15% in La Liga and 26% in Serie A, and not at all in Germany and France. The denominator is `us_minutes` = master minutes less those after 30 June 2020 (Transfermarkt match minutes; club share for 4 players it lacks). In the other seven seasons it equals the master minutes.
- Seven matches are missing in Understat: Kiel - Bochum (9 February 2025) and six Serie A matches of 25 May 2025. Their minutes stay in the rates, so 12 Serie A clubs are understated by up to 1/38 in 2024-25.
- The column `h_a` is called `home_away` from 2022-23 on. Own goals are listed under the scorer's own side.

**Identity.** Names propose a link, shot and goal totals in the same club-seasons confirm it. FBref's `Sh` leaves out penalties, so non-penalty shots are compared.

| Tier | Players | Rule |
|---|---|---|
| 1 | 5,423 | exact name (FBref or Transfermarkt spelling) and totals agree |
| 2 | 253 | similar name and totals agree |
| 3 | 20 | other name, 10+ shots, totals almost identical (Alejandro Gomez = Papu Gómez, 398 = 398) |
| 4 | 8 | other name, few shots, identical totals |

- 73% of links have identical shot totals over all seasons and 98% identical goals. The summed difference is 0.7% of all shots. All 28 links in tiers 3 and 4 were read by hand.
- **Understat only lists players who took a shot**, so "no link" is not the same as "unknown". `understat_status`: `matched_shots` 17,471, `matched_zero` 1,226 and `zero_shot_player` 1,030 (0 shots in FBref as well) are real values; `unmatched` 14 is NULL with `understat_data_missing = 1`.
- Covered: 99.93% of player-seasons, 100% of the 11,963 regulars. With a direct Understat id: 94.7% and 99.97%; among player-seasons with an FBref shot 99.93% and 100%. The 14 unmatched rows are all under 900 minutes. Adu Ares, Larra and Tachi are probably Malcom Adu, Gaizka Larrazabal and Alberto Rodríguez, but the evidence missed the rule and no override was added.
- 2019-20 totals after 30 June are used to decide who a player is, never as a value.

**Metrics.** Everything is on Understat's scale; FBref xG is never subtracted from it. `us_set_piece_xg` = `FromCorner` + `SetPiece`. Direct free kicks and penalties are separate. xG is a plain sum over shots, so it is higher than on Understat's website for players with several shots in one attack.
- Shares are shrunk towards the same season and position. The sample size is the *effective* number of shots, (sum xG)^2 / sum xG^2, because one big chance says less than ten small ones. The error in predicting a regular's raw share next season falls from 0.155 to 0.130 for set pieces, 0.157 to 0.123 for corners and 0.169 to 0.138 for headers (6,984 pairs).
- **Attackers are pulled in strongly** (about 20-115 prior shots), because set-piece dependence differs little between them. Beto has a raw share of 36% and a stored one of 19%. Use the stored share to rank and the xG columns to describe a season.
- Players without a shot have the position average as share, with `us_share_reliability = 0`.
- Set pieces give 81% of a centre-back's npxG in 2024-25, 14% of a centre-forward's and 8% of a winger's.
- Rates per 90 are not shrunk. Filter by minutes before ranking.

**Session 3 ablation: not adopted.** Four features (`us_open_play_xg_p90`, `us_set_piece_xg_share`, `us_headed_xg_p90`, `understat_data_missing`) on top of the stored model, same forward folds, 7,478 regulars. About 5 min without cached fits.

| | Baseline (ea8981e, stored) | + Understat | Shuffled control |
|---|---|---|---|
| RMSE | 0.4269 | 0.4261 | 0.4266 |
| RMSE, mean of 6 refits (SD) | 0.42646 (0.00055) | 0.42624 (0.00034) | 0.42725 (0.00054) |
| Refit pairs better than baseline | | 61% | 19% |
| P20-P80 coverage | 65.3% | 64.5% | 64.7% |
| Largest league bias, mean of 6 refits | 0.063 | 0.060 | 0.063 |

- The rule was fixed before the results: the gain must exceed one refit SD and hold in 90% of refit pairs. The mean is 0.0002 lower, which is 0.4 SD, so this counts as a tie. The player bootstrap agrees (-0.0007, 95% CI -0.0018 to +0.0004).
- `player_valuation_oof` is unchanged. The features do beat the shuffled control, so they carry some information, but the FBref shooting and heading metrics already hold most of it.
- `understat_data_missing` is 0 for every regular, so it cannot contribute to this test.
- The table is kept for Session 4 (does set-piece output last?) and the Session 5 cards.

## Goalkeepers & Out-of-Possession Layer (between Sessions 3 and 4)
Run in this order, and again after `build_warehouse`, which replaces the whole database: `python -m src.gk_pipeline` (6 s), `src.gk_valuation` (~1.5 min), `src.team_possession_oop` (~30 s), `src.ip_roles` (~14 s), `src.check_gk_and_oop` (~50 s, 77 gates). Numbers: `outputs/reports/gk_and_oop_audit.json`. New tables only: `gk_season_master`, `gk_season_injuries` (1,634 rows each), `gk_roles` (956), `gk_valuation_oof` (596), `team_season_possession` (780), `player_oop_profile` and `player_ip_roles` (19,741 each). The 27 existing tables are compared by SHA-256 with `outfield_table_hashes.json`, taken before the first write; after a deliberate rebuild run the check with `--rebaseline`.

**Goalkeeper sources.** Season tables from `worldfootballR_data` for 2017-18 to 2023-24, `players_data-2024_2025.csv` for 2024-25 (all league matches played; 119 keepers with 900+ minutes, in 120 rows of the file because Brice Samba is listed for two clubs).
- 1,634 goalkeeper-seasons, 956 with 900+ minutes. Regulars: 100% have keeper stats and a Transfermarkt link, 99.7% a market value. All rows: 99.9% and 99.9%. Not linked: Alejandro Primo (90 min) and Churripi (244 min).
- The French and Italian match-level *player* files contain defence tables up to 2022-23. Their *team* files are used instead, with the defence rows naming the keeper.
- Five stints lack stats in the season tables. Four were summed from match files (Robert Sánchez at Brighton, Léo Jardim twice, Luís Maximiano). Tommaso Martinelli (90 min) stays NULL.
- `onGA` in the raw FBref file differs from the keeper table by 2+ goals in 21 stints. Transfermarkt agrees with the keeper table in 19 and with the raw file in 2, so the keeper table is used.
- 2024-25 has no goal-kick block. Goal kicks are derived as all passes minus passes without goal kicks (launch share against match files: r 0.956, mean difference 3.9 points). Goal-kick length is NULL.
- `save_pct` is saves / shots on target. FBref's own figure treats penalties differently.

**2019-20.** 442 team-matches after 30 June 2020 are subtracted, both stats and minutes (40,225 minutes, 93 keepers), so rates are not depressed: shots faced per 90 are 0.998 of the full season. Six rows were named from Transfermarkt and 20 split by minutes between two keepers. **Fallback:** passing by length, progressive distance and touches exist only as season totals. They keep the July-August matches with full-season minutes. The same holds for outfield defending in `player_oop_profile`.

**Goalkeeper roles.** Fits are weighted means of percentiles among the season's Big 5 regulars (`RECIPES` in `gk_pipeline.py`), one label per axis: Ball-Playing / Balanced / No-Nonsense and Sweeper / Line-Holding. Priors use seasons up to t only.
- Next-season Spearman (554 pairs): passing roles 0.75-0.76, sweeping 0.52, **shot-stopping 0.18**. One season of PSxG+/- says little about the next: a raw +0.43 per 90 is stored as +0.14.
- After a change of club (99 pairs) sweeping falls to 0.18, so it mostly describes the team. Passing roles keep 0.42-0.57.

**Goalkeeper valuation.** Forward only, 593 priced regulars 2020-21 to 2024-25, trained on 360 to 837 rows. Models predict the change from last year's price. 10 seeds; hyper-parameters by player-grouped CV inside the training window.

| Model | RMSE (log) | P20-P80 coverage | Interval width |
|---|---|---|---|
| Last year's price unchanged | 0.681 | | |
| Baseline (age, league, minutes, prior price) | 0.465 | 63.9% | 0.77 |
| **Ridge (stored)** | **0.384** | 64.9% | 0.62 |
| LightGBM | 0.392 | 65.3% | 0.70 |
| Ridge without prior price | 0.510 | 63.2% | 0.93 |
| Ridge without goalkeeper metrics | 0.392 | 60.9% | 0.62 |

- Ridge beats the baseline by 0.081 (95% CI 0.054 to 0.110). **Ridge and LightGBM are a statistical tie** (0.009, CI -0.012 to 0.029). Ridge is stored for the lower error, narrower range and simplicity.
- The first LightGBM grid stopped at 250 trees and scored 0.423; it always chose the largest setting. The grid was widened to 2,000 trees after that was seen. Ridge was unaffected by a wider grid.
- **The gain comes mostly from club results and European stage.** Added alone to the baseline they bring the RMSE to 0.394. Goalkeeper metrics alone give 0.412, but on top of everything else only 0.009, and that interval includes zero (-0.002 to 0.019). Injuries and last season's minutes add nothing beyond the other features.
- Prices of regular keepers rise until about age 31 (30.9, CI 30.1 to 31.7), later than the expected 27-30. This is where the yearly price change reaches zero. Keepers who lost their place are not in the sample, so the true peak may be earlier.
- Breakthroughs are missed: Joan García had a prior price of EUR 0.8m, a model value of 5.4m and a price of 25m.

**Team possession.** Touch share: own touches / both teams' touches, summed over matches up to 30 June. All 780 team-seasons are covered. The files have no `Poss` column; against FBref's published figure (684 team-seasons, 2017-18 to 2023-24) r = 0.9985, mean difference 0.95 points, maximum 3.6.
- **2024-25 stops on 2-3 February 2025** (58-63% of matches, `partial_season = 1`). The error cannot be measured for that season itself. Earlier seasons cut on 3 February differ from the full season by 0.91 points on average, 2.3 at the 95th percentile and 6.2 at most.
- 60 repeated team rows were removed (matches listed under two URLs and the 2022-23 Spezia - Verona play-off).

**Outfield profile.** `PAdj per 90 = actions / sum over clubs of (minutes / 90 x (opp_poss_pct / 50)^b)`. Priors and percentiles stay inside season and position (percentiles also inside the league), so the fall in recoveries from 5.2 to 4.0 per 90 does not affect them.
- **The first version used b = 1 (linear) and over-corrected.** `b` is now fitted per action and position (Poisson, regulars of seasons <= t). In 2024-25 it is, for example, 1.2 for centre-backs' clearances, -0.1 for midfielders' recoveries and -1.0 for midfielders' high tackles. Touch shares get the same correction on the logit scale (`padj_touch_share_*`). Raw `*_p90` and share columns are kept.

| Spearman with opponent possession | None | Linear (before) | Fitted (now) |
|---|---|---|---|
| Recoveries | -0.03 | -0.44 | -0.01 |
| Tackles, attacking third | -0.13 | -0.27 | -0.01 |
| Tackles, middle third | -0.01 | -0.22 | -0.02 |
| Clearances | 0.33 | 0.08 | 0.01 |
| Fit: Pressing FB/WB | -0.25 | -0.52 | -0.02 |
| Fit: Pressing Midfielder | -0.19 | -0.45 | 0.01 |

- The largest remaining value is 0.04 for a metric and 0.06 for a fit (inside a position 0.06). At dominant clubs (opponents under 42%) the mean pressing fits fall from 69 to 49 (full-backs) and 51 (midfielders).
- **What this costs.** A negative `b` means dominant teams really do win the ball higher up. Removing the whole correlation also removes that, so a fit now answers "compared with players whose team has as much of the ball", not "who presses most". Use the raw columns for the second question. Next-season correlation of the pressing full-back fit falls from 0.57 to 0.45: part of the old stability was the club.
- Roles: CB stepping / covering, FB pressing / holding, DM_CM pressing / screening / dropping, AM_W and CF tracking / outlet. Same label next season: 68%. 1,035 rows have no resolved position. Filter on `reliable_sample = 1` (900+ minutes).
- "Pressing" means tackles, recoveries and touches high up the pitch. There is no pressure or tracking data.

### In-Possession Roles
`src/ip_roles.py`, table `player_ip_roles`, numbers in `outputs/reports/tactical_roles_audit.json` (also holds every recipe, metric label and out-of-possession recipe for the Session 5 sliders). 18 templates in `ROLES`; `role_fit(table, weights)` scores any edited recipe.
- Fit = weighted mean of percentiles (EB rates; season x league x position group), 0-100. The highest fit is `ip_role`, the next `ip_role_secondary`; 19% of labels have a margin under 5 (`ip_role_borderline`). Under 900 minutes: NULL and `low_sample`.
- 11,962 of 11,963 regulars are scored. Vagner Gonçalves (2020-21, 967 min) has no known position.
- AM_W is split by line-up: Attacking Midfield and Second Striker are AM, the rest W. **AM groups are small** (10 to 35 per league-season, median 19), so their percentiles move in large steps.
- Next-season Spearman 0.62 (Poacher) to 0.82 (Channel Forward); after a change of club 0.45 (Ball-Playing CB, Inverted WB) to 0.77 (Target Forward).
- **Volume is not possession-adjusted here.** Fits rise with the club's own possession: Ball-Playing CB 0.72, Advanced Playmaker 0.53, DLP 0.52, Inverted WB 0.51, Inside Forward 0.50. High scores are partly the team.
- Goals minus xG was tested for the Poacher and dropped: next-season correlation 0.07, and the prior was at its cap in every group. Finishing is described by open-play xG, xG per shot and box touches.
- Box-to-Box is rarely the primary role (12% of midfielders), because a recipe that mixes attack and defence seldom gives extreme scores. Compare its fit column directly.
- "Inverted" is inferred from passing and few crosses. The data has no central-lane touches.
- The recipe weights are judgement, not fitted.

## Session 4 — Temporal Backtest, Winter Premium, U21 Workload & Blind Spots
Rebuild with `python -m src.backtest_and_audit` (~40 s), verify with `python -m src.check_backtest` (~40 s, 40/40 gates). `football.db` is only read. Numbers: `outputs/reports/session4_backtest_audit.json`. The winter/summer lookup for Session 5 is `outputs/reports/transfer_window_premiums.json`, not a table: a new table would fail the existing hash gate. Intervals are 95%, resampled or clustered by player.

**Choices that differ from the plan**
- `player_performances.csv` has season totals only, so autumn playing share comes from the dated `appearances.csv`. The two agree for classified winter deals (Spearman 0.91, median gap 33 minutes, n = 244).
- **2022-23 to 2024-25 is not free of missing transfers.** Of the club changes visible in match data, 12.9% have no transfer row in 2022-23, 0.3% in 2023-24 and 5.7% in 2024-25 (48% in 2018-19). 17,237 rows are dated after 30 June 2025; 520 of them are the ones flagged as future.
- Outcomes come from `tm_valuations` for everyone, also players who left the Big 5. 205 of 6,045 outfield signals have no newer price; counting them as -50% keeps the result (+0.071).

**1. Does the valuation gap predict next year's price?** 5,840 outfield signals, 2020-21 to 2023-24. Most prices fall: median -0.18 log, 25.5% rise.

| Tier | n | Median age | Mean log return | Against season mean | Rising |
|---|---|---|---|---|---|
| Strong Value | 814 | 28.4 | -0.128 | +0.053 (0.016 to 0.092) | 26.9% |
| Moderate Value | 1,005 | 27.0 | -0.100 | +0.082 (0.051 to 0.113) | 29.9% |
| Fairly Valued | 2,151 | 26.7 | -0.182 | -0.001 (-0.023 to 0.020) | 25.9% |
| Moderate Overvalued | 708 | 26.9 | -0.237 | -0.056 (-0.092 to -0.022) | 21.0% |
| Sell-High | 1,162 | 26.4 | -0.250 | -0.072 (-0.097 to -0.047) | 22.6% |

- **Real but small.** Gap quintiles are monotone (-0.085 to +0.080), tiers are not: Moderate Value beats Strong Value. Spearman 0.09. About 15% of a gap closes in a year (0.151, 0.122 to 0.180, all controls); the gap adds 1.5 points of R².
- **As a pick list it loses to "buy everyone aged 22 or younger"** by 0.233 log (0.187 to 0.278). It also loses to the largest gaps of a simple age-position-league-minutes regression, by 0.062 (0.023 to 0.100). It beats cheap starters by 0.149.
- **At similar age and price it works.** Against five matched peers: +0.158 (0.122 to 0.195, n = 814 Strong Value players). The peers come only from Fairly Valued, Moderate Overvalued and Sell-High, so **players the model also calls undervalued are left out**, and the peers were about 10% dearer (the players 9% cheaper). Against peers of any tier, as in the app, it is +0.090 (Session 6). Up to 22: +0.257 (n = 84), 23-26: +0.195, 27+: +0.124. Use it to choose *between* similar players, not instead of age.
- By league: Ligue 1 +0.207 and La Liga +0.149 are clear, the other three include zero (Bundesliga -0.022).
- Stale prices do not cause it (4 signals, same result without them). Transfermarkt is a crowd estimate, so this shows the crowd moving towards the model, not profit.
- **Goalkeepers: no usable signal** (464, Spearman -0.01, -0.10 to 0.08). The gap has a positive coefficient only once last year's price change is held fixed (0.314).

**2a. Real fees** (844 paid deals of rated players, 2022-23 to 2024-25; loans carry a fee of 0 and drop out)
- **No simple difference:** median fee / prior price is 0.91 for undervalued and 0.90 for overvalued players (+1.4%, -10.7 to 16.2). With age, position, league and price held fixed the gap has a small effect (0.142, 0.021 to 0.263, p = 0.02).
- **Fair value predicts fees worse than the listed price:** log RMSE 0.836 against 0.710 (difference 0.125, 0.092 to 0.159). The listed price is the last one before the deal; the one from the same date as the fair value scores 0.743, still better. In one regression with the price it still adds a little (0.127, p just under 0.05).

**2b. Winter premium**, fee / price just before the deal, 2022-23 to 2024-25

| Group | Winter / summer deals | Median ratio | Premium | With controls |
|---|---|---|---|---|
| All | 502 / 1,904 | 0.93 / 1.00 | -7% (-17 to 0) | -9% (-19 to 1) |
| Healthy regulars | 110 / 675 | 1.00 / 0.92 | **+9% (0 to 30)** | +16% (3 to 32) |
| Fringe or injured | 191 / 702 | 0.79 / 0.96 | **-18% (-30 to -5)** | -23% (-34 to -10) |

- **The discount for fringe players holds in most checks**: 2018-19 to 2024-25 gives -17% (-25 to -10), shuffled window labels give p = 0.005, and 8 of 10 sensitivity checks exclude zero. The other two are players priced at EUR 5m or more (-10%, -29 to 2) and a two-thirds playing-share threshold (-11%, -23 to 0).
- **The premium for regulars is suggestive only.** Means and the controlled model support it; the median touches zero, and over all seasons it is +3% (-2 to 26). It is `usable = false` in the lookup. The *difference* between the two groups is clear (+50%, 23 to 83).
- Injured or returning players alone: 30 winter deals, -13% (-46 to 12), undecided.
- Fee / fair value shows larger effects (+26% and -41%), but in January the fair value is seven months old and misses the autumn. Prefer fee / price.
- 728 of 2,406 deals have no known playing share (sellers outside the covered leagues). Only completed paid deals are seen: loans, the usual winter exit, are not.
- Regular = 50% of league minutes, major injury = 60+ days within 180 days. These are definitions; other values are in the report.

**3. Heavy football before 21** (663 players with Big 5 minutes in the season they turned 21, 2017-18 to 2021-22, followed for three seasons). Top quartile (about 4,200 to 5,000+ senior minutes) against the rest:

| Next three seasons | Raw | Age, price, position, league held fixed |
|---|---|---|
| Injury days | +14.8 (-5.7 to 35.3) | -7.2 (-30.5 to 16.1) |
| Games missed | +4.3 (1.1 to 7.4) | -0.1 (-3.6 to 3.5) |
| Muscle-injury days | +17.2 (6.4 to 28.1) | +7.5 (-4.3 to 19.3) |
| Any muscle injury, odds ratio | 1.86 (1.30 to 2.67) | 1.01 (0.65 to 1.56) |
| Senior minutes per season | +546 (401 to 691) | +174 (19 to 329) |
| Log price change, 3 years | -0.22 (-0.39 to -0.05) | +0.18 (-0.02 to 0.39) |

- **Not supported.** The raw links disappear once similar players are compared. Muscle-injury days stay positive (+11.7, p = 0.06, when current minutes and past injuries are also held fixed): undecided, one of 11 outcomes.
- **Horizon:** the cohorts are 23 to 28 on 30 June 2025. Burnout at 28-30 cannot be seen. National-team minutes are missing.

**4a. What repeats next season** (Spearman inside season and position, 6,270 pairs, 3,541 for the valuation gap; goalkeepers 554)

| Signal | All | After a change of club |
|---|---|---|
| Open-play xG per 90 | 0.50 | 0.40 |
| Set-piece xG share | 0.39 | 0.32 |
| Goals minus xG | 0.04 | 0.05 |
| Valuation gap | 0.46 | 0.30 |
| GK PSxG+/- per 90 | 0.17 | 0.18 (-0.03 to 0.38) |
| GK launch share | 0.75 | 0.43 |

- Same role label next season: in possession 66% (34% by chance), out of possession 68% (46%), GK passing 66% (34%), GK sweeping 70% (50%).

**4b. Largest misses 2024-25**
- **Six of the ten largest outfield misses are stale prices, not model errors** (Damián Rodríguez, Herzog, Savanier, Le Cardinal, Sacko, Sandro Ramírez). Transfermarkt had not updated them since June 2024. 35 regulars are affected, with a mean error of 0.62 against 0.32. Session 5 should hide or mark prices older than 180 days.
- With fresh prices: arrivals from outside the Big 5 (Grønbaek, Solet, Francés, Mouton), breakouts (Khusanov, Mario Martín), club changes (Casadei, Javi Galán), a long illness (Kirian Rodríguez; illness is not in the injury features) and Zubimendi, where nothing in the data explains the price.
- In euros the model is too low for players already at EUR 100m+ (+0.24 log; Vinícius, Bellingham, Haaland).
- Goalkeepers: breakout lag (Joan García 5.4m against 25m, Suzuki 7.4m against 20m) and ages above 31.
- Tested on all regulars, stale prices, arrivals and small samples do raise the error. Injury absence, age and club change do not. Release clauses for García and Zubimendi are general knowledge and not verified here.

**Blind spots:** wages; contract years and clauses (only a 2026 snapshot exists); tournaments (`intl_tournament_minutes` is empty in every row, so a World Cup effect could not be tested); off-ball positions and sprint speed; loans, free transfers and add-ons.

## Session 5 — Scouting Workbench
*Session 6 changed parts of this: the app now reads a bundle, has no database access and no `localhost` setting.*

Start with `streamlit run app.py`, verify with `python -m src.check_app` (47/47 gates at the time). No table was added or changed: the app opens `football.db` read-only and refuses future prices and snapshot fields, except the 2026 contract date, which is shown as context only. Code: `app.py` and `src/workbench/`. The app listens on `localhost` only (`.streamlit/config.toml`).

**Choices that differ from the plan**
- The app reads `football.db` directly, not a bundle in `outputs/app_data/` as SPEC.md planned.
- The value signal is not the raw gap. It is the player's gap minus the mean gap of five peers (age and price, same season and position). There is no signal for goalkeepers, stale prices or under 900 minutes.
- Twins compare standardized role fits, as requested. This finds a player's own next season among the closest 5% for 47% of outfield players and 28% of goalkeepers (chance 5%). Raw percentiles would reach 72%. The gate thresholds (40% and 20%) were set after seeing these results.

**Does the peer signal hold?** Same 5,840 signals as Session 4, so this is a consistency check and not a fresh test. One-year log growth against the player's own five peers:

| Favoured | Leans value | Neutral | Leans dear | Dear |
|---|---|---|---|---|
| +0.098 | +0.080 | -0.007 | -0.045 | -0.077 |

Spearman 0.14; the highest of the shuffled runs is 0.04.

**Limits**
- **The +0.257 up to age 22 is weaker than it looks.** The interval of the median touches zero, and these players are 0.75 years younger than their peers.
- **Similarity is style, not quality.** Budimir is the closest cheaper twin of Haaland (97 of 100) with a role fit 19 points lower. The tab shows both.
- **The winter discount is one rule for two groups.** Injured players alone are undecided (-13%, -46 to 12), and so are prices of EUR 5m or more (-10%, -29 to 2). The app says so next to the estimate.
- Two goalkeeper regulars also have a stale 2024-25 price, in addition to the 35 outfield players.

## Session 6 — Audit & Publication
A sceptical review before publishing. No table, model or backtest output was changed: `football.db` has the same SHA-256 and the reports are the same files. Verify with `python -m src.check_app` (~45 s, 68/68 gates at the time; 69 since Session 7).

**1. The app quoted a result for a comparison it does not make.** The backtest peers exclude undervalued players; the app's peers do not, and 40% of a Strong Value player's app peers are value-tier themselves. One-year log growth against the app's own peers, 2020-21 to 2023-24:

| Group | n | Extra growth |
|---|---|---|
| Favoured vs peers | 776 | +0.098 (0.061 to 0.136) |
| Favoured, up to age 22 | 80 | +0.072 (-0.068 to 0.217) |
| Strong Value tier | 814 | +0.090 (0.055 to 0.125) |

The app and README now show these beside +0.158 and +0.257. They describe the same seasons as Session 4 and are not a fresh test.

**2. Winter fees used the wrong base price.** The ratios were measured on the last price before the deal, but the app multiplied them by the 30 June price. 2022-23 to 2024-25, winter deals with both prices, medians:

| Group | n | Fee / price before the deal | Price before the deal / June price | Fee / June price | Error with the June price |
|---|---|---|---|---|---|
| Fringe or injured | 184 | 0.77 | 0.83 | 0.65 (0.53 to 0.75) | +21% |
| Healthy regulars | 109 | 1.00 | 1.14 | 1.22 (1.06 to 1.50) | -25% |

The dossier now takes the current price for the winter figure and warns while it holds the June price. The error is that of the app's formula (0.79 and 0.92 times the price). Summer is not affected. The sales in the table are players who were sold, so their price path is not a forecast for others.

**3. Cohorts of the plan that were not evaluated.** SPEC.md planned five comparisons. Two were run. *(State of Session 6. The 2024-25 picks have been tested since, see Session 7.)*

| Picks | +1 year | +2 years |
|---|---|---|
| 2022-23 | June 2024: done | June 2025: **not evaluated** |
| 2023-24 | June 2025: done | June 2026: **not evaluated** |
| 2024-25 | June 2026: **not evaluated** | not planned |

- Session 4 set one information date for prices, fees and injuries: 30 June 2025, the end of the last season with player statistics. That rules out both June 2026 outcomes.
- It does not explain the two-year outcome of 2022-23, which lies inside the cutoff. Only one-year outcomes were programmed. That is an omission, not a finding.
- The data would allow all three (June 2026 prices exist for 1,392 of 1,433 forward-priced 2024-25 regulars; two-year prices for 1,284 and 1,345 players of the earlier seasons). These players were only counted. **No backtest result was computed or examined** for any of the three, so the 2024-25 test is still to be run. Exception: the spot checks in `warehouse_audit.json` (`mv_1y`) list the price one year later for three 2024-25 players, Salah, Haaland and Kane. They check the data join; no model, signal or backtest used them. The backtest does cover 2020-21 and 2021-22, which the plan did not name.

**4. App bundle.** `python -m src.build_app_data` (~20 s) writes `outputs/app_data/`: 4.67 MB, limit 5 MB.
- Values are lossless, except eleven display-only columns (Understat xG and career minutes) in single precision. Columns that only a dossier shows are blank below 900 minutes, because no dossier opens there.
- `check_app` compares every cell with `football.db` through its own query, rebuilds the bundle, and runs the app in a copy without `data/`, without the pipeline modules and with six modelling packages blocked.
- Season frames, 11,937 peer groups and 192 twin searches were identical to the Session 5 version.
- Shared recipes moved to `src/role_recipes.py`, so the app needs five packages. The rest is in `requirements-dev.txt`.

**5. Not settled here.** The licence covers the code only. The bundle republishes derived FBref/Opta, Transfermarkt and Understat data, including injury spells of named players. Credits and the non-commercial note do not replace a check of the providers' terms.

## Session 7 — 2024-25 Picks Against June 2026 Prices
Rebuild with `python -m src.backtest_2024_25` (`--rehearse` runs the same code on 2023-24 and writes nothing), verify with `python -m src.check_backtest_2024_25`. Numbers: `outputs/reports/backtest_2024_25.json`. `football.db` is only read, no model is refitted, and no 2025-26 player statistic is used.

**Rules, committed before the run.** Everything in this part was written before any growth figure of the 2024-25 picks was computed.
- **Signals:** the stored strictly forward rows of 2024-25, 1,433 priced outfield regulars. Their tables still match the hashes taken before Session 4.
- **Outcome:** log growth from the price of 30 June 2025 to the last Transfermarkt price after that day and up to 30 June 2026.
- **Main test:** Strong Value against the five nearest Fairly Valued, Moderate Overvalued or Sell-High players of the same position in age and log price. This is the published +0.158 comparison.
- **Second test, judged only if the main test is confirmed:** players the app marks "Favoured vs peers" against the app's five peers.
- **Verdict:** the 95% player bootstrap interval of the mean. Above zero = confirmed, includes zero = not confirmed, below zero = reversed.
- **Stale starting prices** (over 180 days old on 30 June 2025, 35 players) are left out of both tests. A late correction would look like a gap that closes. The main test is also reported with them.
- **Robustness of the main test:** only later prices of the last 60 days before 30 June; missing later prices counted as -50%; without Salah, Haaland and Kane, whose later price is printed in `warehouse_audit.json`.
- **Descriptive, no verdict:** everything else Session 4 reports (tiers, rank correlation, age bands, leagues, pick lists). Goalkeepers are context only, 18 are below their range.
- The test is run once. A rerun because of an error is written down here.

**Known before the run**
- Only counts and price dates were looked at: 1,392 players have a later price, the newest from 5 June 2026. 93.5% of these prices fall in the last 60 days before 30 June, against 97 to 99.9% in earlier seasons.
- One season is less precise than four. Session 4 split by season:

| Season | Main test | n | Second test | n |
|---|---|---|---|---|
| 2020-21 | +0.090 (0.027 to 0.156) | 203 | +0.073 (0.005 to 0.138) | 193 |
| 2021-22 | +0.241 (0.172 to 0.308) | 254 | +0.140 (0.070 to 0.207) | 239 |
| 2022-23 | +0.155 (0.079 to 0.229) | 220 | +0.095 (0.019 to 0.177) | 212 |
| 2023-24 | +0.112 (0.030 to 0.196) | 137 | +0.061 (-0.023 to 0.146) | 132 |

- An effect of the usual size should show in the main test. The second test would miss a true +0.098 about one time in four.
- The code was rehearsed on 2023-24, where it returns the published figures, and on 2024-25 with random numbers in place of the later prices.

**Results.** Run once, from commit `3cc1483`, 24/24 gates. No rerun was needed.

| Test | Mean, 95% interval | n | Verdict |
|---|---|---|---|
| Main: Strong Value against peers | +0.100 (0.038 to 0.166) | 237 | confirmed |
| Second: Favoured against the app's peers | +0.090 (0.032 to 0.151) | 225 | confirmed |

- **Robustness of the main test:** later prices of the last 60 days +0.137 (0.069 to 0.206, n = 212); missing later prices as -50% +0.102 (0.041 to 0.167); without Salah, Haaland and Kane +0.101 (0.040 to 0.167).
- **The stale-price rule changed nothing.** None of the 35 players got a new price within the year, so they have no outcome either way. They are 35 of the 41 players without one. No Strong Value player is among the 41.
- **Size.** The main test is below the published +0.158 and inside the range of the single seasons (+0.090 to +0.241). The app signal is close to its +0.098. Its five groups fall in the right order: +0.090, +0.084, +0.008, -0.066, -0.103.
- **Balance.** The Strong Value players were 0.05 years older and 14% cheaper than their peers (log -0.145, against -0.09 in Session 4). Part of the main figure may come from that. With price, age, position, league, last year's price change and minutes held fixed, the Strong Value label is worth +0.070 (0.006 to 0.135). Inside season x age x price x position cells it is +0.061 (-0.013 to 0.134), which includes zero.
- **By age:** up to 22 +0.265 (0.002 to 0.522, only 23 players), 23-26 +0.042 (-0.088 to 0.168), 27+ +0.107 (0.044 to 0.168).

**Descriptive, all 1,392 outfield players with a later price.** Median -0.18 log, 25.7% rise.

| Tier | n | Mean log return | Against season mean | Rising |
|---|---|---|---|---|
| Strong Value | 237 | -0.095 | +0.043 (-0.019 to 0.105) | 24.5% |
| Moderate Value | 250 | -0.056 | +0.082 (0.023 to 0.146) | 30.8% |
| Fairly Valued | 481 | -0.150 | -0.013 (-0.055 to 0.031) | 25.2% |
| Moderate Overvalued | 192 | -0.178 | -0.040 (-0.103 to 0.027) | 22.9% |
| Sell-High | 232 | -0.210 | -0.072 (-0.135 to -0.010) | 25.0% |

- Rank correlation of gap and growth 0.10 (0.05 to 0.15). About 18% of a gap closes in the year (0.179, 0.113 to 0.244, all controls). Gap quintiles are monotone, tiers are not: Moderate Value beats Strong Value again.
- **As a pick list it loses again** to everyone aged 22 or younger, by 0.233 (0.146 to 0.322). Against the simple regression the difference is -0.045 (-0.117 to 0.022), undecided. It beats cheap starters by 0.149 (0.071 to 0.223).
- **By league every interval includes zero.** Ligue 1 +0.201, La Liga +0.131, Serie A +0.082, Bundesliga -0.075, Premier League -0.079 (23 to 87 value players each).
- **Goalkeepers:** Spearman -0.03 (-0.21 to 0.15, n = 113). Still no usable signal.
- Four figures equal those of 2020-21 to 2023-24 to three decimals (-0.233, +0.149, +0.082, -0.072). They were recomputed from the database and differ from the fourth or fifth decimal on: a coincidence, not a repeated sample.

**Limits.** One season. Transfermarkt is a crowd estimate, so this shows the crowd moving towards the model, not profit. The newest price is from 5 June 2026, before the World Cup. The two-year outcomes of the 2022-23 and 2023-24 picks are still not evaluated.

## Session 8 — Turkish Interface & Pre-Release Audit
Interface only. No table, model or backtest result was changed. All eight suites together: 387 gates (`check_warehouse` 61, `check_roles` 52, `check_valuation` 44, `check_gk_and_oop` 77, `check_backtest` 40, `check_backtest_2024_25` 24, `check_app` 69, `check_i18n` 20).

**1. English and Turkish.** English is the default; a switch at the top of the page changes the language for one visitor.
- Every text sits in `src/workbench/i18n.py`. Table columns, filter values and reports stay English inside the app, and only their labels are translated. Injury names stay as Transfermarkt writes them.
- `check_i18n` compares the two dictionaries key by key, then draws 16 scenarios in both languages and requires the same elements, the same numbers and no English sentence in the Turkish page.
- The browser sends the *label* of a choice, not its value. After a language change it would send a label the server no longer knows, so the switch writes every choice back in the new language.

**2. Found in the audit before the release, and fixed**
- **The language switch sent visitors back to the first tab.** Streamlit knows an open tab by its label only. The server now follows the open tab and renames it, at the price of one rerun per tab click. `check_i18n` has a gate for it, which fails without the fix.
- Long Turkish role names were cut off in tables: the browser measures the first rows only. These columns now have a set width.
- The switch sat in the sidebar, which is closed on phones. It is now under the title there.
- Season labels of the injury chart were cut off for players with eight seasons.
- The goalkeeper note said the valuation gap had "zero" link to next year's price. It is -0.01 (-0.10 to 0.08), so the app now says "no measurable link".
- The README left out two results of Session 7: the loss to the simple regression is undecided, and every single-league interval includes zero.
- Two reports, `gk_and_oop_audit.json` and `understat_setpiece_audit.json`, held bare `NaN`, which is not valid JSON. The eight values are now `null`; no other value changed.
- `check_backtest_2024_25` printed "Mean of empty slice" warnings. They come from one group, the La Liga goalkeepers with 7 value players: a bootstrap resample without any of them is left out of the interval. That figure is not quoted anywhere, and the check now silences this warning.
