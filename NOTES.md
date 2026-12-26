# Project Notes & Methodological Log

Running record of empirical findings, edge cases, and limits observed across sessions.

## Session 0 ? Data Freeze & Diagnostic Findings
- Verified `Top5_League_Players_2017to2024_dataset.csv` (`;`-delimited, `,`-decimal): 22,929 raw rows, 178 Opta/FBref columns, 8 full seasons (`1718`?`2425`), 99.9%?100.0% non-null coverage on core expected/progression metrics.
- Spot-checked `2023/24` and `2024/25` stars (Salah, Haaland, Kane) against Transfermarkt `appearances.csv`; minutes and goals match, confirming `2425` is a full completed season.
- Isolated a single upstream duplication defect: `1718` Milan player `Emanuele Torrasi` (1 MP, 6 minutes) appears 512 times; all other 22,417 rows are unique on `(season, league, team, player)`.
- Dropped single-season 2025/26 FBref files lacking Opta advanced tables (`npxG`, `xAG`, `PrgP`, `Touches`, `SCA`) and unused Transfermarkt lookup/event tables (`club_games`, `countries`, `national_teams`, `game_events`). Retained `appearances.csv`, `games.csv`, `competitions.csv`, and `game_lineups.csv` for UEFA/cup workload, captaincy, and match-level position verification.
- Excluded `contract_expiration_date` from historical model features because Transfermarkt `players.csv` stores only a July 2026 snapshot.

## Session 1 — Warehouse & Entity Resolution Audit
Rebuild with `python -m src.build_warehouse` (~25 s), verify with `python -m src.check_warehouse` (28/28 gates pass). Full numbers: `outputs/reports/warehouse_audit.json`; edge cases: `outputs/reports/unmatched_audit.csv`.

**Scope.** 22,929 raw FBref rows − 511 Torrasi duplicates − 1,658 GK rows = 20,760 outfield stints → 19,741 player-seasons (6,638 players, 11,963 player-seasons with >=900 min, "regulars"). `football.db` is 156 MB. The Torrasi rows were two variants (256 with the Opta block, 256 with it NULL); the complete one is kept.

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
Rebuild with `python -m src.valuation_and_age_curves` (~2 min; ~20 s when identical fits are cached in `data/processed/`), verify with `python -m src.check_valuation` (39/39 gates, including the Session 1 and 2 gates). Run it after any Session 1 or 2 rebuild. Figures below are for the model with league-relative features (see the calibration pass). Numbers are in `outputs/reports/valuation_audit.json` unless marked *exploratory*.

**Leakage design**
- Training data comes through a SQLite connection that refuses `target_mv_*`, `snapshot_*`, `tm_transfers`, contract fields and `tm_players.position`. The only raw file read is `games.csv` (results up to 30 June, for league tables and UEFA stage).
- The gate reruns the 2022-23 chain with later seasons deleted and the 2022-23 prices replaced by noise. Fair values do not change.
- **Session 2 role probabilities are not causal** (geometry fitted on all seasons). PCA and GMM are refitted inside each training window here. Cost: none (RMSE 0.436 both ways).
- Player workload stays NULL where appearance data is missing, with a `workload_missing` flag. Club-level UEFA stage covers those rows.
- `big5_seasons_to_date` is capped at 3 because history starts in 2016-17.
- 2017-2019 rows are cross-fitted by player inside 2017-2019 and flagged `crossfit_diagnostic_2017_2019`. They are not forward predictions.

**Accuracy**, forward folds 2020-21 to 2024-25, 7,478 regulars, log EUR

| Model | RMSE | MAE | R² | Spearman | MdAPE |
|---|---|---|---|---|---|
| Baseline (age, position, league, minutes) | 0.883 | 0.721 | 0.448 | 0.650 | 59% |
| Full Ridge | 0.453 | 0.357 | 0.855 | 0.928 | 29% |
| LightGBM L2 | 0.436 | 0.344 | 0.866 | 0.928 | 28% |
| LightGBM P50 | 0.442 | 0.347 | 0.862 | 0.926 | 29% |
| **P50 + drift correction (stored)** | **0.433** | **0.340** | **0.867** | **0.929** | **27%** |
| Market-anchored P50 (diagnostic) | 0.325 | 0.247 | 0.925 | 0.961 | 19% |

- LightGBM is only about 4% better than the Full Ridge. The gain over the baseline comes from the features, not the algorithm.
- **Price inertia:** adding last year's price removes 46% of the remaining squared error. Last year's price alone reaches R² 0.62.
- **Market level.** Without a season term, fair values are 8% too low on average. The model uses a constant-quality price index, extrapolated from past seasons. Using the last known level instead is equally accurate (0.437).
- **COVID.** Dropping 2019-20 makes results worse (0.441 vs 0.436); down-weighting or flagging it changes nothing. It stays in.
- **Training threshold.** `>= 450` and `>= 900` minutes tie (0.435 and 0.436); all minutes gives 0.443. `>= 900` is used. Players under 900 minutes have their own model (RMSE about 0.72) and are not rated.
- **Drift correction.** Uncorrected forward values were about 15% too high for ages 29-32 in every season, and too low for teenagers and the Premier League. Deleting each player's own past rows left the bias unchanged, so it is not memorised price history. Recency weights did not fix it either (these three checks are *exploratory*). The correction learns from the errors of earlier folds only.
- The correction, market level and thresholds were chosen by looking at these same folds, so the accuracy figures are slightly optimistic.
- **Duan smearing** gives a mean of EUR 16.0m against an actual 15.3m (14.7m without smearing). `fair_value_mid_eur` is a median, `fair_value_mean_eur` a mean; signals use the median.

**Intervals.** Raw P20-P80 quantiles cover 52% instead of 60%. Offsets from earlier folds raise that to 65% (59-68% by season; 2022-23 is lowest, with 26% of prices above P80). Coverage by *actual* price is lopsided by construction: 34% of players above EUR 40m are priced over P80. By *predicted* price it is 60-75%.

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
- Value changes are net of the price index. Removing the COVID transitions leaves the peak at 26.5. The curves for 2017-2021 and 2022-2024 correlate at 0.99, and the largest peak shift is 0.5 years.
- Requiring 900 minutes in both seasons still hides players who lost their place. Counting anyone with Big 5 minutes the next season moves the value peak to 25.9, so `expected_val_retention_*` is somewhat optimistic.

**Signals**
- `confidence_score` = 40% EB reliability (touch and pass weights excluded), 40% interval tightness, 20% data completeness. It is cut below 900 minutes and for prices older than 180 days. Median error falls from 0.43 in the lowest band to 0.25 in the highest.
- SHAP values are LightGBM's built-in exact TreeSHAP (`pred_contrib`), the routine `shap.TreeExplainer` calls for LightGBM; the `shap` package is not installed.
- `gca` has no Empirical Bayes version in Session 2, so shot-creating actions stand in for it.

**Limits for later sessions**
- **Fair value means "at this club".** Club and league are the main driver for 42% of `Strong Value` players (this and the next figure are *exploratory*). Gündoğan, Lucas Vázquez and Javi Galán look cheap because the model credits them with an elite club, and a buyer would not acquire that premium. Average bias by club tier is close to zero, so this affects interpretation rather than calibration.
- 67% of `Strong Value` players from 2020-21 on are at ages where value is expected to fall. Session 4 should compare them with controls of the same age and price.
- Winter movers mix two clubs: Khusanov is scored mostly on Lens but priced as a Manchester City player.
- `Sell-High` flags also catch what the data cannot see: agreed transfers (Zubimendi), reputation, leadership (Van Dijk), contracts and injuries.
- **Session 4 must use the `as_of_*` curves** and the stored `expected_val_retention_*` columns. The `2017-2024` and `2022-2024` curves contain prices up to June 2025, which are backtest outcomes. The stability check has already shown their average shape. For 2017-18 no earlier transition exists, so its retention is not causal.

## League-Season Calibration (between Sessions 3 and 4)
Run order after any rebuild: `roles_and_conversion`, `valuation_and_age_curves`, then `python -m src.league_calibration` (~1 min with cached fits, several minutes without), then the checks. Numbers: `outputs/reports/league_calibration_audit.json`.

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

| | A | B | C (stored) | Control |
|---|---|---|---|---|
| RMSE | 0.4337 | 0.4331 | 0.4332 | 0.4331 |
| RMSE, mean of 6 refits | 0.4347 | 0.4339 | 0.4326 | 0.4318 |
| Largest league bias, mean of 6 refits | 0.067 | 0.065 | 0.062 | 0.064 |
| Mean absolute league bias, mean of 6 refits | 0.029 | 0.031 | 0.028 | 0.030 |

- The player bootstrap cannot separate the variants (every RMSE difference CI includes 0). Across refits with other seeds C beat A in all 36 pairings on RMSE and on the largest bias, so it was adopted. The gain is about 0.5%.
- **The accuracy gain is not a league effect.** The control adds the same percentiles computed over all five leagues together and does at least as well. League information only makes the per-league bias slightly smaller.
- The Premier League is still undervalued by 6% and La Liga overvalued by 5%. `Sell-High` therefore remains more common in the Premier League (28% vs 15-19% elsewhere): compare within a league, or control for it in Session 4.
- 14% of regulars changed tier against the previous version (gap correlation 0.99).
