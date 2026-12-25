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
Rebuild with `python -m src.roles_and_conversion`, verify with `python -m src.check_roles` (44/44 gates). The parquet copies and the GMM cache stay in `data/processed/` (git-ignored). Every number below is in `outputs/reports/roles_audit.json` unless marked *exploratory*. `build_warehouse` replaces the whole database, so **rerun this step after any Session 1 rebuild**.

**Leakage design**
- EB priors and team-context slopes applied to season `t` are learned from seasons `<= t`. The gate deletes every season after 2022-23 and gets identical features. A SQLite read log confirms that no valuation or snapshot-position column is read.
- **Exception:** the PCA/GMM role geometry is fitted on all seasons, as specified. For backtests use `role_name_fit_2017_2021`, which is fitted on 2017-21 only.
- Stored conversion probabilities are out-of-fold by player *and* trained only on seasons `<= t`. Cost of the time restriction: log-loss 0.281 vs 0.273.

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
- Regularized logistic regression narrowly beats LightGBM (log-loss 0.273 vs 0.283; macro-F1 0.898 vs 0.895). Stored version: log-loss 0.281, macro-F1 0.896, calibration error 0.005.
- **Position-group EB priors leak the label.** A centre-back with three shots gets exactly the defender prior for SoT%. Using them "improves" log-loss from 0.273 to 0.209. The conversion model therefore uses its own pooled priors.
- `PrgP` and `PrgC` exclude the defensive 40% of the pitch by definition, so these two requested features carry a trace of zone information.
- **Transfermarkt has no wing-back label.** It files wing-backs as Left/Right Midfield. Decision: when FBref lists such a player as a defender first that season, he is `FB`, and so are his wide-midfield starts that season. This relabels 821 player-seasons, 532 of the 765 wide-midfield regulars. Compared with the literal mapping, log-loss improves from 0.335 to 0.281 and FB F1 from 0.835 to 0.913.
- Limits of that rule: it needs an FBref season, so wing-back starts outside the Big 5 still count as `AM_W`. Wide midfielders FBref does not list as defenders first (Philipp Treu, 2024-25) stay `AM_W`; if the model says FB they get `wingback_label_artifact`, not `untapped_candidate` (43 regulars, down from 353).
- Statuses added to the two specified: `limited_exposure` (1-2 starts), `wingback_label_artifact`, `history_unknown`, `macro_pos_unresolved`, `not_flagged`. Line-up history starts in 2016-17, so "0 starts" means none since then.
- Fallback without line-ups is used only where an FBref label is at least 80% pure (`MF`, `MF,FW`). 1,035 player-seasons stay unresolved, one of them a regular.

**Does it predict real switches?** P(future position) of switchers vs players who stayed, same origin, 2017-23 -> t+1. Excluded: 149 changes without a majority position, and 27 relabels where the player keeps the same Left/Right Midfield slot and only FBref's listing order flips (Doherty, Solly March).

| Cohort | n | Median P, switchers / stayers | AUROC (95% CI) | Best alternative right | Naive guess | P >= 0.25 |
|---|---|---|---|---|---|---|
| All genuine switches | 583 | 0.191 / 0.007 | 0.83 (0.82-0.85) | 80% | 63% | 46% |
| Under 20% of starts there in `t` | 262 | 0.067 / 0.006 | 0.75 (0.72-0.78) | 69% | 53% | 28% |
| First time (< 3 career starts there) | 81 | 0.027 / 0.004 | 0.69 (0.62-0.75) | 59% | 63% | 25% |

- **Why first-time AUROC falls from 0.73 (literal mapping) to 0.69 (0.685).** Not because an artifact had inflated the 0.73: back-three/back-four relabels were already excluded from that test. The set of switches changed.
  - On the 56 switches both versions contain, the new labels are slightly *better*: 0.713 -> 0.730.
  - 25 switches become visible that the literal mapping hid inside `AM_W`. 19 are `AM_W -> FB`, typically a winger turned wing-back (Kostić, Ritchie, Dønnum). They score only 0.586.
  - 5 switches that existed only under the literal mapping, which scored 0.892, disappear.
  - So 0.69 is the more honest number: the old labels left out some of the hardest conversions. The cohorts are small and the confidence intervals overlap.
- For first-time moves the ranking signal is real but weak, and naming the destination (59%) is *worse* than always guessing the most common one (63%). Part of the headline AUROC is players who were already part-time in the new position.
- **"Untapped" is a shortlist, not a forecast.** 18 of 255 flags (7.1%) had 3+ starts there next season, vs 1.7% for unflagged players (4.1x lift).
- Named cases, last regular season at the origin position (4 hits, 2 partial, 4 misses, 2 untestable):
  - **Hits:** Saka FB->AM_W 0.49, Valverde DM_CM->FB 0.49, Llorente AM_W->FB 0.42 and DM_CM->AM_W 0.42. Only Valverde had fewer than 3 earlier starts in the new position.
  - **Partial** (no flag, but the right alternative and above 80% of stayers): Joelinton CF->AM_W 0.21, Koundé 0.03.
  - **Misses:** Joelinton CF->DM_CM 0.001, Gvardiol under 0.001, Camavinga 0.02, Valverde DM_CM->AM_W 0.02.
  - **Untestable:** Davies (80 minutes before the switch) and Zinchenko (already a left-back in his first season here).
- Moves into full-back are the weakest common ones: AM_W->FB AUROC 0.77 (median P 0.04, n=45), CB->FB 0.79 (0.08, n=49). A player's numbers show the job he is given, not what he could do elsewhere.
