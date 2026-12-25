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
