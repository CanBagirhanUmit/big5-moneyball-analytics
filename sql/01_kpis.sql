-- KPI pack for data/processed/football.db. Executed by `python -m src.check_warehouse`.
-- "Regulars" = outfield player-seasons with >= 900 league minutes.

-- name: season_coverage
-- 1. Outfield player counts, multi-club seasons and entity match rates per season.
SELECT season_label,
       COUNT(*)                                                                    AS players,
       SUM(multi_club_season)                                                      AS multi_club,
       ROUND(100.0 * AVG(tm_player_id IS NOT NULL), 2)                             AS match_pct_all,
       SUM(min >= 900)                                                             AS regulars,
       SUM(min >= 900 AND tm_player_id IS NULL)                                    AS regulars_unmatched,
       ROUND(100.0 * AVG(CASE WHEN min >= 900 THEN tm_player_id IS NOT NULL END), 2) AS match_pct_regulars,
       SUM(min >= 900 AND tm_player_id IS NOT NULL AND tm_workload_available = 0)  AS regulars_no_tm_minutes
FROM player_season_master
GROUP BY season_label
ORDER BY season_label;

-- name: league_coverage
-- 2. Coverage and valuation availability per league (regulars only).
SELECT primary_league,
       COUNT(*)                                                  AS regulars,
       ROUND(100.0 * AVG(tm_player_id IS NOT NULL), 2)           AS match_pct,
       ROUND(100.0 * AVG(mv_entry_eur IS NOT NULL), 2)           AS mv_entry_pct,
       ROUND(100.0 * AVG(mv_prev_eur IS NOT NULL), 2)            AS mv_prev_pct,
       ROUND(100.0 * AVG(target_mv_plus1y_eur IS NOT NULL), 2)   AS target_1y_pct,
       -- the +2y horizon of 2024-25 is June 2027, so it is excluded from its own denominator
       ROUND(100.0 * AVG(CASE WHEN season_start <= 2023
                              THEN target_mv_plus2y_eur IS NOT NULL END), 2) AS target_2y_pct_to_2023_24,
       ROUND(AVG(mv_entry_eur) / 1e6, 2)                         AS avg_mv_entry_meur
FROM player_season_master
WHERE min >= 900
GROUP BY primary_league
ORDER BY primary_league;

-- name: match_tier_breakdown
-- 3. Entity resolution by tier, with the median |FBref - TM| minutes gap over player-seasons.
WITH ranked AS (
    SELECT match_tier, tm_min_diff,
           ROW_NUMBER() OVER (PARTITION BY match_tier ORDER BY tm_min_diff) AS rn,
           COUNT(*)     OVER (PARTITION BY match_tier)                      AS n
    FROM player_season_master
    WHERE tm_min_diff IS NOT NULL
), med AS (
    SELECT match_tier, AVG(tm_min_diff) AS median_min_diff
    FROM ranked
    WHERE rn IN ((n + 1) / 2, (n + 2) / 2)
    GROUP BY match_tier
)
SELECT b.match_tier,
       COUNT(*)                                                      AS players,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)            AS pct_of_matched,
       ROUND(AVG(b.match_confidence), 3)                             AS avg_confidence,
       ROUND(MIN(b.match_confidence), 3)                             AS min_confidence,
       ROUND(100.0 * AVG(b.club_match_share >= 0.5), 2)              AS club_agrees_pct,
       med.median_min_diff
FROM fbref_tm_bridge b
LEFT JOIN med ON med.match_tier = b.match_tier
GROUP BY b.match_tier
ORDER BY b.match_tier;

-- name: uefa_workload
-- 4. European workload of regulars by league and season (only rows with TM appearance data).
SELECT primary_league, season_label,
       COUNT(*)                                                                 AS regulars,
       ROUND(100.0 * AVG(uefa_total_minutes > 0), 1)                            AS pct_with_uefa_minutes,
       SUM(ucl_minutes > 0)                                                     AS ucl_players,
       SUM(uel_minutes > 0)                                                     AS uel_players,
       SUM(uecl_minutes > 0)                                                    AS uecl_players,
       ROUND(AVG(CASE WHEN uefa_total_minutes > 0 THEN uefa_total_minutes END)) AS avg_uefa_min_if_any
FROM player_season_master
WHERE min >= 900 AND tm_workload_available = 1
GROUP BY primary_league, season_label
ORDER BY primary_league, season_label;

-- name: positional_versatility
-- 5. Regulars starting in >= 2 and >= 3 distinct line-up positions (all competitions).
SELECT season_label,
       COUNT(*)                                                 AS regulars_with_lineups,
       SUM(distinct_positions_started >= 2)                     AS started_2plus_positions,
       ROUND(100.0 * AVG(distinct_positions_started >= 2), 1)   AS pct_2plus,
       SUM(distinct_positions_started >= 3)                     AS started_3plus_positions,
       ROUND(100.0 * AVG(distinct_positions_started >= 3), 1)   AS pct_3plus,
       SUM(captain_starts > 0)                                  AS players_with_captaincy
FROM player_season_master
WHERE min >= 900 AND lineup_starts IS NOT NULL
GROUP BY season_label
ORDER BY season_label;

-- name: valuation_cutoff_audit
-- 6. Valuation time alignment. Every *_violations column must be zero.
SELECT season_label,
       season_end_cutoff,
       COUNT(mv_entry_date)                                                          AS mv_entry_rows,
       COALESCE(SUM(mv_entry_date > season_end_cutoff), 0)                           AS entry_violations,
       COALESCE(SUM(mv_prev_date > season_start || '-06-30'), 0)                     AS prev_violations,
       COUNT(target_mv_plus1y_date)                                                  AS target_1y_rows,
       COALESCE(SUM(target_mv_plus1y_date <= season_end_cutoff
                 OR target_mv_plus1y_date > (season_start + 2) || '-06-30'), 0)      AS target_1y_violations,
       COUNT(target_mv_plus2y_date)                                                  AS target_2y_rows,
       COALESCE(SUM(target_mv_plus2y_date <= (season_start + 2) || '-06-30'
                 OR target_mv_plus2y_date > (season_start + 3) || '-06-30'), 0)      AS target_2y_violations,
       MAX(mv_entry_staleness_days)                                                  AS max_entry_staleness_days
FROM player_season_master
GROUP BY season_label, season_end_cutoff
ORDER BY season_label;
