"""Reading for the workbench: football.db strictly read-only, and the three report files of Sessions 3 and 4.

SQLite itself refuses every write, every target_mv_* column (future prices) and every snapshot_* column. The only exception is
contract(), which reads the July 2026 contract date for display on 2024-25 cards. Nothing computes with it.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pandas as pd

from src import ip_roles as ip
from src import team_possession_oop as tp
from src import valuation_and_age_curves as va

KEY, REG, STALE = va.KEY, va.REGULAR_MIN, va.STALE_DAYS
DB_PATH, REPORT_DIR = va.DB_PATH, va.REPORT_DIR
SEASONS = list(range(tp.LAST, tp.FIRST - 1, -1))
CONTRACT = "snapshot_contract_expiration_date"
REPORTS = {"backtest": "session4_backtest_audit.json", "roles": "tactical_roles_audit.json", "premiums": "transfer_window_premiums.json"}
OOP_FITS = [f"fit_{k}" for k in tp.RECIPES]
OOP_PCTS = sorted({tp._col(k.lstrip("-")) for r in tp.RECIPES.values() for k in r})
GK_FITS = {"ball_playing_fit": "Ball-Playing GK", "balanced_fit": "Goalkeeper (Balanced)", "no_nonsense_fit": "No-Nonsense GK", "sweeper_fit": "Sweeper Keeper", "line_holding_fit": "Line-Holding Keeper"}


def season_label(t: int) -> str:
    return f"{t}-{(t + 1) % 100:02d}"


def refused(column: str | None, contract: bool = False) -> bool:
    c = (column or "").lower()
    return c.startswith("target_mv") or (c.startswith("snapshot_") or "contract" in c) and not (contract and c == CONTRACT)


def connect(contract: bool = False) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    con.set_authorizer(lambda action, a, b, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and refused(b, contract) else sqlite3.SQLITE_OK)
    return con


def query(sql: str, params: tuple = (), contract: bool = False, **k) -> pd.DataFrame:
    with closing(connect(contract)) as con:
        return pd.read_sql(sql, con, params=params, **k)


def report(name: str) -> dict:
    return json.loads((REPORT_DIR / REPORTS[name]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
POSSESSION = " LEFT JOIN team_season_possession p ON p.season_start = m.season_start AND p.league = m.primary_league AND p.team = m.primary_club"
CLUB = "p.team_poss_pct, p.partial_season, p.last_match, p.matches_season"


def outfield(season: int) -> pd.DataFrame:
    """One row per outfield player of the season: roles, fits, percentiles, price, fair value, shots, availability."""
    cols = lambda t, names: ", ".join(f"{t}.{c}" for c in names)
    return query(
        f"SELECT m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.clubs_played, m.n_clubs, m.min, m.age_june30, m.foot, m.height_in_cm,"
        f" m.tm_player_id, m.mv_entry_eur, m.mv_entry_date, m.mv_entry_staleness_days, {CLUB},"
        " r.macro_pos, r.primary_lineup_position, r.ip_group, r.ip_role_status, r.ip_role, r.ip_role_fit, r.ip_role_secondary, r.ip_role_margin, r.ip_role_borderline,"
        f" {cols('r', ip.FITS)}, {cols('r', [ip.pct_col(x) for x in ip.METRICS])},"
        f" o.oop_role, o.oop_role_fit, o.oop_role_margin, {cols('o', OOP_FITS)}, {', '.join(f'o.{c} AS oop_{c}' for c in OOP_PCTS)},"
        " g.role_name AS cluster, g.role_prob AS cluster_prob,"
        " v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur, v.opportunity_gap_log AS gap_log, v.moneyball_tier AS tier, v.confidence_score, v.prediction_type,"
        " u.us_minutes, u.us_npxg, u.us_np_goals, u.us_np_shots, u.us_open_play_xg, u.us_corner_xg, u.us_set_piece_other_xg, u.us_direct_fk_xg, u.us_pen_xg, u.us_open_play_xg_p90,"
        " u.us_set_piece_xg_p90, u.us_set_piece_xg_share, u.us_share_reliability, u.us_headed_xg_p90, u.understat_data_missing, s.set_piece_taker_flag, s.open_play_sca_p90, s.dead_ball_sca_share,"
        " i.inj_days_season, i.inj_days_prev_3y, i.has_injury_record, i.injury_data_missing,"
        " w.senior_min_season, w.senior_min_career, w.pre21_senior_min, w.pre21_window_closed, w.first_season_on_file, w.workload_data_missing"
        " FROM player_season_master m JOIN player_ip_roles r USING (fbref_player_uid, season_start) JOIN player_oop_profile o USING (fbref_player_uid, season_start)"
        " JOIN player_tactical_roles g USING (fbref_player_uid, season_start) JOIN player_understat_shots u USING (fbref_player_uid, season_start)"
        " JOIN player_set_piece_profile s USING (fbref_player_uid, season_start) JOIN player_season_injuries i USING (fbref_player_uid, season_start)"
        " JOIN player_career_workload_asof w USING (fbref_player_uid, season_start) LEFT JOIN player_valuation_oof v USING (fbref_player_uid, season_start)"
        f"{POSSESSION} WHERE m.season_start = ? ORDER BY m.player, m.fbref_player_uid", (season,))


def goalkeepers(season: int) -> pd.DataFrame:
    """The same for goalkeepers. Roles exist from 900 minutes, fair values from 2020-21."""
    t = query(
        f"SELECT m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.n_clubs, m.min, m.age_june30, m.foot, m.height_in_cm, m.tm_player_id,"
        f" m.mv_entry_eur, m.mv_entry_date, m.mv_entry_staleness_days, {CLUB},"
        " r.ball_playing_fit, r.balanced_fit, r.no_nonsense_fit, r.sweeper_fit, r.line_holding_fit, r.in_possession_role AS ip_role, r.out_of_possession_role AS oop_role, r.oop_borderline, r.dual_role,"
        " r.shot_stopping_pct, r.eb_psxg_pm_p90, r.psxg_pm_p90, r.psxg_pm, r.eb_save_pct,"
        " v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur, v.value_gap_log AS gap_log, v.price_position AS tier, v.prediction_type,"
        " i.inj_days_season, i.inj_days_prev_3y, i.has_injury_record, i.injury_data_missing"
        " FROM gk_season_master m LEFT JOIN gk_roles r USING (fbref_player_uid, season_start) LEFT JOIN gk_valuation_oof v USING (fbref_player_uid, season_start)"
        f" LEFT JOIN gk_season_injuries i USING (fbref_player_uid, season_start){POSSESSION} WHERE m.season_start = ? ORDER BY m.player, m.fbref_player_uid", (season,))
    empty = ["fair_value_low_eur", "fair_value_mid_eur", "fair_value_high_eur", "gap_log"]
    t[empty] = t[empty].astype(float)                          # all NULL before 2020-21, which pandas reads as text
    by = {v: k for k, v in GK_FITS.items()}
    fit = lambda role: [r[by[r[role]]] if isinstance(r[role], str) else None for r in t.to_dict("records")]
    return t.assign(macro_pos="GK", ip_group="GK", ip_role_fit=pd.Series(fit("ip_role"), t.index, float), oop_role_fit=pd.Series(fit("oop_role"), t.index, float))


def regular_profiles(kind: str) -> pd.DataFrame:
    """Role inputs of every 900+ minute season, to learn how far a profile usually moves in one year."""
    if kind == "gk":
        return query(f"SELECT fbref_player_uid, season_start, min, {', '.join(GK_FITS)} FROM gk_roles ORDER BY 1, 2").assign(ip_group="GK")
    return query(f"SELECT fbref_player_uid, season_start, r.min, r.ip_group, {', '.join(f'r.{ip.pct_col(x)}' for x in ip.METRICS)}, {', '.join(f'o.{c}' for c in OOP_FITS)}"
                 " FROM player_ip_roles r JOIN player_oop_profile o USING (fbref_player_uid, season_start) WHERE r.min >= ? AND r.ip_group IS NOT NULL ORDER BY 1, 2", (REG,))


def injuries(tm_player_id: float) -> pd.DataFrame:
    return query("SELECT from_date, end_date, end_known, reasons, has_muscle_injury, injury_class, season_start, days_total FROM tm_injuries_clean WHERE player_id = ? ORDER BY from_date DESC",
                 (int(tm_player_id),), parse_dates=["from_date", "end_date"])


def official_minutes(tm_player_id: float, season: int) -> pd.DataFrame:
    """Transfermarkt match minutes per season up to `season`. The file starts in 2016-17."""
    return query("SELECT season_start, total_official_minutes AS minutes FROM tm_season_workload WHERE player_id = ? AND season_start <= ? ORDER BY 1", (int(tm_player_id), season))


def contract(tm_player_id: float) -> str | None:
    t = query(f"SELECT {CONTRACT} AS d FROM tm_players WHERE player_id = ?", (int(tm_player_id),), contract=True)
    return str(t["d"].iloc[0])[:10] if len(t) and pd.notna(t["d"].iloc[0]) else None
