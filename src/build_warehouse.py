"""Build data/processed/football.db: FBref outfield seasons + Transfermarkt + audited bridge.

Run:  python -m src.build_warehouse

Stages
  1. FBref ingestion      -> fbref_stints, fbref_player_seasons
  2. Transfermarkt tables -> tm_players, tm_valuations, tm_transfers, tm_clubs,
                             tm_competitions, tm_season_workload, tm_season_lineups
  3. Entity resolution    -> fbref_tm_bridge (+ outputs/reports/unmatched_audit.csv)
  4. Master table         -> player_season_master (time-aligned valuations only)
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
FBREF_CSV = ROOT / "data/raw/fbref/Top5_League_Players_2017to2024_dataset.csv"
TM_DIR = ROOT / "data/raw/transfermarkt"
DB_PATH = ROOT / "data/processed/football.db"
AUDIT_CSV = ROOT / "outputs/reports/unmatched_audit.csv"

SNAPSHOT_DATE = "2026-07-06"
FIRST_TM_SEASON = 2016
MAX_ENTRY_STALENESS_DAYS = 540
REGULAR_MIN = 900          # minutes threshold for the audited "regular" cohort
MIN_DIFF_ALERT = 250       # matched regulars above this go to the audit file

LEAGUE_TO_COMP = {
    "ENG-Premier League": "GB1", "ESP-La Liga": "ES1", "GER-Bundesliga": "L1",
    "ITA-Serie A": "IT1", "FRA-Ligue 1": "FR1",
}
BIG5 = list(LEAGUE_TO_COMP.values())
UCL, UEL, UECL, USC = ["CL", "CLQ"], ["EL", "ELQ"], ["UCOL", "ECLQ"], ["USC"]
UEFA = UCL + UEL + UECL + USC
QUALIFYING = ["CLQ", "ELQ", "ECLQ"]
INTL = ["FIWC", "EURO", "COPA", "AFCN", "AFAC"]

LOG: dict[str, object] = {}


def log(key: str, value) -> None:
    """Print a build fact and keep it for the build_log table."""
    LOG[key] = value
    print(f"  - {key}: {value}")


# ---------------------------------------------------------------------------
# Name / column normalisation
# ---------------------------------------------------------------------------
_CHAR_MAP = str.maketrans({
    "ø": "o", "Ø": "o", "ł": "l", "Ł": "l", "đ": "d", "Đ": "d", "ð": "d", "Ð": "d",
    "ß": "ss", "ı": "i", "İ": "i", "æ": "ae", "Æ": "ae", "œ": "oe", "Œ": "oe",
    "þ": "th", "Þ": "th", "ə": "a", "Ə": "a",
    "'": "", "’": "", "‘": "", "`": "", "´": "", "ʼ": "",
})


def norm_name(value) -> str:
    """Accent-free, punctuation-free, lowercase, single-spaced name."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value).translate(_CHAR_MAP))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


# Columns FBref exports without a subtable label (trailing "_"): give them their real one.
_UNLABELLED = {
    "nation_": "nation", "pos_": "pos", "age_": "age", "born_": "born", "90s_": "shooting_90s",
    "1/3_": "passing_final_third", "Ast_": "passing_ast", "CrsPA_": "passing_crs_pa",
    "KP_": "passing_kp", "PPA_": "passing_ppa", "PrgP_": "passing_prgp", "xAG_": "passing_xag",
    "Att_": "pass_types_att", "Clr_": "defense_clr", "Err_": "defense_err",
    "Int_": "defense_int", "Tkl+Int_": "defense_tkl_plus_int",
}


def snake(col: str) -> str:
    """SQL-safe snake_case that keeps the FBref subtable prefix."""
    if col in _UNLABELLED:
        return _UNLABELLED[col]
    s = col.replace("Per 90 Minutes_", "per90_")
    for old, new in [("+/-90", "plus_minus_per90"), ("+/-", "plus_minus"), ("On-Off", "on_off"),
                     ("Take-Ons", "take_ons"), ("np:G-xG", "npg_minus_xg"), ("1/3", "final_third"),
                     ("%", "_pct"), ("/", "_per_"), ("+", "_plus_"), ("-", "_minus_")]:
        s = s.replace(old, new)
    s = re.sub(r"[^0-9a-zA-Z]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_").lower()


# ---------------------------------------------------------------------------
# 1. FBref
# ---------------------------------------------------------------------------
# canonical counting stat -> stint column. Everything here is summed across stints.
COUNTS = {
    "mp": "playing_time_mp", "starts": "playing_time_starts", "min": "playing_time_min",
    "complete_matches": "starts_compl", "subs": "subs_subs", "unused_sub": "subs_unsub",
    "gls": "performance_gls", "ast": "performance_ast", "pk": "performance_pk",
    "pkatt": "performance_pkatt", "crdy": "performance_crdy", "crdr": "performance_crdr",
    "crdy2": "performance_2crdy",
    "xg": "expected_xg", "npxg": "expected_npxg", "xag": "expected_xag", "xa": "expected_xa",
    "prgc": "progression_prgc", "prgp": "progression_prgp", "prgr": "progression_prgr",
    "sh": "standard_sh", "sot": "standard_sot", "fk_shots": "standard_fk",
    "kp": "passing_kp", "passes_final_third": "passing_final_third", "ppa": "passing_ppa",
    "crs_pa": "passing_crs_pa",
    "passes_att": "total_att", "passes_cmp": "total_cmp",
    "short_att": "short_att", "short_cmp": "short_cmp",
    "medium_att": "medium_att", "medium_cmp": "medium_cmp",
    "long_att": "long_att", "long_cmp": "long_cmp",
    "pass_tot_dist": "total_totdist", "pass_prg_dist": "total_prgdist",
    "passes_live": "pass_types_live", "passes_dead": "pass_types_dead",
    "passes_fk": "pass_types_fk", "through_balls": "pass_types_tb", "switches": "pass_types_sw",
    "crosses": "pass_types_crs", "throw_ins": "pass_types_ti", "corners": "pass_types_ck",
    "corners_in": "corner_kicks_in", "corners_out": "corner_kicks_out",
    "corners_straight": "corner_kicks_str",
    "passes_offside": "outcomes_off", "passes_blocked": "outcomes_blocks",
    "sca": "sca_sca", "sca_pass_live": "sca_types_passlive", "sca_pass_dead": "sca_types_passdead",
    "sca_take_on": "sca_types_to", "sca_shot": "sca_types_sh", "sca_fouled": "sca_types_fld",
    "sca_def": "sca_types_def",
    "gca": "gca_gca", "gca_pass_live": "gca_types_passlive", "gca_pass_dead": "gca_types_passdead",
    "gca_take_on": "gca_types_to", "gca_shot": "gca_types_sh", "gca_fouled": "gca_types_fld",
    "gca_def": "gca_types_def",
    "tkl": "tackles_tkl", "tklw": "tackles_tklw", "tkl_def_3rd": "tackles_def_3rd",
    "tkl_mid_3rd": "tackles_mid_3rd", "tkl_att_3rd": "tackles_att_3rd",
    "challenges_att": "challenges_att", "challenges_tkl": "challenges_tkl",
    "challenges_lost": "challenges_lost",
    "blocks": "blocks_blocks", "blocks_sh": "blocks_sh", "blocks_pass": "blocks_pass",
    "int": "defense_int", "clr": "defense_clr", "err": "defense_err",
    "touches": "touches_touches", "touches_def_pen": "touches_def_pen",
    "touches_def_3rd": "touches_def_3rd", "touches_mid_3rd": "touches_mid_3rd",
    "touches_att_3rd": "touches_att_3rd", "touches_att_pen": "touches_att_pen",
    "touches_live": "touches_live",
    "take_ons_att": "take_ons_att", "take_ons_succ": "take_ons_succ", "take_ons_tkld": "take_ons_tkld",
    "carries": "carries_carries", "carries_tot_dist": "carries_totdist",
    "carries_prg_dist": "carries_prgdist", "carries_final_third": "carries_final_third",
    "carries_pen_area": "carries_cpa", "miscontrols": "carries_mis", "dispossessed": "carries_dis",
    "passes_received": "receiving_rec",
    "on_goals_for": "team_success_ong", "on_goals_against": "team_success_onga",
    "on_xg_for": "team_success_xg_onxg", "on_xg_against": "team_success_xg_onxga",
    "aerial_won": "aerial_duels_won", "aerial_lost": "aerial_duels_lost",
    "fls": "performance_fls", "fld": "performance_fld", "offsides": "performance_off",
    "pkwon": "performance_pkwon", "pkcon": "performance_pkcon", "og": "performance_og",
    "recov": "performance_recov",
}
# FBref repeats some stats in several subtables; assert these really are redundant.
REDUNDANT = [
    ("performance_gls", "standard_gls"), ("performance_pk", "standard_pk"),
    ("performance_pkatt", "standard_pkatt"), ("performance_ast", "passing_ast"),
    ("expected_xag", "passing_xag"), ("progression_prgp", "passing_prgp"),
    ("progression_prgc", "carries_prgc"), ("progression_prgr", "receiving_prgr"),
    ("total_att", "pass_types_att"), ("total_cmp", "outcomes_cmp"),
    ("defense_int", "performance_int"), ("tackles_tklw", "performance_tklw"),
    ("pass_types_crs", "performance_crs"), ("playing_time_starts", "starts_starts"),
]
# canonical percentage -> (numerator, denominator), recomputed from summed counts.
PCTS = {
    "cmp_pct": ("passes_cmp", "passes_att"), "short_cmp_pct": ("short_cmp", "short_att"),
    "medium_cmp_pct": ("medium_cmp", "medium_att"), "long_cmp_pct": ("long_cmp", "long_att"),
    "sot_pct": ("sot", "sh"), "tkl_pct": ("challenges_tkl", "challenges_att"),
    "take_ons_succ_pct": ("take_ons_succ", "take_ons_att"),
    "take_ons_tkld_pct": ("take_ons_tkld", "take_ons_att"),
}
PER90 = [
    "gls", "ast", "g_plus_a", "g_minus_pk", "g_plus_a_minus_pk", "xg", "xag", "xa", "npxg",
    "xg_plus_xag", "npxg_plus_xag", "sh", "sot", "kp", "passes_final_third", "ppa", "crs_pa",
    "crosses", "through_balls", "switches", "passes_att", "passes_cmp", "long_att", "long_cmp",
    "prgp", "prgc", "prgr", "sca", "gca", "tkl", "tklw", "int", "tkl_plus_int", "blocks", "clr",
    "err", "recov", "touches", "touches_def_3rd", "touches_mid_3rd", "touches_att_3rd",
    "touches_att_pen", "carries", "carries_final_third", "carries_pen_area", "carries_prg_dist",
    "take_ons_att", "take_ons_succ", "miscontrols", "dispossessed", "passes_received",
    "aerial_won", "aerial_lost", "fls", "fld", "offsides", "plus_minus", "xg_plus_minus",
]


def ratio(num: pd.Series, den: pd.Series, scale: float = 1.0) -> pd.Series:
    return (num / den.where(den > 0) * scale).astype(float)


def build_fbref_stints() -> pd.DataFrame:
    raw = pd.read_csv(FBREF_CSV, sep=";", decimal=",", encoding="utf-8", low_memory=False)
    log("fbref_raw_rows", len(raw))
    log("fbref_raw_columns", raw.shape[1])
    df = raw.rename(columns={c: snake(c) for c in raw.columns}).copy()
    if df.columns.duplicated().any():
        raise ValueError(f"snake_case collisions: {df.columns[df.columns.duplicated()].tolist()}")

    # Upstream merge defect. The 512 Torrasi rows are two variants (256x with the Opta block,
    # 256x with it NULL): keep the most complete row, tie-broken on content, not file order.
    key = ["season", "league", "team", "player"]
    dup = df.duplicated(key, keep=False)
    offenders = df.loc[dup, key].drop_duplicates()
    log("fbref_duplicated_keys", offenders.astype(str).agg("|".join, axis=1).tolist())
    if len(offenders) != 1 or offenders.iloc[0]["player"] != "Emanuele Torrasi":
        raise ValueError("Unexpected duplicate stint keys beyond the known Torrasi defect")
    df["_filled"] = df.notna().sum(axis=1)
    tie_break = [c for c in df.columns if c not in key]
    fixed = (df[dup].drop_duplicates().sort_values(["_filled"] + [c for c in tie_break if c != "_filled"],
                                                 ascending=False, na_position="last").head(1))
    df = pd.concat([df[~dup], fixed]).drop(columns="_filled").sort_values(key, ignore_index=True).copy()
    log("fbref_duplicate_rows_removed", len(raw) - len(df))
    assert not df.duplicated(key).any()

    for a, b in REDUNDANT:
        if not (df[a].fillna(-1) == df[b].fillna(-1)).all():
            raise ValueError(f"{a} and {b} were assumed identical but differ")

    gk = df["pos"].eq("GK")
    log("fbref_gk_rows_excluded", int(gk.sum()))
    df = df[~gk].reset_index(drop=True).copy()
    log("fbref_outfield_stints", len(df))

    df["season_start"] = 2000 + df["season"] // 100
    df["season_label"] = df["season_start"].astype(str) + "-" + (df["season"] % 100).astype(str).str.zfill(2)
    df["comp_id"] = df["league"].map(LEAGUE_TO_COMP)
    df["born"] = df["born"].astype("Int64")
    df["name_norm"] = df["player"].map(norm_name)

    # uid = name | birth year | nation. A missing birth year/nation is filled only when the
    # same normalised name has exactly one known value, otherwise it stays an explicit "na".
    for col in ["born", "nation"]:
        known = df.dropna(subset=[col]).groupby("name_norm")[col].agg(["nunique", "first"])
        unique = known.loc[known["nunique"].eq(1), "first"]
        df[f"_{col}"] = df[col].fillna(df["name_norm"].map(unique).astype(df[col].dtype))
    born = df["_born"].astype("string").fillna("na")
    nation = df["_nation"].astype("string").str.lower().fillna("na")
    df["fbref_player_uid"] = (df["name_norm"].str.replace(" ", "-") + "_" + born + "_" + nation).astype(object)
    df = df.drop(columns=["_born", "_nation"])
    front = ["fbref_player_uid", "season_start", "season_label", "season", "league", "comp_id",
             "team", "player", "name_norm"]
    return df[front + [c for c in df.columns if c not in front]]


def aggregate_player_seasons(stints: pd.DataFrame) -> pd.DataFrame:
    """One row per (uid, season): sum counts, then rebuild every rate from the sums."""
    key = ["fbref_player_uid", "season_start"]
    st = stints.sort_values(key + ["playing_time_min", "playing_time_mp", "team"],
                            ascending=[True, True, False, False, True])
    g = st.groupby(key, sort=True)
    out = g.agg(
        season_label=("season_label", "first"), player=("player", "first"),
        name_norm=("name_norm", "first"), nation=("nation", "first"), born=("born", "first"),
        fbref_age=("age", "min"), primary_club=("team", "first"), primary_league=("league", "first"),
        primary_comp_id=("comp_id", "first"), primary_pos=("pos", "first"), n_clubs=("team", "size"),
    )
    out["multi_club_season"] = (out["n_clubs"] > 1).astype(int)
    out["clubs_played"] = g["team"].agg(", ".join)

    sums = g[list(COUNTS.values())].sum(min_count=1)
    sums.columns = list(COUNTS)
    s = sums.copy()
    s["g_plus_a"] = s["gls"] + s["ast"]
    s["g_minus_pk"] = s["gls"] - s["pk"]
    s["g_plus_a_minus_pk"] = s["g_plus_a"] - s["pk"]
    s["xg_plus_xag"] = s["xg"] + s["xag"]
    s["npxg_plus_xag"] = s["npxg"] + s["xag"]
    s["g_minus_xg"] = s["gls"] - s["xg"]
    s["npg_minus_npxg"] = s["g_minus_pk"] - s["npxg"]
    s["a_minus_xag"] = s["ast"] - s["xag"]
    s["tkl_plus_int"] = s["tkl"] + s["int"]
    s["plus_minus"] = s["on_goals_for"] - s["on_goals_against"]
    s["xg_plus_minus"] = s["on_xg_for"] - s["on_xg_against"]

    r = pd.DataFrame(index=s.index)
    r["nineties"] = s["min"] / 90.0
    for name, (num, den) in PCTS.items():
        r[name] = ratio(s[num], s[den], 100)
    r["aerial_won_pct"] = ratio(s["aerial_won"], s["aerial_won"] + s["aerial_lost"], 100)
    r["g_per_sh"] = ratio(s["g_minus_pk"], s["sh"])
    r["g_per_sot"] = ratio(s["g_minus_pk"], s["sot"])
    r["npxg_per_sh"] = ratio(s["npxg"], s["sh"])
    r["min_per_mp"] = ratio(s["min"], s["mp"])
    for c in PER90:
        r[f"{c}_p90"] = ratio(s[c], r["nineties"])

    # Quantities whose numerator FBref does not publish: exposure-weighted means of the stints.
    def wavg(value: str, weight: str) -> pd.Series:
        ok = st[value].notna() & st[weight].gt(0)
        w = st[weight].where(ok)
        keys = [st[k] for k in key]
        return (st[value] * w).groupby(keys).sum(min_count=1) / w.groupby(keys).sum(min_count=1)

    r["avg_shot_dist"] = wavg("standard_dist", "standard_sh")
    r["min_per_start"] = wavg("starts_mn_per_start", "playing_time_starts")
    r["min_per_sub"] = wavg("subs_mn_per_sub", "subs_subs")
    r["team_ppm_on"] = wavg("team_success_ppm", "playing_time_mp")
    r["on_off_p90"] = wavg("team_success_on_off", "playing_time_min")
    r["xg_on_off_p90"] = wavg("team_success_xg_on_off", "playing_time_min")

    # Share of the primary club's league minutes; team minutes recovered from its busiest player.
    busiest = stints.sort_values("playing_time_min").groupby(["season_start", "team"]).tail(1)
    team_games = (busiest["playing_time_min"] / busiest["playing_time_min_pct"] * 100 / 90).round()
    team_min = pd.Series((team_games * 90).to_numpy(),
                         index=pd.MultiIndex.from_frame(busiest[["season_start", "team"]]))
    idx = pd.MultiIndex.from_arrays([out.index.get_level_values(1), out["primary_club"]])
    r["min_pct"] = 100 * s["min"] / team_min.reindex(idx).to_numpy()

    return pd.concat([out, s, r], axis=1).reset_index()


# ---------------------------------------------------------------------------
# 2. Transfermarkt
# ---------------------------------------------------------------------------
def build_tm_players() -> pd.DataFrame:
    p = pd.read_csv(TM_DIR / "players.csv", low_memory=False)
    p["date_of_birth"] = pd.to_datetime(p["date_of_birth"], errors="coerce").dt.strftime("%Y-%m-%d")
    p["birth_year"] = p["date_of_birth"].str[:4].astype("Int64")
    p["snapshot_contract_expiration_date"] = pd.to_datetime(
        p["contract_expiration_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    implausible = p["height_in_cm"].notna() & ~p["height_in_cm"].between(150, 215)
    log("tm_players_implausible_height_nulled", int(implausible.sum()))
    p.loc[implausible, "height_in_cm"] = np.nan
    p = p.rename(columns={
        "current_club_id": "snapshot_current_club_id", "current_club_name": "snapshot_current_club_name",
        "market_value_in_eur": "snapshot_market_value_eur",
        "highest_market_value_in_eur": "snapshot_highest_market_value_eur",
        "international_caps": "snapshot_international_caps",
        "international_goals": "snapshot_international_goals", "last_season": "snapshot_last_season",
    })
    cols = ["player_id", "name", "first_name", "last_name", "date_of_birth", "birth_year",
            "country_of_birth", "country_of_citizenship", "position", "sub_position", "foot",
            "height_in_cm"] + [c for c in p.columns if c.startswith("snapshot_")]
    return p[cols].sort_values("player_id", ignore_index=True)


def build_tm_valuations() -> pd.DataFrame:
    v = pd.read_csv(TM_DIR / "player_valuations.csv", low_memory=False)
    v["date"] = pd.to_datetime(v["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    bad = v["date"].isna() | ~v["market_value_in_eur"].gt(0)
    log("tm_valuations_dropped_nonpositive_or_undated", int(bad.sum()))
    v = v[~bad].rename(columns={"market_value_in_eur": "market_value_eur", "current_club_id": "club_id",
                                "current_club_name": "club_name",
                                "player_club_domestic_competition_id": "club_comp_id"})
    v = v.drop_duplicates(["player_id", "date"], keep="last")
    # Club *names* are looked up from tm_clubs, not repeated 656k times.
    return v[["player_id", "date", "market_value_eur", "club_id", "club_comp_id"]].sort_values(
        ["player_id", "date"], ignore_index=True)


def build_tm_transfers() -> pd.DataFrame:
    t = pd.read_csv(TM_DIR / "transfers.csv", low_memory=False)
    t["transfer_date"] = pd.to_datetime(t["transfer_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    t["is_future_scheduled"] = (t["transfer_date"] > SNAPSHOT_DATE).astype(int)
    log("tm_transfers_future_scheduled", int(t["is_future_scheduled"].sum()))
    return t.rename(columns={"transfer_fee": "transfer_fee_eur", "market_value_in_eur": "market_value_eur"}
                    ).sort_values(["player_id", "transfer_date"], ignore_index=True)


def build_tm_lookups() -> tuple[pd.DataFrame, pd.DataFrame]:
    c = pd.read_csv(TM_DIR / "clubs.csv")
    snap = ["squad_size", "average_age", "foreigners_number", "national_team_players",
            "stadium_name", "stadium_seats", "last_season"]
    c = c[["club_id", "club_code", "name", "domestic_competition_id"] + snap].rename(
        columns={k: f"snapshot_{k}" for k in snap})
    comps = pd.read_csv(TM_DIR / "competitions.csv").drop(columns=["url"])
    return c, comps


def load_games() -> pd.DataFrame:
    """game_id -> competition and *validated* season_start.

    games.season is right for leagues, UEFA and the COVID-delayed 2019/20 run-in, but wrong for
    several other competitions (World Cup Nov-2022 labelled 2021, Copa 2024 labelled 2025, EFL Cup
    one year early). A label S is kept when the match date falls in [S-07-01, (S+1)-07-31], widened
    to 31 Aug 2020 for COVID-hit 2019/20 and to mid-June for UEFA qualifying rounds. Otherwise the
    season is derived from the date with a 1 July boundary, so a corrected match never lands in a
    season whose 30 June valuation cutoff precedes it.
    """
    g = pd.read_csv(TM_DIR / "games.csv", usecols=["game_id", "competition_id", "season", "date"])
    d = pd.to_datetime(g["date"])
    s = g["season"].astype(int)
    lo = pd.to_datetime(s.astype(str) + np.where(g["competition_id"].isin(QUALIFYING), "-06-15", "-07-01"))
    hi = pd.to_datetime((s + 1).astype(str) + np.where(s.eq(2019), "-08-31", "-07-31"))
    ok = d.between(lo, hi)
    g["season_start"] = np.where(ok, s, d.dt.year - (d.dt.month < 7))
    fixed = g[~ok].groupby("competition_id").size()
    log("tm_games_season_label_corrected", {k: int(v) for k, v in fixed.items()})
    touched = sorted(set(fixed.index) & set(BIG5 + UEFA))
    if touched:
        raise ValueError(f"Season labels for core competitions look wrong: {touched}")
    late = g["season_start"].eq(2019) & g["competition_id"].isin(BIG5) & g["date"].gt("2020-06-30")
    log("big5_2019_20_games_after_june30_2020", int(late.sum()))
    return g[["game_id", "competition_id", "season_start"]]


def build_workload(games: pd.DataFrame, comps: pd.DataFrame, clubs: pd.DataFrame
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (tm_season_workload, big-5 player-season-club stints used as match evidence)."""
    a = pd.read_csv(TM_DIR / "appearances.csv",
                    engine="pyarrow",
                    usecols=["game_id", "player_id", "player_club_id", "goals", "assists", "minutes_played"])
    log("tm_appearances_raw_rows", len(a))
    a = a.merge(games, on="game_id", how="left", validate="many_to_one")
    assert a["season_start"].notna().all()
    a = a[a["season_start"] >= FIRST_TM_SEASON]

    cup = set(comps.loc[comps["type"].eq("domestic_cup") | comps["sub_type"].eq("domestic_super_cup"),
                        "competition_id"])
    catalogued = set(comps["competition_id"])
    other_league = catalogued - cup - set(BIG5) - set(UEFA) - set(INTL)
    cid = a["competition_id"]
    log("tm_uncatalogued_competitions_in_appearances", sorted(set(cid) - catalogued))
    groups = {
        "big5": cid.isin(BIG5), "ucl": cid.isin(UCL), "uel": cid.isin(UEL), "uecl": cid.isin(UECL),
        "uefa_total": cid.isin(UEFA), "domestic_cup": cid.isin(cup),
        "intl_tournament": cid.isin(INTL), "other_league": cid.isin(other_league),
        "uncatalogued": ~cid.isin(catalogued),
    }
    key = ["player_id", "season_start"]
    for name, mask in groups.items():
        a[f"{name}_minutes"] = a["minutes_played"].where(mask, 0)
        a[f"{name}_apps"] = mask.astype(int)
    a["big5_goals"] = a["goals"].where(groups["big5"], 0)
    a["big5_assists"] = a["assists"].where(groups["big5"], 0)
    a["total_official_minutes"] = a["minutes_played"]
    a["total_official_apps"] = 1
    cols = ["big5_minutes", "big5_apps", "big5_goals", "big5_assists",
            "ucl_minutes", "uel_minutes", "uecl_minutes", "uefa_total_minutes", "uefa_total_apps",
            "domestic_cup_minutes", "domestic_cup_apps", "intl_tournament_minutes", "intl_tournament_apps",
            "other_league_minutes", "uncatalogued_minutes", "total_official_minutes", "total_official_apps"]
    w = a.groupby(key)[cols].sum().rename(columns={"uefa_total_apps": "uefa_apps"}).reset_index()

    # appearances.csv has no national-team matches at all for most seasons: unknown, not zero.
    covered = set(a.loc[groups["intl_tournament"], "season_start"].unique().tolist())
    log("intl_tournament_seasons_covered_by_appearances", sorted(int(x) for x in covered))
    intl = ["intl_tournament_minutes", "intl_tournament_apps"]
    w[intl] = w[intl].astype("Int64").where(w["season_start"].isin(covered))

    stints = (a[groups["big5"]].groupby(key + ["competition_id", "player_club_id"])
              .agg(tm_min=("minutes_played", "sum"), tm_gls=("goals", "sum"), tm_apps=("game_id", "size"))
              .reset_index().rename(columns={"player_club_id": "club_id", "competition_id": "comp_id"}))
    prim = (stints.sort_values(key + ["tm_min", "tm_apps", "club_id"], ascending=[True, True, False, False, True])
            .drop_duplicates(key)[key + ["club_id", "comp_id"]]
            .merge(clubs[["club_id", "name"]], on="club_id", how="left")
            .rename(columns={"club_id": "tm_primary_club_id", "name": "tm_primary_club_name",
                             "comp_id": "tm_primary_comp_id"}))
    prim["tm_primary_club_id"] = prim["tm_primary_club_id"].astype("Int64")
    return w.merge(prim, on=key, how="left", validate="one_to_one"), stints


# Coarse labels used by a few cup line-ups; they say nothing about the actual slot.
GENERIC_POSITIONS = {"attack", "defender", "midfield"}


def build_lineups(games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (tm_season_lineups, big-5 player-season-club line-up stints used as match evidence)."""
    games = games[games["season_start"] >= FIRST_TM_SEASON]
    key = ["player_id", "season_start"]
    cols = ["game_id", "player_id", "club_id", "type", "position", "team_captain"]
    lu = pd.read_csv(TM_DIR / "game_lineups.csv", usecols=cols, engine="pyarrow")
    log("tm_lineups_raw_rows", len(lu))
    lu = lu.merge(games, on="game_id", how="inner", validate="many_to_one")
    lu = lu.sort_values("team_captain", ascending=False, kind="stable").drop_duplicates(["game_id", "player_id"])
    start = lu["type"].eq("starting_lineup")
    lu["lineup_starts"] = start.astype(int)
    lu["lineup_subs"] = lu["type"].eq("substitutes").astype(int)
    lu["captain_starts"] = (start & lu["team_captain"].eq(1)).astype(int)
    out = lu.groupby(key)[["lineup_starts", "lineup_subs", "captain_starts"]].sum()
    club_stints = (lu[lu["competition_id"].isin(BIG5)].rename(columns={"competition_id": "comp_id"})
                   .groupby(key + ["comp_id", "club_id"])["lineup_starts"].sum().reset_index())

    ok = start & lu["position"].notna() & ~lu["position"].str.lower().isin(GENERIC_POSITIONS)
    pos = lu[ok].groupby(key + ["position"]).size().rename("n").reset_index()
    pos = pos.sort_values(key + ["n", "position"], ascending=[True, True, False, True])
    g = pos.groupby(key)
    out["primary_lineup_position"] = g["position"].first()
    out["distinct_positions_started"] = g.size()
    out["distinct_positions_started"] = out["distinct_positions_started"].fillna(0).astype(int)
    pos["pair"] = list(zip(pos["position"], pos["n"].astype(int)))
    out["position_counts_json"] = pos.groupby(key)["pair"].agg(lambda s: json.dumps(dict(s.tolist())))
    out["position_counts_json"] = out["position_counts_json"].fillna("{}")
    return out.reset_index(), club_stints


# ---------------------------------------------------------------------------
# 3. Entity resolution
# ---------------------------------------------------------------------------
def learn_club_map(stints: pd.DataFrame, tm_st: pd.DataFrame, tm_names: pd.DataFrame) -> pd.DataFrame:
    """FBref team -> TM club_id by majority vote of unambiguous name+birth-year pairs. No hand list."""
    exact = tm_names[tm_names["variant"].eq(0)]
    left = stints[["season_start", "comp_id", "team", "name_norm", "born"]].dropna()
    right = tm_st.merge(exact[["player_id", "name_norm", "birth_year"]], on="player_id")
    votes = left.merge(right, left_on=["season_start", "comp_id", "name_norm", "born"],
                       right_on=["season_start", "comp_id", "name_norm", "birth_year"])
    v = votes.groupby(["team", "club_id"]).size().rename("votes").reset_index()
    v["share"] = v["votes"] / v.groupby("team")["votes"].transform("sum")
    best = v.sort_values(["team", "votes"], ascending=[True, False]).drop_duplicates("team")
    log("club_map_teams", f"{len(best)}/{stints['team'].nunique()}")
    log("club_map_min_vote_share", round(float(best["share"].min()), 3))
    if len(best) != stints["team"].nunique() or best["club_id"].duplicated().any() or best["share"].min() < 0.6:
        raise ValueError("Club crosswalk is incomplete, ambiguous or not one-to-one")
    return best[["team", "club_id", "votes", "share"]]


def split_same_identity_homonyms(stints: pd.DataFrame, tm_st: pd.DataFrame, tm_names: pd.DataFrame
                                 ) -> pd.DataFrame:
    """Separate different people who share name, birth year AND nation (e.g. the two Vitinhas).

    FBref's export has no player id, so name+year+nation cannot tell them apart. When one uid's
    stints line up with two or more TM players of the same name and birth year at different
    clubs, each stint goes to its own person and the uid gets a "#2", "#3".. suffix in order of
    first appearance.
    """
    ids = tm_names[tm_names["variant"].eq(0)][["player_id", "name_norm", "birth_year"]]
    ids = ids[ids.duplicated(["name_norm", "birth_year"], keep=False)]
    s = stints[["fbref_player_uid", "season_start", "tm_club_id", "team", "name_norm", "born",
                "playing_time_min"]].reset_index()
    m = (s.merge(ids, left_on=["name_norm", "born"], right_on=["name_norm", "birth_year"])
         .merge(tm_st, left_on=["season_start", "tm_club_id", "player_id"],
                right_on=["season_start", "club_id", "player_id"]))
    m["diff"] = (m["playing_time_min"] - m["tm_min"]).abs()
    m = m.sort_values(["index", "diff", "player_id"]).drop_duplicates("index")
    n_people = m.groupby("fbref_player_uid")["player_id"].nunique()
    report = {}
    for uid in n_people[n_people > 1].index:
        rows = m[m["fbref_player_uid"].eq(uid)].sort_values(["season_start", "team"])
        order = {pid: i for i, pid in enumerate(rows["player_id"].drop_duplicates())}
        orphan = s[s["fbref_player_uid"].eq(uid) & ~s["index"].isin(rows["index"])]
        if len(orphan):
            raise ValueError(f"Cannot assign every stint of homonym uid {uid}: {orphan.to_dict('records')}")
        for _, row in rows.iterrows():
            i = order[row["player_id"]]
            if i:
                stints.loc[row["index"], "fbref_player_uid"] = f"{uid}#{i + 1}"
        report[uid] = {str(pid): rows.loc[rows["player_id"].eq(pid), "team"].unique().tolist() for pid in order}
    log("homonym_uids_split", report)
    return stints


def name_similarity(a: list[str], b: list[str]) -> np.ndarray:
    """0-100. Order-insensitive; a full token subset ('gabriel' in 'gabriel magalhaes') caps at 90."""
    def score(scorer, x, y):
        return process.cpdist(x, y, scorer=scorer, workers=-1)
    glued = [x.replace(" ", "") for x in a], [y.replace(" ", "") for y in b]
    return np.maximum.reduce([score(fuzz.ratio, a, b), score(fuzz.token_sort_ratio, a, b),
                              score(fuzz.ratio, *glued), 0.9 * score(fuzz.token_set_ratio, a, b)])


def build_candidates(ps: pd.DataFrame, stints: pd.DataFrame, tm_st: pd.DataFrame, lu_st: pd.DataFrame,
                     tm_names: pd.DataFrame, tm_players: pd.DataFrame) -> pd.DataFrame:
    """Every plausible (uid, tm_player_id) pair with evidence pooled over all of the uid's seasons.

    appearances.csv lacks every row for some player-seasons (Benzema or Modric 2020/21), so big-5
    line-ups act as a second, independent source of club-season presence and start counts.
    """
    presence = pd.concat([tm_st, lu_st])[["player_id", "season_start", "comp_id", "club_id"]].drop_duplicates()
    who = ps.groupby("fbref_player_uid").agg(name_norm=("name_norm", "first"), born=("born", "first"),
                                            n_seasons=("season_start", "nunique"))
    fb = stints[["fbref_player_uid", "season_start", "comp_id"]].drop_duplicates()
    fb = fb.merge(who[["name_norm", "born"]], left_on="fbref_player_uid", right_index=True)
    birth = tm_players.set_index("player_id")["birth_year"]
    pool = presence[["player_id", "season_start", "comp_id"]].drop_duplicates()
    pool["birth_year"] = pool["player_id"].map(birth)
    on = ["season_start", "comp_id"]

    pairs = []
    has_year = fb.dropna(subset=["born"])
    for delta in (-1, 0, 1):  # same league-season, birth year within one
        pairs.append(has_year.assign(birth_year=has_year["born"] + delta).merge(pool, on=on + ["birth_year"]))
    pairs.append(fb[fb["born"].isna()].merge(pool, on=on))
    pairs.append(fb.merge(pool[pool["birth_year"].isna()], on=on))
    pairs.append(fb.merge(pool.merge(tm_names[["player_id", "name_norm"]], on="player_id"),
                          on=on + ["name_norm"]))  # same name in same league-season, any birth year
    fallback = tm_names[["player_id", "name_norm", "birth_year"]]
    glob = who.reset_index().merge(fallback, on="name_norm")  # whole TM universe, exact name only
    pairs.append(glob[(glob["born"] - glob["birth_year"]).abs().le(1).fillna(False).astype(bool)])
    c = (pd.concat([p[["fbref_player_uid", "player_id"]] for p in pairs]).drop_duplicates()
         .merge(who.reset_index(), on="fbref_player_uid"))

    variants = c.merge(tm_names[["player_id", "name_norm"]].rename(columns={"name_norm": "tm_norm"}), on="player_id")
    variants["name_sim"] = name_similarity(variants["name_norm"].tolist(), variants["tm_norm"].tolist())
    variants["exact_name"] = variants["name_norm"].eq(variants["tm_norm"])
    c = c.merge(variants.groupby(["fbref_player_uid", "player_id"])[["name_sim", "exact_name"]].max().reset_index(),
                on=["fbref_player_uid", "player_id"])
    c["birth_diff"] = (c["born"] - c["player_id"].map(birth)).abs()

    pk = ["fbref_player_uid", "player_id"]
    # club evidence: share of the uid's stints where the TM player appeared for that same club
    sc = stints[["fbref_player_uid", "season_start", "tm_club_id"]]
    n_st = sc.groupby("fbref_player_uid").size()
    hit = (c[pk].merge(sc, on="fbref_player_uid")
           .merge(presence[["player_id", "season_start", "club_id"]].drop_duplicates(),
                  left_on=["player_id", "season_start", "tm_club_id"],
                  right_on=["player_id", "season_start", "club_id"]).groupby(pk).size())
    # minutes / goals evidence: season totals, over seasons where the TM player has Big-5 minutes
    tm_ps = tm_st.groupby(["player_id", "season_start"])[["tm_min", "tm_gls"]].sum().reset_index()
    ev = (c[pk].merge(ps[["fbref_player_uid", "season_start", "min", "gls"]], on="fbref_player_uid")
          .merge(tm_ps, on=["player_id", "season_start"]))
    ev["dm"], ev["dg"] = (ev["min"] - ev["tm_min"]).abs(), (ev["gls"] - ev["tm_gls"]).abs()
    ev = ev.groupby(pk).agg(seasons_matched=("dm", "size"), median_min_diff=("dm", "median"),
                            max_min_diff=("dm", "max"), median_gls_diff=("dg", "median"),
                            fb_min=("min", "sum")).reset_index()
    lu_ps = lu_st.groupby(["player_id", "season_start"])["lineup_starts"].sum().reset_index()
    ls = (c[pk].merge(ps[["fbref_player_uid", "season_start", "starts"]], on="fbref_player_uid")
          .merge(lu_ps, on=["player_id", "season_start"]))
    ls["ds"] = (ls["starts"] - ls["lineup_starts"]).abs()
    ls = ls.groupby(pk).agg(lineup_seasons=("ds", "size"), median_start_diff=("ds", "median"),
                            fb_starts=("starts", "sum")).reset_index()
    c = c.merge(ls, on=pk, how="left")
    c["lineup_seasons"] = c["lineup_seasons"].fillna(0).astype(int)
    c = c.merge(ev, on=pk, how="left").merge(hit.rename("club_hits").reset_index(), on=pk, how="left")
    c["club_share"] = c["club_hits"].fillna(0) / c["fbref_player_uid"].map(n_st)
    c["seasons_matched"] = c["seasons_matched"].fillna(0).astype(int)
    # no minutes anywhere for this pair -> fall back to agreement on league starts, slightly discounted
    c["min_score"] = np.exp(-c["median_min_diff"] / 200).fillna(
        0.9 * np.exp(-c["median_start_diff"] / 2)).fillna(0)
    birth_score = c["birth_diff"].map({0: 1.0, 1: 0.6}).fillna(0.3).where(c["birth_diff"].notna(), 0.5).astype(float)
    # Heuristic evidence score in [0,1], comparable across tiers. Not a calibrated probability.
    c["confidence"] = (0.40 * c["name_sim"] / 100 + 0.20 * birth_score
                       + 0.20 * c["club_share"] + 0.20 * c["min_score"]).round(4)
    return c


def resolve_entities(ps: pd.DataFrame, stints: pd.DataFrame, cand: pd.DataFrame,
                     tm_players: pd.DataFrame) -> pd.DataFrame:
    """Waterfall assignment; each tier takes its best evidence first and locks (tm_id, season)."""
    seasons = ps.groupby("fbref_player_uid")["season_start"].agg(set).to_dict()
    owner: dict[tuple[int, int], str] = {}
    chosen: dict[str, dict] = {}
    tm_group = tm_players.set_index("player_id")["position"]
    first_pos = ps.sort_values("min", ascending=False).drop_duplicates("fbref_player_uid") \
        .set_index("fbref_player_uid")["primary_pos"]
    pos_ok = {"DF": {"Defender"}, "MF": {"Midfield"}, "FW": {"Attack"}}
    # every tier below needs one of these three, so dropping the rest changes nothing but speed
    viable = cand["exact_name"] | cand["name_sim"].ge(82) | cand["club_share"].ge(0.5)
    cand = cand[viable & cand["player_id"].map(tm_group).ne("Goalkeeper")].copy()
    cand["pos_match"] = [
        tm_group.get(p) in set().union(*(pos_ok.get(x, set()) for x in str(first_pos.get(u)).split(",")))
        for u, p in zip(cand["fbref_player_uid"], cand["player_id"])]

    bd = cand["birth_diff"]
    year_exact, year_near = bd.eq(0).fillna(False).astype(bool), (bd.le(1) | bd.isna()).fillna(True).astype(bool)
    close = cand["median_min_diff"].le(90) & cand["median_gls_diff"].le(2)
    # Low-minute players agree on minutes by chance, so they need near-identical totals.
    strict_close = cand["median_min_diff"].le(np.minimum(90, 5 + 0.05 * cand["fb_min"].fillna(0))) \
        & cand["median_gls_diff"].le(1)
    in_club = cand["club_share"].ge(0.5)
    in_league = cand["seasons_matched"].gt(0) | cand["lineup_seasons"].gt(0)
    exact, sim = cand["exact_name"], cand["name_sim"]
    # pairs with no TM minutes at all: line-up starts must agree, and bench players need a close name
    lineup_close = cand["median_min_diff"].isna() & cand["median_start_diff"].le(1) \
        & (sim.ge(65) | (cand["fb_starts"].ge(5) & sim.ge(50)))

    tiers = [
        (1, "exact_name+birth_year+league", exact & year_exact & in_league & (cand["club_share"].gt(0) | close)),
        (2, "exact_name+relaxed_birth", exact & year_near & (cand["club_share"].gt(0) | (in_league & close))),
        (3, "fuzzy_name+context", sim.ge(82) & year_near & in_league & (in_club | close) & cand["confidence"].ge(0.75)
         & (cand["median_min_diff"].notna() | lineup_close)),
        (4, "club+birth_year+minutes+partial_name", sim.ge(50) & year_near & in_club & close),
        (4, "club+birth_year+minutes", year_exact & in_club & strict_close & cand["fb_min"].ge(450)),
        (4, "club+birth_year+lineup_starts+partial_name", year_near & in_club & lineup_close),
        (4, "unique_club+birth_year+position", year_exact & in_club & cand["pos_match"]
         & cand["median_min_diff"].le(250) & sim.ge(35)),
        (4, "exact_name+club+minutes(birth_year_conflict)", exact & in_club & strict_close),
    ]
    order = ["confidence", "club_share", "median_min_diff", "fbref_player_uid", "player_id"]
    ambiguous = []
    for tier, method, mask in tiers:
        todo = cand[mask & ~cand["fbref_player_uid"].isin(chosen)]
        todo = todo[[not any((p, s) in owner for s in seasons[u])
                     for u, p in zip(todo["fbref_player_uid"], todo["player_id"])]]
        todo = todo.sort_values(order, ascending=[False, False, True, True, True])
        if tier == 4 and len(todo):  # nickname tier: the winner must be clearly better than the runner-up
            top2 = todo.groupby("fbref_player_uid")["confidence"].nlargest(2)
            gap = top2.groupby(level=0).agg(lambda s: s.iloc[0] - s.iloc[1] if len(s) > 1 else 1.0)
            unclear = gap.index[gap < 0.05]
            ambiguous += [(u, method) for u in unclear]
            todo = todo[~todo["fbref_player_uid"].isin(unclear)]
        for r in todo.itertuples(index=False):
            uid, pid = r.fbref_player_uid, r.player_id
            if uid in chosen or any((pid, s) in owner for s in seasons[uid]):
                continue
            for s in seasons[uid]:
                owner[(pid, s)] = uid
            chosen[uid] = {"tm_player_id": pid, "match_tier": tier, "match_method": method, **r._asdict()}
    log("er_ambiguous_tier4_rejections", len({u for u, _ in ambiguous} - set(chosen)))

    b = pd.DataFrame(chosen.values())
    names = ps.sort_values("season_start").groupby("fbref_player_uid")["player"].last()
    b["fbref_player_name"] = b["fbref_player_uid"].map(names)
    b["tm_player_name"] = b["tm_player_id"].map(tm_players.set_index("player_id")["name"])
    b["birth_diff"] = b["birth_diff"].astype("Int64")
    b = b.rename(columns={"confidence": "match_confidence", "name_sim": "name_similarity",
                          "birth_diff": "birth_year_diff", "club_share": "club_match_share",
                          "n_seasons": "seasons_total"})
    b["name_similarity"] = b["name_similarity"].round(1)
    b["club_match_share"] = b["club_match_share"].round(3)
    return b[["fbref_player_uid", "tm_player_id", "fbref_player_name", "tm_player_name", "match_tier",
              "match_method", "match_confidence", "name_similarity", "birth_year_diff", "club_match_share",
              "seasons_total", "seasons_matched", "lineup_seasons", "median_min_diff", "max_min_diff",
              "median_gls_diff", "median_start_diff"]
             ].sort_values("fbref_player_uid", ignore_index=True)


def write_audit(ps: pd.DataFrame, bridge: pd.DataFrame, cand: pd.DataFrame, workload: pd.DataFrame,
                tm_players: pd.DataFrame) -> pd.DataFrame:
    base = ps[["fbref_player_uid", "player", "season_label", "season_start", "primary_league", "clubs_played",
               "primary_pos", "born", "nation", "mp", "min", "gls"]].merge(
        bridge[["fbref_player_uid", "tm_player_id", "tm_player_name", "match_tier", "match_confidence"]],
        on="fbref_player_uid", how="left").merge(
        workload[["player_id", "season_start", "big5_minutes", "big5_apps", "big5_goals"]],
        left_on=["tm_player_id", "season_start"], right_on=["player_id", "season_start"], how="left"
    ).drop(columns="player_id")
    base["min_diff"] = (base["min"] - base["big5_minutes"]).abs()
    un = base[base["tm_player_id"].isna()].copy()
    un["audit_type"] = np.where(un["min"] >= REGULAR_MIN, "unmatched_900plus", "unmatched_under_900")
    best = cand.sort_values("confidence", ascending=False).drop_duplicates("fbref_player_uid")
    best = best.assign(best_rejected_tm_name=best["player_id"].map(tm_players.set_index("player_id")["name"]))
    un = un.merge(best[["fbref_player_uid", "player_id", "best_rejected_tm_name", "name_sim", "birth_diff",
                        "club_share", "median_min_diff", "confidence"]].rename(
        columns={"player_id": "best_rejected_tm_id", "confidence": "best_rejected_confidence"}),
        on="fbref_player_uid", how="left")
    reg = base["tm_player_id"].notna() & base["min"].ge(REGULAR_MIN)
    gap = base[reg & base["min_diff"].gt(MIN_DIFF_ALERT)].assign(audit_type="matched_minutes_gap_over_250")
    none = base[reg & base["big5_minutes"].isna()].assign(audit_type="matched_but_no_tm_big5_minutes")
    audit = pd.concat([un, none, gap], ignore_index=True)
    audit.insert(0, "audit_type", audit.pop("audit_type"))
    audit = audit.sort_values(["audit_type", "min", "fbref_player_uid"], ascending=[True, False, True])
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(AUDIT_CSV, index=False, encoding="utf-8-sig")
    log("audit_rows", {k: int(v) for k, v in audit["audit_type"].value_counts().sort_index().items()})
    return audit


# ---------------------------------------------------------------------------
# 4. Master table
# ---------------------------------------------------------------------------
def add_valuations(m: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Attach as-of valuations. Cutoff for season t is (t+1)-06-30."""
    v = val[["player_id", "date", "market_value_eur"]].copy()
    v["date"] = pd.to_datetime(v["date"]).astype("datetime64[ns]")
    v["player_id"] = v["player_id"].astype("int64")
    v = v.sort_values("date")
    linked = m.loc[m["tm_player_id"].notna(), ["fbref_player_uid", "season_start", "tm_player_id"]].copy()
    linked["player_id"] = linked["tm_player_id"].astype("int64")

    def asof(offset: int) -> pd.DataFrame:
        q = linked.copy()
        q["cut"] = pd.to_datetime((q["season_start"] + offset).astype(str) + "-06-30").astype("datetime64[ns]")
        r = pd.merge_asof(q.sort_values("cut"), v, left_on="cut", right_on="date", by="player_id")
        r["floor"] = pd.to_datetime((r["season_start"] + offset - 1).astype(str) + "-06-30")
        r["stale_days"] = (r["cut"] - r["date"]).dt.days
        return r.set_index(["fbref_player_uid", "season_start"])

    out = m.set_index(["fbref_player_uid", "season_start"])
    new: dict[str, pd.Series] = {}

    def put(name: str, r: pd.DataFrame, keep: pd.Series) -> None:
        r = r[keep]
        new[f"{name}_eur"] = r["market_value_eur"].astype("Int64").reindex(out.index)
        new[f"{name}_date"] = r["date"].dt.strftime("%Y-%m-%d").reindex(out.index)

    entry, prev, y1, y2 = asof(1), asof(0), asof(2), asof(3)
    fresh = entry["stale_days"].le(MAX_ENTRY_STALENESS_DAYS)
    log("mv_entry_rejected_as_stale_over_540d", int((entry["date"].notna() & ~fresh).sum()))
    put("mv_entry", entry, fresh)
    new["mv_entry_staleness_days"] = entry.loc[fresh, "stale_days"].astype("Int64").reindex(out.index)
    put("mv_prev", prev, prev["date"].notna())
    new["mv_prev_staleness_days"] = prev["stale_days"].astype("Int64").reindex(out.index)
    # strictly after the previous 30 June, on or before the horizon 30 June
    put("target_mv_plus1y", y1, y1["date"] > y1["floor"])
    put("target_mv_plus2y", y2, y2["date"] > y2["floor"])
    return pd.concat([out, pd.DataFrame(new)], axis=1).reset_index()


def build_master(ps, bridge, tm_players, workload, lineups, val) -> pd.DataFrame:
    # Only genuinely time-invariant bio (SPEC guardrail 2). TM position/sub_position are July-2026
    # snapshots, so they stay in tm_players; season-true position comes from the line-ups.
    bio = tm_players[["player_id", "name", "date_of_birth", "height_in_cm", "foot", "country_of_birth"]].rename(
        columns={"player_id": "tm_player_id", "name": "tm_name"})
    m = ps.drop(columns=["name_norm"]).merge(
        bridge[["fbref_player_uid", "tm_player_id", "match_tier", "match_confidence"]],
        on="fbref_player_uid", how="left", validate="many_to_one")
    m["tm_player_id"] = m["tm_player_id"].astype("Int64")
    m = m.merge(bio.astype({"tm_player_id": "Int64"}), on="tm_player_id", how="left", validate="many_to_one")
    for extra in (workload, lineups):
        e = extra.rename(columns={"player_id": "tm_player_id"}).astype({"tm_player_id": "Int64"})
        m = m.merge(e, on=["tm_player_id", "season_start"], how="left", validate="many_to_one")
    m = m.copy()
    # appearances.csv has whole player-seasons missing: workload NULL there means unknown, not zero.
    m["tm_workload_available"] = m["big5_minutes"].notna().astype(int)
    m["tm_min_diff"] = (m["min"] - m["big5_minutes"]).abs()

    m["season_end_cutoff"] = (m["season_start"] + 1).astype(str) + "-06-30"
    cut, dob = pd.to_datetime(m["season_end_cutoff"]), pd.to_datetime(m["date_of_birth"])
    exact_age = (cut - dob).dt.days / 365.25
    # FBref age is completed years on 1 Aug of season_start: +11 months to the cutoff, +0.5 for truncation.
    m["age_june30"] = exact_age.fillna(m["fbref_age"] + 0.5 + 333 / 365.25).round(2)
    m["age_source"] = np.where(exact_age.notna(), "tm_date_of_birth",
                               np.where(m["fbref_age"].notna(), "fbref_age_shifted", None))
    log("age_source_counts", {str(k): int(v) for k, v in m["age_source"].value_counts(dropna=False).items()})
    m = add_valuations(m, val)
    leaked = [c for c in m.columns if c.startswith("snapshot_") or "contract" in c]
    assert not leaked, f"snapshot columns leaked into master: {leaked}"
    return m.sort_values(["season_start", "fbref_player_uid"], ignore_index=True)


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------
INDEXES = """
CREATE UNIQUE INDEX ux_stints ON fbref_stints(fbref_player_uid, season_start, league, team);
CREATE UNIQUE INDEX ux_ps ON fbref_player_seasons(fbref_player_uid, season_start);
CREATE UNIQUE INDEX ux_master ON player_season_master(fbref_player_uid, season_start);
CREATE UNIQUE INDEX ux_master_tm ON player_season_master(tm_player_id, season_start) WHERE tm_player_id IS NOT NULL;
CREATE UNIQUE INDEX ux_bridge ON fbref_tm_bridge(fbref_player_uid);
CREATE INDEX ix_bridge_tm ON fbref_tm_bridge(tm_player_id);
CREATE UNIQUE INDEX ux_players ON tm_players(player_id);
CREATE UNIQUE INDEX ux_val ON tm_valuations(player_id, date);
CREATE INDEX ix_transfers ON tm_transfers(player_id, transfer_date);
CREATE UNIQUE INDEX ux_clubs ON tm_clubs(club_id);
CREATE UNIQUE INDEX ux_comps ON tm_competitions(competition_id);
CREATE UNIQUE INDEX ux_workload ON tm_season_workload(player_id, season_start);
CREATE UNIQUE INDEX ux_lineups ON tm_season_lineups(player_id, season_start);
"""


def write_db(tables: dict[str, pd.DataFrame]) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DB_PATH.with_suffix(".db.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        for name, df in tables.items():
            df.to_sql(name, con, index=False, chunksize=50_000)
            print(f"  - {name}: {len(df):,} rows x {df.shape[1]} cols")
        con.executescript(INDEXES)
        con.execute("ANALYZE")
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()
    os.replace(tmp, DB_PATH)  # the live warehouse is only swapped after a complete build


def main() -> None:
    t0 = time.time()
    print("[1/5] FBref stints")
    stints = build_fbref_stints()

    print("[2/5] Transfermarkt tables")
    players, val, transfers = build_tm_players(), build_tm_valuations(), build_tm_transfers()
    clubs, comps = build_tm_lookups()
    games = load_games()
    workload, tm_st = build_workload(games, comps, clubs)
    lineups, lu_st = build_lineups(games)

    print("[3/5] Entity resolution")
    full = (players["first_name"].fillna("") + " " + players["last_name"].fillna("")).map(norm_name)
    tm_names = pd.concat([
        players[["player_id", "birth_year"]].assign(name_norm=players["name"].map(norm_name), variant=0),
        players[["player_id", "birth_year"]].assign(name_norm=full, variant=1),
    ]).query("name_norm != ''").drop_duplicates(["player_id", "name_norm"])
    club_map = learn_club_map(stints, tm_st, tm_names)
    stints["tm_club_id"] = stints["team"].map(club_map.set_index("team")["club_id"])
    stints = split_same_identity_homonyms(stints, tm_st, tm_names)
    ps = aggregate_player_seasons(stints)
    log("fbref_player_seasons", len(ps))
    log("fbref_players", ps["fbref_player_uid"].nunique())
    cand = build_candidates(ps, stints, tm_st, lu_st, tm_names, players)
    log("er_candidate_pairs", len(cand))
    bridge = resolve_entities(ps, stints, cand, players)
    log("er_matched_players_by_tier", {int(k): int(v) for k, v in
                                       bridge["match_tier"].value_counts().sort_index().items()})
    write_audit(ps, bridge, cand, workload, players)

    print("[4/5] Master table")
    master = build_master(ps, bridge, players, workload, lineups, val)

    print("[5/5] Writing SQLite")
    build_log = pd.DataFrame({"key": list(LOG), "value": [json.dumps(v, ensure_ascii=False) for v in LOG.values()]})
    write_db({
        "fbref_stints": stints.drop(columns=["name_norm"]), "fbref_player_seasons": ps,
        "fbref_tm_bridge": bridge, "fbref_tm_club_map": club_map, "tm_players": players,
        "tm_valuations": val, "tm_transfers": transfers, "tm_clubs": clubs, "tm_competitions": comps,
        "tm_season_workload": workload, "tm_season_lineups": lineups,
        "player_season_master": master, "build_log": build_log,
    })
    print(f"Done: {DB_PATH.relative_to(ROOT)} ({DB_PATH.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
