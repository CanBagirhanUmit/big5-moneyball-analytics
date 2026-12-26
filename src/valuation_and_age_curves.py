"""Session 3: intrinsic fair value, longitudinal age curves, Moneyball signals.

Run:  python -m src.valuation_and_age_curves      (needs the Session 1 and 2 tables in football.db)
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src import roles_and_conversion as rc

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/football.db"
GAMES_CSV = ROOT / "data/raw/transfermarkt/games.csv"
REPORT_DIR = ROOT / "outputs/reports"
AUDIT_JSON = REPORT_DIR / "valuation_audit.json"
CURVES_CSV = REPORT_DIR / "age_curves.csv"
CACHE = ROOT / "data/processed/valuation_cache.joblib"      # git-ignored; safe to delete

SEED = 42
KEY = ["fbref_player_uid", "season_start"]
MACRO = rc.MACRO
REGULAR_MIN = 900
FORWARD = [2020, 2021, 2022, 2023, 2024]
COVID_SEASON = 2019
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]

AUDIT: dict[str, object] = {}


def say(text: str) -> None:
    print(f"  - {text}", flush=True)


# ---------------------------------------------------------------------------
# 1. Guarded data access
# ---------------------------------------------------------------------------
FORBIDDEN_TM_PLAYERS = {"position", "sub_position"}


def is_forbidden(table: str, column: str) -> bool:
    """Future targets, July-2026 snapshot fields and transfer fees may never be read in this session."""
    c = (column or "").lower()
    return (c.startswith(("target_mv", "snapshot_")) or "contract" in c or "transfer_fee" in c
            or table == "tm_transfers" or (table == "tm_players" and c in FORBIDDEN_TM_PLAYERS))


def guarded_connect(log: set | None = None) -> sqlite3.Connection:
    """Read-only connection on which SQLite itself refuses every forbidden column."""
    con = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)

    def authorizer(action, a, b, *_):
        if action == sqlite3.SQLITE_READ:
            if log is not None:
                log.add((a, b))
            if is_forbidden(a, b):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    con.set_authorizer(authorizer)
    return con


# Everything read from the master table. Valuation columns are the label (mv_entry_eur), its age in days (confidence
# score only) and the input of the market-anchored benchmark (mv_prev_eur); none is in FEATURES below.
MASTER_COLS = KEY + [
    "season_label", "player", "primary_club", "primary_league", "primary_pos", "tm_player_id", "min", "mp", "starts",
    "multi_club_season", "min_pct", "height_in_cm", "foot", "age_june30", "captain_starts",
    "distinct_positions_started", "tm_workload_available", "ucl_minutes", "uel_minutes", "uecl_minutes",
    "domestic_cup_minutes", "mv_entry_eur", "mv_entry_staleness_days", "mv_prev_eur"]
GAME_COLS = ["competition_id", "season", "round", "date", "home_club_id", "away_club_id", "home_club_goals",
             "away_club_goals"]


def load_games() -> pd.DataFrame:
    """Big 5 and UEFA matches of season t played on or before 30 June t+1 (2019-20 is cut there too)."""
    g = pd.read_csv(GAMES_CSV, usecols=GAME_COLS)
    g = g[g["competition_id"].isin(BIG5 + list(UEFA_COMPS)) & g["season"].between(2017, 2024)]
    return g[g["date"] <= (g["season"] + 1).astype(str) + "-06-30"].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Club context of season t
# ---------------------------------------------------------------------------
UEFA_COMPS = {"CL": "ucl", "EL": "uel", "UCOL": "uecl"}


def uefa_stage(rnd: str) -> int:
    r = rnd.lower()
    for key, v in (("final", 6), ("semi", 5), ("quarter", 4), ("16", 3), ("intermediate", 2), ("group", 1)):
        if (r == "final") if key == "final" else (key in r):
            return v
    raise ValueError(f"unmapped UEFA round: {rnd}")


def club_seasons(games: pd.DataFrame) -> pd.DataFrame:
    """League table (points and goal difference per game, final rank) and UEFA stage reached, per club-season."""
    side = lambda a, b: games.rename(columns={f"{a}_club_id": "club_id", f"{a}_club_goals": "gf",
                                              f"{b}_club_goals": "ga"})[
        ["competition_id", "season", "round", "club_id", "gf", "ga"]]
    m = pd.concat([side("home", "away"), side("away", "home")], ignore_index=True)
    m["pts"] = np.select([m["gf"] > m["ga"], m["gf"] == m["ga"]], [3, 1], 0)
    m["gd"] = m["gf"] - m["ga"]
    lg = m[m["competition_id"].isin(BIG5)].groupby(["competition_id", "season", "club_id"]).agg(
        club_ppg=("pts", "mean"), club_gd_pg=("gd", "mean")).reset_index()
    by = lg.groupby(["competition_id", "season"])
    score = lg["club_ppg"] + 1e-3 * lg["club_gd_pg"]
    rank = score.groupby([lg["competition_id"], lg["season"]]).rank(ascending=False, method="min")
    lg["club_rank_pct"] = (rank - 1) / (by["club_id"].transform("size") - 1)       # 0 = champions, 1 = bottom
    u = m[m["competition_id"].isin(UEFA_COMPS)].copy()
    u["stage"] = u["round"].map({r: uefa_stage(r) for r in u["round"].unique()})
    u = u.pivot_table(index=["season", "club_id"], columns="competition_id", values="stage", aggfunc="max",
                      fill_value=0).reindex(columns=list(UEFA_COMPS), fill_value=0)
    u.columns = [f"club_{UEFA_COMPS[c]}_stage" for c in u.columns]
    out = lg.merge(u.reset_index(), on=["season", "club_id"], how="left")
    stages = [f"club_{c}_stage" for c in UEFA_COMPS.values()]
    out[stages] = out[stages].fillna(0)
    return out.rename(columns={"season": "season_start"}).drop(columns="competition_id")


CLUB_COLS = ["club_ppg", "club_gd_pg", "club_rank_pct", "club_ucl_stage", "club_uel_stage", "club_uecl_stage",
             "team_xg_p90", "team_xga_p90"]


def player_club_context(stints: pd.DataFrame, clubs: pd.DataFrame) -> pd.DataFrame:
    """Minute-weighted season-t club context over a player's stints."""
    s = stints.merge(clubs, on=["season_start", "club_id"], how="left", validate="many_to_one")
    if s["club_ppg"].isna().any():
        raise ValueError(f"stints without a league table: {s.loc[s['club_ppg'].isna(), 'team'].unique()}")
    t = s.groupby(["season_start", "league", "team"])[["min", "onxg", "onxga"]].sum()
    team90 = t["min"] / 90 / 10                                 # 10 outfield players on the pitch
    s = s.join(pd.DataFrame({"team_xg_p90": t["onxg"] / 10 / team90, "team_xga_p90": t["onxga"] / 10 / team90}),
               on=["season_start", "league", "team"])
    w = s["min"].clip(lower=1)
    num = s[CLUB_COLS].mul(w, axis=0).assign(_w=w, **{k: s[k] for k in KEY}).groupby(KEY).sum()
    return num[CLUB_COLS].div(num["_w"], axis=0).reset_index()


# ---------------------------------------------------------------------------
# 3. Feature matrix. Every feature belongs to exactly one scouting pillar.
# ---------------------------------------------------------------------------
PERF = {     # EB metric -> pillar; all are centred on the same season's regulars (Opta definitions drift)
    "attacking_output": ["eb_npg_p90", "eb_npxg_p90", "eb_ast_p90", "eb_xag_p90", "eb_sh_p90", "eb_kp_p90",
                         "eb_sca_p90", "adj_sca_p90", "eb_npxg_per_sh", "eb_sot_pct", "eb_att_pen_touch_share",
                         "eb_crosses_p90", "eb_through_balls_p90"],
    "progression_carrying": ["eb_prgp_p90", "adj_prgp_p90", "eb_prgc_p90", "eb_prgr_p90", "adj_touches_p90",
                             "adj_passes_att_p90", "eb_carries_p90", "take_ons_succ_p90", "eb_take_ons_succ_pct",
                             "eb_miscontrols_p90", "eb_dispossessed_p90", "eb_pass_cmp_pct", "eb_short_cmp_pct",
                             "eb_medium_cmp_pct", "eb_long_cmp_pct", "eb_long_share", "eb_switches_p90", "eb_fld_p90"],
    "defensive_duels": ["eb_tkl_plus_int_p90", "adj_tkl_plus_int_p90", "eb_clr_p90", "adj_clr_p90", "eb_blocks_p90",
                        "adj_blocks_p90", "eb_recov_p90", "adj_recov_p90", "eb_aerial_duels_p90",
                        "eb_aerial_won_pct", "eb_challenges_tkl_pct", "eb_att_3rd_tkl_share", "eb_fls_p90"],
}
MOMENTUM = {"attacking_output": ["eb_npxg_p90", "eb_xag_p90", "eb_sca_p90"],
            "progression_carrying": ["eb_prgp_p90", "eb_prgc_p90", "take_ons_succ_p90"],
            "defensive_duels": ["eb_tkl_plus_int_p90", "eb_aerial_won_pct"]}
# Variant C of src/league_calibration.py: the same metrics against the player's own league and season (`_vs_lg`), and
# his percentile among that league's regulars in his position (`_lg_pos_pct`). Both come ready-made from Session 2.
LEAGUE_RELATIVE = {p: [f"{m}{x}" for m in ms for x in ("_vs_lg", "_lg_pos_pct")] for p, ms in {
    "attacking_output": ["eb_npg_p90", "eb_npxg_p90", "eb_xag_p90", "eb_sca_p90"],
    "progression_carrying": ["eb_prgp_p90", "eb_prgc_p90", "eb_pass_cmp_pct"],
    "defensive_duels": ["eb_tkl_plus_int_p90", "eb_recov_p90", "eb_aerial_won_pct"]}.items()}
RELIABILITY = ["w_npxg", "w_xag", "w_sca", "w_prgc", "w_tkl_plus_int", "w_aerial_won_pct"]
LEAGUES = rc.LEAGUES
PERF_CENTRE = "season"         # reference of the PERF block: "season" or "league_season" (see league_calibration)
N_ROLES = 10
ROLE_COLS = [f"role_prob_{i}" for i in range(N_ROLES)]
PILLARS: dict[str, list[str]] = {
    "age_curve": ["age_june30"],
    "attacking_output": PERF["attacking_output"] + [f"d_{m}" for m in MOMENTUM["attacking_output"]],
    "progression_carrying": PERF["progression_carrying"] + [f"d_{m}" for m in MOMENTUM["progression_carrying"]],
    "defensive_duels": PERF["defensive_duels"] + [f"d_{m}" for m in MOMENTUM["defensive_duels"]],
    "tactical_role_versatility": [f"macro_{m}" for m in MACRO] + ROLE_COLS + [
        "distinct_positions_started", "captain_starts", "height_in_cm", "foot_left", "foot_both"],
    "league_club_uefa": [f"league_{x}" for x in LEAGUES] + CLUB_COLS + [
        "team_xg_share", "ctx_touch_log_ratio", "ucl_minutes", "uel_minutes", "uecl_minutes",
        "domestic_cup_minutes", "workload_missing"],
    "minutes_durability": ["nineties", "starts_share", "multi_club_season", "prev_90s", "delta_90s",
                           "prev_other_league_90s", "big5_seasons_to_date", "is_big5_rookie",
                           "has_prev_season_stats"] + RELIABILITY,
}
# Optional blocks: block -> (table, pillar, features). "injury" and "set_piece" come from src/player_history.py and are tested in
# src/history_ablation.py; "understat" comes from src/understat_shots.py and is tested in src/understat_ablation.py.
HISTORY_BLOCKS = {
    "injury": ("player_season_injuries", "minutes_durability", [
        "inj_days_season", "inj_days_prev_2y", "inj_days_prev_3y", "severe_inj_count_prev_3y", "muscle_inj_days_prev_3y",
        "inj_days_season_vs_season_mean", "inj_days_prev_3y_vs_season_mean", "inj_days_prev_3y_pct_in_season", "injury_data_missing"]),
    "set_piece": ("player_set_piece_profile", "attacking_output", [
        "open_play_sca_p90", "dead_ball_sca_share", "ck_p90", "fk_shots_p90"]),
    "understat": ("player_understat_shots", "attacking_output", [
        "us_open_play_xg_p90", "us_set_piece_xg_share", "us_headed_xg_p90", "understat_data_missing"])}
ADOPTED_BLOCKS: tuple[str, ...] = ("injury", "set_piece")


def with_blocks(pillars: dict[str, list[str]], blocks: tuple[str, ...]) -> dict[str, list[str]]:
    return {p: fs + [f for b in blocks if HISTORY_BLOCKS[b][1] == p for f in HISTORY_BLOCKS[b][2]] for p, fs in pillars.items()}


CORE_PILLARS = {p: fs + LEAGUE_RELATIVE.get(p, []) for p, fs in PILLARS.items()}
PILLARS = with_blocks(CORE_PILLARS, ADOPTED_BLOCKS)
FEATURES = [f for fs in PILLARS.values() for f in fs]
ANCHOR = ["log_mv_prev", "mv_prev_missing"]
assert len(FEATURES) == len(set(FEATURES)) and not any("mv" in f or "fee" in f for f in FEATURES)


def load_inputs(con: sqlite3.Connection, blocks: tuple[str, ...] = ADOPTED_BLOCKS) -> dict[str, pd.DataFrame]:
    eb_cols = sorted({c for fs in PERF.values() for c in fs if c != "take_ons_succ_p90"} | set(RELIABILITY)
                     | {c for fs in LEAGUE_RELATIVE.values() for c in fs}
                     | {f"{s[0]}_p90" if s[0][3:] in rc.COUNT_METRICS or s[0].startswith("adj_") else s[0]
                        for s in rc.STYLE.values()} | {"eb_take_ons_att_p90", "team_xg_share", "ctx_touch_log_ratio"})
    q = lambda sql: pd.read_sql(sql, con)
    return {
        "master": q(f"SELECT {', '.join(MASTER_COLS)} FROM player_season_master ORDER BY fbref_player_uid, season_start"),
        "eb": q(f"SELECT {', '.join(KEY + eb_cols)} FROM player_season_features_eb"),
        "roles": q("SELECT fbref_player_uid, season_start, macro_pos, role_id, role_name FROM player_tactical_roles"),
        "stints": q("SELECT fbref_player_uid, season_start, league, team, tm_club_id AS club_id, playing_time_min AS min,"
                    " team_success_xg_onxg AS onxg, team_success_xg_onxga AS onxga FROM fbref_stints"),
        "workload": q("SELECT player_id, season_start, big5_minutes, other_league_minutes FROM tm_season_workload"
                      " WHERE season_start BETWEEN 2016 AND 2024"),
        "games": load_games(),
        **{b: q(f"SELECT {', '.join(KEY + HISTORY_BLOCKS[b][2])} FROM {HISTORY_BLOCKS[b][0]}") for b in blocks},
    }


def assemble(inp: dict[str, pd.DataFrame], how: str | None = None) -> pd.DataFrame:
    """One row per player-season. Uses season t and earlier only; role probabilities are added per fold."""
    d = inp["master"].merge(inp["eb"], on=KEY, validate="one_to_one").merge(inp["roles"], on=KEY, validate="one_to_one")
    d = d.merge(player_club_context(inp["stints"], club_seasons(inp["games"])), on=KEY, validate="one_to_one")
    d = d.merge(rc.league_shares(inp["stints"]), on=KEY, validate="one_to_one")
    for b in HISTORY_BLOCKS:
        if b in inp:
            d = d.merge(inp[b], on=KEY, validate="one_to_one")
    d["nineties"] = d["min"] / 90
    d["starts_share"] = d["starts"] / d["mp"].clip(lower=1)
    d["take_ons_succ_p90"] = d["eb_take_ons_att_p90"] * d["eb_take_ons_succ_pct"]
    d["workload_missing"] = d["tm_workload_available"].ne(1).astype(int)

    # Big 5 history: FBref from 2017-18, Transfermarkt minutes for 2016-17 so that 2017-18 is not all "rookies".
    wl = inp["workload"].rename(columns={"player_id": "tm_player_id"})
    first = wl[(wl["season_start"] == 2016) & wl["big5_minutes"].gt(0)]
    ids = d[["fbref_player_uid", "tm_player_id"]].dropna().drop_duplicates()
    hist = pd.concat([d[KEY + ["min"]], first.merge(ids, on="tm_player_id")[KEY + ["big5_minutes"]].rename(
        columns={"big5_minutes": "min"})]).query("min > 0").sort_values(KEY)
    hist["n"] = hist.groupby("fbref_player_uid").cumcount() + 1
    d = d.merge(hist[KEY + ["n"]], on=KEY, how="left")
    d["big5_seasons_to_date"] = d.pop("n").fillna(1).clip(upper=3)      # capped: history starts in 2016-17
    d["is_big5_rookie"] = d["big5_seasons_to_date"].eq(1).astype(int)
    prev = hist[KEY + ["min"]].assign(season_start=hist["season_start"] + 1).rename(columns={"min": "prev_90s"})
    d = d.merge(prev, on=KEY, how="left", validate="one_to_one")
    d["prev_90s"] = d["prev_90s"].fillna(0) / 90
    d["delta_90s"] = d["nineties"] - d["prev_90s"]
    other = wl.assign(season_start=wl["season_start"] + 1)[["tm_player_id", "season_start", "other_league_minutes"]]
    d = d.merge(other, on=["tm_player_id", "season_start"], how="left", validate="many_to_one")
    d["prev_other_league_90s"] = d.pop("other_league_minutes") / 90      # NaN = no Transfermarkt row that season

    # Same-season centring, then season-on-season momentum.
    perf = [c for fs in PERF.values() for c in fs]
    d[perf] = rc.centre(d[perf], d, how or PERF_CENTRE)
    mom = [c for fs in MOMENTUM.values() for c in fs]
    back = d[KEY + mom].assign(season_start=d["season_start"] + 1).rename(columns={c: f"d_{c}" for c in mom})
    d = d.merge(back, on=KEY, how="left", validate="one_to_one")
    d = d.copy()                                                          # defragment
    for c in mom:
        d[f"d_{c}"] = d[c] - d[f"d_{c}"]
    d["has_prev_season_stats"] = d[f"d_{mom[0]}"].notna().astype(int)

    for m in MACRO:
        d[f"macro_{m}"] = d["macro_pos"].eq(m).astype(int)
    for x in LEAGUES:
        d[f"league_{x}"] = d["primary_league"].eq(x).astype(int)
    d["foot_left"], d["foot_both"] = d["foot"].eq("left").astype(int), d["foot"].eq("both").astype(int)
    d["log_mv_prev"] = np.log(d["mv_prev_eur"].where(d["mv_prev_eur"] > 0))
    d["mv_prev_missing"] = d["log_mv_prev"].isna().astype(int)
    d["y"] = np.log(d["mv_entry_eur"].where(d["mv_entry_eur"] > 0))
    return d.sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Tactical-role probabilities as of season t
# ---------------------------------------------------------------------------
def _cached(key: tuple, arrays: list[np.ndarray], fn):
    import hashlib
    import joblib
    h = hashlib.sha1(repr(key).encode())
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    k, store = h.hexdigest(), joblib.load(CACHE) if CACHE.exists() else {}
    if k not in store or "--no-cache" in sys.argv:
        store[k] = fn()
        joblib.dump(store, CACHE)
    return store[k]


def style_frame(d: pd.DataFrame, eb: pd.DataFrame) -> pd.DataFrame:
    """Session 2's 24 season-centred style features, aligned on d."""
    e = d[KEY].merge(eb, on=KEY, how="left", validate="one_to_one")
    return rc.style_matrix(d, e.rename(columns=lambda c: c.removesuffix("_p90")))


def roles_as_of(d: pd.DataFrame, X: pd.DataFrame, through: int) -> np.ndarray:
    """10 soft role probabilities for every row, geometry fitted on regulars of seasons <= `through` only.

    Session 2 stores roles fitted on all seasons. That is fine for description but would let 2024-25 shape the
    2020-21 features, so scaler, PCA and GMM are refitted here inside each training window.
    """
    fit = (d["min"].ge(REGULAR_MIN) & d["season_start"].le(through)).values
    sc, pca = rc.fit_space(X[fit].values)
    S = pca.transform(sc.transform(X.values))
    gmm = _cached(("gmm", N_ROLES, rc.FINAL_INITS, SEED), [S[fit]],
                  lambda: rc.best_gmms([(S[fit], N_ROLES, "full", SEED, rc.FINAL_INITS)])[0])
    P = gmm.predict_proba(S)
    from scipy.optimize import linear_sum_assignment
    overlap = np.zeros((N_ROLES, N_ROLES))           # names only: line clusters up with the Session 2 ids
    np.add.at(overlap, (d.loc[fit, "role_id"].values, P[fit].argmax(1)), 1)
    _, order = linear_sum_assignment(-overlap)
    return P[:, order]


# ---------------------------------------------------------------------------
# 5. Market level: what a constant-quality player costs, by season
# ---------------------------------------------------------------------------
HEDONIC = ["club_gd_pg", "club_ucl_stage", "nineties", "eb_npxg_p90", "eb_xag_p90", "eb_prgp_p90", "eb_prgc_p90"]


def season_effects(train: pd.DataFrame) -> pd.Series:
    """Hedonic price index: season intercepts of log value given age, position, league, club and output."""
    a, s = train["age_june30"] - 25, train["season_start"]
    D = pd.get_dummies(s).astype(float).iloc[:, 1:]
    Z = np.column_stack([np.ones(len(a)), a, a**2, a**3, train[[f"macro_{m}" for m in MACRO]],
                         train[[f"league_{x}" for x in LEAGUES[1:]]], train[HEDONIC], D]).astype(float)
    beta = np.linalg.lstsq(Z, train["y"].values, rcond=None)[0]
    return pd.Series(np.r_[0.0, beta[len(beta) - D.shape[1]:]], index=sorted(s.unique()))


def market_level(eff: pd.Series, t: int, mode: str = "trend") -> float:
    """Expected index value for season t from seasons before t only."""
    if mode == "none":
        return 0.0
    if mode == "last" or len(eff) < 3:                # two points do not make a trend
        return float(eff.iloc[-1])
    slope, icpt = np.polyfit(eff.index.values.astype(float), eff.values, 1)
    return float(icpt + slope * t)


# ---------------------------------------------------------------------------
# 6. Models
# ---------------------------------------------------------------------------
LGB_BASE = dict(subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=5.0, random_state=SEED, n_jobs=1,
                verbose=-1, deterministic=True, force_row_wise=True)
LGB_GRID = [dict(n_estimators=n, learning_rate=lr, num_leaves=nl, min_child_samples=mc)
            for n, lr, nl, mc in ((400, 0.03, 15, 30), (700, 0.03, 15, 30), (900, 0.03, 7, 30), (700, 0.03, 15, 80),
                                  (600, 0.03, 31, 40))]
RIDGE_ALPHAS = [3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
QUANTILES = {"p20": 0.20, "p50": 0.50, "p80": 0.80}
INNER_FOLDS = 3


def make_lgb(params: dict, objective: str = "regression", **kw):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(objective=objective, **LGB_BASE, **params, **kw)


BASELINE_NUM = ["nineties"]
ONE_HOT = [f"macro_{m}" for m in MACRO] + [f"league_{x}" for x in LEAGUES]


def make_ridge(numeric: list[str]):
    """Spline age, age x macro_pos, one-hots and (imputed + flagged, standardized) numerics; alpha by grouped CV."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
    full = len(numeric) > len(BASELINE_NUM)
    spline = lambda k: SplineTransformer(n_knots=k, degree=3, knots="quantile", extrapolation="linear")
    parts = [("age", make_pipeline(spline(6), StandardScaler()), ["age_june30"]), ("cat", "passthrough", ONE_HOT),
             ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric)]
    if full:
        inter = make_pipeline(FunctionTransformer(_age_by_macro), StandardScaler())
        parts.append(("age_x_macro", inter, ["age_june30"] + [f"macro_{m}" for m in MACRO]))
    return make_pipeline(ColumnTransformer(parts), Ridge())


def _age_by_macro(X) -> np.ndarray:
    A = np.asarray(X, float)
    a = np.clip((A[:, [0]] - 26) / 4, -2.5, 2.5)
    return np.hstack([a * A[:, 1:], a**2 * A[:, 1:]])


def fit_ridge(numeric: list[str], X: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
    from sklearn.model_selection import GridSearchCV, GroupKFold
    g = GridSearchCV(make_ridge(numeric), {"ridge__alpha": RIDGE_ALPHAS}, scoring="neg_root_mean_squared_error",
                     cv=GroupKFold(INNER_FOLDS))
    g.fit(X, y, groups=groups)
    return g.best_estimator_, float(g.best_params_["ridge__alpha"])


def _run(job: dict) -> dict:
    """One model fit in a worker process. Seeds are bagged; SHAP values are averaged with the predictions."""
    from threadpoolctl import threadpool_limits
    warnings.filterwarnings("ignore", message=".*feature names.*")
    X, y, Xte = job["X"], job["y"], job["Xte"]
    if job["kind"] in ("baseline", "full_ridge"):
        numeric = (BASELINE_NUM if job["kind"] == "baseline"
                   else [f for f in FEATURES if f not in ONE_HOT + ["age_june30"]])
        with threadpool_limits(1):
            m, alpha = fit_ridge(numeric, X, y, job["groups"])
            return {"id": job["id"], "pred": m.predict(Xte), "alpha": alpha}
    pred, contrib, seeds = 0.0, 0.0, job.get("seeds", 1)
    for s in range(seeds):
        m = make_lgb(job["params"], job.get("objective", "regression"), **job.get("extra", {}))
        m.set_params(random_state=SEED + s).fit(X, y, sample_weight=job.get("weight"))
        if job.get("contrib"):       # LightGBM's exact TreeSHAP (what shap.TreeExplainer calls for LightGBM)
            contrib = contrib + m.predict(Xte, pred_contrib=True) / seeds
        pred = pred + m.predict(Xte) / seeds
    return {"id": job["id"], "pred": pred, "contrib": contrib if job.get("contrib") else None}


def _job_hash(job: dict) -> str:
    """Content hash of data, settings, fitting code and library versions: a hit is the same fit, never a stale one."""
    import hashlib
    import inspect
    import lightgbm
    import sklearn
    h = hashlib.sha1((inspect.getsource(_run) + inspect.getsource(make_ridge) + inspect.getsource(fit_ridge)
                      + repr((lightgbm.__version__, sklearn.__version__, LGB_BASE, RIDGE_ALPHAS, SEED))).encode())
    for k in sorted(set(job) - {"id"}):
        v = job[k]
        h.update(k.encode())
        if isinstance(v, pd.DataFrame):
            h.update(repr(list(v.columns)).encode() + np.ascontiguousarray(v.values).tobytes())
        elif isinstance(v, np.ndarray):
            h.update("|".join(v).encode() if v.dtype == object else np.ascontiguousarray(v).tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


FIT_CACHE = ROOT / "data/processed/valuation_fits"           # git-ignored; safe to delete


def run_jobs(jobs: list[dict], use_cache: bool = True) -> dict[tuple, dict]:
    """Fit all jobs in parallel. Identical fits from an earlier run are reused unless --no-cache is given."""
    import os
    import joblib
    from joblib import Parallel, delayed
    use_cache &= "--no-cache" not in sys.argv
    done, todo, keys = {}, jobs, {}
    if use_cache:
        FIT_CACHE.mkdir(parents=True, exist_ok=True)
        keys = {j["id"]: FIT_CACHE / f"{_job_hash(j)}.joblib" for j in jobs}
        done = {i: joblib.load(f) | {"id": i} for i, f in keys.items() if f.exists()}
        todo = [j for j in jobs if j["id"] not in done]
    n = max(1, min(12, (os.cpu_count() or 2) - 3))          # leaves cores free for the machine
    for r in Parallel(n, batch_size=1)(delayed(_run)(j) for j in todo):
        done[r["id"]] = r
        if use_cache:
            joblib.dump(r, keys[r["id"]])
    return done


# ---------------------------------------------------------------------------
# 6b. Forward expanding-window valuation
# ---------------------------------------------------------------------------
WARMUP = 2019               # forward fold used only as calibration history for 2020-21; never reported
POPS = {"regular": (REGULAR_MIN, REGULAR_MIN, 10**6), "fringe": (1, 1, REGULAR_MIN)}   # train min, score [lo, hi)
FRINGE_PARAMS = LGB_GRID[3]
SEEDS = {"regular": 3, "fringe": 1}
Q_JOBS = {"p20": ("quantile", {"alpha": 0.20}), "p50": ("quantile", {"alpha": 0.50}),
          "p80": ("quantile", {"alpha": 0.80}), "l2": ("regression", {}), "huber": ("huber", {"alpha": 1.0})}


class Fold:
    """Training and scoring rows of one forward fold. y is net of the hedonic season index."""

    def __init__(self, d: pd.DataFrame, M: pd.DataFrame, t: int, pop: str = "regular", level: str = "trend",
                 train_min: int | None = None):
        lo_train, lo, hi = POPS[pop]
        self.t, self.pop = t, pop
        valued = d["y"].notna()
        past = d["season_start"] < t
        self.tr = d.index[past & valued & d["min"].ge(train_min or lo_train)]
        self.te = d.index[d["season_start"].eq(t) & valued & d["min"].ge(lo) & d["min"].lt(hi)]
        self.eff = season_effects(d[past & valued & d["min"].ge(REGULAR_MIN)])
        self.level = market_level(self.eff, t, level)
        self.season = d.loc[self.tr, "season_start"]
        off = 0.0 if level == "none" else self.season.map(self.eff)
        self.y_raw = d.loc[self.tr, "y"].values
        self.y = (d.loc[self.tr, "y"] - off).values
        self.groups = d.loc[self.tr, "fbref_player_uid"].values
        self.X, self.Xte = M.loc[self.tr], M.loc[self.te]
        self.A = d.loc[self.tr, ANCHOR], d.loc[self.te, ANCHOR]

    def job(self, id_: tuple, **kw) -> dict:
        return {"id": id_, "kind": "lgb", "X": self.X, "y": self.y, "Xte": self.Xte, "groups": self.groups, **kw}

    def anchored(self, id_: tuple, **kw) -> dict:
        """Same model plus log(mv_prev). Trained on nominal log value: last year's price carries the level."""
        return {**self.job(id_, **kw), "X": self.X.join(self.A[0]), "Xte": self.Xte.join(self.A[1]), "y": self.y_raw}


def design(d: pd.DataFrame, roles: np.ndarray, features: list[str] = FEATURES) -> pd.DataFrame:
    return pd.concat([d[[f for f in features if f not in ROLE_COLS]],
                      pd.DataFrame(roles, columns=ROLE_COLS, index=d.index)], axis=1)[features].astype(float)


def inner_split(groups: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(INNER_FOLDS).split(groups, groups=groups))


def tune(folds: dict[int, Fold]) -> tuple[dict[int, dict], dict[int, float], list[dict]]:
    """Grid search on player-grouped CV inside each training window. Also returns Duan's smearing factor."""
    jobs, where = [], {}
    for t, f in folds.items():
        for k, (a, b) in enumerate(inner_split(f.groups)):
            where[t, k] = b
            jobs += [{**f.job((t, g, k), params=p), "X": f.X.iloc[a], "y": f.y[a], "Xte": f.X.iloc[b]}
                     for g, p in enumerate(LGB_GRID)]
    res = run_jobs(jobs)
    best, smear, log = {}, {}, []
    for t, f in folds.items():
        resid = np.zeros((len(LGB_GRID), len(f.y)))
        for g in range(len(LGB_GRID)):
            for k in range(INNER_FOLDS):
                resid[g, where[t, k]] = f.y[where[t, k]] - res[t, g, k]["pred"]
        rmse = np.sqrt((resid**2).mean(1))
        i = int(rmse.argmin())
        best[t], smear[t] = LGB_GRID[i], float(np.exp(resid[i]).mean())
        log.append({"season": t, "chosen": LGB_GRID[i], "inner_rmse": rmse.round(4).tolist(), "smearing": smear[t]})
    return best, smear, log


DRIFT_KNOTS = np.array([19, 22, 25, 28, 31, 34, 37], float)
DRIFT_RIDGE = 100.0


def drift_basis(d: pd.DataFrame, idx: pd.Index) -> np.ndarray:
    """Piecewise-linear age basis (first columns) and league dummies."""
    a = d.loc[idx, "age_june30"].clip(DRIFT_KNOTS[0], DRIFT_KNOTS[-1]).values
    hats = np.column_stack([np.interp(a, DRIFT_KNOTS, e) for e in np.eye(len(DRIFT_KNOTS))])
    return np.hstack([hats, d.loc[idx, [f"league_{x}" for x in LEAGUES]].values.astype(float)])


def drift_correction(d: pd.DataFrame, past: pd.DataFrame, idx: pd.Index) -> pd.DataFrame:
    """Shift of season t learned from the forward errors of earlier seasons only.

    The market keeps moving after the training window: discounts for players over 29 and premiums for teenagers
    grow, Premier League prices outpace the rest. Ridge of past forward residuals on age and league.
    """
    Z, k = drift_basis(d, past.index), len(DRIFT_KNOTS)
    beta = np.linalg.solve(Z.T @ Z + DRIFT_RIDGE * np.eye(Z.shape[1]), Z.T @ (past["y"] - past["p50_raw"]).values)
    B = drift_basis(d, idx)
    age, league = B[:, :k] @ beta[:k], B[:, k:] @ beta[k:]
    age0, league0 = (Z[:, :k] @ beta[:k]).mean(), (Z[:, k:] @ beta[k:]).mean()
    return pd.DataFrame({"base": age0 + league0, "age": age - age0, "league": league - league0}, index=idx)


def apply_drift(o: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    o["drift_correction"] = c.sum(axis=1)
    for q in ("p50", "raw_p20", "raw_p80", "log_mean_eur"):
        o[q] += o["drift_correction"]
    o["shap_base_value"] += c["base"]
    o["shap_age_curve"] += c["age"]
    o["shap_league_club_uefa"] += c["league"]
    return o


def conformal_offsets(past: pd.DataFrame) -> tuple[float, float]:
    """One-sided CQR offsets: 20% of earlier out-of-sample residuals fall outside each adjusted bound."""
    lo = float(np.quantile(past["y"] - past["raw_p20"], 0.20))
    hi = float(np.quantile(past["y"] - past["raw_p80"], 0.80))
    return lo, hi


def apply_offsets(o: pd.DataFrame, lo, hi) -> pd.DataFrame:
    o["p20"] = np.minimum(o["raw_p20"] + lo, o["p50"])
    o["p80"] = np.maximum(o["raw_p80"] + hi, o["p50"])
    return o


def collect(d: pd.DataFrame, idx: pd.Index, level, res: dict, key: tuple, smear,
            pillars: dict[str, list[str]] = PILLARS) -> pd.DataFrame:
    """Predictions of one fold in nominal log EUR. The median is never moved to repair a quantile crossing."""
    get = lambda q: res[(*key, q)]["pred"] + level
    o = pd.DataFrame({"y": d.loc[idx, "y"], "p50": get("p50"), "p50_raw": get("p50"), "l2": get("l2"),
                      "huber": get("huber") if (*key, "huber") in res else np.nan,
                      "anchored": res[(*key, "anchored")]["pred"] if (*key, "anchored") in res else np.nan}, index=idx)
    lo, hi = get("p20"), get("p80")
    o["crossed"] = ((lo > o["p50"]) | (hi < o["p50"])).astype(int)
    o["raw_p20"], o["raw_p80"] = np.minimum(lo, o["p50"]), np.maximum(hi, o["p50"])
    o["log_mean_eur"] = o["l2"] + np.log(smear)
    C = res[(*key, "p50")]["contrib"]
    col = {f: i for i, f in enumerate(f for fs in pillars.values() for f in fs)}
    for p, fs in pillars.items():
        o[f"shap_{p}"] = C[:, [col[f] for f in fs]].sum(1)
    o["shap_base_value"] = C[:, -1] + level
    o["drift_correction"] = 0.0
    return o


def model_jobs(f: Fold, key: tuple, params: dict) -> list[dict]:
    n = SEEDS[f.pop]                          # quantile fits are noisier than mean fits: only they are bagged
    jobs = [f.job((*key, q), params=params, objective=obj, extra=x, seeds=n if obj == "quantile" else 1,
                  contrib=q == "p50")
            for q, (obj, x) in Q_JOBS.items() if q != "huber" or (f.pop == "regular" and f.t in FORWARD)]
    return jobs + [f.anchored((*key, "anchored"), params=params, objective="quantile", extra={"alpha": 0.5}, seeds=n,
                              contrib=True)]


def forward_valuation(d: pd.DataFrame, designs: dict[int, pd.DataFrame],
                      scored: list[int] = FORWARD) -> tuple[pd.DataFrame, dict, dict]:
    """Train on seasons < t, score t. Returns predictions for the scored seasons plus benchmark predictions."""
    seasons = [WARMUP] + scored
    folds = {t: Fold(d, designs[t], t) for t in seasons}
    fringe = {t: Fold(d, designs[t], t, "fringe") for t in seasons}
    best, smear, tune_log = tune(folds)
    AUDIT["tuning"] = tune_log
    jobs = []
    for t in seasons:
        jobs += model_jobs(folds[t], ("regular", t), best[t]) + model_jobs(fringe[t], ("fringe", t), FRINGE_PARAMS)
        if t in scored:
            jobs += [folds[t].job((k, t), kind=k) for k in ("baseline", "full_ridge")]
    res = run_jobs(sorted(jobs, key=lambda j: -len(j["y"]) * j.get("seeds", 1)))
    out, cal_log = [], []
    for pop, fs in (("regular", folds), ("fringe", fringe)):
        hist = []
        for t in seasons:
            o = collect(d, fs[t].te, fs[t].level, res, (pop, t), smear[t])
            if t in scored:
                past = pd.concat(hist)
                c = drift_correction(d, past, o.index)
                apply_drift(o, c)
                lo, hi = conformal_offsets(past)
                apply_offsets(o, lo, hi)
                cal_log.append({"population": pop, "season": t, "offset_p20": lo, "offset_p80": hi,
                                "calibrated_on": [int(h["season"].iloc[0]) for h in hist],
                                "crossing_rate_raw": float(o["crossed"].mean()),
                                "mean_drift_correction": float(o["drift_correction"].mean())})
                out.append(o.assign(population=pop, season=t))
            hist.append(o[["y", "p50_raw", "raw_p20", "raw_p80"]].assign(season=t))
    AUDIT["calibration"] = cal_log
    AUDIT["market_level"] = [{"season": t, "extrapolated_level": f.level, "past_index": f.eff.round(4).to_dict()}
                             for t, f in folds.items()]
    AUDIT["ridge_alpha"] = {k: {t: res[k, t]["alpha"] for t in scored} for k in ("baseline", "full_ridge")}
    bench = {k: pd.concat([pd.Series(res[k, t]["pred"] + folds[t].level, index=folds[t].te) for t in scored])
             for k in ("baseline", "full_ridge")}
    i = len(FEATURES)
    C = np.vstack([np.abs(res["regular", t, "anchored"]["contrib"][:, :-1]) for t in scored])
    AUDIT["anchored_mean_abs_shap_share_of_price_history"] = float(C[:, i:].sum() / C.sum())
    F = np.vstack([np.abs(res["regular", t, "p50"]["contrib"][:, :-1]) for t in scored]).mean(0)
    AUDIT["feature_importance_mean_abs_shap"] = dict(sorted(zip(FEATURES, F.round(4).tolist()), key=lambda x: -x[1])[:25])
    return pd.concat(out), bench, {"folds": folds, "best": best}


def crossfit_diagnostic(d: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    """2017-2019 have no usable past. They get player-grouped cross-fitted scores inside 2017-2019, flagged as such."""
    q = d["season_start"].le(COVID_SEASON) & d["y"].notna()
    fold = pd.Series(rc.player_folds(d["fbref_player_uid"]), index=d.index)
    jobs, meta = [], {}
    for pop, (lo_train, lo, hi) in POPS.items():
        for k in range(rc.N_FOLDS):
            f = Fold.__new__(Fold)
            tr = d.index[q & fold.ne(k) & d["min"].ge(lo_train)]
            f.t, f.pop, f.tr = k, pop, tr
            f.te = d.index[q & fold.eq(k) & d["min"].ge(lo) & d["min"].lt(hi)]
            f.eff = season_effects(d.loc[tr][d.loc[tr, "min"].ge(REGULAR_MIN)])
            f.y_raw = d.loc[tr, "y"].values
            f.y = f.y_raw - d.loc[tr, "season_start"].map(f.eff).values
            f.groups = d.loc[tr, "fbref_player_uid"].values
            f.X, f.Xte, f.A = M.loc[tr], M.loc[f.te], (d.loc[tr, ANCHOR], d.loc[f.te, ANCHOR])
            meta[pop, k] = f
            jobs += [{**j, "seeds": 1} for j in model_jobs(f, (pop, k), FRINGE_PARAMS)]
    res, out = run_jobs(jobs), []
    for pop in POPS:
        o = []
        for k in range(rc.N_FOLDS):
            f = meta[pop, k]
            o.append(collect(d, f.te, d.loc[f.te, "season_start"].map(f.eff).values, res, (pop, k), 1.0))
        o = pd.concat(o)
        o["log_mean_eur"] = o["l2"] + np.log(np.exp(o["y"] - o["l2"]).mean())
        apply_offsets(o, *conformal_offsets(o))
        out.append(o.assign(population=pop, season=d.loc[o.index, "season_start"]))
    return pd.concat(out)


# ---------------------------------------------------------------------------
# 6c. Metrics and ablations
# ---------------------------------------------------------------------------
BRACKETS = [("<=3M", 0, 3e6), ("3-15M", 3e6, 15e6), ("15-40M", 15e6, 40e6), (">40M", 40e6, np.inf)]


def metrics(y: pd.Series, p: pd.Series, lo=None, hi=None) -> dict:
    from scipy.stats import spearmanr
    e = p - y
    r = {"n": int(len(y)), "rmse_log": float(np.sqrt((e**2).mean())), "mae_log": float(e.abs().mean()),
         "r2_log": float(1 - (e**2).sum() / ((y - y.mean()) ** 2).sum()), "spearman": float(spearmanr(y, p).statistic),
         "mdape": float((np.exp(e) - 1).abs().median()), "bias_log": float(e.mean())}
    if lo is not None:
        r |= {"coverage": float(((y >= lo) & (y <= hi)).mean()), "below_p20": float((y < lo).mean()),
              "above_p80": float((y > hi).mean()), "mean_width": float((hi - lo).mean())}
    return r


def bracket(eur: pd.Series) -> pd.Series:
    return pd.cut(eur, [0, 3e6, 15e6, 40e6, np.inf], labels=[b[0] for b in BRACKETS]).astype(str)


def ablations(d: pd.DataFrame, designs: dict, stored_roles: np.ndarray, best: dict) -> dict:
    """Design choices compared on identical regulars, 2020-2024, LightGBM L2 with each fold's tuned parameters."""
    specs = {"chosen: trend level, >=900 min, 2019-20 kept, as-of roles": {},
             "level: none (no season feature)": {"level": "none"}, "level: last observed season": {"level": "last"},
             "covid: drop 2019-20": {"covid": "drop"}, "covid: weight 2019-20 at 0.3": {"covid": "down"},
             "covid: 2019-20 indicator": {"covid": "flag"},
             "train on >=450 min": {"train_min": 450}, "train on all minutes": {"train_min": 1},
             "roles fitted on all seasons (Session 2, not causal)": {"stored": True},
             "without prior other-league minutes": {"drop": ["prev_other_league_90s"]},
             "player-disjoint (own past seasons removed)": {"disjoint": True}}
    M_all, jobs, te = design(d, stored_roles), [], {}
    uid_fold = pd.Series(rc.player_folds(d["fbref_player_uid"]), index=d.index)
    for name, s in specs.items():
        for t in FORWARD:
            f = Fold(d, M_all if s.get("stored") else designs[t], t, level=s.get("level", "trend"),
                     train_min=s.get("train_min"))
            job = f.job((name, t, 0), params=best[t])
            covid = f.season.eq(COVID_SEASON).values
            if s.get("covid") == "drop":
                job |= {"X": f.X[~covid], "y": f.y[~covid]}
            elif s.get("covid") == "down":
                job["weight"] = np.where(covid, 0.3, 1.0)
            elif s.get("covid") == "flag":
                job |= {"X": f.X.assign(covid=covid.astype(int)), "Xte": f.Xte.assign(covid=0)}
            if s.get("drop"):
                job |= {"X": f.X.drop(columns=s["drop"]), "Xte": f.Xte.drop(columns=s["drop"])}
            if s.get("disjoint"):
                for k in range(rc.N_FOLDS):
                    a, b = uid_fold[f.tr].ne(k).values, uid_fold[f.te].eq(k).values
                    jobs.append({**job, "id": (name, t, k), "X": f.X[a], "y": f.y[a], "Xte": f.Xte[b]})
                    te[name, t, k] = (f.te[b], f.level)
            else:
                jobs.append(job)
                te[name, t, 0] = (f.te, f.level)
    res, out = run_jobs(jobs), {}
    pred = {n: pd.concat([pd.Series(res[k]["pred"] + te[k][1], index=te[k][0]) for k in te if k[0] == n]) for n in specs}
    for n, p in pred.items():
        y, s = d.loc[p.index, "y"], d.loc[p.index, "season_start"]
        out[n] = metrics(y, p) | {f"rmse_{t}": metrics(y[s == t], p[s == t])["rmse_log"] for t in FORWARD}
    a, b = pred[list(specs)[0]], pred[list(specs)[-1]].reindex(pred[list(specs)[0]].index)
    y = d.loc[a.index, "y"]
    out["own_history_effect"] = {"gap_sd_chosen": float((a - y).std()), "gap_sd_player_disjoint": float((b - y).std()),
                                 "gap_rank_corr": float((a - y).corr(b - y, method="spearman"))}
    return out


# ---------------------------------------------------------------------------
# 7. On-pitch performance index
# ---------------------------------------------------------------------------
# Position-specific composites of same-season z-scores (sign, metric). Team-adjusted versions where they exist.
# Equal weight per block, equal weight inside a block, so no single family dominates and no price enters.
PERF_BLOCKS: dict[str, list[list[str]]] = {
    "CB": [["adj_tkl_plus_int_p90", "adj_blocks_p90", "eb_challenges_tkl_pct"],
           ["eb_aerial_won_pct", "eb_aerial_duels_p90", "adj_recov_p90"],
           ["adj_prgp_p90", "eb_pass_cmp_pct", "eb_long_cmp_pct", "eb_prgc_p90"]],
    "FB": [["adj_tkl_plus_int_p90", "eb_challenges_tkl_pct", "adj_recov_p90"],
           ["adj_prgp_p90", "eb_prgc_p90", "eb_prgr_p90", "eb_pass_cmp_pct"],
           ["eb_xag_p90", "adj_sca_p90", "take_ons_succ_p90"]],
    "DM_CM": [["adj_tkl_plus_int_p90", "adj_recov_p90", "eb_challenges_tkl_pct"],
              ["adj_prgp_p90", "eb_prgc_p90", "eb_pass_cmp_pct", "take_ons_succ_p90"],
              ["eb_xag_p90", "adj_sca_p90", "eb_npxg_p90"]],
    "AM_W": [["eb_npxg_p90", "eb_npg_p90", "eb_sh_p90"],
             ["eb_xag_p90", "adj_sca_p90", "eb_kp_p90"],
             ["eb_prgc_p90", "eb_prgr_p90", "take_ons_succ_p90", "adj_prgp_p90"]],
    "CF": [["eb_npxg_p90", "eb_npg_p90", "eb_npxg_per_sh"],
           ["eb_xag_p90", "adj_sca_p90", "adj_prgp_p90"],
           ["eb_prgr_p90", "eb_prgc_p90", "take_ons_succ_p90", "eb_aerial_won_pct"]],
}


def performance_index(d: pd.DataFrame) -> pd.Series:
    """Standardized within season x macro_pos over regulars: 0 = average regular in that position that season."""
    out = pd.Series(np.nan, index=d.index)
    reg = d["min"] >= REGULAR_MIN
    for (_, pos), idx in d.groupby(["season_start", "macro_pos"]).groups.items():
        ref = d.loc[idx][reg.loc[idx]]
        z = lambda cols: (d.loc[idx, cols] - ref[cols].mean()) / ref[cols].std()
        blocks = [z(b).mean(axis=1) for b in PERF_BLOCKS[pos]]
        s = sum(b / b[reg.loc[idx]].std() for b in blocks)
        out.loc[idx] = (s - s[reg.loc[idx]].mean()) / s[reg.loc[idx]].std()
    return out


def market_weighted_index(d: pd.DataFrame, through: int = 2024) -> pd.Series:
    """Alternative: the value model's performance part with age, league, club and minutes held fixed.

    Weights are what the market pays per position, so it cannot be used to compare performance with price.
    """
    from sklearn.linear_model import RidgeCV
    out = pd.Series(np.nan, index=d.index)
    perf = [c for fs in PERF.values() for c in fs]
    eff = season_effects(d[d["min"].ge(REGULAR_MIN) & d["y"].notna() & d["season_start"].le(through)])
    for pos in MACRO:
        q = d["macro_pos"].eq(pos)
        fit = d[q & d["min"].ge(REGULAR_MIN) & d["y"].notna() & d["season_start"].le(through)]
        a = (fit["age_june30"] - 25) / 4
        ctrl = np.column_stack([a, a**2, a**3, fit[[f"league_{x}" for x in LEAGUES]], fit[CLUB_COLS], fit["nineties"]])
        mu, sd = fit[perf].mean(), fit[perf].std()
        cz = (ctrl - ctrl.mean(0)) / np.where(ctrl.std(0) > 0, ctrl.std(0), 1)
        m = RidgeCV(alphas=[10, 30, 100, 300, 1000]).fit(np.hstack([(fit[perf] - mu) / sd, cz]),
                                                         fit["y"] - fit["season_start"].map(eff))
        s = ((d.loc[q, perf] - mu) / sd) @ m.coef_[: len(perf)]
        out.loc[q] = (s - s[fit.index].mean()) / s[fit.index].std()
    return out


# ---------------------------------------------------------------------------
# 8. Longitudinal age curves
# ---------------------------------------------------------------------------
AGES = np.arange(17, 39)          # age on 30 June closing season t; a delta at age a is the change from a to a+1
BANDWIDTH = 1.25
K_MIN, K_MAX = 5.0, 400.0


def transitions(d: pd.DataFrame, value: str, eff: pd.Series | None = None, next_min: int = REGULAR_MIN,
                same_pos: bool = False) -> pd.DataFrame:
    """Same player in consecutive seasons (t, t+1), regular in t; t+1 must reach `next_min` minutes.

    same_pos=True is needed for the performance index: it is standardized per position, so a winger who becomes
    a wing-back would otherwise "improve" only because he is compared with full-backs.
    """
    c = KEY + ["age_june30", "min", "macro_pos", "role_name", value]
    a = d.loc[d["min"].ge(REGULAR_MIN) & d[value].notna(), c]
    b = d.loc[d["min"].ge(next_min) & d[value].notna(), KEY + ["min", "macro_pos", value]].copy()
    b["season_start"] -= 1
    j = a.merge(b, on=KEY, suffixes=("", "_next"), validate="one_to_one")
    j["delta"] = j[f"{value}_next"] - j[value]
    if eff is not None:                             # remove the change in the constant-quality price level
        j["delta"] -= (j["season_start"] + 1).map(eff) - j["season_start"].map(eff)
    keep = j["macro_pos"].eq(j["macro_pos_next"]) if same_pos else j["macro_pos"].notna()
    return j[keep].reset_index(drop=True)


def _kernel(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * ((x[None, :] - grid[:, None]) / BANDWIDTH) ** 2)


def base_delta(x: np.ndarray, y: np.ndarray, w: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Local-linear regression of the yearly change on age (local-linear has no first-order edge bias)."""
    K = _kernel(x, grid) * w
    dx = x[None, :] - grid[:, None]
    s0, s1, s2 = K.sum(1), (K * dx).sum(1), (K * dx**2).sum(1)
    t0, t1 = K @ y, (K * dx) @ y
    lam = 5.0                                       # ridge on the slope: matters only where data run out
    return (t0 * (s2 + lam) - t1 * s1) / (s0 * (s2 + lam) - s1**2)


def shrunk_delta(x, y, w, grid, parent: np.ndarray, k: float | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """Parent curve + kernel mean of the group's deviations from it, shrunk by k pseudo-transitions.

    k = sampling variance / between-bin variance of the deviations over 3-year age bins (method of moments).
    """
    r = y - np.interp(x, grid, parent)
    if k is None:
        b = pd.DataFrame({"a": np.floor(x / 3), "r": r, "w": w}).groupby("a")
        n = b["r"].size()
        s2, ok = np.average((r - r.mean()) ** 2, weights=w), n >= 5
        m = b["r"].mean()[ok]
        tau2 = np.average(m**2, weights=n[ok]) - s2 * ok.sum() / n[ok].sum() if ok.any() else 0.0
        k = float(np.clip(s2 / tau2 if tau2 > 0 else K_MAX, K_MIN, K_MAX))
    K = _kernel(x, grid) * w
    return parent + (K @ r) / (K.sum(1) + k), k, K.sum(1)


def fit_deltas(j: pd.DataFrame, ks: dict | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Yearly change by age: pooled -> macro_pos -> role, each level borrowing from its parent."""
    w = 2 / (1 / j["min"] + 1 / j["min_next"])
    w = (w / w.mean()).values
    x, y, ks = j["age_june30"].values, j["delta"].values, dict(ks or {})
    out = {"ALL": base_delta(x, y, w, AGES.astype(float))}
    for level, parent_of in (("macro_pos", lambda g: "ALL"), ("role_name", ROLE_PARENT.get)):
        for g in (MACRO if level == "macro_pos" else ROLE_PARENT):
            q = j[level].eq(g).values
            out[g], ks[g], _ = shrunk_delta(x[q], y[q], w[q], AGES.astype(float), out[parent_of(g)], ks.get(g))
    return out, ks


ROLE_PARENT = {n: s["macro"] for n, s in list(rc.ARCHETYPES.items())[:N_ROLES]}


def cumulative(delta: np.ndarray) -> np.ndarray:
    """Curve on AGES from yearly changes, anchored at peak = 0."""
    c = np.r_[0.0, np.cumsum(delta[:-1])]
    return c - c.max()


def peak_age(delta: np.ndarray) -> float:
    """Age where the yearly change crosses zero after the cumulative maximum (interpolated between birthdays)."""
    i = int(cumulative(delta).argmax())
    if i in (0, len(AGES) - 1):
        return float(AGES[i])
    a, b = delta[i - 1], delta[i]                   # delta[a] is centred on a + 0.5
    return float(AGES[i] - 0.5 + a / (a - b)) if a > b else float(AGES[i])


def post_peak_slope(delta: np.ndarray, peak: float, years: int = 5) -> float:
    """Mean yearly change over the `years` after the peak, read off the interpolated curve."""
    start = min(peak, AGES[-1] - years)
    c = cumulative(delta)
    return float((np.interp(start + years, AGES, c) - np.interp(start, AGES, c)) / years)


def cross_section(d: pd.DataFrame, value: str, eff: pd.Series | None = None) -> dict[str, np.ndarray]:
    """Naive curve: mean level by age of whoever is still a regular at that age."""
    q = d[d["min"].ge(REGULAR_MIN) & d[value].notna() & d["macro_pos"].notna()]
    y = q[value] - (q["season_start"].map(eff) if eff is not None else 0)
    out = {}
    for g, m in [("ALL", slice(None))] + [(p, q["macro_pos"].eq(p)) for p in MACRO] \
            + [(r, q["role_name"].eq(r)) for r in ROLE_PARENT]:
        x, v = q.loc[m, "age_june30"].values, y.loc[m].values
        K = _kernel(x, AGES.astype(float))
        c = np.where(K.sum(1) > 3, K @ v / K.sum(1).clip(1e-9), np.nan)
        out[g] = c - np.nanmax(c)
    return out


def curve_rows(d: pd.DataFrame, value: str, metric: str, j: pd.DataFrame, window: str, xs: dict | None = None,
               boot: int = 0) -> list[dict]:
    """Tidy rows for age_curves_summary."""
    D, ks = fit_deltas(j)
    groups = ["ALL"] + MACRO + list(ROLE_PARENT)
    peaks = {g: peak_age(D[g]) for g in groups}
    ci = {g: (np.nan, np.nan) for g in groups}
    if boot:                                                # resample players, keep the learned shrinkage
        rng = np.random.default_rng(SEED)
        code, uid = pd.factorize(j["fbref_player_uid"])
        rows_of = pd.Series(np.arange(len(j))).groupby(code).apply(np.array).tolist()
        draws = [fit_deltas(j.iloc[np.concatenate([rows_of[u] for u in rng.integers(0, len(uid), len(uid))])], ks)[0]
                 for _ in range(boot)]
        ci = {g: tuple(np.percentile([peak_age(b[g]) for b in draws], [2.5, 97.5])) for g in groups}
    level = lambda g: "pooled" if g == "ALL" else "macro_pos" if g in MACRO else "tactical_role"
    col = {"pooled": None, "macro_pos": "macro_pos", "tactical_role": "role_name"}
    reg = d[d["min"].ge(REGULAR_MIN) & d[value].notna() & d["macro_pos"].notna()]
    out = []
    for g in groups:
        c = col[level(g)]
        bins = lambda q: np.floor(q["age_june30"] if c is None else q.loc[q[c].eq(g), "age_june30"]).value_counts()
        n, cum = bins(j).reindex(AGES, fill_value=0).values, cumulative(D[g])
        base = {"metric": metric, "group_type": level(g), "group_name": g,
                "parent": None if g == "ALL" else ROLE_PARENT.get(g, "ALL"), "window": window}
        own = 1.0 if g == "ALL" else None
        for i, a in enumerate(AGES):
            near = n[max(0, i - 1): i + 2].sum()            # about one bandwidth on each side
            out.append(base | {"method": "longitudinal", "age": int(a), "n_obs": int(n[i]), "yearly_change": D[g][i],
                               "curve": cum[i], "own_data_weight": own or float(near / (near + ks[g])),
                               "peak_age": peaks[g], "peak_age_lo95": ci[g][0], "peak_age_hi95": ci[g][1],
                               "post_peak_slope_5y": post_peak_slope(D[g], peaks[g])})
        if xs is not None:
            m, x = bins(reg).reindex(AGES, fill_value=0).values, xs[g]
            p = float(AGES[int(np.nanargmax(x))])
            out += [base | {"method": "cross_sectional", "age": int(a), "n_obs": int(m[i]),
                            "yearly_change": float(x[i + 1] - x[i]) if i + 1 < len(AGES) else np.nan,
                            "curve": float(x[i]), "own_data_weight": 1.0, "peak_age": p, "peak_age_lo95": np.nan,
                            "peak_age_hi95": np.nan, "post_peak_slope_5y": np.nan} for i, a in enumerate(AGES)]
    return out


def value_transitions(d: pd.DataFrame, through: int = 2024, **kw) -> tuple[pd.DataFrame, pd.Series]:
    """Value changes net of the hedonic index, using only seasons <= `through` on both sides."""
    q = d[d["season_start"] <= through]
    eff = season_effects(q[q["min"].ge(REGULAR_MIN) & q["y"].notna()])
    return transitions(q, "y", eff, **kw), eff


def age_curves(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    jv, eff = value_transitions(d)
    jp = transitions(d, "performance_index", same_pos=True)
    for value, metric, j, e in (("performance_index", "performance", jp, None), ("y", "market_value", jv, eff)):
        rows += curve_rows(d, value, metric, j, "2017-2024", cross_section(d, value, e), boot=200)
        # Stability windows are disjoint: changes that end by 2021-22 against changes that end in 2022-23 or later.
        rows += curve_rows(d, value, metric, j[j["season_start"] <= 2020].reset_index(drop=True), "2017-2021")
        rows += curve_rows(d, value, metric, j[j["season_start"] >= 2021].reset_index(drop=True), "2022-2024")
    for t in range(2018, 2025):
        rows += curve_rows(d, "y", "market_value", value_transitions(d, t)[0], f"as_of_{t}")

    # Robustness checks, pooled over positions.
    pooled = lambda j: (lambda D: {"peak_age": peak_age(D), "post_peak_slope_5y": post_peak_slope(D, peak_age(D)),
                                   "n": int(len(j)), "yearly_change_at_20_24_28_32": [
                                       round(float(np.interp(a, AGES, D)), 3) for a in (20, 24, 28, 32)]})(
        fit_deltas(j)[0]["ALL"])
    fringe, _ = value_transitions(d, next_min=1)
    alt = transitions(d, "market_weighted_index", same_pos=True)
    reg = d[d["min"].ge(REGULAR_MIN) & d["macro_pos"].notna() & d["y"].notna()]
    yoy = lambda c: float(transitions(d, c, same_pos=True)[[c, f"{c}_next"]].corr().iloc[0, 1])
    AUDIT["age_curve_robustness"] = {
        "value, next season >= 900 min (stored)": pooled(jv),
        "value, next season any Big 5 minutes": pooled(fringe),
        "value, COVID transitions (2018-19 -> 2019-20 -> 2020-21) removed":
            pooled(jv[~jv["season_start"].isin([2018, 2019])].reset_index(drop=True)),
        "performance, price-free composite (stored)": pooled(jp),
        "performance, market-weighted alternative": pooled(alt),
        "performance, position changes NOT removed": pooled(transitions(d, "performance_index"))}
    AUDIT["performance_index_choice"] = {
        "stored": "price-free composite", "corr_with_market_weighted": float(
            reg["performance_index"].corr(reg["market_weighted_index"])),
        "year_to_year_corr": {c: yoy(c) for c in ("performance_index", "market_weighted_index")},
        "blocks": PERF_BLOCKS}
    AUDIT["hedonic_index_full_sample"] = eff.round(4).to_dict()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Career stage and expected value retention
# ---------------------------------------------------------------------------
STAGES = [("Emerging", 0.20), ("Ascending", 0.05), ("Peak", -0.10), ("Late Prime", -0.30), ("Declining", -np.inf)]


def career_outlook(d: pd.DataFrame, curves: pd.DataFrame, role_as_of: pd.Series) -> pd.DataFrame:
    """Expected value change from the curve known at the end of season t (transitions up to t only)."""
    q = curves[(curves["metric"] == "market_value") & (curves["method"] == "longitudinal")]
    out = pd.DataFrame(index=d.index)
    out["age_curve_window"] = "as_of_" + d["season_start"].clip(lower=2018).astype(str)
    look = {k: g.sort_values("age")["yearly_change"].values for k, g in q.groupby(["window", "group_name"])}
    d1, d2, mono = (np.zeros(len(d)) for _ in range(3))
    group = role_as_of.where(d["macro_pos"].notna(), "ALL")
    group = group.where(role_as_of.map(ROLE_PARENT).eq(d["macro_pos"]), d["macro_pos"].fillna("ALL"))
    for key, idx in pd.DataFrame({"w": out["age_curve_window"], "g": group}).groupby(["w", "g"]).indices.items():
        delta, a = look[key], d["age_june30"].values[idx]
        d1[idx], d2[idx] = np.interp(a, AGES, delta), np.interp(a + 1, AGES, delta)
        # Past the mid-thirties the few survivors flatten the curve; a stage may never move backwards with age.
        mono[idx] = np.interp(a, AGES, np.minimum.accumulate(delta))
    out["age_curve_group"] = group
    out["expected_val_change_log_1y"] = d1
    out["expected_val_retention_1y"], out["expected_val_retention_2y"] = np.exp(d1), np.exp(d1 + d2)
    out["career_stage"] = np.select([mono >= cut for _, cut in STAGES], [s for s, _ in STAGES], "Declining")
    return out


# ---------------------------------------------------------------------------
# 10. Signals
# ---------------------------------------------------------------------------
STRONG_CONFIDENCE = 60.0
MODERATE_Z = 0.5
STALE_DAYS = 180
NOT_RATED = "Not Rated (<900 min)"


def confidence_score(d: pd.DataFrame, width: pd.Series) -> pd.Series:
    """0-100. 40% EB reliability, 40% interval tightness, 20% data completeness, scaled down under 900 minutes
    and when the Transfermarkt price itself is more than 180 days old."""
    reliability = d[RELIABILITY].mean(axis=1)               # touch / pass weights are ~1 after one match: excluded
    tight = ((1.6 - width) / (1.6 - 0.4)).clip(0, 1)        # P20-P80 of 0.4 log points = 1, 1.6 = 0
    complete = 1 - 0.4 * d["workload_missing"] - 0.4 * d["is_big5_rookie"] - 0.2 * d["has_prev_season_stats"].eq(0)
    exposure = (d["min"] / REGULAR_MIN).clip(upper=1) ** 0.5
    fresh = np.where(d["mv_entry_staleness_days"] > STALE_DAYS, 0.6, 1.0)     # an old price is not a market price
    return 100 * exposure * fresh * (0.4 * reliability + 0.4 * tight + 0.2 * complete)


def signals(d: pd.DataFrame, o: pd.DataFrame, outlook: pd.DataFrame, role_as_of: pd.Series) -> pd.DataFrame:
    r = d.loc[o.index]
    t = r[KEY + ["season_label", "player", "primary_club", "primary_league", "macro_pos", "min", "age_june30"]].copy()
    t["role_name_as_of"] = role_as_of[o.index]
    fwd = o["season"].ge(FORWARD[0])
    t["prediction_type"] = np.where(fwd, "forward_oof", "crossfit_diagnostic_2017_2019")
    t["is_strict_oof"], t["is_regular"] = fwd.astype(int), r["min"].ge(REGULAR_MIN).astype(int)
    t["mv_entry_eur"] = r["mv_entry_eur"]
    for q in ("p20", "p50", "p80"):
        t[f"fair_value_log_{q}"] = o[q]
    t["raw_log_p20"], t["raw_log_p80"], t["quantile_crossed"] = o["raw_p20"], o["raw_p80"], o["crossed"]
    t["drift_correction_log"], t["mv_entry_staleness_days"] = o["drift_correction"], r["mv_entry_staleness_days"]
    t["fair_value_low_eur"], t["fair_value_mid_eur"], t["fair_value_high_eur"] = (np.exp(o[q]) for q in ("p20", "p50", "p80"))
    t["fair_value_mean_eur"] = np.exp(o["log_mean_eur"])
    t["anchored_fair_value_eur"] = np.exp(o["anchored"])
    t["opportunity_gap_log"] = o["p50"] - o["y"]
    t["opportunity_gap_eur"] = t["fair_value_mid_eur"] - t["mv_entry_eur"]
    t["opportunity_ratio"] = t["fair_value_mid_eur"] / t["mv_entry_eur"]
    t["interval_width_log"] = o["p80"] - o["p20"]
    t["signal_z"] = t["opportunity_gap_log"] / np.maximum(t["interval_width_log"] / 2, 0.15)
    t["confidence_score"] = confidence_score(r, t["interval_width_log"])
    below, above = t["mv_entry_eur"] < t["fair_value_low_eur"], t["mv_entry_eur"] > t["fair_value_high_eur"]
    t["moneyball_tier"] = np.select(
        [t["is_regular"].eq(0), below & t["confidence_score"].ge(STRONG_CONFIDENCE), above,
         below | t["signal_z"].ge(MODERATE_Z), t["signal_z"].le(-MODERATE_Z)],
        [NOT_RATED, "Strong Value", "Sell-High", "Moderate Value", "Moderate Overvalued"], "Fairly Valued")
    t = t.join(outlook)
    t["sell_high_age_flag"] = (t["moneyball_tier"].eq("Sell-High") & t["expected_val_retention_1y"].lt(1)).astype(int)
    t["performance_index"] = r["performance_index"]
    t["shap_base_value"] = o["shap_base_value"]
    S = o[[f"shap_{p}" for p in PILLARS]]
    t[S.columns] = S
    # The two pillars that push fair value furthest in the direction of the signal.
    sign = np.where(t["opportunity_gap_log"] >= 0, 1.0, -1.0)
    order = np.argsort(-S.values * sign[:, None], axis=1)
    names = np.array(list(PILLARS))
    for i in range(2):
        v = S.values[np.arange(len(S)), order[:, i]]
        t[f"shap_driver_{i + 1}"] = [f"{n} {x:+.2f}" for n, x in zip(names[order[:, i]], v)]
    return t.sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 11. Report
# ---------------------------------------------------------------------------
def evaluation(d: pd.DataFrame, o: pd.DataFrame, bench: dict[str, pd.Series], table: pd.DataFrame) -> None:
    r = o[o["population"] == "regular"]
    preds = {"Simple baseline (Ridge: age, position, league, 90s)": bench["baseline"], "Full Ridge": bench["full_ridge"],
             "LightGBM L2": r["l2"], "LightGBM Huber": r["huber"], "LightGBM P50": r["p50_raw"],
             "LightGBM P50 + drift correction (stored fair value)": r["p50"],
             "Market-anchored LightGBM P50 (diagnostic)": r["anchored"]}
    comp, seasonal = {}, {}
    for n, p in preds.items():
        p = p.reindex(r.index)
        comp[n] = metrics(r["y"], p)
        seasonal[n] = {t: metrics(r["y"][r["season"] == t], p[r["season"] == t]) for t in FORWARD}
    prev = d.loc[r.index, "log_mv_prev"]
    comp["Last year's price only (persistence, where known)"] = metrics(r["y"][prev.notna()], prev.dropna())
    AUDIT["model_comparison"], AUDIT["model_comparison_by_season"] = comp, seasonal
    full = lambda q: metrics(q["y"], q["p50"], q["p20"], q["p80"])
    raw = lambda q: {k: v for k, v in metrics(q["y"], q["p50"], q["raw_p20"], q["raw_p80"]).items()
                     if k in ("coverage", "below_p20", "above_p80", "mean_width")}
    split = lambda f, key: {str(k): f(q) for k, q in r.groupby(key)}
    AUDIT["fair_value_metrics"] = {
        "overall": full(r), "by_season": split(full, r["season"]),
        "by_actual_value_bracket": split(full, bracket(np.exp(r["y"]))),
        "by_predicted_value_bracket": split(full, bracket(np.exp(r["p50"]))),
        "by_macro_pos": split(full, d.loc[r.index, "macro_pos"].fillna("unresolved")),
        "by_league": split(full, d.loc[r.index, "primary_league"]),
        "by_age": split(full, pd.cut(d.loc[r.index, "age_june30"], [0, 20, 23, 26, 29, 32, 35, 50]).astype(str)),
        "raw_quantiles_before_calibration": {"overall": raw(r), "by_season": split(raw, r["season"])},
        "fringe_under_900_min": full(o[o["population"] == "fringe"])}
    mean = np.exp(r["log_mean_eur"])
    act = np.exp(r["y"])
    AUDIT["eur_back_transform"] = {
        "mean_actual_eur": float(act.mean()), "mean_of_duan_mean_estimate": float(mean.mean()),
        "mean_of_exp_l2_without_smearing": float(np.exp(r["l2"]).mean()),
        "mean_of_median_estimate_exp_p50": float(np.exp(r["p50"]).mean())}
    si, sa = ((r[c] - r["y"]).pow(2).sum() for c in ("p50_raw", "anchored"))
    AUDIT["price_inertia"] = {
        "r2_intrinsic": comp["LightGBM P50"]["r2_log"],
        "r2_anchored": comp["Market-anchored LightGBM P50 (diagnostic)"]["r2_log"],
        "share_of_intrinsic_error_explained_by_last_price": float(1 - sa / si),
        "price_history_share_of_anchored_shap": AUDIT.pop("anchored_mean_abs_shap_share_of_price_history")}
    q = table[table["is_strict_oof"].eq(1) & table["is_regular"].eq(1)]
    band = pd.cut(q["confidence_score"], [0, 50, 60, 70, 80, 100])
    AUDIT["confidence_check"] = [
        {"confidence": str(k), "n": int(len(g)), "median_abs_log_error": float(g["opportunity_gap_log"].abs().median()),
         "mean_width": float(g["interval_width_log"].mean())} for k, g in q.groupby(band, observed=True)]
    AUDIT["tier_counts"] = pd.crosstab(q["season_start"], q["moneyball_tier"]).to_dict("index")
    AUDIT["career_stage_counts"] = q["career_stage"].value_counts().to_dict()


SPOT_COLS = ["player", "primary_club", "macro_pos", "age_june30", "min", "mv_entry_eur", "fair_value_low_eur",
             "fair_value_mid_eur", "fair_value_high_eur", "signal_z", "confidence_score", "career_stage",
             "expected_val_retention_1y", "shap_driver_1", "shap_driver_2"]


def spot_checks(t: pd.DataFrame, season: int = 2024, n: int = 10) -> dict[str, pd.DataFrame]:
    q = t[t["season_start"].eq(season) & t["is_regular"].eq(1)]
    sv = q[q["moneyball_tier"] == "Strong Value"].sort_values("signal_z", ascending=False)
    sh = q[q["moneyball_tier"].eq("Sell-High") & q["confidence_score"].ge(STRONG_CONFIDENCE)].sort_values("signal_z")
    pick = lambda x: x.head(n)[SPOT_COLS].reset_index(drop=True)
    return {"undervalued, price >= EUR 3m": pick(sv[sv["mv_entry_eur"] >= 3e6]),
            "undervalued, price >= EUR 10m": pick(sv[sv["mv_entry_eur"] >= 10e6]),
            "overvalued, price >= EUR 3m": pick(sh[sh["mv_entry_eur"] >= 3e6]),
            "sell-high with falling age curve, price >= EUR 10m": pick(
                sh[sh["sell_high_age_flag"].eq(1) & sh["mv_entry_eur"].ge(10e6)])}


def write_tables(tables: dict[str, tuple[pd.DataFrame, str]]) -> None:
    con = sqlite3.connect(DB_PATH)
    try:
        for name, (t, key) in tables.items():
            t.to_sql(name, con, if_exists="replace", index=False)
            con.execute(f"CREATE UNIQUE INDEX ux_{name} ON {name}({key})")
        con.commit()
    finally:
        con.close()


def prepare(log: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = guarded_connect(log)
    try:
        inp = load_inputs(con)
    finally:
        con.close()
    d = assemble(inp)
    d["performance_index"] = performance_index(d)
    return d, style_frame(d, inp["eb"])


def main() -> None:
    t0 = time.time()
    reads: set = set()
    d, X = prepare(reads)
    say(f"{len(d)} player-seasons, {len(FEATURES)} intrinsic features, {len(reads)} table columns read")
    P = {th: roles_as_of(d, X, th) for th in range(2018, 2024)}
    designs = {t: design(d, P[t - 1]) for t in [WARMUP] + FORWARD}
    names = np.array(list(ROLE_PARENT))
    role = pd.Series("", index=d.index)
    for t in range(2017, 2025):
        m = d["season_start"].eq(t).values
        role[m] = names[P[max(t - 1, 2019) if t >= 2020 else 2019][m].argmax(1)]
    say(f"as-of role geometry ready ({time.time() - t0:.0f}s)")
    o, bench, extra = forward_valuation(d, designs)
    say(f"forward folds done ({time.time() - t0:.0f}s)")
    diag = crossfit_diagnostic(d, design(d, P[2019]))
    stored = pd.get_dummies(d["role_id"]).reindex(columns=range(N_ROLES), fill_value=0).values.astype(float)
    AUDIT["ablations"] = ablations(d, designs, stored, extra["best"])
    say(f"diagnostics and ablations done ({time.time() - t0:.0f}s)")
    d["market_weighted_index"] = market_weighted_index(d)
    curves = age_curves(d)
    table = signals(d, pd.concat([o, diag]), career_outlook(d, curves, role), role)
    evaluation(d, o, bench, table)
    AUDIT["inputs"] = {"features": PILLARS, "n_features": len(FEATURES), "games_csv_columns": GAME_COLS,
                       "columns_read": sorted(f"{a}.{b}" for a, b in reads if b)}
    write_tables({"player_valuation_oof": (table, "fbref_player_uid, season_start"),
                  "age_curves_summary": (curves, "metric, method, \"window\", group_name, age")})
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    curves[~curves["window"].str.startswith("as_of")].round(4).to_csv(CURVES_CSV, index=False, encoding="utf-8")
    AUDIT["spot_checks_2024_25"] = {k: json.loads(v.round(3).to_json(orient="records")) for k, v in spot_checks(table).items()}
    AUDIT_JSON.write_text(json.dumps(AUDIT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
