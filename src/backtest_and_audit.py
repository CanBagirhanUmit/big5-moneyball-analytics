"""Session 4: temporal backtest, transfer fees and winter premium, pre-21 workload test, repeatability and blind spots.

Run:  python -m src.backtest_and_audit        (needs every table of Sessions 1-3 in football.db)

football.db is only read. Outputs: outputs/reports/session4_backtest_audit.json (everything) and
outputs/reports/transfer_window_premiums.json (the winter / summer lookup for Session 5).

Signals come from strictly forward out-of-fold rows. Outcomes come from dated sources (tm_valuations, tm_transfers, tm_injuries_clean)
and nothing dated after 30 June 2025 is used. target_mv_*, snapshot_* and contract columns are refused by SQLite itself.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

from src import gk_pipeline as gk
from src import ip_roles as ip
from src import player_history as ph
from src import valuation_and_age_curves as va

KEY, REG, SEED = va.KEY, va.REGULAR_MIN, 42
AUDIT_JSON = va.REPORT_DIR / "session4_backtest_audit.json"
PREMIUM_JSON = va.REPORT_DIR / "transfer_window_premiums.json"
HASHES_JSON = va.REPORT_DIR / "session4_table_hashes.json"      # taken before this layer was first run
END = pd.Timestamp("2025-06-30")
SIGNAL = [2020, 2021, 2022, 2023]                               # seasons with a forward prediction and a realised t+1
N_BOOT = 2000
STALE = va.STALE_DAYS                                           # a price older than this on 30 June is not a price of that summer
MIN_CELL = 30                                                   # below this a cell is flagged small_sample
TIERS = ["Strong Value", "Moderate Value", "Fairly Valued", "Moderate Overvalued", "Sell-High"]
BANDS = ["<=22", "23-26", "27+"]
DAY = ph.DAY


def say(text: str) -> None:
    print(f"  - {text}", flush=True)


# ---------------------------------------------------------------------------
# 0. Guarded reading and statistics
# ---------------------------------------------------------------------------
def is_forbidden(table: str, column: str) -> bool:
    """As in Session 3, but realised transfers may be read here: they are outcomes, never inputs of a signal."""
    c = (column or "").lower()
    return c.startswith(("target_mv", "snapshot_")) or "contract" in c or (table == "tm_players" and c in va.FORBIDDEN_TM_PLAYERS)


def connect(log: set | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{va.DB_PATH.as_posix()}?mode=ro", uri=True)

    def authorizer(action, a, b, *_):
        if action == sqlite3.SQLITE_READ:
            if log is not None:
                log.add((a, b))
            if is_forbidden(a, b):
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    con.set_authorizer(authorizer)
    return con


def bootstrap(ids, stat, n: int = N_BOOT, seed: int = SEED) -> list[dict]:
    """Point estimate and 95% percentile interval of every value `stat(row_positions)` returns. Players are resampled, not rows."""
    code = pd.factorize(np.asarray(ids))[0]
    order, counts = np.argsort(code, kind="stable"), np.bincount(code)
    starts, rng, G = np.r_[0, np.cumsum(counts)[:-1]], np.random.default_rng(seed), len(counts)
    draws = []
    for _ in range(n):
        k = rng.integers(0, G, G)
        c = counts[k]
        draws.append(stat(order[np.repeat(starts[k] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(c.sum())]))
    point, draws = np.atleast_1d(stat(np.arange(len(code)))), np.array(draws, float).reshape(n, -1)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return [{"value": float(p), "ci95": [float(a), float(b)]} for p, a, b in zip(point, lo, hi)]


def one_hot(s: pd.Series) -> np.ndarray:
    return pd.get_dummies(s).to_numpy(float)[:, 1:]


def poly(x: pd.Series, centre: float, scale: float, degree: int) -> np.ndarray:
    z = (x.to_numpy(float) - centre) / scale
    return np.column_stack([z ** k for k in range(1, degree + 1)])


def ols(d: pd.DataFrame, y: str, terms: list[str], controls: list[np.ndarray], cluster: str = "pid", family: str = "ols", offset=None) -> dict:
    """Effects of `terms` with player-clustered intervals; rows and controls must already be complete."""
    X = np.column_stack([np.ones(len(d)), *controls, d[terms].to_numpy(float)])
    b, V = ph.robust_fit(d[y].to_numpy(float), X, d[cluster].to_numpy(), family, offset)
    k = X.shape[1] - len(terms)
    out = {t: ph._effect(b[k + i], V[k + i, k + i], (lambda x: x) if family == "ols" else np.exp) for i, t in enumerate(terms)}
    if family == "ols":
        e = d[y].to_numpy(float) - X @ b
        out["r2"] = float(1 - e.var() / d[y].var(ddof=0))
    return out | {"n": len(d), "players": int(d[cluster].nunique())}


def spearman_ci(d: pd.DataFrame, a: str, b: str, by: list[str] | None = None, n: int = 1000) -> dict:
    """Spearman; with `by`, ranks are taken inside each group first, so group differences cannot create a correlation."""
    d = d.dropna(subset=[a, b])
    r = (d.groupby(by)[[a, b]] if by else d[[a, b]]).rank(pct=True).to_numpy()
    c = lambda i: np.corrcoef(r[i, 0], r[i, 1])[0, 1]
    return bootstrap(d["pid"], c, n)[0] | {"n": len(d), "players": int(d["pid"].nunique())}


# ---------------------------------------------------------------------------
# 1. Inputs
# ---------------------------------------------------------------------------
def load(log: set | None = None, end: pd.Timestamp = END) -> dict[str, pd.DataFrame]:
    """No price dated after `end` is selected. Only the separate 2024-25 test (backtest_2024_25) passes a later date."""
    con = connect(log)
    q = lambda sql, **k: pd.read_sql(sql, con, **k)
    try:
        d = {"out": q("SELECT v.fbref_player_uid, v.season_start, v.player, v.primary_club, v.primary_league, v.macro_pos, v.min, v.age_june30, v.is_regular,"
                      " v.is_strict_oof, v.prediction_type, v.mv_entry_eur, v.fair_value_log_p50, v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur,"
                      " v.opportunity_gap_log, v.confidence_score, v.moneyball_tier, m.tm_player_id AS pid, m.date_of_birth, m.mv_prev_eur,"
                      " m.n_clubs, m.intl_tournament_minutes, m.mv_entry_staleness_days, i.inj_days_season, i.illness_days_season"
                      " FROM player_valuation_oof v JOIN player_season_master m USING (fbref_player_uid, season_start)"
                      " JOIN player_season_injuries i USING (fbref_player_uid, season_start) ORDER BY 1, 2"),
             "gk": q("SELECT v.fbref_player_uid, v.season_start, v.player, v.primary_club, v.primary_league, v.min, v.age_june30, v.prediction_type, v.mv_entry_eur,"
                     " v.fair_value_log_p50, v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur, v.value_gap_log AS opportunity_gap_log, v.price_position,"
                     " m.tm_player_id AS pid, m.date_of_birth, m.mv_prev_eur, m.n_clubs, v.mv_entry_staleness_days, i.inj_days_season, i.illness_days_season"
                     " FROM gk_valuation_oof v JOIN gk_season_master m USING (fbref_player_uid, season_start)"
                     " JOIN gk_season_injuries i USING (fbref_player_uid, season_start) ORDER BY 1, 2"),
             "master": q("SELECT m.fbref_player_uid, m.season_start, m.player, m.primary_club, m.primary_league, m.min, m.age_june30, m.tm_player_id AS pid,"
                         " m.date_of_birth, m.mv_entry_eur, r.macro_pos FROM player_season_master m JOIN player_tactical_roles r USING (fbref_player_uid, season_start) ORDER BY 1, 2"),
             "gk_master": q("SELECT * FROM gk_season_master ORDER BY fbref_player_uid, season_start"),
             "gk_roles": q("SELECT * FROM gk_roles"),
             "work": q("SELECT fbref_player_uid, season_start, senior_min_season, pre21_senior_min, pre21_senior_min_full_seasons, pre21_window_closed,"
                       " workload_data_missing FROM player_career_workload_asof"),
             "values": q(f"SELECT player_id AS pid, date, market_value_eur AS mv FROM tm_valuations WHERE market_value_eur > 0 AND date <= '{end:%Y-%m-%d}'", parse_dates=["date"]),
             "transfers": q("SELECT player_id AS pid, transfer_date, transfer_season, from_club_id, to_club_id, from_club_name, to_club_name, transfer_fee_eur,"
                            " player_name, is_future_scheduled FROM tm_transfers", parse_dates=["transfer_date"]),
             "shots": q("SELECT fbref_player_uid, season_start, primary_club, macro_pos, min, us_npxg, us_np_shots, us_set_piece_xg, us_set_piece_xg_share, us_open_play_xg_p90,"
                        " us_set_piece_xg_p90, us_headed_xg_p90, us_np_goals, us_minutes FROM player_understat_shots"),
             "setp": q("SELECT fbref_player_uid, season_start, dead_ball_sca_share, open_play_sca_p90 FROM player_set_piece_profile"),
             "ip": q("SELECT * FROM player_ip_roles"), "oop": q("SELECT * FROM player_oop_profile"),
             "clubs": q("SELECT club_id FROM tm_clubs")}
    finally:
        con.close()
    for k in ("out", "gk", "master", "gk_master"):
        d[k]["dob"] = pd.to_datetime(d[k].pop("date_of_birth"))
    d["gk_master"] = d["gk_master"].drop(columns=[c for c in d["gk_master"] if c.startswith(("target_mv", "snapshot_"))]).rename(columns={"tm_player_id": "pid"})
    d["gk"]["macro_pos"], d["gk"]["is_regular"] = "GK", 1
    d["gk"]["moneyball_tier"] = d["gk"]["price_position"].map({"below range": "Undervalued (below P20)", "within range": "Within range", "above range": "Overvalued (above P80)"})
    return d


def load_raw(d: dict[str, pd.DataFrame]) -> None:
    """Match minutes, league fixtures, club-season minutes and injury spells of every matched player, goalkeepers included."""
    ids = set(d["master"]["pid"].dropna().astype(int)) | set(d["gk_master"]["pid"].dropna().astype(int))
    a = pd.read_csv(gk.APPEARANCES_CSV, usecols=["game_id", "player_id", "player_club_id", "date", "competition_id", "minutes_played"], parse_dates=["date"])
    a = a[a["player_id"].isin(ids) & a["date"].le(END)]
    g = pd.read_csv(va.GAMES_CSV, usecols=["game_id", "competition_id", "competition_type", "season", "date", "home_club_id", "away_club_id"], parse_dates=["date"])
    g = g[g["competition_type"].eq("domestic_league") & g["date"].le(END)]
    d["league_minutes"] = a.merge(g[["game_id", "season"]], on="game_id").rename(columns={"player_id": "pid", "player_club_id": "club_id"})
    d["fixtures"] = pd.concat([g[["season", "date", c]].set_axis(["season", "date", "club_id"], axis=1) for c in ("home_club_id", "away_club_id")])
    d["appearances"] = a.rename(columns={"player_id": "pid", "player_club_id": "club_id"})
    stints = ph.load_inputs()["stints"].dropna(subset=["player_id"])
    perf = ph.rebuild_minutes(ph.load_performances(ids), stints[["player_id", "season_start", "competition_id", "team_id", "true_min", "true_mp"]])
    raw = pd.read_csv(ph.INJURIES_CSV)
    last = perf[perf["apps"] > 0].groupby("player_id")["season_start"].max().rename("last_season").reset_index()
    rows = ph.load_injuries(raw, ids, last)
    d["perf"], d["spells"] = perf, ph.clean_spells(rows)
    d["muscle"] = ph.merge_spells(rows[rows["is_muscle"]])
    d["injury_covered"] = pd.DataFrame({"pid": sorted(set(perf["player_id"]) | set(d["spells"]["player_id"]))})
    r = raw.drop_duplicates()
    r["from_date"], r["end_date"] = pd.to_datetime(r["from_date"]), pd.to_datetime(r["end_date"])
    r = r[r["player_id"].isin(ids) & r["from_date"].notna() & ph.classify_reason(r["injury_reason"])["injury_class"].eq("medical")]
    d["games_missed"] = r[["player_id", "from_date", "end_date", "games_missed"]].rename(columns={"player_id": "pid"})


def value_at(values: pd.DataFrame, pid: pd.Series, when: pd.Series, after: pd.Series | None = None, strict: bool = False) -> pd.DataFrame:
    """Latest valuation on or before `when` (strictly before with `strict`), or missing when it is not newer than `after`."""
    q = pd.DataFrame({"pid": pid.astype("float").to_numpy(), "when": pd.to_datetime(when).to_numpy().astype("datetime64[ns]"), "row": np.arange(len(pid))}).dropna()
    v = values.assign(pid=values["pid"].astype(float), date=values["date"].astype("datetime64[ns]")).sort_values("date")
    m = pd.merge_asof(q.sort_values("when"), v, left_on="when", right_on="date", by="pid", allow_exact_matches=not strict).set_index("row").reindex(range(len(pid)))
    out = pd.DataFrame({"mv": m["mv"].to_numpy(), "date": m["date"].to_numpy()}, index=pid.index)
    if after is not None:
        out.loc[~(out["date"] > pd.to_datetime(after)), "mv"] = np.nan
    return out


# ---------------------------------------------------------------------------
# 2. Alpha backtest
# ---------------------------------------------------------------------------
def naive_gap(d: dict, t: int) -> pd.Series:
    """What a spreadsheet would say: OLS of log price on age, position, league and minutes, fitted on seasons before t only."""
    m = d["master"]
    m = m[m["min"].ge(REG) & m["mv_entry_eur"].gt(0) & m["macro_pos"].notna() & m["age_june30"].notna() & m["season_start"].le(t)].reset_index(drop=True)
    X = np.column_stack([np.ones(len(m)), poly(m["age_june30"], 25, 5, 3), one_hot(m["macro_pos"]), one_hot(m["primary_league"]), m["min"] / 1000])
    y, tr = np.log(m["mv_entry_eur"].to_numpy(float)), m["season_start"].lt(t).to_numpy()
    b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
    return pd.Series((X @ b - y)[~tr], index=pd.MultiIndex.from_frame(m.loc[~tr, KEY]))


def signal_panel(d: dict, kind: str, seasons: list[int] = SIGNAL) -> pd.DataFrame:
    """One row per rated regular and signal season with the realised price twelve months later, wherever the player went."""
    p = d[kind]
    p = p[p["prediction_type"].eq("forward_oof") & p["season_start"].isin(seasons) & p["is_regular"].eq(1) & p["mv_entry_eur"].gt(0)].reset_index(drop=True)
    cut = ph.july1(p["season_start"] + 1) - DAY
    nxt = value_at(d["values"], p["pid"], ph.july1(p["season_start"] + 2) - DAY, after=cut)
    p["mv_next"], p["mv_next_date"] = nxt["mv"], nxt["date"].where(nxt["mv"].notna())
    p["growth"] = np.log(p["mv_next"] / p["mv_entry_eur"])
    p["gain_eur"] = p["mv_next"] - p["mv_entry_eur"]
    p["gap"], p["log_mv"] = p["opportunity_gap_log"], np.log(p["mv_entry_eur"])
    p["momentum"] = np.log(p["mv_entry_eur"] / p["mv_prev_eur"])
    p["band"] = pd.cut(p["age_june30"], [0, 23, 27, 99], labels=BANDS, right=False).astype(str)      # completed years
    p["quintile"] = p.groupby("season_start")["gap"].transform(lambda s: pd.qcut(s, 5, labels=False)).astype(int) + 1
    p["excess"] = p["growth"] - p.groupby("season_start")["growth"].transform("mean")
    if kind == "out":
        p["naive_gap"] = pd.concat([naive_gap(d, t).loc[lambda s: s.index.get_level_values(1) == t] for t in seasons]).reindex(pd.MultiIndex.from_frame(p[KEY])).to_numpy()
    return p


def describe(q: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Return summary of one group. eur_return is the return on buying every player in it at his listed price."""
    q = q[q["growth"].notna()]
    if len(q) < 5:
        return {"n": len(q)}
    g, x, a, b = (q[c].to_numpy(float) for c in ("growth", "excess", "mv_entry_eur", "mv_next"))
    s = bootstrap(q["pid"], lambda i: np.array([np.median(g[i]), g[i].mean(), (g[i] > 0).mean(), x[i].mean(), b[i].sum() / a[i].sum() - 1]), n_boot)
    return dict(zip(["median_log", "mean_log", "hit_rate", "mean_log_vs_season", "eur_return"], s)) | {
        "n": len(q), "players": int(q["pid"].nunique()), "fell": float((g < 0).mean()), "median_gain_eur": float(np.median(b - a)), "median_age": float(q["age_june30"].median()),
        "median_price_eur": float(np.median(a)), "small_sample": len(q) < MIN_CELL}


def contrast(q: pd.DataFrame, a: pd.Series, b: pd.Series, n_boot: int = N_BOOT) -> dict:
    """Group a minus group b, net of season means, with a joint player bootstrap."""
    q = q[(a | b) & q["growth"].notna()]
    A, x, g = a.reindex(q.index).to_numpy(), q["excess"].to_numpy(), q["growth"].to_numpy()
    if min(A.sum(), (~A).sum()) < 5:
        return {"n_a": int(A.sum()), "n_b": int((~A).sum())}

    def stat(i):
        u = A[i]
        return np.array([x[i][u].mean() - x[i][~u].mean(), np.median(x[i][u]) - np.median(x[i][~u]), (g[i][u] > 0).mean() - (g[i][~u] > 0).mean()])
    return dict(zip(["mean_log", "median_log", "hit_rate"], bootstrap(q["pid"], stat, n_boot))) | {
        "n_a": int(A.sum()), "n_b": int((~A).sum()), "small_sample": bool(min(A.sum(), (~A).sum()) < MIN_CELL)}


def matched_pairs(p: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Each Strong Value player against his k nearest non-value peers of the same season and position in age and price."""
    q = p[p["growth"].notna()].reset_index(drop=True)
    pool = q["moneyball_tier"].isin(["Fairly Valued", "Moderate Overvalued", "Sell-High"])
    rows, sa, sm = [], q["age_june30"].std(), q["log_mv"].std()
    for (_, _), i in q.groupby(["season_start", "macro_pos"]).groups.items():
        s, c = q.loc[i][q.loc[i, "moneyball_tier"].eq("Strong Value")], q.loc[i][pool.loc[i]]
        for r in s.itertuples():
            dist = np.hypot((c["age_june30"] - r.age_june30) / sa, (c["log_mv"] - r.log_mv) / sm)
            j = c.loc[dist.nsmallest(k).index]
            rows.append({"pid": r.pid, "band": r.band, "diff": r.growth - j["growth"].mean(), "hit": float(r.growth > 0) - j["growth"].gt(0).mean(),
                         "age_gap": r.age_june30 - j["age_june30"].mean(), "log_price_gap": r.log_mv - j["log_mv"].mean()})
    return pd.DataFrame(rows)


def matched_controls(p: pd.DataFrame, k: int = 5) -> dict:
    """Summary of matched_pairs, all ages and by age band."""
    m, out = matched_pairs(p, k), {}
    for b, z in [("all", m), *m.groupby("band")]:
        x, h = z["diff"].to_numpy(), z["hit"].to_numpy()
        s = bootstrap(z["pid"], lambda i: np.array([x[i].mean(), np.median(x[i]), h[i].mean()]))
        out[b] = dict(zip(["mean_log", "median_log", "hit_rate"], s)) | {"n": len(z), "small_sample": len(z) < MIN_CELL, "balance_age_years": float(z["age_gap"].mean()),
                                                                       "balance_log_price": float(z["log_price_gap"].mean())}
    return out


def regressions(p: pd.DataFrame, goalkeepers: bool = False) -> dict:
    """Does the gap still predict growth once price, age and the other obvious things are held fixed? 1.0 = the whole gap closes in a year."""
    q = p[p["growth"].notna()].copy()
    q["momentum0"], q["no_prev"] = q["momentum"].fillna(0), q["momentum"].isna().astype(float)
    season, age = one_hot(q["season_start"]), poly(q["age_june30"], 30 if goalkeepers else 25, 5, 2 if goalkeepers else 3)
    who = [one_hot(q["primary_league"])] + ([] if goalkeepers else [one_hot(q["macro_pos"])])
    price, extra = q[["log_mv"]].to_numpy(float), q[["momentum0", "no_prev", "min"]].to_numpy(float) / [1, 1, 1000]
    steps = {"season": [season], "+ age": [season, age], "+ price, position, league": [season, age, price, *who],
             "+ last year's price change, minutes": [season, age, price, *who, extra]}
    out = {k: ols(q, "growth", ["gap"], c) for k, c in steps.items()}
    for k, c in steps.items():
        X = np.column_stack([np.ones(len(q)), *c])
        y = q["growth"].to_numpy()
        out[k]["r2_without_gap"] = float(1 - (y - X @ np.linalg.lstsq(X, y, rcond=None)[0]).var() / y.var())
    full = steps["+ last year's price change, minutes"]
    out["by_season"] = {int(t): ols(q[z], "growth", ["gap"], [c[z][:, c[z].std(0) > 0] for c in full[1:]]) for t in sorted(q["season_start"].unique()) for z in [q["season_start"].eq(t).to_numpy()]}
    if not goalkeepers:
        out["by_age_band"] = {b: ols(q[z], "growth", ["gap"], [c[z][:, c[z].std(0) > 0] for c in full]) for b in BANDS for z in [q["band"].eq(b).to_numpy()]}
        q["strong"] = q["moneyball_tier"].eq("Strong Value").astype(float)
        out["strong_value_dummy, all controls"] = ols(q, "growth", ["strong"], full)
        z = q["naive_gap"].notna().to_numpy()
        out["horse race with the spreadsheet model"] = ols(q[z], "growth", ["gap", "naive_gap"], [c[z] for c in steps["+ age"]])
        out["spreadsheet model alone"] = ols(q[z], "growth", ["naive_gap"], [c[z] for c in steps["+ age"]])
    return out


def strategies(p: pd.DataFrame) -> tuple[dict, dict]:
    """Same seasons, same players available. Rules without a number of their own pick as many players per season as Strong Value does."""
    q = p[p["growth"].notna()].copy()
    sv = q["moneyball_tier"].eq("Strong Value")
    size = sv.groupby(q["season_start"]).transform("sum")
    top = lambda c: q.groupby("season_start")[c].rank(ascending=False, method="first").le(size)
    by = q.groupby("season_start")
    cheap = q["mv_entry_eur"].le(by["mv_entry_eur"].transform(lambda s: s.quantile(0.25))) & q["min"].ge(by["min"].transform("median"))
    young = q["band"].eq("<=22")
    picks = {"All rated regulars": sv | True, "Strong Value (model)": sv, "Naive: every player <= 22": young, "Naive: cheap starters": cheap,
             "Naive: largest spreadsheet gap": top("naive_gap"), "Naive: largest price rise last year": top("momentum"), "Strong Value and <= 22": sv & young,
             "<= 22, not Strong Value": young & ~sv, "Strong Value and cheap starter": sv & cheap, "Cheap starter, not Strong Value": cheap & ~sv}
    table = {k: describe(q[v]) for k, v in picks.items()}
    pairs = {"Strong Value vs every player <= 22": (sv, young), "Strong Value vs cheap starters": (sv, cheap), "Strong Value vs largest spreadsheet gap": (sv, picks["Naive: largest spreadsheet gap"])}
    diff = {}
    for k, (a, b) in pairs.items():                                    # the two lists overlap, so each is averaged separately
        x, g, A, B = q["excess"].to_numpy(), q["growth"].to_numpy(), a.to_numpy(), b.to_numpy()
        s = bootstrap(q["pid"], lambda i: np.array([x[i][A[i]].mean() - x[i][B[i]].mean(), (g[i][A[i]] > 0).mean() - (g[i][B[i]] > 0).mean()]))
        diff[k] = dict(zip(["mean_log", "hit_rate"], s)) | {"n_a": int(A.sum()), "n_b": int(B.sum()), "in_both": int((A & B).sum())}
    diff["Inside <= 22: Strong Value vs the rest"] = contrast(q, sv & young, young & ~sv)
    diff["Inside cheap starters: Strong Value vs the rest"] = contrast(q, sv & cheap, cheap & ~sv)
    return table, diff


def stratified(p: pd.DataFrame) -> dict:
    """Strong Value minus the rest inside season x age band x price tercile x position cells, weighted by the Strong Value players in each."""
    q = p[p["growth"].notna()].copy()
    q["mvt"] = q.groupby("season_start")["mv_entry_eur"].transform(lambda s: pd.qcut(s, 3, labels=False, duplicates="drop"))
    cell = q.groupby(["season_start", "band", "mvt", "macro_pos"]).ngroup().to_numpy()
    sv, g = q["moneyball_tier"].eq("Strong Value").to_numpy(), q["growth"].to_numpy()
    C = cell.max() + 1

    def stat(i):
        c, s, y = cell[i], sv[i], g[i]
        n1, n0 = np.bincount(c[s], minlength=C), np.bincount(c[~s], minlength=C)
        ok = (n1 > 0) & (n0 > 0)
        d = np.bincount(c[s], y[s], C)[ok] / n1[ok] - np.bincount(c[~s], y[~s], C)[ok] / n0[ok]
        return np.array([np.average(d, weights=n1[ok])])
    return bootstrap(q["pid"], stat)[0] | {"cells_used": int(((np.bincount(cell[sv], minlength=C) > 0) & (np.bincount(cell[~sv], minlength=C) > 0)).sum()), "n_strong_value": int(sv.sum())}


def alpha(d: dict, seasons: list[int] = SIGNAL) -> dict:
    p, g = signal_panel(d, "out", seasons), signal_panel(d, "gk", seasons)
    out = {}
    for name, x, tiers in (("outfield", p, TIERS), ("goalkeepers", g, ["Undervalued (below P20)", "Within range", "Overvalued (above P80)"])):
        tier = {t: describe(x[x["moneyball_tier"].eq(t)]) for t in tiers}
        quint = {int(k): describe(z) for k, z in x.groupby("quintile")}
        med = lambda s: [s[k]["mean_log_vs_season"]["value"] for k in s]
        cheap, dear = (x["moneyball_tier"].eq(tiers[0]), x["moneyball_tier"].isin(tiers[2:] if name == "outfield" else tiers[1:]))
        out[name] = {
            "signals": len(x), "with_outcome": int(x["growth"].notna().sum()), "without_a_new_price": int(x["growth"].isna().sum()),
            "without_a_new_price_by_tier": x["growth"].isna().groupby(x["moneyball_tier"]).mean().to_dict(), "latest_outcome_date": str(x["mv_next_date"].max().date()),
            "all": describe(x), "by_tier": tier, "by_gap_quintile": quint, "quintiles_monotone": bool(np.all(np.diff(med(quint)) > 0)),
            "tiers_monotone": bool(np.all(np.diff(med(tier)) < 0)), "spearman_gap_growth_within_season": spearman_ci(x, "gap", "growth", ["season_start"]),
            "by_season": {int(t): {"spearman": spearman_ci(z, "gap", "growth"), "value_minus_rest": contrast(z, cheap[z.index], dear[z.index])} for t, z in x.groupby("season_start")},
            "value_minus_fair_and_overvalued": contrast(x, cheap, dear), "regression": regressions(x, name == "goalkeepers")}
        cuts = {"league": "primary_league"} | ({"age_band": "band", "position": "macro_pos"} if name == "outfield" else {})
        out[name]["breakdown"] = {k: {str(v): {"all": describe(z, 500), "value_tier": describe(z[cheap[z.index]], 500), "value_minus_rest": contrast(z, cheap[z.index], dear[z.index]),
                                               "spearman": spearman_ci(z, "gap", "growth", ["season_start"])} for v, z in x.groupby(c)} for k, c in cuts.items()}
    o = out["outfield"]
    o["strategies"], o["strategy_differences"] = strategies(p)
    o["matched_controls"], o["stratified_difference"] = matched_controls(p), stratified(p)
    # A price nobody updated for a year is wrong by construction; correcting it later would look like a gap that closes.
    for name, x, tier, rest in (("outfield", p, TIERS[:1], TIERS[2:]), ("goalkeepers", g, ["Undervalued (below P20)"], ["Within range", "Overvalued (above P80)"])):
        fresh = x[x["mv_entry_staleness_days"].le(STALE)].copy()
        fresh["excess"] = fresh["growth"] - fresh.groupby("season_start")["growth"].transform("mean")
        out[name]["fresh_prices_only"] = {
            "rule": f"price at most {STALE} days old on 30 June", "signals": len(fresh), "stale_removed": int(len(x) - len(fresh)), "stale_share_by_tier": x["mv_entry_staleness_days"].gt(STALE).groupby(x["moneyball_tier"]).mean().to_dict(),
            "spearman": spearman_ci(fresh, "gap", "growth", ["season_start"]), "value_minus_fair_and_overvalued": contrast(fresh, fresh["moneyball_tier"].isin(tier), fresh["moneyball_tier"].isin(rest)),
            "regression": {k: v for k, v in regressions(fresh, name == "goalkeepers").items() if k in ("season", "+ last year's price change, minutes")},
            "by_gap_quintile": {int(k): describe(z, 500) for k, z in fresh.groupby("quintile")}} | (
            {"matched_controls": matched_controls(fresh), "stratified_difference": stratified(fresh)} if name == "outfield" else {})
    # Unpriced leavers could hide failures: count each one as a total loss of one half and see whether the ranking survives.
    z = p.assign(growth=p["growth"].fillna(np.log(0.5)))
    z["excess"] = z["growth"] - z.groupby("season_start")["growth"].transform("mean")
    o["sensitivity_missing_price_counts_as_minus_50pct"] = contrast(z, z["moneyball_tier"].eq("Strong Value"), z["moneyball_tier"].isin(TIERS[2:]))
    return out


# ---------------------------------------------------------------------------
# 3. Transfers: fees and the winter premium
# ---------------------------------------------------------------------------
SHARE = 0.5                 # a regular plays at least half of the club's league minutes; 1/3 and 2/3 are reported next to it
RECENT = 180                # an injury of 60+ days still counts this many days after it ended; 90 and 365 are reported next to it
PRIMARY, SECONDARY = (2022, 2024), (2018, 2024)


def clean_transfers(d: dict) -> tuple[pd.DataFrame, dict]:
    t = d["transfers"]
    ids = set(d["master"]["pid"].dropna()) | set(d["gk_master"]["pid"].dropna())
    log = {"rows": len(t), "dated_after_2025_06_30_removed": int(t["transfer_date"].gt(END).sum()), "of_these_scheduled_after_the_snapshot": int(t["is_future_scheduled"].sum())}
    t = t[t["transfer_date"].le(END) & t["transfer_date"].ge("2018-07-01") & t["pid"].isin(ids)].copy()
    y, m = t["transfer_date"].dt.year, t["transfer_date"].dt.month
    covid = y.eq(2020) & m.eq(10)
    t["window"] = np.select([m.isin([1, 2]), m.between(6, 9) | covid], ["Winter", "Summer"], "Outside")
    t["window_season"] = np.where(m.le(2), y - 1, np.where(m.le(5), y - 1, y))
    paid = t["transfer_fee_eur"].gt(0)
    log |= {"matched_players_2018_07_to_2025_06": len(t), "fee_missing": int(t["transfer_fee_eur"].isna().sum()), "fee_zero (free, loan, loan return)": int(t["transfer_fee_eur"].eq(0).sum()),
            "paid": int(paid.sum()), "october_2020_moved_to_summer": int((covid & paid).sum()), "paid_outside_both_windows_removed": int((paid & t["window"].eq("Outside")).sum()),
            "loans": "Transfermarkt's loan fees are not in the file: loans carry a fee of 0, so fee > 0 keeps permanent deals only"}
    # An option or obligation agreed with an earlier loan is not a price made in this window.
    t = t.sort_values(["pid", "transfer_date"]).reset_index(drop=True)
    j = t.reset_index().merge(t[["pid", "transfer_date", "from_club_id", "to_club_id", "transfer_fee_eur"]], on="pid", suffixes=("", "_old"))
    j = j[(j["transfer_date_old"] < j["transfer_date"]) & (j["transfer_date"] - j["transfer_date_old"]).dt.days.le(730) & j["transfer_fee_eur_old"].eq(0)
          & j["from_club_id_old"].eq(j["from_club_id"]) & j["to_club_id_old"].eq(j["to_club_id"])]
    t["after_loan"] = t.index.isin(j["index"]).astype(int)
    # Where the player really was, according to the last earlier row.
    t["last_known_club"] = t.groupby("pid")["to_club_id"].shift()
    q = t[t["transfer_fee_eur"].gt(0) & t["window"].ne("Outside")].reset_index(drop=True)
    log["paid_after_an_earlier_loan_to_the_same_club"] = int(q["after_loan"].sum())
    dup = q.duplicated(["pid", "transfer_date"], keep=False)
    log["paid_rows_sharing_player_and_date"] = int(dup.sum())
    return q, log


def coverage(d: dict) -> dict:
    """Independent test of completeness: every change of club visible in the match data should have a transfer row nearby."""
    a = d["appearances"].sort_values(["pid", "date"])
    a = a[a["club_id"].isin(set(d["clubs"]["club_id"]))]
    a["was"], a["was_date"] = a.groupby("pid")["club_id"].shift(), a.groupby("pid")["date"].shift()
    c = a[a["was"].notna() & a["was"].ne(a["club_id"]) & a["date"].ge("2018-07-01")].reset_index(drop=True)
    m = c[["pid", "was_date", "date", "club_id"]].reset_index().merge(d["transfers"][["pid", "transfer_date", "to_club_id"]], on="pid")
    m = m[(m["transfer_date"] > m["was_date"] - 60 * DAY) & (m["transfer_date"] <= m["date"] + 10 * DAY) & m["to_club_id"].eq(m["club_id"])]
    c["found"] = c.index.isin(m["index"])
    c["season"], c["half"] = ph.season_of(c["date"]), np.where(c["date"].dt.month.between(7, 12), "first match Jul-Dec", "first match Jan-Jun")
    return {"by_season": {int(s): {"club_changes": len(z), "missing_share": float(1 - z["found"].mean())} for s, z in c.groupby("season")},
            "by_season_and_half": {f"{s} {h}": {"club_changes": len(z), "missing_share": float(1 - z["found"].mean())} for (s, h), z in c.groupby(["season", "half"])}}


def attach_values(t: pd.DataFrame, d: dict) -> pd.DataFrame:
    """MV_pre: last price strictly before the deal. Fair value: latest forward prediction whose cutoff (30 June) lies strictly before the deal,
    so a January deal uses the season that ended the previous June and never the season in progress."""
    v = value_at(d["values"], t["pid"], t["transfer_date"], strict=True)
    t["mv_pre"], t["mv_pre_age_days"] = v["mv"], (t["transfer_date"] - v["date"]).dt.days
    f = pd.concat([d["out"][d["out"]["prediction_type"].eq("forward_oof")], d["gk"][d["gk"]["prediction_type"].eq("forward_oof")]])
    f = f[KEY + ["pid", "fair_value_mid_eur", "mv_entry_eur", "is_regular", "moneyball_tier", "opportunity_gap_log", "primary_league"]].rename(columns={"season_start": "signal_season", "primary_league": "signal_league"})
    last = t["transfer_date"].dt.year - np.where(t["transfer_date"].dt.month.ge(7), 1, 2)             # latest season closed before the deal
    t["signal_season"] = last
    t = t.merge(f.drop(columns="fbref_player_uid").dropna(subset=["pid"]).drop_duplicates(["pid", "signal_season"]), on=["pid", "signal_season"], how="left", validate="many_to_one")
    t["fair_value_age_days"] = (t["transfer_date"] - (ph.july1(t["signal_season"] + 1) - DAY)).dt.days.where(t["fair_value_mid_eur"].notna())
    who = pd.concat([d["master"][["pid", "season_start", "macro_pos", "dob"]], d["gk_master"][["pid", "season_start", "dob"]].assign(macro_pos="GK")]).dropna(subset=["pid"])
    who = who.sort_values(["pid", "season_start"])
    t["age"] = (t["transfer_date"] - t["pid"].map(who.groupby("pid")["dob"].first())).dt.days / 365.25
    t["pos"] = t["pid"].map(who.dropna(subset=["macro_pos"]).groupby("pid")["macro_pos"].agg(lambda s: s.mode()[0])).fillna("unknown")
    t["log_fee_mv"], t["log_fee_fv"] = np.log(t["transfer_fee_eur"] / t["mv_pre"]), np.log(t["transfer_fee_eur"] / t["fair_value_mid_eur"])
    return t


def attach_state(t: pd.DataFrame, d: dict) -> pd.DataFrame:
    """Playing share and injuries, both dated before the deal. Winter: league matches of the running season so far. Summer: the season just ended."""
    t = t.reset_index(drop=True)
    t["ref_season"] = t["transfer_date"].dt.year - 1
    lm = t[["pid", "transfer_date", "ref_season"]].reset_index().merge(d["league_minutes"][["pid", "season", "date", "club_id", "minutes_played"]], left_on=["pid", "ref_season"], right_on=["pid", "season"])
    lm = lm[lm["date"] < lm["transfer_date"]]
    by = lm.groupby(["index", "club_id"])["minutes_played"].sum().reset_index().sort_values("minutes_played")
    main = by.groupby("index")["club_id"].last()
    t["autumn_minutes"] = lm.groupby("index")["minutes_played"].sum().reindex(t.index)
    # Without a single appearance the seller's own fixtures count, but only if no loan elsewhere is on file.
    home = t["last_known_club"].isna() | t["last_known_club"].eq(t["from_club_id"])
    t["ref_club"] = main.reindex(t.index).fillna(t["from_club_id"].where(home))
    fx = t[["ref_club", "transfer_date", "ref_season"]].reset_index().merge(d["fixtures"], left_on=["ref_club", "ref_season"], right_on=["club_id", "season"])
    t["club_matches"] = fx[fx["date"] < fx["transfer_date"]].groupby("index").size().reindex(t.index)
    t["share"] = (t["autumn_minutes"].fillna(0) / (90 * t["club_matches"])).where(t["club_matches"].ge(5)).clip(upper=1)
    s = d["spells"][d["spells"]["injury_class"].eq("medical")]
    k = t[["pid", "transfer_date"]].reset_index().merge(s, left_on="pid", right_on="player_id")
    k = k[k["from_date"] <= k["transfer_date"]]
    seen = (k[["end_date", "transfer_date"]].min(axis=1) - k["from_date"]).dt.days + 1                      # length known on the day of the deal
    since = (k["transfer_date"] - k["end_date"]).dt.days
    t["injured_now"] = t.index.isin(k.loc[since < 0, "index"])
    for w in (90, RECENT, 365):
        t[f"major_{w}"] = t.index.isin(k.loc[seen.ge(ph.SEVERE_DAYS) & since.le(w), "index"])
    t["injury_known"] = t["pid"].isin(set(d["injury_covered"]["pid"]))
    # Second opinion: minutes_played rebuilt from player_performances.csv. In the season of a winter sale its row for the seller ends with the sale.
    p = d["perf"].groupby(["player_id", "season_start", "team_id"])["minutes"].sum().rename("perf_minutes").reset_index()
    a = d["appearances"].merge(t.reset_index()[["index", "pid", "from_club_id", "transfer_date", "ref_season", "window"]].query("window == 'Winter'"), left_on=["pid", "club_id"], right_on=["pid", "from_club_id"])
    a = a[(a["date"] < a["transfer_date"]) & (a["date"] >= ph.july1(a["ref_season"]))].groupby("index")["minutes_played"].sum()
    t["seller_minutes_dated"] = a.reindex(t.index)
    return t.merge(p, left_on=["pid", "ref_season", "from_club_id"], right_on=["player_id", "season_start", "team_id"], how="left").drop(columns=["player_id", "season_start", "team_id"])


def states(t: pd.DataFrame, share: float = SHARE, recent: int = RECENT) -> pd.Series:
    known = t["share"].notna() & t["injury_known"]
    hurt = t["injured_now"] | t[f"major_{recent}"]
    return pd.Series(np.select([~known, hurt, t["share"].ge(share)], ["unclassified", "injured or returning", "healthy regular"], "fringe, healthy"), index=t.index)


SEGMENTS = {"All paid transfers": ["healthy regular", "fringe, healthy", "injured or returning", "unclassified"], "Healthy regulars": ["healthy regular"],
            "Fringe / out of favour / injured": ["fringe, healthy", "injured or returning"], "  of which fringe, healthy": ["fringe, healthy"],
            "  of which injured or returning": ["injured or returning"]}


def premium(q: pd.DataFrame, col: str) -> dict:
    """Winter against summer: ratio of medians, bootstrapped over players."""
    q = q[q[col].notna()]
    w, y = q["window"].eq("Winter").to_numpy(), q[col].to_numpy(float)
    n = {"n_winter": int(w.sum()), "n_summer": int((~w).sum())}
    if min(n.values()) < 5:
        return n
    s = bootstrap(q["pid"], lambda i: np.array([np.exp(np.median(y[i][w[i]])), np.exp(np.median(y[i][~w[i]])), 100 * (np.exp(np.median(y[i][w[i]]) - np.median(y[i][~w[i]])) - 1),
                                                100 * (np.exp(y[i][w[i]].mean() - y[i][~w[i]].mean()) - 1)]))
    return dict(zip(["median_ratio_winter", "median_ratio_summer", "premium_pct", "premium_pct_geometric_mean"], s)) | n | {
        "small_sample": n["n_winter"] < MIN_CELL, "significant": bool(s[2]["ci95"][0] > 0 or s[2]["ci95"][1] < 0)}


def adjusted_premium(t: pd.DataFrame, col: str) -> dict:
    """Winter effect per state with price, age, position, season and price freshness held fixed, and the test that both states share it."""
    q = t[t[col].notna() & t["state"].ne("unclassified") & t["age"].notna()].copy()
    q["log_mv"], q["reg"] = np.log(q["mv_pre"]), q["state"].eq("healthy regular").astype(float)
    q["winter"] = q["window"].eq("Winter").astype(float)
    q["winter_regular"], q["winter_fringe"] = q["winter"] * q["reg"], q["winter"] * (1 - q["reg"])
    ctl = [one_hot(q["window_season"]), poly(q["age"], 25, 5, 2), one_hot(q["pos"]), q[["log_mv", "reg"]].to_numpy(float) - [15, 0], q[["after_loan"]].to_numpy(float),
           np.log1p(q[["mv_pre_age_days"]].to_numpy(float))]
    pct = lambda e: {"premium_pct": 100 * (np.exp(e["effect"]) - 1), "ci95": [100 * (np.exp(x) - 1) for x in e["ci95"]], "p": e["p"]}
    a, b = ols(q, col, ["winter_regular", "winter_fringe"], ctl), ols(q, col, ["winter_regular", "winter"], ctl)
    return {"healthy regulars": pct(a["winter_regular"]), "fringe / injured": pct(a["winter_fringe"]), "difference regular vs fringe": pct(b["winter_regular"]),
            "all": pct(ols(q, col, ["winter"], ctl)["winter"]), "n": len(q), "n_winter": int(q["winter"].sum()), "r2": a["r2"]}


def fee_validation(t: pd.DataFrame, seasons: tuple[int, int]) -> dict:
    """Did clubs pay more, relative to the listed price, for the players the model called undervalued?"""
    q = t[t["window_season"].between(*seasons) & t["is_regular"].eq(1) & t["mv_pre"].notna() & t["mv_entry_eur"].gt(0)].copy()
    q["gap"], q["log_mv"], q["fee"] = q["opportunity_gap_log"], np.log(q["mv_pre"]), np.log(q["transfer_fee_eur"])
    value, over = q["moneyball_tier"].isin(["Strong Value", "Moderate Value", "Undervalued (below P20)"]), q["moneyball_tier"].isin(["Sell-High", "Moderate Overvalued", "Overvalued (above P80)"])
    q["side"] = np.select([value, over], ["Undervalued", "Overvalued"], "Fair")

    def group(z):
        y = z["log_fee_mv"].to_numpy()
        a, b = bootstrap(z["pid"], lambda i: np.array([np.exp(np.median(y[i])), (y[i] > 0).mean()]))
        return {"n": len(z), "median_fee_to_mv": a, "share_above_mv": b, "small_sample": len(z) < MIN_CELL}
    y, u = q["log_fee_mv"].to_numpy(), q["side"].to_numpy()
    ratio = bootstrap(q["pid"], lambda i: np.array([100 * (np.exp(np.median(y[i][u[i] == "Undervalued"]) - np.median(y[i][u[i] == "Overvalued"])) - 1)]))[0]
    season = [one_hot(q["window_season"]), one_hot(q["window"])]
    ctl = season + [poly(q["age"], 25, 5, 2), one_hot(q["pos"]), one_hot(q["signal_league"]), q[["log_mv"]].to_numpy(float) - 15]
    fee, cand = q["fee"].to_numpy(), {"fair value": np.log(q["fair_value_mid_eur"]).to_numpy(), "price, same date as fair value": np.log(q["mv_entry_eur"]).to_numpy(), "MV_pre": q["log_mv"].to_numpy()}
    names = list(cand)
    E = np.column_stack([fee - cand[k] for k in names])

    def errors(i):
        e = E[i]
        raw, net = np.sqrt((e ** 2).mean(0)), e.std(0)
        return np.r_[raw, net, np.median(np.abs(e), 0), raw[0] - raw[1:], net[0] - net[1:]]
    s = bootstrap(q["pid"], errors)
    q["log_fv"], q["log_mv0"] = np.log(q["fair_value_mid_eur"]), np.log(q["mv_entry_eur"])
    return {"n": len(q), "goalkeepers": int(q["pos"].eq("GK").sum()), "by_side": {k: group(z) for k, z in q.groupby("side")}, "undervalued_vs_overvalued_pct": ratio,
            "by_tier": {k: group(z) for k, z in q.groupby("moneyball_tier") if len(z) >= 5},
            "gap_effect_on_log_fee_to_mv": {"season and window only": ols(q, "log_fee_mv", ["gap"], season), "+ age, position, league, price": ols(q, "log_fee_mv", ["gap"], ctl)},
            "predicting_log_fee": {k: {"rmse": s[i], "rmse_after_removing_mean_bias": s[3 + i], "median_abs_error": s[6 + i], "mean_bias": float(E[:, i].mean())} for i, k in enumerate(names)},
            "fair_value_rmse_minus": {names[1]: {"raw": s[9], "bias_removed": s[11]}, names[2]: {"raw": s[10], "bias_removed": s[12]}},
            "both_in_one_regression": {"with the price of the same date": ols(q, "fee", ["log_fv", "log_mv0"], season), "with MV_pre": ols(q, "fee", ["log_fv", "log_mv"], season)}}


def transfers(d: dict) -> tuple[dict, dict, pd.DataFrame]:
    t, log = clean_transfers(d)
    t = attach_state(attach_values(t, d), d)
    t["state"] = states(t)
    use = lambda s: t[t["window_season"].between(*s) & t["mv_pre"].notna()]
    metrics = {"fee / MV_pre": "log_fee_mv", "fee / fair value": "log_fee_fv"}
    table = lambda q, state: {m: {k: premium(q[state.isin(v)], c) for k, v in SEGMENTS.items()} for m, c in metrics.items()}
    main, wide = use(PRIMARY), use(SECONDARY)
    big5 = pd.DataFrame(d["league_minutes"])[lambda x: x["competition_id"].isin(va.BIG5)][["club_id", "season"]].drop_duplicates()
    seller = pd.MultiIndex.from_frame(main[["from_club_id", "ref_season"]]).isin(pd.MultiIndex.from_frame(big5))
    two = ["Healthy regulars", "Fringe / out of favour / injured"]
    pick = lambda q, state=None: {k: premium(q[(q["state"] if state is None else state).isin(SEGMENTS[k])], "log_fee_mv") for k in two}
    out = {"cleaning": log, "completeness": coverage(d),
           "sample": {"paid_with_price": len(main), "winter": int(main["window"].eq("Winter").sum()), "with_forward_fair_value": int(main["fair_value_mid_eur"].notna().sum()),
                      "unclassified": int(main["state"].eq("unclassified").sum()), "states": main.groupby("window")["state"].value_counts().unstack().to_dict("index"),
                      "median_price_age_days": main.groupby("window")["mv_pre_age_days"].median().to_dict(), "median_fair_value_age_days": main.groupby("window")["fair_value_age_days"].median().to_dict()},
           "definitions": {"winter": "January-February", "summer": "June-September, plus October 2020", "healthy regular": f"played {SHARE:.0%}+ of the club's league minutes before the deal and no active or recent major injury",
                           "major injury": f"{ph.SEVERE_DAYS}+ days lost by the day of the deal, ended at most {RECENT} days before it", "playing share": "winter: running season to the day of the deal; summer: season just ended",
                           "fair value": "last forward prediction closed before the deal: about 3 weeks old in summer, 7 months old in January. The winter figure therefore also contains what happened in the autumn; "
                                         "MV_pre is about 6 weeks old in both windows and is the cleaner comparison"},
           "primary_2022_2024": table(main, main["state"]), "secondary_2018_2024": table(wide, wide["state"]),
           "adjusted_2022_2024": {m: adjusted_premium(main, c) for m, c in metrics.items()}, "adjusted_2018_2024": {"fee / MV_pre": adjusted_premium(wide, "log_fee_mv")},
           "sensitivity_fee_to_mv_2022_2024": {
               **{f"regular = {s:.0%}+ of minutes": pick(main, states(main, s)) for s in (1 / 3, 2 / 3)}, **{f"major injury within {r} days": pick(main, states(main, recent=r)) for r in (90, 365)},
               "2023-24 and 2024-25 only (most complete)": pick(main[main["window_season"].ge(2023)]), "without deals that follow a loan": pick(main[main["after_loan"].eq(0)]), "Big 5 sellers only": pick(main[seller]), "price at least EUR 5m": pick(main[main["mv_pre"].ge(5e6)]),
               "price under EUR 5m": pick(main[main["mv_pre"].lt(5e6)]), "rated players with a fair value only": pick(main[main["fair_value_mid_eur"].notna()])},
           "by_season_fee_to_mv": {int(s): {k: premium(z[z["state"].isin(SEGMENTS[k])], "log_fee_mv") for k in two} for s, z in wide.groupby("window_season")}}
    m = main[main["window"].eq("Winter") & main["state"].ne("unclassified") & main["perf_minutes"].notna() & main["seller_minutes_dated"].notna()]
    out["playing_time_cross_check"] = {"source": "appearances.csv (dated) against player_performances.csv (season total at the selling club, minutes rebuilt), classified winter deals", "winter_deals": len(m), "within_100_minutes": float((m["perf_minutes"] - m["seller_minutes_dated"]).abs().le(100).mean()),
                                       "spearman": float(m["perf_minutes"].corr(m["seller_minutes_dated"], method="spearman")), "median_abs_difference_minutes": float((m["perf_minutes"] - m["seller_minutes_dated"]).abs().median())}
    out["fee_validation_2022_2024"], out["fee_validation_2021_2024"] = fee_validation(t, PRIMARY), fee_validation(t, (2021, 2024))
    return out, lookup(out), t


def lookup(o: dict) -> dict:
    """The small file the Session 5 estimator reads. A premium is `usable` only if its interval excludes zero with 30+ winter deals."""
    rows = []
    for w, k in (("2022-23 to 2024-25", "primary_2022_2024"), ("2018-19 to 2024-25", "secondary_2018_2024")):
        for m, seg in o[k].items():
            for s, r in seg.items():
                if "premium_pct" not in r:
                    continue
                flat = {a: v for c in ("median_ratio_winter", "median_ratio_summer", "premium_pct") for a, v in ((c, r[c]["value"]), (f"{c}_lo95", r[c]["ci95"][0]), (f"{c}_hi95", r[c]["ci95"][1]))}
                rows.append({"period": w, "primary": k.startswith("primary"), "metric": m, "segment": s.strip(), "n_winter": r["n_winter"], "n_summer": r["n_summer"], **flat,
                             "small_sample": r["small_sample"], "usable": bool(r["significant"] and not r["small_sample"])})
    return {"definitions": o["definitions"], "note": "Premium = median winter ratio / median summer ratio - 1, 95% player bootstrap. Paid permanent deals only: loans and free transfers are not in it. "
            "Where usable is false, show the interval and do not apply the premium.", "adjusted_2022_2024": o["adjusted_2022_2024"], "rows": rows}


# ---------------------------------------------------------------------------
# 4. Pre-21 workload
# ---------------------------------------------------------------------------
def u21_panel(d: dict) -> pd.DataFrame:
    """Players with Big 5 minutes in the season they turned 21, followed for the next three seasons whatever became of them.

    Entry depends only on that season, so nobody is in the sample because his later career went well. The last cohort turned 21 in
    2021-22: its third outcome season is 2024-25.
    """
    p = d["master"].merge(d["work"], on=KEY)
    b21 = p["dob"] + pd.DateOffset(years=21)
    p = p[(b21 >= ph.july1(p["season_start"])) & (b21 < ph.july1(p["season_start"] + 1)) & p["season_start"].between(2017, 2021) & p["workload_data_missing"].eq(0)
          & p["mv_entry_eur"].gt(0) & p["macro_pos"].notna()].reset_index(drop=True)
    p["pid"] = p["pid"].astype(int)
    lo, hi = ph.july1(p["season_start"] + 1), ph.july1(p["season_start"] + 4) - DAY
    p["exposure"] = p["pre21_senior_min"]
    p["quartile"] = p.groupby("season_start")["exposure"].transform(lambda s: pd.qcut(s, 4, labels=False)).astype(int) + 1
    p["heavy"], p["log_mv"] = p["quartile"].eq(4).astype(float), np.log(p["mv_entry_eur"])
    p["per_1000"] = p["exposure"] / 1000
    med = d["spells"][d["spells"]["injury_class"].eq("medical")]

    def days(s, a, b):
        k = p[["pid"]].assign(row=p.index, lo=a, hi=b).merge(s, left_on="pid", right_on="player_id")
        new = k["from_date"].between(k["lo"], k["hi"])
        n = ph.window_days(k, k["lo"], k["hi"])
        add = lambda x: x.groupby(k["row"]).sum().reindex(p.index, fill_value=0).to_numpy(float)
        return add(n), add(new), add(new & n.ge(ph.SEVERE_DAYS))
    p["inj_days"], p["injuries"], severe = days(med, lo, hi)
    p["severe"] = (severe > 0).astype(float)
    p["muscle_days"], muscle, _ = days(d["muscle"], lo, hi)
    p["muscle"] = (muscle > 0).astype(float)
    p["inj_before"] = days(med, pd.Series(pd.Timestamp("1970-01-01"), index=p.index), lo - DAY)[0]
    g = p[["pid"]].assign(row=p.index, lo=lo, hi=hi).merge(d["games_missed"], on="pid")
    g = g[g["from_date"].between(g["lo"], g["hi"])]
    end = g["end_date"].fillna(ph.SNAPSHOT)
    inside = ((end.where(end < g["hi"], g["hi"]) - g["from_date"]).dt.days + 1) / ((end - g["from_date"]).dt.days + 1).clip(lower=1)
    p["games_missed"] = (g["games_missed"].fillna(0) * inside).groupby(g["row"]).sum().reindex(p.index, fill_value=0).to_numpy(float)
    sen = d["perf"][d["perf"]["tier"].eq("senior")].groupby(["player_id", "season_start"])["minutes"].sum()
    get = lambda k: sen.reindex(pd.MultiIndex.from_arrays([p["pid"], p["season_start"] + k]), fill_value=0).to_numpy(float)
    p["min_now"], after = p["senior_min_season"], np.column_stack([get(k) for k in (1, 2, 3)])
    p["minutes_after"], p["third_year_low"] = after.mean(1), (after[:, 2] < REG).astype(float)
    p["retention"] = p["minutes_after"] - p["min_now"]
    for k in (1, 3):
        v = value_at(d["values"], p["pid"], ph.july1(p["season_start"] + 1 + k) - DAY, after=ph.july1(p["season_start"] + k) - DAY)
        p[f"growth_{k}y"] = np.log(v["mv"] / p["mv_entry_eur"])
    return p


U21_OUTCOMES = {"inj_days": ("injury days, next 3 seasons", "ols"), "games_missed": ("games missed, next 3 seasons", "ols"), "muscle_days": ("muscle-injury days, next 3 seasons", "ols"),
                "muscle": ("any muscle injury, odds ratio", "logit"), "severe": ("any injury of 60+ days, odds ratio", "logit"), "injuries_per_minute": ("injuries per minute played, ratio", "poisson"),
                "minutes_after": ("senior minutes per season, next 3", "ols"), "retention": ("change in senior minutes per season", "ols"), "third_year_low": ("under 900 minutes in year 3, odds ratio", "logit"),
                "growth_1y": ("log price change after 1 year", "ols"), "growth_3y": ("log price change after 3 years", "ols")}


def u21(d: dict) -> dict:
    p = u21_panel(d)
    controls = lambda q: {"raw": [one_hot(q["season_start"])],
                          "controlled": [one_hot(q["season_start"]), poly(q["age_june30"], 21.5, 1, 1), q[["log_mv"]].to_numpy(float) - 15, one_hot(q["macro_pos"]), one_hot(q["primary_league"])],
                          "controlled + minutes and injuries so far": [one_hot(q["season_start"]), poly(q["age_june30"], 21.5, 1, 1), q[["log_mv"]].to_numpy(float) - 15, one_hot(q["macro_pos"]),
                                                                       one_hot(q["primary_league"]), q[["min_now", "inj_before"]].to_numpy(float) / [1000, 100]]}

    def fit(q, term):
        out = {}
        for y, (label, family) in U21_OUTCOMES.items():
            z = q[q["minutes_after"] > 0] if y == "injuries_per_minute" else q[q[y].notna()]
            off = np.log(3 * z["minutes_after"].to_numpy(float)) if y == "injuries_per_minute" else None
            out[y] = {"reading": label} | {k: {**r[term], "n": r["n"]} for k, c in controls(z).items() for r in [ols(z, "injuries" if off is not None else y, [term], c, family=family, offset=off)]}
        return out
    cols = ["exposure", "log_mv", "age_june30", "inj_days", "games_missed", "muscle_days", "severe", "muscle", "min_now", "minutes_after", "third_year_low", "growth_1y", "growth_3y"]
    p["mv_tercile"] = p.groupby("season_start")["mv_entry_eur"].transform(lambda s: pd.qcut(s, 3, labels=False)).map({0: "low price", 1: "middle price", 2: "high price"})
    strat = {}
    for k, z in p.groupby("mv_tercile"):
        h, y, g = z["heavy"].eq(1).to_numpy(), z["inj_days"].to_numpy(), z["minutes_after"].to_numpy()
        if h.sum() < 10:
            strat[k] = {"n_heavy": int(h.sum()), "n_rest": int((~h).sum()), "small_sample": True, "note": "too few to compare"}
            continue
        s = bootstrap(z["pid"], lambda i: np.array([y[i][h[i]].mean() - y[i][~h[i]].mean(), g[i][h[i]].mean() - g[i][~h[i]].mean()]))
        strat[k] = {"n_heavy": int(h.sum()), "n_rest": int((~h).sum()), "injury_days_difference": s[0], "minutes_per_season_difference": s[1], "small_sample": bool(h.sum() < MIN_CELL)}
    lean = p[p["quartile"].isin([1, 4])]
    return {"design": u21_panel.__doc__, "players": len(p), "by_cohort": p.groupby("season_start").size().to_dict(),
            "top_quartile_starts_at_minutes": p[p["heavy"].eq(1)].groupby("season_start")["exposure"].min().to_dict(),
            "by_quartile": {int(k): {"n": len(z), "median_price_eur": float(z["mv_entry_eur"].median())} | {c: float(z[c].mean()) for c in cols} for k, z in p.groupby("quartile")},
            "top_quartile_vs_rest": fit(p, "heavy"), "top_vs_bottom_quartile": fit(lean, "heavy"), "per_1000_minutes": fit(p, "per_1000"), "inside_price_terciles": strat,
            "price_missing_after_3y": float(p["growth_3y"].isna().mean()), "tests": len(U21_OUTCOMES),
            "limits": ["Seasons 2017-18 to 2024-25 only. Players who turned 21 in 2017-18 to 2021-22 are 23 to 28 on 30 June 2025: burnout at 28 to 30 cannot be observed.",
                       "Outcomes stop three seasons after the season of the 21st birthday.", "National-team minutes are not in the data.",
                       "Price at 21 is partly a result of early minutes; holding it fixed can hide a true effect.", "Injury records are probably more complete for famous players."]}


# ---------------------------------------------------------------------------
# 5. Repeatability, misses, blind spots
# ---------------------------------------------------------------------------
def pairs(t: pd.DataFrame, cols: list[str], group: str) -> pd.DataFrame:
    r = t[t["min"].ge(REG)][KEY + ["primary_club", group, *cols]].rename(columns={group: "group"})
    n = r.merge(r.assign(season_start=r["season_start"] - 1), on=KEY, suffixes=("", "_next"))
    n["pid"], n["moved"] = n["fbref_player_uid"], n["primary_club"].ne(n["primary_club_next"])
    return n[n["group"].eq(n["group_next"])]


def repeatability(d: dict) -> dict:
    """Next-season Spearman between regular seasons of the same player, ranked inside season and position."""
    s = d["shots"].copy()
    s["raw_set_piece_share"] = (s["us_set_piece_xg"] / s["us_npxg"]).where(s["us_np_shots"].ge(10))
    s["finishing_p90"] = 90 * (s["us_np_goals"] - s["us_npxg"]) / s["us_minutes"]
    s = s.merge(d["setp"], on=KEY)
    f = d["out"][d["out"]["prediction_type"].eq("forward_oof")]
    s = s.merge(f[KEY + ["opportunity_gap_log"]], on=KEY, how="left")
    g = d["gk_master"].assign(group="GK")
    gkv = d["gk"][KEY + ["opportunity_gap_log"]]
    blocks = [(pairs(s, c := ["us_set_piece_xg_share", "raw_set_piece_share", "us_set_piece_xg_p90", "us_open_play_xg_p90", "us_headed_xg_p90", "finishing_p90", "dead_ball_sca_share", "open_play_sca_p90",
                              "opportunity_gap_log"], "macro_pos"), c, ""),
              (pairs(g.merge(gkv, on=KEY, how="left"), c := ["psxg_pm_p90", "eb_psxg_pm_p90", "save_pct", "passes_launch_pct", "short_med_att_p90", "launched_cmp_pct", "opa_p90", "avg_dist", "opportunity_gap_log"], "group"), c, "GK ")]
    out = {"continuous": {}}
    for n, cols, tag in blocks:
        for c in cols:
            a, b = c, f"{c}_next"
            m = n[n["moved"]]
            out["continuous"][tag + c] = {"all": spearman_ci(n, a, b, ["season_start", "group"]), "same_club": spearman_ci(n[~n["moved"]], a, b, ["season_start", "group"]),
                                          "new_club": spearman_ci(m, a, b, ["season_start"] if tag else ["season_start", "group"])}
    labels = {"in-possession role": (d["ip"], "ip_role", "ip_group"), "out-of-possession role": (d["oop"], "oop_role", "macro_pos"),
              "GK passing role": (d["gk_roles"].assign(group_="GK"), "in_possession_role", "group_"), "GK sweeping role": (d["gk_roles"].assign(group_="GK"), "out_of_possession_role", "group_")}
    out["roles"] = {}
    for k, (t, c, grp) in labels.items():
        n = pairs(t[t[c].notna()], [c], grp)
        same = n[c].eq(n[f"{c}_next"]).to_numpy(float)
        chance = 0.0
        for _, z in n.groupby("group"):
            a, b = z[c].value_counts(normalize=True), z[f"{c}_next"].value_counts(normalize=True)
            chance += len(z) / len(n) * float((a * b.reindex(a.index).fillna(0)).sum())
        r = lambda q, w: bootstrap(q["pid"], lambda i: w[i].mean(), 1000)[0] | {"n": len(q)}
        mv = n["moved"].to_numpy()
        out["roles"][k] = {"same_label": r(n, same), "by_chance": chance, "same_label_new_club": r(n[mv], same[mv])}
    fits = ip.stability(d["ip"])["by_role"]
    out["in_possession_fit_spearman"] = {v["role"]: {"n": v["pairs"], "spearman": v["spearman"], "n_new_club": v["pairs_new_club"], "spearman_new_club": v["spearman_new_club"]} for v in fits.values()}
    return out


# Every flag uses information up to 30 June 2025 only. In this order, the first one that applies is named as the main cause.
FLAGS = {"stale price": f"Transfermarkt price older than {STALE} days on 30 June: the label is wrong, not necessarily the model", "long absence": "60+ days lost to injury or illness in the season",
         "breakout lag": "price at least doubled in twelve months", "new to the Big 5": "no Big 5 minutes the season before", "club change": "two Big 5 clubs in the season, or another club than the season before",
         "age cliff": "aged 31 or older", "star price": "already priced at EUR 100m or more a year earlier", "thin sample": "under 1,350 minutes, or under 900 the season before"}
NOT_VISIBLE = "nothing visible in the data (contract, clause, role in the squad?)"
# General knowledge, not in the data and not checked here. Contract columns are never read.
OUTSIDE = {"Joan García": "release clause of about EUR 25m reported; the price sits on it", "Martín Zubimendi": "release clause of about EUR 60m reported; the price sits on it"}


def misses(d: dict) -> dict:
    out = {}
    for kind, base in (("out", d["master"]), ("gk", d["gk_master"])):
        p = d[kind]
        p = p[p["season_start"].eq(2024) & p["is_regular"].eq(1) & p["mv_entry_eur"].gt(0)].copy()
        prev = base[base["season_start"].eq(2023)].set_index("fbref_player_uid")
        p["club_before"], p["min_before"] = p["fbref_player_uid"].map(prev["primary_club"]), p["fbref_player_uid"].map(prev["min"]).fillna(0)
        p["error_log"] = np.log(p["mv_entry_eur"]) - p["fair_value_log_p50"]
        p["error_eur"] = p["mv_entry_eur"] - p["fair_value_mid_eur"]
        away = p[["inj_days_season", "illness_days_season"]].fillna(0).sum(axis=1)
        F = pd.DataFrame({"stale price": p["mv_entry_staleness_days"].gt(STALE), "long absence": away.ge(60), "breakout lag": p["mv_entry_eur"].ge(2 * p["mv_prev_eur"]), "new to the Big 5": p["min_before"].eq(0),
                          "club change": p["n_clubs"].gt(1) | (p["club_before"].notna() & p["club_before"].ne(p["primary_club"])), "age cliff": p["age_june30"].ge(31), "star price": p["mv_prev_eur"].ge(1e8),
                          "thin sample": p["min"].lt(1350) | p["min_before"].lt(REG)})[list(FLAGS)]
        # Do the flags explain misses in general, or only the ten that were picked for being misses?
        e = p["error_log"].to_numpy()
        test = {}
        for c in F:
            z = F[c].to_numpy()
            if z.sum() < 5:
                continue
            s = bootstrap(p["pid"], lambda i: np.array([np.abs(e[i][z[i]]).mean() - np.abs(e[i][~z[i]]).mean(), e[i][z[i]].mean() - e[i][~z[i]].mean()]))
            test[c] = {"players": int(z.sum()), "abs_error_with": float(np.abs(e[z]).mean()), "abs_error_without": float(np.abs(e[~z]).mean()), "abs_error_difference": s[0], "signed_error_difference": s[1]}
        p["flags"] = [[c for c in F if r[c]] for r in F.to_dict("records")]
        p["main_cause"], p["outside_knowledge"] = p["flags"].map(lambda f: f[0] if f else NOT_VISIBLE), p["player"].map(OUTSIDE).fillna("")
        p["model_is"] = np.where(p["error_log"] > 0, "too low", "too high")
        keep = ["player", "model_is", "main_cause", "outside_knowledge", "primary_club", "macro_pos", "age_june30", "min", "min_before", "mv_prev_eur", "mv_entry_eur", "fair_value_mid_eur", "error_log", "error_eur", "mv_entry_staleness_days", "flags"]
        fresh = p[p["mv_entry_staleness_days"].le(STALE)]
        top = lambda c, q=p: q.loc[q[c].abs().nlargest(10).index, keep].to_dict("records")
        out["outfield" if kind == "out" else "goalkeepers"] = {"players": len(p), "rmse_log": float(np.sqrt((e ** 2).mean())), "rmse_log_fresh_prices": float(np.sqrt((fresh["error_log"] ** 2).mean())),
                                                               "largest_log": top("error_log"), "largest_log_fresh_prices": top("error_log", fresh), "largest_eur": top("error_eur"),
                                                               "flag_test_all_regulars": test, "outside_every_flag": float((~F.any(axis=1)).mean()), "flag_definitions": FLAGS}
    return out


BLIND_SPOTS = {
    "wages": "No wage data. A cheap fee with a high salary looks like value.",
    "contract years": "Only a July 2026 snapshot exists, which is future information. Clauses and expiring deals cannot be seen, so a price held down by them looks like an opportunity.",
    "international tournaments": "National-team minutes are missing: intl_tournament_minutes is empty in every row, so the effect of a World Cup or Euro on prices could not be tested.",
    "off-ball movement and speed": "No tracking data: runs, pressing distance, positioning (x/y) and sprint speed are missing. Only touches, tackles and recoveries by third are available.",
    "transfermarkt itself": "The backtest target is a crowd estimate. A gap that closes means the crowd moved towards the model, not that a club made money.",
    "loans and free transfers": "Fees exist only for paid permanent deals. Loans, which are common in winter, and free transfers are outside the premium estimate.",
    "add-ons": "Fees are the figures published by Transfermarkt; bonuses, sell-on clauses and swaps are not separated."}


# ---------------------------------------------------------------------------
JOBS = {"alpha": (alpha, ["out", "gk", "master", "values"]),
        "transfers": (transfers, ["out", "gk", "master", "gk_master", "values", "transfers", "clubs", "league_minutes", "fixtures", "appearances", "perf", "spells", "injury_covered"]),
        "u21": (u21, ["master", "work", "values", "perf", "spells", "muscle", "games_missed"]),
        "repeatability": (repeatability, ["shots", "setp", "out", "gk", "gk_master", "gk_roles", "ip", "oop"]), "misses": (misses, ["out", "gk", "master", "gk_master"])}


def run(log: set | None = None) -> dict:
    """The five parts are independent of each other and run side by side."""
    from joblib import Parallel, delayed
    t0 = time.time()
    d = load(log)
    load_raw(d)
    say(f"inputs loaded ({time.time() - t0:.0f}s)")
    x = dict(zip(JOBS, Parallel(4)(delayed(f)({k: d[k] for k in keys}) for f, keys in JOBS.values())))
    say(f"analyses done ({time.time() - t0:.0f}s)")
    fees, table, deals = x["transfers"]
    return {"alpha_backtest": x["alpha"], "transfers": fees, "u21_workload": x["u21"], "repeatability": x["repeatability"], "misses_2024_25": x["misses"], "blind_spots": BLIND_SPOTS,
            "international_minutes_rows_filled": int(d["out"]["intl_tournament_minutes"].notna().sum()), "_lookup": table, "_deals": deals, "_inputs": d}


def plain(x):
    """Numpy scalars to Python, NaN to null: the files must be readable by any JSON parser."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    x = x.item() if hasattr(x, "item") else x
    return None if isinstance(x, float) and not np.isfinite(x) else x


def save(path, obj) -> None:
    path.write_text(json.dumps(plain(obj), indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def ci(x: dict, pct: bool = False, nd: int = 3) -> str:
    k = 100 if pct else 1
    v = x.get("value", x.get("effect", x.get("premium_pct")))
    return f"{k * v:+.{nd}f} [{k * x['ci95'][0]:+.{nd}f}, {k * x['ci95'][1]:+.{nd}f}]"


def report(r: dict) -> None:
    from src.check_roles import show
    T = lambda rows: pd.DataFrame(rows)
    a = r["alpha_backtest"]
    line = lambda k, v: {"group": k, "n": v["n"]} | ({} if "mean_log" not in v else {"age": round(v["median_age"], 1), "price m": round(v["median_price_eur"] / 1e6, 1), "median log": ci(v["median_log"]), "mean log": ci(v["mean_log"]),
                                                      "hit %": ci(v["hit_rate"], True, 1), "vs season": ci(v["mean_log_vs_season"]), "EUR return %": ci(v["eur_return"], True, 1)})
    for k, v in a.items():
        show(f"1. ALPHA, {k}: tiers and gap quintiles (5 = most undervalued)", T([line("all", v["all"]), *(line(x, y) for x, y in v["by_tier"].items()), *(line(f"Q{x}", y) for x, y in v["by_gap_quintile"].items())]))
        print("within-season Spearman", ci(v["spearman_gap_growth_within_season"]), "| quintiles monotone:", v["quintiles_monotone"], "| tiers monotone:", v["tiers_monotone"], "| no new price:", v["without_a_new_price"])
        show(f"{k}: gap coefficient", T([{"controls": x, "gap": ci(y["gap"]), "p": round(y["gap"]["p"], 4), "r2": round(y["r2"], 3), "r2 without": round(y.get("r2_without_gap", np.nan), 3), "n": y["n"]} for x, y in v["regression"].items() if "gap" in y]
                                          + [{"controls": f"{x} {z}", "gap": ci(y["gap"]), "p": round(y["gap"]["p"], 4), "n": y["n"]} for x in ("by_season", "by_age_band") for z, y in v["regression"].get(x, {}).items()]))
        show(f"{k}: breakdown", T([{"cut": f"{c}: {x}", "n value": y["value_tier"]["n"], "all mean": ci(y["all"]["mean_log"]), "value mean": ci(y["value_tier"]["mean_log"]) if "mean_log" in y["value_tier"] else "",
                                   "value hit %": round(100 * y["value_tier"]["hit_rate"]["value"], 1) if "hit_rate" in y["value_tier"] else "", "value - rest": ci(y["value_minus_rest"]["mean_log"]) if "mean_log" in y["value_minus_rest"] else "",
                                   "spearman": ci(y["spearman"], nd=2)} for c, w in v["breakdown"].items() for x, y in w.items()]))
        w = v["fresh_prices_only"]
        show(f"{k}: fresh prices only ({w['stale_removed']} removed, share by tier { {a: round(b, 3) for a, b in w['stale_share_by_tier'].items()} })", T(
            [{"check": "within-season Spearman", "value": ci(w["spearman"])}, {"check": "value - rest", "value": ci(w["value_minus_fair_and_overvalued"]["mean_log"])}]
            + [{"check": f"gap | {a}", "value": ci(b["gap"])} for a, b in w["regression"].items()] + [{"check": f"Q{a} vs season", "value": ci(b["mean_log_vs_season"])} for a, b in w["by_gap_quintile"].items()]
            + [{"check": f"matched {a}", "value": ci(b["mean_log"])} for a, b in w.get("matched_controls", {}).items()] + ([{"check": "stratified", "value": ci(w["stratified_difference"])}] if "stratified_difference" in w else [])))
        show(f"{k}: by season", T([{"season": s, "spearman": ci(y["spearman"], nd=2), "value - rest": ci(y["value_minus_rest"]["mean_log"]) if "mean_log" in y["value_minus_rest"] else "", "n": y["value_minus_rest"]["n_a"]} for s, y in v["by_season"].items()]))
    o = a["outfield"]
    show("1b. STRATEGIES", T([line(k, v) for k, v in o["strategies"].items()]))
    show("differences (mean log, net of season)", T([{"comparison": k, "mean log": ci(v["mean_log"]), "hit pp": ci(v["hit_rate"], True, 1), "n": f"{v['n_a']} / {v['n_b']}"} for k, v in o["strategy_differences"].items()]
                                                     + [{"comparison": f"matched on age, price, position, season: {k}", "mean log": ci(v["mean_log"]), "hit pp": ci(v["hit_rate"], True, 1), "n": v["n"]} for k, v in o["matched_controls"].items()]
                                                     + [{"comparison": "stratified cells", "mean log": ci(o["stratified_difference"]), "n": o["stratified_difference"]["n_strong_value"]},
                                                        {"comparison": "missing price = -50%", "mean log": ci(o["sensitivity_missing_price_counts_as_minus_50pct"]["mean_log"])}]))
    for k in ("strong_value_dummy, all controls", "horse race with the spreadsheet model", "spreadsheet model alone"):
        print(k, {x: ci(y) for x, y in o["regression"][k].items() if isinstance(y, dict)})
    t = r["transfers"]
    print("\ncleaning", t["cleaning"], "\nmissing by season", {k: round(v["missing_share"], 3) for k, v in t["completeness"]["by_season"].items()}, "\nhalf", {k: round(v["missing_share"], 3) for k, v in t["completeness"]["by_season_and_half"].items()})
    print("sample", t["sample"], "\ncross-check", t["playing_time_cross_check"])
    for w in ("fee_validation_2022_2024", "fee_validation_2021_2024"):
        f = t[w]
        show(f"2a. {w} (n = {f['n']}, GK {f['goalkeepers']})", T([{"group": k, "n": v["n"], "median fee/MV": ci(v["median_fee_to_mv"], nd=2), "above MV %": ci(v["share_above_mv"], True, 0)} for k, v in [*f["by_side"].items(), *f["by_tier"].items()]]))
        print("under vs over %", ci(f["undervalued_vs_overvalued_pct"], nd=1), "| gap effect", {k: ci(v["gap"]) + f" p={v['gap']['p']:.4f}" for k, v in f["gap_effect_on_log_fee_to_mv"].items()})
        show("log fee error", T([{"predictor": k, "rmse": ci(v["rmse"]), "bias removed": ci(v["rmse_after_removing_mean_bias"]), "median abs": ci(v["median_abs_error"]), "bias": round(v["mean_bias"], 3)} for k, v in f["predicting_log_fee"].items()]))
        print("FV minus", {k: {a: ci(b) for a, b in v.items()} for k, v in f["fair_value_rmse_minus"].items()}, "\nboth", {k: {x: ci(y) for x, y in v.items() if isinstance(y, dict)} for k, v in f["both_in_one_regression"].items()})
    prem = lambda k, v: {"segment": k, "N winter": v["n_winter"], "N summer": v["n_summer"]} | ({} if "premium_pct" not in v else {"winter": ci(v["median_ratio_winter"], nd=2), "summer": ci(v["median_ratio_summer"], nd=2),
                                                                                                  "premium %": ci(v["premium_pct"], nd=1), "geo mean %": ci(v["premium_pct_geometric_mean"], nd=1)})
    for w in ("primary_2022_2024", "secondary_2018_2024"):
        for m, v in t[w].items():
            show(f"2b. WINTER PREMIUM {w}, {m}", T([prem(a, b) for a, b in v.items()]))
    for w in ("adjusted_2022_2024", "adjusted_2018_2024"):
        show(w, T([{"metric": m, "group": k, "premium %": ci(x, nd=1), "p": round(x["p"], 4), "n": v["n"]} for m, v in t[w].items() for k, x in v.items() if isinstance(x, dict)]))
    show("sensitivity", T([{"check": k, **prem(a, b)} for k, v in t["sensitivity_fee_to_mv_2022_2024"].items() for a, b in v.items()]))
    show("by season", T([{"season": k, **prem(a, b)} for k, v in t["by_season_fee_to_mv"].items() for a, b in v.items()]))
    u = r["u21_workload"]
    show(f"3. U21 WORKLOAD (players {u['players']}, {u['by_cohort']}, top quartile from {u['top_quartile_starts_at_minutes']})", T([{"quartile": k, **{a: round(b, 2) for a, b in v.items()}} for k, v in u["by_quartile"].items()]))
    for k in ("top_quartile_vs_rest", "top_vs_bottom_quartile", "per_1000_minutes"):
        show(k, T([{"outcome": v["reading"], **{c: f"{ci(v[c], nd=2)} p={v[c]['p']:.3f}" for c in ("raw", "controlled", "controlled + minutes and injuries so far")}, "n": v["raw"]["n"]} for v in u[k].values()]))
    show("inside price terciles", T([{"tercile": k, "n": f"{v['n_heavy']}/{v['n_rest']}", **({} if "note" in v else {"days": ci(v["injury_days_difference"], nd=1), "minutes": ci(v["minutes_per_season_difference"], nd=0)})} for k, v in u["inside_price_terciles"].items()]))
    q = r["repeatability"]
    show("4. REPEATABILITY", T([{"signal": k, "all": ci(v["all"], nd=2), "n": v["all"]["n"], "same club": ci(v["same_club"], nd=2), "new club": ci(v["new_club"], nd=2), "n new": v["new_club"]["n"]} for k, v in q["continuous"].items()]))
    show("roles", T([{"role": k, "same label": ci(v["same_label"], True, 0), "chance": round(100 * v["by_chance"]), "new club": ci(v["same_label_new_club"], True, 0), "n": v["same_label"]["n"]} for k, v in q["roles"].items()]))
    for k, v in r["misses_2024_25"].items():
        for c in ("largest_log", "largest_log_fresh_prices", "largest_eur"):
            show(f"MISSES {k} {c} (rmse {v['rmse_log']:.3f})", T(v[c]).round(2))
        show("do the flags explain errors?", T([{"flag": a, "players": b["players"], "|e| with": round(b["abs_error_with"], 3), "without": round(b["abs_error_without"], 3), "diff": ci(b["abs_error_difference"]), "signed": ci(b["signed_error_difference"])} for a, b in v["flag_test_all_regulars"].items()]))


def main() -> None:
    r = run()
    report(r)
    save(PREMIUM_JSON, r["_lookup"])
    old = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.exists() else {}
    save(AUDIT_JSON, old | {k: v for k, v in r.items() if not k.startswith("_")})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_columns", 40)
    main()
