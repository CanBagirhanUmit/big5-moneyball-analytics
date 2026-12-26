"""Goalkeeper market value: small-sample models scored strictly forward on 2020-21 to 2024-25.

Run:  python -m src.gk_valuation        (~1.5 min; needs src.gk_pipeline first)

  gk_valuation_oof   one row per 900+ minute goalkeeper-season 2020-2024: P20 / P50 / P80 from seasons before it

Every model predicts the change from last year's price (as of 30 June t), so shrinking a coefficient to zero means "no change", not "average
keeper". A goalkeeper without that price gets one from a regression fitted in the training window.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import gk_pipeline as gk
from src import player_history as ph
from src import valuation_and_age_curves as va

KEY, REGULAR_MIN, FORWARD = va.KEY, va.REGULAR_MIN, va.FORWARD
SEEDS = 10
ALPHAS = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
LGB = dict(subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=20.0, max_depth=3, num_leaves=6, learning_rate=0.03, n_jobs=1, verbose=-1,
           deterministic=True, force_row_wise=True)
LGB_GRID = [dict(n_estimators=n, min_child_samples=c) for n, c in ((250, 40), (500, 20), (1000, 20), (2000, 20))]
LEAGUES = va.LEAGUES

BASE = ["age_c", "age_c2", "nineties", "log_mv_prev", *[f"league_{x}" for x in LEAGUES]]
PERFORMANCE = [f"eb_{m}" for m in ("psxg_pm_p90", "save_pct", "crosses_stp_pct", "opa_p90", "avg_dist", "passes_launch_pct", "launched_cmp_pct",
                                   "short_med_att_p90", "pass_cmp_pct", "prg_dist_vs_launch")]
LAGS = ["prev_90s", "prev_psxg_pm_p90", "has_prev_season"]
CLUB = ["club_ppg", "club_gd_pg", "club_ucl_stage", "club_uel_stage", "club_uecl_stage"]
INJURY = ["inj_days_season", "inj_days_prev_3y", "severe_inj_count_prev_3y", "injury_data_missing"]
FULL = BASE + ["age_c3", "height_in_cm", "mv_prev_missing", "starts_share"] + CLUB + PERFORMANCE + LAGS + INJURY
AUDIT: dict[str, object] = {}
say = ph.say


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
MASTER = KEY + ["season_label", "player", "primary_club", "primary_league", "club_id", "min", "mp", "starts", "age_june30", "height_in_cm", "mv_entry_eur",
                "mv_entry_staleness_days", "mv_prev_eur", *PERFORMANCE]


def load(log: set | None = None) -> pd.DataFrame:
    con = va.guarded_connect(log)
    try:
        d = pd.read_sql(f"SELECT {', '.join(MASTER)} FROM gk_season_master", con)
        inj = pd.read_sql(f"SELECT {', '.join(KEY + INJURY)} FROM gk_season_injuries", con)
    finally:
        con.close()
    return assemble(d, inj, va.club_seasons(va.load_games()))


def assemble(d: pd.DataFrame, inj: pd.DataFrame, clubs: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(inj, on=KEY, validate="one_to_one").merge(clubs[["season_start", "club_id", *CLUB]], on=["season_start", "club_id"], how="left", validate="many_to_one")
    d["nineties"], d["starts_share"] = d["min"] / 90, d["starts"] / d["mp"].clip(lower=1)
    a = (d["age_june30"] - 28) / 5
    d["age_c"], d["age_c2"], d["age_c3"] = a, a**2, a**3
    for x in LEAGUES:
        d[f"league_{x}"] = d["primary_league"].eq(x).astype(int)
    d["log_mv_prev"] = np.log(d["mv_prev_eur"].where(d["mv_prev_eur"] > 0).astype(float))
    d["mv_prev_missing"] = d["log_mv_prev"].isna().astype(int)
    d["y"] = np.log(d["mv_entry_eur"].where(d["mv_entry_eur"] > 0).astype(float))
    prev = d[KEY + ["nineties", "eb_psxg_pm_p90"]].assign(season_start=d["season_start"] + 1)
    d = d.merge(prev.set_axis(KEY + ["prev_90s", "prev_psxg_pm_p90"], axis=1), on=KEY, how="left", validate="one_to_one")
    d["has_prev_season"] = d["prev_90s"].notna().astype(int)
    d["prev_90s"] = d["prev_90s"].fillna(0)
    reg = d["min"].ge(REGULAR_MIN)
    for c in PERFORMANCE:                                   # against the same season's regulars: definitions and styles drift
        d[c] = d[c] - d[c].where(reg).groupby(d["season_start"]).transform("mean")
    return d.sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
class Window:
    """Training rows of seasons < t and the rows to score. Everything learned here comes from the training rows."""

    def __init__(self, tr: pd.DataFrame, te: pd.DataFrame, anchored: bool = True):
        tr, te = tr.copy(), te.copy()
        # A price for goalkeepers who had none: regression on age, league, minutes and club.
        ok, Z = tr["log_mv_prev"].notna(), lambda q: np.c_[np.ones(len(q)), q[["age_c", "age_c2", "nineties", "club_gd_pg", *[f"league_{x}" for x in LEAGUES[1:]]]].to_numpy(float)]
        beta = np.linalg.lstsq(Z(tr[ok]), tr.loc[ok, "log_mv_prev"].to_numpy(), rcond=None)[0]
        for q in (tr, te):
            q["log_mv_prev"] = q["log_mv_prev"].fillna(pd.Series(Z(q) @ beta, index=q.index))
        self.anchor = (tr["log_mv_prev"], te["log_mv_prev"]) if anchored else (0.0 * tr["y"], 0.0 * te["log_mv_prev"])
        dy = tr["y"] - self.anchor[0]
        # Season effect: prices move for everybody. The next season gets the median past effect, so one COVID markdown does not set it.
        eff = dy.groupby(tr["season_start"]).mean()
        self.level = float(eff.median())
        self.dy = (dy - tr["season_start"].map(eff)).to_numpy()
        self.tr, self.te, self.groups = tr, te, tr["fbref_player_uid"].to_numpy()

    def base(self) -> np.ndarray:
        return self.anchor[1].to_numpy() + self.level


def group_folds(groups: np.ndarray, seed: int, k: int = 5) -> np.ndarray:
    u = np.unique(groups)
    f = dict(zip(np.random.default_rng(seed).permutation(u), np.arange(len(u)) % k))
    return np.array([f[g] for g in groups])


def ridge_fit(X: np.ndarray, y: np.ndarray, Xte: np.ndarray, alpha: float) -> np.ndarray:
    med = np.nanmedian(X, axis=0)
    X, Xte = np.where(np.isnan(X), med, X), np.where(np.isnan(Xte), med, Xte)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    A, B = (X - mu) / sd, (Xte - mu) / sd
    return B @ np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (y - y.mean())) + y.mean()


def lgb_fit(X, y, Xte, params: dict, seed: int, objective: str = "regression", **kw) -> np.ndarray:
    from lightgbm import LGBMRegressor
    return LGBMRegressor(objective=objective, random_state=seed, **LGB, **params, **kw).fit(X, y).predict(Xte)


def fit_seed(w: Window, model: str, features: list[str], seed: int) -> dict:
    """Hyper-parameter by player-grouped CV with this seed's folds, then the point forecast (quantiles too for LightGBM)."""
    import warnings
    warnings.filterwarnings("ignore", message=".*feature names.*")
    X, Xte, f = w.tr[features].to_numpy(float), w.te[features].to_numpy(float), group_folds(w.groups, seed)
    if model == "baseline":
        return {"p50": ridge_fit(X, w.dy, Xte, 1e-6), "param": 0.0}
    grid = ALPHAS if model == "ridge" else LGB_GRID
    one = (lambda a, b, c, p: ridge_fit(a, b, c, p)) if model == "ridge" else (lambda a, b, c, p: lgb_fit(a, b, c, p, seed))
    err = [np.mean(np.concatenate([(w.dy[f == k] - one(X[f != k], w.dy[f != k], X[f == k], p)) ** 2 for k in range(5)])) for p in grid]
    best = grid[int(np.argmin(err))]
    out = {"p50": one(X, w.dy, Xte, best), "param": best}
    if model == "lightgbm":
        out |= {n: lgb_fit(X, w.dy, Xte, best, seed, "quantile", alpha=a) for n, a in (("p20", 0.2), ("p80", 0.8))}
    return out


def forecast(tr: pd.DataFrame, te: pd.DataFrame, model: str, features: list[str], seeds: int, anchored: bool = True) -> pd.DataFrame:
    w = Window(tr, te, anchored)
    r = [fit_seed(w, model, features, s) for s in range(seeds)]
    o = pd.DataFrame({f"s{s}": w.base() + x["p50"] for s, x in enumerate(r)}, index=te.index)
    o["p50"] = o.mean(axis=1)
    for q in ("p20", "p80"):
        o[f"raw_{q}"] = w.base() + np.mean([x[q] for x in r], axis=0) if q in r[0] else o["p50"]
    o.attrs["param"] = [x["param"] for x in r]
    return o


def score_season(d: pd.DataFrame, t: int, model: str, features: list[str], anchored: bool = True, seeds: int = SEEDS) -> pd.DataFrame:
    """Forecast of season t plus [P20, P80]. The interval offsets come from leaving out each past season in turn, so they carry the
    uncertainty about next season's price level as well as the player's own. Season t itself is never used."""
    v = d[d["min"].ge(REGULAR_MIN)]
    past = v[v["season_start"].lt(t) & v["y"].notna()]
    te = v[v["season_start"].eq(t)]
    o = forecast(past, te, model, features, seeds, anchored)
    held = []
    for s in sorted(past["season_start"].unique()):
        h = past["season_start"].eq(s)
        held.append(forecast(past[~h], past[h], model, features, 1 if model == "lightgbm" else 3, anchored).assign(y=past.loc[h, "y"]))
    held = pd.concat(held)
    lo, hi = np.quantile(held["y"] - held["raw_p20"], 0.2), np.quantile(held["y"] - held["raw_p80"], 0.8)
    o["p20"], o["p80"] = np.minimum(o["raw_p20"] + lo, o["p50"]), np.maximum(o["raw_p80"] + hi, o["p50"])
    o["season"], o["param"] = t, str(sorted({str(x) for x in o.attrs["param"]}))
    return o


SPECS = {"Baseline": ("baseline", BASE, True), "Ridge": ("ridge", FULL, True), "LightGBM": ("lightgbm", FULL, True),
         "Ridge without prior price": ("ridge", [f for f in FULL if f not in ("log_mv_prev", "mv_prev_missing")], False),
         "Ridge without goalkeeper metrics": ("ridge", [f for f in FULL if f not in PERFORMANCE + ["prev_psxg_pm_p90"]], True)}


def run_all(d: pd.DataFrame, specs: dict = SPECS, seasons: list[int] = FORWARD) -> dict[str, pd.DataFrame]:
    from joblib import Parallel, delayed
    jobs = [(n, t) for n in specs for t in seasons]
    jobs.sort(key=lambda j: specs[j[0]][0] != "lightgbm")
    res = Parallel(min(10, len(jobs)), batch_size=1)(delayed(score_season)(d, t, *specs[n]) for n, t in jobs)
    return {n: pd.concat([r for (m, _), r in sorted(zip(jobs, res), key=lambda x: x[0]) if m == n]) for n in specs}


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------
def benchmark(d: pd.DataFrame, pred: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict]:
    rows, season = [], {}
    for n, o in pred.items():
        q = o[d.loc[o.index, "y"].notna()]
        y = d.loc[q.index, "y"]
        m = va.metrics(y, q["p50"], q["p20"], q["p80"])
        each = [float(np.sqrt(((q[f"s{s}"] - y) ** 2).mean())) for s in range(SEEDS)]
        rows.append({"model": n, **m, "rmse_seed_mean": float(np.mean(each)), "rmse_seed_sd": float(np.std(each))})
        season[n] = {int(t): {"rmse": va.metrics(y[g.index], g["p50"])["rmse_log"], "coverage": float(y[g.index].between(g["p20"], g["p80"]).mean()), "param": g["param"].iloc[0]}
                     for t, g in q.groupby("season")}
    b = next(iter(pred.values()))
    y, p = d.loc[b.index, "y"], d.loc[b.index, "log_mv_prev"]
    ok = y.notna() & p.notna()
    rows.append({"model": "Last year's price unchanged", **va.metrics(y[ok], p[ok])})
    return pd.DataFrame(rows), season


def paired_bootstrap(d: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, n: int = 2000) -> dict:
    """RMSE(a) - RMSE(b), goalkeepers resampled as clusters."""
    y = d.loc[a.index, "y"]
    e = pd.DataFrame({"u": d.loc[a.index, "fbref_player_uid"], "a": (a["p50"] - y) ** 2, "b": (b["p50"] - y) ** 2}).dropna().groupby("u").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    rng, x = np.random.default_rng(0), e.to_numpy()
    s = np.array([x[rng.integers(0, len(x), len(x))].sum(0) for _ in range(n)])
    diff = np.sqrt(s[:, 0] / s[:, 2]) - np.sqrt(s[:, 1] / s[:, 2])
    t = x.sum(0)
    return {"difference": float(np.sqrt(t[0] / t[2]) - np.sqrt(t[1] / t[2])), "ci_low": float(np.quantile(diff, 0.025)), "ci_high": float(np.quantile(diff, 0.975))}


def age_curve(d: pd.DataFrame, n_boot: int = 500) -> dict:
    """Goalkeepers' own yearly price change by age, net of the season effect; the peak is where it crosses zero. Descriptive, all seasons."""
    q = d[d["min"].ge(REGULAR_MIN) & d["y"].notna() & d["log_mv_prev"].notna()].copy()
    q["dy"] = q["y"] - q["log_mv_prev"]
    # Net of the season but not of the average keeper's own change: subtract the season's deviation from the overall mean.
    q["dy"] -= q.groupby("season_start")["dy"].transform("mean") - q["dy"].mean()
    grid = np.arange(20, 38.01, 0.1)

    def fit(x: pd.DataFrame) -> tuple[np.ndarray, float]:
        c = np.polyfit(x["age_june30"] - 28, x["dy"], 2, w=None)
        v = np.polyval(c, grid - 28)
        below = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0))
        return v, float(grid[below[0] + 1]) if len(below) else np.nan
    v, peak = fit(q)
    who, rng = [g for _, g in q.groupby("fbref_player_uid")], np.random.default_rng(0)
    boot = [fit(pd.concat([who[i] for i in rng.integers(0, len(who), len(who))]))[1] for _ in range(n_boot)]
    band = pd.cut(q["age_june30"], [0, 23, 26, 29, 32, 35, 50], labels=["<=23", "23-26", "26-29", "29-32", "32-35", ">35"])
    return {"transitions": len(q), "peak_age": peak, "ci95": np.nanquantile(boot, [0.025, 0.975]).tolist(),
            "mean_yearly_log_change_by_age": q.groupby(band, observed=True)["dy"].agg(["mean", "size"]).to_dict("index")}


def table(d: pd.DataFrame, pred: dict[str, pd.DataFrame], winner: str) -> pd.DataFrame:
    o = pred[winner]
    t = d.loc[o.index, KEY + ["season_label", "player", "primary_club", "primary_league", "min", "age_june30", "mv_entry_eur", "mv_entry_staleness_days", "mv_prev_eur"]].copy()
    t["model"], t["prediction_type"], t["n_seeds"] = winner, "forward_oof", SEEDS
    for q in ("p20", "p50", "p80"):
        t[f"fair_value_log_{q}"] = o[q]
    t["fair_value_low_eur"], t["fair_value_mid_eur"], t["fair_value_high_eur"] = np.exp(o["p20"]), np.exp(o["p50"]), np.exp(o["p80"])
    t["seed_sd_log"] = o[[f"s{s}" for s in range(SEEDS)]].std(axis=1)
    t["fair_value_no_price_eur"] = np.exp(pred["Ridge without prior price"]["p50"])
    y = d.loc[o.index, "y"]
    t["value_gap_log"] = o["p50"] - y
    t["price_position"] = np.select([y.isna(), y.lt(o["p20"]), y.gt(o["p80"])], ["no current price", "below range", "above range"], "within range")
    return t.sort_values(KEY).reset_index(drop=True)


CHECKS = ["Gianluigi Donnarumma", "Alisson", "David Raya", "Thibaut Courtois", "Joan García"]


def main() -> None:
    t0, reads = time.time(), set()
    d = load(reads)
    pred = run_all(d)
    say(f"forward folds fitted ({time.time() - t0:.0f}s)")
    b, season = benchmark(d, pred)
    main3 = b[b["model"].isin(["Baseline", "Ridge", "LightGBM"])].set_index("model")["rmse_log"]
    winner = main3.idxmin()
    AUDIT["benchmark"], AUDIT["by_season"], AUDIT["winner"] = b.to_dict("records"), season, winner
    AUDIT["rmse_differences"] = {f"{x} minus {y}": paired_bootstrap(d, pred[x], pred[y]) for x, y in
                                 (("Ridge", "Baseline"), ("LightGBM", "Baseline"), ("Ridge", "LightGBM"), ("Ridge", "Ridge without goalkeeper metrics"))}
    AUDIT["age_curve"] = age_curve(d)
    AUDIT["rows"] = {"train_by_season": {t: int((d["season_start"].lt(t) & d["min"].ge(REGULAR_MIN) & d["y"].notna()).sum()) for t in FORWARD}, "features": len(FULL)}
    AUDIT["columns_read"] = sorted(f"{x}.{c}" for x, c in reads if c)
    t = table(d, pred, winner)
    AUDIT["checks_2024_25"] = t[t["season_start"].eq(2024) & t["player"].isin(CHECKS)].to_dict("records")
    va.write_tables({"gk_valuation_oof": (t, "fbref_player_uid, season_start")})
    gk.save_audit({"gk_valuation": AUDIT})
    print(b[["model", "n", "rmse_log", "rmse_seed_mean", "rmse_seed_sd", "mae_log", "r2_log", "spearman", "mdape", "bias_log", "coverage", "below_p20", "above_p80", "mean_width"]].round(3).to_string(index=False))
    print("winner:", winner, "\n", pd.DataFrame({n: {t: f"{x['rmse']:.3f} / {x['coverage']:.0%}" for t, x in s.items()} for n, s in season.items()}).to_string())
    for k in ("rmse_differences", "age_curve", "rows"):
        print(k, AUDIT[k])
    s = t[t["season_start"].eq(2024) & t["player"].isin(CHECKS)]
    print((s.set_index("player")[["primary_club", "age_june30", "mv_prev_eur", "mv_entry_eur", "fair_value_low_eur", "fair_value_mid_eur", "fair_value_high_eur", "fair_value_no_price_eur"]]).round(0).to_string())
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_columns", 40)
    main()
