"""Session 2: Empirical Bayes features, tactical roles, tactical twins, positional conversion.

Run:  python -m src.roles_and_conversion      (needs data/processed/football.db from Session 1)

Stages
  1. EB shrinkage + team-context adjustment -> player_season_features_eb
     + league-season baselines and `*_vs_lg` / `*_lg_pos_pct` columns -> league_season_baselines
  2. PCA + GMM tactical roles               -> player_tactical_roles
  3. Tactical twins                         -> player_tactical_twins
  4. Zone-agnostic conversion model         -> player_conversion_probs
     + outputs/reports/roles_audit.json, conversion_historical_validation.csv

Leakage rules enforced here
  * The SQL whitelist below never reads valuation columns or the July-2026 `tm_players` positions.
  * Every EB prior and team-context slope applied to season t is learned from seasons <= t.
  * Conversion probabilities are out-of-fold with folds grouped by player.
"""
from __future__ import annotations

import itertools
import json
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/football.db"
REPORT_DIR = ROOT / "outputs/reports"
PARQUET_DIR = ROOT / "data/processed"     # git-ignored; the tracked app bundle is written by src.build_app_data
AUDIT_JSON = REPORT_DIR / "roles_audit.json"
VALIDATION_CSV = REPORT_DIR / "conversion_historical_validation.csv"

SEED = 42
REGULAR_MIN = 900
KEY = ["fbref_player_uid", "season_start"]
GROUPS = ["DF", "MF", "FW"]
LEAGUES = ["ENG-Premier League", "ESP-La Liga", "FRA-Ligue 1", "GER-Bundesliga", "ITA-Serie A"]
SHARE_COLS = [f"lg_share_{x}" for x in LEAGUES]     # share of the player's season minutes played in each league

# ---------------------------------------------------------------------------
# Column whitelists. Nothing outside these lists is ever read from the master table.
# ---------------------------------------------------------------------------
ID_COLS = ["fbref_player_uid", "season_start", "season_label", "player", "primary_club", "primary_league",
           "primary_pos", "tm_player_id", "min", "nineties"]
BIO_COLS = ["height_in_cm", "foot"]
LINEUP_COLS = ["lineup_starts", "primary_lineup_position", "position_counts_json"]
STAT_COLS = [
    "gls", "pk", "ast", "npxg", "xag", "sh", "sot", "kp", "sca", "prgp", "prgc", "prgr", "passes_att",
    "passes_cmp", "short_att", "short_cmp", "medium_att", "medium_cmp", "long_att", "long_cmp",
    "touches", "touches_live", "touches_def_3rd", "touches_mid_3rd", "touches_att_3rd", "touches_att_pen",
    "carries", "crosses", "through_balls", "switches", "take_ons_att", "take_ons_succ", "miscontrols",
    "dispossessed", "tkl", "tkl_att_3rd", "tkl_plus_int", "challenges_att", "challenges_tkl", "blocks", "clr",
    "recov", "aerial_won", "aerial_lost", "fls", "fld",
]
MASTER_COLS = ID_COLS + BIO_COLS + LINEUP_COLS + STAT_COLS
FORBIDDEN_PREFIXES = ("mv_", "target_mv", "snapshot_")
FORBIDDEN_COLS = ("position", "sub_position")

# Gamma-Poisson metrics: name -> numerator column (exposure = 90s played).
COUNT_METRICS = {
    "npg": "npg", "ast": "ast", "npxg": "npxg", "xag": "xag", "sh": "sh", "kp": "kp", "sca": "sca",
    "prgp": "prgp", "prgc": "prgc", "prgr": "prgr", "passes_att": "passes_att", "touches": "touches_live",
    "carries": "carries", "crosses": "crosses", "through_balls": "through_balls", "switches": "switches",
    "take_ons_att": "take_ons_att", "miscontrols": "miscontrols", "dispossessed": "dispossessed",
    "tkl_plus_int": "tkl_plus_int", "blocks": "blocks", "clr": "clr", "recov": "recov",
    "aerial_duels": "aerial_duels", "fls": "fls", "fld": "fld",
}
# xG-type metrics are sums of ~0.1-sized shots, not unit counts: metric -> event-count column.
COMPOUND_METRICS = {"npxg": "sh", "xag": "kp"}
# Beta-Binomial metrics: name -> (successes, attempts).
PROP_METRICS = {
    "pass_cmp_pct": ("passes_cmp", "passes_att"), "short_cmp_pct": ("short_cmp", "short_att"),
    "medium_cmp_pct": ("medium_cmp", "medium_att"), "long_cmp_pct": ("long_cmp", "long_att"),
    "sot_pct": ("sot", "sh"), "take_ons_succ_pct": ("take_ons_succ", "take_ons_att"),
    "aerial_won_pct": ("aerial_won", "aerial_duels"), "challenges_tkl_pct": ("challenges_tkl", "challenges_att"),
    "att_pen_touch_share": ("touches_att_pen", "touches_zone"), "att_3rd_tkl_share": ("tkl_att_3rd", "tkl"),
    "carry_prog_share": ("prgc", "prg_actions"),
}
# Dirichlet-Multinomial compositions share one prior strength, so shrunk shares still sum to 1.
COMPOSITIONS = {
    "touches_zone": {"def_3rd_share": "touches_def_3rd", "mid_3rd_share": "touches_mid_3rd",
                     "att_3rd_share": "touches_att_3rd"},
    "pass_len": {"short_share": "short_att", "medium_share": "medium_att", "long_share": "long_att"},
}
DEF_VOLUME = ["tkl_plus_int", "clr", "blocks", "recov"]
BALL_VOLUME = ["touches", "passes_att", "prgp", "sca"]
ADJUSTED = DEF_VOLUME + BALL_VOLUME
CONTEXT = ["ctx_touch_log_ratio", "ctx_xg_logit"]
MIN_SEASONS_WITHIN = 3      # below this the within-player slope is too noisy; use the cross-sectional one
K_FLOOR, K_CAP = 0.05, 200.0  # numeric guard rails only (90s or shots); every bound that binds is logged
K_CAP_TRIALS = 2000.0          # proportions: prior strength is counted in attempts

AUDIT: dict[str, object] = {}


def say(text: str) -> None:
    print(f"  - {text}", flush=True)


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------
def load_master(con: sqlite3.Connection) -> pd.DataFrame:
    bad = [c for c in MASTER_COLS if c.startswith(FORBIDDEN_PREFIXES) or c in FORBIDDEN_COLS]
    if bad:
        raise ValueError(f"forbidden inputs requested: {bad}")
    df = pd.read_sql(f"SELECT {', '.join(MASTER_COLS)} FROM player_season_master", con)
    # Two 1-minute rows have no Opta block at all: zero exposure, so EB returns exactly the prior.
    df["stats_missing"] = df["touches"].isna().astype(int)
    df["exposure_90s"] = np.where(df["stats_missing"] == 1, 0.0, df["min"] / 90.0)
    df[STAT_COLS] = df[STAT_COLS].fillna(0.0)
    df["npg"] = df["gls"] - df["pk"]
    df["aerial_duels"] = df["aerial_won"] + df["aerial_lost"]
    df["touches_zone"] = df[["touches_def_3rd", "touches_mid_3rd", "touches_att_3rd"]].sum(axis=1)
    df["pass_len"] = df[["short_att", "medium_att", "long_att"]].sum(axis=1)
    df["prg_actions"] = df["prgc"] + df["prgp"]
    # One row (1 minute, no Opta block) has no FBref position; MF is the neutral middle group.
    df["pos_group"] = df["primary_pos"].fillna("MF").str[:2]
    return df.sort_values(KEY).reset_index(drop=True)


def load_stints(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT fbref_player_uid, season_start, league, team, playing_time_min AS min, touches_live AS touches,"
        " total_att AS passes, touches_def_3rd AS d3, touches_mid_3rd AS m3, touches_att_3rd AS a3,"
        " team_success_xg_onxg AS onxg, team_success_xg_onxga AS onxga FROM fbref_stints", con)


# ---------------------------------------------------------------------------
# 2. Empirical Bayes
# ---------------------------------------------------------------------------
def _bounded(k: float, cap: float = K_CAP) -> tuple[float, str]:
    if not np.isfinite(k) or k > cap or k <= 0:
        return cap, "cap"
    return (K_FLOOR, "floor") if k < K_FLOOR else (float(k), "")


def event_dispersion(num: np.ndarray, events: np.ndarray, min_events: int = 5) -> dict:
    """Shot-level moments of a compound metric from how player means scatter with event count.

    (mean_i - mu)^2 = tau2 + sigma2 / n_i. Returns sigma2, tau2 and phi = E[x^2] / E[x], the factor by
    which the sampling variance of the per-90 rate differs from a unit-count Poisson.
    """
    ok = events >= min_events
    n, r = events[ok], num[ok] / events[ok]
    mu = num[ok].sum() / n.sum()
    X = np.c_[np.ones(len(n)), 1 / n]
    W = n[:, None]
    tau2, sigma2 = np.linalg.solve((X * W).T @ X, (X * W).T @ ((r - mu) ** 2))
    return {"mu": mu, "tau2": tau2, "sigma2": sigma2, "phi": (sigma2 + mu**2) / mu}


def fit_gamma_poisson(y: np.ndarray, e: np.ndarray, phi: float = 1.0) -> dict:
    """Exposure-weighted method of moments: Var(rate_i) = tau2 + phi * mu / E_i.  k = phi * mu / tau2."""
    ok = e > 0
    y, e = y[ok], e[ok]
    mu = y.sum() / e.sum()
    q = (e * (y / e - mu) ** 2).sum()
    tau2 = (q - (len(y) - 1) * phi * mu) / (e.sum() - (e**2).sum() / e.sum())
    k, bound = _bounded(phi * mu / tau2 if tau2 > 0 else np.inf)
    return {"mu": float(mu), "k": k, "tau2": float(tau2), "phi": float(phi), "bound": bound, "n": int(len(y))}


def fit_beta_binomial(s: np.ndarray, n: np.ndarray) -> dict:
    """Trial-weighted method of moments; k = alpha + beta (prior trials)."""
    ok = n > 0
    s, n = s[ok], n[ok]
    p = s.sum() / n.sum()
    m, total = len(n), n.sum()
    q = (n * (s / n - p) ** 2).sum()
    tau2 = (q - (m - 1) * p * (1 - p)) / (total - (n**2).sum() / total - (m - 1))
    k, bound = _bounded(p * (1 - p) / tau2 - 1 if tau2 > 0 else np.inf, K_CAP_TRIALS)
    return {"mu": float(p), "k": k, "tau2": float(tau2), "bound": bound, "n": int(m)}


def fit_dirichlet(parts: np.ndarray, n: np.ndarray) -> dict:
    """Common prior strength for a composition: pooled moments over its categories."""
    ok = n > 0
    parts, n = parts[ok], n[ok]
    fits = [fit_beta_binomial(parts[:, j], n) for j in range(parts.shape[1])]
    p = np.array([f["mu"] for f in fits])
    tau2 = sum(f["tau2"] for f in fits)
    k, bound = _bounded((p * (1 - p)).sum() / tau2 - 1 if tau2 > 0 else np.inf, K_CAP_TRIALS)
    return {"mu": p.tolist(), "k": k, "tau2": float(tau2), "bound": bound, "n": int(len(n))}


def shrink(y, e, mu: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    y, e = np.asarray(y, float), np.asarray(e, float)
    return (y + k * mu) / (e + k), e / (e + k)


def eb_layer(df: pd.DataFrame, by_group: bool = True) -> tuple[pd.DataFrame, list[dict]]:
    """Shrink every metric. The prior used for season t is learned from seasons <= t only."""
    out = pd.DataFrame(index=df.index, dtype=float)
    priors: list[dict] = []
    group = df["pos_group"] if by_group else pd.Series("ALL", index=df.index)
    for season, g in itertools.product(sorted(df["season_start"].unique()), sorted(group.unique())):
        fit = df[(df["season_start"] <= season) & (group == g)]
        idx = df.index[(df["season_start"] == season) & (group == g)]
        cur = df.loc[idx]

        def put(name: str, family: str, prior: dict, y, e, mu=None) -> None:
            est, w = shrink(y, e, prior["mu"] if mu is None else mu, prior["k"])
            out.loc[idx, f"eb_{name}"], out.loc[idx, f"w_{name}"] = est, w
            row = {"prior_through": int(season), "group": g, "metric": name, "family": family, **prior}
            priors.append(row if mu is None else {**row, "mu": float(mu)})

        for name, col in COUNT_METRICS.items():
            phi = 1.0
            if name in COMPOUND_METRICS:
                phi = event_dispersion(fit[col].values, fit[COMPOUND_METRICS[name]].values)["phi"]
            prior = fit_gamma_poisson(fit[col].values, fit["exposure_90s"].values, phi)
            put(name, "gamma_poisson", prior, cur[col], cur["exposure_90s"])
        for name, (s, n) in PROP_METRICS.items():
            put(name, "beta_binomial", fit_beta_binomial(fit[s].values, fit[n].values), cur[s], cur[n])
        for total, parts in COMPOSITIONS.items():
            prior = fit_dirichlet(fit[list(parts.values())].values, fit[total].values)
            for j, (name, col) in enumerate(parts.items()):
                put(name, "dirichlet_multinomial", prior, cur[col], cur[total], mu=prior["mu"][j])
        # xG per shot: Normal shrinkage, prior strength in shots = sigma2(shot) / tau2(player).
        d = event_dispersion(fit["npxg"].values, fit["sh"].values)
        k, bound = _bounded(d["sigma2"] / d["tau2"] if d["tau2"] > 0 else np.inf)
        put("npxg_per_sh", "normal_shot_level",
            {"mu": d["mu"], "k": k, "tau2": d["tau2"], "phi": d["phi"], "bound": bound, "n": int(len(fit))},
            cur["npxg"], cur["sh"])
    return out, priors


# ---------------------------------------------------------------------------
# 3. Team context
# ---------------------------------------------------------------------------
def team_context(stints: pd.DataFrame) -> pd.DataFrame:
    """Team-season proxies. Outfield rows only, so 10 outfield players = one team-90."""
    t = stints.groupby(["season_start", "league", "team"]).sum(numeric_only=True).reset_index()
    team90 = t["min"] / 90 / 10
    t["team_touches_p90"] = t["touches"] / team90
    t["team_passes_p90"] = t["passes"] / team90
    t["team_att3_share"] = t["a3"] / (t["d3"] + t["m3"] + t["a3"])
    t["team_xg_share"] = t["onxg"] / (t["onxg"] + t["onxga"])
    league = t.groupby(["season_start", "league"])
    lg = league["team_touches_p90"].transform("mean")
    t["ctx_touch_log_ratio"] = np.log(t["team_touches_p90"] / lg)
    t["ctx_xg_logit"] = np.log(t["team_xg_share"] / (1 - t["team_xg_share"]))
    # Opponent touches are not in the data. In a balanced league, own + opponent ~ 2x league mean.
    t["opp_touch_ratio"] = (2 * lg - t["team_touches_p90"]) / lg
    return t


CTX_COLS = ["team_touches_p90", "team_passes_p90", "team_att3_share", "team_xg_share",
            "ctx_touch_log_ratio", "ctx_xg_logit", "opp_touch_ratio"]


def player_context(stints: pd.DataFrame, teams: pd.DataFrame) -> pd.DataFrame:
    """Minute-weighted team context across a player's stints."""
    s = stints[KEY + ["league", "team", "min"]].merge(
        teams[["season_start", "league", "team"] + CTX_COLS], on=["season_start", "league", "team"],
        validate="many_to_one")
    w = s["min"].clip(lower=1)
    num = s[CTX_COLS].mul(w, axis=0).assign(_w=w, **{k: s[k] for k in KEY}).groupby(KEY).sum()
    return num[CTX_COLS].div(num["_w"], axis=0).reset_index()


def _wls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    W = w[:, None]
    return np.linalg.solve((X * W).T @ X, (X * W).T @ y)


def context_adjust(df: pd.DataFrame, eb: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """adj = eb * exp(-beta . context): the rate expected in a league-average team.

    beta is a within-player slope (player fixed effects): how the SAME player's volume moves when the team
    context moves. A cross-sectional slope would also remove talent, because better players join better teams.
    """
    out = pd.DataFrame(index=df.index, dtype=float)
    log: list[dict] = []
    regular = df["min"] >= REGULAR_MIN
    for season, g in itertools.product(sorted(df["season_start"].unique()), GROUPS):
        fit = df[(df["season_start"] <= season) & (df["pos_group"] == g) & regular]
        idx = df.index[(df["season_start"] == season) & (df["pos_group"] == g)]
        X, w, uid = fit[CONTEXT].values, fit["min"].values.astype(float), fit["fbref_player_uid"]
        within = fit["season_start"].nunique() >= MIN_SEASONS_WITHIN
        sw = pd.Series(w, index=fit.index).groupby(uid).transform("sum").values

        def demean(v: np.ndarray) -> np.ndarray:
            return v - pd.Series(v * w, index=fit.index).groupby(uid).transform("sum").values / sw

        for m in ADJUSTED:
            y = np.log(eb.loc[fit.index, f"eb_{m}"].values)
            cross = _wls(np.c_[np.ones(len(X)), X], y, w)[1:]
            beta = _wls(np.c_[demean(X[:, 0]), demean(X[:, 1])], demean(y), w) if within else cross
            out.loc[idx, f"adj_{m}"] = eb.loc[idx, f"eb_{m}"].values * np.exp(-(df.loc[idx, CONTEXT].values @ beta))
            log.append({"fit_through": int(season), "group": g, "metric": m,
                        "slope": "within_player" if within else "cross_sectional",
                        "beta_touch": float(beta[0]), "beta_xg": float(beta[1]),
                        "cross_sectional_beta_touch": float(cross[0]), "cross_sectional_beta_xg": float(cross[1])})
    return out, log


def adjustment_report(df: pd.DataFrame, feats: pd.DataFrame) -> list[dict]:
    rows = []
    r = df["min"] >= REGULAR_MIN
    for m, g in itertools.product(ADJUSTED, GROUPS):
        q = r & (df["pos_group"] == g)
        raw, adj, d = feats.loc[q, f"eb_{m}"], feats.loc[q, f"adj_{m}"], df.loc[q]
        rho = lambda a, b: float(stats.spearmanr(a, b).statistic)
        rows.append({"metric": m, "group": g,
                     "r_touch_before": rho(raw, d["ctx_touch_log_ratio"]),
                     "r_touch_after": rho(adj, d["ctx_touch_log_ratio"]),
                     "r_xg_before": rho(raw, d["ctx_xg_logit"]), "r_xg_after": rho(adj, d["ctx_xg_logit"]),
                     "rank_corr_raw_vs_adj": rho(raw, adj)})
    return rows


def eb_predictive_check(df: pd.DataFrame, feats: pd.DataFrame) -> list[dict]:
    """Does shrinkage predict the same player's NEXT season better than the raw rate? (diagnostic only)"""
    rows = []
    for m in ["npxg", "xag", "sh", "sca", "prgp", "prgc", "tkl_plus_int", "clr", "aerial_duels", "passes_att"]:
        raw = df[COUNT_METRICS[m]] / df["exposure_90s"].replace(0, np.nan)
        cur = df[KEY + ["min"]].assign(raw=raw, eb=feats[f"eb_{m}"])
        nxt = cur.loc[cur["min"] >= REGULAR_MIN, KEY + ["raw"]].rename(columns={"raw": "target"})
        nxt["season_start"] -= 1
        j = cur.merge(nxt, on=KEY).dropna()
        for lo, hi in [(1, 270), (270, 900), (900, 9999)]:
            q = j[(j["min"] >= lo) & (j["min"] < hi)]
            rows.append({"metric": m, "minutes": f"{lo}-{hi if hi < 9999 else 'max'}", "n": len(q),
                         "rmse_raw": float(np.sqrt(((q["raw"] - q["target"]) ** 2).mean())),
                         "rmse_eb": float(np.sqrt(((q["eb"] - q["target"]) ** 2).mean()))})
    return rows


def build_features(df: pd.DataFrame, stints: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (df with team context, feature frame aligned on df.index)."""
    df = df.merge(player_context(stints, team_context(stints)), on=KEY, how="left", validate="one_to_one")
    df = df.merge(league_shares(stints), on=KEY, how="left", validate="one_to_one")
    if df[CTX_COLS + SHARE_COLS].isna().any().any():
        raise ValueError("player-season without team or league context")
    eb, priors = eb_layer(df)
    adj, slopes = context_adjust(df, eb)
    feats = pd.concat([eb, adj], axis=1)
    core = [f"w_{m}" for m in [*COUNT_METRICS, "pass_cmp_pct", "sot_pct", "take_ons_succ_pct", "aerial_won_pct",
                               "challenges_tkl_pct", "npxg_per_sh"]]
    feats["w_composite"] = feats[core].mean(axis=1)
    last = max(p["prior_through"] for p in priors)
    AUDIT["eb_priors"] = {
        "note": "k in 90s (gamma_poisson), attempts (beta_binomial / dirichlet) or shots (normal_shot_level); "
                "season t uses the prior learned from seasons <= t",
        "full_window": [p for p in priors if p["prior_through"] == last],
        "expanding_windows": [{x: p[x] for x in ("prior_through", "group", "metric", "mu", "k", "bound")}
                              for p in priors if p["prior_through"] != last],
        "bounds_hit": [p for p in priors if p["bound"]],
    }
    AUDIT["team_adjustment"] = {"slopes": slopes, "effect": adjustment_report(df, feats)}
    AUDIT["eb_next_season_rmse"] = eb_predictive_check(df, feats)
    say(f"EB: {len(priors)} priors, {len(AUDIT['eb_priors']['bounds_hit'])} hit a numeric bound")
    return df, feats


# ---------------------------------------------------------------------------
# 3b. League-season baselines
# ---------------------------------------------------------------------------
ALL_POSITIONS = "ALL"
PCT_METRICS = [f"eb_{m}_p90" for m in ("npg", "npxg", "xag", "sh", "kp", "sca", "prgp", "prgc", "prgr", "touches",
                                       "passes_att", "crosses", "take_ons_att", "tkl_plus_int", "clr", "blocks", "recov",
                                       "aerial_duels", "fld")]
PCT_METRICS += ["eb_npxg_per_sh", "eb_pass_cmp_pct", "eb_take_ons_succ_pct", "eb_aerial_won_pct",
                "eb_challenges_tkl_pct"] + [f"adj_{m}_p90" for m in ADJUSTED]


def league_shares(stints: pd.DataFrame) -> pd.DataFrame:
    """Share of each player-season's minutes per league: 1 and 0 for almost everyone, split for winter movers."""
    m = stints.assign(w=stints["min"].clip(lower=1).astype(float)).pivot_table(index=KEY, columns="league", values="w", aggfunc="sum",
                                                                 fill_value=0.0)
    unknown = set(m.columns) - set(LEAGUES)
    if unknown:
        raise ValueError(f"unknown leagues: {unknown}")
    m = m.reindex(columns=LEAGUES, fill_value=0.0)
    return m.div(m.sum(axis=1), axis=0).set_axis(SHARE_COLS, axis=1).reset_index()


def league_season_mean(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Every row's own baseline: the mean of that season's regulars in his league, weighted by minutes played there.

    A player who used two leagues gets the two baselines mixed by his minutes. Only rows of the same season
    enter a baseline, so no other season, past or future, can move it.
    """
    V, W = X.to_numpy(float), df[SHARE_COLS].to_numpy(float)
    minutes = W * df["min"].where(df["min"].ge(REGULAR_MIN), 0).to_numpy(float)[:, None]
    out = np.empty_like(V)
    for t in df["season_start"].unique():
        q = df["season_start"].eq(t).to_numpy()
        w = minutes[q]
        out[q] = W[q] @ ((w.T @ V[q]) / w.sum(0)[:, None])
    return pd.DataFrame(out, index=X.index, columns=X.columns)


def centre(X: pd.DataFrame, df: pd.DataFrame, how: str) -> pd.DataFrame:
    """'season': minus the season's regular mean. 'league_season': minus the player's own league-season mean."""
    if how == "none":
        return X
    if how == "season":
        mean = X[df["min"] >= REGULAR_MIN].groupby(df["season_start"]).mean()
        return X - mean.loc[df["season_start"]].values
    if how == "league_season":
        return X - league_season_mean(X, df)
    raise ValueError(how)


def tracked_metrics(table: pd.DataFrame) -> list[str]:
    return [c for c in table if c.startswith(("eb_", "adj_")) and not c.endswith(("_vs_lg", "_lg_pos_pct"))]


def league_season_baselines(table: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """One row per season x league x (ALL or macro-position): minute-weighted mean and SD over regulars.

    Weights are minutes played in that league, so a winter mover counts in both leagues, in proportion.
    """
    cols, reg = tracked_metrics(table), df["min"].ge(REGULAR_MIN).to_numpy()
    V, macro, season = table[cols].to_numpy(float), df["macro_pos"].to_numpy(object), df["season_start"].to_numpy()
    minutes, rows = df[SHARE_COLS].to_numpy(float) * df["min"].to_numpy(float)[:, None], []
    for t, (j, league), scope in itertools.product(sorted(set(season)), enumerate(LEAGUES), [ALL_POSITIONS] + MACRO):
        w = np.where(reg & (season == t) & ((scope == ALL_POSITIONS) | (macro == scope)), minutes[:, j], 0.0)
        q = w > 0
        mean = w[q] @ V[q] / w.sum()
        sd = np.sqrt(w[q] @ (V[q] - mean) ** 2 / w.sum())
        rows.append({"season_start": int(t), "primary_league": league, "macro_pos_or_all": scope, "n_players": int(q.sum()),
                     "minutes": float(w.sum()), **{f"{c}_mean": x for c, x in zip(cols, mean)},
                     **{f"{c}_sd": x for c, x in zip(cols, sd)}})
    return pd.DataFrame(rows)


def league_relative(table: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """`*_vs_lg` = metric minus the player's league-season mean (same unit as the metric; signed).
    `*_lg_pos_pct` = percentile (0-100, ties at mid-rank) among the regulars of his league, season and macro-position.

    Players under 900 minutes are placed on the regulars' scale. Without a macro-position the whole league is the
    reference (`lg_pos_pct_scope` = ALL). Two leagues in one season: both values are mixed by minutes.
    """
    cols = tracked_metrics(table)
    vs = centre(table[cols], df, "league_season").add_suffix("_vs_lg")
    V, share = table[PCT_METRICS].to_numpy(float), df[SHARE_COLS].to_numpy(float)
    scope = df["macro_pos"].fillna(ALL_POSITIONS).to_numpy(object)
    reg, season = df["min"].ge(REGULAR_MIN).to_numpy(), df["season_start"].to_numpy()
    home = df["primary_league"].to_numpy(object)
    pct = np.zeros_like(V)
    for t, (j, league), s in itertools.product(sorted(set(season)), enumerate(LEAGUES), [ALL_POSITIONS] + MACRO):
        rows = np.flatnonzero((season == t) & (scope == s) & (share[:, j] > 0))
        ref = reg & (season == t) & (home == league) & ((s == ALL_POSITIONS) | (scope == s))
        if len(rows):
            for k in range(V.shape[1]):
                r = np.sort(V[ref, k])
                rank = (np.searchsorted(r, V[rows, k], "left") + np.searchsorted(r, V[rows, k], "right")) / 2
                pct[rows, k] += share[rows, j] * 100 * rank / len(r)
    pct = pd.DataFrame(pct, index=table.index, columns=[f"{c}_lg_pos_pct" for c in PCT_METRICS])
    return pd.concat([vs, pct], axis=1).assign(
        lg_pos_pct_scope=scope, multi_league_season=(share > 0).sum(axis=1) // 2)


# ---------------------------------------------------------------------------
# 4. Style space
# ---------------------------------------------------------------------------
# feature -> (source column, transform, human label). Rates are sqrt-scaled (variance-stabilising for counts).
STYLE = {
    "def_3rd_share": ("eb_def_3rd_share", "id", "Own-third touch share"),
    "att_3rd_share": ("eb_att_3rd_share", "id", "Final-third touch share"),
    "att_pen_share": ("eb_att_pen_touch_share", "sqrt", "Box touch share"),
    "touches": ("adj_touches", "sqrt", "Touch volume (adj)"),
    "short_share": ("eb_short_share", "id", "Short-pass share"),
    "long_share": ("eb_long_share", "id", "Long-pass share"),
    "pass_cmp_pct": ("eb_pass_cmp_pct", "id", "Pass completion"),
    "prgp": ("adj_prgp", "sqrt", "Progressive passes (adj)"),
    "prgc": ("eb_prgc", "sqrt", "Progressive carries"),
    "prgr": ("eb_prgr", "sqrt", "Progressive receptions"),
    "sh": ("eb_sh", "sqrt", "Shot volume"),
    "npxg_per_sh": ("eb_npxg_per_sh", "id", "Shot quality (npxG/sh)"),
    "xag": ("eb_xag", "sqrt", "Expected assists"),
    "sca": ("adj_sca", "sqrt", "Shot creation (adj)"),
    "crosses": ("eb_crosses", "sqrt", "Crossing"),
    "take_ons_att": ("eb_take_ons_att", "sqrt", "Take-on volume"),
    "take_ons_succ_pct": ("eb_take_ons_succ_pct", "id", "Take-on success"),
    "tkl_plus_int": ("adj_tkl_plus_int", "sqrt", "Tackles + interceptions (adj)"),
    "att_3rd_tkl_share": ("eb_att_3rd_tkl_share", "sqrt", "High-press tackle share"),
    "clr": ("adj_clr", "sqrt", "Clearances (adj)"),
    "blocks": ("adj_blocks", "sqrt", "Blocks (adj)"),
    "recov": ("adj_recov", "sqrt", "Recoveries (adj)"),
    "aerial_duels": ("eb_aerial_duels", "sqrt", "Aerial duel volume"),
    "aerial_won_pct": ("eb_aerial_won_pct", "id", "Aerial success"),
}
STYLE_FEATURES = list(STYLE)
STYLE_LABELS = {f: s[2] for f, s in STYLE.items()}


# Chosen in src/league_calibration.py. League-season centring made the roles much less reproducible (mean seed ARI
# 0.93 -> 0.77) and twins slightly worse, but lowered the conversion log-loss.
STYLE_CENTRE = "season"
CONV_CENTRE = "league_season"


def style_matrix(df: pd.DataFrame, feats: pd.DataFrame, how: str | None = None) -> pd.DataFrame:
    """Style features centred without looking at any other season.

    Opta definitions drift (recoveries per 90 fall from 5.2 to 4.0 by 2024-25); every option removes that.
    """
    X = pd.DataFrame({f: np.sqrt(feats[c]) if t == "sqrt" else feats[c] for f, (c, t, _) in STYLE.items()})
    return centre(X, df, how or STYLE_CENTRE)


# ---------------------------------------------------------------------------
# 5. Macro-positions and line-up history
# ---------------------------------------------------------------------------
MACRO = ["CB", "FB", "DM_CM", "AM_W", "CF"]
POSITION_TO_MACRO = {
    "Centre-Back": "CB", "Sweeper": "CB",
    "Left-Back": "FB", "Right-Back": "FB", "Left Wing-Back": "FB", "Right Wing-Back": "FB",
    "Defensive Midfield": "DM_CM", "Central Midfield": "DM_CM",
    "Attacking Midfield": "AM_W", "Left Midfield": "AM_W", "Right Midfield": "AM_W",
    "Left Winger": "AM_W", "Right Winger": "AM_W", "Second Striker": "AM_W",
    "Centre-Forward": "CF",
}
WIDE_MID = ["Left Midfield", "Right Midfield"]
FALLBACK_MIN_PURITY = 0.80    # an FBref label counts as unambiguous only if >= 80% of its starters agree
SECONDARY_MIN_PROB = 0.25
ALREADY_PLAYED_STARTS = 3


def macro_counts(js: str | None) -> dict[str, int]:
    out = dict.fromkeys(MACRO, 0)
    for pos, n in json.loads(js or "{}").items():
        out[POSITION_TO_MACRO[pos]] += n      # KeyError = a new, unmapped string: fail loudly
    return out


def add_macro_positions(df: pd.DataFrame, con: sqlite3.Connection, wingbacks_as_fb: bool = True) -> pd.DataFrame:
    """macro_pos from this season's line-ups, plus starts per macro-position this season and to date.

    Transfermarkt has no wing-back label and files 3-5-2 wing-backs as Left/Right Midfield. Those whom FBref
    lists as defenders first that season are FB; wingbacks_as_fb=False keeps the literal line-up mapping.
    """
    df = df.copy()
    pos = df["primary_lineup_position"]
    unmapped = set(pos.dropna()) - set(POSITION_TO_MACRO)
    if unmapped:
        raise ValueError(f"unmapped line-up positions: {unmapped}")
    df["macro_pos"] = pos.map(POSITION_TO_MACRO)
    df["macro_pos_source"] = np.where(pos.notna(), "lineup", "unresolved")
    purity = pd.crosstab(df["primary_pos"], df["macro_pos"], normalize="index")
    clean = {p: r.idxmax() for p, r in purity.iterrows() if r.max() >= FALLBACK_MIN_PURITY}
    fb = pos.isna() & df["primary_pos"].isin(clean)
    df.loc[fb, "macro_pos"] = df.loc[fb, "primary_pos"].map(clean)
    df.loc[fb, "macro_pos_source"] = "fbref_fallback"
    df["wingback_flag"] = (pos.isin(WIDE_MID) & df["pos_group"].eq("DF")).astype(int)

    lu = pd.read_sql("SELECT player_id, season_start, position_counts_json FROM tm_season_lineups"
                     " WHERE season_start <= 2024", con)
    lu = lu[lu["player_id"].isin(df["tm_player_id"].dropna())].sort_values(["player_id", "season_start"])
    c = pd.DataFrame(lu["position_counts_json"].map(macro_counts).tolist(), index=lu.index)
    season = c.add_prefix("starts_")
    todate = c.groupby(lu["player_id"]).cumsum().add_prefix("todate_")
    hist = pd.concat([lu[["player_id", "season_start"]], season, todate], axis=1)
    df = df.merge(hist, left_on=["tm_player_id", "season_start"], right_on=["player_id", "season_start"],
                  how="left", validate="many_to_one").drop(columns="player_id")
    if not wingbacks_as_fb:
        return df
    df = _relabel_wingbacks(df)
    AUDIT["macro_position"] = {
        "wingback_rule": "Left/Right Midfield + FBref defender first -> FB (label and that season's wide-midfield starts)",
        "wingbacks_relabelled": int(df["wingback_flag"].sum()),
        "map": POSITION_TO_MACRO, "fallback_labels": clean,
        "fallback_purity": purity.max(axis=1).round(3).to_dict(),
        "counts": pd.crosstab(df["macro_pos"].fillna("unresolved"), df["macro_pos_source"]).to_dict(),
        "regulars_wingbacks_relabelled": int((df["wingback_flag"].eq(1) & df["min"].ge(REGULAR_MIN)).sum()),
        "regulars_wide_midfield_total": int((pos.isin(WIDE_MID) & df["min"].ge(REGULAR_MIN)).sum()),
    }
    return df


def _relabel_wingbacks(df: pd.DataFrame) -> pd.DataFrame:
    """Defender-first Left/Right Midfielders become FB, and so do those seasons' wide-midfield starts."""
    d = df.copy()
    wb = d["wingback_flag"].eq(1)
    d.loc[wb, "macro_pos"] = "FB"
    counts = d["position_counts_json"].map(lambda s: sum(json.loads(s or "{}").get(p, 0) for p in WIDE_MID)
                                           if isinstance(s, str) else 0)
    moved = counts.where(d["pos_group"].eq("DF"), 0)
    todate = moved.groupby(d["fbref_player_uid"]).cumsum()    # rows are sorted by (uid, season)
    for a, m in (("starts", moved), ("todate", todate)):
        d[f"{a}_FB"] += m
        d[f"{a}_AM_W"] -= m
    return d


# ---------------------------------------------------------------------------
# 6. Zone-agnostic conversion features
# ---------------------------------------------------------------------------
ZONE_TOKENS = ("3rd", "third", "_pen", "cpa", "ppa", "1_3", "zone", "crosses")
CONV_EB = ["short_cmp_pct", "medium_cmp_pct", "long_cmp_pct", "long_share", "short_share", "challenges_tkl_pct",
           "aerial_won_pct", "aerial_duels", "take_ons_succ_pct", "take_ons_att", "prg_carry_share_of_carries",
           "dispossessed_per_touch", "miscontrol_per_touch", "prg_pass_share_of_passes", "xag_per_100_passes",
           "sca_per_100_touches", "npxg_per_sh", "sot_pct", "tkl_int_per_opp_touch", "recov", "fls", "fld"]
CONV_BIO = ["height_in_cm", "height_missing", "foot_left", "foot_right", "foot_both"]
CONV_FEATURES = CONV_EB + CONV_BIO


def conversion_features(df: pd.DataFrame, by_group: bool = False, how: str | None = None) -> pd.DataFrame:
    """Skill / execution / intensity / physique only.

    Priors here are POOLED over positions. A position-group prior would leak the label: a centre-back with
    three shots would get exactly the defender prior for sot%, telling the model where he is listed.
    """
    raw = [
        ("short_cmp_pct", "bb", "short_cmp", "short_att"), ("medium_cmp_pct", "bb", "medium_cmp", "medium_att"),
        ("long_cmp_pct", "bb", "long_cmp", "long_att"), ("long_share", "bb", "long_att", "pass_len"),
        ("short_share", "bb", "short_att", "pass_len"),
        ("challenges_tkl_pct", "bb", "challenges_tkl", "challenges_att"),
        ("aerial_won_pct", "bb", "aerial_won", "aerial_duels"), ("aerial_duels", "gp", "aerial_duels", "exposure_90s"),
        ("take_ons_succ_pct", "bb", "take_ons_succ", "take_ons_att"),
        ("take_ons_att", "gp", "take_ons_att", "exposure_90s"),
        ("prg_carry_share_of_carries", "bb", "prgc", "carries"),
        ("dispossessed_per_touch", "bb", "dispossessed", "touches_live"),
        ("miscontrol_per_touch", "bb", "miscontrols", "touches_live"),
        ("prg_pass_share_of_passes", "bb", "prgp", "passes_att"),
        ("xag_per_100_passes", "kp", "xag", "passes_100"), ("sca_per_100_touches", "gp", "sca", "touches_100"),
        ("npxg_per_sh", "shot", "npxg", "sh"), ("sot_pct", "bb", "sot", "sh"),
        ("tkl_int_per_opp_touch", "gp", "tkl_plus_int", "opp_exposure"),
        ("recov", "gp", "recov", "exposure_90s"), ("fls", "gp", "fls", "exposure_90s"),
        ("fld", "gp", "fld", "exposure_90s"),
    ]
    d = df.assign(passes_100=df["passes_att"] / 100, touches_100=df["touches_live"] / 100,
                  opp_exposure=df["exposure_90s"] * df["opp_touch_ratio"])
    grp = d["pos_group"] if by_group else pd.Series("ALL", index=d.index)
    X = pd.DataFrame(index=d.index, columns=CONV_EB, dtype=float)
    for season, g in itertools.product(sorted(d["season_start"].unique()), sorted(grp.unique())):
        fit, idx = d[(d["season_start"] <= season) & (grp == g)], d.index[(d["season_start"] == season) & (grp == g)]
        for name, fam, num, den in raw:
            y, e = fit[num].values.astype(float), fit[den].values.astype(float)
            if fam == "bb":
                p = fit_beta_binomial(y, e)
            elif fam == "shot":
                s = event_dispersion(y, e)
                p = {"mu": s["mu"], "k": _bounded(s["sigma2"] / s["tau2"] if s["tau2"] > 0 else np.inf)[0]}
            else:
                phi = event_dispersion(y, fit["kp"].values)["phi"] if fam == "kp" else 1.0
                p = fit_gamma_poisson(y, e, phi)
            X.loc[idx, name] = shrink(d.loc[idx, num], d.loc[idx, den], p["mu"], p["k"])[0]
    for c in ["aerial_duels", "take_ons_att", "xag_per_100_passes", "sca_per_100_touches", "recov", "fls", "fld",
              "tkl_int_per_opp_touch", "dispossessed_per_touch", "miscontrol_per_touch"]:
        X[c] = np.sqrt(X[c])
    regular = d["min"] >= REGULAR_MIN
    X = centre(X, d, how or CONV_CENTRE)               # definition drift (and league style, if adopted)
    X["height_missing"] = d["height_in_cm"].isna().astype(float)
    X["height_in_cm"] = d["height_in_cm"].fillna(d.loc[regular, "height_in_cm"].median())
    for f in ("left", "right", "both"):
        X[f"foot_{f}"] = d["foot"].eq(f).astype(float)     # unknown foot = all zeros
    leaks = [c for c in CONV_FEATURES if any(t in c for t in ZONE_TOKENS)]
    if leaks:
        raise ValueError(f"zone features in conversion set: {leaks}")
    return X[CONV_FEATURES]


# ---------------------------------------------------------------------------
# 7. Conversion model
# ---------------------------------------------------------------------------
N_FOLDS = 5
LGB_PARAMS = dict(objective="multiclass", n_estimators=350, learning_rate=0.04, num_leaves=15,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                  random_state=SEED, n_jobs=1, verbose=-1)


def make_model(kind: str):
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=3.0, max_iter=2000))
    return LGBMClassifier(**LGB_PARAMS)


def player_folds(uid: pd.Series) -> np.ndarray:
    from sklearn.model_selection import GroupKFold
    fold = np.empty(len(uid), int)
    for f, (_, te) in enumerate(GroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(uid, groups=uid)):
        fold[te] = f
    return fold


def temperature(P: np.ndarray, T: float) -> np.ndarray:
    L = np.log(np.clip(P, 1e-12, 1)) / T
    L -= L.max(axis=1, keepdims=True)
    e = np.exp(L)
    return e / e.sum(axis=1, keepdims=True)


def fit_predict(kind: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, Xte: np.ndarray):
    """Fit, calibrate with one temperature learned on inner player-grouped folds, predict."""
    from sklearn.model_selection import GroupKFold
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    inner = np.zeros((len(y), len(MACRO)))
    for tr, te in GroupKFold(3).split(X, y, groups):
        inner[te] = make_model(kind).fit(X[tr], y[tr]).predict_proba(X[te])
    nll = lambda T: -np.log(np.clip(temperature(inner, T)[np.arange(len(y)), y], 1e-12, 1)).mean()
    T = float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x)
    return temperature(make_model(kind).fit(X, y).predict_proba(Xte), T), T


def grouped_probs(kind: str, X: pd.DataFrame, df: pd.DataFrame, as_of: bool, n_jobs: int = -2):
    """Out-of-fold probabilities for every row. as_of=True also drops every season after the scored one."""
    from joblib import Parallel, delayed
    fold = player_folds(df["fbref_player_uid"])
    season, uid = df["season_start"].values, df["fbref_player_uid"].values
    train_ok = (df["min"].ge(REGULAR_MIN) & df["macro_pos_source"].eq("lineup")).values
    y = df["macro_pos"].map({m: i for i, m in enumerate(MACRO)}).fillna(-1).astype(int).values
    V = X.values.astype(float)
    tasks = []
    for f in range(N_FOLDS):
        for t in (sorted(set(season)) if as_of else [None]):
            tr = train_ok & (fold != f) & ((season <= t) if as_of else True)
            te = (fold == f) & ((season == t) if as_of else True)
            assert not set(uid[tr]) & set(uid[te]), "player leaks across folds"
            tasks.append((tr, te))
    res = Parallel(n_jobs)(delayed(fit_predict)(kind, V[tr], y[tr], uid[tr], V[te]) for tr, te in tasks)
    P = np.zeros((len(df), len(MACRO)))
    for (_, te), (p, _) in zip(tasks, res):
        P[te] = p
    return P, [r[1] for r in res], fold


def score_probs(P: np.ndarray, df: pd.DataFrame) -> dict:
    from sklearn.metrics import f1_score, log_loss
    ok = (df["min"].ge(REGULAR_MIN) & df["macro_pos_source"].eq("lineup")).values
    y, p = df.loc[ok, "macro_pos"].map({m: i for i, m in enumerate(MACRO)}).values.astype(int), P[ok]
    onehot, conf, hit = np.eye(len(MACRO))[y], p.max(1), p.argmax(1) == y
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum((bins == b).mean() * abs(conf[bins == b].mean() - hit[bins == b].mean()) for b in np.unique(bins))
    prior = onehot.mean(0)
    return {"n": int(ok.sum()), "log_loss": float(log_loss(y, p, labels=range(5))),
            "log_loss_base_rate": float(-(prior * np.log(prior)).sum()),
            "macro_f1": float(f1_score(y, p.argmax(1), average="macro")), "accuracy": float(hit.mean()),
            "brier": float(((p - onehot) ** 2).sum(1).mean()), "ece_top_label": float(ece),
            "f1_by_class": dict(zip(MACRO, f1_score(y, p.argmax(1), average=None).round(3).tolist()))}


# ---------------------------------------------------------------------------
# 8. Real-world switch validation
# ---------------------------------------------------------------------------
def switch_pairs(df: pd.DataFrame, P: np.ndarray) -> pd.DataFrame:
    """One row per regular season pair (t, t+1) with the season-t probabilities and both line-up mixes."""
    share = df[[f"starts_{m}" for m in MACRO]].div(df[[f"starts_{m}" for m in MACRO]].sum(axis=1), axis=0)
    share.columns = [f"share_{m}" for m in MACRO]
    cols = KEY + ["player", "season_label", "primary_club", "min", "macro_pos", "wingback_flag",
                  "primary_lineup_position", "position_counts_json"]
    a = pd.concat([df[cols + [f"todate_{m}" for m in MACRO]], share,
                   pd.DataFrame(P, index=df.index, columns=[f"p_{m}" for m in MACRO])], axis=1)
    a = a[df["min"].ge(REGULAR_MIN) & df["macro_pos_source"].eq("lineup")]
    b = a[cols + [c for c in share]].copy()
    b["season_start"] -= 1
    j = a.merge(b, on=KEY, suffixes=("", "_next")).reset_index(drop=True)
    pick = lambda prefix, who, suffix="": np.array(
        [j.at[i, f"{prefix}_{m}{suffix}"] for i, m in enumerate(j[who])], float)
    j["changed_label"] = j["macro_pos"] != j["macro_pos_next"]
    j["share_new_t"], j["share_new_t1"] = pick("share", "macro_pos_next"), pick("share", "macro_pos_next", "_next")
    j["share_old_t"] = pick("share", "macro_pos")
    j["prior_starts_new"] = pick("todate", "macro_pos_next")
    # Same player, same job, new label is not a conversion: (a) the same Left/Right Midfield slot in both
    # seasons while FBref's listing order flips; (b) literal mapping only: full-back <-> wing-back.
    j["formation_only"] = j["changed_label"] & (
        (j["primary_lineup_position"].isin(WIDE_MID) & j["primary_lineup_position_next"].isin(WIDE_MID)) |
        (j["wingback_flag"].eq(1) & j["macro_pos_next"].eq("FB"))
        | (j["wingback_flag_next"].eq(1) & j["macro_pos"].eq("FB")))
    j["genuine_switch"] = (j["changed_label"] & ~j["formation_only"]
                           & j["share_old_t"].ge(0.5) & j["share_new_t1"].ge(0.5))
    return j


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float((stats.rankdata(np.r_[pos, neg])[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def switch_test(j: pd.DataFrame, subset: pd.Series, n_perm: int = 2000) -> dict:
    """P_t(future position) of switchers vs P_t(that same position) of players who stayed, same origin.

    AUROC is stratified by origin -> destination, so it cannot be earned by knowing which moves are common.
    """
    rng = np.random.default_rng(SEED)
    sw, stay = j[subset], j[~j["changed_label"]]
    strata = [(o, d, g[f"p_{d}"].values, stay.loc[stay["macro_pos"] == o, f"p_{d}"].values)
              for (o, d), g in sw.groupby(["macro_pos", "macro_pos_next"])]
    n = np.array([len(s[2]) for s in strata])
    auc = float(np.average([_auc(s[2], s[3]) for s in strata], weights=n))
    null = np.zeros(n_perm)
    for _, _, a, b in strata:               # permute "switcher" within the origin -> destination stratum
        r, total = stats.rankdata(np.r_[a, b]), len(a) + len(b)
        for i in range(n_perm):
            take = rng.choice(total, len(a), replace=False)
            null[i] += (r[take].sum() - len(a) * (len(a) + 1) / 2) / len(b) / n.sum()
    boot, players = [], sw["fbref_player_uid"].unique()
    lookup = {(o, d): np.sort(b) for o, d, _, b in strata}
    win = np.array([(np.searchsorted(lookup[o, d], p) + np.searchsorted(lookup[o, d], p, "right"))
                    / 2 / len(lookup[o, d])
                    for o, d, p in zip(sw["macro_pos"], sw["macro_pos_next"],
                                       (sw.at[i, f"p_{sw.at[i, 'macro_pos_next']}"] for i in sw.index))])
    by_player = pd.Series(win).groupby(sw["fbref_player_uid"].values).agg(["sum", "size"])
    for _ in range(n_perm):
        s = by_player.iloc[rng.integers(0, len(players), len(players))]
        boot.append(s["sum"].sum() / s["size"].sum())
    p_new = np.concatenate([s[2] for s in strata])
    base = np.average([np.median(s[3]) for s in strata], weights=n)
    ranks = lambda d, dest: (d[[f"p_{m}" for m in MACRO]].values
                             > d[f"p_{dest}"].values[:, None]).sum(1)

    def alt_first(d: pd.DataFrame, origin: str, dest: str) -> np.ndarray:
        alt = [m for m in MACRO if m != origin]
        return d[[f"p_{m}" for m in alt]].values.argmax(1) == alt.index(dest)

    top2 = np.concatenate([ranks(g, d) <= 1 for (_, d), g in sw.groupby(["macro_pos", "macro_pos_next"])])
    alt1 = np.concatenate([alt_first(g, o, d) for (o, d), g in sw.groupby(["macro_pos", "macro_pos_next"])])
    stay_o = {o: stay[stay["macro_pos"] == o] for o in MACRO}
    top2_stay = np.average([(ranks(stay_o[o], d) <= 1).mean() for o, d, _, _ in strata], weights=n)
    common = sw.groupby("macro_pos")["macro_pos_next"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(sw)
    return {"switches": int(len(sw)), "players": int(len(players)), "stayers": int(len(stay)),
            "median_p_future_switchers": float(np.median(p_new)), "median_p_same_position_stayers": float(base),
            "auroc_stratified": auc, "auroc_ci95_player_bootstrap": np.percentile(boot, [2.5, 97.5]).tolist(),
            "p_value_permutation": float((1 + (null >= auc).sum()) / (1 + n_perm)),
            "top2_hit_rate_switchers": float(top2.mean()), "top2_hit_rate_stayers_same_moves": float(top2_stay),
            "best_alternative_correct": float(alt1.mean()),
            "baseline_always_most_common_destination": float(common),
            "share_with_p_ge_25": float((p_new >= SECONDARY_MIN_PROB).mean()),
            "by_move": [{"move": f"{o}->{d}", "n": int(len(a)), "auroc": _auc(a, b),
                         "median_switchers": float(np.median(a)), "median_stayers": float(np.median(b))}
                        for o, d, a, b in sorted(strata, key=lambda s: -len(s[2]))]}


# ---------------------------------------------------------------------------
# 9. Tactical roles: PCA + GMM
# ---------------------------------------------------------------------------
PCA_VARIANCE = 0.88
K_GRID = [8, 9, 10, 11, 12]
N_SEEDS, SELECT_INITS, FINAL_INITS = 5, 12, 30
MIN_CLUSTER_SHARE = 0.03
ARI_GATE = 0.80


def fit_space(X: np.ndarray):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X)
    return scaler, PCA(PCA_VARIANCE, svd_solver="full").fit(scaler.transform(X))


def _gmm(S: np.ndarray, k: int, cov: str, seed: int, n_init: int):
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return GaussianMixture(k, covariance_type=cov, random_state=seed, n_init=n_init, reg_covar=1e-4,
                               max_iter=300).fit(S)


def best_gmms(specs: list[tuple], n_jobs: int = -2) -> list:
    """specs = (S, k, cov, seed, restarts). Restarts run in independent chunks; the best likelihood wins."""
    from joblib import Parallel, delayed
    chunk = 3
    tasks = [(i, S, k, cov, seed * 1000 + c, min(chunk, r - c * chunk))
             for i, (S, k, cov, seed, r) in enumerate(specs) for c in range(-(-r // chunk))]
    fits = Parallel(n_jobs)(delayed(_gmm)(*t[1:]) for t in tasks)
    best: dict[int, object] = {}
    for t, g in zip(tasks, fits):
        if t[0] not in best or g.lower_bound_ > best[t[0]].lower_bound_:
            best[t[0]] = g
    return [best[i] for i in range(len(specs))]


def pairwise_ari(labels: list[np.ndarray]) -> list[float]:
    from sklearn.metrics import adjusted_rand_score
    return [float(adjusted_rand_score(a, b)) for a, b in itertools.combinations(labels, 2)]


def select_gmm(S: np.ndarray):
    """Lowest BIC whose clusters are large enough AND reproducible (min pairwise ARI over 5 seeds)."""
    from sklearn.metrics import silhouette_score
    grid = [(k, cov, s) for cov, n in (("full", N_SEEDS), ("tied", 2), ("diag", 2)) for k in K_GRID for s in range(n)]
    fits = best_gmms([(S, k, cov, s, SELECT_INITS if cov == "full" else 3) for k, cov, s in grid])
    table = []
    for k, cov in dict.fromkeys((g[0], g[1]) for g in grid):
        fs = [f for f, g in zip(fits, grid) if g[:2] == (k, cov)]
        labels = [f.predict(S) for f in fs]
        b = int(np.argmin([f.bic(S) for f in fs]))
        table.append({"k": k, "covariance": cov, "bic": float(fs[b].bic(S)),
                      "silhouette": float(silhouette_score(S, labels[b], sample_size=4000, random_state=SEED)),
                      "min_cluster": int(np.bincount(labels[b], minlength=k).min()),
                      "ari_min": min(pairwise_ari(labels)), "seeds": len(fs)})
    for cand in sorted(table, key=lambda r: r["bic"]):
        if cand["min_cluster"] < MIN_CLUSTER_SHARE * len(S):
            continue
        fs = best_gmms([(S, cand["k"], cand["covariance"], 10 + s, FINAL_INITS) for s in range(N_SEEDS)])
        aris = pairwise_ari([f.predict(S) for f in fs])
        cand["ari_min_final_restarts"], cand["ari_mean_final_restarts"] = min(aris), float(np.mean(aris))
        if min(aris) >= ARI_GATE:
            cand["chosen"] = True
            return min(fs, key=lambda f: f.bic(S)), table, aris
    raise RuntimeError("no GMM passes the seed-stability gate")


# Role names are claims about cluster statistics. `macro` is the required dominant macro-position, `z` the
# required sign of the cluster mean z-score, `vs` the required sign relative to sibling clusters sharing
# that macro-position. name_roles() assigns names by fit and raises if any claim is false.
ARCHETYPES = {
    "Box-Defending Centre-Back": dict(macro="CB", z={"clr": 1, "aerial_won_pct": 1, "def_3rd_share": 1},
                                      vs={"clr": 1, "prgc": -1, "def_3rd_share": 1, "long_share": 1}),
    "Front-Foot Centre-Back": dict(macro="CB", z={"clr": 1, "tkl_plus_int": 1, "def_3rd_share": 1},
                                   vs={"tkl_plus_int": 1, "prgp": 1, "prgc": 1, "recov": 1}),
    "Deep-Crossing Full-Back": dict(macro="FB", z={"crosses": 1, "long_share": 1, "sh": -1},
                                    vs={"long_share": 1, "prgr": -1, "prgc": -1}),
    "Overlapping Full-Back": dict(macro="FB", z={"crosses": 1, "prgc": 1, "prgr": 1},
                                  vs={"prgc": 1, "prgr": 1, "short_share": 1}),
    "Ball-Winning Midfielder": dict(macro="DM_CM", z={"tkl_plus_int": 1, "recov": 1, "att_pen_share": -1},
                                    vs={"tkl_plus_int": 1, "recov": 1, "sca": -1}),
    "Deep-Lying Playmaker": dict(macro="DM_CM", z={"prgp": 1, "sca": 1, "long_share": 1},
                                 vs={"prgp": 1, "sca": 1, "long_share": 1}),
    "Box-to-Box Midfielder": dict(macro="DM_CM", z={"sh": 1, "tkl_plus_int": 1, "short_share": 1},
                                  vs={"sh": 1, "att_pen_share": 1, "short_share": 1, "prgp": -1}),
    "Advanced Creator": dict(macro="AM_W", z={"xag": 1, "crosses": 1, "take_ons_att": 1, "sca": 1},
                         vs={"xag": 1, "crosses": 1, "sca": 1, "npxg_per_sh": -1}),
    "Inside / Second Forward": dict(macro="AM_W", z={"sh": 1, "att_pen_share": 1, "take_ons_att": 1},
                           vs={"sh": 1, "att_pen_share": 1, "npxg_per_sh": 1}),
    "Penalty-Box Striker": dict(macro="CF", z={"att_pen_share": 1, "npxg_per_sh": 1, "touches": -1,
                                               "aerial_duels": 1}, vs={}),
    # Alternatives, used only if a refit produces them.
    "Target Striker": dict(macro="CF", z={"aerial_duels": 1, "att_pen_share": 1}, vs={"aerial_duels": 1, "sh": -1}),
    "Mobile Striker": dict(macro="CF", z={"sh": 1, "att_pen_share": 1}, vs={"take_ons_att": 1, "prgc": 1}),
}


def name_roles(Z: pd.DataFrame, labels: np.ndarray, macro: pd.Series) -> tuple[dict[int, str], list[dict]]:
    cent = Z.groupby(labels).mean()
    dom = {c: macro[labels == c].value_counts().idxmax() for c in cent.index}
    names = list(ARCHETYPES)
    cost = np.full((len(cent), len(names)), 1e3)
    claims: dict[tuple[int, str], list[tuple]] = {}
    for i, c in enumerate(cent.index):
        sib = [x for x in cent.index if x != c and dom[x] == dom[c]]
        for j, n in enumerate(names):
            a = ARCHETYPES[n]
            if a["macro"] != dom[c]:
                continue
            made = [("z", f, s, float(cent.at[c, f])) for f, s in a["z"].items()]
            if sib:
                made += [("vs", f, s, float(cent.at[c, f] - cent.loc[sib, f].mean())) for f, s in a["vs"].items()]
            claims[c, n] = made
            cost[i, j] = -np.mean([s * v for _, _, s, v in made])
    names_of, audit = {}, []
    for i, j in zip(*linear_sum_assignment(cost)):
        c, n = cent.index[i], names[j]
        false = [m for m in claims.get((c, n), [("macro", dom[c], 0, 0)]) if m[2] * m[3] <= 0]
        if false:
            raise RuntimeError(f"no truthful name for cluster {c} (dominant {dom[c]}): '{n}' fails {false}")
        names_of[int(c)] = n
        audit.append({"cluster": int(c), "role_name": n, "dominant_macro": dom[c],
                      "claims": [{"kind": k, "feature": f, "sign": s, "value": round(v, 3)}
                                 for k, f, s, v in claims[c, n]]})
    return names_of, audit


CACHE = ROOT / "data/processed/roles_gmm_cache.joblib"     # git-ignored; safe to delete


def cached(tag: str, S: np.ndarray, params: tuple, fn):
    """The restarts take ~1 min. Reuse them only when the input matrix and settings are byte-identical."""
    import hashlib
    import joblib
    import sklearn
    key = hashlib.sha1(np.ascontiguousarray(S).tobytes()
                       + repr((tag, params, sklearn.__version__)).encode()).hexdigest()
    store = joblib.load(CACHE) if CACHE.exists() else {}
    if key not in store or "--no-cache" in sys.argv:
        store = {k: v for k, v in store.items() if v[0] != tag} | {key: (tag, fn())}
        joblib.dump(store, CACHE)
    return store[key][1]


def build_roles(df: pd.DataFrame, X: pd.DataFrame, tag: str = "") -> tuple[pd.DataFrame, np.ndarray]:
    """Returns (role table, standardized style matrix for every row). `tag` keeps cache entries of variants apart."""
    from sklearn.metrics import adjusted_rand_score
    reg, season = df["min"].ge(REGULAR_MIN).values, df["season_start"].values
    macro = df["macro_pos"].fillna("unresolved")
    scaler, pca = fit_space(X[reg].values)
    Z = scaler.transform(X.values)
    S = pca.transform(Z)
    params = (K_GRID, N_SEEDS, SELECT_INITS, FINAL_INITS, MIN_CLUSTER_SHARE, ARI_GATE)
    gmm, table, aris = cached(f"select{tag}", S[reg], params, lambda: select_gmm(S[reg]))
    say(f"GMM: K={gmm.n_components} {gmm.covariance_type}, seed ARI min {min(aris):.3f}")

    Zdf = pd.DataFrame(Z, columns=STYLE_FEATURES, index=df.index)
    raw = gmm.predict(S[reg])
    names, name_audit = name_roles(Zdf[reg], raw, macro[reg])
    order = sorted(names, key=lambda c: list(ARCHETYPES).index(names[c]))
    P = gmm.predict_proba(S)[:, order]
    lab = P.argmax(1)
    role_names = [names[c] for c in order]

    ROLE_MACRO = np.array([ARCHETYPES[n]["macro"] for n in role_names])

    # Temporal gate: refit scaler, PCA and GMM on 2017-2021 only, then score the unseen 2022-2024 seasons.
    old = reg & (season <= 2021)
    sc2, pca2 = fit_space(X[old].values)
    S2 = pca2.transform(sc2.transform(X.values))
    k = len(order)
    fits = cached(f"temporal{tag}", S2[old], (k, gmm.covariance_type, FINAL_INITS, N_SEEDS), lambda: best_gmms(
        [(S2[old], k, gmm.covariance_type, SEED + s, FINAL_INITS) for s in range(N_SEEDS)]))
    new = reg & (season >= 2022)

    def match(g) -> np.ndarray:
        """Refit clusters mapped onto the full-sample roles using 2017-2021 rows only."""
        l2 = g.predict(S2)
        overlap = np.zeros((k, k))
        np.add.at(overlap, (lab[old], l2[old]), 1)
        a, b = linear_sum_assignment(-overlap)
        return np.array([dict(zip(b, a))[x] for x in l2])

    refits = [match(g) for g in fits]
    refit_ari = [float(adjusted_rand_score(lab[new], x[new])) for x in refits]
    frozen = refits[int(np.argmax([g.lower_bound_ for g in fits]))]     # best likelihood, not best agreement

    traits = np.argsort(-np.abs(Z), axis=1)[:, :3]
    labels = np.array([STYLE_LABELS[f] for f in STYLE_FEATURES])
    out = df[["fbref_player_uid", "season_start", "season_label", "player", "primary_club", "primary_league",
              "min", "macro_pos", "primary_lineup_position"]].copy()
    out["role_fit_sample"] = reg.astype(int)
    out["role_id"], out["role_name"], out["role_prob"] = lab, np.array(role_names)[lab], P.max(1)
    out["role_name_fit_2017_2021"] = np.array(role_names)[frozen]
    out["top_style_traits"] = ["; ".join(f"{labels[j]} {Z[i, j]:+.1f}" for j in traits[i]) for i in range(len(Z))]
    out[[f"prob_role_{i}" for i in range(k)]] = P
    out[[f"pc{i + 1}" for i in range(S.shape[1])]] = S

    roles = []
    for i in range(k):
        m = reg & (lab == i)
        cent = Zdf[m].mean()
        top = cent.abs().sort_values(ascending=False).index[:6]
        star = df[m & (season == 2024)].assign(p=P[m & (season == 2024), i]).sort_values("min", ascending=False)
        roles.append({"role_id": i, "role_name": role_names[i], "n_regulars": int(m.sum()),
                      "top_traits": {f: round(float(cent[f]), 2) for f in top},
                      "dominant_lineup_positions": (df.loc[m, "primary_lineup_position"].value_counts(normalize=True)
                                                    .head(3).round(3).to_dict()),
                      "mean_role_prob": float(P[m, i].mean()),
                      "examples_2024_25": star.loc[star["p"] >= 0.8, "player"].head(5).tolist(),
                      "centroid_z": cent.round(3).to_dict(),
                      "claims": next(c["claims"] for c in name_audit if c["role_name"] == role_names[i])})
    AUDIT["roles"] = {
        "style_features": STYLE_FEATURES, "feature_sources": {f: s[0] for f, s in STYLE.items()},
        "fit_rows": int(reg.sum()), "pca_components": int(pca.n_components_),
        "pca_explained_variance": pca.explained_variance_ratio_.round(4).tolist(),
        "pca_explained_variance_total": float(pca.explained_variance_ratio_.sum()),
        "model_selection": table, "chosen": {"k": k, "covariance": gmm.covariance_type},
        "seed_stability": {"seeds": N_SEEDS, "ari_pairs": aris, "ari_min": min(aris), "ari_mean": float(np.mean(aris))},
        "temporal_stability": {
            "fit": "2017-2021", "scored": "2022-2024", "n_scored": int(new.sum()),
            "ari_unseen_seasons": float(adjusted_rand_score(lab[new], frozen[new])),
            "ari_unseen_seasons_by_refit_seed": refit_ari,
            "role_agreement_unseen_by_refit_seed": [float((lab[new] == x[new]).mean()) for x in refits],
            "macro_agreement_unseen": float((ROLE_MACRO[lab[new]] == ROLE_MACRO[frozen[new]]).mean()),
            "ari_fit_seasons": float(adjusted_rand_score(lab[old], frozen[old])),
            "role_agreement_unseen": float((lab[new] == frozen[new]).mean()),
            "role_agreement_by_role": {role_names[i]: round(float((frozen[new & (lab == i)] == i).mean()), 3)
                                       for i in range(k)}},
        "roles": roles}
    return out, Z


# ---------------------------------------------------------------------------
# 10. Tactical twins
# ---------------------------------------------------------------------------
TWIN_SEASONS = [2022, 2023, 2024]
MARQUEE = ["Mohamed Salah", "Pedri", "Lamine Yamal", "Virgil van Dijk", "Jude Bellingham", "Bukayo Saka"]


def _dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T, 0))


def compare_metrics(ref: pd.DataFrame, Z: np.ndarray, S: np.ndarray) -> list[dict]:
    """Objective test: a good metric finds a player's OWN next season among all regulars of that season."""
    unit = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True)
    W = S / S.std(0)
    spaces = {"cosine_standardized": (unit(Z), True), "cosine_pca": (unit(S), True),
              "euclidean_standardized": (Z, False), "euclidean_pca": (S, False), "mahalanobis_pca": (W, False)}
    uid, season = ref["fbref_player_uid"].to_numpy(object), ref["season_start"].values
    pos = ref["primary_lineup_position"].fillna("?").str.replace("Left|Right", "", regex=True).to_numpy(object)
    rows = []
    for name, (M, cosine) in spaces.items():
        ranks, same = [], []
        for t in range(2017, 2024):
            a, b = np.flatnonzero(season == t), np.flatnonzero(season == t + 1)
            D = 1 - M[a] @ M[b].T if cosine else _dist(M[a], M[b])
            at = {u: i for i, u in enumerate(uid[b])}
            own = np.array([at.get(u, -1) for u in uid[a]])
            has = own >= 0
            ranks.append((D[has] < D[has, own[has]][:, None]).sum(1) + 1)
            D[has, own[has]] = np.inf
            same.append((pos[b][np.argpartition(D, 10, axis=1)[:, :10]] == pos[a][:, None]).mean(1))
        r = np.concatenate(ranks)
        rows.append({"metric": name, "self_retrieval_mrr": float((1 / r).mean()),
                     "self_in_top10": float((r <= 10).mean()), "median_rank": float(np.median(r)),
                     "top10_same_position": float(np.concatenate(same).mean())})
    return rows


class TwinIndex:
    """Euclidean twins in standardized style space over all >= 900-minute player-seasons."""

    def __init__(self, df: pd.DataFrame, Z: np.ndarray, roles: pd.DataFrame):
        reg = df["min"].ge(REGULAR_MIN).values
        self.ref = df.loc[reg, ["fbref_player_uid", "season_start", "season_label", "player", "primary_club", "min",
                                "primary_lineup_position", "primary_league"]].reset_index(drop=True)
        self.ref["role_name"] = roles.loc[reg, "role_name"].values
        self.Z = Z[reg]
        nxt = self.ref[KEY].assign(j=self.ref.index, season_start=self.ref["season_start"] - 1)
        p = self.ref[KEY].assign(i=self.ref.index).merge(nxt, on=KEY)
        self.self_dist = np.sort(np.linalg.norm(self.Z[p["i"]] - self.Z[p["j"]], axis=1))

    def score(self, d: np.ndarray) -> np.ndarray:
        """0-100: % of players whose own next season is at least this far from their current one.
        50 = as alike as a typical player is to himself a year later; 0 = further than anyone drifts."""
        return 100 * (1 - np.searchsorted(self.self_dist, d) / len(self.self_dist))

    def query(self, targets: np.ndarray, pool: str = "season", k: int = 10, league: str = "any") -> pd.DataFrame:
        """targets = row positions in self.ref. pool: 'season' (same season), 'to_date' (<= season), 'all'.
        league: 'any', 'same' (twins from the target's own primary league) or 'other'."""
        if league not in ("any", "same", "other"):
            raise ValueError(league)
        uid, season = self.ref["fbref_player_uid"].to_numpy(object), self.ref["season_start"].values
        D = _dist(self.Z[targets], self.Z)
        D[uid[targets][:, None] == uid[None]] = np.inf        # never the player's own seasons
        if pool == "season":
            D[season[targets][:, None] != season[None]] = np.inf
        elif pool == "to_date":
            D[season[targets][:, None] < season[None]] = np.inf
        elif pool != "all":
            raise ValueError(pool)
        if league != "any":
            lg = self.ref["primary_league"].to_numpy(object)
            D[(lg[targets][:, None] == lg[None]) != (league == "same")] = np.inf
        rows = []
        for r, i in enumerate(targets):
            seen: set[str] = set()
            for j in np.argsort(D[r], kind="stable"):
                if len(seen) == k or not np.isfinite(D[r, j]):
                    break
                if uid[j] not in seen:                         # one row per twin, his closest season
                    seen.add(uid[j])
                    rows.append((i, j, len(seen), D[r, j]))
        i, j, rank, d = (np.array(x) for x in zip(*rows))
        a, b = self.Z[i], self.Z[j]
        gap = b - a
        shared = np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0) - 0.5 * np.abs(gap)
        top = np.argsort(-shared, axis=1)[:, :3]
        diff = np.abs(gap)
        np.put_along_axis(diff, top, -1, axis=1)               # a shared trait is never also a difference
        dif = np.argsort(-diff, axis=1)[:, :2]
        lab = [STYLE_LABELS[f] for f in STYLE_FEATURES]
        A, B = self.ref.iloc[i].reset_index(drop=True), self.ref.iloc[j].reset_index(drop=True)
        return pd.DataFrame({
            "fbref_player_uid": A["fbref_player_uid"], "season_start": A["season_start"], "player": A["player"],
            "primary_club": A["primary_club"], "role_name": A["role_name"], "twin_rank": rank,
            "twin_uid": B["fbref_player_uid"], "twin_season_start": B["season_start"], "twin_player": B["player"],
            "twin_club": B["primary_club"], "twin_role_name": B["role_name"],
            "twin_lineup_position": B["primary_lineup_position"], "primary_league": A["primary_league"],
            "twin_league": B["primary_league"],
            "same_league_flag": A["primary_league"].eq(B["primary_league"]).astype(int), "distance": d, "similarity_score": self.score(d),
            "top_3_shared_traits": ["; ".join(f"{lab[t]} {a[n, t]:+.1f}/{b[n, t]:+.1f}" for t in top[n])
                                    for n in range(len(d))],
            "top_2_differences": ["; ".join(f"{lab[t]} {gap[n, t]:+.1f}" for t in dif[n]) for n in range(len(d))]})

    def find(self, player: str, season_start: int, pool: str = "season", k: int = 10, league: str = "any") -> pd.DataFrame:
        hit = self.ref.index[(self.ref["player"] == player) & (self.ref["season_start"] == season_start)]
        return self.query(hit.values, pool, k, league) if len(hit) else pd.DataFrame()


NOTE_METRICS = {"eb_npxg_p90": "npxG/90", "eb_xag_p90": "xAG/90", "eb_sca_p90": "SCA/90", "eb_prgp_p90": "progressive passes/90",
                "eb_prgc_p90": "progressive carries/90", "eb_tkl_plus_int_p90": "tackles+int/90", "eb_blocks_p90": "blocks/90",
                "eb_recov_p90": "recoveries/90", "eb_fls_p90": "fouls/90", "eb_pass_cmp_pct": "pass completion"}


def league_context_notes(twins: pd.DataFrame, base: pd.DataFrame) -> pd.Series:
    """Names both leagues and the two league averages of that same season that differ most (in player SDs)."""
    b = base[base["macro_pos_or_all"].eq(ALL_POSITIONS)].set_index(["season_start", "primary_league"])
    nice = lambda x: x.split("-", 1)[1]
    fmt = lambda m, v: f"{v:.1%}" if m.endswith("_pct") else f"{v:.2f}"

    def note(t: int, own: str, other: str) -> str:
        if own == other:
            return f"Same league ({nice(own)})"
        x, y = b.loc[(t, own)], b.loc[(t, other)]
        gap = {m: abs(x[f"{m}_mean"] - y[f"{m}_mean"]) / ((x[f"{m}_sd"] + y[f"{m}_sd"]) / 2) for m in NOTE_METRICS}
        top = sorted(gap, key=gap.get, reverse=True)[:2]
        return (f"Cross-league: {nice(own)} vs {nice(other)}. League averages {t}-{(t + 1) % 100}: "
                + "; ".join(f"{NOTE_METRICS[m]} {fmt(m, x[f'{m}_mean'])} vs {fmt(m, y[f'{m}_mean'])}" for m in top))

    text = {k: note(*k) for k in set(zip(twins["season_start"], twins["primary_league"], twins["twin_league"]))}
    return pd.Series([text[k] for k in zip(twins["season_start"], twins["primary_league"], twins["twin_league"])], index=twins.index)


# ---------------------------------------------------------------------------
# 11. Conversion output and historical validation
# ---------------------------------------------------------------------------
def conversion_table(df: pd.DataFrame, P: np.ndarray, fold: np.ndarray) -> pd.DataFrame:
    out = df[["fbref_player_uid", "season_start", "season_label", "player", "primary_club", "primary_league", "min",
              "primary_pos", "primary_lineup_position", "macro_pos", "macro_pos_source", "wingback_flag"]].copy()
    out["reliable_sample"] = df["min"].ge(REGULAR_MIN).astype(int)
    out[[f"prob_{m}" for m in MACRO]] = P
    out["cv_fold"] = fold
    known = df["macro_pos"].notna().values
    own = df["macro_pos"].map({m: i for i, m in enumerate(MACRO)}).fillna(-1).astype(int).values
    alt = P.copy()
    alt[np.flatnonzero(known), own[known]] = -1
    sec = alt.argmax(1)
    row = np.arange(len(df))
    out["secondary_pos"] = np.where(known, np.array(MACRO)[sec], None)
    out["secondary_prob"] = np.where(known, alt[row, sec], np.nan)
    flag = known & (alt[row, sec] >= SECONDARY_MIN_PROB)
    out["conversion_flag"] = flag.astype(int)
    now = df[[f"starts_{m}" for m in MACRO]].values[row, sec]
    todate = df[[f"todate_{m}" for m in MACRO]].values[row, sec]
    out["secondary_starts_season"] = np.where(known, now, np.nan)
    out["secondary_starts_to_date"] = np.where(known, todate, np.nan)
    # Any Left/Right Midfield starter whose alternative is FB may simply be a wing-back, whatever FBref lists
    # first (Philipp Treu, St. Pauli 2024-25), so he is never advertised as an untapped conversion.
    artifact = df["primary_lineup_position"].isin(WIDE_MID).values & (np.array(MACRO)[sec] == "FB")
    out["conversion_status"] = np.select(
        [~known, ~flag, artifact, np.isnan(todate), todate >= ALREADY_PLAYED_STARTS, todate > 0],
        ["macro_pos_unresolved", "not_flagged", "wingback_label_artifact", "history_unknown",
         "already_played_secondary", "limited_exposure"], default="untapped_candidate")
    return out


def untapped_flag_test(j: pd.DataFrame) -> dict:
    """Do 'untapped' flags come true? Outcome: >= 3 starts next season in a position never started before."""
    rows = []
    for d in MACRO:
        q = j[(j["macro_pos"] != d) & (j[f"todate_{d}"] == 0) & ~((d == "FB") & j["primary_lineup_position"].isin(WIDE_MID))]
        nxt = q[f"share_{d}_next"] * q["position_counts_json_next"].map(lambda s: sum(json.loads(s).values()))
        rows.append(pd.DataFrame({"o": q["macro_pos"], "d": d, "p": q[f"p_{d}"], "y": nxt.round() >= 3}))
    r = pd.concat(rows)
    hi = r[r["p"] >= SECONDARY_MIN_PROB]
    lo = r[r["p"] < SECONDARY_MIN_PROB].groupby(["o", "d"])["y"].mean()
    base = float(np.mean([lo.get((o, d), np.nan) for o, d in zip(hi["o"], hi["d"])]))
    return {"flagged": int(len(hi)), "came_true": int(hi["y"].sum()), "rate_flagged": float(hi["y"].mean()),
            "rate_unflagged_same_moves": base, "lift": float(hi["y"].mean() / base)}


# (player, origin, future macro-position, season the switch shows up in the line-ups, note)
CASES = [
    ("Joelinton", "CF", "DM_CM", 2023, "line-ups file him as AM_W in 2021-22 and 2022-23 first"),
    ("Joelinton", "CF", "AM_W", 2021, "the first step of the same move"),
    ("Bukayo Saka", "FB", "AM_W", 2020, "2019-20 starts: 12 LB, 10 LM, 5 wing, 1 CM"),
    ("Marcos Llorente", "DM_CM", "AM_W", 2020, "28 AM_W vs 13 CM starts; the single most common label is still CM"),
    ("Marcos Llorente", "AM_W", "FB", 2024, ""),
    ("Alphonso Davies", "AM_W", "FB", 2019, ""), ("Jules Koundé", "CB", "FB", 2022, ""),
    ("Joško Gvardiol", "CB", "FB", 2023, ""), ("Eduardo Camavinga", "DM_CM", "FB", 2022, "part-time: 16 LB vs 23 CM/DM"),
    ("Federico Valverde", "DM_CM", "AM_W", 2022, "part-time: 25 RW vs 25 CM; primary label never changes"),
    ("Federico Valverde", "DM_CM", "FB", 2024, "part-time: 13 RB vs 43 CM/DM; primary label never changes"),
    ("Oleksandr Zinchenko", "AM_W", "FB", 2017, ""),
]
PARTIAL_PCTILE = 0.80


def _verdict(p: float, best_alt: bool, pctile: float) -> str:
    """hit: the >= 25% flag fires. partial: no flag, but the right alternative AND clearly above stayers."""
    return "hit" if p >= SECONDARY_MIN_PROB else "partial" if best_alt and pctile >= PARTIAL_PCTILE else "miss"


def case_studies(df: pd.DataFrame, P: np.ndarray, j: pd.DataFrame) -> pd.DataFrame:
    probs = pd.DataFrame(P, index=df.index, columns=MACRO)
    stay = j[~j["changed_label"]]
    stayers = {(o, d): np.sort(stay.loc[stay["macro_pos"] == o, f"p_{d}"].values) for o in MACRO for d in MACRO}
    pct = lambda o, d, p: float(np.searchsorted(stayers[o, d], p) / len(stayers[o, d]))
    best_alternative = lambda p, o: max((m for m in MACRO if m != o), key=lambda m: p[m])
    rows = []
    for player, origin, dest, season, note in CASES:
        d = df[df["player"] == player]
        post = d[d["season_start"] == season].iloc[0]
        base = {"section": "named", "player": player, "claim": f"{origin} -> {dest}", "future_pos": dest,
                "switch_season": post["season_label"], "observed_macro_after": post["macro_pos"],
                "observed_starts_after": post["position_counts_json"],
                "label_switch_confirmed": post["macro_pos"] == dest, "note": note}
        pre = d[(d["season_start"] < season) & d["macro_pos"].notna()]
        usable = pre[(pre["min"] >= REGULAR_MIN) & (pre["macro_pos"] == origin)]
        if usable.empty:
            rows.append({**base, "is_headline": 1, "verdict": "not_testable", "pre_min": pre["min"].max(),
                         "note": f"no >= {REGULAR_MIN}-minute season at {origin} before the switch in this dataset"})
        for i, r in pre.iterrows():
            own, p = r["macro_pos"], probs.loc[i]
            alt = best_alternative(p, own)
            share = pct(own, dest, p[dest]) if own != dest else np.nan
            verdict = ("not_testable" if r["min"] < REGULAR_MIN else "already_there" if own == dest
                       else _verdict(p[dest], alt == dest, share))
            rows.append({**base, "pre_season": r["season_label"], "pre_club": r["primary_club"], "pre_min": r["min"],
                         "observed_macro_before": own, "observed_starts_before": r["position_counts_json"],
                         "prior_starts_in_future_pos": r[f"todate_{dest}"], "p_future_pos": p[dest],
                         "p_current_pos": p[own], "pctile_vs_stayers": share, "model_top_alternative": alt,
                         # the last regular season in which he still held the claimed origin position
                         "is_headline": int(len(usable) and i == usable.index[-1]), "verdict": verdict})
    s = j[j["genuine_switch"]]
    for _, r in s.sort_values(["prior_starts_new", "season_start", "player"]).iterrows():
        o, dest = r["macro_pos"], r["macro_pos_next"]
        p = {m: r[f"p_{m}"] for m in MACRO}
        alt, share = best_alternative(p, o), pct(o, dest, p[dest])
        rows.append({"section": "cohort_first_time" if r["prior_starts_new"] < ALREADY_PLAYED_STARTS else "cohort_other",
                     "player": r["player"], "claim": f"{o} -> {dest}", "future_pos": dest,
                     "switch_season": r["season_label_next"], "observed_macro_after": dest,
                     "observed_starts_after": r["position_counts_json_next"], "label_switch_confirmed": True,
                     "pre_season": r["season_label"], "pre_club": r["primary_club"], "pre_min": r["min"],
                     "observed_macro_before": o, "observed_starts_before": r["position_counts_json"],
                     "prior_starts_in_future_pos": r["prior_starts_new"], "p_future_pos": p[dest],
                     "p_current_pos": p[o], "pctile_vs_stayers": share, "model_top_alternative": alt,
                     "is_headline": 1, "verdict": _verdict(p[dest], alt == dest, share), "note": ""})
    return pd.DataFrame(rows)


def run_switch_suite(j: pd.DataFrame) -> dict:
    g = j["genuine_switch"]
    return {"season_pairs": int(len(j)), "label_changes": int(j["changed_label"].sum()),
            "excluded_formation_only": int(j["formation_only"].sum()),
            "excluded_no_majority_position": int((j["changed_label"] & ~j["formation_only"] & ~g).sum()),
            "all_genuine": switch_test(j, g),
            "rarely_there_before (<20% of season-t starts)": switch_test(j, g & j["share_new_t"].lt(0.2)),
            "first_time (<3 career starts there)": switch_test(j, g & j["prior_starts_new"].lt(ALREADY_PLAYED_STARTS)),
            "untapped_flag_outcome": untapped_flag_test(j)}


def first_time_decomposition(new: pd.DataFrame, old: pd.DataFrame) -> dict:
    """Why first-time AUROC differs between the wing-back label and the literal mapping."""
    def cohort(j: pd.DataFrame):
        return (j["genuine_switch"] & j["prior_starts_new"].lt(ALREADY_PLAYED_STARTS),
                pd.Series(list(zip(j["fbref_player_uid"], j["season_start"], j["macro_pos"], j["macro_pos_next"]))))

    (mn, kn), (mo, ko) = cohort(new), cohort(old)
    both = set(kn[mn]) & set(ko[mo])
    part = lambda j, m: {"n": int(m.sum()), "auroc": switch_test(j, m, 200)["auroc_stratified"]}
    added = new[mn & ~kn.isin(both)]
    return {"same_switches_literal_mapping": part(old, mo & ko.isin(both)),
            "same_switches_wingback_label": part(new, mn & kn.isin(both)),
            "switches_only_visible_with_wingback_label": part(new, mn & ~kn.isin(both)),
            "switches_only_under_literal_mapping": part(old, mo & ~ko.isin(both)),
            "added_moves": (added["macro_pos"] + "->" + added["macro_pos_next"]).value_counts().to_dict(),
            "added_examples": added.sort_values("min_next", ascending=False)["player"].head(8).tolist()}


def build_conversion(df: pd.DataFrame, con: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = conversion_features(df)
    models = {}
    for kind in ("logistic", "lightgbm"):
        P, T, _ = grouped_probs(kind, X, df, as_of=False)
        models[kind] = {**score_probs(P, df), "mean_temperature": float(np.mean(T))}
    best = min(models, key=lambda m: models[m]["log_loss"])
    P, T, fold = grouped_probs(best, X, df, as_of=True)
    j = switch_pairs(df, P)
    say(f"conversion: {best}, as-of log-loss {score_probs(P, df)['log_loss']:.3f}")

    leaky, _, _ = grouped_probs(best, conversion_features(df, by_group=True), df, as_of=False)
    own = [c for c in df if c.startswith(("macro_pos", "wingback_flag", "starts_", "todate_"))]
    lit = add_macro_positions(df.drop(columns=own), con, wingbacks_as_fb=False)     # sensitivity only
    Plit, _, _ = grouped_probs(best, X, lit, as_of=True)
    j_lit = switch_pairs(lit, Plit)
    AUDIT["conversion"] = {
        "features": CONV_FEATURES, "macro_classes": MACRO, "folds": N_FOLDS, "group": "fbref_player_uid",
        "train_rows": ">= 900 minutes with a line-up based macro_pos", "chosen_model": best,
        "pooled_groupkfold": models,
        "stored_probabilities": {"scheme": "player-grouped out-of-fold AND trained only on seasons <= t",
                                 **score_probs(P, df), "mean_temperature": float(np.mean(T))},
        "rejected_group_prior_variant": {"why": "position-group EB priors leak the listed position",
                                         **score_probs(leaky, df)},
        "switch_validation": run_switch_suite(j),
        "sensitivity_literal_mapping": {**score_probs(Plit, lit), "switch_validation": run_switch_suite(j_lit)},
        "first_time_auroc_decomposition": first_time_decomposition(j, j_lit)}
    table = conversion_table(df, P, fold)
    reg = table["reliable_sample"].eq(1)
    AUDIT["conversion"]["status_counts_regulars"] = table.loc[reg, "conversion_status"].value_counts().to_dict()
    AUDIT["conversion"]["status_counts_all"] = table["conversion_status"].value_counts().to_dict()
    return table, case_studies(df, P, j)


# ---------------------------------------------------------------------------
# 12. Orchestration
# ---------------------------------------------------------------------------
def feature_table(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    ids = ["fbref_player_uid", "season_start", "season_label", "player", "primary_club", "primary_league",
           "primary_pos", "pos_group", "min", "exposure_90s", "stats_missing"]
    per90 = {f"{p}_{m}": f"{p}_{m}_p90" for p in ("eb", "adj") for m in COUNT_METRICS}
    t = pd.concat([df[ids + CTX_COLS], feats.rename(columns=per90)], axis=1)
    return pd.concat([t, league_relative(t, df)], axis=1)


def write_tables(con: sqlite3.Connection, tables: dict[str, pd.DataFrame]) -> None:
    for name, t in tables.items():
        t.to_sql(name, con, if_exists="replace", index=False)
        key = {"player_tactical_twins": "fbref_player_uid, season_start, twin_rank",
               "league_season_baselines": "season_start, primary_league, macro_pos_or_all"}.get(name, "fbref_player_uid, season_start")
        con.execute(f"CREATE UNIQUE INDEX ux_{name} ON {name}({key})")
    con.commit()


def to_parquet(t: pd.DataFrame, name: str) -> None:
    small = t.copy()
    f = small.select_dtypes("float").columns
    small[f] = small[f].astype("float32").round(4)
    small.to_parquet(PARQUET_DIR / f"{name}.parquet", index=False, compression="zstd")


def prepare(con: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    df, feats = build_features(load_master(con), load_stints(con))
    n = len(df)
    df = add_macro_positions(df, con)
    assert len(df) == n and (df.index == feats.index).all()
    return df, feats


def main() -> None:
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        df, feats = prepare(con)
        conv, cases = build_conversion(df, con)
        roles, Z = build_roles(df, style_matrix(df, feats))
        index = TwinIndex(df, Z, roles)
        S = roles.loc[df["min"].ge(REGULAR_MIN), [c for c in roles if c.startswith("pc")]].values
        targets = np.flatnonzero(index.ref["season_start"].isin(TWIN_SEASONS))
        twins = pd.concat([index.query(c) for c in np.array_split(targets, 10)], ignore_index=True)
        table = feature_table(df, feats)
        base = league_season_baselines(table, df)
        twins["league_context_note"] = league_context_notes(twins, base)
        AUDIT["twins"] = {
            "metric_comparison": compare_metrics(index.ref, index.Z, S), "chosen": "euclidean_standardized",
            "pool": "same season as the target", "targets": int(len(targets)),
            "score_definition": TwinIndex.score.__doc__, "median_top1_score": float(
                twins.loc[twins["twin_rank"] == 1, "similarity_score"].median()),
            "median_top10_score": float(twins["similarity_score"].median()),
            "same_league_share_of_top10": float(twins["same_league_flag"].mean())}
        AUDIT["league_season_layer"] = {
            "baseline_rows": len(base), "metrics": len(tracked_metrics(table)), "smallest_cell_players": int(base["n_players"].min()),
            "vs_lg": centre.__doc__, "lg_pos_pct": league_relative.__doc__, "style_centre": STYLE_CENTRE,
            "conversion_centre": CONV_CENTRE, "player_seasons_in_two_or_more_leagues": int(table["multi_league_season"].sum())}
        AUDIT["inputs"] = {"master_columns": MASTER_COLS, "stint_table": "fbref_stints",
                           "other_tables": ["tm_season_lineups"], "player_seasons": int(len(df)),
                           "regulars": int(df["min"].ge(REGULAR_MIN).sum())}
        write_tables(con, {"player_season_features_eb": table, "league_season_baselines": base, "player_tactical_roles": roles,
                           "player_tactical_twins": twins, "player_conversion_probs": conv})
    finally:
        con.close()
    to_parquet(roles, "tactical_roles")
    to_parquet(twins, "tactical_twins")
    to_parquet(conv, "conversion_probs")
    cases.to_csv(VALIDATION_CSV, index=False, float_format="%.4f", encoding="utf-8")
    AUDIT_JSON.write_text(json.dumps(AUDIT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
