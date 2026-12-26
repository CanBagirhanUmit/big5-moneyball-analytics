"""League-season calibration audit: how much do league and season move the metrics, and does correcting it help?

Run:  python -m src.league_calibration            (~1 min with cached fits; needs the Session 1-3 tables)

  1. Diagnostic: eta^2 by league and season, league skew of the tactical roles, per-league valuation bias.
  2. Cross-league translation: what happened to the numbers of players who really changed Big 5 league.
  3. Session 2 ablation: season-centred style space (c18f17c) vs league-season centred.
  4. Session 3 ablation: valuation variants A / B / C in the same expanding-window folds.

Writes outputs/reports/league_calibration_audit.json and one table, league_transfer_translation. That table is
fitted on all transfers 2017-2024: it is context for scouts and must never become a model feature.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src import roles_and_conversion as rc
from src import valuation_and_age_curves as va

AUDIT_JSON = rc.REPORT_DIR / "league_calibration_audit.json"
LEAGUES = rc.LEAGUES
SHORT = {"ENG-Premier League": "Premier League", "ESP-La Liga": "La Liga", "ITA-Serie A": "Serie A",
         "GER-Bundesliga": "Bundesliga", "FRA-Ligue 1": "Ligue 1"}
N_BOOT = 2000
AUDIT: dict[str, object] = {}


def say(text: str) -> None:
    print(f"  - {text}", flush=True)


def dummies(s: pd.Series) -> np.ndarray:
    return pd.get_dummies(s).to_numpy(float)


# ---------------------------------------------------------------------------
# 1. Variance shares
# ---------------------------------------------------------------------------
def _rss(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return ((Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]) ** 2).sum(0)


def variance_shares(M: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    """eta^2 of league and season for every column of M (one row per regular).

    `*_same_position` is the partial eta^2 given macro-position and the other factor. Serie A fields more
    centre-backs and fewer wingers, so part of the plain league eta^2 is squad composition, not style of play.
    """
    Y = ((M - M.mean()) / M.std()).to_numpy(float)
    L, S = dummies(d["primary_league"]), dummies(d["season_start"])
    P = dummies(d["macro_pos"].fillna("unresolved"))
    tss = (Y**2).sum(0)
    both = _rss(np.hstack([P, L, S]), Y)
    return pd.DataFrame({
        "eta2_league": 1 - _rss(L, Y) / tss, "eta2_season": 1 - _rss(S, Y) / tss,
        "eta2_league_same_position": 1 - both / _rss(np.hstack([P, S]), Y),
        "eta2_season_same_position": 1 - both / _rss(np.hstack([P, L]), Y)}, index=M.columns)


def metric_variance(df: pd.DataFrame, feats: pd.DataFrame) -> None:
    reg = df["min"].ge(rc.REGULAR_MIN)
    s2 = {src for src, _, _ in rc.STYLE.values()}
    s3 = {c.removesuffix("_p90") for fs in va.PERF.values() for c in fs}
    M = feats.assign(take_ons_succ=feats["eb_take_ons_att"] * feats["eb_take_ons_succ_pct"])
    M = M.loc[reg, [c for c in M if not c.startswith("w_") and (c in s2 | s3 or c.startswith(("eb_", "adj_")))]]
    t = variance_shares(M, df[reg]).sort_values("eta2_league_same_position", ascending=False)
    t["used_in"] = [" + ".join(n for n, s in (("session2", s2), ("session3", s3)) if m in s) or "stored only"
                    for m in t.index]
    conv = rc.conversion_features(df, how="none")[rc.CONV_EB]
    c = variance_shares(conv[reg], df[reg]).sort_values("eta2_league_same_position", ascending=False)
    AUDIT["variance_shares"] = {
        "population": f"{int(reg.sum())} player-seasons >= {rc.REGULAR_MIN} min, metrics before any centring",
        "expected_by_chance": {"league": 4 / int(reg.sum()), "season": 7 / int(reg.sum())},
        "metrics": t.reset_index(names="metric").to_dict("records"),
        "conversion_features": c.reset_index(names="metric").to_dict("records")}


# ---------------------------------------------------------------------------
# 2. League skew of the roles, per-league valuation bias
# ---------------------------------------------------------------------------
def role_league_skew(league: pd.Series, role: pd.Series, macro: pd.Series) -> dict:
    """Are roles unevenly spread over leagues, beyond what the leagues' position mix explains?"""
    from scipy.stats import chi2_contingency
    tab = pd.crosstab(role, league)
    chi2, p, dof, exp = chi2_contingency(tab)
    n = int(tab.to_numpy().sum())
    share = tab.div(tab.sum(axis=1), axis=0)
    ratio = tab / exp
    within, wdof = 0.0, 0                                # same test inside each macro-position
    for m in rc.MACRO:
        q = macro.eq(m)
        t = pd.crosstab(role[q], league[q])
        t = t[t.sum(axis=1) >= 25]                       # expected counts of about 5 or more
        if len(t) > 1:
            c = chi2_contingency(t)
            within, wdof = within + c[0], wdof + c[2]
    hi = ratio.stack().sort_values()
    name = lambda k: f"{k[0]} / {SHORT[k[1]]}"
    return {"n": n, "chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": float(np.sqrt(chi2 / n / 4)),
            "chi2_within_position": float(within), "dof_within_position": int(wdof),
            "chi2_per_dof_within_position": float(within / wdof),
            "mean_abs_log_over_representation": float(np.abs(np.log(ratio)).to_numpy().mean()),
            "largest_over": {name(k): round(float(v), 2) for k, v in hi.iloc[::-1].head(5).items()},
            "largest_under": {name(k): round(float(v), 2) for k, v in hi.head(5).items()},
            "league_share_by_role": share.rename(columns=SHORT).round(4).to_dict("index")}


def valuation_by_league(y: pd.Series, p50: pd.Series, lo: pd.Series, hi: pd.Series, league: pd.Series,
                        tier: pd.Series | None = None) -> dict:
    """bias = mean(actual - fair) in log points: positive means the model undervalues the league."""
    out = {}
    for lg in LEAGUES:
        q = league.eq(lg)
        m = va.metrics(y[q], p50[q], lo[q], hi[q])
        out[SHORT[lg]] = {"n": m["n"], "mean_log_residual": -m["bias_log"], "rmse_log": m["rmse_log"],
                          "coverage": m["coverage"]}
        if tier is not None:
            for name in ("Strong Value", "Sell-High"):
                out[SHORT[lg]][f"{name} rate"] = float(tier[q].eq(name).mean())
    b = np.array([v["mean_log_residual"] for v in out.values()])
    return {"by_league": out, "max_abs_bias": float(np.abs(b).max()), "mean_abs_bias": float(np.abs(b).mean())}


# ---------------------------------------------------------------------------
# 3. Cross-league translation from real transfers
# ---------------------------------------------------------------------------
CORE = {"npxg_p90": "eb_npxg", "xag_p90": "eb_xag", "sca_p90": "eb_sca", "prgp_p90": "eb_prgp", "prgc_p90": "eb_prgc",
        "tkl_plus_int_p90": "eb_tkl_plus_int", "recov_p90": "eb_recov", "aerial_won_pct": "eb_aerial_won_pct",
        "pass_cmp_pct": "eb_pass_cmp_pct"}
SMALL_N = 30


def transfer_pairs(df: pd.DataFrame, feats: pd.DataFrame, shares: pd.DataFrame, age: pd.Series) -> pd.DataFrame:
    """Consecutive regular seasons (t, t+1) of one player with league, club, age and metric values on both sides."""
    c = pd.concat([df[rc.KEY + ["primary_league", "primary_club", "macro_pos", "min", "ctx_touch_log_ratio", "ctx_xg_logit"]],
                   feats[list(CORE.values())].set_axis(list(CORE), axis=1), shares], axis=1).assign(age=age)
    c["pure"] = shares.max(axis=1).ge(0.999)
    r = c[df["min"].ge(rc.REGULAR_MIN)]
    b = r.copy()
    b["season_start"] -= 1
    return r.merge(b, on=rc.KEY, suffixes=("", "_next"), validate="one_to_one").reset_index(drop=True)


def _controls(j: pd.DataFrame, m: str, context: bool) -> np.ndarray:
    a = (j["age"].to_numpy(float) - 26) / 4
    P = dummies(pd.Categorical(j["macro_pos"].fillna("DM_CM"), categories=rc.MACRO))
    S = dummies(pd.Categorical(j["season_start"], categories=range(2017, 2024)))[:, 1:]
    club = j["primary_club"].ne(j["primary_club_next"]).to_numpy(float)
    X = [P, P * j[m].to_numpy(float)[:, None], S, a, a**2, a**3, club]
    if context:
        X += [j["ctx_touch_log_ratio_next"] - j["ctx_touch_log_ratio"], j["ctx_xg_logit_next"] - j["ctx_xg_logit"]]
    return np.column_stack(X)


def transfer_shifts(j: pd.DataFrame) -> None:
    """Movers against an expectation learned from players who stayed in the same league.

    Expected t+1 value = f(own level at t by position, season, age, changed club). The level term removes
    regression to the mean (players are bought after good seasons); the club term, estimated on moves inside a
    league, removes the generic effect of changing club.
    """
    same = j["primary_league"].eq(j["primary_league_next"])
    pure = j["pure"] & j["pure_next"]
    stay, move = j[same & pure], j[~same & pure].reset_index(drop=True)
    rng = np.random.default_rng(rc.SEED)
    resid, sens = {}, {}
    for m in CORE:
        for store, ctx in ((resid, False), (sens, True)):
            beta = np.linalg.lstsq(_controls(stay, m, ctx), stay[f"{m}_next"], rcond=None)[0]
            store[m] = move[f"{m}_next"].to_numpy(float) - _controls(move, m, ctx) @ beta
    R, RC = pd.DataFrame(resid), pd.DataFrame(sens)

    def cell(q: np.ndarray) -> dict:
        uid = pd.factorize(move["fbref_player_uid"][q])[0]
        n, k, res = int(q.sum()), int(uid.max()) + 1, {}
        w = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(N_BOOT)])[:, uid]
        for m in CORE:
            d = (move.loc[q, f"{m}_next"] - move.loc[q, m]).to_numpy()
            r = R.loc[q, m].to_numpy()
            boot = (w @ r) / w.sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            base = float(move.loc[q, m].mean())
            res[m] = {"mean_before": base, "median_change": float(np.median(d)), "mean_change": float(d.mean()),
                      "adjusted_change": float(r.mean()), "adjusted_median": float(np.median(r)),
                      "ci95": [float(lo), float(hi)], "adjusted_pct_of_level": float(r.mean() / base),
                      "p": float(max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT)),
                      "adjusted_change_also_net_of_team_strength": float(RC.loc[q, m].mean())}
        return {"n": n, "players": k, "small_sample": n < SMALL_N, "metrics": res}

    o, d = move["primary_league"], move["primary_league_next"]
    out = {"direction": {}, "arrivals": {}, "departures": {}}
    every = j[~same]
    out["raw_all_switches"] = {
        f"{SHORT[a]} -> {SHORT[b]}": {"n": len(g), "small_sample": len(g) < SMALL_N, "median_change": {
            m: float((g[f"{m}_next"] - g[m]).median()) for m in CORE}, "mean_change": {
            m: float((g[f"{m}_next"] - g[m]).mean()) for m in CORE}}
        for (a, b), g in every.groupby(["primary_league", "primary_league_next"])}
    group_tables = ("direction", "arrivals", "departures")
    for a in LEAGUES:
        for b in LEAGUES:
            if a != b:
                out["direction"][f"{SHORT[a]} -> {SHORT[b]}"] = cell((o.eq(a) & d.eq(b)).to_numpy())
        out["arrivals"][SHORT[a]], out["departures"][SHORT[a]] = cell(d.eq(a).to_numpy()), cell(o.eq(a).to_numpy())
    for group in (out[k] for k in group_tables):           # Benjamini-Hochberg over each table
        cells = sorted((v for c in group.values() for v in c["metrics"].values()), key=lambda v: v["p"])
        q = 1.0
        for i in range(len(cells), 0, -1):
            q = min(q, cells[i - 1]["p"] * len(cells) / i)
            cells[i - 1]["q_fdr"] = q

    # One effect per league from every mover at once: residual = effect(new league) - effect(old league).
    D = np.column_stack([d.eq(x).astype(float) - o.eq(x).astype(float) for x in LEAGUES])
    uid = pd.factorize(move["fbref_player_uid"])[0]
    G = D @ np.linalg.pinv(D.T @ D)                        # effects sum to zero
    eff, sd = G.T @ R.to_numpy(), {}
    draws = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, uid.max() + 1, uid.max() + 1), minlength=uid.max() + 1)[uid].astype(float)
        draws.append(np.linalg.pinv((D * w[:, None]).T @ D) @ ((D * w[:, None]).T @ R.to_numpy()))
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    fit = 1 - ((R.to_numpy() - D @ eff) ** 2).sum(0) / (R.to_numpy() ** 2).sum(0)
    level = move[list(CORE)].mean()
    # Same regression on all switches, with minute shares instead of 0/1 for seasons split between leagues.
    both = [every[f"{c}{x}"].to_numpy(float) for x in ("_next", "") for c in rc.SHARE_COLS]
    De = np.column_stack(both[:5]) - np.column_stack(both[5:])
    Re = np.column_stack([every[f"{m}_next"] - _controls(every, m, False) @ np.linalg.lstsq(
        _controls(stay, m, False), stay[f"{m}_next"], rcond=None)[0] for m in CORE])
    effe = np.linalg.pinv(De.T @ De) @ De.T @ Re
    split_check = {m: float(np.corrcoef(eff[:, k], effe[:, k])[0, 1]) for k, m in enumerate(CORE)}
    out["league_effects"] = {
        "reading": "expected change of the same player's metric on joining the league, relative to the five-league average",
        "effects": {SHORT[x]: {m: {"effect": float(eff[i, k]), "ci95": [float(lo[i, k]), float(hi[i, k])],
                                   "pct_of_level": float(eff[i, k] / level[m])} for k, m in enumerate(CORE)}
                    for i, x in enumerate(LEAGUES)},
        "corr_with_effects_using_all_switches_minute_weighted": split_check,
        "share_of_mover_residual_variance_explained": {m: float(fit[k]) for k, m in enumerate(CORE)}}
    out["sample"] = {"season_pairs": len(j), "league_switches": int((~same).sum()), "used_single_league_both_seasons": len(move),
                     "dropped_split_between_leagues": int((~same & ~pure).sum()), "control_pairs_same_league": len(stay),
                     "control_pairs_changed_club": int(stay["primary_club"].ne(stay["primary_club_next"]).sum()),
                     "small_sample_threshold": SMALL_N}
    AUDIT["cross_league_transfers"] = out


def mover_attrition(df: pd.DataFrame) -> None:
    """Survivorship: of regulars who changed club, how many were regulars again a year later?"""
    a = df.loc[df["min"].ge(rc.REGULAR_MIN), rc.KEY + ["primary_league", "primary_club"]]
    b = df[rc.KEY + ["primary_league", "primary_club", "min"]].assign(season_start=df["season_start"] - 1)
    j = a.merge(b, on=rc.KEY, suffixes=("", "_next"))
    j = j[j["primary_club"].ne(j["primary_club_next"])]
    cross = j["primary_league"].ne(j["primary_league_next"])
    ok = j["min"].ge(rc.REGULAR_MIN)
    AUDIT["cross_league_transfers"]["still_regular_next_season"] = {
        "changed_league": {"n": int(cross.sum()), "rate": float(ok[cross].mean())},
        "changed_club_same_league": {"n": int((~cross).sum()), "rate": float(ok[~cross].mean())},
        "into_league": {SHORT[x]: {"n": int((cross & j["primary_league_next"].eq(x)).sum()),
                                   "rate": float(ok[cross & j["primary_league_next"].eq(x)].mean())} for x in LEAGUES}}


def pass_through(j: pd.DataFrame, base: pd.DataFrame, label: str) -> dict:
    """Do movers absorb the gap between the two league baselines?

    Slope of the adjusted change on (new league mean - old league mean, both in season t). 1 = the baseline gap is
    playing environment and centring is right; 0 = the gap reflects who plays there and centring deletes talent.
    """
    same, pure = j["primary_league"].eq(j["primary_league_next"]), j["pure"] & j["pure_next"]
    stay, move = j[same & pure], j[~same & pure].reset_index(drop=True)
    uid = pd.factorize(move["fbref_player_uid"])[0]
    rng = np.random.default_rng(rc.SEED)
    look = base[base["macro_pos_or_all"].eq(rc.ALL_POSITIONS)].set_index(["season_start", "primary_league"])
    out = {}
    for m, src in CORE.items():
        col = look[f"{src}_p90_mean" if m.endswith("_p90") else f"{src}_mean"]
        at = lambda lg: col.reindex(pd.MultiIndex.from_arrays([move["season_start"], move[lg]])).to_numpy()
        gap = at("primary_league_next") - at("primary_league")
        beta = np.linalg.lstsq(_controls(stay, m, False), stay[f"{m}_next"], rcond=None)[0]
        r = move[f"{m}_next"].to_numpy(float) - _controls(move, m, False) @ beta
        X = np.c_[np.ones(len(gap)), gap]
        boot = []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, uid.max() + 1, uid.max() + 1), minlength=uid.max() + 1)[uid]
            boot.append(np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ r)[1])
        out[m] = {"slope": float(np.linalg.lstsq(X, r, rcond=None)[0][1]),
                  "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "sd_of_baseline_gap": float(gap.std())}
    return {"baseline": label, "n_movers": len(move), "metrics": out}


def additive_vs_multiplicative(table: pd.DataFrame, df: pd.DataFrame, base: pd.DataFrame) -> dict:
    """Two ways to remove the league-season mean: x - m, or x * (season mean / m)."""
    reg = df["min"].ge(rc.REGULAR_MIN)
    cols = rc.tracked_metrics(table)
    X, L = table[cols], rc.league_season_mean(table[cols], df)
    season = X[reg].groupby(df["season_start"]).mean().loc[df["season_start"]].set_axis(X.index)
    add, mul, rebased = X - L, X * season / L, X - L + season
    share = [c for c in cols if not c.endswith("_p90") and c != "eb_npxg_per_sh"]
    ALL = base[base["macro_pos_or_all"].eq(rc.ALL_POSITIONS)]
    slope = {c: float(np.polyfit(np.log(ALL[f"{c}_mean"]), np.log(ALL[f"{c}_sd"]), 1)[0]) for c in cols}
    eta = lambda M: variance_shares(M.loc[reg, cols], df[reg])
    e0, ea, em = eta(X), eta(add), eta(mul)
    top = e0["eta2_season"].sort_values(ascending=False).index[:6]
    return {
        "max_league_eta2_left": {"before": float(e0["eta2_league"].max()), "additive": float(ea["eta2_league"].max()),
                                 "multiplicative": float(em["eta2_league"].max())},
        "season_eta2_left": {c: {"before": float(e0.at[c, "eta2_season"]), "additive": float(ea.at[c, "eta2_season"]),
                                 "multiplicative": float(em.at[c, "eta2_season"])} for c in top},
        "regulars_with_negative_rate_if_additive_result_is_put_back_on_a_per90_scale": int((rebased[reg] < 0).any(axis=1).sum()),
        "regulars_with_a_share_above_1_if_multiplicative": int((mul.loc[reg, share] > 1).any(axis=1).sum()),
        "median_slope_log_sd_on_log_mean": {"rates": float(np.median([slope[c] for c in cols if c not in share])),
                                            "shares": float(np.median([slope[c] for c in share])),
                                            "reading": "1 = spread grows with the mean (multiplicative), 0 = constant spread (additive)"},
        "rank_correlation_additive_vs_multiplicative_min": float(min(
            add.loc[reg, c].corr(mul.loc[reg, c], method="spearman") for c in cols))}


# ---------------------------------------------------------------------------
# 4. Session 2 ablation
# ---------------------------------------------------------------------------
STYLE_VARIANTS = {"before: season-centred (c18f17c)": "season", "after: league-season centred": "league_season"}


def position_mix_centre(X: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Season-centred, minus a league offset averaged over macro-positions with equal league-independent weights.

    Plain league-season centring also removes squad composition (Serie A fields more centre-backs). This
    sensitivity variant removes only the league difference between players of the same position.
    """
    S = rc.centre(X, df, "season")
    reg, share = df["min"].ge(rc.REGULAR_MIN) & df["macro_pos"].notna(), df[rc.SHARE_COLS].to_numpy()
    out = S.to_numpy(float).copy()
    for t in sorted(df["season_start"].unique()):
        q = (df["season_start"] == t).to_numpy()
        r = q & reg.to_numpy()
        g = S[r].groupby([df.loc[r, "macro_pos"], df.loc[r, "primary_league"]]).mean()
        mix = df.loc[r, "macro_pos"].value_counts(normalize=True)
        off = np.stack([sum(mix[p] * (g.loc[p, x] - S[r & df["macro_pos"].eq(p)].mean()) for p in rc.MACRO)
                        for x in rc.LEAGUES])
        out[q] -= share[q] @ off
    return pd.DataFrame(out, index=X.index, columns=X.columns)


def self_retrieval(df: pd.DataFrame, Z: np.ndarray) -> pd.DataFrame:
    """Rank of a player's own next season among all regulars of that season, with a flag for league movers."""
    reg = df["min"].ge(rc.REGULAR_MIN).to_numpy()
    d, Zr = df[reg].reset_index(drop=True), Z[reg]
    rows = []
    for t in range(2017, 2024):
        a, b = np.flatnonzero(d["season_start"] == t), np.flatnonzero(d["season_start"] == t + 1)
        D = rc._dist(Zr[a], Zr[b])
        at = {u: i for i, u in enumerate(d["fbref_player_uid"].iloc[b])}
        own = np.array([at.get(u, -1) for u in d["fbref_player_uid"].iloc[a]])
        h = own >= 0
        rank = (D[h] < D[h, own[h]][:, None]).sum(1) + 1
        la, lb = d["primary_league"].to_numpy(object)[a[h]], d["primary_league"].to_numpy(object)[b[own[h]]]
        rows.append(pd.DataFrame({"uid": d["fbref_player_uid"].to_numpy(object)[a[h]], "season_start": t, "rank": rank,
                                  "moved_league": la != lb}))
    return pd.concat(rows, ignore_index=True)


def _retrieval(r: pd.DataFrame) -> dict:
    return {"n": len(r), "self_in_top10": float(r["rank"].le(10).mean()), "median_rank": float(r["rank"].median()),
            "mrr": float((1 / r["rank"]).mean())}


def cluster_boot(uid: pd.Series, *values: np.ndarray, stat=lambda *m: m[0], n: int = N_BOOT) -> list[float]:
    """Player bootstrap 95% CI for a function of weighted means."""
    rng, code = np.random.default_rng(rc.SEED), pd.factorize(uid)[0]
    k = code.max() + 1
    sums = np.stack([np.bincount(code, v, k) for v in values] + [np.bincount(code, minlength=k)])
    draws = []
    for _ in range(n):
        s = sums[:, rng.integers(0, k, k)].sum(1)
        draws.append(stat(*(s[:-1] / s[-1])))
    return np.percentile(draws, [2.5, 97.5]).tolist()


def twin_lists(df: pd.DataFrame, Z: np.ndarray, roles: pd.DataFrame, k: int = 5) -> tuple[dict, dict]:
    idx = rc.TwinIndex(df, Z, roles)
    league = df.set_index(rc.KEY)["primary_league"]
    marquee = {}
    for m in rc.MARQUEE:
        t = idx.find(m, 2024, k=k)
        lg = league.reindex(pd.MultiIndex.from_frame(t[["twin_uid", "twin_season_start"]])).map(SHORT).to_numpy()
        marquee[m] = [{"twin": a, "club": c, "league": x, "similarity": round(float(s), 1)}
                      for a, c, x, s in zip(t["twin_player"], t["twin_club"], lg, t["similarity_score"])]
    targets = np.flatnonzero(idx.ref["season_start"].isin(rc.TWIN_SEASONS))
    al = pd.concat([idx.query(c) for c in np.array_split(targets, 10)], ignore_index=True)
    own = league.reindex(pd.MultiIndex.from_frame(al[rc.KEY])).to_numpy()
    tw = league.reindex(pd.MultiIndex.from_frame(al[["twin_uid", "twin_season_start"]])).to_numpy()
    r = df[df["min"].ge(rc.REGULAR_MIN) & df["season_start"].isin(rc.TWIN_SEASONS)]
    p = r.groupby("season_start")["primary_league"].value_counts(normalize=True)
    return marquee, {"same_league_share_of_top10": float((own == tw).mean()),
                     "same_league_share_expected_by_chance": float((p**2).groupby("season_start").sum().mean())}


ROLE_K, ROLE_SEEDS = 10, 8


def fixed_k_roles(df: pd.DataFrame, X: pd.DataFrame, tag: str, seeds: int = ROLE_SEEDS, temporal: bool = True) -> dict:
    """K = 10, full covariance, production restarts: the same model in every space, so only the features differ.

    The labelled fit is the best BIC of the first 5 seeds, which is exactly the production rule.
    """
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    reg, season = df["min"].ge(rc.REGULAR_MIN).to_numpy(), df["season_start"].to_numpy()
    scaler, pca = rc.fit_space(X[reg].values)
    Z = scaler.transform(X.values)
    S = pca.transform(Z)
    fits = rc.cached(f"fixed{tag}", S[reg], (ROLE_K, seeds, rc.FINAL_INITS), lambda: rc.best_gmms(
        [(S[reg], ROLE_K, "full", 10 + i, rc.FINAL_INITS) for i in range(seeds)]))
    L = [g.predict(S[reg]) for g in fits]
    best = int(np.argmin([g.bic(S[reg]) for g in fits[: rc.N_SEEDS]]))
    aris, first = rc.pairwise_ari(L), rc.pairwise_ari(L[: rc.N_SEEDS])
    macro = df["macro_pos"].fillna("unresolved")
    try:
        names, problem = rc.name_roles(pd.DataFrame(Z, columns=rc.STYLE_FEATURES, index=df.index)[reg], L[best], macro[reg])[0], None
    except RuntimeError as e:
        names, problem = {c: f"cluster {c}" for c in range(ROLE_K)}, str(e)
    lab = fits[best].predict(S)
    out = {"Z": Z, "role": pd.Series(lab, index=df.index).map(names), "audit": {
        "k": ROLE_K, "covariance": "full", "pcs": int(pca.n_components_),
        "pca_variance": float(pca.explained_variance_ratio_.sum()), "bic": float(fits[best].bic(S[reg])),
        "silhouette": float(silhouette_score(S[reg], L[best], sample_size=4000, random_state=rc.SEED)),
        "smallest_role_share": float(np.bincount(L[best]).min() / reg.sum()), "seeds": seeds,
        "seed_ari_min_first_5": min(first), "seed_ari_min_all": min(aris), "seed_ari_mean_all": float(np.mean(aris)),
        "naming_problem": problem}}
    if temporal:
        old, new = reg & (season <= 2021), reg & (season >= 2022)
        sc2, pca2 = rc.fit_space(X[old].values)
        S2 = pca2.transform(sc2.transform(X.values))
        refits = rc.cached(f"fixed_temporal{tag}", S2[old], (ROLE_K, rc.N_SEEDS, rc.FINAL_INITS), lambda: rc.best_gmms(
            [(S2[old], ROLE_K, "full", rc.SEED + i, rc.FINAL_INITS) for i in range(rc.N_SEEDS)]))
        ari, agree = [], []
        for g in refits:
            l2, overlap = g.predict(S2), np.zeros((ROLE_K, ROLE_K))
            np.add.at(overlap, (lab[old], l2[old]), 1)
            x, y = linear_sum_assignment(-overlap)
            m = np.array([dict(zip(y, x))[i] for i in l2[new]])
            ari.append(float(adjusted_rand_score(lab[new], m)))
            agree.append(float((lab[new] == m).mean()))
        i = int(np.argmax([g.lower_bound_ for g in refits]))
        out["audit"] |= {"temporal_ari": ari[i], "temporal_same_role": agree[i], "temporal_ari_by_refit_seed": ari,
                         "temporal_ari_mean": float(np.mean(ari))}
    return out


def session2_roles(df: pd.DataFrame, feats: pd.DataFrame) -> None:
    raw = rc.style_matrix(df, feats, "none")
    spaces = {n: rc.centre(raw, df, how) for n, how in STYLE_VARIANTS.items()}
    spaces["sensitivity: league offset at fixed position mix"] = position_mix_centre(raw, df)
    reg = df["min"].ge(rc.REGULAR_MIN)
    r = df[reg]
    out, twins, labels, ranks = {}, {}, {}, {}
    for i, (name, X) in enumerate(spaces.items()):
        full = i < len(STYLE_VARIANTS)
        fit = fixed_k_roles(df, X, f"_cal{i}", ROLE_SEEDS if full else rc.N_SEEDS, temporal=full)
        a, role = fit["audit"], fit["role"][reg]
        labels[name], ranks[name] = role, self_retrieval(df, fit["Z"])
        if full:                                    # what the production selection rule does in this space
            Sx = rc.fit_space(X[reg].values)
            S = Sx[1].transform(Sx[0].transform(X[reg].values))
            params = (rc.K_GRID, rc.N_SEEDS, rc.SELECT_INITS, rc.FINAL_INITS, rc.MIN_CLUSTER_SHARE, rc.ARI_GATE)
            g, table, _ = rc.cached(f"select_cal{i}", S, params, lambda: rc.select_gmm(S))
            a["production_selection"] = {
                "chosen": f"K={g.n_components} {g.covariance_type}",
                "seed_ari_min_with_30_restarts": {f"K={t['k']} {t['covariance']}": round(t["ari_min_final_restarts"], 3)
                                                  for t in table if "ari_min_final_restarts" in t}}
        season = pd.crosstab(role, r["season_start"])
        exp = np.outer(season.sum(axis=1), season.sum(axis=0)) / season.to_numpy().sum()
        q = ranks[name]["moved_league"]
        out[name] = a | {
            "league_skew": role_league_skew(r["primary_league"], role, r["macro_pos"]),
            "season_chi2": float(((season - exp) ** 2 / exp).to_numpy().sum()),
            "next_season_self_retrieval": {"all": _retrieval(ranks[name]), "same_league": _retrieval(ranks[name][~q]),
                                           "moved_league": _retrieval(ranks[name][q])}}
        roles = pd.DataFrame({"role_name": fit["role"]})
        marquee, same = twin_lists(df, fit["Z"], roles)
        out[name] |= same
        twins[name] = marquee
        say(f"{name}: seed ARI min {a['seed_ari_min_all']:.3f} mean {a['seed_ari_mean_all']:.3f}, "
            f"temporal {a.get('temporal_ari', np.nan):.3f}, league chi2 {out[name]['league_skew']['chi2']:.0f}")
    b, a = list(spaces)[:2]
    diff = {}
    for q, m in (("all", slice(None)), ("moved_league", ranks[b]["moved_league"])):
        x, y = ranks[b].loc[m, "rank"].le(10).to_numpy(float), ranks[a].loc[m, "rank"].le(10).to_numpy(float)
        diff[q] = {"top10_gain": float((y - x).mean()), "ci95": cluster_boot(ranks[b].loc[m, "uid"], y - x)}
    from sklearn.metrics import adjusted_rand_score
    out["after_vs_before"] = {
        "role_ari": float(adjusted_rand_score(labels[a], labels[b])), "self_retrieval_top10": diff,
        "marquee_top5_overlap": {m: len({t["twin"] for t in twins[b][m]} & {t["twin"] for t in twins[a][m]}) for m in rc.MARQUEE}}
    AUDIT["session2_roles_and_twins"] = out
    AUDIT["session2_marquee_twins_2024_25"] = {m: {n: twins[n][m] for n in list(spaces)[:2]} for m in rc.MARQUEE}


def session2_conversion(df: pd.DataFrame) -> None:
    ok = (df["min"].ge(rc.REGULAR_MIN) & df["macro_pos_source"].eq("lineup")).to_numpy()
    y = df.loc[ok, "macro_pos"].map({m: i for i, m in enumerate(rc.MACRO)}).to_numpy(int)
    out, ll, auc = {}, {}, {}
    for name, how in STYLE_VARIANTS.items():
        X = rc.conversion_features(df, how=how)
        res = {}
        for scheme, as_of in (("pooled_groupkfold", False), ("stored_scheme_seasons_to_t", True)):
            P, _, _ = rc.grouped_probs("logistic", X, df, as_of=as_of)
            res[scheme] = rc.score_probs(P, df)
            ll[name, scheme] = -np.log(np.clip(P[ok][np.arange(len(y)), y], 1e-12, 1))
        j = rc.switch_pairs(df, P)
        g = j["genuine_switch"]
        for cohort, q in (("all_switches", g), ("first_time", g & j["prior_starts_new"].lt(rc.ALREADY_PLAYED_STARTS))):
            stay = j[~j["changed_label"]]
            pool = {(o, d): np.sort(stay.loc[stay["macro_pos"].eq(o), f"p_{d}"]) for o in rc.MACRO for d in rc.MACRO}
            sw = j[q]
            win = [(np.searchsorted(pool[o, d], p) + np.searchsorted(pool[o, d], p, "right")) / 2 / len(pool[o, d])
                   for o, d, p in zip(sw["macro_pos"], sw["macro_pos_next"],
                                      (sw.at[i, f"p_{sw.at[i, 'macro_pos_next']}"] for i in sw.index))]
            win = np.array(win)                 # mean = the stratified AUROC of rc.switch_test
            auc[name, cohort] = (sw["fbref_player_uid"], win)
            res[cohort] = {"n": len(sw), "auroc": float(win.mean()), "ci95": cluster_boot(sw["fbref_player_uid"], win)}
        obs, pred, lg = np.eye(5)[y], P[ok], df.loc[ok, "primary_league"].to_numpy(object)
        res["league_calibration_gap"] = {
            "reading": "mean |predicted - actual| share of a position within a league",
            "mean_abs": float(np.mean([np.abs(pred[lg == x].mean(0) - obs[lg == x].mean(0)) for x in LEAGUES])),
            "max_abs": float(max(np.abs(pred[lg == x].mean(0) - obs[lg == x].mean(0)).max() for x in LEAGUES))}
        res["log_loss_by_league"] = {SHORT[x]: float(ll[name, "stored_scheme_seasons_to_t"][lg == x].mean()) for x in LEAGUES}
        out[name] = res
        s = res["stored_scheme_seasons_to_t"]
        say(f"conversion {name}: log-loss {s['log_loss']:.4f}, macro-F1 {s['macro_f1']:.4f}, "
            f"AUROC {res['all_switches']['auroc']:.3f} / first-time {res['first_time']['auroc']:.3f}")
    b, a = STYLE_VARIANTS
    uid = df.loc[ok, "fbref_player_uid"]
    out["after_minus_before"] = {
        **{f"log_loss {s}": {"diff": float((ll[a, s] - ll[b, s]).mean()), "ci95": cluster_boot(uid, ll[a, s] - ll[b, s])}
           for s in ("pooled_groupkfold", "stored_scheme_seasons_to_t")},
        **{f"auroc {c}": {"diff": float((auc[a, c][1] - auc[b, c][1]).mean()),
                          "ci95": cluster_boot(auc[b, c][0], auc[a, c][1] - auc[b, c][1])}
           for c in ("all_switches", "first_time")}}
    AUDIT["session2_conversion"] = out


# ---------------------------------------------------------------------------
# 5. Session 3 ablation
# ---------------------------------------------------------------------------
RELATIVE = {f for fs in va.LEAGUE_RELATIVE.values() for f in fs}
PILLARS_A = {p: [f for f in fs if f not in RELATIVE] for p, fs in va.CORE_PILLARS.items()}
PCT = [f for fs in va.CORE_PILLARS.values() for f in fs if f.endswith("_lg_pos_pct")]
PILLARS_D = {p: fs + [f for f in PCT if f in va.CORE_PILLARS[p]] for p, fs in PILLARS_A.items()}
A, B, C = "A: season-centred metrics (3ceca99)", "B: league-season centred metrics", "C: A + key league-relative metrics"
D = "control: A + the same position percentiles, season-wide (league ignored)"
VARIANTS = {A: PILLARS_A, B: PILLARS_A, C: va.CORE_PILLARS, D: PILLARS_D}
ADOPTED = C


def valuation_variants() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Forward folds 2020-2024 for every variant with the production steps: tuning on inner folds, P20/P50/P80, drift
    correction and calibration from earlier folds. Only the feature matrix differs."""
    con = va.guarded_connect()
    try:
        inp = va.load_inputs(con)
    finally:
        con.close()
    d = va.assemble(inp, "season")
    dB = va.assemble(inp, "league_season")
    X = va.style_frame(d, inp["eb"])
    flat = lambda v: [f for fs in VARIANTS[v].values() for f in fs]
    wide = d.copy()                                   # percentile within season x position over all five leagues
    for f in PCT:
        x = inp["eb"].set_index(va.KEY)[f.removesuffix("_lg_pos_pct")].reindex(pd.MultiIndex.from_frame(d[va.KEY])).to_numpy()
        for (t, pos), i in d.assign(p=d["macro_pos"].fillna("ALL")).groupby(["season_start", "p"]).indices.items():
            r = d["season_start"].eq(t) & d["min"].ge(va.REGULAR_MIN) & (d["macro_pos"].eq(pos) | (pos == "ALL"))
            ref = np.sort(x[r.to_numpy()])
            wide.loc[d.index[i], f] = 50 * (np.searchsorted(ref, x[i], "left") + np.searchsorted(ref, x[i], "right")) / len(ref)
    seasons = [va.WARMUP] + va.FORWARD
    P = {t: va.roles_as_of(d, X, t - 1) for t in seasons}
    folds = {(v, t): va.Fold(x, va.design(x, P[t], flat(v)), t)
             for v, x in ((A, d), (B, dB), (C, d), (D, wide)) for t in seasons}
    o, best = score_variants(d, folds, VARIANTS)
    return o, d, folds, best


def score_variants(d: pd.DataFrame, folds: dict, variants: dict[str, dict[str, list[str]]]) -> tuple[pd.DataFrame, dict]:
    """Production steps for every (variant, season) fold: tuning, quantile fits, drift correction, calibration, tiers."""
    seasons = [va.WARMUP] + va.FORWARD
    best, smear, _ = va.tune(folds)
    jobs = [j for (v, t), f in folds.items() for j in va.model_jobs(f, (v, t), best[v, t]) if j["id"][-1] not in ("huber", "anchored")]
    res = va.run_jobs(sorted(jobs, key=lambda j: -len(j["y"]) * j.get("seeds", 1)))
    out = []
    for v, pillars in variants.items():
        hist = []
        for t in seasons:
            o = va.collect(d, folds[v, t].te, folds[v, t].level, res, (v, t), smear[v, t], pillars)
            if t in va.FORWARD:
                past = pd.concat(hist)
                va.apply_drift(o, va.drift_correction(d, past, o.index))
                va.apply_offsets(o, *va.conformal_offsets(past))
                out.append(o.assign(variant=v, season=t))
            hist.append(o[["y", "p50_raw", "raw_p20", "raw_p80"]])
    o = pd.concat(out).join(d[va.KEY + ["primary_league"]])
    o["confidence"] = va.confidence_score(d.loc[o.index].reset_index(drop=True), (o["p80"] - o["p20"]).reset_index(drop=True)).to_numpy()
    o["tier"] = np.select([(o["y"] < o["p20"]) & o["confidence"].ge(va.STRONG_CONFIDENCE), o["y"] > o["p80"]],
                          ["Strong Value", "Sell-High"], "Other")
    return o, best


REPLICATES = 6


def seed_replicates(d: pd.DataFrame, folds: dict, best: dict, variants: list[str] = list(VARIANTS), ref: str = A) -> dict:
    """The variants differ by less than 0.001 RMSE, so refit P50 with other bagging seeds: is any gap repeatable?

    Each replicate is a 3-seed bag like the stored model, with the same drift correction from earlier folds.
    """
    jobs = [f.job((v, t, i, s), params=best[v, t], objective="quantile",
                  extra={"alpha": 0.5, "bagging_seed": 1000 + 10 * i + s, "feature_fraction_seed": 5000 + 10 * i + s})
            for (v, t), f in folds.items() for i in range(REPLICATES) for s in range(3)]
    res, rows = va.run_jobs(jobs), []
    for v in variants:
        for i in range(REPLICATES):
            hist, out = [], []
            for t in [va.WARMUP] + va.FORWARD:
                f = folds[v, t]
                o = pd.DataFrame({"y": d.loc[f.te, "y"], "p50_raw": np.mean([res[v, t, i, s]["pred"] for s in range(3)], axis=0)
                                  + f.level}, index=f.te)
                if t in va.FORWARD:
                    out.append(o.assign(p50=o["p50_raw"] + va.drift_correction(d, pd.concat(hist), o.index).sum(axis=1)))
                hist.append(o)
            o = pd.concat(out)
            bias = (o["y"] - o["p50"]).groupby(d.loc[o.index, "primary_league"]).mean()
            rows.append({"variant": v, "replicate": i, "rmse": va.metrics(o["y"], o["p50"])["rmse_log"],
                         "max_abs_bias": float(bias.abs().max()), "mean_abs_bias": float(bias.abs().mean()),
                         **{f"bias {SHORT[k]}": float(x) for k, x in bias.items()}})
    t = pd.DataFrame(rows).drop(columns="replicate")
    g = t.groupby("variant")
    return {"replicates": REPLICATES, "mean": g.mean().to_dict("index"), "sd": g.std().to_dict("index"),
            f"share_of_replicate_pairs_better_than_{ref[0]}": {
                v: {c: float((t.loc[t["variant"].eq(v), c].to_numpy()[:, None] < t.loc[t["variant"].eq(ref), c].to_numpy()[None]).mean())
                    for c in ("rmse", "max_abs_bias", "mean_abs_bias")} for v in variants if v != ref}}


def session3() -> None:
    (o, d, folds, best), out = valuation_variants(), {}
    q = {v: o[o["variant"].eq(v)] for v in VARIANTS}
    for v, x in q.items():
        m = va.metrics(x["y"], x["p50"], x["p20"], x["p80"])
        out[v] = {"overall": m, "l2_rmse_log": va.metrics(x["y"], x["l2"])["rmse_log"],
                  "p50_before_drift_correction": {
                      **{k: va.metrics(x["y"], x["p50_raw"])[k] for k in ("rmse_log", "bias_log")},
                      "mean_log_residual_by_league": {SHORT[g]: float(e.mean()) for g, e in
                                                      (x["y"] - x["p50_raw"]).groupby(x["primary_league"])}},
                  "rmse_by_season": {int(t): va.metrics(g["y"], g["p50"])["rmse_log"] for t, g in x.groupby("season")},
                  **valuation_by_league(x["y"], x["p50"], x["p20"], x["p80"], x["primary_league"], x["tier"])}
        say(f"{v}: RMSE {m['rmse_log']:.4f}, max league bias {out[v]['max_abs_bias']:.3f}")
    e = {v: ((x["p50"] - x["y"]) ** 2).to_numpy() for v, x in q.items()}
    gain = lambda a, b: float(np.sqrt(b) - np.sqrt(a))
    out["paired_rmse_difference_vs_A"] = {
        v: {"diff": gain(e[A].mean(), e[v].mean()), "ci95_player_bootstrap": cluster_boot(q[A]["fbref_player_uid"], e[A], e[v], stat=gain),
            "by_league": {SHORT[g]: {"diff": gain(e[A][i].mean(), e[v][i].mean()),
                                     "ci95": cluster_boot(q[A]["fbref_player_uid"][i], e[A][i], e[v][i], stat=gain)}
                          for g in LEAGUES for i in [q[A]["primary_league"].eq(g).to_numpy()]}} for v in (B, C, D)}
    out["adopted"] = ADOPTED
    out["seed_replicates"] = seed_replicates(d, folds, best)
    AUDIT["session3_variants"] = out


# ---------------------------------------------------------------------------
# 6. Orchestration
# ---------------------------------------------------------------------------
def translation_table() -> pd.DataFrame:
    x, rows, back = AUDIT["cross_league_transfers"], [], {v: k for k, v in SHORT.items()}
    for kind in ("direction", "arrivals", "departures"):
        for name, c in x[kind].items():
            a, b = name.split(" -> ") if kind == "direction" else (None, name) if kind == "arrivals" else (name, None)
            for m, v in c["metrics"].items():
                rows.append({"kind": kind, "from_league": back.get(a, "any"), "to_league": back.get(b, "any"), "metric": m,
                             "n": c["n"], "small_sample": int(c["small_sample"]), "mean_before": v["mean_before"],
                             "median_change": v["median_change"], "mean_change": v["mean_change"],
                             "adjusted_change": v["adjusted_change"], "adjusted_pct_of_level": v["adjusted_pct_of_level"],
                             "ci_low": v["ci95"][0], "ci_high": v["ci95"][1], "q_fdr": v["q_fdr"]})
    return pd.DataFrame(rows).assign(transfer_window="2017-2024", descriptive_only=1)


def main() -> None:
    t0 = time.time()
    con = rc.sqlite3.connect(f"file:{rc.DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        df, feats = rc.prepare(con)
        age = pd.read_sql("SELECT fbref_player_uid, season_start, age_june30 FROM player_season_master", con)
        roles = pd.read_sql("SELECT fbref_player_uid, season_start, role_name FROM player_tactical_roles", con)
        oof = pd.read_sql("SELECT * FROM player_valuation_oof WHERE is_strict_oof = 1 AND is_regular = 1", con)
    finally:
        con.close()
    rc.AUDIT.clear()
    table = rc.feature_table(df, feats)
    base = rc.league_season_baselines(table, df)
    metric_variance(df, feats)
    r = df[df["min"].ge(rc.REGULAR_MIN)].merge(roles, on=rc.KEY)
    AUDIT["role_league_skew"] = role_league_skew(r["primary_league"], r["role_name"], r["macro_pos"])
    AUDIT["stored_valuation_by_league"] = valuation_by_league(
        np.log(oof["mv_entry_eur"]), oof["fair_value_log_p50"], oof["fair_value_log_p20"], oof["fair_value_log_p80"],
        oof["primary_league"], oof["moneyball_tier"])
    AUDIT["centring_choice"] = additive_vs_multiplicative(table, df, base)
    j = transfer_pairs(df, feats, df[rc.SHARE_COLS], df[rc.KEY].merge(age, on=rc.KEY, how="left")["age_june30"])
    transfer_shifts(j)
    mover_attrition(df)
    AUDIT["cross_league_transfers"]["baseline_gap_pass_through"] = {
        "reading": pass_through.__doc__, **pass_through(j, base, rc.ALL_POSITIONS)}
    say(f"diagnostic done ({time.time() - t0:.0f}s)")
    session2_roles(df, feats)
    session2_conversion(df)
    say(f"Session 2 ablation done ({time.time() - t0:.0f}s)")
    session3()
    AUDIT["decisions"] = {"roles_and_twins": rc.STYLE_CENTRE, "conversion": rc.CONV_CENTRE, "valuation": ADOPTED,
                          "stored_relative_metric": "additive: metric - minute-weighted league-season mean"}
    con = rc.sqlite3.connect(rc.DB_PATH)
    try:
        translation_table().to_sql("league_transfer_translation", con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()
    AUDIT_JSON.write_text(json.dumps(AUDIT, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
