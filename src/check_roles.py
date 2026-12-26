"""Acceptance gate for the Session 2 tables (roles, twins, conversion).

Run:  python -m src.check_roles      (exit code 1 if any gate fails)

The leakage gates do not trust the audit file: they record which columns SQLite really reads, rebuild the
features with every later season deleted, and refit the role model with a seed the build never used.
"""
from __future__ import annotations

import json
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy import stats

from src import roles_and_conversion as rc

MIN_ARI = 0.80
CAUSAL_SEASON = 2022
TABLES = ["player_season_features_eb", "player_tactical_roles", "player_tactical_twins", "player_conversion_probs"]


class Gates:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, name: str, ok, value, expected: str) -> None:
        self.rows.append({"gate": name, "passed": bool(ok), "value": value, "expected": expected})


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.to_string(index=False) if len(df) else "(no rows)")


def bad_numbers(t: pd.DataFrame) -> int:
    return int((~np.isfinite(t.select_dtypes("number").to_numpy(float))).sum())


# ---------------------------------------------------------------------------
def rebuild_with_read_log(con: sqlite3.Connection):
    """Rebuild all model inputs while SQLite reports every (table, column) it reads."""
    reads: set[tuple[str, str]] = set()

    def authorizer(action, a, b, *_):
        if action == sqlite3.SQLITE_READ:
            reads.add((a, b))
        return sqlite3.SQLITE_OK

    con.set_authorizer(authorizer)
    master, stints = rc.load_master(con), rc.load_stints(con)
    df, feats = rc.build_features(master, stints)
    df = rc.add_macro_positions(df, con)
    con.set_authorizer(None)
    return df, feats, master, stints, reads


def check_integrity(g: Gates, t: dict[str, pd.DataFrame], n_master: int) -> None:
    feats, roles, twins, conv = (t[x] for x in TABLES)
    for name in (TABLES[0], TABLES[1], TABLES[3]):
        d = t[name]
        g.add(f"{name}: one row per outfield player-season",
              len(d) == n_master and not d.duplicated(rc.KEY).any(), len(d), str(n_master))
    g.add("NaN/inf in EB feature table", bad_numbers(feats) == 0, bad_numbers(feats), "0")
    g.add("NaN/inf in PCA coordinates and role probabilities", bad_numbers(roles) == 0, bad_numbers(roles), "0")
    g.add("NaN/inf in twins", bad_numbers(twins) == 0, bad_numbers(twins), "0")
    p = conv[[f"prob_{m}" for m in rc.MACRO]]
    g.add("NaN/inf in conversion probabilities", bad_numbers(p) == 0, bad_numbers(p), "0")
    known = conv[conv["macro_pos"].notna()]
    g.add("NaN secondary probability where macro_pos is known", known["secondary_prob"].notna().all(),
          int(known["secondary_prob"].isna().sum()), "0")
    pr = roles[[c for c in roles if c.startswith("prob_role_")]]
    for name, q in (("role", pr), ("conversion", p)):
        err = float((q.sum(axis=1) - 1).abs().max())
        g.add(f"{name} probabilities sum to 1", err < 1e-5 and (q.to_numpy() >= 0).all(), f"{err:.1e}", "< 1e-5")
    reg = roles["min"] >= rc.REGULAR_MIN
    g.add("role_fit_sample marks exactly the >= 900-minute rows", (roles["role_fit_sample"].eq(1) == reg).all(),
          int(roles["role_fit_sample"].sum()), str(int(reg.sum())))


def check_eb(g: Gates, audit: dict, df: pd.DataFrame, feats: pd.DataFrame, stored: pd.DataFrame) -> None:
    pri = audit["eb_priors"]["full_window"] + audit["eb_priors"]["expanding_windows"]
    k = np.array([p["k"] for p in pri])
    g.add("every learned prior strength k > 0", (k > 0).all() and np.isfinite(k).all(),
          f"{len(k)} priors, min {k.min():.2f}", "> 0")
    g.add("priors decided by a numeric bound instead of data", not audit["eb_priors"]["bounds_hit"],
          len(audit["eb_priors"]["bounds_hit"]), "0")

    e = df["exposure_90s"]
    worst, outside = 1.0, 0
    prior = {(p["prior_through"], p["group"], p["metric"]): p["mu"] for p in pri}
    keys = list(zip(df["season_start"], df["pos_group"]))
    for m, col in rc.COUNT_METRICS.items():
        w = feats[f"w_{m}"]
        for _, idx in df.groupby(["season_start", "pos_group"]).groups.items():
            worst = min(worst, stats.spearmanr(e[idx], w[idx]).statistic)
        raw = (df[col] / e.replace(0, np.nan)).to_numpy()
        mu = np.array([prior[s, gr, m] for s, gr in keys])
        eb, ok = feats[f"eb_{m}"].to_numpy(), e.gt(0).to_numpy()
        lo, hi = np.minimum(raw, mu), np.maximum(raw, mu)
        outside += int(((eb < lo - 1e-9) | (eb > hi + 1e-9))[ok].sum())
    g.add("reliability weight strictly follows minutes (worst rank correlation)", worst > 0.999999, round(worst, 6), "1.0")
    g.add("EB estimates outside [raw rate, prior mean]", outside == 0, outside, "0")
    bins = pd.cut(df["min"], [0, 270, 900, 1800, 1e4], labels=["<270", "270-900", "900-1800", "1800+"])
    shift = pd.DataFrame({m: (feats[f"eb_{m}"] - df[c] / e.replace(0, np.nan)).abs().groupby(bins, observed=True).median()
                          for m, c in rc.COUNT_METRICS.items() if m not in ("npg", "ast")})
    mono = shift.diff().iloc[1:].le(0)
    dense = [m for m in shift if df[rc.COUNT_METRICS[m]].gt(0).mean() > 0.75]     # medians are not 0-inflated
    g.add("median |EB - raw| falls in every minutes band", mono[dense].all().all(),
          f"{int(mono[dense].all().sum())}/{len(dense)} metrics", "all")
    rmse = pd.DataFrame(audit["eb_next_season_rmse"])
    wins = int((rmse["rmse_eb"] < rmse["rmse_raw"]).sum())
    g.add("EB predicts next season better than raw rates", wins == len(rmse), f"{wins}/{len(rmse)} buckets", "all")
    same = stored.rename(columns={f"{p}_{m}_p90": f"{p}_{m}" for p in ("eb", "adj") for m in rc.COUNT_METRICS})[feats.columns]
    g.add("stored features reproduce from source", np.allclose(same, feats, atol=1e-9),
          f"max diff {np.abs(same.to_numpy() - feats.to_numpy()).max():.1e}", "identical")
    eff = pd.DataFrame(audit["team_adjustment"]["effect"])
    hot = eff[eff["r_touch_before"].abs() >= 0.25]
    ratio = float((hot["r_touch_after"].abs() / hot["r_touch_before"].abs()).mean())
    g.add("team-dominance correlation left after adjustment", ratio < 0.5 and
          (hot["r_touch_after"].abs() < hot["r_touch_before"].abs()).all(), f"{ratio:.0%} of original", "< 50%")
    g.add("adjustment keeps player ranks recognisable", eff["rank_corr_raw_vs_adj"].min() > 0.6,
          round(eff["rank_corr_raw_vs_adj"].min(), 2), "> 0.6 (worst metric x group)")


def check_leakage(g: Gates, reads, df, feats, master, stints, audit) -> None:
    cols = {c for _, c in reads}
    hit = sorted(c for c in cols if c.startswith(rc.FORBIDDEN_PREFIXES) or c in rc.FORBIDDEN_COLS
                 or "contract" in c or "market_value" in c)
    g.add("valuation / snapshot-position columns actually read by SQLite", not hit, hit or f"0 of {len(cols)} columns", "0")
    tables = sorted({t for t, _ in reads})
    g.add("tables read", set(tables) <= {"player_season_master", "fbref_stints", "tm_season_lineups"}, tables,
          "master, stints, line-ups only")
    # Delete every season after 2022: 2022 features must not move.
    old = master[master["season_start"] <= CAUSAL_SEASON].reset_index(drop=True)
    d2, f2 = rc.build_features(old, stints[stints["season_start"] <= CAUSAL_SEASON])
    now = (df["season_start"] <= CAUSAL_SEASON).to_numpy()
    same = np.abs(f2.to_numpy() - feats[now].to_numpy()).max()
    x = np.abs(rc.conversion_features(d2)[rc.CONV_EB].to_numpy() - rc.conversion_features(df)[now][rc.CONV_EB].to_numpy())
    g.add(f"EB features to {CAUSAL_SEASON} unchanged when later seasons are deleted", same < 1e-9, f"{same:.1e}", "0")
    g.add("conversion features unchanged when later seasons are deleted", x.max() < 1e-9, f"{x.max():.1e}", "0")
    zone = [c for c in audit["conversion"]["features"] if any(t in c for t in rc.ZONE_TOKENS)]
    g.add("pitch-zone columns in conversion features", not zone and audit["conversion"]["features"] == rc.CONV_FEATURES,
          zone or f"0 of {len(rc.CONV_FEATURES)}", "0")


BASE_KEY = ["season_start", "primary_league", "macro_pos_or_all"]


def check_league_layer(g: Gates, con, df, feats, master, stints, stored: pd.DataFrame, base: pd.DataFrame) -> None:
    cols = rc.tracked_metrics(stored)
    want = df["season_start"].nunique() * len(rc.LEAGUES) * (1 + len(rc.MACRO))
    stats_ = [f"{c}{x}" for c in cols for x in ("_mean", "_sd")]
    g.add("league_season_baselines: every season x league x position, every metric",
          len(base) == want and not base.duplicated(BASE_KEY).any() and set(stats_) <= set(base) and bad_numbers(base) == 0
          and base[[c for c in stats_ if c.endswith("_sd")]].gt(0).all().all() and base["n_players"].ge(20).all(),
          f"{len(base)} rows, {len(cols)} metrics, smallest cell {base['n_players'].min()} players", f"{want} rows, 0 gaps, SD > 0")
    vs, pct = [f"{c}_vs_lg" for c in cols], [f"{c}_lg_pos_pct" for c in rc.PCT_METRICS]
    bad = bad_numbers(stored[vs + pct])
    g.add("NaN/inf in league-relative columns", bad == 0 and stored[pct].to_numpy().min() >= 0
          and stored[pct].to_numpy().max() <= 100 + 1e-9, f"{bad} in {len(vs)} _vs_lg + {len(pct)} _lg_pos_pct", "0, percentiles 0-100")

    table = rc.feature_table(df, feats)
    now = rc.league_season_baselines(table, df)
    err = max(np.abs(now[stats_].to_numpy() - base[stats_].to_numpy()).max(), np.abs(table[vs + pct].to_numpy() - stored[vs + pct].to_numpy()).max())
    g.add("league baselines and relative columns reproduce from source", err < 1e-9, f"max diff {err:.1e}", "identical")

    # Two altered futures: later seasons deleted, and later seasons kept but with every statistic multiplied by 3.
    cut = CAUSAL_SEASON
    fake = master.copy()
    fake[rc.STAT_COLS] = fake[rc.STAT_COLS].astype(float)
    late = fake["season_start"] > cut
    fake.loc[late, [*rc.STAT_COLS, "npg", "aerial_duels", "touches_zone", "pass_len", "prg_actions"]] *= 3
    worlds = {"deleted": (master[~late].reset_index(drop=True), stints[stints["season_start"] <= cut]), "scrambled": (fake, stints)}
    past, was = base[base["season_start"] <= cut], stored[stored["season_start"] <= cut]
    for name, (m, s) in worlds.items():
        d2, f2 = rc.build_features(m, s)
        d2 = rc.add_macro_positions(d2, con)
        t2 = rc.feature_table(d2, f2)
        b2 = rc.league_season_baselines(t2, d2)
        b2, t2 = b2[b2["season_start"] <= cut], t2[t2["season_start"] <= cut]
        e1 = np.abs(b2[stats_].to_numpy() - past[stats_].to_numpy()).max()
        e2 = np.abs(t2[vs + pct].to_numpy() - was[vs + pct].to_numpy()).max()
        g.add(f"league baselines and relative columns to {cut} when later seasons are {name}", e1 < 1e-12 and e2 < 1e-9,
              f"baselines {e1:.1e}, columns {e2:.1e}", "0 (machine precision)")

    # Recomputed from the stint table alone, not with the pipeline's own helper.
    st = pd.read_sql("SELECT fbref_player_uid, season_start, league, SUM(MAX(playing_time_min, 1)) AS m FROM fbref_stints"
                     " GROUP BY 1, 2, 3", con)
    st = st[st.groupby(rc.KEY)["league"].transform("size").gt(1)]
    look = base[base["macro_pos_or_all"].eq(rc.ALL_POSITIONS)].set_index(BASE_KEY[:2])[[f"{c}_mean" for c in cols]]
    w = st["m"] / st.groupby(rc.KEY)["m"].transform("sum")
    B = look.reindex(pd.MultiIndex.from_frame(st[["season_start", "league"]])).to_numpy() * w.to_numpy()[:, None]
    blend = pd.DataFrame(B, columns=cols).assign(**{k: st[k].to_numpy() for k in rc.KEY}).groupby(rc.KEY).sum()
    q = stored.set_index(rc.KEY).loc[blend.index]
    used = q[cols].to_numpy() - q[vs].to_numpy()
    home = look.reindex(pd.MultiIndex.from_arrays([q.index.get_level_values(1), q["primary_league"]])).to_numpy()
    e = np.abs(used - blend[cols].to_numpy()).max()
    moved = (np.abs(home - used).max(axis=1) > 1e-6).mean()
    flag = stored["multi_league_season"].sum() == len(q) and q["multi_league_season"].eq(1).all()
    g.add("players in two leagues get minute-weighted baselines, not their primary league's", e < 1e-9 and moved == 1 and flag,
          f"{len(q)} player-seasons, max diff {e:.1e}", "all blended")


def check_roles(g: Gates, audit: dict, df: pd.DataFrame, feats: pd.DataFrame, roles: pd.DataFrame) -> None:
    a = audit["roles"]
    X = rc.style_matrix(df, feats)
    reg = df["min"].ge(rc.REGULAR_MIN).to_numpy()
    scaler, pca = rc.fit_space(X[reg].to_numpy())
    S = pca.transform(scaler.transform(X.to_numpy()))
    pcs = roles[[c for c in roles if c.startswith("pc")]].to_numpy()
    g.add("stored PCA coordinates reproduce", np.allclose(np.abs(S), np.abs(pcs), atol=1e-6),
          f"{S.shape[1]} PCs, {a['pca_explained_variance_total']:.1%} variance", "identical, 85-90%")
    g.add("PCA variance in the 85-90% band", 0.85 <= a["pca_explained_variance_total"] <= 0.90,
          round(a["pca_explained_variance_total"], 3), "0.85-0.90")
    g.add("seed stability: min pairwise ARI over 5 seeds", a["seed_stability"]["ari_min"] >= MIN_ARI,
          round(a["seed_stability"]["ari_min"], 3), f">= {MIN_ARI}")
    fresh = rc.best_gmms([(S[reg], a["chosen"]["k"], a["chosen"]["covariance"], 987, rc.FINAL_INITS)])[0]
    ari = rc.pairwise_ari([fresh.predict(S[reg]), roles.loc[reg, "role_id"].to_numpy()])[0]
    g.add("stored roles vs a refit with an unseen seed (ARI)", ari >= MIN_ARI, round(ari, 3), f">= {MIN_ARI}")
    ts = a["temporal_stability"]
    g.add("temporal stability documented (fit 2017-21, score 2022-24)", ts["ari_unseen_seasons"] >= 0.6,
          f"ARI {ts['ari_unseen_seasons']:.3f}, seeds {min(ts['ari_unseen_seasons_by_refit_seed']):.2f}-"
          f"{max(ts['ari_unseen_seasons_by_refit_seed']):.2f}, same role {ts['role_agreement_unseen']:.1%}", ">= 0.60")
    Z = pd.DataFrame(scaler.transform(X[reg].to_numpy()), columns=rc.STYLE_FEATURES)
    lab, names = roles.loc[reg, "role_id"].to_numpy(), roles.loc[reg].groupby("role_id")["role_name"].first()
    cent = Z.groupby(lab).mean()
    macro = df.loc[reg, "macro_pos"].reset_index(drop=True)
    dom = {c: macro[lab == c].value_counts().idxmax() for c in cent.index}
    false = []
    for c, n in names.items():
        spec = rc.ARCHETYPES[n]
        sib = [x for x in cent.index if x != c and dom[x] == dom[c]]
        false += [(n, "macro")] if dom[c] != spec["macro"] else []
        false += [(n, f) for f, s in spec["z"].items() if s * cent.at[c, f] <= 0]
        false += [(n, f) for f, s in spec["vs"].items() if sib and s * (cent.at[c, f] - cent.loc[sib, f].mean()) <= 0]
    g.add("role names whose claims contradict cluster statistics", not false and names.is_unique, false or 0, "0")
    share = np.bincount(lab).min() / reg.sum()
    g.add("smallest role share", share >= rc.MIN_CLUSTER_SHARE, f"{share:.1%}", f">= {rc.MIN_CLUSTER_SHARE:.0%}")


def check_twins(g: Gates, twins: pd.DataFrame, roles: pd.DataFrame) -> None:
    n = twins.groupby(rc.KEY).size()
    target = roles[(roles["min"] >= rc.REGULAR_MIN) & roles["season_start"].isin(rc.TWIN_SEASONS)]
    g.add("top-10 twins for every regular of 2022-23 to 2024-25", len(n) == len(target) and n.eq(10).all(),
          f"{len(n)} targets", f"{len(target)} x 10")
    own = int((twins["fbref_player_uid"] == twins["twin_uid"]).sum())
    g.add("twins that are the player himself", own == 0, own, "0")
    g.add("twins from another season (future-season risk)", (twins["season_start"] == twins["twin_season_start"]).all(),
          int((twins["season_start"] != twins["twin_season_start"]).sum()), "0")
    s = twins.sort_values(rc.KEY + ["twin_rank"]).groupby(rc.KEY)["similarity_score"]
    g.add("similarity in 0-100 and falling with rank", twins["similarity_score"].between(0, 100).all()
          and s.diff().dropna().le(1e-9).all(), f"{twins['similarity_score'].min():.0f}-{twins['similarity_score'].max():.0f}",
          "0-100, monotone")
    lg = roles.set_index(rc.KEY)["primary_league"]
    a = lg.reindex(pd.MultiIndex.from_frame(twins[rc.KEY])).to_numpy()
    b = lg.reindex(pd.MultiIndex.from_frame(twins[["twin_uid", "twin_season_start"]])).to_numpy()
    note = twins["league_context_note"].fillna("")
    ok = (twins["same_league_flag"].eq(1).to_numpy() == (a == b)).all() and (
        note.str.startswith("Same league") == twins["same_league_flag"].eq(1)).all() and note.str.len().gt(0).all()
    g.add("same_league_flag and league_context_note agree with both players' leagues", ok,
          f"{twins['same_league_flag'].mean():.0%} same-league", "all rows")


def check_same_league_lookup(g: Gates, df, feats, roles) -> None:
    X = rc.style_matrix(df, feats)
    Z = rc.fit_space(X[df["min"].ge(rc.REGULAR_MIN)].to_numpy())[0].transform(X.to_numpy())
    idx, ok = rc.TwinIndex(df, Z, roles), True
    for m in rc.MARQUEE:
        t = idx.find(m, 2024, league="same")
        ok &= len(t) == 10 and t["same_league_flag"].eq(1).all() and t["twin_uid"].is_unique
        o = idx.find(m, 2024, league="other")
        ok &= len(o) == 10 and o["same_league_flag"].eq(0).all()
    g.add("same-league and other-league twin lookups return only such twins", ok, f"{len(rc.MARQUEE)} players x 10", "clean")


def check_conversion(g: Gates, audit: dict, conv: pd.DataFrame) -> None:
    a = audit["conversion"]
    wb = conv["primary_lineup_position"].isin(rc.WIDE_MID) & conv["primary_pos"].fillna("").str.startswith("DF")
    lit = conv["primary_lineup_position"].map(rc.POSITION_TO_MACRO)
    rest = conv["macro_pos_source"].eq("lineup") & ~wb
    g.add("defender-first wing-backs are FB, every other line-up label is the literal map",
          conv.loc[wb, "macro_pos"].eq("FB").all() and conv.loc[rest, "macro_pos"].eq(lit[rest]).all(),
          f"{int(wb.sum())} relabelled, {int((wb & conv['reliable_sample'].eq(1)).sum())} regulars", "all, 532 regulars")
    folds = conv.groupby("fbref_player_uid")["cv_fold"].nunique()
    same = np.array_equal(rc.player_folds(conv["fbref_player_uid"]), conv["cv_fold"].to_numpy())
    g.add("players appearing in more than one fold", folds.max() == 1 and same, int((folds > 1).sum()), "0")
    s = a["stored_probabilities"]
    g.add("out-of-fold log-loss beats base rates", s["log_loss"] < 0.5 * s["log_loss_base_rate"],
          f"{s['log_loss']:.3f} vs {s['log_loss_base_rate']:.3f}", "< half")
    g.add("calibration error (top label)", s["ece_top_label"] < 0.03, round(s["ece_top_label"], 4), "< 0.03")
    flag = conv["secondary_prob"].ge(rc.SECONDARY_MIN_PROB)
    ok = (conv["conversion_flag"].eq(1) == flag).all() and (conv["secondary_pos"] != conv["macro_pos"]).all()
    u = conv[conv["conversion_status"] == "untapped_candidate"]
    ap = conv[conv["conversion_status"] == "already_played_secondary"]
    g.add("flags and statuses match their definitions", ok and u["secondary_starts_to_date"].eq(0).all()
          and ap["secondary_starts_to_date"].ge(rc.ALREADY_PLAYED_STARTS).all(),
          f"{len(u)} untapped, {len(ap)} already played", "0 vs >= 3 starts")
    for name, r in a["switch_validation"].items():
        if isinstance(r, dict) and "auroc_stratified" in r:
            lo = r["auroc_ci95_player_bootstrap"][0]
            g.add(f"switchers above stayers: {name}", lo > 0.5 and r["p_value_permutation"] < 0.01
                  and r["median_p_future_switchers"] > r["median_p_same_position_stayers"],
                  f"n={r['switches']}, AUROC {r['auroc_stratified']:.3f} (CI from {lo:.3f}), p={r['p_value_permutation']:.4f}",
                  "CI > 0.5, p < 0.01")


# ---------------------------------------------------------------------------
def summary(audit: dict, twins: pd.DataFrame) -> None:
    p = pd.DataFrame(audit["eb_priors"]["full_window"])
    pick = ["npxg", "sh", "sca", "prgp", "tkl_plus_int", "clr", "aerial_duels", "touches", "pass_cmp_pct",
            "aerial_won_pct", "take_ons_succ_pct", "sot_pct"]
    q = p[p["metric"].isin(pick)].assign(v=lambda d: d.apply(lambda r: f"{r['mu']:.3f} (k={r['k']:.1f})", axis=1))
    show("Learned EB priors, full window: mean (k in 90s, or attempts for %)",
         q.pivot(index="metric", columns="group", values="v").loc[pick, rc.GROUPS].reset_index())
    e = pd.DataFrame(audit["team_adjustment"]["effect"])
    show("Team-context adjustment: rank correlation with team touch dominance, before -> after",
         e.assign(v=lambda d: d.apply(lambda r: f"{r['r_touch_before']:+.2f} -> {r['r_touch_after']:+.2f}", axis=1))
          .pivot(index="metric", columns="group", values="v").loc[rc.ADJUSTED, rc.GROUPS].reset_index())
    ms = pd.DataFrame(audit["roles"]["model_selection"])
    show("GMM selection (full covariance; ari_min over 5 seeds at 12 and 30 restarts)",
         ms[ms["covariance"] == "full"][["k", "bic", "silhouette", "min_cluster", "ari_min", "ari_min_final_restarts"]].round(3))
    show("Tactical roles", pd.DataFrame([{
        "role": r["role_name"], "n": r["n_regulars"],
        "top z-scores": " ".join(f"{f}{z:+.1f}" for f, z in list(r["top_traits"].items())[:4]),
        "line-up positions": ", ".join(f"{k} {v:.0%}" for k, v in r["dominant_lineup_positions"].items()),
        "2024-25 examples": ", ".join(r["examples_2024_25"][:3])} for r in audit["roles"]["roles"]]))
    ts = audit["roles"]["temporal_stability"]
    print("role agreement 2022-24 by role:", ts["role_agreement_by_role"])
    show("Twin metric test: does it find the player's own next season?",
         pd.DataFrame(audit["twins"]["metric_comparison"]).round(3))
    for m in rc.MARQUEE:
        t = twins[(twins["player"] == m) & (twins["season_start"] == 2024) & (twins["twin_rank"] <= 5)]
        head = f"{m} 2024-25 [{t['role_name'].iloc[0]}]" if len(t) else f"{m}: under 900 minutes"
        show(head, t[["twin_player", "twin_club", "similarity_score", "top_3_shared_traits", "top_2_differences"]].round(1))

    c = audit["conversion"]
    cols = ["log_loss", "macro_f1", "accuracy", "brier", "ece_top_label"]
    show("Conversion model, out-of-fold (>= 900 min)", pd.DataFrame(
        [{"model": n, **{k: round(d[k], 3) for k in cols}, **{f"F1 {m}": v for m, v in d["f1_by_class"].items()}} for n, d in [
            ("logistic, pooled GroupKFold", c["pooled_groupkfold"]["logistic"]),
            ("lightgbm, pooled GroupKFold", c["pooled_groupkfold"]["lightgbm"]),
            ("STORED: logistic, seasons <= t", c["stored_probabilities"]),
            ("rejected: group priors (leaky)", c["rejected_group_prior_variant"]),
            ("sensitivity: literal LM/RM = AM_W", c["sensitivity_literal_mapping"])]]))
    print("statuses, regulars:", c["status_counts_regulars"])
    for title, v in (("wing-backs as FB (stored)", c["switch_validation"]),
                     ("sensitivity: literal LM/RM = AM_W", c["sensitivity_literal_mapping"]["switch_validation"])):
        show(f"Cohort switch test 2017-2023 -> t+1, {title} ({v['label_changes']} label changes, "
             f"{v['excluded_formation_only']} formation-only and {v['excluded_no_majority_position']} no-majority excluded)",
             pd.DataFrame([{"cohort": n, "n": r["switches"], "median P": round(r["median_p_future_switchers"], 3),
                            "stayers": round(r["median_p_same_position_stayers"], 3), "AUROC": round(r["auroc_stratified"], 3),
                            "CI95": "-".join(f"{x:.2f}" for x in r["auroc_ci95_player_bootstrap"]),
                            "p": round(r["p_value_permutation"], 4), "top2": f"{r['top2_hit_rate_switchers']:.0%}",
                            "top2 stayers": f"{r['top2_hit_rate_stayers_same_moves']:.0%}",
                            "best alt right": f"{r['best_alternative_correct']:.0%}",
                            "naive guess": f"{r['baseline_always_most_common_destination']:.0%}",
                            "P>=.25": f"{r['share_with_p_ge_25']:.0%}"}
                           for n, r in v.items() if isinstance(r, dict) and "switches" in r]))
        f = v["untapped_flag_outcome"]
        print(f"untapped flags that came true next season (>= 3 starts): {f['came_true']}/{f['flagged']} = "
              f"{f['rate_flagged']:.1%} vs {f['rate_unflagged_same_moves']:.1%} unflagged (lift {f['lift']:.1f}x)")
    d = c["first_time_auroc_decomposition"]
    show("Why first-time AUROC moves with the wing-back label", pd.DataFrame(
        [{"cohort": n, **r} for n, r in d.items() if isinstance(r, dict) and "auroc" in r]).round(3))
    print("moves only visible with the label:", d["added_moves"], "e.g.", ", ".join(d["added_examples"]))
    v = pd.read_csv(rc.VALIDATION_CSV)
    show("Named switches: last regular season at the origin position", v[(v["section"] == "named") & v["is_headline"].eq(1)][
        ["player", "claim", "pre_season", "pre_min", "prior_starts_in_future_pos", "p_future_pos", "pctile_vs_stayers",
         "model_top_alternative", "verdict", "note"]].round(3).astype(object).fillna("-"))
    print(v.groupby("section")["verdict"].value_counts().unstack(fill_value=0).to_string())


def main() -> int:
    con = sqlite3.connect(f"file:{rc.DB_PATH.as_posix()}?mode=ro", uri=True)
    audit = json.loads(rc.AUDIT_JSON.read_text(encoding="utf-8"))
    t = {n: pd.read_sql(f"SELECT * FROM {n}", con) for n in TABLES}
    n_master = con.execute("SELECT COUNT(*) FROM player_season_master").fetchone()[0]
    base = pd.read_sql("SELECT * FROM league_season_baselines", con)
    df, feats, master, stints, reads = rebuild_with_read_log(con)
    g = Gates()
    check_league_layer(g, con, df, feats, master, stints, t[TABLES[0]], base)
    con.close()
    check_integrity(g, t, n_master)
    check_eb(g, audit, df, feats, t[TABLES[0]])
    check_leakage(g, reads, df, feats, master, stints, audit)
    check_roles(g, audit, df, feats, t[TABLES[1]])
    check_twins(g, t[TABLES[2]], t[TABLES[1]])
    check_same_league_lookup(g, df, feats, t[TABLES[1]])
    check_conversion(g, audit, t[TABLES[3]])
    summary(audit, t[TABLES[2]])
    res = pd.DataFrame(g.rows)
    show("ACCEPTANCE GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    n_ok = int(res["passed"].sum())
    print(f"\n{n_ok}/{len(res)} gates passed")
    return 0 if n_ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 110)
    sys.exit(main())
