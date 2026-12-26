"""Acceptance gate for the Session 3 tables (fair value, age curves, signals).

Run:  python -m src.check_valuation      (exit code 1 if any gate fails)

The leakage gates do not trust the build: SQLite logs every column read, one fold is refitted with all later
seasons deleted and its own prices scrambled, and calibration offsets are recomputed from earlier rows only.
"""
from __future__ import annotations

import ast
import json
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd

from src import history_ablation as ha
from src import league_calibration as lc
from src import player_history as ph
from src import understat_ablation as ua
from src import understat_shots as us
from src import valuation_and_age_curves as va
from src.check_roles import Gates, show

CAUSAL_SEASON = 2022
MIN_RMSE_GAIN = 0.25          # "meaningfully better" than the simple baseline: at least 25% lower RMSE
SHAP = [f"shap_{p}" for p in va.PILLARS]


def start_previous_gates() -> dict[str, subprocess.Popen]:
    """Session 1 and 2 gates run next to this one; both only read the database."""
    return {m: subprocess.Popen([sys.executable, "-X", "utf8", "-m", f"src.{m}"], cwd=va.ROOT, text=True,
                                encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for m in ("check_warehouse", "check_roles")}


# ---------------------------------------------------------------------------
def check_guard(g: Gates, reads: set[tuple[str, str]]) -> None:
    bad = sorted(f"{a}.{b}" for a, b in reads if va.is_forbidden(a, b))
    g.add("forbidden columns read while building features", not bad, bad or f"0 of {len(reads)}", "0")
    val = sorted({b for a, b in reads if "mv_" in b or "market_value" in b})
    g.add("valuation columns read", val == ["mv_entry_eur", "mv_entry_staleness_days", "mv_prev_eur"], val,
          "label, its age, benchmark input")

    con, allowed = va.guarded_connect(), []
    probes = [("player_season_master", c) for c in ("target_mv_plus1y_eur", "target_mv_plus1y_date",
                                                    "target_mv_plus2y_eur", "target_mv_plus2y_date")]
    probes += [("tm_players", c) for c in ("position", "sub_position", "snapshot_market_value_eur",
                                           "snapshot_contract_expiration_date", "snapshot_highest_market_value_eur")]
    probes += [("tm_clubs", c) for c in ("snapshot_squad_size", "snapshot_average_age")]
    probes += [("tm_transfers", "transfer_fee_eur")]
    for t, c in probes:
        try:
            con.execute(f"SELECT {c} FROM {t} LIMIT 1").fetchone()
            allowed.append(f"{t}.{c}")
        except sqlite3.DatabaseError as e:
            if "prohibited" not in str(e):
                raise
    con.close()
    g.add("SQLite refuses targets, snapshots and fees on the training connection", not allowed,
          allowed or f"{len(probes)}/{len(probes)} denied", "all denied")

    tree = ast.parse((va.ROOT / "src/valuation_and_age_curves.py").read_text(encoding="utf-8"))
    banned = ("target_mv_plus", "snapshot_squad", "snapshot_market", "total_market_value", "net_transfer_record",
              "coach_name", "average_age", "foreigners_", "national_team_players", "transfer_fee_eur")
    text = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    hits = sorted({b for b in banned for s in text if b in s})
    g.add("forbidden column names in the source (AST)", not hits, hits or f"0 in {len(text)} strings", "0")
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    readers = sorted(c for c in calls if ".read_" in c)
    connects = [ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call) and "sqlite3.connect" in ast.unparse(n.func)]
    g.add("raw files opened: games.csv, listed columns only", readers == ["pd.read_csv", "pd.read_sql"]
          and len(connects) == 2 and not {"position", "coach"} & set(va.GAME_COLS), va.GAME_COLS, "match results only")
    leaks = [f for f in va.FEATURES if any(x in f for x in ("mv", "fee", "price", "value", "target", "snapshot"))]
    g.add("price or fee history among intrinsic features", not leaks and not set(va.ANCHOR) & set(va.FEATURES),
          leaks or f"0 of {len(va.FEATURES)}", "0")


def check_causality(g: Gates, t: pd.DataFrame, curves: pd.DataFrame, audit: dict) -> pd.DataFrame:
    """Refit season 2022-23 in a world where later seasons do not exist and 2022-23 prices are noise."""
    s = CAUSAL_SEASON
    con = va.guarded_connect()
    inp = va.load_inputs(con)
    con.close()
    past = {k: (x[x["season"] <= s] if k == "games" else x[x["season_start"] <= s]).reset_index(drop=True)
            for k, x in inp.items()}
    rng = np.random.default_rng(1)
    m = past["master"]["season_start"].eq(s) & past["master"]["mv_entry_eur"].gt(0)
    past["master"].loc[m, "mv_entry_eur"] = np.exp(rng.normal(15, 2, int(m.sum())))
    d = va.assemble(past)
    X, seasons = va.style_frame(d, past["eb"]), [y for y in va.FORWARD if y <= s]
    designs = {y: va.design(d, va.roles_as_of(d, X, y - 1)) for y in [va.WARMUP] + seasons}
    # The whole chain: tuning, fits, drift correction, calibration. A fit is only reused from the build when its
    # content hash (all training rows, labels, features, settings) is identical, which is what this gate tests.
    o, _, _ = va.forward_valuation(d, designs, seasons)
    o = o[(o["season"] == s) & (o["population"] == "regular")]

    full = va.assemble(inp)                               # independent refit of the simple baseline
    M = va.design(full, np.zeros((len(full), va.N_ROLES)))
    folds = {y: va.Fold(full, M, y) for y in va.FORWARD}
    jobs = [folds[y].job(("baseline", y), kind="baseline") for y in va.FORWARD]
    res = va.run_jobs(jobs, use_cache=False)
    cols = {"p20": "fair_value_log_p20", "p50": "fair_value_log_p50", "p80": "fair_value_log_p80",
            "log_mean_eur": "fair_value_mean_eur", "drift_correction": "drift_correction_log"}
    j = t.merge(d.loc[o.index, va.KEY].join(o[list(cols)]), on=va.KEY)
    j["fair_value_mean_eur"] = np.log(j["fair_value_mean_eur"])
    diff = max((j[a] - j[b]).abs().max() for a, b in cols.items())
    n = int((t["season_start"].eq(s) & t["is_regular"].eq(1)).sum())
    g.add(f"{s}-{s - 1999} fair values with later seasons deleted and own prices scrambled", len(j) == n and diff < 1e-6,
          f"max change {diff:.1e} over {len(j)} players", "< 1e-6")

    worst = 0.0
    for reg in (1, 0):
        q = t[t["is_strict_oof"].eq(1) & t["is_regular"].eq(reg)]
        y = np.log(q["mv_entry_eur"])
        name = "regular" if reg else "fringe"
        for c in (c for c in audit["calibration"] if c["population"] == name):
            cur = q["season_start"].eq(c["season"])
            lo = np.minimum(q["raw_log_p20"] + c["offset_p20"], q["fair_value_log_p50"])
            hi = np.maximum(q["raw_log_p80"] + c["offset_p80"], q["fair_value_log_p50"])
            worst = max(worst, (lo - q["fair_value_log_p20"])[cur].abs().max(), (hi - q["fair_value_log_p80"])[cur].abs().max())
            if max(c["calibrated_on"]) >= c["season"]:
                worst = np.inf
    g.add("calibration uses earlier out-of-sample seasons only", worst < 1e-9, f"{worst:.1e}", "offsets reproduce")

    con = va.guarded_connect()
    names = pd.read_sql("SELECT fbref_player_uid, season_start, role_name FROM player_tactical_roles", con)
    con.close()
    q = full[full["season_start"] <= s].drop(columns="role_name").merge(names, on=va.KEY)
    D = va.fit_deltas(va.value_transitions(q, s)[0])[0]
    st = curves[(curves["window"] == f"as_of_{s}") & (curves["method"] == "longitudinal")]
    err = max(np.abs(st[st["group_name"] == k].sort_values("age")["yearly_change"].values - v).max() for k, v in D.items())
    g.add(f"value-retention curve as of {s} rebuilt without later seasons", err < 1e-9, f"{err:.1e}", "0")
    window = t["age_curve_window"].str[-4:].astype(int)
    late = window > t["season_start"]
    g.add("player-seasons whose age curve uses later seasons", set(t.loc[late, "season_start"]) <= {2017},
          f"{int(late.sum())}, only 2017-18", "2017-18 only (no earlier transition exists)")
    rows = [{"season": y, **va.metrics(full.loc[folds[y].te, "y"], pd.Series(res["baseline", y]["pred"] + folds[y].level,
                                                                            index=folds[y].te))} for y in va.FORWARD]
    return pd.DataFrame(rows).set_index("season")


def check_integrity(g: Gates, t: pd.DataFrame, curves: pd.DataFrame, n_valued: int) -> None:
    g.add("one row per valued outfield player-season", len(t) == n_valued and not t.duplicated(va.KEY).any(),
          len(t), str(n_valued))
    num = t.select_dtypes("number").drop(columns="performance_index")
    g.add("performance index missing only where the position is unresolved",
          t["performance_index"].isna().equals(t["macro_pos"].isna()) and t.loc[t["is_regular"].eq(1), "macro_pos"].isna().sum() <= 1,
          f"{int(t['performance_index'].isna().sum())} rows, {int((t['macro_pos'].isna() & t['is_regular'].eq(1)).sum())} regular", "<= 1 regular")
    bad = int((~np.isfinite(num.to_numpy(float))).sum())
    g.add("NaN/inf in predictions, intervals, signals, SHAP", bad == 0, f"{bad} in {num.shape[1]} columns", "0")
    text = [c for c in ("moneyball_tier", "career_stage", "shap_driver_1", "shap_driver_2", "prediction_type")]
    g.add("missing labels", t[text].notna().all().all(), int(t[text].isna().sum().sum()), "0")
    mono = (t["fair_value_log_p20"] <= t["fair_value_log_p50"]) & (t["fair_value_log_p50"] <= t["fair_value_log_p80"])
    g.add("P20 <= P50 <= P80", mono.all(), f"{mono.mean():.1%}", "100%")
    err = float((t["shap_base_value"] + t[SHAP].sum(axis=1) - t["fair_value_log_p50"]).abs().max())
    g.add("SHAP base + 7 pillars = predicted log value", err < 1e-5 and len(SHAP) == 7, f"{err:.1e}", "< 1e-5")
    y, mid = np.log(t["mv_entry_eur"]), t["fair_value_log_p50"]
    z = (mid - y) / np.maximum((t["fair_value_log_p80"] - t["fair_value_log_p20"]) / 2, 0.15)
    ok = (np.allclose(t["opportunity_gap_log"], mid - y) and np.allclose(t["signal_z"], z)
          and np.allclose(t["opportunity_ratio"], np.exp(mid - y)) and np.allclose(t["fair_value_mid_eur"], np.exp(mid))
          and np.allclose(t["opportunity_gap_eur"], np.exp(mid) - t["mv_entry_eur"]))
    g.add("signals match their definitions", ok, "gap, ratio, z", "exact")
    r, tier = t["is_regular"].eq(1), t["moneyball_tier"]
    ok = ((tier == va.NOT_RATED) == ~r).all() \
        and (t.loc[tier == "Strong Value", "mv_entry_eur"] < t.loc[tier == "Strong Value", "fair_value_low_eur"]).all() \
        and t.loc[tier == "Strong Value", "confidence_score"].ge(va.STRONG_CONFIDENCE).all() \
        and ((tier == "Sell-High") == (r & (t["mv_entry_eur"] > t["fair_value_high_eur"]))).all()
    g.add("tiers match their definitions", ok, tier[r].value_counts().to_dict(), "exact")
    g.add("confidence between 0 and 100", t["confidence_score"].between(0, 100).all(),
          f"{t['confidence_score'].min():.0f}-{t['confidence_score'].max():.0f}", "0-100")
    strict = t["is_strict_oof"].eq(1)
    g.add("2017-2019 rows flagged as diagnostic, 2020-2024 as strict forward", (strict == t["season_start"].ge(2020)).all(),
          t["prediction_type"].value_counts().to_dict(), "exact")


def check_accuracy(g: Gates, t: pd.DataFrame, base: pd.DataFrame, audit: dict) -> None:
    r = t[t["is_strict_oof"].eq(1) & t["is_regular"].eq(1)]
    y = np.log(r["mv_entry_eur"])
    m = pd.DataFrame({s: va.metrics(y[i], r.loc[i, "fair_value_log_p50"], r.loc[i, "fair_value_log_p20"],
                                    r.loc[i, "fair_value_log_p80"]) for s, i in r.groupby("season_start").groups.items()}).T
    gain = 1 - m["rmse_log"] / base["rmse_log"]
    ok = gain.ge(MIN_RMSE_GAIN).all() and (m["mae_log"] < base["mae_log"]).all() and (m["spearman"] > base["spearman"]).all()
    g.add("fair value beats the simple baseline in every season (RMSE, MAE, Spearman)", ok,
          f"RMSE {gain.min():.0%}-{gain.max():.0%} lower", f">= {MIN_RMSE_GAIN:.0%} lower, all three better")
    a = pd.DataFrame(audit["model_comparison_by_season"]["Simple baseline (Ridge: age, position, league, 90s)"]).T
    g.add("baseline in the report reproduces", np.allclose(a["rmse_log"].values, base["rmse_log"].values, atol=1e-6),
          f"max diff {np.abs(a['rmse_log'].values - base['rmse_log'].values).max():.1e}", "< 1e-6")
    allm = va.metrics(y, r["fair_value_log_p50"], r["fair_value_log_p20"], r["fair_value_log_p80"])
    g.add("P20-P80 coverage, 2020-2024 pooled", 0.50 <= allm["coverage"] <= 0.70, f"{allm['coverage']:.1%}", "50-70%")
    g.add("P20-P80 coverage, each season", m["coverage"].between(0.50, 0.70).all(),
          ", ".join(f"{int(s)}: {c:.0%}" for s, c in m["coverage"].items()), "50-70%")
    g.add("tails, pooled", 0.10 <= allm["below_p20"] <= 0.30 and 0.10 <= allm["above_p80"] <= 0.30,
          f"below P20 {allm['below_p20']:.1%}, above P80 {allm['above_p80']:.1%}", "10-30% each")
    c = pd.DataFrame(audit["confidence_check"])
    g.add("higher confidence means smaller error", c["median_abs_log_error"].is_monotonic_decreasing,
          c["median_abs_log_error"].round(3).tolist(), "falling")


def check_league_calibration(g: Gates, t: pd.DataFrame, audit: dict) -> None:
    con = va.guarded_connect()
    inp = va.load_inputs(con)
    con.close()
    rel = [f for fs in va.LEAGUE_RELATIVE.values() for f in fs]
    x = inp["eb"][rel].to_numpy(float)
    g.add("league-relative features present and finite", set(rel) <= set(va.FEATURES) and np.isfinite(x).all(),
          f"{len(rel)} features, {int((~np.isfinite(x)).sum())} NaN/inf", "0")
    v = audit["session3_variants"]
    r = t[t["is_strict_oof"].eq(1) & t["is_regular"].eq(1)]
    y = np.log(r["mv_entry_eur"])
    m = va.metrics(y, r["fair_value_log_p50"], r["fair_value_log_p20"], r["fair_value_log_p80"])
    now = lc.valuation_by_league(y, r["fair_value_log_p50"], r["fair_value_log_p20"], r["fair_value_log_p80"],
                                 r["primary_league"], r["moneyball_tier"])
    h = json.loads(ph.AUDIT_JSON.read_text(encoding="utf-8"))["valuation_ablation"]
    adopted = h["decision"]["adopted"]
    s = h["variants"][adopted]
    diff = max(abs(m[k] - s["overall"][k]) for k in ("rmse_log", "spearman", "mdape", "coverage"))
    diff = max(diff, max(abs(a[k] - s["by_league"][l][k]) for l, a in now["by_league"].items() for k in a))
    g.add("stored fair values are the adopted variant of the ablation", diff < 1e-6, f"{adopted}, max diff {diff:.1e}", "< 1e-6")
    d = ha.decide(h["variants"], h["seed_replicates"])
    g.add("feature blocks in the model are the ones the adoption rule selects", d["adopted"] == adopted and tuple(d["adopted_blocks"]) == va.ADOPTED_BLOCKS,
          list(va.ADOPTED_BLOCKS), adopted)
    a, b, c = (h["seed_replicates"]["mean"][x]["rmse"] for x in (ha.BASE, adopted, ha.SHUFFLED))
    g.add("adopted blocks beat the previous model and the shuffled control (mean of refits)", b < min(a, c), f"{a:.4f} -> {b:.4f}, shuffled {c:.4f}", "lower")
    u = json.loads(us.AUDIT_JSON.read_text(encoding="utf-8"))["valuation_ablation"]
    e, base = ua.decide(u["variants"], u["seed_replicates"]), u["variants"][ua.BASE]["overall"]["rmse_log"]
    g.add("Understat block is in the model only if its ablation adopts it", e["adopted"] == u["decision"]["adopted"] == ("understat" in va.ADOPTED_BLOCKS)
          and (e["adopted"] or abs(base - m["rmse_log"]) < 1e-6), f"adopted: {e['adopted']}, refit RMSE change {e['rmse_change']:+.5f}", "consistent, baseline = stored model")
    blocks = [f for x in va.ADOPTED_BLOCKS for f in va.HISTORY_BLOCKS[x][2]]
    if "injury" in va.ADOPTED_BLOCKS:
        f = inp["injury"]
        cols = [x for x in va.HISTORY_BLOCKS["injury"][2] if x != "injury_data_missing"]
        gap = f["injury_data_missing"].eq(1)
        g.add("unknown injury history reaches the model as missing, not zero", f.loc[gap, cols].isna().all().all() and f.loc[~gap, cols].notna().all().all(),
              f"{int(gap.sum())} player-seasons", "NaN + flag")
    g.add("adopted features present", set(blocks) <= set(va.FEATURES), len(blocks), "all")
    rep = v["seed_replicates"]["mean"]
    a, b = rep[lc.A], rep[v["adopted"]]
    g.add("adopted variant no worse than the season-centred model (seed-averaged)",
          b["rmse"] <= a["rmse"] + 1e-4 and b["max_abs_bias"] <= a["max_abs_bias"] + 1e-4,
          f"RMSE {a['rmse']:.4f} -> {b['rmse']:.4f}, worst league bias {a['max_abs_bias']:.3f} -> {b['max_abs_bias']:.3f}", "not worse")
    g.add("mean log residual within every league", now["max_abs_bias"] < 0.10,
          ", ".join(f"{l} {x['mean_log_residual']:+.3f}" for l, x in now["by_league"].items()), "|bias| < 0.10")
    show("Valuation variants, forward 2020-21 to 2024-25", pd.DataFrame(
        [{"variant": n, **{k: round(v[n]["overall"][k], 4) for k in ("rmse_log", "mae_log", "r2_log", "spearman", "mdape", "coverage")},
          **{f"bias {l}": round(d["mean_log_residual"], 3) for l, d in v[n]["by_league"].items()}} for n in lc.VARIANTS]))


def check_curves(g: Gates, c: pd.DataFrame) -> None:
    lon = c[(c["method"] == "longitudinal") & c["window"].eq("2017-2024")]
    core = c[c["age"].between(18, 35) & c["window"].eq("2017-2024")]
    bad = int(core.loc[core["method"].eq("longitudinal"), ["yearly_change", "curve"]].isna().sum().sum())
    groups = lon.groupby("metric")["group_name"].nunique().to_dict()
    g.add("gaps in longitudinal curves, ages 18-35", bad == 0 and set(groups.values()) == {16},
          f"{bad} gaps, {groups}", "0 (1 pooled + 5 positions + 10 roles)")
    pk = lon.groupby(["metric", "group_name"])["peak_age"].first()
    v, p = pk["market_value"], pk["performance"]
    g.add("value peaks", v.between(24, 29).all(), f"{v.min():.1f}-{v.max():.1f}", "24-29")
    g.add("performance peaks", p.between(22, 30).all(), f"{p.min():.1f}-{p.max():.1f}", "22-30")
    at = lambda m, a, meth="longitudinal": core[(core["metric"] == m) & (core["method"] == meth) & (core["age"] == a)
                                                ].set_index("group_name")["yearly_change"]
    shape = all((at(m, 20) > 0).all() and (at(m, 31) < 0).all() for m in ("performance", "market_value"))
    g.add("every curve rises at 20 and falls at 31", shape, "32 curves", "all")
    q = lambda m, meth: core[(core["metric"] == m) & (core["method"] == meth) & (core["group_name"] == "ALL")
                             ].set_index("age")["curve"]
    drop = {m: {meth: round(float(q(m, meth)[34] - q(m, meth)[27]), 2) for meth in ("longitudinal", "cross_sectional")}
            for m in ("performance", "market_value")}
    g.add("cross-section understates decline from 27 to 34 (survivorship)",
          all(d["longitudinal"] < d["cross_sectional"] for d in drop.values()), drop, "longitudinal steeper")
    w = c[(c["method"] == "longitudinal") & c["age"].between(19, 34) & c["group_type"].ne("tactical_role")]
    piv = w.pivot_table(index=["metric", "group_name", "age"], columns="window", values="yearly_change")
    corr = piv.groupby("metric").apply(lambda x: x["2017-2021"].corr(x["2022-2024"])).round(3).to_dict()
    pw = w.groupby(["metric", "group_name", "window"])["peak_age"].first().unstack()
    shift = (pw["2022-2024"] - pw["2017-2021"]).abs().groupby("metric").max().round(1).to_dict()
    g.add("value curve stable between 2017-2021 and 2022-2024", corr["market_value"] > 0.9 and shift["market_value"] <= 1.5,
          f"corr {corr['market_value']}, largest peak shift {shift['market_value']}y", "corr > 0.9, shift <= 1.5y")
    g.add("performance curve stability documented", corr["performance"] > 0.7,
          f"corr {corr['performance']}, largest peak shift {shift['performance']}y", "corr > 0.7")


# ---------------------------------------------------------------------------
def summary(audit: dict, t: pd.DataFrame, c: pd.DataFrame) -> None:
    cols = ["n", "rmse_log", "mae_log", "r2_log", "spearman", "mdape", "bias_log"]
    tab = lambda d, cs=cols: pd.DataFrame(d).T[cs].round(3).rename_axis("").reset_index()
    show("MODEL COMPARISON, forward out-of-sample 2020-21 to 2024-25, regulars", tab(audit["model_comparison"]))
    show("RMSE_log by season", pd.DataFrame({m: {s: x["rmse_log"] for s, x in d.items()} for m, d in
                                             audit["model_comparison_by_season"].items()}).T.round(3).reset_index())
    f = audit["fair_value_metrics"]
    full = cols + ["coverage", "below_p20", "above_p80", "mean_width"]
    for k in ("by_season", "by_actual_value_bracket", "by_predicted_value_bracket", "by_macro_pos", "by_league", "by_age"):
        show(f"Stored fair value, {k}", tab(f[k] if k != "by_season" else f[k] | {"all": f["overall"]}, full))
    raw = f["raw_quantiles_before_calibration"]
    show("Coverage before calibration", tab(raw["by_season"] | {"all": raw["overall"]},
                                            ["coverage", "below_p20", "above_p80", "mean_width"]))
    show("Calibration offsets", pd.DataFrame(audit["calibration"]).round(3))
    ab = {k: v for k, v in audit["ablations"].items() if "rmse_log" in v}
    show("ABLATIONS (LightGBM L2, same regulars)", tab(ab, cols[1:] + [f"rmse_{s}" for s in va.FORWARD]))
    for k in ("price_inertia", "eur_back_transform", "career_stage_counts"):
        print(f"{k}: " + ", ".join(f"{a} {b:,.3f}" for a, b in audit[k].items()))
    print("own-history effect:", {k: round(v, 3) for k, v in audit["ablations"]["own_history_effect"].items()})
    print("fringe (<900 min):", {k: round(v, 3) for k, v in f["fringe_under_900_min"].items()})
    show("Confidence vs error", pd.DataFrame(audit["confidence_check"]).round(3))
    show("Tiers by season", pd.DataFrame(audit["tier_counts"]).T.rename_axis("season").reset_index())

    p = c[(c["window"] == "2017-2024")]
    lon = p[p["method"] == "longitudinal"].groupby(["group_type", "group_name", "metric"], sort=False).agg(
        n=("n_obs", "sum"), peak=("peak_age", "first"), lo=("peak_age_lo95", "first"), hi=("peak_age_hi95", "first"),
        slope=("post_peak_slope_5y", "first")).unstack("metric")
    rows = [{"group": k[1], "n": int(r["n", "market_value"]),
             **{f"{m} peak": f"{r['peak', m]:.1f} ({r['lo', m]:.1f}-{r['hi', m]:.1f})" for m in ("performance", "market_value")},
             "value - performance": round(r["peak", "market_value"] - r["peak", "performance"], 1),
             "performance slope /y (SD)": round(r["slope", "performance"], 3),
             "value slope /y": f"{np.expm1(r['slope', 'market_value']):+.0%}"} for k, r in lon.iterrows()]
    show("AGE PEAKS, longitudinal, 95% player bootstrap; slope = mean of the 5 years after the peak", pd.DataFrame(rows))
    piv = p[p["group_name"].eq("ALL") & p["age"].isin([18, 20, 22, 24, 26, 28, 30, 32, 34, 36])].pivot_table(
        index=["metric", "method"], columns="age", values="curve").round(2)
    show("Pooled curves relative to peak (performance in SD, value in log points)", piv.reset_index())
    show("Age-curve robustness", pd.DataFrame(audit["age_curve_robustness"]).T.round(3).reset_index())
    show("Top features by mean |SHAP|", pd.Series(audit["feature_importance_mean_abs_shap"]).head(15).reset_index())
    for name, s in va.spot_checks(t).items():
        s = s.copy()
        for k in ("mv_entry_eur", "fair_value_low_eur", "fair_value_mid_eur", "fair_value_high_eur"):
            s[k] = s[k] / 1e6
        s["fair value P20-P50-P80"] = [f"{a:.1f} - {b:.1f} - {x:.1f}" for a, b, x in
                                       zip(s.pop("fair_value_low_eur"), s.pop("fair_value_mid_eur"), s.pop("fair_value_high_eur"))]
        show(f"2024-25 {name} (EUR m)", s.rename(columns={"mv_entry_eur": "price", "age_june30": "age", "confidence_score": "conf",
             "expected_val_retention_1y": "retain_1y", "primary_club": "club"}).round(
            {"price": 1, "age": 1, "signal_z": 2, "conf": 0, "retain_1y": 2}))


def main() -> int:
    others = start_previous_gates()
    audit = json.loads(va.AUDIT_JSON.read_text(encoding="utf-8"))
    con = sqlite3.connect(f"file:{va.DB_PATH.as_posix()}?mode=ro", uri=True)
    t = pd.read_sql("SELECT * FROM player_valuation_oof", con)
    c = pd.read_sql("SELECT * FROM age_curves_summary", con)
    n = con.execute("SELECT COUNT(*) FROM player_season_master WHERE mv_entry_eur > 0").fetchone()[0]
    con.close()
    g, reads = Gates(), set()
    va.prepare(reads)
    check_guard(g, reads)
    base = check_causality(g, t, c, audit)
    check_integrity(g, t, c, n)
    check_accuracy(g, t, base, audit)
    check_league_calibration(g, t, json.loads(lc.AUDIT_JSON.read_text(encoding="utf-8")))
    check_curves(g, c)
    summary(audit, t, c)
    for name, p in others.items():
        out = p.communicate()[0]
        line = next((x for x in reversed(out.splitlines()) if "gates passed" in x), out[-300:])
        g.add(f"{name} still passes", p.returncode == 0, line.strip(), "exit code 0")
    res = pd.DataFrame(g.rows)
    show("ACCEPTANCE GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    print(f"\n{ok}/{len(res)} gates passed")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 280, "display.max_colwidth", 120, "display.max_columns", 40)
    sys.exit(main())
