"""Session 3 ablation: do Understat shot-origin features improve the stored intrinsic valuation?

Run:  python -m src.understat_ablation           (needs player_understat_shots; ~5 min without cached fits)

Same forward folds, production steps and refit seeds as src/history_ablation.py. The baseline is the stored model (eb679fc).
The shuffled control hands every player somebody else's Understat values from his season: same columns, no information.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import history_ablation as ha
from src import league_calibration as lc
from src import understat_shots as us
from src import valuation_and_age_curves as va

BASE, US, SHUFFLED = "Baseline (eb679fc)", "+ Understat shot origin", "control: + Understat, shuffled between players"
STORED = ("injury", "set_piece")                # the blocks of eb679fc, fixed here so that the baseline cannot drift
VARIANTS = {BASE: va.with_blocks(va.CORE_PILLARS, STORED), US: va.with_blocks(va.CORE_PILLARS, (*STORED, "understat")),
            SHUFFLED: va.with_blocks(va.CORE_PILLARS, (*STORED, "understat"))}


def decide(res: dict, rep: dict) -> dict:
    """Fixed before the results were seen. Adopt only if the mean refit RMSE falls by more than one baseline refit SD, at least 90%
    of refit pairs beat the baseline, the shuffled control is beaten too, P20-P80 coverage stays at 50-70% in every season, and
    the worst league bias grows by at most 0.002. A tie is not enough: the stored model stays as it is.
    """
    b, m, sd = rep["mean"][BASE], rep["mean"][US], rep["sd"][BASE]["rmse"]
    cov = [res[US]["overall"]["coverage"], *res[US]["coverage_by_season"].values()]
    tests = {"mean_rmse_below_baseline": m["rmse"] < b["rmse"], "gain_above_one_refit_sd": b["rmse"] - m["rmse"] > sd,
             "pair_wins_at_least_90pct": rep[f"share_of_replicate_pairs_better_than_{BASE[0]}"][US]["rmse"] >= ha.MIN_PAIR_WINS,
             "beats_shuffled_control": m["rmse"] < rep["mean"][SHUFFLED]["rmse"], "coverage_ok": min(cov) >= ha.COVERAGE[0] and max(cov) <= ha.COVERAGE[1],
             "league_balance_ok": m["max_abs_bias"] <= b["max_abs_bias"] + ha.BIAS_TOLERANCE}
    return {"rule": decide.__doc__, "rmse_change": m["rmse"] - b["rmse"], "baseline_refit_sd": sd,
            "tests": {k: bool(v) for k, v in tests.items()}, "adopted": bool(all(tests.values()))}


def main() -> None:
    t0 = time.time()
    con = va.guarded_connect()
    try:
        inp = va.load_inputs(con, (*STORED, "understat"))
    finally:
        con.close()
    d = va.assemble(inp)
    X, noise = va.style_frame(d, inp["eb"]), ha.shuffle_blocks(d, ("understat",))
    flat = lambda v: [f for fs in VARIANTS[v].values() for f in fs]
    folds = {}
    for t in [va.WARMUP] + va.FORWARD:
        P = va.roles_as_of(d, X, t - 1)
        for v in VARIANTS:
            x = noise if v == SHUFFLED else d
            folds[v, t] = va.Fold(x, va.design(x, P, flat(v)), t)
    o, best = lc.score_variants(d, folds, VARIANTS)
    us.say(f"folds scored ({time.time() - t0:.0f}s)")
    q, res = {v: o[o["variant"].eq(v)] for v in VARIANTS}, {}
    for v, x in q.items():
        by = {int(t): va.metrics(g["y"], g["p50"], g["p20"], g["p80"]) for t, g in x.groupby("season")}
        res[v] = {"n_features": len(flat(v)), "overall": va.metrics(x["y"], x["p50"], x["p20"], x["p80"]),
                  "rmse_by_season": {t: m["rmse_log"] for t, m in by.items()}, "coverage_by_season": {t: m["coverage"] for t, m in by.items()},
                  "rmse_by_position": {k: va.metrics(g["y"], g["p50"])["rmse_log"] for k, g in x.groupby(d.loc[x.index, "macro_pos"])},
                  **lc.valuation_by_league(x["y"], x["p50"], x["p20"], x["p80"], x["primary_league"], x["tier"])}
    e = {v: ((x["p50"] - x["y"]) ** 2).to_numpy() for v, x in q.items()}
    gain = lambda a, b: float(np.sqrt(b) - np.sqrt(a))
    boot = {v: {"diff": gain(e[BASE].mean(), e[v].mean()), "ci95_player_bootstrap": lc.cluster_boot(
        q[BASE]["fbref_player_uid"], e[BASE], e[v], stat=gain)} for v in VARIANTS if v != BASE}
    rep = lc.seed_replicates(d, folds, best, list(VARIANTS), BASE)
    decision = decide(res, rep)
    us.save_audit({"valuation_ablation": {"features": va.HISTORY_BLOCKS["understat"][2], "variants": res, "paired_rmse_difference_vs_baseline": boot,
                                          "seed_replicates": rep, "decision": decision}})
    wins = rep[f"share_of_replicate_pairs_better_than_{BASE[0]}"]
    print(pd.DataFrame({v: {"features": res[v]["n_features"], "RMSE": res[v]["overall"]["rmse_log"], "RMSE 6 refits": rep["mean"][v]["rmse"],
                            "sd": rep["sd"][v]["rmse"], "pair wins": wins.get(v, {}).get("rmse", np.nan), "coverage": res[v]["overall"]["coverage"],
                            "worst league bias, refits": rep["mean"][v]["max_abs_bias"], "mean league bias, refits": rep["mean"][v]["mean_abs_bias"]}
                        for v in VARIANTS}).T.round(5).to_string())
    print(pd.DataFrame({v: r["rmse_by_position"] for v, r in res.items()}).T.round(4).to_string())
    print(boot, "\n", decision["tests"], f"\nadopted: {decision['adopted']}")
    if decision["adopted"] != ("understat" in va.ADOPTED_BLOCKS):
        print(f"NOTE: valuation_and_age_curves.ADOPTED_BLOCKS is {va.ADOPTED_BLOCKS}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main()
