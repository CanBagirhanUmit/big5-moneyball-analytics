"""Session 3 ablation: do injury history and set-piece features improve the intrinsic valuation?

Run:  python -m src.history_ablation             (needs the tables of src/player_history.py; ~3 min without cached fits)

Same expanding-window folds and production steps as the stored model; only the feature matrix differs. The shuffled
control hands every player the injury and set-piece values of somebody else from his season: it has the same columns and
no information, so a "gain" it also shows is not a gain. Results go to injury_workload_setpiece_audit.json.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import league_calibration as lc
from src import player_history as ph
from src import valuation_and_age_curves as va

BASE, INJ, SET, BOTH, SHUFFLED = ("Baseline (b5f1f4c, variant C)", "+ Injury history", "+ Set-piece portability", "+ Both",
                                  "control: + Both, shuffled between players")
BLOCKS = {BASE: (), INJ: ("injury",), SET: ("set_piece",), BOTH: ("injury", "set_piece"), SHUFFLED: ("injury", "set_piece")}
VARIANTS = {v: va.with_blocks(va.CORE_PILLARS, b) for v, b in BLOCKS.items()}
# Fixed before the results were seen.
MIN_PAIR_WINS = 0.90             # "improves": lower RMSE than the baseline in at least 90% of refit pairs
BIAS_TOLERANCE = 0.002           # worst league bias may not grow by more than this (log points, mean of refits)
COVERAGE = (0.50, 0.70)          # P20-P80 coverage, pooled and in every season


def shuffle_blocks(d: pd.DataFrame, blocks: tuple[str, ...] = ("injury", "set_piece")) -> pd.DataFrame:
    """Permute whole blocks between players of the same season and the same side of the 900-minute line."""
    rng, out = np.random.default_rng(va.SEED), d.copy()
    for _, _, cols in (va.HISTORY_BLOCKS[b] for b in blocks):
        for i in d.groupby(["season_start", d["min"].ge(va.REGULAR_MIN)]).indices.values():
            out.loc[d.index[i], cols] = d[cols].to_numpy(float)[rng.permutation(i)]
    return out


def decide(res: dict, rep: dict) -> dict:
    """Adopt the most accurate variant that improves on, or ties with, the baseline and keeps calibration and balance.

    tie = mean refit RMSE within one baseline refit SD. A variant that does no better than the shuffled control
    has added columns, not information, and is only ever called a tie.
    """
    base, sd, rows = rep["mean"][BASE], rep["sd"][BASE]["rmse"], {}
    for v in (INJ, SET, BOTH):
        m = rep["mean"][v]
        wins = rep[f"share_of_replicate_pairs_better_than_{BASE[0]}"][v]["rmse"]
        cov = [res[v]["overall"]["coverage"], *res[v]["coverage_by_season"].values()]
        better = wins >= MIN_PAIR_WINS and m["rmse"] < min(base["rmse"], rep["mean"][SHUFFLED]["rmse"])
        rows[v] = {"rmse_change": m["rmse"] - base["rmse"], "pair_wins": wins,
                   "accuracy": "improves" if better else "ties" if abs(m["rmse"] - base["rmse"]) <= sd else "better, not repeatable"
                   if m["rmse"] < base["rmse"] else "worse",
                   "calibration_ok": bool(min(cov) >= COVERAGE[0] and max(cov) <= COVERAGE[1]),
                   "league_balance_ok": bool(m["max_abs_bias"] <= base["max_abs_bias"] + BIAS_TOLERANCE)}
    ok = {v: r for v, r in rows.items() if r["accuracy"] in ("improves", "ties") and r["calibration_ok"] and r["league_balance_ok"]}
    adopted = min(ok, key=lambda v: rep["mean"][v]["rmse"]) if ok else BASE
    return {"rule": decide.__doc__, "baseline_refit_sd": sd, "variants": rows, "adopted": adopted, "adopted_blocks": list(BLOCKS[adopted])}


def main() -> None:
    t0 = time.time()
    con = va.guarded_connect()
    try:
        inp = va.load_inputs(con, ("injury", "set_piece"))
    finally:
        con.close()
    d = va.assemble(inp)
    X, noise = va.style_frame(d, inp["eb"]), shuffle_blocks(d)
    flat = lambda v: [f for fs in VARIANTS[v].values() for f in fs]
    folds = {}
    for t in [va.WARMUP] + va.FORWARD:
        P = va.roles_as_of(d, X, t - 1)
        for v in VARIANTS:
            x = noise if v == SHUFFLED else d
            folds[v, t] = va.Fold(x, va.design(x, P, flat(v)), t)
    o, best = lc.score_variants(d, folds, VARIANTS)
    ph.say(f"folds scored ({time.time() - t0:.0f}s)")
    q, res = {v: o[o["variant"].eq(v)] for v in VARIANTS}, {}
    for v, x in q.items():
        by = {int(t): va.metrics(g["y"], g["p50"], g["p20"], g["p80"]) for t, g in x.groupby("season")}
        res[v] = {"n_features": len(flat(v)), "overall": va.metrics(x["y"], x["p50"], x["p20"], x["p80"]),
                  "l2_rmse_log": va.metrics(x["y"], x["l2"])["rmse_log"], "rmse_by_season": {t: m["rmse_log"] for t, m in by.items()},
                  "coverage_by_season": {t: m["coverage"] for t, m in by.items()},
                  **lc.valuation_by_league(x["y"], x["p50"], x["p20"], x["p80"], x["primary_league"], x["tier"])}
    missed = pd.cut(d["inj_days_season"], [-1, 0, 30, 60, 120, 366], labels=["0", "1-30", "31-60", "61-120", "121+"])
    for v, x in q.items():                    # mean(actual - fair): positive = the model values these players too low
        g = (x["y"] - x["p50"]).groupby(missed[x.index], observed=True)
        res[v]["mean_log_residual_by_injury_days"] = {k: {"n": int(n), "residual": float(m)} for (k, m), n in zip(g.mean().items(), g.size())}
    e = {v: ((x["p50"] - x["y"]) ** 2).to_numpy() for v, x in q.items()}
    gain = lambda a, b: float(np.sqrt(b) - np.sqrt(a))
    boot = {v: {"diff": gain(e[BASE].mean(), e[v].mean()), "ci95_player_bootstrap": lc.cluster_boot(
        q[BASE]["fbref_player_uid"], e[BASE], e[v], stat=gain)} for v in VARIANTS if v != BASE}
    rep = lc.seed_replicates(d, folds, best, list(VARIANTS), BASE)
    decision = decide(res, rep)
    ph.save_audit({"valuation_ablation": {"variants": res, "paired_rmse_difference_vs_baseline": boot, "seed_replicates": rep, "decision": decision}})
    show = pd.DataFrame({v: {"features": res[v]["n_features"], "RMSE": res[v]["overall"]["rmse_log"], "RMSE 6 refits": rep["mean"][v]["rmse"],
                             "sd": rep["sd"][v]["rmse"], "coverage": res[v]["overall"]["coverage"], "worst league bias, refits": rep["mean"][v]["max_abs_bias"]}
                         for v in VARIANTS}).T
    print(show.round(4).to_string())
    print(pd.DataFrame(decision["variants"]).T.to_string(), f"\nadopted: {decision['adopted']}")
    if tuple(decision["adopted_blocks"]) != va.ADOPTED_BLOCKS:
        print(f"NOTE: valuation_and_age_curves.ADOPTED_BLOCKS is {va.ADOPTED_BLOCKS}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
