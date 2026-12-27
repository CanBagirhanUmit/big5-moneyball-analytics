"""The 2024-25 picks against Transfermarkt prices of June 2026: one fresh season, with rules written down before the run.

Run:  python -m src.backtest_2024_25              (the test; writes outputs/reports/backtest_2024_25.json)
      python -m src.backtest_2024_25 --rehearse   (the same code on 2023-24, whose outcome was published before; writes nothing)

The rules are in NOTES.md, "Session 7". football.db is only read, no model is refitted, and the signals are the stored strictly forward
rows of 2024-25. Session 4 keeps its own cutoff of 30 June 2025 and its own report.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from src import backtest_and_audit as bt
from src import build_app_data as app_data
from src import player_history as ph
from src import valuation_and_age_curves as va
from src.workbench import logic

SEASON, REHEARSAL = 2024, 2023
REPORT_JSON = va.REPORT_DIR / "backtest_2024_25.json"
RECENT = 60                                                     # days before 30 June: a later price inside this window counts as a June price
SEEN = ["Mohamed Salah", "Erling Haaland", "Harry Kane"]        # their later price was already printed in warehouse_audit.json
CONFIRMED, OPEN, REVERSED, GATED = "confirmed", "not confirmed", "reversed", "not tested: the main test was not confirmed"
RULES = {
    "main": "Strong Value against the five nearest Fairly Valued, Moderate Overvalued or Sell-High players of the same position in age and log price; one-year log price growth",
    "second": "players the app marks 'Favoured vs peers' against the five peers the app shows; judged only if the main test is confirmed",
    "stale starting prices": f"older than {bt.STALE} days on 30 June: left out of both tests",
    "verdict": "95% player bootstrap interval of the mean: above zero = confirmed, includes zero = not confirmed, below zero = reversed"}


def end_of(season: int) -> pd.Timestamp:
    return pd.Timestamp(season + 2, 6, 30)


def verdict(x: dict) -> str:
    lo, hi = x["ci95"]
    return CONFIRMED if lo > 0 else REVERSED if hi < 0 else OPEN


def main_effect(p: pd.DataFrame) -> dict:
    x = bt.matched_controls(p)["all"]
    return {k: x[k] for k in ("mean_log", "median_log", "hit_rate", "n", "balance_age_years", "balance_log_price")}


def fresh_start(p: pd.DataFrame) -> pd.DataFrame:
    return p[p["mv_entry_staleness_days"].le(bt.STALE)].reset_index(drop=True)


def main_test(p: pd.DataFrame, season: int) -> dict:
    """The main test and what happens to it under other choices. Only `result` carries the verdict."""
    f = fresh_start(p)
    recent = f["mv_next_date"].ge(end_of(season) - RECENT * ph.DAY)
    return {"rule": RULES["main"], "result": main_effect(f), "verdict": verdict(main_effect(f)["mean_log"]),
            "by_age_band": bt.matched_controls(f),
            "robustness": {"stale starting prices included": main_effect(p),
                           f"later price at most {RECENT} days before 30 June": main_effect(f[recent]),
                           "missing later price counts as -50%": main_effect(f.assign(growth=f["growth"].fillna(np.log(0.5)))),
                           "without " + ", ".join(SEEN): main_effect(f[~f["player"].isin(SEEN)])}}


def second_test(season: int, first: str) -> dict:
    s = app_data.peer_signal(app_data.outfield(), [season], f"{end_of(season):%Y-%m-%d}")
    return {"rule": RULES["second"], "result": s["by_signal"][logic.UP], "verdict": verdict(s["by_signal"][logic.UP]) if first == CONFIRMED else GATED,
            "by_signal": s["by_signal"], "favoured_up_to_22": s["favoured_up_to_22"], "spearman_edge_growth": s["spearman"], "n": s["n"]}


def run(season: int = SEASON, log: set | None = None) -> dict:
    d = bt.load(log, end_of(season))
    p = bt.signal_panel(d, "out", [season])
    first = main_test(p, season)
    late = p["mv_next_date"].dropna()
    return {"season": season, "rules": RULES, "main_test": first, "second_test": second_test(season, first["verdict"]),
            "sample": {"signals": len(p), "with_outcome": int(p["growth"].notna().sum()), "stale_starting_prices": int(len(p) - len(fresh_start(p))), "latest_outcome_date": str(late.max().date()),
                       f"share_of_later_prices_within_{RECENT}_days": float(late.ge(end_of(season) - RECENT * ph.DAY).mean())},
            "descriptive": bt.alpha(d, [season]), "_inputs": d}


def commit() -> dict:
    """Which commit the run started from, and whether any tracked file differed from it."""
    git = lambda *a: subprocess.run(["git", *a], cwd=va.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "tracked_files_changed": bool(git("status", "--porcelain", "--untracked-files=no"))}


def report(r: dict) -> None:
    a, b, o = r["main_test"], r["second_test"], r["descriptive"]["outfield"]
    line = lambda k, x, n: print(f"  {k:62} {bt.ci(x)}  n = {n}")
    print(f"\n{r['season']}-{(r['season'] + 1) % 100}, prices up to {r['sample']['latest_outcome_date']}: {r['sample']}")
    print(f"MAIN TEST: {a['verdict'].upper()}")
    line("Strong Value against peers", a["result"]["mean_log"], a["result"]["n"])
    print(f"  balance: age {a['result']['balance_age_years']:+.2f} years, log price {a['result']['balance_log_price']:+.3f}")
    for k, x in a["robustness"].items():
        line(k, x["mean_log"], x["n"])
    for k, x in a["by_age_band"].items():
        line(f"age {k}", x["mean_log"], x["n"])
    print(f"SECOND TEST: {b['verdict'].upper()}")
    for k, x in b["by_signal"].items():
        line(k, x, x["n"])
    print("DESCRIPTIVE (all starting prices, as in Session 4)")
    line("rank correlation of gap and growth", o["spearman_gap_growth_within_season"], o["spearman_gap_growth_within_season"]["n"])
    for k, x in o["by_tier"].items():
        line(k + " against the season mean", x["mean_log_vs_season"], x["n"])
    for k, x in o["strategy_differences"].items():
        line(k, x["mean_log"], x["n_a"])
    for k, x in o["breakdown"]["league"].items():
        if "mean_log" in x["value_minus_rest"]:
            line(f"{k}: value minus rest", x["value_minus_rest"]["mean_log"], x["value_minus_rest"]["n_a"])
    g = r["descriptive"]["goalkeepers"]["spearman_gap_growth_within_season"]
    line("goalkeepers: rank correlation of gap and growth", g, g["n"])


def main() -> None:
    rehearse = "--rehearse" in sys.argv[1:]
    start = commit()
    r = run(REHEARSAL if rehearse else SEASON)
    report(r)
    if not rehearse:
        bt.save(REPORT_JSON, {k: v for k, v in r.items() if not k.startswith("_")} | {"run_from": start})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
