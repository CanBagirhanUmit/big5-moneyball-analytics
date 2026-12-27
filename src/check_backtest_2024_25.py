"""Acceptance gate for the 2024-25 test against prices of June 2026.

Run:  python -m src.check_backtest_2024_25              (after src.backtest_2024_25; exit code 1 if any gate fails)
      python -m src.check_backtest_2024_25 --rehearse   (only the gates on 2023-24; reads no price after 30 June 2025)

The rehearsal must return numbers that were published before this test existed. No gate depends on whether the signal worked.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import backtest_2024_25 as nb
from src import backtest_and_audit as bt
from src import valuation_and_age_curves as va
from src.check_backtest import intervals, worst_difference
from src.check_gk_and_oop import DB, fingerprint
from src.check_roles import Gates, show

KEY = va.KEY
FROZEN = ["player_valuation_oof", "gk_valuation_oof", "player_season_master", "gk_season_master", "tm_valuations"]
PEERS = ["Fairly Valued", "Moderate Overvalued", "Sell-High"]


def own_main_test(p: pd.DataFrame) -> tuple[float, int]:
    """The main test again, written without the functions of the backtest."""
    q = p[p["mv_entry_staleness_days"].le(180) & p["mv_next"].notna()]
    age, price = q["age_june30"].to_numpy(float), np.log(q["mv_entry_eur"].to_numpy(float))
    g, pos, tier = np.log(q["mv_next"].to_numpy(float) / q["mv_entry_eur"].to_numpy(float)), q["macro_pos"].to_numpy(), q["moneyball_tier"].to_numpy()
    x, y, out = age / age.std(ddof=1), price / price.std(ddof=1), []
    for i in np.flatnonzero(tier == "Strong Value"):
        c = np.flatnonzero((pos == pos[i]) & np.isin(tier, PEERS))
        near = c[np.argsort((x[c] - x[i]) ** 2 + (y[c] - y[i]) ** 2, kind="stable")[:5]]
        out.append(g[i] - g[near].mean())
    return float(np.mean(out)), len(out)


def check_season(g: Gates, r: dict) -> None:
    """Gates that hold for any season, with the outcome taken from two tables."""
    t, d = r["season"], r["_inputs"]
    name, lo, hi = f"{t}-{(t + 1) % 100}", pd.Timestamp(t + 1, 6, 30), nb.end_of(t)
    con = sqlite3.connect(DB, uri=True)
    for kind, table in (("out", "player"), ("gk", "gk")):
        p = bt.signal_panel(d, kind, [t])
        g.add(f"{name} {kind}: strictly forward predictions of this season only", set(p["season_start"]) == {t} and set(p["prediction_type"]) == {"forward_oof"} and p["min"].ge(va.REGULAR_MIN).all(), len(p), "forward_oof, 900+ min")
        q = p[p["mv_next"].notna()]
        g.add(f"{name} {kind}: later price dated after the signal, within twelve months", q["mv_next_date"].gt(lo).all() and q["mv_next_date"].le(hi).all() and d["values"]["date"].max() <= hi, str(q["mv_next_date"].max().date()), f"in ({lo.date()}, {hi.date()}]")
        if kind == "out":          # stored by build_warehouse with code of its own; the backtest itself may not read it
            s = pd.read_sql(f"SELECT fbref_player_uid, season_start, target_mv_plus1y_eur AS other FROM {table}_season_master WHERE season_start = {t}", con)
            z = p.merge(s, on=KEY, validate="one_to_one")
            g.add(f"{name} {kind}: later price equals the target column of the warehouse", z["mv_next"].fillna(-1).eq(z["other"].astype(float).fillna(-1)).all(), len(z), "every player, missing ones too")
    con.close()
    p = bt.signal_panel(d, "out", [t])
    mine, n = own_main_test(p)
    x = r["main_test"]["result"]
    g.add(f"{name}: main test recomputed with separate code", abs(mine - x["mean_log"]["value"]) < 1e-9 and n == x["n"], f"{mine:+.4f}, n = {n}", f"{x['mean_log']['value']:+.4f}, n = {x['n']}")
    f, rng = nb.fresh_start(p), np.random.default_rng(3)
    sham = [bt.matched_pairs(f.assign(moneyball_tier=f.groupby("macro_pos")["moneyball_tier"].transform(lambda s: rng.permutation(s.to_numpy()))))["diff"].mean() for _ in range(60)]
    g.add(f"{name}: shuffled tiers find nothing on average", abs(np.mean(sham)) < 3 * np.std(sham) / np.sqrt(len(sham)) + 0.01, f"mean {np.mean(sham):+.4f}, spread {np.std(sham):.3f}", "about 0")


def check_rehearsal(g: Gates, r: dict) -> None:
    old = json.loads(bt.AUDIT_JSON.read_text(encoding="utf-8"))["alpha_backtest"]
    for k in ("outfield", "goalkeepers"):
        a, b = r["descriptive"][k]["by_season"][nb.REHEARSAL], old[k]["by_season"][str(nb.REHEARSAL)]
        diff, where = worst_difference(bt.plain(a), b)
        g.add(f"rehearsal: {k} of 2023-24 equal the published Session 4 figures", diff < 1e-9, f"{diff:.0e} {where}", "identical")
    a, b = r["main_test"]["result"], r["second_test"]["result"]
    g.add("rehearsal: both tests give the figures of the plan", (round(a["mean_log"]["value"], 3), a["n"], round(b["value"], 3), b["n"]) == (0.112, 137, 0.061, 132), f"{a['mean_log']['value']:+.3f} (n = {a['n']}), {b['value']:+.3f} (n = {b['n']})", "+0.112 (137), +0.061 (132)")


def check_frozen(g: Gates, now: dict[str, list]) -> None:
    before = json.loads(bt.HASHES_JSON.read_text(encoding="utf-8"))
    changed = [k for k in FROZEN if before[k] != now[k]]
    g.add("predictions, starting prices and valuations identical to before Session 4", not changed, changed or f"{len(FROZEN)} tables", "same SHA-256")


def check_reads(g: Gates, reads: set) -> None:
    bad = sorted(f"{a}.{b}" for a, b in reads if (b or "").startswith(("target_mv", "snapshot_")) or "contract" in (b or ""))
    g.add("target_mv_*, snapshot_* or contract columns read by the test", not bad, bad or f"0 of {len(reads)}", "0")


def check_verdicts(g: Gates, r: dict) -> None:
    rule = lambda c: nb.CONFIRMED if c[0] > 0 else nb.REVERSED if c[1] < 0 else nb.OPEN
    a, b = r["main_test"], r["second_test"]
    want = rule(b["result"]["ci95"]) if a["verdict"] == nb.CONFIRMED else nb.GATED
    g.add("verdicts follow the written rule", a["verdict"] == rule(a["result"]["mean_log"]["ci95"]) and b["verdict"] == want, f"{a['verdict']} / {b['verdict']}", "rule")


def check_report(g: Gates, r: dict) -> None:
    stored = json.loads(nb.REPORT_JSON.read_text(encoding="utf-8"))
    diff, where = worst_difference(bt.plain({k: v for k, v in r.items() if not k.startswith("_")}), {k: v for k, v in stored.items() if k not in ("run_from", "gates")})
    g.add("stored report equals a new run", diff < 1e-9, f"{diff:.0e} {where}", "< 1e-9")
    x = list(intervals(stored))
    g.add("every interval is ordered and has a sample size", all(c[0] <= c[1] and n for _, _, c, n in x), len(x), "all")
    g.add("the run started from a commit without changed files", not stored["run_from"]["tracked_files_changed"], stored["run_from"]["commit"][:7], "clean")


def main() -> int:
    rehearse = "--rehearse" in sys.argv[1:]
    g, reads = Gates(), set()
    for message in ("Mean of empty slice", "invalid value encountered in scalar divide"):       # one group, the goalkeepers of La Liga, has seven value players: a resample without any of them gives NaN and is left out
        warnings.filterwarnings("ignore", message, RuntimeWarning)
    with ProcessPoolExecutor(3) as pool:                       # the hashes are taken next to the runs
        jobs = [pool.submit(fingerprint, t) for t in FROZEN]
        past = nb.run(nb.REHEARSAL)
        check_season(g, past)
        check_rehearsal(g, past)
        check_verdicts(g, past)
        if not rehearse:
            r = nb.run(nb.SEASON, reads)
            check_season(g, r)
            check_verdicts(g, r)
            check_reads(g, reads)
            check_report(g, r)
        check_frozen(g, {t: [n, h] for t, n, h in (j.result() for j in jobs)})
    res = pd.DataFrame(g.rows)
    show("2024-25 GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    if not rehearse:
        bt.save(nb.REPORT_JSON, json.loads(nb.REPORT_JSON.read_text(encoding="utf-8")) | {"gates": {"passed": ok, "total": len(res)}})
    print(f"\n{ok}/{len(res)} gates passed")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 110, "display.max_columns", 40)
    sys.exit(main())
