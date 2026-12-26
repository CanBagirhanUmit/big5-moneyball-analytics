"""Acceptance gate for the Session 4 backtest, fee, workload and audit results.

Run:  python -m src.check_backtest      (~1 min; exit code 1 if any gate fails)

Everything is recomputed and compared with the stored files. Leakage is tested by adding invented future data and checking that nothing
moves, and the statistics by shuffling the signal. football.db must still match the hashes taken before this layer was first run.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import backtest_and_audit as bt
from src import player_history as ph
from src import valuation_and_age_curves as va
from src.check_gk_and_oop import DB, REFERENCE, fingerprint
from src.check_roles import Gates, show

KEY, DAY = va.KEY, ph.DAY


def intervals(x, path: str = "", counted: bool = False):
    """Every {value, ci95} in the report with its path and whether a sample size stands next to it or above it."""
    if isinstance(x, dict):
        counted = counted or any(k in ("n", "players", "signals") or str(k).startswith("n_") for k in x)
        if "ci95" in x:
            yield path, x.get("value", x.get("effect", x.get("premium_pct"))), x["ci95"], counted
        for k, v in x.items():
            yield from intervals(v, f"{path}/{k}", counted)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from intervals(v, f"{path}/{i}", counted)


def worst_difference(a, b, path: str = "") -> tuple[float, str]:
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return np.inf, f"{path}: keys differ"
        return max((worst_difference(a[k], b[k], f"{path}/{k}") for k in a), default=(0.0, ""))
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return np.inf, f"{path}: length differs"
        return max((worst_difference(x, y, f"{path}/{i}") for i, (x, y) in enumerate(zip(a, b))), default=(0.0, ""))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) / max(1.0, abs(b)), path
    return (0.0, "") if a == b else (np.inf, f"{path}: {a!r} / {b!r}")


# ---------------------------------------------------------------------------
def check_tables(g: Gates, now: dict[str, list]) -> None:
    before = json.loads(bt.HASHES_JSON.read_text(encoding="utf-8"))
    changed = sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))
    g.add("all prior tables identical to before Session 4 (row counts and SHA-256), none added", not changed, changed or f"{len(now)}/{len(before)} tables", "unchanged")
    older = json.loads(REFERENCE.read_text(encoding="utf-8"))
    g.add("outfield tables also match the older committed reference", all(now.get(k) == v for k, v in older.items()), f"{len(older)} tables", "unchanged")


def check_reads(g: Gates, reads: set, r: dict) -> None:
    bad = sorted(f"{a}.{b}" for a, b in reads if b and b.startswith(("target_mv", "snapshot_")) or "contract" in (b or ""))
    g.add("target_mv_*, snapshot_* or contract columns read", not bad, bad or f"0 of {len(reads)}", "0")
    con, refused = bt.connect(), 0
    for sql in ("SELECT target_mv_plus1y_eur FROM player_season_master", "SELECT snapshot_market_value_eur FROM tm_players", "SELECT snapshot_contract_expiration_date FROM tm_players"):
        try:
            con.execute(sql)
        except sqlite3.DatabaseError:
            refused += 1
    try:
        con.execute("DELETE FROM build_log")
        writable = True
    except sqlite3.DatabaseError:
        writable = False
    con.close()
    g.add("SQLite refuses those columns and any write", refused == 3 and not writable, f"{refused}/3 refused, writable: {writable}", "3/3, False")
    d, t = r["_inputs"], r["_deals"]
    last = {"valuations": d["values"]["date"].max(), "appearances": d["appearances"]["date"].max(), "fixtures": d["fixtures"]["date"].max(), "deals": t["transfer_date"].max()}
    g.add("nothing dated after 30 June 2025 is used", max(last.values()) <= bt.END, {k: str(v.date()) for k, v in last.items()}, "<= 2025-06-30")


def check_alpha(g: Gates, r: dict) -> None:
    d, a = r["_inputs"], r["alpha_backtest"]
    for kind, name in (("out", "outfield"), ("gk", "goalkeepers")):
        p = bt.signal_panel(d, kind)
        g.add(f"{name}: only strictly forward predictions of 2020-21 to 2023-24", set(p["prediction_type"]) == {"forward_oof"} and set(p["season_start"]) == set(bt.SIGNAL) and p["min"].ge(va.REGULAR_MIN).all(),
              f"{len(p)} signals", "forward_oof, 900+ min")
        q = p[p["mv_next"].notna()]
        lo, hi = ph.july1(q["season_start"] + 1) - DAY, ph.july1(q["season_start"] + 2) - DAY
        g.add(f"{name}: outcome price dated after the signal and within twelve months", (q["mv_next_date"].gt(lo) & q["mv_next_date"].le(hi)).all(), str(q["mv_next_date"].max().date()), "in (30 Jun t+1, 30 Jun t+2]")
        # The same outcome from another table: next season's entry price of players still in the Big 5.
        m = d["master" if kind == "out" else "gk_master"][KEY + ["mv_entry_eur"]]
        j = q.merge(m.assign(season_start=m["season_start"] - 1).rename(columns={"mv_entry_eur": "other"}), on=KEY).dropna(subset=["other"])
        g.add(f"{name}: outcome equals the next season's entry price where one exists", (j["other"] == j["mv_next"]).all(), f"{(j['other'] == j['mv_next']).mean():.2%} of {len(j)}", "100%")
        con = sqlite3.connect(DB, uri=True)
        s = pd.read_sql("SELECT fbref_player_uid, season_start, mv_entry_eur AS mv, fair_value_mid_eur AS fv FROM " + ("player" if kind == "out" else "gk") + "_valuation_oof", con)
        con.close()
        z = p.merge(s, on=KEY, validate="one_to_one")
        g.add(f"{name}: gap = log(fair value / price)", np.allclose(z["gap"], np.log(z["fv"] / z["mv"]), atol=1e-6), len(z), "identity")
        rng = np.random.default_rng(1)
        q = q.assign(fake=q.groupby("season_start")["gap"].transform(lambda x: rng.permutation(x.to_numpy())))
        rho = bt.spearman_ci(q, "fake", "growth", ["season_start"], 300)
        g.add(f"{name}: shuffled gap predicts nothing", rho["ci95"][0] < 0 < rho["ci95"][1], bt.ci(rho), "interval contains 0")
    p, t0 = bt.signal_panel(d, "out"), 2022
    m = d["master"].copy()
    later = m["season_start"].ge(t0)
    m.loc[later, "mv_entry_eur"] *= np.random.default_rng(2).uniform(0.1, 10, int(later.sum()))
    x, y = bt.naive_gap(d, t0), bt.naive_gap({"master": m}, t0)
    lv = lambda f: np.log(f[f["season_start"].eq(t0)].set_index(KEY)["mv_entry_eur"])
    dev = float(((x + lv(d["master"]).reindex(x.index)) - (y + lv(m).reindex(y.index))).abs().max())
    g.add("spreadsheet benchmark learns from earlier seasons only", dev < 1e-9, f"{dev:.0e}", "0 when prices from season t on are replaced")
    o = a["outfield"]
    means = {k: p.loc[p["moneyball_tier"].eq(k), "growth"].mean() for k in bt.TIERS}
    g.add("tier means recomputed directly", all(abs(means[k] - o["by_tier"][k]["mean_log"]["value"]) < 1e-12 for k in means), {k: round(v, 3) for k, v in means.items()}, "identical")
    b = o["matched_controls"]["all"]
    g.add("matched controls are balanced", abs(b["balance_age_years"]) < 0.5 and abs(b["balance_log_price"]) < 0.15, f"age {b['balance_age_years']:+.2f} y, log price {b['balance_log_price']:+.2f}", "< 0.5 y, < 0.15")


def check_transfers(g: Gates, r: dict) -> None:
    d, t, o = r["_inputs"], r["_deals"], r["transfers"]
    mth, yr = t["transfer_date"].dt.month, t["transfer_date"].dt.year
    ok = np.where(t["window"].eq("Winter"), mth.isin([1, 2]), mth.between(6, 9) | (yr.eq(2020) & mth.eq(10)))
    g.add("only paid deals in January-February or June-September (and October 2020)", ok.all() and t["transfer_fee_eur"].gt(0).all(), t["window"].value_counts().to_dict(), "all")
    n = int((yr.eq(2020) & mth.eq(10)).sum())
    g.add("October 2020 counted as summer 2020", n > 0 and t.loc[yr.eq(2020) & mth.eq(10), ["window", "window_season"]].drop_duplicates().to_numpy().tolist() == [["Summer", 2020]], n, "about 69")
    g.add("no future-scheduled transfer", t["is_future_scheduled"].eq(0).all() and t["transfer_date"].le(bt.END).all(), o["cleaning"]["dated_after_2025_06_30_removed"], "0 kept")
    f = t[t["fair_value_mid_eur"].notna()]
    cut = ph.july1(f["signal_season"] + 1) - DAY
    g.add("fair value was fixed before the deal", (cut < f["transfer_date"]).all() and f["signal_season"].ge(2020).all(), f"closest {(f['transfer_date'] - cut).dt.days.min()} day(s)", "> 0 days, forward seasons")
    # Invented future: for each player's last deal, football, an injury and a huge price dated on or after the deal.
    base, _ = bt.clean_transfers(d)
    last = base.groupby("pid").tail(1)
    e = dict(d)
    play = pd.concat([last[["pid"]].assign(club_id=last["from_club_id"], date=last["transfer_date"] + i * DAY, season=last["transfer_date"].dt.year - 1, minutes_played=90) for i in range(12)])
    e["league_minutes"] = pd.concat([d["league_minutes"], play])
    e["spells"] = pd.concat([d["spells"], pd.DataFrame({"player_id": last["pid"], "from_date": last["transfer_date"] + DAY, "end_date": last["transfer_date"] + 200 * DAY, "injury_class": "medical"})])
    e["values"] = pd.concat([d["values"], pd.DataFrame({"pid": last["pid"], "date": last["transfer_date"], "mv": 9e9})])
    v = bt.attach_state(bt.attach_values(base, e), e)
    v["state"] = bt.states(v)
    i = ["pid", "transfer_date"]
    j = last[i].merge(t[i + ["state", "share", "mv_pre"]], on=i).merge(v[i + ["state", "share", "mv_pre"]], on=i, suffixes=("", "_fake"))
    same = j["state"].eq(j["state_fake"]) & np.isclose(j["share"], j["share_fake"], equal_nan=True) & np.isclose(j["mv_pre"], j["mv_pre_fake"], equal_nan=True)
    g.add("invented football, injury and price from the day of the deal on change nothing", same.all() and len(j) > 1000, f"{int(same.sum())}/{len(j)} deals", "all identical")
    c = o["playing_time_cross_check"]
    g.add("playing time agrees with player_performances.csv", c["spearman"] > 0.85, f"Spearman {c['spearman']:.2f}, median gap {c['median_abs_difference_minutes']:.0f} min, n = {c['winter_deals']}", "> 0.85")
    con = sqlite3.connect(DB, uri=True)
    s = pd.read_sql("SELECT player_id, from_date, end_date, injury_class FROM tm_injuries_clean", con, parse_dates=["from_date", "end_date"])
    con.close()
    k = s.merge(d["spells"][s.columns], how="left", on=list(s.columns), indicator=True)["_merge"].eq("both")
    g.add("injury spells equal the stored table for outfield players", k.all(), f"{int(k.sum())}/{len(s)}", "all")
    q = t[t["window_season"].between(*bt.PRIMARY) & t["mv_pre"].notna() & t["state"].isin(["fringe, healthy", "injured or returning"])]
    y, w, rng = q["log_fee_mv"].to_numpy(), q["window"].eq("Winter").to_numpy(), np.random.default_rng(3)
    prem = lambda w: 100 * (np.exp(np.median(y[w]) - np.median(y[~w])) - 1)
    sham = np.array([prem(rng.permutation(w)) for _ in range(2000)])
    seen = o["primary_2022_2024"]["fee / MV_pre"]["Fringe / out of favour / injured"]["premium_pct"]["value"]
    g.add("fringe winter discount recomputed; shuffled window labels do not reproduce it", abs(prem(w) - seen) < 1e-9 and (np.abs(sham) >= abs(seen)).mean() < 0.05,
          f"{seen:.1f}%, permutation p = {(np.abs(sham) >= abs(seen)).mean():.4f}", "p < 0.05")


def check_u21(g: Gates, r: dict) -> None:
    d = r["_inputs"]
    p = bt.u21_panel(d)
    g.add("workload cohort: one row per player, outcomes end by 2024-25", p["pid"].is_unique and p["season_start"].max() + 3 == 2024, f"{len(p)} players, last cohort {p['season_start'].max()}", "unique, 2021")
    b21 = p["dob"] + pd.DateOffset(years=21)
    g.add("workload exposure ends before the outcomes start", (b21 < ph.july1(p["season_start"] + 1)).all(), "all", "21st birthday before 1 July t+1")
    con = sqlite3.connect(DB, uri=True)
    s = pd.read_sql("SELECT fbref_player_uid, season_start, inj_days_season FROM player_season_injuries", con)
    con.close()
    w = pd.concat([s.assign(season_start=s["season_start"] - k) for k in (1, 2, 3)]).groupby(KEY)["inj_days_season"].agg(["sum", "count"]).reset_index()
    j = p.merge(w[w["count"].eq(3)], on=KEY)
    g.add("injury days agree with player_season_injuries for players seen in all three seasons", len(j) > 200 and np.allclose(j["inj_days"], j["sum"]), len(j), "identical")
    share = p["heavy"].mean()
    g.add("top quartile is a quartile", 0.23 < share < 0.27, f"{share:.1%}", "25%")


def check_report(g: Gates, r: dict) -> None:
    raw = bt.AUDIT_JSON.read_text(encoding="utf-8")
    stored, table = json.loads(raw), json.loads(bt.PREMIUM_JSON.read_text(encoding="utf-8"))
    fresh = json.loads(json.dumps(bt.plain({k: v for k, v in r.items() if not k.startswith("_")}), default=str))
    w, where = worst_difference(fresh, {k: v for k, v in stored.items() if k != "gates"})
    g.add("stored report reproduces", w < 1e-6, f"max diff {w:.0e} {where if w >= 1e-6 else ''}", "identical")
    w, where = worst_difference(json.loads(json.dumps(bt.plain(r["_lookup"]))), table)
    g.add("stored premium lookup reproduces", w < 1e-6, f"max diff {w:.0e} {where if w >= 1e-6 else ''}", "identical")
    g.add("report files are strict JSON", "NaN" not in raw and "Infinity" not in raw, "no NaN or Infinity", "valid")
    c = list(intervals(stored))
    bad = [x for x, v, (lo, hi), _ in c if v is None or lo is None or hi is None or not lo <= hi]
    out = [x for x, v, (lo, hi), _ in c if x not in bad and not lo - 1e-9 <= v <= hi + 1e-9]
    g.add("every interval is finite and ordered", not bad, bad[:3] or f"{len(c)} intervals", "all")
    g.add("every estimate lies inside its interval", not out, out[:3] or len(c), "all")
    lone = [x for x, *_, n in c if not n]
    g.add("every interval has a sample size with it", not lone, lone[:3] or len(c), "all")
    rows = pd.DataFrame(table["rows"])
    rule = (rows["n_winter"].ge(bt.MIN_CELL) & (rows["premium_pct_lo95"].gt(0) | rows["premium_pct_hi95"].lt(0))).eq(rows["usable"])
    g.add("lookup: `usable` only with 30+ winter deals and an interval without zero", rule.all(), f"{int(rows['usable'].sum())} of {len(rows)} usable", "rule holds")
    g.add("lookup: ratios positive, both periods and metrics present", rows.filter(like="median_ratio").gt(0).all().all() and len(rows) == 20, len(rows), "20 rows")
    g.add("blind spots and horizon limits are written down", {"wages", "contract years", "international tournaments", "off-ball movement and speed"} <= set(stored["blind_spots"]) and any("28 to 30" in x for x in stored["u21_workload"]["limits"]),
          len(stored["blind_spots"]), "present")
    g.add("ten largest misses listed with a cause, outfield and goalkeepers", all(len(v[k]) == 10 and all(x["main_cause"] for x in v[k]) for v in stored["misses_2024_25"].values() for k in ("largest_log", "largest_log_fresh_prices", "largest_eur")), "2 x 3 x 10", "complete")


def main() -> int:
    g, reads = Gates(), set()
    con = sqlite3.connect(DB, uri=True)
    names = sorted(x for (x,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"))
    con.close()
    with ProcessPoolExecutor(3) as pool:                       # hashing runs next to the recomputation
        jobs = [pool.submit(fingerprint, t) for t in names]
        r = bt.run(reads)
        check_tables(g, {t: [n, h] for t, n, h in (j.result() for j in jobs)})
    check_reads(g, reads, r)
    check_alpha(g, r)
    check_transfers(g, r)
    check_u21(g, r)
    check_report(g, r)
    res = pd.DataFrame(g.rows)
    show("SESSION 4 GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    stored = json.loads(bt.AUDIT_JSON.read_text(encoding="utf-8"))
    bt.save(bt.AUDIT_JSON, stored | {"gates": {"passed": ok, "total": len(res)}})
    print(f"\n{ok}/{len(res)} gates passed")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 130, "display.max_columns", 40)
    sys.exit(main())
