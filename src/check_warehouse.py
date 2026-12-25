"""Acceptance gate for data/processed/football.db.

Run:  python -m src.check_warehouse      (exit code 1 if any gate fails)
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/processed/football.db"
SQL_PATH = ROOT / "sql/01_kpis.sql"
AUDIT_CSV = ROOT / "outputs/reports/unmatched_audit.csv"
REPORT = ROOT / "outputs/reports/warehouse_audit.json"

MIN_MATCH_RATE = 95.0
MAX_MEDIAN_MIN_DIFF = 30

SPOT_CHECKS = [
    ("mohamed-salah_1992_egy", [2023, 2024]),
    ("erling-haaland_2000_nor", [2023, 2024]),
    ("harry-kane_1993_eng", [2023, 2024]),
    ("joelinton_1996_bra", [2019, 2020, 2021, 2022, 2023]),
]


def load_queries(path: Path) -> dict[str, str]:
    parts = re.split(r"^-- name:\s*(\w+)\s*$", path.read_text(encoding="utf-8"), flags=re.M)
    return {name: sql.strip() for name, sql in zip(parts[1::2], parts[2::2])}


def show(title: str, df: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    print(df.to_string(index=False) if len(df) else "(no rows)")


class Gates:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, name: str, ok: bool, value, expected: str) -> None:
        self.rows.append({"gate": name, "passed": bool(ok), "value": value, "expected": expected})


def run_gates(con: sqlite3.Connection, g: Gates) -> None:
    def q(sql: str) -> pd.DataFrame:
        return pd.read_sql(sql, con)

    def one(sql: str):
        return con.execute(sql).fetchone()[0]

    def zero(name: str, sql: str) -> None:
        n = one(sql)
        g.add(name, n == 0, n, "0")

    # --- keys and scope
    for t in ["fbref_player_seasons", "player_season_master"]:
        zero(f"duplicate (uid, season) in {t}",
             f"SELECT COUNT(*) FROM (SELECT 1 FROM {t} GROUP BY fbref_player_uid, season_start HAVING COUNT(*) > 1)")
    a, b = one("SELECT COUNT(*) FROM fbref_player_seasons"), one("SELECT COUNT(*) FROM player_season_master")
    g.add("master keeps every canonical player-season", a == b, f"{b}/{a}", "equal")
    zero("GK rows in outfield tables",
         "SELECT (SELECT COUNT(*) FROM fbref_stints WHERE pos LIKE '%GK%')"
         " + (SELECT COUNT(*) FROM fbref_player_seasons WHERE primary_pos LIKE '%GK%')"
         " + (SELECT COUNT(*) FROM player_season_master WHERE primary_pos LIKE '%GK%')")
    zero("outfield uids linked to a TM goalkeeper",
         "SELECT COUNT(*) FROM fbref_tm_bridge b JOIN tm_players p ON p.player_id = b.tm_player_id"
         " WHERE p.position = 'Goalkeeper'")
    t = q("SELECT playing_time_mp mp, playing_time_min min, touches_touches touches FROM fbref_stints"
          " WHERE player = 'Emanuele Torrasi' AND season_start = 2017")
    g.add("Torrasi 2017-18 is one complete row", t.values.tolist() == [[1, 6, 12]], t.to_dict("records"),
          "1 row: 1 MP, 6 min, Opta block kept")

    # --- identity
    zero("player-seasons with more than 38 league matches + 3 (merged homonyms)",
         "SELECT COUNT(*) FROM fbref_player_seasons WHERE mp > 41")
    v = q("SELECT fbref_player_uid, tm_player_id, clubs_played FROM player_season_master"
          " WHERE player = 'Vitinha' AND season_start = 2023")
    g.add("the two Vitinhas (both 2000, POR) are separate in 2023-24",
          len(v) == 2 and v["tm_player_id"].nunique() == 2, v["clubs_played"].tolist(), "2 distinct players")
    zero("within-season tm_player_id collisions",
         "SELECT COUNT(*) FROM (SELECT 1 FROM player_season_master WHERE tm_player_id IS NOT NULL"
         " GROUP BY tm_player_id, season_start HAVING COUNT(DISTINCT fbref_player_uid) > 1)")

    # --- match rate and agreement
    reg = q("SELECT season_label, tm_player_id IS NOT NULL AS ok, tm_min_diff, tm_workload_available"
            " FROM player_season_master WHERE min >= 900")
    overall, by_season = 100 * reg["ok"].mean(), 100 * reg.groupby("season_label")["ok"].mean()
    g.add("match rate, regulars, overall", overall >= MIN_MATCH_RATE, round(overall, 2), ">= 95.0")
    g.add("match rate, regulars, worst season", by_season.min() >= MIN_MATCH_RATE,
          f"{by_season.min():.2f} ({by_season.idxmin()})", ">= 95.0")
    med = float(reg["tm_min_diff"].median())
    g.add("median |FBref - TM| minutes, regulars", med <= MAX_MEDIAN_MIN_DIFF, med, "<= 30")

    zero("bridge rows without club agreement and minutes/starts agreement",
         "SELECT COUNT(*) FROM fbref_tm_bridge WHERE club_match_share < 0.5 OR NOT"
         " (COALESCE(median_min_diff <= 90, 0) OR (median_min_diff IS NULL AND COALESCE(median_start_diff <= 1, 0)))")

    # --- aggregation correctness
    s = q("SELECT (SELECT SUM(playing_time_min) FROM fbref_stints) a, (SELECT SUM(min) FROM fbref_player_seasons) b,"
          " (SELECT SUM(performance_gls) FROM fbref_stints) c, (SELECT SUM(gls) FROM fbref_player_seasons) d").iloc[0]
    g.add("minutes and goals conserved from stints to seasons", s["a"] == s["b"] and s["c"] == s["d"],
          f"{int(s['b']):,} min, {int(s['d']):,} goals", "stint totals = season totals")
    # one-club seasons: our recomputed rates must reproduce the values FBref published
    pairs = {"cmp_pct": "total_cmp_pct", "sot_pct": "standard_sot_pct", "tkl_pct": "challenges_tkl_pct",
             "take_ons_succ_pct": "take_ons_succ_pct", "aerial_won_pct": "aerial_duels_won_pct",
             "g_per_sh": "standard_g_per_sh", "gls_p90": "per90_gls",
             "min_pct": "playing_time_min_pct"}
    cols = ", ".join(f"p.{k} AS new_{k}, s.{v} AS raw_{k}" for k, v in pairs.items())
    d = q(f"SELECT {cols} FROM fbref_player_seasons p JOIN fbref_stints s USING (fbref_player_uid, season_start)"
          " WHERE p.multi_club_season = 0 AND p.min >= 900")
    dev = {k: round(float((d[f"new_{k}"] - d[f"raw_{k}"]).abs().quantile(0.999)), 3) for k in pairs}
    ok = all(x <= (0.5 if k == "min_pct" else 0.06) for k, x in dev.items())
    g.add("recomputed rates reproduce FBref (one-club regulars, p99.9 abs. error)", ok, dev, "<= 0.06 (min_pct <= 0.5)")
    # FBref's SCA90 denominator skips matches without event data (awarded/abandoned games); ours is
    # min / 90 by specification, so a small set of rows legitimately differs by about one match.
    n, off = con.execute(
        "SELECT COUNT(*), SUM(ABS(p.sca_p90 - s.sca_sca90) > 0.02) FROM fbref_player_seasons p"
        " JOIN fbref_stints s USING (fbref_player_uid, season_start)"
        " WHERE p.multi_club_season = 0 AND p.min >= 900").fetchone()
    g.add("sca_p90 matches FBref except matches without event data", off / n <= 0.01, f"{off}/{n} rows differ", "<= 1%")

    lu = q("SELECT lineup_starts, distinct_positions_started n, primary_lineup_position p, position_counts_json j"
           " FROM tm_season_lineups")
    counts = [json.loads(x) for x in lu["j"]]
    wrong = sum(len(c) != n or not all(isinstance(v, int) for v in c.values())
                or sum(c.values()) > st or (n > 0 and c[p] != max(c.values()))
                for c, n, p, st in zip(counts, lu["n"], lu["p"], lu["lineup_starts"]))
    g.add("position_counts_json malformed or inconsistent", wrong == 0, wrong, "0")

    # --- leakage
    zero("mv_entry_date after season cutoff",
         "SELECT COUNT(*) FROM player_season_master WHERE mv_entry_date > (season_start + 1) || '-06-30'")
    zero("mv_entry older than 540 days",
         "SELECT COUNT(*) FROM player_season_master WHERE julianday((season_start + 1) || '-06-30')"
         " - julianday(mv_entry_date) > 540")
    zero("mv_prev_date after prior-year cutoff",
         "SELECT COUNT(*) FROM player_season_master WHERE mv_prev_date > season_start || '-06-30'")
    zero("target_mv_plus1y_date outside (cutoff, cutoff + 1y]",
         "SELECT COUNT(*) FROM player_season_master WHERE target_mv_plus1y_date <= (season_start + 1) || '-06-30'"
         " OR target_mv_plus1y_date > (season_start + 2) || '-06-30'")
    zero("target_mv_plus2y_date outside (cutoff + 1y, cutoff + 2y]",
         "SELECT COUNT(*) FROM player_season_master WHERE target_mv_plus2y_date <= (season_start + 2) || '-06-30'"
         " OR target_mv_plus2y_date > (season_start + 3) || '-06-30'")
    # independent re-derivation of mv_entry straight from tm_valuations
    zero("mv_entry differs from a direct SQL re-derivation",
         "SELECT COUNT(*) FROM player_season_master m WHERE m.tm_player_id IS NOT NULL AND m.mv_entry_eur IS NOT"
         " (SELECT v.market_value_eur FROM tm_valuations v WHERE v.player_id = m.tm_player_id"
         "   AND v.date <= (m.season_start + 1) || '-06-30'"
         "   AND julianday((m.season_start + 1) || '-06-30') - julianday(v.date) <= 540"
         "   ORDER BY v.date DESC LIMIT 1)")
    cols = [r[1] for r in con.execute("PRAGMA table_info(player_season_master)")]
    bad = [c for c in cols if c.startswith("snapshot_") or "contract" in c or c in ("position", "sub_position")]
    g.add("no snapshot, contract or current-position columns in master", not bad, bad, "[]")


def main() -> int:
    if not DB_PATH.exists():
        print("football.db not found: run python -m src.build_warehouse first")
        return 1
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_colwidth", 60)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)

    kpis = {}
    for name, sql in load_queries(SQL_PATH).items():
        kpis[name] = pd.read_sql(sql, con)
        show(f"KPI: {name}", kpis[name])

    gates = Gates()
    run_gates(con, gates)

    cols = ("player, season_label, clubs_played, mp, min, gls, big5_minutes AS tm_min, big5_goals AS tm_gls,"
            " match_tier AS tier, age_june30 AS age, ROUND(mv_entry_eur / 1e6, 1) AS mv_entry, mv_entry_date,"
            " ROUND(target_mv_plus1y_eur / 1e6, 1) AS mv_1y, ucl_minutes AS ucl, primary_lineup_position AS pos,"
            " position_counts_json AS starts_by_position")
    spots = []
    for uid, seasons in SPOT_CHECKS:
        marks = ",".join(map(str, seasons))
        d = pd.read_sql(f"SELECT {cols} FROM player_season_master WHERE fbref_player_uid = ?"
                        f" AND season_start IN ({marks}) ORDER BY season_start", con, params=[uid])
        ok = (len(d) == len(seasons) and d[["tm_min", "mv_entry", "pos"]].notna().all().all()
              and (d["min"] - d["tm_min"]).abs().max() <= 60 and (d["gls"] - d["tm_gls"]).abs().max() <= 1)
        gates.add(f"spot check {uid}", ok, f"{len(d)} seasons", "joined, valued, minutes within 60, goals within 1")
        spots.append(d)
    spots = pd.concat(spots, ignore_index=True)
    show("SPOT CHECKS (market values in EUR m)", spots.drop(columns="starts_by_position"))
    show("SPOT CHECKS: starts by position (all competitions)",
         spots[["player", "season_label", "starts_by_position"]].assign(
             starts_by_position=spots["starts_by_position"].str.slice(0, 150)))

    audit = pd.read_csv(AUDIT_CSV)
    show("AUDIT FILE ROWS", audit["audit_type"].value_counts().rename_axis("audit_type").reset_index(name="rows"))
    keep = ["audit_type", "player", "season_label", "clubs_played", "born", "min", "tm_player_name", "big5_minutes",
            "best_rejected_tm_name", "name_sim"]
    top = audit[audit["audit_type"].ne("unmatched_under_900")]
    show("REGULARS NEEDING ATTENTION (unmatched, no TM minutes, or gap > 250)", top[keep])
    show("LARGEST UNMATCHED UNDER 900 MINUTES", audit[audit["audit_type"].eq("unmatched_under_900")][keep].head(15))

    size_mb = round(DB_PATH.stat().st_size / 1e6, 1)
    tables = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for (t,) in
              con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'").fetchall()}
    build_log = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM build_log")}
    con.close()

    print(f"\n=== DATABASE === {DB_PATH.relative_to(ROOT)}: {size_mb} MB")
    for t, n in tables.items():
        print(f"  {t:<24}{n:>10,}")
    print("\n=== GATES ===")
    for r in gates.rows:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['gate']}: {r['value']}  (expected {r['expected']})")
    failed = [r["gate"] for r in gates.rows if not r["passed"]]
    print(f"\n{len(gates.rows) - len(failed)}/{len(gates.rows)} gates passed" + (f"; FAILED: {failed}" if failed else ""))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "all_passed": not failed, "gates": gates.rows, "database_mb": size_mb, "table_rows": tables,
        "kpis": {k: json.loads(v.to_json(orient="records")) for k, v in kpis.items()},
        "spot_checks": json.loads(spots.to_json(orient="records")), "build_log": build_log,
    }, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"Report: {REPORT.relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
