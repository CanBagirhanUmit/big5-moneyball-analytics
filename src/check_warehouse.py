"""Acceptance gate for data/processed/football.db.

Run:  python -m src.check_warehouse      (exit code 1 if any gate fails)
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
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


def check_history(con: sqlite3.Connection, g: Gates) -> None:
    """Injury, workload and set-piece tables, re-derived from the raw files instead of trusting the build."""
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    need = {"tm_injuries_clean", "player_season_injuries", "player_career_workload_asof", "player_set_piece_profile"}
    if not need <= names:
        g.add("history tables present", False, sorted(need - names), "run python -m src.player_history")
        return
    from src import player_history as ph
    from src import valuation_and_age_curves as va
    opened, reads = [], set()
    sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == "open" else None)
    inp = ph.load_inputs(reads)
    ps = inp["ps"]
    ids = set(ps["tm_player_id"].dropna().astype(int))
    perf = ph.rebuild_minutes(ph.load_performances(ids), inp["stints"].dropna(subset=["player_id"])[
        ["player_id", "season_start", "competition_id", "team_id", "true_min", "true_mp"]])
    raw = pd.read_csv(ph.INJURIES_CSV)
    t = {n: pd.read_sql(f"SELECT * FROM {n}", con) for n in need}
    inj, work, sp = (t[n].sort_values(ph.KEY).reset_index(drop=True) for n in ("player_season_injuries", "player_career_workload_asof", "player_set_piece_profile"))
    cols = ph.INJ_METRICS + ph.INJ_RELATIVE

    # A world that ends on each cutoff: later injuries deleted, running ones cut there, games_missed replaced by noise.
    worst, changed, rng = 0.0, 0, np.random.default_rng(0)
    start, end = pd.to_datetime(raw["from_date"]), pd.to_datetime(raw["end_date"])
    for s in range(2017, 2025):
        cut = pd.Timestamp(s + 1, 6, 30)
        past = raw[start <= cut].copy()
        e = end[past.index]
        past["end_date"] = e.where(e < cut, cut).dt.strftime("%Y-%m-%d")
        past["games_missed"] = rng.integers(0, 99, len(past))
        changed += int((past["player_id"].isin(ids) & ~(e <= cut)).sum())
        q = ps["season_start"].eq(s)
        a = ph.injury_tables(past, ps[q].reset_index(drop=True), perf)[1].sort_values(ph.KEY)
        b = inj[inj["season_start"].eq(s)]
        same_gaps = np.array_equal(a[cols].isna().to_numpy(), b[cols].isna().to_numpy())
        worst = max(worst, float(np.nanmax(np.abs(a[cols].to_numpy(float) - b[cols].to_numpy(float)))) if same_gaps else np.inf)
    g.add("injury metrics unchanged when everything after 30 June t+1 is deleted (8 seasons)", worst < 1e-9,
          f"max change {worst:.1e}; {changed} injuries ran past a cutoff", "0")
    # Brute force without the build's code: count distinct calendar days. Players with an open-ended record are left to
    # the test above, because their end date is a rule rather than data.
    med = raw[~raw["injury_reason"].isin(ph.COVID | ph.NON_INJURY | ph.ILLNESS)].assign(a=start, b=end).dropna(subset=["a", "b"])
    spans = {p: [(x.toordinal(), y.toordinal()) for x, y in zip(d["a"], d["b"])] for p, d in med[med["player_id"].isin(ids)].groupby("player_id")}
    open_ids = set(raw.loc[raw["end_date"].isna(), "player_id"])
    rows = inj[inj["injury_data_missing"].eq(0) & ~inj["tm_player_id"].isin(open_ids)]
    off = crossing = 0
    for p, s, stored in zip(rows["tm_player_id"].astype(int), rows["season_start"], rows["inj_days_season"]):
        lo, cut = pd.Timestamp(s, 7, 1).toordinal(), pd.Timestamp(s + 1, 6, 30).toordinal()
        days = {x for a, b in spans.get(p, []) for x in range(max(a, lo), min(b, cut) + 1)}
        off += len(days) != stored
        crossing += any(a <= cut < b for a, b in spans.get(p, []))
    g.add("injury days equal a count of distinct dates up to 30 June", off == 0 and crossing > 0,
          f"{off} of {len(rows)} player-seasons differ, {crossing} with an injury across the cutoff", "0")
    g.add("injury days per season fit into the season", inj["inj_days_season"].max() <= 366, inj["inj_days_season"].max(), "<= 366")
    spells = t["tm_injuries_clean"].sort_values(["player_id", "injury_class", "from_date"])
    prev = spells.groupby(["player_id", "injury_class"])["end_date"].shift()
    g.add("overlapping spells inside a class", not (spells["from_date"] <= prev).any(), int((spells["from_date"] <= prev).sum()), "0")
    held = [f"{n}.{r[1]}" for n in names for r in con.execute(f"PRAGMA table_info({n})") if "games_missed" in r[1]]
    g.add("games_missed stored or used (noise in it changes nothing above)", not held and worst < 1e-9, held or 0, "0")

    known = set(perf["player_id"]) | set(raw["player_id"])
    gone = inj["tm_player_id"].notna() & ~inj["tm_player_id"].isin(known)
    nothing = gone | inj["tm_player_id"].isna()
    ok = (inj.loc[nothing, cols].isna().all().all() and inj["injury_data_missing"].eq(nothing.astype(int)).all()
          and inj.loc[~nothing, cols].notna().all().all() and inj.loc[gone, "tm_player_id"].nunique() == 334)
    g.add("players in neither file: every injury metric NULL and injury_data_missing = 1", ok,
          f"{inj.loc[gone, 'tm_player_id'].nunique()} players, {int(gone.sum())} player-seasons", "334 players, no zeros")
    wcols = [c for c in work if "_min" in c and c != "estimated_minutes_share"] + [c for c in work if c.endswith("_apps_career")]
    g.add("the same players: workload NULL and workload_data_missing = 1", work.loc[nothing, wcols].isna().all().all()
          and work["workload_data_missing"].eq(nothing.astype(int)).all() and work.loc[~nothing, "senior_min_career"].notna().all(), int(nothing.sum()), "all NULL")

    # Calendar-year football: recompute career minutes from the date each season ended.
    done = pd.to_datetime(np.where(perf["calendar_year"].eq(1), perf["season_name"].str[:4] + "-12-31", (perf["season_start"] + 1).astype(str) + "-06-30"))
    worst, held_back = 0.0, 0
    for s in range(2017, 2025):
        cut, q = pd.Timestamp(s + 1, 6, 30), work["season_start"].eq(s) & work["workload_data_missing"].eq(0)
        held_back += int((perf["calendar_year"].eq(1) & perf["season_start"].eq(s + 1) & perf["player_id"].isin(work.loc[q, "tm_player_id"])).sum())
        for tier in ph.TIERS:
            total = perf[(done <= cut) & perf["tier"].eq(tier)].groupby("player_id")["minutes"].sum()
            worst = max(worst, float((work.loc[q, f"{tier}_min_career"] - work.loc[q, "tm_player_id"].map(total).fillna(0)).abs().max()))
    g.add("career minutes use only seasons that ended by 30 June t+1", worst < 1e-6 and held_back > 0,
          f"max diff {worst:.1e}; {held_back} running calendar-year rows held back", "< 1e-6")
    g.add("minutes before 21 never exceed career minutes", all((work[f"pre21_{x}_min"].fillna(0) <= work[f"{x}_min_career"].fillna(0) + 1e-6).all() for x in ph.TIERS), "3 tiers", "all")

    files = {Path(f).name for f in opened if "tm_extended" in f}
    g.add("player_national_performances.csv never opened, no table from it",
          files == {"player_injuries.csv", "player_performances.csv"} and not any("national" in n for n in names), sorted(files), "two other files only")
    bad = sorted(f"{a}.{b}" for a, b in reads if va.is_forbidden(a, b))
    g.add("future targets or snapshots read by the history build", not bad, bad or f"0 of {len(reads)}", "0")

    num = sp.select_dtypes("number").to_numpy(float)
    g.add("NaN/inf in player_set_piece_profile", len(sp) == len(ps) and np.isfinite(num).all(), int((~np.isfinite(num)).sum()), "0")
    share = sp["dead_ball_sca_share"]
    g.add("dead_ball_sca_share between 0 and 1", share.between(0, 1).all(), f"{share.min():.3f}-{share.max():.3f}", "0-1")
    m = pd.read_sql("SELECT fbref_player_uid, season_start, sca, corners, fk_shots, sca_pass_dead FROM player_season_master", con).merge(sp, on=ph.KEY, suffixes=("_m", ""))
    err = max((m["sca_m"].fillna(0) - m["open_play_sca"] - m["sca_dead"]).abs().max(), (m["sca_pass_dead"].fillna(0) - m["sca_dead"]).abs().max(),
              (m["corners"].fillna(0) - m["ck"]).abs().max(), (m["fk_shots_m"].fillna(0) - m["fk_shots"]).abs().max())
    g.add("open play + dead ball = the master table's shot-creating actions", err == 0, err, "0")


def check_understat(con: sqlite3.Connection, g: Gates) -> None:
    """Understat shot layer, recounted from the .rds files without the build's own filters."""
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if not {"fbref_understat_bridge", "player_understat_shots"} <= names:
        g.add("Understat tables present", False, "missing", "run python -m src.understat_shots")
        return
    from src import understat_shots as us
    from src import valuation_and_age_curves as va
    reads: set = set()
    raw, inp = us.read_raw(), us.load_inputs(reads)
    t = pd.read_sql("SELECT * FROM player_understat_shots", con)
    bridge = pd.read_sql("SELECT * FROM fbref_understat_bridge", con)
    kept = pd.read_parquet(us.SHOTS_PARQUET, columns=["id", "season_start", "date"])

    # --- time window
    seasons = sorted(int(x) for x in t["season_start"].unique())
    g.add("Understat: only seasons 2017-18 to 2024-25", seasons == list(range(2017, 2025)) and set(kept["season_start"]) == set(seasons), seasons, "2017..2024")
    new = set(raw.loc[raw["season"].gt(2024) | raw["date"].gt("2025-06-30 99"), "id"].astype(int))
    n = len(new & set(kept["id"]))
    g.add("Understat: 2025-26 shots kept", n == 0 and len(new) > 0, f"{n} of {len(new):,} in the files", "0")
    n = int((kept["date"] > (kept["season_start"] + 1).astype(str) + "-06-30").sum())
    late = raw[raw["season"].eq(2019) & raw["date"].ge("2020-07-01")]
    g.add("Understat: shots after 30 June t+1", n == 0 and late["match_id"].nunique() == 221, f"{n} kept; {len(late):,} shots of {late['match_id'].nunique()} COVID matches left out", "0")
    # Recount every stored total with plain dictionaries from the raw rows inside the window.
    ids = {int(p): u for p, u in zip(bridge["player_id"], bridge["fbref_player_uid"])}
    metrics = ["shots", "goals", "npxg", "open_play_xg", "corner_xg", "set_piece_xg", "direct_fk_xg", "headed_shots", "headed_goals", "headed_xg"]
    q = raw[raw["season"].between(2017, 2024) & raw["result"].ne("OwnGoal") & raw["player_id"].isin(ids)]
    count: dict[tuple, list[float]] = {}
    for p, s, day, where, how, res, xg in zip(q["player_id"], q["season"], q["date"], q["situation"], q["shotType"], q["result"], q["xG"]):
        if day[:10] > f"{int(s) + 1}-06-30":
            continue
        head, goal = how == "Head", res == "Goal"
        c = count.setdefault((ids[int(p)], int(s)), [0.0] * len(metrics))
        for i, v in enumerate((1, goal, xg * (where != "Penalty"), xg * (where == "OpenPlay"), xg * (where == "FromCorner"),
                               xg * (where in ("FromCorner", "SetPiece")), xg * (where == "DirectFreekick"), head, head and goal, xg * head)):
            c[i] += v
    ok = t["understat_data_missing"].eq(0)
    stored = t.loc[ok, [f"us_{m}" for m in metrics]].to_numpy(float)
    fresh = np.array([count.pop(k, [0.0] * len(metrics)) for k in zip(t.loc[ok, "fbref_player_uid"], t.loc[ok, "season_start"])])
    err = float(np.abs(stored - fresh).max())
    g.add("Understat: stored totals equal a recount of the raw shots", err < 1e-6, f"max diff {err:.1e}", "0")
    g.add("Understat: shots of linked players outside their FBref seasons", len(count) == 0, f"{len(count)} player-seasons", "0")

    # --- identity and coverage
    m = t.merge(pd.read_sql("SELECT fbref_player_uid, season_start, tm_player_id, min AS m_min, sh, gls, pkatt FROM player_season_master", con),
                on=["fbref_player_uid", "season_start"], how="outer", indicator=True)
    g.add("Understat: one row per player-season of the master table", len(t) == len(m) and m["_merge"].eq("both").all(), len(t), "equal")
    dup = int(bridge["player_id"].duplicated().sum() + bridge["fbref_player_uid"].duplicated().sum())
    g.add("Understat: links are one-to-one", dup == 0, dup, "0")
    ok, reg, shot = m["understat_data_missing"].eq(0), m["m_min"].ge(900), m["sh"].gt(0)
    linked = m["understat_player_id"].notna()
    rate = lambda q: 100 * linked[q].mean()
    by = {s: rate(reg & shot & m["season_start"].eq(s)) for s in seasons}
    g.add("Understat: linked player-seasons with FBref shots, all", rate(shot) >= MIN_MATCH_RATE, round(rate(shot), 2), ">= 95.0")
    g.add("Understat: linked player-seasons with FBref shots, regulars, worst season", min(by.values()) >= MIN_MATCH_RATE, round(min(by.values()), 2), ">= 95.0")
    # Shot totals decided the links outside tier 1 only as confirmation, so agreement per season is a check on wrong links.
    full = m["season_start"].ne(2019) & linked & reg
    d_sh, d_g = (m["us_np_shots"] - m["sh"]).abs()[full], (m["us_goals"] - m["gls"]).abs()[full]
    d_pk = (m["us_pen_shots"] - m["pkatt"]).abs()[full]
    g.add("Understat: regulars' shots within 3 of FBref, goals within 1, penalties within 1 (2019-20 left out)",
          min(d_sh.le(3).mean(), d_g.le(1).mean(), d_pk.le(1).mean()) >= 0.99, f"{d_sh.le(3).mean():.2%}, {d_g.le(1).mean():.2%}, {d_pk.le(1).mean():.2%}", ">= 99%")

    # --- values
    cols = [c for c in t if c.startswith("us_") and not c.startswith("us_minutes")]
    M = t[cols].to_numpy(float)
    gone = t["understat_data_missing"].eq(1).to_numpy()
    g.add("Understat: NaN or inf on covered rows", np.isfinite(M[~gone]).all() and (M[~gone] >= -1e-9).all(), int((~np.isfinite(M[~gone])).sum()), "0")
    g.add("Understat: every metric NULL on unmatched rows", np.isnan(M[gone]).all() and gone.any(), f"{gone.sum()} rows, {int((~np.isnan(M[gone])).sum())} values", "0 values")
    want = ~linked & ~m["sh"].eq(0)
    zero = m["understat_status"].isin(["matched_zero", "zero_shot_player"])
    g.add("Understat: missing means FBref shots and no link; a real zero has no Understat shot", (m["understat_data_missing"].eq(1) == want).all()
          and m.loc[zero, "us_shots"].eq(0).all() and m.loc[m["understat_status"].eq("zero_shot_player"), "sh"].eq(0).all(), m["understat_status"].value_counts().to_dict(), "consistent")
    x = t[~gone]
    lo, hi = x[us.SHARES].min().min(), x[us.SHARES].max().max()
    g.add("Understat: shares between 0 and 1, corner <= set piece", lo >= 0 and hi <= 1 and (x["us_corner_xg_share"] <= x["us_set_piece_xg_share"] + 1e-9).all(), f"{lo:.3f}-{hi:.3f}", "0-1")
    one = x[x["us_np_shots"].eq(1) & x["min"].lt(900)]
    raw_one = one["us_set_piece_xg"] / one["us_npxg"]
    top = float(one.loc[raw_one.eq(1) & one["macro_pos"].isin(["CF", "AM_W"]), "us_set_piece_xg_share"].max())
    g.add("Understat: an attacker with one shot, from a set piece, has no extreme share", top < 0.5, round(top, 3), "< 0.5 (raw share is 1)")
    gap = (x["us_open_play_xg"] + x["us_set_piece_xg"] + x["us_direct_fk_xg"] - x["us_npxg"]).abs().max()
    g.add("Understat: open play + set piece + direct free kick = npxG", gap < 1e-6, f"{gap:.1e}", "0")
    n90 = x["us_minutes"].clip(lower=1) / 90
    gap = max(float((x[f"us_{r}_p90"] - x[f"us_{r}"] / n90).abs().max()) for r in us.RATES)
    same = (x["us_minutes"] + x["us_minutes_after_cutoff"]).eq(x["min"]) & (x["us_minutes_after_cutoff"].eq(0) | x["season_start"].eq(2019))
    g.add("Understat: per-90 rates use master minutes, less those after 30 June 2020", gap < 1e-9 and same.all(), f"max diff {gap:.1e}, {int((~same).sum())} rows", "0")
    pct = x[[f"{c}_lg_pos_pct" for c in us.PCT]]
    g.add("Understat: percentiles between 0 and 100", pct.ge(0).all().all() and pct.le(100).all().all(), f"{pct.min().min():.0f}-{pct.max().max():.0f}", "0-100")
    bad = sorted(f"{a}.{b}" for a, b in reads if va.is_forbidden(a, b))
    bad += [f"{t_}.{r[1]}" for t_ in ("fbref_understat_bridge", "player_understat_shots") for r in con.execute(f"PRAGMA table_info({t_})")
            if r[1].startswith(("target_mv", "snapshot_"))]
    g.add("Understat: future targets or snapshots read or stored", not bad, bad or f"0 of {len(reads)}", "0")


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
    check_history(con, gates)
    check_understat(con, gates)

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
