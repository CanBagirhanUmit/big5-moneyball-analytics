"""Acceptance gate for the Streamlit workbench.

Run:  python -m src.check_app      (under a minute; exit code 1 if any gate fails)

The bundle in outputs/app_data/ is compared cell by cell with football.db, and the app is run in a copy without any database. Rules are recomputed from the tables or
tested on invented cases, and the real app.py is run headless through all four tabs. The database file and every table in it must be the same as before Session 4.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import backtest_and_audit as bt
from src import build_app_data as app_data
from src import player_history as ph
from src import role_recipes as rr
from src import valuation_and_age_curves as va
from src.check_gk_and_oop import DB, fingerprint
from src.check_roles import Gates, show
from src.workbench import data, logic

KEY, REG, NOW = va.KEY, va.REGULAR_MIN, data.SEASONS[0]
POOL = {"out": "Outfield", "gk": "Goalkeepers"}
FAMOUS = {"Florian Wirtz": "out", "Alessandro Bastoni": "out", "Pedri": "out", "Mohamed Salah": "out", "Erling Haaland": "out", "David Raya": "gk"}


HEAVY = ("scipy", "sklearn", "lightgbm", "joblib", "rapidfuzz", "pyreadr")
# Names the bundle gives to columns of the database; every other column keeps its name. First table that has the column wins.
OUT_TABLES = ["player_season_master", "player_ip_roles", "player_oop_profile", "player_tactical_roles", "player_valuation_oof", "player_understat_shots", "player_set_piece_profile",
              "player_season_injuries", "player_career_workload_asof"]
GK_TABLES = ["gk_season_master", "gk_roles", "gk_valuation_oof", "gk_season_injuries"]
OUT_NAMES = {"cluster": "role_name", "cluster_prob": "role_prob", "gap_log": "opportunity_gap_log", "tier": "moneyball_tier"}
GK_NAMES = {"ip_role": "in_possession_role", "oop_role": "out_of_possession_role", "gap_log": "value_gap_log", "tier": "price_position"}
GK_ROLES = ["psxg_pm", "eb_psxg_pm_p90", "eb_save_pct"]        # gk_season_master has them below 900 minutes too; the app uses the gk_roles version
CLUB = ["team_poss_pct", "partial_season", "last_match", "matches_season"]


def file_hash() -> str:
    with open(va.DB_PATH, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# ---------------------------------------------------------------------------
def check_bundle(g: Gates) -> None:
    files = sorted(data.APP_DIR.iterdir())
    size = sum(f.stat().st_size for f in files)
    g.add("byte budget of outputs/app_data", size < 5_000_000 and {f.name for f in files} == {*data.BUNDLE, "manifest.json"}, f"{size:,} bytes in {len(files)} files", "< 5,000,000")
    m = json.loads((data.APP_DIR / "manifest.json").read_text(encoding="utf-8"))
    same = [hashlib.sha256((data.APP_DIR / f).read_bytes()).hexdigest() == x["sha256"] for f, x in m["files"].items()]
    g.add("bundle files match the manifest, built from the present database", all(same) and len(same) == 5 and m["source_sha256"] == file_hash(), f"{sum(same)}/5 files", "all")
    cols = {f"{f.stem}.{c}" for f in files if f.suffix == ".parquet" for c in pd.read_parquet(f).columns}
    bad = sorted(c for c in cols if re.search(r"\.target_mv|snapshot|plus[12]y|_fee|\..*contract", c) and c != "contracts.contract_until")
    g.add("no future price, fee or snapshot column; one contract date in a file of its own", not bad and "contracts.contract_until" in cols, bad or f"0 of {len(cols)} columns", "0")
    late = max(str(pd.read_parquet(data.APP_DIR / f"{f}.parquet")[c].max())[:10] for f, c in (("outfield", "mv_entry_date"), ("goalkeepers", "mv_entry_date"), ("outfield", "last_match"), ("injuries", "from_date")))
    g.add("nothing in the bundle starts after 30 June 2025", late <= "2025-06-30", late, "<= 2025-06-30")
    code = "\n".join(p.read_text(encoding="utf-8") for p in [va.ROOT / "app.py", *sorted((va.ROOT / "src/workbench").glob("*.py"))])
    made = {*rr.FITS, *data.OOP_FITS, *data.OOP_PCTS, *(rr.pct_col(x) for x in rr.METRICS)}
    idle = sorted(c for c in cols if (x := c.split(".")[1]) not in made and not re.search(rf"\b{x}\b", code))
    g.add("every bundled column is used by the app", not idle, idle or "none idle", "none idle")
    touch = re.findall(r"sqlite3|football\.db|write_tables|to_sql|write_text|to_parquet|to_csv", code)
    g.add("the app has no database code and writes no file", not touch, touch or "none", "none")


def differences(mine: pd.Series, source: pd.Series) -> int:
    """Cells that are not exactly equal. Single-precision columns are compared after the same rounding."""
    a, b = mine.reset_index(drop=True), source.reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(a):
        x, y = a.to_numpy(float, na_value=np.nan), pd.to_numeric(b).to_numpy(float, na_value=np.nan)
        y = y.astype("float32").astype(float) if a.dtype == "float32" else y
        return int((~((x == y) | (np.isnan(x) & np.isnan(y)))).sum())
    return int((~(a.eq(b).fillna(False).astype(bool) | (a.isna() & b.isna()))).sum())


def check_parity(g: Gates) -> None:
    """Every cell against its source table, read here without the SQL of the builder."""
    con = sqlite3.connect(DB, uri=True)
    clubs = pd.read_sql("SELECT season_start, league AS primary_league, team AS primary_club, team_poss_pct, partial_season, last_match, matches_season FROM team_season_possession", con)
    cells, blank, bad = 0, 0, []
    for name, tabs, alias, card in (("outfield", OUT_TABLES, OUT_NAMES, app_data.OUT_CARD), ("goalkeepers", GK_TABLES, GK_NAMES, app_data.GK_CARD)):
        d = pd.read_parquet(data.APP_DIR / f"{name}.parquet")
        k = d[KEY]
        src = {t: k.merge(pd.read_sql(f"SELECT * FROM {t}", con), on=KEY, how="left", validate="one_to_one") for t in tabs}
        club = d[["season_start", "primary_league", "primary_club"]].merge(clubs, how="left", validate="many_to_one")
        few = src[tabs[0]]["min"].lt(REG)
        for c in d:
            if name == "goalkeepers" and c in ("macro_pos", "ip_group", "ip_role_fit", "oop_role_fit"):
                if c.endswith("fit"):              # the fit that belongs to the label
                    by, r = {v: x for x, v in data.GK_FITS.items()}, src["gk_roles"]
                    s = pd.Series([np.nan if pd.isna(x) else r.at[i, by[x]] for i, x in enumerate(r[GK_NAMES[c[:-4]]])], dtype=float)
                else:
                    s = pd.Series("GK", d.index)
            elif c in CLUB:
                s = club[c]
            elif c in data.OOP_PCTS:
                s = src["player_oop_profile"][c[4:]]
            elif name == "goalkeepers" and c in GK_ROLES:
                s = src["gk_roles"][c]
            else:
                real = alias.get(c, c)
                s = next(src[t][real] for t in tabs if real in src[t])
            if c in card:
                blank += int((few & s.notna()).sum())
                s = s.mask(few)
            cells += len(d)
            if n := differences(d[c], s):
                bad.append(f"{name}.{c}: {n}")
    g.add("100% parity: every season cell equals football.db", not bad, bad or f"{cells:,} cells, 0 different", "0 different")
    g.add("only dossier columns of players under 900 minutes are left blank", 0 < blank < cells / 3, f"{blank:,} cells", "no dossier opens for them")
    who = pd.concat([pd.read_sql(f"SELECT '{t}' AS kind, season_start, tm_player_id FROM {t} WHERE min >= 900 AND tm_player_id IS NOT NULL", con) for t in ("player_season_master", "gk_season_master")])
    who["tm_player_id"] = who["tm_player_id"].astype(int)
    keepers, last = set(who.loc[who["kind"].eq("gk_season_master"), "tm_player_id"]), set(who.loc[who["season_start"].eq(2024), "tm_player_id"])
    raw = {"injuries": (pd.read_sql("SELECT * FROM tm_injuries_clean WHERE from_date <= '2025-06-30'", con, parse_dates=["from_date", "end_date"]), set(who["tm_player_id"])),
           "gk_minutes": (pd.read_sql("SELECT player_id, season_start, total_official_minutes AS minutes FROM tm_season_workload WHERE season_start <= 2024", con), keepers),
           "contracts": (pd.read_sql("SELECT player_id, substr(snapshot_contract_expiration_date, 1, 10) AS contract_until FROM tm_players WHERE snapshot_contract_expiration_date IS NOT NULL", con), last)}
    con.close()
    wrong = {}
    for f, (s, players) in raw.items():
        d = pd.read_parquet(data.APP_DIR / f"{f}.parquet")
        rows = lambda x: sorted(map(repr, x[[*d]].astype(object).where(x[[*d]].notna(), None).itertuples(index=False, name=None)))
        wrong[f] = len(d) if rows(d) == rows(s[s["player_id"].isin(players)]) else "different"
    g.add("injury spells, goalkeeper minutes and contract dates equal football.db", all(isinstance(x, int) for x in wrong.values()), wrong, "same rows")


def rebuilt() -> list[str]:
    """Names of bundle files that a fresh build would change."""
    t = app_data.tables()
    bad = [k for k, d in t.items() if not pd.read_parquet(data.APP_DIR / f"{k}.parquet").astype(object).where(lambda x: x.notna(), None).equals(d.reset_index(drop=True).astype(object).where(lambda x: x.notna(), None))]
    e = json.loads(json.dumps(bt.plain({"peer_signal": app_data.peer_signal(t["outfield"]), "winter_price_base": app_data.winter_base()})))
    return bad + [k for k in e if e[k] != data.evidence()[k]]


# Runs inside a copy that holds only the app, the bundle and three reports. Pipeline modules and modelling packages cannot be imported, and every opened file is noted.
PROBE = r"""
import json, logging, sys
from importlib.abc import MetaPathFinder
from pathlib import Path
heavy, repo, here, opened = set(sys.argv[1].split(",")), sys.argv[2].lower(), Path.cwd(), set()
class Block(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in heavy or name.startswith("src.") and not name.startswith(("src.workbench", "src.role_recipes")):
            raise ModuleNotFoundError(name)
def watch(event, args):
    if event in ("open", "sqlite3.connect") and args and isinstance(args[0], (str, bytes)):
        p = (args[0] if isinstance(args[0], str) else args[0].decode(errors="replace")).replace("\\", "/").lower()
        if "football" in p or p.startswith(repo) and "/.venv/" not in p:
            opened.add(p)
sys.meta_path.insert(0, Block())
sys.addaudithook(watch)
sys.path.insert(0, str(here))
from streamlit.testing.v1 import AppTest
logging.getLogger("streamlit").setLevel(logging.CRITICAL)
out, runs = [], 0
for pool, season in (("Outfield", 2024), ("Goalkeepers", 2022), ("Outfield", 2017)):
    at = AppTest.from_file(str(here / "app.py"), default_timeout=60)
    for p in "std":
        at.session_state[f"{p}_pool"], at.session_state[f"{p}_season"] = pool, season
    at.run()
    runs += 1
    out += [e.message for e in at.exception] + [e.value for e in at.error] + ([] if len(at.tabs) == 4 and at.tabs[0].dataframe else ["tabs are missing"])
(here / "outputs/app_data/evidence.json").unlink()
at = AppTest.from_file(str(here / "app.py"), default_timeout=60).run()
print(json.dumps({"runs": runs, "problems": out, "opened": sorted(opened), "without_a_file": [e.value for e in at.error], "loaded": sorted(m for m in sys.modules if m.split(".")[0] in heavy or m.startswith("src."))}))
"""


def isolated_run() -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for f in [va.ROOT / "app.py", va.ROOT / "src/role_recipes.py", *(va.ROOT / "src").glob("__init__.py"), *(va.ROOT / "src/workbench").glob("*.py"), va.ROOT / ".streamlit/config.toml", *data.FILES]:
            to = Path(tmp) / f.relative_to(va.ROOT)
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, to)
        (Path(tmp) / "probe.py").write_text(PROBE, encoding="utf-8")
        r = subprocess.run([sys.executable, "-B", "-X", "utf8", "probe.py", ",".join(HEAVY), va.ROOT.as_posix()], cwd=tmp, capture_output=True, text=True, encoding="utf-8", timeout=180)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def check_isolation(g: Gates, x: dict) -> None:
    g.add("the app runs without data/, football.db and the pipeline", not x["problems"], x["problems"][:3] or f"{x['runs']} app runs in a copy, 0 exceptions", "0 exceptions")
    g.add("that copy opened no database and no file of this repository", not x["opened"], x["opened"][:3] or "none", "none")
    heavy = [m for m in x["loaded"] if not m.startswith(("src.workbench", "src.role_recipes"))]
    g.add("no modelling package and no pipeline module is imported", not heavy and len(x["loaded"]) > 5, heavy or f"{len(HEAVY)} packages blocked", "none")
    g.add("a missing bundle file gives a message, not a crash", len(x["without_a_file"]) == 1 and "evidence.json" in x["without_a_file"][0], x["without_a_file"], "names the file")
    need = {re.split(r"[=<>\[]", s)[0].lower() for s in (va.ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines() if s.strip() and not s.startswith("#")}
    g.add("requirements.txt lists the app's packages only", need == {"numpy", "pandas", "plotly", "pyarrow", "streamlit"}, sorted(need), "5 packages")


def check_frames(g: Gates) -> dict:
    con, frames, slow = sqlite3.connect(DB, uri=True), {}, 0.0
    for t in data.SEASONS:
        for kind in ("out", "gk"):
            t0 = time.perf_counter()
            frames[kind, t] = logic.add_value_signal(data.season(kind, t), gk=kind == "gk")
            slow = max(slow, time.perf_counter() - t0)
    n = {k: {t: x for t, x in con.execute(f"SELECT season_start, COUNT(*) FROM {tab} GROUP BY 1")} for k, tab in (("out", "player_season_master"), ("gk", "gk_season_master"))}
    ok = all(len(d) == n[k][t] and d["fbref_player_uid"].is_unique for (k, t), d in frames.items())
    g.add("season frames: every player once, all seasons", ok, f"{sum(map(len, frames.values()))} rows", "19741 + 1634")
    g.add("slowest uncached season load", slow < 3, f"{slow:.2f} s", "< 3 s")
    g.add("team possession present for every row", all(d["team_poss_pct"].notna().all() for d in frames.values()), "100%", "100%")
    p = frames["out", NOW]
    g.add("2024-25 possession is marked as partial, up to February 2025", p["partial_season"].eq(1).all() and p["last_match"].max() < "2025-02-10" and frames["out", NOW - 1]["partial_season"].eq(0).all(), p["last_match"].max(), "partial, < 2025-02-10")

    # Stale prices, recomputed from the dated price list instead of the stored column.
    r = p[p["min"].ge(REG)]
    v = pd.read_sql("SELECT player_id, MAX(date) AS d FROM tm_valuations WHERE date <= '2025-06-30' GROUP BY 1", con, parse_dates=["d"]).set_index("player_id")["d"]
    age = (pd.Timestamp("2025-06-30") - r["tm_player_id"].map(v)).dt.days
    g.add("stale prices of 2024-25 regulars", int(r["stale"].sum()) == 35 and (age.gt(180) & r["mv_entry_eur"].notna()).eq(r["stale"]).all(), f"{int(r['stale'].sum())} flagged, same players from tm_valuations", "35")
    edge = pd.DataFrame({"mv_entry_staleness_days": [180, 181, np.nan]})
    g.add("180 days is current, 181 is stale, no price is neither", logic.is_stale(edge).tolist() == [False, True, False], logic.is_stale(edge).tolist(), "[False, True, False]")
    g.add("a stale price never carries a value signal", all(d.loc[d["stale"] & d["min"].ge(REG), "signal"].eq(logic.OLD_PRICE).all() for (k, _), d in frames.items() if k == "out"), logic.OLD_PRICE, "all")
    g.add("goalkeepers never carry a value signal", all(d["signal"].eq(logic.GK_NONE).all() for (k, _), d in frames.items() if k == "gk"), logic.GK_NONE, "all")
    con.close()
    return frames


def check_roles(g: Gates, d: pd.DataFrame) -> None:
    worst = max(float((logic.custom_fit(d, r["group"], r["weights"]) - d[f"fit_{k}"]).abs().max()) for k, r in rr.ROLES.items())
    same_rows = all(logic.custom_fit(d, r["group"], r["weights"]).notna().eq(d[f"fit_{k}"].notna()).all() for k, r in rr.ROLES.items())
    g.add("slider start values reproduce all 18 stored fits", worst < 1e-9 and same_rows, f"max diff {worst:.0e}", "identical")
    w = rr.ROLES["ball_playing_cb"]["weights"]
    a, b = logic.custom_fit(d, "CB", w), logic.custom_fit(d, "CB", {m: 40 * x for m, x in w.items()})
    g.add("only the ratio of the weights counts", np.allclose(a.dropna(), b.dropna()), "x40", "same fit")
    x = logic.custom_fit(d, "CB", {**{m: 0 for m in w}, "-prgc": 30})
    i = x.notna()
    g.add("one slider left: fit equals that percentile, 'low' is mirrored", np.allclose(x[i], 100 - d.loc[i, rr.pct_col("prgc")]), int(i.sum()), "identity")
    y = logic.custom_fit(d, "CB", {**w, "pass_cmp_pct": 0.9})
    g.add("moving a slider changes the ranking", y.nlargest(20).index.tolist() != a.nlargest(20).index.tolist() and y[i].between(0, 100).all(), f"rank correlation {a.corr(y, method='spearman'):.2f}", "< 1")
    g.add("all sliders at zero: no ranking and no crash", logic.custom_fit(d, "CB", dict.fromkeys(w, 0)).isna().all(), "NaN", "NaN")


def check_twins(g: Gates, frames: dict) -> None:
    ref = {k: logic.self_distances(data.regular_profiles(k)) for k in ("out", "gk")}
    g.add("similarity scale: decreasing, 0 to 100, 50 at the median own distance", all(logic.similarity([0, 1e9], r).tolist() == [100, 0] and abs(logic.similarity([np.median(r)], r)[0] - 50) < 0.5 and (np.diff(logic.similarity(np.linspace(0, 5, 99), r)) <= 0).all()
          for r in ref.values()), {k: len(r) for k, r in ref.items()}, "100, 50, 0")
    bad, n = [], 0
    for name, kind in FAMOUS.items():
        d = frames[kind, NOW]
        r = d[d["player"].eq(name) & d["min"].ge(REG)].iloc[0]
        free = logic.twins(r, d, d, ref[kind], None, fresh_only=False)
        t = logic.twins(r, d, d, ref[kind], 15, cheaper=True, not_older=True, max_mv=3e7)
        s = logic.twins(free.iloc[0], d, d, ref[kind], None, fresh_only=False)
        back = s.loc[s["fbref_player_uid"].eq(r["fbref_player_uid"]), "distance"].iloc[0]
        pool = d[d["min"].ge(REG) & d["ip_group"].eq(r["ip_group"])]
        ok = {"not itself": r["fbref_player_uid"] not in set(free["fbref_player_uid"]), "whole position group": len(free) == len(pool) - 1, "sorted": free["distance"].is_monotonic_increasing and free["distance"].gt(0).all(),
              "symmetric": abs(back - free["distance"].iloc[0]) < 1e-9, "filters": bool(len(t)) and (t["mv_entry_eur"].lt(r["mv_entry_eur"]) & t["mv_entry_eur"].le(3e7) & t["age_june30"].le(r["age_june30"]) & ~logic.is_stale(t)).all(),
              "saving": np.allclose(t["saving_eur"], r["mv_entry_eur"] - t["mv_entry_eur"]), "same players first": free[free["fbref_player_uid"].isin(t["fbref_player_uid"])]["fbref_player_uid"].tolist() == t["fbref_player_uid"].tolist()}
        bad += [f"{name}: {k}" for k, v in ok.items() if not v]
        n += len(ok)
    g.add(f"twins of {', '.join(FAMOUS)}", not bad, bad or f"{n} checks", "all pass")
    # Does the profile recognise a player one year later? Rank of the own next season among all regulars of the position group.
    for kind, low in (("out", 0.40), ("gk", 0.20)):
        p = data.regular_profiles(kind)
        z, m = logic.profile(p), p[KEY + ["ip_group"]].assign(row=np.arange(len(p)))
        j = m.merge(m.assign(season_start=m["season_start"] - 1), on=KEY + ["ip_group"], suffixes=("", "_next"))
        rows = {k: v["row"].to_numpy() for k, v in m.groupby(["season_start", "ip_group"])}
        rank = [(np.linalg.norm(z[q := rows[t + 1, grp]] - z[a], axis=1) < np.linalg.norm(z[b] - z[a])).mean() for t, grp, a, b in zip(j["season_start"], j["ip_group"], j["row"], j["row_next"])]
        hit = float(np.mean(np.array(rank) < 0.05))
        g.add(f"{'outfield' if kind == 'out' else 'goalkeepers'}: own next season among the closest 5%", hit > low, f"{hit:.0%} of {len(j)}", f"> {low:.0%}, chance 5%")


def check_peers(g: Gates, frames: dict) -> None:
    d = frames["out", NOW]
    peers = logic.peer_index(d)
    sizes = {len(p) for p in peers.values()}
    ok = all(i not in p and d.loc[p, "macro_pos"].eq(d.at[i, "macro_pos"]).all() and not d.loc[p, "stale"].any() for i, p in peers.items())
    g.add("five peers of the same position, never the player and never a stale price", sizes == {5} and ok, f"{len(peers)} players", "5 each")
    gap = pd.DataFrame([(d.at[i, "age_june30"] - d.loc[p, "age_june30"].mean(), np.log(d.at[i, "mv_entry_eur"]) - np.log(d.loc[p, "mv_entry_eur"]).mean()) for i, p in peers.items()])
    g.add("peers are balanced in age and price", (gap.abs().median() < [1.0, 0.25]).all(), gap.abs().median().round(2).tolist(), "median gap < 1 year, < 0.25 log")
    # The signal of the app on past seasons: price growth against the same five peers one year later.
    v = app_data.query("SELECT player_id AS pid, date, market_value_eur AS mv FROM tm_valuations WHERE market_value_eur > 0 AND date <= '2025-06-30'", parse_dates=["date"])
    out = []
    for t in bt.SIGNAL:
        x = frames["out", t]
        x = x[x["min"].ge(REG)]
        nxt = bt.value_at(v, x["tm_player_id"], ph.july1(x["season_start"] + 2) - ph.DAY, after=ph.july1(x["season_start"] + 1) - ph.DAY)
        growth = np.log(nxt["mv"] / x["mv_entry_eur"])
        out.append(pd.DataFrame({"signal": x["signal"], "edge": x["peer_edge"], "young": x["age_june30"].lt(23), "tier": x["tier"], "extra": pd.Series({i: growth[i] - growth[p].mean() for i, p in logic.peer_index(frames["out", t]).items()})}))
    p = pd.concat(out, ignore_index=True).dropna(subset=["edge", "extra"])
    m, rho = p.groupby("signal")["extra"].mean(), p["edge"].corr(p["extra"], method="spearman")
    order = [m[k] for k in (logic.UP, logic.LEAN_UP, logic.FLAT, logic.LEAN_DOWN, logic.DOWN)]
    rng = np.random.default_rng(0)
    sham = max(abs(pd.Series(rng.permutation(p["edge"])).corr(p["extra"], method="spearman")) for _ in range(200))
    g.add("value signal on 2020-21 to 2023-24: groups in the right order one year later", all(np.diff(order) < 0) and rho > sham, f"{[round(float(x), 3) for x in order]} log, Spearman {rho:.2f}, shuffled max {sham:.2f}, n = {len(p)}", "decreasing")
    e, up = data.evidence()["peer_signal"], p["signal"].eq(logic.UP)
    mine = [*order, p.loc[up & p["young"], "extra"].mean(), p.loc[p["tier"].eq("Strong Value"), "extra"].mean()]
    theirs = [e["by_signal"][k]["value"] for k in (logic.UP, logic.LEAN_UP, logic.FLAT, logic.LEAN_DOWN, logic.DOWN)] + [e["favoured_up_to_22"]["value"], e["strong_value_against_these_peers"]["value"]]
    n = [e["n"], e["by_signal"][logic.UP]["n"], e["favoured_up_to_22"]["n"]] == [len(p), int(up.sum()), int((up & p["young"]).sum())]
    g.add("evidence.json: peer signal recomputed here", np.allclose(mine, theirs, atol=1e-12) and n, f"favoured {theirs[0]:+.3f} (n = {e['by_signal'][logic.UP]['n']}), up to 22 {theirs[5]:+.3f} (n = {e['favoured_up_to_22']['n']})", "same")


def check_fees(g: Gates) -> None:
    table = data.report("premiums")
    a, b, c = (logic.fee_estimate(2e7, s, table) for s in (logic.FRINGE, logic.INJURED, logic.REGULAR))
    r = logic.premium_row(table, "Fringe / out of favour / injured")
    g.add("fringe and injured: winter discount of the lookup is applied", a["applied"] and b["applied"] and np.isclose(a["winter"] / a["summer"] - 1, r["premium_pct"] / 100) and np.isclose(a["winter"], 2e7 * r["median_ratio_winter"]),
          f"{a['premium_pct']:.0f}% [{a['premium_ci'][0]:.0f}, {a['premium_ci'][1]:.0f}]", "-18% [-30, -5]")
    g.add("healthy regular: +9% is shown, not applied", not c["applied"] and c["winter"] == c["summer"] and c["winter_ci"] is None and round(c["premium_pct"]) == 9, f"{c['premium_pct']:.0f}% [{c['premium_ci'][0]:.0f}, {c['premium_ci'][1]:.0f}], usable: {c['applied']}", "usable: False")
    flipped = copy.deepcopy(table)
    for x in flipped["rows"]:
        x["usable"] = not x["usable"]
    g.add("the `usable` flag alone decides", logic.fee_estimate(2e7, logic.REGULAR, flipped)["applied"] and not logic.fee_estimate(2e7, logic.FRINGE, flipped)["applied"], "flipped flags flip the result", "yes")
    same, new, only = logic.fee_estimate(2e7, logic.FRINGE, table, 2e7), logic.fee_estimate(2e7, logic.FRINGE, table, 1e7), logic.fee_estimate(np.nan, logic.FRINGE, table, 1e7)
    reg = logic.fee_estimate(2e7, logic.REGULAR, table, 3e7)
    g.add("a pre-window price moves the winter figure and never the summer one", same == a and new["summer"] == a["summer"] and np.isclose(new["winter"], a["winter"] / 2) and np.allclose(new["winter_ci"], np.array(a["winter_ci"]) / 2)
          and np.isclose(reg["winter"], 1.5 * c["winter"]) and reg["summer"] == c["summer"], "half the price, half the winter fee", "winter only")
    g.add("a pre-window price is enough when no June price is listed", only["winter"] == new["winter"] and pd.isna(only["summer"]), "winter only", "winter only")
    base = data.evidence()["winter_price_base"]
    x, y = (logic.june_base_error(k, table, base) for k in ("Fringe / out of favour / injured", "Healthy regulars"))
    g.add("June price as winter base: too high for fringe players, too low for regulars", x["error_pct"] > 10 and y["error_pct"] < -10 and round(x["fee_to_june"], 2) == 0.65 and round(y["fee_to_june"], 2) == 1.22,
          f"{x['error_pct']:+.0f}% (n = {x['n']}), {y['error_pct']:+.0f}% (n = {y['n']})", "fee / June price 0.65 and 1.22")
    g.add("unknown status or no price: no estimate", logic.fee_estimate(2e7, logic.UNKNOWN, table) is None and logic.fee_estimate(np.nan, logic.FRINGE, table) is None, "None", "None")
    row = lambda **k: pd.Series({"season_start": 2024, "min": 2000, "matches_season": 38, "injury_data_missing": 0, "tm_player_id": 1.0} | k)
    spell = lambda a, b, kind="medical": pd.DataFrame({"from_date": pd.to_datetime([a]), "end_date": pd.to_datetime([b]), "injury_class": [kind]})
    none = spell("2030-01-01", "2030-01-02")
    cases = [(row(), none, logic.REGULAR), (row(min=1709), none, logic.FRINGE), (row(min=1710), none, logic.REGULAR), (row(), spell("2025-01-01", "2025-03-01"), logic.INJURED), (row(), spell("2025-01-01", "2025-02-28"), logic.REGULAR),
             (row(), spell("2024-08-01", "2025-01-01"), logic.INJURED), (row(), spell("2024-08-01", "2024-12-31"), logic.REGULAR), (row(), spell("2025-06-25", "2025-07-20"), logic.INJURED), (row(), spell("2025-07-01", "2025-12-01"), logic.REGULAR),
             (row(), spell("2025-01-01", "2025-06-01", "illness"), logic.REGULAR), (row(injury_data_missing=1), none, logic.UNKNOWN)]
    got = [logic.playing_status(r, s)[0] for r, s, _ in cases]
    g.add("playing status on invented careers (50%, 60 days, 180 days, nothing after 30 June)", got == [x for *_, x in cases], f"{sum(a == b for a, (*_, b) in zip(got, cases))}/{len(cases)}", "all")


# ---------------------------------------------------------------------------
def words(block) -> str:
    return "\n".join(str(x.value) for kind in ("markdown", "caption", "info", "success", "warning", "subheader", "error") for x in getattr(block, kind))


def new_app(**state):
    from streamlit.testing.v1 import AppTest
    logging.getLogger("streamlit").setLevel(logging.CRITICAL)
    at = AppTest.from_file(str(va.ROOT / "app.py"), default_timeout=120)
    for k, v in state.items():
        at.session_state[k] = v
    return at


def open_player(prefix: str, kind: str, season: int, uid: str, **state) -> tuple:
    """The app with one player open in the twins ("t") or dossier ("d") tab. Returns that tab and the exceptions of the whole page."""
    at = new_app(**{f"{prefix}_pool": POOL[kind], f"{prefix}_season": season, f"{prefix}_player": uid}, **state).run()
    if at.session_state[f"{prefix}_player"] != uid:
        raise AssertionError(f"{uid} was not opened")
    return at.tabs[1 if prefix == "t" else 2], [e.message for e in at.exception]


def sweep(season: int) -> tuple[int, list[str], list[tuple[int, bool]]]:
    """Both pools of one season: the scout, one twin search and three random dossiers. Runs in its own process."""
    failed, contract = [], []
    for kind in ("out", "gk"):
        q = data.season(kind, season)
        uids = q.loc[q["min"].ge(REG) & q["ip_role"].notna(), "fbref_player_uid"].sample(3, random_state=season).tolist()
        for uid in uids:
            tab, errors = open_player("d", kind, season, uid, s_pool=POOL[kind], s_season=season, t_pool=POOL[kind], t_season=season, t_player=uid)
            failed += [f"{kind} {season} {uid}: {e}" for e in errors]
            contract.append((season, "NOT a model input" in words(tab)))
    return len(contract), failed, contract


def check_ui(g: Gates) -> list[dict]:
    t0 = time.perf_counter()
    at = new_app().run()
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    at.run()
    warm = time.perf_counter() - t0
    errors = [e.message for e in at.exception]
    g.add("app.py renders without an exception, four tabs", not errors and len(at.tabs) == 4, errors or [t.label for t in at.tabs], "4 tabs")
    g.add("first and second run", cold < 20 and warm < 2, f"{cold:.1f} s, {warm:.2f} s", "< 20 s, < 2 s")
    smoke = [{"tab": t.label, "metrics": len(t.metric), "tables": len(t.dataframe) + len(t.table), "charts": len(t.get("plotly_chart")), "exceptions": len(t.exception)} for t in at.tabs]
    g.add("every tab has content", all(s["tables"] and not s["exceptions"] for s in smoke) and all(s["charts"] for s in smoke[1:]), "tables and charts", "present")
    page, proof = words(at), words(at.tabs[3])
    g.add("footer: three sources and the non-commercial disclaimer", all(x in page for x in ("FBref", "Transfermarkt", "Understat", "non-commercial", "not affiliated")), "shown", "shown")
    g.add("evidence tab: signal of the app beside the backtest figure, and what beat the model", all(x in proof for x in ("+0.098", "+0.072", "n = 80", "+0.158", "left out of these peers", "9% cheaper", "simple regression", "0.062", "not evaluated")), "all shown", "shown")
    x = data.report("fresh")
    figures = [f"{v['value']:+.3f}" for v in (x["main_test"]["result"]["mean_log"], x["second_test"]["result"], x["main_test"]["by_age_band"]["23-26"]["mean_log"], x["descriptive"]["outfield"]["stratified_difference"])]
    g.add("evidence tab: the fresh 2024-25 test with its weak spots, from a report whose gates passed", all(f in proof for f in figures) and x["main_test"]["verdict"] in proof and x["gates"]["passed"] == x["gates"]["total"], f"{figures}, gates {x['gates']['passed']}/{x['gates']['total']}", "shown")
    runs, failed = 0, []

    def step(label: str) -> None:
        nonlocal runs
        at.run()
        runs += 1
        failed.extend(f"{label}: {e.message}" for e in at.exception)

    scout = lambda: at.tabs[0].dataframe[0].value
    base = scout()
    at.toggle(key="s_fresh").set_value(False)
    step("stale prices shown")
    every = scout()
    marked = every["TM price"].str.startswith("⚠")
    g.add("stale prices are hidden by default and carry a badge when shown", len(every) - len(base) == 35 and marked.sum() == 35 and not base["TM price"].str.startswith("⚠").any() and every.loc[marked, "Value signal"].eq(logic.OLD_PRICE).all(),
          f"{len(base)} -> {len(every)} players, {int(marked.sum())} badges", "+35")
    at.toggle(key="s_fresh").set_value(True)
    at.toggle(key="s_custom").set_value(True)
    step("custom role")
    before = scout()
    note = [x.value for x in at.tabs[0].info]
    g.add("custom role builder names the only position it scores", any("Centre-back" in x and f"{len(base) - len(before):,} other players are hidden" in x for x in note), note, "position and hidden players")
    at.slider(key="s_w_ball_playing_cb_pass_cmp_pct").set_value(100)
    step("custom role, one slider moved")
    after = scout()
    g.add("custom role builder re-ranks live", before["Player"].tolist() != after["Player"].tolist() and np.allclose(before["Custom fit"], before["Template fit"]) and after["Custom fit"].is_monotonic_decreasing, f"{len(after)} centre-backs", "new order")
    at.toggle(key="s_custom").set_value(False)
    at.number_input(key="s_budget").set_value(500.0)
    step("price limit")
    limit = scout()
    at.toggle(key="s_unpriced").set_value(True)
    step("price limit, players without a price shown")
    free = scout()
    lost = int(base["TM price"].eq("no price").sum())
    g.add("a price limit says how many players have no price, and can show them", lost > 0 and len(base) - len(limit) == lost and len(free) == len(base) and f"{lost} players without" in at.toggle(key="s_unpriced").label, f"{len(limit)} -> {len(free)} players", f"+{lost}")
    at.number_input(key="s_budget").set_value(None)
    at.selectbox(key="s_ip_False_None").set_value("fit_inside_forward")
    step("in-possession preset")
    oop = next(x for x in at.selectbox if str(x.key).startswith("s_oop_"))
    oop.set_value("fit_outlet_att")
    step("dual preset")
    x = scout()
    g.add("dual-axis preset filters on both fits", len(x) > 0 and x["Inside Forward fit"].ge(60).all() and x["Outlet (Stays High) fit"].ge(60).all(), f"{len(x)} players", "both >= 60")
    at.multiselect(key="s_cluster").set_value(["Penalty-Box Striker"])
    step("cluster on top")
    g.add("cluster layer narrows the result", 0 < len(scout()) < len(x) and scout()["Cluster"].eq("Penalty-Box Striker").all(), f"{len(x)} -> {len(scout())} players", "one cluster")

    g.add("filters and role layers run", not failed, failed[:3] or f"{runs} app runs, 0 exceptions", "0 exceptions")
    return smoke


def check_players(g: Gates, frames: dict, sweeps: list) -> None:
    texts, failed, runs = {}, [], 0

    def visit(prefix: str, kind: str, uid: str):
        nonlocal runs
        tab, errors = open_player(prefix, kind, NOW, uid)
        runs += 1
        failed.extend(f"{uid}: {e}" for e in errors)
        return tab
    for name, kind in FAMOUS.items():
        d = frames[kind, NOW]
        uid = d.loc[d["player"].eq(name) & d["min"].ge(REG), "fbref_player_uid"].iloc[0]
        twins = visit("t", kind, uid)
        texts[name] = words(visit("d", kind, uid)), len(twins.dataframe[0].value)
    g.add("twins and dossier of the six reference players", all(n in t and k >= 10 for n, (t, k) in texts.items()), {n: k for n, (_, k) in texts.items()}, "10+ twins each")
    g.add("goalkeeper dossier says that the price gap has no value", "Spearman -0.01" in texts["David Raya"][0] and "0.17" in texts["David Raya"][0], "note shown", "shown")
    # Edge cases: every kind of missing or unusual input.
    d, cases, contract = frames["out", NOW], {}, []
    r = d[d["min"].ge(REG) & d["ip_role"].notna()]
    status = lambda q, s: next(u for u, row in zip(q["fbref_player_uid"], (x for _, x in q.iterrows())) if pd.notna(row["tm_player_id"]) and logic.playing_status(row, data.injuries(row["tm_player_id"]))[0] == s)
    fresh = r[~r["stale"] & r["mv_entry_eur"].ge(5e6)]
    cases |= {"stale": r.loc[r["stale"], "fbref_player_uid"].iloc[0], "no price": r.loc[r["mv_entry_eur"].isna(), "fbref_player_uid"].iloc[0], "no injury source": r.loc[r["injury_data_missing"].eq(1) & r["mv_entry_eur"].notna(), "fbref_player_uid"].iloc[0],
              "fringe": status(fresh, logic.FRINGE), "injured": status(fresh, logic.INJURED), "regular": status(fresh, logic.REGULAR), "no injury": r.loc[r["injury_data_missing"].eq(0) & r["tm_player_id"].notna() & ~r["tm_player_id"].isin(data.table("injuries")["player_id"]), "fbref_player_uid"].iloc[0]}
    text = {k: words(visit("d", "out", u)) for k, u in cases.items()}
    g.add("stale price: warning in the dossier", "Stale price." in text["stale"] and "Stale price." not in text["regular"], "warning", "only when stale")
    g.add("fee estimate: discount only for fringe and injured, premium only as a remark", all("discount applied: -18%" in text[k] and "[-30%, -5%]" in text[k] for k in ("fringe", "injured")) and "Suggestive only, not applied" in text["regular"] and "+9%" in text["regular"]
          and "[0%, +30%]" in text["regular"] and "discount applied" not in text["regular"], "-18% / +9% suggestive", "as in the lookup")
    g.add("dossier: the backtest figure never stands alone", all(all(x in t for x in ("+0.098", "+0.072", "+0.158", "did **not** call undervalued", "9% cheaper")) for t in text.values() if "+0.158" in t) and "+0.158" in text["regular"], "both figures and the reason", "shown")
    # The pre-window price in the real page.
    from src.check_app import new_app as app
    at = app(d_pool="Outfield", d_season=NOW, d_player=cases["fringe"]).run()
    box, fee = f"d_mv_{cases['fringe']}_{NOW}", lambda: {m.label: m.value for m in at.tabs[2].metric if "typical fee" in m.label}
    listed, note, was = r.loc[r["fbref_player_uid"].eq(cases["fringe"]), "mv_entry_eur"].iloc[0], words(at.tabs[2]), fee()
    start = at.number_input(key=box).value
    at.number_input(key=box).set_value(start / 2)
    at.run()
    runs += 2
    failed += [e.message for e in at.exception]
    g.add("winter estimator: starts at the June price with a warning, follows the entered price", np.isclose(start * 1e6, listed) and "still holds" in note and "0.65 times the June price" in note and "still holds" not in words(at.tabs[2])
          and fee()["Summer, typical fee"] == was["Summer, typical fee"] and fee()["Winter, typical fee"] != was["Winter, typical fee"], f"{was} -> {fee()}", "winter only")
    g.add("no estimate without a price or an injury record", "No estimate" in text["no price"] and "No estimate" in text["no injury source"], "No estimate", "shown")
    g.add("no burnout flag, but the evidence", all("No burnout flag on purpose" in t and "1.01" in t for t in text.values()), "OR 1.01", "every outfield dossier")
    for job in sweeps:
        n, errors, seen = job.result()
        runs += n
        failed += errors
        contract += seen
    g.add("contract date only on 2024-25 cards, labelled as context", all(shown == (t == NOW) for t, shown in contract), f"{sum(x for _, x in contract)} of {len(contract)} cards", "2024-25 only")
    g.add("every season, both pools and all edge cases run", not failed, failed[:3] or f"{runs} app runs, 0 exceptions", "0 exceptions")


def main() -> int:
    from src.check_app import isolated_run as alone, rebuilt as again, sweep as job                      # AppTest replaces __main__ by the app; worker processes need an importable name
    g, t0, before, me = Gates(), time.time(), file_hash(), sys.modules["__main__"]
    check_bundle(g)
    frames = check_frames(g)                                    # both timings are taken before the other processes start
    smoke = check_ui(g)
    sys.modules["__main__"] = me
    stored = json.loads(bt.HASHES_JSON.read_text(encoding="utf-8"))
    con = sqlite3.connect(DB, uri=True)
    names = [x for (x,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
    con.close()
    with ProcessPoolExecutor(4) as pool:
        sweeps = [pool.submit(job, t) for t in data.SEASONS]
        hashes, apart, fresh = [pool.submit(fingerprint, t) for t in names], pool.submit(alone), pool.submit(again)
        check_parity(g)
        check_roles(g, frames["out", NOW])
        check_twins(g, frames)
        check_peers(g, frames)
        check_fees(g)
        check_players(g, frames, sweeps)
        check_isolation(g, apart.result())
        g.add("a new build gives the same bundle and evidence", not fresh.result(), fresh.result() or "5 tables, 2 checks", "same")
        now = {t: [n, h] for t, n, h in (j.result() for j in hashes)}
    changed = sorted(k for k in set(stored) | set(now) if stored.get(k) != now.get(k))
    g.add("all tables identical to the Session 4 reference (row counts and SHA-256), none added", not changed, changed or f"{len(now)}/{len(stored)} tables", "unchanged")
    g.add("database file byte-identical after the app ran", file_hash() == before, before[:16], "unchanged")
    show("FOUR TABS, FIRST RUN", pd.DataFrame(smoke))
    res = pd.DataFrame(g.rows)
    show("APP GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    print(f"\n{ok}/{len(res)} gates passed in {time.time() - t0:.0f} s")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 130, "display.max_columns", 40)
    sys.exit(main())
