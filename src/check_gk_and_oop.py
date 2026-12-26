"""Acceptance gate for the goalkeeper, in-possession and out-of-possession tables.

Run:  python -m src.check_gk_and_oop      (~45 s; exit code 1 if any gate fails)

Tables are rebuilt from the sources and compared, with every SQL column and every raw file that is opened on record. Existing outfield tables
are compared with a content hash taken before this layer was first written. After a deliberate rebuild of Sessions 1-4, store a new
reference with --rebaseline.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import gk_pipeline as gk
from src import gk_valuation as gv
from src import ip_roles as ip
from src import player_history as ph
from src import team_possession_oop as tp
from src import valuation_and_age_curves as va
from src.check_roles import Gates, show

KEY, REG = va.KEY, va.REGULAR_MIN
NEW = ["gk_season_master", "gk_season_injuries", "gk_roles", "gk_valuation_oof", "team_season_possession", "player_oop_profile", "player_ip_roles"]
MODULES = ["gk_pipeline", "gk_valuation", "team_possession_oop", "ip_roles", "role_recipes"]
CAUSAL = 2022
DB = f"file:{va.DB_PATH.as_posix()}?mode=ro"
REFERENCE = va.REPORT_DIR / "outfield_table_hashes.json"


def fingerprint(table: str) -> tuple[str, int, str]:
    con, h, n = sqlite3.connect(DB, uri=True), hashlib.sha256(), 0
    for r in con.execute(f'SELECT * FROM "{table}"'):
        h.update(repr(r).encode())
        n += 1
    con.close()
    return table, n, h.hexdigest()


def outfield_hashes() -> dict[str, list]:
    from joblib import Parallel, delayed
    con = sqlite3.connect(DB, uri=True)
    names = [x for (x,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'") if x not in NEW]
    con.close()
    return {t: [n, h] for t, n, h in Parallel(6)(delayed(fingerprint)(t) for t in sorted(names))}


def same(a: pd.DataFrame, b: pd.DataFrame, tol: float = 1e-9) -> tuple[bool, str]:
    """Same rows, same columns, same missing cells, same values."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False, "shape or columns differ"
    worst, bad = 0.0, []
    for c in a:
        x, y = a[c].reset_index(drop=True), b[c].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            x, y = x.to_numpy(float, na_value=np.nan), y.to_numpy(float, na_value=np.nan)
            d = np.nanmax(np.abs(x - y) / np.maximum(1, np.abs(y)), initial=0.0)
            worst = max(worst, float(d))
            if (np.isnan(x) != np.isnan(y)).any() or d > tol:
                bad.append(c)
        elif not (x.astype(object).where(x.notna(), None) == y.astype(object).where(y.notna(), None)).where(x.notna() | y.notna(), True).all():
            bad.append(c)
    return not bad, bad or f"max diff {worst:.0e}"


# ---------------------------------------------------------------------------
class FileLog:
    """Records every raw file pandas or pyreadr opens while the tables are rebuilt, and the columns that come back."""

    def __enter__(self):
        import pyreadr
        self.seen, self.csv, self.rds, self.lib = {}, pd.read_csv, pyreadr.read_r, pyreadr

        def csv(path, *a, **k):
            out = self.csv(path, *a, **k)
            if isinstance(out, pd.DataFrame):
                self.seen.setdefault(str(path).replace("\\", "/").split("/raw/")[-1], set()).update(out.columns)
            else:
                self.seen.setdefault(str(path).replace("\\", "/").split("/raw/")[-1], set()).update(k.get("usecols") or [])
            return out

        def rds(path, *a, **k):
            self.seen.setdefault(str(path).replace("\\", "/").split("/raw/")[-1], set())
            return self.rds(path, *a, **k)
        pd.read_csv, pyreadr.read_r = csv, rds
        return self

    def __exit__(self, *_):
        pd.read_csv, self.lib.read_r = self.csv, self.rds


def check_leakage(g: Gates, reads: set, files: dict[str, set]) -> None:
    bad = sorted(f"{a}.{b}" for a, b in reads if b and (va.is_forbidden(a, b) or b.startswith(("target_mv", "snapshot_"))))
    g.add("target_mv_*, snapshot_*, fee or contract columns read by SQL", not bad, bad or f"0 of {len(reads)}", "0")
    g.add("player_national_performances.csv opened", not any("national" in f for f in files), sorted(files), "never")
    price = sorted(f"{f}: {c}" for f, cs in files.items() for c in cs if "market_value" in str(c) or "contract" in str(c))
    g.add("price or contract columns taken from raw files", not price, price or 0, "0")
    hits = []
    for m in MODULES:
        for n in ast.walk(ast.parse((va.ROOT / f"src/{m}.py").read_text(encoding="utf-8"))):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and any(x in n.value for x in ("target_mv", "snapshot_", "national_performances", "transfer_fee")):
                hits.append(f"{m}: {n.value[:60]}")
    g.add("forbidden names in the source (AST)", not hits, hits or f"0 in {len(MODULES)} modules", "0")
    leak = [f for f in gv.FULL if "entry" in f or f == "y"]
    g.add("the price being predicted is not a feature", not leak and "mv_prev_missing" in gv.FULL, leak or f"0 of {len(gv.FULL)}", "0")


def check_time(g: Gates, t: dict[str, pd.DataFrame], r: pd.DataFrame) -> None:
    last = {k: int(x["season_start"].max()) for k, x in t.items()}
    first = min(int(x["season_start"].min()) for x in t.values())
    g.add("no 2025-26 row in any new table", max(last.values()) == 2024 and first == 2017, last, "2017-2024")
    p, m = t["team_season_possession"], t["gk_season_master"]
    late = p["last_match"] > (p["season_start"] + 1).astype(str) + "-06-30"
    g.add("team possession uses no match after 30 June t+1", not late.any(), p["last_match"].max(), "0 late")
    for c, off in (("mv_entry", 1), ("mv_prev", 0)):
        q = m[m[f"{c}_date"].notna()]
        ok = (q[f"{c}_date"] <= (q["season_start"] + off).astype(str) + "-06-30").all()
        g.add(f"{c} dated on or before 30 June {'t+1' if off else 't'}", ok, q[f"{c}_date"].max(), "0 late")
    # Independent source for the 2019-20 cut: Transfermarkt minutes by match date.
    a = pd.read_csv(gk.APPEARANCES_CSV, usecols=["player_id", "date", "competition_id", "minutes_played"])
    a = a[a["competition_id"].isin(va.BIG5) & a["date"].between("2019-08-01", "2020-08-31") & a["player_id"].isin(m["tm_player_id"])]
    s = a.assign(early=a["minutes_played"].where(a["date"] <= gk.COVID_CUT, 0)).groupby("player_id")[["early", "minutes_played"]].sum()
    q = m[m["season_start"].eq(gk.COVID) & m["min"].ge(REG)].merge(s, left_on="tm_player_id", right_index=True)
    q = q[(q["minutes_played"] - q["min"]).abs().le(30)]                          # Transfermarkt has the whole season
    d = (q["gk_min"] - q["early"]).abs()
    g.add("2019-20 keeper minutes to 30 June agree with Transfermarkt match dates", len(q) > 90 and d.le(30).mean() > 0.95, f"{d.le(30).mean():.1%} of {len(q)} within 30 min, worst {d.max():.0f}", "> 95%")
    c = m[m["season_start"].eq(gk.COVID) & m["min_after_cutoff"].gt(0) & m["min"].ge(REG)]
    full = r[r["season_start"].eq(gk.COVID)].groupby("fbref_player_uid")[["sota", "gk_min"]].sum()
    f = c.merge(full, left_on="fbref_player_uid", right_index=True, suffixes=("", "_full"))
    ratio = float((f["sota"].sum() / f["gk_min"].sum()) / (f["sota_full"].sum() / f["gk_min_full"].sum()))
    g.add("2019-20 shots faced per 90 not depressed by the cut", 0.95 < ratio < 1.05, f"{ratio:.3f} x full season", "0.95-1.05")


def check_goalkeepers(g: Gates, t: dict[str, pd.DataFrame], m2: pd.DataFrame) -> None:
    m, roles = t["gk_season_master"], t["gk_roles"]
    reg = m[m["min"].ge(REG)]
    g.add("one row per goalkeeper-season", not m.duplicated(KEY).any() and not t["gk_season_injuries"].duplicated(KEY).any() and len(t["gk_season_injuries"]) == len(m), len(m), "unique")
    g.add("900+ minute seasons", len(reg) == 956 and len(roles) == 956, len(reg), "956")
    link, stats = reg["tm_player_id"].notna().mean(), reg["gk_stats_missing"].eq(0).mean()
    g.add("regulars linked to Transfermarkt / with keeper stats", link >= 0.99 and stats >= 0.99, f"{link:.1%} / {stats:.1%}", ">= 99%")
    g.add("all goalkeepers linked / with keeper stats", m["tm_player_id"].notna().mean() >= 0.98 and m["gk_stats_missing"].eq(0).mean() >= 0.98,
          f"{m['tm_player_id'].notna().mean():.1%} / {m['gk_stats_missing'].eq(0).mean():.1%}", ">= 98%")
    clash = m[m["tm_player_id"].notna()].groupby("tm_player_id")["fbref_player_uid"].nunique().max()
    g.add("no Transfermarkt player on two goalkeepers", clash == 1, int(clash), "1")
    ok, why = same(m2, m, 1e-9)
    g.add("gk_season_master reproduces from the sources", ok, why, "identical")
    cols = [c for c in m if c.startswith(("eb_", "w_")) or c.endswith("_lg_pct")]
    bad = int((~np.isfinite(m[cols].to_numpy(float))).sum())
    g.add("NaN/inf in EB metrics and league percentiles", bad == 0, f"{bad} in {len(cols)} columns", "0")
    pct = m[[c for c in m if c.endswith("_lg_pct")]]
    g.add("league percentiles within 0-100", pct.min().min() >= 0 and pct.max().max() <= 100, f"{pct.min().min():.0f}-{pct.max().max():.0f}", "0-100")
    q = m[m["og"].notna() & m["psxg"].notna()]
    g.add("PSxG+/- = PSxG - (GA - own goals)", np.allclose(q["psxg_pm"], q["psxg"] - q["ga"] + q["og"]), len(q), "identity")
    num = roles.select_dtypes("number")
    s = roles[[*gk.RECIPES, "balanced_fit", "shot_stopping_pct", "shot_stopping_lg_pct"]]
    g.add("role table: NaN/inf", np.isfinite(num.to_numpy(float)).all(), int((~np.isfinite(num.to_numpy(float))).sum()), "0")
    g.add("role fits and shot-stopping percentile within 0-100", s.min().min() >= 0 and s.max().max() <= 100, f"{s.min().min():.1f}-{s.max().max():.1f}", "0-100")
    g.add("role recipes sum to 1", all(abs(sum(r.values()) - 1) < 1e-9 for r in [*gk.RECIPES.values(), gk.SHOT_STOPPING, *tp.RECIPES.values()]), "all", "1.0")
    raw = m[KEY + ["passes_launch_pct", "short_med_att_p90", "opa_p90", "avg_dist"]].merge(roles[KEY + ["in_possession_role", "out_of_possession_role"]], on=KEY)
    a, b = raw.groupby("in_possession_role")[["passes_launch_pct", "short_med_att_p90"]].mean(), raw.groupby("out_of_possession_role")[["opa_p90", "avg_dist"]].mean()
    names = ["Ball-Playing GK", "Goalkeeper (Balanced)", "No-Nonsense GK"]
    g.add("in-possession labels ordered on raw launch share and short passing", set(a.index) == set(names) and a.loc[names, "passes_launch_pct"].is_monotonic_increasing
          and a.loc[names, "short_med_att_p90"].is_monotonic_decreasing, a.loc[names].round(2).to_dict("list"), "launch rises, short falls")
    g.add("sweepers really sweep more and further out", (b.loc["Sweeper Keeper"] > b.loc["Line-Holding Keeper"]).all(), b.round(2).to_dict("index"), "both higher")
    past = m2[m2["season_start"].le(CAUSAL)]
    base = [c for c in past if not c.startswith(("eb_", "w_")) and not c.endswith("_lg_pct") and c not in {*gk.PROPS, *gk.RATES, *gk.MEANS, "short_med_att", "short_med_cmp", "psxg_pm", "gk_actions", "goal_kicks_avg_len"}]
    x = past[base].reset_index(drop=True)
    x["dist_min"], x["dist_w"] = x["gk_min"].where(past["avg_dist"].notna().to_numpy(), 0), (past["avg_dist"] * past["gk_min"]).fillna(0).to_numpy()
    e = gk.add_metrics(x, gk_variance(CAUSAL))
    diff = float(np.abs(e[[c for c in cols if c in e and "avg_dist" not in c]].to_numpy() - past[[c for c in cols if c in e and "avg_dist" not in c]].to_numpy()).max())
    g.add(f"EB metrics to {CAUSAL} unchanged when later seasons are deleted", diff < 1e-9, f"{diff:.0e}", "0")


def gk_variance(last: int) -> dict:
    """Match variance from files without any match after season `last`."""
    m = {x: (q := gk.keeper_matches(x))[q["Season_End_Year"].le(last + 1)] for x in ("ENG", "ESP", "GER")}
    return gk.match_variance(m)


def check_injuries(g: Gates, t: dict[str, pd.DataFrame]) -> None:
    m, s = t["gk_season_master"], t["gk_season_injuries"]
    perf, raw = ph.load_performances(set(m["tm_player_id"].dropna().astype(int))), pd.read_csv(ph.INJURIES_CSV)
    ok, why = same(ph.injury_tables(raw, m, perf)[1].sort_values(KEY).reset_index(drop=True), s)
    g.add("gk_season_injuries reproduces from the raw file", ok, why, "identical")
    seen = raw[pd.to_datetime(raw["from_date"]) <= f"{CAUSAL + 1}-06-30"].copy()
    seen["end_date"] = pd.to_datetime(seen["end_date"]).clip(upper=pd.Timestamp(f"{CAUSAL + 1}-12-31")).dt.strftime("%Y-%m-%d")
    a = ph.injury_tables(seen, m, perf)[1]
    q = [c for c in ph.INJ_METRICS]
    j = a[a["season_start"].le(CAUSAL)].merge(s, on=KEY, suffixes=("", "_s"))
    known = j["injury_data_missing"].eq(0) & j["injury_data_missing_s"].eq(0)
    d = float(np.abs(j.loc[known, q].to_numpy(float) - j.loc[known, [f"{c}_s" for c in q]].to_numpy(float)).max())
    g.add(f"injury values to {CAUSAL} unchanged when later injuries are deleted", d == 0, f"{d:.0f}", "0")
    miss = s["injury_data_missing"].eq(1)
    g.add("players not on file are NULL, never zero", s.loc[miss, q].isna().all().all() and s.loc[~miss, q].notna().all().all(), f"{int(miss.sum())} rows NULL", "NULL")
    g.add("no season has more than 366 injury days", s["inj_days_season"].max() <= 366, int(s["inj_days_season"].max()), "<= 366")


def check_valuation(g: Gates, t: dict[str, pd.DataFrame], reads: set, audit: dict) -> None:
    v, m, a = t["gk_valuation_oof"], t["gk_season_master"], audit["gk_valuation"]
    reg = m[m["min"].ge(REG) & m["season_start"].ge(2020)]
    g.add("one forward valuation per regular, 2020-21 to 2024-25", len(v) == len(reg) and v["prediction_type"].eq("forward_oof").all() and set(v["season_start"]) == set(va.FORWARD), len(v), str(len(reg)))
    q = ["fair_value_low_eur", "fair_value_mid_eur", "fair_value_high_eur"]
    g.add("fair values finite, positive and ordered", np.isfinite(v[q]).all().all() and (v[q] > 0).all().all() and (v[q[0]] <= v[q[1]]).all() and (v[q[1]] <= v[q[2]]).all(), "low <= mid <= high", "all rows")
    b = {x["model"]: x for x in a["benchmark"]}
    three = {k: b[k]["rmse_log"] for k in ("Baseline", "Ridge", "LightGBM")}
    g.add("stored model has the lowest forward RMSE", v["model"].eq(min(three, key=three.get)).all(), {k: round(x, 3) for k, x in three.items()}, "winner stored")
    y = np.log(v["mv_entry_eur"])
    ok = y.notna()
    rmse, cov = float(np.sqrt(((v["fair_value_log_p50"] - y)[ok] ** 2).mean())), float((y.ge(v["fair_value_log_p20"]) & y.le(v["fair_value_log_p80"]))[ok].mean())
    g.add("stored rows give the reported RMSE and coverage", abs(rmse - b[a["winner"]]["rmse_log"]) < 1e-9 and abs(cov - b[a["winner"]]["coverage"]) < 1e-9, f"{rmse:.3f}, {cov:.1%}", "same")
    c = a["rmse_differences"][f"{a['winner']} minus Baseline"]
    g.add("stored model beats the baseline (95% interval)", c["ci_high"] < 0, f"{c['difference']:.3f} [{c['ci_low']:.3f}, {c['ci_high']:.3f}]", "< 0")
    g.add("P20-P80 coverage near 60%", 0.52 <= cov <= 0.70, f"{cov:.1%}", "52-70%")
    d = gv.load(reads)
    w = d[d["season_start"].le(CAUSAL)].copy()
    i = w.index[w["season_start"].eq(CAUSAL)]
    w.loc[i, "y"] = np.random.default_rng(1).permutation(w.loc[i, "y"].to_numpy())
    p = gv.score_season(w, CAUSAL, *gv.SPECS[a["winner"]])
    z = v[v["season_start"].eq(CAUSAL)].merge(d.loc[p.index, KEY].assign(p20=p["p20"], p50=p["p50"], p80=p["p80"]), on=KEY)
    e = float(np.abs(z[["p20", "p50", "p80"]].to_numpy() - z[[f"fair_value_log_{x}" for x in ("p20", "p50", "p80")]].to_numpy()).max())
    g.add(f"{CAUSAL} valuations unchanged with later seasons deleted and its own prices shuffled", e < 1e-9 and len(z) == len(i[w.loc[i, 'min'].ge(REG)]), f"{e:.0e}", "0")
    raw = pd.read_csv(va.ROOT / "data/raw/transfermarkt/player_valuations.csv", usecols=["player_id", "date", "market_value_in_eur"])
    s = v[v["mv_entry_eur"].notna()].sample(150, random_state=0).merge(m[KEY + ["tm_player_id"]], on=KEY)
    raw = raw[raw["player_id"].isin(s["tm_player_id"]) & raw["market_value_in_eur"].gt(0)].sort_values("date")
    good = sum(raw[(raw["player_id"] == p) & (raw["date"] <= f"{t0 + 1}-06-30")]["market_value_in_eur"].iloc[-1] == mv for p, t0, mv in zip(s["tm_player_id"], s["season_start"], s["mv_entry_eur"]))
    g.add("as-of prices re-derived from the raw file", good == len(s), f"{good}/{len(s)}", "all")


def check_possession(g: Gates, t: dict[str, pd.DataFrame], built: tuple, audit: dict) -> None:
    p, o = t["team_season_possession"], t["player_oop_profile"]
    con = sqlite3.connect(DB, uri=True)
    st = pd.read_sql("SELECT fbref_player_uid, season_start, team, playing_time_min AS min, tackles_def_3rd, tackles_att_3rd, defense_clr, performance_recov FROM fbref_stints", con)
    ps = pd.read_sql("SELECT fbref_player_uid, season_start, min FROM player_season_master", con)
    con.close()
    need = st[["season_start", "team"]].drop_duplicates()
    g.add("team-seasons with possession, all 8 seasons", len(need.merge(p, on=["season_start", "team"])) == len(need) == len(p) and p["team_poss_pct"].notna().all(), f"{len(p)}/{len(need)}", "100%")
    g.add("possession between 20 and 80, both sides sum to 100", p["team_poss_pct"].between(20, 80).all() and np.allclose(p["team_poss_pct"] + p["opp_poss_pct"], 100), f"{p['team_poss_pct'].min():.1f}-{p['team_poss_pct'].max():.1f}", "100")
    s = p.groupby(["season_start", "league"])[["touches", "opp_touches", "matches_used"]].sum()
    g.add("each league-season is closed: touches for = touches against", s["touches"].eq(s["opp_touches"]).all(), f"{len(s)} league-seasons", "equal")
    full = p[p["season_start"].lt(2024)]
    g.add("matches used up to 30 June, 2017-18 to 2023-24", full["match_coverage_pct"].min() >= 94 and full["match_coverage_pct"].max() <= 100, f"{full['match_coverage_pct'].min():.1f}-{full['match_coverage_pct'].max():.1f}%", "94-100%")
    g.add("2024-25 marked as partial, no other season is", p["partial_season"].eq(p["season_start"].eq(2024).astype(int)).all(), f"2024-25 covers {p.loc[p['season_start'].eq(2024), 'match_coverage_pct'].mean():.0f}% of matches", "flagged")
    x = audit["possession_validation"]["vs_published_poss"]
    g.add("touch share against published Poss", x["pearson"] > 0.99 and x["mean_abs_diff_pp"] < 1.5, f"r {x['pearson']:.4f}, {x['mean_abs_diff_pp']:.2f} pp", "r > 0.99")
    for name, a, b in (("team_season_possession", built[0], p), ("player_oop_profile", built[1], o)):
        ok, why = same(a, b)
        g.add(f"{name} reproduces from the sources", ok, why, "identical")
    g.add("one profile per outfield player-season", len(o) == len(ps) == len(o[KEY].drop_duplicates().merge(ps, on=KEY)), len(o), str(len(ps)))
    j = st.merge(p[["season_start", "team", "opp_poss_pct"]], on=["season_start", "team"])
    j = j.merge(o[KEY + ["macro_pos"]], on=KEY)
    e = 0.0
    for a, b in (("tackles_def_3rd", "tkl_def_3rd"), ("tackles_att_3rd", "tkl_att_3rd"), ("defense_clr", "clr"), ("performance_recov", "recov")):
        x = audit["padj_exponents"][b]
        j["e"] = j["min"] / 90 * (j["opp_poss_pct"] / 50) ** np.array([x[q if isinstance(q, str) else "unresolved"][str(t0)] for q, t0 in zip(j["macro_pos"], j["season_start"])])
        h = j.groupby(KEY)[["e", a]].sum(min_count=1).reset_index().merge(o[o["min"].ge(REG)], on=KEY)
        e = max(e, float((h[a] / h["e"] - h[f"padj_{b}_p90"]).abs().max()))
    g.add("PAdj formula recomputed independently from the published exponents", e < 1e-4, f"{e:.0e}", "< 1e-4 (exponents rounded)")
    cols = [c for c in o if c.startswith("eb_") or c.endswith("_lg_pos_pct")]
    bad = int((~np.isfinite(o[cols].to_numpy(float))).sum())
    g.add("NaN/inf in EB metrics and percentiles", bad == 0, f"{bad} in {len(cols)} columns", "0")
    inf = int(np.isinf(o.select_dtypes("number").to_numpy(float)).sum())
    g.add("inf anywhere in the profile", inf == 0, inf, "0")
    fits = o[[f"fit_{k}" for k in tp.RECIPES]]
    v = np.r_[fits.to_numpy().ravel(), o[[c for c in cols if c.endswith("pct")and not c.startswith("eb_")]].to_numpy().ravel()]
    g.add("fits and percentiles within 0-100", np.nanmin(v) >= 0 and np.nanmax(v) <= 100, f"{np.nanmin(v):.1f}-{np.nanmax(v):.1f}", "0-100")
    scored = o["macro_pos"].isin(tp.BY_POSITION)
    right = all(o[f"fit_{k}"].notna().eq(o["macro_pos"].isin([p for p, x in tp.BY_POSITION.items() if k in x])).all() for k in tp.RECIPES)
    g.add("fits exist exactly for the positions they are defined for", right and o["oop_role"].notna().eq(scored).all(), o["oop_role_status"].value_counts().to_dict(), "no gaps")
    r = o[o["reliable_sample"].eq(1)].groupby("season_start")["padj_recov_p90_lg_pos_pct"].mean()
    raw = o[o["reliable_sample"].eq(1)].groupby("season_start")["recov_p90"].mean()
    g.add("recovery drift gone from the percentiles", r.sub(50).abs().max() < 1, f"raw {raw.iloc[0]:.1f} -> {raw.iloc[-1]:.1f}, percentile {r.min():.1f}-{r.max():.1f}", "50 +/- 1")


def oop_until(last: int) -> pd.DataFrame:
    inp = {k: x[x["season_start"].le(last)].reset_index(drop=True) for k, x in tp.load_inputs().items()}
    d = tp.load_matches()
    return tp.build(inp, d[d["season_start"].le(last)])[1]


def ip_until(last: int) -> pd.DataFrame:
    d = ip.load()
    return ip.build(d=d[d["season_start"].le(last)].reset_index(drop=True))


def check_oop_roles(g: Gates, o: pd.DataFrame, early: pd.DataFrame) -> None:
    r = o[o["reliable_sample"].eq(1) & o["macro_pos"].notna()]
    cb = r[r["macro_pos"].eq("CB")]
    n = cb["oop_role"].value_counts()
    g.add("both centre-back out-of-possession roles present, every regular scored", set(n.index) == {"Stepping / Aggressive CB", "Covering / Holding CB"} and n.min() > 0.2 * len(cb)
          and cb[["fit_stepping_cb", "fit_covering_cb"]].notna().all().all(), n.to_dict(), "2 roles, each > 20%")
    a = cb.groupby("oop_role")[["tkl_mid_3rd_p90", "int_p90", "duels_p90", "clr_p90", "challenges_tkl_pct"]].mean()
    s, c = a.loc["Stepping / Aggressive CB"], a.loc["Covering / Holding CB"]
    g.add("raw rates agree with the centre-back labels", (s[:3] > c[:3]).all() and (c[3:] > s[3:]).all(), a.round(2).T.to_dict(), "stepping: tackles, int, duels")
    raw = [f"{m}_p90" for m in tp.PADJ]
    g.add("raw per-90 columns kept beside the adjusted ones", all(x in o and f"padj_{x}" in o for x in raw) and all(x in o and f"padj_{x}_lg_pos_pct" in o for x in tp.SHARES), len(raw) + len(tp.SHARES), "all")
    rates, fits = tp.residual_correlation(r, [f"padj_{x}" for x in raw] + [f"eb_padj_{x}" for x in tp.SHARES]), tp.residual_correlation(r, tp.FITS)
    for name, x, limit in (("adjusted metrics", rates, 0.05), ("out-of-possession fits", fits, 0.08)):
        k = max(x, key=lambda v: abs(x[v]))
        g.add(f"{name}: rank correlation with opponent possession", abs(x[k]) < limit, f"largest {x[k]:+.3f} ({k})", f"|r| < {limit}")
    by = {(k, p): v for k, q in tp.residual_correlation(r, [f"padj_{x}" for x in raw] + tp.FITS, by_position=True).items() for p, v in q.items()}
    k = max(by, key=lambda v: abs(by[v]))
    g.add("the same inside every position", abs(by[k]) < 0.10, f"largest {by[k]:+.3f} {k}", "|r| < 0.1")
    top = r[r["opp_poss_pct"].le(42)][["fit_pressing_fb", "fit_pressing_mid", "fit_stepping_cb"]].mean()
    g.add("dominant clubs (opponents under 42%) not inflated in active roles", top.between(45, 55).all(), top.round(1).to_dict(), "45-55, average is 50")
    ok, why = same(early, o[o["season_start"].le(CAUSAL)])
    g.add(f"exponents and profile to {CAUSAL} unchanged when later seasons are deleted", ok, why, "identical")


IP_ROLES = {     # the specification, written out here on purpose instead of being imported
    "CB": ["Ball-Playing CB", "Advanced / Ball-Carrying CB", "Stopper / Aerial CB"], "FB": ["Attacking Wing-Back", "Inverted / Playmaking WB", "Defensive / Inside FB"],
    "DM_CM": ["Deep-Lying Playmaker (DLP)", "Box-to-Box Midfielder", "Ball-Winning 6 / Destroyer", "Progressive / Channel 8"], "AM": ["Advanced Playmaker (#10)", "Second Striker (#10)"],
    "W": ["Inside Forward", "Touchline Winger / Creator"], "CF": ["Target Forward", "Channel / Mobile Forward", "Deep-Lying Forward / False 9", "Poacher / Box Finisher"]}
# role -> raw column in which its players must beat the rest of their group
IP_CLAIMS = {"Ball-Playing CB": "prgp_p90", "Advanced / Ball-Carrying CB": "prgc_p90", "Stopper / Aerial CB": "aerial_won_p90", "Attacking Wing-Back": "crosses_p90",
             "Inverted / Playmaking WB": "passes_final_third_p90", "Defensive / Inside FB": "clr_p90", "Deep-Lying Playmaker (DLP)": "switches_p90", "Box-to-Box Midfielder": "touches_att_pen_p90",
             "Ball-Winning 6 / Destroyer": "tkl_plus_int_p90", "Progressive / Channel 8": "prgc_p90", "Advanced Playmaker (#10)": "through_balls_p90", "Second Striker (#10)": "npxg_p90",
             "Inside Forward": "npxg_p90", "Touchline Winger / Creator": "crosses_p90", "Target Forward": "aerial_won_p90", "Channel / Mobile Forward": "take_ons_att_p90",
             "Deep-Lying Forward / False 9": "prgp_p90", "Poacher / Box Finisher": "npxg_p90"}


def check_ip(g: Gates, t: pd.DataFrame, built: pd.DataFrame, early: pd.DataFrame) -> None:
    con = sqlite3.connect(DB, uri=True)
    ps = pd.read_sql(f"SELECT m.fbref_player_uid, m.season_start, m.min AS minutes, r.macro_pos AS mp, m.primary_lineup_position AS lp, {', '.join(f'm.{c}' for c in sorted(set(IP_CLAIMS.values())))}"
                     " FROM player_season_master m JOIN player_tactical_roles r USING (fbref_player_uid, season_start)", con)
    con.close()
    g.add("player_ip_roles: one row per outfield player-season", len(t) == len(ps) == len(t.merge(ps, on=KEY)) and not t.duplicated(KEY).any(), len(t), str(len(ps)))
    ok, why = same(built, t)
    g.add("player_ip_roles reproduces from the sources", ok, why, "identical")
    ok, why = same(early, t[t["season_start"].le(CAUSAL)])
    g.add(f"player_ip_roles to {CAUSAL} unchanged when later seasons are deleted", ok, why, "identical")
    want = {(k, x) for k, v in IP_ROLES.items() for x in v}
    have = {(v["group"], v["label"]) for v in ip.ROLES.values()}
    g.add("the 18 specified roles have a recipe", have == want and len(ip.ROLES) == 18, len(have & want), "18")
    g.add("in-possession weights positive and sum to 1", all(abs(sum(v["weights"].values()) - 1) < 1e-9 and min(v["weights"].values()) > 0 for v in ip.ROLES.values()), "18 recipes", "1.0")
    r = t[t["min"].ge(REG) & t["ip_role_status"].eq("scored")]
    n = r.groupby(["season_start", "ip_role"]).size().unstack(fill_value=0)
    g.add("all 18 roles are somebody's primary role in every season", set(n.columns) == {x for _, x in want} and n.shape == (8, 18) and n.min().min() >= 5, f"smallest cell {n.min().min()} ({n.min().idxmin()})", ">= 5 players")
    open_ = t[t["min"].ge(REG) & t["ip_role_status"].ne("scored")]
    g.add("900+ minute rows without a score", len(open_) <= 1 and open_["macro_pos"].isna().all(), open_[["player", "season_label"]].to_dict("records"), "only without a known position")
    bad, cells = 0, []
    for k, v in ip.ROLES.items():
        i = r["ip_group"].eq(v["group"])
        x = r.loc[i, f"fit_{k}"].to_numpy(float)
        bad += int((~np.isfinite(x)).sum()) + int(r.loc[~i, f"fit_{k}"].notna().sum())
        cells.append(x)
    pct = r[[ip.pct_col(m) for m in ip.METRICS]].to_numpy(float)
    x = np.concatenate(cells)
    g.add("NaN/inf in fits and percentiles of 900+ minute rows, or fits outside the own group", bad + int((~np.isfinite(pct)).sum()) == 0, bad + int((~np.isfinite(pct)).sum()), "0")
    g.add("in-possession fits and percentiles within 0-100", x.min() >= 0 and x.max() <= 100 and pct.min() >= 0 and pct.max() <= 100, f"{x.min():.1f}-{x.max():.1f}", "0-100")
    inf = int(np.isinf(t.select_dtypes("number").to_numpy(float)).sum())
    g.add("inf anywhere in player_ip_roles", inf == 0, inf, "0")
    low = t[t["min"].lt(REG)]
    g.add("under 900 minutes: no fit, no label, flagged", low[ip.FITS].isna().all().all() and low["ip_role"].isna().all() and low["ip_role_status"].eq("low_sample").all() and low["reliable_sample"].eq(0).all(), len(low), "all NULL")
    m = r.merge(ps, on=KEY)
    group = m["mp"].where(m["mp"].ne("AM_W"), np.where(m["lp"].isin(["Attacking Midfield", "Second Striker"]), "AM", "W"))
    fits = all(b in IP_ROLES[a] and c in IP_ROLES[a] and b != c for a, b, c in zip(group, m["ip_role"], m["ip_role_secondary"]))
    g.add("primary and secondary label belong to the player's position", fits and group.eq(m["ip_group"]).all(), f"{len(m)} rows", "all")
    recipes = json.loads(ip.AUDIT_JSON.read_text(encoding="utf-8"))["roles"]
    e, top = 0.0, pd.Series(-1.0, index=r.index)
    for k, v in recipes.items():
        q = r[r["ip_group"].eq(v["group"])]
        f = sum(w * (100 - q[f"{c[1:]}_lg_pos_pct"] if c[0] == "-" else q[f"{c}_lg_pos_pct"]) for c, w in v["weights"].items())
        e = max(e, float((f - q[f"fit_{k}"]).abs().max()))
        top[q.index] = np.maximum(top[q.index], f)
    g.add("fits recomputed from the published recipes; the label is the highest fit", e < 1e-9 and np.allclose(top, r["ip_role_fit"]), f"{e:.0e}", "0")
    wrong = [k for k, c in IP_CLAIMS.items() if not m.loc[m["ip_role"].eq(k), c].mean() > m.loc[m["ip_role"].ne(k) & m["ip_group"].eq(next(a for a, v in IP_ROLES.items() if k in v)), c].mean()]
    g.add("raw statistics agree with each label", not wrong, wrong or "18/18", "above the rest of the position")
    s = {v["role"]: v["spearman"] for v in ip.stability(t)["by_role"].values()}
    g.add("fits repeat next season", min(s.values()) > 0.5, f"{min(s.values()):.2f} ({min(s, key=s.get)}) to {max(s.values()):.2f}", "every role > 0.5")


def main() -> int:
    now = outfield_hashes()
    if "--rebaseline" in sys.argv:
        REFERENCE.write_text(json.dumps(now, indent=1), encoding="utf-8")
        print(f"reference stored for {len(now)} tables")
        return 0
    g, reads = Gates(), set()
    ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
    changed = sorted(k for k in set(ref) | set(now) if ref.get(k) != now.get(k))
    g.add("existing tables identical to before this layer (row counts and SHA-256)", not changed, changed or f"{len(now)}/{len(ref)} tables", "unchanged")
    con = sqlite3.connect(DB, uri=True)
    t = {x: pd.read_sql(f"SELECT * FROM {x} ORDER BY rowid", con) for x in NEW}
    con.close()
    audit = json.loads(gk.AUDIT_JSON.read_text(encoding="utf-8"))
    pool = ProcessPoolExecutor(2)
    early = pool.submit(oop_until, CAUSAL), pool.submit(ip_until, CAUSAL)
    with FileLog() as f:
        m2, r = gk.build_master(reads)
        built = tp.build(tp.load_inputs(reads), tp.load_matches())
        built_ip = ip.build(reads)
        check_injuries(g, t)
        gv.load(reads)
    check_leakage(g, reads, f.seen)
    check_time(g, t, r)
    check_goalkeepers(g, t, m2)
    check_valuation(g, t, reads, audit)
    check_possession(g, t, built, audit)
    check_oop_roles(g, t["player_oop_profile"], early[0].result())
    check_ip(g, t["player_ip_roles"], built_ip, early[1].result())
    pool.shutdown()
    res = pd.DataFrame(g.rows)
    show("GOALKEEPER, IN-POSSESSION AND OUT-OF-POSSESSION GATES", res.assign(passed=res["passed"].map({True: "PASS", False: "FAIL"})))
    ok = int(res["passed"].sum())
    gk.save_audit({"gates": {"passed": ok, "total": len(res)}})
    print(f"\n{ok}/{len(res)} gates passed")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 260, "display.max_colwidth", 110, "display.max_columns", 40)
    sys.exit(main())
