"""In-possession role fits: 18 transparent templates over six position groups. Existing tables are only read.

Run:  python -m src.ip_roles        (~10 s; needs src.team_possession_oop first)

  player_ip_roles   one row per outfield player-season: EB rates, percentiles, 18 fit columns (0-100), primary and secondary role

Fit = weighted mean of percentiles among the 900+ minute players of the same season, league and position group. A minus sign means "low is
typical" (100 - percentile). `role_fit` takes any weights, so an app can show a recipe from ROLES and re-score it with edited ones.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src import player_history as ph
from src import roles_and_conversion as rc
from src import team_possession_oop as tp
from src import valuation_and_age_curves as va
from src.role_recipes import FITS, GROUPS, METRICS, ROLES, pct_col, role_fit

KEY, REGULAR_MIN, LAST = va.KEY, va.REGULAR_MIN, tp.LAST
AUDIT_JSON = va.REPORT_DIR / "tactical_roles_audit.json"
# AM_W is split by the most frequent line-up position of the season.
AM_LINEUP, W_LINEUP = ["Attacking Midfield", "Second Striker"], ["Left Winger", "Right Winger", "Left Midfield", "Right Midfield"]
BORDERLINE = 5.0

AUDIT: dict[str, object] = {}


# ---------------------------------------------------------------------------
MASTER = ["season_label", "player", "primary_club", "primary_league", "min", "primary_lineup_position", "passes_cmp", "kp", "carries", "npxg", "long_cmp", "long_att",
          "aerial_lost", "touches_def_3rd", "touches_mid_3rd", "touches_att_3rd", "touches_att_pen"]
UNDERSTAT = ["us_minutes", "us_open_play_xg", "us_open_play_shots", "us_headed_xg", "us_headed_shots", "us_headed_xg_share"]


def load(log: set | None = None) -> pd.DataFrame:
    raw = sorted(({v[2] for v in METRICS.values() if v[1] in ("count", "sum")} | {"touches"}) - set(MASTER) - set(UNDERSTAT))
    oop = [f"{v[2]}_lg_pos_pct" for v in METRICS.values() if v[1] == "oop"] + ["eb_padj_tkl_def_3rd_p90", "eb_padj_tkl_mid_3rd_p90", "eb_padj_tkl_att_3rd_p90", "eb_padj_int_p90"]
    con = va.guarded_connect(log)
    try:
        q = lambda cols, t: pd.read_sql(f"SELECT {', '.join(KEY + cols)} FROM {t} ORDER BY 1, 2", con)
        d = q(MASTER + raw, "player_season_master")
        for cols, t in ((["macro_pos"], "player_tactical_roles"), (UNDERSTAT, "player_understat_shots"), (oop + ["opp_poss_pct"], "player_oop_profile")):
            d = d.merge(q(cols, t), on=KEY, how="left", validate="one_to_one")
    finally:
        con.close()
    return d


def position_group(d: pd.DataFrame) -> pd.Series:
    lineup = np.select([d["primary_lineup_position"].isin(AM_LINEUP), d["primary_lineup_position"].isin(W_LINEUP)], ["AM", "W"], "")
    g = d["macro_pos"].where(d["macro_pos"].ne("AM_W"), lineup)
    return g.where(g.isin(GROUPS))


def add_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """EB rate and percentile per metric. Prior: same season and position group. Event dispersion: seasons <= t."""
    d = d.copy()
    d["aerial_duels"], d["touches_zone"] = d["aerial_won"] + d["aerial_lost"], d[["touches_def_3rd", "touches_mid_3rd", "touches_att_3rd"]].sum(axis=1)
    d["exposure_90s"] = np.where(d["touches"].isna(), 0.0, d["min"] / 90)
    us = d["us_minutes"].fillna(0) / 90
    num = d.select_dtypes("number").columns.difference(KEY + ["min", "opp_poss_pct"])
    z = d.assign(**d[num].fillna(0))
    eb, priors = pd.DataFrame(index=d.index), []
    for (t, g), i in d.groupby(["season_start", "ip_group"]).groups.items():
        q, past = z.loc[i], z[d["season_start"].le(t) & d["ip_group"].eq(g)]

        def put(m: str, f: dict, y, e, scale=1.0) -> None:
            eb.loc[i, f"eb_{m}"] = rc.shrink(y, e, f["mu"], f["k"])[0] * scale
            priors.append((int(t), g, m, f["mu"], f["k"], f["bound"]))
        for m, (_, kind, *c) in METRICS.items():
            if kind in ("count", "sum"):
                e = (us[i] if m.startswith("us_") else q["exposure_90s"]).to_numpy(float)
                y = q[c[0]].to_numpy(float)
                phi = max(rc.event_dispersion(past[c[0]].to_numpy(float), past[c[1]].to_numpy(float))["phi"], 1e-3) if kind == "sum" else 1.0
                put(m, rc.fit_gamma_poisson(y, e, phi), y, e)
            elif kind == "prop":
                y, n = q[c[0]].to_numpy(float), q[c[1]].to_numpy(float)
                put(m, rc.fit_beta_binomial(y, n), y, n)
        s = rc.event_dispersion(past["npxg"].to_numpy(float), past["sh"].to_numpy(float))
        k, bound = rc._bounded(s["sigma2"] / s["tau2"] if s["tau2"] > 0 else np.inf)
        put("npxg_per_sh", {"mu": s["mu"], "k": k, "bound": bound}, q["npxg"], q["sh"])
    has = d["ip_group"].notna()
    eb["eb_us_headed_share"] = d["us_headed_xg_share"].where(has)                       # already shrunk in player_understat_shots
    eb["eb_padj_tkl_int"] = d[["eb_padj_tkl_def_3rd_p90", "eb_padj_tkl_mid_3rd_p90", "eb_padj_tkl_att_3rd_p90", "eb_padj_int_p90"]].sum(axis=1).where(has)
    AUDIT["priors_at_bound"] = [{"season": a, "group": b, "metric": m, "k": k, "bound": x} for a, b, m, _, k, x in priors if x]
    d = pd.concat([d, eb], axis=1)
    known = d[has].assign(macro_pos=d.loc[has, "ip_group"])
    AUDIT["smallest_reference_group"] = int(known[known["min"].ge(REGULAR_MIN)].groupby(["season_start", "primary_league", "ip_group"]).size().min())
    pct = {pct_col(m): d[f"{v[2]}_lg_pos_pct"] if v[1] == "oop" else ph.percentile_among_regulars(known, f"eb_{m}").reindex(d.index) for m, v in METRICS.items()}
    keep = [c for c in d if c not in {f"{v[2]}_lg_pos_pct" for v in METRICS.values() if v[1] == "oop"}]
    return pd.concat([d[keep], pd.DataFrame(pct).where(has, axis=0)], axis=1)


def score(d: pd.DataFrame) -> pd.DataFrame:
    """The 18 fits for regulars; primary and secondary role inside the player's own group. Under 900 minutes: NULL and flagged."""
    d = d.copy()
    reg = d["min"].ge(REGULAR_MIN)
    fit = pd.DataFrame({f"fit_{k}": role_fit(d, r["weights"]).where(reg & d["ip_group"].eq(r["group"])) for k, r in ROLES.items()})
    out = pd.DataFrame({"ip_role": pd.Series(None, index=d.index, dtype=object), "ip_role_secondary": pd.Series(None, index=d.index, dtype=object),
                        "ip_role_fit": np.nan, "ip_role_margin": np.nan})
    for g in GROUPS:
        i, keys = d.index[reg & d["ip_group"].eq(g)], [k for k, r in ROLES.items() if r["group"] == g]
        F, names = fit.loc[i, [f"fit_{k}" for k in keys]].to_numpy(), np.array([ROLES[k]["label"] for k in keys], dtype=object)
        o = np.argsort(-F, axis=1, kind="stable")
        v = np.take_along_axis(F, o, axis=1)
        out.loc[i, "ip_role"], out.loc[i, "ip_role_secondary"] = names[o[:, 0]], names[o[:, 1]]
        out.loc[i, "ip_role_fit"], out.loc[i, "ip_role_margin"] = v[:, 0], v[:, 0] - v[:, 1]
    out["ip_role_borderline"] = (out["ip_role_margin"] < BORDERLINE).astype(int).where(out["ip_role"].notna())
    out["ip_role_status"] = np.select([~reg, d["ip_group"].isna()], ["low_sample", "position_unresolved"], "scored")
    out["reliable_sample"] = reg.astype(int)
    return pd.concat([d, fit, out], axis=1)


def build(log: set | None = None, d: pd.DataFrame | None = None) -> pd.DataFrame:
    d = load(log) if d is None else d
    d = score(add_metrics(d.assign(ip_group=position_group(d))))
    head = KEY + ["season_label", "player", "primary_club", "primary_league", "min", "macro_pos", "primary_lineup_position", "ip_group", "reliable_sample", "ip_role_status",
                  "ip_role", "ip_role_fit", "ip_role_secondary", "ip_role_margin", "ip_role_borderline"]
    return d[head + FITS + [f"eb_{m}" for m, v in METRICS.items() if v[1] != "oop"] + [pct_col(m) for m in METRICS]].sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------------------
def stability(t: pd.DataFrame) -> dict:
    """Spearman of a fit in season t with the same player's fit in t+1, both 900+ minutes and the same position group."""
    r = t[t["ip_role"].notna()][KEY + ["primary_club", "ip_group", "ip_role", *FITS]]
    n = r.merge(r.assign(season_start=r["season_start"] - 1), on=KEY, suffixes=("", "_next"))
    n = n[n["ip_group"].eq(n["ip_group_next"])]
    moved = n["primary_club"].ne(n["primary_club_next"])
    rho = lambda q, k: float(q[f"fit_{k}"].corr(q[f"fit_{k}_next"], method="spearman"))
    out = {k: {"role": v["label"], "group": v["group"], "pairs": int((g := n["ip_group"].eq(v["group"])).sum()), "spearman": rho(n[g], k),
               "pairs_new_club": int((g & moved).sum()), "spearman_new_club": rho(n[g & moved], k)} for k, v in ROLES.items()}
    same = {}
    for g, q in n.groupby("ip_group"):
        a, b = q["ip_role"].value_counts(normalize=True), q["ip_role_next"].value_counts(normalize=True)
        same[g] = {"same_label": float(q["ip_role"].eq(q["ip_role_next"]).mean()), "by_chance": float((a * b.reindex(a.index).fillna(0)).sum())}
    return {"by_role": out, "same_primary_label": same, "pairs": len(n)}


def leaders(t: pd.DataFrame, season: int = LAST, n: int = 3) -> dict[str, list[dict]]:
    r = t[t["season_start"].eq(season)]
    return {v["label"]: r.nlargest(n, f"fit_{k}")[["player", "primary_club", "min", f"fit_{k}"]].rename(columns={f"fit_{k}": "fit"}).to_dict("records") for k, v in ROLES.items()}


def possession_link(t: pd.DataFrame, opp: pd.Series) -> dict:
    """Spearman of each fit with the club's own possession, net of season. In-possession volume is not adjusted for it."""
    out, own = {}, 100 - opp
    for k, v in ROLES.items():
        i = t.index[t["ip_group"].eq(v["group"]) & t["ip_role"].notna()]
        z = lambda x: x[i] - x[i].groupby(t.loc[i, "season_start"]).transform("mean")
        out[k] = float(z(t[f"fit_{k}"]).corr(z(own), method="spearman"))
    return out


def main() -> None:
    t0, reads = time.time(), set()
    d = load(reads)
    t = build(d=d)
    va.write_tables({"player_ip_roles": (t, "fbref_player_uid, season_start")})
    reg = t[t["reliable_sample"].eq(1)]
    opp = t[KEY].merge(d[KEY + ["opp_poss_pct"]], on=KEY, how="left")["opp_poss_pct"]
    AUDIT.update({
        "roles": ROLES, "groups": GROUPS, "metrics": {m: {"label": v[0], "kind": v[1], "source": list(v[2:])} for m, v in METRICS.items()},
        "oop_roles": {k: {"label": next(x[k] for x in tp.BY_POSITION.values() if k in x), "macro_pos": [p for p, x in tp.BY_POSITION.items() if k in x], "weights": w} for k, w in tp.RECIPES.items()},
        "rows": {"all": len(t), "status": t["ip_role_status"].value_counts().to_dict(), "regulars_by_group": reg["ip_group"].value_counts().to_dict(),
                 "regulars_without_group": reg.loc[reg["ip_group"].isna(), ["player", "season_label", "primary_club", "min"]].to_dict("records")},
        "role_counts": {g: q["ip_role"].value_counts().to_dict() for g, q in reg.groupby("ip_group")}, "borderline_share": float(reg["ip_role_borderline"].mean()),
        "fit_spread": {k: {"sd": float(reg[f"fit_{k}"].std()), "p95": float(reg[f"fit_{k}"].quantile(0.95))} for k in ROLES},
        "stability": stability(t), "spearman_with_own_possession": possession_link(t, opp), "leaders_2024_25": leaders(t), "columns_read": sorted(f"{a}.{b}" for a, b in reads if b)})
    AUDIT_JSON.write_text(json.dumps(AUDIT, indent=1, ensure_ascii=False, default=lambda x: x.item()), encoding="utf-8")
    print(AUDIT["rows"], "smallest reference group", AUDIT["smallest_reference_group"], "borderline", round(AUDIT["borderline_share"], 3))
    print(AUDIT["role_counts"])
    b = pd.DataFrame(AUDIT["priors_at_bound"])
    print("priors at a bound:", b.groupby(["metric", "group", "bound"]).size().to_dict() if len(b) else 0)
    s = pd.DataFrame(AUDIT["stability"]["by_role"]).T
    s["own_poss"], s["sd"] = pd.Series(AUDIT["spearman_with_own_possession"]), {k: v["sd"] for k, v in AUDIT["fit_spread"].items()}
    s[["spearman", "spearman_new_club", "own_poss", "sd"]] = s[["spearman", "spearman_new_club", "own_poss", "sd"]].astype(float).round(2)
    print(s.to_string(), "\n", AUDIT["stability"]["same_primary_label"])
    for k, v in AUDIT["leaders_2024_25"].items():
        print(f"{k}: " + ", ".join(f"{x['player']} ({x['primary_club']}, {x['fit']:.0f})" for x in v))
    print(f"Done in {time.time() - t0:.0f}s: {len(t)} rows, {t.shape[1]} columns")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main()
