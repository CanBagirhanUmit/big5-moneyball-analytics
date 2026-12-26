"""Team possession and the outfield out-of-possession profile. Existing outfield tables are only read.

Run:  python -m src.team_possession_oop        (~20 s; needs the Session 1 and 2 tables in football.db)

  team_season_possession   touch-share possession of every Big 5 team-season, matches up to 30 June t+1
  player_oop_profile       possession-adjusted defending by zone, percentiles and role-fit scores, one row per outfield player-season

PAdj per 90 = actions / sum over the player's clubs of (minutes / 90 x opp_poss_pct / 50): the rate he would have if opponents had the ball
half the time.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src import gk_pipeline as gk
from src import player_history as ph
from src import roles_and_conversion as rc
from src import valuation_and_age_curves as va

KEY, REGULAR_MIN, FIRST, LAST = va.KEY, va.REGULAR_MIN, gk.FIRST, gk.LAST
LEAGUES = {"ENG": ("ENG-Premier League", "GB1"), "ESP": ("ESP-La Liga", "ES1"), "FRA": ("FRA-Ligue 1", "FR1"), "GER": ("GER-Bundesliga", "L1"), "ITA": ("ITA-Serie A", "IT1")}
TEAM_NAMES = {     # match-report name -> name in fbref_stints
    "Bayer Leverkusen": "Leverkusen", "Brighton & Hove Albion": "Brighton", "Deportivo La Coruña": "La Coruña", "Eintracht Frankfurt": "Eint Frankfurt",
    "Huddersfield Town": "Huddersfield", "Internazionale": "Inter", "Manchester United": "Manchester Utd", "Mönchengladbach": "Gladbach",
    "Newcastle United": "Newcastle Utd", "Nottingham Forest": "Nott'ham Forest", "Paris Saint-Germain": "Paris S-G", "Real Betis": "Betis",
    "Sheffield United": "Sheffield Utd", "Tottenham Hotspur": "Tottenham", "West Bromwich Albion": "West Brom", "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves"}
AUDIT: dict[str, object] = {}
say = ph.say


# ---------------------------------------------------------------------------
# 1. Team possession
# ---------------------------------------------------------------------------
def load_matches() -> pd.DataFrame:
    """Both teams' touches per match. A home-away pairing counts once a season: some matches are listed under two URLs, and
    the 2022-23 Spezia-Verona relegation play-off is not a league match."""
    d = pd.concat([pd.read_csv(gk.EXTRA / f"{x}_M_1st_possession_team_advanced_match_stats.csv", low_memory=False, usecols=[
        "Match_Date", "Home_Team", "Away_Team", "Team", "Touches_Touches", "Season_End_Year"]).assign(league=v[0]) for x, v in LEAGUES.items()], ignore_index=True)
    d.columns = ["date", "home", "away", "team", "touches", "season_start", "league"]
    d["season_start"] = d["season_start"].astype(int) - 1
    d = d[d["season_start"].between(FIRST, LAST)]
    n = len(d)
    d = d.sort_values("date", kind="stable").drop_duplicates(["season_start", "home", "away", "team"])
    AUDIT["possession_rows"] = {"rows_2017_2024": n, "repeated_pairings_removed": n - len(d), "latest_date": d["date"].max()}
    m = ["date", "home", "away"]
    if not d.groupby(m)["team"].transform("size").eq(2).all() or not d["touches"].gt(0).all():
        raise ValueError("a match without both teams' touches")
    d["opp_touches"] = d.groupby(m)["touches"].transform("sum") - d["touches"]
    d["in_window"] = d["date"] <= (d["season_start"] + 1).astype(str) + "-06-30"
    for s in ("team", "home", "away"):
        d[s] = d[s].replace(TEAM_NAMES)
    return d


def fixtures() -> pd.DataFrame:
    """League matches per club up to 30 June, and in the whole season, from Transfermarkt."""
    g = pd.read_csv(va.GAMES_CSV, usecols=["competition_id", "season", "date", "home_club_id", "away_club_id"])
    g = g[g["competition_id"].isin(va.BIG5) & g["season"].between(FIRST, LAST)]
    g["in_window"] = g["date"] <= (g["season"] + 1).astype(str) + "-06-30"
    s = pd.concat([g[["season", "in_window", f"{x}_club_id"]].set_axis(["season_start", "in_window", "club_id"], axis=1) for x in ("home", "away")])
    return s.groupby(["season_start", "club_id"])["in_window"].agg(matches_to_30_june="sum", matches_season="size").reset_index()


def possession(d: pd.DataFrame, teams: pd.DataFrame, fix: pd.DataFrame) -> pd.DataFrame:
    w = d[d["in_window"]].groupby(["season_start", "league", "team"]).agg(matches_used=("touches", "size"), touches=("touches", "sum"), opp_touches=("opp_touches", "sum"),
                                                                          first_match=("date", "min"), last_match=("date", "max")).reset_index()
    t = teams.merge(w, on=["season_start", "league", "team"], how="outer", validate="one_to_one", indicator=True)
    odd = t[t["_merge"].ne("both")]
    AUDIT["possession_coverage"] = {"team_seasons": len(teams), "covered": int(t["_merge"].eq("both").sum()), "unmatched": odd[["season_start", "team", "_merge"]].astype(str).to_dict("records")}
    t = t[t["_merge"].ne("right_only")].drop(columns="_merge").merge(fix, on=["season_start", "club_id"], how="left", validate="one_to_one")
    t["team_poss_pct"] = 100 * t["touches"] / (t["touches"] + t["opp_touches"])
    t["opp_poss_pct"] = 100 - t["team_poss_pct"]
    t["match_coverage_pct"] = 100 * t["matches_used"] / t["matches_to_30_june"]
    t["partial_season"] = t["match_coverage_pct"].lt(90).astype(int)
    t["possession_measure"] = "touch_share"
    return t.rename(columns={"club_id": "tm_club_id"}).sort_values(["season_start", "league", "team"]).reset_index(drop=True)


def validate_possession(d: pd.DataFrame) -> dict:
    """Against FBref's published Poss (full seasons), and how far a season cut on 3 February is from the full one."""
    import pyreadr
    b = pyreadr.read_r(str(gk.EXTRA / "big5_team_possession.rds"))[None]
    b = b[b["Team_or_Opponent"].astype(str).eq("team")]
    b = pd.DataFrame({"season_start": b["Season_End_Year"].astype(int) - 1, "team": b["Squad"].astype(str).replace({"M'Gladbach": "Gladbach"}), "poss": b["Poss"].astype(float)})
    share = lambda q: q.groupby(["season_start", "team"])[["touches", "opp_touches"]].sum().pipe(lambda x: 100 * x["touches"] / x.sum(axis=1)).rename("share")
    full = share(d).reset_index()
    m = full[full["season_start"].lt(LAST)].merge(b, on=["season_start", "team"], how="left")
    e = (m["share"] - m["poss"]).abs()
    cut = share(d[d["date"] <= (d["season_start"] + 1).astype(str) + "-02-03"]).reset_index()
    c = full[~full["season_start"].isin([gk.COVID, LAST])].merge(cut, on=["season_start", "team"], suffixes=("", "_cut"))
    f = (c["share"] - c["share_cut"]).abs()
    return {"vs_published_poss": {"team_seasons": len(m), "without_published_value": int(m["poss"].isna().sum()), "pearson": float(m["share"].corr(m["poss"])),
                                  "mean_abs_diff_pp": float(e.mean()), "max_abs_diff_pp": float(e.max())},
            "season_cut_on_3_february_vs_full": {"team_seasons": len(c), "pearson": float(c["share"].corr(c["share_cut"])), "mean_abs_diff_pp": float(f.mean()),
                                                 "p95_pp": float(f.quantile(0.95)), "max_abs_diff_pp": float(f.max())}}


# ---------------------------------------------------------------------------
# 2. Outfield profile
# ---------------------------------------------------------------------------
PADJ = {"tkl_def_3rd": "tackles_def_3rd", "tkl_mid_3rd": "tackles_mid_3rd", "tkl_att_3rd": "tackles_att_3rd", "int": "defense_int", "blocks": "blocks_blocks",
        "clr": "defense_clr", "recov": "performance_recov"}
OTHER = {"challenges_tkl": "challenges_tkl", "challenges_att": "challenges_att", "aerial_won": "aerial_duels_won", "aerial_lost": "aerial_duels_lost",
         "touches_def_3rd": "touches_def_3rd", "touches_mid_3rd": "touches_mid_3rd", "touches_att_3rd": "touches_att_3rd", "touches_att_pen": "touches_att_pen",
         "touches": "touches_touches"}
PROPS = {"challenges_tkl_pct": ("challenges_tkl", "challenges_att"), "aerial_won_pct": ("aerial_won", "aerial_duels"), "touch_share_att_pen": ("touches_att_pen", "touches_zone")}
ZONES = {"touch_share_def_3rd": "touches_def_3rd", "touch_share_mid_3rd": "touches_mid_3rd", "touch_share_att_3rd": "touches_att_3rd"}
METRICS = [f"padj_{m}_p90" for m in PADJ] + list(PROPS) + list(ZONES)

# Fit = weighted mean of `_lg_pos_pct` percentiles; a minus sign means "low is typical". Shortened names: see _col().
RECIPES = {
    "pressing_fb": {"tkl_att_3rd": 0.30, "tkl_mid_3rd": 0.20, "int": 0.10, "recov": 0.15, "touch_share_att_3rd": 0.25},
    "holding_fb": {"tkl_def_3rd": 0.25, "clr": 0.25, "blocks": 0.15, "touch_share_def_3rd": 0.25, "aerial_won_pct": 0.10},
    "pressing_mid": {"tkl_att_3rd": 0.35, "tkl_mid_3rd": 0.20, "recov": 0.15, "touch_share_att_3rd": 0.30},
    "screening_mid": {"int": 0.30, "blocks": 0.20, "recov": 0.15, "tkl_mid_3rd": 0.15, "touch_share_mid_3rd": 0.20},
    "dropping_dm": {"tkl_def_3rd": 0.25, "clr": 0.30, "touch_share_def_3rd": 0.35, "aerial_won_pct": 0.10},
    "tracking_att": {"tkl_def_3rd": 0.25, "tkl_mid_3rd": 0.20, "int": 0.15, "recov": 0.15, "blocks": 0.10, "touch_share_def_3rd": 0.15},
    "outlet_att": {"-tkl_def_3rd": 0.20, "-tkl_mid_3rd": 0.15, "-int": 0.10, "-recov": 0.15, "touch_share_att_3rd": 0.20, "touch_share_att_pen": 0.20}}
BY_POSITION = {"FB": {"pressing_fb": "Pressing FB/WB", "holding_fb": "Holding FB/WB"},
               "DM_CM": {"pressing_mid": "Pressing Midfielder", "screening_mid": "Screening Midfielder", "dropping_dm": "Dropping DM"},
               "AM_W": {"tracking_att": "Tracking (Defensively Active)", "outlet_att": "Outlet (Stays High)"},
               "CF": {"tracking_att": "Tracking (Defensively Active)", "outlet_att": "Outlet (Stays High)"}}


def _col(k: str) -> str:
    return (f"padj_{k}_p90" if k in PADJ else k) + "_lg_pos_pct"


def player_counts(stints: pd.DataFrame, poss: pd.DataFrame) -> pd.DataFrame:
    s = stints.merge(poss[["season_start", "team", "opp_poss_pct", "partial_season"]], on=["season_start", "team"], how="left", validate="many_to_one")
    if s["opp_poss_pct"].isna().any():
        raise ValueError("stint without team possession")
    s["exposure_90s"] = np.where(s["touches"].isna(), 0.0, s["min"] / 90)            # two 1-minute rows have no Opta block
    s["padj_90s"] = s["exposure_90s"] * s["opp_poss_pct"] / 50
    s["opp_w"] = s["opp_poss_pct"] * s["min"]
    g = s.groupby(KEY)
    d = g[[*PADJ, *OTHER, "exposure_90s", "padj_90s", "opp_w", "min"]].sum().join(g["partial_season"].max().rename("possession_partial_season")).reset_index()
    d["opp_poss_pct"] = d.pop("opp_w") / d["min"]
    d["aerial_duels"], d["touches_zone"] = d["aerial_won"] + d["aerial_lost"], d[list(ZONES.values())].sum(axis=1)
    return d.drop(columns="min")


def add_metrics(d: pd.DataFrame) -> pd.DataFrame:
    """Raw rate and EB rate. The prior is the same season and position, so a league-wide drift (recoveries: 5.2 -> 4.0 per 90) moves
    the prior with the players, and percentiles compare within season, league and position only."""
    n, scope = d["exposure_90s"].where(d["exposure_90s"] > 0), d["macro_pos"].fillna("unresolved")
    new = {f"{m}_p90": d[m] / n for m in PADJ} | {f"padj_{m}_p90": d[m] / d["padj_90s"].where(d["padj_90s"] > 0) for m in PADJ}
    new |= {m: d[a] / d[b].where(d[b] > 0) for m, (a, b) in PROPS.items()} | {m: d[c] / d["touches_zone"].where(d["touches_zone"] > 0) for m, c in ZONES.items()}
    eb = pd.DataFrame(index=d.index, columns=[f"eb_{m}" for m in METRICS], dtype=float)
    for _, i in d.groupby([d["season_start"], scope]).groups.items():
        q = d.loc[i]
        for m in PADJ:
            f = rc.fit_gamma_poisson(q[m].to_numpy(float), q["padj_90s"].to_numpy(float))
            eb.loc[i, f"eb_padj_{m}_p90"] = rc.shrink(q[m], q["padj_90s"], f["mu"], f["k"])[0]
        for m, (a, b) in PROPS.items():
            f = rc.fit_beta_binomial(q[a].to_numpy(float), q[b].to_numpy(float))
            eb.loc[i, f"eb_{m}"] = rc.shrink(q[a], q[b], f["mu"], f["k"])[0]
        f = rc.fit_dirichlet(q[list(ZONES.values())].to_numpy(float), q["touches_zone"].to_numpy(float))
        for j, (m, c) in enumerate(ZONES.items()):
            eb.loc[i, f"eb_{m}"] = rc.shrink(q[c], q["touches_zone"], f["mu"][j], f["k"])[0]
    d = pd.concat([d, pd.DataFrame(new), eb], axis=1)
    pct = {f"{m}_lg_pos_pct": ph.percentile_among_regulars(d, f"eb_{m}") for m in METRICS}
    return pd.concat([d, pd.DataFrame(pct)], axis=1)


def role_fits(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    for name, r in RECIPES.items():
        ok = d["macro_pos"].isin([p for p, x in BY_POSITION.items() if name in x])
        d[f"fit_{name}"] = sum(w * (100 - d[_col(k[1:])] if k[0] == "-" else d[_col(k)]) for k, w in r.items()).where(ok)
    d["oop_role"], d["oop_role_fit"], d["oop_role_margin"] = None, np.nan, np.nan
    d["oop_role"] = d["oop_role"].astype(object)
    for p, x in BY_POSITION.items():
        i = d.index[d["macro_pos"].eq(p)]
        v = np.sort(F := d.loc[i, [f"fit_{k}" for k in x]].to_numpy(), axis=1)
        d.loc[i, "oop_role"] = np.array(list(x.values()), dtype=object)[F.argmax(axis=1)]
        d.loc[i, "oop_role_fit"], d.loc[i, "oop_role_margin"] = v[:, -1], v[:, -1] - v[:, -2]
    d["oop_role_status"] = np.select([d["macro_pos"].isna(), d["macro_pos"].eq("CB")], ["position_unresolved", "no_recipe_for_centre_backs"], "scored")
    d["reliable_sample"] = d["min"].ge(REGULAR_MIN).astype(int)
    return d


def diagnostics(d: pd.DataFrame) -> dict:
    r = d[d["reliable_sample"].eq(1) & d["macro_pos"].notna()]
    z = lambda c: r[c] - r.groupby(["season_start", "macro_pos"])[c].transform("mean")
    o = z("opp_poss_pct")
    corr = {m: {"raw": float(z(f"{m}_p90").corr(o, method="spearman")), "padj": float(z(f"padj_{m}_p90").corr(o, method="spearman"))} for m in PADJ}
    fits = [f"fit_{k}" for k in RECIPES]
    a = r[KEY + ["primary_club", "macro_pos", "oop_role", *fits]]
    n = a.merge(a.assign(season_start=a["season_start"] - 1), on=KEY, suffixes=("", "_next"))
    n = n[n["macro_pos"].eq(n["macro_pos_next"]) & n["oop_role"].notna()]
    by = d[d["reliable_sample"].eq(1)].groupby("season_start")
    return {"spearman_with_opponent_possession": corr, "next_season": {
        "pairs": len(n), "spearman": {k: float(n[k].corr(n[f"{k}_next"], method="spearman")) for k in fits}, "same_role": float(n["oop_role"].eq(n["oop_role_next"]).mean())},
        "recoveries": {"mean_padj_p90_by_season": by["padj_recov_p90"].mean().to_dict(), "mean_percentile_by_season": by["padj_recov_p90_lg_pos_pct"].mean().to_dict()},
        "role_counts_regulars": {p: q["oop_role"].value_counts().to_dict() for p, q in r[r["oop_role"].notna()].groupby("macro_pos")}}


def padj_sensitivity(x: pd.DataFrame, t: pd.DataFrame) -> dict:
    """What the possession adjustment does to the role labels: the same recipes on unadjusted rates."""
    raw = role_fits(add_metrics(x.assign(padj_90s=x["exposure_90s"])))
    q = t["reliable_sample"].eq(1) & t["oop_role"].notna()
    top = q & t["opp_poss_pct"].le(42)
    fits = [f"fit_{k}" for k in RECIPES]
    return {"same_role_label": float(t.loc[q, "oop_role"].eq(raw.loc[q, "oop_role"]).mean()), "same_role_label_opp_poss_under_42": float(t.loc[top, "oop_role"].eq(raw.loc[top, "oop_role"]).mean()),
            "spearman_of_fits": {k: float(t.loc[q, k].corr(raw.loc[q, k], method="spearman")) for k in fits},
            "mean_fit_change_opp_poss_under_42": {k: float((t.loc[top, k] - raw.loc[top, k]).mean()) for k in fits}}


def leaders(d: pd.DataFrame, season: int = LAST) -> dict[str, pd.DataFrame]:
    r = d[d["season_start"].eq(season) & d["reliable_sample"].eq(1)]
    c = ["player", "primary_club", "macro_pos", "min"]
    show = {"Pressing FB/WB": (["FB"], "pressing_fb"), "Holding FB/WB": (["FB"], "holding_fb"), "Pressing Midfielder": (["DM_CM"], "pressing_mid"),
            "Screening Midfielder": (["DM_CM"], "screening_mid"), "Dropping DM": (["DM_CM"], "dropping_dm"), "Tracking winger / AM": (["AM_W"], "tracking_att"),
            "Outlet winger / AM": (["AM_W"], "outlet_att"), "Tracking CF": (["CF"], "tracking_att"), "Outlet CF": (["CF"], "outlet_att")}
    return {k: r[r["macro_pos"].isin(p)].nlargest(3, f"fit_{f}")[c + [f"fit_{f}", "opp_poss_pct"]].rename(columns={f"fit_{f}": "fit"}) for k, (p, f) in show.items()}


# ---------------------------------------------------------------------------
def load_inputs(log: set | None = None) -> dict[str, pd.DataFrame]:
    con = va.guarded_connect(log)
    q = lambda s: pd.read_sql(s, con)
    try:
        cols = ", ".join(f"{v} AS {k}" for k, v in (PADJ | OTHER).items())
        return {"stints": q(f"SELECT fbref_player_uid, season_start, league, team, tm_club_id AS club_id, playing_time_min AS min, {cols} FROM fbref_stints"),
                "ps": q("SELECT m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.min, r.macro_pos FROM player_season_master m"
                        " JOIN player_tactical_roles r USING (fbref_player_uid, season_start) ORDER BY 1, 2")}
    finally:
        con.close()


def build(inp: dict[str, pd.DataFrame], d: pd.DataFrame, sensitivity: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    teams = inp["stints"][["season_start", "league", "team", "club_id"]].drop_duplicates()
    poss = possession(d, teams, fixtures())
    x = inp["ps"].merge(player_counts(inp["stints"], poss), on=KEY, how="left", validate="one_to_one")
    t = role_fits(add_metrics(x))
    if sensitivity:
        AUDIT["padj_sensitivity"] = padj_sensitivity(x, t)
    return poss, t


def main() -> None:
    t0, reads = time.time(), set()
    inp, d = load_inputs(reads), load_matches()
    poss, t = build(inp, d, sensitivity=True)
    AUDIT["possession_validation"], AUDIT["oop_diagnostics"] = validate_possession(d), diagnostics(t)
    cov = poss.assign(lg=poss["league"]).groupby(["season_start", "lg"]).agg(teams=("team", "size"), used=("matches_used", "sum"), to_30_june=("matches_to_30_june", "sum"))
    AUDIT["possession_matches"] = {f"{a} {b}": {k: int(v) for k, v in x.items()} for (a, b), x in cov.to_dict("index").items()}
    AUDIT["possession_after_cutoff_dropped"] = int((~d["in_window"]).sum() / 2)
    AUDIT["oop_recipes"], AUDIT["oop_columns_read"] = RECIPES, sorted(f"{a}.{b}" for a, b in reads if b)
    AUDIT["padj_formula"] = "actions / sum over clubs of (minutes / 90 x opp_poss_pct / 50)"
    AUDIT["oop_leaders_2024_25"] = {k: v.to_dict("records") for k, v in leaders(t).items()}
    va.write_tables({"team_season_possession": (poss, "season_start, team"), "player_oop_profile": (t, "fbref_player_uid, season_start")})
    gk.save_audit(AUDIT)
    print(AUDIT["possession_rows"], AUDIT["possession_coverage"], AUDIT["possession_validation"], "dropped after 30 June:", AUDIT["possession_after_cutoff_dropped"])
    print(cov.assign(pct=(100 * cov["used"] / cov["to_30_june"]).round(1))["pct"].unstack().to_string())
    print(pd.DataFrame(AUDIT["oop_diagnostics"]["spearman_with_opponent_possession"]).round(2).to_string())
    print({k: v for k, v in AUDIT["oop_diagnostics"].items() if k != "spearman_with_opponent_possession"})
    print("PAdj sensitivity", AUDIT["padj_sensitivity"])
    for k, v in leaders(t).items():
        print(f"\n{k}\n{v.round(1).to_string(index=False)}")
    print(f"Done in {time.time() - t0:.0f}s: {len(poss)} team-seasons, {len(t)} player-seasons")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main()
