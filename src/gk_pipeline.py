"""Goalkeeper layer: season master, injuries and dual-axis roles. Parallel to the outfield tables, which are only read.

Run:  python -m src.gk_pipeline        (~30 s; needs the Session 1 tables in football.db)

  gk_season_master     one row per goalkeeper-season 2017-18 to 2024-25, raw + EB-shrunk metrics + `*_lg_pct`
  gk_season_injuries   same rules as player_season_injuries
  gk_roles             900+ minute seasons: In Possession x Out of Possession fit scores, labels, shot-stopping percentile

Sources: keeper tables of 2017-18 to 2023-24 from big5_player_keepers(.adv).rds, 2024-25 from players_data-2024_2025.csv, passing and
touches from the raw FBref file. 2019-20 is cut at 30 June 2020 by subtracting later matches (match-level keeper files).
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src import build_warehouse as bw
from src import player_history as ph
from src import roles_and_conversion as rc
from src import valuation_and_age_curves as va

EXTRA = va.ROOT / "data/raw/fbref_extra"
SEASON_FILE = EXTRA / "players_data-2024_2025.csv"
APPEARANCES_CSV = va.ROOT / "data/raw/transfermarkt/appearances.csv"
AUDIT_JSON = va.REPORT_DIR / "gk_and_oop_audit.json"
KEY, REGULAR_MIN = va.KEY, va.REGULAR_MIN
FIRST, LAST, COVID = 2017, 2024, 2019
COVID_CUT = "2020-06-30"
AUDIT: dict[str, object] = {}
say = ph.say

# Every keeper quantity is kept as a count (or a length total), so stints can be added and late matches subtracted.
GK_COUNTS = ["gk_min", "ga", "og", "sota", "saves", "psxg", "launched_cmp", "launched_att", "gk_passes_att", "throws", "pass_launched",
             "pass_len", "goal_kicks", "goal_kicks_launched", "goal_kick_len", "crosses_faced", "crosses_stopped", "opa", "dist_w"]
RAW_PASS = {"passes_att": "total_att", "passes_cmp": "total_cmp", "short_att": "short_att", "short_cmp": "short_cmp", "medium_att": "medium_att",
            "medium_cmp": "medium_cmp", "long_att": "long_att", "long_cmp": "long_cmp", "pass_tot_dist": "total_totdist",
            "pass_prg_dist": "total_prgdist", "touches": "touches_touches", "touches_def_pen": "touches_def_pen", "touches_def_3rd": "touches_def_3rd",
            "carries_prg_dist": "carries_prgdist", "clr": "defense_clr", "recov": "performance_recov", "err": "defense_err",
            "on_goals_against": "team_success_onga", "on_xg_against": "team_success_xg_onxga"}


# ---------------------------------------------------------------------------
# 1. Sources
# ---------------------------------------------------------------------------
def raw_stints() -> pd.DataFrame:
    """Goalkeeper rows of the raw FBref file (the outfield build drops them)."""
    r = pd.read_csv(bw.FBREF_CSV, sep=";", decimal=",", encoding="utf-8", low_memory=False)
    r = r.rename(columns={c: bw.snake(c) for c in r.columns})
    r = r[r["pos"].eq("GK")].drop_duplicates().reset_index(drop=True).copy()
    if r.duplicated(["season", "league", "team", "player"]).any():
        raise ValueError("duplicate goalkeeper stints")
    r["season_start"] = 2000 + r["season"] // 100
    r["born"] = r["born"].astype("Int64")
    r["n"] = r["player"].map(bw.norm_name)
    num = list(RAW_PASS.values()) + ["playing_time_min", "playing_time_mp", "playing_time_starts"]
    r[num] = r[num].apply(pd.to_numeric)
    known = r.dropna(subset=["born"]).groupby("n")["born"].first()
    r["fbref_player_uid"] = (r["n"].str.replace(" ", "-") + "_" + r["born"].fillna(r["n"].map(known)).astype("string").fillna("na") + "_"
                             + r["nation"].astype("string").str.lower().fillna("na")).astype(object)
    return r


def _pid(url: pd.Series) -> pd.Series:
    return url.str.extract(r"/players/([0-9a-f]{8})")[0]


def keeper_tables() -> pd.DataFrame:
    """One schema for the two season sources. Launch shares become counts; AvgLen becomes a length total."""
    import pyreadr
    k = ["Season_End_Year", "Squad", "Url"]
    a = pyreadr.read_r(str(EXTRA / "big5_player_keepers_adv.rds"))[None]
    b = pyreadr.read_r(str(EXTRA / "big5_player_keepers.rds"))[None][k + ["Player", "Min_Playing", "GA", "SoTA", "Saves"]]
    m = b.merge(a.drop(columns=["Player"]), on=k, how="outer", validate="one_to_one")
    m["season_start"] = m["Season_End_Year"].astype(int) - 1
    m = m[m["season_start"].between(FIRST, LAST - 1)]                      # its 2024-25 rows stop in October 2024
    att = m["Att (GK)_Passes"].fillna(m["Att_Passes"])
    old = pd.DataFrame({
        "season_start": m["season_start"], "team": m["Squad"].astype(str).replace({"M'Gladbach": "Gladbach"}), "gk_name": m["Player"].astype(str),
        "pid": _pid(m["Url"].astype(str)), "gk_min": m["Min_Playing"], "ga": m["GA"], "og": m["OG_Goals"], "sota": m["SoTA"], "saves": m["Saves"],
        "psxg": m["PSxG_Expected"], "launched_cmp": m["Cmp_Launched"], "launched_att": m["Att_Launched"], "gk_passes_att": att, "throws": m["Thr_Passes"],
        "pass_launched": att * m["Launch_percent_Passes"] / 100, "pass_len": att * m["AvgLen_Passes"], "goal_kicks": m["Att_Goal"],
        "goal_kicks_launched": m["Att_Goal"] * m["Launch_percent_Goal"] / 100, "goal_kick_len": m["Att_Goal"] * m["AvgLen_Goal"],
        "crosses_faced": m["Opp_Crosses"], "crosses_stopped": m["Stp_Crosses"], "opa": m["#OPA_Sweeper"], "avg_dist": m["AvgDist_Sweeper"],
        "gk_source": "big5_season_tables"})
    d = pd.read_csv(SEASON_FILE, low_memory=False)
    AUDIT["season_file_2024_25"] = {"max_mp": d.groupby("Comp")["MP"].max().to_dict(), "keepers": int(d["PSxG"].notna().sum())}
    d = d[d["PSxG"].notna()]
    launched = d["Att (GK)"] * d["Launch%"] / 100
    # The file lost FBref's goal-kick block. All passes = keeper passes + goal kicks, and all launches = pass launches + goal-kick launches.
    kicks = (d["Att"] - d["Att (GK)"]).clip(lower=0)
    new = pd.DataFrame({
        "season_start": LAST, "team": d["Squad"].replace({"M'Gladbach": "Gladbach"}), "gk_name": d["Player"], "pid": None, "gk_min": d["Min"], "ga": d["GA"],
        "og": d["OG_stats_keeper_adv"], "sota": d["SoTA"], "saves": d["Saves"], "psxg": d["PSxG"], "launched_cmp": d["Cmp_stats_keeper_adv"],
        "launched_att": d["Att_stats_keeper_adv"], "gk_passes_att": d["Att (GK)"], "throws": d["Thr"], "pass_launched": launched,
        "pass_len": d["Att (GK)"] * d["AvgLen"], "goal_kicks": kicks, "goal_kicks_launched": (d["Att_stats_keeper_adv"] - launched).clip(0, kicks),
        "goal_kick_len": np.nan, "crosses_faced": d["Opp"], "crosses_stopped": d["Stp"], "opa": d["#OPA"], "avg_dist": d["AvgDist"],
        "gk_source": "season_file_2024_25"})
    out = pd.concat([old.astype({"pid": object}), new.astype({"pid": object})], ignore_index=True)
    out["n"] = out["gk_name"].map(bw.norm_name)
    # AvgDist is a mean over defensive actions whose number FBref does not publish: weighted by minutes.
    out["dist_w"] = out["gk_min"].where(out["avg_dist"].notna(), 0) * out["avg_dist"].fillna(0)
    out["dist_min"] = out["gk_min"].where(out["avg_dist"].notna(), 0)
    # A keeper with no launch, cross or sweep has an undefined share, not a missing count.
    zero = out["psxg"].notna()
    for c, base in (("pass_launched", "gk_passes_att"), ("goal_kicks_launched", "goal_kicks"), ("pass_len", "gk_passes_att"), ("goal_kick_len", "goal_kicks")):
        out.loc[zero & out[c].isna() & out[base].eq(0), c] = 0.0
    return out


def attach_keeper_stats(r: pd.DataFrame, k: pd.DataFrame) -> pd.DataFrame:
    """Season + club + name; what is left is paired by season + club + identical minutes (nicknames, transliterations)."""
    cols = ["season_start", "team", "n"]
    k = k.reset_index(drop=True).assign(kid=lambda x: x.index)
    r = r.merge(k[cols + ["kid"]], on=cols, how="left", validate="one_to_one")
    for i in r.index[r["kid"].isna()]:
        c = k[~k["kid"].isin(r["kid"]) & k["season_start"].eq(r.at[i, "season_start"]) & k["team"].eq(r.at[i, "team"])
              & k["gk_min"].eq(r.at[i, "playing_time_min"])]
        if len(c) == 1:
            r.at[i, "kid"] = c["kid"].iloc[0]
    by_name = r["kid"].isin(k.merge(r[cols], on=cols)["kid"])
    r = r.merge(k.drop(columns=cols), on="kid", how="left")
    left = k[~k["kid"].isin(r["kid"]) & k["gk_min"].ge(90)]
    AUDIT["keeper_table_join"] = {"stints": len(r), "by_name": int(by_name.sum()), "by_club_and_minutes": int((r["kid"].notna() & ~by_name).sum()),
                                  "without_keeper_stats": r.loc[r["kid"].isna() | r["psxg"].isna(), ["season_start", "team", "player", "playing_time_min"]].to_dict("records"),
                                  "keeper_rows_left_over_90_min": left[["season_start", "team", "gk_name", "gk_min"]].to_dict("records"),
                                  "max_minutes_difference": float((r["gk_min"] - r["playing_time_min"]).abs().max())}
    return r


# ---------------------------------------------------------------------------
# 2. Transfermarkt link
# ---------------------------------------------------------------------------
def link_transfermarkt(r: pd.DataFrame, con) -> pd.DataFrame:
    """uid -> tm_player_id by name, birth year, club and minutes. No position field is used, so line-ups can verify it."""
    q = lambda s: pd.read_sql(s, con)
    clubs = q("SELECT team, club_id FROM fbref_tm_club_map").set_index("team")["club_id"]
    p = q("SELECT player_id, name, first_name, last_name, birth_year FROM tm_players")
    w = q(f"SELECT player_id, season_start, tm_primary_club_id AS club_id, big5_minutes FROM tm_season_workload WHERE season_start BETWEEN {FIRST} AND {LAST}")
    lu = q("SELECT player_id, season_start, primary_lineup_position AS pos FROM tm_season_lineups")
    p["n1"], p["n2"] = p["name"].map(bw.norm_name), (p["first_name"].fillna("") + " " + p["last_name"].fillna("")).map(bw.norm_name)
    r["club_id"] = r["team"].map(clubs)
    who = r.groupby("fbref_player_uid").agg(n=("n", "first"), born=("born", "first"), min=("playing_time_min", "sum")).reset_index()
    # evidence: seasons where the Transfermarkt player was at that club with the same league minutes
    e = r[["fbref_player_uid", "season_start", "club_id", "playing_time_min"]].merge(w, on=["season_start", "club_id"])
    e["same"] = (e["big5_minutes"] - e["playing_time_min"]).abs().le(5)
    ev = e.groupby(["fbref_player_uid", "player_id"]).agg(club_seasons=("same", "size"), same_min=("same", "sum")).reset_index()
    nm = pd.concat([who.merge(p[["player_id", c]].rename(columns={c: "n"}), on="n")[["fbref_player_uid", "player_id"]] for c in ("n1", "n2")])
    c = pd.concat([nm, ev[["fbref_player_uid", "player_id"]]]).drop_duplicates()
    c = c.merge(who, on="fbref_player_uid").merge(p[["player_id", "name", "n1", "n2", "birth_year"]], on="player_id").merge(
        ev, on=["fbref_player_uid", "player_id"], how="left").fillna({"club_seasons": 0, "same_min": 0})
    c["sim"] = np.maximum(bw.name_similarity(c["n"].tolist(), c["n1"].tolist()), bw.name_similarity(c["n"].tolist(), c["n2"].tolist()))
    c["exact"] = c["n"].eq(c["n1"]) | c["n"].eq(c["n2"])
    by = (c["born"] - c["birth_year"]).abs().astype(float)
    tiers = [(1, "exact name + birth year", c["exact"] & by.eq(0)), (2, "exact name + club, birth year within 1", c["exact"] & by.le(1) & c["club_seasons"].gt(0)),
             (3, "similar name + birth year + club", c["sim"].ge(70) & by.le(1) & c["club_seasons"].gt(0)),
             (4, "birth year + club + same minutes", by.eq(0) & c["same_min"].gt(0) & c["sim"].ge(40))]
    done = pd.DataFrame(columns=["fbref_player_uid", "tm_player_id"])
    parts = []
    for tier, method, ok in tiers:
        t = c[ok & ~c["fbref_player_uid"].isin(done["fbref_player_uid"]) & ~c["player_id"].isin(done["tm_player_id"])]
        t = t.sort_values(["same_min", "club_seasons", "sim"], ascending=False)
        top = t.drop_duplicates("fbref_player_uid")
        second = t[~t.index.isin(top.index)].drop_duplicates("fbref_player_uid").set_index("fbref_player_uid")["same_min"]
        rival = pd.to_numeric(top["fbref_player_uid"].map(second))
        top = top[~(rival.notna() & rival.ge(top["same_min"]))].drop_duplicates("player_id", keep=False)
        parts.append(top.assign(tm_player_id=top["player_id"], match_tier=tier, match_method=method))
        done = pd.concat(parts)
    gk = lu[lu["pos"].notna()].assign(g=lambda x: x["pos"].eq("Goalkeeper")).groupby("player_id")["g"].mean()
    done["lineup_goalkeeper"] = done["tm_player_id"].map(gk)
    names = r.drop_duplicates("fbref_player_uid").set_index("fbref_player_uid")["player"]
    rest = who[~who["fbref_player_uid"].isin(done["fbref_player_uid"])]
    AUDIT["transfermarkt_link"] = {
        "goalkeepers": len(who), "linked": len(done), "by_tier": done.groupby(["match_tier", "match_method"]).size().reset_index(name="n").to_dict("records"),
        "share_whose_lineup_position_is_goalkeeper": float(done["lineup_goalkeeper"].dropna().gt(0.5).mean()), "no_lineup_position": int(done["lineup_goalkeeper"].isna().sum()),
        "lineup_says_outfield": done.loc[done["lineup_goalkeeper"].le(0.5), "name"].tolist(),
        "not_exact": [[names[u], n, int(t)] for u, n, t in done.loc[done["match_tier"].gt(1), ["fbref_player_uid", "name", "match_tier"]].itertuples(index=False)],
        "unlinked": [[names[u], float(m)] for u, m in zip(rest["fbref_player_uid"], rest["min"])]}
    return done[["fbref_player_uid", "tm_player_id", "match_tier", "match_method"]].astype({"tm_player_id": "int64"})


# ---------------------------------------------------------------------------
# 3. 30 June 2020
# ---------------------------------------------------------------------------
def _match_rows(league: str, kind: str) -> pd.DataFrame:
    m = pd.read_csv(EXTRA / f"{league}_M_1st_{kind}_advanced_match_stats.csv", low_memory=False)
    return m[m["Season_End_Year"].between(FIRST + 1, LAST + 1) & m["Match_Date"].le(m["Season_End_Year"].astype(int).astype(str) + "-08-31")]


def keeper_matches(league: str) -> pd.DataFrame:
    """One row per goalkeeper and match, with `w` = his share of the team's keeper stats.

    The French and Italian player files hold defence tables up to 2022-23. Their team files have the keeper stats, and the
    defence rows say who was in goal. Where two keepers played, the match is split by minutes.
    """
    p = _match_rows(league, "keeper_player")
    if league not in ("FRA", "ITA"):
        return p.assign(w=1.0)
    real = p["SoTA_Shot_Stopping"].notna() | p["PSxG_Shot_Stopping"].notna()
    t = _match_rows(league, "keeper_team").drop(columns=["Player", "Player_Href", "Nation", "Age", "Min"])
    t = t[~t["MatchURL"].isin(p.loc[real, "MatchURL"])]
    who = p[p["Pos"].eq("GK") & ~real][["MatchURL", "Team", "Player", "Player_Href", "Min"]]
    t = t.merge(who, on=["MatchURL", "Team"], how="left")
    t["w"] = (t["Min"] / t.groupby(["MatchURL", "Team"])["Min"].transform("sum")).fillna(1.0)
    return pd.concat([p[real].assign(w=1.0), t], ignore_index=True)


def match_counts(m: pd.DataFrame) -> pd.DataFrame:
    """Match rows in the units of GK_COUNTS. Own goals are not listed: they are goals against that no shot on target explains."""
    att = m["Att (GK)_Passes"].fillna(m["Att_Passes"]) if "Att_Passes" in m else m["Att (GK)_Passes"]
    ga, sota, sv = m["GA_Shot_Stopping"], m["SoTA_Shot_Stopping"], m["Saves_Shot_Stopping"]
    v = pd.DataFrame({
        "ga": ga, "og": (ga - (sota - sv)).clip(lower=0), "sota": sota, "saves": sv, "psxg": m["PSxG_Shot_Stopping"], "launched_cmp": m["Cmp_Launched"],
        "launched_att": m["Att_Launched"], "gk_passes_att": att, "throws": m["Thr_Passes"], "pass_launched": att * m["Launch_percent_Passes"] / 100,
        "pass_len": att * m["AvgLen_Passes"], "goal_kicks": m["Att_Goal_Kicks"], "goal_kicks_launched": m["Att_Goal_Kicks"] * m["Launch_percent_Goal_Kicks"] / 100,
        "goal_kick_len": m["Att_Goal_Kicks"] * m["AvgLen_Goal_Kicks"], "crosses_faced": m["Opp_Crosses"], "crosses_stopped": m["Stp_Crosses"],
        "opa": m["Player_NumOPA_Sweeper"]}).fillna(0).mul(m["w"], axis=0)
    has = m["AvgDist_Sweeper"].notna()
    v["dist_w"], v["dist_min"], v["gk_min"] = (m["AvgDist_Sweeper"] * m["Min"]).where(has, 0), m["Min"].where(has, 0), m["Min"]
    return v


def fill_missing(r: pd.DataFrame, matches: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stints the season tables lack are summed from the match files, if those cover the keeper's minutes."""
    r, log = r.copy(), []
    for i in r.index[r["psxg"].isna()]:
        x = r.loc[i]
        m = matches[x["league"][:3]]
        m = m[m["Season_End_Year"].eq(x["season_start"] + 1) & m["Player"].notna()]
        m = m[_pid(m["Player_Href"].astype("string")).eq(x["pid"]).fillna(False).astype(bool) | m["Player"].map(bw.norm_name).eq(x["n"])]
        ok = len(m) > 0 and abs(m["Min"].sum() - x["playing_time_min"]) <= 90
        if ok:
            v = match_counts(m).sum()
            r.loc[i, list(v.index)], r.loc[i, "gk_source"] = v.to_numpy(), "match_files"
        log.append({"season_start": int(x["season_start"]), "team": x["team"], "player": x["player"], "min": float(x["playing_time_min"]),
                    "match_file_min": float(m["Min"].sum()), "filled": bool(ok)})
    AUDIT["keeper_table_join"]["missing_filled_from_match_files"] = log
    return r


def match_variance(matches: dict[str, pd.DataFrame]) -> dict[tuple[str, int], float]:
    """Within-keeper, match-to-match variance per 90 minutes, seasons <= t, matches up to 30 June. England, Spain, Germany."""
    m = pd.concat([matches[x] for x in ("ENG", "ESP", "GER")], ignore_index=True)
    m = m[m["Match_Date"].le(m["Season_End_Year"].astype(int).astype(str) + "-06-30") & m["Min"].gt(0)]
    v = match_counts(m)
    x = pd.DataFrame({"psxg_pm_p90": (v["psxg"] - v["ga"] + v["og"]) / (m["Min"] / 90), "avg_dist": m["AvgDist_Sweeper"], "passes_avg_len": m["AvgLen_Passes"]})
    e, who, out = m["Min"] / 90, [m["Season_End_Year"], m["Player_Href"]], {}
    for c in x:
        ok = x[c].notna() & m["PSxG_Shot_Stopping"].notna()
        ew = e.where(ok)
        mean = (x[c] * ew).groupby(who).transform("sum") / ew.groupby(who).transform("sum")
        ok &= ew.groupby(who).transform("count").ge(5)
        q = ew * (x[c] - mean) ** 2
        for t in range(FIRST, LAST + 1):
            s = ok & m["Season_End_Year"].le(t + 1)
            out[c, t] = float(q[s].sum() / (s.sum() - m[s].groupby(["Season_End_Year", "Player_Href"]).ngroups))
    return out


def late_matches(r: pd.DataFrame, bridge: pd.DataFrame, matches: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Keeper stats after 30 June 2020 per goalkeeper: England, Spain, Italy (France stopped, Germany finished in June).
    Where no player rows exist, Transfermarkt's match minutes name the keeper."""
    m = pd.concat([matches[x][matches[x]["Season_End_Year"].eq(COVID + 1) & matches[x]["Match_Date"].gt(COVID_CUT)] for x in matches], ignore_index=True)
    m["pid"] = _pid(m["Player_Href"].astype("string")).astype(object)
    s = r[r["season_start"].eq(COVID)]
    pid = s.dropna(subset=["pid"]).drop_duplicates("pid").set_index("pid")["fbref_player_uid"]
    m["fbref_player_uid"] = m["pid"].map(pid)
    alias = {"Internazionale": "Inter"}
    lost = m["Player_Href"].isna()
    if lost.any():
        a = pd.read_csv(APPEARANCES_CSV, usecols=["player_id", "player_club_id", "date", "competition_id", "minutes_played"])
        a = a[a["competition_id"].eq("IT1") & a["date"].isin(m.loc[lost, "Match_Date"]) & a["player_id"].isin(bridge["tm_player_id"])]
        a = a.merge(bridge[["tm_player_id", "fbref_player_uid"]], left_on="player_id", right_on="tm_player_id")
        club = s.drop_duplicates("team").set_index("team")["club_id"]
        for i in m.index[lost]:
            c = a[a["player_club_id"].eq(club.get(alias.get(m.at[i, "Team"], m.at[i, "Team"]))) & a["date"].eq(m.at[i, "Match_Date"])]
            if len(c) == 1:
                m.at[i, "fbref_player_uid"], m.at[i, "Min"] = c["fbref_player_uid"].iloc[0], c["minutes_played"].iloc[0]
    v = match_counts(m).assign(fbref_player_uid=m["fbref_player_uid"])
    known = v["fbref_player_uid"].notna()
    AUDIT["covid_cutoff_2019_20"] = {
        "team_matches_after_30_june": int(m.drop_duplicates(["MatchURL", "Team"]).shape[0]), "goalkeeper_rows": len(m), "named_from_transfermarkt": int((lost & known).sum()),
        "rows_split_by_minutes": int(m["w"].lt(1).sum()), "rows_without_a_goalkeeper": int((~known).sum()), "goalkeepers_affected": int(v.loc[known, "fbref_player_uid"].nunique()),
        "latest_date_removed": m["Match_Date"].max(), "minutes_removed": float(v.loc[known, "gk_min"].sum()),
        "fallback": "Passing by length, PrgDist and touches (raw FBref file) are season totals without dates. For 2019-20 they keep the July-August matches,"
                    " with the full-season minutes as denominator, exactly like the outfield tables."}
    return v[known].groupby("fbref_player_uid").sum()


# ---------------------------------------------------------------------------
# 4. Season master
# ---------------------------------------------------------------------------
def season_rows(r: pd.DataFrame, bridge: pd.DataFrame, matches: dict[str, pd.DataFrame]) -> pd.DataFrame:
    r = r.sort_values(KEY + ["playing_time_min", "team"], ascending=[True, True, False, True])
    g = r.groupby(KEY, sort=True)
    d = g.agg(player=("player", "first"), nation=("nation", "first"), born=("born", "first"), primary_club=("team", "first"), primary_league=("league", "first"),
              club_id=("club_id", "first"), n_clubs=("team", "size"), mp=("playing_time_mp", "sum"), starts=("playing_time_starts", "sum"),
              min=("playing_time_min", "sum"), gk_source=("gk_source", "first"))
    d = d.join(g[list(RAW_PASS.values())].sum(min_count=1).set_axis(list(RAW_PASS), axis=1)).join(g[GK_COUNTS + ["dist_min"]].sum(min_count=1)).reset_index()
    d["season_label"] = d["season_start"].astype(str) + "-" + (d["season_start"] % 100 + 1).astype(str).str.zfill(2)
    late = late_matches(r, bridge, matches)
    i = d.index[d["season_start"].eq(COVID) & d["fbref_player_uid"].isin(late.index)]
    d["min_after_cutoff"] = 0.0
    cut = late.loc[d.loc[i, "fbref_player_uid"]].to_numpy()
    d.loc[i, "min_after_cutoff"] = np.minimum(late.loc[d.loc[i, "fbref_player_uid"], "gk_min"].to_numpy(), d.loc[i, "gk_min"].to_numpy(float))
    d[list(late.columns)] = d[list(late.columns)].astype(float)
    d.loc[i, list(late.columns)] = (d.loc[i, list(late.columns)].to_numpy() - cut).clip(min=0)
    d["gk_stats_missing"] = d["psxg"].isna().astype(int)
    d = d.merge(bridge, on="fbref_player_uid", how="left", validate="many_to_one")
    return d


def add_biography(d: pd.DataFrame, con) -> pd.DataFrame:
    q = lambda s: pd.read_sql(s, con)
    bio = q("SELECT player_id AS tm_player_id, name AS tm_name, date_of_birth, height_in_cm, foot FROM tm_players")
    d = d.merge(bio, on="tm_player_id", how="left", validate="many_to_one")
    cut = pd.to_datetime((d["season_start"] + 1).astype(str) + "-06-30")
    dob = pd.to_datetime(d["date_of_birth"])
    d["age_june30"] = ((cut - dob).dt.days / 365.25).round(2)
    d["age_source"] = np.where(dob.notna(), "tm_date_of_birth", "fbref_birth_year")
    d["age_june30"] = d["age_june30"].fillna((d["season_start"] + 1 - d["born"]).astype(float))
    wl = q("SELECT player_id AS tm_player_id, season_start, ucl_minutes, uel_minutes, uecl_minutes FROM tm_season_workload")
    d = d.merge(wl, on=["tm_player_id", "season_start"], how="left", validate="many_to_one")
    # As-of prices only: the last valuation on or before 30 June t+1 (label) and 30 June t (lag). No later price is looked up.
    v = q("SELECT player_id, date, market_value_eur FROM tm_valuations WHERE market_value_eur > 0")
    v["date"] = pd.to_datetime(v["date"]).astype("datetime64[ns]")
    for name, off in (("mv_entry", 1), ("mv_prev", 0)):
        x = d.loc[d["tm_player_id"].notna(), KEY + ["tm_player_id"]].astype({"tm_player_id": "int64"})
        x["cut"] = pd.to_datetime((x["season_start"] + off).astype(str) + "-06-30").astype("datetime64[ns]")
        x = pd.merge_asof(x.sort_values("cut"), v.sort_values("date"), left_on="cut", right_on="date", left_by="tm_player_id", right_by="player_id")
        x[f"{name}_staleness_days"] = (x["cut"] - x["date"]).dt.days
        x.loc[x[f"{name}_staleness_days"] > bw.MAX_ENTRY_STALENESS_DAYS, "market_value_eur"] = np.nan
        x[f"{name}_date"] = x["date"].dt.strftime("%Y-%m-%d").where(x["market_value_eur"].notna())
        x[f"{name}_staleness_days"] = x[f"{name}_staleness_days"].where(x["market_value_eur"].notna())
        d = d.merge(x[KEY + ["market_value_eur", f"{name}_date", f"{name}_staleness_days"]].rename(columns={"market_value_eur": f"{name}_eur"}), on=KEY, how="left", validate="one_to_one")
    return d


# metric -> (numerator, denominator); "90" = keeper minutes / 90 up to the cutoff, "90f" = full-season minutes / 90 (raw FBref totals)
PROPS = {"save_pct": ("saves", "sota"), "crosses_stp_pct": ("crosses_stopped", "crosses_faced"), "launched_cmp_pct": ("launched_cmp", "launched_att"),
         "passes_launch_pct": ("pass_launched", "gk_passes_att"), "goal_kicks_launch_pct": ("goal_kicks_launched", "goal_kicks"), "pass_cmp_pct": ("passes_cmp", "passes_att"),
         "short_med_cmp_pct": ("short_med_cmp", "short_med_att"), "long_cmp_pct": ("long_cmp", "long_att"), "def_pen_touch_share": ("touches_def_pen", "touches"),
         "goal_line_action_share": ("saves", "gk_actions")}
RATES = {"opa_p90": ("opa", "90"), "sota_p90": ("sota", "90"), "gk_passes_att_p90": ("gk_passes_att", "90"), "short_med_att_p90": ("short_med_att", "90f"),
         "long_att_p90": ("long_att", "90f"), "passes_att_p90": ("passes_att", "90f")}
MEANS = {"psxg_pm_p90": ("psxg_pm", "90"), "avg_dist": ("dist_w", "dist_min"), "passes_avg_len": ("pass_len", "gk_passes_att"), "prg_dist_p90": ("pass_prg_dist", "90f")}
PCT_METRICS = [*PROPS, *RATES, *MEANS, "prg_dist_vs_launch"]


def fit_normal(y: np.ndarray, e: np.ndarray, sigma2: float) -> dict:
    """Continuous rate y/e with known sampling variance sigma2 / e: method of moments, k = sigma2 / tau2 prior 90s."""
    ok = e > 0
    y, e = y[ok], e[ok]
    mu = y.sum() / e.sum()
    q = (e * (y / e - mu) ** 2).sum()
    tau2 = (q - (len(y) - 1) * sigma2) / (e.sum() - (e**2).sum() / e.sum())
    k, bound = rc._bounded(sigma2 / tau2 if tau2 > 0 else np.inf)
    return {"mu": float(mu), "k": k, "tau2": float(tau2), "sigma2": float(sigma2), "bound": bound, "n": int(ok.sum())}


def add_metrics(d: pd.DataFrame, sigma2: dict[tuple[str, int], float]) -> pd.DataFrame:
    """Raw metric, EB version (prior from seasons <= t, all leagues), and its percentile among that league-season's regulars."""
    d = d.copy()
    d["short_med_att"], d["short_med_cmp"] = d["short_att"] + d["medium_att"], d["short_cmp"] + d["medium_cmp"]
    d["psxg_pm"] = d["psxg"] - (d["ga"] - d["og"])
    d["gk_actions"] = d["saves"] + d["crosses_stopped"] + d["opa"]
    e90 = {"90": d["gk_min"].fillna(0) / 90, "90f": d["min"] / 90}
    den = lambda x: e90[x] if x in e90 else d[x]
    raw = {m: d[a] / den(b).where(den(b) > 0) for fam in (PROPS, RATES, MEANS) for m, (a, b) in fam.items()}
    raw["opa_p90"], raw["goal_kicks_avg_len"] = raw["opa_p90"], d["goal_kick_len"] / d["goal_kicks"].where(d["goal_kicks"] > 0)
    d = pd.concat([d, pd.DataFrame(raw)], axis=1)
    priors, eb = [], pd.DataFrame(index=d.index, dtype=float)
    for t in range(FIRST, LAST + 1):
        fit, cur = d["season_start"].le(t), d.index[d["season_start"].eq(t)]
        for fam, name in ((PROPS, "beta_binomial"), (RATES, "gamma_poisson"), (MEANS, "normal")):
            for m, (a, b) in fam.items():
                y, e = d[a].fillna(0).astype(float), den(b).fillna(0).astype(float)
                w = e90["90"] if name == "normal" and b != "90f" else e90["90f"]
                if name == "normal":                       # exposure in 90s; y is rescaled to rate x 90s
                    y, e = (d[m] * w).fillna(0).astype(float), w.where(d[m].notna(), 0).astype(float)
                yy, ee = y[fit].to_numpy(), e[fit].to_numpy()
                if name == "normal":
                    # PrgDist has no match data: a sum over long passes, so its variance per 90 is about mean^2 / (long passes per 90).
                    s2 = sigma2.get((m, t)) or (yy.sum() / ee.sum()) ** 2 / (d.loc[fit, "long_att"].sum() / ee.sum())
                    f = fit_normal(yy, ee, s2)
                else:
                    f = {"beta_binomial": rc.fit_beta_binomial, "gamma_poisson": rc.fit_gamma_poisson}[name](yy, ee)
                eb.loc[cur, f"eb_{m}"], eb.loc[cur, f"w_{m}"] = rc.shrink(y[cur], e[cur], f["mu"], f["k"])
                priors.append({"prior_through": t, "metric": m, "family": name, **f})
        # Progressive distance rises with every launch. What remains after launch volume is progression by choice of pass.
        reg = d["season_start"].eq(t) & d["min"].ge(REGULAR_MIN)
        X = lambda q: np.c_[np.ones(len(q)), eb.loc[q, ["eb_passes_launch_pct", "eb_goal_kicks_launch_pct"]].to_numpy()]
        beta = np.linalg.lstsq(X(d.index[reg]), eb.loc[reg, "eb_prg_dist_p90"].to_numpy(), rcond=None)[0]
        eb.loc[cur, "eb_prg_dist_vs_launch"] = eb.loc[cur, "eb_prg_dist_p90"].to_numpy() - X(cur) @ beta
    AUDIT["gk_eb_priors"] = priors
    d = pd.concat([d, eb], axis=1)
    s = d.assign(macro_pos="GK")
    pct = {f"{m}_lg_pct": ph.percentile_among_regulars(s, f"eb_{m}") for m in PCT_METRICS}
    return pd.concat([d, pd.DataFrame(pct)], axis=1).drop(columns=["dist_w", "dist_min"])


# ---------------------------------------------------------------------------
# 5. Dual-axis roles
# ---------------------------------------------------------------------------
# Fit score = weighted mean of percentiles among that season's Big 5 regulars. A minus sign means "low is typical".
RECIPES = {
    "ball_playing_fit": {"short_med_att_p90": 0.25, "short_med_cmp_pct": 0.15, "-passes_launch_pct": 0.20, "-goal_kicks_launch_pct": 0.15,
                         "prg_dist_vs_launch": 0.15, "launched_cmp_pct": 0.10},
    "no_nonsense_fit": {"passes_launch_pct": 0.30, "goal_kicks_launch_pct": 0.25, "passes_avg_len": 0.25, "-short_med_att_p90": 0.20},
    "sweeper_fit": {"opa_p90": 0.50, "avg_dist": 0.30, "crosses_stp_pct": 0.20},
    "line_holding_fit": {"-opa_p90": 0.40, "-avg_dist": 0.30, "goal_line_action_share": 0.30}}
SHOT_STOPPING = {"psxg_pm_p90": 0.70, "save_pct": 0.30}
LABEL_AT = 60.0              # an in-possession profile needs this fit; otherwise the keeper is Balanced
BORDERLINE = 10.0            # out-of-possession fits closer than this are flagged


def season_pct(x: pd.Series, season: pd.Series) -> pd.Series:
    g = x.groupby(season)
    return 100 * (g.rank() - 0.5) / g.transform("count")


def gk_roles(m: pd.DataFrame) -> pd.DataFrame:
    d = m[m["min"].ge(REGULAR_MIN)].reset_index(drop=True)
    names = {k.lstrip("-") for r in [*RECIPES.values(), SHOT_STOPPING] for k in r}
    P = {k: season_pct(d[f"eb_{k}"], d["season_start"]) for k in names}
    mix = lambda r: sum(w * (100 - P[k[1:]] if k[0] == "-" else P[k]) for k, w in r.items())
    out = d[KEY + ["season_label", "player", "primary_club", "primary_league", "min", "age_june30", "gk_stats_missing"]].copy()
    for name, r in RECIPES.items():
        out[name] = mix(r)
    out["balanced_fit"] = 100 - (out["ball_playing_fit"] - out["no_nonsense_fit"]).abs()
    bp, nn = out["ball_playing_fit"], out["no_nonsense_fit"]
    out["in_possession_role"] = np.select([bp.ge(LABEL_AT) & bp.gt(nn), nn.ge(LABEL_AT) & nn.gt(bp)], ["Ball-Playing GK", "No-Nonsense GK"], "Goalkeeper (Balanced)")
    out["out_of_possession_role"] = np.where(out["sweeper_fit"].ge(out["line_holding_fit"]), "Sweeper Keeper", "Line-Holding Keeper")
    out["oop_margin"] = (out["sweeper_fit"] - out["line_holding_fit"]).abs()
    out["oop_borderline"] = out["oop_margin"].lt(BORDERLINE).astype(int)
    out["dual_role"] = out["in_possession_role"] + " / " + out["out_of_possession_role"]
    quality = mix(SHOT_STOPPING)
    out["shot_stopping_pct"] = season_pct(quality, d["season_start"])
    out["shot_stopping_lg_pct"] = season_pct(quality, d["season_label"] + d["primary_league"])
    out["eb_psxg_pm_p90"], out["psxg_pm_p90"], out["psxg_pm"], out["eb_save_pct"] = d["eb_psxg_pm_p90"], d["psxg_pm_p90"], d["psxg_pm"], d["eb_save_pct"]
    for k in names:
        out[f"{k}_season_pct"] = P[k]
    return out


def persistence(m: pd.DataFrame, roles: pd.DataFrame) -> dict:
    """Same keeper one season later: does the EB metric, fit score or label repeat?"""
    d = m[m["min"].ge(REGULAR_MIN)][KEY + ["primary_club"] + [f"eb_{x}" for x in PCT_METRICS]].merge(
        roles[KEY + [*RECIPES, "in_possession_role", "out_of_possession_role", "shot_stopping_pct"]], on=KEY)
    n = d.merge(d.assign(season_start=d["season_start"] - 1), on=KEY, suffixes=("", "_next"))
    num = [c for c in d.select_dtypes("number") if c not in KEY]
    lab = ["in_possession_role", "out_of_possession_role"]
    move = n["primary_club"].ne(n["primary_club_next"])
    return {"pairs": len(n), "pairs_with_a_club_change": int(move.sum()), "spearman": {c: float(n[c].corr(n[f"{c}_next"], method="spearman")) for c in num},
            "spearman_after_club_change": {c: float(n.loc[move, c].corr(n.loc[move, f"{c}_next"], method="spearman")) for c in [*RECIPES, "eb_psxg_pm_p90"]},
            "same_label": {c: float(n[c].eq(n[f"{c}_next"]).mean()) for c in lab},
            "same_label_by_chance": {c: float((n[c].value_counts(normalize=True) * n[f"{c}_next"].value_counts(normalize=True)).sum()) for c in lab}}


# ---------------------------------------------------------------------------
# 6. Orchestration
# ---------------------------------------------------------------------------
def build_master(log: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = va.guarded_connect(log)
    try:
        matches = {x: keeper_matches(x) for x in ("ENG", "ESP", "GER", "ITA", "FRA")}
        r = fill_missing(attach_keeper_stats(raw_stints(), keeper_tables()), matches)
        bridge = link_transfermarkt(r, con)
        d = add_biography(season_rows(r, bridge, matches), con)
    finally:
        con.close()
    return add_metrics(d, match_variance(matches)).sort_values(KEY).reset_index(drop=True), r


def injuries(m: pd.DataFrame) -> pd.DataFrame:
    perf = ph.load_performances(set(m["tm_player_id"].dropna().astype(int)))
    if "season_start" not in perf or "apps" not in perf:
        raise ValueError("unexpected player_performances layout")
    _, t = ph.injury_tables(pd.read_csv(ph.INJURIES_CSV), m, perf)
    AUDIT["gk_injury_cleaning"], AUDIT["gk_injury_coverage"] = {k: v for k, v in ph.AUDIT["injury_cleaning"].items() if k != "class_rule"}, ph.AUDIT["coverage"]
    return t


def coverage(m: pd.DataFrame, r: pd.DataFrame) -> dict:
    reg = m["min"].ge(REGULAR_MIN)
    one = lambda q: {"goalkeeper_seasons": len(q), "keeper_stats": float(q["gk_stats_missing"].eq(0).mean()), "transfermarkt": float(q["tm_player_id"].notna().mean()),
                     "market_value": float(q["mv_entry_eur"].notna().mean()), "previous_market_value": float(q["mv_prev_eur"].notna().mean()), "foot": float(q["foot"].notna().mean())}
    chk = r[r["season_start"].ne(COVID) & r["ga"].notna()]
    return {"all": one(m), "regulars": one(m[reg]), "regulars_by_season": {int(t): one(q) for t, q in m[reg].groupby("season_start")},
            "goals_against_vs_raw_fbref": {"stints": len(chk), "identical": float((chk["ga"] - chk["team_success_onga"]).eq(0).mean()), "worst": float((chk["ga"] - chk["team_success_onga"]).abs().max())}}


def leaders(m: pd.DataFrame, roles: pd.DataFrame, season: int = LAST) -> dict[str, pd.DataFrame]:
    r = roles[roles["season_start"].eq(season)].merge(m[KEY + ["passes_launch_pct", "short_med_att_p90", "opa_p90", "avg_dist", "save_pct"]], on=KEY)
    who = ["player", "primary_club", "min"]
    top = lambda q, by, c: q.nlargest(5, by)[who + c]
    nl = r[r["dual_role"].eq("No-Nonsense GK / Line-Holding Keeper")].assign(combined=lambda x: (x["no_nonsense_fit"] + x["line_holding_fit"]) / 2)
    return {"Ball-Playing GK": top(r, "ball_playing_fit", ["ball_playing_fit", "short_med_att_p90", "passes_launch_pct", "dual_role"]),
            "Sweeper Keeper": top(r, "sweeper_fit", ["sweeper_fit", "opa_p90", "avg_dist", "dual_role"]),
            "Shot-Stopper": top(r, "eb_psxg_pm_p90", ["eb_psxg_pm_p90", "psxg_pm_p90", "psxg_pm", "save_pct", "shot_stopping_pct"]),
            "No-Nonsense / Line-Holding GK": top(nl, "combined", ["combined", "no_nonsense_fit", "line_holding_fit", "passes_launch_pct", "opa_p90"])}


def save_audit(sections: dict) -> None:
    from src.backtest_and_audit import plain                                  # writes null for NaN; a top-level import would be circular
    old = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.exists() else {}
    AUDIT_JSON.write_text(json.dumps(plain(old | sections), indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    t0, reads = time.time(), set()
    m, r = build_master(reads)
    say(f"gk_season_master: {len(m)} rows, {int(m['min'].ge(REGULAR_MIN).sum())} regular seasons ({time.time() - t0:.0f}s)")
    inj = injuries(m)
    roles = gk_roles(m)
    AUDIT["gk_coverage"], AUDIT["gk_persistence"] = coverage(m, r), persistence(m, roles)
    AUDIT["gk_role_recipes"] = {"fit": RECIPES, "shot_stopping": SHOT_STOPPING, "label_at": LABEL_AT, "scope": "percentiles among the season's Big 5 goalkeepers with 900+ minutes"}
    AUDIT["gk_role_counts"] = {int(t): q["dual_role"].value_counts().to_dict() for t, q in roles.groupby("season_start")}
    AUDIT["gk_leaders_2024_25"] = {k: v.to_dict("records") for k, v in leaders(m, roles).items()}
    AUDIT["gk_columns_read"] = sorted(f"{a}.{b}" for a, b in reads if b)
    key = "fbref_player_uid, season_start"
    va.write_tables({"gk_season_master": (m, key), "gk_season_injuries": (inj, key), "gk_roles": (roles, key)})
    save_audit(AUDIT)
    print(json.dumps({k: AUDIT[k] for k in ("keeper_table_join", "transfermarkt_link", "covid_cutoff_2019_20", "gk_coverage", "gk_injury_coverage", "gk_persistence")}, indent=1, ensure_ascii=False, default=float))
    print(roles.groupby("season_start")["in_possession_role"].value_counts().unstack().to_string(), "\n", roles.groupby("season_start")["out_of_possession_role"].value_counts().unstack().to_string())
    for k, v in leaders(m, roles).items():
        print(f"\n{k}\n{v.round(2).to_string(index=False)}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main()
