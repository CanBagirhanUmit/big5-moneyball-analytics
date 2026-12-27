"""Understat shot layer: where a player's chances come from (open play, corners, set pieces, headers).

Run:  python -m src.understat_shots              (~20 s; needs the Session 1 and 2 tables in football.db)

  fbref_understat_bridge    one Understat player_id per matched fbref_player_uid, with the evidence for the link
  player_understat_shots    one row per outfield player-season, shots up to 30 June t+1 only

Everything is on Understat's own xG scale; FBref shots and goals are used to verify identities and nothing else.
The raw .rds files hold early 2025-26 shots. They are dropped in clean_shots() before anything is computed.
"""
from __future__ import annotations

import html
import json
import sys
import time

import numpy as np
import pandas as pd

from src import build_warehouse as bw
from src import player_history as ph
from src import roles_and_conversion as rc
from src import valuation_and_age_curves as va

RAW = va.ROOT / "data/raw/understat"
FILES = [f"{x}_shot_data.rds" for x in ("bundesliga", "epl", "la_liga", "ligue_1", "serie_a")]
APPEARANCES_CSV = va.ROOT / "data/raw/transfermarkt/appearances.csv"
SHOTS_PARQUET = va.ROOT / "data/processed/understat_shots.parquet"       # git-ignored
AUDIT_JSON = va.REPORT_DIR / "understat_setpiece_audit.json"
KEY, REGULAR_MIN = va.KEY, va.REGULAR_MIN
FIRST, LAST = 2017, 2024
RDS_COLS = ["id", "league", "season", "date", "match_id", "player_id", "player", "h_a", "home_away", "home_team", "away_team",
            "situation", "shotType", "result", "xG"]
SITUATIONS = {"OpenPlay", "FromCorner", "SetPiece", "DirectFreekick", "Penalty"}
LEAGUES = {"epl": "GB1", "bundesliga": "L1", "la liga": "ES1", "serie a": "IT1", "ligue 1": "FR1"}
AUDIT: dict[str, object] = {}
say = ph.say


# ---------------------------------------------------------------------------
# 1. Shots
# ---------------------------------------------------------------------------
def _read(name: str) -> pd.DataFrame:
    import pyreadr
    return pyreadr.read_r(str(RAW / name))[None][RDS_COLS]


def read_raw() -> pd.DataFrame:
    from joblib import Parallel, delayed
    return pd.concat(Parallel(len(FILES))(delayed(_read)(f) for f in FILES), ignore_index=True)


def clean_shots(raw: pd.DataFrame) -> pd.DataFrame:
    """Shots of 2017-18 to 2024-25. `in_window` marks those on or before 30 June t+1.

    Own goals are listed under the player who scored them, with his own side and xG 0. They are not shots.
    """
    d = raw[raw["season"].between(FIRST, LAST)].copy()
    d["side"] = d["h_a"].fillna(d["home_away"])                      # the column was renamed from 2022-23 on
    d["date"] = d["date"].str[:10]
    d[["season", "player_id", "match_id", "id"]] = d[["season", "player_id", "match_id", "id"]].astype(int)
    if (not d["side"].isin(["h", "a"]).all() or not set(d["situation"]) <= SITUATIONS or d["id"].duplicated().any()
            or not d["xG"].between(0, 1).all()):
        raise ValueError("unexpected Understat values")
    d["team"] = np.where(d["side"].eq("h"), d["home_team"], d["away_team"])
    d["comp_id"] = d["league"].str.replace("_", " ").str.lower().map(LEAGUES)
    d["name"] = d["player"].map(html.unescape)                       # N&#039;Golo
    d["own_goal"], d["goal"] = d["result"].eq("OwnGoal"), d["result"].eq("Goal")
    d["pen"] = d["situation"].eq("Penalty")
    d["in_window"] = d["date"] <= (d["season"] + 1).astype(str) + "-06-30"
    return d.rename(columns={"season": "season_start", "xG": "xg"}).drop(columns=["h_a", "home_away", "league", "player", "result"])


# ---------------------------------------------------------------------------
# 2. Identity: Understat player_id -> fbref_player_uid
# ---------------------------------------------------------------------------
def learn_clubs(us: pd.DataFrame, fb: pd.DataFrame) -> pd.Series:
    """Understat team -> FBref team by majority vote of players with the same name in the same league and season."""
    v = us.merge(fb, left_on=["season_start", "comp_id", "n"], right_on=["season_start", "comp_id", "n_fbref"])
    v = v.groupby(["us_team", "team"]).size().rename("votes").reset_index().sort_values("votes", ascending=False)
    v["share"] = v["votes"] / v.groupby("us_team")["votes"].transform("sum")
    best = v.drop_duplicates("us_team")
    if len(best) != us["us_team"].nunique() or best["team"].duplicated().any() or best["share"].min() < 0.6:
        raise ValueError("Understat club map is incomplete, ambiguous or not one-to-one")
    AUDIT["club_map"] = {"clubs": len(best), "fbref_clubs": int(fb["team"].nunique()), "lowest_vote_share": float(best["share"].min())}
    return best.set_index("us_team")["team"]


def match_players(shots: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """One-to-one links, each confirmed by shot and goal totals in the same club-seasons.

    FBref's Sh leaves out penalties, so non-penalty shots are compared. Totals here cover the full 2019-20 season like
    FBref's do: they decide who a player is and never reach a feature.
      1 exact name (FBref or Transfermarkt spelling), totals agree
      2 similar name (75+), totals agree
      3 other name, 10+ shots, totals almost identical over every shared club-season
      4 other name, few shots: a shared name part or nobody else left in the club-season, totals identical
    """
    us = shots.assign(np_shot=~shots["own_goal"] & ~shots["pen"]).groupby(["player_id", "season_start", "comp_id", "team"]).agg(
        name=("name", "last"), us_sh=("np_shot", "sum"), us_g=("goal", "sum"), us_og=("own_goal", "sum")).reset_index().rename(columns={"team": "us_team"})
    us["n"] = us["name"].map(bw.norm_name)
    fb = stints.assign(n_fbref=stints["player"].map(bw.norm_name), n_tm=stints["tm_name"].fillna("").map(bw.norm_name), sh=stints["sh"].fillna(0))
    us["team"] = us["us_team"].map(learn_clubs(us, fb))
    p = us.merge(fb, on=["season_start", "team"])
    p["d_sh"], p["d_g"] = (p["us_sh"] - p["sh"]).abs(), (p["us_g"] - p["gls"]).abs()
    c = p.groupby(["player_id", "fbref_player_uid"]).agg(
        understat_name=("name", "last"), fbref_name=("player", "last"), n=("n", "last"), n_fbref=("n_fbref", "last"), n_tm=("n_tm", "last"),
        club_seasons=("season_start", "size"), us_np_shots=("us_sh", "sum"), fbref_shots=("sh", "sum"), shots_diff=("d_sh", "sum"),
        goals_diff=("d_g", "sum")).reset_index()
    c = c[c["club_seasons"].eq(c["player_id"].map(us.groupby("player_id").size()))].copy()      # he was there in every club-season
    c["name_similarity"] = np.maximum(bw.name_similarity(c["n"].tolist(), c["n_fbref"].tolist()), bw.name_similarity(c["n"].tolist(), c["n_tm"].tolist()))
    exact = c["n"].eq(c["n_fbref"]) | c["n"].eq(c["n_tm"])
    share = pd.Series([any(len(x) > 3 for x in set(a.split()) & set(f"{b} {t}".split())) for a, b, t in zip(c["n"], c["n_fbref"], c["n_tm"])], index=c.index)
    off, sh = c["shots_diff"], c["fbref_shots"]
    agree = off.le(np.maximum(4, 0.10 * sh)) & c["goals_diff"].le(2)
    close = off.le(np.maximum(1, 0.03 * sh)) & c["goals_diff"].eq(0) & np.minimum(sh, c["us_np_shots"]).ge(10)
    same = off.eq(0) & c["goals_diff"].eq(0) & sh.ge(1)
    done: list[pd.DataFrame] = []
    free = lambda: ~c["player_id"].isin([i for x in done for i in x["player_id"]]) & ~c["fbref_player_uid"].isin([i for x in done for i in x["fbref_player_uid"]])

    def take(tier: int, method: str, ok: pd.Series) -> None:
        q = c[ok & free()].sort_values(["name_similarity", "shots_diff"], ascending=[False, True])
        rival = q["player_id"].duplicated(keep=False) | q["fbref_player_uid"].duplicated(keep=False)
        AUDIT.setdefault("ambiguous_candidates_left_out", {})[method] = int(rival.sum())
        done.append(q[~rival].assign(match_tier=tier, match_method=method))

    take(1, "exact name", exact & agree)
    take(2, "similar name", c["name_similarity"].ge(75) & agree)
    take(3, "shot totals, 10+ shots", c["name_similarity"].ge(40) & close)
    take(4, "shared name part, same totals", share & same)
    left_us = us[~us["player_id"].isin([i for x in done for i in x["player_id"]]) & us["us_sh"].gt(0)]
    left_fb = fb[~fb["fbref_player_uid"].isin([i for x in done for i in x["fbref_player_uid"]]) & fb["sh"].gt(0)]
    lone = lambda q, who: q.groupby(["season_start", "team"])[who].agg(["size", "first"]).query("size == 1")["first"]
    pairs = pd.concat([lone(left_us, "player_id").rename("player_id"), lone(left_fb, "fbref_player_uid").rename("uid")], axis=1).dropna()
    pairs = set(zip(pairs["player_id"].astype(int), pairs["uid"]))
    only = pd.Series([x in pairs for x in zip(c["player_id"], c["fbref_player_uid"])], index=c.index)
    take(4, "last two left in the club-season, same totals", only & same & c["name_similarity"].ge(50))
    bridge = pd.concat(done).drop(columns=["n", "n_fbref", "n_tm"]).sort_values("fbref_player_uid").reset_index(drop=True)

    rest = us[~us["player_id"].isin(bridge["player_id"])]
    AUDIT["identity"] = {
        "links": len(bridge), "by_method": bridge.groupby(["match_tier", "match_method"]).agg(
            players=("player_id", "size"), mean_shots=("fbref_shots", "mean"), worst_shots_diff=("shots_diff", "max")).reset_index().to_dict("records"),
        "shots_diff_share_of_all": float(bridge["shots_diff"].sum() / bridge["fbref_shots"].sum()), "links_with_identical_shots": float(bridge["shots_diff"].eq(0).mean()),
        "links_with_identical_goals": float(bridge["goals_diff"].eq(0).mean()),
        "links_without_exact_name": bridge[bridge["match_tier"].gt(1)].drop(columns="fbref_player_uid").to_dict("records"),
        "understat_ids_without_link": rest.groupby("player_id").agg(name=("name", "last"), teams=("team", lambda s: ", ".join(sorted(set(s)))), np_shots=("us_sh", "sum"),
                                                                    own_goals=("us_og", "sum")).reset_index().sort_values("np_shots", ascending=False).to_dict("records")}
    return bridge


# ---------------------------------------------------------------------------
# 3. Player-season profile
# ---------------------------------------------------------------------------
def minutes_after_cutoff(ps: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """League minutes a player got after 30 June t+1. Not zero in 2019-20 only.

    Cutting the shots but not the minutes would understate every 2019-20 rate in England, Spain and Italy. Transfermarkt has
    minutes by match; players it lacks for that season get their club's share of late matches.
    """
    late = games[games["date"] > (games["season"] + 1).astype(str) + "-06-30"]
    a = pd.read_csv(APPEARANCES_CSV, usecols=["game_id", "player_id", "minutes_played"])
    a = a.merge(games[["game_id", "season"]], on="game_id")
    a["late"] = a["minutes_played"].where(a["game_id"].isin(late["game_id"]), 0)
    m = a.groupby(["player_id", "season"])[["late", "minutes_played"]].sum()
    k = pd.MultiIndex.from_arrays([ps["tm_player_id"], ps["season_start"]])
    known = pd.Series(m["late"].reindex(k).to_numpy(), index=ps.index)
    side = pd.concat([games[["game_id", "season", f"{s}_club_id"]].set_axis(["game_id", "season", "club"], axis=1) for s in ("home", "away")])
    club = side["game_id"].isin(late["game_id"]).groupby([side["season"], side["club"]]).mean()
    share = pd.Series(club.reindex(pd.MultiIndex.from_arrays([ps["season_start"], ps["club_id"]])).to_numpy(), index=ps.index)
    AUDIT["minutes_after_cutoff"] = {"player_seasons_estimated_from_club_share": int((known.isna() & share.gt(0)).sum())}
    return known.fillna(share * ps["min"]).clip(upper=ps["min"])


SPLITS = {"open_play": "OpenPlay", "corner": "FromCorner", "set_piece_other": "SetPiece", "direct_fk": "DirectFreekick", "pen": "Penalty"}
RATES = ["open_play_xg", "corner_xg", "set_piece_xg", "headed_xg", "headed_shots"]
SHARES = ["us_set_piece_xg_share", "us_corner_xg_share", "us_headed_xg_share"]
PCT = ["us_set_piece_xg_p90", "us_corner_xg_p90", "us_headed_xg_p90"]


def totals(shots: pd.DataFrame) -> pd.DataFrame:
    s = shots[~shots["own_goal"]]
    out = {}

    def put(name: str, q: pd.Series) -> None:
        g = s[q].groupby(["player_id", "season_start"])
        out[f"us_{name}shots"], out[f"us_{name}goals"], out[f"us_{name}xg"] = g.size(), g["goal"].sum(), g["xg"].sum()

    put("", s["xg"].ge(0))
    put("np_", ~s["pen"])
    put("headed_", s["shotType"].eq("Head"))
    for k, v in SPLITS.items():
        put(f"{k}_", s["situation"].eq(v))
    put("set_piece_", s["situation"].isin(["FromCorner", "SetPiece"]))
    np_ = s[~s["pen"]].groupby(["player_id", "season_start"])["xg"]
    out["_sq"] = np_.agg(lambda x: float((x**2).sum()))
    return pd.DataFrame(out).fillna(0).rename(columns={"us_np_xg": "us_npxg"})


def shrunk_shares(d: pd.DataFrame) -> None:
    """Shares of non-penalty xG, shrunk towards the same season and position.

    One 0.6 xG chance says less than ten 0.06 chances, so the sample size is the effective number of shots,
    (sum xG)^2 / sum xG^2. Corner and set-piece shares use one prior strength: a corner share cannot exceed its parent.
    """
    x = d["us_npxg"].to_numpy(float)
    n = np.divide(x**2, d["_sq"].to_numpy(float), out=np.zeros(len(d)), where=x > 0)
    part = lambda c: np.divide(d[c].to_numpy(float), x, out=np.zeros(len(d)), where=x > 0) * n
    corner, other, head = part("us_corner_xg"), part("us_set_piece_other_xg"), part("us_headed_xg")
    d["us_effective_shots"], priors = n, []
    for (t, g), i in d.assign(g=d["macro_pos"].fillna("unresolved")).groupby(["season_start", "g"]).indices.items():
        f = rc.fit_dirichlet(np.column_stack([corner[i], other[i], n[i] - corner[i] - other[i]]), n[i])
        h = rc.fit_beta_binomial(head[i], n[i])
        ix = d.index[i]
        d.loc[ix, "us_corner_xg_share"], d.loc[ix, "us_share_reliability"] = rc.shrink(corner[i], n[i], f["mu"][0], f["k"])
        d.loc[ix, "us_set_piece_xg_share"] = rc.shrink(corner[i] + other[i], n[i], f["mu"][0] + f["mu"][1], f["k"])[0]
        d.loc[ix, "us_headed_xg_share"], d.loc[ix, "us_headed_share_reliability"] = rc.shrink(head[i], n[i], h["mu"], h["k"])
        priors.append({"season": int(t), "position": g, "corner": f["mu"][0], "set_piece": f["mu"][0] + f["mu"][1], "k_set_piece": f["k"],
                       "headed": h["mu"], "k_headed": h["k"], "player_seasons_with_shots": f["n"]})
    AUDIT["share_priors"] = priors


def profile(ps: pd.DataFrame, shots: pd.DataFrame, bridge: pd.DataFrame, late_min: pd.Series) -> pd.DataFrame:
    """`understat_status`
      matched_shots      linked player with shots in the window
      matched_zero       linked player without any: a real zero
      zero_shot_player   no link, but FBref has 0 shots for the season: a real zero, there was nothing to link
      unmatched          FBref has shots (or no shot data) and no link: every metric NULL, understat_data_missing = 1
    """
    d = ps.merge(bridge[["fbref_player_uid", "player_id", "match_tier"]].rename(columns={"player_id": "understat_player_id", "match_tier": "understat_match_tier"}),
                 on="fbref_player_uid", how="left", validate="many_to_one")
    d["us_minutes"], d["us_minutes_after_cutoff"] = d["min"] - late_min.to_numpy(), late_min.to_numpy()
    t = totals(shots[shots["in_window"]])
    full = shots[~shots["own_goal"]].groupby(["player_id", "season_start"]).size()
    k = pd.MultiIndex.from_arrays([d["understat_player_id"], d["season_start"]])
    d["_full"] = pd.Series(full.reindex(k).to_numpy()).fillna(0)
    d = pd.concat([d, t.reindex(k).reset_index(drop=True)], axis=1)
    linked, has = d["understat_player_id"].notna(), d["us_shots"].notna()
    d["understat_status"] = np.select([linked & has, linked, d["sh"].eq(0)], ["matched_shots", "matched_zero", "zero_shot_player"], "unmatched")
    d["understat_data_missing"] = d["understat_status"].eq("unmatched").astype(int)
    gap = d[linked & d["_full"].eq(0) & d["sh"].gt(0)]
    AUDIT["linked_seasons_without_understat_shots"] = {"with_0_fbref_shots": int((linked & d["_full"].eq(0) & d["sh"].eq(0)).sum()), "with_fbref_shots": len(gap),
                                                       "most_fbref_shots": float(gap["sh"].max()) if len(gap) else 0, "only_after_cutoff": int((linked & ~has & d["_full"].gt(0)).sum())}
    ok = d[d["understat_data_missing"].eq(0)].drop(columns="_full").copy()
    ok[t.columns] = ok[t.columns].fillna(0)
    n = ok["us_minutes"].clip(lower=1) / 90
    if (ok["us_minutes"].le(0) & ok["us_shots"].gt(0)).any():
        raise ValueError("shots before the cutoff without minutes before the cutoff")
    for r in RATES:
        ok[f"us_{r}_p90"] = ok[f"us_{r}"] / n
    shrunk_shares(ok)
    for c in PCT:
        ok[f"{c}_lg_pos_pct"] = ph.percentile_among_regulars(ok, c)
    out = d.drop(columns=[*t.columns, "_full"]).join(ok[[c for c in ok if c not in d.columns or c in t.columns]].drop(columns="_sq"))
    return out.drop(columns=["tm_player_id", "club_id", "sh", "gls"])


# ---------------------------------------------------------------------------
# 4. Orchestration
# ---------------------------------------------------------------------------
def load_inputs(log: set | None = None) -> dict[str, pd.DataFrame]:
    con = va.guarded_connect(log)
    q = lambda sql: pd.read_sql(sql, con)
    try:
        inp = {"ps": q("SELECT m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.min, m.sh, m.gls, m.tm_player_id,"
                       " r.macro_pos FROM player_season_master m JOIN player_tactical_roles r USING (fbref_player_uid, season_start) ORDER BY 1, 2"),
               "stints": q("SELECT s.fbref_player_uid, s.season_start, s.comp_id, s.team, s.tm_club_id AS club_id, s.player, s.playing_time_min AS min, s.standard_sh AS sh,"
                           " s.performance_gls AS gls, b.tm_player_name AS tm_name FROM fbref_stints s LEFT JOIN fbref_tm_bridge b USING (fbref_player_uid)")}
    finally:
        con.close()
    g = pd.read_csv(va.GAMES_CSV, usecols=["game_id"] + va.GAME_COLS)
    inp["games"] = g[g["competition_id"].isin(va.BIG5) & g["season"].between(FIRST, LAST)].reset_index(drop=True)
    main = inp["stints"].sort_values("min").drop_duplicates(KEY, keep="last")[KEY + ["club_id"]]
    inp["ps"] = inp["ps"].merge(main, on=KEY, how="left", validate="one_to_one")
    return inp


def missing_matches(shots: pd.DataFrame, games: pd.DataFrame, stints: pd.DataFrame, bridge: pd.DataFrame) -> None:
    """Big 5 matches Transfermarkt has and Understat lacks. Their minutes stay in the rates (at most one match per player)."""
    b = shots.merge(bridge[["player_id", "fbref_player_uid"]], on="player_id").merge(stints, on=["fbref_player_uid", "season_start", "comp_id"])
    ids = b.groupby(["team_x", "club_id"]).size().rename("n").reset_index().sort_values("n").drop_duplicates("team_x", keep="last").set_index("team_x")["club_id"]
    have = set(zip(shots["season_start"], shots["home_team"].map(ids), shots["away_team"].map(ids)))
    names = stints.drop_duplicates("club_id").set_index("club_id")["team"]
    gone = games[[k not in have for k in zip(games["season"], games["home_club_id"], games["away_club_id"])]]
    AUDIT["matches_missing_in_understat"]["list"] = [f"{d} {names[h]} - {names[a]}" for d, h, a in zip(gone["date"], gone["home_club_id"], gone["away_club_id"])]


def season_audit(raw: pd.DataFrame, shots: pd.DataFrame, games: pd.DataFrame) -> None:
    late = shots[~shots["in_window"]]
    m = shots.groupby(["season_start", "comp_id"])["match_id"].nunique().rename("understat")
    m = pd.concat([m, games.groupby(["season", "competition_id"]).size().rename("transfermarkt").rename_axis(["season_start", "comp_id"])], axis=1)
    short = m[m["understat"].ne(m["transfermarkt"])]
    AUDIT["shots"] = {
        "rows_in_files": len(raw), "dropped_before_2017_18": int(raw["season"].lt(FIRST).sum()), "dropped_2025_26": int(raw["season"].gt(LAST).sum()),
        "dropped_after_30_june": len(late), "kept": int(shots["in_window"].sum()), "own_goal_rows_among_kept": int((shots["in_window"] & shots["own_goal"]).sum()),
        "latest_date_by_season": shots[shots["in_window"]].groupby("season_start")["date"].max().to_dict(),
        "shots_by_season": shots[shots["in_window"] & ~shots["own_goal"]].groupby("season_start").size().to_dict(),
        "situation_xg_and_shots": shots[shots["in_window"] & ~shots["own_goal"]].groupby("situation")["xg"].agg(["size", "sum"]).to_dict("index")}
    AUDIT["covid_cutoff_2019_20"] = {
        "matches_after_30_june": int(late["match_id"].nunique()), "by_league": late.groupby("comp_id")["match_id"].nunique().to_dict(),
        "transfermarkt_matches_after_30_june": int((games["date"] > (games["season"] + 1).astype(str) + "-06-30").sum()), "shots_after_30_june": len(late),
        "rule": "Shots have dates, so 2019-20 is cut at 30 June 2020 and minutes are cut with them. fbref_stints and player_performances hold season totals"
                " that cannot be split; they still contain these matches."}
    AUDIT["matches_missing_in_understat"] = {f"{int(t)} {c}": {"understat": int(a), "transfermarkt": int(b)} for (t, c), a, b in short.itertuples()}


def match_rates(t: pd.DataFrame, ps: pd.DataFrame) -> dict:
    d = t.assign(sh=ps["sh"].to_numpy(), ok=t["understat_data_missing"].eq(0), linked=t["understat_player_id"].notna())
    one = lambda q: {"player_seasons": len(q), "covered": float(q["ok"].mean()), "linked_to_understat_id": float(q["linked"].mean()),
                     "linked_among_those_with_fbref_shots": float(q.loc[q["sh"].gt(0), "linked"].mean()), "status": q["understat_status"].value_counts().to_dict()}
    reg = d[d["min"].ge(REGULAR_MIN)]
    return {"all": one(d), "regulars": one(reg), "all_by_season": {int(s): one(q) for s, q in d.groupby("season_start")},
            "regulars_by_season": {int(s): one(q) for s, q in reg.groupby("season_start")},
            "unmatched_regulars": reg.loc[~reg["ok"], KEY + ["player", "primary_club", "min", "sh"]].to_dict("records"),
            "unmatched_with_most_shots": d[~d["ok"]].nlargest(15, "sh")[KEY + ["player", "primary_club", "min", "sh"]].to_dict("records")}


def share_check(t: pd.DataFrame) -> dict:
    """Does the shrunk share predict a regular's raw share next season better than the raw share? Diagnostic only."""
    q, out = t[t["us_npxg"].gt(0) & t["min"].ge(REGULAR_MIN)], {}
    for x in ("set_piece", "corner", "headed"):
        d = q[KEY + [f"us_{x}_xg_share", "us_effective_shots"]].assign(raw=q[f"us_{x}_xg"] / q["us_npxg"])
        n = d.merge(d.assign(season_start=d["season_start"] - 1), on=KEY, suffixes=("", "_next"))
        rmse = lambda p: float(np.sqrt(np.average((n["raw_next"] - p) ** 2, weights=n["us_effective_shots_next"])))
        out[x] = {"pairs": len(n), "rmse_shrunk": rmse(n[f"us_{x}_xg_share"]), "rmse_raw": rmse(n["raw"])}
    return out


HIGH_VOLUME_NPXG = 5.0


def leaders(t: pd.DataFrame, season: int = LAST) -> dict[str, pd.DataFrame]:
    r = t[t["season_start"].eq(season) & t["min"].ge(REGULAR_MIN) & t["understat_data_missing"].eq(0)]
    cb, cf, att = r[r["macro_pos"].eq("CB")], r[r["macro_pos"].eq("CF")], r[r["macro_pos"].isin(["CF", "AM_W"]) & r["us_npxg"].ge(HIGH_VOLUME_NPXG)]
    who, c = ["player", "primary_club", "min"], ["us_corner_xg_p90", "us_corner_xg", "us_set_piece_xg", "us_set_piece_goals", "us_corner_xg_p90_lg_pos_pct"]
    h = ["us_headed_xg_p90", "us_headed_xg", "us_headed_shots", "us_headed_goals", "us_headed_xg_p90_lg_pos_pct"]
    s = ["macro_pos", "us_npxg", "us_set_piece_xg", "us_set_piece_xg_share", "us_corner_xg_share", "us_open_play_xg_p90"]
    return {"CB by corner xG per 90": cb.nlargest(5, "us_corner_xg_p90")[who + c], "CB by set-piece xG": cb.nlargest(5, "us_set_piece_xg")[who + c],
            "CF by headed xG per 90": cf.nlargest(5, "us_headed_xg_p90")[who + h],
            "CF by headed goals": cf.sort_values(["us_headed_goals", "us_headed_xg"], ascending=False).head(5)[who + h],
            f"attackers with {HIGH_VOLUME_NPXG:.0f}+ npxG by set-piece share": att.nlargest(5, "us_set_piece_xg_share")[who + s]}


def save_audit(sections: dict) -> None:
    from src.backtest_and_audit import plain                                  # writes null for NaN; a top-level import would be circular
    old = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.exists() else {}
    AUDIT_JSON.write_text(json.dumps(plain(old | sections), indent=1, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    reads: set = set()
    raw, inp = read_raw(), load_inputs(reads)
    shots = clean_shots(raw)
    say(f"{len(raw):,} shots read, {int(shots['in_window'].sum()):,} in 2017-18 to 2024-25 up to 30 June ({time.time() - t0:.0f}s)")
    season_audit(raw, shots, inp["games"])
    bridge = match_players(shots, inp["stints"])
    say(f"{len(bridge)} Understat players linked ({time.time() - t0:.0f}s)")
    missing_matches(shots, inp["games"], inp["stints"], bridge)
    t = profile(inp["ps"], shots, bridge, minutes_after_cutoff(inp["ps"], inp["games"]))
    AUDIT["match_rate"] = match_rates(t, inp["ps"])
    AUDIT["leaders_2024_25"] = {k: v.to_dict("records") for k, v in leaders(t).items()}
    AUDIT["share_check"] = share_check(t)
    AUDIT["columns_read"] = sorted(f"{a}.{b}" for a, b in reads if b)
    shots[shots["in_window"]].drop(columns="in_window").to_parquet(SHOTS_PARQUET, index=False)
    va.write_tables({"fbref_understat_bridge": (bridge, "fbref_player_uid"), "player_understat_shots": (t, "fbref_player_uid, season_start")})
    save_audit(AUDIT)
    m = AUDIT["match_rate"]
    say(f"covered: {m['all']['covered']:.2%} of {len(t):,} player-seasons, {m['regulars']['covered']:.2%} of regulars")
    for k, v in leaders(t).items():
        print(f"\n{k}\n{v.round(3).to_string(index=False)}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.max_columns", 30)
    main()
