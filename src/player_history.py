"""Injury history, career workload and set-piece profile per player-season, plus the pre-21 workload test.

Run:  python -m src.player_history               (~30 s; needs the Session 1 and 2 tables in football.db)

  tm_injuries_clean            merged absence spells of matched players (no overlaps inside a class)
  player_season_injuries       medical days, severe and muscle injuries known on 30 June t+1
  player_career_workload_asof  senior / reserve / youth club minutes up to 30 June t+1, and before the 21st birthday
  player_set_piece_profile     dead-ball against open-play creation, season t only

player_national_performances.csv is never opened: it holds career totals as of September 2025, not seasons.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src import roles_and_conversion as rc
from src import valuation_and_age_curves as va

RAW = va.ROOT / "data/raw/tm_extended"
INJURIES_CSV = RAW / "player_injuries.csv"
PERFORMANCES_CSV = RAW / "player_performances.csv"
AUDIT_JSON = va.REPORT_DIR / "injury_workload_setpiece_audit.json"
KEY, REGULAR_MIN = va.KEY, va.REGULAR_MIN
SNAPSHOT = pd.Timestamp("2025-09-14")       # every open injury implies this date (or the day before) as "today"
DAY = pd.Timedelta(days=1)
AUDIT: dict[str, object] = {}


def say(text: str) -> None:
    print(f"  - {text}", flush=True)


def season_of(dates: pd.Series) -> pd.Series:
    """Season t runs from 1 July t to 30 June t+1."""
    return dates.dt.year - (dates.dt.month < 7)


def july1(year: pd.Series) -> pd.Series:
    return pd.to_datetime(year.astype(int).astype(str) + "-07-01")


# ---------------------------------------------------------------------------
# 1. Injuries
# ---------------------------------------------------------------------------
COVID = {"Corona virus", "Quarantine"}
NON_INJURY = {"Fitness", "Rest"}
ILLNESS = {
    "Ill", "flu", "influenza", "cold", "Fever", "Stomach flu", "infection", "Virus", "stomach problems", "Tonsillitis",
    "heart problems", "angina", "Appendectomy", "Appendicitis", "Abdominal problems", "Intestinal virus", "Mononucleation",
    "pneumonia", "Toothache", "Tooth infection", "Dental surgery", "Food poisoning", "Kidney problems", "bronchitis", "Cancer",
    "Testicular cancer", "Lymphatic cancer", "depression", "Circulation problems", "malaria", "Pneumothorax", "collapsed lung",
    "allergic reaction", "Inflammation of the pancreas", "Kidney stone surgery", "abscess", "Inflammation of the leg skin",
    "Insect bite", "Intestinal surgery", "Blood clots in the lungs", "Blood poisoning", "Vein occlusion", "Shingles", "meningitis",
    "Swine flu", "chickenpox", "Skin disease", "Nerval disease", "Balance disorder", "Cyst on jaw", "tuberculosis", "stroke",
    "Pelvic tumor", "coma", "Cerebral hemorrhage", "Cyst in the lungs", "Kidney tumor", "Splenic infarction", "Varicose vein",
    "Liver transplant", "Liver tumor"}
MUSCLE = (r"muscle|muscular|hamstring|adductor|\bcalf|^thigh problems$|thigh and gluteal|^groin (?:strain|injury|problems)$"
          r"|hip flexor|^strain$|^contracture$|^overstretching$")
NOT_MUSCLE = r"contusion|tendon|ligament|fracture"
SEVERE_DAYS = 60


def classify_reason(reason: pd.Series) -> pd.DataFrame:
    """covid / non_injury / illness by exact label; every other label, including 'unknown injury', is medical."""
    cls = np.select([reason.isin(COVID), reason.isin(NON_INJURY), reason.isin(ILLNESS)], ["covid", "non_injury", "illness"], "medical")
    muscle = reason.str.contains(MUSCLE, case=False) & ~reason.str.contains(NOT_MUSCLE, case=False)
    return pd.DataFrame({"injury_class": cls, "is_muscle": muscle.to_numpy() & (cls == "medical")}, index=reason.index)


def load_injuries(raw: pd.DataFrame, ids: set[int], last_played: pd.DataFrame) -> pd.DataFrame:
    """Dated, de-duplicated source rows of matched players. games_missed is only used to recognise duplicates: it
    cannot be split at 30 June, so it is dropped here and stored nowhere."""
    dup = int(raw.duplicated().sum())
    r = raw.drop_duplicates().drop(columns=["games_missed", "days_missed"])
    r = r[r["player_id"].isin(ids)]
    r["from_date"], r["end_date"] = pd.to_datetime(r["from_date"]), pd.to_datetime(r["end_date"])
    bad = r["from_date"].isna() | (r["from_date"] > SNAPSHOT) | (r["end_date"] < r["from_date"])
    log = {"raw_rows": len(raw), "exact_duplicates_removed": dup, "rows_of_matched_players": len(r), "undatable_rows_dropped": int(bad.sum())}
    r = r[~bad].copy()
    r["season_start"] = season_of(r["from_date"])
    label = pd.to_numeric(r["season_name"].str[:2])
    log["rows_where_season_name_disagrees_with_from_date"] = int((label.where(label > 50, label + 100) + 1900 != r["season_start"]).sum())
    # No end date: still injured on the snapshot date, unless the player has appearances in a later season. Then the
    # record was never closed and ends with its season. Neither choice changes a value capped at that season's cutoff.
    r["end_known"] = r["end_date"].notna().astype(int)
    back = r[r["end_known"].eq(0)].reset_index().merge(last_played, on="player_id")
    back = back.loc[back["last_season"] > back["season_start"], "index"]
    r["end_date"] = r["end_date"].fillna(SNAPSHOT)
    r.loc[back, "end_date"] = july1(r.loc[back, "season_start"] + 1) - DAY
    log |= {"open_ended_rows": int(r["end_known"].eq(0).sum()), "open_ended_but_played_later": len(back)}
    AUDIT["injury_cleaning"] = log
    return pd.concat([r.drop(columns="season_name"), classify_reason(r["injury_reason"])], axis=1).reset_index(drop=True)


def merge_spells(r: pd.DataFrame) -> pd.DataFrame:
    """Union of overlapping [from, end] intervals per player: a day is never counted twice."""
    r = r.sort_values(["player_id", "from_date", "end_date"]).reset_index(drop=True)
    seen = r.groupby("player_id")["end_date"].cummax().groupby(r["player_id"]).shift()
    spell = (seen.isna() | (r["from_date"] > seen)).cumsum()
    return r.groupby(spell).agg(
        player_id=("player_id", "first"), from_date=("from_date", "min"), end_date=("end_date", "max"), end_known=("end_known", "min"),
        reasons=("injury_reason", lambda s: " + ".join(dict.fromkeys(s))), has_muscle_injury=("is_muscle", "max"),
        n_source_rows=("injury_reason", "size")).reset_index(drop=True)


def clean_spells(rows: pd.DataFrame) -> pd.DataFrame:
    s = pd.concat([merge_spells(g).assign(injury_class=c) for c, g in rows.groupby("injury_class")], ignore_index=True)
    s["season_start"] = season_of(s["from_date"])
    s["days_total"] = (s["end_date"] - s["from_date"]).dt.days + 1
    s["has_muscle_injury"] = s["has_muscle_injury"].astype(int)
    s = s.sort_values(["player_id", "from_date", "injury_class"]).reset_index(drop=True)
    AUDIT["injury_cleaning"] |= {
        "rows_by_class": rows["injury_class"].value_counts().to_dict(), "muscle_rows": int(rows["is_muscle"].sum()),
        "source_rows_absorbed_by_merging": int(len(rows) - len(s)), "spells": len(s),
        "double_counted_days_removed": int(((rows["end_date"] - rows["from_date"]).dt.days + 1).sum() - s["days_total"].sum()),
        "class_rule": {"covid": sorted(COVID), "non_injury": sorted(NON_INJURY), "illness": sorted(ILLNESS),
                       "medical": "every other label, including 'unknown injury' and 'surgery'",
                       "muscle (subset of medical)": {"matches": MUSCLE, "unless": NOT_MUSCLE}}}
    return s


def window_days(s: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.Series:
    """Days of each spell inside [lo, hi], both ends included."""
    a, b = s["from_date"].where(s["from_date"] > lo, lo), s["end_date"].where(s["end_date"] < hi, hi)
    return ((b - a).dt.days + 1).clip(lower=0)


INJ_DAYS = ["inj_days_season", "inj_days_prev_2y", "inj_days_prev_3y"]
INJ_METRICS = INJ_DAYS + ["inj_days_season_carryover", "inj_spells_season", "severe_inj_count_prev_3y", "muscle_inj_days_prev_3y",
                          "illness_days_season", "covid_days_season", "non_injury_days_season"]
INJ_RELATIVE = [f"{c}{x}" for c in INJ_DAYS for x in ("_vs_season_mean", "_pct_in_season")]


def season_injuries(ps: pd.DataFrame, spells: pd.DataFrame, muscle: pd.DataFrame, covered: set[int]) -> pd.DataFrame:
    """Everything known on the cutoff 30 June t+1. Windows end there and include season t.

    Days are counted where they fall: an injury from May to August gives its May and June days to season t and the
    rest to t+1 (`inj_days_season_carryover` isolates that rest). An injury *belongs* to the season of its from_date.
    A severe injury counts once it has lasted SEVERE_DAYS by the cutoff, not once it is known to have done so later.
    """
    d = ps[KEY + ["tm_player_id"]].copy()
    d["cut"], d["s1"] = july1(d["season_start"] + 1) - DAY, july1(d["season_start"])
    d["s2"], d["s3"] = july1(d["season_start"] - 1), july1(d["season_start"] - 2)
    known = lambda x: d.merge(x, left_on="tm_player_id", right_on="player_id", suffixes=("", "_spell")).query("from_date <= cut")
    j = known(spells)
    j["day1"], j["day2"], j["day3"] = (window_days(j, j[c], j["cut"]) for c in ("s1", "s2", "s3"))
    med = j[j["injury_class"].eq("medical")].copy()
    med["carry"] = med["day1"].where(med["from_date"] < med["s1"], 0)
    med["new"] = (med["from_date"] >= med["s1"]).astype(int)
    med["severe"] = (med["day3"].gt(0) & window_days(med, med["from_date"], med["cut"]).ge(SEVERE_DAYS)).astype(int)
    out = med.groupby(KEY).agg(inj_days_season=("day1", "sum"), inj_days_prev_2y=("day2", "sum"), inj_days_prev_3y=("day3", "sum"),
                               inj_days_season_carryover=("carry", "sum"), inj_spells_season=("new", "sum"),
                               severe_inj_count_prev_3y=("severe", "sum"))
    m = known(muscle)
    out = out.join(window_days(m, m["s3"], m["cut"]).groupby([m[k] for k in KEY]).sum().rename("muscle_inj_days_prev_3y"), how="outer")
    other = j.pivot_table(index=KEY, columns="injury_class", values="day1", aggfunc="sum")
    for c in ("illness", "covid", "non_injury"):              # a class can be absent, e.g. covid before 2020
        out = out.join(other.get(c, pd.Series(dtype=float, index=other.index[:0])).rename(f"{c}_days_season"), how="outer")
    out = d[KEY + ["tm_player_id"]].merge(out.reset_index(), on=KEY, how="left", validate="one_to_one")
    miss = ~out["tm_player_id"].isin(covered)
    out[INJ_METRICS] = out[INJ_METRICS].fillna(0.0).mask(miss)          # not on file is unknown, never zero
    out["has_injury_record"] = out["tm_player_id"].isin(set(spells["player_id"])).astype(int)
    out["injury_data_missing"] = miss.astype(int)
    # Recording improved over the years, so the same burden is also expressed against the same season's players.
    g = out.groupby("season_start")
    for c in INJ_DAYS:
        out[f"{c}_vs_season_mean"] = out[c] - g[c].transform("mean")
        out[f"{c}_pct_in_season"] = 100 * (g[c].rank() - 0.5) / g[c].transform("count")
    return out


# ---------------------------------------------------------------------------
# 2. Career workload
# ---------------------------------------------------------------------------
YOUTH_TEAM = r"\bU-?(?:1[4-9]|20)\b|Under 1\d|Sub-?(?:1\d|20)\b|Primavera|Berretti|Juniores|Youth"
RESERVE_TEAM = (r"\b(?:U-?|Sub-?)2[1-3]\b| (?:B|C|II|III)(?: \(.*\))?$|Reserves|^Jong |Castilla|Next Gen|Futuro|Mestalla|Promesas"
                r"|Bilbao Athletic|Sevilla Atlético|Barcelona Atlètic|Atlético Madrileño|Las Palmas Atlético|Atlético Malagueño"
                r"|Atlético Levante|Betis Deportivo|Recreativo Granada|Celta Fortuna|Cádiz CF Mirandilla|Deportivo Fabril|Elche Ilicitano"
                r"|Rayo Cantabria|Deportivo Aragón|Oviedo Vetusta|Murcia Imperial|Sporting Atlético|Juniors Salzburg|Juniors OÖ"
                r"|(?:Dynamo|Zenit)[- ]2 |Reserve\b|Amateure| 2$")
YOUTH_COMP = r"\bU-?1\d|Under 1\d|Youth|Primavera|Viareggio|Gambardella|Junior"
RESERVE_COMP = r"Reserve|MLS Next Pro|Revelação"
TIERS = ["senior", "reserve", "youth"]
FIT_THROUGH = 2021                       # weights learned on 2017-21, checked on 2022-24


def team_tier(p: pd.DataFrame) -> np.ndarray:
    """U21/U23 and B teams are a club's reserves; U20 and younger is youth football. A plain club name in a youth or
    reserve competition follows the competition."""
    t, c = p["team_name"], p["competition_name"]
    has = lambda s, rx: s.str.contains(rx, regex=True)
    return np.select([has(t, YOUTH_TEAM), has(t, RESERVE_TEAM), has(c, YOUTH_COMP), has(c, RESERVE_COMP)],
                     ["youth", "reserve", "youth", "reserve"], "senior")


def load_performances(ids: set[int]) -> pd.DataFrame:
    cols = ["player_id", "season_name", "competition_id", "competition_name", "team_id", "team_name", "nb_on_pitch", "goals", "subed_in",
            "subed_out", "minutes_played"]
    p = pd.concat([c[c["player_id"].isin(ids)] for c in pd.read_csv(PERFORMANCES_CSV, usecols=cols, chunksize=400_000, low_memory=False)])
    p = p.rename(columns={"minutes_played": "minutes_per_goal", "nb_on_pitch": "apps"}).reset_index(drop=True)
    split = p["season_name"].str.contains("/")
    yy = pd.to_numeric(p["season_name"].str[:2])
    p["calendar_year"] = (~split).astype(int)
    p["season_start"] = np.where(split, np.where(yy > 50, 1900 + yy, 2000 + yy), pd.to_numeric(p["season_name"].where(~split))).astype(int)
    y = p["season_start"]
    at = lambda a, b, md_a, md_b: pd.to_datetime(np.where(split, a.astype(str) + md_a, b.astype(str) + md_b))
    p["period_from"], p["period_to"] = at(y, y, "-08-01", "-02-01"), at(y + 1, y, "-05-31", "-11-30")
    # First season t whose cutoff (30 June t+1) lies after the last match. "2019" ends in December 2019, so it is
    # history for 2019-20 and not yet for 2018-19, whose cutoff falls in the middle of it.
    p["complete_on"] = at(y + 1, y, "-06-30", "-12-31")
    p["usable_from_season"] = season_of(pd.Series(p["complete_on"]))
    p["tier"] = team_tier(p)
    return p


def minute_weights(q: pd.DataFrame) -> np.ndarray:
    return np.linalg.lstsq(q[["full", "subed_out", "subed_in"]].to_numpy(float), q["true_min"].to_numpy(float), rcond=None)[0]


def rebuild_minutes(p: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """The source column `minutes_played` is minutes per goal, rounded up, and blank without a goal.

    Hybrid: scorers get (minutes per goal - 0.5) x goals; the rest get weights for full matches, matches left early
    and substitute appearances, learned from non-scorers against FBref minutes. One regression for everybody
    overstates players without a goal, because scorers stay on longer.
    """
    p["full"] = p["apps"] - p["subed_in"] - p["subed_out"]
    p["scored"] = p["goals"].gt(0) & p["minutes_per_goal"].notna()
    b = p[p["calendar_year"].eq(0)].merge(stints, on=["player_id", "season_start", "competition_id", "team_id"])
    b = b[b["apps"].eq(b["true_mp"])].copy()
    fit, test = b[b["season_start"] <= FIT_THROUGH], b[b["season_start"] > FIT_THROUGH]
    w_all, w = minute_weights(fit), minute_weights(fit[~fit["scored"]])
    X = lambda q: q[["full", "subed_out", "subed_in"]].to_numpy(float)
    exact = lambda q, half: (q["minutes_per_goal"] - half) * q["goals"]
    options = {"uniform regression": X(test) @ w_all, "hybrid, same regression for non-scorers": np.where(test["scored"], exact(test, 0), X(test) @ w_all),
               "hybrid, non-scorer weights (stored)": np.where(test["scored"], exact(test, 0.5), X(test) @ w)}
    report = {}
    for n, v in options.items():
        e = pd.Series(v - test["true_min"].to_numpy(), index=test.index)
        report[n] = {"mean_abs_error": float(e.abs().mean()), "bias_scorers": float(e[test["scored"]].mean()),
                     "bias_non_scorers": float(e[~test["scored"]].mean())}
    AUDIT["minutes_rebuild"] = {
        "defect": "minutes_played holds minutes per goal, rounded up; blank when goals = 0",
        "weights_non_scorers": dict(zip(["full match", "subbed off", "subbed on"], w.tolist())), "weights_all": w_all.tolist(),
        "fitted_on": f"2017-{FIT_THROUGH}, {len(fit)} league rows with equal appearances in FBref", "tested_on": f"{FIT_THROUGH + 1}-2024, {len(test)} rows",
        "test": report}
    est = pd.Series(np.where(p["scored"], exact(p, 0.5), X(p) @ w), index=p.index)
    p["minutes"] = est.clip(p["apps"], 120 * p["apps"]).where(p["apps"] > 0, 0.0)
    return p


def career_workload(ps: pd.DataFrame, perf: pd.DataFrame, covered: set[int]) -> pd.DataFrame:
    """Cumulative club minutes per tier on the cutoff of season t, and the part played before the 21st birthday.

    The source has season totals. The season in which a player turns 21 is split by the share of its playing period
    (August-May, or February-November) before the birthday; `pre21_senior_min_full_seasons` leaves it out instead.
    """
    d = ps[KEY + ["tm_player_id", "date_of_birth"]].copy()
    d["b21"] = pd.to_datetime(d["date_of_birth"]) + pd.DateOffset(years=21)
    p = perf[perf["apps"] > 0].merge(d.dropna(subset=["tm_player_id"]).drop_duplicates("tm_player_id")[["tm_player_id", "b21"]],
                                     left_on="player_id", right_on="tm_player_id")
    span = (p["period_to"] - p["period_from"]).dt.days
    share = (((p["b21"] - p["period_from"]).dt.days) / span).clip(0, 1)
    p["min21"], p["min21_full"] = p["minutes"] * share, p["minutes"].where(p["period_to"] < p["b21"], 0.0)
    p["estimated"] = p["minutes"].where(~p["scored"], 0.0)
    j = d[KEY + ["tm_player_id"]].merge(p.drop(columns="season_start").assign(played_in=p["season_start"]), on="tm_player_id")
    j = j[j["usable_from_season"] <= j["season_start"]]
    out = d.copy()
    add = lambda name, s: out.merge(s.rename(name).reset_index(), on=KEY, how="left", validate="one_to_one")
    for t in TIERS:
        g = j[j["tier"].eq(t)]
        now = g[g["played_in"].eq(g["season_start"])]
        out = add(f"{t}_min_season", now.groupby(KEY)["minutes"].sum())
        out = add(f"{t}_min_career", g.groupby(KEY)["minutes"].sum())
        out = add(f"{t}_apps_career", g.groupby(KEY)["apps"].sum())
        out = add(f"pre21_{t}_min", g.groupby(KEY)["min21"].sum())
    out = add("pre21_senior_min_full_seasons", j[j["tier"].eq("senior")].groupby(KEY)["min21_full"].sum())
    metrics = [c for c in out if c.endswith(("_season", "_career", "_min", "_full_seasons")) and c not in KEY]
    miss = ~out["tm_player_id"].isin(covered)
    out[metrics] = out[metrics].fillna(0.0).mask(miss)
    pre = [c for c in metrics if c.startswith("pre21")]
    out[pre] = out[pre].mask(out["b21"].isna())
    out = add("first_season_on_file", j.groupby(KEY)["played_in"].min())
    out = add("estimated_minutes_share", j.groupby(KEY)["estimated"].sum() / j.groupby(KEY)["minutes"].sum())
    out["pre21_window_closed"] = (out["b21"] < july1(out["season_start"] + 1)).astype(int)
    out["workload_data_missing"] = miss.astype(int)
    return out.drop(columns=["date_of_birth", "b21"])


# ---------------------------------------------------------------------------
# 3. Set pieces
# ---------------------------------------------------------------------------
SP = {"sca": "sca_sca", "sca_dead": "sca_types_passdead", "gca": "gca_gca", "gca_dead": "gca_types_passdead",
      "passes_dead": "pass_types_dead", "ck": "pass_types_ck", "fk_passes": "pass_types_fk", "throw_ins": "pass_types_ti",
      "ck_in": "corner_kicks_in", "ck_out": "corner_kicks_out", "ck_straight": "corner_kicks_str", "fk_shots": "standard_fk",
      "pk_goals": "performance_pk", "pk_att": "performance_pkatt", "pk_won": "performance_pkwon", "pk_conceded": "performance_pkcon"}
TAKER = {"ck_p90": 1.0, "fk_shots_p90": 0.25, "pk_att": 2}


def percentile_among_regulars(d: pd.DataFrame, col: str) -> pd.Series:
    """0-100, ties at mid-rank, against regulars of the same season, league and position."""
    out, reg = pd.Series(np.nan, index=d.index), d["min"].ge(REGULAR_MIN)
    scope = d["macro_pos"].fillna("ALL")
    for (t, lg, pos), i in d.groupby(["season_start", "primary_league", scope]).groups.items():
        ref = np.sort(d.loc[reg & d["season_start"].eq(t) & d["primary_league"].eq(lg) & (scope.eq(pos) | (pos == "ALL")), col])
        x = d.loc[i, col]
        out[i] = 50 * (np.searchsorted(ref, x, "left") + np.searchsorted(ref, x, "right")) / len(ref)
    return out


def set_piece_profile(ps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Season t only. `dead_ball_sca_share` is shrunk towards the season's position-group share by `k` pseudo-actions
    learned from that season, so one corner in one match does not make a 100% set-piece creator.

    FBref counts throw-ins, goal kicks and kick-offs as dead balls too, so full-backs who take throw-ins have a
    share above zero without taking corners or free kicks.
    """
    s = stints.groupby(KEY)[list(SP)].sum(min_count=1).reset_index()
    d = ps[KEY + ["season_label", "player", "primary_club", "primary_league", "primary_pos", "min", "macro_pos"]].merge(
        s, on=KEY, how="left", validate="one_to_one")
    d["stats_missing"] = d["sca"].isna().astype(int)               # two one-minute rows without an Opta block
    d[list(SP)] = d[list(SP)].fillna(0)
    n = d["min"] / 90
    d["open_play_sca"], d["open_play_gca"] = d["sca"] - d["sca_dead"], d["gca"] - d["gca_dead"]
    rates = {"sca_p90": "sca", "open_play_sca_p90": "open_play_sca", "dead_ball_sca_p90": "sca_dead", "open_play_gca_p90": "open_play_gca",
             "dead_ball_gca_p90": "gca_dead", "ck_p90": "ck", "fk_pass_p90": "fk_passes", "fk_shots_p90": "fk_shots", "throw_in_p90": "throw_ins"}
    for r, c in rates.items():
        d[r] = d[c] / n
    priors, group = [], d["primary_pos"].fillna("MF").str[:2]
    for (t, g), i in d.groupby(["season_start", group]).groups.items():
        f = rc.fit_beta_binomial(d.loc[i, "sca_dead"].to_numpy(float), d.loc[i, "sca"].to_numpy(float))
        d.loc[i, "dead_ball_sca_share"], d.loc[i, "dead_ball_share_reliability"] = rc.shrink(d.loc[i, "sca_dead"], d.loc[i, "sca"], f["mu"], f["k"])
        priors.append({"season": int(t), "group": g, "prior_share": f["mu"], "prior_actions": f["k"]})
    d["set_piece_taker_flag"] = (d["ck_p90"].ge(TAKER["ck_p90"]) | d["fk_shots_p90"].ge(TAKER["fk_shots_p90"])
                                 | d["pk_att"].ge(TAKER["pk_att"])).astype(int)
    d["sca_lg_pos_pct"] = percentile_among_regulars(d, "sca_p90")
    d["open_play_sca_lg_pos_pct"] = percentile_among_regulars(d, "open_play_sca_p90")
    d["open_play_pct_gap"] = d["open_play_sca_lg_pos_pct"] - d["sca_lg_pos_pct"]
    AUDIT["set_piece"] = {"share_priors": priors, "taker_rule": f"any of {TAKER}",
                          "taker_share_of_regulars": float(d.loc[d["min"].ge(REGULAR_MIN), "set_piece_taker_flag"].mean())}
    return d.drop(columns=["primary_pos"])


# ---------------------------------------------------------------------------
# 4. Does heavy senior football before 21 cost anything later?
# ---------------------------------------------------------------------------
BINS, GROUPS = [-1, 1500, 3000, 5000, np.inf], ["<1,500", "1,500-3,000", "3,000-5,000", "5,000+"]
FIRST_OUTCOME = 2018


def robust_fit(y: np.ndarray, X: np.ndarray, cluster: np.ndarray, family: str = "ols", offset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and player-clustered (CR1) covariance of OLS, logit or Poisson quasi-likelihood."""
    b, off = np.zeros(X.shape[1]), 0.0 if offset is None else offset
    if family == "poisson":
        b[0] = np.log(y.sum() / np.exp(off + np.zeros(len(y))).sum())
    for _ in range(1 if family == "ols" else 60):
        eta = X @ b + off
        mu, w = {"ols": lambda: (eta, np.ones(len(y))), "poisson": lambda: (np.exp(eta),) * 2,
                 "logit": lambda: ((m := 1 / (1 + np.exp(-eta))), m * (1 - m))}[family]()
        H = np.linalg.pinv((X * w[:, None]).T @ X)
        step = H @ (X.T @ (y - mu))
        b = b + step
        if np.abs(step).max() < 1e-9:
            break
    eta = X @ b + off
    mu = eta if family == "ols" else np.exp(eta) if family == "poisson" else 1 / (1 + np.exp(-eta))
    code = pd.factorize(cluster)[0]
    G, (n, k) = code.max() + 1, X.shape
    S = np.stack([np.bincount(code, c, G) for c in (X * (y - mu)[:, None]).T], axis=1)
    return b, H @ (S.T @ S) @ H * G / (G - 1) * (n - 1) / (n - k)


def _effect(b: float, v: float, scale=lambda x: x) -> dict:
    from scipy.stats import norm
    se = float(np.sqrt(v))
    return {"effect": float(scale(b)), "ci95": [float(scale(b - 1.96 * se)), float(scale(b + 1.96 * se))], "p": float(2 * norm.sf(abs(b / se)))}


OUTCOMES = {  # name: (column, family, reading)
    "injury_days": ("inj_days", "ols", "medical days per season, difference"),
    "injury_days_ratio": ("inj_days", "poisson", "medical days per season, ratio"),
    "severe_injury": ("severe_new", "logit", "season with a new injury of 60+ days, odds ratio"),
    "senior_minutes": ("senior_min", "ols", "senior club minutes per season, difference"),
    "low_minute_season": ("low_minutes", "logit", "season under 900 senior minutes, dropouts included, odds ratio"),
    "injuries_per_minute": ("new_spells", "poisson", "new medical injuries per minute played, ratio (seasons with minutes)")}


def outcome_panel(ps: pd.DataFrame, spells: pd.DataFrame, perf: pd.DataFrame, work: pd.DataFrame) -> pd.DataFrame:
    """One row per covered player and season 2018-2024 that starts between his 21st and 27th birthday.

    Seasons without any senior appearance stay in with 0 minutes, wherever the player went. Severity uses the real
    length of an injury (an outcome, not a feature); the file ends 75 days after the last season, so 60 is decidable.
    """
    p = ps.dropna(subset=["tm_player_id"]).sort_values(KEY)
    b21 = pd.to_datetime(p["date_of_birth"]) + pd.DateOffset(years=21)
    young = july1(p["season_start"]) < b21                             # Big 5 football before turning 21
    first = p.assign(b21=b21, y=np.log(p["mv_entry_eur"].where(p["mv_entry_eur"] > 0)))
    who = first.groupby("tm_player_id").agg(player=("player", "first"), b21=("b21", "first"), macro_any=("macro_pos", "first"))
    land = first[young].groupby("tm_player_id").agg(macro_pos=("macro_pos", "last"), league=("primary_league", "last"), log_price_u21=("y", "last"),
                                                    landmark_season=("season_start", "last"))
    who = who.join(land)
    w = work[work["workload_data_missing"].eq(0)].dropna(subset=["pre21_senior_min"]).sort_values(KEY).groupby("tm_player_id").last()
    who = who.join(w[["pre21_senior_min", "pre21_senior_min_full_seasons", "pre21_reserve_min", "pre21_youth_min"]], how="inner").reset_index()
    who["landmark"] = who["landmark_season"].notna()
    who["macro_pos"] = who["macro_pos"].fillna(who.pop("macro_any")).fillna("unresolved")
    med = spells[spells["injury_class"].eq("medical")]
    j = who[["tm_player_id", "b21"]].merge(med, left_on="tm_player_id", right_on="player_id")
    before = window_days(j, pd.Series(pd.Timestamp("1970-01-01"), index=j.index), j["b21"] - DAY).groupby(j["tm_player_id"]).sum()
    who["pre21_injury_days"] = who["tm_player_id"].map(before).fillna(0)
    g = who.merge(pd.DataFrame({"season_start": range(FIRST_OUTCOME, 2025)}), how="cross")
    start = july1(g["season_start"])
    g["age"] = (start - (g["b21"] - pd.DateOffset(years=21))).dt.days / 365.25
    g = g[(start >= g["b21"]) & (start < g["b21"] + pd.DateOffset(years=6))].reset_index(drop=True)
    lo, hi = july1(g["season_start"]), july1(g["season_start"] + 1) - DAY
    k = g[["tm_player_id"]].assign(row=g.index, lo=lo, hi=hi).merge(med, left_on="tm_player_id", right_on="player_id")
    new = k["from_date"].between(k["lo"], k["hi"])
    add = lambda s: s.groupby(k["row"]).sum().reindex(g.index, fill_value=0).to_numpy(float)
    g["inj_days"], g["new_spells"] = add(window_days(k, k["lo"], k["hi"])), add(new)
    g["severe_new"] = (add(new & k["days_total"].ge(SEVERE_DAYS)) > 0).astype(float)
    sen = perf[perf["tier"].eq("senior")].groupby(["player_id", "season_start"])["minutes"].sum()
    g["senior_min"] = sen.reindex(pd.MultiIndex.from_frame(g[["tm_player_id", "season_start"]]), fill_value=0).to_numpy(float)
    big5 = p.set_index(["tm_player_id", "season_start"])["min"]
    g["big5_min"] = big5.reindex(pd.MultiIndex.from_frame(g[["tm_player_id", "season_start"]])).fillna(0).to_numpy(float)
    g["low_minutes"], g["no_senior_football"] = g["senior_min"].lt(REGULAR_MIN).astype(float), g["senior_min"].eq(0).astype(float)
    g["group"] = pd.cut(g["pre21_senior_min"], BINS, labels=GROUPS, right=False).astype(str)
    return g


# Controls added to season, age and position. Injuries before 21 are listed apart: they may be a *result* of heavy early
# minutes, so removing them can hide a real effect, while price and league stand for talent and for how closely a
# player's injuries are recorded.
CONTROLS = {"season, age, position": (), "+ price and league at 21": ("price",), "+ injuries before 21": ("health",),
            "+ price, league, injuries and other minutes before 21": ("price", "health", "other_minutes")}


def _design(g: pd.DataFrame, extra: tuple[str, ...]) -> np.ndarray:
    """Season effects and age together also fix the birth cohort (season - age), so neither era nor cohort is free."""
    a = g["age"].to_numpy(float) - 24
    one = lambda s: pd.get_dummies(s).to_numpy(float)[:, 1:]
    X = [np.ones(len(g)), a, a**2, one(g["season_start"]), one(g["macro_pos"])]
    if "price" in extra:
        price = g["log_price_u21"]
        X += [price.fillna(price.mean()) - price.mean(), price.isna().astype(float), one(g["league"].fillna("none"))]
    if "health" in extra:
        X.append(g["pre21_injury_days"] / 100)
    if "other_minutes" in extra:
        X.append((g["pre21_reserve_min"] + g["pre21_youth_min"]) / 1000)
    return np.column_stack(X)


def fit_outcomes(g: pd.DataFrame, extra: tuple[str, ...], exposure: str = "pre21_senior_min") -> dict:
    out, uid = {}, g["tm_player_id"].to_numpy()
    for name, (col, family, reading) in OUTCOMES.items():
        q = g[g["senior_min"] > 0] if name == "injuries_per_minute" else g
        off = np.log(q["senior_min"].to_numpy(float)) if name == "injuries_per_minute" else None
        scale = (lambda x: x) if family == "ols" else np.exp
        Z, u = _design(q, extra), q["tm_player_id"].to_numpy()
        D = np.column_stack([q["group"].eq(x).astype(float) for x in GROUPS[1:]])
        b, V = robust_fit(q[col].to_numpy(float), np.column_stack([Z, D]), u, family, off)
        k = Z.shape[1]
        r = {"reading": reading, "vs_under_1500": {x: _effect(b[k + i], V[k + i, k + i], scale) for i, x in enumerate(GROUPS[1:])}}
        from scipy.stats import chi2
        c, W = b[k:], V[k:, k:]
        r["joint_p_any_group_differs"] = float(chi2.sf(c @ np.linalg.solve(W, c), len(c)))
        b, V = robust_fit(q[col].to_numpy(float), np.column_stack([Z, q[exposure].to_numpy(float) / 1000]), u, family, off)
        r["per_1000_min"] = _effect(b[-1], V[-1, -1], scale)
        out[name] = r | {"player_seasons": len(q), "players": int(len(np.unique(u)))}
    return out


def retention(g: pd.DataFrame) -> dict:
    """Senior minutes at 24-26 minus those at 21-22, for players observed in both windows; dropouts count as 0."""
    a = np.floor(g["age"])
    m = pd.DataFrame({"early": g[a <= 22].groupby("tm_player_id")["senior_min"].mean(), "late": g[a >= 24].groupby("tm_player_id")["senior_min"].mean()}).dropna()
    i = g.drop_duplicates("tm_player_id").set_index("tm_player_id").loc[m.index]
    m = m.join(i[["group", "pre21_senior_min", "macro_pos"]])
    P = pd.get_dummies(m["macro_pos"]).to_numpy(float)
    y, uid = (m["late"] - m["early"]).to_numpy(), m.index.to_numpy()
    b, V = robust_fit(y, np.column_stack([P, m["pre21_senior_min"] / 1000]), uid)
    c, W = robust_fit(y, np.column_stack([P, m["pre21_senior_min"] / 1000, m["early"] / 1000]), uid)
    return {"players": len(m), "by_group": {x: {"players": len(q), "minutes_21_22": float(q["early"].mean()), "minutes_24_26": float(q["late"].mean())}
                                            for x, q in m.groupby("group")},
            "change_per_1000_pre21_min": _effect(b[-1], V[-1, -1]),
            "same_at_equal_minutes_at_21_22": _effect(c[-2], W[-2, -2])}


def describe(g: pd.DataFrame) -> dict:
    return {x: {"players": int(q["tm_player_id"].nunique()), "player_seasons": len(q), "injury_days_per_season": float(q["inj_days"].mean()),
                "severe_injury_rate": float(q["severe_new"].mean()), "senior_minutes": float(q["senior_min"].mean()),
                "low_minute_rate": float(q["low_minutes"].mean()), "no_senior_football_rate": float(q["no_senior_football"].mean()),
                "injuries_per_1000_min": float(1000 * q["new_spells"].sum() / q["senior_min"].sum())} for x in GROUPS for q in [g[g["group"].eq(x)]]}


def pre21_test(panel: pd.DataFrame, ps: pd.DataFrame, work: pd.DataFrame) -> None:
    """Primary cohort: players with Big 5 minutes before 21, followed forward whatever happened next.

    The wide cohort adds players who only reached the Big 5 later. They are in the data *because* their careers went
    well after 21, and they had little senior football before it, so that comparison is biased and only shown as such.
    """
    land = panel[panel["landmark"]]
    in_big5 = land[land["big5_min"] > 0]
    cohorts = {"primary: Big 5 minutes before 21": land, "sensitivity: only seasons with Big 5 minutes": in_big5,
               "wide: every matched player (survivorship bias)": panel}
    out = {"design": pre21_test.__doc__, "limits": "Club football only: national-team minutes are not in the data.", "cohorts": {}}
    for name, g in cohorts.items():
        g = g.reset_index(drop=True)
        out["cohorts"][name] = {"players": int(g["tm_player_id"].nunique()), "player_seasons": len(g), "groups": describe(g),
                                "adjusted": {k: fit_outcomes(g, v) for k, v in CONTROLS.items()}}
    g = land.reset_index(drop=True)
    out["cohorts"]["primary: Big 5 minutes before 21"]["exposure without the split season"] = fit_outcomes(
        g, CONTROLS["+ price, league, injuries and other minutes before 21"], "pre21_senior_min_full_seasons")
    out["retention_within_player"] = retention(land)
    named = ps.loc[ps["player"].isin(["Pedri", "Gavi"]), KEY + ["player", "tm_player_id"]].merge(work, on=KEY).groupby("player").last()
    out["pedri_gavi"] = {n: {"pre21_senior_min": r["pre21_senior_min"], "seasons_that_start_after_21": panel.loc[panel["tm_player_id"].eq(
        r["tm_player_id_x"]), ["season_start", "pre21_injury_days", "inj_days", "senior_min"]].to_dict("records")} for n, r in named.iterrows()}
    out["verdict"] = (
        "Later injuries: the raw link is clear and dose-dependent, but in the primary cohort it is not significant once price and league at 21"
        " are held fixed, so it does not support delayed damage. Injuries before 21 do not explain it. A modest effect cannot be excluded: the"
        " adjusted interval for 5,000+ minutes is wide, and a smaller link remains in the wide cohort, where price at 21 is mostly unknown."
        " Later minutes: the hypothesis is contradicted. Players with heavy early minutes play more, not less, at 21-26.")
    AUDIT["pre21_workload_test"] = out


# ---------------------------------------------------------------------------
# 5. Orchestration
# ---------------------------------------------------------------------------
def load_inputs(log: set | None = None) -> dict[str, pd.DataFrame]:
    con = va.guarded_connect(log)
    q = lambda sql: pd.read_sql(sql, con)
    try:
        return {"ps": q("SELECT m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.primary_pos, m.min,"
                        " m.tm_player_id, m.date_of_birth, m.mv_entry_eur, r.macro_pos FROM player_season_master m"
                        " JOIN player_tactical_roles r USING (fbref_player_uid, season_start) ORDER BY 1, 2"),
                "stints": q("SELECT s.fbref_player_uid, s.season_start, s.comp_id AS competition_id, s.tm_club_id AS team_id, b.tm_player_id AS player_id,"
                            " s.playing_time_min AS true_min, s.playing_time_mp AS true_mp, " + ", ".join(f"s.{v} AS {k}" for k, v in SP.items())
                            + " FROM fbref_stints s LEFT JOIN fbref_tm_bridge b USING (fbref_player_uid)")}
    finally:
        con.close()


def injury_tables(raw: pd.DataFrame, ps: pd.DataFrame, perf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids, on_file = set(ps["tm_player_id"].dropna().astype(int)), set(perf["player_id"])
    last = perf[perf["apps"] > 0].groupby("player_id")["season_start"].max().rename("last_season").reset_index()
    rows = load_injuries(raw, ids, last)
    spells = clean_spells(rows)
    covered = on_file | set(spells["player_id"])
    AUDIT["coverage"] = {"matched_players": len(ids), "covered": len(covered), "not_on_file": len(ids - covered),
                         "covered_without_any_injury_record": len(covered - set(spells["player_id"]))}
    return spells, season_injuries(ps, spells, merge_spells(rows[rows["is_muscle"]]), covered)


def build(inp: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    ps, stints = inp["ps"], inp["stints"]
    ids = set(ps["tm_player_id"].dropna().astype(int))
    perf = rebuild_minutes(load_performances(ids), stints.dropna(subset=["player_id"])[
        ["player_id", "season_start", "competition_id", "team_id", "true_min", "true_mp"]])
    spells, seasons = injury_tables(pd.read_csv(INJURIES_CSV), ps, perf)
    covered = set(perf["player_id"]) | set(spells["player_id"])
    return {"tm_injuries_clean": spells, "player_season_injuries": seasons, "player_career_workload_asof": career_workload(ps, perf, covered), "player_set_piece_profile": set_piece_profile(ps, stints),
            "_perf": perf}


def coverage_report(ps: pd.DataFrame, t: dict[str, pd.DataFrame]) -> None:
    j = ps[KEY + ["player", "primary_club", "min"]].merge(t["player_season_injuries"], on=KEY)
    reg = j[j["min"].ge(REGULAR_MIN)]
    by = lambda q: {int(s): {"player_seasons": len(x), "missing": int(x["injury_data_missing"].sum()), "with_medical_injury": float(x["inj_days_season"].gt(0)[
        x["injury_data_missing"].eq(0)].mean()), "mean_days": float(x["inj_days_season"].mean())} for s, x in q.groupby("season_start")}
    top = reg[reg["season_start"].eq(2024)].nlargest(5, "inj_days_season")
    AUDIT["injury_by_season"] = {"all": by(j), "regulars": by(reg)}
    AUDIT["most_injured_regulars_2024_25"] = top[["player", "primary_club", "min", "inj_days_season", "inj_days_season_carryover", "inj_days_prev_3y",
                                                  "severe_inj_count_prev_3y"]].to_dict("records")
    s = t["player_set_piece_profile"]
    s = s[s["season_start"].eq(2024) & s["min"].ge(REGULAR_MIN)]
    creators = s[s["sca_p90"].ge(s["sca_p90"].quantile(0.75))]          # creators = top quarter of regulars by total SCA per 90
    keep = ["player", "primary_club", "macro_pos", "min", "sca_p90", "open_play_sca_p90", "dead_ball_sca_p90", "dead_ball_sca_share",
            "ck_p90", "sca_lg_pos_pct", "open_play_sca_lg_pos_pct"]
    AUDIT["set_piece"]["most_dependent_creators_2024_25"] = creators.nlargest(5, "dead_ball_sca_share")[keep].to_dict("records")
    AUDIT["set_piece"]["creator_rule"] = "2024-25 regulars in the top quarter of total SCA per 90"
    c = t["player_career_workload_asof"]
    last = c[c["workload_data_missing"].eq(0)].sort_values(KEY).groupby("fbref_player_uid").last()
    AUDIT["workload_coverage"] = {f"players_with_pre21_{x}_minutes": int(last[f"pre21_{x}_min"].gt(0).sum()) for x in TIERS} | {
        "median_share_of_career_minutes_estimated": float(last["estimated_minutes_share"].median())}


def save_audit(sections: dict) -> None:
    old = json.loads(AUDIT_JSON.read_text(encoding="utf-8")) if AUDIT_JSON.exists() else {}
    AUDIT_JSON.write_text(json.dumps(old | sections, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    inp = load_inputs()
    t = build(inp)
    perf = t.pop("_perf")
    say(f"tables built ({time.time() - t0:.0f}s): " + ", ".join(f"{k} {len(v)}" for k, v in t.items()))
    coverage_report(inp["ps"], t)
    pre21_test(outcome_panel(inp["ps"], t["tm_injuries_clean"], perf, t["player_career_workload_asof"]),
               inp["ps"], t["player_career_workload_asof"])
    iso = t["tm_injuries_clean"].assign(**{c: t["tm_injuries_clean"][c].dt.strftime("%Y-%m-%d") for c in ("from_date", "end_date")})
    key = "fbref_player_uid, season_start"
    va.write_tables({"tm_injuries_clean": (iso, "player_id, injury_class, from_date")} | {
        k: (t[k], key) for k in ("player_season_injuries", "player_career_workload_asof", "player_set_piece_profile")})
    save_audit(AUDIT)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
