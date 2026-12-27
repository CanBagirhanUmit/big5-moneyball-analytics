"""The data bundle of the Streamlit app: outputs/app_data/, small enough for git and independent of football.db.

Run:  python -m src.build_app_data        (~40 s; last step of a rebuild, needs football.db, data/raw and the Session 4 reports)

  outfield.parquet, goalkeepers.parquet   one row per player-season with the columns the app shows, filters or computes with
  injuries.parquet                        absences up to 30 June 2025 of the players who have a dossier
  gk_minutes.parquet                      Transfermarkt match minutes per season, goalkeepers
  contracts.parquet                       contract date of the July 2026 snapshot, shown on 2024-25 cards and used by nothing
  evidence.json                           two checks of the app's own rules: its peer signal and the price base of winter fees
  manifest.json                           rows, bytes and SHA-256 of the files, and the SHA-256 of the database they came from

football.db is only read. Future prices (target_mv_*) are refused by SQLite and never reach the bundle.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import time
from contextlib import closing

import numpy as np
import pandas as pd

from src import backtest_and_audit as bt
from src import player_history as ph
from src import role_recipes as rr
from src import valuation_and_age_curves as va
from src.workbench import data, logic

LIMIT = 5_000_000                                              # bytes, the whole folder
CONTRACT = "snapshot_contract_expiration_date"
END = "2025-06-30"
XG = ["us_npxg", "us_open_play_xg", "us_corner_xg", "us_set_piece_other_xg", "us_direct_fk_xg", "us_pen_xg", "us_open_play_xg_p90", "us_set_piece_xg_share", "us_headed_xg_p90"]
CAREER = ["senior_min_career", "pre21_senior_min"]
# Shown on dossiers only, and a dossier needs 900+ minutes: empty below that.
OUT_CARD = [*XG, "us_np_goals", *CAREER, "inj_days_season", "inj_days_prev_3y", "ip_role_secondary", *(rr.pct_col(m) for m in rr.METRICS), *data.OOP_PCTS]
GK_CARD = ["inj_days_season", "inj_days_prev_3y"]
SINGLE = [*XG, *CAREER]                                        # stored in single precision: displayed, never computed with


def allowed(contract: bool):
    def authorizer(action, a, b, *_):
        c = (b or "").lower()
        hidden = c.startswith("target_mv") or (c.startswith("snapshot_") or "contract" in c) and not (contract and c == CONTRACT)
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_READ and hidden else sqlite3.SQLITE_OK
    return authorizer


def query(sql: str, contract: bool = False, **k) -> pd.DataFrame:
    with closing(sqlite3.connect(f"file:{va.DB_PATH.as_posix()}?mode=ro", uri=True)) as con:
        con.set_authorizer(allowed(contract))
        return pd.read_sql(sql, con, **k)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
POSSESSION = " LEFT JOIN team_season_possession p ON p.season_start = m.season_start AND p.league = m.primary_league AND p.team = m.primary_club"
WHO = ("m.fbref_player_uid, m.season_start, m.season_label, m.player, m.primary_club, m.primary_league, m.n_clubs, m.min, m.age_june30, m.foot, m.height_in_cm, m.tm_player_id,"
       " m.mv_entry_eur, m.mv_entry_date, m.mv_entry_staleness_days, p.team_poss_pct, p.partial_season, p.last_match, p.matches_season")
ORDER = " ORDER BY m.season_start, m.player, m.fbref_player_uid"


def outfield() -> pd.DataFrame:
    cols = lambda t, names: ", ".join(f"{t}.{c}" for c in names)
    d = query(
        f"SELECT {WHO}, r.macro_pos, r.ip_group, r.ip_role, r.ip_role_fit, r.ip_role_secondary, r.ip_role_borderline, {cols('r', rr.FITS)}, {cols('r', [rr.pct_col(m) for m in rr.METRICS])},"
        f" o.oop_role, o.oop_role_fit, {cols('o', data.OOP_FITS)}, {', '.join(f'o.{c[4:]} AS {c}' for c in data.OOP_PCTS)}, g.role_name AS cluster, g.role_prob AS cluster_prob,"
        " v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur, v.opportunity_gap_log AS gap_log, v.moneyball_tier AS tier,"
        f" {cols('u', [*XG, 'us_np_goals', 'understat_data_missing'])}, s.set_piece_taker_flag, i.inj_days_season, i.inj_days_prev_3y, i.injury_data_missing,"
        f" {cols('w', CAREER)}, w.workload_data_missing"
        " FROM player_season_master m JOIN player_ip_roles r USING (fbref_player_uid, season_start) JOIN player_oop_profile o USING (fbref_player_uid, season_start)"
        " JOIN player_tactical_roles g USING (fbref_player_uid, season_start) JOIN player_understat_shots u USING (fbref_player_uid, season_start)"
        " JOIN player_set_piece_profile s USING (fbref_player_uid, season_start) JOIN player_season_injuries i USING (fbref_player_uid, season_start)"
        " JOIN player_career_workload_asof w USING (fbref_player_uid, season_start) LEFT JOIN player_valuation_oof v USING (fbref_player_uid, season_start)" + POSSESSION + ORDER)
    return trim(d, OUT_CARD)


def goalkeepers() -> pd.DataFrame:
    d = query(
        f"SELECT {WHO}, r.ball_playing_fit, r.balanced_fit, r.no_nonsense_fit, r.sweeper_fit, r.line_holding_fit, r.in_possession_role AS ip_role, r.out_of_possession_role AS oop_role, r.oop_borderline,"
        " r.shot_stopping_pct, r.eb_psxg_pm_p90, r.psxg_pm, r.eb_save_pct, v.fair_value_low_eur, v.fair_value_mid_eur, v.fair_value_high_eur, v.value_gap_log AS gap_log, v.price_position AS tier,"
        " i.inj_days_season, i.inj_days_prev_3y, i.injury_data_missing"
        " FROM gk_season_master m LEFT JOIN gk_roles r USING (fbref_player_uid, season_start) LEFT JOIN gk_valuation_oof v USING (fbref_player_uid, season_start)"
        " LEFT JOIN gk_season_injuries i USING (fbref_player_uid, season_start)" + POSSESSION + ORDER)
    by = {v: k for k, v in data.GK_FITS.items()}
    fit = lambda role: pd.Series([r[by[r[role]]] if isinstance(r[role], str) else np.nan for r in d.to_dict("records")], d.index, float)
    return trim(d.assign(macro_pos="GK", ip_group="GK", ip_role_fit=fit("ip_role"), oop_role_fit=fit("oop_role")), GK_CARD)


def trim(d: pd.DataFrame, card: list[str]) -> pd.DataFrame:
    d[card] = d[card].where(d["min"].ge(rr.REGULAR_MIN))
    return d.astype({c: "float32" for c in SINGLE if c in d})


def side_tables(out: pd.DataFrame, gk: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Injuries, goalkeeper minutes and contracts of the players the app can open, and of nobody else."""
    ids = lambda d, last=False: set(d.loc[d["min"].ge(rr.REGULAR_MIN) & (d["season_start"].eq(rr.LAST) | (not last)), "tm_player_id"].dropna().astype(int))
    pick = lambda t, who: t[t["player_id"].isin(who)].reset_index(drop=True)
    return {
        "injuries": pick(query(f"SELECT player_id, from_date, end_date, reasons, has_muscle_injury, injury_class, season_start FROM tm_injuries_clean WHERE from_date <= '{END}' ORDER BY player_id, from_date DESC, end_date DESC, reasons",
                               parse_dates=["from_date", "end_date"]), ids(out) | ids(gk)),
        "gk_minutes": pick(query(f"SELECT player_id, season_start, total_official_minutes AS minutes FROM tm_season_workload WHERE season_start <= {rr.LAST} ORDER BY 1, 2"), ids(gk)),
        "contracts": pick(query(f"SELECT player_id, substr({CONTRACT}, 1, 10) AS contract_until FROM tm_players WHERE {CONTRACT} IS NOT NULL ORDER BY 1", contract=True), ids(out, True) | ids(gk, True))}


def tables() -> dict[str, pd.DataFrame]:
    out, gk = outfield(), goalkeepers()
    return {"outfield": out, "goalkeepers": gk} | side_tables(out, gk)


# ---------------------------------------------------------------------------
# Evidence for the app's own rules. Same seasons, prices and deals as Session 4; nothing dated after 30 June 2025 is read.
# ---------------------------------------------------------------------------
def peer_signal(out: pd.DataFrame, seasons: list[int] = bt.SIGNAL, end: str = END) -> dict:
    """One-year log price growth of a player minus that of the five peers the app shows (any value tier), 2020-21 to 2023-24."""
    v = query(f"SELECT player_id AS pid, date, market_value_eur AS mv FROM tm_valuations WHERE market_value_eur > 0 AND date <= '{end}'", parse_dates=["date"])
    rows = []
    for t in seasons:
        d = logic.add_value_signal(out[out["season_start"].eq(t)].reset_index(drop=True))
        r = d[d["min"].ge(rr.REGULAR_MIN)]
        nxt = bt.value_at(v, r["tm_player_id"], ph.july1(r["season_start"] + 2) - ph.DAY, after=ph.july1(r["season_start"] + 1) - ph.DAY)
        growth = np.log(nxt["mv"] / r["mv_entry_eur"])
        extra = pd.Series({i: growth[i] - growth[p].mean() for i, p in logic.peer_index(d).items() if p}, dtype=float)
        rows.append(pd.DataFrame({"pid": r["tm_player_id"], "signal": r["signal"], "tier": r["tier"], "young": r["age_june30"].lt(23), "edge": r["peer_edge"], "extra": extra}))
    p = pd.concat(rows, ignore_index=True).dropna(subset=["extra", "edge"])

    def mean(q: pd.DataFrame) -> dict:
        x = q["extra"].to_numpy()
        return bt.bootstrap(q["pid"], lambda i: x[i].mean())[0] | {"n": len(q)}
    up = p["signal"].eq(logic.UP)
    return {"definition": peer_signal.__doc__, "n": len(p), "spearman": float(p["edge"].corr(p["extra"], method="spearman")),
            "by_signal": {k: mean(p[p["signal"].eq(k)]) for k in (logic.UP, logic.LEAN_UP, logic.FLAT, logic.LEAN_DOWN, logic.DOWN)},
            "favoured_up_to_22": mean(p[up & p["young"]]), "strong_value_against_these_peers": mean(p[p["tier"].eq("Strong Value")])}


def winter_base() -> dict:
    """Winter fees 2022-23 to 2024-25 against two prices: the last one before the deal (used for the premium) and the one of the previous 30 June (what the app lists)."""
    d = bt.load()
    bt.load_raw(d)
    t = bt.attach_state(bt.attach_values(bt.clean_transfers(d)[0], d), d)
    t["state"] = bt.states(t)
    t = t[t["window"].eq("Winter") & t["window_season"].between(*bt.PRIMARY) & t["mv_pre"].notna()].reset_index(drop=True)
    t["june"] = bt.value_at(d["values"], t["pid"], pd.to_datetime(t["window_season"].astype(str) + "-06-30"))["mv"]
    out = {}
    for name in ("Healthy regulars", "Fringe / out of favour / injured"):
        q = t[t["state"].isin(bt.SEGMENTS[name]) & t["june"].gt(0)]
        fee, june, pre = (np.log(q[c].to_numpy(float)) for c in ("transfer_fee_eur", "june", "mv_pre"))
        s = bt.bootstrap(q["pid"], lambda i: np.exp([np.median((fee - june)[i]), np.median((fee - pre)[i]), np.median((pre - june)[i])]))
        out[name] = dict(zip(("fee_to_june_price", "fee_to_price_before_deal", "price_before_deal_to_june_price"), s)) | {"n_winter": len(q)}
    return {"definition": winter_base.__doc__, "segments": out}


# ---------------------------------------------------------------------------
def write(t: dict[str, pd.DataFrame], evidence: dict) -> dict:
    data.APP_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in t.items():
        # One dictionary per column suits percentiles and labels, which repeat. Values that hardly repeat are stored byte by byte instead. Both are lossless.
        raw = [c for c in d if d[c].dtype.kind == "f" and d[c].nunique() > 0.5 * d[c].notna().sum()]
        d.to_parquet(data.APP_DIR / f"{name}.parquet", index=False, compression="zstd", compression_level=19, row_group_size=len(d), dictionary_pagesize_limit=4_000_000,
                     use_dictionary=[c for c in d if c not in raw], column_encoding=dict.fromkeys(raw, "BYTE_STREAM_SPLIT"))
    text = lambda x: json.dumps(bt.plain(x), indent=1, ensure_ascii=False)
    (data.APP_DIR / "evidence.json").write_text(text(evidence), encoding="utf-8", newline="\n")
    files = {f"{k}.parquet": {"rows": len(d), "columns": d.shape[1]} for k, d in t.items()}
    for f, x in files.items():
        raw = (data.APP_DIR / f).read_bytes()
        x |= {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    with open(va.DB_PATH, "rb") as f:
        m = {"source": va.DB_PATH.name, "source_sha256": hashlib.file_digest(f, "sha256").hexdigest(), "files": files}
    (data.APP_DIR / "manifest.json").write_text(text(m), encoding="utf-8", newline="\n")
    return m


def main() -> None:
    t0, t = time.time(), tables()
    m = write(t, {"peer_signal": peer_signal(t["outfield"]), "winter_price_base": winter_base()})
    size = sum(f.stat().st_size for f in data.APP_DIR.iterdir())
    for f, x in m["files"].items():
        print(f"{f:22} {x['rows']:>7,} rows {x['columns']:>4} columns {x['bytes'] / 1e6:6.2f} MB")
    print(f"whole folder {size / 1e6:.2f} MB of {LIMIT / 1e6:.0f} MB, {time.time() - t0:.0f} s")
    if size >= LIMIT:
        raise SystemExit("the bundle is over its budget")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
