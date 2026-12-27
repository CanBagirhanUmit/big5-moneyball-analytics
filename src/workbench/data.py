"""Reading for the workbench: the bundle in outputs/app_data/ and four report files. No database and no pipeline module is needed.

src.build_app_data writes the bundle. It holds no future price. The contract date of the July 2026 snapshot sits in a file of its own:
contract() reads it for display on 2024-25 cards and nothing computes with it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src import role_recipes as rr

KEY, REG, STALE = rr.KEY, rr.REGULAR_MIN, rr.STALE_DAYS
ROOT = Path(__file__).resolve().parents[2]
APP_DIR, REPORT_DIR = ROOT / "outputs/app_data", ROOT / "outputs/reports"
SEASONS = list(range(rr.LAST, rr.FIRST - 1, -1))
TABLES = {"out": "outfield", "gk": "goalkeepers"}
BUNDLE = [f"{x}.parquet" for x in (*TABLES.values(), "injuries", "gk_minutes", "contracts")] + ["evidence.json"]
REPORTS = {"backtest": "session4_backtest_audit.json", "roles": "tactical_roles_audit.json", "premiums": "transfer_window_premiums.json", "fresh": "backtest_2024_25.json"}
FILES = [*(APP_DIR / x for x in BUNDLE), *(REPORT_DIR / x for x in REPORTS.values())]
OOP_FITS = [f"fit_{k}" for k in rr.OOP_RECIPES]
OOP_PCTS = sorted({f"oop_{rr.oop_col(k.lstrip('-'))}" for r in rr.OOP_RECIPES.values() for k in r})
GK_FITS = {"ball_playing_fit": "Ball-Playing GK", "balanced_fit": "Goalkeeper (Balanced)", "no_nonsense_fit": "No-Nonsense GK", "sweeper_fit": "Sweeper Keeper", "line_holding_fit": "Line-Holding Keeper"}


def season_label(t: int) -> str:
    return f"{t}-{(t + 1) % 100:02d}"


def table(name: str, **k) -> pd.DataFrame:
    return pd.read_parquet(APP_DIR / f"{name}.parquet", **k)


def report(name: str) -> dict:
    return json.loads((REPORT_DIR / REPORTS[name]).read_text(encoding="utf-8"))


def evidence() -> dict:
    """Checks of the app's own rules: the peer signal and the price base of winter fees."""
    return json.loads((APP_DIR / "evidence.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
def season(kind: str, t: int) -> pd.DataFrame:
    """One row per player of the season: roles, fits, percentiles, price, fair value, shots, availability. Goalkeeper roles exist from 900 minutes, their fair values from 2020-21."""
    return table(TABLES[kind], filters=[("season_start", "==", t)]).reset_index(drop=True)


def regular_profiles(kind: str) -> pd.DataFrame:
    """Role inputs of every 900+ minute season, to learn how far a profile usually moves in one year."""
    cols = [*GK_FITS] if kind == "gk" else [*(rr.pct_col(m) for m in rr.METRICS), *OOP_FITS]
    d = table(TABLES[kind], columns=[*KEY, "min", "ip_group", *cols])
    return d[d["min"].ge(REG) & d["ip_group"].notna()].sort_values(KEY).reset_index(drop=True)


def injuries(tm_player_id: float) -> pd.DataFrame:
    return table("injuries", filters=[("player_id", "==", int(tm_player_id))])


def official_minutes(tm_player_id: float, t: int) -> pd.DataFrame:
    """A goalkeeper's Transfermarkt match minutes per season up to `t`. The file starts in 2016-17."""
    return table("gk_minutes", filters=[("player_id", "==", int(tm_player_id)), ("season_start", "<=", t)])


def contract(tm_player_id: float) -> str | None:
    d = table("contracts", filters=[("player_id", "==", int(tm_player_id))])
    return d["contract_until"].iloc[0] if len(d) else None
