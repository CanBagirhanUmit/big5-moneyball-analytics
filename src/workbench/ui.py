"""Cached loading and the small pieces every tab uses."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.workbench import charts, data, logic

POOLS = {"Outfield": "out", "Goalkeepers": "gk"}
POSITIONS = {"CB": "Centre-back", "FB": "Full-back / wing-back", "DM_CM": "Defensive / central midfield", "AM": "Attacking midfield (#10)", "W": "Winger", "CF": "Centre-forward"}
ALPHA_NOTE = "The value signal is a **tie-breaker between similar players**, not a buy list. As a stand-alone pick list it lost to simply buying everyone aged 22 or younger (tab 4)."
CREDITS = ("**Data:** season statistics from [FBref](https://fbref.com) (Opta), prices, transfers and injuries from [Transfermarkt](https://www.transfermarkt.com), shots from [Understat](https://understat.com). "
           "The data belongs to its providers. This is a non-commercial, educational portfolio project, not affiliated with or endorsed by them, and its estimates are not financial or transfer advice.")


def stamp() -> float:
    """Part of every cache key, so a rebuilt bundle is picked up."""
    return max(p.stat().st_mtime for p in data.FILES)


@st.cache_data(show_spinner="Loading season…")
def _frame(kind: str, season: int, _: float) -> pd.DataFrame:
    return logic.add_value_signal(data.season(kind, season), gk=kind == "gk")


@st.cache_data(show_spinner=False)
def _reference(kind: str, _: float):
    return logic.self_distances(data.regular_profiles(kind))


@st.cache_data(show_spinner=False)
def _injuries(pid: float, _: float) -> pd.DataFrame:
    return data.injuries(pid)


@st.cache_data(show_spinner=False)
def _official_minutes(pid: float, season: int, _: float) -> pd.DataFrame:
    return data.official_minutes(pid, season)


@st.cache_data(show_spinner=False)
def _contract(pid: float, _: float) -> str | None:
    return data.contract(pid)


@st.cache_data(show_spinner=False)
def _report(name: str, _: float) -> dict:
    return data.report(name)


@st.cache_data(show_spinner=False)
def _evidence(_: float) -> dict:
    return data.evidence()


def evidence() -> dict:
    return _evidence(stamp())


def frame(kind: str, season: int) -> pd.DataFrame:
    return _frame(kind, season, stamp())


def reference(kind: str):
    return _reference(kind, stamp())


def injuries(pid) -> pd.DataFrame:
    return _injuries(-1.0 if pd.isna(pid) else float(pid), stamp())


def official_minutes(pid, season: int) -> pd.DataFrame:
    return _official_minutes(-1.0 if pd.isna(pid) else float(pid), season, stamp())


def contract(pid) -> str | None:
    return None if pd.isna(pid) else _contract(float(pid), stamp())


def report(name: str) -> dict:
    return _report(name, (data.REPORT_DIR / data.REPORTS[name]).stat().st_mtime)


def signal_note() -> str:
    """What the app's own signal was worth, and why the backtest figure is another comparison."""
    e, m = evidence()["peer_signal"], report("backtest")["alpha_backtest"]["outfield"]["matched_controls"]["all"]
    up, young, a, new = e["by_signal"][logic.UP], e["favoured_up_to_22"], m["mean_log"], report("fresh")["second_test"]["result"]
    return (f"**What this signal was worth:** from 2020-21 to 2023-24, players marked '{logic.UP}' grew {up['value']:+.3f} log points more in a year than the same five peers ({up['ci95'][0]:.3f} to {up['ci95'][1]:.3f}, n = {up['n']}). "
            f"The fresh test on 2024-25 picks gave {new['value']:+.3f} ({new['ci95'][0]:.3f} to {new['ci95'][1]:.3f}, n = {new['n']}). "
            f"Up to age 22 it was {young['value']:+.3f} and undecided ({young['ci95'][0]:.3f} to {young['ci95'][1]:.3f}, n = {young['n']}). "
            f"The backtest figure of {a['value']:+.3f} is a different comparison: Strong Value players against peers the model did **not** call undervalued, who also cost more (the players were {-100 * math.expm1(m['balance_log_price']):.0f}% cheaper on average).")


def gk_note() -> str:
    b = report("backtest")
    rho, r = b["alpha_backtest"]["goalkeepers"]["spearman_gap_growth_within_season"], b["repeatability"]["continuous"]
    return (f"**Goalkeeper prices: context only.** The valuation gap had zero out-of-sample link to next year's price (Spearman {rho['value']:.2f}, n = {rho['n']}), so no value signal is shown. "
            f"Shot-stopping repeats poorly too: PSxG+/- correlates {r['GK psxg_pm_p90']['all']['value']:.2f} with next season, passing style {r['GK passes_launch_pct']['all']['value']:.2f}.")


# ---------------------------------------------------------------------------
def colours() -> dict:
    return charts.PALETTE["dark" if st.context.theme.type == "dark" else "light"]


def plot(fig, key: str, alt: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, alt=alt)


def eur(v) -> str:
    return "n/a" if pd.isna(v) else f"€{v / 1e6:.0f}m" if v >= 99.5e6 else f"€{v / 1e6:.1f}m" if v >= 1e6 else f"€{v / 1e3:.0f}k"


def pct(v, sign: bool = True) -> str:
    return "n/a" if pd.isna(v) else f"{v:+.0f}%" if sign and round(v) else f"{v:.0f}%"


def ci(lo, hi) -> str:
    return f"[{pct(lo)}, {pct(hi)}]"


def price_flag(d: pd.DataFrame) -> pd.Series:
    """Text of the price-age column: a warning past 180 days."""
    return pd.Series([("no price" if pd.isna(x) else f"⚠ {x:.0f} days old" if s else "current") for x, s in zip(d["mv_entry_staleness_days"], d["stale"])], index=d.index)


def stale_warning(row: pd.Series) -> None:
    if row["stale"]:
        st.warning(f"**Stale price.** Transfermarkt last updated this price {row['mv_entry_staleness_days']:.0f} days before 30 June ({str(row['mv_entry_date'])[:10]}). "
                   "The gap to fair value mostly shows the missing update, so no value signal is given.", icon="⚠️")


def possession_note(row: pd.Series) -> str:
    note = f"{row['primary_club']} had {row['team_poss_pct']:.0f}% of the ball (touch share)"
    return note + (f"; {row['season_label']} is a partial season, matches up to {pd.Timestamp(row['last_match']):%d %b %Y}" if row["partial_season"] else "")


def set_player(prefix: str, pool: str, season: int, uid: str) -> None:
    st.session_state.update({f"{prefix}_pool": pool, f"{prefix}_season": season, f"{prefix}_player": uid})


def pick_player(prefix: str, default: str = "Florian Wirtz") -> tuple[str, int, pd.DataFrame, pd.Series]:
    """Pool, season and player selectors. Only players with 900+ minutes have role fits, so only they are listed."""
    a, b, c = st.columns([1.2, 1, 3])
    st.session_state.setdefault(f"{prefix}_pool", "Outfield")
    pool = a.segmented_control("Player pool", list(POOLS), key=f"{prefix}_pool", required=True)
    season = b.selectbox("Season", data.SEASONS, format_func=data.season_label, key=f"{prefix}_season")
    kind = POOLS[pool]
    d = frame(kind, season)
    r = d[d["min"].ge(data.REG) & d["ip_role"].notna()].set_index("fbref_player_uid")
    names, key = (r["player"] + " · " + r["primary_club"]).to_dict(), f"{prefix}_player"
    if st.session_state.get(key) not in names:
        wanted = r.index[r["player"].eq("David Raya" if kind == "gk" else default)]
        st.session_state[key] = wanted[0] if len(wanted) else r["mv_entry_eur"].fillna(0).idxmax()
    uid = c.selectbox("Player (900+ minutes, type to search)", list(names), format_func=names.get, key=key)
    return kind, season, d, d[d["fbref_player_uid"].eq(uid)].iloc[0]


@st.cache_data(show_spinner=False)
def _peers(kind: str, season: int, _: float) -> dict:
    return logic.peer_index(_frame(kind, season, _))


def peers(kind: str, season: int, d: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    return d.loc[_peers(kind, season, stamp()).get(row.name, [])]
