"""Cached loading and the small pieces every tab uses."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src import role_recipes as rr
from src.workbench import charts, data, i18n, logic
from src.workbench.i18n import term, text

ANY = ""                                                       # the value of "All" and "Any" choices: None would clear the box when the language changes
POOLS = {"Outfield": "out", "Goalkeepers": "gk"}
# Columns that need a set width: the browser measures the first rows only and cuts longer names, and it cuts the longer Turkish headers.
ROOMY = ("IP role", "OOP role", "Role", "In-possession role", "Listed €m", "Fair €m", "Fair P20-P80", "Saving €m", "After a move", "Team possession", "Injury")
POSITIONS = {"CB": "Centre-back", "FB": "Full-back / wing-back", "DM_CM": "Defensive / central midfield", "AM": "Attacking midfield (#10)", "W": "Winger", "CF": "Centre-forward"}


def stamp() -> float:
    """Part of every cache key, so a rebuilt bundle is picked up."""
    return max(p.stat().st_mtime for p in data.FILES)


def _load(kind: str, season: int, _: float) -> pd.DataFrame:
    return logic.add_value_signal(data.season(kind, season), gk=kind == "gk")


_FRAME = {k: st.cache_data(show_spinner=x["ui.loading"])(_load) for k, x in i18n.STRINGS.items()}         # one cache: only the spinner text differs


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
    return _FRAME[i18n.lang()](kind, season, stamp())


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


def estimate(name: str, x: dict) -> dict:
    """Value, 95% interval and n of one result, as the placeholders name, name_lo, name_hi and name_n."""
    return {name: x["value"], f"{name}_lo": x["ci95"][0], f"{name}_hi": x["ci95"][1], f"{name}_n": x.get("n")}


def signal_note() -> str:
    """What the app's own signal was worth, and why the backtest figure is another comparison."""
    e, m = evidence()["peer_signal"], report("backtest")["alpha_backtest"]["outfield"]["matched_controls"]["all"]
    return text("ui.signal_note", signal=term(logic.UP), **estimate("up", e["by_signal"][logic.UP]), **estimate("new", report("fresh")["second_test"]["result"]), **estimate("young", e["favoured_up_to_22"]),
             back=m["mean_log"]["value"], cheaper=-100 * math.expm1(m["balance_log_price"]))


def gk_note() -> str:
    b = report("backtest")
    rho, r = b["alpha_backtest"]["goalkeepers"]["spearman_gap_growth_within_season"], b["repeatability"]["continuous"]
    return text("ui.gk_note", rho=rho["value"], rho_n=rho["n"], psxg=r["GK psxg_pm_p90"]["all"]["value"], launch=r["GK passes_launch_pct"]["all"]["value"])


# ---------------------------------------------------------------------------
def colours() -> dict:
    return charts.PALETTE["dark" if st.context.theme.type == "dark" else "light"]


def plot(fig, key: str, alt: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, alt=alt)


def eur(v) -> str:
    return text("num.na") if pd.isna(v) else text("num.eur_m", v=f"{v / 1e6:.0f}" if v >= 99.5e6 else f"{v / 1e6:.1f}") if v >= 1e6 else text("num.eur_k", v=f"{v / 1e3:.0f}")


def pct(v, sign: bool = True) -> str:
    return text("num.na") if pd.isna(v) else i18n.percent(f"{v:+.0f}" if sign and round(v) else f"{v:.0f}")


def ci(lo, hi) -> str:
    return f"[{pct(lo)}, {pct(hi)}]"


def price_flag(d: pd.DataFrame) -> pd.Series:
    """Text of the price-age column: a warning past 180 days."""
    return pd.Series([(text("ui.price_none") if pd.isna(x) else text("ui.price_old", days=x) if s else text("ui.price_current")) for x, s in zip(d["mv_entry_staleness_days"], d["stale"])], index=d.index)


def stale_warning(row: pd.Series) -> None:
    if row["stale"]:
        st.warning(text("ui.stale", days=row["mv_entry_staleness_days"], date=i18n.date(row["mv_entry_date"])), icon="⚠️")


def possession_note(row: pd.Series) -> str:
    note = text("ui.poss_note", club=row["primary_club"], poss=row["team_poss_pct"])
    return note + (text("ui.poss_partial", season=row["season_label"], date=i18n.date(row["last_match"])) if row["partial_season"] else "")


def metric_label(m: str) -> str:
    name = term(rr.METRICS[m.lstrip("-")][0])
    return text("ui.metric_low", name=name) if m.startswith("-") else name


def foot(v) -> str:
    return term(v).capitalize() if isinstance(v, str) else text("num.na")


def cells(d: pd.DataFrame, *columns: str) -> pd.DataFrame:
    """The table with display names in these columns. Column names stay English: headers() labels them."""
    return d if i18n.lang() == "EN" else d.assign(**{c: d[c].map(term) for c in columns if c in d})


def headers(d: pd.DataFrame, config: dict | None = None) -> dict:
    """column_config with room for long names and, in Turkish, a display name for every column that has no label yet.
    Turkish writes -%18, which a number format cannot do: the sign is left to the header, which has it in every such column."""
    out = dict(config or {})
    for c in d:
        x = dict(out.get(c) or st.column_config.Column())
        if c in ROOMY:
            x["width"] = round(22 + 6.4 * max(len(term(v)) for v in (c, *d[c].dropna()) if isinstance(v, str)))
        if i18n.lang() == "TR":
            kind = dict(x.get("type_config") or {})
            if str(kind.get("format")).endswith("%%"):
                x["type_config"] = kind | {"format": kind["format"].removesuffix("%%")}
            x["label"] = x.get("label") or term(c)
        out[c] = x
    return out


def set_player(prefix: str, pool: str, season: int, uid: str) -> None:
    st.session_state.update({f"{prefix}_pool": pool, f"{prefix}_season": season, f"{prefix}_player": uid})


def pick_player(prefix: str, default: str = "Florian Wirtz") -> tuple[str, int, pd.DataFrame, pd.Series]:
    """Pool, season and player selectors. Only players with 900+ minutes have role fits, so only they are listed."""
    a, b, c = st.columns([1.2, 1, 3])
    st.session_state.setdefault(f"{prefix}_pool", "Outfield")
    pool = a.segmented_control(text("ui.pool"), list(POOLS), format_func=i18n.names(POOLS), key=f"{prefix}_pool", required=True)
    season = b.selectbox(text("ui.season"), data.SEASONS, format_func=data.season_label, key=f"{prefix}_season")
    kind = POOLS[pool]
    d = frame(kind, season)
    r = d[d["min"].ge(data.REG) & d["ip_role"].notna()].set_index("fbref_player_uid")
    names, key = (r["player"] + " · " + r["primary_club"]).to_dict(), f"{prefix}_player"
    if st.session_state.get(key) not in names:
        wanted = r.index[r["player"].eq("David Raya" if kind == "gk" else default)]
        st.session_state[key] = wanted[0] if len(wanted) else r["mv_entry_eur"].fillna(0).idxmax()
    uid = c.selectbox(text("ui.player"), list(names), format_func=names.get, key=key)
    return kind, season, d, d[d["fbref_player_uid"].eq(uid)].iloc[0]


@st.cache_data(show_spinner=False)
def _peers(kind: str, season: int, _: float) -> dict:
    return logic.peer_index(_FRAME["EN"](kind, season, _))


def peers(kind: str, season: int, d: pd.DataFrame, row: pd.Series) -> pd.DataFrame:
    return d.loc[_peers(kind, season, stamp()).get(row.name, [])]
