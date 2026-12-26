"""Rules of the workbench, free of Streamlit: stale prices, matched peers, tactical twins, playing status and the fee estimate."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import ip_roles as ip
from src import player_history as ph
from src import team_possession_oop as tp
from src.workbench.data import GK_FITS, KEY, OOP_FITS, REG, STALE

PEERS = 5
UP, LEAN_UP, FLAT, LEAN_DOWN, DOWN = "▲ Favoured vs peers", "△ Leans value", "● Neutral", "▽ Leans dear", "▼ Dear vs peers"
NO_PRICE, OLD_PRICE, LOW_SAMPLE, GK_NONE = "– No price", "⚠ Stale price: no signal", "– Under 900 min", "– No GK signal"


# ---------------------------------------------------------------------------
# Prices and matched peers
# ---------------------------------------------------------------------------
def is_stale(d: pd.DataFrame) -> pd.Series:
    """Listed price older than 180 days on 30 June of the season's end."""
    return d["mv_entry_staleness_days"].gt(STALE)


def peer_index(d: pd.DataFrame) -> dict:
    """The five nearest players in age and log price, same season and position: the Session 4 distance. Stale prices are never a peer."""
    r = d[d["min"].ge(REG) & d["mv_entry_eur"].gt(0) & d["gap_log"].notna() & d["macro_pos"].notna() & d["age_june30"].notna()]
    x = np.column_stack([r["age_june30"] / r["age_june30"].std(), (m := np.log(r["mv_entry_eur"])) / m.std()])
    fresh, out = ~is_stale(r).to_numpy(), {}
    for i in r.reset_index(drop=True).groupby(["season_start", "macro_pos"]).indices.values():
        c = i[fresh[i]]
        dist = np.hypot(*(x[i][:, None] - x[c][None]).transpose(2, 0, 1))
        dist[i[:, None] == c[None]] = np.inf
        for a, row in zip(i, np.argsort(dist, axis=1, kind="stable")[:, :PEERS]):
            out[r.index[a]] = [r.index[c[j]] for j in row if c[j] != a]
    return out


def add_value_signal(d: pd.DataFrame, gk: bool = False) -> pd.DataFrame:
    """peer_edge = own log gap minus the mean gap of the five matched peers. It is a tie-breaker between similar players, not a ranking of buys."""
    d = d.copy()
    d["stale"], d["gap_pct"] = is_stale(d), 100 * np.expm1(d["gap_log"])
    d["peer_edge"] = pd.Series({i: d.at[i, "gap_log"] - d.loc[p, "gap_log"].mean() for i, p in peer_index(d).items() if p}, dtype=float).reindex(d.index)
    d["peer_edge_pct"], e, t = 100 * np.expm1(d["peer_edge"]), d["peer_edge"], d["tier"]
    d["signal"] = GK_NONE if gk else np.select(
        [d["min"].lt(REG), d["mv_entry_eur"].isna() | e.isna(), d["stale"], t.eq("Strong Value") & e.gt(0), t.eq("Moderate Value") & e.gt(0), t.eq("Sell-High") & e.lt(0), t.eq("Moderate Overvalued") & e.lt(0)],
        [LOW_SAMPLE, NO_PRICE, OLD_PRICE, UP, LEAN_UP, DOWN, LEAN_DOWN], FLAT)
    return d


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------
def group_roles(group: str) -> dict[str, str]:
    """In-possession fit column -> label for one position group."""
    if group == "GK":
        return {k: GK_FITS[k] for k in ("ball_playing_fit", "balanced_fit", "no_nonsense_fit")}
    return {f"fit_{k}": r["label"] for k, r in ip.ROLES.items() if r["group"] == group}


def oop_roles(macro: str | None) -> dict[str, str]:
    """Out-of-possession fit column -> label; all of them without a position."""
    if macro == "GK":
        return {k: GK_FITS[k] for k in ("sweeper_fit", "line_holding_fit")}
    x = tp.BY_POSITION[macro] if macro else {k: v for r in tp.BY_POSITION.values() for k, v in r.items()}
    return {f"fit_{k}": v for k, v in x.items()}


def macro_of(group: str | None) -> str | None:
    return "AM_W" if group in ("AM", "W") else group


def custom_fit(d: pd.DataFrame, group: str, weights: dict[str, float]) -> pd.Series:
    """ip_roles.role_fit with edited weights, for regulars of the role's own position group. All-zero sliders give no ranking."""
    w = {m: float(x) for m, x in weights.items() if x > 0}
    if not w:
        return pd.Series(np.nan, index=d.index)
    return ip.role_fit(d, w).where(d["min"].ge(REG) & d["ip_group"].eq(group))


def metric_label(m: str) -> str:
    return ("Low: " if m.startswith("-") else "") + ip.METRICS[m.lstrip("-")][0]


# ---------------------------------------------------------------------------
# Tactical twins
# ---------------------------------------------------------------------------
def profile(d: pd.DataFrame) -> np.ndarray:
    """Standardised role fits per row. In possession: all 18 recipes scored on the player's own percentiles, not only those of the position.
    Out of possession: the fits of the position. Z-scores inside season and position group; both halves weigh the same."""
    if d["ip_group"].eq("GK").all():
        blocks = [d[["ball_playing_fit", "no_nonsense_fit"]], d[["sweeper_fit", "line_holding_fit"]]]
    else:
        blocks = [pd.DataFrame({k: ip.role_fit(d, r["weights"]) for k, r in ip.ROLES.items()}), d[OOP_FITS]]
    out, by = [], [d["season_start"], d["ip_group"]]
    for b in blocks:
        g = b.astype(float).groupby(by)
        z = (b - g.transform("mean")) / g.transform("std")
        out.append(z.fillna(0).to_numpy(float) / np.sqrt(z.notna().sum(axis=1).clip(lower=1).to_numpy())[:, None])
    return np.hstack(out)


def self_distances(d: pd.DataFrame) -> np.ndarray:
    """Sorted distances between a player's profiles in two consecutive regular seasons in the same position group."""
    z, d = profile(d), d.reset_index(drop=True)
    a = d[KEY + ["ip_group"]].assign(row=d.index)
    n = a.merge(a.assign(season_start=a["season_start"] - 1), on=KEY + ["ip_group"], suffixes=("", "_next"))
    return np.sort(np.linalg.norm(z[n["row"]] - z[n["row_next"]], axis=1))


def similarity(dist, reference: np.ndarray) -> np.ndarray:
    """Share of players whose own next season is at least this far away. 50 = as alike as a typical player and the same player a year later."""
    return 100 * (1 - np.searchsorted(reference, np.asarray(dist, float), side="left") / len(reference))


def twins(ref: pd.Series, home: pd.DataFrame, pool: pd.DataFrame, reference: np.ndarray, n: int | None = 15, cheaper: bool = False, not_older: bool = False,
          max_mv: float | None = None, fresh_only: bool = True, leagues: list[str] | None = None) -> pd.DataFrame:
    """Closest profiles to `ref` in `pool` (one season), same position group. `home` is the season frame `ref` comes from."""
    ok = lambda x: x[x["min"].ge(REG) & x["ip_group"].eq(ref["ip_group"])].reset_index(drop=True)
    h, p = ok(home), ok(pool)
    z = profile(h)[h.index[h["fbref_player_uid"].eq(ref["fbref_player_uid"])][0]]
    p["distance"] = np.linalg.norm(profile(p) - z, axis=1)
    p["similarity"] = similarity(p["distance"], reference)
    keep = p["fbref_player_uid"].ne(ref["fbref_player_uid"])
    if cheaper:
        keep &= p["mv_entry_eur"].lt(ref["mv_entry_eur"])
    if not_older:
        keep &= p["age_june30"].le(ref["age_june30"])
    if max_mv is not None:
        keep &= p["mv_entry_eur"].le(max_mv)
    if fresh_only:
        keep &= ~is_stale(p)
    if leagues:
        keep &= p["primary_league"].isin(leagues)
    p = p[keep].sort_values(["distance", "fbref_player_uid"]).head(n).reset_index(drop=True)
    names = group_roles(ref["ip_group"]) | oop_roles(ref["macro_pos"])
    column = lambda role: next(k for k, v in names.items() if v == role)
    a, b = column(ref["ip_role"]), column(ref["oop_role"])
    return p.assign(ip_delta=p[a] - ref[a], oop_delta=p[b] - ref[b], age_delta=p["age_june30"] - ref["age_june30"], saving_eur=ref["mv_entry_eur"] - p["mv_entry_eur"],
                    saving_pct=100 * (1 - p["mv_entry_eur"] / ref["mv_entry_eur"]))


# ---------------------------------------------------------------------------
# Playing status and fees
# ---------------------------------------------------------------------------
REGULAR, FRINGE, INJURED, UNKNOWN = "healthy regular", "fringe, healthy", "injured or returning", "unclassified"
SHARE, RECENT = 0.5, 180                                       # the Session 4 definitions
SEGMENT = {REGULAR: "Healthy regulars", FRINGE: "Fringe / out of favour / injured", INJURED: "Fringe / out of favour / injured"}


def cutoff(season: int) -> pd.Timestamp:
    return pd.Timestamp(season + 1, 6, 30)


def spells_until(spells: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    """Absences known on the day: later ones are dropped and running ones are cut."""
    s = spells[spells["from_date"].le(when)].copy()
    s["active"] = s["end_date"].gt(when)
    s["end_date"] = s["end_date"].clip(upper=when)
    s["days"] = (s["end_date"] - s["from_date"]).dt.days + 1
    return s


def playing_status(row: pd.Series, spells: pd.DataFrame) -> tuple[str, float]:
    """Status on 30 June as in Session 4: injured if any injury is running or one of 60+ days ended within 180 days, else 50% of the club's league minutes."""
    share = min(1.0, row["min"] / (90 * row["matches_season"])) if row["matches_season"] else np.nan
    if pd.isna(share) or row["injury_data_missing"] != 0 or pd.isna(row["tm_player_id"]):
        return UNKNOWN, share
    when = cutoff(int(row["season_start"]))
    s = spells_until(spells[spells["injury_class"].eq("medical")], when)
    hurt = s["active"] | (s["days"].ge(ph.SEVERE_DAYS) & (when - s["end_date"]).dt.days.le(RECENT))
    return (INJURED if hurt.any() else REGULAR if share >= SHARE else FRINGE), share


def premium_row(table: dict, segment: str, metric: str = "fee / MV_pre") -> dict:
    return next(r for r in table["rows"] if r["primary"] and r["metric"] == metric and r["segment"] == segment)


def fee_estimate(mv: float, status: str, table: dict) -> dict | None:
    """Typical summer and winter fee for a listed price. The winter effect is applied only where the lookup says `usable`."""
    if status not in SEGMENT or pd.isna(mv):
        return None
    r = premium_row(table, SEGMENT[status])
    summer = mv * r["median_ratio_summer"]
    lo, mid, hi = (r[f"premium_pct{x}"] for x in ("_lo95", "", "_hi95"))
    f = (lambda pct: summer * (1 + pct / 100)) if r["usable"] else (lambda _: summer)
    return {"segment": r["segment"], "applied": bool(r["usable"]), "premium_pct": mid, "premium_ci": (lo, hi), "n_winter": r["n_winter"], "n_summer": r["n_summer"],
            "summer": summer, "summer_ci": (mv * r["median_ratio_summer_lo95"], mv * r["median_ratio_summer_hi95"]),
            "winter": f(mid), "winter_ci": (f(lo), f(hi)) if r["usable"] else None}
