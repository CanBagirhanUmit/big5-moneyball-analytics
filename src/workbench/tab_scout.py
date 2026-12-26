"""Tab 1: filters, three role layers and the ranked table."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from src import role_recipes as rr
from src.workbench import data, logic, ui

ANY = "Any"
FIT = lambda label, help=None: st.column_config.ProgressColumn(label, format="%.0f", min_value=0, max_value=100, help=help)


def filters(d: pd.DataFrame, gk: bool) -> tuple[pd.DataFrame, str | None]:
    a, b, c, e = st.columns(4)
    leagues = a.multiselect("League", sorted(d["primary_league"].unique()), format_func=lambda x: x.split("-", 1)[1], placeholder="All leagues", key="s_league")
    group = None if gk else b.selectbox("Position", [None, *ui.POSITIONS], format_func=lambda x: "All positions" if x is None else ui.POSITIONS[x], key="s_group")
    foot = c.multiselect("Strong foot", ["left", "right", "both"], placeholder="Any foot", key="s_foot")
    budget = e.number_input("Max listed price (€m)", min_value=0.1, value=None, step=5.0, placeholder="No limit", key="s_budget")
    a, b, c = st.columns([2, 2, 2], vertical_alignment="bottom")
    lo, hi = a.slider("Age on 30 June", 15, 45, (15, 45), key="s_age")
    minutes = b.slider("Minimum league minutes", 0, 3400, data.REG, 50, key="s_min", help="Role fits, value tiers and signals exist from 900 minutes.")
    fresh = c.toggle("Exclude stale TM prices >180d", value=True, key="s_fresh", help="Hides players whose Transfermarkt price was older than 180 days on 30 June of the season.")
    q = d[d["min"].ge(minutes) & d["age_june30"].between(lo, hi + 1, inclusive="left")]
    if leagues:
        q = q[q["primary_league"].isin(leagues)]
    if group:
        q = q[q["ip_group"].eq(group)]
    if foot:
        q = q[q["foot"].isin(foot)]
    if budget is not None:
        if k := int(q["mv_entry_eur"].isna().sum()):
            unpriced = st.toggle(f"Also show {k} player{'s' * (k > 1)} without a listed price", key="s_unpriced", help="A price limit cannot be checked for them, so they are hidden by default.")
        q = q[q["mv_entry_eur"].le(budget * 1e6) | (q["mv_entry_eur"].isna() if k and unpriced else False)]
    if n := int(q["stale"].sum()):
        st.caption(f"{n} player{'s' * (n > 1)} with a stale price {'hidden' if fresh else 'shown with a ⚠ badge and no value signal'}.")
    return q[~q["stale"]] if fresh else q, group


def role_layers(q: pd.DataFrame, group: str | None, gk: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    """Applies the layers that are switched on. Returns the rows with `score` and the extra fit columns to show."""
    extra, by = {}, []
    with st.container(border=True):
        st.markdown("**Layer 1: tactical preset** (in possession × out of possession)")
        a, b, c, e = st.columns([3, 1.5, 3, 1.5])
        ips = logic.group_roles("GK") if gk else {k: v for g in ([group] if group else ui.POSITIONS) for k, v in logic.group_roles(g).items()}
        ip_col = a.selectbox("In-possession role", [None, *ips], format_func=lambda k: ips.get(k, ANY), key=f"s_ip_{gk}_{group}")
        ip_min = b.slider("Minimum fit", 0, 100, 60, 5, key="s_ip_min", disabled=ip_col is None)
        g = group or next((g for g in ui.POSITIONS if ip_col in logic.group_roles(g)), None)
        oops = logic.oop_roles("GK" if gk else logic.macro_of(g))
        oop_col = c.selectbox("Out-of-possession role", [None, *oops], format_func=lambda k: oops.get(k, ANY), key=f"s_oop_{gk}_{g}")
        oop_min = e.slider("Minimum fit ", 0, 100, 60, 5, key="s_oop_min", disabled=oop_col is None)
        for col, low, names in ((ip_col, ip_min, ips), (oop_col, oop_min, oops)):
            if col:
                q, extra[col] = q[q[col].ge(low)], f"{names[col]} fit"
                by.append(col)
    if not gk:
        with st.container(border=True):
            st.markdown("**Layer 2: Data-driven role clusters (GMM)**")
            a, b = st.columns([4, 1.5])
            chosen = a.multiselect("Cluster", sorted(q["cluster"].dropna().unique()) if len(q) else [], placeholder="All clusters", key="s_cluster")
            p = b.slider("Minimum membership", 0.0, 1.0, 0.0, 0.05, key="s_cluster_p", disabled=not chosen, help="Clusters overlap (silhouette 0.13). A high probability keeps only typical members.")
            if chosen:
                q = q[q["cluster"].isin(chosen) & q["cluster_prob"].ge(p)]
        with st.container(border=True):
            if st.toggle("**Layer 3: custom role builder** (edit the weights, ranking updates live)", key="s_custom"):
                keys = [k for k, r in rr.ROLES.items() if group in (None, r["group"])]
                start = ip_col[4:] if ip_col else keys[0]
                base = st.selectbox("Base role", keys, index=keys.index(start), format_func=lambda k: f"{rr.ROLES[k]['label']} ({ui.POSITIONS[rr.ROLES[k]['group']]})", key=f"s_base_{group}_{start}")
                recipe = rr.ROLES[base]["weights"]
                more = st.multiselect("Add metrics", [m for x in rr.METRICS for m in (x, f"-{x}") if x not in {r.lstrip("-") for r in recipe}], format_func=logic.metric_label, key=f"s_more_{base}")
                cols, weights = st.columns(3), {}
                for i, m in enumerate([*recipe, *more]):
                    weights[m] = cols[i % 3].slider(logic.metric_label(m), 0, 100, round(100 * recipe.get(m, 0.1)), 5, key=f"s_w_{base}_{m}")
                st.caption("Weights are rescaled to 100%. 'Low' means that little of it is typical for the role. The recipes are football judgement, not fitted to results.")
                n, own = len(q), rr.ROLES[base]["group"]
                q = q.assign(custom=logic.custom_fit(q, own, weights))
                q = q[q["custom"].notna()]
                if sum(weights.values()) and n > len(q):
                    st.info(f"This role is scored among **{ui.POSITIONS[own]}** players with 900+ minutes only, so {n - len(q):,} other players are hidden. Pick another base role to change the position.", icon="ℹ️")
                extra, by = {"custom": "Custom fit"} | ({f"fit_{base}": "Template fit"} if f"fit_{base}" not in extra else {}) | extra, ["custom"]
                if not sum(weights.values()):
                    st.warning("All weights are zero. Raise at least one slider.")
    score = q[by].mean(axis=1) if by else q["ip_role_fit"]
    return q.assign(score=score).sort_values(["score", "min"], ascending=False, na_position="last"), extra


def row_key(q: pd.DataFrame) -> str:
    return hashlib.sha1("|".join(q["fbref_player_uid"]).encode()).hexdigest()[:12]


def table(q: pd.DataFrame, extra: dict[str, str], gk: bool, key: str):
    t = pd.DataFrame({"Player": q["player"], "Club": q["primary_club"], "League": q["primary_league"].str.split("-", n=1).str[1], "Age": q["age_june30"], "Foot": q["foot"], "Team poss. %": q["team_poss_pct"]})
    config = {"Player": st.column_config.TextColumn(pinned=True), "Age": st.column_config.NumberColumn(format="%.1f"), "Min": st.column_config.NumberColumn(format="%d"),
              "Team poss. %": st.column_config.NumberColumn(format="%.0f", help="Touch share of the club. In-possession fits rise with it. 2024-25 covers matches up to early February 2025.")}
    for c, label in extra.items():
        t[label], config[label] = q[c], FIT(label)
    t["IP role"], t["IP fit"], t["OOP role"], t["OOP fit"] = q["ip_role"], q["ip_role_fit"], q["oop_role"], q["oop_role_fit"]
    config |= {"IP fit": FIT("IP fit", "Fit of the primary in-possession role"), "OOP fit": FIT("OOP fit", "Fit of the primary out-of-possession role; defending is possession-adjusted")}
    if gk:
        t["Shot-stopping"], config["Shot-stopping"] = q["shot_stopping_pct"], FIT("Shot-stopping", "Percentile of Empirical Bayes PSxG+/- (70%) and save % (30%). Weakly repeatable.")
        t["EB PSxG+/- p90"], config["EB PSxG+/- p90"] = q["eb_psxg_pm_p90"], st.column_config.NumberColumn(format="%+.2f")
    for c, x in (("Listed €m", "mv_entry_eur"), ("Fair €m", "fair_value_mid_eur")):
        t[c], config[c] = q[x] / 1e6, st.column_config.NumberColumn(format="%.1f")
    t["Fair P20-P80"] = [f"{ui.eur(a)} – {ui.eur(b)}" if pd.notna(a) else None for a, b in zip(q["fair_value_low_eur"], q["fair_value_high_eur"])]
    t["Gap %"], config["Gap %"] = q["gap_pct"], st.column_config.NumberColumn(format="%+.0f%%", help="Fair value against listed price. Fair value means 'at this club', so part of it does not travel.")
    if not gk:
        t["Peer edge %"], config["Peer edge %"] = q["peer_edge_pct"].where(~q["stale"]), st.column_config.NumberColumn(format="%+.0f%%", help="The player's gap compared with the mean gap of the five nearest peers in age, price and position.")
        t["Value signal"] = q["signal"]
    t["TM price"] = ui.price_flag(q)
    if not gk:
        t["Cluster"] = q["cluster"]
    t["Min"] = q["min"]
    return st.dataframe(t, hide_index=True, height=520, column_config=config, key=key, on_select="rerun", selection_mode="single-row")


def render() -> None:
    st.session_state.setdefault("s_pool", "Outfield")
    a, b = st.columns([1.2, 4])
    pool = a.segmented_control("Player pool", list(ui.POOLS), key="s_pool", required=True)
    season = b.selectbox("Season", data.SEASONS, format_func=data.season_label, key="s_season", width=160)
    kind = ui.POOLS[pool]
    gk, d = kind == "gk", ui.frame(kind, season)
    q, group = filters(d, gk)
    if gk:
        st.info(ui.gk_note(), icon="🧤")
        if season < 2020:
            st.caption("Goalkeeper fair values start in 2020-21; earlier seasons would leave too little to train on.")
    elif season < 2020:
        st.caption("Fair values for 2017-18 to 2019-20 are cross-fitted inside those seasons. They are diagnostics, not forward predictions.")
    q, extra = role_layers(q, group, gk)
    rated = q["score"].notna()
    st.markdown(f"**{len(q):,} players**, ranked by {'custom fit' if 'custom' in q else 'the chosen role fit' if extra else 'primary in-possession fit'}")
    if not len(q):
        st.info("No player matches. Lower a minimum fit or widen a filter.")
        return
    if (~rated).any():
        st.caption(f"{int((~rated).sum())} of them have no role fit (under 900 minutes or no known position) and stand at the end.")
    # Streamlit remembers a selection by row number. A new key per ranking drops it, or a re-ranked table would load somebody else.
    event = table(q, extra, gk, f"s_table_{season}_{row_key(q)}")
    if not gk:
        rho = ui.report("roles")["spearman_with_own_possession"]
        c = next((c for c in extra if c[4:] in rho), None)
        note = f" {extra[c].removesuffix(' fit')}: rank correlation {rho[c[4:]]:.2f} with the club's possession." if c and c.startswith("fit_") else ""
        st.caption(ui.ALPHA_NOTE + " In-possession volume is not possession-adjusted, so compare fits together with team possession." + note)
    # A click loads the player into the other two tabs, once per new selection, so their own pickers stay usable.
    picked = event.selection.rows if event else []
    uid = q["fbref_player_uid"].iloc[picked[0]] if picked and picked[0] < len(q) else None
    if uid and st.session_state.get("s_last") != (uid, season):
        if np.isfinite(q["ip_role_fit"].iloc[picked[0]]):
            for prefix in ("t", "d"):
                ui.set_player(prefix, pool, season, uid)
            st.toast(f"{q['player'].iloc[picked[0]]} is loaded in the Twins and Dossier tabs.")
        st.session_state["s_last"] = (uid, season)
    if uid and not np.isfinite(q["ip_role_fit"].iloc[picked[0]]):
        x = q.iloc[picked[0]]
        why = f"only {x['min']:,.0f} league minutes, and role fits need {data.REG}" if x["min"] < data.REG else "no known position"
        st.warning(f"**{x['player']} was not loaded:** {why}. The other tabs still show the previous player.", icon="⚠️")
    st.caption("Select a row to load the player into the Twins and Dossier tabs. This needs 900+ league minutes.")
