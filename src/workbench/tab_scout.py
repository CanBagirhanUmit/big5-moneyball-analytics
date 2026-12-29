"""Tab 1: filters, three role layers and the ranked table."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import streamlit as st

from src import role_recipes as rr
from src.workbench import data, i18n, logic, ui
from src.workbench.i18n import term, text

FIT = lambda label, help=None: st.column_config.ProgressColumn(label, format="%.0f", min_value=0, max_value=100, help=help)


def filters(d: pd.DataFrame, gk: bool) -> tuple[pd.DataFrame, str | None]:
    a, b, c, e = st.columns(4)
    leagues = a.multiselect(text("ui.league"), sorted(d["primary_league"].unique()), format_func=lambda x: x.split("-", 1)[1], placeholder=text("ui.all_leagues"), key="s_league")
    group = None if gk else b.selectbox(text("scout.position"), [ui.ANY, *ui.POSITIONS], format_func=i18n.names([ui.ANY, *ui.POSITIONS], lambda x: term(ui.POSITIONS[x]) if x else text("scout.all_positions")), key="s_group") or None
    foot = c.multiselect(text("ui.foot"), (feet := ["left", "right", "both"]), format_func=i18n.names(feet), placeholder=text("scout.any_foot"), key="s_foot")
    budget = e.number_input(text("ui.budget"), min_value=0.1, value=None, step=5.0, placeholder=text("ui.no_limit"), key="s_budget")
    a, b, c = st.columns([2, 2, 2], vertical_alignment="bottom")
    lo, hi = a.slider(text("ui.age"), 15, 45, (15, 45), key="s_age")
    minutes = b.slider(text("scout.minutes"), 0, 3400, data.REG, 50, key="s_min", help=text("scout.minutes_help"))
    fresh = c.toggle(text("ui.fresh"), value=True, key="s_fresh", help=text("scout.fresh_help"))
    q = d[d["min"].ge(minutes) & d["age_june30"].between(lo, hi + 1, inclusive="left")]
    if leagues:
        q = q[q["primary_league"].isin(leagues)]
    if group:
        q = q[q["ip_group"].eq(group)]
    if foot:
        q = q[q["foot"].isin(foot)]
    if budget is not None:
        if k := int(q["mv_entry_eur"].isna().sum()):
            unpriced = st.toggle(i18n.plural("scout.unpriced", k), key="s_unpriced", help=text("scout.unpriced_help"))
        q = q[q["mv_entry_eur"].le(budget * 1e6) | (q["mv_entry_eur"].isna() if k and unpriced else False)]
    if n := int(q["stale"].sum()):
        c.caption(i18n.plural("scout.stale_hidden" if fresh else "scout.stale_shown", n))
    return q[~q["stale"]] if fresh else q, group


def role_layers(q: pd.DataFrame, group: str | None, gk: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    """Applies the layers that are switched on. Returns the rows with `score` and the extra fit columns to show.
    The layers start closed, so a caption below them names whatever is switched on."""
    extra, by, active = {}, [], []
    with st.expander(text("scout.layers")):
        with st.container(border=True):
            st.markdown(text("scout.layer1"))
            a, b, c, e = st.columns([3, 1.5, 3, 1.5])
            ips = logic.group_roles("GK") if gk else {k: v for g in ([group] if group else ui.POSITIONS) for k, v in logic.group_roles(g).items()}
            ip_col = a.selectbox(text("scout.ip_role"), [ui.ANY, *ips], format_func=i18n.names([ui.ANY, *ips], lambda k: term(ips[k]) if k else text("scout.any")), key=f"s_ip_{gk}_{group}") or None
            ip_min = b.slider(text("scout.min_fit"), 0, 100, 60, 5, key="s_ip_min", disabled=ip_col is None)
            g = group or next((g for g in ui.POSITIONS if ip_col in logic.group_roles(g)), None)
            oops = logic.oop_roles("GK" if gk else logic.macro_of(g))
            oop_col = c.selectbox(text("scout.oop_role"), [ui.ANY, *oops], format_func=i18n.names([ui.ANY, *oops], lambda k: term(oops[k]) if k else text("scout.any")), key=f"s_oop_{gk}_{g}") or None
            oop_min = e.slider(text("scout.min_fit") + " ", 0, 100, 60, 5, key="s_oop_min", disabled=oop_col is None)
            for col, low, names in ((ip_col, ip_min, ips), (oop_col, oop_min, oops)):
                if col:
                    q, extra[col] = q[q[col].ge(low)], f"{names[col]} fit"
                    by.append(col)
                    active.append(text("scout.active_role", role=term(names[col]), fit=low))
        if not gk:
            with st.container(border=True):
                st.markdown(text("scout.layer2"))
                a, b = st.columns([4, 1.5])
                clusters = sorted(q["cluster"].dropna().unique()) if len(q) else []
                chosen = a.multiselect(text("scout.cluster"), clusters, format_func=i18n.names(clusters), placeholder=text("scout.all_clusters"), key="s_cluster")
                p = b.slider(text("scout.membership"), 0.0, 1.0, 0.0, 0.05, key="s_cluster_p", disabled=not chosen, help=text("scout.membership_help"))
                if chosen:
                    q = q[q["cluster"].isin(chosen) & q["cluster_prob"].ge(p)]
                    active.append(text("scout.active_cluster", list=", ".join(map(term, chosen))) + (text("scout.active_member", p=p) if p else ""))
            with st.container(border=True):
                if st.toggle(text("scout.layer3"), key="s_custom"):
                    keys = [k for k, r in rr.ROLES.items() if group in (None, r["group"])]
                    start = ip_col[4:] if ip_col else keys[0]
                    st.session_state.setdefault(f"s_base_{group}_{start}", start)
                    base = st.selectbox(text("scout.base_role"), keys, format_func=i18n.names(keys, lambda k: f"{term(rr.ROLES[k]['label'])} ({term(ui.POSITIONS[rr.ROLES[k]['group']])})"), key=f"s_base_{group}_{start}")
                    active.append(text("scout.active_custom", role=term(rr.ROLES[base]["label"])))
                    recipe = rr.ROLES[base]["weights"]
                    others = [m for x in rr.METRICS for m in (x, f"-{x}") if x not in {r.lstrip("-") for r in recipe}]
                    more = st.multiselect(text("scout.add_metrics"), others, format_func=i18n.names(others, ui.metric_label), key=f"s_more_{base}")
                    cols, weights = st.columns(3), {}
                    for i, m in enumerate([*recipe, *more]):
                        weights[m] = cols[i % 3].slider(ui.metric_label(m), 0, 100, round(100 * recipe.get(m, 0.1)), 5, key=f"s_w_{base}_{m}")
                    st.caption(text("scout.weights_note"))
                    n, own = len(q), rr.ROLES[base]["group"]
                    q = q.assign(custom=logic.custom_fit(q, own, weights))
                    q = q[q["custom"].notna()]
                    if sum(weights.values()) and n > len(q):
                        st.info(text("scout.only_position", position=term(ui.POSITIONS[own]), n=n - len(q)), icon="ℹ️")
                    extra, by = {"custom": "Custom fit"} | ({f"fit_{base}": "Template fit"} if f"fit_{base}" not in extra else {}) | extra, ["custom"]
                    if not sum(weights.values()):
                        st.warning(text("scout.zero_weights"))
    if active:
        st.caption(text("scout.active", list=" · ".join(active)))
    score = q[by].mean(axis=1) if by else q["ip_role_fit"]
    return q.assign(score=score).sort_values(["score", "min"], ascending=False, na_position="last"), extra


def row_key(q: pd.DataFrame) -> str:
    return hashlib.sha1("|".join(q["fbref_player_uid"]).encode()).hexdigest()[:12]


def fit_name(label: str) -> str:
    """Display name of an extra fit column: 'Custom fit', 'Template fit' or '<role> fit'."""
    return term(label) if label in i18n.TERMS["column"] else text("scout.role_fit", role=term(label.removesuffix(" fit")))


def table(q: pd.DataFrame, extra: dict[str, str], gk: bool, key: str):
    t = pd.DataFrame({"Player": q["player"], "Club": q["primary_club"], "League": q["primary_league"].str.split("-", n=1).str[1], "Age": q["age_june30"], "Foot": q["foot"], "Team poss. %": q["team_poss_pct"]})
    config = {"Player": st.column_config.TextColumn(pinned=True), "Age": st.column_config.NumberColumn(format="%.1f"), "Min": st.column_config.NumberColumn(format="%d"),
              "Team poss. %": st.column_config.NumberColumn(format="%.0f", help=text("scout.poss_help"))}
    for c, label in extra.items():
        t[label], config[label] = q[c], FIT(fit_name(label))
    t["IP role"], t["IP fit"], t["OOP role"], t["OOP fit"] = q["ip_role"], q["ip_role_fit"], q["oop_role"], q["oop_role_fit"]
    config |= {"IP fit": FIT(term("IP fit"), text("scout.ip_fit_help")), "OOP fit": FIT(term("OOP fit"), text("scout.oop_fit_help"))}
    if gk:
        t["Shot-stopping"], config["Shot-stopping"] = q["shot_stopping_pct"], FIT(term("Shot-stopping"), text("scout.stopping_help"))
        t["EB PSxG+/- p90"], config["EB PSxG+/- p90"] = q["eb_psxg_pm_p90"], st.column_config.NumberColumn(format="%+.2f")
    for c, x in (("Listed €m", "mv_entry_eur"), ("Fair €m", "fair_value_mid_eur")):
        t[c], config[c] = q[x] / 1e6, st.column_config.NumberColumn(format="%.1f")
    t["Fair P20-P80"] = [f"{ui.eur(a)} – {ui.eur(b)}" if pd.notna(a) else None for a, b in zip(q["fair_value_low_eur"], q["fair_value_high_eur"])]
    t["Gap %"], config["Gap %"] = q["gap_pct"], st.column_config.NumberColumn(format="%+.0f%%", help=text("scout.gap_help"))
    if not gk:
        t["Peer edge %"], config["Peer edge %"] = q["peer_edge_pct"].where(~q["stale"]), st.column_config.NumberColumn(format="%+.0f%%", help=text("scout.edge_help"))
        t["Value signal"] = q["signal"]
    t["TM price"] = ui.price_flag(q)
    if not gk:
        t["Cluster"] = q["cluster"]
    t["Min"] = q["min"]
    return st.dataframe(ui.cells(t, "Foot", "IP role", "OOP role", "Value signal", "Cluster"), hide_index=True, height=520, column_config=ui.headers(t, config), key=key, on_select="rerun", selection_mode="single-row")


def render() -> None:
    st.session_state.setdefault("s_pool", "Outfield")
    a, b = st.columns([1.2, 4])
    pool = a.segmented_control(text("ui.pool"), list(ui.POOLS), format_func=i18n.names(ui.POOLS), key="s_pool", required=True)
    season = b.selectbox(text("ui.season"), data.SEASONS, format_func=data.season_label, key="s_season", width=160)
    kind = ui.POOLS[pool]
    gk, d = kind == "gk", ui.frame(kind, season)
    with st.container():                                       # one fixed slot: a toggle that appears in it would otherwise move the expander below and close it
        q, group = filters(d, gk)
    if gk:
        st.info(ui.gk_note(), icon="🧤")
        if season < 2020:
            st.caption(text("scout.gk_early"))
    elif season < 2020:
        st.caption(text("scout.out_early"))
    q, extra = role_layers(q, group, gk)
    rated = q["score"].notna()
    st.markdown(text("scout.ranked_custom" if "custom" in q else "scout.ranked_chosen" if extra else "scout.ranked_primary", n=len(q)))
    if not len(q):
        st.info(text("scout.none"))
        return
    if (~rated).any():
        st.caption(text("scout.unrated", n=int((~rated).sum())))
    # Streamlit remembers a selection by row number. A new key per ranking drops it, or a re-ranked table would load somebody else.
    event = table(q, extra, gk, f"s_table_{season}_{row_key(q)}")
    if not gk:
        rho = ui.report("roles")["spearman_with_own_possession"]
        c = next((c for c in extra if c[4:] in rho), None)
        note = " " + text("scout.role_rho", role=term(extra[c].removesuffix(" fit")), rho=rho[c[4:]]) if c and c.startswith("fit_") else ""
        st.caption(text("ui.alpha_note") + " " + text("scout.poss_caveat") + note)
    # A click loads the player into the other two tabs, once per new selection, so their own pickers stay usable.
    picked = event.selection.rows if event else []
    uid = q["fbref_player_uid"].iloc[picked[0]] if picked and picked[0] < len(q) else None
    if uid and st.session_state.get("s_last") != (uid, season):
        if np.isfinite(q["ip_role_fit"].iloc[picked[0]]):
            for prefix in ("t", "d"):
                ui.set_player(prefix, pool, season, uid)
            st.toast(text("scout.loaded", player=q["player"].iloc[picked[0]]))
        st.session_state["s_last"] = (uid, season)
    if uid and not np.isfinite(q["ip_role_fit"].iloc[picked[0]]):
        x = q.iloc[picked[0]]
        why = text("scout.why_minutes", minutes=x["min"], need=data.REG) if x["min"] < data.REG else text("scout.why_position")
        st.warning(text("scout.not_loaded", player=x["player"], why=why), icon="⚠️")
    st.caption(text("scout.select_hint"))
