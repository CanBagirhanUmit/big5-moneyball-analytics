"""Tab 2: closest tactical matches of a reference player."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.workbench import charts, data, i18n, logic, ui
from src.workbench.i18n import number, term, text


def render() -> None:
    kind, season, home, ref = ui.pick_player("t")
    a, b, c, e = st.columns([1.4, 1.4, 1.6, 1.4], vertical_alignment="bottom")
    pool_season = a.selectbox(text("twins.pool_season"), data.SEASONS, index=data.SEASONS.index(season), format_func=data.season_label, key=f"t_pool_season_{season}")
    max_mv = b.number_input(text("ui.budget"), min_value=0.1, value=None, step=5.0, placeholder=text("ui.no_limit"), key="t_budget")
    leagues = c.multiselect(text("ui.league"), sorted(home["primary_league"].unique()), format_func=lambda x: x.split("-", 1)[1], placeholder=text("ui.all_leagues"), key="t_league")
    n = e.slider(text("twins.shown"), 10, 15, 12, key="t_n")
    a, b, c = st.columns(3)
    cheaper = a.toggle(text("twins.cheaper"), value=True, key="t_cheaper", disabled=pd.isna(ref["mv_entry_eur"]))
    younger = b.toggle(text("twins.younger"), key="t_younger")
    fresh = c.toggle(text("ui.fresh"), value=True, key="t_fresh")

    m = st.columns([2.2, 2.2, 1, 1, 1.2])
    m[0].markdown(text("twins.ip", role=term(ref["ip_role"]), fit=ref["ip_role_fit"]))
    m[1].markdown(text("twins.oop", role=term(ref["oop_role"]), fit=ref["oop_role_fit"]))
    m[2].metric(text("ui.age"), f"{ref['age_june30']:.1f}")
    m[3].metric(text("ui.listed"), ui.eur(ref["mv_entry_eur"]))
    m[4].metric(text("ui.possession"), ui.pct(ref["team_poss_pct"], False))
    ui.stale_warning(ref)

    pool = ui.frame(kind, pool_season)
    t = logic.twins(ref, home, pool, ui.reference(kind), n, cheaper and pd.notna(ref["mv_entry_eur"]), younger, None if max_mv is None else max_mv * 1e6, fresh, leagues)
    group = pool[pool["min"].ge(data.REG) & pool["ip_group"].eq(ref["ip_group"]) & pool["fbref_player_uid"].ne(ref["fbref_player_uid"])]
    if (k := int(group["mv_entry_eur"].isna().sum())) and (max_mv is not None or cheaper and pd.notna(ref["mv_entry_eur"])):
        st.caption(i18n.plural("twins.unpriced", k))
    if not len(t):
        st.info(text("twins.none"))
        return
    show = pd.DataFrame({"Player": t["player"], "Club": t["primary_club"], "League": t["primary_league"].str.split("-", n=1).str[1], "Similarity %": t["similarity"], "IP role": t["ip_role"], "Δ IP fit": t["ip_delta"],
                         "OOP role": t["oop_role"], "Δ OOP fit": t["oop_delta"], "Age": t["age_june30"], "Δ Age": t["age_delta"], "Listed €m": t["mv_entry_eur"] / 1e6, "Fair €m": t["fair_value_mid_eur"] / 1e6,
                         "Saving €m": t["saving_eur"] / 1e6, "Saving %": t["saving_pct"], "Team poss. %": t["team_poss_pct"], "Foot": t["foot"], "Min": t["min"], "Value signal": t["signal"], "TM price": ui.price_flag(t)})
    num = st.column_config.NumberColumn
    show = show.drop(columns="Value signal") if kind == "gk" else show
    st.dataframe(ui.cells(show, "IP role", "OOP role", "Foot", "Value signal"), hide_index=True, key="t_table", column_config=ui.headers(show, {
        "Player": st.column_config.TextColumn(pinned=True),
        "Similarity %": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100, help=text("twins.similarity_help")),
        "Δ IP fit": num(format="%+.0f", help=text("twins.ip_delta_help", role=term(ref["ip_role"]))), "Δ OOP fit": num(format="%+.0f", help=text("twins.oop_delta_help", role=term(ref["oop_role"]))),
        "Age": num(format="%.1f"), "Δ Age": num(format="%+.1f"), "Listed €m": num(format="%.1f"), "Fair €m": num(format="%.1f"), "Saving €m": num(format="%.1f"), "Saving %": num(format="%.0f%%"),
        "Team poss. %": num(format="%.0f"), "Min": num(format="%d")}))
    st.caption(text("twins.style") + (" " + text("twins.gk_broad") if kind == "gk" else ""))

    names = dict(zip(t["fbref_player_uid"], t["player"] + " · " + t["primary_club"]))
    uid = st.selectbox(text("twins.compare"), list(names), format_func=names.get, key=f"t_compare_{ref['fbref_player_uid']}_{season}_{pool_season}")
    x = t[t["fbref_player_uid"].eq(uid)].iloc[0]
    left, right = st.columns([3, 2])
    roles = logic.group_roles(ref["ip_group"]) | logic.oop_roles(ref["macro_pos"])
    with left:
        ui.plot(charts.comparison_bars([term(v) for v in roles.values()], [ref[k] for k in roles], [x[k] for k in roles], (ref["player"], x["player"]), ui.colours()), "t_chart", text("twins.chart_alt"))
    na = text("num.na")
    fair = lambda r: na if pd.isna(r["fair_value_mid_eur"]) else f"{ui.eur(r['fair_value_mid_eur'])} ({ui.eur(r['fair_value_low_eur'])} – {ui.eur(r['fair_value_high_eur'])})"
    rows = {"twins.row_similarity": (ui.pct(100, False), ui.pct(x["similarity"], False)), "ui.season": (ref["season_label"], x["season_label"]), "twins.row_age": (f"{ref['age_june30']:.1f}", f"{x['age_june30']:.1f} ({x['age_delta']:+.1f})"),
            "ui.listed": (ui.eur(ref["mv_entry_eur"]), ui.eur(x["mv_entry_eur"])), "twins.row_fair": (fair(ref), fair(x)),
            "twins.row_saving": ("", na if pd.isna(x["saving_eur"]) else f"{'-' if x['saving_eur'] < 0 else ''}{ui.eur(abs(x['saving_eur']))} ({ui.pct(x['saving_pct'], False)})"),
            "ui.possession": (ui.pct(ref["team_poss_pct"], False), ui.pct(x["team_poss_pct"], False)), "ui.foot": (term(ref["foot"]) or na, term(x["foot"]) or na), "twins.row_minutes": (number(ref["min"]), number(x["min"]))}
    with right:
        st.table(pd.DataFrame({text(k): v for k, v in rows.items()}, index=[ref["player"], x["player"]] if ref["player"] != x["player"] else [text("twins.reference"), text("twins.match")]).T)
    st.caption(ui.gk_note() if kind == "gk" else text("ui.alpha_note"))
