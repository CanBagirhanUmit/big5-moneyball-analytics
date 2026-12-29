"""Tab 3: everything known about one player-season, with what each number is worth."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import role_recipes as rr
from src.workbench import charts, data, i18n, logic, ui
from src.workbench.i18n import number, percent, term, text


def header(r: pd.Series, gk: bool) -> None:
    st.subheader(f"{r['player']} · {r['primary_club']} · {r['season_label']}")
    with st.container(horizontal=True):
        st.badge(text("dossier.goalkeeper") if gk else term(ui.POSITIONS[r["ip_group"]]), color="gray")
        st.badge(r["primary_league"].split("-", 1)[1], color="gray")
        st.badge(text("dossier.possession", poss=r["team_poss_pct"]) + (text("dossier.partial") if r["partial_season"] else ""), color="blue", icon=":material/sports_soccer:", help=ui.possession_note(r))
        if r["stale"]:
            st.badge(text("dossier.stale", days=r["mv_entry_staleness_days"]), color="orange", icon=":material/warning:")
        if r["n_clubs"] > 1:
            st.badge(text("dossier.clubs", n=r["n_clubs"]), color="gray", help=text("dossier.clubs_help"))
    m = st.columns(6)
    m[0].metric(text("ui.age"), f"{r['age_june30']:.1f}")
    m[1].metric(text("dossier.minutes"), number(r["min"]))
    m[2].metric(text("ui.foot"), ui.foot(r["foot"]))
    m[3].metric(text("dossier.height"), text("num.na") if pd.isna(r["height_in_cm"]) else f"{r['height_in_cm']:.0f} cm")
    m[4].metric(text("ui.listed"), ui.eur(r["mv_entry_eur"]))
    m[5].metric(text("dossier.fair"), ui.eur(r["fair_value_mid_eur"]), None if pd.isna(r["gap_pct"]) else text("dossier.gap", gap=ui.pct(r["gap_pct"])), delta_color="off", delta_arrow="off")


def roles(r: pd.Series, gk: bool) -> None:
    st.markdown(text("dossier.roles_title"))
    a, b = logic.group_roles(r["ip_group"]), logic.oop_roles(r["macro_pos"])
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.role_bars({term(v): r[k] for k, v in a.items()}, {term(v): r[k] for k, v in b.items()}, ui.colours()), "d_roles", text("dossier.roles_alt"))
    with right:
        st.markdown(text("dossier.roles_text", ip=term(r["ip_role"]), ip_fit=r["ip_role_fit"], oop=term(r["oop_role"]), oop_fit=r["oop_role_fit"]))
        if gk:
            if r["oop_borderline"] == 1:
                st.caption(text("dossier.gk_borderline"))
            x = ui.report("backtest")["repeatability"]["continuous"]["GK passes_launch_pct"]
            st.caption(text("dossier.gk_fits", all=x["all"]["value"], moved=x["new_club"]["value"]))
        else:
            st.markdown(text("dossier.second_role", role=term(r["ip_role_secondary"])) + (text("dossier.borderline") if r["ip_role_borderline"] == 1 else "") + "  \n" + text("dossier.cluster", cluster=term(r["cluster"]), p=100 * r["cluster_prob"]))
            st.caption(text("dossier.fits_note"))
        st.caption(ui.possession_note(r) + ".")
        if not gk:
            key = next(k for k, v in rr.ROLES.items() if v["label"] == r["ip_role"])
            oop = next(k for k, v in rr.OOP_BY_POSITION[r["macro_pos"]].items() if v == r["oop_role"])
            plain = lambda k: term(rr.oop_col(k.lstrip("-")).removesuffix("_lg_pos_pct").replace("padj_", "").replace("_p90", "").replace("_", " "))
            name = lambda k: text("ui.metric_low", name=plain(k)) if k[0] == "-" else plain(k)
            rows = [("In", ui.metric_label(m), w, r[rr.pct_col(m)]) for m, w in rr.ROLES[key]["weights"].items()] + [("Out", name(k), w, r[f"oop_{rr.oop_col(k.lstrip('-'))}"]) for k, w in rr.OOP_RECIPES[oop].items()]
            with st.expander(text("dossier.percentiles")):
                t = pd.DataFrame(rows, columns=["Axis", "Metric", "Weight", "Percentile"])
                st.dataframe(ui.cells(t, "Axis"), hide_index=True, column_config=ui.headers(t, {
                    "Weight": st.column_config.NumberColumn(format="percent"), "Percentile": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100)}))


def finishing(r: pd.Series) -> None:
    st.markdown(text("dossier.finishing_title"))
    if r["understat_data_missing"] == 1:
        st.info(text("dossier.no_understat"))
        return
    rep = {k: v["all"]["value"] for k, v in ui.report("backtest")["repeatability"]["continuous"].items()}
    m = st.columns(4)
    m[0].metric(text("dossier.open_xg"), f"{r['us_open_play_xg_p90']:.2f}", text("dossier.repeatable", rho=rep["us_open_play_xg_p90"]), delta_color="off", delta_arrow="off", help=text("dossier.rho_help"))
    m[1].metric(text("dossier.set_share"), ui.pct(100 * r["us_set_piece_xg_share"], False), text("dossier.partly", rho=rep["us_set_piece_xg_share"]), delta_color="off", delta_arrow="off", help=text("dossier.set_help"))
    m[2].metric(text("dossier.headed_xg"), f"{r['us_headed_xg_p90']:.2f}", text("dossier.partly", rho=rep["us_headed_xg_p90"]), delta_color="off", delta_arrow="off")
    m[3].metric(text("dossier.goals_xg"), f"{r['us_np_goals'] - r['us_npxg']:+.1f}", text("dossier.noise", rho=rep["finishing_p90"]), delta_color="off", delta_arrow="off", help=text("dossier.goals_help"))
    parts = {text("dossier.open_play"): r["us_open_play_xg"], text("dossier.corners"): r["us_corner_xg"], text("dossier.other_set"): r["us_set_piece_other_xg"], text("dossier.free_kicks"): r["us_direct_fk_xg"], text("dossier.penalties"): r["us_pen_xg"]}
    if sum(parts.values()) > 0:
        ui.plot(charts.shot_origin(parts, ui.colours()), "d_shots", text("dossier.shots_alt"))
    st.caption(" · ".join(f"{k} {v:.1f} xG" for k, v in parts.items()) + (text("dossier.taker") if r["set_piece_taker_flag"] == 1 else ""))


def shot_stopping(r: pd.Series) -> None:
    st.markdown(text("dossier.stopping_title"))
    rep = {k: v["all"]["value"] for k, v in ui.report("backtest")["repeatability"]["continuous"].items()}
    m = st.columns(4)
    m[0].metric(text("dossier.stopping_pct"), f"{r['shot_stopping_pct']:.0f}")
    m[1].metric(text("dossier.psxg_eb"), f"{r['eb_psxg_pm_p90']:+.2f}", text("dossier.weak", rho=rep["GK eb_psxg_pm_p90"]), delta_color="off", delta_arrow="off", help=text("dossier.psxg_help"))
    m[2].metric(text("dossier.psxg_raw"), f"{r['psxg_pm']:+.1f}")
    m[3].metric(text("dossier.save_eb"), percent(f"{100 * r['eb_save_pct']:.1f}"))
    st.info(ui.gk_note(), icon="🧤")


def valuation(kind: str, season: int, d: pd.DataFrame, r: pd.Series) -> None:
    st.markdown(text("dossier.value_title"))
    ui.stale_warning(r)
    if pd.isna(r["gap_log"]):
        st.info(text("dossier.no_fair_gk" if kind == "gk" and season < 2020 else "dossier.no_fair"))
        return
    p = ui.peers(kind, season, d, r)
    t = pd.concat([d.loc[[r.name]], p])
    t = t.assign(label=t["player"] + " (" + t["age_june30"].map("{:.1f}".format) + ")")
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.value_bands(t, ui.colours()), "d_value", text("dossier.value_alt"))
    with right:
        where = "dossier.listed_below" if r["mv_entry_eur"] < r["fair_value_low_eur"] else "dossier.listed_above" if r["mv_entry_eur"] > r["fair_value_high_eur"] else "dossier.listed_inside"
        st.markdown(text(where, listed=ui.eur(r["mv_entry_eur"]), low=ui.eur(r["fair_value_low_eur"]), high=ui.eur(r["fair_value_high_eur"]), mid=ui.eur(r["fair_value_mid_eur"])))
        if kind == "out":
            if not r["stale"]:
                if pd.notna(r["peer_edge_pct"]):
                    st.markdown(text("dossier.edge_higher" if r["peer_edge"] > 0 else "dossier.edge_lower", signal=term(r["signal"]), edge=abs(r["peer_edge_pct"])))
            st.caption(ui.signal_note())
            st.caption(text("ui.alpha_note"))
            st.caption(text("dossier.at_club"))
        else:
            st.caption(text("dossier.gk_model"))
    show = pd.DataFrame({"Player": t["player"], "Club": t["primary_club"], "Age": t["age_june30"], "Role": t["ip_role"], "Listed €m": t["mv_entry_eur"] / 1e6, "Fair €m": t["fair_value_mid_eur"] / 1e6, "Gap %": t["gap_pct"],
                         "Team poss. %": t["team_poss_pct"], "TM price": ui.price_flag(t)})
    st.dataframe(ui.cells(show, "Role"), hide_index=True, column_config=ui.headers(show, {
        "Age": st.column_config.NumberColumn(format="%.1f"), "Listed €m": st.column_config.NumberColumn(format="%.1f"), "Fair €m": st.column_config.NumberColumn(format="%.1f"),
        "Gap %": st.column_config.NumberColumn(format="%+.0f%%"), "Team poss. %": st.column_config.NumberColumn(format="%.0f")}))


def fees(r: pd.Series, spells: pd.DataFrame) -> None:
    st.markdown(text("dossier.fees_title"))
    table = ui.report("premiums")
    found, share = logic.playing_status(r, spells)
    names = {logic.REGULAR: text("dossier.status_regular"), logic.FRINGE: text("dossier.status_fringe"), logic.INJURED: text("dossier.status_injured")}
    left, right = st.columns([2, 3])
    options = [ui.ANY, *names]
    choice = left.selectbox(text("dossier.status"), options, format_func=i18n.names(options, lambda x: names[x] if x else text("dossier.status_june", status=names.get(found, text("dossier.status_unknown")))), key=f"d_status_{r['fbref_player_uid']}_{r['season_start']}",
                            help=text("dossier.status_help"))
    status = choice or found
    left.caption(text("dossier.share", share=100 * share, definition=term(table["definitions"]["healthy regular"])))
    june = None if pd.isna(r["mv_entry_eur"]) else r["mv_entry_eur"] / 1e6
    now = left.number_input(text("dossier.mv"), min_value=0.001, value=june, step=0.5, format="%.2f", placeholder=text("dossier.mv_placeholder"), key=f"d_mv_{r['fbref_player_uid']}_{r['season_start']}",
                            help=text("dossier.mv_help"))
    e = logic.fee_estimate(r["mv_entry_eur"], status, table, None if now is None or now == june else now * 1e6)
    if e is None:
        right.info(text("dossier.no_estimate_price" if pd.isna(r["mv_entry_eur"]) and now is None else "dossier.no_estimate_status"))
        return
    a, b = right.columns(2)
    span = lambda x: text("dossier.range", lo=ui.eur(x[0]), hi=ui.eur(x[1]))
    a.metric(text("dossier.summer"), ui.eur(e["summer"]), None if pd.isna(e["summer"]) else span(e["summer_ci"]), delta_color="off", delta_arrow="off")
    lo, hi = e["premium_ci"]
    if e["applied"]:
        b.metric(text("dossier.winter"), ui.eur(e["winter"]), span(e["winter_ci"]), delta_color="off", delta_arrow="off")
        right.success(text("dossier.discount", premium=ui.pct(e["premium_pct"]), ci=ui.ci(lo, hi), winter=e["n_winter"], summer=e["n_summer"]), icon="✅")
        extra = []
        if status == logic.INJURED:
            x = logic.premium_row(table, "of which injured or returning")
            extra.append(text("dossier.injured_alone", premium=ui.pct(x["premium_pct"]), ci=ui.ci(x["premium_pct_lo95"], x["premium_pct_hi95"]), n=x["n_winter"]))
        if e["base"] >= 5e6:
            x = ui.report("backtest")["transfers"]["sensitivity_fee_to_mv_2022_2024"]["price at least EUR 5m"][logic.SEGMENT[status]]
            extra.append(text("dossier.big_prices", premium=ui.pct(x["premium_pct"]["value"]), ci=ui.ci(*x["premium_pct"]["ci95"])))
        for x in extra:
            right.caption("⚠ " + x)
    else:
        b.metric(text("dossier.winter"), ui.eur(e["winter"]), text("dossier.no_winter"), delta_color="off", delta_arrow="off")
        right.info(text("dossier.suggestive", premium=ui.pct(e["premium_pct"]), ci=ui.ci(lo, hi)), icon="ℹ️")
    if now == june:
        x = logic.june_base_error(e["segment"], table, ui.evidence()["winter_price_base"])
        right.warning(text("dossier.june_high" if x["error_pct"] > 0 else "dossier.june_low", n=x["n"], move=100 * x["price_move"], ratio=x["fee_to_june"], error=abs(x["error_pct"])), icon="⚠️")
    if r["stale"]:
        right.caption(text("dossier.fee_stale"))
    right.caption(text("dossier.fee_note"))


def availability(kind: str, season: int, r: pd.Series, spells: pd.DataFrame) -> None:
    st.markdown(text("dossier.context_title"))
    na = text("num.na")
    s = logic.spells_until(spells, logic.cutoff(season))
    missing = r["injury_data_missing"] != 0
    m = st.columns(4)
    if kind == "out":
        gone = r["workload_data_missing"] == 1
        m[0].metric(text("dossier.career"), na if gone else number(r["senior_min_career"]), help=text("dossier.career_help"))
        m[1].metric(text("dossier.pre21"), na if gone else number(r["pre21_senior_min"]))
    else:
        w = ui.official_minutes(r["tm_player_id"], season)
        first = text("dossier.since", season=data.season_label(int(w["season_start"].min()))) if len(w) else ""
        m[0].metric(text("dossier.official", since=first), number(w["minutes"].sum()) if len(w) else na, help=text("dossier.official_help"))
        m[1].metric(text("ui.foot"), ui.foot(r["foot"]))
    m[2].metric(text("dossier.inj_season"), na if missing else f"{r['inj_days_season']:.0f}")
    m[3].metric(text("dossier.inj_3y"), na if missing else f"{r['inj_days_prev_3y']:.0f}")
    u = ui.report("backtest")["u21_workload"]["top_quartile_vs_rest"]["muscle"]
    st.caption(text("dossier.burnout", raw=u["raw"]["effect"], same=u["controlled"]["effect"], lo=u["controlled"]["ci95"][0], hi=u["controlled"]["ci95"][1]))
    if missing:
        st.info(text("dossier.inj_missing"))
    elif not len(s):
        st.info(text("dossier.inj_none"))
    else:
        med = s[s["injury_class"].eq("medical")]
        left, right = st.columns([2, 3])
        by = med.groupby("season_start")["days"].sum().reindex(range(max(int(med["season_start"].min()), season - 7), season + 1), fill_value=0) if len(med) else None
        with left:
            if by is not None:
                ui.plot(charts.injury_days(pd.DataFrame({"season": [data.season_label(t) for t in by.index], "days": by.to_numpy()}), ui.colours()), "d_injuries", text("dossier.days_alt"))
                st.caption(text("dossier.days_note"))
        show = pd.DataFrame({"From": s["from_date"].dt.date, "To": s["end_date"].dt.date, "Days": s["days"], "Injury": s["reasons"], "Muscle": s["has_muscle_injury"].eq(1), "Type": s["injury_class"], "Still out on 30 June": s["active"]})
        right.dataframe(ui.cells(show, "Type"), hide_index=True, height=250, column_config=ui.headers(show))
    if season == data.SEASONS[0]:
        until = ui.contract(r["tm_player_id"])
        st.info(text("dossier.contract", date=i18n.date(until) if until else text("dossier.status_unknown")), icon="📄")


def render() -> None:
    kind, season, d, r = ui.pick_player("d")
    gk, spells = kind == "gk", ui.injuries(r["tm_player_id"])
    header(r, gk)
    st.divider()
    roles(r, gk)
    st.divider()
    shot_stopping(r) if gk else finishing(r)
    st.divider()
    valuation(kind, season, d, r)
    st.divider()
    fees(r, spells)
    st.divider()
    availability(kind, season, r, spells)
