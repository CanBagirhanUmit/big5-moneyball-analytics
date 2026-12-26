"""Tab 3: everything known about one player-season, with what each number is worth."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src import role_recipes as rr
from src.workbench import charts, data, logic, ui


def header(r: pd.Series, gk: bool) -> None:
    st.subheader(f"{r['player']} · {r['primary_club']} · {r['season_label']}")
    with st.container(horizontal=True):
        st.badge(f"{'Goalkeeper' if gk else ui.POSITIONS[r['ip_group']]}", color="gray")
        st.badge(r["primary_league"].split("-", 1)[1], color="gray")
        st.badge(f"Team possession {r['team_poss_pct']:.0f}%" + (" · partial season" if r["partial_season"] else ""), color="blue", icon=":material/sports_soccer:", help=ui.possession_note(r))
        if r["stale"]:
            st.badge(f"Stale price: {r['mv_entry_staleness_days']:.0f} days old", color="orange", icon=":material/warning:")
        if r["n_clubs"] > 1:
            st.badge(f"{r['n_clubs']:.0f} clubs this season", color="gray", help="Statistics cover all of them; club context is that of the club with most minutes.")
    m = st.columns(6)
    m[0].metric("Age on 30 June", f"{r['age_june30']:.1f}")
    m[1].metric("League minutes", f"{r['min']:,.0f}")
    m[2].metric("Strong foot", (r["foot"] or "n/a").title() if isinstance(r["foot"], str) else "n/a")
    m[3].metric("Height", "n/a" if pd.isna(r["height_in_cm"]) else f"{r['height_in_cm']:.0f} cm")
    m[4].metric("Listed price", ui.eur(r["mv_entry_eur"]))
    m[5].metric("Fair value", ui.eur(r["fair_value_mid_eur"]), None if pd.isna(r["gap_pct"]) else f"{r['gap_pct']:+.0f}% gap", delta_color="off", delta_arrow="off")


def roles(r: pd.Series, gk: bool) -> None:
    st.markdown("#### In possession × out of possession")
    a, b = logic.group_roles(r["ip_group"]), logic.oop_roles(r["macro_pos"])
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.role_bars({v: r[k] for k, v in a.items()}, {v: r[k] for k, v in b.items()}, ui.colours()), "d_roles", "Role fits in and out of possession")
    with right:
        st.markdown(f"**In possession:** {r['ip_role']} ({r['ip_role_fit']:.0f})  \n**Out of possession:** {r['oop_role']} ({r['oop_role_fit']:.0f})")
        if gk:
            if r["oop_borderline"] == 1:
                st.caption("The two out-of-possession fits are less than 10 points apart: a borderline label.")
            x = ui.report("backtest")["repeatability"]["continuous"]["GK passes_launch_pct"]
            st.caption(f"Fits are percentiles among the season's Big 5 keepers with 900+ minutes; Balanced is 100 minus the distance between the other two passing fits. Passing style repeats well ({x['all']['value']:.2f}) but less so after a change of club ({x['new_club']['value']:.2f}).")
        else:
            st.markdown(f"**Second role:** {r['ip_role_secondary']}" + (" (borderline, margin under 5)" if r["ip_role_borderline"] == 1 else "") + f"  \n**Cluster:** {r['cluster']} ({100 * r['cluster_prob']:.0f}% membership)")
            st.caption("Fits compare with regulars of the same league, season and position. Defending is possession-adjusted; passing and carrying volume is not.")
        st.caption(ui.possession_note(r) + ".")
        if not gk:
            key = next(k for k, v in rr.ROLES.items() if v["label"] == r["ip_role"])
            oop = next(k for k, v in rr.OOP_BY_POSITION[r["macro_pos"]].items() if v == r["oop_role"])
            name = lambda k: ("Low: " if k[0] == "-" else "") + rr.oop_col(k.lstrip("-")).removesuffix("_lg_pos_pct").replace("padj_", "").replace("_p90", "").replace("_", " ")
            rows = [("In", logic.metric_label(m), w, r[rr.pct_col(m)]) for m, w in rr.ROLES[key]["weights"].items()] + [("Out", name(k), w, r[f"oop_{rr.oop_col(k.lstrip('-'))}"]) for k, w in rr.OOP_RECIPES[oop].items()]
            with st.expander("Percentiles behind both labels"):
                st.dataframe(pd.DataFrame(rows, columns=["Axis", "Metric", "Weight", "Percentile"]), hide_index=True, column_config={
                    "Weight": st.column_config.NumberColumn(format="percent"), "Percentile": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100)})


def finishing(r: pd.Series) -> None:
    st.markdown("#### Finishing and set pieces")
    if r["understat_data_missing"] == 1:
        st.info("No Understat link for this player.")
        return
    rep = {k: v["all"]["value"] for k, v in ui.report("backtest")["repeatability"]["continuous"].items()}
    m = st.columns(4)
    m[0].metric("Open-play xG per 90", f"{r['us_open_play_xg_p90']:.2f}", f"repeatable: {rep['us_open_play_xg_p90']:.2f}", delta_color="off", delta_arrow="off", help="The small number is the rank correlation with the next season.")
    m[1].metric("Set-piece xG share", f"{100 * r['us_set_piece_xg_share']:.0f}%", f"partly repeatable: {rep['us_set_piece_xg_share']:.2f}", delta_color="off", delta_arrow="off", help="Corners and indirect set pieces, shrunk towards the position average because one season has few such shots.")
    m[2].metric("Headed xG per 90", f"{r['us_headed_xg_p90']:.2f}", f"partly repeatable: {rep['us_headed_xg_p90']:.2f}", delta_color="off", delta_arrow="off")
    m[3].metric("Goals minus xG", f"{r['us_np_goals'] - r['us_npxg']:+.1f}", f"noise: {rep['finishing_p90']:.2f}", delta_color="off", delta_arrow="off", help="Without penalties. Describes the season; it says almost nothing about the next one.")
    parts = {"Open play": r["us_open_play_xg"], "Corners": r["us_corner_xg"], "Other set pieces": r["us_set_piece_other_xg"], "Direct free kicks": r["us_direct_fk_xg"], "Penalties": r["us_pen_xg"]}
    if sum(parts.values()) > 0:
        ui.plot(charts.shot_origin(parts, ui.colours()), "d_shots", "Expected goals by origin")
    st.caption(" · ".join(f"{k} {v:.1f} xG" for k, v in parts.items()) + (" · **set-piece taker**" if r["set_piece_taker_flag"] == 1 else ""))


def shot_stopping(r: pd.Series) -> None:
    st.markdown("#### Shot-stopping")
    rep = {k: v["all"]["value"] for k, v in ui.report("backtest")["repeatability"]["continuous"].items()}
    m = st.columns(4)
    m[0].metric("Shot-stopping percentile", f"{r['shot_stopping_pct']:.0f}")
    m[1].metric("PSxG+/- per 90, shrunk (EB)", f"{r['eb_psxg_pm_p90']:+.2f}", f"weak: {rep['GK eb_psxg_pm_p90']:.2f}", delta_color="off", delta_arrow="off", help="Goals prevented after Empirical Bayes shrinkage. The small number is the rank correlation with the next season.")
    m[2].metric("PSxG+/- this season, raw", f"{r['psxg_pm']:+.1f}")
    m[3].metric("Save %, shrunk (EB)", f"{100 * r['eb_save_pct']:.1f}%")
    st.info(ui.gk_note(), icon="🧤")


def valuation(kind: str, season: int, d: pd.DataFrame, r: pd.Series) -> None:
    st.markdown("#### Valuation and matched peers")
    ui.stale_warning(r)
    if pd.isna(r["gap_log"]):
        st.info("No fair value for this player-season" + (": goalkeeper values start in 2020-21." if kind == "gk" and season < 2020 else ": there is no Transfermarkt price to compare with."))
        return
    p = ui.peers(kind, season, d, r)
    t = pd.concat([d.loc[[r.name]], p])
    t = t.assign(label=t["player"] + " (" + t["age_june30"].map("{:.1f}".format) + ")")
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.value_bands(t, ui.colours()), "d_value", "Listed price and fair value range of the player and five matched peers")
    with right:
        where = "below" if r["mv_entry_eur"] < r["fair_value_low_eur"] else "above" if r["mv_entry_eur"] > r["fair_value_high_eur"] else "inside"
        st.markdown(f"Listed at **{ui.eur(r['mv_entry_eur'])}**, {where} the model range of {ui.eur(r['fair_value_low_eur'])} to {ui.eur(r['fair_value_high_eur'])} (P20 to P80, median {ui.eur(r['fair_value_mid_eur'])}).")
        if kind == "out":
            if not r["stale"]:
                if pd.notna(r["peer_edge_pct"]):
                    st.markdown(f"**{r['signal']}**: fair value relative to price is {abs(r['peer_edge_pct']):.0f}% {'higher' if r['peer_edge'] > 0 else 'lower'} than for the five matched peers.")
            st.caption(ui.signal_note() + " " + ui.ALPHA_NOTE)
            st.caption("Fair value means 'at this club': club and league carry a large part of it, and a buyer does not acquire that part.")
        else:
            st.caption("Ridge model on last year's price, club results and keeper metrics. The gap is not a value signal.")
    st.dataframe(pd.DataFrame({"Player": t["player"], "Club": t["primary_club"], "Age": t["age_june30"], "Role": t["ip_role"], "Listed €m": t["mv_entry_eur"] / 1e6, "Fair €m": t["fair_value_mid_eur"] / 1e6, "Gap %": t["gap_pct"],
                               "Team poss. %": t["team_poss_pct"], "TM price": ui.price_flag(t)}), hide_index=True, column_config={
        "Age": st.column_config.NumberColumn(format="%.1f"), "Listed €m": st.column_config.NumberColumn(format="%.1f"), "Fair €m": st.column_config.NumberColumn(format="%.1f"),
        "Gap %": st.column_config.NumberColumn(format="%+.0f%%"), "Team poss. %": st.column_config.NumberColumn(format="%.0f")})


def fees(r: pd.Series, spells: pd.DataFrame) -> None:
    st.markdown("#### Summer and winter fee estimate")
    table = ui.report("premiums")
    found, share = logic.playing_status(r, spells)
    names = {logic.REGULAR: "Healthy regular", logic.FRINGE: "Fringe / out of favour", logic.INJURED: "Injured or returning"}
    left, right = st.columns([2, 3])
    options = [None, *names]
    choice = left.selectbox("Status on the day of the deal", options, format_func=lambda x: f"As on 30 June: {names.get(found, 'unknown')}" if x is None else names[x], key=f"d_status_{r['fbref_player_uid']}_{r['season_start']}",
                            help="A winter deal depends on the autumn, which this season's data does not contain. Set the status you see in January.")
    status = choice or found
    left.caption(f"Played {100 * share:.0f}% of the club's league minutes. Healthy regular: " + table["definitions"]["healthy regular"] + ".")
    june = None if pd.isna(r["mv_entry_eur"]) else r["mv_entry_eur"] / 1e6
    now = left.number_input("Current / pre-window MV (€m)", min_value=0.001, value=june, step=0.5, format="%.2f", placeholder="Transfermarkt price before the window", key=f"d_mv_{r['fbref_player_uid']}_{r['season_start']}",
                            help="Used for the winter figure only. It starts at the listed price of 30 June, and the winter ratio assumes that this price has not changed when the window opens.")
    e = logic.fee_estimate(r["mv_entry_eur"], status, table, None if now is None or now == june else now * 1e6)
    if e is None:
        right.info("No estimate: " + ("there is no listed price. Enter a current one on the left." if pd.isna(r["mv_entry_eur"]) and now is None else "the injury record is missing, so the status is unknown. Set it on the left."))
        return
    a, b = right.columns(2)
    a.metric("Summer, typical fee", ui.eur(e["summer"]), None if pd.isna(e["summer"]) else f"{ui.eur(e['summer_ci'][0])} to {ui.eur(e['summer_ci'][1])}", delta_color="off", delta_arrow="off")
    lo, hi = e["premium_ci"]
    if e["applied"]:
        b.metric("Winter, typical fee", ui.eur(e["winter"]), f"{ui.eur(e['winter_ci'][0])} to {ui.eur(e['winter_ci'][1])}", delta_color="off", delta_arrow="off")
        right.success(f"**Winter fringe/injured discount applied: {ui.pct(e['premium_pct'])}**, 95% CI {ui.ci(lo, hi)}, against a summer deal ({e['n_winter']} winter and {e['n_summer']} summer deals).", icon="✅")
        extra = []
        if status == logic.INJURED:
            x = logic.premium_row(table, "of which injured or returning")
            extra.append(f"The discount was measured on fringe and injured players together. For injured players alone it is undecided: {ui.pct(x['premium_pct'])} {ui.ci(x['premium_pct_lo95'], x['premium_pct_hi95'])}, {x['n_winter']} winter deals.")
        if e["base"] >= 5e6:
            x = ui.report("backtest")["transfers"]["sensitivity_fee_to_mv_2022_2024"]["price at least EUR 5m"][logic.SEGMENT[status]]
            extra.append(f"For prices of €5m and more it is weaker and no longer certain: {ui.pct(x['premium_pct']['value'])} {ui.ci(*x['premium_pct']['ci95'])}.")
        for x in extra:
            right.caption("⚠ " + x)
    else:
        b.metric("Winter, typical fee", ui.eur(e["winter"]), "no winter adjustment", delta_color="off", delta_arrow="off")
        right.info(f"**Suggestive only, not applied:** the winter premium for healthy regulars is {ui.pct(e['premium_pct'])}, 95% CI {ui.ci(lo, hi)}. The interval touches zero (`usable: false`), so both windows use the same ratio of fee to price.", icon="ℹ️")
    if now == june:
        x = logic.june_base_error(e["segment"], table, ui.evidence()["winter_price_base"])
        right.warning(f"**The winter figure assumes that the price of 30 June still holds.** It usually does not: in {x['n']} past winter deals of this group the price had moved to {100 * x['price_move']:.0f}% of its June level, and the median fee was {x['fee_to_june']:.2f} times the June price. "
                      f"With the June price this estimate would have been about {abs(x['error_pct']):.0f}% too {'high' if x['error_pct'] > 0 else 'low'}. Enter the current price on the left.", icon="⚠️")
    if r["stale"]:
        right.caption("⚠ The listed price behind this estimate is stale.")
    right.caption("Median of paid permanent deals 2022-23 to 2024-25 relative to the last price before each deal. The ranges describe that median, not one deal: single fees scatter far wider. Loans, free transfers and add-ons are not in it.")


def availability(kind: str, season: int, r: pd.Series, spells: pd.DataFrame) -> None:
    st.markdown("#### Availability and context")
    s = logic.spells_until(spells, logic.cutoff(season))
    missing = r["injury_data_missing"] != 0
    m = st.columns(4)
    if kind == "out":
        gone = r["workload_data_missing"] == 1
        m[0].metric("Senior career minutes", "n/a" if gone else f"{r['senior_min_career']:,.0f}", help="Club football up to 30 June, partly estimated from appearances. National-team minutes are missing.")
        m[1].metric("Senior minutes before 21", "n/a" if gone else f"{r['pre21_senior_min']:,.0f}")
    else:
        w = ui.official_minutes(r["tm_player_id"], season)
        first = f"since {data.season_label(int(w['season_start'].min()))}" if len(w) else ""
        m[0].metric(f"Official minutes {first}", f"{w['minutes'].sum():,.0f}" if len(w) else "n/a", help="Transfermarkt match data starts in 2016-17; earlier minutes are not included.")
        m[1].metric("Strong foot", r["foot"].title() if isinstance(r["foot"], str) else "n/a")
    m[2].metric("Injury days this season", "n/a" if missing else f"{r['inj_days_season']:.0f}")
    m[3].metric("Injury days, last 3 seasons", "n/a" if missing else f"{r['inj_days_prev_3y']:.0f}")
    u = ui.report("backtest")["u21_workload"]["top_quartile_vs_rest"]["muscle"]
    st.caption(f"No burnout flag on purpose: heavy football before 21 went with more muscle injuries over the next three years in the raw data (odds ratio {u['raw']['effect']:.2f}), but not once players of similar age, price, position and league are compared "
               f"({u['controlled']['effect']:.2f}, {u['controlled']['ci95'][0]:.2f} to {u['controlled']['ci95'][1]:.2f}). Later effects cannot be seen yet.")
    if missing:
        st.info("This player is missing in the injury source, which is not the same as never injured.")
    elif not len(s):
        st.info("No injury on record up to this date. The source cannot tell this apart from an unrecorded one.")
    else:
        med = s[s["injury_class"].eq("medical")]
        left, right = st.columns([2, 3])
        by = med.groupby("season_start")["days"].sum().reindex(range(max(int(med["season_start"].min()), season - 7), season + 1), fill_value=0) if len(med) else None
        with left:
            if by is not None:
                ui.plot(charts.injury_days(pd.DataFrame({"season": [data.season_label(t) for t in by.index], "days": by.to_numpy()}), ui.colours()), "d_injuries", "Days out per season")
                st.caption("Days of each injury, by the season in which it started. Overlapping records can count twice.")
        right.dataframe(pd.DataFrame({"From": s["from_date"].dt.date, "To": s["end_date"].dt.date, "Days": s["days"], "Injury": s["reasons"], "Muscle": s["has_muscle_injury"].eq(1), "Type": s["injury_class"], "Still out on 30 June": s["active"]}),
                        hide_index=True, height=250)
    if season == data.SEASONS[0]:
        st.info(f"**Contract until {ui.contract(r['tm_player_id']) or 'unknown'}**. *Snapshot context only — NOT a model input.* Transfermarkt as of July 2026, so it may belong to a later club or a new deal.", icon="📄")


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
