"""Tab 2: closest tactical matches of a reference player."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.workbench import charts, data, logic, ui


def render() -> None:
    kind, season, home, ref = ui.pick_player("t")
    a, b, c, e = st.columns([1.4, 1.4, 1.6, 1.4], vertical_alignment="bottom")
    pool_season = a.selectbox("Look for twins in", data.SEASONS, index=data.SEASONS.index(season), format_func=data.season_label, key=f"t_pool_season_{season}")
    max_mv = b.number_input("Max listed price (€m)", min_value=0.1, value=None, step=5.0, placeholder="No limit", key="t_budget")
    leagues = c.multiselect("League", sorted(home["primary_league"].unique()), format_func=lambda x: x.split("-", 1)[1], placeholder="All leagues", key="t_league")
    n = e.slider("Matches shown", 10, 15, 12, key="t_n")
    a, b, c = st.columns(3)
    cheaper = a.toggle("Cheaper than reference", value=True, key="t_cheaper", disabled=pd.isna(ref["mv_entry_eur"]))
    younger = b.toggle("Same age or younger", key="t_younger")
    fresh = c.toggle("Exclude stale TM prices >180d", value=True, key="t_fresh")

    m = st.columns([2.2, 2.2, 1, 1, 1.2])
    m[0].markdown(f"In possession  \n**{ref['ip_role']}** (fit {ref['ip_role_fit']:.0f})")
    m[1].markdown(f"Out of possession  \n**{ref['oop_role']}** (fit {ref['oop_role_fit']:.0f})")
    m[2].metric("Age on 30 June", f"{ref['age_june30']:.1f}")
    m[3].metric("Listed price", ui.eur(ref["mv_entry_eur"]))
    m[4].metric("Team possession", f"{ref['team_poss_pct']:.0f}%")
    ui.stale_warning(ref)

    pool = ui.frame(kind, pool_season)
    t = logic.twins(ref, home, pool, ui.reference(kind), n, cheaper and pd.notna(ref["mv_entry_eur"]), younger, None if max_mv is None else max_mv * 1e6, fresh, leagues)
    group = pool[pool["min"].ge(data.REG) & pool["ip_group"].eq(ref["ip_group"]) & pool["fbref_player_uid"].ne(ref["fbref_player_uid"])]
    if (k := int(group["mv_entry_eur"].isna().sum())) and (max_mv is not None or cheaper and pd.notna(ref["mv_entry_eur"])):
        st.caption(f"{k} player{'s' * (k > 1)} of this position without a listed price {'are' if k > 1 else 'is'} left out, because the price filters cannot be checked.")
    if not len(t):
        st.info("No player passes these filters. Raise the price limit or allow older players.")
        return
    show = pd.DataFrame({"Player": t["player"], "Club": t["primary_club"], "League": t["primary_league"].str.split("-", n=1).str[1], "Similarity %": t["similarity"], "IP role": t["ip_role"], "Δ IP fit": t["ip_delta"],
                         "OOP role": t["oop_role"], "Δ OOP fit": t["oop_delta"], "Age": t["age_june30"], "Δ Age": t["age_delta"], "Listed €m": t["mv_entry_eur"] / 1e6, "Fair €m": t["fair_value_mid_eur"] / 1e6,
                         "Saving €m": t["saving_eur"] / 1e6, "Saving %": t["saving_pct"], "Team poss. %": t["team_poss_pct"], "Foot": t["foot"], "Min": t["min"], "Value signal": t["signal"], "TM price": ui.price_flag(t)})
    num = st.column_config.NumberColumn
    st.dataframe(show.drop(columns="Value signal") if kind == "gk" else show, hide_index=True, key="t_table", column_config={
        "Player": st.column_config.TextColumn(pinned=True),
        "Similarity %": st.column_config.ProgressColumn(format="%.0f", min_value=0, max_value=100, help="Share of players whose own next season is at least this far away. 50 = as alike as a typical player and the same player one year later."),
        "Δ IP fit": num(format="%+.0f", help=f"Fit in the reference's role ({ref['ip_role']}) minus the reference's fit"), "Δ OOP fit": num(format="%+.0f", help=f"Same for {ref['oop_role']}"),
        "Age": num(format="%.1f"), "Δ Age": num(format="%+.1f"), "Listed €m": num(format="%.1f"), "Fair €m": num(format="%.1f"), "Saving €m": num(format="%.1f"), "Saving %": num(format="%.0f%%"),
        "Team poss. %": num(format="%.0f"), "Min": num(format="%d")})
    st.caption("**Similar style, not equal quality.** The distance compares the shape of the role profile inside the season and position group; a large negative Δ fit means the same shape at a lower level. "
               "Percentiles are taken inside each league, so the level of the league is not in the score." + (" Goalkeepers are compared on four fits only, so matches are broad." if kind == "gk" else ""))

    names = dict(zip(t["fbref_player_uid"], t["player"] + " · " + t["primary_club"]))
    uid = st.selectbox("Compare side by side", list(names), format_func=names.get, key=f"t_compare_{ref['fbref_player_uid']}_{season}_{pool_season}")
    x = t[t["fbref_player_uid"].eq(uid)].iloc[0]
    left, right = st.columns([3, 2])
    roles = logic.group_roles(ref["ip_group"]) | logic.oop_roles(ref["macro_pos"])
    with left:
        ui.plot(charts.comparison_bars(list(roles.values()), [ref[k] for k in roles], [x[k] for k in roles], (ref["player"], x["player"]), ui.colours()), "t_chart", "Role fits of both players")
    fair = lambda r: "n/a" if pd.isna(r["fair_value_mid_eur"]) else f"{ui.eur(r['fair_value_mid_eur'])} ({ui.eur(r['fair_value_low_eur'])} – {ui.eur(r['fair_value_high_eur'])})"
    rows = {"Tactical similarity": ("100%", f"{x['similarity']:.0f}%"), "Season": (ref["season_label"], x["season_label"]), "Age": (f"{ref['age_june30']:.1f}", f"{x['age_june30']:.1f} ({x['age_delta']:+.1f})"),
            "Listed price": (ui.eur(ref["mv_entry_eur"]), ui.eur(x["mv_entry_eur"])), "Fair value (P20 – P80)": (fair(ref), fair(x)),
            "Saving on listed price": ("", "n/a" if pd.isna(x["saving_eur"]) else f"{'-' if x['saving_eur'] < 0 else ''}{ui.eur(abs(x['saving_eur']))} ({x['saving_pct']:.0f}%)"),
            "Team possession": (f"{ref['team_poss_pct']:.0f}%", f"{x['team_poss_pct']:.0f}%"), "Strong foot": (ref["foot"] or "n/a", x["foot"] or "n/a"), "Minutes": (f"{ref['min']:,.0f}", f"{x['min']:,.0f}")}
    with right:
        st.table(pd.DataFrame(rows, index=[ref["player"], x["player"]] if ref["player"] != x["player"] else ["Reference", "Match"]).T)
    st.caption(ui.gk_note() if kind == "gk" else ui.ALPHA_NOTE)
