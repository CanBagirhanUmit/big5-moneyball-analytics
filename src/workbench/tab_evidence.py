"""Tab 4: what the signals are worth. Every number comes from the four report files and evidence.json."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.workbench import charts, i18n, logic, ui
from src.workbench.i18n import term, text

row = lambda label, x, n=None, key="value": {"label": label, "value": x[key], "lo": x["ci95"][0], "hi": x["ci95"][1], "n": n if n is not None else x.get("n")}
SIGNALS = {"GK passes_launch_pct": "Passing style: launch share", "GK short_med_att_p90": "Passing style: short passes per 90", "open_play_sca_p90": "Open-play shot creation per 90", "GK launched_cmp_pct": "Long-pass completion",
           "us_open_play_xg_p90": "Open-play xG per 90", "GK opa_p90": "Sweeping actions per 90", "dead_ball_sca_share": "Dead-ball share of shot creation", "opportunity_gap_log": "Valuation gap",
           "us_headed_xg_p90": "Headed xG per 90", "us_set_piece_xg_share": "Set-piece xG share", "GK save_pct": "Save %", "GK psxg_pm_p90": "PSxG+/- per 90", "finishing_p90": "Goals minus xG per 90"}
BLIND = {"wages": "Wages", "contract years": "Contract history", "off-ball movement and speed": "Off-ball speed and coordinates", "international tournaments": "Tournament minutes"}


def numbers(t: pd.DataFrame, nd: int = 3) -> None:
    with st.expander(text("ev.table")):
        t = t.rename(columns={"label": "Group", "value": "Estimate", "lo": "95% low", "hi": "95% high", "series": "Comparison"}).round(nd)
        st.dataframe(ui.cells(t, "kind"), hide_index=True, column_config=ui.headers(t))


def fresh(o: dict, r: dict, c: dict) -> None:
    """The season that was tested once, with rules fixed before: the same comparisons beside the earlier seasons."""
    st.markdown(text("ev.fresh_title"))
    new, e = r["descriptive"]["outfield"], ui.evidence()["peer_signal"]
    young, simple = "Strong Value vs every player <= 22", "Strong Value vs largest spreadsheet gap"
    rows = {"ev.fresh_peers": (o["matched_controls"]["all"]["mean_log"], o["matched_controls"]["all"]["n"], r["main_test"]["result"]["mean_log"], r["main_test"]["result"]["n"]),
            "ev.fresh_app": (e["by_signal"][logic.UP], None, r["second_test"]["result"], None),
            "ev.fresh_22": (o["strategy_differences"][young]["mean_log"], o["strategy_differences"][young]["n_a"], new["strategy_differences"][young]["mean_log"], new["strategy_differences"][young]["n_a"]),
            "ev.fresh_regression": (o["strategy_differences"][simple]["mean_log"], o["strategy_differences"][simple]["n_a"], new["strategy_differences"][simple]["mean_log"], new["strategy_differences"][simple]["n_a"])}
    s = {text("ev.fresh_old"): pd.DataFrame([row(text(k), a, n) for k, (a, n, _, _) in rows.items()]), text("ev.fresh_new"): pd.DataFrame([row(text(k), b, n) for k, (_, _, b, n) in rows.items()])}
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.intervals(s, c, text("ev.growth_axis"), nd=3), "e_fresh_season", text("ev.fresh_alt"))
        numbers(pd.concat([t.assign(series=k) for k, t in s.items()]))
    m, x, mid = r["main_test"], r["second_test"]["result"], r["main_test"]["by_age_band"]["23-26"]["mean_log"]
    strict = new["stratified_difference"]
    with right:
        st.markdown(text("ev.fresh_text", verdict=term(m["verdict"]), main=m["result"]["mean_log"]["value"], signal=term(logic.UP), app=x["value"], **ui.estimate("mid", mid), **ui.estimate("strict", strict),
                         cheaper=-100 * math.expm1(m["result"]["balance_log_price"]), date=i18n.date(r["sample"]["latest_outcome_date"], "%B")))
        st.caption(text("ev.fresh_note"))


def alpha(o: dict, c: dict) -> None:
    st.markdown(text("ev.alpha_title"))
    m = o["matched_controls"]
    left, right = st.columns(2)
    with left:
        st.markdown(text("ev.alpha_yes"))
        t = pd.DataFrame([row(text(k), m[v]["mean_log"], m[v]["n"]) for k, v in (("ev.age_all", "all"), ("ev.age_22", "<=22"), ("ev.age_26", "23-26"), ("ev.age_27", "27+"))])
        ui.plot(charts.intervals({text("ev.sv_minus_peers"): t}, c, text("ev.growth_axis"), nd=3), "e_alpha", text("ev.alpha_alt"))
        y = m["<=22"]
        st.caption(text("ev.young_note", n=y["n"], years=abs(y["balance_age_years"]), median=y["median_log"]["value"]))
        numbers(t)
    with right:
        st.markdown(text("ev.alpha_no"))
        s = o["strategies"]
        t = pd.DataFrame([row(text(k), s[v]["mean_log_vs_season"], s[v]["n"]) for k, v in (("ev.list_model", "Strong Value (model)"), ("ev.list_22", "Naive: every player <= 22"), ("ev.list_rise", "Naive: largest price rise last year"),
                                                                                       ("ev.list_regression", "Naive: largest spreadsheet gap"), ("ev.list_cheap", "Naive: cheap starters"))])
        ui.plot(charts.intervals({text("ev.pick_list"): t}, c, text("ev.naive_axis"), nd=3), "e_naive", text("ev.naive_alt"))
        x = o["strategy_differences"]["Strong Value vs every player <= 22"]["mean_log"]
        st.caption(text("ev.young_wins", v=-x["value"], lo=-x["ci95"][1], hi=-x["ci95"][0]))
        y = o["strategy_differences"]["Strong Value vs largest spreadsheet gap"]["mean_log"]
        st.caption(text("ev.regression_wins", v=-y["value"], lo=-y["ci95"][1], hi=-y["ci95"][0]))
        numbers(t)
    st.markdown(text("ev.app_signal"))
    e = ui.evidence()["peer_signal"]
    t = pd.DataFrame([row(term(k), x) for k, x in e["by_signal"].items()] + [row(text("ev.signal_22", signal=term(logic.UP)), e["favoured_up_to_22"])])
    left, right = st.columns([1.3, 1])
    with left:
        ui.plot(charts.intervals({text("ev.against_app"): t}, c, text("ev.growth_axis"), nd=3), "e_signal", text("ev.signal_alt"))
    with right:
        st.markdown(ui.signal_note())
        st.markdown(text("ev.signal_short"))
    numbers(t)
    st.caption(text("ev.alpha_note", n=o["with_outcome"]))


def winter(table: dict, c: dict) -> None:
    st.markdown(text("ev.winter_title"))
    r = [x for x in table["rows"] if x["primary"] and x["metric"] == "fee / MV_pre"]
    t = pd.DataFrame([{"label": term(x["segment"]).replace("of which ", "… "), "value": x["premium_pct"], "lo": x["premium_pct_lo95"], "hi": x["premium_pct_hi95"], "n": x["n_winter"], "usable": x["usable"]} for x in r])
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.intervals({text("ev.winter_premium"): t}, c, text("ev.winter_axis"), suffix="%", nd=0), "e_winter", text("ev.winter_alt"))
    with right:
        big = ui.report("backtest")["transfers"]["sensitivity_fee_to_mv_2022_2024"]["price at least EUR 5m"]["Fringe / out of favour / injured"]
        base, hurt = ui.evidence()["winter_price_base"]["segments"]["Fringe / out of favour / injured"], next(x for x in r if "injured or returning" in x["segment"])
        fringe, regular = (next(x for x in r if x["segment"].startswith(s)) for s in ("Fringe", "Healthy"))
        both = lambda name, x: {name: ui.pct(x["premium_pct"]), f"{name}_ci": ui.ci(x["premium_pct_lo95"], x["premium_pct_hi95"])}
        st.markdown(text("ev.winter_text", **both("fringe", fringe), **both("hurt", hurt), **both("regular", regular), big=ui.pct(big["premium_pct"]["value"]), big_ci=ui.ci(*big["premium_pct"]["ci95"]), ratio=base["fee_to_june_price"]["value"]))
    numbers(t, 1)


def u21(u: dict, c: dict) -> None:
    st.markdown(text("ev.u21_title"))
    top = u["top_quartile_vs_rest"]
    pick = lambda ys, k: pd.DataFrame([row(text(label), top[y][k], key="effect") for y, label in ys])
    odds = [("muscle", "ev.u21_muscle"), ("severe", "ev.u21_severe"), ("injuries_per_minute", "ev.u21_per_minute")]
    days = [("inj_days", "ev.u21_days"), ("muscle_days", "ev.u21_muscle_days"), ("games_missed", "ev.u21_games")]
    left, right = st.columns(2)
    for col, ys, zero, log, title, key in ((left, odds, 1.0, True, text("ev.u21_ratio_axis"), "e_u21_odds"), (right, days, 0.0, False, text("ev.u21_days_axis"), "e_u21_days")):
        s = {text("ev.u21_raw"): pick(ys, "raw"), text("ev.u21_same"): pick(ys, "controlled")}
        with col:
            ui.plot(charts.intervals(s, c, title, zero=zero, log=log, nd=2 if log else 1), key, title)
            numbers(pd.concat([t.assign(series=k) for k, t in s.items()]), 2)
    m = top["muscle"]
    st.caption(text("ev.u21_note", n=u["players"], raw=m["raw"]["effect"], same=m["controlled"]["effect"]))


def repeats(r: dict, roles: dict, c: dict) -> None:
    st.markdown(text("ev.repeat_title"))
    k = r["continuous"]
    t = pd.DataFrame([{**row(text("ev.gk_prefix", label=term(label)) if s.startswith("GK") else term(label), k[s]["all"]), "kind": "Goalkeepers" if s.startswith("GK") else "Outfield", "new club": k[s]["new_club"]["value"]} for s, label in SIGNALS.items()]).sort_values("value", ascending=False)
    left, right = st.columns(2)
    with left:
        ui.plot(charts.ladder(t, c), "e_ladder", text("ev.repeat_alt"))
        numbers(t, 2)
    with right:
        st.markdown(text("ev.repeat_roles"))
        s, p = roles["stability"]["by_role"], roles["spearman_with_own_possession"]
        q = pd.DataFrame([{"In-possession role": v["role"], "Next season": v["spearman"], "After a move": v["spearman_new_club"], "Team possession": p[x]} for x, v in s.items()]).sort_values("Next season", ascending=False)
        st.dataframe(ui.cells(q, "In-possession role"), hide_index=True, height=460, column_config=ui.headers(q, {x: st.column_config.NumberColumn(format="%.2f", help=h) for x, h in (
            ("Next season", text("ev.next_help")), ("After a move", text("ev.move_help")), ("Team possession", text("ev.poss_help")))}))
        x = r["roles"]
        st.caption(text("ev.same_label", list=", ".join(text("ev.same_item", role=term(a), same=100 * v["same_label"]["value"], chance=100 * v["by_chance"]) for a, v in x.items())))


def limits(b: dict) -> None:
    st.markdown(text("ev.limits_title"))
    x = b["blind_spots"]
    order = [*BLIND, *(k for k in x if k not in BLIND)]
    st.table(pd.DataFrame({term("What is missing"): [term(BLIND.get(k, k.capitalize())) for k in order], term("Why it matters"): [term(x[k]) for k in order]}).set_index(term("What is missing")))
    st.markdown(text("ev.misses"))
    a, c = st.columns([1.4, 4], vertical_alignment="bottom")
    pool, fresh = a.segmented_control(text("ev.pool"), list(ui.POOLS), format_func=i18n.names(ui.POOLS), default="Outfield", required=True, key="e_pool"), c.toggle(text("ev.current_only"), key="e_fresh")
    m = pd.DataFrame(b["misses_2024_25"][pool.lower()]["largest_log_fresh_prices" if fresh else "largest_log"])
    t = pd.DataFrame({"Player": m["player"], "Club": m["primary_club"], "Listed €m": m["mv_entry_eur"] / 1e6, "Model €m": m["fair_value_mid_eur"] / 1e6, "Model is": m["model_is"], "Main cause": m["main_cause"], "Price age, days": m["mv_entry_staleness_days"]})
    st.dataframe(ui.cells(t, "Model is", "Main cause"), hide_index=True, column_config=ui.headers(t, {x: st.column_config.NumberColumn(format="%.1f") for x in ("Listed €m", "Model €m")}))
    if pool == "Outfield" and not fresh:
        st.caption(text("ev.misses_note", n=int(m["main_cause"].eq("stale price").sum())))


def render() -> None:
    b, c = ui.report("backtest"), ui.colours()
    alpha(b["alpha_backtest"]["outfield"], c)
    fresh(b["alpha_backtest"]["outfield"], ui.report("fresh"), c)
    st.info(ui.gk_note(), icon="🧤")
    st.divider()
    winter(ui.report("premiums"), c)
    st.divider()
    u21(b["u21_workload"], c)
    st.divider()
    repeats(b["repeatability"], ui.report("roles"), c)
    st.divider()
    limits(b)
