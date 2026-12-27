"""Tab 4: what the signals are worth. Every number comes from the four report files and evidence.json."""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from src.workbench import charts, logic, ui

row = lambda label, x, n=None, key="value": {"label": label, "value": x[key], "lo": x["ci95"][0], "hi": x["ci95"][1], "n": n if n is not None else x.get("n")}
SIGNALS = {"GK passes_launch_pct": "Passing style: launch share", "GK short_med_att_p90": "Passing style: short passes per 90", "open_play_sca_p90": "Open-play shot creation per 90", "GK launched_cmp_pct": "Long-pass completion",
           "us_open_play_xg_p90": "Open-play xG per 90", "GK opa_p90": "Sweeping actions per 90", "dead_ball_sca_share": "Dead-ball share of shot creation", "opportunity_gap_log": "Valuation gap",
           "us_headed_xg_p90": "Headed xG per 90", "us_set_piece_xg_share": "Set-piece xG share", "GK save_pct": "Save %", "GK psxg_pm_p90": "PSxG+/- per 90", "finishing_p90": "Goals minus xG per 90"}
BLIND = {"wages": "Wages", "contract years": "Contract history", "off-ball movement and speed": "Off-ball speed and coordinates", "international tournaments": "Tournament minutes"}


def numbers(t: pd.DataFrame, nd: int = 3) -> None:
    with st.expander("Table"):
        st.dataframe(t.rename(columns={"label": "Group", "value": "Estimate", "lo": "95% low", "hi": "95% high", "series": "Model"}).round(nd), hide_index=True)


def fresh(o: dict, r: dict, c: dict) -> None:
    """The season that was tested once, with rules fixed before: the same comparisons beside the earlier seasons."""
    st.markdown("**One fresh season: 2024-25 picks at prices of June 2026.** The rules were written down before the run")
    new, e = r["descriptive"]["outfield"], ui.evidence()["peer_signal"]
    young, simple = "Strong Value vs every player <= 22", "Strong Value vs largest spreadsheet gap"
    rows = {"Strong Value vs peers": (o["matched_controls"]["all"]["mean_log"], o["matched_controls"]["all"]["n"], r["main_test"]["result"]["mean_log"], r["main_test"]["result"]["n"]),
            "Favoured vs the app's peers": (e["by_signal"][logic.UP], None, r["second_test"]["result"], None),
            "Strong Value vs everyone up to 22": (o["strategy_differences"][young]["mean_log"], o["strategy_differences"][young]["n_a"], new["strategy_differences"][young]["mean_log"], new["strategy_differences"][young]["n_a"]),
            "Strong Value vs simple regression": (o["strategy_differences"][simple]["mean_log"], o["strategy_differences"][simple]["n_a"], new["strategy_differences"][simple]["mean_log"], new["strategy_differences"][simple]["n_a"])}
    s = {"2020-21 to 2023-24": pd.DataFrame([row(k, a, n) for k, (a, n, _, _) in rows.items()]), "2024-25, fresh": pd.DataFrame([row(k, b, n) for k, (_, _, b, n) in rows.items()])}
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.intervals(s, c, "Extra price growth in one year, log points", nd=3), "e_fresh_season", "2024-25 picks against the earlier seasons")
        numbers(pd.concat([t.assign(series=k) for k, t in s.items()]))
    m, x, mid = r["main_test"], r["second_test"]["result"], r["main_test"]["by_age_band"]["23-26"]["mean_log"]
    strict = new["stratified_difference"]
    with right:
        st.markdown(f"- **Between similar players: {m['verdict']}.** Strong Value {m['result']['mean_log']['value']:+.3f}, players this app marks '{logic.UP}' {x['value']:+.3f}. Both intervals exclude zero.\n"
                    f"- **As a buy list: still no.** Everyone up to 22 did better again.\n"
                    f"- **Weaker spots.** Ages 23 to 26 are undecided ({mid['value']:+.3f}, {mid['ci95'][0]:.3f} to {mid['ci95'][1]:.3f}). The Strong Value players were {-100 * math.expm1(m['result']['balance_log_price']):.0f}% cheaper than their peers, "
                    f"and a stricter comparison inside age, price and position groups includes zero ({strict['value']:+.3f}, {strict['ci95'][0]:.3f} to {strict['ci95'][1]:.3f}).\n"
                    f"- One season, prices up to {pd.Timestamp(r['sample']['latest_outcome_date']):%d %B %Y}.")
        st.caption("Player statistics end with 2024-25, the last full Opta season on FBref. 2025-26 serves only as this price check.")


def alpha(o: dict, c: dict) -> None:
    st.markdown("### 1. Does the valuation gap work?")
    m = o["matched_controls"]
    left, right = st.columns(2)
    with left:
        st.markdown("**Yes, between similar players.** Strong Value against five peers of the same season and position and of similar age and price. Players the model also calls undervalued are left out of these peers")
        t = pd.DataFrame([row(k, m[v]["mean_log"], m[v]["n"]) for k, v in (("All ages", "all"), ("Up to 22", "<=22"), ("23 to 26", "23-26"), ("27 and older", "27+"))])
        ui.plot(charts.intervals({"Strong Value minus peers": t}, c, "Extra price growth in one year, log points", nd=3), "e_alpha", "Matched-peer alpha by age band")
        y = m["<=22"]
        st.caption(f"The youngest group is small (n = {y['n']}) and its players are {abs(y['balance_age_years']):.1f} years younger than their peers, which helps them. Its median ({y['median_log']['value']:+.2f}) has an interval that touches zero.")
        numbers(t)
        st.markdown("**The signal of this app is weaker,** because its five peers can be undervalued too")
        e = ui.evidence()["peer_signal"]
        t = pd.DataFrame([row(k, x) for k, x in e["by_signal"].items()] + [row(f"{logic.UP}, up to 22", e["favoured_up_to_22"])])
        ui.plot(charts.intervals({"Against the app's peers": t}, c, "Extra price growth in one year, log points", nd=3), "e_signal", "Price growth by value signal of the app")
        st.caption(ui.signal_note())
        numbers(t)
    with right:
        st.markdown("**No, as a stand-alone buy list.** Price growth of each pick list against the season average")
        s = o["strategies"]
        t = pd.DataFrame([row(k, s[v]["mean_log_vs_season"], s[v]["n"]) for k, v in (("Strong Value (model)", "Strong Value (model)"), ("Everyone up to 22", "Naive: every player <= 22"), ("Largest price rise last year", "Naive: largest price rise last year"),
                                                                                       ("Simple regression gap", "Naive: largest spreadsheet gap"), ("Cheap starters", "Naive: cheap starters"))])
        ui.plot(charts.intervals({"Pick list": t}, c, "Price growth against the season average, log points", nd=3), "e_naive", "Model pick list against naive baselines")
        x = o["strategy_differences"]["Strong Value vs every player <= 22"]["mean_log"]
        st.caption(f"Buying everyone up to 22 beats the model list by {-x['value']:.3f} ({-x['ci95'][1]:.3f} to {-x['ci95'][0]:.3f}). Age matters more than the gap, so use the gap only after age, price and role are fixed.")
        y = o["strategy_differences"]["Strong Value vs largest spreadsheet gap"]["mean_log"]
        st.caption(f"**A simple regression also beats it:** the largest gaps of an age, position, league and minutes regression did better by {-y['value']:.3f} ({-y['ci95'][1]:.3f} to {-y['ci95'][0]:.3f}).")
        numbers(t)
    st.caption(f"{o['with_outcome']:,} outfield signals, 2020-21 to 2023-24, price one year later. This part stops at prices of 30 June 2025; the 2024-25 picks are tested separately below. Two-year outcomes were planned but not evaluated. Transfermarkt prices are crowd estimates: this shows the crowd moving towards the model, not profit.")


def winter(table: dict, c: dict) -> None:
    st.markdown("### 2. Winter against summer fees")
    r = [x for x in table["rows"] if x["primary"] and x["metric"] == "fee / MV_pre"]
    t = pd.DataFrame([{"label": x["segment"].replace("of which ", "… "), "value": x["premium_pct"], "lo": x["premium_pct_lo95"], "hi": x["premium_pct_hi95"], "n": x["n_winter"], "usable": x["usable"]} for x in r])
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.intervals({"Winter premium": t}, c, "Winter fee against summer fee, each relative to listed price, %", suffix="%", nd=0), "e_winter", "Winter premium by group")
    with right:
        big = ui.report("backtest")["transfers"]["sensitivity_fee_to_mv_2022_2024"]["price at least EUR 5m"]["Fringe / out of favour / injured"]
        base, hurt = ui.evidence()["winter_price_base"]["segments"]["Fringe / out of favour / injured"], next(x for x in r if "injured or returning" in x["segment"])
        fringe, regular = (next(x for x in r if x["segment"].startswith(s)) for s in ("Fringe", "Healthy"))
        st.markdown(f"- **Fringe or injured: {ui.pct(fringe['premium_pct'])} {ui.ci(fringe['premium_pct_lo95'], fringe['premium_pct_hi95'])}.** The interval excludes zero, so the fee estimate applies it. It is uncertain for prices of €5m and more ({ui.pct(big['premium_pct']['value'])} {ui.ci(*big['premium_pct']['ci95'])}) and for injured players alone ({ui.pct(hurt['premium_pct'])} {ui.ci(hurt['premium_pct_lo95'], hurt['premium_pct_hi95'])}).\n"
                    f"- **Healthy regulars: {ui.pct(regular['premium_pct'])} {ui.ci(regular['premium_pct_lo95'], regular['premium_pct_hi95'])}.** Suggestive only, shown but never applied.\n"
                    f"- Both are relative to the last price before the deal, not to the price of the previous 30 June. For fringe or injured winter deals the fee was {base['fee_to_june_price']['value']:.2f} times the June price.\n"
                    "- Paid permanent deals only. Loans, the usual winter exit, are not in the data.")
    numbers(t, 1)


def u21(u: dict, c: dict) -> None:
    st.markdown("### 3. Heavy football before 21: burnout not supported")
    top = u["top_quartile_vs_rest"]
    pick = lambda ys, k: pd.DataFrame([row(label, top[y][k], key="effect") for y, label in ys])
    odds = [("muscle", "Any muscle injury (odds)"), ("severe", "Any 60+ day injury (odds)"), ("injuries_per_minute", "Injuries per minute (ratio)")]
    days = [("inj_days", "Injury days"), ("muscle_days", "Muscle-injury days"), ("games_missed", "Games missed")]
    left, right = st.columns(2)
    for col, ys, zero, log, title, key in ((left, odds, 1.0, True, "Ratio, heavy workload against the rest (1 = no difference)", "e_u21_odds"), (right, days, 0.0, False, "Difference over the next three seasons", "e_u21_days")):
        s = {"Raw": pick(ys, "raw"), "Same age, price, position, league": pick(ys, "controlled")}
        with col:
            ui.plot(charts.intervals(s, c, title, zero=zero, log=log, nd=2 if log else 1), key, title)
            numbers(pd.concat([t.assign(series=k) for k, t in s.items()]), 2)
    m = top["muscle"]
    st.caption(f"{u['players']} players, top quarter of senior minutes before 21 against the rest. The naive comparison shows muscle-injury odds of {m['raw']['effect']:.2f}; among comparable players it is {m['controlled']['effect']:.2f}. "
               "Highly priced talents play more and are recorded more closely, which probably explains the raw link. Muscle-injury days stay slightly positive, which is undecided. Burnout at 28 to 30 cannot be observed yet.")


def repeats(r: dict, roles: dict, c: dict) -> None:
    st.markdown("### 4. What repeats next season")
    k = r["continuous"]
    t = pd.DataFrame([{**row(("GK: " if s.startswith("GK") else "") + label, k[s]["all"]), "kind": "Goalkeepers" if s.startswith("GK") else "Outfield", "new club": k[s]["new_club"]["value"]} for s, label in SIGNALS.items()]).sort_values("value", ascending=False)
    left, right = st.columns([3, 2])
    with left:
        ui.plot(charts.ladder(t, c), "e_ladder", "Next-season repeatability of each signal")
        numbers(t, 2)
    with right:
        st.markdown("**Role fits and how much of them is the team**")
        s, p = roles["stability"]["by_role"], roles["spearman_with_own_possession"]
        q = pd.DataFrame([{"In-possession role": v["role"], "Next season": v["spearman"], "After a move": v["spearman_new_club"], "Team possession": p[x]} for x, v in s.items()]).sort_values("Next season", ascending=False)
        st.dataframe(q, hide_index=True, height=460, column_config={x: st.column_config.NumberColumn(format="%.2f", help=h) for x, h in (
            ("Next season", "Rank correlation of the fit with the same player's fit one season later"), ("After a move", "The same for players who changed club"), ("Team possession", "Rank correlation of the fit with the club's possession"))})
        x = r["roles"]
        st.caption("Same label next season: " + ", ".join(f"{a} {100 * v['same_label']['value']:.0f}% ({100 * v['by_chance']:.0f}% by chance)" for a, v in x.items()) + ".")


def limits(b: dict) -> None:
    st.markdown("### 5. Blind spots")
    x = b["blind_spots"]
    order = [*BLIND, *(k for k in x if k not in BLIND)]
    st.table(pd.DataFrame({"What is missing": [BLIND.get(k, k.capitalize()) for k in order], "Why it matters": [x[k] for k in order]}).set_index("What is missing"))
    st.markdown("**Largest misses of 2024-25**")
    a, c = st.columns([1.4, 4], vertical_alignment="bottom")
    pool, fresh = a.segmented_control("Pool", ["Outfield", "Goalkeepers"], default="Outfield", required=True, key="e_pool"), c.toggle("Only current prices", key="e_fresh")
    m = pd.DataFrame(b["misses_2024_25"][pool.lower()]["largest_log_fresh_prices" if fresh else "largest_log"])
    st.dataframe(pd.DataFrame({"Player": m["player"], "Club": m["primary_club"], "Listed €m": m["mv_entry_eur"] / 1e6, "Model €m": m["fair_value_mid_eur"] / 1e6, "Model is": m["model_is"], "Main cause": m["main_cause"], "Price age, days": m["mv_entry_staleness_days"]}),
                 hide_index=True, column_config={x: st.column_config.NumberColumn(format="%.1f") for x in ("Listed €m", "Model €m")})
    if pool == "Outfield" and not fresh:
        st.caption(f"{int(m['main_cause'].eq('stale price').sum())} of the ten are prices Transfermarkt had not updated, not model errors. That is why stale prices are hidden by default.")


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
