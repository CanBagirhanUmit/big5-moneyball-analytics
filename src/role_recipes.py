"""Role recipes and the few constants that the pipeline and the app share. Needs pandas only, so the app starts without the modelling packages.

ip_roles and team_possession_oop score the stored fits with these recipes; the app re-scores them with edited weights.
"""
from __future__ import annotations

import pandas as pd

KEY = ["fbref_player_uid", "season_start"]
FIRST, LAST = 2017, 2024        # season start years
REGULAR_MIN = 900               # league minutes of a regular
STALE_DAYS = 180                # a listed price older than this on 30 June is stale
SEVERE_DAYS = 60                # length of a major injury

GROUPS = {"CB": "Centre-back", "FB": "Full-back / wing-back", "DM_CM": "Defensive / central midfielder", "AM": "Attacking midfielder (#10)", "W": "Winger", "CF": "Centre-forward (#9)"}
# ---------------------------------------------------------------------------
# Recipes. Weights of a role sum to 1. Goals minus xG is left out on purpose: its rank correlation from one season to the next is 0.07.
# ---------------------------------------------------------------------------
ROLES: dict[str, dict] = {
    "ball_playing_cb": {"group": "CB", "label": "Ball-Playing CB", "weights": {
        "prgp": 0.25, "passes_final_third": 0.20, "pass_prg_dist": 0.15, "long_cmp_pct": 0.15, "switches": 0.10, "pass_cmp_pct": 0.15}},
    "carrying_cb": {"group": "CB", "label": "Advanced / Ball-Carrying CB", "weights": {
        "prgc": 0.30, "carries_final_third": 0.20, "carries_prg_dist": 0.15, "take_ons_att": 0.10, "prgr": 0.10, "att_3rd_share": 0.15}},
    "stopper_cb": {"group": "CB", "label": "Stopper / Aerial CB", "weights": {
        "aerial_won": 0.25, "aerial_won_pct": 0.20, "padj_clr": 0.20, "us_headed_xg": 0.15, "-prgp": 0.10, "-prgc": 0.10}},

    "attacking_wb": {"group": "FB", "label": "Attacking Wing-Back", "weights": {
        "att_3rd_share": 0.20, "crosses": 0.15, "crs_pa": 0.10, "prgr": 0.15, "prgc": 0.15, "xag": 0.15, "take_ons_att": 0.10}},
    "inverted_wb": {"group": "FB", "label": "Inverted / Playmaking WB", "weights": {
        "prgp": 0.20, "passes_final_third": 0.20, "mid_3rd_share": 0.15, "through_balls": 0.10, "switches": 0.05, "pass_cmp_pct": 0.10, "-cross_share": 0.20}},
    "defensive_fb": {"group": "FB", "label": "Defensive / Inside FB", "weights": {
        "def_3rd_share": 0.20, "padj_clr": 0.20, "padj_tkl_def_3rd": 0.15, "padj_blocks": 0.10, "aerial_won_pct": 0.10, "-prgr": 0.15, "-crosses": 0.10}},

    "deep_lying_playmaker": {"group": "DM_CM", "label": "Deep-Lying Playmaker (DLP)", "weights": {
        "prgp": 0.20, "passes_att": 0.15, "passes_final_third": 0.15, "pass_prg_dist": 0.10, "switches": 0.10, "long_cmp_pct": 0.10, "-att_3rd_share": 0.20}},
    "box_to_box": {"group": "DM_CM", "label": "Box-to-Box Midfielder", "weights": {
        "att_pen_share": 0.20, "us_open_play_xg": 0.15, "prgr": 0.10, "prgc": 0.10, "padj_tkl_int": 0.20, "padj_recov": 0.15, "aerial_won": 0.10}},
    "ball_winning_6": {"group": "DM_CM", "label": "Ball-Winning 6 / Destroyer", "weights": {
        "padj_tkl_int": 0.30, "challenges_tkl_pct": 0.10, "padj_blocks": 0.10, "padj_recov": 0.10, "padj_fls": 0.10, "aerial_won": 0.10, "-prgp": 0.10, "-att_3rd_share": 0.10}},
    "progressive_8": {"group": "DM_CM", "label": "Progressive / Channel 8", "weights": {
        "prgc": 0.20, "ppa": 0.15, "prgr": 0.15, "through_balls": 0.10, "sca_pass_live": 0.15, "carries_final_third": 0.10, "att_3rd_share": 0.15}},

    "advanced_playmaker": {"group": "AM", "label": "Advanced Playmaker (#10)", "weights": {
        "sca_pass_live": 0.20, "xag": 0.15, "ppa": 0.15, "through_balls": 0.15, "prgp": 0.20, "passes_att": 0.15}},
    "second_striker": {"group": "AM", "label": "Second Striker (#10)", "weights": {
        "us_open_play_xg": 0.25, "att_pen_share": 0.25, "sh": 0.15, "npxg_per_sh": 0.10, "us_headed_xg": 0.10, "-passes_att": 0.15}},

    "inside_forward": {"group": "W", "label": "Inside Forward", "weights": {
        "us_open_play_xg": 0.25, "att_pen_share": 0.20, "sh": 0.20, "carries_pen_area": 0.10, "npxg_per_sh": 0.10, "-cross_share": 0.15}},
    "touchline_winger": {"group": "W", "label": "Touchline Winger / Creator", "weights": {
        "crosses": 0.20, "crs_pa": 0.10, "take_ons_att": 0.20, "xag": 0.15, "sca_pass_live": 0.10, "prgc": 0.15, "-att_pen_share": 0.10}},

    "target_forward": {"group": "CF", "label": "Target Forward", "weights": {
        "aerial_won": 0.30, "aerial_won_pct": 0.15, "us_headed_xg": 0.20, "us_headed_share": 0.15, "-take_ons_att": 0.10, "-prgc": 0.10}},
    "channel_forward": {"group": "CF", "label": "Channel / Mobile Forward", "weights": {
        "prgc": 0.20, "take_ons_att": 0.20, "carries_pen_area": 0.15, "crosses": 0.15, "carries_prg_dist": 0.15, "offsides": 0.05, "-aerial_won": 0.10}},
    "false_nine": {"group": "CF", "label": "Deep-Lying Forward / False 9", "weights": {
        "prgp": 0.20, "passes_att": 0.15, "sca_pass_live": 0.15, "through_balls": 0.15, "xag": 0.10, "mid_3rd_share": 0.15, "-att_pen_share": 0.10}},
    "poacher": {"group": "CF", "label": "Poacher / Box Finisher", "weights": {
        "us_open_play_xg": 0.30, "att_pen_share": 0.25, "npxg_per_sh": 0.20, "sh": 0.15, "-passes_att": 0.10}},
}

# name -> (label, how it is measured). "count": per 90, Gamma-Poisson. "sum": per 90, a sum over unequal events (xG, metres).
# "prop": successes / trials, Beta-Binomial. "oop": percentile taken from player_oop_profile (possession-adjusted there). "own": defined in add_metrics.
METRICS: dict[str, tuple] = {
    "prgp": ("Progressive passes", "count", "prgp"), "prgc": ("Progressive carries", "count", "prgc"), "prgr": ("Progressive passes received", "count", "prgr"),
    "passes_att": ("Passes attempted", "count", "passes_att"), "passes_final_third": ("Passes into the final third", "count", "passes_final_third"),
    "ppa": ("Passes into the box", "count", "ppa"), "crs_pa": ("Crosses into the box", "count", "crs_pa"), "crosses": ("Crosses", "count", "crosses"),
    "switches": ("Switches of play", "count", "switches"), "through_balls": ("Through balls", "count", "through_balls"),
    "sca_pass_live": ("Shot-creating open-play passes", "count", "sca_pass_live"), "carries_final_third": ("Carries into the final third", "count", "carries_final_third"),
    "carries_pen_area": ("Carries into the box", "count", "carries_pen_area"), "take_ons_att": ("Take-ons attempted", "count", "take_ons_att"),
    "aerial_won": ("Aerial duels won", "count", "aerial_won"), "sh": ("Shots", "count", "sh"), "offsides": ("Offsides (runs in behind)", "count", "offsides"),
    "xag": ("Expected assisted goals", "sum", "xag", "kp"), "pass_prg_dist": ("Progressive passing distance", "sum", "pass_prg_dist", "passes_cmp"),
    "carries_prg_dist": ("Progressive carrying distance", "sum", "carries_prg_dist", "carries"),
    "us_open_play_xg": ("Open-play xG (Understat)", "sum", "us_open_play_xg", "us_open_play_shots"), "us_headed_xg": ("Headed xG (Understat)", "sum", "us_headed_xg", "us_headed_shots"),
    "pass_cmp_pct": ("Pass completion", "prop", "passes_cmp", "passes_att"), "long_cmp_pct": ("Long-pass completion", "prop", "long_cmp", "long_att"),
    "aerial_won_pct": ("Aerial duels won, share", "prop", "aerial_won", "aerial_duels"), "att_pen_share": ("Share of touches in the box", "prop", "touches_att_pen", "touches_zone"),
    "def_3rd_share": ("Share of touches in the own third", "prop", "touches_def_3rd", "touches_zone"), "mid_3rd_share": ("Share of touches in the middle third", "prop", "touches_mid_3rd", "touches_zone"),
    "att_3rd_share": ("Share of touches in the final third", "prop", "touches_att_3rd", "touches_zone"), "cross_share": ("Crosses as a share of passes", "prop", "crosses", "passes_att"),
    "npxg_per_sh": ("npxG per shot", "own"), "us_headed_share": ("Headed share of npxG (Understat)", "own"),
    "padj_tkl_int": ("Tackles + interceptions, possession-adjusted", "own"),
    "padj_clr": ("Clearances, possession-adjusted", "oop", "padj_clr_p90"), "padj_blocks": ("Blocks, possession-adjusted", "oop", "padj_blocks_p90"),
    "padj_recov": ("Recoveries, possession-adjusted", "oop", "padj_recov_p90"), "padj_tkl_def_3rd": ("Tackles in the own third, possession-adjusted", "oop", "padj_tkl_def_3rd_p90"),
    "padj_fls": ("Fouls, possession-adjusted", "oop", "padj_fls_p90"), "challenges_tkl_pct": ("Dribblers tackled, share", "oop", "challenges_tkl_pct"),
}
FITS = [f"fit_{k}" for k in ROLES]


def pct_col(metric: str) -> str:
    return f"{metric.lstrip('-')}_lg_pos_pct"


def role_fit(d: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """0-100 for any recipe. Weights are rescaled to sum to 1, so slider values need no preparation."""
    total = sum(weights.values())
    if total <= 0 or min(weights.values()) < 0:
        raise ValueError("weights must be non-negative with a positive sum")
    return sum(w / total * ((100 - d[pct_col(m)]) if m.startswith("-") else d[pct_col(m)]) for m, w in weights.items())


# ---------------------------------------------------------------------------
# Out of possession
# ---------------------------------------------------------------------------
PADJ = {"tkl_def_3rd": "tackles_def_3rd", "tkl_mid_3rd": "tackles_mid_3rd", "tkl_att_3rd": "tackles_att_3rd", "int": "defense_int", "blocks": "blocks_blocks",
        "clr": "defense_clr", "recov": "performance_recov", "duels": "challenges_att", "fls": "performance_fls", "err": "defense_err"}
ZONES = {"touch_share_def_3rd": "touches_def_3rd", "touch_share_mid_3rd": "touches_mid_3rd", "touch_share_att_3rd": "touches_att_3rd"}
SHARES = [*ZONES, "touch_share_att_pen", "touch_share_def_pen"]        # team territory moves them too: `padj_` versions, same idea on the logit scale

# Fit = weighted mean of `_lg_pos_pct` percentiles; a minus sign means "low is typical". Shortened names: see oop_col().
OOP_RECIPES = {
    "stepping_cb": {"tkl_mid_3rd": 0.25, "tkl_att_3rd": 0.15, "int": 0.25, "duels": 0.20, "recov": 0.15},
    "covering_cb": {"challenges_tkl_pct": 0.20, "clr": 0.25, "blocks": 0.20, "touch_share_def_pen": 0.20, "-fls": 0.10, "-err": 0.05},
    "pressing_fb": {"tkl_att_3rd": 0.30, "tkl_mid_3rd": 0.20, "int": 0.10, "recov": 0.15, "touch_share_att_3rd": 0.25},
    "holding_fb": {"tkl_def_3rd": 0.25, "clr": 0.25, "blocks": 0.15, "touch_share_def_3rd": 0.25, "aerial_won_pct": 0.10},
    "pressing_mid": {"tkl_att_3rd": 0.35, "tkl_mid_3rd": 0.20, "recov": 0.15, "touch_share_att_3rd": 0.30},
    "screening_mid": {"int": 0.30, "blocks": 0.20, "recov": 0.15, "tkl_mid_3rd": 0.15, "touch_share_mid_3rd": 0.20},
    "dropping_dm": {"tkl_def_3rd": 0.25, "clr": 0.30, "touch_share_def_3rd": 0.35, "aerial_won_pct": 0.10},
    "tracking_att": {"tkl_def_3rd": 0.25, "tkl_mid_3rd": 0.20, "int": 0.15, "recov": 0.15, "blocks": 0.10, "touch_share_def_3rd": 0.15},
    "outlet_att": {"-tkl_def_3rd": 0.20, "-tkl_mid_3rd": 0.15, "-int": 0.10, "-recov": 0.15, "touch_share_att_3rd": 0.20, "touch_share_att_pen": 0.20}}
OOP_BY_POSITION = {"CB": {"stepping_cb": "Stepping / Aggressive CB", "covering_cb": "Covering / Holding CB"},
                   "FB": {"pressing_fb": "Pressing FB/WB", "holding_fb": "Holding FB/WB"},
                   "DM_CM": {"pressing_mid": "Pressing Midfielder", "screening_mid": "Screening Midfielder", "dropping_dm": "Dropping DM"},
                   "AM_W": {"tracking_att": "Tracking (Defensively Active)", "outlet_att": "Outlet (Stays High)"},
                   "CF": {"tracking_att": "Tracking (Defensively Active)", "outlet_att": "Outlet (Stays High)"}}


def oop_col(k: str) -> str:
    return (f"padj_{k}_p90" if k in PADJ else f"padj_{k}" if k in SHARES else k) + "_lg_pos_pct"
