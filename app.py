"""Big 5 scouting workbench.

Run:  streamlit run app.py        (needs data/processed/football.db and outputs/reports/; both are only read)
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Big 5 Scouting Workbench", page_icon="⚽", layout="wide")

from src.workbench import data, tab_dossier, tab_evidence, tab_scout, tab_twins, ui  # noqa: E402  (page config comes first)

missing = [p for p in (data.DB_PATH, *(data.REPORT_DIR / x for x in data.REPORTS.values())) if not p.exists()]
if missing:
    st.error("Missing input: " + ", ".join(p.name for p in missing) + ". Build the warehouse and reports first; the order is in README.md.")
    st.stop()

st.title("Big 5 Scouting Workbench")
st.caption("Tactical roles, cheaper twins and fair values for the five big leagues, 2017-18 to 2024-25. " + ui.ALPHA_NOTE)

TABS = {"Tactical scout": tab_scout, "Moneyball twins": tab_twins, "Player dossier": tab_dossier, "Evidence and limits": tab_evidence}
for place, tab in zip(st.tabs(list(TABS)), TABS.values()):      # the scout runs first: a clicked row sets the players of the next two tabs
    with place:
        tab.render()
