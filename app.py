"""Big 5 scouting workbench.

Run:  streamlit run app.py        (reads outputs/app_data/ and three files of outputs/reports/, nothing else)
"""
from __future__ import annotations

import streamlit as st

from src.workbench import i18n

st.set_page_config(page_title=i18n.text("app.title"), page_icon="⚽", layout="wide", initial_sidebar_state=200)      # a number is the width: the sidebar holds the language switcher only

from src.workbench import data, tab_dossier, tab_evidence, tab_scout, tab_twins, ui  # noqa: E402  (page config comes first)

i18n.switcher()
missing = [p for p in data.FILES if not p.exists()]
if missing:
    st.error(i18n.text("app.missing", files=", ".join(p.name for p in missing)))
    st.stop()

st.title(i18n.text("app.title"))
st.caption(i18n.text("app.intro") + " " + i18n.text("ui.alpha_note"))

TABS = {"tab.scout": tab_scout, "tab.twins": tab_twins, "tab.dossier": tab_dossier, "tab.evidence": tab_evidence}
for place, tab in zip(st.tabs([i18n.text(k) for k in TABS]), TABS.values()):      # the scout runs first: a clicked row sets the players of the next two tabs
    with place:
        tab.render()

st.divider()
st.caption(i18n.text("app.credits"))
