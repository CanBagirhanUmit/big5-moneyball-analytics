"""Big 5 scouting workbench.

Run:  streamlit run app.py        (reads outputs/app_data/ and four files of outputs/reports/, nothing else)
"""
from __future__ import annotations

import streamlit as st

from src.workbench import i18n

st.set_page_config(page_title=i18n.text("app.title"), page_icon="⚽", layout="wide")

from src.workbench import data, tab_dossier, tab_evidence, tab_scout, tab_twins, ui  # noqa: E402  (page config comes first)

TABS = {"tab.scout": tab_scout, "tab.twins": tab_twins, "tab.dossier": tab_dossier, "tab.evidence": tab_evidence}
title, switch = st.columns([5, 1], vertical_alignment="bottom")
with switch:
    i18n.switcher()
title.title(i18n.text("app.title"))
missing = [p for p in data.FILES if not p.exists()]
if missing:
    st.error(i18n.text("app.missing", files=", ".join(p.name for p in missing)))
    st.stop()

st.caption(i18n.text("app.intro") + " " + i18n.text("ui.alpha_note"))

# The server follows the open tab: the browser knows it by its label only, and a new language would send the visitor back to the first one.
for place, tab in zip(st.tabs([i18n.text(k) for k in TABS], key="tab", on_change="rerun"), TABS.values()):      # the scout runs first: a clicked row sets the players of the next two tabs
    with place:
        tab.render()

st.divider()
st.caption(i18n.text("app.credits"))
