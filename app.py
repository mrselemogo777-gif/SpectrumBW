"""SpectrumBW entry point."""

from __future__ import annotations

import plotly.io as pio
import streamlit as st

from config.settings import APP_ICON, APP_NAME, APP_TAGLINE, APP_TITLE
from ui.tabs import tab_coverage, tab_pulsar, tab_spectrum, tab_vlbi
from ui.theme import apply_galaxy_theme

# Page + theme
st.set_page_config(page_title=APP_NAME, page_icon=APP_ICON, layout="wide")
pio.templates.default = "plotly_dark"
apply_galaxy_theme()

# Header
st.title(f"{APP_ICON} {APP_TITLE}")
st.caption(APP_TAGLINE)

# Tabs
t1, t2, t3, t4 = st.tabs([
    "🗺️ 1 · RF Coverage",
    "🌊 2 · Waterfall + RFI",
    "🔭 3 · Pulsar Search",
    "📐 4 · VLBI + Telemetry",
])

with t1:
    tab_coverage.render()
with t2:
    tab_spectrum.render()
with t3:
    tab_pulsar.render()
with t4:
    tab_vlbi.render()

# Footer
st.sidebar.markdown("---")
st.sidebar.caption(
    "**Data**: OpenCelliD MCC 652 (CC BY-SA 4.0) · UCI HTRU2 · BOCRA band map "
    "(reference). **Processing**: Polyphase Filterbank, spectral kurtosis, "
    "cold-plasma DM, AVN/VLBI geometry."
)