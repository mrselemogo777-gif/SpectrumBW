"""Galaxy theme injection."""

from pathlib import Path
import streamlit as st

_CSS = (Path(__file__).parent / "galaxy.css").read_text()


def apply_galaxy_theme():
    # load galaxy.css into the page
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)
