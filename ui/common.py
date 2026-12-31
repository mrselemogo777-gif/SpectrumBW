"""Small UI helpers shared across tabs."""

import streamlit as st


def metric_row(items):
    # items = [(label, value, help_text_or_None), ...]
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items):
        col.metric(label, value, help=help_text)


def section(title, subtitle=None):
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)
