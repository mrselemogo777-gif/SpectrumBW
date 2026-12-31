"""Tab 1 — Botswana RF coverage map."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import TOWER_FILE
from core.propagation import band_center_mhz, fspl_db_vec, haversine_km_vec
from core.receivers_bw import BOCRA_BAND_MAP, PRESET_SITES, load_botswana_towers
from ui.common import metric_row


@st.cache_data(show_spinner=False)
def _towers() -> pd.DataFrame:
    return load_botswana_towers(TOWER_FILE)


def render() -> None:
    st.header("Botswana cell-tower coverage (OpenCelliD MCC 652)")
    towers = _towers()

    c1, c2, c3 = st.columns(3)
    ops = sorted(towers["operator"].unique().tolist())
    sel_ops = c1.multiselect("Operator", ops, default=ops)

    radios = sorted(towers["radio"].unique().tolist())
    sel_radios = c2.multiselect("Radio", radios, default=radios)

    site = c3.selectbox("Reference site", list(PRESET_SITES.keys()))

    view = towers[
        towers["operator"].isin(sel_ops) & towers["radio"].isin(sel_radios)
    ].copy()

    site_lat, site_lon = PRESET_SITES[site]
    view["dist_km"] = haversine_km_vec(
        view["lat"].to_numpy(), view["lon"].to_numpy(), site_lat, site_lon,
    )
    view["fspl_db"] = fspl_db_vec(
        view["dist_km"].to_numpy(),
        band_center_mhz(BOCRA_BAND_MAP["GSM"]["downlink_mhz"]),
    )

    st.markdown(
        f"**{len(view):,} towers** shown · reference **{site}** "
        f"({site_lat:.3f}, {site_lon:.3f})"
    )

    fig = px.scatter_map(
        view, lat="lat", lon="lon", color="operator",
        size="samples", size_max=14,
        hover_data=["radio", "range_m", "dist_km", "fspl_db"],
        zoom=5, center={"lat": -22.3, "lon": 24.7},
        map_style="open-street-map",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.add_trace(go.Scattermap(
        lat=[site_lat], lon=[site_lon], mode="markers",
        marker=dict(size=18, color="#FF4C6A"),
        name=site,
    ))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)

    metric_row([
        ("Total towers shown", f"{len(view):,}", None),
        ("Mean distance (km)", f"{view['dist_km'].mean():.1f}", None),
        ("Max range (m)", f"{int(view['range_m'].max())}", None),
        ("Median path loss (dB)", f"{view['fspl_db'].median():.1f}", None),
    ])

    st.subheader("Operator / technology breakdown")
    pivot = view.pivot_table(
        index="radio", columns="operator", values="cellid",
        aggfunc="count", fill_value=0,
    )
    st.dataframe(pivot, use_container_width=True)
