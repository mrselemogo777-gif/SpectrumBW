"""Tab 2 — PFB spectrometer waterfall and RFI excision."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from config.settings import DEFAULT_N_SIGMA
from core.rfi_excision import excise_rfi
from core.spectrometer import compute_waterfall, normalise_waterfall, synthesize_baseband
from ui.common import metric_row


def render() -> None:
    st.header("PFB spectrometer + RFI excision")

    c1, c2, c3, c4 = st.columns(4)
    n_chans = c1.select_slider("Channels", options=[32, 64, 128, 256], value=64)
    n_taps = c2.select_slider("Taps", options=[2, 4, 8], value=4)
    integ = c3.slider("Integration frames", 1, 32, 8)
    n_sigma = c4.slider("Excision σ", 2.0, 6.0, DEFAULT_N_SIGMA, 0.5)

    with st.spinner("Synthesizing baseband and channelizing…"):
        samples = synthesize_baseband(n_samples=200_000, n_chans=n_chans, noise_sigma=1.0)
        res = compute_waterfall(samples, n_chans=n_chans, n_taps=n_taps, integration_frames=integ)
        wf = res["waterfall"]
        freqs = res["freqs_mhz"]
        ex = excise_rfi(wf, method="hybrid", n_sigma=n_sigma, contamination=0.05)

    left, right = st.columns(2)
    left.subheader("Raw waterfall")
    left.plotly_chart(
        _heatmap(wf, freqs, "log P"),
        use_container_width=True,
    )
    right.subheader("RFI-excised waterfall")
    right.plotly_chart(
        _heatmap(ex["cleaned_waterfall"], freqs, "log P"),
        use_container_width=True,
    )

    st.subheader("Bandpass (time-averaged)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=res["bandpass"], name="Raw", line=dict(color="#7C5CFF")))
    fig.add_trace(go.Scatter(
        x=freqs, y=ex["cleaned_waterfall"].mean(axis=0),
        name="Excised", line=dict(color="#FFB86B"),
    ))
    for c in np.where(ex["mask"])[0]:
        fig.add_vrect(x0=freqs[c] - 0.5, x1=freqs[c] + 0.5,
                      fillcolor="#FF4C6A", opacity=0.15, line_width=0)
    fig.update_layout(height=320, xaxis_title="Frequency (MHz)", yaxis_title="Power (arb.)")
    st.plotly_chart(fig, use_container_width=True)

    metric_row([
        ("Channels excised", f"{ex['n_excised']}/{n_chans}", None),
        ("Fraction excised", f"{100 * ex['n_excised'] / n_chans:.0f}%", None),
        ("Mean spectral kurtosis", f"{float(ex['sk'].mean()):.3f}", None),
    ])


def _heatmap(wf: np.ndarray, freqs: np.ndarray, colorbar_title: str) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=normalise_waterfall(wf, "log"),
        x=freqs, y=np.arange(wf.shape[0]),
        colorscale="Viridis", colorbar=dict(title=colorbar_title),
    ))
    fig.update_layout(
        height=420,
        xaxis_title="Frequency (MHz)",
        yaxis_title="Frame",
    )
    return fig
