"""Tab 4 — VLBI baselines, fringe coherence, backend telemetry."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from core.correlator import (
    STATION_COORDS, baseline_length_km, fx_cross_correlate, geometric_delay_ms,
)
from core.telemetry_profiler import profile_backend
from ui.common import metric_row


def render() -> None:
    st.header("VLBI baselines + Backend Telemetry")

    stations = list(STATION_COORDS.keys())
    a = st.selectbox("Station A", stations, index=0)
    b = st.selectbox("Station B", stations, index=2)

    km = baseline_length_km(a, b)
    max_delay = geometric_delay_ms(a, b)

    metric_row([
        ("Baseline length", f"{km:.1f} km", None),
        ("Max geometric delay", f"{max_delay:.2f} ms", None),
        ("Light travel", f"{1000 * km / 299_792.458:.2f} ms", None),
    ])

    _render_coherence()

    st.subheader("Backend Telemetry")
    c1, c2, c3, c4 = st.columns(4)
    bw = c1.slider("Bandwidth (MHz)", 50, 1000, 200, 50)
    bits = c2.select_slider("ADC bits", options=[4, 6, 8, 10, 12, 14, 16], value=8)
    n_pol = c3.select_slider("Polarizations", options=[1, 2], value=2)
    n_ant = c4.slider("Antennas", 1, 8, 1)

    prof = profile_backend(
        bandwidth_mhz=bw, adc_bits=bits,
        n_polarizations=n_pol, n_antennas=n_ant,
    )
    metric_row([
        ("Nyquist rate", f"{prof['nyquist_msps']} MSPS", None),
        ("SQNR", f"{prof['adc_sqnr_db']} dB", None),
        ("Raw rate", f"{prof['raw_data_gbps']} Gbps", None),
        ("Ethernet", f"{prof['ethernet_throughput_gbps']} Gbps", None),
        ("Link", prof["recommended_link"], None),
    ])


def _render_coherence() -> None:
    st.subheader("Fringe coherence vs residual delay")
    residual_ns = st.slider("Residual delay (ns)", 0.0, 200.0, 50.0, 1.0)

    np.random.seed(1)
    nt, nch = 200, 64
    freqs = np.linspace(1388.0, 1451.0, nch)
    f_hz = freqs * 1e6
    sig = np.random.randn(nt, nch) + 1j * np.random.randn(nt, nch)
    true_delay_s = 50e-9
    xb = sig * np.exp(-1j * 2 * np.pi * f_hz * true_delay_s)

    r = fx_cross_correlate(sig, xb, freqs, residual_delay_ns=residual_ns)
    st.metric("Phase coherence", f"{r['phase_coherence']:.3f}")

    grid = np.linspace(0, 150, 31)
    cohs = [
        fx_cross_correlate(sig, xb, freqs, residual_delay_ns=float(d))["phase_coherence"]
        for d in grid
    ]
    fig = go.Figure(go.Scatter(x=grid, y=cohs, mode="lines+markers", name="phase_coh"))
    fig.add_vline(x=residual_ns, line_dash="dash", line_color="#FF4C6A",
                  annotation_text=f"selected {residual_ns:.0f} ns")
    fig.update_layout(
        height=320,
        xaxis_title="Residual delay (ns)",
        yaxis_title="Phase coherence",
    )
    st.plotly_chart(fig, use_container_width=True)
