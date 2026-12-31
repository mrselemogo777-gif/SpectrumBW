"""Tab 3 — Dispersed pulse dedispersion + ML classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    DEFAULT_DM, DEFAULT_DT_MS, DEFAULT_FREQ_HI_MHZ, DEFAULT_FREQ_LO_MHZ,
    MODEL_PATH,
)
from core.dedisperser import (
    compute_dm_delays_ms, dedisperse_waterfall,
    dedispersed_profile, snr_of_profile,
)
from core.ml_classifier import score_candidates
from ui.common import metric_row


def render() -> None:
    st.header("Dispersed pulse → dedispersion → ML classification")

    c1, c2, c3 = st.columns(3)
    dm = c1.slider("DM (pc cm⁻³)", 1.0, 200.0, DEFAULT_DM, 1.0)
    dt_ms = c2.select_slider("Time resolution (ms)", options=[0.1, 0.5, 1.0, 2.0], value=DEFAULT_DT_MS)
    n_t = c3.slider("Time samples", 200, 800, 400, 50)

    n_chans = 64
    freqs = np.linspace(DEFAULT_FREQ_LO_MHZ, DEFAULT_FREQ_HI_MHZ, n_chans)
    delays = compute_dm_delays_ms(freqs, dm=dm)
    shift = np.round(delays / dt_ms).astype(int)

    np.random.seed(0)
    clean = np.zeros((n_t, n_chans))
    noise = np.random.normal(0, 0.2, (n_t, n_chans))
    t0 = n_t // 4
    for ch in range(n_chans):
        clean[min(t0 + shift[ch], n_t - 1), ch] = 5.0
    wf = clean + noise

    dd = dedisperse_waterfall(wf, freqs, dm=dm, dt_ms=dt_ms)
    raw_profile = wf.mean(axis=1)
    dd_profile = dedispersed_profile(dd)
    snr_raw = snr_of_profile(raw_profile)
    snr_dd = snr_of_profile(dd_profile)

    left, right = st.columns(2)
    left.subheader("Dispersed (no dedispersion)")
    left.plotly_chart(_heatmap(wf, freqs, n_t, dt_ms), use_container_width=True)
    left.line_chart(pd.DataFrame({"profile": raw_profile}), height=180)

    right.subheader("Dedispersed")
    right.plotly_chart(_heatmap(dd, freqs, n_t, dt_ms), use_container_width=True)
    right.line_chart(pd.DataFrame({"profile": dd_profile}), height=180)

    metric_row([
        ("SNR raw", f"{snr_raw:.2f}", None),
        ("SNR dedispersed", f"{snr_dd:.2f}", None),
        ("Gain", f"{snr_dd / max(snr_raw, 1e-6):.1f}×", None),
    ])

    st.subheader("ML classification of the dedispersed candidate")
    _render_ml(dd_profile)


def _heatmap(wf: np.ndarray, freqs: np.ndarray, n_t: int, dt_ms: float) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=wf.T,
        x=np.arange(n_t) * dt_ms,
        y=freqs,
        colorscale="Inferno",
        colorbar=dict(title="Power"),
    ))
    fig.update_layout(height=380, xaxis_title="Time (ms)", yaxis_title="Freq (MHz)")
    return fig


def _render_ml(profile: np.ndarray) -> None:
    if not MODEL_PATH.exists():
        st.warning("Model artifact missing — run `python train_models.py` first.")
        return

    feat = np.array([[
        float(profile.mean()),
        float(profile.std()),
        float(pd.Series(profile).kurt()),
        float(pd.Series(profile).skew()),
        float(profile.max()),
        float(np.percentile(profile, 95)),
        float(np.percentile(profile, 99)),
        float(profile.max() / (np.std(profile) + 1e-9)),
    ]])
    try:
        out = score_candidates(feat, model_path=str(MODEL_PATH))
        p = float(out["pulsar_probability"][0])
        st.metric("Random Forest pulsar probability", f"{p:.3f}")
        if p > 0.5:
            st.success(f"Candidate likely a **pulsar** (p={p:.2f})")
        else:
            st.info(f"Candidate likely **terrestrial RFI** (p={p:.2f})")
    except Exception as exc:
        st.warning(f"ML inference failed: {exc}")
