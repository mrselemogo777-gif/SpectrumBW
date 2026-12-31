"""Baseband generator and waterfall builder."""

import numpy as np
from .channelizer import pfb_channelize, design_pfb_taps, channel_frequencies_mhz


def synthesize_baseband(n_samples=200_000, n_chans=64, noise_sigma=1.0,
                        cw_tones=None, pulse_enabled=True, rng_seed=42):
    # make fake baseband: noise + tones + optional pulse
    rng = np.random.default_rng(rng_seed)
    t = np.arange(n_samples, dtype=float)

    x = (rng.normal(0, noise_sigma, n_samples)
         + 1j * rng.normal(0, noise_sigma, n_samples)).astype(np.complex128)

    if cw_tones is None:
        cw_tones = [(-18, 6.0), (10, 4.0), (25, 2.5)]

    for bin_offset, amp in cw_tones:
        f = bin_offset / float(n_chans)
        x += amp * np.exp(2j * np.pi * f * t)

    if pulse_enabled:
        t0 = int(0.6 * n_samples)
        width = max(1, n_samples // 500)
        pulse = np.exp(-0.5 * ((t - t0) / width) ** 2)
        x += 3.0 * pulse.astype(np.complex128)

    return x


def compute_waterfall(samples, n_chans=64, n_taps=4, integration_frames=4,
                      precomputed_taps=None):
    # channelize, square, average over time
    taps = precomputed_taps if precomputed_taps is not None else design_pfb_taps(
        n_taps=n_taps, n_chans=n_chans
    )

    spec = pfb_channelize(samples, n_chans=n_chans, n_taps=n_taps, taps=taps)
    power = np.abs(spec) ** 2
    n_frames = power.shape[0]

    integ = max(1, int(integration_frames))
    n_rows = n_frames // integ
    if n_rows == 0:
        raise ValueError(f"input yields only {n_frames} frames; need >= integration_frames={integ}")

    wf = power[: n_rows * integ].reshape(n_rows, integ, n_chans).mean(axis=1)

    return {
        "waterfall": wf,
        "bandpass": wf.mean(axis=0),
        "freqs_mhz": channel_frequencies_mhz(1420.0, float(n_chans), n_chans),
        "n_time": int(n_rows),
        "n_chans": int(n_chans),
    }


def normalise_waterfall(wf, method="median"):
    # subtract per-channel median, optionally log it
    wf = np.asarray(wf, dtype=float)
    if method == "median":
        return wf - np.median(wf, axis=0, keepdims=True)
    if method == "log":
        med = np.median(wf, axis=0, keepdims=True)
        return np.log10(np.clip(wf - med, 1e-12, None))
    raise ValueError(f"unknown method: {method!r}")
