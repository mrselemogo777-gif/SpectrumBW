"""VLBI baselines and FX cross-correlator."""

import numpy as np
from .propagation import haversine_km

# station coords (lat, lon)
STATION_COORDS = {
    "Palapye (BIUST / AVN-BW)": (-22.5936, 27.1239),
    "Ghanzi (SKA-Mid Corridor)": (-21.6983, 21.6487),
    "MeerKAT Core (Karoo, SA)": (-30.7130, 21.4430),
    "HartRAO (Gauteng, SA)": (-25.8897, 27.6853),
}


def baseline_length_km(station_a, station_b):
    if station_a not in STATION_COORDS:
        raise KeyError(f"unknown station: {station_a!r}")
    if station_b not in STATION_COORDS:
        raise KeyError(f"unknown station: {station_b!r}")
    lat1, lon1 = STATION_COORDS[station_a]
    lat2, lon2 = STATION_COORDS[station_b]
    return haversine_km(lat1, lon1, lat2, lon2)


def geometric_delay_ms(station_a, station_b):
    # max possible delay = baseline / c
    return (baseline_length_km(station_a, station_b) / 299_792.458) * 1e3


def fx_cross_correlate(spectra_a, spectra_b, freqs_mhz, residual_delay_ns=0.0):
    # V_ab = mean(X_a * conj(X_b) * phase_correction)
    xa = np.asarray(spectra_a)
    xb = np.asarray(spectra_b)
    if xa.ndim != 2 or xb.ndim != 2:
        raise ValueError("spectra must be 2-D")
    if xa.shape != xb.shape:
        raise ValueError(f"shape mismatch: {xa.shape} vs {xb.shape}")
    n_chans = xa.shape[1]
    if freqs_mhz.shape != (n_chans,):
        raise ValueError(f"freqs_mhz must have shape ({n_chans},)")

    tau_s = float(residual_delay_ns) * 1e-9
    f_hz = np.asarray(freqs_mhz, dtype=float) * 1e6
    phase_rot = np.exp(-1j * 2.0 * np.pi * f_hz * tau_s)

    vis = np.mean(xa * np.conj(xb) * phase_rot, axis=0)
    amp = np.abs(vis)
    phase_deg = np.degrees(np.angle(vis))

    auto_a = np.mean(np.abs(xa) ** 2, axis=0)
    auto_b = np.mean(np.abs(xb) ** 2, axis=0)
    amp_coh = amp / np.maximum(np.sqrt(auto_a * auto_b), 1e-30)

    # phase coherence peaks when residual delay is fully corrected
    phase_coh = float(np.abs(np.mean(np.exp(1j * np.angle(vis)))))

    return {
        "visibilities": vis,
        "amplitude": amp,
        "phase_deg": phase_deg,
        "mean_coherence": float(np.mean(amp_coh)),
        "phase_coherence": phase_coh,
    }
