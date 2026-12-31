"""Pulsar dispersion delay and dedispersion."""

import numpy as np

# MHz^2 * pc / cm^3 * s
K_DM = 4.148808e3


def compute_dm_delays_ms(freqs_mhz, dm=26.76):
    # K_DM * DM * (f^-2 - f_hi^-2) in ms
    f = np.asarray(freqs_mhz, dtype=float)
    if f.ndim != 1 or f.size < 2 or np.any(f <= 0):
        raise ValueError("freqs_mhz must be 1-D, length >= 2, positive")
    return K_DM * float(dm) * (f ** -2.0 - np.max(f) ** -2.0) * 1e3


def dedisperse_waterfall(waterfall, freqs_mhz, dm, dt_ms=1.0, fill_value=0.0):
    # shift each channel back by its DM delay
    wf = np.asarray(waterfall, dtype=float)
    if wf.ndim != 2:
        raise ValueError("waterfall must be 2-D")
    n_time, n_chans = wf.shape
    if freqs_mhz.shape != (n_chans,):
        raise ValueError(f"freqs_mhz must have shape ({n_chans},)")

    shift = np.round(compute_dm_delays_ms(freqs_mhz, dm) / float(dt_ms)).astype(int)

    out = np.full_like(wf, fill_value, dtype=float)
    for c in range(n_chans):
        s = shift[c]
        if s == 0:
            out[:, c] = wf[:, c]
        elif 0 < s < n_time:
            out[: n_time - s, c] = wf[s:, c]
        elif s < 0 and -s < n_time:
            out[-s:, c] = wf[: n_time + s, c]
    return out


def dedispersed_profile(dedispersed):
    return np.asarray(dedispersed, dtype=float).mean(axis=1)


def snr_of_profile(profile):
    p = np.asarray(profile, dtype=float).ravel()
    if p.size == 0:
        return 0.0
    med = np.median(p)
    mad = np.median(np.abs(p - med))
    sigma = 1.4826 * mad if mad > 0 else np.std(p)
    if sigma == 0:
        return 0.0
    return float((p.max() - med) / sigma)
