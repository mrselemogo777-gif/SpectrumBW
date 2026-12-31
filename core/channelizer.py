"""Polyphase filterbank channelizer."""

import numpy as np


def design_pfb_taps(n_taps=4, n_chans=64, window="hamming"):
    # build the low-pass filter for the PFB
    n_total = int(n_taps) * int(n_chans)
    if n_total < 1:
        raise ValueError("n_taps * n_chans must be >= 1")

    n = np.arange(n_total) - (n_total - 1) / 2.0
    fc = 0.5 / float(n_chans)
    h = 2.0 * fc * np.sinc(2.0 * fc * n)

    if window == "hamming":
        w = np.hamming(n_total)
    elif window == "hann":
        w = np.hanning(n_total)
    elif window == "blackman":
        w = np.blackman(n_total)
    elif window in (None, "none", "rect"):
        w = np.ones(n_total)
    else:
        raise ValueError(f"unknown window: {window!r}")

    h = h * w
    s = np.sum(h)
    if s == 0:
        raise ValueError("prototype filter sum is zero")
    return h / s


def pfb_channelize(samples, n_chans=64, n_taps=4, taps=None):
    # split the input into n_chans channels with a PFB
    x = np.asarray(samples)
    if x.ndim != 1:
        raise ValueError("samples must be 1-D")
    n_chans = int(n_chans)
    n_taps = int(n_taps)

    if taps is None:
        taps = design_pfb_taps(n_taps=n_taps, n_chans=n_chans)
    taps = np.asarray(taps, dtype=np.float64)
    if taps.size != n_taps * n_chans:
        raise ValueError(f"taps length {taps.size} != n_taps*n_chans = {n_taps * n_chans}")

    taps_2d = taps.reshape(n_chans, n_taps)

    n_frames = (len(x) - n_taps + 1) // n_chans
    if n_frames <= 0:
        raise ValueError(f"input too short: {len(x)} samples, need >= {n_taps + n_chans - 1}")

    x_trim = x[: n_frames * n_chans]
    branches = x_trim.reshape(n_frames, n_chans).T

    y = np.empty((n_frames - n_taps + 1, n_chans), dtype=np.complex128)
    for c in range(n_chans):
        y[:, c] = np.convolve(branches[c], taps_2d[c], mode="valid")

    # fftshift so DC is in the middle
    return np.fft.fftshift(np.fft.fft(y, axis=1), axes=1) / np.sqrt(n_chans)


def channel_frequencies_mhz(center_freq_mhz, bandwidth_mhz, n_chans):
    # map channel index to MHz
    n = int(n_chans)
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / n))
    return center_freq_mhz + f * (bandwidth_mhz / n)
