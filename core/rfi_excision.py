"""Flag and remove RFI channels from a waterfall."""

import numpy as np
from sklearn.ensemble import IsolationForest


def spectral_kurtosis(waterfall):
    # per-channel kurtosis over time
    wf = np.asarray(waterfall, dtype=float)
    if wf.ndim != 2:
        raise ValueError("waterfall must be 2-D")

    mu = wf.mean(axis=0, keepdims=True)
    p = wf - mu
    m2 = np.mean(p ** 2, axis=0)
    m4 = np.mean(p ** 4, axis=0)
    return np.where(m2 > 0, m4 / np.maximum(m2 ** 2, 1e-30) - 2.0, 0.0)


def mad_sigma_clip(values, n_sigma=5.0):
    # robust outlier mask using median absolute deviation
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 0:
        return np.zeros(0, dtype=bool)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    sigma = 1.4826 * mad if mad > 0 else np.std(v)
    if sigma == 0:
        return np.zeros_like(v, dtype=bool)
    return np.abs(v - med) > n_sigma * sigma


def isolation_forest_mask(waterfall, contamination=0.05, random_state=42):
    # flag channels using Isolation Forest on (log power, kurtosis, std)
    wf = np.asarray(waterfall, dtype=float)
    if wf.ndim != 2:
        raise ValueError("waterfall must be 2-D")

    mean_p = wf.mean(axis=0)
    std_p = wf.std(axis=0)
    sk = spectral_kurtosis(wf)
    log_p = np.log10(np.clip(mean_p, 1e-12, None))

    features = np.column_stack([log_p, sk, std_p])
    iso = IsolationForest(
        contamination=float(contamination),
        random_state=random_state,
        n_estimators=100,
    )
    labels = iso.fit_predict(features)
    return labels == -1


def _thin_mask_to_peaks(mask, bandpass, half_width=1):
    # keep only the peak channel +/- half_width in each contiguous run
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros_like(mask)
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            run = np.arange(i, j)
            peak = run[int(np.argmax(bandpass[i:j]))]
            lo = max(0, peak - half_width)
            hi = min(n, peak + half_width + 1)
            out[lo:hi] = True
            i = j
        else:
            i += 1
    return out


def excise_rfi(waterfall, method="hybrid", n_sigma=5.0, contamination=0.05):
    # find RFI channels and zero them out
    wf = np.asarray(waterfall, dtype=float)
    if wf.ndim != 2:
        raise ValueError("waterfall must be 2-D")

    sk = spectral_kurtosis(wf)

    if method == "sk":
        mask = mad_sigma_clip(sk, n_sigma=n_sigma)
    elif method == "mad":
        mask = mad_sigma_clip(wf.mean(axis=0), n_sigma=n_sigma)
    elif method == "iso":
        mask = isolation_forest_mask(wf, contamination=contamination)
    elif method == "hybrid":
        mask_bp = mad_sigma_clip(wf.mean(axis=0), n_sigma=n_sigma)
        mask_sk = mad_sigma_clip(sk, n_sigma=n_sigma)
        mask_iso = isolation_forest_mask(wf, contamination=contamination)
        mask = mask_bp | mask_sk | mask_iso
    else:
        raise ValueError(f"unknown method: {method!r}")

    mask = _thin_mask_to_peaks(mask, wf.mean(axis=0), half_width=1)

    cleaned = wf.copy()
    cleaned[:, mask] = 0.0

    return {
        "cleaned_waterfall": cleaned,
        "mask": mask,
        "sk": sk,
        "n_excised": int(mask.sum()),
    }
