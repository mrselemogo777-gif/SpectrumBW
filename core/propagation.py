"""Distance and path loss helpers."""

import numpy as np

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    # great-circle distance in km
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def haversine_km_vec(lat1, lon1, lat2, lon2):
    # same as above but for an array of points
    p1 = np.radians(np.asarray(lat1, dtype=float))
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon1, dtype=float) - lon2)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def fspl_db(distance_km, freq_mhz):
    # free space path loss in dB
    d = max(float(distance_km), 1e-3)
    f = max(float(freq_mhz), 1e-3)
    return 20.0 * np.log10(d) + 20.0 * np.log10(f) + 32.4478


def fspl_db_vec(distances_km, freq_mhz):
    # vector version of fspl_db
    d = np.clip(np.asarray(distances_km, dtype=float), 1e-3, None)
    f = max(float(freq_mhz), 1e-3)
    return 20.0 * np.log10(d) + 20.0 * np.log10(f) + 32.4478


def band_center_mhz(band):
    # middle of a (low, high) band
    return 0.5 * (band[0] + band[1])
