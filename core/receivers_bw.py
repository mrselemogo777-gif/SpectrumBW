"""Load Botswana cell towers and BOCRA bands."""

from pathlib import Path
import numpy as np
import pandas as pd

# OpenCelliD 14-column format
TOWER_COLUMNS = [
    "radio", "mcc", "mnc", "lac", "cellid", "unit", "lon", "lat",
    "range_m", "samples", "changeable", "created", "updated", "average_signal",
]

# 1 = Mascom, 2 = Orange, 4 = BTC
MNC_MAP = {1: "Mascom", 2: "Orange", 4: "BTC", 0: "Unknown", 255: "Unknown"}

# BOCRA bands in MHz (downlink, uplink)
BOCRA_BAND_MAP = {
    "GSM":  {"downlink_mhz": (925.0, 960.0),   "uplink_mhz": (880.0, 915.0)},
    "UMTS": {"downlink_mhz": (2110.0, 2170.0), "uplink_mhz": (1920.0, 1980.0)},
    "LTE":  {"downlink_mhz": (1805.0, 1880.0), "uplink_mhz": (1710.0, 1785.0)},
}

# Places we plot as reference markers
PRESET_SITES = {
    "Palapye (BIUST)": (-22.5936, 27.1239),
    "Gaborone":        (-24.6282, 25.9231),
    "Francistown":     (-21.1667, 27.5167),
    "Maun":            (-19.9833, 23.4167),
    "Ghanzi":          (-21.6983, 21.6487),
}


def load_botswana_towers(filepath="data/raw/652.csv.gz"):
    # read the gzipped csv, no header row
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"tower file not found: {path}")

    df = pd.read_csv(path, header=None, names=TOWER_COLUMNS, dtype=str, compression="gzip")

    # skip a header row if one showed up
    first = df.iloc[0].astype(str).str.lower().tolist()
    if "radio" in first or "mcc" in first:
        df = df.iloc[1:].reset_index(drop=True)

    for c in ("mnc", "lon", "lat", "range_m", "samples"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # drop bad coords and unknown operators
    df = df.dropna(subset=["lon", "lat", "mnc"]).copy()
    df = df[df["mnc"].isin([1, 2, 4])].copy()

    df["operator"] = df["mnc"].astype(int).map(MNC_MAP)
    df["radio"] = df["radio"].astype(str).str.upper()
    df["band_downlink_mhz"] = df["radio"].map(
        lambda r: BOCRA_BAND_MAP.get(r, {}).get("downlink_mhz")
    )
    df["band_uplink_mhz"] = df["radio"].map(
        lambda r: BOCRA_BAND_MAP.get(r, {}).get("uplink_mhz")
    )

    return df.reset_index(drop=True)[
        ["radio", "operator", "mnc", "lac", "cellid", "lon", "lat",
         "range_m", "samples", "band_downlink_mhz", "band_uplink_mhz"]
    ]


def nearest_site(lon, lat):
    # closest preset site to a point (km)
    best, best_km = None, np.inf
    for name, (slat, slon) in PRESET_SITES.items():
        dlat = np.radians(slat - lat)
        dlon = np.radians(slon - lon)
        a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(slat)) * np.sin(dlon / 2) ** 2
        km = 2 * 6371.0 * np.arcsin(np.sqrt(a))
        if km < best_km:
            best, best_km = name, km
    return best
