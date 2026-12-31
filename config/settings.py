"""Project-wide paths and metadata for SpectrumBW."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "pulsar_rfi_rf.joblib"
TOWER_FILE = DATA_DIR / "652.csv.gz"
HTRU2_FILE = DATA_DIR / "HTRU_2.csv"

APP_NAME = "SpectrumBW"
APP_TITLE = "SpectrumBW — Botswana L-band Spectrum Workbench"
APP_TAGLINE = "Real Botswana cell data · Real HTRU2 pulsar/RFI vectors · Signal-processing DSP"
APP_ICON = "📡"

# Pulsar search defaults
DEFAULT_DM = 26.76          # Vela-like DM (pc cm^-3)
DEFAULT_DT_MS = 1.0
DEFAULT_N_CHANS = 64
DEFAULT_FREQ_LO_MHZ = 1388.0
DEFAULT_FREQ_HI_MHZ = 1451.0

# RFI excision defaults
DEFAULT_N_SIGMA = 3.0
DEFAULT_CONTAMINATION = 0.05
