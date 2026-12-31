# SpectrumBW

Botswana L-band spectrum workbench: RF coverage, RFI excision, pulsar
search, and VLBI baseline tools in one Streamlit app.

## What it does

- Tab 1, RF Coverage: plots 5,005 OpenCelliD MCC 652 towers in Botswana,
  colored by operator (Mascom, Orange, BTC), with BOCRA bands and FSPL.
- Tab 2, Waterfall + RFI: PFB channelizer on synthetic L-band baseband,
  then spectral kurtosis, MAD clipping, and Isolation Forest excision.
- Tab 3, Pulsar Search: dispersed pulse, DM dedispersion, and a Random
  Forest trained on HTRU2 scoring the recovered candidate.
- Tab 4, VLBI + Backend Telemetry: BIUST/MeerKAT/HartRAO/Ghanzi baselines,
  fringe phase coherence vs residual delay, ADC and Ethernet sizing.

## Data

- data/raw/652.csv.gz: OpenCelliD MCC 652, CC BY-SA 4.0.
- data/raw/HTRU_2.csv: UCI HTRU2, 17,898 rows x 9 cols.
- BOCRA bands: hardcoded reference in core/receivers_bw.py.

## Quick start

    conda create -n spectrumbw python=3.11 -y
    conda activate spectrumbw
    pip install -r requirements.txt
    python train_models.py
    streamlit run app.py

Open http://localhost:8501.

## Layout

    app.py              entry point, 4 tabs
    train_models.py     trains the HTRU2 classifier once
    config/settings.py  paths and defaults
    ui/                 theme, small widgets, one file per tab
    core/               signal processing and ML modules
    data/raw/           OpenCelliD + HTRU2
    models/             trained classifier (.joblib)

## Main numbers

- Towers loaded: 5,005
- RFI channels excised: 9 / 64 (14%)
- Dedispersion SNR gain: 5.0x at DM 26.76
- BIUST to MeerKAT baseline: 1,064 km
- HTRU2 Random Forest: F1_macro 0.937, ROC-AUC 0.976
- ADC SQNR (8-bit): 49.92 dB
- Backend link (200 MHz, dual-pol): 10GbE SFP+

## Limitations

- DSP tabs run on synthetic baseband, not recorded telescope voltages.
- BOCRA bands are a static reference, not a live feed.
- Dedispersion uses one DM at a time (no DM trial grid).
- Correlator test uses a synthetic delay, not real two-station data.

## Credits

OpenCelliD / Unwired Labs (tower data). HTRU2 authors (pulsar/RFI set).
BOCRA (band reference). CASPER community for the PFB signal chain.
