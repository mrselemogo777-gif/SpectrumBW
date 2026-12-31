"""ADC rate, SQNR and Ethernet sizing."""


def profile_backend(bandwidth_mhz=200.0, adc_bits=8, n_polarizations=2,
                    n_antennas=1, oversampling=1.0, packet_overhead_pct=5.0):
    # SQNR = 6.02*N + 1.76, plus data rate in Gbps
    if bandwidth_mhz <= 0:
        raise ValueError("bandwidth_mhz must be > 0")
    if not (1 <= adc_bits <= 32):
        raise ValueError("adc_bits must be in [1, 32]")
    if n_polarizations < 1 or n_antennas < 1:
        raise ValueError("n_polarizations and n_antennas must be >= 1")
    if oversampling <= 0:
        raise ValueError("oversampling must be > 0")

    nyquist_msps = 2.0 * float(bandwidth_mhz) * float(oversampling)
    complex_msps = float(bandwidth_mhz) * float(oversampling)
    sqnr_db = 6.02 * adc_bits + 1.76

    # I and Q each carry adc_bits
    raw_gbps = complex_msps * 1e6 * adc_bits * 2 * n_polarizations * n_antennas / 1e9
    eth_gbps = raw_gbps * (1.0 + packet_overhead_pct / 100.0)

    # pick a link with ~15% headroom
    if eth_gbps * 1.15 <= 8.5:
        link = "10GbE SFP+"
    elif eth_gbps * 1.15 <= 36.0:
        link = "40GbE QSFP+"
    else:
        link = "100GbE QSFP28"

    return {
        "nyquist_msps": round(nyquist_msps, 1),
        "complex_sample_rate_msps": round(complex_msps, 1),
        "adc_sqnr_db": round(sqnr_db, 2),
        "raw_data_gbps": round(raw_gbps, 2),
        "ethernet_throughput_gbps": round(eth_gbps, 2),
        "recommended_link": link,
    }
