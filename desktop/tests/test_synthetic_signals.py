"""Exercise the native waveform analyzers with signals made entirely in memory."""

import numpy as np
import pytest

from nova_research.belt_motion import (
    analyze_motion,
    analyze_respiration,
    motion_summary,
    respiration_summary,
)
from nova_research.ecg_rate import analyze_ecg, ecg_summary


@pytest.mark.parametrize("polarity", [1, -1])
def test_ecg_recovers_75_bpm_without_bridging_a_gap(polarity):
    fs = 500
    t = np.arange(24 * fs) / fs
    # One narrow R peak every 800 ms, flanked by smaller Q and S deflections.
    phase = t % 0.8 - 0.4
    ecg = polarity * (
        np.exp(-0.5 * (phase / 0.012) ** 2)
        - 0.18 * np.exp(-0.5 * ((phase + 0.032) / 0.008) ** 2)
        - 0.29 * np.exp(-0.5 * ((phase - 0.035) / 0.009) ** 2)
    )
    ecg += 0.04 * np.sin(2 * np.pi * 0.3 * t)
    ecg[8 * fs:12 * fs] = np.nan
    result = analyze_ecg(ecg, fs)
    beats = np.arange(0.4, 24, 0.8)
    expected = beats[(beats < 8) | (beats >= 12)]
    np.testing.assert_allclose(result["beat_sec"], expected, atol=1 / fs)
    np.testing.assert_array_equal(np.flatnonzero(~result["beat_valid"]), [0, 10])
    assert np.isnan(result["hr_bpm"][10])
    assert ecg_summary(result, 8, 12)["hr_bpm"] is None
    clean = ecg_summary(result, 13, 23)
    assert clean["hr_bpm"] == pytest.approx(75, abs=0.2)
    assert clean["ecg_coverage"] == pytest.approx(1)


def test_respiration_recovers_period_and_excursion_with_baseline_drift():
    fs = 100
    t = np.arange(60 * fs) / fs
    belt = 0.01 * t + 1.75 * np.sin(2 * np.pi * t / 4)
    result = analyze_respiration(belt, fs)
    # Ten complete periods, with margins to avoid filter edge transients.
    row = respiration_summary(result, 10, 50)
    assert row["n_breaths"] == 10
    assert row["resp_bpm"] == pytest.approx(15, abs=0.1)
    assert row["resp_depth"] == pytest.approx(3.5, abs=0.05)
    assert row["resp_cycle_support_pct"] == pytest.approx(100)


def test_motion_distinguishes_a_burst_from_quiet_on_both_axes():
    fs = 100
    t = np.arange(30 * fs) / fs
    amplitude = np.where((10 <= t) & (t < 20), 1.0, 0.1)
    x = 4 + amplitude * np.sin(2 * np.pi * 2 * t)
    y = -2 + 0.5 * amplitude * np.sin(2 * np.pi * 3 * t)
    result = analyze_motion(x, y, fs)
    active = motion_summary(result, 13, 17)
    # RMS of the two oscillations together, excluding DC offsets.
    assert active["motion_mv"] == pytest.approx(np.sqrt((1 + 0.5**2) / 2), rel=0.02)
    for start in (3, 23):
        quiet = motion_summary(result, start, start + 4)
        assert quiet["motion_coverage_pct"] == pytest.approx(100)
        assert active["motion_mv"] / quiet["motion_mv"] == pytest.approx(10, rel=0.05)
