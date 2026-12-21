"""Check desktop session exports against the synthetic reference in docs/native.json."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nova_research.segmenting.contracts import SegmentDef
from nova_services.finapres_processing import process_finapres_signal
from nova_services.finapres_session_export import export_finapres_session
from nova_services.segments import expand_bins
from nova_services.signal_model import SessionSignals, SignalSeries


HR = "basic:HR AP(bpm)"
SBP = "basic:reSYS(mmHg)"
CHANNELS = {HR: "hr", SBP: "sbp"}


def _beats():
    rest = ([800, 820, 830, 780, 770], [118, 120, 122, 124, 121])
    task = ([660, 680, 680, 680, 660, 640], [118, 120, 122, 124, 122, 120])
    burst = ([600, 580, 560, 555, 550, 570, 585], [118, 120, 122, 124, 122, 120, 121])
    beats = []
    for start in range(0, 240_000, 4000):
        fast = 200_000 <= start < 224_000
        durations, pressures = rest if start < 120_000 else burst if fast else task
        ms = start
        for duration, pressure in zip(durations, pressures, strict=True):
            artifact = 120 if ms == 145_340 else 20 if fast else 0
            beats.append((ms / 1000, int(60_000 / duration + 0.5), pressure + artifact))
            ms += duration
        assert ms == start + 4000
    beats.append((240, 91, 118))
    times, hr, sbp = np.asarray(beats, dtype=float).T
    assert len(times) == 337 and sbp[188] == 242
    return times, {HR: hr, SBP: sbp}


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _check_samples(path, times, values, excluded_channels):
    rows = _rows(path)
    assert len(rows) == 674
    for key in CHANNELS:
        samples = [row for row in rows if row["signal_id"] == key]
        assert len(samples) == len(times)
        for i, row in enumerate(samples):
            spike = key == SBP and i == 188
            excluded = key in excluded_channels and 270 <= i < 312
            cut_interval = key in excluded_channels and 269 <= i < 312
            assert int(row["sample_index"]) == i
            assert float(row["time_sec"]) == times[i]
            assert float(row["original_value"]) == values[key][i]
            assert float(row["analysis_value"]) == (122 if spike else values[key][i])
            assert int(row["mad_flag"]) == int(row["filled"]) == spike
            anchors = (row["left_anchor_index"], row["right_anchor_index"])
            assert anchors == (("187", "189") if spike else ("", ""))
            assert int(row["region_excluded"]) == excluded
            assert int(row["used"]) == (i < 336 and not excluded)
            assert int(row["time_interval_to_next"]) == (i < 336 and not cut_interval)


def test_native_exports_match_synthetic_reference(tmp_path):
    benchmark = Path(__file__).resolve().parents[2] / "docs" / "native.json"
    evidence = json.loads(benchmark.read_text(encoding="utf-8"))
    assert evidence["synthetic"] is True
    expected = {
        (r["scenario"], r["signal"], r["start"], r["stop"]): r
        for r in evidence["rows"]
    }
    assert len(expected) == len(evidence["rows"]) == 36
    times, values = _beats()
    segments = []
    for name, start in (("rest", 0), ("task", 120)):
        block = SegmentDef.create(name, start, start + 120)
        segments.extend([block, *expand_bins(block, [60])])

    scenarios = {"automatic": (), "pressure_only": (SBP,), "all_channels": (HR, SBP)}
    for scenario, excluded in scenarios.items():
        signals = {}
        for key in CHANNELS:
            raw = SignalSeries(
                signal_id=key, source="basic", name=key.split(":")[1],
                x_time_sec=times.copy(), y_original=values[key].copy(), metadata={},
            )
            signals[key] = process_finapres_signal(
                raw, window_sec=20, threshold=3, max_gap_sec=2, max_gap_beats=3,
            )
            np.testing.assert_array_equal(raw.y_original, values[key])
        session = SessionSignals("synthetic", signals, [], pd.DataFrame(), [])
        region = {"start_sec": 200, "stop_sec": 224}
        if scenario == "pressure_only":
            region["signal_id"] = SBP
        bundle = export_finapres_session(
            tmp_path, session=session, signal_ids=list(CHANNELS), segments=segments,
            exclusion_regions=[region] if excluded else [], layout="both",
        )
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["signals"] == {key: evidence["detector"] for key in CHANNELS}
        _check_samples(bundle / "samples.csv", times, values, excluded)
        wide, = _rows(bundle / "means_wide.csv")
        for row in _rows(bundle / "means.csv"):
            key = row["signal_id"]
            ref = expected.pop((
                scenario, CHANNELS[key], float(row["start_sec"]), float(row["stop_sec"]),
            ))
            for field in ("total", "used", "filled", "excluded"):
                assert int(row["n_" + field]) == ref[field]
            assert int(row["n_region_excluded"]) == ref["excluded"]
            assert ("Sustained pressure shift" in row["review_notes"]) == ref["flagged"]
            scope = "bin 60 s part " + row["bin_index"] if row["bin_index"] else "block"
            for metric, field in (("mean", "mean"), ("time_weighted_mean", "weighted"),
                                  ("time_covered_sec", "covered")):
                column = " | ".join((metric, row["block"], scope, key, row["unit"]))
                assert float(row[metric]) == pytest.approx(ref[field], abs=1e-9, rel=0)
                assert wide[column] == row[metric]
        for key in CHANNELS:
            np.testing.assert_array_equal(signals[key].y_original, values[key])
    assert not expected
