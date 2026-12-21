from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from nova_research.segmenting.contracts import SegmentDef
from nova_services.segment_scope_qc import summarize_segment_qc_evidence


def test_summarize_segment_qc_evidence_uses_exact_segment_bounds():
    signal = SimpleNamespace(
        x_time_sec=np.array([9.0, 10.0, 11.0, 12.0, 13.0]),
        y_original=np.array([100.0, 101.0, 102.0, np.nan, 104.0]),
        y_cleaned=None,
    )

    evidence = summarize_segment_qc_evidence(
        signals={"sbp": signal},
        selected_signals=["sbp"],
        segments=[SegmentDef.create("baseline", 10.0, 13.0)],
        beat_masks={"sbp": np.array([True, False, True, True, True])},
    )

    segment = evidence["segments"][0]
    assert segment["summary"]["n_signal_segment_samples"] == 3
    assert segment["summary"]["n_qc_covered_signal_segment_samples"] == 3
    assert segment["summary"]["n_qc_flagged"] == 2
    assert segment["summary"]["n_valid_after_qc"] == 1
    assert segment["signals"]["sbp"]["first_flag_time_sec"] == 11.0
    assert segment["signals"]["sbp"]["last_flag_time_sec"] == 12.0

    # The mask values at 9 s and 13 s are outside [10, 13) and must not count.
    assert evidence["summary"]["n_qc_flagged"] == 2


def test_summarize_segment_qc_evidence_reports_missing_masks_without_clean_pass():
    signal = SimpleNamespace(
        x_time_sec=np.array([0.0, 1.0]),
        y_original=np.array([1.0, 2.0]),
        y_cleaned=None,
    )

    evidence = summarize_segment_qc_evidence(
        signals={"brs": signal},
        selected_signals=["brs"],
        segments=[SegmentDef.create("task", 0.0, 2.0)],
        beat_masks={},
    )

    assert evidence["summary"]["signals_with_qc"] == 0
    assert evidence["summary"]["signals_missing_qc"] == ["brs"]
    assert evidence["summary"]["n_qc_covered_signal_segment_samples"] == 0
    for level in (evidence["summary"], evidence["segments"][0]["summary"]):
        assert level["n_qc_flagged"] is None
        assert level["n_valid_after_qc"] is None
    assert evidence["segments"][0]["signals"]["brs"]["qc_coverage"] == "missing"
    assert evidence["segments"][0]["signals"]["brs"]["n_qc_flagged"] is None


def test_summarize_segment_qc_evidence_subtracts_user_exclusions_from_valid():
    signal = SimpleNamespace(
        x_time_sec=np.array([0.0, 1.0, 2.0, 3.0]),
        y_original=np.array([10.0, 11.0, 12.0, 13.0]),
        y_cleaned=None,
    )

    evidence = summarize_segment_qc_evidence(
        signals={"ibi": signal},
        selected_signals=["ibi"],
        segments=[SegmentDef.create("task", 0.0, 4.0)],
        beat_masks={"ibi": np.array([False, False, True, False])},
        user_exclusion_regions={"__all__": [{"start_sec": 1.0, "stop_sec": 2.0}]},
    )

    segment = evidence["segments"][0]
    signal_summary = segment["signals"]["ibi"]
    assert signal_summary["n_qc_flagged"] == 1
    assert signal_summary["n_user_excluded"] == 1
    assert signal_summary["n_valid_after_qc"] == 2
    assert segment["summary"]["n_user_excluded"] == 1
    assert evidence["summary"]["n_user_excluded"] == 1


@pytest.mark.parametrize("mask", [np.zeros(2, dtype=bool), [[True], [False, True]]])
def test_malformed_mask_preserves_sample_count_and_withholds_flagged_count(mask):
    signal = SimpleNamespace(x_time_sec=np.arange(5.), y_original=np.arange(5.))
    result = summarize_segment_qc_evidence(
        signals={"arm": signal}, selected_signals=["arm"],
        segments=[SegmentDef.create("baseline", 0., 5.)],
        beat_masks={"arm": mask},
    )
    info = result["segments"][0]["signals"]["arm"]
    assert info["n_segment_samples"] == 5
    assert info["mask_length_mismatch"]
    assert info["n_qc_flagged"] is None
    assert result["summary"]["signals_with_qc"] == 0
