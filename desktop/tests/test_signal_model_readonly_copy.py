from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from nova_services.signal_model import SessionSignals, SignalSeries


def test_signal_series_readonly_copy_shares_immutable_arrays_and_copies_mutable_state():
    signal = SignalSeries(
        signal_id="basic:HR",
        name="HR",
        source="basic",
        x_time_sec=np.array([0.0, 1.0, 2.0]),
        y_original=np.array([70.0, 71.0, 72.0]),
        y_cleaned=np.array([70.0, np.nan, 72.0]),
        outlier_flags=np.array([False, True, False]),
        detection_outlier_flags=np.array([False, True, False]),
        interpolation_eligible_mask=np.array([False, True, False]),
        structural_missing_mask=np.array([False, False, True]),
        metadata={"nested": {"unit": "bpm"}},
    )

    copied = signal.readonly_copy()

    assert copied is not signal
    # readonly_copy now copies ALL arrays for thread safety
    assert copied.x_time_sec is not signal.x_time_sec
    assert copied.y_original is not signal.y_original
    np.testing.assert_array_equal(copied.x_time_sec, signal.x_time_sec)
    np.testing.assert_array_equal(copied.y_original, signal.y_original)
    assert copied.y_cleaned is not signal.y_cleaned
    assert copied.outlier_flags is not signal.outlier_flags
    assert copied.detection_outlier_flags is not signal.detection_outlier_flags
    assert copied.interpolation_eligible_mask is not signal.interpolation_eligible_mask
    assert copied.structural_missing_mask is not signal.structural_missing_mask
    assert copied.metadata is not signal.metadata
    assert copied.metadata["nested"] is not signal.metadata["nested"]

    copied.y_cleaned[0] = -1.0
    copied.outlier_flags[0] = True
    copied.detection_outlier_flags[0] = True
    copied.interpolation_eligible_mask[0] = True
    copied.structural_missing_mask[0] = True
    copied.metadata["nested"]["unit"] = "changed"

    assert signal.y_cleaned[0] == 70.0
    assert bool(signal.outlier_flags[0]) is False
    assert bool(signal.detection_outlier_flags[0]) is False
    assert bool(signal.interpolation_eligible_mask[0]) is False
    assert bool(signal.structural_missing_mask[0]) is False
    assert signal.metadata["nested"]["unit"] == "bpm"


def test_session_signals_readonly_copy_reuses_signal_payloads_but_copies_session_containers():
    signal = SignalSeries(
        signal_id="basic:HR",
        name="HR",
        source="basic",
        x_time_sec=np.array([0.0, 1.0, 2.0]),
        y_original=np.array([70.0, 71.0, 72.0]),
        y_cleaned=np.array([70.0, np.nan, 72.0]),
        outlier_flags=np.array([False, True, False]),
        detection_outlier_flags=np.array([False, True, False]),
    )
    markers = pd.DataFrame({"Time(sec)": [1.0], "Label": ["Start"]})
    raw_signal = SimpleNamespace(signal_id="raw:ecg")
    session = SessionSignals(
        session_key="sess-1",
        signals={signal.signal_id: signal},
        session_metadata=["meta"],
        markers_df=markers,
        segment_regions=[{"start": 0.0, "stop": 2.0, "label": "baseline"}],
        metadata={"participant": {"id": "P01"}},
        raw_signals={"raw:ecg": raw_signal},
    )

    copied = session.readonly_copy()

    copied_signal = copied.signals[signal.signal_id]
    assert copied is not session
    assert copied.signals is not session.signals
    assert copied_signal.x_time_sec is not signal.x_time_sec
    assert copied_signal.y_original is not signal.y_original
    np.testing.assert_array_equal(copied_signal.x_time_sec, signal.x_time_sec)
    assert copied_signal.y_cleaned is not signal.y_cleaned
    assert copied_signal.detection_outlier_flags is not signal.detection_outlier_flags
    assert copied.markers_df is not session.markers_df
    assert copied.segment_regions is not session.segment_regions
    assert copied.segment_regions[0] is not session.segment_regions[0]
    assert copied.metadata is not session.metadata
    assert copied.metadata["participant"] is not session.metadata["participant"]
    assert copied.raw_signals is not session.raw_signals
    assert copied.raw_signals["raw:ecg"] is raw_signal

    copied.markers_df.loc[0, "Label"] = "Changed"
    copied.segment_regions[0]["label"] = "changed"
    copied.metadata["participant"]["id"] = "P02"

    assert session.markers_df.loc[0, "Label"] == "Start"
    assert session.segment_regions[0]["label"] == "baseline"
    assert session.metadata["participant"]["id"] == "P01"


def test_signal_series_finite_value_bounds_ignore_nonfinite_values_and_survive_copies():
    signal = SignalSeries(
        signal_id="basic:HR",
        name="HR",
        source="basic",
        x_time_sec=np.array([0.0, 1.0, 2.0, 3.0]),
        y_original=np.array([np.nan, 72.0, np.inf, 68.0]),
    )

    assert signal.finite_value_bounds() == (68.0, 72.0)
    assert signal.copy().finite_value_bounds() == (68.0, 72.0)
    assert signal.readonly_copy().finite_value_bounds() == (68.0, 72.0)
