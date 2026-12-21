import numpy as np
import pytest

from nova_research.segmenting.contracts import SegmentDef
from nova_services.segment_processing_scope import (
    SegmentProcessingConfig,
    build_segment_processing_scope_payload,
    build_segment_processing_scopes,
    compute_segment_local_results,
    padding_seconds_for_detection_settings,
    processing_scope_payload_from_results,
    validate_segment_local_processing_request,
)
from nova_services.segments import SegmentConfig
from nova_services.signal_model import SignalSeries


def test_time_window_padding_uses_half_window_and_exact_metric_interval():
    segment = SegmentDef.create(
        "baseline",
        1200.0,
        1800.0,
        segment_id="seg_baseline",
    )

    scopes = build_segment_processing_scopes(
        [segment],
        {"basic:HR": {"method": "mad", "window": 60, "window_unit": "time"}},
        recording_duration_sec=2000.0,
    )

    assert scopes == [
        {
            "segment_id": "seg_baseline",
            "name": "baseline",
            "metric_start_sec": 1200.0,
            "metric_end_sec": 1800.0,
            "process_start_sec": 1170.0,
            "process_end_sec": 1830.0,
            "padding_before_sec": 30.0,
            "padding_after_sec": 30.0,
            "padding_source": "half_time_window:basic:HR",
            "active": False,
        }
    ]


def test_sample_window_padding_uses_native_time_axis_when_available():
    padding, source = padding_seconds_for_detection_settings(
        {"method": "hampel", "window": 10, "window_unit": "samples"},
        time_values=[0.0, 0.5, 1.0, 1.5],
    )

    assert padding == 2.5
    assert source == "half_samples_window"


def test_processing_scope_clamps_to_recording_bounds():
    segment = SegmentDef.create("task", 10.0, 95.0, segment_id="seg_task")

    scopes = build_segment_processing_scopes(
        [segment],
        {"sbp": {"method": "mad", "window": 30, "window_unit": "time"}},
        recording_duration_sec=100.0,
    )

    assert scopes[0]["process_start_sec"] == 0.0
    assert scopes[0]["process_end_sec"] == 100.0
    assert scopes[0]["padding_before_sec"] == 10.0
    assert scopes[0]["padding_after_sec"] == 5.0


def test_processing_scope_requires_stable_segment_id():
    with pytest.raises(ValueError, match="stable non-blank id"):
        build_segment_processing_scopes(
            [{"name": "baseline", "start_sec": 0.0, "stop_sec": 10.0}],
            {"sbp": {"method": "mad", "window": 30, "window_unit": "time"}},
        )


def test_processing_scope_rejects_invalid_segment_bounds():
    with pytest.raises(ValueError, match="stop_sec > start_sec"):
        build_segment_processing_scopes(
            [
                {
                    "id": "seg_bad",
                    "name": "baseline",
                    "start_sec": 20.0,
                    "stop_sec": 10.0,
                }
            ],
            {"sbp": {"method": "mad", "window": 30, "window_unit": "time"}},
        )


def test_processing_scope_payload_documents_current_numeric_behavior():
    class _Signal:
        x_time_sec = [0.0, 0.5, 1.0, 100.0]

    segment = SegmentDef.create("baseline", 10.0, 20.0, segment_id="seg_base")

    payload = build_segment_processing_scope_payload(
        [segment],
        {
            "basic:HR": {
                "method": "mad",
                "window": 20,
                "window_unit": "time",
            }
        },
        signals={"basic:HR": _Signal()},
    )

    assert payload["schema_version"] == "supernova_segment_processing_scope.v1"
    assert payload["status"] == "informational_not_applied"
    assert payload["numeric_behavior"] == "canonical_full_recording_cleaned_arrays"
    assert payload["selected_signal_count"] == 1
    assert payload["segment_count"] == 1
    assert payload["scopes"][0]["metric_start_sec"] == 10.0
    assert payload["scopes"][0]["metric_end_sec"] == 20.0
    assert payload["scopes"][0]["process_start_sec"] == 0.0
    assert payload["scopes"][0]["process_end_sec"] == 30.0


def test_processing_scope_emits_diagnostic_events(monkeypatch):
    events: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(
        "nova_services.segment_processing_scope.diag.event",
        lambda name, data, level="info": events.append((name, data, level)),
    )
    segment = SegmentDef.create("baseline", 0.0, 10.0, segment_id="seg_base")

    payload = build_segment_processing_scope_payload(
        [segment],
        {"sbp": {"method": "mad", "window": 10, "window_unit": "time"}},
    )

    assert payload["segment_count"] == 1
    assert ("segments.scope.derived", {
        "segment_count": 1,
        "settings_signal_count": 1,
        "padding_source": "half_time_window:sbp",
        "padding_sec": 5.0,
        "recording_duration_sec": None,
        "active": False,
    }, "info") in events
    assert any(name == "segments.scope.payload_built" for name, _data, _level in events)


def test_empty_processing_scope_emits_warning(monkeypatch):
    events: list[tuple[str, str]] = []
    monkeypatch.setattr(
        "nova_services.segment_processing_scope.diag.event",
        lambda name, data, level="info": events.append((name, level)),
    )

    scopes = build_segment_processing_scopes([], {"sbp": {"method": "mad"}})

    assert scopes == []
    assert ("segments.scope.empty", "warn") in events


def _local_settings(**overrides):
    settings = {
        "method": "mad",
        "window": 4.0,
        "threshold": 3.0,
        "filter": "none",
        "window_unit": "time",
        "interpolation": "none",
        "max_gap_sec": 2.0,
        "max_gap_beats": 3,
        "use_detrend": False,
        "detrend_window": 100,
    }
    settings.update(overrides)
    return settings


def _local_signal():
    signal = SignalSeries(
        signal_id="basic:Value",
        name="Value",
        source="basic",
        x_time_sec=np.arange(0.0, 21.0),
        y_original=np.array(
            [10.0] * 10 + [100.0] + [10.0] * 10,
            dtype=float,
        ),
        y_cleaned=np.full(21, -999.0),
        outlier_flags=np.zeros(21, dtype=bool),
        detection_outlier_flags=np.zeros(21, dtype=bool),
        metadata={"unit": "a.u."},
    )
    signal._provenance_scope = "rec-local::content-hash::load-generation"
    return signal


def test_segment_processing_config_is_explicit_and_strict():
    default = SegmentProcessingConfig()
    assert default.enabled is False
    assert default.mode == "recording"

    active = SegmentProcessingConfig(mode="segment_local")
    assert active.enabled is True
    assert SegmentProcessingConfig.from_dict(active.to_dict()) == active
    with pytest.raises(ValueError, match="unknown field"):
        SegmentProcessingConfig.from_dict({**active.to_dict(), "future": True})
    incomplete = active.to_dict()
    incomplete.pop("metric_policy")
    with pytest.raises(ValueError, match="missing required field"):
        SegmentProcessingConfig.from_dict(incomplete)


def test_interpolation_context_can_expand_detector_padding():
    padding, source = padding_seconds_for_detection_settings(
        _local_settings(window=4.0, interpolation="linear", max_gap_sec=7.0),
        time_values=np.arange(20.0),
    )

    assert padding == 7.0
    assert source == "interpolation_max_gap_sec"


def test_local_detection_starts_from_raw_metadata_after_session_review():
    signal = _local_signal()
    signal.metadata["finapres_processing"] = {"edits": {"20": "exclude"}}
    segment = SegmentDef.create("task", 8.0, 13.0, segment_id="seg-reviewed")
    result, = compute_segment_local_results(
        {signal.signal_id: signal}, [segment], SegmentConfig(compute_frequency=False),
        {signal.signal_id: _local_settings(interpolation="linear")},
        SegmentProcessingConfig(mode="segment_local"),
    )
    stats = result.signal_stats[signal.signal_id]
    assert stats["n_valid"] == 5
    assert stats["n_interpolated"] == 1
    assert signal.metadata["finapres_processing"]["edits"] == {"20": "exclude"}


def test_local_detection_preserves_original_interval_gaps_inside_the_metric_window():
    # Two intervals omitted before the bridge compacted the recording.
    # The 1.5 s gap is too short to trigger the time-only break rule.
    indices = np.delete(np.arange(42), [18, 19])
    signal = SignalSeries(
        signal_id="derived:IBI(ms)", name="IBI(ms)", source="derived",
        x_time_sec=indices * 0.5, y_original=np.full(len(indices), 500.0),
        metadata={"source_interval_index": indices.copy(), "signal_category": "IBI"},
    )
    segment = SegmentDef.create("task", 5.0, 15.0, segment_id="seg-gaps")
    result, = compute_segment_local_results(
        {signal.signal_id: signal}, [segment],
        SegmentConfig(compute_frequency=False, bootstrap_n_samples=20),
        {signal.signal_id: _local_settings()},
        SegmentProcessingConfig(mode="segment_local"),
        recording_scope="rec-compacted",
    )
    stats = result.signal_stats[signal.signal_id]
    assert stats["n_valid"] == 18
    assert stats["mean_abs_successive_difference_n_pairs"] == 16
    assert stats["stationarity"]["n_contiguous_runs"] == 2
    assert stats["stationarity"]["selected_run_start_index"] == 8
    assert stats["stationarity"]["selected_run_length"] == 10
    assert stats["bootstrap_ci"]["finite_run_lengths"] == [8, 10]
    np.testing.assert_array_equal(signal.metadata["source_interval_index"], indices)


def test_segment_local_processing_uses_padded_context_and_exact_metric_window(
    monkeypatch,
):
    signal = _local_signal()
    original_y = signal.y_original.copy()
    original_cleaned = signal.y_cleaned.copy()
    original_flags = signal.outlier_flags.copy()
    segment = SegmentDef.create(
        "task",
        8.0,
        13.0,
        segment_id="seg-task",
    )
    observed_contexts = []
    from nova_services import detection as detection_module

    real_detect = detection_module.detect_signal_series

    def _observe_context(local_signal, settings):
        observed_contexts.append(local_signal.x_time_sec.copy())
        return real_detect(local_signal, settings)

    monkeypatch.setattr(detection_module, "detect_signal_series", _observe_context)

    results = compute_segment_local_results(
        {signal.signal_id: signal},
        [segment],
        SegmentConfig(compute_frequency=False),
        {signal.signal_id: _local_settings()},
        SegmentProcessingConfig(mode="segment_local"),
        recording_scope="rec-local",
    )

    assert len(results) == 1
    assert len(observed_contexts) == 1
    np.testing.assert_array_equal(observed_contexts[0], np.arange(6.0, 16.0))
    stats = results[0].signal_stats[signal.signal_id]
    assert stats["n_total"] == 5
    assert stats["n_valid"] == 4
    assert stats["mean"] == pytest.approx(10.0)
    scope = results[0].metadata["segment_processing_scope"]
    assert scope["active"] is True
    assert scope["metric_start_sec"] == 8.0
    assert scope["metric_end_sec"] == 13.0
    assert scope["process_start_sec"] == 6.0
    assert scope["process_end_sec"] == 15.0
    local_meta = results[0].metadata["segment_local_processing"]
    assert local_meta["canonical_recording_arrays_mutated"] is False
    assert local_meta["signal_artifacts"][signal.signal_id][
        "process_point_count"
    ] == 10
    assert local_meta["signal_artifacts"][signal.signal_id][
        "metric_point_count"
    ] == 5

    # Segment-local work must not replace or mutate any canonical arrays.
    np.testing.assert_array_equal(signal.y_original, original_y)
    np.testing.assert_array_equal(signal.y_cleaned, original_cleaned)
    np.testing.assert_array_equal(signal.outlier_flags, original_flags)

    payload = processing_scope_payload_from_results(results)
    assert payload["status"] == "active"
    assert payload["numeric_behavior"] == "segment_local_processing"
    assert payload["recording_scope"] == (
        "rec-local::content-hash::load-generation"
    )
    assert payload["segment_count"] == 1
    assert payload["selected_signal_ids"] == [signal.signal_id]


@pytest.mark.parametrize(
    ("settings", "source_delays", "message"),
    [
        (_local_settings(method="nk2_sd"), None, "internal unbounded"),
        (_local_settings(filter="butterworth"), None, "pre-filter"),
        (_local_settings(), {"advanced": 0.25}, "source delays"),
    ],
)
def test_segment_local_processing_rejects_unsupported_or_conflicting_cases(
    settings,
    source_delays,
    message,
):
    signal = _local_signal()
    segment = SegmentDef.create(
        "task",
        8.0,
        13.0,
        segment_id="seg-task",
    )

    with pytest.raises(ValueError, match=message):
        validate_segment_local_processing_request(
            {signal.signal_id: signal},
            [segment],
            {signal.signal_id: settings},
            SegmentProcessingConfig(mode="segment_local"),
            source_delays=source_delays,
        )


def test_processing_scope_payload_rejects_mixed_numeric_behaviors():
    signal = _local_signal()
    segment = SegmentDef.create(
        "task",
        8.0,
        13.0,
        segment_id="seg-task",
    )
    local_result = compute_segment_local_results(
        {signal.signal_id: signal},
        [segment],
        SegmentConfig(compute_frequency=False),
        {signal.signal_id: _local_settings()},
        SegmentProcessingConfig(mode="segment_local"),
        recording_scope="rec-local",
    )[0]

    with pytest.raises(ValueError, match="mix active segment-local"):
        processing_scope_payload_from_results(
            [
                local_result,
                {
                    "metadata": {},
                    "segment_id": "recording-scope-result",
                },
            ]
        )


def test_segment_local_processing_detects_and_reports_overlaps(caplog):
    """Overlaps must be surfaced even though each segment is computed alone.

    Regression guard: ``compute_segment_local_results`` calls the segment
    engine once per segment, so the engine's whole-set overlap analysis always
    saw a set of one.  Overlapping analysis windows were therefore never
    warned about, and every result's metadata recorded zero overlaps.
    """
    signal = _local_signal()
    overlapping = [
        SegmentDef.create("a", 6.0, 12.0, segment_id="seg-a"),
        SegmentDef.create("b", 10.0, 16.0, segment_id="seg-b"),
    ]

    with caplog.at_level(
        "WARNING", logger="nova_services.segment_processing_scope"
    ):
        results = compute_segment_local_results(
            {signal.signal_id: signal},
            overlapping,
            SegmentConfig(compute_frequency=False),
            {signal.signal_id: _local_settings()},
            SegmentProcessingConfig(mode="segment_local"),
            recording_scope="rec-local",
        )

    assert len(results) == 2
    assert any(
        "Analysis segments overlap" in record.getMessage()
        for record in caplog.records
    ), [r.getMessage() for r in caplog.records]
    for result in results:
        assert result.metadata["segment_overlap_total_pair_count"] == 1
        assert result.metadata["segment_has_overlap"] is True


def test_segment_local_processing_reports_no_overlap_when_disjoint(caplog):
    signal = _local_signal()
    disjoint = [
        SegmentDef.create("a", 6.0, 10.0, segment_id="seg-a"),
        SegmentDef.create("b", 11.0, 15.0, segment_id="seg-b"),
    ]

    with caplog.at_level(
        "WARNING", logger="nova_services.segment_processing_scope"
    ):
        results = compute_segment_local_results(
            {signal.signal_id: signal},
            disjoint,
            SegmentConfig(compute_frequency=False),
            {signal.signal_id: _local_settings()},
            SegmentProcessingConfig(mode="segment_local"),
            recording_scope="rec-local",
        )

    assert not [
        r for r in caplog.records if "Analysis segments overlap" in r.getMessage()
    ]
    for result in results:
        assert result.metadata["segment_overlap_total_pair_count"] == 0
        assert result.metadata["segment_has_overlap"] is False
