"""
Tests for nova_services.workflow_actions — headless orchestration seams.

These tests prove that workflow_actions functions can be called without
any Qt widgets, satisfying the Phase 0 exit criteria.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from nova_desktop.app_state import DesktopStage
from nova_research.segmenting.contracts import SegmentDef
from nova_services.segments import HeterogeneousSegmentResult
from nova_services.segment_processing_scope import SegmentProcessingConfig
from nova_services.workflow_actions import (
    DetectionResult,
    QCResult,
    SegmentResult,
    prepare_detection,
    apply_detection_results,
    prepare_qc,
    apply_qc_results,
    prepare_segments,
    prepare_segment_processing,
    apply_segment_results,
    set_signal_review,
    set_segment_signal_review,
    set_segment_signal_review_bulk,
    set_user_exclusion_region,
    set_recording_review,
    _mark_export_completed,
)


# ── helpers ─────────────────────────────────────────────────────────────


def _make_app_state(**overrides):
    """Build a minimal app state SimpleNamespace for headless tests."""
    state = SimpleNamespace(
        stage="QC",
        active_recording="rec_0001",
        selected_signals=["sbp", "dbp", "hr"],
        all_study_signals=["sbp", "dbp", "hr"],
        active_signal="sbp",
        native_session_signals=None,
        study_selected_signals=None,
        outlier_flags={},
        burden_stats={},
        qc_results={},
        qc_config=SimpleNamespace(),
        segment_defs=[],
        segment_results=[],
        segment_config=SimpleNamespace(),
        signal_review={"sbp": "pending", "dbp": "pending", "hr": "pending"},
        recording_review={},
        export_signal_parameters=None,
        detection_profiles={"Default": SimpleNamespace(settings={"threshold": 3.5})},
        signal_profile_map={"sbp": "Default", "dbp": "Default", "hr": "Default"},
        context={},
        metadata=[],
        # Methods
        set_signal_review=MagicMock(),
        set_segment_signal_review=MagicMock(),
        clear_segment_signal_review=MagicMock(),
        add_user_exclusion_region=MagicMock(),
        save_signal_review_to_recording=MagicMock(),
        set_recording_review=MagicMock(),
        all_signals_reviewed=MagicMock(return_value=False),
        get_approved_signals=MagicMock(return_value=[]),
        invalidate_cached_recording=MagicMock(),
        get_cached_parsed=MagicMock(return_value=None),
        get_cached_recording=MagicMock(return_value=None),
        cache_parsed=MagicMock(),
        cache_recording=MagicMock(),
        load_signal_review_from_recording=MagicMock(),
        init_signal_review=MagicMock(),
        update_study_signals=MagicMock(),
        restore_recording_ephemeral=MagicMock(return_value=None),
        clear_manual_edit_history_for_signals=MagicMock(),
        force_stage=MagicMock(),
        transition_to=MagicMock(),
        detection_finished=SimpleNamespace(emit=MagicMock()),
        study_dirty=SimpleNamespace(emit=MagicMock()),
        resolve_settings_for_signals=MagicMock(
            return_value={
                "sbp": {"threshold": 3.5, "method": "mad", "window": 100,
                         "interpolation": "none"},
                "dbp": {"threshold": 3.5, "method": "mad", "window": 100,
                         "interpolation": "none"},
                "hr": {"threshold": 3.5, "method": "mad", "window": 100,
                        "interpolation": "none"},
            }
        ),
        get_all_tier1_edits=MagicMock(return_value=None),
    )
    for k, v in overrides.items():
        setattr(state, k, v)
    return state


def _qc_results_for(*signals: str) -> dict:
    return {
        "flags": {"ANY": False},
        "beat_masks": {signal: [False, False] for signal in signals},
        "check_masks": {},
    }


def _native_session_for(*signals: str):
    return SimpleNamespace(
        session_key="rec_0001",
        signals={
            signal: SimpleNamespace(
                name=signal,
                source="basic",
                x_time_sec=np.array([0.0, 30.0]),
                y_original=np.array([1.0, 1.0]),
                y_cleaned=np.array([1.0, 1.0]),
                outlier_flags=np.zeros(2, dtype=bool),
                detection_outlier_flags=np.zeros(2, dtype=bool),
                interpolation_eligible_mask=np.zeros(2, dtype=bool),
                structural_missing_mask=np.zeros(2, dtype=bool),
                metadata={"unit": "mmHg"},
            )
            for signal in signals
        },
        raw_signals={},
        metadata={},
        _nova_source_hashes={"source.csv": "abc123"},
    )


def test_mark_export_completed_transitions_review_to_export():
    state = _make_app_state(stage=DesktopStage.REVIEW)

    def _transition_to(stage):
        state.stage = stage

    state.transition_to = _transition_to

    _mark_export_completed(state, action="test_export")

    assert state.stage == DesktopStage.EXPORT


def test_mark_export_completed_leaves_non_review_stage_unchanged():
    state = _make_app_state(stage=DesktopStage.QC)

    _mark_export_completed(state, action="test_export")

    assert state.stage == DesktopStage.QC


def _make_study(**overrides):
    """Build a minimal study SimpleNamespace."""
    rec = SimpleNamespace(
        id="rec_0001",
        format="finapres_csv",
        source_paths=["file1.csv", "file2.csv"],
        source_hashes=None,
        column_mapping=None,
        manufacturer="Finapres",
        manufacturer_model="NOVA",
        sampling_frequency_hz=200,
        bids_datatype="func",
        bids_suffix="physio",
        acq_label="",
        run_index=1,
        recording_label="",
        tracksys_label="",
        import_profile=None,
    )
    session = SimpleNamespace(
        label="ses-01",
        task_label="rest",
        recordings=[rec],
    )
    participant = SimpleNamespace(sessions={"ses-01": session})
    study = SimpleNamespace(
        study_name="Test Study",
        created_at="2026-01-01",
        updated_at="2026-01-02",
        participants={"sub-01": participant},
        bids_metadata=SimpleNamespace(
            task_name="rest",
            authors=[],
        ),
        analysis_state={"per_recording": {}},
    )
    for k, v in overrides.items():
        setattr(study, k, v)
    return study


def _make_session_signals():
    """Build a minimal SessionSignals-like namespace."""
    sig = SimpleNamespace(
        x_time_sec=np.arange(100, dtype=float),
        y_raw=np.random.default_rng(42).standard_normal(100),
        y_cleaned=None,
        outlier_flags=None,
        name="sbp",
        metadata={},
    )
    return SimpleNamespace(
        signals={"sbp": sig},
        raw_signals={},
        session_key="rec_0001",
        metadata={},
        markers_df=None,
        segment_regions=[],
        readonly_copy=lambda: SimpleNamespace(
            signals={"sbp": sig},
            raw_signals={},
        ),
    )


# ── import auto-mapping ──────────────────────────────────────────────────


def test_workflow_keyword_mapping_uses_shared_import_heuristics():
    from nova_services.workflow_actions import _guess_category_from_name

    assert _guess_category_from_name("reSBP") == "BP_SYSTOLIC"
    assert _guess_category_from_name("markerNOVA") is None
    assert _guess_category_from_name("GSR") == "OTHER"


# ── set_signal_review ───────────────────────────────────────────────────


class TestSetSignalReview:

    def test_set_signal_review_calls_state(self):
        state = _make_app_state()
        result = set_signal_review(state, "sbp", "approved")
        assert result is True
        state.set_signal_review.assert_called_once_with("sbp", "approved")
        state.save_signal_review_to_recording.assert_called_once()

    def test_set_signal_review_emits_diagnostic_event(self, monkeypatch):
        events = []

        def _capture(name, payload=None, **kwargs):
            events.append((name, payload or {}, kwargs))

        monkeypatch.setattr("nova_services.workflow_actions.diag.event", _capture)
        state = _make_app_state(
            selected_signals=["sbp"],
            signal_review={"sbp": "approved"},
        )

        result = set_signal_review(state, "sbp", "approved")

        assert result is True
        name, payload, _kwargs = events[-1]
        assert name == "review.signal_set"
        assert payload["recording_id"] == "rec_0001"
        assert payload["signal"] == "sbp"
        assert payload["status"] == "approved"
        assert payload["auto_recording_review"] == "approved"

    def test_set_signal_review_auto_approves_recording_when_all_reviewed(self):
        state = _make_app_state(selected_signals=["sbp", "dbp"])
        state.all_signals_reviewed = MagicMock(return_value=True)
        state.signal_review = {"sbp": "approved", "dbp": "approved"}
        state.get_approved_signals = MagicMock(return_value=["sbp", "dbp"])

        set_signal_review(state, "dbp", "approved")

        state.set_recording_review.assert_called()
        # Second call should be the auto-approve with "approved"
        calls = state.set_recording_review.call_args_list
        assert any(c[0][1] == "approved" for c in calls)

    def test_set_signal_review_auto_rejects_when_all_rejected(self):
        state = _make_app_state(selected_signals=["sbp", "dbp"])
        state.all_signals_reviewed = MagicMock(return_value=True)
        state.signal_review = {"sbp": "rejected", "dbp": "rejected"}
        state.get_approved_signals = MagicMock(return_value=[])

        set_signal_review(state, "dbp", "rejected")

        calls = state.set_recording_review.call_args_list
        assert any(c[0][1] == "rejected" for c in calls)

    def test_set_signal_review_auto_status_uses_selected_scope(self):
        state = _make_app_state(
            selected_signals=["sbp"],
            signal_review={"sbp": "approved", "dbp": "pending"},
        )

        set_signal_review(state, "sbp", "approved")

        state.set_recording_review.assert_called_with("rec_0001", "approved")

    def test_set_signal_review_ignores_unselected_approval_for_completion(self):
        state = _make_app_state(
            selected_signals=["sbp"],
            signal_review={"sbp": "pending", "dbp": "approved"},
        )

        set_signal_review(state, "sbp", "pending")

        state.set_recording_review.assert_not_called()

    def test_set_signal_review_approves_all_active_segments_as_inherited(self):
        state = _make_app_state(
            segment_defs=[
                SimpleNamespace(id="seg_baseline"),
                SimpleNamespace(id="seg_task"),
            ],
        )

        result = set_signal_review(state, "sbp", "approved")

        assert result is True
        state.set_segment_signal_review.assert_any_call(
            "rec_0001",
            "seg_baseline",
            "sbp",
            "approved",
            reason="",
            inherited_from_signal=True,
        )
        state.set_segment_signal_review.assert_any_call(
            "rec_0001",
            "seg_task",
            "sbp",
            "approved",
            reason="",
            inherited_from_signal=True,
        )
        assert state.set_segment_signal_review.call_count == 2

    def test_set_signal_review_pending_clears_segment_overrides(self):
        state = _make_app_state(
            segment_defs=[
                SimpleNamespace(id="seg_baseline"),
                SimpleNamespace(id="seg_task"),
            ],
        )

        result = set_signal_review(state, "sbp", "pending")

        assert result is True
        state.clear_segment_signal_review.assert_any_call(
            "rec_0001", "seg_baseline", "sbp"
        )
        state.clear_segment_signal_review.assert_any_call("rec_0001", "seg_task", "sbp")
        assert state.clear_segment_signal_review.call_count == 2


# ── set_recording_review ────────────────────────────────────────────────


class TestSetSegmentSignalReview:

    def test_set_segment_signal_review_calls_state(self):
        seg = SimpleNamespace(id="seg_baseline")
        state = _make_app_state(segment_defs=[seg])

        result = set_segment_signal_review(
            state,
            "seg_baseline",
            "sbp",
            "rejected",
            reason="Motion artifact overlaps this analysis window.",
        )

        assert result is True
        state.set_segment_signal_review.assert_called_once_with(
            "rec_0001",
            "seg_baseline",
            "sbp",
            "rejected",
            reason="Motion artifact overlaps this analysis window.",
        )

    def test_set_segment_signal_review_emits_diagnostic_event(self, monkeypatch):
        events = []

        def _capture(name, payload=None, **kwargs):
            events.append((name, payload or {}, kwargs))

        monkeypatch.setattr("nova_services.workflow_actions.diag.event", _capture)
        seg = SimpleNamespace(id="seg_baseline")
        state = _make_app_state(segment_defs=[seg])

        result = set_segment_signal_review(
            state,
            "seg_baseline",
            "sbp",
            "approved",
            reason="usable",
        )

        assert result is True
        name, payload, _kwargs = events[-1]
        assert name == "review.segment_signal_set"
        assert payload["recording_id"] == "rec_0001"
        assert payload["segment_id"] == "seg_baseline"
        assert payload["signal"] == "sbp"
        assert payload["status"] == "approved"

    def test_set_segment_signal_review_rejects_unknown_segment(self):
        state = _make_app_state(segment_defs=[SimpleNamespace(id="seg_baseline")])

        result = set_segment_signal_review(
            state,
            "seg_missing",
            "sbp",
            "rejected",
        )

        assert result is False
        state.set_segment_signal_review.assert_not_called()

    def test_set_segment_signal_review_rejects_unknown_session_signal(self):
        state = _make_app_state(
            segment_defs=[SimpleNamespace(id="seg_baseline")],
            native_session_signals=SimpleNamespace(signals={"sbp": object()}),
        )

        result = set_segment_signal_review(
            state,
            "seg_baseline",
            "ghost",
            "rejected",
        )

        assert result is False
        state.set_segment_signal_review.assert_not_called()

    def test_set_segment_signal_review_bulk_targets_requested_segments(self):
        state = _make_app_state(
            segment_defs=[
                SimpleNamespace(id="seg_baseline"),
                SimpleNamespace(id="seg_task"),
            ],
        )

        result = set_segment_signal_review_bulk(
            state,
            "sbp",
            "rejected",
            segment_ids=["seg_task"],
            reason="Signal unusable in this task window.",
        )

        assert result is True
        state.set_segment_signal_review.assert_called_once_with(
            "rec_0001",
            "seg_task",
            "sbp",
            "rejected",
            reason="Signal unusable in this task window.",
            inherited_from_signal=None,
        )

    def test_set_segment_signal_review_bulk_rejects_unknown_segment(self):
        state = _make_app_state(segment_defs=[SimpleNamespace(id="seg_baseline")])

        result = set_segment_signal_review_bulk(
            state,
            "sbp",
            "rejected",
            segment_ids=["seg_missing"],
        )

        assert result is False
        state.set_segment_signal_review.assert_not_called()


class TestSetUserExclusionRegion:

    def test_set_user_exclusion_region_calls_state(self):
        state = _make_app_state()

        result = set_user_exclusion_region(
            state,
            10.0,
            20.0,
            reason="movement artifact",
        )

        assert result is True
        state.add_user_exclusion_region.assert_called_once_with(
            "rec_0001",
            10.0,
            20.0,
            reason="movement artifact",
            source="manual",
        )

    def test_set_user_exclusion_region_rejects_invalid_bounds(self):
        state = _make_app_state()

        result = set_user_exclusion_region(state, 20.0, 10.0)

        assert result is False
        state.add_user_exclusion_region.assert_not_called()


class TestSetRecordingReview:

    def test_set_recording_review(self):
        state = _make_app_state()
        result = set_recording_review(state, "rec_0001", "approved")
        assert result is True
        state.set_recording_review.assert_called_once_with("rec_0001", "approved")

    def test_set_recording_review_emits_diagnostic_event(self, monkeypatch):
        events = []

        def _capture(name, payload=None, **kwargs):
            events.append((name, payload or {}, kwargs))

        monkeypatch.setattr("nova_services.workflow_actions.diag.event", _capture)
        state = _make_app_state()

        result = set_recording_review(state, "rec_0001", "rejected")

        assert result is True
        name, payload, _kwargs = events[-1]
        assert name == "review.recording_set"
        assert payload["recording_id"] == "rec_0001"
        assert payload["status"] == "rejected"


# ── prepare_detection ───────────────────────────────────────────────────


class TestPrepareDetection:

    def test_prepare_detection_success(self):
        state = _make_app_state()
        session = _make_session_signals()
        result = prepare_detection(state, session)
        assert isinstance(result, tuple)
        selected, settings = result
        assert "sbp" in selected
        assert "sbp" in settings

    def test_prepare_detection_no_signals(self):
        state = _make_app_state(selected_signals=[])
        session = _make_session_signals()
        result = prepare_detection(state, session)
        assert isinstance(result, DetectionResult)
        assert result.success is False
        assert "no beat-derived" in result.error.lower()

    def test_prepare_detection_no_session(self):
        state = _make_app_state()
        result = prepare_detection(state, None)
        assert isinstance(result, DetectionResult)
        assert result.success is False

    def test_prepare_detection_settings_error(self):
        state = _make_app_state()
        state.resolve_settings_for_signals = MagicMock(
            side_effect=ValueError("Bad config"),
        )
        session = _make_session_signals()
        result = prepare_detection(state, session)
        assert isinstance(result, DetectionResult)
        assert result.success is False
        assert "Bad config" in result.error

    def test_prepare_detection_explicit_signals(self):
        state = _make_app_state()
        session = _make_session_signals()
        result = prepare_detection(state, session, signals=["sbp"])
        assert isinstance(result, tuple)
        selected, _ = result
        assert selected == ["sbp"]

    def test_prepare_detection_ignores_qaction_checked_bool(self):
        state = _make_app_state()
        session = _make_session_signals()
        result = prepare_detection(state, session, signals=False)
        assert isinstance(result, tuple)
        selected, _ = result
        assert selected == ["sbp"]
        state.resolve_settings_for_signals.assert_called_once_with(
            ["sbp"],
            strict=True,
        )

    def test_prepare_detection_filters_selection_to_current_recording(self):
        state = _make_app_state(selected_signals=["sbp", "dbp", "hr"])
        session = _make_session_signals()

        result = prepare_detection(state, session)

        assert isinstance(result, tuple)
        selected, _ = result
        assert selected == ["sbp"]
        state.resolve_settings_for_signals.assert_called_once_with(["sbp"], strict=True)

    def test_prepare_detection_recovers_from_study_selection_intersection(self):
        state = _make_app_state(
            selected_signals=[],
            study_selected_signals=["dbp", "sbp"],
        )
        session = _make_session_signals()

        result = prepare_detection(state, session)

        assert isinstance(result, tuple)
        selected, _ = result
        assert selected == ["sbp"]

    def test_prepare_detection_blocks_stale_study_selection(self):
        state = _make_app_state(
            selected_signals=[],
            study_selected_signals=["advanced:CO(l/min)"],
        )
        session = _make_session_signals()

        result = prepare_detection(state, session)

        assert isinstance(result, DetectionResult)
        assert result.success is False
        assert "study-wide signal selection has no signals available" in result.error

    def test_prepare_detection_blocks_explicit_unavailable_signal(self):
        state = _make_app_state()
        session = _make_session_signals()

        result = prepare_detection(state, session, signals=["dbp"])

        assert isinstance(result, DetectionResult)
        assert result.success is False
        assert "selected signal(s) are not available" in result.error


# ── apply_detection_results ─────────────────────────────────────────────


class TestApplyDetectionResults:

    def test_apply_detection_results_updates_state(self):
        state = _make_app_state()
        session = _make_session_signals()
        state.native_session_signals = session

        cleaned = SimpleNamespace(
            x_time_sec=np.arange(100, dtype=float),
            y_raw=np.random.default_rng(42).standard_normal(100),
            y_cleaned=np.random.default_rng(42).standard_normal(100),
            outlier_flags=np.zeros(100, dtype=bool),
            name="sbp",
            metadata={},
        )
        raw_results = {
            "sbp": SimpleNamespace(
                signal=cleaned,
                burden={"pct_removed": 2.0, "n_total": 100},
            ),
        }

        result = apply_detection_results(state, None, raw_results, ["sbp"])
        assert result.success is True
        assert "sbp" in result.processed_signals
        assert state.outlier_flags["sbp"] is cleaned.outlier_flags
        state.clear_manual_edit_history_for_signals.assert_called_once_with(
            ["sbp"],
        )
        state.detection_finished.emit.assert_called_once()

    def test_apply_detection_results_prunes_outputs_not_in_current_session(self):
        state = _make_app_state(selected_signals=["sbp"])
        session = _make_session_signals()
        state.native_session_signals = session
        state.outlier_flags = {
            "stale_other_recording": np.array([True, False], dtype=bool),
        }
        state.burden_stats = {
            "stale_other_recording": {"pct_removed": 99.0},
        }

        cleaned = SimpleNamespace(
            x_time_sec=np.arange(100, dtype=float),
            y_raw=np.random.default_rng(42).standard_normal(100),
            y_cleaned=np.random.default_rng(42).standard_normal(100),
            outlier_flags=np.zeros(100, dtype=bool),
            name="sbp",
            metadata={},
        )
        raw_results = {
            "sbp": SimpleNamespace(
                signal=cleaned,
                burden={"pct_removed": 2.0, "n_total": 100},
            ),
        }

        result = apply_detection_results(state, None, raw_results, ["sbp"])

        assert result.success is True
        assert set(state.outlier_flags) == {"sbp"}
        assert set(state.burden_stats) == {"sbp"}

    def test_apply_detection_results_can_defer_finished_signal(self):
        state = _make_app_state()
        session = _make_session_signals()
        state.native_session_signals = session

        cleaned = SimpleNamespace(
            x_time_sec=np.arange(100, dtype=float),
            y_raw=np.random.default_rng(42).standard_normal(100),
            y_cleaned=np.random.default_rng(42).standard_normal(100),
            outlier_flags=np.zeros(100, dtype=bool),
            name="sbp",
            metadata={},
        )
        raw_results = {
            "sbp": SimpleNamespace(
                signal=cleaned,
                burden={"pct_removed": 2.0, "n_total": 100},
            ),
        }

        result = apply_detection_results(
            state,
            None,
            raw_results,
            ["sbp"],
            emit_finished=False,
        )

        assert result.success is True
        state.detection_finished.emit.assert_not_called()

    def test_apply_detection_results_clears_stale_unprocessed_session_signals(self):
        state = _make_app_state(selected_signals=["sbp"])
        session = _make_session_signals()
        stale_flags = np.array([False, True], dtype=bool)
        stale_signal = SimpleNamespace(
            x_time_sec=np.arange(2, dtype=float),
            y_raw=np.array([80.0, 81.0]),
            y_cleaned=np.array([80.0, np.nan]),
            outlier_flags=stale_flags.copy(),
            name="dbp",
            metadata={},
        )
        session.signals["dbp"] = stale_signal
        state.native_session_signals = session
        state.outlier_flags = {"dbp": stale_flags}
        state.burden_stats = {"dbp": {"pct_removed": 50.0}}

        cleaned = SimpleNamespace(
            x_time_sec=np.arange(100, dtype=float),
            y_raw=np.random.default_rng(42).standard_normal(100),
            y_cleaned=np.random.default_rng(42).standard_normal(100),
            outlier_flags=np.zeros(100, dtype=bool),
            name="sbp",
            metadata={},
        )
        raw_results = {
            "sbp": SimpleNamespace(
                signal=cleaned,
                burden={"pct_removed": 2.0, "n_total": 100},
            ),
        }

        result = apply_detection_results(state, None, raw_results, ["sbp"])

        assert result.success is True
        assert set(state.outlier_flags) == {"sbp"}
        assert set(state.burden_stats) == {"sbp"}
        assert session.signals["dbp"].y_cleaned is None
        assert session.signals["dbp"].outlier_flags is None


# ── prepare_qc ──────────────────────────────────────────────────────────


class TestPrepareQC:

    def test_prepare_qc_success(self):
        state = _make_app_state()
        session = _make_session_signals()
        session.signals["sbp"].y_cleaned = np.array([120.0, 121.0, 122.0])
        result = prepare_qc(state, session)
        assert isinstance(result, tuple)
        session_copy, config = result
        assert session_copy is not None

    def test_prepare_qc_scopes_to_selected_signals_plus_retained_device_flags(self):
        selected_signal = SimpleNamespace(
            name="reMAP(mmHg)",
            y_cleaned=np.array([100.0, 101.0]),
            metadata={},
        )
        unselected_signal = SimpleNamespace(
            name="reSYS(mmHg)",
            y_cleaned=np.array([120.0, 121.0]),
            metadata={},
        )
        device_flag = SimpleNamespace(
            name="noBeatDetected(bool)",
            y_cleaned=None,
            metadata={"signal_category": "DEVICE_FLAG"},
        )

        class _Session:
            signals = {
                "basic:reMAP(mmHg)": selected_signal,
                "basic:reSYS(mmHg)": unselected_signal,
                "basic:noBeatDetected(bool)": device_flag,
            }

            def readonly_copy(self):
                return SimpleNamespace(signals=dict(self.signals), raw_signals={})

        state = _make_app_state(selected_signals=["basic:reMAP(mmHg)"])

        result = prepare_qc(state, _Session())

        assert isinstance(result, tuple)
        session_copy, _config = result
        assert set(session_copy.signals) == {
            "basic:reMAP(mmHg)",
            "basic:noBeatDetected(bool)",
        }

    def test_prepare_qc_ignores_selected_epoch_aggregates(self):
        selected_signal = SimpleNamespace(
            name="reMAP(mmHg)",
            y_cleaned=np.array([100.0, 101.0]),
            metadata={},
        )
        epoch_signal = SimpleNamespace(
            name="accel_vm",
            y_cleaned=None,
            metadata={"epoch_duration_sec": 5.0},
        )

        class _Session:
            signals = {
                "basic:reMAP(mmHg)": selected_signal,
                "derived:accel_vm": epoch_signal,
            }

            def readonly_copy(self):
                return SimpleNamespace(signals=dict(self.signals), raw_signals={})

        state = _make_app_state(
            selected_signals=["basic:reMAP(mmHg)", "derived:accel_vm"],
        )

        result = prepare_qc(state, _Session())

        assert isinstance(result, tuple)
        session_copy, _config = result
        assert set(session_copy.signals) == {"basic:reMAP(mmHg)"}

    def test_prepare_qc_blocks_when_only_unselected_signal_has_detection(self):
        selected_signal = SimpleNamespace(
            name="reMAP(mmHg)",
            y_cleaned=None,
            metadata={},
        )
        unselected_signal = SimpleNamespace(
            name="reSYS(mmHg)",
            y_cleaned=np.array([120.0, 121.0]),
            metadata={},
        )

        class _Session:
            signals = {
                "basic:reMAP(mmHg)": selected_signal,
                "basic:reSYS(mmHg)": unselected_signal,
            }

            def readonly_copy(self):
                return SimpleNamespace(signals=dict(self.signals), raw_signals={})

        state = _make_app_state(selected_signals=["basic:reMAP(mmHg)"])

        result = prepare_qc(state, _Session())

        assert isinstance(result, QCResult)
        assert result.success is False
        assert "selected analysis signal" in result.error

    def test_prepare_qc_blocks_when_any_selected_signal_is_undetected(self):
        detected_signal = SimpleNamespace(
            name="reMAP(mmHg)",
            y_cleaned=np.array([100.0, 101.0]),
            metadata={},
        )
        undetected_signal = SimpleNamespace(
            name="reSYS(mmHg)",
            y_cleaned=None,
            metadata={},
        )

        class _Session:
            signals = {
                "basic:reMAP(mmHg)": detected_signal,
                "basic:reSYS(mmHg)": undetected_signal,
            }

            def readonly_copy(self):
                return SimpleNamespace(signals=dict(self.signals), raw_signals={})

        state = _make_app_state(
            selected_signals=["basic:reMAP(mmHg)", "basic:reSYS(mmHg)"],
        )

        result = prepare_qc(state, _Session())

        assert isinstance(result, QCResult)
        assert result.success is False
        assert "every selected analysis signal" in result.error
        assert "basic:reSYS(mmHg)" in result.error

    def test_prepare_qc_no_session(self):
        state = _make_app_state()
        result = prepare_qc(state, None)
        assert isinstance(result, QCResult)
        assert result.success is False


# ── apply_qc_results ───────────────────────────────────────────────────


class TestApplyQCResults:

    def test_apply_qc_results(self):
        state = _make_app_state()
        qc = {"flags": {"DEV_NO_BEAT": True}, "beat_masks": {}, "check_masks": {}}
        result = apply_qc_results(state, qc)
        assert result.success is True
        assert state.qc_results == qc
        state.transition_to.assert_called_once_with(DesktopStage.REVIEW)

    def test_apply_qc_results_advances_preprocess_through_qc_to_review(self):
        state = _make_app_state(stage=DesktopStage.PREPROCESS)

        def transition_to(stage: str) -> None:
            state.stage = stage

        state.transition_to = MagicMock(side_effect=transition_to)
        qc = {"flags": {"DEV_NO_BEAT": True}, "beat_masks": {}, "check_masks": {}}

        result = apply_qc_results(state, qc)

        assert result.success is True
        assert state.stage == DesktopStage.REVIEW
        assert state.transition_to.call_args_list[0][0][0] == DesktopStage.QC
        assert state.transition_to.call_args_list[1][0][0] == DesktopStage.REVIEW

    def test_apply_qc_results_can_defer_changed_signal(self):
        state = _make_app_state(set_qc_results=MagicMock())
        qc = {"flags": {"DEV_NO_BEAT": True}, "beat_masks": {}, "check_masks": {}}

        result = apply_qc_results(state, qc, emit_changed=False)

        assert result.success is True
        state.set_qc_results.assert_called_once_with(qc, emit_changed=False)

    def test_apply_qc_results_rejects_partial_payload(self):
        state = _make_app_state()
        result = apply_qc_results(
            state,
            {"flags": {"DEV_NO_BEAT": True}, "beat_masks": {}},
        )

        assert result.success is False
        assert "missing 'check_masks'" in result.error
        assert state.qc_results == {}

    def test_apply_qc_results_rejects_missing_selected_signal_masks(self):
        signal_name = "basic:IBI(ms)"
        state = _make_app_state(
            native_session_signals=_native_session_for(signal_name),
            selected_signals=[signal_name],
        )

        result = apply_qc_results(
            state,
            {"flags": {"ANY": False}, "beat_masks": {}, "check_masks": {}},
        )

        assert result.success is False
        assert signal_name in result.error
        assert "segment-scoped evidence" in result.error
        assert state.qc_results == {}

    def test_apply_qc_results_accepts_finger_bp_masks_from_full_qc(self):
        import pandas as pd

        from nova_research.config import QCConfig
        from nova_research.qc_pipeline import run_qc_pipeline
        from nova_services.signal_model import SessionSignals, SignalSeries

        def _signal(signal_id: str, values: list[float], offset: float):
            arr = np.asarray(values, dtype=np.float64)
            return SignalSeries(
                signal_id=signal_id,
                name=signal_id,
                source="basic",
                x_time_sec=np.arange(arr.size, dtype=np.float64) + offset,
                y_original=arr,
                y_cleaned=arr.copy(),
                metadata={},
            )

        signals = [
            _signal("basic:reSYS(mmHg)", [120.0, 121.0, 122.0, 123.0], 0.0),
            _signal("basic:reDIA(mmHg)", [70.0, 71.0, 72.0, 73.0], 0.0),
            _signal("basic:reMAP(mmHg)", [90.0, 91.0, 92.0, 93.0], 0.0),
            _signal("basic:fiSYS(mmHg)", [119.0, 120.0, 121.0, 122.0], 0.25),
            _signal("basic:fiDIA(mmHg)", [69.0, 70.0, 71.0, 72.0], 0.25),
            _signal("basic:fiMAP(mmHg)", [89.0, 90.0, 91.0, 92.0], 0.25),
        ]
        session = SessionSignals(
            session_key="rec_0001",
            signals={sig.signal_id: sig for sig in signals},
            session_metadata=[],
            markers_df=pd.DataFrame(),
            segment_regions=[],
        )
        selected = [
            "basic:fiSYS(mmHg)",
            "basic:fiDIA(mmHg)",
            "basic:fiMAP(mmHg)",
        ]
        state = _make_app_state(
            native_session_signals=session,
            selected_signals=selected,
        )
        qc = run_qc_pipeline(session, QCConfig())
        payload = {
            "flags": qc.flags,
            "beat_masks": qc.beat_masks,
            "check_masks": qc.check_masks,
        }

        result = apply_qc_results(state, payload)

        assert result.success is True
        assert set(selected) <= set(state.qc_results["beat_masks"])
        assert set(selected) <= set(state.qc_results["check_masks"])

    def test_apply_qc_results_rejects_mask_shape_mismatch(self):
        signal_name = "basic:IBI(ms)"
        state = _make_app_state(
            native_session_signals=_native_session_for(signal_name),
            selected_signals=[signal_name],
        )

        result = apply_qc_results(
            state,
            {
                "flags": {"ANY": False},
                "beat_masks": {signal_name: [False]},
                "check_masks": {
                    signal_name: {"RHYTHM_IBI_RANGE": [False, False]},
                },
            },
        )

        assert result.success is False
        assert "has length 1" in result.error

    def test_apply_qc_results_reports_review_transition_failure(self):
        state = _make_app_state()
        state.transition_to = MagicMock(side_effect=ValueError("blocked"))
        qc = {"flags": {"DEV_NO_BEAT": True}, "beat_masks": {}, "check_masks": {}}

        result = apply_qc_results(state, qc)

        assert result.success is False
        assert "transition to REVIEW failed" in result.error


# ── prepare_segments ────────────────────────────────────────────────────


class TestPrepareSegments:

    def test_prepare_segments_no_session(self):
        state = _make_app_state()
        result = prepare_segments(state, None)
        assert isinstance(result, SegmentResult)
        assert result.success is False

    def test_prepare_segments_no_defs_no_markers(self):
        state = _make_app_state()
        session = _make_session_signals()
        session.segment_regions = []
        result = prepare_segments(state, session)
        assert isinstance(result, SegmentResult)
        assert result.success is False
        assert "no segment boundaries" in result.error.lower()

    def test_prepare_segments_adopts_markers(self):
        state = _make_app_state(qc_results=_qc_results_for("sbp"))
        session = _make_session_signals()
        session.segment_regions = [
            {"label": "Baseline", "start": 0.0, "stop": 30.0},
            {"label": "Tilt", "start": 30.0, "stop": 60.0},
        ]
        result = prepare_segments(state, session)
        assert isinstance(result, tuple)
        segment_defs, config, qc_masks, source_delays = result
        assert len(segment_defs) == 2

    def test_prepare_segments_uses_existing_defs(self):
        seg = SimpleNamespace(
            name="baseline", start_sec=0.0, stop_sec=30.0, source="manual",
        )
        state = _make_app_state(
            segment_defs=[seg],
            qc_results=_qc_results_for("sbp"),
        )
        session = _make_session_signals()
        result = prepare_segments(state, session)
        assert isinstance(result, tuple)
        segment_defs, _, _, _ = result
        assert len(segment_defs) == 1
        assert segment_defs[0].name == "baseline"

    def test_prepare_segments_blocks_selected_qc_signal_without_qc_masks(self):
        seg = SimpleNamespace(
            name="baseline", start_sec=0.0, stop_sec=30.0, source="manual",
        )
        state = _make_app_state(
            selected_signals=["basic:HR AP(bpm)"],
            segment_defs=[seg],
            qc_results={"flags": {"ANY": False}},
        )
        session = SimpleNamespace(
            signals={"basic:HR AP(bpm)": SimpleNamespace(y_cleaned=[80.0, 81.0])},
            raw_signals={},
            metadata={},
            segment_regions=[],
        )

        result = prepare_segments(state, session)

        assert isinstance(result, SegmentResult)
        assert result.success is False
        assert result.severity == "warning"
        assert result.title == "Run QC Before Refreshing Results"
        assert "basic:HR AP(bpm)" in (result.error or "")

    def test_prepare_segments_allows_non_qc_signal_without_qc_masks(self):
        seg = SimpleNamespace(
            name="baseline", start_sec=0.0, stop_sec=30.0, source="manual",
        )
        state = _make_app_state(
            selected_signals=["advanced:BSA(m^2)"],
            segment_defs=[seg],
            qc_results={},
        )
        session = SimpleNamespace(
            signals={"advanced:BSA(m^2)": SimpleNamespace(y_cleaned=[1.8, 1.8])},
            raw_signals={},
            metadata={},
            segment_regions=[],
        )

        result = prepare_segments(state, session)

        assert isinstance(result, tuple)
        _, _, qc_masks, _ = result
        assert qc_masks is None


class TestPrepareSegmentProcessing:
    @staticmethod
    def _settings():
        return {
            "method": "mad",
            "window": 10,
            "threshold": 3.0,
            "filter": "none",
            "window_unit": "time",
            "interpolation": "none",
            "max_gap_sec": 2.0,
            "max_gap_beats": 3,
            "use_detrend": False,
        }

    def test_recording_scope_preserves_empty_processing_plan(self):
        state = _make_app_state(
            segment_processing_config=SegmentProcessingConfig(),
        )

        config, settings = prepare_segment_processing(
            state,
            _make_session_signals(),
            [SegmentDef.create("task", 0.0, 10.0, segment_id="seg-task")],
            None,
        )

        assert config.mode == "recording"
        assert settings == {}

    def test_active_scope_requires_and_resolves_explicit_settings(self):
        state = _make_app_state(
            selected_signals=["sbp"],
            segment_processing_config=SegmentProcessingConfig(
                mode="segment_local",
            ),
        )
        state.resolve_settings_for_signals = MagicMock(
            return_value={"sbp": self._settings()},
        )

        config, settings = prepare_segment_processing(
            state,
            _make_session_signals(),
            [SegmentDef.create("task", 0.0, 10.0, segment_id="seg-task")],
            None,
        )

        assert config.enabled is True
        assert settings == {"sbp": self._settings()}
        state.resolve_settings_for_signals.assert_called_once_with(
            ["sbp"],
            strict=True,
        )

    def test_local_scope_protects_transferred_edits_without_study_history(self):
        state = _make_app_state(
            selected_signals=["sbp"],
            segment_processing_config=SegmentProcessingConfig(mode="segment_local"),
        )
        session = _make_session_signals()
        session.signals["sbp"].metadata["finapres_processing"] = {"edits": {0: "exclude"}}
        result = prepare_segment_processing(
            state, session, [SegmentDef.create("task", 0.0, 10.0)], None,
        )
        assert isinstance(result, SegmentResult) and not result.success
        assert "Finapres corrections on sbp" in result.error and "F7" in result.error

    def test_active_scope_surfaces_source_delay_conflict_before_worker(self):
        state = _make_app_state(
            selected_signals=["sbp"],
            segment_processing_config=SegmentProcessingConfig(
                mode="segment_local",
            ),
        )
        state.resolve_settings_for_signals = MagicMock(
            return_value={"sbp": self._settings()},
        )

        result = prepare_segment_processing(
            state,
            _make_session_signals(),
            [SegmentDef.create("task", 0.0, 10.0, segment_id="seg-task")],
            {"advanced": 0.1},
        )

        assert isinstance(result, SegmentResult)
        assert result.success is False
        assert "source delays" in (result.error or "")


# ── apply_segment_results ──────────────────────────────────────────────


class TestApplySegmentResults:

    @staticmethod
    def _local_result(processing_config):
        segment = SegmentDef.create(
            "task",
            0.0,
            10.0,
            segment_id="seg-local-apply",
        )
        return HeterogeneousSegmentResult(
            segment_def=segment,
            signal_stats={"sbp": {"mean": 120.0}},
            metadata={
                "segment_processing_scope": {
                    "segment_id": segment.id,
                    "name": segment.name,
                    "metric_start_sec": 0.0,
                    "metric_end_sec": 10.0,
                    "process_start_sec": 0.0,
                    "process_end_sec": 10.0,
                    "padding_before_sec": 0.0,
                    "padding_after_sec": 0.0,
                    "padding_source": "half_time_window:sbp",
                    "active": True,
                },
                "segment_processing_config_hash": processing_config.compute_hash(),
                "segment_local_processing": {
                    "recording_scope": "rec_0001",
                    "segment_id": segment.id,
                    "settings_hash_by_signal": {"sbp": "settings"},
                },
            },
        )

    def test_rejects_local_results_after_mode_changed_during_worker_run(self):
        local_config = SegmentProcessingConfig(mode="segment_local")
        state = _make_app_state(
            segment_processing_config=SegmentProcessingConfig(),
            segment_results=[],
        )

        applied = apply_segment_results(
            state,
            None,
            [self._local_result(local_config)],
        )

        assert applied.success is False
        assert "no longer active" in (applied.error or "")
        assert state.segment_results == []

    def test_applies_local_results_only_under_matching_config(self):
        local_config = SegmentProcessingConfig(mode="segment_local")
        state = _make_app_state(
            segment_processing_config=local_config,
            segment_results=[],
        )
        results = [self._local_result(local_config)]
        state.segment_defs = [results[0].segment_def]

        applied = apply_segment_results(state, None, results)

        assert applied.success is True
        assert state.segment_results == results

    def test_apply_segment_results_persists_to_study(self):
        state = _make_app_state(native_session_signals=_native_session_for("sbp"))
        study = _make_study()
        seg_result = HeterogeneousSegmentResult(
            segment_def=SegmentDef.create("baseline", 0.0, 10.0),
            signal_stats={"sbp": {"mean": 120.0, "sd": 5.0}},
            metadata={"analysis_mode": "inferential"},
        )
        state.segment_defs = [seg_result.segment_def]
        result = apply_segment_results(state, study, [seg_result])
        assert result.success is True
        # Check that segment results were persisted to study
        per_rec = study.analysis_state["per_recording"]
        assert "rec_0001" in per_rec
        assert "segment_results" in per_rec["rec_0001"]
        assert "segment_results_context" in per_rec["rec_0001"]
        assert per_rec["rec_0001"]["segment_results"][0]["metadata"] == {
            "analysis_mode": "inferential",
        }

    def test_apply_segment_results_can_defer_changed_signal(self):
        state = _make_app_state(
            set_segment_results=MagicMock(),
            native_session_signals=_native_session_for("sbp"),
        )
        study = _make_study()
        seg_result = HeterogeneousSegmentResult(
            segment_def=SegmentDef.create("baseline", 0.0, 10.0),
            signal_stats={"sbp": {"mean": 120.0, "sd": 5.0}},
        )
        state.segment_defs = [seg_result.segment_def]

        result = apply_segment_results(
            state,
            study,
            [seg_result],
            emit_changed=False,
        )

        assert result.success is True
        state.set_segment_results.assert_called_once_with(
            [seg_result],
            emit_changed=False,
        )
        state.study_dirty.emit.assert_not_called()
        assert "segment_results" in study.analysis_state["per_recording"]["rec_0001"]

    def test_apply_segment_results_requires_segment_def_for_persistence(self):
        state = _make_app_state()
        study = _make_study()
        seg_result = SimpleNamespace(signal_stats={})

        with pytest.raises(ValueError, match="has no segment_def"):
            apply_segment_results(state, study, [seg_result])

    def test_apply_segment_results_requires_signal_stats_dict_for_persistence(self):
        state = _make_app_state()
        study = _make_study()
        seg_result = SimpleNamespace(
            segment_def=SegmentDef.create("baseline", 0.0, 10.0),
            signal_stats=None,
        )

        with pytest.raises(ValueError, match="signal_stats has type NoneType"):
            apply_segment_results(state, study, [seg_result])
