"""Offline chat context and analysis scope with synthetic study state."""

import types

import pandas as pd

from nova_desktop.llm_prompt_builder import (
    build_chat_system_message,
    estimate_token_count,
)
from nova_services.llm_state_snapshot import snapshot_study_state
from nova_desktop.app_state import DesktopAppState
from nova_services.study_model import (
    StudyFile,
    Participant,
    Session,
    Recording,
)


# ── Fixtures ─────────────────────────────────────────────────────────

def _make_study() -> StudyFile:
    study = StudyFile(study_name="Chat Test Study", created_at="2026-04-01")
    rec = Recording(
        id="rec_0001", type="nova_bundle", format="finapres_csv",
        source_paths=["synthetic.csv"], manufacturer="Finapres",
        sampling_frequency_hz=200.0,
    )
    sess = Session(label="ses-01", recordings=[rec])
    part = Participant(id="P001", sessions={"ses-01": sess})
    study.participants["P001"] = part
    return study


def _make_state() -> DesktopAppState:
    state = DesktopAppState()
    state._stage = "QC"
    state._active_recording = "rec_0001"
    state._selected_signals = ["sbp", "dbp", "hr"]
    state._active_signal = "sbp"
    state._burden_stats = {
        "sbp": {"pct_removed": 2.3, "n_total": 4500},
    }
    return state



class TestChatSystemMessage:

    def test_contains_science_reference(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "Detection Methods" in msg
        assert "QC Pipeline" in msg

    def test_contains_keyboard_shortcuts(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "F5" in msg
        assert "Ctrl+E" in msg

    def test_contains_snapshot(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "pipeline_stage" in msg
        assert "QC" in msg

    def test_contains_pipeline_studio_ai_trace(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        trace = snap["pipeline_studio"]

        assert trace["schema_version"] == "pipeline_studio_ai_trace.v1"
        assert trace["is_authoritative_analysis_record"] is False
        assert trace["source"] == "PipelineGraphModel"
        assert "pipeline_studio" in msg
        assert "next_action" in msg

    def test_snapshot_distinguishes_study_selected_from_current_recording(self):
        state = _make_state()
        study = _make_study()
        state.native_session_signals = types.SimpleNamespace(
            session_key="rec_0001",
            signals={
                "sbp": types.SimpleNamespace(
                    name="sbp",
                    source="basic",
                    x_time_sec=[0.0, 1.0],
                    y_original=[120.0, 121.0],
                )
            },
            raw_signals={},
            markers_df=pd.DataFrame(columns=["Time(sec)", "Label"]),
            segment_regions=[],
            metadata={},
        )
        state.all_study_signals = ["sbp", "advanced:CO(l/min)"]
        state.study_selected_signals = ["sbp", "advanced:CO(l/min)"]
        state.selected_signals = ["sbp"]

        snap = snapshot_study_state(state, study, scope="recording")

        assert snap["signals"]["selected"] == ["sbp"]
        assert snap["signals"]["study_selected"] == ["sbp", "advanced:CO(l/min)"]
        assert snap["signals"]["study_selected_unavailable_in_current_recording"] == [
            "advanced:CO(l/min)"
        ]
        assert snap["pipeline_studio"]["readiness"]["selected_count"] == 1
        assert snap["pipeline_studio"]["readiness"]["study_selected_count"] == 2
        assert (
            snap["pipeline_studio"]["readiness"]["study_selected_missing_count"] == 1
        )

    def test_detection_assignments_follow_selected_analysis_scope(self):
        state = _make_state()
        study = _make_study()
        state.all_study_signals = ["sbp", "dbp", "hr"]
        state.study_selected_signals = ["sbp"]
        state.selected_signals = ["sbp"]
        state._signal_profile_map = {
            "sbp": "Default",
            "dbp": "Default",
            "hr": "Default",
        }

        snap = snapshot_study_state(state, study, scope="recording")

        assert snap["detection"]["signal_assignments"] == {"sbp": "Default"}

    def test_autonomy_detection_assignments_follow_selected_analysis_scope(self):
        from nova_services.llm_state_snapshot import build_autonomy_observation

        state = _make_state()
        state.all_study_signals = ["sbp", "dbp", "hr"]
        state.study_selected_signals = ["sbp"]
        state.selected_signals = ["sbp"]
        state._signal_profile_map = {
            "sbp": "Default",
            "dbp": "Default",
            "hr": "Default",
        }

        obs = build_autonomy_observation(state, _make_study())

        assert obs["detection_settings"]["signal_assignments"] == {"sbp": "Default"}

    def test_signal_review_readiness_uses_selected_analysis_scope(self):
        state = _make_state()
        study = _make_study()
        state._stage = "REVIEW"
        state.native_session_signals = types.SimpleNamespace(
            session_key="rec_0001",
            signals={
                "sbp": types.SimpleNamespace(
                    name="sbp",
                    source="basic",
                    x_time_sec=[0.0, 1.0],
                    y_original=[120.0, 121.0],
                ),
                "dbp": types.SimpleNamespace(
                    name="dbp",
                    source="basic",
                    x_time_sec=[0.0, 1.0],
                    y_original=[80.0, 81.0],
                ),
            },
            raw_signals={},
            markers_df=pd.DataFrame(columns=["Time(sec)", "Label"]),
            segment_regions=[],
            metadata={},
        )
        state.selected_signals = ["sbp"]
        state._signal_review = {"sbp": "approved", "dbp": "pending"}

        snap = snapshot_study_state(state, study, scope="recording")

        scope = snap["signal_review_scope"]
        assert scope["selected_signal_review"] == {"sbp": "approved"}
        assert scope["current_session_signal_review"] == {
            "sbp": "approved",
            "dbp": "pending",
        }
        review_check = next(
            check for check in snap["readiness"]["checks"]["REVIEW"]
            if check["check"] == "Signal reviews complete"
        )
        assert review_check["status"] == "pass"
        assert "in 1 selected analysis signal" in review_check["detail"]
        assert "1 unselected current-session signal" in review_check["detail"]

    def test_export_missing_context_ignores_unselected_pending_review(self):
        state = _make_state()
        study = _make_study()
        state._stage = "EXPORT"
        state.native_session_signals = types.SimpleNamespace(
            session_key="rec_0001",
            signals={
                "sbp": types.SimpleNamespace(
                    name="sbp",
                    source="basic",
                    x_time_sec=[0.0, 1.0],
                    y_original=[120.0, 121.0],
                ),
                "dbp": types.SimpleNamespace(
                    name="dbp",
                    source="basic",
                    x_time_sec=[0.0, 1.0],
                    y_original=[80.0, 81.0],
                ),
            },
            raw_signals={},
            markers_df=pd.DataFrame(columns=["Time(sec)", "Label"]),
            segment_regions=[],
            metadata={},
        )
        state.selected_signals = ["sbp"]
        state._signal_review = {"sbp": "approved", "dbp": "pending"}

        snap = snapshot_study_state(state, study, scope="recording")

        assert not any(
            "dbp" in warning and "pending review" in warning
            for warning in snap["missing_context"]
        )

    def test_export_preflight_snapshot_does_not_count_stale_qc(self):
        state = _make_state()
        study = _make_study()
        state._context["stale_qc_recordings"] = ["rec_0001"]
        study.analysis_state = {
            "per_recording": {
                "rec_0001": {
                    "segment_results": [{"segment_id": "full"}],
                    "qc_results": {"beat_masks": {"sbp": [False, False]}},
                },
            },
            "recording_review": {"rec_0001": "approved"},
        }

        snap = snapshot_study_state(state, study, scope="recording")

        assert snap["export_preflight"]["qc_run"] == 0
        assert snap["export_preflight"]["stale_qc_results"] == 1
        assert any("QC results are stale" in warning for warning in snap["missing_context"])

    def test_contains_readiness_matrix(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "Should I trust my QC" in msg

    def test_does_not_contain_what_you_should_return(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "What You Should Return" not in msg

    def test_chat_preamble_is_conversational(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "conversational" in msg.lower()
        assert "interactive conversation" in msg.lower()

    def test_chat_system_message_uses_current_detection_method_name(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        assert "nk2_rr_fix" in msg
        assert "nk2_sd/nk2_rr)" not in msg

    def test_methods_text_included(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(
            snap, methods_text="Methods: MAD detection at 200 Hz."
        )
        assert "Methods: MAD detection at 200 Hz." in msg

    def test_provenance_text_included(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(
            snap, provenance_text="Steps: parse -> detect -> export"
        )
        assert "Steps: parse -> detect -> export" in msg

    def test_all_sections_included_by_default(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(snap)
        # Default now includes all sections (export spec, segment tutorial).
        assert "Export" in msg
        tokens = estimate_token_count(msg)
        assert tokens > 15000  # full context is large

    def test_export_spec_can_be_excluded(self):
        state = _make_state()
        study = _make_study()
        snap = snapshot_study_state(state, study, scope="recording")
        msg = build_chat_system_message(
            snap, include_export_spec=False, include_segment_tutorial=False,
        )
        tokens = estimate_token_count(msg)
        # Still much smaller than the full export/tutorial prompt, while
        # retaining the expanded scientific-boundaries reference and snapshot
        # schema.  This is an approximate four-characters-per-token guard.
        assert tokens < 20000

    def test_missing_context_included(self):
        state = DesktopAppState()
        snap = snapshot_study_state(state, None, scope="recording")
        msg = build_chat_system_message(snap)
        assert "No active study loaded" in msg

    def test_no_study_still_works(self):
        state = DesktopAppState()
        snap = snapshot_study_state(state, None, scope="recording")
        msg = build_chat_system_message(snap)
        assert len(msg) > 1000  # still has science reference
        assert "Detection Methods" in msg
