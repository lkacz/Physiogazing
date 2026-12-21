"""
Integration tests for the full autonomy pipeline.

These tests exercise the complete plan/execute/validate loop with
realistic mock state, verifying that the runtime can drive a recording
from PREPROCESS to REVIEW through the correct sequence of actions.

No Qt, no real LLM calls, no real workers — but the observation
builder, validators, and state mutation logic are all real.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from nova_services.autonomy_runtime import (
    ActionResult,
    AutonomyRuntime,
    RunCharter,
    StudyRunResult,
    is_terminal_success,
    validate_action_result,
)


# ── Realistic mock state ────────────────────────────────────────────────


def _make_realistic_session():
    """Build a session with beat-level signals mimicking real data."""
    n = 500
    t = np.linspace(0, 300, n)  # 5 minutes
    signals = {}
    rng = np.random.default_rng(42)
    for name in ("sbp", "dbp", "hr", "map"):
        signals[name] = SimpleNamespace(
            x_time_sec=t,
            y_raw=rng.standard_normal(n) * 10 + 120,
            y_cleaned=None,
            outlier_flags=None,
            name=name,
            metadata={},
        )
    return SimpleNamespace(
        signals=signals,
        raw_signals={},
        session_key="rec_0001",
        metadata={"device": "Finapres NOVA"},
        markers_df=None,
        segment_regions=[
            {"label": "Baseline", "start": 0.0, "stop": 60.0},
            {"label": "Tilt", "start": 60.0, "stop": 240.0},
            {"label": "Recovery", "start": 240.0, "stop": 300.0},
        ],
        readonly_copy=lambda: SimpleNamespace(signals=signals, raw_signals={}),
    )


def _make_realistic_state(session):
    """Build a mock DesktopAppState with realistic structure."""
    return SimpleNamespace(
        stage="PREPROCESS",
        active_recording="rec_0001",
        selected_signals=list(session.signals.keys()),
        all_study_signals=list(session.signals.keys()),
        active_signal="sbp",
        native_session_signals=session,
        study_selected_signals=None,
        outlier_flags={},
        burden_stats={},
        qc_results={},
        qc_config=SimpleNamespace(),
        segment_defs=[],
        segment_results=[],
        segment_config=SimpleNamespace(),
        signal_review={s: "pending" for s in session.signals},
        recording_review={},
        export_signal_parameters=None,
        detection_profiles={"Default": SimpleNamespace(settings={"threshold": 3.5})},
        signal_profile_map={s: "Default" for s in session.signals},
        context={},
        metadata=[],
        # Methods
        set_signal_review=MagicMock(side_effect=lambda s, st: None),
        save_signal_review_to_recording=MagicMock(),
        set_recording_review=MagicMock(side_effect=lambda r, st: None),
        all_signals_reviewed=MagicMock(return_value=False),
        get_approved_signals=MagicMock(return_value=[]),
        get_cached_parsed=MagicMock(return_value=None),
        get_cached_recording=MagicMock(return_value=None),
        cache_parsed=MagicMock(),
        cache_recording=MagicMock(),
        invalidate_cached_recording=MagicMock(),
        load_signal_review_from_recording=MagicMock(),
        init_signal_review=MagicMock(),
        update_study_signals=MagicMock(),
        restore_recording_ephemeral=MagicMock(return_value=None),
        clear_manual_edit_history_for_signals=MagicMock(),
        force_stage=MagicMock(),
        transition_to=MagicMock(),
        resolve_settings_for_signals=MagicMock(return_value={
            s: {"threshold": 3.5, "method": "mad", "window": 100,
                "interpolation": "none", "max_gap_sec": 2.0,
                "max_gap_beats": 3}
            for s in session.signals
        }),
        detection_finished=SimpleNamespace(emit=MagicMock()),
        study_dirty=SimpleNamespace(emit=MagicMock()),
        get_all_tier1_edits=MagicMock(return_value=None),
        get_effective_tier1_config=MagicMock(return_value=None),
        build_tier1_settings_report=MagicMock(return_value=None),
        get_all_recording_tier1_signal_inventory=MagicMock(return_value=None),
    )


def _make_realistic_study():
    rec = SimpleNamespace(
        id="rec_0001",
        format="finapres_csv",
        source_paths=["file1.csv"],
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
        task_label="tilt_test",
        recordings=[rec],
    )
    participant = SimpleNamespace(sessions={"ses-01": session})
    return SimpleNamespace(
        study_name="Synthetic Study",
        created_at="2026-01-15",
        updated_at="2026-04-05",
        participants={"sub-01": participant},
        bids_metadata=SimpleNamespace(
            task_name="tilt_test",
            authors=[],
        ),
        analysis_state={"per_recording": {}},
    )


# ── Scripted planner ────────────────────────────────────────────────────


def _burden_for_selected(state, pct_removed: float = 3.0) -> dict:
    return {
        sig: {
            "pct_removed": pct_removed,
            "n_total": 500,
            "max_gap_sec": 1.2,
            "max_gap_beats": 2,
        }
        for sig in state.selected_signals
    }


def _qc_for_selected(state) -> dict:
    masks = {}
    session = getattr(state, "native_session_signals", None)
    signals = getattr(session, "signals", {}) if session is not None else {}
    for sig in state.selected_signals:
        signal = signals.get(sig) if isinstance(signals, dict) else None
        raw = getattr(signal, "y_raw", None)
        if raw is None:
            raw = getattr(signal, "y_original", None)
        n = len(raw) if raw is not None else 0
        masks[sig] = np.zeros(n, dtype=bool)
    return {
        "flags": {
            "ANY": False,
            "DEV_NO_BEAT": False,
            "PHYSIO_RANGE": False,
            "RHYTHM_IBI_RANGE": False,
        },
        "beat_masks": masks,
    }


class ScriptedPlanner:
    """A deterministic planner that follows a fixed action sequence.

    Used to verify the runtime handles a realistic multi-step workflow.
    """

    def __init__(self, script: list[list[dict]]) -> None:
        self._script = script
        self._turn = 0

    def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
        if self._turn < len(self._script):
            actions = self._script[self._turn]
            self._turn += 1
            return {
                "text": f"Turn {self._turn}: executing {len(actions)} action(s).",
                "tool_calls": actions,
                "usage": {"input_tokens": 5000, "output_tokens": 500},
            }
        return {"text": "Done.", "tool_calls": []}


# ── Stateful executor ──────────────────────────────────────────────────


class StatefulExecutor:
    """An executor that mutates the mock state realistically.

    Simulates the effect of detection, QC, segments, and review on
    the app state so the observation builder sees correct state.
    """

    def __init__(self, state, session):
        self._state = state
        self._session = session

    def __call__(self, action_name: str, params: dict) -> ActionResult:
        s = self._state

        if action_name == "run_detection":
            # Simulate detection: set y_cleaned, burden
            for sig_name, sig in self._session.signals.items():
                sig.y_cleaned = sig.y_raw.copy()
                sig.outlier_flags = np.zeros(len(sig.y_raw), dtype=bool)
                # Mark ~3% as outliers
                n_outliers = int(len(sig.y_raw) * 0.03)
                sig.outlier_flags[:n_outliers] = True
            s.outlier_flags = {
                sig: np.zeros(500, dtype=bool) for sig in s.selected_signals
            }
            s.burden_stats = _burden_for_selected(s)
            s.stage = "QC"
            s.qc_results = {}
            return ActionResult(success=True, action=action_name)

        if action_name == "run_qc":
            s.qc_results = _qc_for_selected(s)
            s.stage = "REVIEW"
            return ActionResult(success=True, action=action_name)

        if action_name == "compute_segments":
            s.segment_results = [
                SimpleNamespace(
                    segment_def=SimpleNamespace(name=r["label"]),
                    signal_stats={
                        sig: {"mean": 120.0, "sd": 5.0}
                        for sig in s.selected_signals
                    },
                )
                for r in self._session.segment_regions
            ]
            s.segment_defs = [
                SimpleNamespace(
                    name=r["label"],
                    start_sec=r["start"],
                    stop_sec=r["stop"],
                    source="markers",
                )
                for r in self._session.segment_regions
            ]
            return ActionResult(success=True, action=action_name)

        if action_name == "set_signal_review":
            sig = params.get("signal", "")
            status = params.get("status", "")
            s.signal_review[sig] = status
            return ActionResult(success=True, action=action_name)

        if action_name == "observe_state":
            return ActionResult(success=True, action=action_name)

        if action_name == "load_recording":
            return ActionResult(success=True, action=action_name)

        return ActionResult(
            success=True, action=action_name, params=params,
        )


# ── Integration tests ──────────────────────────────────────────────────


class TestFullPipelineIntegration:
    """End-to-end test: PREPROCESS → detect → QC → approve → review."""

    def test_full_recording_pipeline(self):
        """A scripted planner drives a recording to review-ready."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        executor = StatefulExecutor(state, session)

        # Script: detect -> QC -> segments -> review all signals
        script = [
            # Turn 1: run detection
            [{"name": "run_detection", "input": {}}],
            # Turn 2: run QC
            [{"name": "run_qc", "input": {}}],
            # Turn 3: compute segments
            [{"name": "compute_segments", "input": {}}],
            # Turn 4: approve all signals
            [
                {"name": "set_signal_review", "input": {"signal": "sbp", "status": "approved"}},
                {"name": "set_signal_review", "input": {"signal": "dbp", "status": "approved"}},
                {"name": "set_signal_review", "input": {"signal": "hr", "status": "approved"}},
                {"name": "set_signal_review", "input": {"signal": "map", "status": "approved"}},
            ],
        ]

        planner = ScriptedPlanner(script)

        def observe():
            return build_autonomy_observation_from_state(state, study)

        charter = RunCharter(
            max_steps_per_recording=20,
            user_instructions="Analyze to review-ready state",
        )

        events = []
        runtime = AutonomyRuntime(
            charter,
            observe_fn=observe,
            execute_fn=executor,
            plan_fn=planner,
            event_fn=lambda t, d: events.append((t, d)),
        )

        result = runtime.run_recording()

        # Verify terminal success
        assert result.status == "success", (
            f"Expected success, got {result.status}: {result.reason}"
        )
        assert result.steps_taken == 4

        # Verify state was mutated correctly
        assert state.stage == "REVIEW"
        assert all(
            state.signal_review[s] == "approved"
            for s in ("sbp", "dbp", "hr", "map")
        )
        assert len(state.segment_results) == 3  # 3 marker regions
        assert state.burden_stats["sbp"]["pct_removed"] == 3.0

        # Verify audit trail
        assert len(result.audit) >= 4  # at least one entry per step
        actions = [e.action for e in result.audit]
        assert "run_detection" in actions
        assert "run_qc" in actions
        assert "set_signal_review" in actions

        # Verify token usage was tracked
        assert runtime.token_usage.turns == 4
        assert runtime.token_usage.total_input_tokens == 20000  # 4 * 5000
        assert runtime.token_usage.total_output_tokens == 2000  # 4 * 500

        # Verify events were emitted
        event_types = {e[0] for e in events}
        assert "step_start" in event_types
        assert "step_end" in event_types
        assert "action" in event_types
        assert "verdict" in event_types
        assert "token_usage" in event_types

    def test_pipeline_with_escalation(self):
        """Planner escalates when uncertain, runtime pauses correctly."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        executor = StatefulExecutor(state, session)

        script = [
            # Turn 1: detection
            [{"name": "run_detection", "input": {}}],
            # Turn 2: planner is uncertain, escalates
            [{"name": "escalate", "input": {
                "question": "Signal 'hr' has unusual variability. Should I use hampel instead of mad?"
            }}],
        ]

        planner = ScriptedPlanner(script)

        def observe():
            return build_autonomy_observation_from_state(state, study)

        charter = RunCharter(max_steps_per_recording=10)

        runtime = AutonomyRuntime(
            charter,
            observe_fn=observe,
            execute_fn=executor,
            plan_fn=planner,
        )

        result = runtime.run_recording()
        assert result.status == "escalated"
        assert "hampel" in result.reason
        assert result.steps_taken == 2

        # Verify escalation was recorded in audit
        escalation_entries = [e for e in result.audit if e.escalated]
        assert len(escalation_entries) == 1

    def test_study_level_two_recordings(self):
        """Study run processes two recordings sequentially."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        # Add a second recording
        rec2 = SimpleNamespace(
            id="rec_0002",
            format="finapres_csv",
            source_paths=["file2.csv"],
            source_hashes=None,
        )
        study.participants["sub-01"].sessions["ses-01"].recordings.append(rec2)

        executor = StatefulExecutor(state, session)
        turn_counter = [0]

        def planner(messages, tools):
            turn_counter[0] += 1
            # Alternate: detect -> QC -> review signals
            cycle = (turn_counter[0] - 1) % 3
            if cycle == 0:
                return {"text": "detect", "tool_calls": [
                    {"name": "run_detection", "input": {}},
                ]}
            elif cycle == 1:
                return {"text": "qc", "tool_calls": [
                    {"name": "run_qc", "input": {}},
                ]}
            else:
                return {"text": "review", "tool_calls": [
                    {"name": "set_signal_review", "input": {"signal": s, "status": "approved"}}
                    for s in state.selected_signals
                ]}

        charter = RunCharter(max_steps_per_recording=10)

        def observe():
            return build_autonomy_observation_from_state(state, study)

        # Reset state between recordings (simulating load)
        original_executor = executor

        def study_executor(action_name, params):
            if action_name == "load_recording":
                # Reset state for new recording
                state.stage = "PREPROCESS"
                state.qc_results = {}
                state.segment_results = []
                state.burden_stats = {}
                for sig in state.signal_review:
                    state.signal_review[sig] = "pending"
                for sig in session.signals.values():
                    sig.y_cleaned = None
                    sig.outlier_flags = None
                return ActionResult(success=True, action=action_name)
            return original_executor(action_name, params)

        runtime = AutonomyRuntime(
            charter,
            observe_fn=observe,
            execute_fn=study_executor,
            plan_fn=planner,
        )

        result = runtime.run_study(["rec_0001", "rec_0002"])

        assert isinstance(result, StudyRunResult)
        assert result.summary["total_recordings"] == 2
        assert result.summary["analyzed"] == 2
        assert result.outcomes["rec_0001"].status == "success"
        assert result.outcomes["rec_0002"].status == "success"


# ── Observation integration ─────────────────────────────────────────────


def build_autonomy_observation_from_state(state, study):
    """Use the real observation builder with mock state."""
    from nova_services.llm_state_snapshot import build_autonomy_observation
    return build_autonomy_observation(state, study, scope="recording")


class TestObservationIntegration:

    def test_observation_reflects_detection_state(self):
        """Observation shows burden after detection runs."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        # Before detection
        obs = build_autonomy_observation_from_state(state, study)
        assert obs["analysis_state"]["detection_burden"] == {}
        assert obs["analysis_state"]["pipeline_stage"] == "PREPROCESS"

        # Simulate detection
        state.burden_stats = _burden_for_selected(state, pct_removed=2.5)
        state.stage = "QC"

        obs = build_autonomy_observation_from_state(state, study)
        assert obs["analysis_state"]["detection_burden"]["sbp"]["pct_removed"] == 2.5
        assert obs["analysis_state"]["pipeline_stage"] == "QC"

    def test_observation_reflects_review_state(self):
        """Observation tracks signal review progression."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        obs = build_autonomy_observation_from_state(state, study)
        reviews = obs["review_state"]["signal_review"]
        assert all(v == "pending" for v in reviews.values())

        state.signal_review["sbp"] = "approved"
        state.signal_review["dbp"] = "rejected"
        obs = build_autonomy_observation_from_state(state, study)
        reviews = obs["review_state"]["signal_review"]
        assert reviews["sbp"] == "approved"
        assert reviews["dbp"] == "rejected"
        assert reviews["hr"] == "pending"

    def test_terminal_detection_matches_review_ready(self):
        """is_terminal_success agrees with a fully reviewed recording."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        state.stage = "REVIEW"
        state.qc_results = _qc_for_selected(state)
        state.signal_review = {s: "approved" for s in session.signals}

        obs = build_autonomy_observation_from_state(state, study)
        assert is_terminal_success(obs) is True

    def test_not_terminal_with_pending_signals(self):
        """is_terminal_success is False when signals are still pending."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        state.stage = "REVIEW"
        state.signal_review = {s: "approved" for s in session.signals}
        state.signal_review["hr"] = "pending"  # one pending

        obs = build_autonomy_observation_from_state(state, study)
        assert is_terminal_success(obs) is False

    def test_study_scope_observation(self):
        """Study-scope observation includes recordings_summary."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        obs = build_autonomy_observation_from_state(state, study)
        # Recording scope — no summary
        assert "recordings_summary" not in obs

        from nova_services.llm_state_snapshot import build_autonomy_observation
        obs = build_autonomy_observation(state, study, scope="study")
        assert "recordings_summary" in obs
        assert obs["recordings_summary"]["total"] == 1


# ── Validator integration ───────────────────────────────────────────────


class TestValidatorIntegration:

    def test_detection_verdict_from_real_observation(self):
        """Validator checks actual observation before/after detection."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        obs_before = build_autonomy_observation_from_state(state, study)

        # Simulate detection
        state.burden_stats = _burden_for_selected(state, pct_removed=4.0)
        state.stage = "QC"
        obs_after = build_autonomy_observation_from_state(state, study)

        result = ActionResult(success=True, action="run_detection")
        verdict = validate_action_result(
            "run_detection", result, obs_before, obs_after,
        )
        assert verdict.status == "success"

    def test_pathological_detection_triggers_escalation(self):
        """>50% burden triggers escalation verdict."""
        session = _make_realistic_session()
        state = _make_realistic_state(session)
        study = _make_realistic_study()

        obs_before = build_autonomy_observation_from_state(state, study)

        state.burden_stats = _burden_for_selected(state, pct_removed=4.0)
        state.burden_stats["sbp"]["pct_removed"] = 65.0
        obs_after = build_autonomy_observation_from_state(state, study)

        result = ActionResult(success=True, action="run_detection")
        verdict = validate_action_result(
            "run_detection", result, obs_before, obs_after,
        )
        assert verdict.status == "degraded"
        assert verdict.needs_escalation is True
        assert "65.0%" in verdict.question
