"""Tests for Phase 6 — YOLO runtime, tool definitions, validation."""

from nova_services.autonomy_runtime import (
    AUTONOMY_TOOL_DEFINITIONS,
    BIDS_TOOL_DEFINITIONS,
    CORRECTION_TOOL_DEFINITIONS,
    EXPORT_TOOL_DEFINITIONS,
    MEMORY_TOOL_DEFINITIONS,
    POST_EXPORT_TOOL_DEFINITIONS,
    REITERATION_TOOL_DEFINITIONS,
    RECOMMENDED_POLICY,
    TOKEN_BUDGET_PROFILES,
    YOLO_POLICY,
    ActionResult,
    AttemptResult,
    AutonomyRuntime,
    RunCharter,
    YOLORunResult,
    YOLOStopConditions,
    validate_action_result,
)


# ── YOLO Policy ──────────────────────────────────────────────────────


class TestYOLOPolicy:
    def test_yolo_policy_larger_budgets(self):
        assert YOLO_POLICY.max_steps == 100
        assert YOLO_POLICY.max_retries_per_action == 10
        assert YOLO_POLICY.max_consecutive_no_improvement == 10

    def test_recommended_policy_defaults(self):
        assert RECOMMENDED_POLICY.max_steps == 30
        assert RECOMMENDED_POLICY.max_retries_per_action == 3

    def test_yolo_token_budget_registered(self):
        assert "yolo" in TOKEN_BUDGET_PROFILES
        yolo = TOKEN_BUDGET_PROFILES["yolo"]
        assert yolo.max_output_tokens == 16384
        assert yolo.total_input_budget == 50_000_000


class TestRunCharter:
    def test_yolo_defaults(self):
        charter = RunCharter.yolo_defaults()
        assert charter.autonomy_profile == "yolo"
        assert charter.clarification_policy == "best_effort_no_questions"
        assert charter.max_steps_per_recording == 100
        assert charter.max_retries_per_action == 10
        assert charter.auto_export is False
        assert charter.yolo_stop_conditions is not None
        assert charter.token_budget == "yolo"
        assert charter.maximum_autonomy_requested is True
        assert charter.risk_acknowledged is False
        assert charter.risk_notice_version

    def test_yolo_to_dict(self):
        charter = RunCharter.yolo_defaults()
        d = charter.to_dict()
        assert d["autonomy_profile"] == "yolo"
        assert d["auto_export"] is False
        assert d["maximum_autonomy_requested"] is True
        assert d["risk_acknowledged"] is False
        assert d["risk_notice_version"]
        assert "yolo_stop_conditions" in d
        assert d["yolo_stop_conditions"]["max_attempts"] == 3

    def test_recommended_defaults(self):
        charter = RunCharter()
        assert charter.autonomy_profile == "recommended"
        assert charter.max_steps_per_recording == 30
        assert charter.auto_export is False

    def test_resolve_budget_yolo(self):
        charter = RunCharter.yolo_defaults()
        budget = charter.resolve_budget()
        assert budget.name == "yolo"


class TestYOLOStopConditions:
    def test_defaults(self):
        sc = YOLOStopConditions()
        assert sc.max_attempts == 3
        assert sc.success_threshold == 0.8
        assert sc.no_improvement_plateau == 2
        assert sc.max_wall_clock_seconds == 7200
        assert sc.repeated_failure_threshold == 3

    def test_to_dict(self):
        sc = YOLOStopConditions(max_attempts=5)
        d = sc.to_dict()
        assert d["max_attempts"] == 5


class TestDatasetPrivacy:
    def test_license_and_original_files_require_explicit_choices(self, monkeypatch):
        from PySide6.QtWidgets import QApplication, QMessageBox
        from nova_desktop.dialogs.dataset_metadata_dialog import DatasetMetadataDialog
        from nova_services.study_model import StudyFile

        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        warnings = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda parent, title, text: warnings.append(text),
        )
        study = StudyFile(study_name="Synthetic")
        study.bids_metadata.authors = ["Test lab"]
        study.bids_metadata.description = "Generated signals"
        dialog = DatasetMetadataDialog(study)
        assert dialog.get_metadata()["copy_source_files"] is False
        assert dialog.get_metadata()["license"] == ""
        dialog._validate_and_accept()
        assert warnings == ["A license must be selected or specified."]
        assert not dialog.result()
        dialog._chk_copy_source.setChecked(True)
        dialog._combo_license.setCurrentIndex(dialog._combo_license.findData("CC0-1.0"))
        dialog._validate_and_accept()
        assert dialog.result()
        assert dialog.get_metadata()["copy_source_files"] is True
        assert dialog.get_metadata()["license"] == "CC0-1.0"
        for existing in ("CC-BY-4.0", "Custom test terms"):
            study.bids_metadata.license = existing
            reopened = DatasetMetadataDialog(study)
            assert reopened.get_metadata()["license"] == existing
            assert reopened.get_metadata()["copy_source_files"] is False
            reopened.close()
        app.processEvents()

    def test_local_bids_exports_keep_signal_tables_and_gate_originals(self, tmp_path):
        from types import SimpleNamespace
        from nova_services.bids_export import export_bids
        from nova_services.study_model import Participant, Recording, Session, StudyFile

        source = tmp_path / "synthetic.csv"
        source.write_text("time,value\n0,3\n1,4\n2,5\n", encoding="utf-8")
        rec = Recording("r1", "single_file", "csv", source_paths=[str(source)])
        session = Session("run", task_label="rest", recordings=[rec])
        study = StudyFile(study_name="Synthetic", participants={
            "p1": Participant("p1", sessions={"run": session}),
        })
        signal = SimpleNamespace(
            x_time_sec=[0, 1, 2], y_original=[3, 4, 5], metadata={"unit": "mV"},
        )
        snapshot = SimpleNamespace(signals={"test": signal})
        destination = tmp_path / "dataset"
        # Also re-export without opt-in after a run that included originals.
        for options in ({}, {"copy_source_files": True}, {}):
            result = export_bids(
                study, str(destination),
                session_snapshots_by_recording={rec.id: snapshot}, **options,
            )
            assert result["published"], result
            assert list(destination.rglob("*_physio.tsv.gz"))
            copies = list(destination.rglob(source.name))
            if options:
                assert len(copies) == 1
                assert copies[0].read_bytes() == source.read_bytes()
            else:
                assert copies == []

    def test_provenance_keeps_hashes_and_omits_local_names_by_default(self):
        from nova_services.dataset_export import _collect_source_files
        from nova_services.study_model import Participant, Recording, Session, StudyFile

        source = "folder/synthetic.csv"
        rec = Recording(
            "r1", "single_file", "csv",
            source_paths=[source], source_hashes={source: "sample-hash"},
        )
        session = Session("run", recordings=[rec])
        study = StudyFile(study_name="Synthetic", participants={
            "p1": Participant("p1", sessions={"run": session}),
        })
        assert _collect_source_files(study) == [
            {"path": "source-0001", "type": "csv", "hash": "sample-hash"},
        ]
        assert _collect_source_files(study, include_names=True)[0]["path"] == "synthetic.csv"

    def test_ai_cannot_opt_in_on_behalf_of_the_researcher(self):
        from types import SimpleNamespace
        from nova_desktop.autonomy_flow import _execute_inline
        from nova_services.headless_autonomy import _bids_export_param_validation_error

        tool = next(t for t in BIDS_TOOL_DEFINITIONS if t["name"] == "export_bids")
        props = tool["input_schema"]["properties"]
        for key in ("copy_source_files", "preserve_sourcedata"):
            assert key not in props
            params = {"output_dir": "dataset", key: True, "confirmed": True}
            assert _bids_export_param_validation_error(params)
            state = SimpleNamespace(_pending_bids_export_params={"output_dir": "dataset"})
            result = _execute_inline("export_bids", params, state, None, None)
            assert not result.success and "original source files" in result.error
            assert state._pending_bids_export_params is None


# ── Tool definitions ─────────────────────────────────────────────────


class TestToolDefinitions:
    def test_memory_tools_count(self):
        assert len(MEMORY_TOOL_DEFINITIONS) == 4
        names = {t["name"] for t in MEMORY_TOOL_DEFINITIONS}
        assert names == {
            "retrieve_memory", "store_memory",
            "promote_strategy_to_memory", "demote_failed_strategy",
        }

    def test_post_export_tools_count(self):
        assert len(POST_EXPORT_TOOL_DEFINITIONS) == 2
        names = {t["name"] for t in POST_EXPORT_TOOL_DEFINITIONS}
        assert names == {
            "inspect_written_export_artifacts",
            "compare_run_to_previous_run",
        }

    def test_reiteration_tools_count(self):
        assert len(REITERATION_TOOL_DEFINITIONS) == 1
        assert REITERATION_TOOL_DEFINITIONS[0]["name"] == "reopen_recording_for_retry"

    def test_bids_tools_count(self):
        assert len(BIDS_TOOL_DEFINITIONS) == 2
        names = {t["name"] for t in BIDS_TOOL_DEFINITIONS}
        assert names == {"export_bids", "set_bids_metadata"}

    def test_export_bids_tool_schema_includes_group_level_option(self):
        export_tool = next(
            tool for tool in BIDS_TOOL_DEFINITIONS
            if tool["name"] == "export_bids"
        )
        properties = export_tool["input_schema"]["properties"]
        assert properties["include_group_level_columns"]["type"] == "boolean"

    def test_all_tools_have_required_fields(self):
        all_tools = (
            MEMORY_TOOL_DEFINITIONS
            + POST_EXPORT_TOOL_DEFINITIONS
            + REITERATION_TOOL_DEFINITIONS
            + BIDS_TOOL_DEFINITIONS
        )
        for tool in all_tools:
            assert "name" in tool, f"Tool missing 'name': {tool}"
            assert "description" in tool, f"Tool missing 'description': {tool}"
            assert "input_schema" in tool, f"Tool missing 'input_schema': {tool}"
            assert tool["input_schema"]["type"] == "object"

    def test_no_duplicate_tool_names_across_all_phases(self):
        all_tools = (
            AUTONOMY_TOOL_DEFINITIONS
            + CORRECTION_TOOL_DEFINITIONS
            + EXPORT_TOOL_DEFINITIONS
            + MEMORY_TOOL_DEFINITIONS
            + POST_EXPORT_TOOL_DEFINITIONS
            + REITERATION_TOOL_DEFINITIONS
            + BIDS_TOOL_DEFINITIONS
        )
        names = [t["name"] for t in all_tools]
        assert len(names) == len(set(names)), (
            f"Duplicate tool names: "
            f"{[n for n in names if names.count(n) > 1]}"
        )


# ── Validation for Phase 6 actions ───────────────────────────────────


class TestPhase6Validation:
    def test_memory_actions_succeed(self):
        for action in ("retrieve_memory", "store_memory",
                       "promote_strategy_to_memory", "demote_failed_strategy"):
            result = ActionResult(success=True, action=action)
            verdict = validate_action_result(action, result, {}, {})
            assert verdict.status == "success"

    def test_post_export_actions_succeed(self):
        for action in ("inspect_written_export_artifacts",
                       "compare_run_to_previous_run"):
            result = ActionResult(success=True, action=action)
            verdict = validate_action_result(action, result, {}, {})
            assert verdict.status == "success"

    def test_reopen_recording_succeeds(self):
        result = ActionResult(success=True, action="reopen_recording_for_retry")
        verdict = validate_action_result(
            "reopen_recording_for_retry", result, {}, {},
        )
        assert verdict.status == "success"

    def test_reopen_recording_fails_if_segments_still_computed(self):
        result = ActionResult(success=True, action="reopen_recording_for_retry")
        verdict = validate_action_result(
            "reopen_recording_for_retry", result, {},
            {"analysis_state": {"segments": {"computed": True}}},
        )
        assert verdict.status == "failed"
        assert verdict.hard_fail is True
        assert "segment results" in verdict.reason

    def test_reopen_recording_fails_if_qc_evidence_remains(self):
        result = ActionResult(success=True, action="reopen_recording_for_retry")
        verdict = validate_action_result(
            "reopen_recording_for_retry", result, {},
            {"analysis_state": {"qc_flags": {"flags": {"DEV_NO_BEAT": True}}}},
        )
        assert verdict.status == "failed"
        assert verdict.hard_fail is True
        assert "QC evidence" in verdict.reason

    def test_set_bids_metadata_succeeds(self):
        result = ActionResult(success=True, action="set_bids_metadata")
        verdict = validate_action_result("set_bids_metadata", result, {}, {})
        assert verdict.status == "success"

    def test_export_bids_unconfirmed_escalates(self):
        result = ActionResult(
            success=True, action="export_bids", params={},
        )
        verdict = validate_action_result("export_bids", result, {}, {})
        assert verdict.needs_escalation is True
        assert "confirm" in verdict.question.lower()

    def test_export_bids_confirmed_requires_staged_evidence(self):
        result = ActionResult(
            success=True, action="export_bids",
            params={"confirmed": True},
        )
        verdict = validate_action_result("export_bids", result, {}, {})
        assert verdict.status == "failed"
        assert verdict.hard_fail is True

    def test_export_bids_confirmed_with_staged_evidence_succeeds(self):
        result = ActionResult(
            success=True, action="export_bids",
            params={"confirmed": True},
            details={"staged_export_confirmed": True},
        )
        verdict = validate_action_result("export_bids", result, {}, {})
        assert verdict.status == "success"
        assert verdict.needs_escalation is False

    def test_failed_action_returns_failed(self):
        for action in ("retrieve_memory", "export_bids",
                       "reopen_recording_for_retry"):
            result = ActionResult(
                success=False, action=action, error="Something broke",
            )
            verdict = validate_action_result(action, result, {}, {})
            assert verdict.status == "failed"
            assert verdict.hard_fail is True


# ── YOLO outer loop ──────────────────────────────────────────────────


class TestYOLOOuterLoop:
    def _make_runtime(self, *, max_attempts=2, success_on_attempt=None):
        """Create a runtime with a mock planner that succeeds deterministically."""
        charter = RunCharter.yolo_defaults()
        charter.yolo_stop_conditions = YOLOStopConditions(
            max_attempts=max_attempts,
            success_threshold=0.8,
            no_improvement_plateau=2,
        )

        def _observe():
            return {
                "scope": "recording",
                "analysis_state": {
                    "pipeline_stage": "REVIEW",
                    "qc_flags": {"flags": {"ANY": False}},
                    "qc_scope": {
                        "selected_signal_count": 1,
                        "qc_selected_count": 1,
                        "missing_selected_count": 0,
                        "missing_selected_signals": [],
                    },
                },
                "review_state": {
                    "signal_review": {"SBP": "approved"},
                },
            }

        def _execute(action_name, params):
            return ActionResult(success=True, action=action_name, params=params)

        def _plan(messages, tools):
            # Return no actions to trigger terminal check
            return {
                "text": "Done",
                "tool_calls": [],
                "usage": {"input_tokens": 100, "output_tokens": 50},
            }

        runtime = AutonomyRuntime(
            charter,
            observe_fn=_observe,
            execute_fn=_execute,
            plan_fn=_plan,
            tool_definitions=AUTONOMY_TOOL_DEFINITIONS,
        )
        runtime._policy = YOLO_POLICY
        return runtime

    def test_yolo_run_succeeds_on_terminal(self):
        runtime = self._make_runtime(max_attempts=2)
        result = runtime.run_study_yolo(["rec_01"])
        assert isinstance(result, YOLORunResult)
        assert result.final_status == "success"
        assert len(result.attempts) >= 1
        assert result.best_attempt_idx >= 0

    def test_yolo_result_serialization(self):
        runtime = self._make_runtime()
        result = runtime.run_study_yolo(["rec_01"])
        d = result.to_dict()
        assert "attempts" in d
        assert "final_status" in d
        assert "total_wall_clock_seconds" in d
        assert isinstance(d["total_wall_clock_seconds"], float)

    def test_yolo_stop_on_budget(self):
        charter = RunCharter.yolo_defaults()
        charter.yolo_stop_conditions = YOLOStopConditions(
            max_attempts=10,
            max_wall_clock_seconds=0,  # immediate wall-clock stop
        )

        def _observe():
            return {"scope": "recording", "analysis_state": {}}

        def _execute(action_name, params):
            return ActionResult(success=False, action=action_name, error="fail")

        def _plan(messages, tools):
            return {"text": "", "tool_calls": [], "usage": {}}

        runtime = AutonomyRuntime(
            charter,
            observe_fn=_observe,
            execute_fn=_execute,
            plan_fn=_plan,
        )
        runtime._policy = YOLO_POLICY
        result = runtime.run_study_yolo(["rec_01"])
        # Should stop due to wall clock or budget
        assert result.final_status in ("budget_exhausted", "plateau", "success")


class TestAttemptResult:
    def test_to_dict(self):
        ar = AttemptResult(
            attempt_idx=0,
            success_rate=0.5,
            failure_patterns=["error_a"],
            lessons=["lesson_1"],
        )
        d = ar.to_dict()
        assert d["attempt_idx"] == 0
        assert d["success_rate"] == 0.5
        assert d["failure_patterns"] == ["error_a"]
