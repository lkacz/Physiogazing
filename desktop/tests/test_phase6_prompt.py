"""Tests for Phase 6 — planner prompt builder updates."""

from nova_desktop.llm_prompt_builder import build_autonomy_system_message


class TestYOLOPrompt:
    def _build_observation(self):
        return {
            "scope": "recording",
            "recording_identity": {
                "recording_id": "rec_01",
                "format": "finapres_csv",
                "participant": "P001",
            },
            "analysis_state": {
                "pipeline_stage": "PREPROCESS",
            },
            "signal_inventory": {
                "beat_level_signals": [{"signal_id": "SBP", "n_points": 1000}],
            },
        }

    def test_recommended_profile_no_yolo_rules(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs, autonomy_profile="recommended",
        )
        assert "YOLO Mode Rules" not in msg
        assert "Memory Tools Reference" not in msg

    def test_yolo_profile_includes_yolo_rules(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs, autonomy_profile="yolo",
        )
        assert "YOLO Mode Rules" in msg
        assert "100 steps per recording" in msg
        assert "10 retries per action" in msg
        assert "auto-export" in msg

    def test_yolo_includes_memory_tools_reference(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs, autonomy_profile="yolo",
        )
        assert "Memory Tools Reference" in msg
        assert "retrieve_memory" in msg
        assert "store_memory" in msg
        assert "promote_strategy_to_memory" in msg
        assert "demote_failed_strategy" in msg

    def test_yolo_includes_post_export_tools(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs, autonomy_profile="yolo",
        )
        assert "inspect_written_export_artifacts" in msg
        assert "compare_run_to_previous_run" in msg

    def test_yolo_includes_bids_tools(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs, autonomy_profile="yolo",
        )
        assert "export_bids" in msg
        assert "set_bids_metadata" in msg
        assert "include_group_level_columns" in msg

    def test_core_memory_included(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(
            obs,
            autonomy_profile="yolo",
            core_memory="Custom policy: always use conservative thresholds.",
        )
        assert "Core Memory" in msg
        assert "Custom policy: always use conservative thresholds" in msg

    def test_core_memory_not_included_when_none(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(obs, core_memory=None)
        assert "Core Memory" not in msg

    def test_existing_rules_preserved(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(obs, autonomy_profile="yolo")
        # Standard rules should still be present
        assert "Autonomy Operating Rules" in msg
        assert "Pipeline Action Order" in msg
        assert "Observation Field Guide" in msg

    def test_re_iteration_guidance(self):
        obs = self._build_observation()
        msg = build_autonomy_system_message(obs, autonomy_profile="yolo")
        assert "reopen_recording_for_retry" in msg
        assert "re-analysis" in msg.lower() or "re-iteration" in msg.lower()
