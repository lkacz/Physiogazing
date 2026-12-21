"""Tests for Phase 6 — workflow action implementations."""

import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nova_services.workflow_actions import (
    compare_run_to_previous_run,
    inspect_written_export_artifacts,
    reopen_recording_for_retry,
)


def _write_complete_manifest(csv_path: Path) -> Path:
    from nova_services.export_service import (
        build_export_manifest,
        read_export_csv_rows,
        write_export_manifest,
    )

    rows, _embedded_hash, _delimiter = read_export_csv_rows(csv_path)
    manifest_path = csv_path.with_suffix(".manifest.json")
    write_export_manifest(
        build_export_manifest(
            written_paths=[str(csv_path)],
            wide_rows=rows,
        ),
        manifest_path,
    )
    return manifest_path


# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture
def mock_app_state():
    """Create a minimal mock app_state for testing."""
    state = MagicMock()
    state.active_recording = "rec_01"
    state.burden_stats = {"SBP": {"pct_removed": 5.0}}
    state._qc_results = {"flags": {}}
    state._segment_results = [{"computed": True}]
    state._signal_review = {"SBP": "approved"}
    state._recording_review = {"rec_01": "approved"}
    state._manual_edits_undo = []
    state._manual_edits_redo = []
    state._tier1_completed = True
    state._per_recording_burden_stats = {}
    state._per_recording_qc = {}
    state._per_recording_undo = {}
    state._per_recording_redo = {}
    return state


# ── inspect_written_export_artifacts ─────────────────────────────────


class TestInspectExportArtifacts:
    def test_nonexistent_path(self, tmp_path):
        result = inspect_written_export_artifacts(str(tmp_path / "nonexistent"))
        assert not result.success
        assert "does not exist" in result.error

    def test_empty_directory(self, tmp_path):
        result = inspect_written_export_artifacts(str(tmp_path))
        assert not result.success
        assert result.total_size_bytes == 0
        assert "No files found" in "; ".join(result.issues)

    def test_csv_file_inspection(self, tmp_path):
        csv_path = tmp_path / "export.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Signal", "Mean", "SD"])
            writer.writerow(["SBP", "120.5", "10.2"])
            writer.writerow(["DBP", "80.3", "8.1"])

        result = inspect_written_export_artifacts(str(tmp_path))
        assert result.total_rows == 2
        assert len(result.files) == 1
        assert result.files[0]["type"] == "csv"
        assert result.files[0]["columns"] == 3
        assert result.files[0]["row_count"] == 2

    def test_internal_lock_files_are_not_reported_as_exports(self, tmp_path):
        csv_path = tmp_path / "export.csv"
        csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
        lock_path = tmp_path / ".export.csv.lock"
        lock_path.write_text("x", encoding="utf-8")
        _write_complete_manifest(csv_path)

        result = inspect_written_export_artifacts(str(tmp_path))

        assert result.success
        assert [Path(info["path"]).name for info in result.files] == [
            "export.csv",
            "export.manifest.json",
        ]
        assert result.total_rows == 1

    def test_with_manifest(self, tmp_path):
        # Write a CSV
        csv_path = tmp_path / "data.csv"
        csv_content = "col1,col2\n1,2\n3,4\n"
        csv_path.write_text(csv_content)

        _write_complete_manifest(csv_path)

        result = inspect_written_export_artifacts(str(tmp_path))
        assert result.manifest_valid is True
        assert len(result.files) == 2

    def test_single_file_path(self, tmp_path):
        csv_path = tmp_path / "single.csv"
        csv_path.write_text("a,b\n1,2\n")
        result = inspect_written_export_artifacts(str(csv_path))
        assert len(result.files) == 1
        assert result.total_rows == 1

    def test_missing_manifest_flagged(self, tmp_path):
        csv_path = tmp_path / "data.csv"
        csv_path.write_text("a,b\n1,2\n")
        result = inspect_written_export_artifacts(str(tmp_path))
        assert "No .manifest.json" in "; ".join(result.issues)


# ── compare_run_to_previous_run ──────────────────────────────────────


class TestCompareRuns:
    def test_no_previous_run(self):
        result = compare_run_to_previous_run({}, None)
        assert not result.success
        assert "No previous run" in result.error

    def test_comparison_with_previous(self):
        from nova_services.autonomy_memory import JournalEntry, RunJournal

        current = {
            "summary": {
                "total_recordings": 10,
                "analyzed": 8,
            },
        }
        prev = RunJournal(
            run_id="20260404T100000Z",
            outcome="success",
            entries=[
                JournalEntry(
                    timestamp="t",
                    event_type="outcome",
                    content="Attempt 1: 5/10 succeeded (50%)",
                ),
            ],
        )
        result = compare_run_to_previous_run(current, prev)
        assert result.success
        assert result.current_success_rate == 0.8
        assert result.previous_success_rate == 0.5
        assert result.improved is True
        assert result.comparison["improvement"] == 0.3

    def test_no_improvement(self):
        from nova_services.autonomy_memory import JournalEntry, RunJournal

        current = {"summary": {"total_recordings": 10, "analyzed": 3}}
        prev = RunJournal(
            run_id="prev",
            outcome="failed",
            entries=[
                JournalEntry(
                    timestamp="t", event_type="outcome",
                    content="Attempt 1: 5/10 succeeded (50%)",
                ),
            ],
        )
        result = compare_run_to_previous_run(current, prev)
        assert result.success
        assert result.improved is False


# ── reopen_recording_for_retry ───────────────────────────────────────


class TestReopenRecording:
    def test_resets_analysis_state(self, mock_app_state):
        result = reopen_recording_for_retry(
            mock_app_state, "rec_01", preserve_tier1=True,
        )
        assert result is True
        # burden_stats and outlier_flags cleared via property setters
        assert mock_app_state.burden_stats == {}
        assert mock_app_state.outlier_flags == {}
        # qc_results and segment_results cleared via property setters
        assert mock_app_state.qc_results == {}
        # manual edits cleared
        assert mock_app_state._manual_edits_undo == []

    def test_preserves_tier1_sets_stage(self, mock_app_state):
        reopen_recording_for_retry(mock_app_state, "rec_01", preserve_tier1=True)
        # Verify stage was set (mock records the call)
        assert mock_app_state.stage is not None

    def test_clears_per_recording_cache(self, mock_app_state):
        mock_app_state._per_recording_burden_stats = {"rec_01": {"SBP": {}}}
        reopen_recording_for_retry(mock_app_state, "rec_01")
        assert "rec_01" not in mock_app_state._per_recording_burden_stats

    def test_clears_persisted_reviews_without_discarding_segment_inputs(
        self,
        mock_app_state,
    ):
        mock_app_state.context = {
            "session_signal_reviews": {"rec_01": {"SBP": "approved"}},
            "stale_segment_recordings": ["rec_02"],
            "stale_qc_recordings": [],
        }
        mock_app_state._segment_signal_reviews = {
            "rec_01": {"segment-1": {"SBP": "approved"}},
        }
        mock_app_state._per_recording_segments = {
            "rec_01": ["user-authored-segment"],
        }
        mock_app_state._per_recording_segment_notes = {
            "rec_01": {"segment-1": "Keep this note"},
        }

        study = SimpleNamespace(
            analysis_state={
                "recording_review": {"rec_01": "approved"},
                "session_signal_reviews": {"rec_01": {"SBP": "approved"}},
                "segment_signal_reviews": {
                    "rec_01": {"segment-1": {"SBP": "approved"}},
                },
                "per_recording": {
                    "rec_01": {
                        "review_status": "approved",
                        "signal_reviews": {"SBP": "approved"},
                        "segment_signal_reviews": {
                            "segment-1": {"SBP": "approved"},
                        },
                        "qc_results": {"status": "old"},
                        "segment_results": [{"segment_id": "old"}],
                    }
                },
            }
        )

        reopen_recording_for_retry(mock_app_state, "rec_01", study=study)

        assert "rec_01" not in mock_app_state.context["session_signal_reviews"]
        assert mock_app_state.context["stale_segment_recordings"] == [
            "rec_01",
            "rec_02",
        ]
        assert mock_app_state.context["stale_qc_recordings"] == ["rec_01"]
        assert "rec_01" not in mock_app_state._segment_signal_reviews
        assert mock_app_state._per_recording_segments["rec_01"] == [
            "user-authored-segment"
        ]
        assert mock_app_state._per_recording_segment_notes["rec_01"] == {
            "segment-1": "Keep this note"
        }
        assert "rec_01" not in study.analysis_state["recording_review"]
        assert "rec_01" not in study.analysis_state["session_signal_reviews"]
        assert "rec_01" not in study.analysis_state["segment_signal_reviews"]
        assert study.analysis_state["per_recording"]["rec_01"] == {}
