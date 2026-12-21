"""Tests for Phase 6 — data inspection tools (signal snippets, file snippets)."""

import json
from types import SimpleNamespace

import numpy as np

from nova_services.autonomy_runtime import (
    DATA_INSPECTION_TOOL_DEFINITIONS,
    ActionResult,
    validate_action_result,
)
from nova_services.workflow_actions import (
    inspect_signal_snippet,
    inspect_source_file_snippet,
)


# ── Fixtures ─────────────────────────────────────────────────────────


def _make_signal(name="SBP", n=500, source="basic"):
    """Create a minimal SignalSeries-like object."""
    t = np.linspace(0, 100, n)
    y = 120 + np.sin(t) * 10
    flags = np.zeros(n, dtype=bool)
    if n > 10:
        flags[10] = True
    if n > 20:
        flags[20] = True
    return SimpleNamespace(
        signal_id=f"{source}:{name}",
        name=name,
        source=source,
        x_time_sec=t,
        y_original=y.copy(),
        y_cleaned=y.copy(),
        outlier_flags=flags,
        metadata={"unit": "mmHg"},
    )


def _make_raw_signal(name="ECG", n=10000, fs=1000.0):
    """Create a minimal RawSignalSeries-like object."""
    t = np.arange(n) / fs
    y = np.sin(2 * np.pi * 1.0 * t)  # 1 Hz sine
    return SimpleNamespace(
        signal_id=f"adi:{name}",
        name=name,
        source="adi",
        sampling_rate_hz=fs,
        n_samples=n,
        y_values=y,
        x_time_sec=t,
        metadata={"unit": "mV"},
        get_time_sec=lambda start=0, stop=None, _t=t: _t[start:stop],
    )


def _make_app_state(signals=None, raw_signals=None):
    """Create minimal app_state with session signals."""
    session = SimpleNamespace(
        signals=signals or {},
        raw_signals=raw_signals or {},
    )
    state = SimpleNamespace(native_session_signals=session)
    return state


# ── inspect_signal_snippet: beat-level ───────────────────────────────


class TestInspectSignalSnippetBeatLevel:
    def test_basic_snippet(self):
        sig = _make_signal("SBP", n=100)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(state, signal_name="SBP", count=10)
        assert result.success
        assert result.signal_type == "beat_level"
        assert result.total_points == 100
        assert result.count == 10
        assert result.offset == 0
        assert len(result.rows) == 10
        assert result.unit == "mmHg"
        assert "index" in result.columns
        assert "time_sec" in result.columns
        assert "y_original" in result.columns
        assert "y_cleaned" in result.columns
        assert "outlier" in result.columns

    def test_negative_offset_reads_from_end(self):
        sig = _make_signal("HR", n=200)
        state = _make_app_state({"HR": sig})
        result = inspect_signal_snippet(
            state, signal_name="HR", offset=-20, count=20,
        )
        assert result.success
        assert result.offset == 180  # 200 - 20
        assert result.count == 20
        assert result.rows[0][0] == 180  # index

    def test_offset_past_end_clamps(self):
        sig = _make_signal("SBP", n=50)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", offset=9999, count=10,
        )
        assert result.success
        assert result.count <= 1  # at most 1 point at the end

    def test_count_capped_at_200(self):
        sig = _make_signal("SBP", n=500)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", count=999,
        )
        assert result.success
        assert result.count == 200

    def test_exclude_columns(self):
        sig = _make_signal("SBP", n=50)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", count=5,
            include_original=False, include_flags=False,
        )
        assert result.success
        assert "y_original" not in result.columns
        assert "outlier" not in result.columns
        assert "y_cleaned" in result.columns

    def test_outlier_flags_in_data(self):
        sig = _make_signal("SBP", n=50)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", offset=10, count=1,
        )
        assert result.success
        # Index 10 has outlier_flags[10] = True
        row = result.rows[0]
        flag_idx = result.columns.index("outlier")
        assert row[flag_idx] is True

    def test_signal_not_found(self):
        state = _make_app_state({})
        result = inspect_signal_snippet(state, signal_name="MISSING")
        assert not result.success
        assert "not found" in result.error

    def test_no_session_loaded(self):
        state = SimpleNamespace(native_session_signals=None)
        result = inspect_signal_snippet(state, signal_name="SBP")
        assert not result.success
        assert "No session" in result.error

    def test_fuzzy_match_by_signal_id(self):
        sig = _make_signal("IBI(ms)", n=50, source="basic")
        state = _make_app_state({"basic:IBI(ms)": sig})
        # Search by just the name part
        result = inspect_signal_snippet(state, signal_name="IBI(ms)")
        assert result.success


# ── inspect_signal_snippet: raw signals ──────────────────────────────


class TestInspectSignalSnippetRaw:
    def test_raw_signal_snippet(self):
        raw = _make_raw_signal("ECG", n=5000, fs=1000)
        state = _make_app_state(raw_signals={"adi:ECG": raw})
        result = inspect_signal_snippet(state, signal_name="adi:ECG", count=50)
        assert result.success
        assert result.signal_type == "raw"
        assert result.total_points == 5000
        assert result.sampling_rate_hz == 1000.0
        assert result.count == 50
        assert len(result.rows) == 50
        assert "value" in result.columns
        assert result.unit == "mV"

    def test_raw_fuzzy_match(self):
        raw = _make_raw_signal("ECG_II", n=100, fs=500)
        state = _make_app_state(raw_signals={"adi:ECG_II": raw})
        result = inspect_signal_snippet(state, signal_name="ECG_II")
        assert result.success
        assert result.signal_type == "raw"

    def test_raw_negative_offset(self):
        raw = _make_raw_signal("PPG", n=1000, fs=200)
        state = _make_app_state(raw_signals={"adi:PPG": raw})
        result = inspect_signal_snippet(
            state, signal_name="adi:PPG", offset=-100, count=100,
        )
        assert result.success
        assert result.offset == 900
        assert result.count == 100


# ── inspect_source_file_snippet ──────────────────────────────────────


class TestInspectSourceFileSnippet:
    def test_csv_file(self, tmp_path):
        csv_path = tmp_path / "data.csv"
        lines = ["Time,SBP,DBP,HR\n"]
        for i in range(50):
            lines.append(f"{i*0.5},{120+i*0.1},{80+i*0.05},{72+i*0.02}\n")
        csv_path.write_text("".join(lines))

        result = inspect_source_file_snippet(str(csv_path), max_lines=10)
        assert result.success
        assert result.has_header
        assert result.detected_delimiter == ","
        assert result.column_count == 4
        assert result.total_lines_read == 10
        assert "Time" in result.snippet
        assert "SBP" in result.snippet

    def test_tsv_file(self, tmp_path):
        tsv_path = tmp_path / "data.tsv"
        tsv_path.write_text("Time\tECG\tResp\n0.0\t0.5\t1.2\n0.001\t0.6\t1.1\n")
        result = inspect_source_file_snippet(str(tsv_path))
        assert result.success
        assert result.detected_delimiter == "\t"
        assert result.has_header
        assert result.column_count == 3

    def test_offset_reads_from_middle(self, tmp_path):
        path = tmp_path / "data.csv"
        lines = [f"line_{i}\n" for i in range(100)]
        path.write_text("".join(lines))
        result = inspect_source_file_snippet(
            str(path), offset_line=50, max_lines=10,
        )
        assert result.success
        assert result.total_lines_read == 10
        assert result.offset_line == 50
        assert "line_50" in result.snippet

    def test_max_lines_capped(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text("\n".join(f"row_{i}" for i in range(300)))
        result = inspect_source_file_snippet(str(path), max_lines=999)
        assert result.success
        assert result.total_lines_read <= 200  # capped at _MAX_FILE_SNIPPET_LINES

    def test_file_not_found(self, tmp_path):
        result = inspect_source_file_snippet(str(tmp_path / "nonexistent.csv"))
        assert not result.success
        assert "not found" in result.error

    def test_path_confinement(self, tmp_path):
        # File outside allowed roots
        other = tmp_path / "other"
        other.mkdir()
        secret = other / "secret.csv"
        secret.write_text("secret,data\n1,2\n")

        allowed = [str(tmp_path / "allowed")]
        result = inspect_source_file_snippet(
            str(secret), allowed_roots=allowed,
        )
        assert not result.success
        assert "validation failed" in result.error.lower()

    def test_numeric_header_detection(self, tmp_path):
        path = tmp_path / "noheader.csv"
        path.write_text("1.0,2.0,3.0\n4.0,5.0,6.0\n")
        result = inspect_source_file_snippet(str(path))
        assert result.success
        assert not result.has_header  # all numeric = no header

    def test_encoding_fallback(self, tmp_path):
        path = tmp_path / "latin.csv"
        path.write_bytes(b"Name,Value\nGr\xfcn,42\n")
        result = inspect_source_file_snippet(str(path))
        assert result.success
        assert result.encoding in ("latin-1", "cp1252", "utf-8-sig", "utf-8")


# ── Tool definitions ─────────────────────────────────────────────────


class TestDataInspectionToolDefs:
    def test_two_tools_defined(self):
        assert len(DATA_INSPECTION_TOOL_DEFINITIONS) == 2
        names = {t["name"] for t in DATA_INSPECTION_TOOL_DEFINITIONS}
        assert names == {"inspect_signal_snippet", "inspect_source_file_snippet"}

    def test_schemas_valid(self):
        for tool in DATA_INSPECTION_TOOL_DEFINITIONS:
            assert "name" in tool
            assert "description" in tool
            schema = tool["input_schema"]
            assert schema["type"] == "object"
            assert "properties" in schema
            assert "required" in schema


# ── Validation ───────────────────────────────────────────────────────


class TestDataInspectionValidation:
    def test_inspect_signal_succeeds(self):
        result = ActionResult(success=True, action="inspect_signal_snippet")
        verdict = validate_action_result(
            "inspect_signal_snippet", result, {}, {},
        )
        assert verdict.status == "success"

    def test_inspect_file_succeeds(self):
        result = ActionResult(success=True, action="inspect_source_file_snippet")
        verdict = validate_action_result(
            "inspect_source_file_snippet", result, {}, {},
        )
        assert verdict.status == "success"

    def test_failed_inspection_returns_soft_fail(self):
        """Failed inspections are recoverable — hard_fail=False."""
        result = ActionResult(
            success=False, action="inspect_signal_snippet", error="No session",
        )
        verdict = validate_action_result(
            "inspect_signal_snippet", result, {}, {},
        )
        assert verdict.status == "failed"
        assert verdict.hard_fail is False  # recoverable


# ── NaN handling ─────────────────────────────────────────────────────


class TestSnippetNaNHandling:
    def test_nan_values_serialized_as_none(self):
        sig = _make_signal("SBP", n=50)
        sig.y_original[3] = np.nan
        sig.y_cleaned[3] = np.nan
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(state, signal_name="SBP", count=10)
        assert result.success
        row = result.rows[3]
        orig_idx = result.columns.index("y_original")
        clean_idx = result.columns.index("y_cleaned")
        assert row[orig_idx] is None
        assert row[clean_idx] is None
        # Verify JSON-serializable
        json.dumps({"rows": result.rows})


# ── Edge cases identified in audit ───────────────────────────────────


class TestEdgeCases:
    def test_zero_length_signal(self):
        sig = _make_signal("SBP", n=0)
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(state, signal_name="SBP")
        assert result.success
        assert result.total_points == 0
        assert result.rows == []
        assert "empty" in result.summary

    def test_y_cleaned_is_none(self):
        sig = _make_signal("SBP", n=50)
        sig.y_cleaned = None
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", count=5, include_cleaned=True,
        )
        assert result.success
        assert "y_cleaned" not in result.columns

    def test_outlier_flags_is_none(self):
        sig = _make_signal("SBP", n=50)
        sig.outlier_flags = None
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", count=5, include_flags=True,
        )
        assert result.success
        assert "outlier" not in result.columns

    def test_metadata_is_none(self):
        sig = _make_signal("SBP", n=50)
        sig.metadata = None
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(state, signal_name="SBP", count=5)
        assert result.success
        assert result.unit == ""

    def test_y_cleaned_length_mismatch(self):
        sig = _make_signal("SBP", n=100)
        sig.y_cleaned = np.array([1.0, 2.0, 3.0])  # much shorter
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(
            state, signal_name="SBP", count=10, include_cleaned=True,
        )
        assert result.success
        # y_cleaned should be excluded due to length mismatch
        assert "y_cleaned" not in result.columns

    def test_nan_in_time_axis(self):
        sig = _make_signal("SBP", n=50)
        sig.x_time_sec[5] = np.nan
        state = _make_app_state({"SBP": sig})
        result = inspect_signal_snippet(state, signal_name="SBP", count=10)
        assert result.success
        row = result.rows[5]
        assert row[1] is None  # time_sec should be None for NaN
        # Must be JSON-serializable
        json.dumps({"rows": result.rows})

    def test_zero_length_raw_signal(self):
        raw = _make_raw_signal("ECG", n=0, fs=1000)
        raw.get_time_sec = lambda start=0, stop=None: np.array([])
        state = _make_app_state(raw_signals={"adi:ECG": raw})
        result = inspect_signal_snippet(state, signal_name="adi:ECG")
        assert result.success
        assert result.total_points == 0
        assert "empty" in result.summary

    def test_binary_file_detected(self, tmp_path):
        path = tmp_path / "data.mat"
        path.write_bytes(b"MATLAB\x00\x00" + b"\x00" * 100)
        result = inspect_source_file_snippet(str(path))
        assert not result.success
        assert "binary" in result.error.lower()

    def test_offset_beyond_file_length(self, tmp_path):
        path = tmp_path / "short.csv"
        path.write_text("a,b\n1,2\n3,4\n")
        result = inspect_source_file_snippet(str(path), offset_line=9999)
        assert result.success
        assert result.total_lines_read == 0

    def test_file_single_long_line(self, tmp_path):
        path = tmp_path / "oneline.csv"
        path.write_text("a" * 5000 + ",b" * 100)
        result = inspect_source_file_snippet(str(path), max_lines=10)
        assert result.success
        assert result.total_lines_read >= 1

    def test_header_detection_skipped_at_offset(self, tmp_path):
        path = tmp_path / "data.csv"
        path.write_text("Name,Value\n1,2\n3,4\n")
        result = inspect_source_file_snippet(str(path), offset_line=1)
        assert result.success
        # Header detection should be skipped when reading from offset > 0
        assert result.has_header is False

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("")
        result = inspect_source_file_snippet(str(path))
        assert result.total_lines_read == 0

    def test_failed_inspection_not_hard_fail(self):
        """Failed inspections should not terminate the autonomy run."""
        result = ActionResult(
            success=False, action="inspect_signal_snippet",
            error="Signal not found",
        )
        verdict = validate_action_result(
            "inspect_signal_snippet", result, {}, {},
        )
        assert verdict.status == "failed"
        assert verdict.hard_fail is False  # recoverable!

    def test_failed_file_inspection_not_hard_fail(self):
        result = ActionResult(
            success=False, action="inspect_source_file_snippet",
            error="File not found",
        )
        verdict = validate_action_result(
            "inspect_source_file_snippet", result, {}, {},
        )
        assert verdict.status == "failed"
        assert verdict.hard_fail is False
