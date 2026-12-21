"""
AI Chat Tools — tool definitions and executors for guided actions.

Defines the tools the AI can propose, validates parameters, and executes
approved actions against the app state. No Qt imports.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
import logging
import math
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

from nova_services.diagnostic_recorder import diag


def _format_exception_message(exc: Exception) -> str:
    """Return a concise exception string for user-facing error messages."""
    detail = str(exc).strip()
    if detail:
        return f"{type(exc).__name__}: {detail}"
    return type(exc).__name__


def _private_tool_input_summary(tool_input: Any) -> dict[str, Any]:
    mapping = tool_input if isinstance(tool_input, dict) else {}
    try:
        encoded = json.dumps(
            mapping,
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        ).encode("utf-8", "replace")
    except (TypeError, ValueError):
        encoded = type(tool_input).__name__.encode("ascii", "replace")
    return {
        "keys": sorted(str(key) for key in mapping),
        "encoded_length": len(encoded),
        "sha256_12": hashlib.sha256(encoded).hexdigest()[:12],
    }


def _private_error_summary(value: Any) -> dict[str, Any]:
    text = str(value or "")
    encoded = text.encode("utf-8", "replace")
    return {
        "error_class": type(value).__name__ if isinstance(value, Exception) else None,
        "length": len(text),
        "sha256_12": hashlib.sha256(encoded).hexdigest()[:12],
    }


# ── Tool definitions (Anthropic schema format) ──────────────────────

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "set_detection_threshold",
        "description": (
            "Change the detection threshold for a signal's profile. "
            "Higher values are more lenient (fewer outliers flagged). "
            "Lower values are stricter (more outliers flagged). "
            "The threshold is relative to MAD-scaled deviations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Signal alias (e.g. sbp, dbp, hr, ibi)",
                },
                "value": {
                    "type": "number",
                    "description": "New threshold value (0.1–100.0)",
                },
            },
            "required": ["signal", "value"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "detection",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_detection_method",
        "description": (
            "Change the detection method for a signal's profile. "
            "Options: mad (default, robust), hampel (like MAD with "
            "zero-MAD safety), zscore, boxplot, nk2_sd, nk2_rr_fix."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Signal alias",
                },
                "method": {
                    "type": "string",
                    "enum": ["mad", "hampel", "zscore", "boxplot", "nk2_sd", "nk2_rr_fix"],
                    "description": "Detection method",
                },
            },
            "required": ["signal", "method"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "detection",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_detection_window",
        "description": (
            "Change the detection window size for a signal's profile. "
            "Larger windows are more stable but less responsive to local "
            "changes. Typical values: 50–200 samples."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Signal alias",
                },
                "value": {
                    "type": "integer",
                    "description": "Window size (3–9999)",
                },
            },
            "required": ["signal", "value"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "detection",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_interpolation_method",
        "description": (
            "Change how gaps are filled after outlier removal. "
            "Options: none (leave gaps), linear, pchip (monotone "
            "cubic, recommended), cubic, monotone_cubic, quadratic."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Signal alias",
                },
                "method": {
                    "type": "string",
                    "enum": ["none", "linear", "pchip", "cubic",
                             "monotone_cubic", "quadratic"],
                    "description": "Interpolation method",
                },
            },
            "required": ["signal", "method"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "detection",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_tier1_ecg_method",
        "description": (
            "Change the Tier 1 ECG peak detector. Optionally target one raw "
            "channel via signal_id; otherwise updates the ECG default for the "
            "current recording."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_id": {
                    "type": "string",
                    "description": "Optional raw ECG signal_id",
                },
                "method": {
                    "type": "string",
                    "enum": [
                        "neurokit",
                        "pantompkins1985",
                        "hamilton2002",
                        "engzeemod2012",
                        "elgendi2010",
                        "kalidas2017",
                    ],
                    "description": "Tier 1 ECG peak detection method",
                },
            },
            "required": ["method"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "tier1",
            "required_stage": "PREPROCESS",
        },
    },
    # Upper bounds serve as implicit Nyquist guards for typical sampling rates
    {
        "name": "set_tier1_ecg_bandpass",
        "description": (
            "Change the Tier 1 ECG bandpass. Optionally target one raw ECG "
            "channel via signal_id; otherwise updates the ECG default."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_id": {
                    "type": "string",
                    "description": "Optional raw ECG signal_id",
                },
                "low_hz": {
                    "type": "number",
                    "description": "Low cutoff in Hz",
                },
                "high_hz": {
                    "type": "number",
                    "description": "High cutoff in Hz",
                },
            },
            "required": ["low_hz", "high_hz"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "tier1",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_tier1_resp_bandpass",
        "description": (
            "Change the Tier 1 respiratory bandpass. Optionally target one raw "
            "respiratory channel via signal_id; otherwise updates the respiratory default."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_id": {
                    "type": "string",
                    "description": "Optional raw respiratory signal_id",
                },
                "low_hz": {
                    "type": "number",
                    "description": "Low cutoff in Hz",
                },
                "high_hz": {
                    "type": "number",
                    "description": "High cutoff in Hz",
                },
            },
            "required": ["low_hz", "high_hz"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "tier1",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_tier1_ppg_bandpass",
        "description": (
            "Change the Tier 1 PPG bandpass. Optionally target one raw PPG "
            "channel via signal_id; otherwise updates the PPG default."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_id": {
                    "type": "string",
                    "description": "Optional raw PPG signal_id",
                },
                "low_hz": {
                    "type": "number",
                    "description": "Low cutoff in Hz",
                },
                "high_hz": {
                    "type": "number",
                    "description": "High cutoff in Hz",
                },
            },
            "required": ["low_hz", "high_hz"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "tier1",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "rerun_tier1",
        "description": (
            "Re-run Tier 1 raw signal processing. Optionally target one raw "
            "channel via signal_id; otherwise re-runs all current raw channels."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal_id": {
                    "type": "string",
                    "description": "Optional raw signal_id to rerun selectively",
                },
            },
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "tier1",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "set_signal_review",
        "description": (
            "Set the review status for a signal. 'approved' means "
            "the signal's data quality is acceptable. 'rejected' means "
            "it should be excluded from export. 'pending' resets it. "
            "When analysis segments exist, this also applies the same "
            "decision across all current segments for that signal."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Signal alias",
                },
                "status": {
                    "type": "string",
                    "enum": ["approved", "rejected", "pending"],
                    "description": "Review status",
                },
            },
            "required": ["signal", "status"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "REVIEW",
        },
    },
    {
        "name": "set_segment_signal_review",
        "description": (
            "Set the review status for one signal within one analysis "
            "segment. Use 'rejected' or 'not_applicable' when that signal "
            "should be withheld only for that segment; other segments for "
            "the same signal remain exportable."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "segment_id": {
                    "type": "string",
                    "description": "Stable segment ID from the current segment definitions",
                },
                "signal": {
                    "type": "string",
                    "description": "Exact signal name or alias",
                },
                "status": {
                    "type": "string",
                    "enum": ["approved", "rejected", "pending", "not_applicable"],
                    "description": "Review status for this signal in this segment",
                },
                "recording_id": {
                    "type": "string",
                    "description": "Optional recording ID; defaults to the active recording",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional reviewer rationale",
                },
            },
            "required": ["segment_id", "signal", "status"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "REVIEW",
        },
    },
    {
        "name": "set_segment_signal_review_bulk",
        "description": (
            "Set the segment-scoped review status for one signal across all "
            "current analysis segments, or across the provided segment_ids. "
            "Use this when the same signal decision applies to several "
            "segments without changing unrelated signals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "signal": {
                    "type": "string",
                    "description": "Exact signal name or alias",
                },
                "status": {
                    "type": "string",
                    "enum": ["approved", "rejected", "pending", "not_applicable"],
                    "description": "Review status for this signal in the target segments",
                },
                "segment_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional stable segment IDs; omitted means all current segments",
                },
                "recording_id": {
                    "type": "string",
                    "description": "Optional recording ID; defaults to the active recording",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional reviewer rationale",
                },
            },
            "required": ["signal", "status"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "REVIEW",
        },
    },
    {
        "name": "set_user_exclusion_region",
        "description": (
            "Add a cross-signal user exclusion region inside the active "
            "recording. Use this only for a time range that should be "
            "withheld from all selected signals' segment metrics, such as a "
            "movement/cough/calibration disturbance inside an analysis segment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start_sec": {
                    "type": "number",
                    "description": "Start time in seconds, inclusive",
                },
                "stop_sec": {
                    "type": "number",
                    "description": "Stop time in seconds, exclusive",
                },
                "recording_id": {
                    "type": "string",
                    "description": "Optional recording ID; defaults to the active recording",
                },
                "reason": {
                    "type": "string",
                    "description": "Optional researcher rationale",
                },
            },
            "required": ["start_sec", "stop_sec"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "segments",
            "required_stage": "REVIEW",
        },
    },
    {
        "name": "set_recording_review",
        "description": (
            "Set the review status for a recording."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recording_id": {
                    "type": "string",
                    "description": "Recording ID (e.g. rec_0001)",
                },
                "status": {
                    "type": "string",
                    "enum": ["approved", "rejected", "pending"],
                    "description": "Review status",
                },
            },
            "required": ["recording_id", "status"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "REVIEW",
        },
    },
    {
        "name": "add_segment",
        "description": (
            "Add a new segment definition. Segments are named time "
            "windows used for statistical analysis (e.g. baseline, "
            "tilt, recovery). Segment changes require QC/segment results "
            "to be refreshed before export."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Segment name (e.g. 'baseline', 'tilt')",
                },
                "start_sec": {
                    "type": "number",
                    "description": "Start time in seconds",
                },
                "stop_sec": {
                    "type": "number",
                    "description": "Stop time in seconds (exclusive)",
                },
                "notes": {
                    "type": "string",
                    "description": "Optional researcher note for the segment",
                },
            },
            "required": ["name", "start_sec", "stop_sec"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "remove_segment",
        "description": (
            "Remove a segment definition by name. Segment changes require "
            "QC/segment results to be refreshed before export."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Name of the segment to remove",
                },
            },
            "required": ["name"],
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "run_detection",
        "description": (
            "Trigger outlier detection (equivalent to pressing F5). "
            "This runs detection on all selected signals using their "
            "assigned profiles. It runs in the background."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "qc",
            "required_stage": "PREPROCESS",
        },
    },
    {
        "name": "run_qc",
        "description": (
            "Trigger the QC pipeline (equivalent to pressing F6). "
            "This computes retained no-beat, physiologic-range, and rhythm "
            "QC evidence for the current recording. When segments exist, "
            "the same masks are summarized inside those segment intervals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "QC",
        },
    },
    {
        "name": "compute_segments",
        "description": (
            "Refresh segment statistics (equivalent to pressing F7). "
            "This calculates per-segment statistics for all defined "
            "segments for pre-export inspection; preview/export can also "
            "refresh missing or stale results when inputs are current."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
        "meta": {
            "confirmation_required": True,
            "invalidation_scope": "none",
            "required_stage": "REVIEW",
        },
    },
]


# Reason the last description overlay was refused, so the chat UI can tell the
# user their accepted revisions are not active instead of silently reverting.
_LAST_OVERRIDE_REJECTION: str | None = None


def get_provider_tool_definitions() -> List[Dict[str, Any]]:
    """Return copied chat tools with accepted description overlays applied."""
    global _LAST_OVERRIDE_REJECTION
    from nova_services.ai_tool_overrides import (
        ToolOverrideError,
        apply_tool_description_overrides,
    )

    try:
        definitions = apply_tool_description_overrides(
            TOOL_DEFINITIONS,
            tool_scope="chat",
        )
    except ToolOverrideError as exc:
        diag.event(
            "ai.tool_description_override.rejected",
            {"scope": "chat", "error": str(exc)[:300]},
            level="warn",
        )
        _LAST_OVERRIDE_REJECTION = str(exc)
        return copy.deepcopy(TOOL_DEFINITIONS)
    _LAST_OVERRIDE_REJECTION = None
    return definitions


def consume_tool_override_rejection() -> str | None:
    """Return and clear the last rejected description-overlay reason."""
    global _LAST_OVERRIDE_REJECTION
    reason, _LAST_OVERRIDE_REJECTION = _LAST_OVERRIDE_REJECTION, None
    return reason


def get_tool_meta(tool_name: str) -> Dict[str, Any]:
    """Return the ``meta`` dict for a tool, or empty dict if not found."""
    for tool_def in TOOL_DEFINITIONS:
        if tool_def.get("name") == tool_name:
            return dict(tool_def.get("meta", {}))
    return {}


# ── Tool execution ──────────────────────────────────────────────────

class ToolExecutionResult:
    """Result of executing a tool action."""

    def __init__(
        self,
        success: bool,
        message: str,
        before: str = "",
        after: str = "",
        *,
        destructive: bool = False,
        triggers_worker: bool = False,
    ) -> None:
        self.success = success
        self.message = message
        self.before = before
        self.after = after
        self.destructive = destructive
        self.triggers_worker = triggers_worker


def validate_tool_input(
    tool_name: str,
    tool_input: Dict[str, Any],
) -> str | None:
    """Return an error string when *tool_input* is invalid for *tool_name*."""
    tool_def = next(
        (
            tool
            for tool in TOOL_DEFINITIONS
            if tool.get("name") == tool_name
        ),
        None,
    )
    if tool_def is None:
        return f"unknown tool '{tool_name}'"
    if not isinstance(tool_input, dict):
        return "arguments must be an object"

    from nova_services.json_schema_validation import validate_json_value

    schema = tool_def.get("input_schema", {})
    schema_error = validate_json_value(tool_input, schema, path="")
    if schema_error:
        return schema_error

    try:
        if tool_name == "set_detection_threshold":
            value = float(tool_input["value"])
            if value < 0.1 or value > 100.0:
                return "'value' must be between 0.1 and 100.0"
        elif tool_name == "set_detection_window":
            value = int(tool_input["value"])
            if value < 3 or value > 9999:
                return "'value' must be between 3 and 9999"
        elif tool_name == "set_tier1_ecg_bandpass":
            low = float(tool_input["low_hz"])
            high = float(tool_input["high_hz"])
            if low <= 0.0 or high <= low or high > 100.0:
                return "'low_hz'/'high_hz' must satisfy 0 < low_hz < high_hz <= 100.0"
        elif tool_name == "set_tier1_resp_bandpass":
            low = float(tool_input["low_hz"])
            high = float(tool_input["high_hz"])
            if low <= 0.0 or high <= low or high > 10.0:
                return "'low_hz'/'high_hz' must satisfy 0 < low_hz < high_hz <= 10.0"
        elif tool_name == "set_tier1_ppg_bandpass":
            low = float(tool_input["low_hz"])
            high = float(tool_input["high_hz"])
            if low <= 0.0 or high <= low or high > 20.0:
                return "'low_hz'/'high_hz' must satisfy 0 < low_hz < high_hz <= 20.0"
        elif tool_name == "add_segment":
            start = float(tool_input["start_sec"])
            stop = float(tool_input["stop_sec"])
            if start < 0:
                return "'start_sec' must be non-negative"
            if stop <= start:
                return "'stop_sec' must be greater than 'start_sec'"
            if stop - start < 1.0:
                return "Segment duration must be at least 1.0 second"
    except (OverflowError, ValueError, TypeError) as exc:
        return f"Invalid numeric parameter: {exc}"

    return None


def _recording_duration_sec(app_state: Any) -> float | None:
    """Return the recording duration in seconds, or None if unknown.

    Used to validate segment bounds so an LLM cannot add segments that
    extend past the end of the recording (which produces silent
    miscalculation downstream).  Returns None if no session is loaded
    or no signal carries ``x_time_sec`` — the caller should skip the
    bounds check rather than reject.
    """
    if app_state is None:
        return None
    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return None
    signals = getattr(session, "signals", None)
    if not signals:
        return None

    import math
    max_duration = 0.0
    for sig in signals.values():
        x = getattr(sig, "x_time_sec", None)
        if x is None:
            continue
        try:
            if len(x) == 0:
                continue
            dur = float(x[-1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(dur) and dur > max_duration:
            max_duration = dur
    return max_duration if max_duration > 0 else None


def _known_signal_names(app_state: Any) -> tuple[set[str], str | None]:
    known: set[str] = set()
    if app_state is None:
        return known, "no app state is available"

    try:
        all_study_signals = getattr(app_state, "all_study_signals", None)
    except (AttributeError, TypeError) as exc:
        return set(), (
            "study signal inventory could not be read "
            f"({_format_exception_message(exc)})"
        )
    if all_study_signals is not None and not isinstance(
        all_study_signals, (list, tuple, set),
    ):
        return set(), "study signal inventory is invalid"
    if isinstance(all_study_signals, (list, tuple, set)):
        known.update(
            str(item) for item in all_study_signals
            if isinstance(item, str) and item
        )
    if known:
        return known, None

    try:
        native_session_signals = getattr(app_state, "native_session_signals", None)
        if native_session_signals is not None and hasattr(native_session_signals, "signals"):
            signals = getattr(native_session_signals, "signals")
            if signals is not None and not isinstance(signals, dict):
                return set(), "current session signal inventory is invalid"
            if isinstance(signals, dict):
                known.update(
                    str(name) for name in signals.keys()
                    if isinstance(name, str) and name
                )
    except (AttributeError, TypeError) as exc:
        return set(), (
            "current session signal inventory could not be read "
            f"({_format_exception_message(exc)})"
        )
    if known:
        return known, None

    try:
        selected_signals = getattr(app_state, "selected_signals", None)
    except (AttributeError, TypeError) as exc:
        return set(), (
            "selected signal scope could not be read "
            f"({_format_exception_message(exc)})"
        )
    if selected_signals is not None and not isinstance(
        selected_signals, (list, tuple, set),
    ):
        return set(), "selected signal scope is invalid"
    if isinstance(selected_signals, (list, tuple, set)):
        known.update(
            str(item) for item in selected_signals
            if isinstance(item, str) and item
        )

    if known:
        return known, None
    return set(), "no loaded study signal inventory is available"


def _known_raw_signal_ids(app_state: Any) -> tuple[set[str], str | None]:
    known: set[str] = set()
    if app_state is None:
        return known, "no app state is available"
    try:
        native_session_signals = getattr(app_state, "native_session_signals", None)
    except (AttributeError, TypeError) as exc:
        return set(), (
            "current raw signal inventory could not be read "
            f"({_format_exception_message(exc)})"
        )
    if native_session_signals is None:
        return set(), "no active session is loaded"
    try:
        raw_signals = getattr(native_session_signals, "raw_signals", None)
    except (AttributeError, TypeError) as exc:
        return set(), (
            "current raw signal inventory could not be read "
            f"({_format_exception_message(exc)})"
        )
    if raw_signals is None:
        return set(), "current raw signal inventory is unavailable"
    if not isinstance(raw_signals, dict):
        return set(), "current raw signal inventory is invalid"
    known.update(
        str(name) for name in raw_signals.keys()
        if isinstance(name, str) and name
    )
    if known:
        return known, None
    return set(), "no raw signals are loaded"


def _known_recording_ids(
    app_state: Any, main_window: Any = None,
) -> tuple[set[str], str | None]:
    known: set[str] = set()
    if main_window is not None:
        try:
            study = getattr(main_window, "_study", None)
        except (AttributeError, TypeError) as exc:
            return set(), (
                "study recording inventory could not be read "
                f"({_format_exception_message(exc)})"
            )
    else:
        study = None
    if study is not None and hasattr(study, "participants"):
        try:
            from nova_services.study_model import is_unfilled_builder_slot

            participants = getattr(study, "participants", {})
            if not isinstance(participants, dict):
                return set(), "study recording inventory is invalid"
            for participant in participants.values():
                sessions = getattr(participant, "sessions", {})
                if not isinstance(sessions, dict):
                    return set(), "study session inventory is invalid"
                for session in sessions.values():
                    recordings = getattr(session, "recordings", [])
                    if not isinstance(recordings, list):
                        return set(), "study recording list is invalid"
                    for recording in recordings:
                        rec_id = getattr(recording, "id", "")
                        if is_unfilled_builder_slot(study, recording):
                            continue
                        if isinstance(rec_id, str) and rec_id:
                            known.add(rec_id)
        except (AttributeError, TypeError) as exc:
            return set(), (
                "study recording inventory could not be read "
                f"({_format_exception_message(exc)})"
            )
        if known:
            return known, None
        return set(), "the loaded study contains no recordings"

    if app_state is not None:
        try:
            active_recording = getattr(app_state, "active_recording", "")
        except (AttributeError, TypeError) as exc:
            return set(), (
                "active recording could not be read "
                f"({_format_exception_message(exc)})"
            )
        if isinstance(active_recording, str) and active_recording:
            known.add(active_recording)
    if known:
        return known, None
    return set(), "no active study or recording inventory is loaded"


def _known_segment_ids(app_state: Any) -> tuple[set[str], str | None]:
    known: set[str] = set()
    if app_state is None:
        return known, "no app state is available"
    try:
        segment_defs = getattr(app_state, "segment_defs", None)
    except (AttributeError, TypeError) as exc:
        return set(), (
            "segment definitions could not be read "
            f"({_format_exception_message(exc)})"
        )
    if segment_defs is None:
        return set(), "segment definitions are unavailable"
    if not isinstance(segment_defs, (list, tuple)):
        return set(), "segment definitions are invalid"
    for seg in segment_defs:
        seg_id = getattr(seg, "id", None)
        if not seg_id and isinstance(seg, dict):
            seg_id = seg.get("id") or seg.get("segment_id")
        if isinstance(seg_id, str) and seg_id.strip():
            known.add(seg_id.strip())
    if known:
        return known, None
    return set(), "no segment definitions are available"


def validate_tool_target(
    tool_name: str,
    tool_input: Dict[str, Any],
    app_state: Any,
    main_window: Any = None,
) -> str | None:
    """Return an error string when a tool references unknown study objects."""
    if tool_name in {
        "set_detection_threshold",
        "set_detection_method",
        "set_detection_window",
        "set_interpolation_method",
        "set_signal_review",
        "set_segment_signal_review",
        "set_segment_signal_review_bulk",
    }:
        signal = tool_input.get("signal", "")
        known_signals, inventory_error = _known_signal_names(app_state)
        if inventory_error is not None:
            return f"cannot validate signal '{signal}': {inventory_error}"
        if signal not in known_signals:
            return f"unknown signal '{signal}'"

    if tool_name == "set_segment_signal_review":
        segment_id = tool_input.get("segment_id", "")
        known_segments, inventory_error = _known_segment_ids(app_state)
        if inventory_error is not None:
            return (
                f"cannot validate segment_id '{segment_id}': "
                f"{inventory_error}"
            )
        if segment_id not in known_segments:
            return f"unknown segment_id '{segment_id}'"
        recording_id = str(tool_input.get("recording_id", "") or "").strip()
        if recording_id:
            known_recordings, recording_error = _known_recording_ids(
                app_state, main_window,
            )
            if recording_error is not None:
                return (
                    f"cannot validate recording_id '{recording_id}': "
                    f"{recording_error}"
                )
            if recording_id not in known_recordings:
                return f"unknown recording_id '{recording_id}'"

    if tool_name == "set_segment_signal_review_bulk":
        known_segments, inventory_error = _known_segment_ids(app_state)
        segment_ids = tool_input.get("segment_ids")
        if segment_ids:
            if inventory_error is not None:
                return (
                    "cannot validate segment_ids: "
                    f"{inventory_error}"
                )
            unknown = [
                str(segment_id)
                for segment_id in segment_ids
                if str(segment_id) not in known_segments
            ]
            if unknown:
                return f"unknown segment_id '{unknown[0]}'"
        elif inventory_error is not None:
            return f"cannot validate segment_ids: {inventory_error}"
        recording_id = str(tool_input.get("recording_id", "") or "").strip()
        if recording_id:
            known_recordings, recording_error = _known_recording_ids(
                app_state, main_window,
            )
            if recording_error is not None:
                return (
                    f"cannot validate recording_id '{recording_id}': "
                    f"{recording_error}"
                )
            if recording_id not in known_recordings:
                return f"unknown recording_id '{recording_id}'"

    if tool_name == "set_user_exclusion_region":
        recording_id = str(tool_input.get("recording_id", "") or "").strip()
        if recording_id:
            known_recordings, recording_error = _known_recording_ids(
                app_state, main_window,
            )
            if recording_error is not None:
                return (
                    f"cannot validate recording_id '{recording_id}': "
                    f"{recording_error}"
                )
            if recording_id not in known_recordings:
                return f"unknown recording_id '{recording_id}'"

    if tool_name == "set_recording_review":
        recording_id = tool_input.get("recording_id", "")
        known_recordings, inventory_error = _known_recording_ids(
            app_state, main_window,
        )
        if inventory_error is not None:
            return (
                f"cannot validate recording_id '{recording_id}': "
                f"{inventory_error}"
            )
        if recording_id not in known_recordings:
            return f"unknown recording_id '{recording_id}'"

    if tool_name in {
        "set_tier1_ecg_method",
        "set_tier1_ecg_bandpass",
        "set_tier1_resp_bandpass",
        "set_tier1_ppg_bandpass",
        "rerun_tier1",
    }:
        signal_id = tool_input.get("signal_id", "")
        if signal_id:
            known_raw_signals, inventory_error = _known_raw_signal_ids(app_state)
            if inventory_error is not None:
                return (
                    f"cannot validate signal_id '{signal_id}': "
                    f"{inventory_error}"
                )
            if signal_id not in known_raw_signals:
                return f"unknown signal_id '{signal_id}'"

    return None


def describe_tool_action(
    tool_name: str,
    tool_input: Dict[str, Any],
    app_state: Any,
) -> str:
    """Build a human-readable description of what a tool action will do.

    Includes before/after values when applicable.
    """
    if tool_name == "set_detection_threshold":
        signal = tool_input.get("signal", "?")
        value = tool_input.get("value", "?")
        current = _get_current_setting(app_state, signal, "threshold")
        return f"Set detection threshold for {signal}: {current} → {value}"

    elif tool_name == "set_detection_method":
        signal = tool_input.get("signal", "?")
        method = tool_input.get("method", "?")
        current = _get_current_setting(app_state, signal, "method")
        return f"Set detection method for {signal}: {current} → {method}"

    elif tool_name == "set_detection_window":
        signal = tool_input.get("signal", "?")
        value = tool_input.get("value", "?")
        current = _get_current_setting(app_state, signal, "window")
        return f"Set detection window for {signal}: {current} → {value}"

    elif tool_name == "set_interpolation_method":
        signal = tool_input.get("signal", "?")
        method = tool_input.get("method", "?")
        current = _get_current_setting(app_state, signal, "interpolation")
        return f"Set interpolation for {signal}: {current} → {method}"

    elif tool_name == "set_tier1_ecg_method":
        signal_id = tool_input.get("signal_id", "")
        method = tool_input.get("method", "?")
        current = _get_current_tier1_value(
            app_state, "ecg", "peak_method", signal_id=signal_id,
        )
        target = _describe_tier1_target(signal_id, "ECG")
        return f"Set Tier 1 ECG method for {target}: {current} → {method}"

    elif tool_name == "set_tier1_ecg_bandpass":
        signal_id = tool_input.get("signal_id", "")
        low = tool_input.get("low_hz", "?")
        high = tool_input.get("high_hz", "?")
        before = _describe_tier1_bandpass(app_state, "ecg", signal_id=signal_id)
        target = _describe_tier1_target(signal_id, "ECG")
        return f"Set Tier 1 ECG bandpass for {target}: {before} → [{low}, {high}] Hz"

    elif tool_name == "set_tier1_resp_bandpass":
        signal_id = tool_input.get("signal_id", "")
        low = tool_input.get("low_hz", "?")
        high = tool_input.get("high_hz", "?")
        before = _describe_tier1_bandpass(app_state, "resp", signal_id=signal_id)
        target = _describe_tier1_target(signal_id, "respiratory")
        return f"Set Tier 1 respiratory bandpass for {target}: {before} → [{low}, {high}] Hz"

    elif tool_name == "set_tier1_ppg_bandpass":
        signal_id = tool_input.get("signal_id", "")
        low = tool_input.get("low_hz", "?")
        high = tool_input.get("high_hz", "?")
        before = _describe_tier1_bandpass(app_state, "ppg", signal_id=signal_id)
        target = _describe_tier1_target(signal_id, "PPG")
        return f"Set Tier 1 PPG bandpass for {target}: {before} → [{low}, {high}] Hz"

    elif tool_name == "rerun_tier1":
        signal_id = tool_input.get("signal_id", "")
        if signal_id:
            return f"Re-run Tier 1 for {signal_id}"
        return "Re-run Tier 1 for all current raw channels"

    elif tool_name == "set_signal_review":
        signal = tool_input.get("signal", "?")
        status = tool_input.get("status", "?")
        try:
            current = app_state.signal_review.get(signal, "pending")
        except (KeyError, AttributeError, TypeError):
            logger.warning("Cannot read signal_review for requested signal")
            current = "?"
        return f"Set {signal} review: {current} → {status}"

    elif tool_name == "set_segment_signal_review":
        segment_id = tool_input.get("segment_id", "?")
        signal = tool_input.get("signal", "?")
        status = tool_input.get("status", "?")
        recording_id = str(tool_input.get("recording_id", "") or "").strip()
        try:
            status_getter = getattr(
                app_state, "effective_segment_signal_review_status", None,
            )
            if callable(status_getter):
                current = status_getter(
                    recording_id or getattr(app_state, "active_recording", ""),
                    segment_id,
                    signal,
                )
            else:
                current = "pending"
        except (KeyError, AttributeError, TypeError):
            logger.warning("Cannot read requested segment_signal_review")
            current = "?"
        return (
            f"Set {signal} review in segment {segment_id}: "
            f"{current} -> {status}"
        )

    elif tool_name == "set_segment_signal_review_bulk":
        signal = tool_input.get("signal", "?")
        status = tool_input.get("status", "?")
        segment_ids = tool_input.get("segment_ids")
        if segment_ids:
            target = f"{len(segment_ids)} selected segment(s)"
        else:
            target = "all current segments"
        return f"Set {signal} review in {target}: -> {status}"

    elif tool_name == "set_user_exclusion_region":
        start_sec = tool_input.get("start_sec", "?")
        stop_sec = tool_input.get("stop_sec", "?")
        return (
            "Add cross-signal user exclusion region: "
            f"{start_sec} -> {stop_sec} s"
        )

    elif tool_name == "set_recording_review":
        rec_id = tool_input.get("recording_id", "?")
        status = tool_input.get("status", "?")
        try:
            current = app_state.recording_review.get(rec_id, "pending")
        except (KeyError, AttributeError, TypeError):
            logger.warning("Cannot read requested recording_review")
            current = "?"
        return f"Set recording {rec_id} review: {current} → {status}"

    elif tool_name == "add_segment":
        name = tool_input.get("name", "?")
        start = tool_input.get("start_sec", "?")
        stop = tool_input.get("stop_sec", "?")
        return f"Add segment '{name}': {start}s – {stop}s"

    elif tool_name == "remove_segment":
        name = tool_input.get("name", "?")
        return f"Remove segment '{name}'"

    elif tool_name == "run_detection":
        return "Run outlier detection (F5)"

    elif tool_name == "run_qc":
        return "Run QC pipeline (F6)"

    elif tool_name == "compute_segments":
        return "Refresh segment statistics (F7)"

    return f"Unknown action: {tool_name}"


def is_destructive(tool_name: str) -> bool:
    """Return True if the tool action is destructive (requires warning)."""
    return tool_name in {
        "remove_segment",
        "run_detection",
        "run_qc",
        "compute_segments",
        "rerun_tier1",
    }


def _worker_not_started_result(
    main_window: Any,
    before_worker: Any,
    *,
    tool_name: str,
    message: str,
) -> ToolExecutionResult | None:
    """Return a failure result when a triggered worker never launched.

    The main-window entry points return without creating a worker on several
    guard paths (invalid settings, missing prerequisites, a previous worker
    still cancelling).  Reporting "started" in those cases would feed the
    model and the user evidence of a pipeline stage that never ran.
    """
    after_worker = getattr(main_window, "_active_worker", None)
    if after_worker is not None and after_worker is not before_worker:
        return None
    diag.event("ai.tool.execution", {
        "tool_name": tool_name,
        "success": False,
        "error_summary": "worker_not_started",
    }, level="warn")
    return ToolExecutionResult(False, message)


def _pending_segment_compute_block_message(main_window: Any) -> str | None:
    """Return the visible-app truthfulness block for segment computation."""
    builder = getattr(
        main_window,
        "_build_pending_segment_compute_block_message",
        None,
    )
    if not callable(builder):
        return None
    try:
        message = builder()
    except Exception:
        logger.debug(
            "Could not read pending preview state for AI segment compute",
            exc_info=True,
        )
        return None
    return str(message) if message else None


def _pending_tier1_apply_block_message(
    main_window: Any,
    *,
    action_label: str,
) -> str | None:
    """Return a block when Tier 1 panel changes are preview-only."""
    panel = getattr(main_window, "_tier1_panel", None)
    has_pending = getattr(panel, "has_pending_analysis_apply", None)
    if not callable(has_pending) or not bool(has_pending()):
        return None

    remaining_sec = None
    remaining_fn = getattr(panel, "pending_analysis_apply_remaining_sec", None)
    if callable(remaining_fn):
        try:
            remaining_sec = int(remaining_fn())
        except Exception:
            logger.debug(
                "Could not read pending Tier 1 apply countdown for AI tool",
                exc_info=True,
            )
            remaining_sec = None

    active_recording = str(
        getattr(getattr(main_window, "_state", None), "active_recording", "")
        or ""
    ).strip()
    recording_clause = (
        f" for recording '{active_recording}'" if active_recording else ""
    )
    if remaining_sec and remaining_sec > 0:
        wait_clause = (
            f"Apply the change now or wait about {remaining_sec} s for "
            "the full reprocessing pass"
        )
    else:
        wait_clause = "Apply the change now or wait for the full reprocessing pass"
    return (
        f"{action_label} is blocked because the Tier 1 panel is showing "
        f"preview-only processing changes{recording_clause}. "
        f"{wait_clause} before rerunning Tier 1."
    )


def execute_tool(
    tool_name: str,
    tool_input: Dict[str, Any],
    app_state: Any,
    main_window: Any = None,
) -> ToolExecutionResult:
    """Execute a confirmed tool action against app state.

    Parameters
    ----------
    app_state : DesktopAppState
    main_window : MainWindow | None
        Required for pipeline triggers (F5/F6/F7).
    """
    _SESSION_REQUIRED_TOOLS = {
        "run_detection", "run_qc", "compute_segments", "rerun_tier1",
        "add_segment", "remove_segment",
        "set_signal_review", "set_segment_signal_review",
        "set_segment_signal_review_bulk",
        "set_user_exclusion_region",
        "set_recording_review",
    }
    diagnostic_tool_name = (
        tool_name
        if any(tool.get("name") == tool_name for tool in TOOL_DEFINITIONS)
        else "unknown_tool"
    )
    if (
        tool_name in _SESSION_REQUIRED_TOOLS
        and getattr(app_state, "native_session_signals", None) is None
    ):
        return ToolExecutionResult(
            False,
            f"Cannot execute '{tool_name}': no session is loaded.",
        )

    validation_error = validate_tool_input(tool_name, tool_input)
    if validation_error is not None:
        diag.event("ai.tool.validation", {
            "tool_name": diagnostic_tool_name,
            "valid": False,
            "validation_error_summary": _private_error_summary(
                validation_error
            ),
            "input_params_summary": _private_tool_input_summary(tool_input),
        }, level="warn")
        return ToolExecutionResult(
            False,
            f"Invalid arguments for '{tool_name}': {validation_error}.",
        )
    target_error = validate_tool_target(tool_name, tool_input, app_state, main_window)
    if target_error is not None:
        diag.event("ai.tool.target_resolution", {
            "tool_name": diagnostic_tool_name,
            "valid": False,
            "error_summary": _private_error_summary(target_error),
            "input_params_summary": _private_tool_input_summary(tool_input),
        }, level="warn")
        return ToolExecutionResult(
            False,
            f"Invalid arguments for '{tool_name}': {target_error}.",
        )

    try:
        if tool_name == "set_detection_threshold":
            return _exec_set_setting(
                app_state, tool_input, "threshold", main_window=main_window,
            )

        elif tool_name == "set_detection_method":
            return _exec_set_setting(
                app_state, tool_input, "method", main_window=main_window,
            )

        elif tool_name == "set_detection_window":
            return _exec_set_setting(
                app_state, tool_input, "window", main_window=main_window,
            )

        elif tool_name == "set_interpolation_method":
            return _exec_set_setting(
                app_state, tool_input, "interpolation", main_window=main_window,
            )

        elif tool_name == "set_tier1_ecg_method":
            return _exec_set_tier1_method(
                app_state,
                tool_input,
                section_name="ecg",
                field_name="peak_method",
                input_key="method",
                label="ECG",
                main_window=main_window,
            )

        elif tool_name == "set_tier1_ecg_bandpass":
            return _exec_set_tier1_bandpass(
                app_state,
                tool_input,
                section_name="ecg",
                label="ECG",
                main_window=main_window,
            )

        elif tool_name == "set_tier1_resp_bandpass":
            return _exec_set_tier1_bandpass(
                app_state,
                tool_input,
                section_name="resp",
                label="respiratory",
                main_window=main_window,
            )

        elif tool_name == "set_tier1_ppg_bandpass":
            return _exec_set_tier1_bandpass(
                app_state,
                tool_input,
                section_name="ppg",
                label="PPG",
                main_window=main_window,
            )

        elif tool_name == "rerun_tier1":
            if main_window is None:
                return ToolExecutionResult(
                    False, "Cannot rerun Tier 1 (no main window).",
                )
            pending_message = _pending_tier1_apply_block_message(
                main_window,
                action_label="AI Tier 1 rerun",
            )
            if pending_message:
                return ToolExecutionResult(False, pending_message)
            signal_id = str(tool_input.get("signal_id", "")).strip()
            before_worker = getattr(main_window, "_active_worker", None)
            if before_worker is not None:
                return ToolExecutionResult(
                    False,
                    "A worker is already running. Wait for it to finish before re-running Tier 1.",
                )
            if signal_id:
                main_window._rerun_tier1_channel(signal_id)
            else:
                main_window._rerun_tier1()
            after_worker = getattr(main_window, "_active_worker", None)
            if after_worker is None or after_worker is before_worker:
                return ToolExecutionResult(
                    False,
                    "Tier 1 re-run was not started.",
                )
            if signal_id:
                message = (
                    f"Tier 1 re-run started for {signal_id}. "
                    "Results will update when processing completes."
                )
            else:
                message = (
                    "Tier 1 re-run started for the current raw channels. "
                    "Results will update when processing completes."
                )
            return ToolExecutionResult(
                True,
                message,
                triggers_worker=True,
            )

        elif tool_name == "set_signal_review":
            from nova_services.workflow_actions import (
                set_signal_review as _set_signal_review,
            )

            signal = tool_input["signal"]
            status = tool_input["status"]
            before = app_state.signal_review.get(signal, "pending")
            result = _set_signal_review(app_state, signal, status)
            if result is False:
                return ToolExecutionResult(
                    False, f"Signal '{signal}' not found in current session.",
                )
            return ToolExecutionResult(
                True, f"Signal {signal} review set to {status}.",
                before=before, after=status,
            )

        elif tool_name == "set_segment_signal_review":
            from nova_services.workflow_actions import (
                set_segment_signal_review as _set_segment_signal_review,
            )

            segment_id = tool_input["segment_id"]
            signal = tool_input["signal"]
            status = tool_input["status"]
            recording_id = str(tool_input.get("recording_id", "") or "").strip()
            reason = str(tool_input.get("reason", "") or "")
            status_getter = getattr(
                app_state, "effective_segment_signal_review_status", None,
            )
            before = (
                status_getter(
                    recording_id or getattr(app_state, "active_recording", ""),
                    segment_id,
                    signal,
                )
                if callable(status_getter)
                else "pending"
            )
            result = _set_segment_signal_review(
                app_state,
                segment_id,
                signal,
                status,
                recording_id=recording_id or None,
                reason=reason,
            )
            if result is False:
                return ToolExecutionResult(
                    False,
                    (
                        f"Could not set review for signal '{signal}' in "
                        f"segment '{segment_id}'."
                    ),
                )
            return ToolExecutionResult(
                True,
                (
                    f"Signal {signal} review in segment {segment_id} "
                    f"set to {status}."
                ),
                before=before,
                after=status,
            )

        elif tool_name == "set_segment_signal_review_bulk":
            from nova_services.workflow_actions import (
                set_segment_signal_review_bulk as _set_segment_signal_review_bulk,
            )

            signal = tool_input["signal"]
            status = tool_input["status"]
            segment_ids = tool_input.get("segment_ids")
            recording_id = str(tool_input.get("recording_id", "") or "").strip()
            reason = str(tool_input.get("reason", "") or "")
            result = _set_segment_signal_review_bulk(
                app_state,
                signal,
                status,
                segment_ids=segment_ids,
                recording_id=recording_id or None,
                reason=reason,
            )
            if result is False:
                return ToolExecutionResult(
                    False,
                    (
                        f"Could not set segment-scoped review for signal "
                        f"'{signal}'."
                    ),
                )
            target = (
                f"{len(segment_ids)} selected segment(s)"
                if segment_ids
                else "all current segments"
            )
            return ToolExecutionResult(
                True,
                f"Signal {signal} review set to {status} in {target}.",
                before=None,
                after=status,
            )

        elif tool_name == "set_user_exclusion_region":
            from nova_services.workflow_actions import (
                set_user_exclusion_region as _set_user_exclusion_region,
            )

            start_sec = tool_input["start_sec"]
            stop_sec = tool_input["stop_sec"]
            recording_id = str(tool_input.get("recording_id", "") or "").strip()
            reason = str(tool_input.get("reason", "") or "")
            result = _set_user_exclusion_region(
                app_state,
                start_sec,
                stop_sec,
                recording_id=recording_id or None,
                reason=reason,
                source="ai_tool",
            )
            if result is False:
                return ToolExecutionResult(
                    False,
                    (
                        "Could not add user exclusion region "
                        f"{start_sec} -> {stop_sec} s."
                    ),
                )
            return ToolExecutionResult(
                True,
                (
                    "User exclusion region added for all selected signals: "
                    f"{start_sec} -> {stop_sec} s."
                ),
                before=None,
                after={"start_sec": start_sec, "stop_sec": stop_sec},
            )

        elif tool_name == "set_recording_review":
            from nova_services.workflow_actions import (
                set_recording_review as _set_recording_review,
            )

            rec_id = tool_input["recording_id"]
            status = tool_input["status"]
            before = app_state.recording_review.get(rec_id, "pending")
            ok = _set_recording_review(app_state, rec_id, status)
            if not ok:
                return ToolExecutionResult(
                    False,
                    f"Failed to set recording {rec_id} review to {status}.",
                )
            return ToolExecutionResult(
                True, f"Recording {rec_id} review set to {status}.",
                before=before, after=status,
            )

        elif tool_name == "add_segment":
            from nova_research.segmenting.contracts import SegmentDef

            name = tool_input["name"]
            existing_names = [
                s.name if hasattr(s, "name") else s.get("name", "")
                for s in app_state.segment_defs
            ]
            if name in existing_names:
                return ToolExecutionResult(
                    False,
                    f"Segment '{name}' already exists. Use a different name or remove the existing segment first.",
                )
            start = float(tool_input["start_sec"])
            stop = float(tool_input["stop_sec"])
            recording_duration = _recording_duration_sec(app_state)
            if recording_duration is not None:
                # 2s slack allows last-beat timing to fall just under a
                # round number without rejecting otherwise-valid requests.
                if stop > recording_duration + 2.0:
                    return ToolExecutionResult(
                        False,
                        f"Segment '{name}' stop_sec={stop:.1f}s exceeds "
                        f"recording duration ({recording_duration:.1f}s). "
                        f"Check the recording length before defining segments.",
                    )
                if start >= recording_duration:
                    return ToolExecutionResult(
                        False,
                        f"Segment '{name}' start_sec={start:.1f}s is at or "
                        f"past the end of the recording "
                        f"({recording_duration:.1f}s).",
                    )
            seg = SegmentDef.create(
                name=name, start_sec=start, stop_sec=stop, source="api",
            )
            notes = str(tool_input.get("notes", "") or "")
            if notes:
                app_state.set_segment_note(seg.id, notes)
            current = list(app_state.segment_defs)
            current.append(seg)
            had_segment_results = bool(getattr(app_state, "segment_results", []) or [])
            app_state.segment_defs = current
            if had_segment_results:
                app_state.segment_results = []
            return ToolExecutionResult(
                True,
                f"Segment '{name}' added ({start}s – {stop}s). "
                f"Press F7 to refresh results for inspection, or preview/export "
                f"when inputs are current.",
                after=f"{len(current)} segments total",
            )

        elif tool_name == "remove_segment":
            name = tool_input["name"]
            current = list(app_state.segment_defs)
            before_count = len(current)
            filtered = [
                s for s in current
                if (s.name if hasattr(s, "name") else s.get("name", "")) != name
            ]
            if len(filtered) == before_count:
                return ToolExecutionResult(
                    False, f"Segment '{name}' not found.",
                    destructive=True,
                )
            had_segment_results = bool(getattr(app_state, "segment_results", []) or [])
            app_state.segment_defs = filtered
            if had_segment_results:
                app_state.segment_results = []
            return ToolExecutionResult(
                True,
                f"Segment '{name}' removed. "
                f"{len(filtered)} segments remaining.",
                before=f"{before_count} segments",
                after=f"{len(filtered)} segments",
                destructive=True,
            )

        elif tool_name == "run_detection":
            if main_window is None:
                return ToolExecutionResult(False, "Cannot trigger detection (no main window).")
            # If selected_signals is empty but session has signals, auto-
            # populate.  This happens when study_selected_signals filters
            # out all signals (e.g. signal ID mismatch between recordings).
            session = getattr(app_state, "native_session_signals", None)
            if session and hasattr(session, "signals"):
                if not app_state.selected_signals:
                    session_signal_names = [
                        str(signal_name)
                        for signal_name in session.signals.keys()
                        if str(signal_name)
                    ]
                    study_selected = getattr(
                        app_state,
                        "study_selected_signals",
                        None,
                    )
                    if study_selected is not None:
                        session_signal_set = set(session_signal_names)
                        selected_here = [
                            str(signal_name)
                            for signal_name in study_selected
                            if str(signal_name) in session_signal_set
                        ]
                        if not selected_here:
                            return ToolExecutionResult(
                                False,
                                "Detection was not started: the study-wide signal "
                                "selection has no signals available in the current "
                                "recording. Open Signal Selection (Ctrl+L) or "
                                "switch to a recording containing the selected "
                                "signals.",
                            )
                        app_state.selected_signals = selected_here
                        diag.branch("decision.fallback_used", {
                            "location": "ai_chat_tools.py:run_detection",
                            "primary_failed_because": "selected_signals was empty",
                            "fallback_description": (
                                "restored current-recording intersection from "
                                "study_selected_signals"
                            ),
                            "data_impact": f"{len(selected_here)} signals selected",
                        })
                    else:
                        app_state.selected_signals = session_signal_names
                        diag.branch("decision.fallback_used", {
                            "location": "ai_chat_tools.py:run_detection",
                            "primary_failed_because": "selected_signals was empty",
                            "fallback_description": (
                                "auto-selected all session signals because no "
                                "study-wide selection exists"
                            ),
                            "data_impact": f"{len(session_signal_names)} signals selected",
                        })

            # Auto-assign profiles for ALL signals that don't have one yet.
            ensure_profiles = getattr(
                main_window, "_ensure_tier1_derived_signal_profiles", None)
            if callable(ensure_profiles):
                ensure_profiles()
            if hasattr(app_state, "auto_assign_signal_profiles"):
                if session and hasattr(session, "signals"):
                    from nova_services.detection_profiles import DEFAULT_PROFILE_NAME
                    unmapped = {
                        sid: DEFAULT_PROFILE_NAME
                        for sid in (app_state.selected_signals or [])
                        if sid in session.signals
                        if sid not in (app_state.signal_profile_map or {})
                    }
                    if unmapped:
                        app_state.auto_assign_signal_profiles(unmapped)
            before_worker = getattr(main_window, "_active_worker", None)
            main_window.run_detection()
            not_started = _worker_not_started_result(
                main_window,
                before_worker,
                tool_name=diagnostic_tool_name,
                message=(
                    "Detection was not started. The app blocked it (invalid "
                    "detection settings, no beat-derived signals, or a "
                    "background operation that is still cancelling). See the "
                    "message shown in the main window."
                ),
            )
            if not_started is not None:
                return not_started
            return ToolExecutionResult(
                True,
                "Detection started (F5). Results will appear when complete.",
                triggers_worker=True,
            )

        elif tool_name == "run_qc":
            if main_window is None:
                return ToolExecutionResult(False, "Cannot trigger QC (no main window).")
            before_worker = getattr(main_window, "_active_worker", None)
            main_window.run_qc_pipeline()
            not_started = _worker_not_started_result(
                main_window,
                before_worker,
                tool_name=diagnostic_tool_name,
                message=(
                    "QC pipeline was not started. Detection results are "
                    "missing, QC preparation failed, or a background "
                    "operation is still cancelling. See the message shown in "
                    "the main window."
                ),
            )
            if not_started is not None:
                return not_started
            return ToolExecutionResult(
                True,
                "QC pipeline started (F6). Results will appear when complete.",
                triggers_worker=True,
            )

        elif tool_name == "compute_segments":
            if main_window is None:
                return ToolExecutionResult(False, "Cannot refresh results (no main window).")
            pending_message = _pending_segment_compute_block_message(main_window)
            if pending_message:
                return ToolExecutionResult(False, pending_message)
            before_worker = getattr(main_window, "_active_worker", None)
            main_window._compute_segments()
            not_started = _worker_not_started_result(
                main_window,
                before_worker,
                tool_name=diagnostic_tool_name,
                message=(
                    "Result refresh was not started. Segment preparation or "
                    "segment-local processing was rejected, or a background "
                    "operation is still cancelling. See the message shown in "
                    "the main window."
                ),
            )
            if not_started is not None:
                return not_started
            return ToolExecutionResult(
                True,
                "Result refresh started (F7). Results will appear when complete.",
                triggers_worker=True,
            )

        else:
            return ToolExecutionResult(False, f"Unknown tool: {tool_name}")

    except Exception as exc:
        retryable = isinstance(exc, (TimeoutError, ConnectionError, OSError))
        retry_hint = "(retryable)" if retryable else "(permanent)"
        logger.error(
            "Tool execution failed for %s (%s)",
            diagnostic_tool_name,
            type(exc).__name__,
        )
        diag.event("ai.tool.execution", {
            "tool_name": diagnostic_tool_name,
            "input_params_summary": _private_tool_input_summary(tool_input),
            "success": False,
            "error_summary": _private_error_summary(exc),
            "retryable": retryable,
        }, level="error")
        return ToolExecutionResult(
            False,
            f"Action failed {retry_hint}: {type(exc).__name__}; details omitted.",
        )


# ── Helpers ──────────────────────────────────────────────────────────

def _get_current_setting(
    app_state: Any, signal: str, key: str,
) -> Any:
    """Get a current detection setting value for a signal."""
    try:
        settings = app_state.get_signal_settings(signal)
        return settings.get(key, "?")
    except (KeyError, AttributeError, TypeError):
        logger.warning("Cannot read requested detection setting %s", key)
        return "?"


def _describe_tier1_target(signal_id: str, label: str) -> str:
    signal_id = str(signal_id or "").strip()
    if signal_id:
        return signal_id
    return f"all {label} channels"


def _load_study_default_tier1_config_for_update(app_state: Any) -> Any:
    from nova_research.tier1_config import Tier1Config

    if app_state is None:
        raise RuntimeError(
            "Tier 1 configuration cannot be read because app state is unavailable.",
        )

    try:
        context = getattr(app_state, "context", None)
    except Exception as exc:
        raise RuntimeError(
            "Tier 1 study-default configuration could not be read "
            f"({_format_exception_message(exc)})."
        ) from exc

    if context is None:
        return Tier1Config()
    if not isinstance(context, dict):
        raise RuntimeError(
            "Tier 1 study-default configuration container is invalid.",
        )

    raw = copy.deepcopy(context.get("tier1_config"))
    if raw is None:
        return Tier1Config()
    if hasattr(raw, "to_dict"):
        try:
            raw = raw.to_dict()
        except Exception as exc:
            raise RuntimeError(
                "Tier 1 study-default configuration could not be serialised "
                f"({_format_exception_message(exc)})."
            ) from exc
    if not isinstance(raw, dict):
        raise RuntimeError("Tier 1 study-default configuration is invalid.")
    try:
        return Tier1Config.from_dict(raw)
    except Exception as exc:
        raise RuntimeError(
            "Tier 1 study-default configuration is invalid "
            f"({_format_exception_message(exc)})."
        ) from exc


def _get_tier1_config_for_update(app_state: Any) -> tuple[Any, str]:
    try:
        recording_id = str(getattr(app_state, "active_recording", "") or "").strip()
    except Exception as exc:
        raise RuntimeError(
            "Tier 1 configuration cannot be updated because the active recording "
            f"could not be read ({_format_exception_message(exc)})."
        ) from exc

    if recording_id:
        override_reader = getattr(
            app_state,
            "get_recording_tier1_override_payload",
            None,
        )
        if callable(override_reader):
            try:
                raw_override = override_reader(recording_id)
            except Exception as exc:
                raise RuntimeError(
                    "Tier 1 override state for active recording "
                    f"'{recording_id}' is corrupted "
                    f"({_format_exception_message(exc)})."
                ) from exc
        else:
            override_getter = getattr(app_state, "get_all_recording_tier1_overrides", None)
            try:
                if callable(override_getter):
                    overrides = override_getter()
                else:
                    overrides = getattr(app_state, "_per_recording_tier1_config", {})
            except Exception as exc:
                raise RuntimeError(
                    "Tier 1 per-recording overrides could not be read "
                    f"({_format_exception_message(exc)})."
                ) from exc
            if overrides is None:
                overrides = {}
            if not isinstance(overrides, dict):
                raise RuntimeError("Tier 1 per-recording override state is invalid.")
            raw_override = overrides.get(recording_id)
        if raw_override is not None:
            if hasattr(raw_override, "to_dict"):
                try:
                    raw_override = raw_override.to_dict()
                except Exception as exc:
                    raise RuntimeError(
                        "Tier 1 override for the active recording could not be "
                        f"serialised ({_format_exception_message(exc)})."
                    ) from exc
            if not isinstance(raw_override, dict):
                raise RuntimeError(
                    f"Tier 1 override for active recording '{recording_id}' is invalid.",
                )
            from nova_research.tier1_config import Tier1Config

            try:
                return Tier1Config.from_dict(raw_override), recording_id
            except Exception as exc:
                raise RuntimeError(
                    f"Tier 1 override for active recording '{recording_id}' is "
                    f"invalid ({_format_exception_message(exc)})."
                ) from exc
        return _load_study_default_tier1_config_for_update(app_state), recording_id

    return _load_study_default_tier1_config_for_update(app_state), ""


def _store_tier1_config(
    app_state: Any,
    config: Any,
    recording_id: str,
) -> Dict[str, Dict[str, Any]]:
    if recording_id:
        study_default = _load_study_default_tier1_config_for_update(app_state)
        if config.diff_from(study_default):
            app_state.set_recording_tier1_config(recording_id, config)
        else:
            app_state.clear_recording_tier1_config(recording_id)
        return {}

    store_study_default = getattr(
        app_state,
        "set_study_default_tier1_config",
        None,
    )
    if callable(store_study_default):
        return store_study_default(config)

    try:
        context = getattr(app_state, "context", None)
    except Exception as exc:
        raise RuntimeError(
            "Tier 1 study-default configuration could not be stored because "
            f"app state context could not be read ({_format_exception_message(exc)})."
        ) from exc
    if not isinstance(context, dict):
        raise RuntimeError(
            "Tier 1 study-default configuration could not be stored because "
            "app state context is invalid.",
        )
    context["tier1_config"] = config.to_dict()
    if hasattr(app_state, "settings_changed"):
        app_state.settings_changed.emit()
    if hasattr(app_state, "study_dirty"):
        app_state.study_dirty.emit()
    return {}


def _restore_study_default_tier1_config(
    app_state: Any,
    previous_payload: Any,
    *,
    removed_overrides: Dict[str, Dict[str, Any]] | None = None,
) -> None:
    restore_payload = getattr(
        app_state,
        "restore_study_default_tier1_config_payload",
        None,
    )
    if callable(restore_payload):
        restore_payload(
            previous_payload,
            removed_overrides=removed_overrides,
        )
        return

    try:
        context = getattr(app_state, "context", None)
    except Exception as exc:
        raise RuntimeError(
            "Tier 1 study-default configuration could not be restored because "
            f"app state context could not be read ({_format_exception_message(exc)})."
        ) from exc
    if not isinstance(context, dict):
        raise RuntimeError(
            "Tier 1 study-default configuration could not be restored because "
            "app state context is invalid.",
        )

    if previous_payload is None:
        context.pop("tier1_config", None)
    else:
        context["tier1_config"] = copy.deepcopy(previous_payload)

    for recording_id, raw_override in (removed_overrides or {}).items():
        overrides = getattr(app_state, "_per_recording_tier1_config", None)
        if isinstance(overrides, dict):
            rid = str(recording_id or "").strip()
            if rid:
                overrides[rid] = copy.deepcopy(raw_override)

    if hasattr(app_state, "settings_changed"):
        app_state.settings_changed.emit()
    if hasattr(app_state, "study_dirty"):
        app_state.study_dirty.emit()


def _clear_stale_tier1_provenance_after_config_change(
    app_state: Any,
    *,
    recording_id: str,
    authoritative_recordings: list[Any] | None = None,
) -> int:
    rid = str(recording_id or "").strip()
    if rid:
        clear_recording = getattr(
            app_state,
            "clear_recording_tier1_provenance",
            None,
        )
        if callable(clear_recording):
            return 1 if clear_recording(rid) else 0
        return 0

    clear_study_default = getattr(
        app_state,
        "clear_study_default_tier1_provenance",
        None,
    )
    if not callable(clear_study_default):
        return 0

    authoritative_ids = None
    if authoritative_recordings is not None:
        authoritative_ids = [
            str(getattr(recording, "id", "") or "").strip()
            for recording in authoritative_recordings
            if str(getattr(recording, "id", "") or "").strip()
        ]
    return len(
        clear_study_default(authoritative_recording_ids=authoritative_ids),
    )


def _invalidate_tier1_outputs_after_config_change(
    app_state: Any,
    main_window: Any,
    *,
    authoritative_recordings: list[Any] | None = None,
) -> tuple[str, int]:
    if main_window is None:
        return "", 0

    active_recording = str(
        getattr(app_state, "active_recording", "") or "",
    ).strip()
    if active_recording:
        invalidate_current = getattr(
            main_window,
            "_invalidate_current_tier1_outputs_after_config_change",
            None,
        )
        if callable(invalidate_current) and invalidate_current():
            return "current", 1
        return "", 0

    invalidate_inheriting = getattr(
        main_window,
        "_invalidate_recordings_inheriting_study_default_tier1_change",
        None,
    )
    if not callable(invalidate_inheriting):
        return "", 0

    if authoritative_recordings is None:
        affected_recordings = list(invalidate_inheriting() or [])
    else:
        affected_recordings = list(
            invalidate_inheriting(
                authoritative_recordings=authoritative_recordings,
            ) or []
        )
    if affected_recordings:
        return "study_default", len(affected_recordings)
    return "", 0


def _preflight_detection_invalidation_recording_ids(main_window: Any) -> Any:
    collect_recording_ids = getattr(
        main_window, "_collect_detection_invalidation_recording_ids", None,
    )
    if not callable(collect_recording_ids):
        return None
    return collect_recording_ids()


def _run_detection_invalidation(
    main_window: Any,
    *,
    recording_ids: Any = None,
) -> bool:
    invalidate_fn = getattr(
        main_window, "_invalidate_detection_outputs_after_profile_change", None,
    )
    if not callable(invalidate_fn):
        return False
    if recording_ids is None:
        invalidate_fn()
        return True
    try:
        invalidate_fn(recording_ids=recording_ids)
    except TypeError as exc:
        if "recording_ids" not in str(exc):
            raise
        invalidate_fn()
    return True


def _preflight_study_default_tier1_invalidation(main_window: Any) -> Any:
    collect_recordings = getattr(
        main_window,
        "_get_authoritative_study_recordings_for_analysis_change",
        None,
    )
    if not callable(collect_recordings):
        return None
    return collect_recordings()


def _apply_tier1_updates(
    config: Any,
    *,
    section_name: str,
    updates: Dict[str, Any],
    signal_id: str = "",
) -> None:
    section = getattr(config, section_name)
    signal_id = str(signal_id or "").strip()

    if signal_id:
        overrides = dict(config.per_signal_overrides.get(signal_id, {}))
        overrides.update(updates)
        base_values = asdict(section)
        pruned = {
            key: value for key, value in overrides.items()
            if base_values.get(key) != value
        }
        if pruned:
            config.per_signal_overrides[signal_id] = pruned
        else:
            config.per_signal_overrides.pop(signal_id, None)
        return

    for key, value in updates.items():
        setattr(section, key, value)
    base_values = asdict(section)
    for override_signal_id, override_values in list(config.per_signal_overrides.items()):
        if not isinstance(override_values, dict):
            continue
        pruned = {
            key: value for key, value in override_values.items()
            if base_values.get(key) != value
        }
        if pruned:
            config.per_signal_overrides[override_signal_id] = pruned
        else:
            config.per_signal_overrides.pop(override_signal_id, None)


def _get_current_tier1_value(
    app_state: Any,
    section_name: str,
    field_name: str,
    *,
    signal_id: str = "",
) -> Any:
    try:
        config, _recording_id = _get_tier1_config_for_update(app_state)
    except (RuntimeError, KeyError, AttributeError, TypeError):
        logger.warning(
            "Cannot read Tier 1 value %s.%s: config unavailable",
            section_name,
            field_name,
        )
        return "<unavailable>"
    signal_id = str(signal_id or "").strip()

    if signal_id:
        resolver_name = {
            "ecg": "resolve_ecg_config",
            "resp": "resolve_resp_config",
            "ppg": "resolve_ppg_config",
        }.get(section_name, "")
        if resolver_name and hasattr(config, resolver_name):
            resolved = getattr(config, resolver_name)(signal_id)
            return getattr(resolved, field_name, "?")

    section = getattr(config, section_name, None)
    if section is None:
        return "?"
    return getattr(section, field_name, "?")


def _describe_tier1_bandpass(
    app_state: Any,
    section_name: str,
    *,
    signal_id: str = "",
) -> str:
    low = _get_current_tier1_value(
        app_state, section_name, "bandpass_low_hz", signal_id=signal_id,
    )
    high = _get_current_tier1_value(
        app_state, section_name, "bandpass_high_hz", signal_id=signal_id,
    )
    return f"[{low}, {high}] Hz"


def _exec_set_tier1_method(
    app_state: Any,
    tool_input: Dict[str, Any],
    *,
    section_name: str,
    field_name: str,
    input_key: str,
    label: str,
    main_window: Any = None,
) -> ToolExecutionResult:
    signal_id = str(tool_input.get("signal_id", "")).strip()
    value = tool_input[input_key]
    before = _get_current_tier1_value(
        app_state, section_name, field_name, signal_id=signal_id,
    )
    config, recording_id = _get_tier1_config_for_update(app_state)
    before_config_dict = config.to_dict()
    before_study_default_payload = None
    if not recording_id:
        context = getattr(app_state, "context", None)
        if isinstance(context, dict) and "tier1_config" in context:
            before_study_default_payload = copy.deepcopy(
                context.get("tier1_config"),
            )
    authoritative_recordings = None
    if not recording_id and main_window is not None:
        authoritative_recordings = _preflight_study_default_tier1_invalidation(
            main_window,
        )
    _apply_tier1_updates(
        config,
        section_name=section_name,
        updates={field_name: value},
        signal_id=signal_id,
    )
    removed_study_default_overrides = _store_tier1_config(
        app_state,
        config,
        recording_id,
    )
    target = _describe_tier1_target(signal_id, label)
    try:
        invalidate_scope, affected_count = (
            _invalidate_tier1_outputs_after_config_change(
                app_state,
                main_window,
                authoritative_recordings=authoritative_recordings,
            )
        )
    except Exception:
        from nova_research.tier1_config import Tier1Config

        if recording_id:
            _store_tier1_config(
                app_state,
                Tier1Config.from_dict(before_config_dict),
                recording_id,
            )
        else:
            _restore_study_default_tier1_config(
                app_state,
                before_study_default_payload,
                removed_overrides=removed_study_default_overrides,
            )
        raise
    cleared_provenance_count = _clear_stale_tier1_provenance_after_config_change(
        app_state,
        recording_id=recording_id,
        authoritative_recordings=authoritative_recordings,
    )
    redundant_override_note = ""
    if not recording_id and removed_study_default_overrides:
        redundant_override_note = (
            f"Collapsed {len(removed_study_default_overrides)} redundant "
            "per-recording override(s) that now match the study default. "
        )
    if invalidate_scope == "current":
        return ToolExecutionResult(
            True,
            f"Set Tier 1 {label} method for {target}: {before} -> {value}. "
            "Existing Tier 1-derived signals, stale Tier 1 provenance, and "
            "downstream results were cleared for consistency, and review "
            "state was reset to pending. "
            "Re-run Tier 1 to apply.",
            before=str(before),
            after=str(value),
        )
    if invalidate_scope == "study_default":
        return ToolExecutionResult(
            True,
            f"Set Tier 1 {label} method for {target}: {before} -> {value}. "
            f"{redundant_override_note}"
            f"Processed state and stale Tier 1 provenance for "
            f"{affected_count} recording(s) inheriting the study default "
            "were cleared for consistency, and affected review state was "
            "reset to pending. Re-run Tier 1 per recording to apply.",
            before=str(before),
            after=str(value),
        )
    if recording_id and cleared_provenance_count:
        provenance_note = (
            " Stored Tier 1 provenance was cleared until the recording is rerun."
        )
    elif cleared_provenance_count:
        provenance_note = (
            f" Cleared stale Tier 1 provenance for {cleared_provenance_count} "
            "study-default recording(s)."
        )
    else:
        provenance_note = ""
    return ToolExecutionResult(
        True,
        f"Set Tier 1 {label} method for {target}: {before} → {value}. "
        f"Re-run Tier 1 to apply.{provenance_note}",
        before=str(before),
        after=str(value),
    )


def _exec_set_tier1_bandpass(
    app_state: Any,
    tool_input: Dict[str, Any],
    *,
    section_name: str,
    label: str,
    main_window: Any = None,
) -> ToolExecutionResult:
    signal_id = str(tool_input.get("signal_id", "")).strip()
    low = float(tool_input["low_hz"])
    high = float(tool_input["high_hz"])
    before = _describe_tier1_bandpass(
        app_state, section_name, signal_id=signal_id,
    )
    config, recording_id = _get_tier1_config_for_update(app_state)
    before_config_dict = config.to_dict()
    before_study_default_payload = None
    if not recording_id:
        context = getattr(app_state, "context", None)
        if isinstance(context, dict) and "tier1_config" in context:
            before_study_default_payload = copy.deepcopy(
                context.get("tier1_config"),
            )
    authoritative_recordings = None
    if not recording_id and main_window is not None:
        authoritative_recordings = _preflight_study_default_tier1_invalidation(
            main_window,
        )
    _apply_tier1_updates(
        config,
        section_name=section_name,
        updates={
            "bandpass_low_hz": low,
            "bandpass_high_hz": high,
        },
        signal_id=signal_id,
    )
    removed_study_default_overrides = _store_tier1_config(
        app_state,
        config,
        recording_id,
    )
    target = _describe_tier1_target(signal_id, label)
    after = f"[{low}, {high}] Hz"
    try:
        invalidate_scope, affected_count = (
            _invalidate_tier1_outputs_after_config_change(
                app_state,
                main_window,
                authoritative_recordings=authoritative_recordings,
            )
        )
    except Exception:
        from nova_research.tier1_config import Tier1Config

        if recording_id:
            _store_tier1_config(
                app_state,
                Tier1Config.from_dict(before_config_dict),
                recording_id,
            )
        else:
            _restore_study_default_tier1_config(
                app_state,
                before_study_default_payload,
                removed_overrides=removed_study_default_overrides,
            )
        raise
    cleared_provenance_count = _clear_stale_tier1_provenance_after_config_change(
        app_state,
        recording_id=recording_id,
        authoritative_recordings=authoritative_recordings,
    )
    redundant_override_note = ""
    if not recording_id and removed_study_default_overrides:
        redundant_override_note = (
            f"Collapsed {len(removed_study_default_overrides)} redundant "
            "per-recording override(s) that now match the study default. "
        )
    if invalidate_scope == "current":
        return ToolExecutionResult(
            True,
            f"Set Tier 1 {label} bandpass for {target}: {before} -> {after}. "
            "Existing Tier 1-derived signals, stale Tier 1 provenance, and "
            "downstream results were cleared for consistency, and review "
            "state was reset to pending. "
            "Re-run Tier 1 to apply.",
            before=before,
            after=after,
        )
    if invalidate_scope == "study_default":
        return ToolExecutionResult(
            True,
            f"Set Tier 1 {label} bandpass for {target}: {before} -> {after}. "
            f"{redundant_override_note}"
            f"Processed state and stale Tier 1 provenance for "
            f"{affected_count} recording(s) inheriting the study default "
            "were cleared for consistency, and affected review state was "
            "reset to pending. Re-run Tier 1 per recording to apply.",
            before=before,
            after=after,
        )
    if recording_id and cleared_provenance_count:
        provenance_note = (
            " Stored Tier 1 provenance was cleared until the recording is rerun."
        )
    elif cleared_provenance_count:
        provenance_note = (
            f" Cleared stale Tier 1 provenance for {cleared_provenance_count} "
            "study-default recording(s)."
        )
    else:
        provenance_note = ""
    return ToolExecutionResult(
        True,
        f"Set Tier 1 {label} bandpass for {target}: {before} → {after}. "
        f"Re-run Tier 1 to apply.{provenance_note}",
        before=before,
        after=after,
    )


def _exec_set_setting(
    app_state: Any,
    tool_input: Dict[str, Any],
    setting_key: str,
    *,
    main_window: Any = None,
) -> ToolExecutionResult:
    """Set one detection setting on a signal's profile."""
    signal = tool_input.get("signal", "")
    value = tool_input.get("value")
    if value is None:
        value = tool_input.get("method", "")

    profile_name = app_state.signal_profile_map.get(signal)
    if not profile_name:
        return ToolExecutionResult(
            False, f"Signal '{signal}' has no assigned profile.",
        )

    profile = app_state.detection_profiles.get(profile_name)
    if profile is None:
        return ToolExecutionResult(
            False, f"Profile '{profile_name}' not found.",
        )

    # If the signal is on a shared profile with other signals,
    # clone the profile so changes only affect this signal.
    signals_on_profile = [
        s for s, p in app_state.signal_profile_map.items()
        if p == profile_name
    ]
    # Read the confirmed before-value from the profile the signal is actually
    # on, so the executed report matches the confirmation card built by
    # describe_tool_action -> _get_current_setting.
    before = profile.settings.get(setting_key, "?")

    if len(signals_on_profile) > 1:
        base_settings = dict(profile.settings)
        new_name = f"{profile_name}_{signal}"
        # Clone the profile via the proper state mutation method.
        existing = app_state.detection_profiles.get(new_name)
        if existing is not None and dict(existing.settings) != base_settings:
            # Adopting a stale clone would silently apply its method/window
            # instead of the settings the user confirmed.
            diag.event("ai.tool.detection_profile_clone_collision", {
                "signal": signal,
                "base_profile": profile_name,
                "candidate": new_name,
            }, level="warn")
            return ToolExecutionResult(
                False,
                f"Cannot scope this change to '{signal}': a detection profile "
                f"named '{new_name}' already exists with different settings "
                f"(method={existing.settings.get('method')}, "
                f"window={existing.settings.get('window')}). Rename or delete "
                f"it, or assign '{signal}' to it explicitly, then retry.",
            )
        if existing is None:
            clone = app_state.add_profile(new_name, base_settings)
        else:
            clone = existing
        app_state.set_signal_profile(signal, new_name)
        profile_name = new_name
        profile = clone

    before_settings = dict(profile.settings)
    settings = dict(before_settings)
    settings[setting_key] = value
    recording_ids = None
    if main_window is not None:
        recording_ids = _preflight_detection_invalidation_recording_ids(main_window)
    app_state.update_profile_settings(profile_name, settings)

    if main_window is not None:
        try:
            if _run_detection_invalidation(
                main_window, recording_ids=recording_ids,
            ):
                return ToolExecutionResult(
                    True,
                    f"Set {setting_key} for {signal} (profile '{profile_name}'): "
                    f"{before} -> {value}. Detection-dependent results were cleared "
                    "for consistency, and affected review state was reset to pending. "
                    "Re-run detection (F5), QC (F6), and segments (F7).",
                    before=str(before),
                    after=str(value),
                )
        except Exception:
            app_state.update_profile_settings(profile_name, before_settings)
            raise
        return ToolExecutionResult(
            True,
            f"Set {setting_key} for {signal} (profile '{profile_name}'): "
            f"{before} -> {value}. Re-run detection (F5) to apply.",
            before=str(before),
            after=str(value),
        )
    return ToolExecutionResult(
        True,
        f"Set {setting_key} for {signal} (profile ‘{profile_name}’): "
        f"{before} -> {value}. Re-run detection (F5) to apply.",
        before=str(before),
        after=str(value),
    )
