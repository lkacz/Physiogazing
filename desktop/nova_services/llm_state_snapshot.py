"""
LLM Guidance — state snapshot builder.

Serialises DesktopAppState + StudyFile into a plain dict suitable for
embedding in an LLM guidance prompt.  No Qt imports.  No raw signal
arrays.  No absolute file paths (unless redaction is off).
"""

from __future__ import annotations

import logging
import math
import os
import hashlib
import json
import re
import secrets
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from nova_services.app_metadata import profile_directory

from nova_services.bids_readiness import collect_bids_recording_readiness
from nova_services.diagnostic_recorder import diag
from nova_services.segment_processing_scope import (
    build_segment_processing_scope_payload,
    processing_scope_payload_from_results,
)
from nova_services.segment_scope_qc import segment_mask_overlap, summarize_segment_qc_evidence
from nova_services.signal_selection import is_epoch_level_signal
from nova_services.study_model import (
    group_path,
    is_unfilled_builder_slot as _shared_is_unfilled_builder_slot,
)
from nova_services.qc_review_policy import (
    RETAINED_QC_CHECK_NAMES,
    split_retained_qc_flags,
)
from nova_services.tier1_export_metadata import (
    build_tier1_study_export_readiness,
)

logger = logging.getLogger(__name__)


# ── helpers ──────────────────────────────────────────────────────────


def _format_exception_message(exc: Exception) -> str:
    """Return provider-safe exception context without local paths/data."""
    return type(exc).__name__


def _private_snapshot_text(value: Any) -> dict[str, Any]:
    text = str(value or "")
    encoded = text.encode("utf-8", "replace")
    return {
        "length": len(text),
        "sha256_12": hashlib.sha256(encoded).hexdigest()[:12],
    }

def _safe_len(obj: Any) -> int:
    try:
        return len(obj)
    except TypeError:
        return 0


def _ordered_unique_strings(values: Any) -> List[str]:
    """Return non-empty strings preserving input order."""
    restored: List[str] = []
    seen: set[str] = set()
    if not isinstance(values, (list, tuple, set)):
        return restored
    for item in values:
        if not isinstance(item, str):
            continue
        value = item.strip()
        if not value or value in seen:
            continue
        restored.append(value)
        seen.add(value)
    return restored


def _review_status_counts(review_map: Dict[str, str]) -> Dict[str, int]:
    """Return stable counts for a signal-review map."""
    return {
        "total": len(review_map),
        "approved": sum(1 for status in review_map.values() if status == "approved"),
        "rejected": sum(1 for status in review_map.values() if status == "rejected"),
        "pending": sum(1 for status in review_map.values() if status == "pending"),
    }


def _build_signal_review_scope(
    signal_review_map: Dict[str, str],
    selected_signals: List[str],
    session_signals: Any | None,
) -> Dict[str, Any]:
    """Expose full vs selected signal review scope explicitly.

    The desktop state may retain review rows for every signal in the current
    recording, while the main review panel can show only the selected analysis
    signals.  This helper keeps both truths visible so AI/readiness text does
    not accidentally count hidden unselected rows as if the user were seeing
    them in the panel.
    """

    selected = _ordered_unique_strings(selected_signals)
    selected_set = set(selected)

    current_signal_names: List[str] = []
    if session_signals is not None:
        signals = getattr(session_signals, "signals", None)
        if isinstance(signals, dict):
            current_signal_names.extend(signals.keys())
        raw_signals = getattr(session_signals, "raw_signals", None)
        if isinstance(raw_signals, dict):
            current_signal_names.extend(raw_signals.keys())
    current_signal_names = _ordered_unique_strings(current_signal_names)
    current_set = set(current_signal_names)

    selected_review = {
        name: signal_review_map.get(name, "pending")
        for name in selected
    }

    if current_signal_names:
        current_review = {
            name: signal_review_map.get(name, "pending")
            for name in current_signal_names
        }
        unselected_current = {
            name: status
            for name, status in current_review.items()
            if name not in selected_set
        }
        stored_out_of_scope = {
            name: status
            for name, status in signal_review_map.items()
            if name not in current_set
        }
    else:
        current_review = dict(signal_review_map)
        unselected_current = {
            name: status
            for name, status in signal_review_map.items()
            if name not in selected_set
        }
        stored_out_of_scope = {}

    return {
        "selected_signal_review": selected_review,
        "current_session_signal_review": current_review,
        "selected_counts": _review_status_counts(selected_review),
        "current_session_counts": _review_status_counts(current_review),
        "stored_counts": _review_status_counts(signal_review_map),
        "unselected_current_signal_count": len(unselected_current),
        "unselected_current_signals": list(unselected_current)[:20],
        "stored_out_of_scope_signal_count": len(stored_out_of_scope),
        "stored_out_of_scope_signals": list(stored_out_of_scope)[:20],
        "readiness_scope": (
            "selected_signal_review"
            if selected_review
            else "current_session_signal_review"
        ),
    }


def _get_visible_signal_names(app_state: Any) -> List[str]:
    """Return authoritative signal names for user-facing snapshot sections."""
    if app_state is None:
        return []

    study_signals = _ordered_unique_strings(
        getattr(app_state, "all_study_signals", []),
    )
    if study_signals:
        return study_signals

    native_session_signals = getattr(app_state, "native_session_signals", None)
    if native_session_signals is not None:
        signals = getattr(native_session_signals, "signals", None)
        if isinstance(signals, dict):
            session_signal_names = _ordered_unique_strings(list(signals.keys()))
            if session_signal_names:
                return session_signal_names

    return _ordered_unique_strings(getattr(app_state, "selected_signals", []))


def _get_detection_assignment_scope_names(app_state: Any) -> List[str]:
    """Return signal names whose detection assignments are in the active scope."""

    visible = _get_visible_signal_names(app_state)
    study_selected = getattr(app_state, "study_selected_signals", None)
    if study_selected is not None:
        selected = _ordered_unique_strings(study_selected)
        return [name for name in visible if name in set(selected)]

    selected = _ordered_unique_strings(getattr(app_state, "selected_signals", []))
    if selected:
        return [name for name in visible if name in set(selected)]
    return visible


def _is_unfilled_builder_slot(study: Any, recording: Any) -> bool:
    """Return True only for design-built empty slots, not legacy no-source records."""
    return _shared_is_unfilled_builder_slot(study, recording)


def _cohort_path_for_participant(study: Any, participant_id: str | None) -> list[str]:
    """Return structural group labels for a participant, root to leaf."""
    if study is None or not participant_id:
        return []
    try:
        participant = getattr(study, "participants", {}).get(participant_id)
        if participant is None:
            return []
        groups = getattr(study, "groups", {}) or {}
        return group_path(groups, getattr(participant, "group_id", None))
    except Exception:
        logger.exception(
            "Failed to resolve cohort path for participant %s",
            participant_id,
        )
        return []


def _cohort_path_value(path: list[str]) -> str:
    return "/".join(path) if path else ""


def _signal_slot_summary(recording: Any) -> Dict[str, Any]:
    """Summarise declared design signal slots without materialising signals."""
    slots = getattr(recording, "signals", []) or []
    if not isinstance(slots, list):
        slots = []
    rows: list[dict[str, Any]] = []
    expected = 0
    bound = 0
    unmatched_expected: list[str] = []
    for slot in slots:
        role = str(getattr(slot, "role", "") or "")
        signal_id = str(getattr(slot, "signal_id", "") or "")
        is_expected = bool(getattr(slot, "expected", True))
        is_bound = bool(getattr(slot, "bound", False))
        if is_expected:
            expected += 1
        if is_bound:
            bound += 1
        elif is_expected:
            unmatched_expected.append(signal_id or role)
        rows.append({
            "role": role,
            "signal_id": signal_id,
            "expected": is_expected,
            "bound": is_bound,
        })

    return {
        "total": len(rows),
        "expected": expected,
        "bound": bound,
        "unmatched_expected": unmatched_expected,
        "slots": rows,
    }


def _slot_counts(recording: Any) -> dict[str, int]:
    summary = _signal_slot_summary(recording)
    return {
        "signal_slots_total": int(summary["total"]),
        "signal_slots_expected": int(summary["expected"]),
        "signal_slots_bound": int(summary["bound"]),
    }


def _count_all_recordings(study: Any) -> int:
    if study is None or not hasattr(study, "participants"):
        return 0
    total = 0
    try:
        for participant in getattr(study, "participants", {}).values():
            for session in getattr(participant, "sessions", {}).values():
                total += len(getattr(session, "recordings", []) or [])
    except Exception:
        logger.exception("Failed to count all study recordings")
        return 0
    return total


def _count_unfilled_builder_slots(study: Any) -> int:
    if study is None or not getattr(study, "preserve_empty_structure", False):
        return 0
    count = 0
    try:
        for participant in getattr(study, "participants", {}).values():
            for session in getattr(participant, "sessions", {}).values():
                for recording in getattr(session, "recordings", []) or []:
                    if _is_unfilled_builder_slot(study, recording):
                        count += 1
    except Exception:
        logger.exception("Failed to count unfilled builder slots")
        return 0
    return count


def _iter_study_recordings(study: Any):
    """Yield recordings that should be treated as real study data."""
    if study is None or not hasattr(study, "participants"):
        return
    participants = getattr(study, "participants", {})
    if not isinstance(participants, dict):
        return
    for participant in participants.values():
        sessions = getattr(participant, "sessions", {})
        if not isinstance(sessions, dict):
            continue
        for session in sessions.values():
            recordings = getattr(session, "recordings", [])
            if not isinstance(recordings, list):
                continue
            for recording in recordings:
                if _is_unfilled_builder_slot(study, recording):
                    continue
                yield recording


def _recording_id_in_loaded_study_scope(
    study: Any,
    study_recording_ids: set[str],
    recording_id: Any,
) -> bool:
    if study is None:
        return True
    return str(recording_id) in study_recording_ids


def _selected_detection_settings_map(
    app_state: Any,
    selected_signals: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Return effective detection settings for selected signals."""

    settings_by_signal: Dict[str, Dict[str, Any]] = {}
    getter = getattr(app_state, "get_signal_settings", None)
    if not callable(getter):
        return settings_by_signal
    for signal_name in selected_signals:
        signal_key = str(signal_name)
        try:
            settings = getter(signal_key, strict=True)
        except Exception:
            settings = None
            try:
                signal_profile_map = getattr(app_state, "signal_profile_map", {}) or {}
                profiles = getattr(app_state, "detection_profiles", {}) or {}
                profile_name = str(signal_profile_map.get(signal_key) or "Default")
                profile = (
                    profiles.get(profile_name)
                    if isinstance(profiles, dict)
                    else None
                )
                profile_settings = getattr(profile, "settings", profile)
                if isinstance(profile_settings, dict):
                    settings = dict(profile_settings)
            except Exception:
                settings = None
        if isinstance(settings, dict):
            settings_by_signal[signal_key] = dict(settings)
    return settings_by_signal


def _get_study_recording_ids_in_order(study: Any) -> list[str]:
    """Return recording IDs that actually belong to *study*, in study order."""
    recording_ids: list[str] = []
    seen: set[str] = set()
    if study is None or not hasattr(study, "participants"):
        return recording_ids

    try:
        for recording in _iter_study_recordings(study) or []:
            rec_id = getattr(recording, "id", "")
            if isinstance(rec_id, str) and rec_id and rec_id not in seen:
                recording_ids.append(rec_id)
                seen.add(rec_id)
    except Exception:
        logger.exception("Failed to enumerate study recording IDs")

    return recording_ids


def _get_study_recording_ids(study: Any) -> set[str]:
    """Return recording IDs that actually belong to *study*."""
    return set(_get_study_recording_ids_in_order(study))


def _count_real_recordings(study: Any) -> int:
    """Count recordings the user/AI should see — excludes designed-study slots.

    Reuses the slot-aware enumerator so counts match everywhere the AI reasons
    about study scope.
    """
    return len(_get_study_recording_ids_in_order(study))


def _build_pipeline_studio_ai_trace(
    app_state: Any,
    study: Any | None,
    *,
    mode: str = "advanced",
) -> tuple[Dict[str, Any] | None, str | None]:
    """Build the bounded Pipeline Studio trace used by AI contexts.

    The imported graph model is intentionally pure Python and Qt-free.  This
    keeps LLM/autonomy observations aligned with the visual workflow map
    without making the canvas an authoritative source of analysis results.
    """

    try:
        from nova_desktop.pipeline_studio.graph_model import (
            build_pipeline_ai_trace,
        )

        return (
            build_pipeline_ai_trace(app_state, study=study, mode=mode),
            None,
        )
    except Exception as exc:
        logger.warning(
            "Failed to build Pipeline Studio AI trace",
            exc_info=True,
        )
        return (
            {
                "schema_version": "pipeline_studio_ai_trace.v1",
                "available": False,
                "error": _format_exception_message(exc),
                "is_authoritative_analysis_record": False,
            },
            "Pipeline Studio workflow trace could not be generated: "
            + _format_exception_message(exc),
        )


def _serialize_segment_def(
    seg: Any,
    notes_map: Dict[str, str] | None = None,
) -> Dict[str, Any]:
    if hasattr(seg, "to_dict"):
        result = seg.to_dict()
    elif isinstance(seg, dict):
        result = dict(seg)
    else:
        result = {}
        for attr in ("id", "name", "start_sec", "stop_sec", "source", "tags"):
            if hasattr(seg, attr):
                val = getattr(seg, attr)
                if isinstance(val, tuple):
                    val = list(val)
                result[attr] = val
        if hasattr(seg, "duration_sec"):
            result["duration_sec"] = seg.duration_sec
    # Attach notes if available
    if notes_map:
        seg_id = result.get("id") or getattr(seg, "id", None)
        if seg_id and seg_id in notes_map:
            result["notes"] = notes_map[seg_id]
    return result


def _serialize_burden(burden: Dict[str, Any]) -> Dict[str, Any]:
    safe_keys = {
        "n_total", "n_original_finite", "n_removed", "n_interpolated",
        "n_remaining_nan", "pct_removed", "pct_interpolated",
        "max_consecutive_nan", "max_gap_sec", "max_gap_beats",
    }
    _FINITE_GUARDED_KEYS = {"pct_removed", "pct_interpolated"}
    result: Dict[str, Any] = {}
    for k, v in burden.items():
        if k not in safe_keys:
            continue
        if k in _FINITE_GUARDED_KEYS and isinstance(v, (int, float)):
            result[k] = v if math.isfinite(v) else None
        else:
            result[k] = v
    return result


def _serialize_qc_flags(
    qc_results: Any,
) -> tuple[Dict[str, Any], str | None]:
    if not qc_results:
        return {}, None
    if not isinstance(qc_results, dict):
        return {}, "QC results payload is invalid."
    flags = qc_results.get("flags")
    if flags is None:
        return {}, "QC results exist but the flags payload is missing."
    if not isinstance(flags, dict):
        return {}, "QC results flags payload is invalid."
    retained_flags, skipped_flags = split_retained_qc_flags(flags)
    warning = None
    if skipped_flags:
        warning = (
            "QC results contained non-review flag(s) that were omitted from "
            "the AI state snapshot: "
            + ", ".join(skipped_flags[:8])
            + ("; ..." if len(skipped_flags) > 8 else "")
        )
    return {"flags": retained_flags}, warning


def _qc_signal_coverage(qc_results: Any) -> tuple[set[str], str]:
    """Return signal IDs with QC coverage and the source of that evidence.

    Modern QC results store session-level boolean flags under ``flags`` and
    per-signal masks under ``beat_masks`` / ``check_masks``. Treat global
    boolean flags as QC status, not as per-signal coverage, and do not infer
    coverage from legacy signal-keyed ``flags`` payloads.
    """
    if not isinstance(qc_results, dict):
        return set(), "none"

    beat_masks = qc_results.get("beat_masks")
    if isinstance(beat_masks, dict) and beat_masks:
        return {
            str(signal_name)
            for signal_name in beat_masks.keys()
            if str(signal_name)
        }, "beat_masks"

    check_masks = qc_results.get("check_masks")
    if isinstance(check_masks, dict) and check_masks:
        covered = set()
        for signal_name, per_check in check_masks.items():
            if not isinstance(per_check, dict):
                continue
            retained = {
                str(check_name)
                for check_name in per_check
                if str(check_name) in _RETAINED_QC_CHECK_NAMES
            }
            if retained and str(signal_name):
                covered.add(str(signal_name))
        if covered:
            return covered, "check_masks"

    return set(), "none"


def _bool_mask_summary(mask: Any) -> dict[str, Any] | None:
    """Return compact count/run statistics for a QC mask-like object."""
    try:
        values = [bool(v) for v in mask]
    except TypeError:
        return None
    except Exception:
        logger.warning("Failed to summarize QC mask", exc_info=True)
        return None
    n_total = len(values)
    if n_total <= 0:
        return None
    n_flagged = sum(1 for v in values if v)
    longest = 0
    current = 0
    first_index = None
    last_index = None
    for idx, flagged in enumerate(values):
        if flagged:
            if first_index is None:
                first_index = idx
            last_index = idx
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return {
        "n_total": n_total,
        "n_flagged": n_flagged,
        "pct_flagged": round(n_flagged / n_total * 100, 3),
        "longest_contiguous_run": longest,
        "first_index": first_index,
        "last_index": last_index,
    }


def _finite_count(values: Any) -> int | None:
    """Count finite numeric values in an array-like object."""
    if values is None:
        return None
    try:
        iterator = iter(values)
    except TypeError:
        return None
    count = 0
    try:
        for value in iterator:
            try:
                if math.isfinite(float(value)):
                    count += 1
            except (TypeError, ValueError):
                continue
    except Exception:
        logger.warning("Failed to count finite signal values", exc_info=True)
        return None
    return count


def _finite_qc_validity_summary(
    values: Any,
    mask: Any,
) -> dict[str, Any] | None:
    """Count finite, QC-excluded, and post-QC-valid values on aligned samples."""
    if values is None or mask is None:
        return None
    try:
        value_list = list(values)
        mask_list = [bool(v) for v in mask]
    except TypeError:
        return None
    except Exception:
        logger.warning("Failed to summarize post-QC signal validity", exc_info=True)
        return None

    if len(mask_list) != len(value_list):
        return None

    n_finite = 0
    n_excluded_finite = 0
    n_valid = 0
    for value, flagged in zip(value_list, mask_list):
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = False
        if not finite:
            continue
        n_finite += 1
        if flagged:
            n_excluded_finite += 1
        else:
            n_valid += 1

    denominator = len(value_list)
    return {
        "n_finite_after_detection": n_finite,
        "n_excluded_by_qc": n_excluded_finite,
        "n_valid_for_segments": n_valid,
        "pct_valid_for_segments": (
            round(n_valid / denominator * 100, 3)
            if denominator
            else None
        ),
        "n_aligned_samples": min(len(value_list), len(mask_list)),
        "mask_length": len(mask_list),
        "length_mismatch": len(value_list) != len(mask_list),
    }


def _qc_missing_reason(
    snapshot: Dict[str, Any],
    signal_name: str,
    coverage_source: str,
) -> dict[str, Any]:
    """Return an AI-safe reason code for absent per-signal QC coverage."""
    category = _qc_category_name_from_snapshot(snapshot, signal_name)
    if category is None:
        reason_code = "unknown_signal_category"
        consequence = "Selected signal category is unknown; QC coverage cannot be interpreted."
        action = "Confirm signal registry mapping, then rerun QC if the signal should be checked."
    elif category in _QC_EXPECTED_CATEGORY_NAMES:
        reason_code = "qc_relevant_signal_not_in_beat_mask"
        consequence = "Selected QC-relevant signal lacks an explicit QC mask."
        action = (
            "Run QC Pipeline (F6) again before reviewing signals or computing "
            "segments."
        )
    else:
        reason_code = "no_qc_dispatch_rule_for_category"
        consequence = (
            "Physiogazing does not currently emit a per-signal QC mask for this "
            "selected signal category; review detection burden and waveform "
            "quality directly."
        )
        action = "Treat this as category-specific QC coverage missing, not as a clean QC pass."
    return {
        "signal": signal_name,
        "category": category or "UNKNOWN",
        "coverage_source": coverage_source,
        "reason_code": reason_code,
        "consequence": consequence,
        "recommended_action": action,
    }


_QC_EXPECTED_CATEGORY_NAMES = {
    "BP_SYSTOLIC",
    "BP_DIASTOLIC",
    "BP_MEAN",
    "PULSE_PRESSURE",
    "HEART_RATE",
    "IBI",
}

_RETAINED_QC_CHECK_NAMES = RETAINED_QC_CHECK_NAMES


def _qc_category_name_from_snapshot(
    snapshot: Dict[str, Any],
    signal_name: str,
) -> str | None:
    signals = snapshot.get("signals", {})
    categories = signals.get("categories", {}) if isinstance(signals, dict) else {}
    if isinstance(categories, dict):
        info = categories.get(signal_name)
        if isinstance(info, dict):
            category = str(info.get("category", "") or "").strip().upper()
            if category:
                return category
    return None


def _selected_qc_expected_from_snapshot(
    snapshot: Dict[str, Any],
    selected: List[str],
) -> List[str]:
    """Return selected signals that should have QC coverage in readiness text."""
    expected: List[str] = []
    for signal_name in selected:
        category = _qc_category_name_from_snapshot(snapshot, signal_name)
        if category is None or category in _QC_EXPECTED_CATEGORY_NAMES:
            expected.append(signal_name)
    return expected


def _column_name_for_signal_id(signal_name: str) -> str:
    return signal_name.split(":", 1)[1] if ":" in signal_name else signal_name


def _retained_qc_checks_for_signal(signal_name: str) -> set[str]:
    try:
        from nova_research.signal_registry import get_descriptor_by_column_or_alias
    except Exception as exc:
        _record_snapshot_degraded("retained_qc_checks", signal_name, exc)
        return set()
    desc = get_descriptor_by_column_or_alias(_column_name_for_signal_id(signal_name))
    checks = set(getattr(desc, "qc_checks", ()) or ()) if desc is not None else set()
    return checks & _RETAINED_QC_CHECK_NAMES


def _record_snapshot_degraded(section: str, detail: str, exc: Exception) -> None:
    """Make a degraded AI observation snapshot visible in logs + telemetry."""
    logger.warning(
        "AI state snapshot degraded: %s unavailable (%s)",
        section,
        type(exc).__name__,
    )
    diag.event(
        "ai.context.snapshot_degraded",
        {
            "section": section,
            "detail_summary": _private_snapshot_text(detail),
            "error_summary": _private_snapshot_text(exc),
            "error_class": type(exc).__name__,
        },
        level="warn",
    )


def _retained_qc_category_for_signal(signal_name: str) -> Any | None:
    if not _retained_qc_checks_for_signal(signal_name):
        return None
    try:
        from nova_research.signal_registry import get_descriptor_by_column_or_alias
    except Exception as exc:
        _record_snapshot_degraded("retained_qc_category", signal_name, exc)
        return None
    desc = get_descriptor_by_column_or_alias(_column_name_for_signal_id(signal_name))
    return getattr(desc, "category", None) if desc is not None else None


def _selected_retained_qc_expected(selected: List[str]) -> List[str]:
    return [
        signal_name
        for signal_name in selected
        if _retained_qc_checks_for_signal(signal_name)
    ]


def _split_qc_missing_coverage_items(
    missing_selected: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split missing QC coverage into workflow-blocking vs explicit N/A cases."""

    relevant_missing: list[dict[str, Any]] = []
    not_applicable: list[dict[str, Any]] = []
    if not isinstance(missing_selected, list):
        return relevant_missing, not_applicable
    for item in missing_selected:
        if not isinstance(item, dict):
            continue
        if item.get("reason_code") == "no_qc_dispatch_rule_for_category":
            not_applicable.append(item)
        else:
            relevant_missing.append(item)
    return relevant_missing, not_applicable


def _segment_times(seg_def: Dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Return start, stop, duration seconds for a serialized segment definition."""
    try:
        start = float(seg_def.get("start_sec"))
    except (TypeError, ValueError):
        start = None
    stop_raw = seg_def.get("stop_sec", seg_def.get("end_sec"))
    try:
        stop = float(stop_raw)
    except (TypeError, ValueError):
        stop = None
    duration = seg_def.get("duration_sec")
    try:
        duration_val = float(duration)
    except (TypeError, ValueError):
        duration_val = None
    if duration_val is None and start is not None and stop is not None:
        duration_val = stop - start
    return start, stop, duration_val


def _is_present(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return bool(value)


def _normalize_license(value: Any) -> tuple[bool, str | None]:
    raw = str(value or "").strip()
    if not raw:
        return False, None
    token = raw.lower().replace("_", "-").replace(".", "-")
    token = token.replace("creative-commons-", "cc-")
    valid_tokens = {
        "cc0",
        "cc-by-4-0",
        "cc-by-sa-4-0",
        "cc-by-nc-4-0",
        "cc-by-nc-sa-4-0",
        "mit",
        "apache-2-0",
        "bsd-2-clause",
        "bsd-3-clause",
    }
    if token in valid_tokens:
        return True, None
    if token in {"cc-by-04", "cc-by-40", "ccby-4-0", "cc-by4-0"}:
        return False, "CC-BY-4.0"
    if token.startswith("cc-by"):
        return False, "CC-BY-4.0"
    return False, None


def _build_bids_validation(
    bids_metadata: Dict[str, Any],
) -> Dict[str, Any]:
    """Expose BIDS metadata presence and simple syntax checks."""
    required_fixes = {
        "dataset_name": "Add a human-readable dataset name.",
        "description": "Add a dataset-level scientific description.",
        "license": "Add a valid dataset license, for example CC-BY-4.0.",
        "authors": "Add at least one dataset author.",
    }
    required = {}
    for field_name, fix in required_fixes.items():
        value = bids_metadata.get(field_name)
        required[field_name] = {
            "present": _is_present(value),
            "value": value,
            "recommended_fix": None if _is_present(value) else fix,
        }
    license_valid, license_suggestion = _normalize_license(
        bids_metadata.get("license"),
    )
    required["license"]["valid"] = (
        license_valid if required["license"]["present"] else False
    )
    required["license"]["normalized_suggestion"] = license_suggestion

    recommended_names = [
        "task_name",
        "task_description",
        "doi",
        "how_to_cite",
        "keywords",
        "funding",
        "ethics_approval",
        "consent_statement",
        "institution_name",
        "repo_url",
        "data_access",
    ]
    recommended = {
        field_name: {
            "present": _is_present(bids_metadata.get(field_name)),
            "value": bids_metadata.get(field_name),
        }
        for field_name in recommended_names
    }
    return {
        "bids_version": bids_metadata.get("bids_version", ""),
        "required": required,
        "required_complete": all(
            item["present"] and (item.get("valid", True) is not False)
            for item in required.values()
        ),
        "recommended": recommended,
        "recommended_complete": all(
            item["present"] for item in recommended.values()
        ),
    }


def _build_task_label_diagnostics(
    bids_metadata: Dict[str, Any],
    current_session: Any,
) -> Dict[str, Any]:
    bids_task = str(bids_metadata.get("task_name", "") or "").strip()
    session_task = ""
    if isinstance(current_session, dict):
        session_task = str(current_session.get("task_label", "") or "").strip()
    if session_task:
        effective = session_task
        source = "current_session.task_label"
        fallback_used = False
    elif bids_task:
        effective = bids_task
        source = "bids_metadata.task_name"
        fallback_used = False
    else:
        effective = "task-unknown"
        source = "fallback"
        fallback_used = True
    return {
        "bids_task_name": bids_task,
        "current_session_task_label": session_task,
        "effective_task_label_for_export": effective,
        "source": source,
        "fallback_used": fallback_used,
    }


def _filter_bids_recording_readiness(
    readiness: Dict[str, Any],
    *,
    scope: str,
    mode: str,
    active_recording_id: str | None,
) -> Dict[str, Any]:
    """Keep BIDS readiness detailed for export/study reports, compact for chat."""

    if scope in {"study", "export"} or mode == "forensic":
        return readiness

    active_id = str(active_recording_id or "").strip()
    if not active_id:
        compact = dict(readiness)
        compact["recordings"] = []
        return compact

    recordings = [
        row for row in readiness.get("recordings", []) or []
        if isinstance(row, dict) and row.get("recording_id") == active_id
    ]

    def _filter_issues(key: str) -> list[dict[str, Any]]:
        return [
            issue for issue in readiness.get(key, []) or []
            if isinstance(issue, dict) and issue.get("recording_id") == active_id
        ]

    sampling_issues = _filter_issues("sampling_frequency_issues")
    task_fallbacks = _filter_issues("task_label_fallbacks")
    filename_warnings = _filter_issues("filename_warnings")
    blocking_issues = [
        issue for issue in readiness.get("blocking_issues", []) or []
        if isinstance(issue, dict) and issue.get("recording_id") == active_id
    ]
    # Compact chat/recording snapshots only need blockers plus counts.  The
    # full per-recording table remains available in study/export/forensic
    # scopes, where token budget and report purpose justify the detail.
    return {
        **readiness,
        "total_recordings": len(recordings),
        "recordings": [],
        "sampling_frequency_complete": not sampling_issues,
        "sampling_frequency_present_count": len(recordings) - len(sampling_issues),
        "sampling_frequency_issue_count": len(sampling_issues),
        "sampling_frequency_issues": sampling_issues,
        "task_label_fallback_count": len(task_fallbacks),
        "task_label_fallbacks": [],
        "filename_warning_count": len(filename_warnings),
        "filename_warnings": [],
        "blocking_issue_count": len(blocking_issues),
        "blocking_issues": blocking_issues,
    }


def _bids_recording_readiness_counts(
    readiness: Dict[str, Any],
) -> Dict[str, Any]:
    """Return a compact count-only view for nested validation blocks."""

    keys = (
        "total_recordings",
        "sampling_frequency_complete",
        "sampling_frequency_present_count",
        "sampling_frequency_issue_count",
        "task_label_fallback_count",
        "filename_warning_count",
        "blocking_issue_count",
        "owner_locations",
    )
    return {key: readiness.get(key) for key in keys if key in readiness}


def _build_scope_summary(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Make current-recording vs study scope explicit for LLM readers."""
    study_summary = snapshot.get("study_summary", {})
    export_preflight = snapshot.get("export_preflight", {})
    current_session = snapshot.get("current_session")
    current_recording = (
        current_session.get("recording_id")
        if isinstance(current_session, dict)
        else None
    )
    total = int(
        study_summary.get(
            "total_recordings",
            export_preflight.get("total_recordings", 0),
        )
        or 0
    )
    return {
        "requested_scope": snapshot.get("scope", "recording"),
        "current_recording_in_focus": current_recording,
        "current_recording_is_representative_of_study": (
            True if total <= 1 else False
        ),
        "study_recordings_total": total,
        "study_recordings_with_qc": int(export_preflight.get("qc_run", 0) or 0),
        "study_recordings_with_segment_results": int(
            export_preflight.get("analyzed", 0) or 0
        ),
        "study_recordings_approved": int(
            study_summary.get(
                "approved_recordings",
                export_preflight.get("approved", 0),
            )
            or 0
        ),
        "instruction": (
            "Do not generalize current_session QC, burden, or segment values "
            "to the whole study unless study-level rollups explicitly provide them."
        ),
    }


def _build_segment_qc_readiness(
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    segments = snapshot.get("segments", {})
    if not isinstance(segments, dict):
        return {}
    definitions = segments.get("definitions", []) or []
    results_summary = segments.get("results_summary", {}) or {}
    config = segments.get("config", {}) or {}
    min_freq = float(config.get("min_freq_duration_sec", 300.0) or 300.0)
    computed_any = bool(segments.get("computed"))
    stale = bool(segments.get("has_edits_since_computation"))
    readiness: Dict[str, Any] = {}
    for seg_def in definitions:
        if not isinstance(seg_def, dict):
            continue
        name = str(seg_def.get("name", "unnamed") or "unnamed")
        start, stop, duration = _segment_times(seg_def)
        seg_result = results_summary.get(name) if isinstance(results_summary, dict) else None
        result_available = computed_any and not stale and isinstance(seg_result, dict)
        entry: Dict[str, Any] = {
            "start_sec": start,
            "stop_sec": stop,
            "duration_sec": duration,
            "computed": result_available,
            "frequency_eligible_by_duration": (
                bool(duration is not None and duration >= min_freq)
            ),
            "minimum_duration_sec": min_freq,
            "qc_status": "stale" if stale else ("computed" if result_available else "not_computed"),
        }
        if not result_available:
            entry["valid_after_qc"] = {
                "available": False,
                "reason": (
                    "segment_results_stale"
                    if stale
                    else "segment_results_not_computed"
                ),
            }
        else:
            entry["valid_after_qc"] = {
                "available": True,
                "n_valid": seg_result.get("n_valid"),
                "pct_valid": seg_result.get("pct_valid"),
                "n_excluded": seg_result.get("n_excluded"),
                "pct_excluded": seg_result.get("pct_excluded"),
                "freq_eligible": any(
                    isinstance(value, dict) and value.get("freq_eligible") is True
                    for value in seg_result.values()
                ),
                "stationarity_checked": any(
                    isinstance(value, dict)
                    and any("stationarity" in str(key) for key in value)
                    for value in seg_result.values()
                ),
            }
        readiness[name] = entry
    return readiness


def _build_derived_signal_provenance(
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    signals = snapshot.get("signals", {})
    categories = signals.get("categories", {}) if isinstance(signals, dict) else {}
    selected = signals.get("selected", []) if isinstance(signals, dict) else []
    qc_coverage = snapshot.get("qc", {}).get("signal_coverage", {})
    covered = set(qc_coverage.get("signals", []) if isinstance(qc_coverage, dict) else [])
    missing = {
        item.get("signal"): item
        for item in qc_coverage.get("missing_selected", [])
        if isinstance(item, dict)
    } if isinstance(qc_coverage, dict) else {}
    provenance: Dict[str, Any] = {}
    for signal_name in selected:
        info = categories.get(signal_name, {}) if isinstance(categories, dict) else {}
        category = str(info.get("category", "") or "").upper()
        source_tag = str(info.get("source_tag", "") or "")
        if category == "BAROREFLEX":
            provenance[signal_name] = {
                "computed_by": "source_device_or_import",
                "algorithm": "unknown",
                "method_family": None,
                "caveat": (
                    "BRS method is not recoverable from the imported signal; "
                    "report as source-system BRS unless device metadata provides the algorithm."
                ),
                "source_tag": source_tag,
                "qc_coverage": "present" if signal_name in covered else "missing",
                "qc_missing_reason": missing.get(signal_name, {}).get("reason_code"),
            }
        elif category == "VASCULAR_RESISTANCE_INDEX":
            provenance[signal_name] = {
                "computed_by": "source_device_or_import",
                "dependencies": ["MAP", "CO_or_CI", "BSA"],
                "unit_convention": info.get("unit", ""),
                "qc_dependency": {
                    "inherits_bp_hr_quality": True,
                    "qc_coverage": "present" if signal_name in covered else "missing",
                    "qc_missing_reason": missing.get(signal_name, {}).get("reason_code"),
                },
                "source_tag": source_tag,
            }
    return provenance


def _marker_time_value(row: Any) -> float | None:
    for key in ("Time(sec)", "time_sec", "time", "timestamp", "start_sec"):
        try:
            value = row.get(key)
        except Exception:
            value = None
        try:
            if value is not None:
                return float(value)
        except (AttributeError, TypeError, ValueError):
            continue
    return None


def _marker_label_value(row: Any) -> str:
    for key in ("Label", "label", "name", "text"):
        try:
            value = row.get(key)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            return str(value)
    return ""


def _segment_mask_overlap(
    mask: Any,
    x_time_sec: Any,
    seg_defs: List[Dict[str, Any]],
    *,
    source: str = "",
    source_delays: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    return segment_mask_overlap(
        mask, x_time_sec, seg_defs, source_tag=source, source_delays=source_delays,
    )


def _build_marker_segment_overlap(
    markers_df: Any,
    seg_defs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if markers_df is None or not hasattr(markers_df, "iterrows") or not seg_defs:
        return {}
    rows = []
    try:
        iterator = markers_df.iterrows()
    except Exception as exc:
        _record_snapshot_degraded("marker_segment_overlap", "markers_df", exc)
        return {}
    for _, row in iterator:
        time_sec = _marker_time_value(row)
        label = _marker_label_value(row)
        if time_sec is None:
            continue
        rows.append({"time_sec": time_sec, "label": label})
    if not rows:
        return {}
    overlap: Dict[str, Any] = {}
    for seg_def in seg_defs:
        if not isinstance(seg_def, dict):
            continue
        name = str(seg_def.get("name", "unnamed") or "unnamed")
        start, stop, _duration = _segment_times(seg_def)
        if start is None or stop is None:
            continue
        inside = [
            marker for marker in rows
            if start <= marker["time_sec"] < stop
        ]
        overlap[name] = {
            "markers_inside": inside[:20],
            "marker_count": len(inside),
            "physiocal_events_inside": sum(
                1 for marker in inside
                if "physiocal" in marker["label"].lower()
                or "bracal" in marker["label"].lower()
            ),
            "armcuff_events_inside": sum(
                1 for marker in inside
                if "armcuff" in marker["label"].lower()
            ),
        }
    return overlap


def _build_manual_edit_summary(
    *,
    active_recording_id: str,
    recordings_with_manual_edits: set[str],
    undo_stack: List[Any],
    seg_defs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    affected_signals: list[str] = []
    edit_times: list[float] = []
    latest_edit_at = None
    for entry in undo_stack:
        if not isinstance(entry, dict):
            continue
        signal = entry.get("signal") or entry.get("signal_id")
        if isinstance(signal, str) and signal and signal not in affected_signals:
            affected_signals.append(signal)
        timestamp = entry.get("timestamp")
        if isinstance(timestamp, str) and timestamp:
            latest_edit_at = timestamp
        for key in ("time_sec", "x_time_sec", "start_sec"):
            try:
                value = entry.get(key)
            except Exception:
                value = None
            try:
                if value is not None:
                    edit_times.append(float(value))
                    break
            except (TypeError, ValueError):
                continue

    affected_segments: Dict[str, int | None] = {}
    if edit_times:
        for seg_def in seg_defs:
            if not isinstance(seg_def, dict):
                continue
            name = str(seg_def.get("name", "unnamed") or "unnamed")
            start, stop, _duration = _segment_times(seg_def)
            if start is None or stop is None:
                affected_segments[name] = None
                continue
            affected_segments[name] = sum(1 for t in edit_times if start <= t < stop)

    return {
        "recordings_with_edits": sorted(recordings_with_manual_edits),
        "current_recording": {
            "recording_id": active_recording_id,
            "has_edits": active_recording_id in recordings_with_manual_edits
            or bool(undo_stack),
            "n_edit_operations": len(undo_stack),
            "affected_signals": affected_signals,
            "affected_segments": affected_segments,
            "latest_edit_at": latest_edit_at,
        },
    }


def _build_methods_text_status(
    safe_context: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    methods_text = safe_context.get("methods_text")
    generation_failed = _is_artifact_generation_failure(
        methods_text,
        label="Methods",
    )
    segments = snapshot.get("segments", {})
    qc_coverage = snapshot.get("qc", {}).get("signal_coverage", {})
    stale_reasons: list[str] = []
    if isinstance(segments, dict):
        if segments.get("definitions") and not segments.get("computed"):
            stale_reasons.append("segment_results_not_computed")
        if segments.get("has_edits_since_computation"):
            stale_reasons.append("segment_results_stale_after_edits")
    relevant_missing_qc: list[dict[str, Any]] = []
    if isinstance(qc_coverage, dict):
        relevant_missing_qc = list(
            qc_coverage.get("missing_qc_relevant_selected") or []
        )
        if not relevant_missing_qc:
            relevant_missing_qc, _ = _split_qc_missing_coverage_items(
                qc_coverage.get("missing_selected", []),
            )
    if relevant_missing_qc:
        stale_reasons.append("qc_missing_selected_signal_coverage")
    present = bool(methods_text) and not generation_failed
    return {
        "present": present,
        "generation_failed": generation_failed,
        "generated_at": safe_context.get("methods_text_generated_at"),
        "source": "artifact/methods_emitter" if present else None,
        "current_for_snapshot": present and not stale_reasons,
        "stale_reason": "; ".join(stale_reasons) if present and stale_reasons else None,
        "failure_reason": str(methods_text) if generation_failed else None,
    }


def _build_artifact_freshness(
    snapshot: Dict[str, Any],
    safe_context: Dict[str, Any],
) -> Dict[str, Any]:
    detection_results = snapshot.get("detection", {}).get("results", {})
    qc = snapshot.get("qc", {})
    qc_coverage = qc.get("signal_coverage", {}) if isinstance(qc, dict) else {}
    missing_qc: list[dict[str, Any]] = []
    not_applicable_qc: list[dict[str, Any]] = []
    if isinstance(qc_coverage, dict):
        missing_qc = list(qc_coverage.get("missing_qc_relevant_selected") or [])
        not_applicable_qc = list(qc_coverage.get("not_applicable_selected") or [])
        if not missing_qc and not not_applicable_qc:
            missing_qc, not_applicable_qc = _split_qc_missing_coverage_items(
                qc_coverage.get("missing_selected", []),
            )
    segments = snapshot.get("segments", {})
    segment_defs = segments.get("definitions", []) if isinstance(segments, dict) else []
    segment_computed = bool(segments.get("computed")) if isinstance(segments, dict) else False
    segment_stale = bool(
        segments.get("has_edits_since_computation")
    ) if isinstance(segments, dict) else False
    export_blocked = bool(segment_defs and (not segment_computed or segment_stale))
    return {
        "detection": {
            "computed_at": safe_context.get("detection_computed_at"),
            "config_hash": safe_context.get("detection_config_hash"),
            "current": bool(detection_results),
            "stale_reason": None if detection_results else "detection_results_missing",
        },
        "qc": {
            "computed_at": safe_context.get("qc_computed_at"),
            "current": bool(qc.get("flags")) and not bool(missing_qc),
            "invalidated_at": safe_context.get("qc_invalidated_at"),
            "invalidated_by": (
                "missing_selected_signal_coverage"
                if missing_qc
                else safe_context.get("qc_invalidated_by")
            ),
            "missing_selected_signals": [
                item.get("signal")
                for item in missing_qc
                if isinstance(item, dict) and item.get("signal")
            ],
            "not_applicable_selected_signals": [
                item.get("signal")
                for item in not_applicable_qc
                if isinstance(item, dict) and item.get("signal")
            ],
            "stale_reason": (
                "missing_selected_signal_coverage"
                if missing_qc
                else (None if qc.get("flags") else "qc_results_missing")
            ),
        },
        "segment_results": {
            "computed_at": safe_context.get("segment_results_computed_at"),
            "current": segment_computed and not segment_stale,
            "stale_reason": (
                "not_computed_after_segment_definition"
                if segment_defs and not segment_computed
                else (
                    "manual_edits_or_upstream_changes_after_computation"
                    if segment_stale
                    else None
                )
            ),
        },
        "export": {
            "status": "blocked" if export_blocked else "not_run",
            "reason": (
                "segment_results_not_current"
                if export_blocked
                else None
            ),
        },
    }


def _build_internal_consistency_check(
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    conflicts: list[dict[str, Any]] = []
    methods_status = snapshot.get("methods_text", {})
    missing_context = [
        str(item) for item in snapshot.get("missing_context", []) or []
    ]
    if (
        isinstance(methods_status, dict)
        and methods_status.get("present")
        and any("Methods text has not been generated" in item for item in missing_context)
    ):
        conflicts.append({
            "id": "methods_text_presence_conflict",
            "severity": "critical",
            "live_state": "methods_text.present=true",
            "artifact_claim": "missing_context says methods text has not been generated",
            "recommended_resolution": "filter contradictory missing-context warning for prompt rendering",
        })

    artifact_freshness = snapshot.get("artifact_freshness", {})
    export_status = (
        artifact_freshness.get("export", {}).get("status")
        if isinstance(artifact_freshness, dict)
        else None
    )
    provenance_text = str(snapshot.get("provenance_text", "") or "")
    if export_status == "blocked" and "Data export  OK  DONE" in provenance_text:
        conflicts.append({
            "id": "provenance_export_vs_export_gate",
            "severity": "critical",
            "live_state": "export blocked",
            "artifact_claim": "Data export OK DONE",
            "recommended_resolution": "use blocked-export provenance status",
        })

    tier1 = snapshot.get("tier1_applicability", {})
    if (
        isinstance(tier1, dict)
        and tier1.get("applicable") is False
        and "Tier 1 raw-waveform processing applied" in provenance_text
    ):
        conflicts.append({
            "id": "tier1_artifact_vs_tier1_state",
            "severity": "major",
            "live_state": "tier1 not applicable",
            "artifact_claim": "raw-waveform Tier 1 processing applied",
            "recommended_resolution": "omit Tier 1 section or mark not applicable",
        })

    return {
        "status": "fail" if conflicts else "pass",
        "conflicts": conflicts,
    }


def _build_source_file_provenance(
    study: Any,
    recording_obj: Any,
    *,
    redact_paths: bool,
) -> Dict[str, Any]:
    prompt_sources = _source_files_for_prompt(study)
    current_source_count = (
        len(getattr(recording_obj, "source_paths", []) or [])
        if recording_obj is not None
        else 0
    )
    study_source_count = 0
    if study is not None and hasattr(study, "participants"):
        try:
            study_source_count = sum(
                len(getattr(rec, "source_paths", []) or [])
                for rec in _iter_study_recordings(study) or []
            )
        except Exception:
            study_source_count = 0
    expected = study_source_count or current_source_count
    return {
        "snapshot_current_source_file_count": current_source_count,
        "snapshot_study_source_file_count": study_source_count,
        "provenance_source_file_count": len(prompt_sources),
        "consistent": (
            True
            if redact_paths
            else (len(prompt_sources) == expected if expected else True)
        ),
        "source_files_redacted": bool(redact_paths),
        "redaction_reason": "path redaction requested" if redact_paths else None,
        "action": (
            "regenerate provenance or mark source-file list redacted"
            if not redact_paths and expected and len(prompt_sources) != expected
            else None
        ),
    }


def _build_references_block() -> Dict[str, Any]:
    return {
        "references": [
            {
                "id": "task_force_1996",
                "apa": (
                    "Task Force of the European Society of Cardiology and the "
                    "North American Society of Pacing and Electrophysiology. "
                    "(1996). Heart rate variability: Standards of measurement, "
                    "physiological interpretation and clinical use. Circulation, "
                    "93(5), 1043-1065."
                ),
                "used_for": [
                    "short-record_HRV_band_context_adapted_for_PRV",
                    "five-minute_short-term_recording_context",
                ],
            },
            {
                "id": "li_2009",
                "apa": (
                    "Li, Q., Mark, R. G., & Clifford, G. D. (2009). Artificial "
                    "arterial blood pressure artifact models and an evaluation "
                    "of a robust blood pressure and heart rate estimator. "
                    "BioMedical Engineering OnLine, 8, 13. "
                    "doi:10.1186/1475-925X-8-13"
                ),
                "used_for": [
                    "specified_jSQI_range_and_difference_criteria",
                ],
            },
            {
                "id": "hampel_1974",
                "apa": (
                    "Hampel, F. R. (1974). The influence curve and its role "
                    "in robust estimation. Journal of the American Statistical "
                    "Association, 69(346), 383-393."
                ),
                "used_for": ["robust_hampel_filter"],
            },
            {
                "id": "mena_2005",
                "apa": (
                    "Mena, L. J., et al. (2005). A reliable index for the "
                    "prognostic significance of blood pressure variability. "
                    "Journal of Hypertension, 23(3), 505-511."
                ),
                "used_for": ["average_real_variability"],
            },
        ],
        "threshold_origin": {
            "detection_default_mad_threshold": "Physiogazing default, not Task Force",
            "frequency_bands": (
                "PRV adapts Task Force 1996 short-record HRV edges; BPV uses "
                "the Maestri/Finometer convention"
            ),
            "frequency_duration_floor": (
                "Resolved SegmentConfig software gate (default 300 s); passing "
                "is eligibility, not validation of spectral reliability"
            ),
            "bp_range_thresholds": (
                "Specified jSQI criteria trace to Li et al. 2009; remaining "
                "bounds are explicit Physiogazing adaptations or heuristics"
            ),
            "hampel_qc_window_threshold": "Physiogazing QC configuration",
        },
    }


def _build_readiness_rollup(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    blockers = snapshot.get("llm_safe_summary", {}).get("current_blockers", [])
    blocker_ids = [
        item.get("id")
        for item in blockers
        if isinstance(item, dict) and item.get("id")
    ]
    bids = snapshot.get("export_readiness", {})
    bids_missing = []
    if isinstance(bids, dict):
        bids_missing = [
            name for name, present in (bids.get("bids_required_fields", {}) or {}).items()
            if not present
        ]
    workflow_blockers = [
        bid for bid in blocker_ids
        if bid in {
            "qc_missing_selected_signal_coverage",
            "segment_results_not_computed",
            "segment_results_stale_after_edits",
            "segments_not_defined",
        }
    ]
    scientific_blockers = [
        bid for bid in blocker_ids
        if bid in {
            "qc_missing_selected_signal_coverage",
            "selected_signal_category_has_no_qc_dispatch_rule",
            "segment_results_not_computed",
            "segment_results_stale_after_edits",
        }
    ]
    export_blockers = list(workflow_blockers)
    if bids_missing:
        export_blockers.append("bids_required_metadata_missing")
    return {
        "workflow_completeness": {
            "status": "incomplete" if workflow_blockers else "complete_or_ready",
            "blockers": workflow_blockers,
        },
        "scientific_interpretability": {
            "status": "provisional" if scientific_blockers else "reviewable",
            "blockers": scientific_blockers,
        },
        "export_reproducibility": {
            "status": "incomplete" if export_blockers else "complete_or_ready",
            "blockers": export_blockers,
            "bids_required_missing": bids_missing,
        },
    }


def _build_report_header(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    current_session = snapshot.get("current_session")
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "report_schema_version": "llm_guidance_snapshot.v2",
        "research_preview": True,
        "scope": snapshot.get("scope", "recording"),
        "current_recording": (
            current_session.get("recording_id")
            if isinstance(current_session, dict)
            else None
        ),
    }


def _build_authoritative_state_summary(
    snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    artifact_freshness = snapshot.get("artifact_freshness", {})
    qc_freshness = (
        artifact_freshness.get("qc", {})
        if isinstance(artifact_freshness, dict)
        else {}
    )
    qc_evidence_current = bool(qc_freshness.get("current", False))
    blockers = snapshot.get("llm_safe_summary", {}).get("current_blockers", [])
    summary = {
        "pipeline_stage": snapshot.get("pipeline_stage"),
        "export_status": (
            artifact_freshness.get("export", {}).get("status")
            if isinstance(artifact_freshness, dict)
            else None
        ),
        "active_operation": snapshot.get("active_operation"),
        "qc_evidence_current": qc_evidence_current,
        "reason_qc_evidence_not_current": (
            None
            if qc_evidence_current
            else (qc_freshness.get("stale_reason") or "QC evidence is not current")
        ),
        "current_blockers": blockers,
    }
    return summary


def _serialize_detection_profile(
    profile: Any,
    *,
    label: str = "Detection profile",
) -> tuple[Dict[str, Any], str | None]:
    if profile is None:
        return {}, f"{label} is missing."
    if hasattr(profile, "settings"):
        settings = getattr(profile, "settings", None)
        if settings is None:
            return {}, f"{label} settings are invalid."
        try:
            return dict(settings), None
        except Exception as exc:
            return (
                {},
                f"{label} is invalid ({_format_exception_message(exc)}).",
            )
    if isinstance(profile, dict):
        return dict(profile), None
    return {}, f"{label} is invalid."


def _serialize_bids_metadata(
    bids: Any,
) -> tuple[Dict[str, Any], str | None]:
    if bids is None:
        return {}, "Study BIDS metadata is missing."
    if isinstance(bids, dict):
        return dict(bids), None
    try:
        return asdict(bids), None
    except Exception as exc:
        return (
            {},
            "Study BIDS metadata is invalid "
            f"({_format_exception_message(exc)}).",
        )


def _serialize_config_object(
    config: Any,
    *,
    label: str,
) -> tuple[Dict[str, Any], str | None]:
    if config is None:
        return {}, f"{label} is missing."
    if isinstance(config, dict):
        return dict(config), None
    if not hasattr(config, "to_dict"):
        return {}, f"{label} is invalid."
    try:
        payload = config.to_dict()
    except Exception as exc:
        return (
            {},
            f"{label} is invalid ({_format_exception_message(exc)}).",
        )
    if not isinstance(payload, dict):
        return {}, f"{label} serialised to an invalid payload."
    return dict(payload), None


def _serialize_string_status_map(
    value: Any,
    *,
    label: str,
) -> tuple[Dict[str, str], str | None]:
    if value is None:
        return {}, None
    if not isinstance(value, dict):
        return {}, f"{label} is invalid."

    normalized: Dict[str, str] = {}
    skipped = 0
    for key, status in value.items():
        if not isinstance(key, str) or not key:
            skipped += 1
            continue
        if not isinstance(status, str):
            skipped += 1
            continue
        normalized[str(key)] = str(status)

    if skipped:
        return (
            normalized,
            f"{label} contained {skipped} invalid entr"
            f"{'ies' if skipped != 1 else 'y'} that were ignored.",
        )
    return normalized, None


def _serialize_string_id_set(
    value: Any,
    *,
    label: str,
) -> tuple[set[str], str | None]:
    if value is None:
        return set(), None
    if not isinstance(value, (list, tuple, set)):
        return set(), f"{label} is invalid."

    normalized: set[str] = set()
    skipped = 0
    for item in value:
        if not isinstance(item, str) or not item:
            skipped += 1
            continue
        normalized.add(str(item))

    if skipped:
        return (
            normalized,
            f"{label} contained {skipped} invalid entr"
            f"{'ies' if skipped != 1 else 'y'} that were ignored.",
        )
    return normalized, None


def _serialize_session_signal_reviews(
    value: Any,
) -> tuple[Dict[str, Dict[str, str]], str | None]:
    if value is None:
        return {}, None
    if not isinstance(value, dict):
        return {}, "Per-recording session signal reviews are invalid."

    normalized: Dict[str, Dict[str, str]] = {}
    skipped = 0
    for recording_id, review_map in value.items():
        if not isinstance(recording_id, str) or not recording_id:
            skipped += 1
            continue
        if not isinstance(review_map, dict):
            skipped += 1
            continue
        filtered: Dict[str, str] = {}
        for signal_id, status in review_map.items():
            if not isinstance(signal_id, str) or not signal_id:
                skipped += 1
                continue
            if not isinstance(status, str):
                skipped += 1
                continue
            filtered[str(signal_id)] = str(status)
        if filtered:
            normalized[str(recording_id)] = filtered

    if skipped:
        return (
            normalized,
            "Per-recording session signal reviews contained "
            f"{skipped} invalid entr{'ies' if skipped != 1 else 'y'} "
            "that were ignored.",
        )
    return normalized, None


def _serialize_history_stack(
    value: Any,
    *,
    label: str,
) -> tuple[List[Any], str | None]:
    if value is None:
        return [], None
    if not isinstance(value, list):
        return [], f"{label} is invalid."
    return list(value), None


def _format_artifact_generation_failure(
    label: str,
    exc: Exception,
    *,
    safe_detail: str = "",
) -> str:
    detail = f" {safe_detail.strip()}" if safe_detail.strip() else ""
    return (
        f"{label} generation failed inside Physiogazing: "
        f"{_format_exception_message(exc)}.{detail} "
        "Treat this artifact as unavailable rather than as actual study output."
    )


def _is_artifact_generation_failure(value: Any, *, label: str | None = None) -> bool:
    """Return True when *value* is a prompt artifact failure placeholder."""
    text = str(value or "")
    if label:
        return f"{label} generation failed inside Physiogazing" in text
    return "generation failed inside Physiogazing" in text


def _build_tier1_prompt_artifact_failure(
    label: str,
    readiness: Dict[str, Any],
) -> str:
    blocking_errors = [
        str(message).strip()
        for message in readiness.get("blocking_errors", []) or []
        if str(message).strip()
    ]
    detail = " ".join(blocking_errors)
    if not detail:
        detail = str(readiness.get("detail", "") or "").strip()
    if not detail:
        detail = "Tier 1 processing truth for the current study could not be confirmed."
    missing_inventory_count = len(
        readiness.get("tier1_recordings_missing_inventory", []) or []
    )
    missing_provenance_count = int(
        readiness.get("tier1_recordings_missing_provenance_count", 0) or 0
    )
    readiness_detail = str(readiness.get("detail", "") or "")
    if missing_inventory_count:
        safe_detail = (
            "Tier 1 raw-signal inventory is unknown for one or more "
            "recordings. Load those recordings before exporting analytical "
            "data."
        )
    elif "coverage could not be resolved" in readiness_detail:
        safe_detail = (
            "Tier 1 settings provenance coverage could not be resolved. "
            "Refresh the study state before exporting analytical data."
        )
    elif "coverage is incomplete" in readiness_detail:
        safe_detail = (
            "Tier 1 settings provenance coverage is incomplete. Rebuild the "
            "Tier 1 settings report before exporting analytical data."
        )
    elif missing_provenance_count:
        safe_detail = (
            "Tier 1 settings provenance is missing for one or more raw-signal "
            "recordings. Re-run Tier 1 before exporting analytical data."
        )
    else:
        safe_detail = (
            "Tier 1 processing truth for the current study could not be "
            "confirmed."
        )
    exc = RuntimeError(safe_detail)
    logger.warning(
        "Blocked %s generation for prompt because Tier 1 readiness failed: %s",
        label.lower(),
        detail,
    )
    return _format_artifact_generation_failure(
        label,
        exc,
        safe_detail=safe_detail,
    )


def _resolve_prompt_tier1_artifact_inputs(
    app_state: Any,
    study: Any,
    *,
    include_manual_edits: bool = False,
) -> tuple[Dict[str, Any] | None, Dict[str, Any] | None, Dict[str, Any]]:
    """Return Tier 1 prompt-artifact inputs plus shared readiness truth."""
    study_recording_ids = sorted(_get_study_recording_ids(study))

    tier1_settings_report = None
    tier1_report_builder = getattr(
        app_state,
        "build_tier1_settings_report",
        None,
    )
    if callable(tier1_report_builder):
        if study_recording_ids:
            tier1_settings_report = tier1_report_builder(
                recording_ids=study_recording_ids,
            )
        else:
            tier1_settings_report = tier1_report_builder()

    tier1_signal_inventory = None
    tier1_inventory_getter = getattr(
        app_state,
        "get_all_recording_tier1_signal_inventory",
        None,
    )
    if callable(tier1_inventory_getter):
        tier1_signal_inventory = tier1_inventory_getter()

    tier1_readiness = build_tier1_study_export_readiness(
        study=study,
        tier1_settings_report=tier1_settings_report,
        tier1_signal_inventory=tier1_signal_inventory,
    )

    tier1_manual_edits = None
    if include_manual_edits:
        tier1_edits_builder = getattr(
            app_state,
            "build_tier1_manual_edits_export",
            None,
        )
        if callable(tier1_edits_builder):
            if study_recording_ids:
                tier1_manual_edits = tier1_edits_builder(
                    recording_ids=study_recording_ids,
                )
            else:
                tier1_manual_edits = tier1_edits_builder()

    return tier1_settings_report, tier1_manual_edits, tier1_readiness


def _resolve_tier1_snapshot_config(app_state: Any) -> tuple[Dict[str, Any] | None, bool, str | None]:
    """Return (config_dict, is_override, error_message) for snapshot use."""
    from nova_research.tier1_config import Tier1Config

    if app_state is None:
        return None, False, None

    try:
        active_rec = str(getattr(app_state, "active_recording", "") or "").strip()
    except Exception as exc:
        return (
            None,
            False,
            "Tier 1 configuration could not be read because the active "
            f"recording could not be determined ({_format_exception_message(exc)}).",
        )

    if active_rec:
        override_reader = getattr(
            app_state,
            "get_recording_tier1_override_payload",
            None,
        )
        if callable(override_reader):
            try:
                raw_override = override_reader(active_rec)
            except Exception as exc:
                corruption_kind = (
                    " A non-canonical recording key was detected."
                    if (
                        "non-canonical" in str(exc).lower()
                        or "normalized key variants" in str(exc).lower()
                    )
                    else ""
                )
                return (
                    None,
                    False,
                    f"Tier 1 override state for active recording '{active_rec}' "
                    f"is corrupted ({_format_exception_message(exc)})."
                    f"{corruption_kind}",
                )
            if raw_override is not None:
                if hasattr(raw_override, "to_dict"):
                    try:
                        raw_override = raw_override.to_dict()
                    except Exception as exc:
                        return (
                            None,
                            False,
                            f"Tier 1 override for active recording '{active_rec}' "
                            "could not be serialised "
                            f"({_format_exception_message(exc)}).",
                        )
                if not isinstance(raw_override, dict):
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' is invalid.",
                    )
                try:
                    return Tier1Config.from_dict(raw_override).to_dict(), True, None
                except Exception as exc:
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' is "
                        f"invalid ({_format_exception_message(exc)}).",
                    )
        elif hasattr(app_state, "has_recording_tier1_override"):
            try:
                has_override = bool(app_state.has_recording_tier1_override(active_rec))
            except Exception as exc:
                return (
                    None,
                    False,
                    f"Tier 1 override state for active recording '{active_rec}' "
                    f"could not be read ({_format_exception_message(exc)}).",
                )
            if has_override:
                override_getter = getattr(app_state, "get_all_recording_tier1_overrides", None)
                try:
                    if callable(override_getter):
                        overrides = override_getter()
                    else:
                        overrides = getattr(app_state, "_per_recording_tier1_config", {})
                except Exception as exc:
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' "
                        f"could not be read ({_format_exception_message(exc)}).",
                    )
                if not isinstance(overrides, dict):
                    return (
                        None,
                        False,
                        f"Tier 1 override state for active recording '{active_rec}' is invalid.",
                    )
                raw_override = overrides.get(active_rec)
                if raw_override is None:
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' is missing.",
                    )
                if hasattr(raw_override, "to_dict"):
                    try:
                        raw_override = raw_override.to_dict()
                    except Exception as exc:
                        return (
                            None,
                            False,
                            f"Tier 1 override for active recording '{active_rec}' "
                            "could not be serialised "
                            f"({_format_exception_message(exc)}).",
                        )
                if not isinstance(raw_override, dict):
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' is invalid.",
                    )
                try:
                    return Tier1Config.from_dict(raw_override).to_dict(), True, None
                except Exception as exc:
                    return (
                        None,
                        False,
                        f"Tier 1 override for active recording '{active_rec}' is "
                        f"invalid ({_format_exception_message(exc)}).",
                    )

    try:
        context = getattr(app_state, "context", None)
    except Exception as exc:
        return (
            None,
            False,
            "Tier 1 study-default configuration could not be read "
            f"({_format_exception_message(exc)}).",
        )
    if context is None:
        return None, False, None
    if not isinstance(context, dict):
        return None, False, "Tier 1 study-default configuration container is invalid."

    raw = context.get("tier1_config")
    if raw is None:
        return None, False, None
    if hasattr(raw, "to_dict"):
        try:
            raw = raw.to_dict()
        except Exception as exc:
            return (
                None,
                False,
                "Tier 1 study-default configuration could not be serialised "
                f"({_format_exception_message(exc)}).",
            )
    if not isinstance(raw, dict):
        return None, False, "Tier 1 study-default configuration is invalid."
    try:
        return Tier1Config.from_dict(raw).to_dict(), False, None
    except Exception as exc:
        return (
            None,
            False,
            "Tier 1 study-default configuration is invalid "
            f"({_format_exception_message(exc)}).",
        )
def _serialize_tier1_result_summary(tier1_result: Any) -> Dict[str, Any]:
    if tier1_result is None:
        return {}
    if isinstance(tier1_result, dict):
        return {
            k: v for k, v in tier1_result.items()
            if k in (
                "quality_report", "rpeak_count", "derived_signal_count",
                "warnings", "status",
            )
        }

    summary: Dict[str, Any] = {
        "n_derived_signals": int(getattr(tier1_result, "n_derived_signals", 0)),
    }
    warnings = getattr(tier1_result, "warnings", [])
    if isinstance(warnings, list):
        summary["warning_count"] = len(warnings)
        summary["warnings"] = [
            str(item) for item in warnings
            if isinstance(item, str) and item
        ]

    channels: Dict[str, Dict[str, Any]] = {}
    quality_reports = getattr(tier1_result, "quality_reports", {})
    if isinstance(quality_reports, dict):
        for sig_id, report in quality_reports.items():
            if not isinstance(sig_id, str):
                continue
            entry = channels.setdefault(sig_id, {})
            quality = getattr(report, "overall_quality", "")
            if isinstance(quality, str) and quality:
                entry["quality"] = quality

    ecg_results = getattr(tier1_result, "ecg_results", {})
    if isinstance(ecg_results, dict):
        for sig_id, result in ecg_results.items():
            if not isinstance(sig_id, str):
                continue
            channels.setdefault(sig_id, {}).update({
                "signal_kind": "ecg",
                "n_beats": int(getattr(result, "n_beats", 0)),
                "n_ectopic": int(getattr(result, "n_ectopic", 0)),
                "n_artifact": int(getattr(result, "n_artifact", 0)),
            })

    resp_results = getattr(tier1_result, "resp_results", {})
    if isinstance(resp_results, dict):
        for sig_id, result in resp_results.items():
            if not isinstance(sig_id, str):
                continue
            channels.setdefault(sig_id, {}).update({
                "signal_kind": "resp",
                "n_breaths": int(getattr(result, "n_breaths", 0)),
                "n_artifact": int(getattr(result, "n_artifact", 0)),
            })

    ppg_results = getattr(tier1_result, "ppg_results", {})
    if isinstance(ppg_results, dict):
        for sig_id, result in ppg_results.items():
            if not isinstance(sig_id, str):
                continue
            channels.setdefault(sig_id, {}).update({
                "signal_kind": "ppg",
                "n_pulses": int(getattr(result, "n_pulses", 0)),
                "n_ectopic": int(getattr(result, "n_ectopic", 0)),
                "n_artifact": int(getattr(result, "n_artifact", 0)),
            })

    if channels:
        summary["channels"] = channels
    return summary


def _find_recording(study: Any, recording_id: str) -> Any | None:
    if study is None:
        return None
    try:
        for participant in study.participants.values():
            for session in participant.sessions.values():
                for rec in session.recordings:
                    if rec.id == recording_id:
                        return rec
    except Exception:
        logger.exception("Failed to find recording '%s' in study", recording_id)
    return None


def _find_first_device(study: Any) -> tuple[str, str]:
    """Return (manufacturer, model) from the first recording that has one."""
    if study is None:
        return "", ""
    try:
        for rec in _iter_study_recordings(study) or []:
            if rec.manufacturer:
                return rec.manufacturer, rec.manufacturer_model or ""
    except Exception:
        logger.exception("Failed to find first device in study")
    return "", ""


def _find_first_recording_format(study: Any) -> str:
    """Return the first non-empty recording import format in the study."""
    if study is None:
        return ""
    try:
        for rec in _iter_study_recordings(study) or []:
            rec_format = str(getattr(rec, "format", "") or "").strip()
            if rec_format:
                return rec_format
    except Exception:
        logger.exception("Failed to find first recording format in study")
    return ""


def _find_recording_context(study: Any, recording_id: str) -> Dict[str, Any]:
    if study is None:
        return {}
    try:
        for pid, participant in study.participants.items():
            for sid, session in participant.sessions.items():
                for rec in session.recordings:
                    if rec.id == recording_id:
                        cohort_path = _cohort_path_for_participant(study, pid)
                        return {
                            "participant_id": pid,
                            "session_label": session.label,
                            "task_label": session.task_label,
                            "group_id": getattr(participant, "group_id", None),
                            "cohort_path": _cohort_path_value(cohort_path),
                        }
    except Exception:
        logger.exception("Failed to find recording context for %s", recording_id)
        return {}
    return {}


def _get_signal_categories(
    selected_signals: List[str],
    session_signals: Any | None,
) -> Dict[str, Dict[str, Any]]:
    from nova_research.signal_registry import get_descriptor_by_column_or_alias

    # Build a lookup from signal ID → raw column name so we can resolve
    # prefixed IDs like "basic:reSYS(mmHg)" via the raw name "reSYS(mmHg)".
    _raw_names: Dict[str, str] = {}
    if session_signals is not None:
        for sig_id, sig in session_signals.signals.items():
            _raw_names[sig_id] = getattr(sig, "name", sig_id)

    categories: Dict[str, Dict[str, Any]] = {}
    for sig_name in selected_signals:
        # Try the full signal ID first, then the raw column name.
        desc = get_descriptor_by_column_or_alias(sig_name)
        if desc is None:
            raw = _raw_names.get(sig_name, sig_name)
            desc = get_descriptor_by_column_or_alias(raw)
        if desc is not None:
            categories[sig_name] = {
                "category": desc.category.name,
                "unit": desc.unit,
                "is_beat_derived": desc.is_beat_derived,
            }
            if desc.source_type:
                categories[sig_name]["source_tag"] = desc.source_type
        else:
            categories[sig_name] = {
                "category": "UNKNOWN", "unit": "",
                "is_beat_derived": False, "resolution": "fallback",
            }
    return categories


def _compute_signal_stats(session_signals: Any | None) -> Dict[str, Any]:
    if session_signals is None:
        return {}
    max_beats = 0
    max_duration = 0.0
    for sig_id, sig in session_signals.signals.items():
        if hasattr(sig, "x_time_sec") and sig.x_time_sec is not None:
            n = len(sig.x_time_sec)
            if n > max_beats:
                max_beats = n
            if n > 0:
                dur = float(sig.x_time_sec[-1])
                if math.isfinite(dur) and dur > max_duration:
                    max_duration = dur
    result: Dict[str, Any] = {}
    if max_beats > 0:
        result["total_beats"] = max_beats
    if max_duration > 0:
        result["recording_duration_sec"] = round(max_duration, 1)
    return result


def _summarize_segment_results(segment_results: List[Any]) -> Dict[str, Any]:
    if not segment_results:
        return {}
    summary: Dict[str, Any] = {}
    for result in segment_results:
        if isinstance(result, dict):
            seg_name = result.get("segment_name", result.get("name", "unknown"))
            entry: Dict[str, Any] = {}
            for key in (
                "duration_sec", "n_total", "n_valid", "n_excluded",
                "n_missing_anchor", "pct_valid", "pct_excluded",
                "pct_missing_anchor", "n_user_excluded",
            ):
                if key in result:
                    entry[key] = result[key]
            stats = result.get("stats") or result.get("signal_stats")
            if isinstance(stats, dict):
                for sig_name, sig_stats in stats.items():
                    if isinstance(sig_stats, dict):
                        condensed: Dict[str, Any] = {}
                        for key in ("mean", "sd", "cv", "arv", "n_valid",
                                    "pct_valid", "sdnn", "rmssd", "pnn50",
                                    "freq_eligible", "lf_ms2", "hf_ms2",
                                    "lf_hf_ratio", "lf_nu", "hf_nu",
                                    "total_power", "vlf_ms2",
                                    "sd1", "sd2", "apen", "sampen",
                                    "dfa_alpha1", "dfa_alpha2"):
                            if key in sig_stats:
                                condensed[key] = sig_stats[key]
                        if condensed:
                            entry[sig_name] = condensed
            if entry:
                summary[seg_name] = entry
    return summary


def _build_signal_identity(
    session_signals: Any | None,
) -> Dict[str, Dict[str, Any]]:
    signal_identity: Dict[str, Dict[str, Any]] = {}
    if session_signals is None:
        return signal_identity
    from nova_research.signal_registry import get_descriptor_by_column_or_alias
    for sig_id, sig in session_signals.signals.items():
        raw_name = getattr(sig, "name", sig_id)
        desc = get_descriptor_by_column_or_alias(raw_name)
        key = raw_name
        if desc is not None:
            signal_identity[key] = {
                "alias": desc.canonical_alias,
                "category": desc.category.name,
                "source_tag": desc.source_type or "",
                "resolution": "registry",
            }
        else:
            signal_identity[key] = {
                "alias": key,
                "category": "UNKNOWN",
                "resolution": "fallback",
            }
    return signal_identity


# ── redaction ────────────────────────────────────────────────────────

def _pseudonymize_id(original: str, index: int) -> str:
    return f"P{index + 1:03d}"


def _stable_pseudonym(original: Any, prefix: str) -> str:
    text = str(original or "").strip()
    if not text:
        return ""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8].upper()
    return f"{prefix}{digest}"


class _OpaqueToken(str):
    """Internal marker distinguishing emitted tokens from colliding real IDs."""


class OpaqueReferenceMap:
    """Per-provider-context reversible map kept only in trusted memory."""

    _PREFIXES = {
        "recording": "R",
        "participant": "P",
        "session": "S",
        "group": "G",
        "study": "ST",
        "source": "F",
        "signal": "SIG",
        "segment": "SEG",
        "label": "L",
    }
    _SHORT_PRIVACY_SENSITIVE_KINDS = frozenset({
        "recording",
        "participant",
        "session",
        "group",
        "study",
        "source",
    })

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._forward: dict[tuple[str, str], str] = {}
        self._reverse: dict[str, str] = {}
        self._counts: dict[str, int] = {}
        self._namespace = secrets.token_hex(6).upper()

    def opaque(self, kind: str, value: Any) -> str:
        if isinstance(value, _OpaqueToken):
            return value
        text = str(value or "").strip()
        if not text:
            return ""
        with self._lock:
            normalized_kind = (
                kind if kind in self._PREFIXES else "label"
            )
            key = (normalized_kind, text)
            existing = self._forward.get(key)
            if existing:
                return existing
            number = self._counts.get(normalized_kind, 0)
            real_values = {real for (_kind, real) in self._forward}
            while True:
                number += 1
                candidate = (
                    f"{self._PREFIXES[normalized_kind]}-"
                    f"{self._namespace}-{number:03d}"
                )
                if (
                    candidate not in self._reverse
                    and candidate not in real_values
                    and candidate != text
                ):
                    break
            self._counts[normalized_kind] = number
            opaque = _OpaqueToken(candidate)
            self._forward[key] = opaque
            self._reverse[opaque] = text
            return opaque

    def resolve(self, value: Any) -> Any:
        """Resolve opaque tokens recursively at the trusted action boundary."""
        if isinstance(value, str):
            return self._reverse.get(value, value)
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.resolve(item) for item in value)
        if isinstance(value, dict):
            return {
                self._reverse.get(str(key), key): self.resolve(item)
                for key, item in value.items()
            }
        return value

    def replacements(self) -> list[tuple[str, str]]:
        """Return longest-first substitutions for free-text leak cleanup."""
        with self._lock:
            rows = [
                (real, opaque)
                for (kind, real), opaque in self._forward.items()
                if (
                    len(real) >= 4
                    or (
                        len(real) >= 2
                        and kind in self._SHORT_PRIVACY_SENSITIVE_KINDS
                    )
                )
            ]
        return sorted(rows, key=lambda row: len(row[0]), reverse=True)

    def redact_known(self, value: Any) -> Any:
        """Replace already-registered real references in provider-bound data."""
        if isinstance(value, str):
            if value in self._reverse:
                return value
            with self._lock:
                exact = next(
                    (
                        opaque
                        for (_kind, real), opaque in self._forward.items()
                        if real == value
                    ),
                    None,
                )
            if exact:
                return exact
            text = value
            protected: dict[str, str] = {}
            for index, opaque_token in enumerate(
                sorted(self._reverse, key=len, reverse=True)
            ):
                if opaque_token in text:
                    marker = f"\uFFF0{index}\uFFF1"
                    text = text.replace(opaque_token, marker)
                    protected[marker] = opaque_token
            for real, opaque in self.replacements():
                text = re.sub(
                    rf"(?<![A-Za-z0-9_]){re.escape(real)}(?![A-Za-z0-9_])",
                    str(opaque),
                    text,
                )
            with self._lock:
                contextual_short_rows = [
                    (kind, real, opaque)
                    for (kind, real), opaque in self._forward.items()
                    if (
                        len(real) == 1
                        and kind in self._SHORT_PRIVACY_SENSITIVE_KINDS
                    )
                ]
            for kind, real, opaque in contextual_short_rows:
                text = re.sub(
                    rf"(?i)(\b{re.escape(kind)}(?:[_ ](?:id|identifier))?"
                    rf"\s*(?:[:=#-]\s*|\s+)){re.escape(real)}"
                    rf"(?![A-Za-z0-9_])",
                    lambda match, token=str(opaque): match.group(1) + token,
                    text,
                )
            for marker, opaque_token in protected.items():
                text = text.replace(marker, opaque_token)
            return text
        if isinstance(value, list):
            return [self.redact_known(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_known(item) for item in value)
        if isinstance(value, dict):
            return {
                self.redact_known(key): self.redact_known(item)
                for key, item in value.items()
            }
        return value


def get_opaque_reference_map(context_owner: Any) -> OpaqueReferenceMap:
    """Return the in-memory map attached to one chat/autonomy context owner."""
    current = getattr(context_owner, "_ai_opaque_reference_map", None)
    if isinstance(current, OpaqueReferenceMap):
        return current
    created = OpaqueReferenceMap()
    try:
        setattr(context_owner, "_ai_opaque_reference_map", created)
    except Exception:
        pass
    return created


def reset_opaque_reference_map(context_owner: Any) -> OpaqueReferenceMap:
    """Start a new non-linkable provider context for the supplied owner."""
    created = OpaqueReferenceMap()
    try:
        setattr(context_owner, "_ai_opaque_reference_map", created)
    except Exception:
        pass
    return created


_REFERENCE_FIELD_KINDS = {
    "recording_id": "recording",
    "active_recording": "recording",
    "active_recording_requested": "recording",
    "participant_id": "participant",
    "participant": "participant",
    "session_id": "session",
    "session": "session",
    "session_label": "session",
    "group_id": "group",
    "group": "group",
    "cohort_path": "group",
    "study_id": "study",
    "study_name": "study",
    "source_file": "source",
    "source_filename": "source",
    "filename": "source",
    "file_name": "source",
    "signal_id": "signal",
    "signal_name": "signal",
    "segment_id": "segment",
    "segment_name": "segment",
    "label": "label",
}
_REFERENCE_LIST_KINDS = {
    "recording_ids": "recording",
    "recording_ids_sample": "recording",
    "beat_level_signals": "signal",
    "raw_signals": "signal",
    "selected_signals": "signal",
    "signal_names": "signal",
    "source_paths": "source",
    "source_files": "source",
}
_REFERENCE_KEY_CONTAINER_KINDS = {
    "recording_review": "recording",
    "recording_outcomes": "recording",
    "signal_review": "signal",
    "selected_signal_review": "signal",
    "current_session_signal_review": "signal",
    "detection_burden": "signal",
    "categories": "signal",
    "signal_assignments": "signal",
    "non_default_assignments": "signal",
    "signal_stats": "signal",
    "signal_coverage_counts": "signal",
}


def _redact_provider_references_in_place(
    obj: Any,
    references: OpaqueReferenceMap,
    *,
    parent_key: str = "",
) -> Any:
    """Replace identifier/label/file references while preserving action maps."""
    if isinstance(obj, dict):
        key_kind = _REFERENCE_KEY_CONTAINER_KINDS.get(parent_key)
        rewritten: dict[Any, Any] = {}
        for raw_key, raw_value in list(obj.items()):
            key_text = str(raw_key)
            safe_key: Any = (
                references.opaque(key_kind, key_text)
                if key_kind and key_text
                else raw_key
            )
            field_kind = _REFERENCE_FIELD_KINDS.get(key_text)
            list_kind = _REFERENCE_LIST_KINDS.get(key_text)
            if field_kind and isinstance(raw_value, str):
                safe_value = references.opaque(field_kind, raw_value)
            elif list_kind and isinstance(raw_value, list):
                safe_value = [
                    references.opaque(list_kind, item)
                    if isinstance(item, str) else item
                    for item in raw_value
                ]
            else:
                safe_value = _redact_provider_references_in_place(
                    raw_value,
                    references,
                    parent_key=key_text,
                )
            rewritten[safe_key] = safe_value
        obj.clear()
        obj.update(rewritten)
        return obj
    if isinstance(obj, list):
        for index, item in enumerate(obj):
            obj[index] = _redact_provider_references_in_place(
                item,
                references,
                parent_key=parent_key,
            )
        return obj
    if isinstance(obj, str):
        if isinstance(obj, _OpaqueToken):
            return obj
        text = obj
        for real, opaque in references.replacements():
            text = re.sub(
                rf"(?<![A-Za-z0-9_]){re.escape(real)}(?![A-Za-z0-9_])",
                str(opaque),
                text,
            )
        return text
    return obj


def _redact_snapshot(
    snapshot: Dict[str, Any],
    *,
    pseudonymize_ids: bool = False,
    redact_paths: bool = False,
    omit_demographics: bool = False,
    participant_id_map: Dict[str, str] | None = None,
    reference_map: OpaqueReferenceMap | None = None,
) -> Dict[str, Any]:
    """Apply redaction rules to a snapshot in-place and return it."""
    if participant_id_map is None:
        participant_id_map = {}

    if pseudonymize_ids:
        references = reference_map or OpaqueReferenceMap()
        # A study snapshot nests its title under study.name. Register it
        # before walking the other fields, including earlier free text.
        study = snapshot.get("study")
        if isinstance(study, dict) and isinstance(study.get("name"), str):
            study["name"] = references.opaque("study", study["name"])
        # Redact participant IDs in study_participants
        study_parts = snapshot.get("study_participants")
        if isinstance(study_parts, list):
            for entry in study_parts:
                if isinstance(entry, dict) and "participant_id" in entry:
                    orig = str(entry["participant_id"] or "")
                    if not orig:
                        continue  # skip empty IDs
                    opaque = references.opaque("participant", orig)
                    participant_id_map[orig] = opaque
                    entry["participant_id"] = opaque
                    # Also redact participant ID inside recording summaries
                    for rec in entry.get("recordings", []):
                        if isinstance(rec, dict) and rec.get("participant") == orig:
                            rec["participant"] = opaque

        # Redact in current_session
        cs = snapshot.get("current_session")
        if isinstance(cs, dict) and "participant" in cs:
            orig = str(cs["participant"] or "")
            if orig:
                opaque = references.opaque("participant", orig)
                participant_id_map[orig] = opaque
                cs["participant"] = opaque

        _redact_provider_references_in_place(snapshot, references)

    if redact_paths:
        _redact_paths_in_place(snapshot)

    if omit_demographics:
        study_parts = snapshot.get("study_participants")
        if isinstance(study_parts, list):
            for entry in study_parts:
                if isinstance(entry, dict):
                    entry.pop("demographics", None)

    return snapshot


def _looks_like_absolute_path(value: str) -> bool:
    """Return True if *value* looks like an absolute filesystem path."""
    if not value:
        return False
    if len(value) >= 3 and value[1] == ":" and value[2] in ("/", "\\"):
        return True  # Windows drive path
    if value.startswith("\\\\") and len(value) >= 5:
        return True  # Windows UNC path
    if value.startswith("/") and ("/" in value[1:] or "\\" in value[1:]):
        return True  # Unix path
    return False


def _redact_paths_in_place(obj: Any) -> None:
    """Walk *obj* in-place, replacing absolute-path strings with ``[redacted]``."""
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            val = obj[key]
            if key in ("folder_path", "study_path"):
                obj[key] = "[redacted]"
            elif isinstance(val, str) and _looks_like_absolute_path(val):
                obj[key] = "[redacted]"
            elif isinstance(val, (dict, list)):
                _redact_paths_in_place(val)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, str) and _looks_like_absolute_path(item):
                obj[i] = "[redacted]"
            elif isinstance(item, (dict, list)):
                _redact_paths_in_place(item)


# ── per-recording summary builder ────────────────────────────────────

def _build_recording_summary(
    recording: Any,
    participant_id: str,
    session_label: str,
    app_state: Any,
    *,
    mode: str = "guidance",
    recording_review_map: Dict[str, str] | None = None,
    session_signal_reviews: Dict[str, Dict[str, str]] | None = None,
    recordings_with_manual_edits: set[str] | None = None,
    cohort_path: str = "",
    is_unfilled: bool = False,
    qc_stale: bool = False,
) -> Dict[str, Any]:
    """Build a summary dict for one recording from persisted state."""
    rec_id = recording.id
    summary: Dict[str, Any] = {
        "recording_id": rec_id,
        "participant": participant_id,
        "session": session_label,
        "cohort_path": cohort_path,
        "format": recording.format,
        "manufacturer": recording.manufacturer,
        "sampling_frequency_hz": recording.sampling_frequency_hz,
        "source_file_count": len(recording.source_paths),
        "has_source_files": bool(recording.source_paths),
        "is_unfilled": bool(is_unfilled),
        "signal_slots": _signal_slot_summary(recording),
    }
    rec_notes = getattr(recording, "notes", "")
    if rec_notes:
        summary["notes"] = rec_notes

    # Recording review status
    review_map = recording_review_map if recording_review_map is not None else {}
    summary["review_status"] = review_map.get(rec_id, "pending")

    # Per-recording signal reviews from session_signal_reviews
    session_reviews = (
        session_signal_reviews if session_signal_reviews is not None else {}
    )
    rec_signal_reviews = session_reviews.get(rec_id, {})
    if rec_signal_reviews:
        summary["signal_reviews"] = dict(rec_signal_reviews)

    # Per-recording QC flags (via public API for defensive cloning)
    rec_qc = {}
    if qc_stale:
        summary["qc_stale"] = True
    elif hasattr(app_state, "get_per_recording_qc"):
        rec_qc = app_state.get_per_recording_qc(rec_id)
    if rec_qc:
        rec_qc_flags, rec_qc_error = _serialize_qc_flags(rec_qc)
        if rec_qc_flags:
            summary["qc_flags"] = rec_qc_flags
        if rec_qc_error:
            summary["qc_flags_error"] = rec_qc_error

    # Per-recording burden stats from recording cache
    cached = app_state.get_cached_recording(rec_id)
    if cached and isinstance(cached, dict):
        burden = cached.get("burden_stats", {})
        if burden:
            condensed_burden: Dict[str, Any] = {}
            for sig_name, sig_burden in burden.items():
                if isinstance(sig_burden, dict):
                    condensed_burden[sig_name] = _serialize_burden(sig_burden)
            if condensed_burden:
                summary["burden_stats"] = condensed_burden

    # Manual edits
    edit_ids = (
        recordings_with_manual_edits
        if recordings_with_manual_edits is not None
        else set()
    )
    summary["has_manual_edits"] = rec_id in edit_ids

    # Per-recording segments via public API
    seg_store = app_state.segment_store if hasattr(app_state, "segment_store") else {}
    rec_segments = seg_store.get(rec_id, [])
    if rec_segments:
        summary["segment_count"] = len(rec_segments)
        if mode == "forensic":
            _rec_notes = getattr(app_state, "segment_notes", {}) or {}
            summary["segments"] = [
                _serialize_segment_def(s, notes_map=_rec_notes)
                for s in rec_segments
            ]

    # BIDS routing
    summary["bids_datatype"] = recording.bids_datatype
    summary["bids_suffix"] = recording.bids_suffix

    return summary


# ── main entry point ─────────────────────────────────────────────────

def snapshot_study_state(
    app_state: Any,
    study: Any | None,
    *,
    scope: str = "recording",
    mode: str = "guidance",
    redact_paths: bool = False,
    pseudonymize_ids: bool = False,
    omit_demographics: bool = False,
    reference_map: OpaqueReferenceMap | None = None,
) -> Dict[str, Any]:
    """Serialize current app state for LLM guidance context.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile | None
        Study model (may be None if no study is loaded).
    scope : str
        ``"recording"``, ``"participant"``, ``"study"``, or ``"export"``.
    mode : str
        ``"guidance"`` or ``"forensic"``.
    redact_paths : bool
        Strip absolute filesystem paths from the snapshot.
    pseudonymize_ids : bool
        Replace participant IDs with P001, P002, etc.
    omit_demographics : bool
        Remove participant demographics from the snapshot.
    """
    snapshot: Dict[str, Any] = {"scope": scope, "mode": mode}
    missing_context: List[str] = []
    participant_id_map: Dict[str, str] = {}

    # ── study metadata ───────────────────────────────────────────
    if study is None:
        missing_context.append("No active study loaded")
        snapshot["study"] = None
        bids_metadata_dict: Dict[str, Any] = {}
    else:
        study_meta: Dict[str, Any] = {
            "name": study.study_name or "(unnamed)",
            "created": study.created_at or "",
            "updated": study.updated_at or "",
            "participants": len(study.participants),
            "sessions": sum(
                len(p.sessions) for p in study.participants.values()
            ),
            # Exclude unfilled builder slots so a designed study does not
            # overstate how many recordings actually hold data.
            "recordings": _count_real_recordings(study),
            "declared_recording_slots": _count_all_recordings(study),
            "unfilled_slots": _count_unfilled_builder_slots(study),
        }
        snapshot["study"] = study_meta
        bids_metadata_dict, bids_metadata_error = _serialize_bids_metadata(
            getattr(study, "bids_metadata", None),
        )
        snapshot["bids_metadata"] = bids_metadata_dict
        if bids_metadata_error is not None:
            missing_context.append(bids_metadata_error)

    # ── pipeline stage ───────────────────────────────────────────
    snapshot["pipeline_stage"] = app_state.stage
    pipeline_studio_trace, pipeline_studio_error = _build_pipeline_studio_ai_trace(
        app_state,
        study,
        mode="advanced",
    )
    snapshot["pipeline_studio"] = pipeline_studio_trace
    if pipeline_studio_error:
        missing_context.append(pipeline_studio_error)

    # ── active recording context ─────────────────────────────────
    active_rec_id = app_state.active_recording
    if not active_rec_id and scope == "recording":
        missing_context.append(
            "No active recording for recording-level scope"
        )

    recording_obj = _find_recording(study, active_rec_id) if active_rec_id else None
    rec_context = _find_recording_context(study, active_rec_id) if active_rec_id else {}

    if recording_obj is not None:
        snapshot["current_session"] = {
            "recording_id": active_rec_id,
            "participant": rec_context.get("participant_id", ""),
            "session": rec_context.get("session_label", ""),
            "task_label": rec_context.get("task_label", ""),
            "group_id": rec_context.get("group_id", None),
            "cohort_path": rec_context.get("cohort_path", ""),
            "format": recording_obj.format,
            "manufacturer": recording_obj.manufacturer,
            "manufacturer_model": recording_obj.manufacturer_model,
            "sampling_frequency_hz": recording_obj.sampling_frequency_hz,
            "is_unfilled": _is_unfilled_builder_slot(study, recording_obj),
            "signal_slots": _signal_slot_summary(recording_obj),
            "bids_datatype": recording_obj.bids_datatype,
            "bids_suffix": recording_obj.bids_suffix,
            "acq_label": recording_obj.acq_label,
            "run_index": recording_obj.run_index,
            "recording_label": recording_obj.recording_label,
            "tracksys_label": recording_obj.tracksys_label,
        }
        col_mapping = recording_obj.column_mapping
        snapshot["import_context"] = {
            "format": recording_obj.format,
            "import_profile": recording_obj.import_profile or "",
            "column_mapping_source": (
                "profile" if recording_obj.import_profile else "auto"
            ),
            "column_mapping": (
                {k: str(v) for k, v in col_mapping.items()}
                if isinstance(col_mapping, dict) else None
            ),
            "source_file_count": len(recording_obj.source_paths),
        }
    else:
        snapshot["current_session"] = None

    bids_recording_readiness = collect_bids_recording_readiness(
        study,
        bids_metadata=bids_metadata_dict,
    )
    bids_recording_readiness = _filter_bids_recording_readiness(
        bids_recording_readiness,
        scope=scope,
        mode=mode,
        active_recording_id=active_rec_id,
    )
    snapshot_bids_recording_readiness: Dict[str, Any] | None = bids_recording_readiness
    if (
        scope not in {"study", "export"}
        and mode != "forensic"
        and not bids_recording_readiness.get("blocking_issues")
    ):
        snapshot_bids_recording_readiness = None
    if snapshot_bids_recording_readiness is not None:
        snapshot["bids_recording_readiness"] = snapshot_bids_recording_readiness
    snapshot["bids_validation"] = _build_bids_validation(bids_metadata_dict)
    snapshot["bids_validation"]["recordings"] = _bids_recording_readiness_counts(
        bids_recording_readiness,
    )
    snapshot["task_label_diagnostics"] = _build_task_label_diagnostics(
        bids_metadata_dict,
        snapshot.get("current_session"),
    )
    snapshot["source_file_provenance"] = _build_source_file_provenance(
        study,
        recording_obj,
        redact_paths=redact_paths,
    )

    # ── signals ──────────────────────────────────────────────────
    selected = list(app_state.selected_signals)
    session_signals = app_state.native_session_signals
    session_raw_signals = getattr(session_signals, "raw_signals", {}) or {}
    has_loaded_raw_signals = bool(session_raw_signals)
    study_recording_ids = _get_study_recording_ids(study)

    visible_signal_names = _get_visible_signal_names(app_state)
    visible_signal_name_set = set(visible_signal_names)
    assignment_signal_names = _get_detection_assignment_scope_names(app_state)
    assignment_signal_name_set = set(assignment_signal_names)
    study_selected_signals = (
        list(app_state.study_selected_signals)
        if app_state.study_selected_signals is not None
        else None
    )
    current_session_signal_names: set[str] | None = None
    if session_signals is not None and isinstance(
        getattr(session_signals, "signals", None),
        dict,
    ):
        current_session_signal_names = set(session_signals.signals.keys())
    study_selected_unavailable = []
    if study_selected_signals is not None and current_session_signal_names is not None:
        study_selected_unavailable = [
            str(name)
            for name in study_selected_signals
            if str(name) not in current_session_signal_names
        ]

    signal_stats = _compute_signal_stats(session_signals)
    categories = _get_signal_categories(selected, session_signals)

    # Unique source tags across all signals (for delay configuration)
    _source_tags = sorted({
        sig.source
        for sig in session_signals.signals.values()
        if getattr(sig, "source", "")
    }) if session_signals else []

    snapshot["signals"] = {
        "selected": selected,
        "active": app_state.active_signal,
        "source_tags": _source_tags,
        "study_selected": study_selected_signals,
        "study_selected_unavailable_in_current_recording": study_selected_unavailable,
        "all_study_signals": list(app_state.all_study_signals),
        "categories": categories,
        **signal_stats,
    }

    # ── signal identity ──────────────────────────────────────────
    signal_identity = _build_signal_identity(session_signals)
    snapshot["signal_identity"] = signal_identity

    # ── detection profiles + results ─────────────────────────────
    profiles_dict: Dict[str, Any] = {}
    detection_profile_warnings: set[str] = set()
    for name, profile in app_state.detection_profiles.items():
        payload, profile_error = _serialize_detection_profile(
            profile, label=f"Detection profile '{name}'",
        )
        profiles_dict[name] = payload
        if profile_error:
            detection_profile_warnings.add(profile_error)

    burden_dict: Dict[str, Any] = {}
    for sig_name, burden in app_state.burden_stats.items():
        if isinstance(burden, dict):
            burden_dict[sig_name] = _serialize_burden(burden)

    signal_assignment_origins: Dict[str, str] = {}
    assignment_origin_builder = getattr(
        app_state, "build_signal_profile_assignment_origins", None,
    )
    if callable(assignment_origin_builder):
        try:
            signal_assignment_origins = {
                str(sig_name): str(origin)
                for sig_name, origin in assignment_origin_builder(
                    assignment_signal_names,
                    include_unassigned=False,
                ).items()
            }
        except Exception as exc:
            detection_profile_warnings.add(
                "Detection profile assignment origins could not be serialised: "
                + _format_exception_message(exc)
            )

    signal_assignments: Dict[str, str] = {}
    for sig_name, profile_name in dict(app_state.signal_profile_map).items():
        sig_name = str(sig_name)
        if assignment_signal_name_set and sig_name not in assignment_signal_name_set:
            continue
        if not assignment_signal_name_set:
            continue
        profile_name = str(profile_name)
        signal_assignments[sig_name] = profile_name
        if profile_name not in profiles_dict:
            detection_profile_warnings.add(
                f"Signal '{sig_name}' is assigned to missing detection "
                f"profile '{profile_name}'."
            )

    missing_context.extend(sorted(detection_profile_warnings))

    snapshot["detection"] = {
        "profiles": profiles_dict,
        "signal_assignments": signal_assignments,
        "signal_assignment_origins": {
            sig_name: origin
            for sig_name, origin in signal_assignment_origins.items()
            if sig_name in signal_assignments
        },
        "results": burden_dict,
    }

    # ── QC ────────────────────────────────────────────────────────
    qc_config = app_state.qc_config
    qc_config_dict, qc_config_error = _serialize_config_object(
        qc_config,
        label="QC configuration",
    )
    if qc_config_error is not None:
        missing_context.append(qc_config_error)

    context_obj = getattr(app_state, "context", {})
    safe_context = context_obj if isinstance(context_obj, dict) else {}
    stale_qc_recordings = set(safe_context.get("stale_qc_recordings") or [])
    qc_stale = active_rec_id in stale_qc_recordings
    current_qc = {} if qc_stale else app_state.qc_results
    qc_flags, qc_flags_error = _serialize_qc_flags(current_qc)
    if qc_flags_error is not None:
        missing_context.append(qc_flags_error)

    snapshot["qc"] = {"config": qc_config_dict, "stale": qc_stale, **qc_flags}
    has_segment_definitions_for_qc = bool(
        getattr(app_state, "segment_defs", []) or []
    )
    if has_segment_definitions_for_qc:
        snapshot["qc"]["scope_authority"] = "segment_scoped_when_segments_exist"
    qc_covered_signals, qc_coverage_source = _qc_signal_coverage(
        current_qc,
    )
    missing_selected_qc = [
        str(signal_name)
        for signal_name in selected
        if str(signal_name) and str(signal_name) not in qc_covered_signals
    ]
    if qc_covered_signals or missing_selected_qc:
        coverage_payload: Dict[str, Any] = {
            "signals": sorted(qc_covered_signals),
            "source": qc_coverage_source,
            "current_for_signal_review": True,
        }
        if has_segment_definitions_for_qc:
            coverage_payload["scope"] = "full_recording"
        if missing_selected_qc:
            missing_items = [
                _qc_missing_reason(snapshot, signal_name, qc_coverage_source)
                for signal_name in missing_selected_qc
            ]
            relevant_missing, not_applicable = _split_qc_missing_coverage_items(
                missing_items,
            )
            coverage_payload["missing_selected"] = missing_items
            coverage_payload["missing_qc_relevant_selected"] = relevant_missing
            coverage_payload["not_applicable_selected"] = not_applicable
            coverage_payload["current_for_signal_review"] = not bool(relevant_missing)
        snapshot["qc"]["signal_coverage"] = coverage_payload

    beat_masks = (
        current_qc.get("beat_masks")
        if isinstance(current_qc, dict)
        else None
    )
    if isinstance(beat_masks, dict) and beat_masks:
        qc_severity: Dict[str, Any] = {}
        for signal_name, mask in beat_masks.items():
            if selected and str(signal_name) not in selected:
                continue
            summary = _bool_mask_summary(mask)
            if summary is not None:
                if has_segment_definitions_for_qc:
                    summary["scope"] = "full_recording"
                qc_severity[str(signal_name)] = summary
        if qc_severity:
            snapshot["qc"]["flag_severity_by_signal"] = qc_severity

    if session_signals is not None and isinstance(beat_masks, dict):
        post_qc_validity: Dict[str, Any] = {}
        for signal_name in selected:
            sig = session_signals.signals.get(signal_name)
            if sig is None:
                continue
            y_cleaned = getattr(sig, "y_cleaned", None)
            values = y_cleaned if y_cleaned is not None else getattr(sig, "y_original", None)
            finite_after_detection = _finite_count(values)
            n_total = None
            try:
                n_total = len(getattr(sig, "y_original", values))
            except Exception:
                n_total = None
            mask_summary = _bool_mask_summary(beat_masks.get(signal_name))
            if mask_summary is None:
                post_qc_validity[str(signal_name)] = {
                    "qc_coverage": "missing",
                    "n_total": n_total,
                    "n_finite_after_detection": finite_after_detection,
                    "n_excluded_by_qc": None,
                    "n_valid_for_segments": None,
                    "pct_valid_for_segments": None,
                }
                continue
            validity_summary = _finite_qc_validity_summary(
                values,
                beat_masks.get(signal_name),
            )
            post_qc_validity[str(signal_name)] = {
                "qc_coverage": "present" if validity_summary is not None else "unavailable",
                "n_total": n_total,
                "n_finite_after_detection": (
                    validity_summary.get("n_finite_after_detection")
                    if validity_summary is not None
                    else finite_after_detection
                ),
                "n_excluded_by_qc": (
                    validity_summary.get("n_excluded_by_qc")
                    if validity_summary is not None
                    else None
                ),
                "n_valid_for_segments": (
                    validity_summary.get("n_valid_for_segments")
                    if validity_summary is not None
                    else None
                ),
                "pct_valid_for_segments": (
                    validity_summary.get("pct_valid_for_segments")
                    if validity_summary is not None
                    else None
                ),
                "n_qc_flagged_total": int(mask_summary["n_flagged"]),
                "longest_qc_run": mask_summary["longest_contiguous_run"],
            }
            if validity_summary is not None:
                post_qc_validity[str(signal_name)].update({
                    "n_aligned_samples": validity_summary["n_aligned_samples"],
                    "mask_length": validity_summary["mask_length"],
                    "length_mismatch": validity_summary["length_mismatch"],
                })
        if post_qc_validity:
            snapshot["post_qc_signal_validity"] = post_qc_validity

    derived_signal_provenance = _build_derived_signal_provenance(snapshot)
    if derived_signal_provenance:
        snapshot["derived_signal_provenance"] = derived_signal_provenance

    if not qc_flags and app_state.stage in ("QC", "REVIEW", "EXPORT"):
        if qc_stale:
            missing_context.append("QC evidence is stale. Run QC (F6) to update the flags.")
        elif not current_qc:
            missing_context.append(
                "QC pipeline has not been run — no QC flags available"
            )

    signal_review_map, signal_review_error = _serialize_string_status_map(
        app_state.signal_review,
        label="Signal review state",
    )
    if signal_review_error is not None:
        missing_context.append(signal_review_error)

    recording_review_map, recording_review_error = _serialize_string_status_map(
        app_state.recording_review,
        label="Recording review state",
    )
    if recording_review_error is not None:
        missing_context.append(recording_review_error)

    session_signal_reviews_map, session_signal_reviews_error = (
        _serialize_session_signal_reviews(
            safe_context.get("session_signal_reviews", {}),
        )
    )
    if session_signal_reviews_error is not None:
        missing_context.append(session_signal_reviews_error)

    recordings_with_manual_edits, recordings_with_manual_edits_error = (
        _serialize_string_id_set(
            app_state.recordings_with_manual_edits,
            label="Recordings-with-manual-edits state",
        )
    )
    if recordings_with_manual_edits_error is not None:
        missing_context.append(recordings_with_manual_edits_error)

    manual_edits_undo, manual_edits_undo_error = _serialize_history_stack(
        app_state.manual_edits_undo,
        label="Manual edit undo stack",
    )
    if manual_edits_undo_error is not None:
        missing_context.append(manual_edits_undo_error)

    manual_edits_redo, manual_edits_redo_error = _serialize_history_stack(
        app_state.manual_edits_redo,
        label="Manual edit redo stack",
    )
    if manual_edits_redo_error is not None:
        missing_context.append(manual_edits_redo_error)

    # ── signal review ────────────────────────────────────────────
    signal_review_scope = _build_signal_review_scope(
        signal_review_map,
        selected,
        session_signals,
    )
    snapshot["signal_review"] = signal_review_map
    snapshot["signal_review_scope"] = signal_review_scope
    get_segment_reviews = getattr(
        app_state,
        "get_segment_signal_reviews_for_recording",
        None,
    )
    segment_review_summary = getattr(
        app_state,
        "segment_signal_review_summary",
        None,
    )
    current_segment_signal_reviews = (
        get_segment_reviews(active_rec_id) if callable(get_segment_reviews) else {}
    )
    snapshot["segment_signal_review"] = {
        "scope": "current_recording",
        "recording_id": active_rec_id,
        "reviews": current_segment_signal_reviews,
        "summary": (
            segment_review_summary(active_rec_id)
            if callable(segment_review_summary)
            else {}
        ),
        "export_rule": (
            "Explicit segment-scoped rejected/not_applicable statuses withhold "
            "that signal's metrics for that segment. Pending remains exportable "
            "with review-status metadata."
        ),
    }
    get_user_exclusions = getattr(
        app_state,
        "get_user_exclusion_regions_for_recording",
        None,
    )
    current_user_exclusions = (
        get_user_exclusions(active_rec_id)
        if callable(get_user_exclusions)
        else []
    )
    snapshot["user_exclusion_regions"] = {
        "scope": "current_recording",
        "recording_id": active_rec_id,
        "regions": current_user_exclusions,
        "count": len(current_user_exclusions),
        "export_rule": (
            "User exclusion regions are cross-signal analysis masks. They are "
            "excluded from segment metrics and reported separately as "
            "n_user_excluded."
        ),
    }
    snapshot["recording_review"] = {
        str(recording_id): status
        for recording_id, status in recording_review_map.items()
        if _recording_id_in_loaded_study_scope(
            study,
            study_recording_ids,
            recording_id,
        )
    }

    # ── segments ─────────────────────────────────────────────────
    _seg_notes = getattr(app_state, "segment_notes", {}) or {}
    seg_defs = [_serialize_segment_def(s, notes_map=_seg_notes) for s in app_state.segment_defs]
    seg_results = app_state.segment_results
    has_segments_computed = len(seg_results) > 0

    stale_segment_recordings = {
        str(item)
        for item in safe_context.get(
            "stale_segment_recordings", [],
        )
        if str(item)
    }
    has_edits_since = active_rec_id in stale_segment_recordings or qc_stale

    seg_source = "none"
    if seg_defs:
        sources = {
            s.get("source", "manual") if isinstance(s, dict) else "manual"
            for s in seg_defs
        }
        seg_source = sources.pop() if len(sources) == 1 else "mixed"

    seg_config_dict, seg_config_error = _serialize_config_object(
        app_state.segment_config,
        label="Segment configuration",
    )
    if seg_config_error is not None:
        missing_context.append(seg_config_error)

    # Segment source configuration (cross-device alignment)
    seg_source_config_dict = None
    _src_cfg = getattr(app_state, "segment_source_config", None)
    source_delays = getattr(_src_cfg, "source_delays", None)
    analysis_defs = seg_defs
    if any(segment.get("source") == "batch" for segment in seg_defs):
        from nova_services.segments import SegmentDef, analysis_segment_defs

        definitions = [SegmentDef.from_dict(segment) for segment in seg_defs]
        analysis_defs = analysis_segment_defs(definitions)
    if _src_cfg is not None:
        try:
            seg_source_config_dict = _src_cfg.to_dict()
        except Exception:
            seg_source_config_dict = {"error": "serialization_failed"}

    snapshot["segments"] = {
        "config": seg_config_dict,
        "processing_config": (
            getattr(app_state, "segment_processing_config", None).to_dict()
            if callable(
                getattr(
                    getattr(app_state, "segment_processing_config", None),
                    "to_dict",
                    None,
                )
            )
            else None
        ),
        "source_config": seg_source_config_dict,
        "definitions": seg_defs,
        "computed": has_segments_computed,
        "has_edits_since_computation": has_edits_since,
        "source": seg_source,
        "results_summary": _summarize_segment_results(seg_results),
    }
    processing_scope_payload = processing_scope_payload_from_results(seg_results)
    if processing_scope_payload is None and seg_defs:
        session_signal_map = (
            getattr(session_signals, "signals", {})
            if session_signals is not None
            else {}
        )
        if not isinstance(session_signal_map, dict):
            session_signal_map = {}
        selected_set = {str(signal_id) for signal_id in selected}
        processing_scope_payload = build_segment_processing_scope_payload(
            seg_defs,
            _selected_detection_settings_map(app_state, selected),
            signals={
                str(signal_id): series
                for signal_id, series in session_signal_map.items()
                if str(signal_id) in selected_set
            },
            recording_duration_sec=signal_stats.get("recording_duration_sec"),
            active=False,
        )
    if processing_scope_payload and processing_scope_payload.get("scopes"):
        snapshot["segment_processing_scope"] = processing_scope_payload
    segment_qc_readiness = _build_segment_qc_readiness(snapshot)
    if segment_qc_readiness:
        snapshot["segment_qc_readiness"] = segment_qc_readiness
    qc_mask_summary = snapshot.get("qc", {}).get("flag_severity_by_signal", {})
    if (
        session_signals is not None
        and isinstance(beat_masks, dict)
        and isinstance(qc_mask_summary, dict)
    ):
        check_masks = current_qc.get("check_masks")
        for signal_name, summary in qc_mask_summary.items():
            if not isinstance(summary, dict):
                continue
            sig = session_signals.signals.get(signal_name)
            if sig is None:
                continue
            affected_segments = segment_mask_overlap(
                beat_masks.get(signal_name),
                getattr(sig, "x_time_sec", None),
                analysis_defs,
                source_tag=getattr(sig, "source", ""),
                source_delays=source_delays,
                check_masks=(
                    check_masks.get(signal_name) if isinstance(check_masks, dict) else None
                ),
            )
            if affected_segments:
                summary["affected_segments"] = affected_segments

    in_segment_qc_evidence: Dict[str, Any] = {}
    if session_signals is not None and seg_defs:
        try:
            in_segment_qc_evidence = summarize_segment_qc_evidence(
                signals=session_signals,
                selected_signals=selected,
                segments=analysis_defs,
                source_delays=source_delays,
                beat_masks=beat_masks if isinstance(beat_masks, dict) else {},
                user_exclusion_regions=current_user_exclusions,
            )
        except Exception as exc:
            logger.warning(
                "Failed to summarize in-segment QC evidence",
                exc_info=True,
            )
            diag.event("ai.context.segment_qc_evidence_failed", {
                "surface": "snapshot",
                "segment_count": len(seg_defs),
                "error_summary": _private_snapshot_text(exc),
                "error_class": type(exc).__name__,
            }, level="warn")
            in_segment_qc_evidence = {}
    if in_segment_qc_evidence:
        snapshot["in_segment_qc_evidence"] = in_segment_qc_evidence
        snapshot.setdefault("qc", {})["segment_scoped_evidence"] = {
            "scope": "segment_scoped",
            "authoritative_when_segments_exist": (
                not qc_stale and in_segment_qc_evidence["summary"]["signals_with_qc"] > 0
            ),
            **in_segment_qc_evidence,
        }
        if isinstance(snapshot.get("segment_qc_readiness"), dict):
            for segment_entry in in_segment_qc_evidence.get("segments", []):
                if not isinstance(segment_entry, dict):
                    continue
                name = str(segment_entry.get("name", "") or "")
                readiness_entry = snapshot["segment_qc_readiness"].get(name)
                if isinstance(readiness_entry, dict):
                    readiness_entry["qc_evidence"] = {
                        "axis_mode": in_segment_qc_evidence.get(
                            "summary", {},
                        ).get("axis_mode"),
                        "counts_are_signal_native_samples": True,
                        "summary": segment_entry.get("summary", {}),
                        "signals": segment_entry.get("signals", {}),
                    }

    if mode == "forensic" and seg_results:
        snapshot["segments"]["full_results"] = [
            r if isinstance(r, dict) else {} for r in seg_results
        ]

    if app_state.stage in ("REVIEW", "EXPORT") and not seg_defs:
        missing_context.append(
            "No segment definitions exist — segments have not been "
            "defined (manual, JSON import, or marker-derived)"
        )
    if has_edits_since:
        missing_context.append(
            "Analysis inputs changed since the last calculation. "
            "Segment results are stale. Use Refresh Results (F7) or "
            "export preview/export to refresh them when inputs are current."
        )

    # ── manual edits ─────────────────────────────────────────────
    edits_section: Dict[str, Any] = {
        "undo_stack_depth": len(manual_edits_undo),
        "redo_stack_depth": len(manual_edits_redo),
        "recordings_with_edits": sorted(
            str(recording_id)
            for recording_id in recordings_with_manual_edits
            if _recording_id_in_loaded_study_scope(
                study,
                study_recording_ids,
                recording_id,
            )
        ),
    }
    if mode == "forensic" and manual_edits_undo:
        edits_section["undo_history"] = [
            {k: v for k, v in entry.items()
             if k in ("mode", "signal", "n_points", "timestamp")}
            for entry in manual_edits_undo
            if isinstance(entry, dict)
        ]
    snapshot["manual_edits"] = edits_section
    snapshot["manual_edit_summary"] = _build_manual_edit_summary(
        active_recording_id=str(active_rec_id or ""),
        recordings_with_manual_edits=recordings_with_manual_edits,
        undo_stack=manual_edits_undo,
        seg_defs=seg_defs,
    )

    # ── Tier 1 manual edits ───────────────────────────────────────
    tier1_edits_section: Dict[str, Any] = {}
    if hasattr(app_state, "get_recordings_with_tier1_edits"):
        try:
            for rec_id in app_state.get_recordings_with_tier1_edits():
                if not _recording_id_in_loaded_study_scope(
                    study,
                    study_recording_ids,
                    rec_id,
                ):
                    continue
                all_edits = app_state.get_all_tier1_edits(rec_id)
                if not isinstance(all_edits, dict) or not all_edits:
                    continue
                channels: Dict[str, Any] = {}
                for sig_id, store in all_edits.items():
                    if not isinstance(sig_id, str):
                        continue
                    if not getattr(store, "has_edits", False):
                        continue
                    channels[sig_id] = {
                        "total_edits": int(getattr(store, "edit_count", 0)),
                        "peaks_added": int(store.count_by_type("add_peak")),
                        "peaks_removed": int(store.count_by_type("remove_peak")),
                        "reclassified": int(store.count_by_type("reclassify")),
                        "peaks_moved": int(store.count_by_type("move_peak")),
                    }
                if channels:
                    tier1_edits_section[rec_id] = channels
        except Exception:
            logger.exception("Failed to serialise Tier 1 manual edit summary")
    snapshot["tier1_manual_edits"] = tier1_edits_section

    # ── export config ────────────────────────────────────────────
    export_params = app_state.export_parameters
    export_signal_params = app_state.export_signal_parameters
    snapshot["export"] = {
        "parameters": sorted(export_params) if export_params is not None else None,
        "signal_parameters": (
            {
                str(k): sorted(v) if v is not None else []
                for k, v in export_signal_params.items()
                if not visible_signal_name_set or str(k) in visible_signal_name_set
            }
            if export_signal_params is not None else None
        ),
    }

    # ── markers ──────────────────────────────────────────────────
    if session_signals is not None:
        markers_df = session_signals.markers_df
        has_markers = markers_df is not None and len(markers_df) > 0
        has_regions = bool(session_signals.segment_regions)
        marker_labels: List[str] = []
        if has_markers and "Label" in markers_df.columns:
            marker_labels = sorted(markers_df["Label"].dropna().unique().tolist())
        # Marker source tags (for cross-device alignment)
        marker_source_tags: List[str] = []
        if has_markers and "_source_tag" in markers_df.columns:
            marker_source_tags = sorted(
                markers_df["_source_tag"].dropna().unique().tolist()
            )

        # Available segment source types based on session content
        available_segment_sources = ["manual"]
        if has_regions:
            available_segment_sources.append("nova_region_markers")
        if has_markers:
            available_segment_sources.append("labchart_comments")
            available_segment_sources.append("nova_point_markers")

        snapshot["markers"] = {
            "count": len(markers_df) if has_markers else 0,
            "has_marker_regions": has_regions,
            "region_count": len(session_signals.segment_regions),
            "unique_labels": marker_labels,
            "source_tags": marker_source_tags,
            "available_segment_sources": available_segment_sources,
        }
        marker_overlap = _build_marker_segment_overlap(markers_df, seg_defs)
        if marker_overlap:
            snapshot["marker_segment_overlap"] = marker_overlap
    else:
        snapshot["markers"] = {
            "count": 0, "has_marker_regions": False,
            "region_count": 0, "unique_labels": [],
        }

    # ── Tier 1 ───────────────────────────────────────────────────
    # Show the effective config for the active recording if it has a
    # per-recording override.  Otherwise show what's in context (which
    # may be a user-edited study default or absent entirely).
    tier1_processing_snapshot: Dict[str, Any] | None = None
    tier1_snapshot_builder = getattr(
        app_state,
        "build_tier1_processing_snapshot",
        None,
    )
    if callable(tier1_snapshot_builder):
        try:
            candidate_tier1_snapshot = tier1_snapshot_builder()
            if isinstance(candidate_tier1_snapshot, dict) and candidate_tier1_snapshot:
                tier1_processing_snapshot = candidate_tier1_snapshot
        except Exception as exc:
            missing_context.append(
                "Tier 1 processing snapshot could not be built "
                f"({_format_exception_message(exc)}).",
            )

    tier1_config_dict = None
    tier1_is_override = False
    tier1_error = None
    if isinstance(tier1_processing_snapshot, dict):
        tier1_origin = str(
            tier1_processing_snapshot.get("config_origin", "") or ""
        ).strip()
        if tier1_origin:
            snapshot["tier1_config_origin"] = tier1_origin
            if tier1_origin == "recording_override":
                tier1_is_override = True

        tier1_fallbacks = tier1_processing_snapshot.get("fallbacks")
        if isinstance(tier1_fallbacks, list) and tier1_fallbacks:
            snapshot["tier1_config_fallbacks"] = [
                str(item)
                for item in tier1_fallbacks
                if str(item).strip()
            ]

        study_default_origin = str(
            tier1_processing_snapshot.get("study_default_origin", "") or ""
        ).strip()
        if study_default_origin:
            snapshot["tier1_study_default_origin"] = study_default_origin

        study_default_fallbacks = tier1_processing_snapshot.get(
            "study_default_fallbacks",
        )
        if isinstance(study_default_fallbacks, list) and study_default_fallbacks:
            snapshot["tier1_study_default_fallbacks"] = [
                str(item)
                for item in study_default_fallbacks
                if str(item).strip()
            ]

        has_recording_override = bool(
            tier1_processing_snapshot.get("has_recording_override"),
        )
        if "has_recording_override" in tier1_processing_snapshot:
            snapshot["tier1_has_recording_override"] = has_recording_override
        if "has_settings_provenance" in tier1_processing_snapshot:
            snapshot["tier1_has_settings_provenance"] = bool(
                tier1_processing_snapshot.get("has_settings_provenance"),
            )
            if (
                not snapshot["tier1_has_settings_provenance"]
                and active_rec_id
                and has_loaded_raw_signals
            ):
                invalid_reason = str(
                    tier1_processing_snapshot.get(
                        "settings_provenance_invalid_reason",
                        "",
                    ) or "",
                ).strip()
                stale_signal_ids = [
                    str(signal_id).strip()
                    for signal_id in (
                        tier1_processing_snapshot.get(
                            "settings_provenance_stale_signal_ids",
                            [],
                        ) or []
                    )
                    if str(signal_id).strip()
                ]
                if (
                    invalid_reason == "signal_inventory_mismatch"
                    and stale_signal_ids
                ):
                    missing_context.append(
                        "Tier 1 settings for active recording "
                        f"'{active_rec_id}' have signal-scoped provenance that "
                        "does not match the current raw-signal inventory ("
                        + ", ".join(stale_signal_ids[:5])
                        + "); re-run Tier 1 before relying on exports or AI "
                        "interpretation."
                    )
                else:
                    missing_context.append(
                        "Tier 1 settings for active recording "
                        f"'{active_rec_id}' are not backed by current processing "
                        "provenance; re-run Tier 1 before relying on exports or "
                        "AI interpretation."
                    )

        tier1_settings_provenance = tier1_processing_snapshot.get(
            "settings_provenance",
        )
        if isinstance(tier1_settings_provenance, dict):
            snapshot["tier1_settings_provenance"] = tier1_settings_provenance

        active_recording_edits = tier1_processing_snapshot.get(
            "manual_peak_edit_summary",
        )
        if isinstance(active_recording_edits, dict) and active_recording_edits:
            snapshot["tier1_active_recording_manual_edits"] = (
                active_recording_edits
            )

        tier1_config_relevant = (
            has_recording_override
            or study_default_origin == "study_default"
            or bool(snapshot.get("tier1_config_fallbacks"))
            or bool(snapshot.get("tier1_study_default_fallbacks"))
        )
        resolved_tier1_config = tier1_processing_snapshot.get("effective_config")
        if tier1_config_relevant and isinstance(resolved_tier1_config, dict):
            tier1_config_dict = resolved_tier1_config

    should_validate_raw_tier1_state = (
        tier1_config_dict is None
        or "tier1_config_fallbacks" in snapshot
        or "tier1_study_default_fallbacks" in snapshot
    )
    if should_validate_raw_tier1_state:
        raw_tier1_config_dict, raw_tier1_is_override, raw_tier1_error = (
            _resolve_tier1_snapshot_config(app_state)
        )
        if tier1_config_dict is None:
            tier1_config_dict = raw_tier1_config_dict
            tier1_is_override = raw_tier1_is_override
        if raw_tier1_error:
            tier1_error = raw_tier1_error
    if tier1_error:
        missing_context.append(tier1_error)
    if tier1_config_dict is not None:
        snapshot["tier1_config"] = tier1_config_dict
    if tier1_is_override:
        snapshot["tier1_config_is_override"] = True
    if isinstance(snapshot.get("tier1_config"), dict):
        per_signal_overrides = snapshot["tier1_config"].get(
            "per_signal_overrides", {},
        )
        if isinstance(per_signal_overrides, dict) and per_signal_overrides:
            snapshot["tier1_per_signal_overrides"] = {
                str(sig_id): dict(overrides)
                for sig_id, overrides in per_signal_overrides.items()
                if isinstance(sig_id, str) and isinstance(overrides, dict)
            }

    tier1_result = safe_context.get("tier1_result")
    tier1_summary = _serialize_tier1_result_summary(tier1_result)
    if tier1_summary:
        snapshot["tier1_result_summary"] = tier1_summary
    raw_channels_detected = len(session_raw_signals) if isinstance(session_raw_signals, dict) else 0
    derived_created = int(tier1_summary.get("n_derived_signals", 0) or 0)
    snapshot["tier1_applicability"] = {
        "applicable": bool(raw_channels_detected or derived_created),
        "reason": (
            "raw_channels_detected"
            if raw_channels_detected
            else (
                "tier1_derivatives_present"
                if derived_created
                else (
                    "finapres_csv_beat_level_import"
                    if recording_obj is not None
                    and recording_obj.format == "finapres_csv"
                    else "no_raw_tier1_channels_detected"
                )
            )
        ),
        "raw_channels_detected": raw_channels_detected,
        "derived_signals_created": derived_created,
        "provenance_available": bool(snapshot.get("tier1_has_settings_provenance")),
    }

    # ── freshness ────────────────────────────────────────────────
    restore_warnings = safe_context.get("restore_warnings", [])
    snapshot["freshness"] = {
        "study_last_saved": (study.updated_at if study else ""),
        "session_cache_flushed": bool(
            safe_context.get("session_cache_flushed", True)
        ),
        "restore_warnings": list(restore_warnings) if restore_warnings else [],
        "unsaved_changes": bool(
            safe_context.get("unsaved_changes", False)
        ),
    }
    if restore_warnings:
        missing_context.append(
            f"Study was restored with {len(restore_warnings)} warning(s): "
            + "; ".join(str(w) for w in restore_warnings[:3])
        )

    # ── active operation ─────────────────────────────────────────
    snapshot["active_operation"] = None

    # ── ingest diagnostics ───────────────────────────────────────
    ingest_diag = safe_context.get("ingest_diagnostics")
    count_fields = ("warning_count", "error_count")
    if isinstance(ingest_diag, dict) and any(
        key in ingest_diag for key in count_fields
    ):
        counts = (ingest_diag.get(key) for key in count_fields)
        ingest_issue_count = sum(
            count for count in counts if type(count) is int and count > 0
        )
    elif isinstance(ingest_diag, (list, dict)):
        ingest_issue_count = len(ingest_diag)
    else:
        ingest_issue_count = int(bool(ingest_diag))
    snapshot["ingest_diagnostics"] = {
        "has_issues": bool(ingest_issue_count),
        "count": ingest_issue_count,
    }

    # ── multi-scope: participant / study / export ─────────────────
    if scope in ("participant", "study", "export") and study is not None:
        active_participant_id = rec_context.get("participant_id", "")

        # Build per-participant structure
        study_participants: List[Dict[str, Any]] = []
        _designed_study = bool(getattr(study, "preserve_empty_structure", False))
        for pid, participant in study.participants.items():
            # Skip non-active participant in participant scope
            if scope == "participant" and pid != active_participant_id:
                continue

            cohort_path = _cohort_path_for_participant(study, pid)
            p_entry: Dict[str, Any] = {
                "participant_id": pid,
                "group_id": getattr(participant, "group_id", None),
                "cohort_path": _cohort_path_value(cohort_path),
                "demographics": dict(participant.demographics) if participant.demographics else {},
                "session_count": len(participant.sessions),
                "recordings": [],
                "slot_summary": {
                    "unfilled": 0,
                    "signal_slots_total": 0,
                    "signal_slots_expected": 0,
                    "signal_slots_bound": 0,
                },
            }

            for sid, session in participant.sessions.items():
                for rec in session.recordings:
                    slot_counts = _slot_counts(rec)
                    for key, value in slot_counts.items():
                        p_entry["slot_summary"][key] += value
                    # Omit unfilled builder slots in a designed study so the AI's
                    # per-recording rows match the real (analyzable) recordings.
                    is_unfilled = _is_unfilled_builder_slot(study, rec)
                    if is_unfilled:
                        p_entry["slot_summary"]["unfilled"] += 1
                    if _designed_study and is_unfilled:
                        continue
                    rec_summary = _build_recording_summary(
                        rec,
                        pid,
                        session.label,
                        app_state,
                        mode=mode,
                        recording_review_map=recording_review_map,
                        session_signal_reviews=session_signal_reviews_map,
                        recordings_with_manual_edits=recordings_with_manual_edits,
                        cohort_path=_cohort_path_value(cohort_path),
                        is_unfilled=is_unfilled,
                        qc_stale=rec.id in stale_qc_recordings,
                    )
                    p_entry["recordings"].append(rec_summary)

            # Participant-level rollup
            rec_statuses = [r.get("review_status", "pending")
                            for r in p_entry["recordings"]]
            if all(s == "approved" for s in rec_statuses) and rec_statuses:
                p_entry["rollup_status"] = "approved"
            elif any(s == "rejected" for s in rec_statuses):
                p_entry["rollup_status"] = "rejected"
            elif any(s == "analyzed" for s in rec_statuses):
                p_entry["rollup_status"] = "analyzed"
            else:
                p_entry["rollup_status"] = "pending"

            study_participants.append(p_entry)

        snapshot["study_participants"] = study_participants

        # Study-wide consistency checks for study/export scope
        if scope in ("study", "export"):
            all_rec_reviews = {
                str(recording_id): str(status)
                for recording_id, status in recording_review_map.items()
                if str(recording_id) in study_recording_ids
            }
            total_recs = len(study_recording_ids)
            approved_recs = sum(
                1 for s in all_rec_reviews.values() if s == "approved"
            )
            snapshot["study_summary"] = {
                "total_participants": len(study_participants),
                "total_recordings": total_recs,
                "approved_recordings": approved_recs,
                "rejected_recordings": sum(
                    1 for s in all_rec_reviews.values() if s == "rejected"
                ),
                "pending_recordings": total_recs - sum(
                    1 for s in all_rec_reviews.values()
                    if s in ("approved", "rejected", "analyzed")
                ),
                "recordings_with_manual_edits": len(
                    [
                        rec_id
                        for rec_id in recordings_with_manual_edits
                        if str(rec_id) in study_recording_ids
                    ]
                ),
                "all_study_signals": list(app_state.all_study_signals),
                "study_selected_signals": (
                    list(app_state.study_selected_signals)
                    if app_state.study_selected_signals is not None
                    else None
                ),
            }

    # ── BIDS readiness assessment (study + export scopes) ─────────
    if scope in ("study", "export") and study is not None:
        tier1_signal_inventory: Dict[str, List[str]] = {}
        tier1_inventory_getter = getattr(
            app_state,
            "get_all_recording_tier1_signal_inventory",
            None,
        )
        if callable(tier1_inventory_getter):
            try:
                candidate_inventory = tier1_inventory_getter()
                if isinstance(candidate_inventory, dict):
                    tier1_signal_inventory = {
                        str(recording_id): [
                            str(signal_id)
                            for signal_id in signal_ids
                            if str(signal_id).strip()
                        ]
                        for recording_id, signal_ids in candidate_inventory.items()
                        if str(recording_id).strip()
                        and isinstance(signal_ids, list)
                    }
            except Exception as exc:
                missing_context.append(
                    "Tier 1 raw-signal inventory could not be read "
                    f"({_format_exception_message(exc)})."
                )
        tier1_report: Dict[str, Any] = {}
        tier1_report_builder = getattr(app_state, "build_tier1_settings_report", None)
        if callable(tier1_report_builder):
            try:
                candidate_report = tier1_report_builder(
                    recording_ids=sorted(study_recording_ids),
                )
                if isinstance(candidate_report, dict):
                    tier1_report = candidate_report
            except Exception as exc:
                missing_context.append(
                    "Tier 1 settings report could not be built "
                    f"({_format_exception_message(exc)})."
                )

        tier1_export_readiness = build_tier1_study_export_readiness(
            study=study,
            tier1_settings_report=tier1_report,
            tier1_signal_inventory=tier1_signal_inventory,
        )
        required_fields = {
            "dataset_name": bool(bids_metadata_dict.get("dataset_name")),
            "description": bool(bids_metadata_dict.get("description")),
            "license": bool(bids_metadata_dict.get("license")),
            "authors": bool(bids_metadata_dict.get("authors")),
        }
        recommended_fields = {
            "task_name": bool(bids_metadata_dict.get("task_name")),
            "task_description": bool(bids_metadata_dict.get("task_description")),
            "doi": bool(bids_metadata_dict.get("doi")),
            "how_to_cite": bool(bids_metadata_dict.get("how_to_cite")),
            "keywords": bool(bids_metadata_dict.get("keywords")),
            "funding": bool(bids_metadata_dict.get("funding")),
            "ethics_approval": bool(bids_metadata_dict.get("ethics_approval")),
            "consent_statement": bool(bids_metadata_dict.get("consent_statement")),
            "institution_name": bool(bids_metadata_dict.get("institution_name")),
            "repo_url": bool(bids_metadata_dict.get("repo_url")),
            "data_access": bool(bids_metadata_dict.get("data_access")),
        }
        # Demographics completeness
        n_with_demographics = sum(
            1 for p in study.participants.values()
            if p.demographics
        )
        snapshot["export_readiness"] = {
            "bids_required_fields": required_fields,
            "bids_required_complete": all(required_fields.values()),
            "bids_recommended_fields": recommended_fields,
            "bids_recommended_complete": all(recommended_fields.values()),
            "participants_with_demographics": n_with_demographics,
            "participants_total": len(study.participants),
            "demographics_coverage_pct": round(
                n_with_demographics / max(len(study.participants), 1) * 100, 1
            ),
            "tier1_import_recordings_total": int(
                tier1_export_readiness.get("tier1_import_recordings_total", 0) or 0
            ),
            "tier1_recordings_total": int(
                tier1_export_readiness.get("tier1_recordings_total", 0) or 0
            ),
            "tier1_recordings_with_provenance": int(
                tier1_export_readiness.get(
                    "tier1_recordings_with_provenance",
                    0,
                )
                or 0
            ),
            "tier1_recordings_missing_provenance_count": int(
                tier1_export_readiness.get(
                    "tier1_recordings_missing_provenance_count",
                    0,
                )
                or 0
            ),
            "tier1_recordings_missing_provenance": list(
                tier1_export_readiness.get(
                    "tier1_recordings_missing_provenance",
                    [],
                )
                or []
            ),
            "tier1_recordings_missing_inventory": list(
                tier1_export_readiness.get(
                    "tier1_recordings_missing_inventory",
                    [],
                )
                or []
            ),
            "bids_recordings_total": int(
                bids_recording_readiness.get("total_recordings", 0) or 0
            ),
            "bids_sampling_frequency_complete": bool(
                bids_recording_readiness.get("sampling_frequency_complete", True)
            ),
            "bids_sampling_frequency_present_count": int(
                bids_recording_readiness.get(
                    "sampling_frequency_present_count",
                    0,
                )
                or 0
            ),
            "bids_sampling_frequency_issue_count": int(
                bids_recording_readiness.get(
                    "sampling_frequency_issue_count",
                    0,
                )
                or 0
            ),
            "bids_sampling_frequency_issues": list(
                bids_recording_readiness.get("sampling_frequency_issues", [])
                or []
            ),
            "bids_task_label_fallback_count": int(
                bids_recording_readiness.get("task_label_fallback_count", 0)
                or 0
            ),
            "bids_task_label_fallbacks": list(
                bids_recording_readiness.get("task_label_fallbacks", []) or []
            ),
            "bids_filename_warning_count": int(
                bids_recording_readiness.get("filename_warning_count", 0) or 0
            ),
            "bids_filename_warnings": list(
                bids_recording_readiness.get("filename_warnings", []) or []
            ),
            "bids_blocking_issue_count": int(
                bids_recording_readiness.get("blocking_issue_count", 0) or 0
            ),
            "bids_blocking_issues": list(
                bids_recording_readiness.get("blocking_issues", []) or []
            ),
        }

    # Per-recording export preflight summary
    _as = getattr(study, "analysis_state", {}) if study else {}
    if not isinstance(_as, dict):
        _as = {}
    per_rec = _as.get("per_recording", {})
    rec_review = _as.get("recording_review", {})
    if isinstance(per_rec, dict) and study_recording_ids:
        n_analyzed = sum(
            1 for rid in study_recording_ids
            if isinstance(per_rec.get(rid, {}), dict)
            and per_rec.get(rid, {}).get("segment_results")
            and str(rid) not in stale_segment_recordings
        )
        n_qc = sum(
            1 for rid in study_recording_ids
            if isinstance(per_rec.get(rid, {}), dict)
            and per_rec.get(rid, {}).get("qc_results")
            and str(rid) not in stale_qc_recordings
        )
        n_approved = sum(
            1 for rid in study_recording_ids
            if (rec_review.get(rid) if isinstance(rec_review, dict) else None)
            == "approved"
        )
        snapshot["export_preflight"] = {
            "total_recordings": len(study_recording_ids),
            "analyzed": n_analyzed,
            "qc_run": n_qc,
            "approved": n_approved,
            "stale_segment_results": len(
                set(map(str, study_recording_ids)) & stale_segment_recordings
            ),
            "stale_qc_results": len(
                set(map(str, study_recording_ids)) & stale_qc_recordings
            ),
        }
        if stale_segment_recordings:
            missing_context.append(
                "Some stored segment results are stale after upstream changes; "
                "refresh results (F7) before treating them as current."
            )
        if stale_qc_recordings:
            missing_context.append(
                "Some stored QC results are stale after upstream changes; "
                "run QC (F6) before treating QC flags as current."
            )

    # Cross-recording comparison summary (for AI outlier detection)
    if isinstance(per_rec, dict) and len(study_recording_ids) >= 2:
        try:
            from nova_services.comparison_service import (
                collect_available_segment_names,
            )
            seg_names = collect_available_segment_names(study, _as)
            if seg_names:
                snapshot["comparison_summary"] = {
                    "available_segments": seg_names,
                    "recordings_with_results": snapshot.get(
                        "export_preflight", {},
                    ).get("analyzed", 0),
                }
        except Exception:
            logger.warning("Comparison summary skipped", exc_info=True)

    snapshot["scope_summary"] = _build_scope_summary(snapshot)
    snapshot["references"] = _build_references_block()["references"]
    snapshot["threshold_origin"] = _build_references_block()["threshold_origin"]

    # ── missing context checks ───────────────────────────────────

    # Segment results requested but not computed
    if (app_state.stage in ("REVIEW", "EXPORT")
            and seg_defs and not has_segments_computed):
        missing_context.append(
            "Segment definitions exist but refreshed results are not "
            "available yet. Export preview/export can refresh them when "
            "inputs are current."
        )

    # Session signals unavailable
    if (active_rec_id and session_signals is None
            and app_state.stage not in ("UPLOAD",)):
        missing_context.append(
            f"Session signal data is not loaded for recording "
            f"{active_rec_id} — signal-level analysis context unavailable"
        )

    # Import profile without column mapping
    if (recording_obj is not None and recording_obj.import_profile
            and not recording_obj.column_mapping):
        missing_context.append(
            f"Recording uses import profile '{recording_obj.import_profile}' "
            f"but no column mapping was persisted"
        )

    # Missing source files
    if study is not None:
        missing_sources = [
            rec.id
            for rec in _iter_study_recordings(study) or []
            if not rec.source_paths
        ]
        if missing_sources:
            missing_context.append(
                f"Study has {len(missing_sources)} recording(s) with "
                f"missing source files: {', '.join(missing_sources[:5])}"
            )

    # Manual edits but no signal arrays
    if (active_rec_id in recordings_with_manual_edits
            and session_signals is None):
        missing_context.append(
            f"Recording {active_rec_id} has manual edit history but "
            f"signal arrays could not be loaded for context"
        )

    # Methods text
    methods_text_value = safe_context.get("methods_text")
    if not methods_text_value:
        missing_context.append(
            "Methods text has not been generated for this study"
        )
    elif _is_artifact_generation_failure(methods_text_value, label="Methods"):
        missing_context.append(
            "Methods text generation failed; treat methods text as unavailable"
        )

    # BIDS metadata gaps
    if study is not None:
        if not bids_metadata_dict.get("task_name"):
            missing_context.append(
                "BIDS task label is using fallback 'task-unknown' "
                "(user has not set task_name)"
            )
        if not bids_metadata_dict.get("license"):
            missing_context.append("BIDS license field is empty")
        if not bids_metadata_dict.get("authors"):
            missing_context.append("BIDS authors list is empty")
        if not bids_metadata_dict.get("description"):
            missing_context.append("BIDS dataset description is empty")
        export_readiness = snapshot.get("export_readiness", {})
        if isinstance(export_readiness, dict):
            missing_inventory = list(
                export_readiness.get("tier1_recordings_missing_inventory", []) or []
            )
            if missing_inventory:
                missing_context.append(
                    "Tier 1 raw-signal inventory is unknown for "
                    f"{len(missing_inventory)} import-path recording(s): "
                    + ", ".join(missing_inventory[:5])
                    + ". Load these recordings once before relying on "
                    "study-wide export readiness."
                )
            missing_provenance = list(
                export_readiness.get("tier1_recordings_missing_provenance", []) or []
            )
            if missing_provenance:
                missing_context.append(
                    "Tier 1 settings provenance is missing for "
                    f"{len(missing_provenance)} raw-signal recording(s): "
                    + ", ".join(missing_provenance[:5])
                    + ". Re-run Tier 1 before relying on exported "
                    "analytical data."
                )

    # Fallback signal identities
    if signal_identity:
        fallback_signals = [
            k for k, v in signal_identity.items()
            if v.get("resolution") == "fallback"
        ]
        if fallback_signals:
            missing_context.append(
                f"{len(fallback_signals)} signal(s) resolved via "
                f"fallback sanitization: {', '.join(fallback_signals[:5])}"
            )

    # Ingest diagnostics
    if ingest_issue_count:
        missing_context.append(
            "Ingest diagnostics were raised during file parsing"
        )

    # Pending signals at EXPORT
    if app_state.stage == "EXPORT":
        review_scope = snapshot.get("signal_review_scope", {})
        sig_review = (
            review_scope.get("selected_signal_review")
            or review_scope.get("current_session_signal_review")
            or app_state.signal_review
        )
        scope_name = (
            "selected analysis signal(s)"
            if review_scope.get("selected_signal_review")
            else "current session signal(s)"
        )
        pending = [s for s, st in sig_review.items() if st == "pending"]
        if pending:
            missing_context.append(
                f"{len(pending)} {scope_name} still pending review at "
                f"EXPORT stage: {', '.join(pending[:5])}"
            )
        approved = [s for s, st in sig_review.items() if st == "approved"]
        if not approved and sig_review:
            warning_index = len(missing_context)
            missing_context.append(
                "No signals explicitly approved — export will include "
                "ALL session signals with a warning"
            )

            if len(missing_context) > warning_index:
                missing_context[warning_index] = (
                    "No selected/current-session signals explicitly approved - "
                    "export will include ALL session signals with a warning"
                )

        if not approved and sig_review:
            fallback_scope_text = (
                "selected analysis signals"
                if review_scope.get("selected_signal_review")
                else "ALL current-session signals"
            )
            missing_context[-1] = (
                "No selected/current-session signals explicitly approved - "
                f"export fallback will include {fallback_scope_text} with a warning"
            )

    # Segment duration adequacy.  Use the resolved segment configuration rather
    # than the legacy 120 s direct-API floor.
    if has_segments_computed and seg_defs:
        default_freq_duration_sec = 300.0
        configured_freq_duration = (
            seg_config_dict.get("min_freq_duration_sec", default_freq_duration_sec)
            if isinstance(seg_config_dict, dict)
            else default_freq_duration_sec
        )
        try:
            min_freq_duration_sec = float(configured_freq_duration)
        except (TypeError, ValueError):
            min_freq_duration_sec = default_freq_duration_sec
        if not math.isfinite(min_freq_duration_sec) or min_freq_duration_sec <= 0:
            min_freq_duration_sec = default_freq_duration_sec

        for seg_def in seg_defs:
            if isinstance(seg_def, dict):
                duration = seg_def.get("duration_sec")
                if duration is None:
                    duration = seg_def.get("stop_sec", 0) - seg_def.get("start_sec", 0)
                seg_name = seg_def.get("name", "unnamed")
                if 0 < duration < min_freq_duration_sec:
                    missing_context.append(
                        f"Segment '{seg_name}' is {duration:.0f}s "
                        f"(< configured {min_freq_duration_sec:g}s duration gate) — "
                        "frequency-domain ineligible by duration"
                    )
                elif (
                    min_freq_duration_sec < default_freq_duration_sec
                    and min_freq_duration_sec <= duration < default_freq_duration_sec
                ):
                    missing_context.append(
                        f"Segment '{seg_name}' is {duration:.0f}s "
                        f"and meets the user-configured {min_freq_duration_sec:g}s "
                        "duration gate, but is shorter than the 300s software default; "
                        "eligibility does not establish spectral reliability"
                    )

    snapshot["missing_context"] = missing_context
    snapshot["methods_text"] = _build_methods_text_status(
        safe_context,
        snapshot,
    )
    snapshot["artifact_freshness"] = _build_artifact_freshness(
        snapshot,
        safe_context,
    )
    snapshot["internal_consistency_check"] = _build_internal_consistency_check(
        snapshot,
    )

    # ── readiness scoring ────────────────────────────────────────
    snapshot["ai_authority"] = _build_ai_authority_context(snapshot)
    snapshot["autonomy_run_summary"] = _build_autonomy_run_summary(safe_context)
    snapshot["readiness"] = _compute_readiness(snapshot, app_state)
    snapshot["llm_safe_summary"] = _build_llm_safe_summary(snapshot)
    snapshot["readiness_rollup"] = _build_readiness_rollup(snapshot)

    # ── apply redaction ──────────────────────────────────────────
    if pseudonymize_ids or omit_demographics or redact_paths:
        _redact_snapshot(
            snapshot,
            pseudonymize_ids=pseudonymize_ids,
            redact_paths=redact_paths,
            omit_demographics=omit_demographics,
            participant_id_map=participant_id_map,
            reference_map=(
                reference_map or get_opaque_reference_map(app_state)
                if pseudonymize_ids else None
            ),
        )

    report_header = _build_report_header(snapshot)
    authoritative_summary = _build_authoritative_state_summary(snapshot)
    ordered_snapshot = {
        "report_header": report_header,
        "authoritative_state_summary": authoritative_summary,
    }
    ordered_snapshot.update(snapshot)
    snapshot.clear()
    snapshot.update(ordered_snapshot)

    import sys as _sys
    _snapshot_size = _sys.getsizeof(str(snapshot))
    _signals_in = []
    _cs = snapshot.get("current_session")
    if isinstance(_cs, dict):
        _sigs = _cs.get("signals")
        if isinstance(_sigs, (dict, list)):
            _signals_in = (list(_sigs.keys()) if isinstance(_sigs, dict)
                           else [s.get("signal_id", "")
                                 for s in _sigs if isinstance(s, dict)])
    diag.event("ai.context.snapshot_built", {
        "snapshot_mode": mode,
        "scope": scope,
        "n_signals_included": len(_signals_in),
        "signals_in_snapshot": _signals_in[:20],
        "snapshot_size_bytes": _snapshot_size,
    }, level="debug")

    return snapshot


# ── readiness scoring ────────────────────────────────────────────────

def _compute_readiness(
    snapshot: Dict[str, Any],
    app_state: Any,
) -> Dict[str, Any]:
    """Compute per-stage readiness checks with pass/fail/warning status."""
    stage = str(snapshot.get("pipeline_stage", "UPLOAD") or "UPLOAD")
    readiness_stage = stage
    checks: Dict[str, List[Dict[str, Any]]] = {}

    # UPLOAD checks
    upload_checks: List[Dict[str, Any]] = []
    study = snapshot.get("study")
    if study:
        upload_checks.append({
            "check": "Study loaded",
            "status": "pass",
        })
        recs = study.get("recordings", 0)
        upload_checks.append({
            "check": "Recordings present",
            "status": "pass" if recs > 0 else "fail",
            "detail": f"{recs} recording(s)",
        })
    else:
        upload_checks.append({
            "check": "Study loaded",
            "status": "fail",
        })
    # Source files
    mc = snapshot.get("missing_context", [])
    has_missing_sources = any("missing source" in w.lower() for w in mc)
    upload_checks.append({
        "check": "Source files linked",
        "status": "fail" if has_missing_sources else "pass",
    })
    has_ingest_issues = snapshot.get("ingest_diagnostics", {}).get("has_issues", False)
    upload_checks.append({
        "check": "No ingest diagnostics",
        "status": "warning" if has_ingest_issues else "pass",
    })
    checks["UPLOAD"] = upload_checks

    # PREPROCESS checks
    preprocess_checks: List[Dict[str, Any]] = []
    sigs = snapshot.get("signals", {})
    selected = sigs.get("selected", [])
    preprocess_checks.append({
        "check": "Signals selected",
        "status": "pass" if selected else "fail",
        "detail": f"{len(selected)} signal(s)",
    })
    det = snapshot.get("detection", {})
    assignments = det.get("signal_assignments", {})
    unassigned = [s for s in selected if s not in assignments]
    preprocess_checks.append({
        "check": "Detection profiles assigned",
        "status": "pass" if not unassigned else "warning",
        "detail": f"{len(unassigned)} unassigned" if unassigned else "all assigned",
    })
    burden = det.get("results", {})
    selected_with_detection = [
        str(signal_name)
        for signal_name in selected
        if str(signal_name) in burden
    ]
    selected_missing_detection = [
        str(signal_name)
        for signal_name in selected
        if str(signal_name) not in burden
    ]
    if selected_missing_detection:
        detection_status = "fail"
        detection_detail = (
            f"{len(selected_with_detection)}/{len(selected)} selected signal(s) "
            "processed; missing: "
            + ", ".join(selected_missing_detection[:5])
        )
    elif selected:
        detection_status = "pass"
        detection_detail = f"{len(selected_with_detection)} selected signal(s) processed"
    elif burden:
        detection_status = "warning"
        detection_detail = (
            f"{len(burden)} signal(s) processed but no signals are selected"
        )
    else:
        detection_status = "fail"
        detection_detail = "not run"
    preprocess_checks.append({
        "check": "Detection results exist",
        "status": detection_status,
        "detail": detection_detail,
    })
    checks["PREPROCESS"] = preprocess_checks

    # QC checks.
    qc_checks: List[Dict[str, Any]] = []
    qc = snapshot.get("qc", {})
    qc_flags = qc.get("flags", {})
    qc_coverage = qc.get("signal_coverage", {})
    qc_covered_signals = set(qc_coverage.get("signals", []) or [])
    if not qc_covered_signals:
        qc_covered_signals = {
            str(signal_name)
            for signal_name, value in qc_flags.items()
            if isinstance(value, dict)
        }
    qc_expected = _selected_qc_expected_from_snapshot(snapshot, selected)
    covered_categories = {
        category
        for signal_name in qc_covered_signals
        for category in [_qc_category_name_from_snapshot(snapshot, str(signal_name))]
        if category is not None
    }
    selected_with_qc = [
        signal_name
        for signal_name in qc_expected
        if (
            signal_name in qc_covered_signals
            or _qc_category_name_from_snapshot(snapshot, signal_name)
            in covered_categories
        )
    ]
    selected_missing_qc = [
        signal_name
        for signal_name in qc_expected
        if signal_name not in selected_with_qc
    ]
    if selected_missing_qc:
        qc_run_status = "fail"
        qc_run_detail = (
            f"{len(selected_with_qc)}/{len(qc_expected)} QC-eligible selected "
            "signal(s) have QC; "
            "missing: "
            + ", ".join(selected_missing_qc[:5])
        )
    elif selected:
        qc_run_status = "pass" if qc_covered_signals else "fail"
        qc_run_detail = (
            f"{len(selected_with_qc)} QC-eligible selected signal(s) have QC"
            if qc_covered_signals
            else "not run"
        )
    elif qc_flags or qc_covered_signals:
        qc_run_status = "warning"
        qc_run_detail = "QC exists but no signals are selected"
    else:
        qc_run_status = "fail"
        qc_run_detail = "not run"
    qc_checks.append({
        "check": "QC pipeline run",
        "status": qc_run_status,
        "detail": qc_run_detail,
    })
    if qc_run_status == "pass":
        qc_review_status = "pass"
        qc_review_detail = (
            "QC evidence is available for selected signals; approve or reject "
            "signals in the Signals table"
        )
    else:
        qc_review_status = "info"
        qc_review_detail = (
            "run QC for selected signals before making review decisions"
        )
    qc_checks.append({
        "check": "QC evidence for signal review",
        "status": qc_review_status,
        "detail": qc_review_detail,
    })
    if qc_flags:
        has_signal_keyed_flags = any(
            isinstance(v, dict) for v in qc_flags.values()
        )
        if selected and has_signal_keyed_flags:
            scoped_qc_flags = {
                str(signal_name): qc_flags.get(str(signal_name), {})
                for signal_name in selected
                if str(signal_name) in qc_flags
            }
        else:
            scoped_qc_flags = qc_flags
        if any(isinstance(v, dict) for v in scoped_qc_flags.values()):
            n_flagged = sum(
                1 for sig_flags in scoped_qc_flags.values()
                if isinstance(sig_flags, dict)
                and any(v == "flagged" for v in sig_flags.values())
            )
        else:
            n_flagged = sum(1 for value in scoped_qc_flags.values() if bool(value))
        qc_checks.append({
            "check": "Retained QC flag summary",
            "status": "warning" if n_flagged > 0 else "pass",
            "detail": f"{n_flagged} signal(s) with flags",
        })
    checks["QC"] = qc_checks

    # REVIEW checks
    review_checks: List[Dict[str, Any]] = []
    sig_review = snapshot.get("signal_review", {})
    review_scope = snapshot.get("signal_review_scope", {})
    readiness_review = (
        review_scope.get("selected_signal_review")
        or review_scope.get("current_session_signal_review")
        or sig_review
    )
    readiness_scope = str(
        review_scope.get("readiness_scope", "stored_signal_review")
    )
    pending = [s for s, st in readiness_review.items() if st == "pending"]
    approved = [s for s, st in readiness_review.items() if st == "approved"]
    unselected_count = int(
        review_scope.get("unselected_current_signal_count", 0) or 0
    )
    scope_label = (
        "selected analysis signal(s)"
        if readiness_scope == "selected_signal_review"
        else "current session signal(s)"
    )
    review_detail = (
        f"{len(pending)} pending, {len(approved)} approved "
        f"in {len(readiness_review)} {scope_label}"
    )
    if unselected_count and readiness_scope == "selected_signal_review":
        review_detail += (
            f"; {unselected_count} unselected current-session signal(s) "
            "not counted"
        )
    review_checks.append({
        "check": "Signal reviews complete",
        "status": "pass" if not pending else "warning",
        "detail": review_detail,
    })
    segs = snapshot.get("segments", {})
    seg_defs = segs.get("definitions", [])
    review_checks.append({
        "check": "Segments defined",
        "status": "pass" if seg_defs else "fail",
        "detail": f"{len(seg_defs)} segment(s)",
    })
    seg_computed = segs.get("computed", False)
    review_checks.append({
        "check": "Segment results available",
        "status": "pass" if seg_computed else ("warning" if seg_defs else "fail"),
    })
    stale = segs.get("has_edits_since_computation", False)
    if stale:
        review_checks.append({
            "check": "Segment results current",
            "status": "warning",
            "detail": (
                "Manual edits since last refresh; use Refresh Results (F7) "
                "or export preview/export"
            ),
        })
    edits = snapshot.get("manual_edits", {})
    depth = edits.get("undo_stack_depth", 0)
    if depth > 0:
        review_checks.append({
            "check": "Manual edit activity",
            "status": "info",
            "detail": f"{depth} edit(s) in undo stack",
        })
    checks["REVIEW"] = review_checks

    # EXPORT checks
    export_checks: List[Dict[str, Any]] = []
    backend_approved = [s for s, st in sig_review.items() if st == "approved"]
    selected_approved = [
        s for s, st in readiness_review.items() if st == "approved"
    ]
    fallback_scope_text = (
        "selected analysis signal(s)"
        if readiness_scope == "selected_signal_review"
        else "current-session signal(s)"
    )
    export_detail = (
        f"{len(selected_approved)} approved in {fallback_scope_text}"
        if selected_approved
        else (
            "none approved - export fallback will include "
            f"{len(readiness_review)} {fallback_scope_text}"
        )
    )
    if backend_approved and len(selected_approved) != len(backend_approved):
        export_detail += (
            f"; {len(backend_approved)} stored approval(s) outside visible "
            "export scope not counted"
        )
    export_checks.append({
        "check": "Approved signals for export",
        "status": "pass" if approved else "warning",
        "detail": (
            f"{len(approved)} approved"
            if approved
            else "none approved — export will include ALL signals"
        ),
    })
    export_checks[-1]["status"] = "pass" if selected_approved else "warning"
    export_checks[-1]["detail"] = export_detail
    bids = snapshot.get("bids_metadata", {})
    bids_required_ok = all([
        bool(bids.get("dataset_name")),
        bool(bids.get("description")),
        bool(bids.get("license")),
        bool(bids.get("authors")),
    ])
    export_checks.append({
        "check": "BIDS required metadata",
        "status": "pass" if bids_required_ok else "warning",
    })
    export_readiness = snapshot.get("export_readiness", {})
    bids_sampling_issue_count = int(
        export_readiness.get("bids_sampling_frequency_issue_count", 0) or 0
    )
    bids_recordings_total = int(
        export_readiness.get("bids_recordings_total", 0) or 0
    )
    bids_sampling_present = int(
        export_readiness.get("bids_sampling_frequency_present_count", 0) or 0
    )
    export_checks.append({
        "check": "BIDS SamplingFrequency coverage",
        "status": "fail" if bids_sampling_issue_count else "pass",
        "detail": (
            f"{bids_sampling_present}/{bids_recordings_total} recording(s) "
            "have valid SamplingFrequency"
        ),
    })
    recommended_fields = export_readiness.get("bids_recommended_fields", {})
    missing_recommended = [
        name for name, is_present in recommended_fields.items() if not is_present
    ]
    export_checks.append({
        "check": "BIDS recommended metadata",
        "status": "pass" if not missing_recommended else "warning",
        "detail": (
            "all present"
            if not missing_recommended
            else f"{len(missing_recommended)} field(s) missing"
        ),
    })
    demographics_total = int(export_readiness.get("participants_total", 0) or 0)
    demographics_present = int(
        export_readiness.get("participants_with_demographics", 0) or 0
    )
    demographics_pct = export_readiness.get("demographics_coverage_pct", 0)
    export_checks.append({
        "check": "Participant demographics coverage",
        "status": (
            "pass"
            if demographics_total == 0 or demographics_present == demographics_total
            else "warning"
        ),
        "detail": (
            f"{demographics_present}/{demographics_total} participants "
            f"({demographics_pct}%)"
        ),
    })
    tier1_import_total = int(
        export_readiness.get("tier1_import_recordings_total", 0) or 0
    )
    tier1_total = int(export_readiness.get("tier1_recordings_total", 0) or 0)
    tier1_with_provenance = int(
        export_readiness.get("tier1_recordings_with_provenance", 0) or 0
    )
    tier1_missing_provenance = int(
        export_readiness.get("tier1_recordings_missing_provenance_count", 0) or 0
    )
    tier1_missing_inventory = list(
        export_readiness.get("tier1_recordings_missing_inventory", []) or []
    )
    if tier1_import_total == 0:
        tier1_status = "pass"
        tier1_detail = "no import-path Tier 1 recordings in study"
    elif tier1_missing_inventory:
        tier1_status = "fail"
        tier1_detail = (
            f"inventory missing for {len(tier1_missing_inventory)}/"
            f"{tier1_import_total} import-path recording(s)"
        )
    elif tier1_total == 0:
        tier1_status = "pass"
        tier1_detail = "loaded import-path recordings contained no Tier 1 raw channels"
    elif tier1_missing_provenance:
        tier1_status = "fail"
        tier1_detail = (
            f"{tier1_with_provenance}/{tier1_total} raw-signal recording(s) "
            "backed by current Tier 1 provenance"
        )
    else:
        tier1_status = "pass"
        tier1_detail = (
            f"{tier1_with_provenance}/{max(tier1_total, 1)} raw-signal "
            "recording(s) backed by current Tier 1 provenance"
        )
    export_checks.append({
        "check": "Tier 1 provenance current",
        "status": tier1_status,
        "detail": tier1_detail,
    })
    task_label_fallback_count = int(
        export_readiness.get("bids_task_label_fallback_count", 0) or 0
    )
    task_label_fallback = task_label_fallback_count > 0 or any(
        "task-unknown" in w for w in mc
    )
    export_checks.append({
        "check": "BIDS labels confirmed",
        "status": "warning" if task_label_fallback else "pass",
        "detail": (
            f"{task_label_fallback_count} recording(s) using fallback task label"
            if task_label_fallback
            else "user-defined labels present"
        ),
    })
    methods_missing = any("Methods text" in w for w in mc)
    export_checks.append({
        "check": "Methods text generated",
        "status": "warning" if methods_missing else "pass",
    })
    checks["EXPORT"] = export_checks

    # Compute overall score
    current_checks = checks.get(readiness_stage, [])
    n_pass = sum(1 for c in current_checks if c["status"] == "pass")
    n_total = len(current_checks) if current_checks else 1
    score_pct = round(n_pass / n_total * 100)

    return {
        "current_stage": readiness_stage,
        "score_pct": score_pct,
        "score_summary": f"{n_pass}/{n_total} checks passed",
        "checks": checks,
    }


# ── methods/provenance generation ────────────────────────────────────

def _build_llm_safe_summary(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact top-level summary that discourages overclaiming."""
    blockers: list[dict[str, Any]] = []
    do_not_overclaim: list[str] = []

    qc_coverage = snapshot.get("qc", {}).get("signal_coverage", {})
    missing_selected = (
        qc_coverage.get("missing_selected", [])
        if isinstance(qc_coverage, dict)
        else []
    )
    if missing_selected:
        missing_expected = [
            item for item in missing_selected
            if isinstance(item, dict)
            and item.get("reason_code") != "no_qc_dispatch_rule_for_category"
        ]
        missing_category_no_dispatch = [
            item for item in missing_selected
            if isinstance(item, dict)
            and item.get("reason_code") == "no_qc_dispatch_rule_for_category"
        ]
        if missing_expected:
            affected = [
                str(item.get("signal"))
                for item in missing_expected
                if item.get("signal")
            ]
            blockers.append({
                "id": "qc_missing_selected_signal_coverage",
                "severity": "major",
                "affected_signals": affected,
                "next_action": "Run QC Pipeline",
                "shortcut": "F6",
            })
            do_not_overclaim.append(
                "QC coverage is incomplete for at least one QC-relevant selected signal."
            )
        if missing_category_no_dispatch:
            affected = [
                str(item.get("signal"))
                for item in missing_category_no_dispatch
                if item.get("signal")
            ]
            blockers.append({
                "id": "selected_signal_category_has_no_qc_dispatch_rule",
                "severity": "caution",
                "affected_signals": affected,
                "next_action": "Review signal-specific detection burden and waveform quality",
            })
            do_not_overclaim.append(
                "Some selected signal categories do not have category-specific QC masks."
            )

    segments = snapshot.get("segments", {})
    segment_defs = segments.get("definitions", []) if isinstance(segments, dict) else []
    if isinstance(segments, dict):
        if segment_defs and not bool(segments.get("computed")):
            blockers.append({
                "id": "segment_results_not_computed",
                "severity": "major",
                "segment_count": len(segment_defs),
                "segment_result_count": 0,
                "next_action": "Refresh Results",
                "shortcut": "F7",
            })
            do_not_overclaim.append(
                "Segment definitions exist, but segment statistics are not current."
            )
        if bool(segments.get("has_edits_since_computation")):
            blockers.append({
                "id": "segment_results_stale_after_edits",
                "severity": "major",
                "next_action": "Refresh Results",
                "shortcut": "F7",
            })
            do_not_overclaim.append(
                "Manual edits may have invalidated segment results."
            )

    bids = snapshot.get("bids_metadata", {})
    missing_bids: list[str] = []
    if isinstance(bids, dict):
        for field_name in ("dataset_name", "description", "license", "authors"):
            value = bids.get(field_name)
            if not value:
                missing_bids.append(field_name)
    if missing_bids:
        blockers.append({
            "id": "bids_required_metadata_missing",
            "severity": "caution",
            "missing": missing_bids,
            "next_action": "Open Study Settings",
        })

    bids_recordings = snapshot.get("bids_recording_readiness", {})
    if isinstance(bids_recordings, dict):
        sampling_issues = list(
            bids_recordings.get("sampling_frequency_issues", []) or []
        )
        if sampling_issues:
            blockers.append({
                "id": "bids_sampling_frequency_missing_or_invalid",
                "severity": "critical",
                "affected_recordings": [
                    issue.get("recording_id")
                    for issue in sampling_issues
                    if isinstance(issue, dict) and issue.get("recording_id")
                ],
                "issue_count": len(sampling_issues),
                "next_action": "Edit Recording Metadata",
                "owner_location": (
                    "Recording browser -> right-click recording -> "
                    "Edit Recording Metadata"
                ),
            })
            do_not_overclaim.append(
                "Raw BIDS export will fail for recordings without a valid SamplingFrequency."
            )
        task_fallbacks = list(
            bids_recordings.get("task_label_fallbacks", []) or []
        )
        if task_fallbacks:
            blockers.append({
                "id": "bids_task_label_fallback_used",
                "severity": "caution",
                "affected_recordings": [
                    issue.get("recording_id")
                    for issue in task_fallbacks
                    if isinstance(issue, dict) and issue.get("recording_id")
                ],
                "issue_count": len(task_fallbacks),
                "next_action": "Set session task label or BIDS task_name",
            })

    active_operation = snapshot.get("active_operation")
    if active_operation:
        blockers.append({
            "id": "active_operation_running",
            "severity": "major",
            "detail": active_operation,
        })
        do_not_overclaim.append(
            "A background operation is running; analytical outputs are provisional."
        )

    safe_conclusion = (
        "Study is not ready for final scientific export."
        if blockers
        else "No current high-level blockers were detected in the snapshot."
    )
    next_action = blockers[0] if blockers else {
        "id": "validate_export_gate",
        "next_action": "Open export preflight",
    }
    return {
        "do_not_overclaim": do_not_overclaim,
        "current_blockers": blockers,
        "next_safe_action": next_action,
        "safe_conclusion": safe_conclusion,
    }


def _build_ai_authority_context(
    snapshot: Dict[str, Any],
    *,
    current_context: str = "external_guidance_report",
) -> Dict[str, Any]:
    """Describe what each AI surface is allowed to do.

    This is intentionally declarative.  It lets external LLM reports, in-app
    chat, and autonomy observations distinguish advisory text from tool-backed
    mutation paths without inferring authority from UI labels.
    """

    active_operation = snapshot.get("active_operation")
    return {
        "current_context": current_context,
        "current_context_authority": (
            "structured_action_runtime"
            if current_context == "autonomy_observation"
            else "advisory_only"
        ),
        "active_operation_running": bool(active_operation),
        "modes": {
            "get_ai_guidance": {
                "authority": "advisory_only",
                "can_mutate_state": False,
                "confirmation_model": "not_applicable",
            },
            "exported_markdown_prompt": {
                "authority": "advisory_only",
                "can_mutate_state": False,
                "confirmation_model": "not_applicable",
            },
            "in_app_chat": {
                "authority": "apply_confirmed_tools",
                "can_mutate_state": True,
                "confirmation_model": "apply_or_skip_each_tool_call",
                "guardrails": ["workflow_validation", "apply_or_skip"],
            },
            "correction_sandbox_ai": {
                "authority": "advisory_only",
                "can_mutate_state": False,
                "confirmation_model": "not_applicable",
            },
            "recommended_autonomy": {
                "authority": "structured_action_runtime",
                "can_mutate_state": True,
                "confirmation_model": (
                    "pause_or_escalate_for_user_confirmation_before_export_writes"
                ),
                "guardrails": [
                    "deterministic_validators",
                    "pause_stop",
                    "path_validation",
                    "staged_export_confirmation",
                ],
            },
            "maximum_autonomy": {
                "authority": "structured_action_runtime_with_auto_export",
                "can_mutate_state": True,
                "confirmation_model": (
                    "requires_explicit_maximum_autonomy_risk_acknowledgement"
                ),
                "guardrails": [
                    "user_selected_output_root",
                    "deterministic_validators",
                    "final_run_summary",
                ],
            },
        },
        "global_boundaries": [
            "research_preview_not_validated",
            "do_not_invent_metadata",
            "no_silent_cross_study_memory_transfer",
            "pipeline_studio_explanatory",
        ],
    }


def _autonomy_reports_dir(safe_context: Dict[str, Any] | None = None) -> Path:
    """Return the local reports directory used for optional AI run summaries."""

    if isinstance(safe_context, dict):
        override = safe_context.get("ai_reports_dir")
        if override:
            return Path(str(override))
    env_override = os.environ.get("PHYSIOGAZING_AI_REPORTS_DIR")
    if env_override:
        return Path(env_override)
    return profile_directory() / "reports"


def _load_json_file(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except Exception as exc:
        return {"_load_error": _format_exception_message(exc)}


def _build_autonomy_run_summary(
    safe_context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Summarise the latest local autonomy report if one exists."""

    reports_dir = _autonomy_reports_dir(safe_context)
    report_path = reports_dir / "latest_autonomy_run.json"
    payload = _load_json_file(report_path)
    if payload is None:
        return {
            "available": False,
            "reason": "latest_autonomy_run.json not found",
        }
    if isinstance(payload, dict) and payload.get("_load_error"):
        return {
            "available": False,
            "reason": "latest_autonomy_run.json could not be parsed",
            "load_error": payload["_load_error"],
        }
    if not isinstance(payload, dict):
        return {
            "available": False,
            "reason": "latest_autonomy_run.json was not a JSON object",
        }

    events = payload.get("event_log", [])
    if not isinstance(events, list):
        events = []
    event_counts: dict[str, int] = {}
    memory_write_count = 0
    export_actions: list[dict[str, Any]] = []
    export_staged = False
    export_confirmed = False
    staged_export_confirmed = False
    auto_export_authorized = False
    export_confirmation_evidence_count = 0
    export_confirm_failed = False
    confirm_escalation = False

    for event in events:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type") or "")
        if event_type:
            event_counts[event_type] = event_counts.get(event_type, 0) + 1
        data = event.get("data")
        data = data if isinstance(data, dict) else {}
        action = str(data.get("action") or data.get("name") or "")

        if event_type == "action_result" and action in {
            "store_memory",
            "promote_strategy_to_memory",
            "promote_strategy_to_repository_memory",
        } and bool(data.get("success", True)):
            memory_write_count += 1

        if action in {"export_session", "export_study", "export_bids"}:
            confirmation = data.get("confirmation")
            confirmation = confirmation if isinstance(confirmation, dict) else {}
            # Only a SUCCEEDED export result is evidence that files were
            # written.  A confirmed export that failed must never be
            # reported as "confirmed_and_written".
            succeeded = (
                event_type == "action_result" and bool(data.get("success"))
            )
            staged_confirmed = succeeded and bool(
                confirmation.get("staged_export_confirmed")
            )
            auto_authorized = succeeded and bool(
                confirmation.get("auto_export_authorized")
            )
            evidence_present = bool(staged_confirmed or auto_authorized)
            if evidence_present:
                export_confirmed = True
                export_confirmation_evidence_count += 1
            if staged_confirmed:
                staged_export_confirmed = True
            if auto_authorized:
                auto_export_authorized = True
            if not evidence_present and event_type == "action_result":
                state_marker = str(
                    confirmation.get("export_confirmation_state") or ""
                )
                if state_marker == "confirmed_and_failed":
                    export_confirm_failed = True
                else:
                    export_staged = True
            action_entry = {
                "action": action,
                "event_type": event_type,
                "success": data.get("success"),
                "confirmed": evidence_present,
            }
            if confirmation:
                action_entry["confirmation"] = confirmation
            export_actions.append(action_entry)

        if event_type == "escalation":
            question = str(data.get("question") or "").lower()
            if "confirm" in question and "export" in question:
                confirm_escalation = True

    if export_confirmed:
        export_confirmation_state = "confirmed_and_written"
    elif export_confirm_failed:
        export_confirmation_state = "confirmed_and_failed"
    elif export_staged or confirm_escalation:
        export_confirmation_state = "staged_or_confirmation_requested"
    else:
        export_confirmation_state = "not_requested"

    result = payload.get("result")
    result = result if isinstance(result, dict) else {}
    info = payload.get("info")
    info = info if isinstance(info, dict) else {}
    try:
        modified_at = datetime.fromtimestamp(
            report_path.stat().st_mtime,
            timezone.utc,
        ).isoformat()
    except OSError:
        modified_at = None

    return {
        "available": True,
        "report_file": report_path.name,
        "modified_at_utc": modified_at,
        "started_at": payload.get("started_at"),
        "finished_at": payload.get("finished_at"),
        "status": result.get("status"),
        "reason": result.get("reason"),
        "steps_taken": result.get("steps_taken"),
        "autonomy_profile": info.get("autonomy_profile"),
        "maximum_autonomy_requested": bool(
            info.get("maximum_autonomy_requested")
            or result.get("maximum_autonomy_requested")
        ),
        "risk_acknowledged": bool(
            info.get("risk_acknowledged")
            or result.get("risk_acknowledged")
        ),
        "event_counts": event_counts,
        "pause_event_count": event_counts.get("paused", 0),
        "resume_event_count": event_counts.get("resumed", 0),
        "escalation_count": max(
            _safe_len(payload.get("escalations")),
            event_counts.get("escalation", 0),
        ),
        "error_count": _safe_len(payload.get("errors")),
        "memory_write_count": memory_write_count,
        "export_confirmation_state": export_confirmation_state,
        "export_confirmation_evidence_count": export_confirmation_evidence_count,
        "staged_export_confirmed": staged_export_confirmed,
        "auto_export_authorized": auto_export_authorized,
        "export_actions": export_actions[:10],
    }


def _detection_profile_settings_dict(profile: Any) -> dict[str, Any] | None:
    if isinstance(profile, dict):
        return dict(profile)
    settings = getattr(profile, "settings", None)
    if isinstance(settings, dict):
        return dict(settings)
    return None


def _detection_settings_for_prompt(
    app_state: Any,
    signal_aliases: List[str],
) -> dict[str, Any]:
    """Return the effective per-selected-signal detection configuration."""
    profiles_payload: dict[str, dict[str, Any]] = {}
    try:
        profiles = getattr(app_state, "detection_profiles", {}) or {}
    except Exception:
        profiles = {}
    if isinstance(profiles, dict):
        for profile_name, profile in profiles.items():
            settings = _detection_profile_settings_dict(profile)
            if settings is not None:
                profiles_payload[str(profile_name)] = settings

    try:
        signal_profile_map = getattr(app_state, "signal_profile_map", {}) or {}
    except Exception:
        signal_profile_map = {}
    if not isinstance(signal_profile_map, dict):
        signal_profile_map = {}

    selected_settings: dict[str, dict[str, Any]] = {}
    selected_assignments: dict[str, str] = {}
    for signal_name in signal_aliases:
        signal_key = str(signal_name)
        settings: dict[str, Any] | None = None
        try:
            settings = app_state.get_signal_settings(signal_key, strict=True)
        except Exception:
            try:
                settings = app_state.get_signal_settings(signal_key)
            except Exception:
                settings = None
        if isinstance(settings, dict):
            selected_settings[signal_key] = dict(settings)
        profile_name = str(signal_profile_map.get(signal_key) or "").strip()
        if not profile_name and settings is not None:
            profile_name = "Default"
        if profile_name:
            selected_assignments[signal_key] = profile_name

    if selected_settings:
        return {
            "profiles": profiles_payload,
            "signal_assignments": selected_assignments,
            "selected_signal_settings": selected_settings,
        }

    raise ValueError(
        "No explicit detection settings could be resolved for the selected "
        "signals. Methods text was not generated because Physiogazing will not "
        "substitute fallback detection settings."
    )


def _interpolation_summary_for_prompt(
    detection_settings: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    selected_settings = detection_settings.get("selected_signal_settings")
    if not isinstance(selected_settings, dict):
        if str(detection_settings.get("interpolation", "none")).lower() in {
            "",
            "none",
            "false",
            "0",
        }:
            return {}
        return {
            "selected_signals": {
                "method": detection_settings.get("interpolation"),
                "max_gap_sec": detection_settings.get("max_gap_sec"),
                "max_gap_beats": detection_settings.get("max_gap_beats"),
                "configured": True,
            }
        }

    assignments = detection_settings.get("signal_assignments")
    if not isinstance(assignments, dict):
        assignments = {}
    summary: dict[str, dict[str, Any]] = {}
    for signal_name, settings in selected_settings.items():
        if not isinstance(settings, dict):
            continue
        method = str(settings.get("interpolation", "none")).strip()
        if method.lower() in {"", "none", "false", "0"}:
            continue
        summary[str(signal_name)] = {
            "method": method,
            "max_gap_sec": settings.get("max_gap_sec"),
            "max_gap_beats": settings.get("max_gap_beats"),
            "profile": assignments.get(signal_name),
            "configured": True,
        }
    return summary


def _canonical_signal_aliases_for_prompt(
    app_state: Any,
    selected_signals: List[str],
) -> List[str]:
    """Resolve selected signal IDs to canonical aliases for methods/provenance."""
    from nova_research.signal_identity import resolve_alias

    session_signals = getattr(app_state, "native_session_signals", None)
    signals = getattr(session_signals, "signals", {}) or {}
    aliases: List[str] = []
    seen: set[str] = set()
    for signal_id in selected_signals:
        raw_name = signal_id
        sig = signals.get(signal_id)
        if sig is not None:
            raw_name = getattr(sig, "name", signal_id) or signal_id
        if ":" in str(raw_name):
            raw_name = str(raw_name).split(":", 1)[-1]
        alias = resolve_alias(str(raw_name))
        if alias not in seen:
            aliases.append(alias)
            seen.add(alias)
    return aliases


def _source_files_for_prompt(study: Any) -> list[dict[str, str]]:
    """Collect pseudonymous source-file provenance for provider prompts.

    Basenames are not intrinsically safe: research files commonly embed a
    participant, visit, site, or date in the filename.  Prompt provenance only
    needs stable per-request cardinality and format, so expose opaque labels.
    """
    if study is None or not hasattr(study, "participants"):
        return []
    from pathlib import Path

    entries: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    try:
        participants = getattr(study, "participants", {}) or {}
        for participant in participants.values():
            sessions = getattr(participant, "sessions", {}) or {}
            for session in sessions.values():
                for recording in getattr(session, "recordings", []) or []:
                    rec_format = str(getattr(recording, "format", "") or "")
                    for source_path in getattr(recording, "source_paths", []) or []:
                        source_text = str(source_path)
                        if not Path(source_text).name:
                            continue
                        key = (source_text, rec_format)
                        if key in seen:
                            continue
                        seen.add(key)
                        entry = {"path": f"source_{len(entries) + 1:03d}"}
                        if rec_format:
                            entry["type"] = rec_format
                        entries.append(entry)
    except Exception:
        logger.warning("Failed to collect source files for prompt provenance", exc_info=True)
    return entries


def generate_methods_for_prompt(app_state: Any, study: Any) -> Optional[str]:
    """Generate methods text from current app state for LLM prompt embedding.

    Returns None if generation fails or prerequisites are missing.
    """
    if study is None:
        return None

    try:
        from nova_research.segment_reports.methods_emitter import (
            generate_methods_paragraph,
        )

        selected_signal_ids = list(app_state.selected_signals)
        if not selected_signal_ids:
            return None
        signal_aliases = _canonical_signal_aliases_for_prompt(
            app_state,
            selected_signal_ids,
        )

        seg_defs = list(app_state.segment_defs)
        segment_results_computed = bool(getattr(app_state, "segment_results", []) or [])
        qc_config = app_state.qc_config
        tier1_settings_report, _, tier1_readiness = (
            _resolve_prompt_tier1_artifact_inputs(app_state, study)
        )
        if bool(tier1_readiness.get("blocked")):
            return _build_tier1_prompt_artifact_failure(
                "Methods",
                tier1_readiness,
            )
        if int(tier1_readiness.get("tier1_recordings_total", 0) or 0) <= 0:
            tier1_settings_report = None

        # Find device info from first recording that has it
        manufacturer, model = _find_first_device(study)
        recording_format = _find_first_recording_format(study)
        detection_settings = _detection_settings_for_prompt(
            app_state,
            selected_signal_ids,
        )

        return generate_methods_paragraph(
            qc_config=qc_config,
            signal_aliases=signal_aliases,
            segment_defs=seg_defs,
            default_detection_settings=detection_settings,
            device_manufacturer=manufacturer,
            device_model=model,
            device_format=recording_format,
            n_participants=len(study.participants),
            n_sessions=sum(
                len(p.sessions) for p in study.participants.values()
            ),
            n_recordings=_count_real_recordings(study),
            stats_computed=None if segment_results_computed else set(),
            has_derivatives=segment_results_computed,
            tier1_settings_report=tier1_settings_report,
            segment_config=getattr(app_state, "segment_config", None),
            segment_results_computed=segment_results_computed,
        )
    except Exception as exc:
        logger.warning("Failed to generate methods text for prompt: %s", exc)
        safe_detail = ""
        if "will not substitute fallback detection settings" in str(exc):
            safe_detail = (
                "Explicit detection settings were unavailable; Physiogazing "
                "will not substitute fallback detection settings."
            )
        return _format_artifact_generation_failure(
            "Methods",
            exc,
            safe_detail=safe_detail,
        )


def generate_provenance_for_prompt(
    app_state: Any, study: Any,
) -> Optional[str]:
    """Generate provenance text from current app state for LLM prompt embedding.

    Returns None if generation fails or prerequisites are missing.
    """
    if study is None:
        return None

    try:
        from nova_research.segment_reports.provenance import (
            build_provenance_record,
            format_provenance_text,
        )
        from nova_services.tier1_export_metadata import build_tier1_export_context

        selected_signal_ids = list(app_state.selected_signals)
        if not selected_signal_ids:
            return None
        signal_aliases = _canonical_signal_aliases_for_prompt(
            app_state,
            selected_signal_ids,
        )

        seg_defs = list(app_state.segment_defs)
        segment_results_computed = bool(getattr(app_state, "segment_results", []) or [])
        qc_config = app_state.qc_config
        (
            tier1_settings_report,
            tier1_manual_edits,
            tier1_readiness,
        ) = _resolve_prompt_tier1_artifact_inputs(
            app_state,
            study,
            include_manual_edits=True,
        )
        if bool(tier1_readiness.get("blocked")):
            return _build_tier1_prompt_artifact_failure(
                "Provenance",
                tier1_readiness,
            )
        if int(tier1_readiness.get("tier1_recordings_total", 0) or 0) <= 0:
            tier1_settings_report = None
            tier1_manual_edits = None

        tier1_context = build_tier1_export_context(
            tier1_settings_report=tier1_settings_report,
            tier1_manual_edits=tier1_manual_edits,
        )

        manufacturer, _ = _find_first_device(study)
        recording_format = _find_first_recording_format(study)
        detection_settings = _detection_settings_for_prompt(
            app_state,
            selected_signal_ids,
        )
        interpolation_summary = _interpolation_summary_for_prompt(
            detection_settings,
        )

        record = build_provenance_record(
            qc_config=qc_config,
            source_files=_source_files_for_prompt(study),
            signal_aliases=signal_aliases,
            segment_defs=seg_defs,
            device_manufacturer=manufacturer,
            device_format=recording_format,
            interpolation_summary=interpolation_summary,
            tier1_settings_report=tier1_settings_report,
            tier1_edits_summary=tier1_context.manual_edit_summary,
            segment_results_computed=segment_results_computed,
            export_status=("not_run" if segment_results_computed else "blocked"),
            export_reason=(
                ""
                if segment_results_computed
                else "segment results are not computed/current"
            ),
        )
        return format_provenance_text(record)
    except Exception as exc:
        logger.warning("Failed to generate provenance for prompt: %s", exc)
        return _format_artifact_generation_failure("Provenance", exc)


# ── progress diff ───────────────────────────────────────────────────

_PIPELINE_STAGES_ORDERED = ["UPLOAD", "PREPROCESS", "QC", "REVIEW", "EXPORT"]


def build_progress_diff(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    *,
    label: str = "baseline",
) -> str:
    """Compare two snapshots and produce a human-readable progress diff.

    Parameters
    ----------
    baseline : dict
        The earlier snapshot (either session start or last progress check).
    current : dict
        The freshly-captured snapshot.
    label : str
        Label for the baseline ("session start" or "last progress check").

    Returns a Markdown-formatted diff string.
    """
    lines: list[str] = []

    # ── pipeline stage movement ─────────────────────────────────
    old_stage = baseline.get("pipeline_stage", "UPLOAD")
    new_stage = current.get("pipeline_stage", "UPLOAD")
    if old_stage != new_stage:
        old_idx = _PIPELINE_STAGES_ORDERED.index(old_stage) if old_stage in _PIPELINE_STAGES_ORDERED else -1
        new_idx = _PIPELINE_STAGES_ORDERED.index(new_stage) if new_stage in _PIPELINE_STAGES_ORDERED else -1
        direction = "advanced" if new_idx > old_idx else "moved back"
        lines.append(f"- **Pipeline stage** {direction}: {old_stage} -> {new_stage}")
    else:
        lines.append(f"- **Pipeline stage** unchanged: {new_stage}")

    # Count lines after the always-present stage line so we can detect
    # "nothing changed" at the end without fragile text-matching.
    _after_stage = len(lines)

    # ── recording switch ────────────────────────────────────────
    old_rec = (baseline.get("current_session") or {}).get("recording_id", "")
    new_rec = (current.get("current_session") or {}).get("recording_id", "")
    if old_rec != new_rec:
        lines.append(f"- **Active recording** changed: {old_rec or '(none)'} -> {new_rec or '(none)'}")

    # ── signal selection ────────────────────────────────────────
    old_sigs = set(baseline.get("signals", {}).get("selected", []))
    new_sigs = set(current.get("signals", {}).get("selected", []))
    added_sigs = new_sigs - old_sigs
    removed_sigs = old_sigs - new_sigs
    if added_sigs:
        lines.append(f"- **Signals added:** {', '.join(sorted(added_sigs))}")
    if removed_sigs:
        lines.append(f"- **Signals removed:** {', '.join(sorted(removed_sigs))}")

    # ── detection results ───────────────────────────────────────
    old_det = baseline.get("detection", {}).get("results", {})
    new_det = current.get("detection", {}).get("results", {})
    newly_detected = set(new_det) - set(old_det)
    if newly_detected:
        lines.append(f"- **Detection newly run** for: {', '.join(sorted(newly_detected))}")

    # Burden changes for signals present in both
    burden_changes: list[str] = []
    for sig in sorted(set(old_det) & set(new_det)):
        old_entry, new_entry = old_det[sig], new_det[sig]
        if not isinstance(old_entry, dict) or not isinstance(new_entry, dict):
            continue
        old_pct = old_entry.get("pct_removed")
        new_pct = new_entry.get("pct_removed")
        if old_pct is not None and new_pct is not None and old_pct != new_pct:
            burden_changes.append(
                f"  - {sig}: pct_removed {old_pct:.2f}% -> {new_pct:.2f}%"
            )
    if burden_changes:
        lines.append("- **Burden changes:**")
        lines.extend(burden_changes)

    # ── detection settings changes ──────────────────────────────
    old_profiles = baseline.get("detection", {}).get("profiles", {})
    new_profiles = current.get("detection", {}).get("profiles", {})
    for profile_name in sorted(set(old_profiles) | set(new_profiles)):
        old_p = old_profiles.get(profile_name, {})
        new_p = new_profiles.get(profile_name, {})
        if old_p != new_p:
            changed_keys = [
                k for k in sorted(set(old_p) | set(new_p))
                if old_p.get(k) != new_p.get(k)
            ]
            for k in changed_keys:
                lines.append(
                    f"- **Detection setting** '{profile_name}'.{k}: "
                    f"{old_p.get(k, '(unset)')} -> {new_p.get(k, '(unset)')}"
                )

    # ── QC flags ────────────────────────────────────────────────
    old_qc_flags = baseline.get("qc", {}).get("flags", {})
    new_qc_flags = current.get("qc", {}).get("flags", {})
    if not old_qc_flags and new_qc_flags:
        lines.append("- **QC pipeline** was run (flags now available)")
    elif old_qc_flags and not new_qc_flags:
        lines.append("- **QC flags** cleared")
    elif old_qc_flags != new_qc_flags:
        lines.append(f"- **QC flags** changed since {label}")

    # ── signal review ───────────────────────────────────────────
    old_sr = baseline.get("signal_review", {})
    new_sr = current.get("signal_review", {})
    review_changes: list[str] = []
    for sig in sorted(set(old_sr) | set(new_sr)):
        old_status = old_sr.get(sig, "pending")
        new_status = new_sr.get(sig, "pending")
        if old_status != new_status:
            review_changes.append(f"  - {sig}: {old_status} -> {new_status}")
    if review_changes:
        lines.append("- **Signal review changes:**")
        lines.extend(review_changes)

    # ── recording review ────────────────────────────────────────
    old_rr = baseline.get("recording_review", {})
    new_rr = current.get("recording_review", {})
    rec_review_changes: list[str] = []
    for rec_id in sorted(set(old_rr) | set(new_rr)):
        old_status = old_rr.get(rec_id, "pending")
        new_status = new_rr.get(rec_id, "pending")
        if old_status != new_status:
            rec_review_changes.append(f"  - {rec_id}: {old_status} -> {new_status}")
    if rec_review_changes:
        lines.append("- **Recording review changes:**")
        lines.extend(rec_review_changes)

    # ── segments ────────────────────────────────────────────────
    old_segs = baseline.get("segments", {})
    new_segs = current.get("segments", {})
    old_seg_names = {
        s.get("name", "") for s in old_segs.get("definitions", [])
        if isinstance(s, dict)
    }
    new_seg_names = {
        s.get("name", "") for s in new_segs.get("definitions", [])
        if isinstance(s, dict)
    }
    added_segs = new_seg_names - old_seg_names
    removed_segs_names = old_seg_names - new_seg_names
    if added_segs:
        lines.append(f"- **Segments added:** {', '.join(sorted(added_segs))}")
    if removed_segs_names:
        lines.append(f"- **Segments removed:** {', '.join(sorted(removed_segs_names))}")

    old_computed = old_segs.get("computed", False)
    new_computed = new_segs.get("computed", False)
    if new_computed and not old_computed:
        lines.append("- **Segment results** computed (F7)")
    elif not new_computed and old_computed:
        lines.append("- **Segment results** cleared")

    stale = new_segs.get("has_edits_since_computation", False)
    if stale and not old_segs.get("has_edits_since_computation", False):
        lines.append("- **Segment results** may be stale (manual edits since last F7)")

    # ── manual edits ────────────────────────────────────────────
    old_undo = baseline.get("manual_edits", {}).get("undo_stack_depth", 0)
    new_undo = current.get("manual_edits", {}).get("undo_stack_depth", 0)
    if new_undo != old_undo:
        delta = new_undo - old_undo
        if delta > 0:
            lines.append(f"- **Manual edits:** {delta} new edit(s) (total {new_undo} in undo stack)")
        else:
            lines.append(f"- **Manual edits:** {abs(delta)} edit(s) undone (total {new_undo} in undo stack)")

    old_edited_recs = set(baseline.get("manual_edits", {}).get("recordings_with_edits", []))
    new_edited_recs = set(current.get("manual_edits", {}).get("recordings_with_edits", []))
    newly_edited = new_edited_recs - old_edited_recs
    if newly_edited:
        lines.append(f"- **Newly edited recordings:** {', '.join(sorted(newly_edited))}")

    # ── readiness score ─────────────────────────────────────────
    _before_readiness = len(lines)
    old_readiness = baseline.get("readiness", {})
    new_readiness = current.get("readiness", {})
    old_score = old_readiness.get("score_pct", 0)
    new_score = new_readiness.get("score_pct", 0)
    old_summary = old_readiness.get("score_summary", "")
    new_summary = new_readiness.get("score_summary", "")
    if old_score != new_score:
        direction = "improved" if new_score > old_score else "decreased"
        lines.append(
            f"- **Readiness score** {direction}: {old_score}% ({old_summary}) "
            f"-> {new_score}% ({new_summary})"
        )
    else:
        lines.append(f"- **Readiness score** unchanged: {new_score}% ({new_summary})")

    # ── study-level changes (multi-recording) ───────────────────
    old_study_summary = baseline.get("study_summary", {})
    new_study_summary = current.get("study_summary", {})
    if old_study_summary or new_study_summary:
        for key in ("approved_recordings", "rejected_recordings", "pending_recordings"):
            old_val = old_study_summary.get(key, 0)
            new_val = new_study_summary.get(key, 0)
            if old_val != new_val:
                label_clean = key.replace("_", " ")
                lines.append(f"- **{label_clean.title()}:** {old_val} -> {new_val}")

    # ── no changes ──────────────────────────────────────────────
    # Check whether any lines were added between the always-present
    # stage line and the always-present readiness line. If not, and
    # readiness didn't change either, nothing substantive happened.
    middle_changes = _before_readiness - _after_stage
    readiness_changed = old_score != new_score
    study_level_changes = len(lines) > _before_readiness + 1  # +1 for readiness line
    if not middle_changes and not readiness_changed and not study_level_changes:
        lines.append(f"- No substantive changes detected since {label}.")

    return "\n".join(lines)


# ── sandbox state snapshot ──────────────────────────────────────────

def snapshot_sandbox_state(
    *,
    signal_name: str,
    current_settings: Dict[str, Any],
    initial_settings: Dict[str, Any],
    burden: Dict[str, Any] | None,
    multiverse_results: list[Dict[str, Any]] | None = None,
    interpolation_results: list[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Serialize the correction sandbox's state for LLM context.

    Parameters
    ----------
    signal_name : str
        Display name of the signal being edited.
    current_settings : dict
        The settings currently active in the Interactive tab.
    initial_settings : dict
        The settings the sandbox was opened with (for diff).
    burden : dict | None
        Current burden stats from the latest recompute.
    multiverse_results : list[dict] | None
        Per-preset detection results from the Multiverse tab.
    interpolation_results : list[dict] | None
        Per-method interpolation results from the Multiverse tab.
    """
    snapshot: Dict[str, Any] = {
        "signal_name": signal_name,
        "current_settings": dict(current_settings),
        "initial_settings": dict(initial_settings),
    }

    # Burden from the Interactive tab
    if burden is not None:
        snapshot["current_burden"] = _serialize_burden(burden)

    # Settings diff — highlight what the user changed
    setting_changes: Dict[str, Any] = {}
    for key in sorted(set(current_settings) | set(initial_settings)):
        old_val = initial_settings.get(key)
        new_val = current_settings.get(key)
        if old_val != new_val:
            setting_changes[key] = {"was": old_val, "now": new_val}
    if setting_changes:
        snapshot["settings_changed"] = setting_changes

    # Multiverse detection comparison
    if multiverse_results:
        snapshot["multiverse_detection"] = multiverse_results

    # Multiverse interpolation comparison
    if interpolation_results:
        snapshot["multiverse_interpolation"] = interpolation_results

    return snapshot


# ── Autonomy observation builder ────────────────────────────────────────


def build_autonomy_observation(
    app_state: Any,
    study: Any | None,
    recording_id: str | None = None,
    *,
    scope: str = "recording",
    pseudonymize_ids: bool = False,
    reference_map: OpaqueReferenceMap | None = None,
) -> Dict[str, Any]:
    """Build a compact observation dict for the autonomy planner.

    Optimised for small token footprint compared to the full
    ``snapshot_study_state()``.  Returns only the categories the
    planner needs to decide what action to take next.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile | None
        Study model (may be None).
    recording_id : str | None
        Override for the recording to observe.  Defaults to the active
        recording from ``app_state``.
    scope : str
        ``"recording"`` (default) or ``"study"``.

    Recording-scope categories:
        recording_identity, signal_inventory, tier1_status,
        analysis_state, review_state, ingest_diagnostics,
        metadata_completeness

    Study-scope additions:
        recordings_summary, cross_recording_consistency,
        export_preflight
    """
    observed_at = time.time()
    obs: Dict[str, Any] = {"scope": scope, "_observed_at": observed_at}
    missing_context: List[str] = []
    context_obj = getattr(app_state, "context", {})
    safe_context = context_obj if isinstance(context_obj, dict) else {}
    rec_id = recording_id or getattr(app_state, "active_recording", None)
    reference_map = (
        reference_map or get_opaque_reference_map(app_state)
        if pseudonymize_ids else None
    )

    def _opaque(kind: str, value: Any) -> str:
        if not pseudonymize_ids or reference_map is None:
            return str(value or "")
        return reference_map.opaque(kind, value)
    get_user_exclusions = getattr(
        app_state,
        "get_user_exclusion_regions_for_recording",
        None,
    )
    current_user_exclusions = (
        get_user_exclusions(rec_id)
        if callable(get_user_exclusions) and rec_id
        else []
    )
    study_recording_ids_ordered = _get_study_recording_ids_in_order(study)
    safe_requested_rec_id = (
        _opaque("recording", rec_id)
        if pseudonymize_ids and rec_id
        else (rec_id or "")
    )
    obs["snapshot_metadata"] = {
        "builder": "build_autonomy_observation",
        "observed_at_utc": datetime.fromtimestamp(
            observed_at,
            timezone.utc,
        ).isoformat(),
        "observed_at_unix": observed_at,
        "scope": scope,
        "pseudonymize_ids": bool(pseudonymize_ids),
        "study_loaded": study is not None,
        "active_recording_requested": safe_requested_rec_id,
        "study_recording_count": len(study_recording_ids_ordered),
        "raw_signal_arrays_included": False,
        "raw_signal_arrays_policy": (
            "raw arrays are never embedded in AI context; observations expose "
            "identities, settings, counts, coverage, QC, review, segment, and "
            "export-readiness summaries instead"
        ),
    }
    if study_recording_ids_ordered:
        safe_ids = [
            _opaque("recording", rid) if pseudonymize_ids else rid
            for rid in study_recording_ids_ordered[:20]
        ]
        active_index = (
            study_recording_ids_ordered.index(rec_id) + 1
            if rec_id in study_recording_ids_ordered
            else None
        )
        obs["study_recording_scope"] = {
            "recordings_total": len(study_recording_ids_ordered),
            "active_recording_in_study": rec_id in study_recording_ids_ordered,
            "active_recording_ordinal": active_index,
            "recording_ids_sample": safe_ids,
            "recording_ids_sample_truncated": (
                len(study_recording_ids_ordered) > len(safe_ids)
            ),
        }
    obs["ai_authority"] = _build_ai_authority_context(
        obs,
        current_context="autonomy_observation",
    )
    obs["autonomy_run_summary"] = _build_autonomy_run_summary(safe_context)

    # ── recording identity ───────────────────────────────────────
    recording_obj = _find_recording(study, rec_id) if rec_id else None
    rec_context = _find_recording_context(study, rec_id) if rec_id else {}

    if recording_obj is not None:
        safe_rec_id = (
            _opaque("recording", rec_id) if pseudonymize_ids else rec_id
        )
        participant_id = rec_context.get("participant_id", "")
        session_label = rec_context.get("session_label", "")
        safe_participant = (
            _opaque("participant", participant_id)
            if pseudonymize_ids else participant_id
        )
        safe_session = (
            _opaque("session", session_label)
            if pseudonymize_ids else session_label
        )
        obs["recording_identity"] = {
            "recording_id": safe_rec_id,
            "format": recording_obj.format,
            "participant": safe_participant,
            "session": safe_session,
            "group_id": rec_context.get("group_id", None),
            "cohort_path": rec_context.get("cohort_path", ""),
            "source_file_count": len(recording_obj.source_paths),
            "is_unfilled": _is_unfilled_builder_slot(study, recording_obj),
            "signal_slots": _signal_slot_summary(recording_obj),
            "cache_status": _describe_cache_status(app_state, rec_id),
        }
    else:
        obs["recording_identity"] = None
        if rec_id:
            missing_rec_id = (
                _opaque("recording", rec_id) if pseudonymize_ids else rec_id
            )
            missing_context.append(
                f"Recording '{missing_rec_id}' not found in study."
            )
        else:
            missing_context.append("No active recording.")

    # ── signal inventory ─────────────────────────────────────────
    session = getattr(app_state, "native_session_signals", None)
    selected = list(getattr(app_state, "selected_signals", []) or [])

    if session is not None and hasattr(session, "signals"):
        categories = _get_signal_categories(selected, session)
        raw_signals = getattr(session, "raw_signals", {}) or {}

        raw_signal_list = list(raw_signals.keys())

        # Compact inventory for autonomy scope: keep signal names
        # (needed for set_signal_review) but drop categories
        if scope == "recording" and len(selected) > 5:
            obs["signal_inventory"] = {
                "beat_level_signals": selected,
                "has_raw_signals": bool(raw_signal_list),
                "n_raw_signals": len(raw_signal_list),
            }
        else:
            obs["signal_inventory"] = {
                "beat_level_signals": selected,
                "raw_signals": raw_signal_list,
                "categories": {
                    sig: cat.get("category", "UNKNOWN")
                    for sig, cat in categories.items()
                },
            }

        # Signal stats (duration, beat count)
        stats = _compute_signal_stats(session)
        if stats:
            obs["signal_inventory"].update(stats)
    else:
        obs["signal_inventory"] = None
        missing_context.append("No session signals loaded.")

    # ── Tier 1 status ────────────────────────────────────────────
    has_raw = bool(
        session and getattr(session, "raw_signals", None)
    )
    obs["tier1_status"] = {
        "has_raw_signals": has_raw,
        "tier1_needed": has_raw,
    }

    if has_raw:
        tier1_result = (
            getattr(app_state, "context", {}) or {}
        ).get("tier1_result")
        if tier1_result is not None:
            obs["tier1_status"]["completed"] = True
            obs["tier1_status"]["config_used"] = (
                tier1_result.config_used.to_dict()
                if hasattr(tier1_result, "config_used")
                and tier1_result.config_used is not None
                and hasattr(tier1_result.config_used, "to_dict")
                else None
            )
        else:
            obs["tier1_status"]["completed"] = False

    # ── analysis state ───────────────────────────────────────────
    obs["analysis_state"] = {
        "pipeline_stage": getattr(app_state, "stage", "UPLOAD"),
    }

    # Detection burden summary (always present for schema consistency)
    burden = getattr(app_state, "burden_stats", {}) or {}
    selected_set = {str(signal_name) for signal_name in selected}
    selected_scope_active = bool(selected_set)
    burden_summary: Dict[str, Any] = {}
    if burden and isinstance(burden, dict):
        for sig_name, sig_burden in burden.items():
            sig_name = str(sig_name)
            if selected_scope_active and sig_name not in selected_set:
                continue
            if isinstance(sig_burden, dict):
                raw = {
                    k: sig_burden[k]
                    for k in ("pct_removed", "max_gap_sec", "max_gap_beats")
                    if k in sig_burden
                }
                if not raw:
                    continue
                # Guard against NaN/inf leaking into JSON
                burden_summary[sig_name] = {
                    k: (v if not isinstance(v, (int, float))
                         or math.isfinite(v) else None)
                    for k, v in raw.items()
                }
    # Add outlier index summary for correction tools (Phase 5).
    # Planner needs to know which beats are excluded to use
    # exclude_beats / include_beats effectively.
    import numpy as np
    if session is not None and hasattr(session, "signals"):
        for sig_name in burden_summary:
            sig = session.signals.get(sig_name)
            if sig is not None and sig.y_cleaned is not None:
                nan_mask = np.isnan(sig.y_cleaned)
                n_total = len(sig.y_cleaned)
                n_excluded = int(np.sum(nan_mask))
                entry = burden_summary[sig_name]
                entry["n_total"] = n_total
                entry["n_excluded"] = n_excluded
                if n_excluded > 0:
                    outlier_idx = np.where(nan_mask)[0]
                    # Show sample indices (first 10, last 10) to keep
                    # token footprint bounded for large signals.
                    entry["excluded_sample_first"] = outlier_idx[:10].tolist()
                    if len(outlier_idx) > 10:
                        entry["excluded_sample_last"] = outlier_idx[-10:].tolist()

    # For autonomy scope, emit a compact summary instead of per-signal
    # detail to reduce token usage (~300 chars vs ~8K for 27 signals).
    if scope == "recording" and len(burden_summary) > 5:
        pcts = [
            v.get("pct_removed", 0) for v in burden_summary.values()
            if isinstance(v, dict) and isinstance(v.get("pct_removed"), (int, float))
        ]
        compact_burden: Dict[str, Any] = {
            "_summary": {
                "n_signals": len(burden_summary),
                "min_pct_removed": round(min(pcts), 2) if pcts else 0,
                "max_pct_removed": round(max(pcts), 2) if pcts else 0,
                "mean_pct_removed": round(sum(pcts) / len(pcts), 2) if pcts else 0,
            }
        }
        # Only include signals with high burden (>5%) for detailed view
        for sig_name, entry in burden_summary.items():
            if isinstance(entry, dict):
                pct = entry.get("pct_removed", 0)
                if isinstance(pct, (int, float)) and pct > 5.0:
                    compact_burden[sig_name] = entry
        obs["analysis_state"]["detection_burden"] = compact_burden
    else:
        obs["analysis_state"]["detection_burden"] = burden_summary
    signal_map = (
        getattr(session, "signals", {}) or {}
        if session is not None and hasattr(session, "signals")
        else {}
    )
    detection_not_applicable = [
        signal_name
        for signal_name in selected
        if is_epoch_level_signal(signal_map.get(signal_name))
    ]
    detection_not_applicable_set = set(detection_not_applicable)
    detection_required = [
        signal_name
        for signal_name in selected
        if signal_name not in detection_not_applicable_set
    ]
    detection_missing = [
        signal_name
        for signal_name in detection_required
        if signal_name not in burden_summary
    ]
    obs["analysis_state"]["detection_scope"] = {
        "selected_signal_count": len(selected),
        "detection_required_count": len(detection_required),
        "processed_selected_count": len(
            [
                signal_name
                for signal_name in detection_required
                if signal_name in burden_summary
            ]
        ),
        "missing_selected_count": len(detection_missing),
        "missing_selected_signals": detection_missing[:20],
        "not_applicable_selected_count": len(detection_not_applicable),
        "not_applicable_selected_signals": detection_not_applicable[:20],
    }

    # QC flag summary
    qc_results = (
        None if rec_id in (safe_context.get("stale_qc_recordings") or [])
        else getattr(app_state, "qc_results", None)
    )
    if qc_results and isinstance(qc_results, dict):
        qc_flags, _ = _serialize_qc_flags(qc_results)
        raw_flags = qc_flags.get("flags", {}) if isinstance(qc_flags, dict) else {}
        obs["analysis_state"]["qc_flags"] = (
            {"flags": raw_flags} if raw_flags else None
        )
    else:
        obs["analysis_state"]["qc_flags"] = None
    qc_covered_signals, qc_coverage_source = _qc_signal_coverage(qc_results)
    qc_scope_signals = list(selected)
    qc_scope_source = "selected_signals"
    if (
        not qc_scope_signals
        and session is not None
        and hasattr(session, "signals")
        and isinstance(getattr(session, "signals", None), dict)
    ):
        qc_scope_signals = [str(signal_name) for signal_name in session.signals]
        qc_scope_source = "all_session_signals_no_explicit_selection"

    qc_expected = _selected_retained_qc_expected(qc_scope_signals)
    covered_categories = {
        cat
        for signal_name in qc_covered_signals
        for cat in [_retained_qc_category_for_signal(signal_name)]
        if cat is not None
    }
    qc_selected = [
        signal_name
        for signal_name in qc_expected
        if (
            signal_name in qc_covered_signals
            or _retained_qc_category_for_signal(signal_name) in covered_categories
        )
    ]
    qc_missing = [
        signal_name
        for signal_name in qc_expected
        if signal_name not in qc_selected
    ]
    obs["analysis_state"]["qc_scope"] = {
        "selected_signal_count": len(selected),
        "scope_signal_count": len(qc_scope_signals),
        "scope_source": qc_scope_source,
        "qc_expected_selected_count": len(qc_expected),
        "qc_selected_count": len(qc_selected),
        "missing_selected_count": len(qc_missing),
        "missing_selected_signals": qc_missing[:20],
        "coverage_source": qc_coverage_source,
        "selected_signals_with_qc": qc_selected[:20],
    }

    # Segment status
    segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    segment_results = list(getattr(app_state, "segment_results", []) or [])
    compact_segment_defs: list[dict[str, Any]] = []
    for seg in segment_defs:
        seg_id = str(getattr(seg, "id", "") or "")
        name = str(getattr(seg, "name", "") or "")
        try:
            start_sec = float(getattr(seg, "start_sec"))
            stop_value = getattr(seg, "end_sec", None)
            if stop_value is None:
                stop_value = getattr(seg, "stop_sec")
            stop_sec = float(stop_value)
        except (TypeError, ValueError):
            continue
        compact_segment_defs.append({
            "id": seg_id,
            "name": name,
            "start_sec": start_sec,
            "stop_sec": stop_sec,
            "duration_sec": stop_sec - start_sec,
        })
    segment_source_availability: dict[str, Any] = {}
    if session is not None:
        marker_regions = list(getattr(session, "segment_regions", []) or [])
        markers_df = getattr(session, "markers_df", None)
        marker_event_count = 0
        marker_source_tags: list[str] = []
        if markers_df is not None:
            try:
                marker_event_count = int(len(markers_df))
                if "_source_tag" in markers_df.columns:
                    marker_source_tags = [
                        str(tag)
                        for tag in sorted(markers_df["_source_tag"].dropna().unique())
                        if str(tag).strip()
                    ]
            except Exception:
                marker_event_count = 0
                marker_source_tags = []
        signal_source_tags: list[str] = []
        seen_signal_sources: set[str] = set()
        for signal_id, signal in (getattr(session, "signals", {}) or {}).items():
            source_tag = str(getattr(signal, "source", "") or "").strip()
            if not source_tag and ":" in str(signal_id):
                source_tag = str(signal_id).split(":", 1)[0].strip()
            if source_tag and source_tag not in seen_signal_sources:
                seen_signal_sources.add(source_tag)
                signal_source_tags.append(source_tag)
        if marker_regions or marker_event_count:
            segment_source_availability = {
                "nova_region_markers_available": bool(marker_regions),
                "nova_region_marker_count": len(marker_regions),
                "marker_event_count": marker_event_count,
                "marker_source_tags": marker_source_tags[:20],
                "signal_source_tags": signal_source_tags[:20],
            }
            if marker_regions:
                segment_source_availability["recommended_action"] = (
                    "set_segment_source"
                )
                segment_source_availability["recommended_source_type"] = (
                    "nova_region_markers"
                )

    obs["analysis_state"]["segments"] = {
        "definitions_count": len(segment_defs),
        "computed": bool(segment_results),
        "definitions": compact_segment_defs,
    }
    if segment_source_availability:
        obs["analysis_state"]["segments"]["source_availability"] = (
            segment_source_availability
        )
    if session is not None and segment_defs:
        try:
            from nova_services.segments import analysis_segment_defs

            analysis_defs = analysis_segment_defs(segment_defs)
            beat_masks = (
                qc_results.get("beat_masks", {})
                if isinstance(qc_results, dict)
                else {}
            )
            in_segment_qc = summarize_segment_qc_evidence(
                signals=session,
                selected_signals=selected,
                segments=analysis_defs,
                source_delays=getattr(getattr(app_state, "segment_source_config", None), "source_delays", None),
                beat_masks=beat_masks if isinstance(beat_masks, dict) else {},
                user_exclusion_regions=current_user_exclusions,
            )
            if in_segment_qc:
                obs["analysis_state"]["in_segment_qc_evidence"] = in_segment_qc
                obs["analysis_state"]["qc_evidence_authority"] = (
                    "segment_scoped_when_segments_exist"
                )
        except Exception as exc:
            missing_context.append(
                "Could not summarize segment-scoped QC evidence for autonomy "
                f"observation ({type(exc).__name__})."
            )
            logger.warning(
                "Failed to build segment-scoped QC evidence for autonomy",
                exc_info=True,
            )
            diag.event("ai.context.segment_qc_evidence_failed", {
                "surface": "autonomy_observation",
                "segment_count": len(segment_defs),
                "error_summary": _private_snapshot_text(exc),
                "error_class": type(exc).__name__,
            }, level="warn")
    get_segment_reviews = getattr(
        app_state,
        "get_segment_signal_reviews_for_recording",
        None,
    )
    segment_review_summary = getattr(
        app_state,
        "segment_signal_review_summary",
        None,
    )
    current_segment_signal_reviews = (
        get_segment_reviews() if callable(get_segment_reviews) else {}
    )
    obs["analysis_state"]["segment_signal_review"] = {
        "reviews_present": bool(current_segment_signal_reviews),
        "reviews": current_segment_signal_reviews,
        "summary": segment_review_summary() if callable(segment_review_summary) else {},
    }

    # ── detection settings ────────────────────────────────────────
    pipeline_studio_trace, pipeline_studio_error = _build_pipeline_studio_ai_trace(
        app_state,
        study,
        mode="advanced",
    )
    obs["pipeline_studio"] = pipeline_studio_trace
    if pipeline_studio_error:
        missing_context.append(pipeline_studio_error)

    detection_profiles = getattr(app_state, "detection_profiles", {}) or {}
    signal_profile_map = getattr(app_state, "signal_profile_map", {}) or {}
    compact_profiles: Dict[str, Any] = {}
    for name, profile in detection_profiles.items():
        payload, _ = _serialize_detection_profile(
            profile, label=f"Detection profile '{name}'",
        )
        # Keep only key thresholds for compactness
        _THRESHOLD_KEYS = {
            "method", "window", "threshold", "filter",
            "window_unit", "interpolation",
            "max_gap_sec", "max_gap_beats",
        }
        compact_profiles[name] = {
            k: v for k, v in payload.items() if k in _THRESHOLD_KEYS
        } if payload else {}
    # Compact signal assignments for autonomy scope: only non-default
    assignment_scope = set(_get_detection_assignment_scope_names(app_state))
    full_assignments = {
        str(sig): str(prof)
        for sig, prof in signal_profile_map.items()
        if str(sig) in assignment_scope
    }
    if scope == "recording" and len(full_assignments) > 5:
        from collections import Counter
        profile_counts = Counter(full_assignments.values())
        default_prof = (
            profile_counts.most_common(1)[0][0]
            if profile_counts else "Default")
        non_default = {
            sig: prof for sig, prof in full_assignments.items()
            if prof != default_prof
        }
        obs["detection_settings"] = {
            "profiles": compact_profiles,
            "default_profile": default_prof,
            "n_signals_assigned": len(full_assignments),
            "non_default_assignments": non_default,
        }
    else:
        obs["detection_settings"] = {
            "profiles": compact_profiles,
            "signal_assignments": full_assignments,
        }

    # ── manual edits ──────────────────────────────────────────────
    undo_stack = getattr(app_state, "manual_edits_undo", []) or []
    redo_stack = getattr(app_state, "manual_edits_redo", []) or []
    obs["manual_edits"] = {
        "undo_depth": len(undo_stack),
        "redo_depth": len(redo_stack),
    }
    if undo_stack:
        last = undo_stack[-1]
        obs["manual_edits"]["last_edit"] = {
            "signal_name": last.get("signal_name", ""),
            "edit_type": last.get("edit_type", ""),
            "point_count": len(last.get("indices", [])),
        }

    # ── review state ─────────────────────────────────────────────
    signal_review = getattr(app_state, "signal_review", {}) or {}
    recording_review = getattr(app_state, "recording_review", {}) or {}
    safe_recording_review = {
        (
            _opaque("recording", key)
            if pseudonymize_ids else key
        ): value
        for key, value in dict(recording_review).items()
    }

    from collections import Counter
    status_counts = Counter(signal_review.values())
    review_scope = _build_signal_review_scope(signal_review, selected, session)
    obs["review_state"] = {
        "signal_review": dict(signal_review),
        "selected_signal_review": review_scope["selected_signal_review"],
        "signal_review_scope": review_scope,
        "signal_review_summary": {
            "total": len(signal_review),
            "approved": status_counts.get("approved", 0),
            "rejected": status_counts.get("rejected", 0),
            "pending": status_counts.get("pending", 0),
        },
        "selected_signal_review_summary": review_scope["selected_counts"],
        "recording_review": safe_recording_review,
    }
    obs["analysis_state"]["next_required_action"] = (
        _build_autonomy_next_required_action(obs)
    )

    # ── ingest diagnostics ───────────────────────────────────────
    ingest_diagnostics = (
        getattr(app_state, "context", {}) or {}
    ).get("ingest_diagnostics")
    if ingest_diagnostics:
        obs["ingest_diagnostics"] = ingest_diagnostics
    else:
        obs["ingest_diagnostics"] = None

    # ── metadata completeness ────────────────────────────────────
    if study is not None:
        bids = getattr(study, "bids_metadata", None)
        bids_dict, bids_err = _serialize_bids_metadata(bids)
        present_fields = [k for k, v in bids_dict.items() if v]
        missing_fields = [k for k, v in bids_dict.items() if not v]
        obs["metadata_completeness"] = {
            "present": present_fields,
            "missing_or_empty": missing_fields,
        }
        if bids_err:
            missing_context.append(bids_err)
    else:
        obs["metadata_completeness"] = None

    # ── study-scope additions ────────────────────────────────────
    if scope == "study" and study is not None:
        obs["recordings_summary"] = _build_study_recordings_summary(
            app_state, study,
        )

        # Cross-recording signal consistency
        all_rec_signals: Dict[str, set[str]] = {}
        for rec in _iter_study_recordings(study) or []:
            _analysis_state = getattr(study, "analysis_state", None)
            per_rec = (
                _analysis_state.get("per_recording", {})
                if isinstance(_analysis_state, dict)
                else {}
            )
            if isinstance(per_rec, dict):
                rec_state = per_rec.get(rec.id, {})
                if isinstance(rec_state, dict) and "segment_results" in rec_state:
                    all_rec_signals[rec.id] = set(
                        sig
                        for seg in rec_state["segment_results"]
                        if isinstance(seg, dict)
                        for sig in seg.get("signal_stats", {}).keys()
                    )

        study_recording_count = len(list(_iter_study_recordings(study) or []))
        signal_sets = list(all_rec_signals.values())
        union_signals = set().union(*signal_sets) if signal_sets else set()
        common_signals = (
            set.intersection(*signal_sets) if signal_sets else set()
        )
        coverage_counts = {
            signal: sum(1 for signals in signal_sets if signal in signals)
            for signal in sorted(union_signals)
        }
        obs["cross_recording_consistency"] = {
            "recordings_total": study_recording_count,
            "recordings_with_segment_results": len(signal_sets),
            "recordings_missing_segment_results": max(
                0, study_recording_count - len(signal_sets)
            ),
            "signal_sets_consistent": (
                len({frozenset(signals) for signals in signal_sets}) <= 1
                if signal_sets else None
            ),
            "signals_seen_anywhere": sorted(union_signals),
            "signals_common_to_all_result_recordings": sorted(common_signals),
            "signal_coverage_counts": coverage_counts,
        }

        # Export preflight summary
        from nova_services.workflow_actions import build_export_preview
        try:
            preview = build_export_preview(app_state, study)
            obs["export_preflight"] = {
                "success": bool(getattr(preview, "success", False)),
                "error": getattr(preview, "error", None),
                "recordings_ready": preview.recordings_ready,
                "recordings_total": preview.recordings_total,
                "tier1_ready": preview.tier1_ready,
                "signal_count": len(preview.signal_names),
            }
        except Exception as exc:
            logger.warning("Export preflight failed for observation", exc_info=True)
            obs["export_preflight"] = None
            missing_context.append(
                "Export preflight summary could not be generated for the "
                f"AI observation ({_format_exception_message(exc)})."
            )

    if study is not None and "export_preflight" not in obs:
        from nova_services.workflow_actions import build_export_preview
        try:
            preview = build_export_preview(app_state, study)
            obs["export_preflight"] = {
                "success": bool(getattr(preview, "success", False)),
                "error": getattr(preview, "error", None),
                "recordings_ready": preview.recordings_ready,
                "recordings_total": preview.recordings_total,
                "tier1_ready": preview.tier1_ready,
                "signal_count": len(preview.signal_names),
            }
        except Exception as exc:
            logger.warning("Export preflight failed for observation", exc_info=True)
            obs["export_preflight"] = None
            missing_context.append(
                "Export preflight summary could not be generated for the "
                f"AI observation ({_format_exception_message(exc)})."
            )

    obs["missing_context"] = missing_context

    metadata = obs.get("snapshot_metadata")
    if isinstance(metadata, dict):
        metadata["missing_context_count"] = len(missing_context)
        metadata["export_preflight_included"] = "export_preflight" in obs
        metadata["sections_included"] = [
            key for key in obs.keys() if key != "snapshot_metadata"
        ]

    if pseudonymize_ids and reference_map is not None:
        _redact_provider_references_in_place(obs, reference_map)

    # Diagnostic: log observation built
    signal_ids = []
    analysis = obs.get("analysis_state", {})
    det_burden = analysis.get("detection_burden") if isinstance(analysis, dict) else None
    if isinstance(det_burden, dict):
        signal_ids = list(det_burden.keys())
    # Also count from signal_inventory if detection hasn't run yet
    if not signal_ids:
        inv = obs.get("signal_inventory")
        if isinstance(inv, dict):
            signal_ids = list(inv.keys())
        elif isinstance(inv, list):
            signal_ids = [s.get("signal_id", "") for s in inv
                          if isinstance(s, dict)]
    diag.event("ai.context.snapshot_built", {
        "snapshot_mode": "autonomy_observation",
        "scope": scope,
        "n_signals_included": len(signal_ids),
        "pipeline_stage": analysis.get("pipeline_stage") if isinstance(analysis, dict) else None,
    }, level="debug")

    return obs


def _build_autonomy_next_required_action(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Return the deterministic next user-facing pipeline action.

    This is an autonomy cue, not a second executor.  It mirrors the same
    workflow gates that the human UI exposes so headless planners do not have
    to infer ordering from several independent status sections.
    """
    analysis = obs.get("analysis_state", {})
    if not isinstance(analysis, dict):
        analysis = {}

    tier1 = obs.get("tier1_status", {})
    if isinstance(tier1, dict) and (
        tier1.get("tier1_needed") and not tier1.get("completed")
    ):
        return {
            "action": "run_tier1",
            "reason": "Tier 1 raw-signal processing is required first.",
            "do_not_call_before": [
                "run_detection",
                "run_qc",
                "compute_segments",
                "export_session",
            ],
        }

    detection_scope = analysis.get("detection_scope", {})
    selected_count = 0
    missing_count = 0
    if isinstance(detection_scope, dict):
        selected_count = int(detection_scope.get("selected_signal_count") or 0)
        missing_count = int(detection_scope.get("missing_selected_count") or 0)
        if selected_count <= 0:
            return {
                "action": "select_signals",
                "reason": "No analysis signals are selected.",
                "do_not_call_before": [
                    "run_detection",
                    "run_qc",
                    "compute_segments",
                    "export_session",
                ],
            }

    segments = analysis.get("segments", {})
    if isinstance(segments, dict):
        definitions_count = int(segments.get("definitions_count") or 0)
        if selected_count > 0 and definitions_count <= 0:
            source_availability = segments.get("source_availability")
            if isinstance(source_availability, dict):
                marker_region_count = int(
                    source_availability.get("nova_region_marker_count") or 0
                )
                if marker_region_count > 0:
                    return {
                        "action": "set_segment_source",
                        "params": {"source_type": "nova_region_markers"},
                        "reason": (
                            f"{marker_region_count} marker-derived segment "
                            "region(s) are available but not yet loaded as "
                            "analysis segments."
                        ),
                        "do_not_call_before": [
                            "run_detection",
                            "run_qc",
                            "compute_segments",
                            "export_session",
                        ],
                    }
            return {
                "action": "load_segments",
                "reason": (
                    "No analysis segments are loaded. Define analysis windows "
                    "before detection/QC so review and export focus on the "
                    "intended signal intervals."
                ),
                "do_not_call_before": [
                    "run_detection",
                    "run_qc",
                    "compute_segments",
                    "export_session",
                ],
            }

    if isinstance(detection_scope, dict) and missing_count > 0:
        missing = detection_scope.get("missing_selected_signals") or []
        return {
            "action": "run_detection",
            "reason": (
                f"Tier 2 detection is missing for {missing_count} "
                "selected signal(s)."
            ),
            "missing_selected_signals": list(missing)[:20],
            "do_not_call_before": [
                "run_qc",
                "compute_segments",
                "export_session",
            ],
        }

    qc_scope = analysis.get("qc_scope", {})
    if isinstance(qc_scope, dict):
        qc_expected = int(qc_scope.get("qc_expected_selected_count") or 0)
        missing_count = int(qc_scope.get("missing_selected_count") or 0)
        if qc_expected > 0 and missing_count > 0:
            missing = qc_scope.get("missing_selected_signals") or []
            return {
                "action": "run_qc",
                "reason": (
                    f"QC coverage is missing for {missing_count} "
                    "QC-relevant selected signal(s)."
                ),
                "missing_selected_signals": list(missing)[:20],
                "do_not_call_before": [
                    "compute_segments",
                    "export_session",
                ],
            }
        segments = analysis.get("segments", {})
        try:
            segment_count = (
                int(segments.get("definitions_count") or 0)
                if isinstance(segments, dict)
                else 0
            )
        except (TypeError, ValueError):
            segment_count = 0
        if qc_expected > 0 and segment_count > 0:
            evidence = analysis.get("in_segment_qc_evidence")
            summary = evidence.get("summary", {}) if isinstance(evidence, dict) else {}
            try:
                covered_samples = int(
                    summary.get("n_qc_covered_signal_segment_samples") or 0
                )
                signals_with_qc = int(summary.get("signals_with_qc") or 0)
            except (TypeError, ValueError):
                covered_samples = 0
                signals_with_qc = 0
            if signals_with_qc <= 0 or covered_samples <= 0:
                return {
                    "action": "run_qc",
                    "reason": (
                        "Analysis segments exist, but segment-scoped QC "
                        "evidence is missing for the current recording."
                    ),
                    "do_not_call_before": [
                        "compute_segments",
                        "export_session",
                    ],
                }

    segment_review_present, segment_review_complete, segment_review_pending = (
        _autonomy_segment_review_status(
            analysis.get("segment_signal_review"),
        )
    )
    if segment_review_present:
        if not segment_review_complete:
            return {
                "action": "set_segment_signal_review",
                "reason": (
                    f"{segment_review_pending} segment-scoped signal review "
                    "cell(s) are pending."
                ),
                "do_not_call_before": [
                    "export_session",
                ],
            }
    review = obs.get("review_state", {})
    if isinstance(review, dict):
        selected_counts = review.get("selected_signal_review_summary")
        if isinstance(selected_counts, dict) and not segment_review_present:
            pending = int(selected_counts.get("pending") or 0)
            if pending > 0:
                return {
                    "action": "set_signal_review",
                    "reason": (
                        f"{pending} selected signal review(s) are pending."
                    ),
                    "do_not_call_before": [
                        "compute_segments",
                        "export_session",
                    ],
                }

    if isinstance(segments, dict):
        try:
            definitions_count = int(segments.get("definitions_count") or 0)
        except (TypeError, ValueError):
            definitions_count = 0
        computed = bool(segments.get("computed"))
        stale = bool(
            segments.get("has_edits_since_computation")
            or segments.get("stale")
            or segments.get("results_stale")
            or segments.get("segment_results_stale")
        )
        if definitions_count > 0 and (not computed or stale):
            return {
                "action": "compute_segments",
                "reason": (
                    "Analysis segments are defined, but segment results are "
                    "missing or stale."
                ),
                "do_not_call_before": [
                    "export_session",
                ],
            }

    action: Dict[str, Any] = {
        "action": "validate_export_gate",
        "reason": "Recording appears ready for export preflight.",
        "do_not_call_before": [],
    }
    if isinstance(segments, dict) and not bool(segments.get("computed")):
        action["optional_action"] = "compute_segments"
        action["optional_reason"] = (
            "Segment results are missing or stale; export preview/export can "
            "refresh them when inputs are current, while manual Refresh "
            "Results remains available for pre-export inspection."
        )
    return action


def _autonomy_segment_review_status(
    segment_review: Any,
) -> tuple[bool, bool, int]:
    """Return ``(present, complete, pending_count)`` for autonomy cues.

    Segment-scoped review is the more precise review surface.  When it exists,
    autonomy should not send the planner back to old whole-signal review just
    because the roll-up remains pending.
    """

    if not isinstance(segment_review, dict):
        return False, False, 0
    reviews_present = bool(segment_review.get("reviews_present"))
    reviews = segment_review.get("reviews")
    summary = segment_review.get("summary")
    if not reviews_present and not reviews and not summary:
        return False, False, 0

    if isinstance(summary, dict):
        counts = summary.get("status_counts")
        if isinstance(counts, dict):
            try:
                total = int(summary.get("signal_review_count") or 0)
            except (TypeError, ValueError):
                total = 0
            if total <= 0:
                try:
                    total = sum(int(value or 0) for value in counts.values())
                except (TypeError, ValueError):
                    total = 0
            try:
                pending = int(counts.get("pending") or 0)
            except (TypeError, ValueError):
                pending = 0
            return True, total > 0 and pending == 0, pending

    statuses: list[str] = []
    if isinstance(reviews, dict):
        for segment_reviews in reviews.values():
            if not isinstance(segment_reviews, dict):
                continue
            for raw_review in segment_reviews.values():
                if isinstance(raw_review, dict):
                    statuses.append(
                        str(raw_review.get("status", "pending") or "pending")
                    )
                else:
                    statuses.append(str(raw_review or "pending"))
    if not statuses:
        return True, False, 0
    pending = sum(1 for status in statuses if status == "pending")
    return True, pending == 0, pending


def _describe_cache_status(app_state: Any, recording_id: str) -> str:
    """Return a human-readable cache status for a recording."""
    try:
        getter = getattr(app_state, "get_cached_recording", None)
        if callable(getter) and getter(recording_id):
            return "memory"
    except Exception:
        logger.warning("Cache status check failed for recording %s", recording_id, exc_info=True)
    return "none"


def _build_study_recordings_summary(
    app_state: Any,
    study: Any,
) -> Dict[str, Any]:
    """Build a study-level recordings progress summary (Phase 2)."""
    try:
        recording_review = getattr(app_state, "recording_review", {}) or {}
        total = 0
        by_status: Dict[str, int] = {}
        for rec in _iter_study_recordings(study) or []:
            total += 1
            status = recording_review.get(rec.id, "pending")
            by_status[status] = by_status.get(status, 0) + 1
        return {
            "total": total,
            "by_status": by_status,
        }
    except Exception:
        logger.exception("Failed to build study recordings summary")
        return {}


# ── Phase 3: Ingest observation ──────────────────────────────────────


def build_ingest_observation(
    app_state: Any,
    folder_path: str,
) -> Dict[str, Any]:
    """Build an observation dict for the autonomy planner during ingest.

    Returns the current state of the ingest pipeline: scan results,
    grouping proposal, label assignments, and config validation status.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state (may have ingest state stashed).
    folder_path : str
        Path to the folder being ingested.

    Returns
    -------
    dict
    """
    obs: Dict[str, Any] = {"scope": "ingest", "folder_path": os.path.basename(folder_path), "_observed_at": time.time()}
    ingest: Dict[str, Any] = {}
    missing_context: List[str] = []

    # Scan results
    try:
        scan_result = getattr(app_state, "_ingest_scan_result", None)
        if scan_result is not None and scan_result.success:
            ingest["scan_completed"] = True
            ingest["total_recordings"] = scan_result.summary.get(
                "total_recordings", 0,
            )
            ingest["by_format"] = dict(scan_result.summary.get("by_format", {}))
            ingest["by_type"] = dict(scan_result.summary.get("by_type", {}))
            ingest["low_confidence_count"] = scan_result.summary.get(
                "low_confidence_count", 0,
            )
            # Include per-recording summary (compact: allowlisted keys only).
            # Capped at 50 to stay within planner token budgets.
            _RECORDING_SAFE_KEYS = {
                "filename", "format", "parser", "confidence", "channels",
                "sampling_frequency_hz", "manufacturer", "duration_sec",
                "type", "label",
            }
            raw_recordings = scan_result.summary.get("recordings", [])
            ingest["recordings"] = [
                {k: v for k, v in (dict(r) if not isinstance(r, dict) else r).items()
                 if k in _RECORDING_SAFE_KEYS}
                for r in raw_recordings[:50]
            ]
            if len(raw_recordings) > 50:
                ingest["recordings_truncated"] = len(raw_recordings)
        else:
            ingest["scan_completed"] = False
            ingest["total_recordings"] = 0
    except Exception:
        logger.exception("Failed to serialise ingest scan results")
        missing_context.append("Ingest scan results could not be read.")
        ingest["scan_completed"] = False
        ingest["total_recordings"] = 0

    # Grouping proposal
    try:
        grouping = getattr(app_state, "_ingest_grouping_proposal", None)
        if grouping is not None:
            ingest["grouping_proposal"] = {
                "groups": [dict(g) for g in grouping.groups[:50]],
                "total_groups": len(grouping.groups),
                "confidence": grouping.confidence,
                "ambiguous": grouping.ambiguous,
                "alternative_count": len(grouping.alternatives),
            }
    except Exception:
        logger.exception("Failed to serialise ingest grouping proposal")
        missing_context.append("Ingest grouping proposal could not be read.")

    # Study creation result
    try:
        study_result = getattr(app_state, "_ingest_study_result", None)
        if study_result is not None and study_result.success:
            ingest["study_created"] = True
            ingest["study_path"] = os.path.basename(study_result.study_path)
            ingest["recording_ids"] = list(study_result.recording_ids)
            ingest["study_warnings"] = list(study_result.warnings)
        else:
            ingest["study_created"] = False
    except Exception:
        logger.exception("Failed to serialise ingest study result")
        missing_context.append("Ingest study result could not be read.")
        ingest["study_created"] = False

    # Last config validation
    try:
        config_val = getattr(app_state, "_ingest_last_config_validation", None)
        if config_val is not None:
            ingest["last_config_validation"] = dict(config_val)
    except Exception:
        logger.exception("Failed to serialise ingest config validation")
        missing_context.append("Ingest config validation could not be read.")

    obs["ingest_state"] = ingest
    obs["missing_context"] = missing_context
    return obs
