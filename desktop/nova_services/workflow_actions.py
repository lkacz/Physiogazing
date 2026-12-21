"""
Workflow Actions — headless orchestration seams for the analysis pipeline.

Extracted from ``MainWindow`` methods to enable autonomous AI operation
and headless testing.  Each function takes ``app_state``, ``study``, and
action-specific parameters.  Returns structured result dataclasses.

**No Qt imports.**  These functions never touch widgets, workers,
progress bars, or status messages.  The caller (MainWindow, autonomy
runtime, or test harness) is responsible for UI updates and worker
dispatch.

Phase 0 deliverable — see ``docs/AUTONOMOUS_AI_BLUEPRINT.md``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from nova_services.diagnostic_recorder import diag
from nova_services.signal_selection import (
    is_epoch_level_signal,
    resolve_preselected_signal_ids,
    selected_signal_ids_for_available,
)
from nova_services.segment_review import SEGMENT_REVIEW_STATUSES
from nova_research.signal_registry import get_descriptor_by_column_or_alias
from nova_services.qc_review_policy import RETAINED_QC_CHECK_NAMES
from nova_services.study_model import (
    is_unfilled_builder_slot as _shared_is_unfilled_builder_slot,
)

logger = logging.getLogger(__name__)


# ── Result dataclasses ─────────────────────────────────────────────────


@dataclass
class LoadRecordingResult:
    """Result of preparing or completing a recording load."""

    success: bool
    recording_id: str = ""
    error: str | None = None
    # Source of the loaded data
    source: str = ""  # "memory_cache", "disk_cache", "worker_needed"
    # Set when source == "memory_cache" or "disk_cache"
    cached_payload: Any = None
    # Set when source == "worker_needed"
    recording: Any = None  # Recording object for worker dispatch
    format: str = ""


@dataclass
class Tier1Result:
    """Result of Tier 1 processing preparation or completion."""

    success: bool
    skipped: bool = False  # True if no raw signals → nothing to do
    error: str | None = None
    config: Any = None  # Tier1Config used
    edits: dict | None = None  # Deep-copied manual edits


@dataclass
class DetectionResult:
    """Result of outlier detection."""

    success: bool
    error: str | None = None
    processed_signals: list[str] = field(default_factory=list)
    burden: dict[str, Any] = field(default_factory=dict)


@dataclass
class QCResult:
    """Result of QC pipeline."""

    success: bool
    error: str | None = None
    qc_results: dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentResult:
    """Result of segment computation."""

    success: bool
    error: str | None = None
    severity: str = "info"
    title: str | None = None
    segment_defs: list = field(default_factory=list)
    results: list = field(default_factory=list)


@dataclass
class ExportPreviewResult:
    """Result of building an export preview."""

    success: bool
    error: str | None = None
    signal_names: list[str] = field(default_factory=list)
    export_parameters: dict[str, set[str]] | None = None
    tier1_ready: bool = False
    recordings_ready: int = 0
    recordings_total: int = 0


# ── Prepare / validate helpers ─────────────────────────────────────────

def _is_unfilled_builder_slot(study: Any, recording: Any) -> bool:
    return _shared_is_unfilled_builder_slot(study, recording)


def _iter_real_study_recordings(study: Any) -> list[Any]:
    participants = getattr(study, "participants", {}) or {}
    if not isinstance(participants, dict):
        return []
    recordings: list[Any] = []
    for participant in participants.values():
        sessions = getattr(participant, "sessions", {}) or {}
        if not isinstance(sessions, dict):
            continue
        for session in sessions.values():
            for recording in getattr(session, "recordings", []) or []:
                if _is_unfilled_builder_slot(study, recording):
                    continue
                recordings.append(recording)
    return recordings


def prepare_load_recording(
    app_state: Any,
    study: Any,
    recording_id: str,
) -> LoadRecordingResult:
    """Validate and resolve a recording load, checking caches.

    Returns a ``LoadRecordingResult`` indicating whether the recording
    can be served from cache or needs a worker.  The caller uses
    ``result.source`` to decide what to do next.
    """
    if study is None:
        return LoadRecordingResult(
            success=False,
            recording_id=recording_id,
            error="No study loaded.",
        )

    from nova_services.study_service import get_recording, source_hashes_match

    rec = get_recording(study, recording_id)
    if rec is None:
        return LoadRecordingResult(
            success=False,
            recording_id=recording_id,
            error=f"Recording '{recording_id}' not found in study.",
        )

    # Invalidate caches if source files changed on disk
    if not source_hashes_match(rec):
        pinned = getattr(rec, "source_hashes", None)
        if isinstance(pinned, dict) and pinned:
            return LoadRecordingResult(
                success=False, recording_id=recording_id,
                error=f"Source content for {recording_id} is missing or changed. Confirm the source in the desktop app.",
            )
        logger.info(
            "Source files changed for recording %s — invalidating cache",
            recording_id,
        )
        app_state.invalidate_cached_recording(recording_id)
        rec.source_hashes = None

    # Check in-memory parsed cache
    if rec.format == "finapres_csv":
        cached_payload = app_state.get_cached_parsed(recording_id)
        if cached_payload is not None:
            return LoadRecordingResult(
                success=True,
                recording_id=recording_id,
                source="memory_cache",
                cached_payload=cached_payload,
                format=rec.format,
            )

        # Check disk parsed cache
        manifest = app_state.context.get("manifest")
        if manifest is not None:
            session_files = manifest.sessions.get(recording_id)
            file_hashes = getattr(session_files, "file_hashes", None)
            if file_hashes:
                from nova_services.cache_service import load_parsed_session
                from nova_services.study_service import (
                    compute_recording_parse_config_hash,
                )

                try:
                    disk_payload = load_parsed_session(
                        recording_id,
                        file_hashes,
                        getattr(study, "study_path", None) or manifest.study_root,
                        expected_parse_config_hash=(
                            compute_recording_parse_config_hash(rec)
                        ),
                    )
                except (OSError, ValueError, KeyError) as exc:
                    logger.warning(
                        "Failed to load parsed cache for '%s': %s",
                        recording_id, exc,
                    )
                    disk_payload = None

                if disk_payload is not None:
                    session_signals, metadata_lines = disk_payload
                    app_state.cache_parsed(
                        recording_id, session_signals, metadata_lines,
                    )
                    return LoadRecordingResult(
                        success=True,
                        recording_id=recording_id,
                        source="disk_cache",
                        cached_payload=disk_payload,
                        format=rec.format,
                    )

    elif rec.format in ("labchart_mat", "edf", "generic_text", "adicht"):
        if not rec.source_paths:
            return LoadRecordingResult(
                success=False,
                recording_id=recording_id,
                error=f"Recording '{rec.id}' has no source files.",
            )
        if not getattr(rec, "column_mapping", None):
            return LoadRecordingResult(
                success=False,
                recording_id=recording_id,
                error=(
                    f"Recording '{rec.id}' has no column mapping configured. "
                    "Import dialog required."
                ),
            )

    else:
        return LoadRecordingResult(
            success=False,
            recording_id=recording_id,
            error=f"Unsupported recording format: '{rec.format}'.",
        )

    # Worker needed for fresh parse
    return LoadRecordingResult(
        success=True,
        recording_id=recording_id,
        source="worker_needed",
        recording=rec,
        format=rec.format,
    )


def apply_preprocess_result(
    app_state: Any,
    study: Any,
    recording_id: str,
    payload: Any,
    *,
    from_cache: bool = False,
) -> LoadRecordingResult:
    """Apply a preprocess/load result to app state.

    Call this after the PreprocessWorker completes, or when serving from
    cache.  Performs the same state mutations as
    ``MainWindow._on_preprocess_done`` minus all UI updates.
    """
    session_signals, metadata_lines = payload
    from nova_desktop.finapres_review_state import restore_finapres_identity

    restore_finapres_identity(study, recording_id, session_signals)

    # Cache the raw parse
    if not from_cache:
        sk = session_signals.session_key or ""
        if sk:
            app_state.cache_parsed(sk, session_signals, metadata_lines)
            manifest = app_state.context.get("manifest")
            if manifest is not None:
                sf = manifest.sessions.get(sk)
                if sf is not None:
                    try:
                        from nova_services.cache_service import save_parsed_session
                        from nova_services.study_service import (
                            compute_recording_parse_config_hash,
                            get_recording,
                        )

                        rec = get_recording(study, sk) if study is not None else None
                        kwargs = {}
                        if rec is not None:
                            kwargs["parse_config_hash"] = (
                                compute_recording_parse_config_hash(rec)
                            )

                        save_parsed_session(
                            sk, session_signals, metadata_lines,
                            sf.file_hashes, getattr(study, "study_path", None) or manifest.study_root,
                            **kwargs,
                        )
                    except (OSError, ValueError, KeyError) as exc:
                        logger.warning(
                            "Failed to write parse cache for '%s': %s", sk, exc,
                        )

    app_state.native_session_signals = session_signals
    app_state.metadata = metadata_lines

    # Session identity for export
    from nova_services.io_service import extract_session_identity

    app_state.context["session_identity"] = extract_session_identity(
        getattr(session_signals, "metadata", None) or {},
    )

    # Markers for plot overlay
    markers_df = getattr(session_signals, "markers_df", None)
    if markers_df is not None and "Time(sec)" in markers_df.columns:
        app_state.context["markers"] = markers_df["Time(sec)"].dropna().tolist()
    else:
        app_state.context["markers"] = []

    # Save previous session review before switching
    app_state.save_signal_review_to_recording()

    session_key = recording_id or session_signals.session_key or ""
    app_state.active_recording = session_key

    # Update study-wide signal tracking
    signal_names = list(session_signals.signals.keys())
    app_state.update_study_signals(signal_names)

    # Use study-wide selection if available, with display-name recovery for
    # recordings whose signal IDs differ only by source namespace.
    signal_names = selected_signal_ids_for_available(
        signal_names,
        getattr(app_state, "study_selected_signals", None),
        getattr(app_state, "selected_signals", []) or [],
    )

    app_state.selected_signals = signal_names

    # Set initial active signal
    if signal_names:
        stashed_sig = None
        get_stashed = getattr(app_state, "get_per_recording_active_signal", None)
        if callable(get_stashed):
            stashed_sig = get_stashed(session_key)
        initial_signal = (
            stashed_sig if stashed_sig and stashed_sig in signal_names
            else signal_names[0]
        )
        app_state.active_signal = initial_signal
    else:
        app_state.active_signal = ""

    # Compute and store source hashes
    rec = None
    if study is not None and session_key:
        from nova_services.study_service import compute_source_hashes, get_recording

        rec = get_recording(study, session_key)
        if rec is not None and rec.source_paths and not rec.source_hashes:
            rec.source_hashes = compute_source_hashes(rec.source_paths)

    app_state.load_signal_review_from_recording(session_key)
    if not app_state.signal_review:
        app_state.init_signal_review(signal_names)
    if session_key and session_key not in app_state.recording_review:
        app_state.set_recording_review(session_key, "pending")

    # Restore from detection cache (memory then disk)
    cached = app_state.get_cached_recording(session_key)
    if cached and "session_signals" in cached:
        cached_session = cached["session_signals"]
        for sig_name, cached_sig in cached_session.signals.items():
            if sig_name in session_signals.signals and cached_sig.y_cleaned is not None:
                session_signals.signals[sig_name] = cached_sig
        app_state.native_session_signals = session_signals
        app_state.outlier_flags = cached.get("outlier_flags", {})
        app_state.burden_stats = cached.get("burden_stats", {})
    else:
        manifest = app_state.context.get("manifest")
        disk_restored = False
        if manifest is not None:
            from nova_services.cache_service import load_session_state
            from nova_services.state_cache_keys import (
                detection_config_hash_from_state,
                qc_config_hash_from_state,
                source_hashes_from_recording,
                source_hashes_from_session,
            )

            try:
                expected_source_hashes = (
                    source_hashes_from_session(session_signals)
                    or source_hashes_from_recording(rec)
                )
                disk_result = load_session_state(
                    session_key,
                    session_signals,
                    getattr(study, "study_path", None) or manifest.study_root,
                    expected_detection_config_hash=(
                        detection_config_hash_from_state(app_state)
                    ),
                    expected_qc_config_hash=qc_config_hash_from_state(app_state),
                    expected_source_hashes=expected_source_hashes,
                )
                if disk_result is not None:
                    app_state.native_session_signals = session_signals
                    app_state.outlier_flags = disk_result["outlier_flags"]
                    app_state.burden_stats = disk_result["burden_stats"]
                    app_state.cache_recording(session_key, {
                        "session_signals": session_signals,
                        "outlier_flags": disk_result["outlier_flags"],
                        "burden_stats": disk_result["burden_stats"],
                    })
                    if disk_result.get("undo_stack"):
                        app_state.set_per_recording_undo(
                            session_key, disk_result["undo_stack"],
                        )
                    if disk_result.get("redo_stack"):
                        app_state.set_per_recording_redo(
                            session_key, disk_result["redo_stack"],
                        )
                    if disk_result.get("qc_recompute_required"):
                        from nova_services.study_service import mark_finapres_qc_stale

                        mark_finapres_qc_stale(study, session_key, context=app_state.context)
                        app_state.set_per_recording_qc(session_key, {})
                    elif disk_result.get("qc_results"):
                        app_state.set_per_recording_qc(
                            session_key, disk_result["qc_results"],
                        )
                    disk_restored = True
            except (OSError, ValueError, KeyError) as exc:
                message = (
                    f"Failed to load disk cache for '{session_key}': {exc}. "
                    "Cached QC evidence was not restored; rerun QC before review "
                    "or export."
                )
                logger.warning(message)
                diag.event("qc.cache_restore_failed", {
                    "recording_id": session_key,
                    "error": str(exc),
                    "error_class": type(exc).__name__,
                }, level="warn")
                context = getattr(app_state, "context", None)
                if isinstance(context, dict):
                    context.setdefault("cache_restore_warnings", {})[
                        str(session_key)
                    ] = message
                    restore_warnings = context.setdefault("restore_warnings", [])
                    if isinstance(restore_warnings, list) and message not in restore_warnings:
                        restore_warnings.append(message)

        if not disk_restored:
            app_state.qc_results = {}

    from nova_desktop.finapres_review_state import restore_finapres_review
    try:
        restore_finapres_review(app_state, study, session_key, session_signals)
    except (ValueError, KeyError, TypeError) as exc:
        message = f"Saved Finapres review could not be restored: {exc}"
        logger.warning(message)
        app_state.context.setdefault("restore_warnings", []).append(message)

    # Restore per-session ephemeral state (may return a previously active signal)
    restored_signal = app_state.restore_recording_ephemeral(session_key)
    app_state.segment_results = []

    # Override active signal if ephemeral restore found one
    if restored_signal and restored_signal in (
        getattr(app_state, "selected_signals", None) or []
    ):
        app_state.active_signal = restored_signal

    # Determine correct pipeline stage
    from nova_desktop.app_state import DesktopStage

    session_signal_map = dict(
        getattr(app_state.native_session_signals, "signals", {}) or {}
    )
    selected_stage_scope = [
        name
        for name in (getattr(app_state, "selected_signals", None) or [])
        if name in session_signal_map
    ]
    if selected_stage_scope:
        has_detection = all(
            getattr(session_signal_map[name], "y_cleaned", None) is not None
            for name in selected_stage_scope
        )
    else:
        has_detection = any(
            getattr(sig, "y_cleaned", None) is not None
            for sig in session_signal_map.values()
        )
    if has_detection:
        if app_state.stage in (DesktopStage.UPLOAD, DesktopStage.PREPROCESS):
            app_state.force_stage(DesktopStage.QC)
    else:
        if app_state.stage != DesktopStage.PREPROCESS:
            app_state.force_stage(DesktopStage.PREPROCESS)

    rec_format = ""
    if study and session_key:
        from nova_services.study_service import get_recording as _get_rec

        _rec = _get_rec(study, session_key)
        rec_format = getattr(_rec, "format", "") if _rec else ""

    return LoadRecordingResult(
        success=True,
        recording_id=session_key,
        source="applied",
        format=rec_format,
    )


# ── Tier 1 ─────────────────────────────────────────────────────────────


def prepare_tier1(
    app_state: Any,
    session_signals: Any,
) -> Tier1Result:
    """Check whether Tier 1 processing is needed and prepare parameters.

    Returns ``Tier1Result(skipped=True)`` when no raw signals exist.
    Otherwise returns the config and edits ready for ``Tier1Worker``.
    """
    if not session_signals or not getattr(session_signals, "raw_signals", None):
        return Tier1Result(success=True, skipped=True)

    from nova_research.tier1_config import Tier1Config

    recording_id = str(getattr(app_state, "active_recording", "") or "").strip()
    if not recording_id:
        recording_id = str(getattr(session_signals, "session_key", "") or "").strip()

    # Prefer the richer resolver when available so invalid-config fallbacks
    # are surfaced instead of becoming factory-default processing.
    config = None
    effective_resolver = getattr(
        app_state,
        "_resolve_effective_tier1_config_state",
        None,
    )
    if callable(effective_resolver) and recording_id:
        try:
            resolved = effective_resolver(recording_id)
        except Exception as exc:
            error = (
                "Could not resolve effective Tier 1 configuration for "
                f"recording '{recording_id}': {exc}"
            )
            logger.warning(error, exc_info=True)
            return Tier1Result(success=False, error=error)
        if isinstance(resolved, tuple) and len(resolved) >= 3:
            config = resolved[0]
            fallbacks = [
                str(item)
                for item in (resolved[2] or [])
                if str(item).startswith("invalid_")
            ]
            if fallbacks:
                error = (
                    "Tier 1 configuration for recording "
                    f"'{recording_id}' is invalid "
                    f"({', '.join(fallbacks)}). Fix the stored Tier 1 "
                    "configuration before processing."
                )
                logger.warning(error)
                return Tier1Result(success=False, error=error)

    effective_getter = getattr(app_state, "get_effective_tier1_config", None)
    if config is None and callable(effective_getter) and recording_id:
        try:
            config = effective_getter(recording_id)
        except Exception as exc:
            error = (
                "Could not resolve effective Tier 1 configuration for "
                f"recording '{recording_id}': {exc}"
            )
            logger.warning(error, exc_info=True)
            return Tier1Result(success=False, error=error)

    if config is None:
        default_resolver = getattr(
            app_state,
            "_resolve_study_default_tier1_config_state",
            None,
        )
        if callable(default_resolver):
            try:
                resolved = default_resolver()
            except Exception as exc:
                error = (
                    "Could not resolve study-default Tier 1 configuration: "
                    f"{exc}"
                )
                logger.warning(error, exc_info=True)
                return Tier1Result(success=False, error=error)
            if isinstance(resolved, tuple) and len(resolved) >= 3:
                config = resolved[0]
                fallbacks = [
                    str(item)
                    for item in (resolved[2] or [])
                    if str(item).startswith("invalid_")
                ]
                if fallbacks:
                    error = (
                        "Tier 1 study-default configuration is invalid "
                        f"({', '.join(fallbacks)}). Fix the stored Tier 1 "
                        "configuration before processing."
                    )
                    logger.warning(error)
                    return Tier1Result(success=False, error=error)

    if config is None:
        default_getter = getattr(app_state, "_get_study_default_tier1_config", None)
        if callable(default_getter):
            try:
                config = default_getter()
            except Exception as exc:
                error = (
                    "Could not resolve study-default Tier 1 configuration: "
                    f"{exc}"
                )
                logger.warning(error, exc_info=True)
                return Tier1Result(success=False, error=error)

    if config is None:
        config = Tier1Config()

    # Deep-copy manual edits for thread safety
    edits_copy = None
    edits_getter = getattr(app_state, "get_all_tier1_edits", None)
    if recording_id and callable(edits_getter):
        raw_edits = edits_getter(recording_id)
        if raw_edits:
            edits_copy = {k: v.copy() for k, v in raw_edits.items()}

    return Tier1Result(
        success=True,
        skipped=False,
        config=config,
        edits=edits_copy,
    )


# ── Detection ───────────────────────────────────────────────────────────


def prepare_detection(
    app_state: Any,
    session: Any,
    signals: List[str] | None = None,
) -> tuple[list[str], dict[str, dict[str, Any]]] | DetectionResult:
    """Validate preconditions and resolve detection parameters.

    Returns ``(selected_signals, settings)`` on success, or a
    ``DetectionResult`` with ``success=False`` on error.
    """
    # QAction.triggered can pass a checked-state bool through UI call chains.
    # Treat it as "no explicit signal override" so detection uses app state.
    if isinstance(signals, bool):
        signals = None

    if session is None:
        return DetectionResult(
            success=False, error="Load data before running detection.",
        )

    available = list(getattr(session, "signals", {}) or {})
    requested = list(
        (signals if signals is not None else getattr(app_state, "selected_signals", []))
        or []
    )
    resolved = resolve_preselected_signal_ids(available, requested)
    selected = [name for name in available if name in resolved]

    if not selected and signals is None:
        study_selected = getattr(app_state, "study_selected_signals", None)
        if study_selected is not None:
            study_resolved = resolve_preselected_signal_ids(available, study_selected)
            selected = [name for name in available if name in study_resolved]
            if not selected and list(study_selected or []):
                return DetectionResult(
                    success=False,
                    error=(
                        "The study-wide signal selection has no signals available "
                        "in this recording. Open Analysis -> Signal Selection "
                        "(Ctrl+L) and choose signals present in the current "
                        "recording."
                    ),
                )

    if not selected:
        if requested:
            missing = ", ".join(str(name) for name in requested[:5])
            suffix = "" if len(requested) <= 5 else f", +{len(requested) - 5} more"
            return DetectionResult(
                success=False,
                error=(
                    "The selected signal(s) are not available in the loaded "
                    f"recording: {missing}{suffix}."
                ),
            )
        return DetectionResult(
            success=False,
            error="No beat-derived signals are available for detection.",
        )

    try:
        settings = app_state.resolve_settings_for_signals(
            selected, strict=True,
        )
    except ValueError as exc:
        return DetectionResult(success=False, error=str(exc))

    return selected, settings


def apply_detection_results(
    app_state: Any,
    study: Any,
    raw_results: Dict[str, Any],
    selected_signals: list[str],
    *,
    emit_finished: bool = True,
) -> DetectionResult:
    """Apply detection worker results to app state.

    Performs the same state mutations as
    ``MainWindow._on_native_detection_done`` minus UI updates.
    """
    from nova_desktop.app_state import DesktopStage

    flags = dict(app_state.outlier_flags)
    burden = dict(app_state.burden_stats)
    # A restored review has a source-verified recipe for each reviewed signal.
    # Keep those recipes and their arrays together across a selective rerun.
    from nova_desktop.finapres_review_state import restored_finapres_signals
    retained = restored_finapres_signals(study, app_state)
    processed_signals: list[str] = []

    for sig_name, det_result in raw_results.items():
        flags[sig_name] = det_result.signal.outlier_flags
        burden[sig_name] = det_result.burden
        processed_signals.append(sig_name)
        if app_state.native_session_signals is not None:
            session = app_state.native_session_signals
            updated_signals = dict(session.signals)
            updated_signals[sig_name] = det_result.signal
            session.signals = updated_signals

    if app_state.native_session_signals is not None:
        processed_set = set(processed_signals)
        session = app_state.native_session_signals
        session_signals = dict(getattr(session, "signals", {}) or {})
        session_signal_ids = set(session_signals)
        flags = {
            sig_name: flag_values
            for sig_name, flag_values in flags.items()
            if sig_name in session_signal_ids
        }
        burden = {
            sig_name: stats
            for sig_name, stats in burden.items()
            if sig_name in session_signal_ids
        }
        if selected_signals:
            for sig_name, signal in session_signals.items():
                if sig_name in processed_set or sig_name in retained:
                    continue
                flags.pop(sig_name, None)
                burden.pop(sig_name, None)
                if hasattr(signal, "y_cleaned"):
                    signal.y_cleaned = None
                if hasattr(signal, "outlier_flags"):
                    signal.outlier_flags = None
                if hasattr(signal, "detection_outlier_flags"):
                    signal.detection_outlier_flags = None

    from nova_desktop.finapres_review_state import record_study_detection
    record_study_detection(study, app_state, raw_results, preserve_unprocessed=bool(retained))
    app_state.outlier_flags = flags
    app_state.burden_stats = burden

    # Detection invalidates manual edits
    if processed_signals:
        from nova_services.diagnostic_recorder import diag
        diag.event("detection.manual_edits_cleared", {"signals": list(processed_signals)}, level="warn")
        app_state.clear_manual_edit_history_for_signals(processed_signals)

    # Clear stale downstream state
    session_key = app_state.active_recording
    app_state.qc_results = {}
    app_state.segment_results = []

    # Clear stale segment results from study analysis_state
    if study is not None and session_key:
        analysis_state = getattr(study, "analysis_state", {})
        per_recording = (
            analysis_state.get("per_recording", {})
            if isinstance(analysis_state, dict)
            else {}
        )
        if isinstance(per_recording, dict):
            rec_state = per_recording.get(session_key)
            if isinstance(rec_state, dict) and "segment_results" in rec_state:
                rec_state.pop("segment_results", None)
                _dirty = getattr(app_state, "study_dirty", None)
                if _dirty is not None and hasattr(_dirty, "emit"):
                    _dirty.emit()

    # Cache in memory
    if session_key and app_state.native_session_signals is not None:
        app_state.cache_recording(session_key, {
            "session_signals": app_state.native_session_signals,
            "outlier_flags": flags,
            "burden_stats": burden,
        })

    if emit_finished:
        _det_signal = getattr(app_state, "detection_finished", None)
        if _det_signal is not None and hasattr(_det_signal, "emit"):
            _det_signal.emit()

    # Transition to QC (if state machine is available)
    stage = getattr(app_state, "stage", None)
    if stage is not None:
        try:
            if stage == DesktopStage.PREPROCESS:
                app_state.transition_to(DesktopStage.QC)
        except (ValueError, AttributeError):
            logger.warning(
                "State transition PREPROCESS -> QC failed after detection",
                exc_info=True,
            )

    return DetectionResult(
        success=True,
        processed_signals=processed_signals,
        burden={k: dict(v) if isinstance(v, dict) else v for k, v in burden.items()},
    )


# ── QC ──────────────────────────────────────────────────────────────────


def prepare_qc(
    app_state: Any,
    session: Any,
) -> tuple[Any, Any] | QCResult:
    """Validate QC preconditions and return worker parameters.

    Returns ``(session_copy, qc_config)`` on success, or a
    ``QCResult`` with ``success=False`` on error.
    """
    if session is None:
        return QCResult(success=False, error="No session data loaded.")

    qc_config = app_state.qc_config
    selected = [
        str(name)
        for name in (getattr(app_state, "selected_signals", []) or [])
        if str(name)
    ]
    if selected:
        available = list(getattr(session, "signals", {}) or {})
        resolved = resolve_preselected_signal_ids(available, selected)
        selected_available = [name for name in available if name in resolved]
        if not selected_available:
            return QCResult(
                success=False,
                error=(
                    "The selected signal(s) are not available in the loaded "
                    "recording. Open Analysis -> Signal Selection (Ctrl+L) "
                    "and choose signals present in this recording."
                ),
            )
        signal_map = getattr(session, "signals", {}) or {}
        detection_required = [
            name
            for name in selected_available
            if not is_epoch_level_signal(signal_map.get(name))
        ]
        if not detection_required:
            return QCResult(
                success=False,
                error=(
                    "No selected signals require the retained QC pipeline. "
                    "The selected signal(s) are epoch-level aggregate features; "
                    "compute segments directly for review/export."
                ),
            )
        missing_detection = [
            name
            for name in detection_required
            if getattr(signal_map.get(name), "y_cleaned", None)
            is None
        ]
        if missing_detection:
            preview = ", ".join(str(name) for name in missing_detection[:5])
            suffix = (
                ""
                if len(missing_detection) <= 5
                else f", +{len(missing_detection) - 5} more"
            )
            return QCResult(
                success=False,
                error=(
                    "Run detection first (F5) for every selected analysis "
                    f"signal before running QC. Missing: {preview}{suffix}."
                ),
            )
        session_copy = session.readonly_copy()
        copied_signals = getattr(session_copy, "signals", None)
        if isinstance(copied_signals, dict):
            selected_set = set(detection_required)
            session_copy.signals = {
                name: signal
                for name, signal in copied_signals.items()
                if name in selected_set or _is_qc_auxiliary_device_flag(name, signal)
            }
    else:
        signal_map = getattr(session, "signals", {}) or {}
        detection_required = [
            name
            for name in signal_map
            if not is_epoch_level_signal(signal_map.get(name))
        ]
        if not any(
            getattr(signal_map.get(name), "y_cleaned", None) is not None
            for name in detection_required
        ):
            return QCResult(
                success=False,
                error="Run detection first (F5) before running the QC pipeline.",
            )
        session_copy = session.readonly_copy()
        copied_signals = getattr(session_copy, "signals", None)
        if isinstance(copied_signals, dict):
            detection_required_set = set(detection_required)
            session_copy.signals = {
                name: signal
                for name, signal in copied_signals.items()
                if name in detection_required_set
                or _is_qc_auxiliary_device_flag(name, signal)
            }
    return session_copy, qc_config


def _is_qc_auxiliary_device_flag(signal_id: str, signal: Any) -> bool:
    """Return whether *signal* should accompany selected analysis signals into QC.

    Device-state channels are not normally selected for analysis. The retained
    default QC policy only needs noBeatDetected as an auxiliary input.
    """

    text = f"{signal_id} {getattr(signal, 'name', '')}".lower()
    if "nobeatdetected" in text:
        return True
    metadata = getattr(signal, "metadata", {}) or {}
    if isinstance(metadata, dict):
        category = str(metadata.get("signal_category", "") or "").lower()
        return category == "device_flag" and "nobeat" in text
    return False


def _selected_analysis_signal_ids(app_state: Any) -> list[str]:
    selected = [
        str(name)
        for name in (getattr(app_state, "selected_signals", []) or [])
        if str(name)
    ]
    session = getattr(app_state, "native_session_signals", None)
    available = (
        list(getattr(session, "signals", {}) or {})
        if session is not None
        else []
    )
    if selected and available:
        resolved = resolve_preselected_signal_ids(available, selected)
        available_selected = [name for name in available if name in resolved]
        if available_selected:
            return available_selected
    return selected


def apply_qc_results(
    app_state: Any,
    qc_results: Dict[str, Any],
    *,
    emit_changed: bool = True,
) -> QCResult:
    """Apply QC worker results to app state."""
    validation_error = _validate_qc_results_payload(qc_results, app_state)
    if validation_error:
        diag.event("qc.results_rejected", {
            "error": validation_error,
            "keys": sorted(qc_results) if isinstance(qc_results, dict) else [],
        }, level="error")
        return QCResult(success=False, error=validation_error)

    set_qc_results = getattr(app_state, "set_qc_results", None)
    if callable(set_qc_results):
        set_qc_results(qc_results, emit_changed=emit_changed)
    else:
        app_state.qc_results = qc_results
    transition_error = _advance_to_review_after_qc(app_state)
    if transition_error:
        return QCResult(success=False, error=transition_error, qc_results=qc_results)
    return QCResult(success=True, qc_results=qc_results)


def _validate_qc_results_payload(qc_results: Any, app_state: Any = None) -> str | None:
    """Return an error when a QC worker payload is incomplete."""

    if not isinstance(qc_results, dict):
        return "QC results must be a dictionary."
    if "no_beat_status" in qc_results:
        coverage = qc_results["no_beat_status"]
        if not isinstance(coverage, dict) or any(
            status not in ("applied", "partial", "unaligned", "unavailable", "not_applicable")
            for status in coverage.values()
        ):
            return "QC results contain invalid no-beat coverage. Rerun QC."
    required = {
        "flags": dict,
        "beat_masks": dict,
        "check_masks": dict,
    }
    for key, expected_type in required.items():
        if key not in qc_results:
            return (
                f"QC results are missing '{key}'. Rerun QC so review and export "
                "use complete NB / PR / Rh evidence."
            )
        if not isinstance(qc_results.get(key), expected_type):
            return (
                f"QC results field '{key}' must be a {expected_type.__name__}; "
                f"got {type(qc_results.get(key)).__name__}."
            )
    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return None
    expected = _signals_requiring_retained_qc(
        _signals_in_segment_qc_scope(app_state, session)
    )
    if not expected:
        return None
    missing_beat_masks = _missing_qc_mask_signals(qc_results.get("beat_masks"), expected)
    check_masks = qc_results.get("check_masks")
    missing_check_masks = (
        list(expected)
        if not isinstance(check_masks, dict) or not check_masks
        else [
            signal_name
            for signal_name in expected
            if not isinstance(check_masks.get(signal_name), dict)
            or not check_masks.get(signal_name)
        ]
    )
    missing = sorted(set(missing_beat_masks) | set(missing_check_masks))
    if missing:
        shown = ", ".join(missing[:8])
        if len(missing) > 8:
            shown += f", +{len(missing) - 8} more"
        return (
            "QC results are missing retained NB / PR / Rh masks for selected "
            f"review signal(s): {shown}. Rerun QC so review and export use "
            "complete segment-scoped evidence."
        )

    signal_map = getattr(session, "signals", {}) or {}
    for signal_name in expected:
        signal = signal_map.get(signal_name)
        if signal is None:
            continue
        try:
            n = len(signal)
        except (TypeError, AttributeError) as exc:
            diag.event("qc.review.mask_length_check_skipped", {
                "signal": signal_name,
                "stage": "signal_length",
                "error": str(exc),
                "error_class": type(exc).__name__,
            }, level="warn")
            y = getattr(signal, "y_original", None)
            n = len(y) if y is not None else None
        if n is None:
            continue
        beat_mask = qc_results["beat_masks"].get(signal_name)
        try:
            beat_mask_len = len(beat_mask) if beat_mask is not None else n
        except TypeError as exc:
            diag.event("qc.review.mask_length_check_skipped", {
                "signal": signal_name,
                "stage": "beat_mask_length",
                "error": str(exc),
                "error_class": type(exc).__name__,
            }, level="warn")
            beat_mask_len = -1
        if beat_mask is not None and beat_mask_len != n:
            return (
                f"QC beat mask for '{signal_name}' has length {beat_mask_len} "
                f"but the signal has length {n}."
            )
        per_check = qc_results["check_masks"].get(signal_name, {})
        if isinstance(per_check, dict):
            for check_name, mask in per_check.items():
                try:
                    mask_len = len(mask)
                except TypeError as exc:
                    diag.event("qc.review.mask_length_check_skipped", {
                        "signal": signal_name,
                        "check": str(check_name),
                        "stage": "check_mask_length",
                        "error": str(exc),
                        "error_class": type(exc).__name__,
                    }, level="warn")
                    mask_len = -1
                if mask_len != n:
                    return (
                        f"QC check mask '{check_name}' for '{signal_name}' has "
                        f"length {mask_len} but the signal has length {n}."
                    )
    return None


def _advance_to_review_after_qc(app_state: Any) -> str | None:
    """Move the pipeline into REVIEW once QC evidence exists."""

    try:
        from nova_desktop.app_state import DesktopStage
    except Exception as exc:
        message = f"Could not import DesktopStage while applying QC results: {exc}"
        diag.event("qc.review_transition_failed", {
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="error")
        return message

    stage = getattr(app_state, "stage", None)
    if stage not in (DesktopStage.PREPROCESS, DesktopStage.QC):
        return None
    try:
        if stage == DesktopStage.PREPROCESS:
            app_state.transition_to(DesktopStage.QC)
        if getattr(app_state, "stage", None) == DesktopStage.QC:
            app_state.transition_to(DesktopStage.REVIEW)
    except (ValueError, AttributeError) as exc:
        message = "State transition to REVIEW failed after QC results were applied."
        logger.warning(
            message,
            exc_info=True,
        )
        diag.event("qc.review_transition_failed", {
            "stage": str(stage),
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="error")
        return f"{message} {exc}"
    return None


# ── Segments ────────────────────────────────────────────────────────────


def _column_name_for_signal_id(signal_name: str) -> str:
    return signal_name.split(":", 1)[1] if ":" in signal_name else signal_name


def _signals_in_segment_qc_scope(app_state: Any, session: Any) -> list[str]:
    session_signals = getattr(session, "signals", {}) or {}
    available = list(session_signals) if isinstance(session_signals, dict) else []
    selected = [
        str(name)
        for name in (getattr(app_state, "selected_signals", []) or [])
        if str(name)
    ]
    if selected and available:
        resolved = resolve_preselected_signal_ids(available, selected)
        return [name for name in available if name in resolved]
    if selected:
        return selected
    return available


def _signals_requiring_retained_qc(signal_names: list[str]) -> list[str]:
    expected: list[str] = []
    for signal_name in signal_names:
        descriptor = get_descriptor_by_column_or_alias(
            _column_name_for_signal_id(signal_name)
        )
        checks = set(getattr(descriptor, "qc_checks", ()) or ())
        if checks & RETAINED_QC_CHECK_NAMES:
            expected.append(signal_name)
    return expected


def _missing_qc_mask_signals(qc_masks: Any, expected: list[str]) -> list[str]:
    if not expected:
        return []
    if not isinstance(qc_masks, dict) or not qc_masks:
        return list(expected)
    return [signal_name for signal_name in expected if signal_name not in qc_masks]


def uses_transferred_review_samples(app_state: Any, session: Any, qc_masks: Any = None) -> bool:
    """Whether all selected channels retain the verified simple-view sample policy."""
    reviewed = getattr(session, "_nova_reviewed_segment_signals", None)
    if not isinstance(reviewed, frozenset) or not reviewed:
        return False
    if getattr(app_state, "qc_results", None) or (
        qc_masks is not None and not (isinstance(qc_masks, dict) and not qc_masks)
    ):
        return False
    selected = _signals_in_segment_qc_scope(app_state, session)
    return bool(selected) and reviewed.issuperset(selected)


def segment_qc_mask_precondition_error(
    app_state: Any,
    session: Any,
    qc_masks: Any,
) -> str | None:
    """Return a user-facing error if segment stats would lack retained QC masks."""

    if uses_transferred_review_samples(app_state, session, qc_masks):
        return None
    selected = _signals_in_segment_qc_scope(app_state, session)
    expected_qc = _signals_requiring_retained_qc(selected)
    missing_qc = _missing_qc_mask_signals(qc_masks, expected_qc)
    if not missing_qc:
        return None

    shown = ", ".join(missing_qc[:8])
    if len(missing_qc) > 8:
        shown += f", +{len(missing_qc) - 8} more"
    return (
        "Segment statistics for selected physiological signals require "
        "retained QC beat masks so QC exclusions are applied inside the "
        "analysis segments. Run QC (F6), then refresh results (F7). "
        f"Missing QC masks for: {shown}."
    )


def prepare_segments(
    app_state: Any,
    session: Any,
) -> tuple[list, Any, dict | None, dict | None] | SegmentResult:
    """Validate and resolve segment computation parameters.

    Returns ``(segment_defs, segment_config, qc_masks, source_delays)``
    on success, or a ``SegmentResult`` with ``success=False`` on error.
    """
    if session is None:
        return SegmentResult(success=False, error="No session data loaded.")

    from nova_services.segments import SegmentDef, analysis_segment_defs

    segment_defs = list(app_state.segment_defs)

    # Adopt marker-defined regions when no explicit defs exist
    if not segment_defs:
        if session.segment_regions:
            for idx, region in enumerate(session.segment_regions):
                seg = SegmentDef.create(
                    name=region.get("label", f"Region {idx + 1}"),
                    start_sec=region["start"],
                    stop_sec=region["stop"],
                    source="markers",
                )
                segment_defs.append(seg)
            logger.info(
                "Built %d segment(s) from marker regions.", len(segment_defs),
            )
        else:
            return SegmentResult(
                success=False,
                error=(
                    "No segment boundaries defined and no marker regions "
                    "available. Define/import segment boundaries first, or "
                    "explicitly add a full_recording segment for whole-recording "
                    "analysis."
                ),
            )
        app_state.segment_defs = segment_defs

    if not segment_defs:
        return SegmentResult(
            success=False,
            error="Could not determine segment boundaries.",
        )

    segment_defs = analysis_segment_defs(segment_defs)
    if not segment_defs:
        return SegmentResult(
            success=False,
            error=(
                "No analysis segments remain after resolving generated bins. "
                "Review segment definitions before refreshing results."
            ),
        )

    config = app_state.segment_config
    qc_masks = None
    if app_state.qc_results:
        qc_masks = app_state.qc_results.get("beat_masks")
    qc_error = segment_qc_mask_precondition_error(app_state, session, qc_masks)
    if qc_error:
        return SegmentResult(
            success=False,
            error=qc_error,
            severity="warning",
            title="Run QC Before Refreshing Results",
        )

    # Extract per-source delays for cross-device alignment.
    # Guard against double-offset: if ingest-time offsets were applied
    # during load_session_files() AND the user also set analysis-time
    # source_delays for the same source tags, warn about the interaction.
    source_config = getattr(app_state, "segment_source_config", None)
    source_delays = (
        dict(source_config.source_delays)
        if source_config and source_config.source_delays
        else None
    )

    if source_delays and session is not None:
        ingest_offsets = getattr(session, "metadata", {}).get("_time_offsets", {})
        if ingest_offsets:
            for tag, delay in source_delays.items():
                ingest_val = ingest_offsets.get(tag, 0.0)
                if abs(ingest_val) > 1e-9 and abs(delay) > 1e-9:
                    logger.warning(
                        "Source '%s' has BOTH ingest-time offset (%.3fs, "
                        "already applied to signal timestamps) AND "
                        "analysis-time delay (%.3fs in source_delays). "
                        "Total effective shift is %.3fs. If this is "
                        "unintended, set source_delay to 0 for this source.",
                        tag, ingest_val, delay, ingest_val + delay,
                    )

    return segment_defs, config, qc_masks, source_delays


def prepare_segment_processing(
    app_state: Any,
    session: Any,
    segment_defs: list[Any],
    source_delays: dict[str, float] | None,
) -> tuple[Any, dict[str, dict[str, Any]]] | SegmentResult:
    """Resolve and validate the opt-in segment-local processing plan.

    Recording-scope mode returns an empty settings mapping and preserves the
    historical computation path.  Active mode requires an explicit analysis
    signal selection and strict per-signal detector settings; there is no
    fallback profile assignment at this scientific boundary.
    """

    from nova_services.segment_processing_scope import (
        SegmentProcessingConfig,
        validate_segment_local_processing_request,
    )

    processing_config = getattr(
        app_state,
        "segment_processing_config",
        None,
    )
    if processing_config is None:
        processing_config = SegmentProcessingConfig()
    if not isinstance(processing_config, SegmentProcessingConfig):
        return SegmentResult(
            success=False,
            error=(
                "Segment processing configuration is invalid. Expected a "
                "validated SegmentProcessingConfig instance."
            ),
            severity="warning",
            title="Invalid Segment Processing Configuration",
        )
    if not processing_config.enabled:
        return processing_config, {}
    if session is None:
        return SegmentResult(
            success=False,
            error="Segment-local processing requires a loaded recording.",
            severity="warning",
            title="Segment-Local Processing Blocked",
        )

    active_recording = str(
        getattr(app_state, "active_recording", "") or ""
    ).strip()
    get_manual_recordings = getattr(
        app_state,
        "get_recordings_with_manual_edits",
        None,
    )
    if callable(get_manual_recordings):
        manual_recordings = {
            str(item)
            for item in (get_manual_recordings() or [])
            if str(item)
        }
    else:
        manual_recordings = {
            str(item)
            for item in (
                getattr(app_state, "recordings_with_manual_edits", set()) or set()
            )
            if str(item)
        }
    if active_recording and active_recording in manual_recordings:
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing cannot currently reconcile Tier 2 "
                "manual point edits with a newly detected local context. "
                "Clear/revert those edits or use recording-scope processing. "
                "Analysis exclusion regions remain supported."
            ),
            severity="warning",
            title="Segment-Local Processing Conflicts with Manual Edits",
        )

    available = list(getattr(session, "signals", {}) or {})
    requested = [
        str(signal_id)
        for signal_id in (getattr(app_state, "selected_signals", []) or [])
        if str(signal_id).strip()
    ]
    if not requested:
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing requires an explicit analysis "
                "signal selection. Open Analysis -> Signal Selection "
                "(Ctrl+L), choose the intended signals, and retry."
            ),
            severity="warning",
            title="Select Signals for Segment-Local Processing",
        )
    resolved = resolve_preselected_signal_ids(available, requested)
    selected = [signal_id for signal_id in available if signal_id in resolved]
    if len(selected) != len(set(requested)):
        shown = ", ".join(requested[:8])
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing could not resolve every explicitly "
                f"selected signal in this recording: {shown}."
            ),
            severity="warning",
            title="Segment-Local Signal Selection Conflict",
        )

    # Transferred Finapres edits are part of the recording recipe, even
    # before the first study edit populates the manual-edit history.
    edited = [
        key for key in selected
        if (session.signals[key].metadata.get("finapres_processing") or {}).get("edits")
    ]
    if edited:
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing starts from original samples and would ignore "
                f"Finapres corrections on {', '.join(edited)}. Turn off Segment-Local "
                "Processing in Analysis and refresh results (F7) to use the reviewed samples."
            ),
            severity="warning",
            title="Keep Finapres Corrections",
        )

    resolver = getattr(app_state, "resolve_settings_for_signals", None)
    if not callable(resolver):
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing requires strict per-signal "
                "detection-settings resolution, but the current state does "
                "not provide it."
            ),
            severity="warning",
            title="Segment-Local Detection Settings Missing",
        )
    try:
        settings = resolver(selected, strict=True)
    except (KeyError, TypeError, ValueError) as exc:
        return SegmentResult(
            success=False,
            error=f"Could not resolve segment-local detection settings: {exc}",
            severity="warning",
            title="Segment-Local Detection Settings Invalid",
        )
    if not isinstance(settings, dict):
        return SegmentResult(
            success=False,
            error="Resolved segment-local detection settings are not an object.",
            severity="warning",
            title="Segment-Local Detection Settings Invalid",
        )
    normalized_settings = {
        str(signal_id): dict(signal_settings)
        for signal_id, signal_settings in settings.items()
        if isinstance(signal_settings, dict)
    }
    if set(normalized_settings) != set(selected):
        unresolved = sorted(set(selected) - set(normalized_settings))
        return SegmentResult(
            success=False,
            error=(
                "Segment-local processing settings are incomplete for: "
                + ", ".join(unresolved)
            ),
            severity="warning",
            title="Segment-Local Detection Settings Incomplete",
        )
    try:
        validate_segment_local_processing_request(
            getattr(session, "signals", {}) or {},
            segment_defs,
            normalized_settings,
            processing_config,
            source_delays=source_delays,
        )
    except (TypeError, ValueError) as exc:
        return SegmentResult(
            success=False,
            error=str(exc),
            severity="warning",
            title="Segment-Local Processing Blocked",
        )
    return processing_config, normalized_settings


def apply_segment_results(
    app_state: Any,
    study: Any,
    results: list,
    *,
    emit_changed: bool = True,
) -> SegmentResult:
    """Apply segment worker results to app state and study."""
    from nova_services.segment_processing_scope import (
        SegmentProcessingConfig,
        processing_scope_payload_from_results,
    )
    from nova_services.segment_result_persistence import serialize_segment_results
    from nova_services.segments import analysis_segment_defs

    current_processing_config = getattr(
        app_state,
        "segment_processing_config",
        None,
    )
    if current_processing_config is None:
        current_processing_config = SegmentProcessingConfig()
    if not isinstance(current_processing_config, SegmentProcessingConfig):
        return SegmentResult(
            success=False,
            error=(
                "Segment results were not applied because the current "
                "SegmentProcessingConfig is invalid."
            ),
        )
    try:
        active_scope = processing_scope_payload_from_results(results)
    except ValueError as exc:
        return SegmentResult(success=False, error=str(exc))
    if active_scope is not None:
        result_config_hash = str(
            active_scope.get("processing_config_hash", "") or ""
        )
        if (
            not current_processing_config.enabled
            or result_config_hash != current_processing_config.compute_hash()
        ):
            return SegmentResult(
                success=False,
                error=(
                    "Segment-local results were produced under a processing "
                    "configuration that is no longer active. Refresh results "
                    "under the current SegmentProcessingConfig."
                ),
            )
    elif current_processing_config.enabled and results:
        return SegmentResult(
            success=False,
            error=(
                "Recording-scope segment results cannot be applied while "
                "segment-local processing is enabled. Refresh results under "
                "the current SegmentProcessingConfig."
            ),
        )

    active = getattr(app_state, "active_recording", None)
    if not current_processing_config.enabled and uses_transferred_review_samples(
        app_state, getattr(app_state, "native_session_signals", None)
    ):
        for result in results:
            result.metadata["sample_policy"] = "finapres_reviewed_samples"
            result.metadata["device_qc_applied"] = False
    serialized = serialize_segment_results(results) if study is not None and active else []
    current_windows = analysis_segment_defs(app_state.segment_defs)
    if [getattr(result, "segment_def", None) for result in results] != current_windows:
        return SegmentResult(
            success=False,
            error="Segment results do not cover the current analysis windows. Refresh results (F7).",
        )

    set_segment_results = getattr(app_state, "set_segment_results", None)
    if callable(set_segment_results):
        set_segment_results(results, emit_changed=emit_changed)
    else:
        app_state.segment_results = results

    # Persist segment results to study for cross-recording export
    if study is not None:
        if serialized:
            analysis_state = study.analysis_state
            if isinstance(analysis_state, dict):
                per_rec = analysis_state.setdefault("per_recording", {})
                if isinstance(per_rec, dict):
                    rec_state = per_rec.setdefault(active, {})
                    from nova_services.segment_result_persistence import (
                        build_segment_results_context,
                        segment_results_context_is_complete,
                    )

                    try:
                        persistence_context = build_segment_results_context(
                            app_state,
                            study,
                            active,
                            segment_results=serialized,
                        )
                    except Exception:
                        logger.exception(
                            "Could not build segment-result persistence "
                            "context for %r",
                            active,
                        )
                        persistence_context = {}
                    if not segment_results_context_is_complete(
                        persistence_context,
                    ):
                        rec_state.pop("segment_results", None)
                        rec_state.pop("segment_results_context", None)
                        logger.error(
                            "Segment results for %r remain available in "
                            "memory but were not persisted because their "
                            "source/configuration context is incomplete.",
                            active,
                        )
                    else:
                        rec_state["segment_results"] = serialized
                        rec_state["segment_results_context"] = persistence_context
                        get_segment_reviews = getattr(
                            app_state,
                            "get_segment_signal_reviews_for_recording",
                            None,
                        )
                        if callable(get_segment_reviews):
                            rec_state["segment_signal_reviews"] = (
                                get_segment_reviews(active)
                            )
                        get_user_exclusions = getattr(
                            app_state,
                            "get_user_exclusion_regions_for_recording",
                            None,
                        )
                        if callable(get_user_exclusions):
                            rec_state["user_exclusion_regions"] = (
                                get_user_exclusions(active)
                            )
                        _dirty = getattr(app_state, "study_dirty", None)
                        if (
                            emit_changed
                            and _dirty is not None
                            and hasattr(_dirty, "emit")
                        ):
                            _dirty.emit()

    return SegmentResult(
        success=True,
        segment_defs=list(app_state.segment_defs),
        results=results,
    )


# ── Signal / recording review ──────────────────────────────────────────


def _known_current_segment_ids(app_state: Any) -> set[str]:
    """Return non-empty segment ids from the active analysis scope."""

    return {
        str(getattr(seg, "id", "") or "").strip()
        for seg in (getattr(app_state, "segment_defs", []) or [])
        if str(getattr(seg, "id", "") or "").strip()
    }


def _signal_exists_in_current_session(app_state: Any, signal_name: str) -> bool:
    """Return whether *signal_name* is known in the current native session."""

    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return True
    known = set(getattr(session, "signals", {}).keys())
    raw = set((getattr(session, "raw_signals", None) or {}).keys())
    return signal_name in known or signal_name in raw


def set_segment_signal_review_bulk(
    app_state: Any,
    signal_name: str,
    status: str,
    *,
    segment_ids: list[str] | tuple[str, ...] | set[str] | None = None,
    recording_id: str | None = None,
    reason: str = "",
    inherited_from_signal: bool | None = None,
) -> bool:
    """Set one signal's review status across several active segments.

    If ``segment_ids`` is omitted, every current analysis segment is targeted.
    ``pending`` clears explicit segment-scoped overrides where the app state
    supports that operation, restoring the normal signal-level fallback.
    """

    signal_name = str(signal_name or "").strip()
    status = str(status or "").strip()
    if not signal_name or status not in SEGMENT_REVIEW_STATUSES:
        return False
    if not _signal_exists_in_current_session(app_state, signal_name):
        logger.warning(
            "set_segment_signal_review_bulk: signal '%s' not found in session",
            signal_name,
        )
        return False

    known_segment_ids = _known_current_segment_ids(app_state)
    if segment_ids is None:
        target_segment_ids = sorted(known_segment_ids)
    else:
        target_segment_ids = [
            str(segment_id or "").strip()
            for segment_id in segment_ids
            if str(segment_id or "").strip()
        ]

    if not target_segment_ids:
        return False
    if known_segment_ids:
        unknown = [sid for sid in target_segment_ids if sid not in known_segment_ids]
        if unknown:
            logger.warning(
                "set_segment_signal_review_bulk: segment(s) not found in active analysis scope: %s",
                ", ".join(unknown),
            )
            return False

    rid = recording_id or getattr(app_state, "active_recording", "")
    if status == "pending":
        clearer = getattr(app_state, "clear_segment_signal_review", None)
        if callable(clearer):
            for segment_id in target_segment_ids:
                clearer(rid, segment_id, signal_name)
            return True

    setter = getattr(app_state, "set_segment_signal_review", None)
    if not callable(setter):
        return False
    for segment_id in target_segment_ids:
        setter(
            rid,
            segment_id,
            signal_name,
            status,
            reason=reason,
            inherited_from_signal=inherited_from_signal,
        )
    return True


def set_signal_review(
    app_state: Any,
    signal_name: str,
    status: str,
) -> bool:
    """Set review status for a signal.

    Returns ``True`` on success, ``False`` if the signal name is
    not recognized in the current session.
    """
    # Validate signal name exists in the current session
    if not _signal_exists_in_current_session(app_state, signal_name):
        logger.warning(
            "set_signal_review: signal '%s' not found in session", signal_name,
        )
        return False

    app_state.set_signal_review(signal_name, status)
    app_state.save_signal_review_to_recording()
    _advance_to_review_after_qc(app_state)
    if _known_current_segment_ids(app_state):
        if status in {"approved", "rejected"}:
            set_segment_signal_review_bulk(
                app_state,
                signal_name,
                status,
                inherited_from_signal=True,
            )
        elif status == "pending":
            set_segment_signal_review_bulk(app_state, signal_name, "pending")

    # Check if all signals reviewed → auto-set recording review
    # Scope follows the visible review panel: selected signals when present.
    review_map = dict(getattr(app_state, "signal_review", {}) or {})
    selected_scope = [
        str(name)
        for name in (getattr(app_state, "selected_signals", []) or [])
        if str(name)
    ]
    review_scope = selected_scope or list(review_map.keys())
    scope_statuses = [str(review_map.get(name, "pending")) for name in review_scope]
    auto_recording_review = ""
    if scope_statuses and all(status != "pending" for status in scope_statuses):
        session_key = app_state.active_recording
        recording_review_setter = getattr(app_state, "set_recording_review", None)
        if session_key and callable(recording_review_setter):
            approved = sum(1 for st in scope_statuses if st == "approved")
            rejected = sum(1 for st in scope_statuses if st == "rejected")
            total = len(scope_statuses)
            if rejected == total:
                auto_recording_review = "rejected"
                recording_review_setter(session_key, auto_recording_review)
            elif approved == total:
                auto_recording_review = "approved"
                recording_review_setter(session_key, auto_recording_review)
            else:
                # Mixed: some approved, some rejected
                auto_recording_review = "approved"
                recording_review_setter(session_key, auto_recording_review)

    diag.event("review.signal_set", {
        "recording_id": str(getattr(app_state, "active_recording", "") or ""),
        "signal": signal_name,
        "status": status,
        "source": "workflow_actions.set_signal_review",
        "selected_scope": review_scope,
        "auto_recording_review": auto_recording_review or None,
    })

    return True


def set_segment_signal_review(
    app_state: Any,
    segment_id: str,
    signal_name: str,
    status: str,
    *,
    recording_id: str | None = None,
    reason: str = "",
) -> bool:
    """Set review status for one signal inside one analysis segment."""

    segment_id = str(segment_id or "").strip()
    signal_name = str(signal_name or "").strip()
    status = str(status or "").strip()
    if not segment_id or not signal_name:
        return False

    segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    known_segment_ids = {
        str(getattr(seg, "id", "") or "")
        for seg in segment_defs
        if str(getattr(seg, "id", "") or "")
    }
    if known_segment_ids and segment_id not in known_segment_ids:
        logger.warning(
            "set_segment_signal_review: segment '%s' not found in active analysis scope",
            segment_id,
        )
        return False

    session = getattr(app_state, "native_session_signals", None)
    if session is not None:
        known = set(getattr(session, "signals", {}).keys())
        raw = set((getattr(session, "raw_signals", None) or {}).keys())
        if signal_name not in known and signal_name not in raw:
            logger.warning(
                "set_segment_signal_review: signal '%s' not found in session",
                signal_name,
            )
            return False

    setter = getattr(app_state, "set_segment_signal_review", None)
    if not callable(setter):
        return False
    setter(
        recording_id or getattr(app_state, "active_recording", ""),
        segment_id,
        signal_name,
        status,
        reason=reason,
    )
    diag.event("review.segment_signal_set", {
        "recording_id": str(recording_id or getattr(app_state, "active_recording", "") or ""),
        "segment_id": segment_id,
        "signal": signal_name,
        "status": status,
        "reason": reason,
        "source": "workflow_actions.set_segment_signal_review",
    })
    return True


def set_user_exclusion_region(
    app_state: Any,
    start_sec: float,
    stop_sec: float,
    *,
    recording_id: str | None = None,
    reason: str = "",
    source: str = "manual",
) -> bool:
    """Add one cross-signal user exclusion region for analysis metrics."""

    try:
        start = float(start_sec)
        stop = float(stop_sec)
    except (TypeError, ValueError):
        return False
    if not np.isfinite(start) or not np.isfinite(stop) or stop <= start:
        return False

    session = getattr(app_state, "native_session_signals", None)
    if session is not None:
        signal_ranges = []
        for signal in getattr(session, "signals", {}).values():
            times = getattr(signal, "x_time_sec", None)
            if times is None or len(times) == 0:
                continue
            signal_ranges.append((float(times[0]), float(times[-1])))
        if signal_ranges:
            data_start = min(item[0] for item in signal_ranges)
            data_stop = max(item[1] for item in signal_ranges)
            if stop <= data_start or start >= data_stop:
                logger.warning(
                    "set_user_exclusion_region: region [%.3f, %.3f) is "
                    "outside the current recording range [%.3f, %.3f].",
                    start, stop, data_start, data_stop,
                )
                return False

    setter = getattr(app_state, "add_user_exclusion_region", None)
    if not callable(setter):
        return False
    setter(
        recording_id or getattr(app_state, "active_recording", ""),
        start,
        stop,
        reason=reason,
        source=source,
    )
    return True


def set_recording_review(
    app_state: Any,
    recording_id: str,
    status: str,
) -> bool:
    """Set review status for a recording.

    Returns ``True`` on success.
    """
    app_state.set_recording_review(recording_id, status)
    diag.event("review.recording_set", {
        "recording_id": str(recording_id or ""),
        "status": str(status or ""),
        "source": "workflow_actions.set_recording_review",
    })
    return True


# ── Export preview ──────────────────────────────────────────────────────


def build_export_preview(
    app_state: Any,
    study: Any,
) -> ExportPreviewResult:
    """Build an export readiness summary without triggering export.

    Checks signal inventory, Tier 1 readiness, and per-recording status.
    """
    if study is None:
        return ExportPreviewResult(
            success=False, error="No study loaded.",
        )

    # Gather signal names
    signal_names = list(app_state.all_study_signals) if app_state.all_study_signals else []
    if not signal_names and app_state.native_session_signals:
        signal_names = list(app_state.native_session_signals.signals.keys())

    # Check Tier 1 readiness
    from nova_services.tier1_export_metadata import build_tier1_study_export_readiness

    tier1_settings_report = None
    builder = getattr(app_state, "build_tier1_settings_report", None)
    if callable(builder):
        tier1_settings_report = builder()

    tier1_signal_inventory = None
    inv_getter = getattr(app_state, "get_all_recording_tier1_signal_inventory", None)
    if callable(inv_getter):
        try:
            tier1_signal_inventory = inv_getter()
        except Exception as exc:
            return ExportPreviewResult(
                success=False,
                error=(
                    "Tier 1 signal inventory could not be read: "
                    f"{exc}. Export readiness was blocked rather than "
                    "assuming provenance is current."
                ),
            )

    readiness = build_tier1_study_export_readiness(
        study=study,
        tier1_settings_report=tier1_settings_report,
        tier1_signal_inventory=tier1_signal_inventory,
    )
    tier1_ready = readiness.get("ready", False)

    # Count recording readiness using the same backend state that export writes
    # from. Review status alone is not enough: persisted segment/QC state can be
    # stale after upstream edits, and showing it as ready creates a dual reality
    # between AI/readiness surfaces and export computation.
    recordings_total = 0
    recordings_ready = 0
    analysis_state = getattr(study, "analysis_state", {}) or {}
    if not isinstance(analysis_state, dict):
        analysis_state = {}
    per_recording = analysis_state.get("per_recording", {})
    if not isinstance(per_recording, dict):
        per_recording = {}
    recording_review = getattr(app_state, "recording_review", {}) or {}
    if not isinstance(recording_review, dict) or not recording_review:
        recording_review = analysis_state.get("recording_review", {}) or {}
    if not isinstance(recording_review, dict):
        recording_review = {}
    context = getattr(app_state, "context", {}) or {}
    if not isinstance(context, dict):
        context = {}
    stale_segments = {
        str(item)
        for item in context.get("stale_segment_recordings", [])
        if str(item)
    }
    stale_qc = {
        str(item)
        for item in context.get("stale_qc_recordings", [])
        if str(item)
    }
    for rec in _iter_real_study_recordings(study):
        recordings_total += 1
        recording_id = str(getattr(rec, "id", "") or "")
        rec_state = per_recording.get(recording_id, {})
        if not isinstance(rec_state, dict):
            rec_state = {}
        status = recording_review.get(recording_id, "pending")
        if (
            status == "approved"
            and bool(rec_state.get("segment_results"))
            and bool(rec_state.get("qc_results"))
            and recording_id not in stale_segments
            and recording_id not in stale_qc
        ):
            recordings_ready += 1

    # Export parameters
    export_params = getattr(app_state, "export_signal_parameters", None)

    return ExportPreviewResult(
        success=True,
        signal_names=signal_names,
        export_parameters=export_params,
        tier1_ready=tier1_ready,
        recordings_ready=recordings_ready,
        recordings_total=recordings_total,
    )


# ── Phase 3: Autonomous Ingest Actions ────────────────────────────────


@dataclass
class ScanFolderResult:
    """Result of scanning a folder for data files."""

    success: bool
    error: str | None = None
    folder_path: str = ""
    discoveries: list[Any] = field(default_factory=list)
    summary: dict = field(default_factory=dict)


@dataclass
class CreateStudyResult:
    """Result of creating a study from scan results."""

    success: bool
    error: str | None = None
    study_path: str = ""
    recording_ids: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class GroupingProposal:
    """A proposed participant/session grouping of discovered recordings."""

    groups: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    ambiguous: bool = False
    alternatives: list[dict] = field(default_factory=list)


@dataclass
class ChannelMappingResult:
    """Result of auto-mapping channels for an imported recording."""

    success: bool
    error: str | None = None
    mapping: dict = field(default_factory=dict)
    unmapped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ImportConfigResult:
    """Result of validating import configuration for a recording."""

    success: bool
    error: str | None = None
    valid: bool = False
    missing_fields: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class FileSnippetResult:
    """Result of building a file recognition package for LLM classification."""

    success: bool
    error: str | None = None
    package: dict = field(default_factory=dict)


def scan_folder(folder_path: str) -> ScanFolderResult:
    """Scan a folder for data recordings.

    Wraps ``scan_data_folder()`` and returns a structured result with
    a summary suitable for the autonomy planner.

    Parameters
    ----------
    folder_path : str
        Absolute path to the folder to scan.

    Returns
    -------
    ScanFolderResult
    """
    import os

    if not folder_path or not os.path.isdir(folder_path):
        return ScanFolderResult(
            success=False,
            error=f"Folder does not exist: {folder_path}",
        )

    from nova_services.study_service import scan_data_folder

    try:
        discoveries = scan_data_folder(folder_path)
    except Exception as exc:
        logger.error("scan_data_folder failed: %s", exc, exc_info=True)
        return ScanFolderResult(
            success=False,
            error=f"Scan failed: {exc}",
        )

    if not discoveries:
        return ScanFolderResult(
            success=False,
            error="No data files found in the folder.",
            folder_path=folder_path,
        )

    # Build summary for the planner (no raw arrays, just metadata)
    by_format: dict[str, int] = {}
    by_type: dict[str, int] = {}
    low_confidence_count = 0
    for d in discoveries:
        by_format[d.format] = by_format.get(d.format, 0) + 1
        by_type[d.type] = by_type.get(d.type, 0) + 1
        if d.confidence < 0.5:
            low_confidence_count += 1

    summary = {
        "total_recordings": len(discoveries),
        "by_format": by_format,
        "by_type": by_type,
        "low_confidence_count": low_confidence_count,
        "recordings": [
            {
                "index": i,
                "participant_id": d.suggested_participant_id,
                "session_label": d.suggested_session_label,
                "type": d.type,
                "format": d.format,
                "file_count": len(d.source_paths),
                "filenames": [
                    os.path.basename(p) for p in d.source_paths[:5]
                ],
                "confidence": round(d.confidence, 2),
            }
            for i, d in enumerate(discoveries)
        ],
    }

    return ScanFolderResult(
        success=True,
        folder_path=folder_path,
        discoveries=discoveries,
        summary=summary,
    )


def create_study_from_scan(
    study_name: str,
    study_path: str,
    scan_result: ScanFolderResult,
    *,
    selected_indices: list[int] | None = None,
    labels: dict[int, dict] | None = None,
) -> CreateStudyResult:
    """Create a new study from scan results.

    Parameters
    ----------
    study_name : str
        Name for the new study.
    study_path : str
        Path where the ``.nova-study`` file will be saved.
    scan_result : ScanFolderResult
        Result from ``scan_folder()``.
    selected_indices : list[int] | None
        Indices of discoveries to include.  None = include all.
    labels : dict[int, dict] | None
        Override labels per discovery index.
        Each dict: ``{"participant_id": str, "session_label": str}``.

    Returns
    -------
    CreateStudyResult
    """
    if not scan_result.success or not scan_result.discoveries:
        return CreateStudyResult(
            success=False,
            error="No valid scan results to create study from.",
        )

    from datetime import datetime, timezone
    from nova_services.study_service import add_recording, save_study
    from nova_services.study_model import Recording, StudyFile, generate_recording_id

    study = StudyFile(study_name=study_name, study_path=study_path,
                      created_at=datetime.now(timezone.utc).isoformat())

    discoveries = scan_result.discoveries
    indices = selected_indices if selected_indices is not None else list(range(len(discoveries)))
    recording_ids: list[str] = []
    warnings: list[str] = []

    # Prepare all recordings first — if any fails, none are added (atomic batch).
    recordings_to_add: list[tuple[str, str, Recording]] = []
    for idx in indices:
        if idx < 0 or idx >= len(discoveries):
            warnings.append(f"Index {idx} out of range, skipped.")
            continue

        d = discoveries[idx]

        # Resolve labels
        if labels and idx in labels:
            pid = labels[idx].get("participant_id", d.suggested_participant_id)
            slabel = labels[idx].get("session_label", d.suggested_session_label)
        else:
            pid = d.suggested_participant_id
            slabel = d.suggested_session_label

        if not pid:
            pid = f"unknown_{idx}"
            warnings.append(f"Recording {idx}: no participant ID, using '{pid}'.")
        if not slabel:
            slabel = "ses01"

        rec_id = generate_recording_id(study)
        recording = Recording(
            id=rec_id,
            type=d.type,
            format=d.format,
            source_paths=list(d.source_paths),
        )
        recordings_to_add.append((pid, slabel, recording))
        recording_ids.append(rec_id)

    # All prepared successfully — now add atomically
    for pid, slabel, recording in recordings_to_add:
        add_recording(study, pid, slabel, recording)

    try:
        save_study(study, require_new_file=True)
    except Exception as exc:
        return CreateStudyResult(
            success=False,
            error=f"Failed to save study: {exc}",
        )

    return CreateStudyResult(
        success=True,
        study_path=study.study_path,
        recording_ids=recording_ids,
        warnings=warnings,
    )


def propose_participant_session_structure(
    scan_result: ScanFolderResult,
) -> GroupingProposal:
    """Propose participant/session grouping from scan results.

    Uses filename patterns, timestamp clusters, and folder structure to
    auto-group recordings.  Escalates when multiple plausible groupings
    exist.

    Parameters
    ----------
    scan_result : ScanFolderResult
        Result from ``scan_folder()``.

    Returns
    -------
    GroupingProposal
    """
    import os
    from collections import defaultdict

    if not scan_result.success or not scan_result.discoveries:
        return GroupingProposal(confidence=0.0, ambiguous=True)

    discoveries = scan_result.discoveries

    # Strategy 1: Group by suggested participant ID
    by_pid: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(discoveries):
        by_pid[d.suggested_participant_id].append(i)

    # Strategy 2: Group by parent folder
    by_folder: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(discoveries):
        if d.source_paths:
            folder = os.path.dirname(d.source_paths[0])
            rel = os.path.relpath(folder, scan_result.folder_path)
            by_folder[rel].append(i)

    # Determine which grouping is more natural
    pid_group_count = len(by_pid)
    folder_group_count = len(by_folder)

    # Check if filename-based and folder-based groupings agree
    groupings_agree = (pid_group_count == folder_group_count)

    # Compute average confidence
    avg_confidence = (
        sum(d.confidence for d in discoveries) / len(discoveries)
        if discoveries else 0.0
    )

    # Build groups from the best strategy
    groups = []
    for pid, indices in sorted(by_pid.items()):
        sessions: dict[str, list[int]] = defaultdict(list)
        for idx in indices:
            slabel = discoveries[idx].suggested_session_label
            sessions[slabel].append(idx)

        for slabel, rec_indices in sorted(sessions.items()):
            groups.append({
                "participant_id": pid,
                "session_label": slabel,
                "recording_indices": rec_indices,
                "recording_count": len(rec_indices),
                "formats": list({discoveries[i].format for i in rec_indices}),
            })

    # Build alternative grouping (by folder) only if it differs
    alternatives = []
    if not groupings_agree and folder_group_count > 1:
        for folder, indices in sorted(by_folder.items()):
            alternatives.append({
                "folder": folder,
                "recording_indices": indices,
                "recording_count": len(indices),
            })

    # Determine ambiguity
    ambiguous = (
        not groupings_agree
        and folder_group_count > 1
        and pid_group_count > 1
        and avg_confidence < 0.7
    )

    # Overall confidence
    if ambiguous:
        confidence = min(avg_confidence, 0.4)
    elif avg_confidence >= 0.7 and groupings_agree:
        confidence = avg_confidence
    else:
        confidence = max(0.3, avg_confidence * 0.7)

    return GroupingProposal(
        groups=groups,
        confidence=round(confidence, 2),
        ambiguous=ambiguous,
        alternatives=alternatives,
    )


def assign_labels(
    scan_result: ScanFolderResult,
    assignments: list[dict],
) -> ScanFolderResult:
    """Apply participant/session label overrides to scan discoveries.

    Parameters
    ----------
    scan_result : ScanFolderResult
        Result from ``scan_folder()``.
    assignments : list[dict]
        Each dict has ``"index"``, ``"participant_id"``, ``"session_label"``.

    Returns
    -------
    ScanFolderResult
        Updated result with overridden labels in summary.
    """
    import os

    if not scan_result.success or not scan_result.discoveries:
        return scan_result

    for a in assignments:
        idx = a.get("index")
        if idx is None or idx < 0 or idx >= len(scan_result.discoveries):
            continue
        d = scan_result.discoveries[idx]
        if "participant_id" in a:
            d.suggested_participant_id = a["participant_id"]
            d.confidence = max(d.confidence, 0.95)
        if "session_label" in a:
            d.suggested_session_label = a["session_label"]

    # Rebuild summary
    by_format: dict[str, int] = {}
    by_type: dict[str, int] = {}
    low_confidence_count = 0
    for d in scan_result.discoveries:
        by_format[d.format] = by_format.get(d.format, 0) + 1
        by_type[d.type] = by_type.get(d.type, 0) + 1
        if d.confidence < 0.5:
            low_confidence_count += 1

    scan_result.summary = {
        "total_recordings": len(scan_result.discoveries),
        "by_format": by_format,
        "by_type": by_type,
        "low_confidence_count": low_confidence_count,
        "recordings": [
            {
                "index": i,
                "participant_id": d.suggested_participant_id,
                "session_label": d.suggested_session_label,
                "type": d.type,
                "format": d.format,
                "file_count": len(d.source_paths),
                "filenames": [
                    os.path.basename(p) for p in d.source_paths[:5]
                ],
                "confidence": round(d.confidence, 2),
            }
            for i, d in enumerate(scan_result.discoveries)
        ],
    }

    return scan_result


def auto_map_channels(
    file_path: str,
    file_format: str,
) -> ChannelMappingResult:
    """Auto-map channels for an imported recording file.

    Uses the signal registry and parser heuristics to suggest channel
    category assignments.

    Parameters
    ----------
    file_path : str
        Path to the data file.
    file_format : str
        Format identifier (``"labchart_mat"``, ``"edf"``, ``"adicht"``,
        ``"generic_text"``).

    Returns
    -------
    ChannelMappingResult
    """
    import os

    if not os.path.isfile(file_path):
        return ChannelMappingResult(
            success=False,
            error=f"File not found: {file_path}",
        )

    # Parse the file to get channel names
    try:
        recording = _parse_file_for_channels(file_path, file_format)
    except Exception as exc:
        return ChannelMappingResult(
            success=False,
            error=f"Failed to parse file: {exc}",
        )

    if recording is None:
        if file_format == "generic_text":
            return ChannelMappingResult(
                success=False,
                error=(
                    "Generic text files require parse configuration before "
                    "channel mapping. Call validate_import_config first."
                ),
            )
        return ChannelMappingResult(
            success=False,
            error=f"Unsupported format: {file_format}",
        )

    # Auto-suggest category for each channel through the same shared mapper
    # used by the user-facing import dialog and headless loader.
    from nova_research.auto_mapping import (
        is_marker_channel,
        suggest_category,
        suggest_unit,
    )
    from nova_services.import_profile import import_channel_names

    mapping = {}
    unmapped = []
    warnings = []

    channels = getattr(recording, "channels", [])
    if not channels:
        channels = getattr(recording, "channel_names", [])

    names = [ch.name if hasattr(ch, "name") else str(ch) for ch in channels]
    for ch, ch_name, identity in zip(channels, names, import_channel_names(names)):
        unit_hint = getattr(ch, "unit", "") or ""
        if is_marker_channel(ch_name):
            continue
        suggested = suggest_category(ch_name)
        if suggested is not None:
            mapping[identity.mapping_key] = {
                "category": suggested.name,
                "unit": suggest_unit(ch_name, unit_hint),
                "import": True,
            }
        else:
            unmapped.append(ch_name)

    return ChannelMappingResult(
        success=True,
        mapping=mapping,
        unmapped=unmapped,
        warnings=warnings,
    )


def _check_magic_bytes(file_path: str, file_format: str) -> None:
    """Warn if magic bytes don't match the declared file format."""
    try:
        with open(file_path, "rb") as fh:
            header = fh.read(8)
    except OSError:
        return
    if file_format == "edf" and len(header) >= 1:
        if header[0:1] != b"0":
            logger.warning(
                "File '%s' declared as EDF but first byte is 0x%02X, "
                "not 0x30 ('0'). The file may be corrupted or mislabelled.",
                file_path, header[0],
            )
    elif file_format == "labchart_mat" and len(header) >= 6:
        if b"MATLAB" not in header[:6]:
            logger.warning(
                "File '%s' declared as MAT but header does not contain "
                "'MATLAB'. The file may be corrupted or mislabelled.",
                file_path,
            )


def _parse_file_for_channels(file_path: str, file_format: str):
    """Parse a file and return a ParsedRecording for channel inspection."""
    _check_magic_bytes(file_path, file_format)
    if file_format == "labchart_mat":
        from nova_research.parsers_mat import parse_mat
        return parse_mat(file_path)
    elif file_format == "edf":
        from nova_research.parsers_edf import parse_edf
        return parse_edf(file_path)
    elif file_format == "adicht":
        from nova_research.parsers_adicht import parse_adicht
        return parse_adicht(file_path)
    elif file_format == "generic_text":
        # For generic text, we need parse settings — return None to
        # signal that validate_import_config should be called first.
        return None
    return None


def _guess_category_from_name(channel_name: str) -> str | None:
    """Keyword-based heuristic for channel category.

    Delegates to ``nova_research.auto_mapping`` so workflow/headless imports
    and the user-facing import dialog share one classification truth.
    """
    from nova_research.auto_mapping import suggest_category

    category = suggest_category(channel_name)
    return category.name if category is not None else None


def validate_import_config(
    file_path: str,
    file_format: str,
    *,
    parse_config: dict | None = None,
) -> ImportConfigResult:
    """Validate import configuration for a recording file.

    For generic text files, checks that required parse settings
    (delimiter, header row, time column, sampling rate) are present.
    For binary formats, checks file readability.

    Parameters
    ----------
    file_path : str
        Path to the data file.
    file_format : str
        Format identifier.
    parse_config : dict | None
        Parse settings for generic text files.

    Returns
    -------
    ImportConfigResult
    """
    import os

    if not os.path.isfile(file_path):
        return ImportConfigResult(
            success=False,
            error=f"File not found: {file_path}",
        )

    warnings: list[str] = []
    missing_fields: list[str] = []

    if file_format == "generic_text":
        if parse_config is None:
            return ImportConfigResult(
                success=True,
                valid=False,
                missing_fields=[
                    "delimiter", "header_row", "data_start_row",
                    "time_column", "sampling_rate",
                ],
                warnings=["Generic text files require parse configuration."],
            )

        required = ["delimiter", "header_row", "data_start_row"]
        for field_name in required:
            if field_name not in parse_config or parse_config[field_name] in (None, ""):
                missing_fields.append(field_name)

        # Must have either time_column or sampling_rate
        has_time_col = bool(parse_config.get("time_column"))
        has_sr = bool(parse_config.get("sampling_rate"))
        if not has_time_col and not has_sr:
            missing_fields.append("time_column or sampling_rate")

        if missing_fields:
            return ImportConfigResult(
                success=True,
                valid=False,
                missing_fields=missing_fields,
                warnings=warnings,
            )

        return ImportConfigResult(
            success=True,
            valid=True,
            missing_fields=[],
            warnings=warnings,
        )

    # Binary formats — just check readability
    if file_format in ("labchart_mat", "edf", "adicht"):
        try:
            with open(file_path, "rb") as f:
                f.read(64)  # Read header bytes to confirm access
        except Exception as exc:
            return ImportConfigResult(
                success=False,
                error=f"Cannot read file: {exc}",
            )
        return ImportConfigResult(
            success=True,
            valid=True,
            warnings=warnings,
        )

    # NOVA CSV bundles — always valid (parsed by scan_data_folder)
    if file_format == "finapres_csv":
        return ImportConfigResult(
            success=True,
            valid=True,
            warnings=warnings,
        )

    return ImportConfigResult(
        success=True,
        valid=False,
        warnings=[f"Unknown format: {file_format}"],
    )


@dataclass
class LoadSegmentsResult:
    """Result of loading segment definitions from a JSON file."""

    success: bool
    error: str | None = None
    segment_count: int = 0
    session_count: int = 0
    warnings: list[str] = field(default_factory=list)


def load_segments_json(
    app_state: Any,
    file_path: str,
    *,
    allowed_roots: list[str] | None = None,
) -> LoadSegmentsResult:
    """Load segment definitions from a JSON file headlessly.

    Parses the JSON segment file using the spec-compliant pipeline
    (supports start/stop/duration, bins, session resolution) and
    applies the resulting segment definitions to app_state.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    file_path : str
        Path to the JSON segment definitions file.
    allowed_roots : list[str] | None
        If provided, the file must be within one of these directories.

    Returns
    -------
    LoadSegmentsResult
    """
    import json
    import os

    # Path confinement check
    if allowed_roots is not None:
        err = _validate_read_path(file_path, allowed_roots=allowed_roots)
        if err:
            return LoadSegmentsResult(success=False, error=err)

    if not file_path or not os.path.isfile(file_path):
        return LoadSegmentsResult(
            success=False, error=f"File not found: {file_path}",
        )

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        return LoadSegmentsResult(
            success=False, error=f"Failed to read segment file: {exc}",
        )

    if not isinstance(data, list):
        return LoadSegmentsResult(
            success=False, error="Expected a JSON array of segment entries.",
        )

    if not data:
        return LoadSegmentsResult(
            success=False, error="The file contains no segment entries.",
        )

    from nova_services.segments import import_json_segments

    # Build available sessions for resolution
    session = getattr(app_state, "native_session_signals", None)
    available: dict[str, str] | None = None

    # If a session is loaded, use its key for resolution
    active_key = getattr(app_state, "active_recording", None)
    if active_key and session is not None:
        metadata = getattr(session, "metadata", {}) or {}
        session_key = metadata.get("session_key", active_key)
        available = {session_key: active_key, active_key: active_key}

    store, diagnostics = import_json_segments(data, available_sessions=available)

    if not store:
        return LoadSegmentsResult(
            success=False,
            error="No segments could be resolved from the file.",
            warnings=diagnostics.get("warnings", []),
        )

    # Apply segments to app_state
    # Collect all segments for the current session, or all sessions
    matched: list = []
    for session_segs in store.values():
        matched.extend(session_segs)

    if not matched:
        return LoadSegmentsResult(
            success=False,
            error="Segments resolved but none matched the current session.",
            warnings=diagnostics.get("warnings", []),
        )

    # Set segment definitions on app_state
    # If the app_state supports the structured segment store, use it
    set_store = getattr(app_state, "_set_segment_store", None)
    if callable(set_store) and len(store) > 1:
        set_store(store, sync_current=True)
    else:
        app_state.segment_defs = matched

    warn_msgs = diagnostics.get("warnings", [])

    return LoadSegmentsResult(
        success=True,
        segment_count=len(matched),
        session_count=len(store),
        warnings=warn_msgs[:10] if warn_msgs else [],
    )


def build_file_recognition_package(
    file_path: str,
    *,
    max_lines: int = 50,
    max_chars: int = 5000,
    allowed_roots: list[str] | None = None,
) -> FileSnippetResult:
    """Build a compact recognition package for LLM-assisted classification.

    Follows the blueprint's registry-first, parser-second, LLM-third
    approach.  Only sends metadata and bounded snippets — never raw
    signal arrays or binary data.

    Parameters
    ----------
    file_path : str
        Path to the data file.
    max_lines : int
        Maximum number of lines to include in the snippet (default 50).
    max_chars : int
        Hard character cap for the snippet (default 5000).
    allowed_roots : list[str] | None
        If provided, the file must be within one of these directories.

    Returns
    -------
    FileSnippetResult
    """
    import os

    # Path confinement check
    if allowed_roots is not None:
        err = _validate_read_path(file_path, allowed_roots=allowed_roots)
        if err:
            return FileSnippetResult(success=False, error=err)

    if not os.path.isfile(file_path):
        return FileSnippetResult(
            success=False,
            error=f"File not found: {file_path}",
        )

    basename = os.path.basename(file_path)
    ext = os.path.splitext(basename)[1].lower()
    file_size = os.path.getsize(file_path)

    package: dict = {
        "basename": basename,
        "extension": ext,
        "file_size_bytes": file_size,
    }

    # Binary formats: send parser metadata only, not raw bytes
    if ext in (".mat", ".edf", ".bdf", ".adicht"):
        package["binary_format"] = True
        package["snippet"] = None
        try:
            if ext == ".mat":
                from nova_research.parsers_mat import parse_mat
                rec = parse_mat(file_path)
                package["parser_metadata"] = _extract_parsed_metadata(rec)
            elif ext in (".edf", ".bdf"):
                from nova_research.parsers_edf import parse_edf
                rec = parse_edf(file_path)
                package["parser_metadata"] = _extract_parsed_metadata(rec)
            elif ext == ".adicht":
                from nova_research.parsers_adicht import parse_adicht
                rec = parse_adicht(file_path)
                package["parser_metadata"] = _extract_parsed_metadata(rec)
        except Exception as exc:
            logger.warning("Parser failed for %s: %s", basename, exc)
            package["parser_error"] = str(exc)

        # Local recognition
        from nova_research.parsers import detect_file_type
        try:
            detected = detect_file_type(basename)
            package["local_detected_type"] = detected
        except Exception as exc:
            logger.warning("File type detection failed for %s: %s", basename, exc)
            package["local_detected_type"] = "unknown"

        return FileSnippetResult(success=True, package=package)

    # Text-based formats: read bounded snippet
    package["binary_format"] = False
    snippet_lines: list[str] = []
    char_count = 0
    encoding = "utf-8"

    try:
        # Try common encodings
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                with open(file_path, "r", encoding=enc) as f:
                    for line_num, line in enumerate(f):
                        if line_num >= max_lines:
                            break
                        # Sanitize: trim absolute paths, drop repeated numeric rows
                        sanitized = _sanitize_snippet_line(line.rstrip("\n\r"))
                        char_count += len(sanitized) + 1
                        if char_count > max_chars:
                            break
                        snippet_lines.append(sanitized)
                encoding = enc
                break
            except UnicodeDecodeError:
                continue
    except Exception as exc:
        return FileSnippetResult(
            success=False,
            error=f"Failed to read file: {exc}",
        )

    package["encoding"] = encoding
    package["snippet"] = "\n".join(snippet_lines)
    package["snippet_lines"] = len(snippet_lines)

    # Detect delimiter, header patterns
    if snippet_lines:
        first_line = snippet_lines[0]
        package["candidate_delimiters"] = _detect_delimiters(snippet_lines[:5])
        package["has_header_row"] = _looks_like_header(first_line)

    # Local recognition
    from nova_research.parsers import detect_file_type
    try:
        detected = detect_file_type(basename)
        package["local_detected_type"] = detected
    except Exception as exc:
        logger.warning("File type detection failed for %s: %s", basename, exc)
        package["local_detected_type"] = "unknown"

    # Local confidence
    if package.get("local_detected_type", "unknown") != "unknown":
        package["local_confidence"] = "high"
    elif package.get("has_header_row"):
        package["local_confidence"] = "moderate"
    else:
        package["local_confidence"] = "low"

    return FileSnippetResult(success=True, package=package)


def _extract_parsed_metadata(recording) -> dict:
    """Extract metadata from a ParsedRecording without raw arrays."""
    meta: dict = {}
    channels = getattr(recording, "channels", [])
    if channels:
        meta["channel_count"] = len(channels)
        meta["channel_names"] = [
            (ch.name if hasattr(ch, "name") else str(ch))
            for ch in channels[:20]
        ]
        meta["channel_units"] = [
            (ch.unit if hasattr(ch, "unit") else "")
            for ch in channels[:20]
        ]
    sr = getattr(recording, "sampling_rate", None)
    if sr is not None:
        meta["sampling_rate_hz"] = sr
    duration = getattr(recording, "duration_sec", None)
    if duration is not None:
        meta["duration_sec"] = duration
    markers = getattr(recording, "markers", None)
    if markers is not None:
        meta["marker_count"] = len(markers) if hasattr(markers, "__len__") else 0
    warnings = getattr(recording, "import_warnings", None)
    if warnings:
        meta["parser_warnings"] = list(warnings)[:10]
    return meta


def _validate_read_path(
    file_path: str,
    *,
    allowed_roots: list[str] | None = None,
) -> str | None:
    """Validate a file read path for confinement.

    Returns an error message if the path escapes the allowed roots,
    or None if the path is safe.

    Parameters
    ----------
    file_path : str
        Absolute path to validate.
    allowed_roots : list[str] | None
        Directories the path must be within.  None = allow any path.
    """
    import os

    if not file_path:
        return "Empty path."
    if "\x00" in file_path:
        return "Path contains null bytes."
    resolved = os.path.normcase(os.path.realpath(file_path))
    if ".." in os.path.normpath(file_path).split(os.sep):
        return f"Path contains '..' traversal: {file_path}"
    if allowed_roots:
        for root in allowed_roots:
            root_resolved = os.path.normcase(os.path.realpath(root))
            if (
                resolved.startswith(root_resolved + os.sep)
                or resolved == root_resolved
            ):
                return None
        return (
            f"Path '{file_path}' is outside the allowed directories. "
            f"Allowed: {allowed_roots}"
        )
    return None


def _get_confinement_roots(
    app_state,
    study=None,
    main_window=None,
) -> list[str] | None:
    """Collect allowed read roots from app_state / study / window context.

    Returns the scanned folder and/or study directory, or None if
    no confinement context is available.
    """
    import os

    roots: list[str] = []
    # Scanned folder from ingest
    scan_result = getattr(app_state, "_ingest_scan_result", None)
    if scan_result is not None:
        folder = getattr(scan_result, "folder_path", None)
        if folder and os.path.isdir(folder):
            roots.append(folder)
    # Study directory — try study object first, then main_window
    study_path = None
    if study is not None:
        study_path = getattr(study, "study_path", None)
    if not study_path and main_window is not None:
        study_path = getattr(main_window, "_study_path", None)
    if study_path:
        study_dir = os.path.dirname(study_path)
        if study_dir and os.path.isdir(study_dir):
            roots.append(study_dir)
    # Ingest folder path (set during autonomy ingest runs)
    ingest_folder = getattr(app_state, "_ingest_folder_path", None)
    if ingest_folder and os.path.isdir(ingest_folder):
        if ingest_folder not in roots:
            roots.append(ingest_folder)
    # Eval output directory (set during evaluation scenario generation)
    eval_output_dir = getattr(app_state, "_eval_output_dir", None)
    if eval_output_dir and os.path.isdir(eval_output_dir):
        if eval_output_dir not in roots:
            roots.append(eval_output_dir)
    return roots if roots else None


def _sanitize_snippet_line(line: str) -> str:
    """Sanitize a snippet line: trim paths and redact PII patterns."""
    import re
    # Trim absolute paths (Windows or Unix)
    line = re.sub(r"[A-Za-z]:\\[^\s,;\"']+", "<PATH>", line)
    line = re.sub(r"/(?:home|Users|tmp|var)[^\s,;\"']+", "<PATH>", line)
    # Email addresses
    line = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "<EMAIL>",
        line,
    )
    # Dates of birth / date-like patterns (DD/MM/YYYY, MM-DD-YYYY, YYYY-MM-DD)
    line = re.sub(
        r"\b\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}\b",
        "<DATE>",
        line,
    )
    line = re.sub(
        r"\b\d{4}[/\-]\d{1,2}[/\-]\d{1,2}\b",
        "<DATE>",
        line,
    )
    # Phone numbers (various formats)
    line = re.sub(
        r"\b(?:\+?\d{1,3}[\s\-]?)?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}\b",
        "<PHONE>",
        line,
    )
    # Social security / national ID patterns (NNN-NN-NNNN)
    line = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "<ID>", line)
    # Truncate very long lines
    if len(line) > 500:
        line = line[:500] + "..."
    return line


def _detect_delimiters(lines: list[str]) -> list[str]:
    """Guess candidate delimiters from the first few lines."""
    candidates = []
    for delim, name in [("\t", "tab"), (",", "comma"), (";", "semicolon"), ("|", "pipe")]:
        counts = [line.count(delim) for line in lines if line.strip()]
        if counts and min(counts) > 0 and max(counts) == min(counts):
            candidates.append(name)
    return candidates


def _looks_like_header(line: str) -> bool:
    """Heuristic: does the first line look like a header row?"""
    # If the line contains mostly non-numeric tokens, it's likely a header
    tokens = line.replace(",", "\t").replace(";", "\t").replace("|", "\t").split("\t")
    if not tokens:
        return False
    non_numeric = sum(1 for t in tokens if t.strip() and not _is_numeric(t.strip()))
    return non_numeric > len(tokens) * 0.5


def _validate_write_path(path: str) -> str | None:
    """Validate a file write path for safety.

    Returns an error message if the path is unsafe, or None if it is safe.
    Rejects paths containing '..' traversal, null bytes, and paths that
    resolve to system directories.
    """
    import os

    if not path:
        return "Empty path."
    if "\x00" in path:
        return "Path contains null bytes."
    # Reject explicit traversal in the path as given (normpath would
    # collapse interior '..' segments before they could be detected).
    if ".." in path.replace("\\", "/").split("/"):
        return f"Path contains '..' traversal: {path}"
    resolved = os.path.realpath(path)
    # Block system directories
    system_dirs = []
    if os.name == "nt":
        for var in ("SYSTEMROOT", "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA"):
            val = os.environ.get(var)
            if val:
                system_dirs.append(val)
    else:
        system_dirs = ["/bin", "/sbin", "/usr", "/etc", "/var", "/boot"]
    for sdir in system_dirs:
        if resolved.startswith(os.path.realpath(sdir)):
            return f"Path resolves to a system directory: {resolved}"
    if os.name == "nt" and len(str(resolved)) > 259:
        logger.warning("Path exceeds Windows MAX_PATH limit (%d chars): %s", len(str(resolved)), resolved)
    return None


def _round_float(value: Any, decimals: int = 6) -> Any:
    """Round float values to a fixed number of decimal places.

    Prevents raw Python float representation (e.g., 120.00000000000001)
    from appearing in exports.  NaN values are converted to empty string.
    Non-float values are returned unchanged.
    """
    if isinstance(value, float):
        import math
        if math.isnan(value) or math.isinf(value):
            return ""
        return round(value, decimals)
    return value


def _csv_safe(value: Any) -> Any:
    """Sanitize a cell value against CSV formula injection.

    Matches the canonical implementation in ``export_service._csv_safe``:
    prefixes that spreadsheet applications may interpret as formulas or
    special characters are escaped with a leading single quote.
    """
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


# ── Phase 4: Export Preview and Controlled Export ──────────────────────


@dataclass
class ExportGateResult:
    """Result of checking export readiness gates."""

    success: bool
    error: str | None = None
    blocked: bool = False
    blocking_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    recordings_ready: int = 0
    recordings_total: int = 0
    tier1_ready: bool = False
    unapproved_recordings: list[str] = field(default_factory=list)
    missing_segments: list[str] = field(default_factory=list)


@dataclass
class SessionExportPreviewResult:
    """Result of building a session export preview."""

    success: bool
    error: str | None = None
    signal_count: int = 0
    segment_count: int = 0
    row_count: int = 0
    column_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    gate_blocked: bool = False
    gate_errors: list[str] = field(default_factory=list)


@dataclass
class StudyExportPreviewResult:
    """Result of building a study export preview."""

    success: bool
    error: str | None = None
    row_count: int = 0
    participant_count: int = 0
    recording_count: int = 0
    column_names: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    tier1_ready: bool = False
    gate_blocked: bool = False
    gate_errors: list[str] = field(default_factory=list)


@dataclass
class ExportResult:
    """Result of writing export files."""

    success: bool
    error: str | None = None
    paths: list[str] = field(default_factory=list)
    manifest_path: str = ""
    row_count: int = 0
    data_hash: str = ""
    warnings: list[str] = field(default_factory=list)
    issues: list[dict] = field(default_factory=list)
    format_outcomes: list[dict] = field(default_factory=list)


@dataclass
class ExportSummaryResult:
    """Result of inspecting export artifacts."""

    success: bool
    error: str | None = None
    summary: dict = field(default_factory=dict)


def _active_recording_id_for_export(app_state: Any) -> str:
    """Return the active recording id when the app state exposes one."""
    active = getattr(app_state, "active_recording", "")
    if isinstance(active, str) and active.strip():
        return active.strip()

    context = getattr(app_state, "context", {}) or {}
    if isinstance(context, dict):
        identity = context.get("session_identity", {}) or {}
        if isinstance(identity, dict):
            for key in ("recording_id", "session_key"):
                value = identity.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return ""


def _session_export_identity(
    app_state: Any,
    study: Any,
    session: Any,
) -> dict[str, Any]:
    """Return a complete, study-backed identity for a session export.

    Import metadata remains the primary source because it can contain
    demographics and acquisition fields not represented by the study tree.
    Participant/session/recording identity, however, is completed from the
    authoritative study structure when the UI context is partial.
    """
    context = getattr(app_state, "context", {}) or {}
    raw_identity = (
        context.get("session_identity", {})
        if isinstance(context, dict)
        else {}
    )
    identity = dict(raw_identity) if isinstance(raw_identity, dict) else {}

    recording_id = str(
        identity.get("recording_id")
        or getattr(app_state, "active_recording", "")
        or getattr(session, "session_key", "")
        or ""
    ).strip()
    if recording_id:
        identity.setdefault("recording_id", recording_id)
        study_id = getattr(study, "study_id", None)
        if isinstance(study_id, str) and study_id:
            identity["study_id"] = study_id

    participants = getattr(study, "participants", {}) or {}
    if recording_id and isinstance(participants, dict):
        matches: list[tuple[str, str, Any]] = []
        for participant_id, participant in participants.items():
            sessions = getattr(participant, "sessions", {}) or {}
            for session_label, study_session in sessions.items():
                if any(
                    str(getattr(recording, "id", "") or "") == recording_id
                    for recording in (
                        getattr(study_session, "recordings", []) or []
                    )
                ):
                    matches.append(
                        (str(participant_id), str(session_label), participant)
                    )
        if len(matches) > 1:
            raise ValueError(
                f"Recording id {recording_id!r} is not unique in the study; "
                "session export identity is ambiguous."
            )
        if matches:
            participant_id, session_label, participant = matches[0]
            existing_participant = str(
                identity.get("participant_id")
                or identity.get("participant")
                or ""
            ).strip()
            existing_session = str(
                identity.get("session")
                or identity.get("session_label")
                or ""
            ).strip()
            if existing_participant and existing_participant != participant_id:
                raise ValueError(
                    "Session identity participant does not match the study "
                    f"location for recording {recording_id!r}."
                )
            if existing_session and existing_session != session_label:
                raise ValueError(
                    "Session identity label does not match the study location "
                    f"for recording {recording_id!r}."
                )
            identity["participant_id"] = participant_id
            identity.setdefault("participant", participant_id)
            identity["session"] = session_label
            identity.setdefault("session_label", session_label)
            demographics = getattr(participant, "demographics", {}) or {}
            if isinstance(demographics, dict):
                for key, value in demographics.items():
                    identity.setdefault(str(key), value)

    participant_id = str(
        identity.get("participant_id") or identity.get("participant") or ""
    ).strip()
    session_label = str(
        identity.get("session") or identity.get("session_label") or ""
    ).strip()
    if participant_id:
        identity["participant_id"] = participant_id
    if session_label:
        identity["session"] = session_label
    if participant_id and session_label:
        canonical_session_key = f"{participant_id}|{session_label}"
        existing_session_key = str(identity.get("session_key") or "").strip()
        if not existing_session_key or existing_session_key == recording_id:
            identity["session_key"] = canonical_session_key
    return identity


def validate_export_gate(
    app_state: Any,
    study: Any,
) -> ExportGateResult:
    """Check all export readiness gates without writing files.

    Evaluates:
    - Recording review coverage (all recordings approved/rejected)
    - Tier 1 export readiness (provenance, settings consistency)
    - Segment coverage (all recordings have computed segments)
    - Format availability (required libraries installed)

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile
        Study model.

    Returns
    -------
    ExportGateResult
    """
    if study is None:
        return ExportGateResult(
            success=False, error="No study loaded.",
        )

    blocking_errors: list[str] = []
    warnings: list[str] = []

    # Check recording review status
    recording_review = getattr(app_state, "recording_review", {}) or {}
    recordings_total = 0
    recordings_ready = 0
    unapproved: list[str] = []
    real_recordings = _iter_real_study_recordings(study)
    real_recording_ids = {
        str(getattr(rec, "id", "") or "") for rec in real_recordings
    }

    for rec in real_recordings:
        recordings_total += 1
        rec_id = str(getattr(rec, "id", "") or "")
        status = recording_review.get(rec_id, "pending")
        if status in ("approved", "rejected"):
            recordings_ready += 1
        else:
            unapproved.append(rec_id)

    if unapproved:
        warnings.append(
            f"{len(unapproved)} recording(s) not yet reviewed: "
            f"{', '.join(unapproved[:5])}"
            + (f" and {len(unapproved) - 5} more" if len(unapproved) > 5 else "")
        )

    # Check Tier 1 readiness
    from nova_services.tier1_export_metadata import build_tier1_study_export_readiness

    tier1_settings_report = None
    builder = getattr(app_state, "build_tier1_settings_report", None)
    if callable(builder):
        tier1_settings_report = builder()

    tier1_signal_inventory = None
    inv_getter = getattr(app_state, "get_all_recording_tier1_signal_inventory", None)
    if callable(inv_getter):
        tier1_signal_inventory = inv_getter()

    readiness = build_tier1_study_export_readiness(
        study=study,
        tier1_settings_report=tier1_settings_report,
        tier1_signal_inventory=tier1_signal_inventory,
    )
    tier1_ready = readiness.get("ready", False)
    if not tier1_ready:
        for err in readiness.get("blocking_errors", []):
            blocking_errors.append(f"Tier 1: {err}")

    # Check segment coverage
    missing_segments: list[str] = []
    per_rec = (study.analysis_state or {}).get("per_recording", {})
    if isinstance(per_rec, dict):
        for rec in real_recordings:
            rec_id = str(getattr(rec, "id", "") or "")
            rec_state = per_rec.get(rec_id, {})
            if isinstance(rec_state, dict):
                if not rec_state.get("segment_results"):
                    missing_segments.append(rec_id)
            else:
                missing_segments.append(rec_id)

    if missing_segments:
        warnings.append(
            f"{len(missing_segments)} recording(s) missing segment results: "
            f"{', '.join(missing_segments[:5])}"
        )

    context = getattr(app_state, "context", {}) or {}
    if not isinstance(context, dict):
        context = {}
    stale_segment_recordings = [
        str(recording_id)
        for recording_id in context.get("stale_segment_recordings", [])
        if str(recording_id) and str(recording_id) in real_recording_ids
    ]
    if stale_segment_recordings:
        blocking_errors.append(
            f"{len(stale_segment_recordings)} recording(s) have stale segment "
            "results: "
            + ", ".join(stale_segment_recordings[:5])
        )
    stale_qc_recordings = [
        str(recording_id)
        for recording_id in context.get("stale_qc_recordings", [])
        if str(recording_id) and str(recording_id) in real_recording_ids
    ]
    if stale_qc_recordings:
        warnings.append(
            f"{len(stale_qc_recordings)} recording(s) have stale QC results: "
            + ", ".join(stale_qc_recordings[:5])
        )

    active_recording = _active_recording_id_for_export(app_state)
    if active_recording not in real_recording_ids:
        active_recording = ""
    active_segment_results = list(getattr(app_state, "segment_results", []) or [])
    active_segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    if active_recording and not active_segment_results:
        if active_segment_defs:
            warnings.append(
                f"Active recording {active_recording} has segment definitions but "
                "no current segment results. Export preview/export can refresh "
                "results when inputs are current."
            )
        else:
            blocking_errors.append(
                f"Active recording {active_recording} has no analysis segments or "
                "computed segment results."
            )

    blocked = bool(blocking_errors)

    return ExportGateResult(
        success=True,
        blocked=blocked,
        blocking_errors=blocking_errors,
        warnings=warnings,
        recordings_ready=recordings_ready,
        recordings_total=recordings_total,
        tier1_ready=tier1_ready,
        unapproved_recordings=unapproved,
        missing_segments=missing_segments,
    )


def _export_signal_scope_ids(app_state: Any, session: Any) -> list[str]:
    """Return session-ordered signal IDs in the current analysis scope."""

    session_order = [
        str(signal_id)
        for signal_id in (getattr(session, "signals", {}) or {}).keys()
        if str(signal_id)
    ]
    selected = [
        str(signal_id)
        for signal_id in (getattr(app_state, "selected_signals", []) or [])
        if str(signal_id)
    ]
    if not selected:
        return session_order
    resolved = resolve_preselected_signal_ids(session_order, selected)
    return [signal_id for signal_id in session_order if signal_id in resolved]


def _approved_signal_ids_for_export_scope(
    app_state: Any,
    session: Any,
) -> list[str]:
    """Return approved signal IDs, constrained to current analysis selection."""

    scope = _export_signal_scope_ids(app_state, session)
    if not scope:
        return []
    review = dict(getattr(app_state, "signal_review", {}) or {})
    approved_from_review = {
        str(signal_id)
        for signal_id, status in review.items()
        if str(status) == "approved"
    }
    approved_getter = getattr(app_state, "get_approved_signals", None)
    if callable(approved_getter):
        try:
            approved_from_review.update(str(item) for item in approved_getter())
        except Exception as exc:
            message = (
                "Could not read approved signal review state during export; "
                "falling back to explicit signal review records."
            )
            logger.warning("%s %s", message, exc, exc_info=True)
            diag.event("export.approved_review_lookup_failed", {
                "error": str(exc),
                "error_class": type(exc).__name__,
            }, level="warn")
            _append_context_restore_warning(app_state, message)
    approved = set(scope) & approved_from_review
    return [signal_id for signal_id in scope if signal_id in approved]


def _export_signals_for_current_scope(app_state: Any, session: Any) -> dict[str, Any]:
    """Return signal objects that should contribute metric columns to export."""

    all_signals = dict(getattr(session, "signals", {}) or {})
    if not all_signals:
        return {}
    approved = _approved_signal_ids_for_export_scope(app_state, session)
    if approved:
        return {signal_id: all_signals[signal_id] for signal_id in approved}
    scope = _export_signal_scope_ids(app_state, session)
    if scope:
        return {signal_id: all_signals[signal_id] for signal_id in scope}
    return all_signals


def _export_signal_review_for_scope(
    app_state: Any,
    signals: dict[str, Any],
) -> dict[str, str]:
    """Return review statuses only for the signal IDs included in export."""

    review = dict(getattr(app_state, "signal_review", {}) or {})
    return {
        signal_id: str(review.get(signal_id, "pending"))
        for signal_id in signals
    }


def _segment_signal_review_for_active_recording(app_state: Any) -> dict[str, Any]:
    getter = getattr(app_state, "get_segment_signal_reviews_for_recording", None)
    if callable(getter):
        return getter()
    return {}


def _study_segment_review_withholding_issues(
    study: Any,
    analysis_cache: dict[str, Any],
    *,
    export_format: str = "long",
) -> list[dict[str, Any]]:
    """Return exact study-export columns withheld by segment-scoped review."""

    if study is None or not isinstance(analysis_cache, dict):
        return []

    from nova_services.export_service import _recording_export_prefix
    from nova_services.segment_review import (
        effective_segment_signal_status,
        segment_signal_is_exportable,
    )

    issues: list[dict[str, Any]] = []
    participants = getattr(study, "participants", {}) or {}
    for pid, participant in participants.items():
        sessions = getattr(participant, "sessions", {}) or {}
        for slabel, session in sessions.items():
            recordings = getattr(session, "recordings", []) or []
            for rec in recordings:
                if _is_unfilled_builder_slot(study, rec):
                    continue
                rec_id = str(getattr(rec, "id", "") or "")
                cached = analysis_cache.get(rec_id)
                if not isinstance(cached, dict):
                    continue
                segment_signal_reviews = cached.get("segment_signal_reviews")
                if (
                    not isinstance(segment_signal_reviews, dict)
                    or not segment_signal_reviews
                ):
                    continue
                signal_reviews = cached.get("signal_reviews")
                if not isinstance(signal_reviews, dict):
                    signal_reviews = {}
                prefix = _recording_export_prefix(rec)
                segment_results = cached.get("segment_results")
                if not isinstance(segment_results, list):
                    continue
                for seg_result in segment_results:
                    if not isinstance(seg_result, dict):
                        continue
                    seg_name = str(seg_result.get("segment_name") or "").strip()
                    if not seg_name:
                        raise ValueError(
                            "Cannot build segment review withholding report for "
                            f"recording {rec_id!r}: cached segment_name is "
                            "missing or blank."
                        )
                    seg_id = str(seg_result.get("segment_id") or "")
                    signal_stats = seg_result.get("signal_stats")
                    if not isinstance(signal_stats, dict):
                        continue
                    for sig_id_raw, stats in signal_stats.items():
                        sig_id = str(sig_id_raw)
                        if not isinstance(stats, dict):
                            continue
                        status = effective_segment_signal_status(
                            segment_signal_reviews,
                            seg_id,
                            sig_id,
                            signal_review=signal_reviews,
                        )
                        if segment_signal_is_exportable(status):
                            continue
                        sig_name = sig_id.split(":")[-1] if ":" in sig_id else sig_id
                        metric_columns = [
                            f"{prefix}_{sig_name}_{stat_key}"
                            for stat_key in stats.keys()
                        ]
                        status_column = f"{prefix}_{sig_name}_review_status"
                        if export_format == "wide":
                            metric_columns = [
                                f"{slabel}_{seg_name}_{column}"
                                for column in metric_columns
                            ]
                            status_column = f"{slabel}_{seg_name}_{status_column}"
                        segment_reviews_for_seg = segment_signal_reviews.get(seg_id)
                        if not isinstance(segment_reviews_for_seg, dict):
                            segment_reviews_for_seg = {}
                        review = segment_reviews_for_seg.get(sig_id)
                        reason = ""
                        if isinstance(review, dict):
                            reason = str(review.get("reason", "") or "").strip()
                        issue: dict[str, Any] = {
                            "severity": "warning",
                            "category": "segment_signal_review",
                            "message": (
                                f"Signal '{sig_id}' is {status} for segment "
                                f"'{seg_name}' in recording '{rec_id}'; "
                                "study export metrics withheld."
                            ),
                            "participant_id": str(pid),
                            "session": str(slabel),
                            "session_key": f"{pid}|{slabel}",
                            "recording_id": rec_id,
                            "segment_id": seg_id,
                            "segment_name": seg_name,
                            "signal_id": sig_id,
                            "status": status,
                            "review_source": "segment",
                            "withholding_policy": (
                                "study_metric_columns_omitted"
                            ),
                            "affected_columns": sorted(dict.fromkeys(metric_columns)),
                            "affected_column_count": len(set(metric_columns)),
                            "status_column": status_column,
                        }
                        if reason:
                            issue["reason"] = reason
                        issues.append(issue)
    return issues


def _format_study_export_issue(issue: dict[str, Any]) -> str:
    from nova_services.export_service import format_export_issue

    return format_export_issue(issue)


def _study_recording_data_availability_issues(
    study: Any,
    analysis_cache: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return explicit warnings for recordings missing exportable segment rows."""
    from nova_services.export_service import study_recording_data_availability_issues

    return study_recording_data_availability_issues(
        study,
        analysis_cache,
        context_label="Study export",
    )


def _study_analysis_cache_mapping(study: Any) -> dict[str, Any]:
    """Return the well-typed analysis cache restricted to study recordings."""
    analysis_state = getattr(study, "analysis_state", {})
    if analysis_state is None:
        return {}
    if not isinstance(analysis_state, dict):
        raise ValueError(
            "Study export analysis_state must be a dict; got "
            f"{type(analysis_state).__name__}. Export was blocked because "
            "per-recording results would otherwise be silently ignored."
        )
    raw_analysis_cache = analysis_state.get("per_recording", {})
    if raw_analysis_cache is None:
        return {}
    if not isinstance(raw_analysis_cache, dict):
        raise ValueError(
            "Study export analysis_state['per_recording'] must be a dict; "
            f"got {type(raw_analysis_cache).__name__}. Export was blocked because "
            "per-recording results would otherwise be silently ignored."
        )
    recording_ids = {
        str(getattr(recording, "id", "") or "").strip()
        for recording in _iter_real_study_recordings(study)
        if str(getattr(recording, "id", "") or "").strip()
    }
    return {
        str(recording_id): cached
        for recording_id, cached in raw_analysis_cache.items()
        if str(recording_id) in recording_ids
    }


def _study_analysis_cache_for_export(
    study: Any,
    app_state: Any,
) -> dict[str, Any]:
    """Return lineage-validated per-recording study analysis cache."""
    analysis_cache = _study_analysis_cache_mapping(study)
    from nova_services.segment_result_persistence import (
        build_segment_results_context,
        validate_segment_results_context,
    )

    hydrated_contexts = getattr(app_state, "_study_export_contexts", {})
    if not isinstance(hydrated_contexts, dict):
        hydrated_contexts = {}
    active_recording = _active_recording_id_for_export(app_state)
    failures: list[str] = []
    for recording_id, cached in sorted(analysis_cache.items()):
        if not isinstance(cached, dict) or not cached.get("segment_results"):
            continue
        stored_context = cached.get("segment_results_context")
        hydrated = hydrated_contexts.get(str(recording_id), {})
        if not isinstance(hydrated, dict):
            hydrated = {}
        session_signals = hydrated.get("session_signals")
        qc_results = hydrated.get("qc_results")
        source_config = hydrated.get("segment_source_config")
        exclusions = hydrated.get("user_exclusions")

        if session_signals is None and str(recording_id) == active_recording:
            session_signals = getattr(app_state, "native_session_signals", None)
            qc_results = getattr(app_state, "qc_results", {}) or {}
            source_config = getattr(app_state, "segment_source_config", None)
            get_exclusions = getattr(
                app_state,
                "get_user_exclusion_regions_for_recording",
                None,
            )
            exclusions = (
                get_exclusions(str(recording_id))
                if callable(get_exclusions)
                else []
            )
        if session_signals is None:
            get_cached_recording = getattr(
                app_state,
                "get_cached_recording",
                None,
            )
            cached_recording = (
                get_cached_recording(str(recording_id))
                if callable(get_cached_recording)
                else None
            )
            if isinstance(cached_recording, dict):
                session_signals = cached_recording.get("session_signals")
                qc_results = cached_recording.get("qc_results", qc_results)

        current_context = build_segment_results_context(
            app_state,
            study,
            str(recording_id),
            session_signals=session_signals,
            qc_results=qc_results or {},
            segment_source_config=source_config,
            user_exclusions=exclusions or [],
            segment_results=cached.get("segment_results"),
        )
        valid, reason = validate_segment_results_context(
            stored_context,
            current_context,
        )
        if not valid:
            failures.append(f"{recording_id}: {reason}")

    if failures:
        preview = "; ".join(failures[:8])
        if len(failures) > 8:
            preview += f"; +{len(failures) - 8} more"
        raise ValueError(
            "Study export blocked because persisted segment results could "
            "not be proven against the current recording/session/config "
            f"context. Recompute the affected recordings. {preview}"
        )
    return analysis_cache


def _filter_segment_results_for_export_scope(
    segment_results: list[Any],
    signals: dict[str, Any],
) -> list[Any]:
    """Trim segment metric payloads to the signal IDs included in export."""

    if not signals:
        return list(segment_results or [])
    from nova_services.export_service import _filter_segment_results

    return _filter_segment_results(
        list(segment_results or []),
        set(signals),
    )


def _resolve_detection_settings_for_processing_scope(
    app_state: Any,
    signal_ids: list[str],
    warnings: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Best-effort per-signal detection settings for export provenance."""

    def _record_warning(source: str, exc: Exception) -> None:
        message = (
            "Detection-settings provenance unavailable from "
            f"{source}: {exc}. Exported data were not changed, but the "
            "processing-scope manifest cannot list the exact detection "
            "settings for every signal."
        )
        logger.warning(message)
        diag.event("export.detection_settings_provenance_unavailable", {
            "source": source,
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="warn")
        if warnings is not None and message not in warnings:
            warnings.append(message)

    selected = [str(signal_id) for signal_id in signal_ids if str(signal_id)]
    if not selected:
        return {}
    resolver = getattr(app_state, "resolve_settings_for_signals", None)
    if callable(resolver):
        try:
            resolved = resolver(selected, strict=True)
        except TypeError:
            try:
                resolved = resolver(selected)
            except (ValueError, KeyError) as exc:
                _record_warning("resolve_settings_for_signals", exc)
                resolved = {}
        except (ValueError, KeyError) as exc:
            _record_warning("resolve_settings_for_signals", exc)
            resolved = {}
        if isinstance(resolved, dict):
            return {
                str(signal_id): dict(settings)
                for signal_id, settings in resolved.items()
                if isinstance(settings, dict)
            }

    settings_by_signal: dict[str, dict[str, Any]] = {}
    getter = getattr(app_state, "get_signal_settings", None)
    if not callable(getter):
        return settings_by_signal
    for signal_id in selected:
        try:
            settings = getter(signal_id, strict=True)
        except TypeError:
            try:
                settings = getter(signal_id)
            except (ValueError, KeyError) as exc:
                _record_warning(f"get_signal_settings:{signal_id}", exc)
                settings = None
        except (ValueError, KeyError) as exc:
            _record_warning(f"get_signal_settings:{signal_id}", exc)
            settings = None
        if isinstance(settings, dict):
            settings_by_signal[signal_id] = dict(settings)
    return settings_by_signal


def _segments_for_processing_scope_from_results(
    segment_results: list[Any],
) -> list[Any]:
    """Return segment definitions/dicts suitable for processing-scope metadata."""

    segments: list[Any] = []
    seen: set[str] = set()
    for result in segment_results or []:
        segment = getattr(result, "segment_def", None)
        if segment is None and isinstance(result, dict):
            segment = result
        if segment is None:
            continue
        segment_id = str(
            getattr(segment, "id", "")
            if not isinstance(segment, dict)
            else segment.get("segment_id") or segment.get("id") or ""
        )
        name = str(
            getattr(segment, "name", "")
            if not isinstance(segment, dict)
            else segment.get("segment_name") or segment.get("name") or ""
        )
        start = (
            getattr(segment, "start_sec", None)
            if not isinstance(segment, dict)
            else segment.get("start_sec")
        )
        stop = (
            getattr(segment, "stop_sec", None)
            if not isinstance(segment, dict)
            else segment.get("stop_sec")
        )
        key = segment_id or f"{name}:{start}:{stop}"
        if key in seen:
            continue
        seen.add(key)
        if isinstance(segment, dict):
            segments.append({
                "id": segment_id,
                "name": name,
                "start_sec": start,
                "stop_sec": stop,
            })
        else:
            segments.append(segment)
    return segments


def _segment_processing_scope_for_session_export(
    app_state: Any,
    signals: dict[str, Any],
    segment_results: list[Any],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build session export processing-scope provenance without changing data."""

    from nova_services.segment_processing_scope import (
        build_segment_processing_scope_payload,
        processing_scope_payload_from_results,
    )

    active_payload = processing_scope_payload_from_results(segment_results)
    if active_payload is not None:
        return active_payload

    segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    if not segment_defs:
        segment_defs = _segments_for_processing_scope_from_results(segment_results)
    settings = _resolve_detection_settings_for_processing_scope(
        app_state,
        list(signals.keys()),
        warnings,
    )
    return build_segment_processing_scope_payload(
        segment_defs,
        settings,
        signals=signals,
        active=False,
    )


def _segment_processing_scope_for_study_export(
    app_state: Any,
    analysis_cache: dict[str, Any],
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Build merged-study processing-scope provenance from cached results."""

    from nova_services.segment_processing_scope import (
        build_segment_processing_scope_payload,
        processing_scope_payload_from_results,
    )

    active_recording = _active_recording_id_for_export(app_state)
    session = getattr(app_state, "native_session_signals", None)
    active_signals = (
        _export_signals_for_current_scope(app_state, session)
        if session is not None
        else {}
    )
    active_settings = _resolve_detection_settings_for_processing_scope(
        app_state,
        list(active_signals.keys()),
        warnings,
    )
    scopes: list[dict[str, Any]] = []
    settings_sources: dict[str, str] = {}
    active_recording_payloads: dict[str, dict[str, Any]] = {}
    recording_scope_modes: dict[str, str] = {}
    for recording_id, cached in sorted((analysis_cache or {}).items()):
        if not isinstance(cached, dict):
            continue
        cached_results = list(cached.get("segment_results") or [])
        active_payload = processing_scope_payload_from_results(cached_results)
        if active_payload is not None:
            active_recording_payloads[str(recording_id)] = active_payload
            recording_scope_modes[str(recording_id)] = "segment_local"
            settings_sources[str(recording_id)] = (
                "persisted_segment_local_result_provenance"
            )
            for scope in active_payload.get("scopes", []):
                scoped = dict(scope)
                scoped["recording_id"] = str(recording_id)
                scopes.append(scoped)
            continue
        recording_scope_modes[str(recording_id)] = "recording"
        segments = _segments_for_processing_scope_from_results(
            cached_results
        )
        if not segments:
            continue
        use_active_settings = bool(active_recording and str(recording_id) == active_recording)
        payload = build_segment_processing_scope_payload(
            segments,
            active_settings if use_active_settings else {},
            signals=active_signals if use_active_settings else {},
            active=False,
        )
        settings_sources[str(recording_id)] = (
            "active_recording_detection_settings"
            if use_active_settings and active_settings
            else "not_available_from_analysis_cache"
        )
        for scope in payload.get("scopes", []):
            scoped = dict(scope)
            scoped["recording_id"] = str(recording_id)
            scopes.append(scoped)

    if active_recording_payloads:
        inactive = sorted(
            recording_id
            for recording_id, mode in recording_scope_modes.items()
            if mode != "segment_local"
        )
        if inactive:
            raise ValueError(
                "Study export cannot mix active segment-local and "
                "recording-scope segment results. Recompute all in-scope "
                "recordings under one SegmentProcessingConfig. "
                f"Recording-scope results: {inactive}."
            )
        config_hashes = {
            str(payload.get("processing_config_hash", "") or "")
            for payload in active_recording_payloads.values()
        }
        if len(config_hashes) != 1 or "" in config_hashes:
            raise ValueError(
                "Study export found conflicting segment-local processing "
                "configuration hashes across recordings."
            )
        return {
            "schema_version": "supernova_segment_processing_scope.v1",
            "status": "active",
            "active": True,
            "numeric_behavior": "segment_local_processing",
            "metric_rule": (
                "Exported metrics use each exact half-open segment interval."
            ),
            "cleaning_rule": (
                "Each recording was detected/interpolated on independent "
                "padded segment contexts without mutating canonical arrays."
            ),
            "scope": "study_export",
            "processing_config_hash": next(iter(config_hashes)),
            "recording_count": len(active_recording_payloads),
            "segment_count": len(scopes),
            "settings_source_by_recording": settings_sources,
            "scopes": scopes,
        }

    return {
        "schema_version": "supernova_segment_processing_scope.v1",
        "status": "informational_not_applied",
        "active": False,
        "numeric_behavior": "canonical_full_recording_cleaned_arrays",
        "metric_rule": (
            "Exported metrics use each exact segment interval "
            "(metric_start_sec to metric_end_sec)."
        ),
        "cleaning_rule": (
            "Current study export uses cached full-recording cleaned arrays; "
            "recording-level processing scopes document the rolling-window "
            "context available for future segment-local processing."
        ),
        "scope": "study_export",
        "recording_count": len(settings_sources),
        "segment_count": len(scopes),
        "settings_source_by_recording": settings_sources,
        "scopes": scopes,
    }


def _active_segment_results_stale(app_state: Any) -> bool:
    active = _active_recording_id_for_export(app_state)
    if not active:
        return False
    context = getattr(app_state, "context", {}) or {}
    if not isinstance(context, dict):
        return False
    stale = {str(item) for item in (context.get("stale_segment_recordings") or [])}
    return active in stale


def _clear_active_segment_stale_flag(app_state: Any) -> None:
    active = _active_recording_id_for_export(app_state)
    context = getattr(app_state, "context", {}) or {}
    if not active or not isinstance(context, dict):
        return
    stale = {str(item) for item in (context.get("stale_segment_recordings") or [])}
    if active not in stale:
        return
    stale.discard(active)
    context["stale_segment_recordings"] = sorted(stale)


def _ensure_session_segment_results_for_export(
    app_state: Any,
    study: Any,
    session: Any,
) -> tuple[list[Any], str | None, str | None]:
    """Return current segment results, refreshing them when safely possible."""

    segment_results = list(getattr(app_state, "segment_results", []) or [])
    if segment_results and not _active_segment_results_stale(app_state):
        return segment_results, None, None

    segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    raw_marker_regions = getattr(session, "segment_regions", None)
    has_marker_regions = isinstance(raw_marker_regions, (list, tuple)) and bool(
        raw_marker_regions
    )
    if not segment_defs and not has_marker_regions and segment_results:
        return (
            segment_results,
            None,
            "Segment results are stale, but no segment definitions are available "
            "for refresh.",
        )
    if not segment_defs and not has_marker_regions:
        return segment_results, None, None

    try:
        prep = prepare_segments(app_state, session)
        if isinstance(prep, SegmentResult):
            return segment_results, None, prep.error or "Could not prepare segments."
        segment_defs, config, qc_masks, source_delays = prep
        processing_prep = prepare_segment_processing(
            app_state,
            session,
            segment_defs,
            source_delays,
        )
        if isinstance(processing_prep, SegmentResult):
            return (
                segment_results,
                None,
                processing_prep.error
                or "Could not prepare segment processing scope.",
            )
        processing_config, local_detection_settings = processing_prep
        qc_check_masks = (
            app_state.qc_results.get("check_masks")
            if isinstance(getattr(app_state, "qc_results", None), dict)
            else None
        )

        readonly = session.readonly_copy() if callable(
            getattr(session, "readonly_copy", None)
        ) else session
        signals = dict(getattr(readonly, "signals", {}) or {})
        if not signals:
            return segment_results, None, "No signal data available for segment refresh."

        from nova_services.segments import compute_heterogeneous_segment_results

        user_exclusion_regions = None
        get_exclusions = getattr(
            app_state,
            "get_user_exclusion_regions_for_recording",
            None,
        )
        if callable(get_exclusions):
            user_exclusion_regions = get_exclusions(
                _active_recording_id_for_export(app_state),
            )

        if processing_config.enabled:
            from nova_services.segment_processing_scope import (
                compute_segment_local_results,
            )

            refreshed = compute_segment_local_results(
                signals,
                segment_defs,
                config,
                local_detection_settings,
                processing_config,
                qc_flags=qc_masks,
                qc_check_masks=qc_check_masks,
                source_delays=source_delays,
                user_exclusion_regions=user_exclusion_regions,
                recording_scope=_active_recording_id_for_export(app_state),
            )
        else:
            refreshed = compute_heterogeneous_segment_results(
                signals,
                segment_defs,
                config,
                qc_flags=qc_masks,
                qc_check_masks=qc_check_masks,
                source_delays=source_delays,
                user_exclusion_regions=user_exclusion_regions,
            )
        applied = apply_segment_results(
            app_state,
            study,
            refreshed,
            emit_changed=False,
        )
        if not applied.success:
            return (
                segment_results,
                None,
                applied.error or "Refreshed segment results were rejected.",
            )
        _clear_active_segment_stale_flag(app_state)
        return (
            list(refreshed),
            "Segment results were refreshed automatically for export.",
            None,
        )
    except Exception as exc:
        logger.warning(
            "Could not refresh segment results for export: %s",
            exc,
            exc_info=True,
        )
        return segment_results, None, f"Could not refresh segment results: {exc}"


def _refresh_active_session_for_study_export(
    app_state: Any,
    study: Any,
    warnings: list[str],
) -> str | None:
    """Refresh active session results before study preview/export when possible."""

    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return None
    _segment_results, refresh_warning, refresh_error = (
        _ensure_session_segment_results_for_export(app_state, study, session)
    )
    if refresh_warning and refresh_warning not in warnings:
        warnings.append(refresh_warning)
    return refresh_error


def _append_context_restore_warnings(app_state: Any, warnings: list[str]) -> None:
    """Expose restore/cache warnings in export previews."""

    context = getattr(app_state, "context", None)
    if not isinstance(context, dict):
        return
    for warning in context.get("restore_warnings", []) or []:
        text = str(warning or "").strip()
        if text and text not in warnings:
            warnings.append(text)


def _append_context_restore_warning(app_state: Any, warning: str) -> None:
    """Record a warning so preview/save paths surface it consistently."""

    text = str(warning or "").strip()
    if not text:
        return
    context = getattr(app_state, "context", None)
    if not isinstance(context, dict):
        return
    warnings = context.setdefault("restore_warnings", [])
    if isinstance(warnings, list) and text not in warnings:
        warnings.append(text)


def _mark_export_completed(app_state: Any, *, action: str) -> None:
    """Move headless/export action state to EXPORT after a successful write."""

    try:
        from nova_desktop.app_state import DesktopStage
    except Exception as exc:
        logger.warning("Could not import DesktopStage after %s: %s", action, exc)
        diag.event("export.stage_transition_failed", {
            "action": action,
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="warn")
        return

    try:
        stage = getattr(app_state, "stage", None)
        if stage == DesktopStage.EXPORT:
            return
        if stage == DesktopStage.REVIEW:
            app_state.transition_to(DesktopStage.EXPORT)
            return
        if str(stage) == "REVIEW":
            transition = getattr(app_state, "transition_to", None)
            if callable(transition):
                transition("EXPORT")
            else:
                setattr(app_state, "stage", "EXPORT")
            return
    except Exception as exc:
        logger.warning("Could not transition to EXPORT after %s", action, exc_info=True)
        diag.event("export.stage_transition_failed", {
            "action": action,
            "stage": str(getattr(app_state, "stage", "")),
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="warn")


def build_session_export_preview(
    app_state: Any,
    study: Any,
) -> SessionExportPreviewResult:
    """Build a preview of what session export would produce.

    Does not write files.  Returns signal count, segment count,
    column names, and any warnings or gate blocks.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile
        Study model.

    Returns
    -------
    SessionExportPreviewResult
    """
    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return SessionExportPreviewResult(
            success=False, error="No session data loaded.",
        )

    segment_defs = list(getattr(app_state, "segment_defs", []) or [])
    selected_signals = list(getattr(app_state, "selected_signals", []) or [])

    warnings: list[str] = []
    gate_errors: list[str] = []
    _append_context_restore_warnings(app_state, warnings)

    segment_results, refresh_warning, refresh_error = (
        _ensure_session_segment_results_for_export(app_state, study, session)
    )
    if refresh_warning:
        warnings.append(refresh_warning)
    if refresh_error:
        warnings.append(refresh_error)
        gate_errors.append(refresh_error)

    if not segment_results:
        message = "No segment results computed for this recording."
        warnings.append(message)
        gate_errors.append(message)

    if not selected_signals:
        warnings.append("No signals selected for analysis.")

    signals_dict = _export_signals_for_current_scope(app_state, session)
    filtered_segment_results = _filter_segment_results_for_export_scope(
        segment_results,
        signals_dict,
    )

    # Check format availability
    from nova_services.export_service import preflight_export_formats

    preflight = preflight_export_formats(["csv", "xlsx"])
    write_formats = preflight.get("write_formats", [])
    format_blocked = not bool(write_formats)
    if format_blocked:
        gate_errors.extend(
            i.get("message", "") for i in preflight.get("issues", [])
        )
    gate_blocked = bool(gate_errors)

    # Build column preview from segment results
    column_names: list[str] = []
    has_export_metrics = False
    if filtered_segment_results:
        try:
            from nova_services.export_service import (
                build_segment_review_withholding_issues,
                build_wide_format_row,
                format_export_issue,
                wide_row_has_export_metrics,
            )

            identity = _session_export_identity(app_state, study, session)
            signal_review = _export_signal_review_for_scope(
                app_state,
                signals_dict,
            )
            segment_signal_review = _segment_signal_review_for_active_recording(
                app_state,
            )
            row = build_wide_format_row(
                segment_results=filtered_segment_results,
                session_identity=identity or {},
                signals=signals_dict,
                signal_review=signal_review,
                segment_signal_review=segment_signal_review,
            )
            has_export_metrics = wide_row_has_export_metrics(row)
            column_names = list(row.keys()) if has_export_metrics and row else []
            segment_review_issues = build_segment_review_withholding_issues(
                filtered_segment_results,
                signals_dict,
                signal_review=signal_review,
                segment_signal_review=segment_signal_review,
                session_key=str(identity.get("session_key", "") or ""),
                recording_id=str(getattr(app_state, "active_recording", "") or ""),
                export_parameters=getattr(app_state, "export_parameters", None),
                signal_export_parameters=(
                    getattr(app_state, "export_signal_parameters", None)
                    if isinstance(
                        getattr(app_state, "export_signal_parameters", None),
                        dict,
                    )
                    else None
                ),
                requested_formats=["csv", "xlsx"],
            )
            for line in (
                format_export_issue(issue) for issue in segment_review_issues
            ):
                if line and line not in warnings:
                    warnings.append(line)
        except Exception as exc:
            warnings.append(f"Could not build preview row: {exc}")

    return SessionExportPreviewResult(
        success=True,
        signal_count=len(selected_signals),
        segment_count=len(segment_defs),
        row_count=1 if has_export_metrics else 0,
        column_names=column_names[:50],  # cap for token budget
        warnings=warnings,
        gate_blocked=gate_blocked,
        gate_errors=gate_errors,
    )


def build_study_export_preview(
    app_state: Any,
    study: Any,
) -> StudyExportPreviewResult:
    """Build a preview of what study export would produce.

    Checks cross-recording readiness, Tier 1 status, and builds
    a column preview without writing files.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile
        Study model.

    Returns
    -------
    StudyExportPreviewResult
    """
    if study is None:
        return StudyExportPreviewResult(
            success=False, error="No study loaded.",
        )

    warnings: list[str] = []
    _append_context_restore_warnings(app_state, warnings)

    # Count participants and recordings
    participant_count = len(study.participants)
    recording_count = len(_iter_real_study_recordings(study))

    if recording_count == 0:
        return StudyExportPreviewResult(
            success=False, error="Study has no recordings.",
        )

    refresh_error = _refresh_active_session_for_study_export(
        app_state,
        study,
        warnings,
    )
    if refresh_error:
        warnings.append(refresh_error)

    try:
        analysis_cache = _study_analysis_cache_for_export(study, app_state)
    except ValueError as exc:
        return StudyExportPreviewResult(
            success=False,
            error=str(exc),
            warnings=warnings,
        )

    # Try to build export rows for column preview
    column_names: list[str] = []
    row_count = 0
    session_coverage_issues: list[dict[str, Any]] = []
    recording_coverage_issues: list[dict[str, Any]] = []
    try:
        from nova_services.export_service import (
            build_study_export_rows,
            study_recording_export_coverage_issues,
            study_session_export_coverage_issues,
        )

        rows = build_study_export_rows(
            study,
            analysis_cache,
            format="long",
            long_row_organization="segment",
            require_complete_analysis=True,
        )
        session_coverage_issues = study_session_export_coverage_issues(
            study,
            rows,
            context_label="Study export preview",
        )
        for issue in session_coverage_issues:
            warning = _format_study_export_issue(issue)
            if warning:
                warnings.append(warning)
        if not session_coverage_issues:
            recording_coverage_issues = study_recording_export_coverage_issues(
                study,
                rows,
                context_label="Study export preview",
            )
            for issue in recording_coverage_issues:
                warning = _format_study_export_issue(issue)
                if warning:
                    warnings.append(warning)
        row_count = len(rows)
        if rows:
            column_names = list(rows[0].keys())
    except Exception as exc:
        warnings.append(f"Could not build study preview: {exc}")

    if row_count == 0:
        warnings.append(
            "No exportable data found. Ensure recordings have been "
            "analyzed and segment results computed."
        )

    # Check Tier 1 readiness
    gate_result = validate_export_gate(app_state, study)
    tier1_ready = gate_result.tier1_ready
    gate_errors = list(gate_result.blocking_errors)
    if refresh_error:
        gate_errors.append(refresh_error)
    for issue in session_coverage_issues:
        message = str(issue.get("message") or "").strip()
        if message:
            gate_errors.append(message)
    for issue in recording_coverage_issues:
        message = str(issue.get("message") or "").strip()
        if message:
            gate_errors.append(message)
    gate_blocked = (
        gate_result.blocked
        or bool(refresh_error)
        or bool(session_coverage_issues)
        or bool(recording_coverage_issues)
    )
    warnings.extend(gate_result.warnings)

    return StudyExportPreviewResult(
        success=True,
        row_count=row_count,
        participant_count=participant_count,
        recording_count=recording_count,
        column_names=column_names[:50],
        warnings=warnings,
        tier1_ready=tier1_ready,
        gate_blocked=gate_blocked,
        gate_errors=gate_errors,
    )


def export_session(
    app_state: Any,
    study: Any,
    *,
    output_path: str,
    formats: list[str] | None = None,
    delimiter: str = ",",
    float_precision: int | None = None,
    include_raw_features: bool = False,
) -> ExportResult:
    """Export the current session to files.

    Headless session export without worker dispatch — builds the
    wide-format row and writes to the requested formats directly.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile
        Study model.
    output_path : str
        Base path for export files (extension determines primary format).
    formats : list[str] | None
        Formats to write (e.g., ``["csv", "xlsx"]``).  Defaults to ``["csv"]``.
    delimiter : str
        CSV delimiter.
    float_precision : int | None
        Decimal places for float values.
    include_raw_features : bool
        Include raw signal features in export.

    Returns
    -------
    ExportResult
    """
    from pathlib import Path

    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return ExportResult(success=False, error="No session data loaded.")

    if not output_path:
        return ExportResult(success=False, error="No output path specified.")

    path_err = _validate_write_path(output_path)
    if path_err:
        return ExportResult(success=False, error=f"Unsafe output path: {path_err}")

    segment_results, refresh_warning, refresh_error = (
        _ensure_session_segment_results_for_export(app_state, study, session)
    )
    export_warnings: list[str] = []
    _append_context_restore_warnings(app_state, export_warnings)
    if refresh_warning:
        export_warnings.append(refresh_warning)
    if refresh_error:
        return ExportResult(
            success=False,
            error=refresh_error,
            warnings=export_warnings,
        )
    if not segment_results:
        return ExportResult(
            success=False, error="No segment results to export.",
            warnings=export_warnings,
        )

    if study is not None:
        gate = validate_export_gate(app_state, study)
        if not gate.success:
            return ExportResult(
                success=False,
                error=f"Export gate could not be evaluated: {gate.error}",
            )
        if gate.blocked:
            return ExportResult(
                success=False,
                error=(
                    "Export blocked: "
                    + "; ".join(gate.blocking_errors or ["readiness gate failed"])
                ),
                issues=[
                    {
                        "severity": "error",
                        "category": "export_gate",
                        "message": message,
                    }
                    for message in (gate.blocking_errors or [])
                ],
            )

    if formats is None:
        formats = ["csv"]
    else:
        formats = list(formats)
    if not formats:
        return ExportResult(
            success=False,
            error="No export formats specified.",
            warnings=export_warnings,
        )

    # Check export gate
    from nova_services.export_service import (
        build_segment_review_withholding_issues,
        preflight_export_formats,
        build_wide_format_row,
        build_wide_format_row_with_raw,
        wide_row_has_export_metrics,
        export_csv,
        export_xlsx,
        format_export_issue,
        record_export_logical_rows,
        verify_export_signal_provenance,
    )

    preflight = preflight_export_formats(formats)
    # preflight returns write_formats (available) and issues (warnings)
    write_formats = preflight.get("write_formats", formats)
    if not write_formats:
        preflight_issues = preflight.get("issues", [])
        errors = [i.get("message", "") for i in preflight_issues]
        return ExportResult(
            success=False,
            error="Export blocked: no writable formats. " + "; ".join(errors),
        )

    # Build row in the same signal scope the user sees in review/export:
    # approved signals within the current analysis selection, falling back to
    # selected signals only when no explicit approvals exist.
    signals_dict = _export_signals_for_current_scope(app_state, session)
    filtered_segment_results = _filter_segment_results_for_export_scope(
        segment_results,
        signals_dict,
    )
    if not filtered_segment_results:
        return ExportResult(
            success=False,
            error="No segment results remain for the selected/approved export signals.",
        )
    try:
        identity = _session_export_identity(app_state, study, session)
    except ValueError as exc:
        return ExportResult(
            success=False,
            error=f"Failed to resolve export row identity: {exc}",
            warnings=export_warnings,
        )
    export_params = getattr(app_state, "export_signal_parameters", None)
    signal_review = _export_signal_review_for_scope(app_state, signals_dict)
    segment_signal_review = _segment_signal_review_for_active_recording(app_state)
    segment_source_config = getattr(app_state, "segment_source_config", None)
    verify_export_signal_provenance(signals_dict)

    try:
        row_kwargs = {
            "segment_results": filtered_segment_results,
            "session_identity": identity or {},
            "signals": signals_dict,
            "signal_export_parameters": (
                export_params if isinstance(export_params, dict) else None
            ),
            "signal_review": signal_review,
            "segment_signal_review": segment_signal_review,
            "segment_source_config": segment_source_config,
        }
        if include_raw_features:
            segment_config = (
                getattr(app_state, "segment_config", None)
                or getattr(app_state, "_segment_config", None)
            )
            if segment_config is None:
                raise ValueError(
                    "Raw-feature export requires the explicit SegmentConfig "
                    "used for the cleaned analysis."
                )
            row = build_wide_format_row_with_raw(
                **row_kwargs,
                segment_defs=(
                    list(getattr(app_state, "segment_defs", []) or [])
                    or [result.segment_def for result in filtered_segment_results]
                ),
                config=segment_config,
                user_exclusion_regions=None,
            )
        else:
            row = build_wide_format_row(**row_kwargs)
    except Exception as exc:
        return ExportResult(
            success=False, error=f"Failed to build export row: {exc}",
        )

    if not row:
        return ExportResult(
            success=False, error="Export row is empty.",
        )
    if not wide_row_has_export_metrics(row):
        return ExportResult(
            success=False,
            error="No segment results remain for the selected/approved export signals.",
        )
    record_export_logical_rows(
        [row],
        float_precision=float_precision,
        scope="headless_session_wide",
    )

    # Write files — export_csv/xlsx/sav signature: (wide_row, filepath, precision)
    # All return None (no return value to unpack).
    base = Path(output_path)
    paths: list[str] = []
    issues: list[dict] = []
    format_outcomes: list[dict] = []
    segment_review_issues = build_segment_review_withholding_issues(
        filtered_segment_results,
        signals_dict,
        signal_review=signal_review,
        segment_signal_review=segment_signal_review,
        session_key=str(identity.get("session_key", "") or ""),
        recording_id=str(getattr(app_state, "active_recording", "") or ""),
        export_parameters=getattr(app_state, "export_parameters", None),
        signal_export_parameters=(
            export_params if isinstance(export_params, dict) else None
        ),
        requested_formats=write_formats,
        include_raw_features=include_raw_features,
    )
    issues.extend(segment_review_issues)

    for fmt in write_formats:
        try:
            if fmt == "csv":
                target = str(base.with_suffix(".csv"))
                write_status = export_csv(
                    row,
                    target,
                    delimiter=delimiter,
                    precision=float_precision,
                    include_schema_headers=True,
                )
                paths.append(target)
                format_outcomes.append({
                    "format": "csv", "status": write_status, "path": target,
                })
            elif fmt == "xlsx":
                target = str(base.with_suffix(".xlsx"))
                write_status = export_xlsx(row, target, precision=float_precision)
                paths.append(target)
                format_outcomes.append({
                    "format": "xlsx", "status": write_status, "path": target,
                })
            elif fmt == "sav":
                from nova_services.export_service import export_sav
                target = str(base.with_suffix(".sav"))
                write_status = export_sav(row, target, precision=float_precision)
                paths.append(target)
                format_outcomes.append({
                    "format": "sav", "status": write_status, "path": target,
                })
            else:
                issues.append({
                    "severity": "error",
                    "category": "write_failure",
                    "message": (
                        f"Unsupported export format {fmt!r}. "
                        f"export_session supports csv, xlsx, and sav."
                    ),
                })
                format_outcomes.append({"format": fmt, "status": "unsupported"})
                continue
        except Exception as exc:
            issues.append({
                "severity": "error",
                "category": "write_failure",
                "message": f"Failed to write {fmt}: {exc}",
            })
            format_outcomes.append({"format": fmt, "status": "failed", "error": str(exc)})

    _append_context_restore_warnings(app_state, export_warnings)
    warnings = export_warnings + [
        i["message"] for i in preflight.get("issues", [])
        if i.get("severity") == "warning"
    ]
    for issue in issues:
        if issue.get("severity") != "warning":
            continue
        line = format_export_issue(issue)
        if line and line not in warnings:
            warnings.append(line)

    # Write export manifest for provenance/reproducibility
    manifest_path = ""
    data_hash = ""
    manifest_error: str | None = None
    if paths:
        try:
            from nova_services.export_service import (
                build_export_manifest,
                compute_export_rows_data_hash,
                read_tabular_export_rows,
                write_export_manifest,
            )
            manifest_rows = [row]
            artifact_hashes: dict[str, str] = {}
            readback_selected = False
            for artifact_path in paths:
                if Path(artifact_path).suffix.lower() not in {".csv", ".xlsx", ".sav"}:
                    continue
                artifact_rows = read_tabular_export_rows(
                    artifact_path,
                    delimiter=delimiter if artifact_path.endswith(".csv") else None,
                )
                artifact_hash = compute_export_rows_data_hash(
                    artifact_rows,
                    float_precision=float_precision,
                )
                artifact_hashes[artifact_path] = artifact_hash
                if not readback_selected:
                    manifest_rows = artifact_rows
                    readback_selected = True
            if len(set(artifact_hashes.values())) > 1:
                raise RuntimeError(
                    "Requested tabular formats contain different logical row "
                    f"sets after write: {artifact_hashes}"
                )
            data_hash = (
                next(iter(artifact_hashes.values()))
                if artifact_hashes
                else compute_export_rows_data_hash(
                    manifest_rows,
                    float_precision=float_precision,
                )
            )

            manifest = build_export_manifest(
                written_paths=paths,
                wide_rows=manifest_rows,
                session_keys=[identity.get("session_key", "")],
                export_options={
                    "scope": "session",
                    "format_orientation": "wide",
                    "float_precision": float_precision,
                },
                data_hash=data_hash,
                segment_defs=list(getattr(app_state, "segment_defs", []) or []),
                segment_processing_scope=(
                    _segment_processing_scope_for_session_export(
                        app_state,
                        signals_dict,
                        filtered_segment_results,
                        warnings,
                    )
                ),
                validation_warnings=warnings,
                validation_issue_details=issues,
            )
            manifest_target = base.with_suffix(".manifest.json")
            write_export_manifest(manifest, str(manifest_target))
            manifest_path = str(manifest_target)
        except Exception as exc:
            message = (
                "Export data file(s) were written, but the manifest was not "
                f"written: {exc}"
            )
            manifest_error = message
            logger.warning("Failed to write export manifest: %s", exc)
            issues.append(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "manifest",
                    "message": message,
                }
            )
            if message not in warnings:
                warnings.append(message)

    success = bool(paths) and manifest_error is None
    if success:
        _mark_export_completed(app_state, action="export_session")

    return ExportResult(
        success=success,
        error=manifest_error,
        paths=paths,
        manifest_path=manifest_path,
        row_count=1,
        data_hash=data_hash,
        warnings=warnings,
        issues=issues,
        format_outcomes=format_outcomes,
    )


def export_study_merged(
    app_state: Any,
    study: Any,
    *,
    output_path: str,
    export_format: str = "long",
    long_row_organization: str = "segment",
    file_format: str = "csv",
) -> ExportResult:
    """Export merged study results across all recordings.

    Headless study export builds cross-recording export rows and writes to
    CSV, XLSX, or SPSS SAV.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    study : StudyFile
        Study model.
    output_path : str
        Path for the output file.
    export_format : str
        ``"long"`` (one row per session x segment) or ``"wide"``.
    long_row_organization : str
        Applies when ``export_format="long"``. ``"participant"`` writes
        Full wide rows with one participant per row, ``"session"`` writes
        one session per row, and ``"segment"`` writes one segment per row.
    file_format : str
        ``"csv"``, ``"xlsx"``, or ``"sav"``.

    Returns
    -------
    ExportResult
    """
    from pathlib import Path

    if study is None:
        return ExportResult(success=False, error="No study loaded.")

    if not output_path:
        return ExportResult(success=False, error="No output path specified.")

    path_err = _validate_write_path(output_path)
    if path_err:
        return ExportResult(success=False, error=f"Unsafe output path: {path_err}")

    export_warnings: list[str] = []
    _append_context_restore_warnings(app_state, export_warnings)
    refresh_error = _refresh_active_session_for_study_export(
        app_state,
        study,
        export_warnings,
    )
    if refresh_error:
        return ExportResult(
            success=False,
            error=refresh_error,
            warnings=export_warnings,
        )

    # Check gate
    gate = validate_export_gate(app_state, study)
    if gate.blocked:
        return ExportResult(
            success=False,
            error="Export blocked: " + "; ".join(gate.blocking_errors),
            warnings=export_warnings,
        )

    # Validate basic data availability before lineage.  A recording with no
    # result payload is the primary error; unrelated cached entries must not
    # hide it behind a context-validation failure.
    try:
        candidate_analysis_cache = _study_analysis_cache_mapping(study)
    except ValueError as exc:
        return ExportResult(
            success=False,
            error=str(exc),
            warnings=export_warnings,
        )
    recording_data_issues = _study_recording_data_availability_issues(
        study,
        candidate_analysis_cache,
    )
    recording_data_warnings = [
        line
        for line in (
            _format_study_export_issue(issue)
            for issue in recording_data_issues
        )
        if line
    ]
    export_warnings_with_data = list(export_warnings)
    for warning in recording_data_warnings:
        if warning not in export_warnings_with_data:
            export_warnings_with_data.append(warning)
    if recording_data_issues:
        missing = ", ".join(
            str(issue.get("artifact", "")).strip()
            for issue in recording_data_issues[:10]
            if str(issue.get("artifact", "")).strip()
        )
        remaining = len(recording_data_issues) - 10
        if remaining > 0:
            missing += f", and {remaining} more"
        return ExportResult(
            success=False,
            error=(
                "Study export blocked because recording(s) are missing "
                f"cached segment_results: {missing}. Run or refresh segment "
                "computation before exporting."
            ),
            warnings=export_warnings_with_data,
            issues=recording_data_issues,
        )

    # Every result payload is present; now require exact persisted lineage for
    # all of them before building any merged row.
    try:
        analysis_cache = _study_analysis_cache_for_export(study, app_state)
    except ValueError as exc:
        return ExportResult(
            success=False,
            error=str(exc),
            warnings=export_warnings_with_data,
        )

    # Build rows
    try:
        from nova_services.export_service import (
            build_study_export_rows,
            study_recording_export_coverage_issues,
            study_session_export_coverage_issues,
        )

        scope_rows = build_study_export_rows(
            study,
            analysis_cache,
            format="long",
            long_row_organization="segment",
            require_complete_analysis=True,
        )
        session_coverage_issues = study_session_export_coverage_issues(
            study,
            scope_rows,
            context_label="Study export",
        )
        if session_coverage_issues:
            session_warnings = [
                line
                for line in (
                    _format_study_export_issue(issue)
                    for issue in session_coverage_issues
                )
                if line
            ]
            warnings_with_sessions = list(export_warnings_with_data)
            for warning in session_warnings:
                if warning not in warnings_with_sessions:
                    warnings_with_sessions.append(warning)
            missing_sessions = ", ".join(
                str(issue.get("session_key", "")).strip()
                for issue in session_coverage_issues[:10]
                if str(issue.get("session_key", "")).strip()
            )
            remaining = len(session_coverage_issues) - 10
            if remaining > 0:
                missing_sessions += f", and {remaining} more"
            return ExportResult(
                success=False,
                error=(
                    "Study export blocked because session(s) have no "
                    "exportable metric rows after applying the current "
                    f"selection/review filters: {missing_sessions}."
                ),
                warnings=warnings_with_sessions,
                issues=list(recording_data_issues) + session_coverage_issues,
            )
        recording_coverage_issues = study_recording_export_coverage_issues(
            study,
            scope_rows,
            context_label="Study export",
        )
        if recording_coverage_issues:
            recording_warnings = [
                line
                for line in (
                    _format_study_export_issue(issue)
                    for issue in recording_coverage_issues
                )
                if line
            ]
            warnings_with_recordings = list(export_warnings_with_data)
            for warning in recording_warnings:
                if warning not in warnings_with_recordings:
                    warnings_with_recordings.append(warning)
            missing_recordings = ", ".join(
                str(issue.get("artifact", "")).strip()
                for issue in recording_coverage_issues[:10]
                if str(issue.get("artifact", "")).strip()
            )
            remaining = len(recording_coverage_issues) - 10
            if remaining > 0:
                missing_recordings += f", and {remaining} more"
            return ExportResult(
                success=False,
                error=(
                    "Study export blocked because recording(s) have no "
                    "exported metric columns after applying the current "
                    f"selection/review filters: {missing_recordings}."
                ),
                warnings=warnings_with_recordings,
                issues=list(recording_data_issues) + recording_coverage_issues,
            )
        if export_format == "long":
            if long_row_organization == "segment":
                rows = scope_rows
            else:
                rows = build_study_export_rows(
                    study,
                    analysis_cache,
                    format="long",
                    long_row_organization=long_row_organization,
                    require_complete_analysis=True,
                )
        else:
            rows = build_study_export_rows(
                study,
                analysis_cache,
                format=export_format,
                require_complete_analysis=True,
            )
    except Exception as exc:
        return ExportResult(
            success=False, error=f"Failed to build study export rows: {exc}",
            warnings=export_warnings_with_data,
            issues=recording_data_issues,
        )

    if not rows:
        return ExportResult(
            success=False, error="No exportable data found across recordings.",
            warnings=export_warnings_with_data,
            issues=recording_data_issues,
        )

    from nova_services.export_service import record_export_logical_rows

    record_export_logical_rows(
        rows,
        scope=f"headless_study_{export_format}_{long_row_organization}",
    )

    try:
        segment_review_issues = _study_segment_review_withholding_issues(
            study,
            analysis_cache,
            export_format=export_format,
        )
    except Exception as exc:
        return ExportResult(
            success=False,
            error=f"Failed to build segment review withholding report: {exc}",
            warnings=export_warnings_with_data,
            issues=recording_data_issues,
        )

    # Write
    import csv as csv_mod
    target = Path(output_path)
    paths: list[str] = []
    issues: list[dict] = list(recording_data_issues) + list(segment_review_issues)
    format_outcomes: list[dict] = []

    from nova_research.segment_reports.schema import format_float as _fmt_float

    def _normalise_structured_export_value(v: Any) -> Any:
        if isinstance(v, np.generic):
            return _normalise_structured_export_value(v.item())
        if isinstance(v, np.ndarray):
            return _normalise_structured_export_value(v.tolist())
        if v is None or isinstance(v, (str, bool, int)):
            return v
        if isinstance(v, float):
            if not np.isfinite(v):
                return None
            return v
        if isinstance(v, dict):
            normalised: dict[str, Any] = {}
            for key, value in v.items():
                if not isinstance(key, str):
                    raise TypeError(
                        "Structured metric export values must use string "
                        f"dictionary keys; got {type(key).__name__}."
                    )
                normalised[key] = _normalise_structured_export_value(value)
            return normalised
        if isinstance(v, (list, tuple)):
            return [_normalise_structured_export_value(item) for item in v]
        if isinstance(v, set):
            items = [_normalise_structured_export_value(item) for item in v]
            return sorted(
                items,
                key=lambda item: json.dumps(
                    item,
                    sort_keys=True,
                    allow_nan=False,
                ),
            )
        raise TypeError(
            "Unsupported structured metric export value "
            f"{type(v).__name__}."
        )

    def _format_value(v: Any, col: str) -> Any:
        """Apply metric-aware formatting consistent with single-session exports."""
        if v is None:
            return ""
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, float):
            return _fmt_float(v, column_name=col)
        if isinstance(v, (dict, list, tuple, set, np.ndarray)):
            structured = _normalise_structured_export_value(v)
            return json.dumps(structured, sort_keys=True, allow_nan=False)
        return v

    try:
        if file_format == "csv":
            target = target.with_suffix(".csv")
            # Union all row keys for complete fieldnames
            all_keys: list[str] = []
            seen_keys: set[str] = set()
            for row_data in rows:
                for k in row_data.keys():
                    if k not in seen_keys:
                        all_keys.append(k)
                        seen_keys.add(k)

            import tempfile
            import os
            fd, tmp_path = tempfile.mkstemp(
                dir=str(target.parent), suffix=".tmp", prefix="nova_",
            )
            try:
                with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
                    # Sanitize header keys and cell values against CSV injection
                    safe_keys = [str(_csv_safe(k)) for k in all_keys]
                    writer = csv_mod.DictWriter(
                        f, fieldnames=safe_keys, extrasaction="ignore",
                    )
                    writer.writeheader()
                    for row_data in rows:
                        safe_row = {
                            str(_csv_safe(k)): _csv_safe(_format_value(v, k))
                            for k, v in row_data.items()
                        }
                        writer.writerow(safe_row)
                from nova_services.export_service import _safe_replace
                _safe_replace(tmp_path, str(target))
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            paths.append(str(target))
            format_outcomes.append({"format": "csv", "status": "ok", "path": str(target)})
        elif file_format == "xlsx":
            target = target.with_suffix(".xlsx")
            try:
                import openpyxl
                wb = openpyxl.Workbook()
                ws = wb.active
                # Union all row keys for complete headers
                headers_set: set[str] = set()
                headers: list[str] = []
                for rd in rows:
                    for k in rd.keys():
                        if k not in headers_set:
                            headers.append(k)
                            headers_set.add(k)
                ws.append([str(_csv_safe(h)) for h in headers])
                for row_data in rows:
                    ws.append([_csv_safe(_format_value(row_data.get(h), h)) for h in headers])
                wb.save(str(target))
                paths.append(str(target))
                format_outcomes.append({"format": "xlsx", "status": "ok", "path": str(target)})
            except ImportError:
                issues.append({
                    "severity": "error",
                    "category": "write_failure",
                    "message": "openpyxl not installed for XLSX export.",
                })
        elif file_format == "sav":
            target = target.with_suffix(".sav")
            try:
                from nova_services.export_service import export_sav_bulk
                export_sav_bulk(rows, str(target))
                paths.append(str(target))
                format_outcomes.append({"format": "sav", "status": "ok", "path": str(target)})
            except ImportError:
                issues.append({
                    "severity": "error",
                    "category": "write_failure",
                    "message": "pyreadstat not installed for SPSS export.",
                })
        else:
            issues.append({
                "severity": "error",
                "category": "write_failure",
                "message": f"Unsupported file format: {file_format!r}",
            })
    except Exception as exc:
        issues.append({
            "severity": "error",
            "category": "write_failure",
            "message": f"Failed to write {file_format}: {exc}",
        })

    # Write manifest sidecar
    manifest_path: str = ""
    data_hash: str = ""
    manifest_error: str | None = None
    if paths:
        try:
            from nova_services.export_service import (
                _record_export_file_integrity,
                build_export_manifest,
                compute_export_rows_data_hash,
                read_tabular_export_rows,
                write_export_manifest,
            )
            manifest_rows = read_tabular_export_rows(str(target))
            data_hash = compute_export_rows_data_hash(manifest_rows)
            _record_export_file_integrity(
                target,
                data_hash=data_hash,
                row_count=len(manifest_rows),
                artifact_format=file_format,
            )

            manifest = build_export_manifest(
                written_paths=paths,
                wide_rows=manifest_rows,
                export_options={
                    "scope": "study",
                    "export_format": export_format,
                    "long_row_organization": long_row_organization,
                    "file_format": file_format,
                },
                data_hash=data_hash,
                segment_processing_scope=(
                    _segment_processing_scope_for_study_export(
                        app_state,
                        analysis_cache,
                        export_warnings_with_data,
                    )
                ),
                validation_warnings=[
                    line for line in (
                        _format_study_export_issue(issue)
                        for issue in issues
                        if issue.get("severity") == "warning"
                    )
                    if line
                ],
                validation_issue_details=issues,
            )
            manifest_target = target.with_suffix(".manifest.json")
            write_export_manifest(manifest, str(manifest_target))
            manifest_path = str(manifest_target)
        except Exception as exc:
            message = (
                "Export data file(s) were written, but the manifest was not "
                f"written: {exc}"
            )
            manifest_error = message
            logger.warning("Failed to write export manifest: %s", exc)
            issues.append(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "manifest",
                    "message": message,
                }
            )

    _append_context_restore_warnings(app_state, export_warnings_with_data)
    warning_lines = list(export_warnings_with_data + gate.warnings)
    if manifest_error and manifest_error not in warning_lines:
        warning_lines.append(manifest_error)
    for issue in issues:
        if issue.get("severity") != "warning":
            continue
        line = _format_study_export_issue(issue)
        if line and line not in warning_lines:
            warning_lines.append(line)

    success = bool(paths) and manifest_error is None
    if success:
        _mark_export_completed(app_state, action="export_study_merged")

    return ExportResult(
        success=success,
        error=manifest_error,
        paths=paths,
        manifest_path=manifest_path,
        row_count=len(rows),
        data_hash=data_hash,
        warnings=warning_lines,
        issues=issues,
        format_outcomes=format_outcomes,
    )


def inspect_export_summary(
    export_result: ExportResult,
) -> ExportSummaryResult:
    """Build a human-readable summary from an export result.

    Used by the planner to reason about export outcomes.

    Parameters
    ----------
    export_result : ExportResult
        Result from ``export_session()`` or ``export_study_merged()``.

    Returns
    -------
    ExportSummaryResult
    """
    import os

    if not export_result.success:
        return ExportSummaryResult(
            success=True,
            summary={
                "status": "failed",
                "error": export_result.error,
            },
        )

    file_info = []
    for p in export_result.paths:
        size = 0
        try:
            size = os.path.getsize(p)
        except OSError as exc:
            logger.debug("Cannot stat export file %s: %s", p, exc)
        file_info.append({
            "path": p,
            "size_bytes": size,
            "exists": os.path.isfile(p),
        })

    summary = {
        "status": "success",
        "row_count": export_result.row_count,
        "file_count": len(export_result.paths),
        "files": file_info,
        "data_hash": export_result.data_hash or None,
        "warnings": export_result.warnings,
        "issues": export_result.issues,
        "format_outcomes": export_result.format_outcomes,
    }

    return ExportSummaryResult(success=True, summary=summary)


# ── Phase 5: Correction actions ──────────────────────────────────────────


@dataclass
class EditBeatResult:
    """Result of an exclude/include beat operation."""

    success: bool
    error: str | None = None
    signal_name: str = ""
    edit_count: int = 0
    new_burden_pct: float | None = None


@dataclass
class CorrectionCompareResult:
    """Result of a headless correction sandbox comparison."""

    success: bool
    error: str | None = None
    signal_name: str = ""
    original_burden_pct: float = 0.0
    candidate_burden_pct: float = 0.0
    settings_changed: dict = field(default_factory=dict)
    recommendation: str = ""  # "accept", "reject", "escalate"


@dataclass
class RollbackResult:
    """Result of a rollback (undo) operation."""

    success: bool
    error: str | None = None
    edits_undone: int = 0


def _recompute_burden_pct(signal, signal_name: str, app_state) -> float:
    """Recompute and update burden pct_removed after a manual edit."""
    import numpy as np
    from nova_services.detection import compute_artifact_burden

    orig = np.asarray(signal.y_original, dtype=float).reshape(-1)
    cleaned = np.asarray(signal.y_cleaned, dtype=float).reshape(-1)
    n_values = min(len(orig), len(cleaned))
    if n_values <= 0:
        stats = {
            "pct_removed": 0.0,
            "pct_interpolated": 0.0,
            "max_gap_sec": 0.0,
            "max_gap_beats": 0,
        }
    else:
        time_values = np.asarray(
            getattr(signal, "x_time_sec", []),
            dtype=float,
        ).reshape(-1)
        stats = compute_artifact_burden(
            orig[:n_values],
            cleaned[:n_values],
            time_values[:n_values],
        )

    burden = dict(app_state.burden_stats or {})
    entry = burden.get(signal_name, {})
    if not isinstance(entry, dict):
        entry = {}
    entry.update(stats)
    entry["outlier_beats"] = int(
        np.sum(np.isnan(cleaned[:n_values]) & np.isfinite(orig[:n_values]))
    )
    burden[signal_name] = entry
    app_state.burden_stats = burden
    return round(float(entry.get("pct_removed", 0.0) or 0.0), 2)


def _sync_outlier_flags_dict(app_state, signal_name: str, indices, *, finapres_decisions=None) -> None:
    """Sync the per-signal outlier_flags array into the app_state dict.

    The app_state.outlier_flags dict is the authoritative source for
    persistence and plotting.  After modifying signal.outlier_flags
    directly, this dict must be updated to stay in sync.
    """
    signal = app_state.resolve_native_signal(signal_name)
    if signal is None or signal.outlier_flags is None:
        return
    flags = dict(getattr(app_state, "outlier_flags", None) or {})
    flags[signal_name] = signal.outlier_flags
    app_state.outlier_flags = flags
    session = getattr(app_state, "native_session_signals", None)
    study = getattr(session, "_nova_finapres_study", None)
    if study is not None:
        from nova_desktop.finapres_review_state import record_study_edits

        record_study_edits(
            study, app_state.active_recording, signal, indices,
            burden=app_state.burden_stats.get(signal_name),
            decisions=finapres_decisions,
        )


def _invalidate_downstream_after_edit(app_state, *, study=None) -> None:
    """Clear stale results and mark the analyses that must be rerun.

    Manual edits modify y_cleaned and outlier_flags, which invalidate
    downstream QC results (computed from y_original but used alongside
    outlier_flags) and segment statistics.  The planner must re-run
    ``run_qc`` and ``compute_segments`` after corrections. A transferred
    Finapres review which has yet to run device QC only needs new segments.
    """
    session = getattr(app_state, "native_session_signals", None)
    requires_qc_refresh = not uses_transferred_review_samples(app_state, session)
    if hasattr(app_state, "qc_results"):
        app_state.qc_results = {}
    if hasattr(app_state, "segment_results"):
        app_state.segment_results = []

    recording_id = str(getattr(app_state, "active_recording", "") or "")
    if not recording_id:
        return

    set_per_recording_qc = getattr(app_state, "set_per_recording_qc", None)
    if callable(set_per_recording_qc):
        set_per_recording_qc(recording_id, {})

    invalidate_cache = getattr(app_state, "invalidate_recording_analysis_cache", None)
    if callable(invalidate_cache):
        invalidate_cache(recording_id)

    if study is None:
        study = getattr(session, "_nova_finapres_study", None)
    analysis_state = getattr(study, "analysis_state", None)
    if isinstance(analysis_state, dict):
        per_recording = analysis_state.get("per_recording")
        persisted = per_recording.get(recording_id) if isinstance(per_recording, dict) else None
        if isinstance(persisted, dict):
            for key in ("qc_results", "segment_results", "segment_results_context"):
                persisted.pop(key, None)

    stale_fields = ["stale_segment_recordings"]
    if requires_qc_refresh:
        stale_fields.append("stale_qc_recordings")
    context = getattr(app_state, "context", None)
    for container in (context, analysis_state):
        if not isinstance(container, dict):
            continue
        for key in stale_fields:
            stale = {str(item) for item in (container.get(key) or ()) if str(item)}
            stale.add(recording_id)
            container[key] = sorted(stale)
    if isinstance(context, dict):
        study_dirty = getattr(app_state, "study_dirty", None)
        emit = getattr(study_dirty, "emit", None)
        if callable(emit):
            emit()


def _commit_beat_edit(app_state, signal_name, signal, indices, values, edit_type) -> EditBeatResult:
    """Apply a correction transaction and put its prior decisions on the undo stack."""
    from datetime import datetime

    import numpy as np

    from nova_desktop.finapres_review_state import apply_finapres_sample_edits, remember_finapres_decisions

    record = {
        "timestamp": datetime.now().isoformat(),
        "signal_name": signal_name,
        "edit_type": edit_type,
        "before": signal.y_cleaned[indices].copy(),
        "after": values,
        "indices": indices,
    }
    try:
        replayed = apply_finapres_sample_edits(app_state, signal_name, indices, values, edit_record=record)
    except ValueError as exc:
        return EditBeatResult(success=False, signal_name=signal_name, error=str(exc))

    if not replayed:
        remember_finapres_decisions(signal, record)
        signal.y_cleaned[indices] = values
        if signal.outlier_flags is None:
            signal.outlier_flags = np.isnan(signal.y_cleaned)
        signal.outlier_flags[indices] = np.isnan(values)
    app_state.apply_manual_edit(record)

    if replayed:
        pct = round(float(app_state.burden_stats[signal_name]["pct_removed"]), 2)
    else:
        pct = _recompute_burden_pct(signal, signal_name, app_state)
        _sync_outlier_flags_dict(app_state, signal_name, indices)
    _invalidate_downstream_after_edit(app_state)
    return EditBeatResult(success=True, signal_name=signal_name, edit_count=len(indices), new_burden_pct=pct)


def exclude_beats(
    app_state: Any,
    *,
    signal_name: str,
    indices: list[int],
) -> EditBeatResult:
    """Exclude specific beats (mark as outlier) on a signal.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    signal_name : str
        Signal alias to edit.
    indices : list[int]
        0-based indices into the signal's y_cleaned array.

    Returns
    -------
    EditBeatResult
    """
    import numpy as np

    signal = app_state.resolve_native_signal(signal_name)
    if signal is None:
        return EditBeatResult(
            success=False, error=f"Signal '{signal_name}' not found.",
        )
    if signal.y_cleaned is None:
        return EditBeatResult(
            success=False,
            error=f"Signal '{signal_name}' has no cleaned data. Run detection first.",
        )

    _MAX_EDIT_BEATS = 50

    n = len(signal.y_cleaned)
    # Deduplicate and filter to valid, non-already-excluded indices
    valid_indices = sorted(set(
        i for i in indices
        if 0 <= i < n and not np.isnan(signal.y_cleaned[i])
    ))
    if not valid_indices:
        return EditBeatResult(
            success=False,
            error=f"No valid non-excluded indices provided (signal length={n}).",
        )
    if len(valid_indices) > _MAX_EDIT_BEATS:
        return EditBeatResult(
            success=False,
            error=f"Too many indices ({len(valid_indices)}); max {_MAX_EDIT_BEATS} per call.",
        )

    idx_arr = np.array(valid_indices, dtype=int)
    after_vals = np.full(len(idx_arr), np.nan, dtype=signal.y_cleaned.dtype)
    return _commit_beat_edit(app_state, signal_name, signal, idx_arr, after_vals, "autonomy_exclude")


def include_beats(
    app_state: Any,
    *,
    signal_name: str,
    indices: list[int],
) -> EditBeatResult:
    """Include specific beats (restore from outlier) on a signal.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    signal_name : str
        Signal alias to edit.
    indices : list[int]
        0-based indices into the signal's y_cleaned array.

    Returns
    -------
    EditBeatResult
    """
    import numpy as np

    signal = app_state.resolve_native_signal(signal_name)
    if signal is None:
        return EditBeatResult(
            success=False, error=f"Signal '{signal_name}' not found.",
        )
    if signal.y_cleaned is None:
        return EditBeatResult(
            success=False,
            error=f"Signal '{signal_name}' has no cleaned data. Run detection first.",
        )

    _MAX_EDIT_BEATS = 50

    n = len(signal.y_cleaned)
    # Deduplicate and filter to valid, currently-excluded indices only
    valid_indices = sorted(set(
        i for i in indices
        if 0 <= i < n and np.isnan(signal.y_cleaned[i])
    ))
    if not valid_indices:
        return EditBeatResult(
            success=False,
            error=f"No valid excluded indices provided (signal length={n}).",
        )
    if len(valid_indices) > _MAX_EDIT_BEATS:
        return EditBeatResult(
            success=False,
            error=f"Too many indices ({len(valid_indices)}); max {_MAX_EDIT_BEATS} per call.",
        )

    idx_arr = np.array(valid_indices, dtype=int)
    after_vals = signal.y_original[idx_arr].copy()
    return _commit_beat_edit(app_state, signal_name, signal, idx_arr, after_vals, "autonomy_include")


def correction_sandbox_compare(
    app_state: Any,
    *,
    signal_name: str,
    candidate_settings: dict,
) -> CorrectionCompareResult:
    """Run a headless correction sandbox comparison.

    Compares current detection results with a candidate set of detection
    settings.  Returns burden comparison and a recommendation without
    modifying the live state.

    Parameters
    ----------
    app_state : DesktopAppState
        Live application state.
    signal_name : str
        Signal alias to compare.
    candidate_settings : dict
        Candidate detection settings (method, window, threshold, etc.).

    Returns
    -------
    CorrectionCompareResult
    """
    signal = app_state.resolve_native_signal(signal_name)
    if signal is None:
        return CorrectionCompareResult(
            success=False, error=f"Signal '{signal_name}' not found.",
        )

    # Get current burden
    burden_stats = app_state.burden_stats or {}
    current_burden = burden_stats.get(signal_name, {})
    original_pct = current_burden.get("pct_removed", 0.0)

    # Get current detection settings for comparison
    try:
        current_settings = app_state.get_signal_settings(signal_name, strict=True)
    except Exception as exc:
        return CorrectionCompareResult(
            success=False,
            error=(
                "Cannot resolve current detection settings for sandbox "
                f"comparison: {exc}"
            ),
        )

    if not isinstance(current_settings, dict):
        return CorrectionCompareResult(
            success=False,
            error=(
                "Current detection settings must be a dict for sandbox "
                f"comparison; got {type(current_settings).__name__}."
            ),
        )
    if not isinstance(candidate_settings, dict):
        return CorrectionCompareResult(
            success=False,
            error=(
                "Candidate detection settings must be a dict; got "
                f"{type(candidate_settings).__name__}."
            ),
        )
    if not candidate_settings:
        return CorrectionCompareResult(
            success=False,
            error=(
                "Candidate detection settings are empty. Provide at least "
                "one explicit setting to compare."
            ),
        )

    from nova_services.detection import FALLBACK_SETTINGS

    allowed_keys = set(FALLBACK_SETTINGS)
    unknown_keys = sorted(str(key) for key in candidate_settings if key not in allowed_keys)
    if unknown_keys:
        return CorrectionCompareResult(
            success=False,
            error=(
                "Candidate detection settings contain unknown key(s): "
                + ", ".join(unknown_keys)
            ),
        )

    missing_current = sorted(key for key in FALLBACK_SETTINGS if key not in current_settings)
    if missing_current:
        return CorrectionCompareResult(
            success=False,
            error=(
                "Current detection settings are incomplete for sandbox "
                "comparison; missing key(s): "
                + ", ".join(missing_current)
            ),
        )

    full_candidate = dict(current_settings)
    full_candidate.update(candidate_settings)

    try:
        missing_candidate = [
            key for key in FALLBACK_SETTINGS if key not in full_candidate
        ]
        if missing_candidate:
            raise ValueError(
                "candidate settings missing key(s): "
                + ", ".join(sorted(missing_candidate))
            )
    except Exception as exc:
        return CorrectionCompareResult(
            success=False,
            error=f"Invalid candidate settings: {exc}",
        )

    # Run detection with candidate settings on a copy
    from nova_services.detection import detect_signal_series
    try:
        result = detect_signal_series(signal, full_candidate)
    except Exception as exc:
        return CorrectionCompareResult(
            success=False,
            error=f"Detection failed with candidate settings: {exc}",
        )

    candidate_pct = result.burden.get("pct_removed", 0.0)

    # Determine what changed
    settings_changed = {}
    for key in FALLBACK_SETTINGS:
        old_val = current_settings.get(key)
        new_val = full_candidate.get(key)
        if old_val != new_val:
            settings_changed[key] = {"old": old_val, "new": new_val}

    # Recommendation heuristic
    if candidate_pct > 50:
        recommendation = "reject"
    elif abs(candidate_pct - original_pct) < 0.5:
        recommendation = "reject"  # no meaningful change
    elif candidate_pct < original_pct:
        recommendation = "accept"  # fewer outliers removed
    elif candidate_pct <= 20:
        recommendation = "accept"
    else:
        recommendation = "escalate"

    return CorrectionCompareResult(
        success=True,
        signal_name=signal_name,
        original_burden_pct=round(original_pct, 2),
        candidate_burden_pct=round(candidate_pct, 2),
        settings_changed=settings_changed,
        recommendation=recommendation,
    )


_ROLLBACK_EDIT_TYPES = frozenset({
    "autonomy_exclude", "autonomy_include", "point",
})


def rollback_last_edit(
    app_state: Any,
) -> RollbackResult:
    """Undo the most recent manual edit.

    Supports edit types: autonomy_exclude, autonomy_include, point.

    Returns
    -------
    RollbackResult
    """
    import numpy as np

    # Peek at the top of the undo stack *before* popping so that
    # validation failures don't orphan the record on the redo stack.
    undo_stack = getattr(app_state, "_manual_edits_undo", [])
    if not undo_stack:
        return RollbackResult(
            success=False, error="Nothing to undo.",
        )

    record = undo_stack[-1]  # peek, don't pop yet

    edit_type = record.get("edit_type", "")
    signal_name = record.get("signal_name", "")
    indices = record.get("indices")
    before_vals = record.get("before")

    if edit_type not in _ROLLBACK_EDIT_TYPES:
        logger.warning(
            "rollback_last_edit: unsupported edit_type '%s' — "
            "edit remains on undo stack.",
            edit_type,
        )
        return RollbackResult(
            success=False,
            error=f"Unsupported edit type for rollback: '{edit_type}'.",
            edits_undone=0,
        )

    if not signal_name or indices is None or before_vals is None:
        return RollbackResult(
            success=False,
            error="Incomplete edit record — missing signal_name, indices, or before values.",
            edits_undone=0,
        )

    signal = app_state.resolve_native_signal(signal_name)
    if signal is None or signal.y_cleaned is None:
        return RollbackResult(
            success=False,
            error=f"Signal '{signal_name}' not available for rollback.",
            edits_undone=0,
        )

    from nova_desktop.finapres_review_state import apply_finapres_sample_edits

    idx_arr = np.asarray(indices, dtype=int)
    decisions = record.get("before_finapres_decisions")
    try:
        replayed = apply_finapres_sample_edits(
            app_state, signal_name, idx_arr, before_vals,
            decisions=decisions, legacy_recipe=record.get("before_finapres_legacy_recipe"),
        )
    except ValueError as exc:
        return RollbackResult(success=False, error=str(exc))

    app_state.undo_edit()

    if not replayed:
        signal.y_cleaned[idx_arr] = before_vals
        if signal.outlier_flags is not None:
            signal.outlier_flags[idx_arr] = np.isnan(before_vals)
        _recompute_burden_pct(signal, signal_name, app_state)
        _sync_outlier_flags_dict(app_state, signal_name, idx_arr, finapres_decisions=decisions)
    _invalidate_downstream_after_edit(app_state)

    return RollbackResult(success=True, edits_undone=1)


# ── Phase 6: Post-export inspection ──────────────────────────────────


@dataclass
class ArtifactInspectionResult:
    """Result of inspecting written export artifacts."""

    success: bool
    error: str | None = None
    files: list[dict] = field(default_factory=list)
    total_size_bytes: int = 0
    total_rows: int = 0
    manifest_valid: bool = False
    issues: list[str] = field(default_factory=list)
    summary: str = ""


def inspect_written_export_artifacts(
    export_path: str,
    *,
    allowed_roots: list[str] | None = None,
) -> ArtifactInspectionResult:
    """Read back exported files and validate structure/completeness.

    Checks:
    - Path confinement (no traversal or null bytes)
    - File existence and size
    - CSV/XLSX row counts and column headers
    - Manifest sidecar consistency (SHA-256 hash)
    """
    import hashlib
    import os

    export_path = os.path.normpath(export_path)

    # Path confinement check
    path_error = _validate_read_path(export_path, allowed_roots=allowed_roots)
    if path_error:
        return ArtifactInspectionResult(
            success=False,
            error=f"Path confinement violation: {path_error}",
        )

    if not os.path.exists(export_path):
        return ArtifactInspectionResult(
            success=False,
            error=f"Export path does not exist: {export_path}",
        )

    files_info: list[dict] = []
    issues: list[str] = []
    total_size = 0
    total_rows = 0
    manifest_valid = False

    # Collect files (path may be dir or single file)
    _MAX_INSPECT_FILES = 500
    def _is_internal_lock_file(path: str) -> bool:
        name = os.path.basename(path)
        return name.startswith(".") and name.endswith(".lock")

    if os.path.isdir(export_path):
        file_paths = []
        for root, _dirs, filenames in os.walk(export_path, followlinks=False):
            for fn in filenames:
                fp = os.path.join(root, fn)
                if os.path.islink(fp) or _is_internal_lock_file(fp):
                    continue  # skip symlinks
                file_paths.append(fp)
                if len(file_paths) >= _MAX_INSPECT_FILES:
                    break
            if len(file_paths) >= _MAX_INSPECT_FILES:
                issues.append(
                    f"File count limit ({_MAX_INSPECT_FILES}) reached; "
                    f"inspection may be incomplete."
                )
                break
        file_paths.sort(key=lambda path: os.path.normcase(os.path.normpath(path)))
    else:
        file_paths = [] if _is_internal_lock_file(export_path) else [export_path]
        if file_paths and not export_path.endswith(".json"):
            exported_file = Path(export_path)
            sidecar_candidates = (
                exported_file.with_suffix(".manifest.json"),
                exported_file.parent / f"{exported_file.stem}_manifest.json",
                exported_file.parent / "export_manifest.json",
            )
            for candidate in sidecar_candidates:
                candidate_text = str(candidate)
                if (
                    candidate.is_file()
                    and not candidate.is_symlink()
                    and candidate_text not in file_paths
                ):
                    file_paths.append(candidate_text)

    manifest_data = None
    all_manifest_paths = [
        path
        for path in file_paths
        if (
            path.endswith((".manifest.json", "_manifest.json"))
            or os.path.basename(path) == "export_manifest.json"
        )
    ]
    manifest_paths = list(all_manifest_paths)
    if os.path.isdir(export_path) and manifest_paths:
        manifest_depths = {
            path: len(Path(os.path.relpath(path, export_path)).parts) - 1
            for path in manifest_paths
        }
        minimum_depth = min(manifest_depths.values())
        # A unique shallowest manifest governs the inspected export root.
        # Nested run-bundle/input manifests are auxiliary and can neither
        # shadow nor nondeterministically replace that authority.
        manifest_paths = [
            path
            for path in manifest_paths
            if manifest_depths[path] == minimum_depth
        ]
    manifest_seen = bool(manifest_paths)
    manifest_ambiguous = len(manifest_paths) > 1
    authoritative_manifest_path = (
        manifest_paths[0]
        if len(manifest_paths) == 1
        else None
    )
    manifest_parse_failed = False
    if manifest_ambiguous:
        listed = ", ".join(
            os.path.relpath(path, export_path)
            if os.path.isdir(export_path)
            else path
            for path in manifest_paths[:8]
        )
        if len(manifest_paths) > 8:
            listed += f", +{len(manifest_paths) - 8} more"
        issues.append(
            "Ambiguous export authority: multiple manifest sidecars were "
            f"found in the inspected scope ({listed}). Inspection failed "
            "closed because no filesystem traversal order may choose which "
            "manifest governs the artifacts."
        )
    export_root = (
        os.path.abspath(export_path)
        if os.path.isdir(export_path)
        else os.path.abspath(os.path.dirname(export_path) or ".")
    )
    tabular_logical_hashes: dict[str, str] = {}
    csv_embedded_hashes: dict[str, str] = {}
    csv_hash_failed = False

    def _path_compare_keys(path_value: Any) -> set[str]:
        raw = str(path_value or "").strip()
        if not raw:
            return set()
        values = [raw, os.path.normpath(raw)]
        try:
            values.append(os.path.abspath(raw))
        except (OSError, ValueError):
            pass
        if not os.path.isabs(raw):
            for base in (os.getcwd(), export_root):
                try:
                    values.append(os.path.abspath(os.path.join(base, raw)))
                except (OSError, ValueError):
                    pass
        try:
            abs_raw = os.path.abspath(raw)
            values.append(os.path.relpath(abs_raw, os.getcwd()))
            values.append(os.path.relpath(abs_raw, export_root))
        except (OSError, ValueError):
            pass
        return {
            os.path.normcase(os.path.normpath(str(value)))
            for value in values
            if str(value or "").strip()
        }

    for fp in file_paths:
        try:
            size = os.path.getsize(fp)
        except OSError as exc:
            issues.append(f"Cannot read {fp}: {exc}")
            continue

        total_size += size
        info: dict = {
            "path": fp,
            "size_bytes": size,
            "extension": os.path.splitext(fp)[1].lower(),
        }

        if (
            fp.endswith((".manifest.json", "_manifest.json"))
            or os.path.basename(fp) == "export_manifest.json"
        ):
            info["type"] = (
                "manifest"
                if fp == authoritative_manifest_path
                else "auxiliary_manifest"
            )
            if fp == authoritative_manifest_path and not manifest_ambiguous:
                try:
                    import json
                    with open(fp, encoding="utf-8") as f:
                        manifest_data = json.load(f)
                except (json.JSONDecodeError, OSError) as exc:
                    manifest_parse_failed = True
                    issues.append(f"Manifest parse error: {exc}")

        elif fp.endswith(".csv"):
            try:
                from nova_services.export_service import (
                    compute_serialized_export_rows_data_hash,
                    read_export_csv_rows,
                )

                rows, embedded_hash, csv_delimiter = read_export_csv_rows(fp)
                header = list(rows[0].keys()) if rows else []
                row_count = len(rows)
                logical_hash = compute_serialized_export_rows_data_hash(rows)
                info["columns"] = len(header)
                info["column_names_sample"] = header[:10]
                info["row_count"] = row_count
                info["delimiter"] = csv_delimiter
                info["logical_data_hash"] = logical_hash
                total_rows += row_count
                info["type"] = "csv"
                tabular_logical_hashes[fp] = logical_hash
                if embedded_hash:
                    info["embedded_data_hash"] = embedded_hash
                    csv_embedded_hashes[fp] = embedded_hash
                    if embedded_hash != logical_hash:
                        csv_hash_failed = True
                        issues.append(
                            f"CSV Data_Hash mismatch for {fp}: expected "
                            f"{embedded_hash}, recomputed {logical_hash}"
                        )
            except Exception as exc:
                issues.append(f"CSV read error {fp}: {exc}")

        elif fp.endswith(".xlsx"):
            info["type"] = "xlsx"
            if size < 100:
                issues.append(f"XLSX file suspiciously small: {fp} ({size} bytes)")
            try:
                from nova_services.export_service import (
                    compute_serialized_export_rows_data_hash,
                    read_tabular_export_rows,
                )

                rows = read_tabular_export_rows(fp)
                logical_hash = compute_serialized_export_rows_data_hash(rows)
                info["row_count"] = len(rows)
                info["logical_data_hash"] = logical_hash
                tabular_logical_hashes[fp] = logical_hash
                total_rows += len(rows)
            except Exception as exc:
                issues.append(f"XLSX readback error {fp}: {exc}")

        elif fp.endswith(".sav"):
            info["type"] = "sav"
            if size == 0:
                issues.append(f"SPSS file is empty: {fp}")
            try:
                from nova_services.export_service import (
                    compute_serialized_export_rows_data_hash,
                    read_tabular_export_rows,
                )

                rows = read_tabular_export_rows(fp)
                logical_hash = compute_serialized_export_rows_data_hash(rows)
                info["row_count"] = len(rows)
                info["logical_data_hash"] = logical_hash
                tabular_logical_hashes[fp] = logical_hash
                total_rows += len(rows)
            except Exception as exc:
                issues.append(f"SPSS readback error {fp}: {exc}")

        elif fp.endswith(".parquet"):
            info["type"] = "parquet"
            if size == 0:
                issues.append(f"Parquet file is empty: {fp}")

        files_info.append(info)

    # Manifest validation
    if manifest_data is not None:
        # Prefer per-file SHA-256 hashes (added alongside the data_hash
        # fix — data_hash covers JSON row data, not file bytes).
        file_hashes = manifest_data.get("file_hashes")
        if file_hashes and isinstance(file_hashes, dict):
            # Every declared artifact is part of the integrity boundary, not
            # only tables.  Provenance/config JSON must fail verification when
            # its bytes no longer match the manifest too.
            actual_by_compare_key: dict[str, list[str]] = {}
            for info in files_info:
                actual_path = str(info.get("path", "") or "")
                if not actual_path:
                    continue
                for compare_key in _path_compare_keys(actual_path):
                    actual_by_compare_key.setdefault(compare_key, []).append(
                        actual_path
                    )
            _hash_checked = 0
            _hash_failed = False
            for declared_path, expected_value in file_hashes.items():
                matches = {
                    actual
                    for compare_key in _path_compare_keys(declared_path)
                    for actual in actual_by_compare_key.get(compare_key, [])
                }
                if not matches:
                    continue
                if len(matches) > 1:
                    _hash_failed = True
                    issues.append(
                        "Manifest hash path resolves ambiguously inside the "
                        f"inspected scope: {declared_path} -> {sorted(matches)}"
                    )
                    continue
                fp = next(iter(matches))
                expected_fh = str(expected_value or "").strip().lower()
                if (
                    len(expected_fh) != 64
                    or any(char not in "0123456789abcdef" for char in expected_fh)
                ):
                    _hash_failed = True
                    issues.append(
                        "Manifest SHA-256 value is malformed for "
                        f"{declared_path}: {expected_value!r}"
                    )
                    continue
                _hash_checked += 1
                try:
                    sha = hashlib.sha256()
                    with open(fp, "rb") as fh:
                        for chunk in iter(lambda: fh.read(8192), b""):
                            sha.update(chunk)
                    computed_fh = sha.hexdigest()
                    if computed_fh != expected_fh:
                        _hash_failed = True
                        issues.append(
                            f"SHA-256 mismatch for {fp}: "
                            f"expected {expected_fh}, got {computed_fh}"
                        )
                except OSError as exc:
                    _hash_failed = True
                    issues.append(
                        f"Cannot read file for hash verification: {exc}"
                    )
            if _hash_checked == len(file_hashes) and not _hash_failed:
                manifest_valid = True
            else:
                manifest_valid = False
                issues.append(
                    "Manifest file_hashes could not be verified completely: "
                    f"checked {_hash_checked} of {len(file_hashes)} declared "
                    "artifacts."
                )
        else:
            # Legacy manifests only have data_hash (truncated SHA-256 of
            # JSON row data).  We cannot recompute from file bytes, so
            # validate structurally.
            expected_hash = manifest_data.get("data_hash", "")
            if expected_hash and expected_hash != "N/A":
                if all(c in "0123456789abcdef" for c in expected_hash):
                    manifest_valid = True
                else:
                    issues.append(
                        f"Manifest data_hash is malformed: {expected_hash!r}"
                    )
            else:
                issues.append("Manifest has no verifiable hash fields.")

        expected_data_hash = str(manifest_data.get("data_hash", "") or "")
        if expected_data_hash and expected_data_hash != "N/A" and csv_embedded_hashes:
            matching_csvs = [
                path
                for path, embedded in csv_embedded_hashes.items()
                if embedded == expected_data_hash
            ]
            if not matching_csvs:
                manifest_valid = False
                issues.append(
                    "Manifest canonical data_hash does not match any CSV "
                    f"Data_Hash header: manifest={expected_data_hash}, "
                    f"csv={csv_embedded_hashes}"
                )
        if csv_hash_failed:
            manifest_valid = False

        declared_files = [
            str(path).strip()
            for path in (manifest_data.get("written_files") or [])
            if str(path).strip()
        ]
        actual_files = [str(info.get("path", "")) for info in files_info]

        def _path_declared(actual: str, declared: str) -> bool:
            return bool(
                _path_compare_keys(actual) & _path_compare_keys(declared)
            )

        coverage_failed = False
        for declared in declared_files:
            if not any(_path_declared(actual, declared) for actual in actual_files):
                coverage_failed = True
                issues.append(
                    f"Manifest-declared artifact is missing from inspected "
                    f"scope: {declared}"
                )

        actual_tabular = [
            str(info.get("path", ""))
            for info in files_info
            if info.get("type") in {"csv", "xlsx", "sav", "parquet"}
        ]
        for actual in actual_tabular:
            if not any(_path_declared(actual, declared) for declared in declared_files):
                coverage_failed = True
                issues.append(
                    "Undeclared tabular artifact found in export scope: "
                    f"{actual}"
                )

        file_hashes = manifest_data.get("file_hashes")
        if isinstance(file_hashes, dict):
            for declared_hash_path in file_hashes:
                if not any(
                    _path_declared(actual, str(declared_hash_path))
                    for actual in actual_files
                ):
                    coverage_failed = True
                    issues.append(
                        "Manifest file_hashes entry has no inspected artifact: "
                        f"{declared_hash_path}"
                    )
            for actual in actual_tabular:
                if not any(
                    _path_declared(actual, str(declared_hash_path))
                    for declared_hash_path in file_hashes
                ):
                    coverage_failed = True
                    issues.append(
                        "Manifest has no file_hashes entry for tabular "
                        f"artifact: {actual}"
                    )
        elif actual_tabular:
            coverage_failed = True
            issues.append(
                "Manifest has no per-file SHA-256 map. Every inspected "
                "tabular artifact must have a file_hashes entry."
            )

        logical_hashes = manifest_data.get("logical_data_hashes")
        if isinstance(logical_hashes, dict):
            for actual, actual_hash in tabular_logical_hashes.items():
                expected_logical = next(
                    (
                        str(expected)
                        for declared, expected in logical_hashes.items()
                        if _path_declared(actual, str(declared))
                    ),
                    "",
                )
                if not expected_logical:
                    coverage_failed = True
                    issues.append(
                        "Manifest has no logical_data_hashes entry for "
                        f"tabular artifact: {actual}"
                    )
                elif expected_logical != actual_hash:
                    coverage_failed = True
                    issues.append(
                        f"Logical data hash mismatch for {actual}: expected "
                        f"{expected_logical}, got {actual_hash}"
                    )
            for declared_logical in logical_hashes:
                if not any(
                    _path_declared(actual, str(declared_logical))
                    for actual in actual_tabular
                ):
                    coverage_failed = True
                    issues.append(
                        "Manifest logical_data_hashes entry has no inspected "
                        f"tabular artifact: {declared_logical}"
                    )
        elif actual_tabular:
            coverage_failed = True
            issues.append(
                "Manifest has no logical_data_hashes map. Every inspected "
                "CSV/XLSX/SAV artifact must have a canonical readback hash."
            )

        if coverage_failed:
            manifest_valid = False
    elif not manifest_seen:
        issues.append("No .manifest.json sidecar found.")

    if not files_info:
        issues.append("No files found at export path.")

    summary_parts = [
        f"{len(files_info)} files, {total_size:,} bytes total",
        f"{total_rows} data rows across inspected tabular files",
    ]
    if manifest_valid:
        summary_parts.append("Manifest sidecar present and valid")
    if issues:
        summary_parts.append(f"{len(issues)} issue(s) found")

    # Scientific integrity verification requires both readable data and one
    # unambiguous, fully verified Physiogazing manifest.  Readability alone is
    # reported in ``files``/``issues`` but cannot be a successful audit.
    has_data_files = any(
        f.get("type") in ("csv", "xlsx", "sav", "parquet")
        for f in files_info
    )
    manifest_failed = manifest_seen and (
        manifest_ambiguous or manifest_parse_failed or not manifest_valid
    )
    integrity_verified = bool(
        manifest_seen
        and not manifest_failed
        and manifest_valid
        and not csv_hash_failed
    )
    return ArtifactInspectionResult(
        success=has_data_files and integrity_verified,
        error=(
            None
            if has_data_files and integrity_verified
            else "Export integrity verification failed; see issues for details."
        ),
        files=files_info,
        total_size_bytes=total_size,
        total_rows=total_rows,
        manifest_valid=manifest_valid,
        issues=issues,
        summary="; ".join(summary_parts),
    )


@dataclass
class RunComparisonResult:
    """Result of comparing two run outcomes."""

    success: bool
    error: str | None = None
    current_success_rate: float = 0.0
    previous_success_rate: float = 0.0
    improved: bool = False
    comparison: dict = field(default_factory=dict)


def compare_run_to_previous_run(
    current_outcomes: dict,
    previous_journal: Any,
) -> RunComparisonResult:
    """Compare current run outcomes to a previous run.

    Parameters
    ----------
    current_outcomes : dict
        StudyRunResult.to_dict() from the current run.
    previous_journal : RunJournal
        Journal from the previous run.
    """
    if previous_journal is None:
        return RunComparisonResult(
            success=False,
            error="No previous run found for comparison.",
        )

    current_summary = current_outcomes.get("summary", {})
    current_total = current_summary.get("total_recordings", 0)
    current_success = current_summary.get("analyzed", 0)
    current_rate = current_success / current_total if current_total > 0 else 0.0

    # Extract previous success rate from journal
    prev_rate = 0.0
    prev_rate_found = False
    for entry in reversed(previous_journal.entries):
        if entry.event_type == "outcome" and "succeeded" in entry.content:
            # Parse "X/Y succeeded (Z%)" format
            import re
            match = re.search(r"(\d+)/(\d+)\s+succeeded", entry.content)
            if match:
                prev_s, prev_t = int(match.group(1)), int(match.group(2))
                prev_rate = prev_s / prev_t if prev_t > 0 else 0.0
                prev_rate_found = True
                break

    if not prev_rate_found:
        logger.warning(
            "Previous journal %s has no parseable outcome entries; "
            "treating as 0%% success.",
            previous_journal.run_id,
        )

    improved = current_rate > prev_rate
    comparison = {
        "current_success_rate": round(current_rate, 3),
        "previous_success_rate": round(prev_rate, 3),
        "improvement": round(current_rate - prev_rate, 3),
        "current_total": current_total,
        "current_successes": current_success,
        "previous_outcome": previous_journal.outcome,
        "previous_run_id": previous_journal.run_id,
    }

    return RunComparisonResult(
        success=True,
        current_success_rate=current_rate,
        previous_success_rate=prev_rate,
        improved=improved,
        comparison=comparison,
    )


# ── Phase 6: Re-iteration support ───────────────────────────────────


def reopen_recording_for_retry(
    app_state: Any,
    recording_id: str,
    preserve_tier1: bool = True,
    *,
    study: Any | None = None,
) -> bool:
    """Reset a recording's analysis state for re-analysis.

    Clears detection, QC, review, and segment state back to post-load
    (or post-Tier1 if preserve_tier1 is True).

    Note: This clears the *active* state on app_state, so it can only
    be called when the target recording is the currently-loaded one.
    The precondition is enforced here — not just by the callers — so no
    dispatcher can wipe the loaded recording's analysis state on behalf
    of a different target.

    Returns True on success.
    """
    from nova_desktop.app_state import DesktopStage

    active_recording = str(
        getattr(app_state, "active_recording", "") or ""
    ).strip()
    if str(recording_id).strip() != active_recording:
        raise ValueError(
            "reopen_recording_for_retry clears the loaded recording's live "
            f"analysis state; target '{recording_id}' is not the active "
            f"recording ('{active_recording}'). Load the target recording "
            "first."
        )

    # Clear detection burden and outlier flags
    app_state.burden_stats = {}
    app_state.outlier_flags = {}

    # Clear QC (use property setter to emit signals)
    app_state.qc_results = {}

    # Clear segments (use property setter to emit signals)
    app_state.segment_results = []

    # Reset review state for this recording (use setters to emit signals)
    if hasattr(app_state, "init_signal_review"):
        app_state.init_signal_review([])
    else:
        app_state._signal_review = {}
    if isinstance(getattr(app_state, "_recording_review", None), dict):
        app_state._recording_review.pop(recording_id, None)
    context = getattr(app_state, "context", None)
    if isinstance(context, dict):
        saved_signal_reviews = context.get("session_signal_reviews")
        if isinstance(saved_signal_reviews, dict):
            saved_signal_reviews.pop(recording_id, None)
        for stale_key in ("stale_segment_recordings", "stale_qc_recordings"):
            stale_recordings = {
                str(value)
                for value in context.get(stale_key, [])
                if str(value)
            }
            stale_recordings.add(str(recording_id))
            context[stale_key] = sorted(stale_recordings)
    segment_reviews = getattr(app_state, "_segment_signal_reviews", None)
    if isinstance(segment_reviews, dict):
        segment_reviews.pop(recording_id, None)

    # Clear manual edits (no setters exist, direct assignment is correct)
    app_state._manual_edits_undo = []
    app_state._manual_edits_redo = []

    # Invalidate the recording cache so load_recording gets a fresh copy
    # (otherwise stale corrections from the previous attempt survive)
    if hasattr(app_state, "invalidate_cached_recording"):
        app_state.invalidate_cached_recording(recording_id)

    # Reset stage
    if preserve_tier1:
        # Tier 1 completion is tracked via context["tier1_result"]
        ctx = getattr(app_state, "context", None) or {}
        tier1_done = ctx.get("tier1_result") is not None
        if tier1_done:
            app_state.stage = DesktopStage.PREPROCESS
        else:
            logger.warning(
                "preserve_tier1=True but Tier 1 was not completed for %s; "
                "resetting to UPLOAD",
                recording_id,
            )
            app_state.stage = DesktopStage.UPLOAD
    else:
        app_state.stage = DesktopStage.UPLOAD

    # Clear per-recording cached state for this recording
    for cache_attr in (
        "_per_recording_burden_stats",
        "_per_recording_qc",
        "_per_recording_undo",
        "_per_recording_redo",
    ):
        cache = getattr(app_state, cache_attr, None)
        if cache and isinstance(cache, dict) and recording_id in cache:
            del cache[recording_id]

    # A headless or study-level preview may fall back to persisted analysis
    # state when live state is empty. Invalidate that copy in the same
    # transaction so reopening cannot continue to look export-ready.
    analysis_state = getattr(study, "analysis_state", None)
    if isinstance(analysis_state, dict):
        for stale_key in ("stale_segment_recordings", "stale_qc_recordings"):
            stale_recordings = {
                str(value)
                for value in analysis_state.get(stale_key, [])
                if str(value)
            }
            stale_recordings.add(str(recording_id))
            analysis_state[stale_key] = sorted(stale_recordings)
        for review_key in (
            "recording_review",
            "session_signal_reviews",
            "segment_signal_reviews",
        ):
            persisted_reviews = analysis_state.get(review_key)
            if isinstance(persisted_reviews, dict):
                persisted_reviews.pop(recording_id, None)
        per_recording = analysis_state.get("per_recording")
        if isinstance(per_recording, dict):
            persisted_recording = per_recording.get(recording_id)
            if isinstance(persisted_recording, dict):
                for stale_key in (
                    "review_status",
                    "signal_reviews",
                    "segment_signal_reviews",
                    "qc_results",
                    "segment_results",
                ):
                    persisted_recording.pop(stale_key, None)
        study_dirty = getattr(app_state, "study_dirty", None)
        emit = getattr(study_dirty, "emit", None)
        if callable(emit):
            emit()

    logger.info(
        "Recording %s reopened for retry (preserve_tier1=%s)",
        recording_id, preserve_tier1,
    )
    return True


# ── Phase 6: BIDS export ────────────────────────────────────────────


@dataclass
class BIDSExportResult:
    """Result of BIDS export."""

    success: bool
    error: str | None = None
    output_dir: str = ""
    n_participants: int = 0
    n_recordings: int = 0
    warnings: list[str] = field(default_factory=list)
    issues: list[dict[str, Any]] = field(default_factory=list)
    readiness: dict[str, Any] = field(default_factory=dict)
    blocking_issues: list[dict[str, Any]] = field(default_factory=list)


def format_bids_readiness_blockers(
    readiness: dict[str, Any],
    *,
    max_issues: int = 3,
) -> str:
    issues = list(readiness.get("blocking_issues") or [])
    if not issues:
        return ""

    messages: list[str] = []
    for issue in issues[:max_issues]:
        message = str(issue.get("message") or "").strip()
        location = str(issue.get("location") or "").strip()
        if message and location:
            messages.append(f"{message} Location: {location}.")
        elif message:
            messages.append(message)
        elif location:
            messages.append(f"Fix in {location}.")

    remaining = len(issues) - len(messages)
    if remaining > 0:
        messages.append(f"{remaining} additional BIDS blocker(s) found.")

    detail = " ".join(messages).strip()
    if detail:
        return f"BIDS export blocked before writing files: {detail}"
    return "BIDS export blocked before writing files."


def export_bids_headless(
    study: Any,
    output_dir: str,
    *,
    copy_source_files: bool = False,
    include_group_level_columns: bool = False,
    analysis_cache: dict | None = None,
    tier1_settings_report: dict | None = None,
    tier1_manual_edits: dict | None = None,
) -> BIDSExportResult:
    """Headless wrapper for BIDS export.

    Delegates to ``nova_services.bids_export.export_bids()``.
    """
    from nova_services.bids_readiness import collect_bids_recording_readiness
    from nova_services.bids_export import export_bids

    readiness = collect_bids_recording_readiness(study)
    blocking_issues = list(readiness.get("blocking_issues") or [])
    if blocking_issues:
        error = format_bids_readiness_blockers(readiness)
        logger.warning(error)
        return BIDSExportResult(
            success=False,
            error=error,
            output_dir=output_dir,
            readiness=readiness,
            blocking_issues=blocking_issues,
        )

    try:
        result = export_bids(
            study,
            output_dir,
            copy_source_files=copy_source_files,
            preserve_sourcedata=copy_source_files,
            include_group_level_columns=include_group_level_columns,
            analysis_cache=analysis_cache,
            tier1_settings_report=tier1_settings_report,
            tier1_manual_edits=tier1_manual_edits,
        )
        warnings = list(result.get("warnings", []) or [])
        issues = list(result.get("issues", []) or [])
        success = bool(result.get("success", True))
        error = None
        if not success:
            from nova_services.export_service import format_export_issue

            issue_messages = [
                format_export_issue(issue)
                for issue in issues
                if isinstance(issue, dict)
            ]
            issue_messages = [msg for msg in issue_messages if msg]
            if issue_messages:
                error = "BIDS export failed: " + " ".join(issue_messages[:3])
            elif warnings:
                error = "BIDS export failed: " + " ".join(warnings[:3])
            else:
                error = "BIDS export failed; no detailed issue was reported."
        return BIDSExportResult(
            success=success,
            error=error,
            output_dir=result.get("output_dir", output_dir),
            n_participants=result.get("n_participants", 0),
            n_recordings=result.get("n_recordings", 0),
            warnings=warnings,
            issues=issues,
            readiness=readiness,
        )
    except Exception as exc:
        logger.error("BIDS export failed: %s", exc, exc_info=True)
        return BIDSExportResult(
            success=False,
            error=str(exc),
            output_dir=output_dir,
            readiness=readiness,
        )


def set_bids_metadata(
    study: Any,
    *,
    app_state: Any = None,
    **fields: Any,
) -> bool:
    """Set BIDS metadata fields on the study.

    Accepts keyword arguments matching BIDSMetadata fields.
    Returns True on success.
    """
    if not hasattr(study, "bids_metadata"):
        logger.warning("Study does not have bids_metadata attribute.")
        return False

    meta = study.bids_metadata
    valid_fields = {
        "dataset_name", "task_name", "task_description", "authors",
        "license", "description", "dataset_version", "keywords",
        "doi", "how_to_cite", "funding", "acknowledgements",
        "dataset_type", "instructions",
    }

    updated = []
    for key, value in fields.items():
        if key in valid_fields:
            setattr(meta, key, value)
            updated.append(key)
        else:
            logger.warning("Unknown BIDS metadata field: %s", key)

    if updated:
        logger.info("Updated BIDS metadata fields: %s", ", ".join(updated))
        # Emit study_dirty so the study file is saved
        if app_state is not None and hasattr(app_state, "study_dirty"):
            app_state.study_dirty.emit()

    return bool(updated)


# ── Phase 6: Signal and file snippet inspection ─────────────────────

# Maximum rows/points the agent can request per call
_MAX_SNIPPET_POINTS = 200
_MAX_FILE_SNIPPET_LINES = 200
_MAX_FILE_SNIPPET_CHARS = 20_000


@dataclass
class SignalSnippetResult:
    """Result of inspecting a bounded signal data snippet."""

    success: bool
    error: str | None = None
    signal_id: str = ""
    signal_type: str = ""  # "beat_level" or "raw"
    total_points: int = 0
    sampling_rate_hz: float = 0.0
    offset: int = 0
    count: int = 0
    unit: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    summary: str = ""


def inspect_signal_snippet(
    app_state: Any,
    *,
    signal_name: str,
    offset: int = 0,
    count: int = 50,
    include_original: bool = True,
    include_cleaned: bool = True,
    include_flags: bool = True,
) -> SignalSnippetResult:
    """Return a bounded snippet of in-memory signal data.

    Works for both beat-level (Tier 2) and raw (Tier 1) signals.
    Returns time, values, and optional outlier flags as a table.

    Parameters
    ----------
    signal_name : str
        Signal alias or signal_id.
    offset : int
        Starting index (0-based). Use negative values for "last N"
        (e.g., offset=-50 returns the last 50 points).
    count : int
        Number of points to return (capped at 200).
    include_original : bool
        Include y_original column (beat-level only).
    include_cleaned : bool
        Include y_cleaned column (beat-level only).
    include_flags : bool
        Include outlier_flags column (beat-level only).
    """
    count = min(max(1, count), _MAX_SNIPPET_POINTS)

    session = getattr(app_state, "native_session_signals", None)
    if session is None:
        return SignalSnippetResult(
            success=False,
            error="No session loaded.",
        )

    # Try beat-level signals first
    signal = session.signals.get(signal_name)
    if signal is not None:
        return _snippet_from_beat_level(
            signal, offset, count,
            include_original, include_cleaned, include_flags,
        )

    # Try raw signals
    raw_signals = getattr(session, "raw_signals", None) or {}
    raw = raw_signals.get(signal_name)
    if raw is not None:
        return _snippet_from_raw(raw, offset, count)

    # Try fuzzy match — signal_name might be an alias like "SBP"
    # Check all signals for matching name suffix
    for sid, sig in session.signals.items():
        if sig.name == signal_name or sid.endswith(f":{signal_name}"):
            return _snippet_from_beat_level(
                sig, offset, count,
                include_original, include_cleaned, include_flags,
            )

    for sid, raw_sig in raw_signals.items():
        if raw_sig.name == signal_name or sid.endswith(f":{signal_name}"):
            return _snippet_from_raw(raw_sig, offset, count)

    available = sorted(
        list(session.signals.keys()) + list(raw_signals.keys())
    )
    return SignalSnippetResult(
        success=False,
        error=(
            f"Signal '{signal_name}' not found. "
            f"Available: {', '.join(available[:20])}"
        ),
    )


def _snippet_from_beat_level(
    signal: Any,
    offset: int,
    count: int,
    include_original: bool,
    include_cleaned: bool,
    include_flags: bool,
) -> SignalSnippetResult:
    """Extract a bounded snippet from a beat-level SignalSeries."""
    import numpy as np

    n = len(signal.y_original)
    if n == 0:
        unit = signal.metadata.get("unit", "") if signal.metadata else ""
        return SignalSnippetResult(
            success=True,
            signal_id=signal.signal_id,
            signal_type="beat_level",
            total_points=0,
            unit=unit,
            columns=["index", "time_sec"],
            rows=[],
            summary=f"Beat-level signal '{signal.signal_id}' (0 points): empty",
        )

    # Handle negative offset (last N points)
    if offset < 0:
        offset = max(0, n + offset)
    offset = min(offset, max(0, n - 1))
    end = min(offset + count, n)
    actual_count = end - offset

    # Guard against length mismatches between arrays
    has_cleaned = (
        signal.y_cleaned is not None and len(signal.y_cleaned) == n
    )
    has_flags = (
        signal.outlier_flags is not None and len(signal.outlier_flags) == n
    )

    # Build columns and rows
    columns = ["index", "time_sec"]
    if include_original:
        columns.append("y_original")
    if include_cleaned and has_cleaned:
        columns.append("y_cleaned")
    if include_flags and has_flags:
        columns.append("outlier")

    rows = []
    for i in range(offset, end):
        t = signal.x_time_sec[i]
        row: list = [i, None if np.isnan(t) else round(float(t), 4)]
        if include_original:
            v = signal.y_original[i]
            row.append(None if np.isnan(v) else round(float(v), 6))
        if include_cleaned and has_cleaned:
            v = signal.y_cleaned[i]
            row.append(None if np.isnan(v) else round(float(v), 6))
        if include_flags and has_flags:
            row.append(bool(signal.outlier_flags[i]))
        rows.append(row)

    unit = signal.metadata.get("unit", "") if signal.metadata else ""

    return SignalSnippetResult(
        success=True,
        signal_id=signal.signal_id,
        signal_type="beat_level",
        total_points=n,
        offset=offset,
        count=actual_count,
        unit=unit,
        columns=columns,
        rows=rows,
        summary=(
            f"Beat-level signal '{signal.signal_id}' "
            f"({n} points, unit={unit}): "
            f"showing indices {offset}–{end - 1}"
        ),
    )


def _snippet_from_raw(
    raw: Any,
    offset: int,
    count: int,
) -> SignalSnippetResult:
    """Extract a bounded snippet from a raw RawSignalSeries."""
    import numpy as np

    n = raw.n_samples
    unit = raw.metadata.get("unit", "") if raw.metadata else ""

    if n == 0:
        return SignalSnippetResult(
            success=True,
            signal_id=raw.signal_id,
            signal_type="raw",
            total_points=0,
            sampling_rate_hz=raw.sampling_rate_hz,
            unit=unit,
            columns=["index", "time_sec", "value"],
            rows=[],
            summary=f"Raw signal '{raw.signal_id}' (0 samples): empty",
        )

    if offset < 0:
        offset = max(0, n + offset)
    offset = min(offset, max(0, n - 1))
    end = min(offset + count, n)
    actual_count = end - offset

    columns = ["index", "time_sec", "value"]
    rows = []
    time_arr = raw.get_time_sec(offset, end)
    values = raw.y_values[offset:end]

    for i in range(actual_count):
        t = time_arr[i]
        v = values[i]
        rows.append([
            offset + i,
            None if np.isnan(t) else round(float(t), 6),
            None if np.isnan(v) else round(float(v), 6),
        ])

    return SignalSnippetResult(
        success=True,
        signal_id=raw.signal_id,
        signal_type="raw",
        total_points=n,
        sampling_rate_hz=raw.sampling_rate_hz,
        offset=offset,
        count=actual_count,
        unit=unit,
        columns=columns,
        rows=rows,
        summary=(
            f"Raw signal '{raw.signal_id}' "
            f"({n} samples at {raw.sampling_rate_hz:.1f} Hz, "
            f"unit={unit}): showing indices {offset}\u2013{end - 1}"
        ),
    )


@dataclass
class SourceFileSnippetResult:
    """Result of inspecting a bounded source file snippet."""

    success: bool
    error: str | None = None
    file_path: str = ""
    file_size_bytes: int = 0
    encoding: str = ""
    total_lines_read: int = 0
    offset_line: int = 0
    snippet: str = ""
    detected_delimiter: str = ""
    has_header: bool = False
    column_count: int = 0
    summary: str = ""


def inspect_source_file_snippet(
    file_path: str,
    *,
    offset_line: int = 0,
    max_lines: int = 100,
    allowed_roots: list[str] | None = None,
) -> SourceFileSnippetResult:
    """Read a bounded snippet of a source data file on disk.

    Returns raw text lines from the file, useful for understanding
    file structure, headers, delimiters, and data format.

    Parameters
    ----------
    file_path : str
        Path to the source file.
    offset_line : int
        Starting line number (0-based). 0 = start of file.
    max_lines : int
        Maximum lines to read (capped at 200).
    allowed_roots : list[str] | None
        Allowed root directories for path confinement.
    """
    import os

    max_lines = min(max(1, max_lines), _MAX_FILE_SNIPPET_LINES)

    # Path confinement
    if allowed_roots is not None:
        err = _validate_read_path(file_path, allowed_roots=allowed_roots)
        if err:
            return SourceFileSnippetResult(
                success=False,
                error=f"Path validation failed: {err}",
            )

    file_path = os.path.normpath(file_path)
    if not os.path.isfile(file_path):
        return SourceFileSnippetResult(
            success=False,
            error=f"File not found: {file_path}",
        )

    try:
        file_size = os.path.getsize(file_path)
    except OSError as exc:
        return SourceFileSnippetResult(
            success=False,
            error=f"Cannot access file: {exc}",
        )

    # Quick binary file detection: check first 4KB for null bytes
    try:
        with open(file_path, "rb") as fb:
            head = fb.read(4096)
            if b"\x00" in head:
                return SourceFileSnippetResult(
                    success=False,
                    error=(
                        "File appears to be binary (contains null bytes). "
                        "Use inspect_signal_snippet for loaded signal data instead."
                    ),
                    file_path=file_path,
                    file_size_bytes=file_size,
                )
    except OSError as exc:
        logger.debug("Binary detection read failed for %s: %s", file_path, exc)

    # Try multiple encodings
    snippet_lines: list[str] = []
    encoding_used = ""
    char_count = 0

    _encodings = ("utf-8-sig", "utf-8", "latin-1", "cp1252")
    for enc_idx, enc in enumerate(_encodings):
        try:
            snippet_lines = []
            char_count = 0
            # Use strict decoding except for last-resort encoding
            err_mode = "replace" if enc_idx == len(_encodings) - 1 else "strict"
            with open(file_path, "r", encoding=enc, errors=err_mode) as f:
                line_num = 0
                for raw_line in f:
                    if line_num < offset_line:
                        line_num += 1
                        continue
                    if len(snippet_lines) >= max_lines:
                        break
                    if char_count > _MAX_FILE_SNIPPET_CHARS:
                        break
                    # Sanitize PII from snippet lines
                    sanitized = _sanitize_snippet_line(raw_line.rstrip("\n\r"))
                    char_count += len(sanitized) + 1
                    snippet_lines.append(sanitized)
                    line_num += 1
            encoding_used = enc
            break
        except UnicodeDecodeError:
            continue

    if not snippet_lines and not encoding_used:
        return SourceFileSnippetResult(
            success=False,
            error="Could not decode file with any supported encoding.",
        )

    # Detect delimiter and header from first few lines
    # (only meaningful when reading from the start of the file)
    delimiter = ""
    has_header = False
    col_count = 0
    if snippet_lines and offset_line == 0:
        first_line = snippet_lines[0]
        for d in ["\t", ";", ","]:
            if d in first_line:
                delimiter = d
                break
        # Simple header detection: first line has mostly non-numeric tokens
        if delimiter:
            tokens = first_line.split(delimiter)
            col_count = len(tokens)
            non_numeric = sum(
                1 for t in tokens
                if t.strip() and not _is_numeric(t.strip())
            )
            has_header = non_numeric > len(tokens) * 0.5

    snippet_text = "\n".join(snippet_lines)

    return SourceFileSnippetResult(
        success=True,
        file_path=file_path,
        file_size_bytes=file_size,
        encoding=encoding_used,
        total_lines_read=len(snippet_lines),
        offset_line=offset_line,
        snippet=snippet_text,
        detected_delimiter=delimiter,
        has_header=has_header,
        column_count=col_count,
        summary=(
            f"File '{os.path.basename(file_path)}' "
            f"({file_size:,} bytes, {encoding_used}): "
            f"{len(snippet_lines)} lines from offset {offset_line}, "
            f"delimiter='{delimiter}', "
            f"{'header detected' if has_header else 'no header'}, "
            f"{col_count} columns"
        ),
    )


def _is_numeric(s: str) -> bool:
    """Check if a string looks like a data number (not a header label)."""
    if s.lower() in ("nan", "inf", "-inf", "+inf", ""):
        return False
    try:
        float(s)
        return True
    except (ValueError, TypeError):
        return False


# ── Evaluation framework actions ────────────────────────────────────


def list_eval_scenarios() -> dict:
    """Return available evaluation scenarios with descriptions."""
    try:
        from tests.simulation.eval_scenarios import SCENARIO_LIBRARY
    except ImportError as exc:
        raise ImportError(
            f"Evaluation framework not available: {exc}. "
            "Ensure numpy, scipy, and tests/simulation/ are accessible."
        ) from exc

    return {
        name: {
            "tier": spec.tier,
            "description": spec.description,
            "duration_sec": spec.duration_sec,
        }
        for name, spec in SCENARIO_LIBRARY.items()
    }


def generate_eval_scenario(scenario_name: str, output_dir: str, app_state) -> dict:
    """Generate synthetic data for an evaluation scenario and load it into app_state.

    Returns a dict with: success, error, manifest summary,
    file_paths, n_total_beats, n_injected_beats.

    The generated files are Finapres CSVs that can be loaded through the normal
    pipeline (scan_data_folder -> load_recording -> detect -> QC -> etc.).
    """
    import os
    from pathlib import Path

    try:
        from tests.simulation.eval_scenarios import SCENARIO_LIBRARY, generate_scenario
    except ImportError as exc:
        return {
            "success": False,
            "error": (
                f"Evaluation framework not available: {exc}. "
                "Ensure numpy, scipy, and tests/simulation/ are accessible."
            ),
        }

    if scenario_name not in SCENARIO_LIBRARY:
        return {
            "success": False,
            "error": (
                f"Unknown scenario '{scenario_name}'. "
                f"Available: {list(SCENARIO_LIBRARY.keys())}"
            ),
        }

    spec = SCENARIO_LIBRARY[scenario_name]

    if not output_dir:
        return {"success": False, "error": "No output directory provided."}
    out = Path(output_dir)

    # Clean up previous eval output if a different scenario was generated
    # into the same app_state (prevents orphaned files and stale manifest).
    old_eval_dir = getattr(app_state, "_eval_output_dir", None)
    if old_eval_dir and old_eval_dir != str(out):
        import shutil
        shutil.rmtree(old_eval_dir, ignore_errors=True)

    try:
        manifest = generate_scenario(spec, out)
    except Exception as exc:
        logger.error("generate_scenario failed: %s", exc, exc_info=True)
        return {"success": False, "error": f"Scenario generation failed: {exc}"}

    # Create a study from the generated files so the agent can use
    # the normal load_recording -> detect -> QC pipeline.
    scan_result = scan_folder(str(out))
    if not scan_result.success:
        return {
            "success": False,
            "error": f"Scan of generated files failed: {scan_result.error}",
        }

    study_path = os.path.join(str(out), f"eval_{scenario_name}.nova-study")
    study_result = create_study_from_scan(
        study_name=f"Eval: {scenario_name}",
        study_path=study_path,
        scan_result=scan_result,
    )
    if not study_result.success:
        return {
            "success": False,
            "error": f"Study creation failed: {study_result.error}",
        }

    # Only store state on app_state after ALL steps succeed to avoid
    # partial state that could confuse scoring or subsequent runs.
    app_state._eval_manifest = manifest
    app_state._eval_output_dir = str(out)
    app_state._ingest_study_result = study_result

    # Build file_paths as strings for JSON serialization
    file_paths = {
        k: str(v) for k, v in manifest.file_paths.items()
    }

    return {
        "success": True,
        "scenario": scenario_name,
        "tier": spec.tier,
        "description": spec.description,
        "study_path": study_path,
        "file_paths": file_paths,
        "n_total_beats": manifest.n_total_beats,
        "n_injected_beats": manifest.n_injected_beats,
        "n_recordings": len(study_result.recording_ids),
        "recording_ids": list(study_result.recording_ids),
    }


def score_eval_run(app_state) -> dict:
    """Score the current agent run against evaluation ground truth.

    Reads app_state._eval_manifest (set by generate_eval_scenario),
    compares current detection results against the injection log,
    returns EvalScore as dict.
    """
    try:
        from tests.simulation.eval_scenarios import ScenarioScorer
    except ImportError as exc:
        return {
            "success": False,
            "error": f"Evaluation framework not available: {exc}.",
        }

    manifest = getattr(app_state, "_eval_manifest", None)
    if manifest is None:
        return {
            "success": False,
            "error": "No eval manifest found — run generate_eval_scenario first.",
        }

    # Build audit log from current outlier flags.
    # The scorer expects a list of dicts with beat_index and flagged keys.
    # Outlier flags are Dict[str, np.ndarray] where each array is boolean
    # indexed by beat position.
    audit_log: list[dict] = []
    outlier_flags = getattr(app_state, "outlier_flags", {})
    for signal_name, flags in outlier_flags.items():
        if hasattr(flags, '__iter__'):
            for i, flagged in enumerate(flags):
                audit_log.append({
                    "beat_index": i,
                    "flagged": bool(flagged),
                    "signal": signal_name,
                })

    # Build export row for statistical recovery scoring.
    # The scorer compares column->value pairs against the clean reference.
    # If an export was done, try to read the actual export CSV for the
    # wide-format row.  Otherwise pass an empty dict (scorer returns
    # empty statistical_recovery, which is acceptable — the main score
    # is detection sensitivity/specificity).
    export_row: dict = {}
    last_export = getattr(app_state, "_last_export_result", None)
    if last_export is not None and hasattr(last_export, "paths"):
        # ExportResult dataclass — try to read the first CSV export file
        for path in (last_export.paths or []):
            if path.endswith(".csv"):
                try:
                    import csv
                    with open(path, newline="", encoding="utf-8-sig") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            # Convert numeric strings to floats
                            for k, v in row.items():
                                try:
                                    row[k] = float(v)
                                except (ValueError, TypeError):
                                    pass
                            export_row = row
                            break  # Only need first data row
                except Exception as exc:
                    logger.warning("Failed to read export CSV for scoring: %s", exc)
                break

    scorer = ScenarioScorer()
    try:
        score = scorer.score(manifest, export_row, audit_log)
    except Exception as exc:
        logger.error("Eval scoring failed: %s", exc, exc_info=True)
        return {"success": False, "error": f"Scoring failed: {exc}"}

    return {
        "success": True,
        "pipeline_complete": score.pipeline_complete,
        "detection_sensitivity": round(score.detection_sensitivity, 4),
        "detection_specificity": round(score.detection_specificity, 4),
        "statistical_recovery": score.statistical_recovery,
        "total_tool_calls": score.total_tool_calls,
        "total_llm_turns": score.total_llm_turns,
        "tier": score.tier,
        "passed": score.passed,
        "tier_threshold": {
            "easy": 0.95, "medium": 0.85, "hard": 0.70,
        }.get(score.tier, 0.85),
    }
