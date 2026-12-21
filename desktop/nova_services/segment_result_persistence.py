"""Validated persistence for heterogeneous segment results.

The desktop and headless workflows must use this single serializer/context
implementation.  Stored statistics are reusable only when their segment
identity, source arrays, QC state, exclusions, and analysis configurations all
match the active recording.
"""

from __future__ import annotations

import copy
import hashlib
import logging
from typing import Any

import numpy as np

from nova_services.segments import HeterogeneousSegmentResult, analysis_segment_defs

logger = logging.getLogger(__name__)

# Recompute prior summaries after changes to interval timing, band power
# integration, and the eligibility of fills spanning excluded data.
SEGMENT_RESULTS_CONTEXT_VERSION = 7
SEGMENT_RESULTS_PROVENANCE_SIGNAL_ID = "__segment_results__"
_UNSET = object()


def _config_fingerprint(value: Any, *, none_is_configuration: bool = False) -> str:
    from nova_services.state_cache_keys import stable_config_hash

    if value is None:
        return stable_config_hash(None) if none_is_configuration else ""
    compute_hash = getattr(value, "compute_hash", None)
    if callable(compute_hash):
        return str(compute_hash())
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return stable_config_hash(to_dict())
    return stable_config_hash(value)


def _update_length_prefixed(digest, payload: bytes) -> None:
    digest.update(len(payload).to_bytes(8, "big"))
    digest.update(payload)


def _update_array_digest(digest, name: str, values: Any) -> None:
    _update_length_prefixed(digest, name.encode("utf-8"))
    if values is None:
        _update_length_prefixed(digest, b"<none>")
        return
    arr = np.asarray(values)
    _update_length_prefixed(
        digest,
        f"{arr.dtype.str}:{tuple(arr.shape)!r}".encode("ascii", errors="replace"),
    )
    flat = arr.reshape(-1)
    for start in range(0, flat.size, 1_000_000):
        chunk = np.ascontiguousarray(flat[start:start + 1_000_000])
        _update_length_prefixed(digest, chunk.tobytes(order="C"))


def _session_data_fingerprint(session: Any) -> str:
    """Fingerprint the exact signal state consumed by segment computation."""
    from nova_services.state_cache_keys import stable_config_hash

    signals = getattr(session, "signals", None)
    if not isinstance(signals, dict) or not signals:
        return ""
    digest = hashlib.sha256()
    _update_length_prefixed(
        digest,
        str(getattr(session, "session_key", "")).encode("utf-8"),
    )
    for signal_id in sorted(signals, key=str):
        signal = signals[signal_id]
        for label, value in (
            ("signal_id", signal_id),
            ("name", getattr(signal, "name", "")),
            ("source", getattr(signal, "source", "")),
            (
                "metadata",
                stable_config_hash(getattr(signal, "metadata", {}) or {}),
            ),
        ):
            _update_length_prefixed(
                digest,
                f"{label}:{value}".encode("utf-8"),
            )
        for attr_name in (
            "x_time_sec",
            "y_original",
            "y_cleaned",
            "outlier_flags",
            "detection_outlier_flags",
            "interpolation_eligible_mask",
            "structural_missing_mask",
        ):
            _update_array_digest(
                digest,
                attr_name,
                getattr(signal, attr_name, None),
            )
    return digest.hexdigest()


def build_segment_results_context(
    app_state: Any,
    study: Any,
    recording_id: str,
    *,
    session_signals: Any = _UNSET,
    qc_results: Any = _UNSET,
    segment_source_config: Any = _UNSET,
    user_exclusions: Any = _UNSET,
    segment_results: Any = _UNSET,
) -> dict[str, Any]:
    """Build the complete invalidation context for one recording.

    Non-active recording callers must supply ``session_signals`` (and should
    supply the matching QC/source/exclusion values).  The function never falls
    back to hashing the active session for a different recording.
    """
    from nova_services.state_cache_keys import (
        detection_config_hash_from_state,
        normalized_source_hashes,
        qc_config_hash_from_state,
        source_hashes_from_recording,
        source_hashes_from_session,
        stable_config_hash,
    )

    recording_key = str(recording_id or "").strip()
    active_recording = str(
        getattr(app_state, "active_recording", "") or ""
    ).strip()
    is_active_recording = bool(
        recording_key and recording_key == active_recording
    )
    if session_signals is _UNSET:
        session = (
            getattr(app_state, "native_session_signals", None)
            if is_active_recording
            else None
        )
    else:
        session = session_signals

    if qc_results is _UNSET:
        if is_active_recording:
            effective_qc_results = getattr(app_state, "qc_results", {}) or {}
        else:
            get_per_recording_qc = getattr(
                app_state,
                "get_per_recording_qc",
                None,
            )
            effective_qc_results = (
                get_per_recording_qc(recording_key, {})
                if callable(get_per_recording_qc)
                else {}
            )
    else:
        effective_qc_results = qc_results or {}

    if segment_source_config is _UNSET:
        if is_active_recording:
            effective_source_config = getattr(
                app_state,
                "segment_source_config",
                None,
            )
        else:
            per_recording_sources = getattr(
                app_state,
                "_per_recording_segment_source_config",
                {},
            )
            effective_source_config = (
                per_recording_sources.get(recording_key)
                if isinstance(per_recording_sources, dict)
                else None
            )
    else:
        effective_source_config = segment_source_config

    source_hashes = source_hashes_from_session(session)
    if not source_hashes and study is not None and recording_key:
        try:
            from nova_services.study_service import get_recording

            source_hashes = source_hashes_from_recording(
                get_recording(study, recording_key),
            )
        except Exception:
            logger.debug(
                "Could not resolve source hashes for segment-result context",
                exc_info=True,
            )
    source_hashes = normalized_source_hashes(source_hashes)
    session_fingerprint = _session_data_fingerprint(session)
    source_fingerprint = (
        stable_config_hash(sorted(source_hashes.values()))
        if source_hashes
        else session_fingerprint
    )

    if user_exclusions is _UNSET:
        get_exclusions = getattr(
            app_state,
            "get_user_exclusion_regions_for_recording",
            None,
        )
        exclusions = (
            get_exclusions(recording_key)
            if callable(get_exclusions)
            else []
        )
    else:
        exclusions = user_exclusions or []

    if segment_results is _UNSET:
        effective_segment_results = (
            getattr(app_state, "segment_results", None)
            if is_active_recording
            else None
        )
    else:
        effective_segment_results = segment_results
    results_hash = segment_results_fingerprint(effective_segment_results)

    if is_active_recording:
        definitions = getattr(app_state, "segment_defs", None)
    else:
        store = getattr(app_state, "segment_store", None)
        if store is None:
            store = getattr(app_state, "_per_recording_segments", {})
        definitions = store.get(recording_key) if isinstance(store, dict) else None
    windows = analysis_segment_defs(definitions or [])
    window_identities = [
        (w.id, w.name, float(w.start_sec), float(w.stop_sec), w.source, tuple(w.tags))
        for w in windows
    ]
    return {
        "version": SEGMENT_RESULTS_CONTEXT_VERSION,
        "recording_id": recording_key,
        "source_fingerprint": source_fingerprint,
        "source_fingerprint_basis": (
            "source_file_sha256" if source_hashes else "session_signal_arrays"
        ),
        "session_data_fingerprint": session_fingerprint,
        "analysis_windows_hash": stable_config_hash(window_identities) if windows else "",
        "segment_config_hash": _config_fingerprint(
            getattr(app_state, "segment_config", None),
        ),
        "segment_processing_config_hash": _config_fingerprint(
            getattr(app_state, "segment_processing_config", None),
            none_is_configuration=True,
        ),
        "segment_source_config_hash": _config_fingerprint(
            effective_source_config,
            none_is_configuration=True,
        ),
        "detection_config_hash": detection_config_hash_from_state(app_state),
        "qc_config_hash": qc_config_hash_from_state(app_state),
        "qc_results_hash": stable_config_hash(
            effective_qc_results,
        ),
        "user_exclusions_hash": stable_config_hash(exclusions or []),
        "segment_results_hash": results_hash,
    }


def segment_results_context_is_complete(context: Any) -> bool:
    """Return whether *context* contains every mandatory validation key."""
    return bool(
        isinstance(context, dict)
        and context.get("version") == SEGMENT_RESULTS_CONTEXT_VERSION
        and str(context.get("recording_id", "")).strip()
        and str(context.get("source_fingerprint", "")).strip()
        and str(context.get("session_data_fingerprint", "")).strip()
        and str(context.get("analysis_windows_hash", "")).strip()
        and str(context.get("segment_config_hash", "")).strip()
        and str(context.get("segment_processing_config_hash", "")).strip()
        and str(context.get("segment_source_config_hash", "")).strip()
        and str(context.get("detection_config_hash", "")).strip()
        and str(context.get("qc_config_hash", "")).strip()
        and str(context.get("qc_results_hash", "")).strip()
        and str(context.get("user_exclusions_hash", "")).strip()
        and str(context.get("segment_results_hash", "")).strip()
    )


def validate_segment_results_context(
    stored_context: Any,
    current_context: Any,
) -> tuple[bool, str]:
    """Validate completeness and exact equality of two result contexts."""
    if not segment_results_context_is_complete(stored_context):
        return False, "stored segment-results context is missing or incomplete"
    if not segment_results_context_is_complete(current_context):
        return False, "current segment-results context is missing or incomplete"
    if stored_context != current_context:
        all_keys = set(stored_context) | set(current_context)
        differing = sorted(
            str(key)
            for key in all_keys
            if stored_context.get(key) != current_context.get(key)
        )
        return (
            False,
            "segment-results context mismatch in: " + ", ".join(differing),
        )
    return True, "segment-results context matches"


def serialize_segment_results(results) -> list[dict[str, Any]]:
    """Convert results to a validated, study-safe representation."""
    serialized: list[dict[str, Any]] = []
    for index, result in enumerate(results):
        segment_def = getattr(result, "segment_def", None)
        if segment_def is None:
            raise ValueError(
                "Cannot persist segment results: result "
                f"{index} has no segment_def. Export would otherwise receive "
                "a fabricated segment name."
            )
        segment_name = str(getattr(segment_def, "name", "") or "").strip()
        if not segment_name:
            raise ValueError(
                f"Cannot persist segment results: result {index} has a blank "
                "segment name."
            )
        segment_id = str(getattr(segment_def, "id", "") or "").strip()
        if not segment_id:
            raise ValueError(
                f"Cannot persist segment results: result {index} has no "
                "stable segment id."
            )
        try:
            start_sec = float(getattr(segment_def, "start_sec"))
            stop_sec = float(getattr(segment_def, "stop_sec"))
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Cannot persist segment results: result {index} has invalid "
                "segment boundaries."
            ) from exc
        if (
            not np.isfinite(start_sec)
            or not np.isfinite(stop_sec)
            or start_sec >= stop_sec
        ):
            raise ValueError(
                f"Cannot persist segment results: result {index} has invalid "
                f"segment boundaries [{start_sec!r}, {stop_sec!r})."
            )
        segment_source = str(
            getattr(segment_def, "source", "") or ""
        ).strip()
        if not segment_source:
            raise ValueError(
                f"Cannot persist segment results: result {index} has no "
                "segment source metadata."
            )
        signal_stats = getattr(result, "signal_stats", None)
        if not isinstance(signal_stats, dict):
            raise ValueError(
                "Cannot persist segment results: result "
                f"{index} signal_stats has type "
                f"{type(signal_stats).__name__}, expected dict."
            )
        metadata = copy.deepcopy(getattr(result, "metadata", {}) or {})
        if not isinstance(metadata, dict):
            raise ValueError(
                "Cannot persist segment results: result "
                f"{index} metadata has type {type(metadata).__name__}, "
                "expected dict."
            )
        entry = {
            "segment_name": segment_name,
            "segment_id": segment_id,
            "start_sec": start_sec,
            "stop_sec": stop_sec,
            "duration_sec": stop_sec - start_sec,
            "segment_source": segment_source,
            "segment_tags": list(getattr(segment_def, "tags", ()) or ()),
            "axis_mode": str(
                getattr(result, "axis_mode", "heterogeneous_native")
                or "heterogeneous_native"
            ),
            "metadata": metadata,
            "signal_stats": {},
        }
        for signal_id, stats in signal_stats.items():
            if not isinstance(stats, dict):
                raise ValueError(
                    "Cannot persist segment results: result "
                    f"{index} signal {str(signal_id)!r} stats has type "
                    f"{type(stats).__name__}, expected dict."
                )
            entry["signal_stats"][str(signal_id)] = copy.deepcopy(stats)
        serialized.append(entry)
    return serialized


def segment_results_fingerprint(results: Any) -> str:
    """Hash the exact validated statistics payload persisted for export."""
    from nova_services.state_cache_keys import stable_config_hash

    if not isinstance(results, (list, tuple)) or not results:
        return ""
    values = list(results)
    all_dicts = all(isinstance(item, dict) for item in values)
    if any(isinstance(item, dict) for item in values) and not all_dicts:
        raise ValueError(
            "Segment results cannot mix runtime objects and serialized dicts."
        )
    payload = values if all_dicts else serialize_segment_results(values)
    return stable_config_hash(payload)


def segment_results_provenance_payload(
    results: Any,
) -> dict[str, np.ndarray]:
    """Return the canonical runtime hand-off payload for computed stats."""
    fingerprint = segment_results_fingerprint(results)
    if not fingerprint:
        raise ValueError(
            "Segment-results provenance requires at least one validated result."
        )
    return {
        "segment_results_hash": np.frombuffer(
            fingerprint.encode("ascii"),
            dtype=np.uint8,
        ).copy(),
    }


def collect_raw_parent_lineage(
    analysis_cache: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Collect deterministic Tier-1 raw-parent hashes from persisted results."""
    if not isinstance(analysis_cache, dict):
        return {}
    collected: dict[str, dict[str, dict[str, Any]]] = {}
    for recording_id, cached in sorted(
        analysis_cache.items(), key=lambda item: str(item[0])
    ):
        if not isinstance(cached, dict):
            continue
        recording_lineage: dict[str, dict[str, Any]] = {}
        for result in cached.get("segment_results", []) or []:
            metadata = (
                result.get("metadata")
                if isinstance(result, dict)
                else getattr(result, "metadata", None)
            )
            if not isinstance(metadata, dict):
                continue
            candidate = metadata.get("signal_parent_lineage")
            if not isinstance(candidate, dict):
                continue
            for signal_id, lineage in candidate.items():
                if not isinstance(lineage, dict):
                    raise ValueError(
                        "Raw-parent lineage must be a mapping for "
                        f"{recording_id!r}/{signal_id!r}."
                    )
                normalized = copy.deepcopy(lineage)
                parent_axes = normalized.get("parent_raw_lineage")
                if isinstance(parent_axes, dict) and parent_axes:
                    for axis, axis_lineage in parent_axes.items():
                        if not isinstance(axis_lineage, dict):
                            raise ValueError(
                                "Raw-parent axis lineage must be a mapping for "
                                f"{recording_id!r}/{signal_id!r}/{axis!r}."
                            )
                        missing = [
                            key
                            for key in (
                                "parent_raw_signal_id",
                                "parent_raw_stage",
                                "parent_raw_hash",
                            )
                            if not str(axis_lineage.get(key, "") or "").strip()
                        ]
                        if missing:
                            raise ValueError(
                                "Incomplete raw-parent axis lineage for "
                                f"{recording_id!r}/{signal_id!r}/{axis!r}: "
                                f"missing {', '.join(missing)}."
                            )
                else:
                    missing = [
                        key
                        for key in (
                            "parent_raw_signal_id",
                            "parent_raw_stage",
                            "parent_raw_hash",
                        )
                        if not str(normalized.get(key, "") or "").strip()
                    ]
                    if missing:
                        raise ValueError(
                            "Incomplete raw-parent lineage for "
                            f"{recording_id!r}/{signal_id!r}: missing "
                            f"{', '.join(missing)}."
                        )
                existing = recording_lineage.get(str(signal_id))
                if existing is not None and existing != normalized:
                    raise ValueError(
                        "Conflicting raw-parent lineage across persisted "
                        f"segments for {recording_id!r}/{signal_id!r}."
                    )
                recording_lineage[str(signal_id)] = normalized
        if recording_lineage:
            collected[str(recording_id)] = {
                signal_id: recording_lineage[signal_id]
                for signal_id in sorted(recording_lineage)
            }
    return collected


def record_segment_results_provenance(
    results: Any,
    *,
    scope: str,
) -> str:
    """Anchor exact computed/restored statistics in the runtime chain."""
    from nova_services.diagnostic_recorder import diag

    normalized_scope = str(scope or "").strip()
    if not normalized_scope:
        raise ValueError("Segment-results provenance scope must be non-empty.")
    return diag.provenance.record_output(
        "segment_results",
        SEGMENT_RESULTS_PROVENANCE_SIGNAL_ID,
        segment_results_provenance_payload(results),
        scope=normalized_scope,
    )


def deserialize_segment_results(serialized, segment_defs):
    """Restore all computed windows together, in their current analysis order."""
    if not serialized:
        return []

    defs_by_id: dict[str, Any] = {}
    duplicate_ids: set[str] = set()
    windows = analysis_segment_defs(segment_defs or [])
    if len(serialized) != len(windows):
        return []
    for segment_def in windows:
        segment_id = str(getattr(segment_def, "id", "") or "").strip()
        if segment_id:
            if segment_id in defs_by_id:
                duplicate_ids.add(segment_id)
            else:
                defs_by_id[segment_id] = segment_def
    for segment_id in duplicate_ids:
        defs_by_id.pop(segment_id, None)

    results: list[HeterogeneousSegmentResult] = []
    unmatched: list[str] = []
    for index, entry in enumerate(serialized):
        if not isinstance(entry, dict):
            unmatched.append(f"[{index}]:<not-a-dict>")
            continue
        segment_id = str(entry.get("segment_id", "") or "").strip()
        segment_name = str(entry.get("segment_name", "") or "").strip()
        segment_def = defs_by_id.get(segment_id) if segment_id else None
        if segment_def is None or segment_id != windows[index].id:
            unmatched.append(segment_name or segment_id or f"[{index}]")
            continue
        try:
            stored_start = float(entry["start_sec"])
            stored_stop = float(entry["stop_sec"])
            current_start = float(getattr(segment_def, "start_sec"))
            current_stop = float(getattr(segment_def, "stop_sec"))
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
            unmatched.append(segment_name or segment_id or f"[{index}]")
            continue
        identity_matches = (
            segment_name
            == str(getattr(segment_def, "name", "") or "").strip()
            and np.isclose(stored_start, current_start, rtol=0.0, atol=1e-9)
            and np.isclose(stored_stop, current_stop, rtol=0.0, atol=1e-9)
            and str(entry.get("segment_source", "") or "").strip()
            == str(getattr(segment_def, "source", "") or "").strip()
            and tuple(entry.get("segment_tags", ()) or ())
            == tuple(getattr(segment_def, "tags", ()) or ())
        )
        signal_stats = entry.get("signal_stats")
        metadata = entry.get("metadata")
        if (
            not identity_matches
            or not isinstance(signal_stats, dict)
            or not isinstance(metadata, dict)
            or any(not isinstance(stats, dict) for stats in signal_stats.values())
        ):
            unmatched.append(segment_name or segment_id or f"[{index}]")
            continue
        rebuilt_stats = {
            str(signal_id): copy.deepcopy(stats)
            for signal_id, stats in signal_stats.items()
        }
        results.append(
            HeterogeneousSegmentResult(
                segment_def=segment_def,
                signal_stats=rebuilt_stats,
                axis_mode=str(
                    entry.get("axis_mode", "heterogeneous_native")
                    or "heterogeneous_native"
                ),
                metadata=copy.deepcopy(metadata),
            )
        )

    if unmatched:
        logger.warning(
            "Rejected the stored segment results because %d window(s) "
            "did not match current definitions: %s",
            len(unmatched),
            ", ".join(unmatched[:8]),
        )
        return []
    return results
