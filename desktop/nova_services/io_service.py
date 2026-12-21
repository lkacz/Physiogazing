"""
File I/O service - loading and building SessionSignals.

Delegates CSV parsing to ``nova_research.parsers`` and uses
``nova_research.signal_identity`` for canonical signal IDs.
Each signal retains its native time axis from its source file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

from nova_research.parsers import coerce_numeric_with_comma, detect_file_type, parse_csv
from nova_research.signal_identity import build_signal_id
from nova_research.signal_registry import (
    SignalCategory,
    SignalDescriptor,
    get_all_file_type_to_source_tag,
    get_all_marker_source_tags,
    get_all_profiles,
    get_descriptor_by_column,
    get_time_column,
    register_descriptor,
)
from nova_research.sources.finapres import (
    FILE_TYPE_TO_SOURCE_TAG,
    IDENTITY_FIELDS,
    IDENTITY_KEYS,
    METADATA_FIELD_MAP,
)
from nova_services.import_profile import ColumnAssignment, import_channel_names
from nova_services.tier1_model import RawSignalSeries, estimate_sampling_rate

from nova_services.signal_model import SignalSeries, SessionSignals
from nova_services.diagnostic_recorder import diag, fingerprint_array
from nova_services.provenance_payloads import (
    provenance_scope,
    raw_signal_payload,
    raw_waveform_payload,
)
from nova_services.unit_normalization import (
    UnitNormalizationError,
    normalize_imported_values,
)

if TYPE_CHECKING:
    from nova_research.parsed_recording import ParsedRecording
    from nova_services.session_linking import SessionLink

logger = logging.getLogger(__name__)

TIME_COL: str = get_time_column()

# Source tags that carry marker data rather than signal data.
_MARKER_SOURCE_TAGS: set[str] = get_all_marker_source_tags()
_DURATION_COLUMNS = ("Duration(sec)", "duration_sec", "Duration")

_INGEST_DIAGNOSTICS_KEY = "_ingest_diagnostics"
_IMPORT_COPY_PROGRESS_MIN_SAMPLES = 500_000
_IMPORT_COPY_PROGRESS_MAX_CHUNKS = 8


class IngestBlockedError(ValueError):
    """Raised when a recording cannot be loaded with usable signals."""


def _new_ingest_diagnostics() -> dict[str, Any]:
    """Create an empty ingest diagnostics payload."""
    return {
        "warning_count": 0,
        "error_count": 0,
        "warnings": [],
        "errors": [],
        "events": [],
    }


def _json_safe_value(value: Any) -> Any:
    """Coerce numpy scalars into JSON-safe Python scalars."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _safe_estimate_sr(time_values: np.ndarray):
    if len(time_values) < 2:
        return None
    try:
        return float(estimate_sampling_rate(time_values))
    except ValueError:
        return None


def _record_ingest_event(
    diagnostics: dict[str, Any],
    *,
    severity: str,
    code: str,
    message: str,
    **context: Any,
) -> None:
    """Append a structured ingest event to the diagnostics payload."""
    if severity not in {"warning", "error"}:
        raise ValueError(f"Unsupported ingest event severity: {severity!r}")

    event = {
        "severity": severity,
        "code": code,
        "message": message,
    }
    for key, value in context.items():
        if value is not None:
            event[key] = _json_safe_value(value)

    diagnostics.setdefault("events", []).append(event)
    diagnostics.setdefault(f"{severity}_count", 0)
    diagnostics[f"{severity}_count"] += 1
    diagnostics.setdefault(f"{severity}s", []).append(message)


def _prepare_beat_signal_samples(
    *,
    source_tag: str,
    column: str,
    time_values: np.ndarray,
    values: np.ndarray,
    diagnostics: dict[str, Any],
    structural_absent_mask: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Preserve beat rows while making invalid values explicit missingness.

    A value parse failure is not permission to erase its source row.  Rows are
    removed only when their timestamp is unusable or duplicated; non-finite
    values remain at their timestamp as ``NaN`` and are subsequently counted
    as missing by segment statistics.
    """
    x_time = np.asarray(time_values, dtype=np.float64)
    y_values = np.asarray(values, dtype=np.float64)
    if x_time.ndim != 1 or y_values.ndim != 1 or len(x_time) != len(y_values):
        raise ValueError(
            f"Signal '{source_tag}:{column}' requires equal-length 1-D time "
            "and value arrays"
        )
    source_indices = np.arange(len(x_time), dtype=np.int64)

    if structural_absent_mask is not None:
        absent = np.asarray(structural_absent_mask, dtype=bool)
        if absent.ndim != 1 or len(absent) != len(x_time):
            raise ValueError(
                f"Structural-absence mask for '{source_tag}:{column}' must "
                "match the source row count."
            )
        if np.any(absent):
            keep = ~absent
            x_time = x_time[keep]
            y_values = y_values[keep]
            source_indices = source_indices[keep]

    finite_time_mask = np.isfinite(x_time)
    if not np.all(finite_time_mask):
        n_dropped = int(np.size(finite_time_mask) - np.count_nonzero(finite_time_mask))
        first_idx = int(np.flatnonzero(~finite_time_mask)[0]) if n_dropped else None
        _record_ingest_event(
            diagnostics,
            severity="warning",
            code="nonfinite_timestamps_dropped",
            message=(
                f"Signal '{source_tag}:{column}' dropped {n_dropped} sample(s) "
                "with non-finite timestamps during ingest."
            ),
            source_tag=source_tag,
            column=column,
            n_dropped=n_dropped,
            first_source_row=(
                int(source_indices[first_idx]) if first_idx is not None else None
            ),
        )
        x_time = x_time[finite_time_mask]
        y_values = y_values[finite_time_mask]
        source_indices = source_indices[finite_time_mask]

    if x_time.size > 1:
        _, first_indices = np.unique(x_time, return_index=True)
        if first_indices.size != x_time.size:
            keep = np.zeros(x_time.size, dtype=bool)
            keep[first_indices] = True
            duplicate_indices = np.flatnonzero(~keep)
            first_duplicate_idx = int(duplicate_indices[0])
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="duplicate_timestamps_dropped",
                message=(
                    f"Signal '{source_tag}:{column}' dropped "
                    f"{int(duplicate_indices.size)} repeated timestamp sample(s) "
                    "during ingest, preserving the first sample for each timestamp."
                ),
                source_tag=source_tag,
                column=column,
                n_dropped=int(duplicate_indices.size),
                first_duplicate_time_sec=float(x_time[first_duplicate_idx]),
                first_source_row=int(source_indices[first_duplicate_idx]),
            )
            x_time = x_time[keep]
            y_values = y_values[keep]
            source_indices = source_indices[keep]

    nonfinite_value_mask = ~np.isfinite(y_values)
    if np.any(nonfinite_value_mask):
        n_missing = int(np.count_nonzero(nonfinite_value_mask))
        first_missing = int(np.flatnonzero(nonfinite_value_mask)[0])
        _record_ingest_event(
            diagnostics,
            severity="warning",
            code="nonfinite_values_preserved_as_missing",
            message=(
                f"Signal '{source_tag}:{column}' retained {n_missing} source "
                "row(s) with non-finite values as explicit missing samples."
            ),
            source_tag=source_tag,
            column=column,
            n_missing=n_missing,
            first_source_row=int(source_indices[first_missing]),
        )
        y_values = y_values.copy()
        y_values[nonfinite_value_mask] = np.nan

    return x_time.copy(), y_values.copy()


def _attach_ingest_diagnostics(
    metadata: dict[str, Any],
    diagnostics: dict[str, Any],
) -> None:
    """Persist ingest diagnostics into session metadata."""
    if (
        diagnostics.get("warning_count", 0)
        or diagnostics.get("error_count", 0)
        or diagnostics.get("events")
    ):
        metadata[_INGEST_DIAGNOSTICS_KEY] = copy.deepcopy(diagnostics)
    else:
        metadata.pop(_INGEST_DIAGNOSTICS_KEY, None)


def _copy_import_array_with_progress(
    values: Any,
    *,
    progress_callback: Callable[[str, float], None] | None,
    message: str,
    start_fraction: float,
    end_fraction: float,
) -> np.ndarray:
    """Copy imported channel data while yielding coarse progress heartbeats."""
    arr = np.asarray(values)
    n = len(arr)
    if (
        progress_callback is None
        or n < _IMPORT_COPY_PROGRESS_MIN_SAMPLES
        or _IMPORT_COPY_PROGRESS_MAX_CHUNKS <= 1
    ):
        return arr.copy()

    copied = np.empty_like(arr)
    n_chunks = min(_IMPORT_COPY_PROGRESS_MAX_CHUNKS, max(1, n))
    chunk_size = max(1, int(math.ceil(n / n_chunks)))
    span = max(0.0, float(end_fraction) - float(start_fraction))

    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        copied[start:stop] = arr[start:stop]
        done = stop / max(1, n)
        progress_callback(
            f"{message} ({int(round(done * 100))}%)",
            float(start_fraction) + span * done,
        )

    return copied


def _synthesise_time_axis_with_progress(
    n_samples: int,
    sampling_rate: float,
    *,
    progress_callback: Callable[[str, float], None] | None,
    message: str,
    start_fraction: float,
    end_fraction: float,
) -> np.ndarray:
    """Build a uniform time axis while yielding coarse progress heartbeats."""
    n = max(0, int(n_samples))
    fs = float(sampling_rate)
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(
            f"sampling_rate must be a finite positive number, got {sampling_rate!r}"
        )
    if (
        progress_callback is None
        or n < _IMPORT_COPY_PROGRESS_MIN_SAMPLES
        or _IMPORT_COPY_PROGRESS_MAX_CHUNKS <= 1
    ):
        return np.arange(n, dtype=np.float64) / fs

    time_axis = np.empty(n, dtype=np.float64)
    n_chunks = min(_IMPORT_COPY_PROGRESS_MAX_CHUNKS, max(1, n))
    chunk_size = max(1, int(math.ceil(n / n_chunks)))
    span = max(0.0, float(end_fraction) - float(start_fraction))

    for start in range(0, n, chunk_size):
        stop = min(n, start + chunk_size)
        time_axis[start:stop] = np.arange(start, stop, dtype=np.float64) / fs
        done = stop / max(1, n)
        progress_callback(
            f"{message} ({int(round(done * 100))}%)",
            float(start_fraction) + span * done,
        )

    return time_axis


def get_ingest_diagnostics(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Return a detached copy of ingest diagnostics from session metadata."""
    if not isinstance(metadata, dict):
        return {}
    stored = metadata.get(_INGEST_DIAGNOSTICS_KEY)
    if not isinstance(stored, dict):
        return {}
    return copy.deepcopy(stored)


def ensure_session_has_usable_signals(
    session_signals: SessionSignals,
    *,
    source_label: str,
) -> SessionSignals:
    """Raise an explicit blocked error when ingest yields no usable signals."""
    beat_signals = getattr(session_signals, "signals", {}) or {}
    raw_signals = getattr(session_signals, "raw_signals", {}) or {}
    usable_beat = any(
        len(signal.y_original) > 0
        and bool(np.any(np.isfinite(signal.y_original)))
        for signal in beat_signals.values()
    )
    usable_raw = any(
        int(signal.n_samples) > 0
        and bool(np.any(np.isfinite(np.asarray(signal.y_values))))
        for signal in raw_signals.values()
    )
    if usable_beat or usable_raw:
        return session_signals

    diagnostics = get_ingest_diagnostics(
        getattr(session_signals, "metadata", {}) or {},
    )
    issue_parts: list[str] = []
    if diagnostics:
        n_warnings = int(diagnostics.get("warning_count", 0))
        n_errors = int(diagnostics.get("error_count", 0))
        if n_warnings:
            issue_parts.append(f"{n_warnings} warning(s)")
        if n_errors:
            issue_parts.append(f"{n_errors} error(s)")

        top_messages = [
            str(msg).strip()
            for msg in (
                list(diagnostics.get("errors", []))
                + list(diagnostics.get("warnings", []))
            )
            if str(msg).strip()
        ]
        if top_messages:
            issue_parts.append("; ".join(top_messages[:2]))

    message = f"{source_label} produced no usable signals."
    if issue_parts:
        message += " " + " ".join(issue_parts)
    # Raised before session signals are attached to study — caller must handle cleanup
    raise IngestBlockedError(message)


def record_session_ingest_provenance(
    session_signals: SessionSignals,
    *,
    scope: str | None = None,
) -> SessionSignals:
    """Record one canonical ingest hand-off for every session signal.

    This helper is called by CSV, multi-format, and parsed-cache boundaries.
    Keeping the hand-off in one place prevents a parser-specific path from
    entering detection or Tier 1 without a raw-data chain-of-custody anchor.
    """
    explicit_scope = str(scope or "").strip()
    base_scope = str(session_signals.session_key or "").strip()
    if explicit_scope:
        effective_scope = explicit_scope
    else:
        # Direct/library callers often load two independent versions of a
        # recording with the same timestamp-derived session key.  A plain
        # session key makes the second ingest overwrite the first runtime
        # chain and falsely marks the still-valid first object as tampered.
        # Bind implicit scopes to the exact ingested content; application
        # callers that supply a recording id retain the stable explicit scope.
        content_identity: list[dict[str, Any]] = []
        for stage, signals, payload_builder in (
            ("ingest", session_signals.signals, raw_signal_payload),
            ("raw_ingest", session_signals.raw_signals, raw_waveform_payload),
        ):
            for signal_id in sorted(signals, key=str):
                payload = payload_builder(signals[signal_id])
                content_identity.append({
                    "stage": stage,
                    "signal_id": str(signal_id),
                    "arrays": {
                        name: fingerprint_array(values).get("hash", "")
                        for name, values in sorted(payload.items())
                    },
                })
        content_hash = hashlib.sha256(
            json.dumps(
                content_identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:16]
        generation = uuid.uuid4().hex[:12]
        effective_scope = (
            f"{base_scope}::{content_hash}::{generation}"
            if base_scope
            else f"{content_hash}::{generation}"
        )
    if not effective_scope:
        raise ValueError(
            "Canonical ingest provenance requires a non-empty recording scope."
        )
    diag.event("ingest.session_built", {
        "session_key": session_signals.session_key,
        "provenance_scope": effective_scope,
        "n_signals": len(session_signals.signals),
        "signal_ids": list(session_signals.signals),
        "n_raw_signals": len(session_signals.raw_signals),
        "raw_signal_ids": list(session_signals.raw_signals),
        "total_points": sum(
            len(signal.y_original)
            for signal in session_signals.signals.values()
        ),
        "total_raw_points": sum(
            int(signal.n_samples)
            for signal in session_signals.raw_signals.values()
        ),
    })

    for signal_id, signal in session_signals.signals.items():
        signal._provenance_scope = effective_scope
        finite_values = signal.y_original[np.isfinite(signal.y_original)]
        diag.event("ingest.signal_built", {
            "signal_id": signal_id,
            "n_points": len(signal.y_original),
            "y_range": [
                float(np.min(finite_values))
                if finite_values.size
                else None,
                float(np.max(finite_values))
                if finite_values.size
                else None,
            ],
            "n_nan": int(np.sum(np.isnan(signal.y_original))),
            "n_inf": int(np.sum(np.isinf(signal.y_original))),
            "dtype": str(signal.y_original.dtype),
        }, level="debug")
        diag.provenance.record_output(
            "ingest",
            signal_id,
            raw_signal_payload(signal),
            scope=provenance_scope(signal),
        )
        if (
            signal.x_time_sec is not None
            and len(signal.x_time_sec) > 1
            and np.all(np.isfinite(signal.x_time_sec))
        ):
            diag.invariants.check_monotonic_time(
                signal_id,
                signal.x_time_sec,
            )

    for signal_id, signal in session_signals.raw_signals.items():
        signal._provenance_scope = effective_scope
        diag.event("ingest.raw_signal_built", {
            "signal_id": signal_id,
            "n_points": int(signal.n_samples),
            "sampling_rate_hz": float(signal.sampling_rate_hz),
            "has_explicit_time_axis": signal.x_time_sec is not None,
            "has_quality_mask": signal.quality_mask is not None,
            "dtype": str(signal.y_values.dtype),
        }, level="debug")
        diag.provenance.record_output(
            "raw_ingest",
            signal_id,
            raw_waveform_payload(signal),
            scope=provenance_scope(signal),
        )
        if signal.x_time_sec is not None and len(signal.x_time_sec) > 1:
            diag.invariants.check_monotonic_time(
                signal_id,
                signal.x_time_sec,
            )
    return session_signals


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def classify_nova_bundle_files(file_paths: list[str]) -> dict[str, str]:
    """Map linked NOVA files to canonical source tags before parsing."""
    source_tags = get_all_file_type_to_source_tag()
    typed_paths: dict[str, str] = {}
    unrecognised_paths: list[str] = []
    for path in file_paths:
        tag = source_tags.get(detect_file_type(Path(path).name))
        if tag is None:
            unrecognised_paths.append(path)
            continue
        if tag in typed_paths:
            raise IngestBlockedError(
                "Selected files contain more than one file for source "
                f"type '{tag}': '{typed_paths[tag]}' and '{path}'. "
                "Create separate recordings or link the sources explicitly."
            )
        typed_paths[tag] = path

    if not typed_paths and len(file_paths) == 1:
        return {"basic": file_paths[0]}
    if unrecognised_paths:
        names = ", ".join(Path(path).name for path in unrecognised_paths)
        raise IngestBlockedError(
            "Some selected files could not be classified and would be "
            f"silently ignored: {names}. Import them separately or define "
            "their format explicitly."
        )
    return typed_paths


def finapres_measurement_start(value: str) -> datetime | None:
    """Parse a NOVA wall-clock timestamp without inventing a time for date-only values."""
    if not re.match(r"^\d{4}-\d{2}-\d{2}[ T_]\d{2}[:.]\d{2}[:.]\d{2}", value):
        return None
    try:
        return datetime.fromisoformat(value[:11] + value[11:19].replace(".", ":") + value[19:])
    except ValueError:
        return None


def load_session_files(
    file_paths: dict[str, str],
    *,
    time_offsets: dict[str, float] | None = None,
    provenance_scope: str | None = None,
    _record_provenance: bool = True,
    skipped_nova_members: list[str] | None = None,
) -> SessionSignals:
    """Load a set of CSV files and return a unified SessionSignals.

    Parameters
    ----------
    file_paths : dict[str, str]
        Mapping from source tag to filesystem path.
        Data sources (e.g. ``"basic"``, ``"advanced"``, ``"at"``) are
        parsed into signals.  Marker sources (``"markers"``,
        ``"region_markers"``) are parsed into the markers DataFrame.
        All keys are optional; at least one data file should be present.
    time_offsets : dict[str, float], optional
        Per-source-tag clock offset in seconds.  Each source's time
        column is shifted by ``-offset`` so all sources share a common
        timeline.  Used for multi-device session linking.
    skipped_nova_members : list[str], optional
        Unrecognized text files from the single-session folder picker.

    Returns
    -------
    SessionSignals
    """
    time_offsets = time_offsets or {}
    data_frames: dict[str, pd.DataFrame] = {}
    marker_frames: list[pd.DataFrame] = []
    finapres_identity: dict[str, str] = {}
    metadata_dict: dict[str, Any] = {
        "_source_metadata": {},
        "_metadata_conflicts": [],
        "_parser_diagnostics": [],
    }
    if skipped_nova_members is not None:
        metadata_dict["skipped_files"] = sorted(skipped_nova_members, key=str.casefold)
        if skipped_nova_members:
            metadata_dict["_parser_diagnostics"].append({
                "severity": "warning",
                "code": "unrecognized_nova_sources",
                "source_tag": "folder",
                "message": (
                    f"Skipped {len(skipped_nova_members)} unrecognized CSV, TXT or TSV file(s). "
                    "Check the skipped files against the recording export."
                ),
                "count": len(skipped_nova_members),
            })

    for source_tag, path in file_paths.items():
        if not path:
            continue
        df, meta, file_type = parse_csv(path)
        # Validate before merging per-source fields. Both the single-session
        # importer and the study worker load NOVA through this path.
        finapres = isinstance(file_type, str) and file_type in FILE_TYPE_TO_SOURCE_TAG
        if finapres:
            for key in IDENTITY_KEYS:
                for field in METADATA_FIELD_MAP[key]:
                    value = str((meta or {}).get(field) or "").strip()
                    if key == "measurement_start":
                        start = finapres_measurement_start(value)
                        if start is not None:
                            value = start.isoformat()
                    if value and finapres_identity.setdefault(key, value) != value:
                        reason = "participants" if key == "participant_id" else "recordings"
                        raise IngestBlockedError(
                            f"The source headers identify different Finapres {reason} "
                            f"({key.replace('_', ' ')}). Choose files from one measurement and participant."
                        )
        for parser_event in df.attrs.get("import_diagnostics", []) or []:
            if isinstance(parser_event, dict):
                metadata_dict["_parser_diagnostics"].append({
                    **copy.deepcopy(parser_event),
                    "source_tag": source_tag,
                })
        source_meta = copy.deepcopy(dict(meta or {}))
        metadata_dict["_source_metadata"][source_tag] = source_meta
        for key, value in source_meta.items():
            if key in {
                "_source_metadata",
                "_metadata_conflicts",
                "_parser_diagnostics",
            }:
                continue
            if finapres and key in IDENTITY_FIELDS:
                if str(value or "").strip():
                    metadata_dict[key] = str(value).strip()
                continue
            if key not in metadata_dict:
                metadata_dict[key] = copy.deepcopy(value)
            elif metadata_dict[key] != value:
                metadata_dict["_metadata_conflicts"].append({
                    "key": str(key),
                    "source_tag": source_tag,
                    "session_value": _json_safe_value(metadata_dict[key]),
                    "source_value": _json_safe_value(value),
                })

        # Apply time offset for multi-device alignment
        offset = time_offsets.get(source_tag, 0.0)
        if abs(offset) > 30.0:
            logger.warning("Large time offset %.1fs for source '%s' — verify device synchronization", offset, source_tag)
        if offset != 0.0 and TIME_COL in df.columns:
            df[TIME_COL] = df[TIME_COL] - offset
            logger.info(
                "Applied time offset %.3fs to source '%s'.",
                -offset, source_tag,
            )

        if source_tag in _MARKER_SOURCE_TAGS:
            df["_source_tag"] = source_tag
            marker_frames.append(df)
        else:
            data_frames[source_tag] = df

    if skipped_nova_members is not None:
        # Inline annotations can repeat across successive numeric rows and
        # fall on different clocks. Only the separate files supply event times.
        event_sources = {frame["_source_tag"].iat[0] for frame in marker_frames if not frame.empty}
        for column, tag, filename in (
            ("Marker", "markers", "Markers"),
            ("Region", "region_markers", "RegionMarkers"),
        ):
            if tag in event_sources or not any(column in df and not df.empty for df in data_frames.values()):
                continue
            metadata_dict["_parser_diagnostics"].append({
                "severity": "warning",
                "code": "missing_marker_source",
                "source_tag": tag,
                "message": (
                    f"The measurement tables contain {column} annotations. "
                    f"Include the matching {filename} file if you need their original event times."
                ),
            })
        if any((frame[TIME_COL] < 0).any() for frame in marker_frames if TIME_COL in frame):
            metadata_dict["_parser_diagnostics"].append({
                "severity": "warning",
                "code": "negative_marker_timestamps",
                "message": (
                    "Some markers precede zero. The simple processor retains those events, "
                    "but analysis blocks must start at zero or later. Check marker and measurement times."
                ),
            })
    markers_df = _merge_markers_dataframes(marker_frames)
    session_signals = build_session_signals(
        data_frames=data_frames,
        markers_df=markers_df,
        metadata=metadata_dict,
        record_provenance=False,
    )
    apply_source_provenance(session_signals, file_paths)
    session_identity = extract_session_identity(session_signals.metadata)
    apply_session_key_override(
        session_signals,
        session_identity.get("session_key", session_signals.session_key),
    )
    session_signals.metadata.update(session_identity)

    # Record alignment info in metadata for provenance
    if any(v != 0.0 for v in time_offsets.values()):
        session_signals.metadata["_time_offsets"] = dict(time_offsets)

    if _record_provenance:
        record_session_ingest_provenance(
            session_signals,
            scope=provenance_scope,
        )
    return session_signals


def load_linked_session(link: "SessionLink") -> SessionSignals:
    """Load a multi-device session from a :class:`SessionLink`.

    Merges all source groups' files, applies per-source time offsets,
    and returns a unified SessionSignals.

    Parameters
    ----------
    link : SessionLink
        The session link with file paths and alignment offsets.

    Returns
    -------
    SessionSignals
    """
    from nova_services.session_linking import build_linked_file_paths

    file_paths, tag_offsets = build_linked_file_paths(link)

    warnings = link.validate()
    for w in warnings:
        logger.warning("SessionLink '%s': %s", link.session_key, w)

    session = load_session_files(
        file_paths,
        time_offsets=tag_offsets,
        _record_provenance=False,
    )

    # Override session key from the link
    session.session_key = link.session_key
    session.metadata["session_key"] = link.session_key
    if link.is_multi_source:
        session.metadata["_multi_source"] = True
        session.metadata["_source_ids"] = [
            g.source_id for g in link.source_groups
        ]

    return record_session_ingest_provenance(
        session,
        scope=link.session_key,
    )


# Signal categories that represent raw continuous waveforms.
# These are routed to raw_signals (Tier 1) instead of signals (Tier 2).
# ECG_BEAT is excluded — it represents detected beat events (beat-level, Tier 2).
_RAW_CATEGORIES: set[SignalCategory] = {
    SignalCategory.ECG_RAW,
    SignalCategory.ACCELEROMETRY,
    SignalCategory.GYROSCOPY,
    SignalCategory.RESPIRATORY,
    SignalCategory.PPG,
    SignalCategory.LIGHT,
}


def build_session_signals(
    data_frames: dict[str, pd.DataFrame] | None = None,
    markers_df: pd.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    record_provenance: bool = True,
    provenance_scope: str | None = None,
) -> SessionSignals:
    """Create a :class:`SessionSignals` from parsed DataFrames.

    Columns whose registered category is a raw continuous type
    (ECG, accelerometry, gyroscopy) are routed to
    ``SessionSignals.raw_signals`` as :class:`RawSignalSeries`.
    All other numeric columns become beat-level :class:`SignalSeries`.

    Parameters
    ----------
    data_frames : dict[str, pd.DataFrame]
        Mapping from source tag (e.g. ``"basic"``, ``"advanced"``,
        ``"adi_ecg"``) to its parsed DataFrame.
    markers_df : pd.DataFrame | None
        Merged marker events.
    metadata : dict | None
        Session-level metadata.
    """
    data_frames = data_frames or {}
    metadata = metadata or {}
    if markers_df is None:
        markers_df = pd.DataFrame(columns=[TIME_COL, "Label"])

    signals: dict[str, SignalSeries] = {}
    raw_signals: dict[str, RawSignalSeries] = {}
    diagnostics = _new_ingest_diagnostics()
    markers_df = _sanitise_markers_dataframe(markers_df, diagnostics)

    # Dynamic descriptors belong to a previous non-NOVA import and must not
    # influence classification of a newly loaded CSV recording.
    from nova_research.signal_registry import clear_dynamic_descriptors

    clear_dynamic_descriptors()

    for parser_event in metadata.get("_parser_diagnostics", []) or []:
        if not isinstance(parser_event, dict):
            continue
        severity = str(parser_event.get("severity", "warning")).lower()
        if severity not in {"warning", "error"}:
            continue
        message = str(parser_event.get("message", "")).strip()
        if not message:
            continue
        context = {
            str(key): value
            for key, value in parser_event.items()
            if key not in {"severity", "code", "message"}
        }
        _record_ingest_event(
            diagnostics,
            severity=severity,
            code=str(parser_event.get("code", "parser_diagnostic")),
            message=message,
            **context,
        )

    for conflict in metadata.get("_metadata_conflicts", []):
        if isinstance(conflict, dict):
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="source_metadata_conflict",
                message=(
                    f"Conflicting source metadata for key "
                    f"'{conflict.get('key', '')}' was preserved per source; "
                    "the first value remains the session-level value."
                ),
                **conflict,
            )

    for source_tag, df in data_frames.items():
        if df is None or df.empty:
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="empty_data_frame",
                message=f"Data source '{source_tag}' contained no rows and was skipped.",
                source_tag=source_tag,
            )
            continue
        if TIME_COL not in df.columns:
            logger.warning("DataFrame for '%s' has no %s column; skipping.", source_tag, TIME_COL)
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="missing_time_column",
                message=f"Data source '{source_tag}' has no {TIME_COL} column and was skipped.",
                source_tag=source_tag,
            )
            continue

        time_values = df[TIME_COL].to_numpy(dtype=np.float64)
        data_cols = [c for c in df.columns if c != TIME_COL and np.issubdtype(df[c].dtype, np.number)]
        if not data_cols:
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="no_numeric_columns",
                message=f"Data source '{source_tag}' had no numeric signal columns to load.",
                source_tag=source_tag,
            )

        for col in data_cols:
            sig_id = build_signal_id(source_tag, col)
            values = df[col].to_numpy(dtype=np.float64)

            # Check registry to determine if this is a raw signal
            desc = get_descriptor_by_column(col, include_dynamic=False)
            is_raw = desc is not None and desc.category in _RAW_CATEGORIES

            if is_raw:
                # Route to raw_signals as RawSignalSeries
                try:
                    fs = estimate_sampling_rate(time_values)
                except ValueError as exc:
                    logger.warning(
                        "Cannot estimate sampling rate for raw column '%s' "
                        "in source '%s': %s — skipping raw signal.",
                        col, source_tag, exc,
                    )
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="raw_sampling_rate_estimation_failed",
                        message=(
                            f"Raw signal '{source_tag}:{col}' could not estimate a sampling "
                            "rate and was skipped."
                        ),
                        source_tag=source_tag,
                        column=col,
                        error=str(exc),
                    )
                    continue
                # Batch SS: parse-time fs-plausibility gate.  The Tier-1
                # detection functions (detect_respiratory_peaks,
                # detect_ecg_peaks) each have their own runtime gate
                # but that only fires minutes later.  Surface clearly-
                # broken metadata at load so the user sees the warning
                # before investing in the pipeline.  Range [0.1, 10000]
                # Hz covers respiration (0.5 Hz) through raw ECG (5 kHz)
                # without letting obvious typos through.
                if not (np.isfinite(fs) and 0.1 <= float(fs) <= 10000.0):
                    logger.warning(
                        "Implausible sampling rate fs=%.3f Hz for raw "
                        "column '%s' in source '%s' (expected 0.1-10000); "
                        "the channel is blocked.",
                        fs, col, source_tag,
                    )
                    _record_ingest_event(
                        diagnostics,
                        severity="error",
                        code="raw_sampling_rate_implausible",
                        message=(
                            f"Raw signal '{source_tag}:{col}' has fs="
                            f"{fs:.3f} Hz outside the plausible range "
                            "[0.1, 10000] Hz and was not loaded."
                        ),
                        source_tag=source_tag,
                        column=col,
                        fs=float(fs),
                    )
                    continue
                finite_raw = np.isfinite(values)
                if not np.all(finite_raw):
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="raw_nonfinite_values_marked_bad",
                        message=(
                            f"Raw signal '{source_tag}:{col}' retained "
                            f"{int(np.count_nonzero(~finite_raw))} non-finite "
                            "sample(s) with an explicit quality mask."
                        ),
                        source_tag=source_tag,
                        column=col,
                        n_missing=int(np.count_nonzero(~finite_raw)),
                    )
                raw_signals[sig_id] = RawSignalSeries(
                    signal_id=sig_id,
                    name=col,
                    source=source_tag,
                    sampling_rate_hz=fs,
                    n_samples=len(values),
                    y_values=values.copy(),
                    x_time_sec=time_values.copy(),
                    quality_mask=finite_raw.copy(),
                    metadata={
                        "original_column": col,
                        "source_file_type": source_tag,
                        "unit": desc.unit if desc else "",
                        "signal_category": desc.category.name if desc else "",
                    },
                )
            else:
                # Route to signals as beat-level SignalSeries
                structural_masks = df.attrs.get(
                    "structural_absence_masks",
                    {},
                )
                valid_time_values, valid_values = _prepare_beat_signal_samples(
                    source_tag=source_tag,
                    column=col,
                    time_values=time_values,
                    values=values,
                    diagnostics=diagnostics,
                    structural_absent_mask=(
                        structural_masks.get(str(col))
                        if isinstance(structural_masks, dict)
                        else None
                    ),
                )
                signals[sig_id] = SignalSeries(
                    signal_id=sig_id,
                    name=col,
                    source=source_tag,
                    x_time_sec=valid_time_values.copy(),
                    y_original=valid_values.copy(),
                    structural_missing_mask=~np.isfinite(valid_values),
                    metadata={
                        "original_column": col,
                        "source_file_type": source_tag,
                        "sampling_rate_hz": _safe_estimate_sr(valid_time_values),
                        "unit": desc.unit if desc else "",
                        "signal_category": desc.category.name if desc else "",
                    },
                )

    segment_regions = extract_segment_regions(markers_df, diagnostics=diagnostics)
    session_key = metadata.get("session_key", "unknown_session")
    _attach_ingest_diagnostics(metadata, diagnostics)

    session_signals = SessionSignals(
        session_key=session_key,
        signals=signals,
        session_metadata=metadata.get("raw_lines", []),
        markers_df=markers_df,
        segment_regions=segment_regions,
        metadata=metadata,
        raw_signals=raw_signals,
    )
    if record_provenance:
        record_session_ingest_provenance(
            session_signals,
            scope=provenance_scope,
        )
    return session_signals


def extract_session_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    """Extract session identification fields from parsed metadata.

    Uses the metadata_field_map from all registered source profiles to
    resolve source-specific field names to generic keys.

    Returns a dict with keys: ``session_key``, ``participant_id``,
    ``measurement_start``, ``measurement_id``, ``device_serial``,
    ``software_version``, and demographic fields (``age_yrs``,
    ``height_cm``, ``weight_kg``, ``sex``).
    """
    # Build unified field map from all registered sources.
    field_map: dict[str, list[str]] = {}
    for profile in get_all_profiles().values():
        for generic_key, source_keys in profile.metadata_field_map.items():
            existing = field_map.get(generic_key, [])
            for k in source_keys:
                if k not in existing:
                    existing.append(k)
            field_map[generic_key] = existing

    def _resolve(generic_key: str, fallback: str = "") -> Any:
        """Try each source-specific field name until one matches."""
        for source_key in field_map.get(generic_key, []):
            val = metadata.get(source_key)
            if val is not None and val != "":
                return val
        return fallback

    identity: dict[str, Any] = {}

    explicit_key = _resolve("session_key", "")

    # session_key: prefer explicit key, fall back to measurement_start timestamp
    measurement_start = _resolve("measurement_start", "")
    if isinstance(explicit_key, str) and explicit_key.strip():
        identity["session_key"] = explicit_key.strip()
    elif isinstance(measurement_start, str) and measurement_start:
        # Normalise to "YYYY-MM-DD_HH.MM.SS" format
        key = measurement_start.replace(" ", "_").replace(":", ".")
        # Strip sub-second parts if present
        key = re.sub(r"\.\d{3,}$", "", key)
        identity["session_key"] = key
    else:
        identity["session_key"] = "unknown_session"
    identity["measurement_start"] = measurement_start if isinstance(measurement_start, str) else ""

    identity["measurement_id"] = _resolve("measurement_id", identity.get("session_key", ""))
    identity["participant_id"] = _resolve("participant_id", "")
    identity["age_yrs"] = _resolve("age_yrs", "")
    identity["height_cm"] = _resolve("height_cm", "")
    identity["weight_kg"] = _resolve("weight_kg", "")
    identity["sex"] = _resolve("sex", "")
    identity["reference"] = _resolve("reference", "")

    # Source file info (internal keys, not from source profiles)
    identity["source_filename"] = metadata.get(
        "_source_filename", metadata.get("source_filename", ""),
    )
    identity["source_relpath"] = metadata.get(
        "_source_relpath", metadata.get("source_relpath", ""),
    )

    identity["device_serial"] = _resolve("device_serial", "")
    identity["software_version"] = _resolve("software_version", "")

    return identity


def apply_session_key_override(
    session_signals: SessionSignals,
    session_key: str,
) -> SessionSignals:
    """Apply an explicit session key to both the object and its metadata."""
    if not session_key:
        return session_signals

    session_signals.session_key = session_key
    if session_signals.metadata is None:
        session_signals.metadata = {}
    session_signals.metadata["session_key"] = session_key
    return session_signals


def apply_source_provenance(
    session_signals: SessionSignals,
    file_paths: dict[str, str] | None = None,
    *,
    study_root: str | Path | None = None,
    primary_path: str | Path | None = None,
) -> SessionSignals:
    """Apply source filename and relative path metadata to a session."""
    source_path = Path(primary_path) if primary_path else _pick_primary_source_path(file_paths)
    if source_path is None:
        return session_signals

    relpath = _build_source_relpath(source_path, study_root)
    if session_signals.metadata is None:
        session_signals.metadata = {}

    session_signals.metadata["_source_filename"] = source_path.name
    session_signals.metadata["source_filename"] = source_path.name
    session_signals.metadata["_source_relpath"] = relpath
    session_signals.metadata["source_relpath"] = relpath
    return session_signals


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _pick_primary_source_path(file_paths: dict[str, str] | None) -> Path | None:
    """Choose the most representative source file for provenance columns."""
    if not file_paths:
        return None
    primary = file_paths.get("basic") or next(iter(file_paths.values()), "")
    return Path(primary) if primary else None


def _normalise_markers_dataframe(markers_df: pd.DataFrame | None) -> pd.DataFrame:
    """Return a canonical marker dataframe with ``Time(sec)`` and ``Label``."""
    if markers_df is None or TIME_COL not in markers_df.columns:
        return pd.DataFrame(columns=[TIME_COL, "Label"])

    df = markers_df.copy()
    if "Label" not in df.columns:
        for label_col in ("RecordingMarker", "Marker", "Region"):
            if label_col in df.columns:
                df = df.rename(columns={label_col: "Label"})
                break
    if "Label" not in df.columns:
        df["Label"] = ""
    return df


def _sanitise_markers_dataframe(
    markers_df: pd.DataFrame | None,
    diagnostics: dict[str, Any],
) -> pd.DataFrame:
    """Return only marker rows with valid, representable timing fields."""
    df = _normalise_markers_dataframe(markers_df)
    if df.empty:
        return df.reset_index(drop=True)

    times = pd.to_numeric(df[TIME_COL], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(times)
    if not np.all(valid):
        for row_index in np.flatnonzero(~valid):
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="marker_non_finite_timestamp_removed",
                message=(
                    f"Marker row {int(row_index)} had a non-finite timestamp "
                    "and was removed from the canonical marker table."
                ),
                row_index=int(row_index),
                label=str(df.iloc[int(row_index)].get("Label", "")),
            )
        df = df.loc[valid].copy()
        times = times[valid]
    df[TIME_COL] = times

    duration_col = next(
        (name for name in _DURATION_COLUMNS if name in df),
        None,
    )
    if duration_col is not None:
        durations = coerce_numeric_with_comma(df[duration_col]).to_numpy(
            dtype=np.float64,
        )
        invalid_duration = ~np.isfinite(durations) | (durations < 0.0)
        if np.any(invalid_duration):
            bad_rows = np.flatnonzero(invalid_duration)
            for row_position in bad_rows:
                _record_ingest_event(
                    diagnostics,
                    severity="warning",
                    code="marker_invalid_duration_removed",
                    message=(
                        f"Marker row {int(row_position)} had a non-finite or "
                        "negative duration and was removed."
                    ),
                    row_index=int(row_position),
                )
            keep = ~invalid_duration
            df = df.loc[keep].copy()
            durations = durations[keep]
        if duration_col != "Duration(sec)":
            df = df.drop(columns=[duration_col])
        df["Duration(sec)"] = durations

    return df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)


def _merge_markers_dataframes(marker_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge markers and region markers without letting one overwrite the other."""
    normalised = [
        _normalise_markers_dataframe(frame)
        for frame in marker_frames
    ]
    valid_frames = [frame for frame in normalised if not frame.empty]
    if not valid_frames:
        return pd.DataFrame(columns=[TIME_COL, "Label"])

    # A missing duration column denotes point events; a bad value in a
    # declared column still needs the normal validation and diagnostic.
    for frame in valid_frames:
        duration_columns = [name for name in _DURATION_COLUMNS if name in frame]
        if len(duration_columns) > 1:
            raise IngestBlockedError("Multiple marker duration columns. Keep one duration column per file.")
        if duration_columns:
            frame.rename(columns={duration_columns[0]: "Duration(sec)"}, inplace=True)
    if any("Duration(sec)" in frame for frame in valid_frames):
        for frame in valid_frames:
            if "Duration(sec)" not in frame:
                frame["Duration(sec)"] = 0.0

    merged = pd.concat(valid_frames, ignore_index=True, sort=False)
    if TIME_COL in merged.columns:
        merged = merged.sort_values(
            by=TIME_COL,
            kind="stable",
            na_position="last",
        ).reset_index(drop=True)
    return merged


def _build_source_relpath(
    source_path: Path,
    study_root: str | Path | None,
) -> str:
    """Build a stable relative provenance path for a source file."""
    if study_root:
        try:
            relpath = source_path.resolve().relative_to(Path(study_root).resolve())
            return relpath.as_posix()
        except ValueError:
            pass
    return Path(source_path.parent.name, source_path.name).as_posix()


def _parse_metadata_lines(raw_lines: list[str]) -> dict[str, Any]:
    """Turn raw metadata header lines into a key-value dict."""
    result: dict[str, Any] = {"raw_lines": list(raw_lines)}
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        # Try "Key: Value" or "Key=Value"
        for sep in (":", "="):
            if sep in line:
                key, _, value = line.partition(sep)
                key = key.strip()
                value = value.strip()
                if key:
                    result[key] = value
                break
    return result


_REGION_MARKER_SUFFIXES: list[tuple[str, str]] = [
    # (start-suffix, end-suffix), case-insensitive, ordered by specificity
    # so that " start" wins over "start" (otherwise "BaselineStreamStarts"
    # would match "starts" then "tarts" depending on order).
    (" start", " end"),
    ("_start", "_end"),
    ("-start", "-end"),
    ("starts", "ends"),
    ("start", "end"),
]


def _parse_region_marker(label: str) -> tuple[str, str] | None:
    """Try to parse *label* as a region marker.

    Returns ``(role, base)`` where ``role`` is ``"start"`` or ``"end"``
    and ``base`` is the segment name with the suffix stripped, or
    ``None`` if no recognised suffix matched.

    Recognises (case-insensitive) several common conventions:
    ``"X start"`` / ``"X end"``, ``"X_start"`` / ``"X_end"``,
    ``"XStarts"`` / ``"XEnds"`` (camel-case plural, e.g.
    ``BaselineStarts``), and bare ``"Xstart"`` / ``"Xend"``.
    """
    if not label:
        return None
    cleaned = label.strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    for start_sfx, end_sfx in _REGION_MARKER_SUFFIXES:
        if lowered.endswith(start_sfx):
            base = cleaned[: -len(start_sfx)].rstrip(" _-")
            if base:
                return "start", base
            return None
        if lowered.endswith(end_sfx):
            base = cleaned[: -len(end_sfx)].rstrip(" _-")
            if base:
                return "end", base
            return None
    return None


def _nova_region_boundaries(markers: pd.DataFrame) -> pd.DataFrame:
    """Choose one complete source per region without altering the event table."""
    if "_source_tag" not in markers:
        return markers
    sources = markers["_source_tag"].to_numpy()
    if not {"markers", "region_markers"}.issubset(set(sources)):
        return markers
    boundaries: dict[str, dict[str, set[tuple[str, float]]]] = {}
    rows_by_label: dict[str, list[int]] = {}
    for index, (source, label, t) in enumerate(zip(sources, markers["Label"], markers[TIME_COL])):
        if source not in {"markers", "region_markers"}:
            continue
        parsed = _parse_region_marker(str(label))
        if parsed is None:
            continue
        role, base = parsed
        key = base.casefold()
        boundaries.setdefault(key, {}).setdefault(source, set()).add((role, float(t)))
        if source == "markers":
            rows_by_label.setdefault(key, []).append(index)
    keep = np.ones(len(markers), dtype=bool)
    for key, times in boundaries.items():
        if len(times) < 2:
            continue
        if times["markers"] != times["region_markers"]:
            raise IngestBlockedError(
                f"Conflicting region boundaries for '{key}' in Markers and RegionMarkers. "
                "Check the times, then use Open files to select the measurement files "
                "and only the correct marker source."
            )
        # Exact copies can be paired once, using the dedicated region source.
        keep[rows_by_label[key]] = False
    return markers.loc[keep]


def extract_segment_regions(
    markers_df: pd.DataFrame,
    diagnostics: dict[str, Any] | None = None,
) -> list[dict[str, float]]:
    """Build segment region dicts from region-marker pairs in a markers DataFrame.

    Matches several start/end naming conventions (see
    ``_parse_region_marker``). Pairs are matched case-insensitively on
    the base name so ``BaselineStarts`` ↔ ``BaselineEnds`` works
    regardless of whether the recording uses the spaced or
    camel-case variant.
    """
    regions: list[dict[str, float]] = []
    if markers_df is None or markers_df.empty:
        return regions
    if TIME_COL not in markers_df.columns or "Label" not in markers_df.columns:
        if diagnostics is not None:
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="markers_missing_required_columns",
                message=(
                    f"Markers data is missing required columns ({TIME_COL}, Label); "
                    "region markers were ignored."
                ),
            )
        return regions

    markers_df = _nova_region_boundaries(markers_df)
    # Look for paired region markers (start/end pattern)
    # Extract columns to arrays to avoid per-row pandas overhead
    _times = markers_df[TIME_COL].to_numpy(dtype=np.float64)
    _labels = markers_df["Label"].astype(str).to_numpy()
    _row_indices = markers_df.index.to_numpy()
    # Keyed by case-folded base label so "Baseline" and "baseline"
    # match each other; we keep the original case for the label field.
    open_regions: dict[str, tuple[float, str]] = {}
    for _i in range(len(_times)):
        row_index = _row_indices[_i]
        t = float(_times[_i])
        if not np.isfinite(t):
            logger.warning(
                "Skipping marker row with non-finite timestamp at index %s", row_index,
            )
            if diagnostics is not None:
                _record_ingest_event(
                    diagnostics,
                    severity="warning",
                    code="marker_non_finite_timestamp",
                    message=f"Marker row {row_index} has a non-finite timestamp and was skipped.",
                    row_index=row_index,
                    label=_labels[_i],
                )
            continue
        label = _labels[_i]
        parsed = _parse_region_marker(label)
        if parsed is None:
            continue
        role, base_label = parsed
        base_key = base_label.casefold()
        if role == "start":
            if base_key in open_regions:
                prev_t, _prev_label = open_regions[base_key]
                if "_source_tag" in markers_df and markers_df["_source_tag"].iat[_i] in {
                    "markers", "region_markers",
                }:
                    if prev_t == t:
                        continue
                    raise IngestBlockedError(
                        f"Conflicting start times for region '{base_label}' ({prev_t:g} and {t:g} s). "
                        "Correct the marker export or use Open files to omit this marker source."
                    )
                logger.warning(
                    "Duplicate start for region '%s' at t=%.3f overwrites "
                    "previous start at t=%.3f (no matching end was found "
                    "between them). Only the last start will be paired.",
                    base_label, t, prev_t,
                )
            open_regions[base_key] = (t, base_label)
        elif role == "end":
            if base_key in open_regions:
                start_t, kept_label = open_regions.pop(base_key)
                if t <= start_t:
                    logger.warning(
                        "Region '%s' has end %.3f at or before start %.3f; "
                        "the invalid region was skipped.",
                        kept_label,
                        t,
                        start_t,
                    )
                    if diagnostics is not None:
                        _record_ingest_event(
                            diagnostics,
                            severity="warning",
                            code="region_nonpositive_duration",
                            message=(
                                f"Region '{kept_label}' ended at or before its "
                                "start and was not created."
                            ),
                            label=kept_label,
                            start_sec=start_t,
                            stop_sec=t,
                        )
                    continue
                regions.append({
                    "start": start_t,
                    "stop": t,
                    "label": kept_label,
                })
            else:
                logger.warning(
                    "Region end marker for '%s' at t=%.3f has no matching "
                    "start marker — this region will be SKIPPED.  "
                    "Check marker labels in the CSV.",
                    base_label, t,
                )
                if diagnostics is not None:
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="region_end_without_start",
                        message=(
                            f"Region marker '{base_label} end' at t={t:.3f} had no matching "
                            f"'{base_label} start' marker, so no marker-derived segment was "
                            "created. The marker event itself remains available."
                        ),
                        label=base_label,
                        time_sec=round(t, 6),
                    )

    if open_regions:
        for _key, (start_t, label) in open_regions.items():
            logger.warning(
                "Region start marker for '%s' at t=%.3f has no matching "
                "end marker — this region will be SKIPPED.  "
                "Check marker labels in the CSV.",
                label, start_t,
            )
            if diagnostics is not None:
                _record_ingest_event(
                    diagnostics,
                    severity="warning",
                    code="region_start_without_end",
                    message=(
                        f"Region marker '{label} start' at t={start_t:.3f} had no matching "
                        f"'{label} end' marker, so no marker-derived segment was created. "
                        "The marker event itself remains available."
                    ),
                    label=label,
                    time_sec=round(start_t, 6),
                )

    return regions


# ------------------------------------------------------------------
# Multi-format import: ParsedRecording → SessionSignals
# ------------------------------------------------------------------

# Source-format string → short source tag used in signal IDs.
_FORMAT_SOURCE_TAGS: dict[str, str] = {
    "labchart_mat": "mat",
    "edf": "edf",
    "generic_text": "imported",
    "adicht": "adicht",
}

# Signal categories routed to Tier 1 (RawSignalSeries) during multi-format
# import.  Kept in sync with _RAW_CATEGORIES above.
_IMPORT_RAW_CATEGORIES: set[SignalCategory] = _RAW_CATEGORIES


def load_from_parsed_recording(
    recording: "ParsedRecording",
    channel_mapping: dict[str, ColumnAssignment],
    *,
    filename: str = "",
    progress_callback: Callable[[str, float], None] | None = None,
    provenance_scope: str | None = None,
) -> SessionSignals:
    """Convert a :class:`ParsedRecording` + user mapping into :class:`SessionSignals`.

    Parameters
    ----------
    recording : ParsedRecording
        Format-agnostic intermediate representation produced by a parser.
    channel_mapping : dict[str, ColumnAssignment]
        Maps the source channel's import key to its assignment. Channels absent from
        the mapping or mapped with ``category=None`` are skipped.
    filename : str, optional
        Original filename, used to derive the session key (stem with spaces
        replaced by underscores).
    progress_callback : callable, optional
        Called as ``progress_callback(message, fraction)`` while mapped
        channels are converted. Fractions are in the range ``0..1``.

    Returns
    -------
    SessionSignals
    """
    from nova_research.signal_registry import clear_dynamic_descriptors

    # Clear stale descriptors from any previous import in this session
    clear_dynamic_descriptors()

    source_tag = _FORMAT_SOURCE_TAGS.get(recording.source_format, "imported")

    signals: dict[str, SignalSeries] = {}
    raw_signals: dict[str, RawSignalSeries] = {}
    diagnostics = _new_ingest_diagnostics()

    # Preserve structured parser diagnostics at the canonical boundary.
    structured_parser_messages: set[str] = set()
    for parser_event in getattr(recording, "import_diagnostics", []) or []:
        if not isinstance(parser_event, dict):
            continue
        severity = str(parser_event.get("severity", "warning")).lower()
        if severity not in {"warning", "error"}:
            # Informational parser notes remain available in source_recording
            # metadata but do not inflate actionable warning counts.
            continue
        message = str(parser_event.get("message", "")).strip()
        if not message:
            continue
        structured_parser_messages.add(message)
        context = {
            str(key): value
            for key, value in parser_event.items()
            if key not in {"severity", "code", "message"}
        }
        _record_ingest_event(
            diagnostics,
            severity=severity,
            code=str(parser_event.get("code", "parser_diagnostic")),
            message=message,
            **context,
        )

    # Backward-compatible warning strings from parsers without structured
    # diagnostics are still retained, without duplicating structured events.
    for warning_msg in getattr(recording, "import_warnings", []):
        if str(warning_msg) in structured_parser_messages:
            continue
        _record_ingest_event(
            diagnostics,
            severity="warning",
            code="parser_warning",
            message=str(warning_msg),
        )

    def emit_progress(message: str, fraction: float) -> None:
        if progress_callback is None:
            return
        bounded = max(0.0, min(1.0, float(fraction)))
        progress_callback(message, bounded)

    identities = import_channel_names([ch.name for ch in recording.channels])
    mapped = []
    legacy_units: dict[str, str] = {}
    for ch, identity in zip(recording.channels, identities):
        assignment = channel_mapping.get(identity.mapping_key)
        if assignment is None and identity.mapping_key != ch.name:
            # Older studies used one assignment for all channels with this label.
            assignment = channel_mapping.get(ch.name)
            if assignment is not None and assignment.category is not None:
                if legacy_units.setdefault(ch.name, ch.unit) != ch.unit:
                    raise ValueError(
                        f"Saved mapping for duplicate channel '{ch.name}' is ambiguous "
                        "because the source units differ. Reconfigure Import to select "
                        "and map each channel individually."
                    )
        if assignment is not None and assignment.category is not None:
            mapped.append((ch, identity, assignment))
    mapped_channel_count = len(mapped)
    progress_total = max(1, mapped_channel_count)
    processed_mapped = 0
    emit_progress("Preparing mapped channels...", 0.0)

    for ch, identity, assignment in mapped:
        processed_mapped += 1
        channel_start = 0.95 * (processed_mapped - 1) / progress_total
        channel_end = 0.95 * processed_mapped / progress_total
        emit_progress(
            f"Building signal {processed_mapped}/{progress_total}: {ch.name}",
            channel_start,
        )

        try:
            category = SignalCategory[assignment.category]
        except KeyError:
            _record_ingest_event(
                diagnostics,
                severity="error",
                code="unknown_signal_category",
                message=(
                    f"Channel '{ch.name}' uses unknown category "
                    f"{assignment.category!r} and was not loaded."
                ),
                channel_name=ch.name,
                category=assignment.category,
            )
            continue
        sig_id = build_signal_id(source_tag, identity.signal_name)

        declared_unit = str(assignment.unit or ch.unit or "").strip()
        try:
            normalized = normalize_imported_values(
                category,
                declared_unit,
                ch.samples,
            )
        except UnitNormalizationError as exc:
            _record_ingest_event(
                diagnostics,
                severity="error",
                code="unit_normalization_failed",
                message=f"Channel '{ch.name}' was not loaded: {exc}",
                channel_name=ch.name,
                category=category.name,
                unit=declared_unit,
            )
            continue
        normalized_values = normalized.values
        unit_metadata = {
            "unit": normalized.canonical_unit,
            "original_unit": normalized.original_unit,
            "unit_scale_factor": normalized.scale_factor,
            "source_format": recording.source_format,
            "signal_category": category.name,
            "source_channel_name": ch.name,
            "channel_mapping_key": identity.mapping_key,
        }
        if normalized.scale_factor != 1.0:
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="unit_values_converted",
                message=(
                    f"Channel '{ch.name}' was converted from "
                    f"{normalized.original_unit} to {normalized.canonical_unit}."
                ),
                channel_name=ch.name,
                category=category.name,
                original_unit=normalized.original_unit,
                canonical_unit=normalized.canonical_unit,
                scale_factor=normalized.scale_factor,
            )

        if identity.signal_name != ch.name:
            _record_ingest_event(
                diagnostics,
                severity="warning",
                code="duplicate_channel_name",
                message=(
                    f"Duplicate channel '{ch.name}' was renamed to "
                    f"'{sig_id}'."
                ),
                channel_name=ch.name,
                renamed_signal_id=sig_id,
            )

        dynamic_descriptor = SignalDescriptor(
            column_name=identity.signal_name,
            canonical_alias=identity.signal_name.lower().replace(" ", "_"),
            category=category,
            unit=normalized.canonical_unit,
            source_type=source_tag,
            is_beat_derived=(category not in _IMPORT_RAW_CATEGORIES),
        )

        if category in _IMPORT_RAW_CATEGORIES:
            # Tier 1 raw signal
            if ch.timestamps is not None:
                # Irregular sampling — store explicit timestamps and estimate fs
                try:
                    fs = estimate_sampling_rate(ch.timestamps)
                except ValueError as exc:
                    if len(ch.timestamps) < 2:
                        logger.warning("Channel '%s' has only one sample — skipping", ch.name)
                        _record_ingest_event(
                            diagnostics,
                            severity="warning",
                            code="raw_single_sample_skipped",
                            message=f"Raw channel '{ch.name}' has only one sample and was skipped.",
                            channel_name=ch.name,
                        )
                        continue
                    logger.warning(
                        "Channel '%s': could not estimate raw sampling rate — skipping: %s",
                        ch.name,
                        exc,
                    )
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="raw_sampling_rate_estimation_failed",
                        message=(
                            f"Raw channel '{ch.name}' could not estimate a "
                            f"sampling rate: {exc}"
                        ),
                        channel_name=ch.name,
                        error=str(exc),
                    )
                    continue
                if not (0.1 <= float(fs) <= 10000.0):
                    _record_ingest_event(
                        diagnostics,
                        severity="error",
                        code="raw_sampling_rate_implausible",
                        message=(
                            f"Raw channel '{ch.name}' has fs={fs:.6g} Hz "
                            "outside [0.1, 10000] Hz and was not loaded."
                        ),
                        channel_name=ch.name,
                        fs=float(fs),
                    )
                    continue
                metadata = dict(unit_metadata)
                # Attach empirical per-block sampling rate analysis
                from nova_services.study_service import estimate_effective_sampling_rate
                try:
                    rate_info = estimate_effective_sampling_rate(ch.timestamps)
                    metadata["effective_sampling_rate"] = rate_info
                except ValueError:
                    logger.warning(
                        "Could not estimate effective sampling rate for '%s'.",
                        ch.name,
                    )
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="effective_sampling_rate_estimation_failed",
                        message=(
                            f"Raw channel '{ch.name}' could not estimate an effective "
                            "sampling-rate summary."
                        ),
                        channel_name=ch.name,
                    )
                finite_raw = np.isfinite(normalized_values)
                if not np.all(finite_raw):
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="raw_nonfinite_values_marked_bad",
                        message=(
                            f"Raw channel '{ch.name}' retained "
                            f"{int(np.count_nonzero(~finite_raw))} non-finite "
                            "sample(s) with an explicit quality mask."
                        ),
                        channel_name=ch.name,
                        n_missing=int(np.count_nonzero(~finite_raw)),
                    )
                raw_signals[sig_id] = RawSignalSeries(
                    signal_id=sig_id,
                    name=identity.signal_name,
                    source=source_tag,
                    sampling_rate_hz=fs,
                    n_samples=len(ch.samples),
                    y_values=_copy_import_array_with_progress(
                        normalized_values,
                        progress_callback=progress_callback,
                        message=(
                            f"Copying samples for signal "
                            f"{processed_mapped}/{progress_total}: {ch.name}"
                        ),
                        start_fraction=channel_start,
                        end_fraction=(
                            channel_start + (channel_end - channel_start) * 0.9
                        ),
                    ),
                    x_time_sec=_copy_import_array_with_progress(
                        ch.timestamps,
                        progress_callback=progress_callback,
                        message=(
                            f"Copying timestamps for signal "
                            f"{processed_mapped}/{progress_total}: {ch.name}"
                        ),
                        start_fraction=(
                            channel_start + (channel_end - channel_start) * 0.9
                        ),
                        end_fraction=channel_end,
                    ),
                    quality_mask=finite_raw.copy(),
                    metadata=metadata,
                )
            else:
                # Uniform sampling rate
                fs = float(ch.sampling_rate)
                if not (np.isfinite(fs) and 0.1 <= fs <= 10000.0):
                    _record_ingest_event(
                        diagnostics,
                        severity="error",
                        code="raw_sampling_rate_implausible",
                        message=(
                            f"Raw channel '{ch.name}' has fs={fs!r} Hz outside "
                            "[0.1, 10000] Hz and was not loaded."
                        ),
                        channel_name=ch.name,
                        fs=fs,
                    )
                    continue
                finite_raw = np.isfinite(normalized_values)
                if not np.all(finite_raw):
                    _record_ingest_event(
                        diagnostics,
                        severity="warning",
                        code="raw_nonfinite_values_marked_bad",
                        message=(
                            f"Raw channel '{ch.name}' retained "
                            f"{int(np.count_nonzero(~finite_raw))} non-finite "
                            "sample(s) with an explicit quality mask."
                        ),
                        channel_name=ch.name,
                        n_missing=int(np.count_nonzero(~finite_raw)),
                    )
                raw_signals[sig_id] = RawSignalSeries(
                    signal_id=sig_id,
                    name=identity.signal_name,
                    source=source_tag,
                    sampling_rate_hz=fs,
                    n_samples=len(ch.samples),
                    y_values=_copy_import_array_with_progress(
                        normalized_values,
                        progress_callback=progress_callback,
                        message=(
                            f"Copying samples for signal "
                            f"{processed_mapped}/{progress_total}: {ch.name}"
                        ),
                        start_fraction=channel_start,
                        end_fraction=channel_end,
                    ),
                    x_time_sec=None,
                    quality_mask=finite_raw.copy(),
                    metadata=dict(unit_metadata),
                )
        else:
            # Beat-level / derived signal → SignalSeries
            if ch.timestamps is not None:
                x_time = _copy_import_array_with_progress(
                    ch.timestamps,
                    progress_callback=progress_callback,
                    message=(
                        f"Copying timestamps for signal "
                        f"{processed_mapped}/{progress_total}: {ch.name}"
                    ),
                    start_fraction=channel_start,
                    end_fraction=(
                        channel_start + (channel_end - channel_start) * 0.3
                    ),
                )
            else:
                # Synthesise time axis from sampling rate
                x_time = _synthesise_time_axis_with_progress(
                    len(ch.samples),
                    ch.sampling_rate,
                    progress_callback=progress_callback,
                    message=(
                        f"Generating time axis for signal "
                        f"{processed_mapped}/{progress_total}: {ch.name}"
                    ),
                    start_fraction=channel_start,
                    end_fraction=(
                        channel_start + (channel_end - channel_start) * 0.3
                    ),
                )

            y_original = _copy_import_array_with_progress(
                normalized_values,
                progress_callback=progress_callback,
                message=(
                    f"Copying values for signal "
                    f"{processed_mapped}/{progress_total}: {ch.name}"
                ),
                start_fraction=(
                    channel_start + (channel_end - channel_start) * 0.3
                ),
                end_fraction=channel_end,
            )
            x_time, y_original = _prepare_beat_signal_samples(
                source_tag=source_tag,
                column=ch.name,
                time_values=x_time,
                values=y_original,
                diagnostics=diagnostics,
            )
            signals[sig_id] = SignalSeries(
                signal_id=sig_id,
                name=identity.signal_name,
                source=source_tag,
                x_time_sec=x_time,
                y_original=y_original,
                structural_missing_mask=~np.isfinite(y_original),
                metadata=dict(unit_metadata),
            )

        # Register only channels that successfully crossed all validation
        # gates; rejected channels must not influence downstream routing.
        if sig_id in signals or sig_id in raw_signals:
            register_descriptor(dynamic_descriptor)

        emit_progress(
            f"Built signal {processed_mapped}/{progress_total}: {ch.name}",
            channel_end,
        )

    # --- Markers ---
    emit_progress("Finalizing markers and segments...", 0.98)
    if recording.markers:
        markers_df = pd.DataFrame({
            TIME_COL: [m.time_sec for m in recording.markers],
            "Label": [m.label for m in recording.markers],
            "Duration(sec)": [m.duration_sec for m in recording.markers],
            "_source_tag": recording.source_format or "parsed",
        })
    else:
        markers_df = pd.DataFrame(
            columns=[TIME_COL, "Label", "Duration(sec)", "_source_tag"],
        )
    markers_df = _sanitise_markers_dataframe(markers_df, diagnostics)

    # --- Segment regions from marker pairs ---
    segment_regions = extract_segment_regions(markers_df, diagnostics=diagnostics)

    # --- Session key from filename ---
    if filename:
        session_key = Path(filename).stem.replace(" ", "_")
    else:
        session_key = "imported_session"

    # --- Session metadata ---
    meta_parts: list[str] = []
    if recording.source_format:
        meta_parts.append(f"format={recording.source_format}")
    if recording.file_paths:
        meta_parts.append(f"files={','.join(recording.file_paths)}")
    if recording.metadata:
        for k, v in recording.metadata.items():
            meta_parts.append(f"{k}={v}")
    session_metadata_str = "; ".join(meta_parts) if meta_parts else ""
    session_metadata = {
        "source_format": recording.source_format,
        "imported": True,
        "source_recording": {
            "source_format": recording.source_format,
            "file_paths": list(recording.file_paths),
            "metadata": copy.deepcopy(dict(recording.metadata or {})),
            "import_warnings": list(recording.import_warnings or []),
            "import_diagnostics": copy.deepcopy(
                list(getattr(recording, "import_diagnostics", []) or []),
            ),
        },
    }
    if recording.channels and not signals and not raw_signals:
        _record_ingest_event(
            diagnostics,
            severity="warning",
            code="no_channels_loaded",
            message="Import mapping produced no loadable signals from this recording.",
            channel_count=len(recording.channels),
            mapped_channel_count=mapped_channel_count,
        )
    _attach_ingest_diagnostics(session_metadata, diagnostics)
    emit_progress("Imported signals ready", 1.0)

    session_signals = SessionSignals(
        session_key=session_key,
        signals=signals,
        session_metadata=[session_metadata_str] if session_metadata_str else [],
        markers_df=markers_df,
        segment_regions=segment_regions,
        metadata=session_metadata,
        raw_signals=raw_signals,
    )
    return record_session_ingest_provenance(
        session_signals,
        scope=provenance_scope,
    )
