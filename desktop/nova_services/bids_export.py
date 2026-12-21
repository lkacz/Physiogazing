# nova_services/bids_export.py
"""BIDS-targeted folder export from a StudyFile.

The optional official-validator report determines whether a particular
dataset passes the checked BIDS rules; merely completing export does not
establish compliance.

Writes BIDS-targeted artifacts including:
- ``_physio.tsv.gz`` (gzipped headerless TSV) for physiological data
- ``_motion.tsv`` (headerless TSV) + ``_channels.tsv`` for motion data
- JSON sidecars with applicable fields populated from available metadata
"""
from __future__ import annotations

import contextlib
import copy
import gzip
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT
from typing import Any, Callable

import numpy as np

from nova_services.app_metadata import APP_NAME, APP_VERSION
from nova_services.diagnostic_recorder import diag
from nova_services.segment_review_artifacts import build_segment_review_artifacts
from nova_services.study_model import (
    Recording,
    StudyFile,
    group_path,
    is_unfilled_builder_slot,
)
from nova_services.tier1_export_metadata import (
    build_tier1_study_export_readiness,
)

# Column name for the structural-group (cohort) membership in participants.tsv.
# Deliberately NOT "group" — that column already carries the experimental-group
# label from demographics. Kept as a constant so it can be made user-renamable
# (e.g. "dyad") once a metadata field exists for it.
COHORT_COLUMN = "cohort"
GROUP_LEVEL_COLUMN_PREFIX = "group_level"

logger = logging.getLogger(__name__)

_BIDS_VERSION = "1.11.1"
_SUPERNOVA_VERSION = APP_VERSION


@dataclass(frozen=True)
class _BIDSDataPayload:
    columns: list[str]
    data: np.ndarray
    sampling_frequency_hz: float | None
    start_time_sec: float | None
    source: str
    time_axis: np.ndarray | None = None
    # Per-column SI/derived units, parallel to ``columns``. Empty string
    # marks a column whose unit could not be resolved from signal metadata.
    column_units: tuple[str, ...] = ()


def _format_bids_sample_value(value: float) -> str:
    """Return shortest round-tripping text for a finite raw BIDS sample."""
    return repr(float(value))


def _signal_column_name(signal_id: str, signal: Any) -> str:
    metadata = getattr(signal, "metadata", None)
    if isinstance(metadata, dict):
        original = str(metadata.get("original_column", "") or "").strip()
        if original:
            return original
    name = str(getattr(signal, "name", "") or "").strip()
    return name or str(signal_id)


def _bids_unit_text(value: Any) -> str:
    """Return a trimmed unit string, or empty when not usable."""
    text = str(value or "").strip()
    return text


def _resolve_signal_unit(signal: Any, *, recording: Recording) -> str:
    """Resolve a column's measurement unit for the BIDS sidecar.

    Prefers explicit signal metadata (``unit``/``units``), then falls back
    to the recording's ``column_mapping`` keyed by the source column name.
    Returns an empty string when no unit is known so the caller can decide
    whether to emit a per-column ``Units`` entry.
    """
    metadata = getattr(signal, "metadata", None)
    if isinstance(metadata, dict):
        for key in ("unit", "units", "Unit", "Units"):
            unit = _bids_unit_text(metadata.get(key))
            if unit:
                return unit
    column_name = _signal_column_name(getattr(signal, "signal_id", ""), signal)
    return _mapped_column_unit(recording, column_name)


def _mapped_column_unit(recording: Recording, column_name: str) -> str:
    mapping = getattr(recording, "column_mapping", None)
    if isinstance(mapping, dict):
        for candidate in (
            mapping.get(column_name),
            mapping.get(column_name.strip()),
            mapping.get(column_name.lower()),
        ):
            if isinstance(candidate, dict):
                for key in ("units", "unit", "Units", "Unit"):
                    unit = _bids_unit_text(candidate.get(key))
                    if unit:
                        return unit
    return ""


def _as_1d_float_array(value: Any, *, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional; got shape {array.shape}.")
    return array


def _ensure_valid_time_axis(time_axis: np.ndarray, *, label: str) -> None:
    if time_axis.ndim != 1:
        raise ValueError(f"{label} time axis must be one-dimensional.")
    if not np.all(np.isfinite(time_axis)):
        raise ValueError(f"{label} time axis contains non-finite values.")
    if len(time_axis) > 1 and np.any(np.diff(time_axis) <= 0.0):
        raise ValueError(f"{label} time axis is not strictly increasing.")


def _time_grids_match(reference: np.ndarray, candidate: np.ndarray) -> bool:
    return (
        reference.shape == candidate.shape
        and np.allclose(reference, candidate, rtol=1e-10, atol=1e-12)
    )


def _estimate_time_axis_frequency(
    time_axis: np.ndarray,
    *,
    fallback_hz: float | None = None,
) -> float | None:
    if len(time_axis) >= 2:
        from nova_services.tier1_model import estimate_sampling_rate

        diffs = np.diff(time_axis)
        median_dt = float(np.median(diffs))
        if median_dt <= 0 or not np.allclose(
            diffs,
            median_dt,
            rtol=1e-6,
            atol=1e-12,
        ):
            raise ValueError(
                "time axis is not uniformly sampled enough for a BIDS "
                "SamplingFrequency-based data file."
            )
        return float(estimate_sampling_rate(time_axis))
    if fallback_hz is None:
        return None
    frequency = float(fallback_hz)
    if not np.isfinite(frequency) or frequency <= 0:
        return None
    return frequency


def _raw_signal_time_axis(raw_signal: Any) -> np.ndarray:
    n_samples = int(getattr(raw_signal, "n_samples", 0))
    x_time = getattr(raw_signal, "x_time_sec", None)
    if x_time is not None:
        time_axis = _as_1d_float_array(
            x_time,
            label=f"raw signal {getattr(raw_signal, 'signal_id', '<unknown>')} x_time_sec",
        )
        if len(time_axis) != n_samples:
            raise ValueError(
                f"raw signal {getattr(raw_signal, 'signal_id', '<unknown>')} "
                f"x_time_sec length ({len(time_axis)}) != n_samples ({n_samples})."
            )
        _ensure_valid_time_axis(
            time_axis,
            label=f"raw signal {getattr(raw_signal, 'signal_id', '<unknown>')}",
        )
        return time_axis

    sampling_rate = float(getattr(raw_signal, "sampling_rate_hz", float("nan")))
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError(
            f"raw signal {getattr(raw_signal, 'signal_id', '<unknown>')} has "
            f"invalid sampling_rate_hz={sampling_rate!r}."
        )
    return np.arange(n_samples, dtype=np.float64) / sampling_rate


def _validate_recording_sampling_frequency(
    recording: Recording,
    payload_frequency: float | None,
    *,
    context: str,
) -> float | None:
    if payload_frequency is None:
        return None
    parsed_frequency = float(payload_frequency)
    if not np.isfinite(parsed_frequency) or parsed_frequency <= 0:
        raise ValueError(
            f"{context}: parsed signal snapshot produced invalid sampling "
            f"frequency {payload_frequency!r}."
        )
    if recording.sampling_frequency_hz is None:
        return parsed_frequency
    metadata_frequency = float(recording.sampling_frequency_hz)
    if not np.isclose(
        metadata_frequency,
        parsed_frequency,
        rtol=1e-6,
        atol=1e-9,
    ):
        raise ValueError(
            f"{context}: recording metadata SamplingFrequency "
            f"{metadata_frequency:g} Hz does not match the parsed signal "
            f"snapshot frequency {parsed_frequency:g} Hz. Update recording "
            "metadata or reload the recording before BIDS export."
        )
    return parsed_frequency


def _raw_signals_to_bids_payload(
    raw_signals: dict[str, Any],
    *,
    recording: Recording,
    recording_context: str,
) -> _BIDSDataPayload:
    columns: list[str] = []
    units: list[str] = []
    values: list[np.ndarray] = []
    reference_time: np.ndarray | None = None
    reference_frequency: float | None = None

    for signal_id, raw_signal in raw_signals.items():
        y_values = _as_1d_float_array(
            getattr(raw_signal, "y_values", None),
            label=f"raw signal {signal_id} y_values",
        )
        expected_n = int(getattr(raw_signal, "n_samples", len(y_values)))
        if len(y_values) != expected_n:
            raise ValueError(
                f"raw signal {signal_id} y_values length ({len(y_values)}) "
                f"!= n_samples ({expected_n})."
            )
        time_axis = _raw_signal_time_axis(raw_signal)
        if len(time_axis) != len(y_values):
            raise ValueError(
                f"raw signal {signal_id} time length ({len(time_axis)}) "
                f"!= value length ({len(y_values)})."
            )

        if reference_time is None:
            reference_time = time_axis
            reference_frequency = _estimate_time_axis_frequency(
                time_axis,
                fallback_hz=getattr(raw_signal, "sampling_rate_hz", None),
            )
        elif not _time_grids_match(reference_time, time_axis):
            raise ValueError(
                f"{recording_context}: raw signals do not share one BIDS time "
                "grid. Multi-rate or shifted channels must be split into "
                "separate BIDS recordings rather than left-aligned into one "
                "TSV."
            )

        columns.append(_signal_column_name(signal_id, raw_signal))
        units.append(_resolve_signal_unit(raw_signal, recording=recording))
        values.append(y_values)

    if not values or reference_time is None:
        raise ValueError(f"{recording_context}: no raw signals were available.")
    data = np.column_stack(values)
    sampling_frequency = _validate_recording_sampling_frequency(
        recording,
        reference_frequency,
        context=recording_context,
    )
    return _BIDSDataPayload(
        columns=columns,
        data=data,
        sampling_frequency_hz=sampling_frequency,
        start_time_sec=float(reference_time[0]) if len(reference_time) else None,
        source="parsed_raw_signals",
        time_axis=reference_time.copy(),
        column_units=tuple(units),
    )


def _signals_to_bids_payload(
    signals: dict[str, Any],
    *,
    recording: Recording,
    recording_context: str,
) -> _BIDSDataPayload:
    columns: list[str] = ["Time(sec)"]
    units: list[str] = ["s"]
    values: list[np.ndarray] = []
    reference_time: np.ndarray | None = None

    for signal_id, signal in signals.items():
        time_axis = _as_1d_float_array(
            getattr(signal, "x_time_sec", None),
            label=f"signal {signal_id} x_time_sec",
        )
        y_values = _as_1d_float_array(
            getattr(signal, "y_original", None),
            label=f"signal {signal_id} y_original",
        )
        if len(time_axis) != len(y_values):
            raise ValueError(
                f"signal {signal_id} time length ({len(time_axis)}) != "
                f"value length ({len(y_values)})."
            )
        _ensure_valid_time_axis(time_axis, label=f"signal {signal_id}")

        if reference_time is None:
            reference_time = time_axis
        elif not _time_grids_match(reference_time, time_axis):
            raise ValueError(
                f"{recording_context}: non-raw signals do not share one time "
                "axis. Physiogazing did not coerce them into a rectangular BIDS "
                "TSV because that would invent alignment not present in the "
                "analyzed arrays."
            )

        columns.append(_signal_column_name(signal_id, signal))
        units.append(_resolve_signal_unit(signal, recording=recording))
        values.append(y_values)

    if not values or reference_time is None:
        raise ValueError(f"{recording_context}: no signals were available.")
    data = np.column_stack([reference_time, *values])
    sampling_frequency = _validate_recording_sampling_frequency(
        recording,
        _estimate_time_axis_frequency(
            reference_time,
            fallback_hz=recording.sampling_frequency_hz,
        ),
        context=recording_context,
    )
    return _BIDSDataPayload(
        columns=columns,
        data=data,
        sampling_frequency_hz=sampling_frequency,
        start_time_sec=float(reference_time[0]) if len(reference_time) else None,
        source="parsed_signal_series",
        time_axis=reference_time.copy(),
        column_units=tuple(units),
    )


def _is_derived_signal(signal: Any) -> bool:
    source = str(getattr(signal, "source", "") or "").strip().lower()
    if source == "derived":
        return True
    metadata = getattr(signal, "metadata", None)
    if not isinstance(metadata, dict):
        return False
    if str(metadata.get("source_file_type", "") or "").strip().lower() == "derived":
        return True
    if str(metadata.get("derived_from", "") or "").strip():
        return True
    if metadata.get("derived_from_signal_ids") or metadata.get("derived_from_axes"):
        return True
    return False


def _append_aligned_signals_to_payload(
    payload: _BIDSDataPayload,
    signals: dict[str, Any],
    *,
    recording: Recording,
    recording_context: str,
) -> _BIDSDataPayload:
    if not signals:
        return payload
    if payload.time_axis is None:
        raise ValueError(
            f"{recording_context}: cannot merge additional signal series "
            "because the raw payload has no explicit time axis."
        )

    columns = list(payload.columns)
    units = list(payload.column_units)
    arrays: list[np.ndarray] = [payload.data]
    for signal_id, signal in signals.items():
        time_axis = _as_1d_float_array(
            getattr(signal, "x_time_sec", None),
            label=f"signal {signal_id} x_time_sec",
        )
        y_values = _as_1d_float_array(
            getattr(signal, "y_original", None),
            label=f"signal {signal_id} y_original",
        )
        if len(time_axis) != len(y_values):
            raise ValueError(
                f"signal {signal_id} time length ({len(time_axis)}) != "
                f"value length ({len(y_values)})."
            )
        _ensure_valid_time_axis(time_axis, label=f"signal {signal_id}")
        if not _time_grids_match(payload.time_axis, time_axis):
            raise ValueError(
                f"{recording_context}: signal {signal_id!r} does not share "
                "the raw BIDS time grid. Physiogazing will not pad, compact, or "
                "left-align channels into a single TSV."
            )
        columns.append(_signal_column_name(signal_id, signal))
        units.append(_resolve_signal_unit(signal, recording=recording))
        arrays.append(y_values)

    return _BIDSDataPayload(
        columns=columns,
        data=np.column_stack(arrays),
        sampling_frequency_hz=payload.sampling_frequency_hz,
        start_time_sec=payload.start_time_sec,
        source="parsed_mixed_raw_and_signal_series",
        time_axis=payload.time_axis.copy(),
        column_units=tuple(units),
    )


def _validate_unique_columns(
    payload: _BIDSDataPayload,
    *,
    recording_context: str,
) -> _BIDSDataPayload:
    """Reject a payload whose BIDS column names are not unique.

    BIDS requires column names to be unique within a single TSV file
    (common-principles: "column names ... MUST NOT be duplicated"). The
    per-column JSON descriptors would also silently collapse on a name
    collision. Physiogazing refuses to write such a file rather than emit an
    invalid dataset; the caller turns this into an export error.
    """
    seen: set[str] = set()
    duplicates: list[str] = []
    for name in payload.columns:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    if duplicates:
        raise ValueError(
            f"{recording_context}: BIDS column names must be unique, but "
            f"{', '.join(repr(d) for d in duplicates)} appear more than once. "
            "Rename the colliding source channels (or assign distinct "
            "recording labels) before BIDS export."
        )
    return payload


def _session_snapshot_to_bids_payload(
    session_snapshot: Any,
    *,
    recording: Recording,
    recording_context: str,
) -> _BIDSDataPayload:
    raw_signals = dict(getattr(session_snapshot, "raw_signals", {}) or {})
    signals = dict(getattr(session_snapshot, "signals", {}) or {})
    if raw_signals:
        payload = _raw_signals_to_bids_payload(
            raw_signals,
            recording=recording,
            recording_context=recording_context,
        )
        source_signals = {
            signal_id: signal
            for signal_id, signal in signals.items()
            if not _is_derived_signal(signal)
        }
        return _validate_unique_columns(
            _append_aligned_signals_to_payload(
                payload,
                source_signals,
                recording=recording,
                recording_context=recording_context,
            ),
            recording_context=recording_context,
        )
    if signals:
        return _validate_unique_columns(
            _signals_to_bids_payload(
                signals,
                recording=recording,
                recording_context=recording_context,
            ),
            recording_context=recording_context,
        )
    raise ValueError(f"{recording_context}: parsed snapshot contained no signals.")


def _recording_columns_from_mapping(recording: Recording) -> list[str]:
    mapping = getattr(recording, "column_mapping", None)
    if not isinstance(mapping, dict):
        return []
    columns: list[str] = []
    for column, assignment in mapping.items():
        category = getattr(assignment, "category", None)
        if isinstance(assignment, dict):
            category = assignment.get("category")
        if category is None:
            continue
        name = str(column).strip()
        if name:
            columns.append(name)
    return columns


def _resolve_recording_session_snapshot(
    study: StudyFile,
    recording: Recording,
    *,
    session_snapshots_by_recording: dict[str, Any] | None = None,
    analysis_cache: dict[str, Any] | None = None,
) -> tuple[Any | None, str | None]:
    recording_id = str(getattr(recording, "id", "") or "").strip()
    if not recording_id:
        return None, "recording has no stable id"

    if isinstance(session_snapshots_by_recording, dict):
        snapshot = session_snapshots_by_recording.get(recording_id)
        if snapshot is not None:
            return snapshot, "provided parsed signal snapshot"

    cached = (
        analysis_cache.get(recording_id)
        if isinstance(analysis_cache, dict)
        else None
    )
    if isinstance(cached, dict):
        for key in ("session_signals", "session_snapshot"):
            snapshot = cached.get(key)
            if snapshot is not None:
                return snapshot, f"analysis_cache[{key}]"

    study_path = str(getattr(study, "study_path", "") or "").strip()
    file_hashes = getattr(recording, "source_hashes", None)
    if study_path and isinstance(file_hashes, dict) and file_hashes:
        try:
            from nova_services.cache_service import load_parsed_session
            from nova_services.study_service import compute_recording_parse_config_hash

            loaded = load_parsed_session(
                recording_id,
                file_hashes,
                study_path,
                expected_parse_config_hash=(
                    compute_recording_parse_config_hash(recording)
                ),
            )
        except (OSError, ValueError, KeyError) as exc:
            return None, f"parsed cache could not be loaded: {exc}"
        if loaded is not None:
            session_snapshot, _metadata_lines = loaded
            return session_snapshot, "validated parsed-session cache"
        return None, "validated parsed-session cache was unavailable or stale"

    if not study_path:
        return None, "study.study_path is not set"
    if not file_hashes:
        return None, "recording.source_hashes is not set"
    return None, "no validated parsed signal snapshot was available"


# -- BIDS data writing -------------------------------------------------


def _write_bids_data_file(
    filepath: str,
    columns: list[str],
    data: np.ndarray,
    compress: bool = True,
) -> None:
    """Write a headerless TSV intended for a BIDS data file.

    Parameters
    ----------
    filepath : str
        Output path.  Should end in ``.tsv.gz`` for physio or ``.tsv``
        for motion.
    columns : list[str]
        Column names (written to the JSON sidecar, NOT to the file).
    data : np.ndarray
        2-D array, shape ``(n_samples, n_columns)``.
    compress : bool
        If True, gzip-compress the output (for ``_physio.tsv.gz``).
    """
    # BIDS spec: headerless TSV, tab-separated, one row per sample.
    # NaN -> "n/a" per BIDS convention.
    lines: list[str] = []
    for row in data:
        parts = []
        for val in row:
            if np.isfinite(val):
                # BIDS raw waveform samples need round-tripping numeric text,
                # not summary-table decimal-place rounding.
                parts.append(_format_bids_sample_value(val))
            else:
                parts.append("n/a")
        lines.append("\t".join(parts))
    content = "\n".join(lines) + "\n"

    if compress:
        # BIDS (common-principles): "the gzip header SHOULD lack source
        # filenames and timestamps." gzip.open() embeds both the on-disk
        # filename and the current mtime, which the BIDS validator flags as
        # GZIP_HEADER_FILENAME / GZIP_HEADER_MTIME. Write the gzip member
        # with an empty filename and a fixed mtime=0 so the output is both
        # spec-clean and byte-reproducible across runs.
        with open(filepath, "wb") as raw_fh:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_fh,
                mtime=0,
            ) as gz_fh:
                gz_fh.write(content.encode("utf-8"))
    else:
        with open(filepath, "w", encoding="utf-8") as fh:
            fh.write(content)

    logger.debug(
        "Wrote BIDS data file: %s (%d samples, %d columns, compressed=%s)",
        filepath, len(data), len(columns), compress,
    )
    diag.event("export.bids_data_file_written", {
        "file": os.path.basename(filepath),
        "n_samples": int(len(data)),
        "n_columns": int(len(columns)),
        "compressed": bool(compress),
    })


def _read_source_columns(source_path: str, format: str) -> list[str]:
    """Try to extract column names from a source file."""
    columns, _issue = _try_read_source_columns(source_path, format)
    return columns


def _try_read_source_columns(
    source_path: str,
    format: str,
) -> tuple[list[str], str | None]:
    """Try to extract column names and return a user-facing failure reason."""
    try:
        if format == "labchart_mat":
            import scipy.io
            mat = scipy.io.loadmat(source_path, squeeze_me=False)
            columns = [str(t).strip() for t in mat.get("titles", [])]
            columns = [col for col in columns if col]
            if columns:
                return columns, None
            return [], "source column extraction returned no column names"
        elif format == "edf":
            import pyedflib
            reader = pyedflib.EdfReader(source_path)
            try:
                columns = [
                    reader.getLabel(i).strip()
                    for i in range(reader.signals_in_file)
                ]
                columns = [col for col in columns if col]
                if columns:
                    return columns, None
                return [], "source column extraction returned no column names"
            finally:
                reader.close()
        elif format == "adicht":
            try:
                import adi
            except ImportError as exc:
                return [], (
                    "ADInstruments column extraction requires the optional "
                    f"'adi' package: {exc}"
                )
            f = adi.read_file(source_path)
            try:
                cols = [ch.name.strip() for ch in f.channels]
            finally:
                del f  # release C file handle
            cols = [col for col in cols if col]
            if cols:
                return cols, None
            return [], "source column extraction returned no column names"
        elif format in ("generic_text", "finapres_csv"):
            with open(source_path, "r", encoding="utf-8-sig", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        # Detect delimiter
                        for delim in ["\t", ";", ","]:
                            if delim in line:
                                columns = [
                                    c.strip() for c in line.split(delim) if c.strip()
                                ]
                                if columns:
                                    return columns, None
                                return [], "source header line contained no column names"
                        return [line], None
                return [], (
                    "source file did not contain a non-comment header line"
                )
        else:
            return [], f"unsupported source format {format!r}"
    except Exception as exc:
        return [], f"{exc.__class__.__name__}: {exc}"


# -- Helpers ----------------------------------------------------------


def suggest_bids_properties(
    signal_categories: set,
) -> dict[str, str]:
    """Suggest BIDS datatype, suffix, and recording_label from signal categories.

    Uses the BIDS v1.11.1 mapping documented in ``docs/BIDS-export-notes.md``:

    - Accelerometry / gyroscopy -> ``motion/_motion`` (BEP029)
    - ECG raw, respiratory, PPG, BP/cardiac, generic -> ``beh/_physio``

    If the recording mixes motion and non-motion signals, the caller must
    split the channels into separate recordings before BIDS export.

    Returns
    -------
    dict with keys ``bids_datatype``, ``bids_suffix``, and optionally
    ``recording_label``.
    """
    from nova_research.signal_registry import SignalCategory

    _MOTION = {SignalCategory.ACCELEROMETRY, SignalCategory.GYROSCOPY}
    has_motion = bool(signal_categories & _MOTION)
    non_motion = signal_categories - _MOTION

    if has_motion and not non_motion:
        return {"bids_datatype": "motion", "bids_suffix": "motion"}

    if has_motion and non_motion:
        # Mixed recording: BIDS needs separate motion/physio outputs.
        raise ValueError(
            "Recording contains both motion "
            f"({sorted(c.name for c in (_MOTION & signal_categories))}) "
            "and non-motion "
            f"({sorted(c.name for c in non_motion)}) signals. BIDS requires "
            "separate recordings for motion and physio data; split the "
            "recording or provide explicit separate BIDS outputs before "
            "exporting."
        )

    # Non-motion: everything goes to beh/_physio per BIDS spec
    result: dict[str, str] = {"bids_datatype": "beh", "bids_suffix": "physio"}

    # Suggest recording_label from dominant category
    if signal_categories == {SignalCategory.ECG_RAW}:
        result["recording_label"] = "ecg"
    elif signal_categories == {SignalCategory.RESPIRATORY}:
        result["recording_label"] = "respiratory"
    elif signal_categories == {SignalCategory.PPG}:
        result["recording_label"] = "ppg"
    elif signal_categories == {SignalCategory.LIGHT}:
        result["recording_label"] = "light"

    return result


def _auto_assign_bids_properties(recording: Recording) -> None:
    """Set BIDS datatype/suffix from signal categories if still at defaults.

    Only acts when the recording has a ``column_mapping`` with category
    info (populated during multi-format import) and the BIDS properties
    have not been explicitly overridden by the user.
    """
    if not recording.column_mapping:
        return
    # Don't override if user has already changed from defaults
    if recording.bids_datatype != "beh" or recording.bids_suffix != "physio":
        return

    from nova_research.signal_registry import SignalCategory

    categories: set[SignalCategory] = set()
    for col_info in recording.column_mapping.values():
        cat_name = col_info.get("category") if isinstance(col_info, dict) else None
        if cat_name:
            try:
                categories.add(SignalCategory[cat_name])
            except (KeyError, TypeError):
                logger.debug(
                    "Unknown signal category '%s' in column mapping; "
                    "skipped for BIDS property suggestion.",
                    cat_name,
                )

    if not categories:
        return

    suggestion = suggest_bids_properties(categories)
    recording.bids_datatype = suggestion.get("bids_datatype", "beh")
    recording.bids_suffix = suggestion.get("bids_suffix", "physio")
    if suggestion.get("recording_label") and not recording.recording_label:
        recording.recording_label = suggestion["recording_label"]

    if recording.bids_datatype == "motion" and not recording.tracksys_label:
        recording.tracksys_label = "default"


def _sanitize_bids_label(label: str) -> str:
    """Remove non-alphanumeric characters for BIDS entity labels.

    Returns ``"unknown"`` if the result would be empty (all characters
    stripped), which prevents producing invalid BIDS filenames.
    """
    result = re.sub(r"[^a-zA-Z0-9]", "", label)
    return result if result else "unknown"


#: Datatype directories Physiogazing can actually populate with data files.
_SUPPORTED_BIDS_DATATYPES = frozenset({"beh", "motion"})


def _require_bids_path_token(value: str, *, field: str, context: str) -> str:
    """Return *value* when it is safe to use as a path component.

    ``bids_datatype`` / ``bids_suffix`` become a directory name and the
    filename tail, so anything outside ``[a-zA-Z0-9]`` (path separators,
    ``..``) would write outside the export tree. Unlike the entity labels
    these are never silently rewritten: a study carrying such a value is
    malformed and the export is refused rather than quietly relocated.
    """
    text = str(value)
    if not re.fullmatch(r"[a-zA-Z0-9]+", text):
        raise ValueError(
            f"BIDS {field} must be alphanumeric (no path separators) for "
            f"{context}, got {text!r}."
        )
    return text


def _build_unique_bids_label_map(
    *,
    keys: list[str],
    raw_label_for_key: Any,
    entity_name: str,
    context_for_key: Any,
    warnings: list[str],
    seen: set[str],
    decisions: list[dict[str, Any]],
) -> dict[str, str]:
    """Return collision-free BIDS labels for participant/session entities."""
    label_map: dict[str, str] = {}
    used: set[str] = set()

    for key in keys:
        raw_value = raw_label_for_key(key)
        raw_text = "" if raw_value is None else str(raw_value).strip()
        base_label = _sanitize_bids_label(raw_text)
        exported_label = base_label
        counter = 2
        while exported_label in used:
            exported_label = f"{base_label}{counter}"
            counter += 1
        used.add(exported_label)
        label_map[key] = exported_label

        context = str(context_for_key(key))
        if raw_text and raw_text != base_label:
            if exported_label == base_label:
                message = (
                    f"BIDS {entity_name} label {raw_text!r} for {context} was "
                    f"sanitized to {exported_label!r} in exported filenames."
                )
                decision = "sanitized"
            else:
                message = (
                    f"BIDS {entity_name} label {raw_text!r} for {context} was "
                    f"sanitized to {base_label!r}, but that exported label was "
                    f"already used; exported filenames use {exported_label!r}."
                )
                decision = "sanitized_disambiguated"
            decisions.append({
                "entity": entity_name,
                "decision": decision,
                "context": context,
                "original_value": raw_text,
                "exported_value": exported_label,
                "warning": message,
            })
            _append_unique_warning(warnings, seen, message)
        elif exported_label != base_label:
            message = (
                f"BIDS {entity_name} label {raw_text!r} for {context} collided "
                f"with another exported label; exported filenames use "
                f"{exported_label!r}."
            )
            decisions.append({
                "entity": entity_name,
                "decision": "disambiguated",
                "context": context,
                "original_value": raw_text,
                "exported_value": exported_label,
                "warning": message,
            })
            _append_unique_warning(warnings, seen, message)

    return label_map


def build_participant_bids_labels(
    study: StudyFile,
    *,
    warnings: list[str] | None = None,
    seen: set[str] | None = None,
    decisions: list[dict[str, Any]] | None = None,
) -> dict[str, str]:
    """Return the authoritative ``participant_id -> sub-<label>`` map.

    Every published reference to a subject — the ``sub-*`` directories,
    ``participants.tsv``, the README participant table, derivative
    ``Sources`` — must come from this one map. Sanitizing independently
    re-introduces the collisions this map exists to resolve.
    """
    return _build_unique_bids_label_map(
        keys=sorted(
            study.participants,
            key=lambda key: (_sanitize_bids_label(key) != key, key),
        ),
        raw_label_for_key=lambda key: key,
        entity_name="participant",
        context_for_key=lambda key: f"participant {key!r}",
        warnings=[] if warnings is None else warnings,
        seen=set() if seen is None else seen,
        decisions=[] if decisions is None else decisions,
    )


def _bids_participant_sources(
    participant_ids: list[str],
    *,
    participant_labels: dict[str, str],
    context: str,
    warnings: list[str],
    seen: set[str],
) -> list[str]:
    """Render derivative ``Sources`` entries from the authoritative label map.

    A participant id that is not in the map has no ``sub-*`` directory to
    point at, so the entry is dropped and the gap is surfaced rather than
    sanitized into a reference to some other participant's data.
    """
    sources: list[str] = []
    for participant_id in participant_ids:
        label = participant_labels.get(participant_id)
        if label is None:
            _append_unique_warning(
                warnings,
                seen,
                f"{context}: participant {participant_id!r} is not part of the "
                "exported study, so it was omitted from the derivative "
                "Sources list.",
            )
            continue
        entry = f"bids::sub-{label}"
        if entry not in sources:
            sources.append(entry)
    return sorted(sources)


def _append_unique_warning(
    warnings: list[str],
    seen: set[str],
    message: str,
) -> None:
    """Append *message* once to *warnings* and the log."""
    if message in seen:
        return
    seen.add(message)
    warnings.append(message)
    logger.warning(message)


def _warn_if_bids_entity_sanitized(
    *,
    entity_name: str,
    raw_value: str,
    sanitized_value: str,
    context: str,
    warnings: list[str],
    seen: set[str],
    decisions: list[dict[str, Any]] | None = None,
) -> None:
    """Warn when a BIDS filename entity is rewritten during sanitization."""
    raw_text = str(raw_value or "").strip()
    if not raw_text or raw_text == sanitized_value:
        return
    if sanitized_value == "unknown":
        message = (
            f"BIDS {entity_name} label {raw_text!r} for {context} contained no "
            "valid alphanumeric characters; exported filenames use "
            '"unknown" for that entity.'
        )
    else:
        message = (
            f"BIDS {entity_name} label {raw_text!r} for {context} was sanitized "
            f"to {sanitized_value!r} in exported filenames."
        )
    if decisions is not None:
        decisions.append({
            "entity": entity_name,
            "decision": "sanitized",
            "context": context,
            "original_value": raw_text,
            "exported_value": sanitized_value,
            "warning": message,
        })
    _append_unique_warning(warnings, seen, message)


def _record_bids_entity_default(
    *,
    decisions: list[dict[str, Any]],
    entity_name: str,
    context: str,
    exported_value: str,
    warning: str,
    original_value: str | None = None,
) -> None:
    """Record an explicit defaulting decision for BIDS entity provenance."""
    decisions.append({
        "entity": entity_name,
        "decision": "defaulted",
        "context": context,
        "original_value": original_value,
        "exported_value": exported_value,
        "warning": warning,
    })


#: Absolute Windows/UNC/POSIX paths embedded in free text. Requires at least
#: one separator below the root so ``n/a``, ``and/or`` and ``sourcedata/:`` are
#: not mistaken for paths, and refuses to start after ``:`` or a separator so
#: URL schemes (``https://host/x``) are left alone.
_ABSOLUTE_PATH_IN_TEXT_RE = re.compile(
    r"(?<![:\w/\\])(?:[A-Za-z]:[\\/]|\\\\|/)(?:[^\s'\"<>|]*[\\/])+[^\s'\"<>|]*"
)


def _scrub_local_paths(value: Any, output_dir: str) -> Any:
    """Replace local absolute paths with shareable placeholders/basenames.

    The audit is published *inside* the dataset, so it must not carry the
    operator's username, site directory layout, or project code names. The
    dataset root becomes ``<dataset>``; any other absolute path is reduced to
    its filename so the message stays actionable rather than redacted.
    """
    from nova_services.bids_validation import (
        _portable_basename,
        _scrub_output_dir_paths,
    )

    if isinstance(value, str):
        text = _scrub_output_dir_paths(value, output_dir)
        return _ABSOLUTE_PATH_IN_TEXT_RE.sub(
            lambda match: _portable_basename(match.group(0)) or "<path>",
            text,
        )
    if isinstance(value, list):
        return [_scrub_local_paths(item, output_dir) for item in value]
    if isinstance(value, tuple):
        return [_scrub_local_paths(item, output_dir) for item in value]
    if isinstance(value, dict):
        return {
            key: _scrub_local_paths(item, output_dir)
            for key, item in value.items()
        }
    return value


def _write_bids_export_audit(
    output_dir: str,
    *,
    warnings: list[str],
    issues: list[dict[str, Any]],
    entity_decisions: list[dict[str, Any]],
) -> str:
    """Persist BIDS export warnings/decisions as a shareable audit artifact."""
    audit_dir = os.path.join(output_dir, "code")
    os.makedirs(audit_dir, exist_ok=True)
    audit_path = os.path.join(audit_dir, "supernova_bids_export_audit.json")
    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "warnings": _scrub_local_paths(list(warnings), output_dir),
        "issues": _scrub_local_paths(list(issues), output_dir),
        "entity_decisions": _scrub_local_paths(
            list(entity_decisions), output_dir,
        ),
    }
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit_payload, fh, indent=2)
    return audit_path


def _build_source_columns_warning(
    *,
    recording_context: str,
    source_path: str | None,
    issue: str,
    datatype: str,
    sidecar_path: str,
) -> str:
    """Describe why exported column metadata is incomplete."""
    if source_path:
        prefix = (
            f"Could not determine source column names from {source_path!r} "
            f"for {recording_context}: {issue}."
        )
    else:
        prefix = (
            f"Could not determine source column names for {recording_context}: "
            f"{issue}."
        )
    if datatype == "motion":
        return (
            prefix
            + f" {sidecar_path} omits channel counts and the paired "
            "_channels.tsv may be incomplete."
        )
    return (
        prefix
        + f" {sidecar_path} uses Columns=[\"n/a\"]. Update the sidecar "
        "manually before seeking validator-confirmed BIDS compliance."
    )


def _bids_filename(
    participant_id: str,
    session_label: str,
    task_label: str,
    recording: Recording,
    suffix: str,
    extension: str,
    *,
    participant_label: str | None = None,
    session_bids_label: str | None = None,
    task_bids_label: str | None = None,
    recording_label_override: str | None = None,
    tracksys_label_override: str | None = None,
) -> str:
    """Build a BIDS-structured filename.

    Parameters
    ----------
    participant_id : str
        Raw participant ID (will be sanitized).
    session_label : str
        Session label (will be sanitized).
    task_label : str
        Task label (optional, will be sanitized).
    recording : Recording
        The recording object (used for recording_label, tracksys_label,
        bids_datatype).
    suffix : str
        BIDS suffix, e.g. ``"physio"`` or ``"motion"``.
    extension : str
        File extension including the dot, e.g. ``".json"`` or ``".tsv"``.
    """
    sub_label = participant_label or _sanitize_bids_label(participant_id)
    ses_label = session_bids_label or _sanitize_bids_label(session_label)
    is_motion = recording.bids_datatype == "motion"
    parts = [f"sub-{sub_label}"]
    parts.append(f"ses-{ses_label}")
    if task_label:
        task_entity = task_bids_label or _sanitize_bids_label(task_label)
        parts.append(f"task-{task_entity}")
    elif recording.bids_datatype in ("beh", "motion"):
        # task is REQUIRED in beh/ and motion/ filename templates
        parts.append("task-unknown")
    if is_motion:
        # tracksys is REQUIRED for _motion suffix per BIDS spec
        tracksys = tracksys_label_override or recording.tracksys_label or "default"
        parts.append(f"tracksys-{_sanitize_bids_label(tracksys)}")
    # The `recording-<label>` entity is only valid for physio/stim continuous
    # recordings. BIDS Motion (BEP029) filenames allow only
    # sub/ses/task/tracksys/acq/run before the suffix, so a stem collision
    # between two motion files is disambiguated on the `acq-` entity instead
    # (the recording label itself is carried in channels.tsv, not the name).
    # Emitting `recording-` for motion is an ENTITY_NOT_IN_RULE validator error.
    acq_value = str(recording.acq_label or "").strip()
    recording_value = ""
    if recording_label_override is not None:
        if is_motion:
            acq_value = (
                f"{acq_value}{recording_label_override}"
                if acq_value
                else recording_label_override
            )
        else:
            recording_value = recording_label_override
    elif not is_motion:
        recording_value = str(recording.recording_label or "").strip()
    if acq_value:
        parts.append(f"acq-{_sanitize_bids_label(acq_value)}")
    if recording.run_index:
        parts.append(f"run-{_sanitize_bids_label(recording.run_index)}")
    if recording_value:
        parts.append(f"recording-{_sanitize_bids_label(recording_value)}")
    _require_bids_path_token(
        suffix,
        field="bids_suffix",
        context=f"recording {getattr(recording, 'id', '')!r}",
    )
    return "_".join(parts) + f"_{suffix}{extension}"


def _bids_stem(filename: str) -> str:
    """Return filename stem, preserving compound BIDS extensions."""
    for extension in (".tsv.gz", ".json", ".tsv", ".csv", ".xlsx"):
        if filename.endswith(extension):
            return filename[: -len(extension)]
    return os.path.splitext(filename)[0]


def _reserve_recording_stem(
    *,
    used_stems: set[str],
    participant_id: str,
    participant_label: str,
    session_label: str,
    session_bids_label: str,
    task_label: str,
    task_bids_label: str | None,
    recording: Recording,
    suffix: str,
    warnings: list[str],
    seen: set[str],
    decisions: list[dict[str, Any]],
    context: str,
) -> str | None:
    """Reserve a unique BIDS stem and return any recording-label override."""
    base_name = _bids_filename(
        participant_id,
        session_label,
        task_label,
        recording,
        suffix,
        ".json",
        participant_label=participant_label,
        session_bids_label=session_bids_label,
        task_bids_label=task_bids_label,
    )
    base_stem = _bids_stem(base_name)
    if base_stem not in used_stems:
        used_stems.add(base_stem)
        return None

    raw_recording_label = str(recording.recording_label or "").strip()
    if raw_recording_label:
        candidate_base = _sanitize_bids_label(
            raw_recording_label + str(recording.id or ""),
        )
    else:
        candidate_base = _sanitize_bids_label(str(recording.id or "recording"))
    candidate = candidate_base
    counter = 2
    while True:
        candidate_name = _bids_filename(
            participant_id,
            session_label,
            task_label,
            recording,
            suffix,
            ".json",
            participant_label=participant_label,
            session_bids_label=session_bids_label,
            task_bids_label=task_bids_label,
            recording_label_override=candidate,
        )
        candidate_stem = _bids_stem(candidate_name)
        if candidate_stem not in used_stems:
            used_stems.add(candidate_stem)
            # Motion (BEP029) filenames have no `recording-` entity, so the
            # builder routes the disambiguation override onto `acq-` instead.
            disambig_entity = (
                "acq" if recording.bids_datatype == "motion" else "recording"
            )
            message = (
                f"BIDS filename stem {base_stem!r} for {context} collided with "
                "another recording in the same datatype folder; exported "
                f"filenames use {disambig_entity}-{candidate} to prevent overwrite."
            )
            decisions.append({
                "entity": disambig_entity,
                "decision": "disambiguated",
                "context": context,
                "original_value": raw_recording_label or None,
                "exported_value": candidate,
                "warning": message,
            })
            _append_unique_warning(warnings, seen, message)
            return candidate
        candidate = f"{candidate_base}{counter}"
        counter += 1


def _sampling_frequency_or_raise(
    recording: Recording,
    *,
    context: str,
    override_hz: float | None = None,
) -> float:
    """Return a BIDS-valid SamplingFrequency or raise a clear error."""
    fix_hint = (
        " Fix it in Physiogazing via Recording browser -> right-click the recording "
        "-> Edit Recording Metadata -> Sampling frequency (Hz)."
    )
    value = override_hz if override_hz is not None else recording.sampling_frequency_hz
    if value is None:
        raise ValueError(
            "BIDS export requires SamplingFrequency for "
            f"{context}; recording.sampling_frequency_hz is missing."
            f"{fix_hint}"
        )
    try:
        frequency = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "BIDS export requires numeric SamplingFrequency for "
            f"{context}; got {value!r}.{fix_hint}"
        ) from exc
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError(
            "BIDS export requires positive finite SamplingFrequency for "
            f"{context}; got {value!r}.{fix_hint}"
        )
    return frequency


# -- Participants files -----------------------------------------------


_PARTICIPANTS_COLUMNS_SIDECAR: dict[str, dict[str, str]] = {
    "participant_id": {
        "Description": "Unique participant identifier",
    },
    "species": {
        "Description": "Binomial species name from the NCBI Taxonomy",
    },
    "age": {
        "Description": "Age of participant in years",
        "Units": "year",
    },
    "sex": {
        "Description": "Biological sex of participant",
        "Levels": {
            "male": "Male",
            "female": "Female",
            "other": "Other",
        },
    },
    "handedness": {
        "Description": "Handedness of the participant",
        "Levels": {
            "left": "Left",
            "right": "Right",
            "ambidextrous": "Ambidextrous",
        },
    },
    "group": {
        "Description": "Experimental group",
    },
    COHORT_COLUMN: {
        "Description": (
            "Structural group membership (cohort / dyad). For nested designs "
            "the value is the full path from the top-level group to the leaf, "
            "separated by '/'."
        ),
    },
}


def _cohort_paths(study: StudyFile) -> dict[str, list[str]]:
    """Map participant_id to structural group path labels."""
    values: dict[str, list[str]] = {}
    for pid, participant in study.participants.items():
        gid = getattr(participant, "group_id", None)
        if gid:
            path = group_path(study.groups, gid)
            if path:
                values[pid] = path
    return values


def _group_level_columns(cohort_paths: dict[str, list[str]]) -> list[str]:
    if not cohort_paths:
        return []
    max_depth = max((len(path) for path in cohort_paths.values()), default=0)
    return [f"{GROUP_LEVEL_COLUMN_PREFIX}{idx}" for idx in range(1, max_depth + 1)]


def _group_level_sidecar(column: str) -> dict[str, str]:
    suffix = column.removeprefix(GROUP_LEVEL_COLUMN_PREFIX)
    return {
        "Description": (
            "Structural group membership at nesting level "
            f"{suffix}. Levels are ordered from the top-level group toward "
            "the leaf participant container."
        ),
    }


def _cohort_values(study: StudyFile) -> dict[str, str]:
    """Map participant_id → cohort path-string, for grouped participants only.

    Returns an empty dict when no participant has a structural group, so the
    ``cohort`` column is omitted entirely for ungrouped studies.
    """
    return {pid: "/".join(path) for pid, path in _cohort_paths(study).items()}

# BIDS RECOMMENDED columns that should always be present
_BIDS_RECOMMENDED_DEMO_KEYS = ["species", "age", "sex", "handedness"]


def _cap_age_for_privacy(value: Any) -> Any:
    """Cap a numeric age at 89 for de-identification (BIDS RECOMMENDED).

    Ages of 90 and above are personally identifying and BIDS recommends
    reporting them as 89. Non-numeric / blank / already-low values are
    returned unchanged so non-year units or ``n/a`` are not corrupted.
    """
    if value is None:
        return value
    try:
        numeric = float(str(value).strip())
    except (TypeError, ValueError):
        return value
    if not np.isfinite(numeric) or numeric < 90:
        return value
    return 89


def _published_demographic_value(key: str, value: Any) -> Any:
    if key.casefold() in {"age", "age_yrs"}:
        return _cap_age_for_privacy(value)
    return value


def _study_with_public_demographics(study: StudyFile) -> StudyFile:
    """Give derivative builders publication-safe demographics without altering the study."""
    from dataclasses import replace

    participants = {}
    for pid, participant in study.participants.items():
        demographics = {
            key: _published_demographic_value(key, value)
            for key, value in participant.demographics.items()
        }
        participants[pid] = replace(participant, demographics=demographics)
    return replace(study, participants=participants)


def _participant_export_table(
    study: StudyFile,
    *,
    participant_labels: dict[str, str] | None = None,
    include_group_level_columns: bool = False,
) -> tuple[list[str], list[list[str]]]:
    """Build the public participant rows shared by TSV and Markdown exports."""
    # Start with BIDS RECOMMENDED columns, then add any extras
    demo_keys: list[str] = list(_BIDS_RECOMMENDED_DEMO_KEYS)
    for p in study.participants.values():
        for k in p.demographics:
            if k not in demo_keys:
                demo_keys.append(k)

    # Structural-group (cohort) column — appended only when participants are
    # grouped. A pre-existing demographics["cohort"] key collides; the
    # structural membership is authoritative and overrides it per-participant.
    cohort_paths = _cohort_paths(study)
    cohort_values = {pid: "/".join(path) for pid, path in cohort_paths.items()}
    append_cohort = bool(cohort_values) and COHORT_COLUMN not in demo_keys
    if cohort_values and COHORT_COLUMN in demo_keys:
        logger.warning(
            "demographics[%r] collides with the structural cohort column; "
            "the structural group membership takes precedence.",
            COHORT_COLUMN,
        )
    group_level_columns = (
        _group_level_columns(cohort_paths) if include_group_level_columns else []
    )
    append_group_level_columns = [
        column for column in group_level_columns if column not in demo_keys
    ]
    for column in group_level_columns:
        if column in demo_keys:
            logger.warning(
                "demographics[%r] collides with a structural group-level "
                "column; the structural group membership takes precedence.",
                column,
            )

    columns = (
        ["participant_id"]
        + demo_keys
        + ([COHORT_COLUMN] if append_cohort else [])
        + append_group_level_columns
    )
    rows: list[list[str]] = []
    labels = participant_labels or {}

    def _tsv_safe(value: Any) -> str:
        text = str(value) if value is not None else "n/a"
        if text == "":
            text = "n/a"
        return text.replace("\t", " ").replace("\n", " ").replace("\r", "")

    for pid in sorted(
        study.participants,
        key=lambda value: labels.get(value, _sanitize_bids_label(value)),
    ):
        p = study.participants[pid]
        sanitized = labels.get(pid, _sanitize_bids_label(pid))
        row: list[str] = [f"sub-{sanitized}"]
        for k in demo_keys:
            # Structural cohort overrides any demographics value for the column.
            if k == COHORT_COLUMN and pid in cohort_values:
                val = cohort_values[pid]
            elif k in group_level_columns:
                path = cohort_paths.get(pid, [])
                level_index = group_level_columns.index(k)
                val = path[level_index] if level_index < len(path) else "n/a"
            else:
                val = p.demographics.get(k)
            # Default species to homo sapiens per BIDS recommendation
            if k == "species" and not val:
                val = "homo sapiens"
            # Privacy: cap human ages at 89 (BIDS RECOMMENDED de-identification).
            row.append(_tsv_safe(_published_demographic_value(k, val)))
        if append_cohort:
            row.append(_tsv_safe(cohort_values.get(pid, "n/a") or "n/a"))
        for column in append_group_level_columns:
            path = cohort_paths.get(pid, [])
            level_index = group_level_columns.index(column)
            val = path[level_index] if level_index < len(path) else "n/a"
            row.append(_tsv_safe(val))
        rows.append(row)

    return columns, rows


def _write_participants_tsv(
    study: StudyFile,
    output_dir: str,
    *,
    participant_labels: dict[str, str] | None = None,
    include_group_level_columns: bool = False,
) -> None:
    columns, rows = _participant_export_table(
        study,
        participant_labels=participant_labels,
        include_group_level_columns=include_group_level_columns,
    )
    tsv_path = os.path.join(output_dir, "participants.tsv")
    with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(columns) + "\n")
        for row in rows:
            fh.write("\t".join(row) + "\n")


def _write_participants_json(
    study: StudyFile,
    output_dir: str,
    *,
    include_group_level_columns: bool = False,
) -> None:
    """Write ``participants.json`` sidecar at the dataset root."""
    # Build sidecar from BIDS recommended + any extra demographic keys
    sidecar: dict[str, Any] = {}
    demo_keys: list[str] = list(_BIDS_RECOMMENDED_DEMO_KEYS)
    for p in study.participants.values():
        for k in p.demographics:
            if k not in demo_keys:
                demo_keys.append(k)

    cohort_paths = _cohort_paths(study)
    cohort_values = {pid: "/".join(path) for pid, path in cohort_paths.items()}
    group_level_columns = (
        _group_level_columns(cohort_paths) if include_group_level_columns else []
    )
    extra_cols = (
        [COHORT_COLUMN]
        if cohort_values and COHORT_COLUMN not in demo_keys
        else []
    )
    extra_cols.extend(
        column for column in group_level_columns if column not in demo_keys
    )

    columns = ["participant_id"] + demo_keys + extra_cols
    for col in columns:
        if col in group_level_columns:
            sidecar[col] = _group_level_sidecar(col)
        elif col in _PARTICIPANTS_COLUMNS_SIDECAR:
            sidecar[col] = _PARTICIPANTS_COLUMNS_SIDECAR[col]
        else:
            sidecar[col] = {"Description": col}

    json_path = os.path.join(output_dir, "participants.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)


# -- Dataset description ---------------------------------------------


def _write_dataset_description(study: StudyFile, output_dir: str) -> None:
    """Write ``dataset_description.json`` at the dataset root."""
    desc: dict[str, Any] = {
        "Name": study.bids_metadata.dataset_name or study.study_name,
        "BIDSVersion": _BIDS_VERSION,
        "DatasetType": "raw",
        "GeneratedBy": [{"Name": APP_NAME, "Version": _SUPERNOVA_VERSION}],
    }
    # License/Authors are RECOMMENDED. Emit them only when populated — an
    # empty string License or empty Authors array is flagged by the BIDS
    # validator and is worse than omitting the optional field entirely.
    license_text = str(study.bids_metadata.license or "").strip()
    if license_text:
        desc["License"] = license_text
    authors = [
        str(name).strip()
        for name in (study.bids_metadata.authors or [])
        if str(name).strip()
    ]
    if authors:
        desc["Authors"] = authors
    path = os.path.join(output_dir, "dataset_description.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(desc, fh, indent=2)


def _write_readme(study: StudyFile, output_dir: str) -> None:
    """Write ``README.md`` at the dataset root."""
    study_name = study.bids_metadata.dataset_name or study.study_name
    description = study.bids_metadata.description or "No description provided."
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    content = (
        f"# {study_name}\n"
        f"\n"
        f"This dataset was exported from Physiogazing in a BIDS-targeted layout.\n"
        f"\n"
        f"## Description\n"
        f"\n"
        f"{description}\n"
        f"\n"
        f"## How to use\n"
        f"\n"
        f"The layout targets the Brain Imaging Data Structure (BIDS) specification\n"
        f"for physiological recordings. Export completion does not establish BIDS\n"
        f"compliance; review a clean official-validator report before sharing.\n"
        f"\n"
        f"Generated by Physiogazing on {date_str}.\n"
    )
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as fh:
        fh.write(content)


def _build_derivatives_readme(study: StudyFile) -> str:
    """Return README text for the ``derivatives/supernova`` dataset.

    A README is RECOMMENDED at the root of every BIDS dataset. It also
    explains the non-standard ``desc-<…>_summary`` result files so that a
    reviewer (or the BIDS validator, when pointed at this folder directly)
    understands they are intentional Physiogazing-specific summary tables, not
    standard BIDS suffixes.
    """
    study_name = study.bids_metadata.dataset_name or study.study_name or "Physiogazing"
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"# {study_name} - derivatives\n"
        "\n"
        "Physiogazing-derived results for the raw dataset in `../..`.\n"
        "\n"
        "## Contents\n"
        "\n"
        "- `results/desc-cleanedlong_summary.{tsv,json,xlsx}` - long-format\n"
        "  physiological summary statistics after quality control and artifact\n"
        "  handling. The `_summary` suffix and `desc-cleanedlong` label are\n"
        "  Physiogazing-specific (non-standard BIDS) tabular outputs.\n"
        "- `code/tier1_config.json` - the raw-signal processing configuration.\n"
        "- `provenance/` - settings provenance, manual edits, segment review,\n"
        "  and the export manifest (with data hashes).\n"
        "\n"
        "## Note on BIDS compliance\n"
        "\n"
        "This is a derivatives dataset. The summary tables use non-standard\n"
        "suffixes, so a strict BIDS validator pointed at this folder will report\n"
        "them as unrecognized. Per the BIDS specification, a `derivatives/`\n"
        "directory may contain non-compliant derivatives. This observation does\n"
        "not establish or negate the validity of the raw dataset in `../..`;\n"
        "validate the raw dataset root separately.\n"
        "\n"
        f"Generated by Physiogazing on {date_str}.\n"
    )


def _write_sourcedata_readme(sourcedata_root: str) -> None:
    """Write ``sourcedata/README`` describing the preserved source files.

    BIDS RECOMMENDS a README at the root of the ``sourcedata`` directory
    explaining the nature of the source data and how it relates to the BIDS
    files. It also flags that source files may carry identifiers that are not
    in the converted BIDS files and may need separate de-identification.
    """
    os.makedirs(sourcedata_root, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    content = (
        "# sourcedata\n"
        "\n"
        "Original, unconverted source files for this dataset, preserved in "
        "their native vendor/recording format.\n"
        "\n"
        "## Layout\n"
        "\n"
        "Files are organized as `sourcedata/sub-<label>/ses-<label>/` mirroring "
        "the BIDS subject/session structure. Each file is the original input "
        "from which the corresponding BIDS `_physio`/`_motion` data were "
        "derived. Filenames are the original source filenames (disambiguated "
        "with a numeric suffix only when two different files shared a name).\n"
        "\n"
        "## Caution\n"
        "\n"
        "Source files may contain metadata or identifiers (device serials, "
        "operator names, timestamps, embedded paths) that are NOT present in "
        "the converted BIDS files. Review and de-identify the contents of "
        "`sourcedata/` separately before sharing; more stringent restrictions "
        "may apply to source data than to the BIDS data itself.\n"
        "\n"
        f"Generated by {APP_NAME} on {date_str}.\n"
    )
    with open(os.path.join(sourcedata_root, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(content)


# -- Per-recording files ---------------------------------------------


def _infer_physio_type(recording: Recording) -> str:
    """Return the BIDS ``PhysioType`` for a physio recording.

    BIDS v1.11.1 defines ``generic`` and ``eyetrack``. Physiogazing always emits
    ``generic``: ECG, PPG, respiration, and hemodynamic sensors are generic,
    and the app has no eye-tracking pipeline that produces the columns
    (``timestamp``/``x_coordinate``/``y_coordinate``) and REQUIRED sidecar
    fields (``RecordedEye``, ``SampleCoordinateSystem``, coordinate ``Units``)
    that ``PhysioType: eyetrack`` mandates. Emitting ``eyetrack`` without those
    fields would write an invalid sidecar, so we never infer it from a label.
    The ``recording`` argument is retained for forward compatibility.
    """
    return "generic"


def _physio_column_descriptors(
    columns: list[str],
    column_units: tuple[str, ...] | list[str] | None,
) -> dict[str, dict[str, str]]:
    """Build per-column ``{Description, Units}`` objects for a physio sidecar.

    BIDS RECOMMENDS documenting each TSV column with ``Description`` and/or
    ``Units`` in the sidecar (key name MUST match the column name exactly).
    Only columns with a known unit (or the implicit time column) get an
    entry; columns without resolvable metadata are left undocumented rather
    than padded with empty values.
    """
    units = list(column_units or [])
    descriptors: dict[str, dict[str, str]] = {}
    for index, name in enumerate(columns):
        column = str(name)
        if column == "Time(sec)":
            descriptors[column] = {
                "Description": (
                    "Acquisition time of each sample relative to the "
                    "recording start."
                ),
                "Units": "s",
            }
            continue
        unit = units[index] if index < len(units) else ""
        unit = str(unit or "").strip()
        if unit:
            descriptors[column] = {"Units": unit}
    return descriptors


def _write_physio_sidecar(
    recording: Recording,
    task_label: str,
    filepath: str,
    *,
    task_description: str = "",
    instructions: str = "",
    source_columns: list[str] | None = None,
    column_units: tuple[str, ...] | list[str] | None = None,
    recording_context: str = "recording",
    sampling_frequency_hz: float | None = None,
    start_time_sec: float | None = None,
) -> None:
    """Write a ``_physio.json`` sidecar for a recording."""
    columns = list(source_columns or [])
    sidecar: dict[str, Any] = {
        "SamplingFrequency": _sampling_frequency_or_raise(
            recording,
            context=recording_context,
            override_hz=sampling_frequency_hz,
        ),
        "StartTime": (
            float(start_time_sec)
            if start_time_sec is not None
            else recording.start_time_sec
        ),
        "Columns": columns if columns else ["n/a"],
        "PhysioType": _infer_physio_type(recording),
    }
    # TaskName is RECOMMENDED for beh/; always emit when datatype requires it
    effective_task = task_label or (
        "unknown" if recording.bids_datatype in ("beh", "motion") else ""
    )
    if effective_task:
        sidecar["TaskName"] = effective_task
    if task_description:
        sidecar["TaskDescription"] = task_description
    if recording.manufacturer:
        sidecar["Manufacturer"] = recording.manufacturer
    if recording.manufacturer_model:
        sidecar["ManufacturersModelName"] = recording.manufacturer_model
    if recording.device_serial_number:
        sidecar["DeviceSerialNumber"] = recording.device_serial_number
    if instructions:
        sidecar["Instructions"] = instructions
    sidecar["SoftwareVersions"] = f"{APP_NAME} {_SUPERNOVA_VERSION}"
    # Per-column descriptors (RECOMMENDED): document Units for each column
    # whose source signal carried a unit, plus the implicit time column.
    for column, descriptor in _physio_column_descriptors(
        columns,
        column_units,
    ).items():
        # Never clobber a reserved file-level key with a column descriptor.
        if column not in sidecar:
            sidecar[column] = descriptor
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)


def _write_motion_sidecar(
    recording: Recording,
    task_label: str,
    filepath: str,
    *,
    task_description: str = "",
    instructions: str = "",
    source_columns: list[str] | None = None,
    warnings: list[str] | None = None,
    recording_context: str = "recording",
    sampling_frequency_hz: float | None = None,
    tracking_system_name: str = "",
    recording_duration_sec: float | None = None,
) -> None:
    """Write a ``_motion.json`` sidecar for a recording."""
    # TaskName is REQUIRED for motion per BIDS spec
    effective_task = task_label or "unknown"
    if not task_label and warnings is not None:
        warnings.append(
            f"TaskName is REQUIRED for motion data but no task label "
            f"was set; defaulting to \"unknown\" in {filepath}."
        )

    sidecar: dict[str, Any] = {
        "SamplingFrequency": _sampling_frequency_or_raise(
            recording,
            context=recording_context,
            override_hz=sampling_frequency_hz,
        ),
        # TrackingSystemName is REQUIRED for the _motion suffix per BIDS
        # Motion (BEP029). It pairs with the tracksys-<label> filename entity.
        "TrackingSystemName": (
            tracking_system_name
            or recording.tracksys_label
            or "default"
        ),
        "TaskName": effective_task,
    }
    if task_description:
        sidecar["TaskDescription"] = task_description
    if recording.manufacturer:
        sidecar["Manufacturer"] = recording.manufacturer
    if recording.manufacturer_model:
        sidecar["ManufacturersModelName"] = recording.manufacturer_model
    if recording.device_serial_number:
        sidecar["DeviceSerialNumber"] = recording.device_serial_number
    if instructions:
        sidecar["Instructions"] = instructions

    # Channel counts (RECOMMENDED for motion)
    if source_columns:
        # MotionChannelCount (RECOMMENDED) is the total channel count and
        # MUST equal the number of rows in the paired _channels.tsv file.
        sidecar["MotionChannelCount"] = len(source_columns)
        counts: dict[str, int] = {}
        for col in source_columns:
            ch_type, _component = _infer_channel_type_and_component(col)
            counts[ch_type] = counts.get(ch_type, 0) + 1
        for bids_key, ch_type in (
            ("ACCELChannelCount", "ACCEL"),
            ("GYROChannelCount", "GYRO"),
            ("MAGNChannelCount", "MAGN"),
            ("MISCChannelCount", "MISC"),
        ):
            if counts.get(ch_type, 0) > 0:
                sidecar[bids_key] = counts[ch_type]

    if recording_duration_sec is not None and np.isfinite(recording_duration_sec):
        # RecordingDuration (RECOMMENDED) in seconds.
        sidecar["RecordingDuration"] = float(recording_duration_sec)

    sidecar["SoftwareVersions"] = f"{APP_NAME} {_SUPERNOVA_VERSION}"
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(sidecar, fh, indent=2)


def _infer_channel_type_and_component(col: str) -> tuple[str, str]:
    """Infer BIDS channel ``type`` and ``component`` from a column name.

    Returns ``(type, component)`` where type is one of the BIDS motion
    channel types (``ACCEL``, ``GYRO``, ``MAGN``, ``MISC``) and
    component is ``x``, ``y``, ``z``, or ``n/a``.
    """
    low = col.lower()

    # Determine channel type
    if "accel" in low or low.startswith("acc"):
        ch_type = "ACCEL"
    elif "gyro" in low or low.startswith("gyr"):
        ch_type = "GYRO"
    elif "mag" in low:
        ch_type = "MAGN"
    else:
        return "MISC", "n/a"

    # Determine component (axis)
    import re
    m = re.search(r'[_\-\s]([xyz])(?:\b|$)', low)
    if m:
        return ch_type, m.group(1)
    # Trailing letter after known prefix
    if low[-1] in "xyz":
        return ch_type, low[-1]
    # Trailing digit
    m = re.search(r'(\d)$', low)
    if m:
        idx = int(m.group(1))
        if idx < 3:
            return ch_type, "xyz"[idx]

    return ch_type, "n/a"


def _tsv_cell(value: Any) -> str:
    """Return a single BIDS TSV-safe cell."""
    text = str(value if value is not None else "n/a")
    text = text.replace("\t", " ").replace("\n", " ").replace("\r", "")
    return text if text else "n/a"


def _write_channels_tsv(
    filepath: str,
    columns: list[str] | None = None,
    *,
    column_units: tuple[str, ...] = (),
) -> None:
    """Write ``_channels.tsv`` for motion data.

    Infers BIDS channel type (``ACCEL``, ``GYRO``, ``MAGN``, ``MISC``)
    and component (``x``, ``y``, ``z``) from column names.  Falls back
    to ``MISC`` / ``n/a`` when the column name is not recognized.
    """
    with open(filepath, "w", encoding="utf-8", newline="") as fh:
        fh.write("name\tcomponent\ttype\ttracked_point\tunits\n")
        if columns:
            for index, col in enumerate(columns):
                ch_type, component = _infer_channel_type_and_component(col)
                unit = column_units[index] if index < len(column_units) else ""
                fh.write(
                    f"{_tsv_cell(col)}\t{_tsv_cell(component)}\t"
                    f"{_tsv_cell(ch_type)}\tn/a\t{_tsv_cell(unit)}\n"
                )


# -- Events files (segments / markers) -----------------------------


def _write_events_tsv(
    filepath: str,
    segment_defs: list | None = None,
    markers: list | None = None,
) -> bool:
    """Write a BIDS ``_events.tsv`` from segment definitions and/or markers.

    Per BIDS spec, required columns are ``onset`` (seconds relative to
    recording start) and ``duration``.  Optional ``trial_type`` maps
    from the segment name or marker label.

    Returns True if any events were written, False if no data.
    """
    rows: list[tuple[float, float, str]] = []

    # Segments -> epochs (onset, duration, trial_type)
    if segment_defs:
        for seg in segment_defs:
            start = getattr(seg, "start_sec", None)
            stop = getattr(seg, "stop_sec", None)
            name = getattr(seg, "name", "unknown")
            if start is not None and stop is not None:
                rows.append((float(start), float(stop) - float(start), str(name)))

    # Markers -> instantaneous events
    if markers:
        for m in markers:
            t = getattr(m, "time_sec", None)
            dur = getattr(m, "duration_sec", 0.0) or 0.0
            label = getattr(m, "label", "marker")
            if t is not None:
                rows.append((float(t), float(dur), str(label)))

    if not rows:
        return False

    # Sort by onset (BIDS requirement)
    rows.sort(key=lambda r: r[0])

    with open(filepath, "w", encoding="utf-8", newline="") as fh:
        fh.write("onset\tduration\ttrial_type\n")
        for onset, duration, trial_type in rows:
            # Segment/marker labels are free text (they can arrive verbatim
            # from an imported segment JSON), so a tab or newline would add
            # columns/rows under a fixed 3-column header.
            cell = _tsv_cell(trial_type)
            if cell != trial_type:
                logger.warning(
                    "events.tsv: sanitized control characters in trial_type "
                    "%r -> %r for %s",
                    trial_type,
                    cell,
                    os.path.basename(filepath),
                )
            fh.write(f"{onset:.3f}\t{duration:.3f}\t{cell}\n")
    return True


def _segment_source_field(source_config: Any | None, field: str, default: Any) -> Any:
    """Read *field* from a SegmentSourceConfig object or its dict form."""
    if source_config is None:
        return default
    if isinstance(source_config, dict):
        value = source_config.get(field, default)
    else:
        value = getattr(source_config, field, default)
    return default if value is None else value


def _write_events_json(
    filepath: str,
    source_config: Any | None = None,
) -> None:
    """Write the ``_events.json`` sidecar documenting event columns.

    Per BIDS spec, each column in _events.tsv should be described.
    If *source_config* is provided and contains non-empty source_delays,
    the sidecar documents the cross-device timing alignment.
    """
    import json as _json

    sidecar: dict[str, Any] = {
        "onset": {
            "Description": (
                "Event onset time in seconds relative to the reference "
                "recording's start."
            ),
            "Units": "s",
        },
        "duration": {
            "Description": (
                "Duration of the event in seconds. "
                "Zero indicates an instantaneous event."
            ),
            "Units": "s",
        },
        "trial_type": {
            "Description": (
                "Categorical label for the event. For segments, this is "
                "the segment name (e.g., Baseline, Tilt, Recovery). "
                "For markers, this is the original marker label."
            ),
        },
    }

    # Document cross-device alignment if applicable
    if source_config is not None:
        src_type = _segment_source_field(source_config, "source_type", None)
        ref_tag = _segment_source_field(source_config, "reference_source_tag", "")
        delays = dict(_segment_source_field(source_config, "source_delays", {}))
        if src_type and src_type != "manual":
            sidecar["SegmentSourceType"] = src_type
        if ref_tag:
            sidecar["SegmentReferenceDevice"] = ref_tag
            sidecar["onset"]["Description"] = (
                f"Event onset time in seconds on the {ref_tag} device "
                f"clock (reference timeline)."
            )
        if delays:
            sidecar["SourceDelays"] = {
                "Description": (
                    "Per-device timing offsets in seconds. Positive means "
                    "that device started later than the reference. To "
                    "align events with a non-reference recording, subtract "
                    "the delay from onset and duration values."
                ),
                "Units": "s",
                "Delays": delays,
            }

    with open(filepath, "w", encoding="utf-8") as fh:
        _json.dump(sidecar, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


# -- Scans and sessions files ---------------------------------------


def _write_scans_tsv(
    participant_id: str,
    session_label: str,
    filenames: list[str],
    output_dir: str,
    *,
    participant_label: str | None = None,
    session_bids_label: str | None = None,
) -> None:
    """Write ``sub-<id>_ses-<label>_scans.tsv`` listing all data files."""
    sub_label = participant_label or _sanitize_bids_label(participant_id)
    ses_label = session_bids_label or _sanitize_bids_label(session_label)
    ses_dir = os.path.join(output_dir, f"sub-{sub_label}", f"ses-{ses_label}")
    os.makedirs(ses_dir, exist_ok=True)

    tsv_name = f"sub-{sub_label}_ses-{ses_label}_scans.tsv"
    tsv_path = os.path.join(ses_dir, tsv_name)
    with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("filename\n")
        for fn in filenames:
            fh.write(f"{fn}\n")


def _write_sessions_tsv(
    participant_id: str,
    session_labels: list[str],
    output_dir: str,
    *,
    participant_label: str | None = None,
    labels_are_bids: bool = False,
) -> None:
    """Write ``sub-<id>_sessions.tsv`` listing all sessions for a participant."""
    if len(session_labels) < 2:
        return  # Only write when multiple sessions exist
    sub_label = participant_label or _sanitize_bids_label(participant_id)
    sub_dir = os.path.join(output_dir, f"sub-{sub_label}")
    os.makedirs(sub_dir, exist_ok=True)

    tsv_name = f"sub-{sub_label}_sessions.tsv"
    tsv_path = os.path.join(sub_dir, tsv_name)
    with open(tsv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("session_id\n")
        for label in sorted(session_labels):
            ses_label = label if labels_are_bids else _sanitize_bids_label(label)
            fh.write(f"ses-{ses_label}\n")


# -- Optional post-export validation ----------------------------------


def _run_bids_validation_step(
    output_dir: str,
    *,
    warnings: list[str],
    warning_messages: set[str],
    timeout_sec: int | None = None,
) -> dict[str, Any]:
    """Run the official BIDS validator and fold its outcome into *warnings*.

    Report-only: validator errors do NOT flip export ``success``. A clear
    warning is surfaced either way — including when validation could not be
    run — so the result never implies an unvalidated dataset was checked.
    """
    from nova_services.bids_validation import (
        DEFAULT_TIMEOUT_SEC,
        MANUAL_VALIDATE_HINT,
        validate_and_record,
    )

    validation = validate_and_record(
        output_dir,
        enabled=True,
        timeout=timeout_sec if timeout_sec is not None else DEFAULT_TIMEOUT_SEC,
    )
    if validation.get("ran"):
        errors = validation.get("error_count")
        warnings_found = validation.get("warning_count")
        if errors:
            _append_unique_warning(
                warnings,
                warning_messages,
                "BIDS validator reported "
                f"{errors} error(s) and "
                f"{warnings_found if warnings_found is not None else '?'} "
                "warning(s). The dataset does not pass the official BIDS "
                "validation gate until these errors are resolved; see "
                "code/bids_validator_report.txt.",
            )
        else:
            _append_unique_warning(
                warnings,
                warning_messages,
                validation.get("summary")
                or "BIDS validation completed; see code/bids_validator_report.txt.",
            )
    else:
        _append_unique_warning(
            warnings,
            warning_messages,
            "Automatic BIDS validation was not run: "
            f"{validation.get('reason_not_run')}. Validate manually with "
            f"'{MANUAL_VALIDATE_HINT}' before sharing or publishing.",
        )
    return validation


# -- Main export function ---------------------------------------------


_BIDS_MANAGED_ROOT_FILES = frozenset({
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "README.md",
})


def _clean_previous_bids_export(output_dir: str) -> None:
    """Remove artifacts owned by a previous Physiogazing BIDS export.

    Unknown files at the destination root are preserved.  Cleanup is enabled
    only when a Physiogazing audit/manifest sentinel is present, preventing a
    rerun with a narrower participant scope from silently retaining stale
    ``sub-*`` or derivative trees.
    """
    if not os.path.isdir(output_dir):
        return
    sentinels = (
        os.path.join(output_dir, "code", "supernova_bids_export_audit.json"),
        os.path.join(
            output_dir,
            "derivatives",
            "supernova",
            "provenance",
            "export_manifest.json",
        ),
    )
    if not any(os.path.isfile(path) for path in sentinels):
        return

    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        managed = (
            name in _BIDS_MANAGED_ROOT_FILES
            or name in {"sourcedata", "derivatives", "code"}
            or (name.startswith("sub-") and os.path.isdir(path))
        )
        if not managed:
            continue
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.unlink(path)


def _export_bids_in_place(
    study: StudyFile,
    output_dir: str,
    *,
    copy_source_files: bool = False,
    preserve_sourcedata: bool | None = None,
    analysis_cache: dict[str, Any] | None = None,
    session_snapshots_by_recording: dict[str, Any] | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
    tier1_manual_edits: dict[str, Any] | None = None,
    segment_source_config: Any | None = None,
    validate: bool = False,
    validate_timeout_sec: int | None = None,
    include_group_level_columns: bool = False,
    write_derivatives: bool = True,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Export a study to a BIDS-targeted folder structure.

    Parameters
    ----------
    study : StudyFile
        The study to export.
    output_dir : str
        Root directory for the BIDS output.
    copy_source_files : bool
        If True, preserve original source files under ``sourcedata/``.
        BIDS datatype data files are written from already-ingested signal
        snapshots, never from a second source-file parser.
    preserve_sourcedata : bool
        Optional explicit override for preserving original source files
        under ``sourcedata/``.  Defaults to ``copy_source_files``.
    analysis_cache : dict, optional
        If provided, writes a ``derivatives/supernova/`` folder with
        merged results (CSV + XLSX).  Maps recording_id -> dict with
        ``"segment_results"`` etc.
    session_snapshots_by_recording : dict, optional
        Maps recording_id to the already-ingested ``SessionSignals`` snapshot
        used for BIDS datatype TSVs.  When omitted, Physiogazing only uses a
        hash-validated parsed-session cache; it does not re-parse source files
        with a separate BIDS-only reader.
    include_group_level_columns : bool, optional
        When True, add opt-in ``group_level1``, ``group_level2``, ... columns
        to participants.tsv/json alongside the default ``cohort`` path column.
        Defaults to False.
    write_derivatives : bool, optional
        When False, ``analysis_cache`` is used only for session ``_events``
        files; the caller owns the ``derivatives/`` tree.  Defaults to True.
    progress_callback : callable or None
        ``(current, total, message)`` progress reporter, invoked once per
        recording and once per source-file copy.  A worker may raise from
        it to request cancellation; the exception is never caught here, so
        it propagates out of the export and no partial dataset is published.

    Returns
    -------
    dict
        Export counts, warnings/issues, validation details, and status fields.
        ``success`` means no internal export issue was classified as an error;
        it does not mean BIDS compliance. ``bids_compliance_established`` is
        true only when the official validator ran and reported zero errors.
    """
    warnings: list[str] = []
    warning_messages: set[str] = set()
    issues: list[dict[str, Any]] = []
    entity_decisions: list[dict[str, Any]] = []
    n_recordings = 0
    n_skipped_unfilled = 0
    derivatives_written = False
    derivatives_blocking_errors: list[str] = []

    if type(copy_source_files) is not bool:
        raise TypeError("copy_source_files must be a bool.")
    if type(include_group_level_columns) is not bool:
        raise TypeError("include_group_level_columns must be a bool.")
    if preserve_sourcedata is None:
        preserve_sourcedata = copy_source_files
    elif type(preserve_sourcedata) is not bool:
        raise TypeError("preserve_sourcedata must be a bool when provided.")

    def _progress(current: int, total: int, msg: str) -> None:
        if progress_callback:
            progress_callback(current, total, msg)

    def _append_issue(issue: dict[str, Any]) -> None:
        from nova_services.export_service import format_export_issue

        issues.append(issue)
        line = format_export_issue(issue)
        if line:
            _append_unique_warning(warnings, warning_messages, line)
    # Track which source files have been copied to sourcedata/ to
    # handle deduplication and basename collisions correctly.
    _sourcedata_origins: dict[str, str] = {}  # dest_path -> source_abspath

    diag.event("export.bids_started", {
        "n_participants": len(study.participants),
        "copy_source_files": copy_source_files,
        "preserve_sourcedata": preserve_sourcedata,
        "with_derivatives": bool(analysis_cache and write_derivatives),
        "validate": validate,
        "include_group_level_columns": include_group_level_columns,
    })

    _clean_previous_bids_export(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    participant_label_map = build_participant_bids_labels(
        study,
        warnings=warnings,
        seen=warning_messages,
        decisions=entity_decisions,
    )
    if analysis_cache and write_derivatives:
        from nova_services.export_service import (
            study_recording_data_availability_issues,
        )

        for issue in study_recording_data_availability_issues(
            study,
            analysis_cache,
            context_label="BIDS derivatives export",
        ):
            _append_issue(issue)
        tier1_export_readiness = build_tier1_study_export_readiness(
            study=study,
            tier1_settings_report=tier1_settings_report,
            analysis_state=getattr(study, "analysis_state", None),
        )
        derivatives_blocking_errors = [
            str(message).strip()
            for message in tier1_export_readiness.get("blocking_errors", []) or []
            if str(message).strip()
        ]
        for message in derivatives_blocking_errors:
            _append_unique_warning(
                warnings,
                warning_messages,
                "BIDS derivatives were skipped because "
                + message[0].lower()
                + message[1:],
            )

    # -- Root-level files --
    _write_dataset_description(study, output_dir)
    _write_participants_tsv(
        study,
        output_dir,
        participant_labels=participant_label_map,
        include_group_level_columns=include_group_level_columns,
    )
    _write_participants_json(
        study,
        output_dir,
        include_group_level_columns=include_group_level_columns,
    )
    _write_readme(study, output_dir)

    # Progress denominator counts only recordings that are actually exported,
    # so the per-recording ticks below reach the total exactly.
    total_recordings = sum(
        1
        for participant in study.participants.values()
        for session in participant.sessions.values()
        for recording in session.recordings
        if not is_unfilled_builder_slot(study, recording)
    )
    _progress(0, total_recordings, "Writing BIDS recordings...")

    # -- Per participant / session / recording --
    for pid in sorted(study.participants):
        participant = study.participants[pid]
        sub_label = participant_label_map.get(pid, _sanitize_bids_label(pid))
        session_label_keys = sorted(
            participant.sessions,
            key=lambda key: (
                _sanitize_bids_label(participant.sessions[key].label)
                != participant.sessions[key].label,
                participant.sessions[key].label,
                key,
            ),
        )
        session_label_map = _build_unique_bids_label_map(
            keys=session_label_keys,
            raw_label_for_key=lambda key: participant.sessions[key].label,
            entity_name="session",
            context_for_key=lambda key: (
                f"participant {pid!r}, session "
                f"{participant.sessions[key].label!r}"
            ),
            warnings=warnings,
            seen=warning_messages,
            decisions=entity_decisions,
        )

        for ses_key in sorted(participant.sessions):
            session = participant.sessions[ses_key]
            ses_label = session_label_map.get(
                ses_key,
                _sanitize_bids_label(session.label),
            )
            session_context = (
                f"participant {pid!r}, session {session.label!r}"
            )
            task_label = session.task_label or study.bids_metadata.task_name or ""
            task_bids_label = _sanitize_bids_label(task_label) if task_label else None
            task_description = study.bids_metadata.task_description or ""
            instructions = study.bids_metadata.instructions or ""
            session_data_files: list[str] = []
            used_recording_stems_by_datatype: dict[str, set[str]] = {}
            recording_label_overrides: dict[int, str | None] = {}
            real_session_recordings: list[Recording] = []

            for source_recording in session.recordings:
                # Unfilled builder slot (declared structure, no files yet):
                # there is nothing to export. Skip it — and crucially do not let
                # it abort export of the filled recordings — recording a warning
                # so the gap is visible. Gated on preserve_empty_structure so a
                # legacy no-source recording (snapshot-only export) is unaffected.
                if is_unfilled_builder_slot(study, source_recording):
                    n_skipped_unfilled += 1
                    msg = (
                        f"Skipped unfilled slot {source_recording.id!r} "
                        f"(participant {pid!r}, session {session.label!r}): "
                        f"no source files bound yet."
                    )
                    if msg not in warning_messages:
                        warning_messages.add(msg)
                        warnings.append(msg)
                    continue
                n_recordings += 1
                _progress(
                    n_recordings,
                    total_recordings,
                    f"Exporting recording {n_recordings} of {total_recordings}...",
                )

                # BIDS routing values are derived at export time. Work on a
                # shallow per-recording copy so the export — which runs on a
                # worker thread — never writes derived values back into the
                # GUI-owned study without a dirty flag or an undo entry.
                recording = copy.copy(source_recording)
                real_session_recordings.append(recording)

                # Auto-assign BIDS properties from signal categories
                # if the recording still has defaults and has column_mapping.
                _auto_assign_bids_properties(recording)

                recording_context = (
                    f"recording {recording.id!r} "
                    f"(participant {pid!r}, session {session.label!r})"
                )
                # datatype becomes a directory name and suffix the filename
                # tail; neither is sanitized like the entity labels, so they
                # are validated instead of silently rewritten.
                datatype = _require_bids_path_token(
                    recording.bids_datatype or "beh",
                    field="bids_datatype",
                    context=recording_context,
                )
                suffix = _require_bids_path_token(
                    recording.bids_suffix or "physio",
                    field="bids_suffix",
                    context=recording_context,
                )
                if datatype not in _SUPPORTED_BIDS_DATATYPES:
                    unsupported_datatype_warning = (
                        f"BIDS datatype {datatype!r} for {recording_context} is "
                        "not one of the datatypes Physiogazing writes data for "
                        f"({', '.join(sorted(_SUPPORTED_BIDS_DATATYPES))}); the "
                        "exported tree uses it verbatim and may not validate."
                    )
                    _append_unique_warning(
                        warnings,
                        warning_messages,
                        unsupported_datatype_warning,
                    )
                    entity_decisions.append({
                        "entity": "datatype",
                        "decision": "unsupported_datatype",
                        "context": recording_context,
                        "original_value": datatype,
                        "exported_value": datatype,
                        "warning": unsupported_datatype_warning,
                    })
                recording_label_override = _reserve_recording_stem(
                    used_stems=used_recording_stems_by_datatype.setdefault(
                        datatype,
                        set(),
                    ),
                    participant_id=pid,
                    participant_label=sub_label,
                    session_label=session.label,
                    session_bids_label=ses_label,
                    task_label=task_label,
                    task_bids_label=task_bids_label,
                    recording=recording,
                    suffix=suffix,
                    warnings=warnings,
                    seen=warning_messages,
                    decisions=entity_decisions,
                    context=recording_context,
                )
                recording_label_overrides[id(recording)] = recording_label_override

                if task_label:
                    _warn_if_bids_entity_sanitized(
                        entity_name="task",
                        raw_value=task_label,
                        sanitized_value=task_bids_label or _sanitize_bids_label(task_label),
                        context=session_context,
                        warnings=warnings,
                        seen=warning_messages,
                        decisions=entity_decisions,
                    )
                elif datatype == "beh":
                    missing_task_warning = (
                        "Task label is required by the selected BIDS filename "
                        f"template for beh data but was missing for {session_context}; "
                        'exported filenames and TaskName use "unknown".'
                    )
                    _append_unique_warning(
                        warnings,
                        warning_messages,
                        missing_task_warning,
                    )
                    _record_bids_entity_default(
                        decisions=entity_decisions,
                        entity_name="task",
                        context=session_context,
                        exported_value="unknown",
                        warning=missing_task_warning,
                        original_value=task_label or None,
                    )

                if datatype == "motion":
                    if recording.tracksys_label:
                        _warn_if_bids_entity_sanitized(
                            entity_name="tracksys",
                            raw_value=recording.tracksys_label,
                            sanitized_value=_sanitize_bids_label(
                                recording.tracksys_label,
                            ),
                            context=recording_context,
                            warnings=warnings,
                            seen=warning_messages,
                            decisions=entity_decisions,
                        )
                    else:
                        missing_tracksys_warning = (
                            "tracksys is required by the BIDS motion filename "
                            f"template but was missing for {recording_context}; "
                            'exported filenames use "default".'
                        )
                        _append_unique_warning(
                            warnings,
                            warning_messages,
                            missing_tracksys_warning,
                        )
                        _record_bids_entity_default(
                            decisions=entity_decisions,
                            entity_name="tracksys",
                            context=recording_context,
                            exported_value="default",
                            warning=missing_tracksys_warning,
                            original_value=None,
                        )

                    if recording.recording_label:
                        # The recording label is not a valid BIDS motion
                        # filename entity; it is omitted from the name (the
                        # tracking system is identified by tracksys-<label>).
                        dropped_label_warning = (
                            "Recording label "
                            f"{recording.recording_label!r} is not a valid BIDS "
                            "motion filename entity and was omitted for "
                            f"{recording_context}; motion files are identified "
                            f"by tracksys-{_sanitize_bids_label(recording.tracksys_label or 'default')}. "
                            "Use the tracksys or acq label to distinguish motion "
                            "recordings."
                        )
                        _append_unique_warning(
                            warnings,
                            warning_messages,
                            dropped_label_warning,
                        )
                        entity_decisions.append({
                            "entity": "recording",
                            "decision": "omitted_for_motion",
                            "context": recording_context,
                            "original_value": recording.recording_label,
                            "exported_value": None,
                            "warning": dropped_label_warning,
                        })

                # Create datatype directory
                datatype_dir = os.path.join(
                    output_dir,
                    f"sub-{sub_label}",
                    f"ses-{ses_label}",
                    datatype,
                )
                export_root = Path(output_dir).resolve()
                if not Path(datatype_dir).resolve().is_relative_to(export_root):
                    raise ValueError(
                        "BIDS datatype directory escapes the export root for "
                        f"{recording_context}: {datatype_dir!r}"
                    )
                os.makedirs(datatype_dir, exist_ok=True)

                # JSON sidecar
                sidecar_name = _bids_filename(
                    pid, session.label, task_label, recording, suffix, ".json",
                    participant_label=sub_label,
                    session_bids_label=ses_label,
                    task_bids_label=task_bids_label,
                    recording_label_override=recording_label_override,
                )
                sidecar_path = os.path.join(datatype_dir, sidecar_name)
                channels_path: str | None = None
                if datatype == "motion":
                    channels_name = _bids_filename(
                        pid, session.label, task_label, recording,
                        "channels", ".tsv",
                        participant_label=sub_label,
                        session_bids_label=ses_label,
                        task_bids_label=task_bids_label,
                        recording_label_override=recording_label_override,
                    )
                    channels_path = os.path.join(datatype_dir, channels_name)

                source_columns: list[str] = _recording_columns_from_mapping(recording)
                source_columns_issue = (
                    "no parsed signal snapshot or mapped source columns were available"
                    if recording.source_paths
                    else "no source file paths were configured"
                )
                data_payload: _BIDSDataPayload | None = None
                snapshot, snapshot_source = _resolve_recording_session_snapshot(
                    study,
                    recording,
                    session_snapshots_by_recording=session_snapshots_by_recording,
                    analysis_cache=analysis_cache,
                )
                if snapshot is not None:
                    try:
                        data_payload = _session_snapshot_to_bids_payload(
                            snapshot,
                            recording=recording,
                            recording_context=recording_context,
                        )
                        source_columns = list(data_payload.columns)
                        source_columns_issue = None
                    except ValueError as exc:
                        msg = (
                            f"Could not serialize the ingested signal snapshot "
                            f"for {recording_context} into one BIDS data file: {exc}"
                        )
                        _append_issue(
                            {
                                "severity": "error",
                                "category": "bids_data_snapshot_conversion",
                                "artifact": "bids_data_file",
                                "message": msg,
                                "recording_id": getattr(recording, "id", ""),
                                "snapshot_source": snapshot_source,
                            }
                        )
                        logger.warning(msg)
                elif recording.source_paths:
                    msg = (
                        f"{recording_context} has source file(s), but no "
                        "validated parsed signal snapshot was available for "
                        "BIDS data serialization"
                        + (f" ({snapshot_source})." if snapshot_source else ".")
                        + " Physiogazing did not re-parse the source file with a "
                        "second BIDS-only reader. The transaction was blocked; "
                        "original source paths remain unchanged and are listed "
                        "in the failure report."
                    )
                    _append_issue(
                        {
                            "severity": "error",
                            "category": "bids_ingested_data_unavailable",
                            "artifact": "bids_data_file",
                            "message": msg,
                            "source_paths": [
                                os.path.basename(path)
                                for path in recording.source_paths
                            ],
                            "recording_id": getattr(recording, "id", ""),
                        }
                    )
                    logger.warning(msg)

                # Write BIDS-targeted data files (headerless TSV) only from
                # the same ingested arrays used by the analysis path.
                if data_payload is not None:
                    is_motion = datatype == "motion"
                    bids_ext = ".tsv" if is_motion else ".tsv.gz"
                    data_name = _bids_filename(
                        pid, session.label, task_label, recording,
                        suffix, bids_ext,
                        participant_label=sub_label,
                        session_bids_label=ses_label,
                        task_bids_label=task_bids_label,
                        recording_label_override=recording_label_override,
                    )
                    dest_path = os.path.join(datatype_dir, data_name)
                    _write_bids_data_file(
                        dest_path,
                        data_payload.columns,
                        data_payload.data,
                        compress=(not is_motion),
                    )
                    session_data_files.append(f"{datatype}/{data_name}")

                if recording.source_paths:
                    for src_path in recording.source_paths:
                        if os.path.exists(src_path):
                            continue
                        msg = (
                            "Source file not found while preparing BIDS "
                            "sourcedata preservation: "
                            f"{os.path.basename(src_path)}"
                        )
                        _append_issue(
                            {
                                "severity": "error",
                                "category": "source_file_missing",
                                "artifact": "sourcedata",
                                "message": msg,
                                "source_path": os.path.basename(src_path),
                                "recording_id": getattr(recording, "id", ""),
                            }
                        )
                        logger.warning(msg)

                # -- Preserve original source files in sourcedata/ --
                if not source_columns and source_columns_issue:
                    _append_unique_warning(
                        warnings,
                        warning_messages,
                        _build_source_columns_warning(
                            recording_context=recording_context,
                            source_path=(
                                os.path.basename(recording.source_paths[0])
                                if recording.source_paths
                                else None
                            ),
                            issue=source_columns_issue,
                            datatype=datatype,
                            sidecar_path=sidecar_path,
                        ),
                    )

                if datatype == "motion":
                    motion_duration: float | None = None
                    if (
                        data_payload is not None
                        and data_payload.sampling_frequency_hz
                        and data_payload.data.shape[0]
                    ):
                        motion_duration = (
                            float(data_payload.data.shape[0])
                            / float(data_payload.sampling_frequency_hz)
                        )
                    _write_motion_sidecar(
                        recording, task_label, sidecar_path,
                        task_description=task_description,
                        instructions=instructions,
                        source_columns=source_columns or None,
                        warnings=warnings,
                        recording_context=recording_context,
                        sampling_frequency_hz=(
                            data_payload.sampling_frequency_hz
                            if data_payload is not None
                            else None
                        ),
                        tracking_system_name=(
                            recording.tracksys_label or "default"
                        ),
                        recording_duration_sec=motion_duration,
                    )
                    _write_channels_tsv(
                        channels_path,
                        source_columns or None,
                        column_units=(
                            data_payload.column_units if data_payload is not None else
                            tuple(_mapped_column_unit(recording, col) for col in source_columns)
                        ),
                    )
                else:
                    _write_physio_sidecar(
                        recording, task_label, sidecar_path,
                        task_description=task_description,
                        instructions=instructions,
                        source_columns=source_columns or None,
                        column_units=(
                            data_payload.column_units
                            if data_payload is not None
                            else None
                        ),
                        recording_context=recording_context,
                        sampling_frequency_hz=(
                            data_payload.sampling_frequency_hz
                            if data_payload is not None
                            else None
                        ),
                        start_time_sec=(
                            data_payload.start_time_sec
                            if data_payload is not None
                            else None
                        ),
                    )

                if preserve_sourcedata and recording.source_paths:
                    sourcedata_dir = os.path.join(
                        output_dir,
                        "sourcedata",
                        f"sub-{sub_label}",
                        f"ses-{ses_label}",
                    )
                    os.makedirs(sourcedata_dir, exist_ok=True)
                    for src_path in recording.source_paths:
                        if not os.path.exists(src_path):
                            continue
                        src_abs = os.path.abspath(src_path)
                        basename = os.path.basename(src_path)
                        dest = os.path.join(sourcedata_dir, basename)
                        if os.path.exists(dest):
                            # Same source file (by absolute path) -> skip
                            # Different file with same name -> disambiguate
                            existing_src = _sourcedata_origins.get(dest)
                            if existing_src == src_abs:
                                continue
                            base, ext = os.path.splitext(basename)
                            counter = 2
                            while os.path.exists(dest):
                                dest = os.path.join(
                                    sourcedata_dir, f"{base}_{counter}{ext}",
                                )
                                counter += 1
                        _progress(
                            n_recordings,
                            total_recordings,
                            f"Copying source file {basename}...",
                        )
                        try:
                            shutil.copy2(src_path, dest)
                            _sourcedata_origins[dest] = src_abs
                        except OSError as exc:
                            # exc's str() embeds the absolute source path and
                            # this warning ships inside the published audit.
                            msg = (
                                "Failed to copy source file "
                                f"{os.path.basename(src_path)!r} to "
                                f"sourcedata/: {exc.strerror or exc.errno}"
                            )
                            warnings.append(msg)
                            logger.warning(msg)

            # Write _events.tsv for segments (session-level, on reference timeline)
            _ses_seg_defs = None
            if analysis_cache:
                for rec in real_session_recordings:
                    _rc = analysis_cache.get(rec.id, {})
                    _ses_seg_defs = _rc.get("segment_defs")
                    if _ses_seg_defs is None:
                        _sr = _rc.get("segment_results")
                        if _sr:
                            _ses_seg_defs = [
                                r.segment_def
                                for r in _sr
                                if hasattr(r, "segment_def")
                            ]
                    if _ses_seg_defs:
                        break  # all recordings share the same session segments

            if _ses_seg_defs:
                # Place events in the first recording's datatype dir (beh/ typically)
                first_rec = (
                    real_session_recordings[0]
                    if real_session_recordings else None
                )
                events_datatype = (first_rec.bids_datatype or "beh") if first_rec else "beh"
                events_dir = os.path.join(
                    output_dir,
                    f"sub-{sub_label}",
                    f"ses-{ses_label}",
                    events_datatype,
                )
                os.makedirs(events_dir, exist_ok=True)

                # Build session-level events filename (no recording entity)
                events_parts = [f"sub-{sub_label}", f"ses-{ses_label}"]
                if task_label:
                    events_parts.append(
                        f"task-{task_bids_label or _sanitize_bids_label(task_label)}"
                    )
                else:
                    events_parts.append("task-unknown")
                events_tsv_name = "_".join(events_parts) + "_events.tsv"
                events_tsv_path = os.path.join(events_dir, events_tsv_name)

                # Apply per-recording source delays if configured.
                # Each recording may correspond to a different device with
                # a different clock offset.  Write one events file per
                # recording that has a non-zero delay, plus the reference.
                # The config arrives either as a SegmentSourceConfig object
                # (session export) or as its dict form (dataset export), so
                # read both shapes rather than silently seeing no delays.
                _src_cfg = segment_source_config
                _delays = dict(
                    _segment_source_field(_src_cfg, "source_delays", {}) or {}
                )
                _ref_tag = _segment_source_field(
                    _src_cfg, "reference_source_tag", "",
                )

                if _delays:
                    # Multi-device: write per-recording events with shifted times
                    from nova_services.segment_source import shift_segments_for_source

                    for rec in real_session_recordings:
                        # Resolve the recording's source_tag by checking
                        # which delay key matches any recording identifier.
                        # Candidates: recording_label, import_profile, format, id.
                        rec_source_tag = ""
                        _candidates = [
                            rec.recording_label, rec.import_profile,
                            rec.format, rec.id,
                        ]
                        for cand in _candidates:
                            if cand and cand in _delays:
                                rec_source_tag = cand
                                break
                        if not rec_source_tag:
                            # No delay key matched -- use reference timeline
                            rec_source_tag = _ref_tag or ""

                        shifted_defs = shift_segments_for_source(
                            _ses_seg_defs, rec_source_tag, _delays,
                        )
                        rec_dt = rec.bids_datatype or "beh"
                        rec_events_dir = os.path.join(
                            output_dir, f"sub-{sub_label}",
                            f"ses-{ses_label}", rec_dt,
                        )
                        os.makedirs(rec_events_dir, exist_ok=True)
                        rec_events_name = _bids_filename(
                            pid, session.label, task_label, rec,
                            "events", ".tsv",
                            participant_label=sub_label,
                            session_bids_label=ses_label,
                            task_bids_label=task_bids_label,
                            recording_label_override=recording_label_overrides.get(
                                id(rec),
                            ),
                        )
                        rec_events_path = os.path.join(rec_events_dir, rec_events_name)
                        if _write_events_tsv(rec_events_path, segment_defs=shifted_defs):
                            rec_json_path = rec_events_path.replace(".tsv", ".json")
                            _write_events_json(rec_json_path, source_config=_src_cfg)
                            session_data_files.append(
                                f"{rec_dt}/{os.path.basename(rec_events_path)}"
                            )
                else:
                    # Single-device or no delays: one session-level events file
                    if _write_events_tsv(events_tsv_path, segment_defs=_ses_seg_defs):
                        events_json_path = events_tsv_path.replace(".tsv", ".json")
                        _write_events_json(events_json_path, source_config=_src_cfg)
                        session_data_files.append(
                            f"{events_datatype}/{events_tsv_name}"
                        )

            # Write scans.tsv for this session (lists all data files)
            if session_data_files:
                _write_scans_tsv(
                    pid,
                    session.label,
                    session_data_files,
                    output_dir,
                    participant_label=sub_label,
                    session_bids_label=ses_label,
                )

        # Write sessions.tsv if multiple sessions exist
        session_labels = [
            session_label_map.get(key, _sanitize_bids_label(session.label))
            for key, session in participant.sessions.items()
        ]
        _write_sessions_tsv(
            pid,
            session_labels,
            output_dir,
            participant_label=sub_label,
            labels_are_bids=True,
        )

    # -- sourcedata/ README (BIDS RECOMMENDED when sourcedata exists) --
    if _sourcedata_origins:
        sourcedata_root = os.path.join(output_dir, "sourcedata")
        try:
            _write_sourcedata_readme(sourcedata_root)
        except OSError as exc:
            _append_unique_warning(
                warnings,
                warning_messages,
                f"Failed to write sourcedata/README: {exc}",
            )

    # -- Derivatives --
    if analysis_cache and write_derivatives and not derivatives_blocking_errors:
        try:
            from nova_services.export_service import (
                build_enhanced_export_manifest,
                build_study_export_rows,
                export_csv_bulk,
                export_xlsx_bulk,
                write_export_manifest,
            )
            from nova_services.tier1_export_metadata import (
                build_tier1_generated_by_description,
            )
            from nova_services.segment_result_persistence import (
                collect_raw_parent_lineage,
            )
            rows = build_study_export_rows(
                _study_with_public_demographics(study),
                analysis_cache,
                format="long",
                long_row_organization="segment",
            )
            if rows:
                deriv_root = os.path.join(
                    output_dir, "derivatives", "supernova",
                )
                deriv_dir = os.path.join(deriv_root, "results")
                provenance_dir = os.path.join(deriv_root, "provenance")
                code_dir = os.path.join(deriv_root, "code")
                derivative_written_paths: list[str] = []
                os.makedirs(deriv_dir, exist_ok=True)
                os.makedirs(provenance_dir, exist_ok=True)
                os.makedirs(code_dir, exist_ok=True)

                deriv_desc_path = os.path.join(
                    deriv_root, "dataset_description.json",
                )
                deriv_desc = {
                    "Name": f"{study.study_name or 'Physiogazing'} - derivatives",
                    "BIDSVersion": study.bids_metadata.bids_version,
                    "DatasetType": "derivative",
                    "GeneratedBy": [{
                        # BIDS: the first GeneratedBy.Name MUST be a substring of
                        # the derivative directory name. The directory is
                        # "supernova" (lowercase), so the Name must match its
                        # casing -- "Physiogazing" is NOT a substring of "supernova".
                        "Name": "supernova",
                        "Version": _SUPERNOVA_VERSION,
                        "Description": build_tier1_generated_by_description(
                            "Physiogazing-derived long-format physiological "
                            "summary statistics.",
                            tier1_settings_report=tier1_settings_report,
                            tier1_manual_edits=tier1_manual_edits,
                        ),
                    }],
                    "SourceDatasets": [{"URL": "../.."}],
                }
                # Authors: inherit from the study so the derivatives dataset is
                # not flagged NO_AUTHORS / TOO_FEW_AUTHORS when validated on its
                # own. Only emit when populated (empty array is itself flagged).
                deriv_authors = [
                    str(name).strip()
                    for name in (study.bids_metadata.authors or [])
                    if str(name).strip()
                ]
                if deriv_authors:
                    deriv_desc["Authors"] = deriv_authors
                with open(deriv_desc_path, "w", encoding="utf-8") as fh:
                    json.dump(deriv_desc, fh, indent=2)
                derivative_written_paths.append(deriv_desc_path)

                # A README is RECOMMENDED at the root of every BIDS dataset,
                # including a derivatives dataset validated standalone.
                deriv_readme_path = os.path.join(deriv_root, "README.md")
                with open(deriv_readme_path, "w", encoding="utf-8") as fh:
                    fh.write(_build_derivatives_readme(study))
                derivative_written_paths.append(deriv_readme_path)

                if isinstance(tier1_settings_report, dict) and tier1_settings_report:
                    study_default_payload = tier1_settings_report.get("study_default")
                    if isinstance(study_default_payload, dict):
                        tier1_config_path = os.path.join(
                            code_dir,
                            "tier1_config.json",
                        )
                        with open(
                            tier1_config_path,
                            "w",
                            encoding="utf-8",
                        ) as fh:
                            json.dump(study_default_payload, fh, indent=2)
                        derivative_written_paths.append(tier1_config_path)
                    tier1_provenance_path = os.path.join(
                        provenance_dir,
                        "tier1_settings_provenance.json",
                    )
                    with open(
                        tier1_provenance_path,
                        "w",
                        encoding="utf-8",
                    ) as fh:
                        json.dump(tier1_settings_report, fh, indent=2)
                    derivative_written_paths.append(tier1_provenance_path)

                if isinstance(tier1_manual_edits, dict) and tier1_manual_edits:
                    tier1_edits_path = os.path.join(
                        provenance_dir,
                        "tier1_manual_edits.json",
                    )
                    with open(
                        tier1_edits_path,
                        "w",
                        encoding="utf-8",
                    ) as fh:
                        json.dump(tier1_manual_edits, fh, indent=2)
                    derivative_written_paths.append(tier1_edits_path)

                raw_parent_lineage = collect_raw_parent_lineage(analysis_cache)
                if raw_parent_lineage:
                    raw_parent_lineage_path = os.path.join(
                        provenance_dir,
                        "raw_parent_lineage.json",
                    )
                    with open(
                        raw_parent_lineage_path,
                        "w",
                        encoding="utf-8",
                    ) as fh:
                        json.dump(
                            {
                                "schema_version": (
                                    "supernova_raw_parent_lineage.v1"
                                ),
                                "recordings": raw_parent_lineage,
                            },
                            fh,
                            indent=2,
                            sort_keys=True,
                        )
                    derivative_written_paths.append(raw_parent_lineage_path)

                user_exclusion_regions = {
                    str(recording_id): cached.get("user_exclusion_regions")
                    for recording_id, cached in analysis_cache.items()
                    if isinstance(cached, dict)
                    and cached.get("user_exclusion_regions")
                }
                if user_exclusion_regions:
                    user_exclusion_path = os.path.join(
                        provenance_dir,
                        "user_exclusion_regions.json",
                    )
                    with open(
                        user_exclusion_path,
                        "w",
                        encoding="utf-8",
                    ) as fh:
                        json.dump(user_exclusion_regions, fh, indent=2)
                    derivative_written_paths.append(user_exclusion_path)

                segment_review_artifacts = build_segment_review_artifacts(
                    study,
                    analysis_cache,
                )
                has_segment_review_cells = bool(
                    segment_review_artifacts["summary"]["signal_segment_cell_count"]
                )
                if has_segment_review_cells:
                    review_path = os.path.join(
                        provenance_dir,
                        "segment_signal_review.json",
                    )
                    with open(review_path, "w", encoding="utf-8") as fh:
                        json.dump(
                            segment_review_artifacts,
                            fh,
                            indent=2,
                            sort_keys=True,
                            default=str,
                        )
                    derivative_written_paths.append(review_path)

                summary_stem = "desc-cleanedlong_summary"
                summary_path = os.path.join(deriv_dir, f"{summary_stem}.tsv")
                export_csv_bulk(rows, summary_path, delimiter="\t")
                derivative_written_paths.append(summary_path)
                derivatives_written = True
                summary_sidecar = {
                    "Description": (
                        "Physiogazing-derived long-format physiological summary "
                        "statistics after quality control and artifact handling."
                    ),
                    "Sources": _bids_participant_sources(
                        sorted({
                            str(row.get("participant_id", "")).strip()
                            for row in rows
                            if isinstance(row, dict)
                            and str(row.get("participant_id", "")).strip()
                        }),
                        participant_labels=participant_label_map,
                        context="BIDS derivatives summary",
                        warnings=warnings,
                        seen=warning_messages,
                    ),
                }
                if has_segment_review_cells:
                    summary_sidecar.update({
                        "MetricWithholdingPolicy": (
                            "Segment-scoped review status columns document "
                            "whether each signal contributed metrics within "
                            "each segment. Metrics are withheld for "
                            "segment-signal cells marked rejected or "
                            "not_applicable."
                        ),
                        "SegmentSignalReviewSchemaVersion": (
                            segment_review_artifacts["schema_version"]
                        ),
                        "SegmentSignalReviewMapHash": (
                            segment_review_artifacts["review_map_hash"]
                        ),
                        "SegmentSignalReviewProvenance": (
                            "../provenance/segment_signal_review.json"
                        ),
                    })
                summary_sidecar_path = os.path.join(
                    deriv_dir,
                    f"{summary_stem}.json",
                )
                with open(
                    summary_sidecar_path,
                    "w",
                    encoding="utf-8",
                ) as fh:
                    json.dump(summary_sidecar, fh, indent=2)
                derivative_written_paths.append(summary_sidecar_path)
                try:
                    xlsx_path = os.path.join(deriv_dir, f"{summary_stem}.xlsx")
                    export_xlsx_bulk(rows, xlsx_path)
                    derivative_written_paths.append(xlsx_path)
                except Exception as exc:
                    _append_unique_warning(
                        warnings,
                        warning_messages,
                        f"XLSX derivatives export skipped: {exc}",
                    )
                    _append_issue(
                        {
                            "severity": "warning",
                            "category": "artifact_generation",
                            "artifact": "derivative_results_xlsx",
                            "message": (
                                "BIDS derivatives XLSX export was skipped: "
                                f"{exc}"
                            ),
                        }
                    )
                    logger.warning("Failed to write BIDS XLSX derivatives: %s", exc)
                manifest = build_enhanced_export_manifest(
                    written_paths=list(derivative_written_paths),
                    long_rows=rows,
                    session_keys=sorted(
                        {
                            str(row.get("session_key", "")).strip()
                            for row in rows
                            if isinstance(row, dict)
                            and str(row.get("session_key", "")).strip()
                        }
                    ),
                    export_options={
                        "scope": "bids_derivatives",
                        "format_orientation": "long",
                        "float_precision": None,
                    },
                    validation_warnings=warnings,
                    validation_issue_details=issues,
                    review_artifacts=(
                        segment_review_artifacts
                        if has_segment_review_cells
                        else None
                    ),
                )
                manifest_path = write_export_manifest(
                    manifest,
                    os.path.join(provenance_dir, "export_manifest.json"),
                )
                derivative_written_paths.append(manifest_path)
        except Exception as exc:
            _append_unique_warning(
                warnings,
                warning_messages,
                f"Derivatives generation failed: {exc}",
            )
            _append_issue(
                {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "derivative_results",
                    "message": (
                        "BIDS derivatives generation failed after raw BIDS "
                        f"files were written: {exc}"
                    ),
                }
            )
            logger.warning("Failed to write BIDS derivatives: %s", exc)

    audit_path: str | None = None
    try:
        audit_path = _write_bids_export_audit(
            output_dir,
            warnings=warnings,
            issues=issues,
            entity_decisions=entity_decisions,
        )
    except OSError as exc:
        _append_unique_warning(
            warnings,
            warning_messages,
            f"Failed to write BIDS export audit: {exc}",
        )

    validation: dict[str, Any] | None = None
    if validate:
        validation = _run_bids_validation_step(
            output_dir,
            warnings=warnings,
            warning_messages=warning_messages,
            timeout_sec=validate_timeout_sec,
        )

    success = not any(
        str(issue.get("severity", "")).lower() == "error"
        for issue in issues
    )
    validator_ran = bool(validation and validation.get("ran"))
    validator_error_count = (
        validation.get("error_count") if validator_ran and validation else None
    )
    bids_compliance_established = bool(
        validator_ran and validator_error_count == 0
    )
    diag.event(
        "export.bids_completed",
        {
            "n_participants": len(study.participants),
            "n_recordings": n_recordings,
            "n_skipped_unfilled": n_skipped_unfilled,
            "n_warnings": len(warnings),
            "n_issues": len(issues),
            "n_error_issues": sum(
                1 for issue in issues
                if str(issue.get("severity", "")).lower() == "error"
            ),
            "derivatives_written": derivatives_written,
            "validated": validator_ran,
            "bids_compliance_established": bids_compliance_established,
            "success": success,
        },
        level="info" if success else "warn",
    )
    return {
        "output_dir": output_dir,
        "n_participants": len(study.participants),
        "n_recordings": n_recordings,
        "n_skipped_unfilled": n_skipped_unfilled,
        "warnings": warnings,
        "issues": issues,
        "success": success,
        "success_scope": "export_completed_without_internal_error_issues",
        "bids_compliance_established": bids_compliance_established,
        "derivatives_written": derivatives_written,
        "audit_path": audit_path,
        "entity_decisions": entity_decisions,
        "participant_labels": participant_label_map,
        "validation": validation,
    }


def _replace_stage_prefix(value: Any, stage: Path, target: Path) -> Any:
    if isinstance(value, str):
        return value.replace(str(stage), str(target)).replace(
            stage.as_posix(),
            target.as_posix(),
        )
    if isinstance(value, list):
        return [_replace_stage_prefix(item, stage, target) for item in value]
    if isinstance(value, dict):
        return {
            _replace_stage_prefix(key, stage, target): _replace_stage_prefix(
                item,
                stage,
                target,
            )
            for key, item in value.items()
        }
    return value


def _rewrite_staged_json_paths(stage: Path, target: Path) -> None:
    """Rewrite staged absolute paths before the directory is published."""
    for path in stage.rglob("*.json"):
        try:
            with open(path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        rewritten = _replace_stage_prefix(payload, stage, target)
        if rewritten == payload:
            continue
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rewritten, handle, indent=2, ensure_ascii=False)
    _refresh_staged_manifest_hashes(stage, target)


def _refresh_staged_manifest_hashes(stage: Path, target: Path) -> None:
    """Re-hash manifest artifacts after staged JSON path rewriting.

    Path remapping changes JSON bytes.  Keeping the pre-remap hashes would
    publish a manifest that immediately fails its own integrity check.  This
    routine resolves published paths back into the private stage and refreshes
    manifests in dependency order when one manifest covers another.
    """
    stage = stage.resolve()
    target = target.resolve()
    manifests: dict[Path, dict[str, Any]] = {}
    for path in stage.rglob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and isinstance(
            payload.get("file_hashes"), dict
        ):
            manifests[path.resolve()] = payload

    def _local_path(reference: str, manifest_path: Path) -> Path:
        declared = Path(reference)
        candidates: list[Path] = []
        if declared.is_absolute():
            resolved = declared.resolve(strict=False)
            for published_root, staged_root in (
                (target, stage),
                (stage, stage),
            ):
                try:
                    candidates.append(
                        staged_root / resolved.relative_to(published_root)
                    )
                except ValueError:
                    continue
        else:
            candidates.extend((stage / declared, manifest_path.parent / declared))
            same_name = list(stage.rglob(declared.name))
            if len(same_name) == 1:
                candidates.append(same_name[0])
        for candidate in candidates:
            resolved_candidate = candidate.resolve(strict=False)
            try:
                resolved_candidate.relative_to(stage)
            except ValueError:
                continue
            if resolved_candidate.is_file():
                return resolved_candidate
        raise RuntimeError(
            "Staged manifest references an artifact that cannot be resolved "
            f"inside the transaction: {reference!r}"
        )

    refreshed: set[Path] = set()
    visiting: set[Path] = set()

    def _refresh(manifest_path: Path) -> None:
        if manifest_path in refreshed:
            return
        if manifest_path in visiting:
            raise RuntimeError(
                "Cyclic staged manifest hash dependency detected at "
                f"{manifest_path.name!r}."
            )
        visiting.add(manifest_path)
        payload = manifests[manifest_path]
        updated: dict[str, str] = {}
        for reference in payload["file_hashes"]:
            local_path = _local_path(str(reference), manifest_path)
            if local_path in manifests:
                _refresh(local_path)
            digest = hashlib.sha256()
            with open(local_path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            updated[str(reference)] = digest.hexdigest()
        payload["file_hashes"] = updated
        manifest_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        visiting.remove(manifest_path)
        refreshed.add(manifest_path)

    for manifest_path in sorted(manifests, key=lambda path: len(path.parts), reverse=True):
        _refresh(manifest_path)


def _is_supernova_export_destination(path: Path) -> bool:
    if not path.is_dir():
        return False
    if (
        (path / "code" / "supernova_bids_export_audit.json").is_file()
        or (
            path
            / "derivatives"
            / "supernova"
            / "provenance"
            / "export_manifest.json"
        ).is_file()
    ):
        return True
    description = path / "dataset_description.json"
    try:
        with open(description, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    generated_by = payload.get("GeneratedBy", []) if isinstance(payload, dict) else []
    return any(
        isinstance(entry, dict)
        and str(entry.get("Name", "")).strip().casefold()
        == str(APP_NAME).strip().casefold()
        for entry in generated_by
    )


_EXPORT_OWNERSHIP = Path("code") / "supernova_export_paths.json"


def _record_export_paths(stage: Path) -> None:
    """Record only generated paths, before bringing user files into the stage."""
    inventory = stage / _EXPORT_OWNERSHIP
    inventory.parent.mkdir(parents=True, exist_ok=True)
    paths = {p.relative_to(stage).as_posix() for p in stage.rglob("*")}
    paths.add(_EXPORT_OWNERSHIP.as_posix())
    with inventory.open("w", encoding="utf-8") as handle:
        json.dump({"version": 1, "paths": sorted(paths)}, handle, indent=2)


def _preserve_unowned_entries(previous: Path, stage: Path, *, legacy: bool) -> None:
    owned: set[str] = set()
    if not legacy:
        inventory = previous / _EXPORT_OWNERSHIP
        with inventory.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if (
            not isinstance(payload, dict)
            or payload.get("version") != 1
            or not isinstance(payload.get("paths"), list)
            or not all(isinstance(path, str) for path in payload["paths"])
        ):
            raise ValueError("Invalid export path inventory. Choose an empty destination.")
        owned = set(payload["paths"])

    historical_roots = _BIDS_MANAGED_ROOT_FILES | {
        "sourcedata", "derivatives", "code", "CHANGES", "CITATION.cff", "LICENSE", "physio.json",
    }

    def preserve(directory: Path) -> None:
        for entry in directory.iterdir():
            relative = entry.relative_to(previous)
            destination = stage / relative
            generated = relative.as_posix() in owned
            # Never traverse a junction or follow a symlink into another tree.
            attrs = getattr(entry.lstat(), "st_file_attributes", 0)
            if entry.is_symlink() or attrs & FILE_ATTRIBUTE_REPARSE_POINT:
                if legacy:
                    continue  # The link is preserved in the complete recovery copy.
                raise ValueError(f"Cannot preserve linked export entry {relative}.")
            if legacy and directory == previous:
                if entry.name in historical_roots or entry.name.startswith("sub-") or destination.exists():
                    continue
                readme = entry / "README.md"
                if entry.is_dir() and readme.is_file() and not readme.is_symlink():
                    with readme.open("rb") as handle:
                        if handle.readline(100).strip() == b"# Non-BIDS Group Index":
                            continue
            if entry.is_dir():
                if not generated:
                    destination.mkdir(parents=True, exist_ok=True)
                preserve(entry)
            elif not generated:
                if destination.exists():
                    raise ValueError(
                        f"New export collides with a user file: {relative}. "
                        "Choose an empty destination."
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry, destination)

    preserve(previous)


def _publish_staged_directory(
    stage: Path,
    target: Path,
    *,
    preserve_unknown_root_entries: bool,
) -> Path | None:
    """Swap in a complete stage, retaining the backup until publication succeeds."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_dir():
        raise ValueError("Export destination must be a directory.")
    _record_export_paths(stage)
    legacy = False
    prefix = f"{target.name}.previous-export-"
    transaction_root = Path(tempfile.mkdtemp(
        prefix=prefix,
        dir=str(target.parent),
    ))
    backup = transaction_root / "previous"
    try:
        if target.exists():
            os.replace(target, backup)
            if any(backup.iterdir()):
                # Recheck the actual tree we moved. A new file or a different
                # export could have appeared during the (possibly long) build.
                if not preserve_unknown_root_entries or not _is_supernova_export_destination(backup):
                    raise ValueError("Export destination changed while building. Original files preserved.")
                legacy = not (backup / _EXPORT_OWNERSHIP).is_file()
                _preserve_unowned_entries(backup, stage, legacy=legacy)
        os.replace(stage, target)
    except BaseException:
        # A failed first rename leaves the original at target. Never touch it.
        if backup.exists():
            try:
                if target.exists():
                    # os.replace may have completed before an interruption.
                    if stage.exists():
                        raise RuntimeError("The export destination changed during publication.")
                    os.replace(target, stage)
                os.replace(backup, target)
            except BaseException as exc:
                raise RuntimeError(
                    f"Could not restore the previous export. Recovery copy: {backup}"
                ) from exc
        elif not stage.exists() and target.exists():
            # A new target (no backup) was installed before the interruption.
            os.replace(target, stage)
        transaction_root.rmdir()
        raise
    if legacy and backup.exists():
        return backup
    # A cleanup error after publication must never roll back a successful swap
    # to a backup which the recursive removal may already have partially deleted.
    try:
        shutil.rmtree(transaction_root)
    except OSError:
        logger.warning("Could not remove previous export backup at %s", backup, exc_info=True)
    return None


def _report_legacy_recovery(result: dict[str, Any], recovery: Path | None) -> None:
    if recovery is not None:
        result["previous_export_backup"] = str(recovery)
        message = f"Kept the complete previous export at {recovery} during the file inventory upgrade."
        result.setdefault("warnings", []).append(message)
        logger.warning(message)


def _remap_export_result_paths(
    result: dict[str, Any],
    stage: Path,
    target: Path,
) -> dict[str, Any]:
    return _replace_stage_prefix(result, stage, target)


def _write_failed_export_report(
    target: Path,
    result: dict[str, Any],
    *,
    export_kind: str,
) -> str:
    """Persist failure evidence beside, never inside, the publish target."""
    report = target.parent / (
        f"{target.name}__FAILED_{export_kind.upper()}_EXPORT.json"
    )
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "export_kind": export_kind,
        "published": False,
        "target": str(target),
        "result": result,
    }
    fd, temporary = tempfile.mkstemp(
        prefix=f".{report.name}.",
        suffix=".tmp",
        dir=str(report.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, report)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise
    return str(report)


def export_bids(
    study: StudyFile,
    output_dir: str,
    *,
    copy_source_files: bool = False,
    preserve_sourcedata: bool | None = None,
    analysis_cache: dict[str, Any] | None = None,
    session_snapshots_by_recording: dict[str, Any] | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
    tier1_manual_edits: dict[str, Any] | None = None,
    segment_source_config: Any | None = None,
    validate: bool = False,
    validate_timeout_sec: int | None = None,
    include_group_level_columns: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Build BIDS output in a sibling stage and publish it transactionally.

    Signal tables are generated from ingested snapshots. Including complete
    source files with their original names and metadata requires explicit
    opt-in via ``copy_source_files`` or the ``preserve_sourcedata`` override.

    ``progress_callback`` receives ``(current, total, message)`` while the
    stage is being built.  It may raise to abort the export — the staging
    directory is then removed and the destination is never touched.  The
    last tick is emitted immediately before publication, which is the
    transactional point of no return and is not interruptible.
    """
    from nova_services.study_service import get_all_recordings, source_hashes_match

    def verify_sources():
        for recording in get_all_recordings(study):
            if recording.source_hashes and not source_hashes_match(recording):
                raise ValueError(
                    f"Source files for {recording.id} are missing or have changed. "
                    "Confirm the source in the desktop app before exporting."
                )

    verify_sources()
    target = Path(output_dir).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    existing_entries = list(target.iterdir()) if target.is_dir() else []
    owned_destination = _is_supernova_export_destination(target)
    if existing_entries and not owned_destination:
        preview = ", ".join(entry.name for entry in existing_entries[:8])
        raise ValueError(
            "BIDS export destination is non-empty and is not a recognized "
            "Physiogazing export. Choose an empty directory or a prior "
            f"Physiogazing destination. Existing entries: {preview}"
        )

    stage = Path(tempfile.mkdtemp(
        prefix=f".{target.name}.stage-",
        dir=str(target.parent),
    ))
    try:
        result = _export_bids_in_place(
            study,
            str(stage),
            copy_source_files=copy_source_files,
            preserve_sourcedata=preserve_sourcedata,
            analysis_cache=analysis_cache,
            session_snapshots_by_recording=session_snapshots_by_recording,
            tier1_settings_report=tier1_settings_report,
            tier1_manual_edits=tier1_manual_edits,
            segment_source_config=segment_source_config,
            validate=validate,
            validate_timeout_sec=validate_timeout_sec,
            include_group_level_columns=include_group_level_columns,
            progress_callback=progress_callback,
        )
        if not bool(result.get("success")):
            result = _remap_export_result_paths(result, stage, target)
            result["published"] = False
            result["failure_report_path"] = _write_failed_export_report(
                target,
                result,
                export_kind="bids",
            )
            return result
        required = (
            stage / "dataset_description.json",
            stage / "participants.tsv",
            stage / "participants.json",
            stage / "code" / "supernova_bids_export_audit.json",
        )
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(
                "Staged BIDS export failed structural validation; missing: "
                + ", ".join(missing)
            )
        _rewrite_staged_json_paths(stage, target)
        if progress_callback:
            # Last interruptible moment: publication swaps directories under
            # the destination and must run to completion once started.
            n_done = int(result.get("n_recordings") or 0)
            progress_callback(n_done, n_done, "Publishing BIDS dataset...")
        verify_sources()
        recovery = _publish_staged_directory(
            stage,
            target,
            preserve_unknown_root_entries=owned_destination,
        )
        result = _remap_export_result_paths(result, stage, target)
        result["published"] = True
        _report_legacy_recovery(result, recovery)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
