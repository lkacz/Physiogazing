"""Helpers for recording-level metadata editing and source prefill."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

COMMON_RECORDING_METADATA_FIELDS = (
    "recording_label",
    "tracksys_label",
    "acq_label",
    "sampling_frequency_hz",
    "start_time_sec",
    "manufacturer",
    "manufacturer_model",
    "device_serial_number",
)


def apply_recording_metadata_values(
    recording: Any,
    values: dict[str, Any],
    *,
    fields: tuple[str, ...] | None = None,
) -> None:
    """Apply dialog values to one recording, normalising nullable fields."""

    selected = fields or (
        "recording_label",
        "tracksys_label",
        "acq_label",
        "run_index",
        "sampling_frequency_hz",
        "start_time_sec",
        "manufacturer",
        "manufacturer_model",
        "device_serial_number",
        "notes",
    )
    for field in selected:
        if field not in values:
            continue
        value = values[field]
        if field == "tracksys_label":
            text = str(value or "").strip()
            setattr(recording, field, text or None)
        elif field in {
            "recording_label",
            "acq_label",
            "run_index",
            "manufacturer",
            "manufacturer_model",
            "device_serial_number",
        }:
            setattr(recording, field, str(value or "").strip())
        elif field == "notes":
            setattr(recording, field, str(value or ""))
        else:
            setattr(recording, field, value)


def recording_metadata_similarity_key(recording: Any) -> tuple[str, str, str]:
    """Return the conservative matching key for "similar recording" updates."""

    return (
        str(getattr(recording, "type", "") or "").strip().lower(),
        str(getattr(recording, "format", "") or "").strip().lower(),
        str(getattr(recording, "recording_label", "") or "").strip().lower(),
    )


def infer_recording_metadata_from_sources(recording: Any) -> dict[str, Any]:
    """Infer safe recording metadata values from source files and format.

    The helper is intentionally conservative: it returns only values that can be
    read cheaply from headers, known source formats, or stable time columns. It
    never mutates the recording.
    """

    inferred: dict[str, Any] = {}
    fmt = str(getattr(recording, "format", "") or "").strip().lower()
    rec_type = str(getattr(recording, "type", "") or "").strip().lower()
    source_paths = [
        str(path)
        for path in (getattr(recording, "source_paths", None) or [])
        if str(path).strip()
    ]

    if fmt == "finapres_csv" or rec_type == "nova_bundle":
        inferred.update({
            "manufacturer": "Finapres Medical Systems",
            "manufacturer_model": "NOVA",
        })
        for path in source_paths:
            meta = _read_finapres_header_metadata(path)
            serial = _first_metadata_value(
                meta,
                "Device serial",
                "device_serial",
                "Serial number",
            )
            if serial:
                inferred["device_serial_number"] = serial
            break
    elif fmt in {"labchart_mat", "adicht"}:
        inferred.update({
            "manufacturer": "ADInstruments",
            "manufacturer_model": "LabChart",
        })

    if source_paths and "sampling_frequency_hz" not in inferred:
        rate = _infer_sampling_frequency_from_text(source_paths[0])
        if rate is not None:
            inferred["sampling_frequency_hz"] = rate

    return inferred


def _read_initial_lines(path: str, *, max_lines: int = 200) -> list[str]:
    lines: list[str] = []
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
            for _ in range(max_lines):
                line = handle.readline()
                if not line:
                    break
                lines.append(line.rstrip("\r\n"))
    except OSError:
        return []
    return lines


def _read_finapres_header_metadata(path: str) -> dict[str, str]:
    lines = _read_initial_lines(path)
    metadata: dict[str, str] = {}
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue
        if " : " in line and ";" not in line:
            key, _sep, value = line.partition(" : ")
            metadata[key.strip()] = value.strip()
            continue
        if ";" in line and index + 1 < len(lines):
            keys = [part.strip() for part in line.rstrip(";").split(";")]
            if not any(key in {"Measurement", "MeasurementStart"} for key in keys):
                continue
            values = [
                part.strip().strip('"')
                for part in lines[index + 1].strip().rstrip(";").split(";")
            ]
            for key, value in zip(keys, values):
                if key:
                    metadata[key] = value
    return metadata


def _first_metadata_value(metadata: dict[str, str], *keys: str) -> str:
    folded = {key.lower(): value for key, value in metadata.items()}
    for key in keys:
        value = folded.get(key.lower())
        if value:
            return value.strip()
    return ""


def _infer_sampling_frequency_from_text(path: str) -> float | None:
    suffix = Path(path).suffix.lower()
    if suffix not in {".csv", ".tsv", ".txt"}:
        return None
    lines = _read_initial_lines(path, max_lines=1200)
    if len(lines) < 4:
        return None

    for delimiter in ("\t", ",", ";"):
        candidate = _infer_sampling_frequency_with_delimiter(lines, delimiter)
        if candidate is not None:
            return candidate
    return None


def _infer_sampling_frequency_with_delimiter(
    lines: list[str],
    delimiter: str,
) -> float | None:
    for index, line in enumerate(lines[:-3]):
        if delimiter not in line:
            continue
        try:
            columns = next(csv.reader([line], delimiter=delimiter))
        except csv.Error:
            continue
        time_index = _time_column_index(columns)
        if time_index is None:
            continue
        times: list[float] = []
        for data_line in lines[index + 1:]:
            if delimiter not in data_line:
                continue
            try:
                values = next(csv.reader([data_line], delimiter=delimiter))
            except csv.Error:
                continue
            if time_index >= len(values):
                continue
            try:
                value = float(values[time_index].strip().replace(",", "."))
            except ValueError:
                continue
            if math.isfinite(value):
                times.append(value)
            if len(times) >= 500:
                break
        return _stable_sampling_rate(times)
    return None


def _time_column_index(columns: list[str]) -> int | None:
    names = [str(column).strip().lower() for column in columns]
    aliases = {
        "time",
        "time(s)",
        "time (s)",
        "time_sec",
        "time_sec.",
        "timestamp",
        "timestamp(s)",
        "seconds",
    }
    for index, name in enumerate(names):
        normalised = name.replace("[", "(").replace("]", ")")
        if normalised in aliases:
            return index
    return None


def _stable_sampling_rate(times: list[float]) -> float | None:
    if len(times) < 4:
        return None
    arr = np.asarray(times, dtype=float)
    diffs = np.diff(arr)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size < 3:
        return None
    median = float(np.median(diffs))
    if median <= 0.0:
        return None
    spread = float(np.median(np.abs(diffs - median)))
    if spread / median > 0.05:
        return None
    rate = 1.0 / median
    if not math.isfinite(rate) or rate <= 0:
        return None
    return round(rate, 6)
