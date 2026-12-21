"""Integrity-preserving EDF / EDF+ parser."""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from nova_research.auto_mapping import is_marker_channel
from nova_research.parsed_recording import MarkerEvent, ParsedChannel, ParsedRecording

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EdfLayout:
    reserved: str
    header_bytes: int
    n_records: int
    record_duration_sec: float
    labels: list[str]
    samples_per_record: list[int]
    sample_width: int

    @property
    def discontinuous(self) -> bool:
        return self.reserved.startswith(("EDF+D", "BDF+D"))


def _ascii_int(raw: bytes, *, field: str, allow_negative_one: bool = False) -> int:
    try:
        value = int(raw.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"EDF header field {field!r} is not an integer") from exc
    if value < 0 and not (allow_negative_one and value == -1):
        raise ValueError(f"EDF header field {field!r} has invalid value {value}")
    return value


def _ascii_float(raw: bytes, *, field: str) -> float:
    try:
        value = float(raw.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"EDF header field {field!r} is not numeric") from exc
    if not np.isfinite(value):
        raise ValueError(f"EDF header field {field!r} is non-finite")
    return value


def _read_edf_layout(file_path: str) -> _EdfLayout:
    """Read the fixed EDF header needed to preserve data-record timing."""

    try:
        with open(file_path, "rb") as handle:
            fixed = handle.read(256)
            if len(fixed) != 256:
                raise ValueError("EDF file is shorter than its fixed header")
            header_bytes = _ascii_int(fixed[184:192], field="header_bytes")
            n_records = _ascii_int(
                fixed[236:244], field="number_of_data_records", allow_negative_one=True
            )
            record_duration = _ascii_float(
                fixed[244:252], field="data_record_duration"
            )
            n_signals = _ascii_int(fixed[252:256], field="number_of_signals")
            if n_signals <= 0:
                raise ValueError("EDF header declares no signals")
            expected_header = 256 + n_signals * 256
            if header_bytes != expected_header:
                raise ValueError(
                    f"EDF header declares {header_bytes} bytes, expected "
                    f"{expected_header} for {n_signals} signals."
                )
            signal_header = handle.read(header_bytes - 256)
            if len(signal_header) != header_bytes - 256:
                raise ValueError("EDF per-signal header is truncated")
    except OSError as exc:
        raise ValueError(f"Cannot read EDF header: {exc}") from exc

    cursor = 0

    def fields(width: int) -> list[bytes]:
        nonlocal cursor
        values = [
            signal_header[cursor + i * width:cursor + (i + 1) * width]
            for i in range(n_signals)
        ]
        cursor += n_signals * width
        return values

    raw_labels = fields(16)
    fields(80)  # transducer
    fields(8)   # physical dimension
    fields(8)   # physical minimum
    fields(8)   # physical maximum
    fields(8)   # digital minimum
    fields(8)   # digital maximum
    fields(80)  # prefilter
    raw_samples = fields(8)
    fields(32)  # per-signal reserved
    if cursor != len(signal_header):
        raise ValueError("EDF signal header layout is inconsistent")

    try:
        labels = [value.decode("ascii").strip() for value in raw_labels]
    except UnicodeDecodeError as exc:
        raise ValueError("EDF signal labels must be ASCII") from exc
    samples_per_record = [
        _ascii_int(value, field=f"samples_per_record[{idx}]")
        for idx, value in enumerate(raw_samples)
    ]
    if any(value <= 0 for value in samples_per_record):
        raise ValueError("EDF signal header contains a non-positive samples-per-record")

    version = fixed[:8]
    sample_width = 3 if version.startswith(b"\xffBIOSEMI") else 2
    try:
        reserved = fixed[192:236].decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise ValueError("EDF reserved header field must be ASCII") from exc
    return _EdfLayout(
        reserved=reserved,
        header_bytes=header_bytes,
        n_records=n_records,
        record_duration_sec=record_duration,
        labels=labels,
        samples_per_record=samples_per_record,
        sample_width=sample_width,
    )


_TIMEKEEPING_RE = re.compile(
    r"^([+-](?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?:\x15[^\x14]*)?\x14\x14"
)


def _read_discontinuous_record_starts(
    file_path: str,
    layout: _EdfLayout,
    *,
    n_records: int,
) -> np.ndarray:
    """Decode the mandatory first timekeeping TAL from every EDF+D record."""

    if layout.sample_width != 2:
        raise ValueError(
            "Discontinuous BDF+D timing is not supported safely; convert the "
            "recording to EDF+D or a timestamped lossless format."
        )
    annotation_indices = [
        idx for idx, label in enumerate(layout.labels)
        if label == "EDF Annotations"
    ]
    if not annotation_indices:
        raise ValueError("EDF+D file has no EDF Annotations timekeeping signal")
    annotation_index = annotation_indices[0]
    record_bytes = sum(layout.samples_per_record) * layout.sample_width
    annotation_offset = (
        sum(layout.samples_per_record[:annotation_index]) * layout.sample_width
    )
    annotation_bytes = (
        layout.samples_per_record[annotation_index] * layout.sample_width
    )
    expected_size = layout.header_bytes + n_records * record_bytes
    actual_size = os.path.getsize(file_path)
    if actual_size < expected_size:
        raise ValueError(
            f"EDF+D file is truncated: expected at least {expected_size} bytes, "
            f"found {actual_size}."
        )

    starts: list[float] = []
    with open(file_path, "rb") as handle:
        for record_idx in range(n_records):
            handle.seek(
                layout.header_bytes + record_idx * record_bytes + annotation_offset
            )
            raw = handle.read(annotation_bytes)
            if len(raw) != annotation_bytes:
                raise ValueError(
                    f"EDF+D annotation signal is truncated in record {record_idx + 1}."
                )
            # The annotation signal's two-byte EDF samples are a byte capacity;
            # TAL characters are packed consecutively, not as UTF-16 words.
            try:
                tal = raw.decode("ascii", errors="strict")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"EDF+D annotation signal in record {record_idx + 1} "
                    "contains non-ASCII bytes."
                ) from exc
            match = _TIMEKEEPING_RE.match(tal)
            if match is None:
                raise ValueError(
                    f"EDF+D record {record_idx + 1} has no valid leading "
                    "timekeeping annotation."
                )
            start = float(match.group(1))
            if not np.isfinite(start):
                raise ValueError(
                    f"EDF+D record {record_idx + 1} has a non-finite onset."
                )
            starts.append(start)

    result = np.asarray(starts, dtype=np.float64)
    if np.any(np.diff(result) < layout.record_duration_sec - 1e-9):
        raise ValueError("EDF+D data records overlap or move backwards in time")
    return result


def _read_annotations(reader: Any) -> list[MarkerEvent]:
    try:
        annotations = reader.readAnnotations()
    except Exception as exc:
        raise ValueError(f"Failed to read EDF+ annotations: {exc}") from exc
    if not isinstance(annotations, (tuple, list)) or len(annotations) != 3:
        raise ValueError("EDF+ annotation reader returned an invalid structure")
    onsets, durations, texts = annotations
    if not (len(onsets) == len(durations) == len(texts)):
        raise ValueError(
            "EDF+ annotation arrays have different lengths; refusing partial markers."
        )

    markers: list[MarkerEvent] = []
    for index, (onset, duration, text) in enumerate(
        zip(onsets, durations, texts), 1
    ):
        label = str(text).strip()
        if not label:
            # Empty TALs are timekeeping entries, not user annotations.
            continue
        try:
            onset_value = float(onset)
            duration_value = (
                0.0 if duration is None or str(duration).strip() == ""
                else float(duration)
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"EDF+ annotation {index} has non-numeric timing."
            ) from exc
        if not np.isfinite(onset_value):
            raise ValueError(f"EDF+ annotation {index} has a non-finite onset")
        # pyedflib represents an omitted TAL duration as -1.
        if duration_value == -1.0:
            duration_value = 0.0
        if not np.isfinite(duration_value) or duration_value < 0.0:
            raise ValueError(
                f"EDF+ annotation {index} has an invalid duration {duration_value!r}"
            )
        markers.append(
            MarkerEvent(
                time_sec=onset_value,
                duration_sec=duration_value,
                label=label,
            )
        )
    return markers


def parse_edf(file_path: str) -> ParsedRecording:
    try:
        import pyedflib
    except ImportError as exc:
        raise ImportError("pyedflib is required for EDF import.") from exc

    try:
        layout = _read_edf_layout(file_path)
    except ValueError as exc:
        raise ValueError(f"Cannot read EDF file: {exc}") from exc
    if layout.discontinuous:
        n_records = layout.n_records
        if n_records == -1:
            record_bytes = sum(layout.samples_per_record) * layout.sample_width
            payload_bytes = os.path.getsize(file_path) - layout.header_bytes
            if record_bytes <= 0 or payload_bytes < 0 or payload_bytes % record_bytes:
                raise ValueError(
                    "EDF+D file has an unknown record count and inconsistent size."
                )
            n_records = payload_bytes // record_bytes
        # Validate the record timekeeping before returning the explicit
        # fail-closed diagnostic.  pyedflib deliberately refuses EDF+D, and
        # using readSignal through another contiguous reader would erase gaps.
        _read_discontinuous_record_starts(
            file_path, layout, n_records=n_records
        )
        raise ValueError(
            "EDF+D discontinuous recordings are not supported safely by the "
            "installed EDF decoder. Import was stopped instead of flattening "
            "data-record gaps; convert to a lossless format with explicit "
            "timestamps before import."
        )

    try:
        reader = pyedflib.EdfReader(file_path)
    except Exception as exc:
        raise ValueError(f"Cannot read EDF file: {exc}") from exc

    try:
        n_signals = int(reader.signals_in_file)
        if n_signals <= 0:
            raise ValueError("EDF file contains no signals")
        n_records = int(reader.datarecords_in_file)
        if n_records <= 0:
            raise ValueError("EDF file contains no data records")
        if layout.n_records not in (-1, n_records):
            raise ValueError(
                f"EDF header declares {layout.n_records} data records but "
                f"the reader exposes {n_records}."
            )
        if layout.record_duration_sec <= 0.0:
            raise ValueError(
                "EDF data-record duration must be positive when ordinary "
                "signal channels are present."
            )

        family = "BDF" if layout.sample_width == 3 else "EDF"
        ordinary_layout = [
            (label, samples)
            for label, samples in zip(layout.labels, layout.samples_per_record)
            if label != f"{family} Annotations"
        ]
        if len(ordinary_layout) != n_signals:
            raise ValueError(
                "EDF header signal count does not match the reader's ordinary "
                "signal count."
            )

        metadata: dict[str, Any] = {}
        diagnostics: list[dict[str, Any]] = []
        try:
            metadata["start_datetime"] = reader.getStartdatetime().isoformat()
        except (ValueError, AttributeError, OverflowError):
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "start_datetime_unavailable",
                    "message": "Could not read the EDF recording start datetime.",
                }
            )
        try:
            patient = reader.getPatientName()
        except Exception as exc:
            raise ValueError(f"Cannot read EDF patient metadata: {exc}") from exc
        if not patient:
            try:
                raw_patient = bytes(reader.patient).decode("latin-1").strip()
                patient_parts = raw_patient.split()
                if len(patient_parts) > 3:
                    patient = " ".join(patient_parts[3:])
            except (AttributeError, TypeError, UnicodeDecodeError):
                patient = ""
        if patient:
            metadata["patient"] = str(patient)

        plus_types = {
            value for value in (
                getattr(pyedflib, "FILETYPE_EDFPLUS", None),
                getattr(pyedflib, "FILETYPE_BDFPLUS", None),
            ) if value is not None
        }
        is_edf_plus = reader.filetype in plus_types
        metadata["edf_type"] = family + ("+" if is_edf_plus else "")
        if layout.discontinuous and not is_edf_plus:
            raise ValueError("EDF+D header is inconsistent with the reader file type")
        metadata["discontinuous"] = bool(layout.discontinuous)

        record_starts: np.ndarray | None = None
        if layout.discontinuous:
            record_starts = _read_discontinuous_record_starts(
                file_path, layout, n_records=n_records
            )
            metadata["data_record_starts_sec"] = record_starts.tolist()
            metadata["data_record_duration_sec"] = layout.record_duration_sec

        channels: list[ParsedChannel] = []
        invalid_rate_channels: list[str] = []
        for index in range(n_signals):
            label = str(reader.getLabel(index)).strip()
            expected_label, samples_per_record = ordinary_layout[index]
            if label != expected_label.strip():
                raise ValueError(
                    f"EDF signal {index + 1} label mismatch: header "
                    f"{expected_label!r}, reader {label!r}."
                )
            if not label:
                raise ValueError(f"EDF signal {index + 1} has an empty label")
            unit = str(reader.getPhysicalDimension(index)).strip()
            try:
                sampling_rate = float(reader.getSampleFrequency(index))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"EDF channel {label!r} has a non-numeric sampling frequency."
                ) from exc
            marker_like = is_marker_channel(label)
            if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
                if marker_like:
                    metadata.setdefault("marker_channels", []).append(label)
                    message = (
                        f"Marker-like EDF channel {label!r} has no sample rate "
                        "and was retained as marker-channel metadata only."
                    )
                    diagnostics.append(
                        {
                            "severity": "warning",
                            "code": "zero_rate_marker_channel_not_loaded",
                            "message": message,
                            "channel": label,
                        }
                    )
                    continue
                invalid_rate_channels.append(label)
                continue
            expected_rate = samples_per_record / layout.record_duration_sec
            if not np.isclose(sampling_rate, expected_rate, rtol=1e-9, atol=1e-12):
                raise ValueError(
                    f"EDF channel {label!r} sampling frequency {sampling_rate} "
                    f"does not match {samples_per_record} samples per "
                    f"{layout.record_duration_sec}-second data record."
                )
            if marker_like:
                metadata.setdefault("marker_channels", []).append(label)
            try:
                raw_samples = np.asarray(reader.readSignal(index))
            except Exception as exc:
                raise ValueError(
                    f"Cannot read EDF signal channel {label!r}: {exc}"
                ) from exc
            if raw_samples.ndim != 1 or raw_samples.dtype.kind not in "biuf":
                raise ValueError(
                    f"EDF channel {label!r} returned non-vector or non-numeric samples."
                )
            samples = raw_samples.astype(np.float64, copy=False)
            expected_count = n_records * samples_per_record
            if len(samples) != expected_count:
                raise ValueError(
                    f"EDF channel {label!r} declares {expected_count} sample(s) "
                    f"across {n_records} records but returned {len(samples)}."
                )
            if np.isinf(samples).any():
                raise ValueError(f"EDF channel {label!r} contains infinite samples")

            if record_starts is None:
                parsed = ParsedChannel(
                    name=label,
                    unit=unit,
                    samples=samples,
                    sampling_rate=sampling_rate,
                )
            else:
                per_record = np.arange(samples_per_record, dtype=np.float64) / sampling_rate
                timestamps = np.concatenate(
                    [start + per_record for start in record_starts]
                )
                parsed = ParsedChannel(
                    name=label,
                    unit=unit,
                    samples=samples,
                    timestamps=timestamps,
                )
            channels.append(parsed)

        if invalid_rate_channels:
            raise ValueError(
                "EDF file has non-annotation signal channel(s) with invalid "
                "sampling frequency: " + ", ".join(invalid_rate_channels)
            )
        if not channels:
            raise ValueError("EDF file contains no importable signal channels")

        markers = _read_annotations(reader) if is_edf_plus else []
    finally:
        reader.close()

    warning_messages = [
        str(diag["message"])
        for diag in diagnostics
        if diag.get("severity") == "warning"
    ]
    return ParsedRecording(
        channels=channels,
        markers=markers,
        metadata=metadata,
        source_format="edf",
        file_paths=[file_path],
        import_warnings=warning_messages,
        import_diagnostics=diagnostics,
    )
