"""Integrity-preserving ADInstruments ``.adicht`` parser."""
from __future__ import annotations

from typing import Any

import numpy as np

from nova_research.adicht_reader import (
    AdichtReader,
    _record_offsets_and_durations as _record_offsets_and_durations,
    read_adicht_channel,
)
from nova_research.parsed_recording import MarkerEvent, ParsedChannel, ParsedRecording

__all__ = ["AdichtReader", "parse_adicht", "read_adicht_channel"]


def parse_adicht(file_path: str) -> ParsedRecording:
    """Parse an ADInstruments file while retaining every record boundary."""

    with AdichtReader(file_path) as reader:
        return _parse_adicht_channels(reader, file_path)


def _parse_adicht_channels(reader: AdichtReader, file_path: str) -> ParsedRecording:
    records = reader.records
    offsets = [rec.offset for rec in records]
    record_durations = [rec.duration for rec in records]
    record_starts = [rec.started for rec in records]
    diagnostics: list[dict[str, Any]] = []

    metadata: dict[str, Any] = {
        "record_count": len(records),
        "record_start_offsets_sec": offsets,
        "record_durations_sec": record_durations,
        "records": [],
    }
    if record_starts[0] is not None:
        metadata["start_datetime"] = record_starts[0].isoformat()
    else:
        diagnostics.append(
            {
                "severity": "warning",
                "code": "record_start_datetime_unavailable",
                "message": "The .adicht recording start datetime is unavailable.",
                "record": 1,
            }
        )
    for rec_idx, (offset, duration, start) in enumerate(
        zip(offsets, record_durations, record_starts), 1
    ):
        metadata["records"].append(
            {
                "record": rec_idx,
                "start_offset_sec": offset,
                "duration_sec": duration,
                "start_datetime": start.isoformat() if start is not None else None,
            }
        )

    channels: list[ParsedChannel] = []
    for first in records[0].channels:
        name = first.name
        all_data: list[np.ndarray] = []
        all_times: list[np.ndarray] = []
        rates: list[float] = []
        units: list[str] = []
        active_records: list[int] = []
        missing_count_metadata = False

        for record in records:
            channel = record.channels[first.index]
            if channel.n == 0:
                continue
            if channel.n is None:
                missing_count_metadata = True
            rate = channel.fs
            assert rate is not None
            raw = reader.read(record.record, first.index)
            data = raw.astype(np.float64, copy=False)
            all_data.append(data)
            if len(records) > 1:
                all_times.append(
                    record.offset + np.arange(len(data), dtype=np.float64) / rate
                )
            rates.append(rate)
            units.append(channel.unit)
            active_records.append(record.record)

        if not all_data:
            diagnostics.append(
                {
                    "severity": "info",
                    "code": "empty_channel_skipped",
                    "message": f"Channel {name!r} has no declared samples.",
                    "channel": name,
                }
            )
            continue
        if len(set(units)) != 1:
            raise ValueError(
                f".adicht channel {name!r} changes units across records "
                f"{active_records}: {units}."
            )
        if missing_count_metadata:
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "declared_sample_count_unavailable",
                    "message": (
                        f"Channel {name!r} has no declared sample count for at "
                        "least one record; returned lengths could not be cross-checked."
                    ),
                    "channel": name,
                }
            )

        samples = np.concatenate(all_data)
        if len(records) == 1:
            parsed = ParsedChannel(
                name=name,
                unit=units[0],
                samples=samples,
                sampling_rate=rates[0],
            )
        else:
            timestamps = np.concatenate(all_times)
            if np.any(np.diff(timestamps) <= 0.0):
                raise ValueError(
                    f".adicht channel {name!r} does not produce a strictly "
                    "increasing record-aware time axis."
                )
            parsed = ParsedChannel(
                name=name,
                unit=units[0],
                samples=samples,
                timestamps=timestamps,
            )
        channels.append(parsed)

    if not channels:
        raise ValueError("File contains no importable signal channels")

    markers: list[MarkerEvent] = []
    marker_details: list[dict[str, Any]] = []
    diagnostics.extend(reader.diagnostics)
    for record in records:
        for comment in record.comments:
            markers.append(MarkerEvent(time_sec=comment.time_sec, label=comment.label))
            marker_details.append(
                {
                    "time_sec": comment.time_sec,
                    "record": comment.record,
                    "record_time_sec": comment.record_time_sec,
                    "channel": comment.channel,
                    "comment_id": comment.comment_id,
                }
            )
    if marker_details:
        metadata["marker_details"] = marker_details

    warning_messages = [
        str(diag["message"])
        for diag in diagnostics
        if diag.get("severity") == "warning"
    ]
    return ParsedRecording(
        channels=channels,
        markers=markers,
        metadata=metadata,
        source_format="adicht",
        file_paths=[file_path],
        import_warnings=warning_messages,
        import_diagnostics=diagnostics,
    )
