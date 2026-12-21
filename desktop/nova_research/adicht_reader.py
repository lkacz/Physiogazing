"""Record-aware, bounded LabChart reads without combining channels or filling gaps."""

from __future__ import annotations

import hashlib
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdichtChannel:
    """Native channel descriptor within one record. Missing counts remain unknown."""

    index: int
    name: str
    n: int | None
    fs: float | None
    unit: str


@dataclass(frozen=True)
class AdichtComment:
    record: int
    record_time_sec: float
    time_sec: float
    label: str
    channel: int | None
    comment_id: int | None


@dataclass(frozen=True)
class AdichtRecord:
    """Offset and duration are seconds. Comments also retain record-local time."""

    record: int
    offset: float
    duration: float
    started: datetime | None
    channels: tuple[AdichtChannel, ...]
    comments: tuple[AdichtComment, ...]


def _record_value(
    obj: Any,
    attribute: str,
    rec_idx: int,
    *,
    n_records: int,
    required: bool,
) -> Any:
    """Return one record-specific channel attribute without index guessing."""

    if not hasattr(obj, attribute):
        if required:
            raise ValueError(f"Missing .adicht channel attribute {attribute!r}.")
        return None
    raw = getattr(obj, attribute)
    if isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
        return raw
    # adi-reader stores per-record lists. Recopying the full list for each
    # record would make inventory quadratic in the number of blocks.
    values = raw if isinstance(raw, (list, tuple, np.ndarray)) else list(raw)
    if len(values) == 1:
        return values[0]
    if len(values) != n_records:
        raise ValueError(
            f".adicht channel attribute {attribute!r} has {len(values)} "
            f"value(s) for {n_records} record(s)."
        )
    return values[rec_idx - 1]


def _record_sample_count(ch: Any, rec_idx: int, *, n_records: int) -> int | None:
    """Return the declared count, rejecting lossy integer coercion."""

    raw = _record_value(
        ch, "n_samples", rec_idx, n_records=n_records, required=False
    )
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid .adicht sample count for record {rec_idx}: {raw!r}."
        ) from exc
    if not np.isfinite(value) or value != np.rint(value) or value < 0.0:
        raise ValueError(
            f"Invalid .adicht sample count for record {rec_idx}: {raw!r}."
        )
    return int(value)


def _sampling_rate(ch: Any, rec_idx: int, *, n_records: int, name: str) -> float:
    raw = _record_value(ch, "fs", rec_idx, n_records=n_records, required=True)
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid sampling rate for .adicht channel {name!r}, "
            f"record {rec_idx}: {raw!r}."
        ) from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"Invalid sampling rate for .adicht channel {name!r}, "
            f"record {rec_idx}: {value!r}."
        )
    return value


def _unit(ch: Any, rec_idx: int, *, n_records: int) -> str:
    raw = _record_value(ch, "units", rec_idx, n_records=n_records, required=False)
    return "" if raw is None else str(raw).strip()


def _record_geometry(record: Any, rec_idx: int) -> tuple[datetime | None, float]:
    try:
        n_ticks_raw = float(record.n_ticks)
        tick_dt_raw = record.tick_dt
        tick_dt = (
            float(tick_dt_raw.total_seconds())
            if hasattr(tick_dt_raw, "total_seconds")
            else float(tick_dt_raw)
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot determine .adicht timing geometry for record {rec_idx}."
        ) from exc
    if (
        not np.isfinite(n_ticks_raw)
        or n_ticks_raw != np.rint(n_ticks_raw)
        or n_ticks_raw < 0.0
        or not np.isfinite(tick_dt)
        or tick_dt <= 0.0
    ):
        raise ValueError(
            f"Invalid .adicht tick geometry for record {rec_idx}: "
            f"n_ticks={n_ticks_raw!r}, tick_dt={tick_dt!r}."
        )
    start: datetime | None = None
    try:
        candidate = record.record_time.rec_datetime
        if isinstance(candidate, datetime):
            start = candidate
    except AttributeError:
        pass
    return start, int(n_ticks_raw) * tick_dt


def _record_offsets_and_durations(f: Any) -> tuple[list[float], list[float], list[datetime | None]]:
    if f.n_records <= 0:
        raise ValueError(".adicht file contains no recording blocks")
    if len(f.records) != f.n_records:
        raise ValueError(
            f".adicht declares {f.n_records} record(s) but exposes "
            f"{len(f.records)}."
        )
    starts: list[datetime | None] = []
    durations: list[float] = []
    for rec_idx, record in enumerate(f.records, 1):
        start, duration = _record_geometry(record, rec_idx)
        starts.append(start)
        durations.append(duration)

    if f.n_records == 1:
        return [0.0], durations, starts
    if any(start is None for start in starts):
        raise ValueError(
            ".adicht contains multiple records but one or more record start "
            "datetimes are unavailable; record gaps cannot be reconstructed safely."
        )
    first = starts[0]
    assert first is not None
    offsets = [(start - first).total_seconds() for start in starts if start is not None]
    for idx, offset in enumerate(offsets):
        if not np.isfinite(offset):
            raise ValueError(f".adicht record {idx + 1} has a non-finite start offset")
        if idx and offset < offsets[idx - 1] + durations[idx - 1] - 1e-6:
            raise ValueError(
                f".adicht record {idx + 1} overlaps the preceding record; "
                "a single-valued time axis cannot be constructed."
            )
    return offsets, durations, starts


def _open(file_path: str) -> Any:
    try:
        import adi
    except ImportError as exc:
        raise ImportError(
            "Cannot open .adicht files - the adi-reader library is not "
            "available. Export the LabChart data as .mat or .edf instead."
        ) from exc

    try:
        return adi.read_file(file_path)
    except Exception as exc:
        raise ValueError(f"Cannot read .adicht file: {exc}") from exc


def _comments(
    record: Any, number: int, offset: float, duration: float, diagnostics: list[dict[str, Any]]
) -> tuple[AdichtComment, ...]:
    comments = getattr(record, "comments", None)
    if comments is None:
        raise ValueError(f".adicht record {number} does not expose comments")
    result = []
    for index, comment in enumerate(comments, 1):
        label = str(getattr(comment, "text", "")).strip()
        if not label:
            diagnostics.append({
                "severity": "warning",
                "code": "empty_comment_skipped",
                "message": f"Record {number} comment {index} has an empty label.",
                "record": number,
                "comment": index,
            })
            continue
        try:
            local = float(comment.time)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                f".adicht record {number} comment {index} has no numeric time."
            ) from exc
        if not np.isfinite(local) or local < 0 or local > duration + 1e-6:
            raise ValueError(
                f".adicht record {number} comment {index} has out-of-record time {local!r}."
            )
        result.append(AdichtComment(
            number, local, offset + local, label,
            getattr(comment, "channel_", None), getattr(comment, "id", None),
        ))
    return tuple(result)


def _records(f: Any, diagnostics: list[dict[str, Any]]) -> tuple[AdichtRecord, ...]:
    if f.n_channels <= 0:
        raise ValueError("File contains no channels")
    if len(f.channels) != f.n_channels:
        raise ValueError(".adicht declared channel count differs from available channels")
    offsets, durations, starts = _record_offsets_and_durations(f)
    result = []
    for number, rec in enumerate(f.records, 1):
        offset, duration = offsets[number - 1], durations[number - 1]
        channels = []
        for index, channel in enumerate(f.channels):
            name = str(channel.name).strip()
            if not name:
                raise ValueError(f".adicht channel {index + 1} has an empty name")
            n = _record_sample_count(channel, number, n_records=f.n_records)
            # Inactive channels can lack valid rate and unit attributes.
            rate, unit = None, ""
            if n != 0:
                rate = _sampling_rate(channel, number, n_records=f.n_records, name=name)
                unit = _unit(channel, number, n_records=f.n_records)
                if n is not None and n / rate > duration + max(1e-6, 1.0 / rate):
                    raise ValueError(
                        f".adicht channel {name!r}, record {number} contains "
                        "more samples than fit in the declared record duration."
                    )
            channels.append(AdichtChannel(index, name, n, rate, unit))
        result.append(AdichtRecord(
            number, offset, duration, starts[number - 1], tuple(channels),
            _comments(rec, number, offset, duration, diagnostics),
        ))
    return tuple(result)


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _hash(samples: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples)).hexdigest()


class AdichtReader:
    """Open one LabChart file and read native samples on demand.

    Use a context manager for deterministic release. Records are one-based as
    in LabChart. Channel indices and sample positions are zero-based. Metadata
    is loaded at open time, without fetching samples. No sample arrays are cached.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._file = _open(self.path)
        self.diagnostics: list[dict[str, Any]] = []
        try:
            self.records = _records(self._file, self.diagnostics)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> AdichtReader:
        if self._file is None:
            raise ValueError("LabChart reader is closed")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        # Some adi-reader versions expose only a destructor. Release our
        # reference to the native file in either case.
        f, self._file = self._file, None
        if hasattr(f, "close"):
            f.close()

    def record(self, record: int) -> AdichtRecord:
        number = _integer(record, "record")
        if not 1 <= number <= len(self.records):
            raise ValueError(f"Unknown LabChart record {number}")
        return self.records[number - 1]

    def channel(self, record: int, channel: int | str) -> AdichtChannel:
        """Select by zero-based index or unambiguous exact name, ignoring case."""
        channels = self.record(record).channels
        if isinstance(channel, str):
            name = channel.strip().casefold()
            matches = [c for c in channels if c.name.casefold() == name]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous LabChart channel {channel!r}. Use an index.")
            if matches:
                return matches[0]
        else:
            index = _integer(channel, "channel index")
            if 0 <= index < len(channels):
                return channels[index]
        raise ValueError(f"Unknown LabChart channel {channel!r} in record {record}")

    def _fetch(
        self, record: int, info: AdichtChannel, start: int, stop: int | None
    ) -> np.ndarray:
        if self._file is None:
            raise ValueError("LabChart reader is closed")
        source = self._file.channels[info.index]
        try:
            if start == 0 and stop == info.n:
                raw = np.asarray(source.get_data(record))
            else:
                # The SDK uses one-based, inclusive bounds.
                raw = np.asarray(source.get_data(record, start_sample=start + 1, stop_sample=stop))
        except Exception as exc:
            logger.error("Failed to read record %d for channel %r", record, info.name, exc_info=True)
            raise ValueError(
                f"Cannot read .adicht record {record} for channel {info.name!r}: "
                f"{exc}. The import was stopped so no block is silently omitted."
            ) from exc
        prefix = f".adicht channel {info.name!r}, record {record}"
        if raw.ndim != 1 or raw.dtype.kind not in "biuf":
            raise ValueError(f"{prefix} returned non-vector or non-numeric samples.")
        if stop is not None and len(raw) != stop - start:
            raise ValueError(
                f"{prefix} declares {stop - start} sample(s) but returned {len(raw)}."
            )
        if not len(raw):
            raise ValueError(f"{prefix} declares data but returned an empty array.")
        if np.isinf(raw).any():
            raise ValueError(f"{prefix} contains infinite sample values.")
        if info.n is None:
            assert info.fs is not None
            if len(raw) / info.fs > self.record(record).duration + max(1e-6, 1.0 / info.fs):
                raise ValueError(f"{prefix} contains more samples than fit in the declared record duration.")
        return raw

    def digest(self, record: int, channel: int | str, *, chunk_size: int = 1_000_000) -> str:
        """SHA-256 of native samples in order. Only unknown counts require a full read."""
        info = self.channel(record, channel)
        size = _integer(chunk_size, "chunk_size")
        if size < 1:
            raise ValueError("chunk_size must be positive")
        if info.n == 0:
            raise ValueError(f"Inactive channel {info.name!r} in record {record}")
        if info.n is None:
            return _hash(self._fetch(record, info, 0, None))
        digest = hashlib.sha256()
        for start in range(0, info.n, size):
            raw = self._fetch(record, info, start, min(start + size, info.n))
            digest.update(np.ascontiguousarray(raw))
        return digest.hexdigest()

    def read(
        self,
        record: int,
        channel: int | str,
        *,
        start: int = 0,
        stop: int | None = None,
        expected: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Read a channel or [start, stop) sample slice, retaining the native dtype.

        Optional expected values are index, name, n, fs, unit and digest. A digest
        is always for the full native record. Supplying it with a slice also
        streams the entire channel to verify that record. Omit it for direct
        random access when verification has already been performed.
        """
        info = self.channel(record, channel)
        if info.n == 0:
            raise ValueError(f"Inactive channel {info.name!r} in record {record}")
        start = _integer(start, "start")
        stop = info.n if stop is None else _integer(stop, "stop")
        if info.n is None:
            if start or stop is not None:
                raise ValueError("Cannot slice a channel without a declared sample count")
        elif stop is None or not 0 <= start < stop <= info.n:
            raise ValueError(f"Invalid sample window [{start}, {stop}) for {info.n} samples")
        if expected is not None:
            for field, value in expected.items():
                if field == "digest":
                    continue
                if field not in ("index", "name", "n", "fs", "unit"):
                    raise ValueError(f"Unknown channel check {field!r}")
                if getattr(info, field) != value:
                    raise ValueError(
                        f"Unexpected {field} for channel {info.name!r}, record {record}: "
                        f"expected {value!r}, found {getattr(info, field)!r}."
                    )
        raw = self._fetch(record, info, start, stop)
        if expected is not None and "digest" in expected:
            digest = _hash(raw) if start == 0 and stop == info.n else self.digest(record, info.index)
            if digest != expected["digest"]:
                raise ValueError(f"Native sample digest mismatch for {info.name!r}, record {record}")
        return raw


def read_adicht_channel(
    path: str | os.PathLike[str], record: int, channel: int | str, **kwargs: Any
) -> np.ndarray:
    """Read one channel or sample window and immediately release the file."""
    with AdichtReader(path) as reader:
        return reader.read(record, channel, **kwargs)
