"""
Segment parsing utilities — time string parsing, text format parsing,
and JSON segment normalization.

Time formats supported:
    - Pure seconds (int/float/string):  ``120``, ``120.5``, ``"123"``
    - MM:SS:  ``"2:03"`` → 123.0
    - HH:MM:SS:  ``"1:02:03"`` → 3723.0
    - HH:MM:SS.fraction:  ``"00:15:42.118"`` → 942.118
"""

from __future__ import annotations

import logging
import math
import re
from decimal import Decimal
from typing import Any

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Time string parsing
# ------------------------------------------------------------------

# Matches HH:MM:SS, MM:SS, or HH:MM:SS.fraction
_TIME_RE = re.compile(
    r"^(\d+):(\d{1,2}):(\d{1,2})(?:\.(\d+))?$"   # HH:MM:SS[.frac]
    r"|"
    r"^(\d+):(\d{1,2})(?:\.(\d+))?$"              # MM:SS[.frac]
)

# Heuristic warning threshold (24 hours)
_MAX_REASONABLE_SEC = 86_400
_MIN_SEGMENT_DURATION_SEC = 1.0
_SEGMENT_DURATION_EPS_SEC = 1e-9


def offset_time_seconds(seconds: float, offset: float) -> float:
    """Apply a protocol offset using the same decimal clock as bin expansion."""
    return float(Decimal(str(seconds)) + Decimal(str(offset)))


def parse_time_value(value: int | float | str) -> float:
    """Parse a time value into seconds.

    Parameters
    ----------
    value : int | float | str
        Numeric seconds or a time string (``MM:SS``, ``HH:MM:SS``,
        ``HH:MM:SS.fraction``).

    Returns
    -------
    float
        Time in seconds.

    Raises
    ------
    ValueError
        If the value cannot be parsed.
    """
    if value is True or value is False:
        raise ValueError("Expected a time, got a boolean")
    if isinstance(value, (int, float)):
        try:
            result = float(value)
        except OverflowError as exc:
            raise ValueError("Time value must be finite") from exc
        if not math.isfinite(result):
            raise ValueError(f"Time value must be finite, got {value}")
        return result

    if not isinstance(value, str):
        raise ValueError(f"Expected number or string, got {type(value).__name__}")

    text = value.strip()
    if not text:
        raise ValueError("Empty time string")

    # Try pure numeric first
    try:
        result = float(text)
    except ValueError:
        result = None
    if result is not None:
        if not math.isfinite(result):
            raise ValueError(f"Time value must be finite, got {text!r}")
        return result

    # Try time format
    m = _TIME_RE.match(text)
    if m is None:
        raise ValueError(f"Cannot parse time value: {text!r}")

    if m.group(1) is not None:
        # HH:MM:SS[.frac]
        hours = int(m.group(1))
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        if minutes > 59:
            raise ValueError(
                f"Invalid minutes value {minutes} in time string {text!r} "
                f"(must be 0-59)"
            )
        if seconds > 59:
            raise ValueError(
                f"Invalid seconds value {seconds} in time string {text!r} "
                f"(must be 0-59)"
            )
        whole = hours * 3600 + minutes * 60 + seconds
        fraction = m.group(4)
    else:
        # MM:SS[.frac] — minutes can exceed 59 (total minutes),
        # but seconds must be 0-59
        minutes = int(m.group(5))
        seconds = int(m.group(6))
        if seconds > 59:
            raise ValueError(
                f"Invalid seconds value {seconds} in time string {text!r} "
                f"(must be 0-59)"
            )
        whole = minutes * 60 + seconds
        fraction = m.group(7)

    # Convert once so that e.g. 00:00:01.128 and 1.128 select the same beat.
    result = float(f"{whole}.{fraction or '0'}")
    if not math.isfinite(result):
        raise ValueError(f"Time value must be finite, got {text!r}")
    return result


# ------------------------------------------------------------------
# Bin normalization
# ------------------------------------------------------------------


def normalize_bins(
    bin_val: Any = None,
    bins_val: Any = None,
) -> list[float]:
    """Normalize ``bin`` and ``bins`` fields into a canonical sorted-unique array.

    Rules:
        1. Always returns an array (possibly empty).
        2. Numeric values only (non-numeric → error).
        3. Positive values only (≤0 → error).
        4. Finite only (NaN/Infinity → error).
        5. Sorted ascending.
        6. Unique (duplicates removed).

    Raises
    ------
    ValueError
        If any value is non-numeric, non-positive, or non-finite.
    """
    collected: list[float] = []

    for label, raw in [("bin", bin_val), ("bins", bins_val)]:
        if raw is None:
            continue
        items: list
        if isinstance(raw, (int, float)):
            items = [raw]
        elif isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            raise ValueError(f"JSON_{label.upper()}_INVALID: expected number or array, got {type(raw).__name__}")

        for item in items:
            if item is True or item is False:
                raise ValueError("JSON_BIN_INVALID: expected a duration, got a boolean")
            try:
                v = float(item)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"JSON_BIN_INVALID: non-numeric bin value {item!r}")
            if not math.isfinite(v):
                raise ValueError(f"JSON_BIN_INVALID: bin value must be finite, got {v}")
            if v <= 0:
                raise ValueError(f"JSON_BIN_INVALID: bin value must be positive, got {v}")
            collected.append(v)

    return sorted(set(collected))


# ------------------------------------------------------------------
# Text format parsing
# ------------------------------------------------------------------


def parse_segment_text(
    text: str,
) -> list[dict[str, Any]]:
    """Parse semicolon-delimited segment text into normalized row dicts.

    Accepted formats::

        <name>;<start>;<stop>[;<subsegment_duration>]
        <session_id>;<name>;<start>;<stop>[;<subsegment_duration>]

    Returns
    -------
    list[dict]
        Each dict has keys: ``source_id`` (str or None), ``name``,
        ``start_sec``, ``stop_sec``, ``bins`` (list[float]).
    """
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for line_num, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 3:
            errors.append(
                f"Line {line_num}: too few fields ({len(parts)}), "
                f"expected at least 3: {line!r}"
            )
            continue

        try:
            row = _parse_text_line(parts, line_num)
            rows.append(row)
        except (ValueError, AssertionError) as exc:
            errors.append(f"Line {line_num}: {exc} — {line!r}")

    if errors:
        raise ValueError(
            f"Segment text parsing failed on {len(errors)} line(s):\n"
            + "\n".join(f"  - {e}" for e in errors)
        )

    return rows


def _parse_text_line(parts: list[str], line_num: int) -> dict[str, Any]:
    """Parse a single text line into a row dict."""
    source_id: str | None = None

    # Determine if first field is a session ID or segment name.
    # Heuristic: try 3-field (name;start;stop[;bin]) first by checking
    # if parts[1] parses as a time.  If parts[1] is NOT a valid time,
    # fall back to 4-field (session_id;name;start;stop[;bin]).
    # This avoids misdetecting numeric segment names as start times
    # only when parts[1] genuinely fails to parse.
    if len(parts) >= 4:
        try:
            parse_time_value(parts[1])
            # parts[1] is a valid time → 3-field format: name;start;stop[;bin]
            name = parts[0]
            start_str = parts[1]
            stop_str = parts[2]
            bin_str = parts[3] if len(parts) > 3 else None
        except ValueError:
            # parts[1] is NOT a time → 4-field format: session_id;name;start;stop[;bin]
            source_id = parts[0]
            name = parts[1]
            start_str = parts[2]
            stop_str = parts[3]
            bin_str = parts[4] if len(parts) > 4 else None
    elif len(parts) == 3:
        name = parts[0]
        start_str = parts[1]
        stop_str = parts[2]
        bin_str = None
    else:
        raise ValueError(f"Expected 3-5 fields, got {len(parts)}")

    start_sec = parse_time_value(start_str)
    stop_sec = parse_time_value(stop_str)

    bins: list[float] = []
    if bin_str:
        try:
            bins = [float(bin_str)]
            if bins[0] <= 0 or not math.isfinite(bins[0]):
                raise ValueError(f"Invalid bin duration: {bin_str}")
        except ValueError:
            raise ValueError(
                f"Line {line_num}: invalid bin value {bin_str!r}. "
                f"Bin duration must be a positive finite number."
            )

    return {
        "source_id": source_id,
        "name": name,
        "start_sec": start_sec,
        "stop_sec": stop_sec,
        "bins": bins,
    }


# ------------------------------------------------------------------
# JSON segment normalization
# ------------------------------------------------------------------


def normalize_json_segment_rows(
    data: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Normalize a JSON segment definition array into canonical row dicts.

    Parameters
    ----------
    data : list[dict]
        The top-level JSON array.  Each entry must have ``id`` and ``segments``.

    Returns
    -------
    rows : list[dict]
        Normalized rows with keys: ``source_id``, ``name``, ``start_sec``,
        ``stop_sec``, ``bins``, ``entry_index``, ``segment_index``.
    warnings : list[str]
        Non-fatal warnings.
    errors : list[str]
        Fatal errors (rows with errors are skipped).
    """
    if not isinstance(data, list):
        return [], [], ["JSON root must be an array"]

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []

    for entry_idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            errors.append(f"Entry {entry_idx}: expected object, got {type(entry).__name__}")
            continue

        source_id = entry.get("id")
        if source_id is None:
            errors.append(f"Entry {entry_idx}: missing required 'id' field")
            continue
        source_id = str(source_id)

        segments = entry.get("segments")
        if not isinstance(segments, list):
            errors.append(f"Entry {entry_idx} (id={source_id}): 'segments' must be an array")
            continue

        for seg_idx, seg in enumerate(segments):
            if not isinstance(seg, dict):
                errors.append(
                    f"Entry {entry_idx}, segment {seg_idx}: expected object"
                )
                continue

            try:
                row = _normalize_one_json_segment(
                    seg, source_id, entry_idx, seg_idx, warnings,
                )
                rows.append(row)
            except ValueError as exc:
                errors.append(
                    f"Entry {entry_idx} (id={source_id}), segment {seg_idx}: {exc}"
                )

    return rows, warnings, errors


def _normalize_one_json_segment(
    seg: dict[str, Any],
    source_id: str,
    entry_idx: int,
    seg_idx: int,
    warnings: list[str],
) -> dict[str, Any]:
    """Normalize a single JSON segment object."""
    ctx = f"Entry {entry_idx} (id={source_id}), segment {seg_idx}"

    name = seg.get("name")
    if not name or not isinstance(name, str):
        raise ValueError("missing or invalid 'name' field")

    # Start (mandatory)
    raw_start = seg.get("start")
    if raw_start is None:
        raise ValueError("missing required 'start' field")
    try:
        start_sec = parse_time_value(raw_start)
    except ValueError as exc:
        raise ValueError(f"invalid 'start': {exc}") from exc

    if "end" in seg:
        raise ValueError(
            "'end' is not a supported field; use 'stop' (absolute time) or "
            "'duration' (seconds from start)"
        )
    raw_stop = seg.get("stop")
    raw_duration = seg.get("duration")

    stop_sec: float | None = None
    duration_sec: float | None = None

    # Parse stop
    if raw_stop is not None:
        try:
            stop_sec = parse_time_value(raw_stop)
        except ValueError:
            warnings.append(f"{ctx}: invalid 'stop' value {raw_stop!r}")
            stop_sec = None

    # Parse duration
    if raw_duration is not None:
        try:
            duration_sec = parse_time_value(raw_duration)
        except ValueError:
            warnings.append(f"{ctx}: invalid 'duration' value {raw_duration!r}")
            duration_sec = None

    # Resolve stop_sec
    if stop_sec is not None and duration_sec is not None:
        warnings.append(f"{ctx}: JSON_STOP_DURATION_BOTH_PRESENT — 'stop' wins")

    if stop_sec is None:
        if duration_sec is None:
            raise ValueError(
                "JSON_END_UNRESOLVABLE: neither 'stop' nor 'duration' provided"
            )
        stop_sec = offset_time_seconds(start_sec, duration_sec)

    # Validate
    if not math.isfinite(start_sec):
        raise ValueError(f"start_sec must be finite, got {start_sec}")
    if not math.isfinite(stop_sec):
        raise ValueError(f"stop_sec must be finite, got {stop_sec}")
    if start_sec < 0:
        raise ValueError(f"start_sec must be >= 0, got {start_sec}")
    if stop_sec <= start_sec:
        raise ValueError(
            f"stop_sec ({stop_sec}) must be > start_sec ({start_sec})"
        )
    if stop_sec - start_sec < _MIN_SEGMENT_DURATION_SEC - _SEGMENT_DURATION_EPS_SEC:
        raise ValueError(
            f"Segment duration ({stop_sec - start_sec:.3f}s) must be >= "
            f"{_MIN_SEGMENT_DURATION_SEC:.1f}s"
        )

    # Heuristic warnings
    if start_sec > _MAX_REASONABLE_SEC:
        warnings.append(f"{ctx}: start_sec ({start_sec}) > 86400 — possible error")
    if stop_sec > _MAX_REASONABLE_SEC:
        warnings.append(f"{ctx}: stop_sec ({stop_sec}) > 86400 — possible error")

    # Bins — raise on invalid values rather than silently dropping
    bins = normalize_bins(seg.get("bin"), seg.get("bins"))

    return {
        "source_id": source_id,
        "name": name,
        "start_sec": start_sec,
        "stop_sec": stop_sec,
        "bins": bins,
        "entry_index": entry_idx,
        "segment_index": seg_idx,
    }
