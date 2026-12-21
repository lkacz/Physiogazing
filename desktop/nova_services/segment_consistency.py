"""Study-level segment name and duration consistency helpers."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from nova_services.diagnostic_recorder import diag


DURATION_TOLERANCE_SEC = 1e-3


def _segment_attr(segment: Any, key: str, default: Any = None) -> Any:
    if isinstance(segment, Mapping):
        return segment.get(key, default)
    return getattr(segment, key, default)


def _format_duration(seconds: float) -> str:
    if not math.isfinite(seconds):
        return "unknown"
    if seconds >= 3600:
        return f"{seconds / 3600.0:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60.0:.1f} min"
    return f"{seconds:.1f}s"


def segment_entry_records(
    segment_store: Mapping[str, Sequence[Any]] | None,
) -> list[dict[str, Any]]:
    """Return parent segment records from a session-keyed segment store."""

    if not isinstance(segment_store, Mapping):
        diag.event("segments.consistency.entry_records_empty", {
            "reason": "segment_store_not_mapping",
            "store_type": type(segment_store).__name__,
        }, level="warn")
        return []
    records: list[dict[str, Any]] = []
    for session_key, segments in segment_store.items():
        if not isinstance(segments, Sequence):
            continue
        for index, segment in enumerate(segments):
            source = str(_segment_attr(segment, "source", "manual") or "manual")
            if source == "batch":
                continue
            name = str(_segment_attr(segment, "name", "") or "").strip()
            if not name:
                continue
            try:
                start_sec = float(_segment_attr(segment, "start_sec"))
                stop_sec = float(_segment_attr(segment, "stop_sec"))
            except (TypeError, ValueError):
                continue
            duration_sec = stop_sec - start_sec
            if not (
                math.isfinite(start_sec)
                and math.isfinite(stop_sec)
                and math.isfinite(duration_sec)
                and duration_sec > 0
            ):
                continue
            records.append({
                "session_key": str(session_key),
                "index": index,
                "id": str(_segment_attr(segment, "id", "") or ""),
                "name": name,
                "normalized_name": name.casefold(),
                "start_sec": start_sec,
                "stop_sec": stop_sec,
                "duration_sec": duration_sec,
                "source": source,
            })
    diag.event("segments.consistency.entry_records", {
        "session_count": len(segment_store),
        "record_count": len(records),
    })
    return records


def segment_name_suggestions(
    segment_store: Mapping[str, Sequence[Any]] | None,
) -> list[str]:
    """Return stable study-wide segment names for editor autocompletion."""

    names: dict[str, str] = {}
    for record in segment_entry_records(segment_store):
        key = str(record["normalized_name"])
        names.setdefault(key, str(record["name"]))
    suggestions = [names[key] for key in sorted(names)]
    diag.event("segments.consistency.name_suggestions", {
        "suggestion_count": len(suggestions),
    })
    return suggestions


def segment_duration_consistency_issues(
    segment_store: Mapping[str, Sequence[Any]] | None,
    *,
    tolerance_sec: float = DURATION_TOLERANCE_SEC,
) -> list[dict[str, Any]]:
    """Find segment names whose durations differ across sessions.

    Returns non-blocking issue dicts suitable for UI warnings and export
    preflight. Overlaps are independently warned and recorded by the segment
    computation path; this check only asks whether a repeated phase label such
    as ``baseline`` has a stable duration.
    """

    groups: dict[str, list[dict[str, Any]]] = {}
    display_names: dict[str, str] = {}
    for record in segment_entry_records(segment_store):
        key = str(record["normalized_name"])
        groups.setdefault(key, []).append(record)
        display_names.setdefault(key, str(record["name"]))

    issues: list[dict[str, Any]] = []
    tolerance = max(float(tolerance_sec), 0.0)
    for key, entries in sorted(groups.items()):
        session_keys = sorted({str(entry["session_key"]) for entry in entries})
        if len(session_keys) < 2:
            continue
        durations = sorted(float(entry["duration_sec"]) for entry in entries)
        if durations[-1] - durations[0] <= tolerance:
            continue
        unique_durations: list[float] = []
        for value in durations:
            if not unique_durations or abs(value - unique_durations[-1]) > tolerance:
                unique_durations.append(value)
        duration_bits = ", ".join(_format_duration(value) for value in unique_durations)
        name = display_names.get(key, key)
        issues.append({
            "name": name,
            "normalized_name": key,
            "entry_count": len(entries),
            "session_count": len(session_keys),
            "session_keys": session_keys,
            "durations_sec": unique_durations,
            "entries": sorted(
                entries,
                key=lambda entry: (
                    str(entry["session_key"]),
                    int(entry["index"]),
                ),
            ),
            "message": (
                f'Segment name "{name}" has inconsistent durations across '
                f"{len(session_keys)} sessions ({duration_bits})."
            ),
        })
    diag.event("segments.consistency.duration_checked", {
        "group_count": len(groups),
        "issue_count": len(issues),
        "tolerance_sec": tolerance,
    }, level="warn" if issues else "info")
    return issues
