"""
Study-mode column ordering and row identity for wide CSV exports.

Defines the deterministic column layout for study-wide exports:
    1. Participant block (fixed order)
    2. Context/status block
    3. Non-segment remainder (lexical order)
    4. Segment blocks grouped by segment label
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from nova_research.segment_reports.csv_emitter import build_duration_token


# ------------------------------------------------------------------
# Participant block columns (fixed order)
# ------------------------------------------------------------------

PARTICIPANT_COLUMNS: list[str] = [
    "participant_id",
    "measurement_date",
    "row_key_unique",
    "measurement_id",
    "age_yrs",
    "height_cm",
    "weight_kg",
    "sex",
    "reference",
    "source_relpath",
    "source_filename",
]

# ------------------------------------------------------------------
# Context/status block columns (fixed order)
# ------------------------------------------------------------------

CONTEXT_COLUMNS: list[str] = [
    "analysis_mode",
    "analysis_fingerprint",
    "status",
    "error_message",
]

# Set for fast membership test
PARTICIPANT_COLUMN_SET: frozenset[str] = frozenset(PARTICIPANT_COLUMNS)
CONTEXT_COLUMN_SET: frozenset[str] = frozenset(CONTEXT_COLUMNS)
PASSTHROUGH_COLUMNS: frozenset[str] = PARTICIPANT_COLUMN_SET | CONTEXT_COLUMN_SET

# ------------------------------------------------------------------
# Canonical session key
# ------------------------------------------------------------------

# Timestamp pattern: YYYY-MM-DD_HH.MM.SS (or with : or - separators)
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}[.:]\d{2}[.:]\d{2}")


def build_row_key_unique(
    participant_id: str,
    measurement_date: str,
) -> str:
    """Build the canonical session key.

    Format: ``participant_id|measurement_date``
    """
    return f"{participant_id}|{measurement_date}"


def disambiguate_row_key(
    base_key: str,
    index: int,
) -> str:
    """Disambiguate a colliding row key with a numeric suffix.

    ``participant|timestamp__1``, ``participant|timestamp__2``
    """
    return f"{base_key}__{index}"


# ------------------------------------------------------------------
# Segment label sorting
# ------------------------------------------------------------------


def _segment_label_sort_key(label: str) -> tuple:
    """Sort key for segment labels.

    Order:
        1. Shorter duration first
        2. Segment base name (alphabetical)
        3. Chunk/bin index (0 if absent)
        4. Full label as tie-breaker
    """
    # Extract duration from token like "300s", "60p5s"
    duration = _extract_duration_from_label(label)

    # Extract base name (before the duration token)
    base = _extract_base_from_label(label)

    # Extract bin/sibling index
    idx = _extract_index_from_label(label)

    return (duration, base, idx, label)


def _extract_duration_from_label(label: str) -> float:
    """Extract duration in seconds from a segment label."""
    # Match patterns like _300s, _60p5s
    m = re.search(r"_(\d+(?:p\d+)?)s(?:_|$)", label)
    if m:
        # Regex guarantees \d+(?:p\d+)? → after p→. always valid float
        return float(m.group(1).replace("p", "."))
    return 0.0


def _extract_base_from_label(label: str) -> str:
    """Extract the base segment name from a label."""
    # Strip everything after the duration token
    m = re.match(r"^(.+?)_\d+(?:p\d+)?s", label)
    if m:
        return m.group(1)
    return label


def _extract_index_from_label(label: str) -> int:
    """Extract sibling or bin index from a label."""
    # Check for bin pattern: _bin_3of6
    m = re.search(r"_bin_(\d+)of\d+$", label)
    if m:
        return int(m.group(1))
    # Check for sibling index: _2, _3
    m = re.search(r"_(\d+)$", label)
    if m:
        return int(m.group(1))
    return 0


# ------------------------------------------------------------------
# Deterministic study-wide column ordering
# ------------------------------------------------------------------


def order_study_columns(
    all_columns: set[str],
    segment_labels: list[str],
) -> list[str]:
    """Produce deterministic column ordering for study CSV.

    Order:
        1. Participant block (fixed)
        2. Context/status block (fixed)
        3. Non-segment remainder (lexical)
        4. Segment blocks grouped by sorted segment label
    """
    ordered: list[str] = []
    used: set[str] = set()

    # 1. Participant block
    for col in PARTICIPANT_COLUMNS:
        if col in all_columns:
            ordered.append(col)
            used.add(col)

    # 2. Context/status block
    for col in CONTEXT_COLUMNS:
        if col in all_columns:
            ordered.append(col)
            used.add(col)

    # 3. Sort segment labels
    sorted_labels = sorted(segment_labels, key=_segment_label_sort_key)

    # Identify segment columns (those ending with a segment label)
    segment_cols: set[str] = set()
    for col in all_columns:
        for label in sorted_labels:
            if col.endswith(f"_{label}"):
                segment_cols.add(col)
                break

    # 3. Non-segment remainder (lexical)
    remainder = sorted(all_columns - used - segment_cols)
    ordered.extend(remainder)
    used.update(remainder)

    # 4. Segment blocks
    for label in sorted_labels:
        label_cols = sorted(
            col for col in segment_cols
            if col.endswith(f"_{label}") and col not in used
        )
        ordered.extend(label_cols)
        used.update(label_cols)

    return ordered


# ------------------------------------------------------------------
# Analysis fingerprint
# ------------------------------------------------------------------


def _validate_segment_for_fingerprint(s: dict[str, Any]) -> dict[str, Any]:
    """Validate and extract segment fields for fingerprint computation.

    Raises ValueError if required fields are missing.
    """
    _required = ("name", "start", "stop")
    _missing = [k for k in _required if k not in s]
    if _missing:
        raise ValueError(
            f"Segment definition is missing required fields for "
            f"fingerprint computation: {_missing}.  Segment: {s!r}"
        )
    return {"name": s["name"], "start": s["start"], "stop": s["stop"]}


def compute_analysis_fingerprint(
    data_hash: str,
    config: dict[str, Any],
    segments: list[dict[str, Any]],
    excluded_regions: list[Any] | None = None,
    versions: dict[str, str] | None = None,
) -> str:
    """Compute a deterministic 8-character hex fingerprint.

    Algorithm:
        1. Build payload dict with sorted keys.
        2. Canonical JSON serialization.
        3. SHA-256 → first 8 hex characters.
    """
    payload = {
        "data_hash": data_hash,
        "config": _sort_recursive(config),
        "segments": sorted(
            [_validate_segment_for_fingerprint(s) for s in segments],
            key=lambda s: s["start"],
        ),
        "excluded_regions": sorted(excluded_regions or [], key=str),
        "versions": _sort_recursive(versions or {}),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def _sort_recursive(obj: Any) -> Any:
    """Recursively sort dicts by key."""
    if isinstance(obj, dict):
        return {k: _sort_recursive(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_sort_recursive(item) for item in obj]
    return obj


# ------------------------------------------------------------------
# Lineage column detection
# ------------------------------------------------------------------

_LINEAGE_RE = re.compile(r"^signal_source_.+")


def is_lineage_column(col: str) -> bool:
    """Return True if the column is a lineage column to be stripped."""
    return bool(_LINEAGE_RE.match(col))


def strip_lineage_columns(row: dict[str, Any]) -> dict[str, Any]:
    """Remove lineage columns from a row dict."""
    return {k: v for k, v in row.items() if not is_lineage_column(k)}
