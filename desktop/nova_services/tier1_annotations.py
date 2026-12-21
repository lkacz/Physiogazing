"""Shared Tier 1 beat annotation helpers."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np


NORMAL_ANNOTATION = "N"
ECTOPIC_ANNOTATION = "E"
ARTIFACT_ANNOTATION = "A"
RESTART_AFTER_INVALID_ANNOTATION = "S"
INVALID_INTERVAL_ANNOTATIONS = frozenset(
    {ECTOPIC_ANNOTATION, ARTIFACT_ANNOTATION}
)


def _copy_annotation_array(values: np.ndarray, *extra_codes: str) -> np.ndarray:
    arr = np.asarray(values).reshape(-1)
    if arr.dtype.kind == "U":
        width = max(arr.dtype.itemsize // 4, *(len(code) for code in extra_codes))
        return arr.astype(f"U{width}", copy=True)
    if arr.dtype.kind == "S":
        width = max(arr.dtype.itemsize, *(len(code) for code in extra_codes))
        return arr.astype(f"S{width}", copy=True)
    return arr.astype(object, copy=True)


def mark_interval_restarts(
    annotations: np.ndarray,
    *,
    invalid_codes: Iterable[str] = INVALID_INTERVAL_ANNOTATIONS,
    restart_code: str = RESTART_AFTER_INVALID_ANNOTATION,
) -> np.ndarray:
    """Mark normal beats that restart interval calculation after bad beats.

    IBI/HR intervals are defined between adjacent beats.  If beat ``i`` is
    ectopic/artifact, interval ``i-1 -> i`` and ``i -> i+1`` are invalid.
    Beat ``i+1`` can still be the first beat of the next valid interval
    ``i+1 -> i+2``.  This helper labels such beats with ``restart_code`` while
    preserving ectopic/artifact annotations.
    """

    out = _copy_annotation_array(
        annotations,
        NORMAL_ANNOTATION,
        restart_code,
        *list(invalid_codes),
    )
    if out.size < 2:
        return out

    invalid = np.isin(out, list(invalid_codes))
    out[out == restart_code] = NORMAL_ANNOTATION
    restart = invalid[:-1] & (out[1:] == NORMAL_ANNOTATION)
    out[1:][restart] = restart_code
    return out


def interval_valid_mask(
    annotations: np.ndarray,
    *,
    invalid_codes: Iterable[str] = INVALID_INTERVAL_ANNOTATIONS,
) -> np.ndarray:
    """Return mask for intervals whose bounding beats are both usable."""

    ann = np.asarray(annotations).reshape(-1)
    if ann.size < 2:
        return np.array([], dtype=bool)
    bad = np.isin(ann, list(invalid_codes))
    return ~(bad[:-1] | bad[1:])


def interval_coverage(result: Any, kept: np.ndarray | None = None) -> dict[str, Any]:
    """Whole-recording support before segment selection and later QC.

    Count the actual durations represented by retained intervals. The
    span between first and last retained event would include every gap.
    """
    intervals = getattr(result, "ibi_ms", None)
    if intervals is None:
        intervals = getattr(result, "ppi_ms", None)
    if intervals is None:
        return {}
    durations = np.asarray(intervals, dtype=float)
    if kept is None:
        kept = interval_valid_mask(result.beat_annotations) & np.isfinite(durations)
    retained = durations[kept]
    stats = {
        "recording_intervals_detected": int(durations.size),
        "recording_intervals_retained": int(retained.size),
    }
    params = result.processing_params or {}
    fs = params.get("sampling_rate_hz")
    samples = params.get("n_samples")
    if fs and samples and fs > 0 and samples > 0:
        stats["recording_interval_time_pct"] = float(
            np.sum(retained) / 1000.0 / (samples / fs) * 100
        )
    # Review prompts only. Do not silently drop observations or treat a
    # well-covered trace as evidence of correct beat identification.
    reasons = []
    if retained.size < 2:
        reasons.append("fewer than two usable intervals")
    elif retained.size < 0.8 * durations.size or stats.get("recording_interval_time_pct", 100) < 80:
        reasons.append("limited interval coverage")
    if hasattr(result, "ppi_ms"):
        if fs and fs < 50:
            reasons.append("low-rate PPG can miss pulses during movement")
        if result.quality_report and result.quality_report.overall_quality != "good":
            reasons.append("reduced PPG waveform quality")
    if reasons:
        stats["recording_interval_review"] = ", ".join(reasons)
    return stats


def coverage_text(stats: dict[str, Any]) -> str:
    if "recording_intervals_detected" not in stats:
        return ""
    kept = stats["recording_intervals_retained"]
    total = stats["recording_intervals_detected"]
    pct = stats.get("recording_interval_time_pct")
    suffix = f" ({pct:.1f}% of recording time)" if pct is not None else ""
    return f"Tier 1 retained {kept:,} of {total:,} intervals{suffix}"
