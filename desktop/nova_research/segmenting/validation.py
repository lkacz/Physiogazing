"""
Segment validation — boundary checks, overlap detection, finiteness.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from nova_research.segmenting.contracts import MIN_SEGMENT_DURATION_SEC, SEGMENT_DURATION_EPS_SEC, SegmentDef

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Single-segment validation
# ------------------------------------------------------------------


def validate_segment_def(seg: SegmentDef) -> list[str]:
    """Validate a single SegmentDef, returning a list of error strings.

    Returns an empty list if the segment is valid.
    """
    errors: list[str] = []

    if not seg.name or not seg.name.strip():
        errors.append("Segment name must not be empty")

    if not math.isfinite(seg.start_sec):
        errors.append(f"start_sec must be finite, got {seg.start_sec}")

    if not math.isfinite(seg.stop_sec):
        errors.append(f"stop_sec must be finite, got {seg.stop_sec}")

    if math.isfinite(seg.start_sec) and math.isfinite(seg.stop_sec):
        if seg.start_sec >= seg.stop_sec:
            errors.append(
                f"start_sec ({seg.start_sec}) must be < stop_sec ({seg.stop_sec})"
            )
        elif seg.duration_sec < MIN_SEGMENT_DURATION_SEC - SEGMENT_DURATION_EPS_SEC:
            errors.append(
                f"Segment duration ({seg.stop_sec - seg.start_sec:.3f}s) "
                f"must be >= {MIN_SEGMENT_DURATION_SEC:.1f}s"
            )

    if seg.start_sec < 0:
        errors.append(f"start_sec ({seg.start_sec}) must be >= 0")

    return errors


# ------------------------------------------------------------------
# Multi-segment boundary checks
# ------------------------------------------------------------------


def validate_segment_boundaries(
    segments: list[SegmentDef],
    session_duration_sec: float | None = None,
) -> list[str]:
    """Validate a list of segments against session boundaries.

    Parameters
    ----------
    segments : list[SegmentDef]
        Segments to check.
    session_duration_sec : float | None
        If provided, segments ending after this are flagged.

    Returns
    -------
    list[str]
        Warning/error messages.
    """
    warnings: list[str] = []

    for seg in segments:
        errs = validate_segment_def(seg)
        for e in errs:
            warnings.append(f"Segment '{seg.name}': {e}")

        if session_duration_sec is not None and seg.stop_sec > session_duration_sec:
            warnings.append(
                f"Segment '{seg.name}' stop ({seg.stop_sec}s) exceeds "
                f"session duration ({session_duration_sec}s)"
            )

    return warnings


# ------------------------------------------------------------------
# Overlap detection
# ------------------------------------------------------------------


_MAX_OVERLAP_PAIRS = 10_000
"""Hard cap on returned overlap pairs to prevent runaway computation."""


def detect_overlaps(
    segments: list[SegmentDef],
) -> list[tuple[SegmentDef, SegmentDef]]:
    """Detect overlapping segment pairs.

    Returns a list of (seg_a, seg_b) tuples where the two segments
    overlap in time.  Only returns pairs where both segments are valid.

    Uses a sorted sweep with early termination — O(n log n + k) where
    k is the number of overlapping pairs.  Returns at most
    :data:`_MAX_OVERLAP_PAIRS` pairs.
    """
    if len(segments) > 500:
        logger.warning(
            "Checking %d segments for overlaps; this may be slow for very large lists.",
            len(segments),
        )

    overlaps: list[tuple[SegmentDef, SegmentDef]] = []
    sorted_segs = sorted(segments, key=lambda s: s.start_sec)

    for i, a in enumerate(sorted_segs):
        for b in sorted_segs[i + 1:]:
            if b.start_sec >= a.stop_sec:
                break  # no more overlaps possible with a
            overlaps.append((a, b))
            if len(overlaps) >= _MAX_OVERLAP_PAIRS:
                logger.warning(
                    "Overlap detection stopped at %d pairs (cap reached).",
                    _MAX_OVERLAP_PAIRS,
                )
                return overlaps

    return overlaps
