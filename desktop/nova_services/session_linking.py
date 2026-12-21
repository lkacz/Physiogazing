"""
Multi-source session linking and time alignment.

Different devices (Finapres, ADInstruments, etc.) recording the same
measurement session produce separate files with independent clocks.
This module provides:

1. **SourceFileGroup** — files from one device for one session
2. **SessionLink** — explicit binding of multiple SourceFileGroups
   into a single logical session, with per-source time offsets
3. **Time alignment** — estimate clock offset between sources using
   shared markers, simultaneous-start assumption, or manual offset

Usage flow::

    # 1. Scanner discovers files and groups by source
    nova_group = SourceFileGroup(source_id="finapres_nova", ...)
    adi_group  = SourceFileGroup(source_id="adi_labchart", ...)

    # 2. User links them into one session (UI or study restore)
    link = SessionLink(
        session_key="2000-01-01_12.00.00",
        source_groups=[nova_group, adi_group],
    )

    # 3. Estimate time alignment
    link = estimate_time_offset_from_markers(link, nova_markers, adi_markers)
    # or: link.source_groups[1].time_offset_sec = 0.512  (manual)

    # 4. Load session — offsets are applied to each source's time axis
    session = load_linked_session(link)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Data model
# ------------------------------------------------------------------

@dataclass
class SourceFileGroup:
    """Files from one device for one measurement session.

    Attributes
    ----------
    source_id : str
        Registry source ID (e.g. ``"finapres_nova"``, ``"adi_labchart"``).
    files : dict[str, str]
        Mapping from source tag to file path
        (e.g. ``{"basic": "/path/to/Basic Nova.csv", "advanced": "..."}``).
    file_hashes : dict[str, str]
        SHA-256 hashes for cache invalidation.
    time_offset_sec : float
        Clock offset relative to the session's reference clock.
        Positive means this source's clock is *ahead* — its timestamps
        will be shifted backward by this amount during loading.
    time_offset_method : str
        How the offset was determined: ``"none"`` (default, no offset),
        ``"manual"``, ``"marker_sync"``, ``"simultaneous_start"``,
        ``"cross_correlation"``.
    metadata : dict
        Source-specific metadata (device serial, firmware, etc.).
    """

    source_id: str
    files: dict[str, str] = field(default_factory=dict)
    file_hashes: dict[str, str] = field(default_factory=dict)
    time_offset_sec: float = 0.0
    time_offset_method: str = "none"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionLink:
    """A logical session composed of files from multiple devices.

    Attributes
    ----------
    session_key : str
        Unique session identifier (user-assigned or auto-generated).
    source_groups : list[SourceFileGroup]
        One group per device/source, each with its own files and
        time offset.
    reference_source_id : str
        The source whose clock is treated as the reference (offset = 0).
        Other sources are aligned relative to this.
    notes : str
        User notes about this session link.
    """

    session_key: str
    source_groups: list[SourceFileGroup] = field(default_factory=list)
    reference_source_id: str = ""
    notes: str = ""

    def get_group(self, source_id: str) -> SourceFileGroup | None:
        """Return the group for a specific source, or None."""
        for g in self.source_groups:
            if g.source_id == source_id:
                return g
        return None

    def all_files(self) -> dict[str, str]:
        """Merge all file dicts from all source groups.

        Keys are prefixed with source_id if there's a collision::

            {"basic": "/nova/basic.csv", "adi_ecg": "/adi/ecg.csv"}

        Raises ValueError if the same source tag appears in multiple groups.
        """
        merged: dict[str, str] = {}
        for group in self.source_groups:
            for tag, path in group.files.items():
                if tag in merged:
                    raise ValueError(
                        f"Source tag '{tag}' appears in multiple groups "
                        f"within session '{self.session_key}'. Use distinct "
                        f"source tags for each device."
                    )
                merged[tag] = path
        return merged

    @property
    def is_multi_source(self) -> bool:
        return len(self.source_groups) > 1

    def validate(self) -> list[str]:
        """Return a list of validation warnings (empty = valid)."""
        warnings: list[str] = []
        if not self.source_groups:
            warnings.append("No source groups in session link.")
        if self.is_multi_source and not self.reference_source_id:
            warnings.append(
                "Multi-source session has no reference_source_id set. "
                "Time alignment cannot be applied."
            )
        if self.reference_source_id:
            ref = self.get_group(self.reference_source_id)
            if ref is None:
                warnings.append(
                    f"reference_source_id '{self.reference_source_id}' "
                    f"not found in source groups."
                )
            elif ref.time_offset_sec != 0.0:
                warnings.append(
                    f"Reference source '{self.reference_source_id}' has "
                    f"non-zero offset ({ref.time_offset_sec}s). The "
                    f"reference should have offset=0."
                )
        seen_tags: set[str] = set()
        for group in self.source_groups:
            for tag in group.files:
                if tag in seen_tags:
                    warnings.append(
                        f"Duplicate source tag '{tag}' across groups."
                    )
                seen_tags.add(tag)
        return warnings


# ------------------------------------------------------------------
# Serialization (for study persistence)
# ------------------------------------------------------------------

def session_link_to_dict(link: SessionLink) -> dict[str, Any]:
    """Serialize a SessionLink for JSON storage."""
    return {
        "session_key": link.session_key,
        "reference_source_id": link.reference_source_id,
        "notes": link.notes,
        "source_groups": [
            {
                "source_id": g.source_id,
                "files": dict(g.files),
                "file_hashes": dict(g.file_hashes),
                "time_offset_sec": g.time_offset_sec,
                "time_offset_method": g.time_offset_method,
                "metadata": dict(g.metadata),
            }
            for g in link.source_groups
        ],
    }


def session_link_from_dict(d: dict[str, Any]) -> SessionLink:
    """Deserialize a SessionLink from JSON."""
    groups = []
    for gd in d.get("source_groups", []):
        groups.append(SourceFileGroup(
            source_id=gd["source_id"],
            files=dict(gd.get("files", {})),
            file_hashes=dict(gd.get("file_hashes", {})),
            time_offset_sec=float(gd.get("time_offset_sec", 0.0)),
            time_offset_method=gd.get("time_offset_method", "none"),
            metadata=dict(gd.get("metadata", {})),
        ))
    return SessionLink(
        session_key=d["session_key"],
        source_groups=groups,
        reference_source_id=d.get("reference_source_id", ""),
        notes=d.get("notes", ""),
    )


# ------------------------------------------------------------------
# Time alignment estimation
# ------------------------------------------------------------------

def estimate_offset_from_markers(
    ref_marker_times: np.ndarray,
    other_marker_times: np.ndarray,
    tolerance_sec: float = 5.0,
    *,
    ref_marker_labels: np.ndarray | list[str] | None = None,
    other_marker_labels: np.ndarray | list[str] | None = None,
    min_matches: int = 2,
    minimum_match_fraction: float = 0.5,
) -> tuple[float, int]:
    """Estimate clock offset between two marker time series.

    Finds the offset that maximises the number of matched marker pairs
    within *tolerance_sec*.  Uses a brute-force search over candidate
    offsets derived from all pairwise differences.

    Parameters
    ----------
    ref_marker_times : np.ndarray
        Marker timestamps from the reference source (seconds).
    other_marker_times : np.ndarray
        Marker timestamps from the source to be aligned.
    tolerance_sec : float
        Maximum time difference to consider a marker pair as matched.

    Returns
    -------
    tuple[float, int]
        ``(offset_sec, n_matched)`` — the estimated offset (subtract from
        *other* to align with *ref*) and the number of matched markers.
    """
    ref_marker_times = np.asarray(ref_marker_times, dtype=np.float64)
    other_marker_times = np.asarray(other_marker_times, dtype=np.float64)
    if ref_marker_times.ndim != 1 or other_marker_times.ndim != 1:
        raise ValueError("Marker time arrays must be one-dimensional")
    if len(ref_marker_times) == 0 or len(other_marker_times) == 0:
        raise ValueError(
            "Cannot estimate marker-based offset: one or both marker sets "
            f"are empty (ref={len(ref_marker_times)}, "
            f"other={len(other_marker_times)}).  Provide markers or use "
            f"estimate_offset_simultaneous_start() instead."
        )
    if not np.all(np.isfinite(ref_marker_times)) or not np.all(
        np.isfinite(other_marker_times)
    ):
        raise ValueError("Marker time arrays must contain only finite values")
    if not np.isfinite(tolerance_sec) or tolerance_sec <= 0.0:
        raise ValueError("tolerance_sec must be a finite positive number")
    if int(min_matches) < 1:
        raise ValueError("min_matches must be at least 1")
    if not 0.0 < float(minimum_match_fraction) <= 1.0:
        raise ValueError("minimum_match_fraction must be in (0, 1]")

    labels_supplied = ref_marker_labels is not None or other_marker_labels is not None
    if labels_supplied and (
        ref_marker_labels is None or other_marker_labels is None
    ):
        raise ValueError("Both reference and target marker labels are required")
    if labels_supplied:
        ref_labels = np.asarray(ref_marker_labels, dtype=str)
        other_labels = np.asarray(other_marker_labels, dtype=str)
        if ref_labels.ndim != 1 or len(ref_labels) != len(ref_marker_times):
            raise ValueError("Reference marker labels must match reference times")
        if other_labels.ndim != 1 or len(other_labels) != len(other_marker_times):
            raise ValueError("Target marker labels must match target times")
        ref_labels = np.asarray([value.strip().casefold() for value in ref_labels])
        other_labels = np.asarray([value.strip().casefold() for value in other_labels])
    else:
        ref_labels = np.full(len(ref_marker_times), "", dtype=str)
        other_labels = np.full(len(other_marker_times), "", dtype=str)

    # Candidate offsets: all pairwise differences between markers.
    # Guard against combinatorial explosion with many markers.
    n_candidates = len(ref_marker_times) * len(other_marker_times)
    if n_candidates > 50_000:
        logger.warning(
            "Marker offset estimation has %d candidates "
            "(%d x %d markers) — this may be slow.  Consider "
            "reducing the marker set.",
            n_candidates, len(ref_marker_times), len(other_marker_times),
        )
    candidates: list[float] = []
    for ref_i, rt in enumerate(ref_marker_times):
        for other_i, ot in enumerate(other_marker_times):
            if labels_supplied and ref_labels[ref_i] != other_labels[other_i]:
                continue
            candidates.append(float(ot - rt))
    if not candidates:
        raise ValueError("No marker labels are shared between the two sources")

    shared_labels = sorted(set(ref_labels) & set(other_labels))
    grouped_times: list[tuple[np.ndarray, np.ndarray]] = []
    for label in shared_labels:
        grouped_times.append((
            np.sort(ref_marker_times[ref_labels == label]),
            np.sort(other_marker_times[other_labels == label]),
        ))

    def _one_to_one_matches(offset: float) -> list[tuple[float, float]]:
        """Maximum-cardinality ordered matching without marker reuse."""
        pairs: list[tuple[float, float]] = []
        for ref_sorted, other_sorted in grouped_times:
            shifted = other_sorted - float(offset)
            ref_i = 0
            other_i = 0
            while ref_i < len(ref_sorted) and other_i < len(shifted):
                delta = float(shifted[other_i] - ref_sorted[ref_i])
                if abs(delta) <= tolerance_sec:
                    pairs.append((
                        float(ref_sorted[ref_i]),
                        float(other_sorted[other_i]),
                    ))
                    ref_i += 1
                    other_i += 1
                elif delta < -tolerance_sec:
                    other_i += 1
                else:
                    ref_i += 1
        return pairs

    best_offset = 0.0
    best_pairs: list[tuple[float, float]] = []
    best_residual = float("inf")

    for candidate in candidates:
        pairs = _one_to_one_matches(candidate)
        residual = sum(abs((ot - candidate) - rt) for rt, ot in pairs)
        if len(pairs) > len(best_pairs) or (
            len(pairs) == len(best_pairs) and residual < best_residual
        ):
            best_pairs = pairs
            best_residual = residual
            best_offset = candidate

    if best_pairs:
        # Remove the candidate-pair quantisation: the median matched offset is
        # robust to timestamp jitter, then match one final time at that offset.
        refined_offset = float(np.median([ot - rt for rt, ot in best_pairs]))
        refined_pairs = _one_to_one_matches(refined_offset)
        if len(refined_pairs) >= len(best_pairs):
            best_offset = refined_offset
            best_pairs = refined_pairs

    best_matched = len(best_pairs)
    required_by_fraction = int(
        math.ceil(
            max(len(ref_marker_times), len(other_marker_times))
            * float(minimum_match_fraction)
        )
    )
    required = max(int(min_matches), required_by_fraction)
    if best_matched < required:
        raise ValueError(
            "Marker alignment is underdetermined: only "
            f"{best_matched} one-to-one match(es) found; at least {required} "
            f"are required for {len(ref_marker_times)} reference and "
            f"{len(other_marker_times)} target markers"
        )

    logger.info(
        "Marker-based offset: %.3fs (%d one-to-one marker pairs matched).",
        best_offset,
        best_matched,
    )

    return best_offset, best_matched


def estimate_offset_simultaneous_start(
    ref_start_sec: float,
    other_start_sec: float,
) -> float:
    """Estimate offset assuming both recordings started simultaneously.

    Returns the offset to subtract from *other* timestamps to align
    with *ref*.
    """
    offset = other_start_sec - ref_start_sec
    logger.info(
        "Simultaneous-start offset: %.3fs (ref start=%.3f, other start=%.3f).",
        offset, ref_start_sec, other_start_sec,
    )
    return offset


# ------------------------------------------------------------------
# Loading with alignment
# ------------------------------------------------------------------

def build_linked_file_paths(
    link: SessionLink,
) -> tuple[dict[str, str], dict[str, float]]:
    """Build the file_paths dict and per-source-tag offset map from a SessionLink.

    Returns
    -------
    tuple[dict[str, str], dict[str, float]]
        ``(file_paths, tag_offsets)`` where:
        - ``file_paths`` merges all groups' files (tag → path)
        - ``tag_offsets`` maps source tag → time offset in seconds
    """
    file_paths: dict[str, str] = {}
    tag_offsets: dict[str, float] = {}

    for group in link.source_groups:
        for tag, path in group.files.items():
            if tag in file_paths:
                raise ValueError(
                    f"Duplicate source tag '{tag}' in linked session "
                    f"'{link.session_key}'."
                )
            file_paths[tag] = path
            tag_offsets[tag] = group.time_offset_sec

    return file_paths, tag_offsets
