"""Unified segment source selection and cross-signal alignment.

Provides :class:`SegmentSourceConfig` (user's segment source selection),
:func:`resolve_source_segments` (extraction dispatch), and
:func:`shift_segment_for_source` (per-signal timing offset).

See ``docs/SEGMENT_SOURCE_ALIGNMENT.md`` for the full specification.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from nova_research.segmenting.contracts import SegmentDef
from nova_research.segmenting.parsing import offset_time_seconds

if TYPE_CHECKING:
    from nova_services.signal_model import SessionSignals

logger = logging.getLogger(__name__)

# Valid source type values.
VALID_SOURCE_TYPES: frozenset[str] = frozenset({
    "manual",
    "nova_region_markers",
    "labchart_comments",
    "nova_point_markers",
    "json",
    "schedule",
})


def source_delay_seconds(value: Any) -> float:
    """Resolve the same finite clock correction for windows and exclusions."""
    try:
        delay = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Source delay must be a finite number of seconds.") from exc
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(delay):
        raise ValueError("Source delay must be a finite number of seconds.")
    return 0.0 if math.isclose(delay, 0.0, abs_tol=1e-9) else delay


# ------------------------------------------------------------------
# SegmentSourceConfig
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentSourceConfig:
    """User's segment source selection for one session.

    Fields
    ------
    source_type : str
        One of ``VALID_SOURCE_TYPES``.
    reference_source_tag : str
        The source tag whose clock the raw segment boundaries are on.
    source_delays : dict[str, float]
        Per-source-tag delay in seconds.  Positive means that source
        started *later* than the reference.  Segment boundaries for
        that source are shifted by ``-delay``.
    """

    source_type: str = "manual"
    reference_source_tag: str = ""
    source_delays: dict[str, float] = field(default_factory=dict)

    # Source-specific parameters
    json_path: str | None = None
    marker_pair_pattern: str = "start_end"  # "start_end" | "consecutive"
    point_marker_duration_sec: float = 0.0
    schedule_name: str = ""

    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type {self.source_type!r}; "
                f"must be one of {sorted(VALID_SOURCE_TYPES)}"
            )
        if (isinstance(self.point_marker_duration_sec, (bool, np.bool_))
                or not math.isfinite(self.point_marker_duration_sec)
                or self.point_marker_duration_sec < 0.0):
            raise ValueError(
                f"point_marker_duration_sec must be finite and >= 0, "
                f"got {self.point_marker_duration_sec}"
            )
        if self.marker_pair_pattern not in ("start_end", "consecutive"):
            raise ValueError(
                f"marker_pair_pattern must be 'start_end' or 'consecutive', "
                f"got {self.marker_pair_pattern!r}"
            )
        # Freeze mutable dicts to enforce true immutability.
        object.__setattr__(
            self, "source_delays", MappingProxyType({
                str(key): source_delay_seconds(value) for key, value in self.source_delays.items()
            }),
        )
        object.__setattr__(
            self, "metadata", MappingProxyType(dict(self.metadata)),
        )

    def __deepcopy__(self, memo):
        """Snapshot nested marker metadata without trying to pickle a mappingproxy."""
        return type(self).from_dict(deepcopy(self.to_dict(), memo))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        d: dict[str, Any] = {
            "source_type": self.source_type,
            "reference_source_tag": self.reference_source_tag,
            "source_delays": dict(self.source_delays),
        }
        if self.json_path is not None:
            d["json_path"] = self.json_path
        if self.marker_pair_pattern != "start_end":
            d["marker_pair_pattern"] = self.marker_pair_pattern
        if self.point_marker_duration_sec != 0.0:
            d["point_marker_duration_sec"] = self.point_marker_duration_sec
        if self.schedule_name:
            d["schedule_name"] = self.schedule_name
        if self.metadata:
            d["metadata"] = dict(self.metadata)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SegmentSourceConfig:
        """Reconstruct from a dict produced by :meth:`to_dict`."""
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in d.items() if k in known}
        return cls(**filtered)


# ------------------------------------------------------------------
# resolve_source_segments — extraction dispatch
# ------------------------------------------------------------------


def resolve_source_segments(
    config: SegmentSourceConfig,
    session: SessionSignals,
    *,
    json_data: list[dict[str, Any]] | None = None,
    current_segment_defs: list[SegmentDef] | None = None,
) -> list[SegmentDef]:
    """Extract segment definitions from the selected source.

    Parameters
    ----------
    config : SegmentSourceConfig
        The user's source selection.
    session : SessionSignals
        Loaded session with signals and markers.
    json_data : list[dict] | None
        Pre-loaded JSON segment data (for ``source_type="json"``).
    current_segment_defs : list[SegmentDef] | None
        Current segment definitions from app state
        (for ``source_type="manual"``).

    Returns
    -------
    list[SegmentDef]
        Segment definitions on the reference source's timeline.
    """
    source_type = config.source_type

    if source_type == "manual":
        return list(current_segment_defs) if current_segment_defs else []

    if source_type == "nova_region_markers":
        return _resolve_nova_region_markers(session)

    if source_type == "labchart_comments":
        return _resolve_labchart_comments(session, config)

    if source_type == "nova_point_markers":
        return _resolve_nova_point_markers(session, config)

    if source_type == "json":
        return _resolve_json(json_data, session)

    if source_type == "schedule":
        return _resolve_schedule(config)

    raise ValueError(f"Unknown source_type: {source_type!r}")


# ------------------------------------------------------------------
# Per-source-type extraction helpers
# ------------------------------------------------------------------


def _resolve_nova_region_markers(session: SessionSignals) -> list[SegmentDef]:
    """Convert ``session.segment_regions`` to ``SegmentDef`` list."""
    defs: list[SegmentDef] = []
    for idx, region in enumerate(session.segment_regions or []):
        seg = SegmentDef.create(
            name=region.get("label", f"Region {idx + 1}"),
            start_sec=float(region["start"]),
            stop_sec=float(region["stop"]),
            source="nova_region_markers",
        )
        defs.append(seg)
    logger.info(
        "Resolved %d segment(s) from NOVA region markers.", len(defs),
    )
    return defs


def _resolve_labchart_comments(
    session: SessionSignals,
    config: SegmentSourceConfig,
) -> list[SegmentDef]:
    """Extract segments from LabChart comment markers in markers_df."""
    from nova_services.io_service import extract_segment_regions

    markers_df = session.markers_df
    if markers_df is None or markers_df.empty:
        logger.warning("No markers available for LabChart comment extraction.")
        return []

    ref_tag = config.reference_source_tag
    if ref_tag and "_source_tag" not in markers_df.columns:
        raise ValueError(f"Marker source tags are unavailable; cannot identify reference {ref_tag!r}.")
    if "_source_tag" in markers_df.columns:
        tags = markers_df["_source_tag"].astype(str)
        if ref_tag:
            # MAT signals are tagged "mat"; their parser records "labchart_mat".
            aliases = {"mat", "labchart_mat"} if ref_tag in {"mat", "labchart_mat"} else {ref_tag}
            markers_df = markers_df[tags.isin(aliases)]
            if markers_df.empty:
                raise ValueError(f"No LabChart markers from reference source {ref_tag!r}.")
        else:
            markers_df = markers_df[tags.isin({"mat", "labchart_mat", "adicht"}) | tags.str.startswith("adi_")]

    regions = extract_segment_regions(markers_df)
    defs: list[SegmentDef] = []
    for idx, region in enumerate(regions):
        seg = SegmentDef.create(
            name=region.get("label", f"LabChart Region {idx + 1}"),
            start_sec=float(region["start"]),
            stop_sec=float(region["stop"]),
            source="labchart_comments",
        )
        defs.append(seg)
    logger.info(
        "Resolved %d segment(s) from LabChart comments.", len(defs),
    )
    return defs


def nova_point_marker_events(
    session: SessionSignals,
    config: SegmentSourceConfig,
) -> list[tuple[float, str]]:
    """Return finite NOVA point events in their supplied order."""
    from nova_services.io_service import TIME_COL, _parse_region_marker

    markers_df = session.markers_df
    if markers_df is None or markers_df.empty:
        logger.warning("No markers available for point marker extraction.")
        return []

    # Filter to point markers (those that are NOT region start/end pairs)
    labels = markers_df["Label"].astype(str)
    is_region = labels.map(_parse_region_marker).notna()
    point_df = markers_df[~is_region].copy()

    if point_df.empty:
        logger.warning("No point markers found in markers_df.")
        return []

    # Filter by source tag if available
    if "_source_tag" in point_df.columns and config.reference_source_tag:
        ref_tag = config.reference_source_tag
        # Finapres data and its marker CSVs use distinct source tags on
        # the same device clock. Prefer an exact stream when present.
        tags = point_df["_source_tag"]
        selected = tags == ref_tag
        if not selected.any() and ref_tag in {"basic", "advanced", "at"}:
            selected = tags.isin({"markers", "region_markers"})
        if not selected.any():
            from nova_services.io_service import _FORMAT_SOURCE_TAGS
            selected = tags.map(_FORMAT_SOURCE_TAGS).eq(ref_tag)
        if not selected.any():
            raise ValueError(f"No point markers from reference source {ref_tag!r}.")
        point_df = point_df[selected]

    times = point_df[TIME_COL].to_numpy(dtype=float)
    point_labels = point_df["Label"].astype(str).to_numpy()

    # Filter out rows with non-finite timestamps
    valid_mask = np.isfinite(times)
    if not np.all(valid_mask):
        n_bad = int(np.sum(~valid_mask))
        logger.warning(
            "Skipping %d point marker(s) with non-finite timestamps.", n_bad,
        )
        times = times[valid_mask]
        point_labels = point_labels[valid_mask]

    if len(times) == 0:
        logger.warning("No point markers with valid timestamps.")
        return []

    return [(float(t), str(label)) for t, label in zip(times, point_labels)]


def _resolve_nova_point_markers(
    session: SessionSignals,
    config: SegmentSourceConfig,
) -> list[SegmentDef]:
    """Extract segments from NOVA point markers."""
    events = nova_point_marker_events(session, config)
    if not events:
        return []
    defs: list[SegmentDef] = []

    if config.marker_pair_pattern == "consecutive":
        from nova_services.segments import canonical_block_label

        point_end_labels = config.metadata.get("point_end_labels")
        # Portable point-marker presets verify the label of the local end event.
        # If a marker is missing, the next condition starts its own pair.
        if isinstance(point_end_labels, dict):
            events.sort(key=lambda event: event[0])
            index = 0
            while index + 1 < len(events):
                start, label = events[index]
                stop, end_label = events[index + 1]
                if (stop > start and point_end_labels.get(canonical_block_label(label))
                        == canonical_block_label(end_label)):
                    defs.append(SegmentDef.create(label, start, stop, source="nova_point_markers"))
                    index += 2
                else:
                    index += 1
            return defs

        # Pair consecutive markers: odd = start, even = stop
        for i in range(0, len(events) - 1, 2):
            start, name = events[i]
            stop, _ = events[i + 1]
            if stop <= start:
                logger.warning(
                    "Consecutive marker pair [%d, %d] has stop <= start "
                    "(%.3f, %.3f); skipping.",
                    i, i + 1, start, stop,
                )
                continue
            defs.append(SegmentDef.create(
                name=name,
                start_sec=start,
                stop_sec=stop,
                source="nova_point_markers",
            ))
    else:
        # Duration-based: each marker starts a segment of fixed duration
        duration = config.point_marker_duration_sec
        if duration <= 0.0:
            raise ValueError(
                "point_marker_duration_sec must be > 0 for duration-based "
                f"point marker extraction, got {duration}"
            )
        for start, name in events:
            stop = offset_time_seconds(start, duration)
            defs.append(SegmentDef.create(
                name=name,
                start_sec=start,
                stop_sec=stop,
                source="nova_point_markers",
            ))

    logger.info(
        "Resolved %d segment(s) from NOVA point markers "
        "(pattern=%s).", len(defs), config.marker_pair_pattern,
    )
    return defs


def _resolve_json(
    json_data: list[dict[str, Any]] | None,
    session: SessionSignals,
) -> list[SegmentDef]:
    """Delegate to existing JSON import pipeline."""
    if json_data is None:
        raise ValueError(
            "json_data must be provided for source_type='json'"
        )
    from nova_services.segments import CURRENT_SENTINEL, import_json_segments

    try:
        store, _diag = import_json_segments(json_data)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"JSON segment import failed: {exc}") from exc
    # Return segments for the current session or the sentinel key
    session_key = session.session_key
    if session_key in store:
        return store[session_key]
    if CURRENT_SENTINEL in store:
        return store[CURRENT_SENTINEL]
    if store:
        raise ValueError(f"No segment definitions match recording {session_key!r}. Check the JSON session IDs.")
    return []


def load_schedule_source(path: str) -> tuple[SegmentSourceConfig, list[SegmentDef]]:
    """Keep protocol windows and their clock corrections from the same file."""
    from nova_services.segment_schedule import load_segment_schedule

    schedule = load_segment_schedule(path)
    if not schedule.segments:
        raise ValueError("The schedule contains no segments.")
    if schedule.source_delays.get(schedule.reference_source, 0.0):
        raise ValueError("The schedule reference source must have a delay of zero seconds.")
    config = SegmentSourceConfig(
        source_type="schedule", schedule_name=path,
        reference_source_tag=schedule.reference_source,
        source_delays=schedule.source_delays,
    )
    return config, schedule.segments


def _resolve_schedule(config: SegmentSourceConfig) -> list[SegmentDef]:
    """Load a SegmentSchedule and return its segments."""
    if not config.schedule_name:
        raise ValueError(
            "schedule_name must be set for source_type='schedule'"
        )
    loaded, segments = load_schedule_source(config.schedule_name)
    if any(delay and tag not in config.source_delays for tag, delay in loaded.source_delays.items()):
        raise ValueError("Schedule source delays are missing from the analysis settings. Reload the schedule.")
    return segments


# ------------------------------------------------------------------
# shift_segment_for_source — per-signal delay adjustment
# ------------------------------------------------------------------


def shift_segment_for_source(
    seg_def: SegmentDef,
    source_tag: str,
    source_delays: Mapping[str, float],
) -> SegmentDef | None:
    """Shift a segment definition for a specific source's local time.

    Parameters
    ----------
    seg_def : SegmentDef
        The reference segment definition.
    source_tag : str
        Source tag of the signal being analysed.
    source_delays : dict[str, float]
        Per-source delays in seconds (positive = later start).

    Returns
    -------
    SegmentDef | None
        Shifted definition, or ``None`` if the segment falls entirely
        before the source's recording start.
    """
    delay = source_delay_seconds(source_delays.get(source_tag, 0.0))
    if delay == 0.0:
        return seg_def

    shifted_start = offset_time_seconds(seg_def.start_sec, -delay)
    shifted_stop = offset_time_seconds(seg_def.stop_sec, -delay)

    if shifted_stop <= 0.0:
        logger.warning(
            "Segment '%s' [%.1f, %.1f) falls entirely before source "
            "'%s' recording start (delay=%.3fs); skipping.",
            seg_def.name, seg_def.start_sec, seg_def.stop_sec,
            source_tag, delay,
        )
        return None

    clamped_start = max(0.0, shifted_start)
    if clamped_start != shifted_start:
        original_dur = seg_def.duration_sec
        effective_dur = shifted_stop - clamped_start
        logger.info(
            "Segment '%s' start clamped from %.3f to 0.0 for source '%s' "
            "(delay=%.3fs). Effective duration reduced from %.1fs to %.1fs.",
            seg_def.name, shifted_start, source_tag, delay,
            original_dur, effective_dur,
        )
    return SegmentDef.create(
        name=seg_def.name,
        start_sec=clamped_start,
        stop_sec=shifted_stop,
        source=seg_def.source,
        tags=seg_def.tags,
    )


# ------------------------------------------------------------------
# Bulk shift helper
# ------------------------------------------------------------------


def shift_segments_for_source(
    segment_defs: list[SegmentDef],
    source_tag: str,
    source_delays: dict[str, float],
) -> list[SegmentDef]:
    """Return windows eligible for metrics on the specified source's clock.

    Returns
    -------
    list[SegmentDef]
        Shifted segment definitions (may be shorter than input).
    """
    if not source_delays:
        return list(segment_defs)
    delay = source_delays.get(source_tag, 0.0)
    if delay == 0.0:
        return list(segment_defs)

    result: list[SegmentDef] = []
    for seg in segment_defs:
        shifted = shift_segment_for_source(seg, source_tag, source_delays)
        if shifted is None:
            continue
        try:
            shifted.validate()
        except ValueError:
            # A clamped window can be shorter than the minimum analysis duration.
            continue
        result.append(shifted)
    return result
