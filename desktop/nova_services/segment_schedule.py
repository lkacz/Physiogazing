"""
Segment schedule — a reference protocol applied across multi-source sessions.

A segment schedule defines a sequence of time regions (Rest, Tilt,
Handgrip, etc.) that describes the experimental protocol.  The same
schedule is applied to ALL signals in a session, regardless of source
device.  Per-source delays compensate for different recording start
times.

Workflow::

    # 1. Load or define the reference schedule
    schedule = load_segment_schedule("protocol.json")

    # 2. Set per-source delays (how much later each device started
    #    relative to the protocol clock)
    schedule.source_delays["adi_ecg"] = 2.5  # ADI started 2.5s after protocol t=0

    # 3. Resolve to SegmentDefs for each source
    #    (shifts boundaries by the source's delay)
    defs = resolve_schedule_for_source(schedule, "adi_ecg")
    #    "Rest" 30-90s in protocol → 27.5-87.5s in ADI's local time

    # 4. Or: apply alignment first (preferred)
    #    load_session_files(..., time_offsets=...) aligns all sources
    #    to a common clock, then the schedule applies directly with no
    #    per-source shifting needed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nova_research.segmenting.contracts import SegmentDef
from nova_services.segment_source import shift_segment_for_source, source_delay_seconds

logger = logging.getLogger(__name__)


@dataclass
class SegmentSchedule:
    """A reference experimental protocol with named time regions.

    Attributes
    ----------
    name : str
        Schedule name (e.g. ``"Tilt Test Protocol"``).
    segments : list[SegmentDef]
        Ordered list of segment definitions on the *protocol clock*.
    source_delays : dict[str, float]
        Per-source-tag delay in seconds.  Positive means the source
        started *later* than protocol t=0.  The segment boundaries
        for that source are shifted backward by the delay.
    reference_source : str
        The source tag whose clock matches the protocol clock
        (delay = 0).  Segment boundaries in the JSON are on this
        source's timeline.
    metadata : dict
        Protocol metadata (author, version, notes, etc.).
    """

    name: str = ""
    segments: list[SegmentDef] = field(default_factory=list)
    source_delays: dict[str, float] = field(default_factory=dict)
    reference_source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.source_delays = {
            str(key): source_delay_seconds(value) for key, value in self.source_delays.items()
        }

    @property
    def n_segments(self) -> int:
        return len(self.segments)

    @property
    def total_duration_sec(self) -> float:
        if not self.segments:
            return 0.0
        return max(s.stop_sec for s in self.segments) - min(s.start_sec for s in self.segments)

    def get_delay(self, source_tag: str) -> float:
        """Return the delay for a source (0.0 if not set)."""
        return self.source_delays.get(source_tag, 0.0)

    def set_delay(self, source_tag: str, delay_sec: float) -> None:
        """Set or update the delay for a source."""
        self.source_delays[source_tag] = source_delay_seconds(delay_sec)
        logger.info(
            "Schedule '%s': source '%s' delay set to %.3fs",
            self.name, source_tag, self.source_delays[source_tag],
        )


def resolve_segments_for_source(
    schedule: SegmentSchedule,
    source_tag: str,
) -> list[SegmentDef]:
    """Resolve segment boundaries for a specific source's local time.

    Shifts each segment's start/stop by ``-delay`` so the protocol
    boundaries map to the source's local clock.

    Parameters
    ----------
    schedule : SegmentSchedule
        The reference schedule.
    source_tag : str
        Source tag to resolve for.

    Returns
    -------
    list[SegmentDef]
        Segment definitions in the source's local time.
    """
    delay = schedule.get_delay(source_tag)
    if delay == 0.0:
        return list(schedule.segments)

    resolved: list[SegmentDef] = []
    for seg in schedule.segments:
        shifted = shift_segment_for_source(seg, source_tag, schedule.source_delays)
        if shifted is None:
            continue
        resolved.append(SegmentDef.create(
            name=seg.name,
            start_sec=shifted.start_sec,
            stop_sec=shifted.stop_sec,
            source=f"schedule:{schedule.name}",
            tags=seg.tags,
        ))
    return resolved


def resolve_segments_aligned(
    schedule: SegmentSchedule,
) -> list[SegmentDef]:
    """Return schedule segments as-is (for use after time alignment).

    When all sources have been aligned to a common clock via
    ``load_session_files(time_offsets=...)``, the segment boundaries
    apply directly without per-source shifting.
    """
    return list(schedule.segments)


# ------------------------------------------------------------------
# JSON I/O
# ------------------------------------------------------------------

def load_segment_schedule(filepath: str | Path) -> SegmentSchedule:
    """Load a segment schedule from a JSON file.

    Expected format::

        {
            "name": "Tilt Test Protocol",
            "reference_source": "basic",
            "segments": [
                {"name": "Baseline",  "start_sec": 0,   "stop_sec": 300},
                {"name": "Tilt",      "start_sec": 300, "stop_sec": 900},
                {"name": "Recovery",  "start_sec": 900, "stop_sec": 1200}
            ],
            "source_delays": {
                "adi_ecg": 2.5,
                "adi_accel": 2.5
            },
            "metadata": {
                "author": "Lab Protocol v3",
                "notes": "5-min baseline, 10-min tilt, 5-min recovery"
            }
        }
    """
    filepath = Path(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments: list[SegmentDef] = []
    for idx, sd in enumerate(data.get("segments", [])):
        start_sec = float(sd["start_sec"])
        stop_sec = float(sd["stop_sec"])
        name = sd["name"]
        if stop_sec <= start_sec:
            raise ValueError(
                f"Segment '{name}' (index {idx}) has stop_sec ({stop_sec}) "
                f"<= start_sec ({start_sec}).  All segments must have "
                f"stop_sec > start_sec."
            )
        if start_sec < 0:
            raise ValueError(
                f"Segment '{name}' (index {idx}) has negative start_sec "
                f"({start_sec})."
            )
        seg = SegmentDef.create(
            name=name,
            start_sec=start_sec,
            stop_sec=stop_sec,
            source="schedule_import",
            tags=tuple(sd.get("tags", ())),
        )
        seg.validate()
        segments.append(seg)

    schedule = SegmentSchedule(
        name=data.get("name", filepath.stem),
        segments=segments,
        source_delays=data.get("source_delays", {}),
        reference_source=data.get("reference_source", ""),
        metadata=data.get("metadata", {}),
    )

    logger.info(
        "Loaded segment schedule '%s' from %s: %d segments, %.0fs total",
        schedule.name, filepath.name, schedule.n_segments,
        schedule.total_duration_sec,
    )
    return schedule


def save_segment_schedule(
    schedule: SegmentSchedule,
    filepath: str | Path,
) -> None:
    """Save a segment schedule to a JSON file."""
    data = {
        "name": schedule.name,
        "reference_source": schedule.reference_source,
        "segments": [
            {
                "name": seg.name,
                "start_sec": seg.start_sec,
                "stop_sec": seg.stop_sec,
                **({"tags": list(seg.tags)} if seg.tags else {}),
            }
            for seg in schedule.segments
        ],
        "source_delays": dict(schedule.source_delays),
        "metadata": dict(schedule.metadata),
    }
    filepath = Path(filepath)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Saved segment schedule '%s' to %s", schedule.name, filepath.name)


def schedule_to_dict(schedule: SegmentSchedule) -> dict[str, Any]:
    """Serialize a schedule for study JSON embedding."""
    return {
        "name": schedule.name,
        "reference_source": schedule.reference_source,
        "segments": [seg.to_dict() for seg in schedule.segments],
        "source_delays": dict(schedule.source_delays),
        "metadata": dict(schedule.metadata),
    }


def schedule_from_dict(d: dict[str, Any]) -> SegmentSchedule:
    """Deserialize a schedule from study JSON."""
    segments = [
        SegmentDef.from_dict(sd) for sd in d.get("segments", [])
    ]
    return SegmentSchedule(
        name=d.get("name", ""),
        segments=segments,
        source_delays=d.get("source_delays", {}),
        reference_source=d.get("reference_source", ""),
        metadata=d.get("metadata", {}),
    )
