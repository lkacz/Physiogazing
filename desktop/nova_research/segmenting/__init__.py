"""
nova_research.segmenting — Segment definition contracts, parsing, and validation.

Domain-layer module that owns immutable segment contracts (SegmentDef,
SegmentResult, SegmentConfig, ColumnStats, SegmentQCFlags), time-string
parsing, text/JSON normalization, and boundary validation.  Stateless —
no knowledge of UI or persistence.
"""

from nova_research.segmenting.contracts import (
    SegmentDef,
    SegmentConfig,
    SegmentResult,
    ColumnStats,
    SegmentQCFlags,
    segment_def_to_dict,
    segment_def_from_dict,
)
from nova_research.segmenting.parsing import (
    parse_time_value,
    parse_segment_text,
    normalize_json_segment_rows,
    normalize_bins,
)
from nova_research.segmenting.validation import (
    validate_segment_def,
    validate_segment_boundaries,
    detect_overlaps,
)

__all__ = [
    # contracts
    "SegmentDef",
    "SegmentConfig",
    "SegmentResult",
    "ColumnStats",
    "SegmentQCFlags",
    "segment_def_to_dict",
    "segment_def_from_dict",
    # parsing
    "parse_time_value",
    "parse_segment_text",
    "normalize_json_segment_rows",
    "normalize_bins",
    # validation
    "validate_segment_def",
    "validate_segment_boundaries",
    "detect_overlaps",
]
