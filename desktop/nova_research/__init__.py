"""
nova_research — Research algorithms for NOVA Outliers Remover.

QC pipeline, segment statistics, signal identity, config, parsers,
segment contracts, segment reports, and study-mode column ordering
for Finapres beat-to-beat hemodynamic data.
"""

__version__ = "0.1.0"
__author__ = "NOVA Research Team"

# Register all signal source profiles before any module uses the registry.
import nova_research.sources  # noqa: F401

from nova_research.config import QCConfig
from nova_research.signal_identity import (
    SIGNAL_ALIAS_MAP,
    PROTECTED_ALIASES,
    build_signal_id,
    format_display_name,
    resolve_alias,
    get_source_priority,
)
from nova_research.parsers import (
    detect_file_type,
    parse_csv,
)
from nova_research.qc_pipeline import run_qc_pipeline
from nova_research.segment_stats import (
    compute_bp_variability,
    compute_arv,
    compute_bpv_frequency,
    compute_prv_time_domain,
    compute_prv_frequency_domain,
    compute_prv_poincare,
    compute_prv_nonlinear,
    filter_prv_ibi_values,
    check_stationarity,
    find_longest_contiguous_run,
    compute_block_bootstrap_ci,
)
from nova_research.segment_reports import (
    generate_segment_report,
    format_html_report,
    format_markdown_report,
)

# New domain contracts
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
from nova_research.segment_reports.schema import (
    SCHEMA_VERSION,
    format_float,
)
from nova_research.segment_reports.csv_emitter import (
    build_segment_labels,
    build_duration_token,
    emit_long_csv_row,
    build_long_csv_header,
)
from nova_research.study_mode import (
    PARTICIPANT_COLUMNS,
    CONTEXT_COLUMNS,
    build_row_key_unique,
    order_study_columns,
    compute_analysis_fingerprint,
    strip_lineage_columns,
)

__all__ = [
    "QCConfig",
    "SIGNAL_ALIAS_MAP",
    "PROTECTED_ALIASES",
    "build_signal_id",
    "format_display_name",
    "resolve_alias",
    "get_source_priority",
    "detect_file_type",
    "parse_csv",
    "run_qc_pipeline",
    "compute_bp_variability",
    "compute_arv",
    "compute_bpv_frequency",
    "compute_prv_time_domain",
    "compute_prv_frequency_domain",
    "compute_prv_poincare",
    "compute_prv_nonlinear",
    "filter_prv_ibi_values",
    "check_stationarity",
    "find_longest_contiguous_run",
    "compute_block_bootstrap_ci",
    "generate_segment_report",
    "format_html_report",
    "format_markdown_report",
    # segmenting contracts
    "SegmentDef",
    "SegmentConfig",
    "SegmentResult",
    "ColumnStats",
    "SegmentQCFlags",
    "segment_def_to_dict",
    "segment_def_from_dict",
    # segmenting parsing
    "parse_time_value",
    "parse_segment_text",
    "normalize_json_segment_rows",
    "normalize_bins",
    # segmenting validation
    "validate_segment_def",
    "validate_segment_boundaries",
    "detect_overlaps",
    # segment reports
    "SCHEMA_VERSION",
    "format_float",
    "build_segment_labels",
    "build_duration_token",
    "emit_long_csv_row",
    "build_long_csv_header",
    # study mode
    "PARTICIPANT_COLUMNS",
    "CONTEXT_COLUMNS",
    "build_row_key_unique",
    "order_study_columns",
    "compute_analysis_fingerprint",
    "strip_lineage_columns",
]
