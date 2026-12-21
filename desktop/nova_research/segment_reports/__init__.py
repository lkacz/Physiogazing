"""
nova_research.segment_reports — Export schema, CSV emitters, report formatters,
methods paragraph generator, and processing provenance records.

Owns segment label generation, column naming conventions, per-metric
decimal precision, wide/long row emitters, schema validation,
provenance-aware draft methods text and reproducibility metadata.
"""

from nova_research.segment_reports.schema import (
    SCHEMA_VERSION,
    FLOAT_PRECISION_MAP,
    format_float,
)
from nova_research.segment_reports.csv_emitter import (
    build_segment_labels,
    build_duration_token,
    build_wide_column_name,
    emit_long_csv_row,
    build_long_csv_header,
)
from nova_research.segment_reports.html_emitter import format_html_report
from nova_research.segment_reports.markdown_emitter import (
    generate_segment_report,
    format_markdown_report,
)
from nova_research.segment_reports.methods_emitter import (
    generate_methods_paragraph,
    generate_references_list,
)
from nova_research.segment_reports.provenance import (
    ProvenanceStep,
    ProvenanceRecord,
    build_provenance_record,
    format_verification_warnings,
    format_provenance_json,
    format_provenance_text,
    verify_methods_against_provenance,
)

__all__ = [
    "SCHEMA_VERSION",
    "FLOAT_PRECISION_MAP",
    "format_float",
    "build_segment_labels",
    "build_duration_token",
    "build_wide_column_name",
    "emit_long_csv_row",
    "build_long_csv_header",
    "format_html_report",
    "generate_segment_report",
    "format_markdown_report",
    "generate_methods_paragraph",
    "generate_references_list",
    "ProvenanceStep",
    "ProvenanceRecord",
    "build_provenance_record",
    "format_verification_warnings",
    "format_provenance_json",
    "format_provenance_text",
    "verify_methods_against_provenance",
]
