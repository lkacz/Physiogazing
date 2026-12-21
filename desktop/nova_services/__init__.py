"""
nova_services - Core service layer for Physiogazing.

Signal model, I/O, detection, interpolation, segments, export, caching, scanning.
"""

from nova_services.app_metadata import APP_VERSION

__version__ = APP_VERSION
__author__ = "NOVA Research Team"

from nova_services.signal_model import SignalSeries, SessionSignals
from nova_services.io_service import (
    load_session_files,
    build_session_signals,
    extract_session_identity,
)
from nova_services.detection import (
    DEFAULT_DETECTION_SETTINGS,
    FALLBACK_SETTINGS,
    MAD_CONSISTENCY_CONSTANT,
    SignalSeriesDetectionResult,
    detect_signal_series,
    compute_detection_mask,
    compute_detection_envelope,
    compute_artifact_burden,
    compute_correction_display_masks,
    detect_mad,
    detect_zscore,
    detect_boxplot,
    detect_hampel,
    detect_local_trend,
    detect_nk2_sd,
    detect_nk2_rr_fix,
    convert_window_unit,
    apply_prefilter,
)
from nova_services.interpolation import (
    interpolate_signal,
    interpolate_linear,
    interpolate_pchip,
    interpolate_cubic,
    interpolate_monotone_cubic,
    interpolate_quadratic,
    compute_run_break_after_mask,
    identify_eligible_gaps,
)
from nova_services.segments import (
    SegmentDef,
    SegmentConfig,
    HeterogeneousSegmentResult,
    compute_segment_masks,
    compute_heterogeneous_segment_results,
    segment_def_to_dict,
    segment_def_from_dict,
    segment_store_to_json,
    segment_store_from_json,
    segment_defs_to_session_keyed_text,
    import_json_segments,
    expand_bins,
    CURRENT_SENTINEL,
)
from nova_services.export_service import (
    build_wide_format_row,
    build_wide_format_row_with_raw,
    build_session_export_payload,
    build_session_export_payload_for_signal_collection,
    wide_row_to_dataframe,
    wide_rows_to_dataframe,
    export_csv,
    export_csv_with_headers,
    export_long_csv,
    export_xlsx,
    export_sav,
    export_html,
    export_markdown,
    build_export_manifest,
    build_enhanced_export_manifest,
    write_export_manifest,
    write_blocked_export_artifacts,
    build_export_validation_report,
)
from nova_services.cache_service import (
    SESSION_PAYLOAD_CACHE_SCHEMA_VERSION,
    NATIVE_SIGNAL_MODEL_SCHEMA_VERSION,
    get_cache_dir,
    cache_session,
    load_cached_session,
    invalidate_cache,
    is_cache_valid,
)
from nova_services.scan_service import (
    StudyManifest,
    SessionFiles,
    scan_study_directory,
    compute_file_hash,
    build_study_preprocess_plan,
)

__all__ = [
    # signal_model
    "SignalSeries",
    "SessionSignals",
    # io_service
    "load_session_files",
    "build_session_signals",
    "extract_session_identity",
    # detection
    "DEFAULT_DETECTION_SETTINGS",
    "FALLBACK_SETTINGS",
    "MAD_CONSISTENCY_CONSTANT",
    "SignalSeriesDetectionResult",
    "detect_signal_series",
    "compute_detection_mask",
    "compute_detection_envelope",
    "compute_artifact_burden",
    "compute_correction_display_masks",
    "detect_mad",
    "detect_zscore",
    "detect_boxplot",
    "detect_hampel",
    "detect_local_trend",
    "detect_nk2_sd",
    "detect_nk2_rr_fix",
    "convert_window_unit",
    "apply_prefilter",
    # interpolation
    "interpolate_signal",
    "interpolate_linear",
    "interpolate_pchip",
    "interpolate_cubic",
    "interpolate_monotone_cubic",
    "interpolate_quadratic",
    "compute_run_break_after_mask",
    "identify_eligible_gaps",
    # segments
    "SegmentDef",
    "SegmentConfig",
    "HeterogeneousSegmentResult",
    "compute_segment_masks",
    "compute_heterogeneous_segment_results",
    "segment_def_to_dict",
    "segment_def_from_dict",
    "segment_store_to_json",
    "segment_store_from_json",
    "segment_defs_to_session_keyed_text",
    "import_json_segments",
    "expand_bins",
    "CURRENT_SENTINEL",
    # export
    "build_wide_format_row",
    "build_wide_format_row_with_raw",
    "build_session_export_payload",
    "build_session_export_payload_for_signal_collection",
    "export_csv",
    "export_csv_with_headers",
    "export_long_csv",
    "export_xlsx",
    "export_sav",
    "export_html",
    "export_markdown",
    "build_export_manifest",
    "build_enhanced_export_manifest",
    "write_export_manifest",
    "write_blocked_export_artifacts",
    "build_export_validation_report",
    # cache
    "SESSION_PAYLOAD_CACHE_SCHEMA_VERSION",
    "NATIVE_SIGNAL_MODEL_SCHEMA_VERSION",
    "get_cache_dir",
    "cache_session",
    "load_cached_session",
    "invalidate_cache",
    "is_cache_valid",
    # scan
    "StudyManifest",
    "SessionFiles",
    "scan_study_directory",
    "compute_file_hash",
    "build_study_preprocess_plan",
]
