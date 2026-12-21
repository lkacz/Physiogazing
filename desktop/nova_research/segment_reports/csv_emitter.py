"""
CSV emitter — segment label generation, column naming, wide/long row builders.

Owns the deterministic mapping from SegmentDef → export label and the
per-signal column naming conventions used in both wide and long CSV formats.
"""

from __future__ import annotations

import re
from typing import Any

from nova_research.segmenting.contracts import SegmentDef, SegmentResult, ColumnStats
from nova_research.segment_reports.schema import format_float, SCHEMA_VERSION


# ------------------------------------------------------------------
# Duration token
# ------------------------------------------------------------------

def build_duration_token(duration_sec: float) -> str:
    """Convert a duration in seconds to a label token.

    Examples::

        300.0  → "300s"
        120.0  → "120s"
        100.4  → "100p4s"
        60.5   → "60p5s"

    Integer durations use just the number.  Fractional durations replace
    the decimal point with ``p`` and strip trailing zeros.
    """
    if duration_sec == int(duration_sec):
        return f"{int(duration_sec)}s"
    # Format with enough precision, strip trailing zeros
    text = f"{duration_sec:.6f}".rstrip("0").rstrip(".")
    text = text.replace(".", "p")
    return f"{text}s"


# ------------------------------------------------------------------
# Segment label generation
# ------------------------------------------------------------------


def build_segment_labels(
    segment_defs: list[SegmentDef],
) -> dict[str, str]:
    """Build deterministic export labels for a list of segment definitions.

    Returns a mapping from ``segment_def.id`` → ``export_label``.

    Label rules:
        - Standard: ``baseline_300s``
        - Siblings (same base + duration): ``baseline_100s_1``, ``_2``, ``_3``
        - Bin-expanded: ``baseline_60s_bin_1of6``
    """
    labels: dict[str, str] = {}

    # Group segments by base name for sibling detection
    by_base: dict[str, list[SegmentDef]] = {}
    for seg in segment_defs:
        # Check if this is a bin-expanded name
        base_name = _extract_base_name(seg.name)
        by_base.setdefault(base_name, []).append(seg)

    # Build labels
    for base_name, group in by_base.items():
        # Sub-group by duration for sibling numbering
        by_duration: dict[str, list[SegmentDef]] = {}
        for seg in group:
            dtok = build_duration_token(seg.duration_sec)
            by_duration.setdefault(dtok, []).append(seg)

        for dtok, duration_group in by_duration.items():
            # Check for bin patterns within this group
            bin_groups = _classify_bin_group(duration_group)

            if bin_groups:
                # These are bin-expanded segments
                for bin_dur_str, bin_segs in bin_groups.items():
                    total = len(bin_segs)
                    # Sort by start time for deterministic ordering
                    bin_segs_sorted = sorted(bin_segs, key=lambda s: s.start_sec)
                    for idx, seg in enumerate(bin_segs_sorted, 1):
                        bin_dtok = build_duration_token(seg.duration_sec)
                        if total > 1:
                            label = f"{base_name}_{bin_dtok}_bin_{idx}of{total}"
                        else:
                            label = f"{base_name}_{bin_dtok}"
                        labels[seg.id] = label
            elif len(duration_group) > 1:
                # Multiple siblings with same base + duration
                sorted_group = sorted(duration_group, key=lambda s: s.start_sec)
                for idx, seg in enumerate(sorted_group, 1):
                    labels[seg.id] = f"{base_name}_{dtok}_{idx}"
            else:
                # Single segment
                seg = duration_group[0]
                labels[seg.id] = f"{base_name}_{dtok}"

    return labels


def _extract_base_name(name: str) -> str:
    """Extract the base segment name, stripping bin suffixes."""
    # Strip _bin<dur>_part<M> or _bin<dur>_part_<M> suffixes
    # dur can be integer or fractional like "60p5"
    m = re.match(r"^(.+?)_bin[\dp]+_part_?\d+$", name)
    if m:
        return m.group(1)
    # Strip _bin<digits> suffix (no part)
    m = re.match(r"^(.+?)_bin[\dp]+$", name)
    if m:
        return m.group(1)
    return name


def _classify_bin_group(
    segments: list[SegmentDef],
) -> dict[str, list[SegmentDef]]:
    """Classify segments into bin groups based on naming patterns.

    Returns a dict mapping bin-duration-string → list of segments,
    or empty dict if these are not bin-expanded segments.
    """
    bin_segs: dict[str, list[SegmentDef]] = {}
    has_bin_pattern = False

    for seg in segments:
        # Match _bin<dur>_part<M> or _bin<dur>_part_<M>
        # dur can be integer or fractional like "60p5"
        m = re.match(r"^.+?_bin([\dp]+)_part_?(\d+)$", seg.name)
        if m:
            has_bin_pattern = True
            bin_key = m.group(1)  # bin duration as string
            bin_segs.setdefault(bin_key, []).append(seg)

    return bin_segs if has_bin_pattern else {}


# ------------------------------------------------------------------
# Wide column name builder
# ------------------------------------------------------------------

# Sanitization regex (same as signal_identity)
_SANITISE_RE = re.compile(r"[^a-zA-Z0-9]+")


def sanitize_column_token(value: str) -> str:
    """Sanitize a string for use as a column name token.

    Lowercases, replaces non-alphanumeric with ``_``, strips edges.
    """
    return _SANITISE_RE.sub("_", value.strip().lower()).strip("_")


def build_wide_column_name(
    metric: str,
    label: str,
    alias: str | None = None,
) -> str:
    """Build a deterministic wide-format column name.

    Patterns::

        segment_start_sec_{label}
        {alias}_mean_{label}
        n_total_{label}
    """
    if alias:
        return f"{alias}_{metric}_{label}"
    return f"{metric}_{label}"


# ------------------------------------------------------------------
# Long CSV row emitter
# ------------------------------------------------------------------

# Column groups for long CSV (Section 11)
_LONG_SEGMENT_ID_COLS = [
    "segment_name",
    "start_sec",
    "stop_sec",
    "duration_sec",
]

_LONG_COUNT_COLS = [
    "n_total",
    "n_valid",
    "n_excluded",
    "n_missing_anchor",
    "n_user_excluded",
    "n_rows_missing_any",
    "n_rows_complete_case",
    "pct_valid",
    "pct_excluded",
    "pct_missing_anchor",
]

LONG_QC_COLS: list[str] = [
    "n_qc_no_beat",
    "n_qc_physio_range",
    "n_qc_rhythm",
]
_LONG_QC_COLS = LONG_QC_COLS

_LONG_SIGNAL_METRIC_SUFFIXES = [
    "_mean",
    "_sd",
    "_cv",
    "_arv",
    "_median",
    "_min",
    "_max",
    "_n_valid",
    "_pct_valid",
    "_pct_missing",
    "_pct_interpolated",
]

_LONG_METADATA_COLS = [
    "analysis_mode",
    "analysis_fingerprint",
    "interpretation_notes",
]


def build_long_csv_header(
    signal_prefixes: list[str],
    include_bpv: bool = False,
    include_prv: bool = False,
) -> list[str]:
    """Build the ordered column header for long CSV format.

    Parameters
    ----------
    signal_prefixes : list[str]
        Ordered list of signal name prefixes (aliases or raw sanitized).
    include_bpv : bool
        Whether BPV frequency columns should be included.
    include_prv : bool
        Whether PRV columns should be included.
    """
    cols: list[str] = []

    # 1. Segment identification
    cols.extend(_LONG_SEGMENT_ID_COLS)

    # 2. Count algebra
    cols.extend(_LONG_COUNT_COLS)

    # 3. Segment-scoped retained QC evidence counts.
    cols.extend(_LONG_QC_COLS)

    # 4. Per-signal statistics
    for prefix in signal_prefixes:
        for suffix in _LONG_SIGNAL_METRIC_SUFFIXES:
            cols.append(f"{prefix}{suffix}")

    # 5. BPV frequency (dynamic, per BP signal)
    # Actual keys from compute_bpv_frequency: {SIGNAL}_VLF_mmHg2, etc.
    if include_bpv:
        for prefix in signal_prefixes:
            lp = prefix.lower()
            if any(tag in lp for tag in ("sbp", "dbp", "map", "sys", "dia")):
                up = prefix.upper()
                for metric in [
                    f"{up}_VLF_mmHg2", f"{up}_LF_mmHg2", f"{up}_HF_mmHg2",
                    f"{up}_total_mmHg2", f"{up}_LF_HF",
                    f"{up}_LF_nu_pct", f"{up}_HF_nu_pct",
                    f"{up}_freq_duration_sec", f"{up}_freq_n_samples_resampled",
                    f"{up}_freq_eligible",
                ]:
                    cols.append(metric)
        cols.append("BPV_freq_method_note")

    # 6. PRV metrics
    # Actual keys from compute_prv_time_domain / compute_prv_frequency_domain
    if include_prv:
        # Time-domain
        for metric in [
            "PRV_SDNN_ms", "PRV_RMSSD_ms", "PRV_pNN50_pct", "PRV_pNN20_pct",
            "PRV_MeanRR_ms", "PRV_MeanHR_bpm", "PRV_ReciprocalMeanRR_bpm",
            "PRV_MeanInstantaneousRate_bpm", "PRV_MeanHR_estimator",
            "PRV_n_valid", "PRV_n_successive_pairs",
            "PRV_pNN_denominator_n", "PRV_pNN_denominator_convention",
            "PRV_pNN_threshold_convention", "PRV_method", "PRV_pair_max_gap_sec",
            "PRV_pair_max_gap_sec_source",
        ]:
            cols.append(metric)
        # Frequency-domain
        for metric in [
            "PRV_VLF_ms2", "PRV_LF_ms2", "PRV_HF_ms2",
            "PRV_total_power_ms2", "PRV_LF_HF_ratio",
            "PRV_LF_nu", "PRV_HF_nu",
            "PRV_freq_eligible", "PRV_freq_method",
            "PRV_freq_resample_method", "PRV_freq_method_note",
            "PRV_freq_band_note",
        ]:
            cols.append(metric)
        # Nonlinear metrics and their software eligibility/provenance fields.
        for metric in [
            "PRV_SD1_ms", "PRV_SD2_ms", "PRV_SD1_SD2_ratio",
            "PRV_ApEn", "PRV_SampEn", "PRV_DFA_alpha1", "PRV_DFA_alpha2",
            "PRV_nonlinear_n_valid", "PRV_nonlinear_input_eligible",
            "PRV_nonlinear_status", "PRV_poincare_n_pairs",
            "PRV_poincare_method", "PRV_entropy_input_eligible",
            "PRV_entropy_min_intervals", "PRV_entropy_dimension",
            "PRV_entropy_tolerance", "PRV_DFA_alpha1_min_intervals",
            "PRV_DFA_alpha2_min_intervals",
            "PRV_nonlinear_sequence_n_valid", "PRV_nonlinear_sequence_n_runs",
            "PRV_nonlinear_sequence_policy", "PRV_nonlinear_sequence_note",
            "PRV_ApEn_note", "PRV_SampEn_note", "PRV_DFA_note",
            "PRV_DFA_alpha1_note", "PRV_DFA_alpha2_note",
        ]:
            cols.append(metric)

    # 7. Analysis metadata
    cols.extend(_LONG_METADATA_COLS)

    return cols


def emit_long_csv_row(
    result: SegmentResult,
    signal_prefixes: list[str],
    float_precision: int | None = None,
) -> dict[str, Any]:
    """Emit a single long-CSV row dict from a SegmentResult.

    Parameters
    ----------
    result : SegmentResult
        Analysis results for one segment.
    signal_prefixes : list[str]
        Ordered signal name prefixes matching the header.
    float_precision : int | None
        Study-wide float precision override.
    """
    seg = result.segment_def
    row: dict[str, Any] = {}

    def fmt(val: Any, col: str) -> Any:
        return format_float(val, column_name=col, float_precision=float_precision)

    # Segment identification
    row["segment_name"] = seg.name
    row["start_sec"] = fmt(seg.start_sec, "start_sec")
    row["stop_sec"] = fmt(seg.stop_sec, "stop_sec")
    row["duration_sec"] = fmt(seg.duration_sec, "duration_sec")

    # Count algebra
    row["n_total"] = result.n_total
    row["n_valid"] = result.n_valid
    row["n_excluded"] = result.n_excluded
    row["n_missing_anchor"] = result.n_missing_anchor
    row["n_rows_missing_any"] = result.n_rows_missing_any
    row["n_rows_complete_case"] = result.n_rows_complete_case
    row["pct_valid"] = fmt(result.pct_valid, "pct_valid")
    row["pct_excluded"] = fmt(result.pct_excluded, "pct_excluded")
    row["pct_missing_anchor"] = fmt(result.pct_missing_anchor, "pct_missing_anchor")

    qc = result.qc_flags
    row["n_user_excluded"] = qc.n_user_excluded
    row["n_qc_no_beat"] = qc.n_qc_no_beat
    row["n_qc_physio_range"] = qc.n_qc_physio_range
    row["n_qc_rhythm"] = qc.n_qc_rhythm

    # Per-signal statistics
    for prefix in signal_prefixes:
        stats = result.per_signal_stats.get(prefix)
        if stats is None:
            for suffix in _LONG_SIGNAL_METRIC_SUFFIXES:
                row[f"{prefix}{suffix}"] = ""
            continue

        row[f"{prefix}_mean"] = fmt(stats.mean, f"{prefix}_mean")
        row[f"{prefix}_sd"] = fmt(stats.sd, f"{prefix}_sd")
        row[f"{prefix}_cv"] = fmt(stats.cv, f"{prefix}_cv")
        row[f"{prefix}_arv"] = fmt(stats.arv, f"{prefix}_arv")
        row[f"{prefix}_median"] = fmt(stats.median, f"{prefix}_median")
        row[f"{prefix}_min"] = fmt(stats.min_val, f"{prefix}_min")
        row[f"{prefix}_max"] = fmt(stats.max_val, f"{prefix}_max")
        row[f"{prefix}_n_valid"] = stats.n_valid
        row[f"{prefix}_pct_valid"] = fmt(stats.pct_valid, f"{prefix}_pct_valid")
        row[f"{prefix}_pct_missing"] = fmt(stats.pct_missing, f"{prefix}_pct_missing")
        row[f"{prefix}_pct_interpolated"] = fmt(
            stats.pct_interpolated, f"{prefix}_pct_interpolated"
        )

    # PRV metrics (if present)
    if result.prv_time:
        for k, v in result.prv_time.items():
            row[k] = fmt(v, k)
    if result.prv_freq:
        for k, v in result.prv_freq.items():
            row[k] = fmt(v, k)
    if result.prv_nonlinear:
        for k, v in result.prv_nonlinear.items():
            row[k] = fmt(v, k)

    # BPV frequency metrics (if present)
    if result.bpv_freq:
        for k, v in result.bpv_freq.items():
            row[k] = fmt(v, k)

    # Analysis metadata
    row["analysis_mode"] = result.analysis_mode
    row["analysis_fingerprint"] = result.analysis_fingerprint
    row["interpretation_notes"] = result.method_provenance.get("interpretation_notes", "")

    return row
