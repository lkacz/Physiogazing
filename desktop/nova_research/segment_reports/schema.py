"""
Export schema version, float formatting rules, and column validation.

Per-metric decimal precision follows the specification:

    | Category                 | Decimals |
    |--------------------------|----------|
    | Central tendency         | 3        |
    | Dispersion (SD, ARV)     | 3        |
    | Coefficient of variation | 2        |
    | Percentages              | 2        |
    | PRV time-domain          | 3        |
    | PRV/BPV frequency-domain | 4        |
    | Bootstrap CI             | 4        |
    | Integer counts           | 0 (int)  |
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Current schema version.  Version 3.0.0 introduces the collision-resistant
# ``nova-row-v2`` row/group identity contract and complete logical-artifact
# hash metadata.  Existing append-oriented 2.x files must be exported to a new
# target (or explicitly migrated) because silently mixing the identities can
# duplicate measurements.
SCHEMA_VERSION = "3.0.0"

# ------------------------------------------------------------------
# Per-metric decimal precision
# ------------------------------------------------------------------

# Maps metric suffix → number of decimal places.
# Keys ending with patterns match the export column suffix.
FLOAT_PRECISION_MAP: dict[str, int] = {
    # Central tendency
    "_mean": 3,
    "_median": 3,
    "_min": 3,
    "_max": 3,
    # Dispersion
    "_sd": 3,
    "_arv": 3,
    # CV
    "_cv": 2,
    # Percentages
    "_pct_valid": 2,
    "_pct_excluded": 2,
    "_pct_missing": 2,
    "_pct_missing_anchor": 2,
    "_pct_interpolated": 2,
    "pct_valid": 2,
    "pct_excluded": 2,
    "pct_missing_anchor": 2,
    # Counts (integer)
    "_n_valid": 0,
    "_n_total": 0,
    "_n_missing": 0,
    "_n_interpolated": 0,
    "_n_excluded": 0,
    "_n_qc_excluded": 0,
    "_n_missing_anchor": 0,
    "_n_rows_missing_any": 0,
    "_n_rows_complete_case": 0,
    "_arv_n_pairs": 0,
    "_poincare_n_pairs": 0,
    "_n_successive_pairs": 0,
    "_pNN_denominator_n": 0,
    "_entropy_min_intervals": 0,
    "_entropy_dimension": 0,
    "_DFA_alpha1_min_intervals": 0,
    "_DFA_alpha2_min_intervals": 0,
    "_nonlinear_sequence_n_valid": 0,
    "_nonlinear_sequence_n_runs": 0,
    "n_total": 0,
    "n_valid": 0,
    "n_excluded": 0,
    "n_qc_excluded": 0,
    # Retained QC count columns may be bare or namespaced per signal/segment;
    # format_float applies these exact names after prefix stripping.
    "n_qc_no_beat": 0,
    "n_qc_physio_range": 0,
    "n_qc_rhythm": 0,
    "n_missing_anchor": 0,
    "n_rows_missing_any": 0,
    "n_rows_complete_case": 0,
    "n_user_excluded": 0,
    # PRV time-domain (keys after _strip_prefix: SDNN_ms, RMSSD_ms, etc.)
    "_SDNN_ms": 3,
    "_RMSSD_ms": 3,
    "_pNN50_pct": 3,
    "_pNN20_pct": 3,
    "_MeanRR_ms": 3,
    "_MeanHR_bpm": 3,
    "_ReciprocalMeanRR_bpm": 3,
    "_MeanInstantaneousRate_bpm": 3,
    "_pair_max_gap_sec": 3,
    # PRV nonlinear (keys after _strip_prefix: SD1_ms, SD2_ms, etc.)
    "_SD1_ms": 3,
    "_SD2_ms": 3,
    "_SD1_SD2_ratio": 4,
    "_ApEn": 4,
    "_SampEn": 4,
    "_DFA_alpha1": 4,
    "_DFA_alpha2": 4,
    # PRV frequency-domain (keys after _strip_prefix: VLF_ms2, LF_ms2, etc.)
    "_VLF_ms2": 4,
    "_LF_ms2": 4,
    "_HF_ms2": 4,
    "_total_power_ms2": 4,
    "_LF_HF_ratio": 4,
    "_LF_nu": 4,
    "_HF_nu": 4,
    # BPV frequency-domain (keys after _strip_prefix: VLF_mmHg2, LF_mmHg2, etc.)
    "_VLF_mmHg2": 4,
    "_LF_mmHg2": 4,
    "_HF_mmHg2": 4,
    "_total_mmHg2": 4,
    "_LF_HF": 4,
    "_LF_nu_pct": 4,
    "_HF_nu_pct": 4,
    # Bootstrap CI
    "_ci_lower": 4,
    "_ci_upper": 4,
    "_se_bootstrap": 4,
    "_mean_ci_lower": 4,
    "_mean_ci_upper": 4,
    "_mean_se_bootstrap": 4,
    # Segment time fields
    "start_sec": 3,
    "stop_sec": 3,
    "duration_sec": 3,
    "segment_start_sec": 3,
    "segment_stop_sec": 3,
    "segment_duration_sec": 3,
}


def _resolve_precision(column_name: str) -> int | None:
    """Find the decimal precision for a column name.

    Returns ``None`` if no specific precision is configured (use default).

    Wide-format columns have a segment label appended after the metric
    suffix (e.g. ``sbp_mean_baseline_300s``).  The resolver strips the
    trailing ``_<label>`` portion before matching so that ``_mean``,
    ``_n_total``, etc. are found correctly.
    """
    # Exact match first
    if column_name in FLOAT_PRECISION_MAP:
        return FLOAT_PRECISION_MAP[column_name]

    # Suffix match (longest suffix first for specificity)
    best: tuple[int, int | None] = (0, None)  # (suffix_length, precision)
    for suffix, prec in FLOAT_PRECISION_MAP.items():
        if column_name.endswith(suffix) and len(suffix) > best[0]:
            best = (len(suffix), prec)
    if best[1] is not None:
        return best[1]

    # Wide-format: metric suffix is embedded before the segment label.
    # Check if any known key appears as a substring followed by _<label>.
    # e.g. "sbp_mean_baseline_300s" contains "_mean_" as a substring,
    #       "n_total_baseline_300s" starts with "n_total_".
    for key, prec in FLOAT_PRECISION_MAP.items():
        if key.startswith("_"):
            # Underscore-prefixed: look for key+"_" anywhere in column
            marker = key + "_"
            if marker in column_name and len(key) > best[0]:
                best = (len(key), prec)
        else:
            # No leading underscore: check if column starts with key+"_"
            marker = key + "_"
            if column_name.startswith(marker) and len(key) > best[0]:
                best = (len(key), prec)

    return best[1]


def format_float(
    value: Any,
    column_name: str | None = None,
    decimals: int = 3,
    float_precision: int | None = None,
) -> Any:
    """Format a numeric value for CSV export.

    Rules::

        if value is None  → None (empty cell)
        if value is NaN   → "" (empty string)
        otherwise         → round(value, decimals)

    Parameters
    ----------
    value : Any
        The value to format.
    column_name : str | None
        If provided, per-metric precision overrides *decimals*.
    decimals : int
        Default decimal places.
    float_precision : int | None
        Study-wide override.  When set, all floats use this precision,
        overriding per-metric defaults.
    """
    if value is None:
        return None

    # Boolean eligibility/provenance fields must remain booleans. Converting
    # them through float would silently turn scientific state into 1.0/0.0.
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, str):
        return value

    try:
        fval = float(value)
    except (TypeError, ValueError):
        return value

    if not math.isfinite(fval):
        return ""

    # Determine precision
    if float_precision is not None:
        prec = float_precision
    elif column_name is not None:
        resolved = _resolve_precision(column_name)
        prec = resolved if resolved is not None else decimals
    else:
        prec = decimals

    # Integer columns
    if prec == 0:
        return int(round(fval))

    return round(fval, prec)
