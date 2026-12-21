"""
Interpolation engine — gap-aware interpolation for cleaned signals.

Supports linear, PCHIP, cubic, monotone-cubic, and quadratic methods.
Gaps are validated against both time and beat-count criteria before
interpolation is applied.
"""

from __future__ import annotations

import logging
from decimal import Decimal

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline, interp1d

from nova_research.signal_registry import get_all_sparse_source_tags
from nova_services.signal_model import SignalSeries, source_interval_indices
from nova_services.diagnostic_recorder import diag
from nova_services.provenance_payloads import (
    provenance_scope,
    transformed_signal_payload,
)

logger = logging.getLogger(__name__)

_SPARSE_SOURCE_TAGS: set[str] = get_all_sparse_source_tags()

INTERPOLATION_HARD_RUN_BREAK_GAP_FACTOR = 50.0
"""Gap factor used for sparse signals (e.g. AT/BRS).  Dense signals use 6.0."""


def reviewed_interpolation_mask(signal: SignalSeries) -> np.ndarray:
    """Return samples still represented by a fill after the active manual review."""
    if signal.interpolation_eligible_mask is None or signal.y_cleaned is None:
        return np.zeros(len(signal), dtype=bool)
    filled = signal.interpolation_eligible_mask & np.isfinite(signal.y_cleaned)
    review = signal.metadata.get("finapres_processing")
    if review is None:
        # Older detection results carry eligibility but no explicit fill/edit decisions.
        return filled & (~np.isfinite(signal.y_original) | (signal.y_cleaned != signal.y_original))
    # Finapres records successful fills explicitly, including a linear estimate
    # equal to the original. A later manual replacement or restore supersedes it.
    for index, decision in review.get("edits", {}).items():
        if decision != "fill":
            filled[int(index)] = False
    return filled


def fill_support(signal: SignalSeries) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each reviewed linear fill's index and both native anchor indices."""
    filled = reviewed_interpolation_mask(signal)
    positions = np.flatnonzero(filled)
    edges = np.flatnonzero(np.diff(filled, prepend=False, append=False))
    start, stop = edges[::2], edges[1::2]
    return positions, np.repeat(start - 1, stop - start), np.repeat(stop, stop - start)


def unsupported_fill_mask(signal: SignalSeries, blocked: np.ndarray, regions=None) -> np.ndarray:
    """Withdraw a reviewed fill if a later exclusion breaks its support."""
    invalid = np.zeros(len(signal), dtype=bool)
    if not signal.metadata.get("finapres_processing"):
        return invalid
    from nova_services.user_exclusions import normalise_user_exclusion_regions

    spans = normalise_user_exclusion_regions(regions)
    if not spans and not blocked.any():
        return invalid
    positions, left, right = fill_support(signal)
    if len(positions):
        counts = np.r_[0, blocked.cumsum()]
        lost = (
            (left < 0) | (right >= len(signal))
            | (counts[(right + 1).clip(max=len(signal))] != counts[left.clip(min=0)])
        )
        # A half-open exclusion can cross an interpolation even when no
        # native timestamp lies strictly inside the excluded time span.
        if spans:
            start = signal.x_time_sec[left.clip(min=0)]
            stop = signal.x_time_sec[right.clip(max=len(signal) - 1)]
            for span in spans:
                lost |= (start < span.stop_sec) & (stop >= span.start_sec)
        invalid[positions] = lost
    return invalid


# ------------------------------------------------------------------
# Gap / run-break analysis
# ------------------------------------------------------------------


def compute_run_break_after_mask(
    x_values: np.ndarray,
    gap_factor: float = 6.0,
) -> np.ndarray:
    """Identify run breaks in a time axis.

    A break is placed *after* index ``i`` when:

    - ``dt[i] <= 0`` (non-monotonic), **or**
    - ``dt[i] > gap_factor * median_dt`` (large gap).

    For sparse signals use ``gap_factor=50.0``.

    Parameters
    ----------
    x_values : np.ndarray
        Time axis in seconds.
    gap_factor : float
        Multiplier on median dt to declare a gap break.

    Returns
    -------
    np.ndarray
        Boolean array of length ``len(x_values) - 1``.  ``True`` at
        position ``i`` means there is a break between ``x_values[i]``
        and ``x_values[i+1]``.
    """
    n = len(x_values)
    if n < 2:
        return np.zeros(0, dtype=bool)

    diffs = np.diff(x_values)
    finite_pos = diffs[(np.isfinite(diffs)) & (diffs > 0)]

    if len(finite_pos) == 0:
        # All diffs are non-positive or non-finite — every transition is a break
        return np.ones(n - 1, dtype=bool)

    median_dt = float(np.median(finite_pos))

    breaks = np.zeros(n - 1, dtype=bool)
    # Non-monotonic transitions
    breaks[diffs <= 0] = True
    # Large gaps
    breaks[diffs > gap_factor * median_dt] = True

    return breaks


def identify_eligible_gaps(
    outlier_mask: np.ndarray,
    run_breaks: np.ndarray,
    max_gap_sec: float,
    max_gap_beats: int,
    time_values: np.ndarray,
    barrier_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Determine which outlier positions are eligible for interpolation.

    A contiguous run of outlier-flagged samples is eligible only if:

    1. It does not span a run break.
    2. Its duration in seconds ``<= max_gap_sec``.
    3. Its length in beats ``<= max_gap_beats``.

    Parameters
    ----------
    outlier_mask : np.ndarray
        Boolean mask (``True`` = outlier / NaN).
    run_breaks : np.ndarray
        Break-after mask from :func:`compute_run_break_after_mask`.
    max_gap_sec : float
        Maximum gap duration in seconds.
    max_gap_beats : int
        Maximum gap length in beats (samples).
    time_values : np.ndarray
        Time axis matching *outlier_mask*.
    barrier_mask : np.ndarray, optional
        Hard device/structural gaps.  A candidate touching or crossing one of
        these positions is never eligible.

    Returns
    -------
    np.ndarray
        Boolean mask — ``True`` where interpolation is allowed.
    """
    n = len(outlier_mask)
    eligible = np.zeros(n, dtype=bool)
    if n == 0:
        return eligible

    time_values = np.asarray(time_values, dtype=np.float64).reshape(-1)
    if len(time_values) != n:
        raise ValueError(
            f"time_values length ({len(time_values)}) must match outlier_mask "
            f"length ({n})"
        )

    if barrier_mask is None:
        barriers = np.zeros(n, dtype=bool)
    else:
        barriers = np.asarray(barrier_mask)
        if barriers.ndim != 1 or len(barriers) != n:
            raise ValueError(
                "barrier_mask must be one-dimensional and match "
                f"outlier_mask length ({n})"
            )
        if barriers.dtype.kind != "b":
            raise ValueError("barrier_mask must be a boolean array")

    # Pad run_breaks to length n-1 if needed
    if len(run_breaks) < n - 1:
        run_breaks = np.pad(run_breaks, (0, (n - 1) - len(run_breaks)), constant_values=False)

    # Find contiguous outlier runs
    _n_accepted = 0
    _n_rejected_break = 0
    _n_rejected_boundary = 0
    _n_rejected_beats = 0
    _n_rejected_sec = 0
    gap_limit = Decimal(str(max_gap_sec))
    i = 0
    while i < n:
        if not outlier_mask[i]:
            i += 1
            continue

        # Start of an outlier run
        run_start = i
        while i < n and outlier_mask[i]:
            i += 1
        run_end = i  # exclusive

        # Include transitions *into* and *out of* the candidate run.  Checking
        # only transitions within the outliers allows a candidate immediately
        # after a structural outage to use a pre-outage support point.
        incoming_break = run_start > 0 and bool(run_breaks[run_start - 1])
        outgoing_break = run_end < n and bool(run_breaks[run_end - 1])
        internal_break = bool(np.any(run_breaks[run_start:run_end - 1]))
        touches_barrier = bool(np.any(barriers[run_start:run_end]))
        if run_start > 0:
            touches_barrier = touches_barrier or bool(barriers[run_start - 1])
        if run_end < n:
            touches_barrier = touches_barrier or bool(barriers[run_end])
        if incoming_break or outgoing_break or internal_break or touches_barrier:
            _n_rejected_break += 1
            continue

        if run_start == 0 or run_end >= n:
            _n_rejected_boundary += 1
            continue

        gap_beats = run_end - run_start
        if gap_beats > max_gap_beats:
            _n_rejected_beats += 1
            continue

        # Time criterion — measure from last valid neighbor before the gap
        # to first valid neighbor after the gap. Boundary gaps are rejected
        # above because interpolation would otherwise become extrapolation.
        t_before = time_values[run_start - 1]
        t_after = time_values[run_end]
        gap_sec = t_after - t_before
        # Compare recorded decimal times. For instance, 4.4 - 2.4 rounds
        # above two seconds in binary, even though the span is exactly 2 s.
        if (not np.isfinite(gap_sec) or gap_sec < 0.0
                or Decimal(str(t_after)) - Decimal(str(t_before)) > gap_limit):
            _n_rejected_sec += 1
            continue

        # Both criteria pass
        eligible[run_start:run_end] = True
        _n_accepted += 1

    if _n_rejected_break + _n_rejected_boundary + _n_rejected_beats + _n_rejected_sec > 0:
        diag.event("interpolation.gap_summary", {
            "n_accepted": _n_accepted,
            "n_rejected_run_break": _n_rejected_break,
            "n_rejected_boundary": _n_rejected_boundary,
            "n_rejected_max_beats": _n_rejected_beats,
            "n_rejected_max_sec": _n_rejected_sec,
            "max_gap_beats": max_gap_beats,
            "max_gap_sec": max_gap_sec,
        }, level="debug")

    return eligible


def _is_strictly_increasing(arr: np.ndarray) -> bool:
    """Return True if *arr* is strictly monotonically increasing."""
    return bool(len(arr) < 2 or np.all(np.diff(arr) > 0))


def _report_method_substitution(
    requested: str,
    applied: str,
    n_support: int,
    n_support_required: int,
    n_points: int,
) -> None:
    """Surface an interpolation method the run could not honour.

    A spline that cannot be fitted falls back to linear.  That changes the
    exported values away from the method named in the methods text, so it is
    reported rather than applied silently.
    """
    logger.warning(
        "Interpolation method '%s' needs at least %d support point(s) but only "
        "%d are available; %d point(s) were filled with '%s' instead.  The "
        "exported values are the '%s' ones.",
        requested, n_support_required, n_support, n_points, applied, applied,
    )
    diag.branch("decision.fallback_used", {
        "location": f"interpolation.py:interpolate_{requested}",
        "primary_failed_because": (
            f"{requested} interpolation needs >= {n_support_required} support "
            f"points, found {n_support}"
        ),
        "fallback_description": f"{applied} interpolation",
        "n_points_affected": n_points,
    })


# ------------------------------------------------------------------
# Interpolation methods
# ------------------------------------------------------------------


def interpolate_linear(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """Linear interpolation of masked positions.

    Parameters
    ----------
    values : np.ndarray
        Signal values (NaN at positions to interpolate).
    mask : np.ndarray
        Boolean mask — ``True`` where interpolation should occur.
    time_axis : np.ndarray
        Time values (seconds) for each sample.

    Returns
    -------
    np.ndarray
        Values with masked positions filled via linear interpolation.
    """
    result = values.copy()
    valid = ~mask & np.isfinite(values)
    if np.sum(valid) < 2:
        logger.debug(
            "interpolate_linear: fewer than 2 valid points (%d) — "
            "returning unmodified signal", np.sum(valid),
        )
        return result

    valid_idx = np.where(valid)[0]
    interp_idx = np.where(mask)[0]
    if len(interp_idx) == 0:
        return result

    result[interp_idx] = np.interp(
        time_axis[interp_idx], time_axis[valid_idx], values[valid_idx],
    )
    return result


def interpolate_pchip(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolation.

    Parameters
    ----------
    values : np.ndarray
        Signal values (NaN at positions to interpolate).
    mask : np.ndarray
        Boolean mask — ``True`` where interpolation should occur.
    time_axis : np.ndarray
        Time values (seconds) for each sample.

    Returns
    -------
    np.ndarray
        Values with masked positions filled.
    """
    result = values.copy()
    valid = ~mask & np.isfinite(values)
    if np.sum(valid) < 2:
        return result

    valid_idx = np.where(valid)[0]
    interp_idx = np.where(mask)[0]
    if len(interp_idx) == 0:
        return result

    t_valid = time_axis[valid_idx]
    t_interp = time_axis[interp_idx]

    # PchipInterpolator requires strictly increasing x.
    if not _is_strictly_increasing(t_valid):
        raise ValueError(
            f"PCHIP interpolation requires strictly increasing timestamps "
            f"but {len(t_valid)} valid points have ties or non-monotonic "
            f"order.  Use 'linear' interpolation for non-monotonic data, "
            f"or fix the time axis."
        )

    pchip = PchipInterpolator(t_valid, values[valid_idx], extrapolate=False)
    result[interp_idx] = pchip(t_interp)

    # Fallback for edge NaNs where PCHIP cannot extrapolate
    still_nan = np.isnan(result) & mask
    if still_nan.any():
        diag.branch("decision.fallback_used", {
            "location": "interpolation.py:interpolate_pchip",
            "primary_failed_because": "PCHIP cannot extrapolate at edges",
            "fallback_description": "linear interpolation via np.interp",
            "n_points_affected": int(np.sum(still_nan)),
        })
        # Edge extrapolation: np.interp uses constant fill (repeats boundary values)
        t_sn = time_axis[np.where(still_nan)[0]]
        result[still_nan] = np.interp(t_sn, t_valid, values[valid_idx])

    return result


def interpolate_cubic(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """Cubic spline interpolation of masked positions.

    Caution: unconstrained cubic splines can overshoot near sharp
    transitions and thereby distort spectral estimates, including possible
    inflation of high-frequency power.  PCHIP or linear interpolation may
    be safer shape-preserving choices in some settings, but every
    interpolated value remains model-derived and method choice must be
    justified for the analysis.

    Parameters
    ----------
    values : np.ndarray
        Signal values (NaN at positions to interpolate).
    mask : np.ndarray
        Boolean mask — ``True`` where interpolation should occur.
    time_axis : np.ndarray
        Time values (seconds) for each sample.

    Returns
    -------
    np.ndarray
        Values with masked positions filled via cubic spline.
    """
    result = values.copy()
    valid = ~mask & np.isfinite(values)
    if np.sum(valid) < 4:
        # CubicSpline requires >=4 control points.  Linear is the only
        # available answer here, but the substitution changes the exported
        # numbers away from the method the user selected, so it is surfaced
        # rather than applied silently.
        _report_method_substitution(
            "cubic", "linear", int(np.sum(valid)), 4, int(np.sum(mask)),
        )
        return interpolate_linear(values, mask, time_axis)

    valid_idx = np.where(valid)[0]
    interp_idx = np.where(mask)[0]
    if len(interp_idx) == 0:
        return result

    t_valid = time_axis[valid_idx]
    t_interp = time_axis[interp_idx]

    # CubicSpline requires strictly increasing x.
    if not _is_strictly_increasing(t_valid):
        raise ValueError(
            f"Cubic spline interpolation requires strictly increasing "
            f"timestamps but {len(t_valid)} valid points have ties or "
            f"non-monotonic order.  Use 'linear' interpolation for "
            f"non-monotonic data, or fix the time axis."
        )

    # not-a-knot: third derivative continuous at endpoints; preferred over natural for interior accuracy
    cs = CubicSpline(t_valid, values[valid_idx], bc_type="not-a-knot", extrapolate=False)
    result[interp_idx] = cs(t_interp)

    # Replace any NaN from extrapolation with linear fallback
    still_nan = np.isnan(result) & mask
    if still_nan.any():
        diag.branch("decision.fallback_used", {
            "location": "interpolation.py:interpolate_cubic",
            "primary_failed_because": (
                "cubic spline cannot extrapolate at edges"
            ),
            "fallback_description": "linear interpolation via np.interp",
            "n_points_affected": int(np.sum(still_nan)),
        })
        t_sn = time_axis[np.where(still_nan)[0]]
        result[still_nan] = np.interp(t_sn, t_valid, values[valid_idx])

    return result


def interpolate_monotone_cubic(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """PCHIP interpolation (alias: monotone cubic).

    This is an alias for :func:`interpolate_pchip`.  PCHIP (Fritsch-Carlson)
    preserves monotonicity between monotone data intervals and avoids the
    oscillatory overshoot associated with unconstrained cubic splines on those
    intervals. This numerical property does not establish reconstruction
    accuracy for unobserved physiology.

    See :func:`interpolate_pchip` for full documentation.
    """
    return interpolate_pchip(values, mask, time_axis)


def interpolate_quadratic(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """Quadratic spline interpolation of masked positions.

    Parameters
    ----------
    values : np.ndarray
        Signal values (NaN at positions to interpolate).
    mask : np.ndarray
        Boolean mask — ``True`` where interpolation should occur.
    time_axis : np.ndarray
        Time values (seconds) for each sample.

    Returns
    -------
    np.ndarray
        Values with masked positions filled via quadratic interpolation.
    """
    result = values.copy()
    valid = ~mask & np.isfinite(values)
    if np.sum(valid) < 3:
        # interp1d(kind="quadratic") requires >=3 control points.  Same
        # reasoning as the cubic path: the substitution is surfaced.
        _report_method_substitution(
            "quadratic", "linear", int(np.sum(valid)), 3, int(np.sum(mask)),
        )
        return interpolate_linear(values, mask, time_axis)

    valid_idx = np.where(valid)[0]
    interp_idx = np.where(mask)[0]
    if len(interp_idx) == 0:
        return result

    t_valid = time_axis[valid_idx]
    t_interp = time_axis[interp_idx]

    if not _is_strictly_increasing(t_valid):
        raise ValueError(
            f"Quadratic interpolation requires strictly increasing "
            f"timestamps but {len(t_valid)} valid points have ties or "
            f"non-monotonic order.  Use 'linear' interpolation for "
            f"non-monotonic data, or fix the time axis."
        )

    f = interp1d(
        t_valid,
        values[valid_idx],
        kind="quadratic",
        bounds_error=False,
        fill_value=np.nan,
        assume_sorted=True,
    )
    result[interp_idx] = f(t_interp)

    # Fill edge NaNs (where quadratic cannot interpolate) with linear
    still_nan = np.isnan(result) & mask
    if still_nan.any():
        diag.branch("decision.fallback_used", {
            "location": "interpolation.py:interpolate_quadratic",
            "primary_failed_because": (
                "quadratic interpolation cannot extrapolate at edges"
            ),
            "fallback_description": "linear interpolation via np.interp",
            "n_points_affected": int(np.sum(still_nan)),
        })
        t_sn = time_axis[np.where(still_nan)[0]]
        result[still_nan] = np.interp(t_sn, t_valid, values[valid_idx])

    return result


def _interpolate_none(
    values: np.ndarray,
    mask: np.ndarray,
    time_axis: np.ndarray,
) -> np.ndarray:
    """No-op interpolation — returns the values unchanged."""
    return values.copy()


_INTERPOLATION_DISPATCH = {
    "linear": interpolate_linear,
    "pchip": interpolate_pchip,
    "cubic": interpolate_cubic,
    "monotone_cubic": interpolate_monotone_cubic,
    "quadratic": interpolate_quadratic,
    "none": _interpolate_none,
}


def _interpolate_within_runs(
    values: np.ndarray,
    eligible: np.ndarray,
    invalid_support: np.ndarray,
    time_axis: np.ndarray,
    run_breaks: np.ndarray,
    interp_fn,
) -> np.ndarray:
    """Interpolate independently within each uninterrupted acquisition run."""
    result = values.copy()
    n = len(values)
    boundaries = [0]
    boundaries.extend(int(index) + 1 for index in np.flatnonzero(run_breaks))
    boundaries.append(n)

    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        local_eligible = eligible[start:stop]
        if not bool(np.any(local_eligible)):
            continue
        work = values[start:stop].copy()
        # Detected but ineligible outliers, structural gaps, and other
        # non-finite samples must not become spline/linear support points.
        work[invalid_support[start:stop]] = np.nan
        interpolated = interp_fn(
            work,
            local_eligible,
            time_axis=time_axis[start:stop],
        )
        local_result = result[start:stop]
        local_result[local_eligible] = interpolated[local_eligible]
        result[start:stop] = local_result
    return result


def _record_interpolation_output(sig: SignalSeries) -> None:
    if sig.y_cleaned is not None:
        diag.provenance.record_output(
            "interpolation",
            sig.signal_id,
            transformed_signal_payload(sig),
            scope=provenance_scope(sig),
        )


def signal_clock_breaks(signal: SignalSeries) -> np.ndarray:
    """Mark intervals between observations belonging to different acquisition runs."""
    gap_factor = (
        INTERPOLATION_HARD_RUN_BREAK_GAP_FACTOR
        if getattr(signal, "source", "") in _SPARSE_SOURCE_TAGS else 6.0
    )
    breaks = compute_run_break_after_mask(signal.x_time_sec, gap_factor=gap_factor)
    indices = source_interval_indices(signal)
    if indices is not None:
        breaks |= np.diff(indices) != 1
    return breaks


def eligible_signal_gaps(
    signal: SignalSeries,
    candidates: np.ndarray,
    barriers: np.ndarray,
    max_gap_sec: float,
    max_gap_beats: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return bounded interpolation targets and acquisition breaks on the native axis."""
    breaks = signal_clock_breaks(signal)
    if len(signal) > 1:
        breaks |= barriers[:-1] | barriers[1:]
    eligible = identify_eligible_gaps(
        candidates, breaks, max_gap_sec, max_gap_beats,
        signal.x_time_sec, barrier_mask=barriers,
    )
    return eligible, breaks


# ------------------------------------------------------------------
# Main API
# ------------------------------------------------------------------


def interpolate_signal(
    signal: SignalSeries,
    method: str = "linear",
    max_gap_sec: float = 2.0,
    max_gap_beats: int = 3,
) -> SignalSeries:
    """Interpolate missing/outlier values in a SignalSeries.

    Only gaps that satisfy both time and beat-count criteria are filled.
    Run breaks (non-monotonic timestamps or large time gaps) are never
    crossed.

    Parameters
    ----------
    signal : SignalSeries
        Input signal.  Must have ``y_cleaned`` and ``outlier_flags`` set.
        The original is not mutated.
    method : str
        Interpolation method: ``"linear"``, ``"pchip"``, ``"cubic"``,
        ``"monotone_cubic"``, ``"quadratic"``, ``"none"``.
    max_gap_sec : float
        Maximum gap duration (seconds) eligible for interpolation.
    max_gap_beats : int
        Maximum gap length (beats / samples) eligible for interpolation.

    Returns
    -------
    SignalSeries
        A copy of the signal with eligible gaps filled and
        ``interpolation_eligible_mask`` updated.
    """
    sig = signal.readonly_copy()
    interp_fn = _INTERPOLATION_DISPATCH.get(method)
    if interp_fn is None:
        raise ValueError(
            f"Unknown interpolation method '{method}'.  Available methods: "
            f"{sorted(_INTERPOLATION_DISPATCH.keys())}."
        )
    try:
        max_gap_sec_value = float(max_gap_sec)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "max_gap_sec must be a finite non-negative number, "
            f"got {max_gap_sec!r}."
        ) from exc
    if not np.isfinite(max_gap_sec_value) or max_gap_sec_value < 0.0:
        raise ValueError(
            "max_gap_sec must be a finite non-negative number, "
            f"got {max_gap_sec!r}."
        )
    try:
        max_gap_beats_value = int(max_gap_beats)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "max_gap_beats must be a non-negative integer, "
            f"got {max_gap_beats!r}."
        ) from exc
    if (
        max_gap_beats_value < 0
        or float(max_gap_beats_value) != float(max_gap_beats)
    ):
        raise ValueError(
            "max_gap_beats must be a non-negative integer, "
            f"got {max_gap_beats!r}."
        )

    # Warn if signal appears to have been interpolated already
    if (sig.y_cleaned is not None
            and sig.y_original is not None
            and sig.interpolation_eligible_mask is not None
            and not np.array_equal(sig.y_cleaned, sig.y_original)):
        logger.warning(
            "interpolate_signal called on already-interpolated signal %s",
            sig.signal_id,
        )

    diag.event("interpolation.started", {"signal_id": sig.signal_id})

    if sig.y_cleaned is None:
        raise ValueError(
            f"Signal '{sig.signal_id}' has no y_cleaned data.  "
            f"Run detection before interpolation."
        )

    diag.event("interpolation.config", {
        "signal_id": sig.signal_id,
        "method": method,
        "max_gap_sec": max_gap_sec,
        "max_gap_beats": max_gap_beats,
        "n_points": len(sig.y_cleaned),
        "n_nan_in_cleaned": int(np.sum(np.isnan(sig.y_cleaned))),
    })

    if (
        sig.outlier_flags is not None
        and diag.provenance.latest_output_stage(
            sig.signal_id,
            ("detection",),
            scope=provenance_scope(sig),
        ) == "detection"
    ):
        diag.provenance.verify_input(
            "interpolation", "detection", sig.signal_id,
            transformed_signal_payload(sig),
            scope=provenance_scope(sig),
            raise_on_mismatch=provenance_scope(sig) is not None,
        )

    # Determine which points need interpolation
    if sig.outlier_flags is not None:
        nan_mask = sig.outlier_flags.copy()
    else:
        nan_mask = np.isnan(sig.y_cleaned)

    # Structural/device gaps are hard acquisition-run boundaries, not merely
    # values that happen to be ineligible for interpolation.
    structural_mask = (
        sig.structural_missing_mask.copy()
        if sig.structural_missing_mask is not None
        else np.zeros(len(sig), dtype=bool)
    )
    nan_mask = nan_mask & ~structural_mask
    other_missing = ~np.isfinite(sig.y_cleaned) & ~nan_mask
    barrier_mask = structural_mask | other_missing

    if not nan_mask.any():
        sig.interpolation_eligible_mask = np.zeros(len(sig), dtype=bool)
        diag.event("interpolation.complete", {
            "signal_id": sig.signal_id, "method": method,
            "n_filled": 0, "n_rejected": 0, "n_eligible": 0,
            "early_return": "no_nan_in_mask",
        })
        diag.checkpoint("data.nan_inf_audit", {
            "stage": "interpolation", "signal_id": sig.signal_id,
            "n_nan": int(np.sum(np.isnan(sig.y_cleaned))),
            "n_inf": int(np.sum(np.isinf(sig.y_cleaned))),
        })
        _record_interpolation_output(sig)
        return sig

    eligible, run_breaks = eligible_signal_gaps(
        sig, nan_mask, barrier_mask, max_gap_sec_value, max_gap_beats_value,
    )

    sig.interpolation_eligible_mask = eligible

    if not eligible.any():
        diag.event("interpolation.complete", {
            "signal_id": sig.signal_id, "method": method,
            "n_filled": 0, "n_rejected": int(np.sum(nan_mask)),
            "n_eligible": 0,
            "early_return": "no_eligible_gaps",
        })
        diag.checkpoint("data.nan_inf_audit", {
            "stage": "interpolation", "signal_id": sig.signal_id,
            "n_nan": int(np.sum(np.isnan(sig.y_cleaned))),
            "n_inf": int(np.sum(np.isinf(sig.y_cleaned))),
        })
        _record_interpolation_output(sig)
        return sig

    # Interpolate only eligible positions — use actual time axis so that
    # non-uniform beat spacing is respected (not array indices).
    sig.y_cleaned = _interpolate_within_runs(
        sig.y_cleaned,
        eligible,
        invalid_support=nan_mask | barrier_mask,
        time_axis=sig.x_time_sec,
        run_breaks=run_breaks,
        interp_fn=interp_fn,
    )

    # Clear the active exclusion mask for points that interpolation
    # successfully filled.  The detector-origin mask is deliberately left
    # untouched so the UI and provenance can still say which points the
    # automatic detector originally removed.
    if sig.outlier_flags is not None:
        filled = eligible & np.isfinite(sig.y_cleaned)
        sig.outlier_flags[filled] = False

    n_filled = int(np.sum(eligible & np.isfinite(sig.y_cleaned)))
    n_rejected = int(np.sum(nan_mask)) - int(np.sum(eligible))
    # Clip interpolated values to the range of original valid data (10% margin)
    filled = eligible & np.isfinite(sig.y_cleaned)
    n_clipped = 0
    max_clip_delta = 0.0
    if filled.any():
        # The clip range must be built from the same support set the
        # interpolator was given (``invalid_support`` above), otherwise a
        # user-restored beat is legitimate support for the fit but is excluded
        # from the range the fit is then clamped into.
        clean_mask = np.isfinite(sig.y_original) & ~(nan_mask | barrier_mask)
        orig_valid = sig.y_original[clean_mask]
        if len(orig_valid) > 0:
            data_min = float(np.min(orig_valid))
            data_max = float(np.max(orig_valid))
            margin = (data_max - data_min) * 0.1
            lo = data_min - margin
            hi = data_max + margin
            pre_clip = sig.y_cleaned[filled]
            post_clip = np.clip(pre_clip, lo, hi)
            clip_deltas = np.abs(post_clip - pre_clip)
            n_clipped = int(np.count_nonzero(clip_deltas > 0.0))
            if n_clipped:
                max_clip_delta = float(np.max(clip_deltas))
                # A clip changes an exported number, so it can never be
                # silent: the methods text names the interpolation method
                # only, and would otherwise not describe the written value.
                logger.warning(
                    "Signal '%s': %d of %d interpolated value(s) were clipped "
                    "to the retained data range [%.6g, %.6g] after %s "
                    "interpolation (largest change %.6g).  The exported values "
                    "are the clipped ones.",
                    sig.signal_id, n_clipped, int(np.sum(filled)),
                    lo, hi, method, max_clip_delta,
                )
                diag.event("interpolation.values_clipped", {
                    "signal_id": sig.signal_id,
                    "method": method,
                    "n_clipped": n_clipped,
                    "n_filled": int(np.sum(filled)),
                    "clip_low": lo,
                    "clip_high": hi,
                    "max_clip_delta": max_clip_delta,
                }, level="warn")
            sig.y_cleaned[filled] = post_clip

    diag.event("interpolation.complete", {
        "signal_id": sig.signal_id,
        "method": method,
        "n_filled": n_filled,
        "n_rejected": max(0, n_rejected),
        "n_eligible": int(np.sum(eligible)),
        "n_clipped": n_clipped,
        "max_clip_delta": max_clip_delta,
    })

    # Invariant: interpolation should not create values outside original range
    if sig.y_original is not None:
        orig_finite = sig.y_original[np.isfinite(sig.y_original)]
        clean_finite = sig.y_cleaned[np.isfinite(sig.y_cleaned)]
        if orig_finite.size > 0 and clean_finite.size > 0:
            diag.invariants.check_cleaned_within_original_range(
                sig.signal_id, sig.y_original, sig.y_cleaned)
            diag.anomalies.check_interpolation_range(
                sig.signal_id,
                float(np.min(orig_finite)), float(np.max(orig_finite)),
                float(np.min(clean_finite)), float(np.max(clean_finite)))
    diag.checkpoint("data.nan_inf_audit", {
        "stage": "interpolation", "signal_id": sig.signal_id,
        "n_nan": int(np.sum(np.isnan(sig.y_cleaned))),
        "n_inf": int(np.sum(np.isinf(sig.y_cleaned))),
    })
    diag.invariants.check_no_inf(
        "interpolation", sig.signal_id, sig.y_cleaned, "y_cleaned")
    _record_interpolation_output(sig)

    return sig
