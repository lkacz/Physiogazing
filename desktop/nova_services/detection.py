"""
Outlier detection engine — MAD, Z-score, boxplot, Hampel, local_trend, NeuroKit2 methods.

Provides rolling-window detection, pre-filtering, burden computation,
and correction display masks for Physiogazing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal

from numpy.lib.stride_tricks import sliding_window_view

from nova_research.config import MAD_CONSISTENCY_CONSTANT
from nova_research.pipeline_constants import IBI_MAX_MS, IBI_MIN_MS
from nova_research.robust_outlier import zero_variability_deviation_floor
from nova_services.signal_model import SignalSeries

from nova_research.signal_registry import get_default_detection_settings as _get_registry_defaults
from nova_services.diagnostic_recorder import diag
from nova_services.provenance_payloads import (
    provenance_scope,
    raw_signal_payload,
    transformed_signal_payload,
)

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Vectorised rolling helpers
# ------------------------------------------------------------------


_STRIDE_MAX_ELEMENTS = 50_000_000  # ~400 MB of float64


def _nanmedian_1d_no_warning(values: np.ndarray) -> float:
    """Return ``nanmedian(values)`` without emitting all-NaN warnings."""
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.nan
    return float(np.median(values[finite]))


def _nanmad_1d_no_warning(values: np.ndarray) -> float:
    """Return the MAD of *values*, ignoring NaNs without warnings."""
    median = _nanmedian_1d_no_warning(values)
    if not np.isfinite(median):
        return np.nan
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return np.nan
    return float(np.median(np.abs(finite_values - median)))


def _rolling_median_and_mad(values: np.ndarray, window: int):
    # Caching note: detect_signal_series() runs one method per call, so
    # cross-method caching would require caller-level orchestration.
    # Not worth the complexity — each call is already O(n·w).
    """Compute rolling median and MAD using numpy stride tricks.

    Returns ``(rolling_median, rolling_mad)`` arrays of length
    ``len(values)``.  Edge positions use partial windows padded with NaN.

    Falls back to pandas rolling for large signals/windows to avoid
    allocating an oversized ``(n, window)`` matrix.
    """
    n = len(values)
    if n * window > _STRIDE_MAX_ELEMENTS:
        # Fallback: pandas rolling to keep memory bounded
        series = pd.Series(values, dtype=np.float64)
        rolling_median = series.rolling(
            window=window, center=True, min_periods=1,
        ).median().to_numpy()
        rolling_mad = series.rolling(
            window=window, center=True, min_periods=1,
        ).apply(
            _nanmad_1d_no_warning, raw=True,
        ).to_numpy()
        return rolling_median, rolling_mad

    half_w = window // 2
    padded = np.full(n + 2 * half_w, np.nan)
    padded[half_w:half_w + n] = values
    windows = sliding_window_view(padded, window)[:n]  # (n, window)
    local_medians = np.full(n, np.nan, dtype=np.float64)
    valid_rows = np.any(np.isfinite(windows), axis=1)
    if np.any(valid_rows):
        local_medians[valid_rows] = np.nanmedian(windows[valid_rows], axis=1)

    mad = np.full(n, np.nan, dtype=np.float64)
    if np.any(valid_rows):
        abs_dev = np.abs(windows[valid_rows] - local_medians[valid_rows, None])
        mad[valid_rows] = np.nanmedian(abs_dev, axis=1)
    return local_medians, mad


def _rolling_valid_counts(values: np.ndarray, window: int) -> np.ndarray:
    """Return finite-value counts for the same centered windows as MAD."""
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n * window > _STRIDE_MAX_ELEMENTS:
        series = pd.Series(values, dtype=np.float64)
        return series.rolling(
            window=window,
            center=True,
            min_periods=1,
        ).count().to_numpy(dtype=np.int64)

    half_w = window // 2
    padded = np.zeros(n + 2 * half_w, dtype=np.int64)
    padded[half_w:half_w + n] = np.isfinite(values).astype(np.int64)
    windows = sliding_window_view(padded, window)[:n]
    return np.sum(windows, axis=1, dtype=np.int64)


def _minimum_valid_count(window: int) -> int:
    """Minimum finite neighbours required before local outlier decisions."""
    return max(3, int(window) // 2)


def _time_centered_rolling(
    values: np.ndarray,
    time_values: np.ndarray,
    window_sec: float,
):
    """Build a centered rolling window whose membership is timestamp-based."""
    try:
        duration = float(window_sec)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Time window must be a finite positive number, got {window_sec!r}."
        ) from exc
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError(
            f"Time window must be a finite positive number, got {window_sec!r}."
        )
    axis = np.asarray(time_values, dtype=np.float64)
    if axis.ndim != 1 or len(axis) != len(values):
        raise ValueError("Time-window detection requires one timestamp per value.")
    if (
        not np.all(np.isfinite(axis))
        or (len(axis) > 1 and np.any(np.diff(axis) <= 0.0))
    ):
        raise ValueError(
            "Time-window detection requires finite, strictly increasing "
            "timestamps."
        )
    timedelta_window = pd.to_timedelta(duration, unit="s")
    if timedelta_window <= pd.Timedelta(0):
        raise ValueError(
            "Time window is below pandas' timestamp resolution; choose a "
            "larger duration."
        )
    # Shift to zero to avoid precision loss for large absolute timestamps.
    index = pd.to_timedelta(axis - axis[0], unit="s")
    finite_values = np.where(np.isfinite(values), values, np.nan)
    series = pd.Series(finite_values, index=index, dtype=np.float64)
    return series.rolling(
        window=timedelta_window,
        center=True,
        min_periods=1,
    )


def _expected_time_window_samples(
    time_values: np.ndarray,
    window_sec: float,
) -> int:
    """Estimate density only for the no-decision minimum-count gate."""
    diffs = np.diff(np.asarray(time_values, dtype=np.float64))
    finite_pos = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if finite_pos.size == 0:
        return 3
    return max(3, int(round(float(window_sec) / float(np.median(finite_pos)))))

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

# Derived from the signal registry (each source declares its own defaults).
DEFAULT_DETECTION_SETTINGS: dict[str, dict[str, Any]] = _get_registry_defaults()

FALLBACK_SETTINGS: dict[str, Any] = {
    "method": "mad",
    "window": 100,
    "threshold": 3.0,
    "filter": "none",
    "window_unit": "time",
    "interpolation": "none",
    "max_gap_sec": 2.0,
    "max_gap_beats": 3,
    "use_detrend": False,
    "detrend_window": 100,
}

_DETECTION_DISPATCH: dict[str, Any] = {}  # populated after function defs
_DETECTION_ENVELOPE_CACHE_MAX_ENTRIES = 64


def _declared_sampling_rate_hz(signal: SignalSeries) -> float | None:
    """Return declared sampling rate from metadata/attrs when available."""
    for attr in ("sampling_rate_hz", "sampling_frequency_hz", "fs_hz"):
        value = getattr(signal, attr, None)
        if value is not None:
            try:
                fs = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fs) and fs > 0.0:
                return fs
    metadata = getattr(signal, "metadata", None)
    if isinstance(metadata, dict):
        for key in (
            "sampling_rate_hz",
            "sampling_frequency_hz",
            "sample_rate_hz",
            "fs_hz",
        ):
            value = metadata.get(key)
            if value is None:
                continue
            try:
                fs = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fs) and fs > 0.0:
                return fs
    return None


def _ibi_bounds_from_signal_metadata(
    signal: SignalSeries,
) -> tuple[float | None, float | None]:
    metadata = getattr(signal, "metadata", None)
    if not isinstance(metadata, dict):
        return None, None
    min_value = (
        metadata.get("prv_ibi_min_ms")
        if "prv_ibi_min_ms" in metadata
        else metadata.get("min_rr_ms")
    )
    max_value = (
        metadata.get("prv_ibi_max_ms")
        if "prv_ibi_max_ms" in metadata
        else metadata.get("max_rr_ms")
    )
    try:
        min_ibi_ms = float(min_value) if min_value is not None else None
        max_ibi_ms = float(max_value) if max_value is not None else None
    except (TypeError, ValueError):
        return None, None
    return min_ibi_ms, max_ibi_ms


def _infer_sampling_rate_from_time_axis(time_values: np.ndarray) -> float:
    """Infer sampling rate from positive finite time deltas or raise."""
    diffs = np.diff(time_values)
    finite_pos = diffs[(np.isfinite(diffs)) & (diffs > 0)]
    if len(finite_pos) == 0:
        raise ValueError(
            "Cannot infer sampling rate from time axis: no positive finite "
            "time diffs were found."
        )
    median_dt = float(np.median(finite_pos))
    if not np.isfinite(median_dt) or median_dt <= 0:
        raise ValueError(
            "Cannot infer sampling rate from time axis: median time step is "
            f"not positive finite ({median_dt!r})."
        )
    return 1.0 / median_dt


def _require_uniform_time_axis(
    time_values: np.ndarray,
    *,
    context: str,
    signal_id: str | None = None,
    tolerance_fraction: float = 1e-3,
) -> float:
    """Return the sampling rate for a genuinely uniform time grid.

    Median-dt inference alone is insufficient for index-domain filters: a time
    axis can have the expected median rate while containing large local jitter
    or device gaps.  Timestamp-window detectors use actual time membership;
    scipy DSP remains defined on equally spaced samples and therefore fails
    closed until the caller has explicitly resampled the signal.
    """
    axis = np.asarray(time_values, dtype=np.float64)
    if axis.ndim != 1 or len(axis) < 2:
        raise ValueError(
            f"{context} requires at least two one-dimensional timestamps."
        )
    diffs = np.diff(axis)
    positive_finite = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive_finite.size == 0:
        raise ValueError(
            f"{context} cannot infer a sampling rate because no positive "
            "finite time diffs were found."
        )
    if not np.all(np.isfinite(diffs)) or np.any(diffs <= 0.0):
        raise ValueError(
            f"{context} requires finite, strictly increasing timestamps."
        )
    median_dt = float(np.median(diffs))
    if not np.isfinite(median_dt) or median_dt <= 0.0:
        raise ValueError(
            f"Median time step is <= 0 or non-finite ({median_dt!r}) for "
            f"{context}."
        )
    absolute_tolerance = max(1e-9, abs(median_dt) * 1e-6)
    if not np.allclose(
        diffs,
        median_dt,
        rtol=tolerance_fraction,
        atol=absolute_tolerance,
    ):
        label = f" for signal '{signal_id}'" if signal_id else ""
        max_deviation = float(np.max(np.abs(diffs - median_dt)))
        raise ValueError(
            f"{context}{label} requires uniformly sampled data, but the "
            f"time-step range is {float(np.min(diffs)):.9g} to "
            f"{float(np.max(diffs)):.9g} seconds (median "
            f"{median_dt:.9g}, maximum deviation {max_deviation:.9g}). "
            "Explicitly resample onto a uniform grid before applying this "
            "detector or filter."
        )
    return 1.0 / median_dt


def _validate_time_axis_matches_declared_sampling_rate(
    signal: SignalSeries,
    *,
    context: str,
    tolerance_fraction: float = 0.05,
    require_uniform: bool = True,
) -> None:
    """Block non-uniform axes and time-unit/rate drift before detection."""
    if len(signal.x_time_sec) < 2:
        return
    inferred = (
        _require_uniform_time_axis(
            signal.x_time_sec,
            context=context,
            signal_id=signal.signal_id,
        )
        if require_uniform
        else _infer_sampling_rate_from_time_axis(signal.x_time_sec)
    )
    declared = _declared_sampling_rate_hz(signal)
    if declared is None:
        return
    rel_diff = abs(inferred - declared) / declared
    if rel_diff > tolerance_fraction:
        raise ValueError(
            f"{context} for signal '{signal.signal_id}' inferred "
            f"{inferred:.6g} Hz from the time axis, but metadata declares "
            f"{declared:.6g} Hz (difference {rel_diff * 100:.1f}%). "
            "Detection windows would be computed on the wrong time scale. "
            "Fix the time-axis units or the declared sampling rate before "
            "running detection/export."
        )


# ------------------------------------------------------------------
# Window-unit conversion
# ------------------------------------------------------------------


def convert_window_unit(
    window: int | float,
    unit: str,
    time_values: np.ndarray,
) -> int:
    """Convert a window specification to an integer sample count.

    Parameters
    ----------
    window : int | float
        Window size in the given *unit*.
    unit : str
        ``"samples"`` — use directly.
        ``"time"`` — treat *window* as seconds and convert via median dt.

    Returns
    -------
    int
        Window size in samples (minimum 3).
    """
    if unit == "samples":
        return max(3, int(window))

    if unit == "time":
        diffs = np.diff(time_values)
        finite_pos = diffs[(np.isfinite(diffs)) & (diffs > 0)]
        if len(finite_pos) == 0:
            raise ValueError(
                "Window unit is 'time' but no valid positive time diffs "
                "found in the time axis.  Cannot convert seconds to "
                "samples.  Use 'samples' or fix the time data."
            )
        median_dt = float(np.median(finite_pos))
        if median_dt <= 0:
            raise ValueError(
                f"Window unit is 'time' but median time step is <= 0 "
                f"({median_dt}).  Cannot convert seconds to samples."
            )
        return max(3, int(round(window / median_dt)))

    raise ValueError(
        f"Unknown window_unit '{unit}'.  Supported units: "
        f"'samples', 'time'."
    )


# ------------------------------------------------------------------
# Pre-filtering
# ------------------------------------------------------------------


def apply_prefilter(
    values: np.ndarray,
    filter_type: str,
    time_values: np.ndarray,
) -> np.ndarray:
    """Apply a pre-filter to the signal values before detection.

    Parameters
    ----------
    filter_type : str
        ``"none"`` — passthrough.
        ``"butterworth"`` — 4th-order Butterworth low-pass at 10 Hz.
        ``"powerline"`` — notch filter at 50 and 60 Hz.

    Returns
    -------
    np.ndarray
        Filtered values (same length as input).
    """
    if filter_type == "none" or filter_type is None:
        return values.copy()

    fs = _require_uniform_time_axis(
        time_values,
        context=f"Pre-filter '{filter_type}'",
    )

    filtered = values.copy()
    # Replace NaNs temporarily for filtering
    nan_mask = np.isnan(filtered)
    if nan_mask.any():
        # Linear-fill NaN gaps for filter stability
        finite_idx = np.where(~nan_mask)[0]
        if len(finite_idx) < 4:
            raise ValueError(
                f"Pre-filter '{filter_type}' requires at least 4 finite "
                f"values for NaN-fill stabilisation, but only "
                f"{len(finite_idx)} found.  Set filter to 'none' or "
                f"provide more data."
            )
        filtered[nan_mask] = np.interp(
            np.where(nan_mask)[0], finite_idx, filtered[finite_idx]
        )

    if filter_type == "butterworth":
        nyq = fs / 2.0
        cutoff = min(10.0, nyq * 0.95)
        if cutoff <= 0 or cutoff >= nyq:
            raise ValueError(
                f"Butterworth pre-filter cannot compute a valid cutoff: "
                f"cutoff={cutoff:.4f} Hz, Nyquist={nyq:.4f} Hz.  The "
                f"sampling rate ({fs:.4f} Hz) is too low for this filter.  "
                f"Set filter to 'none' or increase sampling rate."
            )
        b, a = sp_signal.butter(4, cutoff / nyq, btype="low")
        filtered = sp_signal.filtfilt(b, a, filtered)

    elif filter_type == "powerline":
        nyq = fs / 2.0
        for notch_freq in (50.0, 60.0):
            if notch_freq < nyq:
                b, a = sp_signal.iirnotch(notch_freq, Q=30.0, fs=fs)
                filtered = sp_signal.filtfilt(b, a, filtered)

    else:
        raise ValueError(
            f"Unknown pre-filter type '{filter_type}'.  Supported types: "
            f"'none', 'butterworth', 'powerline'."
        )

    # Restore original NaN positions
    if nan_mask.any():
        filtered[nan_mask] = np.nan

    return filtered


# ------------------------------------------------------------------
# Detection methods
# ------------------------------------------------------------------


def detect_mad(
    values: np.ndarray,
    window: int,
    threshold: float,
) -> np.ndarray:
    """Rolling-MAD outlier detection.

    An observation is flagged when
    ``|x - rolling_median| > threshold * MAD * 1.4826``.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    window = max(3, window)
    if window % 2 == 0:
        window += 1
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=bool)

    rolling_median, mad_values = _rolling_median_and_mad(values, window)
    valid_counts = _rolling_valid_counts(values, window)
    enough = valid_counts >= _minimum_valid_count(window)
    deviation = np.abs(values - rolling_median)
    scaled_mad = mad_values * MAD_CONSISTENCY_CONSTANT
    finite_values = np.isfinite(values)
    zero_floor = zero_variability_deviation_floor(values, threshold)

    # Standard threshold check. Windows with too few finite neighbours are
    # deliberately no-decision regions, not amplitude outliers.
    with np.errstate(invalid="ignore"):
        outlier = (
            enough
            & finite_values
            & (scaled_mad > 1e-12)
            & (deviation > (threshold * scaled_mad))
        )
    mask = np.where(np.isfinite(outlier), outlier, False).astype(bool)

    # When MAD is effectively zero, the window has no local amplitude scale.
    # Use a deterministic signal-scale floor so tiny quantization steps in a
    # same-level run are not treated as amplitude artifacts. Flatline/dropout
    # detection is a separate quality decision.
    zero_mad = enough & finite_values & (scaled_mad <= 1e-12)
    if np.any(zero_mad):
        mask |= zero_mad & (deviation > zero_floor)

    mask |= np.isinf(values)
    return mask


def detect_zscore(
    values: np.ndarray,
    window: int,
    threshold: float,
) -> np.ndarray:
    """Rolling Z-score outlier detection.

    Flags where ``|x - rolling_mean| / rolling_std > threshold``.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    window = max(3, window)
    series = pd.Series(values, dtype=np.float64)
    rolling_mean = series.rolling(window=window, center=True, min_periods=1).mean().to_numpy()
    rolling_std = series.rolling(window=window, center=True, min_periods=1).std(ddof=1).to_numpy()
    valid_counts = series.rolling(
        window=window,
        center=True,
        min_periods=1,
    ).count().to_numpy(dtype=np.int64)
    enough = valid_counts >= _minimum_valid_count(window)

    deviation = np.abs(values - rolling_mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = deviation / rolling_std
    finite_values = np.isfinite(values)
    zero_floor = zero_variability_deviation_floor(values, threshold)
    mask = np.where(
        enough & finite_values & np.isfinite(z),
        z > threshold,
        False,
    )

    # Handle zero-std windows consistently with MAD/Hampel: only deviations
    # beyond the zero-variability floor can flag. Underdetermined windows are
    # no-decision regions.
    zero_or_underdetermined = enough & finite_values & (
        (rolling_std <= 1e-12) | ~np.isfinite(rolling_std)
    )
    if np.any(zero_or_underdetermined):
        mask = mask | (zero_or_underdetermined & (deviation > zero_floor))

    mask = mask | np.isinf(values)
    return mask.astype(bool)


def detect_boxplot(
    values: np.ndarray,
    window: int,
    threshold: float,
) -> np.ndarray:
    """Rolling boxplot (IQR) outlier detection.

    Flags where ``x < Q1 - k*IQR`` or ``x > Q3 + k*IQR``.

    Parameters
    ----------
    threshold : float
        The *k* multiplier for the IQR fence.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    window = max(3, window)
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=bool)

    series = pd.Series(values, dtype=np.float64)
    q1 = series.rolling(window=window, center=True, min_periods=3).quantile(0.25).to_numpy()
    q3 = series.rolling(window=window, center=True, min_periods=3).quantile(0.75).to_numpy()
    valid_counts = series.rolling(
        window=window,
        center=True,
        min_periods=1,
    ).count().to_numpy(dtype=np.int64)
    enough = valid_counts >= _minimum_valid_count(window)
    iqr = q3 - q1

    lower = q1 - threshold * iqr
    upper = q3 + threshold * iqr

    with np.errstate(invalid="ignore"):
        outlier = (values < lower) | (values > upper)
    # Flag finite values where Q1/Q3 could be computed, plus all Inf
    # values which must always be treated as outliers.
    inf_mask = np.isinf(values)
    mask = np.where(enough & np.isfinite(values) & np.isfinite(lower), outlier, False)
    mask = mask | inf_mask
    return mask.astype(bool)


def detect_hampel(
    values: np.ndarray,
    window: int,
    threshold: float,
) -> np.ndarray:
    """Hampel filter (sliding-median) outlier detection.

    Flags where ``|x - local_median| > threshold * local_MAD * 1.4826``.
    Minimum effective window is 3.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    window = max(3, window)
    if window % 2 == 0:
        window += 1
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=bool)

    rolling_median, rolling_mad = _rolling_median_and_mad(values, window)
    valid_counts = _rolling_valid_counts(values, window)
    enough = valid_counts >= _minimum_valid_count(window)
    deviation = np.abs(values - rolling_median)
    scaled_mad = rolling_mad * MAD_CONSISTENCY_CONSTANT
    finite_values = np.isfinite(values)
    zero_floor = zero_variability_deviation_floor(values, threshold)

    with np.errstate(invalid="ignore"):
        # Standard case: deviation exceeds threshold * scaled MAD
        outlier = (
            enough
            & finite_values
            & (scaled_mad > 1e-12)
            & (deviation > (threshold * scaled_mad))
        )
        # Zero-MAD case: all values identical in window — flag if
        # different from median.  Use 1e-12 tolerance (not exact ==0)
        # to stay aligned with detect_mad.
        zero_mad = (
            enough
            & finite_values
            & (scaled_mad <= 1e-12)
            & (deviation > zero_floor)
        )
        outlier = outlier | zero_mad

    # Flag finite values where rolling stats could be computed, plus all
    # Inf values which must always be treated as outliers.
    inf_mask = np.isinf(values)
    mask = np.where(np.isfinite(values) & np.isfinite(rolling_median), outlier, False)
    mask = mask | inf_mask
    return mask.astype(bool)


def detect_nk2_sd(values: np.ndarray) -> np.ndarray:
    """NeuroKit2 robust standardized-deviation outlier detection.

    Uses ``nk.find_outliers(..., exclude=3, method="sd", robust=True)``.
    The detector therefore applies a fixed three-scaled-MAD threshold to the
    complete supplied series; Physiogazing's local window and threshold settings
    do not apply to this library-backed option.
    Raises ImportError if NeuroKit2 is not installed.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    try:
        import neurokit2 as nk

        # NeuroKit2 names the cutoff argument ``exclude``. Passing a
        # ``threshold`` keyword is forwarded into standardization in
        # NeuroKit2 0.2.x and leaves the default two-SD cutoff in force, so use
        # the public parameters explicitly.
        values_arr = np.asarray(values, dtype=float).reshape(-1)
        inf_mask = np.isinf(values_arr)
        finite_mask = np.isfinite(values_arr)
        if not np.any(finite_mask):
            return inf_mask.astype(bool)

        finite_values = values_arr[finite_mask]
        finite_median = float(np.median(finite_values))
        finite_mad = float(np.median(np.abs(finite_values - finite_median)))
        if finite_mad == 0.0:
            # This is the explicit limiting behavior of robust
            # standardization: finite deviations from a zero-MAD median have
            # unbounded standardized magnitude, while equal values do not.
            # Handling it here avoids divide-by-zero warnings in NeuroKit2.
            return (
                inf_mask
                | (finite_mask & (values_arr != finite_median))
            ).astype(bool)

        library_values = values_arr.copy()
        library_values[inf_mask] = np.nan
        series = pd.Series(library_values)
        outliers = nk.find_outliers(
            series,
            exclude=3,
            method="sd",
            robust=True,
        )
        if isinstance(outliers, (list, np.ndarray)):
            mask = np.asarray(outliers, dtype=bool)
            if len(mask) == len(values):
                return (mask | inf_mask).astype(bool)
        raise RuntimeError(
            f"NeuroKit2 find_outliers returned unexpected output "
            f"(type={type(outliers).__name__}, "
            f"len={len(outliers) if hasattr(outliers, '__len__') else 'N/A'}, "
            f"expected len={len(values)}).  "
            f"Check your NeuroKit2 version or choose a different method."
        )
    except ImportError:
        raise ImportError(
            "NeuroKit2 is required for the 'nk2_sd' detection method but is "
            "not installed.  Install it with:  pip install neurokit2  — or "
            "choose a different detection method (mad, zscore, boxplot, hampel)."
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"NeuroKit2 find_outliers failed: {exc}.  Please check your "
            f"NeuroKit2 installation or choose a different detection method."
        ) from exc


def detect_nk2_rr_fix(
    values: np.ndarray,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
) -> np.ndarray:
    """Flag RR-interval artifacts with NeuroKit2's Kubios-style classifier.

    Each contiguous run of physiologic finite intervals is converted exactly
    to `N + 1` synthetic peak locations and classified with a single
    non-iterative NeuroKit2/Lipponen--Tarvainen pass. A non-iterative pass is
    required because artifact indices from iterative peak insertion/deletion
    no longer refer to the original interval array. Missing and out-of-range
    rows split runs and are themselves flagged; they are not median-filled or
    bridged for classification.

    The function returns an interval mask, not corrected peak locations.
    `missed` classifications flag the corresponding long interval;
    `extra`, `ectopic`, and `longshort` peak classifications flag both
    incident intervals when present.

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    try:
        import neurokit2 as nk

        # signal_fixpeaks expects peak indices, not intervals.
        lower = IBI_MIN_MS if min_ibi_ms is None else float(min_ibi_ms)
        upper = IBI_MAX_MS if max_ibi_ms is None else float(max_ibi_ms)
        if (
            not (np.isfinite(lower) and np.isfinite(upper))
            or lower <= 0.0
            or lower >= upper
        ):
            raise ValueError(
                f"Invalid nk2_rr_fix IBI bounds: min={min_ibi_ms!r}, "
                f"max={max_ibi_ms!r}"
            )
        safe_values = np.asarray(values, dtype=np.float64).reshape(-1)
        bad = (
            (~np.isfinite(safe_values))
            | (safe_values < lower)
            | (safe_values > upper)
        )
        if bad.all():
            return bad

        mask = bad.copy()
        peak_sampling_rate_hz = 1_000_000
        valid_positions = np.flatnonzero(~bad)
        split_at = np.flatnonzero(np.diff(valid_positions) != 1) + 1
        valid_runs = np.split(valid_positions, split_at)
        artifact_classes = ("ectopic", "missed", "extra", "longshort")

        for run_positions in valid_runs:
            run_values = safe_values[run_positions]
            cumulative_samples = np.rint(
                np.cumsum(run_values / 1000.0) * peak_sampling_rate_hz
            ).astype(np.int64)
            # N intervals require N+1 peaks. The leading zero ensures the
            # first supplied interval is represented instead of being lost to
            # NeuroKit2's synthetic first-RR placeholder.
            peaks_idx = np.concatenate(
                (np.array([0], dtype=np.int64), cumulative_samples)
            )
            if np.any(np.diff(peaks_idx) <= 0):
                raise RuntimeError(
                    "NeuroKit2 signal_fixpeaks cannot be run because "
                    "synthetic peak indices are not strictly increasing."
                )

            info, _corrected_peaks = nk.signal_fixpeaks(
                peaks_idx,
                sampling_rate=peak_sampling_rate_hz,
                method="Kubios",
                iterative=False,
                show=False,
            )
            if not isinstance(info, dict) or not any(
                key in info for key in artifact_classes
            ):
                raise RuntimeError(
                    "NeuroKit2 signal_fixpeaks returned no usable artifact "
                    "classification dictionary. Check your NeuroKit2 version "
                    "or choose a different method."
                )

            for key in artifact_classes:
                if key not in info:
                    continue
                raw_indices = info[key]
                if not isinstance(raw_indices, (list, tuple, np.ndarray)):
                    raise RuntimeError(
                        f"NeuroKit2 artifact class {key!r} has unsupported "
                        f"type {type(raw_indices).__name__}."
                    )
                raw_array = np.asarray(raw_indices).reshape(-1)
                if raw_array.size == 0:
                    continue
                try:
                    numeric_indices = raw_array.astype(float)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RuntimeError(
                        f"NeuroKit2 artifact class {key!r} contains "
                        "non-numeric indices."
                    ) from exc
                if (
                    np.any(~np.isfinite(numeric_indices))
                    or np.any(numeric_indices != np.floor(numeric_indices))
                ):
                    raise RuntimeError(
                        f"NeuroKit2 artifact class {key!r} contains invalid "
                        "peak indices."
                    )
                peak_indices = numeric_indices.astype(np.int64)
                if np.any(
                    (peak_indices < 0) | (peak_indices >= len(peaks_idx))
                ):
                    raise RuntimeError(
                        f"NeuroKit2 artifact class {key!r} contains "
                        "out-of-range peak indices."
                    )

                for peak_index in peak_indices:
                    # rr[j] spans peak[j-1] -> peak[j], corresponding to
                    # local interval j-1. NeuroKit2 fabricates rr[0] from the
                    # mean of later intervals, so j=0 has no observed interval
                    # counterpart and must not be attributed to row 0.
                    if int(peak_index) == 0:
                        continue
                    preceding_local = int(peak_index) - 1
                    if preceding_local < len(run_positions):
                        mask[run_positions[preceding_local]] = True
                    if key in {"ectopic", "extra", "longshort"}:
                        following_local = int(peak_index)
                        if following_local < len(run_positions):
                            mask[run_positions[following_local]] = True

        return mask
    except ImportError:
        raise ImportError(
            "NeuroKit2 is required for the 'nk2_rr_fix' detection method but "
            "is not installed.  Install it with:  pip install neurokit2  — or "
            "choose a different detection method (mad, zscore, boxplot, hampel)."
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"NeuroKit2 signal_fixpeaks failed: {exc}.  Please check your "
            f"NeuroKit2 installation or choose a different detection method."
        ) from exc


def detect_local_trend(
    values: np.ndarray,
    window: int,
    threshold: float,
) -> np.ndarray:
    """Trend-following residual detector (local trend + residual MAD).

    This research heuristic is designed to reduce sensitivity to slow local
    trends before applying residual-based rules. It can also remove real
    physiological structure or create edge effects, so its behavior must be
    evaluated for the study rather than treated as an accuracy improvement.

        x(t) = m(t) + ε(t)

    where m(t) is the rolling-median local trend and ε(t) is the residual.
    Outliers are detected on the *residuals* r = x − m̂(t), not on the raw
    values. Slowly varying components tend to enter m̂(t), while abrupt
    deviations tend to enter the residual; this is an algorithmic tendency,
    not a validated separation of physiology from artifact.

    Algorithm (a custom rolling-median adaptation; Berntson et al. 1990 and
    Lipponen & Tarvainen 2019 use different successive-difference methods and
    do not validate this implementation):

    1. **Local trend**: rolling median m̂(t) with the configured window.
       Rolling median is local-constant and robust (cf. Berntson 1990's use
       of immediately surrounding intervals rather than the epoch mean).
    2. **Residuals**: r(t) = x(t) − m̂(t). Residuals contain everything not
       represented by the selected rolling median, including noise, artifact,
       physiological variation, and trend-estimation error.
    3. **Global MAD of residuals**: MAD is estimated once from the full-
       recording residuals. Stationarity is not assumed or established by
       detrending; using one global scale is an explicit heuristic.
       Scale: |r| > threshold × 1.4826 × MAD(r).
    4. **Rate-of-change gate** (most directly analogous to Berntson 1990
       Criterion 2): single-beat spikes and collapses are additionally flagged
       when both the step *into* and the step *out of* a point in the
       **residual** series exceed threshold × 1.4826 × MAD of residual
       differences. Residual differences reduce the direct contribution of the
       fitted trend but are not guaranteed to be trend-independent.

    Parameters
    ----------
    values : np.ndarray
        Input signal (raw beat-to-beat scalar — IBI, SV, BP, etc.).
    window : int
        Rolling window size (samples) for trend estimation.  Larger → smoother
        trend (coarser phasic tracking); smaller → tighter tracking (removes
        fewer genuine phasic events).
    threshold : float
        Sensitivity multiplier k. Under an ideal fixed Gaussian distribution,
        ±3 population SD contains about 99.7%; rolling estimation,
        autocorrelation, nonstationarity, and MAD scaling invalidate treating
        that percentage as an expected flag rate here. Lower is stricter.

    Notes
    -----
    **Design assumption — noise >> per-sample slope**: The rolling-median
    trend estimator is well-conditioned only when the signal's beat-to-beat
    noise (e.g., HRV) is substantially larger than the per-beat directional
    drift.  When the opposite holds (steep monotone ramp with tiny jitter)
    the rolling median tracks the signal so closely that residuals collapse
    to near zero, causing the zero-MAD fallback or pathological edge-effect
    flagging. A ``UserWarning`` is raised if the residual MAD falls below 1%
    of the signal IQR. That threshold is an operational warning rule, not a
    validated adequacy test.

    **Literature note**: Berntson et al. (1990) and Lipponen & Tarvainen
    (2019) both use *successive differences* (dRR) rather than rolling-
    median trend removal — neither paper directly describes this algorithm.
    This implementation draws the *spirit* of their local-context approach
    (compare each beat to its immediate neighbours) but replaces the
    difference-based reference with a rolling-median trend in order to
    handle signals with slow phasic drift.  The rate-of-change gate (Step 4)
    is the component most directly analogous to Berntson's Criterion 2.

    References
    ----------
    Berntson, G. G., Quigley, K. S., Jang, J. F., & Boysen, S. T. (1990).
        Psychophysiology, 27(5), 586–598.  doi:10.1111/j.1469-8986.1990.tb01982.x
    Lipponen, J. A., & Tarvainen, M. P. (2019).
        J. Med. Eng. Technol., 43(3), 173–181.  doi:10.1080/03091902.2019.1640306

    Returns
    -------
    np.ndarray
        Boolean mask (``True`` = outlier).
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")
    window = max(3, window)
    if window % 2 == 0:
        window += 1
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n < 3:
        return np.zeros(n, dtype=bool)

    # ── Step 1: Robust local trend via rolling median ─────────────────
    local_trend, _ = _rolling_median_and_mad(values, window)

    # ── Step 2: Residuals from local trend ───────────────────────────
    residuals = values.astype(np.float64) - local_trend

    # ── Step 3: Global MAD of residuals ──────────────────────────────
    finite_res = residuals[np.isfinite(residuals)]
    if finite_res.size < 3:
        return np.zeros(n, dtype=bool)
    res_median = float(np.median(finite_res))
    res_mad = float(np.median(np.abs(finite_res - res_median)))
    scaled_mad = res_mad * MAD_CONSISTENCY_CONSTANT

    # Pathological-regime guard: warn when the rolling median tracks the signal
    # so closely that residuals collapse (per-sample slope >> noise).  Real
    # physiological sequences always have noise >> slope, so this should never
    # fire in production.
    finite_vals = values[np.isfinite(values)]
    if finite_vals.size >= 4:
        val_iqr = float(np.percentile(finite_vals, 75) - np.percentile(finite_vals, 25))
        if val_iqr > 0 and scaled_mad < val_iqr * 0.01:
            import warnings
            warnings.warn(
                f"detect_local_trend: residual MAD ({scaled_mad:.3g}) is less than 1% of "
                f"the signal IQR ({val_iqr:.3g}). The rolling-median trend estimator may be "
                f"tracking the signal too closely (per-sample slope >> noise). This method "
                f"is designed for beat-to-beat sequences where noise dominates the per-beat "
                f"slope. Results may be unreliable.",
                UserWarning,
                stacklevel=2,
            )

    if scaled_mad <= 1e-12:
        zero_floor = zero_variability_deviation_floor(values, threshold)
        return (np.abs(residuals) > zero_floor).astype(bool)

    with np.errstate(invalid="ignore"):
        mask = (np.abs(residuals) > threshold * scaled_mad).astype(bool)

    # ── Step 4: Rate-of-change gate on detrended residuals ───────────────
    # Flag isolated single-beat spikes / collapses: large step IN *and*
    # large step OUT of the same point in the residual series (Berntson 1990
    # criterion 2).  Using residual diffs keeps the gate trend-agnostic: on a
    # trending signal the raw-diff approach can miss spikes whose recovery
    # magnitude is partially cancelled by the trend slope.
    residual_diffs = np.diff(residuals)
    finite_rdiffs = residual_diffs[np.isfinite(residual_diffs)]
    if finite_rdiffs.size >= 3:
        rdiff_median = float(np.median(finite_rdiffs))
        rdiff_mad = float(np.median(np.abs(finite_rdiffs - rdiff_median)))
        rdiff_scaled = rdiff_mad * MAD_CONSISTENCY_CONSTANT
        if rdiff_scaled > 1e-12:
            with np.errstate(invalid="ignore"):
                large_step = np.abs(residual_diffs) > threshold * rdiff_scaled
                opposite_sign = (
                    np.signbit(residual_diffs[:-1])
                    != np.signbit(residual_diffs[1:])
                )
            spike_mask = np.zeros(n, dtype=bool)
            spike_mask[1:-1] = large_step[:-1] & large_step[1:] & opposite_sign
            mask = mask | spike_mask

    return mask


def _compute_trend(values: np.ndarray, window: int) -> np.ndarray:
    """Rolling-median trend for detrend pre-processing."""
    trend, _ = _rolling_median_and_mad(values, window)
    return trend


# Dispatch table
_DETECTION_DISPATCH = {
    "mad": detect_mad,
    "zscore": detect_zscore,
    "boxplot": detect_boxplot,
    "hampel": detect_hampel,
    "nk2_sd": detect_nk2_sd,
    "nk2_rr_fix": detect_nk2_rr_fix,
}


def _resolve_detection_fn(method: Any, signal_id: str) -> Any:
    try:
        detect_fn = _DETECTION_DISPATCH.get(method)
    except TypeError:
        detect_fn = None
    if detect_fn is None:
        raise ValueError(
            f"Unknown detection method '{method}' for signal "
            f"'{signal_id}'.  Available methods: "
            f"{sorted(_DETECTION_DISPATCH.keys())}."
        )
    return detect_fn


def _validate_windowed_settings(settings: dict[str, Any]) -> None:
    """Validate before empty-data returns and envelope cache lookups."""
    if settings["method"] not in _WINDOWED_ENVELOPE_METHODS:
        return
    detrend = settings.get("use_detrend", False)
    if not isinstance(detrend, (bool, np.bool_)):
        raise ValueError("use_detrend must be a boolean.")
    parameters = {"threshold": settings["threshold"], "window": settings["window"]}
    if detrend:
        parameters["detrend_window"] = settings.get("detrend_window", 100)
    for key, value in parameters.items():
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (float, int, np.floating, np.integer))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be positive and finite, got {value!r}.")
        if key != "threshold" and settings["window_unit"] == "samples" and int(value) != value:
            raise ValueError(f"{key} must be a whole number of samples, got {value!r}.")


# ------------------------------------------------------------------
# Main detection API
# ------------------------------------------------------------------


@dataclass
class SignalSeriesDetectionResult:
    """Result of outlier detection on a single signal.

    Attributes
    ----------
    signal : SignalSeries
        Updated signal with ``y_cleaned`` and ``outlier_flags`` set.
    burden : dict[str, float]
        Artifact burden statistics.
    comparison_masks : dict[str, np.ndarray]
        Named boolean masks for display (unchanged, new_outlier, etc.).
    """

    signal: SignalSeries
    burden: dict[str, float]
    comparison_masks: dict[str, np.ndarray]

    def get_envelope(self, settings: dict[str, Any]) -> dict[str, np.ndarray]:
        return compute_detection_envelope(self.signal, settings)


def compute_detection_mask(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> np.ndarray:
    """Return the outlier mask produced by *settings* without mutating signal.

    This is used by display integrity checks so the plotted detector envelope
    can be compared against the actual current detector decision instead of a
    stale/manual exclusion state.
    """
    sig = signal.readonly_copy()
    _required_keys = ("method", "window", "threshold", "filter", "window_unit")
    _missing = [k for k in _required_keys if k not in settings]
    if _missing:
        raise ValueError(
            f"Detection settings for signal '{signal.signal_id}' are missing "
            f"required keys: {_missing}.  All detection parameters must be "
            f"supplied explicitly — silent fallback to defaults is not allowed."
        )

    method = settings["method"]
    window_raw = settings["window"]
    threshold = settings["threshold"]
    filter_type = settings["filter"]
    window_unit = settings["window_unit"]
    detect_fn = _resolve_detection_fn(method, signal.signal_id)
    _validate_windowed_settings(settings)

    _validate_time_axis_matches_declared_sampling_rate(
        sig,
        context=(
            "Detection pre-filtering"
            if filter_type not in (None, "none")
            else "Detection"
        ),
        require_uniform=filter_type not in (None, "none"),
    )

    if np.all(np.isnan(sig.y_original)):
        return np.zeros(len(sig.y_original), dtype=bool)

    if method in _WINDOWED_ENVELOPE_METHODS:
        trace = _compute_windowed_detection_trace(sig, settings)
        return np.asarray(trace["mask"], dtype=bool).reshape(-1)

    window = convert_window_unit(window_raw, window_unit, sig.x_time_sec)
    filtered_values = apply_prefilter(sig.y_original, filter_type, sig.x_time_sec)

    use_detrend = settings.get("use_detrend", False)
    if use_detrend and method not in ("nk2_sd", "nk2_rr_fix"):
        dw_raw = settings.get("detrend_window", 100)
        dw = convert_window_unit(dw_raw, window_unit, sig.x_time_sec)
        dw = max(3, dw)
        if dw % 2 == 0:
            dw += 1
        trend_arr = _compute_trend(filtered_values, dw)
        filtered_values = filtered_values - trend_arr

    if method == "nk2_rr_fix":
        min_ibi_ms, max_ibi_ms = _ibi_bounds_from_signal_metadata(sig)
        outlier_mask = detect_fn(
            sig.y_original,
            min_ibi_ms=min_ibi_ms,
            max_ibi_ms=max_ibi_ms,
        )
    elif method == "nk2_sd":
        outlier_mask = detect_fn(sig.y_original)
    else:
        outlier_mask = detect_fn(filtered_values, window, threshold)
    return np.asarray(outlier_mask, dtype=bool).reshape(-1)


def detect_signal_series(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> SignalSeriesDetectionResult:
    """Run outlier detection on a single SignalSeries.

    Parameters
    ----------
    signal : SignalSeries
        Input signal (copied before mutation; the original is not mutated).
    settings : dict
        Detection settings with keys: ``method``, ``window``,
        ``threshold``, ``filter``, ``window_unit``.

    Returns
    -------
    SignalSeriesDetectionResult
    """
    sig = signal.readonly_copy()
    # A previous single-session review is downstream output. A fresh detection
    # starts from the original CSV and its ingest metadata.
    sig.metadata.pop("finapres_processing", None)
    scope = provenance_scope(sig)
    chain = diag.provenance.get_chain(
        sig.signal_id,
        scope=scope,
    )
    upstream_stage = (
        "tier1"
        if "tier1" in chain
        else "ingest"
        if "ingest" in chain
        else None
    )
    if upstream_stage is not None:
        diag.provenance.verify_input(
            "detection",
            upstream_stage,
            sig.signal_id,
            raw_signal_payload(sig),
            scope=scope,
            raise_on_mismatch=scope is not None,
        )
    elif scope is not None:
        diag.event("provenance.missing_upstream", {
            "from_stage": "ingest_or_tier1",
            "to_stage": "detection",
            "signal_id": sig.signal_id,
            "scope": scope,
        }, level="error")
        raise RuntimeError(
            f"Scoped signal '{scope}::{sig.signal_id}' has no canonical "
            "ingest or Tier 1 provenance anchor. Detection was blocked."
        )
    # Detection rebuilds y_cleaned/outlier_flags from y_original.  Any
    # interpolation mask on the input belongs to an older post-detection pass
    # and must not be carried into the fresh detection result.
    sig.interpolation_eligible_mask = None
    diag.event("detection.started", {"signal_id": sig.signal_id})
    _required_keys = ("method", "window", "threshold", "filter", "window_unit")
    _missing = [k for k in _required_keys if k not in settings]
    if _missing:
        raise ValueError(
            f"Detection settings for signal '{signal.signal_id}' are missing "
            f"required keys: {_missing}.  All detection parameters must be "
            f"supplied explicitly — silent fallback to defaults is not allowed."
        )

    diag.event("detection.config", {
        "signal_id": signal.signal_id,
        "method": settings.get("method"),
        "window": settings.get("window"),
        "threshold": settings.get("threshold"),
        "filter": settings.get("filter"),
        "window_unit": settings.get("window_unit"),
        "interpolation": settings.get("interpolation", "none"),
        "max_gap_sec": settings.get("max_gap_sec"),
        "max_gap_beats": settings.get("max_gap_beats"),
        "use_detrend": settings.get("use_detrend", False),
        "detrend_window": settings.get("detrend_window", 100),
        "n_points": len(sig.y_original),
    })
    method = settings["method"]
    window_raw = settings["window"]
    threshold = settings["threshold"]
    filter_type = settings["filter"]
    _resolve_detection_fn(method, signal.signal_id)
    _validate_windowed_settings(settings)

    if filter_type not in (None, "none"):
        _validate_time_axis_matches_declared_sampling_rate(
            sig,
            context="Detection pre-filtering",
        )

    # All-NaN signal check: warn and return early with 0% burden
    if np.all(np.isnan(sig.y_original)):
        import warnings
        warnings.warn(
            f"Signal '{signal.signal_id}' contains all NaN values. "
            f"Detection cannot produce meaningful results.",
            stacklevel=2,
        )
        logger.warning(
            "Signal '%s' is all-NaN — detection skipped, returning "
            "0%% burden.", signal.signal_id,
        )
        diag.branch("decision.early_return", {
            "location": "detection.py:detect_signal_series",
            "reason": "all-NaN signal",
            "signal_id": signal.signal_id,
            "return_value_summary": "0% burden, empty outlier flags",
        })
        sig.y_cleaned = sig.y_original.copy()
        sig.detection_outlier_flags = np.zeros(len(sig.y_original), dtype=bool)
        sig.outlier_flags = sig.detection_outlier_flags.copy()
        diag.event("detection.pass_complete", {
            "signal_id": signal.signal_id,
            "method": method,
            "n_outliers": 0, "outlier_pct": 0.0,
            "n_points": len(sig.y_original),
            "early_return": "all_nan",
        })
        diag.provenance.record_output(
            "detection",
            signal.signal_id,
            transformed_signal_payload(sig),
            scope=scope,
        )
        diag.checkpoint("data.nan_inf_audit", {
            "stage": "detection", "signal_id": signal.signal_id,
            "n_nan": len(sig.y_original),  # all-NaN
            "n_inf": 0,
        })
        return SignalSeriesDetectionResult(
            signal=sig,
            burden={
                "pct_removed": 0.0,
                "pct_interpolated": 0.0,
                "max_gap_sec": 0.0,
                "max_gap_beats": 0,
            },
            comparison_masks={},
        )

    # detection method operates on residuals r(t) = x(t) - m̂(t) rather than
    if method in ("nk2_sd", "nk2_rr_fix"):
        # NK2 methods use their own internal parameters and assume raw
        # IBI values — pre-filtering would alter magnitudes and break
        # their internal peak reconstruction / z-score logic.
        logger.info(
            "Method '%s' uses internal parameters; user-configured "
            "window=%s and threshold=%s are not applied.",
            method, window_raw, threshold,
        )
    outlier_mask = compute_detection_mask(sig, settings)

    # Build cleaned signal
    y_cleaned = sig.y_original.copy()
    y_cleaned[outlier_mask] = np.nan

    sig.y_cleaned = y_cleaned
    sig.detection_outlier_flags = outlier_mask.copy()
    sig.outlier_flags = outlier_mask.copy()

    # Comparison masks: original values vs cleaned values (per spec Section 9)
    comparison_masks = compute_correction_display_masks(sig.y_original, y_cleaned)

    burden = compute_artifact_burden(sig.y_original, y_cleaned, sig.x_time_sec)

    # Diagnostic: log detection results
    n_outliers = int(np.sum(outlier_mask))
    n_points = len(outlier_mask)
    outlier_pct = round(n_outliers / n_points * 100, 3) if n_points > 0 else 0
    finite_cleaned = y_cleaned[np.isfinite(y_cleaned)]
    diag.event("detection.outliers_found", {
        "signal_id": signal.signal_id,
        "n_outliers": n_outliers,
        "outlier_pct": outlier_pct,
        "n_points": n_points,
        "outlier_values_sample": [
            float(sig.y_original[i])
            for i in np.where(outlier_mask)[0][:10]
        ],
    })
    diag.event("detection.pass_complete", {
        "signal_id": signal.signal_id,
        "method": method,
        "n_outliers": n_outliers,
        "outlier_pct": outlier_pct,
        "n_points": n_points,
        "y_cleaned_stats": {
            "min": float(np.min(finite_cleaned)) if finite_cleaned.size else None,
            "max": float(np.max(finite_cleaned)) if finite_cleaned.size else None,
            "mean": float(np.mean(finite_cleaned)) if finite_cleaned.size else None,
            "std": float(np.std(finite_cleaned)) if finite_cleaned.size else None,
            "n_nan": int(np.sum(np.isnan(y_cleaned))),
            "n_inf": int(np.sum(np.isinf(y_cleaned))),
        },
    })

    # Anomaly + invariant checks
    diag.anomalies.check_detection(signal.signal_id, n_points, n_outliers)
    diag.invariants.check_no_inf(
        "detection", signal.signal_id, y_cleaned, "y_cleaned")
    diag.invariants.check_output_length(
        "detect_signal_series", len(sig.y_original), len(y_cleaned))
    diag.checkpoint("data.nan_inf_audit", {
        "stage": "detection", "signal_id": signal.signal_id,
        "n_nan": int(np.sum(np.isnan(y_cleaned))),
        "n_inf": int(np.sum(np.isinf(y_cleaned))),
    })

    # Provenance
    diag.provenance.record_output(
        "detection",
        signal.signal_id,
        transformed_signal_payload(sig),
        scope=scope,
    )

    return SignalSeriesDetectionResult(
        signal=sig,
        burden=burden,
        comparison_masks=comparison_masks,
    )


def _array_fingerprint(values: np.ndarray) -> tuple:
    """Fingerprint an array for cache keying.

    Uses a content hash to avoid collisions between signals with
    matching endpoints but different interior values.
    """
    import hashlib
    n = len(values)
    if n == 0:
        return (0,)
    data_hash = hashlib.sha256(values.tobytes()).hexdigest()[:16]
    return (n, data_hash)


def _build_detection_envelope_cache_key(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> tuple[Any, ...]:
    return (
        _array_fingerprint(signal.y_original),
        _array_fingerprint(signal.x_time_sec),
        settings["method"],
        settings["window"],
        settings["threshold"],
        settings["window_unit"],
        settings.get("filter", "none"),
        settings.get("use_detrend", False),
        settings.get("detrend_window", 100),
    )


_WINDOWED_ENVELOPE_METHODS = ("mad", "hampel", "zscore", "boxplot")


def _compute_windowed_detection_trace(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Return mask and envelope from the same local-statistics trace."""
    _required_keys = ("method", "window", "threshold", "window_unit")
    _missing = [k for k in _required_keys if k not in settings]
    if _missing:
        raise ValueError(
            f"Detection settings are missing required keys: {_missing}.  "
            "All parameters must be supplied explicitly."
        )

    method = settings["method"]
    if method not in _WINDOWED_ENVELOPE_METHODS:
        raise ValueError(
            f"Detection method '{method}' does not support envelope "
            f"computation.  Methods with envelope support: "
            f"mad, hampel, zscore, boxplot."
        )

    threshold = float(settings["threshold"])
    if threshold <= 0:
        raise ValueError(f"threshold must be positive, got {threshold}")

    window_unit = settings["window_unit"]
    filter_type = settings.get("filter", "none")
    if filter_type not in (None, "none"):
        _validate_time_axis_matches_declared_sampling_rate(
            signal,
            context="Detection pre-filtering",
        )

    is_time_window = window_unit == "time"
    window = convert_window_unit(
        settings["window"],
        window_unit,
        signal.x_time_sec,
    )
    if not is_time_window and method in ("mad", "hampel") and window % 2 == 0:
        window += 1
    expected_window_samples = (
        _expected_time_window_samples(signal.x_time_sec, settings["window"])
        if is_time_window
        else window
    )

    values = apply_prefilter(signal.y_original, filter_type, signal.x_time_sec)
    nan_mask = np.isnan(values)
    offset = np.zeros(len(values), dtype=np.float64)
    decision_values = values
    zero_floor = zero_variability_deviation_floor(values, threshold)

    # ── Detrend path ──────────────────────────────────────────────────
    # When detrending is enabled the center of the envelope IS the trend
    # m̂(t) (``offset``).  Decisions are taken on the residuals
    # r(t) = x(t) - m̂(t), and the band is shifted back into original-signal
    # space by adding m̂(t).  This keeps the plotted bands following the
    # trend rather than sitting on the flat window center.
    if settings.get("use_detrend", False):
        detrend_window = settings.get("detrend_window", 100)
        if is_time_window:
            offset = _time_centered_rolling(
                values,
                signal.x_time_sec,
                detrend_window,
            ).median().to_numpy()
        else:
            dw = convert_window_unit(
                detrend_window,
                window_unit,
                signal.x_time_sec,
            )
            dw = max(3, dw)
            if dw % 2 == 0:
                dw += 1
            offset = _compute_trend(values, dw)
        decision_values = values - offset

    if method in ("mad", "hampel"):
        if is_time_window:
            rolling = _time_centered_rolling(
                decision_values,
                signal.x_time_sec,
                settings["window"],
            )
            decision_center = rolling.median().to_numpy()
            rolling_mad = rolling.apply(
                _nanmad_1d_no_warning,
                raw=True,
            ).to_numpy()
            valid_counts = rolling.count().to_numpy(dtype=np.int64)
        else:
            decision_center, rolling_mad = _rolling_median_and_mad(
                decision_values,
                window,
            )
            valid_counts = _rolling_valid_counts(decision_values, window)
        enough = valid_counts >= _minimum_valid_count(expected_window_samples)
        finite_decision = np.isfinite(decision_values)
        scaled_mad = rolling_mad * MAD_CONSISTENCY_CONSTANT
        band = np.where(
            enough & (scaled_mad > 1e-12),
            threshold * scaled_mad,
            np.where(enough & np.isfinite(scaled_mad), zero_floor, np.nan),
        )
        deviation = np.abs(decision_values - decision_center)
        with np.errstate(invalid="ignore"):
            outlier = (
                enough
                & finite_decision
                & (scaled_mad > 1e-12)
                & (deviation > (threshold * scaled_mad))
            )
        if method == "mad":
            mask = np.where(np.isfinite(outlier), outlier, False).astype(bool)
            zero_mad = enough & finite_decision & (scaled_mad <= 1e-12)
            if np.any(zero_mad):
                mask |= zero_mad & (deviation > zero_floor)
            mask |= np.isinf(decision_values)
        else:
            with np.errstate(invalid="ignore"):
                zero_mad = (
                    enough
                    & finite_decision
                    & (scaled_mad <= 1e-12)
                    & (deviation > zero_floor)
                )
                outlier = outlier | zero_mad
            inf_mask = np.isinf(decision_values)
            mask = np.where(
                enough & finite_decision & np.isfinite(decision_center),
                outlier,
                False,
            )
            mask = (mask | inf_mask).astype(bool)
        center = offset + decision_center
        lower = center - band
        upper = center + band
        center = np.where(enough, center, np.nan)

    elif method == "zscore":
        if is_time_window:
            rolling = _time_centered_rolling(
                decision_values,
                signal.x_time_sec,
                settings["window"],
            )
            decision_center = rolling.mean().to_numpy()
            rolling_std = rolling.std(ddof=1).to_numpy()
            valid_counts = rolling.count().to_numpy(dtype=np.int64)
        else:
            series = pd.Series(decision_values, dtype=np.float64)
            decision_center = series.rolling(
                window=window,
                center=True,
                min_periods=1,
            ).mean().to_numpy()
            rolling_std = series.rolling(
                window=window,
                center=True,
                min_periods=1,
            ).std(ddof=1).to_numpy()
            valid_counts = series.rolling(
                window=window,
                center=True,
                min_periods=1,
            ).count().to_numpy(dtype=np.int64)
        enough = valid_counts >= _minimum_valid_count(expected_window_samples)
        finite_decision = np.isfinite(decision_values)
        band = np.where(
            enough & ((rolling_std <= 1e-12) | ~np.isfinite(rolling_std)),
            zero_floor,
            np.where(enough, threshold * rolling_std, np.nan),
        )
        deviation = np.abs(decision_values - decision_center)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = deviation / rolling_std
        mask = np.where(
            enough & finite_decision & np.isfinite(z),
            z > threshold,
            False,
        )
        zero_or_underdetermined = (
            enough
            & finite_decision
            & ((rolling_std <= 1e-12) | ~np.isfinite(rolling_std))
        )
        if np.any(zero_or_underdetermined):
            mask = mask | (
                zero_or_underdetermined & (deviation > zero_floor)
            )
        mask = (mask | np.isinf(decision_values)).astype(bool)
        center = offset + decision_center
        lower = center - band
        upper = center + band
        center = np.where(enough, center, np.nan)

    else:  # boxplot
        if is_time_window:
            rolling = _time_centered_rolling(
                decision_values,
                signal.x_time_sec,
                settings["window"],
            )
            q1 = rolling.quantile(0.25).to_numpy()
            q3 = rolling.quantile(0.75).to_numpy()
            decision_center = rolling.median().to_numpy()
            valid_counts = rolling.count().to_numpy(dtype=np.int64)
        else:
            series = pd.Series(decision_values, dtype=np.float64)
            q1 = series.rolling(
                window=window,
                center=True,
                min_periods=3,
            ).quantile(0.25).to_numpy()
            q3 = series.rolling(
                window=window,
                center=True,
                min_periods=3,
            ).quantile(0.75).to_numpy()
            decision_center = series.rolling(
                window=window,
                center=True,
                min_periods=3,
            ).median().to_numpy()
            valid_counts = series.rolling(
                window=window,
                center=True,
                min_periods=1,
            ).count().to_numpy(dtype=np.int64)
        enough = valid_counts >= _minimum_valid_count(expected_window_samples)
        iqr = q3 - q1
        lower_decision = q1 - threshold * iqr
        upper_decision = q3 + threshold * iqr
        with np.errstate(invalid="ignore"):
            outlier = (
                (decision_values < lower_decision)
                | (decision_values > upper_decision)
            )
        inf_mask = np.isinf(decision_values)
        mask = np.where(
            enough & np.isfinite(decision_values) & np.isfinite(lower_decision),
            outlier,
            False,
        )
        mask = (mask | inf_mask).astype(bool)
        band_valid = (
            enough
            & np.isfinite(lower_decision)
            & np.isfinite(upper_decision)
            & np.isfinite(decision_center)
        )
        center = np.where(enough, offset + decision_center, np.nan)
        lower = np.where(band_valid, offset + lower_decision, np.nan)
        upper = np.where(band_valid, offset + upper_decision, np.nan)

    lower[nan_mask] = np.nan
    upper[nan_mask] = np.nan
    center[nan_mask] = np.nan
    return {
        "center": center,
        "lower": lower,
        "upper": upper,
        "mask": np.asarray(mask, dtype=bool).reshape(-1),
    }


def _compute_detection_envelope_uncached(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute the detection envelope and mask from the shared trace.

    Returns
    -------
    dict
        Keys: ``"center"``, ``"lower"``, ``"upper"``, ``"mask"`` — each a
        numpy array.
    """
    return _compute_windowed_detection_trace(signal, settings)


def compute_detection_envelope(
    signal: SignalSeries,
    settings: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Compute the detection envelope (center, lower, upper) for visualisation.

    Returns
    -------
    dict
        Keys: ``"center"``, ``"lower"``, ``"upper"`` â€” each a numpy array.
    """
    _required_keys = ("method", "window", "threshold", "window_unit")
    _missing = [k for k in _required_keys if k not in settings]
    if _missing:
        raise ValueError(
            f"Detection envelope settings are missing required keys: "
            f"{_missing}.  All parameters must be supplied explicitly."
        )

    _validate_windowed_settings(settings)
    key = _build_detection_envelope_cache_key(signal, settings)
    cached = signal._detection_envelope_cache.get(key)
    if cached is not None:
        signal._detection_envelope_cache.move_to_end(key)
        return cached

    env = _compute_detection_envelope_uncached(signal, settings)
    signal._detection_envelope_cache[key] = env
    signal._detection_envelope_cache.move_to_end(key)
    while len(signal._detection_envelope_cache) > _DETECTION_ENVELOPE_CACHE_MAX_ENTRIES:
        signal._detection_envelope_cache.popitem(last=False)
    return env


def compute_artifact_burden(
    orig: np.ndarray,
    cleaned: np.ndarray,
    time_index: np.ndarray,
) -> dict[str, float]:
    """Compute artifact burden statistics.

    Returns
    -------
    dict
        Keys: ``pct_removed``, ``pct_interpolated``, ``max_gap_sec``,
        ``max_gap_beats``.
    """
    n_total = len(orig)
    if n_total == 0:
        return {
            "pct_removed": 0.0,
            "pct_interpolated": 0.0,
            "max_gap_sec": 0.0,
            "max_gap_beats": 0,
        }

    orig_finite_mask = np.isfinite(orig)
    n_orig_finite = int(np.sum(orig_finite_mask))

    removed_mask = np.isnan(cleaned) & orig_finite_mask
    n_removed = int(np.sum(removed_mask))
    pct_removed = (n_removed / n_orig_finite * 100.0) if n_orig_finite > 0 else 0.0

    # pct_interpolated: % of originally-NaN values now filled (spec Section 10)
    interpolated_mask = np.isnan(orig) & np.isfinite(cleaned)
    n_interpolated = int(np.sum(interpolated_mask))
    n_orig_nan = int(np.sum(np.isnan(orig)))
    pct_interpolated = (n_interpolated / n_orig_nan * 100.0) if n_orig_nan > 0 else 0.0

    # Max gap computation (vectorised run-length encoding)
    max_gap_sec = 0.0
    max_gap_beats = 0
    if n_removed > 0:
        # Find gap boundaries using diff on the boolean mask
        padded = np.concatenate(([False], removed_mask, [False]))
        diff_mask = np.diff(padded.astype(np.int16))
        gap_starts = np.where(diff_mask == 1)[0]
        gap_ends = np.where(diff_mask == -1)[0]

        gap_lengths = gap_ends - gap_starts
        max_gap_beats = int(np.max(gap_lengths))

        n_time = len(time_index)
        if n_time > 0:
            t_start_idx = np.minimum(gap_starts, n_time - 1)
            t_end_idx = np.minimum(gap_ends, n_time) - 1
            t_end_idx = np.maximum(t_end_idx, t_start_idx)
            gap_secs = time_index[t_end_idx] - time_index[t_start_idx]
            valid_gap_secs = gap_secs[np.isfinite(gap_secs) & (gap_secs >= 0.0)]
            if len(valid_gap_secs) > 0:
                max_gap_sec = float(np.max(valid_gap_secs))

    return {
        "pct_removed": round(pct_removed, 4),
        "pct_interpolated": round(pct_interpolated, 4),
        "max_gap_sec": round(max_gap_sec, 4),
        "max_gap_beats": int(max_gap_beats),
    }


def compute_correction_display_masks(
    reference: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute five display masks comparing original (reference) and cleaned (candidate) values.

    Per spec Section 9:

    Returns
    -------
    dict
        Keys:
        - ``"reference_valid_mask"`` — original was finite.
        - ``"candidate_valid_mask"`` — cleaned is finite.
        - ``"excluded_original_mask"`` — original was finite, cleaned is NaN (removed).
        - ``"changed_from_reference_mask"`` — value changed (not just NaN→NaN).
        - ``"filled_from_reference_nan_mask"`` — original was NaN, now finite (interpolated).
    """
    ref_valid = np.isfinite(reference)
    cand_valid = np.isfinite(candidate)

    excluded = ref_valid & ~cand_valid
    filled = ~ref_valid & cand_valid

    # Changed: both finite but different values, OR one is NaN and the other isn't
    both_finite = ref_valid & cand_valid
    changed = np.zeros(len(reference), dtype=bool)
    if both_finite.any():
        changed[both_finite] = reference[both_finite] != candidate[both_finite]
    changed |= excluded | filled

    return {
        "reference_valid_mask": ref_valid,
        "candidate_valid_mask": cand_valid,
        "excluded_original_mask": excluded,
        "changed_from_reference_mask": changed,
        "filled_from_reference_nan_mask": filled,
    }
