"""
Segment statistics computations for beat-to-beat hemodynamic data.

Covers blood-pressure variability (time and frequency domain),
pulse-rate variability (time, frequency, nonlinear), stationarity
testing, contiguous-run detection, and block-bootstrap confidence
intervals.

Literature basis
----------------
- Task Force of ESC/NASPE (1996). Heart rate variability: standards of
  measurement, physiological interpretation and clinical use.
  *Circulation*, 93(5), 1043-1065.
- Mena et al. (2005). A reliable index for the prognostic significance
  of blood pressure variability. *J Hypertens*, 23(3), 505-511.
- Brennan et al. (2001). Do existing measures of Poincare plot geometry
  reflect nonlinear features of heart rate variability? *IEEE Trans
  Biomed Eng*, 48(11), 1342-1347.
- Richman & Moorman (2000). Physiological time-series analysis using
  approximate entropy and sample entropy. *Am J Physiol Heart Circ
  Physiol*, 278(6), H2039-H2049.
- Yentes et al. (2013). The appropriate use of approximate entropy and
  sample entropy with short data sets. *Ann Biomed Eng*, 41(2), 349-365.
- Schwert (1989). Tests for unit roots: a Monte Carlo investigation.
  *J Business & Economic Statistics*, 7(2), 147-159.
- Hall, Horowitz & Jing (1995). On blocking rules for the bootstrap
  with dependent data. *Biometrika*, 82(3), 561-574.
- Shaffer & Ginsberg (2017). An overview of heart rate variability
  metrics and norms. *Front Public Health*, 5, 258.
- Stauss & Rarick (2011). The error in calculating mean heart rate as
  the arithmetic average of beat-by-beat heart rate values. *Open
  Hypertension Journal*, 4, 33-36.
- Tarvainen et al. (2002). An advanced detrending method with
  application to HRV analysis. *IEEE Trans Biomed Eng*, 49(2), 172-175.
"""

from __future__ import annotations

import logging
import warnings
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)

from nova_services.diagnostic_recorder import diag

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy import integrate as sp_integrate
from scipy import interpolate as sp_interpolate

from nova_research.config import MAD_CONSISTENCY_CONSTANT
from nova_research.intervals import time_difference_error_sec
from nova_research.pipeline_constants import (
    IBI_MIN_MS, IBI_MAX_MS,
    WELCH_NPERSEG, WELCH_NOVERLAP, FS_RESAMPLE_HZ,
    PRV_VLF_BAND_HZ, BPV_VLF_BAND_HZ, LF_BAND_HZ, HF_BAND_HZ,
    BPV_HF_BAND_HZ,
    SPECTRAL_MIN_COVERAGE_PCT, SPECTRAL_MAX_INTERPOLATION_GAP_SEC,
    PRV_ENTROPY_MIN_INTERVALS,
    DFA_ALPHA1_MIN, DFA_ALPHA1_MAX,
    DFA_ALPHA2_MIN, DFA_ALPHA2_MAX,
    ECTOPIC_ROLLING_WINDOW, ECTOPIC_MIN_PERIODS,
)

# ── Constants ────────────────────────────────────────────────────────
DURATION_FLOOR = 120  # seconds — minimum for frequency analysis
DURATION_CAUTION = 300  # seconds — recommended minimum
MIN_POINTS_BPV = 30
# Re-exported from pipeline_constants for backward compat of any direct importers.
FS_RESAMPLE = FS_RESAMPLE_HZ
NPERSEG = WELCH_NPERSEG
NOVERLAP = WELCH_NOVERLAP
IBI_PHYSIOLOGIC_MIN = IBI_MIN_MS
IBI_PHYSIOLOGIC_MAX = IBI_MAX_MS
PRV_MIN_BEATS = 30
MIN_SAMPLES_FREQ = 200
# Backward-compatible module aliases; canonical definitions live with the
# other processing/reporting constants so generated methods text cannot drift.
MIN_PCT_VALID = SPECTRAL_MIN_COVERAGE_PCT
MAX_SPECTRAL_GAP_SEC = SPECTRAL_MAX_INTERPOLATION_GAP_SEC
STATIONARITY_MAX_POINTS = 2048
DEFAULT_CI_LEVEL = 0.95
DEFAULT_N_BOOTSTRAP = 1000
FREQ_RESAMPLE_METHODS = {"pchip", "monotone_cubic", "linear", "cubic"}
PSD_METHODS = {"welch", "fft"}


def _terminal_inclusive_uniform_grid(
    start_sec: float,
    stop_sec: float,
    target_fs_hz: float,
) -> tuple[np.ndarray, float]:
    """Build a uniform grid that includes the terminal source timestamp."""
    start = float(start_sec)
    stop = float(stop_sec)
    fs = float(target_fs_hz)
    duration = stop - start
    if not np.isfinite(start) or not np.isfinite(stop):
        raise ValueError("resampling bounds must be finite")
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"target sampling rate must be positive, got {target_fs_hz!r}")
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError(
            f"resampling duration must be positive, got {duration!r}"
        )
    n_intervals = max(1, int(np.round(duration * fs)))
    grid = np.linspace(start, stop, n_intervals + 1, endpoint=True)
    actual_fs = float(n_intervals / duration)
    return grid, actual_fs


def _scaled_welch_noverlap(
    actual_nperseg: int,
    requested_nperseg: int,
    requested_noverlap: int,
) -> int:
    """Scale Welch overlap when nperseg is clamped for short segments."""
    actual = int(actual_nperseg)
    requested = int(requested_nperseg)
    overlap = int(requested_noverlap)
    if actual <= 0:
        raise ValueError("actual_nperseg must be positive")
    if requested <= 0:
        raise ValueError("requested_nperseg must be positive")
    if overlap < 0:
        raise ValueError("requested_noverlap must be non-negative")
    if overlap >= requested:
        raise ValueError(
            "requested_noverlap must be smaller than requested_nperseg"
        )
    scaled = int(round(actual * (overlap / requested)))
    return min(max(0, scaled), max(0, actual - 1))


def _normalise_freq_resample_method(method: str) -> str:
    token = str(method or "").strip().lower()
    if token == "monotone_cubic":
        token = "pchip"
    if token not in FREQ_RESAMPLE_METHODS:
        raise ValueError(
            "freq_resample_method must be one of "
            f"{sorted(FREQ_RESAMPLE_METHODS)}, got {method!r}"
        )
    return token


def _normalise_psd_method(method: str) -> str:
    """Return a supported PSD estimator name or fail before computation."""

    token = str(method or "").strip().lower()
    if token not in PSD_METHODS:
        raise ValueError(
            f"method must be one of {sorted(PSD_METHODS)}, got {method!r}"
        )
    return token


def _validate_frequency_band(
    name: str,
    band: tuple[float, float],
) -> tuple[float, float]:
    """Validate and normalize one half-open frequency band."""

    if isinstance(band, (str, bytes)):
        raise ValueError(f"{name} must contain two finite numeric edges")
    try:
        lower, upper = band
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain two finite frequency edges") from exc
    if (
        isinstance(lower, bool)
        or isinstance(upper, bool)
        or not isinstance(lower, Real)
        or not isinstance(upper, Real)
    ):
        raise ValueError(f"{name} must contain two finite numeric edges")
    lower = float(lower)
    upper = float(upper)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        raise ValueError(f"{name} edges must be finite, got {band!r}")
    if lower < 0.0 or upper <= lower:
        raise ValueError(
            f"{name} must satisfy 0 <= lower < upper, got {band!r}"
        )
    return lower, upper


def _validate_spectral_bands(
    vlf_band: tuple[float, float],
    lf_band: tuple[float, float],
    hf_band: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Validate ordered, non-overlapping VLF/LF/HF bands."""

    vlf = _validate_frequency_band("vlf_band", vlf_band)
    lf = _validate_frequency_band("lf_band", lf_band)
    hf = _validate_frequency_band("hf_band", hf_band)
    if vlf[1] > lf[0] or lf[1] > hf[0]:
        raise ValueError(
            "spectral bands must be ordered and non-overlapping: "
            f"VLF={vlf}, LF={lf}, HF={hf}"
        )
    return vlf, lf, hf


def _validate_positive_finite(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be positive and finite")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return result


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return result


def _validate_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(
            f"{name} must be a non-negative integer, got {value!r}"
        )
    result = int(value)
    if result < 0:
        raise ValueError(
            f"{name} must be a non-negative integer, got {value!r}"
        )
    return result


def _validate_int_at_least(value: Any, *, name: str, minimum: int) -> int:
    result = _validate_positive_int(value, name=name)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")
    return result


def _as_1d_float_array(values: Any, *, name: str) -> np.ndarray:
    """Convert a documented vector input without silently flattening matrices."""

    try:
        object_array = np.asarray(values, dtype=object)
        if object_array.ndim != 1:
            raise ValueError(
                f"{name} must be one-dimensional, got shape "
                f"{object_array.shape}"
            )
        if any(
            isinstance(item, (bool, np.bool_))
            for item in object_array
        ):
            raise ValueError(
                f"{name} must be numeric; boolean observations are not valid"
            )
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(f"{name} must"):
            raise
        raise ValueError(f"{name} must be a one-dimensional numeric array") from exc
    if array.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, got shape {array.shape}"
        )
    return array


def _spectral_timebase_diagnostics(
    times: np.ndarray,
    *,
    min_coverage_pct: float,
    max_gap_sec: float,
    reference_times: np.ndarray | None = None,
    n_compacted_rows: int = 0,
) -> dict[str, Any]:
    """Validate a native event timebase and quantify interpolation burden.

    Spectral interpolation must not manufacture most of a nominal segment from
    two short islands of observations. Coverage uses the observed time span
    and reference row count, including known omissions between the first and
    last supplied intervals. Median event spacing is descriptive only.
    """

    times_arr = _as_1d_float_array(times, name="times")
    if times_arr.size < 2:
        raise ValueError("spectral analysis requires at least two timestamps")
    if not np.all(np.isfinite(times_arr)):
        raise ValueError("spectral timestamps must all be finite")
    diffs = np.diff(times_arr)
    if not np.all(diffs > 0.0):
        raise ValueError(
            "spectral timestamps must be strictly increasing; duplicate or "
            "out-of-order observations cannot be silently discarded"
        )

    coverage_floor = _validate_positive_finite(
        min_coverage_pct,
        name="min_coverage_pct",
    )
    if coverage_floor > 100.0:
        raise ValueError(
            f"min_coverage_pct must be <= 100, got {min_coverage_pct!r}"
        )
    gap_limit = _validate_positive_finite(max_gap_sec, name="max_gap_sec")

    median_dt = float(np.median(diffs))
    duration = float(times_arr[-1] - times_arr[0])
    expected_points = max(2, int(np.floor(duration / median_dt)) + 1)
    cadence_coverage_pct = min(
        100.0,
        100.0 * times_arr.size / expected_points,
    )
    row_coverage_pct = 100.0
    time_span_coverage_pct = 100.0
    n_reference_rows = int(times_arr.size)
    if reference_times is not None:
        reference_arr = _as_1d_float_array(
            reference_times,
            name="reference_times",
        )
        if not np.all(np.isfinite(reference_arr)):
            raise ValueError(
                "spectral reference timestamps must all be finite"
            )
        if reference_arr.size > 1 and not np.all(np.diff(reference_arr) > 0.0):
            raise ValueError(
                "spectral reference timestamps must be strictly increasing"
            )
        n_reference_rows = int(reference_arr.size)
        if n_reference_rows < times_arr.size:
            raise ValueError(
                "spectral reference time axis has fewer rows than the "
                "retained observations"
            )
        row_coverage_pct = min(
            100.0,
            100.0 * times_arr.size / (n_reference_rows + n_compacted_rows),
        )
        reference_duration = float(reference_arr[-1] - reference_arr[0])
        if reference_duration > 0.0:
            time_span_coverage_pct = min(
                100.0,
                100.0 * duration / reference_duration,
            )
    # Beat/event timestamps are physiologically irregular, so the median event
    # interval is not a sampling cadence and cannot identify missing rows.  A
    # legitimate mixture of short and long IBIs can otherwise be mislabeled as
    # low coverage despite every supplied event being observed.  Keep the
    # cadence quantity as descriptive provenance only; eligibility is governed
    # by observed-row and observed-span coverage against the full supplied
    # reference axis, plus the independent maximum-gap rule below.  When no
    # reference axis exists (the all-valid cumulative-IBI path), no omissions
    # are observable and coverage is explicitly 100%.
    coverage_pct = (
        min(row_coverage_pct, time_span_coverage_pct)
        if reference_times is not None
        else 100.0
    )
    return {
        "median_native_interval_sec": median_dt,
        "max_native_gap_sec": float(np.max(diffs)),
        "estimated_coverage_pct": float(coverage_pct),
        "estimated_cadence_coverage_pct": float(cadence_coverage_pct),
        "cadence_coverage_role": "descriptive_only_irregular_event_axis",
        "retained_row_coverage_pct": float(row_coverage_pct),
        "retained_time_span_coverage_pct": float(time_span_coverage_pct),
        "n_reference_rows_supplied": float(n_reference_rows),
        "n_compacted_rows": int(n_compacted_rows),
        "n_retained_rows": float(times_arr.size),
        "expected_native_points": float(expected_points),
        "min_coverage_pct": float(coverage_floor),
        "max_gap_limit_sec": float(gap_limit),
    }


def _spectral_timebase_skip_reason(diagnostics: dict[str, Any]) -> str | None:
    coverage = diagnostics["estimated_coverage_pct"]
    coverage_floor = diagnostics["min_coverage_pct"]
    if coverage < coverage_floor:
        return (
            f"estimated native-time coverage {coverage:.1f}% < "
            f"{coverage_floor:.1f}% minimum"
        )
    largest_gap = diagnostics["max_native_gap_sec"]
    gap_limit = diagnostics["max_gap_limit_sec"]
    if largest_gap > gap_limit:
        return (
            f"largest native-time gap {largest_gap:.3f}s > "
            f"{gap_limit:.3f}s interpolation limit"
        )
    return None


def _frequency_resample_to_uniform(
    times: np.ndarray,
    values: np.ndarray,
    t_uniform: np.ndarray,
    *,
    method: str,
) -> np.ndarray:
    """Resample finite native-time values onto a uniform grid."""
    method = _normalise_freq_resample_method(method)
    if not np.all(np.diff(times) > 0):
        raise ValueError(
            "frequency-domain resampling requires strictly increasing "
            "timestamps after duplicate removal"
        )
    if method == "linear":
        return np.interp(t_uniform, times, values)
    if method == "pchip":
        interpolator = sp_interpolate.PchipInterpolator(
            times, values, extrapolate=False,
        )
        return interpolator(t_uniform)
    if len(times) < 4:
        raise ValueError(
            "cubic frequency-domain resampling requires at least 4 "
            f"finite support points, got {len(times)}"
        )
    interpolator = sp_interpolate.CubicSpline(
        times, values, bc_type="not-a-knot", extrapolate=False,
    )
    return interpolator(t_uniform)


def _integrate_psd_band(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_lo: float,
    f_hi: float,
    *,
    min_interior_bins: int = 2,
) -> float:
    """Integrate PSD over exact nominal band edges.

    Welch bins rarely fall exactly on clinical band boundaries.  Interpolating
    PSD at the requested edges prevents systematic under-counting of the
    partial edge bins while still requiring enough interior support to avoid
    fabricating narrow-band estimates from a single FFT bin.
    """

    freqs_arr = np.asarray(freqs, dtype=float).reshape(-1)
    psd_arr = np.asarray(psd, dtype=float).reshape(-1)
    if freqs_arr.size != psd_arr.size:
        raise ValueError("freqs and psd must have equal length")
    if freqs_arr.size < 2 or not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return np.nan
    if f_hi <= f_lo:
        return np.nan

    finite = np.isfinite(freqs_arr) & np.isfinite(psd_arr)
    freqs_arr = freqs_arr[finite]
    psd_arr = psd_arr[finite]
    if freqs_arr.size < 2 or f_lo < freqs_arr[0] or f_hi > freqs_arr[-1]:
        return np.nan

    interior = (freqs_arr >= f_lo) & (freqs_arr < f_hi)
    if np.count_nonzero(interior) < min_interior_bins:
        return np.nan

    inside = (freqs_arr > f_lo) & (freqs_arr < f_hi)
    band_freqs = np.concatenate(([f_lo], freqs_arr[inside], [f_hi]))
    band_psd = np.concatenate((
        [np.interp(f_lo, freqs_arr, psd_arr)],
        psd_arr[inside],
        [np.interp(f_hi, freqs_arr, psd_arr)],
    ))
    unique_freqs, unique_idx = np.unique(band_freqs, return_index=True)
    if unique_freqs.size < 2:
        return np.nan
    # Integrate the same piecewise-linear density used for the band edges.
    # Alternating Simpson weights bias a narrow peak by its FFT bin parity.
    return float(sp_integrate.trapezoid(y=band_psd[unique_idx], x=unique_freqs))


# =====================================================================
# Average Real Variability (ARV)
# =====================================================================

def compute_arv(
    values: np.ndarray,
    beat_indices: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    mode: str = "auto",
    max_gap_beats: int = 1,
    max_gap_sec: Optional[float] = None,
    warn_on_auto_no_anchors: bool = True,
) -> Tuple[float, str, int]:
    """Compute a gap-aware mean absolute successive difference.

    For beat-to-beat blood-pressure values this is Mena Average Real
    Variability (ARV). For other signal types callers must use the descriptive
    name *mean absolute successive difference* rather than implying the BPV
    construct.

    ``value = (1 / K) * sum(|x[i+1] - x[i]|)`` over the ``K`` eligible pairs.

    Two modes:
    - **bridge**: use all consecutive retained pairs (``K = N - 1``)
    - **break**: only use pairs where the declared gap criteria are met; then
      ``K`` may be smaller than ``N - 1``

    Parameters
    ----------
    values : np.ndarray
        1-D array of signal values (NaN allowed, will be removed).
    beat_indices : np.ndarray, optional
        Original beat indices for gap detection.
    timestamps : np.ndarray, optional
        Timestamps in seconds for gap detection.
    mode : str
        ``"bridge"``, ``"break"``, or ``"auto"`` (auto picks break if
        beat_indices or timestamps are provided, else bridge).
    max_gap_beats : int
        Maximum index gap for break mode.
    max_gap_sec : float, optional
        Maximum time gap (seconds) for break mode.
    warn_on_auto_no_anchors : bool
        Emit a Python warning when ``mode="auto"`` cannot be gap-aware
        because no temporal anchors were provided. Callers that surface the
        issue in their own result payload can set this to ``False``.

    Returns
    -------
    tuple[float, str, int]
        (arv_value, mode_used, n_pairs)
    """
    values_arr = _as_1d_float_array(values, name="values")
    mode = str(mode or "").strip().lower()
    if mode not in {"auto", "bridge", "break"}:
        raise ValueError("mode must be one of: 'auto', 'bridge', 'break'")

    beat_indices_arr = None
    if beat_indices is not None:
        try:
            beat_indices_arr = _as_1d_float_array(
                beat_indices,
                name="beat_indices",
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("beat_indices must contain finite integer indices") from exc
        if beat_indices_arr.size != values_arr.size:
            raise ValueError(
                f"beat_indices length ({beat_indices_arr.size}) must match "
                f"values length ({values_arr.size})"
            )
        if (
            not np.all(np.isfinite(beat_indices_arr))
            or not np.all(beat_indices_arr == np.floor(beat_indices_arr))
        ):
            raise ValueError("beat_indices must contain finite integer indices")

    timestamps_arr = None
    if timestamps is not None:
        timestamps_arr = _as_1d_float_array(
            timestamps,
            name="timestamps",
        )
        if timestamps_arr.size != values_arr.size:
            raise ValueError(
                f"timestamps length ({timestamps_arr.size}) must match "
                f"values length ({values_arr.size})"
            )

    max_gap_beats_value = _validate_nonnegative_int(
        max_gap_beats,
        name="max_gap_beats",
    )

    max_gap_sec_value = None
    if max_gap_sec is not None:
        if isinstance(max_gap_sec, bool) or not isinstance(max_gap_sec, Real):
            raise ValueError("max_gap_sec must be finite and non-negative")
        max_gap_sec_value = float(max_gap_sec)
        if not np.isfinite(max_gap_sec_value) or max_gap_sec_value < 0:
            raise ValueError("max_gap_sec must be finite and non-negative")

    valid_mask = np.isfinite(values_arr)
    vals = values_arr[valid_mask]
    n = len(vals)

    if n < 2:
        return (np.nan, mode, 0)

    if mode == "auto":
        if beat_indices_arr is not None or timestamps_arr is not None:
            mode = "break"
        else:
            message = (
                "ARV auto mode received no beat_indices or timestamps; using "
                "bridge mode without gap-aware pair filtering. Pass temporal "
                "anchors or set arv_gap_handling explicitly to avoid ambiguity."
            )
            if warn_on_auto_no_anchors:
                warnings.warn(message, UserWarning, stacklevel=2)
            diag.event("decision.fallback_used", {
                "location": "segment_stats.py:compute_arv",
                "configured_mode": "auto",
                "fallback_mode": "bridge",
                "reason": "missing_temporal_anchors",
            }, level="warn")
            mode = "bridge"

    if mode == "bridge":
        diffs = np.abs(np.diff(vals))
        return (float(np.mean(diffs)), "bridge", len(diffs))

    # Break mode — only count pairs meeting gap criteria
    if beat_indices_arr is not None:
        idx = beat_indices_arr[valid_mask]
    else:
        idx = np.arange(len(values_arr))[valid_mask]

    if timestamps_arr is not None:
        ts = timestamps_arr[valid_mask]
    else:
        ts = None

    # Compute default max_gap_sec from data if not provided (spec: 2 * median_dt)
    if max_gap_sec_value is None and ts is not None:
        ts_diffs = np.diff(ts)
        pos_diffs = ts_diffs[np.isfinite(ts_diffs) & (ts_diffs > 0)]
        if len(pos_diffs) > 0:
            max_gap_sec_value = 2.0 * float(np.median(pos_diffs))

    diffs = np.abs(np.diff(vals))
    index_diffs = np.diff(idx)
    beat_ok = (index_diffs > 0) & (index_diffs <= max_gap_beats_value)
    if ts is not None:
        time_diffs = np.diff(ts)
        time_ok = np.isfinite(time_diffs) & (time_diffs > 0.0)
        if max_gap_sec_value is not None:
            time_ok &= time_diffs <= max_gap_sec_value
        valid = beat_ok & time_ok
    else:
        valid = beat_ok
    abs_diffs = diffs[valid]

    n_pairs = len(abs_diffs)
    if n_pairs == 0:
        return (np.nan, "break", 0)

    return (float(np.mean(abs_diffs)), "break", n_pairs)


# =====================================================================
# BP Variability (time domain)
# =====================================================================

def compute_bp_variability(
    values: np.ndarray,
    beat_indices: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    ddof: int = 1,
    arv_gap_handling: str = "auto",
    signal_name: str = "SBP",
) -> Dict[str, Any]:
    """Compute comprehensive time-domain BP variability metrics.

    Parameters
    ----------
    values : np.ndarray
        1-D array of beat-to-beat BP values.
    beat_indices : np.ndarray, optional
        Original beat indices (for ARV gap handling).
    timestamps : np.ndarray, optional
        Timestamps in seconds.
    ddof : int
        Degrees of freedom for SD calculation.
    arv_gap_handling : str
        ARV mode: ``"auto"``, ``"bridge"``, or ``"break"``.
    signal_name : str
        Label prefix for the output keys.

    Returns
    -------
    dict
        Keys: ``{signal_name}_n_valid``, ``{signal_name}_mean``,
        ``{signal_name}_sd``, ``{signal_name}_cv``, ``{signal_name}_arv``,
        ``{signal_name}_median``, ``{signal_name}_min``,
        ``{signal_name}_max``, ``{signal_name}_range``,
        ``{signal_name}_arv_method``, ``{signal_name}_arv_n_pairs``.
    """
    prefix = signal_name
    ddof = _validate_nonnegative_int(ddof, name="ddof")
    arv_gap_handling = str(arv_gap_handling or "").strip().lower()
    if arv_gap_handling not in {"auto", "bridge", "break"}:
        raise ValueError("arv_gap_handling must be one of: 'auto', 'bridge', 'break'")

    values_arr = _as_1d_float_array(values, name="values")
    valid = values_arr[np.isfinite(values_arr)]
    n_valid = len(valid)

    result: Dict[str, Any] = {
        f"{prefix}_n_valid": n_valid,
        f"{prefix}_mean": np.nan,
        f"{prefix}_sd": np.nan,
        f"{prefix}_cv": np.nan,
        f"{prefix}_arv": np.nan,
        f"{prefix}_median": np.nan,
        f"{prefix}_min": np.nan,
        f"{prefix}_max": np.nan,
        f"{prefix}_range": np.nan,
        f"{prefix}_arv_method": arv_gap_handling,
        f"{prefix}_arv_n_pairs": 0,
    }

    if n_valid < 2:
        if n_valid == 1:
            result[f"{prefix}_mean"] = float(valid[0])
            result[f"{prefix}_median"] = float(valid[0])
            result[f"{prefix}_min"] = float(valid[0])
            result[f"{prefix}_max"] = float(valid[0])
            result[f"{prefix}_range"] = 0.0
        return result

    if ddof >= n_valid:
        raise ValueError(
            f"ddof must be smaller than the retained sample count "
            f"({n_valid}), got {ddof}"
        )

    mean_val = float(np.mean(valid))
    sd_val = float(np.std(valid, ddof=ddof))
    has_negative_support = bool(np.any(valid < 0.0))
    cv_val = (
        sd_val / mean_val * 100.0
        if (
            np.isfinite(sd_val)
            and mean_val > 1e-12
            and not has_negative_support
        )
        else np.nan
    )

    arv_val, arv_mode, arv_n = compute_arv(
        values_arr,
        beat_indices=beat_indices,
        timestamps=timestamps,
        mode=arv_gap_handling,
        warn_on_auto_no_anchors=False,
    )
    arv_note = None
    if (
        arv_gap_handling == "auto"
        and beat_indices is None
        and timestamps is None
        and arv_mode == "bridge"
    ):
        arv_note = (
            "ARV auto mode had no beat_indices or timestamps, so bridge "
            "mode was used without gap-aware pair filtering."
        )

    result.update({
        f"{prefix}_mean": mean_val,
        f"{prefix}_sd": sd_val,
        f"{prefix}_cv": cv_val,
        f"{prefix}_arv": arv_val,
        f"{prefix}_median": float(np.median(valid)),
        f"{prefix}_min": float(np.min(valid)),
        f"{prefix}_max": float(np.max(valid)),
        f"{prefix}_range": float(np.max(valid) - np.min(valid)),
        f"{prefix}_arv_method": arv_mode,
        f"{prefix}_arv_n_pairs": arv_n,
    })
    if arv_note:
        result[f"{prefix}_arv_note"] = arv_note
    if has_negative_support:
        result[f"{prefix}_cv_note"] = (
            "CV unavailable because retained ratio-scale BP observations "
            "include negative values"
        )
    elif mean_val <= 1e-12:
        result[f"{prefix}_cv_note"] = (
            "CV unavailable because a ratio-scale BP measurement requires a "
            "strictly positive retained mean"
        )

    if diag.debug_enabled:
        diag.event("segments.metric_computed", {
            "metric_group": f"bpv_time_domain:{prefix}",
            "n_valid": len(valid),
            "values": {
                "mean": mean_val, "sd": sd_val, "cv": cv_val, "arv": arv_val,
            },
            "intermediate_values": {
                "arv_method": arv_mode, "arv_n_pairs": arv_n,
                "ddof": ddof,
            },
        }, level="debug")

    return result


# =====================================================================
# BP Variability (frequency domain)
# =====================================================================

def compute_bpv_frequency(
    beat_times_sec: np.ndarray,
    bp_values_mmHg: np.ndarray,
    signal_name: str = "SBP",
    fs_resample: float = FS_RESAMPLE,
    vlf_band: Tuple[float, float] = BPV_VLF_BAND_HZ,
    lf_band: Tuple[float, float] = LF_BAND_HZ,
    hf_band: Tuple[float, float] = BPV_HF_BAND_HZ,
    nperseg: int = NPERSEG,
    noverlap: int = NOVERLAP,
    resample_method: str = "pchip",
    min_duration_sec: float = DURATION_FLOOR,
    min_coverage_pct: float = MIN_PCT_VALID,
    max_interpolation_gap_sec: float = MAX_SPECTRAL_GAP_SEC,
) -> Dict[str, Any]:
    """Compute frequency-domain BPV using Welch periodogram.

    Default short-term BPV bands are VLF 0.01-0.04, LF 0.04-0.15,
    and HF 0.15-0.45 Hz.  BPV bands are protocol-dependent rather than
    universally standardized, so all boundaries are explicit parameters and
    recorded in provenance.  Normalized units are descriptive LF/(LF+HF)
    and HF/(LF+HF) percentages.

    Pipeline: remove NaN -> duration gating -> explicit interpolation
    to uniform sampling at *fs_resample* Hz -> global mean removal ->
    Welch PSD (per-segment linear detrend) -> trapezoidal integration over
    VLF/LF/HF bands.

    Parameters
    ----------
    beat_times_sec : np.ndarray
        Timestamps of each beat (seconds).
    bp_values_mmHg : np.ndarray
        BP values at each beat (mmHg).
    signal_name : str
        Label prefix for output keys.
    fs_resample : float
        Target resampling frequency (Hz).
    vlf_band, lf_band, hf_band : tuple[float, float]
        Frequency band boundaries (Hz).
    nperseg : int
        Welch segment length.
    noverlap : int
        Welch overlap.
    resample_method : str
        Uniform-grid resampling method: ``"pchip"`` (default),
        ``"linear"``, or ``"cubic"``. ``"monotone_cubic"`` is accepted
        as an alias for ``"pchip"``.
    min_coverage_pct : float
        Minimum estimated native-time observation coverage.
    max_interpolation_gap_sec : float
        Largest native-time outage that spectral resampling may bridge.
    min_duration_sec : float
        Minimum elapsed duration required for any spectral estimate.

    Returns
    -------
    dict
        Frequency-domain BPV metrics.
    """
    prefix = signal_name
    resample_method = _normalise_freq_resample_method(resample_method)
    fs_resample = _validate_positive_finite(fs_resample, name="fs_resample")
    nperseg = _validate_positive_int(nperseg, name="nperseg")
    noverlap = _validate_nonnegative_int(noverlap, name="noverlap")
    if noverlap >= nperseg:
        raise ValueError(
            "noverlap must be a non-negative integer smaller than nperseg"
        )
    vlf_band, lf_band, hf_band = _validate_spectral_bands(
        vlf_band,
        lf_band,
        hf_band,
    )
    min_coverage_pct = _validate_positive_finite(
        min_coverage_pct,
        name="min_coverage_pct",
    )
    if min_coverage_pct > 100.0:
        raise ValueError("min_coverage_pct must be <= 100")
    max_interpolation_gap_sec = _validate_positive_finite(
        max_interpolation_gap_sec,
        name="max_interpolation_gap_sec",
    )
    min_duration_sec = _validate_positive_finite(
        min_duration_sec,
        name="min_duration_sec",
    )
    result: Dict[str, Any] = {
        f"{prefix}_VLF_mmHg2": np.nan,
        f"{prefix}_LF_mmHg2": np.nan,
        f"{prefix}_HF_mmHg2": np.nan,
        f"{prefix}_total_mmHg2": np.nan,
        f"{prefix}_LF_HF": np.nan,
        f"{prefix}_LF_nu_pct": np.nan,
        f"{prefix}_HF_nu_pct": np.nan,
        f"{prefix}_freq_duration_sec": np.nan,
        f"{prefix}_freq_n_samples_resampled": 0,
        f"{prefix}_freq_eligible": False,
        "BPV_freq_method_note": None,
    }

    times_input = _as_1d_float_array(
        beat_times_sec,
        name="beat_times_sec",
    )
    values_input = _as_1d_float_array(
        bp_values_mmHg,
        name="bp_values_mmHg",
    )

    # Validate input lengths
    if len(times_input) != len(values_input):
        raise ValueError(
            f"beat_times_sec ({len(times_input)}) and bp_values_mmHg "
            f"({len(values_input)}) must have equal length"
        )

    if not np.all(np.isfinite(times_input)):
        raise ValueError(
            "every BP row requires a finite timestamp for spectral coverage; "
            "timestamp failures cannot be silently discarded"
        )
    if times_input.size > 1 and not np.all(np.diff(times_input) > 0.0):
        raise ValueError(
            "beat_times_sec must be strictly increasing; duplicate or "
            "out-of-order observations cannot be silently discarded"
        )

    # Remove non-finite BP observations; their missing timestamps remain
    # visible as native-time coverage/gap burden.
    mask = np.isfinite(values_input)
    times = times_input[mask]
    values = values_input[mask]

    if len(times) < MIN_POINTS_BPV:
        result["BPV_freq_method_note"] = f"Too few valid points ({len(times)} < {MIN_POINTS_BPV})"
        return result

    timebase = _spectral_timebase_diagnostics(
        times,
        min_coverage_pct=min_coverage_pct,
        max_gap_sec=max_interpolation_gap_sec,
        reference_times=times_input,
    )
    result[f"{prefix}_freq_timebase"] = dict(timebase)
    timebase_skip = _spectral_timebase_skip_reason(timebase)
    if timebase_skip is not None:
        result["BPV_freq_method_note"] = f"Ineligible: {timebase_skip}"
        return result

    duration = times[-1] - times[0]
    result[f"{prefix}_freq_duration_sec"] = float(duration)

    if duration < min_duration_sec:
        result["BPV_freq_method_note"] = (
            f"Duration {duration:.1f}s < {min_duration_sec:g}s configured "
            "minimum — skipped"
        )
        return result

    if duration < DURATION_CAUTION:
        result["BPV_freq_method_note"] = (
            f"Duration {duration:.1f}s < {DURATION_CAUTION}s recommended — caution"
        )

    # Explicit interpolation to uniform sampling for spectral estimation.
    t_uniform, actual_fs_resample = _terminal_inclusive_uniform_grid(
        times[0], times[-1], fs_resample,
    )
    bp_uniform = _frequency_resample_to_uniform(
        times,
        values,
        t_uniform,
        method=resample_method,
    )
    n_resampled = len(bp_uniform)
    result[f"{prefix}_freq_n_samples_resampled"] = n_resampled
    n_nonfinite_resampled = int(
        np.size(bp_uniform) - np.count_nonzero(np.isfinite(bp_uniform))
    )
    if n_nonfinite_resampled:
        raise ValueError(
            "BPV frequency resampling produced "
            f"{n_nonfinite_resampled} non-finite sample(s); cannot compute "
            "Welch PSD deterministically."
        )

    if n_resampled < MIN_SAMPLES_FREQ:
        result["BPV_freq_method_note"] = (
            f"Too few resampled points ({n_resampled} < {MIN_SAMPLES_FREQ})"
        )
        return result

    # Global mean removal before Welch to prevent DC leakage into VLF;
    # per-segment linear detrend inside Welch handles within-segment trends.
    bp_uniform = bp_uniform - np.nanmean(bp_uniform)

    # Welch PSD (per-segment linear detrend applied internally)
    actual_nperseg = min(nperseg, n_resampled)
    if actual_nperseg < 16:
        logger.warning(
            "BPV frequency: nperseg=%d < 16; frequency results unreliable — returning NaN.",
            actual_nperseg,
        )
        return result
    actual_noverlap = _scaled_welch_noverlap(
        actual_nperseg,
        nperseg,
        noverlap,
    )

    freqs, psd = sp_signal.welch(
        bp_uniform,
        fs=actual_fs_resample,
        nperseg=actual_nperseg,
        noverlap=actual_noverlap,
        detrend="linear",
        window="hann",
    )

    # Trapezoidal integration over exact nominal band edges.
    # Shared boundaries have zero width, so interpolating the boundary PSD
    # avoids bin-edge under-counting without double-counting power.
    def _band_power(f_lo: float, f_hi: float, closed_upper: bool = False) -> float:
        _ = closed_upper
        return _integrate_psd_band(freqs, psd, f_lo, f_hi)

    nyquist = actual_fs_resample / 2.0
    bands_above_nyquist: list[str] = []

    def _band_power_checked(
        label: str,
        band: tuple[float, float],
        closed_upper: bool = False,
    ) -> float:
        if band[1] > nyquist:
            bands_above_nyquist.append(label)
            logger.warning(
                "BPV frequency: %s upper edge %.3f Hz > Nyquist %.3f Hz; "
                "%s set to NaN.",
                label, band[1], nyquist, label,
            )
            return np.nan
        return _band_power(*band, closed_upper=closed_upper)

    vlf_power = _band_power_checked("VLF", vlf_band)
    lf_power = _band_power_checked("LF", lf_band)
    hf_power = _band_power_checked("HF", hf_band, closed_upper=True)
    if bands_above_nyquist:
        existing_note = str(result.get("BPV_freq_method_note") or "").strip()
        band_note = "Bands above Nyquist set to NaN: " + ", ".join(
            bands_above_nyquist
        )
        result["BPV_freq_method_note"] = (
            f"{existing_note}; {band_note}" if existing_note else band_note
        )
    # Total power is only meaningful when every requested band is estimable.
    # Reporting a partial sum as "total" would hide missing spectral coverage.
    band_powers = [vlf_power, lf_power, hf_power]
    total_power = (
        float(np.sum(band_powers))
        if all(np.isfinite(p) for p in band_powers)
        else np.nan
    )

    lf_hf_ratio = lf_power / hf_power if (np.isfinite(hf_power) and hf_power > 1e-12) else np.nan
    # Task Force ESC/NASPE 1996: normalized units require BOTH LF and HF
    # to be finite.  A partial sum (only one band) is scientifically invalid.
    both_finite = np.isfinite(lf_power) and np.isfinite(hf_power)
    lf_hf_sum = float(lf_power + hf_power) if both_finite else 0.0
    lf_nu = 100.0 * lf_power / lf_hf_sum if (both_finite and lf_hf_sum > 1e-12) else np.nan
    hf_nu = 100.0 * hf_power / lf_hf_sum if (both_finite and lf_hf_sum > 1e-12) else np.nan

    result.update({
        f"{prefix}_VLF_mmHg2": vlf_power,
        f"{prefix}_LF_mmHg2": lf_power,
        f"{prefix}_HF_mmHg2": hf_power,
        f"{prefix}_total_mmHg2": total_power,
        f"{prefix}_LF_HF": lf_hf_ratio,
        f"{prefix}_LF_nu_pct": lf_nu,
        f"{prefix}_HF_nu_pct": hf_nu,
        f"{prefix}_freq_eligible": True,
        "provenance": {
            "integration_method": "trapezoid",
            "band_edge_interpolation": "linear",
            "fs_resample": fs_resample,
            "fs_resample_actual": actual_fs_resample,
            "nperseg": actual_nperseg,
            "noverlap": actual_noverlap,
            "vlf_band": vlf_band,
            "lf_band": lf_band,
            "hf_band": hf_band,
            "n_valid_beats": len(times),
            "duration_sec": float(duration),
            "detrend": "linear",
            "window": "hann",
            "freq_resample_method": resample_method,
            "estimated_native_coverage_pct": timebase["estimated_coverage_pct"],
            "estimated_cadence_coverage_pct": timebase[
                "estimated_cadence_coverage_pct"
            ],
            "retained_row_coverage_pct": timebase[
                "retained_row_coverage_pct"
            ],
            "retained_time_span_coverage_pct": timebase[
                "retained_time_span_coverage_pct"
            ],
            "max_native_gap_sec": timebase["max_native_gap_sec"],
            "max_interpolation_gap_sec": max_interpolation_gap_sec,
        },
    })

    if diag.debug_enabled:
        diag.event("segments.frequency_detail", {
            "metric_group": f"bpv_frequency:{prefix}",
            "band_powers": {
                "vlf": vlf_power, "lf": lf_power, "hf": hf_power,
                "total": total_power,
            },
            "band_edges": {
                "vlf": list(vlf_band), "lf": list(lf_band), "hf": list(hf_band),
            },
            "integration_method": "trapezoid",
            "freq_resample_method": resample_method,
        }, level="debug")

    return result


# =====================================================================
# IBI filtering helper (Batch LL)
# =====================================================================

def exclude_ectopic_artifact_ibis(
    ibi_ms: np.ndarray,
    beat_annotations: np.ndarray,
    *,
    exclude_ectopic: bool = True,
    exclude_artifact: bool = True,
    strict: bool = False,
) -> np.ndarray:
    """Drop IBIs adjacent to ectopic ('E') / artifact ('A') beats.

    The Tier 1 detection pipeline produces an IBI series alongside a
    per-beat annotation array (length N for N beats; ibi_ms has
    length N-1).  An IBI ``ibi_ms[i]`` is the interval BETWEEN beat
    ``i`` and beat ``i+1``, so it is unreliable whenever EITHER of
    those two beats is flagged as ectopic or artifact.

    Empirical end-to-end research (scripts/research_hrv_endtoend.py)
    found that calling ``compute_prv_time_domain(result.ibi_ms)``
    directly produced 10× over-estimated SDNN / RMSSD on
    low-variance signals because spurious-detection IBIs were
    included in the variance computation.  Use this helper to
    pre-filter before computing HRV/PRV metrics.

    Disposition note (Batch SS): the production pipeline ALREADY
    drops E/A-adjacent IBIs in the bridge (see Batch MM in
    ``nova_services.tier1_bridge``), so users running the app
    receive already-filtered IBI SignalSeries by default.  This
    helper exists for:
      1. Standalone research scripts / notebooks that start from a
         raw ECGDetectionResult + beat_annotations pair.
      2. Legacy code paths that have not been migrated to consume
         the bridge-filtered derived SignalSeries.
      3. Defence-in-depth: callers who want to assert filtering
         regardless of upstream wiring.
    It is intentionally NOT called from ``nova_services.segments``
    because the bridge already performs the same filter.

    Parameters
    ----------
    ibi_ms : np.ndarray
        Inter-beat intervals (ms), length N-1.
    beat_annotations : np.ndarray
        Per-beat annotations ('N'/'E'/'A'/'S'), length N.  For ECG/PPG,
        'S' is a normal interval-restart beat after an invalid predecessor.
    exclude_ectopic : bool
        Drop IBIs adjacent to 'E'-flagged beats.
    exclude_artifact : bool
        Drop IBIs adjacent to 'A'-flagged beats.
    strict : bool
        If True, raise ``ValueError`` when annotation length does not equal
        ``ibi_ms.size + 1``. If False, warn and return the IBI array unchanged
        for exploratory notebooks and legacy reconstruction paths.

    Returns
    -------
    np.ndarray
        Filtered IBI array (length <= ibi_ms.size).
    """
    ibi_arr = np.asarray(ibi_ms, dtype=np.float64)
    if ibi_arr.size == 0:
        return ibi_arr
    annots = np.asarray(beat_annotations)
    expected = ibi_arr.size + 1
    if annots.size != expected:
        msg = (
            f"exclude_ectopic_artifact_ibis: beat_annotations length "
            f"({annots.size}) != ibi_ms.size + 1 ({expected})"
        )
        if strict:
            raise ValueError(f"{msg}; cannot apply strict IBI filtering.")
        # Exploratory degraded behavior: return unchanged. Callers may
        # legitimately pass mismatched lengths during post-edit reconstruction;
        # production pipelines should pass strict=True.
        import warnings as _w
        _w.warn(
            f"{msg}; returning IBI unchanged. Pass strict=True to fail "
            "closed in publication pipelines.",
            stacklevel=2,
        )
        return ibi_arr
    bad = np.zeros(annots.size, dtype=bool)
    if exclude_ectopic:
        bad |= (annots == "E")
    if exclude_artifact:
        bad |= (annots == "A")
    # IBI[i] = interval between beat i and beat i+1.  Drop if either
    # adjacent beat is flagged.
    keep = ~(bad[:-1] | bad[1:])
    return ibi_arr[keep]


# =====================================================================
# PRV — Time Domain
# =====================================================================

def compute_prv_time_domain(
    ibi_values: np.ndarray,
    min_beats: int = PRV_MIN_BEATS,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    beat_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    max_pair_gap_beats: int | None = 1,
    max_pair_gap_sec: float | None = None,
) -> Dict[str, Any]:
    """Compute time-domain pulse-rate variability metrics.

    Definitions and denominator conventions are reported explicitly:
    - SDNN: sample SD of NN intervals (ddof=1)
    - RMSSD: sqrt(mean(successive_diff^2))
    - pNN50: 100 * NN50 / K, where K is the number of eligible genuine
      successive retained pairs
    - pNN20: same formula with 20 ms threshold

    Filters IBI to the supplied physiologic range (default 300-2000 ms,
    corresponding to 30-200 bpm), then computes MeanRR, MeanHR, SDNN,
    RMSSD, pNN50, pNN20. Successive-difference metrics use only
    adjacent valid IBI pairs; invalid, excluded, or out-of-range rows
    break the pair sequence instead of being bridged.

    ``PRV_MeanHR_bpm`` is the time-weighted mean rate, equivalently
    ``60000 / mean(retained IBI)`` (Stauss & Rarick, 2011). The distinct
    arithmetic mean of interval-wise reciprocal rates is reported as
    ``PRV_MeanInstantaneousRate_bpm`` and must not be conflated with mean HR.

    Parameters
    ----------
    ibi_values : np.ndarray
        Inter-beat intervals in milliseconds.
    min_beats : int
        Minimum number of retained IBI intervals required. The historical
        parameter name is preserved for API compatibility; N intervals imply
        N+1 underlying beat events before exclusions.

    Returns
    -------
    dict
        Time-domain PRV/HRV metrics.
    """
    min_beats = _validate_int_at_least(
        min_beats,
        name="min_beats",
        minimum=2,
    )
    if max_pair_gap_beats is not None:
        max_pair_gap_beats = _validate_nonnegative_int(
            max_pair_gap_beats,
            name="max_pair_gap_beats",
        )
    result: Dict[str, Any] = {
        "PRV_MeanRR_ms": np.nan,
        "PRV_MeanHR_bpm": np.nan,
        "PRV_ReciprocalMeanRR_bpm": np.nan,
        "PRV_MeanInstantaneousRate_bpm": np.nan,
        "PRV_MeanHR_estimator": "not_computed",
        "PRV_SDNN_ms": np.nan,
        "PRV_RMSSD_ms": np.nan,
        "PRV_pNN50_pct": np.nan,
        "PRV_pNN20_pct": np.nan,
        "PRV_n_valid": 0,
        "PRV_n_successive_pairs": 0,
        "PRV_pNN_denominator_n": 0,
        "PRV_pNN_denominator_convention": (
            "eligible_genuine_successive_pairs"
        ),
        "PRV_pNN_threshold_convention": "strictly_greater_than_threshold_ms",
        "PRV_pair_max_gap_sec": None,
        "PRV_pair_max_gap_sec_source": "not_resolved",
        "PRV_method": "none",
    }

    # Filter to physiologic range (isfinite also rejects inf/-inf)
    errors, valid_mask, valid = _filter_prv_ibi_with_mask(
        ibi_values,
        timestamps=timestamps,
        min_ibi_ms=min_ibi_ms,
        max_ibi_ms=max_ibi_ms,
    )
    result["PRV_n_valid"] = len(valid)
    _lower_ibi, upper_ibi = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)
    effective_pair_gap_sec, pair_gap_source = _resolve_prv_pair_gap_sec(
        timestamps=timestamps,
        max_pair_gap_sec=max_pair_gap_sec,
        max_ibi_ms=upper_ibi,
    )
    result["PRV_pair_max_gap_sec"] = effective_pair_gap_sec
    result["PRV_pair_max_gap_sec_source"] = pair_gap_source
    pair_mask = _successive_pair_mask(
        valid_mask,
        beat_indices=beat_indices,
        timestamps=timestamps,
        max_pair_gap_beats=max_pair_gap_beats,
        max_pair_gap_sec=effective_pair_gap_sec,
    )

    result["PRV_n_successive_pairs"] = int(np.count_nonzero(pair_mask))
    if len(valid) < min_beats:
        return result

    # Manual computation (direct IBI-based — no synthetic peak index issues)
    mean_rr = float(np.mean(valid))
    sd_nn = float(np.std(valid, ddof=1))
    diffs = np.diff(valid)[pair_mask]
    rmssd = float(np.sqrt(np.mean(diffs ** 2))) if len(diffs) > 0 else np.nan
    # The pNN estimand is a proportion of eligible genuine successive pairs.
    # Therefore numerator and denominator use the same gap-aware pair set;
    # excluded, invalid, and over-gap rows cannot dilute the percentage.
    n_diffs = len(diffs)
    # A boundary tie can round upward when intervals are formed from
    # absolute times, or when converting a sample difference to milliseconds.
    pair_error = (errors[:-1] + errors[1:])[pair_mask]
    n50 = int(np.count_nonzero(np.abs(diffs) > 50.0 + pair_error))
    n20 = int(np.count_nonzero(np.abs(diffs) > 20.0 + pair_error))
    pnn50 = 100.0 * n50 / n_diffs if n_diffs else np.nan
    pnn20 = 100.0 * n20 / n_diffs if n_diffs else np.nan
    mean_hr = 60000.0 / mean_rr if mean_rr > 1e-6 else np.nan
    mean_instantaneous_rate = float(np.mean(60000.0 / valid))

    result.update({
        "PRV_MeanRR_ms": mean_rr,
        "PRV_MeanHR_bpm": mean_hr,
        "PRV_ReciprocalMeanRR_bpm": mean_hr,
        "PRV_MeanInstantaneousRate_bpm": mean_instantaneous_rate,
        "PRV_MeanHR_estimator": "reciprocal_of_mean_retained_interval",
        "PRV_SDNN_ms": sd_nn,
        "PRV_RMSSD_ms": rmssd,
        "PRV_pNN50_pct": pnn50,
        "PRV_pNN20_pct": pnn20,
        "PRV_pNN_denominator_n": n_diffs,
        "PRV_method": "manual",
    })

    if diag.debug_enabled:
        diag.event("segments.metric_computed", {
            "metric_group": "prv_time_domain",
            "n_valid": len(valid),
            "values": {
                "RMSSD": rmssd, "SDNN": sd_nn,
                "pNN50": pnn50, "pNN20": pnn20,
                "MeanRR": mean_rr,
                "MeanHR": mean_hr,
                "MeanInstantaneousRate": mean_instantaneous_rate,
            },
            "intermediate_values": {
                "n_successive_diffs": n_diffs,
                "successive_diffs_rms": rmssd,
                "denominator_used": "eligible genuine successive pairs",
                "denominator_convention": (
                    "eligible_genuine_successive_pairs"
                ),
                "mean_hr_estimator": "60000 / mean(retained IBI ms)",
                "mean_instantaneous_rate_estimator": (
                    "mean(60000 / retained IBI ms)"
                ),
                "n_denominator": n_diffs,
                "n_above_50ms": n50,
                "n_above_20ms": n20,
            },
        }, level="debug")

    return result


# =====================================================================
# PRV — Frequency Domain
# =====================================================================

def compute_prv_frequency_domain(
    ibi_values: np.ndarray,
    time_values: Optional[np.ndarray] = None,
    method: str = "welch",
    min_duration_sec: float = 120.0,
    target_fs: float = FS_RESAMPLE,
    resample_method: str = "pchip",
    *,
    beat_indices: np.ndarray | None = None,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    vlf_band: tuple[float, float] = PRV_VLF_BAND_HZ,
    lf_band: tuple[float, float] = LF_BAND_HZ,
    hf_band: tuple[float, float] = HF_BAND_HZ,
    min_coverage_pct: float = MIN_PCT_VALID,
    max_interpolation_gap_sec: float = MAX_SPECTRAL_GAP_SEC,
) -> Dict[str, Any]:
    """Compute frequency-domain PRV from a uniformly sampled IBI tachogram.

    ``method="welch"`` uses Welch's averaged periodogram; ``method="fft"``
    uses one Hann-windowed SciPy periodogram.  Large native-time outages
    and low observation coverage are ineligible rather than silently
    synthesized by interpolation.

    Parameters
    ----------
    ibi_values : np.ndarray
        IBI in milliseconds.
    time_values : np.ndarray, optional
        Corresponding timestamps in seconds.  If None, cumulative IBI
        is used to derive them.
    beat_indices : np.ndarray, optional
        Original interval positions. Gaps identify rows removed before this
        call and count against coverage without inventing timestamps.
    method : str
        PSD method (``"welch"`` or ``"fft"``).
    min_duration_sec : float
        Minimum total duration for frequency analysis.
    target_fs : float
        Resampling frequency (Hz).
    resample_method : str
        Uniform-grid resampling method: ``"pchip"`` (default),
        ``"linear"``, or ``"cubic"``. ``"monotone_cubic"`` is accepted
        as an alias for ``"pchip"``.
    vlf_band, lf_band, hf_band : tuple[float, float]
        Explicit frequency bands in Hz.  VLF from records of five minutes
        or less is marked as unsuitable for physiological interpretation.
    min_coverage_pct : float
        Minimum estimated native-time observation coverage.
    max_interpolation_gap_sec : float
        Largest native-time outage that resampling may bridge.

    Returns
    -------
    dict
        Frequency-domain PRV metrics.
    """
    method = _normalise_psd_method(method)
    min_duration_sec = _validate_positive_finite(
        min_duration_sec,
        name="min_duration_sec",
    )
    target_fs = _validate_positive_finite(target_fs, name="target_fs")
    min_coverage_pct = _validate_positive_finite(
        min_coverage_pct,
        name="min_coverage_pct",
    )
    if min_coverage_pct > 100.0:
        raise ValueError("min_coverage_pct must be <= 100")
    max_interpolation_gap_sec = _validate_positive_finite(
        max_interpolation_gap_sec,
        name="max_interpolation_gap_sec",
    )
    vlf_band, lf_band, hf_band = _validate_spectral_bands(
        vlf_band,
        lf_band,
        hf_band,
    )
    result: Dict[str, Any] = {
        "PRV_VLF_ms2": np.nan,
        "PRV_LF_ms2": np.nan,
        "PRV_HF_ms2": np.nan,
        "PRV_total_power_ms2": np.nan,
        "PRV_LF_HF_ratio": np.nan,
        "PRV_LF_nu": np.nan,
        "PRV_HF_nu": np.nan,
        "PRV_freq_method": method,
        "PRV_freq_eligible": False,
        "PRV_freq_resample_method": None,
        "PRV_freq_method_note": None,
    }
    resample_method = _normalise_freq_resample_method(resample_method)
    result["PRV_freq_resample_method"] = resample_method
    lower, upper = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)

    ibi_arr = _as_1d_float_array(ibi_values, name="ibi_values")
    indices, _ = _validated_prv_pair_anchors(
        ibi_arr.size, beat_indices=beat_indices, timestamps=None,
    )
    n_compacted = 0
    if indices is not None and indices.size:
        n_compacted = int(indices[-1] - indices[0]) + 1 - indices.size
        if n_compacted and time_values is None:
            raise ValueError("Gaps in beat_indices require native time_values")
    if time_values is not None:
        time_arr = _as_1d_float_array(time_values, name="time_values")
        if time_arr.size != ibi_arr.size:
            raise ValueError(
                f"time_values length ({time_arr.size}) must match IBI length "
                f"({ibi_arr.size})"
            )
        if not np.all(np.isfinite(time_arr)):
            raise ValueError(
                "every supplied IBI row requires a finite timestamp for "
                "spectral coverage"
            )
        if time_arr.size > 1 and not np.all(np.diff(time_arr) > 0.0):
            raise ValueError(
                "time_values must be strictly increasing; duplicate or "
                "out-of-order observations cannot be silently discarded"
            )
    else:
        time_arr = None

    _, valid_mask, valid = _filter_prv_ibi_with_mask(
        ibi_arr, min_ibi_ms=lower, max_ibi_ms=upper, timestamps=time_arr,
    )

    if len(valid) < PRV_MIN_BEATS:
        result["PRV_freq_method"] = (
            f"skip: too few retained intervals "
            f"({len(valid)} < {PRV_MIN_BEATS})"
        )
        result["PRV_freq_eligible"] = False
        return result

    # Compute PRV frequency-domain via Welch PSD on resampled IBI series.
    # Duration gating is done after timestamp resolution (line ~671) so
    # that actual elapsed time — not cumulative IBI — is used when
    # caller-provided timestamps are available.
    # We avoid neurokit2's peak-index API here because IBI-to-peak-index
    # conversion is lossy; instead we use scipy directly.
    # Build a native-time IBI series.  Without timestamps, filtering invalid
    # rows would compress unknown gaps; refuse that ambiguous reconstruction.
    if time_arr is not None:
        valid = ibi_arr[valid_mask]
        ibi_times_sec = time_arr[valid_mask]
        continuity_source = "caller_timestamps"
    else:
        if np.any(~valid_mask):
            result["PRV_freq_method"] = (
                "skip: invalid/out-of-range IBIs require time_values so gaps "
                "are not silently compressed"
            )
            result["PRV_freq_method_note"] = "missing continuity-preserving timestamps"
            return result
        ibi_times_sec = np.cumsum(valid / 1000.0)
        continuity_source = "cumulative_all_valid_ibi"

    if len(valid) < PRV_MIN_BEATS:
        result["PRV_freq_method"] = (
            f"skip: too few timestamp-aligned beats ({len(valid)} < {PRV_MIN_BEATS})"
        )
        return result

    ibi_times_sec = ibi_times_sec - ibi_times_sec[0]
    timebase = _spectral_timebase_diagnostics(
        ibi_times_sec,
        min_coverage_pct=min_coverage_pct,
        max_gap_sec=max_interpolation_gap_sec,
        reference_times=(time_arr if time_arr is not None else ibi_times_sec),
        n_compacted_rows=n_compacted,
    )
    result["PRV_freq_timebase"] = dict(timebase)
    timebase_skip = _spectral_timebase_skip_reason(timebase)
    if timebase_skip is not None:
        result["PRV_freq_method"] = f"skip: {timebase_skip}"
        result["PRV_freq_method_note"] = timebase_skip
        return result

    duration_sec = float(ibi_times_sec[-1])
    if duration_sec < min_duration_sec:
        result["PRV_freq_method"] = (
            f"skip: duration {duration_sec:.1f}s < {min_duration_sec:g}s "
            "configured minimum"
        )
        return result

    try:

        # Explicit interpolation to uniform sampling for spectral estimation.
        t_uniform, actual_target_fs = _terminal_inclusive_uniform_grid(
            0.0, ibi_times_sec[-1], target_fs,
        )
        ibi_uniform = _frequency_resample_to_uniform(
            ibi_times_sec,
            valid,
            t_uniform,
            method=resample_method,
        )
        n_nonfinite_resampled = int(
            np.size(ibi_uniform) - np.count_nonzero(np.isfinite(ibi_uniform))
        )
        if n_nonfinite_resampled:
            raise ValueError(
                "PRV frequency resampling produced "
                f"{n_nonfinite_resampled} non-finite sample(s); cannot compute "
                "Welch PSD deterministically."
            )

        # Global mean removal before PSD estimation prevents DC leakage into
        # the short-recording VLF band.
        ibi_uniform = ibi_uniform - np.nanmean(ibi_uniform)

        if len(ibi_uniform) < MIN_SAMPLES_FREQ:
            result["PRV_freq_method"] = (
                f"skip: too few resampled points ({len(ibi_uniform)} < {MIN_SAMPLES_FREQ})"
            )
            result["PRV_freq_eligible"] = False
            return result

        actual_nperseg = min(NPERSEG, len(ibi_uniform))
        if actual_nperseg < 16:
            logger.warning(
                "PRV frequency: nperseg=%d < 16; frequency results unreliable — returning NaN.",
                actual_nperseg,
            )
            result["PRV_freq_method"] = f"skip: nperseg {actual_nperseg} < 16"
            result["PRV_freq_eligible"] = False
            return result
        if method == "welch":
            actual_noverlap = _scaled_welch_noverlap(
                actual_nperseg,
                NPERSEG,
                NOVERLAP,
            )
            freqs, psd = sp_signal.welch(
                ibi_uniform,
                fs=actual_target_fs,
                nperseg=actual_nperseg,
                noverlap=actual_noverlap,
                detrend="linear",
                window="hann",
                scaling="density",
            )
            method_label = "welch_scipy"
        else:
            # A single full-record Hann-windowed FFT periodogram.  This is
            # intentionally a distinct estimator, not a relabelled Welch run.
            actual_nperseg = len(ibi_uniform)
            actual_noverlap = 0
            freqs, psd = sp_signal.periodogram(
                ibi_uniform,
                fs=actual_target_fs,
                detrend="linear",
                window="hann",
                scaling="density",
            )
            method_label = "fft_periodogram_scipy"

        def _band_power(f_lo: float, f_hi: float, closed_upper: bool = False) -> float:
            _ = closed_upper
            return _integrate_psd_band(freqs, psd, f_lo, f_hi)

        nyquist = actual_target_fs / 2.0
        bands_above_nyquist: list[str] = []

        def _band_power_checked(
            label: str,
            band: tuple[float, float],
            closed_upper: bool = False,
        ) -> float:
            if band[1] > nyquist:
                bands_above_nyquist.append(label)
                logger.warning(
                    "PRV frequency: %s upper edge %.3f Hz > Nyquist %.3f Hz; "
                    "%s set to NaN.",
                    label, band[1], nyquist, label,
                )
                return np.nan
            return _band_power(*band, closed_upper=closed_upper)

        vlf = _band_power_checked("VLF", vlf_band)
        lf = _band_power_checked("LF", lf_band)
        hf = _band_power_checked("HF", hf_band, closed_upper=True)
        # Total power is only meaningful when every requested band is estimable.
        # Reporting a partial sum as "total" would hide missing spectral coverage.
        band_powers = [vlf, lf, hf]
        total = (
            float(np.sum(band_powers))
            if all(np.isfinite(p) for p in band_powers)
            else np.nan
        )

        # Task Force ESC/NASPE 1996: normalized units require BOTH LF and HF
        # to be finite.  A partial sum is scientifically invalid.
        both_finite = np.isfinite(lf) and np.isfinite(hf)
        lf_hf_sum = float(lf + hf) if both_finite else 0.0
        result.update({
            "PRV_VLF_ms2": vlf,
            "PRV_LF_ms2": lf,
            "PRV_HF_ms2": hf,
            "PRV_total_power_ms2": total,
            "PRV_LF_HF_ratio": lf / hf if (np.isfinite(hf) and hf > 1e-12) else np.nan,
            "PRV_LF_nu": 100.0 * lf / lf_hf_sum if (both_finite and lf_hf_sum > 1e-12) else np.nan,
            "PRV_HF_nu": 100.0 * hf / lf_hf_sum if (both_finite and lf_hf_sum > 1e-12) else np.nan,
            "PRV_freq_method": method_label,
            "PRV_freq_eligible": True,
            "PRV_freq_resample_method": resample_method,
            "provenance": {
                "integration_method": "trapezoid",
                "band_edge_interpolation": "linear",
                "psd_method": method_label,
                "fs_resample": target_fs,
                "fs_resample_actual": actual_target_fs,
                "nperseg": actual_nperseg,
                "noverlap": actual_noverlap,
                "vlf_band": vlf_band,
                "lf_band": lf_band,
                "hf_band": hf_band,
                "duration_sec": duration_sec,
                "n_valid_intervals": len(valid),
                "continuity_source": continuity_source,
                "estimated_native_coverage_pct": timebase["estimated_coverage_pct"],
                "estimated_cadence_coverage_pct": timebase[
                    "estimated_cadence_coverage_pct"
                ],
                "retained_row_coverage_pct": timebase[
                    "retained_row_coverage_pct"
                ],
                "retained_time_span_coverage_pct": timebase[
                    "retained_time_span_coverage_pct"
                ],
                "max_native_gap_sec": timebase["max_native_gap_sec"],
                "max_interpolation_gap_sec": max_interpolation_gap_sec,
                "detrend": "linear",
                "window": "hann",
                "freq_resample_method": resample_method,
            },
        })
        band_notes: list[str] = []
        if duration_sec <= DURATION_CAUTION:
            band_notes.append(
                "VLF from records of five minutes or less is a dubious "
                "measure and should not receive physiological interpretation"
            )
        if bands_above_nyquist:
            band_notes.append(
                "Bands above Nyquist set to NaN: "
                + ", ".join(bands_above_nyquist)
            )
        if band_notes:
            result["PRV_freq_band_note"] = "; ".join(band_notes)

        if diag.debug_enabled:
            diag.event("segments.frequency_detail", {
                "metric_group": "prv_frequency",
                "n_fft_points": len(freqs),
                "band_edges": {
                    "vlf": list(vlf_band),
                    "lf": list(lf_band),
                    "hf": list(hf_band),
                },
                "band_powers": {
                    "vlf": vlf, "lf": lf, "hf": hf, "total": total,
                },
                "lf_hf_ratio": lf / hf if (np.isfinite(hf) and hf > 1e-12) else None,
                "integration_method": "trapezoid",
                "window_function": "hann",
                "detrend_method": "linear",
                "freq_resample_method": resample_method,
                "psd_method": method_label,
            }, level="debug")

    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        logger.warning("PRV frequency-domain computation failed: %s", exc)
        result["PRV_freq_method"] = f"skip: error: {exc}"
        result["PRV_freq_eligible"] = False
        diag.branch("decision.exception_handled", {
            "location": "segment_stats.py:compute_prv_frequency_domain",
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "handler_action": "logged",
        })

    return result


# =====================================================================
# PRV — Nonlinear
# =====================================================================

def _resolve_ibi_bounds(
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
) -> tuple[float, float]:
    if min_ibi_ms is not None and (
        isinstance(min_ibi_ms, bool) or not isinstance(min_ibi_ms, Real)
    ):
        raise ValueError(
            f"Invalid PRV IBI bounds: min={min_ibi_ms!r}, max={max_ibi_ms!r}"
        )
    if max_ibi_ms is not None and (
        isinstance(max_ibi_ms, bool) or not isinstance(max_ibi_ms, Real)
    ):
        raise ValueError(
            f"Invalid PRV IBI bounds: min={min_ibi_ms!r}, max={max_ibi_ms!r}"
        )
    lower = IBI_PHYSIOLOGIC_MIN if min_ibi_ms is None else float(min_ibi_ms)
    upper = IBI_PHYSIOLOGIC_MAX if max_ibi_ms is None else float(max_ibi_ms)
    if (
        not (np.isfinite(lower) and np.isfinite(upper))
        or lower <= 0.0
        or lower >= upper
    ):
        raise ValueError(
            f"Invalid PRV IBI bounds: min={min_ibi_ms!r}, max={max_ibi_ms!r}"
        )
    return lower, upper


def _resolve_prv_pair_gap_sec(
    *,
    timestamps: np.ndarray | None,
    max_pair_gap_sec: float | None,
    max_ibi_ms: float,
) -> tuple[float | None, str]:
    """Resolve PRV event-time continuity without a cadence heuristic.

    A retained adjacent IBI cannot span more time than the configured maximum
    physiologic interval. An explicit positive override remains available for
    protocols with a different event-time convention.
    """

    if timestamps is None:
        if max_pair_gap_sec is not None:
            raise ValueError(
                "max_pair_gap_sec requires timestamps to define a time gap"
            )
        return None, "not_applied_no_timestamps"
    if max_pair_gap_sec is None:
        return float(max_ibi_ms / 1000.0), "physiologic_max_ibi_bound"
    if (
        isinstance(max_pair_gap_sec, bool)
        or not isinstance(max_pair_gap_sec, Real)
    ):
        raise ValueError("max_pair_gap_sec must be positive and finite")
    resolved = float(max_pair_gap_sec)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError("max_pair_gap_sec must be positive and finite")
    return resolved, "explicit_override"


def _filter_prv_ibi_with_mask(
    ibi_values: np.ndarray,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    timestamps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return retained rounding errors (ms), original mask and retained IBIs.

    Never reconstruct supplied or edited intervals from timestamps. Only
    allow endpoint subtraction error when an interval is consistent with
    a difference computed on that clock. This also handles the first row
    of a window, whose preceding event time is not supplied.
    """
    arr = _as_1d_float_array(ibi_values, name="ibi_values")
    lower, upper = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)
    error = np.zeros_like(arr)
    finite = np.isfinite(arr)
    if timestamps is not None:
        _, ends = _validated_prv_pair_anchors(
            arr.size, beat_indices=None, timestamps=timestamps,
        )
        ends = ends[finite]
        ms = arr[finite]
        starts = ends - ms / 1000.0
        step = np.spacing(np.abs(ms))
        on_clock = np.abs((ends - starts) * 1000.0 - ms) <= step
        clock_error = time_difference_error_sec(starts, ends) * 1000.0
        error[finite] = np.where(on_clock, clock_error + step, 0.0)
    valid_mask = finite & (arr >= lower - error) & (arr <= upper + error)
    valid = arr[valid_mask]
    return np.maximum(error[valid_mask], 0.5 * np.spacing(valid)), valid_mask, valid


def _validated_prv_pair_anchors(
    n_intervals: int,
    *,
    beat_indices: np.ndarray | None,
    timestamps: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate PRV temporal anchors before any sufficiency early return."""

    indices_arr: np.ndarray | None = None
    if beat_indices is not None:
        indices_arr = _as_1d_float_array(
            beat_indices,
            name="beat_indices",
        )
        if indices_arr.size != n_intervals:
            raise ValueError(
                f"beat_indices length ({indices_arr.size}) must match IBI "
                f"length ({n_intervals})"
            )
        if (
            not np.all(np.isfinite(indices_arr))
            or not np.all(indices_arr == np.floor(indices_arr))
        ):
            raise ValueError(
                "beat_indices must contain finite integer indices"
            )
        if indices_arr.size > 1 and not np.all(np.diff(indices_arr) > 0.0):
            raise ValueError("beat_indices must be strictly increasing")

    timestamps_arr: np.ndarray | None = None
    if timestamps is not None:
        timestamps_arr = _as_1d_float_array(
            timestamps,
            name="timestamps",
        )
        if timestamps_arr.size != n_intervals:
            raise ValueError(
                f"timestamps length ({timestamps_arr.size}) must match IBI "
                f"length ({n_intervals})"
            )
        if not np.all(np.isfinite(timestamps_arr)):
            raise ValueError("timestamps must contain only finite values")
        if (
            timestamps_arr.size > 1
            and not np.all(np.diff(timestamps_arr) > 0.0)
        ):
            raise ValueError("timestamps must be strictly increasing")

    return indices_arr, timestamps_arr


def _successive_pair_mask(
    valid_mask: np.ndarray,
    *,
    beat_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    max_pair_gap_beats: int | None = 1,
    max_pair_gap_sec: float | None = None,
) -> np.ndarray:
    """Return valid-to-valid PRV pairs without bridging excluded rows."""

    mask = np.asarray(valid_mask, dtype=bool).reshape(-1)
    indices_arr, timestamps_arr = _validated_prv_pair_anchors(
        mask.size,
        beat_indices=beat_indices,
        timestamps=timestamps,
    )
    valid_positions = np.where(mask)[0]
    if valid_positions.size < 2:
        return np.zeros(0, dtype=bool)

    pair_ok = np.ones(valid_positions.size - 1, dtype=bool)
    if max_pair_gap_beats is not None:
        max_gap_beats = _validate_nonnegative_int(
            max_pair_gap_beats,
            name="max_pair_gap_beats",
        )
        if indices_arr is None:
            idx = valid_positions
        else:
            idx = indices_arr[valid_positions]
        index_diffs = np.diff(idx)
        pair_ok &= (index_diffs > 0) & (index_diffs <= max_gap_beats)

    if timestamps_arr is not None:
        ts = timestamps_arr[valid_positions]
        time_diffs = np.diff(ts)
        if max_pair_gap_sec is not None:
            if (
                isinstance(max_pair_gap_sec, bool)
                or not isinstance(max_pair_gap_sec, Real)
            ):
                raise ValueError(
                    "max_pair_gap_sec must be finite and non-negative"
                )
            max_gap_sec = float(max_pair_gap_sec)
            if not np.isfinite(max_gap_sec) or max_gap_sec <= 0.0:
                raise ValueError("max_pair_gap_sec must be positive and finite")
            pair_ok &= time_diffs <= max_gap_sec + time_difference_error_sec(
                ts[:-1], ts[1:],
            )

    return pair_ok


def _longest_pair_connected_run(
    values: np.ndarray,
    pair_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Return the longest sequence connected by genuine successive pairs.

    Entropy and DFA are order-dependent.  Concatenating values from opposite
    sides of an exclusion invents transitions that never occurred, so these
    metrics use one declared contiguous run rather than a compressed series.
    Ties resolve to the earliest run for deterministic output.
    """

    arr = np.asarray(values, dtype=float).reshape(-1)
    links = np.asarray(pair_mask, dtype=bool).reshape(-1)
    if arr.size == 0:
        return arr.copy(), 0
    if links.size != max(0, arr.size - 1):
        raise ValueError(
            f"pair_mask length ({links.size}) must equal values length - 1 "
            f"({max(0, arr.size - 1)})"
        )

    starts = np.concatenate(([0], np.flatnonzero(~links) + 1))
    stops = np.concatenate((np.flatnonzero(~links) + 1, [arr.size]))
    lengths = stops - starts
    best = int(np.argmax(lengths))
    return arr[starts[best]:stops[best]], int(len(lengths))


def filter_prv_ibi_values(
    ibi_values: np.ndarray,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    timestamps: np.ndarray | None = None,
) -> np.ndarray:
    """Return finite physiologic IBI values used by all PRV metrics."""

    _, _, valid = _filter_prv_ibi_with_mask(
        ibi_values,
        timestamps=timestamps,
        min_ibi_ms=min_ibi_ms,
        max_ibi_ms=max_ibi_ms,
    )
    return valid


def prv_pair_positions(
    ibi_values: np.ndarray,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    beat_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    max_pair_gap_beats: int | None = 1,
    max_pair_gap_sec: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Original left/right positions of genuine PRV pairs, before size gates."""
    _, valid_mask, _ = _filter_prv_ibi_with_mask(
        ibi_values, min_ibi_ms=min_ibi_ms, max_ibi_ms=max_ibi_ms,
        timestamps=timestamps,
    )
    _, upper = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)
    gap, _ = _resolve_prv_pair_gap_sec(
        timestamps=timestamps, max_pair_gap_sec=max_pair_gap_sec, max_ibi_ms=upper,
    )
    pairs = _successive_pair_mask(
        valid_mask, beat_indices=beat_indices, timestamps=timestamps,
        max_pair_gap_beats=max_pair_gap_beats, max_pair_gap_sec=gap,
    )
    positions = np.flatnonzero(valid_mask)
    return positions[:-1][pairs], positions[1:][pairs]


def compute_prv_poincare(
    ibi_values: np.ndarray,
    min_beats: int = 10,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    beat_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    max_pair_gap_beats: int | None = 1,
    max_pair_gap_sec: float | None = None,
) -> Dict[str, Any]:
    """Compute Poincare SD1/SD2 from retained, genuinely adjacent IBI pairs.

    SD1 and SD2 are the sample dispersions of the actual pair cloud after a
    45-degree rotation, perpendicular and parallel to the identity line,
    respectively.  Pair-gap constraints exclude isolated or non-adjacent
    retained intervals from this geometry.
    """

    min_beats = _validate_int_at_least(
        min_beats,
        name="min_beats",
        minimum=3,
    )
    if max_pair_gap_beats is not None:
        max_pair_gap_beats = _validate_nonnegative_int(
            max_pair_gap_beats,
            name="max_pair_gap_beats",
        )
    result: Dict[str, Any] = {
        "PRV_SD1_ms": np.nan,
        "PRV_SD2_ms": np.nan,
        "PRV_SD1_SD2_ratio": np.nan,
        "PRV_nonlinear_n_valid": 0,
        "PRV_poincare_n_pairs": 0,
        "PRV_poincare_method": "direct_rotated_pair_cloud",
        "PRV_pair_max_gap_sec": None,
        "PRV_pair_max_gap_sec_source": "not_resolved",
    }

    errors, valid_mask, valid = _filter_prv_ibi_with_mask(
        ibi_values,
        timestamps=timestamps,
        min_ibi_ms=min_ibi_ms,
        max_ibi_ms=max_ibi_ms,
    )
    result["PRV_nonlinear_n_valid"] = len(valid)
    _lower_ibi, upper_ibi = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)
    effective_pair_gap_sec, pair_gap_source = _resolve_prv_pair_gap_sec(
        timestamps=timestamps,
        max_pair_gap_sec=max_pair_gap_sec,
        max_ibi_ms=upper_ibi,
    )
    result["PRV_pair_max_gap_sec"] = effective_pair_gap_sec
    result["PRV_pair_max_gap_sec_source"] = pair_gap_source
    pair_mask = _successive_pair_mask(
        valid_mask,
        beat_indices=beat_indices,
        timestamps=timestamps,
        max_pair_gap_beats=max_pair_gap_beats,
        max_pair_gap_sec=effective_pair_gap_sec,
    )
    result["PRV_poincare_n_pairs"] = int(np.count_nonzero(pair_mask))
    if len(valid) < min_beats:
        return result

    p_x_n = valid[:-1][pair_mask]
    p_x_n1 = valid[1:][pair_mask]
    if len(p_x_n) < 2:
        return result
    # SD1/SD2 are geometrically the sample dispersions of the *actual plotted
    # pair cloud* perpendicular and parallel to the line of identity.  The
    # common identities involving whole-series SDNN assume a complete,
    # stationary sequence.  Mixing whole-series SDNN with a gap-filtered SDSD
    # can produce enormous or even imaginary SD2 values from isolated points.
    perpendicular = (p_x_n1 - p_x_n) / np.sqrt(2.0)
    parallel = (p_x_n1 + p_x_n) / np.sqrt(2.0)
    sd1 = float(np.std(perpendicular, ddof=1))
    sd2 = float(np.std(parallel, ddof=1))
    sd1_zero_tol = 16.0 * np.finfo(float).eps * max(
        1.0,
        float(np.max(np.abs(perpendicular))),
    )
    sd2_zero_tol = 16.0 * np.finfo(float).eps * max(
        1.0,
        float(np.max(np.abs(parallel))),
    )
    # Bound sample dispersion from endpoint roundoff in rotated pairs.
    # A true zero SD2 must not turn into a huge finite SD1/SD2 ratio.
    n_pairs = len(p_x_n)
    pair_error = (errors[:-1] + errors[1:])[pair_mask]
    noise_floor = float(np.max(pair_error)) * np.sqrt(n_pairs / (2 * (n_pairs - 1)))
    if abs(sd1) <= max(sd1_zero_tol, noise_floor):
        sd1 = 0.0
    if abs(sd2) <= max(sd2_zero_tol, noise_floor):
        sd2 = 0.0
    ratio = sd1 / sd2 if sd2 > 1e-12 else np.nan

    result.update({
        "PRV_SD1_ms": sd1,
        "PRV_SD2_ms": sd2,
        "PRV_SD1_SD2_ratio": ratio,
        "PRV_poincare_method": "direct_rotated_pair_cloud",
    })
    return result


def compute_prv_nonlinear(
    ibi_values: np.ndarray,
    min_beats: int = 10,
    *,
    min_ibi_ms: float | None = None,
    max_ibi_ms: float | None = None,
    beat_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    max_pair_gap_beats: int | None = 1,
    max_pair_gap_sec: float | None = None,
) -> Dict[str, Any]:
    """Compute nonlinear PRV metrics: Poincare (SD1, SD2) and entropy.

    Poincare SD1/SD2 are computed as the sample dispersions perpendicular and
    parallel to the identity line of the retained adjacent-pair cloud.  This
    direct geometry avoids applying whole-series identities after gap-based
    pair exclusion.  ApEn, SampEn, and DFA are evaluated only on the longest
    contiguous retained run, so rejected gaps are not silently bridged.

    NeuroKit2 computes ApEn and SampEn with dimension 2 and its ``"sd"``
    tolerance setting only when the contiguous run has at least
    ``PRV_ENTROPY_MIN_INTERVALS`` intervals. This conservative gate follows
    evidence that both estimators are strongly length-sensitive at N <= 200
    (Yentes et al., 2013). DFA uses separate explicit 4-16-interval and
    16-64-interval scale ranges when the run is long enough. These outputs
    describe the implemented PRV estimators; PRV is not assumed
    interchangeable with ECG-derived HRV.

    Parameters
    ----------
    ibi_values : np.ndarray
        IBI in milliseconds.
    min_beats : int
        Minimum retained IBI intervals required. The historical parameter
        name is preserved for API compatibility.

    Returns
    -------
    dict
        Nonlinear PRV metrics.
    """
    min_beats = _validate_int_at_least(
        min_beats,
        name="min_beats",
        minimum=3,
    )
    if max_pair_gap_beats is not None:
        max_pair_gap_beats = _validate_nonnegative_int(
            max_pair_gap_beats,
            name="max_pair_gap_beats",
        )
    result: Dict[str, Any] = {
        "PRV_SD1_ms": np.nan,
        "PRV_SD2_ms": np.nan,
        "PRV_SD1_SD2_ratio": np.nan,
        "PRV_ApEn": np.nan,
        "PRV_SampEn": np.nan,
        "PRV_DFA_alpha1": np.nan,
        "PRV_DFA_alpha2": np.nan,
        "PRV_nonlinear_n_valid": 0,
        "PRV_nonlinear_input_eligible": False,
        "PRV_nonlinear_status": "not_computed",
        "PRV_entropy_input_eligible": False,
        "PRV_entropy_min_intervals": PRV_ENTROPY_MIN_INTERVALS,
        "PRV_entropy_dimension": 2,
        "PRV_entropy_tolerance": "sd",
        "PRV_DFA_alpha1_min_intervals": 64,
        "PRV_DFA_alpha2_min_intervals": 256,
        "PRV_pair_max_gap_sec": None,
        "PRV_pair_max_gap_sec_source": "not_resolved",
    }

    _, valid_mask, valid = _filter_prv_ibi_with_mask(
        ibi_values,
        timestamps=timestamps,
        min_ibi_ms=min_ibi_ms,
        max_ibi_ms=max_ibi_ms,
    )
    result["PRV_nonlinear_n_valid"] = len(valid)
    _lower_ibi, upper_ibi = _resolve_ibi_bounds(min_ibi_ms, max_ibi_ms)
    effective_pair_gap_sec, pair_gap_source = _resolve_prv_pair_gap_sec(
        timestamps=timestamps,
        max_pair_gap_sec=max_pair_gap_sec,
        max_ibi_ms=upper_ibi,
    )
    result["PRV_pair_max_gap_sec"] = effective_pair_gap_sec
    result["PRV_pair_max_gap_sec_source"] = pair_gap_source
    pair_mask = _successive_pair_mask(
        valid_mask,
        beat_indices=beat_indices,
        timestamps=timestamps,
        max_pair_gap_beats=max_pair_gap_beats,
        max_pair_gap_sec=effective_pair_gap_sec,
    )

    result["PRV_poincare_n_pairs"] = int(np.count_nonzero(pair_mask))
    if len(valid) < min_beats:
        result["PRV_nonlinear_status"] = (
            f"skip: too few valid intervals ({len(valid)} < {min_beats})"
        )
        return result

    result["PRV_nonlinear_input_eligible"] = True
    result["PRV_nonlinear_status"] = (
        "input threshold met; individual metrics remain subject to "
        "pair and contiguous-run requirements"
    )

    # Poincare plot - SD1 and SD2. Keep this routed through the same
    # helper used by the desktop Poincare panel so display and export cannot
    # drift onto different algebra.
    result.update(
        compute_prv_poincare(
            ibi_values,
            min_beats=min_beats,
            min_ibi_ms=min_ibi_ms,
            max_ibi_ms=max_ibi_ms,
            beat_indices=beat_indices,
            timestamps=timestamps,
            max_pair_gap_beats=max_pair_gap_beats,
            max_pair_gap_sec=effective_pair_gap_sec,
        )
    )
    result["PRV_pair_max_gap_sec"] = effective_pair_gap_sec
    result["PRV_pair_max_gap_sec_source"] = pair_gap_source
    diag_diffs = np.diff(valid)[pair_mask]
    diag_sdsd = float(np.std(diag_diffs, ddof=1)) if len(diag_diffs) >= 2 else np.nan
    diag_sdnn = float(np.std(valid, ddof=1)) if len(valid) >= 2 else np.nan
    complexity_values, n_contiguous_runs = _longest_pair_connected_run(
        valid,
        pair_mask,
    )
    result["PRV_nonlinear_sequence_n_valid"] = int(len(complexity_values))
    result["PRV_nonlinear_sequence_n_runs"] = int(n_contiguous_runs)
    result["PRV_nonlinear_sequence_policy"] = "longest_contiguous_run"
    if n_contiguous_runs > 1:
        result["PRV_nonlinear_sequence_note"] = (
            "ApEn, SampEn, and DFA used the longest contiguous retained IBI "
            "run; excluded gaps were not bridged"
        )
    if len(complexity_values) < min_beats:
        note = (
            "insufficient_contiguous_data: "
            f"{len(complexity_values)} < {min_beats}"
        )
        result["PRV_ApEn_note"] = note
        result["PRV_SampEn_note"] = note
        result["PRV_DFA_note"] = note
        result["PRV_nonlinear_status"] = (
            "partial: input threshold met but no contiguous run met the "
            "configured nonlinear input threshold"
        )
        return result

    entropy_eligible = len(complexity_values) >= PRV_ENTROPY_MIN_INTERVALS
    result["PRV_entropy_input_eligible"] = entropy_eligible
    if not entropy_eligible:
        entropy_note = (
            "insufficient_contiguous_intervals_for_entropy: "
            f"{len(complexity_values)} < {PRV_ENTROPY_MIN_INTERVALS}; "
            "fixed parameters are dimension=2, tolerance='sd'"
        )
        result["PRV_ApEn_note"] = entropy_note
        result["PRV_SampEn_note"] = entropy_note
        result["PRV_nonlinear_status"] = (
            "partial: Poincare input threshold met; entropy requires at "
            f"least {PRV_ENTROPY_MIN_INTERVALS} contiguous intervals"
        )
    if len(complexity_values) < 64:
        result["PRV_DFA_alpha1_note"] = (
            "insufficient_contiguous_intervals: "
            f"{len(complexity_values)} < 64"
        )
    if len(complexity_values) < 256:
        result["PRV_DFA_alpha2_note"] = (
            "insufficient_contiguous_intervals: "
            f"{len(complexity_values)} < 256"
        )

    # Entropy (neurokit2 — pass IBI directly via nk.complexity helpers)
    try:
        import neurokit2 as nk

        # Use neurokit2's complexity functions directly on IBI values
        # (avoids synthetic peak index issues) only after the independent
        # conservative entropy-length gate is met.
        if entropy_eligible:
            try:
                apen_result = nk.entropy_approximate(
                    complexity_values,
                    dimension=2,
                    tolerance="sd",
                )
                if isinstance(apen_result, (tuple, list)):
                    result["PRV_ApEn"] = float(apen_result[0])
                else:
                    result["PRV_ApEn"] = float(apen_result)
            except Exception as exc:
                logger.warning("ApEn computation failed: %s", exc)
                result["PRV_ApEn_note"] = f"computation_failed: {exc}"

            try:
                sampen_result = nk.entropy_sample(
                    complexity_values,
                    dimension=2,
                    tolerance="sd",
                )
                if isinstance(sampen_result, (tuple, list)):
                    result["PRV_SampEn"] = float(sampen_result[0])
                else:
                    result["PRV_SampEn"] = float(sampen_result)
            except Exception as exc:
                logger.warning("SampEn computation failed: %s", exc)
                result["PRV_SampEn_note"] = f"computation_failed: {exc}"

        # DFA alpha1/alpha2 (Peng et al. 1995; Sassi et al. 2015 EHRA/ESC)
        # alpha1: short-term scales 4-16 intervals (need >= 64 intervals)
        # alpha2: long-term scales 16-64 intervals (need >= 256 intervals)
        # fractal_dfa returns a single alpha for the given scale range;
        # call it twice with explicit scales for alpha1 and alpha2.
        if len(complexity_values) >= 64:
            try:
                alpha1_scales = np.arange(DFA_ALPHA1_MIN, DFA_ALPHA1_MAX + 1)
                dfa1_result = nk.fractal_dfa(
                    complexity_values, scale=alpha1_scales, show=False, integrate=True,
                )
                if isinstance(dfa1_result, (tuple, list)):
                    result["PRV_DFA_alpha1"] = float(dfa1_result[0])
                else:
                    result["PRV_DFA_alpha1"] = float(dfa1_result)
            except Exception as exc:
                logger.warning("DFA alpha1 computation failed: %s", exc)
                result["PRV_DFA_alpha1_note"] = f"computation_failed: {exc}"

            # Alpha2: long-term scales (need data length >= 4x max scale)
            if len(complexity_values) >= 256:
                try:
                    max_scale = min(DFA_ALPHA2_MAX, len(complexity_values) // 4)
                    if max_scale >= DFA_ALPHA2_MIN:
                        alpha2_scales = np.arange(DFA_ALPHA2_MIN, max_scale + 1)
                        dfa2_result = nk.fractal_dfa(
                            complexity_values, scale=alpha2_scales, show=False, integrate=True,
                        )
                        if isinstance(dfa2_result, (tuple, list)):
                            result["PRV_DFA_alpha2"] = float(dfa2_result[0])
                        else:
                            result["PRV_DFA_alpha2"] = float(dfa2_result)
                except Exception as exc:
                    logger.warning("DFA alpha2 computation failed: %s", exc)
                    result["PRV_DFA_alpha2_note"] = f"computation_failed: {exc}"

    except ImportError:
        logger.warning(
            "NeuroKit2 is not installed — ApEn, SampEn, and DFA metrics "
            "will NOT be computed.  Install neurokit2 for full nonlinear "
            "PRV analysis.  Poincare SD1/SD2 results are still valid."
        )
        # Keep NaN (numeric type) but add metadata notes so downstream
        # code can detect and report the unavailability.
        result.setdefault("PRV_ApEn_note", "neurokit2_not_installed")
        result.setdefault("PRV_SampEn_note", "neurokit2_not_installed")
        result.setdefault("PRV_DFA_note", "neurokit2_not_installed")
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"NeuroKit2 nonlinear entropy computation failed: {exc}.  "
            f"Please check your NeuroKit2 installation."
        ) from exc

    for metric_key in (
        "PRV_ApEn",
        "PRV_SampEn",
        "PRV_DFA_alpha1",
        "PRV_DFA_alpha2",
    ):
        metric_value = result.get(metric_key, np.nan)
        if not np.isfinite(metric_value):
            result[metric_key] = np.nan
            result.setdefault(f"{metric_key}_note", "non_finite_or_unavailable")

    if diag.debug_enabled:
        diag.event("segments.metric_computed", {
            "metric_group": "prv_nonlinear",
            "n_valid": len(valid),
            "values": {
                "SD1": result.get("PRV_SD1_ms"),
                "SD2": result.get("PRV_SD2_ms"),
                "ApEn": result.get("PRV_ApEn"),
                "SampEn": result.get("PRV_SampEn"),
                "DFA_alpha1": result.get("PRV_DFA_alpha1"),
                "DFA_alpha2": result.get("PRV_DFA_alpha2"),
            },
                "intermediate_values": {
                    "sdsd": diag_sdsd, "sdnn": diag_sdnn,
                "poincare_method": "direct_rotated_pair_cloud",
                "n_contiguous_complexity_values": len(complexity_values),
            },
        }, level="debug")

    return result


# =====================================================================
# Stationarity
# =====================================================================

def check_stationarity(
    data: np.ndarray,
    method: str = "adf",
    significance_level: float = 0.05,
    *,
    timestamps: np.ndarray | None = None,
    beat_indices: np.ndarray | None = None,
    max_gap_sec: float | None = None,
    observation_axis: str = "observation_index",
) -> Dict[str, Any]:
    """Test time-series stationarity.

    Augmented Dickey-Fuller (ADF) test with maxlag per Schwert (1989):
    12 * (T/100)^0.25 and lag selection via AIC.  If ADF is unavailable
    or fails, the result is inconclusive; absence of a linear trend is not
    treated as evidence against a unit root.

    Parameters
    ----------
    data : np.ndarray
        1-D numeric array. Non-finite values split the series; ADF is run on
        the longest contiguous finite run so exclusions are never compressed
        into invented adjacency.
    method : str
        ``"adf"`` for Augmented Dickey-Fuller.
    significance_level : float
        P-value threshold for stationarity.
    timestamps : np.ndarray, optional
        Native timestamps aligned to ``data``. When supplied with
        ``max_gap_sec``, excessive physical-time gaps split finite runs.
    beat_indices : np.ndarray, optional
        Original interval positions. Removed intervals split runs even if
        the elapsed time between the remaining beats is short.
    max_gap_sec : float, optional
        Positive maximum timestamp gap allowed within one ADF run. Requires
        ``timestamps``.
    observation_axis : str
        Provenance label describing whether the discrete ADF sequence is
        sample-indexed, event-indexed, or otherwise defined by the caller.

    Returns
    -------
    dict
        ``is_stationary``, ``test_statistic``, ``p_value``,
        ``method_used``, ``n_samples``.
    """
    method = str(method or "").strip().lower()
    if method != "adf":
        raise ValueError(
            f"method must be 'adf'; no equivalent fallback is implemented, "
            f"got {method!r}"
        )
    if (
        isinstance(significance_level, bool)
        or not isinstance(significance_level, Real)
    ):
        raise ValueError("significance_level must be finite and in (0, 1)")
    significance_level = float(significance_level)
    if not np.isfinite(significance_level) or not (0.0 < significance_level < 1.0):
        raise ValueError(
            "significance_level must be finite and in (0, 1), got "
            f"{significance_level!r}"
        )
    if not isinstance(observation_axis, str) or not observation_axis.strip():
        raise ValueError("observation_axis must be a non-empty string")
    observation_axis = observation_axis.strip()

    timestamps_arr: np.ndarray | None = None
    if timestamps is not None:
        timestamps_arr = _as_1d_float_array(timestamps, name="timestamps")
        if not np.all(np.isfinite(timestamps_arr)):
            raise ValueError("timestamps must contain only finite values")
        if (
            timestamps_arr.size > 1
            and not np.all(np.diff(timestamps_arr) > 0.0)
        ):
            raise ValueError("timestamps must be strictly increasing")
    if max_gap_sec is not None:
        if timestamps_arr is None:
            raise ValueError("max_gap_sec requires timestamps")
        max_gap_sec = _validate_positive_finite(
            max_gap_sec,
            name="max_gap_sec",
        )
    result: Dict[str, Any] = {
        "is_stationary": None,
        "reject_unit_root": None,
        "stationarity_conclusion": "not_computed",
        "null_hypothesis": "unit_root_nonstationary",
        "significance_level": significance_level,
        "observation_axis": observation_axis,
        "time_gap_limit_sec": max_gap_sec,
        "n_time_gap_breaks": 0,
        "test_statistic": np.nan,
        "p_value": np.nan,
        "method_used": method,
        "n_samples": 0,
    }

    data_arr = _as_1d_float_array(data, name="data")
    indices, _ = _validated_prv_pair_anchors(
        data_arr.size, beat_indices=beat_indices, timestamps=None,
    )
    if timestamps_arr is not None and timestamps_arr.size != data_arr.size:
        raise ValueError(
            f"timestamps length ({timestamps_arr.size}) must match data length "
            f"({data_arr.size})"
        )
    finite_mask = np.isfinite(data_arr)
    finite_positions = np.flatnonzero(finite_mask)
    if finite_positions.size:
        position_steps = np.diff(finite_positions)
        split_links = position_steps != 1
        if indices is not None:
            split_links |= np.diff(indices[finite_positions]) != 1
        n_time_gap_breaks = 0
        if max_gap_sec is not None and timestamps_arr is not None:
            finite_time_steps = np.diff(timestamps_arr[finite_positions])
            time_gap_links = finite_time_steps > max_gap_sec
            # A non-finite value already defines a run boundary; count only
            # additional physical-time boundaries for transparent provenance.
            n_time_gap_breaks = int(np.count_nonzero(
                time_gap_links & ~split_links
            ))
            split_links |= time_gap_links
        split_at = np.flatnonzero(split_links) + 1
        position_runs = np.split(finite_positions, split_at)
        run_lengths = np.asarray(
            [len(positions) for positions in position_runs],
            dtype=int,
        )
        selected_run_index = int(np.argmax(run_lengths))
        selected_positions = position_runs[selected_run_index]
        valid = data_arr[selected_positions]
        selected_start = int(selected_positions[0])
    else:
        position_runs = []
        run_lengths = np.asarray([], dtype=int)
        selected_run_index = 0
        selected_start = 0
        valid = np.asarray([], dtype=float)

    result.update({
        "n_finite_total": int(np.count_nonzero(finite_mask)),
        "n_contiguous_runs": int(len(position_runs)),
        "continuity_policy": "longest_contiguous_finite_run",
        "selected_run_start_index": selected_start,
        "selected_run_length": int(len(valid)),
        "n_time_gap_breaks": n_time_gap_breaks if finite_positions.size else 0,
    })
    if len(position_runs) > 1:
        result["continuity_note"] = (
            "ADF used the earliest longest contiguous finite run; "
            "missing values, removed intervals and declared time gaps split runs"
        )

    result["n_samples"] = len(valid)

    if len(valid) < 10:
        result["method_used"] = "insufficient_data"
        result["stationarity_conclusion"] = "inconclusive_insufficient_data"
        return result

    # ADF is undefined for constant input and raises a ValueError. Constant
    # segment series are common in synthetic fixtures and flat vendor-derived
    # channels; handle them explicitly so exports keep the caveat in structured
    # provenance without spamming warning logs for every signal/segment.
    if np.max(valid) == np.min(valid):
        result.update({
            "is_stationary": True,
            "reject_unit_root": None,
            "stationarity_conclusion": "stationary_constant_series_direct",
            "test_statistic": np.nan,
            "p_value": np.nan,
            "method_used": "constant_series",
            "note": "constant series classified directly; ADF is undefined",
        })
        return result

    # Constant first differences leave no residual variation for the ADF
    # regression. Limit roundoff tolerance relative to both level and slope.
    steps = np.diff(valid)
    slope = float(np.median(steps))
    rounding = min(
        8 * np.finfo(float).eps * float(np.max(np.abs(valid))),
        abs(slope) * 1e-8,
    )
    if slope != 0 and np.all(np.abs(steps - slope) <= rounding):
        result.update({
            "method_used": "deterministic_linear_trend",
            "stationarity_conclusion": "inconclusive_deterministic_linear_trend",
            "note": "constant nonzero first differences; ADF is undefined",
        })
        return result

    original_n = len(valid)
    if original_n > STATIONARITY_MAX_POINTS:
        # Downsample to exactly STATIONARITY_MAX_POINTS
        indices = np.linspace(0, original_n - 1, STATIONARITY_MAX_POINTS, dtype=int)
        valid = valid[indices]
        logger.warning(
            "Stationarity test: downsampled from %d to %d points.  "
            "Results may differ from full-length analysis.",
            original_n, STATIONARITY_MAX_POINTS,
        )
        result["downsampled_from"] = original_n
    result["n_samples"] = len(valid)

    if method == "adf":
        try:
            from statsmodels.tsa.stattools import adfuller

            # Schwert (1989) rule: 12 * (T / 100)^0.25, with a floor of 2
            # for better ADF power on short series (n < 30). Statsmodels also
            # imposes an upper feasibility bound based on sample count and
            # deterministic trend terms; clamp before calling adfuller so short
            # but otherwise valid segments do not spill noisy fallback warnings.
            schwert_maxlag = max(
                2,
                int(np.floor(12.0 * (len(valid) / 100.0) ** 0.25)),
            )
            max_feasible_lag = max(0, (len(valid) - 1) // 2 - 2)
            maxlag = min(schwert_maxlag, max_feasible_lag)
            adf_stat, p_value, usedlag, nobs, crit, icbest = adfuller(
                valid, maxlag=maxlag, autolag="AIC"
            )
            if not np.isfinite(adf_stat) or not np.isfinite(p_value):
                result.update({
                    "is_stationary": None,
                    "reject_unit_root": None,
                    "method_used": "adf_failed_nonfinite",
                    "stationarity_conclusion": (
                        "inconclusive_nonfinite_adf_result"
                    ),
                    "note": "ADF returned a non-finite test statistic or p-value",
                })
                return result
            reject_unit_root = bool(p_value < significance_level)
            result.update({
                # Rejecting the ADF unit-root null supports stationarity under
                # the fitted test model. Failure to reject is not affirmative
                # evidence of nonstationarity, so preserve that outcome as
                # inconclusive rather than coercing it to False.
                "is_stationary": True if reject_unit_root else None,
                "reject_unit_root": reject_unit_root,
                "stationarity_conclusion": (
                    "evidence_stationary_reject_unit_root"
                    if reject_unit_root
                    else "inconclusive_fail_to_reject_unit_root"
                ),
                "test_statistic": float(adf_stat),
                "p_value": float(p_value),
                "method_used": "adf",
                "adf_schwert_maxlag": int(schwert_maxlag),
                "adf_maxlag_used": int(maxlag),
            })
            return result
        except ImportError as exc:
            logger.warning(
                "statsmodels is not installed — ADF stationarity test is "
                "unavailable, so stationarity is inconclusive."
            )
            result.update({
                "is_stationary": None,
                "reject_unit_root": None,
                "stationarity_conclusion": "inconclusive_adf_unavailable",
                "method_used": "adf_unavailable",
                "note": str(exc),
            })
            return result
        except (TypeError, ValueError) as exc:
            logger.warning(
                "ADF stationarity test failed (%s); stationarity is "
                "inconclusive because a trend test is not an equivalent "
                "unit-root test.",
                exc,
            )
            result.update({
                "is_stationary": None,
                "reject_unit_root": None,
                "stationarity_conclusion": "inconclusive_adf_failed",
                "method_used": "adf_failed",
                "note": str(exc),
            })
            return result

    raise AssertionError("unreachable stationarity method branch")


# =====================================================================
# Longest contiguous run
# =====================================================================

def find_longest_contiguous_run(
    values: np.ndarray,
    beat_indices: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
) -> Tuple[int, int]:
    """Find the longest contiguous run of non-NaN values.

    Parameters
    ----------
    values : np.ndarray
        1-D signal array.
    beat_indices : np.ndarray, optional
        If provided, "contiguous" also means consecutive beat indices.
    timestamps : np.ndarray, optional
        Timestamps in seconds.  Used as second-priority continuity
        source when ``beat_indices`` is not provided.

    Returns
    -------
    tuple[int, int]
        (start_index, length) of the longest run.
    """
    valid = np.isfinite(values)
    n = len(values)
    if n == 0:
        return (0, 0)

    # Compute max allowed timestamp gap for contiguity (2 × median_dt)
    max_ts_gap: Optional[float] = None
    if timestamps is not None and beat_indices is None:
        ts_diffs = np.diff(timestamps)
        pos_diffs = ts_diffs[ts_diffs > 0]
        if len(pos_diffs) > 0:
            max_ts_gap = 2.0 * float(np.median(pos_diffs))

    best_start = 0
    best_len = 0
    cur_start = -1
    cur_len = 0

    for i in range(n):
        if not valid[i]:
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
            cur_len = 0
            cur_start = -1
            continue

        # Priority 1: beat-index contiguity
        if cur_len > 0 and beat_indices is not None:
            if beat_indices[i] - beat_indices[i - 1] != 1:
                if cur_len > best_len:
                    best_start = cur_start
                    best_len = cur_len
                cur_start = i
                cur_len = 1
                continue

        # Priority 2: timestamp contiguity (when no beat_indices)
        if cur_len > 0 and beat_indices is None and timestamps is not None and max_ts_gap is not None:
            if timestamps[i] - timestamps[i - 1] > max_ts_gap:
                if cur_len > best_len:
                    best_start = cur_start
                    best_len = cur_len
                cur_start = i
                cur_len = 1
                continue

        if cur_len == 0:
            cur_start = i
        cur_len += 1

    if cur_len > best_len:
        best_start = cur_start
        best_len = cur_len

    return (best_start, best_len)


# =====================================================================
# Block bootstrap confidence intervals
# =====================================================================

def compute_block_bootstrap_ci(
    data: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    block_length: Optional[int] = None,
    seed: Optional[int] = None,
    statistic_gap_invariant: bool = False,
) -> Dict[str, Any]:
    """Compute confidence intervals using circular block bootstrap
    (Politis & Romano 1992).  Default block length follows the
    n^(1/3) rule (Hall, Horowitz & Jing 1995).

    Parameters
    ----------
    data : np.ndarray
        1-D numeric array. Non-finite values delimit independent contiguous
        runs; resampled blocks never cross those gaps.
    statistic : callable
        Function that takes an array and returns a scalar.
    n_bootstrap : int
        Number of bootstrap replicates.
    ci_level : float
        Confidence level (e.g. 0.95 for 95% CI).
    block_length : int, optional
        Block size.  If None, uses ``max(2, min(n//2, floor(n^(1/3))))``.
    seed : int, optional
        Random seed for reproducibility.
    statistic_gap_invariant : bool
        Explicit caller attestation that a custom statistic is invariant to
        permutations/concatenation of independent finite runs. Required for
        custom callables when non-finite gaps split the input. Recognized
        built-in location/dispersion statistics are accepted automatically.

    Returns
    -------
    dict
        ``point_estimate``, ``ci_lower``, ``ci_upper``, ``ci_level``,
        ``n_bootstrap``, ``block_length``, ``se_bootstrap``.
    """
    if isinstance(ci_level, bool) or not isinstance(ci_level, Real):
        raise ValueError("ci_level must be finite and in (0, 1)")
    ci_level = float(ci_level)
    if not np.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ValueError(
            f"ci_level must be finite and in (0, 1), got {ci_level}"
        )

    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral):
        raise ValueError("n_bootstrap must be an integer >= 2")
    n_bootstrap = int(n_bootstrap)
    if n_bootstrap < 2:
        raise ValueError(
            f"n_bootstrap must be an integer >= 2, got {n_bootstrap!r}"
        )

    if not callable(statistic):
        raise TypeError("statistic must be callable")
    if not isinstance(statistic_gap_invariant, bool):
        raise ValueError("statistic_gap_invariant must be a strict boolean")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError(
                "seed must be an int or None and non-negative, got "
                f"{type(seed).__name__}"
            )
        if int(seed) < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        seed = int(seed)

    supplied_block_length: int | None = None
    if block_length is not None:
        if isinstance(block_length, (bool, str, bytes)):
            raise ValueError("block_length must be a positive integer")
        supplied_block_length = _validate_positive_int(
            block_length,
            name="block_length",
        )

    try:
        data_arr = np.asarray(data, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("data must be a one-dimensional numeric array") from exc
    if data_arr.ndim != 1:
        raise ValueError(
            f"data must be one-dimensional, got shape {data_arr.shape}"
        )

    finite_data_mask = np.isfinite(data_arr)
    valid = data_arr[finite_data_mask]
    n = len(valid)

    finite_positions = np.flatnonzero(finite_data_mask)
    if finite_positions.size:
        split_at = np.flatnonzero(np.diff(finite_positions) != 1) + 1
        position_runs = np.split(finite_positions, split_at)
        finite_runs = [data_arr[positions] for positions in position_runs]
    else:
        finite_runs = []
    run_lengths = [int(len(run)) for run in finite_runs]

    result: Dict[str, Any] = {
        "point_estimate": np.nan,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "ci_level": ci_level,
        "n_bootstrap": n_bootstrap,
        "block_length": 0,
        "se_bootstrap": np.nan,
        "n_finite_replicates": 0,
        "n_finite_runs": len(finite_runs),
        "finite_run_lengths": run_lengths,
        "continuity_policy": "partition_nonfinite_runs",
        "n_nonfinite_replicates": 0,
        "statistic_gap_invariant": None,
        "statistic_gap_invariance_source": "not_evaluated",
        "status": "not_computed",
    }

    if n < 10:
        logger.debug("Block bootstrap skipped: n=%d < 10 valid points.", n)
        result["status"] = "insufficient_data"
        return result

    recognized_gap_invariant_statistics = (
        np.mean,
        np.nanmean,
        np.median,
        np.nanmedian,
        np.std,
        np.nanstd,
        np.var,
        np.nanvar,
        np.min,
        np.max,
        np.sum,
    )
    recognized_gap_invariant = any(
        statistic is known for known in recognized_gap_invariant_statistics
    )
    if len(finite_runs) <= 1:
        result["statistic_gap_invariant"] = True
        result["statistic_gap_invariance_source"] = "not_required_single_run"
    elif recognized_gap_invariant:
        result["statistic_gap_invariant"] = True
        result["statistic_gap_invariance_source"] = "recognized_builtin"
    elif statistic_gap_invariant:
        result["statistic_gap_invariant"] = True
        result["statistic_gap_invariance_source"] = (
            "explicit_caller_attestation"
        )
    else:
        result["statistic_gap_invariant"] = False
        result["statistic_gap_invariance_source"] = (
            "custom_callable_without_attestation"
        )
        result["status"] = (
            "ineligible_fragmented_input_requires_gap_invariant_statistic"
        )
        return result

    try:
        point_est = float(statistic(valid))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("statistic must return one numeric scalar") from exc
    result["point_estimate"] = point_est
    if not np.isfinite(point_est):
        result["status"] = "failed_nonfinite_point_estimate"

    if supplied_block_length is None:
        # np.cbrt is numerically stable; n**(1/3) underflows for perfect cubes
        block_length = max(2, min(n // 2, int(np.floor(np.cbrt(n)))))
    else:
        block_length = supplied_block_length
    result["block_length"] = block_length
    result["block_lengths_by_run"] = [block_length for _ in run_lengths]
    minimum_run_length = 2 * block_length
    short_run_indices = [
        index
        for index, run_length in enumerate(run_lengths)
        if run_length < minimum_run_length
    ]
    result["minimum_run_length_for_two_blocks"] = minimum_run_length
    result["short_run_indices"] = short_run_indices
    if short_run_indices:
        result["status"] = (
            "ineligible_finite_run_cannot_support_two_declared_blocks"
        )
        return result

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_bootstrap, dtype=float)

    for b in range(n_bootstrap):
        # Each finite run retains its observed sample count, and circular
        # wrapping is confined to that run. Blocks therefore cannot invent
        # adjacency across missing or excluded gaps.
        # Circular block bootstrap — vectorised block assembly
        sampled_runs: list[np.ndarray] = []
        for run in finite_runs:
            n_run = len(run)
            n_blocks = int(np.ceil(n_run / block_length))
            starts = rng.integers(0, n_run, size=n_blocks)
            offsets = np.arange(block_length)
            indices = (
                starts[:, np.newaxis] + offsets[np.newaxis, :]
            ) % n_run
            sampled_runs.append(run[indices.ravel()[:n_run]])
        sample = np.concatenate(sampled_runs)
        try:
            boot_stats[b] = float(statistic(sample))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "statistic must return one numeric scalar per bootstrap sample"
            ) from exc

    alpha = 1.0 - ci_level

    # Filter non-finite replicates.  `statistic(sample)` can return NaN
    # for degenerate bootstrap samples (constant values under ddof=1,
    # empty filtered arrays, etc.).  Without this, np.percentile and
    # np.std silently propagate NaN to ci_lower / ci_upper / se, so the
    # caller gets a NaN CI with no indication that anything went wrong.
    finite_mask = np.isfinite(boot_stats)
    n_nonfinite = int((~finite_mask).sum())
    if n_nonfinite:
        logger.warning(
            "Bootstrap: %d of %d replicates returned non-finite values; "
            "the unqualified percentile CI is invalid and will not be "
            "reported (%d finite replicates).",
            n_nonfinite, n_bootstrap, n_bootstrap - n_nonfinite,
        )
        result["n_nonfinite_replicates"] = n_nonfinite

    finite_stats = boot_stats[finite_mask]
    result["n_finite_replicates"] = int(len(finite_stats))
    if n_nonfinite:
        result["status"] = (
            "failed_nonfinite_replicates_unqualified_percentile_ci"
        )
        return result
    if not np.isfinite(point_est):
        return result
    if len(finite_stats) < 2:
        result["status"] = "failed_insufficient_finite_replicates"
        return result

    ci_lower = float(np.percentile(finite_stats, 100 * alpha / 2))
    ci_upper = float(np.percentile(finite_stats, 100 * (1 - alpha / 2)))
    se = float(np.std(finite_stats, ddof=1))

    result.update({
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "se_bootstrap": se,
        "status": "ok",
    })

    return result
