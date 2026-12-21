"""
Low-level utility functions for respbelt.

These are pure-function helpers with no hidden state.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def validate_signal(
    signal: np.ndarray,
    fs: float,
    *,
    name: str = "signal",
    min_duration_sec: float = 5.0,
) -> np.ndarray:
    """Validate and coerce an input signal to a 1-D float64 array.

    Raises
    ------
    TypeError
        If *signal* is not array-like.
    ValueError
        If *signal* contains only NaN/Inf, has < 2 samples, is not 1-D,
        or is shorter than *min_duration_sec*.
    """
    if signal is None:
        raise TypeError(f"{name} must not be None.")
    arr = np.asarray(signal, dtype=np.float64).squeeze()
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D after squeeze; got shape {arr.shape}."
        )
    if arr.size < 2:
        raise ValueError(f"{name} has fewer than 2 samples.")
    if not np.isfinite(arr).any():
        raise ValueError(f"{name} contains no finite values.")
    min_samples = int(min_duration_sec * fs)
    if arr.size < min_samples:
        raise ValueError(
            f"{name} is shorter than {min_duration_sec}s "
            f"({arr.size} samples at {fs} Hz; need >= {min_samples})."
        )
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive; got {fs}.")
    return arr


def replace_nan_inf(signal: np.ndarray) -> np.ndarray:
    """Replace NaN and Inf with linear interpolation, edges with nearest.

    Returns a copy; the input is never mutated.
    """
    out = signal.copy()
    bad = ~np.isfinite(out)
    if not bad.any():
        return out
    good_idx = np.where(~bad)[0]
    if good_idx.size == 0:
        raise ValueError("Signal contains no finite values.")
    bad_idx = np.where(bad)[0]
    out[bad_idx] = np.interp(bad_idx, good_idx, out[good_idx])
    return out


def hampel_filter(
    signal: np.ndarray,
    half_window: int = 5,
    threshold: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hampel spike suppression.

    Parameters
    ----------
    signal : ndarray
        1-D input signal.
    half_window : int
        Half-window size in samples.
    threshold : float
        Number of MADs to flag an outlier.

    Returns
    -------
    filtered : ndarray
        Signal with outliers replaced by local median.
    outlier_mask : ndarray of bool
        True at samples that were replaced.
    """
    n = len(signal)
    filtered = signal.copy()
    outlier_mask = np.zeros(n, dtype=bool)
    k = 1.4826  # consistency constant for Gaussian

    for i in range(n):
        lo = max(0, i - half_window)
        hi = min(n, i + half_window + 1)
        window = signal[lo:hi]
        med = np.median(window)
        mad = np.median(np.abs(window - med))
        # Guard against zero MAD (constant window)
        if mad < 1e-15:
            mad = np.mean(np.abs(window - med))
            if mad < 1e-15:
                continue
        if np.abs(signal[i] - med) > threshold * k * mad:
            filtered[i] = med
            outlier_mask[i] = True

    return filtered, outlier_mask


def compute_iqr(signal: np.ndarray) -> float:
    """Interquartile range of a signal."""
    q75, q25 = np.percentile(signal, [75, 25])
    return float(q75 - q25)


def samples_to_seconds(n_samples: int, fs: float) -> float:
    """Convert a sample count to seconds."""
    return n_samples / fs


def seconds_to_samples(sec: float, fs: float) -> int:
    """Convert seconds to sample count (rounded)."""
    return int(round(sec * fs))


def window_indices(
    n_samples: int,
    window_samples: int,
    step_samples: int,
) -> list[Tuple[int, int]]:
    """Generate (start, end) index pairs for sliding windows.

    The last window is included even if it is shorter than
    *window_samples*, provided it has at least ``step_samples`` samples.
    """
    if window_samples < 1 or step_samples < 1:
        raise ValueError("window_samples and step_samples must be >= 1.")
    pairs: list[Tuple[int, int]] = []
    start = 0
    while start < n_samples:
        end = min(start + window_samples, n_samples)
        if end - start >= step_samples:
            pairs.append((start, end))
        start += step_samples
    return pairs


def safe_nanmean(arr: np.ndarray) -> float:
    """Mean ignoring NaN, returning NaN if all-NaN."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def safe_nanmedian(arr: np.ndarray) -> float:
    """Median ignoring NaN, returning NaN if all-NaN."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    return float(np.median(finite))


def safe_nanstd(arr: np.ndarray) -> float:
    """Std ignoring NaN, returning NaN if all-NaN."""
    finite = arr[np.isfinite(arr)]
    if finite.size < 2:
        return float("nan")
    return float(np.std(finite, ddof=1))
