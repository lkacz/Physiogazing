"""Visual-only signal filters for display overlay.

These filters are for **inspection only** — they do NOT modify the
underlying signal data, detection results, QC pipeline, or export values.
They are applied synchronously on the UI thread during plot rendering.
"""

from __future__ import annotations

import logging
import numpy as np

logger = logging.getLogger(__name__)
from scipy.signal import butter, sosfiltfilt, iirnotch

from typing import Iterator, Tuple


def _contiguous_finite_runs(mask: np.ndarray) -> Iterator[Tuple[int, int]]:
    """Yield (start, stop) slices of contiguous True values in *mask*."""
    if mask.size == 0:
        return
    diff = np.diff(mask.astype(np.int8))
    starts = np.where(diff == 1)[0] + 1
    stops = np.where(diff == -1)[0] + 1
    if mask[0]:
        starts = np.concatenate([[0], starts])
    if mask[-1]:
        stops = np.concatenate([stops, [len(mask)]])
    for s, e in zip(starts, stops):
        yield int(s), int(e)


def apply_visual_bandpass(
    y: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth bandpass filter for visualization only.

    Parameters
    ----------
    y : np.ndarray
        Signal values (may contain NaN).
    fs : float
        Sampling rate in Hz.
    low_hz, high_hz : float
        Bandpass corner frequencies.
    order : int
        Filter order.

    Returns
    -------
    np.ndarray
        Filtered signal (same shape as *y*).  NaN regions stay NaN.
    """
    if fs <= 0 or low_hz <= 0 or high_hz <= low_hz:
        return np.full_like(y, np.nan)

    nyq = fs / 2.0
    if high_hz >= nyq:
        high_hz = nyq * 0.99

    mask = np.isfinite(y)

    out = np.full_like(y, np.nan, dtype=np.float64)
    # Filter each contiguous finite segment independently to avoid
    # ringing artifacts at NaN gap boundaries (zero-fill creates
    # broadband spectral leakage).
    try:
        sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="band", output="sos")
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("Visual bandpass filter failed: %s", exc)
        return out
    # sosfiltfilt padlen = 6 * n_sections + 3; minimum signal = padlen + 1
    n_sections = sos.shape[0]
    min_seg_len = 6 * n_sections + 4
    for start, stop in _contiguous_finite_runs(mask):
        seg_len = stop - start
        if seg_len < min_seg_len:
            continue
        try:
            seg = y[start:stop].astype(np.float64)
            filtered_seg = sosfiltfilt(sos, seg)
            out[start:stop] = filtered_seg
        except (ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Visual bandpass filter failed on segment [%d:%d]: %s", start, stop, exc)

    return out


def apply_visual_notch(
    y: np.ndarray,
    fs: float,
    freq_hz: float = 50.0,
    quality: float = 30.0,
) -> np.ndarray:
    """Apply a notch filter for visualization only.

    Parameters
    ----------
    y : np.ndarray
        Signal values (may contain NaN).
    fs : float
        Sampling rate in Hz.
    freq_hz : float
        Notch centre frequency.
    quality : float
        Quality factor (higher = narrower notch).

    Returns
    -------
    np.ndarray
        Filtered signal (same shape as *y*).  NaN regions stay NaN.
    """
    if fs <= 0 or freq_hz <= 0 or freq_hz >= fs / 2.0:
        return np.full_like(y, np.nan)

    mask = np.isfinite(y)

    out = np.full_like(y, np.nan, dtype=np.float64)
    try:
        b, a = iirnotch(freq_hz, quality, fs)
        sos = np.array([[b[0], b[1], b[2], a[0], a[1], a[2]]])
    except (ValueError, np.linalg.LinAlgError) as exc:
        logger.warning("Visual notch filter failed: %s", exc)
        return out
    # 1-section SOS: padlen = 6*1+3 = 9; minimum signal = 10
    min_seg_len = 10
    for start, stop in _contiguous_finite_runs(mask):
        seg_len = stop - start
        if seg_len < min_seg_len:
            continue
        try:
            seg = y[start:stop].astype(np.float64)
            filtered_seg = sosfiltfilt(sos, seg)
            out[start:stop] = filtered_seg
        except (ValueError, np.linalg.LinAlgError) as exc:
            logger.warning("Visual notch filter failed on segment [%d:%d]: %s", start, stop, exc)

    return out
