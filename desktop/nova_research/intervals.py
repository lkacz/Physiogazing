"""Numerical precision of beat and pulse intervals derived from event times."""
from __future__ import annotations

from decimal import Decimal

import numpy as np


def time_difference_error_sec(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Half a floating-point step per endpoint, plus subtraction roundoff."""
    return 0.5 * (
        np.spacing(np.abs(start)) + np.spacing(np.abs(end))
        + np.spacing(np.abs(end - start))
    )


def peak_intervals_ms(
    times_sec: np.ndarray, indices: np.ndarray, sampling_rate_hz: float,
) -> np.ndarray:
    """Use sample differences where they represent the observed event clock.

    Compare each interval separately. Native irregular clocks and manually
    shifted peaks may depart from the sample grid, even within a recording.
    In those cases preserve the supplied decimal timestamps, including
    off-grid edits, without subtracting large absolute binary64 values.
    """
    times = np.asarray(times_sec, dtype=float)
    if sampling_rate_hz > 0 and np.isfinite(sampling_rate_hz):
        ms = np.diff(np.asarray(indices, dtype=np.int64)) * 1000.0 / sampling_rate_hz
        error = time_difference_error_sec(times[:-1], times[1:]) * 1000.0
        off_grid = np.abs(np.diff(times) * 1000.0 - ms) > error + np.spacing(np.abs(ms))
    else:
        # Older saved edits may lack a recorded sampling rate.
        ms = np.diff(times) * 1000.0
        off_grid = np.ones(ms.size, dtype=bool)
    for i in np.flatnonzero(off_grid):
        ms[i] = float((Decimal(str(times[i + 1])) - Decimal(str(times[i]))) * 1000)
    return ms
