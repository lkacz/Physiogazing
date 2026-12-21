"""Prepare native recording samples for an interactive successive-beat plot."""

from dataclasses import dataclass

import numpy as np

from nova_services.interpolation import signal_clock_breaks, unsupported_fill_mask
from nova_services.signal_model import SignalSeries
from nova_services.user_exclusions import signal_exclusion_regions, user_exclusion_mask


@dataclass
class NativePoincareData:
    values: np.ndarray
    times: np.ndarray
    indices: np.ndarray
    primary_excluded: np.ndarray
    qc_excluded: np.ndarray
    region_excluded: np.ndarray

    @property
    def excluded(self) -> np.ndarray:
        return self.primary_excluded | self.qc_excluded


def _native_spans(times, segments):
    """Pool each native pair once, only if both beats share a window."""
    if segments is None:
        return [(0, len(times))]
    bounds = [(s.start_sec, s.stop_sec) for s in segments]
    spans = []
    for lo, hi in times.searchsorted(sorted(bounds)):
        if hi <= lo:
            continue
        # Merge only when windows share a beat. Touching windows and even
        # overlapping times with no beat in the overlap need a separator.
        if spans and lo < spans[-1][1]:
            spans[-1] = (spans[-1][0], max(hi, spans[-1][1]))
        else:
            spans.append((lo, hi))
    return spans


def native_poincare_data(
    signal: SignalSeries, *, segments=None, exclusion_regions=(),
    outlier_flags=None, qc_mask=None,
) -> NativePoincareData:
    """Map reviewed values and exclusions to native indices across half-open windows.

    No selected scope means the whole signal. An explicitly empty scope has
    no samples. NaN separators prevent pairs across acquisition or window
    boundaries and map to native index -1.
    """
    times = signal.x_time_sec
    breaks = signal_clock_breaks(signal)
    chunks = []
    for lo, hi in _native_spans(times, segments):
        if hi <= lo:
            continue
        indices = np.arange(lo, hi)
        gaps = np.flatnonzero(breaks[lo:hi - 1]) + 1
        if chunks:
            chunks.append(np.array([-1]))
        chunks.append(np.insert(indices, gaps, -1) if gaps.size else indices)

    indices = np.concatenate(chunks) if chunks else np.array([], dtype=int)
    separators = indices < 0
    source = np.maximum(indices, 0)
    times = times[source]
    times[separators] = np.nan
    raw = signal.y_original[source]
    missing = separators | ~np.isfinite(raw)
    if signal.structural_missing_mask is not None:
        missing |= signal.structural_missing_mask[source]
    exclusion_regions = signal_exclusion_regions(exclusion_regions, signal.signal_id)
    blocked = user_exclusion_mask(signal.x_time_sec, exclusion_regions)
    region = blocked[source] & ~missing
    primary = region.copy()
    if outlier_flags is None:
        outlier_flags = signal.outlier_flags
    if outlier_flags is not None:
        primary |= outlier_flags[source]
        blocked |= outlier_flags
    if qc_mask is not None:
        blocked |= qc_mask
    primary |= unsupported_fill_mask(signal, blocked, exclusion_regions)[source]
    if signal.y_cleaned is None:
        values = raw
    else:
        cleaned = signal.y_cleaned[source]
        removed = ~np.isfinite(cleaned)
        primary |= removed
        # A removed beat keeps its original coordinate for inspection/restore.
        values = np.where(removed, raw, cleaned)
    values[missing] = np.nan
    primary &= ~missing
    qc = np.zeros(len(source), dtype=bool) if qc_mask is None else qc_mask[source] & ~missing
    return NativePoincareData(values, times, indices, primary, qc, region)
