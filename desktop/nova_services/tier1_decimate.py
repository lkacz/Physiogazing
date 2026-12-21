"""
Multi-resolution signal decimation for pyqtgraph rendering.

Provides a MinMaxPyramid for O(1)-lookup per-pixel min/max envelope
rendering, plus legacy LTTB helpers retained for non-raw signal paths.

Design rationale
----------------
An ECG at 1 kHz over 30 min is ~1.8 M samples.  A 1400 px-wide plot
can show at most 1400 independent x-columns.  When zoomed out the correct
rendering is a **min/max envelope** per pixel column — that preserves every
visible excursion (QRS spikes, T-waves) without drawing millions of segments.
When zoomed in far enough that ≤ ~2 samples land per pixel, we show the raw
data directly.

The pyramid pre-computes min/max at power-of-two bin sizes (2, 4, 8, …).
On each pan/zoom, we pick the coarsest level whose bin width is ≤ the
current samples-per-pixel, yielding ≤ 2× plot_width output points — always
a fast index lookup, never a full-array scan.

Reference: pyqtgraph 0.14 "peak" downsampling uses the same min/max idea
but recomputes from scratch on every view change.  The pyramid amortises
that cost.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from nova_services.tier1_model import RawSignalSeries


_DIRECT_RENDER_SAMPLES_PER_PIXEL = 128.0
_DIRECT_RENDER_MAX_SAMPLES = 250_000


def build_plot_series_from_indices(
    x_time_sec: np.ndarray,
    y_values: np.ndarray,
    keep_indices: np.ndarray | None,
    *,
    gap_nonfinite_mask: np.ndarray | None = None,
    nonfinite_prefix: np.ndarray | None = None,
    run_starts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the (x, y) arrays to hand to pyqtgraph's ``setData()``.

    Inserts NaN separators between non-contiguous kept indices whenever
    the skipped region contains non-finite values in the original signal.
    Optional run_starts are native indices of the first observation after
    each acquisition break. No line can span a break, even after decimation.

    Parameters
    ----------
    nonfinite_prefix : optional
        Pre-computed prefix sum of non-finite flags (length n+1).
        When provided, avoids recomputing ``~np.isfinite(y_values)``
        on every call — important for 1 M+ sample raw signals where
        this function runs on every 16 ms pan/zoom refresh.
    """
    x_time_sec = np.asarray(x_time_sec)
    y_values = np.asarray(y_values)
    n = min(len(x_time_sec), len(y_values))
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if len(x_time_sec) != n:
        x_time_sec = x_time_sec[:n]
    if len(y_values) != n:
        y_values = y_values[:n]

    if keep_indices is None:
        if run_starts is None or not len(run_starts):
            return x_time_sec, y_values
        positions = run_starts[(run_starts > 0) & (run_starts < n)]
        if not len(positions):
            return x_time_sec, y_values
        return np.insert(x_time_sec.astype(float, copy=False), positions, np.nan), np.insert(
            y_values.astype(float, copy=False), positions, np.nan,
        )

    keep = np.asarray(keep_indices, dtype=int)
    keep = keep[(keep >= 0) & (keep < n)]
    if keep.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    x = np.asarray(x_time_sec[keep])
    y = np.asarray(y_values[keep])
    if keep.size <= 1:
        return x, y

    # Build or reuse the prefix sum of non-finite flags
    if nonfinite_prefix is not None and len(nonfinite_prefix) == n + 1:
        prefix = nonfinite_prefix
    elif gap_nonfinite_mask is not None:
        gap_nonfinite_mask = np.asarray(gap_nonfinite_mask, dtype=bool)
        if len(gap_nonfinite_mask) != len(y_values):
            aligned = np.zeros(n, dtype=bool)
            count = min(n, len(gap_nonfinite_mask))
            if count > 0:
                aligned[:count] = gap_nonfinite_mask[:count]
            gap_nonfinite_mask = aligned
        prefix = np.concatenate((
            np.array([0], dtype=np.int64),
            np.cumsum(gap_nonfinite_mask.astype(np.int64), dtype=np.int64),
        ))
    else:
        mask = ~np.isfinite(y_values)
        prefix = np.concatenate((
            np.array([0], dtype=np.int64),
            np.cumsum(mask.astype(np.int64), dtype=np.int64),
        ))

    left = keep[:-1]
    right = keep[1:]
    spans = right - left
    needs_break = np.zeros(len(left), dtype=bool)
    multi = spans > 1
    if np.any(multi):
        needs_break[multi] = (
            prefix[right[multi]] - prefix[left[multi] + 1]
        ) > 0
    if run_starts is not None and len(run_starts):
        positions = keep.searchsorted(run_starts)
        positions = positions[(positions > 0) & (positions < len(keep))]
        needs_break[positions - 1] = True
    if not np.any(needs_break):
        return x, y

    insert_positions = np.flatnonzero(needs_break) + 1
    return (
        np.insert(np.asarray(x, dtype=float), insert_positions, np.nan),
        np.insert(np.asarray(y, dtype=float), insert_positions, np.nan),
    )


# =====================================================================
# MinMax Pyramid
# =====================================================================

class MinMaxPyramid:
    """Pre-computed multi-resolution min/max structure for a 1-D signal.

    Levels are built lazily on first access and cached.  Level *k* has
    bin_size = 2**k.  Level 0 is the raw data itself (not stored).

    For each bin the structure stores ``(min_val, max_val, min_idx, max_idx)``
    so the caller can reconstruct exact x-positions from the original time
    array.

    All operations are fully vectorized (no Python loops).
    """

    __slots__ = ("_values", "_levels", "_max_level", "_nonfinite_prefix")

    def __init__(self, values: np.ndarray) -> None:
        self._values = np.asarray(values, dtype=np.float64)
        n = len(self._values)
        # max level: bin_size doubles each step; stop when one bin covers all
        self._max_level = max(1, int(math.ceil(math.log2(max(n, 2)))))
        self._levels: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        # Pre-compute non-finite prefix sum once (used by gap detection)
        self._nonfinite_prefix: np.ndarray | None = None

    @property
    def nonfinite_prefix(self) -> np.ndarray:
        """Prefix sum of non-finite flags — built once, reused by gap detection."""
        if self._nonfinite_prefix is None:
            mask = ~np.isfinite(self._values)
            self._nonfinite_prefix = np.concatenate((
                np.array([0], dtype=np.int64),
                np.cumsum(mask.astype(np.int64)),
            ))
        return self._nonfinite_prefix

    # ------------------------------------------------------------------

    def _build_level(self, level: int) -> None:
        """Build level *level* (bin_size = 2**level).  Fully vectorized."""
        bin_size = 1 << level
        n = len(self._values)
        n_bins = (n + bin_size - 1) // bin_size
        padded_n = n_bins * bin_size

        # Pad to exact multiple of bin_size so reshape works
        if padded_n > n:
            padded = np.empty(padded_n, dtype=np.float64)
            padded[:n] = self._values
            padded[n:] = np.nan
        else:
            padded = self._values

        reshaped = padded.reshape(n_bins, bin_size)
        finite_mask = np.isfinite(reshaped)
        any_finite = np.any(finite_mask, axis=1)

        # For argmin: replace non-finite with +inf so they lose
        for_min = reshaped.copy()
        for_min[~finite_mask] = np.inf
        local_min_pos = np.argmin(for_min, axis=1)

        # For argmax: replace non-finite with -inf so they lose
        for_min[~finite_mask] = -np.inf  # reuse the array
        local_max_pos = np.argmax(for_min, axis=1)

        # Convert local bin positions to global indices
        bin_starts = np.arange(n_bins, dtype=np.int64) * bin_size
        min_idxs = bin_starts + local_min_pos.astype(np.int64)
        max_idxs = bin_starts + local_max_pos.astype(np.int64)

        # Clamp to valid range (last bin's padding positions)
        np.clip(min_idxs, 0, n - 1, out=min_idxs)
        np.clip(max_idxs, 0, n - 1, out=max_idxs)

        # Read actual values at the selected positions
        mins = self._values[min_idxs]
        maxs = self._values[max_idxs]

        # All-NaN bins: set values to NaN, indices to bin start
        all_nan = ~any_finite
        if np.any(all_nan):
            mins[all_nan] = np.nan
            maxs[all_nan] = np.nan
            min_idxs[all_nan] = np.clip(bin_starts[all_nan], 0, n - 1)
            max_idxs[all_nan] = np.clip(bin_starts[all_nan], 0, n - 1)

        self._levels[level] = (mins, maxs, min_idxs, max_idxs)

    def _ensure_level(self, level: int) -> None:
        if level not in self._levels:
            self._build_level(level)

    # ------------------------------------------------------------------
    # Public query
    # ------------------------------------------------------------------

    def query(
        self,
        start_sample: int,
        stop_sample: int,
        plot_width_px: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(indices, indices)`` for the visible window.

        *indices* are positions into the original value array.  Points
        are ordered so that for each pixel-column the min and max appear
        in temporal order, producing the correct zig-zag envelope.

        All operations are fully vectorized (no Python loops).
        """
        n = len(self._values)
        start_sample = max(0, int(start_sample))
        stop_sample = min(n, int(stop_sample))
        visible_samples = stop_sample - start_sample
        if visible_samples <= 0:
            empty = np.array([], dtype=np.int64)
            return empty, empty

        plot_width_px = max(1, int(plot_width_px))
        samples_per_px = visible_samples / plot_width_px

        # If the visible slice is modest, raw rendering preserves the trace
        # shape better than a one-min/max-pair-per-pixel envelope and remains
        # cheap enough for interactive ECG review.
        if (
            samples_per_px <= _DIRECT_RENDER_SAMPLES_PER_PIXEL
            and visible_samples <= _DIRECT_RENDER_MAX_SAMPLES
        ):
            raw_idx = np.arange(start_sample, stop_sample, dtype=np.int64)
            return raw_idx, raw_idx

        # Pick the coarsest pyramid level whose bin_size <= samples_per_px.
        # This guarantees at least one bin per pixel column.
        level = max(1, int(math.floor(math.log2(samples_per_px))))
        level = min(level, self._max_level)
        self._ensure_level(level)

        bin_size = 1 << level
        mins, maxs, min_idxs, max_idxs = self._levels[level]

        # Which bins overlap [start_sample, stop_sample)?
        first_bin = start_sample // bin_size
        last_bin = min((stop_sample - 1) // bin_size + 1, len(mins))

        if first_bin >= last_bin:
            empty = np.array([], dtype=np.int64)
            return empty, empty

        sl_min = min_idxs[first_bin:last_bin]
        sl_max = max_idxs[first_bin:last_bin]
        n_bins_vis = len(sl_min)

        # Vectorized interleave: put temporally-first index first per bin
        first = np.minimum(sl_min, sl_max)
        second = np.maximum(sl_min, sl_max)
        same = first == second

        # Build interleaved array [first0, second0, first1, second1, ...]
        interleaved = np.empty(2 * n_bins_vis, dtype=np.int64)
        interleaved[0::2] = first
        interleaved[1::2] = second

        if np.any(same):
            # Mark duplicate second entries for removal
            keep_mask = np.ones(2 * n_bins_vis, dtype=bool)
            keep_mask[1::2] = ~same
            interleaved = interleaved[keep_mask]

        # Indices are already in temporal order because bins are
        # non-overlapping and processed in order.  No sort needed.
        return interleaved, interleaved


def build_pyramid(values: np.ndarray) -> MinMaxPyramid:
    """Create a MinMaxPyramid for display decimation."""
    return MinMaxPyramid(values)


# =====================================================================
# Pixel-budget helpers (used by main_window rendering)
# =====================================================================

def compute_render_indices(
    pyramid: MinMaxPyramid,
    time_sec: np.ndarray,
    x_range: tuple[float, float] | None,
    plot_width_px: int,
    *,
    padding_ratio: float = 0.10,
    edge_padding_points: int = 128,
) -> np.ndarray | None:
    """Compute which sample indices to render for the current viewport.

    Returns ``None`` when the visible region is sparse enough that the
    raw slice should be drawn directly (≤ 2 samples/pixel).

    The pyramid's ``query`` handles the samples-per-pixel decision
    internally — this function only resolves the visible sample window
    from the time-domain x_range.
    """
    n = len(time_sec)
    if n == 0:
        return None

    plot_width_px = max(1, int(plot_width_px))

    if x_range is None:
        # Full overview
        indices, _ = pyramid.query(0, n, plot_width_px)
        if len(indices) == n:
            return None  # raw is fine — no decimation needed
        return indices

    x_min, x_max = x_range
    # Binary-search for the visible sample window
    start = int(np.searchsorted(time_sec, x_min, side="left"))
    stop = int(np.searchsorted(time_sec, x_max, side="right"))

    # Add padding so panning doesn't show blank edges
    visible_span = max(1, stop - start)
    pad = max(edge_padding_points, int(math.ceil(visible_span * padding_ratio)))
    start = max(0, start - pad)
    stop = min(n, stop + pad)

    # pyramid.query returns raw arange for modest visible slices.
    indices, _ = pyramid.query(start, stop, plot_width_px)
    return indices


# =====================================================================
# Legacy API (kept for Tier 2 signals, visual filter, and tests)
# =====================================================================

def _finite_decimation_indices(
    values: np.ndarray,
    target_points: int,
) -> np.ndarray:
    """Return display indices without materializing a full float copy."""
    finite_positions = np.flatnonzero(np.isfinite(values))
    n = len(finite_positions)
    if n == 0:
        return np.array([], dtype=int)
    if n <= target_points or target_points < 3:
        return finite_positions.astype(int, copy=False)

    bucket_size = max(1, n // max(1, target_points // 2))
    n_buckets = (n + bucket_size - 1) // bucket_size

    indices: list[int] = [int(finite_positions[0])]
    for bucket in range(n_buckets):
        bucket_start = bucket * bucket_size
        bucket_end = min(bucket_start + bucket_size, n)
        bucket_indices = finite_positions[bucket_start:bucket_end]
        if len(bucket_indices) == 0:
            continue
        chunk_y = np.asarray(values[bucket_indices], dtype=np.float64)
        min_idx = int(bucket_indices[int(np.argmin(chunk_y))])
        max_idx = int(bucket_indices[int(np.argmax(chunk_y))])
        if min_idx <= max_idx:
            indices.extend([min_idx, max_idx])
        else:
            indices.extend([max_idx, min_idx])

    indices.append(int(finite_positions[-1]))
    reduced_indices = np.array(sorted(set(indices)), dtype=int)

    if len(reduced_indices) <= target_points:
        return reduced_indices

    reduced_x = reduced_indices.astype(np.float64, copy=False)
    reduced_y = np.asarray(values[reduced_indices], dtype=np.float64)
    final_x, _ = lttb_decimate(reduced_x, reduced_y, target_points)
    return final_x.astype(int, copy=False)


def plot_decimation_indices(
    values: np.ndarray,
    target_points: int,
) -> np.ndarray:
    """Return plotting indices for a dense 1-D series.

    Keeps finite extrema within buckets and caps the result near
    *target_points* without materializing a full float copy.
    """
    return _finite_decimation_indices(values, target_points)


def lttb_decimate(
    x: np.ndarray,
    y: np.ndarray,
    target_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample (x, y) to *target_points* using LTTB.

    Parameters
    ----------
    x, y : np.ndarray
        Input arrays (same length).
    target_points : int
        Desired number of output points.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Decimated (x, y) arrays.
    """
    n = len(x)
    if len(y) != n:
        raise ValueError(
            f"x and y must have the same length, got {n} and {len(y)}"
        )
    if n <= target_points or target_points < 3:
        return x.copy(), y.copy()

    out_x = np.empty(target_points, dtype=x.dtype)
    out_y = np.empty(target_points, dtype=y.dtype)

    # Always keep first and last points
    out_x[0] = x[0]
    out_y[0] = y[0]
    out_x[-1] = x[-1]
    out_y[-1] = y[-1]

    bucket_size = (n - 2) / (target_points - 2)

    for i in range(1, target_points - 1):
        # Current bucket range
        bucket_start = int(round(1 + (i - 1) * bucket_size))
        bucket_end = int(round(1 + i * bucket_size))
        bucket_end = min(bucket_end, n - 1)
        # Guard: ensure bucket has at least one point
        if bucket_start >= bucket_end:
            bucket_end = bucket_start + 1

        # Next bucket average (for triangle area calculation)
        next_start = int(round(1 + i * bucket_size))
        next_end = int(round(1 + (i + 1) * bucket_size))
        next_end = min(next_end, n)
        if next_start >= n:
            next_start = n - 1
        avg_x = float(np.mean(x[next_start:next_end]))
        avg_y = float(np.mean(y[next_start:next_end]))

        # Find point in current bucket with largest triangle area
        best_area = -1.0
        best_idx = bucket_start
        px = float(out_x[i - 1])
        py = float(out_y[i - 1])

        for j in range(bucket_start, bucket_end):
            # Triangle area (using cross-product formula / 2)
            area = abs(
                (px - avg_x) * (float(y[j]) - py)
                - (px - float(x[j])) * (avg_y - py)
            )
            if area > best_area:
                best_area = area
                best_idx = j

        out_x[i] = x[best_idx]
        out_y[i] = y[best_idx]

    return out_x, out_y


def decimate_raw_signal(
    signal: "RawSignalSeries",
    target_points: int = 5000,
    start: int = 0,
    stop: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate a RawSignalSeries for display.

    Parameters
    ----------
    signal : RawSignalSeries
        The raw signal (may be memmap-backed).
    target_points : int
        Number of display points.
    start, stop : int
        Sample range to decimate.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(time_sec, values)`` decimated for plotting.
    """
    if stop is None:
        stop = signal.n_samples

    values_view = np.asarray(signal.y_values[start:stop])
    keep = _finite_decimation_indices(values_view, target_points)
    if len(keep) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    values = np.asarray(values_view[keep], dtype=np.float64)

    if signal.x_time_sec is not None:
        time_view = np.asarray(signal.x_time_sec[start:stop])
        time = np.asarray(time_view[keep], dtype=np.float64)
    else:
        sample_idx = start + keep
        time = sample_idx.astype(np.float64, copy=False) / signal.sampling_rate_hz

    return time, values


def lttb_decimate_vectorized(
    x: np.ndarray,
    y: np.ndarray,
    target_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized LTTB — faster for very large arrays (>100K points).

    Uses numpy operations for bucket processing instead of a Python loop.
    Slightly less accurate than the pure LTTB at bucket boundaries
    but 5-10x faster for multi-million point signals.
    """
    n = len(x)
    if n <= target_points or target_points < 3:
        return x.copy(), y.copy()

    # Min-max pre-decimation: take every bucket's min and max
    # This is the approach used by Plotly/Dash for streaming data.
    # It's not true LTTB but preserves all extremes.
    bucket_size = max(1, n // (target_points // 2))
    n_buckets = n // bucket_size

    indices = []
    indices.append(0)  # keep first

    for b in range(n_buckets):
        b_start = b * bucket_size
        b_end = min(b_start + bucket_size, n)
        chunk_y = y[b_start:b_end]
        finite = np.isfinite(chunk_y)
        if not np.any(finite):
            continue
        # Keep min and max indices within bucket
        finite_vals = chunk_y.copy()
        finite_vals[~finite] = np.inf
        min_idx = b_start + int(np.argmin(finite_vals))
        finite_vals[~finite] = -np.inf
        max_idx = b_start + int(np.argmax(finite_vals))
        # Add in time order
        if min_idx <= max_idx:
            indices.extend([min_idx, max_idx])
        else:
            indices.extend([max_idx, min_idx])

    indices.append(n - 1)  # keep last

    # Deduplicate and sort
    indices = sorted(set(indices))
    indices = np.array(indices, dtype=int)

    # If still too many, apply true LTTB on the reduced set
    if len(indices) > target_points:
        return lttb_decimate(x[indices], y[indices], target_points)

    return x[indices], y[indices]
