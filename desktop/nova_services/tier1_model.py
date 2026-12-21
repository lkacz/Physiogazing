"""
Tier 1 data model — raw continuous signals with memory-mapped backing.

Designed for large recordings (500 MB+, 1 h at 1 kHz, 7+ channels).
Raw data is stored as numpy memmap files, paged by the OS on demand.
Only the active processing window lives in physical RAM.

Key types
---------
RawSignalSeries
    One raw continuous channel backed by a memmap array.
RawSignalStore
    Collection of all raw channels for a session, with the memmap
    cache directory and metadata.
SignalQualityReport
    Per-channel quality assessment (SNR, saturation, lead-off).
ECGDetectionResult
    R-peak positions, IBI, HR, beat annotations from one ECG channel.
EpochFeatureResult
    Windowed features (RMS, vector magnitude, counts) from accel/gyro.
"""

from __future__ import annotations

import copy
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Sampling rate estimation
# ------------------------------------------------------------------

def estimate_sampling_rate(time_values: np.ndarray) -> float:
    """Estimate uniform sampling rate from timestamps.

    Uses the median of the first 10 000 strictly positive time diffs.

    Raises
    ------
    ValueError
        If the sampling rate cannot be determined (< 2 samples or
        invalid timestamp values).
    """
    time_values = _as_1d_array(time_values, "time_values", dtype=np.float64)
    if len(time_values) < 2:
        raise ValueError(
            "Cannot estimate sampling rate: need at least 2 timestamps, "
            f"got {len(time_values)}."
        )
    if not np.all(np.isfinite(time_values)):
        raise ValueError(
            "Cannot estimate sampling rate: timestamps must contain finite values."
        )
    all_diffs = np.diff(time_values)
    n_non_increasing = int(np.sum(all_diffs <= 0.0))
    if n_non_increasing:
        raise ValueError(
            "Cannot estimate sampling rate: timestamps must be strictly "
            f"increasing; found {n_non_increasing} non-increasing step(s)."
        )
    diffs = all_diffs[:min(10000, len(all_diffs))]
    finite_pos = diffs[(np.isfinite(diffs)) & (diffs > 0)]
    if len(finite_pos) == 0:
        raise ValueError(
            "Cannot estimate sampling rate: no positive finite time diffs "
            "found in the first 10 000 samples."
        )
    median_dt = float(np.median(finite_pos))
    if median_dt <= 0:
        raise ValueError(
            "Cannot estimate sampling rate: median time diff is non-positive."
        )
    # Return the numeric estimate itself.  Formatting/rounding belongs at
    # display/export boundaries; quantizing here drifts synthesized time axes.
    return float(1.0 / median_dt)


# ------------------------------------------------------------------
# Chunk iterator
# ------------------------------------------------------------------

def iter_chunks(
    n_samples: int,
    chunk_size: int,
    overlap: int = 0,
) -> Iterator[tuple[int, int]]:
    """Yield (start, stop) index pairs for chunked processing.

    Parameters
    ----------
    n_samples : int
        Total number of samples.
    chunk_size : int
        Number of samples per chunk.
    overlap : int
        Number of overlapping samples between consecutive chunks.
        Used to avoid edge effects in filters / rolling windows.
        Consumers are responsible for trimming or merging the overlap
        regions to avoid double-counting.

    Yields
    ------
    tuple[int, int]
        ``(start, stop)`` indices.  The overlap region is included at
        the end of each chunk except the last.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError(
            f"chunk_size ({chunk_size}) must be > overlap ({overlap})"
        )
    start = 0
    while start < n_samples:
        stop = min(start + chunk_size, n_samples)
        yield start, stop
        if stop >= n_samples:
            break
        start += step


# ------------------------------------------------------------------
# Raw signal
# ------------------------------------------------------------------

@dataclass
class RawSignalSeries:
    """One raw continuous signal at a uniform sampling rate.

    The ``y_values`` array may be a regular numpy array (for small
    signals) or a ``numpy.memmap`` (for large recordings).  All access
    patterns should work with either backing.

    Attributes
    ----------
    signal_id : str
        Canonical identifier, e.g. ``"adi_ecg:ECG_II"``.
    name : str
        Column name from the source file.
    source : str
        Source tag, e.g. ``"adi_ecg"``.
    sampling_rate_hz : float
        Uniform sampling rate in Hz.
    n_samples : int
        Total number of samples (avoids len() on memmap which loads all).
    y_values : np.ndarray
        Signal values.  May be a memmap.
    x_time_sec : np.ndarray | None
        Explicit timestamps (if non-uniform or phase-shifted).  If None,
        timestamps are computed as ``np.arange(n_samples) / sampling_rate_hz``.
    quality_mask : np.ndarray | None
        Per-sample boolean mask.  ``True`` = good quality.
    metadata : dict
        Arbitrary metadata (unit, channel number, ADC range, …).
    """

    signal_id: str
    name: str
    source: str
    sampling_rate_hz: float
    n_samples: int
    y_values: np.ndarray  # may be memmap
    x_time_sec: np.ndarray | None = None
    quality_mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # Cached full-range time axis (populated on first full-range request)
    _cached_full_time: np.ndarray | None = field(

        default=None, init=False, repr=False, compare=False,
    )
    _provenance_scope: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        try:
            fs = float(self.sampling_rate_hz)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"sampling_rate_hz must be a finite positive number, "
                f"got {self.sampling_rate_hz!r}"
            ) from exc
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(
                f"sampling_rate_hz must be a finite positive number, "
                f"got {self.sampling_rate_hz}"
            )
        if not isinstance(self.n_samples, (int, np.integer)) or self.n_samples < 0:
            raise ValueError(
                f"n_samples must be a non-negative integer, got {self.n_samples!r}"
            )
        self.y_values = _as_1d_array(
            self.y_values,
            "y_values",
            preserve_subclass=True,
        )
        if self.y_values.dtype.kind not in "biuf":
            raise ValueError(
                "y_values must contain one-dimensional real numeric values"
            )
        if len(self.y_values) != self.n_samples:
            raise ValueError(
                f"y_values length ({len(self.y_values)}) != n_samples ({self.n_samples})"
            )
        if self.x_time_sec is not None:
            self.x_time_sec = _as_1d_array(
                self.x_time_sec,
                "x_time_sec",
                preserve_subclass=True,
            )
            if len(self.x_time_sec) != self.n_samples:
                raise ValueError(
                    f"x_time_sec length ({len(self.x_time_sec)}) != n_samples ({self.n_samples})"
                )
            _validate_strictly_increasing_time_axis(
                self.x_time_sec,
                "x_time_sec",
            )
        if self.quality_mask is not None:
            self.quality_mask = _as_1d_array(
                self.quality_mask,
                "quality_mask",
                preserve_subclass=True,
            )
            if self.quality_mask.dtype.kind != "b":
                raise ValueError("quality_mask must be a boolean array")
            if len(self.quality_mask) != self.n_samples:
                raise ValueError(
                    f"quality_mask length ({len(self.quality_mask)}) != n_samples ({self.n_samples})"
                )

    # ------------------------------------------------------------------
    # Computed time axis
    # ------------------------------------------------------------------

    def get_time_sec(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """Return the time axis for a sample range.

        If *x_time_sec* is set, returns the slice.  Otherwise computes
        from sampling rate.  The full-range result is cached so that
        repeated calls (e.g. from peak detection, quality assessment,
        and epoch processing) do not re-allocate the array.
        """
        if stop is None:
            stop = self.n_samples
        if self.x_time_sec is not None:
            return np.asarray(self.x_time_sec[start:stop])

        # Full-range request — use or populate cache
        if start == 0 and stop == self.n_samples:
            if self._cached_full_time is None:
                self._cached_full_time = (
                    np.arange(self.n_samples, dtype=np.float64)
                    / self.sampling_rate_hz
                )
            return self._cached_full_time

        # Sub-range request — slice from cached full if available
        if self._cached_full_time is not None:
            return self._cached_full_time[start:stop]

        return np.arange(start, stop, dtype=np.float64) / self.sampling_rate_hz

    def get_chunk(self, start: int, stop: int) -> np.ndarray:
        """Read a chunk of values into RAM (copies from memmap)."""
        return np.array(self.y_values[start:stop], dtype=np.float64)

    @property
    def duration_sec(self) -> float:
        """Total recording duration in seconds."""
        if self.sampling_rate_hz <= 0:
            raise ValueError(
                f"Cannot compute duration: sampling_rate_hz={self.sampling_rate_hz} "
                f"is non-positive for signal '{self.signal_id}'."
            )
        return self.n_samples / self.sampling_rate_hz

    @property
    def unit(self) -> str:
        return self.metadata.get("unit", "")

    def iter_chunks(
        self, chunk_sec: float = 30.0, overlap_sec: float = 2.0,
    ) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        """Iterate over time-based chunks, yielding (start, stop, time, values).

        Parameters
        ----------
        chunk_sec : float
            Chunk duration in seconds.
        overlap_sec : float
            Overlap in seconds (for filter edge handling).

        Yields
        ------
        tuple[int, int, np.ndarray, np.ndarray]
            ``(start_idx, stop_idx, time_sec, values)``
        """
        chunk_size = max(1, int(round(chunk_sec * self.sampling_rate_hz)))
        overlap = max(0, int(round(overlap_sec * self.sampling_rate_hz)))
        for start, stop in iter_chunks(self.n_samples, chunk_size, overlap):
            time = self.get_time_sec(start, stop)
            values = self.get_chunk(start, stop)
            yield start, stop, time, values

    def readonly_copy(self) -> "RawSignalSeries":
        """Return an independent channel object for read-only use.

        The copy is a distinct ``RawSignalSeries`` instance, so releasing the
        live channel (``nova_services.tier1_store.release_raw_signal_memmaps``
        rebinds ``y_values``/``n_samples``) cannot reach through it and empty
        a cached session.

        A memmap-backed ``y_values`` is shared rather than copied: copying it
        would page the whole recording into RAM, which is exactly what the
        memmap backing exists to avoid.  Raw channels are never written in
        place, so sharing the mapping is safe; only the attribute rebinding
        had to be isolated.
        """
        y_values = self.y_values
        if not isinstance(y_values, np.memmap):
            y_values = y_values.copy()
        copied = RawSignalSeries(
            signal_id=self.signal_id,
            name=self.name,
            source=self.source,
            sampling_rate_hz=self.sampling_rate_hz,
            n_samples=self.n_samples,
            y_values=y_values,
            x_time_sec=(
                self.x_time_sec.copy() if self.x_time_sec is not None else None
            ),
            quality_mask=(
                self.quality_mask.copy() if self.quality_mask is not None else None
            ),
            metadata=copy.deepcopy(self.metadata),
        )
        copied._provenance_scope = self._provenance_scope
        return copied

    def __len__(self) -> int:
        return self.n_samples

    def __repr__(self) -> str:
        dur = self.duration_sec
        return (
            f"RawSignalSeries(signal_id={self.signal_id!r}, "
            f"fs={self.sampling_rate_hz:.0f} Hz, "
            f"n={self.n_samples}, dur={dur:.1f}s)"
        )


# ------------------------------------------------------------------
# Raw signal store (per-session collection)
# ------------------------------------------------------------------

@dataclass
class RawSignalStore:
    """All raw channels for one session, with memmap-backed storage.

    Supports the context manager protocol for deterministic release
    of memmap file handles::

        with store:
            process(store.channels)
        # memmap references released

    Attributes
    ----------
    cache_dir : Path | None
        Directory containing ``.npy`` memmap files.  None if signals
        are held in regular arrays (small recordings).
    channels : dict[str, RawSignalSeries]
        Signal_id → RawSignalSeries.
    metadata : dict
        Session-level raw metadata (file paths, parse timestamp, …).
    """

    cache_dir: Path | None = None
    channels: dict[str, RawSignalSeries] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    _closed: bool = field(default=False, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    @property
    def total_samples(self) -> int:
        return sum(ch.n_samples for ch in self.channels.values())

    @property
    def total_bytes(self) -> int:
        """Estimated memory footprint if fully loaded."""
        return sum(ch.n_samples * 8 for ch in self.channels.values())

    def close(self) -> None:
        """Release memmap file handles by dropping array references.

        Thread-safe: uses a lock to prevent concurrent access during
        teardown.  After calling ``close()``, channel arrays are empty
        and ``n_samples`` is 0.
        """
        with self._lock:
            if self._closed:
                return
            _empty = np.array([], dtype=np.float64)
            for ch in self.channels.values():
                ch.y_values = _empty
                ch.x_time_sec = None
                ch.quality_mask = None
                ch.n_samples = 0
            self._closed = True
        logger.debug("RawSignalStore closed (%d channels released).", len(self.channels))

    def __enter__(self) -> "RawSignalStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        n = len(self.channels)
        mb = self.total_bytes / (1024 * 1024)
        closed = ", closed" if self._closed else ""
        return f"RawSignalStore(n_channels={n}, size={mb:.1f} MB{closed})"


# ------------------------------------------------------------------
# Processing results
# ------------------------------------------------------------------

@dataclass
class SignalQualityReport:
    """Signal quality assessment for one raw channel.

    All fields are populated; nothing is silently omitted.
    """

    signal_id: str
    snr_db: float
    baseline_wander_amplitude: float
    saturation_fraction: float
    lead_off_detected: bool
    per_window_snr: np.ndarray
    per_window_quality: np.ndarray  # dtype=U8, values: "good"/"marginal"/"bad"
    overall_quality: str  # "good" / "marginal" / "bad"
    warnings: list[str] = field(default_factory=list)

    def is_acceptable(self) -> bool:
        return self.overall_quality != "bad"


def _as_1d_array(
    values: Any,
    field_name: str,
    *,
    dtype: Any | None = None,
    preserve_subclass: bool = False,
) -> np.ndarray:
    try:
        if preserve_subclass:
            arr = np.asanyarray(values, dtype=dtype)
        else:
            arr = np.asarray(values, dtype=dtype)
    except (TypeError, ValueError) as exc:
        if dtype is not None:
            raise ValueError(f"{field_name} must contain numeric values") from exc
        raise ValueError(f"{field_name} must be a one-dimensional array") from exc
    if arr.ndim != 1:
        raise ValueError(f"{field_name} must be a one-dimensional array")
    return arr


def _validate_nonnegative_monotonic_axis(
    values: np.ndarray,
    field_name: str,
    *,
    integer: bool = False,
    monotonic: bool = True,
) -> None:
    numeric = _as_1d_array(values, field_name, dtype=np.float64)
    if len(numeric) == 0:
        return
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{field_name} must contain finite values")
    if np.any(numeric < 0.0):
        raise ValueError(f"{field_name} must contain non-negative values")
    if integer and np.any(np.floor(numeric) != numeric):
        raise ValueError(f"{field_name} must contain integer values")
    if monotonic and len(numeric) > 1 and np.any(np.diff(numeric) < 0.0):
        raise ValueError(f"{field_name} must be non-decreasing")


def _validate_strictly_increasing_time_axis(
    values: np.ndarray,
    field_name: str,
) -> None:
    numeric = _as_1d_array(values, field_name, dtype=np.float64)
    if len(numeric) == 0:
        return
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{field_name} must contain finite values")
    if len(numeric) > 1 and np.any(np.diff(numeric) <= 0.0):
        raise ValueError(f"{field_name} must be strictly increasing")


def _validate_nonnegative_intervals(values: np.ndarray, field_name: str) -> None:
    numeric = _as_1d_array(values, field_name, dtype=np.float64)
    if len(numeric) == 0:
        return
    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"{field_name} must contain finite values")
    if np.any(numeric < 0.0):
        raise ValueError(f"{field_name} must contain non-negative values")


def _validate_rate_values(values: np.ndarray, field_name: str) -> None:
    numeric = _as_1d_array(values, field_name, dtype=np.float64)
    if len(numeric) == 0:
        return
    if np.any(np.isinf(numeric)):
        raise ValueError(f"{field_name} must not contain infinite values")
    finite = np.isfinite(numeric)
    if np.any(numeric[finite] < 0.0):
        raise ValueError(f"{field_name} must contain non-negative finite values")


@dataclass
class ECGDetectionResult:
    """R-peak detection output for one ECG channel."""

    signal_id: str
    r_peak_indices: np.ndarray
    r_peak_times_sec: np.ndarray
    ibi_ms: np.ndarray
    hr_bpm: np.ndarray
    beat_annotations: np.ndarray  # "N" normal, "E" ectopic, "A" artifact, "S" interval restart
    quality_report: SignalQualityReport
    processing_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.r_peak_indices = _as_1d_array(self.r_peak_indices, "r_peak_indices")
        self.r_peak_times_sec = _as_1d_array(
            self.r_peak_times_sec,
            "r_peak_times_sec",
        )
        self.ibi_ms = _as_1d_array(self.ibi_ms, "ibi_ms")
        self.hr_bpm = _as_1d_array(self.hr_bpm, "hr_bpm")
        self.beat_annotations = _as_1d_array(
            self.beat_annotations,
            "beat_annotations",
        )
        if not (len(self.r_peak_indices) == len(self.r_peak_times_sec) == len(self.beat_annotations)):
            raise ValueError(
                f"r_peak_indices ({len(self.r_peak_indices)}), r_peak_times_sec "
                f"({len(self.r_peak_times_sec)}), and beat_annotations "
                f"({len(self.beat_annotations)}) must have equal length"
            )
        _validate_nonnegative_monotonic_axis(
            self.r_peak_indices,
            "r_peak_indices",
            integer=True,
            monotonic=False,
        )
        _validate_nonnegative_monotonic_axis(
            self.r_peak_times_sec,
            "r_peak_times_sec",
        )
        if len(self.ibi_ms) != len(self.hr_bpm):
            raise ValueError(
                f"ibi_ms ({len(self.ibi_ms)}) and hr_bpm ({len(self.hr_bpm)}) must have equal length"
            )
        _validate_nonnegative_intervals(self.ibi_ms, "ibi_ms")
        _validate_rate_values(self.hr_bpm, "hr_bpm")
        n = len(self.r_peak_indices)
        if n > 0 and len(self.ibi_ms) != n - 1:
            raise ValueError(
                f"ibi_ms length ({len(self.ibi_ms)}) must be N-1 ({n - 1}) "
                f"where N is the number of R-peaks ({n})"
            )

    @property
    def n_beats(self) -> int:
        return len(self.r_peak_indices)

    @property
    def n_ectopic(self) -> int:
        return int(np.sum(self.beat_annotations == "E"))

    @property
    def n_artifact(self) -> int:
        return int(np.sum(self.beat_annotations == "A"))

    @property
    def n_restart_after_invalid(self) -> int:
        return int(np.sum(self.beat_annotations == "S"))


@dataclass
class RespiratoryResult:
    """Breath detection output for one respiratory channel.

    ``breath_annotations`` uses the same convention as ECG:
    ``"N"`` (normal), ``"S"`` (short interval, suspect), ``"L"`` (long
    interval), ``"A"`` (artifact boundary / NaN-adjacent).

    When the respbelt pipeline is active, additional per-breath and
    per-window arrays are populated (amplitudes, SQI, depth, RVT, etc.).
    """

    signal_id: str
    breath_peak_indices: np.ndarray
    breath_peak_times_sec: np.ndarray
    breath_intervals_sec: np.ndarray
    breath_rate_bpm: np.ndarray  # per-interval instantaneous rate
    breath_annotations: np.ndarray  # "N"/"S"/"L"/"A", length = n_breaths
    quality_report: SignalQualityReport
    processing_params: dict[str, Any] = field(default_factory=dict)

    # ── respbelt enrichments (None when respbelt is disabled) ────────
    breath_amplitudes: np.ndarray | None = None
    """Per-breath peak-to-trough amplitude (relative depth).  Same
    length as ``breath_peak_indices``."""

    window_times_sec: np.ndarray | None = None
    """Mid-point times for each analysis window (seconds)."""
    window_rr_fused_bpm: np.ndarray | None = None
    """Fused respiratory rate per window (breaths/min).  NaN for
    low-confidence windows."""
    window_depth_rel: np.ndarray | None = None
    """Median relative depth per window."""
    window_rvt: np.ndarray | None = None
    """Respiratory volume per time per window (relative, not calibrated)."""
    window_sqi: np.ndarray | None = None
    """Signal quality index per window (0--1)."""
    window_confidence: np.ndarray | None = None
    """Output confidence per window (0--1)."""

    respbelt_summary_rr_bpm: float = float("nan")
    """Session-level median fused RR (breaths/min)."""
    respbelt_summary_depth_rel: float = float("nan")
    """Session-level median relative depth."""
    respbelt_summary_sqi: float = float("nan")
    """Session-level mean SQI."""

    # ── Sigh detection outputs (respbelt primary path only) ───────
    is_sigh: np.ndarray | None = None
    """Per-breath sigh flag (boolean array, length = n_breaths).  True
    when belt-derived relative excursion exceeds
    ``sigh_multiplier * local_baseline_amplitude``.  For single-belt
    recordings this is a RELATIVE-excursion label; it is never
    interpretable as absolute tidal volume."""
    sigh_amplitude_ratios: np.ndarray | None = None
    """Per-breath ratio (amplitude / local_baseline).  NaN when the
    rolling baseline did not yet have enough breaths."""
    window_n_sighs: np.ndarray | None = None
    """Per-window count of sighs whose peak fell inside the window."""
    respbelt_summary_n_sighs: int = 0
    """Session-level count of sighs across all breaths."""
    respbelt_summary_sigh_rate_per_min: float = float("nan")
    """Session-level sighs per minute (n_sighs / duration * 60)."""

    # ── Extended per-breath detail (respbelt primary path only) ────────
    # These were missing from the Tier 1 CSV export, preventing
    # reviewers from reproducing sigh amplitudes, validating the SQI
    # gate that decides which breaths enter the sigh baseline, or
    # mapping a breath to its respiratory cycle.
    breath_insp_onset_sec: np.ndarray | None = None
    """Inspiratory onset time (preceding-trough time) per breath."""
    breath_trough_sec: np.ndarray | None = None
    """Following-trough time per breath; NaN when no trailing trough."""
    breath_sqi: np.ndarray | None = None
    """Per-breath local quality score (0-1).  Same metric the sigh
    classifier gates against via ``sigh_min_quality``."""
    breath_rvt: np.ndarray | None = None
    """Per-breath simplified Birn-2006 RVT (amp/cycle_dur).  See
    ``processing_params['rvt_method']`` for the variant disclosure."""
    breath_context_label: np.ndarray | None = None
    """Per-breath context string (e.g. 'rest', 'talking').  Used by
    separate-context sigh baselining; empty string when unset."""

    def __post_init__(self) -> None:
        self.breath_peak_indices = _as_1d_array(
            self.breath_peak_indices,
            "breath_peak_indices",
        )
        self.breath_peak_times_sec = _as_1d_array(
            self.breath_peak_times_sec,
            "breath_peak_times_sec",
        )
        self.breath_intervals_sec = _as_1d_array(
            self.breath_intervals_sec,
            "breath_intervals_sec",
        )
        self.breath_rate_bpm = _as_1d_array(
            self.breath_rate_bpm,
            "breath_rate_bpm",
        )
        self.breath_annotations = _as_1d_array(
            self.breath_annotations,
            "breath_annotations",
        )
        if not (
            len(self.breath_peak_indices)
            == len(self.breath_peak_times_sec)
            == len(self.breath_annotations)
        ):
            raise ValueError(
                f"breath_peak_indices ({len(self.breath_peak_indices)}), "
                f"breath_peak_times_sec ({len(self.breath_peak_times_sec)}), "
                f"and breath_annotations ({len(self.breath_annotations)}) "
                "must have equal length"
            )
        _validate_nonnegative_monotonic_axis(
            self.breath_peak_indices,
            "breath_peak_indices",
            integer=True,
            monotonic=False,
        )
        _validate_nonnegative_monotonic_axis(
            self.breath_peak_times_sec,
            "breath_peak_times_sec",
        )
        if len(self.breath_intervals_sec) != len(self.breath_rate_bpm):
            raise ValueError(
                f"breath_intervals_sec ({len(self.breath_intervals_sec)}) and "
                f"breath_rate_bpm ({len(self.breath_rate_bpm)}) must have equal length"
            )
        _validate_nonnegative_intervals(
            self.breath_intervals_sec,
            "breath_intervals_sec",
        )
        _validate_rate_values(self.breath_rate_bpm, "breath_rate_bpm")
        n = len(self.breath_peak_times_sec)
        if n > 0 and len(self.breath_intervals_sec) != n - 1:
            raise ValueError(
                f"breath_intervals_sec ({len(self.breath_intervals_sec)}) must have "
                f"length N-1={n - 1} for {n} breaths"
            )

    @property
    def n_breaths(self) -> int:
        return len(self.breath_peak_indices)

    @property
    def n_artifact(self) -> int:
        return int(np.sum(self.breath_annotations == "A"))

    @property
    def n_suspect(self) -> int:
        return int(np.sum((self.breath_annotations == "S") | (self.breath_annotations == "L")))


@dataclass
class PPGDetectionResult:
    """Pulse peak detection output for one PPG channel.

    ``beat_annotations`` mirrors ECG: ``"N"`` (normal), ``"E"``
    (ectopic — PPI deviates from local median), ``"A"`` (artifact —
    PPI outside physiologic range).

    .. note:: PPG pulse timing is not assumed interchangeable with ECG R-R
       timing. Agreement depends on the sensor, site, motion, detector,
       population, and protocol. The exported signal is named ``HR_PPG`` to
       distinguish it from ECG ``HR``.
    """

    signal_id: str
    pulse_peak_indices: np.ndarray
    pulse_peak_times_sec: np.ndarray
    ppi_ms: np.ndarray  # pulse-to-pulse intervals
    hr_bpm: np.ndarray  # instantaneous heart rate from PPG
    beat_annotations: np.ndarray  # "N"/"E"/"A"/"S", length = n_pulses
    quality_report: SignalQualityReport
    processing_params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pulse_peak_indices = _as_1d_array(
            self.pulse_peak_indices,
            "pulse_peak_indices",
        )
        self.pulse_peak_times_sec = _as_1d_array(
            self.pulse_peak_times_sec,
            "pulse_peak_times_sec",
        )
        self.ppi_ms = _as_1d_array(self.ppi_ms, "ppi_ms")
        self.hr_bpm = _as_1d_array(self.hr_bpm, "hr_bpm")
        self.beat_annotations = _as_1d_array(
            self.beat_annotations,
            "beat_annotations",
        )
        if not (len(self.pulse_peak_indices) == len(self.pulse_peak_times_sec) == len(self.beat_annotations)):
            raise ValueError(
                f"pulse_peak_indices ({len(self.pulse_peak_indices)}), pulse_peak_times_sec "
                f"({len(self.pulse_peak_times_sec)}), and beat_annotations "
                f"({len(self.beat_annotations)}) must have equal length"
            )
        _validate_nonnegative_monotonic_axis(
            self.pulse_peak_indices,
            "pulse_peak_indices",
            integer=True,
            monotonic=False,
        )
        _validate_nonnegative_monotonic_axis(
            self.pulse_peak_times_sec,
            "pulse_peak_times_sec",
        )
        if len(self.ppi_ms) != len(self.hr_bpm):
            raise ValueError(
                f"ppi_ms ({len(self.ppi_ms)}) and hr_bpm ({len(self.hr_bpm)}) must have equal length"
            )
        _validate_nonnegative_intervals(self.ppi_ms, "ppi_ms")
        _validate_rate_values(self.hr_bpm, "hr_bpm")
        n = len(self.pulse_peak_indices)
        if n > 0 and len(self.ppi_ms) != n - 1:
            raise ValueError(
                f"ppi_ms ({len(self.ppi_ms)}) must have length N-1={n - 1} for {n} pulses"
            )

    @property
    def n_pulses(self) -> int:
        return len(self.pulse_peak_indices)

    @property
    def n_ectopic(self) -> int:
        return int(np.sum(self.beat_annotations == "E"))

    @property
    def n_artifact(self) -> int:
        return int(np.sum(self.beat_annotations == "A"))

    @property
    def n_restart_after_invalid(self) -> int:
        return int(np.sum(self.beat_annotations == "S"))


@dataclass
class EpochFeatureResult:
    """Windowed features from accelerometry or gyroscopy."""

    source_label: str  # "accel" or "gyro"
    epoch_center_sec: np.ndarray
    epoch_start_sec: np.ndarray
    epoch_stop_sec: np.ndarray
    epoch_duration_sec: float
    rms_per_axis: dict[str, np.ndarray]  # {"x": [...], "y": [...], "z": [...]}
    vector_magnitude: np.ndarray | None = None
    activity_counts: np.ndarray | None = None
    processing_params: dict[str, Any] = field(default_factory=dict)

    @property
    def n_epochs(self) -> int:
        return len(self.epoch_center_sec)
