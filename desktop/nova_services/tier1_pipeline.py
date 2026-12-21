"""
Tier 1 processing engine — signal quality, ECG peak detection, epoch features.

All processing is chunk-aware: large signals are processed in time
windows with overlap to avoid filter edge effects.  No function in
this module loads an entire signal into RAM at once unless the signal
is short enough to fit within the configured memory cap.

Dependencies: scipy (filtering), neurokit2 (ECG peak detection).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable

import numpy as np
from scipy import ndimage as sp_ndimage
from scipy import signal as sp_signal

from nova_research.belt_motion import (
    analyze_motion,
    analyze_respiration,
    depth_parameters,
    motion_summary,
    respiration_summary,
)
from nova_research.ecg_rate import analyze_ecg, ecg_summary
from nova_research.intervals import peak_intervals_ms
from nova_research.pipeline_constants import (
    ECTOPIC_ROLLING_WINDOW,
    ECTOPIC_MIN_PERIODS,
    RESP_SUSPECT_THRESHOLD,
    PPG_POLARITY_FACTOR,
)
from nova_research.tier1_config import (
    ChunkedProcessingConfig,
    ECGProcessingConfig,
    AccelProcessingConfig,
    GyroProcessingConfig,
    RespiratoryProcessingConfig,
    PPGProcessingConfig,
    GenericRawConfig,
    SignalQualityConfig,
)
from nova_services.diagnostic_recorder import diag
from nova_services.tier1_model import (
    RawSignalSeries,
    SignalQualityReport,
    ECGDetectionResult,
    RespiratoryResult,
    PPGDetectionResult,
    EpochFeatureResult,
    iter_chunks,
)
from nova_services.tier1_annotations import (
    interval_valid_mask,
    mark_interval_restarts,
)
from nova_services.provenance_payloads import (
    provenance_scope,
    raw_waveform_payload,
)

logger = logging.getLogger(__name__)


_RAW_INGEST_STAGE = "raw_ingest"


def _raw_parent_lineage(signal: RawSignalSeries) -> dict[str, Any]:
    """Return the recorded raw parent identity for derived Tier-1 output."""
    scope = provenance_scope(signal)
    parent_hash = diag.provenance.get_output_hash(
        _RAW_INGEST_STAGE,
        signal.signal_id,
        scope=scope,
    )
    return {
        "parent_raw_signal_id": signal.signal_id,
        "parent_raw_stage": _RAW_INGEST_STAGE,
        "parent_raw_hash": parent_hash,
        "_provenance_scope": scope,
    }


def _verify_raw_ingest(signal: RawSignalSeries, *, stage: str) -> dict[str, Any]:
    """Verify the complete raw waveform at every public Tier-1 entry.

    Direct library callers may construct a ``RawSignalSeries`` without going
    through the session-ingest boundary.  In that case there is no recorded
    parent hash to compare and processing remains available, but the result
    lineage explicitly carries ``parent_raw_hash=None``.  Once an ingest
    record exists, any change to samples, timestamps, sampling rate, or device
    quality state is an integrity error and processing fails closed.
    """
    lineage = _raw_parent_lineage(signal)
    expected = lineage["parent_raw_hash"]
    if expected is None:
        scope = provenance_scope(signal)
        if scope is not None:
            diag.event(
                "provenance.missing_upstream",
                {
                    "from_stage": _RAW_INGEST_STAGE,
                    "to_stage": stage,
                    "signal_id": signal.signal_id,
                    "scope": scope,
                },
                level="error",
            )
            raise RuntimeError(
                f"Scoped raw waveform '{scope}::{signal.signal_id}' has no "
                f"recorded {_RAW_INGEST_STAGE} parent. Processing was blocked "
                "to prevent unverified values from reaching export. Reload "
                "the recording through the canonical ingest boundary."
            )
        return lineage

    actual = diag.provenance.verify_input(
        stage,
        _RAW_INGEST_STAGE,
        signal.signal_id,
        raw_waveform_payload(signal),
        scope=provenance_scope(signal),
    )
    if actual != expected:
        raise ValueError(
            f"Raw waveform provenance mismatch for '{signal.signal_id}' "
            f"at {stage}: expected {_RAW_INGEST_STAGE} hash {expected}, "
            f"got {actual}. Reload the recording before Tier 1 processing."
        )
    return lineage


def _raw_axes_parent_lineage(
    axes: dict[str, RawSignalSeries],
) -> dict[str, dict[str, Any]]:
    """Return deterministic per-axis raw parent lineage."""
    return {
        str(axis): _raw_parent_lineage(signal)
        for axis, signal in sorted(axes.items(), key=lambda item: str(item[0]))
    }


def _require_uniform_raw_signal(
    signal: RawSignalSeries,
    *,
    context: str,
    tolerance_fraction: float = 1e-3,
) -> None:
    """Fail closed when an index-domain operation sees irregular sampling.

    scipy and NeuroKit operations in this module interpret sample index as a
    uniform time grid.  Explicit timestamps are retained for phase alignment,
    but their local steps must agree with the declared sampling rate.  Actual
    resampling belongs at an explicit import/processing boundary where its
    method and provenance can be recorded; it must never happen implicitly.
    """
    if signal.x_time_sec is None or signal.n_samples < 2:
        return
    axis = np.asarray(signal.x_time_sec, dtype=np.float64)
    diffs = np.diff(axis)
    nominal_dt = 1.0 / float(signal.sampling_rate_hz)
    absolute_tolerance = max(1e-9, nominal_dt * 1e-6)
    if (
        not np.all(np.isfinite(diffs))
        or np.any(diffs <= 0.0)
        or not np.allclose(
            diffs,
            nominal_dt,
            rtol=tolerance_fraction,
            atol=absolute_tolerance,
        )
    ):
        finite = diffs[np.isfinite(diffs)]
        min_dt = float(np.min(finite)) if finite.size else float("nan")
        max_dt = float(np.max(finite)) if finite.size else float("nan")
        diag.event(
            "tier1.non_uniform_sampling_blocked",
            {
                "signal_id": signal.signal_id,
                "context": context,
                "nominal_dt": nominal_dt,
                "actual_dt_min": min_dt,
                "actual_dt_max": max_dt,
            },
            level="error",
        )
        raise ValueError(
            f"{context} requires uniformly sampled data, but channel "
            f"'{signal.signal_id}' has time steps from {min_dt:.9g} to "
            f"{max_dt:.9g} seconds versus the declared {nominal_dt:.9g}. "
            "Explicitly resample the channel onto a uniform grid before "
            "Tier 1 processing."
        )


def _raw_invalid_sample_mask(
    signal: RawSignalSeries,
    values: np.ndarray | None = None,
) -> np.ndarray:
    """Return samples unusable due to value or device-quality state."""
    if values is None:
        values = signal.get_chunk(0, signal.n_samples)
    arr = np.asarray(values)
    if arr.ndim != 1 or len(arr) != signal.n_samples:
        raise ValueError(
            f"Raw values for '{signal.signal_id}' must be one-dimensional "
            f"with length {signal.n_samples}."
        )
    invalid = ~np.isfinite(arr)
    if signal.quality_mask is not None:
        quality = np.asarray(signal.quality_mask, dtype=bool)
        invalid = invalid | ~quality
    return np.asarray(invalid, dtype=bool)


def _mask_invalid_raw_values(
    signal: RawSignalSeries,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float values with all invalid samples represented as NaN."""
    invalid = _raw_invalid_sample_mask(signal, values)
    masked = np.asarray(values, dtype=np.float64).copy()
    masked[invalid] = np.nan
    return masked, invalid


def _raw_validity_provenance(
    signal: RawSignalSeries,
    invalid_sample_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Disclose non-finite and device-quality rejection independently."""
    n_samples = int(signal.n_samples)
    if n_samples == 0:
        return {
            "nonfinite_fraction": 0.0,
            "quality_mask_rejected_fraction": 0.0,
            "invalid_sample_fraction": 0.0,
            "usable_sample_fraction": 0.0,
        }

    invalid = None
    if invalid_sample_mask is not None:
        invalid = np.asarray(invalid_sample_mask, dtype=bool).reshape(-1)
        if len(invalid) != n_samples:
            raise ValueError(
                "invalid_sample_mask must match the raw signal length for "
                "validity provenance."
            )

    quality_mask_value = getattr(signal, "quality_mask", None)
    quality_mask: np.ndarray | None = None
    if quality_mask_value is not None:
        try:
            candidate_quality = np.asarray(
                quality_mask_value,
                dtype=bool,
            )
        except (TypeError, ValueError):
            candidate_quality = np.asarray([], dtype=bool)
        if candidate_quality.ndim == 1 and len(candidate_quality) == n_samples:
            quality_mask = candidate_quality

    n_nonfinite = 0
    n_quality_rejected = 0
    n_invalid = 0
    # Bound temporary boolean arrays for memmap-backed, multi-hour channels.
    for start in range(0, n_samples, 1_000_000):
        stop = min(n_samples, start + 1_000_000)
        nonfinite = ~np.isfinite(signal.get_chunk(start, stop))
        n_nonfinite += int(np.sum(nonfinite))
        if quality_mask is not None:
            quality_rejected = ~np.asarray(
                quality_mask[start:stop],
                dtype=bool,
            )
            n_quality_rejected += int(np.sum(quality_rejected))
        else:
            quality_rejected = None
        if invalid is not None:
            n_invalid += int(np.sum(invalid[start:stop]))
        elif quality_rejected is None:
            n_invalid += int(np.sum(nonfinite))
        else:
            n_invalid += int(np.sum(nonfinite | quality_rejected))

    return {
        "nonfinite_fraction": n_nonfinite / n_samples,
        "quality_mask_rejected_fraction": n_quality_rejected / n_samples,
        "invalid_sample_fraction": n_invalid / n_samples,
        "usable_sample_fraction": (n_samples - n_invalid) / n_samples,
    }


def _peak_intervals_cross_invalid_samples(
    peaks: np.ndarray,
    invalid_sample_mask: np.ndarray,
) -> np.ndarray:
    """Return intervals whose inclusive sample span touches invalid data."""
    peak_indices = np.asarray(peaks, dtype=int).reshape(-1)
    invalid = np.asarray(invalid_sample_mask, dtype=bool).reshape(-1)
    if peak_indices.size < 2:
        return np.zeros(0, dtype=bool)
    if (
        np.any(peak_indices < 0)
        or np.any(peak_indices >= len(invalid))
        or np.any(np.diff(peak_indices) <= 0)
    ):
        raise ValueError(
            "Peak indices must be strictly increasing and within the raw "
            "sample mask before interval-quality validation."
        )
    prefix = np.concatenate(
        (np.array([0], dtype=np.int64), np.cumsum(invalid, dtype=np.int64)),
    )
    invalid_counts = (
        prefix[peak_indices[1:] + 1] - prefix[peak_indices[:-1]]
    )
    return invalid_counts > 0


def _mark_invalid_interval_boundaries(
    annotations: np.ndarray,
    peaks: np.ndarray,
    invalid_sample_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mark both peaks bordering an invalid raw-sample span as artifacts."""
    out = np.asarray(annotations).copy()
    crossing = _peak_intervals_cross_invalid_samples(peaks, invalid_sample_mask)
    if crossing.size and bool(np.any(crossing)):
        out[:-1][crossing] = "A"
        out[1:][crossing] = "A"
    return out, crossing


def _rate_from_positive_intervals(
    intervals: np.ndarray,
    *,
    numerator: float,
) -> np.ndarray:
    intervals = np.asarray(intervals, dtype=np.float64)
    rates = np.full(intervals.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(intervals) & (intervals > 0.0)
    np.divide(float(numerator), intervals, out=rates, where=valid)
    return rates


def _compute_resp_hampel_trace(
    resp_filtered: np.ndarray,
    config: RespiratoryProcessingConfig,
    fs: float,
) -> dict[str, np.ndarray]:
    """Return the respiratory Hampel trace used for processing and preview.

    ``config.hampel_window_sec`` is the half-window in seconds.  Converted
    to samples at runtime so the physical window size is invariant under
    sampling-rate changes -- at fs=25 Hz and 500 Hz the same 0.1 s window
    sees the same physiological content.
    """
    half_w = max(1, int(round(float(config.hampel_window_sec) * float(fs))))
    threshold = float(config.hampel_threshold) * 1.4826
    values = np.asarray(resp_filtered, dtype=np.float64)
    n = len(values)
    local_median = np.full(n, np.nan, dtype=np.float64)
    local_mad = np.full(n, np.nan, dtype=np.float64)
    radius = np.full(n, np.nan, dtype=np.float64)
    spike_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return {
            "values": values,
            "median": local_median,
            "mad": local_mad,
            "radius": radius,
            "upper": local_median + radius,
            "lower": local_median - radius,
            "mask": spike_mask,
        }

    finite_mask = np.isfinite(values)
    if not bool(np.all(finite_mask)):
        for i in range(n):
            lo = max(0, i - half_w)
            hi = min(n, i + half_w + 1)
            win = values[lo:hi]
            finite_win = win[np.isfinite(win)]
            if len(finite_win) < 3:
                continue
            med = float(np.median(finite_win))
            mad = float(np.median(np.abs(finite_win - med)))
            if mad < 1e-15:
                mad = float(np.mean(np.abs(finite_win - med)))
                if mad < 1e-15:
                    continue
            local_median[i] = med
            local_mad[i] = mad
            radius[i] = threshold * mad
            if np.isfinite(values[i]) and abs(values[i] - med) > radius[i]:
                spike_mask[i] = True
    else:
        window = 2 * half_w + 1
        local_median = sp_ndimage.median_filter(
            values,
            size=window,
            mode="nearest",
        )
        abs_dev = np.abs(values - local_median)
        local_mad = sp_ndimage.median_filter(abs_dev, size=window, mode="nearest")
        zero_mad = local_mad < 1e-15
        if bool(np.any(zero_mad)):
            local_mean_abs = sp_ndimage.uniform_filter(
                abs_dev,
                size=window,
                mode="nearest",
            )
            local_mad = local_mad.copy()
            local_mad[zero_mad] = local_mean_abs[zero_mad]

        radius = threshold * local_mad
        spike_mask = local_mad >= 1e-15
        spike_mask &= abs_dev > radius

    upper = local_median + radius
    lower = local_median - radius
    return {
        "values": values,
        "median": local_median,
        "mad": local_mad,
        "radius": radius,
        "upper": upper,
        "lower": lower,
        "mask": spike_mask.astype(bool),
    }


def _suppress_resp_spikes_hampel(
    resp_filtered: np.ndarray,
    config: RespiratoryProcessingConfig,
    fs: float,
) -> np.ndarray:
    """Suppress isolated respiratory spikes with the canonical Hampel trace."""
    trace = _compute_resp_hampel_trace(resp_filtered, config, fs)
    values = trace["values"]
    spike_mask = np.asarray(trace["mask"], dtype=bool)
    if not bool(np.any(spike_mask)):
        return values.copy()

    suppressed = values.copy()
    suppressed[spike_mask] = trace["median"][spike_mask]
    return suppressed


# ------------------------------------------------------------------
# Peak-location refinement
# ------------------------------------------------------------------

def _refine_peaks_to_local_maxima(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    *,
    half_window_samples: int,
    left_bounds: np.ndarray | None = None,
    right_bounds: np.ndarray | None = None,
) -> np.ndarray:
    """Refine approximate peak indices to nearby native-signal maxima.

    The search stays inside ``guess +/- half_window_samples`` and any
    optional left/right bounds supplied by the caller. Within that
    neighborhood we prefer the local maximum nearest the original guess,
    falling back to the strongest finite sample when no local maximum is
    available.
    """
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    guesses = np.asarray(peak_indices, dtype=int).reshape(-1)
    if reference.size == 0 or guesses.size == 0:
        return np.array([], dtype=int)

    half_window = max(int(half_window_samples), 0)
    left = (
        None
        if left_bounds is None
        else np.asarray(left_bounds, dtype=int).reshape(-1)
    )
    right = (
        None
        if right_bounds is None
        else np.asarray(right_bounds, dtype=int).reshape(-1)
    )
    refined = guesses.copy()

    for i, guess_idx in enumerate(guesses):
        lo = max(0, int(guess_idx) - half_window)
        hi = min(reference.size - 1, int(guess_idx) + half_window)
        if left is not None and i < len(left):
            lo = max(lo, int(left[i]))
        if right is not None and i < len(right):
            hi = min(hi, int(right[i]))
        if hi < lo:
            continue

        segment = reference[lo:hi + 1]
        finite_mask = np.isfinite(segment)
        if not bool(np.any(finite_mask)):
            continue

        finite_segment = segment.copy()
        finite_segment[~finite_mask] = -np.inf
        if finite_segment.size == 1:
            refined[i] = lo
            continue

        order = max(
            1,
            min(
                max(1, half_window // 3),
                max(1, finite_segment.size // 6),
            ),
        )
        local_maxima = sp_signal.argrelmax(finite_segment, order=order)[0]

        edge_candidates: list[int] = []
        if finite_mask[0] and finite_segment[0] >= finite_segment[1]:
            edge_candidates.append(0)
        if finite_mask[-1] and finite_segment[-1] >= finite_segment[-2]:
            edge_candidates.append(finite_segment.size - 1)
        if edge_candidates:
            local_maxima = np.unique(
                np.concatenate(
                    [local_maxima, np.asarray(edge_candidates, dtype=int)],
                ),
            )

        if local_maxima.size > 0:
            candidate_values = finite_segment[local_maxima]
            strongest_value = float(np.max(candidate_values))
            tolerance = max(abs(strongest_value) * 0.10, 1e-12)
            strong_enough = candidate_values >= (strongest_value - tolerance)
            if bool(np.any(strong_enough)):
                local_maxima = local_maxima[strong_enough]
            candidate_abs = lo + local_maxima
            candidate_dist = np.abs(candidate_abs - int(guess_idx))
            nearest = local_maxima[candidate_dist == np.min(candidate_dist)]
            if nearest.size > 1:
                nearest_values = finite_segment[nearest]
                rel_idx = int(nearest[int(np.argmax(nearest_values))])
            else:
                rel_idx = int(nearest[0])
        else:
            max_value = np.max(finite_segment)
            strongest = np.flatnonzero(finite_segment == max_value)
            rel_idx = int(
                strongest[
                    int(
                        np.argmin(
                            np.abs((lo + strongest) - int(guess_idx)),
                        ),
                    )
                ],
            )

        refined[i] = lo + rel_idx

    return refined.astype(int, copy=False)


def _estimate_ecg_peak_polarity(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    *,
    half_window_samples: int,
) -> int:
    """Estimate whether this ECG lead's R deflections are positive or negative."""
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peak_indices, dtype=int).reshape(-1)
    if reference.size == 0 or peaks.size == 0:
        return 1
    half_window = max(int(half_window_samples), 1)
    positive: list[float] = []
    negative: list[float] = []
    for peak in peaks:
        if peak < 0 or peak >= reference.size:
            continue
        lo = max(0, int(peak) - half_window)
        hi = min(reference.size, int(peak) + half_window + 1)
        segment = reference[lo:hi]
        finite = segment[np.isfinite(segment)]
        if finite.size < 3:
            continue
        baseline = float(np.median(finite))
        positive.append(float(np.max(finite) - baseline))
        negative.append(float(baseline - np.min(finite)))
    if not positive or not negative:
        return 1
    pos = float(np.median(np.asarray(positive, dtype=np.float64)))
    neg = float(np.median(np.asarray(negative, dtype=np.float64)))
    if not np.isfinite(pos) or not np.isfinite(neg):
        return 1
    return -1 if neg > pos else 1


def _require_positive_finite_fs(fs: float, *, context: str) -> float:
    """Return fs as float, or raise when ECG timing cannot be trusted."""
    try:
        fs_value = float(fs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{context} requires a positive finite sampling rate; got {fs!r}."
        ) from exc
    if not np.isfinite(fs_value) or fs_value <= 0.0:
        raise ValueError(
            f"{context} requires a positive finite sampling rate; got {fs!r}."
        )
    return fs_value


def _refine_ecg_r_peaks_to_native_extrema(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    *,
    half_window_samples: int,
) -> np.ndarray:
    """Localize ECG R markers to native-sample raw QRS extrema.

    This is not display snapping or time rounding: the output remains integer
    sample indices from the original ECG array.  At 1000 Hz that means 1 ms
    timing resolution.  The search window is deliberately narrow and bounded by
    neighbouring candidates so false positives are not allowed to jump across
    beats; false-candidate rejection is handled separately by annotation.
    """
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peak_indices, dtype=int).reshape(-1)
    if reference.size == 0 or peaks.size == 0:
        return np.array([], dtype=int)

    _require_positive_finite_fs(
        fs,
        context="ECG R-peak native-extremum refinement",
    )

    half_window = max(1, int(half_window_samples))
    polarity = _estimate_ecg_peak_polarity(
        reference,
        peaks,
        half_window_samples=half_window,
    )
    refined = peaks.astype(int, copy=True)

    for i, guess_idx in enumerate(peaks):
        guess = int(guess_idx)
        lo = max(0, guess - half_window)
        hi = min(reference.size - 1, guess + half_window)
        if i > 0:
            lo = max(lo, int((int(peaks[i - 1]) + guess) // 2) + 1)
        if i + 1 < len(peaks):
            hi = min(hi, int((guess + int(peaks[i + 1])) // 2))
        if hi < lo:
            continue

        segment = reference[lo:hi + 1]
        finite_mask = np.isfinite(segment)
        if not bool(np.any(finite_mask)):
            continue
        finite = segment[finite_mask]
        baseline = float(np.median(finite)) if finite.size else 0.0
        score = (segment - baseline) if polarity >= 0 else (baseline - segment)
        score = np.asarray(score, dtype=np.float64)
        score[~finite_mask] = -np.inf
        best_score = float(np.max(score))
        if not np.isfinite(best_score):
            continue
        candidates = np.flatnonzero(score == best_score)
        if candidates.size == 0:
            continue
        abs_candidates = lo + candidates
        nearest_pos = int(np.argmin(np.abs(abs_candidates - guess)))
        refined[i] = int(abs_candidates[nearest_pos])

    return refined.astype(int, copy=False)


def _ecg_low_raw_prominence_artifact_mask(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    *,
    half_window_sec: float = 0.12,
    neighbour_beats: int = 5,
    min_prominence_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flag ECG detections whose raw-signal prominence is implausibly low.

    NeuroKit detects on a cleaned ECG, so a false candidate can sometimes
    survive at a small T-wave/baseline local maximum. RR spacing alone may
    still look plausible, which previously left these events labelled normal.
    Compare each candidate's raw local peak-to-baseline prominence with nearby
    detected beats and mark clear low-prominence outliers as artifacts.
    """
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peak_indices, dtype=int).reshape(-1)
    mask = np.zeros(peaks.shape, dtype=bool)
    prominences = np.full(peaks.shape, np.nan, dtype=np.float64)
    local_refs = np.full(peaks.shape, np.nan, dtype=np.float64)
    if reference.size == 0 or peaks.size == 0:
        return mask, prominences, local_refs

    fs_value = _require_positive_finite_fs(
        fs,
        context="ECG low-prominence artifact check",
    )

    half_window = max(1, int(round(float(half_window_sec) * fs_value)))
    for i, peak in enumerate(peaks):
        if peak < 0 or peak >= reference.size:
            continue
        peak_value = float(reference[peak])
        if not np.isfinite(peak_value):
            continue
        lo = max(0, int(peak) - half_window)
        hi = min(reference.size, int(peak) + half_window + 1)
        segment = reference[lo:hi]
        finite_segment = segment[np.isfinite(segment)]
        if finite_segment.size < 3:
            continue
        baseline = float(np.median(finite_segment))
        prominence = abs(peak_value - baseline)
        if np.isfinite(prominence):
            prominences[i] = prominence

    usable = np.isfinite(prominences) & (prominences > 0.0)
    if int(np.sum(usable)) < 3:
        return mask, prominences, local_refs
    global_ref = float(np.median(prominences[usable]))
    if not np.isfinite(global_ref) or global_ref <= 0.0:
        return mask, prominences, local_refs

    half_neighbours = max(1, int(neighbour_beats))
    ratio = max(0.0, float(min_prominence_ratio))
    for i, prominence in enumerate(prominences):
        if not np.isfinite(prominence) or prominence <= 0.0:
            continue
        lo = max(0, i - half_neighbours)
        hi = min(peaks.size, i + half_neighbours + 1)
        local = prominences[lo:hi]
        local = local[np.isfinite(local) & (local > 0.0)]
        reference_prominence = (
            float(np.median(local)) if local.size >= 3 else global_ref
        )
        if not np.isfinite(reference_prominence) or reference_prominence <= 0.0:
            continue
        local_refs[i] = reference_prominence
        mask[i] = prominence < (ratio * reference_prominence)
    return mask, prominences, local_refs


def _rescue_low_prominence_ecg_peaks_to_native_extrema(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    *,
    half_window_samples: int,
    min_prominence_ratio: float = 0.25,
) -> tuple[np.ndarray, int]:
    """Relocate onset/baseline ECG candidates to a nearby raw QRS apex.

    NeuroKit can occasionally return a candidate near the QRS onset. A narrow
    localization window will then leave the marker on a low-prominence baseline
    point even though the true apex is visually obvious a few dozen samples
    away. This rescue only runs for low-prominence outliers and only accepts a
    nearby native-sample extremum whose raw prominence is plausible relative to
    neighbouring beats.
    """
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peak_indices, dtype=int).reshape(-1)
    if reference.size == 0 or peaks.size == 0:
        return peaks.astype(int, copy=True), 0

    fs_value = _require_positive_finite_fs(
        fs,
        context="ECG low-prominence peak rescue",
    )

    low_mask, _prominences, refs = _ecg_low_raw_prominence_artifact_mask(
        reference,
        peaks,
        fs_value,
        min_prominence_ratio=min_prominence_ratio,
    )
    low_indices = np.flatnonzero(low_mask)
    if low_indices.size == 0:
        return peaks.astype(int, copy=True), 0

    half_window = max(1, int(half_window_samples))
    polarity_seed = peaks[~low_mask] if int(np.sum(~low_mask)) >= 2 else peaks
    polarity = _estimate_ecg_peak_polarity(
        reference,
        polarity_seed,
        half_window_samples=half_window,
    )

    rescued = peaks.astype(int, copy=True)
    n_rescued = 0
    for i in low_indices:
        i = int(i)
        peak = int(rescued[i])
        if peak < 0 or peak >= reference.size:
            continue
        ref_prominence = float(refs[i]) if i < refs.size else float("nan")
        if not np.isfinite(ref_prominence) or ref_prominence <= 0.0:
            continue

        lo = max(0, peak - half_window)
        hi = min(reference.size - 1, peak + half_window)
        if i > 0:
            lo = max(lo, int((int(rescued[i - 1]) + peak) // 2) + 1)
        if i + 1 < rescued.size:
            hi = min(hi, int((peak + int(rescued[i + 1])) // 2))
        if hi < lo:
            continue

        segment = reference[lo:hi + 1]
        finite_mask = np.isfinite(segment)
        if not bool(np.any(finite_mask)):
            continue
        finite = segment[finite_mask]
        baseline = float(np.median(finite)) if finite.size else 0.0
        score = (segment - baseline) if polarity >= 0 else (baseline - segment)
        score = np.asarray(score, dtype=np.float64)
        score[~finite_mask] = -np.inf
        best_score = float(np.max(score))
        if not np.isfinite(best_score):
            continue

        candidates = np.flatnonzero(score == best_score)
        if candidates.size == 0:
            continue
        abs_candidates = lo + candidates
        target = int(abs_candidates[int(np.argmin(np.abs(abs_candidates - peak)))])
        if target == peak:
            continue
        target_prominence = abs(float(reference[target]) - baseline)
        required_prominence = max(0.0, float(min_prominence_ratio)) * ref_prominence
        if (
            not np.isfinite(target_prominence)
            or target_prominence < required_prominence
        ):
            continue
        if bool(np.any(np.delete(rescued, i) == target)):
            continue

        rescued[i] = target
        n_rescued += 1

    return rescued.astype(int, copy=False), n_rescued


def _resolve_recurring_ecg_candidates(
    reference: np.ndarray,
    peaks: np.ndarray,
    fs: float,
    *,
    min_rr_ms: float,
    max_rr_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve recurring competing deflections in the NeuroKit candidate list.

    The detector keeps the first trigger in a 300 ms refractory period. A
    small early trigger can mask a much stronger extremum. Conversely a
    weak deflection between two strong beats can split an otherwise usable
    interval. Require both voltage and slope evidence, plus recurrence
    within five neighbours either side. Leave isolated events for review.

    Return one proposed location and a removal mask per input peak, so the
    caller can retain the original sample locations for review and edits.
    """
    proposed = peaks.copy()
    remove = np.zeros(len(peaks), dtype=bool)
    if len(peaks) < 11:
        return proposed, remove
    radius = max(1, round(0.04 * fs))
    width = 2 * radius + 1
    delay = round(0.30 * fs)
    min_spacing = max(delay, round(min_rr_ms * fs / 1000))
    max_spacing = round(max_rr_ms * fs / 1000)
    # Do not let missing or device-masked values participate in morphology
    # comparisons. In particular, never relocate a marker across a gap.
    invalid = ~np.isfinite(reference)
    y = np.where(invalid, 0.0, reference) if invalid.any() else reference
    slope = np.gradient(y)
    np.square(slope, out=slope)
    sp_ndimage.uniform_filter1d(slope, width, output=slope)
    np.maximum(slope, 0.0, out=slope)
    np.sqrt(slope, out=slope)
    amplitude = sp_ndimage.maximum_filter1d(y, width)
    amplitude -= sp_ndimage.minimum_filter1d(y, width)
    local_slope = sp_ndimage.maximum_filter1d(slope, width)
    reliable = (peaks >= 2 * radius + 1) & (peaks + 2 * radius + 1 < y.size)
    if invalid.any():
        reliable &= ~sp_ndimage.maximum_filter1d(invalid, 4 * radius + 3)[peaks]

    def recurring(events: np.ndarray) -> np.ndarray:
        return events & (np.convolve(events, np.ones(11, dtype=int), mode="same") >= 2)

    for i in np.flatnonzero(reliable):
        p = int(peaks[i])
        start = p + 2 * radius
        stop = min(p + delay, y.size - 2 * radius - 1)
        if i + 1 < len(peaks):
            stop = min(stop, int(peaks[i+1]) - min_spacing)
        if start >= stop or invalid[p:stop + 2 * radius + 1].any():
            continue
        # A stronger swing alone may just be a broad wave. Require at
        # least 50% more peak-to-peak voltage AND mean squared slope.
        score = slope[start:stop] * amplitude[start:stop]
        q = start + int(np.argmax(score))
        if (amplitude[q] <= 1.5 * amplitude[p]
                or slope[q] ** 2 <= 1.5 * local_slope[p] ** 2):
            continue
        baseline = np.median(y[q - 2 * radius:q + 2 * radius + 1])
        window = y[q - radius:q + radius + 1]
        target = q - radius + int(np.argmax(np.abs(window - baseline)))
        if start <= target < stop:
            proposed[i] = target
    moved = recurring(proposed != peaks)
    proposed[~moved] = peaks[~moved]

    # Require a weak intermediate candidate relative to BOTH neighbours.
    # Preserve the measured endpoints. No new interval may span invalid
    # data or exceed the configured maximum RR.
    power = local_slope[proposed]
    swing = amplitude[proposed]
    remove[1:-1] = (
        reliable[:-2] & reliable[1:-1] & reliable[2:] & ~moved[1:-1]
        & (power[1:-1] < 0.25 * np.minimum(power[:-2], power[2:]))
        & (swing[1:-1] < 0.5 * np.minimum(swing[:-2], swing[2:]))
        & (proposed[2:] - proposed[:-2] <= max_spacing)
        & (proposed[2:] - proposed[:-2] >= min_spacing)
    )
    if invalid.any():
        for i in np.flatnonzero(remove):
            if invalid[proposed[i-1]:proposed[i+1]].any():
                remove[i] = False
    return proposed, recurring(remove)


def _fill_missing_ecg_r_peaks_from_raw_qrs(
    reference_signal: np.ndarray,
    peak_indices: np.ndarray,
    fs: float,
    *,
    min_rr_ms: float,
    max_rr_ms: float,
    recover_strong: bool = False,
) -> tuple[np.ndarray, int, int]:
    """Supplement long ECG detector dropouts with raw QRS-energy candidates.

    NeuroKit's global/adaptive detector can lose lock after a large artifact or
    abrupt morphology/noise transition. When that happens it may emit no
    candidates for an otherwise obvious later beat train. This pass is bounded:
    it only adds candidates inside long uncovered gaps in the accepted peak
    sequence and localizes those candidates back to native raw-sample extrema.
    """
    reference = np.asarray(reference_signal, dtype=np.float64).reshape(-1)
    peaks = np.asarray(peak_indices, dtype=int).reshape(-1)
    if reference.size == 0:
        return peaks.astype(int, copy=True), 0, 0

    try:
        min_rr = float(min_rr_ms)
        max_rr = float(max_rr_ms)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ECG raw-QRS gap fill requires numeric min_rr_ms and max_rr_ms; "
            f"got min_rr_ms={min_rr_ms!r}, max_rr_ms={max_rr_ms!r}."
        ) from exc
    fs_value = _require_positive_finite_fs(
        fs,
        context="ECG raw-QRS gap fill",
    )
    if (
        not np.isfinite(min_rr)
        or min_rr <= 0.0
        or not np.isfinite(max_rr)
        or max_rr <= min_rr
    ):
        raise ValueError(
            "ECG raw-QRS gap fill requires positive finite RR bounds with "
            f"max_rr_ms > min_rr_ms; got min_rr_ms={min_rr_ms!r}, "
            f"max_rr_ms={max_rr_ms!r}."
        )

    peaks = np.unique(peaks[(peaks >= 0) & (peaks < reference.size)]).astype(int)
    if peaks.size == 0:
        return peaks, 0, 0

    min_rr_samples = max(1, int(round(min_rr / 1000.0 * fs_value)))
    max_rr_samples = max(min_rr_samples + 1, int(round(max_rr / 1000.0 * fs_value)))
    intervals = np.diff(peaks)
    physiologic_intervals = intervals[
        (intervals >= min_rr_samples)
        & (intervals <= max_rr_samples)
    ]
    median_rr_samples = (
        float(np.median(physiologic_intervals))
        if physiologic_intervals.size > 0
        else float("nan")
    )
    if np.isfinite(median_rr_samples) and median_rr_samples > 0.0:
        gap_threshold = int(
            round(
                max(
                    min_rr_samples * 2.0,
                    min(max_rr_samples, median_rr_samples * 1.55),
                )
            )
        )
    else:
        gap_threshold = max_rr_samples
    gap_threshold = max(min_rr_samples + 1, gap_threshold)

    spans: list[tuple[int, int, int | None, int | None]] = []
    edge_pad = max(1, min_rr_samples // 2)
    if int(peaks[0]) > gap_threshold:
        spans.append((0, max(0, int(peaks[0]) - edge_pad), None, int(peaks[0])))
    for left, right in zip(peaks[:-1], peaks[1:], strict=False):
        left_i = int(left)
        right_i = int(right)
        if right_i - left_i > gap_threshold:
            spans.append((left_i + edge_pad, right_i - edge_pad, left_i, right_i))
    if (reference.size - 1) - int(peaks[-1]) > gap_threshold:
        spans.append((int(peaks[-1]) + edge_pad, reference.size - 1, int(peaks[-1]), None))
    spans = [
        (
            max(0, int(lo)),
            min(reference.size - 1, int(hi)),
            left_anchor,
            right_anchor,
        )
        for lo, hi, left_anchor, right_anchor in spans
        if int(hi) > int(lo)
    ]
    if not spans and not recover_strong:
        return peaks, 0, 0

    filled = reference.copy()
    finite_mask = np.isfinite(filled)
    if not bool(np.any(finite_mask)):
        return peaks, 0, 0
    if not bool(np.all(finite_mask)):
        finite_idx = np.flatnonzero(finite_mask)
        if finite_idx.size >= 2:
            filled[~finite_mask] = np.interp(
                np.flatnonzero(~finite_mask),
                finite_idx,
                filled[finite_idx],
            )
        else:
            filled[~finite_mask] = float(filled[finite_idx[0]])

    centered = filled - float(np.nanmedian(filled))
    qrs_signal = centered
    nyq = fs_value / 2.0
    low_hz = 5.0
    high_hz = min(30.0, nyq * 0.8)
    if nyq > low_hz and high_hz > low_hz:
        try:
            sos = sp_signal.butter(
                3,
                [low_hz / nyq, high_hz / nyq],
                btype="band",
                output="sos",
            )
            if centered.size > 6 * sos.shape[0]:
                qrs_signal = sp_signal.sosfiltfilt(sos, centered)
        except (ValueError, np.linalg.LinAlgError):
            qrs_signal = centered

    energy = np.abs(np.asarray(qrs_signal, dtype=np.float64))
    if energy.size == 0 or not bool(np.any(np.isfinite(energy))):
        return peaks, 0, 0
    energy = np.where(np.isfinite(energy), energy, 0.0)
    smooth_window = max(1, int(round(0.010 * fs_value)))
    if smooth_window > 1 and energy.size >= smooth_window:
        kernel = np.ones(smooth_window, dtype=np.float64) / float(smooth_window)
        energy_for_detection = np.convolve(energy, kernel, mode="same")
    else:
        energy_for_detection = energy

    qrs_half_window = max(1, int(round(0.04 * fs_value)))
    existing_energy: list[float] = []
    for peak in peaks:
        lo = max(0, int(peak) - qrs_half_window)
        hi = min(energy_for_detection.size, int(peak) + qrs_half_window + 1)
        if hi <= lo:
            continue
        value = float(np.max(energy_for_detection[lo:hi]))
        if np.isfinite(value) and value > 0.0:
            existing_energy.append(value)

    median_energy = float(np.median(energy_for_detection))
    mad_energy = float(np.median(np.abs(energy_for_detection - median_energy)))
    noise_floor = median_energy + 6.0 * mad_energy
    existing_ref = (
        float(np.median(existing_energy))
        if len(existing_energy) >= 3
        else float("nan")
    )
    if np.isfinite(existing_ref) and existing_ref > 0.0:
        min_height = max(noise_floor, existing_ref * 0.20)
        min_prominence = max(mad_energy * 3.0, existing_ref * 0.15)
    else:
        percentile_ref = float(np.percentile(energy_for_detection, 95))
        min_height = max(noise_floor, percentile_ref * 0.35)
        min_prominence = max(mad_energy * 4.0, percentile_ref * 0.20)
    if not np.isfinite(min_height) or min_height <= 0.0:
        return peaks, 0, 0
    if not np.isfinite(min_prominence) or min_prominence <= 0.0:
        min_prominence = min_height * 0.25

    candidates, _props = sp_signal.find_peaks(
        energy_for_detection,
        distance=max(1, int(round(min_rr_samples * 0.8))),
        height=min_height,
        prominence=min_prominence,
    )
    candidates = np.asarray(candidates, dtype=int)
    n_candidates = int(candidates.size)
    if candidates.size == 0:
        return peaks, 0, n_candidates

    # A missed premature beat can leave a shorter gap than a missed
    # regular beat. Keep only the stronger, well-separated candidates for
    # a second check after the long dropouts have been repaired.
    strong = np.empty(0, dtype=int)
    if recover_strong and existing_ref > 0 and np.isfinite(median_rr_samples):
        strong = candidates[
            (energy_for_detection[candidates] >= .5 * existing_ref)
            & (_props["prominences"] >= .25 * existing_ref)
        ]
    candidates = _refine_ecg_r_peaks_to_native_extrema(
        reference,
        candidates,
        fs_value,
        half_window_samples=qrs_half_window,
    )
    candidates = np.unique(
        candidates[(candidates >= 0) & (candidates < reference.size)]
    ).astype(int)
    if candidates.size == 0:
        return peaks, 0, n_candidates

    duplicate_tol = max(1, int(round(0.12 * fs_value)))
    min_spacing = max(1, int(round(min_rr_samples * 0.85)))
    candidate_pool = candidates
    if np.isfinite(median_rr_samples) and median_rr_samples > 0.0:
        tolerance = int(
            round(
                max(
                    min_rr_samples,
                    min(max_rr_samples * 0.25, median_rr_samples * 0.30),
                )
            )
        )
        tolerance = max(1, tolerance)
        selected: list[int] = []
        for lo, hi, left_anchor, right_anchor in spans:
            span_candidates = candidates[(candidates >= lo) & (candidates <= hi)]
            if span_candidates.size == 0:
                continue
            used_in_span: set[int] = set()

            def _choose_near(expected_value: float, anchor_value: int | None) -> int | None:
                eligible: list[int] = []
                for candidate in span_candidates:
                    candidate_i = int(candidate)
                    if candidate_i in used_in_span:
                        continue
                    if abs(candidate_i - expected_value) > tolerance:
                        continue
                    if anchor_value is not None and abs(candidate_i - anchor_value) < min_spacing:
                        continue
                    if right_anchor is not None and abs(int(right_anchor) - candidate_i) < min_spacing:
                        continue
                    eligible.append(candidate_i)
                if not eligible:
                    return None
                return min(
                    eligible,
                    key=lambda c: (
                        abs(c - expected_value),
                        -float(energy_for_detection[c])
                        if 0 <= c < energy_for_detection.size
                        else 0.0,
                    ),
                )

            if left_anchor is not None:
                anchor = int(left_anchor)
                expected = float(anchor) + median_rr_samples
                while expected <= hi + tolerance:
                    if right_anchor is not None and expected >= int(right_anchor) - edge_pad:
                        break
                    chosen = _choose_near(expected, anchor)
                    if chosen is not None:
                        selected.append(chosen)
                        used_in_span.add(chosen)
                        anchor = chosen
                        expected = float(anchor) + median_rr_samples
                    else:
                        expected += median_rr_samples
            elif right_anchor is not None:
                anchor = int(right_anchor)
                expected = float(anchor) - median_rr_samples
                reverse_selected: list[int] = []
                while expected >= lo - tolerance:
                    chosen = _choose_near(expected, anchor)
                    if chosen is not None:
                        reverse_selected.append(chosen)
                        used_in_span.add(chosen)
                        anchor = chosen
                        expected = float(anchor) - median_rr_samples
                    else:
                        expected -= median_rr_samples
                selected.extend(reversed(reverse_selected))
        if selected:
            candidate_pool = np.asarray(sorted(set(selected)), dtype=int)

    def _in_gap_span(sample: int) -> bool:
        return any(lo <= sample <= hi for lo, hi, _left, _right in spans)

    merged = peaks.astype(int, copy=True)
    added: list[int] = []
    for candidate in candidate_pool:
        candidate_i = int(candidate)
        if not _in_gap_span(candidate_i):
            continue
        if merged.size > 0 and int(np.min(np.abs(merged - candidate_i))) <= duplicate_tol:
            continue
        if merged.size > 0 and int(np.min(np.abs(merged - candidate_i))) < min_spacing:
            continue
        merged = np.sort(np.append(merged, candidate_i).astype(int))
        added.append(candidate_i)

    if strong.size:
        # Demand the full configured separation from both actual anchors.
        # Resolve competing candidates strongest first.
        for sample in strong[np.argsort(-energy_for_detection[strong], kind="stable")]:
            if sample < qrs_half_window or sample + qrs_half_window >= len(reference):
                continue
            i = int(np.searchsorted(merged, sample))
            if i == 0 or i == len(merged):
                continue
            left, right = merged[i-1:i+1]
            if (right-left <= 1.2 * median_rr_samples
                    or min(sample-left, right-sample) < min_rr_samples):
                continue
            if not finite_mask[left:right+1].all():
                continue
            window = reference[sample-qrs_half_window:sample+qrs_half_window+1]
            peak = sample - qrs_half_window + int(np.argmax(np.abs(window - np.median(window))))
            if min(peak-left, right-peak) >= min_rr_samples:
                merged = np.insert(merged, i, peak)
                added.append(peak)
    if not added:
        return peaks, 0, n_candidates
    return merged.astype(int, copy=False), len(added), n_candidates


# ------------------------------------------------------------------
# Signal quality assessment
# ------------------------------------------------------------------

def assess_signal_quality(
    signal: RawSignalSeries,
    config: SignalQualityConfig,
    *,
    signal_type: str | None = None,
) -> SignalQualityReport:
    """Assess quality of a raw signal in chunks.

    Parameters
    ----------
    signal_type : str | None
        ``"resp"``/``"respiratory"``, ``"ppg"``, or ``None``.  Used to
        select per-signal-type SNR thresholds from *config*.

    Computes per-window SNR, detects saturation, baseline wander,
    lead-off, and flat-line segments.  Never silently passes bad data.
    """
    _verify_raw_ingest(signal, stage="tier1_quality")
    _require_uniform_raw_signal(signal, context="Signal-quality assessment")
    min_snr, marginal_snr = config.effective_snr_thresholds(signal_type)
    fs = signal.sampling_rate_hz
    window_samples = max(1, int(round(config.snr_window_sec * fs)))
    n_windows = max(1, (signal.n_samples + window_samples - 1) // window_samples)

    per_window_snr = np.full(n_windows, np.nan)
    per_window_quality = np.empty(n_windows, dtype="U8")

    total_saturated = 0
    total_usable_samples = 0
    total_flatline = 0
    flatline_last_value: float | None = None
    flatline_run_length = 0
    flatline_run_reported = False
    snr_failure_count = 0
    flatline_limit = max(1, int(round(config.flatline_max_sec * fs)))
    baseline_wanders: list[float] = []
    warnings: list[str] = []
    quality_mask = (
        np.asarray(signal.quality_mask, dtype=bool)
        if signal.quality_mask is not None
        else None
    )
    n_quality_rejected = (
        int(np.sum(~quality_mask)) if quality_mask is not None else 0
    )
    is_resp_signal = bool(
        signal_type is not None
        and signal_type.lower() in ("resp", "respiratory")
    )

    for w_idx in range(n_windows):
        start = w_idx * window_samples
        stop = min(start + window_samples, signal.n_samples)
        chunk = np.asarray(signal.get_chunk(start, stop), dtype=np.float64)
        chunk_invalid = ~np.isfinite(chunk)
        if quality_mask is not None:
            chunk_invalid |= ~quality_mask[start:stop]
        if bool(np.any(chunk_invalid)):
            chunk = chunk.copy()
            chunk[chunk_invalid] = np.nan

        # Flat-line detection: runs of identical finite values. Preserve
        # run state across SNR-window boundaries so boundary-straddling
        # flatlines are counted exactly once, even when a window is too short
        # or otherwise too poor for SNR estimation.
        for value in np.asarray(chunk, dtype=np.float64):
            if not np.isfinite(value):
                flatline_last_value = None
                flatline_run_length = 0
                flatline_run_reported = False
                continue
            if flatline_last_value is not None and value == flatline_last_value:
                flatline_run_length += 1
            else:
                flatline_last_value = float(value)
                flatline_run_length = 1
                flatline_run_reported = False
            if flatline_run_length >= flatline_limit and not flatline_run_reported:
                total_flatline += 1
                flatline_run_reported = True

        if len(chunk) == 0 or not np.any(np.isfinite(chunk)):
            per_window_snr[w_idx] = 0.0
            per_window_quality[w_idx] = "bad"
            continue

        finite = chunk[np.isfinite(chunk)]
        total_usable_samples += int(len(finite))
        if len(finite) < 10:
            per_window_snr[w_idx] = 0.0
            per_window_quality[w_idx] = "bad"
            continue

        # Heuristic SNR: signal variance / high-frequency residual variance.
        # This is a quality proxy, not an instrument-calibrated noise model.
        # Require at least 4 periods of the low-pass cutoff for the
        # filter to produce a meaningful estimate.
        finite = np.asarray(finite, dtype=np.float64)
        sig_power = float(np.var(finite))
        if sig_power > 0 and fs > 2:
            try:
                nyq = fs / 2.0
                cutoff = min(40.0, nyq * 0.95)
                min_samples_for_filter = max(int(4 * fs / cutoff), 12) if cutoff > 0 else 12
                if cutoff > 0.5 and len(finite) >= min_samples_for_filter:
                    b, a = sp_signal.butter(2, cutoff / nyq, btype="low")
                    smooth = sp_signal.filtfilt(b, a, finite)
                    residual = finite - smooth
                    noise_power = float(np.var(residual))
                    if noise_power > 1e-30:
                        snr = min(
                            80.0,
                            float(10.0 * np.log10(sig_power / noise_power)),
                        )
                        if not np.isfinite(snr):
                            snr = 80.0
                    else:
                        snr = 80.0  # effectively noiseless / capped
                else:
                    snr = 0.0
            except (ValueError, np.linalg.LinAlgError) as exc:
                snr_failure_count += 1
                msg = (
                    f"SNR estimation failed for window {w_idx} of "
                    f"'{signal.signal_id}': {exc}. SNR is marked unavailable "
                    "for this window rather than reported as low signal quality."
                )
                logger.warning(msg)
                warnings.append(msg)
                diag.event("tier1.quality.snr_estimation_failed", {
                    "signal_id": signal.signal_id,
                    "window_index": int(w_idx),
                    "exc_type": type(exc).__name__,
                    "error": str(exc),
                }, level="warn")
                snr = np.nan
        else:
            snr = 0.0

        per_window_snr[w_idx] = snr

        if not np.isfinite(snr):
            per_window_quality[w_idx] = "bad"
        elif snr >= marginal_snr:
            per_window_quality[w_idx] = "good"
        elif snr >= min_snr:
            per_window_quality[w_idx] = "marginal"
        else:
            per_window_quality[w_idx] = "bad"

        # Saturation: values near ADC bounds.  This generic estimator uses
        # the observed min/max as a proxy for rails, which is appropriate for
        # many ECG-like channels but falsely flags clean sinusoidal
        # respiratory belts.  Respiratory SQI is handled by the belt-aware
        # pipeline, so do not infer belt saturation without device rails.
        if len(finite) > 0 and not is_resp_signal:
            val_range = float(np.max(finite) - np.min(finite))
            if val_range > 0:
                lower = np.min(finite)
                pct = config.saturation_threshold_pct / 100.0
                threshold_hi = lower + pct * val_range
                threshold_lo = lower + (1.0 - pct) * val_range
                n_sat = int(np.sum((finite >= threshold_hi) | (finite <= threshold_lo)))
                total_saturated += n_sat

        # Baseline wander: amplitude of the sub-0.5 Hz component.
        # The low-pass cutoff is fixed at 0.5 Hz (standard for ECG
        # baseline wander).  The config threshold baseline_wander_max_mv
        # is the amplitude limit for the warning, not the filter cutoff.
        # For respiratory belts this overlaps the physiological breathing
        # band, so it is not a meaningful generic artifact warning.
        _BW_CUTOFF_HZ = 0.5
        if (
            not is_resp_signal
            and fs > 2 * _BW_CUTOFF_HZ
            and len(finite) > int(4 * fs)
        ):
            try:
                nyq = fs / 2.0
                bw_cutoff_norm = _BW_CUTOFF_HZ / nyq
                if 0 < bw_cutoff_norm < 1.0:
                    b, a = sp_signal.butter(2, bw_cutoff_norm, btype="low")
                    if len(finite) > 3 * max(len(b), len(a)):
                        baseline = sp_signal.filtfilt(b, a, finite)
                        bw_amp = float(np.max(baseline) - np.min(baseline))
                        baseline_wanders.append(bw_amp)
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.warning(
                    "Baseline wander filter failed for window %d of '%s': %s",
                    w_idx, signal.signal_id, exc,
                )

    # Aggregate
    finite_snr = per_window_snr[np.isfinite(per_window_snr)]
    overall_snr = float(np.median(finite_snr)) if len(finite_snr) > 0 else float("nan")

    # Check good-window fraction — if most windows have no valid SNR, quality is bad
    good_fraction = np.sum(np.isfinite(per_window_snr)) / max(1, n_windows)
    if good_fraction < 0.5:
        logger.warning(
            "Only %.0f%% of windows have valid SNR for '%s' — signal quality is bad.",
            good_fraction * 100, signal.label if hasattr(signal, 'label') else '?',
        )

    saturation_frac = total_saturated / max(1, total_usable_samples)
    bw_amplitude = float(np.median(baseline_wanders)) if baseline_wanders else 0.0

    # Lead-off: overall signal amplitude too low
    full_std = 0.0
    if signal.n_samples > 0:
        sample_stop = min(10000, signal.n_samples)
        sample = np.asarray(signal.get_chunk(0, sample_stop), dtype=np.float64)
        sample_invalid = ~np.isfinite(sample)
        if quality_mask is not None:
            sample_invalid |= ~quality_mask[:sample_stop]
        if bool(np.any(sample_invalid)):
            sample = sample.copy()
            sample[sample_invalid] = np.nan
        finite_sample = sample[np.isfinite(sample)]
        if len(finite_sample) > 0:
            full_std = float(np.std(finite_sample))
    lead_off = full_std < config.lead_off_min_amplitude_mv

    # Overall quality
    if (
        (np.isfinite(overall_snr) and overall_snr < min_snr)
        or lead_off
        or good_fraction < 0.5
    ):
        overall_quality = "bad"
    elif (
        (np.isfinite(overall_snr) and overall_snr < marginal_snr)
        or (not is_resp_signal and saturation_frac > 0.01)
    ):
        overall_quality = "marginal"
    else:
        overall_quality = "good"

    # Warnings
    if n_quality_rejected > 0:
        warnings.append(
            f"Device quality mask rejected {n_quality_rejected} sample(s) "
            "from all Tier 1 quality calculations."
        )
    if lead_off:
        warnings.append(
            f"Lead-off detected: signal amplitude ({full_std:.4f}) "
            f"below threshold ({config.lead_off_min_amplitude_mv})"
        )
    if snr_failure_count > 0:
        warnings.append(
            f"SNR estimation failed in {snr_failure_count} window(s); those "
            "windows are marked bad because the quality estimator failed, not "
            "because measured SNR was low."
        )
    if np.isfinite(overall_snr) and overall_snr < min_snr:
        warnings.append(
            f"Low SNR: {overall_snr:.1f} dB (minimum: {min_snr} dB)"
        )
    if not np.isfinite(overall_snr):
        warnings.append(
            "SNR unavailable: no window produced a valid SNR estimate."
        )
    if saturation_frac > 0.001:
        warnings.append(
            f"Saturation detected: {saturation_frac * 100:.2f}% of samples"
        )
    if total_flatline > 0:
        warnings.append(
            f"Flat-line segments detected: {total_flatline} window(s) "
            f"with runs >= {config.flatline_max_sec}s"
        )
    if bw_amplitude > config.baseline_wander_max_mv:
        warnings.append(
            f"Baseline wander: {bw_amplitude:.3f} mV "
            f"(threshold: {config.baseline_wander_max_mv} mV)"
        )

    return SignalQualityReport(
        signal_id=signal.signal_id,
        snr_db=overall_snr,
        baseline_wander_amplitude=bw_amplitude,
        saturation_fraction=saturation_frac,
        lead_off_detected=lead_off,
        per_window_snr=per_window_snr,
        per_window_quality=per_window_quality,
        overall_quality=overall_quality,
        warnings=warnings,
    )


# ------------------------------------------------------------------
# ECG peak detection
# Multi-lead ECG runs are detected per channel; run_tier1 annotates the
# primary lead after comparing channel quality and beat-level results.
# ------------------------------------------------------------------

def detect_ecg_peaks(
    signal: RawSignalSeries,
    config: ECGProcessingConfig,
    quality_config: SignalQualityConfig,
    *,
    quality_report: SignalQualityReport | None = None,
) -> ECGDetectionResult:
    """Detect R-peaks in a raw ECG signal.

    Uses the configured NeuroKit2 detector implementation. A library citation
    does not establish detector validity for a particular sensor or protocol.
    Processing:
    1. Signal quality assessment (if not provided)
    2. Method-specific cleaning and optional mains filtering
    3. Peak detection via selected method
    4. Native extremum refinement, gap recovery and candidate checks
    5. IBI / HR computation
    6. Beat annotation (Normal / Ectopic / Artifact / Restart)

    Parameters
    ----------
    signal : RawSignalSeries
        Raw ECG channel.
    config : ECGProcessingConfig
        Peak detection parameters.
    quality_config : SignalQualityConfig
        Quality assessment thresholds.
    quality_report : SignalQualityReport, optional
        Pre-computed quality report (skips re-assessment).

    Returns
    -------
    ECGDetectionResult
    """
    _verify_raw_ingest(signal, stage="tier1_ecg")
    try:
        import neurokit2 as nk
    except ImportError:
        raise ImportError(
            "NeuroKit2 is required for ECG peak detection. "
            "Install with: pip install neurokit2"
        )

    fs = signal.sampling_rate_hz

    mains_filter = config.peak_method == "neurokit" and config.powerline_notch
    diag.event("tier1.ecg.detection.start", {
        "signal_id": signal.signal_id,
        "sampling_rate_hz": float(fs),
        "n_samples": int(signal.n_samples),
        "peak_method": config.peak_method,
        "edge_guard_frequency_hz": config.bandpass_low_hz,
        "highpass_hz": 0.5 if config.peak_method == "neurokit" else None,
        "powerline_notch": mains_filter,
        "powerline_freq_hz": float(config.powerline_freq_hz) if mains_filter else None,
    })

    _require_uniform_raw_signal(signal, context="ECG peak detection")

    # 1. Quality assessment
    if quality_report is None:
        quality_report = assess_signal_quality(signal, quality_config, signal_type="ecg")

    if not quality_report.is_acceptable():
        warning_msg = (
            f"ECG signal quality is '{quality_report.overall_quality}' for "
            f"{signal.signal_id}. Warnings: {'; '.join(quality_report.warnings)}. "
            "Peak detection may be unreliable."
        )
        logger.warning(warning_msg)
        quality_report.warnings.append(warning_msg)
        diag.event("tier1.ecg.quality_marginal", {
            "signal_id": signal.signal_id,
            "overall_quality": quality_report.overall_quality,
            "warnings": list(quality_report.warnings),
        }, level="warn")

    # 2. Load full signal so detector context spans the full recording;
    #    chunked detection changes boundary behavior and can lose boundary peaks.
    #    Memory: 1h at 2kHz = 57.6M float64 = 460 MB.  Warn at 500 MB.
    #    Above the configured hard cap, raise MemoryError instead of
    #    crashing the interpreter with an OOM.
    mem_mb = signal.n_samples * 8 / (1024 * 1024)
    # Hard cap (MB) for full-signal load.  Pulled from ChunkedProcessingConfig
    # if the caller threaded one through (via the Tier1Config); otherwise
    # apply a conservative 2 GB default consistent with the dataclass default.
    max_ecg_load_mb = float(getattr(quality_config, "_ecg_load_cap_mb", 2048.0))
    if mem_mb > max_ecg_load_mb:
        diag.event("tier1.ecg.memory_cap_exceeded", {
            "signal_id": signal.signal_id,
            "estimated_mb": round(float(mem_mb), 1),
            "max_ecg_load_mb": max_ecg_load_mb,
            "n_samples": int(signal.n_samples),
        }, level="error")
        raise MemoryError(
            f"ECG channel '{signal.signal_id}' would require {mem_mb:.0f} MB "
            f"to load, exceeding the configured cap of {max_ecg_load_mb:.0f} MB. "
            f"Split the recording, downsample, or raise "
            f"ChunkedProcessingConfig.max_ecg_load_mb (NeuroKit2 ecg_peaks "
            f"does not support chunked detection)."
        )
    if mem_mb > 500:
        logger.warning(
            "ECG channel '%s' is %.0f MB — peak detection loads entire signal. "
            "Consider splitting long recordings.",
            signal.signal_id, mem_mb,
        )
    raw_input = signal.get_chunk(0, signal.n_samples)
    ecg_reference, nan_mask = _mask_invalid_raw_values(signal, raw_input)
    ecg_raw = ecg_reference.copy()

    # Reject signals with insufficient usable data.  Non-finite and
    # device-rejected samples are both excluded from this gate.
    finite_frac = float(np.sum(~nan_mask) / max(1, len(ecg_raw)))
    if finite_frac < float(config.min_finite_fraction):
        msg = (
            "ECG channel '%s' has only %.1f%% finite samples usable after "
            "device-quality masking (threshold "
            "%.0f%%); peak detection was blocked. Fix the input data or "
            "choose an explicit minimum finite-sample threshold before "
            "exporting HRV metrics."
        ) % (
            signal.signal_id,
            finite_frac * 100,
            config.min_finite_fraction * 100,
        )
        logger.error(msg)
        diag.event("tier1.peaks_detected", {
            "signal_id": signal.signal_id,
            "n_peaks": 0,
            "skipped_reason": "insufficient_finite_data",
            "finite_pct": round(finite_frac * 100, 1),
            "min_finite_pct": round(config.min_finite_fraction * 100, 1),
        }, level="error")
        raise RuntimeError(msg)

    # Replace invalid samples for filtering (NaN/Inf break filtfilt and
    # device-rejected samples must not influence detection as observations).
    # Linear interpolation across missing gaps avoids the ringing artifacts
    # that zero-fill creates at discontinuity boundaries.
    nan_frac = 0.0
    if nan_mask.any():
        nan_frac = float(np.sum(nan_mask)) / len(nan_mask)
        ecg_raw = ecg_raw.copy()
        finite_idx = np.where(~nan_mask)[0]
        if len(finite_idx) >= 2:
            ecg_raw[nan_mask] = np.interp(
                np.where(nan_mask)[0], finite_idx, ecg_raw[finite_idx]
            )
        else:
            ecg_raw[nan_mask] = 0.0
        if nan_frac > 0.05:
            logger.warning(
                "ECG channel '%s' has %.1f%% invalid samples replaced "
                "for filtering.  Filter ringing near missing-data boundaries may "
                "produce spurious R-peak detections.",
                signal.signal_id, nan_frac * 100,
            )

    # 3. Cleaning path routing.
    # ``nk.ecg_clean(method='neurokit')`` runs a 0.5 Hz high-pass and a
    # powerline notch tuned to work with the NK2 composite/ensemble
    # detector.  For the software-default path (peak_method='neurokit') we
    # call it directly so methods-text claims about NeuroKit2 cleaning
    # are faithful.
    #
    # For the alternative single-algorithm methods (pantompkins1985,
    # hamilton2002, engzeemod2012, elgendi2010, kalidas2017), NK2
    # applies its OWN method-matched bandpass inside ``nk.ecg_peaks``.
    # Adding our scipy bandpass on top would be double-filtering -- the
    # audit flagged this as wrong.  So for experimental methods we pass
    # the NaN-interpolated raw signal directly to nk.ecg_peaks and let
    # NK2 do the filtering.
    cleaning_library_used = "unknown"
    cleaning_description_used = ""
    ecg_filtered = ecg_raw

    if config.peak_method == "neurokit":
        # Software default: nk.ecg_clean composite pipeline
        _powerline = float(config.powerline_freq_hz) if config.powerline_notch else None
        try:
            if _powerline is not None:
                ecg_filtered = nk.ecg_clean(
                    ecg_raw,
                    sampling_rate=int(round(fs)),
                    method="neurokit",
                    powerline=_powerline,
                )
                cleaning_library_used = "neurokit2_ecg_clean"
                cleaning_description_used = (
                    f"nk.ecg_clean(method='neurokit', powerline={_powerline})"
                )
            else:
                # Omitting the powerline argument to ecg_clean still invokes
                # its default 50 Hz filter. Run just its high-pass stage.
                ecg_filtered = nk.signal_filter(
                    signal=ecg_raw, sampling_rate=int(round(fs)), lowcut=0.5,
                    method="butterworth", order=5,
                )
                cleaning_library_used = "neurokit2_signal_filter"
                cleaning_description_used = (
                    "nk.signal_filter(method='butterworth', lowcut=0.5, order=5), powerline off"
                )
        except Exception as exc:
            cleaner = "nk.ecg_clean" if _powerline is not None else "nk.signal_filter"
            error_msg = (
                f"{cleaner} failed for '{signal.signal_id}' ({exc}); "
                "ECG processing was blocked because the configured NeuroKit2 "
                "cleaning path could not run. Choose a different ECG method "
                "or fix this recording; Physiogazing will not substitute a "
                "different cleaning algorithm silently."
            )
            logger.error(error_msg)
            diag.event("tier1.ecg.nk_clean_failed", {
                "signal_id": signal.signal_id,
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="error")
            raise RuntimeError(error_msg) from exc
    else:
        # EXPERIMENTAL methods: pass interpolated raw signal directly to
        # nk.ecg_peaks; NK2 applies method-matched filtering internally.
        # Avoids double-filtering that the audit flagged for pantompkins
        # et al.
        ecg_filtered = ecg_raw
        cleaning_library_used = "neurokit2_method_internal"
        cleaning_description_used = (
            f"internal filtering by nk.ecg_peaks(method='{config.peak_method}') "
            f"-- no Physiogazing pre-filter applied"
        )

    diag.event("tier1.ecg.cleaning_applied", {
        "signal_id": signal.signal_id,
        "peak_method": config.peak_method,
        "cleaning_library": cleaning_library_used,
        "cleaning_description": cleaning_description_used,
    })

    # 4. Peak detection via NeuroKit2
    try:
        _, info = nk.ecg_peaks(ecg_filtered, sampling_rate=int(round(fs)), method=config.peak_method)
        r_peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=int)
    except Exception as exc:
        diag.event("tier1.ecg.detection.error", {
            "signal_id": signal.signal_id,
            "peak_method": config.peak_method,
            "exc_type": type(exc).__name__,
            "error": str(exc),
        }, level="error")
        raise RuntimeError(
            f"NeuroKit2 ecg_peaks(method={config.peak_method!r}) failed "
            f"for signal {signal.signal_id}: {exc}"
        ) from exc

    # Filter out peaks outside signal bounds or in NaN regions.
    # Track per-stage drop counts for provenance.
    n_raw_peaks = int(len(r_peaks))
    r_peaks = r_peaks[(r_peaks >= 0) & (r_peaks < len(nan_mask))]
    n_after_bounds = int(len(r_peaks))
    n_oob_dropped = n_raw_peaks - n_after_bounds
    n_nan_dropped = 0
    if nan_mask.any() and len(r_peaks) > 0:
        before = len(r_peaks)
        r_peaks = r_peaks[~nan_mask[r_peaks]]
        n_nan_dropped = before - len(r_peaks)
    # Ensure peaks remain sorted after boolean filtering
    if len(r_peaks) > 1 and not np.all(np.diff(r_peaks) > 0):
        r_peaks = np.sort(r_peaks)

    # Reject peaks within a bandpass-period guard band of either edge.
    # Filter ringing at recording start/end fakes R-peaks at low cutoff
    # period 1/f_low (~2 s at 0.5 Hz).  Drop them before refinement so
    # downstream IBI from a boundary artefact is not exported.
    n_edge_dropped = 0
    edge_guard = 0
    if len(r_peaks) > 0 and config.bandpass_low_hz > 0:
        edge_guard = int(round(fs / config.bandpass_low_hz))
        edge_guard = max(1, min(edge_guard, max(1, signal.n_samples // 4)))
        n = signal.n_samples
        edge_mask = (r_peaks >= edge_guard) & (r_peaks < (n - edge_guard))
        n_edge_dropped = int(len(r_peaks) - np.sum(edge_mask))
        if n_edge_dropped > 0:
            diag.event("tier1.ecg.edge_peaks_rejected", {
                "signal_id": signal.signal_id,
                "n_dropped": n_edge_dropped,
                "edge_guard_samples": edge_guard,
            }, level="debug")
        r_peaks = r_peaks[edge_mask]

    n_collision_dropped = 0
    n_low_prominence_rescued = 0
    n_raw_qrs_supplemented = 0
    n_raw_qrs_supplement_candidates = 0
    supplements = np.empty(0, dtype=int)
    removed_weak = np.empty(0, dtype=int)
    relocated: list[list[int]] = []
    n_post_refinement_invalid_dropped = 0
    refinement_window = 0
    low_prominence_rescue_window = 0
    if len(r_peaks) > 0:
        refinement_window = max(1, int(round(0.04 * fs)))
        n_before = len(r_peaks)
        r_peaks = _refine_ecg_r_peaks_to_native_extrema(
            ecg_reference,
            r_peaks,
            fs,
            half_window_samples=refinement_window,
        )
        # Collision detection: refinement may snap two close beats onto the
        # same local maximum.  np.unique would silently drop the duplicate;
        # warn so the user knows a beat went missing.
        n_after_unique = len(np.unique(r_peaks))
        n_collision_dropped = max(0, n_before - n_after_unique)
        if n_collision_dropped > 0:
            diag.event("tier1.ecg.refinement_collision", {
                "signal_id": signal.signal_id,
                "n_before": int(n_before),
                "n_after": int(n_after_unique),
                "refinement_half_window_samples": refinement_window,
            }, level="warn")
            logger.warning(
                "ECG '%s': %d R-peak(s) collapsed into neighbours during "
                "refinement (beats may be lost).",
                signal.signal_id, n_collision_dropped,
            )
        r_peaks = np.unique(r_peaks.astype(int))
        low_prominence_rescue_window = max(
            refinement_window,
            int(round(0.12 * fs)),
        )
        r_peaks, n_low_prominence_rescued = (
            _rescue_low_prominence_ecg_peaks_to_native_extrema(
                ecg_reference,
                r_peaks,
                fs,
                half_window_samples=low_prominence_rescue_window,
            )
        )
        if n_low_prominence_rescued > 0:
            diag.event("tier1.ecg.low_prominence_peaks_rescued", {
                "signal_id": signal.signal_id,
                "n_rescued": int(n_low_prominence_rescued),
                "rescue_half_window_samples": int(low_prominence_rescue_window),
            }, level="info")
            logger.info(
                "ECG '%s': relocated %d low-prominence R candidate(s) to "
                "nearby raw QRS extrema.",
                signal.signal_id, n_low_prominence_rescued,
            )
        r_peaks = np.unique(r_peaks.astype(int))
        before_supplement = r_peaks
        r_peaks, n_raw_qrs_supplemented, n_raw_qrs_supplement_candidates = (
            _fill_missing_ecg_r_peaks_from_raw_qrs(
                ecg_reference,
                r_peaks,
                fs,
                min_rr_ms=config.min_rr_ms,
                max_rr_ms=config.max_rr_ms,
                recover_strong=config.peak_method == "neurokit",
            )
        )
        if n_raw_qrs_supplemented > 0:
            diag.event("tier1.ecg.raw_qrs_gap_fill", {
                "signal_id": signal.signal_id,
                "n_added": int(n_raw_qrs_supplemented),
                "n_candidates": int(n_raw_qrs_supplement_candidates),
            }, level="warn")
            logger.warning(
                "ECG '%s': added %d raw QRS candidate(s) in long detector "
                "dropout gaps. Review the marked events around artifact/noise "
                "transitions.",
                signal.signal_id, n_raw_qrs_supplemented,
            )

        # Refinement/rescue/supplementation can move or add candidates after
        # the initial invalid-sample filter.  Enforce the raw device-quality
        # boundary again before any intervals are formed.
        if len(r_peaks) > 0:
            valid_peak = ~nan_mask[r_peaks]
            n_post_refinement_invalid_dropped = int(
                len(r_peaks) - np.sum(valid_peak)
            )
            r_peaks = r_peaks[valid_peak]
        added = ~np.isin(r_peaks, before_supplement)
        if config.peak_method == "neurokit":
            proposed, weak = _resolve_recurring_ecg_candidates(
                ecg_reference, r_peaks, fs,
                min_rr_ms=config.min_rr_ms, max_rr_ms=config.max_rr_ms,
            )
            moved = proposed != r_peaks
            relocated = np.column_stack((r_peaks[moved], proposed[moved])).tolist()
            removed_weak = r_peaks[weak]
            r_peaks = proposed[~weak]
            added = added[~weak]
        supplements = r_peaks[added]

    raw_validity = _raw_validity_provenance(signal, nan_mask)

    # Bundle per-stage drop counts and cleaning-route info so the final
    # provenance dict can include them.
    _drop_counts = {
        "n_raw_peaks_from_nk2": n_raw_peaks,
        "n_dropped_out_of_bounds": int(n_oob_dropped),
        "n_dropped_in_nan_region": int(n_nan_dropped),
        "n_dropped_in_invalid_region": int(n_nan_dropped),
        "n_dropped_at_edge": int(n_edge_dropped),
        "n_dropped_refinement_collision": int(n_collision_dropped),
        "n_low_prominence_rescued": int(n_low_prominence_rescued),
        "n_raw_qrs_supplemented": int(n_raw_qrs_supplemented),
        "raw_qrs_supplemented_samples": supplements.tolist(),
        "n_edge_qrs_supplemented": int(np.count_nonzero(
            (supplements < edge_guard) | (supplements >= signal.n_samples - edge_guard)
        )),
        "n_weak_candidates_removed": int(removed_weak.size),
        "weak_candidate_samples_removed": removed_weak.tolist(),
        "n_competing_candidates_relocated": len(relocated),
        "competing_candidate_moves": relocated,
        "n_raw_qrs_supplement_candidates": int(n_raw_qrs_supplement_candidates),
        "n_dropped_post_refinement_invalid": int(
            n_post_refinement_invalid_dropped
        ),
        "edge_guard_samples": int(edge_guard),
        "refinement_half_window_samples": int(refinement_window),
        "low_prominence_rescue_half_window_samples": int(low_prominence_rescue_window),
        "r_peak_localization": "native_raw_qrs_extremum",
        "nan_fraction": raw_validity["nonfinite_fraction"],
        **raw_validity,
        "finite_fraction": float(finite_frac),
        "n_intervals_crossing_invalid_samples": 0,
        "n_peaks_bordering_invalid_samples": 0,
        "cleaning_library": cleaning_library_used,
        "cleaning_description": cleaning_description_used,
    }
    if len(r_peaks) == 0:
        logger.warning("No R-peaks detected in %s", signal.signal_id)
        diag.event("tier1.peaks_detected", {
            "signal_id": signal.signal_id,
            "n_peaks": 0,
            "skipped_reason": "no_peaks_found",
            **_drop_counts,
        }, level="warn")
        return ECGDetectionResult(
            signal_id=signal.signal_id,
            r_peak_indices=np.array([], dtype=int),
            r_peak_times_sec=np.array([], dtype=np.float64),
            ibi_ms=np.array([], dtype=np.float64),
            hr_bpm=np.array([], dtype=np.float64),
            beat_annotations=np.array([], dtype="U1"),
            quality_report=quality_report,
            processing_params={
                **_build_ecg_provenance(config, fs, signal),
                **_drop_counts,
                "skipped_reason": "no_peaks_found",
            },
        )

    # 6. Compute IBI and HR
    r_times = signal.get_time_sec(0, signal.n_samples)[r_peaks]
    ibi_ms = peak_intervals_ms(r_times, r_peaks, fs)

    # Instantaneous HR at each IBI (aligned to second beat of each pair)
    hr_bpm = _rate_from_positive_intervals(ibi_ms, numerator=60000.0)

    # 7. Beat annotation
    #    Priority: A (artifact / out of range) > E (ectopic) > N (normal).
    #    Artifact = outside physiologic RR range (detection error).
    #    Ectopic = within range but deviates from local pattern (real beat).
    annotations = np.full(len(r_peaks), "N", dtype="U1")
    low_prominence_mask, raw_prominence, raw_prominence_reference = (
        _ecg_low_raw_prominence_artifact_mask(ecg_reference, r_peaks, fs)
    )
    n_low_prominence_artifact = int(np.sum(low_prominence_mask))
    if n_low_prominence_artifact > 0:
        annotations[low_prominence_mask] = "A"
        diag.event("tier1.ecg.low_raw_prominence_peaks_flagged", {
            "signal_id": signal.signal_id,
            "n_flagged": n_low_prominence_artifact,
            "min_prominence_ratio": 0.25,
        }, level="warn")

    # A numerically plausible RR can still be invalid when any raw sample
    # between its two peaks was absent or rejected by the device quality
    # mask.  Mark both boundary beats so the crossing interval and the two
    # bordering intervals are withheld; the next normal beat becomes an
    # explicit restart after ``mark_interval_restarts`` below.
    annotations, invalid_crossing_intervals = _mark_invalid_interval_boundaries(
        annotations,
        r_peaks,
        nan_mask,
    )
    n_invalid_crossing_intervals = int(np.sum(invalid_crossing_intervals))
    invalid_boundary_mask = np.zeros(len(r_peaks), dtype=bool)
    if invalid_crossing_intervals.size:
        invalid_boundary_mask[:-1] |= invalid_crossing_intervals
        invalid_boundary_mask[1:] |= invalid_crossing_intervals
    n_invalid_boundary_peaks = int(np.sum(invalid_boundary_mask))
    _drop_counts["n_intervals_crossing_invalid_samples"] = (
        n_invalid_crossing_intervals
    )
    _drop_counts["n_peaks_bordering_invalid_samples"] = n_invalid_boundary_peaks
    if n_invalid_crossing_intervals > 0:
        diag.event("tier1.ecg.invalid_sample_intervals_blocked", {
            "signal_id": signal.signal_id,
            "n_intervals": n_invalid_crossing_intervals,
            "n_boundary_peaks": n_invalid_boundary_peaks,
        }, level="warn")
    if len(ibi_ms) > 0:
        # Physiologic range check first (highest priority)
        too_short = ibi_ms < config.min_rr_ms
        too_long = ibi_ms > config.max_rr_ms
        annotations[1:][too_short | too_long] = "A"

        if ibi_ms[0] < config.min_rr_ms or ibi_ms[0] > config.max_rr_ms:
            annotations[0] = "A"

        # Ectopic: IBI deviates > threshold from local median.
        # Only applied to beats NOT already flagged as artifact.
        # Artifact IBIs are masked out of the rolling median so a single
        # spurious-detection RR (e.g. 150 ms) doesn't bias neighbours and
        # cause cascading false-ectopic flags.
        local_window = min(ECTOPIC_ROLLING_WINDOW, len(ibi_ms))
        artifact_ibi_mask = (annotations[1:] == "A")
        if local_window >= 3:
            import pandas as pd
            ibi_for_median = np.where(artifact_ibi_mask, np.nan, ibi_ms)
            ibi_series = pd.Series(ibi_for_median)
            local_median = ibi_series.rolling(
                window=local_window, center=True, min_periods=ECTOPIC_MIN_PERIODS,
            ).median().to_numpy()
            # Where local_median is NaN (sparse context) or non-positive, do
            # not classify -- leave annotation as "N" rather than emitting a
            # bogus deviation that flags every beat.  No silent fallback to
            # an arbitrary 1.0 ms denominator.
            usable = np.isfinite(local_median) & (local_median > 0)
            deviation = np.full_like(ibi_ms, np.nan, dtype=np.float64)
            deviation[usable] = (
                np.abs(ibi_ms[usable] - local_median[usable]) / local_median[usable]
            )
            ectopic_mask = np.where(usable, deviation > config.ectopic_threshold, False)

            # PVC compensatory-pause heuristic (Batch JJ).  A PVC
            # arrives early (short coupling) and is followed by a
            # compensatory pause (long IBI before the next sinus
            # beat).  The IBI-based detector flagged BOTH the PVC and
            # the post-compensatory sinus beat as ectopic; empirical
            # research (scripts/research_ecg_methods.py) showed this
            # capped ectopic precision at exactly 0.500 on isolated-
            # PVC scenarios.  Detect the SHORT-then-LONG pair and
            # un-flag the SECOND member -- the post-pause sinus beat
            # is normal, just delayed.  See Camm et al. 1996
            # (Task Force HRV) for the standard definition.
            if usable.any():
                signed_dev = np.full_like(ibi_ms, np.nan, dtype=np.float64)
                signed_dev[usable] = (
                    (ibi_ms[usable] - local_median[usable])
                    / local_median[usable]
                )
                # Pair (i-1, i): ibi[i-1] short (deviation < -threshold)
                # AND ibi[i] long (deviation > +threshold) AND both
                # currently flagged ectopic -> the i-th flag (post-pause
                # sinus) gets cleared.
                cleared = np.zeros_like(ectopic_mask, dtype=bool)
                short_then_long = (
                    (signed_dev[:-1] < -config.ectopic_threshold)
                    & (signed_dev[1:] > config.ectopic_threshold)
                    & ectopic_mask[:-1]
                    & ectopic_mask[1:]
                )
                cleared[1:] = short_then_long
                ectopic_mask = ectopic_mask & ~cleared

            not_artifact = annotations[1:] != "A"
            annotations[1:][ectopic_mask & not_artifact] = "E"
        elif local_window >= 1:
            # Too few IBIs for rolling median — use global median of
            # non-artifact IBIs as reference.
            non_artifact = ibi_ms[~artifact_ibi_mask]
            if non_artifact.size >= 1:
                global_median = float(np.median(non_artifact))
                if global_median > 0:
                    deviation = np.abs(ibi_ms - global_median) / global_median
                    ectopic_mask = deviation > config.ectopic_threshold
                    not_artifact = annotations[1:] != "A"
                    annotations[1:][ectopic_mask & not_artifact] = "E"

    annotations = mark_interval_restarts(annotations)
    valid_ibi_mask = interval_valid_mask(annotations)
    if valid_ibi_mask.size == hr_bpm.size:
        hr_bpm = np.where(valid_ibi_mask, hr_bpm, np.nan)

    n_peaks = len(r_peaks)
    if len(ibi_ms) > 0 and valid_ibi_mask.size == ibi_ms.size:
        finite_ibi = ibi_ms[valid_ibi_mask & np.isfinite(ibi_ms)]
    else:
        finite_ibi = ibi_ms[np.isfinite(ibi_ms)] if len(ibi_ms) > 0 else np.array([])
    diag.event("tier1.peaks_detected", {
        "signal_id": signal.signal_id,
        "n_peaks": n_peaks,
        "sampling_rate_hz": float(fs),
        "mean_hr_bpm": (
            float(60000.0 / np.mean(finite_ibi))
            if finite_ibi.size > 0
            else None
        ),
        "mean_instantaneous_rate_bpm": (
            float(np.mean(hr_bpm[np.isfinite(hr_bpm)]))
            if np.any(np.isfinite(hr_bpm))
            else None
        ),
        "n_artifact": int(np.sum(annotations == "A")),
        "n_ectopic": int(np.sum(annotations == "E")),
        "n_restart_after_invalid": int(np.sum(annotations == "S")),
        "n_normal": int(np.sum((annotations == "N") | (annotations == "S"))),
        **_drop_counts,
    })
    if finite_ibi.size > 0:
        diag.event("tier1.ibi_computed", {
            "signal_id": signal.signal_id,
            "n_intervals": int(finite_ibi.size),
            "mean_ibi_ms": float(np.mean(finite_ibi)),
            "std_ibi_ms": float(np.std(finite_ibi)),
            "ibi_range_ms": [float(np.min(finite_ibi)), float(np.max(finite_ibi))],
        }, level="debug")

    return ECGDetectionResult(
        signal_id=signal.signal_id,
        r_peak_indices=r_peaks,
        r_peak_times_sec=r_times,
        ibi_ms=ibi_ms,
        hr_bpm=hr_bpm,
        beat_annotations=annotations,
        quality_report=quality_report,
        processing_params={
            **_build_ecg_provenance(config, fs, signal),
            **_drop_counts,
            "n_low_raw_prominence_artifact": n_low_prominence_artifact,
            "low_prominence_samples": r_peaks[low_prominence_mask].tolist(),
            "invalid_boundary_samples": r_peaks[invalid_boundary_mask].tolist(),
            "raw_prominence_min": (
                float(np.nanmin(raw_prominence))
                if raw_prominence.size and np.any(np.isfinite(raw_prominence))
                else None
            ),
            "raw_prominence_median": (
                float(np.nanmedian(raw_prominence))
                if raw_prominence.size and np.any(np.isfinite(raw_prominence))
                else None
            ),
        },
    )


def _build_ecg_provenance(
    config: ECGProcessingConfig,
    fs: float,
    signal: RawSignalSeries,
) -> dict[str, Any]:
    """Build provenance dict for ECG processing (config + version info).

    The dynamic cleaning-route fields (``cleaning_library``,
    ``cleaning_description``) are merged in by ``detect_ecg_peaks``
    from the ``_drop_counts`` bundle so that methods-text generators
    see which filter path ACTUALLY ran for this specific invocation
    (nk.ecg_clean for the software-default 'neurokit' peak method;
    nk.ecg_peaks-internal filtering for alternative single-algorithm
    methods). If nk.ecg_clean raises, processing fails instead of
    substituting another algorithm.
    """
    import neurokit2 as nk
    import scipy
    neurokit = config.peak_method == "neurokit"
    use_powerline = neurokit and config.powerline_notch
    return {
        "peak_method": config.peak_method,
        "edge_guard_frequency_hz": config.bandpass_low_hz,
        "highpass_hz": 0.5 if neurokit else None,
        "highpass_order": 5 if neurokit else None,
        "powerline_notch": use_powerline,
        "powerline_freq_hz": config.powerline_freq_hz if use_powerline else None,
        "recurring_candidate_review": neurokit,
        "min_rr_ms": config.min_rr_ms,
        "max_rr_ms": config.max_rr_ms,
        "ectopic_threshold": config.ectopic_threshold,
        "min_finite_fraction": config.min_finite_fraction,
        "sampling_rate_hz": fs,
        "n_samples": signal.n_samples,
        "duration_sec": signal.duration_sec,
        "neurokit2_version": getattr(nk, "__version__", "unknown"),
        "scipy_version": scipy.__version__,
        **_raw_parent_lineage(signal),
    }


# ------------------------------------------------------------------
# Accelerometry epoch features
# ------------------------------------------------------------------

def _validate_epoch_axes_compatible(
    axes: dict[str, RawSignalSeries],
    label: str,
) -> None:
    """Reject multi-axis groups that cannot share one epoch grid."""
    if not axes:
        return
    first_label, ref = next(iter(axes.items()))
    _require_uniform_raw_signal(
        ref,
        context=f"{label} epoch processing",
    )
    for ax_label, ax_signal in list(axes.items())[1:]:
        _require_uniform_raw_signal(
            ax_signal,
            context=f"{label} epoch processing",
        )
        if ax_signal.n_samples != ref.n_samples:
            raise ValueError(
                f"{label} axis '{ax_label}' length ({ax_signal.n_samples}) "
                f"does not match axis '{first_label}' length ({ref.n_samples}). "
                "Resample or trim axes before Tier 1 epoch processing."
            )
        if not np.isclose(
            float(ax_signal.sampling_rate_hz),
            float(ref.sampling_rate_hz),
            rtol=1e-6,
            atol=1e-9,
        ):
            raise ValueError(
                f"{label} axis '{ax_label}' sampling rate "
                f"({ax_signal.sampling_rate_hz} Hz) does not match axis "
                f"'{first_label}' sampling rate ({ref.sampling_rate_hz} Hz). "
                "Resample axes onto a common sampling grid before Tier 1."
            )

        # Equal length and fs do not imply alignment: independently started
        # devices (or a dropped leading sample) may have a constant phase
        # offset while satisfying both checks.  Compare actual timestamps in
        # bounded chunks so memmap-backed hour-long recordings stay cheap.
        alignment_atol = max(
            1e-9,
            (1.0 / float(ref.sampling_rate_hz)) * 1e-6,
        )
        if ref.x_time_sec is None and ax_signal.x_time_sec is None:
            continue
        for start in range(0, ref.n_samples, 1_000_000):
            stop = min(ref.n_samples, start + 1_000_000)
            ref_time = ref.get_time_sec(start, stop)
            axis_time = ax_signal.get_time_sec(start, stop)
            if not np.allclose(
                axis_time,
                ref_time,
                rtol=0.0,
                atol=alignment_atol,
            ):
                max_offset = float(np.max(np.abs(axis_time - ref_time)))
                raise ValueError(
                    f"{label} axis '{ax_label}' timestamps do not align with "
                    f"axis '{first_label}' (maximum offset "
                    f"{max_offset:.9g} s). Resample and synchronize axes "
                    "onto the same time grid before Tier 1 epoch processing."
                )


@dataclass
class ReviewBlockResult:
    """Tier 1 review traces and provenance for one contiguous recording block."""

    arrays: dict[str, np.ndarray]
    processing_params: dict[str, Any]

    def summary(self, start: float, stop: float) -> dict[str, Any]:
        """Summarize [start, stop) in seconds on the input channels' time axis."""
        row: dict[str, Any] = {}
        if "beat_sec" in self.arrays:
            row.update(ecg_summary(self.arrays, start, stop))
        if "breath_sec" in self.arrays:
            row.update(respiration_summary(self.arrays, start, stop))
            if "resp_depth" in self.arrays:
                row["resp_depth_unit"] = self.processing_params["sources"]["resp"]["unit"] or "a.u."
        if "motion_sec" in self.arrays:
            row.update(motion_summary(self.arrays, start, stop))
        return row


def _review_values(channel: RawSignalSeries) -> np.ndarray:
    """Preserve native precision for filtering and never write to the source."""
    data = np.asarray(channel.y_values)
    if channel.quality_mask is not None and not channel.quality_mask.all():
        data = data.astype(data.dtype if data.dtype.kind == "f" else float, copy=True)
        data[~channel.quality_mask] = np.nan
    return data


def analyze_review_block(
    *,
    ecg: RawSignalSeries | None = None,
    resp: RawSignalSeries | None = None,
    x: RawSignalSeries | None = None,
    y: RawSignalSeries | None = None,
    motion_limits_mv: tuple[float, float] | None = None,
    chunked: ChunkedProcessingConfig | None = None,
) -> ReviewBlockResult:
    """Run opt-in HR, belt rate, relative belt depth and XY RMS for review.

    Pass one contiguous block at a time. ECG, belt and motion can use different
    sampling rates and start offsets. Explicit timestamps must be uniform and
    use a shared clock in seconds. Implicit axes start at zero. The X and Y
    inputs must share a grid and declare mV. Specify the instrument rails via
    motion_limits_mv when known. Each detector uses the whole block for context.
    Belt depth is a relative excursion in the input unit with no volume conversion.

    Reuse the result's arrays to mark detections and its summary(start, stop)
    for repeated windows. The normal Tier 1 analysis defaults are unchanged.
    """
    channels = {
        role: channel
        for role, channel in (("ecg", ecg), ("resp", resp), ("x", x), ("y", y))
        if channel is not None
    }
    if not channels:
        raise ValueError("Provide ECG, a respiratory belt or both motion axes")
    if (x is None) != (y is None) or (motion_limits_mv is not None and x is None):
        raise ValueError("Motion analysis requires both X and Y channels")
    if ecg is not None:
        cap = (chunked or ChunkedProcessingConfig()).max_ecg_load_mb
        if ecg.n_samples * 8 > cap * 1024**2:
            raise MemoryError(f"ECG block exceeds max_ecg_load_mb ({cap:g} MB)")

    sources = {}
    for role, channel in channels.items():
        parent = _verify_raw_ingest(channel, stage="tier1_review_block")
        if role in ("x", "y"):
            if channel.unit != "mV":
                raise ValueError("Motion X and Y must have unit mV")
        else:
            _require_uniform_raw_signal(channel, context=f"{role} block review")
        origin = float(channel.x_time_sec[0]) if channel.x_time_sec is not None and channel.n_samples else 0.0
        sources[role] = {
            "sampling_rate_hz": float(channel.sampling_rate_hz),
            "start_sec": origin,
            "unit": channel.unit,
            **parent,
            **_raw_validity_provenance(channel),
        }
    if x is not None and y is not None:
        _validate_epoch_axes_compatible({"x": x, "y": y}, "Motion review")

    arrays: dict[str, np.ndarray] = {}
    if ecg is not None:
        arrays.update(analyze_ecg(_review_values(ecg), ecg.sampling_rate_hz))
        arrays["beat_sec"] += sources["ecg"]["start_sec"]
    if resp is not None:
        arrays.update(analyze_respiration(_review_values(resp), resp.sampling_rate_hz))
        arrays["breath_sec"] += sources["resp"]["start_sec"]
        arrays["resp_sec"] += sources["resp"]["start_sec"]
    if x is not None and y is not None:
        arrays.update(analyze_motion(
            _review_values(x), _review_values(y), x.sampling_rate_hz, limits_mv=motion_limits_mv
        ))
        arrays["motion_sec"] += sources["x"]["start_sec"]
    return ReviewBlockResult(
        arrays=arrays,
        processing_params={
            "sources": sources,
            **({"resp_depth": depth_parameters()} if resp is not None else {}),
            "motion_limits_mv": motion_limits_mv,
            "derived_from_signal_ids": [channel.signal_id for channel in channels.values()],
        },
    )


def _fill_nonfinite_for_filter(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fill NaN/Inf for filtfilt, returning the original missing mask.

    scipy's zero-phase filters propagate a single NaN/Inf through the
    whole output.  We interpolate only for the filtering operation, then
    restore missing samples to NaN before epoch statistics are computed.
    """
    arr = np.asarray(values, dtype=np.float64)
    missing = ~np.isfinite(arr)
    if not bool(np.any(missing)):
        return arr, missing

    filled = arr.copy()
    finite_idx = np.where(~missing)[0]
    if len(finite_idx) >= 2:
        filled[missing] = np.interp(np.where(missing)[0], finite_idx, arr[finite_idx])
    elif len(finite_idx) == 1:
        filled[missing] = arr[finite_idx[0]]
    else:
        filled[missing] = 0.0
    return filled, missing


def compute_accel_epoch_features(
    axes: dict[str, RawSignalSeries],
    config: AccelProcessingConfig,
    *,
    config_by_axis: dict[str, AccelProcessingConfig] | None = None,
) -> EpochFeatureResult:
    """Compute epoch-level features from multi-axis accelerometry.

    Parameters
    ----------
    axes : dict[str, RawSignalSeries]
        Mapping from axis label (``"x"``, ``"y"``, ``"z"``) to raw channel.
    config : AccelProcessingConfig
        Epoch and filter parameters.
    config_by_axis : dict[str, AccelProcessingConfig], optional
        Per-axis overrides for fields that can vary locally while sharing
        the same epoch grid.  ``config`` remains the common group config for
        epoch timing and vector-magnitude output.

    Returns
    -------
    EpochFeatureResult
    """
    if not axes:
        raise ValueError("No accelerometry axes provided")
    for axis, axis_signal in sorted(axes.items()):
        _verify_raw_ingest(axis_signal, stage=f"tier1_accel:{axis}")
    _validate_epoch_axes_compatible(axes, "Accelerometry")

    # Use first axis to determine timing
    ref = next(iter(axes.values()))
    fs = ref.sampling_rate_hz
    n = ref.n_samples

    # ── Apply gravity-removal high-pass to full axis signals ONCE ──
    # Applying per-epoch would cause filter transients at every epoch
    # boundary, corrupting ~12% of each window.
    filtered_axes: dict[str, np.ndarray] = {}
    for ax_label, ax_signal in axes.items():
        axis_config = (
            config_by_axis.get(ax_label, config)
            if config_by_axis is not None
            else config
        )
        full, _ = _mask_invalid_raw_values(
            ax_signal,
            ax_signal.get_chunk(0, ax_signal.n_samples),
        )
        if axis_config.high_pass_hz > 0 and fs > 2 * axis_config.high_pass_hz:
            full_for_filter, missing_mask = _fill_nonfinite_for_filter(full)
            nyq = fs / 2.0
            cutoff = axis_config.high_pass_hz / nyq
            if 0 < cutoff < 1.0 and len(full) > 15:
                try:
                    sos = sp_signal.butter(
                        axis_config.high_pass_order,
                        cutoff,
                        btype="high",
                        output="sos",
                    )
                    filtered = sp_signal.sosfiltfilt(sos, full_for_filter)
                    if bool(np.any(missing_mask)):
                        filtered = np.asarray(filtered, dtype=np.float64).copy()
                        filtered[missing_mask] = np.nan
                    filtered_axes[ax_label] = filtered
                except (ValueError, np.linalg.LinAlgError) as exc:
                    logger.warning(
                        "Accelerometry high-pass filter failed for axis '%s': %s. "
                        "Gravity removal was NOT applied.",
                        ax_label, exc,
                    )
                    filtered_axes[ax_label] = full
            else:
                filtered_axes[ax_label] = full
        else:
            filtered_axes[ax_label] = full

    epoch_samples = max(1, int(round(config.epoch_duration_sec * fs)))
    overlap_samples = max(0, int(round(config.epoch_overlap_sec * fs)))
    epochs = list(iter_chunks(n, epoch_samples, overlap_samples))
    n_epochs = len(epochs)

    epoch_center = np.empty(n_epochs, dtype=np.float64)
    epoch_start = np.empty(n_epochs, dtype=np.float64)
    epoch_stop = np.empty(n_epochs, dtype=np.float64)
    rms_per_axis: dict[str, np.ndarray] = {
        ax: np.empty(n_epochs, dtype=np.float64) for ax in axes
    }
    vm_per_epoch = np.empty(n_epochs, dtype=np.float64) if config.compute_vector_magnitude else None
    counts_per_epoch = np.empty(n_epochs, dtype=np.float64)

    for e_idx, (e_start, e_stop) in enumerate(epochs):
        t = ref.get_time_sec(e_start, e_stop)
        epoch_center[e_idx] = (t[0] + t[-1]) / 2.0 if len(t) > 0 else 0.0
        epoch_start[e_idx] = t[0] if len(t) > 0 else 0.0
        epoch_stop[e_idx] = t[-1] if len(t) > 0 else 0.0

        chunk_len = e_stop - e_start
        sum_sq = np.zeros(chunk_len, dtype=np.float64)
        complete_axis_sample = np.ones(chunk_len, dtype=bool)
        any_axis_active = np.zeros(chunk_len, dtype=bool)

        for ax_label in axes:
            axis_config = (
                config_by_axis.get(ax_label, config)
                if config_by_axis is not None
                else config
            )
            chunk = np.array(
                filtered_axes[ax_label][e_start:e_stop], dtype=np.float64,
            )

            finite_mask = np.isfinite(chunk)
            finite = chunk[finite_mask]
            if len(finite) == 0:
                rms_per_axis[ax_label][e_idx] = np.nan
            else:
                rms_per_axis[ax_label][e_idx] = float(np.sqrt(np.mean(finite ** 2)))

            sum_sq[:len(chunk)] += np.where(finite_mask, chunk ** 2, 0.0)
            complete_axis_sample[:len(chunk)] &= finite_mask

            # Activity counts are epoch sample counts, not axis-sample counts:
            # a sample active on x/y/z still contributes once to the epoch.
            any_axis_active[:len(chunk)] |= (
                finite_mask & (np.abs(chunk) > axis_config.activity_threshold_g)
            )

        # Activity counts: active samples with a minimum duration filter.
        # Only count runs of consecutive active samples >= 0.5 s.
        min_run = max(1, int(0.5 * fs))
        padded_at = np.concatenate(([False], any_axis_active, [False]))
        diffs = np.diff(padded_at.astype(np.int8))
        run_starts = np.where(diffs == 1)[0]
        run_ends = np.where(diffs == -1)[0]
        run_lengths = run_ends - run_starts
        counts_per_epoch[e_idx] = int(np.sum(run_lengths[run_lengths >= min_run]))

        if config.compute_vector_magnitude and vm_per_epoch is not None:
            # Vector magnitude: sqrt(x^2 + y^2 + z^2) per complete sample,
            # then mean.  Missing axes are not treated as zero because that
            # would bias magnitude downward for partially missing samples.
            if np.any(complete_axis_sample):
                vm_samples = np.sqrt(sum_sq[complete_axis_sample])
                vm_per_epoch[e_idx] = float(np.mean(vm_samples))
            else:
                vm_per_epoch[e_idx] = np.nan

    processing_params: dict[str, Any] = {
        "epoch_duration_sec": config.epoch_duration_sec,
        "epoch_overlap_sec": config.epoch_overlap_sec,
        "high_pass_hz": config.high_pass_hz,
        "activity_threshold_g": config.activity_threshold_g,
        "activity_counts_definition": (
            "number of epoch samples where any accelerometer axis exceeded "
            "its absolute activity threshold in runs of at least 0.5 s"
        ),
        "compute_vector_magnitude": config.compute_vector_magnitude,
        "vector_magnitude_missing_axis_policy": "complete-axis samples only",
        "axis_signal_ids": {
            ax_label: axes[ax_label].signal_id for ax_label in sorted(axes)
        },
        "derived_from_signal_ids": [
            axes[ax_label].signal_id for ax_label in sorted(axes)
        ],
        "parent_raw_lineage": _raw_axes_parent_lineage(axes),
        "raw_validity_by_axis": {
            str(axis): _raw_validity_provenance(axis_signal)
            for axis, axis_signal in sorted(axes.items())
        },
    }
    if config_by_axis:
        axis_params = {}
        for ax_label, axis_config in sorted(config_by_axis.items()):
            axis_params[ax_label] = {
                "epoch_duration_sec": axis_config.epoch_duration_sec,
                "epoch_overlap_sec": axis_config.epoch_overlap_sec,
                "high_pass_hz": axis_config.high_pass_hz,
                "activity_threshold_g": axis_config.activity_threshold_g,
                "compute_vector_magnitude": axis_config.compute_vector_magnitude,
            }
        processing_params["axis_configs"] = axis_params

    return EpochFeatureResult(
        source_label="accel",
        epoch_center_sec=epoch_center,
        epoch_start_sec=epoch_start,
        epoch_stop_sec=epoch_stop,
        epoch_duration_sec=config.epoch_duration_sec,
        rms_per_axis=rms_per_axis,
        vector_magnitude=vm_per_epoch,
        activity_counts=counts_per_epoch,
        processing_params=processing_params,
    )


# ------------------------------------------------------------------
# Gyroscopy epoch features
# ------------------------------------------------------------------

def compute_gyro_epoch_features(
    axes: dict[str, RawSignalSeries],
    config: GyroProcessingConfig,
    *,
    config_by_axis: dict[str, GyroProcessingConfig] | None = None,
) -> EpochFeatureResult:
    """Compute epoch-level features from multi-axis gyroscopy.

    Same structure as accelerometry.  Optionally applies a high-pass
    filter to remove MEMS bias drift (controlled by ``high_pass_hz``).
    """
    if not axes:
        raise ValueError("No gyroscopy axes provided")
    for axis, axis_signal in sorted(axes.items()):
        _verify_raw_ingest(axis_signal, stage=f"tier1_gyro:{axis}")
    _validate_epoch_axes_compatible(axes, "Gyroscopy")

    ref = next(iter(axes.values()))
    fs = ref.sampling_rate_hz
    n = ref.n_samples
    processing_warnings: list[str] = []

    duration_sec = float(n) / float(fs) if fs > 0 else 0.0
    effective_high_passes = [
        float(
            (
                config_by_axis.get(ax_label, config)
                if config_by_axis is not None
                else config
            ).high_pass_hz
        )
        for ax_label in axes
    ]
    if (
        duration_sec >= 15.0 * 60.0
        and effective_high_passes
        and all(hp <= 0.0 for hp in effective_high_passes)
    ):
        msg = (
            "Gyroscopy high-pass drift removal is disabled for a recording "
            f"{duration_sec / 60.0:.1f} minutes long. MEMS gyro bias drift "
            "can accumulate in long recordings; enable high_pass_hz or "
            "document why drift removal is intentionally off before exporting "
            "gyro RMS metrics."
        )
        logger.warning(msg)
        processing_warnings.append(msg)
        diag.event("tier1.gyro.drift_filter_disabled", {
            "duration_sec": duration_sec,
            "high_pass_hz": effective_high_passes,
        }, level="warn")

    # ── Optional drift-removal high-pass (applied once per axis) ──
    filtered_axes: dict[str, np.ndarray] = {}
    for ax_label, ax_signal in axes.items():
        axis_config = (
            config_by_axis.get(ax_label, config)
            if config_by_axis is not None
            else config
        )
        full, _ = _mask_invalid_raw_values(
            ax_signal,
            ax_signal.get_chunk(0, ax_signal.n_samples),
        )
        if axis_config.high_pass_hz > 0 and fs > 2 * axis_config.high_pass_hz:
            full_for_filter, missing_mask = _fill_nonfinite_for_filter(full)
            nyq = fs / 2.0
            cutoff = axis_config.high_pass_hz / nyq
            if 0 < cutoff < 1.0 and len(full) > 15:
                try:
                    sos = sp_signal.butter(
                        axis_config.high_pass_order,
                        cutoff,
                        btype="high",
                        output="sos",
                    )
                    filtered = sp_signal.sosfiltfilt(sos, full_for_filter)
                    if bool(np.any(missing_mask)):
                        filtered = np.asarray(filtered, dtype=np.float64).copy()
                        filtered[missing_mask] = np.nan
                    filtered_axes[ax_label] = filtered
                except (ValueError, np.linalg.LinAlgError) as exc:
                    logger.warning(
                        "Gyroscopy high-pass filter failed for axis '%s': %s. "
                        "Drift removal was NOT applied.",
                        ax_label, exc,
                    )
                    filtered_axes[ax_label] = full
            else:
                filtered_axes[ax_label] = full
        else:
            filtered_axes[ax_label] = full

    epoch_samples = max(1, int(round(config.epoch_duration_sec * fs)))
    overlap_samples = max(0, int(round(config.epoch_overlap_sec * fs)))
    epochs = list(iter_chunks(n, epoch_samples, overlap_samples))
    n_epochs = len(epochs)

    epoch_center = np.empty(n_epochs, dtype=np.float64)
    epoch_start = np.empty(n_epochs, dtype=np.float64)
    epoch_stop = np.empty(n_epochs, dtype=np.float64)
    rms_per_axis: dict[str, np.ndarray] = {
        ax: np.empty(n_epochs, dtype=np.float64) for ax in axes
    }

    for e_idx, (e_start, e_stop) in enumerate(epochs):
        t = ref.get_time_sec(e_start, e_stop)
        epoch_center[e_idx] = (t[0] + t[-1]) / 2.0 if len(t) > 0 else 0.0
        epoch_start[e_idx] = t[0] if len(t) > 0 else 0.0
        epoch_stop[e_idx] = t[-1] if len(t) > 0 else 0.0

        for ax_label in axes:
            chunk = np.array(
                filtered_axes[ax_label][e_start:e_stop], dtype=np.float64,
            )
            finite = chunk[np.isfinite(chunk)]
            if len(finite) == 0:
                rms_per_axis[ax_label][e_idx] = np.nan
            else:
                rms_per_axis[ax_label][e_idx] = float(np.sqrt(np.mean(finite ** 2)))

    processing_params: dict[str, Any] = {
        "epoch_duration_sec": config.epoch_duration_sec,
        "epoch_overlap_sec": config.epoch_overlap_sec,
        "axis_signal_ids": {
            ax_label: axes[ax_label].signal_id for ax_label in sorted(axes)
        },
        "derived_from_signal_ids": [
            axes[ax_label].signal_id for ax_label in sorted(axes)
        ],
        "parent_raw_lineage": _raw_axes_parent_lineage(axes),
        "raw_validity_by_axis": {
            str(axis): _raw_validity_provenance(axis_signal)
            for axis, axis_signal in sorted(axes.items())
        },
    }
    if processing_warnings:
        processing_params["warnings"] = processing_warnings
    if config.high_pass_hz > 0:
        processing_params["high_pass_hz"] = config.high_pass_hz
        processing_params["high_pass_order"] = config.high_pass_order
    if config_by_axis:
        processing_params["axis_configs"] = {
            ax_label: {
                "epoch_duration_sec": axis_config.epoch_duration_sec,
                "epoch_overlap_sec": axis_config.epoch_overlap_sec,
                "high_pass_hz": axis_config.high_pass_hz,
                "high_pass_order": axis_config.high_pass_order,
            }
            for ax_label, axis_config in sorted(config_by_axis.items())
        }

    return EpochFeatureResult(
        source_label="gyro",
        epoch_center_sec=epoch_center,
        epoch_start_sec=epoch_start,
        epoch_stop_sec=epoch_stop,
        epoch_duration_sec=config.epoch_duration_sec,
        rms_per_axis=rms_per_axis,
        vector_magnitude=None,
        activity_counts=None,
        processing_params=processing_params,
    )


# ------------------------------------------------------------------
# Respiratory peak detection
# ------------------------------------------------------------------

def detect_respiratory_peaks(
    signal: RawSignalSeries,
    config: RespiratoryProcessingConfig,
    quality_config: SignalQualityConfig,
    *,
    quality_report: SignalQualityReport | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> RespiratoryResult:
    """Detect breath peaks in a raw respiratory waveform.

    Processing:
    1. Signal quality assessment (if not provided)
    2. Belt-aware ``respbelt`` analysis when enabled (primary path):
       peak/trough cycle detection, windowed TD/FD/xcorr RR fusion,
       relative depth/RVT, SQI, and confidence.
    3. Basic scipy peak detection fallback if respbelt cannot run.
    4. Inter-breath interval, breath rate, and annotation computation.
    """
    _verify_raw_ingest(signal, stage="tier1_respiratory")
    fs = signal.sampling_rate_hz

    def _progress(message: str, fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(message, float(np.clip(fraction, 0.0, 1.0)))

    fallback_chain: list[str] = []

    # fs-plausibility gate.  Values below 1 Hz are not physiologically useful
    # for breath timing and non-finite values indicate corrupt metadata.  High
    # acquisition rates (e.g. LabChart at 1000 Hz) are common, however; the
    # respbelt primary path resamples to its configured analysis_fs before the
    # expensive respiratory estimators run, so high fs is not by itself an
    # error when that path is enabled.
    if not (np.isfinite(fs) and 1.0 <= float(fs)):
        logger.error(
            "Respiratory channel '%s' has implausible fs=%s Hz "
            "(expected finite value >= 1 Hz).  Skipping detection.",
            signal.signal_id, fs,
        )
        diag.event("tier1.resp.implausible_fs", {
            "signal_id": signal.signal_id,
            "fs": float(fs) if np.isfinite(fs) else None,
        }, level="error")
        if quality_report is None:
            quality_report = SignalQualityReport(
                signal_id=str(signal.signal_id),
                snr_db=float("nan"),
                baseline_wander_amplitude=float("nan"),
                saturation_fraction=float("nan"),
                lead_off_detected=False,
                per_window_snr=np.asarray([], dtype=np.float64),
                per_window_quality=np.asarray([], dtype="U8"),
                overall_quality="bad",
                warnings=[
                    "Signal quality was not assessed because the declared "
                    f"sampling rate ({fs!r} Hz) is invalid."
                ],
            )
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="implausible_fs",
            fallback_chain=fallback_chain,
        )
    if float(fs) > 200.0 and not config.respbelt_enabled:
        logger.warning(
            "Respiratory channel '%s' has fs=%.1f Hz. Enable respbelt "
            "resampling or downsample before using the NeuroKit2/scipy "
            "respiratory paths.",
            signal.signal_id, fs,
        )
        diag.event("tier1.resp.high_fs_requires_resampling", {
            "signal_id": signal.signal_id,
            "fs": float(fs),
            "respbelt_enabled": False,
        }, level="warn")
        if quality_report is None:
            quality_report = assess_signal_quality(
                signal, quality_config, signal_type="resp",
            )
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="high_fs_requires_resampling",
            fallback_chain=fallback_chain,
        )
    if float(fs) > 200.0:
        diag.event("tier1.resp.high_fs_resampled", {
            "signal_id": signal.signal_id,
            "input_fs": float(fs),
            "analysis_fs": 50.0,
        }, level="info")

    _require_uniform_raw_signal(signal, context="Respiratory peak detection")

    if quality_report is None:
        _progress("assessing respiratory quality", 0.02)
        quality_report = assess_signal_quality(signal, quality_config, signal_type="resp")

    # Load full signal
    _progress("loading respiratory signal", 0.04)
    raw_input = signal.get_chunk(0, signal.n_samples)
    resp_reference, nan_mask = _mask_invalid_raw_values(signal, raw_input)

    # Reject mostly-NaN signals
    finite_frac = np.sum(~nan_mask) / max(1, len(resp_reference))
    if finite_frac < 0.10:
        logger.warning(
            "Respiratory channel '%s' has only %.1f%% usable samples; skipping.",
            signal.signal_id, finite_frac * 100,
        )
        diag.event("tier1.resp.empty_result", {
            "signal_id": signal.signal_id,
            "reason": "insufficient_finite_data",
            "finite_pct": round(finite_frac * 100, 1),
        }, level="warn")
        _progress("respiratory detection complete", 1.0)
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="insufficient_finite_data",
            fallback_chain=fallback_chain,
        )

    respbelt_primary_error: str | None = None
    respbelt_skipped_reason: str | None = None
    # respbelt requires >= 5 seconds of signal for its windowed analysis.
    # For shorter inputs (preview slices, very short recordings), skip
    # respbelt and fall through to the basic detection path.
    _min_respbelt_samples = max(int(5.0 * fs), 1)
    _respbelt_feasible = (
        config.respbelt_enabled
        and signal.n_samples >= _min_respbelt_samples
    )
    if config.respbelt_enabled and not _respbelt_feasible:
        respbelt_skipped_reason = "signal_too_short"
    if _respbelt_feasible:
        try:
            _progress("running respbelt respiratory analysis", 0.06)
            diag.event("tier1.resp.branch_chosen", {
                "signal_id": signal.signal_id,
                "branch": "respbelt_primary",
            })
            return _detect_respiratory_with_respbelt(
                signal,
                resp_reference,
                nan_mask,
                config,
                quality_report,
                fs,
                progress_callback=_progress,
            )
        except Exception as exc:
            if exc.__class__.__name__ == "CancelledError":
                raise
            respbelt_primary_error = str(exc)
            fallback_chain.append("respbelt_primary")
            # Elevated from DEBUG to WARNING — silent-fallback rule.
            # Preview-slice gates are handled BEFORE this try/except, so any
            # exception reaching here is a real failure worth surfacing.
            logger.warning(
                "respbelt analysis failed for '%s'; falling back: %s",
                signal.signal_id, exc,
            )
            diag.event("tier1.resp.respbelt_failed", {
                "signal_id": signal.signal_id,
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="warn")

    # Route to the appropriate cleaning + peak-detection path.
    # Each fallback handles unusable samples for its own filter.
    resp_raw = resp_reference.copy()
    if config.cleaning_method == "neurokit2_khodadad2018":
        _progress("detecting breaths (software default — NeuroKit2 Khodadad 2018)", 0.20)
        diag.event("tier1.resp.branch_chosen", {
            "signal_id": signal.signal_id,
            "branch": "neurokit2_khodadad2018",
            "respbelt_skipped_reason": respbelt_skipped_reason,
        })
        return _detect_respiratory_peaks_neurokit2(
            signal, resp_raw, nan_mask, resp_reference, config, quality_report, fs,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            fallback_chain=fallback_chain,
            progress_callback=_progress,
        )

    # scipy_legacy path
    _progress("detecting breaths (alternative — scipy legacy)", 0.12)
    diag.event("tier1.resp.branch_chosen", {
        "signal_id": signal.signal_id,
        "branch": "scipy_legacy",
        "respbelt_skipped_reason": respbelt_skipped_reason,
    })
    return _detect_respiratory_peaks_scipy_legacy(
        signal, resp_raw, nan_mask, resp_reference, config, quality_report, fs,
        respbelt_primary_error=respbelt_primary_error,
        respbelt_skipped_reason=respbelt_skipped_reason,
        fallback_chain=fallback_chain,
        progress_callback=_progress,
    )


def _detect_respiratory_peaks_neurokit2(
    signal: RawSignalSeries,
    resp_raw: np.ndarray,
    nan_mask: np.ndarray,
    resp_reference: np.ndarray,
    config: RespiratoryProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    respbelt_primary_error: str | None = None,
    respbelt_skipped_reason: str | None = None,
    fallback_chain: list[str] | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> RespiratoryResult:
    """Software-default respiratory path: NeuroKit2 Khodadad 2018.

    Uses ``nk.rsp_clean(method='khodadad2018')`` for bandpass + outlier
    correction and ``nk.rsp_findpeaks`` for inhalation peak detection.
    Annotation (N/S/L/A) is applied as a custom post-processing step.

    References: Khodadad et al. 2018; Makowski et al. 2021
    (*Frontiers in Neuroinformatics*).
    """
    import neurokit2 as nk

    def _progress(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, float(np.clip(frac, 0.0, 1.0)))

    # NaN → 0 before passing to NeuroKit2 (it expects a finite array)
    if nan_mask.any():
        nan_frac = float(np.sum(nan_mask)) / len(nan_mask)
        resp_input = resp_raw.copy()
        resp_input[nan_mask] = 0.0
        if nan_frac > 0.05:
            logger.warning(
                "Respiratory channel '%s' has %.1f%% NaN samples replaced with "
                "zero before NeuroKit2 cleaning.",
                signal.signal_id, nan_frac * 100,
            )
    else:
        resp_input = resp_raw

    fallback_chain = list(fallback_chain) if fallback_chain is not None else []
    neurokit2_fallback_reason: str | None = None

    # Khodadad cleaning in NeuroKit2 0.2.13 has a 3 Hz upper cutoff.
    # Nyquist must strictly exceed it.
    if int(round(fs)) <= 6:
        neurokit2_fallback_reason = f"fs_below_minimum_{int(round(fs))}hz"
        logger.warning(
            "Respiratory channel '%s' has fs=%.1f Hz, below NeuroKit2 minimum "
            "(over 6 Hz); falling back to scipy legacy path.",
            signal.signal_id, fs,
        )
        diag.event("tier1.resp.nk2_fallback", {
            "signal_id": signal.signal_id,
            "reason": neurokit2_fallback_reason,
            "fs": float(fs),
        }, level="warn")
        fallback_chain.append("neurokit2_khodadad2018")
        return _detect_respiratory_peaks_scipy_legacy(
            signal, resp_raw, nan_mask, resp_reference, config, quality_report, fs,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
            fallback_chain=fallback_chain,
            progress_callback=progress_callback,
        )

    _progress("cleaning respiratory signal (NeuroKit2)", 0.30)
    try:
        cleaned = nk.rsp_clean(resp_input, sampling_rate=int(round(fs)), method="khodadad2018")
    except Exception as exc:
        neurokit2_fallback_reason = f"rsp_clean_failed: {type(exc).__name__}: {exc}"
        logger.warning(
            "NeuroKit2 rsp_clean failed for '%s' (%s); falling back to scipy legacy.",
            signal.signal_id, exc,
        )
        diag.event("tier1.resp.nk2_fallback", {
            "signal_id": signal.signal_id,
            "reason": "rsp_clean_failed",
            "exc_type": type(exc).__name__,
            "error": str(exc),
        }, level="warn")
        fallback_chain.append("neurokit2_khodadad2018")
        return _detect_respiratory_peaks_scipy_legacy(
            signal, resp_raw, nan_mask, resp_reference, config, quality_report, fs,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
            fallback_chain=fallback_chain,
            progress_callback=progress_callback,
        )

    _progress("detecting breath peaks (NeuroKit2)", 0.60)
    try:
        peaks_info = nk.rsp_findpeaks(cleaned, sampling_rate=int(round(fs)))
        peaks = np.asarray(peaks_info.get("RSP_Peaks", []), dtype=int)
    except Exception as exc:
        neurokit2_fallback_reason = f"rsp_findpeaks_failed: {type(exc).__name__}: {exc}"
        # Elevated from DEBUG to WARNING — silent-fallback rule.
        logger.warning(
            "NeuroKit2 rsp_findpeaks failed for '%s' (%s); falling back to scipy legacy.",
            signal.signal_id, exc,
        )
        diag.event("tier1.resp.nk2_fallback", {
            "signal_id": signal.signal_id,
            "reason": "rsp_findpeaks_failed",
            "exc_type": type(exc).__name__,
            "error": str(exc),
        }, level="warn")
        fallback_chain.append("neurokit2_khodadad2018")
        return _detect_respiratory_peaks_scipy_legacy(
            signal, resp_raw, nan_mask, resp_reference, config, quality_report, fs,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
            fallback_chain=fallback_chain,
            progress_callback=progress_callback,
        )

    # Filter peaks that fall inside NaN regions
    if nan_mask.any() and len(peaks) > 0:
        peaks = peaks[peaks < len(nan_mask)]
        peaks = peaks[~nan_mask[peaks]]
    if len(peaks) > 1 and not np.all(np.diff(peaks) > 0):
        peaks = np.sort(peaks)

    # Refine to local raw-signal maximum (±half median inter-breath interval)
    if len(peaks) > 0:
        refinement_window = max(
            1,
            int(round(config.min_breath_interval_sec * fs * 0.5)),
        )
        peaks = _refine_peaks_to_local_maxima(
            resp_reference, peaks, half_window_samples=refinement_window,
        )
        peaks = np.unique(peaks.astype(int))

    if len(peaks) == 0:
        logger.warning("No breath peaks detected in '%s' (NeuroKit2 path).", signal.signal_id)
        diag.event("tier1.resp.empty_result", {
            "signal_id": signal.signal_id,
            "reason": "no_peaks_found",
            "branch": "neurokit2_khodadad2018",
        }, level="warn")
        _progress("respiratory detection complete", 1.0)
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="no_peaks_found",
            fallback_chain=fallback_chain,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
        )

    _progress("annotating breath intervals", 0.85)
    return _build_resp_result(
        signal, peaks, resp_reference, nan_mask, config, quality_report, fs,
        method="neurokit2_khodadad2018",
        respbelt_primary_error=respbelt_primary_error,
        respbelt_skipped_reason=respbelt_skipped_reason,
        neurokit2_fallback_reason=neurokit2_fallback_reason,
        fallback_chain=fallback_chain,
        progress_callback=progress_callback,
    )


def _detect_respiratory_peaks_scipy_legacy(
    signal: RawSignalSeries,
    resp_raw: np.ndarray,
    nan_mask: np.ndarray,
    resp_reference: np.ndarray,
    config: RespiratoryProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    respbelt_primary_error: str | None = None,
    respbelt_skipped_reason: str | None = None,
    neurokit2_fallback_reason: str | None = None,
    fallback_chain: list[str] | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> RespiratoryResult:
    """Experimental legacy path: custom scipy bandpass + Hampel + find_peaks.

    Preserved for comparison and for recordings where NeuroKit2 fails.
    Activated by setting ``config.cleaning_method = "scipy_legacy"``.
    """
    fallback_chain = list(fallback_chain) if fallback_chain is not None else []

    def _progress(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, float(np.clip(frac, 0.0, 1.0)))

    # NaN → 0 for filtering
    if nan_mask.any():
        nan_frac = float(np.sum(nan_mask)) / len(nan_mask)
        resp_raw = resp_raw.copy()
        resp_raw[nan_mask] = 0.0
        if nan_frac > 0.05:
            logger.warning(
                "Respiratory channel '%s' has %.1f%% NaN samples replaced with "
                "zero for filtering.  Spurious peak detections may occur "
                "near NaN boundaries.",
                signal.signal_id, nan_frac * 100,
            )

    # Bandpass filter (SOS form for numerical stability)
    _progress("filtering respiratory signal (scipy legacy)", 0.30)
    nyq = fs / 2.0
    low = config.bandpass_low_hz / nyq
    high = min(config.bandpass_high_hz, nyq * 0.95) / nyq
    _filter_warning: str | None = None
    if 0 < low < high < 1.0:
        try:
            sos = sp_signal.butter(
                config.bandpass_order, [low, high], btype="band", output="sos",
            )
            resp_filtered = sp_signal.sosfiltfilt(sos, resp_raw)
        except (ValueError, np.linalg.LinAlgError) as exc:
            resp_filtered = resp_raw
            _filter_warning = (
                f"Bandpass filter ({config.bandpass_low_hz}–"
                f"{config.bandpass_high_hz} Hz) could not be applied to "
                f"'{signal.signal_id}': {exc}.  "
                f"Detection ran on the unfiltered signal; this changes the declared processing path."
            )
            logger.warning(_filter_warning)
    else:
        resp_filtered = resp_raw
        _filter_warning = (
            f"Bandpass filter ({config.bandpass_low_hz}–"
            f"{config.bandpass_high_hz} Hz) could not be applied to "
            f"'{signal.signal_id}' at fs={fs:.0f} Hz (cutoffs outside valid range).  "
            f"Detection ran on the unfiltered signal."
        )
        logger.warning(_filter_warning)

    if config.hampel_enabled:
        _progress("suppressing respiratory spikes (scipy legacy)", 0.48)
        resp_filtered = _suppress_resp_spikes_hampel(resp_filtered, config, fs)

    _progress("detecting breath peaks (scipy legacy)", 0.72)
    min_distance = max(1, int(round(config.min_breath_interval_sec * fs)))
    finite_vals = resp_filtered[np.isfinite(resp_filtered)]
    if len(finite_vals) < 3:
        # Audit Batch W: was a silent _empty_resp_result with no
        # reason / fallback_chain / respbelt_primary_error -- the
        # entire fallback history was discarded.  Now carries full
        # provenance so downstream consumers can see why we ended up
        # here.
        diag.event("tier1.resp.empty_result", {
            "signal_id": signal.signal_id,
            "reason": "too_few_finite_samples_for_prominence",
            "branch": "scipy_legacy",
            "n_finite_samples": int(len(finite_vals)),
        }, level="warn")
        _progress("respiratory detection complete", 1.0)
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="too_few_finite_samples_for_prominence",
            fallback_chain=fallback_chain,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
        )

    if config.use_iqr_prominence:
        q75, q25 = np.percentile(finite_vals, [75, 25])
        eff_range = float(q75 - q25)
        if eff_range < 1e-10:
            eff_range = float(np.max(finite_vals) - np.min(finite_vals))
    else:
        eff_range = float(np.max(finite_vals) - np.min(finite_vals))

    noise_floor = float(np.std(finite_vals)) * 2
    prominence = max(eff_range * config.peak_prominence_fraction, noise_floor) if eff_range > 0 else 0

    peaks, _ = sp_signal.find_peaks(
        resp_filtered,
        distance=min_distance,
        prominence=prominence if prominence > 0 else None,
    )

    if nan_mask.any() and len(peaks) > 0:
        peaks = peaks[~nan_mask[peaks]]
    if len(peaks) > 1 and not np.all(np.diff(peaks) > 0):
        peaks = np.sort(peaks)
    if len(peaks) > 0:
        refinement_window = max(1, int(round(config.min_breath_interval_sec * fs * 0.5)))
        peaks = _refine_peaks_to_local_maxima(
            resp_reference, peaks, half_window_samples=refinement_window,
        )
        peaks = np.unique(peaks.astype(int))

    if len(peaks) == 0:
        logger.warning("No breath peaks detected in '%s' (scipy legacy).", signal.signal_id)
        diag.event("tier1.resp.empty_result", {
            "signal_id": signal.signal_id,
            "reason": "no_peaks_found",
            "branch": "scipy_legacy",
        }, level="warn")
        _progress("respiratory detection complete", 1.0)
        return _empty_resp_result(
            signal, quality_report, config, fs,
            reason="no_peaks_found",
            fallback_chain=fallback_chain,
            respbelt_primary_error=respbelt_primary_error,
            respbelt_skipped_reason=respbelt_skipped_reason,
            neurokit2_fallback_reason=neurokit2_fallback_reason,
        )

    _progress("building respiratory result (scipy legacy)", 0.90)
    result = _build_resp_result(
        signal, peaks, resp_reference, nan_mask, config, quality_report, fs,
        method="scipy_legacy",
        respbelt_primary_error=respbelt_primary_error,
        respbelt_skipped_reason=respbelt_skipped_reason,
        neurokit2_fallback_reason=neurokit2_fallback_reason,
        fallback_chain=fallback_chain,
        progress_callback=progress_callback,
    )
    if _filter_warning is not None:
        result.processing_params["filter_warning"] = _filter_warning
        result.processing_params["filter_source"] = "unfiltered"
        result.processing_params.pop("bandpass_hz", None)
        result.processing_params.pop("bandpass_order", None)
    result.processing_params["peak_prominence"] = float(prominence)
    return result


def _resp_base_params(
    config: RespiratoryProcessingConfig,
    fs: float,
    n_samples: int,
    *,
    method: str,
    detection_source: str,
) -> dict[str, Any]:
    """Report the active processing path separately from saved preferences."""
    params = {
        "cleaning_method": method,
        "cleaning_method_requested": config.cleaning_method,
        "requested_settings": asdict(config),
        "detection_source": detection_source,
        "respbelt_enabled": method == "respbelt_primary",
        "sampling_rate_hz": fs,
        "n_samples": int(n_samples),
        "fallback_chain": [],
    }
    if method == "empty_result":
        return params
    params.update(
        min_breath_interval_sec=config.min_breath_interval_sec,
        max_breath_interval_sec=config.max_breath_interval_sec,
    )
    if method == "neurokit2_khodadad2018":
        import neurokit2 as nk

        params.update(
            filter_source="neurokit2.rsp_clean(khodadad2018)",
            neurokit2_version=getattr(nk, "__version__", "unknown"),
            cleaning_sampling_rate_hz=round(fs),
        )
        return params

    params["hampel_enabled"] = bool(config.hampel_enabled)
    if config.hampel_enabled or (
        method == "respbelt_primary" and config.use_separate_depth_signal and config.depth_hampel_enabled
    ):
        params.update(hampel_window_sec=config.hampel_window_sec, hampel_threshold=config.hampel_threshold)
    if method == "scipy_legacy":
        params.update(
            filter_source="scipy_butterworth",
            bandpass_hz=[config.bandpass_low_hz, min(config.bandpass_high_hz, fs * 0.475)],
            bandpass_order=config.bandpass_order,
            peak_prominence_fraction=config.peak_prominence_fraction,
            use_iqr_prominence=bool(config.use_iqr_prominence),
        )
    return params


def _build_resp_result(
    signal: RawSignalSeries,
    peaks: np.ndarray,
    resp_reference: np.ndarray,
    nan_mask: np.ndarray,
    config: RespiratoryProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    method: str,
    respbelt_primary_error: str | None = None,
    respbelt_skipped_reason: str | None = None,
    neurokit2_fallback_reason: str | None = None,
    fallback_chain: list[str] | None = None,
    progress_callback: Callable[[str, float], None] | None = None,
) -> RespiratoryResult:
    """Shared annotation + result assembly for both respiratory paths."""
    def _progress(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, float(np.clip(frac, 0.0, 1.0)))

    # Peak refinement is the last operation allowed to move a marker.  Apply
    # the device/non-finite validity boundary after it so no final marker can
    # land inside an unusable sample run.
    peaks = np.asarray(peaks, dtype=int)
    if len(peaks) > 0:
        in_bounds = (peaks >= 0) & (peaks < len(nan_mask))
        peaks = peaks[in_bounds]
        if len(peaks) > 0:
            peaks = peaks[~nan_mask[peaks]]

    peak_times = signal.get_time_sec(0, signal.n_samples)[peaks]
    breath_intervals = np.diff(peak_times)
    breath_rate = _rate_from_positive_intervals(breath_intervals, numerator=60.0)

    annotations = np.full(len(peaks), "N", dtype="U1")
    if len(breath_intervals) > 0:
        too_long = breath_intervals > config.max_breath_interval_sec
        annotations[1:][too_long] = "L"

        _resp_ectopic_threshold = RESP_SUSPECT_THRESHOLD
        local_window = min(ECTOPIC_ROLLING_WINDOW, len(breath_intervals))
        if local_window >= 3:
            import pandas as pd
            bi_series = pd.Series(breath_intervals)
            local_med = bi_series.rolling(
                window=local_window, center=True, min_periods=ECTOPIC_MIN_PERIODS,
            ).median().to_numpy()
            deviation = np.abs(breath_intervals - local_med) / np.where(
                local_med > 0, local_med, 1.0,
            )
            suspect_mask = deviation > _resp_ectopic_threshold
            not_long = annotations[1:] != "L"
            annotations[1:][suspect_mask & not_long] = "S"

    if nan_mask.any() and len(peaks) > 0:
        nan_adjacent = _peaks_near_nan(peaks, nan_mask, margin=max(1, int(0.5 * fs)))
        annotations[nan_adjacent] = "A"

    annotations, invalid_crossing_intervals = _mark_invalid_interval_boundaries(
        annotations,
        peaks,
        nan_mask,
    )
    valid_interval = interval_valid_mask(annotations)
    if valid_interval.size == breath_rate.size:
        breath_rate = np.where(valid_interval, breath_rate, np.nan)

    # Determine the canonical detection_source label for this method.
    # detection_source distinguishes "respbelt was never attempted"
    # from "respbelt failed and we fell back" -- previously this key
    # only existed on the respbelt path so consumers couldn't tell.
    if method == "neurokit2_khodadad2018":
        detection_source = "neurokit2_khodadad2018"
    elif method == "scipy_legacy":
        detection_source = "scipy_legacy"
    else:
        detection_source = method
    params = _resp_base_params(
        config, fs, signal.n_samples,
        method=method, detection_source=detection_source,
    )
    params["fallback_chain"] = list(fallback_chain) if fallback_chain else []
    params["n_intervals_crossing_invalid_samples"] = int(
        np.sum(invalid_crossing_intervals)
    )
    params.update(_raw_validity_provenance(signal, nan_mask))
    params.update(_raw_parent_lineage(signal))
    if respbelt_primary_error is not None:
        params["respbelt_enrichment_error"] = respbelt_primary_error
    if respbelt_skipped_reason is not None:
        params["respbelt_skipped_reason"] = respbelt_skipped_reason
    if neurokit2_fallback_reason is not None:
        params["neurokit2_fallback_reason"] = neurokit2_fallback_reason

    _progress("respiratory detection complete", 1.0)
    return RespiratoryResult(
        signal_id=signal.signal_id,
        breath_peak_indices=peaks,
        breath_peak_times_sec=peak_times,
        breath_intervals_sec=breath_intervals,
        breath_rate_bpm=breath_rate,
        breath_annotations=annotations,
        quality_report=quality_report,
        processing_params=params,
    )


def _detect_respiratory_with_respbelt(
    signal: RawSignalSeries,
    raw_signal: np.ndarray,
    nan_mask: np.ndarray,
    config: RespiratoryProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
) -> RespiratoryResult:
    """Run the belt-aware respiratory pipeline as the primary app result."""
    from respbelt.processor import RespiratoryBeltProcessor

    def _progress(message: str, fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(message, float(np.clip(fraction, 0.0, 1.0)))

    rb_cfg = _make_respbelt_config(config)

    # Track the most recent progress fraction so the per-window
    # cancel checkpoint can re-emit it (Batch Y).  The worker's
    # check_cancelled fires inside progress_callback, so calling it
    # every iteration is what closes the multi-second cancel-latency
    # gap on long respbelt runs.  Re-emitting the SAME fraction keeps
    # the status bar stable.
    _last_fraction: list[float] = [0.06]

    def _respbelt_progress(message: str, fraction: float) -> None:
        scaled = 0.06 + 0.80 * float(np.clip(fraction, 0.0, 1.0))
        _last_fraction[0] = scaled
        _progress(message, scaled)

    def _respbelt_cancel_check() -> None:
        if progress_callback is not None:
            # Empty-message tick at last-known fraction triggers
            # check_cancelled in the worker without changing the UI
            # status text (worker emits progress.emit only when fraction
            # changes appreciably).
            progress_callback("", _last_fraction[0])

    rb_result = RespiratoryBeltProcessor(rb_cfg).process(
        raw_signal,
        fs,
        progress_callback=_respbelt_progress,
        cancel_check=_respbelt_cancel_check,
    )

    _progress("sorting respiratory breath records", 0.87)
    records = sorted(
        [
            br for br in (rb_result.breath_records or [])
            if np.isfinite(getattr(br, "peak_sec", np.nan))
        ],
        key=lambda br: float(br.peak_sec),
    )

    if records:
        _progress("building native respiratory reference", 0.89)
        native_reference = _build_native_respbelt_reference(
            raw_signal,
            fs,
            replace(config, bandpass_low_hz=rb_cfg.filter_low_hz,
                    bandpass_high_hz=rb_cfg.filter_high_hz),
        )
        _progress("refining breath marker positions", 0.92)
        peak_indices, peak_times = _refine_respbelt_peak_locations(
            signal,
            records,
            fs,
            native_reference,
            config,
        )
        amplitudes = np.array(
            [
                float(br.amplitude)
                if getattr(br, "valid", False) and np.isfinite(br.amplitude)
                else np.nan
                for br in records
            ],
            dtype=np.float64,
        )
        # Build per-breath sigh arrays aligned to `records` (same sorted
        # filter used for `amplitudes`).  Dedup via unique_pos keeps
        # these aligned with `peak_indices`.  Before this fix, sigh
        # arrays were built later in _attach_respbelt_window_outputs
        # from the unfiltered rb_result.breath_records, so refinement
        # collisions silently dropped sighs from export (length
        # mismatch -> bridge guard threw them away).
        is_sigh_arr = np.array(
            [bool(getattr(br, "is_sigh", False)) for br in records],
            dtype=bool,
        )
        sigh_ratio_arr = np.array(
            [
                float(getattr(br, "sigh_amplitude_ratio", float("nan")))
                for br in records
            ],
            dtype=np.float64,
        )
        # Extended per-breath detail (Batch T).  Carries the fields a
        # reviewer needs to reproduce candidate amplitudes and audit the
        # SQI gate.  All aligned to `records` then filtered by
        # unique_pos below.
        insp_onset_arr = np.array(
            [float(getattr(br, "insp_onset_sec", float("nan"))) for br in records],
            dtype=np.float64,
        )
        trough_arr = np.array(
            [float(getattr(br, "trough_sec", float("nan"))) for br in records],
            dtype=np.float64,
        )
        sqi_arr_breaths = np.array(
            [float(getattr(br, "local_quality", float("nan"))) for br in records],
            dtype=np.float64,
        )
        # RVT: respbelt computes at the window level, not per-breath
        # directly on BreathRecord.  We derive per-breath RVT from
        # amplitude / cycle_duration_sec (matches the simplified
        # Birn-2006 variant declared in rvt_method provenance).
        rvt_arr = np.array(
            [
                float(getattr(br, "amplitude", float("nan")))
                / float(getattr(br, "cycle_duration_sec", float("nan")))
                if (
                    config.compute_rvt
                    and np.isfinite(getattr(br, "amplitude", np.nan))
                    and getattr(br, "cycle_duration_sec", 0.0) > 0
                )
                else float("nan")
                for br in records
            ],
            dtype=np.float64,
        )
        context_arr = np.array(
            [str(getattr(br, "context_label", "")) for br in records],
            dtype=object,
        )
        if len(peak_indices) > 1:
            _, unique_pos = np.unique(peak_indices, return_index=True)
            unique_pos = np.sort(unique_pos)
            n_dropped = len(peak_indices) - len(unique_pos)
            if n_dropped > 0:
                diag.event("tier1.resp.sigh_alignment_dedup", {
                    "signal_id": signal.signal_id,
                    "n_before": int(len(peak_indices)),
                    "n_after": int(len(unique_pos)),
                    "n_dropped": int(n_dropped),
                })
            peak_indices = peak_indices[unique_pos]
            peak_times = peak_times[unique_pos]
            amplitudes = amplitudes[unique_pos]
            is_sigh_arr = is_sigh_arr[unique_pos]
            sigh_ratio_arr = sigh_ratio_arr[unique_pos]
            insp_onset_arr = insp_onset_arr[unique_pos]
            trough_arr = trough_arr[unique_pos]
            sqi_arr_breaths = sqi_arr_breaths[unique_pos]
            rvt_arr = rvt_arr[unique_pos]
            context_arr = context_arr[unique_pos]

        # Refinement may move a respbelt marker onto a device-rejected or
        # non-finite sample.  Remove such markers and every aligned per-breath
        # field before forming intervals.
        usable_peak = (
            (peak_indices >= 0)
            & (peak_indices < len(nan_mask))
        )
        if bool(np.any(usable_peak)):
            usable_peak &= ~nan_mask[peak_indices.clip(0, len(nan_mask) - 1)]
        peak_indices = peak_indices[usable_peak]
        peak_times = peak_times[usable_peak]
        amplitudes = amplitudes[usable_peak]
        is_sigh_arr = is_sigh_arr[usable_peak]
        sigh_ratio_arr = sigh_ratio_arr[usable_peak]
        insp_onset_arr = insp_onset_arr[usable_peak]
        trough_arr = trough_arr[usable_peak]
        sqi_arr_breaths = sqi_arr_breaths[usable_peak]
        rvt_arr = rvt_arr[usable_peak]
        context_arr = context_arr[usable_peak]
    else:
        peak_indices = np.array([], dtype=int)
        peak_times = np.array([], dtype=np.float64)
        amplitudes = None
        is_sigh_arr = np.array([], dtype=bool)
        sigh_ratio_arr = np.array([], dtype=np.float64)
        insp_onset_arr = np.array([], dtype=np.float64)
        trough_arr = np.array([], dtype=np.float64)
        sqi_arr_breaths = np.array([], dtype=np.float64)
        rvt_arr = np.array([], dtype=np.float64)
        context_arr = np.array([], dtype=object)

    _progress("computing respiratory intervals", 0.96)
    (
        breath_intervals,
        breath_rate,
        annotations,
        invalid_crossing_intervals,
    ) = _resp_intervals_rate_annotations(
        peak_indices,
        peak_times,
        config,
        nan_mask,
        fs,
    )

    params = _resp_base_params(
        config, fs, signal.n_samples,
        method="respbelt_primary",
        detection_source="respbelt_primary",
    )
    metadata = getattr(rb_result, "metadata", None) or {}
    params.update(
        filter_source="respbelt_butterworth",
        bandpass_hz=[rb_cfg.filter_low_hz, rb_cfg.filter_high_hz],
        bandpass_order=rb_cfg.filter_order,
        detection_method=rb_cfg.detection_method,
        amplitude_method=rb_cfg.amplitude_method,
        sigh_detection_enabled=rb_cfg.sigh_detection_enabled,
        use_separate_depth_signal=metadata.get("used_separate_depth_signal", False),
        n_secondary_peaks_removed=metadata.get("n_secondary_peaks_removed", 0),
        n_flat_peaks_removed=metadata.get("n_flat_peaks_removed", 0),
    )
    if rb_cfg.detection_method == "peaks_troughs":
        params.update(peak_prominence_fraction=rb_cfg.peak_prominence_fraction,
                      use_iqr_prominence=True)
    if rb_cfg.sigh_detection_enabled:
        params.update(sigh_multiplier=rb_cfg.sigh_multiplier,
                      sigh_baseline_breaths=rb_cfg.sigh_baseline_breaths,
                      sigh_baseline_mode=rb_cfg.sigh_baseline_mode,
                      sigh_min_quality=rb_cfg.sigh_min_quality)
    if params["use_separate_depth_signal"]:
        params.update(depth_filter_low_hz=rb_cfg.depth_filter_low_hz,
                      depth_filter_high_hz=rb_cfg.depth_filter_high_hz,
                      depth_hampel_enabled=rb_cfg.depth_hampel_enabled)
    params["respbelt_belt_kind"] = config.belt_kind
    params["respbelt_mode"] = config.analysis_mode
    params["respbelt_window_sec"] = config.respbelt_window_sec
    params["respbelt_step_sec"] = config.respbelt_step_sec
    params["respbelt_warnings"] = list(rb_result.warnings or [])
    # RVT formula provenance — honest simplified-Birn-2006 disclosure.
    params["rvt_method"] = (
        "amp_over_cycle_birn2006_simplified" if config.compute_rvt else "disabled"
    )
    params["sigh_interpretation"] = "relative_excursion_not_tidal_volume"
    params["respbelt_analysis_fs"] = metadata.get("analysis_fs")
    params["respbelt_was_resampled"] = metadata.get("was_resampled")
    params["respbelt_peak_refinement"] = "native_local_max_within_cycle"
    params["n_intervals_crossing_invalid_samples"] = int(
        np.sum(invalid_crossing_intervals)
    )
    params.update(_raw_validity_provenance(signal, nan_mask))
    params.update(_raw_parent_lineage(signal))

    result = RespiratoryResult(
        signal_id=signal.signal_id,
        breath_peak_indices=peak_indices,
        breath_peak_times_sec=peak_times,
        breath_intervals_sec=breath_intervals,
        breath_rate_bpm=breath_rate,
        breath_annotations=annotations,
        quality_report=quality_report,
        processing_params=params,
        breath_amplitudes=amplitudes,
    )
    # Stash the refined+deduped sigh arrays on the result BEFORE
    # _attach_respbelt_window_outputs runs so the attach helper knows
    # not to overwrite with the unfiltered rb_result.breath_records
    # arrays. Only populate when the sigh-candidate rule produced data.
    if config.sigh_detection_enabled and is_sigh_arr.size > 0:
        result.is_sigh = is_sigh_arr
        result.sigh_amplitude_ratios = sigh_ratio_arr
    # Extended per-breath detail (Batch T) -- always attached when
    # respbelt ran; populates CSV columns reviewers need to reproduce
    # sigh amplitudes and validate the SQI gate.
    if insp_onset_arr.size > 0:
        result.breath_insp_onset_sec = _relative_times_to_absolute(signal, insp_onset_arr)
        result.breath_trough_sec = _relative_times_to_absolute(signal, trough_arr)
        result.breath_sqi = sqi_arr_breaths
        if config.compute_rvt:
            result.breath_rvt = rvt_arr
        result.breath_context_label = context_arr
    _progress("attaching respiratory window outputs", 0.98)
    _attach_respbelt_window_outputs(result, rb_result, signal)

    logger.info(
        "respbelt primary analysis for '%s': fused_rr=%.1f bpm, "
        "depth=%.3f, sqi=%.3f, %d windows, %d breaths",
        result.signal_id,
        rb_result.summary_rr_bpm,
        rb_result.summary_depth_rel_median,
        rb_result.summary_mean_sqi,
        len(rb_result.window_records) if rb_result.window_records else 0,
        rb_result.total_breaths,
    )
    _progress("respiratory detection complete", 1.0)
    return result


def _make_respbelt_config(config: RespiratoryProcessingConfig):
    """Build a RespBeltConfig from the Tier 1 respiratory config.

    Key contract: respbelt's belt/mode presets (MODE_PRESETS in
    respbelt.config) set mode-specific software values for
    ``filter_low_hz``, ``filter_high_hz``, ``peak_prominence_fraction``,
    ``detection_method``, ``fusion_policy``, and ``amplitude_method``
    per analysis_mode (SPEECH uses slope_onsets + XCORR_PREFERRED;
    SLEEP narrows the band; etc.).  Historically we threaded the Tier
    1 defaults (0.05-1.0 Hz, 0.2 prominence, peaks_troughs) into the
    overrides dict unconditionally, which -- because user overrides
    beat belt/mode presets inside make_config -- silently clobbered the
    presets.  Selecting SPEECH or AMBULATORY mode produced the general
    pipeline with a label, not the advertised flow.

    The fix: for each preset-sensitive field, only forward the Tier 1
    value when the user actually customised it (i.e. it differs from
    the dataclass default).  The sentinel comparison is against a
    pristine RespiratoryProcessingConfig() so users who pass custom
    bandpass / prominence / detection_method still get what they set.
    """
    from respbelt.config import make_config as rb_make_config

    # Sentinel: the dataclass defaults.  Used to decide whether the
    # caller customised a preset-sensitive field.
    _defaults = RespiratoryProcessingConfig()

    rb_overrides: dict[str, Any] = {
        "filter_order": config.bandpass_order,
        "min_breath_duration_sec": config.min_breath_interval_sec,
        "max_breath_duration_sec": config.max_breath_interval_sec,
        "window_sec": config.respbelt_window_sec,
        "step_sec": config.respbelt_step_sec,
        "compute_rvt": config.compute_rvt,
        "return_breath_table": True,
        "return_window_table": True,
        "return_diagnostics": False,
        "generate_plots": False,
        # Heuristic sigh-candidate rule (see respbelt/sigh.py). Always
        # forwarded so exported candidate labels reflect the exact user
        # configuration rather than a mode preset.
        "sigh_detection_enabled": bool(config.sigh_detection_enabled),
        "sigh_multiplier": float(config.sigh_multiplier),
        "sigh_baseline_breaths": int(config.sigh_baseline_breaths),
        "sigh_baseline_mode": config.sigh_baseline_mode,
        "sigh_min_quality": float(config.sigh_min_quality),
        "sigh_separate_context_baselines": bool(
            config.sigh_separate_context_baselines
        ),
        # Depth-signal path.  Always forwarded -- opt-in feature, no
        # mode preset for it.
        "use_separate_depth_signal": bool(config.use_separate_depth_signal),
        "depth_filter_low_hz": float(config.depth_filter_low_hz),
        "depth_filter_high_hz": float(config.depth_filter_high_hz),
        "depth_hampel_enabled": bool(config.depth_hampel_enabled),
        # Hampel (bandwidth-band) parameters -- previously unforwarded
        # so respbelt's internal default (5 samples, hardcoded) ran
        # regardless of user settings.  The fs-invariant seconds-based
        # override (hampel_window_sec) was added to RespBeltConfig for
        # this purpose; preprocess_signal converts to samples using the
        # post-resample analysis_fs at runtime.
        "hampel_enabled": bool(config.hampel_enabled),
        "hampel_window_sec": float(config.hampel_window_sec),
        "hampel_threshold": float(config.hampel_threshold),
        # Batch RR: forward phase_angle_method so Konno-Mead is
        # reachable from the Tier 1 config surface (only takes effect
        # on dual-RIP runs which currently aren't invoked by run_tier1;
        # forwarding prepares for when that path lands).
        "phase_angle_method": config.phase_angle_method,
    }

    # Preset-sensitive fields -- forward only when user customised.
    for key, user_val, default_val in (
        ("filter_low_hz", config.bandpass_low_hz, _defaults.bandpass_low_hz),
        ("filter_high_hz", config.bandpass_high_hz, _defaults.bandpass_high_hz),
        (
            "peak_prominence_fraction",
            config.peak_prominence_fraction,
            _defaults.peak_prominence_fraction,
        ),
        ("detection_method", config.detection_method, _defaults.detection_method),
        ("amplitude_method", config.amplitude_method, _defaults.amplitude_method),
    ):
        if user_val != default_val:
            rb_overrides[key] = user_val

    rb_cfg = rb_make_config(
        belt_kind=config.belt_kind,
        mode=config.analysis_mode,
        overrides=rb_overrides,
    )
    # Wire the global diagnostic recorder into the respbelt config so
    # the processor can emit structured events at decision branches
    # (detection-method chosen, flatline suspected, SQI gate, sigh
    # counts, calibration result).  Before this hook respbelt was a
    # complete ODS blind spot -- self_improve saw nothing happening
    # inside it.  See respbelt.processor._emit_diag.
    rb_cfg.diag_emit = diag.event
    return rb_cfg


def _build_native_respbelt_reference(
    raw_signal: np.ndarray,
    fs: float,
    config: RespiratoryProcessingConfig,
) -> np.ndarray:
    """Build a native-rate filtered reference for respbelt peak-time refinement.

    Previously this called ``respbelt.preprocessing.preprocess_signal`` a
    second time (the full preprocessing chain had already run inside
    ``RespiratoryBeltProcessor.process()``), which was redundant and slow on
    long recordings.  It is replaced by a fast scipy bandpass — the only thing
    needed here is a clean filtered signal at native sampling rate so that
    ``_refine_respbelt_peak_locations`` can find the local maximum nearest to
    each respbelt-detected breath time.
    """
    reference = np.asarray(raw_signal, dtype=np.float64).copy()
    if reference.size == 0:
        return reference

    # Fill NaN/Inf before filtering
    bad = ~np.isfinite(reference)
    if np.all(bad):
        return np.zeros_like(reference)
    if np.any(bad):
        good_idx = np.flatnonzero(~bad)
        bad_idx = np.flatnonzero(bad)
        reference[bad_idx] = np.interp(bad_idx, good_idx, reference[good_idx])

    # Fast scipy bandpass — same cutoffs as the respbelt config
    nyq = fs / 2.0
    low = config.bandpass_low_hz / nyq
    high = min(config.bandpass_high_hz, nyq * 0.95) / nyq
    if 0 < low < high < 1.0:
        try:
            sos = sp_signal.butter(
                config.bandpass_order, [low, high], btype="band", output="sos",
            )
            reference = sp_signal.sosfiltfilt(sos, reference)
        except (ValueError, np.linalg.LinAlgError) as exc:
            # Specific numerical filter-design failures fall back to the
            # unfiltered reference; anything else is a real bug and must
            # surface.
            logger.warning(
                "Native respbelt reference bandpass failed (%s); using "
                "unfiltered reference for peak-refinement.", exc,
            )
            diag.event("tier1.resp.native_reference_filter_failed", {
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="warn")
    return reference


def _attach_respbelt_window_outputs(
    result: RespiratoryResult,
    rb_result: Any,
    source_signal: RawSignalSeries | None = None,
) -> None:
    """Attach windowed respbelt outputs and summary fields to a result."""
    if rb_result.window_records:
        rel_window_times = np.array(
            [
                (w.time_start_sec + w.time_end_sec) / 2
                for w in rb_result.window_records
            ],
            dtype=np.float64,
        )
        result.window_times_sec = (
            _relative_times_to_absolute(source_signal, rel_window_times)
            if source_signal is not None
            else rel_window_times
        )
        result.window_rr_fused_bpm = np.array(
            [w.rr_fused_bpm for w in rb_result.window_records],
            dtype=np.float64,
        )
        result.window_depth_rel = np.array(
            [w.depth_rel for w in rb_result.window_records],
            dtype=np.float64,
        )
        result.window_rvt = np.array(
            [w.rvt for w in rb_result.window_records],
            dtype=np.float64,
        )
        result.window_sqi = np.array(
            [w.sqi for w in rb_result.window_records],
            dtype=np.float64,
        )
        result.window_confidence = np.array(
            [w.confidence for w in rb_result.window_records],
            dtype=np.float64,
        )
        # Per-window heuristic sigh-candidate counts (populated by
        # respbelt.sigh; 0 when
        # sigh_detection_enabled is False).
        result.window_n_sighs = np.array(
            [getattr(w, "n_sighs", 0) for w in rb_result.window_records],
            dtype=np.int64,
        )

    # Per-breath heuristic sigh-candidate flags + amplitude ratios. The caller
    # (_detect_respiratory_with_respbelt) may have already attached
    # refined+deduped arrays that align with the post-refinement
    # breath_peak_indices.  Only fall back to the raw rb_result arrays
    # when the caller did NOT pre-populate -- this preserves correct
    # alignment with refined peak indices and prevents a length
    # mismatch in tier1_bridge that would silently drop sigh signals
    # from export.
    already_populated = (
        getattr(result, "is_sigh", None) is not None
        and len(result.is_sigh) > 0
    )
    if (
        not already_populated
        and getattr(rb_result, "breath_records", None)
    ):
        result.is_sigh = np.array(
            [bool(getattr(b, "is_sigh", False)) for b in rb_result.breath_records],
            dtype=bool,
        )
        result.sigh_amplitude_ratios = np.array(
            [float(getattr(b, "sigh_amplitude_ratio", float("nan")))
             for b in rb_result.breath_records],
            dtype=np.float64,
        )

    result.respbelt_summary_rr_bpm = rb_result.summary_rr_bpm
    result.respbelt_summary_depth_rel = rb_result.summary_depth_rel_median
    result.respbelt_summary_sqi = rb_result.summary_mean_sqi
    result.respbelt_summary_n_sighs = int(getattr(rb_result, "n_sighs", 0))
    result.respbelt_summary_sigh_rate_per_min = float(
        getattr(rb_result, "sigh_rate_per_min", float("nan"))
    )


def _refine_respbelt_peak_locations(
    signal: RawSignalSeries,
    records: list[Any],
    fs: float,
    native_reference: np.ndarray,
    config: RespiratoryProcessingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine respbelt peaks to native-rate local maxima within each breath."""
    if not records:
        return np.array([], dtype=int), np.array([], dtype=np.float64)

    native_reference = np.asarray(native_reference, dtype=np.float64).reshape(-1)
    n_samples = min(signal.n_samples, len(native_reference))
    if n_samples <= 0:
        return np.array([], dtype=int), np.array([], dtype=np.float64)
    native_reference = native_reference[:n_samples]
    time_axis = signal.get_time_sec(0, signal.n_samples)[:n_samples]
    fallback_half_window = max(1, int(round(config.min_breath_interval_sec * fs * 0.5)))

    peak_indices: list[int] = []
    peak_times: list[float] = []
    total_shift_samples = 0
    shifted_count = 0

    for record in records:
        guess_idx_arr = _relative_times_to_indices(
            signal,
            np.array([float(record.peak_sec)], dtype=np.float64),
            fs,
        )
        if guess_idx_arr.size == 0:
            continue
        guess_idx = int(np.clip(guess_idx_arr[0], 0, n_samples - 1))

        left_sec = float(getattr(record, "insp_onset_sec", np.nan))
        right_sec = float(getattr(record, "trough_sec", np.nan))
        if np.isfinite(left_sec):
            left_idx = int(
                np.clip(
                    _relative_times_to_indices(
                        signal,
                        np.array([left_sec], dtype=np.float64),
                        fs,
                    )[0],
                    0,
                    n_samples - 1,
                ),
            )
        else:
            left_idx = max(0, guess_idx - fallback_half_window)

        if np.isfinite(right_sec) and right_sec > float(record.peak_sec):
            right_idx = int(
                np.clip(
                    _relative_times_to_indices(
                        signal,
                        np.array([right_sec], dtype=np.float64),
                        fs,
                    )[0],
                    0,
                    n_samples - 1,
                ),
            )
        else:
            right_idx = min(n_samples - 1, guess_idx + fallback_half_window)

        lo = min(left_idx, guess_idx)
        hi = max(right_idx, guess_idx)
        lo = max(lo, guess_idx - fallback_half_window)
        hi = min(hi, guess_idx + fallback_half_window)
        if hi <= lo:
            refined_idx = guess_idx
        else:
            refined_idx = int(
                _refine_peaks_to_local_maxima(
                    native_reference,
                    np.array([guess_idx], dtype=int),
                    half_window_samples=fallback_half_window,
                    left_bounds=np.array([lo], dtype=int),
                    right_bounds=np.array([hi], dtype=int),
                )[0],
            )

        peak_indices.append(refined_idx)
        peak_times.append(float(time_axis[refined_idx]))
        shift = abs(refined_idx - guess_idx)
        if shift > 0:
            shifted_count += 1
            total_shift_samples += shift

    if shifted_count > 0:
        logger.debug(
            "Refined %d/%d respbelt breath peaks to native local maxima "
            "(mean shift %.1f samples).",
            shifted_count,
            len(peak_indices),
            total_shift_samples / shifted_count,
        )

    return (
        np.asarray(peak_indices, dtype=int),
        np.asarray(peak_times, dtype=np.float64),
    )


def _relative_times_to_indices_and_absolute(
    signal: RawSignalSeries,
    rel_times: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray]:
    rel_times = np.asarray(rel_times, dtype=np.float64)
    if rel_times.size == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float64)

    if signal.x_time_sec is not None:
        full_time = signal.get_time_sec(0, signal.n_samples)
        if full_time.size == 0:
            return np.array([], dtype=int), np.array([], dtype=np.float64)
        rel_axis = full_time - full_time[0]
        idx_hi = np.searchsorted(rel_axis, rel_times, side="left")
        idx_hi = np.clip(idx_hi, 0, signal.n_samples - 1)
        idx_lo = np.clip(idx_hi - 1, 0, signal.n_samples - 1)
        choose_hi = (
            np.abs(rel_axis[idx_hi] - rel_times)
            <= np.abs(rel_axis[idx_lo] - rel_times)
        )
        indices = np.where(choose_hi, idx_hi, idx_lo).astype(int)
        return indices, full_time[indices].astype(np.float64, copy=False)

    indices = np.rint(rel_times * fs).astype(int)
    indices = np.clip(indices, 0, signal.n_samples - 1)
    return indices, indices.astype(np.float64) / fs


def _relative_times_to_absolute(
    signal: RawSignalSeries | None,
    rel_times: np.ndarray,
) -> np.ndarray:
    rel_times = np.asarray(rel_times, dtype=np.float64)
    if signal is None or signal.x_time_sec is None or signal.n_samples == 0:
        return rel_times
    full_time = signal.get_time_sec(0, signal.n_samples)
    if full_time.size == 0:
        return rel_times
    rel_axis = full_time - full_time[0]
    return np.interp(
        rel_times,
        rel_axis,
        full_time,
        left=float(full_time[0]),
        right=float(full_time[-1]),
    )


def _relative_times_to_indices(
    signal: RawSignalSeries,
    rel_times: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Map seconds-from-start to sample indices on a signal."""
    rel_times = np.asarray(rel_times, dtype=np.float64)
    if rel_times.size == 0:
        return np.array([], dtype=int)
    if signal.n_samples <= 0:
        return np.array([], dtype=int)

    if signal.x_time_sec is not None:
        full_time = signal.get_time_sec(0, signal.n_samples)
        if full_time.size == 0:
            return np.array([], dtype=int)
        rel_axis = full_time - full_time[0]
        idx_hi = np.searchsorted(rel_axis, rel_times, side="left")
        idx_hi = np.clip(idx_hi, 0, signal.n_samples - 1)
        idx_lo = np.clip(idx_hi - 1, 0, signal.n_samples - 1)
        choose_hi = (
            np.abs(rel_axis[idx_hi] - rel_times)
            <= np.abs(rel_axis[idx_lo] - rel_times)
        )
        return np.where(choose_hi, idx_hi, idx_lo).astype(int)

    indices = np.rint(rel_times * fs).astype(int)
    return np.clip(indices, 0, signal.n_samples - 1)


def _resp_intervals_rate_annotations(
    peaks: np.ndarray,
    peak_times: np.ndarray,
    config: RespiratoryProcessingConfig,
    nan_mask: np.ndarray,
    fs: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    peak_times = np.asarray(peak_times, dtype=np.float64)
    breath_intervals = np.diff(peak_times)
    breath_rate = _rate_from_positive_intervals(breath_intervals, numerator=60.0)

    annotations = np.full(len(peaks), "N", dtype="U1")
    if len(breath_intervals) > 0:
        too_long = breath_intervals > config.max_breath_interval_sec
        annotations[1:][too_long] = "L"

        local_window = min(ECTOPIC_ROLLING_WINDOW, len(breath_intervals))
        if local_window >= 3:
            import pandas as pd

            bi_series = pd.Series(breath_intervals)
            local_med = bi_series.rolling(
                window=local_window,
                center=True,
                min_periods=ECTOPIC_MIN_PERIODS,
            ).median().to_numpy()
            deviation = np.abs(breath_intervals - local_med) / np.where(
                local_med > 0,
                local_med,
                1.0,
            )
            suspect_mask = deviation > RESP_SUSPECT_THRESHOLD
            not_long = annotations[1:] != "L"
            annotations[1:][suspect_mask & not_long] = "S"

    if nan_mask.any() and len(peaks) > 0:
        nan_adjacent = _peaks_near_nan(
            peaks, nan_mask, margin=max(1, int(0.5 * fs)),
        )
        annotations[nan_adjacent] = "A"

    annotations, invalid_crossing_intervals = _mark_invalid_interval_boundaries(
        annotations,
        peaks,
        nan_mask,
    )
    valid_interval = interval_valid_mask(annotations)
    if valid_interval.size == breath_rate.size:
        breath_rate = np.where(valid_interval, breath_rate, np.nan)

    return (
        breath_intervals,
        breath_rate,
        annotations,
        invalid_crossing_intervals,
    )


def _peaks_near_nan(
    peaks: np.ndarray,
    nan_mask: np.ndarray,
    margin: int,
) -> np.ndarray:
    """Return boolean mask of peaks within *margin* samples of a NaN region."""
    result = np.zeros(len(peaks), dtype=bool)
    for i, p in enumerate(peaks):
        lo = max(0, p - margin)
        hi = min(len(nan_mask), p + margin + 1)
        if np.any(nan_mask[lo:hi]):
            result[i] = True
    return result


def _empty_resp_result(
    signal: RawSignalSeries,
    quality_report: SignalQualityReport,
    config: RespiratoryProcessingConfig,
    fs: float,
    *,
    reason: str | None = None,
    fallback_chain: list[str] | None = None,
    respbelt_primary_error: str | None = None,
    respbelt_skipped_reason: str | None = None,
    neurokit2_fallback_reason: str | None = None,
) -> RespiratoryResult:
    params = _resp_base_params(
        config, fs, signal.n_samples,
        method="empty_result",
        detection_source="empty_result",
    )
    params["fallback_chain"] = list(fallback_chain) if fallback_chain else []
    if reason is not None:
        params["empty_reason"] = reason
    if respbelt_primary_error is not None:
        params["respbelt_enrichment_error"] = respbelt_primary_error
    if respbelt_skipped_reason is not None:
        params["respbelt_skipped_reason"] = respbelt_skipped_reason
    if neurokit2_fallback_reason is not None:
        params["neurokit2_fallback_reason"] = neurokit2_fallback_reason
    params.update(_raw_validity_provenance(signal))
    params.update(_raw_parent_lineage(signal))
    return RespiratoryResult(
        signal_id=signal.signal_id,
        breath_peak_indices=np.array([], dtype=int),
        breath_peak_times_sec=np.array([], dtype=np.float64),
        breath_intervals_sec=np.array([], dtype=np.float64),
        breath_rate_bpm=np.array([], dtype=np.float64),
        breath_annotations=np.array([], dtype="U1"),
        quality_report=quality_report,
        processing_params=params,
    )


# ------------------------------------------------------------------
# PPG peak detection
# ------------------------------------------------------------------

def detect_ppg_peaks(
    signal: RawSignalSeries,
    config: PPGProcessingConfig,
    quality_config: SignalQualityConfig,
    *,
    quality_report: SignalQualityReport | None = None,
) -> PPGDetectionResult:
    """Detect systolic pulse peaks in a raw PPG waveform.

    Processing:
    1. Signal quality assessment (if not provided)
    2. Polarity detection (auto-invert if signal is inverted)
    3. Cleaning + systolic peak detection — routed by ``config.cleaning_method``:

       - ``"neurokit2_elgendi"`` (software default): ``nk.ppg_clean`` + ``nk.ppg_findpeaks``
         (Elgendi et al. 2013; Makowski et al. 2021).
       - ``"scipy_legacy"`` (alternative): custom scipy bandpass + two-stage
         ``find_peaks`` with dicrotic notch rejection.

    4. Physiologic PPI enforcement and refinement to raw-signal maxima
    5. PPI / HR computation
    6. Beat annotation (N/E/A mirroring ECG convention)

    .. note:: PPG pulse timing is not assumed interchangeable with ECG R-R
       timing.  The direction and magnitude of agreement error depend on the
    sensor, site, motion, detector, population, and measurement protocol.
    """
    _verify_raw_ingest(signal, stage="tier1_ppg")
    fs = signal.sampling_rate_hz

    _require_uniform_raw_signal(signal, context="PPG peak detection")

    if quality_report is None:
        quality_report = assess_signal_quality(signal, quality_config, signal_type="ppg")

    if fs < 16:
        logger.warning(
            "PPG channel '%s' has fs=%.1f Hz, below Nyquist minimum "
            "for reliable bandpass. Results may be unreliable.",
            signal.signal_id, fs,
        )

    raw_input = signal.get_chunk(0, signal.n_samples)
    ppg_reference, nan_mask = _mask_invalid_raw_values(signal, raw_input)
    ppg_raw = ppg_reference.copy()

    finite_frac = np.sum(~nan_mask) / max(1, len(ppg_raw))
    if finite_frac < 0.10:
        logger.warning(
            "PPG channel '%s' has only %.1f%% usable samples; skipping.",
            signal.signal_id, finite_frac * 100,
        )
        return _empty_ppg_result(
            signal, quality_report, config, fs,
            reason="insufficient_finite_data",
        )

    if nan_mask.any():
        nan_frac = float(np.sum(nan_mask)) / len(nan_mask)
        ppg_raw[nan_mask] = 0.0
        if nan_frac > 0.05:
            logger.warning(
                "PPG channel '%s' has %.1f%% invalid samples replaced with zero.",
                signal.signal_id, nan_frac * 100,
            )

    # Polarity detection: compare peak count in original vs inverted.
    # Some PPG sensors output inverted signals (troughs instead of peaks).
    inverted = False
    finite_raw = ppg_raw[np.isfinite(ppg_raw)]
    if len(finite_raw) > 100:
        n_pos_peaks, _ = sp_signal.find_peaks(finite_raw, distance=max(1, int(0.3 * fs)))
        n_neg_peaks, _ = sp_signal.find_peaks(-finite_raw, distance=max(1, int(0.3 * fs)))
        if len(n_neg_peaks) > len(n_pos_peaks) * PPG_POLARITY_FACTOR:
            ppg_raw = -ppg_raw
            inverted = True
            logger.info(
                "PPG channel '%s' appears inverted; auto-corrected.",
                signal.signal_id,
            )

    if inverted:
        ppg_reference = -ppg_reference

    # Route to the appropriate cleaning + peak-detection path.
    if config.cleaning_method == "neurokit2_elgendi":
        return _detect_ppg_peaks_neurokit2(
            signal, ppg_raw, nan_mask, ppg_reference, config, quality_report, fs,
            inverted=inverted,
        )

    # scipy_legacy path
    return _detect_ppg_peaks_scipy_legacy(
        signal, ppg_raw, nan_mask, ppg_reference, config, quality_report, fs,
        inverted=inverted,
    )


def _detect_ppg_peaks_neurokit2(
    signal: RawSignalSeries,
    ppg_raw: np.ndarray,
    nan_mask: np.ndarray,
    ppg_reference: np.ndarray,
    config: PPGProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    inverted: bool = False,
) -> PPGDetectionResult:
    """Software-default PPG path: NeuroKit2 Elgendi 2013.

    Uses ``nk.ppg_clean(method='elgendi')`` for cleaning and
    ``nk.ppg_findpeaks`` for systolic peak detection.  Dicrotic notch
    rejection is handled internally by the Elgendi detector.  Physiologic
    PPI filtering and N/E/A annotation are applied as custom post-steps.

    References: Elgendi et al. 2013; Makowski et al. 2021
    (*Frontiers in Neuroinformatics*).
    """
    import neurokit2 as nk

    try:
        cleaned = nk.ppg_clean(ppg_raw, sampling_rate=int(round(fs)), method="elgendi")
    except Exception as exc:
        # Substituting scipy_legacy here would publish PPI/HR_PPG from the
        # experimental two-stage find_peaks path while the provenance,
        # framework id, and methods paragraph all still claim Elgendi 2013.
        # Same policy as the ECG path: fail loudly instead.
        error_msg = (
            f"nk.ppg_clean failed for '{signal.signal_id}' ({exc}); "
            "PPG processing was blocked because the configured NeuroKit2 "
            "cleaning path could not run. Select the scipy_legacy PPG "
            "method or resample this recording; Physiogazing will not "
            "substitute a different cleaning algorithm silently."
        )
        logger.error(error_msg)
        diag.event("tier1.ppg.nk_clean_failed", {
            "signal_id": signal.signal_id,
            "sampling_rate_hz": float(fs),
            "exc_type": type(exc).__name__,
            "error": str(exc),
        }, level="error")
        raise RuntimeError(error_msg) from exc

    # At phone rates a systolic wave can span just four samples. The
    # maximum at the edge of such a window is invisible to a local-extrema
    # search. Interpolate only the cleaned detector input. All timestamps,
    # invalid-sample checks and final localization stay on the native grid.
    factor = 1
    search = cleaned
    repeatability = None
    if fs < 50 and len(cleaned) > 1:
        # A denser grid can also sharpen motion transients. On marginal
        # input require repeated structure within the configured pulse
        # period range. Repetition alone does not establish accuracy.
        first = max(1, int(np.ceil(config.min_peak_distance_sec * fs)))
        last = min(len(cleaned) // 2, int(config.max_peak_distance_sec * fs))
        if quality_report.overall_quality != "good" and last >= first:
            centered = cleaned - np.mean(cleaned)
            corr = sp_signal.correlate(centered, centered, mode="full")[len(cleaned) - 1:]
            if corr[0] > 0:
                repeatability = float(np.max(corr[first:last + 1]) / corr[0])
        if quality_report.overall_quality == "good" or (repeatability is not None and repeatability >= 0.5):
            factor = int(np.ceil(100.0 / fs))
            search = np.interp(
                np.arange((len(cleaned) - 1) * factor + 1) / factor,
                np.arange(len(cleaned)), cleaned,
            )
    try:
        peaks_info = nk.ppg_findpeaks(search, sampling_rate=int(round(fs * factor)))
        peaks = np.asarray(peaks_info.get("PPG_Peaks", []), dtype=int)
        if factor > 1:
            peaks = np.rint(peaks / factor).astype(int)
            peaks = np.unique(peaks[(peaks >= 0) & (peaks < len(ppg_raw))])
    except Exception as exc:
        error_msg = (
            f"nk.ppg_findpeaks failed for '{signal.signal_id}' ({exc}); "
            "PPG processing was blocked because the configured NeuroKit2 "
            "peak detector could not run. Select the scipy_legacy PPG "
            "method or fix this recording; Physiogazing will not substitute a "
            "different peak detector silently."
        )
        logger.error(error_msg)
        diag.event("tier1.ppg.nk_findpeaks_failed", {
            "signal_id": signal.signal_id,
            "sampling_rate_hz": float(fs),
            "exc_type": type(exc).__name__,
            "error": str(exc),
        }, level="error")
        raise RuntimeError(error_msg) from exc

    # Filter peaks inside NaN regions
    if nan_mask.any() and len(peaks) > 0:
        peaks = peaks[peaks < len(nan_mask)]
        peaks = peaks[~nan_mask[peaks]]
    if len(peaks) > 1 and not np.all(np.diff(peaks) > 0):
        peaks = np.sort(peaks)

    # Enforce physiologic PPI bounds (Elgendi detector may produce peaks
    # outside the user-specified physiologic range).
    min_distance = max(1, int(round(config.min_peak_distance_sec * fs)))
    if len(peaks) > 1:
        keep = np.ones(len(peaks), dtype=bool)
        last_kept = 0
        for i in range(1, len(peaks)):
            if peaks[i] - peaks[last_kept] < min_distance:
                if cleaned[peaks[i]] > cleaned[peaks[last_kept]]:
                    keep[last_kept] = False
                    last_kept = i
                else:
                    keep[i] = False
            else:
                last_kept = i
        peaks = peaks[keep]

    # Refine to local raw-signal maximum
    if len(peaks) > 0:
        refinement_window = max(1, min(int(round(0.12 * fs)), max(1, min_distance // 2)))
        peaks = _refine_peaks_to_local_maxima(
            ppg_reference, peaks, half_window_samples=refinement_window,
        )
        peaks = np.unique(peaks.astype(int))

    if len(peaks) == 0:
        logger.warning("No pulse peaks detected in '%s' (NeuroKit2 path).", signal.signal_id)
        result = _empty_ppg_result(
            signal, quality_report, config, fs,
            reason="no_peaks_found",
        )
    else:
        result = _build_ppg_result(
            signal, peaks, config, quality_report, fs,
            method="neurokit2_elgendi", nan_mask=nan_mask, inverted=inverted,
        )
    result.processing_params.update(
        filter_source="neurokit2.ppg_clean(elgendi)",
        neurokit2_version=getattr(nk, "__version__", "unknown"),
        cleaning_sampling_rate_hz=int(round(fs)),
        peak_search_hz=int(round(fs * factor)),
        peak_search_upsampling=factor,
        peak_search_repeatability=repeatability,
        peak_search_interpolation="linear" if factor > 1 else "none",
    )
    return result


def _detect_ppg_peaks_scipy_legacy(
    signal: RawSignalSeries,
    ppg_raw: np.ndarray,
    nan_mask: np.ndarray,
    ppg_reference: np.ndarray,
    config: PPGProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    inverted: bool = False,
) -> PPGDetectionResult:
    """Experimental legacy PPG path: custom scipy bandpass + two-stage find_peaks.

    Preserved for comparison.  Activated by setting
    ``config.cleaning_method = "scipy_legacy"``.

    LIMITATION: No explicit motion artifact detection for PPG. High-frequency
    noise is partially suppressed by the bandpass filter, but accelerometer-
    correlated artifacts are not rejected.
    """
    # Bandpass filter (SOS form for numerical stability)
    nyq = fs / 2.0
    low = config.bandpass_low_hz / nyq
    high = min(config.bandpass_high_hz, nyq * 0.95) / nyq
    _filter_warning: str | None = None
    if 0 < low < high < 1.0:
        try:
            sos = sp_signal.butter(
                config.bandpass_order, [low, high], btype="band", output="sos",
            )
            ppg_filtered = sp_signal.sosfiltfilt(sos, ppg_raw)
        except (ValueError, np.linalg.LinAlgError) as exc:
            ppg_filtered = ppg_raw
            _filter_warning = (
                f"PPG bandpass filter ({config.bandpass_low_hz}–"
                f"{config.bandpass_high_hz} Hz) could not be applied to "
                f"'{signal.signal_id}': {exc}.  "
                f"Detection ran on the unfiltered signal; this changes the "
                f"declared processing path."
            )
            logger.warning(_filter_warning)
            diag.event("tier1.ppg.filter_skipped", {
                "signal_id": signal.signal_id,
                "fs_hz": float(fs),
                "bandpass_low_hz": float(config.bandpass_low_hz),
                "bandpass_high_hz": float(config.bandpass_high_hz),
                "reason": "butter_sosfiltfilt_failed",
            }, level="warn")
    else:
        ppg_filtered = ppg_raw
        _filter_warning = (
            f"PPG bandpass filter ({config.bandpass_low_hz}–"
            f"{config.bandpass_high_hz} Hz) could not be applied to "
            f"'{signal.signal_id}' at fs={fs:.0f} Hz (cutoffs outside valid "
            f"range).  Detection ran on the unfiltered signal."
        )
        logger.warning(_filter_warning)
        diag.event("tier1.ppg.filter_skipped", {
            "signal_id": signal.signal_id,
            "fs_hz": float(fs),
            "bandpass_low_hz": float(config.bandpass_low_hz),
            "bandpass_high_hz": float(config.bandpass_high_hz),
            "reason": "cutoffs_outside_valid_range",
        }, level="warn")

    def _tag_filter_warning(result: PPGDetectionResult) -> PPGDetectionResult:
        if _filter_warning is not None:
            result.processing_params["filter_warning"] = _filter_warning
            result.processing_params["filter_source"] = "unfiltered"
        else:
            result.processing_params.update(
                filter_source="scipy_butterworth",
                bandpass_hz=[config.bandpass_low_hz, min(config.bandpass_high_hz, fs * 0.475)],
                bandpass_order=config.bandpass_order,
            )
        result.processing_params.update(
            peak_prominence_fraction=config.peak_prominence_fraction,
            dicrotic_notch_min_sec=config.dicrotic_notch_min_sec,
        )
        return result

    finite_vals = ppg_filtered[np.isfinite(ppg_filtered)]
    if len(finite_vals) < 3:
        return _tag_filter_warning(_empty_ppg_result(
            signal, quality_report, config, fs,
            reason="insufficient_finite_data_after_filter",
        ))

    val_range = float(np.max(finite_vals) - np.min(finite_vals))
    prominence = val_range * config.peak_prominence_fraction if val_range > 0 else 0

    # Stage 1: find ALL candidate peaks (no distance constraint)
    peaks, _ = sp_signal.find_peaks(
        ppg_filtered,
        prominence=prominence if prominence > 0 else None,
    )

    if nan_mask.any() and len(peaks) > 0:
        peaks = peaks[~nan_mask[peaks]]
    if len(peaks) > 1 and not np.all(np.diff(peaks) > 0):
        peaks = np.sort(peaks)

    # Stage 2: dicrotic notch rejection
    _notch_min_samples = max(1, int(config.dicrotic_notch_min_sec * fs))
    if len(peaks) > 1:
        diffs = np.diff(peaks)
        keep = np.ones(len(peaks), dtype=bool)
        i = 0
        while i < len(diffs):
            if diffs[i] < _notch_min_samples:
                if ppg_filtered[peaks[i]] >= ppg_filtered[peaks[i + 1]]:
                    keep[i + 1] = False
                else:
                    keep[i] = False
            i += 1
        if not np.all(keep):
            n_rejected = int(np.sum(~keep))
            logger.info(
                "PPG '%s': rejected %d dicrotic notch/secondary peaks.",
                signal.signal_id, n_rejected,
            )
            peaks = peaks[keep]

    # Stage 3: enforce physiological minimum distance
    min_distance = max(1, int(round(config.min_peak_distance_sec * fs)))
    if len(peaks) > 1:
        keep2 = np.ones(len(peaks), dtype=bool)
        last_kept = 0
        for i in range(1, len(peaks)):
            if peaks[i] - peaks[last_kept] < min_distance:
                if ppg_filtered[peaks[i]] > ppg_filtered[peaks[last_kept]]:
                    keep2[last_kept] = False
                    last_kept = i
                else:
                    keep2[i] = False
            else:
                last_kept = i
        peaks = peaks[keep2]

    if len(peaks) > 0:
        refinement_window = max(1, min(int(round(0.12 * fs)), max(1, min_distance // 2)))
        peaks = _refine_peaks_to_local_maxima(
            ppg_reference, peaks, half_window_samples=refinement_window,
        )
        peaks = np.unique(peaks.astype(int))

    if len(peaks) == 0:
        logger.warning("No pulse peaks detected in '%s' (scipy legacy).", signal.signal_id)
        return _tag_filter_warning(_empty_ppg_result(
            signal, quality_report, config, fs,
            reason="no_peaks_found",
        ))

    return _tag_filter_warning(_build_ppg_result(
        signal, peaks, config, quality_report, fs,
        method="scipy_legacy", nan_mask=nan_mask, inverted=inverted,
    ))


def _build_ppg_result(
    signal: RawSignalSeries,
    peaks: np.ndarray,
    config: PPGProcessingConfig,
    quality_report: SignalQualityReport,
    fs: float,
    *,
    method: str,
    nan_mask: np.ndarray | None = None,
    inverted: bool = False,
) -> PPGDetectionResult:
    """Shared PPI computation, annotation, and result assembly for both PPG paths."""
    peaks = np.asarray(peaks, dtype=int)
    if nan_mask is not None and len(peaks) > 0:
        in_bounds = (peaks >= 0) & (peaks < len(nan_mask))
        peaks = peaks[in_bounds]
        if len(peaks) > 0:
            peaks = peaks[~nan_mask[peaks]]
    peak_times = signal.get_time_sec(0, signal.n_samples)[peaks]
    ppi_ms = peak_intervals_ms(peak_times, peaks, fs)
    hr_bpm = _rate_from_positive_intervals(ppi_ms, numerator=60000.0)

    min_ppi_ms = config.min_peak_distance_sec * 1000.0
    max_ppi_ms = config.max_peak_distance_sec * 1000.0
    ectopic_threshold = config.ectopic_threshold

    annotations = np.full(len(peaks), "N", dtype="U1")
    if len(ppi_ms) > 0:
        too_short = ppi_ms < min_ppi_ms
        too_long = ppi_ms > max_ppi_ms
        annotations[1:][too_short | too_long] = "A"

        local_window = min(ECTOPIC_ROLLING_WINDOW, len(ppi_ms))
        # Batch KK: parity with the ECG path -- mask out artifact-flagged
        # PPI values from the rolling median so a single spurious-detection
        # PPI doesn't bias neighbours and cause cascading false-ectopic
        # flags.
        artifact_ppi_mask = (annotations[1:] == "A")
        if local_window >= 3:
            import pandas as pd
            ppi_for_median = np.where(artifact_ppi_mask, np.nan, ppi_ms)
            ppi_series = pd.Series(ppi_for_median)
            local_median = ppi_series.rolling(
                window=local_window, center=True, min_periods=ECTOPIC_MIN_PERIODS,
            ).median().to_numpy()
            usable = np.isfinite(local_median) & (local_median > 0)
            deviation = np.full_like(ppi_ms, np.nan, dtype=np.float64)
            deviation[usable] = (
                np.abs(ppi_ms[usable] - local_median[usable])
                / local_median[usable]
            )
            ectopic_mask = np.where(
                usable, deviation > ectopic_threshold, False,
            )

            # Batch KK: PVC compensatory-pause heuristic (parity with ECG).
            # When an ectopic pulse arrives early (short coupling) and is
            # followed by a compensatory pause (long PPI), the IBI-based
            # detector flags BOTH the ectopic and the post-pause normal
            # pulse.  The empirical research (scripts/research_ecg_
            # methods.py mirrored for PPG) showed this caps ectopic
            # precision at exactly 0.500 on isolated-ectopic scenarios.
            # Detect SHORT-then-LONG pairs and clear the LATER flag --
            # the post-pause pulse is normal, just delayed.
            if usable.any():
                signed_dev = np.full_like(ppi_ms, np.nan, dtype=np.float64)
                signed_dev[usable] = (
                    (ppi_ms[usable] - local_median[usable])
                    / local_median[usable]
                )
                cleared = np.zeros_like(ectopic_mask, dtype=bool)
                short_then_long = (
                    (signed_dev[:-1] < -ectopic_threshold)
                    & (signed_dev[1:] > ectopic_threshold)
                    & ectopic_mask[:-1]
                    & ectopic_mask[1:]
                )
                cleared[1:] = short_then_long
                ectopic_mask = ectopic_mask & ~cleared

            not_artifact = annotations[1:] != "A"
            annotations[1:][ectopic_mask & not_artifact] = "E"

    # Flag peaks immediately adjacent to NaN gaps as "A" — these pulses
    # have unreliable PPI intervals (preceding or following interval
    # spans a region of missing data).  Mirrors the resp path convention.
    if nan_mask is not None and nan_mask.any() and len(peaks) > 0:
        nan_adjacent = _peaks_near_nan(peaks, nan_mask, margin=max(1, int(0.25 * fs)))
        annotations[nan_adjacent] = "A"

    invalid_crossing_intervals = np.zeros(max(0, len(peaks) - 1), dtype=bool)
    if nan_mask is not None:
        annotations, invalid_crossing_intervals = (
            _mark_invalid_interval_boundaries(annotations, peaks, nan_mask)
        )

    annotations = mark_interval_restarts(annotations)
    valid_ppi_mask = interval_valid_mask(annotations)
    if valid_ppi_mask.size == hr_bpm.size:
        hr_bpm = np.where(valid_ppi_mask, hr_bpm, np.nan)

    return PPGDetectionResult(
        signal_id=signal.signal_id,
        pulse_peak_indices=peaks,
        pulse_peak_times_sec=peak_times,
        ppi_ms=ppi_ms,
        hr_bpm=hr_bpm,
        beat_annotations=annotations,
        quality_report=quality_report,
        processing_params={
            "cleaning_method": method,
            "cleaning_method_requested": config.cleaning_method,
            "requested_settings": asdict(config),
            "min_peak_distance_sec": config.min_peak_distance_sec,
            "max_peak_distance_sec": config.max_peak_distance_sec,
            "ectopic_threshold": config.ectopic_threshold,
            "sampling_rate_hz": fs,
            "n_samples": signal.n_samples,
            "inverted": inverted,
            **_raw_validity_provenance(signal, nan_mask),
            "n_intervals_crossing_invalid_samples": int(
                np.sum(invalid_crossing_intervals)
            ),
            **_raw_parent_lineage(signal),
        },
    )


def _empty_ppg_result(
    signal: RawSignalSeries,
    quality_report: SignalQualityReport,
    config: PPGProcessingConfig,
    fs: float,
    *,
    reason: str = "empty_result",
) -> PPGDetectionResult:
    return PPGDetectionResult(
        signal_id=signal.signal_id,
        pulse_peak_indices=np.array([], dtype=int),
        pulse_peak_times_sec=np.array([], dtype=np.float64),
        ppi_ms=np.array([], dtype=np.float64),
        hr_bpm=np.array([], dtype=np.float64),
        beat_annotations=np.array([], dtype="U1"),
        quality_report=quality_report,
        processing_params={
            "cleaning_method": "empty_result",
            "cleaning_method_requested": config.cleaning_method,
            "empty_reason": reason,
            "requested_settings": asdict(config),
            "min_peak_distance_sec": config.min_peak_distance_sec,
            "max_peak_distance_sec": config.max_peak_distance_sec,
            "sampling_rate_hz": fs,
            "n_samples": signal.n_samples,
            **_raw_validity_provenance(signal),
            **_raw_parent_lineage(signal),
        },
    )


# ------------------------------------------------------------------
# Generic raw epoch features
# ------------------------------------------------------------------

def compute_generic_epoch_features(
    signal: RawSignalSeries,
    config: GenericRawConfig,
    source_label: str = "generic",
) -> EpochFeatureResult:
    """Compute epoch-level features from an arbitrary single-axis raw waveform.

    Produces per-epoch RMS (and mean/std in processing_params).  This is
    the catch-all for raw signals that don't match ECG, accel, gyro, resp,
    or PPG categories.
    """
    _verify_raw_ingest(signal, stage="tier1_generic")
    _require_uniform_raw_signal(signal, context="Generic epoch processing")
    fs = signal.sampling_rate_hz
    n = signal.n_samples

    epoch_samples = max(1, int(round(config.epoch_duration_sec * fs)))
    overlap_samples = max(0, int(round(config.epoch_overlap_sec * fs)))
    epochs = list(iter_chunks(n, epoch_samples, overlap_samples))
    n_epochs = len(epochs)

    epoch_center = np.empty(n_epochs, dtype=np.float64)
    epoch_start = np.empty(n_epochs, dtype=np.float64)
    epoch_stop = np.empty(n_epochs, dtype=np.float64)
    rms_values = np.empty(n_epochs, dtype=np.float64)

    for e_idx, (e_start, e_stop) in enumerate(epochs):
        t = signal.get_time_sec(e_start, e_stop)
        epoch_center[e_idx] = (t[0] + t[-1]) / 2.0 if len(t) > 0 else 0.0
        epoch_start[e_idx] = t[0] if len(t) > 0 else 0.0
        epoch_stop[e_idx] = t[-1] if len(t) > 0 else 0.0

        chunk = np.asarray(
            signal.get_chunk(e_start, e_stop),
            dtype=np.float64,
        )
        usable = np.isfinite(chunk)
        if signal.quality_mask is not None:
            usable &= np.asarray(
                signal.quality_mask[e_start:e_stop],
                dtype=bool,
            )
        finite = chunk[usable]
        if len(finite) == 0:
            rms_values[e_idx] = np.nan
        else:
            rms_values[e_idx] = float(np.sqrt(np.mean(finite ** 2)))

    # Use the signal name as the axis label in rms_per_axis
    axis_label = signal.name.lower().replace(" ", "_")

    return EpochFeatureResult(
        source_label=source_label,
        epoch_center_sec=epoch_center,
        epoch_start_sec=epoch_start,
        epoch_stop_sec=epoch_stop,
        epoch_duration_sec=config.epoch_duration_sec,
        rms_per_axis={axis_label: rms_values},
        vector_magnitude=None,
        activity_counts=None,
        processing_params={
            "epoch_duration_sec": config.epoch_duration_sec,
            "epoch_overlap_sec": config.epoch_overlap_sec,
            "compute_rms": config.compute_rms,
            "unit": signal.unit,
            "derived_from_signal_ids": [signal.signal_id],
            **_raw_validity_provenance(signal),
            **_raw_parent_lineage(signal),
        },
    )
