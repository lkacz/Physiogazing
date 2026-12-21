"""
Respiratory rate and depth estimation from detected breath cycles.

This module computes per-window and per-breath metrics:

- **Time-domain RR** from median inter-peak interval.
- **Frequency-domain RR** from the Welch PSD dominant peak.
- **Autocorrelation RR** from the dominant autocorrelation period.
- **Breath depths** (amplitude, durations, IE ratio, RVT) per cycle.
- **Analytic envelope** via the Hilbert transform.
- **Window estimates** orchestrating all estimators for one window.

All functions return ``np.nan`` when data is insufficient --- the module
never forces a number when confidence is inadequate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import hilbert

from respbelt.config import RespBeltConfig
from respbelt.detectors import detect_frequency_peak, detect_xcorr_period
from respbelt.utils import safe_nanmedian


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BreathDepthResult:
    """Per-breath amplitude, timing, and derived metrics.

    Attributes
    ----------
    amplitudes : np.ndarray
        Peak-to-preceding-trough amplitude for each breath cycle.
    insp_durations_sec : np.ndarray
        Inspiratory duration (trough-to-peak) in seconds.
    exp_durations_sec : np.ndarray
        Expiratory duration (peak-to-next-trough) in seconds.
    cycle_durations_sec : np.ndarray
        Full cycle duration (trough-to-trough) in seconds.
    ie_ratios : np.ndarray
        Inspiratory-to-expiratory duration ratio for each cycle.
    rvt_values : np.ndarray
        Respiratory volume per time (amplitude / cycle_duration).
        All NaN if ``config.compute_rvt`` is False.

        Formula: ``rvt = (peak - preceding_trough) / cycle_duration_sec``.
        This is a SIMPLIFIED variant of Birn et al. 2006
        (NeuroImage 31(4): 1536-1548, doi:10.1016/j.neuroimage.2006.02.048)
        that omits the envelope-smoothing step.  For exact Birn 2006
        compatibility the caller should smooth the per-breath amplitudes
        with a Gaussian window before computing RVT, or use a
        peak-trough envelope rather than instantaneous extrema.  The
        ``rvt_method`` field on the parent result records this choice.
    valid_mask : np.ndarray
        Boolean mask.  True where amplitude > 0 and durations are
        physiologically plausible (positive and finite).
    peak_indices_used : np.ndarray
        Sample indices of the input peaks that produced each amplitude
        entry.  Unpaired peaks (no preceding trough) are absent.  Callers
        that need to align amplitudes with a reference signal MUST use
        this array rather than ``peaks[:len(amplitudes)]`` because the
        latter is off-by-N when any peak was unpaired.
    """

    amplitudes: np.ndarray
    insp_durations_sec: np.ndarray
    exp_durations_sec: np.ndarray
    cycle_durations_sec: np.ndarray
    ie_ratios: np.ndarray
    rvt_values: np.ndarray
    valid_mask: np.ndarray
    peak_indices_used: np.ndarray = None  # type: ignore[assignment]
    trough_indices_used: np.ndarray = None  # type: ignore[assignment]
    """Sample indices of the *preceding* trough paired with each used
    peak.  Callers that need to compute a per-breath reference
    excursion (e.g., belt-to-spirometer calibration) MUST pair
    ``ref[peak_indices_used[i]] - ref[trough_indices_used[i]]`` so the
    two signals compare the same physical quantity (tidal volume
    excursion), not instantaneous sample vs. excursion."""

    def __post_init__(self) -> None:
        if self.peak_indices_used is None:
            # Default: assume dense 0..len(amplitudes) when caller does
            # not provide an explicit mapping.  Safe for empty results.
            self.peak_indices_used = np.arange(len(self.amplitudes), dtype=np.intp)
        if self.trough_indices_used is None:
            # Default: sentinel array of -1.  Callers that previously
            # consumed BreathDepthResult without requesting trough
            # alignment will see -1 and can fall back to peak-only
            # pairing (which is the pre-fix behaviour).
            self.trough_indices_used = np.full(
                len(self.amplitudes), -1, dtype=np.intp,
            )


@dataclass
class WindowEstimates:
    """Aggregated estimates for one analysis window.

    Attributes
    ----------
    rr_td_bpm : float
        Time-domain respiratory rate (breaths/min).  NaN if unavailable.
    rr_fd_bpm : float
        Frequency-domain respiratory rate (breaths/min).  NaN if unavailable.
    rr_xcorr_bpm : float
        Autocorrelation respiratory rate (breaths/min).  NaN if unavailable.
    depth_rel : float
        Median breath amplitude (relative units).  NaN if no valid breaths.
    rvt : float
        Median respiratory volume per time.  NaN if not computed or no
        valid breaths.
    n_breaths : int
        Total number of detected breath cycles in the window.
    n_valid_breaths : int
        Number of breath cycles passing validity checks.
    spectral_concentration : float
        Dominant-band concentration from the frequency-domain estimator.
        Used by RR fusion without re-running the PSD pass.
    acorr_peak : float
        Autocorrelation peak value from the xcorr estimator.  Used by
        RR fusion without re-running the autocorrelation pass.
    """

    rr_td_bpm: float
    rr_fd_bpm: float
    rr_xcorr_bpm: float
    depth_rel: float
    rvt: float
    n_breaths: int
    n_valid_breaths: int
    spectral_concentration: float = np.nan
    acorr_peak: float = np.nan
    rr_td_trough_bpm: float = np.nan
    """Trough-based time-domain respiratory rate (breaths/min).
    Equivalent to NeuroKit2 ``rsp_rate(method='trough')`` -- uses
    inhalation-onset (trough) intervals rather than peak-to-peak
    intervals.  For single-belt resting-state protocols this is the
    convention in NK2's primary pipeline (Makowski 2021)."""


# ---------------------------------------------------------------------------
# Time-domain RR
# ---------------------------------------------------------------------------


def estimate_rr_time_domain(
    peak_times_sec: np.ndarray,
    config: RespBeltConfig,
) -> float:
    """Compute respiratory rate from the median inter-peak interval.

    Parameters
    ----------
    peak_times_sec : np.ndarray
        Timestamps (seconds) of detected peaks.
    config : RespBeltConfig
        Configuration providing ``rr_min_bpm`` and ``rr_max_bpm``.

    Returns
    -------
    float
        Respiratory rate in breaths per minute, or ``np.nan`` if fewer
        than 2 peaks are available or the computed rate falls outside
        the physiological bounds.
    """
    pts = np.asarray(peak_times_sec, dtype=np.float64)
    if pts.size < 2:
        return np.nan

    intervals = np.diff(pts)
    # Filter out non-positive intervals (defensive)
    intervals = intervals[intervals > 0]
    if intervals.size == 0:
        return np.nan

    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        return np.nan

    rr_bpm = 60.0 / median_interval

    if rr_bpm < config.rr_min_bpm or rr_bpm > config.rr_max_bpm:
        return np.nan

    return rr_bpm


# ---------------------------------------------------------------------------
# Frequency-domain RR
# ---------------------------------------------------------------------------


def estimate_rr_frequency_domain(
    signal_window: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> float:
    """Estimate respiratory rate from the Welch PSD dominant peak.

    Delegates to :func:`~respbelt.detectors.detect_frequency_peak` and
    applies a spectral concentration quality gate.

    Parameters
    ----------
    signal_window : np.ndarray
        1-D preprocessed signal for one analysis window.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Configuration for frequency detection and physiological bounds.

    Returns
    -------
    float
        Respiratory rate in breaths per minute, or ``np.nan`` if the
        spectral concentration is below 0.15 or no peak is found.
    """
    result = detect_frequency_peak(signal_window, fs, config)

    if np.isnan(result.rr_bpm):
        return np.nan

    if np.isnan(result.spectral_concentration) or result.spectral_concentration < 0.15:
        return np.nan

    return result.rr_bpm


# ---------------------------------------------------------------------------
# Autocorrelation RR
# ---------------------------------------------------------------------------


def estimate_rr_xcorr(
    signal_window: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> float:
    """Estimate respiratory rate from autocorrelation periodicity.

    Delegates to :func:`~respbelt.detectors.detect_xcorr_period` and
    applies a peak-value quality gate.

    Parameters
    ----------
    signal_window : np.ndarray
        1-D preprocessed signal for one analysis window.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Configuration for autocorrelation detection and physiological
        bounds.

    Returns
    -------
    float
        Respiratory rate in breaths per minute, or ``np.nan`` if the
        autocorrelation peak value is below 0.2 or no peak is found.
    """
    result = detect_xcorr_period(signal_window, fs, config)

    if np.isnan(result.rr_bpm):
        return np.nan

    if np.isnan(result.acorr_peak_value) or result.acorr_peak_value < 0.2:
        return np.nan

    return result.rr_bpm


# ---------------------------------------------------------------------------
# Breath depth / timing
# ---------------------------------------------------------------------------


def estimate_breath_depths(
    signal: np.ndarray,
    peak_indices: np.ndarray,
    trough_indices: np.ndarray,
    fs: float,
    config: RespBeltConfig,
    *,
    signal_for_amplitude: Optional[np.ndarray] = None,
) -> BreathDepthResult:
    """Compute per-breath amplitude, timing, IE ratio, and optional RVT.

    For each peak, the preceding trough is identified and the breath
    cycle metrics are computed.  Peaks without a preceding trough are
    skipped.

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal used for breath timing
        (peak/trough sample indexing).
    peak_indices : np.ndarray
        Sample indices of detected peaks.
    trough_indices : np.ndarray
        Sample indices of detected troughs.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Configuration.  ``compute_rvt`` controls RVT output.
    signal_for_amplitude : np.ndarray, optional
        Alternate signal used to sample per-breath amplitudes at the
        peak/trough indices.  When provided it MUST be the same length
        as ``signal`` (produced by the companion ``preprocess_signal_
        for_depth``).  Leave ``None`` to compute amplitudes from
        ``signal`` itself (legacy behaviour).

    Returns
    -------
    BreathDepthResult
        Arrays of per-breath metrics and a validity mask.
    """
    sig = np.asarray(signal, dtype=np.float64)
    peaks = np.asarray(peak_indices, dtype=np.intp)
    troughs = np.asarray(trough_indices, dtype=np.intp)
    # Signal used for amplitude sampling -- defaults to `sig` for
    # backwards compatibility with callers that don't set the kwarg.
    amp_sig = np.asarray(signal_for_amplitude, dtype=np.float64) if signal_for_amplitude is not None else sig
    if amp_sig.size != sig.size:
        raise ValueError(
            f"signal_for_amplitude length ({amp_sig.size}) must match "
            f"signal length ({sig.size}); peak/trough sample indices "
            f"are shared between the two."
        )

    # Empty-input guard
    if peaks.size == 0 or troughs.size == 0:
        empty = np.array([], dtype=np.float64)
        return BreathDepthResult(
            amplitudes=empty.copy(),
            insp_durations_sec=empty.copy(),
            exp_durations_sec=empty.copy(),
            cycle_durations_sec=empty.copy(),
            ie_ratios=empty.copy(),
            rvt_values=empty.copy(),
            valid_mask=np.array([], dtype=bool),
            peak_indices_used=np.array([], dtype=np.intp),
            trough_indices_used=np.array([], dtype=np.intp),
        )

    amplitudes = []
    insp_durations = []
    exp_durations = []
    cycle_durations = []
    ie_ratios = []
    rvt_values = []
    valid_mask = []
    peaks_used = []
    troughs_used = []

    amplitude_method = getattr(config, "amplitude_method", "standard")

    for i, pk in enumerate(peaks):
        # Find the nearest preceding trough
        preceding = troughs[troughs < pk]
        if preceding.size == 0:
            continue  # unpaired peak -- skip (and index not appended)

        tr_before = preceding[-1]

        # Amplitude: depends on amplitude_method config.  When a
        # separate depth signal is provided, amplitudes are sampled
        # from ``amp_sig`` at the peak/trough indices; timing stays on
        # the primary signal.
        # - "standard": peak - preceding_trough (NK2 default)
        # - "prepost":  mean(peak - preceding_trough, peak - succeeding_trough)
        #               -- less sensitive to asymmetric breaths (talking)
        amp_pre = float(amp_sig[pk] - amp_sig[tr_before])
        if amplitude_method == "prepost":
            post = troughs[troughs > pk]
            if post.size > 0:
                tr_post = int(post[0])
                amp_post = float(amp_sig[pk] - amp_sig[tr_post])
                amp = 0.5 * (amp_pre + amp_post)
            else:
                # No succeeding trough -- fall back to standard
                amp = amp_pre
        else:
            amp = amp_pre

        # Inspiratory duration: trough to peak
        insp_dur = float(pk - tr_before) / fs

        # Expiratory duration: peak to next trough
        following = troughs[troughs > pk]
        if following.size > 0:
            tr_after = following[0]
            exp_dur = float(tr_after - pk) / fs
            cycle_dur = float(tr_after - tr_before) / fs
        else:
            exp_dur = np.nan
            cycle_dur = np.nan

        # IE ratio
        if np.isfinite(exp_dur) and exp_dur > 0:
            ie = insp_dur / exp_dur
        else:
            ie = np.nan

        # RVT
        if config.compute_rvt and np.isfinite(cycle_dur) and cycle_dur > 0:
            rvt = amp / cycle_dur
        else:
            rvt = np.nan

        # Validity: amplitude must be positive, durations must be positive
        # and finite
        is_valid = (
            amp > 0
            and insp_dur > 0
            and np.isfinite(insp_dur)
            and (np.isfinite(exp_dur) and exp_dur > 0)
            and (np.isfinite(cycle_dur) and cycle_dur > 0)
        )

        amplitudes.append(amp)
        insp_durations.append(insp_dur)
        exp_durations.append(exp_dur)
        cycle_durations.append(cycle_dur)
        ie_ratios.append(ie)
        rvt_values.append(rvt)
        valid_mask.append(is_valid)
        peaks_used.append(int(pk))
        troughs_used.append(int(tr_before))

    return BreathDepthResult(
        amplitudes=np.array(amplitudes, dtype=np.float64),
        insp_durations_sec=np.array(insp_durations, dtype=np.float64),
        exp_durations_sec=np.array(exp_durations, dtype=np.float64),
        cycle_durations_sec=np.array(cycle_durations, dtype=np.float64),
        ie_ratios=np.array(ie_ratios, dtype=np.float64),
        rvt_values=np.array(rvt_values, dtype=np.float64),
        valid_mask=np.array(valid_mask, dtype=bool),
        peak_indices_used=np.array(peaks_used, dtype=np.intp),
        trough_indices_used=np.array(troughs_used, dtype=np.intp),
    )


# ---------------------------------------------------------------------------
# Analytic envelope (Hilbert transform)
# ---------------------------------------------------------------------------


def estimate_envelope(signal: np.ndarray, fs: float) -> np.ndarray:
    """Compute the analytic signal envelope via the Hilbert transform.

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal.
    fs : float
        Sampling rate in Hz (retained for API consistency; not used
        directly by the Hilbert transform).

    Returns
    -------
    np.ndarray
        The envelope (instantaneous amplitude) of the analytic signal,
        same length as the input.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If *signal* is not 1-D or has fewer than 2 samples, or *fs*
        is not positive.
    """
    if signal is None:
        raise TypeError("signal must not be None.")
    sig = np.asarray(signal, dtype=np.float64).squeeze()
    if sig.ndim != 1:
        raise ValueError(
            f"signal must be 1-D after squeeze; got shape {sig.shape}."
        )
    if sig.size < 2:
        raise ValueError(
            f"signal must have at least 2 samples; got {sig.size}."
        )
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive; got {fs}.")

    analytic = hilbert(sig)
    return np.abs(analytic)


# ---------------------------------------------------------------------------
# Window orchestrator
# ---------------------------------------------------------------------------


def compute_window_estimates(
    signal_window: np.ndarray,
    fs: float,
    peak_indices_window: np.ndarray,
    trough_indices_window: np.ndarray,
    config: RespBeltConfig,
    *,
    signal_window_for_depth: Optional[np.ndarray] = None,
) -> WindowEstimates:
    """Orchestrate all estimators for one analysis window.

    Parameters
    ----------
    signal_window : np.ndarray
        1-D preprocessed signal for the window.
    fs : float
        Sampling rate in Hz.
    peak_indices_window : np.ndarray
        Peak sample indices relative to the window start.
    trough_indices_window : np.ndarray
        Trough sample indices relative to the window start.
    config : RespBeltConfig
        Full processing configuration.

    Returns
    -------
    WindowEstimates
        Aggregated estimates including RR from all domains, median
        depth, RVT, and breath counts.
    """
    # Time-domain RR from peak times
    peaks_arr = np.asarray(peak_indices_window, dtype=np.intp)
    peak_times = peaks_arr.astype(np.float64) / fs
    rr_td = estimate_rr_time_domain(peak_times, config)

    # Trough-based TD RR (NK2 rsp_rate(method='trough') equivalent):
    # inhalation-onset intervals carry the rate.  For piezo / RIP belts
    # trough detection is usually cleaner than peak detection because
    # the exhalation plateau is more rounded than the inhalation apex.
    troughs_arr = np.asarray(trough_indices_window, dtype=np.intp)
    trough_times = troughs_arr.astype(np.float64) / fs
    rr_td_trough = estimate_rr_time_domain(trough_times, config)

    # Frequency-domain RR.  Keep the quality evidence so callers do not
    # have to repeat the Welch pass when fusing estimates.
    freq_result = detect_frequency_peak(signal_window, fs, config)
    spectral_concentration = freq_result.spectral_concentration
    if (
        np.isnan(freq_result.rr_bpm)
        or np.isnan(spectral_concentration)
        or spectral_concentration < 0.15
    ):
        rr_fd = np.nan
    else:
        rr_fd = freq_result.rr_bpm

    # Autocorrelation RR.  Keep the peak evidence for the fusion stage.
    xcorr_result = detect_xcorr_period(signal_window, fs, config)
    acorr_peak = xcorr_result.acorr_peak_value
    if (
        np.isnan(xcorr_result.rr_bpm)
        or np.isnan(acorr_peak)
        or acorr_peak < 0.2
        or xcorr_result.rr_bpm < config.rr_min_bpm
        or xcorr_result.rr_bpm > config.rr_max_bpm
    ):
        # Out-of-band rates are dropped, not clamped -- the same
        # disposition `estimate_rr_time_domain` applies.
        rr_xcorr = np.nan
    else:
        rr_xcorr = xcorr_result.rr_bpm

    # Breath depths -- if a depth-specific signal window was provided,
    # use it to sample amplitudes at the peak/trough indices.  Timing
    # stays on the primary signal.
    depth_result = estimate_breath_depths(
        signal_window,
        peak_indices_window,
        trough_indices_window,
        fs,
        config,
        signal_for_amplitude=signal_window_for_depth,
    )

    n_breaths = len(depth_result.amplitudes)
    n_valid = int(depth_result.valid_mask.sum()) if depth_result.valid_mask.size > 0 else 0

    # Median amplitude from valid breaths
    if n_valid > 0:
        valid_amps = depth_result.amplitudes[depth_result.valid_mask]
        depth_rel = safe_nanmedian(valid_amps)
    else:
        depth_rel = np.nan

    # Median RVT from valid breaths
    if n_valid > 0 and config.compute_rvt:
        valid_rvt = depth_result.rvt_values[depth_result.valid_mask]
        rvt = safe_nanmedian(valid_rvt)
    else:
        rvt = np.nan

    return WindowEstimates(
        rr_td_bpm=rr_td,
        rr_td_trough_bpm=rr_td_trough,
        rr_fd_bpm=rr_fd,
        rr_xcorr_bpm=rr_xcorr,
        depth_rel=depth_rel,
        rvt=rvt,
        n_breaths=n_breaths,
        n_valid_breaths=n_valid,
        spectral_concentration=spectral_concentration,
        acorr_peak=acorr_peak,
    )
