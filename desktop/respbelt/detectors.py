"""
Breath cycle detection strategies for respiratory belt signals.

This module implements multiple breath detection approaches:

- **detect_peaks_troughs** (PRIMARY): Min-max / trough-peak pairing using
  ``scipy.signal.find_peaks``.  This is the default time-domain detector.
- **detect_slope_onsets** (SECONDARY): Derivative zero-crossing detector,
  useful for speech or irregular breathing with asymmetric morphology.
- **detect_frequency_peak**: Frequency-domain respiratory rate estimate
  via Welch PSD.
- **detect_xcorr_period**: Autocorrelation-based periodicity detector.

All detectors accept a 1-D signal array, sampling rate, and a
:class:`~respbelt.config.RespBeltConfig`.  They return structured
dataclass results with NaN for values that cannot be computed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.signal import find_peaks, welch

from respbelt.config import RespBeltConfig
from respbelt.utils import compute_iqr, seconds_to_samples

# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DetectionResult:
    """Result from a time-domain breath detector.

    Attributes
    ----------
    peak_indices : np.ndarray
        Sample indices of detected peaks (inspiration maxima).
    trough_indices : np.ndarray
        Sample indices of detected troughs (expiration minima).
    peak_times_sec : np.ndarray
        Peak positions in seconds from signal start.
    trough_times_sec : np.ndarray
        Trough positions in seconds from signal start.
    n_peaks : int
        Number of detected peaks.
    n_troughs : int
        Number of detected troughs.
    method : str
        Name of the detection algorithm that produced this result.
    """

    peak_indices: np.ndarray
    trough_indices: np.ndarray
    peak_times_sec: np.ndarray
    trough_times_sec: np.ndarray
    n_peaks: int
    n_troughs: int
    method: str
    n_secondary_peaks: int = 0


@dataclass
class FrequencyResult:
    """Result from the frequency-domain respiratory rate estimator.

    Attributes
    ----------
    peak_freq_hz : float
        Dominant frequency in the respiratory band (Hz).  NaN if no peak
        could be identified.
    rr_bpm : float
        Respiratory rate in breaths per minute.  NaN if unavailable.
    peak_power : float
        PSD value at the dominant frequency.
    spectral_concentration : float
        Ratio of peak power to total respiratory-band power.  A higher
        value indicates a more periodic signal.
    freqs : np.ndarray
        Frequency axis from Welch PSD (Hz).
    psd : np.ndarray
        Power spectral density values corresponding to *freqs*.
    """

    peak_freq_hz: float
    rr_bpm: float
    peak_power: float
    spectral_concentration: float
    freqs: np.ndarray
    psd: np.ndarray


@dataclass
class XCorrResult:
    """Result from the autocorrelation periodicity detector.

    Attributes
    ----------
    period_sec : float
        Estimated dominant period (seconds).  NaN if no peak found.
    rr_bpm : float
        Respiratory rate in breaths per minute.  NaN if unavailable.
    acorr_peak_value : float
        Normalized autocorrelation value at the detected lag.
    acorr : np.ndarray
        Full normalized autocorrelation array.
    lags_sec : np.ndarray
        Lag axis in seconds corresponding to *acorr*.
    """

    period_sec: float
    rr_bpm: float
    acorr_peak_value: float
    acorr: np.ndarray
    lags_sec: np.ndarray


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_inputs(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> np.ndarray:
    """Common input validation shared by all detectors.

    Returns the signal squeezed to 1-D float64.

    Raises
    ------
    TypeError
        If *signal* is not array-like.
    ValueError
        If *signal* is not 1-D, has fewer than 3 samples, contains no
        finite values, or *fs* is not positive.
    """
    if signal is None:
        raise TypeError("signal must not be None.")
    arr = np.asarray(signal, dtype=np.float64).squeeze()
    if arr.ndim != 1:
        raise ValueError(
            f"signal must be 1-D after squeeze; got shape {arr.shape}."
        )
    if arr.size < 3:
        raise ValueError(
            f"signal must have at least 3 samples; got {arr.size}."
        )
    if not np.isfinite(arr).any():
        raise ValueError("signal contains no finite values.")
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive; got {fs}.")
    return arr


# ---------------------------------------------------------------------------
# PRIMARY detector: peak / trough pairing
# ---------------------------------------------------------------------------


def detect_peaks_troughs(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
    *,
    unfiltered: np.ndarray | None = None,
) -> DetectionResult:
    """Detect breath cycles by finding peaks and troughs in the signal.

    This is the **primary** time-domain detector.  It uses
    :func:`scipy.signal.find_peaks` on the signal (for peaks) and on the
    negated signal (for troughs), then pairs each peak with its nearest
    preceding trough to form breath cycles.  The trough following the
    last retained peak is kept as well, so the final breath has an
    expiratory endpoint like every other one.

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Processing configuration.  Relevant fields:

        - ``min_breath_duration_sec`` -- minimum distance between peaks.
        - ``peak_prominence_fraction`` -- fraction of the global IQR and
          minimum relative prominence between two stronger adjacent peaks.
    unfiltered : np.ndarray, optional
        Detrended source on the same sampling grid, before bandpass filtering.
        Used to avoid interpreting a filter-induced secondary lobe as a breath.

    Returns
    -------
    DetectionResult
        Detected peaks and troughs with sample indices and times.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If inputs are invalid (see :func:`_validate_inputs`).
    """
    sig = _validate_inputs(signal, fs, config)

    # Compute prominence threshold from IQR
    iqr = compute_iqr(sig)
    prominence = config.peak_prominence_fraction * iqr if iqr > 0 else 0.0

    # Minimum distance in samples between consecutive peaks
    min_distance = seconds_to_samples(config.min_breath_duration_sec, fs)
    min_distance = max(min_distance, 1)

    # Detect peaks (inspiration maxima)
    peak_kwargs = {"distance": min_distance, "prominence": prominence}
    peak_indices, properties = find_peaks(sig, **peak_kwargs)

    # A narrow, repeated excursion can leave the IQR close to zero. A
    # shoulder then clears the global threshold and splits a single cycle.
    # Require evidence on both sides, so sustained shallower breathing or a
    # single large excursion does not raise the threshold for nearby breaths.
    strengths = properties["prominences"]
    secondary = np.zeros(peak_indices.size, dtype=bool)
    if peak_indices.size >= 3:
        fraction = config.peak_prominence_fraction
        flanks = np.minimum(strengths[:-2], strengths[2:])
        weak = strengths[1:-1] < fraction * flanks
        if unfiltered is not None:
            if unfiltered.shape != sig.shape:
                raise ValueError("The unfiltered reference must share the detector sampling grid.")
            # Bandpass filtering can increase a small second lobe's apparent
            # prominence. Limit the evidence to its excursion above the higher
            # of the surrounding source minima. Search within the midpoints to
            # allow small shifts in the locations of the original maxima.
            splits = (peak_indices[:-1] + peak_indices[1:]) // 2
            maxima = np.maximum.reduceat(unfiltered, np.r_[0, splits])
            valleys = np.minimum.reduceat(unfiltered, peak_indices)[:-1]
            bases = np.r_[valleys[0], np.maximum(valleys[:-1], valleys[1:]), valleys[-1]]
            excursion = np.maximum(0, maxima - bases)
            # Compare like with like. Source amplitudes and filtered
            # prominences can differ substantially after filtering.
            weak |= excursion[1:-1] < fraction * np.minimum(excursion[:-2], excursion[2:])
        span = peak_indices[2:] - peak_indices[:-2]
        secondary[1:-1] = weak & (span <= config.max_breath_duration_sec * fs)
        peak_indices = peak_indices[~secondary]

    # Detect troughs (expiration minima) by finding peaks of -signal
    trough_indices, _ = find_peaks(-sig, **peak_kwargs)
    all_troughs = trough_indices.copy()

    # Build time arrays
    peak_times = peak_indices.astype(np.float64) / fs
    trough_times = trough_indices.astype(np.float64) / fs

    # Pair each peak with its nearest preceding trough.
    # Keep only troughs that precede at least one peak, and only peaks
    # that have a preceding trough.
    if peak_indices.size > 0 and trough_indices.size > 0:
        paired_peak_list = []
        paired_trough_list = []
        for i, pk in enumerate(peak_indices):
            preceding = trough_indices[trough_indices < pk]
            if preceding.size > 0:
                # When a shoulder was removed, retain the deeper of its
                # surrounding minima as the boundary between the two cycles.
                trough = preceding[-1]
                if i and preceding.size > 1 and preceding[-2] > peak_indices[i - 1]:
                    between = preceding[preceding > peak_indices[i - 1]]
                    trough = between[np.argmin(sig[between])]
                paired_trough_list.append(trough)
                paired_peak_list.append(pk)

        # Deduplicate troughs (a single trough may precede multiple
        # peaks; keep only the first pairing for each unique trough).
        seen_troughs: set = set()
        unique_peaks = []
        unique_troughs = []
        for pk, tr in zip(paired_peak_list, paired_trough_list):
            if tr not in seen_troughs:
                seen_troughs.add(tr)
                unique_peaks.append(pk)
                unique_troughs.append(tr)

        peak_indices = np.asarray(unique_peaks, dtype=np.intp)
        trough_indices = np.asarray(unique_troughs, dtype=np.intp)
        if peak_indices.size > 0:
            trailing = all_troughs[all_troughs > peak_indices[-1]]
            if trailing.size > 0:
                # Retain the expiration minimum that closes the final
                # breath.  It precedes no peak, so the pairing loop above
                # never saw it, but _build_breath_records and
                # estimate_breath_depths need it as the expiratory
                # endpoint of the last cycle -- without it the final
                # breath is emitted with trough_idx=-1 and NaN
                # expiratory/cycle durations, and never counts as valid.
                trough_indices = np.concatenate(
                    [trough_indices, trailing[:1].astype(np.intp)]
                )
        # Recompute AFTER the concatenate so trough_times stays aligned
        # with trough_indices.
        peak_times = peak_indices.astype(np.float64) / fs
        trough_times = trough_indices.astype(np.float64) / fs

    return DetectionResult(
        peak_indices=peak_indices,
        trough_indices=trough_indices,
        peak_times_sec=peak_times,
        trough_times_sec=trough_times,
        n_peaks=int(peak_indices.size),
        n_troughs=int(trough_indices.size),
        method="peaks_troughs",
        n_secondary_peaks=int(np.count_nonzero(secondary)),
    )


# ---------------------------------------------------------------------------
# SECONDARY detector: derivative zero-crossing (slope onsets)
# ---------------------------------------------------------------------------


def detect_slope_onsets(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> DetectionResult:
    """Detect inspiration onsets from positive-going zero crossings of the
    first derivative.

    This detector is useful for speech or irregular breathing where the
    waveform morphology is asymmetric and peak/trough logic may struggle.
    Inspiration onset is defined as the moment the signal begins rising
    (derivative crosses zero from negative to positive).

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Processing configuration.  Relevant fields:

        - ``min_breath_duration_sec`` -- minimum interval between
          successive onsets.

    Returns
    -------
    DetectionResult
        Peaks are set to NaN-index arrays (not applicable for this
        method); troughs represent inspiration onsets.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If inputs are invalid.
    """
    sig = _validate_inputs(signal, fs, config)

    # First derivative (using gradient to preserve array length).
    # Vectorised positive-going zero crossings -- previously a Python
    # for-loop over every sample (Batch BB).
    deriv = np.gradient(sig, 1.0 / fs)
    crossings = np.flatnonzero((deriv[:-1] <= 0) & (deriv[1:] > 0)) + 1

    # Enforce minimum distance between onsets
    if crossings.size > 1:
        min_dist = seconds_to_samples(config.min_breath_duration_sec, fs)
        min_dist = max(min_dist, 1)
        filtered = [int(crossings[0])]
        for idx in crossings[1:]:
            if int(idx) - filtered[-1] >= min_dist:
                filtered.append(int(idx))
        crossings = np.asarray(filtered, dtype=np.intp)

    # For slope-onset detection, the onsets correspond to troughs
    # (beginning of inspiration).  Snap each derivative-zero-crossing
    # onset to the local minimum within ±min_breath_duration_sec/4
    # so amplitudes (peak - onset) measure from the actual extremum.
    # Pre-fix, derivative-zero crossings sat above the true minimum
    # for noisy / DC-biased signals, biasing tidal-volume proxies low
    # (Batch BB scientific accuracy fix).
    if crossings.size > 0:
        snap_half = max(1, int(round(config.min_breath_duration_sec * fs / 4.0)))
        snapped = np.empty_like(crossings)
        for k, idx in enumerate(crossings):
            lo = max(0, int(idx) - snap_half)
            hi = min(sig.size, int(idx) + snap_half + 1)
            local_min_offset = int(np.argmin(sig[lo:hi]))
            snapped[k] = lo + local_min_offset
        # Re-enforce monotonic increase + min distance after snap.
        if snapped.size > 1:
            min_dist = seconds_to_samples(config.min_breath_duration_sec, fs)
            min_dist = max(min_dist, 1)
            filtered = [int(snapped[0])]
            for idx in snapped[1:]:
                if int(idx) - filtered[-1] >= min_dist:
                    filtered.append(int(idx))
            snapped = np.asarray(filtered, dtype=np.intp)
        crossings = snapped

    onset_indices = crossings
    onset_times = onset_indices.astype(np.float64) / fs

    peak_list = []
    for j in range(len(onset_indices) - 1):
        start = onset_indices[j]
        end = onset_indices[j + 1]
        segment = sig[start:end]
        if segment.size > 0:
            peak_list.append(start + int(np.argmax(segment)))

    peak_indices = np.asarray(peak_list, dtype=np.intp)
    peak_times = peak_indices.astype(np.float64) / fs if peak_indices.size > 0 else np.array([], dtype=np.float64)

    return DetectionResult(
        peak_indices=peak_indices,
        trough_indices=onset_indices,
        peak_times_sec=peak_times,
        trough_times_sec=onset_times,
        n_peaks=int(peak_indices.size),
        n_troughs=int(onset_indices.size),
        method="slope_onsets",
    )


# ---------------------------------------------------------------------------
# Frequency-domain detector: Welch PSD
# ---------------------------------------------------------------------------


def detect_frequency_peak(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> FrequencyResult:
    """Estimate respiratory rate from the power spectral density.

    Uses :func:`scipy.signal.welch` with a configurable segment length and
    searches for the dominant peak within the physiological respiratory
    band defined by ``config.rr_min_bpm`` and ``config.rr_max_bpm``.

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Processing configuration.  Relevant fields:

        - ``welch_segment_sec`` -- segment length for Welch PSD.
        - ``rr_min_bpm`` -- lower bound of the respiratory band.
        - ``rr_max_bpm`` -- upper bound of the respiratory band.

    Returns
    -------
    FrequencyResult
        Dominant frequency, respiratory rate, and spectral concentration.
        Values are NaN when the signal is too short or no peak is found.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If inputs are invalid.
    """
    sig = _validate_inputs(signal, fs, config)

    # Welch segment length in samples, capped at signal length
    nperseg = seconds_to_samples(config.welch_segment_sec, fs)
    nperseg = min(nperseg, len(sig))
    if nperseg < 4:
        # Signal too short for a meaningful PSD
        return FrequencyResult(
            peak_freq_hz=np.nan,
            rr_bpm=np.nan,
            peak_power=np.nan,
            spectral_concentration=np.nan,
            freqs=np.array([], dtype=np.float64),
            psd=np.array([], dtype=np.float64),
        )

    freqs, psd = welch(sig, fs=fs, nperseg=nperseg)

    # Respiratory band limits in Hz
    f_low = config.rr_min_bpm / 60.0
    f_high = config.rr_max_bpm / 60.0

    band_mask = (freqs >= f_low) & (freqs <= f_high)
    if not band_mask.any():
        return FrequencyResult(
            peak_freq_hz=np.nan,
            rr_bpm=np.nan,
            peak_power=np.nan,
            spectral_concentration=np.nan,
            freqs=freqs,
            psd=psd,
        )

    band_psd = psd[band_mask]
    band_freqs = freqs[band_mask]

    total_band_power = float(np.trapezoid(band_psd, band_freqs))
    if total_band_power <= 0:
        return FrequencyResult(
            peak_freq_hz=np.nan,
            rr_bpm=np.nan,
            peak_power=np.nan,
            spectral_concentration=np.nan,
            freqs=freqs,
            psd=psd,
        )

    # Find the dominant peak within the band
    peak_idx_in_band = int(np.argmax(band_psd))
    peak_freq = float(band_freqs[peak_idx_in_band])
    peak_power = float(band_psd[peak_idx_in_band])
    rr_bpm = peak_freq * 60.0

    # Spectral concentration: ratio of a narrow window around the peak
    # to total band power.  Use +/- 1 frequency bin around the peak.
    narrow_lo = max(0, peak_idx_in_band - 1)
    narrow_hi = min(len(band_psd), peak_idx_in_band + 2)
    narrow_power = float(
        np.trapezoid(band_psd[narrow_lo:narrow_hi], band_freqs[narrow_lo:narrow_hi])
    )
    spectral_concentration = narrow_power / total_band_power

    return FrequencyResult(
        peak_freq_hz=peak_freq,
        rr_bpm=rr_bpm,
        peak_power=peak_power,
        spectral_concentration=spectral_concentration,
        freqs=freqs,
        psd=psd,
    )


# ---------------------------------------------------------------------------
# Autocorrelation periodicity detector
# ---------------------------------------------------------------------------


def detect_xcorr_period(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> XCorrResult:
    """Estimate respiratory period from the autocorrelation function.

    Computes the normalized autocorrelation of the signal and finds the
    first significant peak beyond the lag corresponding to
    ``config.max_breath_duration_sec`` (converted to minimum expected
    period from ``rr_max_bpm``) and before the lag corresponding to
    ``config.min_breath_duration_sec`` (maximum expected period from
    ``rr_min_bpm``).

    Parameters
    ----------
    signal : np.ndarray
        1-D preprocessed respiratory belt signal.
    fs : float
        Sampling rate in Hz.
    config : RespBeltConfig
        Processing configuration.  Relevant fields:

        - ``rr_min_bpm`` -- determines maximum expected period.
        - ``rr_max_bpm`` -- determines minimum expected period.
        - ``min_breath_duration_sec`` -- minimum lag to search.

    Returns
    -------
    XCorrResult
        Estimated period, respiratory rate, and autocorrelation peak
        value.  Values are NaN if no significant peak is found.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If inputs are invalid.
    """
    sig = _validate_inputs(signal, fs, config)

    # Remove mean for unbiased autocorrelation
    sig_centered = sig - np.mean(sig)

    # Full autocorrelation via FFT (much faster than direct for long signals)
    n = len(sig_centered)
    fft_size = 2 * n  # zero-pad to avoid circular correlation
    fft_sig = np.fft.rfft(sig_centered, n=fft_size)
    acorr_full = np.fft.irfft(fft_sig * np.conj(fft_sig), n=fft_size)[:n]

    # Normalize so lag-0 == 1.0
    if acorr_full[0] > 0:
        acorr_full = acorr_full / acorr_full[0]
    else:
        # Degenerate signal (zero variance)
        lags_sec = np.arange(n, dtype=np.float64) / fs
        return XCorrResult(
            period_sec=np.nan,
            rr_bpm=np.nan,
            acorr_peak_value=np.nan,
            acorr=acorr_full,
            lags_sec=lags_sec,
        )

    lags_sec = np.arange(n, dtype=np.float64) / fs

    # Search range in samples
    # Minimum lag: period of fastest expected breathing.  Both the
    # configured upper rate and the minimum breath duration bound it --
    # `min_breath_duration_sec` is an independent knob that the mode
    # presets do not narrow alongside `rr_max_bpm`, so using it alone let
    # out-of-band rates through.
    min_period_sec = max(
        config.min_breath_duration_sec,
        60.0 / config.rr_max_bpm if config.rr_max_bpm > 0 else config.min_breath_duration_sec,
    )
    min_lag = seconds_to_samples(min_period_sec, fs)
    min_lag = max(min_lag, 1)
    # Maximum lag: period of slowest expected breathing
    max_period_sec = 60.0 / config.rr_min_bpm if config.rr_min_bpm > 0 else config.max_breath_duration_sec
    max_lag = seconds_to_samples(max_period_sec, fs)
    max_lag = min(max_lag, n - 1)

    if min_lag >= max_lag:
        return XCorrResult(
            period_sec=np.nan,
            rr_bpm=np.nan,
            acorr_peak_value=np.nan,
            acorr=acorr_full,
            lags_sec=lags_sec,
        )

    # Find peaks in the autocorrelation within the search range
    search_region = acorr_full[min_lag : max_lag + 1]
    if search_region.size < 3:
        return XCorrResult(
            period_sec=np.nan,
            rr_bpm=np.nan,
            acorr_peak_value=np.nan,
            acorr=acorr_full,
            lags_sec=lags_sec,
        )

    acorr_peaks, _ = find_peaks(search_region)
    if acorr_peaks.size == 0:
        return XCorrResult(
            period_sec=np.nan,
            rr_bpm=np.nan,
            acorr_peak_value=np.nan,
            acorr=acorr_full,
            lags_sec=lags_sec,
        )

    # Pick the first (shortest-lag) significant peak
    # "Significant" = positive autocorrelation value
    best_idx: Optional[int] = None
    for pidx in acorr_peaks:
        val = search_region[pidx]
        if val > 0:
            best_idx = pidx
            break

    if best_idx is None:
        return XCorrResult(
            period_sec=np.nan,
            rr_bpm=np.nan,
            acorr_peak_value=np.nan,
            acorr=acorr_full,
            lags_sec=lags_sec,
        )

    lag_samples = min_lag + best_idx
    period_sec = float(lag_samples) / fs
    rr_bpm = 60.0 / period_sec if period_sec > 0 else np.nan
    acorr_peak_value = float(acorr_full[lag_samples])

    return XCorrResult(
        period_sec=period_sec,
        rr_bpm=rr_bpm,
        acorr_peak_value=acorr_peak_value,
        acorr=acorr_full,
        lags_sec=lags_sec,
    )
