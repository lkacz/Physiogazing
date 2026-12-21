"""
Signal preprocessing pipeline for respiratory belt analysis.

This module handles all signal conditioning that occurs before breath
detection: resampling, detrending, spike suppression, and bandpass
filtering.  Every stage uses SOS-form Butterworth filters via
``scipy.signal.butter(..., output="sos")`` and zero-phase filtering
via ``scipy.signal.sosfiltfilt``.

The top-level entry point is :func:`preprocess_signal`, which runs the
full pipeline and returns a :class:`PreprocessedSignal` dataclass with
the final signal plus all intermediate results for diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend as scipy_detrend

from respbelt.config import RespBeltConfig
from respbelt.utils import hampel_filter, replace_nan_inf, validate_signal


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PreprocessedSignal:
    """Output of the full preprocessing pipeline.

    Attributes
    ----------
    signal : np.ndarray
        Final filtered signal ready for breath detection.
    fs : float
        Sampling rate of the output signal (may differ from input if
        resampling was applied).
    raw_signal : np.ndarray
        Copy of the original input signal before any processing.
    detrended : np.ndarray
        Signal after detrending (before Hampel and bandpass).
    hampel_outlier_mask : np.ndarray
        Boolean mask; ``True`` at samples replaced by the Hampel filter.
        All-``False`` if Hampel was disabled.
    n_nan_replaced : int
        Number of NaN/Inf samples replaced by interpolation.
    n_spikes_suppressed : int
        Number of samples replaced by the Hampel filter.
    was_resampled : bool
        Whether the signal was resampled to a different rate.
    """

    signal: np.ndarray
    fs: float
    raw_signal: np.ndarray
    detrended: np.ndarray
    hampel_outlier_mask: np.ndarray
    n_nan_replaced: int
    n_spikes_suppressed: int
    was_resampled: bool
    original_nan_mask: Optional[np.ndarray] = None
    """Boolean mask aligned to ``signal`` (post-resample) where True
    marks samples that were NaN/Inf in the raw input.  Enables
    per-window NaN attribution in compute_quality so the missing-data
    sub-score reflects what's actually wrong with each window rather
    than a session-wide ratio (Batch EE)."""


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_signal(
    signal: np.ndarray,
    fs_in: float,
    fs_out: float,
) -> np.ndarray:
    """Resample a 1-D signal from *fs_in* to *fs_out* Hz.

    When downsampling, an anti-alias lowpass filter is applied first
    (Butterworth SOS, cutoff at 0.8 * Nyquist of the target rate) to
    prevent spectral folding.  The signal is then decimated by
    selecting evenly-spaced samples.

    When upsampling (``fs_out > fs_in``), the signal is linearly
    interpolated to the target rate.

    Parameters
    ----------
    signal : np.ndarray
        1-D float array.
    fs_in : float
        Original sampling rate (Hz).
    fs_out : float
        Target sampling rate (Hz).

    Returns
    -------
    np.ndarray
        Resampled signal.

    Raises
    ------
    ValueError
        If either sampling rate is not positive, or the signal has
        fewer than 2 samples.
    """
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError(
            f"Sampling rates must be positive; got fs_in={fs_in}, "
            f"fs_out={fs_out}."
        )
    if signal.ndim != 1:
        raise ValueError(
            f"Signal must be 1-D; got shape {signal.shape}."
        )
    if signal.size < 2:
        raise ValueError("Signal must have at least 2 samples.")

    # Nothing to do if rates are effectively equal.
    ratio = fs_in / fs_out
    if abs(ratio - 1.0) < 1e-9:
        return signal.copy()

    n_in = signal.size
    n_out = int(round(n_in * fs_out / fs_in))
    if n_out < 2:
        raise ValueError(
            f"Resampling from {fs_in} Hz to {fs_out} Hz would produce "
            f"fewer than 2 samples ({n_out})."
        )

    if fs_out < fs_in:
        # --- Downsampling: anti-alias filter then decimate ---------------
        nyq_out = fs_out / 2.0
        # Cutoff slightly below the new Nyquist to avoid aliasing at the
        # band edge.  Normalised to *input* Nyquist for butter().
        cutoff = 0.8 * nyq_out
        nyq_in = fs_in / 2.0
        wn = cutoff / nyq_in
        # Guard against cutoff exceeding the input Nyquist (can happen if
        # fs_out is only slightly below fs_in).
        wn = min(wn, 0.99)
        if wn <= 0:
            raise ValueError(
                f"Anti-alias cutoff is non-positive ({cutoff} Hz).  "
                f"fs_in={fs_in}, fs_out={fs_out}."
            )
        sos = butter(4, wn, btype="low", output="sos")
        filtered = sosfiltfilt(sos, signal)
        # Pick evenly-spaced indices (nearest-sample decimation).
        indices = np.round(np.linspace(0, n_in - 1, n_out)).astype(int)
        return filtered[indices]
    else:
        # --- Upsampling: linear interpolation ----------------------------
        t_in = np.arange(n_in) / fs_in
        t_out = np.arange(n_out) / fs_out
        return np.interp(t_out, t_in, signal)


# ---------------------------------------------------------------------------
# Detrending
# ---------------------------------------------------------------------------

def detrend_signal(
    signal: np.ndarray,
    detrend_type: str = "linear",
) -> np.ndarray:
    """Remove slow baseline drift from a signal.

    Parameters
    ----------
    signal : np.ndarray
        1-D float array.
    detrend_type : str
        ``"linear"`` (remove best-fit line) or ``"constant"`` (remove
        mean).  Passed directly to :func:`scipy.signal.detrend`.

    Returns
    -------
    np.ndarray
        Detrended copy of the signal.

    Raises
    ------
    ValueError
        If *detrend_type* is not ``"linear"`` or ``"constant"``, or
        the signal is not 1-D.
    """
    allowed = {"linear", "constant"}
    if detrend_type not in allowed:
        raise ValueError(
            f"detrend_type must be one of {sorted(allowed)}; "
            f"got {detrend_type!r}."
        )
    if signal.ndim != 1:
        raise ValueError(
            f"Signal must be 1-D; got shape {signal.shape}."
        )
    return scipy_detrend(signal, type=detrend_type)


# ---------------------------------------------------------------------------
# Bandpass filter
# ---------------------------------------------------------------------------

def bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    order: int = 2,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter.

    Uses ``scipy.signal.butter(..., output="sos")`` for numerically
    stable filter design and ``scipy.signal.sosfiltfilt`` for zero-phase
    (forward-backward) filtering.

    Parameters
    ----------
    signal : np.ndarray
        1-D float array.
    fs : float
        Sampling rate (Hz).
    low_hz : float
        Lower cutoff frequency (Hz).  Must be > 0.
    high_hz : float
        Upper cutoff frequency (Hz).  Must be < Nyquist.
    order : int
        Filter order per pass.  The effective order is ``2 * order``
        because ``sosfiltfilt`` applies the filter twice.

    Returns
    -------
    np.ndarray
        Bandpass-filtered signal.

    Raises
    ------
    ValueError
        If cutoff frequencies are out of range or the signal is too
        short for the filter.
    """
    if fs <= 0:
        raise ValueError(f"Sampling rate must be positive; got {fs}.")
    if signal.ndim != 1:
        raise ValueError(
            f"Signal must be 1-D; got shape {signal.shape}."
        )

    nyq = fs / 2.0

    if low_hz <= 0:
        raise ValueError(
            f"Low cutoff must be positive; got {low_hz} Hz."
        )
    if high_hz >= nyq:
        raise ValueError(
            f"High cutoff ({high_hz} Hz) must be below Nyquist "
            f"({nyq} Hz) for fs={fs} Hz."
        )
    if low_hz >= high_hz:
        raise ValueError(
            f"Low cutoff ({low_hz} Hz) must be less than high cutoff "
            f"({high_hz} Hz)."
        )
    if order < 1:
        raise ValueError(f"Filter order must be >= 1; got {order}.")

    wn_low = low_hz / nyq
    wn_high = high_hz / nyq

    sos = butter(order, [wn_low, wn_high], btype="band", output="sos")

    # sosfiltfilt requires at least 3 * max(section_order) samples per
    # section to apply padding.  With N sections of order 2 each, the
    # minimum is 3 * 2 * n_sections = 6 * n_sections.  A bandpass of
    # order N yields N SOS sections.
    n_sections = sos.shape[0]
    min_samples = 3 * 2 * n_sections + 1
    if signal.size < min_samples:
        raise ValueError(
            f"Signal too short for bandpass filter: {signal.size} samples "
            f"< minimum {min_samples} required for order-{order} "
            f"Butterworth (sosfiltfilt padding)."
        )

    return sosfiltfilt(sos, signal)


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

def _resolve_hampel_half_window(config: RespBeltConfig, analysis_fs: float) -> int:
    """Convert the configured seconds-based Hampel half-window to samples.

    Shared by the rate path (:func:`preprocess_signal`) and the depth
    path (:func:`preprocess_signal_for_depth`) so the two cannot drift:
    the depth signal is the one that produces exported amplitudes, and
    it must be de-spiked with the window the user configured.
    """
    return max(1, int(round(float(config.hampel_window_sec) * float(analysis_fs))))


def preprocess_signal(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> PreprocessedSignal:
    """Run the complete preprocessing pipeline on a raw respiratory signal.

    Pipeline stages (in order):

    1. **Validate** -- check shape, length, sampling rate.
    2. **Replace NaN/Inf** -- linear interpolation for bad samples.
    3. **Resample** -- anti-alias + decimate to ``config.analysis_fs``
       (if ``config.resample`` is True and ``fs != config.analysis_fs``).
    4. **Detrend** -- remove baseline drift (if ``config.detrend``).
    5. **Hampel filter** -- suppress spikes (if ``config.hampel_enabled``).
    6. **Bandpass filter** -- restrict to the respiratory band.

    Parameters
    ----------
    signal : np.ndarray
        Raw 1-D respiratory belt signal.
    fs : float
        Sampling rate of the input signal (Hz).
    config : RespBeltConfig
        Processing configuration.

    Returns
    -------
    PreprocessedSignal
        Final signal and all intermediate results.

    Raises
    ------
    TypeError
        If *signal* is None or not array-like.
    ValueError
        If the signal is too short, contains no finite values, or
        filter parameters are invalid for the given sampling rate.
    """
    # ---- 1. Validate ----
    arr = validate_signal(signal, fs, name="respiratory belt signal")
    raw_signal = arr.copy()

    # ---- 2. Replace NaN/Inf ----
    pre_nan_mask = ~np.isfinite(arr)
    n_bad_before = int(np.sum(pre_nan_mask))
    arr = replace_nan_inf(arr)
    n_nan_replaced = n_bad_before

    # ---- 3. Resample ----
    was_resampled = False
    analysis_fs = fs
    nan_mask_post = pre_nan_mask
    if config.resample and abs(fs - config.analysis_fs) > 1e-9:
        arr = resample_signal(arr, fs, config.analysis_fs)
        # Resample the NaN mask to the analysis_fs grid via nearest-
        # neighbour mapping so per-window NaN-burden counts retain a
        # deterministic source-grid approximation after resampling. This is
        # provenance alignment, not exact reconstruction of missing duration.
        if pre_nan_mask.any():
            ratio = config.analysis_fs / fs
            new_n = arr.size
            src_idx = np.minimum(
                (np.arange(new_n) / ratio).astype(np.intp),
                pre_nan_mask.size - 1,
            )
            nan_mask_post = pre_nan_mask[src_idx]
        else:
            nan_mask_post = np.zeros(arr.size, dtype=bool)
        analysis_fs = config.analysis_fs
        was_resampled = True

    # ---- 4. Detrend ----
    if config.detrend:
        arr = detrend_signal(arr, detrend_type=config.detrend_type)
    detrended = arr.copy()

    # ---- 5. Hampel filter ----
    if config.hampel_enabled:
        half_window_samples = _resolve_hampel_half_window(config, analysis_fs)
        arr, outlier_mask = hampel_filter(
            arr,
            half_window=half_window_samples,
            threshold=config.hampel_threshold,
        )
        n_spikes = int(np.sum(outlier_mask))
    else:
        outlier_mask = np.zeros(arr.size, dtype=bool)
        n_spikes = 0

    # ---- 6. Bandpass filter ----
    # Validate that the configured band is compatible with the analysis
    # sampling rate before attempting to filter.
    nyq = analysis_fs / 2.0
    if config.filter_high_hz >= nyq:
        raise ValueError(
            f"Configured bandpass high cutoff ({config.filter_high_hz} Hz) "
            f"must be below the Nyquist frequency ({nyq} Hz) at the "
            f"analysis sampling rate ({analysis_fs} Hz).  Increase "
            f"analysis_fs or decrease filter_high_hz."
        )
    arr = bandpass_filter(
        arr,
        fs=analysis_fs,
        low_hz=config.filter_low_hz,
        high_hz=config.filter_high_hz,
        order=config.filter_order,
    )

    _pp = PreprocessedSignal(
        signal=arr,
        fs=analysis_fs,
        raw_signal=raw_signal,
        detrended=detrended,
        hampel_outlier_mask=outlier_mask,
        n_nan_replaced=n_nan_replaced,
        n_spikes_suppressed=n_spikes,
        was_resampled=was_resampled,
        original_nan_mask=(
            nan_mask_post if nan_mask_post.size == arr.size else None
        ),
    )
    return _pp


def preprocess_signal_for_depth(
    signal: np.ndarray,
    fs: float,
    config: RespBeltConfig,
) -> np.ndarray:
    """Lighter preprocessing pipeline tuned for amplitude extraction.

    The rate/detection pipeline applies a relatively tight bandpass
    (0.05-1.0 Hz default) that is good for peak timing but attenuates
    the excursion envelope that breath amplitude depends on.  This
    function produces a companion signal for depth extraction only:

    1. Replace NaN/Inf with linear interpolation
    2. (Optional) resample to analysis_fs -- same as the rate path
       for shape compatibility with peak indices
    3. Detrend (always, to remove DC/baseline)
    4. (Optional) Hampel spike suppression -- OFF by default
    5. Low-pass filter at ``config.depth_filter_high_hz`` (1.5 Hz by
       default).  If ``config.depth_filter_low_hz > 0`` a bandpass is
       applied instead of a pure low-pass.

    The returned signal is aligned SAMPLE-FOR-SAMPLE with the rate
    signal returned by :func:`preprocess_signal` (same resampling
    policy, same length) so peak/trough indices produced from the
    rate signal can be used directly to index the depth signal.

    Parameters
    ----------
    signal : np.ndarray
        Raw 1-D respiratory belt signal (same array passed to
        ``preprocess_signal``).
    fs : float
        Sampling rate of the input signal (Hz).
    config : RespBeltConfig
        Processing configuration.

    Returns
    -------
    np.ndarray
        Depth-preprocessed signal aligned with the rate signal.
    """
    arr = validate_signal(signal, fs, name="respiratory belt signal (depth path)")
    arr = replace_nan_inf(arr)

    # Same resampling policy as the rate path so peak/trough indices
    # from the rate signal are valid indices for the depth signal.
    analysis_fs = fs
    if config.resample and abs(fs - config.analysis_fs) > 1e-9:
        arr = resample_signal(arr, fs, config.analysis_fs)
        analysis_fs = config.analysis_fs

    # Always detrend the depth signal -- baseline drift distorts
    # amplitudes directly.
    if config.detrend:
        arr = detrend_signal(arr, detrend_type=config.detrend_type)

    if config.depth_hampel_enabled:
        arr, _ = hampel_filter(
            arr,
            half_window=_resolve_hampel_half_window(config, analysis_fs),
            threshold=config.hampel_threshold,
        )

    # Low-pass (or bandpass when depth_filter_low_hz > 0) with the
    # depth-specific cutoffs.  Default 1.5 Hz lowpass preserves
    # breath-shape content up to ~90 br/min while rejecting higher
    # motion / piezo-rail artifacts.
    nyq = analysis_fs / 2.0
    high_hz = float(config.depth_filter_high_hz)
    low_hz = float(config.depth_filter_low_hz)
    if high_hz <= 0 or high_hz >= nyq:
        raise ValueError(
            f"depth_filter_high_hz ({high_hz}) must be in (0, Nyquist) "
            f"at analysis_fs={analysis_fs} Hz (Nyquist={nyq})."
        )
    if low_hz < 0:
        raise ValueError(f"depth_filter_low_hz must be >= 0, got {low_hz}")
    if low_hz >= high_hz:
        raise ValueError(
            f"depth_filter_low_hz ({low_hz}) must be < "
            f"depth_filter_high_hz ({high_hz})"
        )

    if low_hz > 0:
        arr = bandpass_filter(
            arr,
            fs=analysis_fs,
            low_hz=low_hz,
            high_hz=high_hz,
            order=config.filter_order,
        )
    else:
        # Pure low-pass: use scipy butter directly.  Order kept the
        # same as the main bandpass for consistency.
        wn = high_hz / nyq
        sos = butter(config.filter_order, wn, btype="low", output="sos")
        arr = sosfiltfilt(sos, arr)

    return arr
