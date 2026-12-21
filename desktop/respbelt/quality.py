"""
Signal quality assessment for respbelt.

Computes composite SQI, confidence, and structured artifact flags.
Quality is explicit --- the package prefers honest missingness over
false precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from respbelt.config import RespBeltConfig
from respbelt.models import ArtifactFlags


# ---------------------------------------------------------------------------
# Quality components
# ---------------------------------------------------------------------------

@dataclass
class QualityComponents:
    """Individual SQI sub-scores (each in [0, 1], 1 = good)."""

    flatline_score: float = 1.0
    clipping_score: float = 1.0
    band_power_score: float = 1.0
    morphology_score: float = 1.0
    rate_plausibility_score: float = 1.0
    estimator_agreement_score: float = 1.0
    breath_count_score: float = 1.0
    missing_data_score: float = 1.0
    motion_score: float = 1.0


# ---------------------------------------------------------------------------
# Sub-score computers
# ---------------------------------------------------------------------------

def _flatline_score(
    signal: np.ndarray,
    threshold_frac: float,
    session_var: float,
) -> float:
    """1.0 if no flatline; 0.0 if variance < threshold_frac * session_var."""
    if session_var < 1e-15:
        return 0.0
    win_var = float(np.var(signal))
    ratio = win_var / session_var
    if ratio < threshold_frac:
        return 0.0
    if ratio < threshold_frac * 5:
        return float(np.clip((ratio - threshold_frac) / (threshold_frac * 4), 0.0, 1.0))
    return 1.0


def _clipping_score(
    signal: np.ndarray,
    quantile: float,
) -> float:
    """Detect near-rail samples.  1.0 = no clipping."""
    n = len(signal)
    if n == 0:
        return 0.0
    sig_range = float(np.ptp(signal))
    if sig_range < 1e-15:
        return 0.0
    lo = float(np.min(signal))
    hi = float(np.max(signal))
    margin = sig_range * quantile
    n_clipped = int(np.sum((signal <= lo + margin) | (signal >= hi - margin)))
    frac = n_clipped / n
    # Continuous: 0% clipped → 1.0, 10% clipped → 0.0
    return float(np.clip(1.0 - frac / 0.10, 0.0, 1.0))


def _band_power_score(
    signal: np.ndarray,
    fs: float,
    low_hz: float,
    high_hz: float,
    min_fraction: float,
    welch_segment_sec: float = 15.0,
) -> float:
    """Fraction of total power in the respiratory band.  1.0 = concentrated.

    ``welch_segment_sec`` overrides the legacy hardcoded 15-second
    window so band-power SQI and the FD RR estimator (which uses
    ``config.welch_segment_sec``) operate on the same PSD.  The two
    were inconsistent, biasing SQI vs RR conclusions.
    """
    n = len(signal)
    nperseg = min(n, int(fs * welch_segment_sec))
    if nperseg < 8:
        return 0.0
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    total = float(np.trapezoid(psd, freqs))
    if total < 1e-30:
        return 0.0
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    band = float(np.trapezoid(psd[mask], freqs[mask]))
    frac = band / total
    if frac < min_fraction:
        return 0.0
    # Linear ramp from min_fraction to 0.7
    return float(np.clip((frac - min_fraction) / (0.7 - min_fraction), 0.0, 1.0))


def _morphology_score(
    signal: np.ndarray,
    peak_indices: np.ndarray,
    trough_indices: np.ndarray,
    sigh_mask: np.ndarray | None = None,
) -> float:
    """Compute a heuristic amplitude-consistency morphology score.

    When ``sigh_mask`` is supplied (one bool per peak in
    ``peak_indices`` order), heuristic sigh candidates are excluded from the
    CV calculation and remaining dispersion is measured via MAD instead of
    SD. Thus the score is conditional on the candidate rule and can be higher
    than an all-breath amplitude-consistency score. A value of 1.0 is the
    maximum of this software formula, not validated proof of waveform quality
    or physiological regularity. When ``sigh_mask`` is None the legacy SD/mean
    CV is preserved for backwards compatibility.
    """
    if len(peak_indices) < 2 or len(trough_indices) < 1:
        return 0.0
    # Compute amplitudes (ordered to match peak_indices for sigh_mask alignment).
    amplitudes: list[float] = []
    keep_mask: list[bool] = []
    for i, pk in enumerate(peak_indices):
        preceding = trough_indices[trough_indices < pk]
        if len(preceding) == 0:
            keep_mask.append(False)
            continue
        tr = preceding[-1]
        amp = signal[pk] - signal[tr]
        if amp > 0:
            amplitudes.append(amp)
            keep_mask.append(True)
        else:
            keep_mask.append(False)
    if len(amplitudes) < 2:
        return 0.0
    amps = np.array(amplitudes)

    if sigh_mask is not None and len(sigh_mask) == len(peak_indices):
        # Re-derive a non-sigh subset of amps (keep_mask aligned).
        kept_sighs = np.array(
            [bool(sigh_mask[i]) for i, kept in enumerate(keep_mask) if kept],
            dtype=bool,
        )
        non_sigh = amps[~kept_sighs] if kept_sighs.any() else amps
        if non_sigh.size >= 2:
            mu = float(np.median(non_sigh))
            mad = float(
                np.median(np.abs(non_sigh - mu)) * 1.4826  # consistency to std
            )
            cv = mad / mu if mu > 1e-15 else 1.0
        else:
            cv = float(np.std(amps, ddof=1) / np.mean(amps)) if np.mean(amps) > 1e-15 else 1.0
    else:
        cv = float(np.std(amps, ddof=1) / np.mean(amps)) if np.mean(amps) > 1e-15 else 1.0
    # CV < 0.2 → excellent (1.0), CV > 0.8 → poor (0.0)
    return float(np.clip(1.0 - (cv - 0.2) / 0.6, 0.0, 1.0))


def _rate_plausibility_score(
    rr_td: float,
    rr_fd: float,
    rr_xcorr: float,
    rr_min: float,
    rr_max: float,
) -> float:
    """Score based on whether estimated rates fall in physiological bounds."""
    scores = []
    for rr in (rr_td, rr_fd, rr_xcorr):
        if np.isnan(rr):
            scores.append(0.3)  # uncertain but not zero
        elif rr_min <= rr <= rr_max:
            scores.append(1.0)
        else:
            # How far outside the range?
            dist = min(abs(rr - rr_min), abs(rr - rr_max))
            scores.append(float(np.clip(1.0 - dist / 10.0, 0.0, 0.5)))
    return float(np.mean(scores))


def _estimator_agreement_score(
    rr_td: float,
    rr_fd: float,
    rr_xcorr: float,
    max_disagreement: float,
) -> float:
    """Score based on agreement between RR estimators.  1.0 = agree."""
    valid = [r for r in (rr_td, rr_fd, rr_xcorr) if np.isfinite(r)]
    if len(valid) < 2:
        return 0.5  # can't assess agreement
    spread = float(np.ptp(valid))
    if spread <= max_disagreement * 0.5:
        return 1.0
    if spread >= max_disagreement * 2:
        return 0.0
    return float(np.clip(1.0 - (spread - max_disagreement * 0.5) / (max_disagreement * 1.5), 0.0, 1.0))


def _breath_count_score(
    n_breaths: int,
    window_sec: float,
    rr_min_bpm: float,
) -> float:
    """Score based on whether enough breaths were found."""
    expected_min = max(1, int(window_sec * rr_min_bpm / 60.0))
    if n_breaths >= expected_min:
        return 1.0
    if n_breaths == 0:
        return 0.0
    return float(n_breaths / expected_min)


def _motion_score_from_signal(
    signal: np.ndarray,
    fs: float,
    filter_high_hz: float,
    welch_segment_sec: float = 15.0,
) -> float:
    """Estimate motion-artifact contamination from belt-signal HF energy.

    Mechanical motion produces broadband high-frequency content above the
    respiratory band; clean breathing has its energy concentrated at
    sub-Hz frequencies.  We measure the fraction of total power above
    ``filter_high_hz * 2`` (well above the breathing band, well below
    Nyquist for typical fs) and map it to a [0, 1] score where 1 = clean
    (no HF energy) and 0 = saturated with HF (heavy motion).

    This replaces the historical ``motion = 1.0`` placeholder that left
    the AMBULATORY motion_penalty_weight unable to fire.  It is a
    signal-derived proxy, not a true accelerometer measurement -- when
    a true accelerometer feed is later wired in, this can be replaced.
    """
    n = len(signal)
    if n < 16 or fs <= 0:
        return 1.0
    # Need enough headroom above filter_high_hz; if the filter cutoff is
    # already near Nyquist there's no HF band to measure.
    nyq = fs / 2.0
    hf_cutoff = filter_high_hz * 2.0
    if hf_cutoff >= nyq * 0.95:
        return 1.0
    nperseg = min(n, int(fs * welch_segment_sec))
    if nperseg < 8:
        return 1.0
    freqs, psd = welch(signal, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
    total = float(np.trapezoid(psd, freqs))
    if total < 1e-30:
        return 1.0  # flatline -- handled by flatline_score
    hf_mask = freqs >= hf_cutoff
    if not hf_mask.any():
        return 1.0
    hf = float(np.trapezoid(psd[hf_mask], freqs[hf_mask]))
    hf_frac = hf / total
    # 5% HF: clean (motion=1.0); 30% HF: heavily motion-contaminated (motion=0.0)
    return float(np.clip(1.0 - (hf_frac - 0.05) / 0.25, 0.0, 1.0))


def _missing_data_score(
    signal: np.ndarray,
    original_n_nan: int,
    total_samples: int | None = None,
) -> float:
    """Score based on fraction of originally-missing data.

    ``original_n_nan`` and ``total_samples`` must describe the same scope:
    normally one analysis window, or the whole session only when a caller
    lacks a per-window missingness mask.
    """
    denominator = len(signal) if total_samples is None else int(total_samples)
    if denominator <= 0:
        return 0.0
    frac_good = (denominator - int(original_n_nan)) / denominator
    return float(np.clip(frac_good, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Composite quality
# ---------------------------------------------------------------------------

def compute_quality(
    signal_window: np.ndarray,
    fs: float,
    config: RespBeltConfig,
    *,
    peak_indices: np.ndarray,
    trough_indices: np.ndarray,
    rr_td: float = float("nan"),
    rr_fd: float = float("nan"),
    rr_xcorr: float = float("nan"),
    n_breaths: int = 0,
    session_variance: float = 1.0,
    n_nan_replaced: int = 0,
    missingness_total_samples: int | None = None,
    sigh_mask: np.ndarray | None = None,
) -> tuple[float, float, ArtifactFlags, QualityComponents]:
    """Compute SQI, confidence, and artifact flags for one analysis window.

    Parameters
    ----------
    signal_window : ndarray
        Filtered signal segment for this window.
    fs : float
        Sampling rate.
    config : RespBeltConfig
        Processing configuration.
    peak_indices, trough_indices : ndarray
        Detected peaks/troughs within this window (indices relative to window start).
    rr_td, rr_fd, rr_xcorr : float
        RR estimates from each method (NaN if unavailable).
    n_breaths : int
        Number of detected breaths in the window.
    session_variance : float
        Variance of the full session signal (for flatline comparison).
    n_nan_replaced : int
        Number of NaN values that were interpolated in the missingness scope.
    missingness_total_samples : int, optional
        Total sample count for the same scope as ``n_nan_replaced``. For
        per-window quality this is the window length.

    Returns
    -------
    sqi : float
        Composite signal quality index in [0, 1].
    confidence : float
        Output confidence in [0, 1].
    artifact_flags : ArtifactFlags
        Structured artifact indicators.
    components : QualityComponents
        Individual sub-scores for diagnostics.
    """
    # Compute sub-scores
    flat = _flatline_score(signal_window, config.flatline_var_threshold, session_variance)
    clip = _clipping_score(signal_window, config.clipping_quantile)
    band = _band_power_score(
        signal_window, fs, config.filter_low_hz, config.filter_high_hz,
        config.band_power_min_fraction,
        welch_segment_sec=config.welch_segment_sec,
    )
    morph = _morphology_score(
        signal_window, peak_indices, trough_indices,
        sigh_mask=sigh_mask,
    )
    rate = _rate_plausibility_score(
        rr_td, rr_fd, rr_xcorr, config.rr_min_bpm, config.rr_max_bpm,
    )
    agree = _estimator_agreement_score(
        rr_td, rr_fd, rr_xcorr, config.estimator_disagreement_bpm,
    )
    breath = _breath_count_score(n_breaths, config.window_sec, config.rr_min_bpm)
    missing = _missing_data_score(
        signal_window, n_nan_replaced,
        total_samples=missingness_total_samples,
    )
    # Motion score: signal-derived proxy from belt-signal HF energy
    # (see _motion_score_from_signal).  Replaces the historical
    # placeholder=1.0 that left the AMBULATORY motion_penalty_weight
    # unable to fire.  When a true accelerometer feed is wired in,
    # this can be augmented or replaced.
    motion = _motion_score_from_signal(
        signal_window, fs, config.filter_high_hz,
        welch_segment_sec=config.welch_segment_sec,
    )

    components = QualityComponents(
        flatline_score=flat,
        clipping_score=clip,
        band_power_score=band,
        morphology_score=morph,
        rate_plausibility_score=rate,
        estimator_agreement_score=agree,
        breath_count_score=breath,
        missing_data_score=missing,
        motion_score=motion,
    )

    # Composite SQI: weighted average
    weights = {
        "flatline": 0.15,
        "clipping": 0.10,
        "band_power": 0.20,
        "morphology": 0.15,
        "rate_plausibility": 0.10,
        "estimator_agreement": 0.10,
        "breath_count": 0.10,
        "missing_data": 0.05,
        "motion": 0.05,
    }
    scores = [
        flat, clip, band, morph, rate, agree, breath, missing, motion,
    ]
    w = list(weights.values())
    sqi = float(np.dot(w, scores))

    # Artifact flags
    flags = ArtifactFlags(
        flatline=(flat < 0.3),
        clipping=(clip < 0.5),
        low_band_power=(band < 0.3),
        high_motion=(motion < 0.5),
        inconsistent_morphology=(morph < 0.3),
        implausible_rate=(rate < 0.5),
        estimator_disagreement=(agree < 0.3),
        too_few_breaths=(breath < 0.5),
        missing_data=(missing < 0.7),
    )

    # Motion penalty for piezo/ambulatory
    from respbelt.config import BeltKind
    if config.belt_kind in (BeltKind.PIEZO, BeltKind.PVDF, BeltKind.UNKNOWN):
        sqi *= (1.0 - config.motion_penalty_weight * (1.0 - motion))

    # Confidence: SQI modulated by estimator agreement and breath count
    confidence = sqi * 0.6 + agree * 0.2 + breath * 0.2

    # Clamp
    sqi = float(np.clip(sqi, 0.0, 1.0))
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return sqi, confidence, flags, components
