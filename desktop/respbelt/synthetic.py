"""
Synthetic respiratory signal generators for testing and examples.

Each generator returns the raw signal, ground-truth respiratory rate
(per sample or per breath), ground-truth breath timings, and labels for
any injected artifacts or events.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class SyntheticResult:
    """Output of a synthetic signal generator.

    Attributes
    ----------
    signal : ndarray
        Raw synthetic respiratory signal.
    fs : float
        Sampling rate (Hz).
    ground_truth_rr_bpm : ndarray
        Per-sample instantaneous ground-truth respiratory rate (breaths/min).
    breath_peak_times_sec : ndarray
        Ground-truth peak (inspiration maximum) times in seconds.
    breath_trough_times_sec : ndarray
        Ground-truth trough (end-expiration) times in seconds.
    labels : list of dict
        Per-event labels with keys ``start_sec``, ``end_sec``, ``type``.
    duration_sec : float
        Total signal duration.
    metadata : dict
        Generator parameters.
    """

    signal: np.ndarray
    fs: float
    ground_truth_rr_bpm: np.ndarray
    breath_peak_times_sec: np.ndarray
    breath_trough_times_sec: np.ndarray
    labels: List[Dict[str, object]] = field(default_factory=list)
    duration_sec: float = 0.0
    metadata: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core breath waveform
# ---------------------------------------------------------------------------

def _asymmetric_breath(
    n_samples: int,
    insp_frac: float = 0.4,
) -> np.ndarray:
    """One breath cycle with asymmetric inspiration / expiration.

    Parameters
    ----------
    n_samples : int
        Total samples for one breath.
    insp_frac : float
        Fraction of the cycle spent on inspiration (0 < frac < 1).
    """
    insp_n = max(1, int(n_samples * insp_frac))
    exp_n = n_samples - insp_n
    # Inspiration: rising half-sinusoid
    insp = np.sin(np.linspace(0, np.pi / 2, insp_n))
    # Expiration: falling sinusoid (slower decay)
    exp = np.cos(np.linspace(0, np.pi / 2, exp_n))
    return np.concatenate([insp, exp])


# ---------------------------------------------------------------------------
# Public generators
# ---------------------------------------------------------------------------

def generate_regular(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amplitude: float = 1.0,
    insp_frac: float = 0.4,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Regular sinusoid-like breathing at a constant rate.

    Parameters
    ----------
    duration_sec : float
        Signal duration.
    fs : float
        Sampling rate.
    rr_bpm : float
        Constant respiratory rate (breaths/min).
    amplitude : float
        Peak-to-trough amplitude.
    insp_frac : float
        Fraction of the cycle for inspiration.
    noise_std : float
        Additive Gaussian noise standard deviation.
    rng_seed : int
        Random seed for reproducibility.
    """
    rng = np.random.default_rng(rng_seed)
    n_total = int(duration_sec * fs)
    period_samples = int(fs * 60.0 / rr_bpm)

    signal = np.zeros(n_total)
    peak_times: List[float] = []
    trough_times: List[float] = []
    pos = 0

    while pos + period_samples <= n_total:
        breath = _asymmetric_breath(period_samples, insp_frac) * amplitude
        signal[pos : pos + period_samples] = breath
        insp_n = max(1, int(period_samples * insp_frac))
        peak_times.append((pos + insp_n) / fs)
        trough_times.append(pos / fs)
        pos += period_samples

    # Fill remainder
    if pos < n_total:
        rem = n_total - pos
        breath = _asymmetric_breath(period_samples, insp_frac) * amplitude
        signal[pos : pos + rem] = breath[:rem]

    signal += rng.normal(0, noise_std, n_total)

    gt_rr = np.full(n_total, rr_bpm)

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=gt_rr,
        breath_peak_times_sec=np.array(peak_times),
        breath_trough_times_sec=np.array(trough_times),
        duration_sec=duration_sec,
        metadata={"generator": "regular", "rr_bpm": rr_bpm, "amplitude": amplitude},
    )


def generate_rate_drift(
    duration_sec: float = 180.0,
    fs: float = 50.0,
    rr_start_bpm: float = 12.0,
    rr_end_bpm: float = 20.0,
    amplitude: float = 1.0,
    insp_frac: float = 0.4,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Breathing with linearly drifting rate."""
    rng = np.random.default_rng(rng_seed)
    n_total = int(duration_sec * fs)
    signal = np.zeros(n_total)
    gt_rr = np.zeros(n_total)
    peak_times: List[float] = []
    trough_times: List[float] = []
    pos = 0

    while pos < n_total:
        frac = pos / n_total
        rr = rr_start_bpm + (rr_end_bpm - rr_start_bpm) * frac
        period = int(fs * 60.0 / rr)
        if period < 4:
            break
        end = min(pos + period, n_total)
        actual_len = end - pos
        breath = _asymmetric_breath(period, insp_frac) * amplitude
        signal[pos:end] = breath[:actual_len]
        gt_rr[pos:end] = rr
        insp_n = max(1, int(period * insp_frac))
        if pos + insp_n < n_total:
            peak_times.append((pos + insp_n) / fs)
        trough_times.append(pos / fs)
        pos = end

    signal += rng.normal(0, noise_std, n_total)

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=gt_rr,
        breath_peak_times_sec=np.array(peak_times),
        breath_trough_times_sec=np.array(trough_times),
        duration_sec=duration_sec,
        metadata={
            "generator": "rate_drift",
            "rr_start_bpm": rr_start_bpm,
            "rr_end_bpm": rr_end_bpm,
        },
    )


def generate_amplitude_drift(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amp_start: float = 1.0,
    amp_end: float = 0.3,
    insp_frac: float = 0.4,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Constant rate, linearly drifting amplitude (shallow → deep or vice versa)."""
    rng = np.random.default_rng(rng_seed)
    n_total = int(duration_sec * fs)
    period = int(fs * 60.0 / rr_bpm)
    signal = np.zeros(n_total)
    peak_times: List[float] = []
    trough_times: List[float] = []
    pos = 0

    while pos + period <= n_total:
        frac = pos / n_total
        amp = amp_start + (amp_end - amp_start) * frac
        breath = _asymmetric_breath(period, insp_frac) * amp
        signal[pos : pos + period] = breath
        insp_n = max(1, int(period * insp_frac))
        peak_times.append((pos + insp_n) / fs)
        trough_times.append(pos / fs)
        pos += period

    signal += rng.normal(0, noise_std, n_total)

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=np.full(n_total, rr_bpm),
        breath_peak_times_sec=np.array(peak_times),
        breath_trough_times_sec=np.array(trough_times),
        duration_sec=duration_sec,
        metadata={
            "generator": "amplitude_drift",
            "amp_start": amp_start,
            "amp_end": amp_end,
        },
    )


def generate_baseline_drift(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amplitude: float = 1.0,
    drift_amplitude: float = 2.0,
    drift_freq_hz: float = 0.005,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Breathing with slow baseline drift (simulates posture shift, etc.)."""
    base = generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )
    n = len(base.signal)
    t = np.arange(n) / fs
    drift = drift_amplitude * np.sin(2 * np.pi * drift_freq_hz * t)
    signal = base.signal + drift

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=base.ground_truth_rr_bpm,
        breath_peak_times_sec=base.breath_peak_times_sec,
        breath_trough_times_sec=base.breath_trough_times_sec,
        labels=[{"start_sec": 0.0, "end_sec": duration_sec, "type": "baseline_drift"}],
        duration_sec=duration_sec,
        metadata={
            "generator": "baseline_drift",
            "drift_amplitude": drift_amplitude,
            "drift_freq_hz": drift_freq_hz,
        },
    )


def generate_with_spikes(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amplitude: float = 1.0,
    n_spikes: int = 5,
    spike_amplitude: float = 5.0,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Regular breathing with isolated artifact spikes."""
    rng = np.random.default_rng(rng_seed)
    base = generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )
    signal = base.signal.copy()
    n = len(signal)
    labels: List[Dict[str, object]] = []

    spike_positions = rng.choice(n, size=min(n_spikes, n), replace=False)
    for pos in spike_positions:
        sign = rng.choice([-1, 1])
        signal[pos] += sign * spike_amplitude
        labels.append({
            "start_sec": pos / fs,
            "end_sec": pos / fs,
            "type": "spike",
        })

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=base.ground_truth_rr_bpm,
        breath_peak_times_sec=base.breath_peak_times_sec,
        breath_trough_times_sec=base.breath_trough_times_sec,
        labels=labels,
        duration_sec=duration_sec,
        metadata={"generator": "with_spikes", "n_spikes": n_spikes},
    )


def generate_with_motion_burst(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amplitude: float = 1.0,
    burst_start_sec: float = 40.0,
    burst_duration_sec: float = 10.0,
    burst_amplitude: float = 3.0,
    burst_freq_hz: float = 3.0,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Regular breathing with a motion artifact burst."""
    rng = np.random.default_rng(rng_seed)
    base = generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )
    signal = base.signal.copy()
    n = len(signal)

    burst_start = int(burst_start_sec * fs)
    burst_end = min(int((burst_start_sec + burst_duration_sec) * fs), n)
    t_burst = np.arange(burst_end - burst_start) / fs
    motion = burst_amplitude * np.sin(2 * np.pi * burst_freq_hz * t_burst)
    motion += rng.normal(0, burst_amplitude * 0.3, len(t_burst))
    signal[burst_start:burst_end] += motion

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=base.ground_truth_rr_bpm,
        breath_peak_times_sec=base.breath_peak_times_sec,
        breath_trough_times_sec=base.breath_trough_times_sec,
        labels=[{
            "start_sec": burst_start_sec,
            "end_sec": burst_start_sec + burst_duration_sec,
            "type": "motion_burst",
        }],
        duration_sec=duration_sec,
        metadata={"generator": "with_motion_burst"},
    )


def generate_apnea(
    duration_sec: float = 180.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    amplitude: float = 1.0,
    apnea_start_sec: float = 60.0,
    apnea_duration_sec: float = 20.0,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Breathing with an apnea gap (signal goes near-flat)."""
    base = generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )
    rng = np.random.default_rng(rng_seed + 1)
    signal = base.signal.copy()
    n = len(signal)

    ap_start = int(apnea_start_sec * fs)
    ap_end = min(int((apnea_start_sec + apnea_duration_sec) * fs), n)
    # Fade to near-zero with tiny residual noise
    signal[ap_start:ap_end] = rng.normal(0, noise_std * 0.5, ap_end - ap_start)

    gt_rr = base.ground_truth_rr_bpm.copy()
    gt_rr[ap_start:ap_end] = 0.0  # No breaths during apnea

    # Filter out peaks in the apnea window
    apnea_mask = (base.breath_peak_times_sec >= apnea_start_sec) & (
        base.breath_peak_times_sec <= apnea_start_sec + apnea_duration_sec
    )
    peak_times = base.breath_peak_times_sec[~apnea_mask]

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=gt_rr,
        breath_peak_times_sec=peak_times,
        breath_trough_times_sec=base.breath_trough_times_sec,
        labels=[{
            "start_sec": apnea_start_sec,
            "end_sec": apnea_start_sec + apnea_duration_sec,
            "type": "apnea",
        }],
        duration_sec=duration_sec,
        metadata={"generator": "apnea"},
    )


def generate_irregular(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_mean_bpm: float = 15.0,
    rr_std_bpm: float = 3.0,
    amp_mean: float = 1.0,
    amp_std: float = 0.3,
    noise_std: float = 0.03,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Irregular breathing: per-breath rate and amplitude jitter."""
    rng = np.random.default_rng(rng_seed)
    n_total = int(duration_sec * fs)
    signal = np.zeros(n_total)
    gt_rr = np.zeros(n_total)
    peak_times: List[float] = []
    trough_times: List[float] = []
    pos = 0

    while pos < n_total:
        rr = max(4.0, rng.normal(rr_mean_bpm, rr_std_bpm))
        amp = max(0.1, rng.normal(amp_mean, amp_std))
        period = int(fs * 60.0 / rr)
        if period < 4:
            break
        end = min(pos + period, n_total)
        actual_len = end - pos
        insp_frac = np.clip(rng.normal(0.4, 0.05), 0.25, 0.55)
        breath = _asymmetric_breath(period, insp_frac) * amp
        signal[pos:end] = breath[:actual_len]
        gt_rr[pos:end] = rr
        insp_n = max(1, int(period * insp_frac))
        if pos + insp_n < n_total:
            peak_times.append((pos + insp_n) / fs)
        trough_times.append(pos / fs)
        pos = end

    signal += rng.normal(0, noise_std, n_total)

    return SyntheticResult(
        signal=signal,
        fs=fs,
        ground_truth_rr_bpm=gt_rr,
        breath_peak_times_sec=np.array(peak_times),
        breath_trough_times_sec=np.array(trough_times),
        duration_sec=duration_sec,
        metadata={"generator": "irregular", "rr_mean_bpm": rr_mean_bpm},
    )


def generate_dual_rip(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    thorax_amplitude: float = 0.8,
    abdomen_amplitude: float = 1.0,
    phase_lag_deg: float = 15.0,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> Tuple[SyntheticResult, SyntheticResult]:
    """Dual-RIP signals: thorax and abdomen with a phase lag.

    Returns
    -------
    thorax_result, abdomen_result : SyntheticResult
        Separate results for each channel.  The abdomen is the reference
        (zero phase); the thorax leads or lags by *phase_lag_deg*.
    """
    # Generate abdomen as reference
    abd = generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=abdomen_amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )

    # Thorax: same rate, shifted phase
    period_samples = int(fs * 60.0 / rr_bpm)
    lag_samples = int(period_samples * phase_lag_deg / 360.0)

    thorax_signal = np.zeros_like(abd.signal)
    # Shift and rescale
    if lag_samples >= 0:
        thorax_signal[lag_samples:] = abd.signal[: len(abd.signal) - lag_samples]
        thorax_signal[:lag_samples] = abd.signal[0]
    else:
        alag = abs(lag_samples)
        thorax_signal[: len(abd.signal) - alag] = abd.signal[alag:]

    # Rescale thorax
    thorax_signal = thorax_signal * (thorax_amplitude / abdomen_amplitude)

    # Add independent noise
    rng = np.random.default_rng(rng_seed + 100)
    thorax_signal += rng.normal(0, noise_std, len(thorax_signal))

    thorax = SyntheticResult(
        signal=thorax_signal,
        fs=fs,
        ground_truth_rr_bpm=abd.ground_truth_rr_bpm.copy(),
        breath_peak_times_sec=abd.breath_peak_times_sec + lag_samples / fs,
        breath_trough_times_sec=abd.breath_trough_times_sec + lag_samples / fs,
        duration_sec=duration_sec,
        metadata={
            "generator": "dual_rip_thorax",
            "phase_lag_deg": phase_lag_deg,
            "amplitude": thorax_amplitude,
        },
    )

    return thorax, abd


def generate_paradoxical(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 15.0,
    thorax_amplitude: float = 0.8,
    abdomen_amplitude: float = 1.0,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> Tuple[SyntheticResult, SyntheticResult]:
    """Dual-RIP with paradoxical pattern (thorax inverted vs abdomen)."""
    return generate_dual_rip(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        thorax_amplitude=thorax_amplitude,
        abdomen_amplitude=abdomen_amplitude,
        phase_lag_deg=180.0,  # Anti-phase = paradoxical
        noise_std=noise_std,
        rng_seed=rng_seed,
    )


def generate_shallow_breathing(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 20.0,
    amplitude: float = 0.15,
    noise_std: float = 0.03,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Shallow rapid breathing with low amplitude."""
    return generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )


def generate_deep_breathing(
    duration_sec: float = 120.0,
    fs: float = 50.0,
    rr_bpm: float = 6.0,
    amplitude: float = 3.0,
    insp_frac: float = 0.45,
    noise_std: float = 0.02,
    rng_seed: int = 42,
) -> SyntheticResult:
    """Deep slow breathing with large amplitude."""
    return generate_regular(
        duration_sec=duration_sec,
        fs=fs,
        rr_bpm=rr_bpm,
        amplitude=amplitude,
        insp_frac=insp_frac,
        noise_std=noise_std,
        rng_seed=rng_seed,
    )
