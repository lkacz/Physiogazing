"""Screen a single, uniformly sampled ECG block for heart rate.

The detector adapts the dual moving-average QRS energy approach of Elgendi
(https://doi.org/10.1371/journal.pone.0073557). Beat morphology checks draw on
the template matching approach of Orphanidou et al.
(https://doi.org/10.1109/JBHI.2014.2338351). The thresholds below are local
review heuristics. Validate the detections on the target study's waveforms.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt


def _detect_run(raw: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Return native QRS apex indices and morphology checks within a finite run."""
    empty = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    if len(raw) < fs or np.max(raw) == np.min(raw):
        return empty
    # Anti-alias before reducing high-rate channels for detection (1 kHz to 250 Hz).
    # Refine the peaks on the original samples afterwards.
    step = max(1, int(fs // 250))
    rate = fs / step
    x = resample_poly(raw, 1, step, padtype="line") if step > 1 else raw
    sos = butter(2, [8, 20], btype="bandpass", fs=rate, output="sos")
    energy = np.square(sosfiltfilt(sos, x))
    short = uniform_filter1d(energy, round(0.080 * rate))
    long = uniform_filter1d(energy, round(0.620 * rate))
    # Set a robust local floor from per-second energy maxima. This adapts to
    # amplitude changes without letting a short motion burst dominate the run.
    width = round(rate)
    strongest = np.maximum.reduceat(short, np.arange(0, len(short), width))
    floor = median_filter(strongest, size=11, mode="reflect")
    candidates, _ = find_peaks(short, distance=round(0.275 * rate))
    reference = floor[candidates // width]
    keep = (short[candidates] > 2.5 * long[candidates]) & (short[candidates] > 0.12 * reference)
    centers = candidates[keep] * step
    margin = int(np.ceil(0.13 * fs))
    centers = centers[(centers >= margin) & (centers < len(raw) - margin)]
    if not len(centers):
        return empty

    radius = round(0.050 * fs)
    windows = raw[centers[:, None] + np.arange(-radius, radius + 1)]
    centered = windows - np.median(windows, axis=1, keepdims=True)
    # A biphasic QRS can have R and S extrema of similar size. Choose one
    # polarity for the run so successive beats do not jump between them.
    upward = np.median(centered.max(axis=1) + centered.min(axis=1)) >= 0
    apex = np.argmax(centered, axis=1) if upward else np.argmin(centered, axis=1)
    peaks = centers + apex - radius
    # Compare locally centred, unit-length QRS shapes with the record's median
    # shape. The dominant extremum may be positive or negative.
    offsets = np.rint(np.linspace(-0.075, 0.075, 39) * fs).astype(int)
    shapes = raw[peaks[:, None] + offsets].astype(float)
    shapes -= shapes.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(shapes, axis=1, keepdims=True)
    shapes /= np.where(norms > 0, norms, 1)
    template = np.median(shapes, axis=0)
    correlation = np.sum(shapes * template, axis=1) / max(np.linalg.norm(template), 1e-12)
    return peaks, correlation >= 0.60


def analyze_ecg(ecg: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """Detect QRS candidates and screen the interval ending at each candidate.

    All times are relative to the record start. The first peak in each finite
    run has no incoming interval. Invalid intervals remain visible, with NaN HR.
    No intervals bridge record boundaries or nonfinite samples.
    """
    fs = float(fs)
    raw = np.asarray(ecg)
    if not np.isfinite(fs) or fs < 100:
        raise ValueError("A finite ECG sampling rate of at least 100 Hz is required")
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError("Expected one numeric ECG channel")
    if raw.dtype.kind != "f":
        raw = raw.astype(float)
    finite = np.isfinite(raw)
    if finite.all():
        spans = [(0, len(raw))]
    else:
        edges = np.flatnonzero(np.diff(finite, prepend=False, append=False))
        spans = edges.reshape(-1, 2)

    runs = []
    for start, stop in spans:
        if stop - start < fs:
            continue
        peaks, shape_ok = _detect_run(raw[start:stop], fs)
        if not len(peaks):
            continue
        rr = np.diff(peaks) / fs
        # Match Physiogazing's default 300–2000 ms detection bounds. A large
        # deviation from nearby intervals also warrants waveform inspection.
        local = median_filter(rr, size=9, mode="reflect") if rr.size else rr
        plausible = (rr >= 0.30) & (rr <= 2.0) & (np.abs(rr - local) <= 0.35 * local)
        valid = np.r_[False, plausible & shape_ok[:-1] & shape_ok[1:]]
        runs.append(((peaks + start) / fs, valid))
    times = np.concatenate([r[0] for r in runs]) if runs else np.empty(0)
    valid = np.concatenate([r[1] for r in runs]) if runs else np.empty(0, dtype=bool)
    bpm = np.full(times.size, np.nan)
    if times.size:
        np.divide(60.0, np.diff(times), out=bpm[1:], where=valid[1:])
    return {"beat_sec": times, "hr_bpm": bpm, "beat_valid": valid}


def ecg_summary(result: dict[str, np.ndarray], start: float, stop: float) -> dict:
    """Summarize [start, stop) using overlap of accepted intervals with the window.

    Counts use beat times. The rate is a time-weighted average of 60/RR.
    Intervals crossing a window edge contribute only the part inside it.
    """
    if not np.isfinite(start) or not np.isfinite(stop) or start >= stop:
        raise ValueError("Expected a finite, positive ECG window")
    times = result["beat_sec"]
    valid = result["beat_valid"]
    left, right = np.searchsorted(times, [start, stop])
    n = int(right - left)
    n_valid = int(valid[left:right].sum())
    # Include the first endpoint at or after stop for the last partial interval.
    ends = np.arange(max(1, left), min(right + 1, len(times)))
    ends = ends[valid[ends]]
    weights = np.minimum(times[ends], stop) - np.maximum(times[ends - 1], start)
    support = float(weights.sum())
    coverage = min(1.0, support / (stop - start))
    flags = []
    if not n:
        flags.append("no_qrs")
    if coverage < 0.80:
        flags.append("low_coverage")
    if n > 0 and n_valid < 0.90 * n:
        flags.append("suspect_intervals")
    hr = None
    if np.count_nonzero(weights > 0) < 3 or coverage < 0.50:
        flags.append("insufficient_ecg")
    else:
        hr = float(np.dot(weights, result["hr_bpm"][ends]) / support)
    return {
        "hr_bpm": hr,
        "n_beats": n,
        "n_valid_beats": n_valid,
        "ecg_coverage": coverage,
        "ecg_flags": ",".join(flags),
    }
