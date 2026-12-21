"""Respiratory belt and two-axis movement analysis for one recording block.

Movement is the RMS of two dynamically filtered voltage channels. This cannot
be converted to g or total body acceleration without calibration and a Z axis.
Respiratory events mark belt extrema. Their timing can differ from inspiration.
Speech, laughter and movement can distort belt excursions and their timing.
All QC cutoffs are project heuristics. Inspect flagged windows before inference.

Method context: belt extrema https://pmc.ncbi.nlm.nih.gov/articles/PMC6150778/
Belt quality https://pubmed.ncbi.nlm.nih.gov/36086511/
Speech https://pubmed.ncbi.nlm.nih.gov/7731204/
Filtering movement https://pmc.ncbi.nlm.nih.gov/articles/pmid/34308270/
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from respbelt.config import RespBeltConfig
from respbelt.preprocessing import preprocess_signal_for_depth

# The detector already resamples within uninterrupted runs. Keep its exact grid
# and remove drift locally between consecutive peaks instead of across the file.
_DEPTH_CONFIG = RespBeltConfig(
    resample=False,
    detrend=False,
    filter_order=4,
    depth_filter_high_hz=1.5,
    depth_filter_low_hz=0.0,
    depth_hampel_enabled=False,
)


def depth_parameters():
    """Provenance for relative excursion in the input belt's native units."""
    return {
        "method": "interpolated_peak_envelope_minus_trough",
        "lowpass_hz": _DEPTH_CONFIG.depth_filter_high_hz,
        "filter_order": _DEPTH_CONFIG.filter_order,
        "filter": "zero_phase_butterworth",
        "summary": "median_by_cycle_end",
        "volume_calibrated": False,
    }


_GAP, _FLAT, _CLIP, _SHORT, _WEAK = 1, 2, 4, 8, 16
_FLAGS = {
    _GAP: "gap",
    _FLAT: "flat",
    _CLIP: "clipping",
    _SHORT: "short_run",
    _WEAK: "weak_belt",
}


def _runs(mask):
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def _prepare(raw, fs, *, motion=False, limits_mv=None):
    """Mark suspect ~100 ms epochs before filtering. Discard a partial last epoch."""
    if not np.isfinite(fs) or fs < (25 if motion else 10):
        raise ValueError("Sampling rate too low or invalid for the selected passband")
    raw = np.asarray(raw)
    if raw.ndim != 1 or raw.dtype.kind not in "iuf":
        raise ValueError("Each channel must be a numeric one-dimensional array")
    if raw.dtype.kind != "f":
        raw = raw.astype(float)
    width = round(fs / 10)
    epochs = raw[: (raw.size // width) * width].reshape(-1, width)
    issues = np.zeros(len(epochs), dtype=np.uint8)
    if len(epochs):
        lo, hi = epochs.min(axis=1), epochs.max(axis=1)
        finite = np.isfinite(lo) & np.isfinite(hi)
        issues[~finite] = _GAP
        if limits_mv is not None:
            low, high = limits_mv
            issues[finite & ((lo <= low) | (hi >= high))] |= _CLIP
        constant = finite & (lo == hi)
        if constant.any():
            floor = lo[finite].min()
            ceiling = hi[finite].max()
            same = constant[:-1] & constant[1:] & (lo[:-1] == lo[1:])
            for a, end in _runs(same):
                b = end + 1
                duration = (b - a) * width / fs
                if duration >= 1:
                    issues[a:b] |= _FLAT
                if duration >= 0.2 and floor < ceiling and lo[a] in (floor, ceiling):
                    issues[a:b] |= _CLIP
    return epochs, issues, width / fs


def _filter(epochs, fs, low, high, target):
    """Anti-alias before thinning. Keep an integer number of samples per epoch."""
    width = epochs.shape[1]
    steps = min(width, target)
    rate = steps * fs / width
    data = epochs.ravel()
    if steps < width:
        data = signal.resample_poly(data, steps, width, padtype="line")
    data = data.astype(float, copy=False)
    sos = signal.butter(3, [low, high], btype="bandpass", fs=rate, output="sos")
    filtered = signal.sosfiltfilt(sos, data, padlen=min(data.size - 1, round(rate / low)))
    return data, filtered, rate


def _axis(raw, fs, limits_mv):
    epochs, issues, step = _prepare(raw, fs, motion=True, limits_mv=limits_mv)
    rms = np.full(len(issues), np.nan)
    for a, b in _runs(issues == 0):
        if (b - a) * step < 3:
            issues[a:b] |= _SHORT
            continue
        _, dynamic, _ = _filter(epochs[a:b], fs, 0.2, 10.0, 5)
        rms[a:b] = np.sqrt(np.mean(dynamic.reshape(b - a, -1) ** 2, axis=1))
    return rms, issues, step


def analyze_motion(
    x: np.ndarray,
    y: np.ndarray,
    fs: float,
    *,
    limits_mv: tuple[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Bandpass two aligned mV axes independently and form RMS every ~100 ms.

    Set limits_mv to the instrument's low and high rails when known. Samples
    on either rail are flagged as clipped. No hardware limits are assumed.
    """
    if np.shape(x) != np.shape(y):
        raise ValueError("AccX and AccY require equal numbers of aligned samples")
    if limits_mv is not None:
        low, high = limits_mv
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("Motion limits must be finite and increasing")
    xr, x_issues, step = _axis(x, fs, limits_mv)
    yr, y_issues, _ = _axis(y, fs, limits_mv)
    return {
        "motion_sec": (np.arange(len(xr)) + 0.5) * step,
        "motion_mv": np.hypot(xr, yr),
        "motion_x_mv": xr,
        "motion_y_mv": yr,
        "motion_issues": x_issues | y_issues,
        "motion_step_sec": np.array(step),
    }


def _window(result, key, start, stop):
    """Use epoch centres in [start, stop). Do not count off-record time as valid."""
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("Window must have finite bounds and positive duration")
    step = float(result[f"{key}_step_sec"])
    section = slice(*np.searchsorted(result[f"{key}_sec"], [start, stop]))
    issues = result[f"{key}_issues"][section]
    bits = np.bitwise_or.reduce(issues, initial=0)
    flags = [name for mask, name in _FLAGS.items() if bits & mask]
    coverage = min(1.0, np.count_nonzero(issues == 0) * step / (stop - start))
    if coverage < 0.8:
        flags.append("low_coverage")
    return section, flags, coverage


def motion_summary(result: dict[str, np.ndarray], start: float, stop: float) -> dict:
    """RMS over all jointly usable epochs. Require at least half the window."""
    section, flags, coverage = _window(result, "motion", start, stop)
    valid = result["motion_issues"][section] == 0
    out = {"motion_flags": ",".join(flags), "motion_coverage_pct": 100 * coverage}
    for key in ("motion_mv", "motion_x_mv", "motion_y_mv"):
        values = result[key][section][valid]
        out[key] = float(np.sqrt(np.mean(values**2))) if coverage >= 0.5 else None
    return out


def _cycle_excursions(data, rate, peaks, troughs, through, valid):
    """Measure the gap from the local peak envelope to the one accepted trough.

    Interpolating between the flanking peaks at the trough time removes a
    linear change in baseline even for an asymmetric cycle. The broader depth
    filter preserves excursions near the timing filter's passband edges.
    """
    depth = np.full(peaks.shape, np.nan)
    ends = np.flatnonzero(valid)
    if not ends.size:
        return depth
    smooth = preprocess_signal_for_depth(data, rate, _DEPTH_CONFIG)
    left, right = peaks[ends - 1], peaks[ends]
    middle = troughs[through[ends] - 1]
    a, b, low = smooth[left], smooth[right], smooth[middle]
    # A trough from the timing filter may disappear on the broader waveform.
    # Leave that depth blank while retaining its independently usable rate.
    supported = (low < a) & (low < b)
    fraction = (middle - left) / (right - left)
    excursion = (1 - fraction) * (a - low) + fraction * (b - low)
    supported &= np.isfinite(excursion) & (excursion > 0)
    depth[ends[supported]] = excursion[supported]
    return depth


def _belt_events(epochs, fs, step, issues):
    data, wave, rate = _filter(epochs, fs, 0.08, 0.80, 2)
    # Choose the stronger direction consistently under reversal of the leads.
    if wave[np.argmax(np.abs(wave))] < 0:
        wave = -wave
        data = -data
    # Screen local signal against rapid noise and adapt peak prominence to
    # amplitude changes. Use evenly spaced chunks of approximately 20 seconds.
    chunks = np.linspace(0, len(epochs), max(1, round(len(epochs) * step / 20)) + 1, dtype=int)
    per_epoch = len(data) // len(epochs)
    spans = []
    for a, b in zip(chunks[:-1], chunks[1:]):
        sl = slice(a * per_epoch, b * per_epoch)
        lo, hi = np.percentile(wave[sl], [10, 90])
        spans.append(hi - lo)
        noise = np.median(np.abs(np.diff(data[sl])))
        if hi - lo <= max(1e-8, 2 * noise):
            issues[a:b] |= _WEAK
    centers = (chunks[:-1] + chunks[1:]) * per_epoch / 2
    prominence = 0.20 * np.interp(np.arange(wave.size), centers, spans)
    options = dict(distance=1.1 * rate, prominence=prominence)
    peaks, _ = signal.find_peaks(wave, **options)
    troughs, _ = signal.find_peaks(-wave, **options)
    # The first detection in every run has no preceding cycle.
    times = peaks / rate
    intervals = np.diff(peaks, prepend=np.nan) / rate
    through = np.searchsorted(troughs, peaks)
    samples = peaks // per_epoch
    bad_before = np.r_[0, np.cumsum(issues != 0)]
    clean = np.diff(bad_before[samples], prepend=0) == 0
    valid = (
        (intervals >= 1.25)
        & (intervals <= 12.5)
        & (np.diff(through, prepend=0) == 1)
        & clean
        & (issues[samples] == 0)
    )
    depth = _cycle_excursions(data, rate, peaks, troughs, through, valid)
    return times, intervals, valid, depth


def analyze_respiration(resp: np.ndarray, fs: float) -> dict[str, np.ndarray]:
    """Detect belt cycles and relative excursion in input units, never volume."""
    epochs, issues, step = _prepare(resp, fs)
    times, durations, valid = [np.empty(0)], [np.empty(0)], [np.empty(0, dtype=bool)]
    depths = [np.empty(0)]
    for a, b in _runs(issues == 0):
        if (b - a) * step < 8:
            issues[a:b] |= _SHORT
            continue
        t, d, v, depth = _belt_events(epochs[a:b], fs, step, issues[a:b])
        times.append(t + a * step)
        durations.append(d)
        valid.append(v)
        depths.append(depth)
    intervals = np.concatenate(durations)
    accepted = np.concatenate(valid)
    return {
        "breath_sec": np.concatenate(times),
        "breath_valid": accepted,
        "breath_interval_sec": intervals,
        "resp_bpm": np.where(accepted, 60 / intervals, np.nan),
        "resp_depth": np.concatenate(depths),
        "resp_sec": (np.arange(len(issues)) + 0.5) * step,
        "resp_issues": issues,
        "resp_step_sec": np.array(step),
    }


def respiratory_depth(resp, fs, breath_sec, breath_valid):
    """Reconstruct depth for a pre-depth cache without modifying that cache.

    Only copy a depth when *both* record-relative cycle boundaries match the
    saved detections. No nearest-neighbour matching across gaps or edits.
    """
    saved = np.asarray(breath_sec, dtype=float)
    valid = np.asarray(breath_valid, dtype=bool)
    if saved.ndim != 1 or saved.shape != valid.shape:
        raise ValueError("Breath times and validity must be aligned vectors")
    depth = np.full(saved.size, np.nan)
    if not valid[1:].any():
        return depth
    result = analyze_respiration(resp, fs)
    times = result["breath_sec"]
    if times.size < 2:
        return depth
    # Allow sub-nanosecond roundoff from converting acquisition clocks.
    idx = np.searchsorted(times, saved - 1e-9)
    matched = (idx < times.size) & (np.abs(times[idx.clip(max=times.size - 1)] - saved) <= 1e-9)
    ends = 1 + np.flatnonzero(
        valid[1:] & matched[1:] & matched[:-1] & (np.diff(idx) == 1)
    )
    depth[ends] = result["resp_depth"][idx[ends]]
    return depth


def depth_stats(times, depth, start, stop):
    """Median, count of depths ending in [start, stop) and time support in %.

    Withhold the median below three complete detections or 50% time support.
    """
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("Window must have finite bounds and positive duration")
    left, right = np.searchsorted(times, [start, stop])
    ends = np.arange(max(1, left), min(right + 1, len(times)))
    ends = ends[np.isfinite(depth[ends]) & (depth[ends] > 0)]
    overlap = np.minimum(times[ends], stop) - np.maximum(times[ends - 1], start)
    support = min(1.0, overlap.sum() / (stop - start))
    values = depth[ends[ends < right]]
    median = float(np.median(values)) if values.size >= 3 and support >= 0.5 else None
    return median, int(values.size), float(100 * support)


def respiration_summary(result: dict[str, np.ndarray], start: float, stop: float) -> dict:
    """Count valid cycle ends in [start, stop). Weight rates by interval overlap."""
    _, flags, coverage = _window(result, "resp", start, stop)
    times = result["breath_sec"]
    left, right = np.searchsorted(times, [start, stop])
    valid = result["breath_valid"]
    n = int(valid[left:right].sum())
    # A cycle ending after the window can contribute at its right edge.
    ends = np.arange(max(1, left), min(right + 1, len(times)))
    ends = ends[valid[ends]]
    weights = np.minimum(times[ends], stop) - np.maximum(times[ends - 1], start)
    durations = result["breath_interval_sec"][ends]
    if n < 3:
        flags.append("few_breaths")
    if n and np.std(durations) > 0.35 * np.mean(durations):
        flags.append("irregular")
    if n < 0.8 * (right - left):
        flags.append("rejected_cycles")
    support = min(1.0, float(weights.sum()) / (stop - start))
    if support < 0.65:
        flags.append("sparse_cycles")
    row = {
        "resp_bpm": (
            float(np.average(60 / durations, weights=weights))
            if n >= 3 and coverage >= 0.5 and support >= 0.5 else None
        ),
        "n_breaths": n,
        "resp_coverage_pct": 100 * coverage,
        "resp_cycle_support_pct": 100 * support,
        "resp_flags": ",".join(flags),
    }
    if "resp_depth" in result:
        depth, count, pct = depth_stats(times, result["resp_depth"], start, stop)
        row.update(resp_depth=depth, n_depths=count, resp_depth_support_pct=pct)
    return row
