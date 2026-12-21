"""
Tier 1 processing configuration — ECG peak detection, accel/gyro epoching, signal quality.

Follows the same pattern as :mod:`nova_research.config`:
explicit dataclasses, JSON-serialisable, hashable for provenance.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict

from nova_research.pipeline_constants import IBI_MAX_MS, IBI_MIN_MS

# ---------------------------------------------------------------------------
# Framework constants
# ---------------------------------------------------------------------------

#: Framework IDs for the recommended analysis path for each signal category.
RECOMMENDED_FRAMEWORKS: Dict[str, str] = {
    "ecg":   "recommended_ecg_v1",
    "resp":  "recommended_resp_v1",
    "accel": "recommended_accel_v1",
    "ppg":   "recommended_ppg_v1",
    "gyro":  "recommended_gyro_v1",
}

#: Breathing-range presets for the respiratory recommended path.
#: Values are (min_breath_interval_sec, max_breath_interval_sec).
RESP_BREATHING_PRESETS: Dict[str, tuple[float, float]] = {
    "normal":   (2.0, 15.0),   # 4–30 br/min, resting adults
    "exercise": (1.0,  6.0),   # 10–60 br/min, vigorous activity
    "sleep":    (3.0, 30.0),   # 2–20 br/min, sleep studies
    "infant":   (0.7,  3.0),   # 20–85 br/min, neonatal
}

#: Bandpass cutoffs (low_hz, high_hz) chosen to keep each preset's target
#: respiratory frequency band INSIDE the filter passband.  The default
#: bandpass (0.05–1.0 Hz) excludes both very-slow sleep breathing
#: (0.033–0.067 Hz at 2–4 br/min) and infant fast breathing (1.4 Hz at
#: 85 br/min); presets must therefore set bandpass coherently with the
#: interval bounds or the peak detector silently misses real breaths.
RESP_BREATHING_PRESET_BANDPASS: Dict[str, tuple[float, float]] = {
    "normal":   (0.05, 1.0),   # 3–60 br/min covers the 4–30 br/min target
    "exercise": (0.10, 2.0),   # up to ~120 br/min, headroom over 60 br/min
    "sleep":    (0.02, 0.5),   # down to 1.2 br/min covers 2 br/min target
    "infant":   (0.10, 2.5),   # up to 150 br/min covers 85 br/min target
}

#: ECG age/activity presets for (min_rr_ms, max_rr_ms).  Default ECG
#: bounds (300–2000 ms = 30–200 bpm) cover most resting adults but
#: silently mis-flag legitimate beats in athletes (low resting HR <
#: 30 bpm), infants (HR up to 220 bpm = 273 ms RR), and severe
#: bradycardia.  Selecting an age preset chooses physiologically
#: appropriate bounds.  Sources: Fleming et al. 2011 Lancet (paediatric
#: HR centiles); ESC athlete cardiology guidelines.
ECG_AGE_PRESETS: Dict[str, tuple[float, float]] = {
    # Adult bounds come from pipeline_constants (30–200 bpm; the default).
    "adult":     (IBI_MIN_MS, IBI_MAX_MS),
    "athlete":   (250.0, 2400.0),  # 25–240 bpm; allows resting bradycardia
    "pediatric": (250.0, 1500.0),  # 40–240 bpm; ages 1–12
    "infant":    (200.0, 1000.0),  # 60–300 bpm; <1 year
}

#: Allowed epoch durations (seconds) for the accelerometry recommended path.
ACCEL_EPOCH_PRESETS: tuple[float, ...] = (5.0, 10.0)

_RESP_VALID_CLEANING_METHODS = ("neurokit2_khodadad2018", "scipy_legacy")
_PPG_VALID_CLEANING_METHODS  = ("neurokit2_elgendi", "scipy_legacy")


def _require_finite(name: str, value: Any) -> float:
    """Return *value* as float, rejecting NaN/Inf before comparisons."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _filter_known_fields(cls, d: dict) -> dict:
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d.keys()) - known
    if unknown:
        import logging
        logging.getLogger(__name__).warning(
            "Unknown field(s) %s in %s config — ignored. "
            "Check for typos (valid fields: %s).",
            sorted(unknown), cls.__name__, sorted(known),
        )
    return {k: v for k, v in d.items() if k in known}


def _ordered_unique_signal_ids(values: Any) -> list[str]:
    """Return non-empty signal IDs in input order without duplicates."""
    restored: list[str] = []
    seen: set[str] = set()
    if not isinstance(values, (list, tuple, set)):
        return restored
    for item in values:
        signal_id = str(item or "").strip()
        if not signal_id or signal_id in seen:
            continue
        restored.append(signal_id)
        seen.add(signal_id)
    return restored


def _filter_config_payload_to_signal_ids(
    config_payload: Dict[str, Any],
    signal_ids: list[str],
) -> Dict[str, Any]:
    """Return a config payload with per-signal overrides filtered by scope."""
    filtered = copy.deepcopy(config_payload)
    allowed_signal_ids = set(signal_ids)
    raw_overrides = filtered.get("per_signal_overrides", {})
    if not isinstance(raw_overrides, dict):
        filtered["per_signal_overrides"] = {}
        return filtered
    filtered["per_signal_overrides"] = {
        str(signal_id): dict(overrides)
        for signal_id, overrides in raw_overrides.items()
        if str(signal_id or "").strip() in allowed_signal_ids
        and isinstance(overrides, dict)
        and overrides
    }
    return filtered


# ------------------------------------------------------------------
# Sub-configs
# ------------------------------------------------------------------

@dataclass
class ECGProcessingConfig:
    """ECG R-peak detection parameters."""

    peak_method: str = "neurokit"
    """Detection algorithm: ``neurokit`` | ``pantompkins1985`` | ``hamilton2002`` |
    ``engzeemod2012`` | ``elgendi2010`` | ``kalidas2017``."""

    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4

    powerline_freq_hz: float = 50.0
    """Powerline interference frequency (50 Hz or 60 Hz)."""
    powerline_notch: bool = True

    min_rr_ms: float = 300.0
    """Minimum plausible R-R interval (ms).  Shorter intervals are
    flagged as detection errors."""
    max_rr_ms: float = 2000.0
    """Maximum plausible R-R interval (ms)."""

    ectopic_threshold: float = 0.20
    """Fractional deviation from local median RR to classify a beat as ectopic."""

    min_finite_fraction: float = 0.10
    """Minimum fraction of finite (non-NaN) samples required to attempt
    R-peak detection.  Below this threshold detection is skipped because
    interpolating large NaN gaps and then bandpass-filtering produces
    transients that look like spurious R-peaks.  Default 0.10 (10%) is a
    permissive software threshold, not a validated clinical-quality cutoff."""

    _PEAK_METHODS = (
        "neurokit", "pantompkins1985", "hamilton2002",
        "engzeemod2012", "elgendi2010", "kalidas2017",
    )

    def __post_init__(self) -> None:
        for name in (
            "bandpass_low_hz", "bandpass_high_hz", "powerline_freq_hz",
            "min_rr_ms", "max_rr_ms", "ectopic_threshold",
            "min_finite_fraction",
        ):
            _require_finite(name, getattr(self, name))
        if self.peak_method not in self._PEAK_METHODS:
            raise ValueError(
                f"peak_method must be one of {self._PEAK_METHODS}, "
                f"got {self.peak_method!r}"
            )
        if self.bandpass_low_hz <= 0:
            raise ValueError(f"bandpass_low_hz must be > 0, got {self.bandpass_low_hz}")
        if self.bandpass_low_hz >= self.bandpass_high_hz:
            raise ValueError(
                f"bandpass_low_hz ({self.bandpass_low_hz}) must be < bandpass_high_hz ({self.bandpass_high_hz})"
            )
        if self.bandpass_order <= 0:
            raise ValueError(f"bandpass_order must be > 0, got {self.bandpass_order}")
        if self.powerline_freq_hz <= 0:
            raise ValueError(
                f"powerline_freq_hz must be > 0, got {self.powerline_freq_hz}"
            )
        if self.min_rr_ms <= 0:
            raise ValueError(f"min_rr_ms must be > 0, got {self.min_rr_ms}")
        if self.min_rr_ms >= self.max_rr_ms:
            raise ValueError(
                f"min_rr_ms ({self.min_rr_ms}) must be < max_rr_ms ({self.max_rr_ms})"
            )
        if self.ectopic_threshold <= 0:
            raise ValueError(
                f"ectopic_threshold must be > 0, got {self.ectopic_threshold}"
            )
        if not (0.0 < self.min_finite_fraction <= 1.0):
            raise ValueError(
                f"min_finite_fraction must be in (0, 1], got {self.min_finite_fraction}"
            )


@dataclass
class AccelProcessingConfig:
    """Accelerometry epoch feature extraction parameters."""

    epoch_duration_sec: float = 5.0
    """Duration of each non-overlapping epoch window."""
    epoch_overlap_sec: float = 0.0
    """Overlap between consecutive epochs."""

    high_pass_hz: float = 0.5
    """High-pass cutoff for gravity removal (Hz)."""
    high_pass_order: int = 4

    compute_vector_magnitude: bool = True
    """Whether to compute the Euclidean vector magnitude across axes."""

    activity_threshold_g: float = 0.05
    """Threshold in *g* for activity count computation."""

    def __post_init__(self) -> None:
        for name in (
            "epoch_duration_sec", "epoch_overlap_sec", "high_pass_hz",
            "activity_threshold_g",
        ):
            _require_finite(name, getattr(self, name))
        if self.epoch_duration_sec <= 0:
            raise ValueError(f"epoch_duration_sec must be > 0, got {self.epoch_duration_sec}")
        if self.epoch_overlap_sec < 0:
            raise ValueError(
                f"epoch_overlap_sec must be >= 0, got {self.epoch_overlap_sec}"
            )
        if self.epoch_duration_sec <= self.epoch_overlap_sec:
            raise ValueError(
                f"epoch_duration_sec ({self.epoch_duration_sec}) must be > epoch_overlap_sec ({self.epoch_overlap_sec})"
            )
        if self.high_pass_hz < 0:
            raise ValueError(f"high_pass_hz must be >= 0, got {self.high_pass_hz}")
        if self.high_pass_order <= 0:
            raise ValueError(
                f"high_pass_order must be > 0, got {self.high_pass_order}"
            )
        if self.activity_threshold_g <= 0:
            raise ValueError(f"activity_threshold_g must be > 0, got {self.activity_threshold_g}")


@dataclass
class GyroProcessingConfig:
    """Gyroscopy epoch feature extraction parameters."""

    epoch_duration_sec: float = 5.0
    epoch_overlap_sec: float = 0.0

    high_pass_hz: float = 0.0
    """High-pass cutoff for MEMS bias-drift removal (Hz).

    MEMS gyroscopes accumulate bias drift of 1–10 deg/s/hour.  Set to
    a small positive value (e.g. 0.01–0.05 Hz) to remove slow drift
    while preserving movement dynamics.  ``0`` disables the filter
    (default — safe for short recordings or pre-calibrated sensors).
    """
    high_pass_order: int = 4

    def __post_init__(self) -> None:
        for name in ("epoch_duration_sec", "epoch_overlap_sec", "high_pass_hz"):
            _require_finite(name, getattr(self, name))
        if self.epoch_duration_sec <= 0:
            raise ValueError(f"epoch_duration_sec must be > 0, got {self.epoch_duration_sec}")
        if self.epoch_overlap_sec < 0:
            raise ValueError(
                f"epoch_overlap_sec must be >= 0, got {self.epoch_overlap_sec}"
            )
        if self.epoch_duration_sec <= self.epoch_overlap_sec:
            raise ValueError(
                f"epoch_duration_sec ({self.epoch_duration_sec}) must be > epoch_overlap_sec ({self.epoch_overlap_sec})"
            )
        if self.high_pass_hz < 0:
            raise ValueError(f"high_pass_hz must be >= 0, got {self.high_pass_hz}")
        if self.high_pass_order <= 0:
            raise ValueError(
                f"high_pass_order must be > 0, got {self.high_pass_order}"
            )


@dataclass
class RespiratoryProcessingConfig:
    """Respiratory waveform processing parameters.

    When ``respbelt_enabled`` is True the full respbelt analysis pipeline
    runs (multi-estimator fusion, SQI, relative depth, RVT).  The basic
    bandpass / peak-distance parameters still apply as they are forwarded
    to respbelt's configuration layer.

    Future feature note: dual-belt RIP channel pairing and calibrated
    tidal-volume estimation may be added later.  The current app treats
    respiratory channels independently and reports relative belt excursion.
    """

    bandpass_low_hz: float = 0.05
    """Low cutoff for respiratory band (Hz)."""
    bandpass_high_hz: float = 1.0
    """High cutoff for respiratory band (Hz)."""
    bandpass_order: int = 4

    min_breath_interval_sec: float = 1.0
    """Minimum plausible inter-breath interval (seconds).  Corresponds to
    60 breaths/min, covering severe tachypnea in critical care."""
    max_breath_interval_sec: float = 15.0
    """Maximum plausible inter-breath interval (seconds).  ~4 breaths/min."""

    peak_prominence_fraction: float = 0.2
    """Required peak prominence as a fraction of signal range.
    The 0.2 default is an operational detector setting; it is not a
    validated sensitivity threshold for shallow breathing."""

    # ── respbelt integration ────────────────────────────────────────
    # ── spike suppression ───────────────────────────────────────────
    hampel_enabled: bool = True
    """Apply Hampel median filter before peak detection to suppress
    isolated spikes. Replacement can also alter genuine waveform extrema,
    so suitability must be evaluated for the acquisition protocol."""

    hampel_window_sec: float = 0.5
    """Half-window size in SECONDS for the Hampel filter.  Converted to
    samples at runtime using the signal's sampling rate.  The previous
    samples-based field was fs-dependent and collapsed to sub-100 ms
    windows at typical respiratory sampling rates, which would
    obliterate legitimate slow breath peaks (sleep studies, 3 bpm)."""

    hampel_threshold: float = 3.0
    """Number of MADs beyond which a sample is considered a spike and
    replaced with the local median.  Lower = more aggressive."""

    use_iqr_prominence: bool = True
    """Base peak prominence on the IQR (interquartile range) rather than
    the full signal range, reducing the influence of extreme samples that
    inflate max−min. This is a software default, not an externally
    validated optimum."""

    respbelt_enabled: bool = True
    """Run the full respbelt analysis pipeline (multi-estimator fusion,
    heuristic SQI, relative excursion, and simplified RVT).  This
    research-preview path is the software default but has not been
    externally validated as superior across piezo, RIP, or PVDF hardware.
    Set False to select the basic bandpass + peak detector."""

    belt_kind: str = "unknown"
    """Sensor technology: ``"rip"``, ``"piezo"``, ``"pvdf"``, ``"unknown"``.
    Unknown selects a generic fallback profile; this is not a safety or
    performance guarantee."""

    analysis_mode: str = "general"
    """Context preset: ``"general"``, ``"rest"``, ``"sleep"``,
    ``"speech"``, ``"ambulatory"``."""

    respbelt_window_sec: float = 30.0
    """Sliding-window duration for windowed RR / depth estimation."""

    respbelt_step_sec: float = 5.0
    """Hop between consecutive analysis windows."""

    compute_rvt: bool = True
    """Compute respiratory volume per time (amplitude / cycle duration).
    This is a *relative* measure, not absolute tidal volume."""

    cleaning_method: str = "neurokit2_khodadad2018"
    """Cleaning and peak-detection library path.
    ``"neurokit2_khodadad2018"`` (software default) uses ``nk.rsp_clean`` +
    ``nk.rsp_findpeaks`` (Khodadad et al. 2018; Makowski et al. 2021).
    The cited detector was developed for electrical impedance tomography;
    it does not validate Physiogazing for every respiratory-belt signal.
    ``"scipy_legacy"`` uses the original custom bandpass + Hampel +
    scipy ``find_peaks`` path."""

    # ── Sigh detection (respbelt primary path) ──────────────────────
    sigh_detection_enabled: bool = True
    """Flag breaths whose amplitude exceeds ``sigh_multiplier * local
    baseline`` as augmented-excursion candidates.  These are not calibrated
    tidal-volume measurements or clinical sigh classifications.  Respbelt
    primary path only; the NeuroKit2 and scipy_legacy paths do not expose
    per-breath amplitudes."""

    sigh_multiplier: float = 2.0
    """Relative-excursion ratio above which a breath becomes a candidate.
    The 2.0 default is a Physiogazing operational heuristic motivated by
    augmented-breath literature; the cited work does not validate this
    uncalibrated rolling-baseline classifier or establish sensitivity and
    specificity for alternate thresholds."""

    sigh_baseline_breaths: int = 10
    """Number of recent valid breaths used for the rolling baseline."""

    sigh_baseline_mode: str = "rolling_median"
    """Baseline aggregation: ``"rolling_median"`` (robust) or
    ``"rolling_trimmed_mean"`` (20% trimmed)."""

    sigh_min_quality: float = 0.5
    """Per-breath local_quality threshold; breaths below this are NOT
    candidates for sigh classification."""

    sigh_separate_context_baselines: bool = True
    """When True, compute separate baselines per ``context_label``
    (e.g. rest vs talking) so the software does not pool those configured
    contexts.  This option is not itself validation of a between-context
    comparison."""

    amplitude_method: str = "standard"
    """Per-breath amplitude formula.  ``"standard"`` (default) =
    peak - preceding_trough (NK2 ``rsp_amplitude(method='standard')``);
    ``"prepost"`` = mean of peak-to-preceding-trough and peak-to-
    succeeding-trough.  These produce different relative-excursion
    estimands; neither is asserted universally superior.  Respbelt primary
    path only."""

    detection_method: str = "peaks_troughs"
    """Breath-event detector used by the respbelt primary path.
    ``"peaks_troughs"`` (default) = min-max peak/trough pairing.
    ``"slope_onsets"`` = first-derivative zero-crossing onset detector,
    which the SPEECH preset selects as a research heuristic.  The cited
    speech-breathing literature does not validate this implementation,
    its defaults, or its use with arbitrary belt hardware."""

    # Separate depth-signal preprocessing path (respbelt primary only)
    use_separate_depth_signal: bool = False
    """When True, amplitude extraction runs on a lighter-filtered
    companion signal rather than the rate/detection signal.  This changes
    the measured relative excursion and is intended to reduce rate-filter
    attenuation; it is not calibrated volume recovery."""

    depth_filter_low_hz: float = 0.0
    """High-pass cutoff (Hz) for the depth signal; 0.0 = detrend only."""

    depth_filter_high_hz: float = 1.5
    """Low-pass cutoff (Hz) for the depth signal.  The 1.5-Hz default is
    a software setting, not a validated optimum or a guarantee of
    amplitude preservation."""

    depth_hampel_enabled: bool = False
    """Apply Hampel spike suppression to the depth signal.  Default
    False; keep on only if isolated spikes bleed into amplitudes."""

    phase_angle_method: str = "hilbert"
    """Algorithm for thoracoabdominal phase angle on dual-RIP
    recordings.  ``"hilbert"`` (default) reports a whole-window
    summary of the instantaneous Hilbert phase difference.
    ``"konno_mead"`` reports a whole-window, mid-excursion Lissajous-
    intercept estimate and uses correlation to resolve the in-phase
    versus anti-phase quadrant.  The latter is inspired by Konno-Mead
    geometry but is not a canonical per-breath clinical implementation.
    Both options are research-preview estimators, not standalone
    clinical diagnostics.  This field only affects dual-RIP recordings;
    single-belt runs ignore it."""

    def __post_init__(self) -> None:
        for name in (
            "bandpass_low_hz", "bandpass_high_hz",
            "min_breath_interval_sec", "max_breath_interval_sec",
            "peak_prominence_fraction", "hampel_window_sec",
            "hampel_threshold", "respbelt_window_sec",
            "respbelt_step_sec", "sigh_multiplier", "sigh_min_quality",
            "depth_filter_low_hz", "depth_filter_high_hz",
        ):
            _require_finite(name, getattr(self, name))
        if self.bandpass_low_hz <= 0:
            raise ValueError(f"bandpass_low_hz must be > 0, got {self.bandpass_low_hz}")
        if self.bandpass_low_hz >= self.bandpass_high_hz:
            raise ValueError(
                f"bandpass_low_hz ({self.bandpass_low_hz}) must be < bandpass_high_hz ({self.bandpass_high_hz})"
            )
        if self.min_breath_interval_sec <= 0:
            raise ValueError(f"min_breath_interval_sec must be > 0, got {self.min_breath_interval_sec}")
        if self.min_breath_interval_sec >= self.max_breath_interval_sec:
            raise ValueError(
                f"min_breath_interval_sec ({self.min_breath_interval_sec}) must be < "
                f"max_breath_interval_sec ({self.max_breath_interval_sec})"
            )
        if not (0 < self.peak_prominence_fraction < 1):
            raise ValueError(
                f"peak_prominence_fraction must be in (0, 1), got {self.peak_prominence_fraction}"
            )
        _valid_belt_kinds = {"rip", "piezo", "pvdf", "unknown"}
        if self.belt_kind not in _valid_belt_kinds:
            raise ValueError(
                f"belt_kind must be one of {sorted(_valid_belt_kinds)}, got {self.belt_kind!r}"
            )
        _valid_modes = {"general", "rest", "sleep", "speech", "ambulatory"}
        if self.analysis_mode not in _valid_modes:
            raise ValueError(
                f"analysis_mode must be one of {sorted(_valid_modes)}, got {self.analysis_mode!r}"
            )
        if self.cleaning_method not in _RESP_VALID_CLEANING_METHODS:
            raise ValueError(
                f"cleaning_method must be one of {_RESP_VALID_CLEANING_METHODS}, "
                f"got {self.cleaning_method!r}"
            )
        if self.amplitude_method not in ("standard", "prepost"):
            raise ValueError(
                f"amplitude_method must be 'standard' or 'prepost', "
                f"got {self.amplitude_method!r}"
            )
        if self.detection_method not in ("peaks_troughs", "slope_onsets"):
            raise ValueError(
                f"detection_method must be 'peaks_troughs' or "
                f"'slope_onsets', got {self.detection_method!r}"
            )
        if self.bandpass_order < 1:
            raise ValueError(
                f"bandpass_order must be >= 1, got {self.bandpass_order}"
            )
        if self.hampel_window_sec <= 0:
            raise ValueError(
                f"hampel_window_sec must be > 0, got {self.hampel_window_sec}"
            )
        if self.hampel_threshold <= 0:
            raise ValueError(
                f"hampel_threshold must be > 0, got {self.hampel_threshold}"
            )
        if self.respbelt_window_sec <= 0:
            raise ValueError(
                f"respbelt_window_sec must be > 0, got {self.respbelt_window_sec}"
            )
        if self.respbelt_step_sec <= 0:
            raise ValueError(
                f"respbelt_step_sec must be > 0, got {self.respbelt_step_sec}"
            )
        if self.respbelt_step_sec > self.respbelt_window_sec:
            raise ValueError(
                f"respbelt_step_sec ({self.respbelt_step_sec}) must be "
                f"<= respbelt_window_sec ({self.respbelt_window_sec})"
            )
        if not (1.0 < self.sigh_multiplier <= 5.0):
            raise ValueError(
                f"sigh_multiplier must be in (1.0, 5.0], got {self.sigh_multiplier}"
            )
        if self.sigh_baseline_breaths < 3:
            raise ValueError(
                f"sigh_baseline_breaths must be >= 3, got {self.sigh_baseline_breaths}"
            )
        if self.sigh_baseline_mode not in ("rolling_median", "rolling_trimmed_mean"):
            raise ValueError(
                f"sigh_baseline_mode must be 'rolling_median' or "
                f"'rolling_trimmed_mean', got {self.sigh_baseline_mode!r}"
            )
        if not (0.0 <= self.sigh_min_quality <= 1.0):
            raise ValueError(
                f"sigh_min_quality must be in [0, 1], got {self.sigh_min_quality}"
            )
        if self.depth_filter_low_hz < 0:
            raise ValueError(
                f"depth_filter_low_hz must be >= 0, got {self.depth_filter_low_hz}"
            )
        if self.depth_filter_high_hz <= self.depth_filter_low_hz:
            raise ValueError(
                f"depth_filter_high_hz ({self.depth_filter_high_hz}) must be > "
                f"depth_filter_low_hz ({self.depth_filter_low_hz})"
            )
        if self.phase_angle_method not in ("hilbert", "konno_mead"):
            raise ValueError(
                f"phase_angle_method must be 'hilbert' or 'konno_mead', "
                f"got {self.phase_angle_method!r}"
            )


@dataclass
class PPGProcessingConfig:
    """Photoplethysmography (PPG) waveform processing parameters."""

    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 5.0
    """High cutoff at 5 Hz (Tamura et al. 2014).  Suppresses dicrotic
    notch harmonics that cause false double-peak detection at 8 Hz."""
    bandpass_order: int = 4

    min_peak_distance_sec: float = 0.25
    """Minimum plausible pulse-to-pulse interval (seconds).  Corresponds
    to 240 bpm, covering exercise tachycardia and SVT."""
    max_peak_distance_sec: float = 2.0
    """Maximum plausible pulse-to-pulse interval (~30 bpm)."""

    peak_prominence_fraction: float = 0.2
    """Required peak prominence as a fraction of signal range.
    Set conservatively low (0.2) because PPG amplitude varies by 10:1
    depending on perfusion state and sensor contact quality."""

    ectopic_threshold: float = 0.20
    """Fractional deviation from local median PPI to classify a pulse
    as ectopic (same default as ECG)."""

    dicrotic_notch_min_sec: float = 0.2
    """Minimum inter-peak interval (seconds) for dicrotic notch rejection.
    Peaks closer than this are merged, keeping the taller systolic peak."""

    cleaning_method: str = "neurokit2_elgendi"
    """Cleaning and peak-detection library path.
    ``"neurokit2_elgendi"`` (software default) uses ``nk.ppg_clean`` +
    ``nk.ppg_findpeaks`` (Elgendi et al. 2013; Makowski et al. 2021).
    Performance remains acquisition- and population-dependent.
    ``"scipy_legacy"`` uses the original custom bandpass + two-stage
    scipy ``find_peaks`` path."""

    def __post_init__(self) -> None:
        for name in (
            "bandpass_low_hz", "bandpass_high_hz",
            "min_peak_distance_sec", "max_peak_distance_sec",
            "peak_prominence_fraction", "ectopic_threshold",
            "dicrotic_notch_min_sec",
        ):
            _require_finite(name, getattr(self, name))
        if self.bandpass_low_hz <= 0:
            raise ValueError(f"bandpass_low_hz must be > 0, got {self.bandpass_low_hz}")
        if self.bandpass_low_hz >= self.bandpass_high_hz:
            raise ValueError(
                f"bandpass_low_hz ({self.bandpass_low_hz}) must be < bandpass_high_hz ({self.bandpass_high_hz})"
            )
        if self.bandpass_order <= 0:
            raise ValueError(f"bandpass_order must be > 0, got {self.bandpass_order}")
        if self.min_peak_distance_sec <= 0:
            raise ValueError(f"min_peak_distance_sec must be > 0, got {self.min_peak_distance_sec}")
        if self.min_peak_distance_sec >= self.max_peak_distance_sec:
            raise ValueError(
                f"min_peak_distance_sec ({self.min_peak_distance_sec}) must be < "
                f"max_peak_distance_sec ({self.max_peak_distance_sec})"
            )
        if not (0 < self.peak_prominence_fraction < 1):
            raise ValueError(
                f"peak_prominence_fraction must be in (0, 1), got {self.peak_prominence_fraction}"
            )
        if self.ectopic_threshold <= 0:
            raise ValueError(
                f"ectopic_threshold must be > 0, got {self.ectopic_threshold}"
            )
        if self.dicrotic_notch_min_sec <= 0:
            raise ValueError(
                f"dicrotic_notch_min_sec must be > 0, got {self.dicrotic_notch_min_sec}"
            )
        if self.cleaning_method not in _PPG_VALID_CLEANING_METHODS:
            raise ValueError(
                f"cleaning_method must be one of {_PPG_VALID_CLEANING_METHODS}, "
                f"got {self.cleaning_method!r}"
            )


@dataclass
class GenericRawConfig:
    """Processing config for unrecognised raw waveforms."""

    epoch_duration_sec: float = 10.0
    """Duration of each non-overlapping epoch window."""
    epoch_overlap_sec: float = 0.0
    compute_rms: bool = True

    def __post_init__(self) -> None:
        _require_finite("epoch_duration_sec", self.epoch_duration_sec)
        _require_finite("epoch_overlap_sec", self.epoch_overlap_sec)
        if self.epoch_duration_sec <= 0:
            raise ValueError(
                f"epoch_duration_sec must be > 0, got {self.epoch_duration_sec}"
            )
        if self.epoch_overlap_sec < 0:
            raise ValueError(
                f"epoch_overlap_sec must be >= 0, got {self.epoch_overlap_sec}"
            )
        if self.epoch_duration_sec <= self.epoch_overlap_sec:
            raise ValueError(
                f"epoch_duration_sec ({self.epoch_duration_sec}) must be > "
                f"epoch_overlap_sec ({self.epoch_overlap_sec})"
            )


@dataclass
class SignalQualityConfig:
    """Signal quality assessment thresholds.

    The universal ``min_snr_db`` / ``marginal_snr_db`` fields apply to ECG
    and any signal type without explicit overrides.  Respiratory and PPG
    signals have different spectral profiles and may require lower
    thresholds — use the per-type fields below.
    """

    snr_window_sec: float = 10.0
    """Window duration for per-window SNR estimation."""

    min_snr_db: float = 10.0
    """Minimum acceptable SNR (dB).  Below this the signal is flagged ``bad``."""

    marginal_snr_db: float = 15.0
    """SNR below this (but above *min_snr_db*) is flagged ``marginal``."""

    # ── Per-signal-type SNR overrides ──────────────────────────────
    # None = use the universal thresholds above.

    resp_min_snr_db: float | None = 5.0
    """Minimum SNR for respiratory channels (dB).  Defaults lower than
    ECG because respiratory signals occupy 0.05–1 Hz with naturally
    lower SNR and higher susceptibility to baseline wander."""

    resp_marginal_snr_db: float | None = 10.0
    """Marginal SNR threshold for respiratory channels (dB)."""

    ppg_min_snr_db: float | None = None
    """Minimum SNR for PPG channels (dB).  None = use universal."""

    ppg_marginal_snr_db: float | None = None
    """Marginal SNR threshold for PPG channels (dB).  None = use universal."""

    saturation_threshold_pct: float = 99.5
    """High percentile of observed ADC range used as the saturation rail.

    Must be greater than 50.  The lower rail is the complementary percentile
    (e.g. 99.5 means upper 0.5% / lower 0.5% of the observed range).
    """

    baseline_wander_max_mv: float = 0.5
    """Maximum baseline wander amplitude (mV) before flagging."""

    lead_off_min_amplitude_mv: float = 0.05
    """Minimum signal amplitude (mV).  Below this, lead-off is declared."""

    flatline_max_sec: float = 0.5
    """Maximum duration of identical consecutive samples before flagging."""

    def __post_init__(self) -> None:
        for name in (
            "snr_window_sec", "min_snr_db", "marginal_snr_db",
            "saturation_threshold_pct", "baseline_wander_max_mv",
            "lead_off_min_amplitude_mv", "flatline_max_sec",
        ):
            _require_finite(name, getattr(self, name))
        for name in (
            "resp_min_snr_db", "resp_marginal_snr_db",
            "ppg_min_snr_db", "ppg_marginal_snr_db",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_finite(name, value)
        if self.snr_window_sec <= 0:
            raise ValueError(f"snr_window_sec must be > 0, got {self.snr_window_sec}")
        if self.min_snr_db >= self.marginal_snr_db:
            raise ValueError(
                f"min_snr_db ({self.min_snr_db}) must be < marginal_snr_db ({self.marginal_snr_db})"
            )
        if self.resp_min_snr_db is not None and self.resp_marginal_snr_db is not None:
            if self.resp_min_snr_db >= self.resp_marginal_snr_db:
                raise ValueError(
                    f"resp_min_snr_db ({self.resp_min_snr_db}) must be < "
                    f"resp_marginal_snr_db ({self.resp_marginal_snr_db})"
                )
        if self.ppg_min_snr_db is not None and self.ppg_marginal_snr_db is not None:
            if self.ppg_min_snr_db >= self.ppg_marginal_snr_db:
                raise ValueError(
                    f"ppg_min_snr_db ({self.ppg_min_snr_db}) must be < "
                    f"ppg_marginal_snr_db ({self.ppg_marginal_snr_db})"
                )
        if not (50 < self.saturation_threshold_pct < 100):
            raise ValueError(
                "saturation_threshold_pct must be in (50, 100), got "
                f"{self.saturation_threshold_pct}"
            )
        if self.baseline_wander_max_mv < 0:
            raise ValueError(
                f"baseline_wander_max_mv must be >= 0, got {self.baseline_wander_max_mv}"
            )
        if self.lead_off_min_amplitude_mv < 0:
            raise ValueError(
                f"lead_off_min_amplitude_mv must be >= 0, got {self.lead_off_min_amplitude_mv}"
            )
        if self.flatline_max_sec <= 0:
            raise ValueError(
                f"flatline_max_sec must be > 0, got {self.flatline_max_sec}"
            )

    def effective_snr_thresholds(
        self, signal_type: str | None = None,
    ) -> tuple[float, float]:
        """Return ``(min_snr_db, marginal_snr_db)`` for *signal_type*.

        Recognised types: ``"resp"`` / ``"respiratory"``, ``"ppg"``.
        Any other value (including ``None``) falls back to the universal
        thresholds.

        Inverted thresholds (``min_snr_db >= marginal_snr_db``) are
        rejected at construction time by ``__post_init__``.
        """
        if signal_type is not None:
            st = signal_type.lower()
            if st in ("resp", "respiratory"):
                mn = self.resp_min_snr_db if self.resp_min_snr_db is not None else self.min_snr_db
                mg = self.resp_marginal_snr_db if self.resp_marginal_snr_db is not None else self.marginal_snr_db
                return (mn, mg)
            if st == "ppg":
                mn = self.ppg_min_snr_db if self.ppg_min_snr_db is not None else self.min_snr_db
                mg = self.ppg_marginal_snr_db if self.ppg_marginal_snr_db is not None else self.marginal_snr_db
                return (mn, mg)
        return (self.min_snr_db, self.marginal_snr_db)


@dataclass
class ChunkedProcessingConfig:
    """Controls for chunked / out-of-core processing."""

    chunk_duration_sec: float = 30.0
    """Processing chunk size (seconds).  Larger = fewer boundary effects
    but more RAM per chunk."""

    overlap_sec: float = 2.0
    """Overlap between chunks (seconds) to avoid filter edge artifacts."""

    max_memory_mb: float = 512.0
    """Soft memory cap.  If estimated total exceeds this, processing
    switches to streaming mode (channel-by-channel, chunk-by-chunk)."""

    max_ecg_load_mb: float = 2048.0
    """Hard cap (MB) for full-signal ECG R-peak detection load.
    Above this value detect_ecg_peaks raises MemoryError instead of
    attempting an OOM-prone full-load.  NeuroKit2 ecg_peaks does not
    natively support chunked detection, so the alternative is up to the
    caller (downsample, split, or refuse).  Default 2 GB matches a 24 h
    1 kHz float64 recording with headroom."""

    def __post_init__(self) -> None:
        for name in (
            "chunk_duration_sec", "overlap_sec",
            "max_memory_mb", "max_ecg_load_mb",
        ):
            _require_finite(name, getattr(self, name))
        if self.chunk_duration_sec <= 0:
            raise ValueError(
                f"chunk_duration_sec must be > 0, got {self.chunk_duration_sec}"
            )
        if self.overlap_sec < 0:
            raise ValueError(f"overlap_sec must be >= 0, got {self.overlap_sec}")
        if self.chunk_duration_sec <= self.overlap_sec:
            raise ValueError(
                f"chunk_duration_sec ({self.chunk_duration_sec}) must be > overlap_sec ({self.overlap_sec})"
            )
        if self.max_memory_mb <= 0:
            raise ValueError(f"max_memory_mb must be > 0, got {self.max_memory_mb}")
        if self.max_ecg_load_mb <= 0:
            raise ValueError(f"max_ecg_load_mb must be > 0, got {self.max_ecg_load_mb}")


# ------------------------------------------------------------------
# Master config
# ------------------------------------------------------------------

_CATEGORY_TO_CONFIG_CLASS = {
    "ecg": ECGProcessingConfig,
    "accel": AccelProcessingConfig,
    "gyro": GyroProcessingConfig,
    "resp": RespiratoryProcessingConfig,
    "ppg": PPGProcessingConfig,
}
"""Maps category names to their sub-config classes for per-signal resolution."""


@dataclass
class Tier1Config:
    """Master configuration for the Tier 1 raw signal processing pipeline."""

    version: str = "1.0.0"
    ecg: ECGProcessingConfig = field(default_factory=ECGProcessingConfig)
    accel: AccelProcessingConfig = field(default_factory=AccelProcessingConfig)
    gyro: GyroProcessingConfig = field(default_factory=GyroProcessingConfig)
    resp: RespiratoryProcessingConfig = field(default_factory=RespiratoryProcessingConfig)
    ppg: PPGProcessingConfig = field(default_factory=PPGProcessingConfig)
    generic_raw: GenericRawConfig = field(default_factory=GenericRawConfig)
    signal_quality: SignalQualityConfig = field(default_factory=SignalQualityConfig)
    chunked: ChunkedProcessingConfig = field(default_factory=ChunkedProcessingConfig)
    per_signal_overrides: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    """Per-signal config overrides.  Keys are raw signal IDs
    (e.g. ``"adi_ecg:ECG_II"``), values are partial dicts of the
    relevant sub-config fields that override the category defaults."""

    analysis_mode: str = "recommended"
    """Top-level mode flag: ``"recommended"`` or ``"experimental"``.
    Set automatically by :func:`apply_recommended_framework` and
    :func:`is_experimental`; also set by the UI when the user switches
    the Recommended / Experimental radio."""

    frameworks: Dict[str, str] = field(
        default_factory=lambda: dict(RECOMMENDED_FRAMEWORKS)
    )
    """Active framework ID per signal category.  Keys match
    :data:`RECOMMENDED_FRAMEWORKS` (``"ecg"``, ``"resp"``, etc.).
    Values are framework strings such as ``"recommended_resp_v1"`` or
    ``"experimental_respbelt_v1"``.  Used in diagnostics, provenance
    text, and UI labels."""

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        # per_signal_overrides and frameworks are plain dicts —
        # dataclasses.asdict handles them correctly.
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Tier1Config:
        _required = (
            "ecg", "accel", "gyro", "resp", "ppg",
            "generic_raw", "signal_quality", "chunked",
        )
        _missing = [s for s in _required if s not in d]
        if _missing:
            raise ValueError(
                f"Tier1Config missing required section(s): {_missing}"
            )

        def _section(cfg_cls, key):
            return cfg_cls(**_filter_known_fields(cfg_cls, d[key]))

        raw_overrides = d.get("per_signal_overrides", {})
        if not isinstance(raw_overrides, dict):
            raise TypeError(
                f"per_signal_overrides must be a dict, got {type(raw_overrides).__name__}"
            )
        # Validate that each override value is a dict
        for sig_id, override in raw_overrides.items():
            if not isinstance(override, dict):
                raise TypeError(
                    f"per_signal_overrides[{sig_id!r}] must be a dict, "
                    f"got {type(override).__name__}"
                )

        normalized_overrides: Dict[str, Dict[str, Any]] = {
            sig_id: dict(override)
            for sig_id, override in raw_overrides.items()
        }

        raw_frameworks = d.get("frameworks", {})
        if not isinstance(raw_frameworks, dict):
            raw_frameworks = {}
        frameworks = {**RECOMMENDED_FRAMEWORKS, **{
            str(k): str(v) for k, v in raw_frameworks.items()
            if isinstance(k, str) and isinstance(v, str)
        }}

        return cls(
            version=d.get("version", "1.0.0"),
            ecg=_section(ECGProcessingConfig, "ecg"),
            accel=_section(AccelProcessingConfig, "accel"),
            gyro=_section(GyroProcessingConfig, "gyro"),
            resp=_section(RespiratoryProcessingConfig, "resp"),
            ppg=_section(PPGProcessingConfig, "ppg"),
            generic_raw=_section(GenericRawConfig, "generic_raw"),
            signal_quality=_section(SignalQualityConfig, "signal_quality"),
            chunked=_section(ChunkedProcessingConfig, "chunked"),
            per_signal_overrides={
                k: dict(v) for k, v in normalized_overrides.items()
            },
            analysis_mode=str(d.get("analysis_mode", "recommended")),
            frameworks=frameworks,
        )

    def compute_hash(self) -> str:
        """SHA-256 of the processing-relevant config fields.

        ``analysis_mode`` and ``frameworks`` are metadata/UI labels that do
        not affect pipeline output — they are excluded from the hash so that
        adding or changing them does not invalidate existing Tier 1 caches.
        All sub-config fields (including ``cleaning_method``, which routes
        between NeuroKit2 and scipy paths) are included.
        """
        d = self.to_dict()
        d.pop("analysis_mode", None)
        d.pop("frameworks", None)
        canonical = json.dumps(d, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Per-signal config resolution
    # ------------------------------------------------------------------

    def _resolve_sub_config(
        self, signal_id: str, category: str, base_config: Any,
    ) -> Any:
        """Merge category defaults with per-signal overrides.

        Returns a *new* sub-config instance; never mutates *base_config*.
        Raises ``ValueError`` if *signal_id* has overrides containing
        unknown fields for the sub-config class.
        """
        overrides = self.per_signal_overrides.get(signal_id)
        if not overrides:
            return base_config

        cfg_cls = _CATEGORY_TO_CONFIG_CLASS.get(category)
        if cfg_cls is None:
            raise ValueError(
                f"No config class for category {category!r} — "
                f"per-signal overrides are only supported for: "
                f"{sorted(_CATEGORY_TO_CONFIG_CLASS.keys())}"
            )

        fields_by_name = {f.name: f for f in dataclasses.fields(cfg_cls)}
        unknown = set(overrides.keys()) - set(fields_by_name.keys())
        if unknown:
            raise ValueError(
                f"Per-signal override for {signal_id!r} contains unknown "
                f"field(s) {sorted(unknown)} for {cfg_cls.__name__}. "
                f"Valid fields: {sorted(fields_by_name.keys())}"
            )

        # Type-check each override value against the field's declared type
        for field_name, value in overrides.items():
            expected_type = fields_by_name[field_name].type
            # Resolve string annotations to actual types
            if isinstance(expected_type, str):
                _TYPE_MAP = {"float": float, "int": int, "str": str, "bool": bool}
                resolved = _TYPE_MAP.get(expected_type)
                if resolved is None:
                    continue
                expected_type = resolved
            # Accept int for float fields (JSON deserializes 1 as int)
            if expected_type is float and isinstance(value, int) and not isinstance(value, bool):
                continue
            if not isinstance(value, expected_type):
                raise TypeError(
                    f"Per-signal override for {signal_id!r}: field "
                    f"{field_name!r} expects {expected_type.__name__}, "
                    f"got {type(value).__name__} ({value!r})"
                )

        base_dict = dataclasses.asdict(base_config)
        base_dict.update(overrides)
        return cfg_cls(**base_dict)

    def resolve_ecg_config(self, signal_id: str) -> ECGProcessingConfig:
        """Return ECG config for *signal_id*, merging any per-signal overrides."""
        return self._resolve_sub_config(signal_id, "ecg", self.ecg)

    def resolve_accel_config(self, signal_id: str) -> AccelProcessingConfig:
        """Return accelerometry config for *signal_id*, merging overrides."""
        return self._resolve_sub_config(signal_id, "accel", self.accel)

    def resolve_gyro_config(self, signal_id: str) -> GyroProcessingConfig:
        """Return gyroscopy config for *signal_id*, merging overrides."""
        return self._resolve_sub_config(signal_id, "gyro", self.gyro)

    def resolve_resp_config(self, signal_id: str) -> RespiratoryProcessingConfig:
        """Return respiratory config for *signal_id*, merging any per-signal overrides."""
        return self._resolve_sub_config(signal_id, "resp", self.resp)

    def resolve_ppg_config(self, signal_id: str) -> PPGProcessingConfig:
        """Return PPG config for *signal_id*, merging any per-signal overrides."""
        return self._resolve_sub_config(signal_id, "ppg", self.ppg)

    # ------------------------------------------------------------------
    # Provenance helpers — diff, merge, default comparison
    # ------------------------------------------------------------------

    _SECTION_NAMES = ("ecg", "accel", "gyro", "resp", "ppg",
                      "generic_raw", "signal_quality", "chunked")

    @classmethod
    def default(cls) -> Tier1Config:
        """Return a pristine instance with all factory defaults."""
        return cls()

    def diff_from_default(self) -> Dict[str, Any]:
        """Return a dict of only the sections/fields that differ from defaults.

        Structure::

            {
                "ecg": {"peak_method": "hamilton2002", "bandpass_low_hz": 1.0},
                "resp": {"min_breath_interval_sec": 2.0},
                "per_signal_overrides": {"adi_ecg:ECG_II": {"peak_method": "hamilton2002"}},
                "analysis_mode": "experimental",   # bare str, not nested dict
                "frameworks": {"resp": "experimental_respbelt_v1", ...},
            }

        Sections where every field matches the default are omitted.
        Top-level scalar fields (``analysis_mode``) are stored as plain values,
        not wrapped in a nested dict.
        """
        default = self.default()
        diff: Dict[str, Any] = {}
        for section in self._SECTION_NAMES:
            mine = dataclasses.asdict(getattr(self, section))
            theirs = dataclasses.asdict(getattr(default, section))
            section_diff = {
                k: v for k, v in mine.items() if v != theirs.get(k)
            }
            if section_diff:
                diff[section] = section_diff
        if self.per_signal_overrides:
            diff["per_signal_overrides"] = {
                k: dict(v) for k, v in self.per_signal_overrides.items()
            }
        if self.analysis_mode != "recommended":
            diff["analysis_mode"] = self.analysis_mode
        if self.frameworks != RECOMMENDED_FRAMEWORKS:
            diff["frameworks"] = dict(self.frameworks)
        return diff

    def is_default(self) -> bool:
        """Return ``True`` if every field matches the factory default."""
        return not self.diff_from_default()

    def changed_sections(self) -> list[str]:
        """Return the names of sections with non-default values."""
        return list(self.diff_from_default().keys())

    def merge_with(self, overrides: Dict[str, Any]) -> Tier1Config:
        """Return a *new* config with per-section field overrides applied.

        *overrides* has the same shape as :meth:`to_dict` but may be
        partial — missing sections and fields are inherited from *self*.

        If *overrides* contains ``"per_signal_overrides"``, those are
        merged with *self*'s overrides (new keys added, existing keys
        updated).

        Example::

            custom = base.merge_with({"resp": {"min_breath_interval_sec": 2.0}})
        """
        base = self.to_dict()
        for section in self._SECTION_NAMES:
            if section in overrides and isinstance(overrides[section], dict):
                base[section].update(overrides[section])
        if "per_signal_overrides" in overrides:
            merged_pso = dict(base.get("per_signal_overrides", {}))
            for sig_id, sig_overrides in overrides["per_signal_overrides"].items():
                if sig_id in merged_pso:
                    merged_pso[sig_id] = {**merged_pso[sig_id], **sig_overrides}
                else:
                    merged_pso[sig_id] = sig_overrides
            # Remove empty override entries to avoid semantic noise
            merged_pso = {k: v for k, v in merged_pso.items() if v}
            base["per_signal_overrides"] = merged_pso
        if "analysis_mode" in overrides:
            base["analysis_mode"] = overrides["analysis_mode"]
        if "frameworks" in overrides and isinstance(overrides["frameworks"], dict):
            base["frameworks"] = {**base.get("frameworks", {}), **overrides["frameworks"]}
        return Tier1Config.from_dict(base)

    def diff_from(self, other: Tier1Config) -> Dict[str, Any]:
        """Return fields in *self* that differ from *other*.

        Same structure as :meth:`diff_from_default` but against an
        arbitrary baseline config.  Top-level scalar fields such as
        ``analysis_mode`` are stored as plain values, not nested dicts.
        """
        diff: Dict[str, Any] = {}
        for section in self._SECTION_NAMES:
            mine = dataclasses.asdict(getattr(self, section))
            theirs = dataclasses.asdict(getattr(other, section))
            section_diff = {
                k: v for k, v in mine.items() if v != theirs.get(k)
            }
            if section_diff:
                diff[section] = section_diff
        if self.per_signal_overrides != other.per_signal_overrides:
            diff["per_signal_overrides"] = {
                k: dict(v) for k, v in self.per_signal_overrides.items()
            }
        if self.analysis_mode != other.analysis_mode:
            diff["analysis_mode"] = self.analysis_mode
        if self.frameworks != other.frameworks:
            diff["frameworks"] = dict(self.frameworks)
        return diff


# ------------------------------------------------------------------
# Framework helpers
# ------------------------------------------------------------------

def recommended_tier1_config() -> Tier1Config:
    """Return a fresh ``Tier1Config`` locked to all recommended frameworks.

    Equivalent to ``Tier1Config()`` — all defaults are already the
    recommended values.  Use this as a named constructor when clarity
    matters (e.g. in tests).
    """
    return Tier1Config()


def apply_recommended_framework(
    config: Tier1Config, category: str
) -> Tier1Config:
    """Return a new config with *category* reset to its recommended framework.

    Resets the framework ID and the key sub-config fields that determine
    which processing path runs.  Other categories are unchanged.

    Raises ``ValueError`` if *category* is not a recognised signal category.
    """
    if category not in RECOMMENDED_FRAMEWORKS:
        raise ValueError(
            f"Unknown category {category!r}. "
            f"Valid categories: {sorted(RECOMMENDED_FRAMEWORKS.keys())}"
        )
    d = config.to_dict()
    new_frameworks = {**d.get("frameworks", {}), category: RECOMMENDED_FRAMEWORKS[category]}
    d["frameworks"] = new_frameworks

    # Reset the key field that selects the processing path for resp/ppg.
    if category == "resp":
        d["resp"]["cleaning_method"] = "neurokit2_khodadad2018"
        d["resp"]["respbelt_enabled"] = True  # respbelt is the recommended default
    elif category == "ppg":
        d["ppg"]["cleaning_method"] = "neurokit2_elgendi"
    elif category == "ecg":
        d["ecg"]["peak_method"] = "neurokit"

    # Re-evaluate top-level mode from framework IDs and sub-config fields.
    # Set analysis_mode="recommended" in the candidate so is_experimental()
    # evaluates only structural state (framework IDs, cleaning_method, etc.)
    # not the stored flag, which may carry a stale value from the input config.
    d["analysis_mode"] = "recommended"
    candidate = Tier1Config.from_dict(d)
    d["analysis_mode"] = "experimental" if is_experimental(candidate) else "recommended"

    return Tier1Config.from_dict(d)


def is_experimental(
    config: Tier1Config, category: str | None = None
) -> bool:
    """Return ``True`` if *config* (or just *category*) uses experimental settings.

    When *category* is given, only that signal category is checked.
    When *category* is ``None``, any experimental setting in any category
    triggers ``True``.
    """
    def _category_experimental(cat: str) -> bool:
        fw = config.frameworks.get(cat, RECOMMENDED_FRAMEWORKS.get(cat, ""))
        if fw not in RECOMMENDED_FRAMEWORKS.values():
            return True
        # Check key fields that override the framework choice.
        # Respiratory: respbelt is now the recommended primary path.
        # Only scipy_legacy (without respbelt) is considered experimental.
        if cat == "resp" and (
            not config.resp.respbelt_enabled
            and config.resp.cleaning_method == "scipy_legacy"
        ):
            return True
        if cat == "ppg" and config.ppg.cleaning_method != "neurokit2_elgendi":
            return True
        if cat == "ecg" and config.ecg.peak_method != "neurokit":
            return True
        return False

    if category is not None:
        return _category_experimental(category)

    return (
        config.analysis_mode != "recommended"
        or any(_category_experimental(cat) for cat in RECOMMENDED_FRAMEWORKS)
    )


def tier1_framework_summary(config: Tier1Config) -> Dict[str, str]:
    """Return ``{category: framework_id}`` for provenance and diagnostics.

    Overrides framework IDs with experimental markers for categories whose
    sub-config fields indicate an experimental path is active, even if the
    framework dict was not updated explicitly.
    """
    summary = dict(config.frameworks)
    summary["ecg"] = framework_id_for("ecg", config)
    summary["resp"] = framework_id_for("resp", config)
    summary["ppg"] = framework_id_for("ppg", config)
    return summary


def apply_ecg_age_preset(
    config: ECGProcessingConfig, preset: str,
) -> ECGProcessingConfig:
    """Return a new ECGProcessingConfig with min/max RR bounds from
    ``ECG_AGE_PRESETS[preset]``.  Other fields are preserved.

    Raises ValueError when *preset* is not a known key.
    """
    if preset not in ECG_AGE_PRESETS:
        raise ValueError(
            f"ECG age preset must be one of {sorted(ECG_AGE_PRESETS)}, "
            f"got {preset!r}"
        )
    min_rr, max_rr = ECG_AGE_PRESETS[preset]
    return dataclasses.replace(config, min_rr_ms=min_rr, max_rr_ms=max_rr)


def framework_id_for(category: str, config: Tier1Config) -> str:
    """Centralised single-category framework-ID derivation.

    All ``framework_id`` strings emitted in telemetry, methods text, and
    UI labels MUST flow through this helper so the three previously
    independent definitions cannot drift apart silently.

    Returns one of:
      - ``"recommended_<cat>_v1"`` — recommended pipeline
      - ``"alternative_<cat>_<lib>_v1"`` — alternate library at recommended quality
      - ``"experimental_<cat>_<variant>"`` — experimental path
    """
    if category == "ecg":
        return (
            "recommended_ecg_v1" if config.ecg.peak_method == "neurokit"
            else f"experimental_ecg_{config.ecg.peak_method}"
        )
    if category == "resp":
        if config.resp.respbelt_enabled:
            return "recommended_resp_v1"
        if config.resp.cleaning_method == "neurokit2_khodadad2018":
            return "alternative_resp_neurokit2_v1"
        return "experimental_resp_scipy_v1"
    if category == "ppg":
        if config.ppg.cleaning_method == "scipy_legacy":
            return "experimental_ppg_scipy_v1"
        return "recommended_ppg_v1"
    return config.frameworks.get(category, RECOMMENDED_FRAMEWORKS.get(category, "unknown"))


# ------------------------------------------------------------------
# Per-recording Tier1 provenance tracking
# ------------------------------------------------------------------

@dataclass
class Tier1SettingsProvenance:
    """Tracks whether a recording uses default or customised Tier1 settings.

    Stored per recording in the study's analysis_state.  At export time
    this enables the methods section to report exactly which
    recordings/sessions used the study-wide defaults and which had
    manually adjusted parameters.

    Attributes
    ----------
    recording_id : str
        Recording this provenance applies to (e.g. ``"rec_0001"``).
    uses_default : bool
        ``True`` if the recording ran with the study-wide default config.
    config_hash : str
        SHA-256 hash of the Tier1Config that was actually used.
    default_config_hash : str
        SHA-256 hash of the study-wide default Tier1Config at the time
        of processing, so reviewers can verify whether the default has
        changed since the recording was last processed.
    diff_from_default : dict[str, Any]
        Only the fields that differ from the study default.  Values are
        dicts for category sections (``ecg``, ``resp``, …) but may be
        plain scalars for top-level fields (e.g. ``analysis_mode`` is a
        ``str``).  Empty dict when ``uses_default`` is ``True``.
    effective_config : dict[str, Any]
        Full Tier1Config.to_dict() snapshot of the config that was
        actually used.  This preserves resolved settings for replay, but
        reproducibility also requires the same inputs, code, dependencies,
        runtime environment, stochastic state, and manual-edit history.
    """

    recording_id: str
    uses_default: bool
    config_hash: str
    default_config_hash: str
    diff_from_default: Dict[str, Any] = field(default_factory=dict)
    effective_config: Dict[str, Any] = field(default_factory=dict)
    per_signal_overrides_used: Dict[str, Dict[str, Any]] = field(
        default_factory=dict,
    )
    """Per-signal overrides that were active during this processing run.
    Keys are raw signal IDs, values are the override dicts that were
    applied.  Empty when all channels used category defaults."""
    processed_raw_signal_ids: list[str] = field(default_factory=list)
    """Raw signal IDs that were in scope for this recording's Tier 1 run.
    Enables later consumers to verify that provenance still matches the
    current recording-level raw-signal inventory."""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "uses_default": self.uses_default,
            "config_hash": self.config_hash,
            "default_config_hash": self.default_config_hash,
            "diff_from_default": self.diff_from_default,
            "effective_config": self.effective_config,
            "per_signal_overrides_used": self.per_signal_overrides_used,
            "processed_raw_signal_ids": list(self.processed_raw_signal_ids),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Tier1SettingsProvenance:
        return cls(
            recording_id=d["recording_id"],
            uses_default=d["uses_default"],
            config_hash=d["config_hash"],
            default_config_hash=d["default_config_hash"],
            diff_from_default=d.get("diff_from_default", {}),
            effective_config=d.get("effective_config", {}),
            per_signal_overrides_used=d.get(
                "per_signal_overrides_used", {},
            ),
            processed_raw_signal_ids=_ordered_unique_signal_ids(
                d.get("processed_raw_signal_ids", []),
            ),
        )

    @classmethod
    def create(
        cls,
        recording_id: str,
        effective_config: Tier1Config,
        study_default_config: Tier1Config,
        processed_signal_ids: list[str] | None = None,
    ) -> Tier1SettingsProvenance:
        """Build provenance by comparing the effective config to the study default."""
        if processed_signal_ids is None:
            effective_payload = effective_config.to_dict()
            study_default_payload = study_default_config.to_dict()
            filtered_effective_config = effective_config
            filtered_study_default_config = study_default_config
            processed_ids: list[str] = []
        else:
            processed_ids = _ordered_unique_signal_ids(processed_signal_ids)
            effective_payload = _filter_config_payload_to_signal_ids(
                effective_config.to_dict(),
                processed_ids,
            )
            study_default_payload = _filter_config_payload_to_signal_ids(
                study_default_config.to_dict(),
                processed_ids,
            )
            filtered_effective_config = Tier1Config.from_dict(effective_payload)
            filtered_study_default_config = Tier1Config.from_dict(
                study_default_payload,
            )

        diff = filtered_effective_config.diff_from(filtered_study_default_config)
        return cls(
            recording_id=recording_id,
            uses_default=not diff,
            config_hash=filtered_effective_config.compute_hash(),
            default_config_hash=filtered_study_default_config.compute_hash(),
            diff_from_default=diff,
            effective_config=effective_payload,
            per_signal_overrides_used={
                k: dict(v)
                for k, v in filtered_effective_config.per_signal_overrides.items()
            },
            processed_raw_signal_ids=processed_ids,
        )
