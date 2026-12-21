"""
Configuration dataclasses for the respbelt package.

Every processing knob is explicit and documented.  The package starts with
a general-purpose parameter profile and exposes fine-tuning controls for
advanced users.  The defaults are starting values, not a validated optimum
for every belt, placement, population, or acquisition context.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class BeltKind(str, Enum):
    """Sensor technology family."""

    RIP = "rip"
    PIEZO = "piezo"
    PVDF = "pvdf"
    UNKNOWN = "unknown"


class SensorLayout(str, Enum):
    """Physical sensor arrangement."""

    SINGLE_BELT = "single_belt"
    DUAL_RIP = "dual_rip"


class BeltLocation(str, Enum):
    """Belt placement on the body."""

    ABDOMEN = "abdomen"
    THORAX = "thorax"
    SUM = "sum"
    UNKNOWN = "unknown"


class AnalysisMode(str, Enum):
    """Context-driven preset selector."""

    GENERAL = "general"
    REST = "rest"
    SLEEP = "sleep"
    SPEECH = "speech"
    AMBULATORY = "ambulatory"


class FusionPolicy(str, Enum):
    """How to fuse time-domain and frequency-domain RR estimates."""

    TD_PREFERRED = "td_preferred"
    FD_PREFERRED = "fd_preferred"
    XCORR_PREFERRED = "xcorr_preferred"
    """Give the autocorrelation-period estimator priority. The SPEECH
    preset selects this as a research heuristic; superiority for speech
    recordings has not been externally validated."""
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    MEDIAN = "median"


class DepthNormalization(str, Enum):
    """How to normalize relative depth values."""

    NONE = "none"
    SESSION_MEDIAN = "session_median"
    WINDOW_MEDIAN = "window_median"
    SESSION_MAX = "session_max"


# ---------------------------------------------------------------------------
# Main configuration
# ---------------------------------------------------------------------------

@dataclass
class RespBeltConfig:
    """Full processing configuration for respiratory belt analysis.

    Start with :func:`make_config` or the ``GENERAL_DEFAULTS`` and override
    only the parameters you need.

    Attributes
    ----------
    belt_kind : BeltKind
        Sensor technology.  Affects default filter bands and fusion policy.
    sensor_layout : SensorLayout
        ``single_belt`` or ``dual_rip``.
    location : BeltLocation
        Belt placement.  Informational for single belt; structural for dual RIP.
    mode : AnalysisMode
        Context preset applied on top of belt-specific defaults.
    analysis_fs : float
        Target sampling rate (Hz) after optional resampling.
    window_sec : float
        Analysis window duration in seconds.
    step_sec : float
        Hop between consecutive windows in seconds.

    # --- Preprocessing -------------------------------------------------------
    detrend : bool
        Remove slow baseline drift before filtering.
    detrend_type : str
        ``"linear"`` or ``"constant"`` (passed to ``scipy.signal.detrend``).
    hampel_enabled : bool
        Run Hampel spike suppression before filtering.
    hampel_window_sec : float
        Half-window size (seconds) for Hampel filter; converted to
        samples at the post-resample ``analysis_fs``.
    hampel_threshold : float
        Number of MADs to flag an outlier.
    filter_low_hz : float
        Bandpass low cutoff (Hz).
    filter_high_hz : float
        Bandpass high cutoff (Hz).
    filter_order : int
        Butterworth filter order.
    resample : bool
        Downsample to ``analysis_fs`` if the input rate is higher.

    # --- Detection -----------------------------------------------------------
    peak_prominence_fraction : float
        Minimum prominence as a fraction of the signal's IQR. A candidate
        inside one maximum cycle is also compared with the weaker of its
        two adjacent peak prominences using this fraction.
    min_breath_duration_sec : float
        Minimum interval between consecutive peaks (seconds).
    max_breath_duration_sec : float
        Maximum interval; cycles longer than this are flagged.
    rr_min_bpm : float
        Physiological lower bound for respiratory rate (breaths/min).
    rr_max_bpm : float
        Physiological upper bound for respiratory rate (breaths/min).
    welch_segment_sec : float
        Segment length for Welch PSD (seconds).

    # --- Quality -------------------------------------------------------------
    sqi_threshold : float
        Windows below this SQI are output as NaN / missing.
    confidence_threshold : float
        Windows below this confidence are output as NaN / missing.
    flatline_var_threshold : float
        Variance below this fraction of session variance → flatline flag.
    clipping_quantile : float
        Fraction of range within which samples are flagged as clipped.
    band_power_min_fraction : float
        Minimum respiratory-band power fraction for adequate SQI.
    motion_penalty_weight : float
        Extra penalty applied to SQI for motion-corrupted windows.

    # --- Fusion --------------------------------------------------------------
    fusion_policy : FusionPolicy
        Strategy for combining TD / FD / xcorr RR estimates.
    estimator_disagreement_bpm : float
        BPM difference between TD and FD beyond which we flag disagreement.

    # --- Depth / RVT ---------------------------------------------------------
    compute_rvt : bool
        Compute respiratory volume per time (RVT).
    depth_normalization : DepthNormalization
        How to normalize relative depth values.

    # --- Calibration ---------------------------------------------------------
    calibration_enabled : bool
        Whether calibrated-volume outputs are produced.  Requires a
        reference signal; raises if enabled without one.

    # --- Dual RIP ------------------------------------------------------------
    dual_compute_sum : bool
        Compute thorax + abdomen sum channel for dual RIP.
    dual_compute_phase : bool
        Compute thoracoabdominal phase / asynchrony.

    # --- Diagnostics ---------------------------------------------------------
    return_breath_table : bool
        Include per-breath table in the result.
    return_window_table : bool
        Include per-window summary table in the result.
    return_diagnostics : bool
        Attach intermediate arrays for debugging.
    generate_plots : bool
        Generate diagnostic plots (requires matplotlib).
    """

    # Belt / context
    belt_kind: BeltKind = BeltKind.UNKNOWN
    sensor_layout: SensorLayout = SensorLayout.SINGLE_BELT
    location: BeltLocation = BeltLocation.UNKNOWN
    mode: AnalysisMode = AnalysisMode.GENERAL

    # Sampling
    analysis_fs: float = 50.0
    window_sec: float = 30.0
    step_sec: float = 5.0

    # Preprocessing
    detrend: bool = True
    detrend_type: str = "linear"
    hampel_enabled: bool = True
    hampel_window_sec: float = 0.5
    """Half-window in SECONDS, converted to samples at preprocess time
    using the post-resample ``analysis_fs``.  Seconds rather than
    samples because a samples-based window is fs-dependent and
    collapses to sub-100 ms spans at typical respiratory sampling
    rates, which would obliterate legitimate slow breath peaks (sleep
    studies, 3 bpm).  The same value is used by the rate path and the
    companion depth path."""
    hampel_threshold: float = 3.0
    filter_low_hz: float = 0.05
    filter_high_hz: float = 1.0
    filter_order: int = 2
    resample: bool = True

    # Detection
    peak_prominence_fraction: float = 0.15
    min_breath_duration_sec: float = 1.0
    max_breath_duration_sec: float = 15.0
    rr_min_bpm: float = 4.0
    rr_max_bpm: float = 60.0
    welch_segment_sec: float = 15.0

    # Quality
    sqi_threshold: float = 0.3
    confidence_threshold: float = 0.3
    flatline_var_threshold: float = 0.01
    clipping_quantile: float = 0.005
    band_power_min_fraction: float = 0.3
    motion_penalty_weight: float = 0.15

    # Fusion
    fusion_policy: FusionPolicy = FusionPolicy.CONFIDENCE_WEIGHTED
    estimator_disagreement_bpm: float = 4.0

    # Depth
    compute_rvt: bool = False
    depth_normalization: DepthNormalization = DepthNormalization.NONE

    amplitude_method: str = "standard"
    """Per-breath amplitude formula.  Options:
    - ``"standard"`` (default): peak - preceding_trough.  Matches
      NeuroKit2 ``rsp_amplitude(method='standard')``.
    - ``"prepost"``: mean of (peak - preceding_trough) and
      (peak - succeeding_trough).  Less sensitive to asymmetric
      breaths (e.g. talking windows where expiration is prolonged).
      Matches NeuroKit2 ``rsp_amplitude(method='prepost')``.
    """

    # --- Separate depth-signal preprocessing path ---------------------------
    use_separate_depth_signal: bool = False
    """When True, amplitude extraction runs on a SEPARATE
    lightly-filtered signal rather than the rate/detection signal.

    The rate/detection bandpass (0.05-1.0 Hz default) can attenuate
    components outside that band.  This option measures amplitude from a
    companion signal with different filtering while retaining peak/trough
    indices from the primary cleaned signal.  It changes the measured
    amplitude and may also retain additional drift or motion; it does not,
    by itself, establish greater fidelity to unobserved tidal volume.
    Validate the choice for the device and protocol."""

    depth_filter_low_hz: float = 0.0
    """High-pass cutoff (Hz) for the depth signal.  Default 0.0 means
    no high-pass (detrend only).  Set to a small positive value (e.g.
    0.02) if baseline drift dominates the recording."""

    depth_filter_high_hz: float = 1.5
    """Low-pass cutoff (Hz) for the depth signal.  The default 1.5 Hz
    is the nominal upper passband edge; actual amplitude attenuation and
    artifact retention depend on the filter response and acquisition.
    This value is a processing default, not a validated physiology bound."""

    depth_hampel_enabled: bool = False
    """Apply Hampel spike suppression to the depth signal.  Default
    False; amplitude measurement is more sensitive to Hampel's
    replacement than peak timing, so keep it off unless the recording
    has visible isolated spikes that bleed into breath amplitudes."""

    detection_method: str = "peaks_troughs"
    """Breath-event detector.  Options:
    - ``"peaks_troughs"`` (default): min-max peak/trough pairing on
      the bandpassed signal.
    - ``"slope_onsets"``: positive-going zero crossings of the first
      derivative identify inspiration onsets; peaks are the local
      maxima between consecutive onsets.

    SPEECH and AMBULATORY modes default to ``"slope_onsets"`` via the
    mode preset. That preset is an operational heuristic, not validation
    of the detector for those contexts."""

    # Calibration
    calibration_enabled: bool = False

    # Dual RIP
    dual_compute_sum: bool = True
    dual_compute_phase: bool = True
    phase_angle_method: str = "hilbert"
    """Algorithm used to compute the thoracoabdominal phase angle on
    dual-RIP windows.  ``"hilbert"`` (default) is the broadband
    Hilbert-derived instantaneous phase difference -- fast but
    discloses divergence from Konno-Mead Lissajous for non-sinusoidal
    waveforms.  ``"konno_mead"`` uses the classical mid-excursion
    Lissajous intercept ratio (Konno & Mead 1967), with correlation-
    based quadrant resolution so anti-phase is 180 rather than 0
    degrees.  Both are research-preview screening estimators and are
    not standalone clinical diagnostics."""

    # Output control
    return_breath_table: bool = True
    return_window_table: bool = True
    return_diagnostics: bool = False
    generate_plots: bool = False

    # Observability hook.  When set, the respbelt processor emits
    # structured events at decision branches (detection method chosen,
    # flatline suspected, SQI gate, sigh counts, calibration result
    # etc.) so Physiogazing's self_improve analyser can parse them.  Pass
    # a callable with signature diag_emit(action: str, data: dict,
    # level: str = "info") -- the Tier 1 pipeline wires it to
    # nova_services.diagnostic_recorder.diag.event.  None disables.
    diag_emit: Optional[Callable[..., None]] = field(
        default=None, repr=False, compare=False,
    )

    # --- Sigh detection -----------------------------------------------------
    sigh_detection_enabled: bool = True
    """Flag heuristic sigh candidates whose relative excursion exceeds
    ``sigh_multiplier`` times a local relative-excursion baseline. This is not
    calibrated tidal volume or a validated human sigh classifier."""

    sigh_multiplier: float = 2.0
    """Relative-excursion ratio above which a breath is labelled a sigh
    candidate. The 2.0 default is an explicit software heuristic. Cherniack
    (1981) and Vlemincx et al. (2013) provide physiological context but do not
    validate this exact rule or its configured 1.5--3.0 UI range. Lower values
    mechanically flag more candidates; sensitivity/specificity are unknown
    without labelled validation data."""

    sigh_baseline_breaths: int = 10
    """Number of recent valid breaths used to compute the rolling baseline.
    The choice changes adaptation and candidate labels and is not a validated
    optimum."""

    sigh_baseline_mode: str = "rolling_median"
    """Aggregation method for local baseline.  Options:
    ``"rolling_median"`` (default, robust to outlier breaths) or
    ``"rolling_trimmed_mean"`` (20% trimmed)."""

    sigh_min_quality: float = 0.5
    """Per-breath local_quality threshold below which a breath is NOT
    considered for sigh classification (avoids flagging low-quality
    windows as sighs)."""

    sigh_separate_context_baselines: bool = True
    """When True, baseline is computed only over recent valid breaths
    with the SAME ``context_label`` as the candidate breath.  Required
    for defensible rest-vs-talking comparisons because talking changes
    the respiratory pattern enough that pooling baselines is
    misleading."""

    def __post_init__(self) -> None:
        """Validate invariants at construction time.

        Surfaces config errors immediately rather than letting them
        cascade into deep-pipeline failures (NaN outputs, scipy filter-
        design exceptions, division by zero in window aggregation).
        """
        if self.analysis_fs <= 0:
            raise ValueError(f"analysis_fs must be > 0, got {self.analysis_fs}")
        if self.window_sec <= 0:
            raise ValueError(f"window_sec must be > 0, got {self.window_sec}")
        if self.step_sec <= 0:
            raise ValueError(f"step_sec must be > 0, got {self.step_sec}")
        if self.step_sec > self.window_sec:
            raise ValueError(
                f"step_sec ({self.step_sec}) must be <= window_sec "
                f"({self.window_sec}); larger steps drop windows entirely."
            )
        if self.filter_low_hz <= 0:
            raise ValueError(f"filter_low_hz must be > 0, got {self.filter_low_hz}")
        if self.filter_high_hz <= self.filter_low_hz:
            raise ValueError(
                f"filter_high_hz ({self.filter_high_hz}) must be > "
                f"filter_low_hz ({self.filter_low_hz})"
            )
        if self.filter_high_hz >= self.analysis_fs / 2:
            raise ValueError(
                f"filter_high_hz ({self.filter_high_hz}) must be < Nyquist "
                f"({self.analysis_fs / 2}) for analysis_fs={self.analysis_fs}"
            )
        if self.filter_order < 1:
            raise ValueError(f"filter_order must be >= 1, got {self.filter_order}")
        if (
            (self.hampel_enabled or self.depth_hampel_enabled)
            and self.hampel_window_sec <= 0
        ):
            raise ValueError(
                f"hampel_window_sec must be > 0 when Hampel suppression is "
                f"enabled, got {self.hampel_window_sec}"
            )
        if self.rr_min_bpm <= 0:
            raise ValueError(f"rr_min_bpm must be > 0, got {self.rr_min_bpm}")
        if self.rr_max_bpm <= self.rr_min_bpm:
            raise ValueError(
                f"rr_max_bpm ({self.rr_max_bpm}) must be > "
                f"rr_min_bpm ({self.rr_min_bpm})"
            )
        if self.min_breath_duration_sec <= 0:
            raise ValueError(
                f"min_breath_duration_sec must be > 0, got {self.min_breath_duration_sec}"
            )
        if self.max_breath_duration_sec <= self.min_breath_duration_sec:
            raise ValueError(
                f"max_breath_duration_sec ({self.max_breath_duration_sec}) must be > "
                f"min_breath_duration_sec ({self.min_breath_duration_sec})"
            )
        if not (0 < self.peak_prominence_fraction < 1):
            raise ValueError(
                f"peak_prominence_fraction must be in (0, 1), got "
                f"{self.peak_prominence_fraction}"
            )
        if not (0 <= self.sqi_threshold <= 1):
            raise ValueError(
                f"sqi_threshold must be in [0, 1], got {self.sqi_threshold}"
            )
        if not (0 <= self.confidence_threshold <= 1):
            raise ValueError(
                f"confidence_threshold must be in [0, 1], got {self.confidence_threshold}"
            )
        if self.welch_segment_sec <= 0:
            raise ValueError(
                f"welch_segment_sec must be > 0, got {self.welch_segment_sec}"
            )
        if self.welch_segment_sec > self.window_sec:
            raise ValueError(
                f"welch_segment_sec ({self.welch_segment_sec}) must be <= "
                f"window_sec ({self.window_sec}); Welch needs the segment to "
                f"fit inside the analysis window."
            )
        if self.sigh_multiplier <= 1.0:
            raise ValueError(
                f"sigh_multiplier must be > 1.0 (a sigh must be LARGER than "
                f"baseline by definition), got {self.sigh_multiplier}"
            )
        if self.sigh_baseline_breaths < 3:
            raise ValueError(
                f"sigh_baseline_breaths must be >= 3 for a meaningful "
                f"baseline, got {self.sigh_baseline_breaths}"
            )
        if self.sigh_baseline_mode not in ("rolling_median", "rolling_trimmed_mean"):
            raise ValueError(
                f"sigh_baseline_mode must be 'rolling_median' or "
                f"'rolling_trimmed_mean', got {self.sigh_baseline_mode!r}"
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
        if not (0.0 <= self.sigh_min_quality <= 1.0):
            raise ValueError(
                f"sigh_min_quality must be in [0, 1], got {self.sigh_min_quality}"
            )
        if self.phase_angle_method not in ("hilbert", "konno_mead"):
            raise ValueError(
                f"phase_angle_method must be 'hilbert' or 'konno_mead', "
                f"got {self.phase_angle_method!r}"
            )


# ---------------------------------------------------------------------------
# Belt-specific base profiles
# ---------------------------------------------------------------------------

def _rip_base() -> Dict[str, Any]:
    """Overrides for RIP / inductance belts."""
    return {
        "belt_kind": BeltKind.RIP,
        "filter_low_hz": 0.05,
        "filter_high_hz": 1.0,
        "fusion_policy": FusionPolicy.TD_PREFERRED,
        "peak_prominence_fraction": 0.12,
    }


def _piezo_base() -> Dict[str, Any]:
    """Parameter overrides assigned to piezo / PVDF belts."""
    return {
        "belt_kind": BeltKind.PIEZO,
        "filter_low_hz": 0.08,
        "filter_high_hz": 0.8,
        "fusion_policy": FusionPolicy.FD_PREFERRED,
        "peak_prominence_fraction": 0.20,
        "motion_penalty_weight": 0.25,
    }


_BELT_PROFILES: Dict[BeltKind, Dict[str, Any]] = {
    BeltKind.RIP: _rip_base(),
    BeltKind.PIEZO: _piezo_base(),
    BeltKind.PVDF: _piezo_base(),
    # Explicit fallback only; not validated as optimal or safest for an
    # unidentified sensor.
    BeltKind.UNKNOWN: _piezo_base(),
}

# ---------------------------------------------------------------------------
# Context-mode presets
# ---------------------------------------------------------------------------

MODE_PRESETS: Dict[AnalysisMode, Dict[str, Any]] = {
    AnalysisMode.GENERAL: {},
    AnalysisMode.REST: {
        "filter_high_hz": 0.8,
        "rr_max_bpm": 30.0,
        "sqi_threshold": 0.25,
    },
    AnalysisMode.SLEEP: {
        "window_sec": 60.0,
        "step_sec": 10.0,
        "filter_low_hz": 0.04,
        "filter_high_hz": 0.7,
        "rr_min_bpm": 3.0,
        "rr_max_bpm": 30.0,
        "max_breath_duration_sec": 20.0,
        "sqi_threshold": 0.20,
    },
    AnalysisMode.SPEECH: {
        "filter_high_hz": 1.2,
        "peak_prominence_fraction": 0.10,
        "rr_max_bpm": 45.0,
        "sqi_threshold": 0.25,
        # Speech / talking preset: give the autocorrelation-period estimator
        # more weight than peak-based time-domain RR. This is an explicit
        # research heuristic, not an externally validated optimum.
        "fusion_policy": FusionPolicy.XCORR_PREFERRED,
        # Slope-based onset detection is motivated by MacIntyre & Werner
        # (2023); their dual-RIP evaluation does not validate this exact
        # implementation or these defaults.
        "detection_method": "slope_onsets",
    },
    AnalysisMode.AMBULATORY: {
        "filter_high_hz": 1.2,
        "sqi_threshold": 0.45,
        "confidence_threshold": 0.45,
        "motion_penalty_weight": 0.30,
        "peak_prominence_fraction": 0.20,
        "fusion_policy": FusionPolicy.CONFIDENCE_WEIGHTED,
    },
}


# ---------------------------------------------------------------------------
# Config factory
# ---------------------------------------------------------------------------

def make_config(
    belt_kind: str | BeltKind = "unknown",
    mode: str | AnalysisMode = "general",
    *,
    sensor_layout: str | SensorLayout = "single_belt",
    location: str | BeltLocation = "unknown",
    overrides: Optional[Dict[str, Any]] = None,
) -> RespBeltConfig:
    """Build a :class:`RespBeltConfig` by layering belt + mode + user overrides.

    Parameters
    ----------
    belt_kind : str or BeltKind
        Sensor technology.
    mode : str or AnalysisMode
        Context preset.
    sensor_layout : str or SensorLayout
        Physical arrangement.
    location : str or BeltLocation
        Belt placement.
    overrides : dict, optional
        Key-value overrides applied last (highest priority).

    Returns
    -------
    RespBeltConfig
        Fully resolved configuration.

    Examples
    --------
    >>> cfg = make_config("rip", "rest", location="abdomen")
    >>> cfg.filter_low_hz
    0.05
    """
    belt_kind_e = BeltKind(belt_kind) if isinstance(belt_kind, str) else belt_kind
    mode_e = AnalysisMode(mode) if isinstance(mode, str) else mode
    layout_e = SensorLayout(sensor_layout) if isinstance(sensor_layout, str) else sensor_layout
    loc_e = BeltLocation(location) if isinstance(location, str) else location

    # Start from defaults
    cfg = RespBeltConfig()

    # Layer 1: belt-specific base
    belt_overrides = _BELT_PROFILES.get(belt_kind_e, _BELT_PROFILES[BeltKind.UNKNOWN])
    for k, v in belt_overrides.items():
        setattr(cfg, k, v)

    # Layer 2: mode preset
    mode_overrides = MODE_PRESETS.get(mode_e, {})
    for k, v in mode_overrides.items():
        setattr(cfg, k, v)

    # Layer 3: structural fields
    cfg.belt_kind = belt_kind_e
    cfg.sensor_layout = layout_e
    cfg.location = loc_e
    cfg.mode = mode_e

    # Layer 4: user overrides (highest priority)
    if overrides:
        # Map field name -> declared type for enum coercion.  Without
        # this an override like {"fusion_policy": "median"} would store
        # a plain string and downstream comparisons against
        # FusionPolicy.MEDIAN silently return False.
        _field_types = {
            f.name: f.type for f in cfg.__dataclass_fields__.values()
        }
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(
                    f"Unknown config key {k!r}.  Valid keys: "
                    f"{sorted(f.name for f in cfg.__dataclass_fields__.values())}"
                )
            # Coerce strings to declared enum types.  We compare the
            # declared type's string form against known enum classes
            # rather than the type object itself because dataclass
            # fields may carry forward-references as strings.
            if isinstance(v, str):
                ft = _field_types.get(k)
                ft_name = getattr(ft, "__name__", str(ft))
                if "BeltKind" in ft_name:
                    v = BeltKind(v)
                elif "AnalysisMode" in ft_name:
                    v = AnalysisMode(v)
                elif "SensorLayout" in ft_name:
                    v = SensorLayout(v)
                elif "BeltLocation" in ft_name:
                    v = BeltLocation(v)
                elif "FusionPolicy" in ft_name:
                    v = FusionPolicy(v)
                elif "DepthNormalization" in ft_name:
                    v = DepthNormalization(v)
            setattr(cfg, k, v)

    # Re-run __post_init__ to catch invariants violated by overrides
    # (window_sec/step_sec/filter cutoffs etc.).
    cfg.__post_init__()

    return cfg


def _config_as_dict(cfg: RespBeltConfig) -> Dict[str, Any]:
    """Serialize a config to a plain dict (enum values as strings).

    Callable fields (e.g. ``diag_emit``) are stringified to their repr
    so the dict remains JSON-serialisable for provenance export.
    """
    out: Dict[str, Any] = {}
    for f in cfg.__dataclass_fields__:
        v = getattr(cfg, f)
        if isinstance(v, Enum):
            v = v.value
        elif callable(v):
            v = f"<callable: {getattr(v, '__name__', repr(v))}>"
        out[f] = v
    return out
