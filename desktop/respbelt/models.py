"""
Result and data models for respbelt.

All outputs are explicit, structured, and typed.  Missing values are
represented as ``np.nan`` (floats) or ``None`` (objects) --- the package
never forces a number when confidence is inadequate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Calibration status
# ---------------------------------------------------------------------------

class CalibrationStatus(str, Enum):
    """Whether calibrated-volume outputs are active."""

    UNCALIBRATED = "uncalibrated"
    CALIBRATED = "calibrated"
    FAILED = "calibration_failed"


# ---------------------------------------------------------------------------
# Artifact flags  (structured, not free-text)
# ---------------------------------------------------------------------------

@dataclass
class ArtifactFlags:
    """Per-window artifact indicators.

    Each flag is ``True`` when the corresponding configured heuristic
    condition is met. These are review indicators rather than verified
    artifact labels. A window with any flag set should be interpreted in
    context; exclusion remains a protocol-level decision.
    """

    flatline: bool = False
    clipping: bool = False
    low_band_power: bool = False
    high_motion: bool = False
    inconsistent_morphology: bool = False
    implausible_rate: bool = False
    estimator_disagreement: bool = False
    too_few_breaths: bool = False
    missing_data: bool = False

    @property
    def any_active(self) -> bool:
        """True if any flag is set."""
        return any(
            getattr(self, f.name)
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
        )

    @property
    def active_flags(self) -> List[str]:
        """Names of active artifact flags."""
        return [
            f.name
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
            if getattr(self, f.name)
        ]

    def as_dict(self) -> Dict[str, bool]:
        return {
            f.name: getattr(self, f.name)
            for f in self.__dataclass_fields__.values()  # type: ignore[attr-defined]
        }


# ---------------------------------------------------------------------------
# Per-breath record
# ---------------------------------------------------------------------------

@dataclass
class BreathRecord:
    """One detected respiratory cycle.

    Indices are relative to the *cleaned* signal array.  Times are in
    seconds from signal start.
    """

    breath_index: int
    insp_onset_idx: int
    insp_onset_sec: float
    peak_idx: int
    peak_sec: float
    exp_onset_idx: int
    exp_onset_sec: float
    trough_idx: int
    trough_sec: float
    cycle_duration_sec: float
    insp_duration_sec: float
    exp_duration_sec: float
    amplitude: float
    ie_ratio: float
    local_quality: float
    valid: bool
    is_sigh: bool = False
    """True when the breath meets Physiogazing's heuristic sigh-candidate rule.
    The rule uses relative belt excursion and is not a calibrated tidal-volume
    measure or validated human sigh classification."""
    sigh_amplitude_ratio: float = float("nan")
    """Ratio of this breath's amplitude to the local baseline
    amplitude that was active when the heuristic candidate rule ran. NaN when the
    baseline was insufficient (fewer than the configured minimum
    number of recent valid breaths)."""
    context_label: str = ""
    """Optional per-breath context label (e.g. "rest", "talking").
    Used to derive context-specific baselines for the sigh-candidate rule.
    Empty string = no context.  Populated by callers; respbelt does
    not assign contexts itself."""


# ---------------------------------------------------------------------------
# Per-window record
# ---------------------------------------------------------------------------

@dataclass
class WindowRecord:
    """Summary statistics for one analysis window."""

    window_index: int
    time_start_sec: float
    time_end_sec: float
    rr_td_bpm: float  # NaN if unavailable
    rr_fd_bpm: float
    rr_xcorr_bpm: float
    rr_fused_bpm: float
    depth_rel: float
    rvt: float  # NaN if not computed
    sqi: float
    confidence: float
    artifact_flags: ArtifactFlags = field(default_factory=ArtifactFlags)
    n_breaths: int = 0
    n_valid_breaths: int = 0
    n_sighs: int = 0
    """Count of heuristic sigh candidates within this window.

    A candidate is a breath whose relative belt excursion exceeds
    ``sigh_multiplier * local_baseline_amplitude`` and passes the configured
    rule. It is not a validated human sigh classification or an absolute
    tidal-volume measurement.
    """
    rr_td_trough_bpm: float = float("nan")
    """Trough-based time-domain RR (breaths/min).  Equivalent to
    NeuroKit2 rsp_rate(method='trough')."""
    templatematch_sqi: float = float("nan")
    """NeuroKit2-style template-match signal-quality index (0-1):
    mean correlation of each breath against the per-window template."""


# ---------------------------------------------------------------------------
# Dual-RIP phase record
# ---------------------------------------------------------------------------

@dataclass
class DualRIPPhaseRecord:
    """Per-window thoracoabdominal phase analysis (dual RIP only)."""

    window_index: int
    time_start_sec: float
    time_end_sec: float
    phase_angle_deg: float  # NaN if unavailable
    phase_coherence: float
    paradoxical: bool
    thorax_contribution_frac: float
    abdomen_contribution_frac: float


# ---------------------------------------------------------------------------
# Diagnostics container
# ---------------------------------------------------------------------------

@dataclass
class DiagnosticsBundle:
    """Intermediate arrays for debugging and visualization.

    Only populated when ``config.return_diagnostics`` is True.
    """

    raw_signal: Optional[np.ndarray] = None
    detrended_signal: Optional[np.ndarray] = None
    filtered_signal: Optional[np.ndarray] = None
    peak_indices: Optional[np.ndarray] = None
    trough_indices: Optional[np.ndarray] = None
    analytic_envelope: Optional[np.ndarray] = None
    welch_freqs: Optional[np.ndarray] = None
    welch_psd: Optional[np.ndarray] = None
    sqi_components: Optional[Dict[str, np.ndarray]] = None
    # Dual RIP specifics
    thorax_filtered: Optional[np.ndarray] = None
    abdomen_filtered: Optional[np.ndarray] = None
    sum_signal: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# Navigation recommendation
# ---------------------------------------------------------------------------

@dataclass
class AnalysisRecommendation:
    """Output of :func:`recommend_analysis_path`."""

    recommended_flow: str
    recommended_config: Any  # RespBeltConfig (avoid circular import)
    allowed_outputs: List[str]
    warnings: List[str]
    tuning_priorities: List[str]
    explanation: str


# ---------------------------------------------------------------------------
# Top-level result
# ---------------------------------------------------------------------------

@dataclass
class RespBeltResult:
    """Top-level structured result from belt processing.

    Fields are ``None`` when the corresponding data was not requested or
    could not be computed.  Numeric outputs are ``np.nan`` for windows
    where confidence was inadequate --- honest missingness over false
    precision.
    """

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    config_used: Optional[Any] = None  # RespBeltConfig
    warnings: List[str] = field(default_factory=list)
    calibration_status: CalibrationStatus = CalibrationStatus.UNCALIBRATED

    # Signals
    cleaned_signal: Optional[np.ndarray] = None
    cleaned_thorax_signal: Optional[np.ndarray] = None
    cleaned_abdomen_signal: Optional[np.ndarray] = None
    analysis_fs: float = 50.0

    # Tables
    breath_table: Optional[pd.DataFrame] = None
    window_table: Optional[pd.DataFrame] = None
    dual_rip_phase_table: Optional[pd.DataFrame] = None

    # Lists (structured access)
    breath_records: Optional[List[BreathRecord]] = None
    window_records: Optional[List[WindowRecord]] = None
    dual_rip_phase_records: Optional[List[DualRIPPhaseRecord]] = None

    # Diagnostics
    diagnostics: Optional[DiagnosticsBundle] = None

    # Summary
    summary_rr_bpm: float = np.nan
    summary_rr_std_bpm: float = np.nan
    summary_depth_rel_median: float = np.nan
    summary_mean_sqi: float = np.nan
    summary_valid_window_frac: float = np.nan
    total_breaths: int = 0
    valid_breaths: int = 0
    duration_sec: float = 0.0
    n_sighs: int = 0
    """Count of heuristic sigh candidates across the full recording.

    A candidate is a valid breath whose belt-derived relative excursion
    exceeds ``config.sigh_multiplier`` times the local baseline amplitude and
    passes the configured rule. It is not a validated human classification or
    an absolute tidal-volume measurement.
    """
    sigh_rate_per_min: float = np.nan
    """Heuristic sigh-candidate count per minute.

    Computed as ``n_sighs / duration_sec * 60``; NaN when duration is 0.
    """


def breath_records_to_dataframe(records: Sequence[BreathRecord]) -> pd.DataFrame:
    """Convert a list of :class:`BreathRecord` to a :class:`pandas.DataFrame`."""
    if not records:
        return pd.DataFrame()
    rows = []
    for r in records:
        rows.append({
            "breath_index": r.breath_index,
            "insp_onset_idx": r.insp_onset_idx,
            "insp_onset_sec": r.insp_onset_sec,
            "peak_idx": r.peak_idx,
            "peak_sec": r.peak_sec,
            "exp_onset_idx": r.exp_onset_idx,
            "exp_onset_sec": r.exp_onset_sec,
            "trough_idx": r.trough_idx,
            "trough_sec": r.trough_sec,
            "cycle_duration_sec": r.cycle_duration_sec,
            "insp_duration_sec": r.insp_duration_sec,
            "exp_duration_sec": r.exp_duration_sec,
            "amplitude": r.amplitude,
            "ie_ratio": r.ie_ratio,
            "local_quality": r.local_quality,
            "valid": r.valid,
            "is_sigh": r.is_sigh,
            "sigh_amplitude_ratio": r.sigh_amplitude_ratio,
            "context_label": r.context_label,
        })
    return pd.DataFrame(rows)


def window_records_to_dataframe(records: Sequence[WindowRecord]) -> pd.DataFrame:
    """Convert a list of :class:`WindowRecord` to a :class:`pandas.DataFrame`."""
    if not records:
        return pd.DataFrame()
    rows = []
    for r in records:
        d = {
            "window_index": r.window_index,
            "time_start_sec": r.time_start_sec,
            "time_end_sec": r.time_end_sec,
            "rr_td_bpm": r.rr_td_bpm,
            "rr_fd_bpm": r.rr_fd_bpm,
            "rr_xcorr_bpm": r.rr_xcorr_bpm,
            "rr_fused_bpm": r.rr_fused_bpm,
            "depth_rel": r.depth_rel,
            "rvt": r.rvt,
            "sqi": r.sqi,
            "confidence": r.confidence,
            "n_breaths": r.n_breaths,
            "n_valid_breaths": r.n_valid_breaths,
            "n_sighs": r.n_sighs,
            "rr_td_trough_bpm": r.rr_td_trough_bpm,
            "templatematch_sqi": r.templatematch_sqi,
        }
        for flag_name, flag_val in r.artifact_flags.as_dict().items():
            d[f"artifact_{flag_name}"] = flag_val
        rows.append(d)
    return pd.DataFrame(rows)


def phase_records_to_dataframe(
    records: Sequence[DualRIPPhaseRecord],
) -> pd.DataFrame:
    """Convert dual-RIP phase records to a DataFrame."""
    if not records:
        return pd.DataFrame()
    rows = []
    for r in records:
        rows.append({
            "window_index": r.window_index,
            "time_start_sec": r.time_start_sec,
            "time_end_sec": r.time_end_sec,
            "phase_angle_deg": r.phase_angle_deg,
            "phase_coherence": r.phase_coherence,
            "paradoxical": r.paradoxical,
            "thorax_contribution_frac": r.thorax_contribution_frac,
            "abdomen_contribution_frac": r.abdomen_contribution_frac,
        })
    return pd.DataFrame(rows)
