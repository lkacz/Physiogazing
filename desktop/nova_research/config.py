"""
QCConfig and sub-configuration dataclasses for the NOVA QC pipeline.

Several blood-pressure QC bounds are adapted from Li et al. (2009), Table 1;
local adaptations are identified below and are not universal clinical limits.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from numbers import Integral, Real
from typing import Any, Dict


def _filter_known_fields(cls, d: dict) -> dict:
    """Validate and return fields for *cls* without silent information loss.

    Scientific replay fails closed when a newer configuration contains fields
    this code does not understand. Silently dropping such fields could change
    analysis behavior while preserving an apparently valid configuration.
    """
    if not isinstance(d, dict):
        raise ValueError(
            f"{cls.__name__} configuration section must be an object"
        )
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(
            f"{cls.__name__} contains unknown field(s): {unknown}. "
            "Replay is blocked because this code cannot verify their effect."
        )
    return dict(d)

MAD_CONSISTENCY_CONSTANT = 1.4826
"""Scale factor so that MAD * 1.4826 estimates the standard deviation
of a normal distribution.  Equals 1 / Phi^{-1}(3/4) where Phi^{-1} is
the standard normal quantile function (Hampel 1974)."""

QC_CONFIG_SCHEMA_VERSION = "1.0.0"


@dataclass
class TimebaseConfig:
    """Controls how beat timestamps from different files are merged."""

    merge_tolerance_sec: float = 0.1
    """Maximum time difference (seconds) to consider two rows as the same beat."""

    merge_tolerance_auto_adjust: bool = True
    """If True, auto-adjust tolerance based on median IBI when it is very short."""


@dataclass
class BPRulesConfig:
    """Physiologic plausibility bounds for blood-pressure and heart-rate.

    Li et al. (2009), Table 1 / jSQI supplies several source thresholds.
    Physiogazing locally raises ``sbp_min`` from 20 to 50 mmHg, lowers
    ``dbp_max`` from 300 to 200 mmHg, and sets ``pp_max`` to 150 mmHg.
    These operational QC defaults are not Li et al. thresholds and must not
    be interpreted as universal perfusion or clinical decision boundaries.
    ``delta_t_max`` (0.667 s, approximately 2/3 s) follows the source.
    """

    sbp_min: float = 50.0
    sbp_max: float = 300.0
    dbp_min: float = 20.0
    dbp_max: float = 200.0
    map_min: float = 30.0
    map_max: float = 200.0
    pp_min: float = 20.0
    pp_max: float = 150.0
    hr_min: float = 20.0
    hr_max: float = 200.0
    delta_sbp_max: float = 20.0
    delta_dbp_max: float = 20.0
    delta_t_max: float = 0.667

    ibi_min_ms: float = 300.0
    ibi_max_ms: float = 2000.0

    min_beat_count: int = 30
    """Operational beat-count threshold for the QC insufficiency flag.

    Signals with fewer beats are flagged BEAT_COUNT_INSUFFICIENT.
    Thirty beats is a local default, not an ESC/NASPE Task Force minimum and
    not evidence that every statistic is reliable.  Metric-specific duration,
    stationarity, continuity, and data-quality requirements still apply.
    """


@dataclass
class RhythmConfig:
    """Rhythm / pulse-rate variability settings."""

    label_as_prv_if_no_ecg: bool = True
    """When True and no ECG-derived RR intervals are available,
    label computed HRV metrics as PRV (pulse-rate variability)."""


@dataclass
class ImputationConfig:
    """Gap-filling / imputation settings (disabled by default)."""

    enabled: bool = False
    method: str = "pchip"
    """Interpolation method: 'pchip', 'linear', 'cubic', 'monotone_cubic', 'quadratic', 'none'."""


@dataclass
class ReportingConfig:
    """Controls what is included in generated reports."""

    include_segments: bool = True
    include_markers: bool = True


@dataclass
class QCConfig:
    """Master configuration that combines all sub-configs.

    Attributes
    ----------
    version : str
        Schema version for forward-compatibility.
    timebase : TimebaseConfig
    bp_rules : BPRulesConfig
    rhythm : RhythmConfig
    imputation : ImputationConfig
    reporting : ReportingConfig
    """

    version: str = QC_CONFIG_SCHEMA_VERSION
    timebase: TimebaseConfig = field(default_factory=TimebaseConfig)
    bp_rules: BPRulesConfig = field(default_factory=BPRulesConfig)
    rhythm: RhythmConfig = field(default_factory=RhythmConfig)
    imputation: ImputationConfig = field(default_factory=ImputationConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)

    def __post_init__(self) -> None:
        """Validate configuration consistency."""
        if self.version != QC_CONFIG_SCHEMA_VERSION:
            raise ValueError(
                "Unsupported QCConfig schema version: "
                f"{self.version!r}; this build supports only "
                f"{QC_CONFIG_SCHEMA_VERSION!r}. Replay is blocked because "
                "schema compatibility cannot be assumed."
            )
        expected_sections = (
            ("timebase", self.timebase, TimebaseConfig),
            ("bp_rules", self.bp_rules, BPRulesConfig),
            ("rhythm", self.rhythm, RhythmConfig),
            ("imputation", self.imputation, ImputationConfig),
            ("reporting", self.reporting, ReportingConfig),
        )
        for section_name, section_value, expected_type in expected_sections:
            if not isinstance(section_value, expected_type):
                raise ValueError(
                    f"{section_name} must be a {expected_type.__name__}, got "
                    f"{type(section_value).__name__}"
                )

        boolean_fields = (
            (self.timebase, "merge_tolerance_auto_adjust"),
            (self.rhythm, "label_as_prv_if_no_ecg"),
            (self.imputation, "enabled"),
            (self.reporting, "include_segments"),
            (self.reporting, "include_markers"),
        )
        for owner, field_name in boolean_fields:
            raw_value = getattr(owner, field_name)
            if not isinstance(raw_value, bool):
                raise ValueError(
                    f"{field_name} must be a boolean, got {raw_value!r}"
                )

        _valid_imputation_methods = ("pchip", "linear", "cubic", "monotone_cubic", "quadratic", "none")
        if not isinstance(self.imputation.method, str):
            raise ValueError("imputation method must be a string")
        if self.imputation.method not in _valid_imputation_methods:
            raise ValueError(
                f"Invalid imputation method: {self.imputation.method!r}. "
                f"Must be one of {_valid_imputation_methods}."
            )
        if (
            isinstance(self.timebase.merge_tolerance_sec, bool)
            or not isinstance(self.timebase.merge_tolerance_sec, Real)
        ):
            raise ValueError("merge_tolerance_sec must be finite and non-negative")
        merge_tolerance = float(self.timebase.merge_tolerance_sec)
        if not math.isfinite(merge_tolerance) or merge_tolerance < 0.0:
            raise ValueError(
                "merge_tolerance_sec must be finite and non-negative, got "
                f"{self.timebase.merge_tolerance_sec!r}"
            )
        self.timebase.merge_tolerance_sec = merge_tolerance

        numeric_bp_fields = (
            "sbp_min", "sbp_max", "dbp_min", "dbp_max",
            "map_min", "map_max", "pp_min", "pp_max",
            "hr_min", "hr_max", "delta_sbp_max", "delta_dbp_max",
            "delta_t_max", "ibi_min_ms", "ibi_max_ms",
        )
        for field_name in numeric_bp_fields:
            raw_value = getattr(self.bp_rules, field_name)
            if isinstance(raw_value, bool) or not isinstance(raw_value, Real):
                raise ValueError(f"{field_name} must be a finite numeric value")
            numeric_value = float(raw_value)
            if not math.isfinite(numeric_value):
                raise ValueError(
                    f"{field_name} must be finite, got {raw_value!r}"
                )
            setattr(self.bp_rules, field_name, numeric_value)

        positive_bp_fields = (
            "sbp_min", "sbp_max", "dbp_min", "dbp_max",
            "map_min", "map_max", "pp_min", "pp_max",
            "hr_min", "hr_max", "delta_sbp_max", "delta_dbp_max",
            "delta_t_max", "ibi_min_ms", "ibi_max_ms",
        )
        for field_name in positive_bp_fields:
            if float(getattr(self.bp_rules, field_name)) <= 0.0:
                raise ValueError(
                    f"{field_name} must be > 0, got "
                    f"{getattr(self.bp_rules, field_name)!r}"
                )

        min_beat_count = self.bp_rules.min_beat_count
        if (
            isinstance(min_beat_count, bool)
            or not isinstance(min_beat_count, Integral)
            or min_beat_count <= 0
        ):
            raise ValueError(
                "min_beat_count must be a positive integer, got "
                f"{min_beat_count!r}"
            )
        self.bp_rules.min_beat_count = int(min_beat_count)
        if self.bp_rules.sbp_min >= self.bp_rules.sbp_max:
            raise ValueError(
                f"sbp_min ({self.bp_rules.sbp_min}) must be < sbp_max ({self.bp_rules.sbp_max})"
            )
        if self.bp_rules.dbp_min >= self.bp_rules.dbp_max:
            raise ValueError(
                f"dbp_min ({self.bp_rules.dbp_min}) must be < dbp_max ({self.bp_rules.dbp_max})"
            )
        if self.bp_rules.map_min >= self.bp_rules.map_max:
            raise ValueError(
                f"map_min ({self.bp_rules.map_min}) must be < map_max ({self.bp_rules.map_max})"
            )
        if self.bp_rules.pp_min >= self.bp_rules.pp_max:
            raise ValueError(
                f"pp_min ({self.bp_rules.pp_min}) must be < pp_max ({self.bp_rules.pp_max})"
            )
        if self.bp_rules.hr_min >= self.bp_rules.hr_max:
            raise ValueError(
                f"hr_min ({self.bp_rules.hr_min}) must be < hr_max ({self.bp_rules.hr_max})"
            )
        if self.bp_rules.ibi_min_ms >= self.bp_rules.ibi_max_ms:
            raise ValueError(
                f"ibi_min_ms ({self.bp_rules.ibi_min_ms}) must be < ibi_max_ms ({self.bp_rules.ibi_max_ms})"
            )

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain-dict representation (JSON-serialisable)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QCConfig":
        """Reconstruct a QCConfig from a plain dict (e.g. loaded from JSON).

        Raises
        ------
        ValueError
            If any required configuration section is missing.
        """
        if not isinstance(d, dict):
            raise ValueError("QCConfig payload must be an object")
        _required_sections = (
            "timebase", "bp_rules", "rhythm", "imputation", "reporting",
        )
        _required_top_level = ("version", *_required_sections)
        _missing = [s for s in _required_top_level if s not in d]
        if _missing:
            raise ValueError(
                f"QCConfig is missing required section(s): {_missing}.  "
                f"All configuration sections must be present — silent "
                f"fallback to defaults is not allowed.  Please supply a "
                f"complete configuration."
            )
        _known_top_level = set(_required_top_level)
        _unknown_top_level = sorted(set(d) - _known_top_level)
        if _unknown_top_level:
            raise ValueError(
                "QCConfig contains unknown top-level field(s): "
                f"{_unknown_top_level}. Replay is blocked because this code "
                "cannot verify their effect."
            )
        return cls(
            version=d["version"],
            timebase=TimebaseConfig(**_filter_known_fields(TimebaseConfig, d["timebase"])),
            bp_rules=BPRulesConfig(**_filter_known_fields(BPRulesConfig, d["bp_rules"])),
            rhythm=RhythmConfig(**_filter_known_fields(RhythmConfig, d["rhythm"])),
            imputation=ImputationConfig(**_filter_known_fields(ImputationConfig, d["imputation"])),
            reporting=ReportingConfig(**_filter_known_fields(ReportingConfig, d["reporting"])),
        )

    def compute_hash(self) -> str:
        """SHA-256 hex digest of the canonical JSON representation.

        Useful for caching and provenance tracking. Equality identifies the
        serialized configuration only; it does not guarantee identical
        behavior or results across software versions, dependencies, platforms,
        input data, or execution environments.
        """
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
