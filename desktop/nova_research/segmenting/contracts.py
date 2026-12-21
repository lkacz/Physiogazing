"""
Immutable domain contracts for segment definitions and analysis results.

Defines SegmentDef, SegmentConfig, SegmentResult, ColumnStats, and
SegmentQCFlags.  All contracts are frozen dataclasses or plain data
holders — they carry no UI or I/O logic.

Segment ID generation uses SHA-256 of ``name|start_sec|stop_sec``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from numbers import Integral, Real
from typing import Any

MIN_SEGMENT_DURATION_SEC = 1.0
SEGMENT_DURATION_EPS_SEC = 1e-9


# ------------------------------------------------------------------
# Segment ID generation
# ------------------------------------------------------------------


def _compute_segment_id(name: str, start_sec: float, stop_sec: float) -> str:
    """Deterministic stable hash for a segment definition.

    Algorithm::

        input_string = f"{name}|{start_sec:.6f}|{stop_sec:.6f}"
        id = SHA256(input_string.encode("utf-8")).hexdigest()[:16]
    """
    input_string = f"{name}|{start_sec:.6f}|{stop_sec:.6f}"
    return hashlib.sha256(input_string.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------
# SegmentDef
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentDef:
    """Immutable definition of a time segment (half-open interval).

    The interval is ``[start_sec, stop_sec)`` — start-inclusive,
    stop-exclusive.
    """

    id: str
    name: str
    start_sec: float
    stop_sec: float
    source: str = "manual"  # "manual" | "json_import" | "batch" | "markers" | "api"
    tags: tuple[str, ...] = ()

    @property
    def duration_sec(self) -> float:
        """Duration in seconds."""
        return self.stop_sec - self.start_sec

    def validate(self) -> None:
        """Validate that this segment definition is well-formed.

        Raises ``ValueError`` if the segment is degenerate, too short,
        or has non-finite / negative boundaries.
        """
        if not self.name or not self.name.strip():
            raise ValueError("Segment name must not be empty")
        import math

        if not math.isfinite(self.start_sec):
            raise ValueError(
                f"start_sec must be finite, got {self.start_sec}"
            )
        if not math.isfinite(self.stop_sec):
            raise ValueError(
                f"stop_sec must be finite, got {self.stop_sec}"
            )
        if self.start_sec < 0:
            raise ValueError(
                f"start_sec must be >= 0, got {self.start_sec}"
            )
        if self.start_sec >= self.stop_sec:
            raise ValueError(
                f"start_sec ({self.start_sec}) must be < stop_sec ({self.stop_sec})"
            )
        if self.duration_sec < MIN_SEGMENT_DURATION_SEC - SEGMENT_DURATION_EPS_SEC:
            raise ValueError(
                f"Segment duration ({self.duration_sec:.3f}s) must be >= "
                f"{MIN_SEGMENT_DURATION_SEC:.1f}s"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict for JSON persistence."""
        d: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "start_sec": self.start_sec,
            "stop_sec": self.stop_sec,
            "source": self.source,
        }
        if self.tags:
            d["tags"] = list(self.tags)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> SegmentDef:
        """Reconstruct from a dict produced by :meth:`to_dict`."""
        return SegmentDef(
            id=d["id"],
            name=d["name"],
            start_sec=float(d["start_sec"]),
            stop_sec=float(d["stop_sec"]),
            source=d.get("source", "manual"),
            tags=tuple(d.get("tags", ())),
        )

    @staticmethod
    def create(
        name: str,
        start_sec: float,
        stop_sec: float,
        source: str = "manual",
        tags: tuple[str, ...] = (),
        segment_id: str | None = None,
    ) -> SegmentDef:
        """Factory that generates a deterministic SHA-256 ID.

        If *segment_id* is provided, it is used as-is (e.g. when
        restoring from persisted state).
        """
        if segment_id is None:
            segment_id = _compute_segment_id(name, start_sec, stop_sec)
        return SegmentDef(
            id=segment_id,
            name=name,
            start_sec=start_sec,
            stop_sec=stop_sec,
            source=source,
            tags=tags,
        )


# ------------------------------------------------------------------
# Module-level serialization helpers
# ------------------------------------------------------------------


def segment_def_to_dict(
    seg: SegmentDef,
    session_key: str | None = None,
) -> dict[str, Any]:
    """Serialize one SegmentDef to a JSON-safe dict.

    If *session_key* is provided it is included in the dict (used when
    persisting segment definitions in saved study state).
    """
    d = seg.to_dict()
    if session_key is not None:
        d["session_key"] = session_key
    return d


def segment_def_from_dict(d: dict[str, Any]) -> SegmentDef:
    """Deserialize a dict back to a SegmentDef.

    Accepts dicts with or without ``session_key`` (the key is ignored
    here; callers that need it should read ``d["session_key"]``
    separately).
    """
    return SegmentDef.from_dict(d)


# ------------------------------------------------------------------
# SegmentConfig
# ------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentConfig:
    """Configuration controlling segment analysis behaviour."""

    analysis_mode: str = "inferential"
    arv_gap_handling: str = "auto"  # "auto" | "break" | "bridge"
    min_freq_duration_sec: float = 300.0
    compute_frequency: bool = True
    bootstrap_seed: int | None = 42
    bootstrap_n_samples: int = 0  # 0 = disabled
    schema_compat_level: str = "strict"  # "strict" | "backward_compatible"
    long_csv_signal_naming: str = "raw"  # "raw" | "alias"
    freq_resample_method: str = "pchip"  # "pchip" | "linear" | "cubic"

    def __post_init__(self) -> None:
        if self.analysis_mode != "inferential":
            raise ValueError(
                "analysis_mode must be 'inferential', got "
                f"{self.analysis_mode!r}"
            )
        if self.schema_compat_level not in ("strict", "backward_compatible"):
            raise ValueError(
                "schema_compat_level must be 'strict' or "
                f"'backward_compatible', got {self.schema_compat_level!r}"
            )
        if self.long_csv_signal_naming not in ("raw", "alias"):
            raise ValueError(
                "long_csv_signal_naming must be 'raw' or 'alias', got "
                f"{self.long_csv_signal_naming!r}"
            )
        if not isinstance(self.compute_frequency, bool):
            raise ValueError(
                "compute_frequency must be a boolean, got "
                f"{self.compute_frequency!r}"
            )

        if (
            isinstance(self.bootstrap_n_samples, bool)
            or not isinstance(self.bootstrap_n_samples, Integral)
        ):
            raise ValueError(
                "bootstrap_n_samples must be 0 (disabled) or an integer >= 2, "
                f"got {self.bootstrap_n_samples!r}"
            )
        try:
            bootstrap_n_numeric = float(self.bootstrap_n_samples)
        except OverflowError as exc:
            raise ValueError(
                "bootstrap_n_samples must be 0 (disabled) or an integer >= 2"
            ) from exc
        bootstrap_n_samples = int(self.bootstrap_n_samples)
        if (
            not math.isfinite(bootstrap_n_numeric)
            or bootstrap_n_numeric != float(bootstrap_n_samples)
            or bootstrap_n_samples < 0
            or bootstrap_n_samples == 1
        ):
            raise ValueError(
                "bootstrap_n_samples must be 0 (disabled) or an integer >= 2, "
                f"got {self.bootstrap_n_samples!r}"
            )
        object.__setattr__(self, "bootstrap_n_samples", bootstrap_n_samples)

        if self.bootstrap_seed is not None:
            if (
                isinstance(self.bootstrap_seed, bool)
                or not isinstance(self.bootstrap_seed, Integral)
            ):
                raise ValueError(
                    f"bootstrap_seed must be an integer or None, got {self.bootstrap_seed!r}"
                )
            try:
                seed_numeric = float(self.bootstrap_seed)
            except OverflowError as exc:
                raise ValueError(
                    "bootstrap_seed must be a non-negative integer or None"
                ) from exc
            seed = int(self.bootstrap_seed)
            if (
                not math.isfinite(seed_numeric)
                or seed_numeric != float(seed)
                or seed < 0
            ):
                raise ValueError(
                    "bootstrap_seed must be a non-negative integer or None, "
                    f"got {self.bootstrap_seed!r}"
                )
            object.__setattr__(self, "bootstrap_seed", seed)

        if (
            isinstance(self.min_freq_duration_sec, bool)
            or not isinstance(self.min_freq_duration_sec, Real)
        ):
            raise ValueError(
                "min_freq_duration_sec must be finite and > 0, got "
                f"{self.min_freq_duration_sec!r}"
            )
        try:
            min_freq_duration_sec = float(self.min_freq_duration_sec)
        except OverflowError as exc:
            raise ValueError(
                "min_freq_duration_sec must be finite and > 0"
            ) from exc
        if not math.isfinite(min_freq_duration_sec) or min_freq_duration_sec <= 0:
            raise ValueError(
                "min_freq_duration_sec must be finite and > 0, got "
                f"{self.min_freq_duration_sec!r}"
            )
        object.__setattr__(self, "min_freq_duration_sec", min_freq_duration_sec)
        if self.arv_gap_handling not in ("auto", "break", "bridge"):
            raise ValueError(
                f"arv_gap_handling must be 'auto', 'break', or 'bridge', "
                f"got {self.arv_gap_handling!r}"
            )
        if self.freq_resample_method not in (
            "pchip",
            "monotone_cubic",
            "linear",
            "cubic",
        ):
            raise ValueError(
                "freq_resample_method must be 'pchip', 'monotone_cubic', "
                f"'linear', or 'cubic', got {self.freq_resample_method!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation for persistence/provenance."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SegmentConfig":
        """Reconstruct from a plain dict, failing on unknown replay fields."""
        if not isinstance(d, dict):
            raise ValueError("SegmentConfig payload must be an object")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(
                f"SegmentConfig contains unknown field(s): {unknown}. "
                "Replay is blocked because this code cannot verify their "
                "effect."
            )
        missing = sorted(known - set(d))
        if missing:
            raise ValueError(
                f"SegmentConfig is missing required field(s): {missing}. "
                "Replay is blocked because defaulting omitted analysis "
                "parameters could change results."
            )
        return cls(**d)

    def compute_hash(self) -> str:
        """Hash the serialized config, not code/environment behavior."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------
# ColumnStats
# ------------------------------------------------------------------


@dataclass
class ColumnStats:
    """Per-signal statistics for one segment."""

    column_name: str
    n_total: int = 0
    n_valid: int = 0
    n_missing: int = 0
    n_interpolated: int = 0
    mean: float = float("nan")
    sd: float = float("nan")       # ddof=1
    cv: float = float("nan")       # (SD/mean)*100 after CV eligibility/data gates
    arv: float = float("nan")
    median: float = float("nan")
    min_val: float = float("nan")
    max_val: float = float("nan")
    arv_method: str | None = None
    arv_n_pairs: int | None = None

    @property
    def pct_valid(self) -> float:
        return (self.n_valid / self.n_total * 100.0) if self.n_total > 0 else float("nan")

    @property
    def pct_missing(self) -> float:
        return (self.n_missing / self.n_total * 100.0) if self.n_total > 0 else float("nan")

    @property
    def pct_interpolated(self) -> float:
        return (self.n_interpolated / self.n_total * 100.0) if self.n_total > 0 else float("nan")


# ------------------------------------------------------------------
# SegmentQCFlags
# ------------------------------------------------------------------


@dataclass
class SegmentQCFlags:
    """Auxiliary segment-count fields that are actually computed.

    Retained QC review evidence (NB/PR/Rh) is summarized from QC masks when
    those masks are available. This legacy contract must not advertise
    per-layer counts that are not populated by the computation path.
    """

    n_user_excluded: int = 0
    n_qc_no_beat: int = 0
    n_qc_physio_range: int = 0
    n_qc_rhythm: int = 0
    count_discrepancy: int = 0


# ------------------------------------------------------------------
# SegmentResult
# ------------------------------------------------------------------


@dataclass
class SegmentResult:
    """Full analysis results for one segment across signals."""

    segment_def: SegmentDef
    n_total: int = 0
    n_valid: int = 0
    n_excluded: int = 0
    n_missing_anchor: int = 0
    n_rows_missing_any: int = 0
    n_rows_complete_case: int = 0
    pct_valid: float = 0.0
    pct_excluded: float = 0.0
    pct_missing_anchor: float = 0.0
    qc_flags: SegmentQCFlags = field(default_factory=SegmentQCFlags)
    per_signal_stats: dict[str, ColumnStats] = field(default_factory=dict)
    prv_time: dict | None = None
    prv_freq: dict | None = None
    prv_nonlinear: dict | None = None
    bpv_freq: dict | None = None
    prv_freq_status: str | None = None
    prv_freq_eligible: bool = False
    prv_freq_skip_reasons: list[str] = field(default_factory=list)
    bpv_freq_eligible: bool = False
    bpv_freq_skip_reasons: list[str] = field(default_factory=list)
    analysis_mode: str = "inferential"
    analysis_fingerprint: str = ""
    method_provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate count algebra invariant.

        Raises
        ------
        ValueError
            If ``n_total != n_valid + n_excluded + n_missing_anchor``.
        """
        expected = self.n_valid + self.n_excluded + self.n_missing_anchor
        if self.n_total > 0 and expected != self.n_total:
            raise ValueError(
                f"SegmentResult count invariant violated for '{self.segment_def.name}': "
                f"n_total={self.n_total} != n_valid({self.n_valid}) + "
                f"n_excluded({self.n_excluded}) + n_missing_anchor({self.n_missing_anchor}) "
                f"= {expected}"
            )
