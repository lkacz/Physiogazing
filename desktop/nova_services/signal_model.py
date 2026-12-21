"""
SignalSeries and SessionSignals — core data model for NOVA signal processing.

Each SignalSeries carries its own native time axis, original values, and
cleaning state.  SessionSignals groups all signals from one measurement
session together with markers and segment regions.
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

_UNSET_BOUNDS = object()


def source_interval_indices(signal: SignalSeries) -> np.ndarray | None:
    """Original interval positions retained after ECG/PPG beat filtering."""
    raw = (getattr(signal, "metadata", None) or {}).get("source_interval_index")
    if raw is None:
        return None
    indices = np.asarray(raw)
    if (indices.shape != (len(signal.x_time_sec),) or indices.dtype.kind not in "iu"
            or np.any(indices < 0) or np.any(indices[1:] <= indices[:-1])):
        raise ValueError(
            f"Signal '{signal.signal_id}' requires one strictly increasing, "
            "non-negative integer source_interval_index per sample."
        )
    return indices


@dataclass
class SignalSeries:
    """One physiological signal on its native time axis.

    Parameters
    ----------
    signal_id : str
        Canonical identifier in the form ``"source:name"``,
        e.g. ``"basic:IBI(ms)"``.
    name : str
        Column name as it appears in the source CSV.
    source : str
        File origin: ``"basic"`` | ``"advanced"`` | ``"at"`` | ``"derived"``.
    x_time_sec : np.ndarray
        Native time axis in seconds (monotonically increasing within runs).
    y_original : np.ndarray
        Original measured values (same length as *x_time_sec*).
    y_cleaned : np.ndarray | None
        Cleaned values — same shape as *y_original* with NaN where outliers
        were removed.  ``None`` before detection has run.
    outlier_flags : np.ndarray | None
        Boolean mask (``True`` = currently excluded from downstream
        statistics/export).  Detection initializes this mask, while
        interpolation and manual edits may later clear or set points.
        ``None`` before detection.
    detection_outlier_flags : np.ndarray | None
        Immutable-at-origin boolean mask from the latest automatic detector
        pass.  Unlike ``outlier_flags``, this is detector provenance and is
        not rewritten by interpolation or manual include/exclude edits.
    interpolation_eligible_mask : np.ndarray | None
        Boolean mask of points eligible for interpolation.
    structural_missing_mask : np.ndarray | None
        Boolean mask of structurally missing data (device gaps, PhysioCal, etc.).
    metadata : dict[str, Any]
        Arbitrary metadata attached to this signal (units, device flags, ...).
    """

    signal_id: str
    name: str
    source: str
    x_time_sec: np.ndarray
    y_original: np.ndarray
    y_cleaned: np.ndarray | None = None
    outlier_flags: np.ndarray | None = None
    detection_outlier_flags: np.ndarray | None = None
    interpolation_eligible_mask: np.ndarray | None = None
    structural_missing_mask: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _detection_envelope_cache: OrderedDict[
        tuple[Any, ...], dict[str, np.ndarray]
    ] = field(
        default_factory=OrderedDict,
        init=False,
        repr=False,
        compare=False,
    )
    _finite_value_bounds_cache: tuple[float, float] | None | object = field(
        default=_UNSET_BOUNDS,
        init=False,
        repr=False,
        compare=False,
    )
    _provenance_scope: str | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate and canonicalise the signal arrays.

        ``SignalSeries`` is the boundary between import code and numerical
        processing.  Accepting two-dimensional, object, complex, or integer
        mask arrays here lets NumPy broadcasting/coercion silently change the
        meaning of every downstream count.  Keep the contract deliberately
        narrow: values are one-dimensional real numeric arrays and masks are
        one-dimensional boolean arrays.
        """
        try:
            time_axis = np.asarray(self.x_time_sec, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"x_time_sec must be a one-dimensional finite numeric axis "
                f"for signal '{self.signal_id}'"
            ) from exc
        if time_axis.ndim != 1:
            raise ValueError(
                f"x_time_sec must be one-dimensional for signal "
                f"'{self.signal_id}', got shape {time_axis.shape}"
            )
        if not np.all(np.isfinite(time_axis)):
            raise ValueError(
                f"x_time_sec must contain only finite timestamps for signal "
                f"'{self.signal_id}'"
            )
        if len(time_axis) > 1 and not np.all(np.diff(time_axis) > 0.0):
            raise ValueError(
                f"x_time_sec must be strictly increasing for signal "
                f"'{self.signal_id}'; duplicate or out-of-order timestamps "
                "cannot be silently sorted"
            )
        self.x_time_sec = time_axis

        n = len(self.x_time_sec)

        def _numeric_values(value: Any, attr_name: str) -> np.ndarray:
            arr = np.asarray(value)
            if arr.ndim != 1:
                raise ValueError(
                    f"{attr_name} must be one-dimensional for signal "
                    f"'{self.signal_id}', got shape {arr.shape}"
                )
            if arr.dtype.kind not in "iuf":
                raise ValueError(
                    f"{attr_name} must be a real numeric array for signal "
                    f"'{self.signal_id}', got dtype {arr.dtype}"
                )
            # A single canonical floating representation prevents integer
            # arrays from rejecting NaN assignments during detection.
            return np.asarray(arr, dtype=np.float64)

        def _boolean_mask(value: Any, attr_name: str) -> np.ndarray:
            arr = np.asarray(value)
            if arr.ndim != 1:
                raise ValueError(
                    f"{attr_name} must be one-dimensional for signal "
                    f"'{self.signal_id}', got shape {arr.shape}"
                )
            if arr.dtype.kind != "b":
                raise ValueError(
                    f"{attr_name} must be a boolean array for signal "
                    f"'{self.signal_id}', got dtype {arr.dtype}"
                )
            return np.asarray(arr, dtype=bool)

        self.y_original = _numeric_values(self.y_original, "y_original")
        if len(self.y_original) != n:
            raise ValueError(
                f"y_original length ({len(self.y_original)}) != "
                f"x_time_sec length ({n}) for signal '{self.signal_id}'"
            )
        if self.y_cleaned is not None:
            self.y_cleaned = _numeric_values(self.y_cleaned, "y_cleaned")
        if self.outlier_flags is not None and self.y_cleaned is None:
            raise ValueError(
                f"outlier_flags requires y_cleaned to also be set "
                f"for signal '{self.signal_id}'"
            )
        if self.detection_outlier_flags is not None and self.y_cleaned is None:
            raise ValueError(
                f"detection_outlier_flags requires y_cleaned to also be set "
                f"for signal '{self.signal_id}'"
            )
        for attr_name in (
            "outlier_flags",
            "detection_outlier_flags",
            "interpolation_eligible_mask",
            "structural_missing_mask",
        ):
            arr = getattr(self, attr_name)
            if arr is not None:
                setattr(self, attr_name, _boolean_mask(arr, attr_name))

        for attr_name in (
            "y_cleaned",
            "outlier_flags",
            "detection_outlier_flags",
            "interpolation_eligible_mask",
            "structural_missing_mask",
        ):
            arr = getattr(self, attr_name)
            if arr is not None and len(arr) != n:
                raise ValueError(
                    f"{attr_name} length ({len(arr)}) != "
                    f"x_time_sec length ({n}) for signal '{self.signal_id}'"
                )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def copy(self) -> SignalSeries:
        """Return a deep copy of this SignalSeries."""
        copied = SignalSeries(
            signal_id=self.signal_id,
            name=self.name,
            source=self.source,
            x_time_sec=self.x_time_sec.copy(),
            y_original=self.y_original.copy(),
            y_cleaned=self.y_cleaned.copy() if self.y_cleaned is not None else None,
            outlier_flags=self.outlier_flags.copy() if self.outlier_flags is not None else None,
            detection_outlier_flags=(
                self.detection_outlier_flags.copy()
                if self.detection_outlier_flags is not None
                else None
            ),
            interpolation_eligible_mask=(
                self.interpolation_eligible_mask.copy()
                if self.interpolation_eligible_mask is not None
                else None
            ),
            structural_missing_mask=(
                self.structural_missing_mask.copy()
                if self.structural_missing_mask is not None
                else None
            ),
            metadata=copy.deepcopy(self.metadata),
        )
        copied._detection_envelope_cache = OrderedDict(
            self._detection_envelope_cache.items(),
        )
        copied._finite_value_bounds_cache = self._finite_value_bounds_cache
        copied._provenance_scope = self._provenance_scope
        return copied

    def readonly_copy(self) -> SignalSeries:
        """Return a deep copy of all arrays for thread-safe read-only use."""
        copied = SignalSeries(
            signal_id=self.signal_id,
            name=self.name,
            source=self.source,
            x_time_sec=self.x_time_sec.copy() if self.x_time_sec is not None else None,
            y_original=self.y_original.copy() if self.y_original is not None else None,
            y_cleaned=self.y_cleaned.copy() if self.y_cleaned is not None else None,
            outlier_flags=self.outlier_flags.copy() if self.outlier_flags is not None else None,
            detection_outlier_flags=(
                self.detection_outlier_flags.copy()
                if self.detection_outlier_flags is not None
                else None
            ),
            interpolation_eligible_mask=(
                self.interpolation_eligible_mask.copy()
                if self.interpolation_eligible_mask is not None
                else None
            ),
            structural_missing_mask=(
                self.structural_missing_mask.copy()
                if self.structural_missing_mask is not None
                else None
            ),
            metadata=copy.deepcopy(self.metadata),
        )
        copied._detection_envelope_cache = OrderedDict(
            self._detection_envelope_cache.items(),
        )
        copied._finite_value_bounds_cache = self._finite_value_bounds_cache
        copied._provenance_scope = self._provenance_scope
        return copied

    def finite_value_bounds(self) -> tuple[float, float] | None:
        cached = self._finite_value_bounds_cache
        if cached is _UNSET_BOUNDS:
            finite_mask = np.isfinite(self.y_original)
            if not bool(np.any(finite_mask)):
                cached = None
            else:
                finite_values = self.y_original[finite_mask]
                cached = (
                    float(np.min(finite_values)),
                    float(np.max(finite_values)),
                )
            self._finite_value_bounds_cache = cached
        return cached

    def __len__(self) -> int:
        return len(self.x_time_sec)

    def __repr__(self) -> str:
        n = len(self)
        cleaned = "yes" if self.y_cleaned is not None else "no"
        return (
            f"SignalSeries(signal_id={self.signal_id!r}, n={n}, cleaned={cleaned})"
        )


@dataclass
class SessionSignals:
    """All signals, markers, and metadata for one measurement session.

    Parameters
    ----------
    session_key : str
        Unique key identifying the session (typically the measurement
        timestamp string, e.g. ``"2000-01-01_12.00.00"``).
    signals : dict[str, SignalSeries]
        Mapping from ``signal_id`` to its :class:`SignalSeries`.
    session_metadata : list[str]
        Raw metadata lines extracted from the CSV header.
    markers_df : pd.DataFrame
        Marker events with at least ``Time(sec)`` and ``Label`` columns.
    segment_regions : list[dict[str, float]]
        Region-marker definitions, each with ``start``, ``stop``, and ``label``.
    metadata : dict[str, Any]
        Additional session-level metadata (participant, device info, ...).
    """

    session_key: str
    signals: dict[str, SignalSeries]
    session_metadata: list[str]
    markers_df: pd.DataFrame
    segment_regions: list[dict[str, float]]
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_signals: dict[str, Any] = field(default_factory=dict)
    """Raw continuous signals (Tier 1).  Keyed by signal_id, values are
    :class:`~nova_services.tier1_model.RawSignalSeries` objects.
    Typed as ``Any`` to avoid circular import with tier1_model."""

    def __post_init__(self) -> None:
        if not isinstance(self.session_key, str) or not self.session_key:
            raise ValueError("session_key must be a non-empty string")

    def signal_ids(self) -> list[str]:
        """Return a sorted list of all signal IDs in this session."""
        return sorted(self.signals.keys())

    def get_signal(self, signal_id: str) -> SignalSeries:
        """Retrieve a signal by its ID, raising KeyError if absent."""
        return self.signals[signal_id]

    def copy(self) -> SessionSignals:
        """Return a deep copy with independently owned signal arrays.

        Raw signals are NOT deep-copied (they may be memmap-backed).
        Instead the dict is shallow-copied — the RawSignalSeries objects
        are immutable during Tier 2 processing.
        """
        return SessionSignals(
            session_key=self.session_key,
            signals={k: v.copy() for k, v in self.signals.items()},
            session_metadata=list(self.session_metadata),
            markers_df=self.markers_df.copy() if self.markers_df is not None else pd.DataFrame(),
            segment_regions=[dict(r) for r in self.segment_regions],
            metadata=copy.deepcopy(self.metadata),
            raw_signals=dict(self.raw_signals),
        )

    def readonly_copy(self) -> SessionSignals:
        """Return a copy that shares immutable signal arrays across the session."""
        return SessionSignals(
            session_key=self.session_key,
            signals={k: v.readonly_copy() for k, v in self.signals.items()},
            session_metadata=list(self.session_metadata),
            markers_df=self.markers_df.copy() if self.markers_df is not None else pd.DataFrame(),
            segment_regions=[dict(r) for r in self.segment_regions],
            metadata=copy.deepcopy(self.metadata),
            raw_signals=dict(self.raw_signals),
        )

    def __repr__(self) -> str:
        n_sig = len(self.signals)
        n_raw = len(self.raw_signals)
        parts = [f"session_key={self.session_key!r}", f"n_signals={n_sig}"]
        if n_raw:
            parts.append(f"n_raw={n_raw}")
        return f"SessionSignals({', '.join(parts)})"
