"""
Tier 1 manual peak edits — add, remove, and reclassify peaks.

Provides the data model for user corrections to algorithmic peak
detection results (R-peaks, breath peaks, pulse peaks).  Edits are
stored per raw channel and applied to the detection result *before*
the bridge converts it to derived SignalSeries.

The edit store is JSON-serializable (no numpy arrays) and persisted
in the study file under ``analysis_state["tier1_manual_edits"]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from nova_research.intervals import peak_intervals_ms
from nova_research.pipeline_constants import (
    ECTOPIC_MIN_PERIODS,
    ECTOPIC_ROLLING_WINDOW,
    RESP_SUSPECT_THRESHOLD,
)
from nova_services.diagnostic_recorder import diag
from nova_services.tier1_model import (
    ECGDetectionResult,
    PPGDetectionResult,
    RespiratoryResult,
)
from nova_services.tier1_annotations import (
    NORMAL_ANNOTATION,
    RESTART_AFTER_INVALID_ANNOTATION,
    interval_valid_mask,
    mark_interval_restarts,
)


def _edit_category_hint(signal_id: str) -> str:
    """Infer the signal category (ecg / resp / ppg / unknown) from
    signal_id so diag events carry the right subcategory.  Patterns
    match the signal registry naming convention."""
    sid = signal_id.lower()
    if "ecg" in sid or "ekg" in sid or "_hr" in sid:
        return "ecg"
    if "resp" in sid or "breath" in sid or "piezo" in sid or "rip" in sid:
        return "resp"
    if "ppg" in sid or "pulse" in sid or "plethys" in sid:
        return "ppg"
    return "unknown"

# Valid edit types
EDIT_ADD_PEAK = "add_peak"
EDIT_REMOVE_PEAK = "remove_peak"
EDIT_RECLASSIFY = "reclassify"
EDIT_MOVE_PEAK = "move_peak"
_VALID_EDIT_TYPES = {
    EDIT_ADD_PEAK,
    EDIT_REMOVE_PEAK,
    EDIT_RECLASSIFY,
    EDIT_MOVE_PEAK,
}


def _coerce_nonempty_str(value: Any, field_name: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be a non-empty string")
    return text


def _coerce_nonnegative_int(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be an integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer") from exc
    if not np.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise ValueError(f"{field_name} must be a non-negative integer")
    return int(numeric)


def _coerce_nonnegative_float(value: Any, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not np.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return numeric


def _coerce_optional_annotation(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_store_edit_list(
    edits: Any,
    *,
    field_name: str,
    signal_id: str,
) -> list[Tier1PeakEdit]:
    if edits is None:
        return []
    if not isinstance(edits, list):
        try:
            edits = list(edits)
        except TypeError as exc:
            raise TypeError(f"{field_name} must be a list of Tier1PeakEdit") from exc

    normalized: list[Tier1PeakEdit] = []
    for idx, edit in enumerate(edits):
        if not isinstance(edit, Tier1PeakEdit):
            raise TypeError(
                f"{field_name}[{idx}] must be a Tier1PeakEdit, "
                f"got {type(edit).__name__}"
            )
        if edit.signal_id != signal_id:
            raise ValueError(
                f"{field_name}[{idx}] signal_id {edit.signal_id!r} does not "
                f"match store signal_id {signal_id!r}"
            )
        normalized.append(edit)
    return normalized


@dataclass
class Tier1PeakEdit:
    """A single user correction to a peak detection result.

    All fields are plain Python types (no numpy) for JSON serialization.
    """

    signal_id: str
    """Raw channel this edit applies to (e.g. ``"adi_ecg:ECG_II"``)."""

    edit_type: str
    """One of ``"add_peak"``, ``"remove_peak"``, ``"reclassify"``, ``"move_peak"``."""

    sample_index: int
    """Index in the raw signal array."""

    time_sec: float
    """Corresponding timestamp in seconds."""

    old_annotation: str | None = None
    """Previous annotation.  ``None`` for ``add_peak``."""

    new_annotation: str | None = None
    """New annotation.  ``None`` for ``remove_peak``."""

    target_sample_index: int | None = None
    """New sample index for ``move_peak`` edits."""

    target_time_sec: float | None = None
    """New timestamp for ``move_peak`` edits."""

    timestamp: str = ""
    """ISO 8601 timestamp of when the edit was made."""

    def __post_init__(self) -> None:
        self.signal_id = _coerce_nonempty_str(self.signal_id, "signal_id")
        if self.edit_type not in _VALID_EDIT_TYPES:
            raise ValueError(
                f"Invalid edit_type {self.edit_type!r}. "
                f"Must be one of {sorted(_VALID_EDIT_TYPES)}."
            )
        self.sample_index = _coerce_nonnegative_int(
            self.sample_index,
            "sample_index",
        )
        self.time_sec = _coerce_nonnegative_float(
            self.time_sec,
            "time_sec",
        )
        self.old_annotation = _coerce_optional_annotation(self.old_annotation)
        self.new_annotation = _coerce_optional_annotation(self.new_annotation)
        if self.edit_type == EDIT_MOVE_PEAK:
            if self.target_sample_index is None or self.target_time_sec is None:
                raise ValueError(
                    "move_peak edits require target_sample_index and target_time_sec."
                )
            self.target_sample_index = _coerce_nonnegative_int(
                self.target_sample_index,
                "target_sample_index",
            )
            self.target_time_sec = _coerce_nonnegative_float(
                self.target_time_sec,
                "target_time_sec",
            )
        else:
            if self.target_sample_index is not None:
                self.target_sample_index = _coerce_nonnegative_int(
                    self.target_sample_index,
                    "target_sample_index",
                )
            if self.target_time_sec is not None:
                self.target_time_sec = _coerce_nonnegative_float(
                    self.target_time_sec,
                    "target_time_sec",
                )
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        else:
            self.timestamp = str(self.timestamp)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "edit_type": self.edit_type,
            "sample_index": int(self.sample_index),
            "time_sec": float(self.time_sec),
            "old_annotation": self.old_annotation,
            "new_annotation": self.new_annotation,
            "target_sample_index": (
                None if self.target_sample_index is None
                else int(self.target_sample_index)
            ),
            "target_time_sec": (
                None if self.target_time_sec is None
                else float(self.target_time_sec)
            ),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Tier1PeakEdit:
        if not isinstance(d, dict):
            raise TypeError(
                f"Tier1PeakEdit payload must be an object, got {type(d).__name__}"
            )
        return cls(
            signal_id=d["signal_id"],
            edit_type=d["edit_type"],
            sample_index=d["sample_index"],
            time_sec=d["time_sec"],
            old_annotation=d.get("old_annotation"),
            new_annotation=d.get("new_annotation"),
            target_sample_index=d.get("target_sample_index"),
            target_time_sec=d.get("target_time_sec"),
            timestamp=d.get("timestamp", ""),
        )


@dataclass
class Tier1EditsStore:
    """Accumulated manual peak edits for one raw channel.

    Maintains an ordered edit list plus undo/redo stacks.
    All state is JSON-serializable (no numpy arrays).
    """

    signal_id: str
    edits: list[Tier1PeakEdit] = field(default_factory=list)
    _undo_stack: list[Tier1PeakEdit] = field(default_factory=list)
    _redo_stack: list[Tier1PeakEdit] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.signal_id = _coerce_nonempty_str(self.signal_id, "signal_id")
        self.edits = _normalize_store_edit_list(
            self.edits,
            field_name="edits",
            signal_id=self.signal_id,
        )
        self._undo_stack = _normalize_store_edit_list(
            self._undo_stack,
            field_name="_undo_stack",
            signal_id=self.signal_id,
        )
        self._redo_stack = _normalize_store_edit_list(
            self._redo_stack,
            field_name="_redo_stack",
            signal_id=self.signal_id,
        )
        active_ids = {id(edit) for edit in self.edits}
        self._undo_stack = [
            edit for edit in self._undo_stack
            if id(edit) in active_ids
        ]
        self._redo_stack = [
            edit for edit in self._redo_stack
            if id(edit) not in active_ids
        ]
        if len(self._undo_stack) > self._UNDO_LIMIT:
            self._undo_stack = self._undo_stack[-self._UNDO_LIMIT:]

    # ── query ─────────────────────────────────────────────────────

    @property
    def has_edits(self) -> bool:
        return len(self.edits) > 0

    @property
    def edit_count(self) -> int:
        return len(self.edits)

    @property
    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def summary(self) -> dict[str, int]:
        """Return counts by edit type."""
        counts = {
            "peaks_added": 0,
            "peaks_removed": 0,
            "reclassified": 0,
            "peaks_moved": 0,
        }
        for e in self.edits:
            if e.edit_type == EDIT_ADD_PEAK:
                counts["peaks_added"] += 1
            elif e.edit_type == EDIT_REMOVE_PEAK:
                counts["peaks_removed"] += 1
            elif e.edit_type == EDIT_RECLASSIFY:
                counts["reclassified"] += 1
            elif e.edit_type == EDIT_MOVE_PEAK:
                counts["peaks_moved"] += 1
        return counts

    def count_by_type(self, edit_type: str) -> int:
        """Return the number of active edits of *edit_type*."""
        if edit_type not in _VALID_EDIT_TYPES:
            raise ValueError(
                f"Invalid edit_type {edit_type!r}. "
                f"Must be one of {sorted(_VALID_EDIT_TYPES)}."
            )
        return sum(1 for edit in self.edits if edit.edit_type == edit_type)

    # ── mutate ────────────────────────────────────────────────────

    _UNDO_LIMIT: int = 500  # Max undo history depth (matches Tier2)

    def apply(self, edit: Tier1PeakEdit) -> None:
        """Apply a new edit, clearing the redo stack."""
        if edit.signal_id != self.signal_id:
            raise ValueError(
                f"Edit signal_id {edit.signal_id!r} does not match "
                f"store signal_id {self.signal_id!r}"
            )
        self.edits.append(edit)
        self._undo_stack.append(edit)
        if len(self._undo_stack) > self._UNDO_LIMIT:
            self._undo_stack = self._undo_stack[-self._UNDO_LIMIT:]
        self._redo_stack.clear()
        _cat = _edit_category_hint(self.signal_id)
        diag.event(f"tier1.edit.{_cat}.applied", {
            "signal_id": self.signal_id,
            "edit_type": edit.edit_type,
            "sample_index": int(edit.sample_index),
            "time_sec": float(edit.time_sec),
            "old_annotation": edit.old_annotation,
            "new_annotation": edit.new_annotation,
            "target_sample_index": (
                int(edit.target_sample_index)
                if edit.target_sample_index is not None else None
            ),
            "n_edits_total": len(self.edits),
        })

    def undo(self) -> Tier1PeakEdit | None:
        """Undo the most recent edit.  Returns the undone edit, or None."""
        if not self._undo_stack:
            return None
        edit = self._undo_stack.pop()
        # Use identity (id) instead of equality (==) to avoid removing
        # the wrong edit when two edits have identical field values.
        removed = False
        for i in range(len(self.edits) - 1, -1, -1):
            if self.edits[i] is edit:
                del self.edits[i]
                removed = True
                break
        if not removed:
            import logging
            logging.getLogger(__name__).warning(
                "Cannot undo Tier 1 edit at sample %d (signal %s): edit "
                "is not active. Stale undo-stack entry discarded.",
                edit.sample_index, edit.signal_id,
            )
            return None
        self._redo_stack.append(edit)
        _cat = _edit_category_hint(self.signal_id)
        diag.event(f"tier1.edit.{_cat}.undone", {
            "signal_id": self.signal_id,
            "edit_type": edit.edit_type,
            "sample_index": int(edit.sample_index),
            "n_edits_remaining": len(self.edits),
        })
        return edit

    def redo(self) -> Tier1PeakEdit | None:
        """Redo the most recently undone edit.  Returns the redone edit, or None."""
        if not self._redo_stack:
            return None
        edit = self._redo_stack.pop()
        if any(active is edit for active in self.edits):
            import logging
            logging.getLogger(__name__).warning(
                "Cannot redo Tier 1 edit at sample %d (signal %s): edit "
                "is already active. Stale redo-stack entry discarded.",
                edit.sample_index, edit.signal_id,
            )
            return None
        self.edits.append(edit)
        self._undo_stack.append(edit)
        if len(self._undo_stack) > self._UNDO_LIMIT:
            self._undo_stack = self._undo_stack[-self._UNDO_LIMIT:]
        _cat = _edit_category_hint(self.signal_id)
        diag.event(f"tier1.edit.{_cat}.redone", {
            "signal_id": self.signal_id,
            "edit_type": edit.edit_type,
            "sample_index": int(edit.sample_index),
            "n_edits_total": len(self.edits),
        })
        return edit

    # ── copy ──────────────────────────────────────────────────────

    def copy(self) -> Tier1EditsStore:
        """Return a deep copy (for thread-safe handoff to workers).

        Each Tier1PeakEdit is a frozen-value dataclass with only plain
        Python types, so a shallow copy of each object via ``from_dict``
        suffices — no nested mutable state.
        """
        copied_by_identity: dict[int, Tier1PeakEdit] = {}

        def _copy_edit(e: Tier1PeakEdit) -> Tier1PeakEdit:
            key = id(e)
            if key not in copied_by_identity:
                copied_by_identity[key] = Tier1PeakEdit(
                    signal_id=e.signal_id,
                    edit_type=e.edit_type,
                    sample_index=e.sample_index,
                    time_sec=e.time_sec,
                    old_annotation=e.old_annotation,
                    new_annotation=e.new_annotation,
                    target_sample_index=e.target_sample_index,
                    target_time_sec=e.target_time_sec,
                    timestamp=e.timestamp,
                )
            return copied_by_identity[key]

        return Tier1EditsStore(
            signal_id=self.signal_id,
            edits=[_copy_edit(e) for e in self.edits],
            _undo_stack=[_copy_edit(e) for e in self._undo_stack],
            _redo_stack=[_copy_edit(e) for e in self._redo_stack],
        )

    # ── serialization ─────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict.

        Undo/redo stacks are NOT persisted — they are session-ephemeral.
        On restore, all edits are loaded but undo history starts fresh.
        """
        return {
            "signal_id": self.signal_id,
            "edits": [e.to_dict() for e in self.edits],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Tier1EditsStore:
        if not isinstance(d, dict):
            raise TypeError(
                f"Tier1EditsStore payload must be an object, got {type(d).__name__}"
            )
        signal_id = _coerce_nonempty_str(d["signal_id"], "signal_id")
        raw_edits = d.get("edits", [])
        if raw_edits is None:
            raw_edits = []
        if not isinstance(raw_edits, list):
            raise TypeError(
                f"edits must be a list of Tier1PeakEdit payloads, "
                f"got {type(raw_edits).__name__}"
            )
        edits: list[Tier1PeakEdit] = []
        for idx, payload in enumerate(raw_edits):
            try:
                edits.append(Tier1PeakEdit.from_dict(payload))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"edits[{idx}] is invalid ({exc})") from exc
        return cls(signal_id=signal_id, edits=edits)

    # ── apply to detection results ────────────────────────────────

    def _check_signal_id(self, result_signal_id: str) -> None:
        """Raise ValueError if this store's signal_id doesn't match the result."""
        if self.signal_id != result_signal_id:
            raise ValueError(
                f"Tier1EditsStore signal_id {self.signal_id!r} does not "
                f"match detection result signal_id {result_signal_id!r}. "
                f"Edits must not be applied across channels."
            )

    def apply_to_ecg_result(
        self, result: ECGDetectionResult,
    ) -> ECGDetectionResult:
        """Return a new ECGDetectionResult with all edits applied.

        Never mutates *result*.  Recomputes ``ibi_ms`` and ``hr_bpm``
        from the modified peak arrays, then re-runs the physiologic-range
        annotation pass so N/A flags reflect the new IBI series (a peak
        added between two real beats can create a too-short RR that must
        be flagged after the edit).
        """
        if not self.edits:
            return result
        self._check_signal_id(result.signal_id)

        peaks = result.r_peak_indices.copy()
        times = result.r_peak_times_sec.copy()
        annots = result.beat_annotations.copy()
        manual_normal_samples: set[int] = set()

        for edit in self.edits:
            peaks, times, annots = _apply_one_edit(
                peaks, times, annots, edit,
            )
            if edit.edit_type == EDIT_RECLASSIFY and edit.new_annotation == "N":
                manual_normal_samples.add(int(edit.sample_index))

        params_in = _safe_processing_params(result.processing_params)
        ibi_ms = peak_intervals_ms(
            times, peaks, _finite_float_param(params_in, "sampling_rate_hz", 0.0),
        )
        hr_bpm = _rate_from_intervals(ibi_ms, numerator=60000.0)

        # Re-apply physiologic-range annotation on the updated IBIs so
        # neighbours of edited peaks reflect the new RR distances.
        min_rr, max_rr = _ordered_float_params(
            params_in,
            min_key="min_rr_ms",
            min_default=300.0,
            max_key="max_rr_ms",
            max_default=2000.0,
        )
        ectopic_threshold = _finite_float_param(
            params_in,
            "ectopic_threshold",
            0.20,
            min_exclusive=0.0,
        )
        annots = _reannotate_ecg(
            annots,
            ibi_ms,
            min_rr_ms=min_rr,
            max_rr_ms=max_rr,
            ectopic_threshold=ectopic_threshold,
        )
        annots = _restore_manual_normal_annotations(
            peaks,
            annots,
            manual_normal_samples,
            mark_restarts=True,
        )
        valid_intervals = interval_valid_mask(annots)
        if valid_intervals.size == hr_bpm.size:
            hr_bpm = np.where(valid_intervals, hr_bpm, np.nan)

        params = dict(params_in)
        params["manual_edits_applied"] = True
        params["manual_edit_count"] = len(self.edits)

        return ECGDetectionResult(
            signal_id=result.signal_id,
            r_peak_indices=peaks,
            r_peak_times_sec=times,
            ibi_ms=ibi_ms,
            hr_bpm=hr_bpm,
            beat_annotations=annots,
            quality_report=result.quality_report,
            processing_params=params,
        )

    def apply_to_respiratory_result(
        self, result: RespiratoryResult,
    ) -> RespiratoryResult:
        """Return a new RespiratoryResult with all edits applied."""
        if not self.edits:
            return result
        self._check_signal_id(result.signal_id)

        peaks = result.breath_peak_indices.copy()
        times = result.breath_peak_times_sec.copy()
        annots = result.breath_annotations.copy()
        manual_normal_samples: set[int] = set()

        for edit in self.edits:
            peaks, times, annots = _apply_one_edit(
                peaks, times, annots, edit,
            )
            if edit.edit_type == EDIT_RECLASSIFY and edit.new_annotation == "N":
                manual_normal_samples.add(int(edit.sample_index))

        intervals, rate = _recompute_intervals_resp(times)
        amplitudes = _align_optional_per_peak_values(
            result.breath_peak_times_sec,
            result.breath_amplitudes,
            times,
        )
        # Every remaining per-breath respbelt array is peak-aligned exactly
        # like breath_amplitudes.  They MUST be carried through, otherwise a
        # single manual edit drops the BreathSQI / BreathRVT / BreathIsSigh /
        # BreathSighRatio derived signals from the session and every export.
        aligned_per_breath = {
            name: _align_optional_per_peak_values(
                result.breath_peak_times_sec,
                getattr(result, name),
                times,
            )
            for name in (
                "sigh_amplitude_ratios",
                "breath_insp_onset_sec",
                "breath_trough_sec",
                "breath_sqi",
                "breath_rvt",
            )
        }
        aligned_is_sigh = _align_optional_per_peak_flags(
            result.breath_peak_times_sec,
            result.is_sigh,
            times,
        )
        aligned_context = _align_optional_per_peak_labels(
            result.breath_peak_times_sec,
            result.breath_context_label,
            times,
        )
        params_in = _safe_processing_params(result.processing_params)
        min_bi, max_bi = _ordered_float_params(
            params_in,
            min_key="min_breath_interval_sec",
            min_default=1.0,
            max_key="max_breath_interval_sec",
            max_default=15.0,
        )
        annots = _reannotate_resp(
            annots, intervals,
            min_breath_interval_sec=min_bi,
            max_breath_interval_sec=max_bi,
        )
        annots = _restore_manual_normal_annotations(
            peaks,
            annots,
            manual_normal_samples,
        )
        params = dict(params_in)
        params["manual_edits_applied"] = True
        params["manual_edit_count"] = len(self.edits)
        if result.window_times_sec is not None or result.breath_amplitudes is not None:
            params["respbelt_outputs_edit_policy"] = (
                "per-breath amplitude/SQI/RVT/onset/trough/sigh-ratio/context "
                "preserved for unchanged peaks (NaN / False / '' for peaks "
                "added by an edit); windowed and session-summary respbelt "
                "outputs preserved verbatim from the algorithmic result"
            )

        return RespiratoryResult(
            signal_id=result.signal_id,
            breath_peak_indices=peaks,
            breath_peak_times_sec=times,
            breath_intervals_sec=intervals,
            breath_rate_bpm=rate,
            breath_annotations=annots,
            quality_report=result.quality_report,
            processing_params=params,
            breath_amplitudes=amplitudes,
            window_times_sec=_copy_optional_array(result.window_times_sec),
            window_rr_fused_bpm=_copy_optional_array(result.window_rr_fused_bpm),
            window_depth_rel=_copy_optional_array(result.window_depth_rel),
            window_rvt=_copy_optional_array(result.window_rvt),
            window_sqi=_copy_optional_array(result.window_sqi),
            window_confidence=_copy_optional_array(result.window_confidence),
            window_n_sighs=_copy_optional_array(result.window_n_sighs),
            respbelt_summary_rr_bpm=result.respbelt_summary_rr_bpm,
            respbelt_summary_depth_rel=result.respbelt_summary_depth_rel,
            respbelt_summary_sqi=result.respbelt_summary_sqi,
            respbelt_summary_n_sighs=result.respbelt_summary_n_sighs,
            respbelt_summary_sigh_rate_per_min=(
                result.respbelt_summary_sigh_rate_per_min
            ),
            is_sigh=aligned_is_sigh,
            sigh_amplitude_ratios=aligned_per_breath["sigh_amplitude_ratios"],
            breath_insp_onset_sec=aligned_per_breath["breath_insp_onset_sec"],
            breath_trough_sec=aligned_per_breath["breath_trough_sec"],
            breath_sqi=aligned_per_breath["breath_sqi"],
            breath_rvt=aligned_per_breath["breath_rvt"],
            breath_context_label=aligned_context,
        )

    def apply_to_ppg_result(
        self, result: PPGDetectionResult,
    ) -> PPGDetectionResult:
        """Return a new PPGDetectionResult with all edits applied."""
        if not self.edits:
            return result
        self._check_signal_id(result.signal_id)

        peaks = result.pulse_peak_indices.copy()
        times = result.pulse_peak_times_sec.copy()
        annots = result.beat_annotations.copy()
        manual_normal_samples: set[int] = set()

        for edit in self.edits:
            peaks, times, annots = _apply_one_edit(
                peaks, times, annots, edit,
            )
            if edit.edit_type == EDIT_RECLASSIFY and edit.new_annotation == "N":
                manual_normal_samples.add(int(edit.sample_index))

        params_in = _safe_processing_params(result.processing_params)
        ppi_ms = peak_intervals_ms(
            times, peaks, _finite_float_param(params_in, "sampling_rate_hz", 0.0),
        )
        hr_bpm = _rate_from_intervals(ppi_ms, numerator=60000.0)
        min_peak_distance_sec, max_peak_distance_sec = _ordered_float_params(
            params_in,
            min_key="min_peak_distance_sec",
            min_default=0.25,
            max_key="max_peak_distance_sec",
            max_default=2.0,
        )
        min_ppi_ms = min_peak_distance_sec * 1000.0
        max_ppi_ms = max_peak_distance_sec * 1000.0
        ectopic_threshold = _finite_float_param(
            params_in,
            "ectopic_threshold",
            0.20,
            min_exclusive=0.0,
        )
        annots = _reannotate_ppg(
            annots,
            ppi_ms,
            min_ppi_ms=min_ppi_ms,
            max_ppi_ms=max_ppi_ms,
            ectopic_threshold=ectopic_threshold,
        )
        annots = _restore_manual_normal_annotations(
            peaks,
            annots,
            manual_normal_samples,
            mark_restarts=True,
        )
        valid_intervals = interval_valid_mask(annots)
        if valid_intervals.size == hr_bpm.size:
            hr_bpm = np.where(valid_intervals, hr_bpm, np.nan)

        params = dict(params_in)
        params["manual_edits_applied"] = True
        params["manual_edit_count"] = len(self.edits)

        return PPGDetectionResult(
            signal_id=result.signal_id,
            pulse_peak_indices=peaks,
            pulse_peak_times_sec=times,
            ppi_ms=ppi_ms,
            hr_bpm=hr_bpm,
            beat_annotations=annots,
            quality_report=result.quality_report,
            processing_params=params,
        )


# ── internal helpers ──────────────────────────────────────────────


def _ensure_annot_dtype(annots: np.ndarray, value: str) -> np.ndarray:
    """Widen the annotation array's Unicode dtype if *value* is longer.

    Numpy fixed-width Unicode arrays (``U1``, ``U2``, ...) silently
    truncate strings that exceed the dtype width.  This helper returns
    the same array (or a widened copy) so that *value* can be stored
    without truncation.
    """
    if annots.dtype.kind != "U":
        # Empty array or non-string dtype — cast to fit the value.
        needed = max(len(value), 1)
        return annots.astype(f"U{needed}")
    current_width = annots.dtype.itemsize // 4  # numpy U width in chars
    if len(value) > current_width:
        return annots.astype(f"U{len(value)}")
    return annots


def _restore_manual_normal_annotations(
    peaks: np.ndarray,
    annotations: np.ndarray,
    manual_normal_samples: set[int],
    *,
    mark_restarts: bool = False,
) -> np.ndarray:
    """Preserve explicit user "normal" reclassifications after auto flags."""
    if not manual_normal_samples or len(peaks) == 0 or len(annotations) == 0:
        return annotations
    try:
        mask = np.isin(
            np.asarray(peaks, dtype=np.int64).reshape(-1),
            np.asarray(sorted(manual_normal_samples), dtype=np.int64),
        )
    except Exception as exc:
        diag.event(
            "tier1.edit.replay_failed",
            {
                "stage": "restore_manual_normal_annotations",
                "n_peaks": int(len(peaks)),
                "n_manual_normal": len(manual_normal_samples),
                "error": str(exc),
            },
            level="error",
        )
        raise ValueError(
            "Failed to restore manual 'normal' beat reclassifications after "
            "auto-flagging; the stored manual edits or peak indices are "
            "malformed. Refusing to silently drop user edits."
        ) from exc
    n = min(mask.size, len(annotations))
    if n <= 0 or not bool(np.any(mask[:n])):
        return annotations
    out = _ensure_annot_dtype(annotations.copy(), "N")
    out[np.flatnonzero(mask[:n])] = "N"
    return mark_interval_restarts(out) if mark_restarts else out


def _safe_processing_params(value: Any) -> dict[str, Any]:
    """Return a shallow dict copy of result processing params.

    Older or corrupted in-memory result objects can carry a non-mapping
    ``processing_params`` value.  Manual edit replay should still run
    with conservative defaults instead of failing while applying edits.
    """
    if not isinstance(value, Mapping):
        return {}
    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def _finite_float_param(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_exclusive: float | None = None,
) -> float:
    """Read a persisted numeric processing parameter with fallback.

    Manual edit replay should never fail because a saved provenance
    value is missing, non-numeric, or non-finite.  The original
    ``processing_params`` are still preserved in the returned result;
    this helper only chooses safe thresholds for reannotation.
    """
    try:
        value = float(params.get(key, default))
    except (TypeError, ValueError):
        return default
    if not np.isfinite(value):
        return default
    if min_exclusive is not None and value <= min_exclusive:
        return default
    return value


def _ordered_float_params(
    params: dict[str, Any],
    *,
    min_key: str,
    min_default: float,
    max_key: str,
    max_default: float,
) -> tuple[float, float]:
    """Return ordered positive min/max thresholds from persisted params."""
    min_value = _finite_float_param(
        params,
        min_key,
        min_default,
        min_exclusive=0.0,
    )
    max_value = _finite_float_param(
        params,
        max_key,
        max_default,
        min_exclusive=0.0,
    )
    if min_value >= max_value:
        return min_default, max_default
    return min_value, max_value


def _coerce_tolerance_samples(value: Any) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(numeric) or numeric < 0:
        return 0
    return int(numeric)


def _sanitize_peak_indices_for_reapply(
    peak_indices: Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        raw = np.asarray(peak_indices, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=int), None
    if raw.size == 0:
        return np.array([], dtype=int), np.array([], dtype=bool)
    max_int = float(np.iinfo(np.int64).max)
    valid = (
        np.isfinite(raw)
        & (raw >= 0.0)
        & (raw <= max_int)
        & (np.floor(raw) == raw)
    )
    if not np.any(valid):
        return np.array([], dtype=int), valid
    return raw[valid].astype(np.int64), valid


def _apply_one_edit(
    peaks: np.ndarray,
    times: np.ndarray,
    annots: np.ndarray,
    edit: Tier1PeakEdit,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply a single edit to sorted peak/time/annotation arrays.

    Returns new arrays (never mutates inputs passed in, though the
    caller may have already copied them).
    """
    if edit.edit_type == EDIT_ADD_PEAK:
        if len(peaks) > 0 and edit.sample_index in peaks:
            import logging
            logging.getLogger(__name__).warning(
                "Peak already exists at sample %d (signal %s). "
                "Add-peak edit skipped to prevent duplicate.",
                edit.sample_index, edit.signal_id,
            )
            return peaks, times, annots
        insert_pos = int(np.searchsorted(peaks, edit.sample_index))
        peaks = np.insert(peaks, insert_pos, edit.sample_index)
        times = np.insert(times, insert_pos, edit.time_sec)
        annotation = edit.new_annotation if edit.new_annotation else "N"
        annots = _ensure_annot_dtype(annots, annotation)
        annots = np.insert(annots, insert_pos, annotation)
        # Validate time monotonicity after insertion — re-sort if broken.
        if len(times) >= 2 and not np.all(np.diff(times) >= 0):
            import logging
            logging.getLogger(__name__).warning(
                "add_peak at sample %d with time_sec=%.4f breaks time "
                "monotonicity (signal %s). Re-sorting peaks by time.",
                edit.sample_index, edit.time_sec, edit.signal_id,
            )
            sort_order = np.argsort(times)
            peaks = peaks[sort_order]
            times = times[sort_order]
            annots = annots[sort_order]

    elif edit.edit_type == EDIT_REMOVE_PEAK:
        matches = np.where(peaks == edit.sample_index)[0]
        if len(matches) == 0:
            # Peak already removed or doesn't exist — skip silently.
            # This can happen when edits from a previous detection run
            # are re-applied after the algorithm changed.
            import logging
            logging.getLogger(__name__).warning(
                "Cannot remove peak at sample %d — not found in peak array "
                "(signal %s). Edit skipped.",
                edit.sample_index, edit.signal_id,
            )
            return peaks, times, annots
        idx = matches[0]
        peaks = np.delete(peaks, idx)
        times = np.delete(times, idx)
        annots = np.delete(annots, idx)

    elif edit.edit_type == EDIT_RECLASSIFY:
        matches = np.where(peaks == edit.sample_index)[0]
        if len(matches) == 0:
            import logging
            logging.getLogger(__name__).warning(
                "Cannot reclassify peak at sample %d — not found in peak "
                "array (signal %s). Edit skipped.",
                edit.sample_index, edit.signal_id,
            )
            return peaks, times, annots
        idx = matches[0]
        annotation = edit.new_annotation if edit.new_annotation else "N"
        annots = _ensure_annot_dtype(annots, annotation)
        annots = annots.copy()
        annots[idx] = annotation

    elif edit.edit_type == EDIT_MOVE_PEAK:
        matches = np.where(peaks == edit.sample_index)[0]
        if len(matches) == 0:
            import logging
            logging.getLogger(__name__).warning(
                "Cannot move peak at sample %d — not found in peak array "
                "(signal %s). Edit skipped.",
                edit.sample_index, edit.signal_id,
            )
            return peaks, times, annots
        if edit.target_sample_index is None or edit.target_time_sec is None:
            import logging
            logging.getLogger(__name__).warning(
                "Cannot move peak at sample %d — target is missing "
                "(signal %s). Edit skipped.",
                edit.sample_index, edit.signal_id,
            )
            return peaks, times, annots

        old_idx = int(matches[0])
        target_sample_index = int(edit.target_sample_index)
        target_time_sec = float(edit.target_time_sec)
        annotation = (
            edit.new_annotation
            if edit.new_annotation
            else str(annots[old_idx]) if len(annots) > old_idx
            else "N"
        )
        if target_sample_index == int(edit.sample_index):
            annots = _ensure_annot_dtype(annots, annotation)
            times = times.copy()
            times[old_idx] = target_time_sec
            annots = annots.copy()
            annots[old_idx] = annotation
            if len(times) >= 2 and not np.all(np.diff(times) >= 0):
                import logging
                logging.getLogger(__name__).warning(
                    "move_peak at sample %d updated time_sec to %.4f and "
                    "broke time monotonicity (signal %s). Re-sorting peaks by time.",
                    edit.sample_index, target_time_sec, edit.signal_id,
                )
                sort_order = np.argsort(times)
                peaks = peaks[sort_order]
                times = times[sort_order]
                annots = annots[sort_order]
            return peaks, times, annots

        peaks = np.delete(peaks, old_idx)
        times = np.delete(times, old_idx)
        annots = np.delete(annots, old_idx)

        target_matches = np.where(peaks == target_sample_index)[0]
        annots = _ensure_annot_dtype(annots, annotation)
        if len(target_matches) > 0:
            import logging
            logging.getLogger(__name__).warning(
                "Move target sample %d already exists (signal %s). "
                "Original peak removed and existing target re-annotated.",
                target_sample_index, edit.signal_id,
            )
            annots = annots.copy()
            annots[int(target_matches[0])] = annotation
            return peaks, times, annots

        insert_pos = int(np.searchsorted(peaks, target_sample_index))
        peaks = np.insert(peaks, insert_pos, target_sample_index)
        times = np.insert(times, insert_pos, target_time_sec)
        annots = np.insert(annots, insert_pos, annotation)
        if len(times) >= 2 and not np.all(np.diff(times) >= 0):
            import logging
            logging.getLogger(__name__).warning(
                "move_peak from sample %d to %d with target_time_sec=%.4f "
                "breaks time monotonicity (signal %s). Re-sorting peaks by time.",
                edit.sample_index, target_sample_index, target_time_sec,
                edit.signal_id,
            )
            sort_order = np.argsort(times)
            peaks = peaks[sort_order]
            times = times[sort_order]
            annots = annots[sort_order]

    return peaks, times, annots


def partition_reapplicable_peak_edits(
    edits: Tier1EditsStore | list[Tier1PeakEdit] | None,
    peak_indices: np.ndarray,
    *,
    peak_times_sec: np.ndarray | None = None,
    tolerance_samples: int = 0,
    return_summary: bool = False,
) -> (
    tuple[list[Tier1PeakEdit], list[Tier1PeakEdit]]
    | tuple[list[Tier1PeakEdit], list[Tier1PeakEdit], dict[str, Any]]
):
    """Split edits into ``(resolved, unresolved)`` for a new detection run.

    ``add_peak`` edits are always considered re-applicable because they target
    a fixed sample index on the unchanged raw waveform. ``remove_peak`` and
    ``reclassify`` edits must match a detected peak within ``tolerance_samples``.
    A ``remove_peak`` whose target is already absent after re-detection is
    treated as already satisfied and dropped from the resolved store.

    Matching is simulated sequentially against a mutable copy of the new peak
    array so earlier resolved edits affect later ones the same way they would
    during bridge application.
    """
    empty_summary = {
        "total_edits": 0,
        "resolved_count": 0,
        "unresolved_count": 0,
        "dropped_as_satisfied_count": 0,
        "rebased_count": 0,
        "converted_add_to_reclassify_count": 0,
    }
    if edits is None:
        if return_summary:
            return [], [], dict(empty_summary)
        return [], []

    if isinstance(edits, Tier1EditsStore):
        edit_list = list(edits.edits)
    else:
        edit_list = list(edits)
    if not edit_list:
        if return_summary:
            return [], [], dict(empty_summary)
        return [], []

    working_peaks, valid_peak_mask = _sanitize_peak_indices_for_reapply(
        peak_indices,
    )
    if working_peaks.size > 1 and not np.all(np.diff(working_peaks) >= 0):
        sort_order = np.argsort(working_peaks)
        working_peaks = working_peaks[sort_order]
    else:
        sort_order = np.arange(len(working_peaks), dtype=int)

    if peak_times_sec is not None:
        try:
            peak_times_arr = np.asarray(
                peak_times_sec,
                dtype=np.float64,
            ).reshape(-1).copy()
        except (TypeError, ValueError):
            peak_times_arr = np.array([], dtype=np.float64)
        if (
            valid_peak_mask is not None
            and len(peak_times_arr) == len(valid_peak_mask)
        ):
            peak_times_arr = peak_times_arr[valid_peak_mask]
        if len(peak_times_arr) == len(working_peaks):
            working_times = peak_times_arr[sort_order]
        else:
            working_times = working_peaks.astype(np.float64, copy=True)
    else:
        working_times = working_peaks.astype(np.float64, copy=True)
    if len(working_times) > 0:
        working_times = np.asarray(working_times, dtype=np.float64).copy()
        bad_time_mask = ~np.isfinite(working_times) | (working_times < 0.0)
        if np.any(bad_time_mask):
            working_times[bad_time_mask] = working_peaks[
                bad_time_mask
            ].astype(np.float64)
    tol = _coerce_tolerance_samples(tolerance_samples)
    remove_intent_tol = max(tol * 3, 1)
    resolved: list[Tier1PeakEdit] = []
    unresolved: list[Tier1PeakEdit] = []
    summary = {
        "total_edits": len(edit_list),
        "resolved_count": 0,
        "unresolved_count": 0,
        "dropped_as_satisfied_count": 0,
        "rebased_count": 0,
        "converted_add_to_reclassify_count": 0,
    }

    def _copy_edit(
        edit: Tier1PeakEdit,
        **overrides: Any,
    ) -> Tier1PeakEdit:
        payload = edit.to_dict()
        payload.update(overrides)
        return Tier1PeakEdit.from_dict(payload)

    def _mark_resolved(
        original_edit: Tier1PeakEdit,
        resolved_edit: Tier1PeakEdit,
        *,
        converted_add_to_reclassify: bool = False,
    ) -> None:
        resolved.append(resolved_edit)
        summary["resolved_count"] += 1
        if converted_add_to_reclassify:
            summary["converted_add_to_reclassify_count"] += 1
        if resolved_edit.to_dict() != original_edit.to_dict():
            summary["rebased_count"] += 1

    for edit in edit_list:
        if edit.edit_type == EDIT_ADD_PEAK:
            if len(working_peaks) > 0:
                nearest_idx = int(
                    np.argmin(np.abs(working_peaks - int(edit.sample_index))),
                )
                if abs(int(working_peaks[nearest_idx]) - int(edit.sample_index)) <= tol:
                    _mark_resolved(
                        edit,
                        _copy_edit(
                            edit,
                            edit_type=EDIT_RECLASSIFY,
                            sample_index=int(working_peaks[nearest_idx]),
                            time_sec=float(working_times[nearest_idx]),
                            old_annotation=edit.old_annotation,
                            new_annotation=edit.new_annotation or "N",
                            target_sample_index=None,
                            target_time_sec=None,
                        ),
                        converted_add_to_reclassify=True,
                    )
                    continue
            if edit.sample_index not in working_peaks:
                insert_at = int(np.searchsorted(working_peaks, edit.sample_index))
                working_peaks = np.insert(working_peaks, insert_at, edit.sample_index)
                working_times = np.insert(
                    working_times,
                    insert_at,
                    float(edit.time_sec),
                )
            _mark_resolved(edit, edit)
            continue

        if len(working_peaks) == 0:
            if edit.edit_type == EDIT_REMOVE_PEAK:
                summary["dropped_as_satisfied_count"] += 1
                continue
            unresolved.append(edit)
            summary["unresolved_count"] += 1
            continue

        nearest_idx = int(np.argmin(np.abs(working_peaks - edit.sample_index)))
        nearest_distance = abs(int(working_peaks[nearest_idx]) - int(edit.sample_index))
        if nearest_distance > tol:
            if (
                edit.edit_type == EDIT_REMOVE_PEAK
                and nearest_distance > remove_intent_tol
            ):
                # The target peak is no longer present anywhere near the
                # original edit location, so the user's removal intent is
                # already satisfied by the new detection run.
                summary["dropped_as_satisfied_count"] += 1
                continue
            unresolved.append(edit)
            summary["unresolved_count"] += 1
            continue

        matched_sample_index = int(working_peaks[nearest_idx])
        matched_time_sec = float(working_times[nearest_idx])

        if edit.edit_type == EDIT_REMOVE_PEAK:
            working_peaks = np.delete(working_peaks, nearest_idx)
            working_times = np.delete(working_times, nearest_idx)
            _mark_resolved(
                edit,
                _copy_edit(
                    edit,
                    sample_index=matched_sample_index,
                    time_sec=matched_time_sec,
                ),
            )
        elif edit.edit_type == EDIT_MOVE_PEAK:
            if edit.target_sample_index is None:
                unresolved.append(edit)
                summary["unresolved_count"] += 1
                continue
            working_peaks = np.delete(working_peaks, nearest_idx)
            working_times = np.delete(working_times, nearest_idx)

            target_sample_index = int(edit.target_sample_index)
            target_time_sec = float(edit.target_time_sec or edit.time_sec)
            if len(working_peaks) > 0:
                target_nearest_idx = int(
                    np.argmin(
                        np.abs(working_peaks - int(edit.target_sample_index)),
                    ),
                )
                if (
                    abs(
                        int(working_peaks[target_nearest_idx])
                        - int(edit.target_sample_index)
                    ) <= tol
                ):
                    target_sample_index = int(working_peaks[target_nearest_idx])
                    target_time_sec = float(working_times[target_nearest_idx])

            if target_sample_index not in working_peaks:
                insert_at = int(np.searchsorted(working_peaks, target_sample_index))
                working_peaks = np.insert(
                    working_peaks, insert_at, target_sample_index,
                )
                working_times = np.insert(
                    working_times,
                    insert_at,
                    target_time_sec,
                )
            _mark_resolved(
                edit,
                _copy_edit(
                    edit,
                    sample_index=matched_sample_index,
                    time_sec=matched_time_sec,
                    target_sample_index=target_sample_index,
                    target_time_sec=target_time_sec,
                ),
            )
            continue
        else:
            _mark_resolved(
                edit,
                _copy_edit(
                    edit,
                    sample_index=matched_sample_index,
                    time_sec=matched_time_sec,
                ),
            )
            continue

    if return_summary:
        return resolved, unresolved, summary
    return resolved, unresolved


def _rate_from_intervals(
    intervals: np.ndarray,
    *,
    numerator: float,
) -> np.ndarray:
    interval_arr = np.asarray(intervals, dtype=np.float64)
    rate = np.full(interval_arr.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(interval_arr) & (interval_arr > 0.0)
    rate[valid] = numerator / interval_arr[valid]
    return rate


def _recompute_intervals_resp(
    peak_times: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recompute breath intervals (sec) and rate (bpm) from peak times."""
    if len(peak_times) < 2:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    intervals = np.diff(peak_times)
    rate = _rate_from_intervals(intervals, numerator=60.0)
    return intervals, rate


def _reannotate_ecg(
    annotations: np.ndarray,
    ibi_ms: np.ndarray,
    *,
    min_rr_ms: float,
    max_rr_ms: float,
    ectopic_threshold: float,
) -> np.ndarray:
    """Re-apply ECG interval annotations after edits.

    Pre-fix, annotations on adjacent beats remained stale after a
    manual peak insert/delete: an added peak that created a too-short
    RR did NOT update the surrounding annotation to "A".  This helper
    promotes "N" beats to "A" when their adjoining IBI falls outside
    the configured physiologic range, then promotes remaining "N" beats
    to "E" when they deviate from the local IBI pattern.

    Conservative policy: only the "N" -> "A" / "N" -> "E" transitions
    are automatic.
    Any other annotation (E, A, custom code) is treated as a user
    or detector choice and is preserved.  Stale "A" flags are NOT
    cleared back to "N" -- this prevents the reannotate pass from
    silently undoing a user's explicit reclassify edit (e.g. user
    marked a beat as "A", and editing a NEIGHBOUR triggers reannotate).
    """
    if len(ibi_ms) == 0 or len(annotations) == 0:
        return annotations
    out = annotations.copy()
    # "S" is a DERIVED restart marker (mark_interval_restarts), not a
    # detector or user classification.  Leaving it in place would exclude
    # the beat from the N->A/N->E promotion below, and the trailing
    # mark_interval_restarts would then reset it to "N" -- silently
    # admitting an out-of-range IBI that a full re-detection flags as "A".
    out[out == RESTART_AFTER_INVALID_ANNOTATION] = NORMAL_ANNOTATION
    n = min(len(ibi_ms), max(len(out) - 1, 0))
    if n <= 0:
        return mark_interval_restarts(out)

    ibi = np.asarray(ibi_ms, dtype=np.float64).reshape(-1)[:n]
    target = out[1:n + 1]
    too_short = ibi < min_rr_ms
    too_long = ibi > max_rr_ms
    range_violation = too_short | too_long
    normal = target == "N"
    target[normal & range_violation] = "A"

    normal = target == "N"
    local_window = min(ECTOPIC_ROLLING_WINDOW, len(ibi))
    if local_window >= 3:
        import pandas as pd

        artifact_ibi_mask = (target == "A") | range_violation
        ibi_for_median = np.where(artifact_ibi_mask, np.nan, ibi)
        local_median = pd.Series(ibi_for_median).rolling(
            window=local_window,
            center=True,
            min_periods=min(ECTOPIC_MIN_PERIODS, local_window),
        ).median().to_numpy()
        usable = np.isfinite(local_median) & (local_median > 0)
        deviation = np.full_like(ibi, np.nan, dtype=np.float64)
        deviation[usable] = (
            np.abs(ibi[usable] - local_median[usable])
            / local_median[usable]
        )
        ectopic_mask = np.where(usable, deviation > ectopic_threshold, False)
        if usable.any():
            signed_dev = np.full_like(ibi, np.nan, dtype=np.float64)
            signed_dev[usable] = (
                (ibi[usable] - local_median[usable])
                / local_median[usable]
            )
            cleared = np.zeros_like(ectopic_mask, dtype=bool)
            short_then_long = (
                (signed_dev[:-1] < -ectopic_threshold)
                & (signed_dev[1:] > ectopic_threshold)
                & ectopic_mask[:-1]
                & ectopic_mask[1:]
            )
            cleared[1:] = short_then_long
            ectopic_mask = ectopic_mask & ~cleared
        target[normal & ectopic_mask] = "E"
    elif local_window >= 1:
        reference = ibi[~range_violation & np.isfinite(ibi)]
        if reference.size >= 1:
            median = float(np.median(reference))
            if median > 0:
                deviation = np.abs(ibi - median) / median
                target[normal & (deviation > ectopic_threshold)] = "E"

    if len(out) >= 1 and len(ibi) >= 1 and out[0] == "N":
        if range_violation[0]:
            out[0] = "A"
    return mark_interval_restarts(out)


def _reannotate_resp(
    annotations: np.ndarray,
    intervals_sec: np.ndarray,
    *,
    min_breath_interval_sec: float,
    max_breath_interval_sec: float,
) -> np.ndarray:
    """Re-apply respiratory interval annotations after edits.

    Mirrors the detector annotation scheme: long intervals become ``L``;
    intervals that deviate from the local breathing pattern become ``S``.
    Conservative policy: only normal breaths are promoted. Any non-"N"
    annotation is preserved (a user reclassify or a previous detector
    choice).
    """
    if len(intervals_sec) == 0 or len(annotations) == 0:
        return annotations
    out = annotations.copy()
    n = min(len(intervals_sec), max(len(out) - 1, 0))
    if n <= 0:
        return out

    # The detector uses min_breath_interval_sec as a peak-distance gate,
    # not as a post-hoc annotation code. Manual replay preserves that
    # annotation contract and only applies the detector's L/S labels.
    _ = min_breath_interval_sec
    intervals = np.asarray(intervals_sec, dtype=np.float64).reshape(-1)[:n]
    target = out[1:n + 1]
    n_mask = target == "N"
    too_long = intervals > max_breath_interval_sec
    target[n_mask & too_long] = "L"

    local_window = min(ECTOPIC_ROLLING_WINDOW, len(intervals))
    if local_window >= 3:
        import pandas as pd

        local_med = pd.Series(intervals).rolling(
            window=local_window,
            center=True,
            min_periods=min(ECTOPIC_MIN_PERIODS, local_window),
        ).median().to_numpy()
        usable = np.isfinite(local_med) & (local_med > 0)
        deviation = np.full_like(intervals, np.nan, dtype=np.float64)
        deviation[usable] = (
            np.abs(intervals[usable] - local_med[usable])
            / local_med[usable]
        )
        suspect_mask = np.where(
            usable,
            deviation > RESP_SUSPECT_THRESHOLD,
            False,
        )
        n_mask = target == "N"
        target[n_mask & suspect_mask] = "S"
    return out


def _reannotate_ppg(
    annotations: np.ndarray,
    ppi_ms: np.ndarray,
    *,
    min_ppi_ms: float,
    max_ppi_ms: float,
    ectopic_threshold: float,
) -> np.ndarray:
    """Re-apply PPG interval annotations after manual edits.

    Conservative policy matches the ECG/resp edit paths: only normal
    pulses are promoted to ``A``/``E``. Existing non-normal annotations
    are preserved because they may come from the detector or from an
    explicit user reclassification.
    """
    if len(ppi_ms) == 0 or len(annotations) == 0:
        return annotations
    out = annotations.copy()
    # Same derived-restart normalisation as the ECG path -- see
    # _reannotate_ecg for why "S" must not block promotion.
    out[out == RESTART_AFTER_INVALID_ANNOTATION] = NORMAL_ANNOTATION
    n = min(len(ppi_ms), max(len(out) - 1, 0))
    if n <= 0:
        return mark_interval_restarts(out)

    ppi = np.asarray(ppi_ms, dtype=np.float64).reshape(-1)[:n]
    target = out[1:n + 1]
    normal = target == "N"
    range_violation = (ppi < min_ppi_ms) | (ppi > max_ppi_ms)
    target[normal & range_violation] = "A"

    normal = target == "N"
    local_window = min(ECTOPIC_ROLLING_WINDOW, len(ppi))
    if local_window >= 3:
        import pandas as pd

        ppi_for_median = np.where(range_violation, np.nan, ppi)
        local_median = pd.Series(ppi_for_median).rolling(
            window=local_window,
            center=True,
            min_periods=min(ECTOPIC_MIN_PERIODS, local_window),
        ).median().to_numpy()
        usable = np.isfinite(local_median) & (local_median > 0)
        deviation = np.full_like(ppi, np.nan, dtype=np.float64)
        deviation[usable] = (
            np.abs(ppi[usable] - local_median[usable])
            / local_median[usable]
        )
        ectopic_mask = np.where(usable, deviation > ectopic_threshold, False)
        if usable.any():
            signed_dev = np.full_like(ppi, np.nan, dtype=np.float64)
            signed_dev[usable] = (
                (ppi[usable] - local_median[usable])
                / local_median[usable]
            )
            cleared = np.zeros_like(ectopic_mask, dtype=bool)
            short_then_long = (
                (signed_dev[:-1] < -ectopic_threshold)
                & (signed_dev[1:] > ectopic_threshold)
                & ectopic_mask[:-1]
                & ectopic_mask[1:]
            )
            cleared[1:] = short_then_long
            ectopic_mask = ectopic_mask & ~cleared
        target[normal & ectopic_mask] = "E"
    elif local_window >= 1:
        reference = ppi[~range_violation & np.isfinite(ppi)]
        if reference.size >= 1:
            median = float(np.median(reference))
            if median > 0:
                deviation = np.abs(ppi - median) / median
                target[normal & (deviation > ectopic_threshold)] = "E"

    return mark_interval_restarts(out)


def _copy_optional_array(values: np.ndarray | None) -> np.ndarray | None:
    return None if values is None else values.copy()


def _match_peak_indices(
    old_times: np.ndarray,
    new_times: np.ndarray,
    n_values: int,
    *,
    tolerance_sec: float = 1e-6,
) -> np.ndarray:
    """Map every new peak time onto the old peak it came from.

    Returns an ``int64`` array of ``len(new_times)`` holding the index
    into the ORIGINAL per-peak value array, or ``-1`` when no old peak
    lies within ``tolerance_sec`` (i.e. the peak was newly added).

    Vectorised O(N log N) implementation: for each new time, find the
    nearest old time via ``np.searchsorted`` over the (already-sorted)
    old_times array, then check both flanking neighbours within
    ``tolerance_sec``.  Pre-fix this used a per-element ``np.argmin``
    over the full old_times array, giving O(N_new * N_old) which became
    a UI-hang risk on long ECG recordings with many edits (e.g.
    3600 peaks * 3600 peaks = 13 M comparisons per edit apply).
    """
    unmatched = np.full(len(new_times), -1, dtype=np.int64)
    if len(old_times) == 0 or n_values == 0 or len(new_times) == 0:
        return unmatched

    old_times_arr = np.asarray(old_times, dtype=np.float64).reshape(-1)
    n_old = min(len(old_times_arr), int(n_values))
    if n_old == 0:
        return unmatched
    old_times_arr = old_times_arr[:n_old]
    source_idx = np.arange(n_old, dtype=np.int64)

    finite_old = np.isfinite(old_times_arr)
    if not np.any(finite_old):
        return unmatched
    old_times_arr = old_times_arr[finite_old]
    source_idx = source_idx[finite_old]

    # searchsorted requires sorted input.  Detection results are
    # produced sorted; assert defensively for non-monotonic edge cases.
    if len(old_times_arr) > 1 and not np.all(np.diff(old_times_arr) >= 0):
        order = np.argsort(old_times_arr, kind="stable")
        old_times_arr = old_times_arr[order]
        source_idx = source_idx[order]

    new_times_arr = np.asarray(new_times, dtype=np.float64).reshape(-1)
    # Right-side insertion indices, then check both i-1 and i for the
    # closest match.
    n_old_eff = len(old_times_arr)
    insert_idx = np.searchsorted(old_times_arr, new_times_arr, side="left")
    left_idx = np.clip(insert_idx - 1, 0, n_old_eff - 1)
    right_idx = np.clip(insert_idx, 0, n_old_eff - 1)

    left_dist = np.abs(old_times_arr[left_idx] - new_times_arr)
    right_dist = np.abs(old_times_arr[right_idx] - new_times_arr)
    pick_left = left_dist <= right_dist
    nearest_idx = np.where(pick_left, left_idx, right_idx)
    nearest_dist = np.where(pick_left, left_dist, right_dist)

    matches = nearest_dist <= float(tolerance_sec)
    unmatched[matches] = source_idx[nearest_idx[matches]]
    return unmatched


def _align_optional_per_peak_values(
    old_times: np.ndarray,
    old_values: np.ndarray | None,
    new_times: np.ndarray,
    *,
    tolerance_sec: float = 1e-6,
) -> np.ndarray | None:
    """Carry per-peak float values through edits; new peaks get NaN."""
    if old_values is None:
        return None
    aligned = np.full(len(new_times), np.nan, dtype=np.float64)
    old_values_arr = np.asarray(old_values, dtype=np.float64).reshape(-1)
    source = _match_peak_indices(
        old_times, new_times, len(old_values_arr),
        tolerance_sec=tolerance_sec,
    )
    hit = source >= 0
    aligned[hit] = old_values_arr[source[hit]]
    return aligned


def _align_optional_per_peak_flags(
    old_times: np.ndarray,
    old_values: np.ndarray | None,
    new_times: np.ndarray,
    *,
    tolerance_sec: float = 1e-6,
) -> np.ndarray | None:
    """Carry per-peak boolean flags through edits; new peaks get False.

    ``is_sigh`` must stay a bool array of exactly ``len(new_times)`` —
    ``tier1_bridge.respiratory_result_to_signal_series`` gates the
    ``BreathIsSigh`` derived signal on that length match.
    """
    if old_values is None:
        return None
    aligned = np.zeros(len(new_times), dtype=bool)
    old_values_arr = np.asarray(old_values).reshape(-1).astype(bool)
    source = _match_peak_indices(
        old_times, new_times, len(old_values_arr),
        tolerance_sec=tolerance_sec,
    )
    hit = source >= 0
    aligned[hit] = old_values_arr[source[hit]]
    return aligned


def _align_optional_per_peak_labels(
    old_times: np.ndarray,
    old_values: np.ndarray | None,
    new_times: np.ndarray,
    *,
    tolerance_sec: float = 1e-6,
) -> np.ndarray | None:
    """Carry per-peak categorical labels through edits; new peaks get ""."""
    if old_values is None:
        return None
    aligned = np.full(len(new_times), "", dtype=object)
    old_values_arr = np.asarray(old_values, dtype=object).reshape(-1)
    source = _match_peak_indices(
        old_times, new_times, len(old_values_arr),
        tolerance_sec=tolerance_sec,
    )
    hit = source >= 0
    aligned[hit] = old_values_arr[source[hit]]
    return aligned
