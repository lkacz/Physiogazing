"""
DesktopAppState -- centralised reactive state for the NOVA desktop application.

All mutable application state lives here.  Widgets observe changes via
Qt signals and never mutate state directly except through the public API.
"""

from __future__ import annotations

import copy
import logging
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
from PySide6.QtCore import QObject, Signal

logger = logging.getLogger(__name__)

from nova_services.diagnostic_recorder import diag
from nova_research.config import QCConfig
from nova_research.tier1_config import Tier1Config, Tier1SettingsProvenance
from nova_services.signal_selection import resolve_preselected_signal_ids
from nova_services.signal_model import SessionSignals, SignalSeries
from nova_services.detection_profiles import (
    DEFAULT_PROFILE_NAME,
    DetectionProfile,
    create_default_profile,
    missing_profile_setting_keys,
    profiles_from_dict,
    profiles_to_dict,
)
from nova_desktop.constants import SESSION_CACHE_MAX_ENTRIES, PARSED_CACHE_MAX_ENTRIES, MAX_UNDO_STACK_SIZE
from nova_services.segments import (
    SegmentConfig,
    segment_store_to_json,
    segment_store_from_json,
    segment_defs_to_session_keyed_text,
    CURRENT_SENTINEL,
)
from nova_services.segment_processing_scope import SegmentProcessingConfig
from nova_services.segment_review import (
    SEGMENT_REVIEW_STATUSES,
    effective_segment_signal_status,
    normalise_segment_signal_reviews,
    segment_review_summary,
    serialise_segment_signal_reviews,
)
from nova_services.qc_review_policy import (
    is_retained_qc_check_name,
    split_retained_qc_flags,
)
from nova_services.user_exclusions import (
    normalise_recording_user_exclusion_regions,
    normalise_user_exclusion_region,
    serialise_recording_user_exclusion_regions,
)


# â"€â"€ stage constants â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

class DesktopStage:
    """Pipeline stage names."""

    UPLOAD = "UPLOAD"
    PREPROCESS = "PREPROCESS"
    QC = "QC"
    REVIEW = "REVIEW"
    EXPORT = "EXPORT"


ALLOWED_TRANSITIONS: Dict[str, List[str]] = {
    "UPLOAD": ["PREPROCESS"],
    "PREPROCESS": ["QC", "UPLOAD"],
    "QC": ["REVIEW", "PREPROCESS"],
    "REVIEW": ["EXPORT", "QC"],
    "EXPORT": ["REVIEW", "QC"],
}


class StudyStateLoadError(ValueError):
    """Raised when persisted study analysis state is invalid."""


class StudyStateSerializationError(ValueError):
    """Raised when runtime scientific state cannot be saved losslessly."""


_REVIEW_STATUSES = {"pending", "approved", "rejected"}


def _clone_qc_results(value: Dict[str, Any] | None) -> Dict[str, Any]:
    """Return an isolated copy of QC results, including beat-mask arrays.

    Uses structured copying (``array.copy()`` for numpy, ``dict()`` for
    containers) instead of blanket ``deepcopy`` to avoid the overhead of
    Python's generic copy protocol on large beat-mask arrays.
    """
    if not isinstance(value, dict) or not value:
        return {}
    cloned: Dict[str, Any] = {}
    for k, v in value.items():
        if k == "flags" and isinstance(v, dict):
            cloned[k] = dict(v)
        elif k == "beat_masks" and isinstance(v, dict):
            cloned[k] = {
                sig_id: (
                    arr.copy()
                    if isinstance(arr, np.ndarray)
                    else np.asarray(arr, dtype=bool)
                )
                for sig_id, arr in v.items()
            }
        elif k == "check_masks" and isinstance(v, dict):
            cloned[k] = {
                str(sig_id): {
                    str(check_name): (
                        arr.copy()
                        if isinstance(arr, np.ndarray)
                        else np.asarray(arr, dtype=bool)
                    )
                    for check_name, arr in dict(per_check).items()
                }
                for sig_id, per_check in v.items()
                if isinstance(per_check, dict)
            }
        elif isinstance(v, dict):
            cloned[k] = dict(v)
        elif isinstance(v, np.ndarray):
            cloned[k] = v.copy()
        elif isinstance(v, list):
            cloned[k] = list(v)
        else:
            cloned[k] = v
    return cloned


def _normalise_live_qc_results(
    value: Any,
    *,
    context: str,
) -> Dict[str, Any]:
    """Return live QC results constrained to the retained review contract.

    Study restore and cache load already filter persisted QC state.  This
    function applies the same rule to live assignments so obsolete or
    provenance-only checks cannot re-enter the user-facing review model.
    """

    def _warn(message: str, payload: Dict[str, Any]) -> None:
        logger.warning(message, *payload.pop("_args", ()))
        diag.event("qc.review_policy_ignored", payload, level="warn")

    if value is None:
        return {}
    if not isinstance(value, dict):
        _warn(
            "Ignored QC results payload during %s assignment because it is not a dict.",
            {
                "_args": (context,),
                "context": context,
                "kind": "qc_results",
                "ignored_type": type(value).__name__,
            },
        )
        return {}
    if not value:
        return {}

    structured = any(key in value for key in ("flags", "beat_masks", "check_masks"))
    restored: Dict[str, Any] = {}

    if structured:
        if isinstance(value.get("no_beat_status"), dict):
            restored["no_beat_status"] = dict(value["no_beat_status"])
        flags = value.get("flags")
        if isinstance(flags, dict):
            restored_flags, skipped_flags = split_retained_qc_flags(flags)
            if skipped_flags:
                _warn(
                    "Ignored non-review QC flag(s) during %s assignment: %s",
                    {
                        "_args": (context, ", ".join(skipped_flags[:8])),
                        "context": context,
                        "kind": "flags",
                        "ignored": skipped_flags[:32],
                    },
                )
            restored["flags"] = restored_flags
        elif "flags" in value:
            _warn(
                "Ignored QC flags payload during %s assignment because it is not a dict.",
                {
                    "_args": (context,),
                    "context": context,
                    "kind": "flags",
                    "ignored_type": type(flags).__name__,
                },
            )
            restored["flags"] = {}

        beat_masks = value.get("beat_masks")
        if isinstance(beat_masks, dict):
            restored["beat_masks"] = {
                str(sig_id): (
                    mask.copy()
                    if isinstance(mask, np.ndarray)
                    else np.asarray(mask, dtype=bool)
                )
                for sig_id, mask in beat_masks.items()
            }
        elif "beat_masks" in value:
            _warn(
                "Ignored QC beat_masks payload during %s assignment because it is not a dict.",
                {
                    "_args": (context,),
                    "context": context,
                    "kind": "beat_masks",
                    "ignored_type": type(beat_masks).__name__,
                },
            )
            restored["beat_masks"] = {}

        check_masks = value.get("check_masks")
        if isinstance(check_masks, dict):
            restored_checks: Dict[str, Dict[str, np.ndarray]] = {}
            skipped_checks: list[str] = []
            for sig_id, per_check in check_masks.items():
                if not isinstance(per_check, dict):
                    skipped_checks.append(f"{sig_id}:<invalid>")
                    continue
                sig_key = str(sig_id)
                for check_name, mask in per_check.items():
                    check_key = str(check_name)
                    if not is_retained_qc_check_name(check_key):
                        skipped_checks.append(f"{sig_key}:{check_key}")
                        continue
                    restored_checks.setdefault(sig_key, {})[check_key] = (
                        mask.copy()
                        if isinstance(mask, np.ndarray)
                        else np.asarray(mask, dtype=bool)
                    )
            if skipped_checks:
                _warn(
                    "Ignored non-review QC check mask(s) during %s assignment: %s",
                    {
                        "_args": (context, ", ".join(skipped_checks[:8])),
                        "context": context,
                        "kind": "check_masks",
                        "ignored": skipped_checks[:32],
                    },
                )
            restored["check_masks"] = restored_checks
        elif "check_masks" in value:
            _warn(
                "Ignored QC check_masks payload during %s assignment because it is not a dict.",
                {
                    "_args": (context,),
                    "context": context,
                    "kind": "check_masks",
                    "ignored_type": type(check_masks).__name__,
                },
            )
            restored["check_masks"] = {}

        return restored

    restored_flags, skipped_flags = split_retained_qc_flags(value)
    if skipped_flags:
        _warn(
            "Ignored legacy/non-review QC flag(s) during %s assignment: %s",
            {
                "_args": (context, ", ".join(skipped_flags[:8])),
                "context": context,
                "kind": "legacy_flags",
                "ignored": skipped_flags[:32],
            },
        )
    return {"flags": restored_flags}


def _live_qc_results_shape_error(value: Any) -> str | None:
    """Return an error when a live QC payload is not complete enough to use."""

    if value is None or (isinstance(value, dict) and not value):
        return None
    if not isinstance(value, dict):
        return f"QC results must be a dict, got {type(value).__name__}."
    required = {
        "flags": dict,
        "beat_masks": dict,
        "check_masks": dict,
    }
    for key, expected_type in required.items():
        if key not in value:
            return (
                f"QC results are missing '{key}'. Rerun QC so review and "
                "export use complete NB / PR / Rh evidence."
            )
        if not isinstance(value.get(key), expected_type):
            return (
                f"QC results field '{key}' must be a {expected_type.__name__}; "
                f"got {type(value.get(key)).__name__}."
            )
    return None


def _clone_burden_stats(value: Any) -> Dict[str, Dict[str, Any]]:
    """Return an isolated copy of per-signal burden statistics."""
    if not isinstance(value, dict) or not value:
        return {}
    cloned: Dict[str, Dict[str, Any]] = {}
    for signal_id, stats in value.items():
        if isinstance(stats, dict):
            cloned[str(signal_id)] = dict(stats)
    return cloned


def _restore_study_qc_results(
    value: Any,
    *,
    recording_id: str | None = None,
    warnings: List[str] | None = None,
) -> Dict[str, Any]:
    """Rehydrate QC results loaded from study JSON."""
    if not isinstance(value, dict) or not value:
        return {}

    if "flags" in value or "beat_masks" in value or "check_masks" in value:
        restored: Dict[str, Any] = {}
        if isinstance(value.get("no_beat_status"), dict):
            restored["no_beat_status"] = dict(value["no_beat_status"])
        flags = value.get("flags")
        if isinstance(flags, dict):
            restored_flags, skipped_flags = split_retained_qc_flags(flags)
            if skipped_flags and warnings is not None:
                scope = f" for recording {recording_id!r}" if recording_id else ""
                warnings.append(
                    "Saved QC flags"
                    f"{scope} included non-review flags that were ignored: "
                    + ", ".join(skipped_flags[:8])
                    + ("; ..." if len(skipped_flags) > 8 else "")
                )
            restored["flags"] = restored_flags

        beat_masks = value.get("beat_masks")
        if isinstance(beat_masks, dict):
            restored["beat_masks"] = {
                sig_id: np.array(mask, dtype=bool)
                for sig_id, mask in beat_masks.items()
            }
        elif "beat_masks" in value:
            restored["beat_masks"] = {}
        check_masks = value.get("check_masks")
        if isinstance(check_masks, dict):
            restored_checks: Dict[str, Dict[str, np.ndarray]] = {}
            skipped: list[str] = []
            for sig_id, per_check in check_masks.items():
                if not isinstance(per_check, dict):
                    continue
                sig_key = str(sig_id)
                for check_name, mask in dict(per_check).items():
                    check_key = str(check_name)
                    if not is_retained_qc_check_name(check_key):
                        skipped.append(f"{sig_key}:{check_key}")
                        continue
                    restored_checks.setdefault(sig_key, {})[check_key] = np.array(
                        mask,
                        dtype=bool,
                    )
            if skipped and warnings is not None:
                scope = f" for recording {recording_id!r}" if recording_id else ""
                warnings.append(
                    "Saved QC check_masks"
                    f"{scope} included non-review checks that were ignored: "
                    + ", ".join(skipped[:8])
                    + ("; ..." if len(skipped) > 8 else "")
                )
            restored["check_masks"] = restored_checks
        elif "check_masks" in value:
            restored["check_masks"] = {}
        return restored

    return copy.deepcopy(value)


def _sanitize_string_list(
    value: Any,
    *,
    field_name: str,
    none_allowed: bool = False,
) -> Tuple[Optional[List[str]], List[str]]:
    """Return a list of strings plus restore warnings."""
    if value is None:
        return (None if none_allowed else []), []
    if not isinstance(value, (list, tuple, set)):
        default_value = None if none_allowed else []
        return default_value, [
            f"Saved {field_name} has unsupported type {type(value).__name__}. "
            "That value was reset during restore."
        ]

    restored: List[str] = []
    warnings: List[str] = []
    for idx, item in enumerate(value):
        if isinstance(item, str):
            restored.append(item)
        else:
            warnings.append(
                f"Saved {field_name}[{idx}] has unsupported type "
                f"{type(item).__name__} and was skipped during restore."
            )
    return restored, warnings


def _sanitize_string_set(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Optional[Set[str]], List[str]]:
    """Return a set of strings plus restore warnings."""
    restored, warnings = _sanitize_string_list(
        value,
        field_name=field_name,
        none_allowed=True,
    )
    if restored is None:
        return None, warnings
    return set(restored), warnings


def _sanitize_review_status(
    value: Any,
    *,
    field_name: str,
) -> Tuple[str, Optional[str]]:
    """Return a valid review status or a pending fallback warning."""
    if isinstance(value, str) and value in _REVIEW_STATUSES:
        return value, None
    return (
        "pending",
        f"Saved {field_name} had invalid status {value!r}. It was reset to pending during restore.",
    )


def _sanitize_review_map(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Dict[str, str], List[str]]:
    """Return a flat review-status map plus restore warnings."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. Review state was reset during restore."
        ]

    restored: Dict[str, str] = {}
    warnings: List[str] = []
    for key, status in value.items():
        restored_status, warning = _sanitize_review_status(
            status,
            field_name=f"{field_name}[{key!r}]",
        )
        restored[str(key)] = restored_status
        if warning:
            warnings.append(warning)
    return restored, warnings


def _sanitize_nested_review_map(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """Return a nested recording->signal review map plus restore warnings."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. Per-session signal reviews were reset during restore."
        ]

    restored: Dict[str, Dict[str, str]] = {}
    warnings: List[str] = []
    for recording_id, signal_reviews in value.items():
        if not isinstance(signal_reviews, dict):
            warnings.append(
                f"Saved {field_name}[{recording_id!r}] is not an object and was skipped during restore."
            )
            continue
        recording_reviews: Dict[str, str] = {}
        for signal_name, status in signal_reviews.items():
            restored_status, warning = _sanitize_review_status(
                status,
                field_name=(
                    f"{field_name}[{recording_id!r}][{signal_name!r}]"
                ),
            )
            recording_reviews[str(signal_name)] = restored_status
            if warning:
                warnings.append(warning)
        restored[str(recording_id)] = recording_reviews
    return restored, warnings


def _sanitize_string_set_map(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Optional[Dict[str, Set[str]]], List[str]]:
    """Return a mapping of string keys to string sets plus restore warnings."""
    if value is None:
        return None, []
    if not isinstance(value, dict):
        return None, [
            f"Saved {field_name} is not an object. That selection was reset during restore."
        ]

    restored: Dict[str, Set[str]] = {}
    warnings: List[str] = []
    for key, raw_items in value.items():
        items, item_warnings = _sanitize_string_set(
            raw_items,
            field_name=f"{field_name}[{key!r}]",
        )
        warnings.extend(item_warnings)
        if items is None:
            continue
        restored[str(key)] = items
    return restored, warnings


def _sanitize_string_value_map(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Dict[str, str], List[str]]:
    """Return a mapping of string keys to string values plus restore warnings."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. That value was reset during restore."
        ]

    restored: Dict[str, str] = {}
    warnings: List[str] = []
    for key, item in value.items():
        if isinstance(item, str):
            restored[str(key)] = item
        else:
            warnings.append(
                f"Saved {field_name}[{key!r}] has unsupported type "
                f"{type(item).__name__} and was skipped during restore."
            )
    return restored, warnings


def _sanitize_export_dialog_options(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Dict[str, Any], List[str]]:
    """Return persisted export dialog UI choices plus restore warnings."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. Export dialog settings were reset during restore."
        ]

    restored: Dict[str, Any] = {}
    warnings: List[str] = []

    scope = value.get("scope")
    if isinstance(scope, str) and scope in {"session", "study"}:
        restored["scope"] = scope
    elif scope is not None:
        warnings.append(
            f"Saved {field_name}['scope'] is invalid and was skipped during restore."
        )

    formats = value.get("formats")
    if formats is not None:
        if isinstance(formats, (list, tuple, set)):
            raw_formats = [
                str(fmt).strip()
                for fmt in formats
                if str(fmt).strip()
            ]
            legacy_long = any(fmt.lower() == "long_csv" for fmt in raw_formats)
            restored["formats"] = [
                "csv" if fmt.lower() == "long_csv" else fmt
                for fmt in raw_formats
            ]
            if legacy_long and "row_format" not in value:
                restored["row_format"] = "long"
        else:
            warnings.append(
                f"Saved {field_name}['formats'] is not a list and was skipped during restore."
            )

    row_format = value.get("row_format")
    if isinstance(row_format, str):
        row_format_normalised = row_format.strip().lower()
        if row_format_normalised in {"wide", "long"}:
            restored["row_format"] = row_format_normalised
        elif row_format:
            warnings.append(
                f"Saved {field_name}['row_format'] is invalid and was skipped during restore."
            )
    elif row_format is not None:
        warnings.append(
            f"Saved {field_name}['row_format'] is not a string and was skipped during restore."
        )

    path = value.get("path")
    if isinstance(path, str):
        restored["path"] = path
    elif path is not None:
        warnings.append(
            f"Saved {field_name}['path'] is not a string and was skipped during restore."
        )

    precision = value.get("float_precision")
    if precision is not None:
        try:
            restored["float_precision"] = max(0, min(15, int(precision)))
        except (TypeError, ValueError):
            warnings.append(
                f"Saved {field_name}['float_precision'] is invalid and was skipped during restore."
            )

    long_org = value.get("long_row_organization")
    if isinstance(long_org, str):
        long_org_normalised = long_org.strip().lower()
        long_org_normalised = {
            "full_wide": "participant",
            "full-wide": "participant",
            "full wide": "participant",
            "wide": "participant",
            "participant_row": "participant",
            "participant row": "participant",
            "one_participant": "participant",
            "one participant": "participant",
            "one_session": "session",
            "one-session": "session",
            "one session": "session",
            "session_row": "session",
            "session row": "session",
            "one_segment": "segment",
            "one-segment": "segment",
            "one segment": "segment",
            "segment_row": "segment",
            "segment row": "segment",
        }.get(long_org_normalised, long_org_normalised)
        if long_org_normalised in {"participant", "session", "segment"}:
            restored["long_row_organization"] = long_org_normalised
        elif long_org:
            warnings.append(
                f"Saved {field_name}['long_row_organization'] is invalid and was skipped during restore."
            )
    elif long_org is not None:
        warnings.append(
            f"Saved {field_name}['long_row_organization'] is invalid and was skipped during restore."
        )

    for key in ("include_raw_features", "generate_comparison_pngs"):
        if key in value:
            restored[key] = bool(value.get(key))

    delimiter = value.get("delimiter")
    if isinstance(delimiter, str):
        restored["delimiter"] = delimiter
    elif delimiter is not None:
        warnings.append(
            f"Saved {field_name}['delimiter'] is not a string and was skipped during restore."
        )

    return restored, warnings


def _sanitize_nested_string_list_map(
    value: Any,
    *,
    field_name: str,
) -> Tuple[Dict[str, List[str]], List[str]]:
    """Return a nested recording->signal list map plus restore warnings."""
    if value is None:
        return {}, []
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. Per-recording signal inventory was reset during restore."
        ]

    restored: Dict[str, List[str]] = {}
    warnings: List[str] = []
    for recording_id, raw_signal_names in value.items():
        signal_names, signal_warnings = _sanitize_string_list(
            raw_signal_names,
            field_name=f"{field_name}[{recording_id!r}]",
        )
        warnings.extend(signal_warnings)
        restored[str(recording_id)] = signal_names or []
    return restored, warnings


# â"€â"€ application state â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

class DesktopAppState(QObject):
    """Centralised, observable application state.

    Every property mutation emits the corresponding signal so that UI
    components can react without polling.
    """

    # signals
    stage_changed = Signal(str)
    outlier_flags_changed = Signal()
    settings_changed = Signal()
    detection_profiles_changed = Signal()
    detection_finished = Signal()
    native_session_signals_changed = Signal()
    manual_history_changed = Signal()
    undo_stack_overflow = Signal(int)  # number of discarded entries
    metadata_changed = Signal()
    active_signal_changed = Signal(str)
    segment_defs_changed = Signal()
    segment_results_changed = Signal()
    qc_results_changed = Signal()
    recording_ephemeral_restored = Signal()
    burden_stats_changed = Signal()
    active_recording_changed = Signal(str)
    signal_review_changed = Signal(str, str)   # signal_name, new_status
    recording_review_changed = Signal(str, str)  # recording_id, new_status
    segment_signal_review_changed = Signal(str, str, str, str)  # recording_id, segment_id, signal_id, status
    user_exclusion_regions_changed = Signal(str)  # recording_id
    export_parameters_changed = Signal()       # study-wide export param selection
    study_signals_changed = Signal(list, list)  # (added, removed)
    study_dirty = Signal()                      # persistable state changed

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)

        self._lock = threading.RLock()

        # pipeline stage
        self._stage: str = DesktopStage.UPLOAD

        # free-form context bag (session identity, file paths, â€¦)
        self._context: Dict[str, Any] = {}

        # per-signal boolean outlier masks  {signal_name: np.ndarray}
        self._outlier_flags: Dict[str, np.ndarray] = {}

        # native signal model
        self._native_session_signals: Optional[SessionSignals] = None

        # burden / summary statistics  {signal_name: dict}
        self._burden_stats: Dict[str, Dict[str, Any]] = {}

        # metadata from CSV headers (raw header lines)
        self._metadata: List[str] = []

        # signal selection
        self._selected_signals: List[str] = []
        self._active_signal: str = ""

        # Detection profiles  {profile_name: DetectionProfile}
        self._detection_profiles: Dict[str, DetectionProfile] = {
            DEFAULT_PROFILE_NAME: create_default_profile(),
        }
        # Signal-to-profile mapping  {signal_id: profile_name}
        self._signal_profile_map: Dict[str, str] = {}
        # Signals auto-assigned to the Default profile instead of being
        # explicitly reviewed by the user.
        self._implicit_default_profile_signals: Set[str] = set()
        self._signal_settings_warning_keys: Set[Tuple[str, str]] = set()

        # undo / redo stacks for manual edits
        self._manual_edits_undo: List[Dict[str, Any]] = []
        self._manual_edits_redo: List[Dict[str, Any]] = []

        # segment definitions and computed results
        self._segment_defs: List[Any] = []
        self._segment_results: List[Any] = []
        self._segment_notes: Dict[str, str] = {}  # segment_id → note text
        self._per_recording_segment_notes: Dict[str, Dict[str, str]] = {}
        self._segment_signal_reviews: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
        self._user_exclusion_regions: Dict[str, List[Dict[str, Any]]] = {}

        # Segment source configuration (cross-device alignment)
        self._segment_source_config: Any = None  # SegmentSourceConfig | None

        # QC pipeline results:
        # {"flags": {name: bool}, "beat_masks": {signal: bool array},
        #  "check_masks": {signal: {retained_check: bool array}}}
        self._qc_results: Dict[str, Any] = {}
        self._qc_config: QCConfig = QCConfig()
        self._segment_config: SegmentConfig = SegmentConfig()
        self._segment_processing_config = SegmentProcessingConfig()

        # Review / approval tracking
        # Per-signal status for the current session: {signal_name: "pending"|"approved"|"rejected"}
        self._signal_review: Dict[str, str] = {}
        # Per-recording status across all recordings: {recording_id: "pending"|"approved"|"rejected"}
        self._recording_review: Dict[str, str] = {}
        # Currently active recording ID
        self._active_recording: str = ""

        # Study-wide export parameter selection (None = export all)
        self._export_parameters: Optional[Set[str]] = None

        # Per-signal export stat selection (None = export all stats for all signals)
        # Dict maps signal_name -> set of stat keys to include
        self._export_signal_parameters: Optional[Dict[str, Set[str]]] = None

        # Last accepted export dialog UI choices, including output base path.
        self._export_dialog_options: Dict[str, Any] = {}

        # Study-wide signal selection
        self._study_selected_signals: Optional[List[str]] = None

        # Union of ALL signals discovered across every session during preload
        self._all_study_signals: List[str] = []

        # Per-recording detection cache  {recording_id: {session_signals, outlier_flags, burden_stats}}
        # Uses OrderedDict for LRU eviction â€" most recently accessed entry is last.
        self._recording_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._recording_cache_max_entries: int = SESSION_CACHE_MAX_ENTRIES

        # Per-session raw parse cache  {session_key: (SessionSignals, metadata_lines)}
        # Uses OrderedDict for LRU eviction â€" most recently accessed entry is last.
        self._parsed_cache: OrderedDict[str, tuple] = OrderedDict()
        self._parsed_cache_max_entries: int = PARSED_CACHE_MAX_ENTRIES

        # Recordings that have had manual edits applied  {recording_id}
        self._recordings_with_manual_edits: Set[str] = set()

        # â"€â"€ Per-recording ephemeral state (stashed on recording switch) â"€â"€
        # {recording_id: list[edit_record]}
        self._per_recording_undo: Dict[str, List[Dict[str, Any]]] = {}
        self._per_recording_redo: Dict[str, List[Dict[str, Any]]] = {}
        # {recording_id: list[SegmentDef]}
        self._per_recording_segments: Dict[str, List[Any]] = {}
        # {recording_id: SegmentSourceConfig | None}
        self._per_recording_segment_source_config: Dict[str, Any] = {}
        # {recording_id: dict}  â€" QC pipeline results
        self._per_recording_qc: Dict[str, Dict[str, Any]] = {}
        self._per_recording_burden_stats: Dict[str, Dict[str, Any]] = {}
        # {recording_id: str}  â€" last active signal per recording
        self._per_recording_active_signal: Dict[str, str] = {}
        # {recording_id: {signal_name: ((xmin,xmax),(ymin,ymax))}}
        self._per_recording_view_ranges: Dict[str, Dict[str, tuple]] = {}
        self._per_recording_signal_inventory: Dict[str, List[str]] = {}
        # Import-path Tier 1 raw-signal inventory per recording. Keys are
        # recording IDs; values are the known raw signal IDs. An empty list
        # means the recording was loaded and confirmed to have no Tier 1 raw
        # channels. Missing key means the recording has not established that
        # truth yet.
        self._per_recording_tier1_signal_inventory: Dict[str, List[str]] = {}

        # Per-recording Tier 1 config overrides
        # {recording_id: Tier1Config.to_dict()} only populated for
        # recordings whose Tier 1 settings differ from the study default.
        self._per_recording_tier1_config: Dict[str, Dict[str, Any]] = {}
        # {recording_id: Tier1SettingsProvenance.to_dict()} provenance
        # snapshot taken when Tier 1 actually ran on each recording.
        self._tier1_settings_provenance: Dict[str, Dict[str, Any]] = {}

        # Per-recording, per-channel Tier 1 manual peak edits
        # {recording_id: {signal_id: Tier1EditsStore}}
        self._tier1_edits: Dict[str, Dict[str, Any]] = {}
        # Recordings that have any Tier 1 manual edits (separate from
        # _recordings_with_manual_edits which tracks Tier 2 edits).
        self._recordings_with_tier1_edits: Set[str] = set()

        # Dynamic ingest attributes (set by autonomy flow during ingest)
        self._ingest_scan_result: Any = None
        self._ingest_study_result: Any = None
        self._ingest_grouping_proposal: Any = None
        self._ingest_last_config_validation: Any = None
        self._ingest_folder_path: Optional[str] = None
        self._pending_export_params: Any = None
        self._last_export_result: Any = None
        # Phase 6: YOLO/memory dynamic attributes
        self._pending_bids_export_params: Any = None
        self._autonomy_memory_store: Any = None
        self._last_study_run_result: Any = None
        # Eval framework attributes
        self._eval_manifest: Any = None
        self._eval_output_dir: Any = None

    # â"€â"€ reset â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def reset(self) -> None:
        """Clear all state back to initial defaults.

        Call this before opening a new study to prevent stale data
        from a previous study bleeding into the new one.
        """
        with self._lock:
            self._stage = DesktopStage.UPLOAD
            self._context = {}
            self._outlier_flags = {}
            self._native_session_signals = None
            self._burden_stats = {}
            self._metadata = []
            self._selected_signals = []
            self._active_signal = ""
            self._detection_profiles = {
                DEFAULT_PROFILE_NAME: create_default_profile(),
            }
            self._signal_profile_map = {}
            self._implicit_default_profile_signals = set()
            self._signal_settings_warning_keys = set()
            self._manual_edits_undo = []
            self._manual_edits_redo = []
            self._segment_defs = []
            self._segment_results = []
            self._segment_notes = {}
            self._segment_source_config = None
            self._per_recording_segment_notes = {}
            self._segment_signal_reviews = {}
            self._user_exclusion_regions = {}
            self._qc_results = {}
            self._qc_config = QCConfig()
            self._segment_config = SegmentConfig()
            self._segment_processing_config = SegmentProcessingConfig()
            self._signal_review = {}
            self._recording_review = {}
            self._active_recording = ""
            self._export_parameters = None
            self._export_signal_parameters = None
            self._export_dialog_options = {}
            self._study_selected_signals = None
            self._all_study_signals = []
            self._recording_cache = OrderedDict()
            self._parsed_cache = OrderedDict()
            self._recordings_with_manual_edits = set()
            self._per_recording_undo = {}
            self._per_recording_redo = {}
            self._per_recording_segments = {}
            self._per_recording_segment_source_config = {}
            self._per_recording_qc = {}
            self._per_recording_burden_stats = {}
            self._per_recording_active_signal = {}
            self._per_recording_view_ranges = {}
            self._per_recording_signal_inventory = {}
            self._per_recording_tier1_signal_inventory = {}
            self._per_recording_tier1_config = {}
            self._tier1_settings_provenance = {}
            self._tier1_edits = {}
            self._recordings_with_tier1_edits = set()
            # Dynamic ingest attributes (set by autonomy flow during ingest)
            self._ingest_scan_result = None
            self._ingest_study_result = None
            self._ingest_grouping_proposal = None
            self._ingest_last_config_validation = None
            self._ingest_folder_path = None
            self._pending_export_params = None
            self._last_export_result = None
            # Phase 6: YOLO/memory dynamic attributes
            self._pending_bids_export_params = None
            self._autonomy_memory_store = None
            self._last_study_run_result = None
            # Eval framework attributes
            self._eval_manifest = None
            self._eval_output_dir = None
        self.settings_changed.emit()

    # â"€â"€ properties â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def stage(self) -> str:
        with self._lock:
            return self._stage

    @stage.setter
    def stage(self, value: str) -> None:
        with self._lock:
            if value == self._stage:
                return
            old_stage = self._stage
            self._stage = value
        diag.event("app.stage_changed", {
            "from_stage": old_stage,
            "to_stage": value,
        })
        self._emit_state_snapshot(value, old_stage)
        self.stage_changed.emit(value)
        self.study_dirty.emit()

    def _emit_state_snapshot(self, stage: str,
                             previous_stage: str) -> None:
        """Emit a diagnostic state snapshot at stage transitions."""
        try:
            session = self._native_session_signals
            signals_summary = {}
            if session and hasattr(session, "signals"):
                for sid, sig in session.signals.items():
                    signals_summary[sid] = {
                        "n_points": len(sig.y_original),
                        "has_y_cleaned": sig.y_cleaned is not None,
                        "has_outlier_flags": sig.outlier_flags is not None,
                    }

            snapshot = {
                "stage": stage,
                "previous_stage": previous_stage,
                "session_signals_present": session is not None,
                "n_signals": len(signals_summary),
                "signals": signals_summary,
                "outlier_flags_present": bool(self._outlier_flags),
                "qc_flags_present": bool(self._qc_results),
                "segments_defined": [
                    sd.name for sd in self._segment_defs
                ] if self._segment_defs else [],
                "segment_results_present": bool(self._segment_results),
                "undo_stack_depth": len(self._manual_edits_undo),
                "redo_stack_depth": len(self._manual_edits_redo),
            }
            diag.event("app.state_snapshot", snapshot, level="debug")
        except Exception:
            logger.debug("State snapshot failed during stage transition", exc_info=True)

    @property
    def context(self) -> Dict[str, Any]:
        with self._lock:
            return self._context

    @context.setter
    def context(self, value: Dict[str, Any]) -> None:
        with self._lock:
            self._context = value

    @property
    def outlier_flags(self) -> Dict[str, np.ndarray]:
        with self._lock:
            return {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self._outlier_flags.items()}

    @outlier_flags.setter
    def outlier_flags(self, value: Dict[str, np.ndarray]) -> None:
        with self._lock:
            self._outlier_flags = {
                k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in value.items()
            }
        self.outlier_flags_changed.emit()

    @property
    def native_session_signals(self) -> Optional[SessionSignals]:
        with self._lock:
            return self._native_session_signals

    @native_session_signals.setter
    def native_session_signals(self, value: Optional[SessionSignals]) -> None:
        with self._lock:
            self._native_session_signals = value
        self.native_session_signals_changed.emit()

    @property
    def burden_stats(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return _clone_burden_stats(self._burden_stats)

    @burden_stats.setter
    def burden_stats(self, value: Dict[str, Dict[str, Any]]) -> None:
        cloned = _clone_burden_stats(value)
        with self._lock:
            self._burden_stats = cloned
            if self._active_recording:
                if cloned:
                    self._per_recording_burden_stats[
                        self._active_recording
                    ] = _clone_burden_stats(cloned)
                else:
                    self._per_recording_burden_stats.pop(
                        self._active_recording,
                        None,
                    )
        self.burden_stats_changed.emit()

    @property
    def metadata(self) -> List[str]:
        with self._lock:
            return list(self._metadata)

    @metadata.setter
    def metadata(self, value: List[str]) -> None:
        with self._lock:
            self._metadata = list(value)
        self.metadata_changed.emit()

    @property
    def selected_signals(self) -> List[str]:
        with self._lock:
            return list(self._selected_signals)

    @selected_signals.setter
    def selected_signals(self, value: List[str]) -> None:
        with self._lock:
            self._selected_signals = list(value)

    @property
    def active_signal(self) -> str:
        with self._lock:
            return self._active_signal

    @active_signal.setter
    def active_signal(self, value: str) -> None:
        with self._lock:
            if value == self._active_signal:
                return
            self._active_signal = value
        self.active_signal_changed.emit(value)
        # Navigation state — no study_dirty (persisted on close/save)

    def resolve_settings_for_signals(
        self, signal_names: List[str], strict: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Build ``{signal_name: settings_dict}`` for the given signals.

        Each signal's settings are resolved through its assigned profile.
        When ``strict`` is ``True``, unresolved mappings are rejected
        instead of being auto-assigned to ``Default``.
        """
        with self._lock:
            result: Dict[str, Dict[str, Any]] = {}
            for sig in signal_names:
                result[sig] = self._get_signal_settings_unlocked(sig, strict=strict)
            return result

    @property
    def manual_edits_undo(self) -> List[Dict[str, Any]]:
        with self._lock:
            val = self._manual_edits_undo
            return list(val) if isinstance(val, list) else val

    @property
    def manual_edits_redo(self) -> List[Dict[str, Any]]:
        with self._lock:
            val = self._manual_edits_redo
            return list(val) if isinstance(val, list) else val

    @property
    def segment_defs(self) -> List[Any]:
        with self._lock:
            return list(self._segment_defs)

    @segment_defs.setter
    def segment_defs(self, value: List[Any]) -> None:
        with self._lock:
            self._segment_defs = list(value)
        self.segment_defs_changed.emit()
        self.study_dirty.emit()

    # ── segment source configuration ─────────────────────────────

    @property
    def segment_source_config(self) -> Any:
        """The current segment source configuration, or None."""
        with self._lock:
            return self._segment_source_config

    @segment_source_config.setter
    def segment_source_config(self, value: Any) -> None:
        with self._lock:
            self._set_active_segment_source_unlocked(value)
        self.segment_defs_changed.emit()
        self.study_dirty.emit()

    def _set_active_segment_source_unlocked(self, config: Any) -> None:
        """Keep the live clock and the per-recording export lookup in sync."""
        self._segment_source_config = config
        key = self._active_recording or CURRENT_SENTINEL
        if config is None:
            self._per_recording_segment_source_config.pop(key, None)
        else:
            self._per_recording_segment_source_config[key] = config

    def set_resolved_segment_source(self, config: Any, segments: list[Any]) -> None:
        """Publish the resolved windows and their source in one state change."""
        with self._lock:
            self._set_active_segment_source_unlocked(config)
            self._segment_defs = list(segments)
            key = self._active_recording or CURRENT_SENTINEL
            self._per_recording_segments[key] = list(segments)
        self.segment_defs_changed.emit()
        self.study_dirty.emit()

    # ── segment notes ──────────────────────────────────────────────

    MAX_NOTE_LENGTH = 10_000

    @property
    def segment_notes(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._segment_notes)

    def set_segment_note(self, segment_id: str, note: str) -> None:
        """Set or clear a note for a segment. Empty string removes."""
        if not segment_id:
            return
        note = str(note or "")
        if len(note) > self.MAX_NOTE_LENGTH:
            logger.warning(
                "Segment note truncated from %d to %d chars for segment %s",
                len(note), self.MAX_NOTE_LENGTH, segment_id,
            )
            note = note[: self.MAX_NOTE_LENGTH]
        with self._lock:
            # No-op if the value hasn't changed
            existing = self._segment_notes.get(segment_id, "")
            if note == existing:
                return
            if note:
                self._segment_notes[segment_id] = note
            else:
                self._segment_notes.pop(segment_id, None)
        self.study_dirty.emit()

    def prune_orphaned_segment_notes(self) -> None:
        """Remove notes for segment IDs that no longer exist in defs."""
        with self._lock:
            segment_defs = list(self._segment_defs)
            valid_ids = set()
            for seg in segment_defs:
                seg_id = getattr(seg, "id", None) or (
                    seg.get("id") if isinstance(seg, dict) else None
                )
                if seg_id:
                    valid_ids.add(seg_id)
            orphaned = [sid for sid in self._segment_notes if sid not in valid_ids]
            for sid in orphaned:
                del self._segment_notes[sid]
        if orphaned:
            self.study_dirty.emit()

    def _collect_all_segment_notes(self) -> Dict[str, str]:
        """Merge per-recording stashed notes with current session notes.

        Uses ``recording_id|segment_id`` composite keys to avoid data
        loss when two recordings share identical segment definitions
        (same name, start, stop → same segment_id hash).
        """
        active_rid = getattr(self, "_active_recording", "") or "__current__"
        merged: Dict[str, str] = {}
        # Stashed recordings — skip the active one (its stash may be stale;
        # _segment_notes is the live source of truth for the active recording).
        for rid, notes_map in getattr(self, "_per_recording_segment_notes", {}).items():
            if rid == active_rid:
                continue
            for sid, note in notes_map.items():
                merged[f"{rid}|{sid}"] = note
        # Current recording's notes are authoritative
        for sid, note in getattr(self, "_segment_notes", {}).items():
            merged[f"{active_rid}|{sid}"] = note
        return merged

    # -- segment-scoped signal review ---------------------------------

    @property
    def segment_signal_reviews(self) -> Dict[str, Dict[str, Dict[str, Dict[str, Any]]]]:
        """Recording -> segment -> signal review overrides."""
        with self._lock:
            return copy.deepcopy(self._segment_signal_reviews)

    def get_segment_signal_reviews_for_recording(
        self,
        recording_id: str | None = None,
    ) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """Return segment-scoped reviews for one recording."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL)
        with self._lock:
            return copy.deepcopy(self._segment_signal_reviews.get(rid, {}))

    def set_segment_signal_review(
        self,
        recording_id: str,
        segment_id: str,
        signal_id: str,
        status: str,
        *,
        reason: str = "",
        inherited_from_signal: bool | None = None,
    ) -> None:
        """Set one segment-scoped signal review override."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL).strip()
        sid = str(segment_id or "").strip()
        sig = str(signal_id or "").strip()
        st = str(status or "").strip()
        if not rid or not sid or not sig:
            return
        if st not in SEGMENT_REVIEW_STATUSES:
            raise ValueError(
                f"Invalid segment signal review status {status!r}; "
                f"expected one of {sorted(SEGMENT_REVIEW_STATUSES)}"
            )
        review: Dict[str, Any] = {"status": st}
        reason_text = str(reason or "").strip()
        if reason_text:
            review["reason"] = reason_text
        if inherited_from_signal is not None:
            review["inherited_from_signal"] = bool(inherited_from_signal)
        with self._lock:
            rec_reviews = self._segment_signal_reviews.setdefault(rid, {})
            seg_reviews = rec_reviews.setdefault(sid, {})
            if seg_reviews.get(sig) == review:
                return
            seg_reviews[sig] = review
        self.segment_signal_review_changed.emit(rid, sid, sig, st)
        self.study_dirty.emit()

    def clear_segment_signal_review(
        self,
        recording_id: str,
        segment_id: str,
        signal_id: str,
    ) -> None:
        """Remove one segment-scoped review override."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL).strip()
        sid = str(segment_id or "").strip()
        sig = str(signal_id or "").strip()
        if not rid or not sid or not sig:
            return
        changed = False
        with self._lock:
            rec_reviews = self._segment_signal_reviews.get(rid)
            seg_reviews = rec_reviews.get(sid) if isinstance(rec_reviews, dict) else None
            if isinstance(seg_reviews, dict) and sig in seg_reviews:
                seg_reviews.pop(sig, None)
                changed = True
                if not seg_reviews:
                    rec_reviews.pop(sid, None)
                if not rec_reviews:
                    self._segment_signal_reviews.pop(rid, None)
        if changed:
            self.segment_signal_review_changed.emit(rid, sid, sig, "pending")
            self.study_dirty.emit()

    def effective_segment_signal_review_status(
        self,
        recording_id: str,
        segment_id: str,
        signal_id: str,
    ) -> str:
        """Return segment override status, falling back to signal review."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL)
        with self._lock:
            rec_reviews = copy.deepcopy(self._segment_signal_reviews.get(rid, {}))
            signal_review = dict(self._signal_review)
        return effective_segment_signal_status(
            rec_reviews,
            str(segment_id or ""),
            str(signal_id or ""),
            signal_review=signal_review,
        )

    def segment_signal_review_summary(
        self,
        recording_id: str | None = None,
    ) -> Dict[str, Any]:
        """Return compact segment-scoped review counts for one recording."""
        return segment_review_summary(
            self.get_segment_signal_reviews_for_recording(recording_id)
        )

    def prune_orphaned_segment_signal_reviews(self) -> None:
        """Drop scoped review entries for deleted segments or missing signals."""
        with self._lock:
            if not self._segment_signal_reviews:
                return
            valid_by_recording: Dict[str, Set[str]] = {}
            for rid, segs in self._per_recording_segments.items():
                valid_ids: Set[str] = set()
                for seg in segs:
                    seg_id = (
                        getattr(seg, "id", None)
                        or (seg.get("id") if isinstance(seg, dict) else None)
                    )
                    if seg_id:
                        valid_ids.add(str(seg_id))
                valid_by_recording[str(rid)] = valid_ids
            active = self._active_recording or CURRENT_SENTINEL
            if active not in valid_by_recording and self._segment_defs:
                valid_by_recording[active] = {
                    str(getattr(seg, "id", "") or "")
                    for seg in self._segment_defs
                    if getattr(seg, "id", "")
                }

            inventories = getattr(self, "_per_recording_signal_inventory", {})
            changed = False
            for rid in list(self._segment_signal_reviews.keys()):
                valid_segments = valid_by_recording.get(rid)
                rec_reviews = self._segment_signal_reviews.get(rid, {})
                if valid_segments is not None:
                    for sid in list(rec_reviews.keys()):
                        if sid not in valid_segments:
                            rec_reviews.pop(sid, None)
                            changed = True
                valid_signals = set(inventories.get(rid, []))
                if valid_signals:
                    for sid, seg_reviews in list(rec_reviews.items()):
                        for sig in list(seg_reviews.keys()):
                            if sig not in valid_signals:
                                seg_reviews.pop(sig, None)
                                changed = True
                        if not seg_reviews:
                            rec_reviews.pop(sid, None)
                            changed = True
                if not rec_reviews:
                    self._segment_signal_reviews.pop(rid, None)
                    changed = True
        if changed:
            self.study_dirty.emit()

    # â"€â"€ structured segment store (spec Section 7) â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    # -- user-defined analysis exclusion regions ----------------------

    @property
    def user_exclusion_regions(self) -> Dict[str, List[Dict[str, Any]]]:
        """Recording -> user-defined analysis exclusion regions."""
        with self._lock:
            return copy.deepcopy(self._user_exclusion_regions)

    def get_user_exclusion_regions_for_recording(
        self,
        recording_id: str | None = None,
    ) -> List[Dict[str, Any]]:
        """Return user exclusion regions for one recording."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL)
        with self._lock:
            return copy.deepcopy(self._user_exclusion_regions.get(rid, []))

    def set_user_exclusion_regions_for_recording(
        self,
        recording_id: str,
        regions: List[Any] | None,
    ) -> None:
        """Replace all user exclusion regions for one recording."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL).strip()
        if not rid:
            return
        normalised = [
            normalise_user_exclusion_region(region).to_dict()
            for region in (regions or [])
        ]
        with self._lock:
            old = self._user_exclusion_regions.get(rid, [])
            if old == normalised:
                return
            if normalised:
                self._user_exclusion_regions[rid] = normalised
            else:
                self._user_exclusion_regions.pop(rid, None)
            stale = self._context.setdefault("stale_segment_recordings", [])
            if rid not in stale:
                stale.append(rid)
        self.user_exclusion_regions_changed.emit(rid)
        self.study_dirty.emit()

    def add_user_exclusion_region(
        self,
        recording_id: str,
        start_sec: float,
        stop_sec: float,
        *,
        reason: str = "",
        source: str = "manual",
        region_id: str = "",
        signal_id: str | None = None,
    ) -> Dict[str, Any]:
        """Append one user exclusion region and return its persisted payload."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL).strip()
        if not rid:
            raise ValueError("recording_id is required")
        region = normalise_user_exclusion_region({
            "id": region_id,
            "signal_id": signal_id,
            "start_sec": start_sec,
            "stop_sec": stop_sec,
            "reason": reason,
            "source": source,
        }).to_dict()
        with self._lock:
            regions = list(self._user_exclusion_regions.get(rid, []))
            regions.append(region)
        self.set_user_exclusion_regions_for_recording(rid, regions)
        return copy.deepcopy(region)

    def remove_user_exclusion_region(
        self,
        recording_id: str,
        region_id: str,
    ) -> bool:
        """Remove a user exclusion region by id."""
        rid = str(recording_id or self._active_recording or CURRENT_SENTINEL).strip()
        target = str(region_id or "").strip()
        if not rid or not target:
            return False
        with self._lock:
            regions = list(self._user_exclusion_regions.get(rid, []))
        kept = [region for region in regions if str(region.get("id", "")) != target]
        if len(kept) == len(regions):
            return False
        self.set_user_exclusion_regions_for_recording(rid, kept)
        return True

    @property
    def segment_store(self) -> Dict[str, List[Any]]:
        """Session-keyed segment store: ``Map<session_key, List<SegmentDef>>``.

        The active recording's entry is overlaid from the live
        ``segment_defs``, which are only stashed into the store on a recording
        switch — export preflight validates this map, so without the overlay it
        would check the previous definitions rather than the current ones.
        """
        with self._lock:
            store = {
                sk: list(segs)
                for sk, segs in self._per_recording_segments.items()
            }
            if self._active_recording:
                store[self._active_recording] = list(self._segment_defs)
            return store

    def _set_segment_store(
        self,
        defs_by_session: Dict[str, List[Any]],
        *,
        sync_current: bool = True,
        source_config: Any = None,
    ) -> None:
        """Atomic update: store + sync current defs + emit signals + persist.

        Parameters
        ----------
        defs_by_session : dict[str, list[SegmentDef]]
            The new session-keyed segment store.
        sync_current : bool
            If True, also update ``_segment_defs`` from the active session
            (or ``__current__`` if no study recording is loaded).
        source_config : optional
            Publish the source together with imported windows when provided.
        """
        with self._lock:
            if source_config is not None:
                self._set_active_segment_source_unlocked(source_config)
            self._per_recording_segments = {
                sk: list(segs) for sk, segs in defs_by_session.items()
            }
            if sync_current:
                active = self._active_recording or CURRENT_SENTINEL
                self._segment_defs = list(
                    self._per_recording_segments.get(active, [])
                )
        self.segment_defs_changed.emit()
        self.study_dirty.emit()

    def _sync_segment_store_from_text(self, text: str) -> None:
        """Parse segment text and update the structured store.

        Called when the user edits segment text in the UI.  Parses the
        text into ``SegmentDef`` objects and replaces the store entries
        for the affected sessions.
        """
        from nova_research.segmenting.parsing import parse_segment_text
        from nova_services.segments import SegmentDef

        rows = parse_segment_text(text)
        new_store: Dict[str, List[Any]] = {}
        for row in rows:
            session_key = row.get("source_id") or (
                self._active_recording or CURRENT_SENTINEL
            )
            seg = SegmentDef.create(
                name=row["name"],
                start_sec=row["start_sec"],
                stop_sec=row["stop_sec"],
                source="manual",
            )
            new_store.setdefault(session_key, []).append(seg)

        # Merge: keep sessions not mentioned in text, replace those that are
        merged = dict(self._per_recording_segments)
        # Clear sessions that the text covers
        active = self._active_recording or CURRENT_SENTINEL
        merged[active] = new_store.get(active, [])
        # Add any sessions explicitly mentioned in the text
        for sk, segs in new_store.items():
            if sk != active:
                merged[sk] = segs

        self._set_segment_store(merged)

    def _sync_segment_text_from_store(self) -> str:
        """Render the structured store as semicolon-delimited text.

        Called when the store is updated programmatically (e.g. JSON
        import, marker import) to refresh the UI text widget.
        """
        return segment_defs_to_session_keyed_text(self._per_recording_segments)

    @property
    def segment_results(self) -> List[Any]:
        with self._lock:
            return list(self._segment_results)

    @segment_results.setter
    def segment_results(self, value: List[Any]) -> None:
        self.set_segment_results(value)

    def set_segment_results(
        self,
        value: List[Any],
        *,
        emit_changed: bool = True,
    ) -> None:
        """Replace segment results and optionally defer notifications."""

        with self._lock:
            self._segment_results = list(value)
        if emit_changed:
            self.segment_results_changed.emit()

    @property
    def has_qc_results(self) -> bool:
        """Check availability without copying the per-sample QC masks."""
        with self._lock:
            return bool(self._qc_results)

    def qc_masks_for_signal(self, signal_id: str) -> tuple[np.ndarray | None, dict]:
        """Return just the selected signal's QC evidence for interactive review."""
        with self._lock:
            mask = self._qc_results.get("beat_masks", {}).get(signal_id)
            checks = self._qc_results.get("check_masks", {}).get(signal_id, {})
            return (None if mask is None else mask.copy(),
                    {name: values.copy() for name, values in checks.items()})

    @property
    def qc_results(self) -> Dict[str, Any]:
        with self._lock:
            if isinstance(self._qc_results, dict):
                return _clone_qc_results(self._qc_results)
            return self._qc_results

    @qc_results.setter
    def qc_results(self, value: Dict[str, Any]) -> None:
        self.set_qc_results(value)

    def set_qc_results(
        self,
        value: Dict[str, Any],
        *,
        emit_changed: bool = True,
    ) -> None:
        """Replace QC results and optionally defer change notifications."""

        shape_error = _live_qc_results_shape_error(value)
        if shape_error:
            logger.warning(
                "Rejected active recording QC assignment: %s",
                shape_error,
            )
            diag.event("qc.results_rejected", {
                "context": "active recording QC",
                "error": shape_error,
            }, level="warn")
            cloned = {}
        else:
            cloned = _normalise_live_qc_results(value, context="active recording QC")
        with self._lock:
            self._qc_results = cloned
            if self._active_recording:
                self._per_recording_qc[self._active_recording] = _clone_qc_results(
                    cloned
                )
        if emit_changed:
            self.qc_results_changed.emit()
            self.study_dirty.emit()

    @property
    def qc_config(self) -> QCConfig:
        """Explicit QC configuration used for desktop analysis runs."""
        with self._lock:
            return copy.deepcopy(self._qc_config)

    @qc_config.setter
    def qc_config(self, value: QCConfig) -> None:
        if not isinstance(value, QCConfig):
            raise TypeError("qc_config must be a QCConfig instance")
        with self._lock:
            old_hash = self._qc_config.compute_hash()
            self._qc_config = copy.deepcopy(value)
            changed = value.compute_hash() != old_hash
            if changed:
                self._invalidate_segment_config_results(qc_changed=True)
        if changed:
            self.qc_results_changed.emit()
            self.segment_results_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    @property
    def segment_config(self) -> SegmentConfig:
        """Explicit segment-analysis configuration used for desktop runs."""
        with self._lock:
            return self._segment_config

    @segment_config.setter
    def segment_config(self, value: SegmentConfig) -> None:
        if not isinstance(value, SegmentConfig):
            raise TypeError("segment_config must be a SegmentConfig instance")
        with self._lock:
            changed = value.compute_hash() != self._segment_config.compute_hash()
            self._segment_config = value
            if changed:
                self._invalidate_segment_config_results()
        if changed:
            self.segment_results_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    @property
    def segment_processing_config(self) -> SegmentProcessingConfig:
        """Validated recording-vs-segment-local processing policy."""
        with self._lock:
            return self._segment_processing_config

    @segment_processing_config.setter
    def segment_processing_config(self, value: SegmentProcessingConfig) -> None:
        if not isinstance(value, SegmentProcessingConfig):
            raise TypeError(
                "segment_processing_config must be a "
                "SegmentProcessingConfig instance"
            )
        with self._lock:
            changed = (
                value.compute_hash()
                != self._segment_processing_config.compute_hash()
            )
            self._segment_processing_config = value
            if changed:
                self._invalidate_segment_config_results()
        if changed:
            self.segment_results_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def _invalidate_segment_config_results(self, *, qc_changed: bool = False) -> None:
        """Invalidate dependent results for a study-wide policy change under the state lock."""
        self._segment_results = []
        recordings = {
            *self._per_recording_segments, *self._per_recording_signal_inventory,
            *self._per_recording_qc, *self._recording_cache,
        }
        recordings.discard(CURRENT_SENTINEL)
        if self._active_recording:
            recordings.add(self._active_recording)
        stale = set(self._context.get("stale_segment_recordings", []))
        self._context["stale_segment_recordings"] = sorted(stale | recordings)
        if qc_changed:
            self._qc_results = {}
            self._per_recording_qc.clear()
            for entry in self._recording_cache.values():
                entry.pop("qc_results", None)
            stale_qc = set(self._context.get("stale_qc_recordings", []))
            self._context["stale_qc_recordings"] = sorted(stale_qc | recordings)

    # â"€â"€ export parameters â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def export_parameters(self) -> Optional[Set[str]]:
        """Study-wide set of parameter keys to include in exports.

        ``None`` means "export everything" (the default).
        """
        with self._lock:
            val = self._export_parameters
            return set(val) if val is not None else None

    @export_parameters.setter
    def export_parameters(self, value: Optional[Set[str]]) -> None:
        with self._lock:
            self._export_parameters = value
        self.export_parameters_changed.emit()
        self.study_dirty.emit()

    @property
    def export_signal_parameters(self) -> Optional[Dict[str, Set[str]]]:
        """Per-signal stat parameter selection.

        Dict mapping signal_name -> set of stat keys to include.
        ``None`` means "export all stats for all signals" (the default).
        """
        with self._lock:
            val = self._export_signal_parameters
            return dict(val) if val is not None else None

    @export_signal_parameters.setter
    def export_signal_parameters(self, value: Optional[Dict[str, Set[str]]]) -> None:
        with self._lock:
            self._export_signal_parameters = value
        self.export_parameters_changed.emit()
        self.study_dirty.emit()

    @property
    def export_dialog_options(self) -> Dict[str, Any]:
        """Last accepted export dialog UI choices."""
        with self._lock:
            return dict(self._export_dialog_options)

    @export_dialog_options.setter
    def export_dialog_options(self, value: Optional[Dict[str, Any]]) -> None:
        options, _warnings = _sanitize_export_dialog_options(
            value,
            field_name="export_dialog_options",
        )
        with self._lock:
            self._export_dialog_options = options
        self.study_dirty.emit()

    # â"€â"€ study-wide signal selection â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def study_selected_signals(self) -> Optional[List[str]]:
        """Study-wide signal selection.

        ``None`` means no study-level selection has been established yet.
        """
        with self._lock:
            val = self._study_selected_signals
            return list(val) if val is not None else None

    @study_selected_signals.setter
    def study_selected_signals(self, value: Optional[List[str]]) -> None:
        with self._lock:
            self._study_selected_signals = value
        self.study_dirty.emit()

    @property
    def all_study_signals(self) -> List[str]:
        """Union of every signal name discovered across the study."""
        with self._lock:
            return list(self._all_study_signals)

    @all_study_signals.setter
    def all_study_signals(self, value: List[str]) -> None:
        with self._lock:
            self._all_study_signals = list(value)
        self.ensure_signals_mapped(value)
        self.study_dirty.emit()

    def _normalise_signal_name_list(self, signal_names: List[str]) -> List[str]:
        """Return de-duplicated non-empty signal names preserving order."""
        restored: List[str] = []
        seen: Set[str] = set()
        for item in signal_names or []:
            name = str(item or "").strip()
            if not name or name in seen:
                continue
            restored.append(name)
            seen.add(name)
        return restored

    def _sync_study_signal_state_from_inventory(
        self,
    ) -> Tuple[List[str], List[str], bool, bool, bool]:
        """Rebuild study-wide signal state from per-recording inventories."""
        previous_all = list(getattr(self, "_all_study_signals", []))
        self._all_study_signals = list(previous_all)
        previous_set = set(previous_all)
        valid_signals: Set[str] = set()
        inventory = getattr(self, "_per_recording_signal_inventory", {})
        for names in inventory.values():
            valid_signals.update(self._normalise_signal_name_list(names))

        rebuilt = [name for name in previous_all if name in valid_signals]
        seen = set(rebuilt)
        rebuilt.extend(sorted(valid_signals - seen))
        removed = [name for name in previous_all if name not in valid_signals]
        added = [name for name in rebuilt if name not in previous_set]
        self._all_study_signals = rebuilt

        selection_changed = False
        study_selected_signals = getattr(self, "_study_selected_signals", None)
        self._study_selected_signals = study_selected_signals
        if study_selected_signals is not None:
            resolved_selection = resolve_preselected_signal_ids(
                rebuilt,
                study_selected_signals,
            )
            filtered_selection = [
                name for name in rebuilt
                if name in resolved_selection
            ]
            if filtered_selection != study_selected_signals:
                self._study_selected_signals = filtered_selection
                selection_changed = True

        export_changed = False
        export_signal_parameters = getattr(
            self, "_export_signal_parameters", None,
        )
        self._export_signal_parameters = export_signal_parameters
        if export_signal_parameters is not None:
            filtered_export = {
                str(name): set(params)
                for name, params in export_signal_parameters.items()
                if str(name) in valid_signals
            }
            if filtered_export != export_signal_parameters:
                self._export_signal_parameters = filtered_export
                export_changed = True

        mapping_changed = False
        signal_profile_map = getattr(self, "_signal_profile_map", {})
        implicit_defaults = getattr(
            self, "_implicit_default_profile_signals", set(),
        )
        self._signal_profile_map = signal_profile_map
        self._implicit_default_profile_signals = implicit_defaults
        for name in removed:
            if name in signal_profile_map:
                signal_profile_map.pop(name, None)
                mapping_changed = True
            if name in implicit_defaults:
                implicit_defaults.discard(name)
                mapping_changed = True
        if mapping_changed:
            self._clear_signal_settings_warning_cache()

        return added, removed, selection_changed, export_changed, mapping_changed

    def set_recording_signal_inventory(
        self,
        recording_id: str,
        signal_names: List[str],
    ) -> None:
        """Store the known ``session.signals`` inventory for one recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return

        normalized = self._normalise_signal_name_list(signal_names)
        inventory = getattr(self, "_per_recording_signal_inventory", None)
        if inventory is None:
            inventory = {}
            self._per_recording_signal_inventory = inventory
        had_any_inventory = bool(inventory)
        selection_was_none = getattr(self, "_study_selected_signals", None) is None

        if normalized:
            inventory[recording_id] = normalized
        else:
            inventory.pop(recording_id, None)

        added, removed, selection_changed, export_changed, mapping_changed = (
            self._sync_study_signal_state_from_inventory()
        )

        initialised_selection = False
        if selection_was_none and not had_any_inventory and normalized:
            self._study_selected_signals = list(normalized)
            initialised_selection = True

        if mapping_changed:
            self.detection_profiles_changed.emit()
            self.settings_changed.emit()
        if export_changed:
            self.export_parameters_changed.emit()
        if (added or removed) and not initialised_selection:
            self.study_signals_changed.emit(added, removed)
        if (
            added
            or removed
            or selection_changed
            or export_changed
            or mapping_changed
            or initialised_selection
        ):
            self.study_dirty.emit()

    def prune_recording_signals(
        self,
        recording_id: str,
        signal_names: List[str],
    ) -> None:
        """Remove specific signals from one recording's known inventory."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return
        current = list(
            getattr(self, "_per_recording_signal_inventory", {}).get(
                recording_id, [],
            ),
        )
        if not current:
            return
        removed_signals = set(self._normalise_signal_name_list(signal_names))
        if not removed_signals:
            return
        remaining = [name for name in current if name not in removed_signals]
        self.set_recording_signal_inventory(recording_id, remaining)

    def clear_recording_signal_inventory(self, recording_id: str) -> None:
        """Forget the known signal inventory for one recording."""
        self.set_recording_signal_inventory(recording_id, [])

    def get_recording_signal_inventory(self, recording_id: str) -> List[str]:
        """Return the stored study signal inventory for one recording."""
        return list(
            getattr(self, "_per_recording_signal_inventory", {}).get(
                recording_id, [],
            ),
        )

    def set_recording_tier1_signal_inventory(
        self,
        recording_id: str,
        raw_signal_ids: List[str],
    ) -> None:
        """Persist the known Tier 1 raw-signal inventory for one recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return

        normalized = self._normalise_signal_name_list(raw_signal_ids)
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", None)
        if inventory is None or not isinstance(inventory, dict):
            inventory = {}
            self._per_recording_tier1_signal_inventory = inventory

        previous_known = recording_id in inventory
        previous = self._normalise_signal_name_list(inventory.get(recording_id, []))
        inventory_changed = (not previous_known) or previous != normalized
        if inventory_changed:
            inventory[recording_id] = normalized

        current_signal_ids = set(normalized)
        pruned_override_signal_ids = (
            self._prune_recording_tier1_override_signals_to_inventory(
                recording_id,
                current_signal_ids,
            )
        )
        pruned_edit_signal_ids = (
            self._prune_recording_tier1_edits_to_inventory(
                recording_id,
                current_signal_ids,
            )
        )

        provenance_cleared = False
        if inventory_changed or pruned_override_signal_ids:
            if self._tier1_settings_provenance.pop(recording_id, None) is not None:
                provenance_cleared = True
                if inventory_changed:
                    logger.warning(
                        "Tier1 provenance for recording '%s' cleared because "
                        "current Tier1 raw-signal inventory changed from %s to %s.",
                        recording_id,
                        previous if previous_known else "<unknown>",
                        normalized,
                    )
                else:
                    logger.warning(
                        "Tier1 provenance for recording '%s' cleared because "
                        "stale per-signal Tier1 overrides were pruned to the "
                        "current raw-signal inventory: %s.",
                        recording_id,
                        ", ".join(pruned_override_signal_ids[:5]),
                    )

        if not (
            inventory_changed
            or pruned_override_signal_ids
            or pruned_edit_signal_ids
            or provenance_cleared
        ):
            return

        if pruned_override_signal_ids:
            self.settings_changed.emit()
        self.study_dirty.emit()

    def clear_recording_tier1_signal_inventory(self, recording_id: str) -> None:
        """Forget the known Tier 1 raw-signal inventory for one recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", None)
        if not isinstance(inventory, dict):
            return
        if inventory.pop(recording_id, None) is not None:
            self.study_dirty.emit()

    def get_recording_tier1_signal_inventory(self, recording_id: str) -> List[str]:
        """Return the stored Tier 1 raw-signal inventory for one recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return []
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", {})
        if not isinstance(inventory, dict):
            return []
        return list(inventory.get(recording_id, []))

    def has_recording_tier1_signal_inventory(self, recording_id: str) -> bool:
        """Return whether Tier 1 raw-signal inventory truth exists for a recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return False
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", {})
        return isinstance(inventory, dict) and recording_id in inventory

    def get_all_recording_tier1_signal_inventory(self) -> Dict[str, List[str]]:
        """Return a copy of the known Tier 1 raw-signal inventory map."""
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", {})
        if not isinstance(inventory, dict):
            return {}
        return {
            str(recording_id): self._normalise_signal_name_list(raw_signal_ids)
            for recording_id, raw_signal_ids in inventory.items()
        }

    def _resolve_recording_tier1_inventory_scope(
        self,
        recording_id: str,
    ) -> Tuple[str, Set[str]]:
        """Return current Tier 1 inventory state plus allowed signal IDs."""
        rid = str(recording_id or "").strip()
        if not rid:
            return "unknown", set()
        inventory = getattr(self, "_per_recording_tier1_signal_inventory", {})
        if not isinstance(inventory, dict) or rid not in inventory:
            return "unknown", set()
        signal_ids = set(
            self._normalise_signal_name_list(inventory.get(rid, [])),
        )
        if signal_ids:
            return "present", signal_ids
        return "empty", set()

    def _prune_recording_tier1_override_signals_to_inventory(
        self,
        recording_id: str,
        current_signal_ids: Set[str],
    ) -> List[str]:
        """Prune stale per-signal Tier 1 overrides for one recording."""
        rid = str(recording_id or "").strip()
        if not rid:
            return []

        raw_override = self._per_recording_tier1_config.get(rid)
        if not isinstance(raw_override, dict):
            return []

        try:
            config = Tier1Config.from_dict(raw_override)
        except (TypeError, ValueError, KeyError):
            return []

        stale_signal_ids = sorted(
            signal_id
            for signal_id in config.per_signal_overrides
            if signal_id not in current_signal_ids
        )
        if not stale_signal_ids:
            return []

        for signal_id in stale_signal_ids:
            config.per_signal_overrides.pop(signal_id, None)

        study_default = self._get_study_default_tier1_config()
        if config.diff_from(study_default):
            self._per_recording_tier1_config[rid] = config.to_dict()
        else:
            self._per_recording_tier1_config.pop(rid, None)

        logger.warning(
            "Per-recording Tier1 override for '%s' pruned stale signal "
            "overrides that do not match the current Tier1 raw-signal "
            "inventory: %s.",
            rid,
            ", ".join(stale_signal_ids[:5]),
        )
        return stale_signal_ids

    def _prune_recording_tier1_edits_to_inventory(
        self,
        recording_id: str,
        current_signal_ids: Set[str],
    ) -> List[str]:
        """Prune stale Tier 1 edit stores for one recording."""
        rid = str(recording_id or "").strip()
        if not rid:
            return []

        channel_map = self._tier1_edits.get(rid)
        if not isinstance(channel_map, dict):
            return []

        stale_signal_ids = sorted(
            signal_id
            for signal_id in list(channel_map.keys())
            if str(signal_id or "").strip() not in current_signal_ids
        )
        if not stale_signal_ids:
            return []

        for signal_id in stale_signal_ids:
            channel_map.pop(signal_id, None)

        if channel_map:
            self._tier1_edits[rid] = channel_map
        else:
            self._tier1_edits.pop(rid, None)

        if self.has_tier1_edits(rid):
            self._recordings_with_tier1_edits.add(rid)
        else:
            self._recordings_with_tier1_edits.discard(rid)

        logger.warning(
            "Tier 1 edits for recording '%s' pruned stale signals outside "
            "the current Tier 1 raw-signal inventory: %s.",
            rid,
            ", ".join(stale_signal_ids[:5]),
        )
        return stale_signal_ids

    def update_study_signals(self, session_signals_names: List[str]) -> None:
        """Merge *session_signals_names* into the study-wide signal set.

        Emits :attr:`study_signals_changed` with ``(added, removed)``
        when the session introduces new signals or is missing previously
        known signals.
        """
        if self._active_recording:
            self.set_recording_signal_inventory(
                self._active_recording,
                session_signals_names,
            )
            return

        # Always keep the master list of all discovered signals up to date
        all_set = set(self._all_study_signals)
        new_all = [s for s in session_signals_names if s not in all_set]
        if new_all:
            self._all_study_signals = self._all_study_signals + sorted(new_all)
            self.ensure_signals_mapped(new_all)

        if self._study_selected_signals is None:
            self._study_selected_signals = list(session_signals_names)
            return

        current_set = set(self._study_selected_signals)
        session_set = set(session_signals_names)

        added = sorted(session_set - current_set)
        removed = sorted(current_set - session_set)

        if added:
            equivalent_selected = resolve_preselected_signal_ids(
                added,
                self._study_selected_signals,
            )
            if equivalent_selected:
                selected = list(self._study_selected_signals)
                selected.extend(
                    signal
                    for signal in added
                    if signal in equivalent_selected and signal not in current_set
                )
                self._study_selected_signals = selected

        # Do not auto-add unrelated signals; only carry equivalent labels above.
        if added or removed:
            self.study_signals_changed.emit(added, removed)

    # â"€â"€ recording cache â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def recording_cache(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return dict(self._recording_cache)

    @recording_cache.setter
    def recording_cache(self, value: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            self._recording_cache = OrderedDict(value)
            # Evict oldest entries if the incoming dict exceeds max size
            while len(self._recording_cache) > self._recording_cache_max_entries:
                self._recording_cache.popitem(last=False)

    def cache_recording(self, recording_id: str, data: Dict[str, Any]) -> None:
        """Store detection results for *recording_id* in the cache."""
        with self._lock:
            self._recording_cache[recording_id] = data
            self._recording_cache.move_to_end(recording_id)
            while len(self._recording_cache) > self._recording_cache_max_entries:
                self._recording_cache.popitem(last=False)

    def snapshot_recording_cache(self) -> Dict[str, Dict[str, Any]]:
        """Return a shallow copy of the recording cache for thread-safe reads.

        Background workers (batch export) should use this snapshot rather
        than the live ``recording_cache`` property to avoid concurrent mutation.
        """
        with self._lock:
            return dict(self._recording_cache)

    def get_cached_recording_ids(self) -> List[str]:
        """Return recording IDs currently present in the detection cache."""
        with self._lock:
            return list(self._recording_cache.keys())

    def get_cached_recording(self, recording_id: str) -> Optional[Dict[str, Any]]:
        """Return cached data for *recording_id*, or ``None``."""
        with self._lock:
            entry = self._recording_cache.get(recording_id)
            if entry is not None:
                self._recording_cache.move_to_end(recording_id)
            return entry

    def invalidate_recording_analysis_cache(self, recording_id: str) -> None:
        """Drop cached processed analysis data for *recording_id* only."""
        with self._lock:
            self._recording_cache.pop(recording_id, None)

    def invalidate_cached_recording(self, recording_id: str) -> None:
        """Remove all cached data for *recording_id*.

        Clears the detection/signal cache, the raw parse cache, and
        per-recording Tier 1 overrides/provenance so the recording will
        be re-parsed from source files on next load.
        """
        with self._lock:
            self._recording_cache.pop(recording_id, None)
            self._parsed_cache.pop(recording_id, None)
            self._per_recording_tier1_config.pop(recording_id, None)
            self._tier1_settings_provenance.pop(recording_id, None)
        self.clear_recording_signal_inventory(recording_id)
        self.clear_recording_tier1_signal_inventory(recording_id)

    def purge_recording_state(self, recording_id: str) -> None:
        """Remove ALL per-recording state for a deleted recording.

        Call this when a recording is permanently removed from the study
        to prevent orphaned state from accumulating in the study file.
        This is a superset of :meth:`invalidate_cached_recording`.
        """
        self.invalidate_cached_recording(recording_id)
        with self._lock:
            self._per_recording_undo.pop(recording_id, None)
            self._per_recording_redo.pop(recording_id, None)
            self._per_recording_segments.pop(recording_id, None)
            self._per_recording_segment_source_config.pop(recording_id, None)
            self._per_recording_segment_notes.pop(recording_id, None)
            self._segment_signal_reviews.pop(recording_id, None)
            self._user_exclusion_regions.pop(recording_id, None)
            self._per_recording_qc.pop(recording_id, None)
            self._per_recording_burden_stats.pop(recording_id, None)
            self._per_recording_active_signal.pop(recording_id, None)
            self._per_recording_view_ranges.pop(recording_id, None)
            self._recording_review.pop(recording_id, None)
            self._recordings_with_manual_edits.discard(recording_id)
            self._recordings_with_tier1_edits.discard(recording_id)
            if recording_id in self._tier1_edits:
                del self._tier1_edits[recording_id]
            # Clear from stale tracking
            for ctx_key in ("stale_segment_recordings", "stale_qc_recordings"):
                stale_list = self._context.get(ctx_key, [])
                if recording_id in stale_list:
                    stale_list.remove(recording_id)
            # If the deleted recording was the active one, clear it
            if self._active_recording == recording_id:
                self._active_recording = ""
        self.study_dirty.emit()

    def snapshot_recording_state(self, recording_id: str) -> Dict[str, Any]:
        """Return restorable per-recording state for structure undo.

        This intentionally excludes large parsed/detection caches; undo restores
        user-authored/review state and the live active-recording view can reparse
        data if needed.
        """
        rec_id = str(recording_id or "").strip()
        if not rec_id:
            return {}
        map_attrs = (
            "_per_recording_undo",
            "_per_recording_redo",
            "_per_recording_segments",
            "_per_recording_segment_source_config",
            "_per_recording_segment_notes",
            "_segment_signal_reviews",
            "_user_exclusion_regions",
            "_per_recording_qc",
            "_per_recording_burden_stats",
            "_per_recording_active_signal",
            "_per_recording_view_ranges",
            "_per_recording_signal_inventory",
            "_per_recording_tier1_signal_inventory",
            "_per_recording_tier1_config",
            "_tier1_settings_provenance",
            "_tier1_edits",
            "_recording_review",
        )
        with self._lock:
            maps: Dict[str, Any] = {}
            for attr in map_attrs:
                store = getattr(self, attr)
                if rec_id in store:
                    maps[attr] = copy.deepcopy(store[rec_id])
            active_state: Dict[str, Any] | None = None
            if self._active_recording == rec_id:
                active_state = {
                    "_manual_edits_undo": copy.deepcopy(self._manual_edits_undo),
                    "_manual_edits_redo": copy.deepcopy(self._manual_edits_redo),
                    "_segment_defs": copy.deepcopy(self._segment_defs),
                    "_segment_source_config": copy.deepcopy(
                        self._segment_source_config
                    ),
                    "_segment_notes": copy.deepcopy(self._segment_notes),
                    "_qc_results": _clone_qc_results(self._qc_results),
                    "_burden_stats": _clone_burden_stats(self._burden_stats),
                    "_active_signal": self._active_signal,
                    "_selected_signals": list(self._selected_signals),
                }
            has_set_memberships = (
                rec_id in self._recordings_with_manual_edits
                or rec_id in self._recordings_with_tier1_edits
            )
            context_memberships = {
                key: rec_id in (self._context.get(key, []) or [])
                for key in ("stale_segment_recordings", "stale_qc_recordings")
            }
            if (
                not maps
                and active_state is None
                and not has_set_memberships
                and not any(context_memberships.values())
            ):
                return {}
            return {
                "maps": maps,
                "sets": {
                    "_recordings_with_manual_edits": (
                        rec_id in self._recordings_with_manual_edits
                    ),
                    "_recordings_with_tier1_edits": (
                        rec_id in self._recordings_with_tier1_edits
                    ),
                },
                "active_state": active_state,
                "context_memberships": context_memberships,
            }

    def restore_recording_state(
        self,
        recording_id: str,
        snapshot: Dict[str, Any],
    ) -> None:
        """Restore a payload produced by :meth:`snapshot_recording_state`."""
        rec_id = str(recording_id or "").strip()
        if not rec_id or not isinstance(snapshot, dict):
            return
        map_attrs = (
            "_per_recording_undo",
            "_per_recording_redo",
            "_per_recording_segments",
            "_per_recording_segment_source_config",
            "_per_recording_segment_notes",
            "_segment_signal_reviews",
            "_user_exclusion_regions",
            "_per_recording_qc",
            "_per_recording_burden_stats",
            "_per_recording_active_signal",
            "_per_recording_view_ranges",
            "_per_recording_signal_inventory",
            "_per_recording_tier1_signal_inventory",
            "_per_recording_tier1_config",
            "_tier1_settings_provenance",
            "_tier1_edits",
            "_recording_review",
        )
        active_restored = False
        with self._lock:
            maps = snapshot.get("maps", {})
            if isinstance(maps, dict):
                for attr in map_attrs:
                    if attr in maps:
                        getattr(self, attr)[rec_id] = copy.deepcopy(maps[attr])

            sets = snapshot.get("sets", {})
            if isinstance(sets, dict):
                for attr in (
                    "_recordings_with_manual_edits",
                    "_recordings_with_tier1_edits",
                ):
                    store = getattr(self, attr)
                    if bool(sets.get(attr, False)):
                        store.add(rec_id)
                    else:
                        store.discard(rec_id)

            active_state = snapshot.get("active_state")
            if isinstance(active_state, dict):
                self._active_recording = rec_id
                self._manual_edits_undo = copy.deepcopy(
                    active_state.get("_manual_edits_undo", [])
                )
                self._manual_edits_redo = copy.deepcopy(
                    active_state.get("_manual_edits_redo", [])
                )
                self._segment_defs = copy.deepcopy(
                    active_state.get("_segment_defs", [])
                )
                self._segment_source_config = copy.deepcopy(
                    active_state.get("_segment_source_config")
                )
                self._segment_notes = copy.deepcopy(
                    active_state.get("_segment_notes", {})
                )
                self._qc_results = _clone_qc_results(
                    active_state.get("_qc_results", {})
                )
                self._burden_stats = _clone_burden_stats(
                    active_state.get("_burden_stats", {})
                )
                self._active_signal = str(active_state.get("_active_signal", ""))
                self._selected_signals = list(
                    active_state.get("_selected_signals", [])
                )
                self._per_recording_segments[rec_id] = copy.deepcopy(
                    self._segment_defs
                )
                if self._segment_source_config is not None:
                    self._per_recording_segment_source_config[rec_id] = (
                        copy.deepcopy(self._segment_source_config)
                    )
                else:
                    self._per_recording_segment_source_config.pop(rec_id, None)
                self._per_recording_segment_notes[rec_id] = copy.deepcopy(
                    self._segment_notes
                )
                if self._active_signal:
                    self._per_recording_active_signal[rec_id] = self._active_signal
                else:
                    self._per_recording_active_signal.pop(rec_id, None)
                active_restored = True

            memberships = snapshot.get("context_memberships", {})
            if isinstance(memberships, dict):
                for key, was_member in memberships.items():
                    if not was_member:
                        continue
                    values = self._context.setdefault(key, [])
                    if isinstance(values, list) and rec_id not in values:
                        values.append(rec_id)

        if active_restored:
            self.active_recording_changed.emit(rec_id)
            self.recording_ephemeral_restored.emit()
        self.study_dirty.emit()

    # â"€â"€ raw parse cache â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def cache_parsed(self, session_key: str, session_signals, metadata_lines) -> None:
        """Store raw parsed data for *session_key* to avoid re-reading CSV.

        Stores a defensive copy of the SessionSignals so that downstream
        mutations (detection overlay, etc.) cannot contaminate the cache.
        """
        with self._lock:
            self._parsed_cache[session_key] = (
                session_signals.readonly_copy(),
                list(metadata_lines),
            )
            # Move to end so re-cached sessions are treated as most-recently-used.
            # OrderedDict.__setitem__ does NOT move existing keys automatically.
            self._parsed_cache.move_to_end(session_key)
            # Evict oldest entries if cache exceeds max size
            while len(self._parsed_cache) > self._parsed_cache_max_entries:
                self._parsed_cache.popitem(last=False)

    def get_cached_parsed(self, session_key: str):
        """Return cached (session_signals, metadata_lines) or ``None``.

        Returns a shallow copy of the SessionSignals so that callers
        (detection overlay, etc.) can replace signal entries without
        mutating the stored original.  Marks the entry as recently
        accessed for LRU eviction.
        """
        with self._lock:
            entry = self._parsed_cache.get(session_key)
            if entry is not None:
                # Move to end (most recently used)
                self._parsed_cache.move_to_end(session_key)
        if entry is None:
            return None
        ss, meta = entry
        return (ss.readonly_copy(), list(meta))

    def clear_parsed_cache(self) -> None:
        """Drop all parsed session data (e.g. when the active study changes)."""
        with self._lock:
            self._parsed_cache.clear()

    # â"€â"€ manual edit tracking â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def recordings_with_manual_edits(self) -> Set[str]:
        with self._lock:
            val = self._recordings_with_manual_edits
            if isinstance(val, set):
                return set(val)
            return val  # type: ignore[return-value] — callers handle invalid types

    def mark_recording_has_manual_edits(self, recording_id: str) -> None:
        """Record that *recording_id* has had manual edits applied."""
        with self._lock:
            self._recordings_with_manual_edits.add(recording_id)
        self.study_dirty.emit()

    def get_recordings_with_manual_edits(self) -> List[str]:
        """Return sorted list of recording IDs that have manual edits."""
        with self._lock:
            return sorted(self._recordings_with_manual_edits)

    # â"€â"€ per-recording ephemeral state â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def stash_recording_ephemeral(self, recording_id: str) -> None:
        """Save undo/redo, segments, QC, and burden for *recording_id*.

        Called before switching away from a recording so that this state
        can be restored later without loss.
        """
        if not recording_id:
            return
        with self._lock:
            self._per_recording_undo[recording_id] = list(self._manual_edits_undo)
            self._per_recording_redo[recording_id] = list(self._manual_edits_redo)
            # Sync current segment defs back into the structured store
            self._per_recording_segments[recording_id] = list(self._segment_defs)
            self._per_recording_segment_source_config[recording_id] = self._segment_source_config
            self._per_recording_segment_notes[recording_id] = dict(self._segment_notes)
            self._per_recording_qc[recording_id] = _clone_qc_results(self._qc_results)
            self._per_recording_burden_stats[recording_id] = _clone_burden_stats(
                self._burden_stats,
            )
            if self._active_signal:
                self._per_recording_active_signal[recording_id] = self._active_signal
        self.study_dirty.emit()

    def restore_recording_ephemeral(self, recording_id: str) -> Optional[str]:
        """Restore previously stashed undo/redo, segments, QC, and burden.

        Clears the current stacks and replaces them with the stashed values.
        If nothing was stashed the stacks are simply cleared.

        Returns the previously active signal name for this recording, or
        ``None`` if no signal was stashed.
        """
        with self._lock:
            self._manual_edits_undo = list(self._per_recording_undo.get(recording_id, []))
            self._manual_edits_redo = list(self._per_recording_redo.get(recording_id, []))
            self._segment_defs = list(self._per_recording_segments.get(recording_id, []))
            self._segment_source_config = self._per_recording_segment_source_config.get(recording_id)
            self._segment_notes = dict(self._per_recording_segment_notes.get(recording_id, {}))
            self._qc_results = _clone_qc_results(
                self._per_recording_qc.get(recording_id, {})
            )
            self._burden_stats = _clone_burden_stats(
                self._per_recording_burden_stats.get(recording_id, {}),
            )
            active_sig = self._per_recording_active_signal.get(recording_id)
        self.recording_ephemeral_restored.emit()

        return active_sig

    # â"€â"€ review / approval â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def active_recording(self) -> str:
        with self._lock:
            return self._active_recording

    @active_recording.setter
    def active_recording(self, value: str) -> None:
        with self._lock:
            self._active_recording = value
        self.active_recording_changed.emit(value)
        # Navigation state — no study_dirty (persisted on close/save)

    @property
    def signal_review(self) -> Dict[str, str]:
        with self._lock:
            val = self._signal_review
            if isinstance(val, dict):
                return dict(val)
            return val  # type: ignore[return-value] — callers handle invalid types

    @property
    def recording_review(self) -> Dict[str, str]:
        with self._lock:
            val = self._recording_review
            if isinstance(val, dict):
                return dict(val)
            return val  # type: ignore[return-value] — callers handle invalid types

    def init_signal_review(self, signal_names: List[str]) -> None:
        """Reset signal review status for a new session (all pending)."""
        with self._lock:
            self._signal_review = {name: "pending" for name in signal_names}
        self.study_dirty.emit()

    def set_signal_review(self, signal_name: str, status: str) -> None:
        """Set the review status for a single signal and emit."""
        with self._lock:
            self._signal_review[signal_name] = status
        self.signal_review_changed.emit(signal_name, status)
        self.study_dirty.emit()

    def set_recording_review(self, recording_id: str, status: str) -> None:
        """Set the review status for a recording and emit."""
        with self._lock:
            self._recording_review[recording_id] = status
        self.recording_review_changed.emit(recording_id, status)
        self.study_dirty.emit()

    def save_signal_review_to_recording(self) -> None:
        """Persist current signal review into context for the active recording."""
        with self._lock:
            if not self._active_recording:
                return
            reviews = self._context.setdefault("session_signal_reviews", {})
            reviews[self._active_recording] = dict(self._signal_review)
        self.study_dirty.emit()

    def load_signal_review_from_recording(self, recording_id: str) -> None:
        """Restore signal review status previously saved for *recording_id*."""
        with self._lock:
            reviews = self._context.get("session_signal_reviews", {})
            if not isinstance(reviews, dict):
                logger.warning(
                    "session_signal_reviews has type %s, not dict; "
                    "signal review restore skipped for '%s'.",
                    type(reviews).__name__,
                    recording_id,
                )
                reviews = {}
            saved = reviews.get(recording_id, {})
            if saved and isinstance(saved, dict):
                restored = dict(saved)
            elif saved:
                logger.warning(
                    "Signal review for '%s' has type %s, not dict; "
                    "using empty review state.",
                    recording_id,
                    type(saved).__name__,
                )
                restored = {}
            else:
                restored = {}
            # Signals that exist now but weren't saved get "pending"
            if self._native_session_signals:
                for name in self._native_session_signals.signals:
                    if name not in restored:
                        restored[name] = "pending"
            self._signal_review = restored

    def get_approved_signals(self) -> List[str]:
        """Return list of signal names with 'approved' status."""
        with self._lock:
            return [s for s, st in self._signal_review.items() if st == "approved"]

    def get_approved_sessions(self) -> List[str]:
        """Return list of session keys with 'approved' status."""
        with self._lock:
            return [s for s, st in self._recording_review.items() if st == "approved"]

    def all_signals_reviewed(self) -> bool:
        """True if every signal has been approved or rejected (none pending)."""
        with self._lock:
            return bool(self._signal_review) and all(
                st != "pending" for st in self._signal_review.values()
            )

    # â"€â"€ stage transitions â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def transition_to(self, new_stage: str) -> None:
        """Validate and perform a pipeline stage transition.

        Raises
        ------
        ValueError
            If *new_stage* is not reachable from the current stage.
        """
        allowed = ALLOWED_TRANSITIONS.get(self._stage, [])
        if new_stage not in allowed:
            raise ValueError(
                f"Cannot transition from {self._stage} to {new_stage}. "
                f"Allowed targets: {allowed}"
            )
        self.stage = new_stage

    # â"€â"€ native signal helpers â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def resolve_native_signal(self, signal_name: str) -> Optional[SignalSeries]:
        """Return the :class:`SignalSeries` for *signal_name*, or ``None``."""
        if self._native_session_signals is None:
            return None
        return self._native_session_signals.signals.get(signal_name, None)

    def resolve_active_native_signal(self) -> Optional[SignalSeries]:
        """Shortcut for ``resolve_native_signal(self.active_signal)``."""
        if not self._active_signal:
            return None
        return self.resolve_native_signal(self._active_signal)

    # â"€â"€ manual edit history â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def apply_manual_edit(self, edit_record: Dict[str, Any]) -> None:
        """Push *edit_record* onto the undo stack and clear the redo stack.

        If the undo stack exceeds :data:`MAX_UNDO_STACK_SIZE`, the oldest
        entries are discarded to prevent unbounded memory growth.
        """
        overflow = 0
        with self._lock:
            self._manual_edits_undo.append(edit_record)
            # Evict oldest entries when stack exceeds limit
            overflow = len(self._manual_edits_undo) - MAX_UNDO_STACK_SIZE
            if overflow > 0:
                self._manual_edits_undo = self._manual_edits_undo[-MAX_UNDO_STACK_SIZE:]
            self._manual_edits_redo.clear()
        if overflow > 0:
            self.undo_stack_overflow.emit(overflow)
        self.manual_history_changed.emit()

    def undo_edit(self) -> Optional[Dict[str, Any]]:
        """Pop the most recent edit from the undo stack and push it to redo.

        Returns ``None`` if there is nothing to undo.
        """
        with self._lock:
            if not self._manual_edits_undo:
                return None
            record = self._manual_edits_undo.pop()
            self._manual_edits_redo.append(record)
        self.manual_history_changed.emit()
        return record

    def redo_edit(self) -> Optional[Dict[str, Any]]:
        """Re-apply the most recently undone edit.

        Returns ``None`` if there is nothing to redo.
        """
        with self._lock:
            if not self._manual_edits_redo:
                return None
            record = self._manual_edits_redo.pop()
            self._manual_edits_undo.append(record)
        self.manual_history_changed.emit()
        return record

    def clear_manual_edit_history_for_signals(
        self, signal_names: List[str] | Set[str],
    ) -> None:
        """Drop Tier 2 undo/redo entries that target *signal_names*."""
        target_names = {str(name) for name in signal_names if str(name)}
        if not target_names:
            return

        with self._lock:
            old_undo_len = len(self._manual_edits_undo)
            old_redo_len = len(self._manual_edits_redo)
            self._manual_edits_undo = [
                entry for entry in self._manual_edits_undo
                if entry.get("signal_name") not in target_names
            ]
            self._manual_edits_redo = [
                entry for entry in self._manual_edits_redo
                if entry.get("signal_name") not in target_names
            ]
            changed = (
                len(self._manual_edits_undo) != old_undo_len
                or len(self._manual_edits_redo) != old_redo_len
            )
        if changed:
            self.manual_history_changed.emit()

    # â"€â"€ settings / detection-profile helpers â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    def _clear_signal_settings_warning_cache(self) -> None:
        self._signal_settings_warning_keys.clear()

    def _warn_signal_settings_once(
        self, warning_key: Tuple[str, str], message: str, *args: Any,
    ) -> None:
        if warning_key in self._signal_settings_warning_keys:
            return
        self._signal_settings_warning_keys.add(warning_key)
        logger.warning(message, *args)

    def get_signal_settings(
        self, signal_name: str, strict: bool = False,
    ) -> Dict[str, Any]:
        """Return detection settings for *signal_name* via its profile."""
        with self._lock:
            return self._get_signal_settings_unlocked(signal_name, strict=strict)

    def _get_signal_settings_unlocked(
        self, signal_name: str, strict: bool = False,
    ) -> Dict[str, Any]:
        """Return detection settings — caller must hold self._lock.

        When ``strict`` is ``False`` unresolved signals read through the
        built-in ``Default`` profile without mutating assignment state.
        When ``strict`` is ``True``, unresolved mappings raise
        ``ValueError`` so callers can block analysis instead of silently
        inventing assignments.
        """
        pname = self._signal_profile_map.get(signal_name)
        if pname is None:
            if strict:
                raise ValueError(
                    f"Signal '{signal_name}' has no explicit detection profile "
                    "assignment. Review signal-to-profile mappings before "
                    "running analysis."
                )
            self._warn_signal_settings_once(
                ("missing_assignment", signal_name),
                "Signal '%s' has no explicit profile assignment; "
                "reading settings from '%s' without mutating state.",
                signal_name, DEFAULT_PROFILE_NAME,
            )
            pname = DEFAULT_PROFILE_NAME

        profile = self._detection_profiles.get(pname)
        if profile is None:
            if strict:
                raise ValueError(
                    f"Signal '{signal_name}' references unknown detection "
                    f"profile '{pname}'. Review signal-to-profile mappings "
                    "before running analysis."
                )
            self._warn_signal_settings_once(
                (f"missing_profile:{pname}", signal_name),
                "Profile '%s' (for signal '%s') not found; "
                "reading settings from '%s' without mutating state.",
                pname, signal_name, DEFAULT_PROFILE_NAME,
            )
            profile = self._detection_profiles.get(
                DEFAULT_PROFILE_NAME, create_default_profile()
            )

        # Shallow copy is sufficient — profile.settings contains only
        # scalar values (str, int, float).  Avoids deepcopy overhead on
        # every call from the redraw hot path.
        return dict(profile.settings)

    # â"€â"€ detection profile CRUD â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @property
    def detection_profiles(self) -> Dict[str, DetectionProfile]:
        """Read-only access to the profiles dict (returns a shallow copy)."""
        with self._lock:
            return dict(self._detection_profiles)

    @property
    def signal_profile_map(self) -> Dict[str, str]:
        """Read-only access to the signal->profile mapping (returns a copy)."""
        with self._lock:
            return dict(self._signal_profile_map)

    def get_signal_profile(self, signal_name: str) -> Optional[str]:
        """Return the explicit profile name for *signal_name*, if any."""
        with self._lock:
            return self._signal_profile_map.get(signal_name)

    def get_implicit_default_profile_signals(
        self,
        signal_names: Optional[Iterable[str]] = None,
    ) -> Set[str]:
        """Return signals currently marked as implicit uses of the Default profile."""
        implicit_defaults = {
            str(signal_name)
            for signal_name in getattr(
                self, "_implicit_default_profile_signals", set(),
            )
            if self._signal_profile_map.get(signal_name) == DEFAULT_PROFILE_NAME
        }
        if signal_names is None:
            return implicit_defaults
        allowed = {
            str(signal_name)
            for signal_name in signal_names
            if str(signal_name).strip()
        }
        return {
            signal_name
            for signal_name in implicit_defaults
            if signal_name in allowed
        }

    def build_signal_profile_assignment_origins(
        self,
        signal_names: Optional[Iterable[str]] = None,
        *,
        include_unassigned: bool = False,
    ) -> Dict[str, str]:
        """Return deterministic per-signal assignment origins."""
        ordered_signal_names: List[str] = []
        seen_signal_names: Set[str] = set()
        if signal_names is None:
            for signal_name in self._signal_profile_map:
                signal_key = str(signal_name)
                if signal_key not in seen_signal_names:
                    seen_signal_names.add(signal_key)
                    ordered_signal_names.append(signal_key)
        else:
            for signal_name in signal_names:
                signal_key = str(signal_name)
                if not signal_key or signal_key in seen_signal_names:
                    continue
                seen_signal_names.add(signal_key)
                ordered_signal_names.append(signal_key)

        origins: Dict[str, str] = {}
        for signal_name in ordered_signal_names:
            origin = self.get_signal_profile_assignment_origin(signal_name)
            if not include_unassigned and origin == "unassigned":
                continue
            origins[signal_name] = origin
        return origins

    def get_signal_profile_assignment_origin(self, signal_name: str) -> str:
        """Return whether a signal's profile assignment was explicit."""
        with self._lock:
            if signal_name in self._implicit_default_profile_signals:
                return "implicit_default"
            if signal_name in self._signal_profile_map:
                return "explicit"
            return "unassigned"

    def set_signal_profile(self, signal_name: str, profile_name: str) -> None:
        """Assign *signal_name* to *profile_name*."""
        with self._lock:
            if profile_name not in self._detection_profiles:
                raise ValueError(f"Unknown profile: {profile_name!r}")
            self._signal_profile_map[signal_name] = profile_name
            self._implicit_default_profile_signals.discard(signal_name)
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def auto_assign_signal_profiles(
        self,
        assignments: Dict[str, str],
        *,
        implicit_default: bool = False,
    ) -> None:
        """Assign multiple signals without overriding explicit user mappings.

        Existing mappings are preserved. Unknown profile names fall back to the
        built-in ``Default`` profile so callers can pass inferred candidates
        without pre-validating every profile.
        """
        with self._lock:
            changed = False
            for signal_name, requested_profile in assignments.items():
                if signal_name in self._signal_profile_map:
                    continue

                profile_name = (
                    requested_profile
                    if requested_profile in self._detection_profiles
                    else DEFAULT_PROFILE_NAME
                )
                self._signal_profile_map[signal_name] = profile_name
                if implicit_default and profile_name == DEFAULT_PROFILE_NAME:
                    self._implicit_default_profile_signals.add(signal_name)
                else:
                    self._implicit_default_profile_signals.discard(signal_name)
                changed = True

        if changed:
            self._clear_signal_settings_warning_cache()
            self.detection_profiles_changed.emit()
            self.settings_changed.emit()
            self.study_dirty.emit()

    def add_profile(
        self, name: str, settings: Dict[str, Any] | None = None,
    ) -> DetectionProfile:
        """Create a new profile.  Raises *ValueError* on duplicate name."""
        from nova_services.detection_profiles import _ensure_complete_settings
        with self._lock:
            if name in self._detection_profiles:
                raise ValueError(f"Profile name already exists: {name!r}")
            s = _ensure_complete_settings(settings or {})
            profile = DetectionProfile(name=name, settings=s)
            self._detection_profiles[name] = profile
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.study_dirty.emit()
        return profile

    def copy_profile(self, source_name: str, new_name: str) -> DetectionProfile:
        """Duplicate *source_name* as *new_name*."""
        with self._lock:
            if source_name not in self._detection_profiles:
                raise ValueError(f"Source profile not found: {source_name!r}")
            if new_name in self._detection_profiles:
                raise ValueError(f"Profile name already exists: {new_name!r}")
            profile = self._detection_profiles[source_name].copy(new_name)
            self._detection_profiles[new_name] = profile
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.study_dirty.emit()
        return profile

    def delete_profile(self, name: str) -> None:
        """Delete a profile. Its orphaned signals become unassigned.

        Raises *ValueError* if attempting to delete Default.
        """
        with self._lock:
            if name == DEFAULT_PROFILE_NAME:
                raise ValueError("Cannot delete the Default profile.")
            if name not in self._detection_profiles:
                raise ValueError(f"Profile not found: {name!r}")
            del self._detection_profiles[name]
            for sig, pname in list(self._signal_profile_map.items()):
                if pname == name:
                    self._signal_profile_map.pop(sig, None)
                    self._implicit_default_profile_signals.discard(sig)
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def rename_profile(self, old_name: str, new_name: str) -> None:
        """Rename a profile.  Raises on Default or name collision."""
        with self._lock:
            if old_name == DEFAULT_PROFILE_NAME:
                raise ValueError("Cannot rename the Default profile.")
            if old_name not in self._detection_profiles:
                raise ValueError(f"Profile not found: {old_name!r}")
            if new_name in self._detection_profiles:
                raise ValueError(f"Profile name already exists: {new_name!r}")
            profile = self._detection_profiles.pop(old_name)
            profile.name = new_name
            self._detection_profiles[new_name] = profile
            for sig, pname in self._signal_profile_map.items():
                if pname == old_name:
                    self._signal_profile_map[sig] = new_name
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def update_profile_settings(
        self, name: str, settings: Dict[str, Any],
    ) -> None:
        """Replace the settings dict for profile *name*."""
        from nova_services.detection_profiles import _ensure_complete_settings
        with self._lock:
            if name not in self._detection_profiles:
                raise ValueError(f"Profile not found: {name!r}")
            self._detection_profiles[name].settings = _ensure_complete_settings(settings)
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def set_profiles_and_map(
        self,
        profiles: Dict[str, DetectionProfile],
        signal_map: Dict[str, str],
        *,
        implicit_default_signals: Optional[Iterable[str]] = None,
    ) -> None:
        """Replace all profiles and signal assignments at once."""
        if DEFAULT_PROFILE_NAME not in profiles:
            raise ValueError(
                f"Detection profiles must include the required {DEFAULT_PROFILE_NAME!r} profile."
            )
        restored_implicit_defaults: Set[str] = set()
        for signal_name in implicit_default_signals or ():
            signal_key = str(signal_name)
            assigned_profile = signal_map.get(signal_key)
            if assigned_profile != DEFAULT_PROFILE_NAME:
                raise ValueError(
                    "Implicit-default detection profile assignments must remain "
                    f"mapped to {DEFAULT_PROFILE_NAME!r}; got "
                    f"{signal_key!r} -> {assigned_profile!r}."
                )
            restored_implicit_defaults.add(signal_key)
        with self._lock:
            self._detection_profiles = profiles
            self._signal_profile_map = signal_map
            self._implicit_default_profile_signals = restored_implicit_defaults
            self._clear_signal_settings_warning_cache()
        self.detection_profiles_changed.emit()
        self.settings_changed.emit()
        self.study_dirty.emit()

    def ensure_signals_mapped(self, signal_names: List[str]) -> None:
        """Retained for compatibility; does not invent assignments.

        Signals absent from :attr:`signal_profile_map` remain explicitly
        unassigned until the user confirms a mapping.
        """
        return None

    # â"€â"€ study persistence â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€

    @classmethod
    def _restore_segment_store_from_study_data(
        cls,
        data: Dict[str, Any],
    ) -> Tuple[Dict[str, List[Any]], List[str]]:
        """Validate and reconstruct persisted segment state."""
        warnings: List[str] = []
        raw_segment_defs = data.get("segment_definitions", [])
        if raw_segment_defs is None:
            raw_segment_defs = []

        if isinstance(raw_segment_defs, list):
            store: Dict[str, List[Any]] = {}
            from nova_services.segments import SegmentDef as _SegDef

            for seg_idx, seg in enumerate(raw_segment_defs):
                if not isinstance(seg, dict):
                    warnings.append(
                        f"Saved segment_definitions[{seg_idx}] has unsupported type {type(seg).__name__} and was skipped during restore."
                    )
                    continue
                session_key = str(seg.get("session_key", CURRENT_SENTINEL) or CURRENT_SENTINEL)
                try:
                    restored_seg = _SegDef.from_dict(seg)
                except (KeyError, TypeError, ValueError) as exc:
                    warnings.append(
                        f"Saved segment_definitions[{seg_idx}] is invalid and was skipped during restore: {exc}."
                    )
                    continue
                store.setdefault(session_key, []).append(restored_seg)
        elif isinstance(raw_segment_defs, str):
            try:
                store = segment_store_from_json(raw_segment_defs)
            except ValueError as exc:
                raise StudyStateLoadError(
                    f"segment_definitions is invalid: {exc}"
                ) from exc
        else:
            warnings.append(
                f"Saved segment_definitions has unexpected type "
                f"{type(raw_segment_defs).__name__}. "
                "All segment definitions were discarded during restore."
            )
            store = {}

        per_rec_raw = data.get("per_recording_segments", {})
        if per_rec_raw is None:
            per_rec_raw = {}
        if not isinstance(per_rec_raw, dict):
            warnings.append(
                "Saved per_recording_segments is not an object. Per-recording segment state was skipped during restore."
            )
            return store, warnings

        from nova_services.segments import SegmentDef as _SegDef

        for recording_id, seg_list in per_rec_raw.items():
            if recording_id in store:
                continue
            if not isinstance(seg_list, list):
                warnings.append(
                    f"Saved per_recording_segments[{recording_id!r}] is not a list. That recording's saved segments were skipped during restore."
                )
                continue

            restored = []
            for seg_idx, seg in enumerate(seg_list):
                if isinstance(seg, dict):
                    try:
                        restored.append(_SegDef.from_dict(seg))
                    except (KeyError, TypeError, ValueError) as exc:
                        warnings.append(
                            f"Saved per_recording_segments[{recording_id!r}][{seg_idx}] is invalid and was skipped during restore: {exc}."
                        )
                elif isinstance(seg, _SegDef):
                    restored.append(seg)
                else:
                    warnings.append(
                        f"Saved per_recording_segments[{recording_id!r}][{seg_idx}] has unsupported type {type(seg).__name__} and was skipped during restore."
                    )
            if restored:
                store[recording_id] = restored

        return store, warnings

    @classmethod
    def _prepare_study_restore_payload(
        cls,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Parse and validate restore-time state before mutating the instance."""

        if not isinstance(data, dict):
            raise StudyStateLoadError("Saved analysis state must be a JSON object.")

        warnings: List[str] = []
        repair_notes: List[str] = []

        if "qa_approved" in data:
            diag.event("study.restore_legacy_key_discarded", {
                "key": "qa_approved",
                "replacement": "signal_review",
            }, level="warn")
            warnings.append(
                "Saved analysis state contains legacy qa_approved. This value "
                "was discarded because signal review now carries the QC review "
                "decision."
            )

        if "detection_profiles" not in data:
            raw_profiles = {}
            warnings.append(
                "Saved analysis state is missing detection_profiles. Only the built-in Default profile was restored."
            )
        else:
            raw_profiles = data.get("detection_profiles")
            if not isinstance(raw_profiles, dict):
                raw_profiles = {}
                warnings.append(
                    "Saved detection_profiles is not an object. Only the built-in Default profile was restored."
                )
        sanitised_profiles: Dict[str, Any] = {}
        dropped_profile_names: List[str] = []
        incomplete_profile_details: List[str] = []
        for profile_name, settings in dict(raw_profiles).items():
            if not isinstance(settings, dict):
                dropped_profile_names.append(str(profile_name))
                continue
            missing_setting_keys = missing_profile_setting_keys(settings)
            if missing_setting_keys:
                incomplete_profile_details.append(
                    f"{profile_name} ({', '.join(missing_setting_keys)})"
                )
            sanitised_profiles[str(profile_name)] = dict(settings)
        if dropped_profile_names:
            warnings.append(
                "Some saved detection profiles were invalid and were not restored: "
                + ", ".join(sorted(set(dropped_profile_names)))
                + "."
            )
        if incomplete_profile_details:
            warnings.append(
                "Some saved detection profiles were incomplete and missing settings were restored from defaults: "
                + "; ".join(sorted(incomplete_profile_details))
                + "."
            )
        if DEFAULT_PROFILE_NAME not in sanitised_profiles:
            sanitised_profiles[DEFAULT_PROFILE_NAME] = create_default_profile().settings
            warnings.append(
                "Saved detection_profiles did not define the required Default profile. A default profile was added for this restore."
            )

        if "signal_profile_map" not in data:
            raw_signal_map = {}
            warnings.append(
                "Saved analysis state is missing signal_profile_map. Signals will restore as unassigned until you review profile assignments."
            )
        else:
            raw_signal_map = data.get("signal_profile_map")
            if not isinstance(raw_signal_map, dict):
                raw_signal_map = {}
                warnings.append(
                    "Saved signal_profile_map is not an object. Signals will restore as unassigned until you review profile assignments."
                )

        sanitised_signal_map: Dict[str, str] = {}
        dropped_profile_refs: List[str] = []
        dropped_signal_names: List[str] = []
        for signal_name, profile_name in dict(raw_signal_map).items():
            if profile_name not in sanitised_profiles:
                dropped_signal_names.append(str(signal_name))
                dropped_profile_refs.append(str(profile_name))
                continue
            sanitised_signal_map[str(signal_name)] = str(profile_name)
        if dropped_signal_names:
            warnings.append(
                "Some saved signal-profile assignments referenced unknown detection profiles and were cleared during restore: "
                + ", ".join(sorted(set(dropped_signal_names)))
                + " (profiles: "
                + ", ".join(sorted(set(dropped_profile_refs)))
                + ")."
            )

        implicit_default_profile_signals: Set[str] = set()
        assigned_default_signals = {
            signal_name
            for signal_name, profile_name in sanitised_signal_map.items()
            if profile_name == DEFAULT_PROFILE_NAME
        }
        if "implicit_default_profile_signals" in data:
            raw_implicit_defaults = data.get("implicit_default_profile_signals")
            if isinstance(raw_implicit_defaults, (list, tuple, set)):
                dropped_implicit_signals: List[str] = []
                for signal_name in raw_implicit_defaults:
                    signal_key = str(signal_name)
                    if not signal_key.strip():
                        dropped_implicit_signals.append(signal_key)
                        continue
                    if sanitised_signal_map.get(signal_key) != DEFAULT_PROFILE_NAME:
                        dropped_implicit_signals.append(signal_key)
                        continue
                    implicit_default_profile_signals.add(signal_key)
                if dropped_implicit_signals:
                    warnings.append(
                        "Some saved implicit_default_profile_signals entries were "
                        "invalid and were dropped during restore: "
                        + ", ".join(sorted(set(dropped_implicit_signals)))
                        + "."
                    )
            elif raw_implicit_defaults:
                warnings.append(
                    "Saved implicit_default_profile_signals is not a list. "
                    "Legacy assignment-origin detail was discarded and Default "
                    "profile mappings were restored as explicit."
                )
        elif assigned_default_signals:
            warnings.append(
                "Saved analysis state is missing implicit_default_profile_signals. "
                "Legacy studies cannot distinguish automatic Default assignments "
                "from explicit Default choices; restored Default mappings were "
                "treated as explicit."
            )

        try:
            profiles, signal_map = profiles_from_dict(
                {
                    **data,
                    "detection_profiles": sanitised_profiles,
                    "signal_profile_map": sanitised_signal_map,
                }
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise StudyStateLoadError(
                f"detection_profiles is invalid: {exc}"
            ) from exc

        if "qc_config" not in data:
            raise StudyStateLoadError(
                "Saved analysis state is missing qc_config. Analysis-state "
                "replay is blocked because the original QC settings cannot be "
                "reconstructed safely."
            )
        else:
            qc_cfg = data.get("qc_config")
            if not isinstance(qc_cfg, dict):
                raise StudyStateLoadError(
                    "Saved qc_config is not an object. Analysis-state replay "
                    "is blocked because substituting factory QC settings would "
                    "change the scientific configuration."
                )
            try:
                qc_config = QCConfig.from_dict(qc_cfg)
            except (KeyError, TypeError, ValueError) as exc:
                raise StudyStateLoadError(
                    "Saved qc_config is invalid. Analysis-state replay is "
                    "blocked because substituting factory QC settings would "
                    f"change the scientific configuration: {exc}"
                ) from exc

        if "segment_config" not in data:
            raise StudyStateLoadError(
                "Saved analysis state is missing segment_config. "
                "Analysis-state replay is blocked because the original "
                "segment settings cannot be reconstructed safely."
            )
        else:
            seg_cfg = data.get("segment_config")
            if not isinstance(seg_cfg, dict):
                raise StudyStateLoadError(
                    "Saved segment_config is not an object. Analysis-state "
                    "replay is blocked because substituting factory segment "
                    "settings would change the scientific configuration."
                )
            try:
                segment_config = SegmentConfig.from_dict(seg_cfg)
            except (KeyError, TypeError, ValueError) as exc:
                raise StudyStateLoadError(
                    "Saved segment_config is invalid. Analysis-state replay "
                    "is blocked because substituting factory segment settings "
                    f"would change the scientific configuration: {exc}"
                ) from exc

        # Missing means the historical recording-scope behavior.  Once the
        # key exists, replay is strict because changing it changes numbers.
        segment_processing_config = SegmentProcessingConfig()
        processing_cfg = data.get("segment_processing_config")
        if processing_cfg is not None:
            if not isinstance(processing_cfg, dict):
                raise StudyStateLoadError(
                    "Saved segment_processing_config is not an object. "
                    "Analysis-state replay is blocked because processing "
                    "scope cannot be inferred safely."
                )
            try:
                segment_processing_config = (
                    SegmentProcessingConfig.from_dict(processing_cfg)
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise StudyStateLoadError(
                    "Saved segment_processing_config is invalid. "
                    "Analysis-state replay is blocked because substituting "
                    f"recording-scope behavior could change results: {exc}"
                ) from exc

        # Segment source configuration (cross-device alignment)
        segment_source_config = None
        seg_src_raw = data.get("segment_source_config")
        if seg_src_raw is not None and isinstance(seg_src_raw, dict):
            try:
                from nova_services.segment_source import SegmentSourceConfig
                segment_source_config = SegmentSourceConfig.from_dict(seg_src_raw)
            except (KeyError, TypeError, ValueError) as exc:
                warnings.append(
                    f"Saved segment_source_config is invalid ({exc}). "
                    "Source configuration was reset during restore."
                )

        segment_store, segment_warnings = cls._restore_segment_store_from_study_data(
            data
        )
        warnings.extend(segment_warnings)

        # Restore per-recording segment source configs
        per_recording_segment_source_config: dict[str, Any] = {}
        raw_per_rec_src = data.get("per_recording_segment_source_config")
        if raw_per_rec_src and isinstance(raw_per_rec_src, dict):
            from nova_services.segment_source import SegmentSourceConfig as _SSC
            for rid, cfg_dict in raw_per_rec_src.items():
                if isinstance(cfg_dict, dict):
                    try:
                        per_recording_segment_source_config[str(rid)] = _SSC.from_dict(cfg_dict)
                    except (KeyError, TypeError, ValueError) as exc:
                        warnings.append(
                            f"Per-recording segment_source_config for "
                            f"{rid!r} is invalid ({exc}). Dropped."
                        )

        recording_review, review_warnings = _sanitize_review_map(
            data.get("recording_review", {}),
            field_name="recording_review",
        )
        warnings.extend(review_warnings)

        session_signal_reviews, signal_review_warnings = _sanitize_nested_review_map(
            data.get("session_signal_reviews", {}),
            field_name="session_signal_reviews",
        )
        warnings.extend(signal_review_warnings)

        segment_signal_reviews, segment_review_warnings = (
            normalise_segment_signal_reviews(
                data.get("segment_signal_reviews", {}),
                field_name="segment_signal_reviews",
            )
        )
        warnings.extend(segment_review_warnings)

        user_exclusion_regions, user_exclusion_warnings = (
            normalise_recording_user_exclusion_regions(
                data.get("user_exclusion_regions", {}),
                field_name="user_exclusion_regions",
            )
        )
        warnings.extend(user_exclusion_warnings)

        study_selected_signals, selected_signal_warnings = _sanitize_string_list(
            data.get("study_selected_signals"),
            field_name="study_selected_signals",
            none_allowed=True,
        )
        warnings.extend(selected_signal_warnings)

        all_study_signals, all_signal_warnings = _sanitize_string_list(
            data.get("all_study_signals", []),
            field_name="all_study_signals",
        )
        warnings.extend(all_signal_warnings)

        per_recording_signal_inventory, inventory_warnings = (
            _sanitize_nested_string_list_map(
                data.get("per_recording_signal_inventory", {}),
                field_name="per_recording_signal_inventory",
            )
        )
        warnings.extend(inventory_warnings)
        per_recording_tier1_signal_inventory, tier1_inventory_warnings = (
            _sanitize_nested_string_list_map(
                data.get("per_recording_tier1_signal_inventory", {}),
                field_name="per_recording_tier1_signal_inventory",
            )
        )
        warnings.extend(tier1_inventory_warnings)

        export_parameters, export_parameter_warnings = _sanitize_string_set(
            data.get("export_parameters"),
            field_name="export_parameters",
        )
        warnings.extend(export_parameter_warnings)

        export_signal_parameters, export_signal_parameter_warnings = (
            _sanitize_string_set_map(
                data.get("export_signal_parameters"),
                field_name="export_signal_parameters",
            )
        )
        warnings.extend(export_signal_parameter_warnings)

        export_dialog_options, export_dialog_option_warnings = (
            _sanitize_export_dialog_options(
                data.get("export_dialog_options"),
                field_name="export_dialog_options",
            )
        )
        warnings.extend(export_dialog_option_warnings)

        has_persisted_study_signal_state = (
            bool(all_study_signals)
            or bool(study_selected_signals)
            or bool(export_signal_parameters)
        )
        raw_inventory_value = data.get("per_recording_signal_inventory")
        inventory_missing = "per_recording_signal_inventory" not in data
        inventory_invalid = (
            "per_recording_signal_inventory" in data
            and raw_inventory_value is not None
            and not isinstance(raw_inventory_value, dict)
        )
        if has_persisted_study_signal_state and (inventory_missing or inventory_invalid):
            if inventory_missing:
                warnings.append(
                    "Saved analysis state is missing per_recording_signal_inventory while study-wide signal state was present. "
                    "Study-wide signal inventory, selection, and per-signal export filters were reset during restore and will rebuild as recordings are loaded."
                )
            else:
                warnings.append(
                    "Saved per_recording_signal_inventory is invalid while study-wide signal state was present. "
                    "Study-wide signal inventory, selection, and per-signal export filters were reset during restore and will rebuild as recordings are loaded."
                )
            all_study_signals = []
            study_selected_signals = None
            export_signal_parameters = None

        active_recording = data.get("active_recording", "")
        if not isinstance(active_recording, str):
            active_recording = ""
            warnings.append(
                "Saved active_recording is invalid. No active recording was restored."
            )

        active_signal = data.get("active_signal", "")
        if not isinstance(active_signal, str):
            active_signal = ""
            warnings.append(
                "Saved active_signal is invalid. No active signal was restored."
            )

        recordings_with_manual_edits, manual_edit_warnings = _sanitize_string_set(
            data.get("recordings_with_manual_edits", []),
            field_name="recordings_with_manual_edits",
        )
        warnings.extend(manual_edit_warnings)
        if recordings_with_manual_edits is None:
            recordings_with_manual_edits = set()

        raw_per_recording_qc = data.get("per_recording_qc", {})
        if raw_per_recording_qc is None:
            raw_per_recording_qc = {}
        per_recording_qc: Dict[str, Dict[str, Any]] = {}
        if not isinstance(raw_per_recording_qc, dict):
            warnings.append(
                "Saved per_recording_qc is not an object. Per-recording QC state was reset during restore."
            )
        else:
            for recording_id, qc_value in raw_per_recording_qc.items():
                if not isinstance(qc_value, dict):
                    warnings.append(
                        f"Saved per_recording_qc[{recording_id!r}] is not an object and was skipped during restore."
                    )
                    continue
                per_recording_qc[str(recording_id)] = _restore_study_qc_results(
                    qc_value,
                    recording_id=str(recording_id),
                    warnings=warnings,
                )

        per_recording_active_signal, active_signal_warnings = _sanitize_string_value_map(
            data.get("per_recording_active_signal", {}),
            field_name="per_recording_active_signal",
        )
        warnings.extend(active_signal_warnings)

        stage = data.get("pipeline_stage", DesktopStage.UPLOAD)
        if stage == "QA":
            diag.event("study.restore_legacy_stage_coerced", {
                "from": "QA",
                "to": DesktopStage.QC,
            }, level="warn")
            stage = DesktopStage.QC
            warnings.append(
                "Saved pipeline_stage used legacy value 'QA'. It was restored "
                "as 'QC' because QC evidence is now part of the merged signal "
                "review workflow."
            )
        if not isinstance(stage, str) or stage not in ALLOWED_TRANSITIONS:
            stage = DesktopStage.UPLOAD
            warnings.append(
                "Saved pipeline_stage is invalid. The analysis stage was reset to UPLOAD during restore."
            )

        # Study-wide Tier 1 config
        raw_tier1_config = data.get("tier1_config")
        tier1_config: Dict[str, Any] | None = None
        study_default_tier1_config = Tier1Config()
        if raw_tier1_config is not None:
            if isinstance(raw_tier1_config, dict):
                try:
                    study_default_tier1_config = Tier1Config.from_dict(
                        raw_tier1_config,
                    )
                    tier1_config = raw_tier1_config
                except (ValueError, KeyError, TypeError) as exc:
                    raise StudyStateLoadError(
                        "Saved tier1_config is invalid. Analysis-state replay "
                        "is blocked because substituting factory Tier 1 "
                        f"settings would change raw-signal processing: {exc}"
                    ) from exc
            else:
                raise StudyStateLoadError(
                    "Saved tier1_config is not an object. Analysis-state "
                    "replay is blocked because substituting factory Tier 1 "
                    "settings would change raw-signal processing."
                )

        # Per-recording Tier 1 config overrides
        raw_per_rec_tier1 = data.get("per_recording_tier1_config", {})
        per_recording_tier1_config: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_per_rec_tier1, dict):
            (
                per_recording_tier1_config,
                invalid_per_recording_tier1_config,
                redundant_per_recording_tier1_config,
            ) = cls._normalize_per_recording_tier1_config_payloads(
                raw_per_rec_tier1,
                study_default_config=study_default_tier1_config,
            )
            if invalid_per_recording_tier1_config:
                preview = "; ".join(
                    f"{rid!r}: {reason}"
                    for rid, reason in list(
                        invalid_per_recording_tier1_config.items()
                    )[:5]
                )
                if len(invalid_per_recording_tier1_config) > 5:
                    preview += (
                        f"; +{len(invalid_per_recording_tier1_config) - 5} more"
                    )
                raise StudyStateLoadError(
                    "Saved per_recording_tier1_config contains invalid "
                    "overrides. Analysis-state replay is blocked because "
                    "dropping an override would change raw-signal processing: "
                    + preview
                )
            if redundant_per_recording_tier1_config:
                preview = ", ".join(redundant_per_recording_tier1_config[:5])
                if len(redundant_per_recording_tier1_config) > 5:
                    preview += (
                        f", +{len(redundant_per_recording_tier1_config) - 5} more"
                    )
                warnings.append(
                    "Saved per_recording_tier1_config entries matching the "
                    f"study default were normalized away during restore: {preview}."
                )
        else:
            raise StudyStateLoadError(
                "Saved per_recording_tier1_config is not an object. "
                "Analysis-state replay is blocked because discarding the "
                "recording overrides would change raw-signal processing."
            )

        # Tier 1 settings provenance
        raw_tier1_prov = data.get("tier1_settings_provenance", {})
        if not isinstance(raw_tier1_prov, dict):
            raise StudyStateLoadError(
                "Saved tier1_settings_provenance is not an object. "
                "Analysis-state replay is blocked because discarding method "
                "provenance would make existing Tier 1 results unauditable."
            )
        (
            tier1_settings_provenance,
            invalid_tier1_settings_provenance,
        ) = cls._normalize_tier1_provenance_payloads(raw_tier1_prov)
        if invalid_tier1_settings_provenance:
            preview = "; ".join(
                f"{rid!r}: {reason}"
                for rid, reason in list(
                    invalid_tier1_settings_provenance.items()
                )[:5]
            )
            if len(invalid_tier1_settings_provenance) > 5:
                preview += (
                    f"; +{len(invalid_tier1_settings_provenance) - 5} more"
                )
            raise StudyStateLoadError(
                "Saved tier1_settings_provenance contains invalid entries. "
                "Analysis-state replay is blocked because discarding method "
                "provenance would make existing Tier 1 results unauditable: "
                + preview
            )

        for recording_id, prov_payload in list(tier1_settings_provenance.items()):
            try:
                provenance = Tier1SettingsProvenance.from_dict(prov_payload)
            except (KeyError, TypeError, ValueError) as exc:
                warnings.append(
                    f"Saved tier1_settings_provenance[{recording_id!r}] could "
                    f"not be parsed while rebuilding the signal inventory "
                    f"({exc}). Inventory for that recording was not restored."
                )
                continue

            processed_raw_signal_ids = []
            seen_raw_signal_ids: set[str] = set()
            for item in getattr(provenance, "processed_raw_signal_ids", []):
                signal_id = str(item or "").strip()
                if not signal_id or signal_id in seen_raw_signal_ids:
                    continue
                processed_raw_signal_ids.append(signal_id)
                seen_raw_signal_ids.add(signal_id)
            if (
                recording_id not in per_recording_tier1_signal_inventory
                and processed_raw_signal_ids
            ):
                per_recording_tier1_signal_inventory[recording_id] = (
                    processed_raw_signal_ids
                )
                repair_notes.append(
                    "Recovered missing Tier 1 raw-signal inventory for "
                    f"recording {recording_id!r} from saved provenance."
                )
                diag.event(
                    "tier1.restore_inventory_from_provenance",
                    {
                        "recording_id": recording_id,
                        "raw_signal_ids": processed_raw_signal_ids,
                    },
                    level="warn",
                )

            if recording_id in per_recording_tier1_config:
                continue
            if bool(getattr(provenance, "uses_default", True)):
                continue
            effective_payload = getattr(provenance, "effective_config", None)
            if not isinstance(effective_payload, dict):
                continue
            try:
                effective_config = Tier1Config.from_dict(effective_payload)
            except (ValueError, KeyError, TypeError) as exc:
                warnings.append(
                    "Saved Tier 1 provenance for recording "
                    f"{recording_id!r} had non-default settings, but its "
                    f"effective_config could not be restored ({exc})."
                )
                continue
            if not effective_config.diff_from(study_default_tier1_config):
                continue
            per_recording_tier1_config[recording_id] = (
                effective_config.to_dict()
            )
            repair_notes.append(
                "Recovered missing per-recording Tier 1 config for "
                f"recording {recording_id!r} from saved provenance."
            )
            diag.event(
                "tier1.restore_config_from_provenance",
                {
                    "recording_id": recording_id,
                    "config_hash": effective_config.compute_hash(),
                    "diff_from_default": effective_config.diff_from(
                        study_default_tier1_config,
                    ),
                },
                level="warn",
            )

        # Tier 1 manual peak edits
        from nova_services.tier1_edits import Tier1EditsStore
        raw_tier1_edits = data.get("tier1_manual_edits", {})
        tier1_manual_edits: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_tier1_edits, dict):
            for rid, channels in raw_tier1_edits.items():
                recording_id = str(rid).strip()
                if not recording_id:
                    warnings.append(
                        "Saved tier1_manual_edits contains an empty recording "
                        "id. Edits for that recording were discarded."
                    )
                    continue
                if not isinstance(channels, dict):
                    warnings.append(
                        f"Saved tier1_manual_edits[{rid!r}] is not an object. "
                        "Edits for that recording were discarded."
                    )
                    continue
                restored_channels: Dict[str, Any] = {}
                for sig_id, store_dict in channels.items():
                    signal_name = str(sig_id).strip()
                    if not signal_name:
                        warnings.append(
                            f"Saved tier1_manual_edits[{rid!r}] contains an "
                            "empty signal id. Edits discarded."
                        )
                        continue
                    if not isinstance(store_dict, dict):
                        warnings.append(
                            f"Saved tier1_manual_edits[{rid!r}][{sig_id!r}] "
                            "is not an object. Edits discarded."
                        )
                        continue
                    try:
                        store = Tier1EditsStore.from_dict(store_dict)
                        if str(store.signal_id or "").strip() != signal_name:
                            warnings.append(
                                f"Saved tier1_manual_edits[{rid!r}][{sig_id!r}] "
                                "has a signal_id mismatch. Edits discarded."
                            )
                            continue
                        restored_channels[signal_name] = store
                    except (KeyError, TypeError, ValueError) as exc:
                        warnings.append(
                            f"Saved tier1_manual_edits[{rid!r}][{sig_id!r}] "
                            f"is invalid ({exc}). Edits discarded."
                        )
                if restored_channels:
                    tier1_manual_edits[recording_id] = restored_channels
        elif raw_tier1_edits:
            warnings.append(
                "Saved tier1_manual_edits is not an object. "
                "All Tier 1 manual edits were discarded."
            )

        return {
            "profiles": profiles,
            "signal_map": signal_map,
            "implicit_default_profile_signals": implicit_default_profile_signals,
            "recording_review": recording_review,
            "session_signal_reviews": session_signal_reviews,
            "segment_signal_reviews": segment_signal_reviews,
            "user_exclusion_regions": user_exclusion_regions,
            "study_selected_signals": study_selected_signals,
            "all_study_signals": all_study_signals,
            "per_recording_signal_inventory": per_recording_signal_inventory,
            "per_recording_tier1_signal_inventory": (
                per_recording_tier1_signal_inventory
            ),
            "export_parameters": export_parameters,
            "export_signal_parameters": export_signal_parameters,
            "export_dialog_options": export_dialog_options,
            "qc_config": qc_config,
            "segment_config": segment_config,
            "segment_processing_config": segment_processing_config,
            "segment_source_config": segment_source_config,
            "per_recording_segment_source_config": per_recording_segment_source_config,
            "segment_store": segment_store,
            "active_recording": active_recording,
            "active_signal": active_signal,
            "recordings_with_manual_edits": recordings_with_manual_edits,
            "per_recording_qc": per_recording_qc,
            "per_recording_active_signal": per_recording_active_signal,
            "per_recording_tier1_config": per_recording_tier1_config,
            "tier1_settings_provenance": tier1_settings_provenance,
            "tier1_config": tier1_config,
            "tier1_manual_edits": tier1_manual_edits,
            "pipeline_stage": stage,
            "warnings": warnings,
            "repair_notes": repair_notes,
        }

    @classmethod
    def validate_study_dict(cls, data: Dict[str, Any]) -> List[str]:
        """Validate persisted study analysis state."""

        prepared = cls._prepare_study_restore_payload(data)
        return list(prepared.get("warnings", []))

    @staticmethod
    def _normalize_per_recording_tier1_config_payloads(
        raw_overrides: Dict[str, Any],
        *,
        study_default_config: Tier1Config,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[str]]:
        """Validate and canonicalize persisted per-recording Tier 1 overrides."""
        normalized: Dict[str, Dict[str, Any]] = {}
        invalid: Dict[str, str] = {}
        redundant: List[str] = []

        for rid, cfg_dict in dict(raw_overrides).items():
            raw_recording_id = str(rid)
            recording_id = raw_recording_id.strip()
            if not recording_id:
                invalid[raw_recording_id or "<empty>"] = "empty recording_id"
                continue
            if not isinstance(cfg_dict, dict):
                invalid[raw_recording_id] = (
                    f"unexpected type {type(cfg_dict).__name__}"
                )
                continue

            try:
                config = Tier1Config.from_dict(cfg_dict)
            except (ValueError, KeyError, TypeError) as exc:
                invalid[raw_recording_id] = str(exc)
                continue

            if recording_id in normalized:
                invalid[raw_recording_id] = (
                    f"normalized recording_id collision ({recording_id!r})"
                )
                continue

            if config.diff_from(study_default_config):
                normalized[recording_id] = copy.deepcopy(cfg_dict)
            else:
                redundant.append(recording_id)

        return normalized, invalid, sorted(redundant)

    @staticmethod
    def _normalize_tier1_provenance_payloads(
        raw_provenance: Dict[str, Any],
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
        """Validate and canonicalize persisted Tier 1 provenance payloads."""
        normalized: Dict[str, Dict[str, Any]] = {}
        invalid: Dict[str, str] = {}

        for rid, payload in dict(raw_provenance).items():
            raw_recording_id = str(rid)
            recording_id = raw_recording_id.strip()
            if not recording_id:
                invalid[raw_recording_id or "<empty>"] = "empty recording_id"
                continue
            if not isinstance(payload, dict):
                invalid[raw_recording_id] = (
                    f"unexpected type {type(payload).__name__}"
                )
                continue

            try:
                provenance = Tier1SettingsProvenance.from_dict(payload)
            except (KeyError, TypeError, ValueError) as exc:
                invalid[raw_recording_id] = str(exc)
                continue

            if str(provenance.recording_id or "").strip() != recording_id:
                invalid[raw_recording_id] = (
                    f"recording_id mismatch ({provenance.recording_id!r})"
                )
                continue

            if recording_id in normalized:
                invalid[raw_recording_id] = (
                    f"normalized recording_id collision ({recording_id!r})"
                )
                continue

            normalized[recording_id] = provenance.to_dict()

        return normalized, invalid

    @staticmethod
    def _serialize_tier1_manual_edits_payloads(
        raw_tier1_edits: Dict[str, Any],
    ) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[str]]:
        """Serialize Tier 1 manual edits while dropping corrupted runtime state."""
        from nova_services.tier1_edits import Tier1EditsStore

        serialized: Dict[str, Dict[str, Dict[str, Any]]] = {}
        warnings: List[str] = []

        for rid, channels in dict(raw_tier1_edits).items():
            raw_recording_id = str(rid)
            recording_id = raw_recording_id.strip()
            if not recording_id:
                warnings.append(
                    "tier1_manual_edits contains an empty recording_id during "
                    "serialization; excluding corrupted recording edits from "
                    "study save."
                )
                continue
            if not isinstance(channels, dict):
                warnings.append(
                    f"tier1_manual_edits[{raw_recording_id!r}] has unexpected type "
                    f"{type(channels).__name__} during serialization; "
                    "excluding corrupted recording edits from study save."
                )
                continue

            if recording_id in serialized:
                warnings.append(
                    f"tier1_manual_edits[{raw_recording_id!r}] collides with "
                    f"an existing normalized recording_id ({recording_id!r}) "
                    "during serialization; excluding corrupted recording edits "
                    "from study save."
                )
                continue

            serialized_channels: Dict[str, Dict[str, Any]] = {}
            for sig_id, store in channels.items():
                raw_signal_id = str(sig_id)
                signal_id = raw_signal_id.strip()
                if not signal_id:
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}] contains an "
                        "empty signal_id during serialization; excluding "
                        "corrupted channel edits from study save."
                    )
                    continue
                if not isinstance(store, Tier1EditsStore):
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}][{raw_signal_id!r}] has "
                        f"unexpected type {type(store).__name__} during "
                        "serialization; excluding corrupted channel edits from "
                        "study save."
                    )
                    continue
                if str(store.signal_id or "").strip() != signal_id:
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}][{raw_signal_id!r}] "
                        f"signal_id mismatch ({store.signal_id!r}) during "
                        "serialization; excluding corrupted channel edits from "
                        "study save."
                    )
                    continue
                if not store.has_edits:
                    continue
                try:
                    payload = store.to_dict()
                    restored = Tier1EditsStore.from_dict(payload)
                except (KeyError, TypeError, ValueError, AttributeError) as exc:
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}][{raw_signal_id!r}] "
                        f"is invalid ({exc}) during serialization; excluding "
                        "corrupted channel edits from study save."
                    )
                    continue
                if str(restored.signal_id or "").strip() != signal_id:
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}][{raw_signal_id!r}] "
                        f"serialized signal_id mismatch ({restored.signal_id!r}) "
                        "during serialization; excluding corrupted channel edits "
                        "from study save."
                    )
                    continue
                if signal_id in serialized_channels:
                    warnings.append(
                        f"tier1_manual_edits[{raw_recording_id!r}][{raw_signal_id!r}] "
                        f"collides with an existing normalized signal_id "
                        f"({signal_id!r}) during serialization; excluding "
                        "corrupted channel edits from study save."
                    )
                    continue
                serialized_channels[signal_id] = payload

            if serialized_channels:
                serialized[recording_id] = serialized_channels

        return serialized, warnings

    def to_study_dict(self) -> Dict[str, Any]:
        """Serialise persistable state to a plain dict for study save."""
        with self._lock:
            return self._to_study_dict_unlocked()

    def _to_study_dict_unlocked(self) -> Dict[str, Any]:
        """Inner serialisation (caller must hold self._lock)."""
        qc_store = {
            sk: _clone_qc_results(qc)
            for sk, qc in self._per_recording_qc.items()
            if qc
        }
        if self._active_recording and self._qc_results:
            qc_store[self._active_recording] = _clone_qc_results(self._qc_results)

        burden_store = {
            rid: _clone_burden_stats(stats)
            for rid, stats in self._per_recording_burden_stats.items()
            if stats
        }
        if self._active_recording and self._burden_stats:
            burden_store[self._active_recording] = _clone_burden_stats(
                self._burden_stats,
            )

        # The live ``segment_defs`` are only stashed into the per-recording
        # store when the recording is switched away from, so serialising the
        # store alone would save stale (or empty) definitions for the recording
        # the user is working on.  Overlay it, exactly as qc/burden do above.
        segment_store_snapshot = {
            sk: list(segs)
            for sk, segs in (self._per_recording_segments or {}).items()
        }
        source_snapshot = dict(getattr(self, "_per_recording_segment_source_config", {}))
        if self._active_recording:
            segment_store_snapshot[self._active_recording] = list(
                self._segment_defs,
            )
            source_snapshot[self._active_recording] = getattr(self, "_segment_source_config", None)

        raw_tier1_config = self._context.get("tier1_config")
        serialized_tier1_config: Dict[str, Any] | None = None
        study_default_tier1_config = Tier1Config()
        if raw_tier1_config is not None:
            if isinstance(raw_tier1_config, dict):
                try:
                    study_default_tier1_config = Tier1Config.from_dict(
                        raw_tier1_config,
                    )
                    serialized_tier1_config = copy.deepcopy(raw_tier1_config)
                except (ValueError, KeyError, TypeError) as exc:
                    raise StudyStateSerializationError(
                        "Study save is blocked because tier1_config is invalid; "
                        "omitting it would change raw-signal processing on "
                        f"replay: {exc}"
                    ) from exc
            else:
                raise StudyStateSerializationError(
                    "Study save is blocked because tier1_config has unexpected "
                    f"type {type(raw_tier1_config).__name__}; omitting it would "
                    "change raw-signal processing on replay."
                )

        (
            serialized_per_recording_tier1_config,
            invalid_per_recording_tier1_config,
            redundant_per_recording_tier1_config,
        ) = self._normalize_per_recording_tier1_config_payloads(
            self._per_recording_tier1_config,
            study_default_config=study_default_tier1_config,
        )
        if invalid_per_recording_tier1_config:
            preview = "; ".join(
                f"{recording_id!r}: {reason}"
                for recording_id, reason in list(
                    invalid_per_recording_tier1_config.items()
                )[:5]
            )
            if len(invalid_per_recording_tier1_config) > 5:
                preview += (
                    f"; +{len(invalid_per_recording_tier1_config) - 5} more"
                )
            raise StudyStateSerializationError(
                "Study save is blocked because per_recording_tier1_config "
                "contains invalid overrides; omitting them would change "
                f"raw-signal processing on replay: {preview}"
            )
        if redundant_per_recording_tier1_config:
            preview = ", ".join(redundant_per_recording_tier1_config[:5])
            if len(redundant_per_recording_tier1_config) > 5:
                preview += f", +{len(redundant_per_recording_tier1_config) - 5} more"
            logger.info(
                "Omitting redundant per-recording Tier 1 override(s) matching "
                "the serialized study default during study save: %s.",
                preview,
            )

        (
            serialized_tier1_settings_provenance,
            invalid_tier1_settings_provenance,
        ) = self._normalize_tier1_provenance_payloads(
            self._tier1_settings_provenance,
        )
        if invalid_tier1_settings_provenance:
            preview = "; ".join(
                f"{recording_id!r}: {reason}"
                for recording_id, reason in list(
                    invalid_tier1_settings_provenance.items()
                )[:5]
            )
            if len(invalid_tier1_settings_provenance) > 5:
                preview += (
                    f"; +{len(invalid_tier1_settings_provenance) - 5} more"
                )
            raise StudyStateSerializationError(
                "Study save is blocked because tier1_settings_provenance "
                "contains invalid entries; omitting them would make retained "
                f"Tier 1 results unauditable: {preview}"
            )

        (
            serialized_tier1_manual_edits,
            tier1_manual_edit_serialization_warnings,
        ) = self._serialize_tier1_manual_edits_payloads(
            getattr(self, "_tier1_edits", {}),
        )
        for warning in tier1_manual_edit_serialization_warnings:
            logger.warning(warning)

        return {
            "pipeline_stage": self._stage,
            **profiles_to_dict(self._detection_profiles, self._signal_profile_map),
            "implicit_default_profile_signals": sorted(
                self.get_implicit_default_profile_signals()
            ),
            "recording_review": dict(self._recording_review),
            "session_signal_reviews": dict(
                self._context.get("session_signal_reviews", {})
            ),
            "segment_signal_reviews": serialise_segment_signal_reviews(
                getattr(self, "_segment_signal_reviews", {})
            ),
            "user_exclusion_regions": serialise_recording_user_exclusion_regions(
                getattr(self, "_user_exclusion_regions", {})
            ) or None,
            "active_recording": self._active_recording,
            "active_signal": self._active_signal,
            "study_selected_signals": (
                list(self._study_selected_signals)
                if self._study_selected_signals is not None
                else None
            ),
            "all_study_signals": list(self._all_study_signals),
            "per_recording_signal_inventory": {
                rid: list(signal_names)
                for rid, signal_names in getattr(
                    self, "_per_recording_signal_inventory", {},
                ).items()
            },
            "per_recording_tier1_signal_inventory": {
                rid: list(signal_names)
                for rid, signal_names in getattr(
                    self, "_per_recording_tier1_signal_inventory", {},
                ).items()
            },
            "export_parameters": (
                sorted(self._export_parameters)
                if self._export_parameters is not None
                else None
            ),
            "export_signal_parameters": (
                {k: sorted(v) for k, v in self._export_signal_parameters.items()}
                if self._export_signal_parameters is not None
                else None
            ),
            "export_dialog_options": dict(
                getattr(self, "_export_dialog_options", {})
            ) or None,
            "qc_config": self._qc_config.to_dict(),
            "segment_config": self._segment_config.to_dict(),
            "segment_processing_config": (
                getattr(
                    self,
                    "_segment_processing_config",
                    SegmentProcessingConfig(),
                ).to_dict()
            ),
            "segment_source_config": (
                getattr(self, "_segment_source_config", None)
                and self._segment_source_config.to_dict()
            ),
            "segment_definitions": segment_store_to_json(
                segment_store_snapshot
            ),
            "per_recording_segment_source_config": {
                rid: cfg.to_dict()
                for rid, cfg in source_snapshot.items()
                if cfg is not None
            } or None,
            "segment_notes": self._collect_all_segment_notes(),
            "recordings_with_manual_edits": sorted(self._recordings_with_manual_edits),
            "per_recording_active_signal": dict(self._per_recording_active_signal),
            "per_recording_qc": qc_store,
            "per_recording_burden_stats": {
                rid: dict(stats)
                for rid, stats in burden_store.items()
                if stats
            } or None,
            "per_recording_tier1_config": serialized_per_recording_tier1_config,
            "tier1_settings_provenance": serialized_tier1_settings_provenance,
            "tier1_config": serialized_tier1_config,
            "tier1_manual_edits": serialized_tier1_manual_edits,
            "per_recording_view_ranges": {
                rid: {
                    sig: list(rng) if isinstance(rng, tuple) else rng
                    for sig, rng in ranges.items()
                }
                for rid, ranges in self._per_recording_view_ranges.items()
                if ranges
            } or None,
            "stale_segment_recordings": sorted(
                str(r) for r in self._context.get("stale_segment_recordings", [])
                if r
            ) or None,
            "stale_qc_recordings": sorted(
                str(r) for r in self._context.get("stale_qc_recordings", [])
                if r
            ) or None,
        }

    def _load_from_study_dict_strict(self, data: Dict[str, Any]) -> List[str]:
        """Strict restore implementation used by load_from_study_dict."""

        prepared = self._prepare_study_restore_payload(data)

        # Detection profiles
        self._detection_profiles = prepared["profiles"]
        self._signal_profile_map = prepared["signal_map"]
        self._implicit_default_profile_signals = set(
            prepared.get("implicit_default_profile_signals", set())
        )
        self._clear_signal_settings_warning_cache()
        self.settings_changed.emit()
        self.detection_profiles_changed.emit()

        # Review statuses
        self._recording_review = prepared["recording_review"]
        self._context["session_signal_reviews"] = prepared["session_signal_reviews"]
        self._segment_signal_reviews = prepared.get("segment_signal_reviews", {})
        self._user_exclusion_regions = prepared.get("user_exclusion_regions", {})

        # Signal selections
        self._study_selected_signals = prepared["study_selected_signals"]
        self._all_study_signals = list(prepared["all_study_signals"])
        self._per_recording_signal_inventory = {
            str(rid): self._normalise_signal_name_list(signal_names)
            for rid, signal_names in prepared.get(
                "per_recording_signal_inventory", {},
            ).items()
        }
        self._per_recording_tier1_signal_inventory = {
            str(rid): self._normalise_signal_name_list(signal_names)
            for rid, signal_names in prepared.get(
                "per_recording_tier1_signal_inventory", {},
            ).items()
        }
        if self._per_recording_signal_inventory:
            self._sync_study_signal_state_from_inventory()
        self.ensure_signals_mapped(self._all_study_signals)

        # Export parameters and persisted configs
        self._export_parameters = prepared["export_parameters"]
        self._export_signal_parameters = prepared["export_signal_parameters"]
        self._export_dialog_options = prepared.get("export_dialog_options", {})
        self._qc_config = prepared["qc_config"]
        self._segment_config = prepared["segment_config"]
        self._segment_processing_config = prepared[
            "segment_processing_config"
        ]
        self._segment_source_config = prepared.get("segment_source_config")
        self._context["restore_warnings"] = list(prepared.get("warnings", []))
        self._context["restore_repair_notes"] = list(
            prepared.get("repair_notes", []),
        )
        self.settings_changed.emit()
        self.export_parameters_changed.emit()

        # Restore active recording BEFORE segment loading so the correct
        # recording's segments populate _segment_defs.
        active_recording = prepared["active_recording"]
        if active_recording:
            self._active_recording = active_recording
            self.active_recording_changed.emit(active_recording)

        self._per_recording_segments = prepared["segment_store"]
        self._per_recording_segment_source_config = prepared.get(
            "per_recording_segment_source_config", {},
        )

        # Populate current defs and source config from active recording
        active = self._active_recording or CURRENT_SENTINEL
        # Older files could pair current definitions with a clock stashed
        # before the last edit. The explicit live field also records clears.
        if self._segment_source_config is not None or (
            "segment_source_config" in data and data["segment_source_config"] is None
        ):
            self._set_active_segment_source_unlocked(self._segment_source_config)
        else:
            self._segment_source_config = self._per_recording_segment_source_config.get(active)
        seg_list = self._per_recording_segments.get(active, [])
        if seg_list and not isinstance(seg_list, list):
            logger.warning(
                "Segment store[%r] has unexpected type %s; "
                "using empty segments instead of silently coercing.",
                active,
                type(seg_list).__name__,
            )
            seg_list = []
        self._segment_defs = list(seg_list)
        if (
            not self._segment_defs
            and CURRENT_SENTINEL in self._per_recording_segments
        ):
            fallback = self._per_recording_segments[CURRENT_SENTINEL]
            if fallback and not isinstance(fallback, list):
                logger.warning(
                    "Segment store['__current__'] has unexpected type %s; "
                    "using empty segments.",
                    type(fallback).__name__,
                )
                fallback = []
            self._segment_defs = list(fallback)
        self.segment_defs_changed.emit()

        # Segment notes — keyed by "recording_id|segment_id" (composite)
        # or plain "segment_id" (legacy format from before composite keys).
        raw_notes = data.get("segment_notes", {})
        if not isinstance(raw_notes, dict):
            logger.warning(
                "segment_notes has unexpected type %s; using empty dict.",
                type(raw_notes).__name__,
            )
            raw_notes = {}

        # Parse into per-recording dicts.  Composite keys ("rid|sid")
        # are split; plain keys ("sid") are distributed by matching
        # against each recording's segment defs (legacy path).
        scoped: Dict[str, Dict[str, str]] = {}    # rid -> {sid: note}
        unscoped: Dict[str, str] = {}              # sid -> note (legacy)
        for k, v in raw_notes.items():
            if v is None:
                continue
            note = str(v)
            if not note:
                continue
            key = str(k)
            if "|" in key:
                rid, sid = key.split("|", 1)
                scoped.setdefault(rid, {})[sid] = note
            else:
                unscoped[key] = note

        # Distribute unscoped (legacy) notes by matching segment IDs
        # to each recording's segment defs.
        self._per_recording_segment_notes = dict(scoped)
        if unscoped:
            for rid, seg_list in self._per_recording_segments.items():
                if rid in self._per_recording_segment_notes:
                    continue  # scoped notes take precedence
                rec_notes: Dict[str, str] = {}
                for seg in seg_list:
                    seg_id = (
                        getattr(seg, "id", None)
                        or (seg.get("id") if isinstance(seg, dict) else None)
                    )
                    if seg_id and seg_id in unscoped:
                        rec_notes[seg_id] = unscoped[seg_id]
                if rec_notes:
                    self._per_recording_segment_notes[rid] = rec_notes

        # Current session notes: prefer scoped notes for active recording,
        # fall back to unscoped (legacy) flat dict.
        active = self._active_recording or CURRENT_SENTINEL
        if active in self._per_recording_segment_notes:
            self._segment_notes = dict(self._per_recording_segment_notes[active])
        else:
            self._segment_notes = dict(unscoped)

        # Manual edit tracking
        self._recordings_with_manual_edits = set(
            prepared["recordings_with_manual_edits"]
        )

        # Per-recording QC state
        self._per_recording_qc = dict(prepared["per_recording_qc"])

        # Per-recording burden stats (outlier counts / percentages)
        raw_burden = data.get("per_recording_burden_stats")
        if raw_burden is not None:
            if isinstance(raw_burden, dict):
                self._per_recording_burden_stats = {
                    str(rid): _clone_burden_stats(stats)
                    for rid, stats in raw_burden.items()
                    if isinstance(stats, dict) and stats
                }
            else:
                logger.warning(
                    "per_recording_burden_stats has unexpected type %s; "
                    "burden statistics were reset during restore.",
                    type(raw_burden).__name__,
                )

        # Per-recording active signal
        self._per_recording_active_signal = dict(
            prepared["per_recording_active_signal"]
        )

        # Per-recording view ranges (zoom / pan position per signal)
        raw_view_ranges = data.get("per_recording_view_ranges")
        if raw_view_ranges is not None:
            if isinstance(raw_view_ranges, dict):
                restored_ranges: Dict[str, Dict[str, tuple]] = {}
                for rid, ranges in raw_view_ranges.items():
                    if not isinstance(ranges, dict):
                        continue
                    rec_ranges: Dict[str, tuple] = {}
                    for sig, rng in ranges.items():
                        if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                            rec_ranges[str(sig)] = tuple(rng)
                    if rec_ranges:
                        restored_ranges[str(rid)] = rec_ranges
                self._per_recording_view_ranges = restored_ranges
            else:
                logger.warning(
                    "per_recording_view_ranges has unexpected type %s; "
                    "view positions were reset during restore.",
                    type(raw_view_ranges).__name__,
                )

        # Study-wide Tier 1 config
        restored_tier1 = prepared.get("tier1_config")
        if restored_tier1 is not None:
            self._context["tier1_config"] = restored_tier1

        # Per-recording Tier 1 config overrides and provenance
        self._per_recording_tier1_config = dict(
            prepared["per_recording_tier1_config"]
        )
        self._tier1_settings_provenance = dict(
            prepared["tier1_settings_provenance"]
        )

        # Tier 1 manual peak edits (already validated as Tier1EditsStore)
        self._tier1_edits = dict(prepared.get("tier1_manual_edits", {}))
        self._recordings_with_tier1_edits = {
            rid for rid, channels in self._tier1_edits.items()
            if any(s.has_edits for s in channels.values())
        }

        if self._active_recording:
            self._qc_results = _clone_qc_results(
                self._per_recording_qc.get(self._active_recording, {})
            )
            self._burden_stats = _clone_burden_stats(
                self._per_recording_burden_stats.get(self._active_recording, {}),
            )
        else:
            self._qc_results = {}
            self._burden_stats = {}
        self.qc_results_changed.emit()
        self.burden_stats_changed.emit()

        # Active signal (active_recording already restored before segment loading)
        active_signal = prepared["active_signal"]
        if active_signal:
            self._active_signal = active_signal
            self.active_signal_changed.emit(active_signal)

        # Pipeline stage â€" set directly to avoid transition validation
        stage = prepared["pipeline_stage"]
        self._stage = stage
        self.stage_changed.emit(stage)

        # Restore stale segment/QC tracking so warnings survive restarts
        raw_stale_segs = data.get("stale_segment_recordings")
        if isinstance(raw_stale_segs, list):
            self._context["stale_segment_recordings"] = [
                str(r) for r in raw_stale_segs if r
            ]
        raw_stale_qc = data.get("stale_qc_recordings")
        if isinstance(raw_stale_qc, list):
            self._context["stale_qc_recordings"] = [
                str(r) for r in raw_stale_qc if r
            ]

        return list(prepared.get("warnings", []))

    def load_from_study_dict(self, data: Dict[str, Any]) -> List[str]:
        """Restore persistable state from a study dict.

        Emits the relevant signals so that UI components update.
        """
        return self._load_from_study_dict_strict(data)

    def force_stage(self, new_stage: str) -> None:
        """Set the pipeline stage without transition validation.

        Use this only when restoring state from cache/disk where the
        normal transition graph does not apply (e.g. loading a session
        that already has detection results).  Emits :attr:`stage_changed`.
        """
        if new_stage != self._stage:
            logger.debug(
                "force_stage: %s -> %s (bypassing transition validation)",
                self._stage, new_stage,
            )
            self._stage = new_stage
            self.stage_changed.emit(new_stage)

    # â"€â"€ per-recording ephemeral accessors â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€â"€
    # Public API so main_window does not reach into private dicts.

    def get_per_recording_active_signal(self, recording_id: str) -> Optional[str]:
        """Return the last active signal for *recording_id*, or ``None``."""
        return self._per_recording_active_signal.get(recording_id)

    def set_per_recording_active_signal(self, recording_id: str, signal_name: str) -> None:
        """Store the active signal for *recording_id*."""
        self._per_recording_active_signal[recording_id] = signal_name
        self.study_dirty.emit()

    def set_per_recording_undo(self, recording_id: str, stack: List[Dict[str, Any]]) -> None:
        """Store the undo stack for *recording_id*."""
        self._per_recording_undo[recording_id] = stack

    def set_per_recording_redo(self, recording_id: str, stack: List[Dict[str, Any]]) -> None:
        """Store the redo stack for *recording_id*."""
        self._per_recording_redo[recording_id] = stack

    def get_per_recording_undo(self, recording_id: str, default: Optional[List] = None) -> List:
        """Return the undo stack for *recording_id*."""
        return self._per_recording_undo.get(recording_id, default if default is not None else [])

    def get_per_recording_redo(self, recording_id: str, default: Optional[List] = None) -> List:
        """Return the redo stack for *recording_id*."""
        return self._per_recording_redo.get(recording_id, default if default is not None else [])

    def clear_per_recording_undo_redo(self, recording_id: str) -> None:
        """Remove stashed undo/redo and stale per-recording state for *recording_id* (e.g. after re-detection)."""
        self._per_recording_undo.pop(recording_id, None)
        self._per_recording_redo.pop(recording_id, None)
        self._per_recording_qc.pop(recording_id, None)
        self._per_recording_segments.pop(recording_id, None)
        self._segment_signal_reviews.pop(recording_id, None)
        self._per_recording_burden_stats.pop(recording_id, None)

    def clear_recording_manual_edit_history(self, recording_id: str) -> None:
        """Clear Tier 2 manual edit history for one recording."""
        recording_id = str(recording_id or "").strip()
        if not recording_id:
            return

        changed = False
        if self._active_recording == recording_id:
            if self._manual_edits_undo or self._manual_edits_redo:
                self._manual_edits_undo = []
                self._manual_edits_redo = []
                changed = True

        if recording_id in self._per_recording_undo:
            self._per_recording_undo.pop(recording_id, None)
            changed = True
        if recording_id in self._per_recording_redo:
            self._per_recording_redo.pop(recording_id, None)
            changed = True
        if recording_id in self._recordings_with_manual_edits:
            self._recordings_with_manual_edits.discard(recording_id)
            changed = True

        if changed:
            self.manual_history_changed.emit()
            self.study_dirty.emit()

    def set_per_recording_qc(self, recording_id: str, qc: Dict[str, Any]) -> None:
        """Store QC results for *recording_id*."""
        context = f"recording {recording_id!r} QC"
        shape_error = _live_qc_results_shape_error(qc)
        if shape_error:
            logger.warning("Rejected %s assignment: %s", context, shape_error)
            diag.event("qc.results_rejected", {
                "context": context,
                "recording_id": str(recording_id),
                "error": shape_error,
            }, level="warn")
            self._per_recording_qc[recording_id] = {}
        else:
            self._per_recording_qc[recording_id] = _normalise_live_qc_results(
                qc,
                context=context,
            )
        self.study_dirty.emit()

    def get_per_recording_qc(self, recording_id: str, default: Optional[Dict] = None) -> Dict:
        """Return QC results for *recording_id*."""
        if recording_id in self._per_recording_qc:
            return _clone_qc_results(self._per_recording_qc[recording_id])
        return _clone_qc_results(default if default is not None else {})

    def set_per_recording_view_ranges(self, recording_id: str, ranges: Dict[str, tuple]) -> None:
        """Store per-signal view ranges for *recording_id*."""
        self._per_recording_view_ranges[recording_id] = ranges

    def get_per_recording_view_ranges(self, recording_id: str) -> Dict[str, tuple]:
        """Return per-signal view ranges for *recording_id*."""
        return dict(self._per_recording_view_ranges.get(recording_id, {}))

    # ── Per-recording Tier 1 config ────────────────────────────────

    def get_effective_tier1_config(self, recording_id: str) -> Tier1Config:
        """Return the Tier1Config for *recording_id*.

        Returns the per-recording override if one exists, otherwise
        the study-wide default from ``context["tier1_config"]``.
        """
        config, _, _, _ = self._resolve_effective_tier1_config_state(recording_id)
        return config

    def _get_study_default_tier1_config(self) -> Tier1Config:
        """Return the study-wide default Tier1Config."""
        config, _, _ = self._resolve_study_default_tier1_config_state()
        return config

    def _resolve_study_default_tier1_config_state(
        self,
    ) -> Tuple[Tier1Config, str, List[str]]:
        """Return the study-default Tier 1 config plus explicit origin truth."""
        stored = self._context.get("tier1_config")
        fallbacks: List[str] = []
        if stored is not None:
            if isinstance(stored, dict):
                try:
                    return Tier1Config.from_dict(stored), "study_default", fallbacks
                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "Stored study-default Tier1 config is malformed "
                        "(%s); falling back to factory defaults. "
                        "User-configured Tier 1 settings may be lost.",
                        exc,
                    )
                    fallbacks.append("invalid_study_default")
            else:
                logger.warning(
                    "Stored study-default Tier1 config has unexpected "
                    "type %s; falling back to factory defaults.",
                    type(stored).__name__,
                )
                fallbacks.append("invalid_study_default")
        return Tier1Config(), "factory_default", fallbacks

    def _resolve_effective_tier1_config_state(
        self,
        recording_id: str,
    ) -> Tuple[Tier1Config, str, List[str], bool]:
        """Return the effective Tier 1 config plus origin/fallback metadata."""
        rec_id = str(recording_id or "").strip()
        fallbacks: List[str] = []
        has_override = rec_id in self._per_recording_tier1_config

        if has_override:
            override = self._per_recording_tier1_config.get(rec_id)
            if isinstance(override, dict):
                try:
                    return (
                        Tier1Config.from_dict(override),
                        "recording_override",
                        fallbacks,
                        True,
                    )
                except (ValueError, KeyError):
                    logger.warning(
                        "Invalid per-recording Tier1 config for '%s'; "
                        "falling back to study default.",
                        rec_id,
                    )
                    fallbacks.append("invalid_recording_override")
            elif override is None:
                logger.warning(
                    "Per-recording Tier1 config for '%s' is null; "
                    "falling back to study default.",
                    rec_id,
                )
                fallbacks.append("invalid_recording_override")
            else:
                logger.warning(
                    "Per-recording Tier1 config for '%s' has unexpected "
                    "type %s; falling back to study default.",
                    rec_id,
                    type(override).__name__,
                )
                fallbacks.append("invalid_recording_override")

        if not has_override:
            raw_provenance = self._tier1_settings_provenance.get(rec_id)
            if isinstance(raw_provenance, dict):
                try:
                    provenance = Tier1SettingsProvenance.from_dict(raw_provenance)
                    if (
                        not provenance.uses_default
                        and isinstance(provenance.effective_config, dict)
                    ):
                        return (
                            Tier1Config.from_dict(provenance.effective_config),
                            "recording_provenance",
                            fallbacks
                            + ["recording_override_restored_from_provenance"],
                            False,
                        )
                except (TypeError, ValueError, KeyError) as exc:
                    logger.warning(
                        "Tier1 provenance for '%s' could not provide an "
                        "effective config fallback: %s",
                        rec_id,
                        exc,
                    )
                    fallbacks.append("invalid_recording_provenance")

        study_default, study_origin, study_fallbacks = (
            self._resolve_study_default_tier1_config_state()
        )
        combined_fallbacks = fallbacks + [
            item for item in study_fallbacks if item not in fallbacks
        ]
        return study_default, study_origin, combined_fallbacks, has_override

    def _build_tier1_manual_edit_summary(
        self,
        recording_id: str,
    ) -> Dict[str, Dict[str, int]]:
        """Return a per-signal summary of manual Tier 1 peak edits."""
        rid = str(recording_id or "").strip()
        if not rid:
            return {}

        channel_map = self._tier1_edits.get(rid, {})
        if not isinstance(channel_map, dict):
            logger.warning(
                "Tier 1 edits for recording '%s' have unexpected type %s; "
                "summary omitted from processing snapshot.",
                rid,
                type(channel_map).__name__,
            )
            return {}

        inventory_state, current_signal_ids = (
            self._resolve_recording_tier1_inventory_scope(rid)
        )
        if inventory_state == "empty":
            if channel_map:
                logger.warning(
                    "Tier 1 edit summary for recording '%s' omitted because "
                    "current Tier 1 raw-signal inventory is empty.",
                    rid,
                )
            return {}

        summary: Dict[str, Dict[str, int]] = {}
        for signal_id, store in channel_map.items():
            signal_name = str(signal_id or "").strip()
            if not signal_name:
                continue
            valid_store = self._validate_tier1_edits_store(
                rid,
                signal_name,
                store,
                failure_suffix="summary omitted from processing snapshot.",
            )
            if valid_store is None or not valid_store.has_edits:
                continue
            if (
                inventory_state == "present"
                and signal_name not in current_signal_ids
            ):
                logger.warning(
                    "Tier 1 edit summary for recording '%s' omitted stale "
                    "signal '%s' because it is absent from the current Tier 1 "
                    "raw-signal inventory.",
                    rid,
                    signal_name,
                )
                continue
            channel_summary = valid_store.summary()
            channel_summary["total_edits"] = int(
                getattr(
                    valid_store,
                    "edit_count",
                    len(getattr(valid_store, "edits", [])),
                ),
            )
            summary[signal_name] = channel_summary
        return summary

    def _collect_tier1_provenance_signal_ids(
        self,
        provenance_payload: Dict[str, Any],
    ) -> List[str]:
        """Return signal IDs referenced by Tier 1 provenance payloads."""
        if not isinstance(provenance_payload, dict):
            return []

        signal_ids: Set[str] = set()
        payloads: List[Any] = [
            provenance_payload.get("per_signal_overrides_used", {}),
        ]
        effective_config = provenance_payload.get("effective_config", {})
        if isinstance(effective_config, dict):
            payloads.append(effective_config.get("per_signal_overrides", {}))
        diff_from_default = provenance_payload.get("diff_from_default", {})
        if isinstance(diff_from_default, dict):
            payloads.append(diff_from_default.get("per_signal_overrides", {}))

        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            signal_ids.update(
                self._normalise_signal_name_list(list(payload.keys())),
            )
        return sorted(signal_ids)

    def _filter_tier1_config_payload_to_signal_ids(
        self,
        config_payload: Dict[str, Any],
        signal_ids: Set[str],
    ) -> Dict[str, Any]:
        """Return a config payload scoped to the provided signal IDs."""
        filtered = copy.deepcopy(config_payload)
        raw_overrides = filtered.get("per_signal_overrides", {})
        if not isinstance(raw_overrides, dict):
            filtered["per_signal_overrides"] = {}
            return filtered
        filtered["per_signal_overrides"] = {
            str(signal_id): dict(overrides)
            for signal_id, overrides in raw_overrides.items()
            if str(signal_id or "").strip() in signal_ids
            and isinstance(overrides, dict)
            and overrides
        }
        return filtered

    def _resolve_tier1_settings_provenance_currentness(
        self,
        recording_id: str,
        provenance_payload: Dict[str, Any],
    ) -> Tuple[bool, str, List[str]]:
        """Return whether persisted Tier 1 provenance matches current scope."""
        inventory_state, current_signal_ids = (
            self._resolve_recording_tier1_inventory_scope(recording_id)
        )
        if inventory_state == "empty":
            return False, "empty_inventory", []
        if inventory_state != "present":
            return True, "", []

        processed_signal_ids = set(
            self._normalise_signal_name_list(
                provenance_payload.get("processed_raw_signal_ids", []),
            ),
        )
        if processed_signal_ids and processed_signal_ids != current_signal_ids:
            mismatch_signal_ids = sorted(
                (processed_signal_ids - current_signal_ids)
                | (current_signal_ids - processed_signal_ids),
            )
            return False, "signal_inventory_mismatch", mismatch_signal_ids

        stale_signal_ids = [
            signal_id
            for signal_id in self._collect_tier1_provenance_signal_ids(
                provenance_payload,
            )
            if signal_id not in current_signal_ids
        ]
        if stale_signal_ids:
            return False, "signal_inventory_mismatch", stale_signal_ids
        return True, "", []

    def build_tier1_processing_snapshot(
        self,
        recording_id: Optional[str] = None,
        *,
        include_manual_edits_payload: bool = False,
    ) -> Dict[str, Any]:
        """Build a JSON-ready Tier 1 truth snapshot for export/AI consumers."""
        target_recording_id = str(
            recording_id
            if recording_id is not None
            else getattr(self, "_active_recording", "")
        ).strip()

        if target_recording_id:
            effective_config, config_origin, fallbacks, has_recording_override = (
                self._resolve_effective_tier1_config_state(target_recording_id)
            )
        else:
            effective_config, config_origin, fallbacks = (
                self._resolve_study_default_tier1_config_state()
            )
            has_recording_override = False

        study_default_config, study_default_origin, study_default_fallbacks = (
            self._resolve_study_default_tier1_config_state()
        )

        effective_config_payload = effective_config.to_dict()
        study_default_payload = study_default_config.to_dict()
        effective_config_hash = effective_config.compute_hash()
        study_default_hash = study_default_config.compute_hash()
        if target_recording_id:
            inventory_state, current_signal_ids = (
                self._resolve_recording_tier1_inventory_scope(target_recording_id)
            )
            if inventory_state in {"present", "empty"}:
                effective_config_payload = (
                    self._filter_tier1_config_payload_to_signal_ids(
                        effective_config_payload,
                        current_signal_ids,
                    )
                )
                study_default_payload = (
                    self._filter_tier1_config_payload_to_signal_ids(
                        study_default_payload,
                        current_signal_ids,
                    )
                )
                effective_config_hash = Tier1Config.from_dict(
                    effective_config_payload,
                ).compute_hash()
                study_default_hash = Tier1Config.from_dict(
                    study_default_payload,
                ).compute_hash()

        snapshot: Dict[str, Any] = {
            "config_origin": config_origin,
            "fallbacks": list(fallbacks),
            "effective_config": effective_config_payload,
            "config_hash": effective_config_hash,
            "study_default_config": study_default_payload,
            "study_default_hash": study_default_hash,
            "study_default_origin": study_default_origin,
            "study_default_fallbacks": list(study_default_fallbacks),
            "has_recording_override": bool(target_recording_id and has_recording_override),
            "has_settings_provenance": False,
            "has_manual_peak_edits": False,
        }

        if target_recording_id:
            snapshot["recording_id"] = target_recording_id

            provenance = self.get_tier1_provenance(target_recording_id)
            if provenance is not None:
                provenance_payload = provenance.to_dict()
                provenance_is_current, invalid_reason, stale_signal_ids = (
                    self._resolve_tier1_settings_provenance_currentness(
                        target_recording_id,
                        provenance_payload,
                    )
                )
                if provenance_is_current:
                    snapshot["settings_provenance"] = provenance_payload
                    snapshot["has_settings_provenance"] = True
                else:
                    snapshot["settings_provenance_invalid_reason"] = (
                        invalid_reason or "unresolved"
                    )
                    if stale_signal_ids:
                        snapshot["settings_provenance_stale_signal_ids"] = (
                            stale_signal_ids
                        )
                        logger.warning(
                            "Tier1 provenance for recording '%s' omitted from "
                            "processing snapshot because its processed "
                            "raw-signal scope does not match the current "
                            "Tier1 raw-signal inventory: %s.",
                            target_recording_id,
                            ", ".join(stale_signal_ids[:5]),
                        )
                    else:
                        logger.warning(
                            "Tier1 provenance for recording '%s' omitted from "
                            "processing snapshot because current Tier1 "
                            "raw-signal inventory is %s.",
                            target_recording_id,
                            invalid_reason or "unresolved",
                        )

            manual_edit_summary = self._build_tier1_manual_edit_summary(
                target_recording_id,
            )
            if manual_edit_summary:
                snapshot["manual_peak_edit_summary"] = manual_edit_summary
                snapshot["has_manual_peak_edits"] = True

            if include_manual_edits_payload:
                manual_edit_payload = self.build_tier1_manual_edits_export(
                    recording_ids=[target_recording_id],
                ).get(target_recording_id)
                if manual_edit_payload:
                    snapshot["manual_peak_edits"] = manual_edit_payload

        return snapshot

    def has_recording_tier1_override(self, recording_id: str) -> bool:
        """Return ``True`` if *recording_id* has a custom Tier1 config."""
        rid = str(recording_id or "").strip()
        if not rid:
            return False
        return rid in self._per_recording_tier1_config

    def has_effective_recording_tier1_override(self, recording_id: str) -> bool:
        """Return ``True`` when the effective Tier 1 config comes from an override."""
        rid = str(recording_id or "").strip()
        if not rid:
            return False
        _config, origin, _fallbacks, _has_override = (
            self._resolve_effective_tier1_config_state(rid)
        )
        return origin in {"recording_override", "recording_provenance"}

    def set_recording_tier1_config(
        self, recording_id: str, config: Tier1Config,
    ) -> List[str]:
        """Store a per-recording Tier1 config override.

        Returns any per-signal override IDs that were pruned because they do
        not belong to the recording's known Tier 1 raw-signal inventory.
        """
        rid = str(recording_id or "").strip()
        if not rid:
            return []

        config_to_store = config
        inventory_state, current_signal_ids = (
            self._resolve_recording_tier1_inventory_scope(rid)
        )
        pruned_signal_ids: List[str] = []
        if inventory_state in {"present", "empty"} and config.per_signal_overrides:
            pruned_signal_ids = sorted(
                signal_id
                for signal_id in config.per_signal_overrides
                if signal_id not in current_signal_ids
            )
            if pruned_signal_ids:
                filtered_payload = self._filter_tier1_config_payload_to_signal_ids(
                    config.to_dict(),
                    current_signal_ids,
                )
                config_to_store = Tier1Config.from_dict(filtered_payload)
                logger.warning(
                    "Per-recording Tier1 config for '%s' pruned out-of-scope "
                    "per-signal overrides that do not belong to the current "
                    "Tier1 raw-signal inventory: %s.",
                    rid,
                    ", ".join(pruned_signal_ids[:5]),
                )

        study_default = self._get_study_default_tier1_config()
        new_payload = config_to_store.to_dict()
        previous_payload = self._per_recording_tier1_config.get(rid)
        if not config_to_store.diff_from(study_default):
            if self._per_recording_tier1_config.pop(rid, None) is not None:
                self.settings_changed.emit()
                self.study_dirty.emit()
            return pruned_signal_ids

        if previous_payload == new_payload:
            return pruned_signal_ids

        self._per_recording_tier1_config[rid] = new_payload
        self.settings_changed.emit()
        self.study_dirty.emit()
        return pruned_signal_ids

    def set_study_default_tier1_config(
        self,
        config: Tier1Config,
    ) -> Dict[str, Dict[str, Any]]:
        """Store the study-default Tier 1 config and collapse redundant overrides.

        Returns any per-recording override payloads that were removed because
        they now match the new study default exactly. Callers can use the
        returned payloads to restore the prior state if a later invalidation
        step fails.
        """
        new_payload = config.to_dict()
        previous_payload = self._context.get("tier1_config")
        removed_overrides: Dict[str, Dict[str, Any]] = {}

        for recording_id, raw_override in list(self._per_recording_tier1_config.items()):
            if not isinstance(raw_override, dict):
                continue
            try:
                override = Tier1Config.from_dict(raw_override)
            except (TypeError, ValueError, KeyError) as exc:
                logger.warning(
                    "Per-recording Tier 1 override for %r could not be "
                    "parsed (%s); the override was kept as-is and not "
                    "collapsed against the new study default.",
                    recording_id,
                    exc,
                )
                continue
            if override.diff_from(config):
                continue
            removed_overrides[str(recording_id)] = copy.deepcopy(raw_override)
            self._per_recording_tier1_config.pop(recording_id, None)

        if previous_payload == new_payload and not removed_overrides:
            return {}

        self._context["tier1_config"] = new_payload
        if removed_overrides:
            logger.info(
                "Study-default Tier 1 config update collapsed %d redundant "
                "per-recording override(s) that now match the study default.",
                len(removed_overrides),
            )
        self.settings_changed.emit()
        self.study_dirty.emit()
        return removed_overrides

    def restore_study_default_tier1_config_payload(
        self,
        payload: Any,
        *,
        removed_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        """Restore a prior study-default payload plus any pruned overrides."""
        changed = False
        if payload is None:
            if self._context.pop("tier1_config", None) is not None:
                changed = True
        else:
            restored_payload = copy.deepcopy(payload)
            if self._context.get("tier1_config") != restored_payload:
                self._context["tier1_config"] = restored_payload
                changed = True

        for recording_id, raw_override in (removed_overrides or {}).items():
            rid = str(recording_id or "").strip()
            if not rid:
                logger.warning(
                    "Skipped restoring Tier1 override with empty recording id.",
                )
                continue
            restored_override = copy.deepcopy(raw_override)
            if self._per_recording_tier1_config.get(rid) != restored_override:
                self._per_recording_tier1_config[rid] = restored_override
                changed = True

        if changed:
            self.settings_changed.emit()
            self.study_dirty.emit()

    def clear_recording_tier1_config(self, recording_id: str) -> None:
        """Remove the per-recording Tier1 override (revert to study default)."""
        rid = str(recording_id or "").strip()
        if not rid:
            return
        if self._per_recording_tier1_config.pop(rid, None) is not None:
            self.settings_changed.emit()
            self.study_dirty.emit()

    def clear_recording_tier1_provenance(self, recording_id: str) -> bool:
        """Drop stale Tier 1 provenance for one recording."""
        rid = str(recording_id or "").strip()
        if not rid:
            return False
        if self._tier1_settings_provenance.pop(rid, None) is None:
            return False
        self.study_dirty.emit()
        return True

    def clear_study_default_tier1_provenance(
        self,
        authoritative_recording_ids: Optional[Iterable[str]] = None,
    ) -> List[str]:
        """Drop stale provenance for recordings that effectively inherit the study default."""
        if authoritative_recording_ids is None:
            candidate_ids = sorted({
                str(recording_id).strip()
                for recording_id in self._tier1_settings_provenance
                if str(recording_id).strip()
            })
        else:
            candidate_ids = sorted({
                str(recording_id).strip()
                for recording_id in authoritative_recording_ids
                if str(recording_id).strip()
            })

        cleared: List[str] = []
        for recording_id in candidate_ids:
            # Use direct dict membership with validity check.
            # has_effective_recording_tier1_override also returns True for
            # provenance-based virtual overrides, which creates a circular
            # dependency when trying to clear stale provenance after a
            # study-default config change that collapsed a redundant
            # per-recording override.  We only keep provenance when a
            # *valid* per-recording config entry exists in the override dict
            # (i.e. it differs from the study default and was not collapsed).
            raw = self._per_recording_tier1_config.get(recording_id)
            if isinstance(raw, dict):
                try:
                    Tier1Config.from_dict(raw)
                    # Valid override exists — do not clear its provenance
                    continue
                except (TypeError, ValueError, KeyError):
                    pass  # Invalid entry: treat as no override, allow clearing
            if self._tier1_settings_provenance.pop(recording_id, None) is not None:
                cleared.append(recording_id)

        if cleared:
            self.study_dirty.emit()
        return cleared

    def get_all_recording_tier1_overrides(self) -> Dict[str, Dict[str, Any]]:
        """Return a copy of all per-recording Tier1 config overrides."""
        import copy as _copy
        with self._lock:
            return _copy.deepcopy(self._per_recording_tier1_config)

    def get_recording_tier1_override_payload(
        self,
        recording_id: str,
    ) -> Optional[Dict[str, Any]]:
        """Return one per-recording override payload or raise on key corruption."""
        rid = str(recording_id or "").strip()
        if not rid:
            return None

        matches: List[Tuple[str, Any]] = []
        for raw_key, payload in self._per_recording_tier1_config.items():
            key_text = str(raw_key)
            if key_text.strip() == rid:
                matches.append((key_text, payload))

        if not matches:
            return None

        canonical_matches = [
            payload
            for key_text, payload in matches
            if key_text == rid
        ]
        if len(matches) == 1 and len(canonical_matches) == 1:
            return copy.deepcopy(canonical_matches[0])

        key_variants = sorted({key_text for key_text, _payload in matches})
        if len(key_variants) == 1:
            raise ValueError(
                "Per-recording Tier1 override for "
                f"{rid!r} uses non-canonical recording_id key "
                f"{key_variants[0]!r}."
            )
        raise ValueError(
            "Per-recording Tier1 override for "
            f"{rid!r} has multiple normalized key variants: "
            + ", ".join(repr(key) for key in key_variants)
            + "."
        )

    def _deserialize_tier1_provenance_entry(
        self,
        recording_id: str,
        raw: Any,
        *,
        failure_suffix: str,
    ) -> Optional[Tier1SettingsProvenance]:
        """Return a validated Tier 1 provenance entry for one recording."""
        rid = str(recording_id or "").strip()
        if not rid:
            return None
        if not isinstance(raw, dict):
            logger.warning(
                "Corrupted Tier1 provenance for recording '%s' has unexpected "
                "type %s; %s",
                rid,
                type(raw).__name__,
                failure_suffix,
            )
            return None
        try:
            provenance = Tier1SettingsProvenance.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "Corrupted Tier1 provenance for recording '%s' "
                "(%s); %s",
                rid,
                exc,
                failure_suffix,
            )
            return None
        if str(provenance.recording_id or "").strip() != rid:
            logger.warning(
                "Corrupted Tier1 provenance for recording '%s' has "
                "recording_id mismatch (%r); %s",
                rid,
                provenance.recording_id,
                failure_suffix,
            )
            return None
        return provenance

    def record_tier1_provenance(
        self, recording_id: str, provenance: Tier1SettingsProvenance,
    ) -> None:
        """Store the provenance snapshot after Tier 1 runs on a recording."""
        rid = str(recording_id or "").strip()
        if not rid:
            raise ValueError(
                "Tier1 provenance recording_id must not be empty.",
            )
        if str(provenance.recording_id or "").strip() != rid:
            raise ValueError(
                "Tier1 provenance recording_id does not match the target "
                f"recording ({provenance.recording_id!r} != {rid!r}).",
            )
        payload = provenance.to_dict()
        if self._tier1_settings_provenance.get(rid) == payload:
            return
        self._tier1_settings_provenance[rid] = payload
        self.study_dirty.emit()

    def get_tier1_provenance(
        self, recording_id: str,
    ) -> Optional[Tier1SettingsProvenance]:
        """Return the Tier1 provenance for *recording_id*, or ``None``."""
        rid = str(recording_id or "").strip()
        with self._lock:
            raw = self._tier1_settings_provenance.get(rid)
        if raw is None:
            return None
        return self._deserialize_tier1_provenance_entry(
            rid,
            raw,
            failure_suffix="provenance will appear missing.",
        )

    def get_all_tier1_provenance(self) -> Dict[str, Tier1SettingsProvenance]:
        """Return all Tier1 provenance records, keyed by recording_id."""
        with self._lock:
            snapshot = dict(self._tier1_settings_provenance)
        result: Dict[str, Tier1SettingsProvenance] = {}
        for rid, raw in snapshot.items():
            provenance = self._deserialize_tier1_provenance_entry(
                str(rid),
                raw,
                failure_suffix="entry skipped from provenance listing.",
            )
            if provenance is not None:
                result[str(rid)] = provenance
        return result

    def build_tier1_settings_report(
        self,
        recording_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Build a summary report of Tier1 settings for export.

        Returns a dict with:
        - ``study_default``: the study-wide default Tier1Config as dict
        - ``study_default_hash``: SHA-256 hash of the study default
        - ``recordings``: list of per-recording entries, each with:
            - ``recording_id``
            - ``uses_default``: bool
            - ``config_hash``
            - ``diff_from_default``: dict of changed fields (empty if default)
            - ``effective_config``: full config dict
        """
        default_cfg = self._get_study_default_tier1_config()
        report: Dict[str, Any] = {
            "study_default": default_cfg.to_dict(),
            "study_default_hash": default_cfg.compute_hash(),
            "recordings": [],
        }
        allowed_recording_ids: Optional[List[str]] = None
        if recording_ids is not None:
            allowed_recording_ids = sorted({
                str(recording_id).strip()
                for recording_id in recording_ids
                if str(recording_id).strip()
            })
        allowed_recording_id_set = (
            set(allowed_recording_ids) if allowed_recording_ids is not None else None
        )

        tier1_inventory = {
            str(recording_id): self._normalise_signal_name_list(raw_signal_ids)
            for recording_id, raw_signal_ids in getattr(
                self, "_per_recording_tier1_signal_inventory", {}
            ).items()
        }
        if allowed_recording_id_set is not None:
            tier1_inventory = {
                recording_id: raw_signal_ids
                for recording_id, raw_signal_ids in tier1_inventory.items()
                if recording_id in allowed_recording_id_set
            }

        def _inventory_state(recording_id: str) -> str:
            if recording_id not in tier1_inventory:
                return "unknown"
            if tier1_inventory.get(recording_id):
                return "present"
            return "empty"

        provenance_items = (
            (
                (recording_id, self._tier1_settings_provenance.get(recording_id))
                for recording_id in allowed_recording_ids
            )
            if allowed_recording_ids is not None
            else self._tier1_settings_provenance.items()
        )

        for rid, prov_raw in provenance_items:
            if prov_raw is None:
                continue
            provenance = self._deserialize_tier1_provenance_entry(
                str(rid),
                prov_raw,
                failure_suffix="entry omitted from settings report.",
            )
            if provenance is None:
                continue
            inventory_state = _inventory_state(str(rid))
            if inventory_state == "empty":
                logger.warning(
                    "Tier1 provenance for recording '%s' omitted from settings "
                    "report because current Tier1 raw-signal inventory is %s.",
                    rid,
                    "empty",
                )
                continue
            entry = provenance.to_dict()
            provenance_is_current, invalid_reason, stale_signal_ids = (
                self._resolve_tier1_settings_provenance_currentness(
                    str(rid),
                    entry,
                )
            )
            if not provenance_is_current:
                if (
                    invalid_reason == "signal_inventory_mismatch"
                    and stale_signal_ids
                ):
                    logger.warning(
                        "Tier1 provenance for recording '%s' omitted "
                        "from settings report because its processed "
                        "raw-signal scope does not match the current "
                        "Tier1 raw-signal inventory: %s.",
                        rid,
                        ", ".join(stale_signal_ids[:5]),
                    )
                else:
                    logger.warning(
                        "Tier1 provenance for recording '%s' omitted "
                        "from settings report because current Tier1 "
                        "raw-signal inventory is %s.",
                        rid,
                        invalid_reason or inventory_state,
                    )
                continue
            # Attach edit summary if edits exist for this recording
            rec_edits = self._tier1_edits.get(rid, {})
            if rec_edits:
                edit_summary = self._build_tier1_manual_edit_summary(
                    str(rid),
                )
                if edit_summary:
                    entry["manual_peak_edits"] = edit_summary
            report["recordings"].append(entry)

        tier1_recording_ids = sorted(
            recording_id
            for recording_id, raw_signal_ids in tier1_inventory.items()
            if raw_signal_ids
        )
        recordings_with_provenance = {
            str(entry.get("recording_id", "")).strip()
            for entry in report["recordings"]
            if isinstance(entry, dict)
            and str(entry.get("recording_id", "")).strip()
        }
        missing_provenance_entries: List[Dict[str, Any]] = []
        for recording_id in tier1_recording_ids:
            if recording_id in recordings_with_provenance:
                continue
            entry: Dict[str, Any] = {
                "recording_id": recording_id,
                "raw_signal_ids": list(tier1_inventory.get(recording_id, [])),
                "reason": "missing_settings_provenance",
            }
            edit_summary = self._build_tier1_manual_edit_summary(recording_id)
            if edit_summary:
                entry["manual_peak_edits"] = edit_summary
            missing_provenance_entries.append(entry)

        report["tier1_recordings_total"] = len(tier1_recording_ids)
        report["tier1_recordings_with_provenance"] = sum(
            1 for recording_id in tier1_recording_ids
            if recording_id in recordings_with_provenance
        )
        report["tier1_recordings_missing_provenance_count"] = (
            len(missing_provenance_entries)
        )
        # Always present, even when empty: downstream readiness checks
        # require this field to confirm the report is structurally
        # complete. Omitting it when nothing is missing was being
        # interpreted as "report incomplete" (see
        # tier1_export_metadata.build_tier1_study_export_readiness).
        report["recordings_missing_provenance"] = missing_provenance_entries
        return report

    def build_tier1_manual_edits_export(
        self,
        recording_ids: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Build a JSON-ready export payload for persisted Tier 1 edits."""
        allowed_recording_ids: Optional[set[str]] = None
        if recording_ids is not None:
            allowed_recording_ids = {
                str(recording_id).strip()
                for recording_id in recording_ids
                if str(recording_id).strip()
            }

        export_payload: Dict[str, Any] = {}
        for recording_id, channel_map in self._tier1_edits.items():
            rid = str(recording_id).strip()
            if not rid:
                continue
            if allowed_recording_ids is not None and rid not in allowed_recording_ids:
                continue
            inventory_state, current_signal_ids = (
                self._resolve_recording_tier1_inventory_scope(rid)
            )
            if inventory_state == "empty":
                logger.warning(
                    "Tier 1 edits for recording '%s' omitted from export payload "
                    "because current Tier 1 raw-signal inventory is %s.",
                    rid,
                    inventory_state,
                )
                continue
            if not isinstance(channel_map, dict):
                logger.warning(
                    "Tier 1 edits for recording '%s' have unexpected type %s; "
                    "entry omitted from export payload.",
                    rid,
                    type(channel_map).__name__,
                )
                continue

            exported_channels: Dict[str, Any] = {}
            for signal_id, store in channel_map.items():
                signal_name = str(signal_id or "").strip()
                if not signal_name:
                    continue
                valid_store = self._validate_tier1_edits_store(
                    rid,
                    signal_name,
                    store,
                    failure_suffix="entry omitted from export payload.",
                )
                if valid_store is None or not valid_store.has_edits:
                    continue
                if (
                    inventory_state == "present"
                    and signal_name not in current_signal_ids
                ):
                    logger.warning(
                        "Tier 1 edits for recording '%s', signal '%s' omitted "
                        "from export payload because it is absent from the "
                        "current Tier 1 raw-signal inventory.",
                        rid,
                        signal_name,
                    )
                    continue
                channel_payload = valid_store.to_dict()
                channel_payload["total_edits"] = int(
                    getattr(
                        valid_store,
                        "edit_count",
                        len(channel_payload.get("edits", [])),
                    ),
                )
                channel_payload.update(valid_store.summary())
                exported_channels[signal_name] = channel_payload

            if exported_channels:
                export_payload[rid] = exported_channels

        return export_payload

    # ── Tier 1 manual peak edits ────────────────────────────────────

    def _validate_tier1_edits_store(
        self,
        recording_id: str,
        signal_id: str,
        store: Any,
        *,
        failure_suffix: str,
    ) -> Any | None:
        """Return a validated Tier1EditsStore for one recording/channel."""
        from nova_services.tier1_edits import Tier1EditsStore, Tier1PeakEdit

        rid = str(recording_id or "").strip()
        signal_name = str(signal_id or "").strip()
        if not rid or not signal_name:
            return None
        if not isinstance(store, Tier1EditsStore):
            logger.warning(
                "Tier 1 edits for recording '%s', signal '%s' have unexpected "
                "type %s; %s",
                rid,
                signal_name,
                type(store).__name__,
                failure_suffix,
            )
            return None
        store_signal_id = str(store.signal_id or "").strip()
        if store_signal_id != signal_name:
            logger.warning(
                "Tier 1 edits for recording '%s', signal '%s' have signal_id "
                "mismatch (%r); %s",
                rid,
                signal_name,
                store.signal_id,
                failure_suffix,
            )
            return None
        edits = getattr(store, "edits", None)
        if not isinstance(edits, list):
            logger.warning(
                "Tier 1 edits for recording '%s', signal '%s' have unexpected "
                "edits container type %s; %s",
                rid,
                signal_name,
                type(edits).__name__,
                failure_suffix,
            )
            return None
        for index, edit in enumerate(edits):
            if not isinstance(edit, Tier1PeakEdit):
                logger.warning(
                    "Tier 1 edits for recording '%s', signal '%s' contain "
                    "unexpected edit type %s at index %d; %s",
                    rid,
                    signal_name,
                    type(edit).__name__,
                    index,
                    failure_suffix,
                )
                return None
            if str(edit.signal_id or "").strip() != store_signal_id:
                logger.warning(
                    "Tier 1 edits for recording '%s', signal '%s' contain "
                    "edit signal_id mismatch (%r) at index %d; %s",
                    rid,
                    signal_name,
                    edit.signal_id,
                    index,
                    failure_suffix,
                )
                return None
        return store

    def get_tier1_edits(
        self, recording_id: str, signal_id: str,
    ) -> Any:
        """Return the Tier1EditsStore for *signal_id*, or None."""
        rid = str(recording_id or "").strip()
        signal_name = str(signal_id or "").strip()
        if not rid or not signal_name:
            return None
        with self._lock:
            channel_map = self._tier1_edits.get(rid, {})
        if not isinstance(channel_map, dict):
            logger.warning(
                "Tier 1 edits for recording '%s' have unexpected type %s; "
                "requested channel will appear missing.",
                rid,
                type(channel_map).__name__,
            )
            return None
        store = channel_map.get(signal_name)
        if store is None:
            return None
        return self._validate_tier1_edits_store(
            rid,
            signal_name,
            store,
            failure_suffix="requested channel will appear missing.",
        )

    def get_all_tier1_edits(
        self, recording_id: str,
    ) -> Dict[str, Any]:
        """Return all Tier1EditsStore objects for *recording_id*.

        Returns an empty dict if no edits exist.
        """
        rid = str(recording_id or "").strip()
        if not rid:
            return {}
        with self._lock:
            channel_map = dict(self._tier1_edits.get(rid, {}))
        if not isinstance(channel_map, dict):
            logger.warning(
                "Tier 1 edits for recording '%s' have unexpected type %s; "
                "all channel edits will appear missing.",
                rid,
                type(channel_map).__name__,
            )
            return {}
        validated: Dict[str, Any] = {}
        for signal_id, store in channel_map.items():
            signal_name = str(signal_id or "").strip()
            if not signal_name:
                continue
            valid_store = self._validate_tier1_edits_store(
                rid,
                signal_name,
                store,
                failure_suffix="entry skipped from edit listing.",
            )
            if valid_store is not None:
                validated[signal_name] = valid_store
        return validated

    def apply_tier1_edit(
        self, recording_id: str, edit: Any,
    ) -> None:
        """Apply a Tier1PeakEdit, creating the store if needed."""
        from nova_services.tier1_edits import Tier1EditsStore

        rid = str(recording_id or "").strip()
        signal_id = str(getattr(edit, "signal_id", "") or "").strip()
        if not rid:
            raise ValueError("Tier 1 edit recording_id must not be empty.")
        if not signal_id:
            raise ValueError("Tier 1 edit signal_id must not be empty.")

        rec_edits = self._tier1_edits.get(rid)
        if rec_edits is None:
            rec_edits = {}
            self._tier1_edits[rid] = rec_edits
        elif not isinstance(rec_edits, dict):
            raise ValueError(
                "Tier 1 edits for this recording are corrupted and cannot "
                "accept new edits until cleared.",
            )

        existing_store = rec_edits.get(signal_id)
        if existing_store is None:
            rec_edits[signal_id] = Tier1EditsStore(signal_id)
        else:
            valid_store = self._validate_tier1_edits_store(
                rid,
                signal_id,
                existing_store,
                failure_suffix=(
                    "new edits cannot be applied until the store is cleared."
                ),
            )
            if valid_store is None:
                raise ValueError(
                    "Tier 1 edits for this recording/channel are corrupted and "
                    "cannot accept new edits until cleared.",
                )
        rec_edits[signal_id].apply(edit)
        self._recordings_with_tier1_edits.add(rid)
        self.study_dirty.emit()

    def undo_tier1_edit(
        self, recording_id: str, signal_id: str,
    ) -> Any:
        """Undo the most recent Tier 1 edit.  Returns the undone edit or None."""
        rid = str(recording_id or "").strip()
        if not rid:
            return None
        store = self.get_tier1_edits(recording_id, signal_id)
        if store is None:
            return None
        edit = store.undo()
        if edit is not None:
            # Update tracking set
            if not self.has_tier1_edits(rid):
                self._recordings_with_tier1_edits.discard(rid)
            self.study_dirty.emit()
        return edit

    def redo_tier1_edit(
        self, recording_id: str, signal_id: str,
    ) -> Any:
        """Redo the most recently undone Tier 1 edit.  Returns the redone edit or None."""
        rid = str(recording_id or "").strip()
        if not rid:
            return None
        store = self.get_tier1_edits(recording_id, signal_id)
        if store is None:
            return None
        edit = store.redo()
        if edit is not None:
            self._recordings_with_tier1_edits.add(rid)
            self.study_dirty.emit()
        return edit

    def has_tier1_edits(self, recording_id: str) -> bool:
        """Return True if *recording_id* has any active Tier 1 edits."""
        return any(
            store.has_edits
            for store in self.get_all_tier1_edits(recording_id).values()
        )

    def get_recordings_with_tier1_edits(self) -> List[str]:
        """Return sorted recording IDs that currently have Tier 1 edits."""
        with self._lock:
            rids = list(self._tier1_edits.keys())
        active = {
            str(rid).strip()
            for rid in rids
            if str(rid).strip() and self.has_tier1_edits(str(rid))
        }
        return sorted(active)

    def replace_tier1_edits(
        self, recording_id: str, signal_id: str, store: Any | None,
    ) -> None:
        """Replace the Tier1EditsStore for one channel.

        Passing ``None`` or an empty store removes the channel entry.
        """
        rid = str(recording_id or "").strip()
        signal_name = str(signal_id or "").strip()
        if not rid:
            raise ValueError("Tier 1 edit recording_id must not be empty.")
        if not signal_name:
            raise ValueError("Tier 1 edit signal_id must not be empty.")

        rec_edits = self._tier1_edits.get(rid)
        if rec_edits is None:
            rec_edits = {}
        elif not isinstance(rec_edits, dict):
            raise ValueError(
                "Tier 1 edits for this recording are corrupted and cannot be "
                "replaced until cleared.",
            )
        changed = False
        if store is None:
            if signal_name in rec_edits:
                del rec_edits[signal_name]
                changed = True
        else:
            valid_store = self._validate_tier1_edits_store(
                rid,
                signal_name,
                store,
                failure_suffix="replacement was rejected.",
            )
            if valid_store is None:
                raise ValueError(
                    "Tier 1 edit store signal_id does not match the target "
                    "channel or the store is invalid.",
                )
            if valid_store.has_edits:
                rec_edits[signal_name] = valid_store
                changed = True
            elif signal_name in rec_edits:
                del rec_edits[signal_name]
                changed = True

        if not rec_edits:
            self._tier1_edits.pop(rid, None)
        else:
            self._tier1_edits[rid] = rec_edits
        if not self.has_tier1_edits(rid):
            self._recordings_with_tier1_edits.discard(rid)
        else:
            self._recordings_with_tier1_edits.add(rid)

        if changed:
            self.study_dirty.emit()

    def clear_tier1_edits(self, recording_id: str, signal_id: str) -> None:
        """Remove all Tier 1 edits for one recording/channel pair."""
        self.replace_tier1_edits(recording_id, signal_id, None)

    def clear_manual_edit_history(self) -> None:
        """Clear undo/redo stacks and emit :attr:`manual_history_changed`."""
        self._manual_edits_undo.clear()
        self._manual_edits_redo.clear()
        self.manual_history_changed.emit()

    def clear_all_manual_edit_history(self) -> None:
        """Clear current + per-recording Tier 2 manual edit history."""
        self._manual_edits_undo.clear()
        self._manual_edits_redo.clear()
        self._per_recording_undo = {}
        self._per_recording_redo = {}
        self._recordings_with_manual_edits = set()
        self.manual_history_changed.emit()
        self.study_dirty.emit()

    def snapshot_parsed_cache(self) -> Dict[str, tuple]:
        """Return a shallow snapshot of the parsed cache for worker use.

        The returned dict is a fresh copy so that concurrent preload
        writes do not affect the worker.  Note: numpy arrays inside
        SignalSeries are shared references (read-only assumption).
        """
        return dict(self._parsed_cache)
