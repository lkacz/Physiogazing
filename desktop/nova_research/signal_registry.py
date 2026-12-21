"""
Signal Registry — source-agnostic signal classification and metadata.

Central registry where each signal source (Finapres, ADInstruments, etc.)
declares its signals, file-type detection patterns, and QC/detection
defaults.  All core modules query the registry instead of hardcoding
source-specific column names.

Usage
-----
Source profiles are registered at import time::

    from nova_research.signal_registry import register_source, SignalCategory
    register_source(my_profile)

Core modules look up signals by category::

    from nova_research.signal_registry import get_descriptors_by_category, SignalCategory
    sbp_descs = get_descriptors_by_category(SignalCategory.BP_SYSTOLIC)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Signal categories
# ------------------------------------------------------------------

def _default_beat_derived(category: "SignalCategory") -> bool:
    """Default ``is_beat_derived`` based on category.

    Raw waveform categories must NOT inherit beat-derived semantics
    (PhysioCal / noBeatDetected device flag masking is meant for HR /
    IBI / SV / CO etc., not the underlying voltage trace).
    """
    raw_waveform_categories = {
        "ECG_RAW",
        "RESPIRATORY",
        "ACCELEROMETRY",
        "GYROSCOPY",
        "PPG",
        "LIGHT",
        "DEVICE_FLAG",
    }
    return category.name not in raw_waveform_categories


class SignalCategory(Enum):
    """Physiological category of a signal, independent of source device."""

    BP_SYSTOLIC = auto()
    BP_DIASTOLIC = auto()
    BP_MEAN = auto()
    HEART_RATE = auto()
    IBI = auto()
    STROKE_VOLUME = auto()
    CARDIAC_OUTPUT = auto()
    CARDIAC_INDEX = auto()
    VASCULAR_RESISTANCE = auto()
    VASCULAR_RESISTANCE_INDEX = auto()
    PULSE_PRESSURE = auto()
    EJECTION_TIME = auto()
    CONTRACTILITY = auto()       # dP/dt, etc.
    PRESSURE_TIME_INDEX = auto() # SPTI, DPTI
    RATE_PRESSURE_PRODUCT = auto()
    IMPEDANCE = auto()           # ZAo
    COMPLIANCE = auto()          # Cwk
    PERIPHERAL_RESISTANCE = auto()  # Rp
    BODY_SURFACE_AREA = auto()
    AORTA_AREA = auto()
    BAROREFLEX = auto()          # BRS
    DEVICE_FLAG = auto()         # PhysioCal, noBeatDetected, etc.
    ECG_RAW = auto()
    ECG_BEAT = auto()
    ACCELEROMETRY = auto()
    GYROSCOPY = auto()
    RESPIRATORY = auto()
    PPG = auto()             # Photoplethysmography (pulse oximetry waveform)
    LIGHT = auto()           # Ambient light / lux sensor
    OTHER = auto()


# ------------------------------------------------------------------
# Signal descriptor
# ------------------------------------------------------------------

@dataclass(frozen=True)
class SignalDescriptor:
    """Metadata for one signal column from a specific source.

    Attributes
    ----------
    column_name : str
        Exact CSV column header (e.g. ``"reSYS(mmHg)"``).
    canonical_alias : str
        Short canonical alias used in exports (e.g. ``"sbp"``).
    category : SignalCategory
        Physiological category for source-agnostic dispatch.
    unit : str
        Measurement unit (e.g. ``"mmHg"``, ``"ms"``, ``"bpm"``).
    source_type : str
        File-type tag within the source (e.g. ``"basic"``, ``"advanced"``).
    physio_range : tuple[float, float] | None
        Plausible display range ``(lo, hi)`` for visualisation / QC.
    detection_defaults : dict | None
        Default detection settings for this signal.
    qc_checks : list[str]
        QC flag constants this signal participates in.
    is_beat_derived : bool
        True if signal is derived from beat detection (affected by
        PhysioCal / noBeatDetected device flags).
    """

    column_name: str
    canonical_alias: str
    category: SignalCategory
    unit: str = ""
    source_type: str = ""
    physio_range: Optional[Tuple[float, float]] = None
    detection_defaults: Optional[Dict[str, Any]] = None
    qc_checks: Tuple[str, ...] = ()
    is_beat_derived: Optional[bool] = None
    """When None, derived from ``category`` via :func:`_default_beat_derived`.
    Raw waveform categories (ECG_RAW, RESPIRATORY, ACCELEROMETRY,
    GYROSCOPY, PPG, LIGHT) default to False; beat-derived categories
    (HEART_RATE, IBI, STROKE_VOLUME, …) default to True.  This avoids
    the silent trap where raw ECG_RAW waveforms inherit the old
    ``True`` default and get NaN-masked by cardiac device flags."""

    def __post_init__(self) -> None:
        # Frozen dataclass — bypass via object.__setattr__ for the
        # category-derived default only.
        if self.is_beat_derived is None:
            object.__setattr__(
                self, "is_beat_derived",
                _default_beat_derived(self.category),
            )


# ------------------------------------------------------------------
# Source profile
# ------------------------------------------------------------------

@dataclass
class SourceProfile:
    """Complete description of one signal source (device / file format).

    Attributes
    ----------
    source_id : str
        Unique identifier, e.g. ``"finapres_nova"``.
    display_name : str
        Human-readable name, e.g. ``"Finapres NOVA"``.
    file_type_detectors : dict[str, Callable[[str], bool]]
        Map from file-type label to a callable that accepts a filename
        and returns True if the file matches.
    file_type_to_source_tag : dict[str, str]
        Map from detector label to the short source tag used in
        ``io_service`` (e.g. ``"basic_nova" -> "basic"``).
    file_type_keywords : dict[str, str]
        Map from filename keywords to source tags for fast scan
        (e.g. ``"Basic Nova" -> "basic"``).
    timestamp_patterns : list[str]
        Regex patterns for extracting session timestamps from filenames.
    encoding_chain : list[str]
        Encoding fallback order for reading CSV files.
    signal_descriptors : list[SignalDescriptor]
        All signals this source can produce.
    metadata_field_map : dict[str, list[str]]
        Map from generic metadata keys to source-specific field names
        (e.g. ``"participant_id" -> ["Patient", "Patient ID", "Subject"]``).
    parser_func : Callable | None
        The parser function for this source's CSV files.
    """

    source_id: str
    display_name: str = ""
    file_type_detectors: Dict[str, Callable[[str], bool]] = field(default_factory=dict)
    file_type_to_source_tag: Dict[str, str] = field(default_factory=dict)
    data_source_tags: Set[str] = field(default_factory=set)
    """Source tags that produce loadable signal data (e.g. ``{"basic", "arm_cuff"}``).
    Excludes marker and event tables."""
    marker_source_tags: Set[str] = field(default_factory=set)
    """Source tags that carry marker/event data (e.g. ``{"markers", "region_markers"}``)."""
    sparse_source_tags: Set[str] = field(default_factory=set)
    """Source tags with sparse/irregular sampling that need wider gap tolerance
    during interpolation (e.g. ``{"at"}`` for autonomic test data)."""
    file_type_detection_order: List[str] = field(default_factory=list)
    """Ordered list of file-type keys for detection precedence.
    E.g. region_markers must be checked before markers."""
    file_type_keywords: Dict[str, str] = field(default_factory=dict)
    timestamp_patterns: List[str] = field(default_factory=list)
    encoding_chain: List[str] = field(default_factory=list)
    time_column: str = "Time(sec)"
    """Name of the time-axis column in CSV files from this source."""
    signal_descriptors: List[SignalDescriptor] = field(default_factory=list)
    metadata_field_map: Dict[str, List[str]] = field(default_factory=dict)
    parser_func: Optional[Callable] = None


# ------------------------------------------------------------------
# Registry
# ------------------------------------------------------------------

_REGISTRY: Dict[str, SourceProfile] = {}


def register_source(profile: SourceProfile) -> None:
    """Register a source profile in the global registry."""
    if profile.source_id in _REGISTRY:
        logger.warning(
            "Source '%s' is already registered; overwriting.",
            profile.source_id,
        )
    _REGISTRY[profile.source_id] = profile
    logger.debug("Registered source: %s (%d signals)",
                 profile.source_id, len(profile.signal_descriptors))


def get_profile(source_id: str) -> Optional[SourceProfile]:
    """Return a registered source profile by ID, or None."""
    return _REGISTRY.get(source_id)


def get_all_profiles() -> Dict[str, SourceProfile]:
    """Return all registered source profiles."""
    return dict(_REGISTRY)


def get_all_descriptors() -> List[SignalDescriptor]:
    """Return all signal descriptors from all registered sources."""
    result: List[SignalDescriptor] = []
    for profile in _REGISTRY.values():
        result.extend(profile.signal_descriptors)
    return result


def get_descriptors_by_category(
    category: SignalCategory,
) -> List[SignalDescriptor]:
    """Return all descriptors matching a specific category."""
    return [d for d in get_all_descriptors() if d.category == category]


def get_descriptor_by_column(
    column_name: str,
    *,
    include_dynamic: bool = True,
) -> Optional[SignalDescriptor]:
    """Return the descriptor for a specific column name, or ``None``.

    ``_dynamic`` descriptors describe only the currently imported recording.
    Callers classifying a new source must pass ``include_dynamic=False`` so
    classification cannot depend on which recording happened to be opened
    previously.
    """
    for profile_id, profile in _REGISTRY.items():
        if not include_dynamic and profile_id == "_dynamic":
            continue
        for desc in profile.signal_descriptors:
            if desc.column_name == column_name:
                return desc
    return None


def get_descriptor_by_column_or_alias(
    name: str,
    *,
    include_dynamic: bool = True,
) -> Optional[SignalDescriptor]:
    """Look up a descriptor by column name or canonical alias."""
    for profile_id, profile in _REGISTRY.items():
        if not include_dynamic and profile_id == "_dynamic":
            continue
        for desc in profile.signal_descriptors:
            if desc.column_name == name or desc.canonical_alias == name:
                return desc
    return None


# ------------------------------------------------------------------
# Aggregated lookups (used by modules that previously had hardcoded maps)
# ------------------------------------------------------------------

def get_alias_map() -> Dict[str, str]:
    """Build the column_name -> canonical_alias map from all sources."""
    result: Dict[str, str] = {}
    for desc in get_all_descriptors():
        result[desc.column_name] = desc.canonical_alias
    return result


def get_protected_aliases() -> Set[str]:
    """Build the set of all canonical aliases (protected from collision)."""
    return {desc.canonical_alias for desc in get_all_descriptors()}


def _get_all_data_source_tags() -> Set[str]:
    """Return the union of all data_source_tags from registered profiles."""
    result: Set[str] = set()
    for profile in _REGISTRY.values():
        result.update(profile.data_source_tags)
    return result


def get_all_marker_source_tags() -> Set[str]:
    """Return the union of all marker_source_tags from registered profiles."""
    result: Set[str] = set()
    for profile in _REGISTRY.values():
        result.update(profile.marker_source_tags)
    return result


def get_all_sparse_source_tags() -> Set[str]:
    """Return the union of all sparse_source_tags from registered profiles."""
    result: Set[str] = set()
    for profile in _REGISTRY.values():
        result.update(profile.sparse_source_tags)
    return result


def get_known_signals_by_source() -> Dict[str, List[str]]:
    """Build source_tag -> [column_names] map for data-bearing sources.

    Only includes source tags declared as data sources.
    """
    data_tags = _get_all_data_source_tags()
    result: Dict[str, List[str]] = {}
    for desc in get_all_descriptors():
        if desc.category == SignalCategory.DEVICE_FLAG:
            continue
        if data_tags and desc.source_type not in data_tags:
            continue
        result.setdefault(desc.source_type, []).append(desc.column_name)
    return result


def get_default_detection_settings() -> Dict[str, Dict[str, Any]]:
    """Build column_name -> detection_defaults map from all sources."""
    result: Dict[str, Dict[str, Any]] = {}
    for desc in get_all_descriptors():
        if desc.detection_defaults is not None:
            result[desc.column_name] = dict(desc.detection_defaults)
    return result


def get_physio_ranges() -> Dict[str, Tuple[float, float]]:
    """Build column_name -> (lo, hi) map from all sources."""
    result: Dict[str, Tuple[float, float]] = {}
    for desc in get_all_descriptors():
        if desc.physio_range is not None:
            result[desc.column_name] = desc.physio_range
    return result


def get_all_file_type_detectors() -> Dict[str, Callable[[str], bool]]:
    """Merge file-type detectors from all registered sources."""
    result: Dict[str, Callable[[str], bool]] = {}
    for profile in _REGISTRY.values():
        for key, detector in profile.file_type_detectors.items():
            if key in result:
                logger.warning(
                    "File-type detector '%s' from source '%s' overwrites "
                    "an existing detector.  Check for key collisions.",
                    key, profile.source_id,
                )
            result[key] = detector
    return result


def get_file_type_detection_order() -> List[str]:
    """Return the ordered list of file-type keys for detection precedence."""
    result: List[str] = []
    for profile in _REGISTRY.values():
        for key in profile.file_type_detection_order:
            if key not in result:
                result.append(key)
    return result


def get_all_file_type_to_source_tag() -> Dict[str, str]:
    """Merge file-type-to-source-tag maps from all sources (all types)."""
    result: Dict[str, str] = {}
    for profile in _REGISTRY.values():
        result.update(profile.file_type_to_source_tag)
    return result


def get_time_column(source_id: str | None = None) -> str:
    """Return the time-column name for a source, or the default.

    If *source_id* is None or not found, returns the first registered
    profile's time column (falling back to ``"Time(sec)"``).
    """
    if source_id is not None:
        profile = _REGISTRY.get(source_id)
        if profile is not None:
            return profile.time_column
    # Return the first registered profile's time column, or default
    for profile in _REGISTRY.values():
        return profile.time_column
    return "Time(sec)"


def get_data_file_type_to_source_tag() -> Dict[str, str]:
    """Like get_all_file_type_to_source_tag but only data-bearing types.

    Filters to entries whose source tag is in the profile's
    ``data_source_tags`` set.
    """
    data_tags = _get_all_data_source_tags()
    result: Dict[str, str] = {}
    for profile in _REGISTRY.values():
        for ftype, tag in profile.file_type_to_source_tag.items():
            if not data_tags or tag in data_tags:
                result[ftype] = tag
    return result


def get_all_file_type_keywords() -> Dict[str, str]:
    """Merge file-type keyword maps from all sources."""
    result: Dict[str, str] = {}
    for profile in _REGISTRY.values():
        result.update(profile.file_type_keywords)
    return result


def get_all_timestamp_patterns() -> List[str]:
    """Return all timestamp regex patterns from all sources."""
    result: List[str] = []
    for profile in _REGISTRY.values():
        result.extend(profile.timestamp_patterns)
    return result


def find_signals_by_qc_check(qc_flag: str) -> List[SignalDescriptor]:
    """Return all descriptors that participate in a given QC check."""
    return [d for d in get_all_descriptors() if qc_flag in d.qc_checks]


def get_qc_checks_for_signal(column_name: str) -> Tuple[str, ...]:
    """Return the QC checks a specific signal participates in."""
    desc = get_descriptor_by_column(column_name)
    if desc is not None:
        return desc.qc_checks
    return ()


def get_category_for_signal(column_name: str) -> Optional[SignalCategory]:
    """Return the category of a signal by column name."""
    desc = get_descriptor_by_column(column_name)
    if desc is not None:
        return desc.category
    return None


def is_signal_beat_derived(column_name: str) -> bool:
    """Return True if the signal is beat-derived (affected by device flags).

    For known descriptors, uses the explicit ``is_beat_derived`` flag
    (or the category-aware default).  For unknown signals, falls back
    to the conservative True default so device-flag QC is not silently
    skipped on a signal we have no metadata about.
    """
    desc = get_descriptor_by_column(column_name)
    if desc is not None:
        return bool(desc.is_beat_derived)
    return True


# -- dynamic descriptor registration (for imported signals) ----------------

def register_descriptor(descriptor: SignalDescriptor) -> None:
    """Register a single descriptor without a full SourceProfile.

    Creates a synthetic '_dynamic' profile on first call. Used by
    load_from_parsed_recording() for imported (non-NOVA) signals.
    """
    if "_dynamic" not in _REGISTRY:
        _REGISTRY["_dynamic"] = SourceProfile(
            source_id="_dynamic",
            display_name="Imported Signals",
        )
    _REGISTRY["_dynamic"].signal_descriptors.append(descriptor)


def clear_dynamic_descriptors() -> None:
    """Remove all dynamically registered descriptors."""
    if "_dynamic" in _REGISTRY:
        del _REGISTRY["_dynamic"]
