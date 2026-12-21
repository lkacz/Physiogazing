"""
Finapres NOVA source profile — all device-specific knowledge in one place.

Registers the Finapres NOVA source with the signal registry, declaring:
- File-type detection patterns and keywords
- Signal descriptors with categories, aliases, units, QC checks, etc.
- Default detection settings per signal
- Physiologic display ranges
- Metadata field mappings

This module is imported by ``nova_research.sources.__init__`` to trigger
auto-registration at application startup.
"""

from __future__ import annotations

import os
import re
from typing import Dict

from nova_research.signal_registry import (
    SignalCategory,
    SignalDescriptor,
    SourceProfile,
    register_source,
)

# Import QC flag constants for referencing in descriptors.
# These are defined in qc_pipeline.py and are source-agnostic string constants.
# We reference them by literal string to avoid circular imports.
# Retained physiologic plausibility evidence.
_PHYSIO_RANGE_SBP = "PHYSIO_RANGE_SBP"
_PHYSIO_RANGE_DBP = "PHYSIO_RANGE_DBP"
_PHYSIO_RANGE_MAP = "PHYSIO_RANGE_MAP"
_PHYSIO_RANGE_HR = "PHYSIO_RANGE_HR"
_PHYSIO_CONSISTENCY = "PHYSIO_CONSISTENCY"
# Retained rhythm evidence.
_RHYTHM_IBI_RANGE = "RHYTHM_IBI_RANGE"
_RHYTHM_DELTA_SBP = "RHYTHM_DELTA_SBP"
_RHYTHM_DELTA_DBP = "RHYTHM_DELTA_DBP"
_RHYTHM_DELTA_T = "RHYTHM_DELTA_T"


# ── Standard detection settings ─────────────────────────────────────

_DET_MAD_100 = {"method": "mad", "window": 100, "threshold": 3.0, "filter": "none", "window_unit": "samples"}
_DET_MAD_50 = {"method": "mad", "window": 50, "threshold": 2.5, "filter": "none", "window_unit": "samples"}
_DET_HAMPEL_7 = {"method": "hampel", "window": 7, "threshold": 3.0, "filter": "none", "window_unit": "samples"}


# ── File-type detection functions ────────────────────────────────────

TIMESTAMP_PATTERN = r"(\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2})"


def _matches_member(name: str, member_pattern: str) -> bool:
    """Match an export member, optionally followed by the recording timestamp."""
    return bool(re.search(
        rf"(?:^|[\s_-]){member_pattern}(?:[\s_-]+{TIMESTAMP_PATTERN})?\.(?:csv|txt|tsv)$",
        os.path.basename(name), re.IGNORECASE,
    ))


def _is_basic_nova(name: str) -> bool:
    low = os.path.basename(name).lower()
    return "basic" in low and "nova" in low


def _is_advanced_hemo(name: str) -> bool:
    low = os.path.basename(name).lower()
    return "advanced" in low and "hemodynamic" in low


def _is_at_derived(name: str) -> bool:
    return _matches_member(name, "at")


def _is_markers(name: str) -> bool:
    # A report containing the word "marker" must never supply protocol boundaries.
    return not _is_region_markers(name) and _matches_member(name, "markers?")


def _is_region_markers(name: str) -> bool:
    return _matches_member(name, r"region[\s_-]*markers?")


def _is_arm_cuff(name: str) -> bool:
    low = os.path.basename(name).lower()
    return "arm" in low and "cuff" in low


def _is_analog_in(name: str) -> bool:
    return _matches_member(name, r"analog(?:[\s_-]*in(?:put)?)?")


# ── File-type detection order ────────────────────────────────────────
# Order matters: check region_markers before markers to avoid false match.

FILE_TYPE_DETECTORS: Dict[str, callable] = {
    "basic_nova": _is_basic_nova,
    "advanced_hemo": _is_advanced_hemo,
    "at_derived": _is_at_derived,
    "region_markers": _is_region_markers,
    "markers": _is_markers,
    "arm_cuff": _is_arm_cuff,
    "analog_in": _is_analog_in,
}

FILE_TYPE_DETECTION_ORDER = [
    "basic_nova", "advanced_hemo", "at_derived",
    "region_markers", "markers", "arm_cuff", "analog_in",
]

FILE_TYPE_TO_SOURCE_TAG = {
    "basic_nova": "basic",
    "advanced_hemo": "advanced",
    "at_derived": "at",
    "markers": "markers",
    "region_markers": "region_markers",
    "arm_cuff": "arm_cuff",
    "analog_in": "analog_in",
}

FILE_TYPE_KEYWORDS = {
    "Basic Nova": "basic",
    "Basic": "basic",
    "Advanced_Hemodynamics": "advanced",
    "Advanced Hemodynamics": "advanced",
    "AT": "at",
    "Markers": "markers",
    "RegionMarkers": "region_markers",
    "Arm Cuff": "arm_cuff",
    "Analog In": "analog_in",
}

ENCODING_CHAIN = ["utf-8-sig", "utf-8", "cp1250", "cp1252", "latin-1"]

# ── Signal descriptors ──────────────────────────────────────────────

SIGNAL_DESCRIPTORS = [
    # ── Basic Nova — reconstructed brachial ──
    SignalDescriptor(
        column_name="reSYS(mmHg)", canonical_alias="sbp",
        category=SignalCategory.BP_SYSTOLIC, unit="mmHg", source_type="basic",
        physio_range=(50.0, 300.0),
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_SBP, _RHYTHM_DELTA_SBP, _PHYSIO_CONSISTENCY),
    ),
    SignalDescriptor(
        column_name="reDIA(mmHg)", canonical_alias="dbp",
        category=SignalCategory.BP_DIASTOLIC, unit="mmHg", source_type="basic",
        physio_range=(20.0, 200.0),
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_DBP, _RHYTHM_DELTA_DBP, _PHYSIO_CONSISTENCY),
    ),
    SignalDescriptor(
        column_name="reMAP(mmHg)", canonical_alias="map",
        category=SignalCategory.BP_MEAN, unit="mmHg", source_type="basic",
        physio_range=(30.0, 200.0),
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_MAP, _PHYSIO_CONSISTENCY),
    ),
    # ── Basic Nova — finger ──
    SignalDescriptor(
        column_name="fiSYS(mmHg)", canonical_alias="sbp_finger",
        category=SignalCategory.BP_SYSTOLIC, unit="mmHg", source_type="basic",
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_SBP, _RHYTHM_DELTA_SBP),
    ),
    SignalDescriptor(
        column_name="fiDIA(mmHg)", canonical_alias="dbp_finger",
        category=SignalCategory.BP_DIASTOLIC, unit="mmHg", source_type="basic",
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_DBP, _RHYTHM_DELTA_DBP),
    ),
    SignalDescriptor(
        column_name="fiMAP(mmHg)", canonical_alias="map_finger",
        category=SignalCategory.BP_MEAN, unit="mmHg", source_type="basic",
        detection_defaults=_DET_MAD_100,
        qc_checks=(_PHYSIO_RANGE_MAP,),
    ),
    # ── Basic Nova — timing / rate ──
    SignalDescriptor(
        column_name="IBI(ms)", canonical_alias="ibi",
        category=SignalCategory.IBI, unit="ms", source_type="basic",
        physio_range=(300.0, 2000.0),
        detection_defaults=_DET_HAMPEL_7,
        qc_checks=(_RHYTHM_IBI_RANGE, _RHYTHM_DELTA_T),
    ),
    SignalDescriptor(
        column_name="HR AP(bpm)", canonical_alias="hr",
        category=SignalCategory.HEART_RATE, unit="bpm", source_type="basic",
        physio_range=(20.0, 200.0),
        detection_defaults=_DET_MAD_50,
        qc_checks=(_PHYSIO_RANGE_HR,),
    ),
    # ── Advanced Hemodynamics ──
    SignalDescriptor(
        column_name="SV(ml)", canonical_alias="sv",
        category=SignalCategory.STROKE_VOLUME, unit="ml", source_type="advanced",
        detection_defaults=_DET_MAD_100,
    ),
    SignalDescriptor(
        column_name="CO(l/min)", canonical_alias="co",
        category=SignalCategory.CARDIAC_OUTPUT, unit="l/min", source_type="advanced",
        physio_range=(1.0, 20.0),
        detection_defaults=_DET_MAD_100,
    ),
    SignalDescriptor(
        column_name="CI(l/min/m^2)", canonical_alias="ci",
        category=SignalCategory.CARDIAC_INDEX, unit="l/min/m^2", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="SVR(mmHg*s/ml)", canonical_alias="svr",
        category=SignalCategory.VASCULAR_RESISTANCE, unit="mmHg*s/ml", source_type="advanced",
        physio_range=(0.2, 10.0),
    ),
    SignalDescriptor(
        column_name="SVRI(mmHg.s/ml.m^2)", canonical_alias="svri",
        category=SignalCategory.VASCULAR_RESISTANCE_INDEX, unit="mmHg.s/ml.m^2",
        source_type="advanced",
    ),
    SignalDescriptor(
        column_name="SVI(ml/m^2)", canonical_alias="svi",
        category=SignalCategory.STROKE_VOLUME, unit="ml/m^2", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="LVET(ms)", canonical_alias="lvet",
        category=SignalCategory.EJECTION_TIME, unit="ms", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="dP/dt(mmHg/s)", canonical_alias="dpdt",
        category=SignalCategory.CONTRACTILITY, unit="mmHg/s", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="SPTI(mmHg*s)", canonical_alias="spti",
        category=SignalCategory.PRESSURE_TIME_INDEX, unit="mmHg*s", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="DPTI(mmHg*s)", canonical_alias="dpti",
        category=SignalCategory.PRESSURE_TIME_INDEX, unit="mmHg*s", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="DPTI/SPTI(%)", canonical_alias="dpti_spti_ratio",
        category=SignalCategory.PRESSURE_TIME_INDEX, unit="%", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="RPP(mmHg/min)", canonical_alias="rpp",
        category=SignalCategory.RATE_PRESSURE_PRODUCT, unit="mmHg/min", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="ZAo(mmHg*s/ml)", canonical_alias="zao",
        category=SignalCategory.IMPEDANCE, unit="mmHg*s/ml", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="Cwk(ml/mmHg)", canonical_alias="cwk",
        category=SignalCategory.COMPLIANCE, unit="ml/mmHg", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="Rp(mmHg.s/ml)", canonical_alias="rp",
        category=SignalCategory.PERIPHERAL_RESISTANCE, unit="mmHg.s/ml", source_type="advanced",
    ),
    SignalDescriptor(
        column_name="BSA(m^2)", canonical_alias="bsa",
        category=SignalCategory.BODY_SURFACE_AREA, unit="m^2", source_type="advanced",
        is_beat_derived=False,
    ),
    SignalDescriptor(
        column_name="maxAortaArea(mm2)", canonical_alias="max_aorta_area",
        category=SignalCategory.AORTA_AREA, unit="mm2", source_type="advanced",
        is_beat_derived=False,
    ),
    # ── AT (autonomic tests) ──
    SignalDescriptor(
        column_name="BRS(ms/mmHg)", canonical_alias="brs",
        category=SignalCategory.BAROREFLEX, unit="ms/mmHg", source_type="at",
    ),
    # ── Arm cuff ──
    SignalDescriptor(
        column_name="SYS Arm(mmHg)", canonical_alias="sbp_arm",
        category=SignalCategory.BP_SYSTOLIC, unit="mmHg", source_type="arm_cuff",
        is_beat_derived=False,
    ),
    SignalDescriptor(
        column_name="MAP Arm(mmHg)", canonical_alias="map_arm",
        category=SignalCategory.BP_MEAN, unit="mmHg", source_type="arm_cuff",
        is_beat_derived=False,
    ),
    SignalDescriptor(
        column_name="DIA Arm(mmHg)", canonical_alias="dbp_arm",
        category=SignalCategory.BP_DIASTOLIC, unit="mmHg", source_type="arm_cuff",
        is_beat_derived=False,
    ),
    SignalDescriptor(
        column_name="HR Arm(bpm)", canonical_alias="hr_arm",
        category=SignalCategory.HEART_RATE, unit="bpm", source_type="arm_cuff",
        is_beat_derived=False,
    ),
    # ── Device flags (not exported as data signals) ──
    SignalDescriptor(
        column_name="PhysioCalActive(bool)", canonical_alias="_physiocal",
        category=SignalCategory.DEVICE_FLAG, source_type="basic",
        is_beat_derived=False,
    ),
    SignalDescriptor(
        column_name="noBeatDetected(bool)", canonical_alias="_nobeat",
        category=SignalCategory.DEVICE_FLAG, source_type="basic",
        is_beat_derived=False,
    ),
]


# ── Metadata field map ──────────────────────────────────────────────

METADATA_FIELD_MAP = {
    "session_key": ["SessionKey", "session_key"],
    "measurement_start": ["MeasurementStart", "measurement_start", "Measurement start"],
    "measurement_id": ["Measurement", "measurement_id"],
    "participant_id": ["Patient", "participant_id", "Patient ID", "Subject", "Subject ID"],
    "age_yrs": ["Age(yrs)", "Age"],
    "height_cm": ["Height(cm)", "Height"],
    "weight_kg": ["Weight(kg)", "Weight"],
    "sex": ["Gender", "Sex"],
    "reference": ["Reference"],
    "device_serial": ["device_serial", "Device serial", "Serial number"],
    "software_version": ["software_version", "Software version"],
}

IDENTITY_KEYS = ("measurement_start", "measurement_id", "participant_id", "session_key")
IDENTITY_FIELDS = frozenset(field for key in IDENTITY_KEYS for field in METADATA_FIELD_MAP[key])
IDENTITY_SPELLINGS = {field.casefold(): field for field in IDENTITY_FIELDS}
IDENTITY_SPELLINGS.update({
    "measurementid": "measurement_id", "patientid": "Patient ID",
    "participantid": "participant_id", "subjectid": "Subject ID",
})


def canonical_nova_metadata_key(field: str) -> str:
    """Resolve separators and casing only for known recording identifiers."""
    field = field.strip()
    key = field.casefold()
    compact = re.sub(r"[\s_-]+", "", key)
    return IDENTITY_SPELLINGS.get(key, IDENTITY_SPELLINGS.get(compact, field))


# ── Build and register the source profile ────────────────────────────

_FINAPRES_PROFILE = SourceProfile(
    source_id="finapres_nova",
    display_name="Finapres NOVA",
    file_type_detectors=FILE_TYPE_DETECTORS,
    file_type_to_source_tag=FILE_TYPE_TO_SOURCE_TAG,
    data_source_tags={"basic", "advanced", "at", "arm_cuff", "analog_in"},
    marker_source_tags={"markers", "region_markers"},
    sparse_source_tags={"at"},
    file_type_detection_order=FILE_TYPE_DETECTION_ORDER,
    file_type_keywords=FILE_TYPE_KEYWORDS,
    timestamp_patterns=[TIMESTAMP_PATTERN],
    encoding_chain=ENCODING_CHAIN,
    signal_descriptors=SIGNAL_DESCRIPTORS,
    metadata_field_map=METADATA_FIELD_MAP,
)

register_source(_FINAPRES_PROFILE)
