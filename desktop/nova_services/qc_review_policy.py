"""Shared retained QC review policy.

Only these per-check masks are part of the user-facing signal review contract.
Detection/interpolation owns statistical outlier masks; PhysioCal and derived
hemodynamic cross-checks remain provenance/device context rather than review
gates. The retained ``PHYSIO_CONSISTENCY`` check is the narrow blood-pressure
plausibility rule DBP <= MAP <= SBP, grouped under Physio Range.
"""

from __future__ import annotations

NO_BEAT_QC_CHECK_NAMES: frozenset[str] = frozenset({"DEV_NO_BEAT"})
PHYSIO_RANGE_QC_CHECK_NAMES: frozenset[str] = frozenset(
    {
        "PHYSIO_RANGE",
        "PHYSIO_RANGE_SBP",
        "PHYSIO_RANGE_DBP",
        "PHYSIO_RANGE_MAP",
        "PHYSIO_RANGE_PP",
        "PHYSIO_RANGE_HR",
        "PHYSIO_CONSISTENCY",
    }
)
RHYTHM_QC_CHECK_NAMES: frozenset[str] = frozenset(
    {
        "RHYTHM_IBI_RANGE",
        "RHYTHM_DELTA_SBP",
        "RHYTHM_DELTA_DBP",
        "RHYTHM_DELTA_T",
    }
)
RETAINED_MISC_QC_CHECK_NAMES: frozenset[str] = frozenset(
    {"BEAT_COUNT_INSUFFICIENT"}
)

RETAINED_QC_CHECK_NAMES: frozenset[str] = frozenset(
    set(NO_BEAT_QC_CHECK_NAMES)
    | set(PHYSIO_RANGE_QC_CHECK_NAMES)
    | set(RHYTHM_QC_CHECK_NAMES)
    | set(RETAINED_MISC_QC_CHECK_NAMES)
)
assert len(RETAINED_QC_CHECK_NAMES) == sum(
    len(group)
    for group in (
        NO_BEAT_QC_CHECK_NAMES,
        PHYSIO_RANGE_QC_CHECK_NAMES,
        RHYTHM_QC_CHECK_NAMES,
        RETAINED_MISC_QC_CHECK_NAMES,
    )
)
RETAINED_QC_FLAG_NAMES: frozenset[str] = frozenset(
    set(RETAINED_QC_CHECK_NAMES) | {"ANY"}
)

_CHECK_DISPLAY_NAMES = {
    "DEV_NO_BEAT": "Device noBeatDetected",
    "PHYSIO_RANGE": "Physiologic range",
    "PHYSIO_RANGE_SBP": "Systolic pressure range",
    "PHYSIO_RANGE_DBP": "Diastolic pressure range",
    "PHYSIO_RANGE_MAP": "Mean arterial pressure range",
    "PHYSIO_RANGE_PP": "Pulse pressure range",
    "PHYSIO_RANGE_HR": "Heart rate range",
    "PHYSIO_CONSISTENCY": "Pressure ordering",
    "RHYTHM_IBI_RANGE": "Beat interval range",
    "RHYTHM_DELTA_SBP": "Systolic pressure change",
    "RHYTHM_DELTA_DBP": "Diastolic pressure change",
    "RHYTHM_DELTA_T": "Beat timing",
    "BEAT_COUNT_INSUFFICIENT": "Insufficient beat count",
}


def qc_check_display_name(check_name: str) -> str:
    return _CHECK_DISPLAY_NAMES.get(check_name, check_name)


def is_retained_qc_check_name(check_name: str) -> bool:
    """Return True when a QC check is part of NB/PR/Rh review evidence."""

    return str(check_name) in RETAINED_QC_CHECK_NAMES


def is_retained_qc_flag_name(flag_name: str) -> bool:
    """Return True when a session-level QC flag may be restored or exposed."""

    return str(flag_name) in RETAINED_QC_FLAG_NAMES


def legacy_finapres_device_qc(flags, status, *, device_masks=False) -> bool:
    """Pre-alignment NOVA evidence cannot establish which beat was excluded.

    The aggregate mask can include device decisions alongside other checks,
    so those results must be recomputed together. Detection state is separate.
    """
    if isinstance(status, dict) and status:
        return False
    return device_masks or (isinstance(flags, dict) and "DEV_NO_BEAT" in flags)


def split_retained_qc_flags(flags: dict) -> tuple[dict[str, bool], list[str]]:
    """Return retained boolean QC flags and skipped non-review flag names."""

    retained: dict[str, bool] = {}
    skipped: list[str] = []
    for flag_name, flag_value in flags.items():
        name = str(flag_name)
        if not isinstance(flag_value, bool):
            skipped.append(name)
            continue
        if is_retained_qc_flag_name(name):
            retained[name] = flag_value
        else:
            skipped.append(name)
    return retained, skipped
