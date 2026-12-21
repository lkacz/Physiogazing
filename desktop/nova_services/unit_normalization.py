"""Canonical unit conversion for imported physiological channels.

NOVA's scientific routines operate in explicit canonical units.  Imported
units therefore cannot remain descriptive metadata: values are converted at
the ingestion boundary, or ingestion fails for categories whose algorithms
have unit-dependent thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import unicodedata

import numpy as np

from nova_research.signal_registry import SignalCategory


class UnitNormalizationError(ValueError):
    """Raised when an imported unit is unsafe for a mapped category."""


@dataclass(frozen=True)
class UnitNormalizationResult:
    values: np.ndarray
    original_unit: str
    canonical_unit: str
    scale_factor: float


def _unit_key(unit: str) -> str:
    text = unicodedata.normalize("NFKC", str(unit or "")).strip().lower()
    text = text.replace("μ", "u").replace("µ", "u")
    text = text.replace("°", "deg")
    text = text.replace("−", "-")
    for source, target in (
        ("millilitres", "ml"),
        ("milliliters", "ml"),
        ("millilitre", "ml"),
        ("milliliter", "ml"),
        ("microlitres", "ul"),
        ("microliters", "ul"),
        ("microlitre", "ul"),
        ("microliter", "ul"),
        ("litres", "l"),
        ("liters", "l"),
        ("litre", "l"),
        ("liter", "l"),
    ):
        text = text.replace(source, target)
    text = text.replace("degrees", "deg").replace("degree", "deg")
    text = text.replace("seconds", "s").replace("second", "s")
    text = text.replace("secs", "s").replace("sec", "s")
    text = text.replace("minutes", "min").replace("minute", "min")
    text = text.replace("beats", "beat")
    text = text.replace("per cent", "percent")
    # Word-bounded: a bare replace would fold "percent" into "/cent" and make
    # the registered "percent" spelling unreachable.
    text = re.sub(r"\bper\b", "/", text)
    text = text.replace("·", "*").replace(".", "*")
    text = re.sub(r"[\s_]", "", text)
    text = text.replace("^-1", "-1")
    text = text.replace("^-2", "-2")
    text = re.sub(r"\^([0-9]+)", r"\1", text)
    return text


_BP_FACTORS = {
    "mmhg": 1.0,
    "kpa": 7.500616827041698,
    "pa": 0.007500616827041698,
    "cmh2o": 0.7355592400690849,
}
_TIME_MS_FACTORS = {
    "ms": 1.0,
    "millis": 1.0,
    "s": 1000.0,
    "us": 0.001,
    "micros": 0.001,
}
_HR_FACTORS = {
    "bpm": 1.0,
    "beat/min": 1.0,
    "beatmin-1": 1.0,
    "1/min": 1.0,
    "min-1": 1.0,
    "hz": 60.0,
    "1/s": 60.0,
    "s-1": 60.0,
}
_ECG_FACTORS = {
    "mv": 1.0,
    "millivolt": 1.0,
    "millivolts": 1.0,
    "v": 1000.0,
    "volt": 1000.0,
    "volts": 1000.0,
    "uv": 0.001,
    "microvolt": 0.001,
    "microvolts": 0.001,
}
_ACCEL_FACTORS = {
    "g": 1.0,
    "mg": 0.001,
    "m/s2": 1.0 / 9.80665,
    "m/s/s": 1.0 / 9.80665,
    "m*s-2": 1.0 / 9.80665,
    "ms-2": 1.0 / 9.80665,
    "cm/s2": 0.01 / 9.80665,
    "cm/s/s": 0.01 / 9.80665,
    "cms-2": 0.01 / 9.80665,
}
_GYRO_FACTORS = {
    "deg/s": 1.0,
    "degs-1": 1.0,
    "dps": 1.0,
    "rad/s": 180.0 / math.pi,
    "rads-1": 180.0 / math.pi,
    "deg/min": 1.0 / 60.0,
}
_VOLUME_ML_FACTORS = {
    "ml": 1.0,
    "l": 1000.0,
    "ul": 0.001,
    "cm3": 1.0,
}
_CARDIAC_OUTPUT_FACTORS = {
    "l/min": 1.0,
    "ml/min": 0.001,
    "l/s": 60.0,
    "ml/s": 0.06,
}
_CARDIAC_INDEX_FACTORS = {
    "l/min/m2": 1.0,
    "ml/min/m2": 0.001,
    "l/s/m2": 60.0,
    "ml/s/m2": 0.06,
}
_RESISTANCE_FACTORS = {
    "mmhg*s/ml": 1.0,
    "mmhg*s/l": 0.001,
    "dyn*s/cm5": 0.0007500616827041698,
}
_RESISTANCE_INDEX_FACTORS = {
    "mmhg*s*m2/ml": 1.0,
    "mmhg*s/ml*m2": 1.0,
    "mmhg*s/l*m2": 0.001,
    "dyn*s/cm5*m2": 0.0007500616827041698,
}
_CONTRACTILITY_FACTORS = {
    "mmhg/s": 1.0,
    "kpa/s": 7.500616827041698,
    "pa/s": 0.007500616827041698,
}
_PRESSURE_TIME_FACTORS = {
    "mmhg*s": 1.0,
    "kpa*s": 7.500616827041698,
    "pa*s": 0.007500616827041698,
    "mmhg*ms": 0.001,
}
_RATE_PRESSURE_FACTORS = {
    "mmhg/min": 1.0,
    "mmhg*bpm": 1.0,
    "kpa/min": 7.500616827041698,
    "kpa*bpm": 7.500616827041698,
}
_COMPLIANCE_FACTORS = {
    "ml/mmhg": 1.0,
    "l/mmhg": 1000.0,
    "ml/kpa": 1.0 / 7.500616827041698,
    "l/kpa": 1000.0 / 7.500616827041698,
}
_AREA_M2_FACTORS = {
    "m2": 1.0,
    "cm2": 1e-4,
    "mm2": 1e-6,
}
_AREA_MM2_FACTORS = {
    "mm2": 1.0,
    "cm2": 100.0,
    "m2": 1e6,
}
_BAROREFLEX_FACTORS = {
    "ms/mmhg": 1.0,
    "s/mmhg": 1000.0,
    "ms/kpa": 1.0 / 7.500616827041698,
    "s/kpa": 1000.0 / 7.500616827041698,
}
_LIGHT_FACTORS = {
    "lux": 1.0,
    "lx": 1.0,
    "klux": 1000.0,
    "klx": 1000.0,
}

_CATEGORY_CONVERSIONS: dict[
    SignalCategory, tuple[str, dict[str, float]]
] = {
    SignalCategory.BP_SYSTOLIC: ("mmHg", _BP_FACTORS),
    SignalCategory.BP_DIASTOLIC: ("mmHg", _BP_FACTORS),
    SignalCategory.BP_MEAN: ("mmHg", _BP_FACTORS),
    SignalCategory.PULSE_PRESSURE: ("mmHg", _BP_FACTORS),
    SignalCategory.IBI: ("ms", _TIME_MS_FACTORS),
    SignalCategory.EJECTION_TIME: ("ms", _TIME_MS_FACTORS),
    SignalCategory.HEART_RATE: ("bpm", _HR_FACTORS),
    SignalCategory.ECG_RAW: ("mV", _ECG_FACTORS),
    SignalCategory.ACCELEROMETRY: ("g", _ACCEL_FACTORS),
    SignalCategory.GYROSCOPY: ("deg/s", _GYRO_FACTORS),
    SignalCategory.CARDIAC_OUTPUT: ("L/min", _CARDIAC_OUTPUT_FACTORS),
    SignalCategory.CARDIAC_INDEX: ("L/min/m^2", _CARDIAC_INDEX_FACTORS),
    SignalCategory.VASCULAR_RESISTANCE: (
        "mmHg*s/mL",
        _RESISTANCE_FACTORS,
    ),
    SignalCategory.VASCULAR_RESISTANCE_INDEX: (
        "mmHg*s*m^2/mL",
        _RESISTANCE_INDEX_FACTORS,
    ),
    SignalCategory.CONTRACTILITY: ("mmHg/s", _CONTRACTILITY_FACTORS),
    SignalCategory.RATE_PRESSURE_PRODUCT: (
        "mmHg/min",
        _RATE_PRESSURE_FACTORS,
    ),
    SignalCategory.IMPEDANCE: ("mmHg*s/mL", _RESISTANCE_FACTORS),
    SignalCategory.COMPLIANCE: ("mL/mmHg", _COMPLIANCE_FACTORS),
    SignalCategory.PERIPHERAL_RESISTANCE: (
        "mmHg*s/mL",
        _RESISTANCE_FACTORS,
    ),
    SignalCategory.BODY_SURFACE_AREA: ("m^2", _AREA_M2_FACTORS),
    SignalCategory.AORTA_AREA: ("mm^2", _AREA_MM2_FACTORS),
    SignalCategory.BAROREFLEX: ("ms/mmHg", _BAROREFLEX_FACTORS),
    SignalCategory.LIGHT: ("lux", _LIGHT_FACTORS),
}

_STROKE_VOLUME_VARIANTS: dict[str, tuple[str, float]] = {
    **{key: ("mL", factor) for key, factor in _VOLUME_ML_FACTORS.items()},
    "ml/m2": ("mL/m^2", 1.0),
    "l/m2": ("mL/m^2", 1000.0),
    "ul/m2": ("mL/m^2", 0.001),
}
_PRESSURE_TIME_VARIANTS: dict[str, tuple[str, float]] = {
    **{
        key: ("mmHg*s", factor)
        for key, factor in _PRESSURE_TIME_FACTORS.items()
    },
    "%": ("%", 1.0),
    "percent": ("%", 1.0),
    "ratio": ("ratio", 1.0),
    "1": ("ratio", 1.0),
}


def normalize_imported_values(
    category: SignalCategory,
    unit: str,
    values: np.ndarray,
) -> UnitNormalizationResult:
    """Convert *values* to the canonical unit required by *category*.

    Categories without unit-sensitive NOVA algorithms retain their declared
    unit and values.  Unit-sensitive categories reject missing or unknown
    units instead of guessing.
    """
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise UnitNormalizationError(
            f"Values for {category.name} must be numeric"
        ) from exc
    if array.ndim != 1:
        raise UnitNormalizationError(
            f"Values for {category.name} must be one-dimensional, "
            f"got shape {array.shape}"
        )

    original = str(unit or "").strip()
    key = _unit_key(original)
    variant_conversion = None
    if category == SignalCategory.STROKE_VOLUME:
        variant_conversion = _STROKE_VOLUME_VARIANTS.get(key)
        supported_variants = _STROKE_VOLUME_VARIANTS
    elif category == SignalCategory.PRESSURE_TIME_INDEX:
        variant_conversion = _PRESSURE_TIME_VARIANTS.get(key)
        supported_variants = _PRESSURE_TIME_VARIANTS
    else:
        supported_variants = None
    if supported_variants is not None:
        if not key:
            raise UnitNormalizationError(
                f"A unit is required for {category.name}; unit meaning cannot "
                "be inferred from the category alone"
            )
        if variant_conversion is None:
            supported = ", ".join(sorted(supported_variants))
            raise UnitNormalizationError(
                f"Unsupported unit {original!r} for {category.name}. "
                f"Supported unit spellings: {supported}"
            )
        canonical, factor = variant_conversion
        return UnitNormalizationResult(
            values=array * float(factor),
            original_unit=original,
            canonical_unit=canonical,
            scale_factor=float(factor),
        )

    conversion = _CATEGORY_CONVERSIONS.get(category)
    if conversion is None:
        return UnitNormalizationResult(
            values=array.copy(),
            original_unit=original,
            canonical_unit=original,
            scale_factor=1.0,
        )

    canonical, factors = conversion
    if not key:
        raise UnitNormalizationError(
            f"A unit is required for {category.name}; expected {canonical} "
            "or a supported convertible unit"
        )
    factor = factors.get(key)
    if factor is None:
        supported = ", ".join(sorted(factors))
        raise UnitNormalizationError(
            f"Unsupported unit {original!r} for {category.name}; canonical "
            f"unit is {canonical}. Supported unit spellings: {supported}"
        )
    return UnitNormalizationResult(
        values=array * float(factor),
        original_unit=original,
        canonical_unit=canonical,
        scale_factor=float(factor),
    )
