"""Small, validated Tier 1 preset catalog for Pipeline Studio.

The presets are UI affordances only.  They describe bounded updates to the
existing Tier1Config model and are applied through Pipeline Studio's action
facade, not by the canvas itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import re
from typing import Any


@dataclass(frozen=True)
class Tier1Preset:
    """A constrained Tier 1 configuration preset."""

    preset_id: str
    title: str
    category: str
    summary: str
    updates: Mapping[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    experimental: bool = False

    def detail_lines(self) -> tuple[str, ...]:
        lines = [self.summary]
        lines.extend(self.notes[:3])
        return tuple(lines)


TIER1_PRESETS: tuple[Tier1Preset, ...] = (
    Tier1Preset(
        preset_id="ecg_recommended",
        title="ECG Recommended",
        category="ecg",
        summary="NeuroKit ECG detector with 0.5-40 Hz bandpass.",
        updates={
            "peak_method": "neurokit",
            "bandpass_low_hz": 0.5,
            "bandpass_high_hz": 40.0,
        },
        notes=("General-purpose ECG R-peak detection path.",),
    ),
    Tier1Preset(
        preset_id="ecg_noisy_hamilton",
        title="ECG Noisy",
        category="ecg",
        summary="Hamilton detector with a slightly narrower 0.5-35 Hz bandpass.",
        updates={
            "peak_method": "hamilton2002",
            "bandpass_low_hz": 0.5,
            "bandpass_high_hz": 35.0,
        },
        notes=("Alternative detector for noisier traces; review visually after applying.",),
        experimental=True,
    ),
    Tier1Preset(
        preset_id="resp_rest",
        title="Resp Rest",
        category="resp",
        summary="Resting adult breathing range with 0.05-1.0 Hz bandpass.",
        updates={
            "bandpass_low_hz": 0.05,
            "bandpass_high_hz": 1.0,
            "min_breath_interval_sec": 2.0,
            "max_breath_interval_sec": 15.0,
            "analysis_mode": "rest",
        },
        notes=("Targets roughly 4-30 breaths/min.",),
    ),
    Tier1Preset(
        preset_id="resp_sleep_slow",
        title="Resp Sleep",
        category="resp",
        summary="Slow-breathing sleep range with 0.02-0.5 Hz bandpass.",
        updates={
            "bandpass_low_hz": 0.02,
            "bandpass_high_hz": 0.5,
            "min_breath_interval_sec": 3.0,
            "max_breath_interval_sec": 30.0,
            "analysis_mode": "sleep",
            "respbelt_window_sec": 60.0,
        },
        notes=("Targets roughly 2-20 breaths/min.",),
    ),
    Tier1Preset(
        preset_id="ppg_recommended",
        title="PPG Recommended",
        category="ppg",
        summary="NeuroKit2 Elgendi PPG path with 0.5-5.0 Hz bandpass.",
        updates={
            "cleaning_method": "neurokit2_elgendi",
            "bandpass_low_hz": 0.5,
            "bandpass_high_hz": 5.0,
            "min_peak_distance_sec": 0.25,
            "max_peak_distance_sec": 2.0,
        },
        notes=("General-purpose pulse peak detection path.",),
    ),
)


def iter_tier1_presets(
    categories: Iterable[str] | None = None,
) -> tuple[Tier1Preset, ...]:
    """Return presets filtered by Tier 1 category, preserving catalog order."""

    if categories is None:
        return TIER1_PRESETS
    wanted = {
        str(category or "").strip().lower()
        for category in categories
        if str(category or "").strip()
    }
    if not wanted:
        return ()
    return tuple(preset for preset in TIER1_PRESETS if preset.category in wanted)


def tier1_preset_by_id(preset_id: str) -> Tier1Preset | None:
    key = str(preset_id or "").strip()
    for preset in TIER1_PRESETS:
        if preset.preset_id == key:
            return preset
    return None


def raw_signal_category(signal_id: str, raw_signal: Any = None) -> str:
    """Best-effort Tier 1 category for a raw signal.

    Mirrors the categories used by the Tier 1 settings owner without importing
    Qt/main-window code into the graph model.
    """

    metadata = getattr(raw_signal, "metadata", {}) if raw_signal is not None else {}
    if isinstance(metadata, Mapping):
        category = _normalise_category(metadata.get("signal_category", ""))
        if category:
            return category
        category = _normalise_category(metadata.get("category", ""))
        if category:
            return category

    for value in (
        getattr(raw_signal, "name", "") if raw_signal is not None else "",
        signal_id,
    ):
        category = _category_from_text(str(value or ""))
        if category:
            return category
    return "raw"


def raw_signal_categories(raw_signals: Mapping[str, Any] | None) -> dict[str, str]:
    if not isinstance(raw_signals, Mapping):
        return {}
    return {
        str(signal_id): raw_signal_category(str(signal_id), raw)
        for signal_id, raw in raw_signals.items()
        if str(signal_id or "").strip()
    }


def _normalise_category(value: Any) -> str:
    text = str(getattr(value, "name", value) or "").strip()
    if not text:
        return ""
    key = text.lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "ecg": "ecg",
        "ekg": "ecg",
        "ecg_raw": "ecg",
        "resp": "resp",
        "respiratory": "resp",
        "ppg": "ppg",
        "accelerometer": "accel",
        "accelerometry": "accel",
        "accel": "accel",
        "gyro": "gyro",
        "gyroscope": "gyro",
        "gyroscopy": "gyro",
    }
    return mapping.get(key, "")


def _category_from_text(text: str) -> str:
    normalised = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    tokens = set(filter(None, normalised.split("_")))
    if tokens.intersection({"ecg", "ekg"}):
        return "ecg"
    if tokens.intersection({"resp", "respiration", "respiratory", "breath"}):
        return "resp"
    if "ppg" in tokens or "photo_pleth" in normalised or "photopleth" in normalised:
        return "ppg"
    if tokens.intersection({"accel", "accelerometer", "accelerometry"}):
        return "accel"
    if tokens.intersection({"gyro", "gyroscope", "gyroscopy"}):
        return "gyro"
    return ""
