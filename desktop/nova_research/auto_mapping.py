"""Channel name -> SignalCategory heuristic mapping.

Shared by MAT, EDF, and generic text parsers for auto-detecting
what kind of physiological signal a channel represents.
"""
from __future__ import annotations

import re

from nova_research.signal_registry import SignalCategory

_TOKEN_LEFT = r"(?:^|[^a-z0-9])"
_TOKEN_RIGHT = r"(?=$|[^a-z0-9])"


def _tokens(*tokens: str) -> re.Pattern:
    escaped = "|".join(re.escape(token) for token in tokens)
    return re.compile(
        rf"{_TOKEN_LEFT}(?:{escaped}){_TOKEN_RIGHT}",
        re.IGNORECASE,
    )


_SATURATION = _tokens("spo2", "spo₂")
_PULSE_WAVEFORM = _tokens("ppg", "pleth", "plethysmograph", "plethysmography", "waveform")


_CATEGORY_RULES: list[tuple[re.Pattern, SignalCategory]] = [
    (_tokens("ecg", "ekg"), SignalCategory.ECG_RAW),
    (
        _tokens("accx", "accy", "accz", "accel", "accelero", "accelerometer"),
        SignalCategory.ACCELEROMETRY,
    ),
    (
        re.compile(rf"{_TOKEN_LEFT}(?:gyro[xyz]?|gyroscope){_TOKEN_RIGHT}", re.IGNORECASE),
        SignalCategory.GYROSCOPY,
    ),
    (_tokens("resp", "respraw", "respiration", "respiratory", "breathing"), SignalCategory.RESPIRATORY),
    (
        _tokens("sbp", "systolic", "resys", "fisys", "resbp", "fisbp"),
        SignalCategory.BP_SYSTOLIC,
    ),
    (
        _tokens("dbp", "diastolic", "redia", "fidia", "redbp", "fidbp"),
        SignalCategory.BP_DIASTOLIC,
    ),
    (_tokens("map", "mbp", "remap", "fimap"), SignalCategory.BP_MEAN),
    (re.compile(r"mean[^a-z0-9]+arterial", re.IGNORECASE), SignalCategory.BP_MEAN),
    (_tokens("hr"), SignalCategory.HEART_RATE),
    (re.compile(r"heart[^a-z0-9]+rate", re.IGNORECASE), SignalCategory.HEART_RATE),
    (re.compile(r"pulse[^a-z0-9]+rate", re.IGNORECASE), SignalCategory.HEART_RATE),
    (_tokens("ibi"), SignalCategory.IBI),
    (re.compile(r"(?:rr|r-r|nn)[^a-z0-9]+interval", re.IGNORECASE), SignalCategory.IBI),
    (_tokens("ppg", "pleth"), SignalCategory.PPG),
    (re.compile(r"plethysmog|pulse[^a-z0-9]*ox", re.IGNORECASE), SignalCategory.PPG),
    (_tokens("lux"), SignalCategory.LIGHT),
    (re.compile(r"ambient[^a-z0-9]*light|light[^a-z0-9]*sensor", re.IGNORECASE), SignalCategory.LIGHT),
    (_tokens("gsr", "eda"), SignalCategory.OTHER),
    (re.compile(r"skin[^a-z0-9]+conductance", re.IGNORECASE), SignalCategory.OTHER),
    (re.compile(r"stroke[^a-z0-9]+volume", re.IGNORECASE), SignalCategory.STROKE_VOLUME),
    (re.compile(r"cardiac[^a-z0-9]+output", re.IGNORECASE), SignalCategory.CARDIAC_OUTPUT),
]

_MARKER_PATTERN = re.compile(r"marker|event|trigger", re.IGNORECASE)


class AmbiguousChannelError(ValueError):
    """Raised when a channel name maps to multiple signal categories."""


def suggest_category(channel_name: str) -> SignalCategory | None:
    """Suggest a SignalCategory for a channel name, or None if unknown."""
    if not channel_name:
        return None
    if _MARKER_PATTERN.search(channel_name):
        return None
    try:
        from nova_research.signal_registry import (
            get_descriptor_by_column_or_alias,
        )
        desc = get_descriptor_by_column_or_alias(
            channel_name,
            include_dynamic=False,
        )
        if desc is None and ":" in channel_name:
            desc = get_descriptor_by_column_or_alias(
                channel_name.split(":", 1)[1],
                include_dynamic=False,
            )
    except Exception:
        desc = None
    if desc is not None:
        return desc.category
    matches: list[SignalCategory] = []
    for pattern, category in _CATEGORY_RULES:
        if pattern.search(channel_name):
            matches.append(category)
    if _SATURATION.search(channel_name):
        # A saturation series is not a pulse waveform. Avoid routing percentages
        # into the raw PPG peak detector on the strength of the device name.
        if _PULSE_WAVEFORM.search(channel_name):
            matches.append(SignalCategory.PPG)
        else:
            matches = [category for category in matches if category != SignalCategory.PPG]
            matches.append(SignalCategory.OTHER)
    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) > 1:
        labels = ", ".join(category.name for category in unique_matches)
        raise AmbiguousChannelError(
            f"Channel {channel_name!r} matches multiple signal categories: "
            f"{labels}. Rename the channel or configure the mapping manually."
        )
    if unique_matches:
        return unique_matches[0]
    return None


def suggest_unit(channel_name: str, unit_hint: str) -> str:
    """Return the source unit, falling back to registry units for known names."""
    if unit_hint:
        return unit_hint
    try:
        from nova_research.signal_registry import (
            get_descriptor_by_column_or_alias,
        )
        desc = get_descriptor_by_column_or_alias(
            channel_name,
            include_dynamic=False,
        )
        if desc is None and ":" in channel_name:
            desc = get_descriptor_by_column_or_alias(
                channel_name.split(":", 1)[1],
                include_dynamic=False,
            )
    except Exception:
        desc = None
    if desc is not None:
        return desc.unit
    return unit_hint


def is_marker_channel(channel_name: str) -> bool:
    """Return True if the channel name looks like a marker/event channel."""
    return bool(_MARKER_PATTERN.search(channel_name))
