"""
Detection Profiles — named groups of detection/interpolation settings.

Each :class:`DetectionProfile` holds a complete set of detection parameters
(method, window, threshold, filter, window_unit, interpolation, max_gap_sec,
max_gap_beats).  Signals are mapped to profiles via a separate
``signal_profile_map`` dictionary so that many signals can share one profile.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

DEFAULT_PROFILE_NAME = "Default"


@dataclass
class DetectionProfile:
    """A named set of detection + interpolation settings."""

    name: str
    settings: Dict[str, Any] = field(default_factory=dict)

    def copy(self, new_name: str) -> "DetectionProfile":
        """Return a deep copy with *new_name*."""
        return DetectionProfile(name=new_name, settings=copy.deepcopy(self.settings))


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def create_default_profile() -> DetectionProfile:
    """Create the built-in *Default* profile from FALLBACK_SETTINGS."""
    from nova_services.detection import FALLBACK_SETTINGS

    return DetectionProfile(
        name=DEFAULT_PROFILE_NAME,
        settings=dict(FALLBACK_SETTINGS),
    )


def _ensure_complete_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    """Fill any missing keys from FALLBACK_SETTINGS so the dict is complete."""
    from nova_services.detection import FALLBACK_SETTINGS

    merged = dict(FALLBACK_SETTINGS)
    merged.update(settings)
    return merged


def missing_profile_setting_keys(settings: Dict[str, Any]) -> list[str]:
    """Return required profile-setting keys absent from *settings*."""
    from nova_services.detection import FALLBACK_SETTINGS

    if not isinstance(settings, dict):
        return []
    return [
        key
        for key in FALLBACK_SETTINGS
        if key not in settings
    ]


# ------------------------------------------------------------------
# Serialization
# ------------------------------------------------------------------

def profiles_to_dict(
    profiles: Dict[str, DetectionProfile],
    signal_map: Dict[str, str],
) -> Dict[str, Any]:
    """Serialize profiles + signal map to a plain dict for study JSON."""
    return {
        "detection_profiles": {
            name: dict(p.settings) for name, p in profiles.items()
        },
        "signal_profile_map": dict(signal_map),
    }


def profiles_from_dict(
    data: Dict[str, Any],
) -> Tuple[Dict[str, DetectionProfile], Dict[str, str]]:
    """Deserialize profiles + signal map from study JSON.

    Returns ``(profiles_dict, signal_profile_map)``.
    """
    if "detection_profiles" not in data:
        raise ValueError("missing required detection_profiles.")
    raw_profiles = data.get("detection_profiles")
    if not isinstance(raw_profiles, dict):
        raise ValueError("detection_profiles must be an object.")
    if "signal_profile_map" not in data:
        raise ValueError("missing required signal_profile_map.")
    raw_signal_map = data.get("signal_profile_map")
    if not isinstance(raw_signal_map, dict):
        raise ValueError("signal_profile_map must be an object.")
    signal_map = dict(raw_signal_map)

    profiles: Dict[str, DetectionProfile] = {}
    for name, settings in raw_profiles.items():
        profiles[name] = DetectionProfile(
            name=name,
            settings=_ensure_complete_settings(settings),
        )

    if DEFAULT_PROFILE_NAME not in profiles:
        raise ValueError(
            "detection_profiles must define the required Default profile."
        )

    unknown_profile_refs = sorted(
        {
            str(profile_name)
            for profile_name in signal_map.values()
            if profile_name not in profiles
        }
    )
    if unknown_profile_refs:
        raise ValueError(
            "signal_profile_map references unknown detection profile(s): "
            + ", ".join(unknown_profile_refs)
        )

    return profiles, signal_map
