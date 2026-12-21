"""Config fingerprints used to validate persisted session-state caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(obj: Any) -> Any:
    # Inspect the concrete type rather than the instance.  Dynamic proxy
    # objects (notably unittest.mock.MagicMock) claim that every attribute
    # exists and return another proxy from ``to_dict()``, which makes
    # ``json.dumps`` recurse indefinitely and can exhaust system memory.
    to_dict = getattr(type(obj), "to_dict", None)
    if callable(to_dict):
        converted = to_dict(obj)
        if converted is obj:
            raise TypeError(
                f"{type(obj).__name__}.to_dict() returned the original object"
            )
        return converted
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if hasattr(obj, "__dict__"):
        return {
            str(key): value
            for key, value in vars(obj).items()
            if not str(key).startswith("_")
        }
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def stable_config_hash(payload: Any) -> str:
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        default=_json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def detection_config_hash_from_state(app_state: Any) -> str:
    """Hash detection profiles and signal-profile assignment state."""

    from nova_services.detection_profiles import profiles_to_dict

    profiles = getattr(app_state, "detection_profiles", {})
    signal_map = getattr(app_state, "signal_profile_map", {})
    payload = profiles_to_dict(dict(profiles or {}), dict(signal_map or {}))
    implicit_getter = getattr(app_state, "get_implicit_default_profile_signals", None)
    implicit = implicit_getter() if callable(implicit_getter) else []
    payload["implicit_default_profile_signals"] = sorted(str(v) for v in implicit)
    return stable_config_hash(payload)


def qc_config_hash_from_state(app_state: Any) -> str:
    """Return the active QC config hash, if the state exposes one."""

    qc_config = getattr(app_state, "qc_config", None)
    compute_hash = getattr(qc_config, "compute_hash", None)
    if callable(compute_hash):
        return str(compute_hash())
    to_dict = getattr(qc_config, "to_dict", None)
    if callable(to_dict):
        return stable_config_hash(to_dict())
    if qc_config is None:
        return ""
    return stable_config_hash(qc_config)


def normalized_source_hashes(source_hashes: Any) -> dict[str, str]:
    """Return a stable string-keyed source hash mapping."""

    if not isinstance(source_hashes, dict):
        return {}
    return {
        str(key): str(value)
        for key, value in source_hashes.items()
        if key is not None and value is not None and str(key) and str(value)
    }


def source_hashes_from_session(session_signals: Any) -> dict[str, str]:
    """Read source file hashes attached by parser/import workers."""

    hashes = normalized_source_hashes(
        getattr(session_signals, "_nova_source_hashes", None),
    )
    if hashes:
        return hashes
    return normalized_source_hashes(getattr(session_signals, "file_hashes", None))


def source_hashes_from_recording(recording: Any) -> dict[str, str]:
    """Read source file hashes stored on a study recording entry."""

    return normalized_source_hashes(getattr(recording, "source_hashes", None))
