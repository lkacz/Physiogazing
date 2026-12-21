"""Import profile storage — save/load user-defined column mappings."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
}
_MAX_PROFILE_FILENAME_LEN = 200


class ImportChannelName(NamedTuple):
    mapping_key: str
    signal_name: str


def import_channel_names(names: list[str]) -> list[ImportChannelName]:
    """Identify source channels before selection, reserving literal names and settings keys."""
    counts = Counter(names)
    used = set(names)
    next_suffix: dict[str, int] = {}
    result = []
    for name in names:
        if counts[name] == 1 and not name.startswith("__"):
            result.append(ImportChannelName(name, name))
            continue
        first = name not in next_suffix
        suffix = next_suffix.get(name, 1)
        prefix = f"channel{name}" if name.startswith("__") else name
        key = f"{prefix}_{suffix}"
        while key in used:
            suffix += 1
            key = f"{prefix}_{suffix}"
        used.add(key)
        next_suffix[name] = suffix + 1
        result.append(ImportChannelName(key, name if first else key))
    return result


@dataclass
class ColumnAssignment:
    """User-assigned category and unit for one imported channel."""
    category: str | None = None
    unit: str = ""
    custom_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"category": self.category, "unit": self.unit,
                "custom_name": self.custom_name}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ColumnAssignment:
        return cls(category=d.get("category"), unit=d.get("unit", ""),
                   custom_name=d.get("custom_name"))


@dataclass
class ImportProfile:
    """Named import configuration with column mappings."""
    name: str
    format_type: str
    config: Any | None = None
    column_mapping: dict[str, ColumnAssignment] = field(default_factory=dict)
    is_global: bool = True
    storage_path: str | None = None  # runtime only, not serialized

    def save(self, path: str) -> None:
        d: dict[str, Any] = {
            "name": self.name,
            "format_type": self.format_type,
            "config": self.config.to_dict() if self.config is not None else None,
            "column_mapping": {k: v.to_dict() for k, v in self.column_mapping.items()},
            "is_global": self.is_global,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> ImportProfile:
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        config = None
        if d.get("config") is not None:
            from nova_research.parsers_generic import GenericTextConfig
            config = GenericTextConfig.from_dict(d["config"])
        mapping = {
            k: ColumnAssignment.from_dict(v)
            for k, v in d.get("column_mapping", {}).items()
        }
        return cls(name=d["name"], format_type=d["format_type"],
                   config=config, column_mapping=mapping,
                   is_global=d.get("is_global", True),
                   storage_path=str(Path(path)))


def profile_filename_for_name(name: str) -> str:
    """Return a deterministic filesystem-safe filename for *name*.

    The original profile name remains in the JSON payload; this function
    only derives a safe on-disk filename component for the profile file.
    """
    raw_name = str(name).strip()
    safe = _INVALID_FILENAME_CHARS_RE.sub("_", raw_name)
    safe = safe.replace(" ", "_")
    safe = os.path.basename(safe)
    safe = re.sub(r"_+", "_", safe).strip(" ._")

    changed = safe != raw_name.replace(" ", "_")
    if not safe:
        safe = "import_profile"
        changed = True
    if safe.upper() in _WINDOWS_RESERVED_NAMES:
        safe = f"profile_{safe}"
        changed = True

    if changed:
        suffix = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]
        max_base_len = _MAX_PROFILE_FILENAME_LEN - len(suffix) - 1
        safe = safe[:max_base_len].rstrip(" ._") or "import_profile"
        safe = f"{safe}_{suffix}"
    elif len(safe) > _MAX_PROFILE_FILENAME_LEN:
        suffix = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]
        max_base_len = _MAX_PROFILE_FILENAME_LEN - len(suffix) - 1
        safe = safe[:max_base_len].rstrip(" ._") or "import_profile"
        safe = f"{safe}_{suffix}"

    return f"{safe}.json"


def profile_path_for_name(directory: str | Path, name: str) -> Path:
    """Return the storage path for *name* inside *directory*."""
    return Path(directory) / profile_filename_for_name(name)


def list_profiles(directory: str) -> list[ImportProfile]:
    profiles: list[ImportProfile] = []
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return profiles
    for p in sorted(dir_path.glob("*.json")):
        try:
            profiles.append(ImportProfile.load(str(p)))
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Skipping invalid profile '%s': %s", p, exc)
    return profiles
