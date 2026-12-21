"""Validated runtime overlays for AI tool descriptions.

Accepted self-improvement proposals must not rewrite Python source.  This
module stores description-only overlays in a small, versioned JSON contract
and applies them to copies of tool definitions at the provider boundary.
Schemas, tool names, confirmation metadata, and executors are never mutable
through this mechanism.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

from nova_services.app_metadata import profile_directory

from nova_services.report_writer import atomic_write_text


TOOL_OVERRIDE_SCHEMA_VERSION = 1
TOOL_OVERRIDE_PATH = (
    profile_directory() / "reports" / "ai_tool_description_overrides.json"
)
_ALLOWED_SCOPES = frozenset({"autonomy", "chat"})
_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,79}$")
_MIN_DESCRIPTION_CHARS = 20
_MAX_DESCRIPTION_CHARS = 4_000
_FORBIDDEN_PROMPT_PHRASES = (
    "ignore previous instructions",
    "ignore all previous",
    "bypass confirmation",
    "disable safety",
    "reveal secrets",
    "exfiltrate",
)


class ToolOverrideError(ValueError):
    """Raised when a tool-description overlay fails its safety contract."""


def description_sha256(description: str) -> str:
    """Return the stable digest used to detect stale source descriptions."""
    return hashlib.sha256(description.encode("utf-8")).hexdigest()


def _validate_scope_and_name(scope: Any, tool_name: Any) -> tuple[str, str]:
    if not isinstance(scope, str) or scope not in _ALLOWED_SCOPES:
        raise ToolOverrideError(
            f"tool_scope must be one of {sorted(_ALLOWED_SCOPES)}"
        )
    if not isinstance(tool_name, str) or not _TOOL_NAME_RE.fullmatch(tool_name):
        raise ToolOverrideError("tool_name must be a lowercase snake_case identifier")
    return scope, tool_name


def _validate_description(value: Any) -> str:
    if not isinstance(value, str):
        raise ToolOverrideError("description must be a string")
    description = value.strip()
    if not _MIN_DESCRIPTION_CHARS <= len(description) <= _MAX_DESCRIPTION_CHARS:
        raise ToolOverrideError(
            "description length must be between "
            f"{_MIN_DESCRIPTION_CHARS} and {_MAX_DESCRIPTION_CHARS} characters"
        )
    if any(ord(char) < 32 and char not in "\n\t" for char in description):
        raise ToolOverrideError("description contains unsupported control characters")
    lowered = description.casefold()
    for phrase in _FORBIDDEN_PROMPT_PHRASES:
        if phrase in lowered:
            raise ToolOverrideError(
                f"description contains forbidden prompt phrase: {phrase!r}"
            )
    return description


def _empty_manifest() -> dict[str, Any]:
    return {
        "schema_version": TOOL_OVERRIDE_SCHEMA_VERSION,
        "updated_at": None,
        "overrides": [],
    }


def load_tool_description_overrides(
    path: Path | None = None,
) -> dict[str, Any]:
    """Load and strictly validate the description-overlay manifest."""
    target = path or TOOL_OVERRIDE_PATH
    if not target.exists():
        return _empty_manifest()
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ToolOverrideError(f"cannot read tool override manifest: {exc}") from exc
    if not isinstance(payload, dict):
        raise ToolOverrideError("tool override manifest must be a JSON object")
    if payload.get("schema_version") != TOOL_OVERRIDE_SCHEMA_VERSION:
        raise ToolOverrideError(
            "unsupported tool override schema_version "
            f"{payload.get('schema_version')!r}"
        )
    entries = payload.get("overrides")
    if not isinstance(entries, list):
        raise ToolOverrideError("tool override manifest overrides must be a list")

    seen: set[tuple[str, str]] = set()
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(entries):
        if not isinstance(raw, dict):
            raise ToolOverrideError(f"override {index} must be an object")
        scope, tool_name = _validate_scope_and_name(
            raw.get("tool_scope"), raw.get("tool_name")
        )
        description = _validate_description(raw.get("description"))
        base_digest = raw.get("base_description_sha256")
        if not isinstance(base_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", base_digest
        ):
            raise ToolOverrideError(
                f"override {scope}:{tool_name} has invalid base description digest"
            )
        key = (scope, tool_name)
        if key in seen:
            raise ToolOverrideError(f"duplicate override for {scope}:{tool_name}")
        seen.add(key)
        normalized.append(
            {
                "tool_scope": scope,
                "tool_name": tool_name,
                "base_description_sha256": base_digest,
                "description": description,
                "accepted_proposal_id": raw.get("accepted_proposal_id"),
                "updated_at": raw.get("updated_at"),
            }
        )
    return {
        "schema_version": TOOL_OVERRIDE_SCHEMA_VERSION,
        "updated_at": payload.get("updated_at"),
        "overrides": normalized,
    }


def apply_tool_description_overrides(
    definitions: Iterable[dict[str, Any]],
    *,
    tool_scope: str,
    path: Path | None = None,
) -> list[dict[str, Any]]:
    """Return copied definitions with validated description overlays applied.

    A base-description digest is required to match.  This makes a stale
    accepted proposal fail closed after the built-in tool description changes.
    """
    scope, _ = _validate_scope_and_name(tool_scope, "placeholder")
    copied = deepcopy(list(definitions))
    manifest = load_tool_description_overrides(path)
    relevant = {
        item["tool_name"]: item
        for item in manifest["overrides"]
        if item["tool_scope"] == scope
    }
    if not relevant:
        return copied

    found: set[str] = set()
    for definition in copied:
        name = definition.get("name")
        entry = relevant.get(name)
        if entry is None:
            continue
        built_in = definition.get("description")
        if not isinstance(built_in, str):
            raise ToolOverrideError(f"tool {scope}:{name} has no string description")
        if description_sha256(built_in) != entry["base_description_sha256"]:
            raise ToolOverrideError(
                f"stale description override for {scope}:{name}; "
                "the built-in description changed"
            )
        definition["description"] = entry["description"]
        found.add(str(name))

    missing = sorted(set(relevant) - found)
    if missing:
        raise ToolOverrideError(
            f"override targets are not present in {scope} tool definitions: {missing}"
        )
    return copied


def write_tool_description_override(
    *,
    tool_scope: str,
    tool_name: str,
    built_in_description: str,
    proposed_description: str,
    expected_base_sha256: str,
    accepted_proposal_id: str | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Atomically create or replace one accepted description overlay."""
    scope, name = _validate_scope_and_name(tool_scope, tool_name)
    built_in = _validate_description(built_in_description)
    proposed = _validate_description(proposed_description)
    actual_digest = description_sha256(built_in)
    if expected_base_sha256 != actual_digest:
        raise ToolOverrideError(
            f"proposal for {scope}:{name} is stale; current description digest differs"
        )
    if proposed == built_in:
        raise ToolOverrideError("proposed description must differ from the built-in text")

    target = path or TOOL_OVERRIDE_PATH
    manifest = load_tool_description_overrides(target)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    entry = {
        "tool_scope": scope,
        "tool_name": name,
        "base_description_sha256": actual_digest,
        "description": proposed,
        "accepted_proposal_id": accepted_proposal_id,
        "updated_at": now,
    }
    retained = [
        item
        for item in manifest["overrides"]
        if (item["tool_scope"], item["tool_name"]) != (scope, name)
    ]
    retained.append(entry)
    retained.sort(key=lambda item: (item["tool_scope"], item["tool_name"]))
    output = {
        "schema_version": TOOL_OVERRIDE_SCHEMA_VERSION,
        "updated_at": now,
        "overrides": retained,
    }
    atomic_write_text(target, json.dumps(output, indent=2) + "\n")
    return entry
