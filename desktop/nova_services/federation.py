"""Authenticated cross-installation sharing for autonomy memory and worklogs.

Federation bundles use HMAC-SHA256 with an explicitly shared 256-bit key.  An
HMAC proves that a holder of that shared key created the bundle; it does *not*
identify an individual author and it does not make imported observations
scientifically valid.  Callers must provide an issuer allowlist through
``FederationTrustPolicy``.

The service deliberately shares only sanitized durable/repository memory.
Core policy, study memory, run journals, raw study data, and credentials are
never included.  Imported entries are validated as untrusted historical data,
namespaced, and appended atomically without overwriting or evicting local
memory.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from nova_services.autonomy_memory import (
    MAX_MEMORY_CONTENT_CHARS,
    MAX_MEMORY_RESULTS,
    MAX_REPOSITORY_ENTRIES,
    AutonomyMemoryStore,
    MemoryEntry,
    validate_provider_memory_payload,
)
from nova_services.diagnostic_recorder import diag
from nova_services.worklog_export import import_worklog, sanitize_text

BUNDLE_FORMAT = "nova-federation"
BUNDLE_FORMAT_VERSION = 1
SIGNATURE_ALGORITHM = "hmac-sha256"
KEY_FORMAT = "nova-federation-shared-key"
KEY_FORMAT_VERSION = 1
REPLAY_FORMAT = "nova-federation-replay-ledger"
REPLAY_FORMAT_VERSION = 1
MEMORY_FORMAT = "nova-federation-memory"
MEMORY_FORMAT_VERSION = 1

MANIFEST_PATH = "manifest.json"
SIGNATURE_PATH = "signature.json"
MEMORY_PATH = "memory.json"
WORKLOG_PREFIX = "worklogs/"
IDENTITY_FILENAME = "federation_identity.json"
REPLAY_FILENAME = "federation_replay.json"

MIN_SHARED_KEY_BYTES = 32
MAX_SHARED_KEY_BYTES = 128
MAX_ARCHIVE_ENTRY_BYTES = 50 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 150 * 1024 * 1024
MAX_MANIFEST_BYTES = 256 * 1024
MAX_MEMORY_BYTES = 10 * 1024 * 1024
MAX_WORKLOGS = 20
MAX_WORKLOG_EVENTS = 100_000
MAX_WORKLOG_TOOL_CALLS_PER_EVENT = 1_000
MAX_MEMORY_ENTRIES = 300
MAX_REPLAY_ENTRIES = 10_000
MAX_REPLAY_BYTES = 5 * 1024 * 1024
DEFAULT_BUNDLE_LIFETIME = timedelta(days=7)
DEFAULT_MAX_BUNDLE_AGE = timedelta(days=30)
DEFAULT_CLOCK_SKEW = timedelta(minutes=5)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_HEX_24_RE = re.compile(r"^[0-9a-f]{24}$")
_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_FEDERATION_LOCK = threading.RLock()
_SIGNING_DOMAIN = b"NOVA-FEDERATION\x00v1\x00"
_KNOWN_WORKLOG_PATHS = frozenset({
    "manifest.json",
    "acknowledgement.json",
    "llm_interactions.jsonl",
    "corrections.json",
    "outcomes.json",
    "decisions.jsonl",
})


class FederationError(ValueError):
    """Base class for a rejected federation operation."""


class FederationIntegrityError(FederationError):
    """The signed manifest or a declared payload failed integrity checks."""


class FederationTrustError(FederationError):
    """The signer, issuer, algorithm, or validity window is not trusted."""


class FederationReplayError(FederationError):
    """The bundle was already consumed by this installation."""


class FederationCapacityError(FederationError):
    """Import would evict existing local repository memory."""


def _validate_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SAFE_ID_RE.fullmatch(value) is None:
        raise FederationError(
            f"{label} must match {_SAFE_ID_RE.pattern!r}"
        )
    return value


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise FederationIntegrityError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(_value: str) -> None:
    raise FederationIntegrityError("Non-finite JSON numbers are not allowed")


def _load_json_bytes(data: bytes, label: str) -> Any:
    try:
        return json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except FederationIntegrityError:
        raise
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
        ValueError,
    ) as exc:
        raise FederationIntegrityError(f"Invalid {label} JSON") from exc


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        raise FederationError("Datetime values must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_iso_utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or len(value) > 64:
        raise FederationIntegrityError(f"Invalid {label}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise FederationIntegrityError(f"Invalid {label}") from exc
    if parsed.tzinfo is None:
        raise FederationIntegrityError(f"{label} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _is_link(path: Path) -> bool:
    is_junction = getattr(path, "is_junction", None)
    return path.is_symlink() or bool(callable(is_junction) and is_junction())


def _diagnostic_event(action: str, data: Mapping[str, Any]) -> None:
    """Record privacy-safe federation metadata without affecting the operation."""
    try:
        diag.event(action, dict(data))
    except Exception:
        pass


def _atomic_write(path: Path, data: bytes, *, private: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and _is_link(path):
        raise FederationError("Federation files cannot be symbolic links")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if private:
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    pass
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        if private:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@dataclass(frozen=True)
class SharedFederationKey:
    """One symmetric HMAC key and its optional issuer restriction."""

    key_id: str
    secret: bytes = field(repr=False)
    allowed_issuers: frozenset[str] = field(default_factory=frozenset)
    not_before: datetime | None = None
    not_after: datetime | None = None

    def __post_init__(self) -> None:
        _validate_id(self.key_id, "key_id")
        if not isinstance(self.secret, bytes):
            raise FederationError("Shared federation secret must be bytes")
        if not MIN_SHARED_KEY_BYTES <= len(self.secret) <= MAX_SHARED_KEY_BYTES:
            raise FederationError(
                "Shared federation secret must contain between "
                f"{MIN_SHARED_KEY_BYTES} and {MAX_SHARED_KEY_BYTES} bytes"
            )
        issuers = frozenset(
            _validate_id(item, "allowed issuer")
            for item in self.allowed_issuers
        )
        object.__setattr__(self, "allowed_issuers", issuers)
        for label, value in (
            ("not_before", self.not_before),
            ("not_after", self.not_after),
        ):
            if value is not None and value.tzinfo is None:
                raise FederationError(f"{label} must be timezone-aware")
        if (
            self.not_before is not None
            and self.not_after is not None
            and self.not_after <= self.not_before
        ):
            raise FederationError("Key not_after must be later than not_before")

    @classmethod
    def generate(
        cls,
        key_id: str,
        *,
        allowed_issuers: Sequence[str] = (),
    ) -> "SharedFederationKey":
        return cls(
            key_id=key_id,
            secret=secrets.token_bytes(MIN_SHARED_KEY_BYTES),
            allowed_issuers=frozenset(allowed_issuers),
        )


@dataclass(frozen=True)
class FederationTrustPolicy:
    """Explicit verification policy for received federation bundles.

    At least one issuer must be allowed either globally or on the selected
    key. Possession of a key is group authentication only. Separate keys can
    reduce each trust group, but HMAC cannot provide individual attribution or
    non-repudiation because every verifier can also produce a valid signature.
    """

    trusted_keys: Mapping[str, SharedFederationKey]
    allowed_issuers: frozenset[str] = field(default_factory=frozenset)
    allow_memory: bool = True
    allow_worklogs: bool = True
    require_expiration: bool = True
    max_bundle_age: timedelta = DEFAULT_MAX_BUNDLE_AGE
    clock_skew: timedelta = DEFAULT_CLOCK_SKEW
    replay_store: Path | None = None

    def __post_init__(self) -> None:
        keys = dict(self.trusted_keys)
        if not keys:
            raise FederationTrustError("Trust policy has no trusted keys")
        for key_id, key in keys.items():
            if key_id != key.key_id:
                raise FederationTrustError("Trusted-key map key_id mismatch")
        issuers = frozenset(
            _validate_id(item, "allowed issuer")
            for item in self.allowed_issuers
        )
        if not issuers and not all(key.allowed_issuers for key in keys.values()):
            raise FederationTrustError(
                "Trust policy requires an explicit issuer allowlist"
            )
        if self.max_bundle_age <= timedelta(0):
            raise FederationTrustError("max_bundle_age must be positive")
        if self.clock_skew < timedelta(0):
            raise FederationTrustError("clock_skew cannot be negative")
        object.__setattr__(self, "trusted_keys", MappingProxyType(keys))
        object.__setattr__(self, "allowed_issuers", issuers)
        if self.replay_store is not None:
            object.__setattr__(self, "replay_store", Path(self.replay_store))

    @classmethod
    def for_shared_key(
        cls,
        key: SharedFederationKey,
        *,
        allowed_issuers: Sequence[str],
        replay_store: str | Path | None = None,
        allow_memory: bool = True,
        allow_worklogs: bool = True,
    ) -> "FederationTrustPolicy":
        return cls(
            trusted_keys={key.key_id: key},
            allowed_issuers=frozenset(allowed_issuers),
            replay_store=Path(replay_store) if replay_store is not None else None,
            allow_memory=allow_memory,
            allow_worklogs=allow_worklogs,
        )


@dataclass(frozen=True)
class VerifiedFederationBundle:
    """A fully authenticated bundle whose payload digests were checked."""

    path: Path
    manifest: Mapping[str, Any]
    manifest_sha256: str
    key_id: str
    memory_payload: Mapping[str, Any] | None
    worklogs: tuple[tuple[str, bytes], ...]
    replay_id: str

    def summary(self) -> dict[str, Any]:
        return {
            "format": BUNDLE_FORMAT,
            "format_version": BUNDLE_FORMAT_VERSION,
            "bundle_id": self.manifest["bundle_id"],
            "issuer_id": self.manifest["issuer_id"],
            "key_id": self.key_id,
            "manifest_sha256": self.manifest_sha256,
            "memory_entries": (
                len(self.memory_payload.get("entries", []))
                if self.memory_payload is not None
                else 0
            ),
            "worklogs": len(self.worklogs),
            "created_at": self.manifest["created_at"],
            "expires_at": self.manifest.get("expires_at"),
        }


@dataclass(frozen=True)
class FederationImportResult:
    bundle_id: str
    issuer_id: str
    key_id: str
    memory_entries_added: int
    worklog_patterns_added: int
    duplicates_skipped: int
    worklogs_processed: int
    replay_recorded: bool = True

    @property
    def entries_added(self) -> int:
        return self.memory_entries_added + self.worklog_patterns_added

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "issuer_id": self.issuer_id,
            "key_id": self.key_id,
            "entries_added": self.entries_added,
            "memory_entries_added": self.memory_entries_added,
            "worklog_patterns_added": self.worklog_patterns_added,
            "duplicates_skipped": self.duplicates_skipped,
            "worklogs_processed": self.worklogs_processed,
            "replay_recorded": self.replay_recorded,
        }


def save_shared_key(
    key: SharedFederationKey,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a private shared-key file for the CLI.

    The file contains credential material and must be transferred separately
    from federation bundles over a trusted channel.
    """
    unresolved = Path(path).expanduser()
    if unresolved.exists() and _is_link(unresolved):
        raise FederationError("Shared key files cannot be symbolic links")
    target = unresolved.resolve()
    if target.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite shared key: {target}")
    payload = {
        "format": KEY_FORMAT,
        "format_version": KEY_FORMAT_VERSION,
        "key_id": key.key_id,
        "secret_base64": base64.b64encode(key.secret).decode("ascii"),
        "allowed_issuers": sorted(key.allowed_issuers),
        "not_before": _iso_utc(key.not_before) if key.not_before else None,
        "not_after": _iso_utc(key.not_after) if key.not_after else None,
        "trust_model": "shared-key-group-authentication",
    }
    _atomic_write(target, _canonical_json(payload) + b"\n", private=True)
    return target


def load_shared_key(path: str | Path) -> SharedFederationKey:
    """Load and validate a private shared-key file."""
    unresolved = Path(path).expanduser()
    if _is_link(unresolved):
        raise FederationError("Shared key files cannot be symbolic links")
    source = unresolved.resolve()
    if source.stat().st_size > 64 * 1024:
        raise FederationError("Shared key file exceeds the size limit")
    try:
        raw = source.read_bytes()
    except FileNotFoundError:
        raise
    if len(raw) > 64 * 1024:
        raise FederationError("Shared key file exceeds the size limit")
    data = _load_json_bytes(raw, "shared-key")
    if not isinstance(data, dict):
        raise FederationError("Shared key file must contain a JSON object")
    if data.get("format") != KEY_FORMAT or data.get("format_version") != 1:
        raise FederationError("Unsupported shared key file format")
    try:
        secret = base64.b64decode(data.get("secret_base64", ""), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise FederationError("Shared key contains invalid base64") from exc
    issuers = data.get("allowed_issuers", [])
    if not isinstance(issuers, list):
        raise FederationError("allowed_issuers must be a list")
    not_before = (
        _parse_iso_utc(data["not_before"], "key not_before")
        if data.get("not_before")
        else None
    )
    not_after = (
        _parse_iso_utc(data["not_after"], "key not_after")
        if data.get("not_after")
        else None
    )
    return SharedFederationKey(
        key_id=data.get("key_id", ""),
        secret=secret,
        allowed_issuers=frozenset(issuers),
        not_before=not_before,
        not_after=not_after,
    )


def get_or_create_installation_id(memory_store: AutonomyMemoryStore) -> str:
    """Return a stable random pseudonymous ID for one memory installation."""
    path = memory_store.autonomy_dir / IDENTITY_FILENAME
    with _FEDERATION_LOCK:
        if path.exists():
            if _is_link(path):
                raise FederationError("Federation identity cannot be a link")
            if path.stat().st_size > 64 * 1024:
                raise FederationError("Federation identity exceeds the size limit")
            data = _load_json_bytes(path.read_bytes(), "federation identity")
            if not isinstance(data, dict) or data.get("format_version") != 1:
                raise FederationError("Invalid federation identity file")
            return _validate_id(data.get("installation_id"), "installation_id")
        installation_id = "installation-" + secrets.token_hex(16)
        data = {
            "format": "nova-federation-installation",
            "format_version": 1,
            "installation_id": installation_id,
            "created_at": _iso_utc(_now_utc()),
        }
        _atomic_write(path, _canonical_json(data) + b"\n", private=True)
        return installation_id


def _sanitize_memory_entry(
    entry: MemoryEntry,
    *,
    layer: str,
    signing_key: SharedFederationKey,
) -> dict[str, Any] | None:
    # Keys often contain participant/study labels.  Do not attempt to infer
    # which labels are identifying: export a generic display label and use a
    # keyed pseudonymous source reference for stable merging instead.
    label = f"shared-{layer}-memory"
    content = sanitize_text(str(entry.content), {}).strip()
    tags = [
        sanitize_text(str(tag), {})[:128].strip()
        for tag in entry.tags[:32]
    ]
    tags = [tag for tag in tags if tag]
    limitations = sanitize_text(str(entry.limitations or ""), {}).strip()
    if not content:
        return None
    try:
        label, content, tags = validate_provider_memory_payload(
            label, content, tags
        )
        if limitations:
            _, limitations, _ = validate_provider_memory_payload(
                "shared-memory-limitations", limitations, []
            )
    except ValueError:
        # High-confidence path/secret/instruction material is never exported.
        return None
    source_material = (
        b"memory-key\x00"
        + layer.encode("ascii")
        + b"\x00"
        + str(entry.key).encode("utf-8", "replace")
    )
    source_ref = hmac.new(
        signing_key.secret, source_material, hashlib.sha256
    ).hexdigest()[:24]
    evidence_refs = []
    for ref in entry.evidence_refs[:MAX_MEMORY_RESULTS]:
        evidence_refs.append(
            "shared-evidence:"
            + hmac.new(
                signing_key.secret,
                b"evidence-ref\x00" + str(ref).encode("utf-8", "replace"),
                hashlib.sha256,
            ).hexdigest()[:24]
        )
    try:
        evidence_count = int(entry.evidence_count)
    except (TypeError, ValueError):
        evidence_count = 0
    return {
        "source_ref": source_ref,
        "label": label,
        "content": content,
        "layer": layer,
        "tags": tags,
        "evidence_count": max(0, min(evidence_count, 1_000_000)),
        "evidence_refs": evidence_refs,
        "limitations": limitations,
    }


def _read_zip_member(
    archive: zipfile.ZipFile,
    name: str,
    label: str,
) -> bytes:
    try:
        return archive.read(name)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, KeyError) as exc:
        raise FederationIntegrityError(f"Could not read {label}") from exc


def _validate_worklog_bytes(data: bytes, label: str) -> None:
    if len(data) > MAX_ARCHIVE_ENTRY_BYTES:
        raise FederationError(f"{label} exceeds the worklog size limit")
    try:
        with zipfile.ZipFile(io.BytesIO(data), "r") as archive:
            infos = archive.infolist()
            if len(infos) > len(_KNOWN_WORKLOG_PATHS):
                raise FederationIntegrityError(f"{label} has too many entries")
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise FederationIntegrityError(f"{label} has duplicate entries")
            if any(name not in _KNOWN_WORKLOG_PATHS for name in names):
                raise FederationIntegrityError(
                    f"{label} contains an unsupported or unsafe entry"
                )
            total = 0
            for info in infos:
                if info.flag_bits & 0x1:
                    raise FederationIntegrityError(
                        f"{label} contains an encrypted entry"
                    )
                if info.file_size > MAX_ARCHIVE_ENTRY_BYTES:
                    raise FederationIntegrityError(
                        f"{label} contains an oversized entry"
                    )
                total += info.file_size
            if total > MAX_ARCHIVE_TOTAL_BYTES:
                raise FederationIntegrityError(f"{label} is oversized")
            if "manifest.json" not in names or "acknowledgement.json" not in names:
                raise FederationIntegrityError(
                    f"{label} is missing its manifest or acknowledgement"
                )
            if (
                archive.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES
                or archive.getinfo("acknowledgement.json").file_size
                > MAX_MANIFEST_BYTES
            ):
                raise FederationIntegrityError(
                    f"{label} manifest or acknowledgement is oversized"
                )
            manifest = _load_json_bytes(
                _read_zip_member(
                    archive, "manifest.json", f"{label} manifest"
                ),
                f"{label} manifest",
            )
            ack = _load_json_bytes(
                _read_zip_member(
                    archive,
                    "acknowledgement.json",
                    f"{label} acknowledgement",
                ),
                f"{label} acknowledgement",
            )
            if (
                not isinstance(manifest, dict)
                or manifest.get("format") != "nova-worklog"
                or manifest.get("format_version") != 1
            ):
                raise FederationIntegrityError(f"{label} has unsupported format")
            if (
                not isinstance(ack, dict)
                or not ack.get("acknowledged_at")
                or ack.get("researcher_confirmed_review") is not True
            ):
                raise FederationIntegrityError(
                    f"{label} lacks explicit researcher review"
                )
            if "corrections.json" in names:
                corrections = _load_json_bytes(
                    _read_zip_member(
                        archive,
                        "corrections.json",
                        f"{label} corrections",
                    ),
                    f"{label} corrections",
                )
                if not isinstance(corrections, list):
                    raise FederationIntegrityError(
                        f"{label} corrections must be a list of objects"
                    )
                if len(corrections) > MAX_WORKLOG_EVENTS:
                    raise FederationIntegrityError(
                        f"{label} has too many correction events"
                    )
                if any(not isinstance(item, dict) for item in corrections):
                    raise FederationIntegrityError(
                        f"{label} corrections must be a list of objects"
                    )
            for jsonl_name in ("llm_interactions.jsonl", "decisions.jsonl"):
                if jsonl_name not in names:
                    continue
                try:
                    text = _read_zip_member(
                        archive,
                        jsonl_name,
                        f"{label} {jsonl_name}",
                    ).decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise FederationIntegrityError(
                        f"{label} {jsonl_name} is not UTF-8"
                    ) from exc
                for line_number, line in enumerate(text.splitlines(), start=1):
                    if line_number > MAX_WORKLOG_EVENTS:
                        raise FederationIntegrityError(
                            f"{label} {jsonl_name} has too many events"
                        )
                    if not line.strip():
                        continue
                    event = _load_json_bytes(
                        line.encode("utf-8"),
                        f"{label} {jsonl_name} line {line_number}",
                    )
                    if not isinstance(event, dict):
                        raise FederationIntegrityError(
                            f"{label} {jsonl_name} entries must be objects"
                        )
                    if jsonl_name == "llm_interactions.jsonl":
                        tool_calls = event.get("tool_calls", [])
                        if not isinstance(tool_calls, list):
                            raise FederationIntegrityError(
                                f"{label} tool_calls must be a list of objects"
                            )
                        if len(tool_calls) > MAX_WORKLOG_TOOL_CALLS_PER_EVENT:
                            raise FederationIntegrityError(
                                f"{label} event has too many tool calls"
                            )
                        if any(
                            not isinstance(item, dict) for item in tool_calls
                        ):
                            raise FederationIntegrityError(
                                f"{label} tool_calls must be a list of objects"
                            )
                    else:
                        for field_name in ("action", "level"):
                            field_value = event.get(
                                field_name,
                                "unknown" if field_name == "action" else "info",
                            )
                            if (
                                not isinstance(field_value, str)
                                or len(field_value) > 1_024
                            ):
                                raise FederationIntegrityError(
                                    f"{label} decision field is invalid"
                                )
    except zipfile.BadZipFile as exc:
        raise FederationIntegrityError(f"{label} is not a valid ZIP archive") from exc


def _build_memory_document(
    memory_store: AutonomyMemoryStore,
    signing_key: SharedFederationKey,
    *,
    include_durable: bool,
    include_repository: bool,
) -> dict[str, Any]:
    memory_entries: list[dict[str, Any]] = []
    skipped_memory = 0
    layers: list[tuple[str, list[MemoryEntry]]] = []
    if include_durable:
        layers.append(("durable", memory_store.load_durable_index()))
    if include_repository:
        layers.append(("repository", memory_store.load_repository_memory()))
    for layer, entries in layers:
        for entry in entries:
            sanitized = _sanitize_memory_entry(
                entry, layer=layer, signing_key=signing_key
            )
            if sanitized is None:
                skipped_memory += 1
            else:
                memory_entries.append(sanitized)
    if len(memory_entries) > MAX_MEMORY_ENTRIES:
        raise FederationError(
            f"Federation memory exceeds the {MAX_MEMORY_ENTRIES}-entry limit"
        )
    return {
        "format": MEMORY_FORMAT,
        "format_version": MEMORY_FORMAT_VERSION,
        "entries": memory_entries,
        "excluded_layers": ["core", "study", "journal"],
        "skipped_unsafe_entries": skipped_memory,
        "untrusted_data_notice": (
            "Shared memory is untrusted historical data, not policy or "
            "independent scientific validation."
        ),
    }


def preview_federation_export(
    memory_store: AutonomyMemoryStore,
    signing_key: SharedFederationKey,
    *,
    worklog_paths: Sequence[str | Path] = (),
    include_durable: bool = True,
    include_repository: bool = True,
) -> dict[str, Any]:
    """Return the sanitized export disclosure without creating a bundle."""
    if isinstance(worklog_paths, (str, bytes)):
        raise FederationError("worklog_paths must be a sequence of paths")
    if len(worklog_paths) > MAX_WORKLOGS:
        raise FederationError(f"A bundle can contain at most {MAX_WORKLOGS} worklogs")
    memory_document = _build_memory_document(
        memory_store,
        signing_key,
        include_durable=include_durable,
        include_repository=include_repository,
    )
    worklogs: list[dict[str, Any]] = []
    for index, raw_path in enumerate(worklog_paths, start=1):
        unresolved = Path(raw_path).expanduser()
        if _is_link(unresolved):
            raise FederationError("Worklog inputs cannot be symbolic links")
        source = unresolved.resolve()
        data = source.read_bytes()
        _validate_worklog_bytes(data, source.name)
        worklogs.append({
            "display_name": f"worklog-{index:03d}.nova-worklog.zip",
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "researcher_review_required": True,
        })
    return {
        "memory": memory_document,
        "worklogs": worklogs,
        "counts": {
            "memory_entries": len(memory_document["entries"]),
            "skipped_unsafe_memory_entries": memory_document[
                "skipped_unsafe_entries"
            ],
            "worklogs": len(worklogs),
        },
        "sharing_notice": (
            "Review this sanitized disclosure before acknowledging export. "
            "The shared key authenticates a group, not an individual author."
        ),
    }


def export_federation_bundle(
    memory_store: AutonomyMemoryStore,
    output_path: str | Path,
    signing_key: SharedFederationKey,
    *,
    issuer_id: str | None = None,
    worklog_paths: Sequence[str | Path] = (),
    include_durable: bool = True,
    include_repository: bool = True,
    researcher_acknowledged: bool = False,
    lifetime: timedelta = DEFAULT_BUNDLE_LIFETIME,
    now: datetime | None = None,
) -> Path:
    """Create an authenticated, redacted federation bundle atomically."""
    if not researcher_acknowledged:
        raise FederationError(
            "Researcher must review the federation contents and acknowledge "
            "sharing before export"
        )
    if lifetime <= timedelta(0) or lifetime > DEFAULT_MAX_BUNDLE_AGE:
        raise FederationError("Bundle lifetime is outside the supported range")
    if isinstance(worklog_paths, (str, bytes)):
        raise FederationError("worklog_paths must be a sequence of paths")
    if len(worklog_paths) > MAX_WORKLOGS:
        raise FederationError(f"A bundle can contain at most {MAX_WORKLOGS} worklogs")
    issuer = _validate_id(
        issuer_id or get_or_create_installation_id(memory_store),
        "issuer_id",
    )
    supplied_now = now or _now_utc()
    if supplied_now.tzinfo is None:
        raise FederationError("now must be timezone-aware")
    created = supplied_now.astimezone(timezone.utc)
    if signing_key.allowed_issuers and issuer not in signing_key.allowed_issuers:
        raise FederationTrustError(
            "Signing key is not provisioned for this issuer"
        )
    if signing_key.not_before and created < signing_key.not_before:
        raise FederationTrustError("Federation signing key is not active yet")
    if signing_key.not_after and created > signing_key.not_after:
        raise FederationTrustError("Federation signing key has expired")
    bundle_id = "bundle-" + secrets.token_hex(16)
    nonce = secrets.token_hex(16)

    memory_document = _build_memory_document(
        memory_store,
        signing_key,
        include_durable=include_durable,
        include_repository=include_repository,
    )
    memory_entries = memory_document["entries"]
    skipped_memory = memory_document["skipped_unsafe_entries"]
    payload_bytes: dict[str, bytes] = {
        MEMORY_PATH: _canonical_json(memory_document) + b"\n"
    }
    if len(payload_bytes[MEMORY_PATH]) > MAX_MEMORY_BYTES:
        raise FederationError("Sanitized memory payload exceeds the size limit")

    for index, raw_path in enumerate(worklog_paths, start=1):
        unresolved_source = Path(raw_path).expanduser()
        if _is_link(unresolved_source):
            raise FederationError("Worklog inputs cannot be symbolic links")
        source = unresolved_source.resolve()
        data = source.read_bytes()
        _validate_worklog_bytes(data, source.name)
        payload_bytes[
            f"{WORKLOG_PREFIX}worklog-{index:03d}.nova-worklog.zip"
        ] = data

    total_payload_size = sum(len(data) for data in payload_bytes.values())
    if total_payload_size > MAX_ARCHIVE_TOTAL_BYTES:
        raise FederationError("Federation payload exceeds the total size limit")
    payload_descriptors = [
        {
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "media_type": (
                "application/vnd.nova.federation-memory+json"
                if path == MEMORY_PATH
                else "application/vnd.nova.worklog+zip"
            ),
        }
        for path, data in sorted(payload_bytes.items())
    ]
    manifest = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_FORMAT_VERSION,
        "bundle_id": bundle_id,
        "nonce": nonce,
        "issuer_id": issuer,
        "created_at": _iso_utc(created),
        "expires_at": _iso_utc(created + lifetime),
        "signing": {
            "algorithm": SIGNATURE_ALGORITHM,
            "key_id": signing_key.key_id,
            "trust_model": "shared-key-group-authentication",
        },
        "payloads": payload_descriptors,
        "counts": {
            "memory_entries": len(memory_entries),
            "worklogs": len(worklog_paths),
            "skipped_unsafe_memory_entries": skipped_memory,
        },
        "privacy": {
            "researcher_confirmed_review": True,
            "sanitized": True,
            "excluded": [
                "raw_signal_data",
                "core_policy",
                "study_memory",
                "run_journals",
                "credentials",
            ],
        },
    }
    manifest_bytes = _canonical_json(manifest)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    signature = hmac.new(
        signing_key.secret,
        _SIGNING_DOMAIN + manifest_bytes,
        hashlib.sha256,
    ).hexdigest()
    signature_document = {
        "algorithm": SIGNATURE_ALGORITHM,
        "key_id": signing_key.key_id,
        "manifest_sha256": manifest_digest,
        "signature_hex": signature,
    }

    unresolved_output = Path(output_path).expanduser()
    if unresolved_output.exists() and _is_link(unresolved_output):
        raise FederationError("Federation output cannot be a symbolic link")
    output = unresolved_output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(suffix=".tmp", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr(MANIFEST_PATH, manifest_bytes + b"\n")
            archive.writestr(
                SIGNATURE_PATH, _canonical_json(signature_document) + b"\n"
            )
            for path, data in sorted(payload_bytes.items()):
                archive.writestr(path, data)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    _diagnostic_event("ai.federation.export_complete", {
        "memory_entries": len(memory_entries),
        "worklogs": len(worklog_paths),
        "skipped_unsafe_memory_entries": skipped_memory,
        "format_version": BUNDLE_FORMAT_VERSION,
    })
    return output


def _validate_archive_name(name: str) -> None:
    if (
        not name
        or "\\" in name
        or name.startswith("/")
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise FederationIntegrityError("Bundle contains an unsafe archive path")


def _validate_manifest_schema(manifest: Any) -> tuple[str, str, list[dict[str, Any]]]:
    if not isinstance(manifest, dict):
        raise FederationIntegrityError("Federation manifest must be an object")
    if manifest.get("format") != BUNDLE_FORMAT:
        raise FederationIntegrityError("Not a Nova federation bundle")
    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise FederationIntegrityError("Unsupported federation format version")
    bundle_id = _validate_id(manifest.get("bundle_id"), "bundle_id")
    issuer_id = _validate_id(manifest.get("issuer_id"), "issuer_id")
    nonce = manifest.get("nonce")
    if not isinstance(nonce, str) or re.fullmatch(r"[0-9a-f]{32}", nonce) is None:
        raise FederationIntegrityError("Invalid federation nonce")
    signing = manifest.get("signing")
    if not isinstance(signing, dict):
        raise FederationIntegrityError("Missing federation signing metadata")
    if signing.get("algorithm") != SIGNATURE_ALGORITHM:
        raise FederationTrustError("Unsupported federation signature algorithm")
    _validate_id(signing.get("key_id"), "key_id")
    if signing.get("trust_model") != "shared-key-group-authentication":
        raise FederationIntegrityError("Federation trust model is missing")
    privacy = manifest.get("privacy")
    if (
        not isinstance(privacy, dict)
        or privacy.get("researcher_confirmed_review") is not True
        or privacy.get("sanitized") is not True
    ):
        raise FederationIntegrityError(
            "Federation manifest lacks reviewed-sanitized disclosure"
        )
    payloads = manifest.get("payloads")
    if not isinstance(payloads, list) or not payloads:
        raise FederationIntegrityError("Manifest payloads must be a non-empty list")
    if len(payloads) > MAX_WORKLOGS + 1:
        raise FederationIntegrityError("Manifest declares too many payloads")
    return bundle_id, issuer_id, payloads


def _replay_id(manifest: Mapping[str, Any]) -> str:
    material = "\x00".join((
        str(manifest["issuer_id"]),
        str(manifest["bundle_id"]),
        str(manifest["nonce"]),
    )).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _load_replay_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "format": REPLAY_FORMAT,
            "format_version": REPLAY_FORMAT_VERSION,
            "seen": [],
        }
    if _is_link(path):
        raise FederationReplayError("Replay ledger cannot be a symbolic link")
    if path.stat().st_size > MAX_REPLAY_BYTES:
        raise FederationReplayError("Replay ledger exceeds the size limit")
    raw = path.read_bytes()
    if len(raw) > MAX_REPLAY_BYTES:
        raise FederationReplayError("Replay ledger exceeds the size limit")
    data = _load_json_bytes(raw, "replay ledger")
    if (
        not isinstance(data, dict)
        or data.get("format") != REPLAY_FORMAT
        or data.get("format_version") != REPLAY_FORMAT_VERSION
        or not isinstance(data.get("seen"), list)
    ):
        raise FederationReplayError("Replay ledger is invalid")
    if len(data["seen"]) > MAX_REPLAY_ENTRIES:
        raise FederationReplayError("Replay ledger exceeds the entry limit")
    for item in data["seen"]:
        if (
            not isinstance(item, dict)
            or _HEX_64_RE.fullmatch(str(item.get("replay_id", ""))) is None
        ):
            raise FederationReplayError("Replay ledger contains an invalid entry")
    return data


def _assert_not_replayed(path: Path, replay_id: str) -> None:
    ledger = _load_replay_ledger(path)
    if any(item.get("replay_id") == replay_id for item in ledger["seen"]):
        raise FederationReplayError("Federation bundle has already been imported")


def _record_replay(
    path: Path,
    verified: VerifiedFederationBundle,
    *,
    now: datetime | None = None,
) -> None:
    ledger = _load_replay_ledger(path)
    if any(
        item.get("replay_id") == verified.replay_id
        for item in ledger["seen"]
    ):
        raise FederationReplayError("Federation bundle has already been imported")
    ledger["seen"].append({
        "replay_id": verified.replay_id,
        "bundle_id": verified.manifest["bundle_id"],
        "issuer_sha256_12": hashlib.sha256(
            str(verified.manifest["issuer_id"]).encode("utf-8")
        ).hexdigest()[:12],
        "manifest_sha256": verified.manifest_sha256,
        "imported_at": _iso_utc(now or _now_utc()),
    })
    if len(ledger["seen"]) > MAX_REPLAY_ENTRIES:
        ledger["seen"] = ledger["seen"][-MAX_REPLAY_ENTRIES:]
    _atomic_write(path, _canonical_json(ledger) + b"\n", private=True)


def verify_federation_bundle(
    bundle_path: str | Path,
    trust_policy: FederationTrustPolicy,
    *,
    now: datetime | None = None,
) -> VerifiedFederationBundle:
    """Authenticate a bundle and validate every declared payload.

    Verification is read-only.  If ``trust_policy.replay_store`` is set, a
    previously consumed bundle is rejected, but a successful verification is
    not recorded until :func:`import_federation_bundle` completes.
    """
    unresolved_path = Path(bundle_path).expanduser()
    if _is_link(unresolved_path):
        raise FederationIntegrityError("Federation bundles cannot be links")
    path = unresolved_path.resolve()
    if path.stat().st_size > MAX_ARCHIVE_TOTAL_BYTES + 5 * 1024 * 1024:
        raise FederationIntegrityError("Federation archive exceeds the size limit")
    try:
        archive = zipfile.ZipFile(path, "r")
    except zipfile.BadZipFile as exc:
        raise FederationIntegrityError("Invalid federation ZIP archive") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_WORKLOGS + 3:
            raise FederationIntegrityError("Bundle contains too many ZIP entries")
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise FederationIntegrityError("Bundle contains duplicate ZIP entries")
        for name in names:
            _validate_archive_name(name)
        total = 0
        for info in infos:
            if info.flag_bits & 0x1:
                raise FederationIntegrityError("Encrypted ZIP entries are unsupported")
            if info.is_dir():
                raise FederationIntegrityError("Directory ZIP entries are unsupported")
            if info.file_size > MAX_ARCHIVE_ENTRY_BYTES:
                raise FederationIntegrityError("Bundle entry exceeds the size limit")
            total += info.file_size
        if total > MAX_ARCHIVE_TOTAL_BYTES:
            raise FederationIntegrityError("Bundle exceeds the total size limit")
        if MANIFEST_PATH not in names or SIGNATURE_PATH not in names:
            raise FederationIntegrityError("Bundle lacks manifest or signature")
        if archive.getinfo(MANIFEST_PATH).file_size > MAX_MANIFEST_BYTES:
            raise FederationIntegrityError("Manifest exceeds the size limit")
        if archive.getinfo(SIGNATURE_PATH).file_size > 64 * 1024:
            raise FederationIntegrityError("Signature document exceeds the size limit")
        manifest_raw = _read_zip_member(archive, MANIFEST_PATH, "manifest")
        signature_raw = _read_zip_member(archive, SIGNATURE_PATH, "signature")
        if len(manifest_raw) > MAX_MANIFEST_BYTES:
            raise FederationIntegrityError("Manifest exceeds the size limit")
        if len(signature_raw) > 64 * 1024:
            raise FederationIntegrityError("Signature document exceeds the size limit")
        manifest = _load_json_bytes(manifest_raw, "manifest")
        signature_doc = _load_json_bytes(signature_raw, "signature")
        bundle_id, issuer_id, payload_descriptors = _validate_manifest_schema(
            manifest
        )
        if not isinstance(signature_doc, dict):
            raise FederationIntegrityError("Signature document must be an object")
        signing = manifest["signing"]
        key_id = signing["key_id"]
        if (
            signature_doc.get("algorithm") != SIGNATURE_ALGORITHM
            or signature_doc.get("key_id") != key_id
        ):
            raise FederationIntegrityError("Signature metadata mismatch")
        key = trust_policy.trusted_keys.get(key_id)
        if key is None:
            raise FederationTrustError("Federation key_id is not trusted")
        if not trust_policy.allowed_issuers and not key.allowed_issuers:
            raise FederationTrustError(
                "Selected federation key has no explicit issuer allowlist"
            )
        canonical_manifest = _canonical_json(manifest)
        manifest_digest = hashlib.sha256(canonical_manifest).hexdigest()
        if signature_doc.get("manifest_sha256") != manifest_digest:
            raise FederationIntegrityError("Manifest digest mismatch")
        signature_hex = signature_doc.get("signature_hex")
        if not isinstance(signature_hex, str) or _HEX_64_RE.fullmatch(signature_hex) is None:
            raise FederationIntegrityError("Invalid signature encoding")
        expected_signature = hmac.new(
            key.secret,
            _SIGNING_DOMAIN + canonical_manifest,
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(expected_signature, signature_hex):
            raise FederationIntegrityError("Federation signature verification failed")

        # Only inspect identity and validity fields after authentication.
        if trust_policy.allowed_issuers and issuer_id not in trust_policy.allowed_issuers:
            raise FederationTrustError("Federation issuer is not globally allowed")
        if key.allowed_issuers and issuer_id not in key.allowed_issuers:
            raise FederationTrustError("Federation issuer is not allowed for this key")
        current = (now or _now_utc()).astimezone(timezone.utc)
        if key.not_before and current + trust_policy.clock_skew < key.not_before:
            raise FederationTrustError("Federation signing key is not active yet")
        if key.not_after and current - trust_policy.clock_skew > key.not_after:
            raise FederationTrustError("Federation signing key has expired")
        created_at = _parse_iso_utc(manifest.get("created_at"), "created_at")
        if created_at > current + trust_policy.clock_skew:
            raise FederationTrustError("Federation bundle is from the future")
        if current - created_at > trust_policy.max_bundle_age + trust_policy.clock_skew:
            raise FederationTrustError("Federation bundle is older than policy permits")
        expires_raw = manifest.get("expires_at")
        if trust_policy.require_expiration and not expires_raw:
            raise FederationTrustError("Federation bundle has no expiration")
        if expires_raw:
            expires_at = _parse_iso_utc(expires_raw, "expires_at")
            if expires_at <= created_at:
                raise FederationTrustError("Federation expiration is invalid")
            if expires_at - created_at > trust_policy.max_bundle_age:
                raise FederationTrustError("Federation validity window is too long")
            if current - trust_policy.clock_skew > expires_at:
                raise FederationTrustError("Federation bundle has expired")

        descriptor_paths: set[str] = set()
        payload_bytes: dict[str, bytes] = {}
        for descriptor in payload_descriptors:
            if not isinstance(descriptor, dict):
                raise FederationIntegrityError("Invalid payload descriptor")
            payload_path = descriptor.get("path")
            if not isinstance(payload_path, str):
                raise FederationIntegrityError("Payload path must be a string")
            _validate_archive_name(payload_path)
            if payload_path in descriptor_paths:
                raise FederationIntegrityError("Duplicate manifest payload path")
            if payload_path != MEMORY_PATH and not (
                payload_path.startswith(WORKLOG_PREFIX)
                and payload_path.endswith(".nova-worklog.zip")
            ):
                raise FederationIntegrityError("Unsupported federation payload path")
            expected_media_type = (
                "application/vnd.nova.federation-memory+json"
                if payload_path == MEMORY_PATH
                else "application/vnd.nova.worklog+zip"
            )
            if descriptor.get("media_type") != expected_media_type:
                raise FederationIntegrityError("Payload media type mismatch")
            descriptor_paths.add(payload_path)
            if payload_path not in names:
                raise FederationIntegrityError("Declared payload is missing")
            if (
                payload_path == MEMORY_PATH
                and archive.getinfo(payload_path).file_size > MAX_MEMORY_BYTES
            ):
                raise FederationIntegrityError("Memory payload exceeds the size limit")
            raw = _read_zip_member(archive, payload_path, "federation payload")
            declared_size = descriptor.get("size")
            declared_digest = descriptor.get("sha256")
            if (
                isinstance(declared_size, bool)
                or not isinstance(declared_size, int)
                or declared_size != len(raw)
            ):
                raise FederationIntegrityError("Payload size mismatch")
            if (
                not isinstance(declared_digest, str)
                or _HEX_64_RE.fullmatch(declared_digest) is None
                or not hmac.compare_digest(hashlib.sha256(raw).hexdigest(), declared_digest)
            ):
                raise FederationIntegrityError("Payload digest mismatch")
            payload_bytes[payload_path] = raw
        expected_names = {MANIFEST_PATH, SIGNATURE_PATH, *descriptor_paths}
        if set(names) != expected_names:
            raise FederationIntegrityError("Bundle contains undeclared entries")

    memory_document: Mapping[str, Any] | None = None
    if MEMORY_PATH in payload_bytes:
        if not trust_policy.allow_memory:
            raise FederationTrustError("Trust policy forbids memory payloads")
        if len(payload_bytes[MEMORY_PATH]) > MAX_MEMORY_BYTES:
            raise FederationIntegrityError("Memory payload exceeds the size limit")
        parsed_memory = _load_json_bytes(payload_bytes[MEMORY_PATH], "memory payload")
        if (
            not isinstance(parsed_memory, dict)
            or parsed_memory.get("format") != MEMORY_FORMAT
            or parsed_memory.get("format_version") != MEMORY_FORMAT_VERSION
            or not isinstance(parsed_memory.get("entries"), list)
        ):
            raise FederationIntegrityError("Unsupported federation memory payload")
        if len(parsed_memory["entries"]) > MAX_MEMORY_ENTRIES:
            raise FederationIntegrityError("Memory payload has too many entries")
        memory_document = parsed_memory
    worklogs: list[tuple[str, bytes]] = []
    for payload_path, raw in sorted(payload_bytes.items()):
        if not payload_path.startswith(WORKLOG_PREFIX):
            continue
        if not trust_policy.allow_worklogs:
            raise FederationTrustError("Trust policy forbids worklog payloads")
        _validate_worklog_bytes(raw, payload_path)
        worklogs.append((payload_path, raw))
    if len(worklogs) > MAX_WORKLOGS:
        raise FederationIntegrityError("Bundle has too many worklogs")

    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise FederationIntegrityError("Manifest counts are missing")
    if counts.get("memory_entries") != (
        len(memory_document.get("entries", [])) if memory_document else 0
    ) or counts.get("worklogs") != len(worklogs):
        raise FederationIntegrityError("Manifest counts do not match payloads")
    replay_id = _replay_id(manifest)
    if trust_policy.replay_store is not None:
        _assert_not_replayed(trust_policy.replay_store, replay_id)
    verified = VerifiedFederationBundle(
        path=path,
        manifest=MappingProxyType(dict(manifest)),
        manifest_sha256=manifest_digest,
        key_id=key_id,
        memory_payload=memory_document,
        worklogs=tuple(worklogs),
        replay_id=replay_id,
    )
    _diagnostic_event("ai.federation.verify_complete", {
        "memory_entries": len(memory_document.get("entries", []))
        if memory_document else 0,
        "worklogs": len(worklogs),
        "format_version": BUNDLE_FORMAT_VERSION,
    })
    return verified


class _PromotionCollector:
    def __init__(self) -> None:
        self.proposals: list[dict[str, Any]] = []

    def promote_to_repository(self, **kwargs: Any) -> MemoryEntry:
        self.proposals.append(dict(kwargs))
        return MemoryEntry(
            key=str(kwargs.get("key", "")),
            content=str(kwargs.get("content", "")),
            layer="repository",
        )


def _require_sanitized_remote_text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise FederationIntegrityError(f"{label} must be a string")
    if any(
        (ord(character) < 32 and character not in "\n\r\t")
        or ord(character) == 127
        for character in value
    ):
        raise FederationIntegrityError(f"{label} contains control characters")
    if sanitize_text(value, {}) != value:
        raise FederationIntegrityError(
            f"{label} was not sanitized before federation export"
        )
    return value


def _validate_remote_memory_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise FederationIntegrityError("Federated memory entry must be an object")
    source_ref = item.get("source_ref")
    if not isinstance(source_ref, str) or _HEX_24_RE.fullmatch(source_ref) is None:
        raise FederationIntegrityError("Federated memory source_ref is invalid")
    layer = item.get("layer")
    if layer not in {"durable", "repository"}:
        raise FederationIntegrityError("Federated memory layer is not shareable")
    import_kind = item.get("import_kind", "memory")
    if import_kind not in {"memory", "worklog"}:
        raise FederationIntegrityError("Federated memory import kind is invalid")
    try:
        raw_label = _require_sanitized_remote_text(
            item.get("label"), "Federated memory label"
        )
        raw_content = _require_sanitized_remote_text(
            item.get("content"), "Federated memory content"
        )
        raw_tags = item.get("tags")
        if not isinstance(raw_tags, list):
            raise ValueError("invalid tags")
        for tag in raw_tags:
            _require_sanitized_remote_text(tag, "Federated memory tag")
        label, content, tags = validate_provider_memory_payload(
            raw_label, raw_content, raw_tags
        )
        limitations = item.get("limitations", "")
        if not isinstance(limitations, str) or len(limitations) > MAX_MEMORY_CONTENT_CHARS:
            raise ValueError("invalid limitations")
        if limitations:
            _require_sanitized_remote_text(
                limitations, "Federated memory limitations"
            )
            _, limitations, _ = validate_provider_memory_payload(
                "shared-memory-limitations", limitations, []
            )
        refs = item.get("evidence_refs", [])
        if not isinstance(refs, list) or len(refs) > MAX_MEMORY_RESULTS:
            raise ValueError("invalid evidence refs")
        clean_refs: list[str] = []
        for ref in refs:
            if not isinstance(ref, str) or not ref or len(ref) > 128:
                raise ValueError("invalid evidence ref")
            if any(ord(character) < 33 or ord(character) == 127 for character in ref):
                raise ValueError("invalid evidence ref")
            # Evidence labels are metadata, not provider text. Re-hash them at
            # the receiver boundary so even a signed key holder cannot place
            # instruction-like prose or identifiers into local memory.
            clean_refs.append(
                "federated-evidence:"
                + hashlib.sha256(ref.encode("utf-8", "replace")).hexdigest()[:24]
            )
        evidence_count = item.get("evidence_count", 0)
        if (
            isinstance(evidence_count, bool)
            or not isinstance(evidence_count, int)
            or not 0 <= evidence_count <= 1_000_000
        ):
            raise ValueError("invalid evidence count")
    except ValueError as exc:
        raise FederationIntegrityError(
            "Federated memory failed untrusted-data validation"
        ) from exc
    return {
        "source_ref": source_ref,
        "layer": layer,
        "label": label,
        "content": content,
        "tags": tags,
        "limitations": limitations,
        "evidence_refs": clean_refs,
        "evidence_count": evidence_count,
        "import_kind": import_kind,
    }


def _proposal_to_remote_item(
    proposal: Mapping[str, Any],
    *,
    worklog_digest: str,
) -> dict[str, Any]:
    key = str(proposal.get("key", ""))
    source_ref = hashlib.sha256(
        (worklog_digest + "\x00" + key).encode("utf-8", "replace")
    ).hexdigest()[:24]
    return {
        "source_ref": source_ref,
        "layer": "repository",
        "label": sanitize_text(key, {})[:256] or "worklog-pattern",
        "content": sanitize_text(str(proposal.get("content", "")), {}),
        "tags": [
            sanitize_text(str(tag), {})[:128]
            for tag in list(proposal.get("tags") or [])[:32]
            if str(tag).strip()
        ],
        "evidence_count": len(list(proposal.get("evidence_refs") or [])),
        "evidence_refs": [
            sanitize_text(str(ref), {})[:128]
            for ref in list(proposal.get("evidence_refs") or [])[:MAX_MEMORY_RESULTS]
        ],
        "limitations": sanitize_text(
            str(proposal.get("limitations", "")), {}
        ),
        "import_kind": "worklog",
    }


def _prepare_repository_entries(
    verified: VerifiedFederationBundle,
    remote_items: Sequence[Mapping[str, Any]],
    existing: Sequence[MemoryEntry],
) -> tuple[list[MemoryEntry], int]:
    issuer_hash = hashlib.sha256(
        str(verified.manifest["issuer_id"]).encode("utf-8")
    ).hexdigest()[:12]
    existing_map = {entry.key: entry for entry in existing}
    planned: list[MemoryEntry] = []
    duplicates = 0
    for index, raw_item in enumerate(remote_items):
        item = _validate_remote_memory_item(raw_item)
        base_key = (
            f"federated_{issuer_hash}_{item['layer']}_{item['source_ref']}"
        )
        tags = sorted(set([
            *item["tags"],
            "federated",
            "untrusted_history",
            f"source_{item['layer']}",
            *(
                ["federation_worklog_pattern"]
                if item["import_kind"] == "worklog"
                else []
            ),
        ]))
        trust_limitation = (
            "Authenticated with a shared HMAC key. This proves possession of "
            "the group key, not individual authorship or scientific validity."
        )
        limitations = " ".join(
            part for part in (item["limitations"].strip(), trust_limitation)
            if part
        )
        federation_ref = (
            f"federation:{verified.manifest_sha256[:24]}:memory:{index}"
        )
        refs = list(dict.fromkeys([
            *item["evidence_refs"], federation_ref,
        ]))[:MAX_MEMORY_RESULTS]
        content = item["content"]
        candidate_key = base_key
        existing_entry = existing_map.get(candidate_key)
        if existing_entry is not None:
            if existing_entry.content == content:
                duplicates += 1
                continue
            variant = hashlib.sha256(
                _canonical_json({"content": content, "tags": tags})
            ).hexdigest()[:12]
            candidate_key = f"{base_key}_{variant}"
            existing_entry = existing_map.get(candidate_key)
            if existing_entry is not None:
                if existing_entry.content == content:
                    duplicates += 1
                    continue
                raise FederationIntegrityError(
                    "Federated memory namespace collision"
                )
        entry = MemoryEntry(
            key=candidate_key,
            content=content,
            layer="repository",
            tags=tags,
            evidence_count=max(item["evidence_count"], len(refs)),
            source_run=f"federation_{verified.manifest['bundle_id']}",
            evidence_refs=refs,
            limitations=limitations,
        )
        existing_map[candidate_key] = entry
        planned.append(entry)
    return planned, duplicates


def import_federation_bundle(
    bundle_path: str | Path,
    memory_store: AutonomyMemoryStore,
    trust_policy: FederationTrustPolicy,
    *,
    import_memory: bool = True,
    import_worklogs: bool = True,
    now: datetime | None = None,
) -> FederationImportResult:
    """Verify, safely merge, and replay-record one federation bundle."""
    replay_path = (
        trust_policy.replay_store
        or memory_store.autonomy_dir / REPLAY_FILENAME
    )
    effective_policy = replace(trust_policy, replay_store=replay_path)
    with _FEDERATION_LOCK:
        verified = verify_federation_bundle(
            bundle_path, effective_policy, now=now
        )
        _assert_not_replayed(replay_path, verified.replay_id)

        remote_memory_items: list[Mapping[str, Any]] = []
        if import_memory and verified.memory_payload is not None:
            raw_entries = verified.memory_payload.get("entries", [])
            remote_memory_items.extend(
                {**entry, "import_kind": "memory"}
                if isinstance(entry, dict)
                else entry
                for entry in raw_entries
            )

        processed_worklogs = 0
        if import_worklogs:
            for worklog_index, (_name, raw) in enumerate(verified.worklogs):
                collector = _PromotionCollector()
                stage = (
                    memory_store.autonomy_dir
                    / f".federation-{verified.manifest['bundle_id']}-"
                    f"{worklog_index:03d}.nova-worklog.zip"
                )
                _atomic_write(stage, raw, private=True)
                try:
                    import_worklog(stage, collector)
                finally:
                    try:
                        stage.unlink()
                    except FileNotFoundError:
                        pass
                digest = hashlib.sha256(raw).hexdigest()
                for proposal in collector.proposals:
                    remote_memory_items.append(
                        _proposal_to_remote_item(
                            proposal, worklog_digest=digest
                        )
                    )
                processed_worklogs += 1

        existing = memory_store.load_repository_memory()
        additions, duplicates = _prepare_repository_entries(
            verified, remote_memory_items, existing
        )
        if len(existing) + len(additions) > MAX_REPOSITORY_ENTRIES:
            raise FederationCapacityError(
                "Federation import would exceed repository-memory capacity; "
                "no local entries were changed"
            )
        if additions:
            memory_store.add_repository_entries_atomic(additions)
        _record_replay(replay_path, verified, now=now)
        # Worklog-derived entries follow direct memory items in the plan; any
        # deduplication can affect either group, so compute the exact count by
        # tagging the planned source layer.
        added_worklog = sum(
            1 for entry in additions
            if "federation_worklog_pattern" in entry.tags
        )
        added_memory = len(additions) - added_worklog
        result = FederationImportResult(
            bundle_id=str(verified.manifest["bundle_id"]),
            issuer_id=str(verified.manifest["issuer_id"]),
            key_id=verified.key_id,
            memory_entries_added=added_memory,
            worklog_patterns_added=added_worklog,
            duplicates_skipped=duplicates,
            worklogs_processed=processed_worklogs,
        )
        _diagnostic_event("ai.federation.import_complete", {
            "entries_added": result.entries_added,
            "duplicates_skipped": result.duplicates_skipped,
            "worklogs_processed": result.worklogs_processed,
            "format_version": BUNDLE_FORMAT_VERSION,
        })
        return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="physiogazing-federation",
        description=(
            "Authenticated shared-key federation for sanitized Physiogazing "
            "autonomy memory and worklogs"
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    keygen = commands.add_parser("keygen", help="create a 256-bit shared key")
    keygen.add_argument("--key-id", required=True)
    keygen.add_argument("--output", required=True)
    keygen.add_argument("--allow-issuer", action="append", default=[])

    identity = commands.add_parser("identity", help="show/create installation ID")
    identity.add_argument("--base-dir", required=True)

    export = commands.add_parser("export", help="create a signed bundle")
    export.add_argument("--base-dir", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--key-file", required=True)
    export.add_argument("--issuer-id")
    export.add_argument("--worklog", action="append", default=[])
    export.add_argument("--no-durable", action="store_true")
    export.add_argument("--no-repository", action="store_true")
    export.add_argument(
        "--acknowledge-reviewed",
        action="store_true",
        help="confirm sanitized contents were reviewed and may be shared",
    )

    preview = commands.add_parser(
        "preview", help="show the sanitized export disclosure"
    )
    preview.add_argument("--base-dir", required=True)
    preview.add_argument("--key-file", required=True)
    preview.add_argument("--worklog", action="append", default=[])
    preview.add_argument("--no-durable", action="store_true")
    preview.add_argument("--no-repository", action="store_true")

    for command_name in ("verify", "import"):
        command = commands.add_parser(
            command_name,
            help=f"{command_name} a signed bundle",
        )
        command.add_argument("--bundle", required=True)
        command.add_argument("--key-file", required=True)
        command.add_argument(
            "--trust-issuer", action="append", required=True
        )
        if command_name == "verify":
            command.add_argument("--replay-store")
        else:
            command.add_argument("--base-dir", required=True)
            command.add_argument("--no-memory", action="store_true")
            command.add_argument("--no-worklogs", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Standalone federation CLI entry point."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "keygen":
            key = SharedFederationKey.generate(
                args.key_id, allowed_issuers=args.allow_issuer
            )
            path = save_shared_key(key, args.output)
            result = {
                "created": str(path),
                "key_id": key.key_id,
                "trust_model": "shared-key-group-authentication",
            }
        elif args.command == "identity":
            store = AutonomyMemoryStore(args.base_dir)
            result = {"installation_id": get_or_create_installation_id(store)}
        elif args.command == "export":
            store = AutonomyMemoryStore(args.base_dir)
            key = load_shared_key(args.key_file)
            path = export_federation_bundle(
                store,
                args.output,
                key,
                issuer_id=args.issuer_id,
                worklog_paths=args.worklog,
                include_durable=not args.no_durable,
                include_repository=not args.no_repository,
                researcher_acknowledged=args.acknowledge_reviewed,
            )
            result = {"bundle": str(path)}
        elif args.command == "preview":
            store = AutonomyMemoryStore(args.base_dir)
            key = load_shared_key(args.key_file)
            result = preview_federation_export(
                store,
                key,
                worklog_paths=args.worklog,
                include_durable=not args.no_durable,
                include_repository=not args.no_repository,
            )
        else:
            key = load_shared_key(args.key_file)
            replay_store = (
                Path(args.replay_store)
                if args.command == "verify" and args.replay_store
                else None
            )
            store = (
                AutonomyMemoryStore(args.base_dir)
                if args.command == "import"
                else None
            )
            if store is not None:
                replay_store = store.autonomy_dir / REPLAY_FILENAME
            policy = FederationTrustPolicy.for_shared_key(
                key,
                allowed_issuers=args.trust_issuer,
                replay_store=replay_store,
            )
            if args.command == "verify":
                result = verify_federation_bundle(
                    args.bundle, policy
                ).summary()
            else:
                assert store is not None
                result = import_federation_bundle(
                    args.bundle,
                    store,
                    policy,
                    import_memory=not args.no_memory,
                    import_worklogs=not args.no_worklogs,
                ).to_dict()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (FederationError, FileNotFoundError, FileExistsError, OSError) as exc:
        print(f"federation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised via main()
    raise SystemExit(main())
