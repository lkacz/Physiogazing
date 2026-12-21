"""
Study scanning — recursive CSV discovery, session grouping, and manifest building.

Discovers Finapres CSV files under a study root, groups them into
sessions by timestamp with scope-aware disambiguation when needed,
computes SHA-256 file hashes, and builds a
:class:`StudyManifest`.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nova_research.parsers import detect_file_type

from nova_research.signal_registry import (
    get_all_file_type_keywords,
    get_all_file_type_to_source_tag,
    get_all_timestamp_patterns,
)

logger = logging.getLogger(__name__)

# Timestamp patterns from all registered sources (compiled at import time).
_TIMESTAMP_PATTERNS = [re.compile(p) for p in get_all_timestamp_patterns()]
# Fallback: original Finapres pattern in case registry is empty during testing.
if not _TIMESTAMP_PATTERNS:
    _TIMESTAMP_PATTERNS = [re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2})")]

# File-type keywords from all registered sources.
_FILE_TYPE_KEYWORDS = get_all_file_type_keywords()


# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------


@dataclass
class SessionFiles:
    """Files belonging to one measurement session.

    Attributes
    ----------
    session_key : str
        Session identifier (timestamp-based, scope-qualified on collision).
    files : dict[str, str]
        Mapping from file type (``"basic"``, ``"advanced"``, etc.) to
        absolute file path.
    file_hashes : dict[str, str]
        Mapping from file type to SHA-256 hex digest.
    metadata : dict[str, Any]
        Extracted metadata (participant, device, etc.).
    linked_sources : list[dict]
        For multi-device sessions: serialized SourceFileGroup dicts.
        Empty for single-source sessions.  Populated by the session
        linking UI or study restore.
    """

    session_key: str
    files: dict[str, str]
    file_hashes: dict[str, str]
    metadata: dict[str, Any] = field(default_factory=dict)
    linked_sources: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class StudyManifest:
    """Complete manifest of a scanned NOVA study.

    Attributes
    ----------
    study_root : str
        Absolute path to the study root directory.
    sessions : dict[str, SessionFiles]
        Mapping from session key to its discovered files.
    manifest_fingerprint : str
        SHA-256 fingerprint of the entire manifest for change detection.
    included_sessions : list[str]
        Session keys included in the current analysis scope.
    global_settings : dict
        Global detection/interpolation settings.
    session_overrides : dict
        Per-session setting overrides.
    manual_edits : dict
        Per-session manual edit records.
    segment_definitions : list
        Segment definitions applicable to the study.
    """

    study_root: str
    sessions: dict[str, SessionFiles]
    manifest_fingerprint: str
    included_sessions: list[str] = field(default_factory=list)
    global_settings: dict[str, Any] = field(default_factory=dict)
    session_overrides: dict[str, Any] = field(default_factory=dict)
    manual_edits: dict[str, Any] = field(default_factory=dict)
    segment_definitions: list[Any] = field(default_factory=list)


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def scan_study_directory(study_root: str | Path) -> StudyManifest:
    """Recursively discover CSV files and build a :class:`StudyManifest`.

    The scanner walks the directory tree under *study_root*, identifies
    Finapres CSV files by naming convention, groups them by session
    timestamp, and computes SHA-256 hashes for each file.

    Parameters
    ----------
    study_root : str | Path
        Root directory of the NOVA study.

    Returns
    -------
    StudyManifest
    """
    root = Path(study_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Study root does not exist: {root}")

    sessions: dict[str, SessionFiles] = {}
    discovered_files: list[tuple[str, str, str, Path]] = []

    # Walk the directory tree
    for dirpath, dirnames, filenames in os.walk(str(root)):
        dirnames.sort()
        filenames.sort()
        dirpath_path = Path(dirpath)
        for filename in filenames:
            if not filename.lower().endswith(".csv"):
                continue

            filepath = dirpath_path / filename

            # Try to extract session timestamp from filename using all registered patterns
            ts_match = None
            for ts_re in _TIMESTAMP_PATTERNS:
                ts_match = ts_re.search(filename)
                if ts_match is not None:
                    break
            if ts_match is None:
                # Try parent directory name
                for ts_re in _TIMESTAMP_PATTERNS:
                    ts_match = ts_re.search(dirpath_path.name)
                    if ts_match is not None:
                        break
            if ts_match is None:
                logger.warning("Skipping CSV file without recognisable timestamp: %s", filepath)
                continue

            timestamp = ts_match.group(1)

            # Determine file type
            file_type = _classify_file(filename, str(filepath))
            if file_type is None:
                logger.debug("Could not classify file: %s", filepath)
                continue

            scope = _session_scope(root, dirpath_path, timestamp)
            discovered_files.append((timestamp, scope, file_type, filepath))

    scopes_by_timestamp: dict[str, set[str]] = {}
    for timestamp, scope, _file_type, _filepath in discovered_files:
        scopes_by_timestamp.setdefault(timestamp, set()).add(scope)

    for timestamp, scope, file_type, filepath in discovered_files:
        session_key = _build_session_key(
            timestamp,
            scope,
            scopes_by_timestamp.get(timestamp, {scope}),
            root.name or "root",
        )

        if session_key not in sessions:
            sessions[session_key] = SessionFiles(
                session_key=session_key,
                files={},
                file_hashes={},
            )

        if file_type in sessions[session_key].files:
            logger.warning(
                "Session '%s' has duplicate '%s' file.  "
                "Keeping existing: %s  Skipping: %s",
                session_key, file_type,
                sessions[session_key].files[file_type], filepath,
            )
            continue
        sessions[session_key].files[file_type] = str(filepath)
        sessions[session_key].file_hashes[file_type] = compute_file_hash(filepath)

    # Build manifest fingerprint from all file hashes
    fingerprint = _compute_manifest_fingerprint(sessions)
    included = sorted(sessions.keys())

    manifest = StudyManifest(
        study_root=str(root),
        sessions=sessions,
        manifest_fingerprint=fingerprint,
        included_sessions=included,
    )

    logger.info(
        "Scanned study at %s: found %d sessions", root, len(sessions)
    )
    return manifest


def compute_file_hash(filepath: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file.

    Parameters
    ----------
    filepath : str | Path
        Path to the file.

    Returns
    -------
    str
        Hex-encoded SHA-256 hash.
    """
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_study_preprocess_plan(
    manifest: StudyManifest,
) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
    """Build a list of (session_key, files, settings) for batch processing.

    Parameters
    ----------
    manifest : StudyManifest
        The scanned study manifest.

    Returns
    -------
    list[tuple[str, dict[str, str], dict[str, Any]]]
        Each tuple contains:
        - ``session_key``
        - ``files`` dict (type -> filepath)
        - ``settings`` dict (global merged with session overrides)
    """
    plan: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    for session_key in manifest.included_sessions:
        if session_key not in manifest.sessions:
            logger.warning("Included session '%s' not found in manifest.", session_key)
            continue

        session = manifest.sessions[session_key]

        # Merge global settings with per-session overrides
        settings = dict(manifest.global_settings)
        if session_key in manifest.session_overrides:
            override = manifest.session_overrides[session_key]
            if isinstance(override, dict):
                settings.update(override)

        plan.append((session_key, dict(session.files), settings))

    return plan


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


# Map detect_file_type() long names to the short names used by io_service
# Derived from all registered source profiles.
_PARSER_TYPE_TO_SHORT: dict[str, str] = get_all_file_type_to_source_tag()


def _classify_file(filename: str, filepath: str) -> str | None:
    """Classify a CSV file by its Finapres file type.

    First tries keyword matching on the filename (case-insensitive),
    then falls back to ``nova_research.parsers.detect_file_type``.
    """
    import re

    # Keyword matching (faster, no file I/O) — case-insensitive.
    # Use word-boundary regex to prevent substring false-positives
    # (e.g. "AT" matching "Patient" or "Data").
    filename_lower = filename.lower()
    for keyword, file_type in _FILE_TYPE_KEYWORDS.items():
        pattern = r"(?:^|[\s_\-])" + re.escape(keyword.lower()) + r"(?:$|[\s_\-\.])"
        if re.search(pattern, filename_lower):
            return file_type

    # Fall back to content-based detection
    try:
        detected = detect_file_type(filepath)
        if detected and isinstance(detected, str) and detected != "unknown":
            return _PARSER_TYPE_TO_SHORT.get(detected.lower(), detected.lower())
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Cannot read file for type detection: %s — %s", filepath, exc)
    except (ValueError, KeyError, IndexError) as exc:
        logger.warning("File type detection failed for %s: %s", filepath, exc)

    return None


def _compute_manifest_fingerprint(
    sessions: dict[str, SessionFiles],
) -> str:
    """Compute a SHA-256 fingerprint over all session file hashes."""
    h = hashlib.sha256()
    for key in sorted(sessions.keys()):
        session = sessions[key]
        h.update(key.encode("utf-8"))
        for ft in sorted(session.file_hashes.keys()):
            h.update(ft.encode("utf-8"))
            h.update(session.file_hashes[ft].encode("utf-8"))
    return h.hexdigest()


def _session_scope(root: Path, dirpath: Path, timestamp: str) -> str:
    """Return the study-relative scope used to disambiguate collisions."""
    rel_dir = dirpath.relative_to(root)
    parts = list(rel_dir.parts)
    if parts and parts[-1] == timestamp:
        parts = parts[:-1]
    return "/".join(parts)


def _build_session_key(
    timestamp: str,
    scope: str,
    scopes_for_timestamp: set[str],
    root_name: str,
) -> str:
    """Build a stable session key, qualifying only real timestamp collisions."""
    if len(scopes_for_timestamp) <= 1:
        return timestamp
    scope_prefix = scope or root_name
    return f"{scope_prefix}/{timestamp}"
