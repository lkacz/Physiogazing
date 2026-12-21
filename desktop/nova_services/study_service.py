# nova_services/study_service.py
"""Study file persistence — create, load, save .nova-study files."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from nova_services.diagnostic_recorder import diag
from nova_services.study_model import (
    Group,
    Participant,
    Recording,
    Session,
    SignalSlot,
    StudyFile,
    generate_group_id,
    is_unfilled_builder_slot,
    study_from_dict,
    study_to_dict,
)

logger = logging.getLogger(__name__)

STUDY_EXTENSION = ".nova-study"

# Current schema version — bump when the on-disk format changes.
CURRENT_SCHEMA_VERSION = 3

_SOURCE_HASH_CACHE: dict[str, tuple[int, int, int, str]] = {}


def _json_cache_default(obj: Any) -> Any:
    """Return a stable JSON representation for cache-key metadata."""

    if hasattr(obj, "to_dict"):
        return obj.to_dict()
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
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def compute_recording_parse_config_hash(recording: Any) -> str:
    """Hash import-mapping and parser settings that affect parsed signals.

    Source bytes are already covered by ``compute_source_hashes``. This hash
    covers the user-controlled parse reality: recording format, import profile,
    column mapping, and generic-text ``__text_config__`` when present.
    """

    payload = {
        "format": str(getattr(recording, "format", "") or ""),
        "import_profile": str(getattr(recording, "import_profile", "") or ""),
        "column_mapping": getattr(recording, "column_mapping", None) or {},
    }
    if payload["format"] in {"generic_text", "labchart_mat", "edf"}:
        # Reparse older caches after decimal, comment-clock and BDF fixes.
        payload["parser_revision"] = 2
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        default=_json_cache_default,
    )
    import hashlib

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalise_source_path_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))

# ── Schema migrations ─────────────────────────────────────────────
# Each migration takes a raw dict (as loaded from JSON) and returns the
# upgraded dict.  Migrations are applied in sequence: v1→v2, v2→v3, etc.

def _migrate_v1_to_v2(data: dict) -> dict:
    """v1 → v2: add ui_state and analysis_state dicts if missing."""
    data.setdefault("analysis_state", {})
    data.setdefault("ui_state", {})
    data["schema_version"] = 2
    return data


def _migrate_v2_to_v3(data: dict) -> dict:
    """v2 → v3: add the structural-group layer + signal-slot fields.

    All additions are additive with safe defaults (the per-entity fields
    — ``Participant.group_id``, ``Recording.signals`` — fall back to defaults
    in ``study_from_dict``), so this migration is lossless: it seeds the new
    top-level containers and bumps the version.
    """
    data.setdefault("groups", {})
    data.setdefault("next_group_id", 1)
    data.setdefault("preserve_empty_structure", False)
    data["schema_version"] = 3
    return data


_MIGRATIONS: dict[int, Any] = {
    1: _migrate_v1_to_v2,
    2: _migrate_v2_to_v3,
}


def _apply_migrations(data: dict) -> dict:
    """Apply forward migrations until the data reaches CURRENT_SCHEMA_VERSION."""
    version = data.get("schema_version", 1)
    if version > CURRENT_SCHEMA_VERSION:
        raise ValueError(
            f"Study file has schema version {version} but this version "
            f"of Physiogazing only supports up to {CURRENT_SCHEMA_VERSION}. "
            f"Please update Physiogazing."
        )
    while version < CURRENT_SCHEMA_VERSION:
        migrate_fn = _MIGRATIONS.get(version)
        if migrate_fn is None:
            raise ValueError(
                f"No migration path from schema version {version} "
                f"to {version + 1}."
            )
        data = migrate_fn(data)
        version = data.get("schema_version", version + 1)
    return data


# ------------------------------------------------------------------
# Empirical sampling rate estimation
# ------------------------------------------------------------------

def estimate_effective_sampling_rate(
    timestamps: np.ndarray,
    block_duration_sec: float = 10.0,
) -> dict[str, Any]:
    """Estimate effective sampling rate from irregular timestamps.

    Divides the recording into fixed-duration blocks and computes
    per-block Hz from the sample count and block span.  The overall
    rate uses the median inter-sample interval across all samples.

    Parameters
    ----------
    timestamps : np.ndarray
        Per-sample timestamps in seconds.
    block_duration_sec : float
        Duration of each block for per-block analysis.

    Returns
    -------
    dict with keys:
        - overall_hz: float — median-based estimate for the full signal
        - block_rates: list[float] — per-block Hz estimates
        - min_hz: float — lowest block rate
        - max_hz: float — highest block rate
        - std_hz: float — standard deviation of block rates
        - n_samples: int
        - duration_sec: float
        - n_gaps: int — number of gaps > 2x median interval
        - gap_threshold_sec: float — what counts as a gap
    """
    n = len(timestamps)

    if n < 2:
        return {
            "overall_hz": 0.0,
            "block_rates": [],
            "min_hz": 0.0,
            "max_hz": 0.0,
            "std_hz": 0.0,
            "n_samples": n,
            "duration_sec": 0.0,
            "n_gaps": 0,
            "gap_threshold_sec": 0.0,
        }

    diffs = np.diff(timestamps)
    finite_pos = diffs[np.isfinite(diffs) & (diffs > 0)]

    if len(finite_pos) == 0:
        raise ValueError(
            "Cannot estimate sampling rate: no positive finite time diffs."
        )

    median_dt = float(np.median(finite_pos))
    overall_hz = 1.0 / median_dt
    duration_sec = float(timestamps[-1] - timestamps[0])

    # Gap detection: gaps > 2x median interval
    gap_threshold = 2.0 * median_dt
    n_gaps = int(np.sum(diffs > gap_threshold))

    # Per-block rate estimation
    block_rates: list[float] = []
    if block_duration_sec > 0 and duration_sec > 0:
        t_start = float(timestamps[0])
        t_end = float(timestamps[-1])
        block_start = t_start
        while block_start < t_end:
            block_end = block_start + block_duration_sec
            mask = (timestamps >= block_start) & (timestamps < block_end)
            count = int(np.sum(mask))
            if count >= 2:
                block_ts = timestamps[mask]
                block_span = float(block_ts[-1] - block_ts[0])
                if block_span > 0:
                    block_rates.append((count - 1) / block_span)
            block_start = block_end

    if block_rates:
        rates_arr = np.array(block_rates)
        min_hz = float(np.min(rates_arr))
        max_hz = float(np.max(rates_arr))
        std_hz = float(np.std(rates_arr))
    else:
        min_hz = overall_hz
        max_hz = overall_hz
        std_hz = 0.0

    return {
        "overall_hz": round(overall_hz, 4),
        "block_rates": [round(r, 4) for r in block_rates],
        "min_hz": round(min_hz, 4),
        "max_hz": round(max_hz, 4),
        "std_hz": round(std_hz, 4),
        "n_samples": n,
        "duration_sec": round(duration_sec, 6),
        "n_gaps": n_gaps,
        "gap_threshold_sec": round(gap_threshold, 6),
    }


_LOCK_TIMEOUT_SEC = 10
_LOCK_RETRY_INTERVAL = 0.2


_held_study_locks = threading.local()


@contextlib.contextmanager
def _study_file_lock(study_path: str | Path, *, read_only: bool = False):
    """Serialize cooperating writers, including nested operations on this thread."""
    study_p = Path(study_path).resolve()
    held = getattr(_held_study_locks, "paths", None)
    if held is None:
        held = _held_study_locks.paths = set()
    if study_p in held:
        yield
        return
    lock_path = study_p.parent / f".{study_p.stem}.lock"
    try:
        # Keep the inode stable across acquisitions. Removing it while another
        # process is waiting can leave two writers holding different locks.
        lock_fh = open(lock_path, "a+b")
    except OSError:
        if not read_only:
            raise
        # The primary file is atomically replaced. Read-only users can still
        # inspect a complete snapshot when they cannot create the sidecar.
        yield
        return
    with lock_fh:
        lock_fh.seek(0)
        if not _acquire_lock(lock_fh, lock_path):
            raise TimeoutError(f"Another process is saving this study: {study_p}")
        held.add(study_p)
        try:
            yield
        finally:
            held.remove(study_p)
            _release_lock(lock_fh)


def _acquire_lock(lock_fh, lock_path: Path) -> bool:
    import time

    deadline = time.monotonic() + _LOCK_TIMEOUT_SEC
    while time.monotonic() < deadline:
        try:
            try:
                import msvcrt
                # A byte range past EOF may be locked on Windows.
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
            except ImportError:
                import fcntl
                fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            time.sleep(_LOCK_RETRY_INTERVAL)
    logger.warning("Timed out acquiring study lock %s", lock_path)
    return False


class StudyConflictError(OSError):
    """The study changed on disk after it was opened or last saved."""


def _file_revision(path: Path) -> str | None:
    try:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        return None


def _write_study_backup(target: Path) -> Path:
    backup = target.with_suffix(target.suffix + ".bak")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        shutil.copy2(target, staged_path)
        os.replace(staged_path, backup)
    finally:
        staged_path.unlink(missing_ok=True)
    return backup


@contextlib.contextmanager
def study_write_guard(study: StudyFile | None):
    """Check the revision under the publication lock, yielding True to its owner."""
    revision = getattr(study, "_disk_revision", None)
    if not isinstance(revision, tuple):
        yield False
        return
    target = Path(study.study_path).resolve()
    if target != Path(revision[0]):
        yield False
        return
    outermost = target not in getattr(_held_study_locks, "paths", ())
    with _study_file_lock(target):
        if revision[1] != _file_revision(target):
            raise StudyConflictError(
                f"{target.name} has changed on disk since this copy was opened. "
                "The newer study has been preserved."
            )
        yield outermost


def _release_lock(lock_fh) -> None:
    """Release the exclusive lock."""
    try:
        try:
            import msvcrt
            lock_fh.seek(0)
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        except ImportError:
            import fcntl
            fcntl.flock(lock_fh, fcntl.LOCK_UN)
    except OSError:
        logger.debug("Lock release failed (already released?)", exc_info=True)


def create_study(name: str, path: str) -> StudyFile:
    """Create a new study and save it to disk."""
    now = datetime.now(timezone.utc).isoformat()
    study = StudyFile(
        study_name=name,
        study_path=path,
        created_at=now,
        updated_at=now,
    )
    save_study(study)
    return study


def mark_finapres_qc_stale(study: StudyFile | None, recording_id: str, *, context=None) -> None:
    """Keep the original review and require F6/F7 for pre-alignment results."""
    analysis = getattr(study, "analysis_state", None)
    if isinstance(analysis, dict):
        stored_qc = analysis.get("per_recording_qc")
        if isinstance(stored_qc, dict):
            stored_qc.pop(recording_id, None)
        records = analysis.get("per_recording")
        entry = records.get(recording_id) if isinstance(records, dict) else None
        if isinstance(entry, dict):
            for name in ("qc_results", "segment_results", "segment_results_context"):
                entry.pop(name, None)
    for container in (analysis, context):
        if not isinstance(container, dict):
            continue
        for field in ("stale_qc_recordings", "stale_segment_recordings"):
            stale = container.get(field)
            if not isinstance(stale, list):
                stale = container[field] = []
            if recording_id not in stale:
                stale.append(recording_id)


def _invalidate_legacy_finapres_qc(study: StudyFile) -> None:
    from nova_services.qc_review_policy import legacy_finapres_device_qc

    analysis = study.analysis_state
    if not isinstance(analysis, dict):
        return
    saved = analysis.get("per_recording_qc")
    records = analysis.get("per_recording")
    for rec in get_all_recordings(study):
        if rec.format != "finapres_csv":
            continue
        entry = records.get(rec.id) if isinstance(records, dict) else None
        qc = saved.get(rec.id) if isinstance(saved, dict) else None
        if not qc and isinstance(entry, dict):
            qc = entry.get("qc_results")
        if not isinstance(qc, dict):
            continue
        checks = qc.get("check_masks")
        if legacy_finapres_device_qc(
            qc.get("flags", qc), qc.get("no_beat_status"),
            device_masks=isinstance(checks, dict) and any(
                isinstance(row, dict) and "DEV_NO_BEAT" in row for row in checks.values()
            ),
        ):
            mark_finapres_qc_stale(study, rec.id)
            logger.warning("Run QC (F6) and refresh results (F7) for legacy Finapres recording %s.", rec.id)


def load_study(path: str) -> StudyFile:
    """Load a study from a .nova-study JSON file.

    Applies forward schema migrations automatically.  If source files
    referenced by recordings have moved, attempts to resolve them
    relative to the study file location before giving up.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Study file not found: {path}")
    try:
        with _study_file_lock(p, read_only=True):
            # utf-8-sig is deliberately tolerant here: files saved by
            # Physiogazing remain plain UTF-8, while study files touched by
            # common Windows tools may gain a BOM.
            raw = p.read_bytes()
            data = json.loads(raw.decode("utf-8-sig"))

            # Schema migration — create backup before modifying
            file_version = data.get("schema_version", 1)
            if file_version < CURRENT_SCHEMA_VERSION:
                bak_path = _write_study_backup(p)
                logger.info(
                    "Created backup %s before migrating v%d → v%d",
                    bak_path, file_version, CURRENT_SCHEMA_VERSION,
                )
            data = _apply_migrations(data)
    except Exception as exc:
        if isinstance(exc, ValueError) and "raw" in locals():
            exc.study_disk_revision = hashlib.sha256(raw).hexdigest()
        diag.event("study.load_error", {"path": str(p), "error": str(exc)}, level="error")
        raise

    if "study_id" not in data:
        from uuid import NAMESPACE_URL, uuid5

        # Reopening a legacy study before its first save must reproduce its
        # id. Older files without a creation time are tied to their revision.
        primary_path = p.with_suffix("") if p.name.endswith(".nova-study.bak") else p
        origin = data.get("created_at") or hashlib.sha256(raw).hexdigest()
        seed = f"nova-study:{os.path.normcase(str(primary_path))}|{origin}"
        data["study_id"] = uuid5(NAMESPACE_URL, seed).hex
    try:
        study = study_from_dict(data)
    except ValueError as exc:
        exc.study_disk_revision = hashlib.sha256(raw).hexdigest()
        raise
    study.study_path = str(p)
    study._disk_revision = (str(p), hashlib.sha256(raw).hexdigest())
    _invalidate_legacy_finapres_qc(study)

    # Source path portability: try to resolve missing source files
    # relative to the study file's directory.
    _resolve_missing_sources(study)

    # Warn about recordings whose source files are still missing
    missing_recs = []
    for rec in get_all_recordings(study):
        for src in rec.source_paths:
            if not Path(src).exists():
                missing_recs.append(rec.id)
                break
    if missing_recs:
        diag.event("study.missing_sources", {
            "count": len(missing_recs),
            "recordings": missing_recs[:50],
        }, level="warn")

    return study


def restore_study_backup(study: StudyFile, path: str, primary_revision: str | None) -> None:
    """Promote the validated backup only if both files are still current."""
    target = Path(path).resolve()
    with _study_file_lock(target), study_write_guard(study):
        if _file_revision(target) != primary_revision:
            raise StudyConflictError(f"{target.name} changed while backup recovery was pending. Reopen the study.")
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
            staged_path = Path(staged.name)
        try:
            shutil.copy2(study.study_path, staged_path)
            revision = _file_revision(staged_path)
            if revision != study._disk_revision[1]:
                raise StudyConflictError("The backup changed while it was being restored.")
            staged_path.replace(target)
        finally:
            staged_path.unlink(missing_ok=True)
        study.study_path = str(target)
        study._disk_revision = (str(target), revision)


def save_study(study: StudyFile, *, require_new_file: bool = False) -> None:
    """Save a study to its .nova-study file (atomic write)."""
    if not study.study_path:
        raise ValueError("Cannot save study: study_path is not set")
    path = Path(study.study_path)
    target = path.parent.resolve() / path.name if require_new_file else path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with _study_file_lock(target), study_write_guard(study):
        backup = target.with_suffix(target.suffix + ".bak")
        if require_new_file and any(p.exists() or p.is_symlink() for p in (target, backup)):
            raise FileExistsError(f"A study or recovery copy already exists at {target}. Choose a new study filename.")
        updated_at = datetime.now(timezone.utc).isoformat()
        data = study_to_dict(study)
        data["updated_at"] = updated_at
        # Atomic write via temp file + rename
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent), suffix=".tmp",
        )
        try:
            with open(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, default=_json_default)
            revision = _file_revision(Path(tmp_path))
            if not require_new_file and target.exists():
                try:
                    _write_study_backup(target)
                except OSError:
                    logger.warning("Could not update the backup for %s", target)
            # A sharing violation can be transient. Keep the old primary until
            # the complete replacement succeeds, even when backup creation failed.
            import time

            for attempt in range(3):
                try:
                    if not require_new_file:
                        Path(tmp_path).replace(target)
                    elif os.name == "nt":
                        # Windows rename fails if the destination appeared after the check.
                        os.rename(tmp_path, target)
                    else:
                        # POSIX rename can overwrite an existing destination.
                        os.link(tmp_path, target)
                    break
                except (FileExistsError, PermissionError) as exc:
                    if attempt == 2 or (require_new_file and isinstance(exc, FileExistsError)):
                        raise
                    time.sleep(0.1 * (attempt + 1))
            study.updated_at = updated_at
            study._disk_revision = (str(target), revision)
            if require_new_file and os.name != "nt":
                try:
                    os.unlink(tmp_path)
                except OSError:
                    logger.warning("Could not remove the temporary study file %s", tmp_path)
        except BaseException as exc:
            diag.event("study.save_error", {"path": str(target), "error": str(exc)}, level="error")
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
            raise


_BIDS_LABEL_RE = re.compile(r"^[a-zA-Z0-9]+$")


def validate_bids_label(label: str) -> list[str]:
    """Check whether *label* is a valid BIDS entity value.

    Returns a list of warning strings (empty if valid).  This is a
    soft validation — callers may log the warnings rather than blocking.
    """
    warnings: list[str] = []
    if not label:
        warnings.append("Label is empty.")
        return warnings
    if not _BIDS_LABEL_RE.match(label):
        bad_chars = sorted(set(ch for ch in label if not _BIDS_LABEL_RE.match(ch)))
        warnings.append(
            f"Label {label!r} contains non-alphanumeric characters "
            f"({', '.join(repr(c) for c in bad_chars)}) which are not "
            f"allowed in BIDS entity values."
        )
    return warnings


def add_recording(
    study: StudyFile,
    participant_id: str,
    session_label: str,
    recording: Recording,
    *,
    compute_hashes: bool = True,
    group_id: str | None = None,
) -> None:
    """Add a recording to a study, creating participant/session if needed.

    Logs warnings if the participant ID or session label contain
    characters that are invalid for BIDS export.

    If *group_id* is given it must reference an existing group; a newly created
    participant is assigned to it. An existing participant's membership is left
    unchanged (use :func:`move_participant` to reassign).
    """
    if group_id is not None and group_id not in study.groups:
        raise ValueError(
            f"Cannot assign participant to unknown group '{group_id}'."
        )
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for existing in session.recordings:
                if existing is not recording and existing.id == recording.id:
                    raise ValueError(
                        f"Recording ID '{recording.id}' already exists in this study."
                    )

    for label, kind in [
        (participant_id, "participant ID"),
        (session_label, "session label"),
    ]:
        for warning in validate_bids_label(label):
            logger.warning("BIDS %s: %s", kind, warning)

    if participant_id not in study.participants:
        # Warn loudly when the new ID differs from an existing one only
        # by case ("ID7" vs "id7"). We do not auto-merge — that's the
        # user's call — but the duplicate becomes visible in the
        # diagnostic JSONL and the log so it surfaces during AI review.
        case_collisions = [
            existing
            for existing in study.participants
            if existing != participant_id
            and existing.casefold() == participant_id.casefold()
        ]
        if case_collisions:
            msg = (
                f"Adding participant '{participant_id}' that differs only "
                f"by letter case from existing participant(s) "
                f"{case_collisions!r}. Their data will be split across "
                f"separate BIDS subjects on export. Use rename_participant "
                f"to merge if these refer to the same person."
            )
            logger.warning(msg)
            diag.event("study.participant_case_collision", {
                "new_id": participant_id,
                "existing_ids": case_collisions,
                "fix_hint": (
                    "If these are the same person, rename the new "
                    "recordings under the existing participant ID "
                    "(File menu → rename participant) before exporting."
                ),
            }, level="warn")
        study.participants[participant_id] = Participant(
            id=participant_id, group_id=group_id,
        )
    participant = study.participants[participant_id]
    if session_label not in participant.sessions:
        participant.sessions[session_label] = Session(label=session_label)
    participant.sessions[session_label].recordings.append(recording)

    # Compute source file hashes if not already set
    if compute_hashes and recording.source_hashes is None and recording.source_paths:
        recording.source_hashes = compute_source_hashes(recording.source_paths)


def remove_recording(study: StudyFile, recording_id: str) -> bool:
    """Remove a recording by ID. Returns True if found and removed."""
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for i, rec in enumerate(session.recordings):
                if rec.id == recording_id:
                    session.recordings.pop(i)
                    return True
    return False


def rename_participant(study: StudyFile, old_id: str, new_id: str) -> None:
    """Rename a participant within a study.

    Raises ValueError if old_id is not found, new_id already exists,
    or new_id is empty.
    """
    if not new_id or not new_id.strip():
        raise ValueError("New participant ID must be non-empty")
    new_id = new_id.strip()
    if old_id not in study.participants:
        raise ValueError(f"Participant '{old_id}' not found")
    if new_id in study.participants:
        raise ValueError(f"Participant '{new_id}' already exists")
    # Refuse a rename that would create a case-only twin of another
    # existing participant. BIDS export treats them as separate
    # subjects and most file systems collide on case.
    case_collisions = [
        existing
        for existing in study.participants
        if existing != old_id
        and existing != new_id
        and existing.casefold() == new_id.casefold()
    ]
    if case_collisions:
        raise ValueError(
            f"Participant '{new_id}' differs only by letter case from "
            f"existing participant(s) {case_collisions!r}. Choose a "
            f"distinct ID or merge the recordings under the existing "
            f"participant first."
        )
    for warning in validate_bids_label(new_id):
        logger.warning("BIDS participant ID: %s", warning)
    participant = study.participants.pop(old_id)
    participant.id = new_id
    study.participants[new_id] = participant
    diag.event("study.participant_renamed", {"old_id": old_id, "new_id": new_id})


def rename_session(
    study: StudyFile,
    participant_id: str,
    old_label: str,
    new_label: str,
) -> None:
    """Rename a session within a participant.

    Raises ValueError if participant or session is not found, or new
    label already exists.
    """
    if not new_label or not new_label.strip():
        raise ValueError("New session label must be non-empty")
    new_label = new_label.strip()
    if participant_id not in study.participants:
        raise ValueError(f"Participant '{participant_id}' not found")
    participant = study.participants[participant_id]
    if old_label not in participant.sessions:
        raise ValueError(f"Session '{old_label}' not found")
    if new_label in participant.sessions:
        raise ValueError(
            f"Session '{new_label}' already exists for participant '{participant_id}'"
        )
    for warning in validate_bids_label(new_label):
        logger.warning("BIDS session label: %s", warning)
    old_session = participant.sessions.pop(old_label)
    # Create new Session to trigger __post_init__ validation
    new_session = Session(
        label=new_label,
        task_label=old_session.task_label,
        recordings=old_session.recordings,
    )
    participant.sessions[new_label] = new_session
    diag.event("study.session_renamed", {
        "participant_id": participant_id,
        "old_label": old_label,
        "new_label": new_label,
    })


def move_recording(
    study: StudyFile,
    recording_id: str,
    new_participant_id: str,
    new_session_label: str,
) -> None:
    """Move a recording to a different participant/session.

    Creates the target participant and/or session if they do not exist.
    Cleans up empty sessions and participants left behind.

    Raises
    ------
    ValueError
        If recording_id is not found, or new_participant_id / new_session_label
        are empty.
    """
    # Validate inputs BEFORE any mutations to prevent data loss
    if not new_participant_id or not new_participant_id.strip():
        raise ValueError("Target participant ID must be non-empty")
    if not new_session_label or not new_session_label.strip():
        raise ValueError("Target session label must be non-empty")
    new_participant_id = new_participant_id.strip()
    new_session_label = new_session_label.strip()

    # Find the recording and its current location
    recording = None
    source_pid: str | None = None
    source_slabel: str | None = None
    source_index: int = -1
    for pid, participant in study.participants.items():
        for slabel, session in participant.sessions.items():
            for i, rec in enumerate(session.recordings):
                if rec.id == recording_id:
                    recording = rec
                    source_pid = pid
                    source_slabel = slabel
                    source_index = i
                    break
            if recording:
                break
        if recording:
            break
    if recording is None:
        raise ValueError(f"Recording '{recording_id}' not found")

    # Add to new location first (creates participant/session if needed).
    # If this raises, the recording is still safe in its original location.
    add_recording(study, new_participant_id, new_session_label, recording)

    # Remove from old location only after successful add
    study.participants[source_pid].sessions[source_slabel].recordings.pop(source_index)

    # Clean up empty session/participant left behind — unless this is a
    # design-built study, where empty cells are intentional and must persist
    # (S-3). In that case the emptied slot stays put for re-filling.
    if not study.preserve_empty_structure:
        src_participant = study.participants.get(source_pid)
        if src_participant:
            src_session = src_participant.sessions.get(source_slabel)
            if src_session and not src_session.recordings:
                del src_participant.sessions[source_slabel]
            # Clean up empty participant left behind
            if not src_participant.sessions:
                del study.participants[source_pid]

    diag.event("study.recording_moved", {
        "recording_id": recording_id,
        "new_participant": new_participant_id,
        "new_session": new_session_label,
    })


# ── Structural group operations (v3) ──────────────────────────────


def _group_descendants(study: StudyFile, group_id: str) -> set[str]:
    """Return *group_id* plus all transitive child group ids."""
    result = {group_id}
    changed = True
    while changed:
        changed = False
        for gid, grp in study.groups.items():
            if grp.parent_id in result and gid not in result:
                result.add(gid)
                changed = True
    return result


def _normalised_group_label_key(label: str) -> str:
    return unicodedata.normalize("NFC", (label or "").strip()).casefold()


def _assert_sibling_label_unique(
    study: StudyFile, label: str, parent_id: str | None, *, exclude_id: str | None = None,
) -> None:
    """Reject a group *label* that collides with a sibling (same parent).

    Sibling labels must be unique so the exported ``cohort`` path uniquely
    identifies a group — otherwise two distinct groups would collapse to the
    same path string on export (a display-vs-export divergence). Different
    parents are fine: the path prefix disambiguates them.
    """
    target = _normalised_group_label_key(label)
    for gid, grp in study.groups.items():
        if gid == exclude_id:
            continue
        if (
            grp.parent_id == parent_id
            and _normalised_group_label_key(grp.label) == target
        ):
            where = "at the top level" if parent_id is None else "under the same parent"
            raise ValueError(
                f"A group labelled {label!r} already exists {where}; sibling "
                f"group labels must be unique so the exported cohort path stays "
                f"unambiguous."
            )


def _assert_group_label_export_safe(label: str) -> None:
    if "/" in label:
        raise ValueError(
            f"Group label {label!r} contains '/', the cohort path separator; "
            "rename the group so exported cohort paths stay unambiguous."
        )
    control_chars = sorted(
        {ch for ch in label if unicodedata.category(ch) == "Cc"}
    )
    if control_chars:
        chars = ", ".join(repr(ch) for ch in control_chars)
        raise ValueError(
            f"Group label {label!r} contains control characters ({chars}); "
            "rename the group so exported cohort values are not rewritten."
        )


def add_group(
    study: StudyFile,
    label: str,
    *,
    parent_id: str | None = None,
    attributes: dict[str, Any] | None = None,
) -> Group:
    """Create a structural group (cohort/dyad/…) and return it.

    *parent_id* enables nesting and must reference an existing group.
    """
    if parent_id is not None and parent_id not in study.groups:
        raise ValueError(f"Parent group '{parent_id}' not found")
    if not label or not label.strip():
        raise ValueError("Group label must be non-empty")
    label = label.strip()
    _assert_group_label_export_safe(label)
    _assert_sibling_label_unique(study, label, parent_id)
    for warning in validate_bids_label(label):
        logger.warning("Group label: %s", warning)
    gid = generate_group_id(study)
    group = Group(id=gid, label=label, parent_id=parent_id,
                  attributes=dict(attributes or {}))
    study.groups[gid] = group
    diag.event("study.group_added", {
        "group_id": gid, "label": label, "parent_id": parent_id,
    })
    return group


def rename_group(study: StudyFile, group_id: str, new_label: str) -> None:
    """Change a group's display label (its id is stable)."""
    if group_id not in study.groups:
        raise ValueError(f"Group '{group_id}' not found")
    if not new_label or not new_label.strip():
        raise ValueError("New group label must be non-empty")
    new_label = new_label.strip()
    _assert_group_label_export_safe(new_label)
    _assert_sibling_label_unique(
        study, new_label, study.groups[group_id].parent_id, exclude_id=group_id,
    )
    for warning in validate_bids_label(new_label):
        logger.warning("Group label: %s", warning)
    old_label = study.groups[group_id].label
    study.groups[group_id].label = new_label
    diag.event("study.group_renamed", {
        "group_id": group_id, "old_label": old_label, "new_label": new_label,
    })


def move_group(
    study: StudyFile, group_id: str, new_parent_id: str | None,
) -> None:
    """Reparent a group, rejecting cycles and missing targets."""
    if group_id not in study.groups:
        raise ValueError(f"Group '{group_id}' not found")
    if new_parent_id is not None:
        if new_parent_id not in study.groups:
            raise ValueError(f"Parent group '{new_parent_id}' not found")
        if new_parent_id in _group_descendants(study, group_id):
            raise ValueError(
                f"Cannot move group '{group_id}' under its own descendant "
                f"'{new_parent_id}' (would create a cycle)."
            )
    _assert_sibling_label_unique(
        study, study.groups[group_id].label, new_parent_id, exclude_id=group_id,
    )
    study.groups[group_id].parent_id = new_parent_id
    diag.event("study.group_moved", {
        "group_id": group_id, "new_parent_id": new_parent_id,
    })


def remove_group(
    study: StudyFile, group_id: str, mode: str = "reparent",
) -> list[str]:
    """Remove a group. *mode* decides the fate of its contents.

    - ``"reparent"`` (default): child groups and member participants are
      promoted to this group's parent (or ungrouped if top-level). Nothing is
      deleted. Returns ``[]``.
    - ``"cancel"``: no-op. Returns ``[]``.
    - ``"cascade"``: delete the group, its subgroups, their member
      participants and recordings. Returns the removed recording ids so the
      caller can purge any per-recording state (never silent — the GUI confirms
      first).

    The caller is responsible for snapshotting undo state before calling.
    """
    if mode == "cancel":
        return []
    if group_id not in study.groups:
        raise ValueError(f"Group '{group_id}' not found")
    if mode not in ("reparent", "cascade"):
        raise ValueError(
            f"remove_group mode must be 'reparent', 'cancel', or 'cascade', "
            f"got {mode!r}"
        )

    if mode == "reparent":
        new_parent = study.groups[group_id].parent_id
        for grp in study.groups.values():
            if grp.parent_id == group_id:
                grp.parent_id = new_parent
        for part in study.participants.values():
            if part.group_id == group_id:
                part.group_id = new_parent
        del study.groups[group_id]
        diag.event("study.group_removed", {
            "group_id": group_id, "mode": "reparent", "new_parent": new_parent,
        })
        return []

    # cascade
    doomed_groups = _group_descendants(study, group_id)
    removed_recording_ids: list[str] = []
    removed_participants: list[str] = []
    for pid in list(study.participants):
        if study.participants[pid].group_id in doomed_groups:
            for session in study.participants[pid].sessions.values():
                removed_recording_ids.extend(r.id for r in session.recordings)
            removed_participants.append(pid)
            del study.participants[pid]
    for gid in doomed_groups:
        study.groups.pop(gid, None)
    diag.event("study.group_removed", {
        "group_id": group_id, "mode": "cascade",
        "removed_groups": sorted(doomed_groups),
        "removed_participants": removed_participants,
        "removed_recordings": removed_recording_ids,
    }, level="warn")
    return removed_recording_ids


def move_participant(
    study: StudyFile, participant_id: str, new_group_id: str | None,
) -> None:
    """Reassign a participant's structural-group membership."""
    if participant_id not in study.participants:
        raise ValueError(f"Participant '{participant_id}' not found")
    if new_group_id is not None and new_group_id not in study.groups:
        raise ValueError(f"Group '{new_group_id}' not found")
    old = study.participants[participant_id].group_id
    study.participants[participant_id].group_id = new_group_id
    diag.event("study.participant_moved_group", {
        "participant_id": participant_id,
        "old_group_id": old, "new_group_id": new_group_id,
    })


# ── Signal-slot operations (v3) ───────────────────────────────────


def add_signal_slot(
    recording: Recording,
    *,
    role: str = "",
    signal_id: str = "",
    expected: bool = True,
) -> SignalSlot:
    """Declare a signal slot on a recording. Returns the new slot."""
    slot = SignalSlot(role=role, signal_id=signal_id, expected=expected)
    recording.signals.append(slot)
    diag.event("study.signal_slot_added", {
        "recording_id": recording.id, "role": role, "signal_id": signal_id,
    })
    return slot


def remove_signal_slot(
    recording: Recording, *, role: str | None = None, signal_id: str | None = None,
) -> int:
    """Remove signal slots matching the given role and/or signal_id.

    Raises ValueError if no criteria are given or nothing matches (never a
    silent no-op).
    """
    if role is None and signal_id is None:
        raise ValueError("remove_signal_slot needs a role and/or signal_id")

    def _matches(slot: SignalSlot) -> bool:
        if role is not None and slot.role != role:
            return False
        if signal_id is not None and slot.signal_id != signal_id:
            return False
        return True

    before = len(recording.signals)
    recording.signals = [s for s in recording.signals if not _matches(s)]
    removed = before - len(recording.signals)
    if removed == 0:
        raise ValueError(
            f"No signal slot on recording '{recording.id}' matched "
            f"role={role!r} signal_id={signal_id!r}"
        )
    diag.event("study.signal_slot_removed", {
        "recording_id": recording.id, "removed": removed,
    })
    return removed


def bind_signal_slot(
    recording: Recording, discovered_ids: list[str],
) -> dict[str, list[str]]:
    """Bind declared slots to signals actually present in an imported file.

    Matching is **exact on ``signal_id``** — never a silent fuzzy match. A slot
    that only carries a *role* (no ``signal_id``) cannot auto-bind and is
    reported as unmatched for the caller to map explicitly. Returns a report
    ``{"matched", "unmatched_expected", "extra"}`` so the GUI can surface gaps.
    """
    discovered = set(discovered_ids)
    matched: list[str] = []
    unmatched_expected: list[str] = []
    covered: set[str] = set()
    for slot in recording.signals:
        if slot.signal_id and slot.signal_id in discovered:
            slot.bound = True
            matched.append(slot.signal_id)
            covered.add(slot.signal_id)
        else:
            slot.bound = False
            if slot.expected:
                unmatched_expected.append(slot.signal_id or slot.role)
    extra = sorted(discovered - covered)
    report = {
        "matched": matched,
        "unmatched_expected": unmatched_expected,
        "extra": extra,
    }
    if unmatched_expected or extra:
        logger.warning(
            "Recording %s slot binding: %d matched, unmatched expected=%r, "
            "extra discovered=%r",
            recording.id, len(matched), unmatched_expected, extra,
        )
    diag.event("study.signal_slot_bound", {
        "recording_id": recording.id, **report,
    }, level="warn" if (unmatched_expected or extra) else "info")
    return report


def get_bound_recordings(study: StudyFile) -> list[Recording]:
    """Return all recordings that have source files (excludes builder slots).

    Use this anywhere unfilled design slots must not be processed/counted
    (autonomy, batch prefetch, export, readiness counts).
    """
    return [r for r in get_all_recordings(study) if r.source_paths]


def count_real_recordings(study: StudyFile) -> int:
    """Count recordings excluding unfilled slots **in a designed study**.

    Use for user-/AI-facing "N recordings" tallies so a design-built study with
    empty cells does not overstate how many recordings actually hold data. In a
    non-designed study (``preserve_empty_structure`` False) every recording is
    counted, preserving prior behaviour for legacy no-source recordings.
    """
    return sum(
        1 for rec in get_all_recordings(study)
        if not is_unfilled_builder_slot(study, rec)
    )


def get_recording(study: StudyFile, recording_id: str) -> Recording | None:
    """Find a recording by ID across all participants/sessions."""
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for rec in session.recordings:
                if rec.id == recording_id:
                    return rec
    return None


def get_all_recordings(study: StudyFile) -> list[Recording]:
    """Return all recordings across all participants/sessions."""
    result: list[Recording] = []
    for participant in study.participants.values():
        for session in participant.sessions.values():
            result.extend(session.recordings)
    return result


def get_participant_ids(study: StudyFile) -> list[str]:
    """Return sorted list of participant IDs."""
    return sorted(study.participants.keys())


def check_missing_sources(study: StudyFile) -> dict[str, list[str]]:
    """Check all recordings for missing source files.

    Returns dict: {recording_id: [missing_paths]}. Empty dict = all ok.
    """
    missing: dict[str, list[str]] = {}
    for rec in get_all_recordings(study):
        missing_paths = [p for p in rec.source_paths if not Path(p).exists()]
        if missing_paths:
            missing[rec.id] = missing_paths
    return missing


def _resolve_missing_sources(study: StudyFile) -> None:
    """Try to resolve missing source files relative to the study file.

    Accept a same-named file beside the study only when its content matches
    the saved source digest. Unverified paths remain available for explicit relinking.
    """
    if not study.study_path:
        return
    study_dir = Path(study.study_path).parent
    n_resolved = 0
    for rec in get_all_recordings(study):
        new_paths: list[str] = []
        changed = False
        for src in rec.source_paths:
            if Path(src).exists():
                new_paths.append(src)
                continue
            # Try relative to study directory
            filename = Path(src).name
            candidate = study_dir / filename
            stored_hashes = rec.source_hashes or {}
            stored_key = next((key for key in stored_hashes
                               if _normalise_source_path_key(key) == _normalise_source_path_key(src)), None)
            resolved = str(candidate.resolve())
            if (stored_key is not None and stored_hashes[stored_key] and candidate.is_file()
                    and compute_source_hashes([resolved]).get(resolved) == stored_hashes[stored_key]):
                new_paths.append(resolved)
                stored_hashes[resolved] = stored_hashes.pop(stored_key)
                changed = True
                n_resolved += 1
            else:
                new_paths.append(src)  # keep original (still broken)
                logger.warning(
                    "Source file not found for recording '%s': %s "
                    "(no verified match at %s)",
                    rec.id,
                    src,
                    str(candidate),
                )
        if changed:
            rec.source_paths = new_paths
    if n_resolved:
        logger.info(
            "Resolved %d missing source path(s) relative to study directory",
            n_resolved,
        )


def relink_recording(
    study: StudyFile,
    recording_id: str,
    new_paths: list[str],
    *,
    preserve_unchanged: bool = False,
) -> bool:
    """Record explicitly selected source files and their content hashes.

    Parameters
    ----------
    study : StudyFile
        The study containing the recording.
    recording_id : str
        ID of the recording to relink.
    new_paths : list[str]
        New absolute paths to the source files.

    Returns
    -------
    bool
        True if the recording was found and relinked.
    """
    rec = get_recording(study, recording_id)
    if rec is None:
        return False
    previous = {
        _normalise_source_path_key(key): digest for key, digest in (rec.source_hashes or {}).items()
    }
    rec.source_paths = [str(Path(p).resolve()) for p in new_paths]
    # A partially relinked multi-file recording still needs the expected
    # digest of every unresolved member for a future relocation.
    changed = [path for path in rec.source_paths
               if not preserve_unchanged or _normalise_source_path_key(path) not in previous]
    current = compute_source_hashes(changed)
    for path in rec.source_paths:
        expected = previous.get(_normalise_source_path_key(path))
        if path not in current and expected:
            current[path] = expected
    rec.source_hashes = current or None
    return True


def compute_source_hashes(paths: list[str], *, use_cache: bool = True) -> dict[str, str]:
    """Compute SHA-256 hashes for a list of source file paths.

    Skips files that don't exist or can't be read. Export verification can
    require a fresh read even when the file size and timestamps match.

    Returns
    -------
    dict[str, str]
        Mapping of path → hex digest.
    """
    import hashlib

    hashes: dict[str, str] = {}
    for path_str in paths:
        p = Path(path_str)
        try:
            stat_before = p.stat()
        except FileNotFoundError:
            logger.warning("Source file missing during hash computation: %s", path_str)
            _SOURCE_HASH_CACHE.pop(path_str, None)
            continue
        except OSError as exc:
            logger.warning("Could not stat %s for hashing: %s", path_str, exc)
            _SOURCE_HASH_CACHE.pop(path_str, None)
            continue

        cache_key = (
            int(stat_before.st_size),
            int(stat_before.st_mtime_ns),
            int(stat_before.st_ctime_ns),
        )
        cached = _SOURCE_HASH_CACHE.get(path_str) if use_cache else None
        if cached is not None and cached[:3] == cache_key:
            hashes[path_str] = cached[3]
            continue

        try:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while True:
                    chunk = f.read(1048576)
                    if not chunk:
                        break
                    h.update(chunk)
            digest = h.hexdigest()
            try:
                stat_after = p.stat()
            except OSError as exc:
                logger.warning("Could not stat %s after hashing: %s", path_str, exc)
                continue
            if (
                int(stat_after.st_size),
                int(stat_after.st_mtime_ns),
                int(stat_after.st_ctime_ns),
            ) != cache_key:
                logger.warning(
                    "Source file changed while hashing and was skipped: %s",
                    path_str,
                )
                _SOURCE_HASH_CACHE.pop(path_str, None)
                continue
            _SOURCE_HASH_CACHE[path_str] = (*cache_key, digest)
            hashes[path_str] = digest
        except OSError as exc:
            logger.warning("Could not hash %s: %s", path_str, exc)
    return hashes


def verify_session_source_hashes(session: Any) -> dict[str, str]:
    """Verify imported source bytes before publishing a reviewed session."""
    from nova_services.state_cache_keys import source_hashes_from_session

    hashes = source_hashes_from_session(session)
    if hashes and compute_source_hashes(list(hashes), use_cache=False) != hashes:
        raise ValueError(
            "A linked source file changed or is missing. Reopen the recording before exporting or transferring."
        )
    return hashes


def source_hashes_match(recording: Recording, *, use_cache: bool = True) -> bool:
    """Check whether a recording's stored source_hashes match the current files.

    Returns False if hashes are not set (forces re-computation) or if
    any file has changed or is missing.  Returns True only when all
    stored hashes match the current files.
    """
    if not getattr(recording, "source_hashes", None):
        return False  # no hashes stored — force re-computation
    source_paths = [
        str(path)
        for path in (getattr(recording, "source_paths", None) or [])
        if str(path)
    ]
    if not source_paths:
        return False

    stored_by_normalised_path = {
        _normalise_source_path_key(path_str): stored_hash
        for path_str, stored_hash in recording.source_hashes.items()
    }
    source_by_normalised_path = {
        _normalise_source_path_key(path_str): path_str
        for path_str in source_paths
    }
    if set(stored_by_normalised_path) != set(source_by_normalised_path):
        return False

    current = compute_source_hashes(list(source_by_normalised_path.values()), use_cache=use_cache)
    current_by_normalised_path = {
        _normalise_source_path_key(path_str): digest
        for path_str, digest in current.items()
    }
    for path_key, stored_hash in stored_by_normalised_path.items():
        current_hash = current_by_normalised_path.get(path_key)
        if current_hash is None:
            return False  # file missing
        if current_hash != stored_hash:
            return False  # file changed
    return True


def _json_default(obj: Any) -> Any:
    """Handle non-serializable types in JSON output."""
    import numpy as np
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ── Folder scanning & participant ID extraction ──────────────────────


@dataclass
class DiscoveredRecording:
    """Preview of a recording discovered during folder scanning."""

    suggested_participant_id: str
    suggested_session_label: str
    type: str  # "nova_bundle" | "single_file"
    format: str  # parser identifier
    source_paths: list[str]
    confidence: float = 0.0  # 0-1, how confident the ID extraction is


# Data file extensions we recognise
_DATA_EXTENSIONS = {".mat", ".edf", ".bdf", ".csv", ".txt", ".tsv", ".adicht"}

# NOVA timestamp pattern (matches e.g. "2000-01-01_12.00.00")
_NOVA_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2})")

# Participant ID patterns, tried in order (first match wins)
_ID_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"ID\d+", re.IGNORECASE), 0.9),
    (re.compile(r"sub-?\d+", re.IGNORECASE), 0.9),
    (re.compile(r"[Pp]\d+"), 0.9),
]

# Session label keywords to look for in filenames.
# Uses lookaround boundaries that treat _, -, . and string edges as
# separators (since filenames use _ as word separator, and \b treats
# _ as a word character).
_SESSION_KEYWORDS = [
    "baseline", "rest", "stress", "tilt", "intervention",
    "pre", "post", "followup", "control",
]
_SEP = r"(?:^|(?<=[_\-./\\]))"  # start-of-string or preceded by separator
_SEP_END = r"(?=$|[_\-./\\])"   # end-of-string or followed by separator
_SESSION_KEYWORD_RE = re.compile(
    _SEP + r"(" + "|".join(re.escape(kw) for kw in _SESSION_KEYWORDS) + r")" + _SEP_END,
    re.IGNORECASE,
)
_SESSION_NUMBER_RE = re.compile(
    r"(?:ses|session|visit|s)[-_]?(\d+)", re.IGNORECASE,
)


_SCAN_MAX_DEPTH = 10
_SCAN_MAX_FILES = 50_000


def nova_recording_timestamps(path: Path, *, root: Path | None = None) -> list[str]:
    """Return all stamps on the nearest labelled file or containing folder."""
    for candidate in (path, *path.parents):
        matches = _NOVA_TIMESTAMP_RE.findall(candidate.name)
        if matches:
            return matches
        if candidate == root:
            break
    return []


def nova_recording_timestamp(path: Path, *, root: Path | None = None) -> str | None:
    """Find a NOVA timestamp in a filename or nearby containing folder."""
    matches = nova_recording_timestamps(path, root=root)
    return matches[0] if matches else None


def partition_nova_recording_paths(
    sources: list[tuple[Path, str]],
    timestamp: str,
    *,
    root: Path | None = None,
) -> list[list[Path]]:
    """Split a timestamp group when different folders repeat a NOVA source type."""
    if len({file_type for _, file_type in sources}) == len(sources):
        return [[path for path, _ in sources]]

    by_recording_folder: dict[Path, list[tuple[Path, str]]] = {}
    for path, file_type in sources:
        recording_folder = path.parent
        for folder in path.parents:
            if folder == root:
                break
            if timestamp in folder.name:
                recording_folder = folder
                break
        by_recording_folder.setdefault(recording_folder, []).append((path, file_type))

    bundles: list[list[Path]] = []
    for folder_sources in by_recording_folder.values():
        if len({file_type for _, file_type in folder_sources}) == len(folder_sources):
            bundles.append([path for path, _ in folder_sources])
        else:
            # A common timestamp-named parent may contain independent exports.
            by_parent: dict[Path, list[Path]] = {}
            for path, _ in folder_sources:
                by_parent.setdefault(path.parent, []).append(path)
            bundles.extend(by_parent.values())
    return bundles


def scan_data_folder(
    folder_path: str,
    *,
    max_depth: int = _SCAN_MAX_DEPTH,
    max_files: int = _SCAN_MAX_FILES,
    skipped_nova_members: list[str] | None = None,
) -> list[DiscoveredRecording]:
    """Scan a folder recursively and discover data recordings.

    Parameters
    ----------
    folder_path : str
        Root folder to scan.
    max_depth : int
        Maximum directory depth to walk (default 10).
    max_files : int
        Maximum number of data files to collect (default 50 000).
    skipped_nova_members : list[str], optional
        Collect relative names of text files not recognized as NOVA exports.

    Returns
    -------
    list[DiscoveredRecording]
        Discovered recordings, with NOVA CSVs grouped into bundles.
    """
    from nova_research.parsers import detect_file_type

    root = Path(folder_path)
    root_depth = len(root.parts)
    all_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(folder_path):
        dirnames.sort()
        filenames.sort()
        current_depth = len(Path(dirpath).parts) - root_depth
        # Skip files if beyond max_depth
        if current_depth > max_depth:
            dirnames.clear()
            continue
        # Don't descend further if at max_depth
        if current_depth >= max_depth:
            dirnames.clear()
        for fname in filenames:
            fp = Path(dirpath) / fname
            if fp.suffix.lower() in _DATA_EXTENSIONS:
                all_files.append(fp)
                if len(all_files) >= max_files:
                    logger.warning(
                        "scan_data_folder: hit file limit (%d), "
                        "stopping scan.", max_files,
                    )
                    break
        if len(all_files) >= max_files:
            break

    # Separate NOVA CSVs from everything else
    nova_files: dict[str, list[tuple[Path, str]]] = {}
    nova_bundles: list[tuple[str, list[Path]]] = []
    non_nova: list[Path] = []

    for fp in all_files:
        ext = fp.suffix.lower()
        if ext in {".csv", ".txt", ".tsv"}:
            try:
                ftype = detect_file_type(fp.name)
            except (OSError, PermissionError) as exc:
                logger.warning("Skipping unreadable file '%s': %s", fp, exc)
                continue
            if ftype == "unknown" and skipped_nova_members is not None:
                skipped_nova_members.append(str(fp.relative_to(root)))
            if ftype != "unknown":
                ts_key = nova_recording_timestamp(fp, root=root)
                if ts_key:
                    nova_files.setdefault(ts_key, []).append((fp, ftype))
                else:
                    nova_bundles.append((fp.name, [fp]))
            elif ext in {".csv", ".tsv"}:
                # Unrecognised CSV/TSV — treat as generic text data
                non_nova.append(fp)
            # else: unrecognised .txt files are skipped (not data)
        else:
            non_nova.append(fp)

    results: list[DiscoveredRecording] = []

    # Build NOVA bundles
    for timestamp, sources in nova_files.items():
        nova_bundles.extend(
            (timestamp, paths)
            for paths in partition_nova_recording_paths(sources, timestamp, root=root)
        )

    for _, paths in sorted(nova_bundles, key=lambda group: group[0]):
        sorted_paths = sorted(str(p) for p in paths)
        # Extract ID from the filename, falling back to folder names
        representative = paths[0]
        ancestors = _ancestor_names(representative, root)
        pid, confidence = _extract_single_id(representative.name, ancestor_names=ancestors)
        session_label = _extract_session_label(representative.name, ancestor_names=ancestors)
        results.append(DiscoveredRecording(
            suggested_participant_id=pid,
            suggested_session_label=session_label,
            type="nova_bundle",
            format="finapres_csv",
            source_paths=sorted_paths,
            confidence=confidence,
        ))

    # Build single-file entries for non-NOVA files
    for fp in sorted(non_nova, key=lambda p: p.name):
        ext = fp.suffix.lower()
        if ext == ".mat":
            fmt = "labchart_mat"
        elif ext in {".edf", ".bdf"}:
            fmt = "edf"
        elif ext == ".adicht":
            fmt = "adicht"
        elif ext in {".csv", ".txt", ".tsv"}:
            fmt = "generic_text"
        else:
            continue  # skip unrecognised extensions

        ancestors = _ancestor_names(fp, root)
        pid, confidence = _extract_single_id(fp.name, ancestor_names=ancestors)
        session_label = _extract_session_label(fp.name, ancestor_names=ancestors)
        results.append(DiscoveredRecording(
            suggested_participant_id=pid,
            suggested_session_label=session_label,
            type="single_file",
            format=fmt,
            source_paths=[str(fp)],
            confidence=confidence,
        ))

    return results


def extract_participant_ids(
    filenames: list[str],
    pattern: str | None = None,
) -> dict[str, str]:
    """Extract participant IDs from a list of filenames.

    Parameters
    ----------
    filenames : list[str]
        List of filename strings (basenames or full paths).
    pattern : str, optional
        Custom regex pattern to use instead of built-in patterns.

    Returns
    -------
    dict[str, str]
        Mapping of filename -> extracted participant ID.
    """
    if not filenames:
        return {}

    result: dict[str, str] = {}
    for fname in filenames:
        basename = os.path.basename(fname)
        if pattern is not None:
            match = re.search(pattern, basename)
            if match:
                result[fname] = match.group(0)
                continue
        # If a full path was given, derive ancestor folder names for fallback.
        # Exclude drive letters and root path components.
        ancestors: list[str] | None = None
        if os.sep in fname or "/" in fname:
            parent = Path(fname).parent
            # Use only directory names, skip the root/drive (parts[0])
            parts = parent.parts
            if parts:
                ancestors = list(reversed(parts[1:])) if len(parts) > 1 else None
        pid, _ = _extract_single_id(basename, ancestor_names=ancestors)
        result[fname] = pid
    return result


def _ancestor_names(file_path: Path, scan_root: Path) -> list[str]:
    """Return folder names between *file_path* and *scan_root*, nearest first.

    For ``scan_root/a/b/c/file.csv`` returns ``["c", "b", "a"]``.
    Returns empty list if the file is at the scan root, or if the file
    is outside the scan root (different drive, etc.).
    """
    try:
        resolved_file = file_path.resolve()
        resolved_root = scan_root.resolve()
    except OSError:
        return []
    # Check that the file is actually inside the scan root
    try:
        resolved_file.relative_to(resolved_root)
    except ValueError:
        return []  # file is outside scan_root
    names: list[str] = []
    current = resolved_file.parent
    while current != resolved_root and current != current.parent:
        names.append(current.name)
        current = current.parent
    return names


def _extract_single_id(
    filename: str,
    ancestor_names: list[str] | None = None,
) -> tuple[str, float]:
    """Extract a participant ID from a filename or ancestor folder names.

    Tries the filename first, then walks ancestor folder names (nearest
    parent first) looking for ID patterns.

    Returns (id_string, confidence).
    """
    basename = os.path.basename(filename)
    # Try each built-in pattern against the filename
    for pat, confidence in _ID_PATTERNS:
        match = pat.search(basename)
        if match:
            return match.group(0), confidence

    # Try ancestor folder names (nearest parent first)
    if ancestor_names:
        for folder_name in ancestor_names:
            for pat, _conf in _ID_PATTERNS:
                match = pat.search(folder_name)
                if match:
                    # Slightly lower confidence than a direct filename match
                    return match.group(0), 0.85

    # Fallback: use the filename stem
    stem = Path(basename).stem
    if stem:
        return stem, 0.3
    return basename, 0.3


def _extract_session_label(
    filename: str,
    ancestor_names: list[str] | None = None,
) -> str:
    """Extract a session label from a filename or ancestor folder names.

    Looks for known keywords (baseline, rest, stress, etc.) and session
    numbering patterns (ses01, session1, visit1).  Falls back to checking
    ancestor folder names, then defaults to ``"ses01"``.
    """
    basename = os.path.basename(filename).lower()
    stem = Path(basename).stem

    # Check for session keywords in filename (word-boundary match)
    kw_match = _SESSION_KEYWORD_RE.search(stem)
    if kw_match:
        return kw_match.group(1).lower()

    # Check for session numbering in filename
    m = _SESSION_NUMBER_RE.search(stem)
    if m:
        return f"ses{int(m.group(1)):02d}"

    # Try ancestor folder names (nearest parent first)
    if ancestor_names:
        for folder_name in ancestor_names:
            folder_lower = folder_name.lower()
            kw_match = _SESSION_KEYWORD_RE.search(folder_lower)
            if kw_match:
                return kw_match.group(1).lower()
            m = _SESSION_NUMBER_RE.search(folder_lower)
            if m:
                return f"ses{int(m.group(1)):02d}"

    return "ses01"


# Regex to extract all contiguous digit groups from a string
_NUMERIC_COMPONENT_RE = re.compile(r"\d+")


def suggest_id_matches(
    existing_ids: list[str],
    new_ids: list[str],
) -> dict[str, str | None]:
    """Suggest matches between new IDs and existing participant IDs.

    Uses numeric component matching: "ID7" matches "P7" because both
    contain "7".

    Returns dict: {new_id: matched_existing_id or None}
    """
    if not existing_ids or not new_ids:
        return {nid: None for nid in new_ids}

    # Build a map: numeric_component -> list of existing IDs that contain it
    existing_by_numeric: dict[str, list[str]] = {}
    for eid in existing_ids:
        for num in _NUMERIC_COMPONENT_RE.findall(eid):
            existing_by_numeric.setdefault(num, []).append(eid)

    result: dict[str, str | None] = {}
    for nid in new_ids:
        # Check exact match first
        if nid in existing_ids:
            result[nid] = nid
            continue

        # Find existing IDs sharing a numeric component
        candidates: set[str] = set()
        for num in _NUMERIC_COMPONENT_RE.findall(nid):
            for eid in existing_by_numeric.get(num, []):
                candidates.add(eid)

        if len(candidates) == 1:
            result[nid] = next(iter(candidates))
        else:
            result[nid] = None

    # Detect and nullify ambiguous matches (multiple new IDs -> same existing)
    from collections import Counter
    match_counts = Counter(v for v in result.values() if v is not None)
    for new_id, existing_id in list(result.items()):
        if existing_id is not None and match_counts[existing_id] > 1:
            result[new_id] = None

    return result
