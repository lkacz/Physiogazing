"""Privacy-conscious support bundle export for research-preview feedback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any, Iterable
import zipfile

from nova_services.app_metadata import (
    APP_NAME,
    APP_RELEASE_STAGE,
    APP_RESEARCH_PREVIEW_NOTICE,
    APP_VERSION,
)
from nova_services.diagnostic_recorder import diag as default_diag


_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_COMMON_FILE_PATH_RE = re.compile(
    r"(?i)(?<![\w])(?:(?:[a-z]:\\)|/(?:Users|home|var|tmp|private|mnt|Volumes)/)"
    r"[^\"<>|\r\n]*?\."
    r"(?:nova-study|edf|bdf|csv|tsv|txt|json|jsonl|png|jpe?g|xlsx?|html|md|xml|exe|msixupload|msix)\b"
)
_WINDOWS_PATH_RE = re.compile(
    r"(?i)(?<![\w])(?:[a-z]:\\(?:[^\\/:*?\"<>|\r\n]+\\)*[^\\/:*?\"<>|\s\r\n]*)"
)
_UNIX_PATH_RE = re.compile(
    r"(?<![\w])/(?:Users|home|var|tmp|private|mnt|Volumes)(?:/[^\s,;:)\]}]+)+"
)
_PATH_PLACEHOLDER_TAIL_RE = re.compile(r"\[path\](?:[\\/][^\s,;:)\]}]+)+")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"password|secret)\b(\s*[:=]\s*)([\"']?)[^\"'\s,;}]+"
)
_IDENTITY_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(participant(?:[_-]?id)?|subject(?:[_-]?id)?|session(?:[_-]?id)?|"
    r"recording(?:[_-]?(?:id|key|label))?|study[_-]?name)\b"
    r"(\s*[:=]\s*)([\"']?)[^\"'\s,;}]+"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}")
_COMMON_API_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{10,}\b")

_SECRET_KEYS = {
    "api_key",
    "apikey",
    "auth_token",
    "access_token",
    "refresh_token",
    "token",
    "password",
    "secret",
    "authorization",
}
_IDENTITY_KEYS = {
    "participant",
    "participant_id",
    "participantid",
    "subject",
    "subject_id",
    "subjectid",
    "session",
    "session_id",
    "sessionid",
    "recording",
    "recording_id",
    "recording_key",
    "recording_label",
    "study_name",
}
_NOTES_KEYS = {"note", "notes", "recording_notes", "session_notes", "study_notes", "description"}

# Diagnostic payloads are local working data. Build the shareable record from
# known fields so a new producer cannot disclose a study label or signal array.
_SUPPORT_CATEGORIES = frozenset({
    "ai.autonomy", "ai.chat", "app", "cache", "crossref", "data", "decision",
    "detection", "diagnostic", "export", "export.dataset", "ingest",
    "interpolation", "invariant", "performance", "pipeline", "provenance",
    "qc", "segments", "study", "tier1", "worker",
})
_SUPPORT_ACTIONS = frozenset({
    "applied", "completed", "error", "exception_handled", "failed",
    "fallback_used", "loaded", "mismatch", "participant_renamed",
    "raw_signal_built", "recording_moved", "ring_buffer_overflow", "save_error",
    "session_built", "session_renamed", "session_summary", "signal_built",
    "stage_input", "stage_output", "start", "started", "violation",
})
_SUPPORT_LEVELS = frozenset({"debug", "info", "warn", "error", "fatal"})
_SUPPORT_COUNTS = (
    "count", "n_errors", "n_issues", "n_points", "n_recordings",
    "n_signals", "n_warnings",
)


def _support_event(event: Any) -> dict[str, Any]:
    if not isinstance(event, dict):
        event = {}
    safe: dict[str, Any] = {}
    for field, vocabulary in (
        ("category", _SUPPORT_CATEGORIES),
        ("action", _SUPPORT_ACTIONS),
        ("level", _SUPPORT_LEVELS),
    ):
        value = event.get(field)
        safe[field] = (
            value if isinstance(value, str) and value in vocabulary else "unknown"
        )
    data = event.get("data")
    if isinstance(data, dict):
        safe["data"] = {
            key: data[key] for key in _SUPPORT_COUNTS
            if type(data.get(key)) is int and data[key] >= 0
        }
    return safe


def _support_summary(summary: dict[str, Any]) -> dict[str, Any]:
    safe = {}
    for key in ("session_duration_sec", "peak_memory_mb", "dropped_events"):
        value = summary.get(key)
        if type(value) in (float, int) and math.isfinite(value) and value >= 0:
            safe[key] = value
    anomalies = summary.get("anomalies")
    if isinstance(anomalies, dict) and type(anomalies.get("count")) is int:
        safe["anomaly_count"] = anomalies["count"]
    return safe


@dataclass(frozen=True)
class SupportBundleResult:
    """Summary returned after a support bundle is written."""

    path: Path
    files: tuple[str, ...]
    diagnostics_events: int
    diagnostics_log_lines: int
    warnings: tuple[str, ...] = ()


def default_support_bundle_path(base_dir: str | Path | None = None) -> Path:
    """Return a timestamped support-bundle path."""

    root = Path(base_dir) if base_dir is not None else Path.home()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return root / f"Physiogazing-support-bundle-{stamp}.zip"


def sanitize_support_text(
    text: str,
    *,
    extra_redactions: Iterable[str | Path] | None = None,
) -> str:
    """Remove common secrets, direct identifiers, emails, and local paths."""

    redacted = str(text)
    redacted = _COMMON_FILE_PATH_RE.sub("[path]", redacted)
    candidates: list[str] = []
    try:
        candidates.append(str(Path.home()))
    except OSError:
        pass
    if extra_redactions:
        candidates.extend(str(item) for item in extra_redactions if str(item))

    for candidate in sorted({p for p in candidates if p}, key=len, reverse=True):
        redacted = redacted.replace(candidate, "[path]")
        redacted = redacted.replace(candidate.replace("\\", "/"), "[path]")

    redacted = _COMMON_FILE_PATH_RE.sub("[path]", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}{match.group(3)}[redacted]"
        ),
        redacted,
    )
    redacted = _IDENTITY_ASSIGNMENT_RE.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}{match.group(3)}[redacted-id]"
        ),
        redacted,
    )
    redacted = _BEARER_RE.sub("Bearer [redacted]", redacted)
    redacted = _COMMON_API_KEY_RE.sub("[redacted-api-key]", redacted)
    redacted = _EMAIL_RE.sub("[email]", redacted)
    redacted = _WINDOWS_PATH_RE.sub("[path]", redacted)
    redacted = _UNIX_PATH_RE.sub("[path]", redacted)
    redacted = _PATH_PLACEHOLDER_TAIL_RE.sub("[path]", redacted)
    return redacted


def sanitize_support_payload(
    value: Any,
    *,
    extra_redactions: Iterable[str | Path] | None = None,
    key: str | None = None,
) -> Any:
    """Recursively sanitize a JSON-like diagnostic payload."""

    key_name = str(key or "").lower()
    if _is_secret_key(key_name):
        return "[redacted]"
    if _is_path_key(key_name):
        return "[path]"
    if key_name in _IDENTITY_KEYS:
        return "[redacted-id]"
    if key_name in _NOTES_KEYS:
        return "[redacted]"

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, raw_value in value.items():
            clean_key = sanitize_support_text(
                str(raw_key), extra_redactions=extra_redactions
            )
            cleaned[clean_key] = sanitize_support_payload(
                raw_value,
                extra_redactions=extra_redactions,
                key=str(raw_key),
            )
        return cleaned
    if isinstance(value, (list, tuple, set, frozenset)):
        return [
            sanitize_support_payload(
                item, extra_redactions=extra_redactions, key=key
            )
            for item in value
        ]
    if isinstance(value, Path):
        return sanitize_support_text(str(value), extra_redactions=extra_redactions)
    if isinstance(value, str):
        return sanitize_support_text(value, extra_redactions=extra_redactions)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_support_text(str(value), extra_redactions=extra_redactions)


def create_support_bundle(
    output_path: str | Path,
    *,
    diagnostic_recorder: Any | None = None,
    study: Any | None = None,
    app_state: Any | None = None,
    study_path: str | Path | None = None,
    recent_events: int = 250,
    log_tail_lines: int = 250,
) -> SupportBundleResult:
    """Write a redacted support bundle zip.

    The bundle intentionally avoids raw study files, AI chats, provider logs,
    recordings, exports, and credentials. It is meant for research-preview
    feedback triage, not for data transfer.
    """

    recorder = diagnostic_recorder or default_diag
    destination = Path(output_path)
    if destination.suffix.lower() != ".zip":
        destination = destination.with_suffix(".zip")
    destination.parent.mkdir(parents=True, exist_ok=True)

    extra_redactions = _extra_redactions(study_path)
    files: list[str] = []
    warnings: list[str] = []
    diagnostics_events = 0
    diagnostics_log_lines = 0

    metadata = _build_metadata(study=study, app_state=app_state, study_path=study_path)
    metadata = sanitize_support_payload(metadata, extra_redactions=extra_redactions)

    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
    ) as zf:
        _write_text(zf, "README.md", _support_readme(), files)
        _write_json(zf, "metadata.json", metadata, files)

        try:
            summary = recorder.build_live_summary()
        except Exception:  # pragma: no cover - defensive UI path
            summary = {}
            warnings.append("Diagnostic live summary was unavailable.")
        _write_json(
            zf,
            "diagnostics/live-summary.json",
            _support_summary(summary),
            files,
        )

        try:
            event_count = max(0, int(recent_events))
            events = recorder.get_recent_events(n=event_count) if event_count else []
        except Exception:  # pragma: no cover - defensive UI path
            events = []
            warnings.append("Recent diagnostic events were unavailable.")
        safe_events = [_support_event(event) for event in events]
        diagnostics_events = len(safe_events)
        _write_json(zf, "diagnostics/recent-events.json", safe_events, files)

        log_path = getattr(recorder, "current_log_path", None)
        safe_tail, tail_warning = _read_diagnostic_tail(
            Path(log_path) if log_path else None,
            max_lines=max(0, int(log_tail_lines)),
        )
        if tail_warning:
            warnings.append(tail_warning)
        diagnostics_log_lines = len(safe_tail)
        if safe_tail:
            _write_text(
                zf,
                "diagnostics/log-tail-redacted.jsonl",
                "\n".join(safe_tail) + "\n",
                files,
            )

    _chmod_user_only(destination)
    return SupportBundleResult(
        path=destination,
        files=tuple(files),
        diagnostics_events=diagnostics_events,
        diagnostics_log_lines=diagnostics_log_lines,
        warnings=tuple(warnings),
    )


def _is_secret_key(key_name: str) -> bool:
    normalized = key_name.replace("-", "_")
    return normalized in _SECRET_KEYS or normalized.endswith("_secret")


def _is_path_key(key_name: str) -> bool:
    normalized = key_name.replace("-", "_")
    return (
        normalized == "path"
        or normalized.endswith("_path")
        or normalized.endswith("_file")
        or normalized.endswith("_filename")
        or normalized in {"file", "filename", "directory", "folder", "cwd"}
    )


def _extra_redactions(study_path: str | Path | None) -> tuple[str, ...]:
    values: list[str] = []
    if study_path:
        path = Path(study_path)
        values.append(str(path))
        if path.parent:
            values.append(str(path.parent))
    return tuple(values)


def _build_metadata(
    *,
    study: Any | None,
    app_state: Any | None,
    study_path: str | Path | None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "app": {
            "name": APP_NAME,
            "version": APP_VERSION,
            "release_stage": APP_RELEASE_STAGE,
            "research_preview_notice": APP_RESEARCH_PREVIEW_NOTICE,
        },
        "created_at_utc": now,
        "runtime": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "privacy": {
            "raw_study_files_included": False,
            "raw_recordings_included": False,
            "ai_chat_history_included": False,
            "provider_credentials_included": False,
            "local_paths_redacted": True,
            "direct_identifiers_redacted": True,
        },
        "study": _summarize_study(study, app_state, study_path),
    }


def _summarize_study(
    study: Any | None,
    app_state: Any | None,
    study_path: str | Path | None,
) -> dict[str, Any]:
    recordings = _study_recordings_for_summary(study)
    signal_count = 0
    for recording in recordings:
        signals = getattr(recording, "signals", None)
        if isinstance(recording, dict):
            signals = recording.get("signals", signals)
        signal_count += len(_safe_sequence(signals))

    segment_defs = getattr(app_state, "segment_defs", None)
    export_parameters = getattr(app_state, "export_parameters", None)

    return {
        "loaded": study is not None,
        "study_path_present": bool(study_path),
        "recording_count": len(recordings),
        "signal_count": signal_count,
        "segment_definition_count": len(_safe_sequence(segment_defs)),
        "export_parameter_count": len(_safe_sequence(export_parameters)),
    }


def _study_recordings_for_summary(study: Any | None) -> list[Any]:
    if study is None:
        return []
    from nova_services.study_model import is_unfilled_builder_slot

    def _keep(recording: Any) -> bool:
        return not is_unfilled_builder_slot(study, recording)

    participants = (
        study.get("participants", {})
        if isinstance(study, dict)
        else getattr(study, "participants", {})
    )
    if isinstance(participants, dict) and participants:
        recordings: list[Any] = []
        for participant in participants.values():
            sessions = (
                participant.get("sessions", {})
                if isinstance(participant, dict)
                else getattr(participant, "sessions", {})
            )
            if not isinstance(sessions, dict):
                continue
            for session in sessions.values():
                session_recordings = (
                    session.get("recordings", [])
                    if isinstance(session, dict)
                    else getattr(session, "recordings", [])
                )
                recordings.extend(
                    rec for rec in _safe_sequence(session_recordings)
                    if _keep(rec)
                )
        return recordings

    flat_recordings = _safe_sequence(getattr(study, "recordings", None))
    if not flat_recordings and isinstance(study, dict):
        flat_recordings = _safe_sequence(study.get("recordings"))
    return [rec for rec in flat_recordings if _keep(rec)]


def _safe_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, dict):
        return list(value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        return []


def _support_readme() -> str:
    return (
        f"# {APP_NAME} Support Bundle\n\n"
        f"{APP_RESEARCH_PREVIEW_NOTICE}\n\n"
        "This bundle is intended for research-preview feedback and troubleshooting. "
        "It should not contain raw recordings, study files, exports, AI chat "
        "history, provider prompts, API keys, OAuth tokens, or local absolute "
        "paths.\n\n"
        "Please review the files in this zip before sharing it. If anything looks "
        "sensitive, delete the bundle and share a shorter redacted description "
        "instead.\n"
    )


def _read_diagnostic_tail(
    log_path: Path | None,
    *,
    max_lines: int,
) -> tuple[list[str], str | None]:
    """Return the redacted log tail plus a reason when it is unavailable.

    The reason never carries the log path: the bundle's whole contract is
    that no local path leaves the machine.
    """
    if max_lines <= 0:
        return [], None
    if log_path is None:
        return [], "No active diagnostic log was available."
    try:
        with log_path.open(encoding="utf-8", errors="replace") as log:
            lines = deque(log, maxlen=max_lines)
    except OSError as exc:
        return [], f"Diagnostic log tail was unreadable ({type(exc).__name__})."

    safe_lines: list[str] = []
    for line in lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            payload = None
        safe_lines.append(json.dumps(_support_event(payload), sort_keys=True))
    return safe_lines, None


def _write_json(
    zf: zipfile.ZipFile,
    name: str,
    payload: Any,
    files: list[str],
) -> None:
    zf.writestr(name, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    files.append(name)


def _write_text(
    zf: zipfile.ZipFile,
    name: str,
    text: str,
    files: list[str],
) -> None:
    zf.writestr(name, text)
    files.append(name)


def _chmod_user_only(path: Path) -> None:
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
