"""
AI Chat History — conversation persistence as JSON files.

Stores chat sessions in ``.physiogazing-study-chat/`` alongside the study file,
or in a fallback user directory when no study is open.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nova_services.app_metadata import APP_NAME
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_ROLES = frozenset({
    "user",
    "assistant",
    "error",
    "system",
    "context_update",
    "trimmed",
    "tool_pending",
    "tool_applied",
    "tool_skipped",
})
_MAX_CHAT_FILE_BYTES = 5 * 1024 * 1024
_MAX_CHAT_MESSAGES = 2_000
_MAX_MESSAGE_CHARS = 1_000_000
_MAX_METADATA_CHARS = 4_096


def _restrict_owner_only(path: Path | str, mode: int) -> None:
    """Best-effort owner-only permissions for sensitive chat artifacts."""
    try:
        os.chmod(path, mode)
    except OSError:
        pass


@dataclass
class ChatMessage:
    """One message in a chat conversation."""

    role: str          # "user" | "assistant" | "error" | "system" | "context_update"
    content: str
    timestamp: str = ""  # ISO 8601 UTC

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()


@dataclass
class ChatSession:
    """A complete chat conversation."""

    session_id: str
    study_name: str = ""
    created_at: str = ""
    provider: str = ""
    model: str = ""
    messages: list[ChatMessage] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()
        if not self.session_id:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
            short_uuid = uuid.uuid4().hex[:8]
            self.session_id = f"chat_{ts}_{short_uuid}"


def _is_linklike(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        is_junction = getattr(path, "is_junction", None)
        return bool(callable(is_junction) and is_junction())
    except OSError:
        return True


def _direct_private_child(parent: Path, child_name: str) -> Path:
    """Create/validate a non-link direct child of a trusted resolved parent."""
    trusted_parent = parent.expanduser().resolve()
    candidate = trusted_parent / child_name
    if candidate.exists() and _is_linklike(candidate):
        raise ValueError("Chat history directory must not be a link or junction")
    candidate.mkdir(parents=False, exist_ok=True)
    if _is_linklike(candidate):
        raise ValueError("Chat history directory must not be a link or junction")
    resolved = candidate.resolve(strict=True)
    if resolved.parent != trusted_parent or resolved.name != child_name:
        raise ValueError("Chat history directory escaped its trusted parent")
    _restrict_owner_only(resolved, 0o700)
    return resolved


def _chat_dir(study_path: str | None) -> Path:
    """Return the chat directory for a study, creating it if needed."""
    if study_path:
        study = Path(study_path).expanduser().resolve(strict=False)
        chat_root = _direct_private_child(study.parent, ".physiogazing-study-chat")
        return _direct_private_child(chat_root, os.path.normcase(study.name))
    else:
        # Fallback: user config directory
        config = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
        config_path = Path(config).expanduser()
        config_path.mkdir(parents=True, exist_ok=True)
        config_root = config_path.resolve()
        app_dir = _direct_private_child(config_root, APP_NAME)
        return _direct_private_child(app_dir, "chat_history")


def _validate_session_id(session_id: Any) -> str:
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError("Invalid chat session_id")
    return session_id


def _coerce_loaded_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Chat session field '{field_name}' must be a string")
    return value


def _load_message(raw: Any) -> ChatMessage:
    if not isinstance(raw, dict):
        raise ValueError("Chat session messages must be objects")
    role = raw.get("role", "user")
    content = raw.get("content", "")
    timestamp = raw.get("timestamp", "")
    role = _coerce_loaded_str(role, "role")
    content = _coerce_loaded_str(content, "content")
    if role not in _ALLOWED_ROLES:
        raise ValueError("Unsupported chat message role")
    if len(content) > _MAX_MESSAGE_CHARS:
        raise ValueError("Chat message exceeds the safe size limit")
    return ChatMessage(
        role=role,
        content=content,
        timestamp=_coerce_loaded_str(timestamp, "timestamp"),
    )


def save_chat_session(
    session: ChatSession,
    study_path: str | None = None,
) -> Path:
    """Save a chat session to disk. Returns the file path."""
    if not isinstance(session, ChatSession):
        raise ValueError("session must be a ChatSession")
    chat_dir = _chat_dir(study_path)
    session_id = _validate_session_id(session.session_id)
    filename = f"{session_id}.json"
    filepath = chat_dir / filename

    if len(session.messages) > _MAX_CHAT_MESSAGES:
        raise ValueError("Chat session has too many messages")
    serialized_messages = []
    for message in session.messages:
        if not isinstance(message, ChatMessage):
            raise ValueError("Chat session messages must be ChatMessage values")
        serialized_messages.append(asdict(message))
    # Apply the same role/type/size contract on write and read so the app
    # never creates a session it will later refuse to load.
    for raw_message in serialized_messages:
        _load_message(raw_message)

    metadata = {
        field_name: _coerce_loaded_str(getattr(session, field_name), field_name)
        for field_name in ("study_name", "created_at", "provider", "model")
    }
    for field_name, value in metadata.items():
        if len(value) > _MAX_METADATA_CHARS:
            raise ValueError(
                f"Chat session field '{field_name}' exceeds the size limit"
            )
    data = {
        "session_id": session_id,
        **metadata,
        "messages": serialized_messages,
    }
    encoded = json.dumps(data, indent=2, ensure_ascii=False)
    if len(encoded.encode("utf-8")) > _MAX_CHAT_FILE_BYTES:
        raise ValueError("Chat session exceeds the safe file-size limit")

    # Atomic write: write to temp file then rename to prevent corruption.
    fd, tmp_path = tempfile.mkstemp(
        dir=str(chat_dir), suffix=".tmp", prefix=".chat_",
    )
    try:
        _restrict_owner_only(tmp_path, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(encoded)
        os.replace(tmp_path, str(filepath))
        _restrict_owner_only(filepath, 0o600)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return filepath


def load_chat_session(filepath: Path) -> ChatSession | None:
    """Load a single chat session from a JSON file. Returns None on error."""
    if not filepath.exists():
        raise FileNotFoundError(filepath)
    try:
        if filepath.is_symlink():
            raise ValueError("Chat session symlinks are not loaded")
        if filepath.stat().st_size > _MAX_CHAT_FILE_BYTES:
            raise ValueError("Chat session exceeds the safe file-size limit")
        data = json.loads(filepath.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Chat session root must be an object")
        raw_messages = data.get("messages", [])
        if not isinstance(raw_messages, list):
            raise ValueError("Chat session messages must be a list")
        if len(raw_messages) > _MAX_CHAT_MESSAGES:
            raise ValueError("Chat session has too many messages")
        messages = [_load_message(raw) for raw in raw_messages]
        session_id = data.get("session_id", filepath.stem)
        if session_id == "":
            session_id = filepath.stem
        session_id = _validate_session_id(session_id)
        return ChatSession(
            session_id=session_id,
            study_name=_coerce_loaded_str(
                data.get("study_name", ""), "study_name",
            ),
            created_at=_coerce_loaded_str(
                data.get("created_at", ""), "created_at",
            ),
            provider=_coerce_loaded_str(data.get("provider", ""), "provider"),
            model=_coerce_loaded_str(data.get("model", ""), "model"),
            messages=messages,
        )
    except (
        json.JSONDecodeError,
        OSError,
        UnicodeDecodeError,
        ValueError,
    ) as exc:
        logger.warning(
            "Could not load one chat session (%s)",
            type(exc).__name__,
        )
        message = str(exc)
        diag.event("ai.chat_history.load_error", {
            "error_class": type(exc).__name__,
            "error_length": len(message),
        }, level="warn")
        return None


def load_chat_sessions(study_path: str | None = None) -> list[ChatSession]:
    """Load all chat sessions for a study, sorted newest first."""
    chat_dir = _chat_dir(study_path)
    if not chat_dir.exists():
        return []

    def _sort_key(path: Path) -> tuple[int, str]:
        try:
            stat = path.stat()
            return (stat.st_mtime_ns, path.name)
        except OSError:
            logger.warning("Could not stat chat session %s", path)
            return (0, path.name)

    sessions: list[ChatSession] = []
    for f in sorted(chat_dir.glob("chat_*.json"), key=_sort_key, reverse=True):
        session = load_chat_session(f)
        if session is not None:
            sessions.append(session)
    return sessions


def load_latest_session(study_path: str | None = None) -> ChatSession | None:
    """Load the most recent chat session, or None."""
    sessions = load_chat_sessions(study_path)
    return sessions[0] if sessions else None


def delete_chat_session(
    session_id: str,
    study_path: str | None = None,
) -> bool:
    """Delete a chat session file. Returns True if deleted."""
    chat_dir = _chat_dir(study_path)
    filepath = chat_dir / f"{_validate_session_id(session_id)}.json"
    try:
        filepath.unlink()
        return True
    except FileNotFoundError:
        return False


def clear_chat_sessions(study_path: str | None = None) -> dict[str, Any]:
    """Delete saved AI chat session files for a study or fallback profile.

    Only files matching ``chat_*.json`` in Physiogazing's chat-history directory
    are removed. Temporary files, study files, exports, reports, settings, and
    provider credentials are not touched.
    """
    chat_dir = _chat_dir(study_path)
    deleted: list[str] = []
    errors: list[dict[str, str]] = []
    for path in sorted(chat_dir.glob("chat_*.json")):
        if not path.is_file():
            continue
        try:
            path.unlink()
            deleted.append(path.name)
        except OSError as exc:
            errors.append({"path": path.name, "error": str(exc)})
    return {
        "chat_dir": str(chat_dir),
        "deleted": deleted,
        "errors": errors,
        "study_path": study_path or "",
    }
