"""
AI Chat Service — provider-agnostic wrapper for LLM chat APIs.

No Qt imports.  Designed to be called from a background thread.
Supports Anthropic (Claude) and OpenAI via their official SDKs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator

from nova_services.app_metadata import profile_directory

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)
_GENERIC_SECRET_RE = re.compile(
    r"\b(?:"
    r"sk-ant-[A-Za-z0-9_-]{6,}"     # Anthropic keys
    r"|sk-[A-Za-z0-9_-]{20,}"        # OpenAI keys (longer to avoid false positives)
    r"|sk-proj-[A-Za-z0-9_-]{6,}"    # OpenAI project keys
    r"|org-[A-Za-z0-9]{6,}"          # OpenAI org IDs
    r"|xai-[A-Za-z0-9_-]{6,}"        # xAI keys
    r"|key-[A-Za-z0-9_-]{20,}"       # Generic API keys
    r")\b"
)
_UNTRUSTED_STUDY_DATA_RE = re.compile(
    r"<UNTRUSTED_STUDY_DATA>\s*(.*?)\s*</UNTRUSTED_STUDY_DATA>",
    flags=re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_PROVIDER_MESSAGES = 2_000
_MAX_PROVIDER_TOOLS = 256
_MAX_PROVIDER_TEXT_CHARS = 1_000_000
_KNOWN_STOP_REASONS = {
    "end_turn",
    "max_tokens",
    "stop_sequence",
    "tool_use",
    "pause_turn",
    "model_context_window_exceeded",
    "stop",
    "length",
    "tool_calls",
    "function_call",
    "unknown",
}
_MAX_PROVIDER_TOOL_INPUT_NODES = 100_000
_MAX_PROVIDER_TOOL_INPUT_DEPTH = 64
_INSTALLATION_ID_PATH = profile_directory() / "installation_id"
_SAFETY_IDENTIFIER_LOCK = threading.Lock()
_SAFETY_IDENTIFIER_CACHE = ""


def _openai_safety_identifier() -> str:
    """Return a stable pseudonymous installation identifier, or ``""``.

    The persisted seed is a random UUID and is never derived from a username,
    machine name, study, API key, or user content.  OpenAI receives only a
    domain-separated one-way digest.  Failure is non-fatal and simply omits
    the optional request field.
    """
    global _SAFETY_IDENTIFIER_CACHE
    if _SAFETY_IDENTIFIER_CACHE:
        return _SAFETY_IDENTIFIER_CACHE
    with _SAFETY_IDENTIFIER_LOCK:
        if _SAFETY_IDENTIFIER_CACHE:
            return _SAFETY_IDENTIFIER_CACHE
        try:
            path = _INSTALLATION_ID_PATH
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(path.parent, 0o700)
            except OSError:
                pass
            is_junction = getattr(path, "is_junction", None)
            if path.is_symlink() or (callable(is_junction) and is_junction()):
                raise OSError("installation ID path must not be a link")

            seed = ""
            if path.exists():
                try:
                    seed = str(uuid.UUID(
                        path.read_text(encoding="ascii").strip()
                    ))
                except (UnicodeError, ValueError):
                    # Recover only the app-owned regular file. Never follow a
                    # link or derive replacement material from its contents.
                    replacement = str(uuid.uuid4())
                    tmp_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="w",
                            encoding="ascii",
                            dir=path.parent,
                            prefix=f".{path.name}.",
                            suffix=".tmp",
                            delete=False,
                        ) as tmp:
                            tmp_path = Path(tmp.name)
                            os.chmod(tmp_path, 0o600)
                            tmp.write(replacement + "\n")
                            tmp.flush()
                            os.fsync(tmp.fileno())
                        os.replace(tmp_path, path)
                    finally:
                        if tmp_path is not None and tmp_path.exists():
                            tmp_path.unlink(missing_ok=True)
            else:
                candidate_seed = str(uuid.uuid4())
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="ascii",
                        dir=path.parent,
                        prefix=f".{path.name}.",
                        suffix=".tmp",
                        delete=False,
                    ) as tmp:
                        tmp_path = Path(tmp.name)
                        os.chmod(tmp_path, 0o600)
                        tmp.write(candidate_seed + "\n")
                        tmp.flush()
                        os.fsync(tmp.fileno())
                    try:
                        # Atomic create-if-absent prevents two processes from
                        # installing different first-run seeds.
                        os.link(tmp_path, path)
                    except FileExistsError:
                        pass
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
            # Always read back the winning on-disk value before caching.
            seed = str(uuid.UUID(path.read_text(encoding="ascii").strip()))
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            _SAFETY_IDENTIFIER_CACHE = hashlib.sha256(
                f"physiogazing-openai-safety-v1:{seed}".encode("ascii")
            ).hexdigest()
            return _SAFETY_IDENTIFIER_CACHE
        except Exception as exc:
            diag.event("ai.chat.safety_identifier_unavailable", {
                "error_class": type(exc).__name__,
            }, level="info")
            return ""


class AIChatError(Exception):
    """Raised when an API call fails."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


def _validate_provider_payload(
    messages: Any,
    tools: Any = None,
) -> None:
    if not isinstance(messages, list):
        raise AIChatError("messages must be a list")
    if len(messages) > _MAX_PROVIDER_MESSAGES:
        raise AIChatError("messages exceeds the safe item limit")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise AIChatError(f"messages[{index}] must be an object")
        unknown = set(message) - {
            "role", "content", "name", "tool_call_id", "tool_calls",
        }
        if unknown:
            raise AIChatError(
                f"messages[{index}] contains an unknown field"
            )
        role = message.get("role")
        if role not in {"user", "assistant", "system", "developer", "tool"}:
            raise AIChatError(f"messages[{index}].role is invalid")
        content = message.get("content", "")
        if not isinstance(content, (str, list)):
            raise AIChatError(
                f"messages[{index}].content must be text or blocks"
            )
        try:
            encoded = json.dumps(
                content,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (RecursionError, TypeError, ValueError, OverflowError) as exc:
            raise AIChatError("message content is not serializable") from exc
        if len(encoded) > _MAX_PROVIDER_TEXT_CHARS:
            raise AIChatError("message content exceeds the safe size limit")
    if tools is None:
        return
    if not isinstance(tools, list):
        raise AIChatError("tools must be a list")
    if len(tools) > _MAX_PROVIDER_TOOLS:
        raise AIChatError("tools exceeds the safe item limit")
    names: set[str] = set()
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise AIChatError(f"tools[{index}] must be an object")
        name = tool.get("name")
        if not isinstance(name, str) or _TOOL_NAME_RE.fullmatch(name) is None:
            raise AIChatError(f"tools[{index}].name is invalid")
        if name in names:
            raise AIChatError("tool names must be unique")
        names.add(name)
        description = tool.get("description", "")
        schema = tool.get("input_schema", {})
        if not isinstance(description, str) or len(description) > 32_000:
            raise AIChatError(f"tools[{index}].description is invalid")
        if not isinstance(schema, dict):
            raise AIChatError(f"tools[{index}].input_schema must be an object")
        try:
            schema_text = json.dumps(schema, separators=(",", ":"))
        except (RecursionError, TypeError, ValueError, OverflowError) as exc:
            raise AIChatError("tool schema is not serializable") from exc
        if len(schema_text) > 256_000:
            raise AIChatError("tool schema exceeds the safe size limit")


_PROVIDER_REFUSAL_MESSAGE = (
    "The AI provider declined this request under its safety policy. "
    "Review the request or choose another supported model."
)
_MALFORMED_PROVIDER_TOOL_INPUT_MESSAGE = (
    "The AI provider returned malformed tool input; no tool was executed."
)
_MALFORMED_PROVIDER_CONTENT_MESSAGE = (
    "The AI provider returned malformed assistant content."
)


def _has_explicit_refusal(value: Any) -> bool:
    """Accept documented string refusals, not truthy dynamic mock objects."""
    return isinstance(value, str) and bool(value.strip())


def _provider_refusal_error(*, provider: str, model: str) -> AIChatError:
    """Return a non-retryable refusal without retaining provider details."""
    diag.event(
        "ai.chat.refusal",
        {
            "provider": provider,
            "model_sha256_12": hashlib.sha256(
                model.encode("utf-8", "replace")
            ).hexdigest()[:12],
            "reason_code": "provider_safety_refusal",
            "retryable": False,
        },
        level="warn",
    )
    return AIChatError(_PROVIDER_REFUSAL_MESSAGE, retryable=False)


def _validated_anthropic_tool_input(value: Any) -> dict[str, Any]:
    """Return a bounded JSON object or reject the provider response.

    Anthropic tool-use input is documented as a JSON object.  In particular,
    an empty object is a valid input for a no-argument tool, while a non-object
    must never be silently converted to one because doing so could authorize a
    tool call the model did not actually encode.
    """
    valid = isinstance(value, dict)
    node_count = 0
    pending: list[tuple[Any, int]] = [(value, 0)] if valid else []
    while pending and valid:
        item, depth = pending.pop()
        node_count += 1
        if (
            node_count > _MAX_PROVIDER_TOOL_INPUT_NODES
            or depth > _MAX_PROVIDER_TOOL_INPUT_DEPTH
        ):
            valid = False
        elif isinstance(item, dict):
            if not all(isinstance(key, str) for key in item):
                valid = False
            else:
                pending.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            pending.extend((child, depth + 1) for child in item)
        elif item is None or isinstance(item, (str, bool, int)):
            continue
        elif isinstance(item, float):
            valid = math.isfinite(item)
        else:
            valid = False

    encoded = ""
    if valid:
        try:
            encoded = json.dumps(
                value,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (RecursionError, TypeError, ValueError, OverflowError):
            valid = False
    if not valid or len(encoded) > _MAX_PROVIDER_TEXT_CHARS:
        raise AIChatError(
            _MALFORMED_PROVIDER_TOOL_INPUT_MESSAGE,
            retryable=False,
        )
    return value


def _validated_openai_tool_input(value: Any) -> dict[str, Any]:
    """Parse OpenAI function arguments as an explicit JSON object."""
    valid = isinstance(value, str) and len(value) <= _MAX_PROVIDER_TEXT_CHARS
    parsed: Any = None
    if valid:
        try:
            parsed = json.loads(value)
        except (RecursionError, TypeError, ValueError, OverflowError):
            valid = False
    if not valid or not isinstance(parsed, dict):
        raise AIChatError(
            _MALFORMED_PROVIDER_TOOL_INPUT_MESSAGE,
            retryable=False,
        )
    return _validated_anthropic_tool_input(parsed)


def _validated_provider_assistant_text(value: Any) -> str:
    """Return optional assistant text without coercing provider values."""
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > _MAX_PROVIDER_TEXT_CHARS:
        raise AIChatError(
            _MALFORMED_PROVIDER_CONTENT_MESSAGE,
            retryable=False,
        )
    return value


# ── Provider detection ───────────────────────────────────────────────

def available_providers() -> list[str]:
    """Return list of providers whose SDKs are installed."""
    providers: list[str] = []
    try:
        import anthropic  # noqa: F401
        providers.append("anthropic")
    except ImportError:
        pass
    try:
        import openai  # noqa: F401
        providers.append("openai")
    except ImportError:
        pass
    return providers


_ANTHROPIC_MODELS = [
    "claude-fable-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5",
    "claude-opus-4-8",
    "claude-sonnet-5",
    "claude-haiku-4-5",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
]

_OPENAI_MODELS = [
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "chat-latest",
    "gpt-4.1",
    "gpt-4.1-mini",
    "o3",
    "o4-mini",
]

_DEFAULT_MODELS = {
    "anthropic": "claude-sonnet-5",
    "openai": "gpt-5.6-sol",
}

# Context window sizes (input tokens) for known models
_MODEL_CONTEXT_LIMITS: dict[str, int] = {
    "claude-fable-5-2": 1_000_000,
    "claude-opus-5-5": 1_000_000,
    "claude-sonnet-5-5": 1_000_000,
    "claude-haiku-5-5": 1_000_000,
    "claude-fable-5": 1_000_000,
    "claude-opus-4-8": 1_000_000,
    "claude-sonnet-5": 1_000_000,
    "claude-haiku-4-5": 200_000,
    "claude-opus-4-6": 1_000_000,
    "claude-sonnet-4-6": 1_000_000,
    "gpt-5.5": 1_050_000,
    "gpt-5.4": 1_050_000,
    "gpt-5.4-mini": 400_000,
    "gpt-5.4-nano": 400_000,
    "chat-latest": 400_000,
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "o3": 200_000,
    "o4-mini": 200_000,
}

_DEFAULT_CONTEXT_LIMIT = 128_000

# Max output tokens per model (to avoid API errors)
_MODEL_MAX_OUTPUT: dict[str, int] = {
    "claude-fable-5-2": 128_000,
    "claude-opus-5-5": 128_000,
    "claude-sonnet-5-5": 128_000,
    "claude-haiku-5-5": 128_000,
    "claude-fable-5": 128_000,
    "claude-opus-4-8": 128_000,
    "claude-sonnet-5": 128_000,
    "claude-haiku-4-5": 64_000,
    "claude-opus-4-6": 128_000,
    "claude-sonnet-4-6": 64_000,
    "gpt-5.5": 128_000,
    "gpt-5.4": 128_000,
    "gpt-5.4-mini": 128_000,
    "gpt-5.4-nano": 128_000,
    "chat-latest": 128_000,
    "gpt-4.1": 32_768,
    "gpt-4.1-mini": 32_768,
    "o3": 100_000,
    "o4-mini": 100_000,
}
_DEFAULT_MAX_OUTPUT = 4_096

_ANTHROPIC_ALWAYS_THINKING_MODELS = {
    "claude-fable-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-opus-5-5",
}
_ANTHROPIC_DEFAULT_THINKING_MODELS = {"claude-sonnet-5", "claude-haiku-5-5"}
_ANTHROPIC_ADAPTIVE_THINKING_MODELS = {
    *_ANTHROPIC_ALWAYS_THINKING_MODELS,
    *_ANTHROPIC_DEFAULT_THINKING_MODELS,
    "claude-opus-4-8",
    "claude-sonnet-5-5",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
}
_ANTHROPIC_THINKING_MODELS = {
    *_ANTHROPIC_ADAPTIVE_THINKING_MODELS,
    "claude-haiku-4-5",
}

# OpenAI models that support reasoning_effort
_OPENAI_REASONING_MODELS = {
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "o3",
    "o4-mini",
}
# OpenAI o-series models requiring max_completion_tokens and developer role
_OPENAI_O_SERIES_MODELS = {"o1", "o1-mini", "o1-preview", "o3", "o3-mini", "o4-mini"}


def looks_like_openai_api_key(value: str) -> bool:
    """Return True for platform OpenAI API keys, not OAuth/JWT tokens."""
    text = str(value or "").strip()
    return (
        text.startswith(("sk-", "sk-proj-"))
        and not text.startswith("sk-ant-")
    )


def looks_like_anthropic_api_key(value: str) -> bool:
    """Return True for documented Anthropic API keys."""
    return str(value or "").strip().startswith("sk-ant-")


def available_models(provider: str) -> list[str]:
    """Return list of known models for a provider."""
    if provider == "anthropic":
        return list(_ANTHROPIC_MODELS)
    if provider == "openai":
        return list(_OPENAI_MODELS)
    return []


def _openai_model_sort_key(model_id: str) -> tuple[int, str]:
    priority = {model: idx for idx, model in enumerate(_OPENAI_MODELS)}
    return priority.get(model_id, len(priority)), model_id


def _is_openai_chat_model_id(model_id: str) -> bool:
    model_id = str(model_id or "").strip()
    if not model_id:
        return False
    if re.search(r"-\d{4}-\d{2}-\d{2}$", model_id):
        return False
    excluded_fragments = (
        "audio",
        "codex",
        "computer-use",
        "dall-e",
        "embedding",
        "image",
        "moderation",
        "realtime",
        "search",
        "tts",
        "transcribe",
        "translation",
        "whisper",
    )
    if any(fragment in model_id for fragment in excluded_fragments):
        return False
    if model_id.endswith("-pro"):
        return False
    return (
        model_id == "chat-latest"
        or model_id.startswith("gpt-")
        or re.match(r"^o\d(?:-[a-z0-9]+)*$", model_id) is not None
    )


def _log_model_discovery_failure(provider: str, exc: Exception) -> None:
    message = str(exc)
    diag.event("ai.chat.model_discovery_failed", {
        "provider": provider,
        "error_class": type(exc).__name__,
        "message_length": len(message),
        "message_sha256_12": hashlib.sha256(message.encode("utf-8", "replace")).hexdigest()[:12],
    }, level="warn")
    logger.warning("%s model discovery failed (%s).", provider, type(exc).__name__)


def fetch_anthropic_models(api_key: str, *, timeout_sec: float = 8.0) -> list[str]:
    """Fetch Claude model IDs in the release order returned by Anthropic."""
    api_key = str(api_key or "").strip()
    if not looks_like_anthropic_api_key(api_key):
        return []
    try:
        from anthropic import Anthropic, omit
    except ImportError:
        logger.debug("Anthropic package is not installed; cannot fetch models")
        return []

    try:
        # A local ANTHROPIC_AUTH_TOKEN must not accompany the selected API key.
        with Anthropic(
            api_key=api_key,
            base_url="https://api.anthropic.com",
            default_headers={"Authorization": omit},
            timeout=timeout_sec,
            max_retries=0,
        ) as client:
            return list(dict.fromkeys(
                model.id for model in client.models.list(limit=100)
                if re.fullmatch(r"claude-[a-z0-9.-]+", model.id)
            ))
    except Exception as exc:
        _log_model_discovery_failure("Anthropic", exc)
        return []


def fetch_openai_models(api_key: str, *, timeout_sec: float = 8.0) -> list[str]:
    """Fetch chat-capable OpenAI models without exposing SDK failures.

    Model discovery is optional UI enrichment.  It therefore fails closed to
    an empty list and records only non-reversible failure metadata.  Retries
    are owned by Physiogazing's request boundary, not the SDK.
    """
    api_key = str(api_key or "").strip()
    if not api_key:
        return []
    try:
        from openai import OpenAI
    except ImportError:
        logger.debug("OpenAI package is not installed; cannot fetch models")
        return []

    try:
        client = OpenAI(
            api_key=api_key,
            base_url="https://api.openai.com/v1",
            timeout=timeout_sec,
            max_retries=0,
        )
        response = client.models.list()
    except Exception as exc:
        _log_model_discovery_failure("OpenAI", exc)
        return []
    ids: list[str] = []
    for model in getattr(response, "data", []) or []:
        model_id = getattr(model, "id", None)
        if model_id is None and isinstance(model, dict):
            model_id = model.get("id")
        model_id = str(model_id or "").strip()
        if _is_openai_chat_model_id(model_id):
            ids.append(model_id)
    return sorted(set(ids), key=_openai_model_sort_key)


def model_context_limit(model: str) -> int:
    """Return the context window size for a model in tokens."""
    if model.startswith("gpt-5"):
        return 400_000 if model.endswith(("-mini", "-nano")) else 1_050_000
    return _MODEL_CONTEXT_LIMITS.get(model, _DEFAULT_CONTEXT_LIMIT)


def default_model(provider: str) -> str:
    """Return the recommended default model for a provider."""
    return _DEFAULT_MODELS.get(provider, "")


def supports_thinking(provider: str, model: str) -> bool:
    """Return whether a model supports extended thinking."""
    if provider == "anthropic":
        return model in _ANTHROPIC_THINKING_MODELS
    if provider == "openai":
        return model.startswith("gpt-5") or model in _OPENAI_REASONING_MODELS
    return False


def requires_thinking(provider: str, model: str) -> bool:
    """Return whether the model always uses thinking."""
    return provider == "anthropic" and model in _ANTHROPIC_ALWAYS_THINKING_MODELS


def supports_effort(provider: str, model: str) -> bool:
    """Return whether a model supports the effort parameter."""
    return bool(supported_effort_levels(provider, model))


def supported_effort_levels(provider: str, model: str) -> list[str]:
    """Return effort values safe to send for a specific provider/model."""
    if provider == "anthropic":
        if model in {
            *_ANTHROPIC_ALWAYS_THINKING_MODELS,
            "claude-opus-4-8",
            "claude-sonnet-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        }:
            return ["low", "medium", "high", "xhigh", "max"]
        if model in {"claude-opus-4-6", "claude-sonnet-4-6"}:
            return ["low", "medium", "high", "max"]
        return []
    if provider == "openai":
        if model.startswith("gpt-5"):
            return ["low", "medium", "high", "xhigh", "max"]
        if model in _OPENAI_REASONING_MODELS:
            return ["low", "medium", "high"]
    return []


EFFORT_LEVELS = ["low", "medium", "high", "xhigh", "max"]


def sanitize_error_text(
    text: str,
    *,
    secrets: list[str] | None = None,
) -> str:
    """Redact API keys or similar secrets from surfaced error text."""
    safe = str(text)
    for secret in secrets or []:
        if isinstance(secret, str) and secret:
            safe = safe.replace(secret, "[redacted]")
    return _GENERIC_SECRET_RE.sub("[redacted]", safe)


def _normalized_stop_reason(value: Any) -> tuple[str, dict[str, Any] | None]:
    """Allowlist provider stop reasons before diagnostics or runtime use."""
    if value is None or value == "":
        return "end_turn", None
    text = str(value)
    if text in _KNOWN_STOP_REASONS:
        return text, None
    encoded = text.encode("utf-8", "replace")
    return "unknown", {
        "length": len(text),
        "sha256_12": hashlib.sha256(encoded).hexdigest()[:12],
    }


def sanitize_messages_for_persistent_log(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Omit raw provider-inspection blocks from persistent prompt reports."""
    sanitized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        copied = dict(message)
        content = copied.get("content")
        if isinstance(content, str):
            def _replacement(match: re.Match[str]) -> str:
                raw = match.group(1)
                encoded = raw.encode("utf-8", "replace")
                return (
                    "<UNTRUSTED_STUDY_DATA_OMITTED "
                    f"length={len(raw)} "
                    f"sha256={hashlib.sha256(encoded).hexdigest()[:12]}>"
                )

            copied["content"] = _UNTRUSTED_STUDY_DATA_RE.sub(
                _replacement,
                content,
            )
        sanitized.append(copied)
    return sanitized


# ── Service ──────────────────────────────────────────────────────────

class AIChatService:
    """Provider-agnostic wrapper for LLM chat APIs."""

    def __init__(
        self,
        provider: str,
        api_key: str = "",
        model: str = "",
        system_message: str = "",
        max_tokens: int = 4096,
        timeout_sec: float = 120.0,
        thinking: str = "off",
        effort: str = "",
        auth_token: str = "",
    ) -> None:
        if not isinstance(provider, str) or provider not in {
            "openai", "anthropic",
        }:
            raise AIChatError("provider must be 'openai' or 'anthropic'")
        if not isinstance(api_key, str) or not isinstance(auth_token, str):
            raise AIChatError("provider credentials must be strings")
        if not isinstance(model, str):
            raise AIChatError("model must be a string")
        if not isinstance(system_message, str):
            raise AIChatError("system_message must be a string")
        if len(system_message) > _MAX_PROVIDER_TEXT_CHARS:
            raise AIChatError("system_message exceeds the safe size limit")
        if not isinstance(thinking, str):
            raise AIChatError("thinking must be a string")
        if not isinstance(effort, str):
            raise AIChatError("effort must be a string")
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
        ):
            raise AIChatError("max_tokens must be a positive integer")
        try:
            normalized_timeout = float(timeout_sec)
        except (OverflowError, TypeError, ValueError):
            normalized_timeout = 0.0
        if (
            not isinstance(timeout_sec, (int, float))
            or isinstance(timeout_sec, bool)
            or not math.isfinite(normalized_timeout)
            or not (0 < normalized_timeout <= 3600)
        ):
            raise AIChatError(
                "timeout_sec must be a positive finite number no greater "
                "than 3600"
            )
        if not api_key and not auth_token:
            raise AIChatError("A provider API key (api_key) is required")

        if provider == "openai":
            if auth_token or not looks_like_openai_api_key(api_key):
                raise AIChatError(
                    "OpenAI Chat Completions requires an OpenAI Platform API "
                    "key. Codex OAuth/access tokens are supported only by the "
                    "separate codex-cli planner.",
                    retryable=False,
                )
        elif provider == "anthropic":
            if auth_token or not looks_like_anthropic_api_key(api_key):
                raise AIChatError(
                    "Anthropic Messages requires an Anthropic API key. Claude "
                    "Code/consumer OAuth tokens are not supported API "
                    "credentials.",
                    retryable=False,
                )

        resolved_model = model or default_model(provider)
        if len(resolved_model) > 256:
            raise AIChatError("model exceeds the safe size limit")
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", resolved_model) is None:
            raise AIChatError("model contains unsupported characters")
        if provider == "anthropic" and not resolved_model.startswith("claude-"):
            raise AIChatError("Anthropic model names must start with 'claude-'")
        if provider == "openai" and resolved_model.startswith("claude-"):
            raise AIChatError("An Anthropic model cannot be used with OpenAI")
        if provider == "openai" and "codex" in resolved_model.lower():
            raise AIChatError(
                "Codex models use the separate codex-cli planner and cannot "
                "be sent to OpenAI Chat Completions"
            )
        normalized_thinking = thinking.strip().lower()
        allowed_thinking = (
            {"off", "enabled", "adaptive"}
            if provider == "anthropic" else {"off", "enabled"}
        )
        if normalized_thinking not in allowed_thinking:
            raise AIChatError("thinking has an unsupported value")
        normalized_effort = effort.strip().lower()
        if normalized_effort and normalized_effort not in EFFORT_LEVELS:
            raise AIChatError("effort has an unsupported value")
        if normalized_effort not in supported_effort_levels(
            provider, resolved_model
        ):
            # Persisted settings can outlive a model switch. Known-but-
            # unsupported levels are normalized away rather than sent.
            normalized_effort = ""

        self._provider = provider
        self._api_key = api_key
        self._auth_token = ""
        self._model = resolved_model
        self._system_message = system_message
        # Clamp max_tokens to the model's output limit
        model_limit = _MODEL_MAX_OUTPUT.get(self._model, _DEFAULT_MAX_OUTPUT)
        if provider == "openai" and self._model.startswith("gpt-5"):
            model_limit = 128_000
        self._max_tokens = min(max_tokens, model_limit)
        self._timeout_sec = normalized_timeout
        self._thinking = normalized_thinking
        self._effort = normalized_effort
        self._active_stream_lock = threading.Lock()
        self._active_stream: Any = None
        if (
            provider == "anthropic"
            and self._model in _ANTHROPIC_THINKING_MODELS
            and self._model not in _ANTHROPIC_ADAPTIVE_THINKING_MODELS
            and self._thinking != "off"
            and self._max_tokens <= 1024
        ):
            raise AIChatError(
                "Manual extended thinking requires max_tokens >= 1025 so "
                "budget_tokens can be at least 1024 and remain below the "
                "output limit."
            )
        self._client: Any = None

        self._init_client()

    def cancel_active_request(self) -> bool:
        """Best-effort cancellation of the currently active SDK stream."""
        with self._active_stream_lock:
            stream = self._active_stream
        if stream is None:
            return False
        close = getattr(stream, "close", None)
        if not callable(close):
            return False
        try:
            close()
            return True
        except Exception as exc:
            diag.event("ai.chat.stream_cancel_failed", {
                "error_class": type(exc).__name__,
            }, level="info")
            return False

    def _register_active_stream(self, stream: Any) -> None:
        with self._active_stream_lock:
            self._active_stream = stream

    def _unregister_active_stream(self, stream: Any) -> None:
        with self._active_stream_lock:
            if self._active_stream is stream:
                self._active_stream = None

    def _init_client(self) -> None:
        if self._provider == "anthropic":
            try:
                from anthropic import Anthropic, omit
            except ImportError:
                raise AIChatError(
                    "The 'anthropic' package is not installed. "
                    "Install it with: pip install anthropic"
                )
            try:
                kwargs: dict[str, Any] = {
                    "timeout": self._timeout_sec,
                    "max_retries": 0,
                    "base_url": "https://api.anthropic.com",
                    "default_headers": {"Authorization": omit},
                }
                kwargs["api_key"] = self._api_key
                self._client = Anthropic(**kwargs)
            except Exception as exc:
                raise self._wrap_exception(exc) from exc
        elif self._provider == "openai":
            try:
                from openai import OpenAI
            except ImportError:
                raise AIChatError(
                    "The 'openai' package is not installed. "
                    "Install it with: pip install openai"
                )
            try:
                self._client = OpenAI(
                    api_key=self._api_key,
                    base_url="https://api.openai.com/v1",
                    timeout=self._timeout_sec,
                    max_retries=0,
                )
            except Exception as exc:
                raise self._wrap_exception(exc) from exc
        else:
            raise AIChatError(f"Unknown provider: {self._provider}")

    def _anthropic_thinking_kwargs(self) -> dict[str, Any]:
        """Build thinking and effort kwargs for Anthropic API calls."""
        kwargs: dict[str, Any] = {}
        model = self._model
        effort = self._effort
        if requires_thinking("anthropic", model):
            pass
        elif self._thinking == "off" and model in {"claude-sonnet-5-5", "claude-haiku-5-5"}:
            # These models reject xhigh and max when using their lowest thinking setting.
            thinking_type = "between_tools" if model == "claude-sonnet-5-5" else "disabled"
            kwargs["thinking"] = {"type": thinking_type}
            if effort in {"xhigh", "max"}:
                effort = "high"
        elif model in _ANTHROPIC_DEFAULT_THINKING_MODELS:
            # Sonnet 5 defaults to adaptive thinking; opting out requires an
            # explicit disabled value.
            kwargs["thinking"] = {
                "type": "disabled" if self._thinking == "off" else "adaptive"
            }
        elif self._thinking != "off" and model in _ANTHROPIC_THINKING_MODELS:
            if model in _ANTHROPIC_ADAPTIVE_THINKING_MODELS:
                kwargs["thinking"] = {"type": "adaptive"}
            else:
                # Older thinking models need budget_tokens
                budget = max(1024, self._max_tokens // 2)
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        if effort in supported_effort_levels("anthropic", model):
            kwargs["output_config"] = {"effort": effort}
        return kwargs

    def _openai_reasoning_kwargs(self, *, has_tools: bool = False) -> dict[str, Any]:
        """Build reasoning kwargs for OpenAI reasoning models.

        Parameters
        ----------
        has_tools : bool
            Retained for call-site clarity. Tool turns support the same
            documented GPT-5.6 effort levels as ordinary chat turns.
        """
        kwargs: dict[str, Any] = {}
        is_gpt_56 = self._model.startswith("gpt-5.6-")
        if self._thinking == "off" and self._model.startswith("gpt-5"):
            # GPT-5.6 documents ``none``. Older GPT-5 transports omit a stale
            # saved effort rather than accidentally re-enabling reasoning with
            # an effort value that may not support ``none``.
            return {"reasoning_effort": "none"} if is_gpt_56 else {}
        if (
            (self._model.startswith("gpt-5") or self._model in _OPENAI_REASONING_MODELS)
            and self._effort in supported_effort_levels("openai", self._model)
        ):
            effort = self._effort
            if effort == "max" and not is_gpt_56:
                effort = "xhigh"
            kwargs["reasoning_effort"] = effort
        return kwargs

    def _is_openai_o_series(self) -> bool:
        """Return True if the current model is an OpenAI o-series reasoning model."""
        return self._model in _OPENAI_O_SERIES_MODELS

    def _openai_system_role(self) -> str:
        """Return the correct system message role for the current OpenAI model."""
        return "developer" if self._is_openai_o_series() else "system"

    def _openai_max_tokens_kwargs(self) -> dict[str, Any]:
        """Return the correct max tokens kwarg for the current OpenAI model.

        Newer OpenAI models (2025+) require ``max_completion_tokens``
        instead of ``max_tokens``.  Use it for all OpenAI models since
        it's the current API standard and is backward-compatible.
        """
        return {"max_completion_tokens": self._max_tokens}

    @property
    def system_message(self) -> str:
        return self._system_message

    @system_message.setter
    def system_message(self, value: str) -> None:
        if not isinstance(value, str):
            raise AIChatError("system_message must be a string")
        if len(value) > _MAX_PROVIDER_TEXT_CHARS:
            raise AIChatError("system_message exceeds the safe size limit")
        self._system_message = value

    def send_message(
        self, messages: list[dict[str, str]],
        *, tools: list[dict] | None = None,
    ) -> str:
        """Send conversation history, return assistant response text."""
        _validate_provider_payload(messages, tools)
        diag.event("ai.chat.message_sent", {
            "conversation_depth": len(messages),
            "model": self._model,
            "provider": self._provider,
            "tools_enabled": tools is not None,
        })
        t0 = time.perf_counter()
        try:
            def _do_send():
                if self._provider == "anthropic":
                    return self._send_anthropic(messages, tools=tools)
                elif self._provider == "openai":
                    return self._send_openai(messages, tools=tools)
                else:
                    raise AIChatError(f"Unknown provider: {self._provider}")
            text = self._call_with_retry(_do_send)
            wall_ms = (time.perf_counter() - t0) * 1000
            if not text:
                diag.event("ai.chat.empty_response", {
                    "model": self._model,
                    "conversation_depth": len(messages),
                }, level="warn")
            else:
                diag.event("ai.chat.response_received", {
                    "response_length": len(text),
                    "wall_ms": round(wall_ms, 1),
                    "model": self._model,
                })
            return text
        except AIChatError:
            raise
        except Exception as exc:
            raise self._wrap_exception(exc) from exc

    def send_message_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
    ) -> dict:
        """Send with tool definitions; return structured response.

        Returns a dict with:
        - ``"text"``: any text content from the response
        - ``"tool_calls"``: list of ``{"id", "name", "input"}`` dicts
        - ``"stop_reason"``: why the model stopped
        """
        _validate_provider_payload(messages, tools)
        t0 = time.perf_counter()
        try:
            def _do_send():
                if self._provider == "anthropic":
                    return self._send_anthropic_tools(messages, tools)
                elif self._provider == "openai":
                    return self._send_openai_tools(messages, tools)
                else:
                    raise AIChatError(f"Unknown provider: {self._provider}")
            result = self._call_with_retry(_do_send)
            wall_ms = (time.perf_counter() - t0) * 1000
            usage = result.get("usage", {})
            tool_names = [tc.get("name") for tc in result.get("tool_calls", [])]
            allowed_tool_names = {
                str(tool.get("name", ""))
                for tool in tools
                if isinstance(tool, dict)
            }
            safe_tool_names: list[str] = []
            unknown_tool_name_summaries: list[dict[str, Any]] = []
            for raw_name in tool_names:
                name = str(raw_name or "")
                if name in allowed_tool_names:
                    safe_tool_names.append(name)
                else:
                    safe_tool_names.append("unknown_tool")
                    unknown_tool_name_summaries.append({
                        "length": len(name),
                        "sha256_12": hashlib.sha256(
                            name.encode("utf-8", "replace")
                        ).hexdigest()[:12],
                    })
            stop_reason, computed_stop_reason_summary = _normalized_stop_reason(
                result.get("stop_reason")
            )
            unknown_stop_reason_summary = result.get(
                "unknown_stop_reason_summary"
            ) or computed_stop_reason_summary
            result["stop_reason"] = stop_reason
            diag.event("ai.chat.response_received", {
                "response_length": len(result.get("text", "")),
                "wall_ms": round(wall_ms, 1),
                "model": self._model,
                "stop_reason": stop_reason,
                "unknown_stop_reason_summary": unknown_stop_reason_summary,
                "tools_called": safe_tool_names,
                "unknown_tool_name_summaries": unknown_tool_name_summaries,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "empty_response": not result.get("text") and not tool_names,
            })
            if not result.get("text") and not tool_names:
                diag.event("ai.chat.empty_response", {
                    "model": self._model,
                    "conversation_depth": len(messages),
                }, level="warn")
            # Persistent LLM log for vibe-coding feedback
            try:
                from nova_services.report_writer import log_llm_interaction
                log_llm_interaction(
                    provider=self._provider, model=self._model,
                    system_message=self._system_message,
                    messages=sanitize_messages_for_persistent_log(messages),
                    tools=tools,
                    response_text=result.get("text", ""),
                    tool_calls=result.get("tool_calls"),
                    usage=usage, wall_ms=wall_ms,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to write LLM prompt report (%s)",
                    type(exc).__name__,
                )
                diag.event("ai.prompt_report_write_failed", {
                    "provider": self._provider,
                    "model_sha256_12": hashlib.sha256(
                        self._model.encode("utf-8", "replace")
                    ).hexdigest()[:12],
                    "error_length": len(str(exc)),
                    "error_class": type(exc).__name__,
                }, level="warn")
            return result
        except AIChatError:
            raise
        except Exception as exc:
            raise self._wrap_exception(exc) from exc

    def stream_message(
        self, messages: list[dict[str, str]],
    ) -> Iterator[str]:
        """Stream response text, retrying only before the first emitted chunk."""
        _validate_provider_payload(messages)
        if self._provider == "anthropic":
            stream_fn = self._stream_anthropic
        elif self._provider == "openai":
            stream_fn = self._stream_openai
        else:
            raise AIChatError(f"Unknown provider: {self._provider}")

        max_retries = 3
        for attempt in range(max_retries + 1):
            emitted = False
            try:
                for chunk in stream_fn(messages):
                    emitted = True
                    yield chunk
                return
            except Exception as raw_exc:
                exc = (
                    raw_exc
                    if isinstance(raw_exc, AIChatError)
                    else self._wrap_exception(raw_exc)
                )
                # Never replay a stream after the caller has observed output.
                if emitted or not exc.retryable or attempt >= max_retries:
                    if exc is raw_exc:
                        raise
                    raise exc from raw_exc
                wait = min(2 ** attempt, 16)
                logger.info(
                    "Retryable streaming API error before first chunk "
                    "(attempt %d/%d), waiting %.1fs: %s",
                    attempt + 1,
                    max_retries,
                    wait,
                    exc,
                )
                diag.event("ai.chat.retry", {
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "wait_sec": wait,
                    "streaming": True,
                    "error": str(exc)[:200],
                })
                time.sleep(wait)

    # ── Anthropic ────────────────────────────────────────────────

    def _send_anthropic(
        self, messages: list[dict[str, str]], *, tools: list[dict] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": self._system_message,
            "messages": messages,
        }
        kwargs.update(self._anthropic_thinking_kwargs())
        if tools:
            kwargs["tools"] = tools
        response = self._client.messages.create(**kwargs)
        if getattr(response, "stop_reason", None) == "refusal":
            raise _provider_refusal_error(
                provider=self._provider,
                model=self._model,
            )
        if not response.content:
            return ""
        # With thinking enabled, find the text block (skip thinking blocks)
        for block in response.content:
            if block.type == "text":
                return _validated_provider_assistant_text(
                    getattr(block, "text", None)
                )
        return ""

    def _send_anthropic_tools(
        self, messages: list[dict], tools: list[dict],
    ) -> dict:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": self._system_message,
            "messages": messages,
            "tools": tools,
        }
        kwargs.update(self._anthropic_thinking_kwargs())
        response = self._client.messages.create(**kwargs)
        if getattr(response, "stop_reason", None) == "refusal":
            raise _provider_refusal_error(
                provider=self._provider,
                model=self._model,
            )
        stop_reason, unknown_stop_reason_summary = _normalized_stop_reason(
            getattr(response, "stop_reason", None)
        )
        result: dict = {
            "text": "",
            "tool_calls": [],
            "stop_reason": stop_reason,
        }
        if unknown_stop_reason_summary is not None:
            result["unknown_stop_reason_summary"] = unknown_stop_reason_summary
        # Extract token usage when available
        if hasattr(response, "usage") and response.usage is not None:
            result["usage"] = {
                "input_tokens": getattr(response.usage, "input_tokens", 0),
                "output_tokens": getattr(response.usage, "output_tokens", 0),
            }
        if not response.content:
            return result
        for block in response.content:
            if block.type == "text":
                block_text = _validated_provider_assistant_text(
                    getattr(block, "text", None)
                )
                if len(result["text"]) + len(block_text) > _MAX_PROVIDER_TEXT_CHARS:
                    raise AIChatError(
                        _MALFORMED_PROVIDER_CONTENT_MESSAGE,
                        retryable=False,
                    )
                result["text"] += block_text
            elif block.type == "tool_use":
                tool_input = _validated_anthropic_tool_input(block.input)
                result["tool_calls"].append({
                    "id": block.id,
                    "name": block.name,
                    "input": tool_input,
                })
        return result

    def _stream_anthropic(
        self, messages: list[dict[str, str]],
    ) -> Iterator[str]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": self._system_message,
            "messages": messages,
        }
        kwargs.update(self._anthropic_thinking_kwargs())
        with self._client.messages.stream(**kwargs) as stream:
            self._register_active_stream(stream)
            total_chars = 0
            try:
                for text in stream.text_stream:
                    safe_text = _validated_provider_assistant_text(text)
                    total_chars += len(safe_text)
                    if total_chars > _MAX_PROVIDER_TEXT_CHARS:
                        raise AIChatError(
                            _MALFORMED_PROVIDER_CONTENT_MESSAGE,
                            retryable=False,
                        )
                    yield safe_text
                get_final_message = getattr(stream, "get_final_message", None)
                if callable(get_final_message):
                    final_message = get_final_message()
                    if getattr(final_message, "stop_reason", None) == "refusal":
                        raise _provider_refusal_error(
                            provider=self._provider,
                            model=self._model,
                        )
            finally:
                self._unregister_active_stream(stream)

    # ── OpenAI ───────────────────────────────────────────────────

    def _send_openai(
        self, messages: list[dict[str, str]], *, tools: list[dict] | None = None,
    ) -> str:
        api_messages = [
            {"role": self._openai_system_role(), "content": self._system_message},
            *messages,
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": api_messages,
        }
        safety_identifier = _openai_safety_identifier()
        if safety_identifier:
            kwargs["safety_identifier"] = safety_identifier
        kwargs.update(self._openai_max_tokens_kwargs())
        kwargs.update(self._openai_reasoning_kwargs(has_tools=bool(tools)))
        if tools:
            kwargs["tools"] = tools
        response = self._client.chat.completions.create(**kwargs)
        if not response.choices:
            return ""
        choice = response.choices[0]
        if (
            _has_explicit_refusal(getattr(choice.message, "refusal", None))
            or getattr(choice, "finish_reason", None) == "content_filter"
        ):
            raise _provider_refusal_error(
                provider=self._provider,
                model=self._model,
            )
        return _validated_provider_assistant_text(
            getattr(choice.message, "content", None)
        )

    def _send_openai_tools(
        self, messages: list[dict], tools: list[dict],
    ) -> dict:
        # Convert Anthropic-format tools to OpenAI function format
        openai_tools = []
        for tool in tools:
            openai_tools.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": tool.get("input_schema", {}),
                },
            })

        api_messages = [
            {"role": self._openai_system_role(), "content": self._system_message},
            *messages,
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": api_messages,
            "tools": openai_tools,
        }
        safety_identifier = _openai_safety_identifier()
        if safety_identifier:
            kwargs["safety_identifier"] = safety_identifier
        kwargs.update(self._openai_max_tokens_kwargs())
        kwargs.update(self._openai_reasoning_kwargs(has_tools=True))
        response = self._client.chat.completions.create(**kwargs)
        result: dict = {"text": "", "tool_calls": [], "stop_reason": "end_turn"}
        # Extract token usage when available
        if hasattr(response, "usage") and response.usage is not None:
            result["usage"] = {
                "input_tokens": getattr(response.usage, "prompt_tokens", 0),
                "output_tokens": getattr(response.usage, "completion_tokens", 0),
            }
        if not response.choices:
            return result
        choice = response.choices[0]
        if (
            _has_explicit_refusal(getattr(choice.message, "refusal", None))
            or getattr(choice, "finish_reason", None) == "content_filter"
        ):
            raise _provider_refusal_error(
                provider=self._provider,
                model=self._model,
            )
        stop_reason, unknown_stop_reason_summary = _normalized_stop_reason(
            getattr(choice, "finish_reason", None)
        )
        result["stop_reason"] = stop_reason
        if unknown_stop_reason_summary is not None:
            result["unknown_stop_reason_summary"] = unknown_stop_reason_summary
        result["text"] = _validated_provider_assistant_text(
            getattr(choice.message, "content", None)
        )
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                args = _validated_openai_tool_input(
                    getattr(tc.function, "arguments", None)
                )
                result["tool_calls"].append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": args,
                })
        return result

    def _stream_openai(
        self, messages: list[dict[str, str]],
    ) -> Iterator[str]:
        api_messages = [
            {"role": self._openai_system_role(), "content": self._system_message},
            *messages,
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": api_messages,
            "stream": True,
        }
        safety_identifier = _openai_safety_identifier()
        if safety_identifier:
            kwargs["safety_identifier"] = safety_identifier
        kwargs.update(self._openai_max_tokens_kwargs())
        kwargs.update(self._openai_reasoning_kwargs())
        stream = self._client.chat.completions.create(**kwargs)
        self._register_active_stream(stream)
        total_chars = 0
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if (
                    _has_explicit_refusal(getattr(delta, "refusal", None))
                    or getattr(choice, "finish_reason", None) == "content_filter"
                ):
                    raise _provider_refusal_error(
                        provider=self._provider,
                        model=self._model,
                    )
                content = _validated_provider_assistant_text(
                    getattr(delta, "content", None)
                )
                if content:
                    total_chars += len(content)
                    if total_chars > _MAX_PROVIDER_TEXT_CHARS:
                        raise AIChatError(
                            _MALFORMED_PROVIDER_CONTENT_MESSAGE,
                            retryable=False,
                        )
                    yield content
        finally:
            self._unregister_active_stream(stream)
            try:
                stream.close()
            except Exception:
                logger.debug("OpenAI stream close failed", exc_info=True)

    # ── Retry helper ──────────────────────────────────────────────

    def _call_with_retry(self, fn, *, max_retries: int = 3):
        """Call *fn* with exponential backoff on retryable errors."""
        last_exc: AIChatError | None = None
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except Exception as raw_exc:
                exc = (
                    raw_exc
                    if isinstance(raw_exc, AIChatError)
                    else self._wrap_exception(raw_exc)
                )
                last_exc = exc
                if not exc.retryable or attempt >= max_retries:
                    if exc is raw_exc:
                        raise
                    raise exc from raw_exc
                wait = min(2 ** attempt, 16)  # 1, 2, 4, ... max 16s
                logger.info(
                    "Retryable API error (attempt %d/%d), waiting %.1fs: %s",
                    attempt + 1, max_retries, wait, exc,
                )
                diag.event("ai.chat.retry", {
                    "attempt": attempt + 1,
                    "max_retries": max_retries,
                    "wait_sec": wait,
                    "error": str(exc)[:200],
                })
                time.sleep(wait)
        raise last_exc  # type: ignore[misc]

    # ── Error mapping ────────────────────────────────────────────

    def _wrap_exception(self, exc: Exception) -> AIChatError:
        """Map SDK exceptions to AIChatError with retryable flag."""
        exc_type = type(exc).__name__
        raw_text = str(exc)
        encoded = raw_text.encode("utf-8", "replace")
        status_code = getattr(exc, "status_code", None)
        if not isinstance(status_code, int):
            status_code = None
        request_id = getattr(exc, "request_id", None)
        diag.event("ai.chat.error", {
            "error_type": exc_type,
            "message_length": len(raw_text),
            "message_sha256_12": hashlib.sha256(encoded).hexdigest()[:12],
            "status_code": status_code,
            "request_id_summary": (
                {
                    "length": len(str(request_id)),
                    "sha256_12": hashlib.sha256(
                        str(request_id).encode("utf-8", "replace")
                    ).hexdigest()[:12],
                }
                if request_id else None
            ),
            "provider": self._provider,
            "model_sha256_12": hashlib.sha256(
                self._model.encode("utf-8", "replace")
            ).hexdigest()[:12],
        }, level="error")

        # Anthropic exceptions
        if "AuthenticationError" in exc_type:
            return AIChatError(
                "Invalid API key. Check Help → AI Chat Settings.",
                retryable=False,
            )
        if "RateLimitError" in exc_type:
            return AIChatError(
                "Rate limited by the API provider. Please wait a moment.",
                retryable=True,
            )
        if "APIConnectionError" in exc_type or "ConnectError" in exc_type:
            return AIChatError(
                "Network error. Check your internet connection.",
                retryable=True,
            )
        if "BadRequestError" in exc_type:
            return AIChatError(
                "API request rejected as invalid: [redacted provider details]. "
                "Check the selected model, settings, messages, and tool input.",
                retryable=False,
            )
        if "Timeout" in exc_type or isinstance(exc, TimeoutError):
            return AIChatError(
                "Request timed out. The API took too long to respond.",
                retryable=True,
            )
        if "InternalServerError" in exc_type or "OverloadedError" in exc_type:
            return AIChatError(
                f"Provider server error ({exc_type}); response details omitted.",
                retryable=True,
            )

        # Generic fallback
        return AIChatError(
            f"API error ({exc_type}): [redacted provider details]",
            retryable=False,
        )
