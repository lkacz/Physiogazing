"""
Headless-safe AI settings loader.

Reads AI settings without requiring Qt/QApplication. Sources:

1. Non-secret JSON preferences at ~/.physiogazing/ai_settings.json
2. Environment variables (PHYSIOGAZING_OPENAI_API_KEY, PHYSIOGAZING_ANTHROPIC_API_KEY)

The separate ``codex-cli`` planner delegates sign-in to Codex. Physiogazing
does not read the CLI's credentials or reuse globally set provider API keys.

The JSON config is auto-written by ``sync_to_json()`` so that GUI users
get headless access to their non-secret preferences. It never persists API keys
or OAuth bearer tokens. Headless runs ignore any stored keys and do not read
desktop session credentials.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from nova_services.app_metadata import profile_directory
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)

_NOVA_DIR = profile_directory()
_JSON_PATH = _NOVA_DIR / "ai_settings.json"

_PROVIDER_ENV_VARS = {
    "openai": "PHYSIOGAZING_OPENAI_API_KEY",
    "anthropic": "PHYSIOGAZING_ANTHROPIC_API_KEY",
}

def _key_matches_provider(provider: str, value: Any) -> bool:
    text = str(value or "").strip()
    if provider == "anthropic":
        return text.startswith("sk-ant-")
    if provider == "openai":
        return text.startswith(("sk-", "sk-proj-")) and not text.startswith(
            "sk-ant-"
        )
    return False


def _model_matches_provider(provider: str, model: str) -> bool:
    """Return whether a persisted model string is plausible for provider."""
    provider = str(provider or "").strip().lower()
    model = str(model or "").strip().lower()
    if not model or model in {"model", "default"}:
        return False
    if provider == "anthropic":
        return model.startswith("claude-")
    if provider == "openai":
        return not model.startswith("claude-") and "codex" not in model
    return bool(model)


def _write_json_preferences(data: dict[str, Any]) -> None:
    """Write the non-secret JSON preferences file."""
    _NOVA_DIR.mkdir(parents=True, exist_ok=True)
    _JSON_PATH.write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(_JSON_PATH, 0o600)
    except OSError as exc:
        logger.debug("Failed to restrict %s permissions: %s", _JSON_PATH, exc)


def load_ai_settings_headless(preferred_provider: str | None = None) -> dict[str, Any]:
    """Load AI settings without Qt dependency.

    Returns a dict with keys: provider, api_key, model, max_tokens,
    thinking, effort, api_key_source.
    """
    settings: dict[str, Any] = {
        "provider": "anthropic",
        "api_key": "",
        "auth_token": "",
        "api_key_source": "",
        "model": "",
        "max_tokens": 16384,
        "thinking": "enabled",
        "effort": "high",
    }

    # Layer 1: Try JSON config file for non-secret preferences.
    if _JSON_PATH.exists():
        try:
            data = json.loads(_JSON_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("provider", "model", "thinking", "effort"):
                    val = data.get(key)
                    if isinstance(val, str) and (val or key == "model"):
                        settings[key] = val.strip()
                if "max_tokens" in data:
                    try:
                        settings["max_tokens"] = int(data["max_tokens"])
                    except (ValueError, TypeError):
                        pass

        except Exception as exc:
            logger.warning("Failed to read %s: %s", _JSON_PATH, exc)

    forced_provider = str(preferred_provider or "").strip().lower()
    saved_provider = str(settings.get("provider", "")).strip().lower()
    codex_providers = {"codex", "codex-cli"}
    if forced_provider in codex_providers or (
        not forced_provider and saved_provider in codex_providers
    ):
        settings["provider"] = "codex-cli"
        settings["api_key"] = ""
        settings["auth_token"] = ""
        settings["api_key_source"] = "codex-cli"
        if not forced_provider:
            settings["thinking"] = "off"
            settings["effort"] = ""
        # Older desktop settings used OpenAI's API model IDs.
        if saved_provider not in codex_providers or not _model_matches_provider(
            "codex-cli", settings["model"],
        ):
            settings["model"] = "gpt-5.6-sol" if forced_provider else ""
        return settings

    if forced_provider in _PROVIDER_ENV_VARS:
        if saved_provider != forced_provider:
            settings["api_key"] = ""
            settings["auth_token"] = ""
            settings["api_key_source"] = ""
        settings["provider"] = forced_provider
        # Avoid carrying a saved model from the other provider into an
        # explicitly requested headless run.
        settings["model"] = ""

    # Layer 2: Only app-specific environment variables can supply API keys.
    # With an explicit provider, do not silently switch to the other provider.
    provider = settings["provider"]
    env_var = _PROVIDER_ENV_VARS.get(provider, "")
    env_candidates: list[tuple[str, str]] = []
    if env_var:
        env_candidates.append((provider, env_var))
    if not forced_provider:
        env_candidates.extend(
            (prov, var)
            for prov, var in _PROVIDER_ENV_VARS.items()
            if var and var != env_var
        )
    for prov, var in env_candidates:
        val = os.environ.get(var, "").strip()
        if val and _key_matches_provider(prov, val):
            settings["provider"] = prov
            settings["api_key"] = val
            settings["api_key_source"] = "env"
            break

    if not _model_matches_provider(
        str(settings.get("provider", "")),
        str(settings.get("model", "")),
    ):
        try:
            from nova_services.ai_chat_service import default_model
            settings["model"] = default_model(settings.get("provider", ""))
        except Exception as exc:
            logger.warning(
                "Could not resolve default AI model for provider %r; using "
                "explicit emergency fallback. Headless autonomy should be "
                "reviewed for reproducibility.",
                settings.get("provider"),
                exc_info=True,
            )
            diag.event("ai.settings.model_fallback", {
                "provider": str(settings.get("provider", "")),
                "error_class": type(exc).__name__,
                "error_length": len(str(exc)),
            }, level="warn")
            settings["model"] = (
                "claude-sonnet-5"
                if settings.get("provider") == "anthropic"
                else "gpt-5.6-sol"
            )

    try:
        normalized_max_tokens = int(settings.get("max_tokens", 16384))
    except (TypeError, ValueError):
        normalized_max_tokens = 16384
    if normalized_max_tokens <= 0:
        normalized_max_tokens = 16384
    settings["max_tokens"] = normalized_max_tokens

    return settings


def sync_to_json(settings: dict[str, Any]) -> None:
    """Write settings to JSON so headless mode can read them.

    Called as a side-effect of save_ai_settings() in the GUI.
    Does NOT persist API keys or OAuth bearer tokens.
    """
    safe = {
        "provider": settings.get("provider", "anthropic"),
        "model": settings.get("model", ""),
        "max_tokens": settings.get("max_tokens", 4096),
        "thinking": settings.get("thinking", "off"),
        "effort": settings.get("effort", ""),
    }
    _write_json_preferences(safe)
