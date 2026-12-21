"""Verify offline profile boundaries with temporary, synthetic state only."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from nova_desktop.dialogs import ai_settings_dialog as dialog
from nova_services import (
    ai_chat_history,
    ai_settings_headless as headless,
    app_metadata,
    autonomy_memory,
    cache_service,
    codex_cli_planner,
    diagnostic_recorder,
)


def test_study_and_chat_state_use_distinct_locations(tmp_path, monkeypatch):
    profile = Path.home() / ".physiogazing"
    assert app_metadata.APP_NAME == "Physiogazing"
    assert app_metadata.APP_ORGANIZATION == "Physiogazing Research"
    assert app_metadata.profile_directory() == profile
    assert diagnostic_recorder._diagnostics_dir() == profile / "diagnostics"
    assert headless._JSON_PATH == profile / "ai_settings.json"
    assert autonomy_memory.AUTONOMY_DIR_NAME == ".physiogazing-autonomy"
    study = tmp_path / "synthetic.nova-study"
    assert cache_service.get_cache_dir(study).parent == tmp_path / ".physiogazing-study-cache"
    assert ai_chat_history._chat_dir(str(study)).parent == tmp_path / ".physiogazing-study-chat"
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert ai_chat_history._chat_dir(None) == tmp_path / "Physiogazing" / "chat_history"


def test_provider_keys_must_be_scoped_to_this_app(tmp_path, monkeypatch):
    monkeypatch.setattr(dialog, "_session_api_key", "")
    monkeypatch.setenv("PHYSIOGAZING_QSETTINGS_DIR", str(tmp_path / "qt"))
    monkeypatch.setattr(headless, "_NOVA_DIR", tmp_path)
    monkeypatch.setattr(headless, "_JSON_PATH", tmp_path / "ai_settings.json")
    key = "sk-" + "ant-synthetic-test"
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "synthetic-test")
    monkeypatch.setenv("CODEX_ACCESS_TOKEN", "synthetic-test")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "sk-" + "test"}))
    assert not dialog.load_ai_settings()["api_key"]
    assert not headless.load_ai_settings_headless("anthropic")["api_key"]
    assert not headless.load_ai_settings_headless("openai")["api_key"]
    assert "CODEX_ACCESS_TOKEN" not in codex_cli_planner._codex_subprocess_env()
    monkeypatch.setenv("PHYSIOGAZING_ANTHROPIC_API_KEY", key)
    assert dialog.load_ai_settings()["api_key_source"] == "env"
    assert headless.load_ai_settings_headless("anthropic")["api_key"] == key
    dialog.save_ai_settings(dialog.load_ai_settings())
    monkeypatch.delenv("PHYSIOGAZING_ANTHROPIC_API_KEY")
    assert not dialog.load_ai_settings()["api_key"]


def test_manual_key_enables_chat_only_in_this_session(tmp_path, monkeypatch):
    monkeypatch.setenv("PHYSIOGAZING_QSETTINGS_DIR", str(tmp_path / "qt"))
    monkeypatch.setattr(dialog, "_session_api_key", "")
    monkeypatch.setattr(headless, "_NOVA_DIR", tmp_path)
    monkeypatch.setattr(headless, "_JSON_PATH", tmp_path / "ai_settings.json")
    key = "sk-" + "ant-synthetic-test"
    # Even an old caller requesting persistence cannot save a credential.
    dialog.save_ai_settings({
        "provider": "anthropic", "api_key": key, "save_api_key": True, "max_tokens": 3072,
    })
    settings = dialog.validate_ai_settings_payload(dialog.load_ai_settings())
    assert settings["api_key_source"] == "session"
    provider = Mock()
    provider.return_value.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="Offline reply")]
    )
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=provider, omit=object()))
    chat = dialog.create_desktop_ai_service(settings, system_message="Offline test")
    assert provider.call_args.kwargs["api_key"] == key
    assert chat.send_message([{"role": "user", "content": "Hello"}]) == "Offline reply"
    assert not dialog._ai_settings_store().contains("ai_chat/api_key")
    assert key not in headless._JSON_PATH.read_text(encoding="utf-8")
    assert not headless.load_ai_settings_headless()["api_key"]
    assert headless.load_ai_settings_headless()["max_tokens"] == 3072
    dialog.save_ai_settings({**settings, "api_key": ""})
    assert not dialog.load_ai_settings()["api_key"]

    # Legacy plaintext fields must stay inert in both readers.
    old_store = dialog._ai_settings_store()
    old_store.setValue("ai_chat/api_key", key)
    old_store.sync()
    headless._JSON_PATH.write_text(json.dumps({"api_key": key, "max_tokens": 2048}))
    assert not dialog.load_ai_settings()["api_key"]
    assert not headless.load_ai_settings_headless()["api_key"]
    assert headless.load_ai_settings_headless()["max_tokens"] == 2048
