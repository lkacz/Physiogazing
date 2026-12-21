"""Desktop AI settings for Anthropic API access and local Codex sign-in."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import (
    QObject,
    QRunnable,
    QSettings,
    QSignalBlocker,
    QThread,
    QThreadPool,
    Signal,
    Slot,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nova_services.ai_chat_service import (
    available_models,
    available_providers,
    default_model,
    fetch_anthropic_models,
    looks_like_anthropic_api_key,
    requires_thinking,
    sanitize_error_text,
    supported_effort_levels,
)
from nova_services.app_metadata import APP_NAME, APP_ORGANIZATION
from nova_services.codex_model_catalog import fetch_codex_models
from nova_services.diagnostic_recorder import diag
from nova_desktop.ui_sizing import fit_button_to_text

logger = logging.getLogger(__name__)


class HeadlessSettingsSyncError(RuntimeError):
    """Raised when saved settings cannot be mirrored for headless runs."""


_SETTINGS_PREFIX = "ai_chat/"
# Session-only input shared by the chat and autonomy dialogs in this process.
_session_api_key = ""
_CODEX_PROVIDER = "codex-cli"
_CODEX_DEFAULT_MODEL_LABEL = "Codex default"
_KNOWN_PROVIDERS = {"anthropic", _CODEX_PROVIDER}
_PROVIDER_LABELS = {"anthropic": "Anthropic", _CODEX_PROVIDER: "OpenAI (Codex)"}
_PROVIDER_THINKING_MODES = {
    "anthropic": {"off", "enabled", "adaptive"},
    _CODEX_PROVIDER: {"off"},
}
_EFFORT_LABELS = {
    "low": "Low - lighter reasoning",
    "medium": "Medium - balanced",
    "high": "High - deeper reasoning",
    "xhigh": "XHigh - very deep reasoning",
    "max": "Max - deepest available",
}


class _ModelCatalogSignals(QObject):
    finished = Signal(int, list, str)


class _ModelCatalogWorker(QRunnable):
    """Fetch model IDs without tying the request's lifetime to the dialog."""

    def __init__(self, request_id: int, provider: str, api_key: str) -> None:
        super().__init__()
        self.signals = _ModelCatalogSignals()
        self._request_id = request_id
        self._provider = provider
        self._api_key = api_key

    def run(self) -> None:
        error = ""
        try:
            models = (
                fetch_codex_models() if self._provider == _CODEX_PROVIDER
                else fetch_anthropic_models(self._api_key)
            )
        except Exception as exc:
            logger.debug("Model discovery failed (%s)", type(exc).__name__)
            models = []
            error = sanitize_error_text(str(exc), secrets=[self._api_key])
        self.signals.finished.emit(self._request_id, models, error)


class _TestConnectionWorker(QThread):
    """Run the AI connection test off the UI thread."""

    success = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._provider = provider
        self._api_key = api_key
        self._model = model

    def run(self) -> None:
        from nova_services.ai_chat_service import AIChatError

        try:
            service = create_desktop_ai_service(
                {
                    "provider": self._provider,
                    "api_key": self._api_key,
                    "model": self._model,
                    "max_tokens": 1024,
                },
                system_message="You are a test. Respond with exactly: OK",
                timeout_sec=45.0 if self._provider == _CODEX_PROVIDER else 15.0,
            )
            response = service.send_message([
                {"role": "user", "content": "Test connection. Reply with: OK"},
            ])
            if str(response or "").strip():
                self.success.emit(response)
            else:
                self.failed.emit(
                    "Connection succeeded, but the model returned no text. "
                    "Try a listed model or a larger response budget."
                )
        except AIChatError as exc:
            safe = sanitize_error_text(
                str(exc), secrets=[self._api_key],
            )
            self.failed.emit(safe)
        except Exception as exc:
            safe = sanitize_error_text(
                str(exc), secrets=[self._api_key],
            )
            self.failed.emit(f"Error: {safe}")


def _coerce_setting_str(value: object, default: str = "") -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return default
    return default


def _coerce_setting_int(
    value: object,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    try:
        coerced = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and coerced < minimum:
        return minimum
    if maximum is not None and coerced > maximum:
        return maximum
    return coerced


def _provider_api_key_error(provider: str, api_key: str) -> str:
    """Return an actionable error for a non-provider API credential."""
    if provider == "anthropic" and api_key and not looks_like_anthropic_api_key(api_key):
        return (
            "Anthropic Messages requires an API key beginning with 'sk-ant-'; "
            "Claude consumer/CLI OAuth tokens are not supported."
        )
    return ""


def _resolve_api_key(provider: str, manual_key: str) -> tuple[str, str]:
    """Resolve the Anthropic key from memory or the app-specific environment."""
    if provider != "anthropic":
        return "", ""
    if manual_key:
        return manual_key, "session"
    env_key = os.environ.get("PHYSIOGAZING_ANTHROPIC_API_KEY", "").strip()
    if env_key:
        return env_key, "env"
    return "", ""


def _credential_source_text(source: str) -> str:
    if source == "env":
        return (
            "Using key from environment variable PHYSIOGAZING_ANTHROPIC_API_KEY. "
            "Enter a key below to override."
        )
    return ""


def create_desktop_ai_service(
    settings: dict, *, system_message: str, timeout_sec: float | None = None,
):
    """Create the configured desktop provider client."""
    from nova_services.ai_chat_service import AIChatError, AIChatService

    provider = settings.get("provider", "anthropic")
    options = {} if timeout_sec is None else {"timeout_sec": timeout_sec}
    if provider == _CODEX_PROVIDER:
        from nova_services.codex_cli_planner import (
            CodexCliPlannerService,
            find_codex_executable,
        )

        executable = find_codex_executable()
        if not executable:
            raise AIChatError("Install the Codex CLI, then sign in with `codex login`.")
        try:
            service = CodexCliPlannerService(
                model=settings.get("model", ""),
                executable=executable,
                subscription_only=True,
                **options,
            )
        except ValueError as exc:
            raise AIChatError(str(exc)) from exc
        service.system_message = system_message
        return service

    if provider != "anthropic":
        raise AIChatError("Choose Anthropic or OpenAI (Codex) in AI Chat Settings.")
    return AIChatService(
        provider=provider,
        api_key=settings.get("api_key", ""),
        model=settings.get("model", ""),
        system_message=system_message,
        max_tokens=settings.get("max_tokens", 4096),
        thinking=settings.get("thinking", "off"),
        effort=settings.get("effort", ""),
        **options,
    )


def _ai_settings_store() -> QSettings:
    """Scope non-secret preferences to this app."""
    override = os.environ.get("PHYSIOGAZING_QSETTINGS_DIR", "").strip()
    if override:
        path = Path(override).expanduser().resolve() / APP_ORGANIZATION / f"{APP_NAME}.ini"
        store = QSettings(str(path), QSettings.Format.IniFormat)
    else:
        store = QSettings(
            QSettings.defaultFormat(), QSettings.Scope.UserScope,
            APP_ORGANIZATION, APP_NAME,
        )
    store.setFallbacksEnabled(False)
    return store


def load_ai_settings() -> dict:
    """Read only preferences explicitly saved for Physiogazing."""
    s = _ai_settings_store()
    provider = _coerce_setting_str(
        s.value(f"{_SETTINGS_PREFIX}provider", "anthropic"),
        "anthropic",
    ).strip().lower()
    if provider not in _KNOWN_PROVIDERS:
        provider = "anthropic"

    api_key, key_source = _resolve_api_key(provider, _session_api_key)

    settings = {
        "provider": provider,
        "api_key": api_key,
        "api_key_source": key_source,
        "model": _coerce_setting_str(
            s.value(f"{_SETTINGS_PREFIX}model", ""),
            "",
        ).strip(),
        "max_tokens": _coerce_setting_int(
            s.value(f"{_SETTINGS_PREFIX}max_tokens", 4096),
            4096,
            minimum=256,
            maximum=128000,
        ),
        "thinking": _coerce_setting_str(
            s.value(f"{_SETTINGS_PREFIX}thinking", "off"),
            "off",
        ).strip().lower(),
        "effort": _coerce_setting_str(
            s.value(f"{_SETTINGS_PREFIX}effort", ""),
            "",
        ).strip().lower(),
        # Compatibility fields remain empty while older callers migrate.
        "auth_token": "",
        "auth_token_source": "",
    }
    if provider == _CODEX_PROVIDER:
        settings.update(api_key_source=_CODEX_PROVIDER, thinking="off", effort="")
    return settings


def _valid_thinking_for(provider: str) -> set[str]:
    """Return the thinking modes ``provider`` accepts."""
    try:
        return _PROVIDER_THINKING_MODES[provider]
    except KeyError:
        raise ValueError(f"unknown provider for thinking mode: {provider!r}")


def _thinking_value_for(provider: str, enabled: bool) -> str:
    """Return the thinking mode ``provider`` uses for the reasoning toggle."""
    return "adaptive" if enabled and provider == "anthropic" else "off"


def validate_ai_settings_payload(settings: object) -> dict:
    """Validate a settings payload loaded from storage or a caller."""
    if not isinstance(settings, dict):
        raise ValueError("settings payload must be an object")

    provider = settings.get("provider", "")
    api_key = settings.get("api_key", "")
    model = settings.get("model", "")
    max_tokens = settings.get("max_tokens", 4096)
    thinking = settings.get("thinking", "off")
    effort = settings.get("effort", "")
    auth_token = settings.get("auth_token", "")

    if not isinstance(provider, str):
        raise ValueError("provider must be a string")
    if provider and provider not in _KNOWN_PROVIDERS:
        raise ValueError(f"unknown provider: {provider!r}")
    if not isinstance(api_key, str):
        raise ValueError("api_key must be a string")
    if not isinstance(model, str):
        raise ValueError("model must be a string")
    if not isinstance(max_tokens, int):
        raise ValueError("max_tokens must be an integer")
    if not isinstance(thinking, str):
        raise ValueError("thinking must be a string")
    thinking = thinking.strip().lower()
    if thinking and thinking not in {"off", "adaptive", "enabled"}:
        raise ValueError(f"unknown thinking mode: {thinking!r}")
    if thinking and provider and thinking not in _valid_thinking_for(provider):
        raise ValueError(
            f"thinking mode {thinking!r} is not supported by provider "
            f"{provider!r}; re-open AI Chat Settings and save the "
            f"'Enable model reasoning when supported' option again"
        )
    if not isinstance(effort, str):
        raise ValueError("effort must be a string")
    effort = effort.strip().lower()
    if effort and effort not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError(f"unknown effort: {effort!r}")
    if not isinstance(auth_token, str):
        raise ValueError("auth_token must be a string")
    if auth_token.strip():
        raise ValueError(
            "auth_token is not supported for provider API access; use a "
            "provider API key"
        )

    result = {
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "max_tokens": max_tokens,
        "thinking": thinking or "off",
        "effort": effort,
        "auth_token": "",
        "auth_token_source": "",
    }
    if provider == _CODEX_PROVIDER:
        result.update(api_key="", effort="")
    # Pass through source metadata if present (set by load_ai_settings).
    for key in ("api_key_source",):
        if key in settings:
            source = settings[key]
            if not isinstance(source, str):
                raise ValueError(f"{key} must be a string")
            result[key] = source
    return result


_SAVEABLE_KEYS = {"provider", "model", "max_tokens", "thinking", "effort"}


def save_ai_settings(settings: dict) -> None:
    """Persist only preferences and keep a manual key in memory until exit."""
    global _session_api_key
    validated = validate_ai_settings_payload(settings)
    preferences = {key: validated[key] for key in sorted(_SAVEABLE_KEYS)}
    s = _ai_settings_store()
    for key, value in preferences.items():
        s.setValue(f"{_SETTINGS_PREFIX}{key}", value)
    s.sync()
    _session_api_key = (
        validated["api_key"].strip()
        if validated["provider"] == "anthropic" and validated.get("api_key_source") != "env"
        else ""
    )

    # Sync to JSON so headless mode can read these settings
    try:
        from nova_services.ai_settings_headless import sync_to_json
        sync_to_json(preferences)
    except Exception as exc:
        logger.error(
            "Failed to sync AI settings to JSON for headless mode",
            exc_info=True,
        )
        diag.event("ai.settings.headless_sync_failed", {
            "error_class": type(exc).__name__,
            "provider": validated.get("provider", ""),
            "model": validated.get("model", ""),
        }, level="warn")
        raise HeadlessSettingsSyncError(
            "AI settings were saved for this app, but they could not be "
            f"mirrored to ~/.physiogazing/ai_settings.json ({type(exc).__name__}). "
            "Headless and autonomy runs will keep using the previously synced "
            "provider and model until that file can be written."
        ) from exc


class AISettingsDialog(QDialog):
    """Configure API key, provider, and model for AI chat."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI Chat Settings")
        self.setMinimumWidth(460)
        self._test_worker: _TestConnectionWorker | None = None
        self._credential_provider = ""
        self._model_selection_explicit = False
        self._model_request: tuple[str, str] | None = None
        self._model_request_id = 0
        self._live_models: list[str] = []
        self._build_ui()
        self._load_current()
        self._connect_signals()

    def done(self, result: int) -> None:
        """Keep the dialog alive until its network-test thread exits.

        A synchronous provider request cannot be cancelled safely.  Closing
        the dialog while its parented ``QThread`` is still running can destroy
        the thread object and terminate the process, so Save/Cancel/window
        close are deferred for the short connection-test timeout.
        """
        worker = getattr(self, "_test_worker", None)
        if worker is not None and worker.isRunning():
            self._test_label.setText(
                "Connection test is still running; wait for it to finish."
            )
            self._test_label.setStyleSheet(
                "color: #b8860b; font-size: 11px;"
            )
            return
        super().done(result)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Provider
        provider_group = QGroupBox("Provider")
        provider_layout = QFormLayout(provider_group)

        self._cmb_provider = QComboBox()
        if "anthropic" in available_providers():
            self._cmb_provider.addItem("Anthropic (Claude)", "anthropic")
        self._cmb_provider.addItem(_PROVIDER_LABELS[_CODEX_PROVIDER], _CODEX_PROVIDER)
        provider_layout.addRow("Provider:", self._cmb_provider)

        # Model
        self._cmb_model = QComboBox()
        self._cmb_model.setEditable(True)
        self._cmb_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        model_row = QHBoxLayout()
        model_row.addWidget(self._cmb_model, 1)
        self._btn_refresh_models = QPushButton("Refresh")
        self._btn_refresh_models.setToolTip(
            "Fetch available models from the selected provider."
        )
        fit_button_to_text(self._btn_refresh_models, min_width=82)
        model_row.addWidget(self._btn_refresh_models)
        provider_layout.addRow("Model:", model_row)

        self._model_source_label = QLabel("")
        self._model_source_label.setWordWrap(True)
        self._model_source_label.setStyleSheet(
            "color: #888; font-size: 11px; font-style: italic;"
        )
        provider_layout.addRow("", self._model_source_label)

        layout.addWidget(provider_group)

        # API Key
        self._key_group = QGroupBox("Anthropic API Key")
        key_layout = QVBoxLayout(self._key_group)

        key_row = QHBoxLayout()
        self._edit_key = QLineEdit()
        self._edit_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._edit_key.setPlaceholderText("sk-ant-...")
        key_row.addWidget(self._edit_key)

        self._btn_show_key = QPushButton("Show")
        self._btn_show_key.setCheckable(True)
        fit_button_to_text(self._btn_show_key, min_width=72, text_options=("Hide",))
        key_row.addWidget(self._btn_show_key)
        key_layout.addLayout(key_row)

        self._key_source_label = QLabel("")
        self._key_source_label.setWordWrap(True)
        self._key_source_label.setStyleSheet(
            "color: #4caf50; font-size: 11px; font-style: italic;"
        )
        key_layout.addWidget(self._key_source_label)

        key_hint = QLabel(
            "A key you enter stays in memory for this session only. Clear "
            "the field and save to forget it. If the field is empty, the app "
            "uses PHYSIOGAZING_ANTHROPIC_API_KEY when available."
        )
        key_hint.setWordWrap(True)
        key_hint.setStyleSheet("color: #888; font-size: 11px; font-style: italic;")
        key_layout.addWidget(key_hint)

        key_howto = QLabel(
            'Get an API key from '
            '<a href="https://console.anthropic.com/settings/keys" '
            'style="color: #4a9eff;">console.anthropic.com</a>.'
        )
        key_howto.setWordWrap(True)
        key_howto.setOpenExternalLinks(True)
        key_howto.setStyleSheet("color: #aaa; font-size: 11px;")
        key_layout.addWidget(key_howto)

        layout.addWidget(self._key_group)

        self._codex_sign_in_label = QLabel(
            "Physiogazing uses the ChatGPT account signed in to your local Codex CLI. "
            "Run ‘codex login’ and choose Sign in with ChatGPT. "
            "Codex manages response length and reasoning."
        )
        self._codex_sign_in_label.setWordWrap(True)
        layout.addWidget(self._codex_sign_in_label)

        # Options
        self._options_group = QGroupBox("Options")
        options_layout = QFormLayout(self._options_group)

        self._spn_max_tokens = QSpinBox()
        self._spn_max_tokens.setRange(256, 128000)
        self._spn_max_tokens.setValue(4096)
        self._spn_max_tokens.setSingleStep(256)
        self._spn_max_tokens.setSuffix(" tokens")
        self._spn_max_tokens.setToolTip(
            "Max output tokens per response. Automatically clamped "
            "to the selected model's limit."
        )
        options_layout.addRow("Max response length:", self._spn_max_tokens)

        # Thinking toggle
        self._chk_thinking = QCheckBox(
            "Enable model reasoning when supported"
        )
        self._chk_thinking.setToolTip(
            "Reasoning availability and behavior vary by provider and model. "
            "Some models always reason, some enable it by default, and "
            "unsupported models ignore this toggle."
        )
        options_layout.addRow("Thinking:", self._chk_thinking)

        # Effort level
        self._cmb_effort = QComboBox()
        self._cmb_effort.addItem("Default (no preference)", "")
        self._cmb_effort.addItem("Low - lighter reasoning", "low")
        self._cmb_effort.addItem("Medium - balanced", "medium")
        self._cmb_effort.addItem("High - deeper reasoning", "high")
        self._cmb_effort.addItem("XHigh - very deep reasoning", "xhigh")
        self._cmb_effort.addItem("Max - deepest available", "max")
        self._cmb_effort.setToolTip(
            "Requests a reasoning-effort level when the selected model and "
            "request type support it. Higher effort can increase latency and token usage."
        )
        options_layout.addRow("Effort:", self._cmb_effort)

        layout.addWidget(self._options_group)

        # Test connection
        test_row = QHBoxLayout()
        self._btn_test = QPushButton("Test Connection")
        self._test_label = QLabel("")
        self._test_label.setStyleSheet("font-size: 11px;")
        test_row.addWidget(self._btn_test)
        test_row.addWidget(self._test_label)
        test_row.addStretch()
        layout.addLayout(test_row)

        # Buttons
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self._btn_box)

    def _connect_signals(self) -> None:
        self._btn_show_key.toggled.connect(self._on_show_key_toggled)
        self._cmb_provider.currentIndexChanged.connect(self._on_provider_changed)
        self._cmb_model.currentTextChanged.connect(
            self._on_model_changed
        )
        self._cmb_model.activated.connect(self._mark_model_selected)
        self._chk_thinking.toggled.connect(self._refresh_reasoning_controls)
        self._btn_refresh_models.clicked.connect(self._on_refresh_models_clicked)
        self._edit_key.textChanged.connect(self._on_key_changed)
        self._btn_test.clicked.connect(self._on_test_connection)
        self._btn_box.accepted.connect(self._on_save)
        self._btn_box.rejected.connect(self.reject)

    def _load_current(self) -> None:
        try:
            settings = validate_ai_settings_payload(load_ai_settings())
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Settings Corrupted",
                "Could not load AI settings: "
                f"{exc}\n\nUsing blank settings so you can repair them.",
            )
            settings = {
                "provider": "",
                "api_key": "",
                "model": "",
                "max_tokens": 4096,
            }

        # Set provider
        provider = settings.get("provider", "anthropic")
        provider_index = self._cmb_provider.findData(provider)
        if provider_index >= 0:
            self._cmb_provider.setCurrentIndex(provider_index)
        effective_provider = self._current_provider()
        self._credential_provider = effective_provider
        credential = None
        if provider == "anthropic" and effective_provider == provider:
            credential = settings.get("api_key", "").strip()
            key_source = settings.get("api_key_source", "")
            source_text = _credential_source_text(key_source)
            self._key_source_label.setText(source_text)
            if not source_text:
                self._edit_key.setText(credential)
        else:
            self._update_env_key_hint(effective_provider)

        self._refresh_model_catalog(credential=credential)
        model = settings.get("model", "").strip()
        if model and effective_provider == provider:
            self._select_model(model)
            self._model_selection_explicit = True

        self._spn_max_tokens.setValue(settings.get("max_tokens", 4096))

        # Thinking / effort
        thinking = settings.get("thinking", "off")
        self._chk_thinking.setChecked(thinking != "off")
        effort = settings.get("effort", "")
        effort_idx = self._cmb_effort.findData(effort)
        if effort_idx >= 0:
            self._cmb_effort.setCurrentIndex(effort_idx)
        self._update_provider_controls(effective_provider)
        self._refresh_reasoning_controls()

    def _refresh_model_catalog(
        self,
        *,
        credential: str | None = None,
        force: bool = False,
    ) -> None:
        provider = self._current_provider()
        if provider == _CODEX_PROVIDER:
            credential = ""
        elif credential is None:
            credential, _ = _resolve_api_key(provider, self._edit_key.text().strip())
        request = (provider, credential)
        if request == self._model_request and not force:
            return
        self._model_request_id += 1
        if request != self._model_request:
            self._live_models = []
            self._set_model_options(available_models(provider))
        self._model_request = request

        name = _PROVIDER_LABELS.get(provider, "")
        self._model_source_label.setToolTip("")
        key_error = _provider_api_key_error(provider, credential)
        can_fetch = provider == _CODEX_PROVIDER or bool(name and credential and not key_error)
        self._btn_refresh_models.setEnabled(can_fetch)
        if not name:
            self._model_source_label.clear()
        elif can_fetch and force:
            self._model_source_label.setText(f"Fetching {name} models…")
            self._fetch_model_catalog()
        elif can_fetch:
            self._model_source_label.setText(
                f"Select Refresh to request the model list from {name}."
            )
        else:
            hint = key_error or "Add an Anthropic API key to fetch available models."
            self._model_source_label.setText(f"Using built-in model list. {hint}")

    def _fetch_model_catalog(self) -> None:
        if self._model_request is None:
            return
        self._btn_refresh_models.setEnabled(False)
        worker = _ModelCatalogWorker(self._model_request_id, *self._model_request)
        worker.signals.finished.connect(self._on_model_catalog_finished)
        QThreadPool.globalInstance().start(worker)

    @Slot(int, list, str)
    def _on_model_catalog_finished(
        self, request_id: int, models: list[str], error: str,
    ) -> None:
        if request_id != self._model_request_id:
            return
        provider = self._current_provider()
        name = _PROVIDER_LABELS[provider]
        self._btn_refresh_models.setEnabled(True)
        if models:
            self._live_models = models
            self._set_model_options(models)
            source = "from Codex" if provider == _CODEX_PROVIDER else "from Anthropic"
            self._model_source_label.setText(f"Fetched latest models {source}.")
        elif provider == _CODEX_PROVIDER:
            # The active account can change outside the dialog between refreshes.
            self._live_models = []
            self._set_model_options([])
            self._model_source_label.setText(
                error or "Codex returned no models. Check your Codex sign-in and refresh."
            )
        else:
            self._model_source_label.setToolTip(error)
            source = "last fetched" if self._live_models else "built-in"
            self._model_source_label.setText(
                f"Using {source} {name} models. Refresh failed. "
                "Check the API key or network."
            )

    def _set_model_options(self, models: list[str]) -> None:
        provider = self._current_provider()
        previous = self._cmb_model.currentText()
        default = default_model(provider)
        if provider == _CODEX_PROVIDER:
            default = _CODEX_DEFAULT_MODEL_LABEL
            models = [default, *models]
        with QSignalBlocker(self._cmb_model):
            self._cmb_model.clear()
            self._cmb_model.addItems(models)
            if self._model_selection_explicit:
                self._select_model(previous)
            else:
                index = self._cmb_model.findText(default)
                self._cmb_model.setCurrentIndex(max(0, index))
        if self._cmb_model.currentText() != previous:
            self._refresh_reasoning_controls()

    def _select_model(self, model: str) -> None:
        index = self._cmb_model.findText(model)
        self._cmb_model.setCurrentIndex(index)
        if index < 0:
            self._cmb_model.setEditText(model)

    def _mark_model_selected(self, _index: int) -> None:
        self._model_selection_explicit = True

    def _on_model_changed(self, text: str) -> None:
        self._model_selection_explicit = True
        self._refresh_reasoning_controls(text)

    def _on_provider_changed(self, index: int) -> None:
        provider = self._cmb_provider.itemData(index)
        if provider:
            if provider != self._credential_provider:
                with QSignalBlocker(self._edit_key):
                    self._edit_key.clear()
                self._credential_provider = provider
                self._model_selection_explicit = False
            self._refresh_model_catalog()
            self._update_env_key_hint(provider)
            self._update_provider_controls(provider)
            self._refresh_reasoning_controls()

    def _update_provider_controls(self, provider: str) -> None:
        is_codex = provider == _CODEX_PROVIDER
        self._codex_sign_in_label.setVisible(is_codex)
        self._key_group.setVisible(not is_codex)
        self._options_group.setVisible(not is_codex)

    def _refresh_reasoning_controls(self, _text: str = "") -> None:
        """Reflect model-specific reasoning controls without overpromising."""
        provider = self._current_provider()
        model = self._cmb_model.currentText().strip().lower()
        if provider != "anthropic":
            return
        if requires_thinking(provider, model):
            self._chk_thinking.setChecked(True)
            self._chk_thinking.setEnabled(False)
            self._chk_thinking.setText(
                "Adaptive thinking is always on for this model"
            )
            self._chk_thinking.setToolTip(
                "This Claude model always uses adaptive thinking. "
                "Effort selection depends on the model."
            )
        else:
            self._chk_thinking.setEnabled(True)
            self._chk_thinking.setText("Enable model reasoning when supported")
            self._chk_thinking.setToolTip(
                "Reasoning availability and behavior vary by provider and model. "
                "Physiogazing applies this setting when it knows the model's "
                "supported thinking mode."
            )

        haiku_manual_thinking = (
            provider == "anthropic"
            and model == "claude-haiku-4-5"
            and self._chk_thinking.isChecked()
        )
        self._spn_max_tokens.setMinimum(
            2048 if haiku_manual_thinking else 256
        )
        if haiku_manual_thinking:
            self._spn_max_tokens.setToolTip(
                "Haiku 4.5 manual thinking needs output headroom. Physiogazing "
                "uses a 2,048-token minimum so reasoning can still leave room "
                "for a usable answer."
            )
        else:
            self._spn_max_tokens.setToolTip(
                "Max output tokens per response. Automatically clamped to "
                "the selected model's limit."
            )

        allowed_efforts = supported_effort_levels(provider, model)
        current_effort = str(self._cmb_effort.currentData() or "")
        self._cmb_effort.blockSignals(True)
        self._cmb_effort.clear()
        self._cmb_effort.addItem("Default (no preference)", "")
        for effort in allowed_efforts:
            self._cmb_effort.addItem(_EFFORT_LABELS[effort], effort)
        selected_index = self._cmb_effort.findData(current_effort)
        self._cmb_effort.setCurrentIndex(max(0, selected_index))
        self._cmb_effort.blockSignals(False)
        effort_supported = bool(allowed_efforts)
        self._cmb_effort.setEnabled(effort_supported)
        if not effort_supported:
            self._cmb_effort.setCurrentIndex(0)
            self._cmb_effort.setToolTip(
                "The selected model does not support a configurable effort "
                "level; no effort value will be sent."
            )
        else:
            self._cmb_effort.setToolTip(
                "Requests a reasoning-effort level supported by the selected "
                "model. Higher effort can increase latency and token usage."
            )

    def _on_refresh_models_clicked(self) -> None:
        self._refresh_model_catalog(force=True)
        self._update_env_key_hint(self._current_provider())

    def _on_key_changed(self, _text: str) -> None:
        self._refresh_model_catalog()
        self._update_env_key_hint(self._current_provider())

    def _update_env_key_hint(self, provider: str) -> None:
        """Show/hide the env var hint based on current key field and provider."""
        if self._edit_key.text().strip():
            self._key_source_label.setText("")
            return
        _credential, source = _resolve_api_key(provider, "")
        self._key_source_label.setText(_credential_source_text(source))

    def _current_provider(self) -> str:
        provider = self._cmb_provider.currentData()
        return provider if isinstance(provider, str) else ""

    def _current_model(self) -> str:
        model = self._cmb_model.currentText().strip()
        if self._current_provider() == _CODEX_PROVIDER and model == _CODEX_DEFAULT_MODEL_LABEL:
            return ""
        return model

    def _on_show_key_toggled(self, checked: bool) -> None:
        self._edit_key.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self._btn_show_key.setText("Hide" if checked else "Show")

    def _on_test_connection(self) -> None:
        provider = self._current_provider()
        api_key, _ = _resolve_api_key(provider, self._edit_key.text().strip())
        model = self._current_model()

        if provider == "anthropic" and not api_key:
            self._test_label.setText("Enter an Anthropic API key first.")
            self._test_label.setStyleSheet("color: #ff6666; font-size: 11px;")
            return
        key_error = _provider_api_key_error(provider, api_key)
        if key_error:
            self._test_label.setText(key_error)
            self._test_label.setStyleSheet("color: #ff6666; font-size: 11px;")
            return
        self._test_label.setText("Testing...")
        self._test_label.setStyleSheet("color: #888; font-size: 11px;")
        self._btn_test.setEnabled(False)

        worker = _TestConnectionWorker(
            provider, api_key, model or default_model(provider),
            parent=self,
        )
        worker.success.connect(self._on_test_success)
        worker.failed.connect(self._on_test_failed)
        worker.finished.connect(self._on_test_worker_finished)
        worker.finished.connect(worker.deleteLater)
        self._test_worker = worker
        worker.start()

    def _on_test_success(self, response: str) -> None:
        try:
            self._test_label.setText(f"Connected. Response: {response[:50]}")
            self._test_label.setStyleSheet("color: #4caf50; font-size: 11px;")
            self._btn_test.setEnabled(True)
        except RuntimeError:
            pass  # widget destroyed

    def _on_test_failed(self, error: str) -> None:
        try:
            self._test_label.setText(error)
            self._test_label.setStyleSheet("color: #ff6666; font-size: 11px;")
            self._btn_test.setEnabled(True)
        except RuntimeError:
            pass  # widget destroyed

    def _on_test_worker_finished(self) -> None:
        sender = self.sender()
        if sender is None or self._test_worker is sender:
            self._test_worker = None

    def _on_save(self) -> None:
        settings = self.get_settings()
        key_error = _provider_api_key_error(settings["provider"], settings["api_key"])
        if key_error:
            QMessageBox.warning(
                self,
                "Unsupported Provider Credential",
                key_error,
            )
            return
        try:
            save_ai_settings(settings)
        except HeadlessSettingsSyncError as exc:
            QMessageBox.warning(
                self,
                "Headless Settings Not Updated",
                str(exc),
            )
            return
        self.accept()

    def get_settings(self) -> dict:
        provider = self._current_provider()
        uses_api_key = provider == "anthropic"
        return {
            "provider": provider,
            "api_key": self._edit_key.text().strip() if uses_api_key else "",
            "model": self._current_model(),
            "max_tokens": self._spn_max_tokens.value(),
            "thinking": _thinking_value_for(provider, self._chk_thinking.isChecked()),
            "effort": (self._cmb_effort.currentData() or "") if uses_api_key else "",
        }
