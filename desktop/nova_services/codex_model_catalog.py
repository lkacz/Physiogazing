"""Read the local Codex model catalog using its ChatGPT sign-in."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from queue import Queue
from threading import Thread
from typing import Any, TextIO

from nova_services.app_metadata import APP_NAME, APP_VERSION
from nova_services.codex_cli_planner import (
    codex_subscription_env,
    find_codex_executable,
)

_TIMEOUT_SECONDS = 12
_MAX_RESPONSE_CHARS = 2_000_000
_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}")
_FETCH_ERROR = "Couldn't read Codex models. Check your Codex sign-in and network, then refresh."


class CodexCatalogError(RuntimeError):
    """An actionable error that omits raw Codex output and account details."""


def _send(stdin: TextIO, message: dict[str, Any]) -> None:
    stdin.write(json.dumps(message, separators=(",", ":")) + "\n")
    stdin.flush()


def _request(
    stdin: TextIO,
    stdout: TextIO,
    request_id: int,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    _send(stdin, {"id": request_id, "method": method, "params": params})
    while raw := stdout.readline(_MAX_RESPONSE_CHARS + 1):
        if len(raw) > _MAX_RESPONSE_CHARS:
            break
        message = json.loads(raw)
        if not isinstance(message, dict) or message.get("id") != request_id:
            continue
        result = message.get("result")
        if isinstance(result, dict):
            return result
        break
    raise CodexCatalogError(_FETCH_ERROR)


def _read_catalog(stdin: TextIO, stdout: TextIO) -> list[str]:
    _request(stdin, stdout, 1, "initialize", {
        "clientInfo": {"name": "physiogazing", "title": APP_NAME, "version": APP_VERSION},
    })
    _send(stdin, {"method": "initialized"})

    result = _request(stdin, stdout, 2, "account/read", {"refreshToken": False})
    account = result.get("account")
    if not isinstance(account, dict) or account.get("type") != "chatgpt":
        raise CodexCatalogError("Run `codex login` and sign in with ChatGPT, then refresh.")

    params: dict[str, Any] = {"includeHidden": False, "limit": 100}
    request_id = 3
    cursors: set[str] = set()
    models: dict[str, None] = {}
    default_model = ""
    while True:
        result = _request(stdin, stdout, request_id, "model/list", params)
        entries = result.get("data")
        if not isinstance(entries, list):
            raise CodexCatalogError(_FETCH_ERROR)
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("hidden") is True:
                continue
            modalities = entry.get("inputModalities", ["text"])
            if not isinstance(modalities, list) or "text" not in modalities:
                continue
            model = entry.get("model") or entry.get("id")
            if isinstance(model, str) and _MODEL_ID.fullmatch(model):
                models[model] = None
                if entry.get("isDefault") is True and not default_model:
                    default_model = model
        cursor = result.get("nextCursor")
        if cursor is None:
            break
        if not isinstance(cursor, str) or not cursor or cursor in cursors:
            raise CodexCatalogError(_FETCH_ERROR)
        cursors.add(cursor)
        params["cursor"] = cursor
        request_id += 1

    if default_model:
        del models[default_model]
        return [default_model, *models]
    return list(models)


def _read_in_background(
    stdin: TextIO, stdout: TextIO, result: Queue[list[str] | CodexCatalogError],
) -> None:
    try:
        result.put(_read_catalog(stdin, stdout))
    except CodexCatalogError as exc:
        result.put(CodexCatalogError(str(exc)))
    except (OSError, ValueError, RecursionError):
        # A bad service reply or broken pipe can include raw account data.
        result.put(CodexCatalogError(_FETCH_ERROR))


def fetch_codex_models() -> list[str]:
    """List visible text models, with Codex's default first when available."""
    executable = find_codex_executable()
    if not executable:
        raise CodexCatalogError("Install the Codex CLI, then sign in with `codex login`.")

    command = [
        executable, "app-server", "--listen", "stdio://",
        "-c", 'model_provider="openai"',
        "-c", 'cli_auth_credentials_store="auto"',
    ]
    result: Queue[list[str] | CodexCatalogError] = Queue()
    try:
        with tempfile.TemporaryDirectory(prefix="supernova_codex_models_") as workdir:
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                cwd=workdir,
                env=codex_subscription_env(),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                assert process.stdin is not None and process.stdout is not None
                reader = Thread(
                    target=_read_in_background,
                    args=(process.stdin, process.stdout, result),
                    daemon=True,
                )
                reader.start()
                reader.join(_TIMEOUT_SECONDS)
                if reader.is_alive():
                    process.kill()
                    reader.join(timeout=1)
                    raise CodexCatalogError("Codex model lookup timed out. Refresh to try again.")
                process.stdin.close()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
    except OSError:
        raise CodexCatalogError("Couldn't start the Codex CLI. Install or update it, then refresh.") from None

    value = result.get_nowait()
    if isinstance(value, CodexCatalogError):
        raise value
    return value
