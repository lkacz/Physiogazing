"""
Persistent report writer for vibe-coding feedback.

Writes structured reports to ``~/.physiogazing/reports/`` with stable filenames
so coding agents (Claude Code, Cursor, etc.) can always find the latest
app performance data without the user pasting paths.

Architecture
------------
``latest_*`` files always point to / contain the most recent run.
``history/`` keeps the last 10 timestamped copies for trend analysis.
``history/HISTORY_INDEX.md`` summarises all historical runs in one page.

Reports
-------
latest_autonomy_run.txt
    Human-readable log of the most recent autonomy run.
latest_autonomy_run.json
    Structured JSON with actions, verdicts, errors, token usage.
latest_autonomy_trace.md
    Privacy-safe metadata trace for the latest autonomy run.
latest_autonomy_trace.jsonl
    Structured privacy-safe autonomy event metadata for the latest run.
latest_llm_prompts.jsonl
    Metadata for recent LLM calls. Full prompts and responses are not stored.
latest_headless_all_llm_prompts.jsonl
    Batch aggregate of LLM-call metadata across all recordings in the latest
    headless all-recordings run.
latest_diagnostic.txt
    Path to the most recent diagnostic session JSONL.
REPORT_INDEX.md
    Persistent index describing all reports and how to use them.
history/
    Last 10 timestamped copies of each report type + HISTORY_INDEX.md.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from nova_services.app_metadata import profile_directory

logger = logging.getLogger(__name__)

_REPORTS_DIR = profile_directory() / "reports"
_HISTORY_DIR = _REPORTS_DIR / "history"
_MAX_HISTORY = 10
_MAX_LLM_LOG_BYTES = 1_000_000
_ATEXIT_FLUSH_ENABLED = True
_lock = threading.Lock()

_AI_REPORT_LATEST_FILES = (
    "latest_autonomy_run.txt",
    "latest_autonomy_run.json",
    "latest_autonomy_trace.md",
    "latest_autonomy_trace.jsonl",
    "latest_autonomy_journal.json",
    "latest_chat_session.json",
    "latest_llm_prompts.jsonl",
    "latest_headless_all_llm_prompts.jsonl",
    "error_digest.md",
)
_AI_REPORT_HISTORY_PREFIXES = (
    "autonomy_",
    "autonomy_trace_",
    "llm_prompts_",
)


def _restrict_owner_only(path: Path, mode: int) -> None:
    """Best-effort owner-only permissions for report artifacts."""
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _ensure_dir() -> Path:
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _restrict_owner_only(_REPORTS_DIR, 0o700)
    return _REPORTS_DIR


def get_reports_dir() -> Path:
    """Return the local reports directory, creating it if needed."""
    return _ensure_dir()


def _ensure_history_dir() -> Path:
    _HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    _restrict_owner_only(_HISTORY_DIR, 0o700)
    return _HISTORY_DIR


def _json_safe(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, set):
        return sorted(str(x) for x in obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, datetime):
        return obj.isoformat(timespec="milliseconds")
    return str(obj)


def atomic_write_text(path: Path, content: str) -> None:
    """Write *content* to *path* atomically via temp-file-then-rename.

    Creates parent directories if needed.  On Windows, retries the
    rename once after a short delay if the target is locked.  Cleans up
    the temp file on any failure.

    This is the **only** sanctioned way to write files that must survive
    a crash or power loss without corruption.
    """
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        try:
            Path(tmp).replace(path)
        except (FileExistsError, PermissionError):
            import time
            time.sleep(0.1)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            Path(tmp).replace(path)
        _restrict_owner_only(path, 0o600)
    except BaseException:
        try:
            Path(tmp).unlink(missing_ok=True)
        except OSError:
            pass
        raise


# Backward-compat alias (internal callers)
_atomic_write = atomic_write_text


def _history_prefix_of(name: str) -> str | None:
    """Resolve a history filename to its longest known history prefix.

    ``autonomy_trace_<ts>.md`` starts with both ``autonomy_`` and
    ``autonomy_trace_``; only the longest match identifies the artifact.
    """
    matches = [
        p.rstrip("_") for p in _AI_REPORT_HISTORY_PREFIXES if name.startswith(p)
    ]
    return max(matches, key=len) if matches else None


def _prune_history(
    prefix: str,
    suffix: str | None = None,
    max_keep: int = _MAX_HISTORY,
) -> None:
    """Delete oldest history files for a given prefix, keeping max_keep.

    Matching is prefix-exact: pruning ``autonomy`` must never consider
    ``autonomy_trace_*`` files, otherwise the run reports (which sort
    first by name) are deleted the moment enough trace files exist.
    Pruning is additionally scoped per file extension so the retention
    budget is per artifact type rather than shared across the four files
    written per run.
    """
    hdir = _ensure_history_dir()
    pattern = f"{prefix}_*{suffix}" if suffix else f"{prefix}_*"
    files = sorted(
        (f for f in hdir.glob(pattern) if _history_prefix_of(f.name) == prefix),
        key=lambda f: f.name,
    )
    while len(files) > max_keep:
        victim = files.pop(0)
        pending = victim.with_name(
            f".{victim.name}.pending-delete-{uuid.uuid4().hex}"
        )
        try:
            victim.replace(pending)
            pending.unlink(missing_ok=True)
        except FileNotFoundError:
            continue
        except OSError as exc:
            logger.warning("History pruning: cannot delete %s: %s", victim.name, exc)
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                pass
            continue


def _copy_to_history(latest_path: Path, prefix: str) -> Path | None:
    """Copy a latest_* file to history/ with timestamp."""
    if not latest_path.exists():
        return None
    hdir = _ensure_history_dir()
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    suffix = latest_path.suffix
    hist_path = hdir / f"{prefix}_{ts}{suffix}"
    try:
        shutil.copy2(str(latest_path), str(hist_path))
        _restrict_owner_only(hist_path, 0o600)
        _prune_history(prefix, suffix)
        return hist_path
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Autonomy run report
# ---------------------------------------------------------------------------

_autonomy_log_lines: list[str] = []
_autonomy_run_data: dict[str, Any] = {}

_AUTONOMY_TRACE_EVENT_TYPES = {
    "step_start",
    "plan",
    "action",
    "action_result",
    "verdict",
    "step_end",
    "terminal",
    "escalation",
    "token_usage",
    "paused",
    "resumed",
    "recording_start",
    "recording_end",
    "study_end",
    "yolo_start",
    "yolo_attempt_start",
    "yolo_attempt_end",
    "yolo_stop",
    "yolo_end",
}


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_json_safe))


def _markdown_safe(text: str) -> str:
    return str(text).replace("```", "'''")


def _json_block(value: Any) -> str:
    return json.dumps(_jsonable(value), indent=2, default=_json_safe)


def _render_autonomy_trace_markdown(run_data: dict[str, Any]) -> str:
    events = run_data.get("event_log", [])
    lines: list[str] = [
        "# Physiogazing Autonomy AI Intention And Action Trace",
        "",
        "This local report preserves privacy-safe metadata about planned tool "
        "calls, dispatched actions, results, and deterministic verdicts. "
        "Rationales, parameter values, identifiers, paths, questions, and "
        "provider error text are represented only by lengths and digests.",
        "",
    ]
    info = run_data.get("info", {})
    if info:
        lines.extend([
            "## Run Info",
            "",
            "```json",
            _json_block(info),
            "```",
            "",
        ])

    current_step = None
    for event in events:
        event_type = event.get("event_type", "")
        data = event.get("data", {})
        ts = event.get("timestamp", "")
        step = data.get("step") or data.get("step_number")

        if event_type == "step_start":
            current_step = step
            lines.extend([f"## Step {step}", "", f"- Time: `{ts}`", ""])
            continue

        if step and step != current_step:
            current_step = step
            lines.extend([f"## Step {step}", ""])

        if event_type == "plan":
            actions = data.get("planned_actions") or data.get("actions", [])
            lines.extend(["### AI Intention", ""])
            rationale_summary = data.get("rationale_summary")
            if rationale_summary:
                lines.extend([
                    "**Rationale metadata:**",
                    "",
                    "```json",
                    _json_block(rationale_summary),
                    "```",
                    "",
                ])
            lines.extend([
                "**Planned actions:**",
                "",
                "```json",
                _json_block(actions),
                "```",
                "",
            ])
        elif event_type == "action":
            name = data.get("name", "?")
            lines.extend([
                f"### Action Dispatched: `{name}`",
                "",
                "```json",
                _json_block(data.get("params_summary", {})),
                "```",
                "",
            ])
        elif event_type == "action_result":
            action = data.get("action", "?")
            lines.extend([
                f"### Action Result: `{action}`",
                "",
                f"- Success: `{bool(data.get('success'))}`",
            ])
            if data.get("message_summary"):
                lines.extend([
                    "", "**Message metadata:**", "",
                    _json_block(data["message_summary"]), "",
                ])
            if data.get("error_summary"):
                lines.extend([
                    "", "**Error metadata:**", "",
                    _json_block(data["error_summary"]), "",
                ])
        elif event_type == "verdict":
            action = data.get("action", "?")
            lines.extend([
                f"### Validator Verdict: `{action}`",
                "",
                f"- Status: `{data.get('status', '?')}`",
            ])
            if data.get("reason_summary"):
                lines.extend([
                    "", "**Reason metadata:**", "",
                    _json_block(data["reason_summary"]), "",
                ])
        elif event_type == "step_end":
            lines.extend([
                "### Step Outcome",
                "",
                f"- Outcome: `{data.get('outcome', '?')}`",
                "",
            ])
        elif event_type == "terminal":
            lines.extend([
                "## Terminal State",
                "",
                f"- Status: `{data.get('status', '?')}`",
            ])
            if data.get("reason_summary"):
                lines.extend([
                    "", "**Reason metadata:**", "",
                    _json_block(data["reason_summary"]), "",
                ])
        elif event_type == "escalation":
            lines.extend([
                "### Escalation",
                "",
                _json_block(data.get("question_summary", {})),
                "",
            ])
        elif event_type.startswith("yolo_"):
            lines.extend([
                f"### {event_type}",
                "",
                "```json",
                _json_block(data),
                "```",
                "",
            ])
        elif event_type in {"recording_start", "recording_end", "study_end"}:
            lines.extend([
                f"### {event_type}",
                "",
                "```json",
                _json_block(data),
                "```",
                "",
            ])

    result = run_data.get("result")
    if result is not None:
        lines.extend([
            "## Final Result",
            "",
            "```json",
            _json_block(result),
            "```",
            "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def autonomy_log_line(text: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    encoded = str(text or "").encode("utf-8", "replace")
    safe_line = (
        f"message_length={len(str(text or ''))} "
        f"message_sha256_12={hashlib.sha256(encoded).hexdigest()[:12]}"
    )
    with _lock:
        _autonomy_log_lines.append(f"[{ts}] {safe_line}")


def get_latest_autonomy_trace_path() -> Path:
    """Return the stable Markdown trace path for the latest autonomy run."""
    return _ensure_dir() / "latest_autonomy_trace.md"


def get_latest_autonomy_trace_jsonl_path() -> Path:
    """Return the stable structured trace path for the latest autonomy run."""
    return _ensure_dir() / "latest_autonomy_trace.jsonl"


def autonomy_run_started(run_info: dict) -> None:
    from nova_services.autonomy_runtime import _privacy_safe_trace_payload

    safe_info = _privacy_safe_trace_payload("run_info", run_info)
    with _lock:
        _autonomy_log_lines.clear()
        _autonomy_run_data.clear()
        _autonomy_run_data["started_at"] = datetime.now().isoformat()
        _autonomy_run_data["info"] = safe_info
        _autonomy_run_data["steps"] = []
        _autonomy_run_data["errors"] = []
        _autonomy_run_data["escalations"] = []
        _autonomy_run_data["event_log"] = []


def autonomy_step_recorded(step_data: dict) -> None:
    from nova_services.autonomy_runtime import _privacy_safe_trace_payload

    safe_data = _privacy_safe_trace_payload("step", step_data)
    with _lock:
        _autonomy_run_data.setdefault("steps", []).append(safe_data)


def autonomy_error_recorded(error_data: dict) -> None:
    from nova_services.autonomy_runtime import _privacy_safe_trace_payload

    safe_data = _privacy_safe_trace_payload("error", error_data)
    with _lock:
        _autonomy_run_data.setdefault("errors", []).append(safe_data)


def autonomy_event_recorded(event_type: str, data: dict | None = None) -> None:
    """Record privacy-safe autonomy metadata for post-run audit."""
    if event_type not in _AUTONOMY_TRACE_EVENT_TYPES:
        return
    try:
        from nova_services.autonomy_runtime import _privacy_safe_trace_payload

        payload = _privacy_safe_trace_payload(event_type, data or {})
    except Exception:
        payload = {"unserializable_event": True, "privacy_safe": True}
    entry = {
        "timestamp": datetime.now().isoformat(timespec="milliseconds"),
        "event_type": event_type,
        "data": payload,
    }
    with _lock:
        _autonomy_run_data.setdefault("event_log", []).append(entry)


def _render_autonomy_run_text(lines: list[str], result: dict[str, Any]) -> str:
    rendered = list(lines)
    if result:
        if rendered:
            rendered.append("")
        rendered.append("--- Result ---")
        rendered.append(f"status: {result.get('status', 'unknown')}")
        if "reason" in result:
            rendered.append(f"reason: {result.get('reason')}")
        if "steps_taken" in result:
            rendered.append(f"steps_taken: {result.get('steps_taken')}")
        if "recording_id" in result:
            rendered.append(f"recording_id: {result.get('recording_id')}")
        if "provider" in result:
            rendered.append(f"provider: {result.get('provider')}")
        if "model" in result:
            rendered.append(f"model: {result.get('model')}")
    return "\n".join(rendered).rstrip() + "\n"


def autonomy_run_finished(result: dict) -> None:
    from nova_services.autonomy_runtime import _privacy_safe_trace_payload

    safe_result = _privacy_safe_trace_payload("final_result", result)
    with _lock:
        _autonomy_run_data["finished_at"] = datetime.now().isoformat()
        _autonomy_run_data["result"] = safe_result
        lines = list(_autonomy_log_lines)
        data = dict(_autonomy_run_data)

    d = _ensure_dir()
    try:
        txt_path = d / "latest_autonomy_run.txt"
        json_path = d / "latest_autonomy_run.json"
        trace_md_path = get_latest_autonomy_trace_path()
        trace_jsonl_path = get_latest_autonomy_trace_jsonl_path()
        _atomic_write(txt_path, _render_autonomy_run_text(lines, safe_result))
        _atomic_write(
            json_path,
            json.dumps(data, indent=2, default=_json_safe) + "\n",
        )
        events = data.get("event_log", [])
        trace_jsonl = "\n".join(
            json.dumps(event, default=_json_safe)
            for event in events
        )
        _atomic_write(
            trace_jsonl_path,
            (trace_jsonl + "\n") if trace_jsonl else "",
        )
        _atomic_write(trace_md_path, _render_autonomy_trace_markdown(data))
        # Archive to history
        _copy_to_history(txt_path, "autonomy")
        _copy_to_history(json_path, "autonomy")
        _copy_to_history(trace_md_path, "autonomy_trace")
        _copy_to_history(trace_jsonl_path, "autonomy_trace")
        # Rebuild history index and error digest
        _write_history_index()
        write_error_digest()
    except Exception as exc:
        logger.warning("Failed to write autonomy report: %s", exc)


# ---------------------------------------------------------------------------
# LLM call metadata log
# ---------------------------------------------------------------------------

_llm_log_path: Path | None = None


def _message_summary(messages: list[dict] | None) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            content_length = len(content)
            block_count = 0
        elif isinstance(content, list):
            content_length = sum(
                len(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
            block_count = len(content)
        else:
            content_length = 0
            block_count = 0
        summaries.append({
            "role": str(msg.get("role", "")),
            "content_length": content_length,
            "block_count": block_count,
        })
    return summaries


def _tool_call_summary(
    tool_calls: list[dict] | None,
    *,
    allowed_tool_names: set[str] | None = None,
    allowed_argument_keys: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        name = call.get("name")
        if not name and isinstance(call.get("function"), dict):
            name = call["function"].get("name")
        name_text = str(name or "")
        if allowed_tool_names is not None and name_text in allowed_tool_names:
            entry: dict[str, Any] = {"name": name_text}
        else:
            encoded_name = name_text.encode("utf-8", "replace")
            entry = {
                "name": "unknown_tool",
                "name_length": len(name_text),
                "name_sha256_12": hashlib.sha256(encoded_name).hexdigest()[:12],
            }
        args = call.get("input") or call.get("arguments")
        if args is None and isinstance(call.get("function"), dict):
            args = call["function"].get("arguments")
        if isinstance(args, dict):
            permitted = (
                allowed_argument_keys.get(name_text, set())
                if allowed_argument_keys is not None
                else set()
            )
            known_keys = sorted(
                key
                for key in args
                if isinstance(key, str) and key in permitted
            )
            entry["argument_keys"] = known_keys
            unknown_keys = [
                str(key)
                for key in args
                if not isinstance(key, str) or key not in permitted
            ]
            if unknown_keys:
                encoded_unknown_keys = json.dumps(
                    sorted(unknown_keys),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8", "replace")
                entry["unknown_argument_key_count"] = len(unknown_keys)
                entry["unknown_argument_keys_sha256_12"] = hashlib.sha256(
                    encoded_unknown_keys
                ).hexdigest()[:12]
            try:
                encoded = json.dumps(
                    args,
                    sort_keys=True,
                    default=str,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            except (TypeError, ValueError):
                encoded = repr(type(args).__name__)
            entry["argument_hash"] = hashlib.sha256(
                encoded.encode("utf-8", errors="replace")
            ).hexdigest()[:12]
        elif isinstance(args, str):
            entry["argument_length"] = len(args)
        summaries.append(entry)
    return summaries


def _maybe_rotate_llm_log(path: Path) -> None:
    try:
        max_bytes = int(os.environ.get("PHYSIOGAZING_LLM_LOG_MAX_BYTES", _MAX_LLM_LOG_BYTES))
    except (TypeError, ValueError):
        max_bytes = _MAX_LLM_LOG_BYTES
    if max_bytes <= 0:
        return
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            _copy_to_history(path, "llm_prompts")
            path.write_text("", encoding="utf-8")
            _restrict_owner_only(path, 0o600)
            _prune_history("llm_prompts", ".jsonl")
    except OSError:
        logger.debug("Failed to rotate LLM log", exc_info=True)


def _get_llm_log_path() -> Path:
    global _llm_log_path
    if _llm_log_path is None:
        _llm_log_path = _ensure_dir() / "latest_llm_prompts.jsonl"
    return _llm_log_path


def reset_llm_log() -> None:
    """Start a fresh LLM log. Archives previous to history."""
    global _llm_log_path
    with _lock:
        d = _ensure_dir()
        _llm_log_path = d / "latest_llm_prompts.jsonl"
        # Archive previous before clearing
        if _llm_log_path.exists() and _llm_log_path.stat().st_size > 0:
            _copy_to_history(_llm_log_path, "llm_prompts")
            _prune_history("llm_prompts", ".jsonl")
        try:
            _llm_log_path.write_text("", encoding="utf-8")
            _restrict_owner_only(_llm_log_path, 0o600)
        except OSError as exc:
            logger.warning(
                "Could not truncate %s (%s): entries from the previous run "
                "remain mixed into the 'latest' LLM prompt log; downstream "
                "analysis of this file will be contaminated",
                _llm_log_path,
                exc,
            )


def log_llm_interaction(
    *,
    provider: str,
    model: str,
    system_message: str = "",
    messages: list[dict] | None = None,
    tools: list[dict] | None = None,
    response_text: str = "",
    tool_calls: list[dict] | None = None,
    usage: dict | None = None,
    wall_ms: float = 0,
    error: str | None = None,
) -> None:
    safe_wall_ms = 0.0
    if isinstance(wall_ms, (int, float)) and not isinstance(wall_ms, bool):
        try:
            numeric_wall_ms = float(wall_ms)
        except (OverflowError, TypeError, ValueError):
            pass
        else:
            if (
                math.isfinite(numeric_wall_ms)
                and 0 <= numeric_wall_ms <= 86_400_000
            ):
                safe_wall_ms = numeric_wall_ms
    allowed_tool_names = {
        str(tool.get("name", ""))
        for tool in tools or []
        if isinstance(tool, dict) and str(tool.get("name", ""))
    }
    allowed_argument_keys: dict[str, set[str]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        name = str(tool.get("name", "") or "")
        schema = tool.get("input_schema")
        if not isinstance(schema, dict) and isinstance(tool.get("function"), dict):
            name = str(tool["function"].get("name", name) or "")
            schema = tool["function"].get("parameters")
        properties = schema.get("properties") if isinstance(schema, dict) else {}
        if name and isinstance(properties, dict):
            allowed_argument_keys[name] = {
                str(key) for key in properties if isinstance(key, str)
            }
    safe_usage: dict[str, Any] = {}
    availability = (usage or {}).get("token_usage_available")
    if isinstance(availability, bool):
        safe_usage["token_usage_available"] = availability
    reason = (usage or {}).get("reason")
    if reason in {
        "codex_cli_does_not_report_token_usage",
        "provider_usage_unavailable",
    }:
        safe_usage["reason"] = reason
    for key in (
        "input_tokens", "output_tokens", "prompt_tokens",
        "completion_tokens", "total_tokens", "turns", "wall_ms",
    ):
        value = (usage or {}).get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                numeric = float(value)
            except (OverflowError, TypeError, ValueError):
                continue
            if math.isfinite(numeric) and 0 <= numeric <= 100_000_000:
                safe_usage[key] = value
    error_text = str(error or "")
    safe_error = None
    if error is not None:
        encoded_error = error_text.encode("utf-8", "replace")
        safe_error = {
            "length": len(error_text),
            "sha256_12": hashlib.sha256(encoded_error).hexdigest()[:12],
        }
    entry = {
        "ts": datetime.now().isoformat(timespec="milliseconds"),
        "provider": provider,
        "model": model,
        "system_message_length": len(system_message),
        "message_count": len(messages) if messages else 0,
        "message_summaries": _message_summary(messages),
        "tools_count": len(tools) if tools else 0,
        "tool_names": [
            str(t.get("name", ""))
            for t in tools or []
            if isinstance(t, dict)
        ],
        "response_text_length": len(response_text),
        "tool_calls": _tool_call_summary(
            tool_calls,
            allowed_tool_names=allowed_tool_names,
            allowed_argument_keys=allowed_argument_keys,
        ),
        "tool_call_count": len(tool_calls) if tool_calls else 0,
        "usage": safe_usage,
        "wall_ms": round(safe_wall_ms, 1),
        "error_summary": safe_error,
        "full_text_logged": False,
    }
    try:
        path = _get_llm_log_path()
        with _lock:
            _maybe_rotate_llm_log(path)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=_json_safe) + "\n")
            _restrict_owner_only(path, 0o600)
    except Exception as exc:
        logger.debug("Failed to log LLM interaction: %s", exc)


# ---------------------------------------------------------------------------
# Diagnostic log link
# ---------------------------------------------------------------------------

def update_diagnostic_link(diagnostic_path: Path | str) -> None:
    d = _ensure_dir()
    try:
        link = d / "latest_diagnostic.txt"
        _atomic_write(link, str(diagnostic_path))
    except OSError as exc:
        logger.warning("Failed to update diagnostic link: %s", exc)


def write_session_summary(diagnostic_path: Path | str) -> None:
    """Extract a compact session summary from a diagnostic JSONL file.

    Writes ``~/.physiogazing/reports/latest_session_summary.json`` with event
    counts, anomalies, pipeline stages visited, and error summary.
    """
    diag_path = Path(diagnostic_path)
    if not diag_path.exists():
        logger.warning(
            "Cannot write session summary; diagnostic log does not exist: %s",
            diag_path,
        )
        return

    try:
        events = []
        malformed_count = 0
        with open(diag_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    malformed_count += 1
                    continue
    except OSError as exc:
        logger.warning(
            "Cannot read diagnostic log for session summary %s: %s",
            diag_path,
            exc,
        )
        return

    if malformed_count:
        logger.warning(
            "Skipped %d malformed diagnostic JSONL line(s) while summarizing %s.",
            malformed_count,
            diag_path,
        )

    if not events:
        return

    # Count by category
    category_counts: dict[str, int] = {}
    error_events: list[dict] = []
    warn_events: list[dict] = []
    pipeline_stages: set[str] = set()
    stage_prefixes = {
        "ingest", "detection", "interpolation", "qc",
        "segments", "export", "app",
    }

    for evt in events:
        cat = evt.get("category", "")
        category_counts[cat] = category_counts.get(cat, 0) + 1

        level = evt.get("level", "")
        if level == "error":
            raw_message = str(evt.get("data", {}).get(
                "message", evt.get("data", {}).get("error", "")))
            error_events.append({
                "category": cat,
                "action": evt.get("action", ""),
                "message_length": len(raw_message),
                "message_sha256_12": hashlib.sha256(
                    raw_message.encode("utf-8", "replace")
                ).hexdigest()[:12],
            })
        elif level == "warn":
            warn_events.append({
                "category": cat,
                "action": evt.get("action", ""),
            })

        # Track pipeline stages
        prefix = cat.split(".")[0] if cat else ""
        if prefix in stage_prefixes:
            pipeline_stages.add(prefix)

    summary = {
        "diagnostic_file_name": diag_path.name,
        "total_events": len(events),
        "category_counts": dict(sorted(category_counts.items())),
        "error_count": len(error_events),
        "warning_count": len(warn_events),
        "errors": error_events[:10],
        "pipeline_stages_visited": sorted(pipeline_stages),
        "pipeline_complete": all(
            s in pipeline_stages
            for s in ("ingest", "detection", "qc", "segments")),
    }

    d = _ensure_dir()
    try:
        _atomic_write(
            d / "latest_session_summary.json",
            json.dumps(summary, indent=2, default=str) + "\n",
        )
    except Exception as exc:
        logger.warning("Failed to write session summary: %s", exc)


# ---------------------------------------------------------------------------
# History index
# ---------------------------------------------------------------------------

def _write_history_index() -> None:
    """Build HISTORY_INDEX.md summarising all historical runs."""
    hdir = _ensure_history_dir()

    # Collect autonomy JSON history files (sorted by modification time)
    autonomy_jsons = sorted(
        hdir.glob("autonomy_*.json"), key=lambda f: f.stat().st_mtime,
        reverse=True)

    lines = [
        "# Autonomy Run History",
        "",
        f"Last {len(autonomy_jsons)} runs (newest first):",
        "",
        "| # | Timestamp | Outcome | Steps | Actions | Errors | Cost | File |",
        "|---|-----------|---------|-------|---------|--------|------|------|",
    ]

    for i, jp in enumerate(autonomy_jsons[:_MAX_HISTORY], 1):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            result = data.get("result", {})
            outcome = result.get("status") or result.get("final_status", "?")
            steps = result.get("steps_taken", 0)
            n_actions = len(data.get("steps", []))
            n_errors = len(data.get("errors", []))
            raw_cost = result.get("estimated_cost_usd")
            if (
                isinstance(raw_cost, (int, float))
                and not isinstance(raw_cost, bool)
                and math.isfinite(float(raw_cost))
            ):
                cost_text = f"${float(raw_cost):.4f}"
            else:
                cost_text = "n/a"
            started = data.get("started_at", "?")[:19]
            lines.append(
                f"| {i} | {started} | {outcome} | {steps} | "
                f"{n_actions} | {n_errors} | {cost_text} | `{jp.name}` |"
            )
        except Exception:
            lines.append(f"| {i} | ? | error reading | - | - | - | - | `{jp.name}` |")

    lines.extend([
        "",
        "## History files",
        "",
        "| Type | Count | Pattern |",
        "|------|-------|---------|",
    ])
    for patterns, label, display_pattern in [
        (
            ("autonomy_*.txt", "autonomy_*.json"),
            "Autonomy runs (.txt + .json)",
            "autonomy_YYYY-MM-DD_HH-MM-SS.{txt,json}",
        ),
        (
            ("autonomy_trace_*.md", "autonomy_trace_*.jsonl"),
            "Autonomy AI traces (.md + .jsonl)",
            "autonomy_trace_YYYY-MM-DD_HH-MM-SS.{md,jsonl}",
        ),
        (
            ("llm_prompts_*.jsonl",),
            "LLM call metadata logs (.jsonl)",
            "llm_prompts_YYYY-MM-DD_HH-MM-SS.jsonl",
        ),
    ]:
        count = sum(len(list(hdir.glob(pattern))) for pattern in patterns)
        lines.append(f"| {label} | {count} | `{display_pattern}` |")

    # Performance trend (6.5): compare two most recent runs
    if len(autonomy_jsons) >= 2:
        try:
            curr_data = json.loads(autonomy_jsons[0].read_text(encoding="utf-8"))
            prev_data = json.loads(autonomy_jsons[1].read_text(encoding="utf-8"))
            curr_r = curr_data.get("result", {})
            prev_r = prev_data.get("result", {})
            curr_steps = curr_r.get("steps_taken", 0)
            prev_steps = prev_r.get("steps_taken", 0)
            curr_errs = len(curr_data.get("errors", []))
            prev_errs = len(prev_data.get("errors", []))
            trend_lines = ["", "## Trend (latest vs previous)", ""]
            trend_lines.append(f"- Steps: {prev_steps} → {curr_steps}")
            trend_lines.append(f"- Errors: {prev_errs} → {curr_errs}")
            prev_outcome = prev_r.get("status") or prev_r.get("final_status", "?")
            curr_outcome = curr_r.get("status") or curr_r.get("final_status", "?")
            trend_lines.append(
                f"- Outcome: {prev_outcome} → {curr_outcome}")
            if curr_steps > prev_steps * 2 and prev_steps > 0:
                trend_lines.append("- **WARNING**: Step count more than doubled")
            if curr_errs > prev_errs + 2:
                trend_lines.append("- **WARNING**: Error count increased significantly")
            lines.extend(trend_lines)
        except Exception as exc:
            logger.warning("Failed to compute history trend: %s", exc, exc_info=True)

    lines.extend([
        "",
        f"History directory: `{hdir}`",
        f"Max kept: {_MAX_HISTORY} per type (oldest auto-pruned)",
    ])

    try:
        _atomic_write(hdir / "HISTORY_INDEX.md", "\n".join(lines) + "\n")
    except Exception as exc:
        logger.warning("Failed to write HISTORY_INDEX.md: %s", exc, exc_info=True)


def write_error_digest() -> None:
    """Build error_digest.md grouping errors across all history runs (6.4)."""
    hdir = _ensure_history_dir()
    d = _ensure_dir()

    hist_jsons = sorted(hdir.glob("autonomy_*.json"), reverse=True)
    if not hist_jsons:
        return

    # Group errors by privacy-safe message digest across runs.
    error_index: dict[str, dict[str, Any]] = {}
    for jp in hist_jsons[:_MAX_HISTORY]:
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
            ts = data.get("started_at", "?")[:19]
            rec_summary = data.get("info", {}).get(
                "recording_id_summary", {}
            )
            if isinstance(rec_summary, dict):
                rec_id = (
                    "ref-sha256:" + str(rec_summary.get("sha256_12", "?"))
                )
            else:
                rec_id = "ref-unavailable"
            for err in data.get("errors", []):
                summary = err.get("error_summary", {})
                if not isinstance(summary, dict) or not summary.get("sha256_12"):
                    continue
                digest = str(summary["sha256_12"])
                label = (
                    f"sha256:{digest} "
                    f"(length={int(summary.get('length', 0) or 0)})"
                )
                if digest not in error_index:
                    error_index[digest] = {
                        "count": 0,
                        "first_seen": ts,
                        "last_seen": ts,
                        "recordings": set(),
                        "action": err.get("action", "?"),
                        "label": label,
                    }
                entry = error_index[digest]
                entry["count"] += 1
                entry["last_seen"] = ts
                entry["recordings"].add(rec_id)
        except Exception as exc:
            logger.warning("Failed to parse history file %s: %s", jp.name, exc)
            continue

    if not error_index:
        return

    # Sort by frequency
    sorted_errors = sorted(
        error_index.items(), key=lambda x: x[1]["count"], reverse=True)

    lines = [
        "# Error Digest",
        "",
        f"Errors across last {len(hist_jsons)} runs:",
        "",
        "| # | Count | Action | Error | First Seen | Last Seen | Recordings |",
        "|---|-------|--------|-------|------------|-----------|------------|",
    ]
    for i, (_digest, info) in enumerate(sorted_errors[:20], 1):
        recs = ", ".join(sorted(info["recordings"]))[:40]
        lines.append(
            f"| {i} | {info['count']} | {info['action']} | "
            f"{info['label']} | {info['first_seen']} | {info['last_seen']} | "
            f"{recs} |")

    lines.append("")

    try:
        _atomic_write(d / "error_digest.md", "\n".join(lines) + "\n")
    except Exception as exc:
        logger.warning("Failed to write error digest: %s", exc)


def link_latest_chat_session(study_path: str | Path | None = None) -> None:
    """Refresh the report copy from the active study or the no-study profile."""
    import tempfile

    from nova_services.ai_chat_history import _chat_dir, _is_linklike

    dest = _ensure_dir() / "latest_chat_session.json"
    tmp = None
    try:
        directory = _chat_dir(str(study_path) if study_path else None)
        candidates = [
            path for path in directory.glob("chat_*.json")
            if not _is_linklike(path) and path.is_file()
        ]
        latest = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name), default=None)
        if latest is None:
            dest.unlink(missing_ok=True)
            return
        with latest.open("rb") as source, tempfile.NamedTemporaryFile(
            mode="wb", dir=dest.parent, delete=False,
        ) as output:
            tmp = Path(output.name)
            _restrict_owner_only(tmp, 0o600)
            shutil.copyfileobj(source, output)
        os.replace(tmp, dest)
    except (OSError, ValueError):
        logger.warning("Could not refresh the chat report for the active study", exc_info=True)
        try:
            dest.unlink(missing_ok=True)
        except OSError:
            logger.error("Could not clear stale chat report", exc_info=True)
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove temporary chat report", exc_info=True)


def link_latest_autonomy_journal(study_dir: str | Path | None = None) -> None:
    """Copy most recent autonomy journal to reports directory (6.2)."""
    if not study_dir:
        return

    d = _ensure_dir()
    try:
        from nova_services.autonomy_memory import _validated_autonomy_memory_dir

        autonomy_dir = _validated_autonomy_memory_dir(study_dir)
    except (OSError, ValueError):
        logger.warning("Autonomy journal directory failed confinement checks")
        return
    mem_dir = autonomy_dir / "runs"
    if not mem_dir.exists():
        return
    is_junction = getattr(mem_dir, "is_junction", None)
    if mem_dir.is_symlink() or (callable(is_junction) and is_junction()):
        logger.warning("Autonomy journal runs directory is a link")
        return

    journals = sorted(
        mem_dir.glob("*__run.json"),
        key=lambda f: f.stat().st_mtime, reverse=True)
    if not journals:
        return

    dest = d / "latest_autonomy_journal.json"
    try:
        first = journals[0]
        first_is_junction = getattr(first, "is_junction", None)
        if first.is_symlink() or (
            callable(first_is_junction) and first_is_junction()
        ):
            return
        if first.resolve() != dest.resolve():
            shutil.copy2(str(first), str(dest))
            _restrict_owner_only(dest, 0o600)
    except Exception as exc:
        logger.warning("Failed to link autonomy journal: %s", exc)


# ---------------------------------------------------------------------------
# Local AI report privacy controls
# ---------------------------------------------------------------------------

def _display_report_path(path: Path, reports_dir: Path) -> str:
    try:
        return path.relative_to(reports_dir).as_posix()
    except ValueError:
        return path.name


def clear_ai_reports(*, include_history: bool = True) -> dict[str, Any]:
    """Delete local AI reports and derived AI history from the reports folder.

    This intentionally leaves study files, exports, diagnostic logs, support
    bundles, settings, and provider credentials alone.  Returned paths are
    relative to the reports directory so UI messages do not echo local paths.
    """
    global _llm_log_path

    reports_dir = _ensure_dir()
    targets: list[Path] = [reports_dir / name for name in _AI_REPORT_LATEST_FILES]
    if include_history:
        history_dir = _ensure_history_dir()
        for prefix in _AI_REPORT_HISTORY_PREFIXES:
            targets.extend(history_dir.glob(f"{prefix}*"))
        targets.append(history_dir / "HISTORY_INDEX.md")

    unique_targets = sorted({path.resolve(): path for path in targets}.values())
    deleted: list[str] = []
    missing: list[str] = []
    errors: list[dict[str, str]] = []

    with _lock:
        _autonomy_log_lines.clear()
        _autonomy_run_data.clear()
        _llm_log_path = None

        for target in unique_targets:
            label = _display_report_path(target, reports_dir)
            if not target.exists():
                missing.append(label)
                continue
            if not target.is_file():
                continue
            try:
                target.unlink()
                deleted.append(label)
            except OSError as exc:
                errors.append({"path": label, "error": str(exc)})

    try:
        _write_history_index()
        write_report_index()
    except Exception:
        logger.debug("Failed to refresh report indexes after clearing AI reports",
                     exc_info=True)

    return {
        "reports_dir": str(reports_dir),
        "deleted": deleted,
        "missing": missing,
        "errors": errors,
        "include_history": include_history,
    }


# ---------------------------------------------------------------------------
# Report index
# ---------------------------------------------------------------------------

def write_report_index() -> None:
    d = _ensure_dir()
    hdir = _HISTORY_DIR
    content = f"""\
# Physiogazing App Performance Reports

Auto-generated by Physiogazing. Updated after every app session.

## Latest Reports (most recent run)

| Report | Path | Format |
|--------|------|--------|
| Autonomy run log | `{d / 'latest_autonomy_run.txt'}` | Human-readable text |
| Autonomy run data | `{d / 'latest_autonomy_run.json'}` | Structured JSON |
| Autonomy metadata trace | `{d / 'latest_autonomy_trace.md'}` | Privacy-safe action/status/length-and-digest summary |
| Autonomy metadata trace data | `{d / 'latest_autonomy_trace.jsonl'}` | Structured privacy-safe event metadata JSONL |
| LLM call metadata | `{d / 'latest_llm_prompts.jsonl'}` | JSONL (no prompt/response text) |
| Diagnostic session | `{d / 'latest_diagnostic.txt'}` | Pointer to JSONL |
| Improvement plan | `{d / 'latest_improvement_plan.md'}` | Ranked issues with suggestions |
| Improvement plan data | `{d / 'latest_improvement_plan.json'}` | Structured analysis |
| Insights store | `{d / 'INSIGHTS.md'}` / `{d / 'insights.json'}` | Self-improvement insights (ranked issues) |
| Prompt revision proposals | `{d / 'prompt_revision_proposals.json'}` | Proposed prompt/rule changes |
| Autonomy journal | `{d / 'latest_autonomy_journal.json'}` | Most recent autonomy run journal |

## History (last {_MAX_HISTORY} runs)

| Report | Path |
|--------|------|
| History index | `{hdir / 'HISTORY_INDEX.md'}` |
| History directory | `{hdir}` |

The history index shows recent outcomes, steps, errors, and cost when a
versioned provider/model rate is available; otherwise cost is shown as n/a.

## How to Use

### Quick: what happened in the last run?
Read `{d / 'latest_autonomy_run.txt'}`

### Persisted autonomy metadata trace
Read `{d / 'latest_autonomy_trace.md'}` for known action names, statuses,
counters, and length/digest summaries. Planner rationale, user messages, tool
parameters/results, validator text, and provider errors are not persisted.
Use the live autonomy dialog during a run for the detailed ephemeral view.

### LLM call metadata
Read `{d / 'latest_llm_prompts.jsonl'}` for model, token, timing, message length, and tool-call summaries.

### Trends: are things getting better or worse?
Read `{hdir / 'HISTORY_INDEX.md'}`

### Full pipeline trace
Read the path in `{d / 'latest_diagnostic.txt'}`, then read that JSONL.
"""
    try:
        _atomic_write(d / "REPORT_INDEX.md", content)
    except Exception as exc:
        logger.warning("Failed to write report index: %s", exc)


# ---------------------------------------------------------------------------
# atexit flush — archive LLM log and write report index on shutdown
# ---------------------------------------------------------------------------

def _atexit_flush() -> None:
    """Archive the current LLM log to history and refresh the report index."""
    disable_atexit = os.environ.get("PHYSIOGAZING_DISABLE_REPORT_ATEXIT", "")
    if not _ATEXIT_FLUSH_ENABLED or disable_atexit.strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return
    try:
        llm_path = _get_llm_log_path()
        if llm_path.exists() and llm_path.stat().st_size > 0:
            _copy_to_history(llm_path, "llm_prompts")
    except Exception as exc:
        logger.warning(
            "Failed to archive LLM prompt log during shutdown: %s",
            exc,
            exc_info=True,
        )
    try:
        write_report_index()
    except Exception as exc:
        logger.warning(
            "Failed to refresh report index during shutdown: %s",
            exc,
            exc_info=True,
        )


atexit.register(_atexit_flush)
