"""
Self-improvement loop for vibe-coding agents.

Runs the app, exercises a feature, collects reports, and produces a
structured analysis that the coding agent can use to improve the code.

Usage (from coding agent)::

    python -m nova_services.self_improve --feature autonomy
    python -m nova_services.self_improve --feature autonomy --iterations 3
    python -m nova_services.self_improve --feature autonomy --study path/to/study.nova-study
    python -m nova_services.self_improve --list-features

The script is designed to be called BY the coding agent (not by the user).
The agent reads the output, makes code changes, and re-runs.

Enable/disable via ~/.physiogazing/self_improve_enabled flag file:

    echo enabled > ~/.physiogazing/self_improve_enabled    # enable
    rm ~/.physiogazing/self_improve_enabled                 # disable

Architecture
------------
1. Check if self-improvement is enabled
2. Launch the app in headless/test mode (or use existing reports)
3. Collect reports from ~/.physiogazing/reports/
4. Analyse reports for issues
5. Output a structured improvement plan to stdout + file
6. The coding agent reads the plan and makes changes
7. Repeat from step 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nova_services.app_metadata import profile_directory

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)

_NOVA_DIR = profile_directory()
_REPORTS_DIR = _NOVA_DIR / "reports"
_ENABLE_FLAG = _NOVA_DIR / "self_improve_enabled"
_PLAN_PATH = _REPORTS_DIR / "latest_improvement_plan.md"
_PLAN_JSON = _REPORTS_DIR / "latest_improvement_plan.json"
_BATCH_RUN_JSON = _REPORTS_DIR / "latest_headless_all_results.json"
_BATCH_LLM_JSONL = _REPORTS_DIR / "latest_headless_all_llm_prompts.jsonl"


def is_enabled() -> bool:
    """Check if self-improvement loop is enabled."""
    return _ENABLE_FLAG.exists()


def enable() -> None:
    """Enable self-improvement loop."""
    _NOVA_DIR.mkdir(parents=True, exist_ok=True)
    _ENABLE_FLAG.write_text("enabled", encoding="utf-8")


def disable() -> None:
    """Disable self-improvement loop."""
    try:
        _ENABLE_FLAG.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(
            f"Could not remove the self-improvement enable flag at "
            f"{_ENABLE_FLAG}: {exc}. The autonomous loop is STILL ENABLED; "
            "remove the file manually."
        ) from exc


# ---------------------------------------------------------------------------
# Report collection
# ---------------------------------------------------------------------------

def collect_latest_reports() -> dict[str, Any]:
    """Read all available reports and return structured data."""
    reports: dict[str, Any] = {"collected_at": datetime.now(timezone.utc).isoformat()}

    # Autonomy run
    txt_path = _REPORTS_DIR / "latest_autonomy_run.txt"
    if txt_path.exists():
        reports["autonomy_log"] = txt_path.read_text(encoding="utf-8")
    json_path = _REPORTS_DIR / "latest_autonomy_run.json"
    if json_path.exists():
        try:
            reports["autonomy_data"] = json.loads(
                json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            reports["autonomy_data_error"] = "corrupt JSON"
    if _BATCH_RUN_JSON.exists():
        try:
            reports["headless_all_results"] = json.loads(
                _BATCH_RUN_JSON.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError:
            reports["headless_all_results_error"] = "corrupt JSON"

    # LLM prompts
    llm_path = _REPORTS_DIR / "latest_llm_prompts.jsonl"
    if llm_path.exists():
        try:
            reports["llm_interactions"] = _read_jsonl_file(llm_path)
        except Exception as exc:
            logger.warning("Failed to parse LLM prompts: %s", exc, exc_info=True)
            reports["llm_interactions_error"] = f"parse failed: {exc}"
    if _BATCH_LLM_JSONL.exists():
        try:
            reports["batch_llm_interactions"] = _read_jsonl_file(_BATCH_LLM_JSONL)
        except Exception as exc:
            logger.warning(
                "Failed to parse batch LLM prompts: %s", exc, exc_info=True,
            )
            reports["batch_llm_interactions_error"] = f"parse failed: {exc}"

    # Diagnostic log
    diag_link = _REPORTS_DIR / "latest_diagnostic.txt"
    if diag_link.exists():
        diag_path = Path(diag_link.read_text(encoding="utf-8").strip())
        if diag_path.exists():
            reports["diagnostic_path"] = str(diag_path)
            try:
                with open(diag_path, encoding="utf-8") as f:
                    events = [json.loads(line) for line in f if line.strip()]
                reports["diagnostic_event_count"] = len(events)
                reports["diagnostic_errors"] = [
                    e for e in events if e.get("level") == "error"]
                reports["diagnostic_warnings"] = [
                    e for e in events if e.get("level") == "warn"]
            except Exception as exc:
                logger.warning("Failed to parse diagnostic log: %s", exc, exc_info=True)
                reports["diagnostic_error"] = f"parse failed: {exc}"

    # History
    hist_idx = _REPORTS_DIR / "history" / "HISTORY_INDEX.md"
    if hist_idx.exists():
        reports["history_index"] = hist_idx.read_text(encoding="utf-8")

    return reports


def _read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    return rows


def _has_collected_reports(reports: dict[str, Any]) -> bool:
    """Return True when any self-improvement input was actually collected."""
    if reports.get("autonomy_log") or reports.get("autonomy_data"):
        return True
    if reports.get("headless_all_results"):
        return True
    if reports.get("llm_interactions"):
        return True
    if reports.get("diagnostic_path") and reports.get("diagnostic_event_count", 0) > 0:
        return True
    if reports.get("diagnostic_errors") or reports.get("diagnostic_warnings"):
        return True
    if reports.get("history_index"):
        return True
    return False


def _is_credential_failure(reason: Any) -> bool:
    text = str(reason or "").lower()
    return (
        ("api key" in text and ("auth token" in text or "oauth" in text))
        or "no api key" in text
        or "no auth token" in text
        or "no oauth token" in text
    )


def _is_provider_auth_failure(reason: Any) -> bool:
    """Return True when provider auth/scopes make retries non-actionable."""
    text = str(reason or "").lower()
    markers = (
        "missing scopes",
        "model.request",
        "insufficient permissions",
        "oauth bearer token",
        "401",
        "unauthorized",
    )
    return _is_credential_failure(text) or any(marker in text for marker in markers)


def _is_provider_rate_limit(reason: Any) -> bool:
    """Return True for provider rate-limit messages."""
    text = str(reason or "").lower()
    markers = (
        "rate limit",
        "rate_limit",
        "too many requests",
        "429",
        "usage limit",
        "purchase more credits",
        "try again at",
    )
    return any(marker in text for marker in markers)


def _is_expected_terminal_block(reason: Any) -> bool:
    """Return True for intentional human-input blockers in headless runs."""
    text = str(reason or "").lower()
    markers = (
        "no segment definitions",
        "study-wide signal selection has no signals available",
        "no signals are selected for analysis",
    )
    return any(marker in text for marker in markers)


def _reports_have_provider_rate_limit(reports: dict[str, Any]) -> bool:
    """Return True when diagnostic/LLM logs show provider rate limiting."""
    for err in reports.get("diagnostic_errors", []) or []:
        data = err.get("data", {}) if isinstance(err, dict) else {}
        msg = data.get("message") or data.get("error") or data.get("detail") or data
        if _is_provider_rate_limit(msg):
            return True

    for interaction in reports.get("llm_interactions", []) or []:
        if _is_provider_rate_limit(interaction.get("error", "")):
            return True

    return _is_provider_rate_limit(reports.get("autonomy_log", ""))


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

def _analyse_cross_run_regression(
    history_dir: Path,
) -> list[dict[str, Any]]:
    """Compare two most recent history runs and flag regressions (2.1)."""
    issues: list[dict[str, Any]] = []
    hist_jsons = sorted(
        history_dir.glob("autonomy_*.json"),
        key=lambda f: f.stat().st_mtime, reverse=True)
    if len(hist_jsons) < 2:
        return issues

    try:
        curr = json.loads(hist_jsons[0].read_text(encoding="utf-8"))
        prev = json.loads(hist_jsons[1].read_text(encoding="utf-8"))
    except Exception:
        logger.warning("Failed to parse run history JSON for regression detection")
        return issues

    curr_r = curr.get("result", {})
    prev_r = prev.get("result", {})

    # Outcome regression: was success, now failed
    prev_status = prev_r.get("status", "")
    curr_status = curr_r.get("status", "")
    if prev_status == "success" and curr_status in ("failed", "budget_exhausted"):
        issues.append({
            "severity": "HIGH",
            "category": "regression",
            "title": f"Regression: {prev_status} ->{curr_status}",
            "detail": (
                f"Previous run succeeded but current run {curr_status}. "
                f"Reason: {curr_r.get('reason', '?')}"),
            "suggestion": "A recent code change likely broke something. "
                          "Check git log for changes between runs.",
        })

    # Error count regression
    curr_errs = len(curr.get("errors", []))
    prev_errs = len(prev.get("errors", []))
    if curr_errs > prev_errs and curr_errs - prev_errs >= 2:
        issues.append({
            "severity": "MEDIUM",
            "category": "regression",
            "title": f"Error count increased: {prev_errs} ->{curr_errs}",
            "detail": "More errors in latest run than previous.",
            "suggestion": "Check the new errors in latest_autonomy_run.json.",
        })

    # Step count regression (significantly more steps for same outcome)
    # Suppress if the agent used detection tuning tools — extra steps
    # are justified when the agent is doing meaningful work.
    curr_steps = curr_r.get("steps_taken", 0)
    prev_steps = prev_r.get("steps_taken", 0)
    _tuning_actions = {
        "set_detection_threshold", "set_detection_method",
        "set_detection_window", "set_interpolation_method",
    }
    # Check LLM prompt log for tuning tool usage (more reliable
    # than autonomy JSON steps which may lack action names)
    curr_actions: set[str] = set()
    llm_jsons = sorted(
        history_dir.glob("llm_prompts_*.jsonl"),
        key=lambda f: f.stat().st_mtime, reverse=True)
    if llm_jsons:
        try:
            with open(llm_jsons[0], encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    for tc in d.get("tool_calls", []):
                        name = tc.get("name", "")
                        if name:
                            curr_actions.add(name)
        except Exception:
            logger.warning("Failed to extract actions from LLM prompts for regression analysis")
    used_tuning = bool(curr_actions & _tuning_actions)

    if (prev_steps > 0 and curr_steps > prev_steps * 2
            and curr_status == prev_status and not used_tuning):
        issues.append({
            "severity": "LOW",
            "category": "regression",
            "title": f"Step count doubled: {prev_steps} ->{curr_steps}",
            "detail": "The agent needed significantly more steps for the same outcome.",
            "suggestion": "Check if the planner is making less efficient decisions.",
        })

    # Token efficiency regression (compare via LLM prompt history)
    llm_jsons = sorted(
        history_dir.glob("llm_prompts_*.jsonl"),
        key=lambda f: f.stat().st_mtime, reverse=True)
    if len(llm_jsons) >= 2:
        try:
            def _sum_tokens(path: Path) -> tuple[int, int]:
                total_in, total_out = 0, 0
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        d = json.loads(line)
                        u = d.get("usage", {})
                        total_in += u.get("input_tokens", 0)
                        total_out += u.get("output_tokens", 0)
                return total_in, total_out

            curr_in, _ = _sum_tokens(llm_jsons[0])
            prev_in, _ = _sum_tokens(llm_jsons[1])
            if prev_in > 0 and curr_in > prev_in * 2 and not used_tuning:
                issues.append({
                    "severity": "MEDIUM",
                    "category": "regression",
                    "title": (
                        f"Token usage doubled: "
                        f"{prev_in:,} ->{curr_in:,} input tokens"),
                    "detail": "Input token usage increased significantly.",
                    "suggestion": "Check if the observation or conversation "
                                  "history grew. Consider compacting.",
                })
        except Exception:
            logger.warning("Failed to analyse token growth between runs")

    return issues


def _analyse_prompt_content(
    llm_interactions: list[dict[str, Any]],
    *,
    check_tool_coverage: bool = True,
) -> list[dict[str, Any]]:
    """Analyse LLM prompt content for patterns indicating issues (2.2)."""
    issues: list[dict[str, Any]] = []
    if not llm_interactions:
        return issues

    # Check system message growth
    sys_msg_sizes = []
    for interaction in llm_interactions:
        # Current privacy-safe reports store only the length. Retain support
        # for older local logs without requiring or reintroducing prompt text.
        recorded_length = interaction.get("system_message_length")
        if (
            isinstance(recorded_length, int)
            and not isinstance(recorded_length, bool)
            and recorded_length >= 0
        ):
            sys_msg_sizes.append(recorded_length)
            continue
        legacy_message = interaction.get("system_message", "")
        if isinstance(legacy_message, str) and legacy_message:
            sys_msg_sizes.append(len(legacy_message))

    if len(sys_msg_sizes) >= 2:
        first = sys_msg_sizes[0]
        last = sys_msg_sizes[-1]
        if last > first * 2 and last > 5000:
            issues.append({
                "severity": "MEDIUM",
                "category": "prompt_bloat",
                "title": f"System message grew {first} ->{last} chars",
                "detail": "System prompt is growing across turns, wasting tokens.",
                "suggestion": "Check llm_prompt_builder.py for unbounded "
                              "content accumulation.",
            })

    # Check for repeated tool call failures (same action + same error)
    tool_failures: dict[str, int] = {}
    for interaction in llm_interactions:
        for tc in interaction.get("tool_calls", []):
            if tc.get("error"):
                key = f"{tc.get('name', '?')}: {tc.get('error', '')[:60]}"
                tool_failures[key] = tool_failures.get(key, 0) + 1

    for key, count in tool_failures.items():
        if count >= 3:
            issues.append({
                "severity": "HIGH",
                "category": "stuck_loop",
                "title": f"Tool call failed {count}x: {key[:60]}",
                "detail": f"Same tool call error repeated {count} times.",
                "suggestion": "The agent is retrying a failing action. "
                              "Fix the underlying tool or improve error handling.",
            })

    # Check for stuck planning loops (same action+params repeated)
    action_sequences: list[str] = []
    for interaction in llm_interactions:
        for tc in interaction.get("tool_calls", []):
            name = tc.get("name", "")
            # Tool calls may use "arguments" (OpenAI) or "input" (Anthropic).
            # Prompt reports intentionally redact values; when only keys are
            # available, do not treat repeated parameterised calls as identical.
            raw_args = tc.get("arguments")
            if raw_args is None:
                raw_args = tc.get("input")
            try:
                if raw_args is not None:
                    args = json.dumps(raw_args, sort_keys=True, default=str)
                elif tc.get("argument_hash"):
                    args = f"hash:{tc.get('argument_hash')}"
                elif tc.get("argument_keys"):
                    args = f"redacted_args:{len(action_sequences)}"
                else:
                    args = "{}"
            except (TypeError, ValueError):
                args = "{}"
            action_sequences.append(f"{name}({args})")

    # Detect consecutive repeats (4+ identical action+params in a row)
    if len(action_sequences) >= 4:
        for i in range(len(action_sequences) - 3):
            window = action_sequences[i:i + 4]
            if len(set(window)) == 1:
                issues.append({
                    "severity": "HIGH",
                    "category": "stuck_loop",
                    "title": f"Stuck: {window[0][:50]} repeated 4+ times",
                    "detail": "Agent is planning the same action with same "
                              "params in consecutive turns.",
                    "suggestion": "The planner is stuck. Check if the "
                                  "observation changes after this action.",
                })
                break  # Report once

    # Check for observation bloat (system message growing too large)
    if len(sys_msg_sizes) >= 2:
        max_sys = max(sys_msg_sizes)
        if max_sys > 20000:
            issues.append({
                "severity": "MEDIUM",
                "category": "observation_bloat",
                "title": f"System message peaked at {max_sys:,} chars",
                "detail": (
                    "Large system messages waste input tokens. "
                    f"Min was {min(sys_msg_sizes):,}, max was {max_sys:,}."),
                "suggestion": "Check observation builder for verbose fields "
                              "(detection_burden, qc_flags). Consider summarizing "
                              "per-signal stats instead of dumping all 27 signals.",
            })

    # Check for wasted steps (empty plans that burn tokens)
    empty_plan_count = sum(
        1 for i in llm_interactions if not i.get("tool_calls"))
    if empty_plan_count >= 3:
        total = len(llm_interactions)
        pct = 100 * empty_plan_count // total
        issues.append({
            "severity": "MEDIUM" if pct < 30 else "HIGH",
            "category": "wasted_steps",
            "title": f"{empty_plan_count}/{total} steps had no tool calls ({pct}%)",
            "detail": "Empty plans still cost input tokens for the full "
                      "system message + conversation history.",
            "suggestion": "If the planner returns empty plans, it may be "
                          "confused by the system prompt. Check headless "
                          "directive clarity and pipeline ordering.",
        })

    if check_tool_coverage:
        # Check for unused tools (tools defined but never invoked)
        used_tools = {
            tc.get("name") for i in llm_interactions
            for tc in i.get("tool_calls", [])
        }
        try:
            from nova_services.autonomy_runtime import AUTONOMY_TOOL_DEFINITIONS
            defined = {t["name"] for t in AUTONOMY_TOOL_DEFINITIONS}
            core_coverage_tools = {
                "observe_state",
                "run_detection",
                "run_qc",
                "set_signal_review",
                "compute_segments",
            } & defined
            never_used = core_coverage_tools - used_tools
            if len(never_used) > len(core_coverage_tools) * 0.6:
                issues.append({
                    "severity": "LOW",
                    "category": "tool_coverage",
                    "title": (
                        f"{len(never_used)}/{len(core_coverage_tools)} "
                        "core tools never called"
                    ),
                    "detail": f"Unused: {', '.join(sorted(never_used)[:8])}",
                    "unused_tools": sorted(never_used),
                    "suggestion": (
                        "The agent may not be exercising the full core workflow. "
                        "Optional context-specific tools such as Tier 1, source "
                        "alignment, segment loading, and detection tuning are "
                        "not counted here unless a separate issue shows they "
                        "were needed."
                    ),
                })
        except ImportError:
            pass

    return issues


def _analyse_segment_source(
    reports: dict[str, Any],
) -> list[dict[str, Any]]:
    """Analyse segment source configuration from the autonomy run report (2.5).

    Checks:
    - Whether segment_source_config was set
    - Whether source_delays were configured for multi-device sessions
    - Whether segments were actually computed
    """
    issues: list[dict[str, Any]] = []

    run_data = reports.get("autonomy_run_json")
    if not isinstance(run_data, dict):
        return issues

    result = run_data.get("result", {})
    if not isinstance(result, dict):
        return issues

    n_defs = result.get("n_segment_defs", 0)
    n_results = result.get("n_segment_results", 0)
    src_cfg = result.get("segment_source_config")

    # Check if segments were defined but not computed
    if n_defs > 0 and n_results == 0:
        issues.append({
            "severity": "HIGH",
            "category": "segments",
            "title": f"{n_defs} segment(s) defined but never computed",
            "detail": (
                "Segment definitions were loaded but compute_segments "
                "was never called. Results cannot be exported."
            ),
            "suggestion": "Call compute_segments after loading segment definitions.",
        })

    # Check for multi-device sessions without source_delays
    if src_cfg and isinstance(src_cfg, dict):
        source_type = src_cfg.get("source_type", "manual")
        delays = src_cfg.get("source_delays", {})
        ref_tag = src_cfg.get("reference_source_tag", "")

        if source_type != "manual" and not ref_tag:
            issues.append({
                "severity": "MEDIUM",
                "category": "segments",
                "title": "Segment source selected without reference device",
                "detail": (
                    f"source_type='{source_type}' but reference_source_tag "
                    f"is empty. Cross-device alignment requires a reference."
                ),
                "suggestion": (
                    "Call set_segment_source with reference_source_tag "
                    "matching the device that defines segment timing."
                ),
            })

        if delays:
            issues.append({
                "severity": "LOW",
                "category": "segments",
                "title": "Cross-device source delays configured",
                "detail": (
                    f"Source delays active: {delays}. "
                    f"Reference device: '{ref_tag}'."
                ),
                "suggestion": "Verify delays are correct by checking marker alignment.",
            })

    return issues


def _analyse_autonomy_run_warnings(
    reports: dict[str, Any],
) -> list[dict[str, Any]]:
    """Surface structured warnings written by headless/eval runs."""
    issues: list[dict[str, Any]] = []
    run_data = reports.get("autonomy_data", {})
    if not isinstance(run_data, dict):
        return issues
    warnings = run_data.get("warnings", [])
    if not isinstance(warnings, list):
        return issues

    stat_warnings = [
        item for item in warnings
        if isinstance(item, dict)
        and item.get("category") == "statistical_recovery"
    ]
    if stat_warnings:
        fail_count = sum(int(item.get("fail_count") or 0) for item in stat_warnings)
        total_count = sum(int(item.get("total_count") or 0) for item in stat_warnings)
        scenarios = [
            str(item.get("scenario", "")).strip()
            for item in stat_warnings
            if str(item.get("scenario", "")).strip()
        ]
        first = stat_warnings[0]
        examples = first.get("failed_examples") or []
        example_text = ""
        if isinstance(examples, list) and examples:
            first_example = examples[0]
            if isinstance(first_example, dict):
                example_text = (
                    f" Example: {first_example.get('column', '?')} "
                    f"ref={first_example.get('ref')} "
                    f"agent={first_example.get('agent')}."
                )
        issues.append({
            "severity": "HIGH",
            "category": "evaluation",
            "title": (
                "Eval scenarios passed detection but failed statistical recovery"
            ),
            "detail": (
                f"{fail_count}/{total_count} stat-recovery metric comparison(s) "
                f"failed across {len(stat_warnings)} scenario(s): "
                f"{', '.join(scenarios) or 'unknown'}."
                f"{example_text}"
            ),
            "suggestion": (
                "Inspect latest_autonomy_run.json and reconcile the statistical "
                "reference/QC conventions before treating the eval run as fully "
                "clean."
            ),
        })

    return issues


def _analyse_tier1_events(
    reports: dict[str, Any],
) -> list[dict[str, Any]]:
    """Analyse tier1.* diagnostic events for fallbacks, errors, and silent skips.

    Tier 1 raw signal processing emits structured events at every decision
    branch (fallback chain, NaN gates, refinement collisions, edge-peak
    rejection, memory cap).  This analyser surfaces them so the
    improvement plan can flag recurring problems with detection quality
    or configuration choices.
    """
    issues: list[dict[str, Any]] = []
    diag_path = reports.get("diagnostic_path")
    if not diag_path:
        return issues

    p = Path(diag_path)
    if not p.exists():
        return issues

    # Aggregate counts per (action, level)
    counts: dict[tuple[str, str], int] = {}
    respbelt_failed_signals: set[str] = set()
    nk2_fallback_signals: set[str] = set()
    failed_signals: set[str] = set()
    non_uniform_signals: set[str] = set()
    implausible_fs_signals: set[str] = set()
    empty_result_signals: set[str] = set()
    empty_result_reasons: list[str] = []
    nk2_fallback_reasons: list[str] = []
    branch_chosen_counts: dict[str, int] = {}
    high_gated_sessions: int = 0
    depth_signal_failures: int = 0
    sigh_totals: list[int] = []
    memory_cap_signals: set[str] = set()
    edge_peaks_rejected_total: int = 0

    corrupt_lines = 0
    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    corrupt_lines += 1
                    continue
                cat = evt.get("category", "")
                if not cat.startswith("tier1."):
                    continue
                action = evt.get("action", "")
                level = evt.get("level", "info")
                key = (action, level)
                counts[key] = counts.get(key, 0) + 1
                data = evt.get("data", {}) or {}
                sig_id = data.get("signal_id", "")
                if action == "respbelt_failed":
                    if sig_id:
                        respbelt_failed_signals.add(sig_id)
                    reason = data.get("reason") or data.get("error")
                    if reason:
                        nk2_fallback_reasons.append(f"respbelt: {reason}")
                elif action == "nk2_fallback":
                    if sig_id:
                        nk2_fallback_signals.add(sig_id)
                    reason = data.get("reason") or data.get("error")
                    if reason:
                        nk2_fallback_reasons.append(f"nk2: {reason}")
                elif action in ("channel_failed", "detection.error"):
                    if sig_id:
                        failed_signals.add(sig_id)
                elif action == "non_uniform_sampling":
                    if sig_id:
                        non_uniform_signals.add(sig_id)
                elif action == "implausible_fs":
                    if sig_id:
                        implausible_fs_signals.add(sig_id)
                elif action == "empty_result":
                    if sig_id:
                        empty_result_signals.add(sig_id)
                    reason = data.get("reason")
                    if reason:
                        empty_result_reasons.append(str(reason))
                elif action == "branch_chosen":
                    b = str(data.get("branch", "unknown"))
                    branch_chosen_counts[b] = branch_chosen_counts.get(b, 0) + 1
                elif action == "memory_cap_exceeded":
                    if sig_id:
                        memory_cap_signals.add(sig_id)
                elif action == "edge_peaks_rejected":
                    edge_peaks_rejected_total += int(
                        data.get("n_dropped_at_edge", 1)
                    )
                # Respbelt-internal events (Batch R).
                elif action == "respbelt.windows.summary":
                    if float(data.get("fraction_gated") or 0.0) > 0.5:
                        high_gated_sessions += 1
                elif action == "respbelt.depth_signal.failed":
                    depth_signal_failures += 1
                elif action == "respbelt.sigh.session_summary":
                    sigh_totals.append(int(data.get("n_sighs") or 0))
    except OSError:
        logger.warning("Failed to read diagnostic JSONL for tier1 event analysis")
        return issues

    if corrupt_lines:
        logger.warning(
            "Skipped %d corrupt JSONL line(s) in %s; tier1 event counts "
            "below are undercounted.",
            corrupt_lines,
            p,
        )
        issues.append({
            "severity": "LOW",
            "category": "diagnostics",
            "title": f"Diagnostic JSONL contains {corrupt_lines} corrupt line(s)",
            "detail": (
                f"{corrupt_lines} line(s) in {p} could not be parsed as JSON "
                "and were skipped; tier1 event analysis is undercounted."
            ),
            "suggestion": (
                "Check for concurrent writers or truncation of the "
                "diagnostic log (e.g. a crash mid-flush)."
            ),
        })

    if failed_signals:
        issues.append({
            "severity": "HIGH",
            "category": "tier1",
            "title": f"Tier 1 detection failed for {len(failed_signals)} channel(s)",
            "detail": (
                f"Channels: {sorted(failed_signals)[:8]}.  "
                f"See tier1.*.detection.error / tier1.*.channel_failed events "
                f"in the diagnostic log for full exception traces."
            ),
            "suggestion": (
                "Investigate per-channel exceptions.  Common causes: signal "
                "fs below NeuroKit2 minimum (6 Hz for resp), corrupt data, "
                "or memory cap exceeded for very long ECG."
            ),
        })

    if respbelt_failed_signals:
        issues.append({
            "severity": "MEDIUM",
            "category": "tier1",
            "title": (
                f"respbelt primary path failed on "
                f"{len(respbelt_failed_signals)} channel(s)"
            ),
            "detail": (
                f"Channels: {sorted(respbelt_failed_signals)[:8]}.  "
                f"Reasons: {sorted(set(r for r in nk2_fallback_reasons if r.startswith('respbelt')))[:5]}."
            ),
            "suggestion": (
                "Inspect tier1.resp.respbelt_failed payloads.  Common causes: "
                "very short signal, incompatible fs, or a numerical error in "
                "the respbelt estimator.  Falls through to NK2/scipy_legacy."
            ),
        })

    if nk2_fallback_signals:
        issues.append({
            "severity": "MEDIUM",
            "category": "tier1",
            "title": (
                f"NeuroKit2 fallback to scipy_legacy on "
                f"{len(nk2_fallback_signals)} channel(s)"
            ),
            "detail": (
                f"Channels: {sorted(nk2_fallback_signals)[:8]}.  "
                f"Reasons: {sorted(set(r for r in nk2_fallback_reasons if r.startswith('nk2')))[:5]}."
            ),
            "suggestion": (
                "If systematic, extend recording length, raise fs above NK2 "
                "minimum (6 Hz for resp), or audit the upstream data loader."
            ),
        })

    if implausible_fs_signals:
        issues.append({
            "severity": "HIGH",
            "category": "tier1",
            "title": (
                f"Implausible fs on {len(implausible_fs_signals)} respiratory channel(s)"
            ),
            "detail": (
                f"Channels: {sorted(implausible_fs_signals)[:8]}.  fs value "
                f"is outside [1, 200] Hz -- likely bad metadata from the "
                f"source file."
            ),
            "suggestion": (
                "Audit the data loader / source-specific parser.  See "
                "tier1.resp.implausible_fs event payload for the reported fs."
            ),
        })

    if empty_result_signals:
        issues.append({
            "severity": "HIGH",
            "category": "tier1",
            "title": (
                f"Empty respiratory detection result on "
                f"{len(empty_result_signals)} channel(s)"
            ),
            "detail": (
                f"Channels: {sorted(empty_result_signals)[:8]}.  "
                f"Reasons: {sorted(set(empty_result_reasons))[:5]}.  "
                f"No breaths were detected -- the pipeline completed but the "
                f"result is scientifically empty."
            ),
            "suggestion": (
                "Check signal quality (insufficient_finite_data, flatline) or "
                "peak-detection thresholds (peak_prominence_fraction too high)."
            ),
        })

    if memory_cap_signals:
        issues.append({
            "severity": "HIGH",
            "category": "tier1",
            "title": (
                f"Memory cap exceeded on {len(memory_cap_signals)} channel(s)"
            ),
            "detail": f"Channels: {sorted(memory_cap_signals)[:8]}.",
            "suggestion": (
                "Raise ChunkedProcessingConfig.max_ecg_load_mb or enable "
                "chunked processing for very long recordings."
            ),
        })

    if high_gated_sessions >= 1:
        issues.append({
            "severity": "MEDIUM",
            "category": "tier1",
            "title": (
                f"Respbelt gated > 50% of windows on {high_gated_sessions} "
                f"recording(s)"
            ),
            "detail": (
                "respbelt.windows.summary events indicate more than half of "
                "analysis windows fell below the confidence threshold -- "
                "SQI across the recording is marginal and fused RR / depth "
                "/ RVT outputs will be mostly NaN."
            ),
            "suggestion": (
                "Audit the signal quality (motion, flatline, clipping) or "
                "review confidence_threshold / sqi_threshold settings."
            ),
        })

    if depth_signal_failures >= 1:
        issues.append({
            "severity": "MEDIUM",
            "category": "tier1",
            "title": (
                f"Depth-signal preprocessing failed on "
                f"{depth_signal_failures} channel(s)"
            ),
            "detail": (
                "Batch K separate depth-signal path failed to produce a "
                "length-matching signal.  Amplitudes fell back to the rate "
                "signal -- scientific impact depends on how strongly the "
                "depth-band filter differs."
            ),
            "suggestion": (
                "Verify depth_filter_low_hz < depth_filter_high_hz, and that "
                "signal length is sufficient for the filter padding."
            ),
        })

    if non_uniform_signals:
        issues.append({
            "severity": "HIGH",
            "category": "tier1",
            "title": (
                f"Non-uniform x_time_sec on {len(non_uniform_signals)} ECG channel(s)"
            ),
            "detail": (
                f"Channels: {sorted(non_uniform_signals)[:8]}.  R-peak times "
                f"may be incorrect because NeuroKit2 ecg_peaks assumes uniform "
                f"sampling."
            ),
            "suggestion": (
                "Resample signals to a uniform grid before Tier 1 ingest, or "
                "reject the recording.  See tier1.ecg.non_uniform_sampling "
                "event payload for the actual dt range."
            ),
        })

    # Branch-chosen distribution: when respbelt is enabled but
    # primary_chosen_frac < 0.3, the cohort is systematically falling
    # back to NK2/scipy_legacy and the user should be made aware
    # (Batch CC -- previously aggregated but never surfaced).
    if branch_chosen_counts:
        total_branches = sum(branch_chosen_counts.values())
        respbelt_n = branch_chosen_counts.get("respbelt_primary", 0)
        primary_frac = respbelt_n / total_branches if total_branches > 0 else 0.0
        if total_branches >= 4 and primary_frac < 0.3:
            issues.append({
                "severity": "MEDIUM",
                "category": "tier1",
                "title": (
                    f"respbelt primary path selected on only "
                    f"{respbelt_n}/{total_branches} channels "
                    f"({primary_frac:.0%})"
                ),
                "detail": (
                    "Most respiratory channels in this run skipped or "
                    "fell out of the respbelt primary path.  Branch "
                    f"distribution: {dict(sorted(branch_chosen_counts.items()))}"
                ),
                "suggestion": (
                    "Inspect tier1.resp.branch_chosen events.  Common "
                    "causes: respbelt_enabled=False, signal too short "
                    "(<5 s), or systematic respbelt failures (see "
                    "tier1.resp.respbelt_failed payloads)."
                ),
            })

    # Edge-peak rejection rate (Batch CC).  When edge-peak rejection
    # fires hundreds of times across a session, peak detection is
    # likely working at the noise floor.
    if edge_peaks_rejected_total >= 50:
        issues.append({
            "severity": "LOW",
            "category": "tier1",
            "title": (
                f"{edge_peaks_rejected_total} peaks rejected at signal "
                f"edges across this session"
            ),
            "detail": (
                "tier1.*.edge_peaks_rejected events fired frequently.  "
                "Edge-peak rejection is a defensive guard against "
                "boundary artifacts; high counts may indicate the "
                "guard band is too aggressive or that detection runs "
                "near the noise floor."
            ),
            "suggestion": (
                "Inspect ECGProcessingConfig.refinement_half_window_"
                "samples or audit signal SNR for affected channels."
            ),
        })

    # Surface high-rate WARN/ERROR events (>= 5 occurrences)
    for (action, level), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if level in ("warn", "error") and n >= 5:
            issues.append({
                "severity": "LOW" if level == "warn" else "MEDIUM",
                "category": "tier1",
                "title": f"Tier 1 event '{action}' occurred {n} times at level={level}",
                "detail": (
                    f"Repeated tier1.{action} events suggest a systematic "
                    f"issue worth investigating in the source code or config."
                ),
                "suggestion": "Inspect diagnostic JSONL for the per-event payload.",
            })

    return issues


def _analyse_golden_regressions(
    reports: dict[str, Any],
) -> list[dict[str, Any]]:
    """Surface ``regression.session_diff`` events as HIGH-severity issues.

    ``diagnostic_recorder.compare_to_golden`` emits one event per run
    when a golden baseline exists for the current data hash.  Those
    events were previously written to the log but never reported in
    the improvement plan, so regressions went unnoticed.  This reads
    them back and adds one issue per regressing metric.
    """
    issues: list[dict[str, Any]] = []
    diag_path = reports.get("diagnostic_path")
    if not diag_path:
        return issues
    p = Path(diag_path)
    if not p.exists():
        return issues

    try:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                evt = json.loads(line)
                if evt.get("category") != "regression.session_diff":
                    continue
                data = evt.get("data", {}) or {}
                baseline = data.get("baseline_session", "?")
                data_hash = data.get("data_hash", "?")
                metric_diffs = data.get("metric_diffs") or []
                for diff in metric_diffs:
                    sig = diff.get("signal_id", "?")
                    metric = diff.get("metric", "?")
                    before = diff.get("baseline_value")
                    after = diff.get("current_value")
                    change = diff.get("change_pct")
                    issues.append({
                        "severity": "HIGH",
                        "category": "regression",
                        "title": (
                            f"Regression vs golden baseline: "
                            f"{sig} {metric} changed by {change}%"
                        ),
                        "detail": (
                            f"Baseline {baseline} (hash {data_hash}): "
                            f"{metric}={before}. "
                            f"Current run: {metric}={after}."
                        ),
                        "suggestion": (
                            "A metric drifted relative to a golden run "
                            "on the same input. Check recent changes to "
                            "detection/QC/segment code; if the new value "
                            "is correct, re-mark the golden with "
                            "scripts/regenerate_goldens.py."
                        ),
                    })
                g_anom = data.get("baseline_anomaly_count", 0)
                c_anom = data.get("current_anomaly_count", 0)
                if c_anom > g_anom:
                    new_anoms = data.get("new_anomalies", []) or []
                    issues.append({
                        "severity": "HIGH",
                        "category": "regression",
                        "title": (
                            f"New anomalies vs golden baseline "
                            f"({c_anom} vs {g_anom})"
                        ),
                        "detail": (
                            f"Baseline {baseline} had {g_anom} anomaly "
                            f"events; current run has {c_anom}. "
                            f"New anomalies: "
                            f"{[a.get('type', '?') for a in new_anoms[:5]]}."
                        ),
                        "suggestion": (
                            "Investigate anomaly events introduced since "
                            "the golden was marked; see "
                            "~/.physiogazing/diagnostics/ for the session log."
                        ),
                    })
    except Exception:
        logger.warning(
            "Failed to parse diagnostic JSONL for golden regression check")
    return issues


def _analyse_pipeline_coverage(
    reports: dict[str, Any],
) -> list[dict[str, Any]]:
    """Check which pipeline stages ran in the diagnostic log (2.3)."""
    issues: list[dict[str, Any]] = []
    run_result = reports.get("autonomy_data", {}).get("result", {})
    if (
        str(run_result.get("status", "")).lower() == "blocked"
        and _is_expected_terminal_block(run_result.get("reason", ""))
    ):
        return issues
    if (
        run_result.get("status") in ("failed", "budget_exhausted")
        and int(run_result.get("steps_taken", 0) or 0) <= 1
        and (
            _is_provider_auth_failure(run_result.get("reason", ""))
            or _reports_have_provider_rate_limit(reports)
        )
    ):
        return issues

    diag_path = reports.get("diagnostic_path")
    if not diag_path:
        return issues

    p = Path(diag_path)
    if not p.exists():
        return issues

    try:
        categories_seen: set[str] = set()
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                evt = json.loads(line)
                cat = evt.get("category", "")
                prefix = cat.split(".")[0] if cat else ""
                if prefix:
                    categories_seen.add(prefix)
    except Exception:
        logger.warning("Failed to parse diagnostic JSONL for pipeline completeness check")
        return issues

    required_stages = ["detection", "qc", "segments"]
    missing = [s for s in required_stages if s not in categories_seen]

    if missing:
        issues.append({
            "severity": "MEDIUM",
            "category": "coverage",
            "title": f"Pipeline incomplete: missing {', '.join(missing)}",
            "detail": (
                f"Stages visited: {sorted(categories_seen & {'ingest', 'detection', 'qc', 'segments', 'export'})}. "
                f"Missing: {missing}"),
            "suggestion": "The run didn't exercise the full pipeline. "
                          "Check if the agent reached these stages.",
        })

    return issues


# ---------------------------------------------------------------------------
# Actionable fix suggestions (2.4)
# ---------------------------------------------------------------------------

# Maps known error patterns to specific code locations and fix hints.
_KNOWN_ERROR_FIXES: list[tuple[str, dict[str, str]]] = [
    ("No beat-derived signals", {
        "file": "nova_services/workflow_actions.py",
        "hint": "Tier1 must run before detection to derive IBI/HR from raw ECG/PPG.",
    }),
    ("No session signals loaded", {
        "file": "nova_services/headless_autonomy.py",
        "function": "_load_recording_data",
        "hint": "Recording load failed — check file paths and format.",
    }),
    ("No segments defined", {
        "file": "nova_services/headless_autonomy.py",
        "function": "_load_segments_from_study",
        "hint": "Study has no segment_defs in analysis_state. "
                "Agent should use set_segment_source to extract from markers, "
                "or load_segments for a JSON file.",
    }),
    ("Source resolution failed", {
        "file": "nova_services/segment_source.py",
        "function": "resolve_source_segments",
        "hint": "Segment source extraction failed. Check markers exist for the "
                "selected source type and reference_source_tag is correct.",
    }),
    ("max_tokens", {
        "file": "nova_services/ai_chat_service.py",
        "hint": "API parameter error — check model-specific max_tokens limits.",
    }),
    ("rate_limit", {
        "file": "nova_services/ai_chat_service.py",
        "hint": "API rate limit hit — add retry/backoff or reduce call frequency.",
    }),
    ("would require", {  # ECG MemoryError message starts "would require X MB"
        "file": "nova_research/tier1_config.py",
        "function": "ChunkedProcessingConfig",
        "hint": "ECG memory cap exceeded.  Raise max_ecg_load_mb, "
                "downsample the ECG, or split the recording.  "
                "NeuroKit2 ecg_peaks does not support chunked detection.",
    }),
    ("non-uniform x_time_sec", {
        "file": "nova_services/tier1_pipeline.py",
        "function": "detect_ecg_peaks",
        "hint": "Resample ECG to a uniform grid before Tier 1 ingest, "
                "or accept that R-peak times may be slightly off.  "
                "NeuroKit2 ecg_peaks assumes uniform sampling.",
    }),
    ("respbelt analysis failed", {
        "file": "nova_services/tier1_pipeline.py",
        "function": "_detect_respiratory_with_respbelt",
        "hint": "Respbelt failed; pipeline fell back to NeuroKit2 / scipy. "
                "Check tier1.resp.respbelt_failed event for the underlying "
                "exception.  If the signal is < 5 s respbelt is skipped "
                "by design.",
    }),
    ("NeuroKit2 rsp_clean failed", {
        "file": "nova_services/tier1_pipeline.py",
        "function": "_detect_respiratory_peaks_neurokit2",
        "hint": "NeuroKit2 cleaning failed; pipeline fell back to scipy_legacy. "
                "Often caused by fs < 6 Hz or numerical instability on very "
                "short signals.  Check neurokit2_fallback_reason in result "
                "processing_params.",
    }),
    ("ecg_peaks", {
        "file": "nova_services/tier1_pipeline.py",
        "function": "detect_ecg_peaks",
        "hint": "NeuroKit2 ecg_peaks raised.  Verify the peak_method is "
                "valid (one of: neurokit, pantompkins1985, hamilton2002, "
                "engzeemod2012, elgendi2010, kalidas2017) and that fs >= "
                "200 Hz for the selected method.",
    }),
]


def _suggest_fixes(
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich issues with specific file/function references (2.4).

    Also generates structured code fix suggestions for known patterns (3.2).
    """
    enriched = []
    for issue in issues:
        issue = dict(issue)  # always copy to avoid mutating original
        title = issue.get("title", "")
        detail = issue.get("detail", "")
        combined = f"{title} {detail}"

        for pattern, fix_info in _KNOWN_ERROR_FIXES:
            if pattern.lower() in combined.lower():
                loc = fix_info["file"]
                if "function" in fix_info:
                    loc += f":{fix_info['function']}"
                issue["suggestion"] = (
                    f"{fix_info['hint']} "
                    f"(see `{loc}`)")
                if "function" in fix_info:
                    issue["fix_location"] = {
                        "file": fix_info["file"],
                        "function": fix_info["function"],
                    }
                break

        enriched.append(issue)
    return enriched


# ---------------------------------------------------------------------------
# Prompt revision proposals (Layer 3.2)
# ---------------------------------------------------------------------------

_PROPOSALS_PATH = _REPORTS_DIR / "prompt_revision_proposals.json"
_APPLIED_PATH = _REPORTS_DIR / "applied_proposals.json"
_TOOL_OVERRIDES_PATH = _REPORTS_DIR / "ai_tool_description_overrides.json"


def _tool_description_for_proposal(tool_scope: str, tool_name: str) -> str:
    """Resolve one built-in tool description without applying user overlays."""
    definitions: list[dict[str, Any]] = []
    if tool_scope == "autonomy":
        from nova_services.autonomy_runtime import AUTONOMY_TOOL_DEFINITIONS

        definitions.extend(AUTONOMY_TOOL_DEFINITIONS)
    elif tool_scope == "chat":
        from nova_services.ai_chat_tools import TOOL_DEFINITIONS

        definitions.extend(TOOL_DEFINITIONS)
    else:
        raise ValueError(f"Unknown tool scope: {tool_scope!r}")

    matches = [
        item.get("description")
        for item in definitions
        if item.get("name") == tool_name
    ]
    descriptions = {item for item in matches if isinstance(item, str)}
    if not descriptions:
        raise ValueError(f"Tool {tool_scope}:{tool_name} was not found")
    if len(descriptions) != 1:
        raise ValueError(
            f"Tool {tool_scope}:{tool_name} has conflicting built-in descriptions"
        )
    return next(iter(descriptions))


def _proposal_key(proposal: dict[str, Any]) -> str:
    if proposal.get("type") == "tool_description_update":
        return (
            f"tool_description_update:{proposal.get('tool_scope')}:"
            f"{proposal.get('tool_name')}"
        )
    return f"{proposal.get('type')}:{proposal.get('rule_number')}"

# Maps issue title substrings to concrete prompt/rule revision templates.
# Matching is case-insensitive on the issue ``title`` field.
_ISSUE_TO_PROPOSAL: list[tuple[str, dict[str, Any]]] = [
    ("stuck", {
        "type": "rule_amendment",
        "rule_number": 3,
        "amendment": (
            " If the same action fails twice with the same error, try a "
            "different approach (different tool, different parameters, or "
            "escalate) instead of retrying identically."
        ),
        "rationale": "Agent stuck in planning loop repeating failed actions.",
    }),
    ("tool call failed", {
        "type": "rule_amendment",
        "rule_number": 3,
        "amendment": (
            " If the same action fails twice with the same error, try a "
            "different approach (different tool, different parameters, or "
            "escalate) instead of retrying identically."
        ),
        "rationale": "Agent stuck retrying a failing tool call.",
    }),
    ("tools never called", {
        "type": "tool_description_update",
        "amendment": (
            "Improve tool descriptions to make underused tools more "
            "discoverable. Ensure each tool description includes a concrete "
            "example of WHEN to use it."
        ),
        "rationale": "Many defined tools are never invoked by the agent.",
    }),
    ("system message peaked", {
        "type": "rule_amendment",
        "rule_number": 9,
        "amendment": (
            " Summarize observations to key metrics only — do not forward "
            "raw signal arrays or full per-signal breakdowns. Keep "
            "observation payloads under 5000 characters."
        ),
        "rationale": "System message / observation growing too large.",
    }),
    ("system message grew", {
        "type": "rule_amendment",
        "rule_number": 9,
        "amendment": (
            " Summarize observations to key metrics only — do not forward "
            "raw signal arrays or full per-signal breakdowns. Keep "
            "observation payloads under 5000 characters."
        ),
        "rationale": "System prompt growing unboundedly across turns.",
    }),
    ("no tool calls", {
        "type": "rule_amendment",
        "rule_number": 1,
        "amendment": (
            " Every LLM turn MUST produce at least one tool call. If unsure "
            "which tool to use, call observe_current_state to gather context."
        ),
        "rationale": "Empty plans waste tokens without advancing the pipeline.",
    }),
]


def _propose_prompt_revisions(
    analysis: dict[str, Any],
) -> list[dict[str, Any]]:
    """Generate concrete prompt/rule revision proposals from analysis issues.

    Each proposal is a structured dict that can be reviewed and accepted
    by an operator before being applied via ``_apply_accepted_proposals``.

    Returns the list of proposals (also written to disk and added as insights).
    """
    from nova_services.autonomy_rules import AUTONOMY_RULES

    issues = analysis.get("issues", [])
    if not issues:
        return []

    proposals: list[dict[str, Any]] = []
    seen_keys: set[str] = set()  # deduplicate by (type, rule_number)

    for title_substring, template in _ISSUE_TO_PROPOSAL:
        # Match on title substring (case-insensitive)
        needle = title_substring.lower()
        matching = [
            i for i in issues
            if needle in i.get("title", "").lower()
        ]
        if not matching:
            continue

        evidence_titles = [i.get("title", "") for i in matching[:3]]

        proposal_type = template["type"]
        rule_number = template.get("rule_number")

        if proposal_type == "tool_description_update":
            tool_names = sorted({
                str(name)
                for issue in matching
                for name in issue.get("unused_tools", [])
                if isinstance(name, str) and name.strip()
            })
            if not tool_names:
                logger.warning(
                    "Tool coverage issue lacked structured unused_tools; "
                    "no unsafe generic description proposal was generated."
                )
                continue
            for tool_name in tool_names:
                dedup_key = f"tool_description_update:autonomy:{tool_name}"
                if dedup_key in seen_keys:
                    continue
                try:
                    current_text = _tool_description_for_proposal(
                        "autonomy", tool_name
                    )
                except ValueError as exc:
                    logger.warning("Cannot propose tool description update: %s", exc)
                    continue
                proposed_text = (
                    current_text.rstrip()
                    + " For example, use this tool when "
                    + tool_name.replace("_", " ")
                    + " is the next required workflow operation."
                )
                base_digest = hashlib.sha256(
                    current_text.encode("utf-8")
                ).hexdigest()
                proposal_id = hashlib.sha256(
                    (
                        f"autonomy\0{tool_name}\0{base_digest}\0{proposed_text}"
                    ).encode("utf-8")
                ).hexdigest()[:20]
                proposals.append({
                    "proposal_id": proposal_id,
                    "type": proposal_type,
                    "tool_scope": "autonomy",
                    "tool_name": tool_name,
                    "base_description_sha256": base_digest,
                    "current_text": current_text,
                    "proposed_text": proposed_text,
                    "evidence": {
                        "matched_title_substring": title_substring,
                        "issue_titles": evidence_titles,
                        "rationale": template["rationale"],
                    },
                    "status": "proposed",
                    "proposed_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                })
                seen_keys.add(dedup_key)
            continue

        dedup_key = f"{proposal_type}:{rule_number}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        proposal: dict[str, Any] = {
            "type": proposal_type,
            "evidence": {
                "matched_title_substring": title_substring,
                "issue_titles": evidence_titles,
                "rationale": template["rationale"],
            },
            "status": "proposed",
            "proposed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        if proposal_type == "rule_amendment" and rule_number is not None:
            # Find the current rule text
            current_text = ""
            for rule in AUTONOMY_RULES:
                if rule.number == rule_number:
                    current_text = rule.text
                    break

            proposal["rule_number"] = rule_number
            proposal["current_text"] = current_text
            proposal["proposed_text"] = current_text + template["amendment"]

        proposals.append(proposal)

    if not proposals:
        try:
            diag.event("ai.self_improve.proposals_generated", {"count": 0})
        except Exception:
            pass
        return []

    try:
        diag.event("ai.self_improve.proposals_generated", {
            "count": len(proposals),
            "types": [p["type"] for p in proposals],
        })
    except Exception:
        pass

    # Write proposals to disk
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Merge with existing proposals (preserve accepted/applied statuses)
    existing: list[dict[str, Any]] = []
    if _PROPOSALS_PATH.exists():
        try:
            existing = json.loads(
                _PROPOSALS_PATH.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                logger.warning(
                    "Proposals file %s contains %s instead of a list — "
                    "treating as empty",
                    _PROPOSALS_PATH, type(existing).__name__,
                )
                existing = []
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Failed to read existing proposals from %s: %s",
                _PROPOSALS_PATH, exc,
            )
            existing = []

    # Index existing by (type, rule_number) for merging
    existing_index: dict[str, dict[str, Any]] = {}
    for p in existing:
        existing_index[_proposal_key(p)] = p

    merged: list[dict[str, Any]] = []
    for p in proposals:
        key = _proposal_key(p)
        old = existing_index.pop(key, None)
        if old and old.get("status") in ("accepted", "applied"):
            # Don't overwrite accepted/applied proposals
            merged.append(old)
        else:
            merged.append(p)

    # Keep any existing proposals that weren't re-proposed
    for old in existing_index.values():
        merged.append(old)

    from nova_services.report_writer import atomic_write_text as _atomic

    _atomic(_PROPOSALS_PATH,
            json.dumps(merged, indent=2, default=str) + "\n")

    # Record as insights
    try:
        from nova_services.self_improve_insights import add_insight

        for p in proposals:
            rule_num = p.get("rule_number")
            title_suffix = (
                f" (rule {rule_num})" if rule_num is not None
                else f" ({p['type']})")
            add_insight(
                title=f"Prompt revision proposal{title_suffix}",
                description=p["evidence"]["rationale"],
                category="prompt_revision",
                severity="INFO",
                evidence=p["evidence"],
                recommendation=p.get("proposed_text", ""),
                tags=["prompt_revision", p["type"]],
            )
    except Exception as exc:
        logger.warning("Failed to record proposal insights: %s", exc)

    logger.info("Wrote %d prompt revision proposals to %s",
                len(proposals), _PROPOSALS_PATH)
    return proposals


def _apply_accepted_proposals() -> int:
    """Apply proposals that have been marked as accepted.

    Reads ``prompt_revision_proposals.json``, finds entries with
    ``"status": "accepted"``, applies them, and records results.

    Returns the number of proposals applied.
    """
    if not _PROPOSALS_PATH.exists():
        logger.info("No proposals file found at %s", _PROPOSALS_PATH)
        return 0

    try:
        proposals = json.loads(
            _PROPOSALS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Proposals file is corrupt JSON ({_PROPOSALS_PATH}): {exc}"
        ) from exc
    except OSError as exc:
        raise OSError(
            f"Cannot read proposals file {_PROPOSALS_PATH}: {exc}"
        ) from exc

    if not isinstance(proposals, list):
        raise TypeError(
            f"Proposals file {_PROPOSALS_PATH} contains "
            f"{type(proposals).__name__} instead of a list"
        )

    accepted = [p for p in proposals if p.get("status") == "accepted"]
    if not accepted:
        logger.info("No accepted proposals to apply.")
        return 0

    applied_records: list[dict[str, Any]] = []
    applied_count = 0

    for proposal in accepted:
        ptype = proposal.get("type")
        rule_number = proposal.get("rule_number")

        if ptype == "rule_amendment" and rule_number is not None:
            try:
                _apply_rule_amendment(rule_number, proposal["proposed_text"])
                proposal["status"] = "applied"
                applied_count += 1
                applied_records.append({
                    "type": ptype,
                    "rule_number": rule_number,
                    "applied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "proposed_text": proposal["proposed_text"],
                })
                logger.info("Applied rule amendment to rule %d", rule_number)
                try:
                    diag.event("ai.self_improve.proposal_applied", {
                        "type": ptype, "rule_number": rule_number,
                    })
                except Exception:
                    pass
            except Exception as exc:
                proposal["status"] = "apply_failed"
                proposal["apply_error"] = str(exc)
                logger.warning(
                    "Failed to apply rule %d amendment: %s",
                    rule_number, exc)
                try:
                    diag.event("ai.self_improve.proposal_apply_failed", {
                        "type": ptype, "rule_number": rule_number,
                        "error": str(exc)[:200],
                    }, level="warn")
                except Exception:
                    pass
        elif ptype == "tool_description_update":
            tool_scope = proposal.get("tool_scope")
            tool_name = proposal.get("tool_name")
            try:
                from nova_services.ai_tool_overrides import (
                    write_tool_description_override,
                )

                current_text = _tool_description_for_proposal(
                    str(tool_scope), str(tool_name)
                )
                entry = write_tool_description_override(
                    tool_scope=str(tool_scope),
                    tool_name=str(tool_name),
                    built_in_description=current_text,
                    proposed_description=proposal.get("proposed_text"),
                    expected_base_sha256=proposal.get(
                        "base_description_sha256"
                    ),
                    accepted_proposal_id=proposal.get("proposal_id"),
                    path=_TOOL_OVERRIDES_PATH,
                )
                proposal["status"] = "applied"
                applied_count += 1
                applied_records.append({
                    "type": ptype,
                    "proposal_id": proposal.get("proposal_id"),
                    "tool_scope": tool_scope,
                    "tool_name": tool_name,
                    "base_description_sha256": entry[
                        "base_description_sha256"
                    ],
                    "applied_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                })
                logger.info(
                    "Applied tool description overlay to %s:%s",
                    tool_scope,
                    tool_name,
                )
                try:
                    diag.event("ai.self_improve.proposal_applied", {
                        "type": ptype,
                        "tool_scope": tool_scope,
                        "tool_name": tool_name,
                    })
                except Exception:
                    pass
            except Exception as exc:
                proposal["status"] = "apply_failed"
                proposal["apply_error"] = str(exc)
                logger.warning(
                    "Failed to apply tool description update for %s:%s: %s",
                    tool_scope,
                    tool_name,
                    exc,
                )
                try:
                    diag.event("ai.self_improve.proposal_apply_failed", {
                        "type": ptype,
                        "tool_scope": tool_scope,
                        "tool_name": tool_name,
                        "error": str(exc)[:200],
                    }, level="warn")
                except Exception:
                    pass
        else:
            proposal["status"] = "apply_failed"
            proposal["apply_error"] = f"unsupported proposal type: {ptype!r}"
            logger.warning("Unsupported accepted proposal type: %r", ptype)

    # Write back updated proposals
    from nova_services.report_writer import atomic_write_text as _atomic

    _atomic(_PROPOSALS_PATH,
            json.dumps(proposals, indent=2, default=str) + "\n")

    # Write applied record
    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    existing_applied: list[dict[str, Any]] = []
    if _APPLIED_PATH.exists():
        try:
            existing_applied = json.loads(
                _APPLIED_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "Failed to read applied proposals history from %s: %s — "
                "starting fresh", _APPLIED_PATH, exc,
            )
            existing_applied = []
    existing_applied.extend(applied_records)
    _atomic(_APPLIED_PATH,
            json.dumps(existing_applied, indent=2, default=str) + "\n")

    logger.info("Applied %d proposals, recorded to %s",
                applied_count, _APPLIED_PATH)
    return applied_count


def _serialize_rules_to_source(rules: list) -> str:
    """Generate valid Python source for the AUTONOMY_RULES list.

    Each rule is rendered as an ``AutonomyRule(...)`` call.  All string
    values use ``repr()`` so that newlines, quotes, backslashes, and
    unicode are handled correctly without manual escaping.
    """
    lines: list[str] = []
    for rule in rules:
        text_src = f"        text={repr(rule.text)},"

        # profile_variants
        if rule.profile_variants:
            pv_items = ", ".join(
                f"{repr(k)}: {repr(v)}"
                for k, v in rule.profile_variants.items())
            pv_src = f"        profile_variants={{{pv_items}}},"
        else:
            pv_src = ""

        block = "    AutonomyRule(\n"
        block += f"        number={rule.number},\n"
        block += f"        title={repr(rule.title)},\n"
        block += text_src + "\n"
        if pv_src:
            block += pv_src + "\n"
        block += "    )"
        lines.append(block)

    return ",\n".join(lines)


_PROTECTED_RULES = frozenset({0, 2, 13, 14})
"""Rules that must NEVER be amended by self-improvement.

- 0: Tier 1 prerequisite (safety gate)
- 2: Respect validators (deterministic checks)
- 13: No settings changes after corrections (data integrity)
- 14: No re-detection after corrections (data integrity)
"""


def _apply_rule_amendment(rule_number: int, new_text: str) -> None:
    """Rewrite a single rule's text in autonomy_rules.py.

    Modifies the rule in-memory and serialises the entire AUTONOMY_RULES
    list back to source.  This avoids fragile text-search against
    multi-line string literals.  Raises ``ValueError`` if the rule
    cannot be found or ``OSError`` on write failure.
    """
    if rule_number in _PROTECTED_RULES:
        raise ValueError(
            f"Rule {rule_number} is a protected safety rule and cannot "
            "be amended by the self-improvement system."
        )

    import importlib
    import re

    import nova_services.autonomy_rules as ar_module
    from nova_services.autonomy_rules import AUTONOMY_RULES

    # Validate rule exists
    current_rule = None
    for rule in AUTONOMY_RULES:
        if rule.number == rule_number:
            current_rule = rule
            break
    if current_rule is None:
        raise ValueError(f"Rule {rule_number} not found in AUTONOMY_RULES")

    # Mutate the frozen dataclass in-memory
    object.__setattr__(current_rule, "text", new_text)

    rules_path = Path(__file__).parent / "autonomy_rules.py"
    source = rules_path.read_text(encoding="utf-8")
    original_source = source  # keep for rollback

    # Replace the AUTONOMY_RULES list body between the opening '[' and
    # matching ']'.  The list starts after 'AUTONOMY_RULES: list[AutonomyRule] = ['
    pattern = r"(AUTONOMY_RULES:\s*list\[AutonomyRule\]\s*=\s*\[)\n.*?(\n\])"
    match = re.search(pattern, source, flags=re.DOTALL)
    if not match:
        raise ValueError("Could not locate AUTONOMY_RULES list in source")
    serialized = _serialize_rules_to_source(AUTONOMY_RULES)
    new_source = (
        source[:match.start()]
        + match.group(1) + "\n"
        + serialized + ",\n]"
        + source[match.end():]
    )

    if new_source == source:
        raise ValueError(
            f"Replacement had no effect for rule {rule_number}")

    # Round-trip assertion: compile the generated source and verify all
    # rule texts survive serialisation intact.
    try:
        compile(new_source, str(rules_path), "exec")
    except SyntaxError as exc:
        raise ValueError(
            f"Serialised rules produce invalid Python: {exc}"
        ) from exc

    from nova_services.report_writer import atomic_write_text

    atomic_write_text(rules_path, new_source)

    # Reload the module so in-memory rules reflect the change.
    # If reload fails, restore the original file to keep disk and
    # memory consistent.
    try:
        importlib.reload(ar_module)
    except Exception:
        atomic_write_text(rules_path, original_source)
        raise

    # Verify round-trip: reloaded rule texts must match in-memory versions
    reloaded = {r.number: r for r in ar_module.AUTONOMY_RULES}
    for rule in AUTONOMY_RULES:
        reloaded_rule = reloaded.get(rule.number)
        if reloaded_rule is None or reloaded_rule.text != rule.text:
            atomic_write_text(rules_path, original_source)
            importlib.reload(ar_module)
            raise ValueError(
                f"Round-trip mismatch for rule {rule.number}: "
                f"serialised text differs from in-memory text"
            )


def _collect_executed_action_stats(
    reports: dict[str, Any],
    auto_data: dict[str, Any],
) -> dict[str, Any]:
    """Collect real executed action outcomes from autonomy reports.

    LLM prompt logs describe what the planner asked to do. The autonomy run
    JSON describes what actually executed and whether it succeeded. Prefer the
    latter so recovered failures still become visible self-improvement evidence.
    """
    total = 0
    failed = 0
    errors: list[dict[str, Any]] = []

    def add_error(item: Any, *, recording_id: str = "") -> None:
        if not isinstance(item, dict):
            return
        entry = dict(item)
        if recording_id and "recording_id" not in entry:
            entry["recording_id"] = recording_id
        errors.append(entry)

    batch = reports.get("headless_all_results")
    batch_results: list[dict[str, Any]] = []
    if isinstance(batch, dict):
        batch_results = [
            item
            for item in batch.get("results", [])
            if isinstance(item, dict)
        ]

    batch_has_execution_counts = any(
        "executed_action_count" in item or "failed_action_count" in item
        for item in batch_results
    )
    if batch_has_execution_counts:
        for item in batch_results:
            total += int(item.get("executed_action_count") or 0)
            failed += int(item.get("failed_action_count") or 0)
            rec_id = str(item.get("recording_id") or "")
            for err in item.get("action_errors", []) or []:
                add_error(err, recording_id=rec_id)
        return {"total": total, "failed": failed, "errors": errors}

    event_log = auto_data.get("event_log", [])
    if isinstance(event_log, list):
        for evt in event_log:
            if not isinstance(evt, dict):
                continue
            if evt.get("event_type") != "action_result":
                continue
            data = evt.get("data", {}) or {}
            total += 1
            if data.get("success") is False:
                failed += 1
                add_error({
                    "action": data.get("action"),
                    "error": data.get("error"),
                    "step": data.get("step"),
                })

    # Older summaries may not include action_result events. Preserve at least
    # the failure count from the compact errors array when available.
    if failed == 0:
        for err in auto_data.get("errors", []) or []:
            failed += 1
            add_error(err)

    return {"total": total, "failed": failed, "errors": errors}


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyse_reports(reports: dict[str, Any]) -> dict[str, Any]:
    """Analyse collected reports and produce an improvement plan."""
    try:
        diag.event("ai.self_improve.analysis_started")
    except Exception:
        pass
    issues: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    # Analyse autonomy run
    auto_data = reports.get("autonomy_data", {})
    result = auto_data.get("result", {})
    if result:
        outcome = result.get("status") or result.get("final_status", "?")
        stats["autonomy_outcome"] = outcome
        stats["autonomy_steps"] = result.get("steps_taken", 0)

        if outcome in ("failed", "budget_exhausted"):
            reason = result.get("reason", "")
            category = "autonomy"
            suggestion = (
                "Check the autonomy planner prompt and action sequencing logic."
            )
            if _is_provider_auth_failure(reason):
                category = "configuration"
                suggestion = (
                    "Configure a provider credential before running headless "
                    "autonomy: set PHYSIOGAZING_ANTHROPIC_API_KEY or PHYSIOGAZING_OPENAI_API_KEY, use "
                    "the app's AI Chat Settings, "
                    "or choose the codex-cli provider for local Codex sign-in."
                )
            elif _reports_have_provider_rate_limit(reports):
                category = "api"
                suggestion = (
                    "Provider rate limit prevented the planner from returning "
                    "a usable plan. Wait for the limit window to reset, reduce "
                    "self-improvement run frequency, lower model tier, or use "
                    "a provider credential with sufficient quota."
                )
            issues.append({
                "severity": "HIGH",
                "category": category,
                "title": f"Autonomy run failed: {outcome}",
                "detail": reason,
                "suggestion": suggestion,
            })

    batch = reports.get("headless_all_results")
    if isinstance(batch, dict):
        batch_results = [
            item
            for item in batch.get("results", [])
            if isinstance(item, dict)
        ]
        total = int(batch.get("total_recordings") or len(batch_results))
        succeeded = int(
            batch.get("succeeded")
            if batch.get("succeeded") is not None
            else sum(1 for item in batch_results if item.get("status") == "success")
        )
        failed = max(0, total - succeeded)
        stats["batch_recordings_total"] = total
        stats["batch_recordings_succeeded"] = succeeded
        stats["batch_recordings_failed"] = failed
        if batch_results:
            stats["batch_total_steps"] = sum(
                int(item.get("steps_taken") or 0)
                for item in batch_results
            )
        if failed:
            first_failed = next(
                (
                    item for item in batch_results
                    if item.get("status") != "success"
                ),
                {},
            )
            issues.append({
                "severity": "HIGH",
                "category": "autonomy",
                "title": (
                    f"Headless all-recordings run failed for "
                    f"{failed}/{total} recording(s)"
                ),
                "detail": (
                    f"{first_failed.get('recording_id', '?')}: "
                    f"{first_failed.get('status', '?')} - "
                    f"{first_failed.get('reason', '')}"
                )[:300],
                "suggestion": (
                    "Inspect latest_headless_all_results.json and the per-recording "
                    "autonomy histories to fix the first failed recording before "
                    "treating the study-level sweep as clean."
                ),
            })

    executed_action_stats = _collect_executed_action_stats(reports, auto_data)
    executed_total = int(executed_action_stats.get("total") or 0)
    executed_failed = int(executed_action_stats.get("failed") or 0)
    if executed_total > 0:
        stats["executed_action_count"] = executed_total
        stats["failed_action_count"] = executed_failed
        stats["action_success_rate"] = round(
            100 * (executed_total - executed_failed) / executed_total,
            1,
        )
    elif executed_failed > 0:
        stats["failed_action_count"] = executed_failed

    if executed_failed > 0:
        failed_examples = executed_action_stats.get("errors", []) or []
        first = failed_examples[0] if failed_examples else {}
        rate_text = (
            f"{executed_failed}/{executed_total}"
            if executed_total > 0 else str(executed_failed)
        )
        severity = "LOW"
        if executed_total > 0 and executed_failed > max(1, executed_total * 0.1):
            severity = "MEDIUM"
        issues.append({
            "severity": severity,
            "category": "action_efficiency",
            "title": f"{rate_text} executed action(s) failed before recovery",
            "detail": (
                f"{first.get('recording_id', '')} "
                f"{first.get('action', '?')}: {first.get('error', '')}"
            ).strip()[:300],
            "suggestion": (
                "The run recovered, but the planner attempted an action before "
                "its prerequisites were satisfied. Check action ordering and "
                "readiness cues for that tool."
            ),
        })

    autonomy_warnings = []
    if isinstance(auto_data, dict):
        raw_warnings = auto_data.get("warnings", [])
        if isinstance(raw_warnings, list):
            autonomy_warnings = [
                item for item in raw_warnings if isinstance(item, dict)
            ]
    if autonomy_warnings:
        stats["autonomy_warning_count"] = len(autonomy_warnings)
    issues.extend(_analyse_autonomy_run_warnings(reports))

    # Analyse autonomy log for repeated errors
    auto_log = reports.get("autonomy_log", "")
    if auto_log:
        error_lines = [l for l in auto_log.split("\n") if "ERROR:" in l]
        if error_lines:
            # Group identical errors
            error_counts: dict[str, int] = {}
            for line in error_lines:
                msg = line.split("ERROR:", 1)[-1].strip()[:100]
                error_counts[msg] = error_counts.get(msg, 0) + 1
            for msg, count in error_counts.items():
                issues.append({
                    "severity": "HIGH" if count > 2 else "MEDIUM",
                    "category": "autonomy",
                    "title": f"Repeated error ({count}x): {msg}",
                    "detail": f"This error occurred {count} times in a single run.",
                    "suggestion": "Fix the underlying cause so the agent "
                                  "doesn't retry the same failing action.",
                })

        escalations = [l for l in auto_log.split("\n")
                       if "ESCALATION:" in l]
        if escalations:
            stats["escalation_count"] = len(escalations)
            if len(escalations) >= 3:
                issues.append({
                    "severity": "MEDIUM",
                    "category": "autonomy",
                    "title": f"{len(escalations)} escalations in one run",
                    "detail": escalations[0].split("ESCALATION:", 1)[-1][:200],
                    "suggestion": "The agent is stuck. Check if it has the "
                                  "tools to resolve the issue, or improve "
                                  "the system prompt.",
                })

        empty_plans = auto_log.count("plan_empty")
        if empty_plans:
            stats["empty_plan_count"] = empty_plans

    # Analyse diagnostic errors
    diag_errors = reports.get("diagnostic_errors", [])
    if diag_errors:
        stats["diagnostic_error_count"] = len(diag_errors)
        # Deduplicate by category.action to avoid repeating the same issue
        seen_categories: set[str] = set()
        for err in diag_errors:
            cat = err.get("category", "") + "." + err.get("action", "")
            if cat in seen_categories:
                continue
            seen_categories.add(cat)
            data = err.get("data", {})
            # Extract detail from structured data fields
            msg = (
                data.get("message")
                or data.get("error")
                or data.get("detail")
            )
            if not msg:
                # Summarize the data dict for structured events
                summary_parts = []
                for k, v in list(data.items())[:5]:
                    summary_parts.append(f"{k}={v}")
                msg = ", ".join(summary_parts)
            count = sum(
                1 for e in diag_errors
                if e.get("category", "") + "." + e.get("action", "") == cat
            )
            title = f"Diagnostic error: {cat}"
            if count > 1:
                title += f" ({count}x)"
            # Invariant violations about monotonic time are typically
            # data quality issues (duplicate timestamps in source CSV),
            # not pipeline bugs — downgrade to MEDIUM.
            severity = "HIGH"
            category = "pipeline"
            suggestion = "Check the source code for this event category."
            invariant = data.get("invariant", "")
            provider_error_categories = {
                "ai.chat.error",
                "ai.autonomy.planner_error",
            }
            if cat in provider_error_categories and _is_provider_auth_failure(msg):
                category = "configuration"
                suggestion = (
                    "Refresh the supported provider login or configure a valid "
                    "API key before running headless autonomy. OpenAI API chat "
                    "requires PHYSIOGAZING_OPENAI_API_KEY; local Codex sign-in must use the "
                    "separate codex-cli provider."
                )
            elif cat in provider_error_categories and _is_provider_rate_limit(msg):
                category = "api"
                suggestion = (
                    "Provider rate or usage limit hit before the planner could "
                    "act. Wait for the quota window to reset, reduce run "
                    "frequency, or switch to a model/provider credential with "
                    "sufficient capacity."
                )
            if "invariant.violation" in cat:
                if invariant == "monotonic_time":
                    severity = "LOW"
                    category = "data_quality"
                    suggestion = (
                        "Duplicate timestamps in source data. "
                        "This is a data quality issue, not a pipeline bug."
                    )
            issues.append({
                "severity": severity,
                "category": category,
                "title": title,
                "detail": str(msg)[:300],
                "suggestion": suggestion,
            })

    # Analyse LLM interactions. In all-recordings mode, prefer the aggregate
    # batch log; ``latest_llm_prompts.jsonl`` is intentionally reset for each
    # recording and therefore only describes the final recording.
    latest_llm = reports.get("llm_interactions", [])
    batch_llm = reports.get("batch_llm_interactions", [])
    llm = batch_llm or latest_llm
    if batch_llm:
        stats["llm_prompt_log_scope"] = "all_recordings"
        stats["latest_recording_llm_call_count"] = len(latest_llm)
    if llm:
        stats["llm_call_count"] = len(llm)
        usage_records = [
            i.get("usage", {}) if isinstance(i.get("usage", {}), dict) else {}
            for i in llm
        ]
        unavailable_usage_count = sum(
            1
            for usage in usage_records
            if usage.get("token_usage_available") is False
        )
        total_input = sum(usage.get("input_tokens", 0) for usage in usage_records)
        total_output = sum(usage.get("output_tokens", 0) for usage in usage_records)
        stats["total_input_tokens"] = total_input
        stats["total_output_tokens"] = total_output
        if unavailable_usage_count:
            stats["token_usage_unavailable_count"] = unavailable_usage_count
            stats["token_usage_note"] = (
                "Some provider backends, including Codex CLI, do not expose "
                "token counts; token totals include only reported usage."
            )
        if total_input > 0 and total_output > 0:
            ratio = total_input / total_output
            stats["input_output_ratio"] = round(ratio, 1)
            if ratio > 100:
                issues.append({
                    "severity": "MEDIUM",
                    "category": "token_efficiency",
                    "title": f"Token ratio {ratio:.0f}:1 (input:output)",
                    "detail": f"{total_input:,} input vs {total_output:,} output tokens.",
                    "suggestion": "System message or observation may be too large. "
                                  "Consider trimming static reference docs.",
                })

        errors = [i for i in llm if i.get("error")]
        if errors:
            stats["llm_error_count"] = len(errors)
            issues.append({
                "severity": "HIGH",
                "category": "api",
                "title": f"{len(errors)} LLM API errors",
                "detail": errors[0].get("error", "")[:200],
                "suggestion": "Check ai_chat_service.py for API "
                              "compatibility issues.",
            })

        # Action success rate
        total_actions = 0
        failed_actions = 0
        for interaction in llm:
            for tc in interaction.get("tool_calls", []):
                total_actions += 1
                if tc.get("error"):
                    failed_actions += 1
        if total_actions > 0:
            planned_success_rate = round(
                100 * (total_actions - failed_actions) / total_actions, 1)
            if "action_success_rate" not in stats:
                stats["action_success_rate"] = planned_success_rate
            else:
                stats["planned_tool_call_success_rate"] = planned_success_rate
            if failed_actions > total_actions * 0.3:
                issues.append({
                    "severity": "MEDIUM",
                    "category": "action_efficiency",
                    "title": (
                        f"{failed_actions}/{total_actions} actions failed "
                        f"({100*failed_actions//total_actions}%)"),
                    "detail": "High action failure rate wastes steps.",
                    "suggestion": "Check which actions fail and why. "
                                  "The planner may be calling tools "
                                  "with invalid parameters.",
                })

        # Message history growth (detect unbounded accumulation)
        msg_sizes = []
        for interaction in llm:
            msgs = interaction.get("messages", [])
            msg_text = sum(
                len(json.dumps(m, default=str)) for m in msgs)
            msg_sizes.append(msg_text)
        if len(msg_sizes) >= 3:
            growth_rate = msg_sizes[-1] / max(msg_sizes[0], 1)
            stats["msg_history_growth"] = f"{growth_rate:.1f}x"
            if msg_sizes[-1] > 100000:
                issues.append({
                    "severity": "MEDIUM",
                    "category": "history_bloat",
                    "title": (
                        f"Message history reached "
                        f"{msg_sizes[-1]:,} chars"),
                    "detail": (
                        f"Grew from {msg_sizes[0]:,} to "
                        f"{msg_sizes[-1]:,} chars across "
                        f"{len(msg_sizes)} steps ({growth_rate:.1f}x)."),
                    "suggestion": "Consider trimming conversation history "
                                  "more aggressively via history_depth "
                                  "in TokenBudgetProfile.",
                })

    # Analyse detection burden range
    if auto_data:
        steps = auto_data.get("steps", [])
        for step in steps:
            if isinstance(step, dict):
                obs_after = step.get("observation_after", {})
                burden = (obs_after.get("detection_burden") or {}).get(
                    "_summary", {})
                mean_pct = burden.get("mean_pct_removed", 0)
                if isinstance(mean_pct, (int, float)) and mean_pct > 15:
                    stats["detection_burden_mean_pct"] = mean_pct
                    issues.append({
                        "severity": "MEDIUM",
                        "category": "detection",
                        "title": (
                            f"Elevated observed detection burden: "
                            f"{mean_pct:.1f}% mean"
                        ),
                        "detail": (
                            "Burden is descriptive and is not evidence by "
                            "itself that detection settings are wrong."
                        ),
                        "suggestion": (
                            "Review waveform evidence, protocol, population, "
                            "and any known-truth validation. Do not tune solely "
                            "to reduce the percentage removed."
                        ),
                    })
                    break

    # Cross-run regression detection (2.1)
    hist_dir = _REPORTS_DIR / "history"
    if hist_dir.exists():
        issues.extend(_analyse_cross_run_regression(hist_dir))

    # LLM prompt content analysis (2.2)
    if llm:
        batch_total_steps = int(stats.get("batch_total_steps") or 0)
        prompt_log_is_partial_batch = (
            batch_total_steps > 0 and not batch_llm and len(llm) < batch_total_steps
        )
        if prompt_log_is_partial_batch:
            stats["llm_prompt_log_scope"] = "last_recording_only"
        issues.extend(
            _analyse_prompt_content(
                llm,
                check_tool_coverage=not prompt_log_is_partial_batch,
            )
        )

    # Pipeline coverage analysis (2.3)
    issues.extend(_analyse_pipeline_coverage(reports))

    # Golden-baseline regression analysis
    issues.extend(_analyse_golden_regressions(reports))

    # Tier 1 diagnostic event analysis
    issues.extend(_analyse_tier1_events(reports))

    # Segment source analysis (2.5)
    issues.extend(_analyse_segment_source(reports))

    # Enrich with actionable fix suggestions (2.4, 3.2)
    issues = _suggest_fixes(issues)

    try:
        diag.event("ai.self_improve.analysis_complete", {
            "issue_count": len(issues),
        })
    except Exception:
        pass

    return {
        "issues": sorted(issues, key=lambda i: {
            "HIGH": 0, "MEDIUM": 1, "LOW": 2}.get(i["severity"], 3)),
        "stats": stats,
        "issue_count": len(issues),
        "has_critical": any(i["severity"] == "HIGH" for i in issues),
    }


# ---------------------------------------------------------------------------
# Evidence-attached commit messages (7.2)
# ---------------------------------------------------------------------------

def build_evidence_commit_message(
    summary: str,
    analysis: dict[str, Any] | None = None,
) -> str:
    """Build a commit message with evidence from the improvement plan.

    Parameters
    ----------
    summary : str
        One-line description of the change (conventional commit style).
    analysis : dict, optional
        The analysis dict from ``analyse_reports()``. If provided,
        the commit message includes evidence metadata.

    Returns
    -------
    str
        Multi-line commit message with evidence trailer.
    """
    lines = [summary, ""]

    if analysis:
        issues = analysis.get("issues", [])
        stats = analysis.get("stats", {})

        # Reference the improvement plan
        plan_path = _PLAN_PATH
        if plan_path.exists():
            # Use file modification time as identifier
            mtime = plan_path.stat().st_mtime
            plan_id = datetime.fromtimestamp(mtime).strftime(
                "improvement_plan_%Y-%m-%d_%H-%M")
            lines.append(f"Evidence: {plan_id}")

        # Summarize the issue being fixed
        if issues:
            top = issues[0]
            lines.append(
                f"Issue: [{top['severity']}] {top['title'][:60]}")

        # Before metrics
        before_parts = []
        if stats.get("autonomy_outcome"):
            before_parts.append(
                f"outcome={stats['autonomy_outcome']}")
        if stats.get("autonomy_steps"):
            before_parts.append(
                f"steps={stats['autonomy_steps']}")
        error_count = len([
            i for i in issues if i.get("severity") == "HIGH"])
        if error_count:
            before_parts.append(f"high_issues={error_count}")
        if before_parts:
            lines.append(f"Before: {', '.join(before_parts)}")

        lines.append("After: [to be verified on next run]")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plan output
# ---------------------------------------------------------------------------

def format_plan(analysis: dict[str, Any],
                reports: dict[str, Any]) -> str:
    """Format the improvement plan as readable markdown."""
    lines = [
        "# Self-Improvement Analysis",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
    ]

    stats = analysis.get("stats", {})
    if stats:
        lines.extend(["## Session Stats", ""])
        for k, v in stats.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    issues = analysis.get("issues", [])
    diagnostic_warnings = reports.get("diagnostic_warnings") or []
    if not issues and not diagnostic_warnings:
        lines.extend([
            "## Result: NO ISSUES FOUND",
            "",
            "The app performed correctly. No code changes needed.",
        ])
    elif not issues:
        lines.extend([
            f"## Diagnostic Warnings Present: {len(diagnostic_warnings)}",
            "",
            (
                "No high-confidence improvement issues were inferred, but "
                "the diagnostic log contains warning-level events. Review "
                "those warnings before treating the run as clean."
            ),
            "",
            "| # | Event | Detail |",
            "|---|-------|--------|",
        ])
        for i, warning in enumerate(diagnostic_warnings[:10], 1):
            if not isinstance(warning, dict):
                lines.append(f"| {i} | diagnostic.warning | {str(warning)[:120]} |")
                continue
            event_name = (
                f"{warning.get('category', '')}."
                f"{warning.get('action', '')}"
            ).strip(".")
            data = warning.get("data", {}) or {}
            detail = (
                data.get("message")
                or data.get("error")
                or data.get("detail")
                or str(data)[:120]
            )
            lines.append(f"| {i} | {event_name} | {str(detail)[:120]} |")
        if len(diagnostic_warnings) > 10:
            lines.append(
                f"| ... | ... | {len(diagnostic_warnings) - 10} more warning(s) |"
            )
        lines.append("")
    else:
        lines.extend([
            f"## Issues Found: {len(issues)}",
            "",
            "| # | Severity | Category | Title |",
            "|---|----------|----------|-------|",
        ])
        for i, issue in enumerate(issues, 1):
            lines.append(
                f"| {i} | {issue['severity']} | {issue['category']} | "
                f"{issue['title'][:60]} |")
        lines.append("")

        for i, issue in enumerate(issues, 1):
            lines.extend([
                f"### Issue {i}: {issue['title']}",
                f"**Severity**: {issue['severity']}",
                f"**Category**: {issue['category']}",
                "",
                issue.get("detail", ""),
                "",
                f"**Suggestion**: {issue.get('suggestion', '')}",
                *(
                    [f"**Fix location**: `{issue['fix_location']['file']}"
                     + (f":{issue['fix_location']['function']}"
                        if issue['fix_location'].get('function') else "")
                     + "`"]
                    if issue.get("fix_location") else []
                ),
                "",
            ])

    # Include previously observed local insights from prior runs.
    try:
        from nova_services.self_improve_insights import format_insights_for_report
        insights_text = format_insights_for_report()
        if insights_text:
            lines.append(insights_text)
    except Exception as exc:
        logger.warning(
            "Failed to include self-improvement insights in report: %s",
            exc,
            exc_info=True,
        )

    lines.extend([
        "## Report Paths",
        "",
        f"- Autonomy log: `{_REPORTS_DIR / 'latest_autonomy_run.txt'}`",
        f"- Autonomy JSON: `{_REPORTS_DIR / 'latest_autonomy_run.json'}`",
        f"- LLM prompts: `{_REPORTS_DIR / 'latest_llm_prompts.jsonl'}`",
        f"- Diagnostic: `{reports.get('diagnostic_path', 'N/A')}`",
        f"- History: `{_REPORTS_DIR / 'history' / 'HISTORY_INDEX.md'}`",
        f"- Insights: `{_REPORTS_DIR / 'INSIGHTS.md'}`",
        "",
    ])

    return "\n".join(lines)


def write_plan(plan_text: str, analysis: dict[str, Any]) -> None:
    """Write the improvement plan to disk (atomic)."""
    from nova_services.report_writer import atomic_write_text

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(_PLAN_PATH, plan_text)
    atomic_write_text(
        _PLAN_JSON,
        json.dumps(analysis, indent=2, default=str) + "\n")


def _exit_code_for_analysis(analysis: dict[str, Any]) -> int:
    """Return CLI status for a self-improvement analysis.

    LOW issues are advisory: they should stay visible in the generated plan,
    but should not make a successful run look failed to shell automation.
    """
    issues = analysis.get("issues", []) or []
    if analysis.get("has_critical") or any(
        issue.get("severity") == "HIGH" for issue in issues
    ):
        return 2
    if any(issue.get("severity") == "MEDIUM" for issue in issues):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Context builder (6.6)
# ---------------------------------------------------------------------------

def build_context_summary() -> str:
    """Produce a compact context summary for coding agents (<2000 tokens).

    Reads existing reports and git status to give an agent instant context
    about app health without reading multiple files.
    """
    lines = ["# Physiogazing Context Summary", ""]

    # Last run outcome
    json_path = _REPORTS_DIR / "latest_autonomy_run.json"
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            result = data.get("result", {})
            info = data.get("info", {})
            lines.append("## Last Autonomy Run")
            lines.append(f"- **Outcome**: {result.get('status', '?')}")
            lines.append(f"- **Steps**: {result.get('steps_taken', '?')}")
            lines.append(f"- **Reason**: {result.get('reason', '?')}")
            if info.get("recording_id"):
                lines.append(f"- **Recording**: {info['recording_id']}")
            lines.append("")

            # Key errors from the run
            errors = data.get("errors", [])
            if errors:
                lines.append("### Errors")
                for err in errors[:5]:
                    action = err.get("action", "?")
                    msg = err.get("error", "?")[:100]
                    lines.append(f"- `{action}`: {msg}")
                lines.append("")
        except (json.JSONDecodeError, OSError, KeyError, ValueError, TypeError):
            pass

    # Top issues from improvement plan
    plan_json = _PLAN_JSON
    if plan_json.exists():
        try:
            analysis = json.loads(plan_json.read_text(encoding="utf-8"))
            issues = analysis.get("issues", [])
            if issues:
                lines.append("## Top Issues (from improvement plan)")
                for issue in issues[:3]:
                    lines.append(
                        f"- **[{issue['severity']}]** {issue['title']}")
                if len(issues) > 3:
                    lines.append(f"- ... and {len(issues) - 3} more")
                lines.append("")
        except (json.JSONDecodeError, OSError, KeyError, ValueError, TypeError):
            pass

    # Performance vs previous run
    hist_dir = _REPORTS_DIR / "history"
    if hist_dir.exists():
        hist_jsons = sorted(hist_dir.glob("autonomy_*.json"),
                            key=lambda f: f.stat().st_mtime, reverse=True)
        if len(hist_jsons) >= 2:
            try:
                curr = json.loads(hist_jsons[0].read_text(encoding="utf-8"))
                prev = json.loads(hist_jsons[1].read_text(encoding="utf-8"))
                curr_r = curr.get("result", {})
                prev_r = prev.get("result", {})
                lines.append("## Comparison vs Previous Run")
                lines.append(
                    f"- Steps: {prev_r.get('steps_taken', '?')} ->"
                    f"{curr_r.get('steps_taken', '?')}")
                lines.append(
                    f"- Outcome: {prev_r.get('status', '?')} ->"
                    f"{curr_r.get('status', '?')}")
                curr_errs = len(curr.get("errors", []))
                prev_errs = len(prev.get("errors", []))
                lines.append(
                    f"- Errors: {prev_errs} ->{curr_errs}")
                lines.append("")
            except (json.JSONDecodeError, OSError, KeyError, ValueError, TypeError):
                pass

    # Git diff stat (modified files since last commit)
    try:
        result = subprocess.run(
            ["git", "diff", "--stat", "HEAD"],
            capture_output=True, text=True, timeout=5)
        if result.stdout.strip():
            lines.append("## Modified Files (uncommitted)")
            lines.append("```")
            lines.append(result.stdout.strip())
            lines.append("```")
            lines.append("")
    except (OSError, subprocess.SubprocessError):
        pass

    # Available report paths
    lines.append("## Report Paths")
    report_files = [
        ("Autonomy log", "latest_autonomy_run.txt"),
        ("Autonomy JSON", "latest_autonomy_run.json"),
        ("LLM prompts", "latest_llm_prompts.jsonl"),
        ("Improvement plan", "latest_improvement_plan.md"),
        ("History index", "history/HISTORY_INDEX.md"),
    ]
    for label, fname in report_files:
        p = _REPORTS_DIR / fname
        exists = "exists" if p.exists() else "missing"
        lines.append(f"- {label}: `{p}` ({exists})")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="self_improve",
        description="Self-improvement loop for vibe-coding agents.",
    )
    parser.add_argument(
        "--feature", default="autonomy",
        choices=["autonomy"],
        help="Feature to exercise (default: autonomy)",
    )
    parser.add_argument(
        "--iterations", type=int, default=1,
        help="Number of analyse iterations (default: 1, just analyse existing reports)",
    )
    parser.add_argument(
        "--study", default=None,
        help="Path to .nova-study file to use",
    )
    parser.add_argument(
        "--enable", action="store_true",
        help="Enable self-improvement loop",
    )
    parser.add_argument(
        "--disable", action="store_true",
        help="Disable self-improvement loop",
    )
    parser.add_argument(
        "--status", action="store_true",
        help="Check if self-improvement is enabled",
    )
    parser.add_argument(
        "--context", action="store_true",
        help="Output a compact context summary for coding agents",
    )
    parser.add_argument(
        "--run-headless", action="store_true",
        help="Run the autonomy agent headlessly before analysing",
    )
    parser.add_argument(
        "--recording", default=None,
        help="Recording ID to process (default: first in study)",
    )
    parser.add_argument(
        "--all-recordings", action="store_true",
        help="With --run-headless, process every recording in the study",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="Max autonomy steps (default: 20, or 100 with --maximum-autonomy)",
    )
    parser.add_argument(
        "--provider", default="",
        help="LLM provider for --run-headless (anthropic, openai, or codex-cli)",
    )
    parser.add_argument(
        "--model", default="",
        help="Model name override for --run-headless",
    )
    parser.add_argument(
        "--maximum-autonomy", "--yolo",
        action="store_true",
        dest="maximum_autonomy",
        help=(
            "Let headless autonomy use YOLO-level budgets and no routine "
            "questions. Requires --acknowledge-risk."
        ),
    )
    parser.add_argument(
        "--acknowledge-risk",
        action="store_true",
        help="Confirm the maximum-autonomy risk notice.",
    )
    parser.add_argument(
        "--verify", action="store_true",
        help="Run pytest before headless run; abort if tests fail",
    )
    parser.add_argument(
        "--propose", action="store_true",
        help="Run analysis and generate prompt revision proposals",
    )
    parser.add_argument(
        "--apply-proposals", action="store_true",
        help="Apply accepted prompt revision proposals to autonomy_rules.py",
    )
    args = parser.parse_args(argv)

    if args.maximum_autonomy and not args.acknowledge_risk:
        from nova_services.autonomy_runtime import (
            MAXIMUM_AUTONOMY_RISK_NOTICE,
            MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION,
        )
        print("Maximum autonomy requires explicit risk acknowledgement.")
        print(f"Risk notice {MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION}:")
        print(MAXIMUM_AUTONOMY_RISK_NOTICE)
        print("Re-run with --maximum-autonomy --acknowledge-risk to proceed.")
        return 1

    effective_max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (100 if args.maximum_autonomy else 20)
    )

    if args.enable:
        enable()
        print("Self-improvement loop ENABLED")
        print(f"Flag file: {_ENABLE_FLAG}")
        return 0

    if args.disable:
        disable()
        print("Self-improvement loop DISABLED")
        return 0

    if args.apply_proposals:
        print("Applying accepted prompt revision proposals...")
        try:
            count = _apply_accepted_proposals()
        except (ValueError, TypeError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if count == 0:
            print("No accepted proposals to apply.")
            print(f"Proposals file: {_PROPOSALS_PATH}")
            print(
                'To accept a proposal, edit the file and change '
                '"status": "proposed" to "status": "accepted".')
        else:
            print(f"Applied {count} proposal(s).")
            print(f"Details: {_APPLIED_PATH}")
        return 0

    if args.status:
        status = "ENABLED" if is_enabled() else "DISABLED"
        print(f"Self-improvement loop: {status}")
        print(f"Flag file: {_ENABLE_FLAG}")
        print(f"Reports dir: {_REPORTS_DIR}")
        # Proposals status
        if _PROPOSALS_PATH.exists():
            try:
                proposals = json.loads(
                    _PROPOSALS_PATH.read_text(encoding="utf-8"))
                by_status: dict[str, int] = {}
                for p in proposals:
                    s = p.get("status", "unknown")
                    by_status[s] = by_status.get(s, 0) + 1
                print(f"Prompt revision proposals: {_PROPOSALS_PATH}")
                for s, c in sorted(by_status.items()):
                    print(f"  {s}: {c}")
            except (json.JSONDecodeError, OSError):
                print(f"Prompt revision proposals: {_PROPOSALS_PATH} (unreadable)")
        else:
            print("Prompt revision proposals: none yet")
        # Insights store
        insights_md = _REPORTS_DIR / "INSIGHTS.md"
        insights_json = _REPORTS_DIR / "insights.json"
        if insights_md.exists() or insights_json.exists():
            print(f"Insights store: {insights_md}")
            print(f"Insights data:  {insights_json}")
        else:
            print("Insights store: none yet")
        # Prompt revision proposals path (always show)
        print(f"Proposals file: {_PROPOSALS_PATH}")
        # Corpus review due check
        try:
            from nova_services.self_improve_insights import get_insights
            insights = get_insights()
            single_observations = [
                i for i in insights
                if i.get("observation_count", 1) <= 1
            ]
            if single_observations:
                print(
                    "Insights observed locally once: "
                    f"{len(single_observations)}"
                )
            else:
                print(
                    f"All {len(insights)} insights have repeated local "
                    "observations; independence is not established."
                )
        except Exception:
            pass
        return 0

    if args.context:
        print(build_context_summary())
        return 0

    if not is_enabled():
        print("Self-improvement loop is DISABLED.")
        print(f"Enable with: python -m nova_services.self_improve --enable")
        print("")
        print("Analysing existing reports anyway...")

    # Test verification (3.3)
    if args.verify:
        print("Running pytest to verify tests pass...")
        try:
            test_result = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/", "-x", "-q"],
                capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            print("Tests TIMED OUT (300s) — aborting self-improvement run.")
            return 1
        except (FileNotFoundError, OSError) as exc:
            print(f"Failed to run pytest: {exc}")
            return 1
        if test_result.returncode != 0:
            print("Tests FAILED — aborting self-improvement run.")
            print(test_result.stdout[-500:] if test_result.stdout else "")
            print(test_result.stderr[-500:] if test_result.stderr else "")
            return 1
        print("Tests passed.\n")

    # Iteration loop (3.4)
    max_iterations = args.iterations
    state_path = _REPORTS_DIR / "self_improve_state.json"
    last_exit_code = 0

    for iteration in range(1, max_iterations + 1):
        if max_iterations > 1:
            print(f"\n{'='*60}")
            print(f"ITERATION {iteration}/{max_iterations}")
            print(f"{'='*60}\n")

        # Headless run if requested
        if args.run_headless:
            study = args.study
            if not study:
                print("--run-headless requires --study <path>")
                return 1
            print(f"\n{'='*60}")
            print("HEADLESS AUTONOMY RUN")
            print(f"{'='*60}\n")
            from nova_services.headless_autonomy import (
                run_headless,
                run_headless_all,
            )
            if args.all_recordings:
                results = run_headless_all(
                    study_path=study,
                    max_steps=effective_max_steps,
                    model=args.model,
                    provider=args.provider,
                    maximum_autonomy=args.maximum_autonomy,
                    risk_acknowledged=args.acknowledge_risk,
                )
                succeeded = sum(
                    1 for item in results
                    if item.get("status") == "success"
                )
                batch_payload = {
                    "study_path": study,
                    "total_recordings": len(results),
                    "succeeded": succeeded,
                    "failed": max(0, len(results) - succeeded),
                    "results": results,
                    "provider": args.provider,
                    "model": args.model,
                    "max_steps": effective_max_steps,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
                _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                _BATCH_RUN_JSON.write_text(
                    json.dumps(batch_payload, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
                result = {
                    "status": "success" if succeeded == len(results) else "failed",
                    "steps_taken": sum(
                        int(item.get("steps_taken") or 0)
                        for item in results
                    ),
                    "reason": f"{succeeded}/{len(results)} recording(s) succeeded",
                }
            else:
                try:
                    _BATCH_RUN_JSON.unlink(missing_ok=True)
                    _BATCH_LLM_JSONL.unlink(missing_ok=True)
                except OSError:
                    pass
                result = run_headless(
                    study_path=study,
                    recording_id=args.recording,
                    max_steps=effective_max_steps,
                    model=args.model,
                    provider=args.provider,
                    maximum_autonomy=args.maximum_autonomy,
                    risk_acknowledged=args.acknowledge_risk,
                )
            print(f"\n{'='*60}")
            print(f"Headless run complete: {result.get('status', '?')}")
            print(f"{'='*60}\n")

        # Collect and analyse
        print(f"Collecting reports from {_REPORTS_DIR}...")
        reports = collect_latest_reports()

        if not _has_collected_reports(reports):
            print("No reports found. Run the app first, then re-run this script.")
            return 1

        print("Analysing...")
        analysis = analyse_reports(reports)
        plan_text = format_plan(analysis, reports)
        write_plan(plan_text, analysis)

        # Generate prompt revision proposals if requested (Layer 3.2)
        if args.propose:
            proposals = _propose_prompt_revisions(analysis)
            if proposals:
                print(f"\n{'='*60}")
                print(f"PROMPT REVISION PROPOSALS: {len(proposals)}")
                print(f"{'='*60}")
                for i, p in enumerate(proposals, 1):
                    ptype = p["type"]
                    rule_num = p.get("rule_number", "N/A")
                    rationale = p["evidence"]["rationale"]
                    print(f"\n  [{i}] {ptype} (rule {rule_num})")
                    print(f"      Rationale: {rationale}")
                    if p.get("proposed_text"):
                        preview = p["proposed_text"][:120]
                        print(f"      Proposed:  {preview}...")
                print(f"\nProposals written to: {_PROPOSALS_PATH}")
                print(
                    "To accept: edit the file and change "
                    '"status": "proposed" to "status": "accepted",\n'
                    "then run: python -m nova_services.self_improve "
                    "--apply-proposals")
            else:
                print("\nNo prompt revision proposals generated "
                      "(no matching issue patterns).")

        print(plan_text)
        print(f"\nPlan written to: {_PLAN_PATH}")
        print(f"JSON data: {_PLAN_JSON}")

        last_exit_code = _exit_code_for_analysis(analysis)

        # Save iteration state
        if max_iterations > 1:
            _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            state_data = {
                "iteration": iteration,
                "max_iterations": max_iterations,
                "exit_code": last_exit_code,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "issue_count": analysis["issue_count"],
            }
            state_path.write_text(
                json.dumps(state_data, indent=2) + "\n",
                encoding="utf-8")

        # Stop early if clean
        if last_exit_code == 0:
            if max_iterations > 1:
                print(f"\nClean run on iteration {iteration} — stopping.")
            break

    return last_exit_code


if __name__ == "__main__":
    sys.exit(main())
