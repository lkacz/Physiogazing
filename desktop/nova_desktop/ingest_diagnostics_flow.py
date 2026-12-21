"""Helpers for recording and surfacing ingest diagnostics."""

from __future__ import annotations

from typing import Any


def format_ingest_issue_counts(diagnostics: dict[str, Any]) -> str:
    """Summarize warning/error counts for one ingest diagnostics payload."""
    n_warnings = int(diagnostics.get("warning_count", 0))
    n_errors = int(diagnostics.get("error_count", 0))
    parts: list[str] = []
    if n_warnings:
        parts.append(f"{n_warnings} warning(s)")
    if n_errors:
        parts.append(f"{n_errors} error(s)")
    return ", ".join(parts) if parts else "no ingest issues"


def build_ingest_diagnostics_message(
    diagnostics: dict[str, Any],
    *,
    subject_label: str,
) -> str:
    """Format a user-facing warning dialog for ingest diagnostics."""
    issue_text = format_ingest_issue_counts(diagnostics)
    warn_msgs = list(diagnostics.get("warnings", []))
    err_msgs = list(diagnostics.get("errors", []))
    detail_lines: list[str] = []
    shown = 0

    if err_msgs:
        detail_lines.append("Errors:")
        for msg in err_msgs[:5]:
            detail_lines.append(f"  - {msg}")
            shown += 1
    if warn_msgs:
        detail_lines.append("Warnings:")
        for msg in warn_msgs[:5]:
            detail_lines.append(f"  - {msg}")
            shown += 1

    remaining = len(err_msgs) + len(warn_msgs) - shown
    if remaining > 0:
        detail_lines.append(f"  ... and {remaining} more")

    if detail_lines:
        return (
            f"{subject_label} completed with {issue_text}.\n\n"
            + "\n".join(detail_lines)
        )
    return f"{subject_label} completed with {issue_text}."


def record_ingest_diagnostics(
    window,
    *,
    recording_key: str,
    diagnostics: dict[str, Any],
) -> None:
    """Persist ingest diagnostics in runtime and study state."""
    has_issues = bool(diagnostics) and bool(
        diagnostics.get("warning_count", 0) or diagnostics.get("error_count", 0)
    )

    if has_issues:
        window._state.context["ingest_diagnostics"] = diagnostics
        if recording_key:
            window._state.context["ingest_diagnostics_recording"] = recording_key
    else:
        window._state.context.pop("ingest_diagnostics", None)
        window._state.context.pop("ingest_diagnostics_recording", None)

    if window._study is None or not recording_key:
        return

    store = window._study.analysis_state.get("ingest_diagnostics")
    if not isinstance(store, dict):
        store = {}

    if has_issues:
        store[recording_key] = diagnostics
        window._study.analysis_state["ingest_diagnostics"] = store
    else:
        store.pop(recording_key, None)
        if store:
            window._study.analysis_state["ingest_diagnostics"] = store
        else:
            window._study.analysis_state.pop("ingest_diagnostics", None)


def store_and_surface_ingest_diagnostics(
    window,
    session_signals,
    *,
    recording_key: str,
    load_label: str,
    message_box_cls,
    extract_diagnostics_fn=None,
    surface_dialog: bool = True,
) -> None:
    """Expose structured ingest warnings so partial loads stay visible."""
    if extract_diagnostics_fn is None:
        from nova_services.io_service import get_ingest_diagnostics

        extract_diagnostics_fn = get_ingest_diagnostics

    diagnostics = extract_diagnostics_fn(session_signals.metadata)
    record_ingest_diagnostics(
        window,
        recording_key=recording_key,
        diagnostics=diagnostics,
    )

    if not diagnostics:
        return

    n_warnings = int(diagnostics.get("warning_count", 0))
    n_errors = int(diagnostics.get("error_count", 0))
    if not (n_warnings or n_errors):
        return

    window._status_msg.setText(
        f"{load_label} completed with {format_ingest_issue_counts(diagnostics)}"
    )

    if getattr(window, "_study_batch_auto_detect", False):
        window._study_batch_ingest_issues.append(
            {
                "recording_key": recording_key,
                "warning_count": n_warnings,
                "error_count": n_errors,
            }
        )
        return

    if not surface_dialog:
        return

    message_box_cls.warning(
        window,
        "Ingest Issues",
        build_ingest_diagnostics_message(
            diagnostics,
            subject_label=load_label,
        ),
    )


def build_study_batch_ingest_message(window) -> str:
    """Summarize ingest issues encountered during study batch loading."""
    issue_count = len(window._study_batch_ingest_issues)
    lines = [
        f"Processed {window._study_batch_completed} of {window._study_batch_total} recordings.",
        "",
        f"{issue_count} recording(s) loaded with ingest issues:",
    ]
    for item in window._study_batch_ingest_issues[:10]:
        lines.append(
            f"  - {item.get('recording_key') or 'unknown'}: "
            f"{format_ingest_issue_counts(item)}"
        )
    remaining = issue_count - min(issue_count, 10)
    if remaining > 0:
        lines.append(f"  ... and {remaining} more")
    lines.extend(
        [
            "",
            "Review the recorded ingest diagnostics before trusting these results.",
        ]
    )
    return "\n".join(lines)
