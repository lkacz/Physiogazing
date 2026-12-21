"""BIDS readiness helpers shared by UI, reports, and automation.

These helpers do not write BIDS files.  They only describe export blockers and
fallbacks early enough for the user, AI guidance, and preflight surfaces to
point to the right owner UI.
"""
from __future__ import annotations

import math
from typing import Any

from nova_services.study_model import is_unfilled_builder_slot


RECORDING_METADATA_LOCATION = (
    "Recording browser -> right-click recording -> Edit Recording Metadata"
)
STUDY_METADATA_LOCATION = "Study Settings -> BIDS / Shareable Dataset metadata"
KNOWN_LICENSES = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0",
}


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _metadata_dict(
    study: Any,
    bids_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if bids_metadata is not None:
        return dict(bids_metadata)
    raw_metadata = getattr(study, "bids_metadata", None)
    if raw_metadata is None:
        return {}
    if hasattr(raw_metadata, "__dict__"):
        return dict(vars(raw_metadata))
    if isinstance(raw_metadata, dict):
        return dict(raw_metadata)
    return {}


def _clean_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    else:
        try:
            values = list(value)
        except TypeError:
            values = [value]
    return [_clean_text(item) for item in values if _clean_text(item)]


def _license_normalization_hint(value: str) -> dict[str, Any]:
    text = _clean_text(value)
    if not text:
        return {
            "value": "",
            "known": False,
            "normalized_suggestion": None,
        }
    upper = text.upper().replace("_", "-").replace(" ", "-")
    upper = upper.replace("CC-BY.04", "CC-BY-4.0")
    upper = upper.replace("CC-BY-04", "CC-BY-4.0")
    upper = upper.replace("CC0.10", "CC0-1.0")
    upper = upper.replace("CC0-10", "CC0-1.0")
    if upper in KNOWN_LICENSES:
        suggestion = upper
    elif text in KNOWN_LICENSES:
        suggestion = text
    else:
        suggestion = None
    return {
        "value": text,
        "known": bool(suggestion and suggestion == text),
        "normalized_suggestion": (
            suggestion if suggestion and suggestion != text else None
        ),
    }


def _study_metadata_issue(
    *,
    field: str,
    status: str,
    severity: str,
    message: str,
    value: Any = None,
) -> dict[str, Any]:
    return {
        "field": field,
        "status": status,
        "severity": severity,
        "value": value,
        "location": STUDY_METADATA_LOCATION,
        "message": message,
    }


def collect_bids_study_metadata_readiness(
    study: Any,
    *,
    bids_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect BIDS/shareable-dataset metadata warnings without writing files.

    The raw BIDS writer has a few deliberate fallbacks, for example using the
    study name as the dataset ``Name``.  This readiness block reports those
    fallbacks early as warnings so users can decide whether the generated
    dataset metadata is scientifically acceptable before export.
    """

    metadata = _metadata_dict(study, bids_metadata)
    study_name = _clean_text(getattr(study, "study_name", ""))
    dataset_name = _clean_text(metadata.get("dataset_name", ""))
    description = _clean_text(metadata.get("description", ""))
    license_value = _clean_text(metadata.get("license", ""))
    authors = _clean_list(metadata.get("authors", []))

    fields: dict[str, dict[str, Any]] = {}
    warning_issues: list[dict[str, Any]] = []

    effective_dataset_name = dataset_name or study_name
    fields["dataset_name"] = {
        "present": bool(dataset_name),
        "effective_value": effective_dataset_name,
        "source": "bids_metadata.dataset_name" if dataset_name else "study.study_name",
        "fallback_used": not bool(dataset_name),
        "location": STUDY_METADATA_LOCATION,
    }
    if not dataset_name:
        status = "fallback_study_name" if study_name else "missing"
        severity = "warning" if study_name else "critical"
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.dataset_name",
            status=status,
            severity=severity,
            value=effective_dataset_name,
            message=(
                "BIDS dataset name is not set; export will use the study name "
                f"{study_name!r}."
                if study_name
                else (
                    "BIDS dataset name is missing and no study name fallback "
                    "is available."
                )
            ),
        ))

    fields["description"] = {
        "present": bool(description),
        "effective_value": description or "No description provided.",
        "source": "bids_metadata.description" if description else "export_fallback",
        "fallback_used": not bool(description),
        "location": STUDY_METADATA_LOCATION,
    }
    if not description:
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.description",
            status="missing",
            severity="warning",
            message=(
                "BIDS dataset description is missing; README export will use "
                "'No description provided.'"
            ),
        ))

    license_hint = _license_normalization_hint(license_value)
    fields["license"] = {
        "present": bool(license_value),
        "value": license_value,
        "known": license_hint["known"],
        "normalized_suggestion": license_hint["normalized_suggestion"],
        "location": STUDY_METADATA_LOCATION,
    }
    if not license_value:
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.license",
            status="missing",
            severity="warning",
            message=(
                "BIDS license is missing; dataset_description.json will omit "
                "the RECOMMENDED License field. Shareable dataset exports also "
                "omit license from CITATION.cff."
            ),
        ))
    elif license_hint["normalized_suggestion"]:
        suggestion = str(license_hint["normalized_suggestion"])
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.license",
            status="normalization_suggested",
            severity="warning",
            value=license_value,
            message=(
                f"BIDS license value {license_value!r} is unusual; consider "
                f"using {suggestion!r}."
            ),
        ))
    elif not license_hint["known"] and "://" not in license_value:
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.license",
            status="custom_or_unknown",
            severity="info",
            value=license_value,
            message=(
                f"BIDS license value {license_value!r} is not one of the "
                "built-in SPDX choices; confirm that this custom value is intended."
            ),
        ))

    fields["authors"] = {
        "present": bool(authors),
        "count": len(authors),
        "value": authors,
        "location": STUDY_METADATA_LOCATION,
    }
    if not authors:
        warning_issues.append(_study_metadata_issue(
            field="bids_metadata.authors",
            status="missing",
            severity="warning",
            message=(
                "BIDS authors are missing; dataset_description.json will omit "
                "the RECOMMENDED Authors field, and shareable dataset exports "
                "will produce a CITATION.cff with no authors."
            ),
        ))

    return {
        "fields": fields,
        "dataset_name_effective": effective_dataset_name,
        "dataset_name_fallback_used": not bool(dataset_name),
        "description_present": bool(description),
        "license_present": bool(license_value),
        "authors_count": len(authors),
        "warning_issue_count": len(warning_issues),
        "warning_issues": warning_issues,
        "owner_location": STUDY_METADATA_LOCATION,
    }


def _source_hint(source_paths: Any) -> str:
    paths = [_clean_text(path) for path in (source_paths or []) if _clean_text(path)]
    if not paths:
        return ""
    first = paths[0].replace("\\", "/").rstrip("/")
    parts = [part for part in first.split("/") if part]
    if len(paths) > 1:
        return parts[-2] if len(parts) >= 2 else ""
    return parts[-1] if parts else ""


def build_recording_display_label(
    recording: Any,
    *,
    participant_id: str = "",
    session_label: str = "",
) -> str:
    """Return a compact human-facing label for a recording."""

    rec_id = _clean_text(getattr(recording, "id", ""))
    rec_label = _clean_text(getattr(recording, "recording_label", ""))
    rec_format = _clean_text(getattr(recording, "format", ""))
    source_paths = list(getattr(recording, "source_paths", []) or [])
    file_count = len(source_paths)

    tail = ""
    if rec_label:
        tail = rec_label
        if file_count > 1:
            tail = f"{tail} ({file_count} files)"
    else:
        tail = _source_hint(source_paths) or rec_format or rec_id

    parts: list[str] = []
    for part in (participant_id, session_label, tail):
        text = _clean_text(part)
        if text and text not in parts:
            parts.append(text)
    if parts:
        return " / ".join(parts)
    return rec_id or "recording"


def sampling_frequency_issue_for_recording(
    recording: Any,
    *,
    display_label: str = "",
    participant_id: str = "",
    session_label: str = "",
) -> dict[str, Any] | None:
    """Return a structured BIDS SamplingFrequency issue, if any."""

    value = getattr(recording, "sampling_frequency_hz", None)
    status = ""
    if value is None:
        status = "missing"
    else:
        try:
            frequency = float(value)
        except (TypeError, ValueError):
            status = "not_numeric"
        else:
            if not math.isfinite(frequency) or frequency <= 0:
                status = "not_positive_finite"
            else:
                return None

    rec_id = _clean_text(getattr(recording, "id", ""))
    label = display_label or build_recording_display_label(
        recording,
        participant_id=participant_id,
        session_label=session_label,
    )
    if status == "missing":
        detail = "is missing"
    elif status == "not_numeric":
        detail = f"is not numeric ({value!r})"
    else:
        detail = f"must be positive and finite ({value!r})"
    return {
        "recording_id": rec_id,
        "display_label": label,
        "participant_id": _clean_text(participant_id),
        "session_label": _clean_text(session_label),
        "field": "recording.sampling_frequency_hz",
        "status": status,
        "value": value,
        "severity": "critical",
        "location": RECORDING_METADATA_LOCATION,
        "message": (
            f"BIDS SamplingFrequency for {label} {detail}. "
            "Set recording.sampling_frequency_hz before BIDS export."
        ),
    }


def _effective_task_label(
    *,
    session_task_label: Any,
    study_task_name: Any,
) -> dict[str, Any]:
    session_task = _clean_text(session_task_label)
    study_task = _clean_text(study_task_name)
    if session_task:
        effective = session_task
        source = "session.task_label"
        fallback_used = False
    elif study_task:
        effective = study_task
        source = "bids_metadata.task_name"
        fallback_used = False
    else:
        effective = "task-unknown"
        source = "fallback"
        fallback_used = True
    return {
        "session_task_label": session_task,
        "bids_task_name": study_task,
        "effective_task_label_for_export": effective,
        "source": source,
        "fallback_used": fallback_used,
    }


def _recording_contexts(study: Any) -> list[tuple[str, str, Any, Any]]:
    contexts: list[tuple[str, str, Any, Any]] = []
    participants = getattr(study, "participants", {}) or {}
    if not isinstance(participants, dict):
        return contexts
    for participant_id, participant in participants.items():
        sessions = getattr(participant, "sessions", {}) or {}
        if not isinstance(sessions, dict):
            continue
        for session_key, session in sessions.items():
            session_label = _clean_text(getattr(session, "label", "")) or _clean_text(
                session_key
            )
            for recording in getattr(session, "recordings", []) or []:
                if is_unfilled_builder_slot(study, recording):
                    continue
                contexts.append((_clean_text(participant_id), session_label, session, recording))
    return contexts


def collect_bids_recording_readiness(
    study: Any,
    *,
    bids_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect per-recording BIDS readiness without touching export files."""

    metadata = _metadata_dict(study, bids_metadata)

    study_task_name = metadata.get("task_name", "")
    recordings: list[dict[str, Any]] = []
    sampling_issues: list[dict[str, Any]] = []
    task_fallbacks: list[dict[str, Any]] = []
    filename_warnings: list[dict[str, Any]] = []

    for participant_id, session_label, session, recording in _recording_contexts(study):
        label = build_recording_display_label(
            recording,
            participant_id=participant_id,
            session_label=session_label,
        )
        sampling_issue = sampling_frequency_issue_for_recording(
            recording,
            display_label=label,
            participant_id=participant_id,
            session_label=session_label,
        )
        if sampling_issue is not None:
            sampling_issues.append(sampling_issue)

        task_label = _effective_task_label(
            session_task_label=getattr(session, "task_label", ""),
            study_task_name=study_task_name,
        )
        rec_id = _clean_text(getattr(recording, "id", ""))
        if task_label["fallback_used"]:
            issue = {
                "recording_id": rec_id,
                "display_label": label,
                "participant_id": participant_id,
                "session_label": session_label,
                "field": "session.task_label or bids_metadata.task_name",
                "status": "fallback_task_unknown",
                "severity": "warning",
                "location": (
                    "Session metadata task label or "
                    "Study Settings -> BIDS task_name"
                ),
                "message": (
                    f"BIDS export will use task-unknown for {label} because no "
                    "session task label or study BIDS task_name is set."
                ),
            }
            task_fallbacks.append(issue)
            filename_warnings.append(issue)

        tracksys = _clean_text(getattr(recording, "tracksys_label", ""))
        if _clean_text(getattr(recording, "bids_datatype", "")) == "motion" and not tracksys:
            issue = {
                "recording_id": rec_id,
                "display_label": label,
                "participant_id": participant_id,
                "session_label": session_label,
                "field": "recording.tracksys_label",
                "status": "fallback_tracksys_default",
                "severity": "warning",
                "location": RECORDING_METADATA_LOCATION,
                "message": (
                    f"BIDS motion export will use tracksys-default for {label}. "
                    "Set recording.tracksys_label if a device-specific tracking "
                    "system label is required."
                ),
            }
            filename_warnings.append(issue)

        recordings.append({
            "recording_id": rec_id,
            "display_label": label,
            "participant_id": participant_id,
            "session_label": session_label,
            "bids_datatype": _clean_text(getattr(recording, "bids_datatype", "")),
            "bids_suffix": _clean_text(getattr(recording, "bids_suffix", "")),
            "sampling_frequency_hz": getattr(recording, "sampling_frequency_hz", None),
            "sampling_frequency_status": (
                "valid" if sampling_issue is None else sampling_issue["status"]
            ),
            "sampling_frequency_issue": sampling_issue,
            "task_label": task_label,
            "tracksys_label": tracksys,
        })

    blocking_issues = list(sampling_issues)
    return {
        "total_recordings": len(recordings),
        "recordings": recordings,
        "sampling_frequency_complete": not sampling_issues,
        "sampling_frequency_present_count": len(recordings) - len(sampling_issues),
        "sampling_frequency_issue_count": len(sampling_issues),
        "sampling_frequency_issues": sampling_issues,
        "task_label_fallback_count": len(task_fallbacks),
        "task_label_fallbacks": task_fallbacks,
        "filename_warning_count": len(filename_warnings),
        "filename_warnings": filename_warnings,
        "blocking_issue_count": len(blocking_issues),
        "blocking_issues": blocking_issues,
        "owner_locations": {
            "recording_metadata": RECORDING_METADATA_LOCATION,
            "study_metadata": STUDY_METADATA_LOCATION,
        },
    }
