from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from nova_services.study_model import is_unfilled_builder_slot

logger = logging.getLogger(__name__)

_TIER1_IMPORT_FORMATS = {"labchart_mat", "edf", "generic_text", "adicht"}


@dataclass(frozen=True)
class Tier1ExportContext:
    study_default_payload: dict[str, Any] | None
    recording_count: int
    custom_recording_count: int
    manual_edit_summary: dict[str, dict[str, Any]] | None
    manual_edit_recording_count: int
    total_manual_edits: int

    @property
    def has_tier1_processing(self) -> bool:
        return (
            self.study_default_payload is not None
            or self.recording_count > 0
            or bool(self.manual_edit_summary)
        )


def _ordered_unique_strings(values: Any) -> list[str]:
    """Return non-empty strings in input order without duplicates."""
    restored: list[str] = []
    seen: set[str] = set()
    if not isinstance(values, (list, tuple, set)):
        return restored
    for item in values:
        if not isinstance(item, str):
            continue
        value = item.strip()
        if not value or value in seen:
            continue
        restored.append(value)
        seen.add(value)
    return restored


def _get_tier1_import_recording_ids(study: Any) -> list[str]:
    """Return study recording IDs that use the Tier 1 import path."""
    recording_ids: list[str] = []
    seen: set[str] = set()
    if study is None or not hasattr(study, "participants"):
        return recording_ids

    try:
        participants = getattr(study, "participants", {})
        if not isinstance(participants, dict):
            return recording_ids
        for participant in participants.values():
            sessions = getattr(participant, "sessions", {})
            if not isinstance(sessions, dict):
                continue
            for session in sessions.values():
                recordings = getattr(session, "recordings", [])
                if not isinstance(recordings, list):
                    continue
                for recording in recordings:
                    if is_unfilled_builder_slot(study, recording):
                        continue
                    rec_id = str(getattr(recording, "id", "") or "").strip()
                    rec_format = str(getattr(recording, "format", "") or "").strip()
                    if (
                        rec_id
                        and rec_format in _TIER1_IMPORT_FORMATS
                        and rec_id not in seen
                    ):
                        recording_ids.append(rec_id)
                        seen.add(rec_id)
    except Exception:
        logger.exception("Failed to enumerate Tier 1 import-path recording IDs")

    return recording_ids


def _coerce_tier1_signal_inventory(
    tier1_signal_inventory: Any,
) -> dict[str, list[str]]:
    """Return a stable recording -> raw-signal-id map."""
    if tier1_signal_inventory in (None, {}):
        return {}
    if not isinstance(tier1_signal_inventory, dict):
        logger.warning(
            "Tier 1 signal inventory has unexpected type %s; "
            "treating study-wide Tier 1 inventory as unknown.",
            type(tier1_signal_inventory).__name__,
        )
        return {}

    restored: dict[str, list[str]] = {}
    for recording_id, raw_signal_ids in tier1_signal_inventory.items():
        rec_id = str(recording_id or "").strip()
        if not rec_id:
            continue
        restored[rec_id] = _ordered_unique_strings(raw_signal_ids)
    return restored


def _coerce_non_negative_int(
    value: Any,
    *,
    field_name: str,
) -> tuple[int, bool]:
    """Return a non-negative integer field plus whether coercion was valid."""
    try:
        coerced = int(value or 0)
    except (TypeError, ValueError):
        logger.warning(
            "Tier 1 settings report field %s has invalid value %r; "
            "study-wide Tier 1 readiness will treat the report as incomplete.",
            field_name,
            value,
        )
        return 0, False
    if coerced < 0:
        logger.warning(
            "Tier 1 settings report field %s has negative value %r; "
            "study-wide Tier 1 readiness will treat the report as incomplete.",
            field_name,
            value,
        )
        return 0, False
    return coerced, True


def build_tier1_study_export_readiness(
    *,
    study: Any,
    tier1_settings_report: Any = None,
    tier1_signal_inventory: Any = None,
    analysis_state: Any = None,
) -> dict[str, Any]:
    """Return shared study-wide Tier 1 export-readiness truth."""
    import_recording_ids = _get_tier1_import_recording_ids(study)

    inventory_source = tier1_signal_inventory
    if inventory_source is None:
        if analysis_state is None and study is not None:
            analysis_state = getattr(study, "analysis_state", None)
        if analysis_state is None:
            inventory_source = None
        elif isinstance(analysis_state, dict):
            inventory_source = analysis_state.get(
                "per_recording_tier1_signal_inventory",
                {},
            )
        else:
            logger.warning(
                "Study analysis_state has unexpected type %s; "
                "treating study-wide Tier 1 inventory as unknown.",
                type(analysis_state).__name__,
            )
            inventory_source = None

    inventory = _coerce_tier1_signal_inventory(inventory_source)
    missing_inventory_ids = [
        recording_id
        for recording_id in import_recording_ids
        if recording_id not in inventory
    ]
    inventory_tier1_recording_ids = [
        recording_id
        for recording_id in import_recording_ids
        if inventory.get(recording_id)
    ]
    expected_tier1_total = len(inventory_tier1_recording_ids)

    tier1_total = 0
    tier1_with_provenance = 0
    missing_provenance_ids: list[str] = []
    report_available = isinstance(tier1_settings_report, dict)
    report_complete = False
    report_consistency_detail = ""
    if report_available:
        # ``recordings_missing_provenance`` is only required to be
        # *present* when there are entries to report. An absent field
        # means "nothing is missing" — equivalent to an empty list.
        # Treating absence as "report incomplete" caused a false
        # blocking-error on perfectly clean Tier 1 reports.
        coverage_fields_present = all(
            field_name in tier1_settings_report
            for field_name in (
                "tier1_recordings_total",
                "tier1_recordings_with_provenance",
            )
        )
        tier1_total, tier1_total_valid = _coerce_non_negative_int(
            tier1_settings_report.get("tier1_recordings_total", 0),
            field_name="tier1_recordings_total",
        )
        tier1_with_provenance, tier1_with_provenance_valid = _coerce_non_negative_int(
            tier1_settings_report.get("tier1_recordings_with_provenance", 0),
            field_name="tier1_recordings_with_provenance",
        )
        missing_entries = tier1_settings_report.get(
            "recordings_missing_provenance",
            [],
        )
        missing_entries_valid = missing_entries in (None, []) or isinstance(
            missing_entries,
            list,
        )
        if isinstance(missing_entries, list):
            missing_provenance_ids = [
                str(entry.get("recording_id", "")).strip()
                for entry in missing_entries
                if isinstance(entry, dict)
                and str(entry.get("recording_id", "")).strip()
            ]
        elif missing_entries not in (None, []):
            logger.warning(
                "Tier 1 settings report field recordings_missing_provenance "
                "has unexpected type %s; study-wide Tier 1 readiness will "
                "treat the report as incomplete.",
                type(missing_entries).__name__,
            )

        report_complete = (
            coverage_fields_present
            and tier1_total_valid
            and tier1_with_provenance_valid
            and missing_entries_valid
        )
        expected_missing_provenance_count = max(
            tier1_total - tier1_with_provenance,
            0,
        )
        if report_complete:
            if tier1_total != expected_tier1_total:
                report_consistency_detail = (
                    "Tier 1 settings report covers "
                    f"{tier1_total} raw-signal recording(s), but inventory "
                    "identifies "
                    f"{expected_tier1_total} import-path recording(s) with "
                    "Tier 1 raw signals."
                )
            elif tier1_with_provenance > tier1_total:
                report_consistency_detail = (
                    "Tier 1 settings provenance coverage is internally "
                    "inconsistent."
                )
            elif expected_missing_provenance_count != len(missing_provenance_ids):
                report_consistency_detail = (
                    "Tier 1 settings provenance coverage is internally "
                    "inconsistent."
                )
    elif tier1_settings_report is not None:
        logger.warning(
            "Tier 1 settings report has unexpected type %s; "
            "study-wide Tier 1 readiness cannot confirm provenance coverage.",
            type(tier1_settings_report).__name__,
        )

    blocking_errors: list[str] = []
    if missing_inventory_ids:
        blocking_errors.append(
            "Tier 1 raw-signal inventory is unknown for "
            f"{len(missing_inventory_ids)} import-path recording(s): "
            + ", ".join(missing_inventory_ids[:5])
            + ". Load these recordings once before exporting "
            "study-wide analytical data."
        )
    if expected_tier1_total and not report_available:
        blocking_errors.append(
            "Tier 1 settings provenance coverage could not be resolved for "
            "study-wide export readiness. Refresh the study state before "
            "exporting analytical data."
        )
    elif expected_tier1_total and not report_complete:
        blocking_errors.append(
            "Tier 1 settings provenance coverage is incomplete for "
            "study-wide export readiness. Rebuild the Tier 1 settings report "
            "before exporting analytical data."
        )
    elif report_consistency_detail:
        blocking_errors.append(
            report_consistency_detail
            + " Rebuild the Tier 1 settings report before exporting "
            "analytical data."
        )
    elif missing_provenance_ids:
        blocking_errors.append(
            "Tier 1 settings provenance is missing for "
            f"{len(missing_provenance_ids)} raw-signal recording(s): "
            + ", ".join(missing_provenance_ids[:5])
            + ". Re-run Tier 1 before exporting study-wide analytical data."
        )

    if not import_recording_ids:
        status = "pass"
        detail = "no import-path Tier 1 recordings in study"
    elif missing_inventory_ids:
        status = "fail"
        detail = (
            f"inventory missing for {len(missing_inventory_ids)}/"
            f"{len(import_recording_ids)} import-path recording(s)"
        )
    elif expected_tier1_total and not report_available:
        status = "fail"
        detail = "Tier 1 settings provenance coverage could not be resolved"
    elif expected_tier1_total and not report_complete:
        status = "fail"
        detail = "Tier 1 settings provenance coverage is incomplete"
    elif report_consistency_detail:
        status = "fail"
        detail = report_consistency_detail
    elif expected_tier1_total == 0:
        status = "pass"
        detail = "loaded import-path recordings contained no Tier 1 raw channels"
    elif missing_provenance_ids:
        status = "fail"
        detail = (
            f"{tier1_with_provenance}/{tier1_total} raw-signal recording(s) "
            "backed by current Tier 1 provenance"
        )
    else:
        status = "pass"
        detail = (
            f"{tier1_with_provenance}/{max(tier1_total, 1)} raw-signal "
            "recording(s) backed by current Tier 1 provenance"
        )

    return {
        "ready": not bool(blocking_errors),
        "tier1_import_recordings_total": len(import_recording_ids),
        "tier1_recordings_total": tier1_total,
        "tier1_recordings_with_provenance": tier1_with_provenance,
        "tier1_recordings_missing_provenance_count": len(missing_provenance_ids),
        "tier1_recordings_missing_provenance": missing_provenance_ids,
        "tier1_recordings_missing_inventory": missing_inventory_ids,
        "status": status,
        "detail": detail,
        "blocked": bool(blocking_errors),
        "blocking_errors": blocking_errors,
    }


def _coerce_report_recordings(
    tier1_settings_report: Any,
) -> list[dict[str, Any]]:
    if tier1_settings_report is None:
        return []
    if not isinstance(tier1_settings_report, dict):
        logger.warning(
            "Tier 1 settings report has unexpected type %s; "
            "export metadata will omit Tier 1 provenance context.",
            type(tier1_settings_report).__name__,
        )
        return []

    raw_recordings = tier1_settings_report.get("recordings", [])
    if raw_recordings in (None, []):
        return []
    if not isinstance(raw_recordings, list):
        logger.warning(
            "Tier 1 settings report recordings has unexpected type %s; "
            "export metadata will omit per-recording Tier 1 context.",
            type(raw_recordings).__name__,
        )
        return []

    recordings: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_recordings):
        if not isinstance(entry, dict):
            logger.warning(
                "Tier 1 settings report recordings[%d] has unexpected type %s; "
                "entry skipped from export metadata.",
                idx,
                type(entry).__name__,
            )
            continue
        recordings.append(entry)
    return recordings


def _summarise_channel_edits(channel_payload: Any) -> dict[str, int] | None:
    if channel_payload is None:
        return None

    if hasattr(channel_payload, "summary") and callable(channel_payload.summary):
        summary = channel_payload.summary()
        if isinstance(summary, dict):
            return {
                "peaks_added": int(summary.get("peaks_added", 0) or 0),
                "peaks_removed": int(summary.get("peaks_removed", 0) or 0),
                "reclassified": int(summary.get("reclassified", 0) or 0),
                "peaks_moved": int(summary.get("peaks_moved", 0) or 0),
            }

    if not isinstance(channel_payload, dict):
        return None

    if any(
        key in channel_payload
        for key in ("peaks_added", "peaks_removed", "reclassified", "peaks_moved")
    ):
        return {
            "peaks_added": int(channel_payload.get("peaks_added", 0) or 0),
            "peaks_removed": int(channel_payload.get("peaks_removed", 0) or 0),
            "reclassified": int(channel_payload.get("reclassified", 0) or 0),
            "peaks_moved": int(channel_payload.get("peaks_moved", 0) or 0),
        }

    edits = channel_payload.get("edits")
    if not isinstance(edits, list):
        return None

    counts = {
        "peaks_added": 0,
        "peaks_removed": 0,
        "reclassified": 0,
        "peaks_moved": 0,
    }
    for edit in edits:
        if not isinstance(edit, dict):
            continue
        edit_type = str(
            edit.get("edit_type")
            or edit.get("type")
            or "",
        ).strip().lower()
        if edit_type == "add_peak":
            counts["peaks_added"] += 1
        elif edit_type == "remove_peak":
            counts["peaks_removed"] += 1
        elif edit_type == "reclassify":
            counts["reclassified"] += 1
        elif edit_type == "move_peak":
            counts["peaks_moved"] += 1

    if any(counts.values()):
        return counts
    return None


def _summarise_raw_manual_edits(
    tier1_manual_edits: Any,
) -> dict[str, dict[str, Any]] | None:
    if tier1_manual_edits in (None, {}):
        return None
    if not isinstance(tier1_manual_edits, dict):
        logger.warning(
            "Tier 1 manual edits export payload has unexpected type %s; "
            "manual edit summary omitted from export metadata.",
            type(tier1_manual_edits).__name__,
        )
        return None

    summary_by_recording: dict[str, dict[str, Any]] = {}
    for recording_id, channel_map in tier1_manual_edits.items():
        if not isinstance(channel_map, dict):
            logger.warning(
                "Tier 1 manual edits for recording %r has unexpected type %s; "
                "recording skipped from export metadata.",
                recording_id,
                type(channel_map).__name__,
            )
            continue
        channel_summary: dict[str, Any] = {}
        for signal_id, channel_payload in channel_map.items():
            summary = _summarise_channel_edits(channel_payload)
            if summary:
                channel_summary[str(signal_id)] = summary
        if channel_summary:
            summary_by_recording[str(recording_id)] = channel_summary

    return summary_by_recording or None


def build_tier1_export_context(
    *,
    tier1_settings_report: Any = None,
    tier1_manual_edits: Any = None,
) -> Tier1ExportContext:
    study_default_payload: dict[str, Any] | None = None
    if tier1_settings_report is not None:
        if not isinstance(tier1_settings_report, dict):
            logger.warning(
                "Tier 1 settings report has unexpected type %s; "
                "study-default Tier 1 config omitted from export metadata.",
                type(tier1_settings_report).__name__,
            )
        else:
            raw_default = tier1_settings_report.get("study_default")
            if raw_default is None:
                study_default_payload = None
            elif isinstance(raw_default, dict):
                study_default_payload = dict(raw_default)
            else:
                logger.warning(
                    "Tier 1 settings report study_default has unexpected type %s; "
                    "study-default Tier 1 config omitted from export metadata.",
                    type(raw_default).__name__,
                )

    recordings = _coerce_report_recordings(tier1_settings_report)
    manual_edit_summary: dict[str, dict[str, Any]] | None = None
    if recordings:
        summary_from_report: dict[str, dict[str, Any]] = {}
        for entry in recordings:
            recording_id = str(entry.get("recording_id", "")).strip()
            if not recording_id:
                continue
            edits = entry.get("manual_peak_edits")
            if edits in (None, {}):
                continue
            if not isinstance(edits, dict):
                logger.warning(
                    "Tier 1 settings report manual_peak_edits for recording %r "
                    "has unexpected type %s; entry omitted from export metadata.",
                    recording_id,
                    type(edits).__name__,
                )
                continue
            summary_from_report[recording_id] = dict(edits)
        manual_edit_summary = summary_from_report or None

    if manual_edit_summary is None:
        manual_edit_summary = _summarise_raw_manual_edits(tier1_manual_edits)

    custom_recording_count = sum(
        1 for entry in recordings if not bool(entry.get("uses_default", True))
    )
    manual_edit_recording_count = len(manual_edit_summary or {})
    total_manual_edits = 0
    for channel_map in (manual_edit_summary or {}).values():
        if not isinstance(channel_map, dict):
            continue
        for counts in channel_map.values():
            if not isinstance(counts, dict):
                continue
            total_manual_edits += sum(
                int(counts.get(key, 0) or 0)
                for key in ("peaks_added", "peaks_removed", "reclassified")
            )

    return Tier1ExportContext(
        study_default_payload=study_default_payload,
        recording_count=len(recordings),
        custom_recording_count=custom_recording_count,
        manual_edit_summary=manual_edit_summary,
        manual_edit_recording_count=manual_edit_recording_count,
        total_manual_edits=total_manual_edits,
    )


def build_tier1_generated_by_description(
    default_description: str,
    *,
    tier1_settings_report: Any = None,
    tier1_manual_edits: Any = None,
) -> str:
    context = build_tier1_export_context(
        tier1_settings_report=tier1_settings_report,
        tier1_manual_edits=tier1_manual_edits,
    )
    if not context.has_tier1_processing:
        return default_description

    parts = [
        (
            "Automated raw signal processing (ECG R-peak detection, "
            "respiratory breath detection, and pulse detection), "
            "retained NB / physiologic-range / rhythm QC evidence, "
            "artifact removal, and statistical analysis."
        ),
    ]

    if context.recording_count:
        if context.custom_recording_count:
            parts.append(
                f"Tier 1 provenance archived a study-wide default "
                f"configuration across {context.recording_count} recording(s), "
                f"with per-recording adjustments in "
                f"{context.custom_recording_count} recording(s)."
            )
        else:
            parts.append(
                f"Tier 1 provenance archived one study-wide default "
                f"configuration used across {context.recording_count} "
                f"recording(s)."
            )

    if context.total_manual_edits:
        parts.append(
            f"Manual peak corrections were recorded for "
            f"{context.manual_edit_recording_count} recording(s) "
            f"({context.total_manual_edits} total edits)."
        )

    return " ".join(parts)
