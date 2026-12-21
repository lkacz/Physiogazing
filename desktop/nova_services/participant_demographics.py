"""Participant demographic prefill helpers.

These helpers extract participant-level fields from recording source metadata
without loading the full signal data. They are intentionally conservative:
source-derived values fill empty fields only unless the caller asks otherwise.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from nova_research.parsers import ENCODING_CHAIN, find_header_row, parse_metadata
from nova_services.io_service import extract_session_identity
from nova_services.study_model import StudyFile

logger = logging.getLogger(__name__)

_MAX_HEADER_LINES = 100

_IDENTITY_TO_DEMOGRAPHIC_KEY = {
    "age_yrs": "age",
    "height_cm": "height_cm",
    "weight_kg": "weight_kg",
    "sex": "sex",
    "reference": "reference",
}


def normalise_demographic_value(key: str, value: Any) -> str:
    """Return a table-friendly demographic value."""
    text = str(value or "").strip()
    if not text:
        return ""
    if key == "sex":
        low = text.strip().lower()
        if low in {"m", "male", "man"}:
            return "male"
        if low in {"f", "female", "woman"}:
            return "female"
        if low in {"o", "other", "x", "diverse", "nonbinary", "non-binary"}:
            return "other"
        return low
    return text


def demographics_from_session_identity(identity: dict[str, Any]) -> dict[str, str]:
    """Map extracted session identity fields to participant demographics."""
    demographics: dict[str, str] = {}
    for identity_key, demo_key in _IDENTITY_TO_DEMOGRAPHIC_KEY.items():
        value = normalise_demographic_value(demo_key, identity.get(identity_key))
        if value:
            demographics[demo_key] = value
    return demographics


def _resolve_source_path(study: StudyFile, source_path: Any) -> Path:
    path = Path(str(source_path))
    if path.is_absolute():
        return path
    study_path = Path(study.study_path) if getattr(study, "study_path", "") else None
    if study_path is not None:
        return study_path.parent / path
    return path


def _read_source_metadata_header(path: Path) -> dict[str, str]:
    """Read just enough of a source file to extract NOVA-style metadata."""
    raw_lines: list[str] = []
    last_error: Exception | None = None
    for encoding in ENCODING_CHAIN:
        try:
            with path.open("r", encoding=encoding) as handle:
                raw_lines = [handle.readline() for _ in range(_MAX_HEADER_LINES)]
            break
        except (OSError, UnicodeDecodeError, UnicodeError) as exc:
            last_error = exc
            raw_lines = []
            if isinstance(exc, OSError):
                break
    if not raw_lines:
        if last_error:
            raise last_error
        return {}
    text_lines = [line.rstrip("\n\r") for line in raw_lines if line]
    header_row = find_header_row(text_lines)
    return parse_metadata(text_lines, header_row)


def demographics_from_recording_sources(
    study: StudyFile,
    recording: Any,
) -> dict[str, str]:
    """Return demographic fields discovered in one recording's source files."""
    discovered: dict[str, str] = {}
    for source_path in getattr(recording, "source_paths", []) or []:
        path = _resolve_source_path(study, source_path)
        if not path.exists():
            continue
        try:
            metadata = _read_source_metadata_header(path)
        except Exception as exc:
            logger.warning(
                "Could not read metadata header from %s while prefilling "
                "demographics (%s); the prefill may be incomplete.",
                path,
                exc,
            )
            continue
        identity = extract_session_identity(metadata)
        for key, value in demographics_from_session_identity(identity).items():
            discovered.setdefault(key, value)
    return discovered


def prefill_participant_demographics_from_recordings(
    study: StudyFile,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Fill missing participant demographics from linked recording sources.

    Returns a small summary suitable for UI messages/tests. Existing non-empty
    participant values win unless ``overwrite`` is true.
    """
    summary: dict[str, Any] = {
        "participants_checked": 0,
        "recordings_checked": 0,
        "fields_prefilled": 0,
        "conflicts": [],
    }
    participants = getattr(study, "participants", {}) or {}
    for participant_id, participant in participants.items():
        summary["participants_checked"] += 1
        candidates: dict[str, set[str]] = {}
        for session in getattr(participant, "sessions", {}).values():
            for recording in getattr(session, "recordings", []) or []:
                summary["recordings_checked"] += 1
                for key, value in demographics_from_recording_sources(
                    study,
                    recording,
                ).items():
                    candidates.setdefault(key, set()).add(value)

        demographics = getattr(participant, "demographics", None)
        if demographics is None:
            participant.demographics = {}
            demographics = participant.demographics

        for key, values in candidates.items():
            values = {value for value in values if str(value).strip()}
            if not values:
                continue
            if len(values) > 1:
                summary["conflicts"].append(
                    {
                        "participant_id": str(participant_id),
                        "field": key,
                        "values": sorted(values),
                    }
                )
                continue
            value = next(iter(values))
            current = str(demographics.get(key, "") or "").strip()
            if current and not overwrite:
                continue
            if current == value:
                continue
            demographics[key] = value
            summary["fields_prefilled"] += 1

    return summary
