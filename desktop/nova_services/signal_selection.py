"""Helpers for resolving study and recording signal selections."""

from __future__ import annotations

from typing import Any, Iterable

from nova_research.signal_identity import format_display_name


def _normalise_signal_ids(values: Iterable[str] | None) -> list[str]:
    if values is None:
        return []
    normalised: list[str] = []
    seen: set[str] = set()
    for value in values:
        signal_id = str(value or "").strip()
        if signal_id and signal_id not in seen:
            normalised.append(signal_id)
            seen.add(signal_id)
    return normalised


def resolve_preselected_signal_ids(
    available: Iterable[str],
    preselected: Iterable[str] | None,
) -> set[str]:
    """Resolve stored selection values to full signal IDs in *available*."""

    available_ids = _normalise_signal_ids(available)
    if preselected is None:
        return set(available_ids)

    selected_values = set(_normalise_signal_ids(preselected))
    resolved = {name for name in selected_values if name in available_ids}

    display_to_ids: dict[str, list[str]] = {}
    for signal_id in available_ids:
        display_to_ids.setdefault(format_display_name(signal_id), []).append(signal_id)

    for value in selected_values - resolved:
        candidates = display_to_ids.get(value)
        if candidates is None:
            candidates = display_to_ids.get(format_display_name(value))
        if candidates is not None and len(candidates) == 1:
            resolved.add(candidates[0])

    return resolved


def is_epoch_level_signal(series: Any) -> bool:
    """Return True for pre-aggregated epoch feature signals.

    Tier 1 motion and generic raw processors emit epoch-level aggregates such
    as RMS, vector magnitude, and activity counts. They are valid
    review/export signals, but Tier 2 beat/outlier detection and retained QC
    masks are not meaningful for them.
    """

    metadata = getattr(series, "metadata", {}) or {}
    return isinstance(metadata, dict) and "epoch_duration_sec" in metadata


def selected_signal_ids_for_available(
    available: Iterable[str],
    study_selected: Iterable[str] | None,
    current_selected: Iterable[str] | None = None,
    *,
    merge_current_when_study_matches: bool = False,
) -> list[str]:
    """Return ordered selected IDs for an available signal list.

    ``study_selected`` is authoritative when it matches the available list.
    ``current_selected`` is used as a recovery path for active recordings
    whose study-wide selection is stale.  Set
    ``merge_current_when_study_matches`` for study-level picker views that
    should show both the stored study selection and the active recording
    selection.  A non-empty stale study selection does not auto-select newly
    discovered available signals; it falls back only to a current-recording
    selection that can be resolved.  An explicit empty selection remains empty.
    """

    available_ids = _normalise_signal_ids(available)
    current_resolved = resolve_preselected_signal_ids(
        available_ids,
        current_selected or [],
    )
    if study_selected is None:
        resolved = current_resolved or set(available_ids)
        return [name for name in available_ids if name in resolved]

    study_values = _normalise_signal_ids(study_selected)
    study_resolved = resolve_preselected_signal_ids(available_ids, study_values)
    if study_resolved:
        resolved = (
            study_resolved | current_resolved
            if merge_current_when_study_matches
            else study_resolved
        )
        return [name for name in available_ids if name in resolved]
    if not study_values:
        return []
    if current_resolved:
        return [name for name in available_ids if name in current_resolved]
    return []
