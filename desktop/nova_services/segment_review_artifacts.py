"""Shared provenance helpers for segment-scoped review exports."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from nova_services.segment_review import effective_segment_signal_status
from nova_services.study_model import StudyFile, is_unfilled_builder_slot


def _study_recording_ids(study: StudyFile) -> set[str]:
    recording_ids: set[str] = set()
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for recording in session.recordings:
                if is_unfilled_builder_slot(study, recording):
                    continue
                recording_id = str(recording.id or "").strip()
                if recording_id:
                    recording_ids.add(recording_id)
    return recording_ids


def filter_analysis_cache_to_study_recordings(
    study: StudyFile,
    analysis_cache: dict[str, Any] | None,
) -> dict[str, Any]:
    """Drop analysis-cache entries for recordings that are not in ``study``."""
    if not analysis_cache:
        return {}
    recording_ids = _study_recording_ids(study)
    return {
        str(recording_id): rec_data
        for recording_id, rec_data in analysis_cache.items()
        if str(recording_id) in recording_ids
    }


def _segment_result_identity(segment_result: Any) -> tuple[str, str]:
    """Return ``(segment_id, segment_name)`` from a stored segment result."""
    if isinstance(segment_result, dict):
        segment_id = str(segment_result.get("segment_id") or "").strip()
        segment_name = str(
            segment_result.get("segment_name")
            or segment_result.get("name")
            or ""
        ).strip()
        segment_def = segment_result.get("segment_def")
        if isinstance(segment_def, dict):
            segment_id = segment_id or str(segment_def.get("id") or "").strip()
            segment_name = (
                segment_name or str(segment_def.get("name") or "").strip()
            )
        return segment_id, segment_name
    segment_def = getattr(segment_result, "segment_def", None)
    segment_id = str(getattr(segment_def, "id", "") or "").strip()
    segment_name = str(getattr(segment_def, "name", "") or "").strip()
    return segment_id, segment_name


def _segment_result_signal_stats(segment_result: Any) -> dict[str, Any]:
    if isinstance(segment_result, dict):
        signal_stats = segment_result.get("signal_stats")
    else:
        signal_stats = getattr(segment_result, "signal_stats", None)
    return signal_stats if isinstance(signal_stats, dict) else {}


def build_segment_review_artifacts(
    study: StudyFile,
    analysis_cache: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build derivative provenance for segment-scoped review decisions."""
    analysis_cache = filter_analysis_cache_to_study_recordings(study, analysis_cache)
    statuses = ("approved", "rejected", "pending", "not_applicable")
    summary_counts = {status: 0 for status in statuses}
    recordings: dict[str, Any] = {}
    source_result_cache_identity: dict[str, Any] = {}

    for rec_id, rec_data in analysis_cache.items():
        seg_results = rec_data.get("segment_results")
        if not seg_results:
            continue
        results_iter = seg_results if isinstance(seg_results, list) else [seg_results]
        signal_reviews = rec_data.get("signal_reviews")
        if not isinstance(signal_reviews, dict):
            signal_reviews = {}
        segment_signal_reviews = rec_data.get("segment_signal_reviews")
        if not isinstance(segment_signal_reviews, dict):
            segment_signal_reviews = {}

        cells: list[dict[str, Any]] = []
        recording_counts = {status: 0 for status in statuses}
        segment_result_count = 0
        segment_ids_seen: list[str] = []
        segment_names_seen: list[str] = []
        signals_seen: set[str] = set()
        for segment_result in results_iter:
            segment_id, segment_name = _segment_result_identity(segment_result)
            signal_stats = _segment_result_signal_stats(segment_result)
            if not signal_stats:
                continue
            segment_result_count += 1
            if segment_id and segment_id not in segment_ids_seen:
                segment_ids_seen.append(segment_id)
            if segment_name and segment_name not in segment_names_seen:
                segment_names_seen.append(segment_name)
            for signal_id in signal_stats:
                signal_id = str(signal_id)
                signals_seen.add(signal_id)
                status = effective_segment_signal_status(
                    segment_signal_reviews,
                    segment_id,
                    signal_id,
                    signal_review=signal_reviews,
                )
                if status not in recording_counts:
                    status = "pending"
                recording_counts[status] += 1
                summary_counts[status] += 1
                cell = {
                    "segment_id": segment_id,
                    "segment_name": segment_name,
                    "signal": signal_id,
                    "status": status,
                    "exported": status not in {"rejected", "not_applicable"},
                }
                explicit_segment = segment_signal_reviews.get(segment_id)
                explicit_review = (
                    explicit_segment.get(signal_id)
                    if isinstance(explicit_segment, dict)
                    else None
                )
                if isinstance(explicit_review, dict):
                    reason = str(explicit_review.get("reason", "") or "").strip()
                    note = str(explicit_review.get("note", "") or "").strip()
                    if reason:
                        cell["reason"] = reason
                    if note:
                        cell["note"] = note
                cells.append(cell)
        if cells:
            recordings[str(rec_id)] = {
                "signal_segment_cell_count": len(cells),
                "withheld_signal_segment_count": (
                    recording_counts["rejected"]
                    + recording_counts["not_applicable"]
                ),
                "status_counts": recording_counts,
                "cells": cells,
            }
            source_result_cache_identity[str(rec_id)] = {
                "segment_result_count": segment_result_count,
                "segment_ids": segment_ids_seen,
                "segment_names": segment_names_seen,
                "signal_count": len(signals_seen),
                "signals": sorted(signals_seen),
            }

    cell_count = sum(summary_counts.values())
    review_map_hash = hashlib.sha256(
        json.dumps(
            {
                "recordings": recordings,
                "source_result_cache_identity": source_result_cache_identity,
            },
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "schema_version": "supernova_segment_signal_review.v1",
        "review_map_hash": review_map_hash,
        "description": (
            "Segment-scoped signal review decisions applied to Physiogazing "
            "analytical derivative exports."
        ),
        "withholding_policy": (
            "Metrics are withheld for explicit segment-scoped 'rejected' and "
            "'not_applicable' decisions. Pending and approved cells remain "
            "exportable with review-status metadata."
        ),
        "summary": {
            "recording_count": len(recordings),
            "signal_segment_cell_count": cell_count,
            "withheld_signal_segment_count": (
                summary_counts["rejected"] + summary_counts["not_applicable"]
            ),
            "status_counts": summary_counts,
        },
        "source_result_cache_identity": source_result_cache_identity,
        "recordings": recordings,
    }
