"""Cross-recording comparison data collection.

Reads persisted segment_results from analysis_state to build DataFrames
suitable for table display, box plots, and trend charts.  Works with
the simplified dict format (segment_name + signal_stats), not live
SegmentResult objects.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nova_services.segment_result_persistence import SEGMENT_RESULTS_CONTEXT_VERSION
from nova_services.study_model import is_unfilled_builder_slot


def collect_available_segment_names(
    study: Any,
    analysis_state: dict[str, Any],
) -> list[str]:
    """Return the union of segment names across all recordings."""
    per_recording = analysis_state.get("per_recording", {})
    if not isinstance(per_recording, dict):
        return []
    names: set[str] = set()
    for rec_state in per_recording.values():
        if not isinstance(rec_state, dict):
            continue
        seg_results = rec_state.get("segment_results", [])
        if not isinstance(seg_results, list):
            continue
        for seg in seg_results:
            if isinstance(seg, dict) and "segment_name" in seg:
                names.add(str(seg["segment_name"]))
    return sorted(names)


def collect_cross_recording_stats(
    study: Any,
    analysis_state: dict[str, Any],
    signals: list[str],
    segment_name: str,
    metric: str = "mean",
) -> pd.DataFrame:
    """Build a DataFrame with one row per recording, columns per signal.

    Parameters
    ----------
    study : StudyFile
        The study (used to enumerate recordings and get metadata).
    analysis_state : dict
        The study's ``analysis_state`` dict (after state sync).
    signals : list[str]
        Signal IDs to include as columns.
    segment_name : str
        Which segment to extract metrics from.
    metric : str
        Which statistic to extract (``"mean"``, ``"sd"``, ``"cv"``, etc.).

    Returns
    -------
    pd.DataFrame
        One row per recording. Columns: ``recording_id``,
        ``participant``, ``session``, ``label``, ``_stale``,
        ``_review_status``, then one column per signal ID.
    """
    per_recording = analysis_state.get("per_recording", {})
    recording_review = analysis_state.get("recording_review", {})
    stale_set = set(analysis_state.get("stale_segment_recordings", []))
    if not isinstance(per_recording, dict):
        per_recording = {}
    if not isinstance(recording_review, dict):
        recording_review = {}

    rows: list[dict[str, Any]] = []
    for participant in study.participants.values():
        for session in participant.sessions.values():
            for rec in session.recordings:
                if is_unfilled_builder_slot(study, rec):
                    continue
                row: dict[str, Any] = {
                    "recording_id": rec.id,
                    "participant": getattr(participant, "id", ""),
                    "session": getattr(session, "label", ""),
                    "label": getattr(rec, "recording_label", "") or getattr(rec, "format", rec.id),
                    "_stale": rec.id in stale_set,
                    "_review_status": recording_review.get(rec.id, "pending"),
                }

                rec_state = per_recording.get(rec.id, {})
                if not isinstance(rec_state, dict):
                    rec_state = {}
                seg_results = rec_state.get("segment_results", [])
                if not isinstance(seg_results, list):
                    seg_results = []
                context = rec_state.get("segment_results_context")
                if seg_results and (
                    not isinstance(context, dict)
                    or context.get("version") != SEGMENT_RESULTS_CONTEXT_VERSION
                ):
                    # Historical rows stay in the study until recomputation.
                    # Exclude them from comparison plots and group summaries.
                    row["_stale"] = True
                    seg_results = []

                # Find the matching segment
                matched_stats: dict[str, Any] = {}
                for seg in seg_results:
                    if (
                        isinstance(seg, dict)
                        and seg.get("segment_name") == segment_name
                    ):
                        matched_stats = seg.get("signal_stats", {})
                        break

                for sig in signals:
                    sig_stats = matched_stats.get(sig, {})
                    if isinstance(sig_stats, dict):
                        val = sig_stats.get(metric)
                        row[sig] = val if val is not None else np.nan
                    else:
                        row[sig] = np.nan

                rows.append(row)

    if not rows:
        cols = ["recording_id", "participant", "session", "label",
                "_stale", "_review_status"] + list(signals)
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows)
