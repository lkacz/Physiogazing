"""Export an active study recording's verified F7 results to a Finapres project."""

import math

from nova_services.app_metadata import APP_RELEASE_STAGE, APP_VERSION
from nova_services.finapres_means import FINAPRES_SAMPLE_POLICY, finapres_window_fields
from nova_services.finapres_processing import (
    finapres_mad_assessed_mask,
    finapres_signal_unit,
    is_finapres_measurement,
)
from nova_services.finapres_project_export import finapres_project_recording_id
from nova_services.segment_result_persistence import (
    build_segment_results_context,
    validate_segment_results_context,
)
from nova_services.segment_review import (
    effective_segment_signal_status,
    segment_signal_is_exportable,
)
from nova_services.segment_source import shift_segment_for_source
from nova_services.state_cache_keys import (
    source_hashes_from_recording,
    source_hashes_from_session,
)
from nova_services.study_service import (
    get_recording,
    source_hashes_match,
    verify_session_source_hashes,
)


def verify_study_project_sources(recording, session, uid):
    """Recheck the linked bytes in the publishing worker after any file or approval dialog."""
    saved_hashes = source_hashes_from_recording(recording)
    if saved_hashes:
        if finapres_project_recording_id(saved_hashes) != uid or not source_hashes_match(recording, use_cache=False):
            raise ValueError("The study's linked source files changed or are missing. Reopen or relink the recording before exporting.")
    elif finapres_project_recording_id(verify_session_source_hashes(session)) != uid:
        raise ValueError("The source recording changed before project export.")


def finapres_study_project_rows(study, state, signal_ids, *, allow_withdrawal=False, verify_files=True):
    """Return recording identity and the current exportable F7 means, without reprocessing."""
    recording_id = state.active_recording
    session = state.native_session_signals
    recording = get_recording(study, recording_id) if study and recording_id else None
    if session is None or recording is None or recording.format != "finapres_csv":
        raise ValueError("Open a Finapres recording in the study workspace.")
    rejected = state.recording_review.get(recording_id) == "rejected"
    if rejected and not allow_withdrawal:
        raise ValueError("This recording is marked as rejected in the study.")
    hashes = source_hashes_from_session(session)
    saved_hashes = source_hashes_from_recording(recording)
    uid = finapres_project_recording_id(hashes or saved_hashes)
    if verify_files:
        verify_study_project_sources(recording, session, uid)
    if rejected:
        return uid, []
    if any(recording_id in (state.context.get(field) or []) for field in
           ("stale_segment_recordings", "stale_qc_recordings")) or not state.segment_results:
        raise ValueError("Current segment results are required. Refresh results (F7) after any pending QC updates.")

    record_state = study.analysis_state.get("per_recording", {}).get(recording_id, {})
    context = build_segment_results_context(state, study, recording_id)
    verified, reason = validate_segment_results_context(record_state.get("segment_results_context"), context)
    if not verified:
        raise ValueError(f"Refresh results (F7) before updating the project. {reason}.")
    signal_ids = tuple(signal_ids)
    approved_signals = set(state.get_approved_signals()).intersection(signal_ids)
    signal_review = state.signal_review
    signals = {key: session.signals[key] for key in signal_ids if is_finapres_measurement(session.signals[key])}
    windows = finapres_window_fields(state.segment_defs, state.segment_notes)
    segment_reviews = state.get_segment_signal_reviews_for_recording(recording_id)
    qc_masks = (state.qc_results or {}).get("beat_masks") or {}
    source_config = state.segment_source_config
    delays = source_config.source_delays if source_config else {}
    assessed = {}
    rows = []
    for result in state.segment_results:
        segment = result.segment_def
        fields = windows[segment.id]
        local = "segment_local_processing" in result.metadata
        device_qc_counts = result.metadata.get("device_qc_excluded_by_signal", {})
        for key, signal in signals.items():
            status = effective_segment_signal_status(
                segment_reviews, segment.id, key, signal_review=signal_review,
            )
            if not segment_signal_is_exportable(status):
                continue
            # A local approval admits this window even when the signal-level
            # approval filter would otherwise exclude its signal.
            if approved_signals and key not in approved_signals and status != "approved":
                continue
            stats = result.signal_stats.get(key)
            if not stats or "mean" not in stats or "n_valid" not in stats:
                raise ValueError(f"Refresh results (F7) for '{key}' in '{segment.name}'.")
            mean = float(stats["mean"]) if stats["mean"] is not None else math.nan
            if stats["n_valid"] and not math.isfinite(mean):
                raise ValueError(f"The F7 result for '{key}' in '{segment.name}' has no finite mean.")
            if result.metadata.get("sample_policy") == "finapres_reviewed_samples":
                policy = FINAPRES_SAMPLE_POLICY
            elif local:
                policy = "Study F7, segment-local processing"
            else:
                policy = "Study F7, recording-wide processing"
            settings = (signal.metadata.get("finapres_processing") or {}) if not local else {}
            native = shift_segment_for_source(segment, signal.source, delays)
            n_assessed = None
            n_used_assessed = None
            if settings:
                if key not in assessed:
                    assessed[key] = finapres_mad_assessed_mask(signal)
                n_assessed = 0
                if native is not None and stats.get("n_total"):
                    lo, hi = signal.x_time_sec.searchsorted((native.start_sec, native.stop_sec))
                    n_assessed = int(assessed[key][lo:hi].sum())
                n_used_assessed = result.metadata.get("finapres_used_assessed_by_signal", {}).get(key)
                if n_used_assessed is None:
                    # Older studies recorded no intersection. Only infer it when exact.
                    if not n_assessed or not stats["n_valid"]:
                        n_used_assessed = 0
                    elif n_assessed == stats["n_total"]:
                        n_used_assessed = stats["n_valid"]
                    elif stats["n_valid"] == stats["n_total"]:
                        n_used_assessed = n_assessed
                    else:
                        raise ValueError(f"Refresh results (F7) to verify MAD coverage for '{key}' in '{segment.name}'.")
            rows.append({
                "session": session.session_key or recording.recording_label or recording_id,
                **fields, "signal_id": key, "unit": finapres_signal_unit(signal),
                "reference_source": source_config.reference_source_tag if source_config else "",
                "source_delay_sec": delays.get(signal.source, 0.0),
                "native_start_sec": native.start_sec if native is not None else None,
                "native_stop_sec": native.stop_sec if native is not None else None,
                "n_total": stats.get("n_total"), "n_used": stats["n_valid"], "n_assessed": n_assessed,
                "n_used_assessed": n_used_assessed,
                **{field: stats.get(field) for field in (
                    "original_mean", "n_original", "n_fill_support_excluded",
                    "n_used_device_flagged", "n_used_device_matched", "n_pressure_order_conflicts",
                    "n_pressure_pairs_matched", "review_notes",
                )},
                "manual_edit_count": len(settings.get("edits", {})) if settings else None,
                "n_filled": stats.get("n_interpolated"), "n_excluded": stats.get("n_excluded"),
                "n_region_excluded": stats.get("n_user_excluded"),
                "n_qc_excluded": device_qc_counts.get(key) if key in qc_masks else 0,
                "n_missing": stats.get("n_missing_anchor"), "mean": mean if math.isfinite(mean) else None,
                "sample_policy": policy, "device_qc_applied": key in qc_masks,
                "mad_window_sec": settings.get("window_sec"), "mad_threshold": settings.get("threshold"),
                "max_gap_sec": settings.get("max_gap_sec"), "max_gap_beats": settings.get("max_gap_beats"),
                "review_status": status, "segment_results_hash": context["segment_results_hash"],
                "app_version": APP_VERSION, "release_stage": APP_RELEASE_STAGE,
            })
    if not rows and not (allow_withdrawal and signals):
        raise ValueError("No reviewed segment means are available for the selected measurement signals.")
    return uid, rows
