"""Transfer a source-bound Finapres review into the normal study state."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from nova_services.cache_service import save_session_state
from nova_services.detection import _array_fingerprint, compute_artifact_burden
from nova_services.diagnostic_recorder import diag
from nova_services.finapres_processing import process_finapres_signal
from nova_services.provenance_payloads import (
    provenance_scope,
    transformed_signal_payload,
)
from nova_services.state_cache_keys import (
    detection_config_hash_from_state,
    qc_config_hash_from_state,
    source_hashes_from_session,
)


def _native_axis(signal):
    return [
        list(_array_fingerprint(array)) if array is not None else None
        for array in (signal.x_time_sec, signal.y_original, signal.structural_missing_mask)
    ]


def _burden(signal):
    return compute_artifact_burden(signal.y_original, signal.y_cleaned, signal.x_time_sec)


_REVIEW_ARRAYS = ("y_cleaned", "outlier_flags", "detection_outlier_flags", "interpolation_eligible_mask")


def _review_arrays(signal):
    arrays = (getattr(signal, name) for name in _REVIEW_ARRAYS)
    return [list(_array_fingerprint(array)) if array is not None else None for array in arrays]


def _record_review_output(signal):
    diag.provenance.record_output(
        "sample_review", signal.signal_id, transformed_signal_payload(signal), scope=provenance_scope(signal),
    )


def seed_finapres_review_state(
    state, recording_id, session, study_path, *, source_hashes, selected_ids, active_signal=None,
    processing_settings=None,
):
    """Create full-app profiles and cache, returning the portable review recipe."""
    state.set_recording_signal_inventory(recording_id, list(session.signals))
    state.study_selected_signals = list(selected_ids)
    if active_signal in selected_ids:
        state.set_per_recording_active_signal(recording_id, active_signal)
    reviews, flags, burdens = {}, {}, {}
    profiles = {}
    for key, signal in session.signals.items():
        processing = signal.metadata.get("finapres_processing")
        settings = processing or (processing_settings if key in selected_ids else None)
        if not settings:
            continue
        cfg = {k: settings[k] for k in ("window_sec", "threshold", "max_gap_sec", "max_gap_beats")}
        group = tuple(cfg.values())
        if group not in profiles:
            name = "Finapres MAD" if not profiles else f"Finapres MAD {len(profiles) + 1}"
            state.add_profile(name, {
                "method": "mad", "filter": "none", "window_unit": "time",
                "window": cfg["window_sec"], "threshold": cfg["threshold"],
                "interpolation": "linear", "max_gap_sec": cfg["max_gap_sec"],
                "max_gap_beats": cfg["max_gap_beats"],
            })
            profiles[group] = name
        state.set_signal_profile(key, profiles[group])
        if not processing or signal.y_cleaned is None:
            continue
        edits = {str(i): edit for i, edit in processing["edits"].items()}
        reviews[key] = {
            "axis": _native_axis(signal), "settings": cfg, "edits": edits,
            "review_arrays": _review_arrays(signal),
        }
        if edits:
            state.mark_recording_has_manual_edits(recording_id)
        flags[key] = signal.outlier_flags
        burdens[key] = _burden(signal)
    if not reviews:
        return {}
    state.outlier_flags = flags
    state.burden_stats = burdens
    save_session_state(
        recording_id, session, flags, burdens, study_path, source_hashes=source_hashes,
        detection_config_hash=detection_config_hash_from_state(state),
        qc_config_hash=qc_config_hash_from_state(state),
    )
    return {"source_hashes": dict(source_hashes), "signals": reviews, "segment_qc_policy": "reviewed_samples"}


def _recording_options(study, recording_id):
    analysis = getattr(study, "analysis_state", None)
    records = analysis.get("per_recording") if isinstance(analysis, dict) else None
    record = records.get(recording_id) if isinstance(records, dict) else None
    return record if isinstance(record, dict) else {}


def restore_finapres_identity(study, recording_id, session):
    """Keep the saved session name when NOVA headers do not identify it."""
    label = _recording_options(study, recording_id).get("finapres_session_key")
    if isinstance(label, str) and label:
        from nova_services.io_service import apply_session_key_override

        apply_session_key_override(session, label)


def _review(study, recording_id):
    return _recording_options(study, recording_id).get("finapres_review")


def restored_finapres_signals(study, state):
    """Only keep reviews from a successful restore of this recording's sources."""
    session = getattr(state, "native_session_signals", None)
    if study is None or getattr(session, "_nova_finapres_study", None) is not study:
        return {}
    review = _review(study, state.active_recording) or {}
    return review.get("signals", {})


def remember_finapres_decisions(signal, edit_record):
    """Keep the original classification of each point in an undo record."""
    processing = signal.metadata.get("finapres_processing")
    if processing is not None:
        edit_record["before_finapres_decisions"] = {
            int(idx): processing["edits"].get(int(idx)) for idx in edit_record["indices"]
        }


def _update_processing_edit(signal, idx, value, decisions):
    processing = signal.metadata.get("finapres_processing")
    if processing is None:
        return None
    if decisions is not None and idx in decisions:
        decision = decisions[idx]
    elif value is None:
        decision = "exclude"
    else:
        decision = "restore" if value == signal.y_original[idx] else value
    if decision is None:
        processing["edits"].pop(idx, None)
    else:
        processing["edits"][idx] = decision
    return decision


def _replay_saved_study_edits(signal, recipe):
    # Older recipes stored point overrides as numeric values after interpolation.
    # Replay them as saved. A new review edit can explicitly migrate them.
    decisions = {int(i): decision for i, decision in recipe.get("study_edit_decisions", {}).items()}
    for i, value in recipe.get("study_edits", {}).items():
        idx = int(i)
        if not 0 <= idx < len(signal) or (value is not None and not np.isfinite(value)):
            raise ValueError(f"Invalid saved full-workspace sample edit for {signal.signal_id}.")
        signal.y_cleaned[idx] = np.nan if value is None else value
        signal.outlier_flags[idx] = value is None
        _update_processing_edit(signal, idx, value, decisions)
    return signal


def _replay_finapres_samples(source, recipe, *, cached_arrays=None):
    edits = {int(i): edit for i, edit in recipe["edits"].items()}
    # The cache and study are saved separately. Use the cache only when it
    # contains exactly the arrays associated with the durable recipe.
    if (cached_arrays is not None and not recipe.get("study_edits")
            and recipe.get("review_arrays") == cached_arrays):
        signal = source.copy()
        signal.metadata["finapres_processing"] = {
            **recipe["settings"], "edits": edits, "method": "mad", "interpolation": "linear",
        }
        return signal
    signal = process_finapres_signal(source, **recipe["settings"], edits=edits)
    return _replay_saved_study_edits(signal, recipe)


def restore_finapres_review(state, study, recording_id, session):
    """Rebuild missing cached arrays and reattach the native manual decisions.

    Stage every signal before publishing so a mismatched source never acquires
    a partly replayed review. An explicit study-workspace detection supersedes
    the handoff's MAD decisions and uses its native worker on future replays.
    """
    review = _review(study, recording_id)
    if not review or not review.get("signals"):
        return
    observed_hashes = source_hashes_from_session(session)
    if observed_hashes and sorted(observed_hashes.values()) != sorted(review["source_hashes"].values()):
        raise ValueError("Finapres review belongs to different source files.")
    updates, burdens = {}, {}
    changed_cached_arrays = False
    for key, recipe in review["signals"].items():
        source = session.signals.get(key)
        if source is None or recipe["axis"] != _native_axis(source):
            raise ValueError(f"Native samples changed for {key}. Finapres review could not be restored.")
        cached_arrays = _review_arrays(source) if source.y_cleaned is not None else None
        if "study_detection" in recipe:
            if cached_arrays is None or recipe.get("review_arrays", cached_arrays) != cached_arrays:
                from nova_desktop.workers.detection_worker import (
                    SignalSeriesDetectionWorker,
                )

                signal = SignalSeriesDetectionWorker(source, recipe["study_detection"]).do_work().signal
            else:
                signal = source.copy()
            signal.metadata.pop("finapres_processing", None)
            signal = _replay_saved_study_edits(signal, recipe)
        else:
            signal = _replay_finapres_samples(source, recipe, cached_arrays=cached_arrays)
        if cached_arrays is not None and cached_arrays != _review_arrays(signal):
            changed_cached_arrays = True
        updates[key] = signal
        burdens[key] = dict(recipe["burden"]) if "burden" in recipe else _burden(signal)
    session.signals.update(updates)
    session._nova_finapres_study = study
    session._nova_reviewed_segment_signals = (
        frozenset(updates) if review.get("segment_qc_policy") == "reviewed_samples" else frozenset()
    )
    for signal in updates.values():
        _record_review_output(signal)
    state.native_session_signals = session
    if changed_cached_arrays:
        from nova_services.workflow_actions import _invalidate_downstream_after_edit

        _invalidate_downstream_after_edit(state)
        state.set_per_recording_undo(recording_id, [])
        state.set_per_recording_redo(recording_id, [])
    state.outlier_flags = {**(state.outlier_flags or {}), **{k: s.outlier_flags for k, s in updates.items()}}
    state.burden_stats = {**(state.burden_stats or {}), **burdens}
    state.cache_recording(recording_id, {
        "session_signals": session, "outlier_flags": state.outlier_flags, "burden_stats": state.burden_stats,
    })


def apply_finapres_sample_edits(
    state, sig_name, indices, values, *, edit_record=None, decisions=None, legacy_recipe=None,
) -> bool:
    """Apply a transferred sample edit through the same MAD and fill pass as Simple."""
    session = getattr(state, "native_session_signals", None)
    review = _review(getattr(session, "_nova_finapres_study", None), getattr(state, "active_recording", ""))
    recipe = review["signals"].get(sig_name) if review else None
    if not recipe or "study_detection" in recipe:
        return False
    signal = state.resolve_native_signal(sig_name)
    processing = signal.metadata.get("finapres_processing") if signal is not None else None
    if not processing or signal.y_cleaned is None:
        return False

    indices = np.asarray(indices)
    values = np.asarray(values, dtype=float)
    if (indices.ndim != 1 or indices.dtype.kind not in "iu" or values.shape != indices.shape
            or np.any(indices < 0) or np.any(indices >= len(signal))
            or np.unique(indices).size != indices.size or np.any(np.isinf(values))):
        raise ValueError(f"Invalid transferred Finapres sample edit for {sig_name}.")
    supplied = {int(index): decision for index, decision in (decisions or {}).items()}
    edits = dict(processing["edits"])
    after = {}
    for index, value in zip(indices, values, strict=True):
        index = int(index)
        if index in supplied:
            decision = supplied[index]
        elif np.isnan(value):
            decision = "exclude"
        else:
            decision = "restore" if value == signal.y_original[index] else float(value)
        after[index] = decision
        if decision is None:
            edits.pop(index, None)
        else:
            edits[index] = decision

    if legacy_recipe is not None:
        if (legacy_recipe.get("axis") != recipe["axis"] or legacy_recipe.get("settings") != recipe["settings"]
                or not legacy_recipe.get("study_edits")):
            raise ValueError(f"Saved Finapres edit history does not match {sig_name}.")
        updated = _replay_finapres_samples(signal, legacy_recipe)
        updated_recipe = deepcopy(legacy_recipe)
        burden = dict(legacy_recipe["burden"]) if "burden" in legacy_recipe else _burden(updated)
    else:
        updated = process_finapres_signal(signal, **recipe["settings"], edits=edits)
        updated_recipe = {
            "axis": recipe["axis"], "settings": recipe["settings"],
            "edits": {str(index): edit for index, edit in edits.items()},
            "review_arrays": _review_arrays(updated),
        }
        burden = _burden(updated)

    _record_review_output(updated)
    if edit_record is not None:
        remember_finapres_decisions(signal, edit_record)
        edit_record["after_finapres_decisions"] = after
        if recipe.get("study_edits"):
            edit_record["before_finapres_legacy_recipe"] = deepcopy(recipe)

    for field in _REVIEW_ARRAYS:
        setattr(signal, field, getattr(updated, field))
    signal.metadata["finapres_processing"] = updated.metadata["finapres_processing"]
    signal._detection_envelope_cache = updated._detection_envelope_cache
    state.outlier_flags = {**(state.outlier_flags or {}), sig_name: signal.outlier_flags}
    state.burden_stats = {**(state.burden_stats or {}), sig_name: burden}
    updated_recipe["burden"] = burden
    review["signals"][sig_name] = updated_recipe
    return True


def record_study_edits(study, recording_id, signal, indices, *, burden=None, decisions=None):
    """Preserve later full-workspace point edits, including undo and redo."""
    review = _review(study, recording_id)
    if not review or signal.signal_id not in review["signals"]:
        return
    recipe = review["signals"][signal.signal_id]
    edits = recipe.setdefault("study_edits", {})
    saved_decisions = recipe.setdefault("study_edit_decisions", {}) if "finapres_processing" in signal.metadata else None
    for idx in indices:
        idx = int(idx)
        value = float(signal.y_cleaned[idx]) if np.isfinite(signal.y_cleaned[idx]) else None
        edits[str(idx)] = value
        decision = _update_processing_edit(signal, idx, value, decisions)
        if saved_decisions is not None:
            saved_decisions[str(idx)] = decision
    recipe["burden"] = dict(burden) if burden is not None else _burden(signal)
    if "study_detection" in recipe:
        recipe["review_arrays"] = _review_arrays(signal)
    _record_review_output(signal)


def use_study_qc_policy(study, state):
    """Full-workspace processing supersedes the transferred MAD-only sample policy."""
    review = _review(study, getattr(state, "active_recording", ""))
    if review:
        review["segment_qc_policy"] = "device_qc"
        session = getattr(state, "native_session_signals", None)
        if session is not None:
            session._nova_reviewed_segment_signals = frozenset()


def record_study_detection(study, state, results, *, preserve_unprocessed: bool = False):
    """A deliberate rerun replaces the handoff's manual and automatic decisions."""
    review = _review(study, state.active_recording)
    if not review or not results:
        return
    use_study_qc_policy(study, state)
    signals = dict(review["signals"]) if preserve_unprocessed else {}
    session = state.native_session_signals
    if session is not None:
        session._nova_finapres_study = study
        source_hashes = source_hashes_from_session(session)
        if source_hashes:
            review["source_hashes"] = source_hashes
        if not preserve_unprocessed:
            for key in review.get("signals", {}).keys() - results.keys():
                signal = session.signals.get(key)
                if signal is not None and signal.y_cleaned is None:
                    signal.metadata.pop("finapres_processing", None)
                    signal.interpolation_eligible_mask = None
    for key, result in results.items():
        result.signal.metadata.pop("finapres_processing", None)
        signals[key] = {
            "axis": _native_axis(result.signal),
            "study_detection": state.get_signal_settings(key, strict=True),
            "burden": dict(result.burden),
            "review_arrays": _review_arrays(result.signal),
        }
    review["signals"] = signals
