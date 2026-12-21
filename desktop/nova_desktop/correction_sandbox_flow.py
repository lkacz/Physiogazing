"""Helpers for launching and applying the correction sandbox flow."""

from __future__ import annotations

from nova_services.detection_profiles import _ensure_complete_settings


def open_correction_sandbox(window, *, dialog_cls, message_box_cls) -> None:
    """Launch the correction sandbox for the active signal and apply results."""
    sig_name = window._state.active_signal
    if not sig_name:
        message_box_cls.information(window, "No Signal", "Select a signal first.")
        return

    signal = window._state.resolve_native_signal(sig_name)
    if signal is None:
        message_box_cls.information(
            window,
            "No Signal",
            "Signal not available in native model.",
        )
        return

    try:
        settings = window._state.get_signal_settings(sig_name, strict=True)
    except ValueError as exc:
        message_box_cls.critical(
            window,
            "Detection Configuration Error",
            str(exc),
        )
        return

    snapshot_fn = getattr(window, "_build_llm_snapshot", None)
    dlg = dialog_cls(
        signal,
        settings,
        parent=window,
        session_signals=window._state.native_session_signals,
        snapshot_fn=snapshot_fn,
        app_state=window._state,
        main_window=window,
    )
    if dlg.exec() != dlg.DialogCode.Accepted:
        return

    result = dlg.get_result()
    if result is None:
        return

    result_signal_id = result.signal.signal_id
    if result_signal_id != sig_name:
        if window._state.resolve_native_signal(result_signal_id) is None:
            message_box_cls.information(
                window,
                "No Signal",
                "The previewed signal is no longer available.",
            )
            return
        sig_name = result_signal_id
        try:
            settings = window._state.get_signal_settings(sig_name, strict=True)
        except ValueError as exc:
            message_box_cls.critical(window, "Detection Configuration Error", str(exc))
            return

    new_settings = dlg.get_settings()
    profile_name = window._state.get_signal_profile(sig_name)
    if profile_name is None:
        message_box_cls.critical(
            window,
            "Detection Configuration Error",
            f"Signal '{sig_name}' has no explicit detection profile assignment.",
        )
        return

    apply_correction_sandbox_result(
        window,
        sig_name=sig_name,
        result=result,
        new_settings=new_settings,
        profile_name=profile_name,
        original_settings=settings,
    )


def apply_correction_sandbox_result(
    window,
    *,
    sig_name: str,
    result,
    new_settings,
    profile_name: str,
    original_settings,
) -> None:
    """Apply an accepted correction sandbox result back into app state."""
    state = window._state
    settings_changed = (
        _ensure_complete_settings(new_settings)
        != _ensure_complete_settings(original_settings)
    )
    profile_invalidation_ran = False

    if settings_changed:
        state.update_profile_settings(profile_name, new_settings)
        invalidate_profile_change = getattr(
            window,
            "_invalidate_detection_outputs_after_profile_change",
            None,
        )
        if callable(invalidate_profile_change):
            invalidate_profile_change()
            profile_invalidation_ran = True
        else:
            clear_manual_history = getattr(
                state,
                "clear_manual_edit_history",
                None,
            )
            if callable(clear_manual_history):
                clear_manual_history()
            if hasattr(state, "qc_results"):
                state.qc_results = {}
            if hasattr(state, "segment_results"):
                state.segment_results = []
    else:
        clear_for_signals = getattr(
            state,
            "clear_manual_edit_history_for_signals",
            None,
        )
        if callable(clear_for_signals):
            clear_for_signals([sig_name])
        else:
            clear_manual_history = getattr(
                state,
                "clear_manual_edit_history",
                None,
            )
            if callable(clear_manual_history):
                clear_manual_history()

    if state.native_session_signals is not None:
        state.native_session_signals.signals[sig_name] = result.signal

    flags = dict(state.outlier_flags or {})
    flags[sig_name] = result.signal.outlier_flags
    state.outlier_flags = flags

    burden = dict(state.burden_stats or {})
    burden[sig_name] = result.burden
    state.burden_stats = burden
    clear_stats_cache = getattr(window, "_clear_stats_cache", None)
    if callable(clear_stats_cache):
        clear_stats_cache()

    active_recording = str(getattr(state, "active_recording", "") or "")
    if hasattr(state, "qc_results"):
        state.qc_results = {}
    if hasattr(state, "segment_results"):
        state.segment_results = []
    mark_qc_stale = getattr(window, "_mark_qc_stale_for_recording", None)
    if active_recording and callable(mark_qc_stale):
        mark_qc_stale(active_recording)
    mark_segments_stale = getattr(window, "_mark_segments_stale_for_recording", None)
    if active_recording and callable(mark_segments_stale):
        mark_segments_stale(active_recording)
    invalidate_review_state = getattr(
        window,
        "_invalidate_review_state_for_recordings",
        None,
    )
    if (
        active_recording
        and callable(invalidate_review_state)
        and (not settings_changed or not profile_invalidation_ran)
    ):
        invalidate_review_state([active_recording])

    study = getattr(window, "_study", None)
    if study is not None and active_recording:
        from nova_desktop.finapres_review_state import record_study_detection

        record_study_detection(study, state, {sig_name: result}, preserve_unprocessed=True)
        analysis_state = getattr(study, "analysis_state", {})
        if isinstance(analysis_state, dict):
            per_recording = analysis_state.get("per_recording", {})
            if isinstance(per_recording, dict):
                rec_state = per_recording.get(active_recording)
                if isinstance(rec_state, dict):
                    rec_state.pop("segment_results", None)

    if active_recording and state.native_session_signals is not None:
        cache_recording = getattr(state, "cache_recording", None)
        if callable(cache_recording):
            cache_recording(
                active_recording,
                {
                    "session_signals": state.native_session_signals,
                    "outlier_flags": state.outlier_flags,
                    "burden_stats": state.burden_stats,
                },
            )

    if settings_changed:
        invalidate_envelope_cache = getattr(window, "invalidate_envelope_cache", None)
        if callable(invalidate_envelope_cache):
            invalidate_envelope_cache()
        update_plot = getattr(window, "update_plot", None)
        if callable(update_plot):
            update_plot()
        update_stats = getattr(window, "_update_stats", None)
        if callable(update_stats):
            update_stats()
        update_poincare = getattr(window, "_update_poincare", None)
        if callable(update_poincare):
            update_poincare()

    mark_session_dirty = getattr(window, "_mark_session_persist_dirty", None)
    if callable(mark_session_dirty):
        mark_session_dirty(active_recording)
    window._persist_session_to_disk()
    if settings_changed:
        window._status_msg.setText(
            f"Sandbox applied for {sig_name}; profile changes cleared "
            "other detection-dependent results and reset affected review "
            "state to pending. Re-run detection (F5), QC (F6), and "
            "segments (F7)."
        )
        return

    state.detection_finished.emit()
    window._status_msg.setText(
        f"Sandbox applied for {sig_name}; QC/segment results and review "
        "state were reset. Re-run QC (F6) and segments (F7)."
    )
