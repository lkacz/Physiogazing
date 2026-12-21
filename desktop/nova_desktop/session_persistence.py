"""Helpers for persisting active session state from MainWindow."""

from __future__ import annotations

import logging

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


def persist_session_to_disk(
    window,
    session_key: str | None = None,
    *,
    skip_if_clean: bool = False,
    raise_on_error: bool = False,
) -> bool:
    """Persist the active session to cache or trigger a study save.

    Returns ``True`` when persistence was attempted successfully and ``False``
    when there was nothing to write, persistence was skipped, or the cache
    write failed.
    """
    if session_key is None:
        session_key = window._state.active_recording
    if not session_key:
        return False

    session_key_str = str(session_key).strip()
    if not session_key_str:
        return False

    active_recording = window._state.active_recording
    is_active = session_key == active_recording
    if is_active:
        session = window._state.native_session_signals
        if session is None:
            return False
        outlier_flags = window._state.outlier_flags or {}
        burden_stats = window._state.burden_stats or {}
    else:
        get_cached_recording = getattr(window._state, "get_cached_recording", None)
        cached = (
            get_cached_recording(session_key)
            if callable(get_cached_recording)
            else None
        )
        if not isinstance(cached, dict):
            return False
        session = cached.get("session_signals")
        if session is None:
            return False
        outlier_flags = cached.get("outlier_flags") or {}
        burden_stats = cached.get("burden_stats") or {}

    has_results = any(
        signal.y_cleaned is not None for signal in session.signals.values()
    )
    if not has_results:
        return False

    dirty_sessions = getattr(window, "_session_persist_dirty", None)
    dirty_tracking_available = isinstance(dirty_sessions, set)
    session_is_dirty = (
        session_key_str in dirty_sessions
        if dirty_tracking_available
        else True
    )

    def _refresh_dirty_context() -> None:
        context = getattr(window._state, "context", None)
        if isinstance(context, dict):
            context["session_arrays_dirty"] = bool(dirty_sessions)

    # Resolve the study cache root independent of the folder-scan ingest
    # manifest so studies opened via File -> Open also persist the heavy
    # detection/QC arrays to disk (.physiogazing-study-cache/<key>.state.npz).
    resolve_root = getattr(window, "_resolve_study_cache_root", None)
    study_root = resolve_root() if callable(resolve_root) else None
    if not study_root:
        manifest = window._state.context.get("manifest")
        study_root = getattr(manifest, "study_root", None)
    if not study_root:
        # No on-disk study root (e.g. unsaved/headless session). The heavy
        # arrays cannot be written, but the JSON-side analysis_state can still
        # be flushed by marking the study dirty.
        if skip_if_clean and dirty_tracking_available and not session_is_dirty:
            return False
        if hasattr(window, "_study") and window._study is not None:
            window._state.study_dirty.emit()
            if dirty_tracking_available:
                dirty_sessions.discard(session_key_str)
                _refresh_dirty_context()
            return True
        return False

    from nova_services.cache_service import save_session_state
    from nova_services.state_cache_keys import (
        detection_config_hash_from_state,
        qc_config_hash_from_state,
        source_hashes_from_recording,
        source_hashes_from_session,
    )

    if skip_if_clean and dirty_tracking_available and not session_is_dirty:
        try:
            from nova_services.cache_service import session_state_cache_exists

            cache_exists = session_state_cache_exists(
                session_key_str,
                study_root,
            )
        except Exception as exc:
            logger.debug(
                "Could not check session-state cache for '%s': %s",
                session_key,
                exc,
            )
            cache_exists = False
        if cache_exists:
            return False

    import copy as _copy
    if is_active:
        undo = _copy.deepcopy(window._state.manual_edits_undo)
        redo = _copy.deepcopy(window._state.manual_edits_redo)
        qc = _copy.deepcopy(window._state.qc_results)
    else:
        undo = _copy.deepcopy(window._state.get_per_recording_undo(
            session_key,
            [],
        ))
        redo = _copy.deepcopy(window._state.get_per_recording_redo(
            session_key,
            [],
        ))
        qc = window._state.get_per_recording_qc(session_key, {})
    source_hashes = source_hashes_from_session(session)
    if not source_hashes and getattr(window, "_study", None) is not None:
        try:
            from nova_services.study_service import get_recording

            source_hashes = source_hashes_from_recording(
                get_recording(window._study, session_key_str),
            )
        except Exception as exc:
            logger.debug(
                "Could not resolve source hashes for '%s' during persistence: %s",
                session_key_str,
                exc,
            )

    from nova_services.study_service import save_study, study_write_guard
    try:
        study = getattr(window, "_study", None)
        with study_write_guard(study) as standalone:
            if standalone:
                # A cache timer or recording switch can publish edits before
                # the study autosave fires. Claim the revision first so a
                # second window can't write its older arrays over this cache.
                save_study(study)
            save_session_state(
                session_key=session_key,
                session_signals=session,
                outlier_flags=outlier_flags,
                burden_stats=burden_stats,
                study_path=study_root,
                undo_stack=undo,
                redo_stack=redo,
                qc_results=qc if qc else None,
                detection_config_hash=detection_config_hash_from_state(window._state),
                qc_config_hash=qc_config_hash_from_state(window._state),
                source_hashes=source_hashes,
            )
    except Exception as exc:
        logger.warning(
            "Failed to persist session state for '%s': %s",
            session_key,
            exc,
        )
        diag.event("cache.session_persist_failed", {
            "session_key": str(session_key),
            "error": str(exc),
            "error_class": type(exc).__name__,
        }, level="error")
        status = getattr(window, "_status_msg", None)
        if status is not None and hasattr(status, "setText"):
            status.setText(
                "Session cache could not be saved. Save the study again or "
                "check write permissions before closing."
            )
        if raise_on_error:
            raise OSError(f"Could not save recording {session_key}: {exc}") from exc
        return False

    if dirty_tracking_available:
        dirty_sessions.discard(session_key_str)
        _refresh_dirty_context()
    return True
