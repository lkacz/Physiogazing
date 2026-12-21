"""Helpers for debounced study auto-save wiring."""

from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


def setup_auto_save(window, *, timer_cls) -> None:
    """Create and wire the debounced study auto-save timer."""
    window._save_timer = timer_cls(window)
    window._save_timer.setSingleShot(True)
    window._save_timer.setInterval(2000)
    window._save_timer.timeout.connect(window._do_auto_save)
    window._state.study_dirty.connect(window._schedule_study_save)


def schedule_study_save(window) -> None:
    """Schedule a debounced study save unless restore is in progress."""
    if window._restoring_study_state:
        return
    window._study_edited_since_save = True
    if window._save_timer is not None:
        window._save_timer.start()


def do_auto_save(window) -> None:
    """Dispatch auto-save to the active study if one is open.

    Skips the save if a worker is currently running to avoid reading
    partially-modified state.
    """
    if getattr(window, "_active_worker", None) is not None:
        return
    if hasattr(window, "_study") and window._study is not None:
        if window._do_save_study() is False:
            return

        # Also persist session state if the active recording has results
        _maybe_persist_session(window)


# Minimum interval (seconds) between session persists to avoid expensive
# serialisation on every debounced save.
_SESSION_PERSIST_MIN_INTERVAL_SEC = 30.0


def _maybe_persist_session(window) -> None:
    """Persist session state if the active recording has detection results.

    Guards against expensive repeated writes by enforcing a minimum
    interval between persists.
    """
    state = getattr(window, "_state", None)
    if state is None:
        return

    # Must have an active recording with detection results
    rec_key = getattr(state, "active_recording", None)
    if not rec_key:
        return

    session = getattr(state, "native_session_signals", None)
    if session is None:
        return

    signals = getattr(session, "signals", None)
    if not signals:
        return

    has_results = any(
        sig.y_cleaned is not None for sig in signals.values()
    )
    if not has_results:
        return

    # Throttle: skip if persisted recently
    now = time.monotonic()
    last_persist = getattr(window, "_last_session_persist_time", 0.0)
    if (now - last_persist) < _SESSION_PERSIST_MIN_INTERVAL_SEC:
        return

    from nova_desktop.session_persistence import persist_session_to_disk

    try:
        persisted = persist_session_to_disk(
            window,
            session_key=rec_key,
            skip_if_clean=True,
        )
        if persisted:
            window._last_session_persist_time = now
    except Exception as exc:
        logger.warning(
            "Auto-save session persist failed for '%s'",
            rec_key,
            exc_info=True,
        )
        try:
            from nova_services.diagnostic_recorder import diag

            diag.event(
                "autosave.session_persist_failed",
                {
                    "recording_id": str(rec_key),
                    "error": str(exc),
                    "error_class": type(exc).__name__,
                },
                level="error",
            )
        except Exception:
            logger.debug("Could not record autosave persist diagnostic", exc_info=True)
        status = getattr(window, "_status_msg", None)
        if status is not None and hasattr(status, "setText"):
            status.setText(
                f"Auto-save could not persist session state for {rec_key}; "
                "save the study again before closing."
            )
