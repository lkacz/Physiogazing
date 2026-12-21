"""Helpers for orderly main-window shutdown."""

from __future__ import annotations

import hashlib
import json

from nova_services.study_model import StudyFile, study_to_dict
from nova_services.study_service import StudyConflictError, _json_default, study_write_guard


def _model_digest(window) -> bytes | None:
    study = getattr(window, "_study", None)
    if not isinstance(study, StudyFile):
        return None
    # The revision detects external writes. This digest separately catches
    # local model edits that didn't pass through DesktopAppState.study_dirty.
    data = json.dumps(study_to_dict(study), default=_json_default)
    return hashlib.sha256(data.encode("utf-8")).digest()


def remember_study_baseline(window) -> None:
    window._saved_model_digest = _model_digest(window)
    window._study_edited_since_save = False


def prepare_for_close(window) -> bool:
    """Flush active state and persistence before the window closes."""
    if not window._cancel_active_worker(next_action="close the app"):
        return False

    cancel_prefetch = getattr(window, "_cancel_study_batch_prefetch", None)
    if callable(cancel_prefetch):
        cancel_prefetch()

    if not save_before_study_change(window):
        return False
    if not confirm_study_chats(window):
        return False
    release_study_chats(window)
    return True


def confirm_study_chats(window) -> bool:
    """Obtain retention choices before destroying either conversation."""
    for name in ("_ai_chat_dialog", "_embedded_chat"):
        chat = getattr(window, name, None)
        if chat is not None and not chat.confirm_close():
            return False
    return True


def release_study_chats(window) -> None:
    """Detach workers and discard both study-bound chat surfaces."""
    for name in ("_ai_chat_dialog", "_embedded_chat"):
        chat = getattr(window, name, None)
        if chat is not None:
            chat.finish_conversation()
            chat.hide()
            chat.setParent(None)
            chat.deleteLater()
            setattr(window, name, None)


def save_before_study_change(window) -> bool:
    """Flush pending edits and withhold the transition if a write fails."""
    from PySide6.QtWidgets import QMessageBox

    try:
        with study_write_guard(getattr(window, "_study", None)):
            return _flush_study(window)
    except StudyConflictError as exc:
        dirty = (getattr(window, "_study_edited_since_save", True)
                 or getattr(window, "_session_persist_dirty", None)
                 or getattr(window, "_pending_tier1_edit_signals", None)
                 or _model_digest(window) != getattr(window, "_saved_model_digest", None))
        if not dirty:
            return True
        reply = QMessageBox.question(
            window, "Study Changed on Disk",
            f"{exc}\n\nDiscard your local changes and continue?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return reply == QMessageBox.StandardButton.Discard
    except OSError as exc:
        QMessageBox.warning(window, "Save Failed", str(exc))
        return False


def _flush_study(window) -> bool:
    flush_peak_edits = getattr(window, "_flush_pending_tier1_edits", None)
    if callable(flush_peak_edits):
        flush_peak_edits(queue_detection=False)

    active = window._state.active_recording
    if active:
        window._state.save_signal_review_to_recording()
        window._state.stash_recording_ephemeral(active)
        window._state.set_per_recording_view_ranges(active, dict(window._signal_view_ranges))

    edit_timer = getattr(window, "_edit_persist_timer", None)
    if edit_timer is not None and edit_timer.isActive():
        edit_timer.stop()

    try:
        window._persist_session_to_disk(raise_on_error=True)
        for key in list(getattr(window._state, "_recording_cache", {})):
            if key != active:
                window._persist_session_to_disk(session_key=key, raise_on_error=True)
    except OSError as exc:
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.warning(window, "Save Failed", str(exc))
        return False

    if getattr(window, "_study", None) is not None:
        if not window._do_save_study():
            return False
    if window._save_timer is not None and window._save_timer.isActive():
        window._save_timer.stop()
    return True
