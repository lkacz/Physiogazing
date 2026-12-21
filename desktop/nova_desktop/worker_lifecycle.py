"""Helpers for background-worker controls and cooperative cancellation."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager

from PySide6.QtCore import Qt, QThread

logger = logging.getLogger(__name__)

#: Maximum time (ms) the UI thread blocks synchronously while waiting for a
#: cancelled worker to stop. If the worker needs longer to reach its next
#: cancellation checkpoint (dataset export sets ``cancel_timeout_ms`` to
#: 30 s), the cooperative async path takes over instead of freezing the GUI.
_MAX_SYNCHRONOUS_CANCEL_WAIT_MS: int = 750


@contextmanager
def collect_plot_cycles_on_gui_thread():
    """Keep cyclic destruction of Qt plot objects off import and export workers."""
    if not gc.isenabled():
        yield
        return
    from pyqtgraph.util.garbage_collector import GarbageCollector

    # pyqtgraph's timer checks the Python generation thresholds on the Qt
    # thread. Limit this change to the lifetime of the desktop event loop.
    collector = GarbageCollector(interval=0.25)
    try:
        yield
    finally:
        collector.timer.stop()
        gc.enable()


def _delete_worker_later(worker) -> None:
    # A worker can emit result/error/cancelled before returning from run().
    # Deleting a running QThread aborts Qt. Connect first, then recheck in
    # case the thread finished between the callback and the connection.
    if isinstance(worker, QThread) and worker.isRunning():
        worker.finished.connect(worker.deleteLater, Qt.ConnectionType.QueuedConnection)
        if worker.isRunning():
            return
    delete_later = getattr(worker, "deleteLater", None)
    if callable(delete_later):
        delete_later()


def _refresh_pipeline_studio(window) -> None:
    refresh = getattr(window, "_refresh_pipeline_studio", None)
    if callable(refresh):
        refresh()


def on_cancel_clicked(window) -> None:
    """Handle a user clicking the status-bar Cancel button."""
    worker = window._active_worker
    if worker is not None and worker.isRunning():
        worker.requestInterruption()
        window._cancel_btn.setEnabled(False)
        window._cancel_btn.setText("Cancelling...")
        update_busy = getattr(window, "_update_busy_overlay", None)
        if callable(update_busy):
            update_busy(0, 0, "Cancelling...")


def on_worker_cancelled(window) -> None:
    """Reset worker UI after cooperative cancellation completes."""
    worker = window._active_worker
    reset_worker_controls(window)
    window._status_msg.setText("Cancelled")
    window._active_worker = None
    if worker is not None:
        _delete_worker_later(worker)
    _refresh_pipeline_studio(window)


def reset_worker_controls(window) -> None:
    """Restore status-bar worker controls to their idle state."""
    window._progress_bar.setVisible(False)
    window._cancel_btn.setVisible(False)
    window._cancel_btn.setEnabled(True)
    window._cancel_btn.setText("Cancel")
    hide_busy = getattr(window, "_hide_busy_overlay", None)
    if callable(hide_busy):
        hide_busy()


def prepare_worker_start(window) -> None:
    """Set up status-bar UI when a new worker is about to run."""
    window._cancel_btn.setVisible(True)
    current_message = ""
    text_getter = getattr(window._status_msg, "text", None)
    if callable(text_getter):
        current_message = str(text_getter() or "").strip()
    window._status_msg.setText(current_message)
    show_busy = getattr(window, "_show_busy_overlay", None)
    if callable(show_busy):
        show_busy(current_message or "Working...")
    _refresh_pipeline_studio(window)


def disconnect_worker_signals(worker) -> None:
    """Disconnect worker callbacks so stale completions cannot mutate UI."""
    # Each disconnect gets its own guard: a never-connected signal raises
    # RuntimeError, and one failure must not leave the remaining signals
    # connected to a stale worker.
    for signal_name in ("progress", "result", "error", "cancelled"):
        try:
            getattr(worker, signal_name).disconnect()
        except RuntimeError:
            pass


def on_lingering_worker_finished(window, worker) -> None:
    """Clean up a worker that finished after cancellation timed out."""
    if window._active_worker is not worker:
        _delete_worker_later(worker)
        return
    window._active_worker = None
    reset_worker_controls(window)
    window._status_msg.setText("Cancelled")
    _delete_worker_later(worker)
    _refresh_pipeline_studio(window)


def cancel_active_worker(
    window,
    *,
    message_box_cls,
    next_action: str | None = None,
) -> bool:
    """Stop the current worker and report whether it fully stopped."""
    worker = window._active_worker
    if worker is None:
        return True

    disconnect_worker_signals(worker)
    if worker.isRunning():
        worker.requestInterruption()
        timeout = getattr(worker, "cancel_timeout_ms", 5000)
        # Block the UI only briefly. worker.wait() returns the instant the
        # thread finishes, so a fast-cancelling worker still completes here;
        # a slow one hands off to the cooperative async cleanup below rather
        # than freezing the GUI for the full cancel budget.
        sync_wait = min(timeout, _MAX_SYNCHRONOUS_CANCEL_WAIT_MS)
        worker.wait(sync_wait)
        if worker.isRunning():
            logger.warning(
                "Worker did not stop within %dms synchronous wait "
                "(cancel budget %dms); waiting for cooperative cancellation.",
                sync_wait,
                timeout,
            )
            if not getattr(worker, "_supernova_cancel_cleanup_connected", False):
                worker.finished.connect(
                    lambda worker=worker: on_lingering_worker_finished(window, worker)
                )
                worker._supernova_cancel_cleanup_connected = True
            window._cancel_btn.setVisible(True)
            window._cancel_btn.setEnabled(False)
            window._cancel_btn.setText("Cancelling...")
            message = (
                "The current background operation is still cancelling. "
                "Please wait for it to finish and try again."
            )
            window._status_msg.setText(message)
            update_busy = getattr(window, "_update_busy_overlay", None)
            if callable(update_busy):
                update_busy(0, 0, message)
            title = "Background Operation Still Running"
            if next_action:
                message = (
                    f"Could not {next_action} because the current background "
                    "operation is still cancelling. Please wait for it to "
                    "finish and try again."
                )
            message_box_cls.warning(window, title, message)
            _refresh_pipeline_studio(window)
            return False

    window._active_worker = None
    reset_worker_controls(window)
    _delete_worker_later(worker)
    _refresh_pipeline_studio(window)
    return True


def on_worker_progress(window, current: int, total: int, msg: str) -> None:
    """Update progress UI from a worker progress signal."""
    if total > 0:
        window._progress_bar.setRange(0, total)
        window._progress_bar.setValue(current)
    else:
        window._progress_bar.setRange(0, 0)
    window._status_msg.setText(msg)
    update_busy = getattr(window, "_update_busy_overlay", None)
    if callable(update_busy):
        update_busy(current, total, msg)


def handle_worker_error(
    window,
    exc: Exception,
    *,
    message_box_cls,
    detection_worker_cls,
    blocked_error_cls,
) -> None:
    """Apply shared UI and state handling for worker failures."""
    worker = window._active_worker
    logger.exception("Worker error: %s", exc)
    reset_worker_controls(window)
    window._status_msg.setText(f"Error: {exc}")

    is_detection_worker = isinstance(worker, detection_worker_cls)
    if is_detection_worker:
        window._state.outlier_flags = {}
        window._state.burden_stats = {}
        window._state.clear_manual_edit_history()

    if getattr(window, "_study_batch_auto_detect", False):
        window._active_worker = None
        _delete_worker_later(worker)
        status = "blocked" if isinstance(exc, blocked_error_cls) else "failed"
        window._finalize_study_batch_item(status, str(exc))
        _refresh_pipeline_studio(window)
        return

    message_box_cls.critical(window, "Error", str(exc))
    window._active_worker = None
    _delete_worker_later(worker)
    _refresh_pipeline_studio(window)


def finish_worker(window, message: str) -> None:
    """Mark the current worker complete and restore the idle UI state."""
    worker = window._active_worker
    window._progress_bar.setVisible(False)
    window._cancel_btn.setVisible(False)
    window._status_msg.setText(message)
    hide_busy = getattr(window, "_hide_busy_overlay", None)
    if callable(hide_busy):
        hide_busy()
    window._active_worker = None
    if worker is not None:
        _delete_worker_later(worker)
    _refresh_pipeline_studio(window)
