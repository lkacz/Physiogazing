"""
BaseWorker — abstract QThread with progress / result / error signals.
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable

from PySide6.QtCore import Qt, QThread, Signal

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


def after_worker_finished(job: QThread | None, action: Callable[[], None]) -> None:
    """Deliver one completion even if the worker finishes while connecting."""
    if job is None:
        action()
        return
    started = False

    def start_once() -> None:
        nonlocal started
        if not started:
            started = True
            action()

    job.finished.connect(start_once, Qt.ConnectionType.QueuedConnection)
    if job.isFinished():
        start_once()


class CancelledError(Exception):
    """Raised when a worker detects that cancellation was requested."""


# Default timeout (ms) when waiting for a worker to stop after
# requestInterruption().  Batch operations on large projects may need
# more than 3 seconds to reach their next cancellation checkpoint.
DEFAULT_CANCEL_TIMEOUT_MS: int = 5000


class BaseWorker(QThread):
    """Base class for background workers.

    Subclasses implement :meth:`do_work` and return a result payload.
    The base class wraps the call in error handling and emits the
    appropriate signal.

    Signals
    -------
    progress(int, int, str)
        ``(current, total, message)`` — emitted by subclasses to report
        progress.
    result(object)
        Emitted on successful completion with the return value of
        :meth:`do_work`.
    error(Exception)
        Emitted when :meth:`do_work` raises an unhandled exception.
    cancelled()
        Emitted when the worker is cancelled before completion.
    """

    progress = Signal(int, int, str)
    result = Signal(object)
    error = Signal(Exception)
    cancelled = Signal()

    #: Per-instance cancellation timeout (ms).  Subclasses or callers
    #: may increase this for long-running operations (e.g. batch export).
    cancel_timeout_ms: int = DEFAULT_CANCEL_TIMEOUT_MS

    def run(self) -> None:
        worker_class = type(self).__name__
        diag.event("worker.started", {
            "worker_class": worker_class,
            "thread_name": self.objectName() or worker_class,
        })
        t0 = time.perf_counter()
        try:
            payload = self.do_work()
            wall_ms = round((time.perf_counter() - t0) * 1000, 1)
            if self.isInterruptionRequested():
                diag.event("worker.cancelled", {
                    "worker_class": worker_class,
                    "elapsed_ms": wall_ms,
                })
                self.cancelled.emit()
            else:
                diag.event("worker.completed", {
                    "worker_class": worker_class,
                    "wall_ms": wall_ms,
                })
                self.result.emit(payload)
        except CancelledError:
            wall_ms = round((time.perf_counter() - t0) * 1000, 1)
            diag.event("worker.cancelled", {
                "worker_class": worker_class,
                "elapsed_ms": wall_ms,
            })
            self.cancelled.emit()
        except Exception as exc:
            wall_ms = round((time.perf_counter() - t0) * 1000, 1)
            try:
                diag.event("worker.error", {
                    "worker_class": worker_class,
                    "exception_type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                    "wall_ms": wall_ms,
                }, level="error")
            except Exception as diag_exc:
                # Never let diagnostic failure hide original exception,
                # but don't swallow it silently either.
                logger.error("Diagnostic recording failed: %s", diag_exc)
            self.error.emit(exc)

    def check_cancelled(self) -> None:
        """Raise :class:`CancelledError` if cancellation was requested.

        Subclasses should call this at natural loop boundaries.
        """
        if self.isInterruptionRequested():
            raise CancelledError("Worker cancelled")

    def do_work(self) -> object:
        """Override in subclasses to perform the actual work.

        Returns
        -------
        object
            Arbitrary result payload forwarded via :attr:`result`.
        """
        raise NotImplementedError("Subclasses must implement do_work()")


class FunctionWorker(BaseWorker):
    """Run a bound, snapshot-based operation through the normal worker lifecycle."""

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        self.operation = operation

    def do_work(self):
        return self.operation()
