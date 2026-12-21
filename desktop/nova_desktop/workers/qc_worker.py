"""
QCWorker — background worker for the research QC pipeline.
"""

from __future__ import annotations

import copy
from typing import Any, Dict

from nova_research.config import QCConfig
from nova_services.signal_model import SessionSignals

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.diagnostic_recorder import diag


class QCWorker(BaseWorker):
    """Background worker for retained no-beat/range/rhythm QC evidence.

    Parameters
    ----------
    session_signals : SessionSignals
        The session data to run QC on.

    Returns (via result signal)
    ---------------------------
    dict[str, Any]
        Dict with session-level flags, per-signal beat masks, and per-check
        masks for segment-scoped review.
    """

    def __init__(
        self,
        session_signals: SessionSignals,
        config: QCConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.inputs_changed = False
        self._session = session_signals
        self._config = copy.deepcopy(config)

    def do_work(self) -> Dict[str, Any]:
        self.check_cancelled()
        diag.event("worker.qc.started", {
            "n_signals": len(self._session.signals),
        })
        self.progress.emit(0, 5, "Running QC pipeline...")

        from nova_research.qc_pipeline import run_qc_pipeline
        qc_result = run_qc_pipeline(self._session, self._config)
        self.check_cancelled()

        self.progress.emit(5, 5, "QC pipeline complete")
        diag.event("worker.qc.completed", {
            "n_flags": sum(1 for v in (qc_result.flags or {}).values() if v),
            "n_beat_masks": len(qc_result.beat_masks or {}),
            "n_check_mask_signals": len(qc_result.check_masks or {}),
        })
        # Return session flags plus masks needed by segment computation/review.
        return {
            "flags": qc_result.flags,
            "beat_masks": qc_result.beat_masks,
            "check_masks": qc_result.check_masks,
            "warnings": getattr(qc_result, "warnings", []),
            "no_beat_status": getattr(qc_result, "no_beat_status", {}),
        }
