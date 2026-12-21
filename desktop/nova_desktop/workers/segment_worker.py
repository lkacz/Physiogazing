"""
SegmentWorker — segment statistics computation.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

from nova_services.segments import (
    HeterogeneousSegmentResult,
    SegmentConfig,
    SegmentDef,
    compute_heterogeneous_segment_results,
)
from nova_services.signal_model import SessionSignals

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.diagnostic_recorder import diag
from nova_services.segment_processing_scope import SegmentProcessingConfig


class SegmentWorker(BaseWorker):
    """Background worker for computing segment statistics.

    Parameters
    ----------
    session_signals : SessionSignals
        The session data.
    segment_defs : list[SegmentDef]
        Segment boundary definitions.
    config : SegmentConfig
        Computation configuration.
    qc_beat_masks : dict[str, np.ndarray] | None
        Per-signal QC beat masks from the QC pipeline.
    qc_check_masks : dict[str, dict[str, Any]] | None
        Optional per-check QC masks used only for retained NB/PR/Rh export
        counts.

    Returns (via result signal)
    ---------------------------
    list[HeterogeneousSegmentResult]
        Per-segment statistics for all signals.
    """

    def __init__(
        self,
        session_signals: SessionSignals,
        segment_defs: List[SegmentDef],
        config: SegmentConfig,
        qc_beat_masks: Dict[str, Any] | None = None,
        qc_check_masks: Dict[str, Dict[str, Any]] | None = None,
        source_delays: Dict[str, float] | None = None,
        user_exclusion_regions: List[Any] | Dict[str, List[Any]] | None = None,
        processing_config: Any = None,
        detection_settings: Dict[str, Dict[str, Any]] | None = None,
        recording_scope: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        # Set and read on the UI thread when edits supersede this snapshot.
        self.inputs_changed = False
        self._session = session_signals  # already a readonly_copy from caller
        # Snapshot every mutable computation input before the background thread
        # starts. SegmentConfig and the mask containers are mutable; retaining
        # caller references would allow mid-run UI changes to alter results
        # without matching provenance.
        self._defs = copy.deepcopy(list(segment_defs))
        self._config = copy.deepcopy(config)
        self._qc_beat_masks = copy.deepcopy(qc_beat_masks) if qc_beat_masks else None
        self._qc_check_masks = copy.deepcopy(qc_check_masks) if qc_check_masks else None
        self._source_delays = dict(source_delays) if source_delays else None
        if isinstance(user_exclusion_regions, dict):
            self._user_exclusion_regions = {
                str(key): list(value)
                for key, value in user_exclusion_regions.items()
            }
        else:
            self._user_exclusion_regions = (
                list(user_exclusion_regions) if user_exclusion_regions else None
            )
        self._processing_config = copy.deepcopy(processing_config)
        self._detection_settings = copy.deepcopy(detection_settings or {})
        self._recording_scope = str(recording_scope or "").strip() or None

    def do_work(self) -> List[HeterogeneousSegmentResult]:
        processing_config = getattr(self, "_processing_config", None)
        if not isinstance(processing_config, SegmentProcessingConfig):
            processing_config = None
        diag.event("worker.segments.started", {
            "n_segments": len(self._defs),
            "n_signals": len(self._session.signals),
            "processing_mode": getattr(
                processing_config,
                "mode",
                "recording",
            ),
        })
        total = len(self._defs)
        self.progress.emit(0, total, "Computing segment statistics...")

        self.check_cancelled()
        kwargs = {
            "qc_flags": self._qc_beat_masks,
            "source_delays": self._source_delays,
        }
        qc_check_masks = self._qc_check_masks
        if qc_check_masks is not None:
            kwargs["qc_check_masks"] = qc_check_masks
        user_exclusion_regions = self._user_exclusion_regions
        if user_exclusion_regions:
            kwargs["user_exclusion_regions"] = user_exclusion_regions
        if processing_config is not None and processing_config.enabled:
            from nova_services.segment_processing_scope import (
                compute_segment_local_results,
            )

            results = compute_segment_local_results(
                self._session.signals,
                self._defs,
                self._config,
                self._detection_settings,
                processing_config,
                qc_flags=self._qc_beat_masks,
                qc_check_masks=self._qc_check_masks,
                source_delays=self._source_delays,
                user_exclusion_regions=self._user_exclusion_regions,
                recording_scope=self._recording_scope,
            )
        else:
            results = compute_heterogeneous_segment_results(
                self._session.signals,
                self._defs,
                self._config,
                **kwargs,
            )

        self.progress.emit(total, total, "Segment computation complete")
        diag.event("worker.segments.completed", {
            "n_results": len(results),
        })
        return results
