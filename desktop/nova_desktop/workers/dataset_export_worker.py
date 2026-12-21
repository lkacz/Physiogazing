"""Background worker for shareable dataset generation."""

from __future__ import annotations

import copy
from typing import Any

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.dataset_export import export_shareable_dataset
from nova_services.study_model import StudyFile


class DatasetExportWorker(BaseWorker):
    """Run :func:`export_shareable_dataset` on a background thread."""

    #: Dataset export can take longer than usual (many files to copy).
    cancel_timeout_ms: int = 30_000

    def __init__(
        self,
        study: StudyFile,
        output_dir: str,
        metadata: dict[str, Any],
        analysis_cache: dict[str, Any],
        qc_config: Any | None = None,
        session_snapshots_by_recording: dict[str, Any] | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._study = study
        self._output_dir = output_dir
        self._metadata = copy.deepcopy(metadata)
        self._analysis_cache = copy.deepcopy(analysis_cache)
        self._qc_config = copy.deepcopy(qc_config)
        # Signal snapshots carry large arrays and are read-only here, so they
        # are passed by reference like the BIDS export worker does.
        self._session_snapshots_by_recording = session_snapshots_by_recording

    def do_work(self) -> dict[str, Any]:
        def _progress(current: int, total: int, msg: str) -> None:
            self.check_cancelled()
            self.progress.emit(current, total, msg)

        return export_shareable_dataset(
            study=self._study,
            output_dir=self._output_dir,
            metadata=self._metadata,
            analysis_cache=self._analysis_cache,
            qc_config=self._qc_config,
            session_snapshots_by_recording=self._session_snapshots_by_recording,
            progress_callback=_progress,
        )
