"""Background worker for BIDS-targeted folder export."""

from __future__ import annotations

from typing import Any

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.bids_export import export_bids
from nova_services.study_model import StudyFile


class BIDSExportWorker(BaseWorker):
    """Run :func:`export_bids` on a background thread."""

    #: BIDS export copies as many files as dataset export, so reaching the
    #: next cancellation checkpoint can take longer than the default.
    cancel_timeout_ms: int = 30_000

    def __init__(
        self,
        study: StudyFile,
        output_dir: str,
        analysis_cache: dict[str, Any] | None = None,
        session_snapshots_by_recording: dict[str, Any] | None = None,
        tier1_settings_report: dict[str, Any] | None = None,
        tier1_manual_edits: dict[str, Any] | None = None,
        parent: Any = None,
    ):
        super().__init__(parent)
        self._study = study
        self._output_dir = output_dir
        self._analysis_cache = analysis_cache
        self._session_snapshots_by_recording = session_snapshots_by_recording
        self._tier1_settings_report = tier1_settings_report
        self._tier1_manual_edits = tier1_manual_edits

    def do_work(self):
        def _progress(current: int, total: int, msg: str) -> None:
            self.check_cancelled()
            self.progress.emit(current, total, msg)

        # Total is unknown until export_bids reaches the recording loop, so
        # this first tick leaves the progress bar indeterminate.
        _progress(0, 0, "Generating metadata files...")

        result = export_bids(
            self._study,
            self._output_dir,
            analysis_cache=self._analysis_cache,
            session_snapshots_by_recording=self._session_snapshots_by_recording,
            tier1_settings_report=self._tier1_settings_report,
            tier1_manual_edits=self._tier1_manual_edits,
            progress_callback=_progress,
        )

        self.progress.emit(1, 1, "BIDS export complete")
        return result
