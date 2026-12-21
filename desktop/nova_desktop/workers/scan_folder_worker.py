"""Background worker for folder scanning."""
from __future__ import annotations

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.diagnostic_recorder import diag


class ScanFolderWorker(BaseWorker):
    """Scan a folder for data files on a background thread."""

    def __init__(self, folder_path: str, parent=None) -> None:
        super().__init__(parent)
        self._folder_path = folder_path

    def do_work(self):
        diag.event("worker.scan_folder.started", {"path": self._folder_path})
        self.progress.emit(0, 0, "Scanning folder for data files...")
        from nova_services.study_service import scan_data_folder

        results = scan_data_folder(self._folder_path)
        diag.event("worker.scan_folder.completed", {"n_results": len(results)})
        return results
