"""Select the cumulative statistics file for a Finapres project."""

from pathlib import Path
from threading import Event
from weakref import ref

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox

from nova_services.finapres_project_export import ProjectChangeRequired


class ProjectUpdateOperation(QObject):
    """Run on a worker, asking for approval on the GUI thread outside the file lock."""

    question = Signal(str)

    def __init__(self, parent, publish):
        super().__init__()
        self._window = ref(parent)
        self._publish = publish
        self._answered = Event()
        self._accepted = False
        self.question.connect(self._confirm, Qt.ConnectionType.QueuedConnection)

    @Slot(str)
    def _confirm(self, message):
        try:
            window = self._window()
            if window is None:
                return
            buttons = QMessageBox.StandardButton
            self._accepted = QMessageBox.question(
                window, "Review Finapres project changes", message,
                buttons.Yes | buttons.Cancel, buttons.Cancel,
            ) == buttons.Yes
        finally:
            self._answered.set()

    def __call__(self):
        try:
            return self._publish(approval="")
        except ProjectChangeRequired as change:
            fingerprint = change.fingerprint
            message = str(change)
        thread = QThread.currentThread()
        if thread.isInterruptionRequested():
            return None
        if thread == self.thread():
            self._confirm(message)
        else:
            self.question.emit(message)
        while not self._answered.wait(0.1):
            if thread.isInterruptionRequested():
                return None
        if not self._accepted or thread.isInterruptionRequested():
            return None
        # Re-read source bytes and the locked project. A concurrent change
        # invalidates the approval and leaves the newer recording untouched.
        try:
            return self._publish(approval=fingerprint)
        except ProjectChangeRequired as exc:
            raise ValueError("The project changed while you reviewed this update. Check it and retry.") from exc


_FILTERS = {
    "both": "Excel workbook with Wide and Long sheets (*.xlsx)",
    "wide": "Short (wide) project CSV (*.csv)",
    "long": "Long (tidy) project CSV (*.csv)",
}


def choose_finapres_project_file(parent, current_path=None, current_layout="both"):
    from nova_services.finapres_project_export import existing_finapres_project_layout

    filename, selected = QFileDialog.getSaveFileName(
        parent, "Create or update a project results file",
        str(current_path or "Finapres project.xlsx"), ";;".join(_FILTERS.values()),
        _FILTERS[current_layout], options=QFileDialog.Option.DontConfirmOverwrite,
    )
    if not filename:
        return None
    path = Path(filename)
    layout = next((key for key, label in _FILTERS.items() if label == selected), current_layout)
    if not path.suffix:
        path = path.with_suffix(".xlsx" if layout == "both" else ".csv")
    suffix = path.suffix.lower()
    if suffix not in (".xlsx", ".csv"):
        QMessageBox.warning(parent, "Project results", "Choose an Excel (.xlsx) or CSV (.csv) file.")
        return None
    try:
        existing = existing_finapres_project_layout(path)
    except (ValueError, OSError) as exc:
        QMessageBox.warning(parent, "Project results", str(exc))
        return None
    if existing:
        return path, existing
    if suffix == ".xlsx":
        return path, "both"
    if layout == "both":
        QMessageBox.warning(parent, "Project results", "For a new CSV, choose Short (wide) or Long (tidy) in the file type list.")
        return None
    return path, layout
