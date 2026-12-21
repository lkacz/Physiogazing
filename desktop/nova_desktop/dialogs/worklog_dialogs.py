"""Worklog export and import dialogs.

WorklogExportDialog — previews sanitized worklog data and exports to
a ``.nova-worklog.zip`` file after researcher acknowledgement.

WorklogImportDialog — imports a shared worklog archive into the
autonomy memory store.
"""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_desktop.workers.base_worker import BaseWorker
from nova_services.worklog_export import (
    _MAX_ZIP_ENTRY_BYTES,
    _MAX_ZIP_TOTAL_BYTES,
    export_worklog,
    import_worklog,
    preview_worklog,
)

logger = logging.getLogger(__name__)


# ── Untrusted-archive guards ────────────────────────────────────────
#
# The preview below is the FIRST thing the app does with an archive that
# came from another researcher, so it must apply the same zip-bomb limits
# that ``import_worklog`` enforces before it reads any member.


def _validate_worklog_archive_sizes(zf: zipfile.ZipFile) -> None:
    """Raise if declared decompressed sizes exceed the worklog limits."""
    total_uncompressed = 0
    for info in zf.infolist():
        if info.file_size > _MAX_ZIP_ENTRY_BYTES:
            raise ValueError(
                f"Worklog entry {info.filename!r} exceeds maximum "
                f"decompressed size ({info.file_size:,} bytes > "
                f"{_MAX_ZIP_ENTRY_BYTES:,} bytes)"
            )
        total_uncompressed += info.file_size
    if total_uncompressed > _MAX_ZIP_TOTAL_BYTES:
        raise ValueError(
            f"Worklog total decompressed size exceeds limit "
            f"({total_uncompressed:,} bytes > "
            f"{_MAX_ZIP_TOTAL_BYTES:,} bytes)"
        )


def _read_worklog_member(zf: zipfile.ZipFile, name: str) -> bytes:
    """Read one archive member, capping the ACTUAL decompressed bytes.

    ``ZipInfo.file_size`` comes from the attacker-controlled central
    directory, so the declared-size check above can be under-reported.
    Streaming one byte past the limit catches that case.
    """
    with zf.open(name, "r") as fh:
        data = fh.read(_MAX_ZIP_ENTRY_BYTES + 1)
    if len(data) > _MAX_ZIP_ENTRY_BYTES:
        raise ValueError(
            f"Worklog entry {name!r} exceeds maximum decompressed size "
            f"({_MAX_ZIP_ENTRY_BYTES:,} bytes)"
        )
    return data


# ── Workers ─────────────────────────────────────────────────────────


class _PreviewWorker(BaseWorker):
    """Generate worklog preview in a background thread."""

    def __init__(self, study: Any, app_state: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self._study = study
        self._app_state = app_state

    def do_work(self) -> dict:
        return preview_worklog(self._study, self._app_state)


class _ExportWorker(BaseWorker):
    """Run worklog export in a background thread."""

    def __init__(self, study: Any, app_state: Any, path: str, parent: Any = None) -> None:
        super().__init__(parent)
        self._study = study
        self._app_state = app_state
        self._path = path

    def do_work(self) -> str:
        return export_worklog(
            self._study,
            self._app_state,
            self._path,
            researcher_acknowledged=True,
        )


class _SummaryWorker(BaseWorker):
    """Read worklog archive and produce summary text in a background thread."""

    def __init__(self, path: str, parent: Any = None) -> None:
        super().__init__(parent)
        self._path = path

    def do_work(self) -> dict:
        """Return dict with 'text' and 'valid' keys."""
        with zipfile.ZipFile(self._path, "r") as zf:
            _validate_worklog_archive_sizes(zf)
            names = zf.namelist()
            if "manifest.json" not in names:
                return {"text": "Invalid worklog: missing manifest.json", "valid": False}

            manifest = json.loads(
                _read_worklog_member(zf, "manifest.json").decode("utf-8")
            )
            if manifest.get("format") != "nova-worklog":
                return {
                    "text": f"Invalid format: {manifest.get('format')!r}",
                    "valid": False,
                }

            if "corrections.json" not in names:
                return {"text": "Invalid worklog: missing corrections.json", "valid": False}

            corrections_raw = _read_worklog_member(
                zf, "corrections.json"
            ).decode("utf-8")
            corrections = json.loads(corrections_raw)

            ack_missing = "acknowledgement.json" not in names
            if ack_missing:
                logger.warning(
                    "Worklog archive %s is missing acknowledgement.json",
                    self._path,
                )

        # Build summary text
        n_corrections = len(corrections)
        categories: dict[str, int] = {}
        for c in corrections:
            cat = c.get("category", "unknown")
            categories[cat] = categories.get(cat, 0) + 1

        created = manifest.get("created_at", "unknown")

        lines = [
            f"Worklog: {Path(self._path).name}",
            f"Created: {created}",
            f"Corrections: {n_corrections}",
            "",
            "Categories:",
        ]
        for cat, count in sorted(categories.items()):
            lines.append(f"  {cat}: {count}")

        if ack_missing:
            lines.append("")
            lines.append(
                "WARNING: This worklog is missing acknowledgement.json. "
                "The exporter may not have confirmed that data is "
                "free of personal information."
            )

        return {"text": "\n".join(lines), "valid": True}


class _ImportWorker(BaseWorker):
    """Run worklog import in a background thread."""

    def __init__(self, path: str, memory_store: Any, parent: Any = None) -> None:
        super().__init__(parent)
        self._path = path
        self._memory_store = memory_store

    def do_work(self) -> int:
        return import_worklog(self._path, self._memory_store)


# ── Dialogs ─────────────────────────────────────────────────────────


class WorklogExportDialog(QDialog):
    """Preview and export a sanitized worklog archive.

    Parameters
    ----------
    study : StudyFile
        The loaded study model (used for pseudonymization).
    app_state : AppState
        Current application state (used for outcome summaries).
    parent : QWidget | None
        Parent widget for the dialog.
    """

    def __init__(self, study: Any, app_state: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Worklog")
        self.setMinimumSize(700, 500)

        self._study = study
        self._app_state = app_state
        self._worker: BaseWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Header
        header = QLabel("Worklog Export Preview")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        root.addWidget(header)

        description = QLabel(
            "Review the sanitized preview below. All participant identifiers "
            "have been pseudonymized. No raw signal data is included."
        )
        description.setWordWrap(True)
        root.addWidget(description)

        # Preview text area
        self._preview_text = QTextEdit(self)
        self._preview_text.setReadOnly(True)
        root.addWidget(self._preview_text, stretch=1)

        # Acknowledgement checkbox
        self._ack_checkbox = QCheckBox(
            "I acknowledge that the shared material does not contain personal "
            "information about research participants. I have reviewed the "
            "sanitized preview.",
            self,
        )
        self._ack_checkbox.stateChanged.connect(self._on_ack_changed)
        root.addWidget(self._ack_checkbox)

        # Buttons
        self._button_box = QDialogButtonBox(self)
        self._export_btn = self._button_box.addButton("Export", QDialogButtonBox.ButtonRole.AcceptRole)
        self._export_btn.setEnabled(False)
        self._button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._button_box.accepted.connect(self._on_export)
        self._button_box.rejected.connect(self.reject)
        root.addWidget(self._button_box)

        # Tooltips
        apply_tooltip(
            self._ack_checkbox,
            "You must confirm that the exported worklog does not contain personal information about research participants",
        )
        apply_tooltip(
            self._export_btn,
            "Export the sanitized worklog as a .nova-worklog.zip file",
        )
        apply_tooltip(
            self._preview_text,
            "Preview of the sanitized content that will be exported",
        )

        # Generate preview in background
        self._generate_preview()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait(3000)
        super().closeEvent(event)

    def _generate_preview(self) -> None:
        """Start background worker to generate preview."""
        self._preview_text.setPlainText("Loading preview...")
        self._ack_checkbox.setEnabled(False)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        worker = _PreviewWorker(self._study, self._app_state, self)
        worker.result.connect(self._on_preview_result)
        worker.error.connect(self._on_preview_error)
        self._worker = worker
        worker.start()

    def _on_preview_result(self, preview: object) -> None:
        """Handle successful preview generation."""
        QApplication.restoreOverrideCursor()
        self._preview_text.setPlainText(_format_preview(preview))
        self._ack_checkbox.setEnabled(True)
        self._worker = None

    def _on_preview_error(self, exc: Exception) -> None:
        """Handle preview generation failure."""
        QApplication.restoreOverrideCursor()
        if isinstance(exc, FileNotFoundError):
            self._preview_text.setPlainText(
                f"Cannot generate preview:\n\n{exc}\n\n"
                "Ensure at least one AI session has been run before exporting."
            )
        else:
            logger.exception("Unexpected error generating worklog preview")
            self._preview_text.setPlainText(
                f"Error generating preview:\n\n{exc}"
            )
        self._ack_checkbox.setEnabled(False)
        self._worker = None

    def _on_ack_changed(self, state: int) -> None:
        self._export_btn.setEnabled(bool(state))

    def _on_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Worklog",
            "",
            "Nova Worklog (*.nova-worklog.zip)",
        )
        if not path:
            return

        if not path.endswith(".nova-worklog.zip"):
            path += ".nova-worklog.zip"

        self._export_btn.setEnabled(False)
        self._preview_text.setPlainText("Exporting...")

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        worker = _ExportWorker(self._study, self._app_state, path, self)
        worker.result.connect(self._on_export_result)
        worker.error.connect(self._on_export_error)
        self._worker = worker
        worker.start()

    def _on_export_result(self, result_path: object) -> None:
        """Handle successful export."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        QMessageBox.information(
            self,
            "Export Successful",
            f"Worklog exported to:\n{result_path}",
        )
        self.accept()

    def _on_export_error(self, exc: Exception) -> None:
        """Handle export failure."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        logger.exception("Worklog export failed")
        QMessageBox.critical(
            self,
            "Export Failed",
            f"Could not export worklog:\n\n{exc}",
        )
        # Re-enable controls so the user can retry
        self._export_btn.setEnabled(self._ack_checkbox.isChecked())
        self._generate_preview()


class WorklogImportDialog(QDialog):
    """Import a shared worklog archive into repository memory.

    Parameters
    ----------
    memory_store : AutonomyMemory
        The memory store to write imported corrections into.
    parent : QWidget | None
        Parent widget for the dialog.
    """

    def __init__(self, memory_store: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Worklog")
        self.setMinimumSize(550, 350)

        self._memory_store = memory_store
        self._selected_path: str | None = None
        self._worker: BaseWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Header
        header = QLabel("Import Worklog")
        header.setStyleSheet("font-size: 14px; font-weight: bold;")
        root.addWidget(header)

        description = QLabel(
            "Select a .nova-worklog.zip file to import corrections "
            "into repository memory."
        )
        description.setWordWrap(True)
        root.addWidget(description)

        # File selection row
        file_row = QHBoxLayout()
        self._file_label = QLabel("No file selected")
        self._file_label.setStyleSheet("color: gray;")
        file_row.addWidget(self._file_label, stretch=1)
        self._select_btn = QPushButton("Select File")
        self._select_btn.clicked.connect(self._on_select_file)
        file_row.addWidget(self._select_btn)
        root.addLayout(file_row)

        # Summary area
        self._summary_text = QTextEdit(self)
        self._summary_text.setReadOnly(True)
        self._summary_text.setPlaceholderText(
            "Select a worklog file to see its contents."
        )
        root.addWidget(self._summary_text, stretch=1)

        # Buttons
        self._button_box = QDialogButtonBox(self)
        self._import_btn = self._button_box.addButton("Import", QDialogButtonBox.ButtonRole.AcceptRole)
        self._import_btn.setEnabled(False)
        self._button_box.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._button_box.accepted.connect(self._on_import)
        self._button_box.rejected.connect(self.reject)
        root.addWidget(self._button_box)

        # Tooltips
        apply_tooltip(
            self._select_btn,
            "Select a .nova-worklog.zip file to import",
        )
        apply_tooltip(
            self._import_btn,
            "Import corrections from the worklog into repository memory",
        )
        apply_tooltip(
            self._summary_text,
            "Summary of the selected worklog contents",
        )

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.requestInterruption()
            self._worker.wait(3000)
        super().closeEvent(event)

    def _on_select_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Worklog",
            "",
            "Nova Worklog (*.nova-worklog.zip)",
        )
        if not path:
            return

        self._selected_path = path
        self._file_label.setText(path)
        self._file_label.setStyleSheet("")
        self._load_summary(path)

    def _load_summary(self, path: str) -> None:
        """Start background worker to read the worklog archive and display a summary."""
        self._summary_text.setPlainText("Loading...")
        self._import_btn.setEnabled(False)
        self._select_btn.setEnabled(False)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        worker = _SummaryWorker(path, self)
        worker.result.connect(self._on_summary_result)
        worker.error.connect(self._on_summary_error)
        self._worker = worker
        worker.start()

    def _on_summary_result(self, payload: object) -> None:
        """Handle successful summary loading."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        self._select_btn.setEnabled(True)
        self._summary_text.setPlainText(payload["text"])
        self._import_btn.setEnabled(payload["valid"])

    def _on_summary_error(self, exc: Exception) -> None:
        """Handle summary loading failure."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        self._select_btn.setEnabled(True)
        logger.exception("Failed to read worklog archive")
        self._summary_text.setPlainText(
            f"Error reading worklog:\n\n{exc}"
        )
        self._import_btn.setEnabled(False)

    def _on_import(self) -> None:
        if not self._selected_path:
            return

        self._import_btn.setEnabled(False)
        self._select_btn.setEnabled(False)
        self._summary_text.setPlainText("Importing...")

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        worker = _ImportWorker(self._selected_path, self._memory_store, self)
        worker.result.connect(self._on_import_result)
        worker.error.connect(self._on_import_error)
        self._worker = worker
        worker.start()

    def _on_import_result(self, count: object) -> None:
        """Handle successful import."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        QMessageBox.information(
            self,
            "Import Successful",
            f"{count} entries added to repository memory.",
        )
        self.accept()

    def _on_import_error(self, exc: Exception) -> None:
        """Handle import failure."""
        QApplication.restoreOverrideCursor()
        self._worker = None
        self._select_btn.setEnabled(True)
        logger.exception("Worklog import failed")
        QMessageBox.critical(
            self,
            "Import Failed",
            f"Could not import worklog:\n\n{exc}",
        )
        # Re-enable so user can retry
        self._import_btn.setEnabled(True)


# ── Helpers ──────────────────────────────────────────────────────────


def _format_preview(preview: dict[str, Any]) -> str:
    """Format preview_worklog() output as readable text."""
    lines: list[str] = []

    lines.append("=== Worklog Export Preview ===")
    lines.append("")

    # Pseudonymization
    pseudo = preview.get("pseudonymization", {})
    lines.append("Pseudonymization:")
    lines.append(f"  Participants: {pseudo.get('participant_count', 0)}")
    lines.append(f"  Sessions:     {pseudo.get('session_count', 0)}")
    lines.append(f"  Recordings:   {pseudo.get('recording_count', 0)}")
    lines.append("")

    # LLM interactions
    llm = preview.get("llm_interactions", {})
    lines.append("LLM Interactions:")
    if llm.get("available"):
        lines.append(f"  Entries: {llm.get('entry_count', 0)}")
        sample = llm.get("sample_entry")
        if sample:
            lines.append("  Sample entry (truncated):")
            for key in ("system_message", "response_text"):
                val = sample.get(key, "")
                if val:
                    lines.append(f"    {key}: {val}")
    else:
        lines.append("  Not available")
    lines.append("")

    # Corrections
    corr = preview.get("corrections", {})
    lines.append("Corrections:")
    if corr.get("available"):
        lines.append(f"  Count: {corr.get('correction_count', 0)}")
        by_type = corr.get("by_type", {})
        if by_type:
            lines.append("  By type:")
            for ct, count in sorted(by_type.items()):
                lines.append(f"    {ct}: {count}")
    elif corr.get("error"):
        lines.append(f"  {corr['error']}")
    else:
        lines.append("  Not available")
    lines.append("")

    # Outcomes
    outcomes = preview.get("outcomes", {})
    if outcomes:
        lines.append("Outcome Summaries:")
        lines.append(f"  {json.dumps(outcomes, indent=4, default=str)}")

    return "\n".join(lines)
