"""
RelinkDialog -- re-locate missing source files after a study is opened.

When source files have moved (e.g. external drive letter changed, folder
restructured), this dialog lets the user browse to the new location for
each missing file and updates the Recording objects in-place.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_services.study_model import StudyFile

logger = logging.getLogger(__name__)

_RELINKED_FG = QColor("#4caf50")


class RelinkDialog(QDialog):
    """Modal dialog for relinking missing source files in a study."""

    def __init__(
        self,
        study: StudyFile,
        missing: dict[str, list[str]],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Relink Missing Source Files")
        self.setMinimumSize(700, 350)

        self._study = study
        # {recording_id: [missing_path, ...]}
        self._missing = missing
        # {(recording_id, original_path): new_path}
        self._relinked: dict[tuple[str, str], str] = {}
        # Total number of missing file entries
        self._total = sum(len(paths) for paths in missing.values())

        self._build_ui()

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        header = QLabel("The following recordings have missing source files:")
        layout.addWidget(header)

        # Table: Recording | Missing File | Status | Action
        self._table = QTableWidget()
        self._table.setColumnCount(4)
        self._table.setHorizontalHeaderLabels(
            ["Recording", "Missing File", "Status", "Action"]
        )
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents,
        )
        self._table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch,
        )
        self._table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents,
        )
        self._table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.ResizeToContents,
        )
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self._table.verticalHeader().setVisible(False)

        row = 0
        self._row_keys: list[tuple[str, str]] = []
        for rec_id, paths in sorted(self._missing.items()):
            for path in paths:
                self._table.insertRow(row)
                self._row_keys.append((rec_id, path))

                # Recording ID
                id_item = QTableWidgetItem(rec_id)
                id_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self._table.setItem(row, 0, id_item)

                # Missing path
                path_item = QTableWidgetItem(path)
                path_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                path_item.setToolTip(path)
                self._table.setItem(row, 1, path_item)

                # Status
                status_item = QTableWidgetItem("Missing")
                status_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self._table.setItem(row, 2, status_item)

                # Browse button
                btn = QPushButton("Browse")
                btn.setProperty("_row", row)
                btn.clicked.connect(lambda checked, r=row: self._browse(r))
                self._table.setCellWidget(row, 3, btn)

                row += 1

        layout.addWidget(self._table)

        # Counter label
        self._counter_label = QLabel()
        self._update_counter()
        layout.addWidget(self._counter_label)

        # Button box
        bbox = QDialogButtonBox()
        self._cancel_btn = bbox.addButton(QDialogButtonBox.StandardButton.Cancel)
        self._done_btn = bbox.addButton("Done", QDialogButtonBox.ButtonRole.AcceptRole)
        bbox.accepted.connect(self.accept)
        bbox.rejected.connect(self.reject)
        layout.addWidget(bbox)

    # ── Interaction ──────────────────────────────────────────────────

    def _browse(self, row: int) -> None:
        rec_id, original_path = self._row_keys[row]
        old = Path(original_path)

        # Build a filter from the original extension
        ext = old.suffix
        if ext:
            file_filter = f"Data files (*{ext});;All files (*)"
        else:
            file_filter = "All files (*)"

        # Start in the parent dir of the original path if it exists,
        # otherwise fall back to the study directory
        start_dir = str(old.parent) if old.parent.exists() else str(
            Path(self._study.study_path).parent
        )

        new_path, _ = QFileDialog.getOpenFileName(
            self,
            f"Locate replacement for {old.name}",
            start_dir,
            file_filter,
        )
        if not new_path:
            return

        new_path = str(Path(new_path).resolve())
        self._relinked[(rec_id, original_path)] = new_path

        # Update table visuals
        self._table.item(row, 1).setText(new_path)
        self._table.item(row, 1).setToolTip(new_path)
        status_item = self._table.item(row, 2)
        status_item.setText("\u2714 Relinked")
        status_item.setForeground(_RELINKED_FG)

        self._update_counter()
        logger.info(
            "Relinked %s: %s -> %s", rec_id, original_path, new_path,
        )

    def _update_counter(self) -> None:
        n_done = len(self._relinked)
        self._counter_label.setText(
            f"Relinked: {n_done} of {self._total}"
        )

    # ── Public API ───────────────────────────────────────────────────

    def get_relinked_paths(self) -> dict[str, list[str]]:
        """Return ``{recording_id: [new_paths]}`` for relinked recordings.

        For each recording that had at least one file relinked, the
        returned list contains the *full* updated ``source_paths`` list
        (original paths that were not relinked are kept as-is).
        """
        from nova_services.study_service import get_recording

        updated: dict[str, list[str]] = {}
        # Collect all recording IDs that had at least one relink
        affected_ids = {rec_id for rec_id, _ in self._relinked}

        for rec_id in affected_ids:
            rec = get_recording(self._study, rec_id)
            if rec is None:
                continue
            new_paths: list[str] = []
            for orig_path in rec.source_paths:
                replacement = self._relinked.get((rec_id, orig_path))
                if replacement is not None:
                    new_paths.append(replacement)
                else:
                    new_paths.append(orig_path)
            updated[rec_id] = new_paths

        return updated
