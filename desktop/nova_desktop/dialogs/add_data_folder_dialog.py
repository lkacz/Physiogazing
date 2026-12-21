"""Dialog for reviewing and confirming folder scan results."""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.color_contrast import (
    apply_table_item_background,
    install_contrast_aware_table_delegate,
)

_FUZZY_MATCH_BG = QColor("#fff3cd")
_FUZZY_MATCH_FG = QColor("#202124")
_LOW_CONFIDENCE_FG = QColor("#ff9800")


class AddDataFolderDialog(QDialog):
    """Review folder scan results and confirm participant/session assignment."""

    def __init__(
        self,
        folder_path: str,
        discoveries: list,  # list[DiscoveredRecording]
        existing_ids: Optional[list[str]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Add Data Folder")
        available = self.screen().availableGeometry()
        self.resize(min(840, available.width() - 32), min(540, available.height() - 72))
        self._folder_path = folder_path
        self._discoveries = discoveries
        self._existing_ids = existing_ids or []
        self._build_ui()
        self._populate_table()
        self._table.cellChanged.connect(self._update_confirmation)
        self._update_confirmation()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        folder_label = QLabel(f"Add data from: {self._folder_path}")
        folder_label.setTextFormat(Qt.TextFormat.PlainText)
        folder_label.setWordWrap(True)
        layout.addWidget(folder_label)

        # Summary
        n_total = len(self._discoveries)
        n_nova = sum(1 for d in self._discoveries if d.type == "nova_bundle")
        n_other = n_total - n_nova
        parts: list[str] = []
        if n_nova:
            parts.append(f"{n_nova} NOVA bundle{'s' if n_nova != 1 else ''}")
        if n_other:
            parts.append(f"{n_other} file{'s' if n_other != 1 else ''}")
        summary = f"Found: {n_total} recording{'s' if n_total != 1 else ''}"
        if parts:
            summary += f" ({', '.join(parts)})"
        self._discovery_summary = summary
        self._summary_label = QLabel()
        self._summary_label.setWordWrap(True)
        layout.addWidget(self._summary_label)

        layout.addSpacing(8)

        # Table
        self._table = QTableWidget()
        self._table.setColumnCount(5)
        self._table.setHorizontalHeaderLabels(
            ["Files", "Participant", "Session", "Format", "Add?"]
        )
        self._table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self._table.setAlternatingRowColors(True)
        install_contrast_aware_table_delegate(self._table)
        layout.addWidget(self._table, stretch=1)

        # Select All / Deselect All
        sel_row = QHBoxLayout()
        btn_select_all = QPushButton("Select All")
        btn_deselect_all = QPushButton("Deselect All")
        btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_deselect_all.clicked.connect(lambda: self._set_all_checked(False))
        sel_row.addWidget(btn_select_all)
        sel_row.addWidget(btn_deselect_all)
        sel_row.addStretch()
        layout.addLayout(sel_row)

        # Warning label
        self._warning_label = QLabel("")
        self._warning_label.setWordWrap(True)
        self._warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self._warning_label.setStyleSheet("color: #ff9800;")
        layout.addWidget(self._warning_label)

        # Buttons
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Ok
        )
        self._add_button = self._btn_box.button(QDialogButtonBox.StandardButton.Ok)
        self._add_button.setText("Add All Checked")
        self._btn_box.accepted.connect(self.accept)
        self._btn_box.rejected.connect(self.reject)
        layout.addWidget(self._btn_box)

    def _populate_table(self) -> None:
        n = len(self._discoveries)
        self._table.setRowCount(n)
        self._needs_review = False

        # Build fuzzy match suggestions if we have existing participants
        fuzzy_matches: dict[str, str | None] = {}
        if self._existing_ids:
            from nova_services.study_service import suggest_id_matches

            new_ids = [d.suggested_participant_id for d in self._discoveries]
            fuzzy_matches = suggest_id_matches(self._existing_ids, new_ids)

        for i, disc in enumerate(self._discoveries):
            # Files column (read-only, show parent_folder/basename for context)
            if disc.type == "nova_bundle":
                parent = os.path.basename(os.path.dirname(disc.source_paths[0]))
                common = os.path.commonprefix(
                    [os.path.basename(p) for p in disc.source_paths]
                ).rstrip("_ ") or os.path.basename(disc.source_paths[0])
                display = f"{parent}/{common}" if parent else common
                display += f" ({len(disc.source_paths)} files)"
            else:
                parent = os.path.basename(os.path.dirname(disc.source_paths[0]))
                basename = os.path.basename(disc.source_paths[0])
                display = f"{parent}/{basename}" if parent else basename
            files_item = QTableWidgetItem(display)
            files_item.setFlags(files_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            files_item.setToolTip("\n".join(disc.source_paths))
            self._table.setItem(i, 0, files_item)

            # Participant ID (editable) — apply fuzzy match if available
            suggested_pid = disc.suggested_participant_id
            matched_existing = fuzzy_matches.get(suggested_pid)
            fuzzy = (
                matched_existing is not None
                and matched_existing != suggested_pid
                and suggested_pid not in self._existing_ids
            )
            if fuzzy:
                # Extract the shared numeric component for the tooltip
                import re as _re

                nums_new = set(_re.findall(r"\d+", suggested_pid))
                nums_old = set(_re.findall(r"\d+", matched_existing))
                shared = nums_new & nums_old
                shared_str = ", ".join(sorted(shared)) if shared else "?"
                pid_item = QTableWidgetItem(matched_existing)
                apply_table_item_background(
                    pid_item,
                    _FUZZY_MATCH_BG,
                    foreground=_FUZZY_MATCH_FG,
                )
                pid_item.setToolTip(
                    f"Matched from '{suggested_pid}' to existing "
                    f"'{matched_existing}' by numeric component '{shared_str}'"
                )
                files_item.setText(f"{display}\nReview ID match: {suggested_pid} → {matched_existing}")
            else:
                pid_item = QTableWidgetItem(suggested_pid or f"unknown_{i}")
                if disc.confidence < 0.5:
                    pid_item.setForeground(_LOW_CONFIDENCE_FG)
                    files_item.setText(f"{display}\nReview participant ID")
            self._table.setItem(i, 1, pid_item)

            # Session label (editable)
            session_item = QTableWidgetItem(disc.suggested_session_label or "ses01")
            self._table.setItem(i, 2, session_item)

            # Format (read-only)
            format_map = {
                "finapres_csv": "NOVA",
                "labchart_mat": "MAT",
                "edf": "EDF",
                "generic_text": "Text/CSV",
            }
            fmt_item = QTableWidgetItem(format_map.get(disc.format, disc.format))
            fmt_item.setFlags(fmt_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(i, 3, fmt_item)

            # Add checkbox
            cb = QCheckBox()
            cb.setAccessibleName(f"Add {display}")
            needs_review = fuzzy or disc.confidence < 0.5
            self._needs_review |= needs_review
            cb.setChecked(not needs_review)
            cb.toggled.connect(self._update_confirmation)
            cb_widget = QWidget()
            cb_layout = QHBoxLayout(cb_widget)
            cb_layout.addWidget(cb)
            cb_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cb_layout.setContentsMargins(0, 0, 0, 0)
            self._table.setCellWidget(i, 4, cb_widget)

        self._table.resizeRowsToContents()

    def _set_all_checked(self, checked: bool) -> None:
        for i in range(self._table.rowCount()):
            cb_widget = self._table.cellWidget(i, 4)
            if cb_widget is None:
                continue
            cb = cb_widget.findChild(QCheckBox)
            if cb is not None:
                with QSignalBlocker(cb):
                    cb.setChecked(checked)
        self._update_confirmation()

    def _update_confirmation(self) -> None:
        selected = 0
        missing_row = None
        for i in range(self._table.rowCount()):
            widget = self._table.cellWidget(i, 4)
            if widget is None or not widget.findChild(QCheckBox).isChecked():
                continue
            selected += 1
            if missing_row is None and any(not self._table.item(i, col).text().strip() for col in (1, 2)):
                missing_row = i + 1
        self._summary_label.setText(f"{self._discovery_summary} · {selected} selected")
        self._add_button.setEnabled(selected > 0 and missing_row is None)
        if missing_row is not None:
            message = f"Enter a participant and session for selected row {missing_row}, or deselect it."
        elif self._needs_review:
            message = "Review the participant IDs marked in the Files column before selecting those recordings."
        elif not selected:
            message = "Select at least one recording to add."
        else:
            message = ""
        self._warning_label.setText(message)
        self._warning_label.setVisible(bool(message))

    def get_confirmed_recordings(self) -> list[dict]:
        """Return list of confirmed recordings with user-edited IDs.

        Each dict has: participant_id, session_label, discovery_index
        """
        result: list[dict] = []
        for i in range(self._table.rowCount()):
            cb_widget = self._table.cellWidget(i, 4)
            if cb_widget is None:
                continue
            cb = cb_widget.findChild(QCheckBox)
            if cb is None or not cb.isChecked():
                continue
            pid = self._table.item(i, 1).text().strip()
            session = self._table.item(i, 2).text().strip()
            if not pid:
                pid = f"unknown_{i}"
            if not session:
                session = "ses01"
            result.append(
                {
                    "participant_id": pid,
                    "session_label": session,
                    "discovery_index": i,
                }
            )
        return result
