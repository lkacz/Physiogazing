"""
StudySettingsDialog — edit study metadata and participant demographics.
"""

from __future__ import annotations

import copy
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nova_services.study_model import StudyFile
from nova_services.participant_demographics import (
    prefill_participant_demographics_from_recordings,
)

_SEX_OPTIONS = ["", "male", "female", "other"]
_HANDEDNESS_OPTIONS = ["", "right", "left", "ambidextrous"]

# Controlled-vocabulary columns rendered as dropdowns (BIDS RECOMMENDED levels).
_LEVEL_OPTIONS: dict[str, list[str]] = {
    "sex": _SEX_OPTIONS,
    "handedness": _HANDEDNESS_OPTIONS,
}

# Standard demographic keys that always appear as columns. age/sex/handedness
# are BIDS RECOMMENDED for participants.tsv, so they are always prompted; group
# is a common study variable.
_STANDARD_DEMO_KEYS = ["age", "sex", "handedness", "group"]


class StudySettingsDialog(QDialog):
    """Modal dialog for editing study metadata and participant demographics."""

    def __init__(self, study: StudyFile, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._study = copy.deepcopy(study)
        self._prefill_summary = prefill_participant_demographics_from_recordings(
            self._study,
            overwrite=False,
        )
        self.setWindowTitle("Study Settings")
        self.setMinimumSize(600, 450)
        self._build_ui()
        self._populate()
        self._connect_signals()

    # ── UI construction ────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self._tabs = QTabWidget()
        layout.addWidget(self._tabs, stretch=1)

        # Tab 1: General
        general_page = QWidget()
        form = QFormLayout(general_page)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        guidance = QLabel(
            "These are the core study fields. Full publication metadata for a "
            "BIDS dataset — DOI, funding, ethics, institution, keywords, "
            "how-to-cite — is entered when you choose "
            "<b>File → Generate Shareable Dataset</b>, and is saved with the "
            "study."
        )
        guidance.setWordWrap(True)
        form.addRow(guidance)

        self._edit_study_name = QLineEdit()
        form.addRow("Study name:", self._edit_study_name)

        self._edit_task_name = QLineEdit()
        self._edit_task_name.setPlaceholderText('e.g. "rest", "stress"')
        form.addRow("Task name:", self._edit_task_name)

        self._edit_task_desc = QLineEdit()
        self._edit_task_desc.setPlaceholderText("e.g. 5-min supine rest")
        form.addRow("Task description:", self._edit_task_desc)

        self._edit_license = QLineEdit()
        self._edit_license.setPlaceholderText("e.g. CC-BY-4.0")
        form.addRow("License:", self._edit_license)

        self._edit_authors = QLineEdit()
        self._edit_authors.setPlaceholderText("Comma-separated author names")
        form.addRow("Authors:", self._edit_authors)

        self._tabs.addTab(general_page, "General")

        # Tab 2: Participants
        participants_page = QWidget()
        p_layout = QVBoxLayout(participants_page)
        p_layout.setContentsMargins(12, 12, 12, 12)
        p_layout.setSpacing(8)

        self._table = QTableWidget()
        self._table.setAlternatingRowColors(True)
        p_layout.addWidget(self._table, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self._btn_prefill = QPushButton("Prefill from Source Files")
        btn_row.addWidget(self._btn_prefill)
        self._btn_add_column = QPushButton("Add Column...")
        btn_row.addWidget(self._btn_add_column)
        self._btn_import_csv = QPushButton("Import from CSV...")
        btn_row.addWidget(self._btn_import_csv)
        btn_row.addStretch()
        p_layout.addLayout(btn_row)

        self._tabs.addTab(participants_page, "Participants")

        # Button box
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self._btn_box)

    # ── Population ─────────────────────────────────────────────────

    def _populate(self) -> None:
        """Fill widgets from the study data."""
        self._edit_study_name.setText(self._study.study_name)
        bids = self._study.bids_metadata
        self._edit_task_name.setText(bids.task_name)
        self._edit_task_desc.setText(bids.task_description)
        self._edit_license.setText(bids.license)
        self._edit_authors.setText(", ".join(bids.authors))

        self._populate_table()

    def _populate_table(self) -> None:
        """Build the participants table from study data."""
        participants = self._study.participants

        # Collect all demographic keys across all participants
        self._demo_keys: list[str] = list(_STANDARD_DEMO_KEYS)
        for p in participants.values():
            for k in p.demographics:
                if k not in self._demo_keys:
                    self._demo_keys.append(k)

        col_labels = ["Participant ID"] + self._demo_keys
        pids = sorted(participants.keys())

        self._table.setColumnCount(len(col_labels))
        self._table.setRowCount(len(pids))
        self._table.setHorizontalHeaderLabels(col_labels)

        for row, pid in enumerate(pids):
            # Participant ID — read-only
            id_item = QTableWidgetItem(pid)
            id_item.setFlags(id_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(row, 0, id_item)

            demo = participants[pid].demographics
            for col, key in enumerate(self._demo_keys, start=1):
                value = demo.get(key, "")
                options = _LEVEL_OPTIONS.get(key)
                if options is not None:
                    combo = QComboBox()
                    combo.addItems(options)
                    current = str(value) if value else ""
                    idx = combo.findText(current, Qt.MatchFlag.MatchFixedString)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                    elif current:
                        # Preserve unrecognised value by adding it to the list
                        combo.addItem(current)
                        combo.setCurrentText(current)
                    self._table.setCellWidget(row, col, combo)
                else:
                    self._table.setItem(
                        row, col, QTableWidgetItem(str(value) if value else "")
                    )

        header = self._table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)

    # ── Signal wiring ──────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._btn_box.accepted.connect(self._apply_and_accept)
        self._btn_box.rejected.connect(self.reject)
        self._btn_add_column.clicked.connect(self._add_custom_column)
        self._btn_import_csv.clicked.connect(self._import_demographics_csv)
        self._btn_prefill.clicked.connect(self._prefill_from_source_files)

    # ── Actions ────────────────────────────────────────────────────

    def _add_custom_column(self) -> None:
        """Prompt for a new demographic column name and add it."""
        name, ok = QInputDialog.getText(
            self, "Add Demographic Column", "Column name:"
        )
        if not ok or not name.strip():
            return
        key = name.strip().lower()
        existing_lower = {k.lower() for k in self._demo_keys}
        if key in existing_lower or key == "participant id":
            QMessageBox.warning(
                self, "Duplicate Column", f"Column '{key}' already exists."
            )
            return

        self._demo_keys.append(key)
        col = self._table.columnCount()
        self._table.setColumnCount(col + 1)
        self._table.setHorizontalHeaderItem(col, QTableWidgetItem(key))
        for row in range(self._table.rowCount()):
            self._table.setItem(row, col, QTableWidgetItem(""))

    def _import_demographics_csv(self) -> None:
        """Import participant demographics from a CSV file.

        The CSV must have a column that matches participant IDs.  All
        other columns are imported as demographic fields.  Existing
        values are overwritten for matched participants.
        """
        import csv

        path, _ = QFileDialog.getOpenFileName(
            self, "Import Demographics CSV", "",
            "CSV files (*.csv *.tsv);;All files (*)",
        )
        if not path:
            return

        # Detect delimiter
        delimiter = "\t" if path.lower().endswith(".tsv") else ","
        try:
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                rows = list(reader)
        except Exception as exc:
            QMessageBox.critical(self, "Import Error", str(exc))
            return

        if not rows:
            QMessageBox.information(self, "Empty File", "The CSV file has no rows.")
            return

        # Identify the participant ID column
        headers = list(rows[0].keys())
        id_candidates = [
            h for h in headers
            if h.lower() in (
                "participant_id", "id", "subject", "sub", "pid",
                "participant", "subject_id",
            )
        ]
        if len(id_candidates) == 1:
            id_col = id_candidates[0]
        else:
            id_col, ok = QInputDialog.getItem(
                self, "Select ID Column",
                "Which column contains participant IDs?",
                headers, 0, False,
            )
            if not ok:
                return

        # Match rows to existing participants
        existing_pids = set(self._study.participants.keys())
        demo_cols = [h for h in headers if h != id_col]
        matched = 0
        unmatched: list[str] = []

        for row in rows:
            pid = (row.get(id_col) or "").strip()
            if not pid or pid not in existing_pids:
                if pid:
                    unmatched.append(pid)
                continue
            matched += 1
            for col in demo_cols:
                val = (row.get(col) or "").strip()
                self._study.participants[pid].demographics[col.lower()] = val

        # Rebuild table to show imported data
        self._populate_table()

        msg = f"Imported demographics for {matched} participant(s)."
        if unmatched:
            msg += (
                f"\n\n{len(unmatched)} ID(s) not matched: "
                + ", ".join(unmatched[:10])
            )
            if len(unmatched) > 10:
                msg += f" ... and {len(unmatched) - 10} more"
        QMessageBox.information(self, "Import Complete", msg)

    def _prefill_from_source_files(self) -> None:
        """Fill empty demographic cells from linked recording metadata."""
        summary = prefill_participant_demographics_from_recordings(
            self._study,
            overwrite=False,
        )
        self._populate_table()

        fields = int(summary.get("fields_prefilled", 0) or 0)
        conflicts = list(summary.get("conflicts", []) or [])
        if fields:
            msg = f"Prefilled {fields} empty demographic field(s) from source files."
        else:
            msg = "No empty demographic fields could be prefilled from source files."
        if conflicts:
            msg += "\n\nConflicts were left unchanged:"
            for conflict in conflicts[:8]:
                participant_id = conflict.get("participant_id", "")
                field = conflict.get("field", "")
                values = ", ".join(str(v) for v in conflict.get("values", []))
                msg += f"\n- {participant_id}: {field} = {values}"
            if len(conflicts) > 8:
                msg += f"\n... and {len(conflicts) - 8} more"
        QMessageBox.information(self, "Prefill Complete", msg)

    def _apply_and_accept(self) -> None:
        """Read widget values back into the study copy, then accept."""
        self._study.study_name = self._edit_study_name.text().strip()

        bids = self._study.bids_metadata
        bids.task_name = self._edit_task_name.text().strip()
        bids.task_description = self._edit_task_desc.text().strip()
        bids.license = self._edit_license.text().strip()

        authors_text = self._edit_authors.text().strip()
        bids.authors = (
            [a.strip() for a in authors_text.split(",") if a.strip()]
            if authors_text
            else []
        )

        # Read participant demographics from the table
        for row in range(self._table.rowCount()):
            pid_item = self._table.item(row, 0)
            if pid_item is None:
                continue
            pid = pid_item.text()
            if pid not in self._study.participants:
                continue
            demo: dict[str, Any] = {}
            for col, key in enumerate(self._demo_keys, start=1):
                if key in _LEVEL_OPTIONS:
                    widget = self._table.cellWidget(row, col)
                    if isinstance(widget, QComboBox):
                        val = widget.currentText()
                    else:
                        item = self._table.item(row, col)
                        val = item.text() if item else ""
                else:
                    item = self._table.item(row, col)
                    val = item.text().strip() if item else ""
                demo[key] = val  # preserve empty strings; don't silently drop
            self._study.participants[pid].demographics = demo

        self.accept()

    # ── Public API ─────────────────────────────────────────────────

    def get_updated_study(self) -> StudyFile:
        """Return the study with user edits applied."""
        return self._study
