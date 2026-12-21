"""StructureBuilderDialog — design-first study skeleton builder UI (P6b).

Collects a declarative :class:`~nova_services.structure_builder.StudyDesign`
(groups × participants × sessions × recording-types × signal-roles) and hands it
to :func:`~nova_services.structure_builder.build_study_skeleton`. A single
scrolling form; supports flat or one-level-nested groups (e.g. groups-of-four
each split into pairs). Auto-generated group labels can be renamed later in the
recording panel.

The dialog logic is decoupled from Qt event simulation via :meth:`get_design`,
which reads the widgets and returns a ``StudyDesign`` — this is what tests drive.
"""
from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_services.structure_builder import (
    GroupSpec,
    RecordingSpec,
    StudyDesign,
    build_study_skeleton,
)

_FORMATS = ["finapres_csv", "labchart_mat", "edf", "generic_text"]
_TYPES = ["single_file", "nova_bundle"]


class StructureBuilderDialog(QDialog):
    """Dialog that produces a :class:`StudyDesign`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Study from Design")
        self.setMinimumWidth(520)
        self._build_ui()
        self._update_preview()

    # ── UI ──────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self._study_name = QLineEdit("Designed Study")
        form.addRow("Study name:", self._study_name)

        self._n_groups = QSpinBox()
        self._n_groups.setRange(0, 999)
        self._n_groups.setValue(1)
        form.addRow("Number of groups (0 = no groups):", self._n_groups)

        self._participants_per_group = QSpinBox()
        self._participants_per_group.setRange(0, 999)
        self._participants_per_group.setValue(4)
        form.addRow("Participants per group:", self._participants_per_group)

        self._subgroups_per_group = QSpinBox()
        self._subgroups_per_group.setRange(0, 999)
        self._subgroups_per_group.setValue(0)
        form.addRow("Subgroups per group (0 = none):", self._subgroups_per_group)

        self._participants_per_subgroup = QSpinBox()
        self._participants_per_subgroup.setRange(0, 999)
        self._participants_per_subgroup.setValue(2)
        form.addRow("Participants per subgroup:", self._participants_per_subgroup)

        self._ungrouped = QSpinBox()
        self._ungrouped.setRange(0, 999)
        self._ungrouped.setValue(0)
        form.addRow("Ungrouped participants (when groups = 0):", self._ungrouped)

        self._sessions = QLineEdit("pre,post")
        form.addRow("Session labels (comma-separated):", self._sessions)
        layout.addLayout(form)

        # Recording-type table
        layout.addWidget(QLabel("Recording types (one slot of each per session):"))
        self._rec_table = QTableWidget(0, 4)
        self._rec_table.setHorizontalHeaderLabels(
            ["Label", "Type", "Format", "Signal roles (comma-sep)"])
        self._rec_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self._rec_table)

        row_btns = QHBoxLayout()
        add_btn = QPushButton("Add recording type")
        add_btn.clicked.connect(lambda: self.add_recording_row())
        rm_btn = QPushButton("Remove selected")
        rm_btn.clicked.connect(self._remove_selected_row)
        row_btns.addWidget(add_btn)
        row_btns.addWidget(rm_btn)
        row_btns.addStretch(1)
        layout.addLayout(row_btns)

        # A sensible default row.
        self.add_recording_row("Recording 1", "single_file", "generic_text", "")

        self._preview = QLabel("")
        self._preview.setStyleSheet("color: #888;")
        layout.addWidget(self._preview)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        for spin in (self._n_groups, self._participants_per_group,
                     self._subgroups_per_group, self._participants_per_subgroup,
                     self._ungrouped):
            spin.valueChanged.connect(self._update_preview)
        self._sessions.textChanged.connect(self._update_preview)

    def add_recording_row(
        self, label: str = "", rec_type: str = "single_file",
        fmt: str = "generic_text", roles: str = "",
    ) -> int:
        row = self._rec_table.rowCount()
        self._rec_table.insertRow(row)
        if not label:
            label = f"Recording {row + 1}"
        self._rec_table.setItem(row, 0, QTableWidgetItem(label))
        type_combo = QComboBox()
        type_combo.addItems(_TYPES)
        type_combo.setCurrentText(rec_type if rec_type in _TYPES else _TYPES[0])
        self._rec_table.setCellWidget(row, 1, type_combo)
        fmt_combo = QComboBox()
        fmt_combo.setEditable(True)
        fmt_combo.addItems(_FORMATS)
        fmt_combo.setCurrentText(fmt or _FORMATS[-1])
        self._rec_table.setCellWidget(row, 2, fmt_combo)
        self._rec_table.setItem(row, 3, QTableWidgetItem(roles))
        self._update_preview()
        return row

    def _remove_selected_row(self) -> None:
        row = self._rec_table.currentRow()
        if row >= 0:
            self._rec_table.removeRow(row)
            self._update_preview()

    # ── design extraction ───────────────────────────────────────────

    def _session_labels(self) -> list[str]:
        return [s.strip() for s in self._sessions.text().split(",") if s.strip()]

    def _recording_specs(self) -> list[RecordingSpec]:
        specs: list[RecordingSpec] = []
        for row in range(self._rec_table.rowCount()):
            label_item = self._rec_table.item(row, 0)
            label = label_item.text().strip() if label_item else ""
            type_w = self._rec_table.cellWidget(row, 1)
            fmt_w = self._rec_table.cellWidget(row, 2)
            roles_item = self._rec_table.item(row, 3)
            rec_type = type_w.currentText() if type_w else "single_file"
            fmt = (fmt_w.currentText().strip() if fmt_w else "") or "generic_text"
            roles = [
                r.strip()
                for r in (roles_item.text().split(",") if roles_item else [])
                if r.strip()
            ]
            specs.append(RecordingSpec(
                label=label, rec_type=rec_type, fmt=fmt, signal_roles=roles))
        return specs

    def _group_specs(self) -> tuple[list[GroupSpec], int]:
        n_groups = self._n_groups.value()
        if n_groups <= 0:
            return [], self._ungrouped.value()
        subgroups = self._subgroups_per_group.value()
        groups: list[GroupSpec] = []
        for i in range(n_groups):
            label = f"group{i + 1}"
            if subgroups > 0:
                children = [
                    GroupSpec(label=f"{label}_sub{j + 1}",
                              n_participants=self._participants_per_subgroup.value())
                    for j in range(subgroups)
                ]
                groups.append(GroupSpec(label=label, children=children))
            else:
                groups.append(GroupSpec(
                    label=label,
                    n_participants=self._participants_per_group.value()))
        return groups, 0

    def get_design(self) -> StudyDesign:
        groups, ungrouped = self._group_specs()
        return StudyDesign(
            study_name=self._study_name.text().strip() or "Designed Study",
            groups=groups,
            ungrouped_participants=ungrouped,
            sessions=self._session_labels(),
            recordings=self._recording_specs(),
        )

    # ── preview / accept ────────────────────────────────────────────

    def _update_preview(self) -> None:
        if not hasattr(self, "_preview"):
            return  # called during _build_ui before the label exists
        try:
            study = build_study_skeleton(self.get_design())
        except ValueError as exc:
            self._preview.setText(f"⚠ {exc}")
            return
        n_groups = len(study.groups)
        n_participants = len(study.participants)
        n_slots = sum(
            len(s.recordings)
            for p in study.participants.values()
            for s in p.sessions.values()
        )
        self._preview.setText(
            f"→ {n_groups} group(s), {n_participants} participant(s), "
            f"{n_slots} empty recording slot(s)."
        )

    def _on_accept(self) -> None:
        try:
            build_study_skeleton(self.get_design())   # validate before closing
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Design", str(exc))
            return
        self.accept()
