"""
SignalSelectionDialog — modal signal picker with Select All / Deselect All.
"""

from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.check_state_text import CHECK_LABEL_ROLE, sync_checkable_item_text
from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text
from nova_research.signal_identity import format_display_name
from nova_services.signal_selection import resolve_preselected_signal_ids


class SignalSelectionDialog(QDialog):
    """Modal dialog for choosing signals from a list."""

    def __init__(
        self,
        available: List[str],
        preselected: List[str] | None = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select Signals")
        self.setMinimumSize(350, 450)
        self._build_ui(available, preselected)
        self._connect_signals()

    def _build_ui(self, available: List[str], preselected: List[str] | None) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self._summary_label = QLabel("")
        self._summary_label.setStyleSheet("color: #c4c8cc; font-size: 11px;")
        layout.addWidget(self._summary_label)

        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)

        pre_set = resolve_preselected_signal_ids(available, preselected)
        for name in available:
            display = format_display_name(name)
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setData(CHECK_LABEL_ROLE, display)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            state = Qt.CheckState.Checked if name in pre_set else Qt.CheckState.Unchecked
            item.setCheckState(state)
            sync_checkable_item_text(item)
            if display != name:
                item.setToolTip(f"{display}\nSignal ID: {name}")
            else:
                item.setToolTip(name)
            self._list.addItem(item)

        self._update_summary()
        layout.addWidget(self._list, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self._btn_all = QPushButton("Select All")
        self._btn_none = QPushButton("Deselect All")
        fit_button_to_text(self._btn_all)
        fit_button_to_text(self._btn_none)
        btn_row.addWidget(self._btn_all)
        btn_row.addWidget(self._btn_none)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self._btn_box)

        apply_tooltip(self._list, "Check the signals you want to include in detection and export",
                      "Only checked signals will be processed. Click a signal to highlight it.")
        apply_tooltip(self._btn_all, "Select every signal in the list")
        apply_tooltip(self._btn_none, "Clear the selection so no signals are checked")

    def _connect_signals(self) -> None:
        self._list.itemChanged.connect(self._on_item_changed)
        self._btn_all.clicked.connect(self._select_all)
        self._btn_none.clicked.connect(self._deselect_all)
        self._btn_box.accepted.connect(self.accept)
        self._btn_box.rejected.connect(self.reject)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        sync_checkable_item_text(item, list_widget=self._list)
        self._update_summary()

    def _select_all(self) -> None:
        for i in range(self._list.count()):
            self._list.item(i).setCheckState(Qt.CheckState.Checked)
        self._update_summary()

    def _deselect_all(self) -> None:
        for i in range(self._list.count()):
            self._list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._update_summary()

    def _selected_count(self) -> int:
        return sum(
            1
            for i in range(self._list.count())
            if self._list.item(i).checkState() == Qt.CheckState.Checked
        )

    def _update_summary(self) -> None:
        total = self._list.count()
        selected = self._selected_count()
        if total <= 0:
            self._summary_label.setText("No signals available.")
        else:
            self._summary_label.setText(f"{selected} of {total} signal(s) selected.")

    # ── public API ──────────────────────────────────────────────────

    def get_selected(self) -> List[str]:
        """Return list of checked signal IDs (full ``source:name`` form)."""
        selected: List[str] = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(item.data(Qt.ItemDataRole.UserRole))
        return selected
