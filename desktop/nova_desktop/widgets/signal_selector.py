"""
SignalSelectorWidget — check-list of available signals with filtering.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.check_state_text import CHECK_LABEL_ROLE, sync_checkable_item_text
from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text


class SignalSelectorWidget(QWidget):
    """Filterable checkbox list for signal selection."""

    signals_selected = Signal(list)
    signal_activated = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._all_signals: list[str] = []
        self._build_ui()
        self._connect_signals()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Filter signals...")
        self._filter_edit.setClearButtonEnabled(True)
        layout.addWidget(self._filter_edit)

        self._list = QListWidget()
        self._list.setAlternatingRowColors(True)
        self._list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        layout.addWidget(self._list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)

        self._btn_all = QPushButton("Select All")
        fit_button_to_text(self._btn_all)
        btn_row.addWidget(self._btn_all)

        self._btn_none = QPushButton("Deselect All")
        fit_button_to_text(self._btn_none)
        btn_row.addWidget(self._btn_none)

        layout.addLayout(btn_row)

        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        apply_tooltip(
            self._filter_edit,
            "Filter the signal list by typing part of a name or signal category.",
            "Substring match (case-insensitive). Typing 'ibi' shows every signal whose name "
            "or category contains 'ibi'; clearing the field restores the full list. Select-"
            "All / Deselect-All below act on the FILTERED view, so you can quickly toggle "
            "only signals that match a pattern.",
        )
        apply_tooltip(
            self._list,
            "All signals available in the current recording with checkboxes for inclusion.",
            "Checkbox state drives what's processed by detection, QC, segment stats, and "
            "export. Clicking a signal name (not the checkbox) makes it the ACTIVE signal "
            "in the main chart; checking/unchecking adjusts inclusion without changing "
            "which signal is plotted.",
        )
        apply_tooltip(
            self._btn_all,
            "Check every signal currently visible in the list (respects the Filter field).",
            "Applies to the FILTERED view only — if the Filter box is non-empty, hidden "
            "signals are left untouched. Clear the filter first if you want to select the "
            "entire list.",
        )
        apply_tooltip(
            self._btn_none,
            "Uncheck every signal currently visible in the list (respects the Filter field).",
            "Applies to the FILTERED view only. Useful for 'keep everything except this "
            "pattern': filter to the pattern, click Deselect All, then clear the filter.",
        )

    # ── signal wiring ───────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._filter_edit.textChanged.connect(self._apply_filter)
        self._btn_all.clicked.connect(self._select_all)
        self._btn_none.clicked.connect(self._deselect_all)
        self._list.itemChanged.connect(self._on_item_changed)
        self._list.currentItemChanged.connect(self._on_current_changed)

    # ── slots ───────────────────────────────────────────────────────

    def _apply_filter(self, text: str) -> None:
        needle = text.lower()
        for i in range(self._list.count()):
            item = self._list.item(i)
            haystack = str(item.data(Qt.ItemDataRole.UserRole) or item.text()).lower()
            item.setHidden(needle not in haystack)

    def _select_all(self) -> None:
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Checked)
                sync_checkable_item_text(item)
        self._list.blockSignals(False)
        self._emit_selection()

    def _deselect_all(self) -> None:
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            if not item.isHidden():
                item.setCheckState(Qt.CheckState.Unchecked)
                sync_checkable_item_text(item)
        self._list.blockSignals(False)
        self._emit_selection()

    def _on_item_changed(self, _item: QListWidgetItem) -> None:
        sync_checkable_item_text(_item, list_widget=self._list)
        self._emit_selection()

    def _on_current_changed(self, current: QListWidgetItem, _previous: QListWidgetItem) -> None:
        if current is not None:
            signal_name = current.data(Qt.ItemDataRole.UserRole) or current.text()
            self.signal_activated.emit(str(signal_name))

    def _emit_selection(self) -> None:
        selected = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(str(item.data(Qt.ItemDataRole.UserRole) or item.text()))
        self.signals_selected.emit(selected)

    # ── public API ──────────────────────────────────────────────────

    def set_signals(self, signal_names: list[str], checked: list[str] | None = None) -> None:
        """Populate the list with *signal_names*.

        Parameters
        ----------
        signal_names : list[str]
            Canonical signal names to display.
        checked : list[str] | None
            Subset to pre-check.  If ``None``, all are checked.
        """
        self._list.blockSignals(True)
        self._list.clear()
        self._all_signals = list(signal_names)
        checked_set = set(checked) if checked is not None else set(signal_names)
        for name in signal_names:
            item = QListWidgetItem()
            item.setToolTip(name)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setData(CHECK_LABEL_ROLE, name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            state = Qt.CheckState.Checked if name in checked_set else Qt.CheckState.Unchecked
            item.setCheckState(state)
            sync_checkable_item_text(item)
            self._list.addItem(item)
        self._list.blockSignals(False)
        self._emit_selection()

    def get_selected(self) -> list[str]:
        """Return list of currently checked signal names."""
        selected = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                selected.append(str(item.data(Qt.ItemDataRole.UserRole) or item.text()))
        return selected

    def clear(self) -> None:
        self._list.clear()
        self._all_signals.clear()
