"""
ManualEditPanel — edit counter / status display with stack visibility.

Shows edit count, undo depth, stack fill bar, and last edit description.
Undo/redo and clear/apply selection actions have moved to the main toolbar.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.constants import MAX_UNDO_STACK_SIZE
from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text


def _describe_edit(record: Any) -> str:
    """Return a human-readable one-line description of an edit record.

    Defensive against malformed records (non-dict, missing keys,
    non-list indices, numpy arrays, etc.).
    """
    if not isinstance(record, dict):
        return "Unknown edit"
    edit_type = str(record.get("edit_type", "unknown") or "unknown")
    signal = str(record.get("signal_name", "?") or "?")
    indices = record.get("indices")
    try:
        n_points = len(indices) if indices is not None else 0
    except TypeError:
        n_points = 0
    return f"{edit_type.replace('_', ' ').title()} on {signal}: {n_points} point(s)"


class ManualEditPanel(QWidget):
    """Side panel showing manual-edit status with stack visibility."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._edit_count = 0
        self._undo_depth = 0
        self._redo_depth = 0
        self._stack_max = MAX_UNDO_STACK_SIZE
        self._last_edit_record: Optional[Dict[str, Any]] = None
        self._history_callback = None
        self._history_entries: list[dict[str, Any]] = []
        self._build_ui()

    # ── UI construction ────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Status
        self._status_label = QLabel("Edits: 0")
        layout.addWidget(self._status_label)

        apply_tooltip(
            self._status_label,
            "Tracks how many manual edits have been applied to the active signal",
            "Use the toolbar buttons (point, range, lasso) to create edits. "
            "Undo/redo with Ctrl+Z / Ctrl+Y.",
        )

        # Stack fill bar
        self._stack_bar = QProgressBar()
        self._stack_bar.setRange(0, self._stack_max)
        self._stack_bar.setValue(0)
        self._stack_bar.setFormat("%v / %m")
        self._stack_bar.setTextVisible(True)
        self._stack_bar.setFixedHeight(16)
        layout.addWidget(self._stack_bar)
        apply_tooltip(
            self._stack_bar,
            "Undo stack usage",
            f"When the stack reaches {self._stack_max}, the oldest edits "
            "are automatically discarded.",
        )

        # Undo/redo depth
        self._depth_label = QLabel("Undo: 0 | Redo: 0")
        self._depth_label.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        layout.addWidget(self._depth_label)

        # Last edit description
        self._last_edit_label = QLabel("")
        self._last_edit_label.setStyleSheet(
            "color: #888888; font-size: 11px; font-style: italic;"
        )
        self._last_edit_label.setWordWrap(True)
        layout.addWidget(self._last_edit_label)

        # Inline history
        self._history_btn = QPushButton("Show History")
        self._history_btn.setCheckable(True)
        self._history_btn.setFixedHeight(24)
        fit_button_to_text(self._history_btn, text_options=("Hide History",))
        self._history_btn.toggled.connect(self._on_history_toggled)
        layout.addWidget(self._history_btn)
        apply_tooltip(
            self._history_btn,
            "Show edit history in this panel",
            "Expands an inline list of recent edits. Click a row to jump the "
            "plot back to that edit's signal and time.",
        )

        self._history_list = QListWidget()
        self._history_list.setMaximumHeight(92)
        self._history_list.setAlternatingRowColors(True)
        self._history_list.setUniformItemSizes(True)
        self._history_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        self._history_list.setVisible(False)
        self._history_list.itemClicked.connect(self._on_history_item_clicked)
        layout.addWidget(self._history_list)
        self.set_history_entries([])

        layout.addStretch()

    # ── public API ────────────────────────────────────────────────

    def set_edit_count(self, count: int) -> None:
        self._edit_count = count
        self._status_label.setText(f"Edits: {count}")

    def set_status_text(self, text: str) -> None:
        self._status_label.setText(text)

    def set_stack_state(
        self,
        undo_depth: int,
        redo_depth: int,
        last_edit: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update the stack visibility widgets."""
        self._undo_depth = undo_depth
        self._redo_depth = redo_depth
        self._last_edit_record = last_edit

        self._stack_bar.setValue(undo_depth)
        self._depth_label.setText(f"Undo: {undo_depth} | Redo: {redo_depth}")

        if last_edit is not None:
            self._last_edit_label.setText(_describe_edit(last_edit))
        else:
            self._last_edit_label.setText("")

    def set_history_callback(self, callback) -> None:
        """Set the callback invoked when an inline history row is clicked."""
        self._history_callback = callback

    def set_history_entries(self, entries: list[dict[str, Any]] | None) -> None:
        """Replace the inline history rows.

        Each entry is a dict with at least ``label`` and optional ``payload`` /
        ``tooltip`` values.  The payload is passed back to the history callback
        when a user clicks the row.
        """
        self._history_entries = list(entries or [])
        self._history_list.clear()

        if not self._history_entries:
            item = QListWidgetItem("No edits yet")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
            item.setForeground(Qt.GlobalColor.gray)
            self._history_list.addItem(item)
            return

        for entry in self._history_entries:
            label = str(entry.get("label", "") or "Edit")
            item = QListWidgetItem(label)
            tooltip = str(entry.get("tooltip", "") or "")
            if tooltip:
                item.setToolTip(tooltip)
            payload = entry.get("payload", {})
            item.setData(
                Qt.ItemDataRole.UserRole,
                dict(payload) if isinstance(payload, dict) else {},
            )
            self._history_list.addItem(item)

    # ── internals ────────────────────────────────────────────────

    def _on_show_history(self) -> None:
        self._history_btn.setChecked(not self._history_btn.isChecked())

    def _on_history_toggled(self, checked: bool) -> None:
        self._history_btn.setText("Hide History" if checked else "Show History")
        self._history_list.setVisible(bool(checked))

    def _on_history_item_clicked(self, item: QListWidgetItem) -> None:
        if self._history_callback is None:
            return
        payload = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(payload, dict) and payload:
            self._history_callback(payload)
