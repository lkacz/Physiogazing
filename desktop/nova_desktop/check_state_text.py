"""Small helpers for keeping checkable item text in sync with labels."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem


CHECK_LABEL_ROLE = Qt.ItemDataRole.UserRole + 1


def check_state_prefix(state: Qt.CheckState) -> str:
    """Return an ASCII state prefix that stays readable on every Qt style."""

    if state == Qt.CheckState.Checked:
        return "[x] "
    if state == Qt.CheckState.PartiallyChecked:
        return "[-] "
    return "[ ] "


def checkable_item_text(label: str, state: Qt.CheckState) -> str:
    """Return display text for a checkable item.

    The native Qt checkbox indicator already communicates the check state.
    Keeping the label plain avoids duplicated ticks such as ``[x]`` beside
    a checked checkbox.
    """

    _ = state
    return label


def sync_checkable_item_text(
    item: QListWidgetItem,
    *,
    list_widget: QListWidget | None = None,
) -> None:
    """Update a checkable list item so text and check state agree."""

    label = item.data(CHECK_LABEL_ROLE)
    if label is None:
        label = item.text()
    text = checkable_item_text(str(label), item.checkState())
    if item.text() == text:
        return
    if list_widget is None:
        item.setText(text)
        return
    blocked = list_widget.blockSignals(True)
    try:
        item.setText(text)
    finally:
        list_widget.blockSignals(blocked)
