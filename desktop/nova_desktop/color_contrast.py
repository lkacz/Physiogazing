"""Small colour helpers for foreground/background contrast in Qt widgets."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
)

_DARK_TEXT = QColor("#202124")
_LIGHT_TEXT = QColor("#ffffff")


def _as_qcolor(value: QColor | str) -> QColor:
    color = QColor(value)
    if not color.isValid():
        raise ValueError(f"Invalid Qt colour value: {value!r}")
    return color


def _linear_channel(channel: int) -> float:
    value = max(0.0, min(float(channel) / 255.0, 1.0))
    if value <= 0.03928:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(color: QColor | str) -> float:
    """Return WCAG relative luminance for a Qt colour."""
    qcolor = _as_qcolor(color)
    return (
        0.2126 * _linear_channel(qcolor.red())
        + 0.7152 * _linear_channel(qcolor.green())
        + 0.0722 * _linear_channel(qcolor.blue())
    )


def contrast_ratio(first: QColor | str, second: QColor | str) -> float:
    """Return WCAG contrast ratio between two colours."""
    a = relative_luminance(first)
    b = relative_luminance(second)
    lighter = max(a, b)
    darker = min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


def readable_foreground(
    background: QColor | str,
    *,
    dark: QColor | str = _DARK_TEXT,
    light: QColor | str = _LIGHT_TEXT,
) -> QColor:
    """Choose the higher-contrast foreground for a given background."""
    bg = _as_qcolor(background)
    dark_color = _as_qcolor(dark)
    light_color = _as_qcolor(light)
    if contrast_ratio(bg, dark_color) >= contrast_ratio(bg, light_color):
        return dark_color
    return light_color


def apply_table_item_background(
    item: QTableWidgetItem,
    background: QColor | str,
    *,
    foreground: QColor | str | None = None,
) -> None:
    """Set a table item background and a contrast-controlled foreground."""
    bg = _as_qcolor(background)
    fg = _as_qcolor(foreground) if foreground is not None else readable_foreground(bg)
    item.setBackground(QBrush(bg))
    item.setForeground(QBrush(fg))


def _brush_color(value: object) -> QColor | None:
    if isinstance(value, QBrush):
        color = value.color()
    elif isinstance(value, QColor):
        color = value
    else:
        return None
    if not color.isValid():
        return None
    if color.alpha() <= 0:
        return None
    return QColor(color)


class ContrastAwareItemDelegate(QStyledItemDelegate):
    """Paint item-view text with foregrounds that match explicit backgrounds.

    Qt's selected-item palette can override a ``QTableWidgetItem`` foreground.
    When a cell has a light warning background, that can become white text on
    yellow.  This delegate pins both normal and selected text to the readable
    foreground for the cell's actual background.
    """

    def initStyleOption(  # noqa: N802
        self,
        option: QStyleOptionViewItem,
        index,
    ) -> None:
        super().initStyleOption(option, index)
        bg = _brush_color(index.data(Qt.ItemDataRole.BackgroundRole))
        if bg is None:
            return
        fg = _brush_color(index.data(Qt.ItemDataRole.ForegroundRole))
        if fg is None:
            fg = readable_foreground(bg)
        option.state &= ~QStyle.StateFlag.State_Selected
        option.backgroundBrush = QBrush(bg)
        option.palette.setColor(QPalette.ColorRole.Text, fg)
        option.palette.setColor(QPalette.ColorRole.WindowText, fg)
        option.palette.setColor(QPalette.ColorRole.HighlightedText, fg)
        option.palette.setColor(QPalette.ColorRole.Highlight, bg)
        option.palette.setColor(QPalette.ColorRole.Base, bg)
        option.palette.setColor(QPalette.ColorRole.AlternateBase, bg)


def install_contrast_aware_item_delegate(
    view: QAbstractItemView,
) -> ContrastAwareItemDelegate:
    """Install and retain a contrast-aware delegate for an item view."""

    existing = getattr(view, "_nova_contrast_aware_delegate", None)
    if isinstance(existing, ContrastAwareItemDelegate):
        return existing
    delegate = ContrastAwareItemDelegate(view)
    view.setItemDelegate(delegate)
    view._nova_contrast_aware_delegate = delegate  # type: ignore[attr-defined]
    return delegate


def install_contrast_aware_table_delegate(
    table: QTableWidget,
) -> ContrastAwareItemDelegate:
    """Install and retain a contrast-aware delegate for a table widget."""

    return install_contrast_aware_item_delegate(table)


def install_contrast_aware_tree_delegate(
    tree: QTreeWidget,
) -> ContrastAwareItemDelegate:
    """Install and retain a contrast-aware delegate for a tree widget."""

    return install_contrast_aware_item_delegate(tree)


def apply_tree_item_background(
    item: QTreeWidgetItem,
    column: int,
    background: QColor | str,
    *,
    foreground: QColor | str | None = None,
) -> None:
    """Set a tree item cell background and a contrast-controlled foreground."""
    bg = _as_qcolor(background)
    fg = _as_qcolor(foreground) if foreground is not None else readable_foreground(bg)
    item.setBackground(column, QBrush(bg))
    item.setForeground(column, QBrush(fg))
