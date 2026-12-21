"""High-contrast checkbox painting for the desktop dark theme.

Qt item-view checkboxes and regular QCheckBox widgets are painted through
different primitive elements.  Styling them only with QSS can make the checked
state look like a filled square on selected dark-theme rows, so Physiogazing draws
the indicator primitive itself and leaves the checked state stored in Qt.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleOption


_CHECKBOX_SIZE = 18
_CHECKED_FILL = QColor("#0d6efd")
_CHECKED_HOVER_FILL = QColor("#2d8cff")
_CHECKED_DISABLED_FILL = QColor("#596274")
_UNCHECKED_FILL = QColor("#242424")
_UNCHECKED_HOVER_FILL = QColor("#303842")
_UNCHECKED_DISABLED_FILL = QColor("#2f2f2f")
_PARTIAL_FILL = QColor("#ffbf66")
_BORDER = QColor("#aeb6c2")
_BORDER_HOVER = QColor("#d2e4ff")
_BORDER_CHECKED = QColor("#ffffff")
_BORDER_DISABLED = QColor("#666d78")
_MARK = QColor("#ffffff")
_MARK_DISABLED = QColor("#d7dde8")


class ReadableCheckBoxStyle(QProxyStyle):
    """Draw checkbox indicators with an explicit tick/dash mark.

    The style covers both regular QCheckBox widgets and item-view checkboxes
    used by QListWidget/QTreeWidget/QTableWidget delegates.
    """

    _CHECK_PRIMITIVES = {
        QStyle.PrimitiveElement.PE_IndicatorCheckBox,
        QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck,
    }

    def pixelMetric(
        self,
        metric: QStyle.PixelMetric,
        option: QStyleOption | None = None,
        widget=None,
    ) -> int:
        if metric in {
            QStyle.PixelMetric.PM_IndicatorWidth,
            QStyle.PixelMetric.PM_IndicatorHeight,
        }:
            return _CHECKBOX_SIZE
        return super().pixelMetric(metric, option, widget)

    def drawPrimitive(
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter,
        widget=None,
    ) -> None:
        if element in self._CHECK_PRIMITIVES:
            self._draw_checkbox_indicator(option, painter)
            return
        super().drawPrimitive(element, option, painter, widget)

    def _draw_checkbox_indicator(
        self,
        option: QStyleOption,
        painter: QPainter,
    ) -> None:
        state = option.state
        enabled = bool(state & QStyle.StateFlag.State_Enabled)
        checked = bool(state & QStyle.StateFlag.State_On)
        partial = bool(state & QStyle.StateFlag.State_NoChange)
        hover = bool(state & QStyle.StateFlag.State_MouseOver)
        sunken = bool(state & QStyle.StateFlag.State_Sunken)
        focus = bool(state & QStyle.StateFlag.State_HasFocus)

        fill = _UNCHECKED_FILL
        border = _BORDER
        mark = _MARK
        if checked:
            fill = _CHECKED_HOVER_FILL if hover else _CHECKED_FILL
            border = _BORDER_CHECKED
        elif partial:
            fill = _PARTIAL_FILL
            border = _BORDER_CHECKED
        elif hover:
            fill = _UNCHECKED_HOVER_FILL
            border = _BORDER_HOVER
        if not enabled:
            fill = (
                _CHECKED_DISABLED_FILL
                if (checked or partial)
                else _UNCHECKED_DISABLED_FILL
            )
            border = _BORDER_DISABLED
            mark = _MARK_DISABLED
        if sunken and enabled:
            fill = fill.darker(112)

        source = QRectF(option.rect)
        side = max(8.0, min(float(_CHECKBOX_SIZE), source.width(), source.height()))
        box = QRectF(0.0, 0.0, side, side)
        box.moveCenter(source.center())
        box = box.adjusted(1.0, 1.0, -1.0, -1.0)
        radius = max(3.0, side * 0.22)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(border, 1.7))
        painter.setBrush(fill)
        painter.drawRoundedRect(box, radius, radius)

        if checked:
            pen = QPen(mark, max(2.2, side * 0.17))
            pen.setCapStyle(QtPenCapStyle.RoundCap)
            pen.setJoinStyle(QtPenJoinStyle.RoundJoin)
            painter.setPen(pen)
            path = QPainterPath()
            path.moveTo(QPointF(box.left() + side * 0.25, box.top() + side * 0.54))
            path.lineTo(QPointF(box.left() + side * 0.43, box.top() + side * 0.72))
            path.lineTo(QPointF(box.left() + side * 0.77, box.top() + side * 0.31))
            painter.drawPath(path)
        elif partial:
            pen = QPen(mark, max(2.4, side * 0.18))
            pen.setCapStyle(QtPenCapStyle.RoundCap)
            painter.setPen(pen)
            y = box.center().y()
            painter.drawLine(
                QPointF(box.left() + side * 0.27, y),
                QPointF(box.right() - side * 0.27, y),
            )

        if focus and enabled:
            focus_pen = QPen(QColor("#8ec5ff"), 1.2)
            focus_pen.setStyle(QtPenStyle.DashLine)
            painter.setPen(focus_pen)
            painter.setBrush(QColor(0, 0, 0, 0))
            painter.drawRoundedRect(
                box.adjusted(-2.0, -2.0, 2.0, 2.0),
                radius,
                radius,
            )
        painter.restore()


def install_readable_checkbox_style(app: QApplication) -> ReadableCheckBoxStyle:
    """Install Physiogazing's checkbox style on ``app`` once and return it."""

    current = app.style()
    if isinstance(current, ReadableCheckBoxStyle):
        app._nova_readable_checkbox_style = current  # type: ignore[attr-defined]
        return current
    installed = getattr(app, "_nova_readable_checkbox_style", None)
    if isinstance(installed, ReadableCheckBoxStyle):
        return installed
    style = ReadableCheckBoxStyle(current)
    app.setStyle(style)
    app._nova_readable_checkbox_style = style  # type: ignore[attr-defined]
    return style


QtPenCapStyle = Qt.PenCapStyle
QtPenJoinStyle = Qt.PenJoinStyle
QtPenStyle = Qt.PenStyle
