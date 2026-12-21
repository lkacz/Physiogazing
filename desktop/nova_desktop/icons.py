"""
Programmatic icons for the NOVA toolbar.

All icons are drawn with QPainter so the application has zero external
image-file dependencies.  Designed for a dark-themed UI with a modern,
clean aesthetic.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QApplication


_BASE_SIZE = 20  # logical px – toolbar icon base size

_ACCENT = "#4a9eff"
_FG = "#d0d0d0"


def _icon_size() -> int:
    """Return DPI-scaled icon size."""
    app = QApplication.instance()
    if app is not None:
        ratio = app.devicePixelRatio()
        if ratio > 1.0:
            return int(_BASE_SIZE * ratio)
    return _BASE_SIZE


def _new_pixmap() -> tuple[QPixmap, QPainter]:
    size = _icon_size()
    pm = QPixmap(size, size)
    pm.setDevicePixelRatio(QApplication.instance().devicePixelRatio() if QApplication.instance() else 1.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    # Scale the painter so all drawing code uses logical _BASE_SIZE coordinates
    scale = size / _BASE_SIZE
    p.scale(scale, scale)
    return pm, p


def _pen(color: str = _FG, width: float = 1.6) -> QPen:
    return QPen(QColor(color), width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)


# ── Point mode icon: crosshair with circle ────────────────────

def icon_point() -> QIcon:
    pm, p = _new_pixmap()
    cx, cy = _BASE_SIZE / 2, _BASE_SIZE / 2
    r = 5.5

    pen = _pen(width=1.4)
    p.setPen(pen)

    # Circle
    p.drawEllipse(QPointF(cx, cy), r, r)

    # Crosshair extending beyond circle
    gap = 1.5
    ext = 3.0
    p.drawLine(QPointF(cx, cy - r - gap), QPointF(cx, cy - r - ext))
    p.drawLine(QPointF(cx, cy + r + gap), QPointF(cx, cy + r + ext))
    p.drawLine(QPointF(cx - r - gap, cy), QPointF(cx - r - ext, cy))
    p.drawLine(QPointF(cx + r + gap, cy), QPointF(cx + r + ext, cy))

    # Inner crosshair
    inner = 2.0
    p.drawLine(QPointF(cx, cy - inner), QPointF(cx, cy + inner))
    p.drawLine(QPointF(cx - inner, cy), QPointF(cx + inner, cy))

    p.end()
    return QIcon(pm)


# ── Range mode icon: horizontal selection with handles ─────────

def icon_range() -> QIcon:
    pm, p = _new_pixmap()

    left, right = 4.0, _BASE_SIZE - 4.0
    mid = _BASE_SIZE / 2
    h = 5.0  # half-height of bracket

    # Shaded selection region
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(_ACCENT + "30"))  # semi-transparent accent
    p.drawRect(QRectF(left + 1, mid - h + 1, right - left - 2, 2 * h - 2))

    pen = _pen(width=1.5)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    # Left bracket
    p.drawLine(QPointF(left + 2.5, mid - h), QPointF(left, mid - h))
    p.drawLine(QPointF(left, mid - h), QPointF(left, mid + h))
    p.drawLine(QPointF(left, mid + h), QPointF(left + 2.5, mid + h))

    # Right bracket
    p.drawLine(QPointF(right - 2.5, mid - h), QPointF(right, mid - h))
    p.drawLine(QPointF(right, mid - h), QPointF(right, mid + h))
    p.drawLine(QPointF(right, mid + h), QPointF(right - 2.5, mid + h))

    # Connecting bar
    p.setPen(_pen(_ACCENT, 1.2))
    p.drawLine(QPointF(left, mid), QPointF(right, mid))

    p.end()
    return QIcon(pm)


# ── Lasso mode icon: free-form selection path ─────────────────

def icon_lasso() -> QIcon:
    pm, p = _new_pixmap()

    # Draw a smooth lasso path
    path = QPainterPath()
    path.moveTo(6, 15)
    path.cubicTo(3, 10, 3, 5, 8, 4)
    path.cubicTo(13, 3, 16, 6, 16, 10)
    path.cubicTo(16, 14, 12, 16, 9, 15)

    pen = _pen(width=1.5)
    pen.setStyle(Qt.PenStyle.DashLine)
    pen.setDashPattern([3, 2])
    p.setPen(pen)
    p.drawPath(path)

    # Small cursor dot at the open end
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(_ACCENT))
    p.drawEllipse(QPointF(6, 15), 1.8, 1.8)

    p.end()
    return QIcon(pm)


# —— Peak edit icon: waveform with editable peak marker ————————————

def icon_peak_edit() -> QIcon:
    pm, p = _new_pixmap()

    path = QPainterPath()
    path.moveTo(3, 12)
    path.lineTo(6, 12)
    path.lineTo(8, 9)
    path.lineTo(10, 4)
    path.lineTo(12, 9)
    path.lineTo(14, 12)
    path.lineTo(17, 12)

    p.setPen(_pen(width=1.6))
    p.drawPath(path)

    p.setPen(_pen(_ACCENT, 1.2))
    p.setBrush(QColor(_ACCENT))
    p.drawEllipse(QPointF(10, 4), 1.8, 1.8)

    p.setPen(_pen(_ACCENT, 1.2))
    p.drawLine(QPointF(15, 5), QPointF(15, 10))
    p.drawLine(QPointF(12.5, 7.5), QPointF(17.5, 7.5))

    p.end()
    return QIcon(pm)


# ── Undo icon: curved arrow pointing left ─────────────────────

def icon_undo() -> QIcon:
    pm, p = _new_pixmap()
    pen = _pen(width=1.6)
    p.setPen(pen)

    # Curved arc
    path = QPainterPath()
    path.moveTo(7, 7)
    path.cubicTo(11, 4, 16, 6, 16, 10)
    path.cubicTo(16, 14, 12, 16, 8, 15)
    p.drawPath(path)

    # Filled arrowhead at the start (pointing left-up)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(_FG))
    arrow = QPainterPath()
    arrow.moveTo(7, 7)
    arrow.lineTo(5, 4)
    arrow.lineTo(4, 9)
    arrow.closeSubpath()
    p.drawPath(arrow)

    p.end()
    return QIcon(pm)


# ── Redo icon: curved arrow pointing right ────────────────────

def icon_redo() -> QIcon:
    pm, p = _new_pixmap()
    pen = _pen(width=1.6)
    p.setPen(pen)

    # Curved arc (mirrored)
    path = QPainterPath()
    path.moveTo(13, 7)
    path.cubicTo(9, 4, 4, 6, 4, 10)
    path.cubicTo(4, 14, 8, 16, 12, 15)
    p.drawPath(path)

    # Filled arrowhead at the start (pointing right-up)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(_FG))
    arrow = QPainterPath()
    arrow.moveTo(13, 7)
    arrow.lineTo(15, 4)
    arrow.lineTo(16, 9)
    arrow.closeSubpath()
    p.drawPath(arrow)

    p.end()
    return QIcon(pm)


# ── Clear selection icon: circle with X ───────────────────────

def icon_clear_selection() -> QIcon:
    pm, p = _new_pixmap()
    cx, cy = _BASE_SIZE / 2, _BASE_SIZE / 2

    # Subtle circle backdrop
    p.setPen(_pen("#888", 1.2))
    p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)

    # X inside the circle
    p.setPen(_pen(_FG, 1.8))
    d = 3.5
    p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
    p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))

    p.end()
    return QIcon(pm)


# ── Apply selection icon: rounded checkmark ──────────────────

def icon_apply_selection() -> QIcon:
    pm, p = _new_pixmap()
    cx, cy = _BASE_SIZE / 2, _BASE_SIZE / 2

    # Subtle circle backdrop
    p.setPen(_pen(_ACCENT, 1.2))
    p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)

    # Checkmark
    p.setPen(_pen(_ACCENT, 2.0))
    p.drawLine(QPointF(6.5, 10), QPointF(9, 13.5))
    p.drawLine(QPointF(9, 13.5), QPointF(14, 6.5))

    p.end()
    return QIcon(pm)
