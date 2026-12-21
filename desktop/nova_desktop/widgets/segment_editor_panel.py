"""
SegmentEditorPanel — interactive editor for per-session segment definitions.

Displays a scrollable list of segment cards. Each card shows the segment
name, start/stop times, optional bins, and action buttons (edit, delete).
A toolbar at the top provides Add / Clear All / Import JSON actions.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_research.segmenting.contracts import (
    MIN_SEGMENT_DURATION_SEC,
    SEGMENT_DURATION_EPS_SEC,
)
from nova_research.segmenting.parsing import offset_time_seconds, parse_time_value

# Colour cycle matching segment_coverage_panel
_SEGMENT_COLOURS = [
    QColor("#4a9eff"),
    QColor("#4caf50"),
    QColor("#ff9800"),
    QColor("#ab47bc"),
    QColor("#26a69a"),
    QColor("#ef5350"),
    QColor("#5c6bc0"),
    QColor("#8d6e63"),
]

_MAX_SEGMENT_OVERLAP_WARNINGS = 4
_SEGMENT_RANGE_WARNING_TOLERANCE_SEC = 0.05


def _format_time(seconds: float, *, precise: bool = False) -> str:
    """Format seconds as HH:MM:SS, appending digits only when fractional."""
    return _format_time_input(seconds, precise=precise).rstrip("0").rstrip(".")


def _format_time_input(seconds: float, *, precise: bool = False) -> str:
    """Keep at least milliseconds, retaining extra digits for editable boundaries."""
    if not math.isfinite(seconds):
        return "\u2014"
    whole, _, digits = _format_seconds(abs(seconds), precise=precise).partition(".")
    h, rem = divmod(int(whole), 3600)
    m, s = divmod(rem, 60)
    prefix = "-" if seconds < 0 else ""
    return f"{prefix}{h:02d}:{m:02d}:{s:02d}.{digits.ljust(3, '0')}"


def _format_duration(seconds: float) -> str:
    """Use compact units only when the displayed duration stays exact."""
    if not math.isfinite(seconds) or seconds <= 0:
        return "\u2014"
    if seconds >= 3600 and seconds % 360 == 0:
        h = seconds / 3600
        return f"{h:.1f} h"
    if seconds >= 60 and seconds % 6 == 0:
        m = seconds / 60
        return f"{m:.1f} min"
    if seconds == int(seconds):
        return f"{seconds:.1f}s"
    return f"{_format_seconds(seconds, precise=True)}s"


def _adjacent_duplicate_bounds(
    segment: Dict[str, Any],
    total_duration: float,
) -> tuple[float, float, bool]:
    """Return non-identical duplicate bounds adjacent to *segment*.

    Prefer placing the copy immediately after the source. If that would exceed
    a known recording duration and there is room immediately before the source,
    place it before instead. The copied segment keeps the original duration;
    duration is never silently clamped.

    The third element reports whether the placement fits inside the recording.
    A copy that fits neither after nor before the source is still returned (the
    duration is deliberately preserved), but the caller has to surface it
    rather than inserting an out-of-range segment silently.
    """
    try:
        start = float(segment.get("start_sec", 0.0) or 0.0)
        stop = float(segment.get("stop_sec", start) or start)
    except (TypeError, ValueError):
        return 0.0, 0.0, True

    if not math.isfinite(start) or not math.isfinite(stop) or stop <= start:
        return start, stop, True

    duration = offset_time_seconds(stop, -start)
    after_start = stop
    after_stop = offset_time_seconds(stop, duration)
    known_total = (
        math.isfinite(float(total_duration or 0.0))
        and float(total_duration or 0.0) > 0.0
    )
    if not known_total or after_stop <= float(total_duration) + 1e-9:
        return after_start, after_stop, True

    before_start = offset_time_seconds(start, -duration)
    if before_start >= -1e-9:
        return max(0.0, before_start), start, True

    return after_start, after_stop, False


def _segment_overlap_warnings(
    segments: List[Dict[str, Any]],
    *,
    limit: int = _MAX_SEGMENT_OVERLAP_WARNINGS,
) -> List[str]:
    """Return concise non-blocking warnings for overlapping segments."""
    warnings: List[str] = []
    ranges: List[tuple[int, str, float, float, bool]] = []

    def _bin_parent_name(name: str) -> str | None:
        match = re.match(r"^(.+)_bin[^_]+_part_?\d+$", name)
        return match.group(1) if match else None

    def _is_parent_generated_bin_overlap(
        index_a: int,
        index_b: int,
    ) -> bool:
        return (
            verified_parent_index_by_child_index.get(index_b) == index_a
            or verified_parent_index_by_child_index.get(index_a) == index_b
        )

    def _has_generated_bin_identity(
        seg: Dict[str, Any],
        name: str,
        start: float,
        stop: float,
    ) -> bool:
        if str(seg.get("source", "") or "").strip().lower() != "batch":
            return False
        from nova_research.segmenting.contracts import _compute_segment_id
        expected_id = _compute_segment_id(name, start, stop)
        actual_id = str(
            seg.get("id", "") or seg.get("segment_id", "") or ""
        )
        return actual_id == expected_id

    for idx, seg in enumerate(segments):
        try:
            name = str(seg.get("name", "") or f"segment #{idx + 1}")
            start = float(seg["start_sec"])
            stop = float(seg["stop_sec"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
            continue
        ranges.append((
            idx,
            name,
            start,
            stop,
            _has_generated_bin_identity(seg, name, start, stop),
        ))

    verified_parent_index_by_child_index: Dict[int, int] = {}
    for child_idx, child_name, child_start, child_stop, generated in ranges:
        if not generated:
            continue
        parent_name = _bin_parent_name(child_name)
        if parent_name is None:
            continue
        candidates = [
            parent_idx
            for parent_idx, name, start, stop, _generated in ranges
            if parent_idx != child_idx
            and name == parent_name
            and start <= child_start
            and child_stop <= stop
        ]
        if len(candidates) == 1:
            verified_parent_index_by_child_index[child_idx] = candidates[0]

    ranges.sort(key=lambda row: (row[2], row[3], row[0]))
    capped = max(int(limit), 0)
    hidden = 0
    for i, (idx_a, name_a, start_a, stop_a, _generated_a) in enumerate(ranges):
        for idx_b, name_b, start_b, stop_b, _generated_b in ranges[i + 1:]:
            if start_b >= stop_a:
                break
            overlap_dur = min(stop_a, stop_b) - max(start_a, start_b)
            if overlap_dur <= 0:
                continue
            if _is_parent_generated_bin_overlap(
                idx_a,
                idx_b,
            ):
                continue
            if len(warnings) < capped:
                warnings.append(
                    f"{name_a} overlaps {name_b} by "
                    f"{_format_duration(overlap_dur)}"
                )
            else:
                hidden += 1
    if hidden:
        warnings.append(f"{hidden} additional overlap(s)")
    return warnings


# ── Shared field styling ───────────────────────────────────────────

_FIELD_LABEL_STYLE = "color: #999; font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px;"
_INPUT_STYLE = (
    "background: #252525; color: #e0e0e0; border: 1px solid #444; "
    "border-radius: 3px; padding: 4px 6px; font-size: 12px; font-family: Consolas, monospace;"
)
_INPUT_FOCUS_STYLE = (
    "QLineEdit:focus { border: 1px solid #4a9eff; }"
)


# ── Programmatic icons (no external image files) ──────────────

_ICON_SIZE = 16


def _seg_icon_pixmap(draw_fn) -> QPixmap:
    """Create a 16x16 DPI-aware transparent pixmap and run *draw_fn* on it."""
    app = QApplication.instance()
    ratio = app.devicePixelRatio() if app else 1.0
    real = int(_ICON_SIZE * ratio)
    pm = QPixmap(real, real)
    pm.setDevicePixelRatio(ratio)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    scale = real / _ICON_SIZE
    p.scale(scale, scale)
    draw_fn(p)
    p.end()
    return pm


def _pen_icon(color: str = "#ccc", width: float = 1.4) -> QPen:
    return QPen(
        QColor(color), width,
        Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin,
    )


def _icon_add() -> QIcon:
    """Plus sign inside a rounded rectangle."""
    def draw(p: QPainter) -> None:
        c = _ICON_SIZE / 2
        # Subtle rounded rect backdrop
        p.setPen(_pen_icon("#666", 1.0))
        p.drawRoundedRect(QRectF(2, 2, 12, 12), 2.5, 2.5)
        # Plus
        p.setPen(_pen_icon("#ccc", 1.6))
        r = 3.5
        p.drawLine(QPointF(c, c - r), QPointF(c, c + r))
        p.drawLine(QPointF(c - r, c), QPointF(c + r, c))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_import() -> QIcon:
    """Down-arrow into tray."""
    def draw(p: QPainter) -> None:
        c = _ICON_SIZE / 2
        p.setPen(_pen_icon("#ccc", 1.4))
        # Arrow shaft
        p.drawLine(QPointF(c, 2.5), QPointF(c, 9))
        # Filled arrowhead
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ccc"))
        arrow = QPainterPath()
        arrow.moveTo(c, 11)
        arrow.lineTo(c - 3, 7.5)
        arrow.lineTo(c + 3, 7.5)
        arrow.closeSubpath()
        p.drawPath(arrow)
        # Tray with rounded corners
        p.setPen(_pen_icon("#ccc", 1.3))
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(3, 10)
        path.lineTo(3, 12.5)
        path.quadTo(3, 13.5, 4, 13.5)
        path.lineTo(12, 13.5)
        path.quadTo(13, 13.5, 13, 12.5)
        path.lineTo(13, 10)
        p.drawPath(path)
    return QIcon(_seg_icon_pixmap(draw))


def _icon_full_recording() -> QIcon:
    """Horizontal extent marker for explicit full-recording analysis."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#ccc", 1.3))
        y = _ICON_SIZE / 2
        p.drawLine(QPointF(3.0, y), QPointF(13.0, y))
        p.drawLine(QPointF(3.0, 4.0), QPointF(3.0, 12.0))
        p.drawLine(QPointF(13.0, 4.0), QPointF(13.0, 12.0))
        p.setPen(_pen_icon("#4a9eff", 1.2))
        p.drawLine(QPointF(5.0, 5.5), QPointF(5.0, 10.5))
        p.drawLine(QPointF(11.0, 5.5), QPointF(11.0, 10.5))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_mark_segment() -> QIcon:
    """Range marker used to create a segment from the graph."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#4a9eff", 1.3))
        p.drawLine(QPointF(3.0, 4.0), QPointF(3.0, 12.0))
        p.drawLine(QPointF(13.0, 4.0), QPointF(13.0, 12.0))
        p.drawLine(QPointF(3.0, 8.0), QPointF(13.0, 8.0))
        p.setPen(_pen_icon("#ccc", 1.0))
        p.drawLine(QPointF(5.0, 5.5), QPointF(11.0, 5.5))
        p.drawLine(QPointF(5.0, 10.5), QPointF(11.0, 10.5))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_mark_exclusion() -> QIcon:
    """Range marker used to create an exclusion from the graph."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#ef5350", 1.3))
        p.drawLine(QPointF(3.0, 4.0), QPointF(3.0, 12.0))
        p.drawLine(QPointF(13.0, 4.0), QPointF(13.0, 12.0))
        p.drawLine(QPointF(3.0, 8.0), QPointF(13.0, 8.0))
        p.drawLine(QPointF(4.5, 11.0), QPointF(11.5, 5.0))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_clear() -> QIcon:
    """Trash can with rounded body."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#ccc", 1.2))
        # Lid line
        p.drawLine(QPointF(3.5, 4.5), QPointF(12.5, 4.5))
        # Handle
        p.drawLine(QPointF(6.5, 4.5), QPointF(6.5, 3))
        p.drawLine(QPointF(6.5, 3), QPointF(9.5, 3))
        p.drawLine(QPointF(9.5, 3), QPointF(9.5, 4.5))
        # Body with taper
        body = QPainterPath()
        body.moveTo(4.5, 4.5)
        body.lineTo(5, 12.5)
        body.quadTo(5, 13.5, 6, 13.5)
        body.lineTo(10, 13.5)
        body.quadTo(11, 13.5, 11, 12.5)
        body.lineTo(11.5, 4.5)
        p.drawPath(body)
        # Inner lines
        p.setPen(_pen_icon("#999", 1.0))
        p.drawLine(QPointF(7, 6.5), QPointF(7, 11.5))
        p.drawLine(QPointF(9, 6.5), QPointF(9, 11.5))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_edit() -> QIcon:
    """Pencil with filled body."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#ccc", 1.2))
        # Pencil body
        body = QPainterPath()
        body.moveTo(3.5, 13)
        body.lineTo(4.5, 11.5)
        body.lineTo(11.5, 4.5)
        body.lineTo(13, 6)
        body.lineTo(6, 13)
        body.closeSubpath()
        p.setBrush(QColor("#444"))
        p.drawPath(body)
        # Pencil tip
        p.setBrush(QColor("#ccc"))
        tip = QPainterPath()
        tip.moveTo(3, 14)
        tip.lineTo(3.5, 13)
        tip.lineTo(4.5, 11.5)
        tip.lineTo(3, 14)
        tip.closeSubpath()
        p.drawPath(tip)
        # Eraser line
        p.drawLine(QPointF(11.5, 4.5), QPointF(13, 6))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_duplicate() -> QIcon:
    """Two overlapping rounded rectangles."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#999", 1.1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        # Back rect
        p.drawRoundedRect(QRectF(5, 1.5, 8.5, 8.5), 1.5, 1.5)
        # Front rect
        p.setPen(_pen_icon("#ccc", 1.2))
        p.setBrush(QColor("#2a2a2a"))
        p.drawRoundedRect(QRectF(2.5, 5, 8.5, 8.5), 1.5, 1.5)
    return QIcon(_seg_icon_pixmap(draw))


def _icon_delete() -> QIcon:
    """X mark in a circle."""
    def draw(p: QPainter) -> None:
        c = _ICON_SIZE / 2
        # Circle
        p.setPen(_pen_icon("#777", 1.0))
        p.drawEllipse(QPointF(c, c), 5.5, 5.5)
        # X
        p.setPen(_pen_icon("#ccc", 1.5))
        d = 3.0
        p.drawLine(QPointF(c - d, c - d), QPointF(c + d, c + d))
        p.drawLine(QPointF(c + d, c - d), QPointF(c - d, c + d))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_exclude() -> QIcon:
    """Time-range exclusion marker."""
    def draw(p: QPainter) -> None:
        p.setPen(_pen_icon("#999", 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(2.5, 4.0, 11.0, 8.0), 1.5, 1.5)
        p.setPen(_pen_icon("#ef5350", 1.5))
        p.drawLine(QPointF(4.0, 11.5), QPointF(12.0, 4.5))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_remove_bin() -> QIcon:
    """Minus sign in a circle."""
    def draw(p: QPainter) -> None:
        c = _ICON_SIZE / 2
        p.setPen(_pen_icon("#777", 1.0))
        p.drawEllipse(QPointF(c, c), 5.0, 5.0)
        p.setPen(_pen_icon("#ccc", 1.5))
        p.drawLine(QPointF(c - 3, c), QPointF(c + 3, c))
    return QIcon(_seg_icon_pixmap(draw))


def _icon_add_bin() -> QIcon:
    """Plus sign in a circle."""
    def draw(p: QPainter) -> None:
        c = _ICON_SIZE / 2
        r = 2.5
        p.setPen(_pen_icon("#666", 1.0))
        p.drawEllipse(QPointF(c, c), 5.0, 5.0)
        p.setPen(_pen_icon("#888", 1.3))
        p.drawLine(QPointF(c, c - r), QPointF(c, c + r))
        p.drawLine(QPointF(c - r, c), QPointF(c + r, c))
    return QIcon(_seg_icon_pixmap(draw))


# ── Shared button styling ─────────────────────────────────────

_TOOL_BTN_STYLE = (
    "QToolButton { color: #ccc; border: none; padding: 2px; border-radius: 3px; } "
    "QToolButton:hover { background: #3a3a3a; color: #fff; }"
)

_TOOLBAR_BTN_STYLE = (
    "QToolButton { color: #ccc; background: transparent; "
    "border: 1px solid #444; border-radius: 3px; "
    "padding: 3px 6px; } "
    "QToolButton:hover { background: #3a3a3a; border-color: #666; color: #fff; }"
)

_SEGMENT_VALIDATION_DEBOUNCE_MS = 150


# ── Time edit widget ───────────────────────────────────────────────


def _format_seconds(seconds: float, *, precise: bool = False) -> str:
    """Format as plain seconds, dropping unnecessary trailing decimals."""
    if not math.isfinite(seconds):
        return "\u2014"
    if seconds == int(seconds):
        return str(int(seconds))
    if precise:
        return format(Decimal(str(seconds)), "f")
    return f"{seconds:.3f}".rstrip("0").rstrip(".")


def _parse_time_edit_value(text: str) -> float:
    """Parse forgiving UI time input into seconds.

    The file/import parser deliberately rejects HH:MM:SS values where minutes
    or seconds exceed 59. For hand-entered UI fields, overflow is useful:
    ``00:70:00`` should normalize to ``01:10:00.000`` instead of failing.
    """
    try:
        return parse_time_value(text)
    except ValueError:
        pass

    parts = text.strip().split(":")
    if len(parts) != 3 or any(part.strip() == "" for part in parts):
        raise ValueError(f"Cannot parse time value: {text!r}")
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError as exc:
        raise ValueError(f"Cannot parse time value: {text!r}") from exc
    if hours < 0 or minutes < 0 or seconds < 0:
        raise ValueError(f"Time value must be non-negative: {text!r}")
    if not math.isfinite(seconds):
        raise ValueError(f"Time value must be finite: {text!r}")
    return offset_time_seconds(hours * 3600 + minutes * 60, seconds)


class _TimeEdit(QWidget):
    """Text-based time input that accepts both seconds and HH:MM:SS.mmm.

    Internally stores and emits float seconds.  A toggle lets the user
    choose between ``sec`` (plain seconds) and ``hms`` (HH:MM:SS.mmm)
    display format.  Either format is always *accepted* as input
    regardless of the toggle state.
    """

    valueChanged = Signal(float)
    inputChanged = Signal()

    # Class-level default so all new widgets share the last choice
    _default_hms: bool = True

    def __init__(
        self, value: float = 0.0, parent: Optional[QWidget] = None, *, label: str = "Time",
    ) -> None:
        super().__init__(parent)
        self._seconds: float = value
        self._hms: bool = _TimeEdit._default_hms
        self._syncing = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self._line = QLineEdit()
        self._line.setAccessibleName(label)
        self._line.setPlaceholderText("HH:MM:SS.mmm" if self._hms else "seconds")
        self._line.setStyleSheet(_INPUT_STYLE + _INPUT_FOCUS_STYLE)
        self._line.setText(self._display(value))
        self._line.textChanged.connect(self.inputChanged)
        self._line.editingFinished.connect(self._on_editing_finished)
        layout.addWidget(self._line)

        self._toggle = QToolButton()
        self._toggle.setAccessibleName(f"{label} display format")
        self._toggle.setCheckable(True)
        self._toggle.setChecked(self._hms)
        self._update_toggle_label()
        self._toggle.setStyleSheet(
            "QToolButton { color: #888; font-size: 9px; font-family: Consolas, monospace; "
            "border: 1px solid #444; border-radius: 3px; padding: 2px 4px; "
            "min-width: 28px; } "
            "QToolButton:hover { color: #ccc; border-color: #666; } "
            "QToolButton:checked { color: #4a9eff; border-color: #4a9eff; }"
        )
        self._toggle.setToolTip("Toggle display: seconds / HH:MM:SS.mmm")
        self._toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle.toggled.connect(self._on_toggle)
        layout.addWidget(self._toggle)

    def _display(self, seconds: float) -> str:
        formatter = _format_time_input if self._hms else _format_seconds
        return formatter(seconds, precise=True)

    def _update_toggle_label(self) -> None:
        self._toggle.setText("hms" if self._hms else "sec")

    def _on_toggle(self, checked: bool) -> None:
        value = self.input_value()
        self._hms = checked
        _TimeEdit._default_hms = checked
        self._update_toggle_label()
        if value is not None:
            old = self._seconds
            self.setValue(value)
            if old != value:
                self.valueChanged.emit(value)
        if self._hms:
            self._line.setPlaceholderText("HH:MM:SS.mmm")
        else:
            self._line.setPlaceholderText("seconds")

    def value(self) -> float:
        return self._seconds

    def input_value(self) -> float | None:
        """Read the visible field without substituting its last accepted time."""
        text = self._line.text().strip()
        try:
            seconds = self._seconds if text == self._display(self._seconds) else _parse_time_edit_value(text)
        except (TypeError, ValueError, OverflowError):
            return None
        return seconds if math.isfinite(seconds) and seconds >= 0 else None

    def setValue(self, seconds: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        self._seconds = seconds
        self._line.setText(self._display(seconds))
        self._syncing = False

    def _on_editing_finished(self) -> None:
        if self._syncing:
            return
        text = self._line.text().strip()
        if text == self._display(self._seconds):
            return
        new_val = self.input_value()
        if new_val is None:
            return

        # Auto-detect format from what the user typed and match the toggle
        user_typed_hms = ":" in text
        if user_typed_hms != self._hms:
            self._hms = user_typed_hms
            self._toggle.blockSignals(True)
            self._toggle.setChecked(self._hms)
            self._toggle.blockSignals(False)
            self._update_toggle_label()

        self._syncing = True
        old = self._seconds
        self._seconds = new_val
        self._line.setText(self._display(new_val))
        self._syncing = False
        if new_val != old:
            self.valueChanged.emit(new_val)

    def setToolTip(self, tip: str) -> None:  # noqa: N802
        self._line.setToolTip(tip)

    def setFocus(self) -> None:  # noqa: N802
        self._line.setFocus()
        self._line.selectAll()


# ── Bin list editor ────────────────────────────────────────────────


class _BinListEditor(QWidget):
    """Dynamic list of individual bin-duration fields with add/remove buttons."""

    binsChanged = Signal()

    def __init__(self, bins: Optional[List[float]] = None, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._rows: List[Dict[str, Any]] = []  # each: {"widget": QWidget, "edit": _TimeEdit}

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(0, 0, 0, 0)
        self._root.setSpacing(3)

        # Container for bin rows
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(3)
        self._root.addLayout(self._rows_layout)

        # Add button
        self._btn_add = QToolButton()
        self._btn_add.setIcon(_icon_add_bin())
        self._btn_add.setToolTip("Add a bin duration")
        self._btn_add.setStyleSheet(
            "QToolButton { color: #888; background: transparent; "
            "border: 1px dashed #444; border-radius: 3px; "
            "padding: 3px 8px; font-size: 10px; } "
            "QToolButton:hover { background: #333; border-color: #666; }"
        )
        self._btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_add.clicked.connect(lambda: self._add_row(60.0))
        self._root.addWidget(self._btn_add)

        # Populate initial bins
        if bins:
            for b in bins:
                self._add_row(b, notify=False)

    def _add_row(self, seconds: float, *, notify: bool = True) -> None:
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        edit = _TimeEdit(seconds, label="Bin duration")
        edit.valueChanged.connect(lambda _v: self.binsChanged.emit())
        edit.inputChanged.connect(self.binsChanged)
        row_layout.addWidget(edit, stretch=1)

        btn_remove = QToolButton()
        btn_remove.setIcon(_icon_remove_bin())
        btn_remove.setStyleSheet(_TOOL_BTN_STYLE)
        btn_remove.setToolTip("Remove this bin")
        btn_remove.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_remove.clicked.connect(lambda checked=False, w=row_widget: self._remove_row(w))
        row_layout.addWidget(btn_remove)

        entry = {"widget": row_widget, "edit": edit}
        self._rows.append(entry)
        self._rows_layout.addWidget(row_widget)
        if notify:
            self.binsChanged.emit()

    def _remove_row(self, widget: QWidget) -> None:
        for i, entry in enumerate(self._rows):
            if entry["widget"] is widget:
                self._rows.pop(i)
                widget.deleteLater()
                self.binsChanged.emit()
                return

    def get_bins(self) -> List[float]:
        """Return sorted unique positive bin values."""
        bins: List[float] = []
        for entry in self._rows:
            val = entry["edit"].input_value()
            if val is not None and val > 0:
                bins.append(val)
        return sorted(set(bins))

    def invalid_bin_rows(self) -> list[int]:
        return [i for i, row in enumerate(self._rows, 1)
                if (row["edit"].input_value() or 0) <= 0]


# ── Segment card ────────────────────────────────────────────────────


class _SegmentCard(QFrame):
    """Visual card for one segment definition."""

    focus_requested = Signal(int)      # index
    edit_requested = Signal(int)       # index
    delete_requested = Signal(int)     # index
    duplicate_requested = Signal(int)  # index
    mark_requested = Signal(int)       # index — arm graph drag to update this segment

    def __init__(
        self,
        index: int,
        name: str,
        start_sec: float,
        stop_sec: float,
        source: str = "",
        bins_info: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._index = -1
        self._build_ui()
        self.set_segment(index, name, start_sec, stop_sec, source, bins_info)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 7, 8, 7)
        layout.setSpacing(3)

        # ── Header row: name + actions ──
        header = QHBoxLayout()
        header.setSpacing(4)

        self._name_label = QLabel()
        self._name_label.setWordWrap(True)
        self._name_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._name_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        header.addWidget(self._name_label, stretch=1)

        # Source tag
        self._source_label = QLabel()
        self._source_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._source_label.setStyleSheet(
            "color: #666; font-size: 9px; padding: 1px 4px; "
            "border: 1px solid #444; border-radius: 2px;"
        )
        header.addWidget(self._source_label)

        for icon_fn, tip, sig in [
            (_icon_mark_segment, "Mark", self.mark_requested),
            (_icon_edit, "Edit", self.edit_requested),
            (_icon_duplicate, "Duplicate", self.duplicate_requested),
            (_icon_delete, "Delete", self.delete_requested),
        ]:
            btn = QToolButton()
            btn.setIcon(icon_fn())
            btn.setStyleSheet(_TOOL_BTN_STYLE)
            btn.setToolTip(f"{tip} this segment")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if sig is self.mark_requested:
                btn.clicked.connect(self._emit_mark_requested)
            elif sig is self.edit_requested:
                btn.clicked.connect(self._emit_edit_requested)
            elif sig is self.duplicate_requested:
                btn.clicked.connect(self._emit_duplicate_requested)
            else:
                btn.clicked.connect(self._emit_delete_requested)
            header.addWidget(btn)

        layout.addLayout(header)

        # ── Time info row ──
        self._time_row = time_row = QHBoxLayout()
        time_row.setSpacing(12)

        self._start_label = QLabel()
        self._start_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._start_label.setStyleSheet("color: #888; font-size: 10px; font-family: Consolas, monospace;")
        time_row.addWidget(self._start_label)

        self._stop_label = QLabel()
        self._stop_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._stop_label.setStyleSheet("color: #888; font-size: 10px; font-family: Consolas, monospace;")
        time_row.addWidget(self._stop_label)

        self._duration_label = QLabel()
        self._duration_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._duration_label.setStyleSheet("color: #666; font-size: 10px;")
        time_row.addWidget(self._duration_label)

        time_row.addStretch()
        layout.addLayout(time_row)

        # ── Bins row (if any) ──
        self._bins_label = QLabel()
        self._bins_label.setWordWrap(True)
        self._bins_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._bins_label.setStyleSheet("color: #6d5e53; font-size: 10px;")
        layout.addWidget(self._bins_label)

        # ── Notes preview (if any) ──
        self._notes_label = QLabel()
        self._notes_label.setAttribute(
            Qt.WidgetAttribute.WA_TransparentForMouseEvents, True,
        )
        self._notes_label.setStyleSheet(
            "color: #888888; font-size: 10px; font-style: italic;"
        )
        self._notes_label.setWordWrap(True)
        self._notes_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._notes_label.setVisible(False)
        layout.addWidget(self._notes_label)

    def set_segment(
        self,
        index: int,
        name: str,
        start_sec: float,
        stop_sec: float,
        source: str = "",
        bins_info: str = "",
        notes: str = "",
    ) -> None:
        self._index = index
        colour = _SEGMENT_COLOURS[index % len(_SEGMENT_COLOURS)]
        border_hex = colour.name()
        self.setStyleSheet(
            f"_SegmentCard {{ "
            f"  background: #1e1e1e; "
            f"  border-left: 3px solid {border_hex}; "
            f"  border-radius: 4px; "
            f"  margin: 1px 0px; "
            f"  padding: 0px; "
            f"}}"
            f"_SegmentCard:hover {{ background: #262626; }}"
        )
        self._name_label.setText(name)
        self.setToolTip(name)
        self._name_label.setStyleSheet(
            f"color: {colour.name()}; font-weight: 600; font-size: 12px;"
        )
        self._source_label.setText(source)
        self._source_label.setVisible(bool(source and source != "manual"))
        self._start_label.setText(f"\u25b6 {_format_time(start_sec, precise=True)}")
        self._stop_label.setText(f"\u25a0 {_format_time(stop_sec, precise=True)}")
        self._duration_label.setText(f"\u23f1 {_format_duration(offset_time_seconds(stop_sec, -start_sec))}")
        # A graph drag can have many fractional digits. Keep the card actions
        # in view without rounding either of the displayed boundaries.
        times = self._start_label, self._stop_label, self._duration_label
        wide_times = sum(label.sizeHint().width() for label in times) > 250
        self._time_row.setDirection(QHBoxLayout.Direction.TopToBottom if wide_times
                                    else QHBoxLayout.Direction.LeftToRight)
        self._time_row.setSpacing(2 if wide_times else 12)
        self._bins_label.setText(f"\u25a6 Bins: {bins_info}")
        self._bins_label.setVisible(bool(bins_info))
        notes = str(notes or "")
        truncated = (notes[:80] + "...") if len(notes) > 80 else notes
        self._notes_label.setText(truncated)
        self._notes_label.setVisible(bool(notes))

    def _emit_mark_requested(self) -> None:
        self.mark_requested.emit(self._index)

    def _emit_edit_requested(self) -> None:
        self.edit_requested.emit(self._index)

    def _emit_duplicate_requested(self) -> None:
        self.duplicate_requested.emit(self._index)

    def _emit_delete_requested(self) -> None:
        self.delete_requested.emit(self._index)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self.focus_requested.emit(self._index)
            event.accept()
            return
        super().mousePressEvent(event)


class _ExclusionRegionCard(QFrame):
    """Visual card for one analysis exclusion region."""

    edit_requested = Signal(int)
    delete_requested = Signal(int)

    def __init__(
        self,
        index: int,
        start_sec: float,
        stop_sec: float,
        reason: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._index = -1
        self._build_ui()
        self.set_region(index, start_sec, stop_sec, reason)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 8, 6)
        layout.setSpacing(3)

        header = QHBoxLayout()
        header.setSpacing(4)

        self._range_label = QLabel()
        self._range_label.setWordWrap(True)
        self._range_label.setStyleSheet(
            "color: #ef5350; font-weight: 600; font-size: 11px; "
            "font-family: Consolas, monospace;"
        )
        header.addWidget(self._range_label, stretch=1)

        for icon_fn, tip, sig in [
            (_icon_edit, "Edit", self.edit_requested),
            (_icon_delete, "Delete", self.delete_requested),
        ]:
            btn = QToolButton()
            btn.setIcon(icon_fn())
            btn.setStyleSheet(_TOOL_BTN_STYLE)
            btn.setToolTip(f"{tip} this exclusion region")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if sig is self.edit_requested:
                btn.clicked.connect(self._emit_edit_requested)
            else:
                btn.clicked.connect(self._emit_delete_requested)
            header.addWidget(btn)

        layout.addLayout(header)

        self._reason_label = QLabel()
        self._reason_label.setTextFormat(Qt.TextFormat.PlainText)
        self._reason_label.setWordWrap(True)
        self._reason_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._reason_label.setStyleSheet("color: #888; font-size: 10px;")
        layout.addWidget(self._reason_label)

    def set_region(
        self,
        index: int,
        start_sec: float,
        stop_sec: float,
        reason: str = "",
        signal_id: str | None = None,
    ) -> None:
        self._index = index
        self.setStyleSheet(
            "_ExclusionRegionCard { "
            "  background: #211818; "
            "  border-left: 3px solid #ef5350; "
            "  border-radius: 4px; "
            "  margin: 1px 0px; "
            "}"
            "_ExclusionRegionCard:hover { background: #2a1d1d; }"
        )
        self._range_label.setText(
            f"{_format_time(start_sec, precise=True)} - {_format_time(stop_sec, precise=True)}"
            f"  ({_format_duration(offset_time_seconds(stop_sec, -start_sec))})"
        )
        reason = str(reason or "").strip()
        detail = reason or "User-defined analysis exclusion"
        self._reason_label.setText(f"{signal_id} only\n{detail}" if signal_id else detail)

    def _emit_edit_requested(self) -> None:
        self.edit_requested.emit(self._index)

    def _emit_delete_requested(self) -> None:
        self.delete_requested.emit(self._index)


class _ExclusionRegionEditForm(QFrame):
    """Inline form for adding or editing an analysis exclusion region."""

    saved = Signal(dict)
    cancelled = Signal()

    def __init__(
        self,
        region: Optional[Dict[str, Any]] = None,
        is_new: bool = True,
        total_duration: float = 0.0,
        parent: Optional[QWidget] = None,
        *,
        active_signal: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._region = region or {}
        self._is_new = is_new
        self._total_duration = total_duration
        self._editing_region_id = str(self._region.get("id", "") or "")
        # Pin the target while the user inspects other traces with the form open.
        self._signal_id = self._region.get("signal_id") or active_signal
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(
            "_ExclusionRegionEditForm { "
            "  background: #241818; border: 1px solid #ef5350; "
            "  border-radius: 6px; margin: 2px 0px; "
            "}"
        )
        self._build_ui()
        self._revalidate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        title = QLabel("New Analysis Exclusion" if self._is_new else "Edit Analysis Exclusion")
        title.setStyleSheet(
            "color: #ef5350; font-weight: bold; font-size: 12px; padding-bottom: 2px;"
        )
        root.addWidget(title)

        root.addWidget(_SegmentEditForm._make_label("START"))
        self._start_edit = _TimeEdit(float(self._region.get("start_sec", 0.0) or 0.0), label="Exclusion start")
        root.addWidget(self._start_edit)

        root.addWidget(_SegmentEditForm._make_label("STOP"))
        self._stop_edit = _TimeEdit(float(self._region.get("stop_sec", 60.0) or 0.0), label="Exclusion stop")
        root.addWidget(self._stop_edit)

        self._summary_label = QLabel()
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet("color: #777; font-size: 10px; padding: 2px 0;")
        root.addWidget(self._summary_label)

        root.addWidget(_SegmentEditForm._make_label("REASON (optional)"))
        self._reason_edit = QLineEdit()
        self._reason_edit.setAccessibleName("Exclusion reason")
        self._reason_edit.setPlaceholderText("e.g. motion artifact, cuff adjustment")
        self._reason_edit.setMaxLength(10_000)
        self._reason_edit.setStyleSheet(
            "background: #252525; color: #e0e0e0; border: 1px solid #444; "
            "border-radius: 3px; padding: 4px 6px; font-size: 12px;"
            "QLineEdit:focus { border: 1px solid #ef5350; }"
        )
        if self._region.get("reason"):
            self._reason_edit.setText(str(self._region["reason"]))
        root.addWidget(self._reason_edit)

        self._this_signal_only = QCheckBox("This signal only")
        self._this_signal_only.setEnabled(bool(self._signal_id))
        self._this_signal_only.setChecked(bool(self._region.get("signal_id")))
        self._this_signal_only.setToolTip(
            f"Limit this exclusion to {self._signal_id}." if self._signal_id
            else "Select a signal before opening the exclusion form."
        )
        root.addWidget(self._this_signal_only)
        self._scope_label = QLabel()
        self._scope_label.setTextFormat(Qt.TextFormat.PlainText)
        self._scope_label.setWordWrap(True)
        self._scope_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._this_signal_only.toggled.connect(self._update_scope)
        self._update_scope(self._this_signal_only.isChecked())
        root.addWidget(self._scope_label)

        self._validation_label = QLabel()
        self._validation_label.setWordWrap(True)
        self._validation_label.setStyleSheet(
            "font-size: 10px; padding: 4px 6px; border-radius: 3px;"
        )
        self._validation_label.setVisible(False)
        root.addWidget(self._validation_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet(
            "QPushButton { color: #888; background: transparent; "
            "border: 1px solid #444; border-radius: 4px; padding: 5px 14px; "
            "font-size: 11px; } "
            "QPushButton:hover { background: #333; color: #ccc; }"
        )
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.cancelled.emit)
        btn_row.addWidget(btn_cancel)

        btn_row.addStretch()

        self._btn_save = QPushButton("Add Exclusion" if self._is_new else "Save Changes")
        self._btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_save.clicked.connect(self._on_save)
        btn_row.addWidget(self._btn_save)

        root.addLayout(btn_row)

        self._start_edit.valueChanged.connect(lambda _value: self._revalidate())
        self._stop_edit.valueChanged.connect(lambda _value: self._revalidate())
        self._start_edit.inputChanged.connect(self._revalidate)
        self._stop_edit.inputChanged.connect(self._revalidate)
        self._reason_edit.textChanged.connect(lambda _text: self._revalidate())

    def _update_scope(self, checked: bool) -> None:
        self._scope_label.setText(f"Applies to {self._signal_id}" if checked else "Applies to all signals")

    def _update_summary(self, start: float | None, stop: float | None) -> None:
        valid = start is not None and stop is not None
        self._summary_label.setVisible(valid)
        if not valid:
            return
        dur = offset_time_seconds(stop, -start)
        if dur > 0:
            self._summary_label.setText(
                f"{_format_time(start, precise=True)} - {_format_time(stop, precise=True)}"
                f" - {_format_duration(dur)}"
            )
            self._summary_label.setStyleSheet("color: #777; font-size: 10px; padding: 2px 0;")
        else:
            self._summary_label.setText("Stop must be after start")
            self._summary_label.setStyleSheet("color: #ef5350; font-size: 10px; padding: 2px 0;")

    def _revalidate(self) -> None:
        errors: List[str] = []
        warnings: List[str] = []

        start = self._start_edit.input_value()
        stop = self._stop_edit.input_value()
        for label, value in (("Start", start), ("Stop", stop)):
            if value is None:
                errors.append(f"{label} must be a nonnegative time in seconds or HH:MM:SS.")
        if start is not None and stop is not None and stop <= start:
            errors.append("Stop must be after start.")
        if self._total_duration > 0:
            if start is not None and start - self._total_duration > _SEGMENT_RANGE_WARNING_TOLERANCE_SEC:
                warnings.append(
                    f"Start ({_format_time(start)}) is beyond the recording end "
                    f"({_format_time(self._total_duration)})."
                )
            if stop is not None and stop - self._total_duration > _SEGMENT_RANGE_WARNING_TOLERANCE_SEC:
                warnings.append(
                    f"Stop ({_format_time(stop)}) exceeds the recording duration "
                    f"({_format_time(self._total_duration)})."
                )

        lines: List[str] = [f"X {err}" for err in errors]
        lines.extend(f"! {warning}" for warning in warnings)

        if lines:
            self._validation_label.setText("\n".join(lines))
            if errors:
                self._validation_label.setStyleSheet(
                    "color: #ef5350; font-size: 10px; padding: 4px 6px; "
                    "background: #2a1a1a; border: 1px solid #3a2020; border-radius: 3px;"
                )
            else:
                self._validation_label.setStyleSheet(
                    "color: #ff9800; font-size: 10px; padding: 4px 6px; "
                    "background: #2a2210; border: 1px solid #3a3020; border-radius: 3px;"
                )
            self._validation_label.setVisible(True)
        else:
            self._validation_label.setVisible(False)

        self._btn_save.setEnabled(not errors)
        if errors:
            self._btn_save.setStyleSheet(
                "QPushButton { color: #666; background: #333; "
                "border: none; border-radius: 4px; padding: 5px 18px; "
                "font-weight: 600; font-size: 11px; }"
            )
        else:
            self._btn_save.setStyleSheet(
                "QPushButton { color: #fff; background: #ef5350; "
                "border: none; border-radius: 4px; padding: 5px 18px; "
                "font-weight: 600; font-size: 11px; } "
                "QPushButton:hover { background: #d84946; }"
            )
        self._update_summary(start, stop)

    def _on_save(self) -> None:
        self._start_edit._on_editing_finished()
        self._stop_edit._on_editing_finished()
        self._revalidate()
        if not self._btn_save.isEnabled():
            return
        result: Dict[str, Any] = {
            "start_sec": self._start_edit.value(),
            "stop_sec": self._stop_edit.value(),
            "reason": self._reason_edit.text().strip(),
            "source": "manual",
        }
        if self._this_signal_only.isChecked():
            result["signal_id"] = self._signal_id
        if self._editing_region_id and result.get("signal_id") == self._region.get("signal_id"):
            result["id"] = self._editing_region_id
        self.saved.emit(result)


# ── Inline segment editor form ──────────────────────────────────────


class _SegmentEditForm(QFrame):
    """Inline form for creating or editing a segment.

    Fields are stacked vertically for narrow-panel use.  Time inputs
    accept both plain seconds and HH:MM:SS.mmm format.  The user can
    define the segment end-point either as an absolute *Stop* time or as
    a *Duration* from start, toggled via radio buttons.

    Live validation displays inline errors (block save) and warnings
    (informational) as the user edits.
    """

    saved = Signal(dict)    # emits segment dict
    cancelled = Signal()

    def __init__(
        self,
        segment: Optional[Dict[str, Any]] = None,
        is_new: bool = True,
        existing_segments: Optional[List[Dict[str, Any]]] = None,
        editing_index: int = -1,
        project_segments: Optional[List[Dict[str, Any]]] = None,
        current_session_key: str = "",
        total_duration: float = 0.0,
        markers: Optional[List[tuple]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._editing = segment
        self._is_new = is_new
        self._existing_segments = existing_segments or []
        self._editing_index = editing_index
        self._project_segments = project_segments or []
        self._current_session_key = str(current_session_key or "")
        self._total_duration = total_duration
        self._markers: List[tuple] = list(markers or [])
        self._editing_segment_id = str(
            (segment or {}).get("id", "")
            or (segment or {}).get("segment_id", "")
            or ""
        )
        self._duration_mismatch_warning_text = ""
        self._revalidate_timer = QTimer(self)
        self._revalidate_timer.setSingleShot(True)
        self._revalidate_timer.setInterval(_SEGMENT_VALIDATION_DEBOUNCE_MS)
        self._revalidate_timer.timeout.connect(self._revalidate)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(
            "_SegmentEditForm { "
            "  background: #1a1a2e; border: 1px solid #4a9eff; "
            "  border-radius: 6px; margin: 2px 0px; "
            "}"
        )
        self._build_ui(segment)

    # ── helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _make_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(_FIELD_LABEL_STYLE)
        return lbl

    # ── UI build ───────────────────────────────────────────────────

    def _build_ui(self, segment: Optional[Dict[str, Any]]) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # ── Title ──
        title = QLabel("\u2726  New Segment" if self._is_new else "\u270e  Edit Segment")
        title.setStyleSheet(
            "color: #4a9eff; font-weight: bold; font-size: 12px; padding-bottom: 2px;"
        )
        root.addWidget(title)

        # ── Name ──
        root.addWidget(self._make_label("SEGMENT NAME"))
        self._name_edit = QLineEdit()
        self._name_edit.setAccessibleName("Segment name")
        self._name_edit.setPlaceholderText("e.g. baseline, task, recovery")
        self._name_edit.setStyleSheet(
            "background: #252525; color: #e0e0e0; border: 1px solid #444; "
            "border-radius: 3px; padding: 4px 6px; font-size: 12px;"
            "QLineEdit:focus { border: 1px solid #4a9eff; }"
        )
        if segment:
            self._name_edit.setText(segment.get("name", ""))
        project_names = sorted({
            str(entry.get("name", "") or "").strip()
            for entry in self._project_segments
            if str(entry.get("name", "") or "").strip()
        }, key=str.casefold)
        if project_names:
            self._name_completer = QCompleter(project_names, self)
            self._name_completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            self._name_completer.setFilterMode(Qt.MatchFlag.MatchContains)
            self._name_edit.setCompleter(self._name_completer)
        root.addWidget(self._name_edit)

        # ── Start ──
        root.addWidget(self._make_label("START"))
        self._start_edit = _TimeEdit(
            segment.get("start_sec", 0.0) if segment else 0.0, label="Segment start",
        )
        root.addWidget(self._start_edit)

        self._start_marker_combo: Optional[QComboBox] = None
        if self._markers:
            self._start_marker_combo = self._make_marker_combo(
                "↳ pick start from marker…"
            )
            for t, label in self._markers:
                display = f"▶ {_format_time(t, precise=True)}"
                if label:
                    display += f"  {label}"
                self._start_marker_combo.addItem(display, userData=t)
            self._start_marker_combo.currentIndexChanged.connect(
                self._on_start_marker_picked
            )
            root.addWidget(self._start_marker_combo)

        # ── End-point mode toggle ──
        mode_row = QHBoxLayout()
        mode_row.setSpacing(10)

        self._radio_stop = QRadioButton("Set Stop")
        self._radio_dur = QRadioButton("Set Duration")
        for rb in (self._radio_stop, self._radio_dur):
            rb.setStyleSheet("QRadioButton { color: #bbb; font-size: 11px; }")
            rb.setCursor(Qt.CursorShape.PointingHandCursor)
        self._radio_group = QButtonGroup(self)
        self._radio_group.addButton(self._radio_stop, 0)
        self._radio_group.addButton(self._radio_dur, 1)
        self._radio_stop.setChecked(True)

        mode_row.addWidget(self._radio_stop)
        mode_row.addWidget(self._radio_dur)
        mode_row.addStretch()
        root.addLayout(mode_row)

        # ── Stop ──
        self._stop_label = self._make_label("STOP")
        root.addWidget(self._stop_label)
        stop_val = 300.0
        if segment:
            stop_val = segment.get("stop_sec", 300.0)
        self._stop_edit = _TimeEdit(stop_val, label="Segment stop")
        root.addWidget(self._stop_edit)

        # ── Duration ──
        self._dur_label = self._make_label("DURATION")
        root.addWidget(self._dur_label)
        self._dur_edit = _TimeEdit(label="Segment duration")
        root.addWidget(self._dur_edit)

        # Initial mode visibility
        self._dur_label.setVisible(False)
        self._dur_edit.setVisible(False)

        # ── Computed summary ──
        self._summary_label = QLabel()
        self._summary_label.setWordWrap(True)
        self._summary_label.setStyleSheet("color: #666; font-size: 10px; padding: 2px 0;")
        root.addWidget(self._summary_label)

        self._stop_marker_combo: Optional[QComboBox] = None
        if self._markers:
            self._stop_marker_combo = self._make_marker_combo(
                "↳ pick stop from marker…"
            )
            self._stop_marker_combo.currentIndexChanged.connect(
                self._on_stop_marker_picked
            )
            root.addWidget(self._stop_marker_combo)
            self._refresh_stop_markers()

        # ── Bins ──
        root.addWidget(self._make_label("BINS (optional)"))
        self._bin_list = _BinListEditor(
            bins=segment.get("bins") if segment else None,
        )
        self._bin_list.binsChanged.connect(self._queue_revalidate)
        root.addWidget(self._bin_list)

        apply_tooltip(
            self._bin_list,
            "Optional sub-division of this segment into fixed-duration bins.",
            "A bin is a smaller window carved out of the parent segment for repeated-measures "
            "analysis. Add one or more bin durations in HH:MM:SS.sss format (e.g. 00:01:00.000 "
            "= 60 s). Each duration generates its own series of non-overlapping sub-segments "
            "that start at the parent segment's start time and tile forward. A partial final "
            "bin — one that would extend past the parent's end — is dropped rather than "
            "truncated, so every emitted bin has the exact requested duration. Bins inherit "
            "the parent segment's source assignment; metrics for each bin appear as extra rows "
            "in the long-format export. Leave empty if you only want one summary per segment.",
        )

        # ── Notes ──
        root.addWidget(self._make_label("NOTES (optional)"))
        self._notes_edit = QLineEdit()
        self._notes_edit.setAccessibleName("Segment notes")
        self._notes_edit.setPlaceholderText("Researcher notes for this segment...")
        self._notes_edit.setMaxLength(10_000)
        if segment and segment.get("notes"):
            self._notes_edit.setText(str(segment["notes"]))
        root.addWidget(self._notes_edit)

        # ── Live validation area ──
        self._validation_label = QLabel()
        self._validation_label.setWordWrap(True)
        self._validation_label.setStyleSheet(
            "font-size: 10px; padding: 4px 6px; border-radius: 3px;"
        )
        self._validation_label.setVisible(False)
        root.addWidget(self._validation_label)

        # ── Action buttons ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        btn_cancel = QPushButton("Cancel")
        btn_cancel.setStyleSheet(
            "QPushButton { color: #888; background: transparent; "
            "border: 1px solid #444; border-radius: 4px; padding: 5px 14px; "
            "font-size: 11px; } "
            "QPushButton:hover { background: #333; color: #ccc; }"
        )
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.cancelled.emit)
        btn_row.addWidget(btn_cancel)

        btn_row.addStretch()

        self._btn_save = QPushButton("Add Segment" if self._is_new else "Save Changes")
        self._btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_save.clicked.connect(self._on_save)
        btn_row.addWidget(self._btn_save)

        root.addLayout(btn_row)

        # ── Connections ──
        self._start_edit.valueChanged.connect(self._refresh_stop_markers)
        for field in (self._start_edit, self._stop_edit, self._dur_edit):
            field.inputChanged.connect(self._sync_interval)
        self._radio_group.idToggled.connect(self._on_mode_toggled)
        self._name_edit.textChanged.connect(self._queue_revalidate)

        self._sync_interval()
        self._revalidate_timer.stop()
        self._revalidate()
        self._name_edit.setFocus()

    # ── Mode toggle ────────────────────────────────────────────────

    def _on_mode_toggled(self, id_: int, checked: bool) -> None:
        if not checked:
            return
        use_dur = (id_ == 1)
        self._stop_label.setVisible(not use_dur)
        self._stop_edit.setVisible(not use_dur)
        self._dur_label.setVisible(use_dur)
        self._dur_edit.setVisible(use_dur)
        self._sync_interval()

    # ── Bidirectional sync ─────────────────────────────────────────

    def _active_interval(self) -> tuple[float, float, float]:
        """Resolve the visible fields for live feedback, validation and save."""
        start = self._start_edit.input_value()
        by_duration = self._radio_dur.isChecked()
        end = (self._dur_edit if by_duration else self._stop_edit).input_value()
        if start is None or end is None:
            return math.nan, math.nan, math.nan
        stop = offset_time_seconds(start, end) if by_duration else end
        return start, stop, offset_time_seconds(stop, -start)

    def _sync_interval(self) -> None:
        start, stop, duration = self._active_interval()
        by_duration = self._radio_dur.isChecked()
        derived = self._stop_edit if by_duration else self._dur_edit
        with QSignalBlocker(derived):
            derived.setValue(stop if by_duration else max(duration, 0.0))
        self._update_summary(start, stop, duration)
        self._queue_revalidate()

    # ── Marker time pickers ────────────────────────────────────────

    @staticmethod
    def _make_marker_combo(placeholder: str) -> QComboBox:
        combo = QComboBox()
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setStyleSheet(
            "QComboBox { background: #1d2220; color: #7aaa8a; "
            "border: 1px solid #324232; border-radius: 3px; "
            "padding: 2px 6px; font-size: 11px; font-family: Consolas, monospace; } "
            "QComboBox::drop-down { border: none; width: 14px; } "
            "QComboBox QAbstractItemView { background: #1d2220; color: #8abb9a; "
            "selection-background-color: #253325; "
            "font-family: Consolas, monospace; font-size: 11px; }"
        )
        combo.addItem(placeholder)
        return combo

    def _on_start_marker_picked(self, index: int) -> None:
        if index <= 0:
            return
        t = self._start_marker_combo.itemData(index)
        if t is not None:
            self._start_edit.setValue(float(t))
        self._start_marker_combo.blockSignals(True)
        self._start_marker_combo.setCurrentIndex(0)
        self._start_marker_combo.blockSignals(False)
        self._refresh_stop_markers()

    def _on_stop_marker_picked(self, index: int) -> None:
        if index <= 0:
            return
        t = self._stop_marker_combo.itemData(index)
        if t is not None:
            if self._radio_dur.isChecked():
                start = self._start_edit.input_value()
                if start is not None:
                    self._dur_edit.setValue(offset_time_seconds(float(t), -start))
            else:
                self._stop_edit.setValue(float(t))
        self._stop_marker_combo.blockSignals(True)
        self._stop_marker_combo.setCurrentIndex(0)
        self._stop_marker_combo.blockSignals(False)

    def _refresh_stop_markers(self) -> None:
        if self._stop_marker_combo is None:
            return
        current_start = self._start_edit.input_value()
        self._stop_marker_combo.blockSignals(True)
        self._stop_marker_combo.clear()
        self._stop_marker_combo.addItem("↳ pick stop from marker…")
        for t, label in self._markers:
            if current_start is not None and t > current_start:
                display = f"■ {_format_time(t, precise=True)}"
                if label:
                    display += f"  {label}"
                self._stop_marker_combo.addItem(display, userData=t)
        self._stop_marker_combo.blockSignals(False)

    # ── Summary ────────────────────────────────────────────────────

    def _update_summary(self, start: float, stop: float, dur: float) -> None:
        self._summary_label.setVisible(math.isfinite(stop))
        if not math.isfinite(stop):
            return
        if dur > 0:
            self._summary_label.setText(
                f"{_format_time(start, precise=True)}  \u2192  {_format_time(stop, precise=True)}"
                f"  \u00b7  {_format_duration(dur)}"
            )
            self._summary_label.setStyleSheet("color: #666; font-size: 10px; padding: 2px 0;")
        else:
            self._summary_label.setText("\u26a0 Stop must be after start")
            self._summary_label.setStyleSheet("color: #ef5350; font-size: 10px; padding: 2px 0;")

    # ── Live validation ────────────────────────────────────────────

    def _queue_revalidate(self) -> None:
        self._revalidate_timer.start()

    def _revalidate(self) -> None:
        """Run all validation checks and update the inline feedback area.

        Errors block save; warnings are informational only.
        """
        errors: List[str] = []
        warnings: List[str] = []
        self._duration_mismatch_warning_text = ""

        name = self._name_edit.text().strip()
        start, stop, dur = self._active_interval()
        bins = self._bin_list.get_bins()

        # ── Name checks ──
        if not name:
            errors.append("Segment name is required.")
        else:
            # Duplicate name check (skip the segment being edited)
            for i, seg in enumerate(self._existing_segments):
                if i == self._editing_index:
                    continue
                seg_id = str(seg.get("id", "") or seg.get("segment_id", "") or "")
                if self._editing_segment_id and seg_id == self._editing_segment_id:
                    continue
                if seg["name"].strip().lower() == name.lower():
                    warnings.append(
                        f"Name \u201c{name}\u201d already used by segment #{i + 1}."
                    )
                    break
            duration_matches: List[Dict[str, Any]] = []
            for entry in self._project_segments:
                if str(entry.get("normalized_name", "") or "") != name.casefold():
                    continue
                if (
                    self._current_session_key
                    and str(entry.get("session_key", "") or "") == self._current_session_key
                    and int(entry.get("index", -9999)) == self._editing_index
                ):
                    continue
                entry_id = str(entry.get("id", "") or entry.get("segment_id", "") or "")
                if self._editing_segment_id and entry_id == self._editing_segment_id:
                    continue
                try:
                    existing_duration = float(entry.get("duration_sec"))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(existing_duration) and abs(existing_duration - dur) > 1e-3:
                    duration_matches.append(entry)
            if duration_matches and dur > 0:
                examples = []
                for entry in duration_matches[:3]:
                    examples.append(
                        f"{entry.get('session_key', 'another session')}: "
                        f"{_format_duration(float(entry['duration_sec']))}"
                    )
                suffix = "" if len(duration_matches) <= 3 else f", +{len(duration_matches) - 3} more"
                warning_text = (
                    f"Study already uses \u201c{name}\u201d with different duration(s) "
                    f"({'; '.join(examples)}{suffix}); this segment is "
                    f"{_format_duration(dur)}."
                )
                warnings.append(warning_text)
                self._duration_mismatch_warning_text = warning_text

        # ── Time range checks ──
        end_input = ("Duration", self._dur_edit) if self._radio_dur.isChecked() else ("Stop", self._stop_edit)
        for label, field in (("Start", self._start_edit), end_input):
            if field.input_value() is None:
                errors.append(f"{label} must be a nonnegative time in seconds or HH:MM:SS.")
        if math.isinf(stop):
            errors.append("The calculated stop must be finite.")
        elif stop <= start:
            errors.append("Stop must be after start.")
        elif dur < MIN_SEGMENT_DURATION_SEC - SEGMENT_DURATION_EPS_SEC:
            errors.append(
                f"Duration is {dur:.3f}s \u2014 minimum is 1 second."
            )

        if self._total_duration > 0:
            if start - self._total_duration > _SEGMENT_RANGE_WARNING_TOLERANCE_SEC:
                warnings.append(
                    f"Start ({_format_time(start)}) is beyond the recording "
                    f"end ({_format_time(self._total_duration)})."
                )
            if stop - self._total_duration > _SEGMENT_RANGE_WARNING_TOLERANCE_SEC:
                warnings.append(
                    f"Stop ({_format_time(stop)}) exceeds the recording "
                    f"duration ({_format_time(self._total_duration)})."
                )

        # ── Overlap checks ──
        if dur > 0:
            for i, seg in enumerate(self._existing_segments):
                if i == self._editing_index:
                    continue
                seg_id = str(seg.get("id", "") or seg.get("segment_id", "") or "")
                if self._editing_segment_id and seg_id == self._editing_segment_id:
                    continue
                s_start = seg["start_sec"]
                s_stop = seg["stop_sec"]
                # Overlap exists when both ranges share interior time
                if start < s_stop and stop > s_start:
                    overlap_start = max(start, s_start)
                    overlap_end = min(stop, s_stop)
                    overlap_dur = overlap_end - overlap_start
                    warnings.append(
                        f"Overlaps with \u201c{seg['name']}\u201d by "
                        f"{_format_duration(overlap_dur)}."
                    )

        # ── Bin checks ──
        for row in self._bin_list.invalid_bin_rows():
            errors.append(f"Bin {row} needs a duration greater than zero in seconds or HH:MM:SS.")
        if bins and dur > 0:
            for b in bins:
                if b < MIN_SEGMENT_DURATION_SEC - SEGMENT_DURATION_EPS_SEC:
                    errors.append(f"Bin {_format_time(b, precise=True)} must be at least one second.")
                elif b > dur + SEGMENT_DURATION_EPS_SEC:
                    errors.append(
                        f"Bin {_format_time(b, precise=True)} exceeds "
                        f"segment duration ({_format_time(dur, precise=True)})."
                    )
                elif abs(b - dur) <= SEGMENT_DURATION_EPS_SEC:
                    warnings.append(
                        f"Bin {_format_time(b)} equals segment duration "
                        f"\u2014 produces only 1 bin window."
                    )

        # ── Update UI ──
        has_errors = len(errors) > 0
        lines: List[str] = []
        for e in errors:
            lines.append(f"\u2716 {e}")
        for w in warnings:
            lines.append(f"\u26a0 {w}")

        if lines:
            self._validation_label.setText("\n".join(lines))
            if has_errors:
                self._validation_label.setStyleSheet(
                    "color: #ef5350; font-size: 10px; padding: 4px 6px; "
                    "background: #2a1a1a; border: 1px solid #3a2020; border-radius: 3px;"
                )
            else:
                self._validation_label.setStyleSheet(
                    "color: #ff9800; font-size: 10px; padding: 4px 6px; "
                    "background: #2a2210; border: 1px solid #3a3020; border-radius: 3px;"
                )
            self._validation_label.setVisible(True)
        else:
            self._validation_label.setVisible(False)

        # Enable/disable save button
        self._btn_save.setEnabled(not has_errors)
        if has_errors:
            self._btn_save.setStyleSheet(
                "QPushButton { color: #666; background: #333; "
                "border: none; border-radius: 4px; padding: 5px 18px; "
                "font-weight: 600; font-size: 11px; }"
            )
        else:
            self._btn_save.setStyleSheet(
                "QPushButton { color: #fff; background: #4a9eff; "
                "border: none; border-radius: 4px; padding: 5px 18px; "
                "font-weight: 600; font-size: 11px; } "
                "QPushButton:hover { background: #3a8eef; }"
            )

    # ── Save ───────────────────────────────────────────────────────

    def _on_save(self) -> None:
        # Final validation guard (in case button state is stale)
        self._start_edit._on_editing_finished()
        end_field = self._dur_edit if self._radio_dur.isChecked() else self._stop_edit
        end_field._on_editing_finished()
        if self._revalidate_timer.isActive():
            self._revalidate_timer.stop()
        self._revalidate()
        if not self._btn_save.isEnabled():
            return
        if self._duration_mismatch_warning_text:
            reply = QMessageBox.question(
                self,
                "Segment Duration Differs",
                self._duration_mismatch_warning_text
                + "\n\nSave this segment anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        name = self._name_edit.text().strip()
        start, stop, _ = self._active_interval()
        bins = self._bin_list.get_bins()

        notes = self._notes_edit.text().strip() if hasattr(self, "_notes_edit") else ""
        result: Dict[str, Any] = {
            "name": name,
            "start_sec": start,
            "stop_sec": stop,
            "bins": bins,
            "notes": notes,
        }
        if self._editing_segment_id:
            result["id"] = self._editing_segment_id
        self.saved.emit(result)

    def set_start_stop(self, start: float, stop: float) -> None:
        """Programmatically set start/stop values (e.g. from previous segment)."""
        self._start_edit.setValue(start)
        if self._radio_dur.isChecked():
            self._dur_edit.setValue(offset_time_seconds(stop, -start))
        else:
            self._stop_edit.setValue(stop)
        self._refresh_stop_markers()


# ── Source delay table ──────────────────────────────────────────────


class _SourceDelayTable(QWidget):
    """Editable table of per-source timing delays.

    One row per source tag present in the session.  The reference source
    is fixed at 0.0s.  Other sources have an editable QDoubleSpinBox.
    Hidden when only a single source is present.
    """

    delays_changed = Signal(dict)  # {source_tag: delay_sec}

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._source_tags: List[str] = []
        self._reference_tag: str = ""
        self._spinboxes: Dict[str, QDoubleSpinBox] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        self._outer_layout = QVBoxLayout(self)
        self._outer_layout.setContentsMargins(0, 0, 0, 0)
        self._outer_layout.setSpacing(2)

        self._group = QGroupBox("Source Delays")
        self._group.setStyleSheet(
            "QGroupBox { color: #999; font-size: 10px; border: 1px solid #333; "
            "border-radius: 4px; margin-top: 6px; padding-top: 12px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }"
        )
        self._grid = QGridLayout(self._group)
        self._grid.setContentsMargins(6, 4, 6, 4)
        self._grid.setSpacing(3)

        self._outer_layout.addWidget(self._group)
        self.setVisible(False)

    def set_source_tags(
        self,
        tags: List[str],
        reference_tag: str,
        descriptions: Optional[Dict[str, str]] = None,
    ) -> None:
        """Populate the table with source tags."""
        descriptions = descriptions or {}
        self._source_tags = list(tags)
        self._reference_tag = reference_tag
        self._spinboxes.clear()

        # Clear grid
        while self._grid.count():
            item = self._grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if len(tags) <= 1:
            self.setVisible(False)
            return

        # Header
        hdr_src = QLabel("Source")
        hdr_src.setStyleSheet("color: #888; font-size: 10px; font-weight: bold;")
        hdr_delay = QLabel("Delay (s)")
        hdr_delay.setStyleSheet("color: #888; font-size: 10px; font-weight: bold;")
        self._grid.addWidget(hdr_src, 0, 0)
        self._grid.addWidget(hdr_delay, 0, 1)

        for row, tag in enumerate(tags, start=1):
            desc = descriptions.get(tag, tag)
            label = QLabel(desc)
            label.setStyleSheet("color: #ccc; font-size: 11px;")
            self._grid.addWidget(label, row, 0)

            if tag == reference_tag:
                ref_label = QLabel("0.000  (ref)")
                ref_label.setStyleSheet(
                    "color: #4a9eff; font-size: 11px; font-family: Consolas, monospace;"
                )
                self._grid.addWidget(ref_label, row, 1)
            else:
                spin = QDoubleSpinBox()
                spin.setRange(-3600.0, 3600.0)
                spin.setDecimals(3)
                spin.setSuffix(" s")
                spin.setValue(0.0)
                spin.setKeyboardTracking(False)
                spin.setToolTip("Positive seconds mean this device started later than the reference clock.")
                spin.setStyleSheet(
                    "QDoubleSpinBox { background: #252525; color: #e0e0e0; "
                    "border: 1px solid #444; border-radius: 3px; padding: 2px 4px; "
                    "font-size: 11px; font-family: Consolas, monospace; }"
                )
                spin.valueChanged.connect(self._on_delay_changed)
                self._spinboxes[tag] = spin
                self._grid.addWidget(spin, row, 1)

        self.setVisible(True)

    def _on_delay_changed(self) -> None:
        self.delays_changed.emit(self.get_delays())

    def get_delays(self) -> Dict[str, float]:
        """Return the current delay dict."""
        delays: Dict[str, float] = {}
        for tag, spin in self._spinboxes.items():
            val = spin.value()
            if val != 0.0:
                delays[tag] = val
        return delays

    def set_delays(self, delays: Dict[str, float]) -> None:
        """Set delay values programmatically."""
        for tag, spin in self._spinboxes.items():
            spin.blockSignals(True)
            delay = delays.get(tag, 0.0)
            spin.setDecimals(3 if round(delay, 3) == delay else 9)
            spin.setRange(min(-3600.0, delay), max(3600.0, delay))
            spin.setValue(delay)
            spin.blockSignals(False)


# ── Main panel ──────────────────────────────────────────────────────


class SegmentEditorPanel(QWidget):
    """Panel for viewing and editing segment definitions for the current session.

    Emits ``segments_changed`` whenever the user adds, edits, or deletes
    a segment.  The signal carries the full list of segment dicts
    (each with name, start_sec, stop_sec, bins).
    """

    segments_changed = Signal(list)  # list of segment dicts
    user_exclusion_regions_changed = Signal(list)  # list of exclusion region dicts
    segment_focus_requested = Signal(int)  # focus graph on segment[index]
    segment_mark_requested = Signal()         # arm graph drag -> new segment form
    segment_mark_update_requested = Signal(int)  # arm graph drag -> update segment[index]
    exclusion_mark_requested = Signal()       # arm graph drag -> new exclusion form
    import_requested = Signal()      # user clicked Import JSON
    source_changed = Signal(object)  # SegmentSourceConfig

    _FULL_RECORDING_NAME = "full_recording"

    # Display names for source types
    _SOURCE_LABELS = [
        ("manual", "Manual"),
        ("nova_region_markers", "NOVA Region Markers"),
        ("labchart_comments", "LabChart Comments"),
        ("nova_point_markers", "NOVA Point Markers"),
        ("json", "JSON File..."),
        ("schedule", "Schedule File..."),
    ]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._segments: List[Dict[str, Any]] = []
        self._user_exclusion_regions: List[Dict[str, Any]] = []
        self.exclusion_signal_provider: Callable[[], str | None] = lambda: None
        self._segment_notes_map: Dict[str, str] = {}
        self._project_segments: List[Dict[str, Any]] = []
        self._current_session_key: str = ""
        self._markers: List[tuple] = []
        self._edit_form: Optional[_SegmentEditForm] = None
        self._exclusion_form: Optional[_ExclusionRegionEditForm] = None
        self._editing_index: int = -1  # -1 = adding new, >= 0 = editing existing
        self._editing_exclusion_index: int = -1
        self._total_duration: float = 0.0
        self._active_cards: List[_SegmentCard] = []
        self._card_pool: List[_SegmentCard] = []
        self._active_exclusion_cards: List[_ExclusionRegionCard] = []
        self._exclusion_card_pool: List[_ExclusionRegionCard] = []
        self._available_sources: List[str] = ["manual"]
        self._current_source_type: str = "manual"
        self._source_config = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # ── Header row ──
        header = QHBoxLayout()
        header.setSpacing(6)

        title = QLabel("Analysis Segments")
        title.setStyleSheet("color: #4a9eff; font-weight: bold; font-size: 13px;")
        header.addWidget(title)

        self._count_badge = QLabel("0")
        self._count_badge.setStyleSheet(
            "color: #888; background: #2a2a2a; font-size: 10px; "
            "padding: 1px 6px; border-radius: 7px;"
        )
        self._count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self._count_badge)

        header.addStretch()
        layout.addLayout(header)

        # ── Segment source selector ──
        self._block_mean_hint = QLabel("Statistics include each whole block and its complete bins.")
        self._block_mean_hint.setWordWrap(True)
        self._block_mean_hint.hide()
        layout.addWidget(self._block_mean_hint)

        source_row = QHBoxLayout()
        source_row.setSpacing(4)
        src_label = QLabel("Source:")
        src_label.setStyleSheet("color: #999; font-size: 11px;")
        source_row.addWidget(src_label)

        self._source_combo = QComboBox()
        src_label.setBuddy(self._source_combo)
        self._source_combo.setStyleSheet(
            "QComboBox { background: #252525; color: #e0e0e0; border: 1px solid #444; "
            "border-radius: 3px; padding: 2px 6px; font-size: 11px; }"
            "QComboBox::drop-down { border: none; }"
            "QComboBox QAbstractItemView { background: #2a2a2a; color: #e0e0e0; "
            "selection-background-color: #3a3a5a; }"
        )
        self._source_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._populate_source_combo()
        self._source_combo.currentIndexChanged.connect(self._on_source_combo_changed)
        source_row.addWidget(self._source_combo, stretch=1)
        layout.addLayout(source_row)

        # ── Source delay table ──
        self._delay_table = _SourceDelayTable()
        self._delay_table.delays_changed.connect(self._on_delays_changed)
        layout.addWidget(self._delay_table)

        # ── Toolbar ──
        toolbar = QGridLayout()
        toolbar.setSpacing(3)
        toolbar.setColumnStretch(3, 1)

        self._btn_add = QToolButton()
        self._btn_add.setIcon(_icon_add())
        self._btn_add.setAccessibleName("Add segment")
        self._btn_add.setText("Add")
        self._btn_add.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_add.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_add.clicked.connect(self._on_add_clicked)
        toolbar.addWidget(self._btn_add, 0, 0)

        self._btn_mark_segment = QToolButton()
        self._btn_mark_segment.setIcon(_icon_mark_segment())
        self._btn_mark_segment.setText("Mark")
        self._btn_mark_segment.setAccessibleName("Mark segment on graph")
        self._btn_mark_segment.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._btn_mark_segment.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_mark_segment.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_mark_segment.clicked.connect(self.segment_mark_requested.emit)
        toolbar.addWidget(self._btn_mark_segment, 0, 1)

        self._btn_import = QToolButton()
        self._btn_import.setIcon(_icon_import())
        self._btn_import.setAccessibleName("Import segments")
        self._btn_import.setText("Import")
        self._btn_import.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_import.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_import.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_import.clicked.connect(self.import_requested.emit)
        toolbar.addWidget(self._btn_import, 0, 2)

        self._btn_full_recording = QToolButton()
        self._btn_full_recording.setIcon(_icon_full_recording())
        self._btn_full_recording.setText("Full Recording")
        self._btn_full_recording.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._btn_full_recording.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_full_recording.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_full_recording.clicked.connect(self._on_full_recording_clicked)
        toolbar.addWidget(self._btn_full_recording, 1, 0, 1, 2)

        self._btn_clear = QToolButton()
        self._btn_clear.setIcon(_icon_clear())
        self._btn_clear.setAccessibleName("Clear all segments")
        self._btn_clear.setText("Clear")
        self._btn_clear.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_clear.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear.clicked.connect(self._on_clear_clicked)
        toolbar.addWidget(self._btn_clear, 1, 2)

        layout.addLayout(toolbar)

        # ── Thin separator ──
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #333;")
        sep.setFixedHeight(1)
        layout.addWidget(sep)

        self._warning_label = QLabel("")
        self._warning_label.setWordWrap(True)
        self._warning_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._warning_label.setVisible(False)
        self._warning_label.setStyleSheet(
            "color: #ff9800; font-size: 11px; padding: 4px 6px; "
            "background: #2a2210; border: 1px solid #3a3020; "
            "border-radius: 3px;"
        )

        # Cross-signal analysis exclusion regions
        self._exclusion_box = QFrame()
        self._exclusion_box.setObjectName("analysisExclusionBox")
        self._exclusion_box.setFrameShape(QFrame.Shape.NoFrame)
        self._exclusion_box.setStyleSheet(
            "#analysisExclusionBox { background: #181818; border: 1px solid #333; "
            "border-radius: 4px; }"
        )
        exclusion_layout = QVBoxLayout(self._exclusion_box)
        exclusion_layout.setContentsMargins(6, 6, 6, 6)
        exclusion_layout.setSpacing(4)
        self._exclusion_layout = exclusion_layout

        exclusion_header = QHBoxLayout()
        exclusion_header.setSpacing(5)
        exclusion_title = QLabel("Analysis Exclusions")
        exclusion_title.setStyleSheet("color: #ef5350; font-weight: 600; font-size: 11px;")
        exclusion_header.addWidget(exclusion_title)

        self._exclusion_count_badge = QLabel("0")
        self._exclusion_count_badge.setStyleSheet(
            "color: #aaa; background: #2a1a1a; font-size: 10px; "
            "padding: 1px 6px; border-radius: 7px;"
        )
        self._exclusion_count_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        exclusion_header.addWidget(self._exclusion_count_badge)

        exclusion_header.addStretch()
        exclusion_layout.addLayout(exclusion_header)
        exclusion_actions = QHBoxLayout()
        exclusion_actions.setSpacing(3)

        self._btn_add_exclusion = QToolButton()
        self._btn_add_exclusion.setIcon(_icon_exclude())
        self._btn_add_exclusion.setAccessibleName("Add analysis exclusion")
        self._btn_add_exclusion.setText("Add")
        self._btn_add_exclusion.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_add_exclusion.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_add_exclusion.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_add_exclusion.clicked.connect(self._on_add_exclusion_clicked)
        exclusion_actions.addWidget(self._btn_add_exclusion)

        self._btn_mark_exclusion = QToolButton()
        self._btn_mark_exclusion.setIcon(_icon_mark_exclusion())
        self._btn_mark_exclusion.setText("Mark")
        self._btn_mark_exclusion.setAccessibleName("Mark exclusion on graph")
        self._btn_mark_exclusion.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._btn_mark_exclusion.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_mark_exclusion.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_mark_exclusion.clicked.connect(self.exclusion_mark_requested.emit)
        exclusion_actions.addWidget(self._btn_mark_exclusion)

        self._btn_clear_exclusions = QToolButton()
        self._btn_clear_exclusions.setIcon(_icon_clear())
        self._btn_clear_exclusions.setAccessibleName("Clear all exclusions")
        self._btn_clear_exclusions.setText("Clear")
        self._btn_clear_exclusions.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_clear_exclusions.setStyleSheet(_TOOLBAR_BTN_STYLE)
        self._btn_clear_exclusions.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_clear_exclusions.clicked.connect(self._on_clear_exclusions_clicked)
        exclusion_actions.addWidget(self._btn_clear_exclusions)
        exclusion_actions.addStretch()
        exclusion_layout.addLayout(exclusion_actions)

        self._exclusion_form_slot = QVBoxLayout()
        self._exclusion_form_slot.setContentsMargins(0, 0, 0, 0)
        self._exclusion_form_slot.setSpacing(3)
        exclusion_layout.addLayout(self._exclusion_form_slot)

        self._exclusion_cards_layout = QVBoxLayout()
        self._exclusion_cards_layout.setContentsMargins(0, 0, 0, 0)
        self._exclusion_cards_layout.setSpacing(3)
        exclusion_layout.addLayout(self._exclusion_cards_layout)

        self._exclusion_hint_label = QLabel("No analysis exclusion regions.")
        self._exclusion_hint_label.setWordWrap(True)
        self._exclusion_hint_label.setStyleSheet("color: #666; font-size: 10px; font-style: italic;")
        exclusion_layout.addWidget(self._exclusion_hint_label)

        # Keep both potentially long lists inside the same scrollable body.
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
        )

        self._cards_container = QWidget()
        body = QVBoxLayout(self._cards_container)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(4)
        body.addWidget(self._warning_label)
        self._cards_layout = QVBoxLayout()
        self._cards_layout.setContentsMargins(0, 0, 0, 0)
        self._cards_layout.setSpacing(3)
        body.addLayout(self._cards_layout)

        self._scroll.setWidget(self._cards_container)
        layout.addWidget(self._scroll, stretch=1)

        # Hint
        self._hint_label = QLabel(
            "Add a time window, import a segment file, or choose Full Recording."
        )
        self._hint_label.setStyleSheet("color: #b8b8b8; font-size: 11px;")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setWordWrap(True)
        body.addWidget(self._hint_label)
        body.addWidget(self._exclusion_box)
        body.addStretch()

        self._apply_tooltips()
        self._update_full_recording_button_state()

    def _apply_tooltips(self) -> None:
        apply_tooltip(
            self._btn_add,
            "Add a time window for analysis.",
            "Enter the name, start and stop in seconds or HH:MM:SS, and optional bin durations. "
            "The form warns when a boundary extends beyond the known recording duration.",
        )
        apply_tooltip(
            self._btn_mark_segment,
            "Mark a new segment directly on the graph.",
            "Arms the main graph for one drag gesture. Drag left-to-right or right-to-left over "
            "the time range you want to analyse; Physiogazing then opens the normal segment form "
            "with Start and Stop filled from that range so you can name, bin, and save it.",
        )
        apply_tooltip(
            self._btn_import,
            "Import segment definitions from a NOVA-format JSON file.",
            "Opens a file dialog and reads the standard schedule JSON. Useful for re-using the "
            "same protocol across recordings: one JSON file → identical segment names and "
            "bounds everywhere. Existing manually-defined segments are preserved unless the "
            "imported file defines segments with the same name (which will replace them).",
        )
        apply_tooltip(
            self._btn_full_recording,
            "Use the entire recording as an explicit analysis segment.",
            f"Creates one normal segment named {self._FULL_RECORDING_NAME} from the first sample to the "
            "recording end. This is not a hidden synthetic export path: the segment appears "
            "in the editor, is saved with the study, can be renamed or edited, and is used "
            "by the same refresh/export code as any manually defined segment.",
        )
        apply_tooltip(
            self._btn_clear,
            "Remove every segment definition from this recording.",
            "Only clears the in-memory list — any JSON or schedule files on disk are untouched. "
            "Use when you want to restart the segmentation for a recording without reloading "
            "the study. The action can be undone via the study undo stack.",
        )
        apply_tooltip(
            self._btn_add_exclusion,
            "Exclude a time range from analysis for all signals or the current signal only.",
            "Enable This signal only to limit the exclusion to the displayed signal. "
            "Exclusions affect segment metrics and n_user_excluded without changing detection results.",
        )
        apply_tooltip(
            self._btn_mark_exclusion,
            "Mark an analysis exclusion directly on the graph.",
            "Arms the main graph for one drag gesture. Drag across the invalid time range; "
            "Physiogazing then opens the analysis-exclusion form with Start and Stop filled from "
            "that range so you can add a reason before saving.",
        )
        apply_tooltip(
            self._btn_clear_exclusions,
            "Remove every analysis exclusion region for this recording.",
            "Clears only analysis exclusion regions. Segment definitions and signal-specific "
            "outlier edits are not changed.",
        )

    # ── Source selector logic ─────────────────────────────────────

    def _populate_source_combo(self) -> None:
        """Fill the source combo with available source types."""
        self._source_combo.blockSignals(True)
        self._source_combo.clear()
        for src_type, label in self._SOURCE_LABELS:
            self._source_combo.addItem(label, userData=src_type)
            # Disable items not available for the current session
            idx = self._source_combo.count() - 1
            enabled = src_type in self._available_sources
            model = self._source_combo.model()
            if model is not None:
                item = model.item(idx)
                if item is not None:
                    item.setEnabled(enabled)
        self._source_combo.setCurrentIndex(0)
        self._source_combo.blockSignals(False)

    def set_available_sources(self, sources: List[str]) -> None:
        """Enable/disable source combo items based on session content."""
        self._available_sources = list(sources)
        if "manual" not in self._available_sources:
            self._available_sources.insert(0, "manual")
        # json and schedule are always available (open file dialog)
        for always in ("json", "schedule"):
            if always not in self._available_sources:
                self._available_sources.append(always)
        self._populate_source_combo()

    def set_source_config(self, config) -> None:
        """Programmatically set the source selection (e.g. from study restore)."""
        self._source_config = config
        if config is None:
            self._source_combo.blockSignals(True)
            self._source_combo.setCurrentIndex(0)
            self._source_combo.blockSignals(False)
            self._current_source_type = "manual"
            self._delay_table.set_delays({})
            return
        source_type = config.source_type
        for i in range(self._source_combo.count()):
            if self._source_combo.itemData(i) == source_type:
                self._source_combo.blockSignals(True)
                self._source_combo.setCurrentIndex(i)
                self._source_combo.blockSignals(False)
                break
        self._current_source_type = source_type
        if config.source_delays:
            self._delay_table.set_delays(dict(config.source_delays))
        else:
            self._delay_table.set_delays({})

    def set_source_tags(
        self,
        tags: List[str],
        reference_tag: str,
        descriptions: Optional[Dict[str, str]] = None,
    ) -> None:
        """Configure the delay table with session source tags."""
        self._delay_table.set_source_tags(tags, reference_tag, descriptions)

    def _on_source_combo_changed(self, index: int) -> None:
        source_type = self._source_combo.itemData(index)
        if source_type is None:
            return
        self._current_source_type = source_type
        if source_type == "nova_point_markers":
            options = ["Pair consecutive point markers", "Use a fixed duration after each point"]
            previous = self._source_config
            duration = getattr(previous, "point_marker_duration_sec", 0.0)
            strategy, accepted = QInputDialog.getItem(
                self, "NOVA Point Markers", "Create analysis windows using",
                options, int(duration > 0), False,
            )
            if not accepted:
                self.set_source_config(previous)
                return
            if strategy == options[1]:
                duration, accepted = QInputDialog.getDouble(
                    self, "NOVA Point Markers", "Window duration (seconds)",
                    max(1.0, duration), 1.0, 1e9, 3,
                )
                if not accepted:
                    self.set_source_config(previous)
                    return
            else:
                duration = 0.0
            self._emit_source_changed(marker_pair_pattern="start_end" if duration else "consecutive",
                                      point_marker_duration_sec=duration)
            return
        self._emit_source_changed()

    def _on_delays_changed(self, delays: Dict[str, float]) -> None:
        self._emit_source_changed()

    def _emit_source_changed(self, **marker_settings) -> None:
        from nova_services.segment_source import SegmentSourceConfig
        config = replace(
            self._source_config or SegmentSourceConfig(),
            source_type=self._current_source_type,
            source_delays=self._delay_table.get_delays(),
            **marker_settings,
        )
        self.source_changed.emit(config)

    # ── Public API ──────────────────────────────────────────────────

    def set_segments(self, segment_defs: list, *, all_segments=None) -> None:
        """Populate the editor from a list of SegmentDef objects.

        Accepts both SegmentDef dataclass instances and plain dicts.
        """
        if all_segments:
            from nova_services.segments import editor_segments_with_bins
            segment_defs = editor_segments_with_bins(segment_defs, all_segments)
        self._segments = []
        for seg in segment_defs:
            if hasattr(seg, "name"):
                # SegmentDef dataclass
                d: Dict[str, Any] = {
                    "id": getattr(seg, "id", ""),
                    "name": seg.name,
                    "start_sec": seg.start_sec,
                    "stop_sec": seg.stop_sec,
                    "source": getattr(seg, "source", "manual"),
                    "bins": [],
                }
            else:
                d = dict(seg)
            self._segments.append(d)
        self._close_edit_form()
        self._rebuild_cards()

    def set_user_exclusion_regions(self, regions: List[Dict[str, Any]]) -> None:
        """Populate the recording's analysis exclusion list."""
        self._user_exclusion_regions = []
        for region in regions or []:
            try:
                start = float(region.get("start_sec", region.get("start", 0.0)))
                stop = float(region.get("stop_sec", region.get("stop", 0.0)))
            except (AttributeError, TypeError, ValueError):
                continue
            if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
                continue
            payload = {
                "start_sec": start,
                "stop_sec": stop,
                "reason": str(region.get("reason", "") or ""),
                "source": str(region.get("source", "manual") or "manual"),
            }
            region_id = str(region.get("id", "") or "")
            if region_id:
                payload["id"] = region_id
            if region.get("signal_id") is not None:
                payload["signal_id"] = region["signal_id"]
            self._user_exclusion_regions.append(payload)
        self._close_exclusion_form()
        self._rebuild_exclusion_cards()

    def set_segment_notes_map(self, notes_map: Dict[str, str]) -> None:
        """Provide a segment_id → notes mapping for display on cards."""
        self._segment_notes_map = dict(notes_map)

    def set_project_segments(
        self,
        entries: List[Dict[str, Any]],
        *,
        current_session_key: str = "",
    ) -> None:
        """Provide study-wide parent segment entries for name assistance."""
        self._project_segments = list(entries or [])
        self._current_session_key = str(current_session_key or "")

    def set_total_duration(self, duration: float) -> None:
        """Set the total recording duration (used for display hints)."""
        self._total_duration = duration
        self._update_full_recording_button_state()

    def set_include_block_means(self, enabled: bool) -> None:
        self._block_mean_hint.setVisible(enabled)

    def has_open_form(self) -> bool:
        """Return whether a segment or exclusion is still being edited."""
        return self._edit_form is not None or self._exclusion_form is not None

    def set_markers(self, markers: List[tuple]) -> None:
        """Set available markers for this session (time, label) for the edit form pickers."""
        self._markers = list(markers)

    def clear(self) -> None:
        """Reset to empty state."""
        self._segments = []
        self._user_exclusion_regions = []
        self._close_edit_form()
        self._close_exclusion_form()
        self._rebuild_cards()
        self._rebuild_exclusion_cards()

    def get_segments(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of the current segment definitions."""
        return list(self._segments)

    # ── Card rebuild ────────────────────────────────────────────────

    def begin_segment_from_mark(self, start_sec: float, stop_sec: float) -> None:
        """Open a new segment form prefilled from a graph-marked range."""
        start, stop = self._coerce_marked_range(start_sec, stop_sec)
        if stop <= start:
            return
        self._show_edit_form(
            segment={
                "name": "",
                "start_sec": start,
                "stop_sec": stop,
                "source": "manual",
                "bins": [],
                "notes": "",
            },
            is_new=True,
        )

    def begin_exclusion_from_mark(self, start_sec: float, stop_sec: float) -> None:
        """Open a new analysis-exclusion form prefilled from a marked range."""
        start, stop = self._coerce_marked_range(start_sec, stop_sec)
        if stop <= start:
            return
        self._show_exclusion_form(
            {
                "start_sec": start,
                "stop_sec": stop,
                "reason": "",
                "source": "manual",
            },
            is_new=True,
        )

    def _coerce_marked_range(self, start_sec: float, stop_sec: float) -> tuple[float, float]:
        try:
            start = float(start_sec)
            stop = float(stop_sec)
        except (TypeError, ValueError):
            return 0.0, 0.0
        if not (math.isfinite(start) and math.isfinite(stop)):
            return 0.0, 0.0
        if stop < start:
            start, stop = stop, start
        if self._total_duration > 0 and math.isfinite(self._total_duration):
            start = min(max(start, 0.0), self._total_duration)
            stop = min(max(stop, 0.0), self._total_duration)
        return start, stop

    def _rebuild_cards(self) -> None:
        """Rebuild the card list from self._segments."""
        self._update_list_warnings()
        for idx, seg in enumerate(self._segments):
            bins_info = ""
            bin_list = seg.get("bins", [])
            if bin_list:
                bins_info = ", ".join(_format_time(b, precise=True) for b in bin_list)

            # Check if this is a bin-expanded segment (e.g. task_bin60_part1)
            name = seg["name"]
            if not bin_list and "_bin" in name and "_part" in name:
                bins_info = "(auto-generated bin)"

            if idx < len(self._active_cards):
                card = self._active_cards[idx]
            else:
                card = self._acquire_card()
                self._active_cards.append(card)
                self._cards_layout.addWidget(card)

            # Look up notes by segment ID or from the dict itself
            seg_notes = seg.get("notes", "")
            if not seg_notes and self._segment_notes_map:
                from nova_research.segmenting.contracts import _compute_segment_id
                seg_id = str(seg.get("id", "") or "") or _compute_segment_id(
                    seg["name"], seg["start_sec"], seg["stop_sec"],
                )
                seg_notes = self._segment_notes_map.get(seg_id, "")

            card.set_segment(
                index=idx,
                name=seg["name"],
                start_sec=seg["start_sec"],
                stop_sec=seg["stop_sec"],
                source=seg.get("source", ""),
                bins_info=bins_info,
                notes=seg_notes,
            )
            card.show()

        while len(self._active_cards) > len(self._segments):
            card = self._active_cards.pop()
            self._cards_layout.removeWidget(card)
            card.hide()
            self._card_pool.append(card)

        # Update count badge and hint
        n = len(self._segments)
        self._count_badge.setText(str(n))
        self._hint_label.setVisible(n == 0 and self._edit_form is None)
        self._btn_clear.setEnabled(n > 0)
        self._update_full_recording_button_state()

    def _update_full_recording_button_state(self) -> None:
        """Enable full-recording scope only when a finite duration is known."""
        duration = float(self._total_duration or 0.0)
        self._btn_full_recording.setEnabled(math.isfinite(duration) and duration >= 1.0)

    def _update_list_warnings(self) -> None:
        warnings = _segment_overlap_warnings(self._segments)
        if not warnings:
            self._warning_label.setVisible(False)
            self._warning_label.setText("")
            return
        text = (
            "Analysis segments overlap. Each segment will be computed "
            "independently, so overlapping samples can contribute to more "
            "than one result. Verify this is intentional: "
            + "; ".join(warnings)
            + "."
        )
        self._warning_label.setText(text)
        self._warning_label.setVisible(True)

    def _acquire_card(self) -> _SegmentCard:
        if self._card_pool:
            return self._card_pool.pop()

        card = _SegmentCard(
            index=0,
            name="",
            start_sec=0.0,
            stop_sec=0.0,
            parent=self._cards_container,
        )
        card.focus_requested.connect(self.segment_focus_requested.emit)
        card.mark_requested.connect(self._on_mark_requested)
        card.edit_requested.connect(self._on_edit_requested)
        card.delete_requested.connect(self._on_delete_requested)
        card.duplicate_requested.connect(self._on_duplicate_requested)
        return card

    def _rebuild_exclusion_cards(self) -> None:
        """Rebuild the analysis exclusion card list."""
        for idx, region in enumerate(self._user_exclusion_regions):
            if idx < len(self._active_exclusion_cards):
                card = self._active_exclusion_cards[idx]
            else:
                card = self._acquire_exclusion_card()
                self._active_exclusion_cards.append(card)
                self._exclusion_cards_layout.addWidget(card)
            card.set_region(
                idx,
                float(region.get("start_sec", 0.0) or 0.0),
                float(region.get("stop_sec", 0.0) or 0.0),
                str(region.get("reason", "") or ""),
                region.get("signal_id"),
            )
            card.show()

        while len(self._active_exclusion_cards) > len(self._user_exclusion_regions):
            card = self._active_exclusion_cards.pop()
            self._exclusion_cards_layout.removeWidget(card)
            card.hide()
            self._exclusion_card_pool.append(card)

        n = len(self._user_exclusion_regions)
        self._exclusion_count_badge.setText(str(n))
        self._exclusion_hint_label.setVisible(n == 0 and self._exclusion_form is None)
        self._btn_clear_exclusions.setEnabled(n > 0)

    def _acquire_exclusion_card(self) -> _ExclusionRegionCard:
        if self._exclusion_card_pool:
            return self._exclusion_card_pool.pop()
        card = _ExclusionRegionCard(
            index=0,
            start_sec=0.0,
            stop_sec=0.0,
            parent=self._exclusion_box,
        )
        card.edit_requested.connect(self._on_exclusion_edit_requested)
        card.delete_requested.connect(self._on_exclusion_delete_requested)
        return card

    # ── Edit form management ────────────────────────────────────────

    def _close_edit_form(self) -> None:
        if self._edit_form is not None:
            self._edit_form._revalidate_timer.stop()
            self._edit_form.hide()
            self._edit_form.deleteLater()
            self._edit_form = None
        self._editing_index = -1

    def _show_edit_form(
        self,
        segment: Optional[Dict[str, Any]] = None,
        is_new: bool = True,
        *,
        editing_index: int = -1,
    ) -> None:
        self._close_edit_form()
        self._editing_index = editing_index
        self._hint_label.setVisible(False)

        self._edit_form = _SegmentEditForm(
            segment=segment,
            is_new=is_new,
            existing_segments=self._segments,
            editing_index=editing_index,
            project_segments=self._project_segments,
            current_session_key=self._current_session_key,
            total_duration=self._total_duration,
            markers=self._markers,
            parent=self._cards_container,
        )
        self._edit_form.saved.connect(self._on_form_saved)
        self._edit_form.cancelled.connect(self._on_form_cancelled)

        # Insert form at top of cards layout (before cards and stretch)
        self._cards_layout.insertWidget(0, self._edit_form)

        # Scroll to top so the form is visible
        self._scroll.verticalScrollBar().setValue(0)

    def _close_exclusion_form(self) -> None:
        if self._exclusion_form is not None:
            self._exclusion_form_slot.removeWidget(self._exclusion_form)
            self._exclusion_form.hide()
            self._exclusion_form.deleteLater()
            self._exclusion_form = None
        self._editing_exclusion_index = -1

    def _show_exclusion_form(
        self,
        region: Optional[Dict[str, Any]] = None,
        is_new: bool = True,
        *,
        editing_index: int = -1,
    ) -> None:
        self._close_exclusion_form()
        self._editing_exclusion_index = editing_index
        self._exclusion_hint_label.setVisible(False)

        self._exclusion_form = _ExclusionRegionEditForm(
            region=region,
            active_signal=self.exclusion_signal_provider(),
            is_new=is_new,
            total_duration=self._total_duration,
            parent=self._exclusion_box,
        )
        self._exclusion_form.saved.connect(self._on_exclusion_form_saved)
        self._exclusion_form.cancelled.connect(self._on_exclusion_form_cancelled)
        self._exclusion_form_slot.addWidget(self._exclusion_form)
        start_field = self._exclusion_form._start_edit
        start_field.setFocus()
        # The nested form lays out first, then the scroll area resizes its body.
        form = self._exclusion_form

        def reveal_exclusion() -> None:
            QTimer.singleShot(0, form, lambda: self._scroll.ensureWidgetVisible(start_field))

        QTimer.singleShot(0, form, reveal_exclusion)

    def _on_add_exclusion_clicked(self) -> None:
        start = 0.0
        stop = 60.0
        if self._segments:
            first = min(self._segments, key=lambda seg: float(seg.get("start_sec", 0.0) or 0.0))
            start = float(first.get("start_sec", 0.0) or 0.0)
            stop = offset_time_seconds(start, 60.0)
            first_stop = float(first.get("stop_sec") or stop)
            if first_stop > start:
                stop = min(first_stop, stop)
        if self._user_exclusion_regions:
            last_stop = max(
                float(region.get("stop_sec", 0.0) or 0.0)
                for region in self._user_exclusion_regions
            )
            if last_stop > start:
                start = last_stop
                stop = offset_time_seconds(start, 60.0)
        if math.isfinite(self._total_duration) and self._total_duration > start:
            stop = min(stop, self._total_duration)
        self._show_exclusion_form(
            {
                "start_sec": start,
                "stop_sec": stop,
                "reason": "",
                "source": "manual",
            }
        )

    def _on_exclusion_edit_requested(self, index: int) -> None:
        if 0 <= index < len(self._user_exclusion_regions):
            self._show_exclusion_form(
                dict(self._user_exclusion_regions[index]),
                is_new=False,
                editing_index=index,
            )

    def _on_exclusion_delete_requested(self, index: int) -> None:
        if 0 <= index < len(self._user_exclusion_regions):
            region = self._user_exclusion_regions[index]
            editing = index == self._editing_exclusion_index
            reply = QMessageBox.question(
                self,
                "Delete Analysis Exclusion",
                "Delete exclusion region "
                f"{_format_time(region['start_sec'], precise=True)} - "
                f"{_format_time(region['stop_sec'], precise=True)}?"
                + (" This will discard the open draft." if editing else ""),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._user_exclusion_regions.pop(index)
                if editing:
                    self._close_exclusion_form()
                elif index < self._editing_exclusion_index:
                    self._editing_exclusion_index -= 1
                self._rebuild_exclusion_cards()
                self.user_exclusion_regions_changed.emit(
                    [dict(region) for region in self._user_exclusion_regions]
                )

    def _on_exclusion_form_saved(self, data: Dict[str, Any]) -> None:
        data["source"] = "manual"
        if (
            self._editing_exclusion_index >= 0
            and self._editing_exclusion_index < len(self._user_exclusion_regions)
        ):
            self._user_exclusion_regions[self._editing_exclusion_index] = data
        else:
            self._user_exclusion_regions.append(data)
        self._close_exclusion_form()
        self._rebuild_exclusion_cards()
        self.user_exclusion_regions_changed.emit(
            [dict(region) for region in self._user_exclusion_regions]
        )

    def _on_exclusion_form_cancelled(self) -> None:
        self._close_exclusion_form()
        self._rebuild_exclusion_cards()

    def _on_clear_exclusions_clicked(self) -> None:
        if not self._user_exclusion_regions:
            return
        reply = QMessageBox.question(
            self,
            "Clear Analysis Exclusions",
            f"Remove all {len(self._user_exclusion_regions)} exclusion region(s)?"
            + (" This will discard the open exclusion draft." if self._exclusion_form is not None else ""),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._user_exclusion_regions.clear()
            self._close_exclusion_form()
            self._rebuild_exclusion_cards()
            self.user_exclusion_regions_changed.emit([])

    def _on_add_clicked(self) -> None:
        # Pre-fill start from stop of the latest segment
        seg_data: Optional[Dict[str, Any]] = None
        if self._segments:
            max_stop = max(s["stop_sec"] for s in self._segments)
            seg_data = {
                "name": "",
                "start_sec": max_stop,
                "stop_sec": offset_time_seconds(max_stop, 300.0),
                "bins": [],
            }
        self._show_edit_form(segment=seg_data)

    def _on_full_recording_clicked(self) -> None:
        """Create an explicit full-recording analysis segment."""
        duration = float(self._total_duration or 0.0)
        if not (math.isfinite(duration) and duration >= 1.0):
            QMessageBox.information(
                self,
                "Recording Duration Unknown",
                "Load a recording with a known duration before using full-recording analysis.",
            )
            return

        if self._segments or self._edit_form is not None:
            reply = QMessageBox.question(
                self,
                "Use Full Recording",
                "Replace the current segment definitions with one explicit "
                f"{self._FULL_RECORDING_NAME} segment?\n\n"
                "Existing analysis exclusion regions are kept."
                + (" This will discard the open segment draft." if self._edit_form is not None else ""),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._segments = [self._full_recording_definition(duration)]
        self._close_edit_form()
        self._rebuild_cards()
        self.segments_changed.emit(list(self._segments))

    def _full_recording_definition(self, duration: float) -> dict[str, Any]:
        return {
            "name": self._FULL_RECORDING_NAME,
            "start_sec": 0.0,
            "stop_sec": math.nextafter(duration, math.inf),
            "source": "manual",
            "bins": [],
            "notes": "Explicit full-recording analysis scope.",
        }

    def _on_mark_requested(self, index: int) -> None:
        if 0 <= index < len(self._segments):
            self.segment_mark_update_requested.emit(index)

    def apply_segment_mark_update(self, index: int, start_sec: float, stop_sec: float) -> None:
        """Open the edit form for segment[index] with times prefilled from a graph drag."""
        if not (0 <= index < len(self._segments)):
            return
        seg = dict(self._segments[index])
        seg["start_sec"] = start_sec
        seg["stop_sec"] = stop_sec
        self._show_edit_form(segment=seg, is_new=False, editing_index=index)

    def _on_edit_requested(self, index: int) -> None:
        if 0 <= index < len(self._segments):
            seg = dict(self._segments[index])
            # Inject notes from the external map if not already in the dict
            if "notes" not in seg and self._segment_notes_map:
                from nova_research.segmenting.contracts import _compute_segment_id
                seg_id = str(seg.get("id", "") or "") or _compute_segment_id(
                    seg["name"], seg["start_sec"], seg["stop_sec"],
                )
                seg["notes"] = self._segment_notes_map.get(seg_id, "")
            self._show_edit_form(segment=seg, is_new=False, editing_index=index)

    def _on_delete_requested(self, index: int) -> None:
        if 0 <= index < len(self._segments):
            seg = self._segments[index]
            editing = index == self._editing_index
            reply = QMessageBox.question(
                self,
                "Delete Segment",
                f"Delete segment '{seg['name']}'?\n"
                f"({_format_time(seg['start_sec'], precise=True)} \u2192 {_format_time(seg['stop_sec'], precise=True)})"
                + (" This will discard the open draft." if editing else ""),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._segments.pop(index)
                if editing:
                    self._close_edit_form()
                elif index < self._editing_index:
                    self._move_segment_draft(-1)
                self._rebuild_cards()
                self.segments_changed.emit(list(self._segments))

    def _move_segment_draft(self, offset: int) -> None:
        # Validation and save must both follow the row when a preceding card changes.
        self._editing_index += offset
        if self._edit_form is not None:
            self._edit_form._editing_index = self._editing_index
            self._edit_form._queue_revalidate()

    def _on_duplicate_requested(self, index: int) -> None:
        if 0 <= index < len(self._segments):
            original = self._segments[index]
            dup = dict(original)
            dup.pop("id", None)
            dup.pop("segment_id", None)
            # Deep-copy mutable nested structures to prevent shared references
            if "bins" in dup:
                dup["bins"] = [dict(b) if isinstance(b, dict) else b for b in dup["bins"]]
            # Inject notes from the external map if not already in the dict
            if "notes" not in dup and self._segment_notes_map:
                from nova_research.segmenting.contracts import _compute_segment_id
                orig_id = str(original.get("id", "") or "") or _compute_segment_id(
                    original["name"], original["start_sec"], original["stop_sec"],
                )
                orig_note = self._segment_notes_map.get(orig_id, "")
                if orig_note:
                    dup["notes"] = orig_note
            dup["name"] = original["name"] + "_copy"
            dup["start_sec"], dup["stop_sec"], fits = _adjacent_duplicate_bounds(
                original,
                self._total_duration,
            )
            dup["source"] = "manual"
            self._segments.insert(index + 1, dup)
            if index < self._editing_index:
                self._move_segment_draft(1)
            self._rebuild_cards()
            self.segments_changed.emit(list(self._segments))
            if not fits:
                # Duplication bypasses the edit form, so nothing else would
                # tell the user the copy does not fit in the recording.
                QMessageBox.warning(
                    self,
                    "Duplicate Extends Past The Recording",
                    f"A copy of '{original['name']}' "
                    f"({dup['stop_sec'] - dup['start_sec']:.1f}s) does not fit "
                    f"before or after the source in this "
                    f"{float(self._total_duration):.1f}s recording. It was "
                    f"placed at {dup['start_sec']:.1f}-{dup['stop_sec']:.1f}s "
                    "and extends past the recording end; adjust it before "
                    "computing segments.",
                )

    def _on_form_saved(self, data: Dict[str, Any]) -> None:
        data["source"] = "manual"

        if self._editing_index >= 0 and self._editing_index < len(self._segments):
            # Update existing
            self._segments[self._editing_index] = data
        else:
            # Add new
            self._segments.append(data)

        self._close_edit_form()
        self._rebuild_cards()
        self.segments_changed.emit(list(self._segments))

    def _on_form_cancelled(self) -> None:
        self._close_edit_form()
        self._rebuild_cards()

    def _on_clear_clicked(self) -> None:
        if not self._segments:
            return
        reply = QMessageBox.question(
            self,
            "Clear All Segments",
            f"Remove all {len(self._segments)} segment(s)?"
            + (" This will discard the open segment draft." if self._edit_form is not None else ""),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._segments.clear()
            self._close_edit_form()
            self._rebuild_cards()
            self.segments_changed.emit(list(self._segments))
