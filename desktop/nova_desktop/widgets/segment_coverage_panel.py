"""
SegmentCoveragePanel — custom-painted strip chart of segment coverage.
"""

from __future__ import annotations

import math
from html import escape
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, qGray
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_desktop.widgets.segment_layout import segment_rows
from nova_services.qc_review_policy import qc_check_display_name
from nova_services.tier1_annotations import coverage_text

# Colour cycle for segments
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


class _StripChart(QWidget):
    """Low-level painted strip chart."""

    segment_clicked = Signal(int)
    _minimum_height = 58
    _draw_empty_track = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._segments: list[dict[str, Any]] = []
        self._total_duration: float = 1.0
        self._view_start_sec: float = 0.0
        self._view_stop_sec: float = 1.0
        self._has_explicit_view: bool = False
        self._data_left_px: float | None = None
        self._data_right_px: float | None = None
        font = self.font()
        font.setPointSize(9)
        self.setFont(font)
        self._row_height = max(26, self.fontMetrics().height() + 8)
        self._rows: list[tuple[int, int]] = []
        self.setFixedHeight(self._minimum_height)

    def visible_height(self) -> int:
        """Show three readable rows before scrolling, even on a short screen."""
        return min(self.height(), 3 * self._row_height + 4)

    def set_data(
        self,
        segments: list[dict[str, Any]],
        total_duration: float,
    ) -> None:
        """Set segment data.

        Each segment dict must have ``start_sec``, ``stop_sec``, and
        ``label`` keys.
        """
        self._segments = segments
        self._rows = segment_rows([
            (float(seg["start_sec"]), float(seg["stop_sec"])) for seg in segments
        ])
        depth = max((count for _, count in self._rows), default=1)
        self.setFixedHeight(max(self._minimum_height, depth * self._row_height + 4))
        self._total_duration = max(total_duration, 1e-9)
        if not self._has_explicit_view:
            self._view_start_sec = 0.0
            self._view_stop_sec = self._total_duration
        self.update()

    def set_view_window(self, start_sec: float | None, stop_sec: float | None) -> None:
        """Set the time range used for drawing and hit-testing."""
        try:
            start = float(start_sec)
            stop = float(stop_sec)
        except (TypeError, ValueError):
            start, stop = 0.0, self._total_duration
            self._has_explicit_view = False
        else:
            self._has_explicit_view = (
                math.isfinite(start) and math.isfinite(stop) and stop > start
            )
            if not self._has_explicit_view:
                start, stop = 0.0, self._total_duration
        self._view_start_sec = start
        self._view_stop_sec = max(stop, start + 1e-9)
        self.update()

    def set_data_area(
        self,
        left_px: float | None,
        right_px: float | None,
    ) -> None:
        """Set chart-local pixel bounds matching the source plot ViewBox."""
        try:
            left = float(left_px)
            right = float(right_px)
        except (TypeError, ValueError):
            self._data_left_px = None
            self._data_right_px = None
            self.update()
            return
        if not math.isfinite(left) or not math.isfinite(right) or right <= left:
            self._data_left_px = None
            self._data_right_px = None
        else:
            self._data_left_px = left
            self._data_right_px = right
        self.update()

    def _track_geometry(self) -> tuple[float, float]:
        fallback_left = 4.0
        fallback_right = max(float(self.width()) - 4.0, fallback_left + 1.0)
        left = self._data_left_px if self._data_left_px is not None else fallback_left
        right = self._data_right_px if self._data_right_px is not None else fallback_right
        # A clipped source plot still has its original time scale. Let Qt
        # clip the painting instead of compressing it into the visible area.
        return left, max(right - left, 1.0)

    def _visible_window(self) -> tuple[float, float]:
        start = self._view_start_sec if self._has_explicit_view else 0.0
        stop = self._view_stop_sec if self._has_explicit_view else self._total_duration
        if stop <= start:
            stop = start + 1.0
        return start, stop

    def _visible_bars(self):
        """Use identical, uncluttered geometry for drawing and selection."""
        left, width = self._track_geometry()
        view_start, view_stop = self._visible_window()
        scale = width / (view_stop - view_start)
        for idx, (segment, (row, count)) in enumerate(zip(self._segments, self._rows)):
            start = max(float(segment["start_sec"]), view_start)
            stop = min(float(segment["stop_sec"]), view_stop)
            if not start < stop:
                continue
            x0 = left + (start - view_start) * scale
            x1 = left + (stop - view_start) * scale
            # Keep shallow groups visible above the fold if another group
            # needs more rows than fit in the viewport.
            group_height = max(self.visible_height() - 4, count * self._row_height)
            row_height = group_height / count
            yield idx, QRectF(x0, 3 + row * row_height, x1 - x0, row_height - 2)

    def paintEvent(self, event) -> None:
        if not self._segments and not self._draw_empty_track:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        metrics = self.fontMetrics()
        left, width = self._track_geometry()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#444444")))
        painter.drawRoundedRect(QRectF(left, 2, width, self.height() - 4), 3, 3)

        for idx, rect in self._visible_bars():
            colour = _SEGMENT_COLOURS[idx % len(_SEGMENT_COLOURS)]
            painter.setBrush(QBrush(colour))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(rect, 2, 2)
            label = self._segments[idx].get("label", "")
            if rect.width() > 30 and label:
                text_colour = "#111111" if qGray(colour.rgb()) >= 128 else "#ffffff"
                painter.setPen(QPen(QColor(text_colour)))
                text = metrics.elidedText(str(label), Qt.TextElideMode.ElideMiddle, int(rect.width() - 8))
                painter.drawText(rect.adjusted(4, 0, -4, 0), Qt.AlignmentFlag.AlignCenter, text)
        painter.end()

    def _segment_at(self, point: QPointF) -> int | None:
        for idx, rect in self._visible_bars():
            # QRectF.contains includes the right edge, whereas adjacent bins
            # own their starting boundary and exclude their stopping boundary.
            if (rect.left() <= point.x() < rect.right()
                    and rect.top() <= point.y() < rect.bottom()):
                return idx
        return None

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            index = self._segment_at(event.position())
            if index is not None:
                self.segment_clicked.emit(index)


class SegmentOverview(_StripChart):
    """Full recording block with brackets showing the plot's current time range."""

    _minimum_height = 30
    _draw_empty_track = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._row_height = min(self._row_height, 30)
        self._viewport: tuple[float, float] | None = None
        self.setMouseTracking(True)

    def set_overview(
        self, segments: list[dict[str, Any]], offset: float, duration: float,
    ) -> None:
        """Use absolute recording seconds for bars, hover and the visible viewport."""
        stop = offset + duration
        if not math.isfinite(offset) or not math.isfinite(stop) or stop <= offset:
            raise ValueError("A recording block needs a finite offset and positive duration.")
        self._viewport = None
        self.setToolTip("")
        self.unsetCursor()
        self.set_view_window(offset, stop)
        self.set_data(segments, duration)

    def set_viewport(self, start: float, stop: float) -> None:
        """Clip the indicator to this block, keeping the overview scale fixed."""
        lo, hi = self._visible_window()
        start, stop = max(start, lo), min(stop, hi)
        bounds = (start, stop) if stop > start else None
        if bounds != self._viewport:
            self._viewport = bounds
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self._viewport is None:
            return
        left, width = self._track_geometry()
        lo, hi = self._visible_window()
        scale = width / (hi - lo)
        x0, x1 = (left + (t - lo) * scale for t in self._viewport)
        brackets = QPainterPath()
        for edge, tip in ((1.5, 6), (self.height() - 1.5, self.height() - 6)):
            brackets.moveTo(x0, tip)
            brackets.lineTo(x0, edge)
            brackets.lineTo(x1, edge)
            brackets.lineTo(x1, tip)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.strokePath(brackets, QPen(QColor(13, 26, 38, 210), 3))
        painter.strokePath(brackets, QPen(QColor("#edf7ff"), 1.5))
        painter.end()

    def mouseMoveEvent(self, event) -> None:
        point = event.position()
        index = self._segment_at(point)
        left, width = self._track_geometry()
        lo, hi = self._visible_window()
        if not left <= point.x() < left + width:
            self.unsetCursor()
            self.setToolTip("")
            return
        time = lo + (point.x() - left) * (hi - lo) / width
        text = f"{time:.6f}".rstrip("0").rstrip(".") + " s"
        if index is None:
            self.unsetCursor()
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            segment = self._segments[index]
            detail = segment.get("tooltip") or (
                f"{segment.get('label', '')} [{segment['start_sec']}, {segment['stop_sec']}) s"
            )
            text = f"{detail}\n{text}"
        self.setToolTip("<qt>" + escape(text).replace("\n", "<br>") + "</qt>")


class SegmentCoveragePanel(QWidget):
    """Strip-chart panel showing segment bars on a time axis."""

    segment_clicked = Signal(int)
    inspect_samples_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        title = QLabel("Segment Coverage")
        title.setStyleSheet("color: #4a9eff; font-weight: bold;")
        heading = QHBoxLayout()
        heading.addWidget(title)
        heading.addStretch()
        self._inspect_button = QPushButton("Inspect samples")
        self._inspect_button.clicked.connect(self.inspect_samples_requested.emit)
        self._inspect_button.hide()
        heading.addWidget(self._inspect_button)
        layout.addLayout(heading)

        self._hint_label = QLabel("No analysis segments defined")
        self._hint_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self._hint_label)

        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        self._status_label.setTextFormat(Qt.TextFormat.PlainText)
        self._status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._status_label.setVisible(False)
        self._status_label.setStyleSheet("color: #888888; font-size: 11px;")
        layout.addWidget(self._status_label)

        self._chart = _StripChart()
        self._chart.segment_clicked.connect(self.segment_clicked)
        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidgetResizable(True)
        self._scroll.setWidget(self._chart)
        self._scroll.setFixedHeight(self._chart.visible_height())
        layout.addWidget(self._scroll)

        apply_tooltip(self._chart, "Shows segments in the same time range as the plot",
                      "Overlapping segments use separate rows. Click a bar to select it. "
                      "Scroll vertically to see additional rows.")
        apply_tooltip(self._hint_label, "Shows how to define segments when none are loaded yet")

    # ── public API ──────────────────────────────────────────────────

    def set_segments(
        self,
        segments: list[dict[str, Any]],
        total_duration: float,
    ) -> None:
        self._chart.set_data(segments, total_duration)
        self._scroll.setFixedHeight(self._chart.visible_height())
        self._scroll.verticalScrollBar().setValue(0)
        self._hint_label.setVisible(not segments)

    def set_view_window(self, start_sec: float | None, stop_sec: float | None) -> None:
        self._chart.set_view_window(start_sec, stop_sec)

    def set_data_area(
        self,
        left_px: float | None,
        right_px: float | None,
    ) -> None:
        self._chart.set_data_area(left_px, right_px)

    def chart_widget(self) -> QWidget:
        return self._chart

    def set_status_message(
        self, message: str | None, *, warning: bool = False, inspectable: bool = False,
    ) -> None:
        text = str(message or "").strip()
        self._inspect_button.setVisible(inspectable)
        self._status_label.setVisible(bool(text))
        self._status_label.setText(text)
        colour = "#ffd166" if warning else "#cccccc"
        self._status_label.setStyleSheet(f"color: {colour}; font-size: 11px;")

    def clear(self) -> None:
        self.set_segments([], 1.0)
        self._chart.set_view_window(None, None)
        self._chart.set_data_area(None, None)
        self.set_status_message(None)


def segment_review_text(
    segment_name: str,
    signal_id: str,
    stats: dict | None,
    unit: str,
    qc: dict | None,
    *,
    segments_stale: bool,
    qc_stale: bool,
    local_processing: bool,
    transferred_review: bool = False,
) -> str:
    """Describe the selected result and the QC evidence on its native axis."""
    heading = f"{segment_name} · {signal_id}"
    if stats and all(key in stats for key in ("n_valid", "n_total", "n_excluded", "n_missing_anchor")):
        mean = stats.get("mean")
        mean_text = (
            f"mean {mean:.6g} {unit}".rstrip()
            if isinstance(mean, (float, int)) and math.isfinite(mean)
            else "mean unavailable"
        )
        result = (
            f"{stats['n_valid']:,} of {stats['n_total']:,} samples included"
            f" · {stats['n_excluded']:,} excluded · {stats['n_missing_anchor']:,} missing · {mean_text}"
        )
    elif segments_stale:
        result = "Segment statistics are stale."
    else:
        result = "No current segment statistics."
    if local_processing:
        detail = "This result uses segment-local processing."
    elif transferred_review:
        detail = "Using reviewed Finapres samples (MAD and manual corrections). F6 applies study QC."
    elif qc_stale:
        detail = "QC evidence is stale."
    elif qc is None:
        detail = "QC evidence unavailable for this signal and segment."
    else:
        hits = sorted(
            ((count, name) for name, count in qc.get("flagged_by_check", {}).items() if count),
            key=lambda item: (-item[0], item[1]),
        )
        detail = f"QC flagged {qc['n_flagged']:,} of {qc['n_total']:,}"
        if hits:
            rules = ", ".join(f"{qc_check_display_name(name)} {count:,}" for count, name in hits)
            detail += f" · {rules}"
            if len(hits) > 1:
                detail += " (rules can overlap)"
        elif qc["n_flagged"]:
            detail += " · Rule details unavailable"
    prior = coverage_text(stats or {})
    if stats and stats.get("original_mean") is not None:
        result += f" · original mean {stats['original_mean']:.6g}"
    if stats and stats.get("review_notes"):
        detail += f"\nReview · {stats['review_notes']}"
    if prior:
        result = f"{prior} across the recording.\nSegment · {result}"
        if stats.get("recording_interval_review"):
            detail += f" · Review {stats['recording_interval_review']}"
    return f"{heading} · {result}\n{detail}"
