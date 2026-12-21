"""Shared waveform bands and drag selection for analysis windows."""

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QRectF, Qt
from PySide6.QtGui import QFontMetrics, QPainterPath

from nova_desktop.widgets.segment_layout import segment_spans

SEGMENT_COLOURS = (
    (74, 158, 255, 18),
    (76, 175, 80, 18),
    (255, 152, 0, 18),
    (171, 71, 188, 18),
    (38, 166, 154, 18),
    (239, 83, 80, 18),
    (92, 107, 192, 18),
    (141, 110, 99, 18),
)


def viewport_plot_position(plot, event, *, allow_outside=False):
    """Map a viewport event to the plotted coordinates."""
    pos = event.position() if hasattr(event, "position") else event.pos()
    view_pos = pos.toPoint() if hasattr(pos, "toPoint") else pos
    scene_pos = plot.mapToScene(view_pos)
    box = plot.getViewBox()
    if not allow_outside and not box.sceneBoundingRect().contains(scene_pos):
        return None
    point = box.mapSceneToView(scene_pos)
    return float(point.x()), float(point.y()), view_pos


class PlotRangeMarker:
    """Paint one temporary range and deliver the selected interval on release."""

    def __init__(self, plot, map_x, finish, cancel):
        self.plot = plot
        self._map_x = map_x
        self._finish = finish
        self._cancel = cancel
        self._start = self._last = None
        self.preview = None
        self._exclusion = False

    def arm(self, *, exclusion=False):
        self.clear()
        self._exclusion = exclusion

    def clear(self):
        self._start = self._last = None
        if self.preview is not None:
            self.preview.hide()

    def handle_event(self, event):
        """Receive events only while the host has armed the range marker."""
        kind = event.type()
        if kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
            self._cancel()
        elif kind == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.RightButton:
                self._cancel()
            elif event.button() != Qt.MouseButton.LeftButton:
                return False
            else:
                start = self._map_x(event, False)
                if start is None:
                    return False
                self._start = self._last = start
                self._update_preview(start, start)
        elif kind == QEvent.Type.MouseMove:
            if self._start is not None and event.buttons() & Qt.MouseButton.LeftButton:
                latest = self._map_x(event, True)
                if latest is not None:
                    self._last = latest
                    self._update_preview(self._start, latest)
        elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            if self._start is not None:
                end = self._map_x(event, True)
                self._finish(*sorted((self._start, self._last if end is None else end)))
        else:
            return False
        event.accept()
        return True

    def _update_preview(self, start, stop):
        low, high = sorted((start, stop))
        colour = (239, 83, 80) if self._exclusion else SEGMENT_COLOURS[0][:3]
        brush = pg.mkBrush(*colour, 55)
        pen = pg.mkPen((*colour, 180), width=1)
        if self.preview is None:
            self.preview = pg.LinearRegionItem(movable=False, brush=brush, pen=pen)
            self.preview.setZValue(30)
            self.plot.addItem(self.preview, ignoreBounds=True)
        else:
            self.preview.setBrush(brush)
            for line in self.preview.lines:
                line.setPen(pen)
        self.preview.setRegion((low, max(high, low + 1e-6)))
        self.preview.show()


class SegmentBand(pg.LinearRegionItem):
    """A single segment whose height follows the number of concurrent windows."""

    sections = ()
    caption = ""

    def set_sections(self, sections):
        if self.sections == sections:
            return
        self.prepareGeometryChange()
        self.sections = sections
        # A constant-height band can use the native region drawing path.
        self.setSpan(min(s[2] for s in sections), max(s[3] for s in sections))
        self.lines[0].setSpan(*sections[0][2:])
        self.lines[1].setSpan(*sections[-1][2:])
        self.update()

    def shape(self):
        if len(self.sections) <= 1:
            return super().shape()
        # Use the same path for hover tooltips and painting. Plot coordinates
        # increase upwards, so the low end of the range is QRectF.top().
        view = self.viewRect()
        path = QPainterPath()
        for start, stop, lower, upper in self.sections:
            path.addRect(QRectF(
                start, view.top() + lower * view.height(),
                stop - start, (upper - lower) * view.height(),
            ))
        return path

    def paint(self, painter, *args):
        if len(self.sections) <= 1:
            return super().paint(painter, *args)
        painter.fillPath(self.shape(), self.currentBrush)

    def place_label(self, label, box, legend):
        """Keep even multi-line statistics inside one visible piece of this band."""
        (left, right), (bottom, top) = box.viewRange()
        start, stop, lower, upper = max(
            ((max(a, left), min(b, right), lo, hi) for a, b, lo, hi in self.sections),
            key=lambda part: part[1] - part[0],
        )
        width = (stop - start) * box.width() / max(right - left, 1e-12)
        height = (upper - lower) * box.height()
        if width < 30 or height < 12:
            label.hide()
            return
        x = (start + stop) / 2
        y = bottom + (top - bottom) * upper
        label.setPos(x, y)
        label.setText(self.caption)
        if legend is not None and legend.isVisible():
            rect = legend.sceneBoundingRect()
            # TextItem updates its scene transform on paint. Use the new
            # top-centre anchor even on the first frame after a signal change.
            target = box.mapViewToScene(label.pos())
            caption = label.boundingRect()
            caption.moveLeft(target.x() - caption.width() / 2)
            caption.moveTop(target.y())
            if rect.intersects(caption):
                height -= rect.bottom() + 4 - target.y()
                target.setY(rect.bottom() + 4)
                label.setPos(box.mapSceneToView(target))
        if label.boundingRect().width() > width or label.boundingRect().height() > height:
            # Keep full details in the tooltip when only a name will fit.
            title = self.caption.partition("\n")[0]
            metrics = QFontMetrics(label.textItem.font())
            label.setText(metrics.elidedText(title, Qt.TextElideMode.ElideMiddle, int(width - 10)))
        label.setVisible(label.boundingRect().height() <= height)


def stack_segment_bands(bands, windows, rows=None):
    """Keep the original pool indices, including channels clipped by a delay."""
    bounds = [(w.start_sec, w.stop_sec) if w is not None else (0, 0) for w in windows]
    for band, sections in zip(bands, segment_spans(bounds, rows)):
        if sections:
            band.set_sections(sections)


def grow_analysis_band_pool(plot, bands, labels, count, *, exclusions=False, ignore_bounds=True):
    """Create reusable regions and labels only when the pool has to grow."""
    if count <= len(bands):
        return
    if exclusions:
        brush = pg.mkBrush(239, 83, 80, 34)
        pen = pg.mkPen((255, 82, 82, 210), width=1.4, style=Qt.PenStyle.DashLine)
        anchor, band_z, label_z = (0.5, 1.0), -10, 12
    else:
        brush = pg.mkBrush(0, 0, 0, 0)
        pen = pg.mkPen((100, 100, 100, 50), width=1, style=Qt.PenStyle.DotLine)
        anchor, band_z, label_z = (0.5, 0), -20, 10
    region_type = pg.LinearRegionItem if exclusions else SegmentBand
    for _ in range(count - len(bands)):
        band = region_type(values=(0, 1), movable=False, brush=brush, pen=pen)
        if exclusions:
            for line in band.lines:
                line.setPen(pen)
        band.setZValue(band_z)
        band.setVisible(False)
        plot.addItem(band, ignoreBounds=ignore_bounds)
        bands.append(band)
        fill = None if exclusions else (10, 14, 20, 178)
        label = pg.TextItem(text="", color=(0, 0, 0, 0), anchor=anchor, fill=fill)
        label.setZValue(label_z)
        label.setVisible(False)
        plot.addItem(label, ignoreBounds=ignore_bounds)
        labels.append(label)


def update_analysis_bands(plot, bands, labels, windows, rows, indices, selection):
    """Draw the visible windows using stable colours and overlap rows across traces."""
    grow_analysis_band_pool(plot, bands, labels, len(indices))
    stack_segment_bands(bands, windows, [rows[i] for i in indices])
    for slot, index in enumerate(indices):
        window = windows[slot]
        colour = SEGMENT_COLOURS[index % len(SEGMENT_COLOURS)]
        band, label = bands[slot], labels[slot]
        band.setRegion((window.start_sec, window.stop_sec))
        selected = window == selection
        band.setBrush(pg.mkBrush(*colour[:3], 46 if selected else colour[3]))
        edge = pg.mkPen((*colour[:3], 185 if selected else 85), style=Qt.PenStyle.DotLine)
        for line in band.lines:
            line.setPen(edge)
        tooltip = f"{window.name} [{window.start_sec:.12g}, {window.stop_sec:.12g}) s"
        band.setToolTip(tooltip)
        band.show()
        band.caption = window.name
        label.setColor(colour[:3])
        label.setToolTip(f"{tooltip}\nClick the label to focus this interval.")
    hide_unused_bands(bands, labels, len(indices))


def update_exclusion_bands(plot, bands, labels, exclusions, *, ignore_bounds=True):
    grow_analysis_band_pool(
        plot, bands, labels, len(exclusions), exclusions=True, ignore_bounds=ignore_bounds,
    )
    for idx, (start, stop, reason) in enumerate(exclusions):
        tooltip = f"Analysis exclusion: {start:.3f} - {stop:.3f} s ({stop - start:.3g} s)"
        if reason:
            tooltip += f"\nReason: {reason}"
        band, label = bands[idx], labels[idx]
        band.setRegion((start, stop))
        band.setToolTip(tooltip)
        band.setVisible(True)
        short_reason = reason if len(reason) <= 18 else reason[:16] + "…"
        label.setText(f"Excluded\n({short_reason})" if reason else "Excluded")
        label.setColor((255, 82, 82, 210))
        label.setToolTip(tooltip)
        label.setVisible(True)
    hide_unused_bands(bands, labels, len(exclusions))


def hide_unused_bands(bands, labels, used):
    for band, label in zip(bands[used:], labels[used:]):
        band.setVisible(False)
        label.setVisible(False)


def position_band_labels(plot, bands, labels, count, *, at_top=True):
    """Keep segment captions inside their bands and exclusion captions at the bottom."""
    try:
        box = plot.getViewBox()
        (left, right), (bottom, top) = box.viewRange()
        plot_width = float(box.sceneBoundingRect().width())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return
    centers = {}
    for index, band in enumerate(bands[:count]):
        if band.isVisible():
            start, stop = band.getRegion()
            if stop > left and start < right:
                centers[index] = (max(start, left) + min(stop, right)) / 2
    dense = len(centers) > max(int(plot_width // 80), 1)
    for index, label in enumerate(labels[:count]):
        if index not in centers:
            label.setVisible(False)
        elif isinstance(bands[index], SegmentBand) and bands[index].sections:
            bands[index].place_label(label, box, plot.plotItem.legend)
        elif dense:
            label.setVisible(False)
        else:
            label.setVisible(True)
            label.setPos(centers[index], top if at_top else bottom)
