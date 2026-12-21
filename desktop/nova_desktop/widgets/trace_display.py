"""Time-axis, horizontal navigation and marker rendering for recording graphs."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFontMetrics

from nova_desktop.widgets.segment_editor_panel import _format_time
from nova_services.io_service import _parse_region_marker


class RecordingTimeAxis(pg.AxisItem):
    """Keep the native seconds coordinate while formatting ticks as elapsed time."""

    def __init__(self, *args, formatter=_format_time, **kwargs):
        super().__init__(*args, **kwargs)
        self._formatter = formatter
        self._hms = True
        self._tick_label_cache = {}
        self._tick_label_cache_max = 256

    @property
    def hms(self):
        return self._hms

    @hms.setter
    def hms(self, enabled):
        self._hms = enabled
        self._tick_label_cache.clear()
        self.picture = None
        self.update()

    def tickStrings(self, values, scale, spacing):
        if not self._hms:
            return super().tickStrings(values, scale, spacing)
        labels = []
        for value in values:
            seconds = float(value * scale)
            key = round(seconds, 6) if np.isfinite(seconds) else seconds
            label = self._tick_label_cache.pop(key, None)
            if label is None:
                label = self._formatter(seconds)
            self._tick_label_cache[key] = label
            if len(self._tick_label_cache) > self._tick_label_cache_max:
                self._tick_label_cache.pop(next(iter(self._tick_label_cache)))
            labels.append(label)
        return labels


def coerce_view_range_pair(value):
    """Return a finite, strictly increasing view range."""
    try:
        lo, hi = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (lo, hi) if np.isfinite(lo) and np.isfinite(hi) and lo < hi else None


def clamp_x_range_to_data_overlap(x_range, data_extent):
    """Preserve the visible width while keeping some data in view."""
    current = coerce_view_range_pair(x_range)
    if current is None:
        return None
    try:
        data_lo, data_hi = float(data_extent[0]), float(data_extent[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not np.isfinite(data_lo) or not np.isfinite(data_hi) or data_hi < data_lo:
        return None
    lo, hi = current
    span = hi - lo
    if hi < data_lo:
        return data_lo - span, data_lo
    if lo > data_hi:
        return data_hi, data_hi + span
    return current


def next_trace_page(x_range, data_extent, direction):
    """Shift by one visible width and keep the page within the recording."""
    current = coerce_view_range_pair(x_range)
    extent = coerce_view_range_pair(data_extent)
    if current is None or extent is None:
        return None
    lo, hi = current
    data_lo, data_hi = extent
    width = hi - lo
    if width >= data_hi - data_lo:
        target = extent
    else:
        new_lo = min(max(lo + (width if direction >= 0 else -width), data_lo), data_hi - width)
        target = new_lo, new_lo + width
    if abs(target[0] - lo) <= 1e-9 and abs(target[1] - hi) <= 1e-9:
        return None
    return target


def vertical_marker_line_data(positions, y_min, y_max):
    """Batch independent vertical lines without joining consecutive events."""
    x = np.empty(len(positions) * 3, dtype=float)
    y = np.empty_like(x)
    x[0::3] = x[1::3] = positions
    x[2::3] = y[2::3] = np.nan
    y[0::3] = y_min
    y[1::3] = y_max
    return x, y


def marker_groups(positions, labels, regions, x_min, x_max):
    """Keep region starts and distinct point events at their exact source times."""
    starts, stops = {}, {}
    for region in regions:
        name = region["label"].casefold()
        starts.setdefault(region["start"], set()).add(name)
        stops.setdefault(region["stop"], set()).add(name)
    groups = {}
    for x, label in zip(positions, labels):
        if not label or not x_min <= x <= x_max:
            continue
        # A suffix alone (e.g. "Weekend") does not identify a region boundary.
        parsed = _parse_region_marker(label) if x in starts or x in stops else None
        if x in stops and (
            (parsed and parsed[0] == "end" and parsed[1].casefold() in stops[x])
            or label in ("LC Koniec", "EP Koniec")
        ):
            continue
        start = parsed and parsed[0] == "start" and parsed[1].casefold() in starts.get(x, ())
        groups.setdefault(x, {})[label] = 0 if start else 1
    # Reserve space for segment starts before nearby device events on an overview.
    ordered = sorted(groups, key=lambda x: 0 not in groups[x].values())
    return {x: sorted(groups[x], key=groups[x].get) for x in ordered}


def _marker_caption_rect(x, index, width, height, size, occupied, first_side):
    """Place rotated text in screen pixels, independent of the signal units."""
    w, h = size.height(), size.width()
    # Opposite corners first, then the middle and remaining free space.
    levels = (0., 1., .5, .25, .75)
    preferred = levels[index % len(levels)]
    side = -first_side if index % 2 else first_side
    for level in sorted(levels, key=lambda value: abs(value - preferred)):
        for column in range(2):
            for direction in (side, -side):
                centre = x + direction * (2 + w / 2 + column * (w + 1))
                rect = QRectF(centre - w / 2, 3 + (height - h - 6) * level, w, h)
                if rect.left() < 0 or rect.right() > width:
                    continue
                if not any(rect.intersects(other) for other in occupied):
                    return rect
    return None


def labelled_marker_items(view_box, positions, labels, pen, *, regions=(), reserved=()):
    """Draw one line per instant, staggering its captions without shifting time."""
    x_range, y_range = view_box.viewRange()
    x_min, x_max = map(float, x_range)
    y_min, y_max = map(float, y_range)
    width, height = max(float(view_box.width()), 1.), max(float(view_box.height()), 1.)
    dx, dy = max(x_max - x_min, 1e-12) / width, (y_max - y_min) / height
    occupied = [view_box.mapRectFromScene(item.sceneBoundingRect())
                for item in reserved if item is not None and item.isVisible()]
    groups = marker_groups(positions, labels, regions, x_min, x_max)
    for x, captions in groups.items():
        yield pg.PlotDataItem([x, x], [y_min, y_max], pen=pen, connect="finite")
        x_pixel = (x - x_min) / dx
        first_side = 1
        for index, label in enumerate(captions):
            text = pg.TextItem(text=label, color=(255, 163, 30, 240), angle=90, anchor=(1, 0.5),
                               fill=(10, 14, 20, 165))
            if text.boundingRect().width() > height - 6:
                metrics = QFontMetrics(text.textItem.font())
                text.setText(metrics.elidedText(label, Qt.TextElideMode.ElideMiddle, max(1, int(height) - 16)))
            rect = _marker_caption_rect(x_pixel, index, width, height, text.boundingRect(), occupied, first_side)
            if rect is None:
                # Zooming reveals crowded events. All remain in the marker picker.
                continue
            occupied.append(rect)
            if index == 0:
                first_side = 1 if rect.center().x() > x_pixel else -1
            text.setPos(x_min + rect.center().x() * dx, y_max - rect.top() * dy)
            text.setZValue(5)
            yield text
