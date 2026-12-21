"""NOVA-style annotations shared by a stack of native-time waveform plots."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from nova_desktop.widgets.plot_regions import (
    position_band_labels,
    update_analysis_bands,
)
from nova_desktop.widgets.segment_layout import segment_rows
from nova_desktop.widgets.trace_display import (
    labelled_marker_items,
    vertical_marker_line_data,
)


class TraceAnnotations:
    """Draw event lines on every plot, keeping their captions on the top trace."""

    def __init__(self, plots):
        self.plots = plots
        self.pen = pg.mkPen((255, 152, 0, 200), style=Qt.PenStyle.DashDotLine)
        self.pools = {}
        self.lines = {}
        self.captions = []
        self.lead = None
        self.displayed = ()
        self.load((), ())
        for plot in plots:
            self.pools[plot] = ([], [])
            line = pg.PlotDataItem(pen=self.pen, connect="finite")
            line.setZValue(4)
            plot.addItem(line, ignoreBounds=True)
            self.lines[plot] = line

    def load(self, events, windows):
        self.times = np.array([event["time_sec"] for event in events])
        self.labels = [event["label"] for event in events]
        self.windows = windows
        self.rows = segment_rows([(w.start_sec, w.stop_sec) for w in windows])
        self.layout = None
        self.selection = None

    def refresh(self):
        visible = tuple(p for p in self.plots if not p.isHidden())
        if not visible:
            return
        for item in self.captions:
            self.lead.removeItem(item)
        self.captions.clear()
        self.lead = visible[0]
        box = self.lead.getViewBox()
        lo, hi = box.viewRange()[0]
        pixel = (hi - lo) / max(box.width(), 1)
        indices = tuple(
            i
            for i, w in enumerate(self.windows)
            if w.start_sec < hi
            and w.stop_sec > lo
            and (
                w.source != "batch"
                or w.duration_sec >= 5 * pixel
                or w == self.selection
            )
        )
        layout = (visible, indices, self.selection)
        # Reuse the graphics pools during pan and zoom. Only positions of
        # captions and the ends of the vertical event lines change every frame.
        if self.layout != layout:
            self.displayed = tuple(self.windows[i] for i in indices)
            for plot in visible:
                bands, labels = self.pools[plot]
                update_analysis_bands(
                    plot,
                    bands,
                    labels,
                    self.displayed,
                    self.rows,
                    indices,
                    self.selection,
                )
                if plot is not self.lead:
                    for label in labels:
                        label.hide()
            self.layout = layout
        bands, labels = self.pools[self.lead]
        position_band_labels(self.lead, bands, labels, len(indices))
        self.lines[self.lead].hide()
        times = self.times[(self.times >= lo) & (self.times <= hi)]
        for plot in visible[1:]:
            curve = self.lines[plot]
            curve.setVisible(bool(times.size))
            if times.size:
                curve.setData(
                    *vertical_marker_line_data(times, *plot.viewRange()[1]),
                    connect="finite",
                )
        for item in labelled_marker_items(
            box, self.times, self.labels, self.pen, reserved=labels
        ):
            if isinstance(item, pg.PlotDataItem):
                item.setZValue(4)
            self.lead.addItem(item, ignoreBounds=True)
            self.captions.append(item)

    def label_at(self, position):
        if self.lead is None:
            return None
        _, labels = self.pools[self.lead]
        for window, label in zip(self.displayed, labels):
            if label.isVisible() and label.sceneBoundingRect().contains(position):
                return window
        return None
