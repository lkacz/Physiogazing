"""Detector bounds on the native time trace."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF
from PySide6.QtGui import QPainterPath, QPolygonF
from PySide6.QtWidgets import QGraphicsPathItem

from nova_services.tier1_decimate import build_plot_series_from_indices

ENVELOPE_PEN = pg.mkPen(color=(170, 180, 190, 95), width=1)
ENVELOPE_BRUSH = pg.mkBrush(150, 170, 190, 58)


def build_envelope_fill_path(x_values, upper_values, lower_values) -> QPainterPath:
    """Build one fill polygon per finite run, keeping breaks visible."""
    x = np.asarray(x_values, dtype=float).reshape(-1)
    upper = np.asarray(upper_values, dtype=float).reshape(-1)
    lower = np.asarray(lower_values, dtype=float).reshape(-1)
    size = min(len(x), len(upper), len(lower))
    path = QPainterPath()
    if size <= 1:
        return path
    finite = np.isfinite(x[:size]) & np.isfinite(upper[:size]) & np.isfinite(lower[:size])
    indices = np.flatnonzero(finite)
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    for run in np.split(indices, breaks):
        if run.size <= 1:
            continue
        polygon = QPolygonF()
        for index in run:
            polygon.append(QPointF(float(x[index]), float(upper[index])))
        for index in run[::-1]:
            polygon.append(QPointF(float(x[index]), float(lower[index])))
        path.addPolygon(polygon)
        path.closeSubpath()
    return path


class DetectionEnvelopeOverlay:
    def __init__(self, plot, *, ignore_bounds=True, fill_z=-3, line_z=-2,
                 label=None, pen=ENVELOPE_PEN, brush=ENVELOPE_BRUSH):
        # A single legend swatch controls both limits and the shaded area.
        self.upper = pg.PlotDataItem([], [], pen=pen, connect="finite", name=label)
        self.lower = pg.PlotDataItem([], [], pen=pen, connect="finite")
        self.fill = QGraphicsPathItem()
        self.fill.setPen(pg.mkPen(None))
        self.fill.setBrush(brush)
        self.items = (self.fill, self.lower, self.upper)
        for item, layer in ((self.upper, line_z), (self.lower, line_z), (self.fill, fill_z)):
            item.setZValue(layer)
            # The curves already span the fill. An empty QGraphicsPathItem
            # otherwise pulls both axes to zero on unassessed signals.
            plot.addItem(item, ignoreBounds=ignore_bounds or item is self.fill)

    def set_bounds(self, time, envelope, run_starts):
        if envelope is None:
            self.upper.clear()
            self.lower.clear()
            self.fill.setPath(QPainterPath())
            return
        x, upper = build_plot_series_from_indices(time, envelope["upper"], None, run_starts=run_starts)
        _, lower = build_plot_series_from_indices(time, envelope["lower"], None, run_starts=run_starts)
        self.upper.setData(x, upper)
        self.lower.setData(x, lower)
        self.fill.setPath(build_envelope_fill_path(x, upper, lower))
