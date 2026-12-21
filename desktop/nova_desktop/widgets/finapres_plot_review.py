"""Point, range, and lasso editing for the Finapres trace."""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from nova_services.finapres_processing import finapres_filled_mask
from nova_services.interpolation import signal_clock_breaks
from nova_services.trace_selection import (
    nearest_trace_sample,
    points_in_polygon,
    trace_range_indices,
)


class FinapresPlotReviewTools(QWidget):
    """Hold only transient plot selections and request edits on native indices."""

    corrections_requested = Signal(str, object, str)
    sample_requested = Signal(int)
    message = Signal(str)
    selection_changed = Signal(object)

    def __init__(self, plot, *, layer_enabled=None):
        super().__init__()
        self.plot = plot
        self._layer_enabled = layer_enabled or (lambda name: name in {"Original", "Processed"})
        self._bounds = (0, None)
        self._segment = None
        self._signal = None
        self._run_bounds = np.array([0], dtype=int)
        self._editable = False
        self._marking = False
        self._range = None
        self._lasso = []
        self._lasso_line = pg.PlotDataItem(
            pen=pg.mkPen(color=(255, 75, 75, 210), width=2, style=Qt.PenStyle.DashLine),
        )
        self._lasso_line.setZValue(20)
        self.plot.addItem(self._lasso_line, ignoreBounds=True)
        self._lasso_line.hide()

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Trace"))
        self.mode = QComboBox()
        self.mode.setAccessibleName("Trace editing mode")
        for key, text, tip in (
            ("inspect", "Inspect", "Click the trace to inspect a sample."),
            ("point", "Point edit", "Click a plotted sample to toggle exclusion."),
            ("range", "Range edit", "Click to place a range, then drag its handles and apply."),
            ("lasso", "Lasso edit", "Click vertices, then apply or double-click to close the polygon."),
        ):
            self.mode.addItem(text, key)
            self.mode.setItemData(self.mode.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        row.addWidget(self.mode)
        self.apply_button = QPushButton("Apply selection")
        self.apply_button.setToolTip("Toggle inclusion for the selected samples in one edit.")
        self.apply_button.clicked.connect(self.apply_selection)
        row.addWidget(self.apply_button)
        self.clear_button = QPushButton("Clear selection")
        self.clear_button.clicked.connect(self.clear_selection)
        row.addWidget(self.clear_button)
        self.selection_summary = QLabel()
        row.addWidget(self.selection_summary, 1)

        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self.plot)
        self._escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._escape.activated.connect(self.clear_selection)
        self._refresh_controls()

    def set_signal(self, signal, *, editable=False):
        editable = bool(editable and signal is not None and signal.y_cleaned is not None)
        previous_id = self._signal.signal_id if self._signal is not None else None
        next_id = signal.signal_id if signal is not None else None
        if editable and (self._signal is not signal or not self._editable):
            breaks = signal_clock_breaks(signal)
            missing = ~np.isfinite(signal.y_original)
            if signal.structural_missing_mask is not None:
                missing |= signal.structural_missing_mask
            breaks |= missing[:-1] | missing[1:]
            self._run_bounds = np.r_[0, np.flatnonzero(breaks) + 1, len(signal)]
        self._signal = signal
        self._editable = editable
        if previous_id != next_id or not editable:
            self.clear_selection()
        self._refresh_controls()

    def set_segment_marking(self, marking):
        self._marking = marking
        if marking:
            self.clear_selection()
        self._refresh_controls()

    def set_sample_bounds(self, lo, hi, *, segment=None):
        if self._bounds != (lo, hi) or self._segment != segment:
            self._bounds = (lo, hi)
            self._segment = segment
            self.clear_selection()

    def has_pending_selection(self):
        return self._range is not None or bool(self._lasso)

    def reset_to_inspect(self):
        self.clear_selection()
        self.mode.setCurrentIndex(self.mode.findData("inspect"))

    def refresh_layers(self):
        if self.has_pending_selection():
            self._refresh_controls()

    def _mode_changed(self):
        self.clear_selection()
        tip = self.mode.currentData(Qt.ItemDataRole.ToolTipRole)
        self.mode.setToolTip(tip or "")
        self.message.emit(tip or "")

    def _refresh_controls(self):
        available = self._editable and not self._marking
        self.mode.setEnabled(available)
        if not available:
            self.mode.setToolTip("Apply MAD and fill before editing." if not self._editable else "Finish segment marking first.")
        else:
            self.mode.setToolTip(self.mode.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        active = self.has_pending_selection()
        ready = self._range is not None or len(self._lasso) >= 3
        self.apply_button.setEnabled(available and ready)
        self.clear_button.setEnabled(available and active)
        self._escape.setEnabled(available and active)
        if ready and available:
            indices = self._selected_indices()
            self.selection_summary.setText(f"{len(indices)} samples")
            self.selection_changed.emit(indices)
        else:
            self.selection_summary.clear()
            self.selection_changed.emit(None)

    def _trace(self, lo, hi):
        """Return every displayed coordinate with its native sample index."""
        signal = self._signal
        raw = signal.y_original[lo:hi]
        reviewed = signal.y_cleaned[lo:hi]
        editable = np.isfinite(raw)
        if signal.structural_missing_mask is not None:
            editable &= ~signal.structural_missing_mask[lo:hi]

        enabled = self._layer_enabled
        raw_visible, cleaned_visible = enabled("Original"), enabled("Processed")
        original = np.full(raw.shape, raw_visible, dtype=bool)
        processed = np.full(raw.shape, cleaned_visible, dtype=bool)
        if not (raw_visible and cleaned_visible):
            if enabled("MAD flags") and signal.detection_outlier_flags is not None:
                original |= signal.detection_outlier_flags[lo:hi]
            if enabled("Excluded") and signal.outlier_flags is not None:
                original |= signal.outlier_flags[lo:hi]
            if enabled("Filled"):
                processed |= finapres_filled_mask(signal)[lo:hi]
            if enabled("Manual edit"):
                edits = signal.metadata.get("finapres_processing", {}).get("edits", {})
                manual = np.zeros(len(signal), dtype=bool)
                manual[np.fromiter(edits, dtype=int)] = True
                processed |= manual[lo:hi]
                original |= manual[lo:hi] & ~np.isfinite(reviewed)

        # A replacement or fill can have two visible coordinates. Use either
        # for hit testing, then collapse duplicates before applying an edit.
        original &= editable
        processed &= editable & np.isfinite(reviewed) & (~original | (raw != reviewed))
        native = lo + np.concatenate((np.flatnonzero(original), np.flatnonzero(processed)))
        return signal.x_time_sec[native], np.concatenate((raw[original], reviewed[processed])), native

    def handle_plot_clicked(self, event):
        """Return True when the click belonged to an explicitly armed editing tool."""
        mode = self.mode.currentData()
        if mode == "inspect" or not self._editable or self._marking:
            return False
        if event.button() != Qt.MouseButton.LeftButton:
            return False
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            return False
        view_box = self.plot.getViewBox()
        scene_pos = event.scenePos()
        if not view_box.sceneBoundingRect().contains(scene_pos):
            return False
        view_pos = view_box.mapSceneToView(scene_pos)
        self._click(view_pos.x(), view_pos.y(), double=event.double())
        event.accept()
        return True

    def _point_run(self, x):
        """Find the acquisition run under the pointer, allowing pixel rounding."""
        clock = self._signal.x_time_sec
        if not len(clock):
            return None
        i = int(clock.searchsorted(x))
        if i and (i == len(clock) or x - clock[i - 1] <= clock[i] - x):
            i -= 1
        run = self._run_bounds.searchsorted(i, side="right")
        lo, hi = self._run_bounds[run - 1:run + 1]
        half_pixel = abs(self.plot.getViewBox().viewPixelSize()[0]) / 2
        if clock[lo] - half_pixel <= x <= clock[hi - 1] + half_pixel:
            return lo, hi
        return None

    def _click(self, x, y, *, double=False):
        mode = self.mode.currentData()
        if mode == "point":
            segment = self._segment
            outside = "Select a sample inside the focused interval or choose Show whole session."
            if segment is not None and not segment.start_sec <= x < segment.stop_sec:
                self.message.emit(outside)
                return
            # Resolve the closest displayed beat before testing scope. A click
            # near an endpoint must not snap back to a different in-scope beat.
            view = self.plot.viewRange()
            (left, right), (bottom, top) = view
            clock = self._signal.x_time_sec
            run = self._point_run(x)
            if run is None:
                self.message.emit("No recorded sample here. Select a beat on the trace.")
                return
            times, values, native = self._trace(
                max(run[0], clock.searchsorted(left)), min(run[1], clock.searchsorted(right, side="right")),
            )
            visible = (values >= bottom) & (values <= top)
            hit = nearest_trace_sample(times, values, visible, x, y, view)
            if hit is None:
                return
            index = int(native[hit])
            lo, hi = self._bounds
            if index < lo or (hi is not None and index >= hi):
                self.message.emit(outside)
                return
            self.sample_requested.emit(index)
            self.corrections_requested.emit(self._signal.signal_id, [index], "toggle")
        elif mode == "range":
            self._place_range(x)
        elif mode == "lasso":
            if len(self._lasso) >= 3 and (double or self._near_lasso_start(x, y)):
                self.apply_selection()
            else:
                self._lasso.append((x, y))
                points = np.asarray([*self._lasso, self._lasso[0]])
                self._lasso_line.setData(x=points[:, 0], y=points[:, 1])
                self._lasso_line.setVisible(len(self._lasso) >= 2)
                self._refresh_controls()

    def _near_lasso_start(self, x, y):
        first_x, first_y = self._lasso[0]
        (left, right), (bottom, top) = self.plot.viewRange()
        dx = (x - first_x) / max(right - left, 1e-10)
        dy = (y - first_y) / max(top - bottom, 1e-10)
        return dx ** 2 + dy ** 2 < 0.02 ** 2

    def _place_range(self, x):
        self.clear_selection()
        times = self._signal.x_time_sec
        left, right = self.plot.viewRange()[0]
        span = float(times[-1] - times[0])
        spacing = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
        half_width = 0.5 * max(spacing, 0.05 * min(span, right - left))
        self._range = pg.LinearRegionItem(
            values=(x - half_width, x + half_width),
            movable=True, brush=pg.mkBrush(255, 62, 62, 55),
        )
        self._range.setZValue(20)
        self._range.sigRegionChanged.connect(self._refresh_controls)
        self.plot.addItem(self._range, ignoreBounds=True)
        self._refresh_controls()

    def _selected_indices(self):
        times, values, native = self._trace(*self._bounds)
        if self._range is not None:
            selected = trace_range_indices(times, np.isfinite(values), *self._range.getRegion())
        else:
            polygon = np.asarray(self._lasso)
            selected = points_in_polygon(times, values, polygon[:, 0], polygon[:, 1])
        return np.unique(native[selected])

    def apply_selection(self):
        if not self._editable or self._marking or not self.apply_button.isEnabled():
            return
        indices = self._selected_indices()
        self.clear_selection()
        if indices.size:
            self.corrections_requested.emit(self._signal.signal_id, indices, "toggle")
        else:
            self.message.emit("No editable samples in the selection.")

    def clear_selection(self):
        if self._range is not None:
            region, self._range = self._range, None
            self.plot.removeItem(region)
        self._lasso.clear()
        self._lasso_line.hide()
        self._refresh_controls()
