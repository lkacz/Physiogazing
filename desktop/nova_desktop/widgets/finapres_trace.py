"""Navigation and region marking on the single-session native-time trace."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.widgets.plot_regions import (
    PlotRangeMarker,
    position_band_labels,
    update_analysis_bands,
    update_exclusion_bands,
    viewport_plot_position,
)
from nova_desktop.widgets.segment_editor_panel import _format_time, _TimeEdit
from nova_desktop.widgets.segment_layout import segment_rows
from nova_desktop.widgets.trace_display import (
    clamp_x_range_to_data_overlap,
    labelled_marker_items,
    next_trace_page,
    vertical_marker_line_data,
)
from nova_research.segmenting.parsing import parse_time_value
from nova_services.finapres_means import finapres_time_intervals, finapres_time_mean
from nova_services.finapres_processing import finapres_filled_mask, finapres_signal_unit
from nova_services.interpolation import signal_clock_breaks
from nova_services.segments import SegmentDef, compute_segment_masks
from nova_services.user_exclusions import normalise_user_exclusion_regions


class FinapresTraceTools(QWidget):
    """Controls shared by the signal trace, block editor and Poincaré navigation."""

    sample_requested = Signal(int)  # zero-based index on the active signal
    sample_missed = Signal(float)
    range_marked = Signal(float, float)
    mark_cancelled = Signal()
    mark_requested = Signal(str)
    layer_changed = Signal(str, bool)

    def __init__(self, plot):
        super().__init__()
        self.plot = plot
        self._signal = None
        self._sample = 0
        self._selection_indices = None
        self._breaks = np.array([], dtype=bool)
        self._segment = None
        self._windows = ()
        self._window_bounds = np.empty((0, 2))
        self._window_rows = []
        self._bin_windows = np.array([], dtype=bool)
        self._segment_bands = []
        self._segment_labels = []
        self._displayed_windows = ()
        self._band_stats = {}
        self._time_intervals = None
        self._exclusions = []
        self._exclusion_labels = []
        self._exclusion_definitions = ()
        self._marking = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        layout.addLayout(row)
        self.fit = QPushButton("Fit")
        self.fit.setToolTip("Show the full recording on this signal’s time axis")
        self.fit.clicked.connect(self.fit_signal)
        row.addWidget(self.fit)
        self.go_to = QPushButton("Go to time…")
        self.go_to.clicked.connect(self._choose_time)
        row.addWidget(self.go_to)
        self.block_zoom = QPushButton("Fit block")
        self.block_zoom.clicked.connect(self._fit_segment)
        row.addWidget(self.block_zoom)
        self.markers = QComboBox()
        self.markers.setMinimumContentsLength(6)
        self.markers.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.markers.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.markers.setToolTip("Jump to any source marker. The plot shows segment starts and point events.")
        self.markers.activated.connect(self._jump_marker)
        row.addWidget(self.markers, 1)

        view_menu = self._build_view_menu()
        view_button = QToolButton()
        view_button.setText("Graph")
        view_button.setStyleSheet("QToolButton { padding: 5px 16px 5px 7px; }")
        view_button.setMenu(view_menu)
        view_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        view_button.setToolTip("Graph navigation, time format and displayed layers.")
        row.addWidget(view_button)
        details = QHBoxLayout()
        self.visible_stats = QLabel()
        self.visible_stats.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.visible_stats.setWordWrap(True)
        details.addWidget(self.visible_stats, 1)
        self.coordinates = QLabel("X: —  Y: —")
        details.addWidget(self.coordinates)
        layout.addLayout(details)
        self.register_layer("Visible statistics", self.visible_stats)
        self.register_layer("Crosshair", self.coordinates)

        self._crosshair_v = pg.InfiniteLine(angle=90, pen=pg.mkPen((255, 255, 255, 100)))
        self._crosshair_h = pg.InfiniteLine(angle=0, pen=pg.mkPen((255, 255, 255, 100)))
        for line in (self._crosshair_v, self._crosshair_h):
            line.hide()
            plot.addItem(line, ignoreBounds=True)
        self._mouse_proxy = pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=60, slot=self._mouse_moved)
        self._update_timer = QTimer(self)
        self._update_timer.setSingleShot(True)
        self._update_timer.setInterval(16)
        self._update_timer.timeout.connect(self._update_visible_stats)
        box = plot.getViewBox()
        box.setLimits(minXRange=0.01, minYRange=0.001)
        box.sigRangeChanged.connect(self._queue_refresh)
        box.sigResized.connect(self._queue_refresh)
        box.sigRangeChangedManually.connect(self._clamp_manual_view)
        plot.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        plot.viewport().setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._page_keys = []
        for key, direction in ((Qt.Key.Key_Left, -1), (Qt.Key.Key_Right, 1)):
            shortcut = QShortcut(QKeySequence(key), plot)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda direction=direction: self.page(direction))
            self._page_keys.append(shortcut)

        self._marker_times = np.array([], dtype=float)
        self._marker_labels = []
        self._marker_items = []
        self._marker_pen = pg.mkPen((255, 152, 0, 200), style=Qt.PenStyle.DashDotLine)
        self._unlabelled_markers = pg.PlotDataItem(pen=self._marker_pen, connect="finite")
        plot.addItem(self._unlabelled_markers, ignoreBounds=True)
        self._marker_line = pg.InfiniteLine(angle=90, pen=pg.mkPen("#cca864", style=Qt.PenStyle.DashLine))
        plot.addItem(self._marker_line, ignoreBounds=True)
        self.register_layer("Event markers")
        self.register_layer("Analysis segments")
        self.register_layer("Analysis exclusions")
        self._segment_band = self._band((83, 163, 232, 24))
        self._range_marker = PlotRangeMarker(plot, self._graph_mark_position, self._finish_mark, self.cancel_mark)
        self._band_refresh = QTimer(self)
        self._band_refresh.setSingleShot(True)
        self._band_refresh.setInterval(16)
        self._band_refresh.timeout.connect(self._refresh_analysis_bands)
        self._band_refresh.timeout.connect(self._render_markers)
        box.sigRangeChanged.connect(self._queue_overlays)
        box.sigResized.connect(self._queue_overlays)
        legend = plot.plotItem.legend
        if legend is not None:
            legend.visibleChanged.connect(self._band_refresh.start)
        menu = box.getMenu(None)
        self._mark_actions = []
        if menu is not None:
            menu.addSeparator()
            segment = menu.addAction("Mark analysis segment (Shift+drag)")
            segment.triggered.connect(lambda: self.mark_requested.emit("new"))
            exclusion = menu.addAction("Mark analysis exclusion")
            exclusion.triggered.connect(lambda: self.mark_requested.emit("exclusion"))
            self._mark_actions.extend((segment, exclusion))
        self._decision_items = {}
        self._escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._escape.setEnabled(False)
        self._escape.activated.connect(self.cancel_mark)
        self.plot.viewport().installEventFilter(self)
        self.layer_changed.connect(self._on_layer_changed)
        self.layer_changed.connect(self._update_band_visibility)
        self.set_session(None)

    def _build_view_menu(self):
        menu = QMenu(self)
        self._layer_menu = menu.addMenu("Layers")
        self._layer_actions = {}
        self._layer_items = {}
        menu.addAction("Previous plot page", lambda: self.page(-1))
        menu.addAction("Next plot page", lambda: self.page(1))
        fit_values = menu.addAction("Fit visible values", self.fit_visible_values)
        fit_values.setToolTip("Fit Y to retained samples and visible MAD limits in the current time interval.")
        menu.addSeparator()
        modes = QActionGroup(menu)
        view_box = self.plot.getViewBox()
        for text, mode in (("Drag to pan", pg.ViewBox.PanMode), ("Drag to zoom", pg.ViewBox.RectMode)):
            action = menu.addAction(text)
            action.setCheckable(True)
            action.setChecked(view_box.state["mouseMode"] == mode)
            modes.addAction(action)
            action.triggered.connect(lambda _checked, mode=mode: view_box.setMouseMode(mode))
            view_box.sigStateChanged.connect(
                lambda _box, action=action, mode=mode: action.setChecked(view_box.state["mouseMode"] == mode),
            )
        menu.addSeparator()
        self.time_format = menu.addAction("Time as HH:MM:SS")
        self.time_format.setCheckable(True)
        self.time_format.toggled.connect(self._set_time_format)
        grid = menu.addAction("Grid")
        grid.setCheckable(True)
        grid.setChecked(True)
        grid.toggled.connect(lambda enabled: self.plot.showGrid(x=enabled, y=enabled, alpha=0.15))
        legend = menu.addAction("Legend")
        legend.setCheckable(True)
        legend.setChecked(self.plot.plotItem.legend is not None)
        legend.toggled.connect(self._set_legend)
        return menu

    def register_layer(self, name, *items, visible=True):
        """Bind display items to a persistent checkable graph layer."""
        self._layer_items[name] = items
        if name not in self._layer_actions:
            action = self._layer_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(visible)
            action.toggled.connect(lambda enabled, name=name: self._set_layer_visibility(name, enabled))
            self._layer_actions[name] = action
        for item in items:
            item.setVisible(self.layer_enabled(name))
            if isinstance(item, pg.PlotDataItem) and item.name():
                # The pyqtgraph legend changes the item directly, bypassing
                # Graph > Layers. Keep the edit hit tests on the same state.
                item.visibleChanged.connect(self._sync_legend_layer)
        return self._layer_actions[name]

    def _sync_legend_layer(self):
        item = self.sender()
        for name, items in self._layer_items.items():
            if item in items:
                self._layer_actions[name].setChecked(item.isVisible())
                break

    def layer_enabled(self, name):
        action = self._layer_actions.get(name)
        return action is not None and action.isChecked()

    def _set_layer_visibility(self, name, enabled):
        for item in self._layer_items[name]:
            item.setVisible(enabled)
        self.layer_changed.emit(name, enabled)

    def _on_layer_changed(self, name, enabled):
        if name == "Event markers":
            self._marker_line.setVisible(enabled and self.markers.currentData() is not None)
            self._render_markers()
        elif name == "Crosshair" and not enabled:
            self._crosshair_v.hide()
            self._crosshair_h.hide()
        elif name == "Visible statistics" and enabled:
            self._update_visible_stats()

    def _set_legend(self, enabled):
        legend = self.plot.plotItem.legend
        if legend is not None:
            legend.setVisible(enabled)

    def _set_time_format(self, enabled):
        self.plot.getAxis("bottom").hms = enabled
        _TimeEdit._default_hms = enabled
        self.plot.setLabel("bottom", "Time" if enabled else "Time (s)")
        selected = self.markers.currentIndex()
        self._populate_markers(selected)
        self.coordinates.setText("X: —  Y: —")

    def _format_time(self, seconds):
        return _format_time(seconds) if self.time_format.isChecked() else f"{seconds:g} s"

    def _band(self, colour):
        region = pg.LinearRegionItem(movable=False, brush=colour, pen=pg.mkPen(*colour[:3], 150))
        region.setZValue(-5)
        region.hide()
        self.plot.addItem(region, ignoreBounds=True)
        return region

    def set_session(self, session):
        self.cancel_mark()
        self.set_segment(None)
        self.set_analysis_windows(())
        self.set_exclusion_regions([])
        self.set_signal(None)
        self._marker_line.hide()
        events = session.markers_df if session is not None else None
        self._marker_regions = getattr(session, "segment_regions", ()) or ()
        self._marker_times = np.array([], dtype=float)
        self._marker_labels = []
        if events is not None and "Time(sec)" in events and "Label" in events:
            times = events["Time(sec)"].to_numpy(dtype=float)
            valid = np.isfinite(times)
            self._marker_times = times[valid]
            self._marker_labels = events["Label"].fillna("").astype(str).to_numpy()[valid].tolist()
        self._populate_markers()
        self._render_markers()

    def _populate_markers(self, index=0):
        with QSignalBlocker(self.markers):
            self.markers.clear()
            self.markers.addItem("Markers")
            for time, label in zip(self._marker_times, self._marker_labels):
                description = f"{self._format_time(time)} · {label}" if label else self._format_time(time)
                self.markers.addItem(description, float(time))
            self.markers.setCurrentIndex(index)
        self.markers.setEnabled(bool(self._marker_times.size))
        if index:
            self._marker_line.setToolTip(self.markers.currentText())

    def _render_markers(self):
        for item in self._marker_items:
            self.plot.removeItem(item)
        self._marker_items.clear()
        if not self.layer_enabled("Event markers") or not self._marker_times.size:
            self._unlabelled_markers.hide()
            return
        view_box = self.plot.getViewBox()
        (lo, hi), (y_min, y_max) = view_box.viewRange()
        labelled = np.array([bool(label) for label in self._marker_labels])
        visible_unlabelled = self._marker_times[~labelled & (self._marker_times >= lo) & (self._marker_times <= hi)]
        if visible_unlabelled.size:
            x, y = vertical_marker_line_data(visible_unlabelled, y_min, y_max)
            self._unlabelled_markers.setData(x, y, connect="finite")
        self._unlabelled_markers.setVisible(bool(visible_unlabelled.size))
        for item in labelled_marker_items(
            view_box, self._marker_times, self._marker_labels, self._marker_pen,
            regions=self._marker_regions,
            reserved=(self.plot.plotItem.legend, *self._segment_labels, *self._exclusion_labels),
        ):
            self.plot.addItem(item, ignoreBounds=True)
            self._marker_items.append(item)

    def set_signal(self, signal):
        if self._signal is not None and signal is not None and self._signal is signal:
            return
        self._signal = signal
        self._band_stats.clear()
        self._time_intervals = None
        self._band_refresh.start()
        present = signal is not None and len(signal) > 0
        self._sample = min(self._sample, len(signal) - 1) if present else 0
        self._breaks = signal_clock_breaks(signal) if present else np.array([], dtype=bool)
        self.run_starts = np.flatnonzero(self._breaks) + 1
        self.fit.setEnabled(present)
        self.go_to.setEnabled(present)
        for action in self._mark_actions:
            action.setEnabled(present)
        for name, item in self._decision_items.items():
            self.register_layer(name)
            self.plot.removeItem(item)
        self._decision_items.clear()
        self._hide_crosshair()
        self._queue_refresh()
        if not present or signal.y_cleaned is None:
            return
        edits = signal.metadata.get("finapres_processing", {}).get("edits", {})
        edited = np.fromiter(edits, dtype=int)
        plotted = np.where(np.isfinite(signal.y_cleaned), signal.y_cleaned, signal.y_original)
        for label, rows, series, symbol, colour in (
            ("Filled", np.flatnonzero(finapres_filled_mask(signal)), signal.y_cleaned, "o", "#50c6a9"),
            ("Excluded", np.flatnonzero(signal.outlier_flags), signal.y_original, "x", "#ef6464"),
            ("Manual edit", edited, plotted, "s", "#c79afa"),
        ):
            if len(rows):
                item = self.plot.plot(signal.x_time_sec[rows], series[rows], name=label, pen=None,
                                      symbol=symbol, symbolPen=colour, symbolBrush=None, symbolSize=8)
                self._decision_items[label] = item
                self.register_layer(label, item)

    def _queue_refresh(self, *_):
        if not self._update_timer.isActive():
            self._update_timer.start()

    def _queue_overlays(self, *_):
        if not self._band_refresh.isActive():
            self._band_refresh.start()

    def set_review_selection(self, indices):
        self._selection_indices = indices
        self._queue_refresh()

    def _visible_values(self, selection=None):
        signal = self._signal
        if signal is None or not len(signal):
            return None, None
        if selection is None:
            lo, hi = self.plot.viewRange()[0]
            # The final page stops exactly on the last beat and has no next
            # page. Include it without changing the viewport or a block stop.
            if hi == signal.x_time_sec[-1] and (self._segment is None or self._segment.stop_sec != hi):
                hi = np.nextafter(hi, np.inf)
        else:
            selection = np.asarray(selection, dtype=int)
            selection = selection[(selection >= 0) & (selection < len(signal))]
            lo = float(signal.x_time_sec[0])
            hi = np.nextafter(signal.x_time_sec[-1], np.inf)
        # A graph view may be shorter than a valid analysis segment. Its masks
        # use the same half-open interval and inclusion policy as export.
        window = SegmentDef("trace-view", "Visible range", lo, hi)
        masks = compute_segment_masks(signal, window, user_exclusion_regions=self._exclusion_definitions)
        values = signal.y_cleaned if signal.y_cleaned is not None else signal.y_original
        if selection is not None:
            values = values[selection]
            for count, mask in (
                ("n_total", "in_segment"), ("n_excluded", "excluded_mask"),
                ("n_missing_anchor", "missing_anchor_mask"), ("n_user_excluded", "user_excluded_mask"),
            ):
                masks[count] = int(np.count_nonzero(masks[mask][selection]))
            masks["valid_mask"] = masks["valid_mask"][selection]
        return values[masks["valid_mask"]], masks

    def _time_summary(self, window):
        signal = self._signal
        if self._time_intervals is None:
            # Include valid anchors just outside the viewport or a block edge.
            times = signal.x_time_sec
            span = SegmentDef("trace", "Recording", times[0], np.nextafter(times[-1], np.inf))
            masks = compute_segment_masks(signal, span, user_exclusion_regions=self._exclusion_definitions)
            self._time_intervals = finapres_time_intervals(
                signal, masks["valid_mask"], self._exclusion_definitions,
            )
        value, _, pct = finapres_time_mean(signal, self._time_intervals, window)
        if value is None:
            return "time mean — (0% covered)"
        unit = finapres_signal_unit(signal)
        return f"time mean {value:.6g} {unit}".rstrip() + f" ({pct:.1f}% covered)"

    def _update_visible_stats(self):
        if not self.layer_enabled("Visible statistics"):
            return
        values, masks = self._visible_values(self._selection_indices)
        if values is None:
            self.visible_stats.clear()
            return
        n = len(values)
        unit = finapres_signal_unit(self._signal)
        unit = f" {unit}" if unit else ""
        mean = f"{np.mean(values):.6g}{unit}" if n else "—"
        sd = f"{np.std(values, ddof=1):.6g}{unit}" if n > 1 else "—"
        source = "processed" if self._signal.y_cleaned is not None else "original"
        scope = "Selected" if self._selection_indices is not None else "Visible"
        # A lasso or arbitrary selection has no unique time span.
        weighted = ""
        if self._selection_indices is None and self._signal.y_cleaned is not None:
            weighted = self._time_summary(SegmentDef("view", "Visible range", *self.plot.viewRange()[0])) + " · "
        self.visible_stats.setText(
            f"{scope} {source} · sample mean {mean} · {weighted}SD {sd} · "
            f"n {n}/{masks['n_total']} · excluded {masks['n_excluded']}"
        )
        self.visible_stats.setToolTip(
            f"{scope} native samples. Missing {masks['n_missing_anchor']}. "
            f"Excluded by region {masks['n_user_excluded']}. SD uses n−1."
        )

    def fit_visible_values(self):
        values, _ = self._visible_values()
        if values is None or not len(values):
            return
        lo, hi = float(np.min(values)), float(np.max(values))
        if self.layer_enabled("MAD envelope"):
            left, right = self.plot.viewRange()[0]
            for item in self._layer_items["MAD envelope"]:
                if not isinstance(item, pg.PlotDataItem):
                    continue
                x, y = item.getOriginalDataset()
                if x is not None:
                    limits = y[(x >= left) & (x <= right) & np.isfinite(y)]
                    if len(limits):
                        lo, hi = min(lo, float(limits.min())), max(hi, float(limits.max()))
        if hi <= lo:
            pad = max(abs(lo) * 0.01, 0.01)
            lo, hi = lo - pad, hi + pad
        self.plot.setYRange(lo, hi, padding=0.08)

    def _hide_crosshair(self):
        self._crosshair_v.hide()
        self._crosshair_h.hide()
        self.coordinates.setText("X: —  Y: —")

    def _mouse_moved(self, args):
        if not self.layer_enabled("Crosshair"):
            return
        box = self.plot.getViewBox()
        if self._signal is None or not box.sceneBoundingRect().contains(args[0]):
            self._hide_crosshair()
            return
        time = box.mapSceneToView(args[0]).x()
        self._crosshair_v.setPos(time)
        self._crosshair_v.show()
        index = self._nearest_sample(time, from_plot=True)
        y = np.nan
        if index is not None:
            signal = self._signal
            values = (
                signal.y_cleaned if signal.y_cleaned is not None and self.layer_enabled("Processed")
                else signal.y_original
            )
            if signal.structural_missing_mask is None or not signal.structural_missing_mask[index]:
                y = values[index]
        self._crosshair_h.setVisible(bool(np.isfinite(y)))
        if np.isfinite(y):
            self._crosshair_h.setPos(y)
        y_text = f"{y:.6g}" if np.isfinite(y) else "—"
        self.coordinates.setText(f"X: {self._format_time(time)}  Y: {y_text}")

    def _time_extent(self):
        times = self._signal.x_time_sec if self._signal is not None else ()
        return (times[0], times[-1]) if len(times) else None

    def page(self, direction):
        if self._marking:
            return
        extent = self._time_extent()
        if extent is not None:
            page = next_trace_page(self.plot.viewRange()[0], extent, direction)
            if page is not None:
                self.plot.setXRange(*page, padding=0)

    def _clamp_manual_view(self, mask):
        extent = self._time_extent()
        if extent is None or not mask[0]:
            return
        current = tuple(self.plot.viewRange()[0])
        clamped = clamp_x_range_to_data_overlap(current, extent)
        if clamped is not None and clamped != current:
            self.plot.setXRange(*clamped, padding=0)

    def set_sample(self, index):
        if self._signal is not None and 0 <= index < len(self._signal):
            self._sample = index

    def set_segment(self, segment, *, focus=True):
        self._segment = segment
        self._queue_refresh()
        self.block_zoom.setEnabled(segment is not None)
        if segment is not None:
            self._segment_band.setRegion((segment.start_sec, segment.stop_sec))
            description = f"{segment.name} [{segment.start_sec:g}, {segment.stop_sec:g}) s"
            self.block_zoom.setToolTip(f"Fit {description}")
            self._segment_band.setToolTip(description)
            if focus:
                self._fit_segment()
        else:
            self.block_zoom.setToolTip("Select a block or bin to fit its time range")
        self._refresh_analysis_bands()

    def set_exclusion_regions(self, regions):
        exclusions = tuple(normalise_user_exclusion_regions(regions))
        if exclusions == self._exclusion_definitions:
            return
        self._exclusion_definitions = exclusions
        self._band_stats.clear()
        self._time_intervals = None
        self._update_exclusion_bands()
        self._band_refresh.start()
        self._queue_refresh()

    def set_analysis_windows(self, windows):
        windows = tuple(windows)
        if windows == self._windows:
            return
        self._windows = windows
        self._band_stats.clear()
        self._window_bounds = np.array([(w.start_sec, w.stop_sec) for w in windows]).reshape(-1, 2)
        self._window_rows = segment_rows(self._window_bounds)
        self._bin_windows = np.array([window.source == "batch" for window in windows], dtype=bool)
        self._refresh_analysis_bands()
        self._render_markers()

    def _update_band_visibility(self, name, enabled):
        if name in ("Analysis segments", "Visible statistics"):
            self._refresh_analysis_bands()
        elif name == "Analysis exclusions":
            self._update_exclusion_bands()
        else:
            return
        self._render_markers()

    def _update_exclusion_bands(self):
        n_needed = len(self._exclusion_definitions)
        for item in (*self._exclusions[n_needed:], *self._exclusion_labels[n_needed:]):
            self.plot.removeItem(item)
        del self._exclusions[n_needed:]
        del self._exclusion_labels[n_needed:]
        layout = []
        if self.layer_enabled("Analysis exclusions"):
            layout = [(r.start_sec, r.stop_sec, r.reason) for r in self._exclusion_definitions]
        update_exclusion_bands(self.plot, self._exclusions, self._exclusion_labels, layout)
        self._position_exclusion_labels()

    def _position_exclusion_labels(self):
        position_band_labels(
            self.plot, self._exclusions, self._exclusion_labels,
            len(self._exclusion_definitions), at_top=False,
        )

    def _refresh_analysis_bands(self):
        box = self.plot.getViewBox()
        (left, right), _ = box.viewRange()
        starts, stops = self._window_bounds.T
        # Render individual bins only at a zoom where their boundaries can be seen.
        seconds_per_pixel = (right - left) / max(float(box.width()), 1)
        visible = (stops > left) & (starts < right)
        visible &= ~self._bin_windows | (stops - starts >= seconds_per_pixel * 5)
        enabled = self.layer_enabled("Analysis segments")
        # A selected window is highlighted in its own band. The standalone
        # region is only needed when the trace has no analysis window list.
        self._segment_band.setVisible(enabled and not self._windows and self._segment is not None)
        if self._segment is not None and self._segment.source == "batch":
            for index in np.flatnonzero((starts == self._segment.start_sec) & (stops == self._segment.stop_sec)):
                if self._windows[index] == self._segment:
                    visible[index] = stops[index] > left and starts[index] < right
        indices = np.flatnonzero(visible) if enabled else ()
        self._displayed_windows = tuple(self._windows[index] for index in indices)
        update_analysis_bands(
            self.plot, self._segment_bands, self._segment_labels, self._displayed_windows,
            self._window_rows, indices, self._segment,
        )
        if self.layer_enabled("Visible statistics") and self._signal is not None and self._signal.y_cleaned is not None:
            stats = {}
            for slot, index in enumerate(indices):
                label = self._segment_labels[slot]
                window = self._windows[index]
                visible_width = min(right, window.stop_sec) - max(left, window.start_sec)
                if visible_width >= seconds_per_pixel * 140:
                    summary = self._band_stats.get(window.id) or self._summarize_band(window)
                    stats[window.id] = summary
                    self._segment_bands[slot].caption = f"{window.name}\n{summary}"
                    label.setToolTip(f"{label.toolTip()}\n{summary}")
            self._band_stats = stats
        position_band_labels(self.plot, self._segment_bands, self._segment_labels, len(indices))
        self._position_exclusion_labels()

    def window_label_at(self, scene_position):
        candidates = [
            (abs(rect.center().x() - scene_position.x()), window)
            for label, window in zip(self._segment_labels, self._displayed_windows)
            if label.isVisible() and (rect := label.sceneBoundingRect()).contains(scene_position)
        ]
        return min(candidates, key=lambda match: match[0])[1] if candidates else None

    def _summarize_band(self, window):
        signal = self._signal
        masks = compute_segment_masks(signal, window, user_exclusion_regions=self._exclusion_definitions)
        total, used = masks["n_total"], masks["n_valid"]
        weighted = self._time_summary(window)
        counts = f"n {used}/{total}  excl {masks['n_excluded']}"
        if not used:
            return f"sample mean —\n{weighted}\n{counts}"
        selected = signal.y_cleaned[masks["valid_mask"]]
        unit = finapres_signal_unit(signal)
        mean = f"sample mean {np.mean(selected):.6g} {unit}".rstrip()
        sd = f"  SD {np.std(selected, ddof=1):.6g}" if used > 1 else ""
        return f"{mean}{sd}\n{weighted}\n{counts}"

    def _fit_segment(self):
        if self._segment is not None:
            self.plot.setXRange(self._segment.start_sec, self._segment.stop_sec, padding=0)

    def fit_signal(self):
        extent = self._time_extent()
        if extent is not None:
            self.plot.getViewBox().autoRange()
            self.plot.setXRange(*extent, padding=0.02)

    def focus_sample(self, index):
        if self._signal is not None and 0 <= index < len(self._signal):
            self._center_time(float(self._signal.x_time_sec[index]), index)
            self.sample_requested.emit(int(index))

    def reveal_sample(self, index):
        """Show an already selected beat without requesting another selection."""
        if self._signal is None or not 0 <= index < len(self._signal):
            return
        t = float(self._signal.x_time_sec[index])
        left, right = self.plot.viewRange()[0]
        if left <= t <= right:
            self._reveal_values(index)
        else:
            self._center_time(t, index)

    def _reveal_values(self, index):
        if self.plot.getViewBox().autoRangeEnabled()[1]:
            return
        signal = self._signal
        values = [v[index] for v in (signal.y_original, signal.y_cleaned)
                  if v is not None and np.isfinite(v[index])]
        low, high = self.plot.viewRange()[1]
        if values and (min(values) <= low or max(values) >= high):
            self.plot.setYRange(min(low, *values), max(high, *values), padding=0.05)

    def _center_time(self, t, index):
        # Preserve a closer manual zoom. From the overview open a 30-second
        # neighbourhood so a review action actually reveals nearby beats.
        left, right = self.plot.viewRange()[0]
        width = min(max(right - left, 1e-3), 30.0)
        if index is not None:
            signal = self._signal
            # A marker may fall between samples. Keep it centered while
            # bringing the selected beat and its correction into view.
            width = max(width, 2.2 * abs(float(signal.x_time_sec[index]) - t))
            self._reveal_values(index)
        self.plot.setXRange(t - width / 2, t + width / 2, padding=0)

    def _choose_time(self):
        if self._signal is None or not len(self._signal):
            return
        times = self._signal.x_time_sec
        if self.time_format.isChecked():
            value, ok = QInputDialog.getText(
                self, "Go to time", "Recording time (HH:MM:SS or seconds)",
                text=_format_time(float(times[self._sample])),
            )
            if not ok:
                return
            try:
                target = parse_time_value(value)
                if not times[0] <= target <= times[-1]:
                    raise ValueError(f"Choose a time from {_format_time(times[0])} to {_format_time(times[-1])}.")
            except ValueError as exc:
                QMessageBox.warning(self, "Go to time", str(exc))
                return
            self.jump_to_time(target)
            return
        t, ok = QInputDialog.getDouble(
            self, "Go to time", "Recording time (s)", float(times[self._sample]),
            float(times[0]), float(times[-1]), 6,
        )
        if ok:
            self.jump_to_time(t)

    def jump_to_time(self, t):
        """Center on the exact time. Select a beat only within a native acquisition run."""
        return self.select_time(t, center=True)

    def select_time(self, t, *, center=False):
        """Select the nearest observed timestamp, optionally centering the trace."""
        index = self._nearest_sample(t, from_plot=not center)
        if center:
            self._center_time(t, index)
        if index is not None:
            self.sample_requested.emit(index)
        else:
            self.sample_missed.emit(t)
        return index

    def _nearest_sample(self, t, *, from_plot=False):
        if self._signal is None:
            return None
        times = self._signal.x_time_sec
        if not len(times) or not np.isfinite(t):
            return None
        i = int(times.searchsorted(t))
        if i < len(times) and times[i] == t:
            return i
        gap = i == 0 or i == len(times) or self._breaks[i - 1]
        if i and (i == len(times) or t - times[i - 1] <= times[i] - t):
            i -= 1
        if gap:
            # A plotted endpoint can round onto the empty side of a break.
            # Marker and typed-time navigation must still use exact seconds.
            half_pixel = abs(self.plot.getViewBox().viewPixelSize()[0]) / 2
            if not from_plot or abs(times[i] - t) > half_pixel:
                return None
        return i

    def _jump_marker(self, index):
        t = self.markers.itemData(index)
        self._marker_line.setVisible(t is not None and self.layer_enabled("Event markers"))
        if t is not None:
            self._marker_line.setPos(t)
            self._marker_line.setToolTip(self.markers.itemText(index))
            self.jump_to_time(t)

    def arm_mark(self, mode="new"):
        if self._signal is None or not len(self._signal):
            return False
        self._marking = True
        self._range_marker.arm(exclusion=mode == "exclusion")
        self._escape.setEnabled(True)
        self.plot.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self.plot.setFocus()
        return True

    def _end_mark(self):
        self._marking = False
        self._range_marker.clear()
        self._escape.setEnabled(False)
        self.plot.viewport().unsetCursor()

    def cancel_mark(self):
        if self._marking:
            self._end_mark()
            self.mark_cancelled.emit()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Leave:
            self._hide_crosshair()
        if (not self._marking and event.type() == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() == Qt.KeyboardModifier.ShiftModifier
                and self._graph_mark_position(event, False) is not None):
            self.mark_requested.emit("new")
        return self._marking and self._range_marker.handle_event(event)

    def _graph_mark_position(self, event, dragging):
        position = viewport_plot_position(self.plot, event, allow_outside=dragging)
        if position is None:
            return None
        # Protocol times refer to the recording, even when this particular
        # signal has no beat there. A drag past the final beat includes it in
        # the editor's half-open range.
        left, right = self.plot.viewRange()[0]
        return max(0.0, min(max(position[0], left), right))

    def _finish_mark(self, start, stop):
        self._end_mark()
        if stop - start >= 0.001:
            self.range_marked.emit(start, stop)
        else:
            self.mark_cancelled.emit()
