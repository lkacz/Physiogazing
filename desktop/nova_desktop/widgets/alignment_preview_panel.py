"""
AlignmentPreviewPanel — visual alignment preview for multi-source sessions.

Shows all signals on a shared time axis with per-device offset controls,
letting the user verify that timing alignment is correct before computing
segment statistics.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from nova_services.signal_model import SessionSignals
from nova_services.tier1_model import RawSignalSeries

# ── Colour cycle (matches segment_coverage_panel) ────────────────────
_SIGNAL_COLOURS = [
    "#4a9eff",
    "#4caf50",
    "#ff9800",
    "#ab47bc",
    "#26a69a",
    "#ef5350",
    "#5c6bc0",
    "#8d6e63",
]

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

_ALIGNMENT_DECIMATE_THRESHOLD = 8000
_ALIGNMENT_PYRAMID_CACHE_MAX_ENTRIES = 8


# ── Strip chart for segment bars ─────────────────────────────────────

class _AlignmentStripChart(QWidget):
    """Painted strip chart for segment bars, synced to an external X range."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._segments: List[Dict[str, Any]] = []
        self._x_min: float = 0.0
        self._x_max: float = 1.0
        self.setMinimumHeight(36)
        self.setMaximumHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_segments(self, segments: List[Dict[str, Any]]) -> None:
        self._segments = segments
        self.update()

    def set_x_range(self, x_min: float, x_max: float) -> None:
        if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
            x_min, x_max = 0.0, 1.0
        if abs(x_min - self._x_min) < 1e-9 and abs(x_max - self._x_max) < 1e-9:
            return
        self._x_min = x_min
        self._x_max = max(x_max, x_min + 1e-9)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._segments:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width() - 8
        h = self.height()
        bar_height = max(h * 0.55, 14)
        y_bar = (h - bar_height) / 2.0
        span = self._x_max - self._x_min

        # Background track
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#444444")))
        painter.drawRoundedRect(QRectF(4, y_bar, w, bar_height), 3, 3)

        font = QFont()
        font.setPointSize(8)
        painter.setFont(font)

        for idx, seg in enumerate(self._segments):
            try:
                start_sec = float(seg["start_sec"])
                stop_sec = float(seg["stop_sec"])
            except (KeyError, TypeError, ValueError):
                continue
            if (
                not np.isfinite(start_sec)
                or not np.isfinite(stop_sec)
                or stop_sec <= start_sec
            ):
                continue

            start_frac = (start_sec - self._x_min) / span
            stop_frac = (stop_sec - self._x_min) / span
            # Clip to visible range
            if stop_frac < 0 or start_frac > 1:
                continue
            start_frac = max(start_frac, 0.0)
            stop_frac = min(stop_frac, 1.0)

            x0 = 4 + start_frac * w
            seg_w = max((stop_frac - start_frac) * w, 2)

            colour = _SEGMENT_COLOURS[idx % len(_SEGMENT_COLOURS)]
            painter.setBrush(QBrush(colour))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(x0, y_bar, seg_w, bar_height), 2, 2)

            label = seg.get("label", "")
            if seg_w > 30 and label:
                painter.setPen(QPen(QColor("#ffffff")))
                text_rect = QRectF(x0 + 2, y_bar, seg_w - 4, bar_height)
                painter.drawText(
                    text_rect, Qt.AlignmentFlag.AlignCenter, label,
                )

        painter.end()


# ── Main panel ───────────────────────────────────────────────────────

class AlignmentPreviewPanel(QWidget):
    """Visual alignment preview for multi-source sessions."""

    delays_apply_requested = Signal(dict)  # {source_tag: delay_sec}

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        # Panel-local state
        self._preview_delays: Dict[str, float] = {}
        self._session_delays: Dict[str, float] = {}  # snapshot from last set_delays
        self._session_reference: str = ""  # snapshot from last set_delays
        self._offset_enabled: Dict[str, bool] = {}
        self._tier: str = "beat"
        self._normalize: bool = False
        self._show_all: bool = False
        self._reference_source: str = ""
        self._session: Optional[SessionSignals] = None
        self._segment_defs: List[Dict[str, Any]] = []
        self._initial_build: bool = False  # True during first trace update after rebuild

        # pyqtgraph rows
        self._rows: List[pg.PlotItem] = []
        self._curves: List[pg.PlotDataItem] = []
        self._signal_info: List[Dict[str, Any]] = []  # per-curve metadata
        self._raw_pyramid_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

        # Debounced viewport refresh for zoom-adaptive raw rendering
        from PySide6.QtCore import QTimer
        self._viewport_refresh_timer = QTimer(self)
        self._viewport_refresh_timer.setSingleShot(True)
        self._viewport_refresh_timer.setInterval(16)
        self._viewport_refresh_timer.timeout.connect(self._refresh_visible_data)

        self._build_ui()

    # ── UI construction ──────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(4)

        # Title bar with controls
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        title = QLabel("Alignment Preview")
        title.setStyleSheet("color: #4a9eff; font-weight: bold;")
        top_bar.addWidget(title)

        self._rb_beat = QRadioButton("Beat")
        self._rb_beat.setChecked(True)
        top_bar.addWidget(self._rb_beat)

        self._rb_raw = QRadioButton("Raw")
        top_bar.addWidget(self._rb_raw)

        self._tier_group = QButtonGroup(self)
        self._tier_group.addButton(self._rb_beat)
        self._tier_group.addButton(self._rb_raw)
        self._tier_group.buttonToggled.connect(self._on_tier_changed)

        self._cb_normalize = QCheckBox("Normalize")
        self._cb_normalize.toggled.connect(self._on_normalize_changed)
        top_bar.addWidget(self._cb_normalize)

        self._cb_show_all = QCheckBox("All signals")
        self._cb_show_all.toggled.connect(self._on_show_all_changed)
        top_bar.addWidget(self._cb_show_all)

        top_bar.addStretch()

        btn_refresh = QPushButton("Refresh")
        btn_refresh.setFixedWidth(60)
        btn_refresh.clicked.connect(self._rebuild_plot)
        top_bar.addWidget(btn_refresh)

        root.addLayout(top_bar)

        # Hint label (shown when no session)
        self._hint_label = QLabel("Load a recording to preview signal alignment.")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setStyleSheet("color: #888888; padding: 20px;")
        root.addWidget(self._hint_label)

        # Single-source hint
        self._single_source_hint = QLabel(
            "Single-source session \u2014 no cross-device alignment required."
        )
        self._single_source_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._single_source_hint.setStyleSheet("color: #888888; padding: 10px;")
        self._single_source_hint.setVisible(False)
        root.addWidget(self._single_source_hint)

        # pyqtgraph plot area
        self._graphics = pg.GraphicsLayoutWidget()
        self._graphics.setBackground("#252525")
        self._graphics.setVisible(False)
        root.addWidget(self._graphics, stretch=1)

        # Segment strip chart
        self._strip_chart = _AlignmentStripChart()
        self._strip_chart.setVisible(False)
        root.addWidget(self._strip_chart)

        # Offset controls container
        self._offset_container = QWidget()
        self._offset_layout = QGridLayout(self._offset_container)
        self._offset_layout.setContentsMargins(4, 4, 4, 4)
        self._offset_layout.setSpacing(4)
        self._offset_container.setVisible(False)
        root.addWidget(self._offset_container)

        # Apply / Reset buttons
        self._btn_bar = QWidget()
        btn_bar_layout = QHBoxLayout(self._btn_bar)
        btn_bar_layout.setContentsMargins(0, 0, 0, 0)
        btn_bar_layout.addStretch()

        self._btn_apply = QPushButton("Apply to Session")
        self._btn_apply.clicked.connect(self._on_apply)
        btn_bar_layout.addWidget(self._btn_apply)

        self._btn_reset = QPushButton("Reset from Session")
        self._btn_reset.clicked.connect(self._on_reset)
        btn_bar_layout.addWidget(self._btn_reset)

        btn_bar_layout.addStretch()
        self._btn_bar.setVisible(False)
        root.addWidget(self._btn_bar)

        self._status_label = QLabel("")
        self._status_label.setVisible(False)
        self._status_label.setStyleSheet("color: #888888; padding: 2px 4px;")
        root.addWidget(self._status_label)

    # ── Public API ───────────────────────────────────────────────

    def set_session(self, session: Optional[SessionSignals]) -> None:
        """Set the session to preview."""
        if session is not self._session:
            self._raw_pyramid_cache.clear()
            self._offset_enabled.clear()
        self._session = session
        if session is None:
            self._clear_all()
            return
        self._rebuild_plot()

    def set_segment_defs(self, segment_defs: list) -> None:
        """Set segment definitions for the strip chart."""
        self._segment_defs = [
            {
                "start_sec": getattr(s, "start_sec", 0.0),
                "stop_sec": getattr(s, "stop_sec", 0.0),
                "label": getattr(s, "name", ""),
            }
            for s in segment_defs
        ]
        self._strip_chart.set_segments(self._segment_defs)

    def set_delays(
        self, delays: Dict[str, float], reference_source: str,
    ) -> None:
        """Load delay values from the session's segment_source_config."""
        self._reference_source = reference_source
        # A new recording can have several sources before a delay is saved.
        self._preview_delays = {info["source"]: 0.0 for info in self._signal_info}
        self._preview_delays.update(delays)
        # Ensure reference source is included
        if reference_source and reference_source not in self._preview_delays:
            self._preview_delays[reference_source] = 0.0
        # Save snapshot for "Reset from Session"
        self._session_delays = dict(self._preview_delays)
        self._session_reference = reference_source
        # Enable all offsets by default
        self._offset_enabled = dict.fromkeys(self._preview_delays, True)
        self._session_offset_enabled = dict(self._offset_enabled)
        self._rebuild_offset_controls()
        self._update_traces()
        self._update_apply_status()

    def clear(self) -> None:
        """Clear all state and show the hint."""
        self._clear_all()

    def has_pending_delay_apply(self) -> bool:
        """Return True when previewed source delays differ from the session."""
        return bool(self.pending_delay_sources())

    def _effective_delays(self) -> Dict[str, float]:
        """Use the same enabled offsets for plotting, change detection and Apply."""
        return {
            src: delay if self._offset_enabled.get(src, True) else 0.0
            for src, delay in self._preview_delays.items()
        }

    def pending_delay_sources(self) -> list[str]:
        """Return source tags whose preview delay differs from session state."""
        preview = self._normalised_delay_map(self._effective_delays())
        session = self._normalised_delay_map(self._session_delays)
        changed: list[str] = []
        for source in sorted(set(preview) | set(session)):
            if abs(preview.get(source, 0.0) - session.get(source, 0.0)) > 1e-9:
                changed.append(source)
        return changed

    # ── Internal: plot construction ──────────────────────────────

    def _disconnect_row_signals(self) -> None:
        """Explicitly disconnect signals before clearing plot items."""
        for row in self._rows:
            try:
                row.sigXRangeChanged.disconnect(self._schedule_viewport_refresh)
            except (TypeError, RuntimeError):
                pass
        if self._rows:
            try:
                self._rows[-1].sigXRangeChanged.disconnect(
                    self._on_x_range_changed,
                )
            except (TypeError, RuntimeError):
                pass

    def _clear_all(self) -> None:
        self._disconnect_row_signals()
        self._graphics.clear()
        self._rows.clear()
        self._curves.clear()
        self._signal_info.clear()
        self._raw_pyramid_cache.clear()
        self._session = None
        self._preview_delays.clear()
        self._session_delays.clear()
        self._offset_enabled.clear()
        self._reference_source = ""
        self._session_reference = ""
        self._graphics.setVisible(False)
        self._strip_chart.setVisible(False)
        self._offset_container.setVisible(False)
        self._btn_bar.setVisible(False)
        self._status_label.clear()
        self._status_label.setVisible(False)
        self._single_source_hint.setVisible(False)
        self._hint_label.setVisible(True)

    @staticmethod
    def _normalised_delay_map(delays: Dict[str, float]) -> Dict[str, float]:
        """Return a delay map with zero-equivalent entries removed."""
        normalised: Dict[str, float] = {}
        for source, value in (delays or {}).items():
            try:
                delay = float(value)
            except (TypeError, ValueError):
                continue
            if abs(delay) > 1e-9:
                normalised[str(source)] = delay
        return normalised

    @staticmethod
    def _aligned_float_arrays(
        x_values: Any,
        y_values: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        y = np.asarray(y_values, dtype=np.float64).reshape(-1)
        n = min(x.size, y.size)
        if n == 0:
            return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
        x = x[:n]
        y = y[:n]
        finite_x = np.isfinite(x)
        if not bool(np.all(finite_x)):
            x = x[finite_x]
            y = y[finite_x]
        return x, y

    @staticmethod
    def _raw_pyramid_cache_key(
        raw_signal: RawSignalSeries,
        y_values: np.ndarray,
    ) -> tuple[Any, ...]:
        return (
            raw_signal.signal_id,
            raw_signal.n_samples,
            raw_signal.sampling_rate_hz,
            id(raw_signal.y_values),
            id(raw_signal.x_time_sec),
            len(y_values),
            str(getattr(y_values, "dtype", "")),
        )

    def _get_cached_raw_pyramid(
        self,
        raw_signal: RawSignalSeries,
        y_values: np.ndarray,
    ) -> Any:
        key = self._raw_pyramid_cache_key(raw_signal, y_values)
        pyramid = self._raw_pyramid_cache.pop(key, None)
        if pyramid is None:
            from nova_services.tier1_decimate import build_pyramid
            pyramid = build_pyramid(y_values)
        self._raw_pyramid_cache[key] = pyramid
        while len(self._raw_pyramid_cache) > _ALIGNMENT_PYRAMID_CACHE_MAX_ENTRIES:
            self._raw_pyramid_cache.popitem(last=False)
        return pyramid

    def _update_apply_status(self) -> None:
        is_multi_source = bool(self._preview_delays) and len(self._preview_delays) > 1
        self._status_label.setVisible(is_multi_source)
        if not is_multi_source:
            self._status_label.clear()
            self._btn_apply.setEnabled(False)
            self._btn_reset.setEnabled(False)
            return

        pending_sources = self.pending_delay_sources()
        has_pending = bool(pending_sources)
        self._btn_apply.setEnabled(has_pending)
        self._btn_reset.setEnabled(has_pending)

        if has_pending:
            preview = ", ".join(pending_sources[:3])
            if len(pending_sources) > 3:
                preview += f", +{len(pending_sources) - 3} more"
            self._status_label.setStyleSheet("color: #ffbf66; padding: 2px 4px;")
            self._status_label.setText(
                "Preview only: source delays differ from the session "
                f"({preview}). Apply to Session before export or segment computation."
            )
            return

        self._status_label.setStyleSheet("color: #888888; padding: 2px 4px;")
        self._status_label.setText(
            "Preview matches the session alignment delays."
        )

    def _gather_signals(self) -> List[Dict[str, Any]]:
        """Collect signals for the current tier, applying show-all filter."""
        if self._session is None:
            return []

        signals: List[Dict[str, Any]] = []

        if self._tier == "beat":
            # Snapshot dict to avoid RuntimeError if session replaced concurrently
            beat_items = list(dict(self._session.signals).items())
            if not self._show_all:
                beat_items = sorted(beat_items, key=lambda item: item[1].name)
            seen_sources: set[str] = set()
            for sig_id, sig in beat_items:
                if not self._show_all and sig.source in seen_sources:
                    continue
                x = sig.x_time_sec
                y = sig.y_cleaned if sig.y_cleaned is not None else sig.y_original
                x_arr, y_arr = self._aligned_float_arrays(x, y)
                if len(x_arr) == 0 or len(y_arr) == 0:
                    continue
                if not self._show_all:
                    seen_sources.add(sig.source)
                unit = sig.metadata.get("unit", "")
                signals.append({
                    "signal_id": sig_id,
                    "name": sig.name,
                    "source": sig.source,
                    "x": x_arr,
                    "y": y_arr,
                    "unit": unit,
                })
        else:  # raw
            # Snapshot dict to avoid RuntimeError if session replaced concurrently
            raw_items = [
                item
                for item in dict(self._session.raw_signals).items()
                if isinstance(item[1], RawSignalSeries)
            ]
            if not self._show_all:
                raw_items = sorted(raw_items, key=lambda item: item[1].name)
            seen_sources: set[str] = set()
            for sig_id, raw in raw_items:
                if not self._show_all and raw.source in seen_sources:
                    continue
                n = raw.n_samples
                if n == 0:
                    continue
                x_full, y_full = self._aligned_float_arrays(
                    raw.get_time_sec(),
                    raw.y_values,
                )
                if len(x_full) == 0 or len(y_full) == 0:
                    continue
                if not self._show_all:
                    seen_sources.add(raw.source)
                unit = raw.metadata.get("unit", "")

                # Build a MinMaxPyramid for zoom-adaptive rendering.
                # On initial build we decimate for the overview; on
                # pan/zoom the pyramid is re-queried for the visible
                # window at the correct detail level.
                pyramid = None
                monotonic_time = (
                    len(x_full) < 2
                    or bool(np.all(np.diff(x_full) >= 0.0))
                )
                if len(y_full) > _ALIGNMENT_DECIMATE_THRESHOLD and monotonic_time:
                    pyramid = self._get_cached_raw_pyramid(raw, y_full)

                signals.append({
                    "signal_id": sig_id,
                    "name": raw.name,
                    "source": raw.source,
                    "x": x_full,
                    "y": y_full,
                    "unit": unit,
                    "pyramid": pyramid,
                })

        return signals

    def _rebuild_plot(self) -> None:
        """Rebuild the full plot from scratch."""
        self._disconnect_row_signals()
        self._graphics.clear()
        self._rows.clear()
        self._curves.clear()
        self._signal_info.clear()

        signals = self._gather_signals()

        if not signals:
            self._graphics.setVisible(False)
            self._strip_chart.setVisible(False)
            self._offset_container.setVisible(False)
            self._btn_bar.setVisible(False)
            self._hint_label.setVisible(self._session is None)
            self._single_source_hint.setVisible(
                self._session is not None and not signals
            )
            return

        self._hint_label.setVisible(False)

        # Determine unique sources
        sources = sorted({s["source"] for s in signals})
        is_multi_source = len(sources) > 1

        self._single_source_hint.setVisible(not is_multi_source)
        self._offset_container.setVisible(is_multi_source)
        self._btn_bar.setVisible(is_multi_source)

        # Ensure all sources have delay entries
        for src in sources:
            self._preview_delays.setdefault(src, 0.0)
            self._offset_enabled.setdefault(src, True)

        # Fixed Y-axis label width so all rows align horizontally
        _Y_AXIS_WIDTH = 60

        # Build rows
        for i, sig in enumerate(signals):
            colour = _SIGNAL_COLOURS[i % len(_SIGNAL_COLOURS)]
            row = self._graphics.addPlot(row=i, col=0, enableMenu=False)
            row.setLabel("left", f"{sig['source']}:{sig['name']}", units=sig["unit"])
            row.hideButtons()
            row.getAxis("left").setWidth(_Y_AXIS_WIDTH)
            if i > 0:
                row.setXLink(self._rows[0])
            if i < len(signals) - 1:
                row.hideAxis("bottom")

            curve = row.plot(
                x=np.empty(0, dtype=np.float64),
                y=np.empty(0, dtype=np.float64),
                pen=pg.mkPen(color=colour, width=1),
                symbol=None,
                antialias=False,
                clipToView=True,
                autoDownsample=False,
                skipFiniteCheck=True,
            )
            # Connect viewport refresh for zoom-adaptive raw rendering
            row.sigXRangeChanged.connect(self._schedule_viewport_refresh)

            self._rows.append(row)
            self._curves.append(curve)
            self._signal_info.append(sig)

        # Last row shows time axis
        if self._rows:
            self._rows[-1].showAxis("bottom")
            self._rows[-1].setLabel("bottom", "Time", units="s")
            # Connect X-range change to strip chart sync
            self._rows[-1].sigXRangeChanged.connect(self._on_x_range_changed)

        self._graphics.setVisible(True)
        self._strip_chart.setVisible(bool(self._segment_defs))
        self._strip_chart.set_segments(self._segment_defs)

        if is_multi_source:
            self._rebuild_offset_controls()

        self._initial_build = True
        self._update_traces()
        self._initial_build = False
        self._update_apply_status()

    def _get_row_width_px(self) -> int:
        """Return the width of a plot row's ViewBox in pixels."""
        if self._rows:
            w = self._rows[0].getViewBox().width()
            if w and w > 0:
                return max(1, int(w))
        return 600

    def _decimate_for_view(
        self,
        info: Dict[str, Any],
        x_range: tuple[float, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (x, y) decimated for the current viewport.

        Uses the MinMaxPyramid when available (raw signals with many
        samples), otherwise returns the full arrays.  Applies the
        source-delay offset and optional normalization.
        """
        import math
        x_full = info["x"]
        y_full = info["y"]
        pyramid = info.get("pyramid")

        # A later device's local zero occurs at +delay on the protocol
        # clock. Convert the viewport back to local time before decimation.
        delay = self._effective_delays().get(info["source"], 0.0)

        if pyramid is not None and x_range is not None:
            # Map view range back to un-offset coordinates
            x_min = x_range[0] - delay
            x_max = x_range[1] - delay
            if not np.isfinite(x_min) or not np.isfinite(x_max) or x_max <= x_min:
                x_range = None

        if pyramid is not None and x_range is not None:
            plot_px = self._get_row_width_px()
            n = len(x_full)

            start = int(np.searchsorted(x_full, x_min, side="left"))
            stop = int(np.searchsorted(x_full, x_max, side="right"))
            visible_span = max(1, stop - start)
            pad = max(128, int(math.ceil(visible_span * 0.10)))
            start = max(0, start - pad)
            stop = min(n, stop + pad)

            indices, _ = pyramid.query(start, stop, plot_px)
            x = x_full[indices] + delay
            y = y_full[indices]
        elif pyramid is not None:
            # Full overview
            plot_px = self._get_row_width_px()
            indices, _ = pyramid.query(0, len(x_full), plot_px)
            x = x_full[indices] + delay
            y = y_full[indices]
        else:
            x = x_full + delay
            y = y_full.copy()

        # Normalize if requested
        if self._normalize and len(y) > 0:
            finite_y = np.isfinite(y)
            if bool(np.any(finite_y)):
                ymin = float(np.min(y[finite_y]))
                ymax = float(np.max(y[finite_y]))
                span = ymax - ymin
                if np.isfinite(span) and span > 0:
                    y = (y - ymin) / span
                else:
                    y = np.where(finite_y, 0.0, np.nan)

        return x, y

    def _update_traces(self) -> None:
        """Update all curve data with current offsets and normalization.

        Y-range is fixed after the initial build (or tier/normalize change)
        so that offset edits and pan/zoom don't trigger repeated auto-ranging.
        X auto-range only happens on the initial build.
        """
        # Get the current x-range (None on initial build → full overview)
        x_range = None
        if not self._initial_build and self._rows:
            vr = self._rows[0].getViewBox().viewRange()
            if vr and len(vr[0]) == 2:
                x_range = (float(vr[0][0]), float(vr[0][1]))

        for curve, info in zip(self._curves, self._signal_info):
            x, y = self._decimate_for_view(info, x_range)
            curve.setData(x=x, y=y)

        # Fix Y-ranges only on initial build (tier/normalize change rebuilds)
        if self._initial_build:
            for row in self._rows:
                if self._normalize:
                    row.setYRange(-0.05, 1.05, padding=0)
                else:
                    # Compute once from data, then lock
                    row.enableAutoRange(axis="y", enable=True)
                    row.enableAutoRange(axis="y", enable=False)

            # Auto-range X only on initial build
            if self._rows:
                self._rows[0].autoRange()

    def _schedule_viewport_refresh(self, *_args) -> None:
        """Debounce viewport refresh to avoid excessive redraws on pan/zoom."""
        self._viewport_refresh_timer.start()

    def _refresh_visible_data(self) -> None:
        """Re-decimate all raw curves for the current viewport."""
        if not self._rows:
            return
        vr = self._rows[0].getViewBox().viewRange()
        if not vr or len(vr[0]) < 2:
            return
        x_range = (float(vr[0][0]), float(vr[0][1]))

        for curve, info in zip(self._curves, self._signal_info):
            if info.get("pyramid") is None:
                continue  # beat-level or short signals — no re-decimation needed
            x, y = self._decimate_for_view(info, x_range)
            curve.setData(x=x, y=y)

    def _on_x_range_changed(self, view_box, x_range) -> None:
        """Sync strip chart with the plot's X range."""
        if x_range is None or len(x_range) < 2:
            return
        self._strip_chart.set_x_range(x_range[0], x_range[1])

    # ── Offset controls ──────────────────────────────────────────

    def _rebuild_offset_controls(self) -> None:
        """Rebuild the per-source offset controls grid."""
        # Clear existing
        while self._offset_layout.count():
            item = self._offset_layout.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()

        sources = sorted(self._preview_delays.keys())
        self._spinboxes: Dict[str, QDoubleSpinBox] = {}
        self._checkboxes: Dict[str, QCheckBox] = {}

        for row_idx, src in enumerate(sources):
            is_ref = (src == self._reference_source)

            cb = QCheckBox(src)
            cb.setToolTip("Use this delay in the preview and when applying to the session. Uncheck to use zero.")
            cb.setChecked(self._offset_enabled.get(src, True))
            cb.toggled.connect(lambda checked, s=src: self._on_offset_toggled(s, checked))
            self._offset_layout.addWidget(cb, row_idx, 0)
            self._checkboxes[src] = cb

            spin = QDoubleSpinBox()
            delay = self._preview_delays.get(src, 0.0)
            spin.setDecimals(3 if round(delay, 3) == delay else 9)
            spin.setRange(min(-3600.0, delay), max(3600.0, delay))
            spin.setToolTip("Positive seconds mean this device started later. Its trace moves to the right.")
            spin.setSuffix(" s")
            spin.setValue(delay)
            spin.setEnabled(not is_ref and cb.isChecked())
            spin.valueChanged.connect(lambda val, s=src: self._on_delay_changed(s, val))
            self._offset_layout.addWidget(spin, row_idx, 1)
            self._spinboxes[src] = spin

            if is_ref:
                ref_label = QLabel("(ref)")
                ref_label.setStyleSheet("color: #888888; font-size: 11px;")
                self._offset_layout.addWidget(ref_label, row_idx, 2)

    def _on_offset_toggled(self, source: str, checked: bool) -> None:
        self._offset_enabled[source] = checked
        self._spinboxes[source].setEnabled(checked and source != self._reference_source)
        self._update_traces()
        self._update_apply_status()

    def _on_delay_changed(self, source: str, value: float) -> None:
        self._preview_delays[source] = value
        self._update_traces()
        self._update_apply_status()

    # ── Tier / normalize / show-all toggles ──────────────────────

    def _on_tier_changed(self, button, checked: bool) -> None:
        if not checked:
            return  # only act on the newly-checked button
        self._tier = "beat" if button is self._rb_beat else "raw"
        self._rebuild_plot()

    def _on_normalize_changed(self, checked: bool) -> None:
        self._normalize = checked
        # Y-ranges change with normalize, so do a full rebuild
        self._rebuild_plot()

    def _on_show_all_changed(self, checked: bool) -> None:
        self._show_all = checked
        self._rebuild_plot()

    # ── Apply / Reset ────────────────────────────────────────────

    def _on_apply(self) -> None:
        """Copy preview delays to the session via signal."""
        self.delays_apply_requested.emit(self._effective_delays())

    def _on_reset(self) -> None:
        """Reload delays and checkbox states from session snapshot."""
        self._preview_delays = dict(self._session_delays)
        self._reference_source = self._session_reference
        self._offset_enabled = dict(
            getattr(self, "_session_offset_enabled", self._offset_enabled)
        )
        for src, spin in getattr(self, "_spinboxes", {}).items():
            spin.blockSignals(True)
            spin.setValue(self._preview_delays.get(src, 0.0))
            spin.setEnabled(self._offset_enabled.get(src, True) and src != self._reference_source)
            spin.blockSignals(False)
        for src, cb in getattr(self, "_checkboxes", {}).items():
            cb.blockSignals(True)
            cb.setChecked(self._offset_enabled.get(src, True))
            cb.blockSignals(False)
        self._update_traces()
        self._update_apply_status()
