"""
PoincarePanel — Poincare (return-map) scatter plot for beat-to-beat signals.

Plots X(n) vs X(n+1) with an identity line and SD1/SD2 ellipse.
Works with any signal (IBI, BP, SV, CO, etc.).
Supports click navigation, lasso classification, and per-point colouring.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QLabel, QMenu, QToolButton, QVBoxLayout, QWidget

from nova_desktop.tooltips import apply_contextual_tooltip, apply_tooltip
from nova_research.segment_stats import (
    compute_prv_poincare,
    filter_prv_ibi_values,
    prv_pair_positions,
)

# Colours — shared with main plot via constants
COLOR_VALID = (76, 175, 80, 200)       # green  — matches _PEN_CLEANED
COLOR_EXCLUDED = (255, 82, 82, 200)    # red    — clearly distinct from green
COLOR_SELECTED = (74, 158, 255, 245)   # blue   — selected pair highlight
MAX_DISPLAY_PAIRS = 20000
_LASSO_DRAG_PIXEL_THRESHOLD = 4
_LASSO_MIN_POINTS = 3


def poincare_skip_reason(signal: Any, *, session: Any = None, signal_id: str = "") -> str | None:
    """Only beat-level signals have meaningful successive-beat pairs here."""
    raw_signals = getattr(session, "raw_signals", {})
    if signal_id and isinstance(raw_signals, dict) and signal_id in raw_signals:
        return "select a beat-to-beat signal"
    metadata = getattr(signal, "metadata", {}) or {}
    category = str(metadata.get("signal_category", "")).split(".")[-1].upper()
    if category in {"ECG_RAW", "ACCELEROMETRY", "GYROSCOPY", "RESPIRATORY", "PPG", "LIGHT"}:
        return "select a beat-to-beat signal"
    try:
        n_points = len(signal.x_time_sec)
        rate = float(metadata.get("sampling_rate_hz", 0.0) or 0.0)
    except (AttributeError, TypeError, ValueError):
        return None
    if n_points >= 50000 and rate >= 10.0:
        return "select a beat-to-beat signal"
    return None


def prv_ibi_bounds_for_signal(signal: Any) -> tuple[float | None, float | None]:
    metadata = getattr(signal, "metadata", None) or getattr(signal, "processing_params", None)
    if not isinstance(metadata, dict):
        return None, None
    lower = metadata.get("prv_ibi_min_ms", metadata.get("min_rr_ms"))
    upper = metadata.get("prv_ibi_max_ms", metadata.get("max_rr_ms"))
    try:
        if lower is None and upper is None and "min_peak_distance_sec" in metadata:
            return (
                float(metadata["min_peak_distance_sec"]) * 1000,
                float(metadata.get("max_peak_distance_sec")) * 1000,
            )
        return float(lower) if lower is not None else None, float(upper) if upper is not None else None
    except (TypeError, ValueError):
        return None, None


class PoincarePanel(QWidget):
    """Interactive Poincare plot using pyqtgraph."""

    # Emitted when the user clicks a point: the plotted value index.
    point_selected = Signal(int)
    point_excluded = Signal(int)
    selection_cleared = Signal()
    selection_action_requested = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._signal_name: str = ""
        self._signal_id: str = ""
        self._flag_summary: str = ""
        self._pair_cache_key: tuple[int, tuple[int, ...], tuple[int, ...]] | None = None
        # Stored for click-mapping: pair_indices[i] is signal index of X(n)
        self._pair_indices: np.ndarray = np.array([], dtype=int)
        self._pair_x: np.ndarray = np.array([])
        self._pair_y: np.ndarray = np.array([])
        self._outlier_mask: np.ndarray = np.array([], dtype=bool)
        self._display_pair_positions: np.ndarray = np.array([], dtype=int)
        self._display_pair_x: np.ndarray = np.array([])
        self._display_pair_y: np.ndarray = np.array([])
        self._cloud_center: float = float("nan")
        self._selected_pair_index: int | None = None
        self._lasso_start_pos = None
        self._lasso_points: list[tuple[float, float]] = []
        self._lasso_active: bool = False
        self._lasso_item: Optional[pg.PlotDataItem] = None
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot_widget = pg.PlotWidget(title="Poincare Plot")
        self._plot_widget.setLabel("bottom", "X(n)")
        self._plot_widget.setLabel("left", "X(n+1)")
        self._plot_widget.setAspectLocked(True)
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_widget.setToolTip("")
        self._plot_widget.setStatusTip("")
        self._plot_widget.installEventFilter(self)

        self._plot_help_button = QToolButton(self._plot_widget)
        self._plot_help_button.setText("?")
        self._plot_help_button.setFixedSize(22, 22)
        self._plot_help_button.setAutoRaise(True)
        self._plot_help_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._plot_help_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._plot_help_button.setStyleSheet(
            "QToolButton { color: #dfe7f1; background: rgba(20, 20, 20, 150); "
            "border: 1px solid rgba(180, 190, 205, 130); border-radius: 11px; "
            "font-weight: 700; }"
            "QToolButton:hover { background: rgba(74, 158, 255, 120); }"
        )
        self._plot_help_button.raise_()

        # Valid points scatter (green)
        self._scatter_valid = pg.ScatterPlotItem(
            size=4, pen=pg.mkPen(None), brush=pg.mkBrush(*COLOR_VALID),
        )
        self._plot_widget.addItem(self._scatter_valid)

        # Excluded/outlier points scatter (red)
        self._scatter_excluded = pg.ScatterPlotItem(
            size=5, pen=pg.mkPen(None), brush=pg.mkBrush(*COLOR_EXCLUDED),
        )
        self._plot_widget.addItem(self._scatter_excluded)

        self._scatter_selected = pg.ScatterPlotItem(
            size=13,
            symbol="o",
            pen=pg.mkPen(color=COLOR_SELECTED, width=2),
            brush=pg.mkBrush(*COLOR_SELECTED[:3], 0),
        )
        self._scatter_selected.setZValue(30)
        self._scatter_selected.setVisible(False)
        self._plot_widget.addItem(self._scatter_selected)

        self._identity_line = pg.InfiniteLine(
            angle=45,
            pen=pg.mkPen(color=(255, 255, 255, 80), width=1, style=Qt.PenStyle.DashLine),
        )
        self._plot_widget.addItem(self._identity_line)

        self._ellipse_item: Optional[pg.PlotDataItem] = None

        self._plot_widget.viewport().installEventFilter(self)

        layout.addWidget(self._plot_widget)

        self._flag_summary_label = QLabel("")
        self._flag_summary_label.setWordWrap(True)
        self._flag_summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._flag_summary_label.setStyleSheet(
            "QLabel { color: #c4c8cc; font-size: 10px; padding: 2px 4px; }"
        )
        self._flag_summary_label.setVisible(False)
        layout.addWidget(self._flag_summary_label)

        apply_tooltip(
            self._plot_help_button,
            "Shows a Poincare (return-map) scatter plot of X(n) vs X(n+1)",
            "Green dots are included pairs. Red dots contain an excluded or flagged endpoint. "
            "The orange ellipse shows the SD1/SD2 variability shape. "
            "Click a point to show it on the main graph and highlight both views. "
            "Drag around points to lasso them for normal, ectopic, or exclude actions.",
        )
        self._position_help_button()

    def _position_help_button(self) -> None:
        button = getattr(self, "_plot_help_button", None)
        plot_widget = getattr(self, "_plot_widget", None)
        if button is None or plot_widget is None:
            return
        margin = 8
        button.move(max(margin, plot_widget.width() - button.width() - margin), margin)
        button.raise_()

    # ── public API ──────────────────────────────────────────────────

    @staticmethod
    def _values_cache_key(
        values: np.ndarray,
        cache_token: object | None = None,
    ) -> tuple:
        if cache_token is not None:
            return (values.shape, str(values.dtype), cache_token)
        # Poincare values are beat-level arrays, so a full content digest is
        # cheap and prevents stale scatter data after in-place manual edits.
        arr = np.ascontiguousarray(values, dtype=np.float64)
        digest = hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest()
        return (arr.shape, digest)

    @staticmethod
    def _display_positions(pair_count: int) -> np.ndarray:
        if pair_count <= 0:
            return np.array([], dtype=int)
        if pair_count <= MAX_DISPLAY_PAIRS:
            return np.arange(pair_count, dtype=int)
        return np.unique(
            np.linspace(0, pair_count - 1, MAX_DISPLAY_PAIRS, dtype=int),
        )

    @staticmethod
    def _coerce_outlier_mask(
        outlier_mask: Optional[np.ndarray],
        n: int,
    ) -> np.ndarray:
        mask = np.zeros(n, dtype=bool)
        if outlier_mask is None:
            return mask
        incoming = np.asarray(outlier_mask, dtype=bool).reshape(-1)
        count = min(n, incoming.size)
        if count > 0:
            mask[:count] = incoming[:count]
        return mask

    @staticmethod
    def _backend_prv_inputs(
        values: np.ndarray,
        outlier_mask: np.ndarray,
        prv_ibi_bounds: tuple[float | None, float | None] | None = None,
        timestamps: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, object], np.ndarray, np.ndarray]:
        analysis_values = np.asarray(values, dtype=float).reshape(-1).copy()
        if outlier_mask.size:
            count = min(analysis_values.size, outlier_mask.size)
            mask = np.zeros(analysis_values.size, dtype=bool)
            mask[:count] = outlier_mask[:count]
            analysis_values[mask] = np.nan
        min_ibi_ms, max_ibi_ms = prv_ibi_bounds or (None, None)
        # Separators have no timestamp. Preserve their index gaps when
        # passing the remaining finite clock coordinates to the backend.
        positions = np.flatnonzero(np.isfinite(analysis_values))
        retained = analysis_values[positions]
        times = None
        if timestamps is not None:
            clock = np.asarray(timestamps, dtype=float).reshape(-1)[positions]
            # Separate, overlapping windows need not share one increasing
            # clock. Their explicit separators still prevent cross-pairing.
            if np.isfinite(clock).all() and (np.diff(clock) > 0).all():
                times = clock
        bounds = {"min_ibi_ms": min_ibi_ms, "max_ibi_ms": max_ibi_ms, "timestamps": times}
        valid = filter_prv_ibi_values(retained, **bounds)
        metrics = compute_prv_poincare(retained, beat_indices=positions, **bounds)
        left, right = prv_pair_positions(retained, beat_indices=positions, **bounds)
        return (
            analysis_values,
            valid,
            metrics,
            retained[left],
            retained[right],
        )

    def update_data(
        self,
        values: np.ndarray,
        signal_name: str = "",
        outlier_mask: Optional[np.ndarray] = None,
        cache_token: object | None = None,
        signal_id: str | None = None,
        flag_summary: str = "",
        backend_metric_mode: str | None = None,
        scope_label: str = "",
        prv_ibi_bounds: tuple[float | None, float | None] | None = None,
        timestamps: np.ndarray | None = None,
    ) -> None:
        """Recompute and display the Poincare plot.

        Parameters
        ----------
        values : np.ndarray
            Signal values to plot. Use finite original coordinates when
            excluded beats should remain visible as red points; the
            ``outlier_mask`` controls which pairs are excluded from metrics.
        signal_name : str
            Display name for axis labels and title.
        signal_id : str, optional
            Canonical application signal id for edit actions.  This is
            included in lasso payloads so the receiver edits the data that
            was actually plotted, even if focus changes while the context
            menu is open.
        outlier_mask : np.ndarray, optional
            Boolean mask (``True`` = excluded/outlier).  If ``None``,
            all finite points are treated as valid.
        flag_summary : str, optional
            Short current-state explanation of what contributes to the red
            pair markers.
        backend_metric_mode : str, optional
            ``"prv_ms"`` routes title and ellipse metrics through the same
            physiologic IBI filtering and SD1/SD2 helper used by segment
            export. Other values use display-only Poincare geometry.
        scope_label : str, optional
            Human-readable analysis scope, e.g. ``"segment: baseline"``.
            Included in the title so users do not mistake a segment-local
            plot for a full-recording plot.
        """
        self._signal_name = signal_name
        self._signal_id = str(signal_id or "")
        self._flag_summary = str(flag_summary or "").strip()
        # A drag started on the previous signal or scope has no target here.
        if self._lasso_start_pos is not None:
            self._clear_lasso()
        self.clear_selection(emit=False)
        scope_suffix = f" - {str(scope_label).strip()}" if str(scope_label).strip() else ""

        if values is None or len(values) < 2:
            self.clear()
            return

        arr = np.asarray(values, dtype=float).reshape(-1)
        n = len(arr)

        outlier_mask = self._coerce_outlier_mask(outlier_mask, n)
        self._outlier_mask = outlier_mask

        # Build Poincare pairs — both X(n) and X(n+1) must be finite
        pair_cache_key = self._values_cache_key(arr, cache_token=cache_token)
        if pair_cache_key != self._pair_cache_key:
            finite = np.isfinite(arr)
            pair_ok = finite[:-1] & finite[1:]
            pair_indices = np.where(pair_ok)[0]

            if len(pair_indices) == 0:
                self.clear()
                return

            self._pair_cache_key = pair_cache_key
            self._pair_indices = pair_indices
            self._pair_x = arr[pair_indices]
            self._pair_y = arr[pair_indices + 1]
            self._display_pair_positions = self._display_positions(len(pair_indices))
            self._display_pair_x = self._pair_x[self._display_pair_positions]
            self._display_pair_y = self._pair_y[self._display_pair_positions]
        # A pair is excluded if either X(n) or X(n+1) is flagged
        pair_excluded = outlier_mask[self._pair_indices] | outlier_mask[self._pair_indices + 1]
        pair_valid = ~pair_excluded
        display_excluded = pair_excluded[self._display_pair_positions]
        display_valid = ~display_excluded
        self._apply_flag_summary(
            self._flag_summary,
            red_pair_count=int(np.sum(pair_excluded)),
            displayed_red_pair_count=int(np.sum(display_excluded)),
        )

        if pair_valid.any():
            self._cloud_center = float(np.nanmean(np.concatenate([
                self._pair_x[pair_valid], self._pair_y[pair_valid],
            ])))
        else:
            self._cloud_center = float(np.nanmean(np.concatenate([self._pair_x, self._pair_y])))

        # Update scatter items
        if display_valid.any():
            self._scatter_valid.setData(
                x=self._display_pair_x[display_valid],
                y=self._display_pair_y[display_valid],
            )
        else:
            self._scatter_valid.setData(x=[], y=[])

        if display_excluded.any():
            self._scatter_excluded.setData(
                x=self._display_pair_x[display_excluded],
                y=self._display_pair_y[display_excluded],
            )
        else:
            self._scatter_excluded.setData(x=[], y=[])

        # Axis labels
        short = signal_name if signal_name else "X"
        self._plot_widget.setLabel("bottom", f"{short}(n)")
        self._plot_widget.setLabel("left", f"{short}(n+1)")

        # SD1 / SD2 from valid pairs only — never fall back to excluded
        # pairs, as outlier-contaminated values distort variability.
        xv = self._pair_x[pair_valid] if pair_valid.any() else np.array([])
        yv = self._pair_y[pair_valid] if pair_valid.any() else np.array([])

        if backend_metric_mode == "prv_ms":
            (
                _analysis_values,
                _backend_valid,
                backend_metrics,
                backend_pair_x,
                backend_pair_y,
            ) = self._backend_prv_inputs(
                arr,
                outlier_mask,
                prv_ibi_bounds=prv_ibi_bounds,
                timestamps=timestamps,
            )
            n_valid = int(backend_metrics.get("PRV_nonlinear_n_valid", 0) or 0)
            sd1 = float(backend_metrics.get("PRV_SD1_ms", np.nan))
            sd2 = float(backend_metrics.get("PRV_SD2_ms", np.nan))
            if (
                len(backend_pair_x) >= 2
                and np.isfinite(sd1)
                and np.isfinite(sd2)
            ):
                bx = backend_pair_x
                by = backend_pair_y
                cx = float(np.mean(bx))
                cy = float(np.mean(by))
                if sd1 > 1e-12 or sd2 > 1e-12:
                    self._draw_ellipse(cx, cy, sd1, sd2)
                else:
                    self._remove_ellipse()
                self._plot_widget.setTitle(
                    f"Poincare ({short}){scope_suffix}   "
                    f"PRV SD1={sd1:.2f}   PRV SD2={sd2:.2f}"
                )
            else:
                self._remove_ellipse()
                if n_valid <= 0:
                    reason = "no backend-valid IBI values"
                elif n_valid < 10:
                    reason = f"{n_valid} backend-valid IBI values < 10"
                else:
                    reason = "backend PRV SD1/SD2 unavailable"
                self._plot_widget.setTitle(
                    f"Poincare ({short}){scope_suffix}   "
                    f"PRV SD1/SD2: N/A ({reason})"
                )
        elif len(xv) >= 2:
            # Display-only Poincare geometry for non-PRV signals. IBI/PRV
            # signals take the backend_metric_mode branch above. Compute both
            # axes directly from this exact retained adjacent-pair cloud: a
            # marginal SD over all retained values is not generally equivalent
            # when endpoints are asymmetric or pairs were removed.
            rotated_minor = (yv - xv) / np.sqrt(2.0)
            rotated_major = (yv + xv) / np.sqrt(2.0)
            sd1 = float(np.std(rotated_minor, ddof=1))
            sd2 = float(np.std(rotated_major, ddof=1))
            cx = float(np.mean(xv))
            cy = float(np.mean(yv))
            if sd1 > 1e-12 or sd2 > 1e-12:
                self._draw_ellipse(cx, cy, sd1, sd2)
            else:
                self._remove_ellipse()
            self._plot_widget.setTitle(
                f"Poincare ({short}){scope_suffix}   SD1={sd1:.2f}   SD2={sd2:.2f}"
            )
        else:
            self._remove_ellipse()
            if pair_valid.size > 0 and not pair_valid.any():
                self._plot_widget.setTitle(
                    f"Poincare ({short}){scope_suffix}   SD1/SD2: N/A (all excluded)"
                )
            else:
                self._plot_widget.setTitle(f"Poincare ({short}){scope_suffix}")

        self._plot_widget.enableAutoRange()
        # A click can arrive after a scope change but before the next paint.
        # Hit testing must use the visible bounds of the new pair cloud.
        self._plot_widget.getViewBox().updateAutoRange()

    def _apply_flag_summary(
        self,
        summary: str = "",
        *,
        red_pair_count: int | None = None,
        displayed_red_pair_count: int | None = None,
    ) -> None:
        summary = str(summary or "").strip()
        if red_pair_count is not None:
            pair_text = f"Red Poincare pairs: {int(red_pair_count)}."
            if (
                displayed_red_pair_count is not None
                and int(displayed_red_pair_count) != int(red_pair_count)
            ):
                pair_text = (
                    f"Red Poincare pairs: {int(displayed_red_pair_count)} displayed "
                    f"of {int(red_pair_count)} total."
                )
            summary = f"{summary} {pair_text}".strip()
        if summary:
            show_visible_summary = (
                red_pair_count is None
                or int(red_pair_count) > 0
                or "no excluded or flagged beats" not in summary.lower()
            )
            if show_visible_summary:
                self._flag_summary_label.setText(f"Red pairs use the current flag/exclusion mask: {summary}")
                self._flag_summary_label.setVisible(True)
            else:
                self._flag_summary_label.clear()
                self._flag_summary_label.setVisible(False)
            apply_contextual_tooltip(
                self._plot_help_button,
                summary,
                "Red dots are Poincare pairs where at least one endpoint is "
                "currently flagged or excluded. One flagged "
                "beat can therefore make the pair before it and the pair after "
                "it appear red. "
                "Marking selected points as normal restores detection/manual "
                "exclusions for the plotted signal.",
            )
            return
        self._flag_summary_label.clear()
        self._flag_summary_label.setVisible(False)
        apply_contextual_tooltip(self._plot_help_button)

    def show_message(self, signal_name: str, message: str) -> None:
        """Show a lightweight non-data state without retaining old points."""
        self.clear()
        short = signal_name if signal_name else "Signal"
        self._plot_widget.setTitle(f"Poincare ({short}) - {message}")

    def clear(self) -> None:
        self._scatter_valid.setData(x=[], y=[])
        self._scatter_excluded.setData(x=[], y=[])
        self._signal_name = ""
        self._signal_id = ""
        self._flag_summary = ""
        self._apply_flag_summary("")
        self._pair_cache_key = None
        self._pair_indices = np.array([], dtype=int)
        self._pair_x = np.array([])
        self._pair_y = np.array([])
        self._outlier_mask = np.array([], dtype=bool)
        self._display_pair_positions = np.array([], dtype=int)
        self._display_pair_x = np.array([])
        self._display_pair_y = np.array([])
        self._cloud_center = float("nan")
        self.clear_selection(emit=False)
        self._remove_ellipse()
        self._plot_widget.setTitle("Poincare Plot")
        self._plot_widget.setLabel("bottom", "X(n)")
        self._plot_widget.setLabel("left", "X(n+1)")
        self._clear_lasso()

    # ── click handling ───────────────────────────────────────────────

    def _selection_is_visible(self) -> bool:
        visible = getattr(self._scatter_selected, "isVisible", None)
        if callable(visible):
            try:
                return bool(visible())
            except Exception:
                return False
        return self._selected_pair_index is not None

    def clear_selection(self, *, emit: bool = True) -> None:
        had_selection = self._selected_pair_index is not None or self._selection_is_visible()
        self._selected_pair_index = None
        self._scatter_selected.setData(x=[], y=[])
        self._scatter_selected.setVisible(False)
        if emit and had_selection:
            self.selection_cleared.emit()

    @staticmethod
    def _drag_exceeds_threshold(start_pos, current_pos) -> bool:
        try:
            return (current_pos - start_pos).manhattanLength() >= _LASSO_DRAG_PIXEL_THRESHOLD
        except Exception:
            pass
        try:
            dx = float(current_pos.x()) - float(start_pos.x())
            dy = float(current_pos.y()) - float(start_pos.y())
        except Exception:
            return False
        return abs(dx) + abs(dy) >= _LASSO_DRAG_PIXEL_THRESHOLD

    def _plot_point_from_viewport_event(self, event) -> tuple[float, float, object] | None:
        if hasattr(event, "position"):
            pos_pt = event.position()
            view_pos = pos_pt.toPoint() if hasattr(pos_pt, "toPoint") else pos_pt
        else:
            view_pos = event.pos()
        scene_pos = self._plot_widget.mapToScene(view_pos)
        vb = self._plot_widget.plotItem.vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        point = vb.mapSceneToView(scene_pos)
        return float(point.x()), float(point.y()), view_pos

    def _ensure_lasso_item(self) -> pg.PlotDataItem:
        if self._lasso_item is None:
            self._lasso_item = pg.PlotDataItem(
                [],
                [],
                pen=pg.mkPen(color=(255, 193, 7, 230), width=1.5),
                connect="all",
            )
            self._lasso_item.setZValue(50)
            self._plot_widget.addItem(self._lasso_item, ignoreBounds=True)
        return self._lasso_item

    def _clear_lasso(self) -> None:
        self._lasso_start_pos = None
        self._lasso_points = []
        self._lasso_active = False
        if self._lasso_item is not None:
            self._lasso_item.setData([], [])
            self._lasso_item.setVisible(False)

    def _update_lasso_item(self) -> None:
        if len(self._lasso_points) < 2:
            return
        item = self._ensure_lasso_item()
        points = list(self._lasso_points)
        if len(points) >= _LASSO_MIN_POINTS:
            points.append(points[0])
        x = np.array([p[0] for p in points], dtype=float)
        y = np.array([p[1] for p in points], dtype=float)
        item.setData(x, y)
        item.setVisible(True)

    @staticmethod
    def _points_in_polygon(
        x_values: np.ndarray,
        y_values: np.ndarray,
        polygon: list[tuple[float, float]],
    ) -> np.ndarray:
        x = np.asarray(x_values, dtype=float).reshape(-1)
        y = np.asarray(y_values, dtype=float).reshape(-1)
        inside = np.zeros(x.shape, dtype=bool)
        if len(polygon) < _LASSO_MIN_POINTS or x.size == 0:
            return inside
        px = np.asarray([p[0] for p in polygon], dtype=float)
        py = np.asarray([p[1] for p in polygon], dtype=float)
        if not np.all(np.isfinite(px)) or not np.all(np.isfinite(py)):
            return inside
        j = len(px) - 1
        for i in range(len(px)):
            yi = py[i]
            yj = py[j]
            xi = px[i]
            xj = px[j]
            crosses = (yi > y) != (yj > y)
            denom = yj - yi
            if abs(float(denom)) < 1e-12:
                x_intersect = np.full_like(x, np.inf, dtype=float)
            else:
                x_intersect = (xj - xi) * (y - yi) / denom + xi
            inside ^= crosses & (x < x_intersect)
            j = i
        return inside

    def _lasso_pair_positions(self, polygon):
        return np.flatnonzero(self._points_in_polygon(self._pair_x, self._pair_y, polygon))

    def _selection_payload_for_polygon(
        self,
        polygon: list[tuple[float, float]],
    ) -> dict[str, np.ndarray] | None:
        if len(self._pair_indices) == 0:
            return None
        selected_positions = self._lasso_pair_positions(polygon)
        if not selected_positions.size:
            return None
        pair_indices = self._pair_indices[selected_positions].astype(int)
        signal_indices = []
        for source_pos in selected_positions:
            source_idx = int(source_pos)
            pair_idx = int(self._pair_indices[source_idx])
            signal_indices.append(
                self._selected_signal_index_for_pair(
                    pair_idx,
                    float(self._pair_x[source_idx]),
                    float(self._pair_y[source_idx]),
                )
            )
        return {
            "pair_indices": np.unique(pair_indices.astype(int)),
            "signal_indices": np.unique(np.asarray(signal_indices, dtype=int)),
        }

    def _lasso_selection_label(self, payload):
        return f"{len(payload['pair_indices'])} selected"

    def _prompt_lasso_action(self, selection_label: str, view_pos) -> str | None:
        menu = QMenu(self)
        act_ectopic = menu.addAction(f"Mark {selection_label} as ectopic")
        act_normal = menu.addAction(f"Mark {selection_label} as normal")
        act_exclude = menu.addAction(f"Exclude {selection_label}")
        menu.addSeparator()
        act_cancel = menu.addAction("Cancel")
        chosen = menu.exec(self._plot_widget.viewport().mapToGlobal(view_pos))
        if chosen is act_ectopic:
            return "ectopic"
        if chosen is act_normal:
            return "normal"
        if chosen is act_exclude:
            return "exclude"
        if chosen is act_cancel:
            return None
        return None

    def _emit_lasso_selection(
        self,
        polygon: list[tuple[float, float]],
        view_pos,
    ) -> None:
        payload = self._selection_payload_for_polygon(polygon)
        if payload is None:
            return
        # A context menu runs a nested Qt event loop. Discard its coordinates
        # if a different signal, segment or revision replaced the displayed data.
        original_mask = self._outlier_mask
        action = self._prompt_lasso_action(self._lasso_selection_label(payload), view_pos)
        if action is None or self._outlier_mask is not original_mask:
            return
        payload["action"] = action
        payload["signal_id"] = self._signal_id
        payload["signal_name"] = self._signal_name
        self.selection_action_requested.emit(payload)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._plot_widget and event.type() == QEvent.Type.Resize:
            self._position_help_button()
        if (self._lasso_start_pos is not None and event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key.Key_Escape):
            self._clear_lasso()
            event.accept()
            return True
        if obj is self._plot_widget.viewport() and self._handle_lasso_event(event):
            return True
        return super().eventFilter(obj, event)

    def _handle_lasso_event(self, event) -> bool:
        if len(self._pair_indices) == 0:
            return False
        event_type = event.type()
        if event_type == QEvent.Type.MouseButtonPress:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            mapped = self._plot_point_from_viewport_event(event)
            if mapped is None:
                return False
            x, y, view_pos = mapped
            self._plot_widget.setFocus(Qt.FocusReason.MouseFocusReason)
            self._lasso_start_pos = view_pos
            self._lasso_points = [(x, y)]
            self._lasso_active = False
            event.accept()
            return True

        if self._lasso_start_pos is None:
            return False

        if event_type == QEvent.Type.MouseMove:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._clear_lasso()
                return False
            mapped = self._plot_point_from_viewport_event(event)
            if mapped is None:
                event.accept()
                return True
            x, y, view_pos = mapped
            if self._lasso_active or self._drag_exceeds_threshold(
                self._lasso_start_pos,
                view_pos,
            ):
                self._lasso_active = True
                if not self._lasso_points or (x, y) != self._lasso_points[-1]:
                    self._lasso_points.append((x, y))
                self._update_lasso_item()
            event.accept()
            return True

        if event_type == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            mapped = self._plot_point_from_viewport_event(event)
            points = list(self._lasso_points)
            active = self._lasso_active and len(points) >= _LASSO_MIN_POINTS
            view_pos = self._lasso_start_pos
            if mapped is not None:
                x, y, view_pos = mapped
                if active and (x, y) != points[-1]:
                    points.append((x, y))
            self._clear_lasso()
            if active:
                self._emit_lasso_selection(points, view_pos)
            elif mapped is not None:
                x, y, _view_pos = mapped
                self._handle_click_at_point(x, y)
            event.accept()
            return True

        return False

    def _selected_signal_index_for_pair(
        self,
        pair_idx: int,
        xn_val: float,
        xn1_val: float,
    ) -> int:
        """Choose a navigation candidate; this display heuristic is not classification."""

        if self._outlier_mask.size > pair_idx + 1:
            xn_flagged = bool(self._outlier_mask[pair_idx])
            xn1_flagged = bool(self._outlier_mask[pair_idx + 1])
            if xn1_flagged and not xn_flagged:
                return pair_idx + 1
            if xn_flagged and not xn1_flagged:
                return pair_idx

        if not np.isfinite(self._cloud_center):
            return pair_idx
        if abs(xn1_val - self._cloud_center) > abs(xn_val - self._cloud_center):
            return pair_idx + 1
        return pair_idx

    def _handle_click_at_point(self, click_x: float, click_y: float) -> None:
        # Normalise distances by visible range
        vr = self._plot_widget.viewRange()
        x_range = max(vr[0][1] - vr[0][0], 1e-10)
        y_range = max(vr[1][1] - vr[1][0], 1e-10)

        if len(self._display_pair_positions) == 0:
            self.clear_selection()
            return

        dx = (self._display_pair_x - click_x) / x_range
        dy = (self._display_pair_y - click_y) / y_range
        dist = dx ** 2 + dy ** 2

        # A neighbouring pair just outside the zoom must not win a click on
        # empty space. Red points are drawn above green ones at the same spot.
        visible = (
            (self._display_pair_x >= vr[0][0]) & (self._display_pair_x <= vr[0][1])
            & (self._display_pair_y >= vr[1][0]) & (self._display_pair_y <= vr[1][1])
        )
        dist[~visible] = np.inf
        nearest = int(np.argmin(dist))

        # 5 % of view tolerance
        if dist[nearest] > 0.05 ** 2:
            self.clear_selection()
            return

        tied = np.flatnonzero(dist == dist[nearest])
        if tied.size > 1:
            pairs = self._pair_indices[self._display_pair_positions[tied]]
            red = self._outlier_mask[pairs] | self._outlier_mask[pairs + 1]
            if red.any():
                nearest = int(tied[red.argmax()])

        # Choose a candidate endpoint for navigation. On the Poincare plot,
        # X-axis = X(n) and Y-axis = X(n+1). If neither endpoint is already
        # flagged, the endpoint farther from the display cloud centre is used.
        # This distance heuristic does not detect or classify an outlier.
        source_pos = int(self._display_pair_positions[nearest])
        pair_idx = int(self._pair_indices[source_pos])
        xn_val = self._pair_x[source_pos]
        xn1_val = self._pair_y[source_pos]
        if pair_idx == self._selected_pair_index and self._selection_is_visible():
            self.clear_selection()
            return
        self._selected_pair_index = pair_idx
        self._scatter_selected.setData(x=[float(xn_val)], y=[float(xn1_val)])
        self._scatter_selected.setVisible(True)
        signal_index = self._selected_signal_index_for_pair(pair_idx, xn_val, xn1_val)
        self.point_selected.emit(signal_index)

    def _on_click(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if len(self._pair_indices) == 0:
            return

        pos = event.scenePos()
        vb = self._plot_widget.plotItem.vb
        if not vb.sceneBoundingRect().contains(pos):
            return

        mouse_pt = vb.mapSceneToView(pos)
        self._handle_click_at_point(float(mouse_pt.x()), float(mouse_pt.y()))

    # ── ellipse drawing ─────────────────────────────────────────────

    def _draw_ellipse(self, cx: float, cy: float, sd1: float, sd2: float) -> None:
        self._remove_ellipse()

        theta = np.linspace(0, 2 * np.pi, 120)
        cos45 = np.cos(np.pi / 4)
        sin45 = np.sin(np.pi / 4)

        ex = sd2 * np.cos(theta)
        ey = sd1 * np.sin(theta)

        rx = cx + ex * cos45 - ey * sin45
        ry = cy + ex * sin45 + ey * cos45

        self._ellipse_item = self._plot_widget.plot(
            rx, ry,
            pen=pg.mkPen(color=(255, 152, 0, 200), width=2),
        )

    def _remove_ellipse(self) -> None:
        if self._ellipse_item is not None:
            self._plot_widget.removeItem(self._ellipse_item)
            self._ellipse_item = None
