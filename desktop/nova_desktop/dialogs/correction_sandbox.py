"""
CorrectionSandboxDialog — interactive detection/interpolation preview.

**Interactive tab**
    Embeds the full SettingsPanel so users can adjust every detection and
    interpolation parameter via sliders and dropdowns, see the effect
    immediately on side-by-side raw-vs-cleaned plots, and choose to
    apply the result or cancel.

**Multiverse tab**
    Runs *every* detection method at three sensitivity tiers
    (aggressive / moderate / conservative) and *every* interpolation
    method on the same signal, overlaying the results on shared plots
    so the user can directly compare behaviour.

All computation is delegated to :func:`nova_services.detection.detect_signal_series`,
:func:`nova_services.interpolation.interpolate_signal`, and
:func:`nova_services.detection.compute_detection_envelope` — the exact
same functions used by the main detection pipeline — so the sandbox
never diverges from the production processing path.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, QTimer, Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_research.signal_identity import format_display_name
from nova_desktop.widgets.settings_panel import SettingsPanel
from nova_desktop.workers.base_worker import BaseWorker
from nova_services.detection import (
    _WINDOWED_ENVELOPE_METHODS,
    SignalSeriesDetectionResult,
    compute_detection_envelope,
    detect_signal_series,
)
from nova_services.interpolation import interpolate_signal
from nova_services.signal_model import SessionSignals, SignalSeries

logger = logging.getLogger(__name__)

# Debounce interval (ms) so rapid slider drags don't trigger dozens
# of back-to-back re-computations.
_RECOMPUTE_DEBOUNCE_MS = 200

_PEN_ENVELOPE_REFERENCE = pg.mkPen(color=(170, 180, 190, 95), width=1)
_BRUSH_ENVELOPE_REFERENCE = pg.mkBrush(150, 170, 190, 58)
_PEN_TREND_REFERENCE = pg.mkPen(color=(205, 210, 215, 115), width=1)


# ── Multiverse preset definitions ──────────────────────────────────

def _build_detection_presets() -> list[dict[str, Any]]:
    """Build the grid of detection presets.

    Each parametric method gets three tiers that co-vary window size
    and threshold so that the user sees the full sensitivity range:

    * **aggressive** — small window, low threshold -> more outliers
    * **moderate**   — balanced defaults
    * **conservative** — large window, high threshold -> fewer outliers

    NK2 methods have no tuneable parameters, so they appear once each.

    The ``filter`` and ``window_unit`` keys are **not** set here —
    they are inherited from the user's Interactive-tab settings at
    run time so that the comparison is fair across methods.
    """
    presets: list[dict[str, Any]] = []
    for display, method, tiers in [
        ("MAD", "mad", [
            ("aggressive", 50, 2.0),
            ("moderate", 100, 2.5),
            ("conservative", 200, 3.0),
        ]),
        ("Hampel", "hampel", [
            ("aggressive", 5, 2.0),
            ("moderate", 7, 2.5),
            ("conservative", 11, 3.0),
        ]),
        ("Z-score", "zscore", [
            ("aggressive", 50, 2.0),
            ("moderate", 100, 2.5),
            ("conservative", 200, 3.0),
        ]),
        ("Boxplot", "boxplot", [
            ("aggressive", 50, 1.0),
            ("moderate", 100, 1.5),
            ("conservative", 200, 2.0),
        ]),
    ]:
        for tier_name, window, threshold in tiers:
            presets.append({
                "label": f"{display} {tier_name} (w={window}, t={threshold})",
                "method": method,
                "window": window,
                "threshold": threshold,
                # filter + window_unit injected at run time
            })
    # Non-parametric methods — single entry each
    presets.append({
        "label": "NK2 SD",
        "method": "nk2_sd",
        "window": 100, "threshold": 3.0,
    })
    presets.append({
        "label": "NK2 RR Fix",
        "method": "nk2_rr_fix",
        "window": 100, "threshold": 3.0,
    })
    return presets


_DETECTION_PRESETS = _build_detection_presets()

# Colours grouped by method family (three shades per parametric
# method, one shade each for the two NK2 methods).
_DETECTION_COLORS: list[tuple[int, int, int]] = [
    # MAD — reds
    (255, 82, 82),
    (229, 115, 115),
    (183, 28, 28),
    # Hampel — oranges
    (255, 167, 38),
    (245, 124, 0),
    (230, 81, 0),
    # Z-score — greens
    (105, 240, 174),
    (76, 175, 80),
    (27, 94, 32),
    # Boxplot — purples
    (179, 136, 255),
    (126, 87, 194),
    (69, 39, 160),
    # NK2
    (0, 176, 255),
    (233, 30, 99),
]

_INTERP_METHODS = ["linear", "pchip", "cubic", "monotone_cubic", "quadratic"]

_INTERP_LABELS: dict[str, str] = {
    "linear": "Linear",
    "pchip": "PCHIP",
    "cubic": "Cubic spline",
    "monotone_cubic": "Monotone cubic",
    "quadratic": "Quadratic",
}

_INTERP_COLORS: list[tuple[int, int, int]] = [
    (255, 167, 38),
    (76, 175, 80),
    (156, 39, 176),
    (0, 188, 212),
    (239, 83, 80),
]


# ====================================================================
# Helper: clear a pyqtgraph legend without leaving stale entries
# ====================================================================

def _reset_legend(plot_widget: pg.PlotWidget) -> None:
    """Remove all entries from the legend (if any) after a plot clear.

    ``PlotWidget.clear()`` removes data items but does **not** clear
    the legend entries or set ``plotItem.legend`` to ``None``.  Calling
    ``addLegend()`` after ``clear()`` silently returns the stale
    legend, so new ``name=`` plots accumulate duplicate entries.

    This helper clears the existing legend entries so that subsequent
    named plots create a fresh legend.
    """
    legend = plot_widget.plotItem.legend
    if legend is not None:
        legend.clear()


def _aligned_plot_xy(
    x_values: Any,
    y_values: Any,
    *,
    finite_y: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned plot arrays, dropping rows with invalid x values."""
    if x_values is None or y_values is None:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    try:
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        y = np.asarray(y_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    n = min(len(x), len(y))
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    x = x[:n]
    y = y[:n]
    keep = np.isfinite(x)
    if finite_y:
        keep &= np.isfinite(y)
    return x[keep], y[keep]


def _aligned_envelope_xy(
    x_values: Any,
    upper_values: Any,
    lower_values: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return aligned envelope arrays for pyqtgraph curves/fill items."""
    if x_values is None or upper_values is None or lower_values is None:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty
    try:
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        upper = np.asarray(upper_values, dtype=np.float64).reshape(-1)
        lower = np.asarray(lower_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty
    n = min(len(x), len(upper), len(lower))
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty
    x = x[:n]
    upper = upper[:n]
    lower = lower[:n]
    keep = np.isfinite(x)
    return x[keep], upper[keep], lower[keep]


def _aligned_masked_plot_xy(
    x_values: Any,
    y_values: Any,
    mask_values: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite scatter points after aligning x, y, and a mask."""
    if x_values is None or y_values is None or mask_values is None:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    try:
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        y = np.asarray(y_values, dtype=np.float64).reshape(-1)
        mask = np.asarray(mask_values, dtype=bool).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    n = min(len(x), len(y), len(mask))
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    x = x[:n]
    y = y[:n]
    mask = mask[:n]
    keep = mask & np.isfinite(x) & np.isfinite(y)
    return x[keep], y[keep]


def _is_detection_preset_enabled_by_default(preset: dict[str, Any]) -> bool:
    method = str(preset.get("method", ""))
    label = str(preset.get("label", "")).lower()
    return method.startswith("nk2") or "moderate" in label


def _envelope_unavailable_message(settings: Dict[str, Any]) -> str | None:
    """Return why *settings* has no detection envelope, or None if it has one.

    The absence of the grey detection band must be explained: an unexplained
    missing band reads as "the detector found no boundary here" instead of
    "this detector defines no boundary".
    """
    method = str(
        _require_sandbox_setting(
            settings, "method", context="Correction sandbox envelope",
        )
    )
    if method in _WINDOWED_ENVELOPE_METHODS:
        return None
    return (
        f"No detection envelope for method '{method}' — this detector does "
        "not define a windowed boundary band, so the grey band is omitted."
    )


def _require_sandbox_setting(
    settings: Dict[str, Any],
    key: str,
    *,
    context: str,
) -> Any:
    if key not in settings:
        raise ValueError(
            f"{context} requires '{key}' in settings. "
            "All sandbox parameters must be supplied explicitly."
        )
    return settings[key]


@dataclass
class _SandboxRecomputePayload:
    result: SignalSeriesDetectionResult
    settings: dict[str, Any]
    det_only_signal: SignalSeries
    cleaned: np.ndarray
    burden: dict[str, Any]
    env_center: np.ndarray | None
    env_upper: np.ndarray | None
    env_lower: np.ndarray | None
    env_message: str | None


class _SandboxRecomputeWorker(BaseWorker):
    def __init__(
        self,
        signal: SignalSeries,
        settings: Dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._signal = signal
        self._settings = dict(settings)

    def do_work(self) -> _SandboxRecomputePayload:
        total = 3
        self.progress.emit(0, total, "Detecting outliers...")
        self.check_cancelled()
        det_result = detect_signal_series(self._signal, self._settings)
        det_only_signal = det_result.signal

        interp_method = self._settings.get("interpolation", "none")
        interp_msg = (
            f"Interpolating with {interp_method}..."
            if interp_method != "none"
            else "Skipping interpolation..."
        )
        self.progress.emit(1, total, interp_msg)
        self.check_cancelled()
        if interp_method != "none" and det_result.signal.y_cleaned is not None:
            max_gap_sec = float(
                _require_sandbox_setting(
                    self._settings,
                    "max_gap_sec",
                    context="Correction sandbox interpolation",
                )
            )
            max_gap_beats = int(
                _require_sandbox_setting(
                    self._settings,
                    "max_gap_beats",
                    context="Correction sandbox interpolation",
                )
            )
            det_result.signal = interpolate_signal(
                det_result.signal,
                method=interp_method,
                max_gap_sec=max_gap_sec,
                max_gap_beats=max_gap_beats,
            )

        self.progress.emit(2, total, "Computing envelope...")
        self.check_cancelled()
        env_center = None
        env_upper = None
        env_lower = None
        # A detector without a windowed boundary band is a known condition,
        # not an error: report it instead of computing and swallowing.  Any
        # other envelope failure propagates to BaseWorker.error so it reaches
        # _on_recompute_error rather than silently blanking the band.
        env_message = _envelope_unavailable_message(self._settings)
        if env_message is None:
            env = det_result.get_envelope(self._settings)
            if env is not None:
                env_center = env.get("center")
                env_upper = env["upper"]
                env_lower = env["lower"]

        cleaned = (
            det_result.signal.y_cleaned
            if det_result.signal.y_cleaned is not None
            else self._signal.y_original.copy()
        )
        self.progress.emit(total, total, "Preview ready")
        return _SandboxRecomputePayload(
            result=det_result,
            settings=self._settings,
            det_only_signal=det_only_signal,
            cleaned=cleaned,
            burden=det_result.burden,
            env_center=env_center,
            env_upper=env_upper,
            env_lower=env_lower,
            env_message=env_message,
        )


class _SandboxMultiverseWorker(BaseWorker):
    partial = Signal(object)

    def __init__(
        self,
        signal: SignalSeries,
        base_settings: Dict[str, Any],
        det_only_signal: SignalSeries | None,
        detection_specs: list[dict[str, Any]],
        interpolation_specs: list[dict[str, Any]],
        show_envelope: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._signal = signal
        self._base_settings = dict(base_settings)
        self._det_only_signal = det_only_signal
        self._detection_specs = [dict(spec) for spec in detection_specs]
        self._interpolation_specs = [dict(spec) for spec in interpolation_specs]
        self._show_envelope = show_envelope

    def do_work(self) -> dict[str, int]:
        total = (
            len(self._detection_specs)
            + len(self._interpolation_specs)
            + 1
            + (1 if self._show_envelope else 0)
        )
        step = 0

        if self._show_envelope:
            self.progress.emit(step, total, "Computing comparison envelope...")
            self.check_cancelled()
            # Same split as the interactive tab: a detector without a
            # windowed boundary band is reported, everything else propagates.
            env_message = _envelope_unavailable_message(self._base_settings)
            if env_message is not None:
                self.partial.emit(
                    {
                        "kind": "envelope_unavailable",
                        "message": env_message,
                    }
                )
            else:
                env_signal = self._signal
                if (
                    self._det_only_signal is not None
                    and self._det_only_signal.signal_id == self._signal.signal_id
                ):
                    env_signal = self._det_only_signal
                env = compute_detection_envelope(env_signal, self._base_settings)
                if env is not None:
                    self.partial.emit(
                        {
                            "kind": "envelope",
                            "upper": env["upper"],
                            "lower": env["lower"],
                        }
                    )
            step += 1

        shared_filter = _require_sandbox_setting(
            self._base_settings,
            "filter",
            context="Multiverse detection comparison",
        )
        shared_window_unit = _require_sandbox_setting(
            self._base_settings,
            "window_unit",
            context="Multiverse detection comparison",
        )
        finite_mask = np.isfinite(self._signal.y_original)

        for spec in self._detection_specs:
            self.progress.emit(step, total, f"Detection: {spec['label']}")
            self.check_cancelled()
            run_settings: Dict[str, Any] = {
                "method": spec["method"],
                "window": spec["window"],
                "threshold": spec["threshold"],
                "filter": shared_filter,
                "window_unit": shared_window_unit,
                "use_detrend": bool(self._base_settings.get("use_detrend", False)),
                "detrend_window": self._base_settings.get("detrend_window", 100),
            }
            try:
                result = detect_signal_series(self._signal, run_settings)
                mask = result.signal.outlier_flags
                plot_mask = None
                if mask is not None:
                    plot_mask = mask & finite_mask
                self.partial.emit(
                    {
                        "kind": "detection",
                        "index": spec["index"],
                        "plot_mask": plot_mask,
                        "pct": result.burden.get("pct_removed", 0.0),
                        "n_out": int(mask.sum()) if mask is not None else 0,
                    }
                )
            except Exception as exc:
                self.partial.emit(
                    {
                        "kind": "detection_error",
                        "index": spec["index"],
                        "error": str(exc),
                    }
                )
            step += 1

        self.progress.emit(step, total, "Preparing interpolation base...")
        self.check_cancelled()
        try:
            if (
                self._det_only_signal is not None
                and self._det_only_signal.signal_id == self._signal.signal_id
            ):
                base_signal = self._det_only_signal
            else:
                base_signal = detect_signal_series(
                    self._signal, self._base_settings,
                ).signal
            cleaned = base_signal.y_cleaned
            self.partial.emit(
                {
                    "kind": "interpolation_base",
                    "cleaned": cleaned,
                }
            )
        except Exception as exc:
            self.partial.emit(
                {
                    "kind": "interpolation_base_error",
                    "error": str(exc),
                }
            )
            step += 1
            self.progress.emit(total, total, "Comparison complete")
            return {
                "detections": len(self._detection_specs),
                "interpolations": 0,
            }
        step += 1

        if cleaned is None:
            self.progress.emit(total, total, "Comparison complete")
            return {
                "detections": len(self._detection_specs),
                "interpolations": 0,
            }

        if self._interpolation_specs:
            max_gap_sec = float(
                _require_sandbox_setting(
                    self._base_settings,
                    "max_gap_sec",
                    context="Multiverse interpolation comparison",
                )
            )
            max_gap_beats = int(
                _require_sandbox_setting(
                    self._base_settings,
                    "max_gap_beats",
                    context="Multiverse interpolation comparison",
                )
            )
            for spec in self._interpolation_specs:
                self.progress.emit(step, total, f"Interpolation: {spec['label']}")
                self.check_cancelled()
                try:
                    interpolated = interpolate_signal(
                        base_signal,
                        method=spec["method"],
                        max_gap_sec=max_gap_sec,
                        max_gap_beats=max_gap_beats,
                    )
                    self.partial.emit(
                        {
                            "kind": "interpolation",
                            "index": spec["index"],
                            "y_cleaned": interpolated.y_cleaned,
                        }
                    )
                except Exception as exc:
                    self.partial.emit(
                        {
                            "kind": "interpolation_error",
                            "index": spec["index"],
                            "error": str(exc),
                        }
                    )
                step += 1

        self.progress.emit(total, total, "Comparison complete")
        return {
            "detections": len(self._detection_specs),
            "interpolations": len(self._interpolation_specs),
        }


# ====================================================================
# Main dialog
# ====================================================================

class CorrectionSandboxDialog(QDialog):
    """Modal dialog with *Interactive* and *Multiverse* tabs.

    Parameters
    ----------
    signal : SignalSeries
        The signal to preview (not mutated).
    settings : dict
        Current detection + interpolation settings for the signal.
    parent : QWidget, optional
    """

    def __init__(
        self,
        signal: SignalSeries,
        settings: Dict[str, Any],
        parent: Optional[QWidget] = None,
        session_signals: Optional[SessionSignals] = None,
        snapshot_fn: Any = None,
        app_state: Any = None,
        main_window: Any = None,
    ) -> None:
        super().__init__(parent)
        self._signal = signal
        self._initial_settings = dict(settings)
        self._session_signals = session_signals
        self._snapshot_fn = snapshot_fn
        self._app_state = app_state
        self._main_window = main_window
        self._ai_chat_dialog: Any = None

        # Result populated after each re-computation
        self._last_result: SignalSeriesDetectionResult | None = None
        self._last_result_settings: dict[str, Any] | None = None
        self._last_cleaned: np.ndarray | None = None
        self._last_burden: dict | None = None
        # Why the detection band is absent, when it is (persistent surface —
        # an unexplained missing band reads as "no outlying range here").
        self._last_env_message: str | None = None
        # Pre-interpolation signal kept separately for the multiverse
        # interpolation comparison (the post-interpolation signal has
        # outlier_flags cleared for filled positions, so feeding it
        # back into interpolate_signal() would produce no-op results).
        self._last_det_only_signal: SignalSeries | None = None
        self._recompute_worker: _SandboxRecomputeWorker | None = None
        self._recompute_pending = False

        self.setWindowTitle("Correction Sandbox")
        self.setMinimumSize(1200, 650)
        self._build_ui(settings)

        # Debounce timer for settings changes
        self._recompute_timer = QTimer(self)
        self._recompute_timer.setSingleShot(True)
        self._recompute_timer.setInterval(_RECOMPUTE_DEBOUNCE_MS)
        self._recompute_timer.timeout.connect(self._recompute)

        # Connect settings panel
        self._settings_panel.settings_changed.connect(self._on_settings_changed)

        # Track whether the multiverse needs a refresh
        self._multiverse_stale = True

        # Initial computation
        self._recompute()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self, settings: Dict[str, Any]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # Header row: static label when one signal, dropdown when multiple
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        sig_label = QLabel("Signal:")
        sig_label.setProperty("heading", True)
        header_row.addWidget(sig_label)

        self._signal_header_combo: QComboBox | None = None
        self._signal_header_label: QLabel | None = None

        if (
            self._session_signals is not None
            and len(self._session_signals.signals) > 1
        ):
            self._signal_header_combo = QComboBox()
            self._signal_header_combo.setMinimumWidth(220)
            for sid in sorted(self._session_signals.signals.keys()):
                self._signal_header_combo.addItem(
                    format_display_name(sid), userData=sid,
                )
            idx = self._signal_header_combo.findData(self._signal.signal_id)
            if idx >= 0:
                self._signal_header_combo.setCurrentIndex(idx)
            self._signal_header_combo.currentIndexChanged.connect(
                self._on_signal_header_combo_changed,
            )
            header_row.addWidget(self._signal_header_combo)
        else:
            self._signal_header_label = QLabel(self._signal.name)
            self._signal_header_label.setProperty("heading", True)
            header_row.addWidget(self._signal_header_label)

        header_row.addStretch()
        layout.addLayout(header_row)

        # Progress/status widgets live at dialog level so they never resize the graph area
        self._interactive_status_label = QLabel("Updating preview...")
        self._interactive_status_label.setStyleSheet(
            "color: #999; font-size: 8pt; padding: 2px 4px;",
        )
        self._interactive_status_label.hide()
        self._interactive_progress = QProgressBar()
        self._interactive_progress.setTextVisible(False)
        self._interactive_progress.setMaximumWidth(150)
        self._interactive_progress.hide()

        # Tabs
        self._tabs = QTabWidget()
        self._tabs.addTab(
            self._build_interactive_tab(settings), "Interactive",
        )
        self._multiverse = _MultiverseWidget(
            self._signal, session_signals=self._session_signals,
        )
        self._tabs.addTab(self._multiverse, "Multiverse")
        self._tabs.currentChanged.connect(self._on_tab_changed)
        layout.addWidget(self._tabs, stretch=1)

        # Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setContentsMargins(0, 0, 0, 0)

        # Ask AI button (only visible when AI dependencies are available)
        self._btn_ask_ai = QPushButton("Ask AI...")
        self._btn_ask_ai.setToolTip(
            "Open the AI assistant with full awareness of your sandbox "
            "state, study context, and detection best practices"
        )
        self._btn_ask_ai.setVisible(self._snapshot_fn is not None)
        self._btn_ask_ai.clicked.connect(self._on_ask_ai)
        btn_layout.addWidget(self._btn_ask_ai)
        btn_layout.addWidget(self._interactive_status_label)
        btn_layout.addWidget(self._interactive_progress)
        btn_layout.addStretch()

        btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply
            | QDialogButtonBox.StandardButton.Reset
            | QDialogButtonBox.StandardButton.Cancel
        )
        self._btn_apply = btn_box.button(QDialogButtonBox.StandardButton.Apply)
        self._btn_reset = btn_box.button(QDialogButtonBox.StandardButton.Reset)
        self._btn_apply.clicked.connect(self.accept)
        self._btn_reset.clicked.connect(
            self._reset_settings,
        )
        btn_box.rejected.connect(self.reject)
        apply_tooltip(
            self._btn_apply,
            "Accept the current sandbox settings and commit the detection result to the "
            "real signal.",
            "Commits the preview for this signal and clears its previous sample "
            "corrections and undo history. The original measurements are preserved. "
            "Apply becomes available when the current settings have been computed.",
        )
        apply_tooltip(
            self._btn_reset,
            "Revert every sandbox control to the values it had when the sandbox was opened.",
            "Discards any in-progress parameter edits and re-runs the preview against the "
            "original settings. Does NOT touch the active signal's committed state — for "
            "that, close the sandbox without clicking Apply.",
        )
        btn_layout.addWidget(btn_box)
        layout.addLayout(btn_layout)
        self._btn_apply.setEnabled(False)

    # ── Interactive tab ─────────────────────────────────────────────

    def _build_interactive_tab(self, settings: Dict[str, Any]) -> QWidget:
        tab = QWidget()
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(0, 0, 0, 0)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Settings panel
        self._settings_panel = SettingsPanel()
        self._settings_panel.set_settings(settings)
        self._settings_panel.apply_all_button.setVisible(False)
        self._settings_panel.setMinimumWidth(260)
        self._settings_panel.setMaximumWidth(340)
        main_splitter.addWidget(self._settings_panel)

        # Plots
        plots_container = QWidget()
        plots_layout = QVBoxLayout(plots_container)
        plots_layout.setContentsMargins(0, 0, 0, 0)

        plot_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Raw plot
        raw_container = QWidget()
        raw_lay = QVBoxLayout(raw_container)
        raw_lay.setContentsMargins(0, 0, 0, 0)
        raw_label = QLabel("Raw")
        raw_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        raw_lay.addWidget(raw_label)
        self._raw_plot = pg.PlotWidget()
        self._raw_plot.setLabel("bottom", "Time", units="s")
        self._raw_plot.setLabel("left", self._signal.name)
        self._raw_plot.showGrid(x=True, y=True, alpha=0.3)
        raw_lay.addWidget(self._raw_plot)
        plot_splitter.addWidget(raw_container)

        # Cleaned plot
        clean_container = QWidget()
        clean_lay = QVBoxLayout(clean_container)
        clean_lay.setContentsMargins(0, 0, 0, 0)
        clean_label = QLabel("Cleaned")
        clean_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        clean_lay.addWidget(clean_label)
        self._clean_plot = pg.PlotWidget()
        self._clean_plot.setLabel("bottom", "Time", units="s")
        self._clean_plot.setLabel("left", self._signal.name)
        self._clean_plot.showGrid(x=True, y=True, alpha=0.3)
        clean_lay.addWidget(self._clean_plot)
        plot_splitter.addWidget(clean_container)

        self._clean_plot.setXLink(self._raw_plot)
        plots_layout.addWidget(plot_splitter, stretch=1)

        self._burden_label = QLabel("")
        self._burden_label.setStyleSheet(
            "color: #999; font-size: 8pt; padding: 2px 4px;",
        )
        plots_layout.addWidget(self._burden_label)


        main_splitter.addWidget(plots_container)
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        tab_layout.addWidget(main_splitter)

        apply_tooltip(
            self._raw_plot,
            "Shows the original raw signal trace",
            "The subtle grey band shows the non-outlying detection range. "
            "Colour markers show the values flagged as outliers.",
        )
        apply_tooltip(
            self._clean_plot,
            "Shows the cleaned signal after outlier removal and "
            "interpolation",
            "Compare with the raw plot to evaluate how well the "
            "detection settings are working.",
        )
        return tab

    # ── Tab switching ───────────────────────────────────────────────

    def _on_tab_changed(self, index: int) -> None:
        if index == 1 and self._multiverse_stale:
            # If a debounced recompute is pending, flush it now so
            # that _last_det_only_signal matches the current settings.
            if self._recompute_timer.isActive():
                self._recompute_timer.stop()
                self._recompute()
                return
            self._maybe_refresh_visible_multiverse()

    # ── Settings interaction ────────────────────────────────────────

    def _on_settings_changed(self, _settings: dict) -> None:
        """Debounce rapid slider changes before recomputing."""
        self._recompute_timer.start()
        self._update_apply_enabled()
        self._multiverse_stale = True

    def _reset_settings(self) -> None:
        """Restore the selected signal's original settings and recompute."""
        self._settings_panel.set_settings(self._initial_settings)
        self._on_settings_changed(self._initial_settings)

    def _on_signal_header_combo_changed(self, _index: int) -> None:
        """Switch the sandbox to a different signal from the session."""
        if self._signal_header_combo is None or self._session_signals is None:
            return
        sid = self._signal_header_combo.currentData()
        if sid is None or sid == self._signal.signal_id:
            return
        new_signal = self._session_signals.signals.get(sid)
        if new_signal is None:
            return
        resolve_settings = getattr(self._app_state, "get_signal_settings", None)
        if callable(resolve_settings):
            try:
                self._initial_settings = dict(resolve_settings(sid, strict=True))
            except ValueError as exc:
                with QSignalBlocker(self._signal_header_combo):
                    self._signal_header_combo.setCurrentIndex(
                        self._signal_header_combo.findData(self._signal.signal_id),
                    )
                self._burden_label.setText(str(exc))
                return
            self._settings_panel.set_settings(self._initial_settings)
        # Cancel any pending worker
        if self._recompute_worker is not None:
            self._recompute_pending = False
            self._recompute_worker.requestInterruption()
        self._recompute_timer.stop()
        # Swap signal and reset cached results
        self._signal = new_signal
        self._last_result = None
        self._last_result_settings = None
        self._last_cleaned = None
        self._last_burden = None
        self._last_env_message = None
        self._last_det_only_signal = None
        self._burden_label.setText("")
        # Update plot axis labels
        self._raw_plot.setLabel("left", new_signal.name)
        self._clean_plot.setLabel("left", new_signal.name)
        # Clear existing plot content and recompute
        self._raw_plot.clear()
        self._clean_plot.clear()
        self._multiverse_stale = True
        self._recompute()

    # ── Plot rendering ──────────────────────────────────────────────

    def _update_plots(
        self,
        cleaned: np.ndarray,
        env_upper: np.ndarray | None,
        env_lower: np.ndarray | None,
        env_center: np.ndarray | None = None,
    ) -> None:
        """Redraw both plots from scratch."""
        t = self._signal.x_time_sec
        raw_y = self._signal.y_original

        raw_vr = self._raw_plot.getPlotItem().getViewBox().viewRange()
        has_prior = hasattr(self, "_plots_populated")

        self._raw_plot.clear()
        self._clean_plot.clear()
        _reset_legend(self._raw_plot)
        _reset_legend(self._clean_plot)

        raw_x_plot, raw_y_plot = _aligned_plot_xy(t, raw_y)
        clean_x_plot, clean_y_plot = _aligned_plot_xy(t, cleaned)

        raw_curve = self._raw_plot.plot(
            raw_x_plot, raw_y_plot,
            pen=pg.mkPen(color=(255, 82, 82), width=1),
            connect="finite",
            name="Raw",
        )
        raw_curve.setZValue(5)
        clean_curve = self._clean_plot.plot(
            clean_x_plot, clean_y_plot,
            pen=pg.mkPen(color=(76, 175, 80), width=1),
            connect="finite",
            name="Cleaned",
        )
        clean_curve.setZValue(5)

        if env_upper is not None and env_lower is not None:
            env_x, env_upper_plot, env_lower_plot = _aligned_envelope_xy(
                t, env_upper, env_lower,
            )
            for plot in (self._raw_plot, self._clean_plot):
                if len(env_x) == 0:
                    continue
                upper_curve = pg.PlotDataItem(
                    env_x, env_upper_plot,
                    pen=_PEN_ENVELOPE_REFERENCE, connect="finite",
                )
                lower_curve = pg.PlotDataItem(
                    env_x, env_lower_plot,
                    pen=_PEN_ENVELOPE_REFERENCE, connect="finite",
                )
                upper_curve.setZValue(2)
                lower_curve.setZValue(2)
                plot.addItem(upper_curve)
                plot.addItem(lower_curve)
                fill = pg.FillBetweenItem(
                    upper_curve,
                    lower_curve,
                    brush=_BRUSH_ENVELOPE_REFERENCE,
                )
                fill.setZValue(1)
                plot.addItem(fill)
                # Trend line — shown only when detrend is enabled
                if env_center is not None:
                    env_center_x, env_center_y = _aligned_plot_xy(t, env_center)
                    trend_curve = pg.PlotDataItem(
                        env_center_x, env_center_y,
                        pen=_PEN_TREND_REFERENCE, connect="finite",
                    )
                    trend_curve.setZValue(2)
                    plot.addItem(trend_curve)

        if has_prior:
            self._raw_plot.getPlotItem().getViewBox().setRange(
                xRange=raw_vr[0], yRange=raw_vr[1], padding=0,
            )
        self._plots_populated = True

    def _update_burden_label(self) -> None:
        parts: list[str] = []
        if self._last_burden is not None:
            pct = self._last_burden.get("pct_removed", 0.0)
            max_gap_s = self._last_burden.get("max_gap_sec", 0.0)
            max_gap_b = self._last_burden.get("max_gap_beats", 0)
            pct_interp = self._last_burden.get("pct_interpolated", 0.0)
            parts.append(f"Removed: {pct:.1f}%")
            if pct_interp > 0:
                parts.append(f"Interpolated: {pct_interp:.1f}%")
            parts.append(f"Max gap: {max_gap_s:.2f} s / {max_gap_b} beats")
        if self._last_env_message:
            parts.append(self._last_env_message)
        self._burden_label.setText("  |  ".join(parts))

    # ── Public API ──────────────────────────────────────────────────

    def _recompute(self) -> None:
        """Run detection + interpolation + envelope in a background worker."""
        if self._recompute_worker is not None:
            self._recompute_pending = True
            self._recompute_worker.requestInterruption()
            self._interactive_status_label.setText("Updating preview...")
            self._interactive_status_label.show()
            self._interactive_progress.show()
            return

        worker = _SandboxRecomputeWorker(
            self._signal,
            self._settings_panel.get_settings(),
            parent=self,
        )
        worker.progress.connect(self._on_recompute_progress)
        worker.result.connect(self._on_recompute_done)
        worker.error.connect(self._on_recompute_error)
        worker.cancelled.connect(self._on_recompute_cancelled)
        worker.finished.connect(self._finish_recompute_cycle)
        worker.finished.connect(worker.deleteLater)
        self._recompute_worker = worker
        self._interactive_status_label.setText("Updating preview...")
        self._interactive_status_label.show()
        self._interactive_progress.setRange(0, 0)
        self._interactive_progress.show()
        self._update_apply_enabled()
        worker.start()

    def _on_recompute_progress(
        self,
        current: int,
        total: int,
        message: str,
    ) -> None:
        self._interactive_status_label.setText(message)
        self._interactive_status_label.show()
        if total > 0:
            self._interactive_progress.setRange(0, total)
            self._interactive_progress.setValue(current)
        else:
            self._interactive_progress.setRange(0, 0)
        self._interactive_progress.show()

    def _on_recompute_done(self, payload: _SandboxRecomputePayload) -> None:
        if (payload.result.signal.signal_id != self._signal.signal_id
                or payload.settings != self._settings_panel.get_settings()):
            return
        self._last_result = payload.result
        self._last_result_settings = payload.settings
        self._last_cleaned = payload.cleaned
        self._last_burden = payload.burden
        self._last_env_message = payload.env_message
        self._last_det_only_signal = payload.det_only_signal
        use_detrend = payload.settings.get("use_detrend", False)
        self._update_plots(
            payload.cleaned,
            payload.env_upper,
            payload.env_lower,
            env_center=payload.env_center if use_detrend else None,
        )
        self._update_burden_label()

    def _on_recompute_error(self, exc: Exception) -> None:
        logger.warning(
            "Sandbox recompute failed for '%s'",
            self._signal.name,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        self._burden_label.setText(f"Computation error - check settings: {exc}")
        self._last_result = None
        self._last_result_settings = None
        self._last_cleaned = None
        self._last_burden = None
        self._last_env_message = None
        self._last_det_only_signal = None
        self._raw_plot.clear()
        self._clean_plot.clear()

    def _on_recompute_cancelled(self) -> None:
        pass

    def _finish_recompute_cycle(self) -> None:
        if self._recompute_worker is not None:
            self._recompute_worker = None

        if self._recompute_pending:
            self._recompute_pending = False
            self._recompute()
            return

        self._interactive_progress.hide()
        self._interactive_status_label.hide()
        self._update_apply_enabled()
        self._maybe_refresh_visible_multiverse()

    def _update_apply_enabled(self) -> None:
        self._btn_apply.setEnabled(
            self._last_result is not None and self._recompute_worker is None
            and not self._recompute_timer.isActive()
            and self._last_result_settings == self._settings_panel.get_settings(),
        )

    def _maybe_refresh_visible_multiverse(self) -> None:
        if self._tabs.currentIndex() != 1 or not self._multiverse_stale:
            return
        if self._recompute_worker is not None:
            return
        self._multiverse.run_comparison(
            self._settings_panel.get_settings(),
            self._last_det_only_signal,
        )
        self._multiverse_stale = False

    def accept(self) -> None:
        self._update_apply_enabled()
        if not self._btn_apply.isEnabled():
            return
        super().accept()

    def reject(self) -> None:
        self._close_ai_chat_if_open()
        self._cancel_background_work()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._close_ai_chat_if_open()
        self._cancel_background_work()
        super().closeEvent(event)

    def _close_ai_chat_if_open(self) -> None:
        if self._ai_chat_dialog is not None:
            try:
                if self._ai_chat_dialog.isVisible():
                    self._ai_chat_dialog.close()
            except (RuntimeError, AttributeError):
                pass
            self._ai_chat_dialog = None

    def _cancel_background_work(self) -> None:
        self._recompute_timer.stop()
        if self._recompute_worker is not None:
            self._recompute_pending = False
            self._recompute_worker.requestInterruption()
            if not self._recompute_worker.wait(
                self._recompute_worker.cancel_timeout_ms,
            ):
                logger.warning(
                    "Timed out waiting for sandbox recompute worker to stop",
                )
            self._recompute_worker = None
        self._multiverse.cancel_active_worker()

    def get_settings(self) -> Dict[str, Any]:
        """Return the current settings from the embedded panel."""
        return self._settings_panel.get_settings()

    def get_result(self) -> SignalSeriesDetectionResult | None:
        """Return the last successful detection result, or None."""
        return self._last_result

    # ── AI integration ─────────────────────────────────────────────

    def _build_sandbox_snapshot(self) -> Dict[str, Any]:
        """Capture the current sandbox state for the AI."""
        from nova_services.llm_state_snapshot import snapshot_sandbox_state

        multiverse_results = self._multiverse.get_detection_results()
        interp_results = self._multiverse.get_interpolation_results()

        return snapshot_sandbox_state(
            signal_name=self._signal.name,
            current_settings=self._settings_panel.get_settings(),
            initial_settings=self._initial_settings,
            burden=self._last_burden,
            multiverse_results=multiverse_results,
            interpolation_results=interp_results,
        )

    def _on_ask_ai(self) -> None:
        """Open the AI chat with full sandbox + study context."""
        if self._snapshot_fn is None:
            return

        from nova_desktop.ai_chat_context import build_sandbox_context
        from nova_desktop.dialogs.ai_chat_dialog import AIChatDialog

        # Reuse existing dialog if still open
        if self._ai_chat_dialog is not None:
            try:
                if self._ai_chat_dialog.isVisible():
                    self._ai_chat_dialog._on_refresh_context()
                    self._ai_chat_dialog.raise_()
                    self._ai_chat_dialog.activateWindow()
                    return
            except (RuntimeError, AttributeError):
                self._ai_chat_dialog = None

        ctx = build_sandbox_context(
            snapshot_fn=self._snapshot_fn,
            sandbox_state_fn=self._build_sandbox_snapshot,
            signal_name=self._signal.name,
            app_state=self._app_state,
            main_window=self._main_window,
            study_fn=lambda: getattr(self._main_window, "_study", None),
            study_path=getattr(self._main_window, "_study_path", None),
            study_name=(
                getattr(getattr(self._main_window, "_study", None), "study_name", "")
                or ""
            ),
        )

        self._ai_chat_dialog = AIChatDialog(
            system_message=ctx.system_message,
            snapshot_fn=ctx.snapshot_fn,
            snapshot_kwargs=ctx.snapshot_kwargs,
            system_message_fn=ctx.system_message_fn,
            artifacts_fn=ctx.artifacts_fn,
            draft_message=ctx.draft_message,
            methods_text=ctx.methods_text,
            provenance_text=ctx.provenance_text,
            study_path=ctx.study_path,
            study_name=ctx.study_name,
            app_state=ctx.app_state,
            main_window=ctx.main_window,
            enable_tools=ctx.enable_tools,
            reference_map=ctx.reference_map,
            parent=self,
        )
        self._ai_chat_dialog.show()


# ====================================================================
# Multiverse comparison widget
# ====================================================================

class _MultiverseWidget(QWidget):
    """All detection methods x parameter tiers + all interpolation
    methods, overlaid on shared plots with an interactive control panel.

    **Layout** — horizontal split:

    * **Left** — two stacked plots (detection + interpolation) taking
      the majority of the space.
    * **Right** — scrollable control panel with signal selector,
      envelope toggle, per-preset checkboxes with adjustable window /
      threshold, and interpolation method toggles.  Each detection row
      also shows live statistics (% removed, point count).

    **Detection comparison** (top plot)
        Raw signal shown as a faint line; each *enabled* detection
        preset's outliers are overlaid as colour-coded scatter markers.
        The detection envelope can be toggled on.

    **Interpolation comparison** (bottom plot)
        Uses the *current Interactive-tab detection result* as the
        base.  The cleaned signal (with gaps) is shown as a grey
        dashed line, and each *enabled* interpolation method is
        overlaid in a distinct colour.
    """

    _REFRESH_DEBOUNCE_MS = 300

    def __init__(
        self,
        signal: SignalSeries,
        parent: Optional[QWidget] = None,
        session_signals: Optional[SessionSignals] = None,
    ) -> None:
        super().__init__(parent)
        self._signal = signal
        self._session_signals = session_signals
        self._base_settings: Dict[str, Any] | None = None
        self._det_only_signal: SignalSeries | None = None
        self._comparison_worker: _SandboxMultiverseWorker | None = None
        self._refresh_pending = False

        # Debounce timer for control changes — must be created before
        # _build_ui() because widget initialisations (setChecked,
        # setValue) fire signals that reach _schedule_refresh().
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(self._REFRESH_DEBOUNCE_MS)
        self._refresh_timer.timeout.connect(self._refresh)

        self._build_ui()

        # Discard any pending timer from widget initialisation —
        # the first real refresh comes from run_comparison().
        self._refresh_timer.stop()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Left: stacked plots ─────────────────────────────────────
        plot_splitter = QSplitter(Qt.Orientation.Vertical)

        # Detection plot
        det_container = QWidget()
        det_lay = QVBoxLayout(det_container)
        det_lay.setContentsMargins(4, 4, 4, 0)
        det_heading = QLabel("Detection Method Comparison")
        det_heading.setStyleSheet("font-weight: bold; font-size: 9pt;")
        det_lay.addWidget(det_heading)
        self._det_plot = pg.PlotWidget()
        self._det_plot.setLabel("bottom", "Time", units="s")
        self._det_plot.setLabel("left", self._signal.name)
        self._det_plot.showGrid(x=True, y=True, alpha=0.3)
        det_lay.addWidget(self._det_plot, stretch=1)
        plot_splitter.addWidget(det_container)

        # Interpolation plot
        interp_container = QWidget()
        interp_lay = QVBoxLayout(interp_container)
        interp_lay.setContentsMargins(4, 4, 4, 4)
        interp_heading = QLabel("Interpolation Method Comparison")
        interp_heading.setStyleSheet("font-weight: bold; font-size: 9pt;")
        interp_lay.addWidget(interp_heading)
        self._interp_plot = pg.PlotWidget()
        self._interp_plot.setLabel("bottom", "Time", units="s")
        self._interp_plot.setLabel("left", self._signal.name)
        self._interp_plot.showGrid(x=True, y=True, alpha=0.3)
        self._interp_plot.addLegend(offset=(10, 10))
        interp_lay.addWidget(self._interp_plot, stretch=1)
        plot_splitter.addWidget(interp_container)

        self._interp_plot.setXLink(self._det_plot)
        main_splitter.addWidget(plot_splitter)

        apply_tooltip(
            self._det_plot,
            "Outlier positions for every enabled detection method / tier",
            "Coloured dots mark where each method flags outliers.  "
            "The raw signal is shown as a faint blue line.  "
            "Toggle methods and adjust parameters in the panel on the right.",
        )
        apply_tooltip(
            self._interp_plot,
            "Interpolation results for every enabled method",
            "Grey dashed line is the cleaned signal with gaps.  "
            "Coloured lines show how each interpolation method fills "
            "the gaps.  Toggle methods in the panel on the right.",
        )

        # ── Right: control panel ────────────────────────────────────
        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setMinimumWidth(330)
        control_scroll.setMaximumWidth(420)

        control_widget = QWidget()
        ctrl = QVBoxLayout(control_widget)
        ctrl.setContentsMargins(8, 8, 8, 8)
        ctrl.setSpacing(6)

        self._status_label = QLabel("Running comparison...")
        self._status_label.setStyleSheet(
            "color: #999; font-size: 8pt; padding: 2px 0;",
        )
        self._status_label.hide()
        ctrl.addWidget(self._status_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setTextVisible(False)
        self._progress_bar.hide()
        ctrl.addWidget(self._progress_bar)

        # Signal selector (only if session has multiple signals)
        self._signal_combo: QComboBox | None = None
        if (
            self._session_signals is not None
            and len(self._session_signals.signals) > 1
        ):
            sig_label = QLabel("Signal:")
            sig_label.setStyleSheet("font-weight: bold; font-size: 8pt;")
            ctrl.addWidget(sig_label)
            self._signal_combo = QComboBox()
            for sid in sorted(self._session_signals.signals.keys()):
                self._signal_combo.addItem(
                    format_display_name(sid), userData=sid,
                )
            idx = self._signal_combo.findData(self._signal.signal_id)
            if idx >= 0:
                self._signal_combo.setCurrentIndex(idx)
            self._signal_combo.currentIndexChanged.connect(
                self._on_signal_combo_changed,
            )
            ctrl.addWidget(self._signal_combo)

        # Envelope toggle
        self._envelope_check = QCheckBox("Show detection envelope")
        self._envelope_check.setChecked(False)
        self._envelope_check.toggled.connect(self._schedule_refresh)
        ctrl.addWidget(self._envelope_check)

        # Persistent explanation for a missing band (the progress label is
        # hidden as soon as the comparison finishes, so it cannot carry this).
        self._envelope_note = QLabel("")
        self._envelope_note.setWordWrap(True)
        self._envelope_note.setStyleSheet(
            "color: #999; font-size: 8pt; padding: 0px 4px;",
        )
        self._envelope_note.hide()
        ctrl.addWidget(self._envelope_note)

        # ── Detection preset controls ───────────────────────────────
        det_group = QGroupBox("Detection Methods")
        det_group_lay = QVBoxLayout(det_group)
        det_group_lay.setContentsMargins(4, 8, 4, 4)
        det_group_lay.setSpacing(1)

        # Select-all / clear-all buttons
        det_btn_row = QHBoxLayout()
        det_btn_row.setContentsMargins(0, 0, 0, 0)
        det_select_all = QLabel(
            '<a href="#" style="color:#4a9eff;">Select all</a>'
        )
        det_select_all.setTextFormat(Qt.TextFormat.RichText)
        det_select_all.linkActivated.connect(
            lambda: self._set_all_det_checks(True),
        )
        det_btn_row.addWidget(det_select_all)
        det_clear_all = QLabel(
            '<a href="#" style="color:#4a9eff;">Clear all</a>'
        )
        det_clear_all.setTextFormat(Qt.TextFormat.RichText)
        det_clear_all.linkActivated.connect(
            lambda: self._set_all_det_checks(False),
        )
        det_btn_row.addWidget(det_clear_all)
        det_btn_row.addStretch()
        det_group_lay.addLayout(det_btn_row)

        self._det_checks: list[QCheckBox] = []
        self._det_window_spins: list[QSpinBox] = []
        self._det_threshold_spins: list[QDoubleSpinBox] = []
        self._det_stats_labels: list[QLabel] = []

        prev_family: str | None = None
        for i, preset in enumerate(_DETECTION_PRESETS):
            color = (
                _DETECTION_COLORS[i]
                if i < len(_DETECTION_COLORS)
                else (200, 200, 200)
            )
            r, g, b = color
            is_nk2 = preset["method"].startswith("nk2")

            # Visual separator between method families
            family = preset["method"]
            if prev_family is not None and family != prev_family:
                sep = QFrame()
                sep.setFrameShape(QFrame.Shape.HLine)
                sep.setStyleSheet("color: #444;")
                sep.setFixedHeight(1)
                det_group_lay.addWidget(sep)
            prev_family = family

            row = QWidget()
            row_lay = QVBoxLayout(row)
            row_lay.setContentsMargins(0, 2, 0, 2)
            row_lay.setSpacing(0)

            # Top line: checkbox + swatch + label
            top = QHBoxLayout()
            top.setSpacing(4)
            check = QCheckBox()
            check.setChecked(_is_detection_preset_enabled_by_default(preset))
            check.toggled.connect(self._schedule_refresh)
            self._det_checks.append(check)
            top.addWidget(check)

            swatch = QFrame()
            swatch.setFixedSize(10, 10)
            swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); "
                f"border-radius: 2px;",
            )
            top.addWidget(swatch)

            lbl = QLabel(preset["label"])
            lbl.setStyleSheet("font-size: 8pt;")
            top.addWidget(lbl, stretch=1)

            stats = QLabel("")
            stats.setStyleSheet("font-size: 8pt; color: #aaa;")
            stats.setMinimumWidth(80)
            self._det_stats_labels.append(stats)
            top.addWidget(stats)
            row_lay.addLayout(top)

            # Bottom line: w / t controls (indented)
            bottom = QHBoxLayout()
            bottom.setContentsMargins(24, 0, 0, 0)
            bottom.setSpacing(3)

            w_lbl = QLabel("w:")
            w_lbl.setStyleSheet("font-size: 8pt; color: #888;")
            bottom.addWidget(w_lbl)
            w_spin = QSpinBox()
            w_spin.setRange(1, 1000)
            w_spin.setValue(preset["window"])
            w_spin.setFixedWidth(60)
            w_spin.setEnabled(not is_nk2)
            w_spin.valueChanged.connect(self._schedule_refresh)
            self._det_window_spins.append(w_spin)
            bottom.addWidget(w_spin)

            t_lbl = QLabel("t:")
            t_lbl.setStyleSheet("font-size: 8pt; color: #888;")
            bottom.addWidget(t_lbl)
            t_spin = QDoubleSpinBox()
            t_spin.setRange(0.1, 10.0)
            t_spin.setSingleStep(0.1)
            t_spin.setDecimals(1)
            t_spin.setValue(preset["threshold"])
            t_spin.setFixedWidth(60)
            t_spin.setEnabled(not is_nk2)
            t_spin.valueChanged.connect(self._schedule_refresh)
            self._det_threshold_spins.append(t_spin)
            bottom.addWidget(t_spin)

            bottom.addStretch()
            row_lay.addLayout(bottom)

            det_group_lay.addWidget(row)
        ctrl.addWidget(det_group)

        # ── Interpolation method controls ───────────────────────────
        interp_group = QGroupBox("Interpolation Methods")
        interp_group_lay = QVBoxLayout(interp_group)
        interp_group_lay.setContentsMargins(4, 8, 4, 4)
        interp_group_lay.setSpacing(3)

        self._interp_checks: list[QCheckBox] = []
        for i, method in enumerate(_INTERP_METHODS):
            color = (
                _INTERP_COLORS[i]
                if i < len(_INTERP_COLORS)
                else (200, 200, 200)
            )
            r, g, b = color
            label = _INTERP_LABELS.get(method, method)

            row = QHBoxLayout()
            row.setSpacing(4)
            check = QCheckBox()
            check.setChecked(True)
            check.toggled.connect(self._schedule_refresh)
            self._interp_checks.append(check)
            row.addWidget(check)

            swatch = QFrame()
            swatch.setFixedSize(10, 10)
            swatch.setStyleSheet(
                f"background-color: rgb({r},{g},{b}); "
                f"border-radius: 2px;",
            )
            row.addWidget(swatch)

            lbl = QLabel(label)
            lbl.setStyleSheet("font-size: 8pt;")
            row.addWidget(lbl, stretch=1)

            interp_group_lay.addLayout(row)
        ctrl.addWidget(interp_group)

        ctrl.addStretch()
        control_scroll.setWidget(control_widget)
        main_splitter.addWidget(control_scroll)

        main_splitter.setStretchFactor(0, 1)
        main_splitter.setStretchFactor(1, 0)
        layout.addWidget(main_splitter)

    # ── Control interactions ────────────────────────────────────────

    def _schedule_refresh(self) -> None:
        """Debounce control changes before re-running comparison."""
        self._refresh_timer.start()

    def _set_all_det_checks(self, checked: bool) -> None:
        for cb in self._det_checks:
            cb.blockSignals(True)
            cb.setChecked(checked)
            cb.blockSignals(False)
        self._schedule_refresh()

    def _on_signal_combo_changed(self, index: int) -> None:
        if self._signal_combo is None or self._session_signals is None:
            return
        sid = self._signal_combo.itemData(index)
        if sid is None:
            return
        sig = self._session_signals.signals.get(sid)
        if sig is None:
            return
        self._signal = sig
        self._det_plot.setLabel("left", sig.name)
        self._interp_plot.setLabel("left", sig.name)
        # When switching signals the Interactive-tab det_only_signal
        # no longer applies; force a fresh detection.
        self._det_only_signal = None
        self._schedule_refresh()

    # ── State getters for AI context ───────────────────────────────

    def _refresh(self) -> None:
        """Re-run comparison using current control state in a worker."""
        if self._base_settings is None:
            return
        if self._comparison_worker is not None:
            self._refresh_pending = True
            self._comparison_worker.requestInterruption()
            self._status_label.setText("Restarting comparison...")
            self._status_label.show()
            self._progress_bar.show()
            return
        self._start_refresh_worker()

    def run_comparison(
        self,
        base_settings: Dict[str, Any],
        det_only_signal: SignalSeries | None,
    ) -> None:
        self._base_settings = dict(base_settings)
        if (
            det_only_signal is not None
            and det_only_signal.signal_id != self._signal.signal_id
        ):
            det_only_signal = None
        self._det_only_signal = det_only_signal
        self._refresh()

    def cancel_active_worker(self) -> None:
        self._refresh_timer.stop()
        if self._comparison_worker is None:
            return
        self._refresh_pending = False
        self._comparison_worker.requestInterruption()
        if not self._comparison_worker.wait(
            self._comparison_worker.cancel_timeout_ms,
        ):
            logger.warning(
                "Timed out waiting for sandbox multiverse worker to stop",
            )
        self._comparison_worker = None

    def _start_refresh_worker(self) -> None:
        if self._base_settings is None:
            return
        detection_specs = self._build_detection_specs()
        interpolation_specs = self._build_interpolation_specs()
        self._prepare_plots_for_refresh()

        worker = _SandboxMultiverseWorker(
            self._signal,
            self._base_settings,
            self._det_only_signal,
            detection_specs,
            interpolation_specs,
            self._envelope_check.isChecked(),
            parent=self,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.partial.connect(self._on_worker_partial)
        worker.result.connect(self._on_worker_done)
        worker.error.connect(self._on_worker_error)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.finished.connect(self._finish_worker_cycle)
        worker.finished.connect(worker.deleteLater)
        self._comparison_worker = worker
        self._status_label.setText("Running comparison...")
        self._status_label.show()
        self._progress_bar.setRange(0, 0)
        self._progress_bar.show()
        worker.start()

    def _build_detection_specs(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for i, preset in enumerate(_DETECTION_PRESETS):
            if not self._det_checks[i].isChecked():
                self._det_stats_labels[i].setText("")
                continue
            specs.append(
                {
                    "index": i,
                    "label": preset["label"],
                    "method": preset["method"],
                    "window": self._det_window_spins[i].value(),
                    "threshold": self._det_threshold_spins[i].value(),
                }
            )
        return specs

    def _build_interpolation_specs(self) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for i, method in enumerate(_INTERP_METHODS):
            if not self._interp_checks[i].isChecked():
                continue
            specs.append(
                {
                    "index": i,
                    "label": _INTERP_LABELS.get(method, method),
                    "method": method,
                }
            )
        return specs

    def _prepare_plots_for_refresh(self) -> None:
        t = self._signal.x_time_sec
        raw_y = self._signal.y_original
        raw_x_plot, raw_y_plot = _aligned_plot_xy(t, raw_y)
        self._det_plot.clear()
        self._interp_plot.clear()
        _reset_legend(self._interp_plot)
        self._det_plot.plot(
            raw_x_plot,
            raw_y_plot,
            pen=pg.mkPen(color=(74, 158, 255, 50), width=1),
            connect="finite",
        )
        self._interp_plot.plot(
            raw_x_plot,
            raw_y_plot,
            pen=pg.mkPen(color=(74, 158, 255, 30), width=1),
            connect="finite",
        )
        for stats in self._det_stats_labels:
            stats.setText("")
        self._envelope_note.setText("")
        self._envelope_note.hide()

    def _on_worker_progress(
        self,
        current: int,
        total: int,
        message: str,
    ) -> None:
        self._status_label.setText(message)
        self._status_label.show()
        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(current)
        else:
            self._progress_bar.setRange(0, 0)
        self._progress_bar.show()

    def _on_worker_partial(self, payload: dict[str, Any]) -> None:
        kind = payload["kind"]
        if kind == "envelope":
            self._apply_envelope_partial(payload)
            return
        if kind == "envelope_unavailable":
            self._envelope_note.setText(payload["message"])
            self._envelope_note.show()
            return
        if kind == "detection":
            self._apply_detection_partial(payload)
            return
        if kind == "detection_error":
            self._det_stats_labels[payload["index"]].setText(
                f"Err: {payload['error']}",
            )
            return
        if kind == "interpolation_base":
            self._apply_interpolation_base_partial(payload)
            return
        if kind == "interpolation_base_error":
            logger.warning(
                "Multiverse interpolation base failed for '%s': %s",
                self._signal.name,
                payload["error"],
            )
            self._status_label.setText("Interpolation base failed")
            self._status_label.show()
            return
        if kind == "interpolation":
            self._apply_interpolation_partial(payload)
            return
        if kind == "interpolation_error":
            logger.warning(
                "Multiverse interpolation '%s' failed for '%s': %s",
                _INTERP_METHODS[payload["index"]],
                self._signal.name,
                payload["error"],
            )
            return
        raise ValueError(f"Unknown multiverse payload kind '{kind}'")

    def _apply_envelope_partial(self, payload: dict[str, Any]) -> None:
        t = self._signal.x_time_sec
        env_x, env_upper, env_lower = _aligned_envelope_xy(
            t, payload.get("upper"), payload.get("lower"),
        )
        if len(env_x) == 0:
            return
        upper_curve = pg.PlotDataItem(
            env_x,
            env_upper,
            pen=_PEN_ENVELOPE_REFERENCE,
            connect="finite",
        )
        lower_curve = pg.PlotDataItem(
            env_x,
            env_lower,
            pen=_PEN_ENVELOPE_REFERENCE,
            connect="finite",
        )
        upper_curve.setZValue(2)
        lower_curve.setZValue(2)
        self._det_plot.addItem(upper_curve)
        self._det_plot.addItem(lower_curve)
        fill = pg.FillBetweenItem(
            upper_curve,
            lower_curve,
            brush=_BRUSH_ENVELOPE_REFERENCE,
        )
        fill.setZValue(1)
        self._det_plot.addItem(fill)

    def _apply_detection_partial(self, payload: dict[str, Any]) -> None:
        index = payload["index"]
        self._det_stats_labels[index].setText(
            f"{payload['pct']:.1f}% ({payload['n_out']} pts)",
        )
        plot_mask = payload["plot_mask"]
        if plot_mask is None:
            return
        x_plot, y_plot = _aligned_masked_plot_xy(
            self._signal.x_time_sec,
            self._signal.y_original,
            plot_mask,
        )
        if len(x_plot) == 0:
            return
        color = _DETECTION_COLORS[index]
        self._det_plot.addItem(
            pg.ScatterPlotItem(
                x=x_plot,
                y=y_plot,
                pen=None,
                brush=pg.mkBrush(*color, 160),
                size=7,
            )
        )

    def _apply_interpolation_base_partial(self, payload: dict[str, Any]) -> None:
        cleaned = payload["cleaned"]
        if cleaned is None:
            return
        x_plot, y_plot = _aligned_plot_xy(self._signal.x_time_sec, cleaned)
        if len(x_plot) == 0:
            return
        self._interp_plot.plot(
            x_plot,
            y_plot,
            pen=pg.mkPen(
                color=(150, 150, 150, 100),
                width=1,
                style=Qt.PenStyle.DashLine,
            ),
            connect="finite",
            name="Cleaned (gaps)",
        )

    def _apply_interpolation_partial(self, payload: dict[str, Any]) -> None:
        index = payload["index"]
        color = _INTERP_COLORS[index]
        x_plot, y_plot = _aligned_plot_xy(
            self._signal.x_time_sec,
            payload.get("y_cleaned"),
        )
        if len(x_plot) == 0:
            return
        self._interp_plot.plot(
            x_plot,
            y_plot,
            pen=pg.mkPen(color=(*color, 200), width=2),
            connect="finite",
            name=_INTERP_LABELS.get(_INTERP_METHODS[index], _INTERP_METHODS[index]),
        )

    def _on_worker_done(self, _result: dict[str, int]) -> None:
        self._status_label.setText("Comparison ready")

    def _on_worker_error(self, exc: Exception) -> None:
        logger.warning(
            "Sandbox multiverse comparison failed for '%s'",
            self._signal.name,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        self._status_label.setText("Comparison error - check settings")
        self._status_label.show()

    def _on_worker_cancelled(self) -> None:
        pass

    def _finish_worker_cycle(self) -> None:
        if self._comparison_worker is not None:
            self._comparison_worker = None

        if self._refresh_pending:
            self._refresh_pending = False
            self._start_refresh_worker()
            return

        self._progress_bar.hide()
        if self._status_label.text() in {
            "Comparison error - check settings",
            "Interpolation base failed",
        }:
            self._status_label.show()
            return
        self._status_label.hide()

    def get_detection_results(self) -> list[Dict[str, Any]]:
        """Return a summary of the multiverse detection results for AI context.

        Reads the current state of the UI (checkboxes, stats labels,
        spinbox values) rather than re-running detection.
        """
        results: list[Dict[str, Any]] = []
        for i, preset in enumerate(_DETECTION_PRESETS):
            checked = self._det_checks[i].isChecked()
            stats_text = self._det_stats_labels[i].text().strip()
            entry: Dict[str, Any] = {
                "label": preset["label"],
                "method": preset["method"],
                "window": self._det_window_spins[i].value(),
                "threshold": self._det_threshold_spins[i].value(),
                "enabled": checked,
            }
            if checked and stats_text:
                entry["stats"] = stats_text
            results.append(entry)
        return results

    def get_interpolation_results(self) -> list[Dict[str, Any]]:
        """Return which interpolation methods are enabled for AI context."""
        results: list[Dict[str, Any]] = []
        for i, method in enumerate(_INTERP_METHODS):
            results.append({
                "method": method,
                "label": _INTERP_LABELS.get(method, method),
                "enabled": self._interp_checks[i].isChecked(),
            })
        return results
