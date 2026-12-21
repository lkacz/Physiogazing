"""
Tier1ProcessingPanel — inline tab for tuning Tier 1 signal processing settings.

Displays a signal-type dropdown populated from the current session's raw
signals, with per-category settings below.  An "Apply" button triggers
Tier 1 reprocessing so the user can see the effect of parameter changes
on the current plot in near-real-time.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Dict, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

# ── Preview chart annotation colours (match main plot) ──────────────
_PREVIEW_PEN_SIGNAL   = pg.mkPen(color="#cccccc", width=1)
_PREVIEW_BRUSH_NORMAL = pg.mkBrush(76,  175,  80, 220)   # green — N
_PREVIEW_BRUSH_SUSPECT= pg.mkBrush(0,   188, 212, 220)   # cyan  — S
_PREVIEW_BRUSH_LONG   = pg.mkBrush(255, 152,   0, 220)   # orange— L
_PREVIEW_BRUSH_ECTOPIC= pg.mkBrush(255, 235,  59, 220)   # yellow— E
_PREVIEW_BRUSH_ARTIFACT=pg.mkBrush(255,  82,  82, 220)   # red   — A
_PREVIEW_ANNOTATION_BRUSH = {
    "N": _PREVIEW_BRUSH_NORMAL,
    "S": _PREVIEW_BRUSH_SUSPECT,
    "L": _PREVIEW_BRUSH_LONG,
    "E": _PREVIEW_BRUSH_ECTOPIC,
    "A": _PREVIEW_BRUSH_ARTIFACT,
}

from nova_research.tier1_config import (
    ECGProcessingConfig,
    PPGProcessingConfig,
    RespiratoryProcessingConfig,
    SignalQualityConfig,
    Tier1Config,
)

# The breath-interval spinboxes reuse the settings dialog's preset-derived
# ranges: QDoubleSpinBox.setValue() clamps silently, so a range narrower than
# the preset table rewrites a loaded config (the infant preset's 3.0 s max
# interval used to become 5.0 s here) without telling anyone.
from nova_desktop.dialogs.tier1_settings_dialog import (
    _PPG_CLEANING_LABELS,
    _RESP_MAX_INTERVAL_RANGE,
    _RESP_MIN_INTERVAL_RANGE,
    _bind_method_controls,
    _get_widget_value,
    _set_widget_value,
    _with_method_labels,
)

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────

_ECG_METHODS = [
    "neurokit",
    "pantompkins1985",
    "hamilton2002",
    "engzeemod2012",
    "elgendi2010",
    "kalidas2017",
]

_ECG_METHOD_LABELS = {
    "neurokit": "NeuroKit (default)",
    "pantompkins1985": "Pan-Tompkins 1985",
    "hamilton2002": "Hamilton 2002",
    "engzeemod2012": "Engzee mod 2012",
    "elgendi2010": "Elgendi 2010",
    "kalidas2017": "Kalidas 2017",
}

# Signal categories shown in the dropdown.
# Order matters — this is the display order.
_CATEGORIES = [
    ("ecg", "ECG Peak Detection"),
    ("resp", "Respiratory"),
    ("ppg", "PPG (Photoplethysmography)"),
    ("accel", "Accelerometry"),
    ("gyro", "Gyroscopy"),
    ("signal_quality", "Signal Quality"),
]

_LABEL_DIMMED = "color: #888;"
_LABEL_OVERRIDDEN = "font-weight: bold;"
_LABEL_NORMAL = ""

_ALL_CHANNELS = "__all__"
_OVERRIDABLE_CATEGORIES = ("ecg", "resp", "ppg", "accel", "gyro")


def _display_name(signal_id: str) -> str:
    return signal_id.rsplit(":", 1)[-1] if ":" in signal_id else signal_id


# ── Panel ─────────────────────────────────────────────────────────────


class Tier1ProcessingPanel(QWidget):
    """Inline panel for Tier 1 signal processing parameter tuning.

    Emitted signals
    ---------------
    apply_requested(Tier1Config)
        User pressed Apply — the main window should store the config and
        trigger a Tier 1 rerun.
    """

    apply_requested = Signal(object)  # Tier1Config — full pipeline
    preview_requested = Signal(object)  # Tier1Config — visible-slice preview

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._config: Tier1Config = Tier1Config()
        self._available_raw_signals: dict[str, str] = {}
        self._active_signal_id: str | None = None

        # Per-signal override state (deep copy from config)
        self._per_signal_overrides: dict[str, dict[str, Any]] = {}
        self._signals_by_category: dict[str, list[str]] = {}

        # Active per-channel selection for categories that support overrides
        self._active_channel: dict[str, str | None] = {
            category: None for category in _OVERRIDABLE_CATEGORIES
        }

        # Widget registries (populated by _build_*_form methods)
        self._category_widgets: dict[str, list[tuple[str, QWidget]]] = {}
        self._defaults_cache: dict[str, dict[str, Any]] = {}
        self._channel_combos: dict[str, QComboBox | None] = {}
        self._reset_channel_buttons: dict[str, QPushButton | None] = {}
        self._resp_preview_widgets: dict[str, QCheckBox] = {}

        # Category form containers — keyed by category name
        self._category_forms: dict[str, QFormLayout] = {}
        self._category_groups: dict[str, QGroupBox] = {}

        # Preview timer — fast debounce for visible-slice preview (300ms)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(300)
        self._preview_timer.timeout.connect(self._on_preview)
        # Full apply is explicit.  Keep the timer object only so older
        # callers/tests can safely stop it and query a countdown of zero.
        self._auto_apply_timer = QTimer(self)
        self._auto_apply_timer.setSingleShot(True)
        self._auto_apply_timer.setInterval(2000)
        self._auto_apply_timer.timeout.connect(self._on_auto_apply)
        # Guard against re-entrancy when set_config repopulates widgets
        self._suppress_auto_apply = False
        self._settings_dirty = False
        # Values a spinbox range could not hold while loading a config
        self._load_clamp_warnings: list[str] = []

        self._build_ui()
        self._connect_signals()
        self._refresh_method_controls = _bind_method_controls(self)

    # ── Public API ────────────────────────────────────────────────

    def set_config(
        self,
        config: Tier1Config,
        available_raw_signals: dict[str, str] | None = None,
        active_signal_id: str | None = None,
    ) -> None:
        """Load a Tier1Config and populate all widgets.

        Parameters
        ----------
        config
            The effective Tier1Config (may be study default or per-recording).
        available_raw_signals
            Mapping ``signal_id -> category`` for raw signals in the current
            session (e.g. ``{"adi_ecg:ECG_II": "ecg"}``).
        active_signal_id
            Raw signal currently shown in the main plot. When present, the
            panel opens directly on that signal and edits become local
            per-signal overrides instead of category-wide defaults.
        """
        # Remember which signal type was selected so we can restore it
        prev_cat = self._signal_type_combo.currentData() or ""
        raw_signal_map = available_raw_signals or {}
        active_signal_id = str(active_signal_id or "").strip() or None
        active_category = (
            raw_signal_map.get(active_signal_id) if active_signal_id else None
        )

        self._config = config
        self._available_raw_signals = raw_signal_map
        self._active_signal_id = active_signal_id if active_category else None
        self._per_signal_overrides = {
            k: dict(v) for k, v in config.per_signal_overrides.items()
        }

        # Group signals by category
        self._signals_by_category = {
            category: [] for category in _OVERRIDABLE_CATEGORIES
        }
        for sig_id, cat in self._available_raw_signals.items():
            if cat in self._signals_by_category:
                self._signals_by_category[cat].append(sig_id)

        # Reset active channel selections
        self._active_channel = {
            category: None for category in _OVERRIDABLE_CATEGORIES
        }
        if active_category in self._active_channel:
            self._active_channel[active_category] = self._active_signal_id

        # Suppress auto-apply while populating widgets from config
        self._suppress_auto_apply = True
        self._preview_timer.stop()
        self._auto_apply_timer.stop()
        self._settings_dirty = False
        self._load_clamp_warnings = []
        try:
            self._populate_widgets(config)
            self._populate_signal_type_combo(
                restore_category=active_category or prev_cat,
            )
            self._update_visibility()
        finally:
            self._suppress_auto_apply = False

        # A widget range that cannot hold a stored value silently changes the
        # effective config, so it outranks the category description that
        # ``_update_visibility`` just wrote.
        if self._load_clamp_warnings:
            self.set_status(" ".join(self._load_clamp_warnings), "#e57373")

        # Trigger an immediate preview so the chart is populated as soon as
        # the panel is loaded — the user shouldn't need to change a setting
        # first just to see the current detection result.
        QTimer.singleShot(50, self.request_preview)

    def showEvent(self, event) -> None:
        """Trigger a preview whenever the panel becomes visible (tab switch)."""
        super().showEvent(event)
        QTimer.singleShot(100, self.request_preview)

    def clear(self) -> None:
        """Reset to empty state (no session loaded)."""
        self._preview_timer.stop()
        self._auto_apply_timer.stop()
        self._settings_dirty = False
        self._load_clamp_warnings = []
        self._config = Tier1Config()
        self._available_raw_signals = {}
        self._active_signal_id = None
        self._per_signal_overrides = {}
        self._signals_by_category = {
            category: [] for category in _OVERRIDABLE_CATEGORIES
        }
        self._active_channel = {
            category: None for category in _OVERRIDABLE_CATEGORIES
        }
        self._defaults_cache = {}
        self._signal_type_combo.blockSignals(True)
        self._channel_combo.blockSignals(True)
        self._signal_type_combo.clear()
        self._signal_type_combo.addItem("No signals loaded", "")
        self._signal_type_combo.setEnabled(False)
        self._channel_combo.clear()
        self._signal_type_combo.blockSignals(False)
        self._channel_combo.blockSignals(False)
        for group in self._category_groups.values():
            group.setVisible(False)
        self._channel_section.setVisible(False)
        self._apply_btn.setEnabled(False)
        self._restore_btn.setEnabled(False)
        self.set_processing_warnings([])
        self.set_status("Load a recording to configure signal processing.")

    def set_processing_warnings(self, warnings: list[str]) -> None:
        """Keep recording warnings readable while the preview status changes."""
        count = len(warnings)
        text = "\n\n".join(f"{i}. {item}" for i, item in enumerate(warnings, 1))
        if self._warning_details.toPlainText() != text:
            self._warning_details.setPlainText(text)
        self._warning_button.setText(f"Review {count} warning{'s' if count != 1 else ''}")
        self._warning_button.setVisible(bool(count))
        if not count:
            self._warning_button.setChecked(False)

    def set_status(self, text: str, color: str = "#999") -> None:
        """Update the status label text and color."""
        self._status_label.setText(text)
        self._status_label.setStyleSheet(f"font-size: 11px; color: {color};")

    # ── Preview chart ─────────────────────────────────────────────────

    def update_preview_chart(
        self,
        window_t: "np.ndarray",
        window_y: "np.ndarray",
        peak_times: "np.ndarray | None",
        annotations: "np.ndarray | None",
        *,
        n_total: int = 0,
        category: str = "",
        method_label: str = "",
    ) -> None:
        """Render the visible-window signal + detected peaks in the preview chart.

        Called by the main window after each debounced preview run.
        """
        self._preview_plot.clear()

        if window_t is None or window_y is None or len(window_t) == 0:
            self._preview_label.setText("No signal data in view.")
            return
        t = np.asarray(window_t, dtype=np.float64).reshape(-1)
        y = np.asarray(window_y, dtype=np.float64).reshape(-1)
        n = min(len(t), len(y))
        if n == 0:
            self._preview_label.setText("No signal data in view.")
            return
        t = t[:n]
        y = y[:n]
        finite_t = np.isfinite(t)
        if not bool(np.any(finite_t)):
            self._preview_label.setText("No signal data in view.")
            return
        if not bool(np.all(finite_t)):
            t = t[finite_t]
            y = y[finite_t]
        if len(t) > 1 and bool(np.any(np.diff(t) < 0.0)):
            order = np.argsort(t, kind="stable")
            t = t[order]
            y = y[order]

        # Raw signal trace
        self._preview_plot.plot(
            t,
            y,
            pen=_PREVIEW_PEN_SIGNAL,
            antialias=False,
            connect="finite",
        )
        self._preview_plot.autoRange()   # ensure data is always in view

        # Peak markers grouped by annotation
        if peak_times is not None and len(peak_times) > 0:
            # Build y values at peak times (interpolate into windowed signal)
            raw_peaks = np.asarray(peak_times, dtype=np.float64).reshape(-1)
            anns = np.full(len(raw_peaks), "N", dtype=object)
            if annotations is not None:
                ann_in = np.asarray(annotations, dtype=object).reshape(-1)
                count = min(len(raw_peaks), len(ann_in))
                if count > 0:
                    anns[:count] = ann_in[:count]
            peak_mask = np.isfinite(raw_peaks)
            if bool(np.any(peak_mask)):
                peak_mask &= (raw_peaks >= t[0]) & (raw_peaks <= t[-1])
            peaks = raw_peaks[peak_mask]
            anns = anns[peak_mask]
            finite_y = np.isfinite(y)
            if len(peaks) == 0 or not bool(np.any(finite_y)):
                peak_times = np.array([], dtype=np.float64)
                peak_y = np.array([], dtype=np.float64)
                anns = np.array([], dtype=object)
            else:
                interp_t = t[finite_y]
                interp_y = y[finite_y]
                unique_t, unique_idx = np.unique(interp_t, return_index=True)
                interp_y = interp_y[unique_idx]
                if len(unique_t) == 1:
                    peak_y = np.full(len(peaks), float(interp_y[0]))
                else:
                    peak_y = np.interp(peaks, unique_t, interp_y)
                peak_times = peaks

            for code, brush in _PREVIEW_ANNOTATION_BRUSH.items():
                mask = anns == code
                if not np.any(mask):
                    continue
                self._preview_plot.plot(
                    peak_times[mask], peak_y[mask],
                    pen=None,
                    symbol="t1",        # downward triangle — same as main chart
                    symbolBrush=brush,
                    symbolPen=pg.mkPen(None),
                    symbolSize=10,
                )

            n_view = len(peak_times)
            if n_view == 0:
                label = "No peaks detected in view."
            else:
                ann_summary = ""
                for code in ("N", "S", "L", "E", "A"):
                    count = int(np.sum(anns == code))
                    if count:
                        ann_summary += f"  {code}:{count}"
                label = (
                    f"{n_view} peaks in view"
                    + (f" / {n_total} total" if n_total > n_view else "")
                    + ann_summary
                    + (f"  [{method_label}]" if method_label else "")
                )
        else:
            label = "No peaks detected in view."

        self._preview_label.setText(label)

    def clear_preview_chart(self, message: str = "Waiting for preview…") -> None:
        """Clear the preview chart and reset the label."""
        self._preview_plot.clear()
        self._preview_label.setText(message)

    def get_config(self) -> Tier1Config:
        """Build and return a Tier1Config from current widget values."""
        # Save current channel state for per-signal overrides
        for category in _OVERRIDABLE_CATEGORIES:
            self._save_channel_state(category)

        ecg_vals = self._get_effective_category_values("ecg")
        accel_vals = self._get_effective_category_values("accel")
        gyro_vals = self._get_effective_category_values("gyro")
        resp_vals = self._get_effective_category_values("resp")
        ppg_vals = self._get_effective_category_values("ppg")

        new_resp = dataclasses.replace(self._config.resp, **resp_vals)
        new_ppg  = dataclasses.replace(self._config.ppg,  **ppg_vals)
        new_ecg  = dataclasses.replace(self._config.ecg,  **ecg_vals)

        config = Tier1Config(
            ecg=new_ecg,
            accel=dataclasses.replace(self._config.accel, **accel_vals),
            gyro=dataclasses.replace(self._config.gyro, **gyro_vals),
            resp=new_resp,
            ppg=new_ppg,
            generic_raw=self._config.generic_raw,
            signal_quality=dataclasses.replace(
                self._config.signal_quality,
                min_snr_db=self._min_snr.value(),
                marginal_snr_db=self._marginal_snr.value(),
            ),
            chunked=self._config.chunked,
            per_signal_overrides={
                k: dict(v) for k, v in self._per_signal_overrides.items()
            },
            frameworks=dict(self._config.frameworks),
        )
        return _with_method_labels(config, self._signals_by_category)

    def current_signal_id(self) -> str | None:
        """Return the raw signal currently targeted by the panel, if any."""
        active_cat = self._signal_type_combo.currentData()
        if active_cat in self._active_channel:
            return self._active_channel.get(active_cat)
        return None

    def get_resp_preview_overlay_options(self) -> dict[str, bool]:
        """Return visual-only respiratory preview overlay toggles."""
        return {
            name: widget.isEnabled() and widget.isChecked()
            for name, widget in self._resp_preview_widgets.items()
        }

    def has_pending_analysis_apply(self) -> bool:
        """Return True when analysis-affecting changes are still preview-only."""
        return bool(self._settings_dirty and self._apply_btn.isEnabled())

    def pending_analysis_apply_remaining_sec(self) -> int:
        """Return zero because full Tier 1 apply is explicit."""
        return 0

    # ── UI construction ───────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Scroll area for all content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_widget = QWidget()
        layout = QVBoxLayout(scroll_widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ── Header ────────────────────────────────────────────────
        self._status_label = QLabel(
            "Load a recording to configure signal processing."
        )
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("font-size: 11px; color: #999;")
        layout.addWidget(self._status_label)
        self._warning_button = QPushButton()
        self._warning_button.setCheckable(True)
        self._warning_button.setToolTip("Show or hide processing warnings for this recording.")
        self._warning_button.hide()
        layout.addWidget(self._warning_button)
        self._warning_details = QPlainTextEdit()
        self._warning_details.setReadOnly(True)
        self._warning_details.setAccessibleName("Processing warnings for this recording")
        self._warning_details.setMaximumHeight(180)
        self._warning_details.hide()
        self._warning_button.toggled.connect(self._warning_details.setVisible)
        layout.addWidget(self._warning_details)

        # ── Signal type selector ──────────────────────────────────
        type_row = QHBoxLayout()
        type_label = QLabel("Signal type / scope:")
        type_label.setStyleSheet("font-weight: bold;")
        self._signal_type_combo = QComboBox()
        self._signal_type_combo.setToolTip(
            "Select the Tier 1 signal type/settings group. When a raw "
            "signal is active, the matching type is selected and edits are "
            "saved locally for that signal in this recording."
        )
        self._signal_type_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed,
        )
        type_row.addWidget(type_label)
        type_row.addWidget(self._signal_type_combo, 1)
        layout.addLayout(type_row)

        # ── Per-channel selector (shown for ECG/Resp/PPG when multiple) ──
        self._channel_section = QWidget()
        ch_layout = QHBoxLayout(self._channel_section)
        ch_layout.setContentsMargins(0, 0, 0, 0)
        ch_label = QLabel("Channel:")
        ch_label.setStyleSheet("color: #aaa;")
        self._channel_combo = QComboBox()
        self._channel_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed,
        )
        self._reset_channel_btn = QPushButton("Reset to default")
        self._reset_channel_btn.setEnabled(False)
        self._reset_channel_btn.setToolTip(
            "Remove per-signal overrides for this channel"
        )
        ch_layout.addWidget(ch_label)
        ch_layout.addWidget(self._channel_combo, 1)
        ch_layout.addWidget(self._reset_channel_btn)
        self._channel_section.setVisible(False)
        layout.addWidget(self._channel_section)

        # ── Category-specific settings groups ─────────────────────
        self._build_ecg_group(layout)
        self._build_accel_group(layout)
        self._build_resp_group(layout)
        self._build_ppg_group(layout)
        self._build_gyro_group(layout)
        self._build_signal_quality_group(layout)

        layout.addStretch()

        scroll.setWidget(scroll_widget)
        outer.addWidget(scroll)

        # ── Action buttons (outside scroll so they're always visible) ──
        self._restore_btn = QPushButton("Restore Defaults")
        self._restore_btn.setToolTip(
            "Reset settings for the selected signal type to factory defaults"
        )
        self._restore_btn.setEnabled(False)
        self._apply_btn = QPushButton("Apply")
        self._apply_btn.setToolTip(
            "Apply settings and reprocess — results update in the plot"
        )
        self._apply_btn.setEnabled(False)
        self._apply_btn.setStyleSheet(
            "QPushButton { background: #2a6dd4; color: white; padding: 6px 16px; "
            "border-radius: 3px; font-weight: bold; }"
            "QPushButton:hover { background: #3578e0; }"
            "QPushButton:disabled { background: #444; color: #888; }"
        )
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(8, 4, 8, 4)
        btn_row.addWidget(self._restore_btn)
        btn_row.addStretch()
        btn_row.addWidget(self._apply_btn)
        outer.addLayout(btn_row)

        # ── Embedded preview chart ────────────────────────────────────
        # Fixed below the settings scroll — always visible.  Updates in
        # real-time (300 ms debounce) whenever a parameter changes.
        preview_box = QGroupBox("Preview (current view window)")
        preview_box.setStyleSheet(
            "QGroupBox { font-size: 11px; color: #aaa; margin-top: 6px; }"
        )
        preview_layout = QVBoxLayout(preview_box)
        preview_layout.setContentsMargins(4, 12, 4, 4)
        preview_layout.setSpacing(2)

        self._preview_plot = pg.PlotWidget(background="#1a1a1a")
        self._preview_plot.setMinimumHeight(140)
        self._preview_plot.setMaximumHeight(200)
        self._preview_plot.showGrid(x=False, y=False)
        self._preview_plot.getAxis("bottom").setStyle(tickFont=None, tickTextOffset=2)
        self._preview_plot.getAxis("left").setStyle(tickFont=None, tickTextOffset=2)
        self._preview_plot.getAxis("bottom").setLabel("Time (s)", color="#888")
        self._preview_plot.setMouseEnabled(x=False, y=False)
        self._preview_plot.hideButtons()

        self._preview_label = QLabel("Waiting for preview…")
        self._preview_label.setStyleSheet("font-size: 10px; color: #777; padding: 2px 4px;")

        preview_layout.addWidget(self._preview_plot)
        preview_layout.addWidget(self._preview_label)
        outer.addWidget(preview_box)

    # ── ECG ───────────────────────────────────────────────────────

    def _build_ecg_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("ECG Peak Detection")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._ecg_method = QComboBox()
        for method in _ECG_METHODS:
            self._ecg_method.addItem(_ECG_METHOD_LABELS.get(method, method), method)
        self._ecg_method.setToolTip(
            "NeuroKit finds initial candidates on a cleaned ECG. Physiogazing checks raw extrema, "
            "detector gaps and recurring competing peaks. Inspect missing, shifted or extra beats "
            "before analysis. A preview uses only the visible waveform."
        )
        form.addRow("Peak method:", self._ecg_method)

        self._bp_low = QDoubleSpinBox()
        self._bp_low.setRange(0.1, 5.0)
        self._bp_low.setSingleStep(0.1)
        self._bp_low.setDecimals(1)
        self._bp_low.setSuffix(" Hz")
        form.addRow("Edge guard frequency:", self._bp_low)

        self._bp_high = QDoubleSpinBox()
        self._bp_high.setRange(10.0, 100.0)
        self._bp_high.setSingleStep(5.0)
        self._bp_high.setDecimals(1)
        self._bp_high.setSuffix(" Hz")
        form.addRow("Bandpass high:", self._bp_high)

        self._powerline_notch = QCheckBox("Filter mains interference")
        self._powerline_notch.setToolTip(
            "Apply NeuroKit mains filtering at the selected frequency. "
            "The 0.5 Hz high-pass stage remains active when this is off."
        )
        form.addRow("Powerline:", self._powerline_notch)

        self._powerline_freq = QComboBox()
        self._powerline_freq.addItem("50 Hz", 50.0)
        self._powerline_freq.addItem("60 Hz", 60.0)
        self._powerline_freq.setToolTip("Choose the mains frequency at the recording site.")
        form.addRow("Powerline freq:", self._powerline_freq)

        self._min_rr = QDoubleSpinBox()
        self._min_rr.setRange(100, 1000)
        self._min_rr.setSingleStep(50)
        self._min_rr.setDecimals(0)
        self._min_rr.setSuffix(" ms")
        self._min_rr.setToolTip(
            "Shortest R-R interval (ms) retained by the software gate.\n"
            "\n"
            "In simple words: closer candidate events receive an exclusion label; the rule does "
            "not establish their physiologic cause.\n"
            "\n"
            "Used as the refractory-period gate after peak detection. Default 300 ms "
            "corresponds to 200 bpm. Select another value only under a documented, "
            "population- and protocol-specific rule. Must be strictly less than Max RR."
        )
        form.addRow("Min RR interval:", self._min_rr)

        self._max_rr = QDoubleSpinBox()
        self._max_rr.setRange(500, 5000)
        self._max_rr.setSingleStep(100)
        self._max_rr.setDecimals(0)
        self._max_rr.setSuffix(" ms")
        self._max_rr.setToolTip(
            "Longest R-R interval (ms) retained by the software gate.\n"
            "\n"
            "In simple words: longer gaps are marked as candidates for review rather than "
            "classified as missed beats or true slow rhythm.\n"
            "\n"
            "Default 2000 ms corresponds to 30 bpm. It splits long gaps into review candidates "
            "for the configured repair/annotation path. Select another value only under a "
            "documented protocol appropriate to the target population."
        )
        form.addRow("Max RR interval:", self._max_rr)

        self._ectopic_thresh = QDoubleSpinBox()
        self._ectopic_thresh.setRange(0.01, 1.0)
        self._ectopic_thresh.setSingleStep(0.05)
        self._ectopic_thresh.setDecimals(2)
        self._ectopic_thresh.setToolTip(
            "Fractional deviation from the local median R-R needed to assign the heuristic "
            "ectopic-candidate label.\n"
            "\n"
            "In simple words: how different a beat must be from its neighbours to be tagged "
            "with the operational E label.\n"
            "\n"
            "A beat is tagged ectopic when |RR − median(local_RR)| / median(local_RR) exceeds "
            "this fraction. The local median uses a rolling window and MASKS OUT RR intervals "
            "already flagged 'A' (artifact) so a single spurious RR does not poison neighbours. "
            "A PVC-compensatory-pause heuristic (Camm et al. 1996, Task Force HRV) then "
            "clears the post-pause interval in a short-then-long pair while retaining the first "
            "candidate label. Default 0.20 is an operational software setting, not a validated "
            "ectopy cutoff. E-labelled intervals are excluded before derived IBI SignalSeries "
            "are built."
        )
        form.addRow("Ectopic threshold:", self._ectopic_thresh)

        self._category_widgets["ecg"] = [
            ("peak_method", self._ecg_method),
            ("bandpass_low_hz", self._bp_low),
            ("bandpass_high_hz", self._bp_high),
            ("powerline_notch", self._powerline_notch),
            ("powerline_freq_hz", self._powerline_freq),
            ("min_rr_ms", self._min_rr),
            ("max_rr_ms", self._max_rr),
            ("ectopic_threshold", self._ectopic_thresh),
        ]
        self._category_forms["ecg"] = form
        self._category_groups["ecg"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── Accelerometry ─────────────────────────────────────────────

    def _build_accel_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Accelerometry")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._accel_epoch = QDoubleSpinBox()
        self._accel_epoch.setRange(1.0, 60.0)
        self._accel_epoch.setSingleStep(1.0)
        self._accel_epoch.setDecimals(1)
        self._accel_epoch.setSuffix(" s")
        self._accel_epoch.setToolTip(
            "Length of each non-overlapping accelerometer window used for epoch-level "
            "aggregates (RMS, activity counts).\n"
            "\n"
            "In simple words: how wide a chunk of accelerometer data is summarised at once.\n"
            "\n"
            "Default 5 s matches common actigraphy epochs. Shorter epochs (1–3 s) resolve "
            "short bursts but are noisier; longer epochs (15–30 s) smooth activity counts but "
            "blur transitions. Outlier detection is intentionally disabled on epoch-level "
            "aggregates because these are already summary statistics, not raw beats."
        )
        form.addRow("Epoch duration:", self._accel_epoch)

        self._accel_hp = QDoubleSpinBox()
        self._accel_hp.setRange(0.1, 5.0)
        self._accel_hp.setSingleStep(0.1)
        self._accel_hp.setDecimals(1)
        self._accel_hp.setSuffix(" Hz")
        self._accel_hp.setToolTip(
            "High-pass cutoff (Hz) applied to each axis to remove the gravity (DC) component "
            "before epoch features are computed.\n"
            "\n"
            "In simple words: take out the constant pull of gravity so we only see actual "
            "movement.\n"
            "\n"
            "Default 0.5 Hz (4th-order Butterworth, zero-phase) preserves movement dynamics "
            "while eliminating slow postural drift. Lower (0.1 Hz) captures slower postural "
            "transitions but lets orientation change leak into activity counts; higher (1–2 Hz) "
            "is aggressive and can attenuate slow limb movement."
        )
        form.addRow("High-pass cutoff:", self._accel_hp)

        self._accel_vm = QCheckBox("Compute vector magnitude")
        self._accel_vm.setToolTip(
            "Add the Euclidean magnitude √(x² + y² + z²) across available axes as a derived "
            "signal.\n"
            "\n"
            "In simple words: combine the three directions into one overall 'how much movement' "
            "number.\n"
            "\n"
            "Leaving this on gives an orientation-invariant activity trace; turn it off if you "
            "only care about a specific axis (e.g. vertical-axis step detection)."
        )
        form.addRow("", self._accel_vm)

        self._accel_thresh = QDoubleSpinBox()
        self._accel_thresh.setRange(0.001, 1.0)
        self._accel_thresh.setSingleStep(0.01)
        self._accel_thresh.setDecimals(3)
        self._accel_thresh.setSuffix(" g")
        self._accel_thresh.setToolTip(
            "Activity threshold (in g) used for per-epoch activity-count computation.\n"
            "\n"
            "In simple words: movement below this amount is treated as 'stillness'.\n"
            "\n"
            "Typical sedentary/ambulatory cutoffs sit around 0.03–0.10 g (default 0.05 g). "
            "Lower values make the count sensitive to postural sway and fidgeting; higher "
            "values only flag larger movements."
        )
        form.addRow("Activity threshold:", self._accel_thresh)

        self._category_widgets["accel"] = [
            ("epoch_duration_sec", self._accel_epoch),
            ("high_pass_hz", self._accel_hp),
            ("compute_vector_magnitude", self._accel_vm),
            ("activity_threshold_g", self._accel_thresh),
        ]
        self._category_forms["accel"] = form
        self._category_groups["accel"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── Respiratory ───────────────────────────────────────────────

    def _build_resp_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Respiratory")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        # Cleaning method selector — determines which parameters below apply.
        self._resp_cleaning_method = QComboBox()
        self._resp_cleaning_method.addItem(
            "NeuroKit2 Khodadad 2018 (software default)", "neurokit2_khodadad2018",
        )
        self._resp_cleaning_method.addItem(
            "scipy legacy — tune parameters below (alternative)", "scipy_legacy",
        )
        self._resp_cleaning_method.setToolTip(
            "The NeuroKit2 path uses the cited Khodadad implementation with fixed internal "
            "parameters; a citation does not establish validity for this sensor or protocol.\n"
            "The scipy legacy path exposes bandpass, prominence, and spike-suppression controls."
        )
        form.addRow("Basic method:", self._resp_cleaning_method)

        def _with_preview_toggle(
            editor: QWidget,
            key: str,
            label: str,
            tooltip: str,
            *,
            checked: bool = False,
        ) -> QWidget:
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(6)
            layout.addWidget(editor, 1)
            toggle = QCheckBox(label)
            toggle.setChecked(checked)
            toggle.setToolTip(tooltip)
            self._resp_preview_widgets[key] = toggle
            layout.addWidget(toggle, 0)
            setattr(editor, "_form_field_container", row)
            return row

        self._resp_bp_low = QDoubleSpinBox()
        self._resp_bp_low.setRange(0.01, 0.5)
        self._resp_bp_low.setSingleStep(0.01)
        self._resp_bp_low.setDecimals(2)
        self._resp_bp_low.setSuffix(" Hz")
        self._resp_bp_low.setToolTip(
            "High-pass cutoff of the respiratory Butterworth bandpass (Hz).\n"
            "\n"
            "In simple words: remove very slow drift below this frequency.\n"
            "\n"
            "Default 0.05 Hz corresponds to a nominal ~3 cycles/min lower edge. Increase toward "
            "0.1 Hz to reject more drift on ambulatory "
            "piezo signals; decrease toward 0.01 Hz for very slow paced breathing protocols. "
            "Must be strictly less than Bandpass high or the config refuses to build.\n"
            "\n"
            "Interaction with Analysis mode: if this field is left at its default, the chosen "
            "Analysis mode preset (REST / SLEEP / SPEECH / AMBULATORY) supplies its own filter "
            "cutoff to respbelt (e.g. SLEEP uses 0.04 Hz). As soon as you edit this field away "
            "from the default, YOUR value overrides the preset and is forwarded to respbelt "
            "verbatim."
        )
        form.addRow(
            "Bandpass low:",
            _with_preview_toggle(
                self._resp_bp_low,
                "filtered_trace",
                "show",
                "Overlay the respiratory signal after the configured "
                "preprocessing/filtering.",
                checked=True,
            ),
        )

        self._resp_bp_high = QDoubleSpinBox()
        self._resp_bp_high.setRange(0.5, 5.0)
        self._resp_bp_high.setSingleStep(0.1)
        self._resp_bp_high.setDecimals(1)
        self._resp_bp_high.setSuffix(" Hz")
        self._resp_bp_high.setToolTip(
            "Low-pass cutoff of the respiratory Butterworth bandpass (Hz).\n"
            "\n"
            "In simple words: remove fast spikes and cardiac overlay above this frequency.\n"
            "\n"
            "Default 1.0 Hz corresponds to a nominal ~60 cycles/min upper edge. Raising the "
            "cutoff preserves faster components but can also retain more non-respiratory "
            "high-frequency content.\n"
            "\n"
            "Interaction with Analysis mode: if this field is left at its default, the chosen "
            "Analysis mode preset supplies its own filter cutoff to respbelt (REST 0.8 Hz, "
            "SLEEP 0.7 Hz, SPEECH 1.2 Hz, AMBULATORY 1.2 Hz). Editing this field away from the "
            "default forces YOUR value to override the preset."
        )
        form.addRow("Bandpass high:", self._resp_bp_high)

        self._resp_min_interval = QDoubleSpinBox()
        self._resp_min_interval.setRange(*_RESP_MIN_INTERVAL_RANGE)
        self._resp_min_interval.setSingleStep(0.5)
        self._resp_min_interval.setDecimals(1)
        self._resp_min_interval.setSuffix(" s")
        self._resp_min_interval.setToolTip(
            "Shortest breath-to-breath interval retained by the software gate (s).\n"
            "\n"
            "In simple words: candidate peaks closer together than this are rejected by the "
            "refractory rule; that does not establish that they are physiologically false.\n"
            "\n"
            "Default 1.0 s corresponds to 60 cycles/min. Candidate peaks within this time of "
            "the previous retained peak are rejected. Choose another value under a documented "
            "population- and protocol-specific rule."
        )
        form.addRow(
            "Min breath interval:",
            _with_preview_toggle(
                self._resp_min_interval,
                "min_interval_gates",
                "show",
                "Shade the period after each detected breath where another "
                "breath would be too close.",
            ),
        )

        self._resp_max_interval = QDoubleSpinBox()
        self._resp_max_interval.setRange(*_RESP_MAX_INTERVAL_RANGE)
        self._resp_max_interval.setSingleStep(1.0)
        self._resp_max_interval.setDecimals(1)
        self._resp_max_interval.setSuffix(" s")
        self._resp_max_interval.setToolTip(
            "Longest breath-to-breath interval retained by the software gate (s).\n"
            "\n"
            "In simple words: longer gaps receive a long-gap candidate flag. The flag cannot "
            "distinguish a missed detection, a respiratory pause, or another signal issue and "
            "is not an apnea diagnosis.\n"
            "\n"
            "Default 15.0 s corresponds to ~4 cycles/min. Gaps exceeding this enter the "
            "configured long-gap review/repair path. Select a threshold prospectively for the "
            "study protocol."
        )
        form.addRow(
            "Max breath interval:",
            _with_preview_toggle(
                self._resp_max_interval,
                "max_interval_lines",
                "show",
                "Draw the latest expected next-breath time after each "
                "detected breath.",
            ),
        )

        # ── spike suppression ───────────────────────────────────────
        self._resp_hampel_enabled = QCheckBox("Spike suppression (Hampel)")
        self._resp_hampel_enabled.setChecked(True)
        self._resp_hampel_enabled.setToolTip(
            "Replace samples meeting the configured local Hampel rule with the local "
            "median before peak detection. These are spike candidates, not verified artifacts."
        )
        form.addRow("", self._resp_hampel_enabled)

        self._resp_hampel_threshold = QDoubleSpinBox()
        self._resp_hampel_threshold.setRange(1.0, 10.0)
        self._resp_hampel_threshold.setSingleStep(0.5)
        self._resp_hampel_threshold.setDecimals(1)
        self._resp_hampel_threshold.setSuffix(" MAD")
        self._resp_hampel_threshold.setToolTip(
            "Sensitivity of the spike-candidate rule. Lower values replace more samples. "
            "Threshold suitability is sensor- and protocol-dependent."
        )
        form.addRow(
            "Spike threshold:",
            _with_preview_toggle(
                self._resp_hampel_threshold,
                "spike_threshold",
                "show",
                "Overlay a Hampel-style local threshold and mark samples "
                "that would be treated as spike candidates.",
            ),
        )

        self._resp_use_iqr = QCheckBox("IQR-based prominence")
        self._resp_use_iqr.setChecked(True)
        self._resp_use_iqr.setToolTip(
            "Base peak prominence on the interquartile range instead of max−min. "
            "This reduces the influence of extreme excursions on the threshold but "
            "does not identify true breaths."
        )
        form.addRow("", self._resp_use_iqr)

        self._resp_prominence = QDoubleSpinBox()
        self._resp_prominence.setRange(0.01, 0.5)
        self._resp_prominence.setSingleStep(0.05)
        self._resp_prominence.setDecimals(2)
        self._resp_prominence.setValue(0.20)
        self._resp_prominence.setToolTip(
            "RespBelt uses this fraction of the interquartile range and the weaker "
            "of two flanking peaks to reject small secondary peaks. In SciPy the "
            "fraction applies to the selected signal range with a noise floor. "
            "Check for missed shallow breaths when increasing this setting."
        )
        form.addRow("Prominence threshold:", self._resp_prominence)

        # ── respbelt analysis settings ──────────────────────────────
        self._resp_belt_kind = QComboBox()
        for label, data in [
            ("Unknown (conservative)", "unknown"),
            ("RIP / Inductance", "rip"),
            ("Piezo", "piezo"),
            ("PVDF", "pvdf"),
        ]:
            self._resp_belt_kind.addItem(label, data)
        self._resp_belt_kind.setToolTip(
            "Sensor type.  RIP/inductance enables physiology-oriented "
            "interpretation.  Piezo/PVDF uses a conservative flow.  "
            "Unknown defaults to the safe piezo path."
        )
        form.addRow("Belt type:", self._resp_belt_kind)

        self._resp_analysis_mode = QComboBox()
        for label, data in [
            ("General", "general"),
            ("Rest", "rest"),
            ("Sleep", "sleep"),
            ("Speech", "speech"),
            ("Ambulatory", "ambulatory"),
        ]:
            self._resp_analysis_mode.addItem(label, data)
        self._resp_analysis_mode.setToolTip(
            "Context preset.  Adjusts filter band, window length, "
            "SQI thresholds, and fusion policy."
        )
        form.addRow("Analysis mode:", self._resp_analysis_mode)

        self._resp_respbelt_window = QDoubleSpinBox()
        self._resp_respbelt_window.setRange(5.0, 120.0)
        self._resp_respbelt_window.setSingleStep(5.0)
        self._resp_respbelt_window.setDecimals(1)
        self._resp_respbelt_window.setSuffix(" s")
        self._resp_respbelt_window.setToolTip(
            "Window length for fused RR, relative depth, SQI, and confidence."
        )
        form.addRow(
            "Analysis window:",
            _with_preview_toggle(
                self._resp_respbelt_window,
                "analysis_windows",
                "show",
                "Shade the respbelt window spans used for fused RR, "
                "relative depth, SQI, and confidence.",
            ),
        )

        self._resp_respbelt_step = QDoubleSpinBox()
        self._resp_respbelt_step.setRange(1.0, 60.0)
        self._resp_respbelt_step.setSingleStep(1.0)
        self._resp_respbelt_step.setDecimals(1)
        self._resp_respbelt_step.setSuffix(" s")
        self._resp_respbelt_step.setToolTip(
            "Hop between respiratory analysis windows."
        )
        form.addRow("Analysis step:", self._resp_respbelt_step)

        self._resp_compute_rvt = QCheckBox("Compute relative RVT")
        self._resp_compute_rvt.setChecked(True)
        self._resp_compute_rvt.setToolTip(
            "Compute respiratory volume per time from relative belt "
            "excursion. This is not calibrated tidal volume."
        )
        form.addRow("", self._resp_compute_rvt)

        self._resp_respbelt_enabled = QCheckBox("Use RespBelt analysis (software default)")
        self._resp_respbelt_enabled.setChecked(False)
        self._resp_respbelt_enabled.setToolTip(
            "Run heuristic multi-estimator fusion, SQI, relative depth, and RVT. "
            "These outputs require sensor/protocol-specific validation. Uncheck "
            "for the basic peak-detection path only."
        )
        form.insertRow(0, self._resp_respbelt_enabled)

        # ── respbelt advanced (Batch I/J/K/L) ─────────────────────────
        # Detection method (Batch L): peaks_troughs vs slope_onsets.
        self._resp_detection_method = QComboBox()
        for label, data in [
            ("Follow mode preset", "peaks_troughs"),
            ("Slope onsets (speech / asymmetric)", "slope_onsets"),
        ]:
            self._resp_detection_method.addItem(label, data)
        self._resp_detection_method.setToolTip(
            "How respbelt locates candidate breath events. Slope onsets are "
            "an experimental alternative for speech/asymmetric waveforms; "
            "neither option is validated as generally superior."
        )
        form.addRow("Detection method:", self._resp_detection_method)

        # Amplitude method (Batch J): standard vs prepost.
        self._resp_amplitude_method = QComboBox()
        for label, data in [
            ("Follow mode preset", "standard"),
            ("Prepost (mean of pre + post trough)", "prepost"),
        ]:
            self._resp_amplitude_method.addItem(label, data)
        self._resp_amplitude_method.setToolTip(
            "Per-breath amplitude formula.  Prepost averages the peak-"
            "to-pre-trough and peak-to-post-trough excursions. It changes the "
            "amplitude estimand and is not validated as more accurate."
        )
        form.addRow("Amplitude method:", self._resp_amplitude_method)

        # Heuristic sigh-candidate rule (Batch I).
        self._resp_sigh_enabled = QCheckBox("Enable heuristic sigh-candidate labels")
        self._resp_sigh_enabled.setChecked(True)
        self._resp_sigh_enabled.setToolTip(
            "Flag heuristic sigh candidates whose RELATIVE EXCURSION exceeds "
            "N times the local baseline. Cherniack (1981) and Vlemincx (2013) "
            "provide physiological context but do not validate this software "
            "rule. Outputs are relative excursion, not tidal volume."
        )
        form.addRow("", self._resp_sigh_enabled)

        self._resp_sigh_multiplier = QDoubleSpinBox()
        self._resp_sigh_multiplier.setRange(1.5, 3.0)
        self._resp_sigh_multiplier.setSingleStep(0.1)
        self._resp_sigh_multiplier.setDecimals(2)
        self._resp_sigh_multiplier.setValue(2.0)
        self._resp_sigh_multiplier.setSuffix("× baseline")
        self._resp_sigh_multiplier.setToolTip(
            "Relative-excursion ratio above which a breath is labelled a sigh "
            "candidate. 2.0 is an operational default, not a tidal-volume "
            "equivalent or validated human classification cutoff."
        )
        form.addRow("Sigh threshold:", self._resp_sigh_multiplier)

        # Sigh advanced (Batch SS).
        self._resp_sigh_baseline_breaths = QSpinBox()
        self._resp_sigh_baseline_breaths.setRange(3, 30)
        self._resp_sigh_baseline_breaths.setSingleStep(1)
        self._resp_sigh_baseline_breaths.setValue(10)
        self._resp_sigh_baseline_breaths.setToolTip(
            "Number of recent valid breaths used as the sigh baseline.  "
            "The heuristic candidate rule is evaluated only after the pool reaches this size "
            "(irreducible floor of 3)."
        )
        form.addRow("Sigh baseline breaths:", self._resp_sigh_baseline_breaths)

        self._resp_sigh_baseline_mode = QComboBox()
        for label, data in [
            ("Rolling median (software default)", "rolling_median"),
            ("Rolling trimmed mean (20% trim)", "rolling_trimmed_mean"),
        ]:
            self._resp_sigh_baseline_mode.addItem(label, data)
        self._resp_sigh_baseline_mode.setToolTip(
            "How the sigh baseline is aggregated over the rolling window."
        )
        form.addRow("Sigh baseline mode:", self._resp_sigh_baseline_mode)

        self._resp_sigh_min_quality = QDoubleSpinBox()
        self._resp_sigh_min_quality.setRange(0.0, 1.0)
        self._resp_sigh_min_quality.setSingleStep(0.1)
        self._resp_sigh_min_quality.setDecimals(2)
        self._resp_sigh_min_quality.setValue(0.5)
        self._resp_sigh_min_quality.setToolTip(
            "Minimum heuristic per-breath local_quality for sigh candidacy. "
            "The score is an internal rule, not a calibrated probability or "
            "validated signal-quality scale."
        )
        form.addRow("Sigh min quality:", self._resp_sigh_min_quality)

        self._resp_sigh_separate_context = QCheckBox(
            "Separate sigh baseline per context (rest vs talking)"
        )
        self._resp_sigh_separate_context.setChecked(True)
        self._resp_sigh_separate_context.setToolTip(
            "When True, sigh baselines are computed per context_label.  "
            "Requires context labels on breath records; otherwise all "
            "breaths pool under the empty-string context."
        )
        form.addRow("", self._resp_sigh_separate_context)

        # Depth-signal path (Batch K).
        self._resp_use_depth_signal = QCheckBox(
            "Use separate depth-signal preprocessing (piezo amplitude fidelity)"
        )
        self._resp_use_depth_signal.setChecked(False)
        self._resp_use_depth_signal.setToolTip(
            "When enabled, a lighter-filtered companion signal (default "
            "0–1.5 Hz) supplies amplitudes while the rate signal "
            "remains tightly bandpassed for detection. This experimental "
            "option changes relative excursion and requires device-specific "
            "validation; it is not a calibrated amplitude recovery."
        )
        form.addRow("", self._resp_use_depth_signal)

        self._resp_depth_filter_low = QDoubleSpinBox()
        self._resp_depth_filter_low.setRange(0.0, 0.5)
        self._resp_depth_filter_low.setSingleStep(0.01)
        self._resp_depth_filter_low.setDecimals(2)
        self._resp_depth_filter_low.setValue(0.0)
        self._resp_depth_filter_low.setSuffix(" Hz")
        self._resp_depth_filter_low.setToolTip(
            "High-pass cutoff for the depth signal.  0.0 = detrend only."
        )
        form.addRow("Depth filter low:", self._resp_depth_filter_low)

        self._resp_depth_filter_high = QDoubleSpinBox()
        self._resp_depth_filter_high.setRange(0.5, 5.0)
        self._resp_depth_filter_high.setSingleStep(0.1)
        self._resp_depth_filter_high.setDecimals(2)
        self._resp_depth_filter_high.setValue(1.5)
        self._resp_depth_filter_high.setSuffix(" Hz")
        self._resp_depth_filter_high.setToolTip(
            "Low-pass cutoff for the depth signal.  Default 1.5 Hz "
            "preserves excursion up to ~90 br/min."
        )
        form.addRow("Depth filter high:", self._resp_depth_filter_high)

        self._resp_depth_hampel = QCheckBox("Apply Hampel to depth signal")
        self._resp_depth_hampel.setChecked(False)
        self._resp_depth_hampel.setToolTip(
            "Hampel spike suppression on the depth signal.  Default off; "
            "enable only if isolated spikes bleed into amplitudes."
        )
        form.addRow("", self._resp_depth_hampel)

        # Hampel window (Batch SS surfacing, was hidden).
        self._resp_hampel_window_sec = QDoubleSpinBox()
        self._resp_hampel_window_sec.setRange(0.1, 5.0)
        self._resp_hampel_window_sec.setSingleStep(0.1)
        self._resp_hampel_window_sec.setDecimals(2)
        self._resp_hampel_window_sec.setValue(0.5)
        self._resp_hampel_window_sec.setSuffix(" s")
        self._resp_hampel_window_sec.setToolTip(
            "Hampel half-window in SECONDS (fs-invariant).  Converted to "
            "samples at runtime using the analysis sampling rate."
        )
        form.addRow("Hampel window:", self._resp_hampel_window_sec)

        # Bandpass order (Batch SS surfacing).
        self._resp_bandpass_order = QSpinBox()
        self._resp_bandpass_order.setRange(1, 10)
        self._resp_bandpass_order.setSingleStep(1)
        self._resp_bandpass_order.setValue(4)
        self._resp_bandpass_order.setToolTip(
            "Butterworth order for the respiratory bandpass."
        )
        form.addRow("Bandpass order:", self._resp_bandpass_order)

        # Dual-RIP phase-angle method (Batch HH / RR).
        self._resp_phase_angle_method = QComboBox()
        for label, data in [
            ("Hilbert (broadband, fast)", "hilbert"),
            ("Lissajous intercept (research preview)", "konno_mead"),
        ]:
            self._resp_phase_angle_method.addItem(label, data)
        self._resp_phase_angle_method.setToolTip(
            "Thoracoabdominal phase-angle algorithm for dual-RIP "
            "recordings.  The Lissajous option is a whole-window, "
            "mid-excursion intercept estimator with correlation-based "
            "quadrant resolution; it is not a canonical per-breath "
            "clinical implementation.  Both options are research-preview "
            "estimators, not standalone diagnostics.  Single-belt "
            "recordings ignore this setting."
        )
        form.addRow("Phase-angle method:", self._resp_phase_angle_method)

        self._category_widgets["resp"] = [
            ("cleaning_method", self._resp_cleaning_method),
            ("bandpass_low_hz", self._resp_bp_low),
            ("bandpass_high_hz", self._resp_bp_high),
            ("min_breath_interval_sec", self._resp_min_interval),
            ("max_breath_interval_sec", self._resp_max_interval),
            ("hampel_enabled", self._resp_hampel_enabled),
            ("hampel_threshold", self._resp_hampel_threshold),
            ("use_iqr_prominence", self._resp_use_iqr),
            ("peak_prominence_fraction", self._resp_prominence),
            ("belt_kind", self._resp_belt_kind),
            ("analysis_mode", self._resp_analysis_mode),
            ("respbelt_window_sec", self._resp_respbelt_window),
            ("respbelt_step_sec", self._resp_respbelt_step),
            ("compute_rvt", self._resp_compute_rvt),
            ("respbelt_enabled", self._resp_respbelt_enabled),
            ("detection_method", self._resp_detection_method),
            ("amplitude_method", self._resp_amplitude_method),
            ("sigh_detection_enabled", self._resp_sigh_enabled),
            ("sigh_multiplier", self._resp_sigh_multiplier),
            ("sigh_baseline_breaths", self._resp_sigh_baseline_breaths),
            ("sigh_baseline_mode", self._resp_sigh_baseline_mode),
            ("sigh_min_quality", self._resp_sigh_min_quality),
            ("sigh_separate_context_baselines", self._resp_sigh_separate_context),
            ("use_separate_depth_signal", self._resp_use_depth_signal),
            ("depth_filter_low_hz", self._resp_depth_filter_low),
            ("depth_filter_high_hz", self._resp_depth_filter_high),
            ("depth_hampel_enabled", self._resp_depth_hampel),
            ("hampel_window_sec", self._resp_hampel_window_sec),
            ("bandpass_order", self._resp_bandpass_order),
            ("phase_angle_method", self._resp_phase_angle_method),
        ]
        self._category_forms["resp"] = form
        self._category_groups["resp"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── PPG ───────────────────────────────────────────────────────

    def _build_ppg_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("PPG (Photoplethysmography)")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._ppg_cleaning_method = QComboBox()
        for method, label in _PPG_CLEANING_LABELS.items():
            self._ppg_cleaning_method.addItem(label, method)
        form.addRow("Method:", self._ppg_cleaning_method)

        self._ppg_bp_low = QDoubleSpinBox()
        self._ppg_bp_low.setRange(0.1, 2.0)
        self._ppg_bp_low.setSingleStep(0.1)
        self._ppg_bp_low.setDecimals(1)
        self._ppg_bp_low.setSuffix(" Hz")
        self._ppg_bp_low.setToolTip(
            "High-pass cutoff of the PPG Butterworth bandpass (Hz).\n"
            "\n"
            "In simple words: remove slow light-source drift below this frequency.\n"
            "\n"
            "Only the SciPy method uses this setting. Lower values preserve "
            "respiratory modulation of the PPG but let motion drift through. A higher cutoff "
            "rejects drift more aggressively but attenuates the respiratory envelope."
        )
        form.addRow("Bandpass low:", self._ppg_bp_low)

        self._ppg_bp_high = QDoubleSpinBox()
        self._ppg_bp_high.setRange(2.0, 20.0)
        self._ppg_bp_high.setSingleStep(1.0)
        self._ppg_bp_high.setDecimals(1)
        self._ppg_bp_high.setSuffix(" Hz")
        self._ppg_bp_high.setToolTip(
            "Low-pass cutoff of the PPG Butterworth bandpass (Hz).\n"
            "\n"
            "In simple words: remove fast noise and the second (dicrotic) bump above this "
            "frequency.\n"
            "\n"
            "Only the SciPy method uses this setting. "
            "Default 5 Hz follows Tamura et al. 2014 (suppresses dicrotic-notch harmonics near "
            "8 Hz that otherwise trigger false double-peak detection). Raise only for "
            "morphology-feature research on very clean traces."
        )
        form.addRow("Bandpass high:", self._ppg_bp_high)

        self._ppg_min_dist = QDoubleSpinBox()
        self._ppg_min_dist.setRange(0.1, 1.0)
        self._ppg_min_dist.setSingleStep(0.05)
        self._ppg_min_dist.setDecimals(2)
        self._ppg_min_dist.setSuffix(" s")
        self._ppg_min_dist.setToolTip(
            "Shortest pulse-to-pulse interval (s) retained by the software gate.\n"
            "\n"
            "In simple words: closer candidate peaks are rejected by the refractory rule; the "
            "rule does not establish their physiologic cause.\n"
            "\n"
            "Default 0.25 s = 240 bpm, which covers exercise tachycardia and SVT. Acts as a "
            "refractory gate on the scipy find_peaks pass and is forwarded to the NeuroKit "
            "cleaner where relevant. Decrease only for neonatal PPG."
        )
        form.addRow("Min peak distance:", self._ppg_min_dist)

        self._ppg_max_dist = QDoubleSpinBox()
        self._ppg_max_dist.setRange(0.5, 5.0)
        self._ppg_max_dist.setSingleStep(0.1)
        self._ppg_max_dist.setDecimals(1)
        self._ppg_max_dist.setSuffix(" s")
        self._ppg_max_dist.setToolTip(
            "Longest pulse-to-pulse interval (s) retained by the software gate.\n"
            "\n"
            "In simple words: longer gaps receive a missed-pulse candidate flag for review.\n"
            "\n"
            "Default 2.0 s corresponds to ~30 bpm. Intervals longer than this enter the "
            "configured review/repair path; the flag does not distinguish physiology from "
            "detection failure."
        )
        form.addRow("Max peak distance:", self._ppg_max_dist)

        self._ppg_ectopic = QDoubleSpinBox()
        self._ppg_ectopic.setRange(0.01, 1.0)
        self._ppg_ectopic.setSingleStep(0.05)
        self._ppg_ectopic.setDecimals(2)
        self._ppg_ectopic.setToolTip(
            "Fractional deviation from the local median PPI needed to classify a pulse as "
            "ectopic.\n"
            "\n"
            "In simple words: how different a pulse-to-pulse interval must be from neighbours "
            "to be tagged abnormal (E).\n"
            "\n"
            "Same formula and safeguards as the ECG field: |PPI − median(local_PPI)| / "
            "median(local_PPI) > threshold, with artifact-flagged PPI values masked out of the "
            "rolling median and the same PVC-compensatory-pause rule un-flagging the post-pause "
            "normal pulse in a short-then-long pair. Default 0.20 is an operational software "
            "setting, not a validated cutoff for a sensor, population, or clinical context. "
            "Change it only under a documented protocol with signal review; sensitivity and "
            "specificity for alternate thresholds are not established here. Ectopic-"
            "tagged pulses are excluded before the derived PPI SignalSeries is built."
        )
        form.addRow("Ectopic threshold:", self._ppg_ectopic)

        self._ppg_prominence = QDoubleSpinBox()
        self._ppg_prominence.setRange(0.01, 0.5)
        self._ppg_prominence.setSingleStep(0.05)
        self._ppg_prominence.setDecimals(2)
        self._ppg_prominence.setToolTip("Minimum prominence as a fraction of the filtered signal range.")
        form.addRow("Prominence threshold:", self._ppg_prominence)

        self._category_widgets["ppg"] = [
            ("cleaning_method", self._ppg_cleaning_method),
            ("peak_prominence_fraction", self._ppg_prominence),
            ("bandpass_low_hz", self._ppg_bp_low),
            ("bandpass_high_hz", self._ppg_bp_high),
            ("min_peak_distance_sec", self._ppg_min_dist),
            ("max_peak_distance_sec", self._ppg_max_dist),
            ("ectopic_threshold", self._ppg_ectopic),
        ]
        self._category_forms["ppg"] = form
        self._category_groups["ppg"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── Gyroscopy ─────────────────────────────────────────────────

    def _build_gyro_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Gyroscopy")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._gyro_epoch = QDoubleSpinBox()
        self._gyro_epoch.setRange(1.0, 60.0)
        self._gyro_epoch.setSingleStep(1.0)
        self._gyro_epoch.setDecimals(1)
        self._gyro_epoch.setSuffix(" s")
        self._gyro_epoch.setToolTip(
            "Length of each non-overlapping gyroscope window used for epoch-level aggregates.\n"
            "\n"
            "In simple words: how wide a chunk of gyroscope data is summarised at once.\n"
            "\n"
            "Default 5 s matches the accelerometer epoch so derived activity and orientation "
            "metrics align in time. Shorter windows resolve brief rotations, longer windows "
            "smooth over stepping cadence."
        )
        form.addRow("Epoch duration:", self._gyro_epoch)

        self._gyro_hp = QDoubleSpinBox()
        self._gyro_hp.setRange(0.0, 5.0)
        self._gyro_hp.setSingleStep(0.01)
        self._gyro_hp.setDecimals(2)
        self._gyro_hp.setSuffix(" Hz")
        self._gyro_hp.setToolTip(
            "High-pass cutoff (Hz) to remove slow bias drift from MEMS gyroscopes.\n"
            "\n"
            "In simple words: cancel out the slow 'ghost rotation' that gyro chips accumulate "
            "over time.\n"
            "\n"
            "MEMS gyroscopes drift by 1–10 deg/s per hour. A small positive cutoff (0.01–0.05 Hz) "
            "removes this drift while preserving real movement dynamics. Default 0.0 disables the "
            "filter, which is safe for short or pre-calibrated recordings where drift has not "
            "accumulated. Above 1 Hz the filter starts to attenuate actual slow rotations."
        )
        form.addRow("High-pass cutoff:", self._gyro_hp)

        self._category_widgets["gyro"] = [
            ("epoch_duration_sec", self._gyro_epoch),
            ("high_pass_hz", self._gyro_hp),
        ]
        self._category_forms["gyro"] = form
        self._category_groups["gyro"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── Signal quality ────────────────────────────────────────────

    def _build_signal_quality_group(self, parent_layout: QVBoxLayout) -> None:
        group = QGroupBox("Signal Quality")
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._min_snr = QDoubleSpinBox()
        self._min_snr.setRange(0.0, 30.0)
        self._min_snr.setSingleStep(1.0)
        self._min_snr.setDecimals(1)
        self._min_snr.setSuffix(" dB")
        self._min_snr.setToolTip(
            "SNR below this value (in dB) marks a window as BAD quality.\n"
            "\n"
            "In simple words: if the signal is this quiet relative to the noise, we treat the "
            "whole window as unusable.\n"
            "\n"
            "Computed per Signal Quality window (default 10 s). Default 10 dB is appropriate for "
            "ECG; respiratory and PPG defaults are lower (≈5 dB) because their bands naturally "
            "carry more low-frequency noise. Values set here apply to ECG and any signal type "
            "without an explicit override."
        )
        form.addRow("Min SNR (bad):", self._min_snr)

        self._marginal_snr = QDoubleSpinBox()
        self._marginal_snr.setRange(5.0, 40.0)
        self._marginal_snr.setSingleStep(1.0)
        self._marginal_snr.setDecimals(1)
        self._marginal_snr.setSuffix(" dB")
        self._marginal_snr.setToolTip(
            "SNR between Min SNR and this value marks a window as MARGINAL quality.\n"
            "\n"
            "In simple words: the grey zone between 'clean enough' and 'too noisy to trust'.\n"
            "\n"
            "Marginal windows are usable but flagged so downstream QC and export can surface "
            "the caveat. Default 15 dB. Must be greater than Min SNR (bad)."
        )
        form.addRow("Marginal SNR:", self._marginal_snr)

        self._category_groups["signal_quality"] = group
        group.setVisible(False)
        parent_layout.addWidget(group)

    # ── Signal connections ────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._signal_type_combo.currentIndexChanged.connect(
            self._on_signal_type_changed,
        )
        self._channel_combo.currentIndexChanged.connect(
            self._on_channel_changed,
        )
        self._reset_channel_btn.clicked.connect(self._on_reset_channel)
        self._apply_btn.clicked.connect(self._on_apply)
        self._restore_btn.clicked.connect(self._on_restore_defaults)

        # Connect all setting widgets to debounced preview and explicit apply
        all_widgets = [w for fields in self._category_widgets.values() for _, w in fields]
        all_widgets.extend((self._min_snr, self._marginal_snr))
        for widget in all_widgets:
            if isinstance(widget, (QDoubleSpinBox, QSpinBox)):
                widget.valueChanged.connect(self._on_setting_changed)
            elif isinstance(widget, QCheckBox):
                widget.stateChanged.connect(self._on_setting_changed)
            elif isinstance(widget, QComboBox):
                widget.currentIndexChanged.connect(self._on_setting_changed)

        for widget in self._resp_preview_widgets.values():
            widget.stateChanged.connect(self._on_preview_overlay_changed)

    # ── Populate helpers ──────────────────────────────────────────

    def _populate_signal_type_combo(self, restore_category: str = "") -> None:
        """Build signal type dropdown from available raw signals.

        Parameters
        ----------
        restore_category
            If non-empty, try to re-select this category after repopulating.
        """
        self._signal_type_combo.blockSignals(True)
        self._signal_type_combo.clear()

        if not self._available_raw_signals:
            self._signal_type_combo.addItem("No signals loaded", "")
            self._signal_type_combo.setEnabled(False)
            self._signal_type_combo.blockSignals(False)
            return

        # Determine which categories have actual signals present
        present_categories: set[str] = set(self._available_raw_signals.values())

        added = False
        for cat_key, cat_label in _CATEGORIES:
            if cat_key in present_categories:
                count = sum(
                    1 for v in self._available_raw_signals.values()
                    if v == cat_key
                )
                label = f"{cat_label} ({count} signal{'s' if count != 1 else ''})"
                self._signal_type_combo.addItem(label, cat_key)
                added = True
            elif cat_key == "signal_quality" and self._available_raw_signals:
                # Signal quality is always available when any signals exist
                self._signal_type_combo.addItem(cat_label, cat_key)
                added = True

        # Restore previous category selection if still available
        if restore_category and added:
            idx = self._signal_type_combo.findData(restore_category)
            if idx >= 0:
                self._signal_type_combo.setCurrentIndex(idx)

        self._signal_type_combo.setEnabled(added)
        self._signal_type_combo.blockSignals(False)

        if added:
            cat = self._signal_type_combo.currentData()
            self._last_active_category = cat

    def _set_interval_value(
        self, spin: QDoubleSpinBox, value: float, label: str,
    ) -> None:
        """Retain a stored breath interval and flag it outside the usual range.

        ``QDoubleSpinBox.setValue()`` clamps to the widget range without
        emitting anything, so a clamped value would make the panel report —
        and reprocess with — a config the user never chose.
        """
        lower, upper = spin.minimum(), spin.maximum()
        _set_widget_value(spin, value)
        if lower <= value <= upper:
            return
        message = (
            f"{label} {value} s is outside the panel range "
            f"[{lower}, {upper}] s. The stored value has been retained."
        )
        logger.warning(message)
        # ``set_config`` repaints the status line after populating, so park
        # the message and let it have the last word there.
        self._load_clamp_warnings.append(message)

    def _populate_widgets(self, config: Tier1Config) -> None:
        """Set all widget values from *config*."""
        # ECG
        idx = _ECG_METHODS.index(config.ecg.peak_method) if config.ecg.peak_method in _ECG_METHODS else 0
        self._ecg_method.setCurrentIndex(idx)
        self._bp_low.setValue(config.ecg.bandpass_low_hz)
        self._bp_high.setValue(config.ecg.bandpass_high_hz)
        self._powerline_notch.setChecked(config.ecg.powerline_notch)
        self._powerline_freq.setCurrentIndex(0 if config.ecg.powerline_freq_hz == 50.0 else 1)
        self._min_rr.setValue(config.ecg.min_rr_ms)
        self._max_rr.setValue(config.ecg.max_rr_ms)
        self._ectopic_thresh.setValue(config.ecg.ectopic_threshold)

        # Accel
        self._accel_epoch.setValue(config.accel.epoch_duration_sec)
        self._accel_hp.setValue(config.accel.high_pass_hz)
        self._accel_vm.setChecked(config.accel.compute_vector_magnitude)
        self._accel_thresh.setValue(config.accel.activity_threshold_g)

        # Resp
        self._set_interval_value(
            self._resp_min_interval,
            config.resp.min_breath_interval_sec,
            "Min breath interval",
        )
        self._set_interval_value(
            self._resp_max_interval,
            config.resp.max_breath_interval_sec,
            "Max breath interval",
        )
        self._write_category_values("resp", dataclasses.asdict(config.resp))

        # PPG
        self._write_category_values("ppg", dataclasses.asdict(config.ppg))

        # Gyro
        self._gyro_epoch.setValue(config.gyro.epoch_duration_sec)
        self._gyro_hp.setValue(config.gyro.high_pass_hz)

        # Signal quality
        self._min_snr.setValue(config.signal_quality.min_snr_db)
        self._marginal_snr.setValue(config.signal_quality.marginal_snr_db)

        # Cache defaults for per-signal override diffing
        for cat in _OVERRIDABLE_CATEGORIES:
            if cat in self._category_widgets:
                self._defaults_cache[cat] = self._read_category_values(cat)

    # ── Signal type switching ─────────────────────────────────────

    def _on_signal_type_changed(self, index: int) -> None:
        # Save departing category's channel state so edits aren't lost
        # when the user switches signal types.
        if hasattr(self, "_last_active_category"):
            prev = self._last_active_category
            if prev in self._category_widgets:
                self._save_channel_state(prev)

        cat = self._signal_type_combo.currentData()
        self._last_active_category = cat
        if not cat:
            return
        self._update_visibility()
        # Show a preview for the newly selected signal type right away
        self.request_preview()

    def _update_visibility(self) -> None:
        """Show only the settings group for the selected signal type."""
        active_cat = self._signal_type_combo.currentData()
        if not active_cat:
            for group in self._category_groups.values():
                group.setVisible(False)
            self._channel_section.setVisible(False)
            self._apply_btn.setEnabled(False)
            self._restore_btn.setEnabled(False)
            self.set_status("Load a recording to configure signal processing.")
            return

        for cat_key, group in self._category_groups.items():
            group.setVisible(cat_key == active_cat)

        # Show per-channel selector for ECG/Resp/PPG whenever at least one
        # channel exists. This makes the local-vs-default scope explicit even
        # for recordings with only one channel of that type.
        has_channels = (
            active_cat in self._signals_by_category
            and len(self._signals_by_category[active_cat]) > 0
        )
        self._channel_section.setVisible(has_channels)
        if has_channels:
            self._populate_channel_combo(active_cat)

        self._apply_btn.setEnabled(True)
        self._restore_btn.setEnabled(True)

        # Category description
        desc_map = {
            "ecg": "R-peak detection parameters for ECG waveforms.",
            "resp": "Breath detection parameters for respiratory waveforms.",
            "ppg": "Pulse peak detection parameters for PPG waveforms.",
            "accel": "Epoch feature extraction for accelerometry signals.",
            "gyro": "Epoch feature extraction for gyroscopy signals.",
            "signal_quality": "Signal quality assessment thresholds (applied to all signal types).",
        }
        target_signal_id = (
            self._active_channel.get(active_cat)
            if active_cat in self._active_channel
            else None
        )
        if target_signal_id is not None:
            self.set_status(
                "Local settings for "
                f"{_display_name(target_signal_id)}. Changes apply only to "
                "this recording and are documented in Tier 1 export "
                "provenance."
            )
        else:
            self.set_status(desc_map.get(active_cat, "Configure processing parameters."))

    def _populate_channel_combo(self, category: str) -> None:
        """Populate the per-channel combo for a category."""
        self._channel_combo.blockSignals(True)
        self._channel_combo.clear()

        signal_ids = self._signals_by_category.get(category, [])
        self._channel_combo.addItem(
            f"All {category.upper()} channels in this recording (default)",
            _ALL_CHANNELS,
        )
        for sig_id in signal_ids:
            label = _display_name(sig_id)
            if sig_id == self._active_signal_id:
                label = f"This signal: {label}"
            if sig_id in self._per_signal_overrides:
                label += " \u2605"  # ★
            self._channel_combo.addItem(label, sig_id)

        # Restore previous selection or default to "All" — keep signals
        # blocked to avoid firing _on_channel_changed with stale widgets.
        prev = self._active_channel.get(category)
        if prev is not None:
            idx = self._channel_combo.findData(prev)
            if idx >= 0:
                self._channel_combo.setCurrentIndex(idx)
            else:
                self._active_channel[category] = None

        self._channel_combo.blockSignals(False)

        # Load channel values into widgets now that the combo is settled
        self._load_channel_state(category, self._active_channel.get(category))
        self._reset_channel_btn.setEnabled(
            self._active_channel.get(category) is not None
        )

    # ── Per-channel override management ───────────────────────────

    def _read_category_values(self, category: str) -> dict[str, Any]:
        return {
            name: _get_widget_value(widget)
            for name, widget in self._category_widgets.get(category, [])
        }

    def _write_category_values(self, category: str, values: dict[str, Any]) -> None:
        for name, widget in self._category_widgets.get(category, []):
            if name in values:
                _set_widget_value(widget, values[name])

    def _save_channel_state(self, category: str) -> None:
        if category not in self._category_widgets:
            return
        signal_id = self._active_channel.get(category)
        if signal_id is None:
            self._defaults_cache[category] = self._read_category_values(category)
            return

        current = self._read_category_values(category)
        defaults = self._defaults_cache.get(category, {})
        diff = {k: v for k, v in current.items() if v != defaults.get(k)}

        dialog_fields = {name for name, _ in self._category_widgets[category]}
        existing = self._per_signal_overrides.get(signal_id, {})
        preserved = {k: v for k, v in existing.items() if k not in dialog_fields}
        merged = {**preserved, **diff}

        if merged:
            self._per_signal_overrides[signal_id] = merged
        else:
            self._per_signal_overrides.pop(signal_id, None)

    def _load_channel_state(self, category: str, signal_id: str | None) -> None:
        self._active_channel[category] = signal_id
        if signal_id is None:
            self._write_category_values(category, self._defaults_cache.get(category, {}))
        else:
            effective = dict(self._defaults_cache.get(category, {}))
            overrides = self._per_signal_overrides.get(signal_id, {})
            dialog_fields = {name for name, _ in self._category_widgets.get(category, [])}
            for k, v in overrides.items():
                if k in dialog_fields:
                    effective[k] = v
            self._write_category_values(category, effective)

        self._update_label_styles(category)
        self._reset_channel_btn.setEnabled(signal_id is not None)

    def _on_channel_changed(self, index: int) -> None:
        active_cat = self._signal_type_combo.currentData()
        if active_cat not in self._category_widgets:
            return

        new_sig_id = self._channel_combo.currentData()
        if new_sig_id == _ALL_CHANNELS:
            new_sig_id = None

        self._save_channel_state(active_cat)
        self._load_channel_state(active_cat, new_sig_id)
        self._update_channel_combo_labels(active_cat)
        self.request_preview()

    def _on_reset_channel(self) -> None:
        active_cat = self._signal_type_combo.currentData()
        if active_cat not in self._category_widgets:
            return
        signal_id = self._active_channel.get(active_cat)
        if signal_id is None:
            return
        self._per_signal_overrides.pop(signal_id, None)
        self._load_channel_state(active_cat, signal_id)
        self._update_channel_combo_labels(active_cat)
        self._on_setting_changed()

    def _update_label_styles(self, category: str) -> None:
        if category not in self._category_forms:
            return
        signal_id = self._active_channel.get(category)
        form = self._category_forms[category]

        if signal_id is None:
            for _, widget in self._category_widgets.get(category, []):
                label = form.labelForField(widget)
                if label is None:
                    container = getattr(widget, "_form_field_container", None)
                    if container is not None:
                        label = form.labelForField(container)
                if label is not None:
                    label.setStyleSheet(_LABEL_NORMAL)
            return

        defaults = self._defaults_cache.get(category, {})
        for field_name, widget in self._category_widgets.get(category, []):
            label = form.labelForField(widget)
            if label is None:
                container = getattr(widget, "_form_field_container", None)
                if container is not None:
                    label = form.labelForField(container)
            if label is None:
                continue
            current_val = _get_widget_value(widget)
            if current_val != defaults.get(field_name):
                label.setStyleSheet(_LABEL_OVERRIDDEN)
            else:
                label.setStyleSheet(_LABEL_DIMMED)

    def _update_channel_combo_labels(self, category: str) -> None:
        for i in range(1, self._channel_combo.count()):
            sig_id = self._channel_combo.itemData(i)
            label = _display_name(sig_id)
            if sig_id == self._active_signal_id:
                label = f"This signal: {label}"
            if sig_id in self._per_signal_overrides:
                label += " \u2605"
            self._channel_combo.setItemText(i, label)

    def _get_effective_category_values(self, category: str) -> dict[str, Any]:
        """Return the category-default values (from cache or widgets)."""
        if self._active_channel.get(category) is not None:
            return self._defaults_cache.get(category, {})
        if category in self._category_widgets:
            return self._read_category_values(category)
        return {}

    # ── Actions ───────────────────────────────────────────────────

    def _on_setting_changed(self, _value=None) -> None:
        """Called when any setting widget changes.

        The visible-slice preview stays debounced and fast. Full Tier 1
        reprocessing waits for the explicit Apply button.
        """
        if self._suppress_auto_apply:
            return
        if not self._apply_btn.isEnabled():
            return
        self._settings_dirty = True
        active_cat = self._signal_type_combo.currentData()
        if active_cat in self._category_widgets:
            self._update_label_styles(active_cat)
        if active_cat in {"ecg", "resp", "ppg"}:
            self._preview_timer.start()
            self.set_status(
                "Preview only in view. Click Apply to reprocess full signal.",
                "#4a9eff",
            )
        else:
            self._preview_timer.stop()
            self.set_status(
                "Settings changed. Click Apply to reprocess full signal.",
                "#4a9eff",
            )
        self._auto_apply_timer.stop()

    def _on_preview(self) -> None:
        """Preview timer fired — run detection on visible slice only."""
        if self._suppress_auto_apply:
            return
        try:
            config = self.get_config()
        except (ValueError, TypeError) as exc:
            # The min/max breath-interval spinbox ranges overlap (both are
            # derived from the breathing presets), so an inverted pair is
            # only caught by the config validators.  Say so instead of
            # leaving a stale preview on screen with no explanation.
            logger.warning("Invalid Tier 1 config: %s", exc)
            self.set_status(f"Invalid settings: {exc}", "#e57373")
            self.clear_preview_chart(f"Preview unavailable: {exc}")
            return
        self.preview_requested.emit(config)

    def schedule_preview(self, delay_ms: int = 300) -> None:
        """Schedule a preview update after *delay_ms* ms (for scroll/zoom events).

        Uses the same debounce timer as setting changes, so rapid scroll
        events are coalesced into a single preview run.
        """
        if self._suppress_auto_apply:
            return
        active_cat = self._signal_type_combo.currentData()
        if active_cat not in {"ecg", "resp", "ppg"}:
            return
        self._preview_timer.start(delay_ms)

    def request_preview(self) -> None:
        """Immediately request a preview without waiting for a setting change.

        Call this after loading a config, switching signal type/channel, or
        when the panel becomes visible for the first time.
        """
        if self._suppress_auto_apply:
            return
        active_cat = self._signal_type_combo.currentData()
        if active_cat not in {"ecg", "resp", "ppg"}:
            return
        # Fire at 0 ms (next event loop tick) rather than the 300 ms debounce
        self._preview_timer.start(0)

    def _on_preview_overlay_changed(self, _value=None) -> None:
        """Refresh the visible-slice preview without applying settings."""
        if self._suppress_auto_apply:
            return
        if not self._apply_btn.isEnabled():
            return
        self._preview_timer.start()
        self.set_status("Preview overlay only in view...", "#4a9eff")

    def _on_auto_apply(self) -> None:
        """Legacy timer hook; full apply is now explicit."""
        if not self._apply_btn.isEnabled():
            return

    def _on_apply(self) -> None:
        self._preview_timer.stop()
        self._auto_apply_timer.stop()
        try:
            config = self.get_config()
        except (ValueError, TypeError) as exc:
            logger.warning("Invalid Tier 1 config: %s", exc)
            self.set_status(f"Invalid settings: {exc}", "#e57373")
            # Apply is the explicit, destructive action — a status-bar line is
            # too easy to miss for a request that will not run at all.
            QMessageBox.warning(
                self,
                "Invalid Tier 1 settings",
                f"Tier 1 processing was not started:\n\n{exc}",
            )
            return

        self._settings_dirty = False
        self.set_status("Applying to full signal\u2026", "#4a9eff")
        self.apply_requested.emit(config)

    def _on_restore_defaults(self) -> None:
        """Restore defaults for the currently selected signal type."""
        active_cat = self._signal_type_combo.currentData()
        if not active_cat:
            return

        # Suppress per-widget debounce while bulk-resetting; the user
        # applies the full-recording reprocess explicitly.
        self._suppress_auto_apply = True
        defaults = Tier1Config()
        restored_scope = active_cat.upper()

        target_signal_id = (
            self._active_channel.get(active_cat)
            if active_cat in self._active_channel
            else None
        )
        if target_signal_id is not None:
            self._per_signal_overrides.pop(target_signal_id, None)
            self._load_channel_state(active_cat, target_signal_id)
            self._update_channel_combo_labels(active_cat)
            restored_scope = _display_name(target_signal_id)
        elif active_cat == "ecg":
            self._ecg_method.setCurrentIndex(
                _ECG_METHODS.index(defaults.ecg.peak_method)
            )
            self._bp_low.setValue(defaults.ecg.bandpass_low_hz)
            self._bp_high.setValue(defaults.ecg.bandpass_high_hz)
            self._powerline_notch.setChecked(defaults.ecg.powerline_notch)
            self._powerline_freq.setCurrentIndex(0)
            self._min_rr.setValue(defaults.ecg.min_rr_ms)
            self._max_rr.setValue(defaults.ecg.max_rr_ms)
            self._ectopic_thresh.setValue(defaults.ecg.ectopic_threshold)
            # Clear per-signal overrides for ECG channels
            for sig_id in self._signals_by_category.get("ecg", []):
                self._per_signal_overrides.pop(sig_id, None)
            self._active_channel["ecg"] = None
            self._defaults_cache["ecg"] = self._read_category_values("ecg")
        elif active_cat == "resp":
            self._write_category_values("resp", dataclasses.asdict(defaults.resp))
            for sig_id in self._signals_by_category.get("resp", []):
                self._per_signal_overrides.pop(sig_id, None)
            self._active_channel["resp"] = None
            self._defaults_cache["resp"] = self._read_category_values("resp")
        elif active_cat == "ppg":
            self._write_category_values("ppg", dataclasses.asdict(defaults.ppg))
            for sig_id in self._signals_by_category.get("ppg", []):
                self._per_signal_overrides.pop(sig_id, None)
            self._active_channel["ppg"] = None
            self._defaults_cache["ppg"] = self._read_category_values("ppg")
        elif active_cat == "accel":
            self._accel_epoch.setValue(defaults.accel.epoch_duration_sec)
            self._accel_hp.setValue(defaults.accel.high_pass_hz)
            self._accel_vm.setChecked(defaults.accel.compute_vector_magnitude)
            self._accel_thresh.setValue(defaults.accel.activity_threshold_g)
            for sig_id in self._signals_by_category.get("accel", []):
                self._per_signal_overrides.pop(sig_id, None)
            self._active_channel["accel"] = None
            self._defaults_cache["accel"] = self._read_category_values("accel")
        elif active_cat == "gyro":
            self._gyro_epoch.setValue(defaults.gyro.epoch_duration_sec)
            self._gyro_hp.setValue(defaults.gyro.high_pass_hz)
            for sig_id in self._signals_by_category.get("gyro", []):
                self._per_signal_overrides.pop(sig_id, None)
            self._active_channel["gyro"] = None
            self._defaults_cache["gyro"] = self._read_category_values("gyro")
        elif active_cat == "signal_quality":
            self._min_snr.setValue(defaults.signal_quality.min_snr_db)
            self._marginal_snr.setValue(defaults.signal_quality.marginal_snr_db)

        # Re-populate channel combo to clear ★ markers
        if active_cat in self._signals_by_category:
            has_channels = len(self._signals_by_category.get(active_cat, [])) > 0
            if has_channels:
                self._populate_channel_combo(active_cat)

        self._suppress_auto_apply = False
        self._settings_dirty = True
        self.set_status(
            f"Defaults restored for {restored_scope}. Click Apply to reprocess full signal.",
            "#4a9eff",
        )
        self._auto_apply_timer.stop()
        if active_cat in {"ecg", "resp", "ppg"}:
            self._preview_timer.start()
