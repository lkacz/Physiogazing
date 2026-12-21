"""
SettingsPanel — per-signal detection parameter editor.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_services.detection import FALLBACK_SETTINGS


class SettingsPanel(QWidget):
    """Editable detection settings for the active signal."""

    settings_changed = Signal(dict)

    _METHODS = ["mad", "zscore", "boxplot", "hampel", "nk2_sd", "nk2_rr_fix"]
    _PREFILTERS = ["none", "butterworth", "powerline"]
    _WINDOW_UNITS = [
        ("samples", "samples"),
        ("time", "time"),
    ]
    _INTERPOLATION = ["none", "linear", "pchip", "cubic", "monotone_cubic", "quadratic"]
    _WINDOW_UNIT_LABELS = {
        "samples": (" samples", "Window size (3\u20139999 samples):"),
        "time": (" s", "Window size (3\u20139999 s):"),
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._suppress_signals = False
        self._build_ui()
        self._connect_signals()
        self._load_defaults()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(6)

        group = QGroupBox("Detection Settings")
        form = QFormLayout(group)
        form.setContentsMargins(8, 16, 8, 8)
        form.setSpacing(6)

        # Method
        self._cmb_method = QComboBox()
        self._cmb_method.addItems(self._METHODS)
        form.addRow("Method:", self._cmb_method)

        # Window size
        self._lbl_window = QLabel()
        self._spn_window = QSpinBox()
        self._spn_window.setRange(3, 9999)
        self._spn_window.setSingleStep(2)
        form.addRow(self._lbl_window, self._spn_window)

        # Threshold
        self._spn_threshold = QDoubleSpinBox()
        self._spn_threshold.setRange(0.1, 100.0)
        self._spn_threshold.setDecimals(2)
        self._spn_threshold.setSingleStep(0.1)
        form.addRow("Threshold (0.1\u2013100):", self._spn_threshold)

        # Detrend
        self._chk_detrend = QCheckBox("Use detrending")
        form.addRow("", self._chk_detrend)

        self._spn_detrend_window = QSpinBox()
        self._spn_detrend_window.setRange(3, 9999)
        self._spn_detrend_window.setSingleStep(2)
        self._spn_detrend_window.setEnabled(False)
        form.addRow("Trend window:", self._spn_detrend_window)

        # Pre-filter
        self._cmb_prefilter = QComboBox()
        self._cmb_prefilter.addItems(self._PREFILTERS)
        form.addRow("Pre-filter:", self._cmb_prefilter)

        # Window unit
        self._cmb_window_unit = QComboBox()
        for value, label in self._WINDOW_UNITS:
            self._cmb_window_unit.addItem(label, value)
        form.addRow("Window unit:", self._cmb_window_unit)

        # Interpolation
        self._cmb_interpolation = QComboBox()
        self._cmb_interpolation.addItems(self._INTERPOLATION)
        form.addRow("Interpolation:", self._cmb_interpolation)

        # Max gap sec
        self._spn_max_gap_sec = QDoubleSpinBox()
        self._spn_max_gap_sec.setRange(0.0, 60.0)
        self._spn_max_gap_sec.setDecimals(2)
        self._spn_max_gap_sec.setSingleStep(0.5)
        self._spn_max_gap_sec.setValue(2.0)
        self._spn_max_gap_sec.setSuffix(" s")
        form.addRow("Max gap (0\u201360):", self._spn_max_gap_sec)

        # Max gap beats
        self._spn_max_gap_beats = QSpinBox()
        self._spn_max_gap_beats.setRange(0, 100)
        self._spn_max_gap_beats.setValue(3)
        self._spn_max_gap_beats.setSuffix(" beats")
        form.addRow("Max gap (0\u2013100):", self._spn_max_gap_beats)

        outer.addWidget(group)

        # Reset to defaults + Apply to all
        btn_row = QHBoxLayout()
        self._btn_reset_defaults = QPushButton("Reset to Defaults")
        btn_row.addWidget(self._btn_reset_defaults)
        btn_row.addStretch()
        self._btn_apply_all = QPushButton("Apply to All Signals")
        self._btn_apply_all.setProperty("accent", True)
        btn_row.addWidget(self._btn_apply_all)
        outer.addLayout(btn_row)

        outer.addStretch()

        self._refresh_window_unit_ui()
        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        apply_tooltip(
            self._cmb_method,
            "Pick the rule the app uses to decide which values look abnormal.",
            "Detection runs on the NATIVE time axis of this signal (no shared resampled grid).\n"
            "\u2022 mad  \u2014 rolling median \u00b1 k\u00d71.4826\u00d7MAD. Robust to outliers; default.\n"
            "\u2022 hampel \u2014 same test as MAD, window forced odd (classic sliding Hampel filter).\n"
            "\u2022 zscore \u2014 |x \u2212 rolling_mean| / rolling_std > k. Sensitive to outliers inside the window (they inflate std).\n"
            "\u2022 boxplot \u2014 x < Q1 \u2212 k\u00b7IQR or x > Q3 + k\u00b7IQR; a descriptive local fence rule.\n"
            "\u2022 nk2_sd \u2014 NeuroKit2 nk.find_outliers with robust standardization and fixed cutoff 3. Your window/threshold are IGNORED.\n"
            "\u2022 nk2_rr_fix \u2014 one non-iterative Kubios-style classification pass per contiguous physiologic IBI run. It returns interval flags; your window/threshold are IGNORED.\n"
            "For MAD, Hampel, Z-score, and Boxplot, optional detrending subtracts a rolling-median trend before detection. It can reduce drift-related flags but changes the detection target. NeuroKit2 methods use raw values and ignore detrending.\n"
            "Edge case: when every value inside the local window is identical, scaled_MAD and rolling_std collapse to 0. "
            "MAD/Hampel/Z-score use a signal-scale floor in zero-variability windows so tiny quantization steps in same-level runs are not treated as amplitude outliers. "
            "Interpolation is a downstream pipeline choice. nk2_sd and nk2_rr_fix use raw values and fixed internal logic; pre-filter, window, threshold, window_unit, and detrending do not alter those two detectors.",
        )
        apply_tooltip(
            self._spn_window,
            "Set how much neighboring data each local detector should look at.",
            "The number here is combined with the Window Unit (samples / time) \u2014 "
            "time windows are converted to samples using the signal's own time axis "
            "(time \u2192 round(window_sec / median_dt)). "
            "For MAD and Hampel the window is forced odd and at least 3. Local detectors require enough finite neighbours; underpowered edge/gap windows produce no detector decision and no envelope band. "
            "Larger windows = more stable local statistics but slower to react to short-lived events; "
            "smaller windows track rapid changes but can be noisy and are more likely to hit the zero-variance edge case. "
            "Ignored by nk2_sd and nk2_rr_fix.",
        )
        apply_tooltip(
            self._spn_threshold,
            "Set how strict the detector is. Lower = flag more points.",
            "Exactly what this number means depends on the selected Method:\n"
            "\u2022 mad / hampel  \u2014 multiplier k in  |r \u2212 median(r)| > k \u00d7 1.4826 \u00d7 MAD(r) where r is the (optionally detrended) signal. "
            "The 1.4826 constant scales MAD to an SD-equivalent for a Gaussian (Hampel 1974). "
            "k = 3 flags \u2248 0.3% of Gaussian data; k = 2.5 is slightly stricter; k = 5 very permissive.\n"
            "\u2022 zscore  \u2014 number of rolling standard deviations.\n"
            "\u2022 boxplot \u2014 IQR multiplier (Tukey fence). 1.5 = classic, 3.0 = only far outliers.\n"
            "Higher signal variability raises the local MAD/IQR/std, so the SAME threshold value becomes proportionally more lenient on noisy segments and stricter on quiet ones. "
            "Ignored by nk2_sd and nk2_rr_fix.",
        )
        apply_tooltip(
            self._chk_detrend,
            "Subtract a rolling-median trend before running the selected detection method.",
            "When enabled, the app first estimates a slow trend m\u0302(t) using a rolling median with the "
            "Trend window size below.  Detection then runs on residuals r(t) = x(t) \u2212 m\u0302(t) instead "
            "of the raw values.\n\n"
            "Effect on detection: a genuine gradual rise or fall in the signal shifts m\u0302(t) along with "
            "it, so normal high- or low-trend values appear as near-zero residuals and are NOT flagged.  "
            "Only sudden deviations RELATIVE to the local trend are caught.\n\n"
            "Effect on the plot: the trend line m\u0302(t) is drawn on the graph and the detection envelope "
            "(subtle grey band) follows the trend shape instead of sitting flat.  The raw signal "
            "values are never changed \u2014 detrending only affects the outlier boundaries.\n\n"
            "Recommended: use a Trend window wider than the Detection window so the trend tracks slow "
            "physiology (e.g. breathing-linked HR fluctuation) without removing beat-to-beat variability.",
        )
        apply_tooltip(
            self._spn_detrend_window,
            "Window size for rolling-median trend estimation.",
            "Sets how smoothly the trend m\u0302(t) follows the signal.  Larger = smoother trend that only "
            "captures very slow drift; smaller = tighter tracking that also absorbs faster phasic changes.\n\n"
            "Uses the same Window Unit (samples / time) as the detection window above.  "
            "A common starting point: set the Trend window 3\u20135\u00d7 larger than the Detection window so "
            "the trend captures slow drift without competing with the local detection statistics.",
        )
        apply_tooltip(
            self._cmb_prefilter,
            "Choose an optional pre-filter to smooth or denoise the signal before detection.",
            "Applied only to the copy passed into the detector; it does not change your stored raw signal.\n"
            "\u2022 none  \u2014 pass-through.\n"
            "\u2022 butterworth \u2014 4th-order zero-phase low-pass at 10 Hz (cutoff auto-capped to 0.95 \u00d7 Nyquist if fs is low). Requires a valid time axis; NaN gaps are temporarily linearly filled for filtfilt stability, then restored.\n"
            "\u2022 powerline \u2014 iterates over 50 Hz and 60 Hz, applying an scipy iirnotch (Q = 30, zero-phase filtfilt) for EACH frequency that is strictly below Nyquist. If Nyquist falls between 50 and 60 Hz only the 50 Hz notch is applied; if it is below 50 Hz neither is applied. Removes mains hum; does NOT tackle slow drift.\n"
            "If your signal has fewer than 4 finite samples, or the time axis is unusable, the pre-filter refuses to run rather than fabricate values.",
        )
        apply_tooltip(
            self._cmb_window_unit,
            "Choose whether the window size above is counted in samples or seconds.",
            "Both modes ultimately return  max(3, int(...))  so the minimum effective window is 3, never less.\n"
            "\u2022 samples \u2014 literal index count (window passed straight through as max(3, int(window))). On beat-indexed signals such as IBI each sample is one beat row.\n"
            "\u2022 time    \u2014 seconds; converted via  max(3, int(round(window_sec / median_dt)))  using this signal's own time axis. If the time axis has no positive finite diffs, the conversion raises an explicit error rather than silently resampling.",
        )
        apply_tooltip(
            self._cmb_interpolation,
            "Pick how the app should estimate values across short gaps left by flagged outliers.",
            "Runs AFTER outlier detection in the detection worker, over the samples that the detector set to NaN. "
            "The chosen method only fills gaps that also satisfy BOTH Max-gap limits below AND do not cross a run-break (large time discontinuity).\n"
            "\u2022 none           \u2014 leave flagged samples as NaN (recommended when you prefer transparent missingness).\n"
            "\u2022 linear         \u2014 straight line between the two valid neighbours.\n"
            "\u2022 pchip          \u2014 Fritsch\u2013Carlson shape-preserving cubic (SciPy PchipInterpolator); avoids overshoot between data points.\n"
            "\u2022 cubic          \u2014 natural cubic spline (SciPy CubicSpline); smooth but can overshoot.\n"
            "\u2022 monotone_cubic \u2014 ALIAS for pchip (same function under the hood). Kept as a separate label for callers that prefer the descriptive name.\n"
            "\u2022 quadratic      \u2014 quadratic spline; between linear and cubic in smoothness.\n"
            "Interpolated samples are marked in the interpolation_eligible_mask and their outlier flags are cleared so downstream QC sees them as valid.",
        )
        apply_tooltip(
            self._spn_max_gap_sec,
            "Refuse to fill any gap longer than this many seconds of the signal's time axis.",
            "Measured from the last finite neighbour BEFORE the gap to the first finite neighbour AFTER the gap (boundary gaps use the gap's own timestamps). "
            "Gaps that exceed this limit are left as NaN even if an interpolation method is selected. "
            "Default 2.0 s is a compromise for beat-to-beat physiology; set lower (e.g. 0.5) to be stricter, higher for sparse signals. "
            "Set to 0 to disallow all time-based interpolation.",
        )
        apply_tooltip(
            self._spn_max_gap_beats,
            "Refuse to fill any run of more than this many consecutive flagged samples.",
            "Measured in SAMPLE count of the contiguous NaN run, regardless of sampling rate. "
            "Combines with Max gap (seconds) using AND: a run is only interpolated when it passes BOTH limits and does not cross a run-break. "
            "Default 3 keeps fills to short isolated dropouts; set higher for longer allowed fills, 0 to disable beat-based interpolation entirely.",
        )
        apply_tooltip(
            self._btn_reset_defaults,
            "Reset every field above to the app's FALLBACK defaults.",
            "Fallbacks are: method=mad, window=100 s, threshold=3.0, filter=none, window_unit=time, "
            "interpolation=none, max_gap_sec=2.0 s, max_gap_beats=3. "
            "These are Physiogazing-specific defaults, NOT Task Force 1996 recommendations \u2014 review them against your study design before trusting them for science.",
        )
        apply_tooltip(
            self._btn_apply_all,
            "Apply the current settings on this panel to every selected signal in the session.",
            "Overwrites each signal's per-signal detection/interpolation override. "
            "Mixed modalities can require different rules because their sampling and signal semantics differ \u2014 "
            "use Apply-to-All only when you deliberately want one rule to govern every signal.",
        )

    # ── signal wiring ───────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._cmb_method.currentIndexChanged.connect(self._on_method_changed)
        self._spn_window.valueChanged.connect(self._on_value_changed)
        self._spn_threshold.valueChanged.connect(self._on_value_changed)
        self._chk_detrend.toggled.connect(self._on_detrend_toggled)
        self._spn_detrend_window.valueChanged.connect(self._on_value_changed)
        self._cmb_prefilter.currentIndexChanged.connect(self._on_value_changed)
        self._cmb_window_unit.currentIndexChanged.connect(self._on_window_unit_changed)
        self._cmb_interpolation.currentIndexChanged.connect(self._on_value_changed)
        self._spn_max_gap_sec.valueChanged.connect(self._on_value_changed)
        self._spn_max_gap_beats.valueChanged.connect(self._on_value_changed)
        self._btn_reset_defaults.clicked.connect(self._reset_to_defaults)

    def _refresh_window_unit_ui(self) -> None:
        unit = self._current_window_unit()
        suffix, label = self._WINDOW_UNIT_LABELS.get(
            unit,
            ("", "Window size (3\u20139999):"),
        )
        self._spn_window.setSuffix(suffix)
        self._lbl_window.setText(label)

    def _current_window_unit(self) -> str:
        data = self._cmb_window_unit.currentData()
        if data is not None:
            return str(data)
        return str(self._cmb_window_unit.currentText() or "")

    def _set_window_unit(self, unit: Any) -> None:
        value = str(unit or "time")
        for idx in range(self._cmb_window_unit.count()):
            if str(self._cmb_window_unit.itemData(idx)) == value:
                self._cmb_window_unit.setCurrentIndex(idx)
                return
        idx = self._cmb_window_unit.findText(value)
        if idx >= 0:
            self._cmb_window_unit.setCurrentIndex(idx)

    def _on_detrend_toggled(self, checked: bool) -> None:
        self._spn_detrend_window.setEnabled(
            checked and not self._method_uses_internal_parameters()
        )
        self._on_value_changed()

    def _on_window_unit_changed(self, _=None) -> None:
        self._refresh_window_unit_ui()
        self._on_value_changed()

    def _method_uses_internal_parameters(self) -> bool:
        return self._cmb_method.currentText() in {"nk2_sd", "nk2_rr_fix"}

    def _refresh_method_parameter_ui(self) -> None:
        internal = self._method_uses_internal_parameters()
        self._spn_window.setEnabled(not internal)
        self._spn_threshold.setEnabled(not internal)
        self._cmb_window_unit.setEnabled(not internal)
        self._chk_detrend.setEnabled(not internal)
        self._spn_detrend_window.setEnabled(
            (not internal) and self._chk_detrend.isChecked()
        )

    def _on_method_changed(self, _=None) -> None:
        self._refresh_method_parameter_ui()
        self._on_value_changed()

    def _on_value_changed(self, _=None) -> None:
        if not self._suppress_signals:
            self.settings_changed.emit(self.get_settings())

    # ── helpers ─────────────────────────────────────────────────────

    def _load_defaults(self) -> None:
        self.set_settings(dict(FALLBACK_SETTINGS))

    def _reset_to_defaults(self) -> None:
        """Reset all settings to defaults and notify subscribers."""
        self._load_defaults()
        self.settings_changed.emit(self.get_settings())

    # ── public API ──────────────────────────────────────────────────

    def get_settings(self) -> Dict[str, Any]:
        """Return current widget values as a settings dict."""
        return {
            "method": self._cmb_method.currentText(),
            "window": self._spn_window.value(),
            "threshold": self._spn_threshold.value(),
            "use_detrend": self._chk_detrend.isChecked(),
            "detrend_window": self._spn_detrend_window.value(),
            "filter": self._cmb_prefilter.currentText(),
            "window_unit": self._current_window_unit(),
            "interpolation": self._cmb_interpolation.currentText(),
            "max_gap_sec": self._spn_max_gap_sec.value(),
            "max_gap_beats": self._spn_max_gap_beats.value(),
        }

    def set_settings(self, settings: Dict[str, Any]) -> None:
        """Populate widgets from a settings dict without emitting."""
        self._suppress_signals = True
        try:
            method = settings.get("method", "mad")
            idx = self._cmb_method.findText(method)
            if idx >= 0:
                self._cmb_method.setCurrentIndex(idx)

            self._spn_window.setValue(int(settings.get("window", 100)))
            self._spn_threshold.setValue(float(settings.get("threshold", 3.0)))

            detrend = bool(settings.get("use_detrend", False))
            self._chk_detrend.setChecked(detrend)
            self._spn_detrend_window.setValue(int(settings.get("detrend_window", 100)))
            self._spn_detrend_window.setEnabled(detrend)

            pf = settings.get("filter", settings.get("prefilter", "none"))
            idx = self._cmb_prefilter.findText(pf)
            if idx >= 0:
                self._cmb_prefilter.setCurrentIndex(idx)

            wu = settings.get("window_unit", "time")
            self._set_window_unit(wu)
            self._refresh_window_unit_ui()

            interp = settings.get("interpolation", "none")
            idx = self._cmb_interpolation.findText(interp)
            if idx >= 0:
                self._cmb_interpolation.setCurrentIndex(idx)

            self._spn_max_gap_sec.setValue(float(settings.get("max_gap_sec", 2.0)))
            self._spn_max_gap_beats.setValue(int(settings.get("max_gap_beats", 3)))
            self._refresh_method_parameter_ui()
        finally:
            self._suppress_signals = False

    @property
    def apply_all_button(self) -> QPushButton:
        """Expose the Apply-to-All button for external connection."""
        return self._btn_apply_all
