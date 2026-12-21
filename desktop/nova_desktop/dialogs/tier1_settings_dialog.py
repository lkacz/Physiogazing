"""
Tier1SettingsDialog — modal dialog for raw signal processing configuration.

Exposes ECG peak detection, accelerometry, respiratory, PPG, and signal
quality parameters.  When the recording has multiple channels of the same
type (e.g. two ECG leads), a per-channel selector lets the user apply
different parameters to each channel.
"""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nova_research.tier1_config import (
    AccelProcessingConfig,
    ECGProcessingConfig,
    GyroProcessingConfig,
    RespiratoryProcessingConfig,
    PPGProcessingConfig,
    SignalQualityConfig,
    Tier1Config,
    RESP_BREATHING_PRESETS,
    RESP_BREATHING_PRESET_BANDPASS,
    is_experimental,
    recommended_tier1_config,
    tier1_framework_summary,
)


_ECG_METHODS = [
    "neurokit",
    "pantompkins1985",
    "hamilton2002",
    "engzeemod2012",
    "elgendi2010",
    "kalidas2017",
]

_ECG_METHOD_LABELS = {
    "neurokit":        "NeuroKit composite (software default)",
    "pantompkins1985": "Pan-Tompkins 1985 (alternative)",
    "hamilton2002":    "Hamilton 2002 (alternative)",
    "engzeemod2012":   "Engzee modified 2012 (alternative)",
    "elgendi2010":     "Elgendi 2010 (alternative)",
    "kalidas2017":     "Kalidas wavelet 2017 (alternative)",
}

_RESP_CLEANING_LABELS = {
    "neurokit2_khodadad2018": "NeuroKit2 Khodadad 2018 (software default)",
    "scipy_legacy":           "scipy legacy (alternative)",
}

_PPG_CLEANING_LABELS = {
    "neurokit2_elgendi": "NeuroKit2 Elgendi 2013 (software default)",
    "scipy_legacy":      "scipy legacy (alternative)",
}

#: Combo entry selected when the respiratory widgets match no shipped preset.
#: Without it the combo would keep advertising a preset the effective config
#: does not implement (e.g. the factory defaults, which match no preset).
_RESP_CUSTOM_PRESET = "__custom__"

_RESP_PRESET_LABELS = [
    ("Normal (4–30 br/min)",    "normal"),
    ("Exercise (10–60 br/min)", "exercise"),
    ("Sleep / Slow (2–20 br/min)", "sleep"),
    ("Infant (20–85 br/min)",   "infant"),
    ("Custom (no preset)",      _RESP_CUSTOM_PRESET),
]

# Respiratory spinbox ranges must be a superset of every shipped preset:
# QDoubleSpinBox.setValue() clamps to the widget range silently, so a preset
# value outside it would make processing diverge from the preset label the
# user sees selected.  Deriving the bounds from the preset tables means a
# future preset cannot reintroduce the clamp.
_RESP_MIN_INTERVAL_RANGE = (
    min(0.5, *(bounds[0] for bounds in RESP_BREATHING_PRESETS.values())),
    max(5.0, *(bounds[0] for bounds in RESP_BREATHING_PRESETS.values())),
)
_RESP_MAX_INTERVAL_RANGE = (
    min(1.0, *(bounds[1] for bounds in RESP_BREATHING_PRESETS.values())),
    max(30.0, *(bounds[1] for bounds in RESP_BREATHING_PRESETS.values())),
)
_RESP_BP_LOW_RANGE = (
    min(0.01, *(band[0] for band in RESP_BREATHING_PRESET_BANDPASS.values())),
    max(0.5, *(band[0] for band in RESP_BREATHING_PRESET_BANDPASS.values())),
)
_RESP_BP_HIGH_RANGE = (
    min(0.5, *(band[1] for band in RESP_BREATHING_PRESET_BANDPASS.values())),
    max(5.0, *(band[1] for band in RESP_BREATHING_PRESET_BANDPASS.values())),
)

_LABEL_DIMMED = "color: #888;"
_LABEL_OVERRIDDEN = "font-weight: bold;"
_LABEL_NORMAL = ""

_ALL_CHANNELS = "__all__"


def _display_name(signal_id: str) -> str:
    """Extract human-readable channel name from signal ID."""
    return signal_id.rsplit(":", 1)[-1] if ":" in signal_id else signal_id


def _get_widget_value(widget: QWidget) -> Any:
    """Read the current value from a form widget."""
    if isinstance(widget, (QDoubleSpinBox, QSpinBox)):
        return widget.value()
    if isinstance(widget, QCheckBox):
        return widget.isChecked()
    if isinstance(widget, QComboBox):
        return widget.currentData()
    raise TypeError(f"Unsupported widget type: {type(widget).__name__}")


def _with_method_labels(config: Tier1Config, channels: dict[str, list[str]]) -> Tier1Config:
    """Derive the mode from the selected methods, including per-channel choices."""
    config.frameworks = tier1_framework_summary(config)
    alternative = is_experimental(config)
    for category in ("resp", "ppg", "ecg"):
        resolve = getattr(config, f"resolve_{category}_config")
        for signal_id in channels.get(category, []):
            if signal_id in config.per_signal_overrides:
                local = dataclasses.replace(config, **{category: resolve(signal_id)})
                local.frameworks = tier1_framework_summary(local)
                alternative |= is_experimental(local, category)
    config.analysis_mode = "experimental" if alternative else "recommended"
    return config


def _bind_method_controls(editor):
    """Keep both editors aligned with the selected primary processing path."""
    ecg = dict(editor._category_widgets["ecg"])
    # Keep the legacy high-cut in the saved config for round trips. It
    # does not control any detector in the current ECG processing paths.
    ecg["bandpass_high_hz"].setEnabled(False)
    editor._category_forms["ecg"].setRowVisible(ecg["bandpass_high_hz"], False)
    ecg["bandpass_low_hz"].setToolTip(
        "Sets the initial edge guard to one period at this frequency, capped at a quarter "
        "of the recording. Raw ECG gap recovery may restore peaks at either edge."
    )
    resp = dict(editor._category_widgets["resp"])
    ppg = dict(editor._category_widgets["ppg"])
    notes = {}
    for category in ("ecg", "resp", "ppg"):
        note = QLabel()
        note.setWordWrap(True)
        editor._category_forms[category].insertRow(0, note)
        notes[category] = note

    def update():
        neurokit = ecg["peak_method"].currentData() == "neurokit"
        ecg["powerline_notch"].setEnabled(neurokit)
        ecg["powerline_freq_hz"].setEnabled(neurokit and ecg["powerline_notch"].isChecked())
        cleaning = (
            "NeuroKit uses a fixed 0.5 Hz high-pass filter and optional mains filtering."
            if neurokit else "This method receives the waveform without Physiogazing prefiltering."
        )
        notes["ecg"].setText(
            f"{cleaning} Initial edge guard up to {1 / ecg['bandpass_low_hz'].value():.3g} s at each end. "
            "Raw ECG gap recovery can restore edge peaks."
        )
        legacy = ppg["cleaning_method"].currentData() == "scipy_legacy"
        for field in ("bandpass_low_hz", "bandpass_high_hz", "peak_prominence_fraction"):
            ppg[field].setEnabled(legacy)
        notes["ppg"].setText(
            "SciPy uses the selected filter and prominence."
            if legacy else
            "NeuroKit2 uses its own filter and pulse detector. "
            "Select SciPy to use the saved bandpass and prominence settings."
        )
        # The compact dialog omits advanced controls. Its summary and
        # enablement must still include those values for the active channel.
        base = getattr(editor, "_preserved_resp", None) or editor._config.resp
        values = dataclasses.asdict(base)
        override = editor._per_signal_overrides.get(editor._active_channel["resp"], {})
        values.update({k: v for k, v in override.items() if k in values})
        values.update(editor._read_category_values("resp"))
        belt = values["respbelt_enabled"]
        scipy = not belt and values["cleaning_method"] == "scipy_legacy"
        depth = belt and values.get("use_separate_depth_signal", False)
        hampel = (belt or scipy) and values["hampel_enabled"]
        depth_hampel = depth and values.get("depth_hampel_enabled", False)
        sigh = belt and values.get("sigh_detection_enabled", False)
        slope = False
        if belt:
            from nova_services.tier1_pipeline import _make_respbelt_config

            try:
                # Show what the selected preset actually resolves to, including
                # advanced parameters retained by the compact settings dialog.
                config = dataclasses.replace(base, **values)
                actual = _make_respbelt_config(config)
            except ValueError as exc:
                message = str(exc)
            else:
                slope = actual.detection_method == "slope_onsets"
                detector = "slope onsets" if slope else (
                    f"peaks and troughs (prominence fraction {actual.peak_prominence_fraction:g})"
                )
                message = (
                    f"RespBelt uses {actual.filter_low_hz:g}–{actual.filter_high_hz:g} Hz "
                    f"and {detector}, with {actual.amplitude_method} amplitude. "
                    "The mode preset supplies unchanged defaults. "
                    "The basic method is saved for fallback."
                )
        elif scipy:
            message = "SciPy uses the selected bandpass and peak settings."
        else:
            message = (
                "NeuroKit2 uses fixed cleaning and peak detection. "
                "The saved filter, prominence and Hampel settings apply only to SciPy fallback."
            )
        notes["resp"].setText(message)
        enabled = {
            "cleaning_method": not belt,
            "use_iqr_prominence": scipy,
            "peak_prominence_fraction": scipy or (belt and not slope),
            "hampel_window_sec": hampel or depth_hampel,
            "hampel_threshold": hampel or depth_hampel,
            "phase_angle_method": False,  # Desktop processes individual belts.
            "sigh_separate_context_baselines": False,  # No context labels supplied.
        }
        for key in ("bandpass_low_hz", "bandpass_high_hz", "bandpass_order", "hampel_enabled"):
            enabled[key] = belt or scipy
        for key in ("belt_kind", "analysis_mode", "respbelt_window_sec", "respbelt_step_sec",
                    "compute_rvt", "detection_method", "amplitude_method",
                    "sigh_detection_enabled", "use_separate_depth_signal"):
            enabled[key] = belt
        for key in ("depth_filter_low_hz", "depth_filter_high_hz", "depth_hampel_enabled"):
            enabled[key] = depth
        for key in ("sigh_multiplier", "sigh_baseline_breaths", "sigh_baseline_mode", "sigh_min_quality"):
            enabled[key] = sigh
        for key, active in enabled.items():
            if key in resp:
                resp[key].setEnabled(active)
        for key, widget in getattr(editor, "_resp_preview_widgets", {}).items():
            if key == "analysis_windows":
                widget.setEnabled(belt)
            elif key == "spike_threshold":
                widget.setEnabled(hampel)

    for widget in (*resp.values(), ppg["cleaning_method"], ecg["peak_method"],
                   ecg["powerline_notch"], ecg["bandpass_low_hz"]):
        if isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(update)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(update)
        else:
            widget.valueChanged.connect(update)
    update()
    return update


def _set_preset_value(
    spin: QDoubleSpinBox,
    value: float,
    *,
    field: str,
    preset_key: str,
) -> None:
    """Write a preset value into a spinbox, raising if Qt clamps it.

    ``QDoubleSpinBox.setValue()`` clamps to the widget range without emitting
    anything, so a clamped preset value would silently make the effective
    config diverge from the preset the user sees selected.
    """
    spin.setValue(value)
    if abs(spin.value() - value) > 1e-6:
        raise ValueError(
            f"Breathing preset {preset_key!r} value {value} for {field} is "
            f"outside the widget range "
            f"[{spin.minimum()}, {spin.maximum()}] at {spin.decimals()} "
            f"decimals — the widget holds {spin.value()}."
        )


def _set_widget_value(widget: QWidget, value: Any) -> None:
    """Keep saved numerical settings intact across both editors."""
    if isinstance(widget, (QDoubleSpinBox, QSpinBox)):
        if isinstance(widget, QDoubleSpinBox) and round(value, widget.decimals()) != value:
            widget.setDecimals(max(widget.decimals(), -Decimal(str(value)).as_tuple().exponent))
        if value < widget.minimum():
            widget.setMinimum(value)
        if value > widget.maximum():
            widget.setMaximum(value)
        widget.setValue(value)
    elif isinstance(widget, QCheckBox):
        widget.setChecked(value)
    elif isinstance(widget, QComboBox):
        idx = widget.findData(value)
        if idx >= 0:
            widget.setCurrentIndex(idx)
        else:
            import logging
            logging.getLogger(__name__).warning(
                "QComboBox has no item with data %r — widget unchanged.",
                value,
            )
    else:
        raise TypeError(f"Unsupported widget type: {type(widget).__name__}")


class Tier1SettingsDialog(QDialog):
    """Modal dialog for editing Tier 1 processing parameters."""

    def __init__(
        self,
        config: Tier1Config,
        *,
        available_raw_signals: dict[str, str] | None = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tier 1 Signal Processing Settings")
        self.setMinimumSize(460, 340)
        self.resize(760, min(680, self.screen().availableGeometry().height() - 96))

        # Preserve sub-configs (or fields within them) not exposed in
        # the dialog so get_config() returns them unchanged.
        self._preserved_ecg = config.ecg
        self._preserved_resp = config.resp
        self._preserved_ppg = config.ppg
        self._preserved_gyro = config.gyro
        self._preserved_generic_raw = config.generic_raw
        self._preserved_chunked = config.chunked
        self._preserved_signal_quality = config.signal_quality
        # Preserve framework IDs for categories outside this editor.
        self._preserved_frameworks = dict(config.frameworks)

        # Per-signal override state (deep copy)
        self._per_signal_overrides: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in config.per_signal_overrides.items()
        }

        # Guards the preset combo against re-selecting itself while a preset
        # is being written into the respiratory widgets.
        self._applying_resp_preset = False

        # Group available signals by category
        self._signals_by_category: dict[str, list[str]] = {
            "ecg": [], "resp": [], "ppg": [],
        }
        for sig_id, cat in (available_raw_signals or {}).items():
            if cat in self._signals_by_category:
                self._signals_by_category[cat].append(sig_id)

        # Active channel per category (None = "All channels" / default view)
        self._active_channel: dict[str, str | None] = {
            "ecg": None, "resp": None, "ppg": None,
        }

        # Populated by _build_ui
        self._category_widgets: dict[str, list[tuple[str, QWidget]]] = {}
        self._category_forms: dict[str, QFormLayout] = {}
        self._channel_combos: dict[str, QComboBox | None] = {}
        self._reset_buttons: dict[str, QPushButton | None] = {}

        self._build_ui(config)
        for category in self._category_widgets:
            self._write_category_values(category, dataclasses.asdict(getattr(config, category)))
        self._sync_resp_preset_combo()
        self._connect_signals()
        self._refresh_method_controls = _bind_method_controls(self)

        # Cache initial category defaults from widgets
        self._defaults_cache: dict[str, dict[str, Any]] = {
            "ecg": self._read_category_values("ecg"),
            "resp": self._read_category_values("resp"),
            "ppg": self._read_category_values("ppg"),
        }

    # ── UI construction ────────────────────────────────────────────

    def _build_ui(self, config: Tier1Config) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        scroll.setWidget(content)
        outer.addWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(10)

        heading = QLabel(
            "Choose a method for each signal type. Settings below can also be saved per channel. "
            "Document alternative methods and check their suitability for your recordings."
        )
        heading.setWordWrap(True)
        heading.setStyleSheet("font-size: 11px; color: #999;")
        layout.addWidget(heading)

        # ── ECG group ─────────────────────────────────────────────
        ecg_group = QGroupBox("ECG Peak Detection")
        ecg_form = QFormLayout(ecg_group)
        ecg_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._category_forms["ecg"] = ecg_form

        self._ecg_method = QComboBox()
        for method in _ECG_METHODS:
            self._ecg_method.addItem(_ECG_METHOD_LABELS.get(method, method), method)
        self._ecg_method.setCurrentIndex(
            _ECG_METHODS.index(config.ecg.peak_method)
            if config.ecg.peak_method in _ECG_METHODS else 0
        )
        ecg_form.addRow("Peak method:", self._ecg_method)

        self._bp_low = QDoubleSpinBox()
        self._bp_low.setRange(0.1, 5.0)
        self._bp_low.setSingleStep(0.1)
        self._bp_low.setDecimals(1)
        self._bp_low.setSuffix(" Hz")
        self._bp_low.setValue(config.ecg.bandpass_low_hz)
        ecg_form.addRow("Edge guard frequency:", self._bp_low)

        self._bp_high = QDoubleSpinBox()
        self._bp_high.setRange(10.0, 100.0)
        self._bp_high.setSingleStep(5.0)
        self._bp_high.setDecimals(1)
        self._bp_high.setSuffix(" Hz")
        self._bp_high.setValue(config.ecg.bandpass_high_hz)
        ecg_form.addRow("Bandpass high:", self._bp_high)

        self._powerline_notch = QCheckBox("Filter mains interference")
        self._powerline_notch.setChecked(config.ecg.powerline_notch)
        ecg_form.addRow("Powerline:", self._powerline_notch)

        self._powerline_freq = QComboBox()
        self._powerline_freq.addItem("50 Hz", 50.0)
        self._powerline_freq.addItem("60 Hz", 60.0)
        self._powerline_freq.setCurrentIndex(
            0 if config.ecg.powerline_freq_hz == 50.0 else 1
        )
        ecg_form.addRow("Powerline freq:", self._powerline_freq)

        self._min_rr = QDoubleSpinBox()
        self._min_rr.setRange(100, 1000)
        self._min_rr.setSingleStep(50)
        self._min_rr.setDecimals(0)
        self._min_rr.setSuffix(" ms")
        self._min_rr.setValue(config.ecg.min_rr_ms)
        ecg_form.addRow("Min RR interval:", self._min_rr)

        self._max_rr = QDoubleSpinBox()
        self._max_rr.setRange(500, 5000)
        self._max_rr.setSingleStep(100)
        self._max_rr.setDecimals(0)
        self._max_rr.setSuffix(" ms")
        self._max_rr.setValue(config.ecg.max_rr_ms)
        ecg_form.addRow("Max RR interval:", self._max_rr)

        self._ectopic_thresh = QDoubleSpinBox()
        self._ectopic_thresh.setRange(0.01, 1.0)
        self._ectopic_thresh.setSingleStep(0.05)
        self._ectopic_thresh.setDecimals(2)
        self._ectopic_thresh.setValue(config.ecg.ectopic_threshold)
        ecg_form.addRow("Ectopic threshold:", self._ectopic_thresh)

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

        self._add_channel_selector("ecg", ecg_form)
        layout.addWidget(ecg_group)

        # ── Accelerometry group (no per-signal overrides) ─────────
        accel_group = QGroupBox("Accelerometry")
        accel_form = QFormLayout(accel_group)
        accel_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._accel_epoch = QDoubleSpinBox()
        self._accel_epoch.setRange(1.0, 60.0)
        self._accel_epoch.setSingleStep(1.0)
        self._accel_epoch.setDecimals(1)
        self._accel_epoch.setSuffix(" s")
        self._accel_epoch.setValue(config.accel.epoch_duration_sec)
        accel_form.addRow("Epoch duration:", self._accel_epoch)

        self._accel_hp = QDoubleSpinBox()
        self._accel_hp.setRange(0.1, 5.0)
        self._accel_hp.setSingleStep(0.1)
        self._accel_hp.setDecimals(1)
        self._accel_hp.setSuffix(" Hz")
        self._accel_hp.setValue(config.accel.high_pass_hz)
        accel_form.addRow("High-pass cutoff:", self._accel_hp)

        self._accel_vm = QCheckBox("Compute vector magnitude")
        self._accel_vm.setChecked(config.accel.compute_vector_magnitude)
        accel_form.addRow("", self._accel_vm)

        self._accel_thresh = QDoubleSpinBox()
        self._accel_thresh.setRange(0.001, 1.0)
        self._accel_thresh.setSingleStep(0.01)
        self._accel_thresh.setDecimals(3)
        self._accel_thresh.setSuffix(" g")
        self._accel_thresh.setValue(config.accel.activity_threshold_g)
        accel_form.addRow("Activity threshold:", self._accel_thresh)

        layout.addWidget(accel_group)

        # ── Respiratory group ─────────────────────────────────────
        resp_group = QGroupBox("Respiratory")
        resp_form = QFormLayout(resp_group)
        resp_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._category_forms["resp"] = resp_form

        # Cleaning method (primary path selector)
        # key=method_id (stored as item data), value=display label
        self._resp_cleaning_method = QComboBox()
        for method_id, display_label in _RESP_CLEANING_LABELS.items():
            self._resp_cleaning_method.addItem(display_label, method_id)
        idx = self._resp_cleaning_method.findData(config.resp.cleaning_method)
        if idx >= 0:
            self._resp_cleaning_method.setCurrentIndex(idx)
        resp_form.addRow("Basic method:", self._resp_cleaning_method)

        # Breathing range preset (maps to the interval and bandpass fields).
        # The selection is synced from the widget values once they all exist,
        # so the combo can never advertise a preset the widgets do not hold.
        self._resp_preset = QComboBox()
        for label, data in _RESP_PRESET_LABELS:
            self._resp_preset.addItem(label, data)
        resp_form.addRow("Breathing range:", self._resp_preset)

        self._resp_bp_low = QDoubleSpinBox()
        self._resp_bp_low.setRange(*_RESP_BP_LOW_RANGE)
        self._resp_bp_low.setSingleStep(0.01)
        self._resp_bp_low.setDecimals(2)
        self._resp_bp_low.setSuffix(" Hz")
        self._resp_bp_low.setValue(config.resp.bandpass_low_hz)
        resp_form.addRow("Bandpass low:", self._resp_bp_low)

        self._resp_bp_high = QDoubleSpinBox()
        self._resp_bp_high.setRange(*_RESP_BP_HIGH_RANGE)
        self._resp_bp_high.setSingleStep(0.1)
        self._resp_bp_high.setDecimals(1)
        self._resp_bp_high.setSuffix(" Hz")
        self._resp_bp_high.setValue(config.resp.bandpass_high_hz)
        resp_form.addRow("Bandpass high:", self._resp_bp_high)

        self._resp_min_interval = QDoubleSpinBox()
        self._resp_min_interval.setRange(*_RESP_MIN_INTERVAL_RANGE)
        self._resp_min_interval.setSingleStep(0.5)
        self._resp_min_interval.setDecimals(1)
        self._resp_min_interval.setSuffix(" s")
        self._resp_min_interval.setValue(config.resp.min_breath_interval_sec)
        resp_form.addRow("Min breath interval:", self._resp_min_interval)

        self._resp_max_interval = QDoubleSpinBox()
        self._resp_max_interval.setRange(*_RESP_MAX_INTERVAL_RANGE)
        self._resp_max_interval.setSingleStep(1.0)
        self._resp_max_interval.setDecimals(1)
        self._resp_max_interval.setSuffix(" s")
        self._resp_max_interval.setValue(config.resp.max_breath_interval_sec)
        resp_form.addRow("Max breath interval:", self._resp_max_interval)

        # All four preset-driven widgets now exist — point the combo at the
        # preset the loaded config actually matches (Custom when it matches
        # none), instead of defaulting the label to "Normal".
        self._sync_resp_preset_combo()

        # spike suppression
        self._resp_hampel_enabled = QCheckBox("Spike suppression (Hampel)")
        self._resp_hampel_enabled.setChecked(config.resp.hampel_enabled)
        self._resp_hampel_enabled.setToolTip(
            "Replace samples that meet the configured local Hampel rule with "
            "the local median before peak detection. Flags are spike candidates, "
            "not verified artifacts."
        )
        resp_form.addRow("", self._resp_hampel_enabled)

        self._resp_hampel_threshold = QDoubleSpinBox()
        self._resp_hampel_threshold.setRange(1.0, 10.0)
        self._resp_hampel_threshold.setSingleStep(0.5)
        self._resp_hampel_threshold.setDecimals(1)
        self._resp_hampel_threshold.setSuffix(" MAD")
        self._resp_hampel_threshold.setValue(config.resp.hampel_threshold)
        resp_form.addRow("Spike threshold:", self._resp_hampel_threshold)

        self._resp_use_iqr = QCheckBox("IQR-based prominence")
        self._resp_use_iqr.setChecked(config.resp.use_iqr_prominence)
        self._resp_use_iqr.setToolTip(
            "Base peak prominence on the IQR instead of max−min. This reduces "
            "the influence of extreme excursions on the threshold but does not "
            "identify which peaks are true breaths."
        )
        resp_form.addRow("", self._resp_use_iqr)

        # respbelt settings
        self._resp_belt_kind = QComboBox()
        for label, data in [
            ("Unknown (conservative)", "unknown"),
            ("RIP / Inductance", "rip"),
            ("Piezo", "piezo"),
            ("PVDF", "pvdf"),
        ]:
            self._resp_belt_kind.addItem(label, data)
        idx = self._resp_belt_kind.findData(config.resp.belt_kind)
        if idx >= 0:
            self._resp_belt_kind.setCurrentIndex(idx)
        resp_form.addRow("Belt type:", self._resp_belt_kind)

        self._resp_analysis_mode = QComboBox()
        for label, data in [
            ("General", "general"),
            ("Rest", "rest"),
            ("Sleep", "sleep"),
            ("Speech", "speech"),
            ("Ambulatory", "ambulatory"),
        ]:
            self._resp_analysis_mode.addItem(label, data)
        idx = self._resp_analysis_mode.findData(config.resp.analysis_mode)
        if idx >= 0:
            self._resp_analysis_mode.setCurrentIndex(idx)
        resp_form.addRow("Analysis mode:", self._resp_analysis_mode)

        self._resp_respbelt_window = QDoubleSpinBox()
        self._resp_respbelt_window.setRange(5.0, 120.0)
        self._resp_respbelt_window.setSingleStep(5.0)
        self._resp_respbelt_window.setDecimals(1)
        self._resp_respbelt_window.setSuffix(" s")
        self._resp_respbelt_window.setValue(config.resp.respbelt_window_sec)
        self._resp_respbelt_window.setToolTip(
            "Sliding window length (seconds) for respbelt's fused analysis.\n"
            "\n"
            "In simple words: how wide a chunk of breathing signal is analysed at a time.\n"
            "\n"
            "Within each window, respbelt computes: fused respiratory rate (multi-estimator "
            "combination of time-domain peak counts and FFT-derived rate), relative "
            "excursion depth, Signal Quality Index (SQI), and a per-window confidence score. "
            "Larger windows (60–120 s) give more stable estimates but react slowly to "
            "transitions; shorter windows (10–30 s) track transitions but are noisier. "
            "The window defaults to 30 s. The selected duration applies in every mode."
        )
        resp_form.addRow("Analysis window:", self._resp_respbelt_window)

        self._resp_respbelt_step = QDoubleSpinBox()
        self._resp_respbelt_step.setRange(1.0, 60.0)
        self._resp_respbelt_step.setSingleStep(1.0)
        self._resp_respbelt_step.setDecimals(1)
        self._resp_respbelt_step.setSuffix(" s")
        self._resp_respbelt_step.setValue(config.resp.respbelt_step_sec)
        self._resp_respbelt_step.setToolTip(
            "Hop (seconds) between consecutive respbelt analysis windows.\n"
            "\n"
            "In simple words: how often the sliding window moves forward.\n"
            "\n"
            "Determines the temporal resolution of the per-window RR / SQI / depth outputs. "
            "If step < window, consecutive windows overlap (smoother output, more compute); "
            "if step = window, windows are non-overlapping. Typical default is 5 s with a "
            "30 s window (83 % overlap). The selected step applies in every mode."
        )
        resp_form.addRow("Analysis step:", self._resp_respbelt_step)

        self._resp_compute_rvt = QCheckBox("Compute relative RVT")
        self._resp_compute_rvt.setChecked(config.resp.compute_rvt)
        self._resp_compute_rvt.setToolTip(
            "Compute respiratory volume per time from relative belt "
            "excursion. This is not calibrated tidal volume."
        )
        resp_form.addRow("", self._resp_compute_rvt)

        self._resp_respbelt_enabled = QCheckBox("Use RespBelt analysis (software default)")
        self._resp_respbelt_enabled.setChecked(config.resp.respbelt_enabled)
        self._resp_respbelt_enabled.setToolTip(
            "Runs multi-estimator RR fusion, relative depth, RVT, and SQI.\n"
            "Clear this option to use the basic method.\n"
            "Can be slow on long recordings."
        )
        resp_form.insertRow(0, self._resp_respbelt_enabled)

        self._category_widgets["resp"] = [
            ("cleaning_method", self._resp_cleaning_method),
            ("bandpass_low_hz", self._resp_bp_low),
            ("bandpass_high_hz", self._resp_bp_high),
            ("min_breath_interval_sec", self._resp_min_interval),
            ("max_breath_interval_sec", self._resp_max_interval),
            ("hampel_enabled", self._resp_hampel_enabled),
            ("hampel_threshold", self._resp_hampel_threshold),
            ("use_iqr_prominence", self._resp_use_iqr),
            ("belt_kind", self._resp_belt_kind),
            ("analysis_mode", self._resp_analysis_mode),
            ("respbelt_window_sec", self._resp_respbelt_window),
            ("respbelt_step_sec", self._resp_respbelt_step),
            ("compute_rvt", self._resp_compute_rvt),
            ("respbelt_enabled", self._resp_respbelt_enabled),
        ]

        self._add_channel_selector("resp", resp_form)
        layout.addWidget(resp_group)

        # ── PPG group ─────────────────────────────────────────────
        ppg_group = QGroupBox("PPG (Photoplethysmography)")
        ppg_form = QFormLayout(ppg_group)
        ppg_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self._category_forms["ppg"] = ppg_form

        # Cleaning method (key=method_id stored as item data, value=display label)
        self._ppg_cleaning_method = QComboBox()
        for method_id, display_label in _PPG_CLEANING_LABELS.items():
            self._ppg_cleaning_method.addItem(display_label, method_id)
        idx = self._ppg_cleaning_method.findData(config.ppg.cleaning_method)
        if idx >= 0:
            self._ppg_cleaning_method.setCurrentIndex(idx)
        ppg_form.addRow("Method:", self._ppg_cleaning_method)

        self._ppg_bp_low = QDoubleSpinBox()
        self._ppg_bp_low.setRange(0.1, 2.0)
        self._ppg_bp_low.setSingleStep(0.1)
        self._ppg_bp_low.setDecimals(1)
        self._ppg_bp_low.setSuffix(" Hz")
        self._ppg_bp_low.setValue(config.ppg.bandpass_low_hz)
        ppg_form.addRow("Bandpass low:", self._ppg_bp_low)

        self._ppg_bp_high = QDoubleSpinBox()
        self._ppg_bp_high.setRange(2.0, 20.0)
        self._ppg_bp_high.setSingleStep(1.0)
        self._ppg_bp_high.setDecimals(1)
        self._ppg_bp_high.setSuffix(" Hz")
        self._ppg_bp_high.setValue(config.ppg.bandpass_high_hz)
        ppg_form.addRow("Bandpass high:", self._ppg_bp_high)

        self._ppg_min_dist = QDoubleSpinBox()
        self._ppg_min_dist.setRange(0.1, 1.0)
        self._ppg_min_dist.setSingleStep(0.05)
        self._ppg_min_dist.setDecimals(2)
        self._ppg_min_dist.setSuffix(" s")
        self._ppg_min_dist.setValue(config.ppg.min_peak_distance_sec)
        ppg_form.addRow("Min peak distance:", self._ppg_min_dist)

        self._ppg_max_dist = QDoubleSpinBox()
        self._ppg_max_dist.setRange(0.5, 5.0)
        self._ppg_max_dist.setSingleStep(0.1)
        self._ppg_max_dist.setDecimals(1)
        self._ppg_max_dist.setSuffix(" s")
        self._ppg_max_dist.setValue(config.ppg.max_peak_distance_sec)
        ppg_form.addRow("Max peak distance:", self._ppg_max_dist)

        # Batch GG: peak_prominence_fraction surfaced in the dialog
        # for parity with the inline panel.  PPG amplitude varies by
        # 10:1 depending on perfusion / contact, so the conservative
        # default (0.20) avoids missing dim pulses.
        self._ppg_prominence = QDoubleSpinBox()
        self._ppg_prominence.setRange(0.01, 0.5)
        self._ppg_prominence.setSingleStep(0.05)
        self._ppg_prominence.setDecimals(2)
        self._ppg_prominence.setValue(config.ppg.peak_prominence_fraction)
        self._ppg_prominence.setToolTip(
            "Minimum peak prominence as a fraction of signal range.\n"
            "Lower = more sensitive (detects dim pulses); higher = "
            "stricter (fewer false peaks)."
        )
        ppg_form.addRow("Prominence threshold:", self._ppg_prominence)

        self._category_widgets["ppg"] = [
            ("cleaning_method", self._ppg_cleaning_method),
            ("bandpass_low_hz", self._ppg_bp_low),
            ("bandpass_high_hz", self._ppg_bp_high),
            ("min_peak_distance_sec", self._ppg_min_dist),
            ("max_peak_distance_sec", self._ppg_max_dist),
            ("peak_prominence_fraction", self._ppg_prominence),
        ]

        self._add_channel_selector("ppg", ppg_form)
        layout.addWidget(ppg_group)

        # ── Signal quality group ──────────────────────────────────
        sq_group = QGroupBox("Signal Quality")
        sq_form = QFormLayout(sq_group)
        sq_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self._min_snr = QDoubleSpinBox()
        self._min_snr.setRange(0.0, 30.0)
        self._min_snr.setSingleStep(1.0)
        self._min_snr.setDecimals(1)
        self._min_snr.setSuffix(" dB")
        self._min_snr.setValue(config.signal_quality.min_snr_db)
        sq_form.addRow("Min SNR (bad):", self._min_snr)

        self._marginal_snr = QDoubleSpinBox()
        self._marginal_snr.setRange(5.0, 40.0)
        self._marginal_snr.setSingleStep(1.0)
        self._marginal_snr.setDecimals(1)
        self._marginal_snr.setSuffix(" dB")
        self._marginal_snr.setValue(config.signal_quality.marginal_snr_db)
        sq_form.addRow("Marginal SNR:", self._marginal_snr)

        layout.addWidget(sq_group)

        for form in (ecg_form, accel_form, resp_form, ppg_form, sq_form):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addStretch()

        # Dialog buttons
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults
        )
        self._btn_box.button(
            QDialogButtonBox.StandardButton.RestoreDefaults
        ).setToolTip("Reset all Tier 1 settings to their factory default values")
        outer.addWidget(self._btn_box)

    def _add_channel_selector(
        self, category: str, form: QFormLayout,
    ) -> None:
        """Insert a channel selector combo at the top of a category form.

        A single channel can also have an override from the inline panel.
        """
        signal_ids = self._signals_by_category[category]
        if not signal_ids:
            self._channel_combos[category] = None
            self._reset_buttons[category] = None
            return

        combo = QComboBox()
        combo.addItem(
            f"All {category.upper()} channels (default)", _ALL_CHANNELS,
        )
        for sig_id in signal_ids:
            label = _display_name(sig_id)
            if sig_id in self._per_signal_overrides:
                label += " \u2605"  # ★
            combo.addItem(label, sig_id)

        reset_btn = QPushButton("Reset to default")
        reset_btn.setEnabled(False)
        reset_btn.setToolTip(
            "Remove per-signal overrides for this channel "
            "and use category defaults"
        )

        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(combo, 1)
        row_layout.addWidget(reset_btn)

        form.insertRow(0, "Channel:", row_widget)

        self._channel_combos[category] = combo
        self._reset_buttons[category] = reset_btn

    # ── Per-signal channel switching ──────────────────────────────

    def _read_category_values(self, category: str) -> dict[str, Any]:
        """Read current widget values for a category into a flat dict."""
        return {
            name: _get_widget_value(widget)
            for name, widget in self._category_widgets[category]
        }

    def _write_category_values(
        self, category: str, values: dict[str, Any],
    ) -> None:
        """Set widget values for a category from a flat dict."""
        for name, widget in self._category_widgets[category]:
            if name in values:
                _set_widget_value(widget, values[name])

    def _save_channel_state(self, category: str) -> None:
        """Persist current widget values for the active channel."""
        signal_id = self._active_channel[category]
        if signal_id is None:
            # "All channels" view — widgets represent category defaults
            self._defaults_cache[category] = self._read_category_values(
                category,
            )
            return

        # Compute diff between current widget values and category defaults
        current = self._read_category_values(category)
        defaults = self._defaults_cache[category]
        diff = {k: v for k, v in current.items() if v != defaults.get(k)}

        # Preserve any override fields not exposed in this dialog
        dialog_fields = {name for name, _ in self._category_widgets[category]}
        existing = self._per_signal_overrides.get(signal_id, {})
        preserved = {
            k: v for k, v in existing.items() if k not in dialog_fields
        }
        merged = {**preserved, **diff}

        if merged:
            self._per_signal_overrides[signal_id] = merged
        else:
            self._per_signal_overrides.pop(signal_id, None)

    def _load_channel_state(
        self, category: str, signal_id: str | None,
    ) -> None:
        """Load widget values for a channel (None = category defaults)."""
        self._active_channel[category] = signal_id

        if signal_id is None:
            self._write_category_values(
                category, self._defaults_cache[category],
            )
        else:
            effective = dict(self._defaults_cache[category])
            overrides = self._per_signal_overrides.get(signal_id, {})
            dialog_fields = {
                name for name, _ in self._category_widgets[category]
            }
            for k, v in overrides.items():
                if k in dialog_fields:
                    effective[k] = v
            self._write_category_values(category, effective)

        self._update_label_styles(category)
        self._update_reset_button(category)
        if category == "resp":
            self._refresh_method_controls()

    def _on_channel_changed(self, category: str, index: int) -> None:
        """Handle channel combo selection change."""
        combo = self._channel_combos[category]
        if combo is None:
            return

        new_sig_id = combo.currentData()
        if new_sig_id == _ALL_CHANNELS:
            new_sig_id = None

        self._save_channel_state(category)
        self._load_channel_state(category, new_sig_id)
        self._update_channel_combo_labels(category)

    def _on_reset_channel(self, category: str) -> None:
        """Reset current channel to category defaults (remove overrides)."""
        signal_id = self._active_channel[category]
        if signal_id is None:
            return

        self._per_signal_overrides.pop(signal_id, None)
        self._load_channel_state(category, signal_id)
        self._update_channel_combo_labels(category)

    def _update_label_styles(self, category: str) -> None:
        """Dim labels for inherited values, bold labels for overridden ones."""
        if category not in self._category_forms:
            return

        signal_id = self._active_channel.get(category)
        form = self._category_forms[category]

        if signal_id is None:
            # "All channels" — all labels normal
            for _, widget in self._category_widgets[category]:
                label = form.labelForField(widget)
                if label is not None:
                    label.setStyleSheet(_LABEL_NORMAL)
            return

        defaults = self._defaults_cache.get(category, {})
        for field_name, widget in self._category_widgets[category]:
            label = form.labelForField(widget)
            if label is None:
                continue
            current_val = _get_widget_value(widget)
            if current_val != defaults.get(field_name):
                label.setStyleSheet(_LABEL_OVERRIDDEN)
            else:
                label.setStyleSheet(_LABEL_DIMMED)

    def _update_reset_button(self, category: str) -> None:
        """Enable the reset button only when viewing a per-signal channel."""
        btn = self._reset_buttons.get(category)
        if btn is None:
            return
        btn.setEnabled(self._active_channel[category] is not None)

    def _update_channel_combo_labels(self, category: str) -> None:
        """Refresh combo item text with/without the override indicator."""
        combo = self._channel_combos.get(category)
        if combo is None:
            return

        for i in range(1, combo.count()):  # skip "All channels" at index 0
            sig_id = combo.itemData(i)
            label = _display_name(sig_id)
            if sig_id in self._per_signal_overrides:
                label += " \u2605"  # ★
            combo.setItemText(i, label)

    # ── Signal connections ────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._btn_box.accepted.connect(self.accept)
        self._btn_box.rejected.connect(self.reject)
        self._btn_box.button(
            QDialogButtonBox.StandardButton.RestoreDefaults
        ).clicked.connect(self._restore_defaults)


        # Breathing preset: write the preset into the resp widgets, and keep
        # the combo label honest when those widgets are edited directly.
        self._resp_preset.currentIndexChanged.connect(self._on_resp_preset_changed)
        for _resp_widget in (
            self._resp_min_interval,
            self._resp_max_interval,
            self._resp_bp_low,
            self._resp_bp_high,
        ):
            _resp_widget.valueChanged.connect(
                lambda _v: self._sync_resp_preset_combo()
            )

        # Channel selector combos and reset buttons
        for category in ("ecg", "resp", "ppg"):
            combo = self._channel_combos.get(category)
            if combo is not None:
                cat = category  # capture for lambda
                combo.currentIndexChanged.connect(
                    lambda idx, c=cat: self._on_channel_changed(c, idx)
                )
            btn = self._reset_buttons.get(category)
            if btn is not None:
                cat = category
                btn.clicked.connect(
                    lambda checked=False, c=cat: self._on_reset_channel(c)
                )

        # Connect widget value changes for live label style updates
        channel_combo_set = {
            c for c in self._channel_combos.values() if c is not None
        }
        for category in ("ecg", "resp", "ppg"):
            for _, widget in self._category_widgets.get(category, []):
                cat = category
                if isinstance(widget, (QDoubleSpinBox, QSpinBox)):
                    widget.valueChanged.connect(
                        lambda v, c=cat: self._update_label_styles(c)
                    )
                elif isinstance(widget, QCheckBox):
                    widget.stateChanged.connect(
                        lambda s, c=cat: self._update_label_styles(c)
                    )
                elif isinstance(widget, QComboBox):
                    if widget not in channel_combo_set:
                        widget.currentIndexChanged.connect(
                            lambda idx, c=cat: self._update_label_styles(c)
                        )


    def _on_resp_preset_changed(self, _idx: int) -> None:
        """Apply the selected breathing range preset to the respiratory widgets.

        ``get_config()`` rebuilds the resp config from these widgets, so the
        preset must be written into the widgets themselves — both the interval
        bounds and the bandpass that keeps those bounds inside the filter
        passband.  Writing the bandpass anywhere else would be overwritten by
        the untouched spinboxes and processing would diverge from the preset
        the user sees selected.
        """
        preset_key = self._resp_preset.currentData()
        if preset_key not in RESP_BREATHING_PRESETS:
            # "Custom" — the widgets already hold the user's own values.
            return
        if preset_key not in RESP_BREATHING_PRESET_BANDPASS:
            raise KeyError(
                f"Breathing preset {preset_key!r} has no entry in "
                "RESP_BREATHING_PRESET_BANDPASS — its interval bounds and "
                "its filter passband would diverge."
            )
        min_s, max_s = RESP_BREATHING_PRESETS[preset_key]
        bp_low, bp_high = RESP_BREATHING_PRESET_BANDPASS[preset_key]
        self._applying_resp_preset = True
        try:
            _set_preset_value(
                self._resp_min_interval, min_s,
                field="min_breath_interval_sec", preset_key=preset_key,
            )
            _set_preset_value(
                self._resp_max_interval, max_s,
                field="max_breath_interval_sec", preset_key=preset_key,
            )
            _set_preset_value(
                self._resp_bp_low, bp_low,
                field="bandpass_low_hz", preset_key=preset_key,
            )
            _set_preset_value(
                self._resp_bp_high, bp_high,
                field="bandpass_high_hz", preset_key=preset_key,
            )
        finally:
            self._applying_resp_preset = False

    def _sync_resp_preset_combo(self) -> None:
        """Point the preset combo at the preset the resp widgets actually hold.

        Selects the Custom entry when they match none, so the combo can never
        advertise a preset the effective config does not implement.
        """
        if self._applying_resp_preset:
            return
        matched = _RESP_CUSTOM_PRESET
        for name, (min_s, max_s) in RESP_BREATHING_PRESETS.items():
            bp_low, bp_high = RESP_BREATHING_PRESET_BANDPASS[name]
            if (self._resp_min_interval.value() == min_s
                    and self._resp_max_interval.value() == max_s
                    and self._resp_bp_low.value() == bp_low
                    and self._resp_bp_high.value() == bp_high):
                matched = name
                break
        idx = self._resp_preset.findData(matched)
        if idx < 0 or idx == self._resp_preset.currentIndex():
            return
        blocked = self._resp_preset.blockSignals(True)
        try:
            self._resp_preset.setCurrentIndex(idx)
        finally:
            self._resp_preset.blockSignals(blocked)

    def _restore_defaults(self) -> None:
        """Reset all widgets to recommended (factory default) settings and clear overrides."""
        defaults = recommended_tier1_config()

        # Reset preserved sub-configs so get_config() returns factory
        # defaults for non-exposed fields (e.g. bandpass_order).
        self._preserved_ecg = defaults.ecg
        self._preserved_resp = defaults.resp
        self._preserved_ppg = defaults.ppg
        self._preserved_gyro = defaults.gyro
        self._preserved_generic_raw = defaults.generic_raw
        self._preserved_chunked = defaults.chunked
        self._preserved_signal_quality = defaults.signal_quality
        self._preserved_frameworks = dict(defaults.frameworks)

        # Block signals on all category widgets to prevent spurious
        # _update_label_styles calls while _defaults_cache is stale.
        blocked_widgets: list[QWidget] = []
        for category in ("ecg", "resp", "ppg"):
            combo = self._channel_combos.get(category)
            if combo is not None:
                combo.blockSignals(True)
                blocked_widgets.append(combo)
            for _, widget in self._category_widgets.get(category, []):
                widget.blockSignals(True)
                blocked_widgets.append(widget)

        try:
            # Reset all channel selectors to "All channels"
            for category in ("ecg", "resp", "ppg"):
                self._active_channel[category] = None
                combo = self._channel_combos.get(category)
                if combo is not None:
                    combo.setCurrentIndex(0)

            # Clear all per-signal overrides
            self._per_signal_overrides.clear()

            # Reset ECG widgets
            self._ecg_method.setCurrentIndex(
                _ECG_METHODS.index(defaults.ecg.peak_method)
                if defaults.ecg.peak_method in _ECG_METHODS else 0
            )
            self._bp_low.setValue(defaults.ecg.bandpass_low_hz)
            self._bp_high.setValue(defaults.ecg.bandpass_high_hz)
            self._powerline_notch.setChecked(defaults.ecg.powerline_notch)
            self._powerline_freq.setCurrentIndex(
                0 if defaults.ecg.powerline_freq_hz == 50.0 else 1
            )
            self._min_rr.setValue(defaults.ecg.min_rr_ms)
            self._max_rr.setValue(defaults.ecg.max_rr_ms)
            self._ectopic_thresh.setValue(defaults.ecg.ectopic_threshold)

            # Reset accelerometry widgets
            self._accel_epoch.setValue(defaults.accel.epoch_duration_sec)
            self._accel_hp.setValue(defaults.accel.high_pass_hz)
            self._accel_vm.setChecked(defaults.accel.compute_vector_magnitude)
            self._accel_thresh.setValue(defaults.accel.activity_threshold_g)

            self._write_category_values("resp", dataclasses.asdict(defaults.resp))
            self._write_category_values("ppg", dataclasses.asdict(defaults.ppg))

            # Reset signal quality widgets
            self._min_snr.setValue(defaults.signal_quality.min_snr_db)
            self._marginal_snr.setValue(defaults.signal_quality.marginal_snr_db)
        finally:
            for widget in blocked_widgets:
                widget.blockSignals(False)

        # Signals were blocked while the widgets were written, so point the
        # preset combo at whatever the factory defaults actually match.
        self._sync_resp_preset_combo()
        self._refresh_method_controls()

        # Refresh caches and UI in one pass (now that widgets are final)
        self._defaults_cache = {
            "ecg": self._read_category_values("ecg"),
            "resp": self._read_category_values("resp"),
            "ppg": self._read_category_values("ppg"),
        }
        for category in ("ecg", "resp", "ppg"):
            self._update_label_styles(category)
            self._update_reset_button(category)
            self._update_channel_combo_labels(category)

    # ── public API ─────────────────────────────────────────────────

    def accept(self) -> None:
        """Validate the assembled config before closing the dialog.

        The interval spinbox ranges overlap (they must, so every shipped
        preset is representable), so ordering constraints such as
        ``min_breath_interval_sec < max_breath_interval_sec`` are enforced
        here.  Coercing an invalid combination would persist a config the
        user never chose.
        """
        try:
            self.get_config()
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "Invalid Tier 1 Settings",
                f"These settings cannot be applied:\n\n{exc}",
            )
            return
        super().accept()

    def get_config(self) -> Tier1Config:
        """Read all widget values and return a Tier1Config.

        Includes ``per_signal_overrides`` for any channels with custom
        parameters.
        """
        # Save current channel state so overrides are up to date
        for category in ("ecg", "resp", "ppg"):
            self._save_channel_state(category)

        # Category defaults: from cache when viewing a specific channel,
        # from widgets when viewing "All channels"
        ecg_vals = (
            self._defaults_cache["ecg"]
            if self._active_channel["ecg"]
            else self._read_category_values("ecg")
        )
        resp_vals = (
            self._defaults_cache["resp"]
            if self._active_channel["resp"]
            else self._read_category_values("resp")
        )
        ppg_vals = (
            self._defaults_cache["ppg"]
            if self._active_channel["ppg"]
            else self._read_category_values("ppg")
        )

        new_resp = dataclasses.replace(self._preserved_resp, **resp_vals)
        new_ppg  = dataclasses.replace(self._preserved_ppg,  **ppg_vals)
        new_ecg  = dataclasses.replace(self._preserved_ecg,  **ecg_vals)

        config = Tier1Config(
            ecg=new_ecg,
            accel=AccelProcessingConfig(
                epoch_duration_sec=self._accel_epoch.value(),
                high_pass_hz=self._accel_hp.value(),
                compute_vector_magnitude=self._accel_vm.isChecked(),
                activity_threshold_g=self._accel_thresh.value(),
            ),
            resp=new_resp,
            ppg=new_ppg,
            gyro=self._preserved_gyro,
            generic_raw=self._preserved_generic_raw,
            signal_quality=dataclasses.replace(
                self._preserved_signal_quality,
                min_snr_db=self._min_snr.value(),
                marginal_snr_db=self._marginal_snr.value(),
            ),
            chunked=self._preserved_chunked,
            per_signal_overrides={
                k: dict(v) for k, v in self._per_signal_overrides.items()
            },
            frameworks=dict(self._preserved_frameworks),
        )
        return _with_method_labels(config, self._signals_by_category)
