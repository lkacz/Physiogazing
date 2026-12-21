"""
Display-Only Filter Settings Dialog.

Allows the user to configure bandpass and notch filter parameters
for the visual-only signal overlay.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class VisualFilterSettingsDialog(QDialog):
    """Settings dialog for visual-only filter parameters."""

    def __init__(
        self,
        low_hz: float = 0.5,
        high_hz: float = 40.0,
        notch_hz: float = 50.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Display-Only Filter Settings")
        self.setMinimumWidth(300)

        layout = QVBoxLayout(self)

        header = QLabel(
            "These filters are for <b>visual inspection only</b>. "
            "They do not affect detection, QC, or exported data."
        )
        header.setWordWrap(True)
        header.setStyleSheet("color: #aaaaaa; padding-bottom: 8px;")
        layout.addWidget(header)

        form = QFormLayout()

        self._low_spin = QDoubleSpinBox()
        self._low_spin.setRange(0.01, 500.0)
        self._low_spin.setDecimals(2)
        self._low_spin.setSuffix(" Hz")
        self._low_spin.setValue(low_hz)
        self._low_spin.setToolTip(
            "High-pass cutoff of the display-only bandpass overlay (Hz).\n"
            "\n"
            "In simple words: hide slow drift below this frequency on the plot.\n"
            "\n"
            "Applied as a 4th-order Butterworth bandpass (apply_visual_bandpass). "
            "Affects the plotted overlay only — detection, QC, segment stats, and export "
            "all use the raw unfiltered values. Must be strictly less than Bandpass high "
            "or the dialog refuses to accept."
        )
        form.addRow("Bandpass low:", self._low_spin)

        self._high_spin = QDoubleSpinBox()
        self._high_spin.setRange(0.1, 500.0)
        self._high_spin.setDecimals(2)
        self._high_spin.setSuffix(" Hz")
        self._high_spin.setValue(high_hz)
        self._high_spin.setToolTip(
            "Low-pass cutoff of the display-only bandpass overlay (Hz).\n"
            "\n"
            "In simple words: hide fast noise above this frequency on the plot.\n"
            "\n"
            "Applied as a 4th-order Butterworth bandpass (apply_visual_bandpass). "
            "Affects the plotted overlay only — detection, QC, segment stats, and export "
            "are unaffected. Pick a value at least 2–3× your expected signal band to avoid "
            "ringing near the edge."
        )
        form.addRow("Bandpass high:", self._high_spin)

        self._notch_spin = QDoubleSpinBox()
        self._notch_spin.setRange(1.0, 500.0)
        self._notch_spin.setDecimals(1)
        self._notch_spin.setSuffix(" Hz")
        self._notch_spin.setValue(notch_hz)
        self._notch_spin.setToolTip(
            "Centre frequency for the display-only notch (Hz).\n"
            "\n"
            "In simple words: remove a single buzz frequency (usually mains hum) from "
            "the plot.\n"
            "\n"
            "Applied as a scipy iirnotch with Q = 30 (apply_visual_notch). Typical values: "
            "50 Hz (Europe/Asia/Africa mains), 60 Hz (Americas/parts of Asia). Set the View "
            "→ Notch toggle to activate; if the toggle is off, this value is remembered but "
            "inactive. Like the bandpass it affects the overlay only."
        )
        form.addRow("Notch frequency:", self._notch_spin)

        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _validate_and_accept(self) -> None:
        low = self._low_spin.value()
        high = self._high_spin.value()
        if low >= high:
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Invalid Range",
                f"Low frequency ({low} Hz) must be less than "
                f"high frequency ({high} Hz).",
            )
            return
        self.accept()

    def get_values(self) -> tuple[float, float, float]:
        """Return (low_hz, high_hz, notch_hz)."""
        return (
            self._low_spin.value(),
            self._high_spin.value(),
            self._notch_spin.value(),
        )
