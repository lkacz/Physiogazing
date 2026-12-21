"""Dialog for editing recording-level metadata used by BIDS export."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip


def _text_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def parse_optional_positive_float(text: str) -> float | None:
    """Parse a blank-or-positive finite float from a metadata field."""

    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Enter a number greater than zero, or leave the field blank."
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Enter a positive finite number greater than zero.")
    return value


def parse_optional_nonnegative_float(text: str) -> float | None:
    """Parse a blank-or-nonnegative finite float from a metadata field."""

    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        value = float(stripped)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Enter a number greater than or equal to zero, or leave blank."
        ) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("Enter a finite number greater than or equal to zero.")
    return value


class RecordingMetadataDialog(QDialog):
    """Edit metadata that belongs to a single recording."""

    def __init__(
        self,
        recording: Any,
        *,
        inferred_values: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._recording = recording
        self._inferred_values = dict(inferred_values or {})
        self._values: dict[str, Any] | None = None
        self.setWindowTitle("Recording Metadata")
        self.setMinimumWidth(520)
        self._build_ui()
        self._populate(recording)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        help_label = QLabel(
            "These fields are stored on the recording itself. BIDS writes "
            "SamplingFrequency into each _physio.json or _motion.json sidecar, "
            "so it is recording metadata, not participant or study metadata."
        )
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

        form = QFormLayout()
        form.setSpacing(8)

        self._recording_label_edit = QLineEdit()
        apply_tooltip(
            self._recording_label_edit,
            "BIDS recording-<label> entity (e.g. cardiac, respiratory, ppg).",
            "Distinguishes several recordings within one session in exported "
            "filenames. Optional, but required to keep two physio recordings "
            "in the same session from colliding.",
        )
        form.addRow("Recording label:", self._recording_label_edit)

        self._tracksys_edit = QLineEdit()
        self._tracksys_edit.setPlaceholderText("e.g. wrist, chest (motion only)")
        apply_tooltip(
            self._tracksys_edit,
            "BIDS tracksys-<label> / TrackingSystemName (motion recordings).",
            "REQUIRED by BIDS for motion (_motion) recordings and written into "
            "the sidecar as TrackingSystemName. Name each tracking system so "
            "multiple trackers in one session do not collide (e.g. wrist vs "
            "chest). Ignored for physio recordings. Defaults to \"default\".",
        )
        form.addRow("Tracking system (motion):", self._tracksys_edit)

        self._acq_edit = QLineEdit()
        self._acq_edit.setPlaceholderText("optional, e.g. highres")
        apply_tooltip(
            self._acq_edit,
            "BIDS acq-<label> entity (acquisition variant).",
            "Optional. Use to distinguish acquisition settings (e.g. highres "
            "vs lowres) for the same task.",
        )
        form.addRow("Acquisition label:", self._acq_edit)

        self._run_edit = QLineEdit()
        self._run_edit.setPlaceholderText("optional, e.g. 01")
        apply_tooltip(
            self._run_edit,
            "BIDS run-<index> entity (repeated acquisition).",
            "Optional. Use when the same task/recording was repeated within a "
            "session (run-01, run-02, ...). Alphanumeric only.",
        )
        form.addRow("Run index:", self._run_edit)

        self._sampling_frequency_edit = QLineEdit()
        self._sampling_frequency_edit.setPlaceholderText("e.g. 200")
        apply_tooltip(
            self._sampling_frequency_edit,
            "SamplingFrequency for this recording, in Hz.",
            "Required by BIDS for exported physio/motion sidecars. Use the device "
            "or source-file sampling rate for this recording. Leave blank only when "
            "you are not preparing a BIDS/shareable dataset export.",
        )
        form.addRow("Sampling frequency (Hz):", self._sampling_frequency_edit)

        self._start_time_edit = QLineEdit()
        self._start_time_edit.setPlaceholderText("0")
        apply_tooltip(
            self._start_time_edit,
            "StartTime for this recording, in seconds.",
            "Written to BIDS sidecars. Most recordings start at 0 seconds unless "
            "the source file has a known offset.",
        )
        form.addRow("Start time (s):", self._start_time_edit)

        self._manufacturer_edit = QLineEdit()
        form.addRow("Manufacturer:", self._manufacturer_edit)

        self._manufacturer_model_edit = QLineEdit()
        form.addRow("Model:", self._manufacturer_model_edit)

        self._device_serial_edit = QLineEdit()
        form.addRow("Device serial:", self._device_serial_edit)

        self._notes_edit = QPlainTextEdit()
        self._notes_edit.setMaximumHeight(90)
        form.addRow("Notes:", self._notes_edit)

        layout.addLayout(form)

        assist_row = QHBoxLayout()
        self._prefill_btn = QPushButton("Prefill Empty from Source")
        self._prefill_btn.setEnabled(bool(self._inferred_values))
        self._prefill_btn.clicked.connect(self._prefill_empty_from_source)
        apply_tooltip(
            self._prefill_btn,
            "Fill blank fields with metadata inferred from source files.",
            "Uses source headers, known device formats, and stable time columns. "
            "Existing typed values are not overwritten.",
        )
        assist_row.addWidget(self._prefill_btn)

        self._apply_similar_check = QCheckBox(
            "Apply common fields to similar recordings"
        )
        apply_tooltip(
            self._apply_similar_check,
            "Copy common recording metadata to matching recordings after OK.",
            "Matches recordings by type, format, and current recording label. "
            "Run index and notes stay unique to this recording.",
        )
        assist_row.addWidget(self._apply_similar_check, 1)
        layout.addLayout(assist_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate(self, recording: Any) -> None:
        self._recording_label_edit.setText(
            _text_value(getattr(recording, "recording_label", ""))
        )
        self._tracksys_edit.setText(
            _text_value(getattr(recording, "tracksys_label", "") or "")
        )
        self._acq_edit.setText(_text_value(getattr(recording, "acq_label", "")))
        self._run_edit.setText(_text_value(getattr(recording, "run_index", "")))
        self._sampling_frequency_edit.setText(
            _text_value(getattr(recording, "sampling_frequency_hz", None))
        )
        self._start_time_edit.setText(
            _text_value(getattr(recording, "start_time_sec", 0.0))
        )
        self._manufacturer_edit.setText(
            _text_value(getattr(recording, "manufacturer", ""))
        )
        self._manufacturer_model_edit.setText(
            _text_value(getattr(recording, "manufacturer_model", ""))
        )
        self._device_serial_edit.setText(
            _text_value(getattr(recording, "device_serial_number", ""))
        )
        self._notes_edit.setPlainText(_text_value(getattr(recording, "notes", "")))

    def _field_for_metadata_key(self, key: str):
        return {
            "recording_label": self._recording_label_edit,
            "tracksys_label": self._tracksys_edit,
            "acq_label": self._acq_edit,
            "run_index": self._run_edit,
            "sampling_frequency_hz": self._sampling_frequency_edit,
            "start_time_sec": self._start_time_edit,
            "manufacturer": self._manufacturer_edit,
            "manufacturer_model": self._manufacturer_model_edit,
            "device_serial_number": self._device_serial_edit,
        }.get(key)

    def _prefill_empty_from_source(self) -> None:
        changed = self.apply_inferred_values(overwrite=False)
        if changed == 0:
            QMessageBox.information(
                self,
                "Source Metadata",
                "No empty fields could be filled from the source metadata.",
            )

    def apply_inferred_values(self, *, overwrite: bool = False) -> int:
        """Apply inferred metadata to dialog fields; return changed count."""

        changed = 0
        for key, value in self._inferred_values.items():
            widget = self._field_for_metadata_key(key)
            if widget is None or value is None:
                continue
            current = widget.text().strip()
            if current and not overwrite:
                continue
            text = _text_value(value).strip()
            if not text or current == text:
                continue
            widget.setText(text)
            changed += 1
        return changed

    def focus_sampling_frequency(self) -> None:
        """Move keyboard focus to the BIDS SamplingFrequency field."""

        self._sampling_frequency_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self._sampling_frequency_edit.selectAll()

    def apply_to_similar(self) -> bool:
        """Return whether accepted values should be copied to similar recordings."""

        return self._apply_similar_check.isChecked()

    def _accept_if_valid(self) -> None:
        try:
            sampling_frequency = parse_optional_positive_float(
                self._sampling_frequency_edit.text()
            )
            start_time = parse_optional_nonnegative_float(self._start_time_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Recording Metadata", str(exc))
            return

        self._values = {
            "recording_label": self._recording_label_edit.text().strip(),
            "tracksys_label": self._tracksys_edit.text().strip(),
            "acq_label": self._acq_edit.text().strip(),
            "run_index": self._run_edit.text().strip(),
            "sampling_frequency_hz": sampling_frequency,
            "start_time_sec": 0.0 if start_time is None else start_time,
            "manufacturer": self._manufacturer_edit.text().strip(),
            "manufacturer_model": self._manufacturer_model_edit.text().strip(),
            "device_serial_number": self._device_serial_edit.text().strip(),
            "notes": self._notes_edit.toPlainText(),
        }
        self.accept()

    def values(self) -> dict[str, Any]:
        """Return validated values after the dialog is accepted."""

        return dict(self._values or {})
