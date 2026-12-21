"""
DetectionSettingsDialog — modal dialog for outlier detection and interpolation settings.

Contains the full detection settings panel (method, window, threshold,
pre-filter, interpolation, gap limits) and allows applying to the
active signal or all signals.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_research.signal_identity import format_display_name

from nova_desktop.widgets.settings_panel import SettingsPanel


class DetectionSettingsDialog(QDialog):
    """Modal dialog wrapping the detection/interpolation settings editor."""

    def __init__(
        self,
        current_settings: Dict[str, Any],
        signal_name: str = "",
        all_signal_names: List[str] | None = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detection Settings")
        self.setMinimumSize(400, 480)
        self._all_signal_names = all_signal_names or []
        self._apply_all_requested = False
        self._build_ui(current_settings, signal_name)
        self._connect_signals()

    def _build_ui(self, current_settings: Dict[str, Any], signal_name: str) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        if signal_name:
            heading = QLabel(f"Settings for: <b>{format_display_name(signal_name)}</b>")
        else:
            heading = QLabel("Detection & Interpolation Settings")
        heading.setStyleSheet("font-size: 12px;")
        layout.addWidget(heading)

        self._settings_panel = SettingsPanel()
        self._settings_panel.set_settings(current_settings)
        # Hide the embedded "Apply to All" button — we provide our own
        self._settings_panel.apply_all_button.setVisible(False)
        layout.addWidget(self._settings_panel, stretch=1)

        # Action row
        action_row = QHBoxLayout()
        action_row.setSpacing(6)

        if self._all_signal_names:
            self._btn_apply_all = QPushButton("Apply to All Signals")
            self._btn_apply_all.setProperty("accent", True)
            action_row.addWidget(self._btn_apply_all)
        else:
            self._btn_apply_all = None

        action_row.addStretch()
        layout.addLayout(action_row)

        # Dialog buttons
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self._btn_box)

        if self._btn_apply_all is not None:
            apply_tooltip(self._btn_apply_all, "Apply these settings to every selected signal",
                          "Overwrites per-signal settings for all signals in the current session.")

    def _connect_signals(self) -> None:
        self._btn_box.accepted.connect(self.accept)
        self._btn_box.rejected.connect(self.reject)
        if self._btn_apply_all is not None:
            self._btn_apply_all.clicked.connect(self._on_apply_all)

    def _on_apply_all(self) -> None:
        self._apply_all_requested = True
        self.accept()

    # ── public API ──────────────────────────────────────────────────

    def get_settings(self) -> Dict[str, Any]:
        """Return the current settings from the embedded panel."""
        return self._settings_panel.get_settings()

    @property
    def apply_all(self) -> bool:
        """True if user clicked 'Apply to All Signals'."""
        return self._apply_all_requested
