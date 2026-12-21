"""
StatsPanel — burden / summary statistics display for the active signal.
"""

from __future__ import annotations

from math import isfinite
from numbers import Real
from typing import Any, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip, set_table_header_tooltips


class StatsPanel(QWidget):
    """Read-only table showing detection-burden statistics."""

    _STAT_LABELS = {
        "pct_removed": "Detection removed (%)",
        "pct_interpolated": "Interpolated (%)",
        "max_gap_sec": "Max gap (s)",
        "max_gap_beats": "Max gap (beats)",
    }

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        group = QGroupBox("Detection Burden")
        group_layout = QVBoxLayout(group)
        group_layout.setContentsMargins(8, 16, 8, 8)

        self._signal_label = QLabel()
        self._signal_label.setProperty("heading", True)
        self._signal_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        group_layout.addWidget(self._signal_label)

        self._table = QTableWidget(len(self._STAT_LABELS), 2)
        self._table.setHorizontalHeaderLabels(["Metric", "Value"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)

        for row, (key, label) in enumerate(self._STAT_LABELS.items()):
            name_item = QTableWidgetItem(label)
            name_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self._table.setItem(row, 0, name_item)

            val_item = QTableWidgetItem("--")
            val_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            val_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self._table.setItem(row, 1, val_item)

        group_layout.addWidget(self._table)

        self._empty_hint = QLabel()
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(
            "color: #b8b8b8; padding: 4px;"
        )
        group_layout.addWidget(self._empty_hint)

        layout.addWidget(group)

        self._apply_tooltips()
        self.clear()

    def _apply_tooltips(self) -> None:
        apply_tooltip(self._signal_label, "Shows which signal the burden statistics below belong to")
        apply_tooltip(self._table, "Summarizes how much of the signal was changed or removed by detection",
                      "Detection removed %: percentage of originally-valid beats now flagged as detector/manual-edit outliers. "
                      "QC masks and user analysis-exclusion regions are reported in segment/export counts, not in this detection burden panel. "
                      "Interpolated %: percentage of originally-missing values recovered by interpolation. "
                      "Max gap: longest consecutive run of missing/excluded beats.")
        set_table_header_tooltips(self._table, [
            "Name of the burden metric",
            "Computed value for the active signal",
        ])

    # ── public API ──────────────────────────────────────────────────

    def update_stats(self, signal_name: str, stats: Dict[str, Any]) -> None:
        """Refresh displayed statistics for *signal_name*."""
        self._signal_label.setText(signal_name or "No signal selected")
        missing = 0
        for row, key in enumerate(self._STAT_LABELS):
            value = stats.get(key) if signal_name else None
            if value is None or (isinstance(value, Real) and not isfinite(value)):
                text = "--"
                missing += 1
            elif key.startswith("pct_") and isinstance(value, (int, float)):
                text = f"{float(value):.2f}%"
            elif isinstance(value, float):
                text = f"{value:.3f}"
            else:
                text = str(value)
            self._table.item(row, 1).setText(text)

        self._table.setVisible(missing < len(self._STAT_LABELS))
        if not signal_name:
            hint = "Select a signal in the Signals panel to view its detection statistics."
        elif missing == len(self._STAT_LABELS):
            hint = (
                "No detection statistics available. For beat-level signals, choose Run Detection (F5). "
                "If a profile is missing, assign it in Analysis → Detection Profiles."
            )
        elif missing:
            hint = "A dash (--) means the metric is unavailable for this signal."
        else:
            hint = ""
        self._empty_hint.setText(hint)
        self._empty_hint.setVisible(bool(hint))

    def clear(self) -> None:
        """Reset to placeholder state."""
        self.update_stats("", {})
