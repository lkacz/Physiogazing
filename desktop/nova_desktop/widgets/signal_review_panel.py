"""
SignalReviewPanel — signal review queue with approve / reject workflow.

Displays all signals for the current session.  Each signal shows its
review status (pending / approved / rejected) and inline QC flag
indicators (coloured cells for each check category).
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal

from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFormLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QStyledItemDelegate,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.color_contrast import (
    apply_tree_item_background,
    install_contrast_aware_tree_delegate,
)
from nova_desktop.tooltips import apply_tooltip, tooltip_text
from nova_research.signal_identity import format_display_name

# Status icons and colours
_ICONS = {
    "pending":  "\u25cb",  # ○
    "approved": "\u2713",  # ✓
    "rejected": "\u2717",  # ✗
}
_COLOURS = {
    "pending":  "#c8c8c8",
    "approved": "#4caf50",
    "rejected": "#f44336",
}

# QC flag columns (abbreviated headers, narrow coloured cells). Keep this
# table focused on the evidence the user actually reviews before approval.
_QC_COLUMNS = ["NB", "PR", "Rh"]
_QC_KEYS = ["no_beat", "physio_range", "rhythm"]
_BASE_COLUMN_IDS = ["signal", "comments"]
_QC_COLUMN_IDS = [f"qc:{key}" for key in _QC_KEYS]
_QC_TOOLTIPS = [
    "No Beat: device reported no beat detected",
    "Physio Range: corrected values outside physiologically plausible bounds",
    "Rhythm: IBI range, beat-to-beat BP deltas, and time-gap checks",
]

_COLOR_PASS = QColor("#4caf50")
_COLOR_FLAGGED = QColor("#f44336")
_COLOR_NA = QColor("#5f656b")

_DEFAULT_COLUMN_WIDTHS = {
    "signal": 150,
    "comments": 86,
    "qc": 46,
    "segment": 72,
}
_MIN_COLUMN_WIDTHS = {
    "signal": 90,
    "comments": 54,
    "qc": 36,
    "segment": 54,
}
_MAX_COLUMN_WIDTHS = {
    "signal": 420,
    "comments": 240,
    "qc": 90,
    "segment": 220,
}


class _QcResultDelegate(QStyledItemDelegate):
    """Keep the foreground and its QC background together under tree stylesheets."""

    def paint(self, painter, option, index) -> None:
        background = index.data(Qt.ItemDataRole.BackgroundRole)
        foreground = index.data(Qt.ItemDataRole.ForegroundRole)
        if not isinstance(background, QBrush) or not isinstance(foreground, QBrush):
            super().paint(painter, option, index)
            return
        painter.save()
        try:
            cell = option.rect.adjusted(1, 1, -1, -1)
            painter.fillRect(cell, background)
            painter.setFont(option.font)
            painter.setPen(foreground.color())
            painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, str(index.data() or ""))
        finally:
            painter.restore()


class SignalReviewPanel(QWidget):
    """Signal review queue for the current study session."""

    signal_activated = Signal(str)
    signal_approved = Signal(str)
    signal_rejected = Signal(str)
    context_menu_requested = Signal(str, object)
    """Emitted with (signal_name, QPoint global_pos) on right-click."""
    edit_comment_requested = Signal(str)
    """Emitted with signal_name when user clicks the Comments column."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._signals: list[str] = []
        self._duplicate_labels: set[str] = set()
        self._items_by_signal: Dict[str, QTreeWidgetItem] = {}
        self._status: Dict[str, str] = {}   # signal_name → pending/approved/rejected
        self._signal_metadata: Dict[str, Dict[str, Any]] = {}
        self._signal_comments: Dict[str, str] = {}
        self._segment_review_segments: list[dict[str, Any]] = []
        self._segment_review_map: Dict[str, Dict[str, Any]] = {}
        self._build_ui()
        self._connect_signals()
        self._update_action_buttons(None)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self._heading = QLabel("Signals")
        self._heading.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self._heading)

        # Tree widget: signal name + comments + QC flag columns
        # Column layout: 0=Signal, 1=Comments, then retained QC flags.
        self._qc_col_offset = 2  # QC columns start at index 2
        self._segment_col_offset = self._qc_col_offset + len(_QC_COLUMNS)
        self._tree = QTreeWidget()
        self._tree.setAccessibleName("Signal review")
        self._tree.setRootIsDecorated(False)
        self._tree.setAlternatingRowColors(True)
        self._tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        install_contrast_aware_tree_delegate(self._tree)
        self._configure_columns()
        self._qc_delegate = _QcResultDelegate(self._tree)
        for col in range(self._qc_col_offset, self._segment_col_offset):
            self._tree.setItemDelegateForColumn(col, self._qc_delegate)

        layout.addWidget(self._tree, stretch=1)

        # Empty-state hint
        self._empty_hint = QLabel(
            "Select a recording from the Recordings panel to review its signals."
        )
        self._empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setWordWrap(True)
        self._empty_hint.setStyleSheet(
            "color: #b8b8b8; font-size: 11px; font-style: italic; padding: 12px;"
        )
        layout.addWidget(self._empty_hint)

        # QC legend (always visible when signals are loaded)
        self._qc_legend = QLabel(
            "NB No Beat \u00b7 PR Physio Range \u00b7 Rh Rhythm\n"
            "N/A Not applicable or unavailable \u00b7 \u2014 No result"
        )
        self._qc_legend.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._qc_legend.setWordWrap(True)
        self._qc_legend.setStyleSheet("color: #b8b8b8; font-size: 9px; padding: 2px 4px;")
        self._qc_legend.setVisible(False)
        layout.addWidget(self._qc_legend)

        self._qc_status_label = QLabel("")
        self._qc_status_label.setWordWrap(True)
        self._qc_status_label.setVisible(False)
        self._qc_status_label.setStyleSheet(
            "color: #c6c6c6; font-size: 11px; padding: 2px 4px;"
        )
        layout.addWidget(self._qc_status_label)

        # Signal-level approve / reject buttons
        btn_row = QFormLayout()
        btn_row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        btn_row.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        btn_row.setSpacing(6)

        self._btn_approve = QPushButton("\u2713  Approve Signal + QC")
        self._btn_approve.setStyleSheet(
            "QPushButton:enabled { color: #4caf50; font-weight: bold; }"
            "QPushButton:disabled { color: #888; }"
        )

        self._btn_reject = QPushButton("\u2717  Reject Signal + QC")
        self._btn_reject.setStyleSheet(
            "QPushButton:enabled { color: #f44336; font-weight: bold; }"
            "QPushButton:disabled { color: #888; }"
        )
        btn_row.addRow(self._btn_approve, self._btn_reject)

        layout.addLayout(btn_row)

        # Progress summary
        self._progress_label = QLabel("")
        self._progress_label.setWordWrap(True)
        self._progress_label.setStyleSheet("color: #c0c0c0; font-size: 11px;")
        layout.addWidget(self._progress_label)

        self._apply_tooltips()
        self._tree.hide()

    def _configure_columns(self) -> None:
        previous_layout = self.get_column_layout() if self._tree.columnCount() else None
        segment_headers = [
            str(segment.get("name", "") or "segment")
            for segment in self._segment_review_segments
        ]
        headers = ["Signal", "Comments"] + _QC_COLUMNS + segment_headers
        self._tree.setColumnCount(len(headers))
        self._tree.setHeaderLabels(headers)
        self._tree.headerItem().setToolTip(1, "Click a comment or press F2 on a signal to edit its note.")

        header = self._tree.header()
        header.setSectionsMovable(True)
        header.setFirstSectionMovable(True)
        header.setStretchLastSection(False)
        header.setCascadingSectionResizes(False)
        header.setMinimumSectionSize(_MIN_COLUMN_WIDTHS["qc"])
        for col in range(len(headers)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        self._tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._tree.setColumnWidth(0, _DEFAULT_COLUMN_WIDTHS["signal"])
        self._tree.setColumnWidth(1, _DEFAULT_COLUMN_WIDTHS["comments"])
        for col in range(self._qc_col_offset, self._segment_col_offset):
            self._tree.setColumnWidth(col, _DEFAULT_COLUMN_WIDTHS["qc"])

        for idx, segment in enumerate(self._segment_review_segments):
            col = self._segment_col_offset + idx
            self._tree.setColumnWidth(col, _DEFAULT_COLUMN_WIDTHS["segment"])
            start = segment.get("start_sec")
            stop = segment.get("stop_sec")
            time_text = (
                f"{start:g}-{stop:g} s"
                if isinstance(start, (int, float)) and isinstance(stop, (int, float))
                else "time unavailable"
            )
            self._tree.headerItem().setToolTip(
                col,
                tooltip_text(
                    f"Segment-scoped review for {segment.get('name', 'segment')}",
                    f"Shows this signal's review status in {time_text}. "
                    "Right-click a signal to change a segment-specific decision.",
                ),
            )

        for col, tip in enumerate(_QC_TOOLTIPS):
            self._tree.headerItem().setToolTip(
                col + self._qc_col_offset,
                tooltip_text(tip),
            )
        if previous_layout:
            self.set_column_layout(previous_layout)

    def _apply_tooltips(self) -> None:
        apply_tooltip(self._heading, "Shows the total number of signals for the current session")
        apply_tooltip(self._tree, "Lists all signals with QC and segment review status",
                      "QC cells show Pass, Flag, N/A, or a dash when no result is available. "
                      "Segment columns show inherited or segment-specific review decisions. "
                      "Drag column headers to reorder the table, or drag the vertical header dividers to resize any column. "
                      "Right-click a signal to change a segment-specific decision.")
        apply_tooltip(self._btn_approve, "Approve the selected signal and visible QC evidence for export",
                      "One-click review decision. After inspecting the trace and the NB / PR / Rh "
                      "QC cells, this marks the selected signal as acceptable. QC evidence is "
                      "kept in provenance/export notes; there is no second QC decision step.")
        apply_tooltip(self._btn_reject, "Reject the selected signal + QC",
                      "One-click review decision. Marks the selected signal as unacceptable "
                      "after inspecting the trace and QC evidence. Rejected signals are "
                      "excluded from export.")
        apply_tooltip(self._progress_label, "Summarizes how many signals are approved, rejected, or pending")

    def _connect_signals(self) -> None:
        self._tree.currentItemChanged.connect(self._on_current_changed)
        self._tree.itemClicked.connect(self._on_item_clicked)
        self._comment_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F2), self._tree)
        self._comment_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._comment_shortcut.activated.connect(self._edit_current_comment)
        self._btn_approve.clicked.connect(self._on_approve)
        self._btn_reject.clicked.connect(self._on_reject)
        self._tree.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu,
        )
        self._tree.customContextMenuRequested.connect(
            self._on_context_menu,
        )

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 1:
            sig_name = item.data(0, Qt.ItemDataRole.UserRole)
            if sig_name:
                self.edit_comment_requested.emit(sig_name)

    def _edit_current_comment(self) -> None:
        item = self._tree.currentItem()
        if item is not None:
            self._on_item_clicked(item, 1)

    def _on_context_menu(self, pos) -> None:
        """Forward right-click to connected handlers with the signal name."""
        item = self._tree.itemAt(pos)
        if item is None:
            return
        sig_name = item.data(0, Qt.ItemDataRole.UserRole)
        if sig_name:
            global_pos = self._tree.viewport().mapToGlobal(pos)
            self.context_menu_requested.emit(sig_name, global_pos)

    # ── slots ───────────────────────────────────────────────────────

    def _on_current_changed(self, current: QTreeWidgetItem | None, _prev) -> None:
        if current is not None:
            sig_name = current.data(0, Qt.ItemDataRole.UserRole)
            if sig_name:
                self._update_action_buttons(sig_name)
                self.signal_activated.emit(sig_name)
        else:
            self._update_action_buttons(None)

    def _on_approve(self) -> None:
        item = self._tree.currentItem()
        if item is None:
            return
        sig_name = item.data(0, Qt.ItemDataRole.UserRole)
        if sig_name:
            self.set_status(sig_name, "approved")
            self.signal_approved.emit(sig_name)
            self._advance_to_next_pending()

    def _on_reject(self) -> None:
        item = self._tree.currentItem()
        if item is None:
            return
        sig_name = item.data(0, Qt.ItemDataRole.UserRole)
        if sig_name:
            self.set_status(sig_name, "rejected")
            self.signal_rejected.emit(sig_name)
            self._advance_to_next_pending()

    def _advance_to_next_pending(self) -> None:
        """Auto-advance to the next pending signal after approve/reject."""
        current_idx = self._tree.indexOfTopLevelItem(self._tree.currentItem())
        count = self._tree.topLevelItemCount()
        for offset in range(1, count):
            idx = (current_idx + offset) % count
            item = self._tree.topLevelItem(idx)
            sig_name = item.data(0, Qt.ItemDataRole.UserRole)
            if sig_name and self._status.get(sig_name) == "pending":
                self._tree.setCurrentItem(item)
                return

    # ── public API ──────────────────────────────────────────────────

    def set_signals(
        self,
        signal_names: list[str],
        statuses: Dict[str, str] | None = None,
        metadata: Dict[str, Dict[str, Any]] | None = None,
        comments: Dict[str, str] | None = None,
    ) -> None:
        """Populate the list with signal names for the current session."""
        self._tree.blockSignals(True)
        self._tree.clear()
        self._signals = list(signal_names)
        counts = Counter(format_display_name(name) for name in signal_names)
        self._duplicate_labels = {label for label, count in counts.items() if count > 1}
        self._status = {}
        self._signal_metadata = dict(metadata or {})
        self._signal_comments: Dict[str, str] = dict(comments or {})
        self._items_by_signal = {}
        for name in signal_names:
            status = (statuses or {}).get(name, "pending")
            self._status[name] = status
            item = QTreeWidgetItem()
            self._set_signal_cell(item, name, status)
            item.setData(0, Qt.ItemDataRole.UserRole, name)
            item.setForeground(0, QBrush(QColor(Qt.GlobalColor.white)))
            # Comments column
            comment = self._signal_comments.get(name, "")
            self._set_comment_cell(item, comment)
            for col in range(self._qc_col_offset, self._qc_col_offset + len(_QC_COLUMNS)):
                self._set_qc_cell(item, col, None)
            self._update_segment_cells_for_signal(name, item)
            self._tree.addTopLevelItem(item)
            self._items_by_signal[name] = item
        self._tree.blockSignals(False)
        self._tree.setVisible(bool(signal_names))
        self._empty_hint.setVisible(len(signal_names) == 0)
        self._qc_legend.setVisible(len(signal_names) > 0)
        self._update_heading()
        current = self._tree.currentItem()
        self._update_action_buttons(
            current.data(0, Qt.ItemDataRole.UserRole)
            if current is not None
            else None
        )

    def set_status(self, signal_name: str, status: str) -> None:
        """Update the review status of a single signal."""
        self._status[signal_name] = status
        item = self._items_by_signal.get(signal_name)
        if item is not None:
            self._set_signal_cell(item, signal_name, status)
            self._update_segment_cells_for_signal(signal_name, item)
        self._update_heading()
        current = self._tree.currentItem()
        current_signal = (
            current.data(0, Qt.ItemDataRole.UserRole)
            if current is not None
            else None
        )
        if current_signal == signal_name:
            self._update_action_buttons(signal_name)

    def set_signal_metadata(
        self, metadata: Dict[str, Dict[str, Any]] | None,
    ) -> None:
        """Update label metadata without rebuilding the QC columns."""
        self._signal_metadata = dict(metadata or {})
        for signal_name, item in self._items_by_signal.items():
            self._set_signal_cell(item, signal_name, self._status.get(signal_name, "pending"))

    def update_qc_flags(self, flags_per_signal: List[Dict[str, Any]]) -> None:
        """Update QC flag indicators for each signal row.

        Each dict should have:
            - ``"signal"``: str  (matching signal name)
            - one key per check with value ``"pass"``, ``"flagged"``,
              or ``"n/a"``
        """
        for entry in flags_per_signal:
            sig_name = entry.get("signal")
            if not isinstance(sig_name, str):
                continue
            item = self._items_by_signal.get(sig_name)
            if item is None:
                continue
            for col_idx, key in enumerate(_QC_KEYS):
                self._set_qc_cell(item, col_idx + self._qc_col_offset, entry.get(key))

    def _set_qc_cell(self, item: QTreeWidgetItem, col: int, value: str | None) -> None:
        if value == "pass":
            label, status, colour = "Pass", "Passed", _COLOR_PASS
        elif value == "flagged":
            label, status, colour = "Flag", "Flagged", _COLOR_FLAGGED
        elif value == "n/a":
            label, status, colour = "N/A", "Not applicable or unavailable", _COLOR_NA
        else:
            label, status, colour = "—", "No result available", _COLOR_NA
        tooltip = _QC_TOOLTIPS[col - self._qc_col_offset]
        check = tooltip.split(":", 1)[0]
        description = f"{check}: {status}"
        apply_tree_item_background(item, col, colour)
        item.setText(col, label)
        item.setTextAlignment(col, Qt.AlignmentFlag.AlignCenter)
        item.setToolTip(col, f"{tooltip}\n{status}")
        item.setData(col, Qt.ItemDataRole.AccessibleTextRole, description)

    def set_qc_status_message(
        self,
        message: str | None,
        *,
        warning: bool = False,
    ) -> None:
        text = str(message or "").strip()
        self._qc_status_label.setVisible(bool(text))
        self._qc_status_label.setText(text)
        colour = "#ffd166" if warning else "#c6c6c6"
        self._qc_status_label.setStyleSheet(
            f"color: {colour}; font-size: 11px; padding: 2px 4px;"
        )

    def clear_qc_flags(self) -> None:
        """Reset all QC flag indicators to the unevaluated state."""
        for item in self._items_by_signal.values():
            for col in range(self._qc_col_offset, self._qc_col_offset + len(_QC_COLUMNS)):
                self._set_qc_cell(item, col, None)

    def set_segment_review_context(
        self,
        segments: list[dict[str, Any]] | None,
        review_map: Dict[str, Dict[str, Any]] | None = None,
    ) -> None:
        """Show segment-scoped signal review statuses as compact columns."""
        current_item = self._tree.currentItem()
        current_signal = (
            current_item.data(0, Qt.ItemDataRole.UserRole)
            if current_item is not None
            else None
        )
        normalised: list[dict[str, Any]] = []
        for index, segment in enumerate(segments or []):
            if not isinstance(segment, dict):
                continue
            segment_id = str(segment.get("id", "") or "").strip()
            if not segment_id:
                continue
            normalised.append({
                "id": segment_id,
                "name": str(segment.get("name", "") or f"segment_{index + 1}"),
                "start_sec": segment.get("start_sec"),
                "stop_sec": segment.get("stop_sec"),
            })
        self._segment_review_segments = normalised
        self._segment_review_map = dict(review_map or {})
        self._configure_columns()
        for signal_name, item in self._items_by_signal.items():
            self._update_segment_cells_for_signal(signal_name, item)
        self._update_heading()
        if isinstance(current_signal, str) and current_signal in self._items_by_signal:
            self.select_signal_silent(current_signal)

    def get_status(self, signal_name: str) -> str:
        return self._status.get(signal_name, "pending")

    def get_all_statuses(self) -> Dict[str, str]:
        return dict(self._status)

    def select_signal(self, signal_name: str) -> None:
        """Programmatically select a signal in the list."""
        item = self._items_by_signal.get(signal_name)
        if item is not None:
            self._tree.clearSelection()
            self._tree.setCurrentItem(item)
            item.setSelected(True)
            self._tree.scrollToItem(
                item,
                QAbstractItemView.ScrollHint.PositionAtCenter,
            )

    def select_signal_silent(self, signal_name: str) -> None:
        """Select a signal without emitting ``signal_activated``.

        Use this when the caller will refresh the plot explicitly to
        avoid duplicate redraws.
        """
        item = self._items_by_signal.get(signal_name)
        if item is None:
            return
        if self._tree.currentItem() is item and item.isSelected():
            self._update_action_buttons(signal_name)
            return
        self._tree.blockSignals(True)
        try:
            self._tree.clearSelection()
            self._tree.setCurrentItem(item)
            item.setSelected(True)
            self._tree.scrollToItem(
                item,
                QAbstractItemView.ScrollHint.PositionAtCenter,
            )
        finally:
            self._tree.blockSignals(False)
        self._update_action_buttons(signal_name)

    def set_signal_comment(self, signal_name: str, comment: str) -> None:
        """Update the comment for a single signal and refresh the display."""
        self._signal_comments[signal_name] = comment
        item = self._items_by_signal.get(signal_name)
        if item is not None:
            self._set_comment_cell(item, comment)

    def get_signal_comment(self, signal_name: str) -> str:
        return self._signal_comments.get(signal_name, "")

    def get_all_comments(self) -> Dict[str, str]:
        """Return all non-empty signal comments."""
        return {k: v for k, v in self._signal_comments.items() if v}

    def get_column_widths(self) -> list[int]:
        """Return current column widths for persistence."""
        header = self._tree.header()
        return [header.sectionSize(i) for i in range(header.count())]

    def _column_ids(self) -> list[str]:
        segment_ids = [
            f"segment:{str(segment.get('id', '') or '').strip()}"
            for segment in self._segment_review_segments
        ]
        return _BASE_COLUMN_IDS + _QC_COLUMN_IDS + segment_ids

    def get_column_layout(self) -> dict[str, Any]:
        """Return column order and widths keyed by stable logical IDs."""
        header = self._tree.header()
        column_ids = self._column_ids()
        order: list[str] = []
        for visual_index in range(header.count()):
            logical_index = header.logicalIndex(visual_index)
            if 0 <= logical_index < len(column_ids):
                order.append(column_ids[logical_index])
        widths = {
            column_id: int(header.sectionSize(logical_index))
            for logical_index, column_id in enumerate(column_ids)
            if logical_index < header.count()
        }
        return {"version": 2, "order": order, "widths": widths}

    def _column_width_kind(self, column_id: str) -> str:
        if column_id == "signal":
            return "signal"
        if column_id == "comments":
            return "comments"
        if column_id.startswith("segment:"):
            return "segment"
        return "qc"

    def _normalise_column_width(self, column_id: str, width: int) -> int:
        kind = self._column_width_kind(column_id)
        return max(
            _MIN_COLUMN_WIDTHS[kind],
            min(_MAX_COLUMN_WIDTHS[kind], int(width)),
        )

    def set_column_layout(self, layout: dict[str, Any]) -> None:
        """Restore user column order and widths without changing logical data mapping."""
        if not isinstance(layout, dict):
            return
        header = self._tree.header()
        column_ids = self._column_ids()
        by_id = {column_id: idx for idx, column_id in enumerate(column_ids)}
        raw_order = layout.get("order", [])
        desired: list[str] = []
        seen: set[str] = set()
        if isinstance(raw_order, (list, tuple)):
            for value in raw_order:
                column_id = str(value or "")
                if column_id in by_id and column_id not in seen:
                    desired.append(column_id)
                    seen.add(column_id)
        desired.extend(column_id for column_id in column_ids if column_id not in seen)
        for visual_index, column_id in enumerate(desired):
            logical_index = by_id.get(column_id)
            if logical_index is None or logical_index >= header.count():
                continue
            current_visual = header.visualIndex(logical_index)
            if current_visual >= 0 and current_visual != visual_index:
                header.moveSection(current_visual, visual_index)

        widths = layout.get("widths", {})
        if isinstance(widths, dict):
            for column_id, width in widths.items():
                logical_index = by_id.get(str(column_id))
                if logical_index is None or logical_index >= header.count():
                    continue
                try:
                    width_int = int(width)
                except (TypeError, ValueError):
                    continue
                if width_int > 0:
                    self._tree.setColumnWidth(
                        logical_index,
                        self._normalise_column_width(str(column_id), width_int),
                    )

    def set_column_widths(self, widths: list[int]) -> None:
        """Restore column widths from saved state."""
        header = self._tree.header()
        column_ids = self._column_ids()
        for i, w in enumerate(widths):
            if i < header.count() and w > 0:
                header.setSectionResizeMode(i, QHeaderView.ResizeMode.Interactive)
                column_id = column_ids[i] if i < len(column_ids) else "qc"
                self._tree.setColumnWidth(
                    i,
                    self._normalise_column_width(column_id, int(w)),
                )

    def clear(self) -> None:
        self._tree.clear()
        self._signals.clear()
        self._duplicate_labels.clear()
        self._signal_metadata.clear()
        self._status.clear()
        self._signal_comments = {}
        self._items_by_signal.clear()
        self._segment_review_segments = []
        self._segment_review_map = {}
        self._configure_columns()
        self._heading.setText("Signals")
        self._progress_label.setText("")
        self._empty_hint.setVisible(True)
        self._tree.hide()
        self._qc_legend.setVisible(False)
        self.set_qc_status_message(None)
        self._update_action_buttons(None)

    # ── helpers ─────────────────────────────────────────────────────

    def _set_comment_cell(self, item: QTreeWidgetItem, comment: str) -> None:
        """Set the Comments column (col 1) display for a tree item."""
        text = (comment or "").strip()
        display = text.replace("\n", " ").replace("\r", "") if text else "Add note"
        item.setText(1, display)
        item.setForeground(1, QBrush(QColor("#999999")))
        hint = f"{text}\nPress F2 to edit." if text else "Add a comment (F2)"
        item.setToolTip(1, hint)
        item.setData(1, Qt.ItemDataRole.AccessibleTextRole, hint)

    def _set_signal_cell(self, item: QTreeWidgetItem, name: str, status: str) -> None:
        item.setText(0, self._format_label(name, status))
        description = f"{name}, {status}"
        item.setToolTip(0, description)
        item.setData(0, Qt.ItemDataRole.AccessibleTextRole, description)

    def _format_label(self, name: str, status: str) -> str:
        icon = _ICONS.get(status, _ICONS["pending"])
        metadata = self._signal_metadata.get(name, {})
        suffixes: list[str] = []

        kind = metadata.get("kind")
        if kind == "raw":
            suffixes.append("[RAW]")
        elif kind == "derived":
            source_display = str(metadata.get("derived_from_display", "")).strip()
            if source_display:
                suffixes.append(f"[derived <- {source_display}]")
            else:
                suffixes.append("[derived]")

        edit_count = int(metadata.get("tier1_edit_count", 0) or 0)
        if edit_count > 0:
            label = "edit" if edit_count == 1 else "edits"
            suffixes.append(f"[{edit_count} {label}]")

        suffix_text = ""
        if suffixes:
            suffix_text = " " + " ".join(suffixes)
        display = format_display_name(name)
        if display in self._duplicate_labels:
            display = name
        return f"{icon}  {display}{suffix_text}"

    def _segment_review_status(
        self,
        segment_id: str,
        signal_name: str,
    ) -> tuple[str, bool]:
        segment_reviews = self._segment_review_map.get(segment_id, {})
        if isinstance(segment_reviews, dict) and signal_name in segment_reviews:
            review = segment_reviews.get(signal_name)
            if isinstance(review, dict):
                status = str(review.get("status", "pending") or "pending")
            else:
                status = str(review or "pending")
            if status in _ICONS or status == "not_applicable":
                return status, True
        return self._status.get(signal_name, "pending"), False

    def _update_segment_cells_for_signal(
        self,
        signal_name: str,
        item: QTreeWidgetItem,
    ) -> None:
        for index, segment in enumerate(self._segment_review_segments):
            col = self._segment_col_offset + index
            segment_id = str(segment.get("id", "") or "")
            status, explicit = self._segment_review_status(segment_id, signal_name)
            icon = "n/a" if status == "not_applicable" else _ICONS.get(
                status,
                _ICONS["pending"],
            )
            label = f"{icon} {status.capitalize()}" if status in _ICONS else icon
            item.setText(col, label)
            item.setTextAlignment(col, Qt.AlignmentFlag.AlignCenter)
            colour = "#777777" if status == "not_applicable" else _COLOURS.get(
                status,
                _COLOURS["pending"],
            )
            item.setForeground(col, QBrush(QColor(colour)))
            source = "segment-specific" if explicit else "inherited from signal review"
            item.setData(col, Qt.ItemDataRole.AccessibleTextRole, f"{status}, {source}")
            item.setToolTip(
                col,
                tooltip_text(
                    f"{segment.get('name', 'segment')} · Review {status.replace('_', ' ')}",
                    f"This decision for {format_display_name(signal_name)} is "
                    f"{source}. The QC columns show the sample flags. Right-click the signal to "
                    "change segment-specific review.",
                ),
            )

    def _update_heading(self) -> None:
        total = len(self._signals)
        approved = sum(self._status.get(name) == "approved" for name in self._signals)
        rejected = sum(self._status.get(name) == "rejected" for name in self._signals)
        pending = total - approved - rejected
        self._heading.setText(f"Signals ({total})")
        progress = (
            f"{approved} approved \u00b7 {rejected} rejected \u00b7 {pending} pending"
        )
        if self._segment_review_segments and self._signals:
            counts = {
                "approved": 0,
                "rejected": 0,
                "pending": 0,
                "not_applicable": 0,
            }
            for signal_name in self._signals:
                for segment in self._segment_review_segments:
                    status, _explicit = self._segment_review_status(
                        str(segment.get("id", "") or ""),
                        signal_name,
                    )
                    counts[status if status in counts else "pending"] += 1
            progress += (
                " | segment cells: "
                f"{counts['approved']} approved \u00b7 "
                f"{counts['rejected']} rejected \u00b7 "
                f"{counts['pending']} pending"
            )
            if counts["not_applicable"]:
                progress += f" \u00b7 {counts['not_applicable']} n/a"
        self._progress_label.setText(progress)

    def _update_action_buttons(self, signal_name: str | None) -> None:
        self._btn_approve.setVisible(bool(self._signals))
        self._btn_reject.setVisible(bool(self._signals))
        if not signal_name:
            self._btn_approve.setEnabled(False)
            self._btn_reject.setEnabled(False)
            return
        status = self._status.get(signal_name, "pending")
        self._btn_approve.setEnabled(status != "approved")
        self._btn_reject.setEnabled(status != "rejected")
