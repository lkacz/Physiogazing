"""Interactive pre-save export preview dialog.

Shows a filterable table of the export data so the user can verify
the output before writing to disk.  Supports column group filtering,
free-text column/row search, and pinned key identifier columns.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from PySide6.QtCore import QSettings, QSignalBlocker, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text
from nova_desktop.color_contrast import (
    apply_table_item_background,
    install_contrast_aware_table_delegate,
    readable_foreground,
)
from nova_services.export_service import (
    describe_export_format_outcome,
    describe_export_save_mode,
    format_export_issue,
    normalise_export_issue_list,
    summarise_export_format_outcomes,
)

_MISSING_CELL_BG = QColor("#5b4b1f")
_MISSING_CELL_FG = readable_foreground(_MISSING_CELL_BG)
_MISSING_CELL_TEXT = "Missing"
_MISSING_CELL_MARKER = "supernova_missing_export_value"
_MISSING_CELL_TOOLTIP = (
    "Export value is empty or missing. The preview labels it as Missing; "
    "the written export cell remains empty/missing unless the selected file "
    "format uses its own missing-value representation."
)
_ISSUE_WARN_BG = QColor(254, 240, 138)
_ISSUE_ERROR_BG = QColor(254, 202, 202)
_ISSUE_INFO_BG = QColor(191, 219, 254)
_SPLITTER_SETTINGS_KEY = "dialogs/export_preview/vertical_splitter_state"
_ISSUE_STANDARD_KEYS = {"severity", "category", "message", "session_key", "artifact"}


def _format_issue_detail_value(value: Any) -> str:
    if isinstance(value, dict):
        simple_pairs = []
        for key, item in value.items():
            if isinstance(item, (dict, list, tuple, set)):
                simple_pairs = []
                break
            simple_pairs.append(f"{key}: {item}")
        if simple_pairs:
            return "\n".join(simple_pairs)
    if isinstance(value, (list, tuple, set)):
        return "\n".join(str(item) for item in value)
    try:
        return json.dumps(value, indent=2, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _issue_detail_rows(issue: dict[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for key in ("severity", "category", "session_key", "artifact", "message"):
        value = issue.get(key)
        if value in (None, ""):
            continue
        rows.append((key.replace("_", " ").title(), str(value)))
    for key in sorted(k for k in issue if k not in _ISSUE_STANDARD_KEYS):
        rows.append(
            (key.replace("_", " ").title(), _format_issue_detail_value(issue[key]))
        )
    return rows


class _ExportIssueDetailsDialog(QDialog):
    """Read-only drill-down for one structured export issue."""

    def __init__(self, issue: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._issue = dict(issue)
        severity = str(issue.get("severity", "warning")).upper()
        category = str(issue.get("category", "export"))
        self.setWindowTitle(f"Export {severity.title()} Details")
        self.resize(720, 520)

        root = QVBoxLayout(self)

        title = QLabel(f"{severity} - {category}", self)
        title.setWordWrap(True)
        root.addWidget(title)

        message = QLabel(str(issue.get("message", "")), self)
        message.setWordWrap(True)
        root.addWidget(message)

        self._details_table = QTableWidget(self)
        self._details_table.setColumnCount(2)
        self._details_table.setHorizontalHeaderLabels(["Field", "Detail"])
        self._details_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._details_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._details_table.verticalHeader().setVisible(False)
        self._details_table.horizontalHeader().setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self._details_table.horizontalHeader().setSectionResizeMode(
            1,
            QHeaderView.ResizeMode.Stretch,
        )
        rows = _issue_detail_rows(issue)
        self._details_table.setRowCount(len(rows))
        for row_index, (field, detail) in enumerate(rows):
            self._details_table.setItem(row_index, 0, QTableWidgetItem(field))
            detail_item = QTableWidgetItem(detail)
            detail_item.setToolTip(detail)
            self._details_table.setItem(row_index, 1, detail_item)
        self._details_table.resizeRowsToContents()
        root.addWidget(self._details_table, stretch=2)

        root.addWidget(QLabel("Raw issue payload", self))
        self._raw_box = QPlainTextEdit(self)
        self._raw_box.setReadOnly(True)
        self._raw_box.setPlainText(
            json.dumps(issue, indent=2, sort_keys=True, default=str)
        )
        root.addWidget(self._raw_box, stretch=1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close,
            parent=self,
        )
        self._copy_button = buttons.addButton(
            "Copy Details",
            QDialogButtonBox.ButtonRole.ActionRole,
        )
        self._copy_button.clicked.connect(self.copy_details_to_clipboard)
        apply_tooltip(
            self._copy_button,
            "Copy these export issue details",
            "Copies the field table and raw issue payload so you can paste the exact warning details into notes or support requests.",
        )
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def details_text(self) -> str:
        parts = []
        for field, detail in _issue_detail_rows(self._issue):
            parts.append(f"{field}: {detail}")
        parts.append(self._raw_box.toPlainText())
        return "\n".join(parts)

    def copy_details_to_clipboard(self) -> None:
        QApplication.clipboard().setText(self.details_text())


class ExportPreviewDialog(QDialog):
    """Preview export table rows/columns and confirm save."""

    _KEY_COLUMNS = {
        "participant_id",
        "measurement_date",
        "measurement_id",
        "session_key",
        "source_filename",
    }
    _QC_COLUMN_PREFIXES = (
        "qc_",
        "signal_source_",
    )
    _QC_COLUMN_SUFFIXES = (
        "_review_status",
        "_qc",
        "_gate",
        "_approval",
        "_excluded",
    )
    _QC_COLUMN_EXACT = {
        "analysis_mode",
        "analysis_fingerprint",
        "review_status",
    }

    def __init__(self, parent=None, *, read_only: bool = False) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Preview")
        self.resize(980, 620)
        self._preview_frame = pd.DataFrame()
        self._main_key_column_indices: list[int] = []
        self._syncing_scroll = False
        self._read_only = read_only
        self._save_button = None
        self._issue_entries: list[dict[str, Any]] = []

        root = QVBoxLayout(self)

        # Summary row
        self._summary_label = QLabel(self)
        self._summary_label.setWordWrap(True)
        root.addWidget(self._summary_label)

        self._content_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._content_splitter.setChildrenCollapsible(False)
        root.addWidget(self._content_splitter, stretch=1)

        # Warnings
        warnings_panel = QWidget(self)
        warnings_layout = QVBoxLayout(warnings_panel)
        warnings_layout.setContentsMargins(0, 0, 0, 0)
        warnings_layout.setSpacing(4)
        self._warning_label = QLabel(self)
        self._warning_label.setWordWrap(True)
        warnings_layout.addWidget(self._warning_label)

        self._warning_hint_label = QLabel(self)
        self._warning_hint_label.setWordWrap(True)
        self._warning_hint_label.setVisible(False)
        warnings_layout.addWidget(self._warning_hint_label)

        self._issues_table = QTableWidget(self)
        self._issues_table.setColumnCount(5)
        self._issues_table.setHorizontalHeaderLabels(
            ["Severity", "Category", "Scope", "Message", ""]
        )
        self._issues_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._issues_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._issues_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self._issues_table.verticalHeader().setVisible(False)
        self._issues_table.horizontalHeader().setStretchLastSection(False)
        self._issues_table.horizontalHeader().setSectionResizeMode(
            3,
            QHeaderView.ResizeMode.Stretch,
        )
        install_contrast_aware_table_delegate(self._issues_table)
        self._issues_table.cellDoubleClicked.connect(
            lambda row, _column: self._show_issue_details(row)
        )
        self._issues_table.setVisible(False)
        warnings_layout.addWidget(self._issues_table, stretch=1)

        self._warnings_box = QPlainTextEdit(self)
        self._warnings_box.setReadOnly(True)
        self._warnings_box.setMaximumBlockCount(5000)
        self._warnings_box.setVisible(False)
        warnings_layout.addWidget(self._warnings_box, stretch=1)
        self._content_splitter.addWidget(warnings_panel)

        outcomes_panel = QWidget(self)
        outcomes_layout = QVBoxLayout(outcomes_panel)
        outcomes_layout.setContentsMargins(0, 0, 0, 0)
        outcomes_layout.setSpacing(4)
        self._format_outcomes_label = QLabel(self)
        self._format_outcomes_label.setWordWrap(True)
        self._format_outcomes_label.setVisible(False)
        outcomes_layout.addWidget(self._format_outcomes_label)

        self._format_outcomes_box = QPlainTextEdit(self)
        self._format_outcomes_box.setReadOnly(True)
        self._format_outcomes_box.setMaximumBlockCount(5000)
        self._format_outcomes_box.setVisible(False)
        outcomes_layout.addWidget(self._format_outcomes_box, stretch=1)
        self._content_splitter.addWidget(outcomes_panel)

        preview_panel = QWidget(self)
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(4)

        # Column filter row
        filter_row = QHBoxLayout()

        filter_row.addWidget(QLabel("Column group:", self))
        self._group_combo = QComboBox(self)
        self._group_combo.addItem("All columns", userData="all")
        self._group_combo.addItem("Key identifiers", userData="key")
        self._group_combo.addItem("Cleaned metrics", userData="cleaned")
        self._group_combo.addItem("Raw metrics", userData="raw")
        self._group_combo.addItem("QC and review", userData="qc")
        self._group_combo.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self._group_combo)

        self._filter_input = QLineEdit(self)
        self._filter_input.setPlaceholderText("Type to filter columns...")
        self._filter_input.textChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self._filter_input, stretch=1)
        preview_layout.addLayout(filter_row)

        # Row search row
        row_filter_row = QHBoxLayout()
        row_filter_row.addWidget(QLabel("Row search:", self))
        self._row_filter_input = QLineEdit(self)
        self._row_filter_input.setPlaceholderText("Type to filter rows by value...")
        self._row_filter_input.textChanged.connect(self._on_filter_changed)
        row_filter_row.addWidget(self._row_filter_input, stretch=1)
        preview_layout.addLayout(row_filter_row)

        # Filter hint
        self._filter_hint_label = QLabel(self)
        self._filter_hint_label.setWordWrap(True)
        preview_layout.addWidget(self._filter_hint_label)

        # Tables: pinned key table + main scrollable table
        table_row = QHBoxLayout()

        self._key_table = QTableWidget(self)
        self._key_table.setAlternatingRowColors(True)
        self._key_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._key_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._key_table.verticalHeader().setVisible(False)
        self._key_table.horizontalHeader().setStretchLastSection(False)
        install_contrast_aware_table_delegate(self._key_table)
        self._key_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._key_table.hide()
        table_row.addWidget(self._key_table, stretch=0)

        self._table = QTableWidget(self)
        self._table.setAlternatingRowColors(True)
        self._table.setSortingEnabled(True)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setStretchLastSection(False)
        install_contrast_aware_table_delegate(self._table)
        self._table.horizontalHeader().sortIndicatorChanged.connect(
            self._on_main_sort_changed
        )
        table_row.addWidget(self._table, stretch=1)

        # Synchronise vertical scrolling between key and main tables
        self._table.verticalScrollBar().valueChanged.connect(
            self._on_main_scroll_changed
        )
        self._key_table.verticalScrollBar().valueChanged.connect(
            self._on_key_scroll_changed
        )

        preview_layout.addLayout(table_row, stretch=1)

        # Footnote
        self._footnote_label = QLabel(self)
        self._footnote_label.setWordWrap(True)
        preview_layout.addWidget(self._footnote_label)
        self._content_splitter.addWidget(preview_panel)
        self._content_splitter.setStretchFactor(0, 1)
        self._content_splitter.setStretchFactor(1, 1)
        self._content_splitter.setStretchFactor(2, 6)
        self._content_splitter.setSizes([95, 95, 430])
        self._restore_splitter_state()

        # Buttons
        if self._read_only:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Close,
                parent=self,
            )
            buttons.rejected.connect(self.reject)
        else:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Save
                | QDialogButtonBox.StandardButton.Cancel,
                parent=self,
            )
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            self._save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
            if self._save_button is not None:
                self._save_button.setText("Save Export")
                fit_button_to_text(
                    self._save_button,
                    text_options=(
                        "Save Diagnostic Artifacts",
                        "Save Issue Report",
                        "Save With Issue Rows",
                        "Save Valid Rows",
                    ),
                )
        root.addWidget(buttons)

        self._apply_tooltips()

    def _restore_splitter_state(self) -> None:
        settings = QSettings()
        raw = settings.value(_SPLITTER_SETTINGS_KEY)
        if raw:
            try:
                self._content_splitter.restoreState(raw)
            except TypeError:
                pass

    def _save_splitter_state(self) -> None:
        QSettings().setValue(
            _SPLITTER_SETTINGS_KEY,
            self._content_splitter.saveState(),
        )

    def done(self, result: int) -> None:
        self._save_splitter_state()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_splitter_state()
        super().closeEvent(event)

    def _apply_tooltips(self) -> None:
        apply_tooltip(self._summary_label, "Shows the row count, column count, and delimiter of the export")
        apply_tooltip(self._warning_label, "Shows the number of export warnings (if any)")
        apply_tooltip(
            self._issues_table,
            "Lists export warnings with drill-down details",
            "Double-click a warning, or click Details, to inspect affected columns, signals, counts, and the raw issue payload.",
        )
        apply_tooltip(
            self._format_outcomes_box,
            "Shows the predicted outcome for each selected export format before files are written",
        )
        apply_tooltip(self._group_combo, "Filter columns by category",
                      "Key identifiers: participant, session, date. "
                      "Cleaned metrics: post-detection statistics. "
                      "Raw metrics: uncleaned statistics. "
                      "QC and review: quality flags and approval status.")
        apply_tooltip(self._filter_input, "Filter columns by typing part of a column name")
        apply_tooltip(self._row_filter_input, "Filter rows by typing part of a cell value")
        apply_tooltip(self._key_table, "Shows pinned key identifier columns (participant, session, date)",
                      "These columns stay visible while you scroll the main table.")
        apply_tooltip(
            self._table,
            "Shows the full export data preview",
            "Click column headers to sort. Cells labelled Missing identify empty or missing export values.",
        )

    # ── public API ────────────────────────────────────────────────

    def set_preview(
        self,
        *,
        frame: pd.DataFrame,
        delimiter: str = ",",
        total_rows: int | None = None,
        total_cols: int | None = None,
        warnings: list[Any] | None = None,
        issues: list[Any] | None = None,
        format_outcomes: list[Any] | None = None,
        preview_mode: str | None = None,
        save_mode: str | None = None,
        issue_row_count: int | None = None,
        issue_only_report: bool = False,
        blocked: bool = False,
    ) -> None:
        """Populate summary, warning panel, and preview table."""
        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame()

        rows = total_rows if total_rows is not None else len(frame.index)
        cols = total_cols if total_cols is not None else len(frame.columns)
        summary_parts = [
            f"Rows: {rows}",
            f"Columns: {cols}",
            f"Delimiter: {delimiter or ','}",
        ]
        if preview_mode:
            summary_parts.append(f"Preview mode: {preview_mode}")
        else:
            if blocked:
                save_mode_label = "Blocked diagnostic artifacts"
            else:
                save_mode_label = describe_export_save_mode(
                    save_mode=save_mode,
                    issue_row_count=issue_row_count,
                    issue_only_report=issue_only_report,
                )
            if save_mode_label:
                summary_parts.append(f"Save mode: {save_mode_label}")
        if issue_row_count:
            summary_parts.append(f"Issue rows: {issue_row_count}")
        self._summary_label.setText(" | ".join(summary_parts))
        self._update_save_button_text(
            save_mode=save_mode,
            issue_row_count=issue_row_count,
            issue_only_report=issue_only_report,
            blocked=blocked,
        )

        issue_entries = normalise_export_issue_list(issues)
        warning_lines = [
            line for line in (format_export_issue(issue) for issue in issue_entries) if line
        ]
        if not warning_lines:
            warning_lines = [
                str(w).strip() for w in (warnings or []) if str(w).strip()
            ]
            issue_entries = normalise_export_issue_list(warning_lines)
        if warning_lines:
            self._warning_label.setText(f"Warnings: {len(warning_lines)}")
            self._set_warning_issues(issue_entries, warning_lines)
        else:
            self._warning_label.setText("Warnings: none")
            self._set_warning_issues([], [])

        outcome_lines: list[str] = []
        for outcome in format_outcomes or []:
            display = describe_export_format_outcome(outcome, predicted=True)
            if display is None:
                continue
            label, value = display
            outcome_lines.append(f"- {label.replace('Format: ', '')}: {value}")
        if outcome_lines:
            outcomes_summary = summarise_export_format_outcomes(format_outcomes)
            if outcomes_summary:
                self._format_outcomes_label.setText(
                    f"Predicted format outcomes: {outcomes_summary}"
                )
            else:
                self._format_outcomes_label.setText("Predicted format outcomes:")
            self._format_outcomes_label.setVisible(True)
            self._format_outcomes_box.setPlainText("\n".join(outcome_lines))
            self._format_outcomes_box.setVisible(True)
        else:
            self._format_outcomes_label.setText("")
            self._format_outcomes_label.setVisible(False)
            self._format_outcomes_box.setPlainText("")
            self._format_outcomes_box.setVisible(False)

        self._preview_frame = frame

        # Reset filters
        self._group_combo.blockSignals(True)
        self._group_combo.setCurrentIndex(0)
        self._group_combo.blockSignals(False)
        self._filter_input.blockSignals(True)
        self._filter_input.setText("")
        self._filter_input.blockSignals(False)
        self._row_filter_input.blockSignals(True)
        self._row_filter_input.setText("")
        self._row_filter_input.blockSignals(False)

        self._render_table(columns=self._resolve_visible_columns())

        if rows > len(frame.index) or cols > len(frame.columns):
            extra_rows = max(0, rows - len(frame.index))
            extra_cols = max(0, cols - len(frame.columns))
            parts = []
            if extra_rows > 0:
                parts.append(f"+{extra_rows} more row(s)")
            if extra_cols > 0:
                parts.append(f"+{extra_cols} more column(s)")
            self._footnote_label.setText(
                "Preview truncated: " + ", ".join(parts) + "."
            )
        else:
            self._footnote_label.setText("Preview shows full exported table.")

    def summary_text(self) -> str:
        return self._summary_label.text()

    def save_button_text(self) -> str | None:
        if self._save_button is None:
            return None
        return self._save_button.text()

    def _update_save_button_text(
        self,
        *,
        save_mode: str | None,
        issue_row_count: int | None,
        issue_only_report: bool,
        blocked: bool,
    ) -> None:
        if self._save_button is None:
            return
        if blocked:
            self._save_button.setText("Save Diagnostic Artifacts")
            return
        mode = str(save_mode or "").strip().lower()
        if issue_only_report or mode == "save_issue_report_only":
            self._save_button.setText("Save Issue Report")
            return
        if mode in {"include_issue_row", "include_issue_rows"} or bool(issue_row_count):
            self._save_button.setText("Save With Issue Rows")
            return
        if mode == "save_valid_rows_only":
            self._save_button.setText("Save Valid Rows")
            return
        self._save_button.setText("Save Export")

    def _set_warning_issues(
        self,
        issue_entries: list[dict[str, Any]],
        warning_lines: list[str],
    ) -> None:
        self._issue_entries = list(issue_entries)
        self._warnings_box.setPlainText(
            "\n".join(f"- {line}" for line in warning_lines)
        )
        # Keep the plain text populated for copy/search/debug tooling, but show
        # the structured table as the primary UI when warning issues exist.
        self._warnings_box.setVisible(False)

        if not self._issue_entries:
            self._warning_hint_label.setText("")
            self._warning_hint_label.setVisible(False)
            self._issues_table.clearContents()
            self._issues_table.setRowCount(0)
            self._issues_table.setVisible(False)
            return

        self._warning_hint_label.setText(
            "Double-click a warning or choose Details to inspect affected columns, "
            "signals, and counts."
        )
        self._warning_hint_label.setVisible(True)
        self._issues_table.setRowCount(len(self._issue_entries))
        for row_index, issue in enumerate(self._issue_entries):
            severity = str(issue.get("severity", "warning")).upper()
            category = str(issue.get("category", "export"))
            scope = self._issue_scope_text(issue)
            message = str(issue.get("message", ""))

            for column_index, text in enumerate((severity, category, scope, message)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if column_index == 0:
                    self._style_issue_severity_item(item, severity)
                self._issues_table.setItem(row_index, column_index, item)

            button = QPushButton("Details", self._issues_table)
            fit_button_to_text(button, text_options=("Details",))
            button.clicked.connect(
                lambda _checked=False, row=row_index: self._show_issue_details(row)
            )
            self._issues_table.setCellWidget(row_index, 4, button)

        self._issues_table.resizeColumnsToContents()
        self._issues_table.resizeRowsToContents()
        self._issues_table.setVisible(True)

    @staticmethod
    def _issue_scope_text(issue: dict[str, Any]) -> str:
        parts = []
        if issue.get("session_key"):
            parts.append(str(issue["session_key"]))
        if issue.get("artifact"):
            parts.append(str(issue["artifact"]))
        return ", ".join(parts)

    @staticmethod
    def _style_issue_severity_item(item: QTableWidgetItem, severity: str) -> None:
        if severity in {"WARN", "WARNING"}:
            apply_table_item_background(item, _ISSUE_WARN_BG)
        elif severity in {"ERROR", "BLOCKED"}:
            apply_table_item_background(item, _ISSUE_ERROR_BG)
        else:
            apply_table_item_background(item, _ISSUE_INFO_BG)

    def _make_issue_details_dialog(
        self,
        row: int,
    ) -> _ExportIssueDetailsDialog | None:
        if row < 0 or row >= len(self._issue_entries):
            return None
        return _ExportIssueDetailsDialog(self._issue_entries[row], parent=self)

    def _show_issue_details(self, row: int) -> None:
        dialog = self._make_issue_details_dialog(row)
        if dialog is None:
            return
        dialog.exec()

    # ── filtering ─────────────────────────────────────────────────

    def _on_filter_changed(self, _: object = None) -> None:
        self._render_table(columns=self._resolve_visible_columns())

    def _resolve_visible_columns(self) -> list[str]:
        columns = [str(c) for c in list(self._preview_frame.columns)]
        if not columns:
            return []

        key_columns = [
            n for n in columns if n.strip().lower() in self._KEY_COLUMNS
        ]
        group = str(self._group_combo.currentData() or "all").strip().lower()

        def _is_raw(name: str) -> bool:
            return name.strip().lower().startswith("raw_")

        def _is_qc(name: str) -> bool:
            low = name.strip().lower()
            if low in self._QC_COLUMN_EXACT:
                return True
            if any(low.startswith(p) for p in self._QC_COLUMN_PREFIXES):
                return True
            if any(low.endswith(s) for s in self._QC_COLUMN_SUFFIXES):
                return True
            return False

        if group == "key":
            grouped = key_columns
        elif group == "raw":
            grouped = key_columns + [
                n for n in columns if _is_raw(n) and n not in key_columns
            ]
        elif group == "cleaned":
            grouped = key_columns + [
                n
                for n in columns
                if n not in key_columns and not _is_raw(n) and not _is_qc(n)
            ]
        elif group == "qc":
            grouped = key_columns + [
                n for n in columns if _is_qc(n) and n not in key_columns
            ]
        else:
            grouped = columns

        query = self._filter_input.text().strip().lower()
        if not query:
            return grouped
        return [
            n
            for n in grouped
            if query in n.strip().lower() or n.strip().lower() in self._KEY_COLUMNS
        ]

    def _resolve_visible_row_positions(
        self, *, columns: list[str]
    ) -> list[int]:
        preview = self._preview_frame
        total = len(preview.index)
        if total <= 0:
            return []
        query = self._row_filter_input.text().strip().lower()
        if not query:
            return list(range(total))

        search_cols = columns or [str(c) for c in list(preview.columns)]
        matched: list[int] = []
        for pos in range(total):
            row = preview.iloc[pos]
            for col in search_cols:
                val = row.get(col)
                try:
                    if bool(pd.isna(val)):
                        continue
                except (ValueError, TypeError):
                    pass
                if query in str(val).strip().lower():
                    matched.append(pos)
                    break
        return matched

    # ── table rendering ───────────────────────────────────────────

    def _render_table(self, *, columns: list[str]) -> None:
        preview = self._preview_frame
        total_rows = len(preview.index)
        total_columns = len(preview.columns)
        row_positions = self._resolve_visible_row_positions(columns=columns)
        self._main_key_column_indices = []

        self._table.setSortingEnabled(False)
        self._key_table.clear()
        self._key_table.setColumnCount(0)
        self._key_table.setRowCount(0)
        self._key_table.hide()
        self._table.clear()

        if preview.empty:
            self._table.setColumnCount(1)
            self._table.setHorizontalHeaderLabels(["Preview"])
            self._table.setRowCount(1)
            self._table.setItem(0, 0, QTableWidgetItem("(export table is empty)"))
            visible_columns = 0
            visible_rows = 0
        elif not columns:
            self._table.setColumnCount(1)
            self._table.setHorizontalHeaderLabels(["Preview"])
            self._table.setRowCount(1)
            self._table.setItem(0, 0, QTableWidgetItem("No columns match filter."))
            visible_columns = 0
            visible_rows = 0
        else:
            key_columns = [
                n for n in columns if n.strip().lower() in self._KEY_COLUMNS
            ]
            non_key_exist = any(c not in key_columns for c in columns)
            visible_rows = len(row_positions)

            # Pinned key columns panel (skip when all visible columns are keys)
            if key_columns and non_key_exist:
                self._key_table.setColumnCount(len(key_columns))
                self._key_table.setHorizontalHeaderLabels(key_columns)
                self._key_table.setRowCount(visible_rows)
                for ri, pos in enumerate(row_positions):
                    row = preview.iloc[pos]
                    for ci, col in enumerate(key_columns):
                        item = self._make_item(row.get(col))
                        self._key_table.setItem(ri, ci, item)
                self._key_table.resizeColumnsToContents()
                self._key_table.show()

            # Main table (all columns, key ones hidden)
            self._table.setColumnCount(len(columns))
            self._table.setHorizontalHeaderLabels(columns)
            self._table.setRowCount(visible_rows)
            for ri, pos in enumerate(row_positions):
                row = preview.iloc[pos]
                for ci, col in enumerate(columns):
                    item = self._make_item(row.get(col))
                    self._table.setItem(ri, ci, item)

            # Hide key columns in main table only when there are
            # non-key columns to show; otherwise the main table is empty.
            for ci, col in enumerate(columns):
                if col in key_columns and non_key_exist:
                    self._table.setColumnHidden(ci, True)
                    self._main_key_column_indices.append(ci)
                else:
                    self._table.setColumnHidden(ci, False)

            self._table.resizeColumnsToContents()
            self._sync_key_rows()
            visible_columns = len(columns) - len(self._main_key_column_indices)

        self._table.setSortingEnabled(True)
        self._update_filter_hint(
            total_rows=total_rows,
            total_columns=total_columns,
            visible_rows=visible_rows if columns else 0,
            visible_columns=visible_columns,
        )

    def _update_filter_hint(
        self,
        *,
        total_rows: int,
        total_columns: int,
        visible_rows: int,
        visible_columns: int,
    ) -> None:
        if total_rows <= 0 or total_columns <= 0:
            self._filter_hint_label.setText("")
            return
        col_filter = self._filter_input.text().strip()
        row_filter = self._row_filter_input.text().strip()
        group_data = str(self._group_combo.currentData() or "all")
        if not col_filter and not row_filter and group_data == "all":
            self._filter_hint_label.setText(
                f"Showing all rows ({total_rows}) and all columns ({total_columns})."
            )
            return
        group_text = self._group_combo.currentText() or "All columns"
        parts = [f"group: {group_text}"]
        if col_filter:
            parts.append(f"column filter: {col_filter}")
        if row_filter:
            parts.append(f"row search: {row_filter}")
        self._filter_hint_label.setText(
            f"Showing {visible_rows} of {total_rows} rows and "
            f"{visible_columns} of {total_columns} columns "
            f"({'; '.join(parts)})."
        )

    @staticmethod
    def _style_missing_item(item: QTableWidgetItem) -> None:
        item.setData(Qt.ItemDataRole.UserRole, _MISSING_CELL_MARKER)
        item.setToolTip(_MISSING_CELL_TOOLTIP)
        item.setTextAlignment(
            Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter
        )
        apply_table_item_background(
            item,
            _MISSING_CELL_BG,
            foreground=_MISSING_CELL_FG,
        )

    @staticmethod
    def _make_item(raw_value: object) -> QTableWidgetItem:
        try:
            is_na = bool(pd.isna(raw_value))
        except (ValueError, TypeError):
            is_na = False
        if is_na:
            text = _MISSING_CELL_TEXT
            empty = True
        else:
            text = str(raw_value)
            empty = not text.strip() or text.strip().lower() in {
                "nan", "none", "null", "na",
            }
            if empty:
                text = _MISSING_CELL_TEXT
        item = QTableWidgetItem(text)
        if empty:
            ExportPreviewDialog._style_missing_item(item)
        return item

    # ── key table sync ────────────────────────────────────────────

    def _sync_key_rows(self) -> None:
        if not self._main_key_column_indices or self._key_table.isHidden():
            return
        row_count = self._table.rowCount()
        self._key_table.setRowCount(row_count)
        blocker = QSignalBlocker(self._key_table)
        for ri in range(row_count):
            for pi, si in enumerate(self._main_key_column_indices):
                src = self._table.item(ri, si)
                text = src.text() if src else ""
                item = QTableWidgetItem(text)
                if (
                    src is not None
                    and src.data(Qt.ItemDataRole.UserRole) == _MISSING_CELL_MARKER
                ):
                    ExportPreviewDialog._style_missing_item(item)
                elif not text.strip() or text.strip().lower() in {
                    "nan", "none", "null", "na",
                }:
                    item.setText(_MISSING_CELL_TEXT)
                    ExportPreviewDialog._style_missing_item(item)
                self._key_table.setItem(ri, pi, item)
            self._key_table.setRowHeight(ri, self._table.rowHeight(ri))
        del blocker
        self._key_table.resizeColumnsToContents()
        self._key_table.verticalScrollBar().setValue(
            self._table.verticalScrollBar().value()
        )

    def _on_main_sort_changed(self, _i: int, _o: Qt.SortOrder) -> None:
        QTimer.singleShot(0, self._sync_key_rows)

    def _on_main_scroll_changed(self, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self._key_table.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False

    def _on_key_scroll_changed(self, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            self._table.verticalScrollBar().setValue(value)
        finally:
            self._syncing_scroll = False
