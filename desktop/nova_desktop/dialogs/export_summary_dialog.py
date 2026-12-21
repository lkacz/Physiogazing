"""Post-export summary dialog.

Shows row count, any warnings, written file paths, and an optional
data hash. Simplified version of the legacy ExportReportDialog -
informational only (no gate / blocking logic).
"""

from __future__ import annotations

from typing import Any, Dict

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from nova_desktop.tooltips import apply_tooltip
from nova_desktop.color_contrast import (
    apply_table_item_background,
    install_contrast_aware_table_delegate,
    readable_foreground,
)
from nova_services.export_service import (
    describe_export_format_outcome,
    describe_export_save_mode,
    normalise_export_issue_list,
    summarise_export_format_outcomes,
)

_ISSUE_WARN_BG = QColor(254, 240, 138)
_ISSUE_ERROR_BG = QColor(254, 202, 202)
_ISSUE_OK_BG = QColor(187, 247, 208)
_ISSUE_LIGHT_FG = readable_foreground(_ISSUE_WARN_BG)


class ExportSummaryDialog(QDialog):
    """Read-only post-export summary report."""

    chat_export_requested = Signal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Summary")
        self.resize(720, 420)
        self._export_result: Dict[str, Any] = {}

        root = QVBoxLayout(self)

        self._status_label = QLabel(self)
        self._status_label.setWordWrap(True)
        root.addWidget(self._status_label)

        tables_row = QHBoxLayout()

        self._summary_table = QTableWidget(self)
        self._summary_table.setColumnCount(2)
        self._summary_table.setHorizontalHeaderLabels(["Metric", "Value"])
        self._summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._summary_table.verticalHeader().setVisible(False)
        self._summary_table.horizontalHeader().setStretchLastSection(True)
        install_contrast_aware_table_delegate(self._summary_table)
        tables_row.addWidget(self._summary_table, stretch=2)

        self._issues_table = QTableWidget(self)
        self._issues_table.setColumnCount(3)
        self._issues_table.setHorizontalHeaderLabels(
            ["Severity", "Category", "Message"]
        )
        self._issues_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._issues_table.verticalHeader().setVisible(False)
        self._issues_table.horizontalHeader().setStretchLastSection(True)
        install_contrast_aware_table_delegate(self._issues_table)
        tables_row.addWidget(self._issues_table, stretch=3)

        root.addLayout(tables_row, stretch=1)

        btn_layout = QHBoxLayout()
        self._btn_ai_help = QPushButton("Review with AI...")
        self._btn_ai_help.setToolTip(
            "Open AI Chat to review and discuss your export results"
        )
        self._btn_ai_help.setStyleSheet(
            "QPushButton { color: #4a9eff; border: 1px solid #4a9eff; "
            "border-radius: 4px; padding: 4px 12px; } "
            "QPushButton:hover { background: rgba(74,158,255,0.15); }"
        )
        self._btn_ai_help.clicked.connect(self._on_chat_export)
        btn_layout.addWidget(self._btn_ai_help)
        btn_layout.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        btn_layout.addWidget(buttons)
        root.addLayout(btn_layout)

        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        apply_tooltip(
            self._status_label,
            "Shows whether the export completed successfully or with warnings",
        )
        apply_tooltip(
            self._summary_table,
            "Lists export metrics: file count, row count, data hash, manifest, run bundle, and written file paths",
        )
        apply_tooltip(
            self._issues_table,
            "Lists any warnings or issues encountered during export",
            "Green rows indicate no problems. Yellow rows indicate warnings that may need attention.",
        )

    def set_report(
        self,
        *,
        written_paths: list[str],
        row_count: int = 0,
        session_count: int | None = None,
        scope_label: str | None = None,
        is_batch_scope: bool | None = None,
        warnings: list[str] | None = None,
        issues: list[Any] | None = None,
        format_outcomes: list[Any] | None = None,
        save_mode: str | None = None,
        issue_row_count: int | None = None,
        issue_only_report: bool = False,
        blocked: bool = False,
        data_hash: str | None = None,
        manifest_path: str | None = None,
        bundle_path: str | None = None,
    ) -> None:
        """Populate the summary from export results."""
        issue_entries = normalise_export_issue_list(issues)
        if not issue_entries:
            issue_entries = normalise_export_issue_list(warnings)
        has_error = any(
            str(issue.get("severity", "")).lower() == "error"
            for issue in issue_entries
        )
        ok = len(issue_entries) == 0 and not blocked

        status = (
            "BLOCKED"
            if blocked
            else ("ERRORS" if has_error else ("OK" if ok else "WARNINGS"))
        )
        files_text = f"{len(written_paths)} file(s)"
        save_mode_label = describe_export_save_mode(
            save_mode=save_mode,
            issue_row_count=issue_row_count,
            issue_only_report=issue_only_report,
        )
        if is_batch_scope is None:
            is_batch = bool(scope_label) and str(scope_label).strip().lower() != "current session"
        else:
            is_batch = bool(is_batch_scope)
        if blocked:
            if is_batch:
                self._status_label.setText(
                    f"[{status}] Batch export blocked - {files_text}"
                )
            else:
                self._status_label.setText(
                    f"[{status}] Export blocked - {files_text}"
                )
        elif has_error:
            if is_batch:
                self._status_label.setText(
                    f"[{status}] Batch export failed validation - {files_text}"
                )
            else:
                self._status_label.setText(
                    f"[{status}] Export failed validation - {files_text}"
                )
        elif issue_only_report:
            if is_batch:
                self._status_label.setText(
                    f"[{status}] Batch issue report saved - {files_text}"
                )
            else:
                self._status_label.setText(
                    f"[{status}] Issue report saved - {files_text}"
                )
        elif save_mode_label and "issue row" in save_mode_label.lower():
            if is_batch:
                self._status_label.setText(
                    f"[{status}] Batch export complete with issue rows - {files_text}"
                )
            else:
                self._status_label.setText(
                    f"[{status}] Export complete with issue rows - {files_text}"
                )
        else:
            if is_batch:
                self._status_label.setText(
                    f"[{status}] Batch export complete - {files_text}"
                )
            else:
                self._status_label.setText(
                    f"[{status}] Export complete - {files_text}"
                )

        summary_rows: list[tuple[str, str]] = [
            ("Files written", str(len(written_paths))),
            ("Rows exported", str(row_count)),
        ]
        if scope_label:
            summary_rows.append(("Scope", scope_label))
        if blocked:
            summary_rows.append(("Outcome", "Blocked diagnostic artifacts"))
        if save_mode_label:
            summary_rows.append(("Saved mode", save_mode_label))
        if session_count is not None:
            summary_rows.append(("Sessions", str(session_count)))
        if issue_row_count:
            summary_rows.append(("Issue rows", str(issue_row_count)))
        outcomes_summary = summarise_export_format_outcomes(format_outcomes)
        if outcomes_summary:
            summary_rows.append(("Format outcomes", outcomes_summary))
        for outcome in format_outcomes or []:
            display = describe_export_format_outcome(outcome)
            if display is not None:
                summary_rows.append(display)
        if data_hash:
            summary_rows.append(("Data hash", data_hash))
        if manifest_path:
            summary_rows.append(("Manifest", manifest_path))
        if bundle_path:
            summary_rows.append(("Run bundle", bundle_path))
        for path in written_paths:
            summary_rows.append(("File", path))

        self._summary_table.setRowCount(len(summary_rows))
        for row_index, (label, value) in enumerate(summary_rows):
            self._summary_table.setItem(row_index, 0, QTableWidgetItem(label))
            self._summary_table.setItem(row_index, 1, QTableWidgetItem(value))
        self._summary_table.resizeColumnsToContents()

        entries: list[tuple[str, str, str]] = []
        entries.extend(
            (
                str(issue.get("severity", "warning")).upper(),
                str(issue.get("category", "export")),
                str(issue.get("message", "")),
            )
            for issue in issue_entries
        )
        if not entries:
            entries.append(("OK", "Summary", "No warnings."))

        self._issues_table.setRowCount(len(entries))
        for row_index, (severity, category, message) in enumerate(entries):
            sev_item = QTableWidgetItem(severity)
            cat_item = QTableWidgetItem(category)
            msg_item = QTableWidgetItem(message)
            if severity in {"WARN", "WARNING"}:
                apply_table_item_background(sev_item, _ISSUE_WARN_BG)
            elif severity in {"ERROR", "BLOCKED"}:
                apply_table_item_background(sev_item, _ISSUE_ERROR_BG)
            else:
                apply_table_item_background(sev_item, _ISSUE_OK_BG)
            self._issues_table.setItem(row_index, 0, sev_item)
            self._issues_table.setItem(row_index, 1, cat_item)
            self._issues_table.setItem(row_index, 2, msg_item)
        self._issues_table.resizeColumnsToContents()

        # Store export result for AI review
        self._export_result = {
            "paths": written_paths,
            "row_count": row_count,
            "scope_label": scope_label,
            "warnings": warnings or [],
            "issues": issues or [],
            "format_outcomes": format_outcomes or [],
            "save_mode": save_mode,
            "issue_row_count": issue_row_count,
            "issue_only_report": issue_only_report,
            "blocked": blocked,
            "data_hash": data_hash,
            "manifest_path": manifest_path,
            "bundle_path": bundle_path,
        }

    def _on_chat_export(self) -> None:
        self.chat_export_requested.emit(self._export_result)

    def status_text(self) -> str:
        """Return status label text (for tests)."""
        return self._status_label.text()
