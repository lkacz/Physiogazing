"""Scrollable review dialog for BIDS / shareable export results.

Replaces the truncated QMessageBox so the user can comfortably review every
warning, the validation outcome, and where the full reports were written.
"""
from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def _validation_lines(validation: dict[str, Any] | None) -> list[str]:
    if not isinstance(validation, dict):
        return []
    if validation.get("ran"):
        errs = validation.get("error_count")
        warns = validation.get("warning_count")
        runtime = validation.get("runtime") or "BIDS validator"
        exit_code = validation.get("exit_code")
        if errs is None:
            verdict = "Result unknown (the validator returned no error count)"
        elif errs:
            verdict = f"FOUND {errs} ERROR(S) — BIDS validation failed"
        elif exit_code not in (None, 0):
            verdict = f"Validator exited with code {exit_code}"
        else:
            verdict = "PASSED (0 errors)"
        return [
            "Official BIDS validation: " + verdict,
            f"  {errs if errs is not None else '?'} error(s), "
            f"{warns if warns is not None else '?'} warning(s) via {runtime}.",
        ]
    return [
        "Official BIDS validation: NOT RUN",
        f"  {validation.get('reason_not_run', 'unknown reason')}",
    ]


class ExportResultDialog(QDialog):
    """Show export status, full warnings, validation, and report links."""

    def __init__(
        self,
        *,
        title: str,
        headline: str,
        summary_lines: list[str],
        warnings: list[str],
        issues: list[Any] | None = None,
        validation: dict[str, Any] | None = None,
        report_paths: list[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(640, 460)
        self._report_paths = list(dict.fromkeys(
            p for p in (report_paths or []) if p and os.path.isfile(p)
        ))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        head = QLabel(f"<b>{headline}</b>")
        head.setWordWrap(True)
        layout.addWidget(head)

        body_lines: list[str] = list(summary_lines)
        validation_lines = _validation_lines(validation)
        if validation_lines:
            body_lines.append("")
            body_lines.extend(validation_lines)
        if issues:
            from nova_services.export_service import format_export_issue

            body_lines.extend(["", f"Export issues ({len(issues)}):"])
            for issue in issues:
                detail = format_export_issue(issue)
                if not detail and isinstance(issue, dict):
                    detail = str(issue.get("category") or "Unspecified export issue")
                body_lines.append(f"  - {detail}")
        if warnings:
            body_lines.append("")
            body_lines.append(f"Warnings ({len(warnings)}):")
            body_lines.extend(f"  - {w}" for w in warnings)
        elif not issues:
            body_lines.append("")
            body_lines.append("No warnings.")

        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setPlainText("\n".join(body_lines))
        layout.addWidget(self._text, stretch=1)

        # Report shortcut buttons (open the saved audit / validator report)
        if self._report_paths:
            btn_row = QHBoxLayout()
            btn_row.setSpacing(6)
            hint = QLabel("Reports:")
            btn_row.addWidget(hint)
            for path in self._report_paths:
                btn = QPushButton(os.path.basename(path))
                btn.setToolTip(path)
                btn.clicked.connect(
                    lambda _checked=False, p=path: QDesktopServices.openUrl(
                        QUrl.fromLocalFile(p)
                    )
                )
                btn_row.addWidget(btn)
            btn_row.addStretch()
            layout.addLayout(btn_row)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        box.accepted.connect(self.accept)
        layout.addWidget(box)


def show_dataset_export_result(parent: QWidget, result: dict, *, shareable: bool) -> str:
    """Show the publication receipt and return the matching status-bar message."""
    title = "Shareable Dataset" if shareable else "BIDS Export"
    output_dir = result.get("output_dir", "")
    issues = result.get("issues", [])
    validation = result.get("validation")
    reports = []
    if result.get("published") is False:
        status = f"{title} failed before publication"
        summary = [f"Destination: {output_dir}", "Dataset files published: 0"]
        if result.get("failure_report_path"):
            reports.append(str(result["failure_report_path"]))
    else:
        complete = bool(result.get("success", True)) and not issues
        if shareable:
            status = "Shareable dataset generated" if complete else "Shareable dataset generated with issues"
        else:
            status = "BIDS export complete" if complete else "BIDS export completed with issues"
        summary = [
            f"Output: {output_dir}",
            f"Participants: {result.get('n_participants', 0)}",
            f"Recordings: {result.get('n_recordings', 0)}",
        ]
        if shareable:
            summary.extend([
                f"Results rows: {result.get('n_results_rows', 0)}",
                f"Files written: {len(result.get('written_files', []))}",
            ])
        audit = result.get("audit_path")
        if not audit and shareable and output_dir:
            audit = os.path.join(output_dir, "code", "supernova_bids_export_audit.json")
        if audit:
            reports.append(str(audit))
        if isinstance(validation, dict) and validation.get("report_path"):
            reports.append(str(validation["report_path"]))

    ExportResultDialog(
        title=title, headline=f"{status}.", summary_lines=summary,
        warnings=result.get("warnings", []), issues=issues, validation=validation,
        report_paths=reports, parent=parent,
    ).exec()
    return status
