"""
Export Preflight Dialog — per-recording readiness check before export.

Shows a summary table of analysis status across all recordings so the
user can make an informed decision before exporting incomplete data.
Blocking issues require resolution before publication.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)


_GREEN = QColor("#4caf50")
_YELLOW = QColor("#ff9800")
_RED = QColor("#f44336")

def _recording_qc_ready(recording: dict[str, Any]) -> bool:
    """Return whether export QC expectations are satisfied for a row."""

    return bool(recording.get("qc_ready", recording.get("has_qc", False)))


def _status_item(text: str, color: QColor) -> QTableWidgetItem:
    """Give each cell a readable status for both the table and assistive tools."""
    item = QTableWidgetItem(text)
    item.setForeground(color)
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


class ExportPreflightDialog(QDialog):
    """Readiness check shown before export.

    Parameters
    ----------
    preflight : dict
        Output of ``_collect_export_preflight()`` with keys:
        ``recordings`` (list of per-recording dicts), ``total``,
        ``approved``, ``analyzed``, ``qc_run``.
    """

    FIX_REQUESTED_RESULT = 1001

    def __init__(
        self,
        preflight: dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Readiness")
        self.setMinimumSize(600, 350)
        self._preflight = preflight
        self._fix_requested = False
        self._build_ui()

    @property
    def fix_requested(self) -> bool:
        """Return whether the user asked to open the metadata fix path."""

        return self._fix_requested

    @Slot()
    def _request_fix(self) -> None:
        self._fix_requested = True
        self.done(self.FIX_REQUESTED_RESULT)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        recordings = self._preflight.get("recordings", [])
        total = self._preflight.get("total", 0)
        approved = self._preflight.get("approved", 0)
        analyzed = self._preflight.get("analyzed", 0)
        qc_run = self._preflight.get("qc_run", 0)
        include_bids_metadata = bool(
            self._preflight.get("include_bids_metadata")
            or self._preflight.get("bids_sampling_frequency_issues")
        )
        blocking_issues = list(self._preflight.get("blocking_issues") or [])

        ready = sum(
            1 for r in recordings
            if r.get("has_analysis")
            and _recording_qc_ready(r)
            and r.get("review_status") == "approved"
            and not r.get("segments_stale")
            and not r.get("has_import_warnings")
            and not r.get("bids_sampling_frequency_issue")
        )

        if blocking_issues:
            count = len(blocking_issues)
            header = QLabel(f"Export blocked — {count} {'issue' if count == 1 else 'issues'} to resolve")
        else:
            header = QLabel(f"Export Readiness — {ready} of {total} recordings ready")
        header.setStyleSheet("font-size: 14px; font-weight: bold; padding: 4px;")
        layout.addWidget(header)
        if blocking_issues:
            reasons = []
            for issue in blocking_issues:
                if isinstance(issue, dict):
                    message = str(issue.get("message") or issue.get("field") or issue.get("category") or "Export check failed")
                else:
                    message = str(issue)
                reasons.append(message)
            details = QPlainTextEdit("\n".join(reasons))
            details.setReadOnly(True)
            details.setAccessibleName("Reasons export is blocked")
            details.setMaximumHeight(95)
            layout.addWidget(details)

        # Table
        columns = ["Recording", "Import", "Analyzed", "QC", "Review", "Segments"]
        if include_bids_metadata:
            columns.append("BIDS Hz")
        table = QTableWidget(len(recordings), len(columns))
        table.setHorizontalHeaderLabels(columns)
        table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        for col in range(1, len(columns)):
            table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents,
            )
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        for row, rec in enumerate(recordings):
            # Recording label
            label_text = str(
                rec.get("display_label")
                or rec.get("label")
                or rec.get("recording_id", "")
            )
            label_item = QTableWidgetItem(label_text)
            label_item.setToolTip(label_text)
            label_item.setFlags(label_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            table.setItem(row, 0, label_item)

            # Import
            import_item = _status_item("Warnings", _YELLOW) if rec.get("has_import_warnings") else _status_item("OK", _GREEN)
            table.setItem(row, 1, import_item)

            # Analyzed
            analysis_item = _status_item("Ready", _GREEN) if rec.get("has_analysis") else _status_item("Pending", _RED)
            table.setItem(row, 2, analysis_item)

            # QC
            qc_stale = bool(rec.get("qc_stale", False))
            qc_ready = _recording_qc_ready(rec)
            manual_review_qc = bool(rec.get("manual_review_qc", False))
            if qc_stale:
                qc_item = _status_item("Stale", _YELLOW)
            elif manual_review_qc:
                qc_item = _status_item("Reviewed", _GREEN)
            elif qc_ready:
                qc_item = _status_item("Current", _GREEN)
            else:
                qc_item = _status_item("Pending", _RED)
            if manual_review_qc:
                qc_item.setToolTip(
                    "Recording/signal review is approved for this recording. "
                    "Export does not require an additional automated QC run."
                )
            elif qc_stale:
                qc_item.setToolTip(
                    "QC results exist, but they are stale after upstream "
                    "analysis or segment changes. Re-run QC (F6) before "
                    "interpreting or exporting QC flags."
                )
            elif rec.get("has_qc", False):
                qc_item.setToolTip("QC results are current for this recording.")
            else:
                qc_item.setToolTip("No QC results are available for this recording.")
            table.setItem(row, 3, qc_item)

            # Review
            status = rec.get("review_status", "pending")
            if status == "approved":
                table.setItem(row, 4, _status_item("Approved", _GREEN))
            elif status == "rejected":
                table.setItem(row, 4, _status_item("Rejected", _RED))
            else:
                table.setItem(row, 4, _status_item("Pending", _YELLOW))

            # Segments
            has_seg = rec.get("has_segments", False)
            stale = rec.get("segments_stale", False)
            if stale:
                segment_item = _status_item("Stale", _YELLOW)
            elif has_seg:
                segment_item = _status_item("Ready", _GREEN)
            else:
                segment_item = _status_item("Missing", _RED)
            segment_count = int(rec.get("segment_count") or 0)
            if has_seg:
                if segment_count:
                    segment_item.setToolTip(
                        f"{segment_count} analysis segment definition(s) found."
                    )
                else:
                    segment_item.setToolTip(
                        "Segment results are present; no saved segment "
                        "definition count was available."
                    )
            else:
                segment_item.setToolTip(
                    "No analysis segment definitions found for this recording."
                )
            table.setItem(row, 5, segment_item)

            if include_bids_metadata:
                issue = rec.get("bids_sampling_frequency_issue")
                if issue:
                    issue_status = str(issue.get("status") or "invalid").replace("_", " ")
                    item = QTableWidgetItem(issue_status)
                    item.setForeground(_RED)
                    item.setToolTip(str(issue.get("message") or issue_status))
                else:
                    value = rec.get("sampling_frequency_hz")
                    try:
                        value_text = f"{float(value):g} Hz"
                    except (TypeError, ValueError):
                        value_text = ""
                    item = QTableWidgetItem(value_text or "—")
                    item.setForeground(_GREEN)
                    item.setToolTip(
                        "Sampling frequency for this recording." if value_text
                        else "No sampling frequency was reported for this recording."
                    )
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                table.setItem(row, 6, item)

        layout.addWidget(table)

        # Footer warnings
        warnings = []
        not_analyzed = total - analyzed
        qc_ready = int(self._preflight.get("qc_ready", qc_run) or 0)
        not_qc = total - qc_ready
        not_approved = total - approved
        stale_count = sum(1 for r in recordings if r.get("segments_stale"))
        stale_qc_count = sum(1 for r in recordings if r.get("qc_stale"))
        import_warn_count = sum(1 for r in recordings if r.get("has_import_warnings"))
        bids_sampling_frequency_issues = list(
            self._preflight.get("bids_sampling_frequency_issues") or []
        )
        bids_study_metadata_issues = list(
            self._preflight.get("bids_study_metadata_issues") or []
        )
        segment_consistency_issues = list(
            self._preflight.get("segment_consistency_issues") or []
        )

        if not_analyzed:
            warnings.append(
                f"{not_analyzed} recording(s) have not been analyzed; "
                "run Detection (F5)"
            )
        if not_qc:
            warnings.append(
                f"{not_qc} recording(s) have neither current QC nor approved "
                "signal review; run QC (F6) or approve/reject the "
                "review signals"
            )
        if stale_qc_count:
            warnings.append(
                f"{stale_qc_count} recording(s) have stale QC results; "
                "re-run QC (F6)"
            )
        if not_approved:
            warnings.append(
                f"{not_approved} recording(s) are not approved; open the "
                "Signals panel and approve or reject each review signal"
            )
        if stale_count:
            warnings.append(
                f"{stale_count} recording(s) have stale segment results; "
                "refresh results (F7)"
            )
        if import_warn_count:
            warnings.append(f"{import_warn_count} recording(s) had import warnings")
        if bids_sampling_frequency_issues:
            preview = "; ".join(
                str(issue.get("message", "") or "")
                for issue in bids_sampling_frequency_issues[:3]
            )
            suffix = (
                ""
                if len(bids_sampling_frequency_issues) <= 3
                else f"; +{len(bids_sampling_frequency_issues) - 3} more"
            )
            warnings.append(
                "BIDS metadata blocker: SamplingFrequency is missing or invalid "
                f"for {len(bids_sampling_frequency_issues)} recording(s). "
                "Fix it in the Recording browser: right-click the recording, "
                "choose Edit Recording Metadata, then set Sampling frequency (Hz). "
                + (preview + suffix if preview else "")
            )
        if bids_study_metadata_issues:
            preview = "; ".join(
                str(issue.get("message", "") or "")
                for issue in bids_study_metadata_issues[:3]
            )
            suffix = (
                ""
                if len(bids_study_metadata_issues) <= 3
                else f"; +{len(bids_study_metadata_issues) - 3} more"
            )
            warnings.append(
                "BIDS study metadata warning: "
                "review Study Settings -> BIDS / Shareable Dataset metadata. "
                + (
                    preview + suffix
                    if preview
                    else f"{len(bids_study_metadata_issues)} issue(s)"
                )
            )
        if segment_consistency_issues:
            preview = "; ".join(
                str(issue.get("message", "") or "")
                for issue in segment_consistency_issues[:3]
            )
            suffix = (
                ""
                if len(segment_consistency_issues) <= 3
                else f"; +{len(segment_consistency_issues) - 3} more"
            )
            warnings.append(
                "Segment duration consistency warning: "
                + (preview or f"{len(segment_consistency_issues)} issue(s)")
                + suffix
            )

        if warnings:
            warn_label = QLabel("\n".join(f"\u26a0 {w}" for w in warnings))
            warn_label.setStyleSheet(
                "color: #ff9800; background: #3a3000; "
                "border-radius: 4px; padding: 6px; font-size: 12px;"
            )
            warn_label.setWordWrap(True)
            warn_label.setTextFormat(Qt.TextFormat.PlainText)
            if len(warnings) > 2 or len(warn_label.text()) > 280:
                warning_scroll = QScrollArea()
                warning_scroll.setAccessibleName("Export readiness warnings")
                warning_scroll.setWidgetResizable(True)
                warning_scroll.setWidget(warn_label)
                warning_scroll.setMaximumHeight(125)
                layout.addWidget(warning_scroll)
            else:
                layout.addWidget(warn_label)

        # Buttons
        buttons = QDialogButtonBox()
        if blocking_issues:
            if bids_sampling_frequency_issues or any(r.get("bids_sampling_frequency_issue") for r in recordings):
                action = "Fix Metadata Before Export"
            elif stale_count or any(
                isinstance(issue, dict) and issue.get("category") == "stale_segment_results"
                for issue in blocking_issues
            ):
                action = "Open Recording to Refresh"
            elif bids_study_metadata_issues:
                action = "Open Study Settings"
            else:
                action = ""
            if action:
                fix_button = buttons.addButton(action, QDialogButtonBox.ButtonRole.ActionRole)
                fix_button.clicked.connect(self._request_fix)
            buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        else:
            buttons.addButton("Export Anyway", QDialogButtonBox.ButtonRole.AcceptRole)
            buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
            buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
