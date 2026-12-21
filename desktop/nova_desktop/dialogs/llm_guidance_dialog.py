"""
LLM Guidance Prompt — dialog for generating and copying/saving prompts.

The AI always receives FULL study context (study scope, forensic detail,
all reference sections).  Users type a question and optionally toggle
privacy or section settings.
"""

from __future__ import annotations

import copy
import html
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtCore import QRect, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.llm_prompt_builder import (
    build_guidance_prompt,
    build_json_sidecar,
    estimate_token_count,
)

logger = logging.getLogger(__name__)


# ── Quick question chips ─────────────────────────────────────────────

_QUICK_QUESTIONS: list[tuple[str, str, str]] = [
    # (label, intent_key, category)
    ("Review my detection settings", "validate_setup", "Analysis"),
    ("Interpret my QC flags", "review_qc", "Analysis"),
    ("Explain my burden statistics", "review_qc", "Analysis"),
    ("Are my segments well-designed?", "review_segments", "Analysis"),
    ("Check if ready to export", "review_export", "Export"),
    ("Why are some columns NaN?", "review_export", "Export"),
    ("Review my methods text", "validate_setup", "Publication"),
    ("Help respond to a reviewer", "validate_setup", "Publication"),
    ("Is my BIDS metadata complete?", "review_bids", "Data sharing"),
]

_CHIP_STYLE = (
    "QPushButton { color: #4a9eff; font-size: 11px; "
    "border: 1px solid #4a9eff; border-radius: 10px; "
    "padding: 2px 8px; background: transparent; } "
    "QPushButton:hover { background: rgba(74,158,255,0.15); }"
)

_FILENAME_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class _FlowLayout(QLayout):
    """Small wrapping layout for full-width quick-question chips."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        margin: int = 0,
        spacing: int = 4,
    ) -> None:
        super().__init__(parent)
        self._items: list[Any] = []
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(spacing)

    def addItem(self, item: Any) -> None:  # noqa: N802 - Qt override
        self._items.append(item)

    def count(self) -> int:  # noqa: N802 - Qt override
        return len(self._items)

    def itemAt(self, index: int) -> Any:  # noqa: N802 - Qt override
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Any:  # noqa: N802 - Qt override
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802 - Qt override
        return Qt.Orientations(Qt.Orientation(0))

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt override
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt override
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt override
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt override
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        size += QSize(left + right, top + bottom)
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        left, top, right, bottom = self.getContentsMargins()
        effective = rect.adjusted(left, top, -right, -bottom)
        x = effective.x()
        y = effective.y()
        line_height = 0
        spacing = max(self.spacing(), 0)

        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + spacing
            if (
                line_height > 0
                and next_x - spacing > effective.right() + 1
            ):
                x = effective.x()
                y += line_height + spacing
                next_x = x + hint.width() + spacing
                line_height = 0

            if not test_only:
                item.setGeometry(QRect(x, y, hint.width(), hint.height()))
            x = next_x
            line_height = max(line_height, hint.height())

        return y + line_height - rect.y() + bottom


class LLMGuidanceDialog(QDialog):
    """Dialog for generating an LLM guidance prompt."""

    chat_requested = Signal(object)  # emitted when "Chat with AI" is clicked

    def __init__(
        self,
        snapshot_fn: Any = None,
        parent: Optional[QWidget] = None,
        *,
        snapshot: Dict[str, Any] | None = None,
        methods_text: str | None = None,
        provenance_text: str | None = None,
        study_name: str = "",
        initial_question: str = "",
    ) -> None:
        super().__init__(parent)
        self._snapshot_fn = snapshot_fn
        self._static_snapshot = snapshot or {}
        self._snapshot: Dict[str, Any] = self._static_snapshot
        self._methods_text = methods_text
        self._provenance_text = provenance_text
        self._study_name = study_name
        self._initial_question = initial_question
        self._prompt_text: str = ""
        self._snapshot_generation_failed = False
        from nova_services.llm_state_snapshot import OpaqueReferenceMap
        self._reference_map = OpaqueReferenceMap()

        self.setWindowTitle("Get AI Guidance")
        self.setMinimumSize(780, 620)
        self.resize(960, 760)

        self._build_ui()
        self._apply_initial_values()
        self._connect_signals()
        # Build and redact the snapshot before showing its summary.
        self._on_privacy_changed()

    # ────────────────────────────────────────────────────────────────
    # UI
    # ────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(6)
        root.setContentsMargins(10, 10, 10, 10)

        # ── Question input ───────────────────────────────────────
        q_group = QGroupBox("Your Question")
        q_layout = QVBoxLayout(q_group)
        q_layout.setSpacing(6)

        self._question_edit = QTextEdit()
        self._question_edit.setPlaceholderText(
            "What would you like help with? Describe your question, "
            "or leave blank for a general analysis review..."
        )
        self._question_edit.setMaximumHeight(80)
        self._question_edit.setAcceptRichText(False)
        q_layout.addWidget(self._question_edit)

        # Chips — grouped by category, wrapping
        chips_container = QWidget()
        chips_layout = _FlowLayout(chips_container, margin=0, spacing=4)
        self._quick_question_buttons: list[QPushButton] = []
        for label, intent_key, _cat in _QUICK_QUESTIONS:
            chip = QPushButton(label)
            chip.setFlat(True)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setStyleSheet(_CHIP_STYLE)
            chip.setToolTip(label)
            chip.setMinimumWidth(chip.sizeHint().width())
            chip.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
            )
            chip.clicked.connect(
                lambda checked, t=label, i=intent_key: self._on_chip_clicked(t, i)
            )
            chips_layout.addWidget(chip)
            self._quick_question_buttons.append(chip)
        q_layout.addWidget(chips_container)

        root.addWidget(q_group)

        # ── Options row: 2 columns ───────────────────────────────
        options_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Column 1: Context & Trust (study overview + readiness)
        context_group = QGroupBox("Study context and readiness")
        context_layout = QVBoxLayout(context_group)
        context_layout.setSpacing(4)

        self._context_summary = QLabel()
        self._context_summary.setWordWrap(True)
        self._context_summary.setStyleSheet(
            "color: #ccc; font-size: 11px; padding: 2px;"
        )
        self._context_summary.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        context_layout.addWidget(self._context_summary)

        self._trust_summary = QLabel()
        self._trust_summary.setWordWrap(True)
        self._trust_summary.setStyleSheet(
            "color: #aaa; font-size: 11px; padding: 4px 2px 2px 2px; "
            "border-top: 1px solid #444; margin-top: 4px;"
        )
        self._trust_summary.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        context_layout.addWidget(self._trust_summary)
        context_layout.addStretch()
        options_splitter.addWidget(context_group)

        # Column 2: Optional settings (privacy + section toggles)
        settings_col = QWidget()
        settings_layout = QVBoxLayout(settings_col)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(0)

        privacy_group = QGroupBox("Privacy (for sharing)")
        privacy_layout = QVBoxLayout(privacy_group)
        privacy_layout.setSpacing(2)
        self._chk_pseudonymize = QCheckBox("Pseudonymize IDs")
        self._chk_pseudonymize.setChecked(True)
        self._chk_pseudonymize.setToolTip(
            "Recommended default: replace study-linked identifiers with stable "
            "opaque references before including the snapshot in a prompt."
        )
        self._chk_omit_demographics = QCheckBox("Omit demographics")
        self._chk_omit_demographics.setChecked(True)
        self._chk_omit_demographics.setToolTip(
            "Recommended default: remove age, sex, and other participant "
            "demographics from provider-bound context."
        )
        self._chk_redact_paths = QCheckBox(
            "Redact local file paths (recommended)"
        )
        self._chk_redact_paths.setChecked(True)
        self._chk_redact_paths.setToolTip(
            "Keep enabled to remove local directories and filenames. Disabling "
            "this can disclose usernames, study names, participant labels, and "
            "filesystem layout when the prompt is copied or sent to a provider."
        )
        privacy_layout.addWidget(self._chk_pseudonymize)
        privacy_layout.addWidget(self._chk_omit_demographics)
        privacy_layout.addWidget(self._chk_redact_paths)
        settings_layout.addWidget(privacy_group)

        include_group = QGroupBox("Included Sections (uncheck to reduce size)")
        include_layout = QVBoxLayout(include_group)
        include_layout.setSpacing(2)
        self._include_science = QCheckBox("Science reference")
        self._include_science.setChecked(True)
        self._include_state = QCheckBox("State snapshot")
        self._include_state.setChecked(True)
        self._include_methods = QCheckBox("Methods text")
        self._include_methods.setChecked(True)
        self._include_provenance = QCheckBox("Provenance")
        self._include_provenance.setChecked(True)
        self._include_export_spec = QCheckBox("Export spec")
        self._include_export_spec.setChecked(True)
        self._include_segment_tutorial = QCheckBox("Segment tutorial")
        self._include_segment_tutorial.setChecked(True)
        self._include_decision_trees = QCheckBox("Readiness matrix")
        self._include_decision_trees.setChecked(True)
        for cb in self._include_checkboxes:
            include_layout.addWidget(cb)
        include_layout.addStretch()
        settings_layout.addWidget(include_group)

        options_splitter.addWidget(settings_col)

        options_splitter.setSizes([400, 300])
        root.addWidget(options_splitter)

        # ── Preview panel ────────────────────────────────────────
        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout(preview_group)
        preview_layout.setSpacing(4)

        self._preview_edit = QTextEdit()
        self._preview_edit.setReadOnly(True)
        self._preview_edit.setStyleSheet(
            "QTextEdit { font-family: Consolas, 'Courier New', monospace; "
            "font-size: 11px; background: #1e1e1e; color: #d4d4d4; "
            "border: 1px solid #3a3a3a; }"
        )
        preview_layout.addWidget(self._preview_edit)

        # Token count + privacy note on one line
        footer = QHBoxLayout()
        self._token_label = QLabel("")
        self._token_label.setStyleSheet("color: #888; font-size: 11px;")
        footer.addWidget(self._token_label)
        footer.addStretch()
        privacy = QLabel(
            "Generated locally — nothing sent anywhere. "
            "Review before pasting into external services."
        )
        privacy.setStyleSheet(
            "color: #666; font-size: 10px; font-style: italic;"
        )
        footer.addWidget(privacy)
        preview_layout.addLayout(footer)

        preview_group.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        root.addWidget(preview_group, stretch=1)

        # ── Action buttons ───────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(8)

        self._btn_copy = QPushButton("Copy Prompt to Clipboard")
        self._btn_copy.setStyleSheet(
            "QPushButton { background-color: #4a9eff; color: white; "
            "font-weight: bold; padding: 8px 20px; border-radius: 4px; "
            "border: none; } "
            "QPushButton:hover { background-color: #3a8eef; } "
            "QPushButton:pressed { background-color: #2a7edf; }"
        )

        self._btn_save = QPushButton("Save to File...")
        self._btn_save.setStyleSheet(
            "QPushButton { padding: 8px 16px; border-radius: 4px; }"
        )

        self._btn_save_json = QPushButton("Save with JSON...")
        self._btn_save_json.setStyleSheet(
            "QPushButton { padding: 8px 16px; border-radius: 4px; }"
        )

        self._btn_chat = QPushButton("Chat with AI...")
        self._btn_chat.setToolTip(
            "Open an interactive chat with this context pre-loaded"
        )
        self._btn_chat.setStyleSheet(
            "QPushButton { color: #4a9eff; border: 1px solid #4a9eff; "
            "padding: 8px 16px; border-radius: 4px; } "
            "QPushButton:hover { background: rgba(74,158,255,0.15); }"
        )

        self._btn_close = QPushButton("Close")
        self._btn_close.setStyleSheet(
            "QPushButton { padding: 8px 16px; border-radius: 4px; }"
        )

        btn_layout.addWidget(self._btn_chat)
        btn_layout.addStretch()
        btn_layout.addWidget(self._btn_copy)
        btn_layout.addWidget(self._btn_save)
        btn_layout.addWidget(self._btn_save_json)
        btn_layout.addWidget(self._btn_close)

        root.addLayout(btn_layout)

    @property
    def _include_checkboxes(self) -> list[QCheckBox]:
        return [
            self._include_science, self._include_state,
            self._include_methods, self._include_provenance,
            self._include_export_spec, self._include_segment_tutorial,
            self._include_decision_trees,
        ]

    # ────────────────────────────────────────────────────────────────
    # Initial values
    # ────────────────────────────────────────────────────────────────

    def _apply_initial_values(self) -> None:
        if self._initial_question:
            self._question_edit.setPlainText(self._initial_question)

    # ────────────────────────────────────────────────────────────────
    # Context & trust summary
    # ────────────────────────────────────────────────────────────────

    def _update_context_summary(self) -> None:
        snap = self._snapshot
        lines: list[str] = []

        def counts(people, recordings):
            return (f"{html.escape(str(people))} participant{'s' if people != 1 else ''}, "
                    f"{html.escape(str(recordings))} recording{'s' if recordings != 1 else ''}")

        study = snap.get("study")
        if study:
            study_name = html.escape(str(study.get("name", "?")))
            lines.append(f"<b>Study:</b> {study_name}")
            lines.append(counts(study.get("participants") or 0, study.get("recordings") or 0))
        else:
            lines.append(
                "<b>Study:</b> <span style='color:#ff6666'>None</span>"
            )

        stage_label = html.escape(str(snap.get("pipeline_stage", "?")))
        lines.append(f"<b>Stage:</b> {stage_label}")

        sigs = snap.get("signals", {})
        lines.append(
            f"<b>Signals:</b> {len(sigs.get('selected', []))} selected"
        )

        det = snap.get("detection", {})
        n_results = len(det.get("results", {}))
        lines.append(
            f"<b>Detection:</b> {'done' if n_results else 'not run'}"
        )

        qc = snap.get("qc", {})
        qc_flags = qc.get("flags", {})
        if qc_flags:
            n_flagged = sum(
                1 for sigs_d in qc_flags.values()
                if isinstance(sigs_d, dict)
                and any(v == "flagged" for v in sigs_d.values())
            )
            lines.append(
                f"<b>QC:</b> {n_flagged} flagged; review in the Signals table"
            )
        else:
            lines.append("<b>QC:</b> not run")

        segs = snap.get("segments", {})
        n_defs = len(segs.get("definitions", []))
        computed = segs.get("computed", False)
        stale = segs.get("has_edits_since_computation", False)
        seg_text = f"<b>Segments:</b> {n_defs} defined"
        if computed:
            seg_text += ", computed"
        if stale:
            seg_text += " <span style='color:#ffaa00'>(stale)</span>"
        lines.append(seg_text)

        missing = snap.get("missing_context", [])
        if missing:
            lines.append(
                f"<b>Warnings:</b> "
                f"<span style='color:#ffaa00'>{len(missing)}</span>"
            )

        scope = snap.get("scope", "recording")
        if scope in ("participant", "study", "export"):
            parts = snap.get("study_participants", [])
            total_recs = sum(len(p.get("recordings", [])) for p in parts)
            lines.append(f"<b>Scope:</b> {counts(len(parts), total_recs)}")

        if scope in ("study", "export"):
            er = snap.get("export_readiness", {})
            if er:
                req_ok = er.get("bids_required_complete", False)
                color = "#4caf50" if req_ok else "#ff6666"
                word = "complete" if req_ok else "incomplete"
                lines.append(
                    f"<b>BIDS required:</b> "
                    f"<span style='color:{color}'>{word}</span>"
                )

        self._context_summary.setText("<br>".join(lines))
        self._update_trust_summary()

    def _update_trust_summary(self) -> None:
        snap = self._snapshot
        lines: list[str] = []

        readiness = snap.get("readiness", {})
        score = readiness.get("score_pct", 0)
        summary = readiness.get("score_summary", "")
        stage = readiness.get("current_stage", "?")
        stage_label = html.escape(str(stage))

        if score >= 80:
            color = "#4caf50"
        elif score >= 50:
            color = "#ffaa00"
        else:
            color = "#ff6666"

        lines.append(
            f"<b>Readiness ({stage_label}):</b> "
            f"<span style='color:{color}'>{score}%</span> "
            f"<span style='color:#888'>({html.escape(str(summary))})</span>"
        )

        checks = readiness.get("checks", {}).get(stage, [])
        for c in checks:
            status = c.get("status", "")
            icon = {
                "pass": "&#x2714;", "fail": "&#x2718;",
                "warning": "&#x26A0;", "info": "&#x2139;",
            }.get(status, "?")
            s_color = {
                "pass": "#4caf50", "fail": "#ff6666",
                "warning": "#ffaa00", "info": "#888",
            }.get(status, "#888")
            check_label = html.escape(str(c.get("check", "?")))
            detail_text = html.escape(str(c.get("detail", "")))
            detail = f" — {detail_text}" if detail_text else ""
            lines.append(
                f"<span style='color:{s_color}'>{icon}</span> "
                f"{check_label}{detail}"
            )

        freshness = snap.get("freshness", {})
        if freshness.get("unsaved_changes", False):
            lines.append(
                "<span style='color:#ffaa00'>&#x26A0;</span> "
                "Unsaved changes pending"
            )

        if self._methods_text:
            lines.append(
                "<span style='color:#4caf50'>&#x2714;</span> "
                "Methods text available"
            )
        else:
            lines.append(
                "<span style='color:#888'>&#x2139;</span> "
                "Methods text not generated"
            )
        if self._provenance_text:
            lines.append(
                "<span style='color:#4caf50'>&#x2714;</span> "
                "Provenance available"
            )

        self._trust_summary.setText("<br>".join(lines))

    # ────────────────────────────────────────────────────────────────
    # Signals
    # ────────────────────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._btn_copy.clicked.connect(self._on_copy)
        self._btn_save.clicked.connect(self._on_save)
        self._btn_save_json.clicked.connect(self._on_save_with_json)
        self._btn_close.clicked.connect(self.reject)
        self._btn_chat.clicked.connect(self._on_chat_requested)

        self._question_edit.textChanged.connect(self._regenerate_prompt)
        for cb in self._include_checkboxes:
            cb.toggled.connect(self._regenerate_prompt)

        self._chk_pseudonymize.toggled.connect(self._on_privacy_changed)
        self._chk_omit_demographics.toggled.connect(self._on_privacy_changed)
        self._chk_redact_paths.toggled.connect(self._on_privacy_changed)

    # ────────────────────────────────────────────────────────────────
    # Snapshot rebuild
    # ────────────────────────────────────────────────────────────────

    def _on_privacy_changed(self) -> None:
        self._rebuild_snapshot()
        self._regenerate_prompt()
        self._update_context_summary()

    def _rebuild_snapshot(self) -> None:
        if self._snapshot_fn is not None:
            try:
                self._snapshot = self._snapshot_fn(
                    scope="study",
                    mode="forensic",
                    redact_paths=self._chk_redact_paths.isChecked(),
                    pseudonymize_ids=self._chk_pseudonymize.isChecked(),
                    omit_demographics=self._chk_omit_demographics.isChecked(),
                    reference_map=self._reference_map,
                )
                self._snapshot_generation_failed = False
            except Exception as exc:
                logger.error("Failed to rebuild snapshot: %s", exc)
                category = type(exc).__name__
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", category):
                    category = "Exception"
                self._snapshot_generation_failed = True
                self._snapshot = {
                    "scope": "study",
                    "mode": "forensic",
                    "study": None,
                    "pipeline_stage": "UNKNOWN",
                    "missing_context": [
                        "Snapshot generation failed inside Physiogazing "
                        f"(error category: {category}). No earlier snapshot "
                        "was reused."
                    ],
                }
        else:
            try:
                from nova_services.llm_state_snapshot import _redact_snapshot

                self._snapshot = _redact_snapshot(
                    copy.deepcopy(self._static_snapshot),
                    redact_paths=self._chk_redact_paths.isChecked(),
                    pseudonymize_ids=self._chk_pseudonymize.isChecked(),
                    omit_demographics=self._chk_omit_demographics.isChecked(),
                    reference_map=self._reference_map,
                )
                self._snapshot_generation_failed = False
            except Exception:
                self._snapshot_generation_failed = True
                self._snapshot = {
                    "scope": "study",
                    "mode": "forensic",
                    "study": None,
                    "missing_context": [
                        "Static context omitted because privacy redaction failed."
                    ],
                }

    # ────────────────────────────────────────────────────────────────
    # Prompt generation
    # ────────────────────────────────────────────────────────────────

    def _provider_safe_artifact_text(self, value: str | None) -> str | None:
        """Apply current privacy controls to free-text methods/provenance."""
        if value is None:
            return None
        text = str(value)
        if self._chk_pseudonymize.isChecked():
            study_name = self._study_name.strip()
            if len(study_name) >= 3:
                text = text.replace(study_name, "[redacted-study]")
        if self._chk_redact_paths.isChecked():
            from nova_services.support_bundle import sanitize_support_text

            text = sanitize_support_text(
                text,
                extra_redactions=(self._study_name,),
            )
        return text

    def _regenerate_prompt(self) -> None:
        question = self._question_edit.toPlainText()

        try:
            self._prompt_text = build_guidance_prompt(
                self._snapshot,
                question=question,
                intent="help_me_continue",
                methods_text=self._provider_safe_artifact_text(self._methods_text),
                provenance_text=self._provider_safe_artifact_text(
                    self._provenance_text
                ),
                include_science_reference=self._include_science.isChecked(),
                include_state=self._include_state.isChecked(),
                include_methods=self._include_methods.isChecked(),
                include_provenance=self._include_provenance.isChecked(),
                include_export_spec=self._include_export_spec.isChecked(),
                include_segment_tutorial=self._include_segment_tutorial.isChecked(),
                include_decision_trees=self._include_decision_trees.isChecked(),
            )
        except Exception:
            logger.exception("Failed to generate guidance prompt")
            self._prompt_text = ""
            self._preview_edit.setPlainText(
                "[ERROR] Failed to generate guidance prompt. "
                "Check the log for details."
            )
            self._token_label.setText("")
            return

        # Update preview, keeping scroll position at top
        self._preview_edit.setPlainText(self._prompt_text)
        self._preview_edit.moveCursor(
            self._preview_edit.textCursor().MoveOperation.Start
        )

        tokens = estimate_token_count(self._prompt_text)
        words = len(self._prompt_text.split())
        self._token_label.setText(
            f"~{words:,} words / ~{tokens:,} tokens (est.)"
        )

    # ────────────────────────────────────────────────────────────────
    # Actions
    # ────────────────────────────────────────────────────────────────

    def _on_chat_requested(self) -> None:
        """Close this dialog and open the AI Chat with current context."""
        safe_snapshot_kwargs = {
            "scope": "study",
            "mode": "forensic",
            "redact_paths": True,
            "pseudonymize_ids": True,
            "omit_demographics": True,
            "reference_map": self._reference_map,
        }
        snapshot = None
        snapshot_needs_rebuild = True
        if self._snapshot_fn is not None:
            try:
                snapshot = self._snapshot_fn(**safe_snapshot_kwargs)
                snapshot_needs_rebuild = False
            except Exception:
                snapshot = None
        else:
            snapshot = None

        self.chat_requested.emit({
            "snapshot": snapshot,
            "snapshot_needs_rebuild": snapshot_needs_rebuild,
            "draft_message": self._question_edit.toPlainText(),
            "snapshot_kwargs": safe_snapshot_kwargs,
            "reference_map": self._reference_map,
            "methods_text": self._provider_safe_artifact_text(self._methods_text),
            "provenance_text": self._provider_safe_artifact_text(
                self._provenance_text
            ),
        })
        self.accept()

    def _on_chip_clicked(self, text: str, _intent_key: str) -> None:
        self._question_edit.setPlainText(text)

    def _on_copy(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._prompt_text)
        original_text = self._btn_copy.text()
        self._btn_copy.setText("Copied!")
        self._btn_copy.setEnabled(False)

        def _restore_button() -> None:
            try:
                self._btn_copy.setText(original_text)
                self._btn_copy.setEnabled(True)
            except RuntimeError:
                pass

        QTimer.singleShot(1500, _restore_button)

    def _default_filename(self, ext: str = ".md") -> str:
        raw_name = (self._study_name or "").strip().lower()
        study_slug = _FILENAME_SAFE_CHARS.sub("_", raw_name)
        study_slug = re.sub(r"_+", "_", study_slug).strip("._-")
        if not study_slug:
            study_slug = "study"
        study_slug = study_slug[:40]
        return f"{study_slug}__llm_guidance_prompt{ext}"

    def _on_save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save LLM Guidance Prompt",
            self._default_filename(".md"),
            "Markdown files (*.md);;Text files (*.txt);;All files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(self._prompt_text, encoding="utf-8")
            QMessageBox.information(self, "Saved", f"Prompt saved to:\n{path}")
        except Exception as exc:
            logger.error("Failed to save prompt: %s", exc)
            QMessageBox.warning(self, "Save Failed", f"Could not save:\n{exc}")

    def _on_save_with_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save LLM Guidance Prompt + JSON Sidecar",
            self._default_filename(".md"),
            "Markdown files (*.md);;All files (*)",
        )
        if not path:
            return
        md_path = Path(path)
        json_path = md_path.with_name(
            md_path.stem.replace("_prompt", "_snapshot") + ".json"
        )
        same_target = os.path.normcase(str(md_path.resolve(strict=False))) == (
            os.path.normcase(str(json_path.resolve(strict=False)))
        )
        if same_target:
            QMessageBox.warning(
                self,
                "Save Failed",
                "Choose a Markdown filename for the prompt. "
                "The JSON sidecar would overwrite the prompt file.",
            )
            return
        try:
            md_path.write_text(self._prompt_text, encoding="utf-8")
        except Exception as exc:
            logger.error("Failed to save guidance prompt Markdown: %s", exc)
            QMessageBox.warning(
                self,
                "Save Failed",
                f"Could not save the Markdown prompt to:\n{md_path}\n\nReason:\n{exc}",
            )
            return
        try:
            sidecar = build_json_sidecar(
                self._snapshot,
                question=self._question_edit.toPlainText(),
                intent="help_me_continue",
            )
            json_path.write_text(
                json.dumps(sidecar, indent=2, default=str, ensure_ascii=False),
                encoding="utf-8",
            )
            QMessageBox.information(
                self, "Saved",
                f"Prompt saved to:\n{md_path}\n\n"
                f"JSON sidecar saved to:\n{json_path}",
            )
        except Exception as exc:
            logger.error("Failed to save guidance JSON sidecar: %s", exc)
            QMessageBox.warning(
                self,
                "JSON Sidecar Save Failed",
                f"Prompt saved to:\n{md_path}\n\n"
                f"JSON sidecar could not be saved to:\n{json_path}\n\n"
                f"Reason:\n{exc}",
            )
