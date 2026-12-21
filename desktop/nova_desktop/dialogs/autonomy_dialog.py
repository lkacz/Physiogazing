"""
Autonomy Dialog — briefing, live log, controls, and escalation UI.

Phase 1 deliverable — see ``docs/AUTONOMOUS_AI_BLUEPRINT.md``.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

logger = logging.getLogger(__name__)


class AutonomyDialog(QDialog):
    """Single dialog for configuring and monitoring an autonomy run.

    Layout:
    - **Top**: Briefing panel (read-only study summary + instructions)
    - **Center**: Live log (scrolling chronological actions/outcomes)
    - **Bottom**: Progress bar + control buttons + escalation area

    Signals
    -------
    start_requested()
        Emitted when the user clicks Start.  The parent should connect
        this to actually launch the run via ``AutonomyFlow.start_run()``.
    """

    start_requested = Signal()

    def __init__(
        self,
        *,
        study_name: str = "",
        recording_count: int = 0,
        signal_summary: str = "",
        tier1_status: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Autonomous Analysis")
        self.setMinimumSize(700, 550)
        self.resize(800, 650)

        self._running = False
        self._latest_trace_path: Path | None = None
        self._external_prompt_builder = None

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # ── Briefing panel ─────────────────────────────────────────
        briefing = QWidget()
        bl = QVBoxLayout(briefing)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(4)

        summary_text = (
            f"Study: {study_name or '(unnamed)'}  |  "
            f"Recordings: {recording_count}  |  "
            f"Signals: {signal_summary or 'N/A'}  |  "
            f"Tier 1: {tier1_status or 'N/A'}"
        )
        self._summary_label = QLabel(summary_text)
        self._summary_label.setWordWrap(True)
        bl.addWidget(self._summary_label)

        # Scope toggle
        scope_row = QHBoxLayout()
        self._scope_combo = QComboBox()
        self._scope_combo.addItems([
            "Current recording", "Entire study",
            "Ingest from folder", "Export study",
            "Evaluate Agent",
        ])
        if recording_count > 1:
            self._scope_combo.setCurrentText("Entire study")
        self._scope_combo.setToolTip(
            "Choose whether to analyze only the currently loaded recording, "
            "all recordings in the study sequentially, or start fresh by "
            "ingesting data from a folder."
        )
        scope_row.addWidget(QLabel("Scope:"))
        scope_row.addWidget(self._scope_combo)
        scope_row.addStretch()
        bl.addLayout(scope_row)

        # Folder path input (visible only in ingest mode)
        self._folder_widget = QWidget()
        fl = QHBoxLayout(self._folder_widget)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.addWidget(QLabel("Folder:"))
        self._folder_edit = QLineEdit()
        self._folder_edit.setPlaceholderText("Select a folder to ingest...")
        self._folder_edit.setReadOnly(True)
        fl.addWidget(self._folder_edit, 1)
        self._browse_btn = QPushButton("Browse...")
        self._browse_btn.clicked.connect(self._on_browse_folder)
        fl.addWidget(self._browse_btn)
        self._folder_widget.setVisible(False)
        bl.addWidget(self._folder_widget)

        # Explicit write boundary for provider-planned exports.  This is
        # visible in Export scope and in YOLO mode, where auto-export may run.
        self._export_root_widget = QWidget()
        erl = QHBoxLayout(self._export_root_widget)
        erl.setContentsMargins(0, 0, 0, 0)
        export_root_label = QLabel("Export root:")
        export_root_label.setToolTip(
            "AI-generated export paths are confined to this operator-selected "
            "directory or the saved study directory."
        )
        erl.addWidget(export_root_label)
        self._export_root_edit = QLineEdit()
        self._export_root_edit.setReadOnly(True)
        self._export_root_edit.setPlaceholderText(
            "Select a directory for autonomy-created exports..."
        )
        self._export_root_edit.setToolTip(export_root_label.toolTip())
        erl.addWidget(self._export_root_edit, 1)
        self._export_root_browse_btn = QPushButton("Browse...")
        self._export_root_browse_btn.clicked.connect(
            self._on_browse_export_root
        )
        erl.addWidget(self._export_root_browse_btn)
        self._export_root_widget.setVisible(False)
        bl.addWidget(self._export_root_widget)

        # Eval scenario picker (visible only in eval mode)
        self._eval_widget = QWidget()
        el = QHBoxLayout(self._eval_widget)
        el.setContentsMargins(0, 0, 0, 0)
        el.addWidget(QLabel("Scenario:"))
        self._scenario_combo = QComboBox()
        self._scenario_combo.setToolTip(
            "Select an evaluation scenario. Each scenario has synthetic "
            "data with known artifacts at specific difficulty tiers."
        )
        self._scenarios_loaded = False  # Deferred until eval mode selected
        self._scenario_combo.currentIndexChanged.connect(
            self._on_scenario_changed,
        )
        el.addWidget(self._scenario_combo, 1)
        self._eval_widget.setVisible(False)
        bl.addWidget(self._eval_widget)

        # Ingest dossier panel (visible after scan, before run start)
        self._dossier_widget = QWidget()
        dl = QVBoxLayout(self._dossier_widget)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(2)
        self._dossier_label = QLabel()
        self._dossier_label.setWordWrap(True)
        self._dossier_label.setStyleSheet(
            "QLabel { background: #e8f4fd; color: #202124; padding: 8px; "
            "border-radius: 4px; font-size: 12px; }"
        )
        dl.addWidget(self._dossier_label)
        self._dossier_widget.setVisible(False)
        bl.addWidget(self._dossier_widget)

        self._scope_combo.currentTextChanged.connect(self._on_scope_changed)

        # Autonomy profile (Recommended vs YOLO)
        profile_row = QHBoxLayout()
        lbl = QLabel("Profile:")
        lbl.setToolTip(
            "Autonomy profile controls retry budgets and autonomy level.\n\n"
            "Recommended: Conservative defaults — 30 steps/recording, "
            "3 retries/action. Asks questions when uncertain. "
            "Requires confirmation before export.\n\n"
            "YOLO: Maximum autonomy — 100 steps/recording, "
            "10 retries/action. Best-effort with no questions. "
            "Can auto-export. Includes meta-iteration: run, "
            "inspect, learn, revise strategy, re-run."
        )
        profile_row.addWidget(lbl)
        self._profile_combo = QComboBox()
        self._profile_combo.addItems(["Recommended", "YOLO"])
        self._profile_combo.setToolTip(lbl.toolTip())
        self._profile_combo.currentTextChanged.connect(self._on_profile_changed)
        profile_row.addWidget(self._profile_combo)
        profile_row.addStretch()
        bl.addLayout(profile_row)

        self._yolo_notice_widget = QWidget()
        yn = QVBoxLayout(self._yolo_notice_widget)
        yn.setContentsMargins(0, 0, 0, 0)
        yn.setSpacing(4)
        self._yolo_notice_label = QLabel(
            "Maximum autonomy processes signals unattended with no questions, "
            "can change detection, QC, review, segment, and export state, "
            "can write files, consume API tokens, and store telemetry or "
            "autonomy memory. Physiogazing is a research preview; review and "
            "validate outputs before relying on them."
        )
        self._yolo_notice_label.setWordWrap(True)
        self._yolo_notice_label.setStyleSheet(
            "QLabel { background: #fff3cd; color: #202124; padding: 8px; "
            "border-radius: 4px; font-size: 12px; }"
        )
        yn.addWidget(self._yolo_notice_label)
        self._yolo_ack = QCheckBox(
            "I understand the maximum-autonomy risks and want to test YOLO mode."
        )
        self._yolo_ack.setToolTip(
            "Required for YOLO. The run remains bounded by step, token, "
            "wall-clock, and deterministic validation gates, but it will not "
            "pause for ordinary confirmation questions."
        )
        yn.addWidget(self._yolo_ack)
        self._yolo_notice_widget.setVisible(False)
        bl.addWidget(self._yolo_notice_widget)

        # Instructions
        instr_row = QHBoxLayout()
        lbl = QLabel("Instructions:")
        lbl.setToolTip(
            "Free-text guidance for the AI planner. Describe what you "
            "want it to do with this recording or study. The planner "
            "reads this before deciding on its first action."
        )
        instr_row.addWidget(lbl)
        self._instructions_edit = QLineEdit()
        self._instructions_edit.setPlaceholderText(
            "Analyze all recordings to review-ready state"
        )
        self._instructions_edit.setText(
            "Analyze all recordings to review-ready state"
        )
        self._instructions_edit.setToolTip(lbl.toolTip())
        instr_row.addWidget(self._instructions_edit, 1)
        bl.addLayout(instr_row)

        # Clarification policy
        policy_row = QHBoxLayout()
        lbl = QLabel("Clarification policy:")
        lbl.setToolTip(
            "Controls when the AI pauses to ask you questions.\n\n"
            "bounded_questions (default): The AI may ask a small number "
            "of targeted questions when it encounters ambiguity or "
            "unusual data quality.\n\n"
            "hard_blocks_only: The AI only asks when a deterministic "
            "validator prevents safe progress (e.g., missing data, "
            "pathological signal quality).\n\n"
            "best_effort_no_questions: The AI never pauses. It proceeds "
            "with its best judgment, logging uncertainty in the audit. "
            "Use when you want fully unattended operation."
        )
        self._policy_combo = QComboBox()
        self._policy_combo.addItems([
            "bounded_questions",
            "hard_blocks_only",
            "best_effort_no_questions",
        ])
        self._policy_combo.setToolTip(lbl.toolTip())
        policy_row.addWidget(lbl)
        policy_row.addWidget(self._policy_combo)
        policy_row.addStretch()
        bl.addLayout(policy_row)

        # Provider data-inspection consent (default off).  Most autonomy
        # observations contain summaries only; the gated tools below are the
        # exception because they can transmit bounded samples/file content.
        self._raw_snippet_consent = QCheckBox(
            "Allow bounded raw signal or source-file snippets to be sent "
            "to the selected AI provider"
        )
        self._raw_snippet_consent.setChecked(False)
        self._raw_snippet_consent.setToolTip(
            "Unchecked (default): autonomy cannot inspect actual signal "
            "values or source-file contents.\n\n"
            "If checked, an action may send up to 200 signal values, up to "
            "200 source-file lines, or an ingest-classification snippet "
            "capped at 50 lines / 5,000 characters to the configured AI "
            "provider. Snippets can contain sensitive research data."
        )
        self._raw_snippet_consent.setStyleSheet(
            "QCheckBox { color: #9a6700; font-weight: 600; }"
        )
        bl.addWidget(self._raw_snippet_consent)

        # ── Token budget ────────────────────────────────────────────
        budget_group = QGroupBox("Token Budget")
        bg = QVBoxLayout(budget_group)
        bg.setSpacing(4)

        # Preset selector
        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self._budget_combo = QComboBox()
        from nova_services.autonomy_runtime import TOKEN_BUDGET_PROFILES
        for key in TOKEN_BUDGET_PROFILES:
            self._budget_combo.addItem(key)
        self._budget_combo.addItem("custom")
        self._budget_combo.setCurrentText("generous")
        self._budget_combo.setToolTip(
            "Choose a preset budget profile, or select 'custom' to "
            "configure each parameter manually."
        )
        preset_row.addWidget(self._budget_combo)
        self._budget_desc = QLabel("")
        self._budget_desc.setWordWrap(True)
        self._budget_desc.setStyleSheet("QLabel { color: #666; font-size: 11px; }")
        preset_row.addWidget(self._budget_desc, 1)
        bg.addLayout(preset_row)

        # Manual override controls (shown/hidden by preset selection)
        self._custom_widget = QWidget()
        cg = QVBoxLayout(self._custom_widget)
        cg.setContentsMargins(0, 4, 0, 0)
        cg.setSpacing(3)

        # Max output tokens
        r1 = QHBoxLayout()
        lbl = QLabel("Max output tokens per turn:")
        lbl.setToolTip(
            "Maximum tokens the AI can produce in a single response. "
            "Higher values let the planner write longer reasoning and "
            "propose more actions per turn. Typical: 2048-8192. "
            "Input/output pricing ratios are model- and provider-specific; "
            "consult the selected provider's current pricing."
        )
        r1.addWidget(lbl)
        self._spin_output = QSpinBox()
        self._spin_output.setRange(512, 32768)
        self._spin_output.setSingleStep(512)
        self._spin_output.setValue(8192)
        self._spin_output.setToolTip(lbl.toolTip())
        r1.addWidget(self._spin_output)
        r1.addStretch()
        cg.addLayout(r1)

        # History depth
        r2 = QHBoxLayout()
        lbl = QLabel("Conversation history depth:")
        lbl.setToolTip(
            "Number of past messages kept in the conversation. More "
            "history helps the planner remember what it already tried "
            "and avoid repeating failed actions. Each message is ~500-2000 "
            "tokens. Typical: 6-20."
        )
        r2.addWidget(lbl)
        self._spin_history = QSpinBox()
        self._spin_history.setRange(4, 50)
        self._spin_history.setValue(14)
        self._spin_history.setToolTip(lbl.toolTip())
        r2.addWidget(self._spin_history)
        r2.addStretch()
        cg.addLayout(r2)

        # Total input budget
        r3 = QHBoxLayout()
        lbl = QLabel("Total input token budget:")
        lbl.setToolTip(
            "Maximum total input tokens across ALL planner turns in this "
            "run. Set to 0 for unlimited. Each turn uses ~3000-8000 input "
            "tokens (system prompt + observation + history). A 20-step run "
            "might use ~100K-200K input tokens. Provider pricing changes "
            "over time; consult the selected provider's current pricing "
            "before choosing a large or unlimited budget."
        )
        r3.addWidget(lbl)
        self._spin_in_budget = QSpinBox()
        self._spin_in_budget.setRange(0, 100_000_000)
        self._spin_in_budget.setSingleStep(500_000)
        self._spin_in_budget.setValue(10_000_000)
        self._spin_in_budget.setSpecialValueText("unlimited")
        self._spin_in_budget.setToolTip(lbl.toolTip())
        r3.addWidget(self._spin_in_budget)
        r3.addStretch()
        cg.addLayout(r3)

        # Total output budget
        r4 = QHBoxLayout()
        lbl = QLabel("Total output token budget:")
        lbl.setToolTip(
            "Maximum total output tokens across ALL planner turns. "
            "Set to 0 for unlimited. Each turn produces ~200-2000 output "
            "tokens (reasoning + tool calls). Input/output rates vary by "
            "model and provider. Consult the selected provider's current "
            "pricing before choosing a "
            "large or unlimited budget."
        )
        r4.addWidget(lbl)
        self._spin_out_budget = QSpinBox()
        self._spin_out_budget.setRange(0, 50_000_000)
        self._spin_out_budget.setSingleStep(100_000)
        self._spin_out_budget.setValue(2_000_000)
        self._spin_out_budget.setSpecialValueText("unlimited")
        self._spin_out_budget.setToolTip(lbl.toolTip())
        r4.addWidget(self._spin_out_budget)
        r4.addStretch()
        cg.addLayout(r4)

        # Content flags
        r5 = QHBoxLayout()
        self._chk_science = QCheckBox("Include science reference")
        self._chk_science.setChecked(True)
        self._chk_science.setToolTip(
            "Include the ~3500-token physiological science reference in "
            "every planner prompt. Strongly recommended — this is the "
            "knowledge base the planner uses to make scientifically sound "
            "decisions about detection thresholds, QC interpretation, and "
            "signal review."
        )
        r5.addWidget(self._chk_science)
        self._chk_methods = QCheckBox("Include methods text")
        self._chk_methods.setChecked(True)
        self._chk_methods.setToolTip(
            "Include the generated methods text (study design, analysis "
            "pipeline description) in the planner prompt. Adds ~500-1000 "
            "tokens. Helps the planner understand the study context."
        )
        r5.addWidget(self._chk_methods)
        self._chk_provenance = QCheckBox("Include provenance")
        self._chk_provenance.setChecked(True)
        self._chk_provenance.setToolTip(
            "Include the provenance record (processing history, settings "
            "lineage) in the planner prompt. Adds ~200-500 tokens. Helps "
            "the planner understand what has already been done."
        )
        r5.addWidget(self._chk_provenance)
        r5.addStretch()
        cg.addLayout(r5)

        bg.addWidget(self._custom_widget)
        self._custom_widget.setVisible(False)

        # Token usage display (updated live during run)
        self._usage_label = QLabel("")
        self._usage_label.setStyleSheet("QLabel { color: #555; font-size: 11px; }")
        bg.addWidget(self._usage_label)

        self._budget_combo.currentTextChanged.connect(self._on_budget_changed)
        self._on_budget_changed(self._budget_combo.currentText())

        bl.addWidget(budget_group)

        layout.addWidget(briefing)

        # ── Live log ────────────────────────────────────────────────
        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumBlockCount(2000)
        layout.addWidget(self._log, 1)

        # ── Escalation area (hidden by default) ────────────────────
        self._escalation_widget = QWidget()
        el = QVBoxLayout(self._escalation_widget)
        el.setContentsMargins(0, 0, 0, 0)
        self._escalation_label = QLabel()
        self._escalation_label.setWordWrap(True)
        self._escalation_label.setStyleSheet(
            "QLabel { background: #fff3cd; color: #202124; padding: 8px; "
            "border-radius: 4px; }"
        )
        el.addWidget(self._escalation_label)
        esc_btns = QHBoxLayout()
        self._answer_edit = QLineEdit()
        self._answer_edit.setPlaceholderText("Type your answer...")
        esc_btns.addWidget(self._answer_edit, 1)
        self._answer_btn = QPushButton("Answer")
        self._answer_btn.clicked.connect(self._on_answer)
        esc_btns.addWidget(self._answer_btn)
        self._skip_btn = QPushButton("Skip")
        self._skip_btn.clicked.connect(self._on_skip_escalation)
        esc_btns.addWidget(self._skip_btn)
        el.addLayout(esc_btns)
        self._escalation_widget.setVisible(False)
        layout.addWidget(self._escalation_widget)

        # ── Progress + controls ────────────────────────────────────
        progress_row = QHBoxLayout()
        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 30)  # updated by set_step_budget()
        self._progress_bar.setValue(0)
        self._progress_bar.setFormat("Step %v / %m")
        progress_row.addWidget(self._progress_bar, 1)
        self._stage_label = QLabel("Ready")
        progress_row.addWidget(self._stage_label)
        layout.addLayout(progress_row)

        btn_row = QHBoxLayout()
        self._start_btn = QPushButton("Start Autonomy")
        self._start_btn.clicked.connect(self._on_start)
        btn_row.addWidget(self._start_btn)
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setEnabled(False)
        self._pause_btn.clicked.connect(self._on_pause_resume)
        btn_row.addWidget(self._pause_btn)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self._stop_btn)
        self._trace_btn = QPushButton("Open Full Trace")
        self._trace_btn.setEnabled(False)
        self._trace_btn.setToolTip(
            "Open the complete local AI intention/action trace after a run."
        )
        self._trace_btn.clicked.connect(self._on_open_full_trace)
        btn_row.addWidget(self._trace_btn)
        self._copy_prompt_btn = QPushButton("Copy Prompt to Clipboard")
        self._copy_prompt_btn.setToolTip(
            "Copy the configured autonomy prompt and current observation for "
            "an external AI chatbot. External chatbots can advise, but cannot "
            "operate Physiogazing directly."
        )
        self._copy_prompt_btn.clicked.connect(self._on_copy_prompt)
        btn_row.addWidget(self._copy_prompt_btn)
        btn_row.addStretch()
        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._close_btn)
        layout.addLayout(btn_row)

        # ── Flow controller ────────────────────────────────────────
        self._flow = None  # set by caller via set_flow()

    def done(self, result: int) -> None:
        """Stop any running flow before the dialog closes."""
        if self._flow is not None and self._flow.is_running:
            self._flow.request_stop()
        super().done(result)

    # ── public API ──────────────────────────────────────────────────

    def set_flow(self, flow) -> None:
        """Connect to an AutonomyFlow instance."""
        self._flow = flow
        flow.event_emitted.connect(self._on_event)
        flow.run_finished.connect(self._on_run_finished)
        flow.escalation_requested.connect(self._on_escalation)

    def set_external_prompt_builder(self, builder) -> None:
        """Register a callback that returns the external autonomy prompt."""

        self._external_prompt_builder = builder

    def is_study_mode(self) -> bool:
        """Return True if the user selected 'Entire study' scope."""
        return self._scope_combo.currentText() == "Entire study"

    def set_step_budget(self, max_steps: int) -> None:
        """Update the progress bar range to match the step budget."""
        self._progress_bar.setRange(0, max(1, max_steps))

    def set_export_root(self, root: str) -> None:
        """Set the operator-approved autonomy export directory."""
        self._export_root_edit.setText(str(root or "").strip())

    def get_export_root(self) -> str:
        """Return the operator-approved autonomy export directory."""
        return self._export_root_edit.text().strip()

    def _on_budget_changed(self, name: str) -> None:
        from nova_services.autonomy_runtime import TOKEN_BUDGET_PROFILES

        is_custom = (name == "custom")
        self._custom_widget.setVisible(is_custom)

        profile = TOKEN_BUDGET_PROFILES.get(name)
        if profile:
            self._budget_desc.setText(profile.description)
            # Populate custom fields from preset so user has a starting point
            self._spin_output.setValue(profile.max_output_tokens)
            self._spin_history.setValue(profile.history_depth)
            self._spin_in_budget.setValue(profile.total_input_budget)
            self._spin_out_budget.setValue(profile.total_output_budget)
            self._chk_science.setChecked(profile.include_science_reference)
            self._chk_methods.setChecked(profile.include_methods_text)
            self._chk_provenance.setChecked(profile.include_provenance)
        elif is_custom:
            self._budget_desc.setText(
                "Manual configuration. Adjust each parameter below. "
                "Hover over labels for explanations."
            )

        if name == "unlimited":
            self._budget_desc.setStyleSheet(
                "QLabel { color: #b45309; font-size: 11px; }"
            )
        else:
            self._budget_desc.setStyleSheet(
                "QLabel { color: #666; font-size: 11px; }"
            )

    def is_yolo_mode(self) -> bool:
        """Return True if YOLO profile is selected."""
        return self._profile_combo.currentText() == "YOLO"

    def get_charter_kwargs(self) -> dict:
        """Return kwargs to build a RunCharter from current UI state."""
        from nova_services.autonomy_runtime import (
            MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION,
            TokenBudgetProfile, YOLOStopConditions,
        )

        is_yolo = self.is_yolo_mode()
        budget_name = self._budget_combo.currentText()

        kwargs: dict = {
            "user_instructions": (
                self._instructions_edit.text().strip()
                or "Analyze all recordings to review-ready state"
            ),
            "clarification_policy": self._policy_combo.currentText(),
            "token_budget": budget_name,
            "autonomy_profile": "yolo" if is_yolo else "recommended",
            "maximum_autonomy_requested": is_yolo,
            "risk_acknowledged": bool(is_yolo and self._yolo_ack.isChecked()),
            "risk_notice_version": (
                MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION if is_yolo else ""
            ),
            "allow_provider_data_snippets": (
                self._raw_snippet_consent.isChecked()
            ),
        }

        if is_yolo:
            kwargs["max_steps_per_recording"] = 100
            kwargs["max_retries_per_action"] = 10
            kwargs["auto_export"] = True
            kwargs["yolo_stop_conditions"] = YOLOStopConditions()

        # Build custom profile from manual controls
        if budget_name == "custom":
            kwargs["custom_budget"] = TokenBudgetProfile(
                name="custom",
                max_output_tokens=self._spin_output.value(),
                include_science_reference=self._chk_science.isChecked(),
                include_methods_text=self._chk_methods.isChecked(),
                include_provenance=self._chk_provenance.isChecked(),
                history_depth=self._spin_history.value(),
                full_observation=True,
                total_input_budget=self._spin_in_budget.value(),
                total_output_budget=self._spin_out_budget.value(),
                description="Custom user-configured profile.",
            )

        return kwargs

    # ── slots ─────────────────────────────────────────────────────────

    def _on_start(self) -> None:
        if self._flow is None:
            self._log_line("ERROR: No autonomy flow configured.")
            return
        if self._flow.is_running:
            self._log_line("Run already in progress.")
            return
        if self.is_yolo_mode() and not self._yolo_ack.isChecked():
            QMessageBox.warning(
                self,
                "Confirm Maximum Autonomy",
                "YOLO mode requires acknowledging the maximum-autonomy "
                "risks before the run starts.",
            )
            return

        self._running = True
        self._start_btn.setEnabled(False)
        self._pause_btn.setText("Pause")
        self._pause_btn.setEnabled(True)
        self._stop_btn.setEnabled(True)
        self._instructions_edit.setEnabled(False)
        self._policy_combo.setEnabled(False)
        self._budget_combo.setEnabled(False)
        self._custom_widget.setEnabled(False)
        self._profile_combo.setEnabled(False)
        self._scope_combo.setEnabled(False)
        self._yolo_ack.setEnabled(False)
        self._raw_snippet_consent.setEnabled(False)
        self._export_root_widget.setEnabled(False)
        self._trace_btn.setEnabled(False)
        self._latest_trace_path = None
        self._stage_label.setText("Running...")
        self._log_line("=== Autonomy run started ===")

        # Initialize persistent report
        try:
            from nova_services.report_writer import autonomy_run_started
            from nova_services.autonomy_runtime import (
                MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION,
            )
            autonomy_run_started({
                "scope": self._scope_combo.currentText(),
                "profile": self._profile_combo.currentText(),
                "budget": self._budget_combo.currentText(),
                "maximum_autonomy_requested": self.is_yolo_mode(),
                "risk_acknowledged": bool(
                    self.is_yolo_mode() and self._yolo_ack.isChecked()
                ),
                "risk_notice_version": (
                    MAXIMUM_AUTONOMY_RISK_NOTICE_VERSION
                    if self.is_yolo_mode() else ""
                ),
                "allow_provider_data_snippets": (
                    self._raw_snippet_consent.isChecked()
                ),
            })
        except Exception:
            logger.warning("Failed to write autonomy run start report", exc_info=True)

        self.start_requested.emit()

    def _on_stop(self) -> None:
        if self._flow is not None:
            self._flow.request_stop()
            self._log_line("Stop requested — waiting for current action...")
            self._pause_btn.setEnabled(False)
            self._stop_btn.setEnabled(False)

    def _on_pause_resume(self) -> None:
        if self._flow is None or not self._flow.is_running:
            return
        if getattr(self._flow, "is_paused", False):
            self._flow.request_resume()
            self._pause_btn.setText("Pause")
            self._stage_label.setText("Resuming...")
            self._log_line("Resume requested.")
        else:
            self._flow.request_pause()
            self._pause_btn.setText("Resume")
            self._stage_label.setText("Pause requested")
            self._log_line(
                "Pause requested - autonomy will pause at the next safe boundary."
            )

    @Slot(str, dict)
    def _on_event(self, event_type: str, data: dict) -> None:
        try:
            from nova_services.report_writer import autonomy_event_recorded
            # The UI receives the raw event for ephemeral operator display;
            # report_writer owns the single persistent sanitization boundary.
            autonomy_event_recorded(event_type, data)
        except Exception:
            logger.warning(
                "Failed to record autonomy trace event", exc_info=True,
            )

        if event_type == "step_start":
            step = data.get("step", 0)
            self._progress_bar.setValue(step)
            self._stage_label.setText(f"Step {step}")

        elif event_type == "observation":
            stage = data.get("stage", "?")
            approved = data.get("signals_approved", 0)
            pending = data.get("signals_pending", 0)
            self._stage_label.setText(
                f"Stage: {stage} | Approved: {approved} | Pending: {pending}"
            )

        elif event_type == "plan":
            actions = data.get("actions", [])
            rationale = data.get("rationale", "")
            if data.get("error"):
                self._log_line(f"  PLAN ERROR: {data['error']}")
            else:
                self._log_line(f"  Plan: {', '.join(actions) or '(no actions)'}")
                if rationale and rationale.strip():
                    # Show full rationale (trimmed to 3 lines max)
                    lines = [
                        ln for ln in rationale.strip().split("\n")
                        if ln.strip()
                    ]
                    for line in lines[:3]:
                        self._log_line(f"    {line[:200]}")
                    if len(lines) > 3:
                        self._log_line(f"    ... ({len(lines) - 3} more lines)")

        elif event_type == "action":
            name = data.get("name", "?")
            params = data.get("params", {})
            params_str = ", ".join(
                f"{k}={v}" for k, v in params.items()
            ) if params else ""
            self._log_line(f"  > {name}({params_str})")

        elif event_type == "action_result":
            action = data.get("action", "?")
            success = data.get("success", False)
            message = data.get("message", "") or ""
            error = data.get("error", "") or ""
            if not success and error:
                self._log_line(f"    ERROR: {error[:200]}")
            elif not success:
                self._log_line(f"    FAILED: {action} (no details)")
            elif message:
                # For eval scoring, format the results prominently
                if action == "score_eval_result":
                    self._log_eval_score(message)
                elif action == "run_eval_scenario":
                    self._log_eval_scenario(message)
                elif action not in ("observe_state",):
                    # Show compact summary for non-trivial actions
                    # (skip observe_state which produces very large output)
                    first_line = message.split("\n")[0][:160]
                    if first_line.strip():
                        self._log_line(f"    Result: {first_line}")

        elif event_type == "verdict":
            action = data.get("action", "?")
            status = data.get("status", "?")
            reason = data.get("reason", "")
            icon = {"success": "+", "improved": "+", "no_change": "~",
                    "degraded": "!", "failed": "X", "rejected": "-"}.get(
                status, "?"
            )
            line = f"  [{icon}] {action}: {status}"
            if reason:
                line += f" — {reason[:80]}"
            self._log_line(line)

        elif event_type == "step_end":
            outcome = data.get("outcome", "?")
            step = data.get("step", 0)
            self._log_line(f"  Step {step} complete: {outcome}")

        elif event_type == "token_usage":
            try:
                total = max(int(data.get("total_tokens", 0)), 0)
            except (TypeError, ValueError):
                total = 0
            try:
                turns = max(int(data.get("turns", 0)), 0)
            except (TypeError, ValueError):
                turns = 0
            parts = [f"Tokens: {total:,} ({turns} turns)"]
            try:
                cost = float(data.get("estimated_cost_usd"))
            except (TypeError, ValueError):
                cost = 0.0
            if math.isfinite(cost) and cost > 0:
                parts[0] = f"Tokens: {total:,} ({turns} turns, ~${cost:.3f})"
            try:
                remaining_in = int(data.get("budget_remaining_input"))
            except (TypeError, ValueError):
                remaining_in = None
            if remaining_in is not None:
                parts.append(f"budget remaining: {remaining_in:,} input")
            self._usage_label.setText("  |  ".join(parts))

        elif event_type == "paused":
            self._pause_btn.setText("Resume")
            self._pause_btn.setEnabled(True)
            self._stage_label.setText("Paused")
            self._log_line("  Paused.")

        elif event_type == "resumed":
            self._pause_btn.setText("Pause")
            self._pause_btn.setEnabled(True)
            self._stage_label.setText("Running...")
            self._log_line("  Resumed.")

        elif event_type == "recording_start":
            rec_id = data.get("recording_id", "?")
            idx = data.get("index", 0)
            total = data.get("total", 0)
            self._log_line(
                f"\n--- Recording {idx}/{total}: {rec_id} ---"
            )
            self._stage_label.setText(
                f"Recording {idx}/{total}: {rec_id}"
            )

        elif event_type == "recording_end":
            rec_id = data.get("recording_id", "?")
            status = data.get("status", "?")
            steps = data.get("steps", 0)
            self._log_line(
                f"--- Recording {rec_id}: {status} ({steps} steps) ---"
            )

        elif event_type == "study_end":
            analyzed = data.get("analyzed", 0)
            blocked = data.get("blocked", 0)
            failed = data.get("failed", 0)
            total = data.get("total_recordings", 0)
            self._log_line(
                f"\n=== Study complete: {analyzed} analyzed, "
                f"{blocked} blocked, {failed} failed "
                f"(of {total} total) ==="
            )

        # ── Phase 6: YOLO meta-iteration events ───────────────────
        elif event_type == "yolo_start":
            max_att = data.get("max_attempts", "?")
            rec_count = data.get("recording_count", "?")
            self._log_line(
                f"\n=== YOLO meta-iteration started "
                f"(max {max_att} attempts, {rec_count} recordings) ==="
            )

        elif event_type == "yolo_attempt_start":
            attempt = data.get("attempt", "?")
            max_att = data.get("max_attempts", "?")
            self._log_line(
                f"\n--- YOLO Attempt {attempt}/{max_att} ---"
            )
            self._stage_label.setText(
                f"YOLO Attempt {attempt}/{max_att}"
            )

        elif event_type == "yolo_attempt_end":
            attempt = data.get("attempt", "?")
            rate = data.get("success_rate", 0)
            successes = data.get("successes", 0)
            total = data.get("total", 0)
            self._log_line(
                f"--- Attempt {attempt}: "
                f"{successes}/{total} succeeded ({rate:.0%}) ---"
            )

        elif event_type == "yolo_stop":
            reason = data.get("reason", "?")
            self._log_line(f"  YOLO stop: {reason}")

        elif event_type == "yolo_end":
            status = data.get("final_status", "?")
            reason = data.get("reason", "")
            wall = data.get("total_wall_clock_seconds", 0)
            self._log_line(
                f"\n=== YOLO complete: {status} "
                f"({wall:.0f}s wall clock) ==="
            )
            if reason:
                self._log_line(f"    Reason: {reason}")

    @Slot(dict)
    def _on_run_finished(self, result: dict) -> None:
        # Normalize: YOLO results use "final_status", standard use "status"
        status = result.get("status") or result.get("final_status", "?")
        reason = result.get("reason", "")
        steps = result.get("steps_taken", 0)

        self._log_line(f"\n=== Run finished: {status} ({steps} steps) ===")
        if reason:
            self._log_line(f"    Reason: {reason}")

        # Write persistent reports
        try:
            from nova_services.report_writer import (
                autonomy_run_finished,
                get_latest_autonomy_trace_path,
            )
            autonomy_run_finished(result)
            trace_path = get_latest_autonomy_trace_path()
            if trace_path.exists():
                self._latest_trace_path = trace_path
                self._trace_btn.setEnabled(True)
                self._log_line(f"    Full AI trace: {trace_path}")
        except Exception:
            logger.warning("Failed to write autonomy run finish report", exc_info=True)

        self._running = False
        self._start_btn.setEnabled(True)
        self._pause_btn.setText("Pause")
        self._pause_btn.setEnabled(False)
        self._stop_btn.setEnabled(False)
        self._instructions_edit.setEnabled(True)
        self._policy_combo.setEnabled(True)
        self._budget_combo.setEnabled(True)
        self._custom_widget.setEnabled(True)
        self._profile_combo.setEnabled(True)
        self._scope_combo.setEnabled(True)
        self._yolo_ack.setEnabled(True)
        self._export_root_widget.setEnabled(True)
        # Ingest, export, and evaluation do not support YOLO.  Re-apply the
        # scope constraint after unlocking the controls so a completed run
        # cannot leave the unsupported profile selector enabled.
        self._on_scope_changed(self._scope_combo.currentText())
        self._stage_label.setText(f"Finished: {status}")

    def _on_open_full_trace(self) -> None:
        """Open the latest full autonomy trace in the system viewer."""
        trace_path = self._latest_trace_path
        if trace_path is None:
            try:
                from nova_services.report_writer import get_latest_autonomy_trace_path
                trace_path = get_latest_autonomy_trace_path()
            except Exception:
                trace_path = None
        if trace_path is None or not trace_path.exists():
            QMessageBox.information(
                self,
                "No Trace Yet",
                "Run autonomous analysis before opening the full AI trace.",
            )
            return
        opened = QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(trace_path)),
        )
        if not opened:
            QMessageBox.warning(
                self,
                "Could Not Open Trace",
                f"Open this file manually:\n{trace_path}",
            )

    def _on_copy_prompt(self) -> None:
        if not callable(self._external_prompt_builder):
            QMessageBox.information(
                self,
                "Prompt Unavailable",
                "The autonomy prompt builder is not configured yet.",
            )
            return
        try:
            prompt = str(self._external_prompt_builder() or "")
        except Exception as exc:
            logger.exception("Failed to build autonomy external prompt")
            QMessageBox.warning(
                self,
                "Could Not Copy Prompt",
                f"Could not generate the autonomy prompt:\n{exc}",
            )
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(prompt)
        original_text = self._copy_prompt_btn.text()
        self._copy_prompt_btn.setText("Copied!")
        self._copy_prompt_btn.setEnabled(False)

        def _restore_button() -> None:
            try:
                self._copy_prompt_btn.setText(original_text)
                self._copy_prompt_btn.setEnabled(True)
            except RuntimeError:
                pass

        from PySide6.QtCore import QTimer
        QTimer.singleShot(1500, _restore_button)

    @Slot(str)
    def _on_escalation(self, question: str) -> None:
        self._escalation_label.setText(f"Agent asks: {question}")
        self._escalation_widget.setVisible(True)
        self._answer_edit.setFocus()
        self._log_line(f"  ? ESCALATION: {question}")

    def _on_answer(self) -> None:
        answer = self._answer_edit.text().strip()
        if not answer:
            return
        self._log_line(f"    Answer: {answer}")
        self._escalation_widget.setVisible(False)
        self._answer_edit.clear()
        # The runtime returns "escalated" status when it needs an answer,
        # ending the run.  Re-running with the answer noted in the charter
        # is the current resume path.  Log a notice so the operator knows.
        self._log_line(
            "    (Note: answer recorded. Click Start to re-run with this context.)"
        )
        logger.info("Escalation answer recorded: %s", answer)

    def _on_skip_escalation(self) -> None:
        self._log_line("    Escalation skipped.")
        self._escalation_widget.setVisible(False)
        self._answer_edit.clear()

    # ── helpers ─────────────────────────────────────────────────────

    def _on_profile_changed(self, profile: str) -> None:
        """Update UI defaults when autonomy profile changes."""
        is_yolo = (profile == "YOLO")
        self._yolo_notice_widget.setVisible(is_yolo)
        if is_yolo:
            self._policy_combo.setCurrentText("best_effort_no_questions")
            self._budget_combo.setCurrentText("yolo")
            self._progress_bar.setMaximum(100)
        else:
            self._yolo_ack.setChecked(False)
            self._policy_combo.setCurrentText("bounded_questions")
            if self._budget_combo.currentText() == "yolo":
                self._budget_combo.setCurrentText("generous")
            self._progress_bar.setMaximum(30)
        self._sync_export_root_visibility()

    def _sync_export_root_visibility(self) -> None:
        """Show the explicit write root whenever this run may export."""
        self._export_root_widget.setVisible(
            self.is_export_mode() or self.is_yolo_mode()
        )

    def _on_scope_changed(self, scope: str) -> None:
        """Show/hide folder input and dossier when scope changes."""
        is_ingest = (scope == "Ingest from folder")
        is_export = (scope == "Export study")
        is_eval = (scope == "Evaluate Agent")
        # YOLO mode is only supported for standard analysis scopes.
        if is_ingest or is_export or is_eval:
            if self._profile_combo.currentText() == "YOLO":
                self._profile_combo.setCurrentText("Recommended")
            self._profile_combo.setEnabled(False)
        else:
            self._profile_combo.setEnabled(True)
        self._folder_widget.setVisible(is_ingest)
        self._eval_widget.setVisible(is_eval)
        self._sync_export_root_visibility()
        snippet_consent_applicable = not (is_export or is_eval)
        if not snippet_consent_applicable:
            self._raw_snippet_consent.setChecked(False)
        self._raw_snippet_consent.setEnabled(
            snippet_consent_applicable and not self._running
        )
        if is_eval:
            self._raw_snippet_consent.setToolTip(
                "Provider data-inspection tools remain off during evaluation. "
                "Synthetic scenario scoring uses deterministic local data."
            )
        else:
            self._raw_snippet_consent.setToolTip(
                "Unchecked (default): autonomy cannot inspect actual signal "
                "values or source-file contents.\n\n"
                "If checked, an action may send up to 200 signal values, up "
                "to 200 source-file lines, or an ingest-classification "
                "snippet capped at 50 lines / 5,000 characters to the "
                "configured AI provider. Snippets can contain sensitive "
                "research data."
            )
        if not is_ingest:
            self._dossier_widget.setVisible(False)
        # Update instructions default
        current = self._instructions_edit.text()
        if is_eval:
            self._load_scenarios_if_needed()
            self._on_scenario_changed()
        elif is_ingest:
            self._instructions_edit.setText(
                "Scan the folder, organize recordings into participants "
                "and sessions, and create a study."
            )
        elif is_export:
            self._instructions_edit.setText(
                "Validate export readiness, preview the output, and "
                "export the study results."
            )
        else:
            if any(phrase in current for phrase in (
                "Scan the folder", "Validate export readiness",
                "Run evaluation scenario",
            )):
                self._instructions_edit.setText(
                    "Analyze all recordings to review-ready state"
                )

    def _on_browse_folder(self) -> None:
        """Open a folder picker for ingest mode."""
        folder = QFileDialog.getExistingDirectory(
            self, "Select Data Folder",
        )
        if folder:
            self._folder_edit.setText(folder)
            # Auto-scan and show dossier
            self._build_ingest_dossier(folder)

    def _on_browse_export_root(self) -> None:
        """Open a folder picker for the autonomy write boundary."""
        root = QFileDialog.getExistingDirectory(
            self,
            "Select Autonomy Export Root",
            self.get_export_root(),
        )
        if root:
            self.set_export_root(root)

    def _build_ingest_dossier(self, folder_path: str) -> None:
        """Scan the folder and build a pre-briefing dossier."""
        from nova_services.workflow_actions import scan_folder

        self._log_line(f"Scanning folder: {folder_path}")
        result = scan_folder(folder_path)

        if not result.success:
            import html as _html
            self._dossier_label.setText(
                f"<b>Scan failed:</b> {_html.escape(str(result.error))}"
            )
            self._dossier_label.setStyleSheet(
                "QLabel { background: #fde8e8; color: #202124; padding: 8px; "
                "border-radius: 4px; font-size: 12px; }"
            )
            self._dossier_widget.setVisible(True)
            return

        # Store for later use
        self._ingest_scan_result = result

        # Build dossier text
        summary = result.summary
        total = summary.get("total_recordings", 0)
        by_format = summary.get("by_format", {})
        low_conf = summary.get("low_confidence_count", 0)

        format_parts = [f"{v} {k}" for k, v in sorted(by_format.items())]
        dossier_lines = [
            f"<b>Folder scan complete:</b> {total} recordings found",
            f"<b>Formats:</b> {', '.join(format_parts) or 'none'}",
        ]
        if low_conf > 0:
            dossier_lines.append(
                f"<b>Low confidence:</b> {low_conf} recordings "
                f"have uncertain participant ID or format"
            )

        # Show first few recordings (HTML-escaped to prevent rendering issues)
        import html as _html
        recordings = summary.get("recordings", [])[:8]
        if recordings:
            dossier_lines.append("<b>Preview:</b>")
            for r in recordings:
                pid = _html.escape(str(r.get("participant_id", "?")))
                slabel = _html.escape(str(r.get("session_label", "?")))
                fmt = _html.escape(str(r.get("format", "?")))
                conf = r.get("confidence", 0)
                files = r.get("filenames", [])
                fname = _html.escape(str(files[0])) if files else "?"
                conf_marker = "" if conf >= 0.7 else " [low confidence]"
                dossier_lines.append(
                    f"  {pid} / {slabel} — {fmt} — {fname}{conf_marker}"
                )
            if total > len(recordings):
                dossier_lines.append(
                    f"  ... and {total - len(recordings)} more"
                )

        self._dossier_label.setText("<br>".join(dossier_lines))
        self._dossier_label.setStyleSheet(
            "QLabel { background: #e8f4fd; color: #202124; padding: 8px; "
            "border-radius: 4px; font-size: 12px; }"
        )
        self._dossier_widget.setVisible(True)
        self._log_line(
            f"Dossier: {total} recordings, "
            f"{', '.join(format_parts)}"
        )

    def _load_scenarios_if_needed(self) -> None:
        """Populate scenario combo on first use (deferred from __init__)."""
        if self._scenarios_loaded:
            return
        self._scenarios_loaded = True
        # Block signals during population to avoid double-firing
        # _on_scenario_changed (addItem triggers currentIndexChanged).
        self._scenario_combo.blockSignals(True)
        try:
            from nova_services.workflow_actions import list_eval_scenarios
            scenarios = list_eval_scenarios()
            for name, info in scenarios.items():
                label = f"{name} [{info['tier']}] — {info['description']}"
                self._scenario_combo.addItem(label, name)
        except Exception:
            self._scenario_combo.addItem("(scenarios unavailable)", "")
        finally:
            self._scenario_combo.blockSignals(False)

    def _on_scenario_changed(self, _index: int = 0) -> None:
        """Update instructions when eval scenario changes."""
        scenario_name = self._scenario_combo.currentData() or ""
        if not scenario_name:
            self._instructions_edit.setText(
                "Evaluation scenarios are unavailable. "
                "Check that tests/simulation/ is accessible."
            )
            return
        self._instructions_edit.setText(
            f"Run evaluation scenario: {scenario_name}. "
            "Process the synthetic data through the full pipeline, "
            "then score your results and store lessons in memory."
        )

    def is_ingest_mode(self) -> bool:
        """Return True if the user selected 'Ingest from folder' scope."""
        return self._scope_combo.currentText() == "Ingest from folder"

    def is_export_mode(self) -> bool:
        """Return True if the user selected 'Export study' scope."""
        return self._scope_combo.currentText() == "Export study"

    def is_eval_mode(self) -> bool:
        """Return True if the user selected 'Evaluate Agent' scope."""
        return self._scope_combo.currentText() == "Evaluate Agent"

    def get_scenario_name(self) -> str:
        """Return the selected eval scenario name."""
        return self._scenario_combo.currentData() or ""

    def get_folder_path(self) -> str:
        """Return the folder path for ingest mode."""
        return self._folder_edit.text().strip()

    def _log_line(self, text: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.appendPlainText(f"[{ts}] {text}")
        # report_writer hashes this raw live text at the single persistence
        # boundary; keep the local widget detailed for the operator.
        try:
            from nova_services.report_writer import autonomy_log_line
            autonomy_log_line(text)
        except Exception:
            logger.debug("Failed to write autonomy log line to report", exc_info=True)

    def _log_eval_score(self, message: str) -> None:
        """Format and display eval score results prominently."""
        import json as _json
        self._log_line("")
        self._log_line("=" * 50)
        self._log_line("  EVALUATION RESULTS")
        self._log_line("=" * 50)
        try:
            score = _json.loads(message)
        except Exception:
            self._log_line(f"  {message[:300]}")
            return
        passed = score.get("passed", False)
        tier = score.get("tier", "?")
        threshold = score.get("tier_threshold", "?")
        sens = score.get("detection_sensitivity", 0)
        spec = score.get("detection_specificity", 0)
        pipeline = score.get("pipeline_complete", False)
        self._log_line(
            f"  Verdict: {'PASSED' if passed else 'FAILED'}  "
            f"(tier: {tier}, threshold: {threshold})"
        )
        self._log_line(
            f"  Pipeline complete: {'Yes' if pipeline else 'No'}"
        )
        self._log_line(
            f"  Detection sensitivity: {sens:.1%}  "
            f"(injected artifacts caught)"
        )
        self._log_line(
            f"  Detection specificity: {spec:.1%}  "
            f"(clean beats correctly unflagged)"
        )
        recovery = score.get("statistical_recovery", {})
        if recovery:
            ok = sum(
                1 for v in recovery.values()
                if isinstance(v, dict) and v.get("status") == "pass"
            )
            total = len(recovery)
            self._log_line(
                f"  Statistical recovery: {ok}/{total} columns "
                f"within tolerance"
            )
        self._log_line("=" * 50)
        self._log_line("")

    def _log_eval_scenario(self, message: str) -> None:
        """Format and display scenario generation results."""
        import json as _json
        self._log_line("")
        self._log_line("-" * 40)
        try:
            result = _json.loads(message)
        except Exception:
            self._log_line(f"  Scenario loaded: {message[:200]}")
            return
        name = result.get("scenario", "?")
        tier = result.get("tier", "?")
        desc = result.get("description", "")
        n_total = result.get("n_total_beats", 0)
        n_injected = result.get("n_injected_beats", 0)
        n_recs = result.get("n_recordings", 0)
        self._log_line(f"  Scenario: {name} [{tier}]")
        if desc:
            self._log_line(f"  {desc}")
        if n_total > 0:
            pct = n_injected / n_total
            self._log_line(
                f"  Beats: {n_total:,} total, "
                f"{n_injected:,} with injected artifacts ({pct:.1%})"
            )
        else:
            self._log_line(f"  Beats: {n_total} total")
        self._log_line(f"  Recordings: {n_recs}")
        self._log_line("-" * 40)
