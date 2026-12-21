"""
Unified export configuration dialog.

Lets the user choose the export scope (This Session / All Sessions),
one or more formats, and format-specific options before exporting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.dialogs.export_parameters_dialog import ExportParametersDialog
from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text


class ExportDialog(QDialog):
    """Unified export dialog with scope selector (This Session / All Sessions)."""

    _DELIMITERS = {
        "Comma (,)": ",",
        "Semicolon (;)": ";",
        "Tab": "\t",
        "Pipe (|)": "|",
    }
    _FORMAT_FILTERS = {
        "csv": "CSV files (*.csv)",
        "xlsx": "Excel files (*.xlsx)",
        "sav": "SPSS files (*.sav)",
        "html": "HTML files (*.html)",
        "markdown": "Markdown files (*.md)",
    }
    _FORMAT_BROWSE_SUFFIXES = {
        "csv": ".csv",
        "xlsx": ".xlsx",
        "sav": ".sav",
        "html": ".html",
        "markdown": ".md",
    }
    _STUDY_COMPATIBLE_FORMATS = {"csv", "xlsx", "sav"}
    _FORMAT_LABELS = {
        "csv": "CSV",
        "xlsx": "Excel",
        "sav": "SPSS",
        "html": "HTML",
        "markdown": "Markdown",
    }
    _BLOCKED_REPORT_SUFFIX = "__FAILED_EXPORT_REPORT"
    _BLOCKED_CSV_SUFFIX = "__CORRUPTED_BLOCKED"

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        session_available: bool = True,
        preview_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        initial_scope: str = "session",
        initial_options: Optional[Dict[str, Any]] = None,
        export_parameters: Optional[Set[str]] = None,
        export_signal_parameters: Optional[Dict[str, Set[str]]] = None,
        signal_names: Optional[List[str]] = None,
        focus_parameters: bool = False,
        focus_preview: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        available = self.screen().availableGeometry()
        self.resize(min(1040, available.width() - 32), min(680, available.height() - 64))
        self._session_available = session_available
        self._preview_callback = preview_callback
        self._scope_format_warning = ""
        self._initial_options = dict(initial_options or {})
        self._export_parameters = export_parameters
        self._export_signal_parameters = export_signal_parameters
        self._signal_names = list(signal_names or [])
        self._focus_parameters = bool(focus_parameters)
        self._focus_preview = bool(focus_preview)
        self._build_ui()
        # Apply initial scope before wiring signals to avoid double-updates
        if initial_scope == "study":
            self._radio_all.setChecked(True)
        else:
            self._radio_session.setChecked(True)
        if self._initial_options:
            self.set_options(self._initial_options)
        self._connect_signals()
        self._update_scope()
        self._update_action_labels()
        self._update_options_visibility()
        self._update_buttons_enabled()
        self._update_file_preview()
        self._update_guidance_text()
        self._update_required_field_hints()
        if self._focus_preview and self._btn_preview.isEnabled():
            self._btn_preview.setFocus()
        elif self._focus_parameters:
            self._parameters_panel.setFocus()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        body_layout = QHBoxLayout()
        body_layout.setSpacing(12)

        options_widget = QWidget()
        options_layout = QVBoxLayout(options_widget)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.setSpacing(10)

        options_scroll = QScrollArea()
        options_scroll.setWidgetResizable(True)
        options_scroll.setWidget(options_widget)
        options_scroll.setMinimumWidth(290)
        body_layout.addWidget(options_scroll, 2)

        # ── Scope selector ──────────────────────────────────────────
        scope_group = QGroupBox("Scope")
        scope_layout = QHBoxLayout(scope_group)
        scope_layout.setContentsMargins(8, 16, 8, 8)
        scope_layout.setSpacing(20)
        self._radio_session = QRadioButton("This Session")
        self._radio_all = QRadioButton("All Sessions")
        self._radio_session.setChecked(True)
        self._scope_button_group = QButtonGroup(self)
        self._scope_button_group.addButton(self._radio_session)
        self._scope_button_group.addButton(self._radio_all)
        scope_layout.addWidget(self._radio_session)
        scope_layout.addWidget(self._radio_all)
        scope_layout.addStretch()
        options_layout.addWidget(scope_group)

        fmt_group = QGroupBox("Formats")
        fmt_layout = QVBoxLayout(fmt_group)
        fmt_layout.setContentsMargins(8, 16, 8, 8)

        self._chk_csv = QCheckBox("CSV")
        self._chk_xlsx = QCheckBox("Excel (.xlsx)")
        self._chk_sav = QCheckBox("SPSS (.sav)")
        self._chk_html = QCheckBox("HTML")
        self._chk_md = QCheckBox("Markdown")
        self._chk_csv.setChecked(True)

        _FORMAT_HINTS = {
            self._chk_csv: "Portable delimited table",
            self._chk_xlsx: "Same as CSV but as an Excel workbook",
            self._chk_sav: "Direct import into IBM SPSS Statistics",
            self._chk_html: "Formatted table for reports and presentations",
            self._chk_md: "Plain-text table for lab notebooks and repositories",
        }

        for chk in (
            self._chk_csv,
            self._chk_xlsx,
            self._chk_sav,
            self._chk_html,
            self._chk_md,
        ):
            row_layout = QHBoxLayout()
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(8)
            row_layout.addWidget(chk)
            hint = QLabel(_FORMAT_HINTS.get(chk, ""))
            hint.setWordWrap(True)
            row_layout.addWidget(hint, stretch=1)
            fmt_layout.addLayout(row_layout)

        self._lbl_format_required = QLabel(
            "* Required: select at least one export format."
        )
        self._lbl_format_required.setWordWrap(True)
        self._lbl_format_required.setStyleSheet(
            "color: #ff6b6b; font-size: 8pt; font-weight: 600;"
        )
        self._lbl_format_required.setVisible(False)
        fmt_layout.addWidget(self._lbl_format_required)

        options_layout.addWidget(fmt_group)

        self._csv_group = QGroupBox("CSV Options")
        csv_layout = QFormLayout(self._csv_group)
        csv_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        csv_layout.setContentsMargins(8, 16, 8, 8)

        self._cmb_delimiter = QComboBox()
        self._cmb_delimiter.addItems(list(self._DELIMITERS.keys()))
        csv_layout.addRow("Delimiter:", self._cmb_delimiter)

        options_layout.addWidget(self._csv_group)

        self._long_org_group = QGroupBox("All Sessions Row Layout")
        long_org_layout = QVBoxLayout(self._long_org_group)
        long_org_layout.setContentsMargins(8, 16, 8, 8)

        self._chk_layout_participant = QCheckBox(
            "Full wide (one participant per row)"
        )
        self._chk_layout_session = QCheckBox("One session per row")
        self._chk_layout_segment = QCheckBox("One segment per row")
        self._chk_layout_segment.setChecked(True)
        self._long_org_checkboxes = {
            "participant": self._chk_layout_participant,
            "session": self._chk_layout_session,
            "segment": self._chk_layout_segment,
        }
        for checkbox in self._long_org_checkboxes.values():
            long_org_layout.addWidget(checkbox)
        self._lbl_row_layout_required = QLabel(
            "* Required: select at least one row layout."
        )
        self._lbl_row_layout_required.setWordWrap(True)
        self._lbl_row_layout_required.setStyleSheet(
            "color: #ff6b6b; font-size: 8pt; font-weight: 600;"
        )
        self._lbl_row_layout_required.setVisible(False)
        long_org_layout.addWidget(self._lbl_row_layout_required)

        options_layout.addWidget(self._long_org_group)

        self._num_group = QGroupBox("Numeric Options")
        num_layout = QFormLayout(self._num_group)
        num_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        num_layout.setContentsMargins(8, 16, 8, 8)

        self._spn_precision = QDoubleSpinBox()
        self._spn_precision.setRange(-1, 15)
        self._spn_precision.setDecimals(0)
        self._spn_precision.setSpecialValueText("Per metric")
        self._spn_precision.setValue(-1)
        precision_col = QVBoxLayout()
        precision_col.setSpacing(2)
        precision_col.addWidget(self._spn_precision)
        precision_hint = QLabel("Choose decimal places or keep the default for each metric.")
        precision_hint.setWordWrap(True)
        precision_col.addWidget(precision_hint)
        num_layout.addRow("Float precision:", precision_col)

        options_layout.addWidget(self._num_group)

        self._data_group = QGroupBox("Data Options")
        data_layout = QVBoxLayout(self._data_group)
        data_layout.setContentsMargins(8, 16, 8, 8)

        self._chk_long_format = QCheckBox()
        data_layout.addWidget(self._chk_long_format)

        self._chk_raw_features = QCheckBox("Include raw metrics")
        data_layout.addWidget(self._chk_raw_features)

        options_layout.addWidget(self._data_group)

        self._artifact_group = QGroupBox("Artifacts")
        artifact_layout = QVBoxLayout(self._artifact_group)
        artifact_layout.setContentsMargins(8, 16, 8, 8)

        self._chk_comparison_pngs = QCheckBox("Save comparison PNGs")
        artifact_layout.addWidget(self._chk_comparison_pngs)

        options_layout.addWidget(self._artifact_group)

        path_group = QGroupBox("Output")
        path_layout = QVBoxLayout(path_group)
        path_layout.setContentsMargins(8, 16, 8, 8)

        row = QHBoxLayout()
        self._edit_path = QLineEdit()
        self._edit_path.setAccessibleName("Output filename")
        self._edit_path.setPlaceholderText("Select or type output file...")
        row.addWidget(self._edit_path)

        self._btn_browse = QPushButton("Browse...")
        row.addWidget(self._btn_browse)
        path_layout.addLayout(row)

        self._lbl_output_required = QLabel(
            "* Required: choose an output file before exporting."
        )
        self._lbl_output_required.setWordWrap(True)
        self._lbl_output_required.setStyleSheet(
            "color: #ff6b6b; font-size: 8pt; font-weight: 600;"
        )
        path_layout.addWidget(self._lbl_output_required)

        self._lbl_files = QLabel("")
        self._lbl_files.setWordWrap(True)
        self._lbl_files.setCursor(Qt.CursorShape.PointingHandCursor)
        self._lbl_files.mousePressEvent = self._on_file_preview_clicked
        path_layout.addWidget(self._lbl_files)

        options_layout.addWidget(path_group)

        self._lbl_guidance = QLabel("")
        self._lbl_guidance.setWordWrap(True)
        options_layout.addWidget(self._lbl_guidance)
        options_layout.addStretch()

        params_group = QGroupBox("Parameters")
        params_layout = QVBoxLayout(params_group)
        params_layout.setContentsMargins(8, 16, 8, 8)
        self._parameters_panel = ExportParametersDialog(
            current_selection=self._export_parameters,
            signal_parameters=self._export_signal_parameters,
            signal_names=self._signal_names,
            parent=self,
            embedded=True,
        )
        params_layout.addWidget(self._parameters_panel)
        body_layout.addWidget(params_group, 3)

        layout.addLayout(body_layout, 1)

        btn_layout = QHBoxLayout()

        self._btn_preview = QPushButton("Show Preview")
        self._btn_preview.setEnabled(False)
        btn_layout.addWidget(self._btn_preview)

        btn_layout.addStretch()

        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._btn_export = self._btn_box.button(QDialogButtonBox.StandardButton.Ok)
        self._btn_export.setText("Export This Session")
        self._btn_export.setProperty("accent", True)
        self._btn_export.setEnabled(False)
        btn_layout.addWidget(self._btn_box)

        layout.addLayout(btn_layout)

        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        apply_tooltip(
            self._chk_csv,
            "Export the selected measurements in a delimited table.",
            "Most portable export format. Uses the delimiter and Float precision selected "
            "below. NaN values become empty cells; any string cell that starts with '=', "
            "'+', '-', '@', tab or carriage return is prefixed with a single-quote to prevent "
            "spreadsheet formula injection (without altering the underlying data). This is "
            "the format to pick for R / pandas / generic statistics workflows.",
        )
        apply_tooltip(
            self._chk_xlsx,
            "Export the selected measurements to an Excel workbook (.xlsx).",
            "Use the row layout and parameter controls to choose the rows and columns.",
        )
        apply_tooltip(
            self._chk_sav,
            "IBM SPSS Statistics data file (.sav) for direct import.",
            "Column labels, measurement levels, and missing-value codes are preserved where "
            "the SPSS pyreadstat writer supports them. Use when the next step in your pipeline "
            "is SPSS; otherwise CSV or XLSX are more portable.",
        )
        apply_tooltip(
            self._chk_html,
            "Save the selected results as HTML.",
            "Wide session reports group the selected values by segment. "
            "Long exports use the selected table layout.",
        )
        apply_tooltip(
            self._chk_md,
            "Markdown document suitable for lab notebooks, GitHub, and text-based reports.",
            "Produces a table-rendered version of the session export — good for pasting into "
            "issue trackers or for diff-friendly version control.",
        )
        apply_tooltip(
            self._cmb_delimiter,
            "Choose the column separator used by every CSV-family export.",
            "Comma is the international default. Use semicolon in European locales where the "
            "system list-separator is set to ';'. Tab is helpful when fields may contain commas. "
            "Pipe is useful in unusual cases but breaks many downstream tools. This setting also "
            "applies to CSV output in either wide or long row format.",
        )
        apply_tooltip(
            self._long_org_group,
            "Choose one or more All Sessions row layouts.",
            "Each checked layout is written for every selected file format. "
            "Full wide writes one participant per row and prefixes metrics by session and segment. "
            "One session per row prefixes metrics by segment. One segment per row preserves "
            "participant, session, and segment as row identity columns.",
        )
        apply_tooltip(
            self._spn_precision,
            "Decimal places for floating-point values in tabular exports.",
            "The default uses the per-metric precision "
            "contract (central tendency = 3 dp, SD/ARV = 3 dp, coefficient of variation = 2 dp, "
            "percentages = 2 dp, frequency-domain power = 4 dp, bootstrap CI = 4 dp, integer "
            "counts = 0, segment times = 3 dp). Enter a numeric value only when you need "
            "one global override, such as 10-12 dp for bit-level reproducibility checks.",
        )
        apply_tooltip(
            self._chk_raw_features,
            "Compare cleaned metrics with the same metrics from the original observations.",
            "Columns starting with raw_ use the original values without corrections, fills, "
            "QC masks or manual exclusions. Both calculations use the same windows and "
            "review decisions.",
        )
        apply_tooltip(
            self._chk_comparison_pngs,
            "Generate per-signal raw-vs-corrected comparison PNGs and a manifest next to the "
            "export.",
            "Writes one PNG per signal into a sibling folder of the chosen output file, plus a "
            "JSON manifest linking each PNG to its signal ID, segment, and the parameters used. "
            "Size grows with signal count and duration — disable for batch exports if disk space "
            "is tight.",
        )
        apply_tooltip(
            self._edit_path,
            "The base output path that will be written to disk.",
            "Edit the folder or filename directly, or use Browse. One file per selected "
            "format will be created by changing the suffix (e.g. .csv, .xlsx, .sav). "
            "If this field is empty, Export will explain that a base output file is required.",
        )
        apply_tooltip(
            self._btn_browse,
            "Browse for a base output filename.",
            "The file list shows the filenames derived from this base name. "
            "Choose an unused name to create a separate export.",
        )
        apply_tooltip(
            self._lbl_files,
            "Click to edit the output filename.",
            "Focuses the output path field and selects the filename stem so it can be renamed quickly.",
        )

    def _connect_signals(self) -> None:
        self._radio_session.toggled.connect(self._on_scope_toggled)
        self._radio_all.toggled.connect(self._on_scope_toggled)

        for chk in (
            self._chk_csv,
            self._chk_long_format,
            self._chk_xlsx,
            self._chk_sav,
            self._chk_html,
            self._chk_md,
        ):
            chk.toggled.connect(self._update_options_visibility)
            chk.toggled.connect(self._update_buttons_enabled)
            chk.toggled.connect(self._update_file_preview)
            chk.toggled.connect(self._update_guidance_text)
            chk.toggled.connect(self._update_action_labels)
            chk.toggled.connect(self._update_required_field_hints)

        self._chk_long_format.toggled.connect(self._update_scope)
        self._chk_comparison_pngs.toggled.connect(self._update_file_preview)
        self._chk_comparison_pngs.toggled.connect(self._update_guidance_text)
        self._chk_raw_features.toggled.connect(self._update_guidance_text)
        for checkbox in self._long_org_checkboxes.values():
            checkbox.toggled.connect(self._update_buttons_enabled)
            checkbox.toggled.connect(self._update_file_preview)
            checkbox.toggled.connect(self._update_guidance_text)
            checkbox.toggled.connect(self._update_required_field_hints)
        self._btn_browse.clicked.connect(self._browse)
        self._btn_box.accepted.connect(self.accept)
        self._btn_box.rejected.connect(self.reject)
        self._btn_preview.clicked.connect(self._on_preview_clicked)
        self._edit_path.textChanged.connect(lambda _: self._update_buttons_enabled())
        self._edit_path.textChanged.connect(lambda _: self._update_file_preview())
        self._edit_path.textChanged.connect(lambda _: self._update_required_field_hints())

    def _selected_long_row_organizations(self) -> List[str]:
        return [
            key
            for key in ("participant", "session", "segment")
            if self._long_org_checkboxes[key].isChecked()
        ]

    def _set_long_row_organizations(self, organizations: object) -> None:
        selected = {
            str(value).strip().lower()
            for value in (organizations or [])
            if str(value).strip().lower() in self._long_org_checkboxes
        }
        for key, checkbox in self._long_org_checkboxes.items():
            checkbox.setChecked(key in selected)

    def _has_required_row_layout_selection(self) -> bool:
        return not (
            self._radio_all.isChecked()
            and self._chk_long_format.isChecked()
            and not self._selected_long_row_organizations()
        )

    def set_options(self, options: Dict[str, Any]) -> None:
        """Apply previously saved export dialog options."""
        if not isinstance(options, dict):
            return

        scope = str(options.get("scope", "")).strip().lower()
        if scope == "study":
            self._radio_all.setChecked(True)
        elif scope == "session" and self._session_available:
            self._radio_session.setChecked(True)

        if "formats" in options:
            raw_formats = options.get("formats") or []
            selected = {
                str(fmt).strip().lower()
                for fmt in raw_formats
                if str(fmt).strip()
            }
            self._chk_csv.setChecked("csv" in selected)
            self._chk_xlsx.setChecked("xlsx" in selected)
            self._chk_sav.setChecked("sav" in selected)
            self._chk_html.setChecked("html" in selected)
            self._chk_md.setChecked("markdown" in selected)

        row_format = str(options.get("row_format", "") or "").strip().lower()
        if row_format in {"wide", "long"}:
            self._chk_long_format.setChecked(row_format == "long")

        if "path" in options:
            self._edit_path.setText(str(options.get("path") or ""))

        if "float_precision" in options:
            try:
                precision = options.get("float_precision")
                self._spn_precision.setValue(
                    -1 if precision in (None, "", "per_metric") else int(precision),
                )
            except (TypeError, ValueError):
                pass

        if "long_row_organizations" in options:
            self._set_long_row_organizations(
                options.get("long_row_organizations"),
            )

        if "include_raw_features" in options:
            self._chk_raw_features.setChecked(bool(options.get("include_raw_features")))
        if "generate_comparison_pngs" in options:
            self._chk_comparison_pngs.setChecked(
                bool(options.get("generate_comparison_pngs"))
            )

        if "delimiter" in options:
            delimiter = str(options.get("delimiter") or "")
            for idx in range(self._cmb_delimiter.count()):
                label = self._cmb_delimiter.itemText(idx)
                if self._DELIMITERS.get(label) == delimiter:
                    self._cmb_delimiter.setCurrentIndex(idx)
                    break

        self._update_scope()
        self._update_action_labels()
        self._update_options_visibility()
        self._update_buttons_enabled()
        self._update_file_preview()
        self._update_guidance_text()
        self._update_required_field_hints()

    def _on_scope_toggled(self, _checked: bool = False) -> None:
        self._update_scope()
        self._update_action_labels()
        self._update_options_visibility()
        self._update_buttons_enabled()
        self._update_file_preview()
        self._update_guidance_text()
        self._update_required_field_hints()

    def _scope_format_compat_issues(
        self,
        *,
        scope: str | None = None,
        formats: List[str] | None = None,
    ) -> List[str]:
        scope_value = scope or ("study" if self._radio_all.isChecked() else "session")
        selected = list(formats) if formats is not None else self._selected_formats()
        if scope_value != "study":
            return []
        compatible_formats = set(self._STUDY_COMPATIBLE_FORMATS)
        long_format = getattr(self, "_chk_long_format", None)
        if long_format is not None and long_format.isChecked():
            compatible_formats.update({"html", "markdown"})
        unsupported = [
            fmt for fmt in selected
            if fmt not in compatible_formats
        ]
        if not unsupported:
            return []
        labels = ", ".join(
            self._FORMAT_LABELS.get(fmt, fmt) for fmt in unsupported
        )
        return [
            "All Sessions export does not support "
            f"{labels}. Use This Session or clear those format selections."
        ]

    def _study_scope_option_compat_issues(self) -> List[str]:
        return []

    def _validate_scope_format_compat(self) -> bool:
        return not self._scope_format_compat_issues()

    def _update_scope(self) -> None:
        """Show/hide widgets that are scope-specific."""
        is_study = self._radio_all.isChecked()
        cleared_formats: List[str] = []
        self._parameters_panel.set_export_layout(
            study=is_study, long=self._chk_long_format.isChecked(),
        )
        self._chk_long_format.setText(
            "Choose row layouts" if is_study else "One row per segment"
        )
        apply_tooltip(
            self._chk_long_format,
            "Choose one or more layouts for every format. The default is one row per participant."
            if is_study else
            "Write one row per segment. Leave unchecked for one wide row per session.",
        )
        # Preview is a session-only feature; artifact options stay visible for
        # the study-wide per-recording snapshot pass.
        self._btn_preview.setVisible(not is_study)
        # HTML / Markdown are report formats for wide study export, but long
        # format can write them as ordinary table files.
        for chk in (self._chk_html, self._chk_md):
            if is_study and not self._chk_long_format.isChecked():
                if chk.isChecked():
                    if chk is self._chk_html:
                        cleared_formats.append("html")
                    elif chk is self._chk_md:
                        cleared_formats.append("markdown")
                    chk.setChecked(False)
                chk.setEnabled(False)
            else:
                chk.setEnabled(True)
        self._chk_sav.setEnabled(True)
        if not is_study:
            self._scope_format_warning = ""
        elif cleared_formats:
            labels = ", ".join(
                self._FORMAT_LABELS.get(fmt, fmt) for fmt in cleared_formats
            )
            self._scope_format_warning = (
                "All Sessions export does not support "
                f"{labels}; those selections were cleared."
            )
        elif self._chk_long_format.isChecked():
            self._scope_format_warning = ""

    def _selected_formats(self) -> List[str]:
        fmts: List[str] = []
        if self._chk_csv.isChecked():
            fmts.append("csv")
        if self._chk_xlsx.isChecked():
            fmts.append("xlsx")
        if self._chk_sav.isChecked():
            fmts.append("sav")
        if self._chk_html.isChecked():
            fmts.append("html")
        if self._chk_md.isChecked():
            fmts.append("markdown")
        return fmts

    def _has_valid_scope(self) -> bool:
        if self._radio_all.isChecked():
            return True  # study availability validated by the main window after accept
        return self._session_available

    def _update_options_visibility(self, _checked: bool = False) -> None:
        fmts = self._selected_formats()
        is_study = self._radio_all.isChecked()
        has_delimited_text = "csv" in fmts
        has_data = bool({"csv", "xlsx", "sav", "html", "markdown"} & set(fmts))

        self._csv_group.setVisible(has_delimited_text)
        self._long_org_group.setVisible(is_study and self._chk_long_format.isChecked())
        self._num_group.setVisible(has_data)
        self._data_group.setVisible(has_data)
        self._artifact_group.setVisible(True)

    def _update_buttons_enabled(self, _checked: bool = False) -> None:
        valid_scope = self._has_valid_scope()
        compatible_scope_format = self._validate_scope_format_compat()

        self._btn_export.setEnabled(
            valid_scope
            and compatible_scope_format
            and self._has_required_row_layout_selection()
        )
        self._btn_preview.setEnabled(valid_scope and self._preview_callback is not None)

    def _update_required_field_hints(self, _checked: bool = False) -> None:
        self._lbl_format_required.setVisible(not bool(self._selected_formats()))
        self._lbl_output_required.setVisible(
            not bool(self._edit_path.text().strip())
        )
        self._lbl_row_layout_required.setVisible(
            not self._has_required_row_layout_selection()
        )

    def _update_action_labels(self) -> None:
        from nova_services.export_service import preflight_export_formats

        is_study = self._radio_all.isChecked()
        scope_label = "All Sessions" if is_study else "This Session"
        # Reserve extra space for the longer diagnostic labels only while active.
        self._btn_preview.setMinimumWidth(0)
        self._btn_export.setMinimumWidth(0)

        if is_study:
            self._btn_export.setText("Export All Sessions")
            apply_tooltip(
                self._btn_export,
                "Export all sessions in the study to the selected format(s)",
                "Writes one combined output file covering all participants, sessions, and recordings.",
            )
            apply_tooltip(self._btn_browse, "Browse for an output file location")
            return

        preflight = preflight_export_formats(self._selected_formats())
        blocked = bool(preflight.get("export_gate", {}).get("blocked"))
        if blocked:
            self._btn_preview.setText("Preview Diagnostic Artifacts")
            self._btn_export.setText("Save Diagnostic Artifacts")
            fit_button_to_text(self._btn_preview)
            fit_button_to_text(self._btn_export)
            apply_tooltip(
                self._btn_preview,
                "Preview blocked diagnostic artifacts for this session before writing to disk",
                "Shows the diagnostic artifact flow that will be used because none of the selected export formats are currently writable.",
            )
            apply_tooltip(
                self._btn_export,
                "Save blocked export diagnostic artifacts for this session",
                "Writes diagnostic artifacts instead of normal export outputs because none of the selected formats are currently writable.",
            )
            apply_tooltip(
                self._btn_browse,
                "Choose a base filename for blocked diagnostic artifacts",
                "The app will save a diagnostic JSON report and, when possible, a blocked diagnostic CSV next to this base name.",
            )
            return

        self._btn_preview.setText(f"Preview {scope_label}")
        self._btn_export.setText(f"Export {scope_label}")
        apply_tooltip(
            self._btn_preview,
            f"Preview {scope_label.lower()} export table before writing to disk",
            "Shows the current export output so you can inspect included signals, warnings, and selected formats before saving.",
        )
        apply_tooltip(
            self._btn_export,
            f"Export {scope_label.lower()} to the selected format(s) and location",
            "Writes the export outputs for the selected formats.",
        )
        apply_tooltip(self._btn_browse, "Browse for an output file location")

    @classmethod
    def _normalise_blocked_browse_path(cls, path: str) -> str:
        raw = str(path).strip()
        if not raw:
            return "export.json"
        path_obj = Path(raw)
        stem = path_obj.stem
        for suffix in (cls._BLOCKED_REPORT_SUFFIX, cls._BLOCKED_CSV_SUFFIX):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        if not stem:
            stem = "export"
        return str(path_obj.with_name(f"{stem}.json"))

    @classmethod
    def _normalise_single_format_browse_path(cls, path: str, fmt: str) -> str:
        normalised_fmt = str(fmt).strip().lower()
        suffix = cls._FORMAT_BROWSE_SUFFIXES.get(normalised_fmt, f".{normalised_fmt}")
        raw = str(path).strip()
        if not raw:
            return f"export{suffix}"
        path_obj = Path(raw)
        stem = path_obj.stem or "export"
        if suffix.startswith("_"):
            return str(path_obj.with_name(f"{stem}{suffix}"))
        return str(path_obj.with_name(stem).with_suffix(suffix))

    @classmethod
    def _normalise_multi_format_browse_path(cls, path: str) -> str:
        raw = str(path).strip()
        if not raw:
            return "export"
        path_obj = Path(raw)
        stem = path_obj.stem or "export"
        if path_obj.suffix.lower() == ".json":
            for blocked_suffix in (cls._BLOCKED_REPORT_SUFFIX, cls._BLOCKED_CSV_SUFFIX):
                if stem.endswith(blocked_suffix):
                    stem = stem[: -len(blocked_suffix)] or "export"
                    break
            return str(path_obj.with_name(stem))
        if path_obj.suffix.lower() == ".csv" and stem.endswith("_long"):
            stem = stem[:-5] or "export"
            return str(path_obj.with_name(stem))
        if path_obj.suffix.lower() in {".csv", ".xlsx", ".sav", ".html", ".md"}:
            return str(path_obj.with_name(stem))
        return str(path_obj)

    def _current_study_row_layout_text(self) -> str:
        layouts = self._selected_long_row_organizations()
        labels = {
            "participant": "Full wide (one participant per row)",
            "session": "One session per row",
            "segment": "One segment per row",
        }
        if not layouts:
            return "No row layout selected"
        return ", ".join(labels[layout] for layout in layouts)

    def _current_file_row_label(self) -> str:
        if self._radio_all.isChecked() and self._chk_long_format.isChecked():
            layouts = self._selected_long_row_organizations()
            labels = {
                "participant": "full wide table",
                "session": "one-session rows",
                "segment": "one-segment rows",
            }
            if not layouts:
                return "no row layout selected"
            if len(layouts) == 1:
                return labels[layouts[0]]
            return f"{len(layouts)} row layouts"
        return "long table" if self._chk_long_format.isChecked() else "wide table"

    @staticmethod
    def _study_layout_suffix(layout: str) -> str:
        return {
            "participant": "_participant",
            "session": "_session",
            "segment": "_segment",
        }.get(str(layout), "_segment")

    @staticmethod
    def _filename_selection_range(path: str) -> tuple[int, int]:
        if not path:
            return 0, 0
        name_start = max(path.rfind("/"), path.rfind("\\")) + 1
        name = path[name_start:]
        name_end = len(path)
        suffix = Path(name).suffix
        if suffix:
            name_end -= len(suffix)
        if name_end <= name_start:
            return name_start, len(path) - name_start
        return name_start, name_end - name_start

    def _focus_output_filename_for_edit(self) -> None:
        path = self._edit_path.text()
        start, length = self._filename_selection_range(path)
        self._edit_path.setFocus()
        if length > 0:
            self._edit_path.setSelection(start, length)
        else:
            self._edit_path.selectAll()

    def _on_file_preview_clicked(self, event: object) -> None:
        self._focus_output_filename_for_edit()
        accept = getattr(event, "accept", None)
        if callable(accept):
            accept()

    def _update_file_preview(self, _checked: bool = False) -> None:
        from nova_services.export_service import preflight_export_formats

        path = self._edit_path.text().strip()
        fmts = self._selected_formats()
        if not path or not fmts:
            self._lbl_files.setText("")
            return

        ext_map = {
            "csv": ".csv",
            "xlsx": ".xlsx",
            "sav": ".sav",
            "html": ".html",
            "markdown": ".md",
        }
        base = Path(path)
        stem = base.stem
        preflight = preflight_export_formats(fmts)
        requested_formats = list(preflight.get("requested_formats", []))
        writable_formats = {
            str(fmt).strip().lower()
            for fmt in preflight.get("write_formats", [])
            if str(fmt).strip()
        }

        preview_items: List[str] = []
        if preflight.get("export_gate", {}).get("blocked"):
            preview_items.extend(
                [
                    f"{stem}__FAILED_EXPORT_REPORT.json [diagnostic report]",
                    f"{stem}__CORRUPTED_BLOCKED.csv [diagnostic CSV if export rows are available]",
                ]
            )
        else:
            row_format_label = self._current_file_row_label()
            for fmt in requested_formats:
                layouts = (
                    self._selected_long_row_organizations()
                    if self._radio_all.isChecked()
                    and self._chk_long_format.isChecked()
                    else []
                )
                artifact_names = (
                    [
                        f"{stem}{self._study_layout_suffix(layout)}{ext_map[fmt]}"
                        for layout in layouts
                    ]
                    if layouts
                    else [f"{stem}{ext_map[fmt]}"]
                )
                for artifact_name in artifact_names:
                    if fmt in writable_formats:
                        preview_items.append(
                            f"{artifact_name} [{row_format_label}; will be written]"
                        )
                    else:
                        preview_items.append(f"{artifact_name} [unavailable]")
        if self._chk_comparison_pngs.isChecked():
            if preflight.get("export_gate", {}).get("blocked"):
                preview_items.append(
                    f"{stem}_session_signal_comparison_png/ [not generated in blocked diagnostic mode]"
                )
            else:
                preview_items.append(
                    f"{stem}_session_signal_comparison_png/ [comparison artifacts]"
                )

        self._lbl_files.setText(
            "" if not preview_items else "Artifact preview: " + ", ".join(preview_items)
        )

    def _update_guidance_text(self, _checked: bool = False) -> None:
        from nova_services.export_service import preflight_export_formats

        is_study = self._radio_all.isChecked()
        if is_study:
            lines = [
                "The merged table always identifies participants. "
                "Check demographic fields before sharing.",
            ]
        else:
            lines = [
                "Preview This Session shows the selected results without writing any files. "
                "Row keys and audit files can contain identifiers.",
            ]
        fmts = set(self._selected_formats())
        if self._chk_long_format.isChecked() and not is_study:
            lines.append(
                "Each row includes window times, analysis mode and fingerprint."
            )
        if is_study and self._chk_long_format.isChecked():
            layout_texts = {
                "participant": (
                    "Row layout: Full wide, one participant per row; session and "
                    "segment identities become column prefixes."
                ),
                "session": (
                    "Row layout: One session per row; "
                    "segment identity becomes the metric prefix."
                ),
                "segment": (
                    "Row layout: One segment per row."
                ),
            }
            for long_org in self._selected_long_row_organizations():
                long_org_text = layout_texts.get(long_org)
                if long_org_text:
                    lines.append(long_org_text)
            if not self._selected_long_row_organizations():
                lines.append("Select at least one row layout before exporting.")
        preflight = preflight_export_formats(list(fmts))
        unsupported_issue_row_formats = sorted(
            fmt
            for fmt in fmts
            if fmt in {"html", "markdown"} and not self._chk_long_format.isChecked()
        )
        if unsupported_issue_row_formats:
            pretty_formats = ", ".join(
                fmt.upper().replace("_", " ")
                for fmt in unsupported_issue_row_formats
            )
            lines.append(
                f"If you later choose issue-row save mode, {pretty_formats} output will be skipped because issue rows are only supported in tabular formats."
            )
        format_issues = list(preflight.get("issues", []))
        if format_issues:
            issue_text = "; ".join(
                str(issue.get("message", "")).strip()
                for issue in format_issues
                if str(issue.get("message", "")).strip()
            )
            if issue_text:
                lines.append(f"Format availability: {issue_text}")
        if self._scope_format_warning:
            lines.append(self._scope_format_warning)
        scope_format_issues = self._scope_format_compat_issues()
        if scope_format_issues:
            lines.extend(scope_format_issues)
        if is_study and (
            self._chk_raw_features.isChecked()
            or self._chk_comparison_pngs.isChecked()
        ):
            lines.append(
                "Raw-feature columns and comparison PNGs will be built by "
                "loading each recording's validated signal snapshot; export "
                "will stop with a per-recording explanation if any required "
                "snapshot is missing."
            )
        if preflight.get("export_gate", {}).get("blocked"):
            lines.append(
                "No selected export format is currently writable on this system. Preview and save will switch to blocked diagnostic mode."
            )
        self._lbl_guidance.setText(" ".join(lines))

    def accept(self) -> None:
        scope_issues = (
            self._scope_format_compat_issues()
            + self._study_scope_option_compat_issues()
        )
        issues = list(scope_issues)
        if not self._selected_formats():
            issues.insert(
                0,
                "Select at least one export format. CSV is the safest default "
                "for most analysis workflows.",
            )
        if not self._has_required_row_layout_selection():
            issues.append(
                "Select at least one All Sessions row layout."
            )
        if not self._edit_path.text().strip():
            issues.insert(
                0,
                "Choose an output file before exporting. Click Browse..., pick "
                "a folder and base filename, then export again. Physiogazing will "
                "derive the correct suffix for each selected format.",
            )
        if not self._parameters_panel.has_selection():
            issues.append(
                "Select at least one export parameter or per-signal statistic."
            )
        if issues:
            self._update_guidance_text()
            self._update_buttons_enabled()
            self._update_required_field_hints()
            QMessageBox.warning(
                self,
                "Export Options Required",
                "\n".join(issues),
            )
            return
        super().accept()

    def _on_preview_clicked(self) -> None:
        if self._preview_callback is not None:
            self._preview_callback(self.get_options())

    def _browse(self) -> None:
        from nova_services.export_service import preflight_export_formats

        fmts = self._selected_formats()
        if not fmts:
            self._update_required_field_hints()
            QMessageBox.warning(
                self,
                "Export Format Required",
                "Select at least one export format before choosing the output "
                "filename. CSV is the safest default for most workflows.",
            )
            return

        preflight = preflight_export_formats(fmts)
        blocked = bool(preflight.get("export_gate", {}).get("blocked"))
        write_formats = [
            str(fmt).strip().lower()
            for fmt in preflight.get("write_formats", [])
            if str(fmt).strip()
        ]
        partially_unavailable = bool(write_formats) and len(write_formats) < len(fmts)
        current_path = self._edit_path.text().strip()

        if blocked:
            initial_path = self._normalise_blocked_browse_path(current_path)
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Diagnostic Artifacts",
                initial_path,
                "Diagnostic JSON base (*.json);;All files (*)",
            )
        elif len(write_formats) == 1:
            browse_fmt = write_formats[0]
            initial_path = self._normalise_single_format_browse_path(
                current_path, browse_fmt
            )
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export File",
                initial_path,
                self._FORMAT_FILTERS.get(browse_fmt, "All files (*)"),
            )
        else:
            initial_path = (
                self._normalise_multi_format_browse_path(current_path)
                if partially_unavailable
                else current_path
            )
            if partially_unavailable:
                current_path = initial_path
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export - choose base filename",
                current_path,
                "All files (*)",
            )

        if path:
            if blocked:
                path = self._normalise_blocked_browse_path(path)
            elif len(write_formats) == 1:
                path = self._normalise_single_format_browse_path(path, write_formats[0])
            elif partially_unavailable:
                path = self._normalise_multi_format_browse_path(path)
            self._edit_path.setText(path)

    def get_options(self) -> Dict[str, Any]:
        """Return the currently selected export options."""
        is_study = self._radio_all.isChecked()
        delim_label = self._cmb_delimiter.currentText()
        precision_value = int(self._spn_precision.value())
        return {
            "scope": "study" if is_study else "session",
            "formats": self._selected_formats(),
            "row_format": "long" if self._chk_long_format.isChecked() else "wide",
            "path": self._edit_path.text(),
            "float_precision": None if precision_value < 0 else precision_value,
            "long_row_organizations": self._selected_long_row_organizations(),
            "include_raw_features": self._chk_raw_features.isChecked(),
            "generate_comparison_pngs": self._chk_comparison_pngs.isChecked(),
            "delimiter": self._DELIMITERS.get(delim_label, ","),
            "export_parameters": self._parameters_panel.get_selected_parameters(),
            "export_signal_parameters": self._parameters_panel.get_signal_parameters(),
        }

    def done(self, result: int) -> None:
        save_layout_state = getattr(self._parameters_panel, "save_layout_state", None)
        if callable(save_layout_state):
            save_layout_state()
        super().done(result)
