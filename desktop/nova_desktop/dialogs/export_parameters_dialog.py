"""
ExportParametersDialog — study-wide selection of parameters to include
in every export (CSV, XLSX, SPSS, etc.).

Supports per-signal selection of statistical parameters via a
signal × statistic checkbox grid.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip

_SPLITTER_SETTINGS_KEY = "dialogs/export_parameters/vertical_splitter_state"


# ── Exportable parameter catalogue ────────────────────────────────────

# Each group is (group_label, [(key, display_label), ...])
# The *key* is what gets stored in the selection set and used to filter
# columns during export.

IDENTITY_PARAMS: List[Tuple[str, str]] = [
    ("participant_id", "Participant ID"),
    ("measurement_date", "Measurement date"),
    ("measurement_id", "Measurement ID"),
    ("session_key", "Session key"),
    ("analysis_mode", "Analysis mode"),
    ("analysis_fingerprint", "Analysis fingerprint"),
]

DEMOGRAPHICS_PARAMS: List[Tuple[str, str]] = [
    ("age_yrs", "Age (years)"),
    ("height_cm", "Height (cm)"),
    ("weight_kg", "Weight (kg)"),
    ("sex", "Sex / Gender"),
    ("reference", "Reference"),
    ("other_study_demographics", "Other study fields"),
]

SOURCE_PARAMS: List[Tuple[str, str]] = [
    ("source_filename", "Source filename"),
    ("source_relpath", "Source relative path"),
]

SEGMENT_META_PARAMS: List[Tuple[str, str]] = [
    ("segment_start_sec", "Segment start (s)"),
    ("segment_stop_sec", "Segment stop (s)"),
    ("segment_duration_sec", "Segment duration (s)"),
    ("segment_axis_mode", "Segment axis mode"),
]

STAT_PARAMS: List[Tuple[str, str]] = [
    ("mean", "Mean"),
    ("sd", "SD"),
    ("cv", "CV"),
    ("arv", "ARV"),
    ("median", "Median"),
    ("min", "Min"),
    ("max", "Max"),
]

COUNT_PARAMS: List[Tuple[str, str]] = [
    ("n_valid", "N valid"),
    ("n_total", "N total"),
    ("n_missing", "N missing"),
    ("n_interpolated", "N interp."),
    ("n_qc_excluded", "N QC excluded"),
    ("n_user_excluded", "N user excluded"),
]

PERCENT_PARAMS: List[Tuple[str, str]] = [
    ("pct_valid", "% valid"),
    ("pct_missing", "% missing"),
    ("pct_interpolated", "% interp."),
]

EXTRA_STAT_PARAMS: List[Tuple[str, str]] = [
    ("extra_stats", "Extra (BPV, PRV, ...)"),
]

OTHER_PARAMS: List[Tuple[str, str]] = [
    ("review_status", "Signal approved (yes/no)"),
    ("segment_review_status", "Review by segment"),
    ("detection_profile", "Detection settings"),
    ("signal_lineage", "Source signal names"),
]

# Groups for the global (non-per-signal) section
GLOBAL_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("Session Identity", IDENTITY_PARAMS),
    ("Demographics", DEMOGRAPHICS_PARAMS),
    ("Source File", SOURCE_PARAMS),
    ("Segment Metadata", SEGMENT_META_PARAMS),
    ("Other", OTHER_PARAMS),
]

# Per-signal stat keys shown in the grid (columns)
PER_SIGNAL_STAT_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    ("Descriptive", STAT_PARAMS),
    ("Counts", COUNT_PARAMS),
    ("Percentages", PERCENT_PARAMS),
    ("Extra", EXTRA_STAT_PARAMS),
]

# Flat list of all per-signal stat keys and labels
ALL_SIGNAL_STAT_KEYS: List[Tuple[str, str]] = [
    (key, label)
    for _group, params in PER_SIGNAL_STAT_GROUPS
    for key, label in params
]

# Flat set of every global parameter key
ALL_GLOBAL_KEYS: Set[str] = {
    key for _label, params in GLOBAL_GROUPS for key, _disp in params
}

# Flat set of every per-signal stat key
ALL_STAT_KEYS: Set[str] = {key for key, _label in ALL_SIGNAL_STAT_KEYS}

# Combined set of global and per-signal parameter keys
ALL_PARAM_KEYS: Set[str] = ALL_GLOBAL_KEYS | ALL_STAT_KEYS


GLOBAL_PARAMETER_HELP: Dict[str, Tuple[str, str]] = {
    "participant_id": (
        "Participant ID",
        "Exports the participant_id identity column.",
    ),
    "measurement_date": (
        "Measurement date",
        "Exports the measurement_date identity column from the session measurement start value.",
    ),
    "measurement_id": (
        "Measurement ID",
        "Exports the measurement_id identity column.",
    ),
    "session_key": (
        "Session key",
        "Exports the resolved session_key identity column.",
    ),
    "analysis_mode": (
        "Analysis mode",
        "Exports the analysis_mode column. Segment exports currently use inferential analysis mode.",
    ),
    "analysis_fingerprint": (
        "Analysis fingerprint",
        "Exports the analysis_fingerprint column, a deterministic hash used for reproducibility checks.",
    ),
    "age_yrs": (
        "Age (years)",
        "Exports age_yrs from the participant/session identity metadata.",
    ),
    "height_cm": (
        "Height (cm)",
        "Exports height_cm from the participant/session identity metadata.",
    ),
    "weight_kg": (
        "Weight (kg)",
        "Exports weight_kg from the participant/session identity metadata.",
    ),
    "sex": (
        "Sex / Gender",
        "Exports sex from the participant/session identity metadata.",
    ),
    "reference": (
        "Reference",
        "Exports the reference metadata column.",
    ),
    "other_study_demographics": (
        "Other study fields",
        "Include all other demographic columns from Study Settings, such as group, "
        "handedness, participant number and custom fields. Check these before sharing.",
    ),
    "source_filename": (
        "Source filename",
        "Exports the source_filename column.",
    ),
    "source_relpath": (
        "Source relative path",
        "Exports the source_relpath column.",
    ),
    "segment_start_sec": (
        "Segment start (s)",
        "Exports segment_start_sec_* columns for each segment.",
    ),
    "segment_stop_sec": (
        "Segment stop (s)",
        "Exports segment_stop_sec_* columns for each segment.",
    ),
    "segment_duration_sec": (
        "Segment duration (s)",
        "Exports segment_duration_sec_* columns for each segment.",
    ),
    "segment_axis_mode": (
        "Segment axis mode",
        "Exports segment_axis_mode_* columns, such as heterogeneous_native when signals keep native time axes.",
    ),
    "review_status": (
        "Signal review status",
        "Exports one *_review_status column per signal: yes for approved signals, no otherwise.",
    ),
    "segment_review_status": (
        "Signal review status per segment",
        "Exports one *_review_status_<segment> column per signal and segment, using the effective segment-scoped status: approved, rejected, pending, or not_applicable.",
    ),
    "detection_profile": (
        "Detection profile settings",
        "Exports per-signal detection provenance columns when available, including profile, origin, method, window, threshold, filter, interpolation, and gap limits.",
    ),
    "signal_lineage": (
        "Signal lineage / source mapping",
        "Exports signal_source_* columns that map exported signal aliases back to their source signal names.",
    ),
}

SIGNAL_STAT_HELP: Dict[str, Tuple[str, str]] = {
    "mean": (
        "Mean",
        "Exports *_mean_* columns: arithmetic mean of finite valid values for this signal in each segment.",
    ),
    "sd": (
        "SD",
        "Exports *_sd_* columns: sample standard deviation of finite valid values, computed with ddof=1.",
    ),
    "cv": (
        "CV",
        "Exports *_cv_* columns: coefficient of variation computed as "
        "SD / mean * 100. It is emitted only for a known or explicitly "
        "declared continuous ratio-scale signal with a meaningful zero, and "
        "is blank otherwise.",
    ),
    "arv": (
        "ARV",
        "Exports *_arv_* columns: Mena Average Real Variability for beat-to-beat blood-pressure signals. It is blank for non-BPV signals; their sampling-dependent successive difference is kept separately in extra statistics. Gap handling follows the segment configuration.",
    ),
    "median": (
        "Median",
        "Exports *_median_* columns: median of finite valid values for this signal in each segment.",
    ),
    "min": (
        "Min",
        "Exports *_min_* columns: minimum finite valid value for this signal in each segment.",
    ),
    "max": (
        "Max",
        "Exports *_max_* columns: maximum finite valid value for this signal in each segment.",
    ),
    "n_valid": (
        "N valid",
        "Exports *_n_valid_* columns: count of valid values for this signal after missing values and exclusions are applied.",
    ),
    "n_total": (
        "N total",
        "Exports *_n_total_* columns: total count for this signal in the segment.",
    ),
    "n_missing": (
        "N missing",
        "Exports *_n_missing_* columns: count of missing values for this signal in the segment.",
    ),
    "n_interpolated": (
        "N interp.",
        "Exports *_n_interpolated_* columns: count of interpolated values for this signal in the segment.",
    ),
    "n_qc_excluded": (
        "N QC excluded",
        "Exports *_n_qc_excluded_* columns: count of values excluded by detection/QC masks for this signal in the segment.",
    ),
    "n_user_excluded": (
        "N user excluded",
        "Exports *_n_user_excluded_* columns: count of values excluded by user-defined analysis exclusion regions for this signal in the segment.",
    ),
    "pct_valid": (
        "% valid",
        "Exports *_pct_valid_* columns: n_valid / n_total * 100 for this signal in the segment.",
    ),
    "pct_missing": (
        "% missing",
        "Exports *_pct_missing_* columns: n_missing / n_total * 100 for this signal in the segment.",
    ),
    "pct_interpolated": (
        "% interp.",
        "Exports *_pct_interpolated_* columns: n_interpolated / n_total * 100 for this signal in the segment.",
    ),
    "extra_stats": (
        "Extra (BPV, PRV, ...)",
        "Exports additional statistics such as BPV and PRV when present. "
        "The pair count and gap policy for ARV are included with ARV.",
    ),
}


def _exact_tooltip_text(title: str, detail: str = "") -> str:
    """Build parameter help without generated simplification text."""
    parts = [str(title or "").strip(), str(detail or "").strip()]
    return "\n\n".join(part for part in parts if part)


def _set_exact_tooltip(widget: Any, title: str, detail: str = "") -> None:
    """Apply tooltip/status text exactly as provided by the caller."""
    text = _exact_tooltip_text(title, detail)
    if not text or widget is None:
        return
    setter = getattr(widget, "setToolTip", None)
    if callable(setter):
        setter(text)
    status_setter = getattr(widget, "setStatusTip", None)
    if callable(status_setter):
        status_setter(text)


def _parameter_help(key: str, fallback_label: str) -> Tuple[str, str]:
    return (
        SIGNAL_STAT_HELP.get(key)
        or GLOBAL_PARAMETER_HELP.get(key)
        or (fallback_label, f"Exports the {key} parameter when selected.")
    )


class ExportParametersDialog(QDialog):
    """Modal dialog for choosing which parameters appear in exports.

    The selection is study-wide — it applies to every subsequent export
    until the user changes it again.

    Parameters
    ----------
    current_selection : set[str] | None
        Currently selected global parameter keys (``None`` = all).
    signal_parameters : dict[str, set[str]] | None
        Per-signal stat parameter selection.  Keys are signal names,
        values are sets of stat keys.  ``None`` = all stats for all signals.
    signal_names : list[str] | None
        Names of signals available in the study.  When provided, the
        dialog shows a per-signal stat selection grid.
    parent : QWidget | None
        Parent widget.
    """

    def __init__(
        self,
        current_selection: Set[str] | None = None,
        signal_parameters: Dict[str, Set[str]] | None = None,
        signal_names: List[str] | None = None,
        parent: Optional[QWidget] = None,
        *,
        embedded: bool = False,
    ) -> None:
        super().__init__(parent)
        self._embedded = bool(embedded)
        if self._embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
        else:
            self.setWindowTitle("Select Export Parameters")
            self.setMinimumWidth(620)
            self.setMinimumHeight(500)

        # Default global selection to everything
        self._global_selection: Set[str] = (
            set(current_selection) if current_selection is not None else set(ALL_PARAM_KEYS)
        )

        # Signal names for the grid
        self._signal_names: List[str] = list(signal_names) if signal_names else []

        # Per-signal stat selection (None = all)
        self._signal_parameters: Dict[str, Set[str]] | None = (
            {k: set(v) for k, v in signal_parameters.items()}
            if signal_parameters is not None
            else None
        )

        self._global_checkboxes: Dict[str, QCheckBox] = {}
        self._signal_grid_cbs: Dict[Tuple[str, str], QCheckBox] = {}  # (signal, stat) -> cb
        self._row_header_cbs: Dict[str, QCheckBox] = {}  # signal -> row header cb
        self._col_header_cbs: Dict[str, QCheckBox] = {}  # stat -> col header cb
        self._updating_column_headers = False
        self._content_splitter: QSplitter | None = None
        self._btn_box: QDialogButtonBox | None = None
        self._btn_ok: QPushButton | None = None

        self._build_ui()
        self._apply_tooltips()
        self._connect_signals()

    # ── UI construction ───────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        if self._embedded:
            layout.setContentsMargins(0, 0, 0, 0)
        else:
            layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Master select-all / deselect-all
        master_row = QHBoxLayout()
        self._btn_select_all = QPushButton("Select All")
        self._btn_deselect_all = QPushButton("Deselect All")
        master_row.addWidget(self._btn_select_all)
        master_row.addWidget(self._btn_deselect_all)
        master_row.addStretch()
        layout.addLayout(master_row)

        if self._signal_names:
            # Use a splitter: top = global params, bottom = signal grid
            splitter = QSplitter(Qt.Orientation.Vertical)
            splitter.setChildrenCollapsible(False)
            self._content_splitter = splitter

            # Top: global params in a scroll area
            global_widget = QWidget()
            global_layout = QVBoxLayout(global_widget)
            global_layout.setContentsMargins(0, 0, 0, 0)
            self._build_global_params(global_layout)
            global_scroll = QScrollArea()
            global_scroll.setWidgetResizable(True)
            global_scroll.setWidget(global_widget)
            splitter.addWidget(global_scroll)

            # Bottom: per-signal stat grid
            signal_widget = QWidget()
            signal_layout = QVBoxLayout(signal_widget)
            signal_layout.setContentsMargins(0, 0, 0, 0)
            self._build_signal_grid(signal_layout)
            splitter.addWidget(signal_widget)

            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 2)
            self._restore_splitter_state()
            layout.addWidget(splitter, 1)
        else:
            # The global list must remain reachable when a study is opened
            # without an active recording or when the window is short.
            params_widget = QWidget()
            flat_layout = QVBoxLayout(params_widget)
            flat_layout.setContentsMargins(0, 0, 0, 0)
            self._build_global_params(flat_layout)
            self._build_legacy_stat_params(flat_layout)
            flat_scroll = QScrollArea()
            flat_scroll.setAccessibleName("Export parameters")
            flat_scroll.setWidgetResizable(True)
            flat_scroll.setWidget(params_widget)
            layout.addWidget(flat_scroll, 1)

        if not self._embedded:
            # Dialog buttons
            self._btn_box = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok
                | QDialogButtonBox.StandardButton.Cancel
            )
            self._btn_ok = self._btn_box.button(QDialogButtonBox.StandardButton.Ok)
            self._btn_ok.setText("Apply")
            self._btn_ok.setProperty("accent", True)
            layout.addWidget(self._btn_box)

    def _restore_splitter_state(self) -> None:
        splitter = self._content_splitter
        if splitter is None:
            return
        raw = QSettings().value(_SPLITTER_SETTINGS_KEY)
        if raw:
            try:
                splitter.restoreState(raw)
            except TypeError:
                pass

    def _save_splitter_state(self) -> None:
        splitter = self._content_splitter
        if splitter is None:
            return
        QSettings().setValue(_SPLITTER_SETTINGS_KEY, splitter.saveState())

    def save_layout_state(self) -> None:
        """Persist user-adjustable layout state when embedded in another dialog."""
        self._save_splitter_state()

    def done(self, result: int) -> None:
        self._save_splitter_state()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_splitter_state()
        super().closeEvent(event)

    def _build_global_params(self, layout: QVBoxLayout) -> None:
        """Build checkbox groups for global (non-per-signal) parameters."""
        for group_label, params in GLOBAL_GROUPS:
            group = QGroupBox(group_label)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(8, 16, 8, 8)
            group_layout.setSpacing(4)

            for key, display in params:
                cb = QCheckBox(display)
                cb.setChecked(key in self._global_selection)
                group_layout.addWidget(cb)
                self._global_checkboxes[key] = cb

            layout.addWidget(group)

    def _build_legacy_stat_params(self, layout: QVBoxLayout) -> None:
        """Build stat params as flat checkboxes (legacy mode, no signals)."""
        # When no signal names are provided, show stats as global checkboxes
        all_stat_groups = [
            ("Descriptive Statistics", STAT_PARAMS),
            ("Sample Counts", COUNT_PARAMS),
            ("Percentages", PERCENT_PARAMS),
            ("Extra", EXTRA_STAT_PARAMS),
        ]
        for group_label, params in all_stat_groups:
            group = QGroupBox(group_label)
            group_layout = QVBoxLayout(group)
            group_layout.setContentsMargins(8, 16, 8, 8)
            group_layout.setSpacing(4)

            for key, display in params:
                cb = QCheckBox(display)
                cb.setChecked(key in self._global_selection)
                group_layout.addWidget(cb)
                self._global_checkboxes[key] = cb

            layout.addWidget(group)

    def _build_signal_grid(self, layout: QVBoxLayout) -> None:
        """Build the signal × stat checkbox grid."""
        label = QLabel("Per-Signal Statistics")
        label.setStyleSheet("font-weight: bold; font-size: 13px; margin-top: 4px;")
        layout.addWidget(label)

        stat_keys = ALL_SIGNAL_STAT_KEYS  # [(key, label), ...]
        n_signals = len(self._signal_names)
        n_stats = len(stat_keys)

        # The first row contains column-level "all selected signals" controls.
        table = QTableWidget(n_signals + 1, n_stats)
        self._signal_table = table
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        # Column headers = stat names with checkboxes
        header_labels = []
        for ci, (stat_key, stat_label) in enumerate(stat_keys):
            header_labels.append(stat_label)
        table.setHorizontalHeaderLabels(header_labels)
        for ci, (stat_key, stat_label) in enumerate(stat_keys):
            title, detail = _parameter_help(stat_key, stat_label)
            header_item = table.horizontalHeaderItem(ci)
            if header_item is not None:
                header_item.setToolTip(_exact_tooltip_text(title, detail))

        # Row headers = bulk-control row + signal names
        table.setVerticalHeaderLabels(["All selected signals"] + self._signal_names)
        bulk_header = table.verticalHeaderItem(0)
        if bulk_header is not None:
            bulk_header.setToolTip(
                _exact_tooltip_text(
                    "All selected signals",
                    "The first row applies the selected statistic column to every selected signal shown in this table.",
                )
            )
        for ri, sig_name in enumerate(self._signal_names, start=1):
            row_header = table.verticalHeaderItem(ri)
            if row_header is not None:
                row_header.setToolTip(
                    _exact_tooltip_text(
                        sig_name,
                        "This row controls which per-signal statistics are exported for this selected signal.",
                    )
                )

        for ci, (stat_key, stat_label) in enumerate(stat_keys):
            cb = QCheckBox()
            cb.setAccessibleName(f"{stat_label} for all selected signals")
            cb.setTristate(True)
            container = QWidget()
            cb_layout = QHBoxLayout(container)
            cb_layout.addWidget(cb)
            cb_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cb_layout.setContentsMargins(0, 0, 0, 0)
            table.setCellWidget(0, ci, container)
            self._col_header_cbs[stat_key] = cb
            title, detail = _parameter_help(stat_key, stat_label)
            bulk_detail = (
                f"{detail}\n\nChecking this first-row box applies {title} "
                "to all selected signals in this table."
            )
            _set_exact_tooltip(cb, f"Apply {title} to all selected signals", bulk_detail)
            _set_exact_tooltip(container, f"Apply {title} to all selected signals", bulk_detail)

        # Determine initial checked state per signal
        for ri, sig_name in enumerate(self._signal_names):
            for ci, (stat_key, stat_label) in enumerate(stat_keys):
                cb = QCheckBox()
                cb.setAccessibleName(f"{stat_label} for {sig_name}")
                if self._signal_parameters is None:
                    # Default: all checked
                    cb.setChecked(True)
                else:
                    sig_stats = self._signal_parameters.get(sig_name)
                    if sig_stats is None:
                        cb.setChecked(True)
                    else:
                        cb.setChecked(stat_key in sig_stats)

                # Center the checkbox in the cell
                container = QWidget()
                cb_layout = QHBoxLayout(container)
                cb_layout.addWidget(cb)
                cb_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cb_layout.setContentsMargins(0, 0, 0, 0)
                table.setCellWidget(ri + 1, ci, container)
                self._signal_grid_cbs[(sig_name, stat_key)] = cb
                title, detail = _parameter_help(stat_key, stat_label)
                cell_detail = (
                    f"{detail}\n\nThis checkbox controls {title} for {sig_name}."
                )
                _set_exact_tooltip(cb, f"{title} for {sig_name}", cell_detail)
                _set_exact_tooltip(container, f"{title} for {sig_name}", cell_detail)

        # Adjust table sizing
        h_header = table.horizontalHeader()
        h_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        h_header.setMinimumSectionSize(50)

        v_header = table.verticalHeader()
        v_header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        v_header.setMinimumSectionSize(24)

        # Button row for the grid
        grid_btn_row = QHBoxLayout()
        self._btn_grid_select_all = QPushButton("All stats")
        self._btn_grid_deselect_all = QPushButton("Clear stats")
        grid_btn_row.addWidget(self._btn_grid_select_all)
        grid_btn_row.addWidget(self._btn_grid_deselect_all)
        grid_hint = QLabel("Use the first row to apply one statistic to all selected signals.")
        layout.addLayout(grid_btn_row)
        grid_hint.setWordWrap(True)
        layout.addWidget(grid_hint)

        layout.addWidget(table, 1)
        self._refresh_column_header_states()

    def _apply_tooltips(self) -> None:
        apply_tooltip(self._btn_select_all, "Check every parameter so all columns appear in the export")
        apply_tooltip(self._btn_deselect_all, "Clear all parameter selections")
        if self._btn_ok is not None:
            apply_tooltip(self._btn_ok, "Apply the current parameter selection to all future exports")
        for key, cb in self._global_checkboxes.items():
            title, detail = _parameter_help(key, cb.text())
            _set_exact_tooltip(cb, title, detail)
        if hasattr(self, '_btn_grid_select_all'):
            apply_tooltip(self._btn_grid_select_all, "Check every cell in the per-signal statistics grid")
            apply_tooltip(self._btn_grid_deselect_all, "Uncheck every cell in the per-signal statistics grid")
        for stat_key, cb in self._col_header_cbs.items():
            stat_label = dict(ALL_SIGNAL_STAT_KEYS).get(stat_key, stat_key)
            title, detail = _parameter_help(stat_key, stat_label)
            bulk_detail = (
                f"{detail}\n\nChecking this first-row box applies {title} "
                "to all selected signals in this table."
            )
            _set_exact_tooltip(cb, f"Apply {title} to all selected signals", bulk_detail)

    def _connect_signals(self) -> None:
        self._btn_select_all.clicked.connect(self._select_all)
        self._btn_deselect_all.clicked.connect(self._deselect_all)
        if self._btn_box is not None:
            self._btn_box.accepted.connect(self.accept)
            self._btn_box.rejected.connect(self.reject)

        if hasattr(self, '_btn_grid_select_all'):
            self._btn_grid_select_all.clicked.connect(self._grid_select_all)
            self._btn_grid_deselect_all.clicked.connect(self._grid_deselect_all)
        for stat_key, cb in self._col_header_cbs.items():
            cb.stateChanged.connect(
                lambda state, key=stat_key: self._on_column_header_state_changed(
                    key,
                    state,
                )
            )

        # Connect all checkboxes for ok-state tracking
        for cb in self._global_checkboxes.values():
            cb.toggled.connect(self._update_ok_state)
        for cb in self._signal_grid_cbs.values():
            cb.toggled.connect(self._on_signal_stat_toggled)

        self._update_ok_state()

    # ── helpers ───────────────────────────────────────────────────────

    def _update_ok_state(self) -> None:
        """Disable Apply when nothing is selected."""
        any_global = any(cb.isChecked() for cb in self._global_checkboxes.values())
        any_signal = any(cb.isChecked() for cb in self._signal_grid_cbs.values())
        if self._btn_ok is not None:
            self._btn_ok.setEnabled(any_global or any_signal)

    def _on_signal_stat_toggled(self, _checked: bool) -> None:
        self._refresh_column_header_states()
        self._update_ok_state()

    def _on_column_header_state_changed(self, stat_key: str, state: int) -> None:
        if self._updating_column_headers:
            return
        check_state = Qt.CheckState(state)
        if check_state == Qt.CheckState.PartiallyChecked:
            return
        checked = check_state == Qt.CheckState.Checked
        self._set_stat_for_all_signals(stat_key, checked)

    def _set_stat_for_all_signals(self, stat_key: str, checked: bool) -> None:
        for sig_name in self._signal_names:
            cb = self._signal_grid_cbs.get((sig_name, stat_key))
            if cb is not None:
                cb.blockSignals(True)
                cb.setChecked(checked)
                cb.blockSignals(False)
        self._refresh_column_header_states()
        self._update_ok_state()

    def _refresh_column_header_states(self) -> None:
        if not self._col_header_cbs:
            return
        self._updating_column_headers = True
        try:
            for stat_key, header_cb in self._col_header_cbs.items():
                values = [
                    self._signal_grid_cbs[(sig_name, stat_key)].isChecked()
                    for sig_name in self._signal_names
                    if (sig_name, stat_key) in self._signal_grid_cbs
                ]
                if values and all(values):
                    state = Qt.CheckState.Checked
                elif values and any(values):
                    state = Qt.CheckState.PartiallyChecked
                else:
                    state = Qt.CheckState.Unchecked
                header_cb.blockSignals(True)
                header_cb.setCheckState(state)
                header_cb.blockSignals(False)
        finally:
            self._updating_column_headers = False

    def _select_all(self) -> None:
        for cb in self._global_checkboxes.values():
            cb.setChecked(True)
        for cb in self._signal_grid_cbs.values():
            cb.setChecked(True)
        self._refresh_column_header_states()

    def _deselect_all(self) -> None:
        for cb in self._global_checkboxes.values():
            cb.setChecked(False)
        for cb in self._signal_grid_cbs.values():
            cb.setChecked(False)
        self._refresh_column_header_states()

    def _grid_select_all(self) -> None:
        for cb in self._signal_grid_cbs.values():
            cb.setChecked(True)
        self._refresh_column_header_states()

    def _grid_deselect_all(self) -> None:
        for cb in self._signal_grid_cbs.values():
            cb.setChecked(False)
        self._refresh_column_header_states()

    # ── public API ────────────────────────────────────────────────────

    def set_export_layout(self, *, study: bool, long: bool) -> None:
        """Only offer fields that are optional in this layout. Retain other choices."""
        hidden = set()
        if study:
            hidden.update(key for key, _ in IDENTITY_PARAMS + SOURCE_PARAMS)
        else:
            hidden.add("other_study_demographics")
        if study or long:
            hidden.update(key for key, _ in SEGMENT_META_PARAMS)
            hidden.update({"detection_profile", "signal_lineage"})
        if long and not study:
            hidden.update({"analysis_mode", "analysis_fingerprint", "review_status"})
        review = self._global_checkboxes["review_status"]
        if study:
            review.setText("Recording review status")
            _set_exact_tooltip(review, "Include the review status of each recording.")
        else:
            review.setText("Signal approved (yes/no)")
            _set_exact_tooltip(review, *GLOBAL_PARAMETER_HELP["review_status"])
        for key, checkbox in self._global_checkboxes.items():
            checkbox.setVisible(key not in hidden)
        for group in self.findChildren(QGroupBox):
            group.setVisible(any(not cb.isHidden() for cb in group.findChildren(QCheckBox)))

    def get_selected_parameters(self) -> Set[str]:
        """Return the set of global parameter keys the user has checked."""
        return {key for key, cb in self._global_checkboxes.items() if cb.isChecked()}

    def has_selection(self) -> bool:
        """Return True when at least one global parameter or signal stat is selected."""
        return any(
            cb.isChecked() and not cb.isHidden() for cb in self._global_checkboxes.values()
        ) or any(
            cb.isChecked() for cb in self._signal_grid_cbs.values()
        )

    def get_signal_parameters(self) -> Dict[str, Set[str]] | None:
        """Return per-signal stat selection.

        Returns a dict mapping signal name → set of checked stat keys.
        If no signal grid was shown (no signals), returns ``None``.
        """
        if not self._signal_grid_cbs:
            return None

        result: Dict[str, Set[str]] = {}
        for (sig_name, stat_key), cb in self._signal_grid_cbs.items():
            if cb.isChecked():
                result.setdefault(sig_name, set()).add(stat_key)

        # Ensure every signal has an entry (even if empty set)
        for sig_name in self._signal_names:
            if sig_name not in result:
                result[sig_name] = set()

        return result
