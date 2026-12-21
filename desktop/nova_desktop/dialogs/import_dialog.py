"""ImportDialog — file import with preview, channel mapping, and profile save."""
from __future__ import annotations

import codecs
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_research.auto_mapping import (
    AmbiguousChannelError,
    is_marker_channel,
    suggest_category,
    suggest_unit,
)
from nova_research.parsed_recording import ParsedRecording
from nova_research.signal_registry import SignalCategory
from nova_services.import_profile import (
    ColumnAssignment,
    ImportProfile,
    import_channel_names,
    list_profiles,
    profile_path_for_name,
)
from nova_services.study_service import compute_source_hashes
from nova_services.unit_normalization import UnitNormalizationError, normalize_imported_values

logger = logging.getLogger(__name__)

_SKIP_LABEL = "Choose category"
_FORMAT_LABELS = {
    "mat": "LabChart MAT",
    "edf": "EDF / BDF",
    "adicht": "LabChart ADICHT",
    "custom_text": "Delimited text (CSV, TSV)",
}
_PREVIEW_ROWS = 20
_PREVIEW_BYTES = 8192


def _category_label(category: SignalCategory) -> str:
    words = category.name.split("_")
    return " ".join(word if word in {"BP", "ECG", "IBI", "PPG"} else
                    word.capitalize() if i == 0 else word.lower()
                    for i, word in enumerate(words))


_CATEGORY_OPTIONS = sorted((_category_label(category), category.name) for category in SignalCategory)


@lru_cache(maxsize=256)
def _unit_error(category: str, unit: str) -> str:
    # Use the ingestion rules without converting or copying any recording samples.
    try:
        normalize_imported_values(SignalCategory[category], unit, ())
    except UnitNormalizationError as exc:
        return str(exc)
    return ""


def _detect_format(file_path: str) -> str:
    """Detect format from file extension."""
    ext = Path(file_path).suffix.lower()
    if ext == ".mat":
        return "mat"
    if ext in (".edf", ".bdf"):
        return "edf"
    if ext == ".adicht":
        return "adicht"
    return "custom_text"


class ImportDialog(QDialog):
    """Modal dialog for importing files with preview and channel mapping."""

    def __init__(self, parent: Optional[QWidget] = None,
                 profiles_dir: str = "",
                 initial_path: str = "", *, existing_recording=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import File")
        self._profiles_dir = profiles_dir
        self._recording: Optional[ParsedRecording] = None
        self._pending_mapping: dict[str, ColumnAssignment] | None = None
        self._expected_hashes = getattr(existing_recording, "source_hashes", None)
        self._text_encoding = "auto"
        self._text_columns: list[str] = []
        stored_format = getattr(existing_recording, "format", "")
        self._fixed_format = {"generic_text": "custom_text", "labchart_mat": "mat"}.get(
            stored_format, stored_format
        )

        self._build_ui()
        self._connect_signals()
        self._update_custom_text_visibility()
        self._invalidate_preview()
        available = self.screen().availableGeometry()
        self.resize(min(820, available.width() - 32), min(760, available.height() - 72))

        # If an initial path was provided, load it immediately
        if initial_path:
            self._select_file(initial_path)
        if existing_recording is not None:
            # Reconfiguration updates the mapping only. The study retains its
            # original source path and decoder on the next cold load.
            self._browse_btn.hide()
            self._format_combo.setEnabled(False)
            self.setWindowTitle("Map Recording Channels")
            if existing_recording.column_mapping:
                from nova_desktop.workers.study_batch_prefetch_worker import (
                    build_import_mapping,
                    load_generic_text_config,
                )

                try:
                    mapping = build_import_mapping(existing_recording)
                    config = load_generic_text_config(existing_recording)
                    if config is not None:
                        self._set_text_config(config)
                        self._parse_and_populate(initial_path, "custom_text")
                    if self._recording is not None:
                        self._apply_column_mapping(mapping)
                except (TypeError, ValueError) as exc:
                    QMessageBox.warning(self, "Check Saved Import Settings", str(exc))

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(2, 2, 6, 2)
        root.setSpacing(8)
        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

        # 1. File selection row
        file_row = QHBoxLayout()
        file_row.setSpacing(6)
        self._file_path_edit = QLineEdit()
        self._file_path_edit.setReadOnly(True)
        self._file_path_edit.setAccessibleName("Selected recording file")
        self._file_path_edit.setPlaceholderText("No file selected")
        self._browse_btn = QPushButton("Browse...")
        file_row.addWidget(self._file_path_edit, stretch=1)
        file_row.addWidget(self._browse_btn)
        root.addLayout(file_row)

        apply_tooltip(self._browse_btn,
                      "Open a file browser to select the file to import")

        # 2. Format + profile row
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(6)
        format_label = QLabel("&Format")
        fmt_row.addWidget(format_label)
        self._format_combo = QComboBox()
        for key, label in _FORMAT_LABELS.items():
            self._format_combo.addItem(label, key)
        format_label.setBuddy(self._format_combo)
        fmt_row.addWidget(self._format_combo)

        fmt_row.addSpacing(16)
        profile_label = QLabel("&Profile")
        fmt_row.addWidget(profile_label)
        self._profile_combo = QComboBox()
        profile_label.setBuddy(self._profile_combo)
        self._profile_combo.addItem("(none)")
        fmt_row.addWidget(self._profile_combo, stretch=1)

        self._save_profile_btn = QPushButton("Save Profile")
        self._save_profile_btn.setEnabled(bool(self._profiles_dir))
        fmt_row.addWidget(self._save_profile_btn)
        root.addLayout(fmt_row)

        apply_tooltip(self._format_combo,
                      "File format — auto-detected from extension",
                      "MAT for LabChart, ordinary/continuous EDF/BDF for biosignal "
                      "(discontinuous EDF+D/BDF+D fails closed), "
                      "custom_text for CSV/TSV/other delimited files")
        apply_tooltip(self._profile_combo,
                      "Load a previously saved import profile",
                      "Profiles remember column mappings and text settings")
        apply_tooltip(self._save_profile_btn,
                      "Save the current settings as a reusable import profile")

        # 3. File preview
        self._preview_group = QGroupBox("File Preview")
        preview_layout = QVBoxLayout(self._preview_group)
        self._source_preview = QPlainTextEdit()
        self._source_preview.setReadOnly(True)
        self._source_preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self._source_preview.setAccessibleName("Source text preview with row numbers")
        self._source_preview.setFixedHeight(self.fontMetrics().lineSpacing() * 5 + 12)
        self._source_preview.hide()
        preview_layout.addWidget(self._source_preview)
        self._preview_table = QTableWidget()
        self._preview_table.setAccessibleName("Parsed signal samples")
        self._preview_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers)
        self._preview_table.setAlternatingRowColors(True)
        self._preview_table.setMaximumHeight(220)
        preview_layout.addWidget(self._preview_table)
        root.addWidget(self._preview_group)

        # 4. Custom text settings
        self._custom_text_group = QGroupBox("Text File Settings")
        ct_layout = QFormLayout(self._custom_text_group)
        ct_layout.setSpacing(6)

        self._header_row_spin = QSpinBox()
        self._header_row_spin.setRange(-1, 999)
        self._header_row_spin.setValue(0)
        self._header_row_spin.setSpecialValueText("(no header)")
        ct_layout.addRow("Header row (0-based):", self._header_row_spin)

        self._data_start_spin = QSpinBox()
        self._data_start_spin.setRange(0, 9999)
        self._data_start_spin.setValue(1)
        ct_layout.addRow("Data start row (0-based):", self._data_start_spin)

        self._delimiter_edit = QLineEdit(",")
        self._delimiter_edit.setMaximumWidth(60)
        ct_layout.addRow("Delimiter:", self._delimiter_edit)

        self._decimal_edit = QLineEdit(".")
        self._decimal_edit.setMaximumWidth(60)
        ct_layout.addRow("Decimal separator:", self._decimal_edit)

        self._time_col_edit = QLineEdit()
        self._time_col_edit.setPlaceholderText("(none)")
        ct_layout.addRow("Time column (seconds):", self._time_col_edit)

        self._sampling_rate_edit = QLineEdit()
        self._sampling_rate_edit.setPlaceholderText("e.g. 1000")
        ct_layout.addRow("Sampling rate (Hz):", self._sampling_rate_edit)

        self._marker_col_edit = QLineEdit()
        self._marker_col_edit.setPlaceholderText("(none)")
        ct_layout.addRow("Marker column:", self._marker_col_edit)

        self._refresh_btn = QPushButton("Refresh Preview")
        ct_layout.addRow("", self._refresh_btn)

        root.addWidget(self._custom_text_group)

        apply_tooltip(
            self._header_row_spin,
            "Zero-based index of the row that contains the column names.",
            "Row numbering starts at 0 — the very first line of the file is row 0. Set to -1 "
            "if the file has NO header row; the parser will then synthesise column names "
            "(Col_0, Col_1, …).",
        )
        apply_tooltip(
            self._data_start_spin,
            "Zero-based index of the first row that contains numeric data.",
            "Usually one row after the header. Use this to skip a units row, a comments row, "
            "or device metadata lines above the data. Must be greater than the header row "
            "index.",
        )
        apply_tooltip(
            self._delimiter_edit,
            "Single character separating columns, or 'auto' for delimiter sniffing.",
            "Common values: ',' (CSV), '\\t' (TSV, type 'tab'), ';' (European CSV locales), "
            "'|' (rare). 'auto' counts tabs, semicolons and commas in the header or first data row. Quoted "
            "strings containing the delimiter are honoured.",
        )
        apply_tooltip(
            self._decimal_edit,
            "Character used as the decimal point in numeric cells.",
            "Use '.' for English/scientific files, ',' for locales where 3,14 means 3.14. "
            "If the decimal and delimiter would collide (e.g. both ','), set a different "
            "Delimiter above (semicolon or tab) or the parser cannot disambiguate.",
        )
        apply_tooltip(
            self._time_col_edit,
            "Name of the column whose values are timestamps in seconds since recording start.",
            "When set, the parser uses this column as the native time axis for every signal "
            "loaded from this file — no resampling. Leave empty if there is no time column; "
            "the parser will synthesise a uniform axis using the Sampling rate below.",
        )
        apply_tooltip(
            self._sampling_rate_edit,
            "Uniform sampling rate (Hz) used to build a synthetic time axis when no time "
            "column exists.",
            "Must be strictly positive. Ignored if a Time column is specified. Values are "
            "assumed evenly spaced at 1/rate seconds; gaps and jitter must come from a time "
            "column if present.",
        )
        apply_tooltip(
            self._marker_col_edit,
            "Name of a column containing event markers or labels.",
            "If present, marker values are kept alongside the signal time axis and become "
            "available for segment creation (markers → segments) and for overlay on plots. "
            "Leave empty if the file has no such column.",
        )
        apply_tooltip(
            self._refresh_btn,
            "Re-parse the file with the current custom-text settings.",
            "Useful after changing header / data-start / delimiter / decimal fields — the "
            "preview panel and signal list update without reopening the dialog.",
        )

        # 5. Channel mapping table
        self._mapping_group = QGroupBox("Channel Mapping")
        mapping_layout = QVBoxLayout(self._mapping_group)
        self._mapping_table = QTableWidget()
        self._mapping_table.setAccessibleName("Channel mapping")
        self._mapping_table.setColumnCount(4)
        self._mapping_table.setHorizontalHeaderLabels(
            ["Channel", "Category", "Source unit", "Import?"])
        self._mapping_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        self._mapping_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents)
        self._mapping_table.horizontalHeader().setSectionResizeMode(
            2, QHeaderView.ResizeMode.ResizeToContents)
        self._mapping_table.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.ResizeToContents)
        self._mapping_table.setAlternatingRowColors(True)
        mapping_layout.addWidget(self._mapping_table)
        root.addWidget(self._mapping_group, stretch=1)
        root.setAlignment(Qt.AlignmentFlag.AlignTop)

        # 6. Markers preview
        self._markers_label = QLabel("Markers: (none)")
        self._markers_label.setTextFormat(Qt.TextFormat.PlainText)
        self._markers_label.setWordWrap(True)
        root.addWidget(self._markers_label)

        # 7. Cancel / Import buttons
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
        )
        self._import_btn = self._btn_box.addButton(
            "Import", QDialogButtonBox.ButtonRole.AcceptRole)
        self._import_btn.setEnabled(False)
        self._status = QLabel()
        self._status.setWordWrap(True)
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        footer = QHBoxLayout()
        footer.addWidget(self._status, stretch=1)
        footer.addWidget(self._btn_box)
        outer.addLayout(footer)

        apply_tooltip(self._import_btn,
                      "Import the selected channels into the study")

    # ── signal wiring ────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._browse_btn.clicked.connect(self._on_browse)
        self._format_combo.currentIndexChanged.connect(
            self._on_format_changed)
        self._profile_combo.currentTextChanged.connect(
            self._on_profile_selected)
        self._save_profile_btn.clicked.connect(self._on_save_profile)
        self._refresh_btn.clicked.connect(self._on_refresh_preview)
        self._btn_box.rejected.connect(self.reject)
        self._import_btn.clicked.connect(self._on_import_clicked)
        self._mapping_table.cellChanged.connect(self._on_mapping_cell_changed)
        for edit in (self._delimiter_edit, self._decimal_edit, self._time_col_edit,
                     self._sampling_rate_edit, self._marker_col_edit):
            edit.textChanged.connect(self._text_settings_changed)
        for spin in (self._header_row_spin, self._data_start_spin):
            spin.valueChanged.connect(self._text_settings_changed)
        self._header_row_spin.valueChanged.connect(self._adjust_data_start)

    def _adjust_data_start(self, header: int) -> None:
        if header == -1 and self._data_start_spin.value() == 1:
            self._data_start_spin.setValue(0)
        elif header == 0 and self._data_start_spin.value() == 0:
            self._data_start_spin.setValue(1)

    def _text_settings_changed(self) -> None:
        if self._recording is not None:
            self._pending_mapping = self.get_column_mapping()
        self._invalidate_preview()

    # ── browse ───────────────────────────────────────────────────────

    def _on_browse(self) -> None:
        filters = (
            "All supported files (*.mat *.edf *.bdf *.adicht *.csv *.tsv *.txt);;"
            "MAT files (*.mat);;"
            "EDF/BDF files (*.edf *.bdf);;"
            "ADInstruments files (*.adicht);;"
            "Text files (*.csv *.tsv *.txt);;"
            "All files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Select File to Import", "", filters)
        if not path:
            return
        self._select_file(path)

    def _select_file(self, path: str) -> None:
        self._file_path_edit.setText(path)
        fmt = self._fixed_format or _detect_format(path)
        with QSignalBlocker(self._format_combo):
            self._format_combo.setCurrentIndex(self._format_combo.findData(fmt))
        self._reload_profiles()
        self._on_format_changed()

    # ── format change ────────────────────────────────────────────────

    def _on_format_changed(self) -> None:
        self._pending_mapping = None
        self._text_encoding = "auto"
        self._text_columns = []
        self._profile_combo.setCurrentIndex(0)
        fmt = self._format_combo.currentData()
        self._update_custom_text_visibility()
        path = self._file_path_edit.text()
        if path and fmt == "custom_text":
            self._load_source_preview(path)
        self._invalidate_preview()
        if path and fmt != "custom_text":
            self._parse_and_populate(path, fmt)

    def _load_source_preview(self, path: str) -> None:
        """Show the source headers before the operator needs to name the time column."""
        try:
            with Path(path).open("rb") as source:
                sample = source.read(_PREVIEW_BYTES + 1)
        except OSError as exc:
            self._source_preview.setPlainText(str(exc))
            return
        for encoding in ("utf-8-sig", "cp1252", "cp1250", "latin-1"):
            try:
                # A partial character at the preview boundary belongs to the next chunk.
                decoder = codecs.getincrementaldecoder(encoding)()
                text = decoder.decode(sample[:_PREVIEW_BYTES], final=len(sample) <= _PREVIEW_BYTES)
                rows = text.splitlines()[:_PREVIEW_ROWS]
                break
            except UnicodeDecodeError:
                continue
        self._source_preview.setPlainText("\n".join(f"{i}    {row}" for i, row in enumerate(rows)))

    def _invalidate_preview(self) -> None:
        self._recording = None
        self._clear_tables()
        self._update_import_button()

    def _update_custom_text_visibility(self) -> None:
        is_text = self._format_combo.currentData() == "custom_text"
        self._custom_text_group.setVisible(is_text)

    # ── profiles ─────────────────────────────────────────────────────

    def _reload_profiles(self) -> None:
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()
        self._profile_combo.addItem("(none)")
        if self._profiles_dir:
            profiles = list_profiles(self._profiles_dir)
            for p in profiles:
                if self._fixed_format and p.format_type != self._fixed_format:
                    continue
                profile_path = p.storage_path or str(
                    profile_path_for_name(self._profiles_dir, p.name)
                )
                self._profile_combo.addItem(p.name, profile_path)
        self._profile_combo.blockSignals(False)

    def _on_profile_selected(self, name: str) -> None:
        if name == "(none)" or not self._profiles_dir:
            return
        profile_path_data = self._profile_combo.currentData()
        if isinstance(profile_path_data, str) and profile_path_data.strip():
            profile_path = Path(profile_path_data)
        else:
            profile_path = profile_path_for_name(self._profiles_dir, name)
        if not profile_path.is_file():
            return
        try:
            profile = ImportProfile.load(str(profile_path))
        except Exception as exc:
            QMessageBox.warning(self, "Profile Error",
                                f"Could not load profile: {exc}")
            return

        # Apply profile settings
        index = self._format_combo.findData(profile.format_type)
        if index < 0 or (self._fixed_format and profile.format_type != self._fixed_format):
            QMessageBox.warning(self, "Profile Error", f"Unsupported file format: {profile.format_type}")
            return
        with QSignalBlocker(self._format_combo):
            self._format_combo.setCurrentIndex(index)
        self._update_custom_text_visibility()
        if profile.format_type == "custom_text" and self._file_path_edit.text():
            self._load_source_preview(self._file_path_edit.text())

        if profile.config is not None:
            self._set_text_config(profile.config)

        self._pending_mapping = profile.column_mapping
        if path := self._file_path_edit.text():
            self._parse_and_populate(path, profile.format_type)
            if self._recording is not None:
                self._apply_column_mapping(profile.column_mapping, prefer_source_units=True)

    def _set_text_config(self, cfg) -> None:
        self._text_encoding = cfg.encoding
        self._text_columns = list(cfg.columns_to_import)
        self._header_row_spin.setValue(cfg.header_row if cfg.header_row is not None else -1)
        self._data_start_spin.setValue(cfg.data_start_row)
        self._delimiter_edit.setText("tab" if cfg.delimiter == "\t" else cfg.delimiter)
        self._decimal_edit.setText(cfg.decimal_separator)
        self._time_col_edit.setText(cfg.time_column or "")
        self._sampling_rate_edit.setText(str(cfg.sampling_rate) if cfg.sampling_rate is not None else "")
        self._marker_col_edit.setText(cfg.marker_column or "")

    def _apply_column_mapping(
        self, mapping: dict[str, ColumnAssignment], *, prefer_source_units: bool = False,
    ) -> None:
        """Apply saved column mapping to the current mapping table rows."""
        missing = set(mapping)
        differences = []
        for row in range(self._mapping_table.rowCount()):
            ch_item = self._mapping_table.item(row, 0)
            if ch_item is None:
                continue
            ch_name = ch_item.text()
            if ch_name not in mapping:
                self._mapping_table.cellWidget(row, 3).setChecked(False)
                continue
            assignment = mapping[ch_name]
            missing.discard(ch_name)

            # Category combo
            combo = self._mapping_table.cellWidget(row, 1)
            if combo is not None and isinstance(combo, QComboBox):
                idx = combo.findData(assignment.category)
                if idx < 0 and assignment.category:
                    differences.append(f"Choose a category for {ch_name}. Saved category {assignment.category} is unknown.")
                combo.setCurrentIndex(max(0, idx))

            # Unit
            unit_item = self._mapping_table.item(row, 2)
            if unit_item is not None:
                source_unit = self._recording.channels[row].unit
                unit = assignment.unit or source_unit
                if source_unit and unit != source_unit:
                    if prefer_source_units:
                        differences.append(f"{ch_name} uses {source_unit} (profile has {unit}).")
                        unit = source_unit
                    else:
                        differences.append(f"{ch_name} uses saved unit {unit}. The file declares {source_unit}.")
                unit_item.setText(unit)

            # Import checkbox — import if category is assigned
            cb = self._mapping_table.cellWidget(row, 3)
            if cb is not None and isinstance(cb, QCheckBox):
                cb.setChecked(cb.isEnabled())
        if missing:
            differences.append("Missing channels: " + ", ".join(sorted(missing)))
        if differences:
            QMessageBox.warning(self, "Review Channel Mapping",
                                "Check the selected channels and source units before importing.\n\n"
                                + "\n".join(differences))

    def _on_save_profile(self) -> None:
        if not self._profiles_dir:
            QMessageBox.warning(self, "No Profile Directory",
                                "Profile directory is not configured.")
            return

        fmt = self._format_combo.currentData()
        try:
            config = self._build_text_config() if fmt == "custom_text" else None
        except ValueError as exc:
            QMessageBox.warning(self, "Check Text File Settings", str(exc))
            return
        if self._file_path_edit.text() and self._recording is None:
            QMessageBox.warning(self, "Preview Required", "Refresh the file preview before saving its channel mapping.")
            return
        name, ok = QInputDialog.getText(
            self, "Save Import Profile", "Profile name:")
        if not ok or not name.strip():
            return
        name = name.strip()

        profile = ImportProfile(
            name=name,
            format_type=fmt,
            config=config,
            column_mapping=self.get_column_mapping(),
        )
        save_path = str(profile_path_for_name(self._profiles_dir, name))
        index = self._profile_combo.findText(name)
        if index >= 0 and self._profile_combo.itemData(index):
            save_path = self._profile_combo.itemData(index)
        if Path(save_path).exists():
            choice = QMessageBox.question(
                self, "Replace Import Profile?", f"Replace the saved settings in {Path(save_path).name}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if choice != QMessageBox.StandardButton.Yes:
                return
        try:
            profile.save(save_path)
        except Exception as exc:
            QMessageBox.warning(self, "Save Error",
                                f"Could not save profile: {exc}")
            return

        self._reload_profiles()
        with QSignalBlocker(self._profile_combo):
            self._profile_combo.setCurrentText(name)

    # ── parsing ──────────────────────────────────────────────────────

    def _on_refresh_preview(self) -> None:
        path = self._file_path_edit.text()
        if not path:
            QMessageBox.information(self, "No File",
                                    "Please select a file first.")
            return
        if self._recording is not None:
            self._pending_mapping = self.get_column_mapping()
        self._parse_and_populate(path, "custom_text")
        if self._recording is not None and self._pending_mapping is not None:
            self._apply_column_mapping(self._pending_mapping)

    def _parse_and_populate(self, path: str, fmt: str) -> None:
        """Parse the file and populate preview + mapping tables."""
        try:
            hashes = compute_source_hashes([path], use_cache=False)
            if not hashes:
                raise ValueError("Check that the file is available and readable.")
            if self._expected_hashes and hashes != self._expected_hashes:
                raise ValueError(
                    "The file differs from this recording's saved source. "
                    "Select the recording in the study to review the change before remapping."
                )
            if fmt == "mat":
                from nova_research.parsers_mat import parse_mat
                self._recording = parse_mat(path)
            elif fmt == "edf":
                from nova_research.parsers_edf import parse_edf
                self._recording = parse_edf(path)
            elif fmt == "adicht":
                from nova_research.parsers_adicht import parse_adicht
                self._recording = parse_adicht(path)
            elif fmt == "custom_text":
                from nova_research.parsers_generic import parse_generic_text
                config = self._build_text_config()
                self._recording = parse_generic_text(path, config, on_error="nan")
            else:
                QMessageBox.warning(self, "Unknown Format",
                                    f"Unsupported format: {fmt}")
                return
            self._recording.source_hashes = hashes
        except Exception as exc:
            logger.exception("Import parse error: %s", exc)
            QMessageBox.critical(
                self, "Parse Error",
                f"Could not parse file:\n\n{exc}")
            self._recording = None
            self._clear_tables()
            self._update_import_button()
            self._status.setText("Check the file format and settings, then try the preview again."
                                 if fmt == "custom_text" else "Choose another file or check its format.")
            return

        self._populate_preview()
        with QSignalBlocker(self._mapping_table):
            self._populate_mapping()
        self._populate_markers()
        self._update_import_button()

        # Show warning if parser encountered issues during preview
        if (
            self._recording is not None
            and getattr(self._recording, "import_warnings", [])
        ):
            warnings = self._recording.import_warnings
            QMessageBox.warning(
                self,
                "Import Preview Warnings",
                f"Preview parsed with {len(warnings)} warning(s):\n\n"
                + "\n".join(f"- {w}" for w in warnings[:10])
                + ("\n..." if len(warnings) > 10 else ""),
            )

    def _build_text_config(self):
        """Build a GenericTextConfig from the custom text UI fields."""
        from nova_research.parsers_generic import GenericTextConfig

        header_val = self._header_row_spin.value()
        header_row = header_val if header_val >= 0 else None

        data_start = self._data_start_spin.value()
        if header_row is not None and header_row >= data_start:
            raise ValueError(
                f"Header row ({header_row}) must be before data start row "
                f"({data_start}). Please adjust the row settings."
            )

        delimiter = self._delimiter_edit.text() or ","
        # Interpret "tab" or "\\t" as actual tab
        if delimiter.lower() in ("tab", "\\t"):
            delimiter = "\t"

        time_col = self._time_col_edit.text().strip() or None
        marker_col = self._marker_col_edit.text().strip() or None

        sr_text = self._sampling_rate_edit.text().strip()
        sampling_rate: float | None = None
        if sr_text:
            try:
                sampling_rate = float(sr_text)
            except ValueError as exc:
                raise ValueError(
                    f"Sampling rate must be numeric, got {sr_text!r}."
                ) from exc
            if not math.isfinite(sampling_rate) or sampling_rate <= 0.0:
                raise ValueError(
                    "Sampling rate must be a finite positive value in Hz, "
                    f"got {sr_text!r}."
                )

        return GenericTextConfig(
            header_row=header_row,
            data_start_row=self._data_start_spin.value(),
            delimiter=delimiter,
            decimal_separator=self._decimal_edit.text() or ".",
            time_column=time_col,
            sampling_rate=sampling_rate,
            marker_column=marker_col,
            encoding=self._text_encoding,
            columns_to_import=list(self._text_columns),
        )

    # ── preview table ────────────────────────────────────────────────

    def _populate_preview(self) -> None:
        """Fill the preview table with first N rows of parsed channel data."""
        rec = self._recording
        self._source_preview.hide()
        self._preview_group.setTitle("Source Values by Sample Number")
        self._preview_group.show()
        self._preview_table.show()
        if rec is None or not rec.channels:
            self._preview_table.setRowCount(0)
            self._preview_table.setColumnCount(0)
            return

        channels = rec.channels
        show_time = rec.source_format == "generic_text"
        col_count = len(channels) + int(show_time)
        max_samples = max(len(ch.samples) for ch in channels)
        row_count = min(max_samples, _PREVIEW_ROWS)

        self._preview_table.setColumnCount(col_count)
        self._preview_table.setRowCount(row_count)
        names = [identity.mapping_key for identity in import_channel_names([ch.name for ch in channels])]
        self._preview_table.setHorizontalHeaderLabels((["Time (s)"] if show_time else []) + names)

        for c_idx, ch in enumerate(channels, start=int(show_time)):
            for r_idx in range(row_count):
                detail = ""
                if r_idx < len(ch.samples):
                    val = ch.samples[r_idx]
                    text = f"{val:.6g}"
                    time = ch.timestamps[r_idx] if ch.timestamps is not None else r_idx / ch.sampling_rate
                    detail = f"{float(val)} {ch.unit} at {float(time)} s"
                    if show_time and c_idx == 1:
                        self._preview_table.setItem(r_idx, 0, QTableWidgetItem(str(float(time))))
                else:
                    text = ""
                item = QTableWidgetItem(text)
                item.setToolTip(detail)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._preview_table.setItem(r_idx, c_idx, item)

        # Show row count hint when data exceeds preview limit
        if max_samples > _PREVIEW_ROWS:
            self._preview_table.setToolTip(
                f"Showing first {_PREVIEW_ROWS} rows of {max_samples} total"
            )
        else:
            self._preview_table.setToolTip("")

    # ── channel mapping table ────────────────────────────────────────

    def _populate_mapping(self) -> None:
        """Fill the channel mapping table from parsed recording channels."""
        rec = self._recording
        if rec is None:
            self._mapping_table.setRowCount(0)
            return

        channels = rec.channels
        self._mapping_group.setVisible(bool(channels))
        self._mapping_table.setRowCount(len(channels))

        # Channel names matching more than one category: the auto-mapper
        # deliberately refuses to guess, so the row is left unassigned and the
        # ambiguity is reported once the table is complete.
        ambiguous: List[tuple[str, str]] = []

        identities = import_channel_names([channel.name for channel in channels])
        for row, (ch, identity) in enumerate(zip(channels, identities)):
            # Col 0: Channel name (read-only)
            name_item = QTableWidgetItem(identity.mapping_key)
            if identity.mapping_key != ch.name:
                name_item.setToolTip(f"Source channel {row + 1}: {ch.name}")
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._mapping_table.setItem(row, 0, name_item)

            # Col 1: Category combo
            combo = QComboBox()
            combo.setAccessibleName(f"Category for {identity.mapping_key}")
            combo.addItem(_SKIP_LABEL, None)
            for label, key in _CATEGORY_OPTIONS:
                combo.addItem(label, key)
            try:
                suggested = suggest_category(ch.name)
            except AmbiguousChannelError as exc:
                suggested = None
                ambiguous.append((ch.name, str(exc)))
                name_item.setToolTip(str(exc))
                combo.setToolTip(str(exc))
            if suggested is not None and not is_marker_channel(ch.name):
                combo.setCurrentIndex(combo.findData(suggested.name))
            self._mapping_table.setCellWidget(row, 1, combo)

            # Col 2: Unit (editable)
            unit_item = QTableWidgetItem(suggest_unit(ch.name, ch.unit or ""))
            self._mapping_table.setItem(row, 2, unit_item)

            # Col 3: Import checkbox
            cb = QCheckBox()
            cb.setAccessibleName(f"Import {identity.mapping_key}")
            should_import = combo.currentData() is not None
            cb.setEnabled(should_import)
            cb.setChecked(should_import)
            cb.stateChanged.connect(self._update_import_button)
            self._mapping_table.setCellWidget(row, 3, cb)
            combo.currentIndexChanged.connect(
                lambda _index, category=combo, check=cb:
                    self._on_mapping_category_changed(category, check))

        if ambiguous:
            QMessageBox.warning(
                self,
                "Ambiguous Channel Names",
                f"{len(ambiguous)} channel(s) matched more than one signal "
                "category and were left unassigned — choose a category for "
                "each before importing:\n\n"
                + "\n".join(f"- {message}" for _name, message in ambiguous),
            )

    # ── markers preview ──────────────────────────────────────────────

    def _populate_markers(self) -> None:
        """Show marker count and first few labels."""
        rec = self._recording
        self._markers_label.setVisible(rec is not None)
        if rec is None or not rec.markers:
            self._markers_label.setText("Markers: (none)")
            return
        count = len(rec.markers)
        labels = [m.label for m in rec.markers[:5]]
        preview = ", ".join(labels)
        if count > 5:
            preview += f", ... ({count} total)"
        else:
            preview += f" ({count} total)"
        self._markers_label.setText(f"Markers: {preview}")

    # ── import button state ──────────────────────────────────────────

    def _on_mapping_category_changed(self, category: QComboBox, check: QCheckBox) -> None:
        assigned = category.currentData() is not None
        check.setEnabled(assigned)
        with QSignalBlocker(check):
            check.setChecked(assigned)
        self._update_import_button()

    def _on_mapping_cell_changed(self, row: int, column: int) -> None:
        if column == 2:
            self._update_import_button()

    def _update_import_button(self) -> None:
        """Show the next action when the current settings cannot be imported."""
        count = 0
        unit_feedback = ""
        detail = ""
        if self._recording is not None:
            for row, name, assignment in self._selected_assignments():
                count += 1
                if not unit_feedback:
                    declared = str(assignment.unit or self._recording.channels[row].unit or "").strip()
                    detail = _unit_error(assignment.category, declared)
                    if detail:
                        action = "Check" if declared else "Enter"
                        unit_feedback = f"{action} the recorded unit for {name}. Double-click its Source unit cell to edit."
        self._import_btn.setEnabled(count > 0 and not unit_feedback)
        self._status.setToolTip(detail)
        if unit_feedback:
            feedback = unit_feedback
        elif count:
            total = self._mapping_table.rowCount()
            feedback = f"{count} of {total} channel{'s' if total != 1 else ''} selected."
        elif self._recording is not None:
            feedback = "Choose a channel category and select at least one channel to import."
        elif not self._file_path_edit.text():
            feedback = "Browse to a recording file to begin."
        elif self._format_combo.currentData() == "custom_text":
            if not self._time_col_edit.text().strip() and not self._sampling_rate_edit.text().strip():
                feedback = "Enter the time column or sampling rate, then refresh the preview."
            else:
                feedback = "Refresh the preview to map channels with these settings."
        else:
            feedback = "Choose a file and check its format."
        self._status.setText(feedback)

    # ── clear ────────────────────────────────────────────────────────

    def _clear_tables(self) -> None:
        self._preview_table.setRowCount(0)
        self._preview_table.setColumnCount(0)
        self._mapping_table.setRowCount(0)
        self._markers_label.setText("Markers: (none)")
        self._markers_label.hide()
        self._mapping_group.hide()
        show_text = bool(self._file_path_edit.text()) and self._format_combo.currentData() == "custom_text"
        self._preview_group.setTitle("Source Text Preview (row numbers start at 0)")
        self._preview_group.setVisible(show_text)
        self._source_preview.setVisible(show_text)
        self._preview_table.hide()

    # ── import action ────────────────────────────────────────────────

    def _on_import_clicked(self) -> None:
        if self._recording is None:
            QMessageBox.warning(self, "No Data",
                                "No file has been parsed yet.")
            return
        if self._import_btn.isEnabled():
            if compute_source_hashes(self._recording.file_paths, use_cache=False) != self._recording.source_hashes:
                self._invalidate_preview()
                QMessageBox.warning(self, "Recording Changed",
                                    "The source changed or became unavailable. Reopen it and check the new preview.")
                return
            self.accept()

    # ── public API ───────────────────────────────────────────────────

    def get_recording(self) -> Optional[ParsedRecording]:
        """Return the ParsedRecording built from the imported file."""
        return self._recording

    def get_column_mapping(self) -> Dict[str, ColumnAssignment]:
        """Return channel-name -> ColumnAssignment for all mapped channels."""
        return {name: assignment for _, name, assignment in self._selected_assignments()}

    def _selected_assignments(self) -> Iterator[tuple[int, str, ColumnAssignment]]:
        for row in range(self._mapping_table.rowCount()):
            ch_item = self._mapping_table.item(row, 0)
            if ch_item is None:
                continue
            ch_name = ch_item.text()

            cb = self._mapping_table.cellWidget(row, 3)
            if cb is None or not isinstance(cb, QCheckBox) or not cb.isChecked():
                continue

            combo = self._mapping_table.cellWidget(row, 1)
            if combo is None or not isinstance(combo, QComboBox):
                continue
            category = combo.currentData()
            if category is None:
                continue

            unit_item = self._mapping_table.item(row, 2)
            unit = unit_item.text() if unit_item else ""

            yield row, ch_name, ColumnAssignment(category=category, unit=unit)
