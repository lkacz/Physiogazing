"""Single-session Finapres processing, review and export."""

import math
import re
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from functools import partial
from pathlib import Path
from threading import Event

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QAbstractTableModel,
    QObject,
    QSignalBlocker,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.finapres_browser import FinapresBrowser
from nova_desktop.finapres_presets import FinapresPresets
from nova_desktop.finapres_session import load_finapres_session
from nova_desktop.finapres_workspace import SUFFIX, apply_workspace
from nova_desktop.finapres_workspace_actions import FinapresWorkspaces
from nova_desktop.help_resources import resolve_help_resource
from nova_desktop.widgets.detection_overlay import DetectionEnvelopeOverlay
from nova_desktop.widgets.finapres_blocks import FinapresBlocks
from nova_desktop.widgets.finapres_plot_review import FinapresPlotReviewTools
from nova_desktop.widgets.finapres_poincare import FinapresPoincarePanel
from nova_desktop.widgets.finapres_trace import FinapresTraceTools
from nova_desktop.widgets.segment_coverage_panel import SegmentCoveragePanel
from nova_desktop.widgets.trace_display import RecordingTimeAxis
from nova_desktop.workers.base_worker import FunctionWorker, after_worker_finished
from nova_research.config import MAD_CONSISTENCY_CONSTANT
from nova_services.app_metadata import APP_RELEASE_STAGE, APP_VERSION, APP_WINDOW_TITLE
from nova_services.finapres_means import (
    finapres_mean_rows,
    finapres_sample_use,
    validate_wide_block_labels,
)
from nova_services.finapres_processing import (
    finapres_filled_mask,
    finapres_mad_assessed_mask,
    finapres_mad_envelope,
    finapres_review_context,
    finapres_sample_status,
    finapres_signal_unit,
    is_finapres_measurement,
    process_finapres_signal,
)
from nova_services.finapres_session_export import export_finapres_session
from nova_services.io_service import extract_session_identity, get_ingest_diagnostics
from nova_services.segments import canonical_block_label
from nova_services.state_cache_keys import source_hashes_from_session
from nova_services.tier1_decimate import build_plot_series_from_indices
from nova_services.user_exclusions import signal_exclusion_regions, user_exclusion_mask


def _priority_import_notes(notes):
    """Put source selection, timing and marker issues before ordinary missing values."""
    routine = {"nonfinite_values_preserved_as_missing", "empty_data_frame"}
    warnings = set(notes.get("warnings", ()))
    return [event["message"] for event in notes.get("events", ())
            if event.get("code") not in routine and event.get("message") in warnings]


def _read_project_participant(path, source):
    if path is None or source is None or not path.is_file():
        return None, ""
    from nova_services.finapres_project_export import (
        finapres_project_participant,
        finapres_project_recording_id,
    )

    try:
        uid = finapres_project_recording_id(source_hashes_from_session(source))
        return finapres_project_participant(path, uid), ""
    except (ValueError, OSError) as exc:
        return None, f"Could not read the project participant ID. {exc}"


class _MeansPreview(QObject):
    """A replaceable calculation with no reference to the window or its widgets."""

    finished = Signal(object, object)

    def __init__(self, session, keys, windows, regions, notes):
        super().__init__()
        self.cancelled = Event()
        # Simple view replaces signal objects on each edit. Freeze the mapping.
        # Keep the paired pressure and device flags available to the same
        # review checks as the export, even for a single selected channel.
        snapshot = replace(session, signals=session.signals.copy())
        self.calculate = partial(
            finapres_mean_rows, snapshot, keys, windows, exclusion_regions=regions,
            block_notes=notes, cancelled=self.cancelled.is_set,
        )

    def run(self):
        if self.cancelled.is_set():
            return
        try:
            result = self.calculate()
        except Exception as exc:  # noqa: BLE001 - report background failures on the GUI thread
            result = exc
        if not self.cancelled.is_set():
            self.finished.emit(self, result)


class _MeansModel(QAbstractTableModel):
    """Render only visible cells when a protocol contains thousands of bins."""

    columns = (
        ("Window", "segment"), ("Signal", "signal_id"), ("Unit", "unit"),
        ("Total", "n_total"), ("Used", "n_used"), ("Filled", "n_filled"),
        ("Beat / sample\nmean", "mean"), ("Time-weighted\nmean", "time_weighted_mean"),
        ("Covered\n(s)", "time_covered_sec"), ("Coverage\n(%)", "time_coverage_pct"),
        ("Excluded", "n_excluded"), ("Missing", "n_missing"),
        ("MAD n", "n_assessed"), ("MAD used", "n_used_assessed"),
        ("Original mean", "original_mean"), ("Review", "review_notes"),
    )
    tips = {
        "mean": "Arithmetic mean. Each usable beat or native sample in this window has equal weight.",
        "time_weighted_mean": (
            "Area under straight lines between adjacent usable samples, divided by covered time. "
            "Lines are clipped at the window boundaries and can use samples just outside the window. "
            "A dash means no time was covered."
        ),
        "time_covered_sec": (
            "Seconds supported by usable sample pairs, excluding interruptions, missing values "
            "and rejected intervals. No extrapolation beyond the data."
        ),
        "time_coverage_pct": "Covered seconds as a percentage of the entire window duration.",
        "original_mean": "Finite source measurements outside exclusion regions, before filtering and manual edits.",
        "n_assessed": "All samples assessed by MAD in this window, including excluded samples.",
        "n_used_assessed": "Samples used in the arithmetic mean that received a MAD assessment.",
        "n_used": "Number of samples used in the arithmetic mean.",
    }

    @staticmethod
    def format_value(value, suffix=""):
        return "—" if value is None else f"{value:.8g}{suffix}"

    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []

    def set_rows(self, rows):
        # Keep both means in view in the narrow side panel. Retain the full
        # ID for ambiguous names, and always in tooltips, details and exports.
        labels = {}
        for row in rows:
            key = row["signal_id"]
            if key not in labels:
                labels[key] = key.split(":", 1)[-1].removesuffix(f"({row['unit']})").strip()
        counts = Counter(labels.values())
        self.beginResetModel()
        self._short_names = {k: v for k, v in labels.items() if v and counts[v] == 1}
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.columns)

    def headerData(self, section, orientation, role):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.ToolTipRole:
            return self.tips.get(self.columns[section][1])
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.columns[section][0]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        field = self.columns[index.column()][1]
        if role == Qt.ItemDataRole.ToolTipRole:
            tip = self.tips.get(field)
            return ((tip + "\n" if tip else "")
                    + f"{row['segment']} · [{row['start_sec']}, {row['stop_sec']}) s\n"
                    f"{row['signal_id']} · {row['n_used_assessed']} of {row['n_used']} used samples assessed by MAD\n"
                    f"{row['n_assessed']} assessed in the full window, including excluded samples")
        if role == Qt.ItemDataRole.TextAlignmentRole and index.column() >= 3:
            return Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        if role == Qt.ItemDataRole.DisplayRole:
            if field == "signal_id":
                return self._short_names.get(row[field], row[field])
            if field in ("mean", "time_weighted_mean", "time_covered_sec", "time_coverage_pct", "original_mean"):
                return self.format_value(row.get(field))
            return str(row.get(field, ""))
        return None


class _SignalItem(QListWidgetItem):
    """Keep the original channel order within each check state."""

    def __init__(self, key, source_index):
        super().__init__(key)
        self.source_index = source_index
        self.setData(Qt.ItemDataRole.UserRole, key)

    def __lt__(self, other):
        if self.checkState() != other.checkState():
            return self.checkState() == Qt.CheckState.Checked
        return self.source_index < other.source_index


class FinapresWindow(QMainWindow):
    def __init__(self, *, settings=None):
        super().__init__()
        self.setWindowTitle(f"{APP_WINDOW_TITLE} · Finapres session")
        self.resize(1280, 800)
        self.session = None
        self.raw_session = None
        self.edits = {}
        self.unexported_edits = set()
        self.dirty = False
        self._job = None
        self._focus_notes_after_load = False
        self._pending_preview = None
        self._assessed = {}
        self._sample_use = {}
        self._window_bounds = None
        self._analysis_error = ""
        self._wide_error = ""
        self._readiness_text = ""
        self._success = None
        self._study_window = None
        self._study_to_open = None
        self._opening_workspace = False
        self._focus_window = None
        self._sample_available = False
        self._missed_sample = None
        self.project_path = None
        self.project_layout = "both"
        self._shown_participant = ""
        self.session_csv_layout = "both"
        self._mark = None
        self._undo = []
        self._redo = []
        self._build_ui(settings)
        self._initial_settings = self._settings()
        self._update_controls()
        self.workspaces.watch()

    def _build_ui(self, settings):
        menu = self.menuBar().addMenu("File")
        menu.addAction("Open Finapres folder…", self.open_folder)
        menu.addAction("Open Finapres files…", self.open_files)
        self.workspaces = FinapresWorkspaces(self, menu, settings)
        self.presets = FinapresPresets(self, menu)
        menu.addSeparator()
        project = menu.addMenu("Project results")
        project.addAction("Choose project file…", self.choose_project)
        self.disconnect_project_action = project.addAction("Disconnect project file", self.disconnect_project)
        self.save_session_csvs = project.addAction("Also save individual session CSVs")
        self.save_session_csvs.setCheckable(True)
        self.save_session_csvs.setChecked(True)
        self.session_only_action = menu.addAction("Export session CSVs only…", self.choose_session_directory)
        formats = menu.addMenu("Session CSV layout")
        self.layout_actions = QActionGroup(formats)
        for key, label in (("both", "Both wide and long"), ("wide", "Wide"), ("long", "Long (tidy)")):
            action = formats.addAction(label)
            action.setCheckable(True)
            action.setData(key)
            self.layout_actions.addAction(action)
        self.layout_actions.triggered.connect(lambda action: self.set_session_csv_layout(action.data()))
        self.set_session_csv_layout(self.session_csv_layout)
        menu.addSeparator()
        self.workspace_action = menu.addAction("Open study workspace…", self.open_study_workspace)
        edit_menu = self.menuBar().addMenu("Edit")
        self.undo_action = edit_menu.addAction("Undo sample correction", lambda: self._history_edit(undo=True))
        self.undo_action.setShortcuts(QKeySequence.StandardKey.Undo)
        self.redo_action = edit_menu.addAction("Redo sample correction", lambda: self._history_edit(undo=False))
        self.redo_action.setShortcuts(QKeySequence.StandardKey.Redo)
        pages = QStackedWidget()
        self.setCentralWidget(pages)
        root = QWidget()
        pages.addWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 8)
        header = self.session_header = QHBoxLayout()
        self.title = QLabel("Physiogazing   /   Research Preview")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title.setStyleSheet("font-size: 19px; font-weight: 600")
        header.addWidget(self.title, 1)
        self.save_workspace_button = QPushButton("Save workspace")
        self.save_workspace_button.clicked.connect(self.workspaces.save_action.trigger)
        self.save_workspace_button.setToolTip("Save the current review (Ctrl+S). Use File → Save workspace as… for a copy.")
        header.addWidget(self.save_workspace_button)
        self.autosave_workspace = QCheckBox("Autosave")
        self.autosave_workspace.setToolTip(self.workspaces.autosave_action.toolTip())
        self.autosave_workspace.clicked.connect(self.workspaces.autosave_action.trigger)
        self.workspaces.autosave_action.toggled.connect(self.autosave_workspace.setChecked)
        header.addWidget(self.autosave_workspace)
        self.notes_button = QPushButton("Import notes")
        self.notes_button.clicked.connect(self.show_notes)
        self.notes_button.hide()
        header.addWidget(self.notes_button)
        layout.addLayout(header)

        self.open_actions = QWidget()
        open_buttons = QHBoxLayout(self.open_actions)
        open_buttons.setContentsMargins(0, 0, 0, 0)
        self.folder_button = QPushButton("Open session folder…")
        self.folder_button.clicked.connect(self.open_folder)
        open_buttons.addWidget(self.folder_button)
        files = QPushButton("Open files…")
        files.clicked.connect(self.open_files)
        open_buttons.addWidget(files)

        self.landing = QWidget()
        self.landing.setObjectName("startPage")
        self.landing.setStyleSheet("""
            QWidget#startPage { background: #101e28; border-radius: 8px; }
            QWidget#startPage QLabel { background: transparent; color: #b7cfd9; }
            QWidget#startPage QLabel#product { color: #f0fbff; font-size: 32px; font-weight: 600; }
            QWidget#startPage QLabel#section { color: #f0fbff; font-size: 17px; font-weight: 600; }
            QWidget#startPage QPushButton {
                background: #1c3442; color: #f2faff; border: 1px solid #406071;
                padding: 7px 15px; border-radius: 5px;
            }
            QWidget#startPage QPushButton:hover { background: #254658; }
            QWidget#startPage QPushButton:focus { border-color: #77ded3; }
            QWidget#startPage QPushButton#explore {
                background: #79dfcf; color: #06272b; border-color: #79dfcf; font-weight: 600;
            }
            QWidget#startPage QPushButton#explore:hover { background: #9af4e5; }
        """)
        landing = QVBoxLayout(self.landing)
        landing.addStretch()
        title = QLabel("Physiogazing")
        title.setObjectName("product")
        landing.addWidget(title, alignment=Qt.AlignmentFlag.AlignCenter)
        subtitle = QLabel("Bring recordings together, review signals and prepare data for analysis.")
        landing.addWidget(subtitle, alignment=Qt.AlignmentFlag.AlignCenter)
        landing.addSpacing(20)
        other = QLabel("Multimodal studies")
        other.setObjectName("section")
        landing.addWidget(other, alignment=Qt.AlignmentFlag.AlignCenter)
        landing.addWidget(QLabel("Open saved studies or import LabChart, Finapres, EDF and text files."),
                          alignment=Qt.AlignmentFlag.AlignCenter)
        self.workspace_button = QPushButton("Open study workspace…")
        self.workspace_button.setObjectName("explore")
        self.workspace_button.setToolTip("Review recordings, use AI guidance and export a dataset.")
        self.workspace_button.clicked.connect(self.workspace_action.trigger)
        landing.addWidget(self.workspace_button, alignment=Qt.AlignmentFlag.AlignCenter)
        landing.addSpacing(20)
        prompt = QLabel("Finapres NOVA")
        prompt.setObjectName("section")
        landing.addWidget(prompt, alignment=Qt.AlignmentFlag.AlignCenter)
        hint = QLabel("Choose the full folder or select files from one session.")
        landing.addWidget(hint, alignment=Qt.AlignmentFlag.AlignCenter)
        landing.addWidget(self.open_actions, alignment=Qt.AlignmentFlag.AlignCenter)
        resume = QHBoxLayout()
        open_workspace = QPushButton("Open workspace…")
        open_workspace.clicked.connect(self.workspaces.open_action.trigger)
        recent = QPushButton("Recent files")
        recent.setMenu(self.workspaces.recent.menu)
        resume.addStretch()
        resume.addWidget(open_workspace)
        resume.addWidget(recent)
        resume.addStretch()
        landing.addLayout(resume)
        landing.addSpacing(20)
        catalogs = QLabel("Recording catalogs")
        catalogs.setObjectName("section")
        landing.addWidget(catalogs, alignment=Qt.AlignmentFlag.AlignCenter)
        self.browser = FinapresBrowser(self, pages, root, menu, header, landing)
        landing.addSpacing(20)
        practice = QLabel("Practice with generated signals")
        practice.setObjectName("section")
        landing.addWidget(practice, alignment=Qt.AlignmentFlag.AlignCenter)
        actions = QHBoxLayout()
        actions.addStretch()
        self.demo_study_button = QPushButton("Explore synthetic study")
        self.demo_study_button.setToolTip(
            "Open a fresh study with signal review, segments, AI tools and exports. "
            "Each example is saved under ~/.physiogazing/examples."
        )
        self.demo_study_button.clicked.connect(self._example_study)
        actions.addWidget(self.demo_study_button)
        self.demo_review_button = QPushButton("Try single-session review")
        self.demo_review_button.setToolTip("Open the same synthetic signals in the single-session reviewer.")
        self.demo_review_button.clicked.connect(self._example_recording)
        actions.addWidget(self.demo_review_button)
        actions.addStretch()
        landing.addLayout(actions)
        landing.addStretch()
        notice = QLabel(f"{APP_RELEASE_STAGE} {APP_VERSION} · Verify results independently before research use.")
        landing.addWidget(notice, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.landing, 1)
        splitter = self.workspace = QSplitter()
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        sidebar_pane = QWidget()
        sidebar_pane_layout = QVBoxLayout(sidebar_pane)
        sidebar_pane_layout.setContentsMargins(0, 0, 8, 0)
        sidebar = QWidget()
        left = QVBoxLayout(sidebar)
        left.setContentsMargins(0, 4, 0, 0)
        signals_label = QLabel("Signals to process and export")
        signals_label.setWordWrap(True)
        left.addWidget(signals_label)
        self.signals = QListWidget()
        self.signals.currentRowChanged.connect(self._signal_changed)
        self.signals.itemChanged.connect(self._checks_changed)
        left.addWidget(self.signals, 1)
        selectors = QHBoxLayout()
        for label, check in (("Select all", True), ("Clear", False)):
            button = QPushButton(label)
            if not check:
                button.setToolTip("Clear the signal selection")
            button.clicked.connect(partial(self.check_all, check))
            selectors.addWidget(button)
        left.addLayout(selectors)
        settings = QFormLayout()
        settings.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        tips = {
            "window_sec": "Width of the centered time window for the local median and median absolute deviation (MAD).",
            "threshold": (
                f"The multiplier applies to scaled MAD ({MAD_CONSISTENCY_CONSTANT:g} × local MAD). "
                "A separate minimum deviation applies when the local MAD is zero."
            ),
            "max_gap_sec": "Maximum time between the two intact neighbors of a linear fill. Zero disables filling.",
            "max_gap_beats": "Maximum consecutive samples to fill. Zero disables filling. Missing source values stay missing.",
        }
        self.fields = {}
        for key, label, default in (
            ("window_sec", "MAD window (s)", 100.0), ("threshold", "MAD multiplier", 3.0),
            ("max_gap_sec", "Fill limit (s)", 2.0), ("max_gap_beats", "Fill limit (samples)", 3),
        ):
            spin = QSpinBox() if isinstance(default, int) else QDoubleSpinBox()
            spin.setRange(0 if key.startswith("max_gap") else 0.01, 100000)
            spin.setValue(default)
            spin.setToolTip(tips[key])
            spin.valueChanged.connect(self._settings_changed)
            self.fields[key] = spin
            settings.addRow(label, spin)
            settings.labelForField(spin).setToolTip(tips[key])
        left.addLayout(settings)
        self.process_button = QPushButton("Apply MAD and fill")
        self.process_button.clicked.connect(self.process_selected)
        policy = QLabel("Means include fills. Device QC is off here. Use the study workspace to apply it.")
        policy.setWordWrap(True)
        left.addWidget(policy)
        left.addWidget(self.presets.details)
        sidebar_scroll = QScrollArea()
        sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        sidebar_scroll.setWidgetResizable(True)
        sidebar_scroll.setWidget(sidebar)
        sidebar_scroll.setMinimumWidth(184)
        sidebar_pane_layout.addWidget(sidebar_scroll, 1)
        sidebar_pane_layout.addWidget(self.process_button)
        splitter.addWidget(sidebar_pane)

        review = QWidget()
        column = QVBoxLayout(review)
        column.setContentsMargins(2, 4, 2, 0)
        scope_row = QHBoxLayout()
        self.scope_label = QLabel("Whole session")
        self.scope_label.setWordWrap(True)
        scope_row.addWidget(self.scope_label, 1)
        self.trace_selection = QLabel()
        self.trace_selection.setWordWrap(True)
        scope_row.addWidget(self.trace_selection)
        self.reset_scope = QPushButton("Show whole session")
        self.reset_scope.clicked.connect(lambda: self._set_scope(None, focus=True))
        self.reset_scope.hide()
        scope_row.addWidget(self.reset_scope)
        column.addLayout(scope_row)
        self.review_summary = QLabel()
        self.review_summary.setWordWrap(True)
        column.addWidget(self.review_summary)
        time_axis = RecordingTimeAxis(orientation="bottom")
        time_axis.hms = False
        self.plot = pg.PlotWidget(axisItems={"bottom": time_axis})
        self.plot.setLabel("bottom", "Time (s)")
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.addLegend(offset=(8, 8), colCount=3, brush=pg.mkBrush(10, 13, 22, 200))
        self.original = self.plot.plot(pen=pg.mkPen("#909aaa"), name="Original")
        self.cleaned = self.plot.plot(pen=pg.mkPen("#51bdd0", width=2), name="Processed")
        self.flags = self.plot.plot(pen=None, symbol="d", symbolSize=6,
                                    symbolBrush="#f3a746", symbolPen=None, name="MAD flag")
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#cccccc", style=Qt.PenStyle.DotLine))
        self.plot.addItem(self.cursor, ignoreBounds=True)
        self.cursor.hide()
        self.plot.scene().sigMouseClicked.connect(self._plot_clicked)
        self.trace_tools = FinapresTraceTools(self.plot)
        self.trace_tools.register_layer("Original", self.original)
        self.trace_tools.register_layer("Processed", self.cleaned)
        self.trace_tools.register_layer("MAD flags", self.flags)
        self.mad_overlay = DetectionEnvelopeOverlay(
            self.plot, label="MAD envelope", ignore_bounds=False,
            pen=pg.mkPen((164, 174, 255, 205), width=1), brush=pg.mkBrush(127, 144, 255, 52),
        )
        # Keep the limits available to auto-range and the legend, but paint only the fill.
        for limit in (self.mad_overlay.upper, self.mad_overlay.lower):
            limit.setOpacity(0)
        self.mad_layer = self.trace_tools.register_layer("MAD envelope", *self.mad_overlay.items)
        self.mad_layer.setToolTip("Show the applied MAD limits around the local median. Click the legend line to toggle.")
        self.trace_tools.layer_changed.connect(self._graph_layer_changed)
        column.addWidget(self.trace_tools)
        self.review_tools = FinapresPlotReviewTools(self.plot, layer_enabled=self.trace_tools.layer_enabled)
        self.review_tools.corrections_requested.connect(self._correct_indices)
        self.review_tools.sample_requested.connect(self._select_native_sample)
        self.review_tools.message.connect(self.statusBar().showMessage)
        self.review_tools.selection_changed.connect(self.trace_tools.set_review_selection)
        column.addWidget(self.review_tools)
        self.poincare = FinapresPoincarePanel()
        plots = QSplitter(Qt.Orientation.Vertical)
        plots.setChildrenCollapsible(False)
        trace_area = QWidget()
        trace_layout = QVBoxLayout(trace_area)
        trace_layout.setContentsMargins(0, 0, 0, 0)
        trace_layout.addWidget(self.plot, 1)
        self.coverage = SegmentCoveragePanel()
        self.coverage.hide()
        self.coverage.segment_clicked.connect(self._select_coverage_segment)
        trace_layout.addWidget(self.coverage)
        box = self.plot.getViewBox()
        box.sigXRangeChanged.connect(self._align_segment_coverage)
        box.sigResized.connect(self._align_segment_coverage)
        plots.addWidget(trace_area)
        plots.addWidget(self.poincare)
        plots.setSizes([275, 240])
        column.addWidget(plots, 1)
        sample_row = QHBoxLayout()
        sample_row.addWidget(QLabel("Sample"))
        self.sample = QSpinBox()
        self.sample.setToolTip("Matches sample_number in samples.csv. The sample_index column starts at zero.")
        self.sample.setMinimum(1)
        self.sample.setMaximumWidth(80)
        self.sample.setKeyboardTracking(False)
        self.sample.valueChanged.connect(self._sample_number_changed)
        sample_row.addWidget(self.sample)
        self.next_flag = QPushButton("Next MAD flag")
        self.next_flag.clicked.connect(self._next_flag)
        sample_row.addWidget(self.next_flag)
        sample_row.addStretch()
        self.action = QComboBox()
        for label, key in (("Exclude sample", "exclude"), ("Mark ectopic", "ectopic"), ("Fill sample", "fill"),
                           ("Use original value", "restore"), ("Set value…", "replace"),
                           ("Use automatic decision", "auto")):
            self.action.addItem(label, key)
        sample_row.addWidget(self.action)
        self.correct = QPushButton("Apply edit")
        self.correct.clicked.connect(self.correct_sample)
        sample_row.addWidget(self.correct)
        column.addLayout(sample_row)
        self.sample_text = QLabel("Select a signal to inspect its samples.")
        self.sample_text.setWordWrap(True)
        column.addWidget(self.sample_text)
        splitter.addWidget(review)

        self.tabs = QTabWidget()
        self.blocks = FinapresBlocks()
        self.blocks.exclusion_signal_provider = self._current_id
        editor_scroll = QScrollArea()
        editor_scroll.setFrameShape(QFrame.Shape.NoFrame)
        editor_scroll.setWidgetResizable(True)
        editor_scroll.setWidget(self.blocks)
        self.tabs.addTab(editor_scroll, "Analysis Segments")
        self.means = QTableView()
        self.means.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.means.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.means.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.means_model = _MeansModel(self.means)
        self.means.setModel(self.means_model)
        self.means.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.means.verticalHeader().hide()
        self.means.horizontalHeader().setResizeContentsPrecision(32)
        self.means.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header = self.means.horizontalHeader()
        header.setStyleSheet("QHeaderView::section {padding: 3px 4px;}")
        priority = ("segment", "signal_id", "mean", "time_weighted_mean", "time_covered_sec",
                    "time_coverage_pct", "n_used", "n_used_assessed")
        for position, field in enumerate(priority):
            column_index = next(i for i, (_, key) in enumerate(self.means_model.columns) if key == field)
            header.moveSection(header.visualIndex(column_index), position)
        self.means.activated.connect(self._focus_mean_row)
        means_page = QWidget()
        means_layout = QVBoxLayout(means_page)
        means_layout.setContentsMargins(0, 0, 0, 0)
        means_layout.addWidget(self.means, 1)
        self.mean_details = QLabel()
        self.mean_details.setTextFormat(Qt.TextFormat.PlainText)
        self.mean_details.setWordWrap(True)
        self.mean_details.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        means_layout.addWidget(self.mean_details)
        self.means.selectionModel().currentRowChanged.connect(self._show_mean_details)
        self.tabs.addTab(means_page, "Means")
        self.tabs.setTabToolTip(1, "Compare beat or sample means with time-weighted means for each block and bin.")
        self.notes_page = QWidget()
        notes_layout = QVBoxLayout(self.notes_page)
        notes_layout.setContentsMargins(6, 8, 6, 6)
        notes_label = QLabel("Session notes")
        notes_layout.addWidget(notes_label)
        self.session_notes = QPlainTextEdit()
        notes_label.setBuddy(self.session_notes)
        self.session_notes.setTabChangesFocus(True)
        self.session_notes.setPlaceholderText("Add observations or reminders for this recording…")
        notes_layout.addWidget(self.session_notes, 1)
        notes_hint = QLabel("Saved with the workspace. Notes stay out of Finapres results.")
        notes_hint.setWordWrap(True)
        notes_layout.addWidget(notes_hint)
        notes_tab = self.tabs.addTab(self.notes_page, "Notes")
        self.tabs.setTabToolTip(notes_tab, "Notes for this recording, shared across all signals and segments.")
        splitter.addWidget(self.tabs)
        review.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        # Protect the correction controls using their current font and style metrics.
        review.setMinimumWidth(sample_row.minimumSize().width() + column.contentsMargins().left())
        self.tabs.setMinimumWidth(235)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([238, 650, 380])
        self.view_menu = self.menuBar().addMenu("View")
        for label, panel, visible in (
            ("Signals and MAD settings", sidebar_pane, True),
            ("Segments, Means and Notes", self.tabs, True),
            ("Poincaré plot", self.poincare, True),
            ("Segment Coverage", self.coverage, False),
        ):
            action = self.view_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(visible)
            action.toggled.connect(panel.setVisible)
            if panel is self.tabs:
                self._view_analysis_segments = action
            elif panel is self.coverage:
                action.toggled.connect(self._toggle_segment_coverage)
        help_menu = self.menuBar().addMenu("Help")
        self.guide_action = help_menu.addAction("Finapres session guide", self._open_guide)
        self.guide_action.setShortcut(QKeySequence.StandardKey.HelpContents)
        footer = QHBoxLayout()
        self.readiness = QLabel()
        self.readiness.setTextFormat(Qt.TextFormat.PlainText)
        self.readiness.setWordWrap(True)
        footer.addWidget(self.readiness, 1)
        self.participant_label = QLabel("Participant ID")
        self.participant = QLineEdit()
        self.participant.setMaximumWidth(130)
        self.participant.setPlaceholderText("Optional")
        self.participant_label.setBuddy(self.participant)
        footer.addWidget(self.participant_label)
        footer.addWidget(self.participant)
        self.project_button = QPushButton("Choose project…")
        self.project_button.clicked.connect(self.choose_project)
        footer.addWidget(self.project_button)
        self.export_button = QPushButton("Export session…")
        self.export_button.clicked.connect(self.choose_export)
        footer.addWidget(self.export_button)
        layout.addLayout(footer)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._preview)
        self.tabs.currentChanged.connect(self._preview)
        self.blocks.changed.connect(self._blocks_changed)
        self.blocks.draft_changed.connect(self._refresh_export_actions)
        self.blocks.segment_focus_requested.connect(self._focus_block)
        self.blocks.segment_mark_requested.connect(lambda: self._arm_mark("new"))
        self.blocks.segment_mark_update_requested.connect(lambda index: self._arm_mark("update", index))
        self.blocks.exclusion_mark_requested.connect(lambda: self._arm_mark("exclusion"))
        self.trace_tools.range_marked.connect(self._range_marked)
        self.trace_tools.mark_cancelled.connect(self._cancelled_mark)
        self.trace_tools.mark_requested.connect(self._arm_mark)
        self.trace_tools.sample_requested.connect(self._select_native_sample)
        self.review_tools.selection_changed.connect(self._refresh_export_actions)
        self.save_session_csvs.toggled.connect(self._refresh_export_actions)
        self.signals.currentRowChanged.connect(self._update_trace_selection)
        self.trace_tools.sample_missed.connect(self._sample_missed)
        self.poincare.native_sample_selected.connect(self._poincare_sample)
        self.poincare.corrections_requested.connect(self._correct_indices)
        self.poincare.segments_only.toggled.connect(self._refresh_poincare)

    def show_session_notes(self):
        self._view_analysis_segments.setChecked(True)
        self.tabs.setCurrentWidget(self.notes_page)
        if self._job:
            # The worker's success callback runs while the editor is disabled.
            self._focus_notes_after_load = True
        else:
            self.session_notes.setFocus()

    def _open_guide(self):
        try:
            url = QUrl.fromLocalFile(str(resolve_help_resource("USER_GUIDE.html")))
        except FileNotFoundError:
            self._failed("The user guide is missing. Restore the bundled Help files or reinstall Physiogazing.")
            return
        url.setFragment("first-5-min")
        if not QDesktopServices.openUrl(url):
            self._failed(f"Open this guide in your browser.\n{url.toLocalFile()}")

    def checked_ids(self):
        return [self.signals.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.signals.count())
                if self.signals.item(i).checkState() == Qt.CheckState.Checked]

    def _current_id(self):
        item = self.signals.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _settings(self):
        return {key: field.value() for key, field in self.fields.items()}

    def _processed(self, key):
        if not self.session or not key:
            return False
        settings = self.session.signals[key].metadata.get("finapres_processing", {})
        return all(settings.get(k) == v for k, v in self._settings().items())

    def _update_trace_selection(self, *_):
        item = self.signals.currentItem()
        checked = item and item.checkState() == Qt.CheckState.Checked
        self.trace_selection.setText("Checked for export" if checked else "Unchecked · omitted from export")

    def _history_label(self, action, stack, verb):
        action.setEnabled(bool(stack))
        if not stack:
            action.setText(f"{verb} sample correction")
            return
        key, patch = stack[-1]
        scope = f"sample {next(iter(patch)) + 1}" if len(patch) == 1 else f"{len(patch)} samples"
        action.setText(f"{verb} {key.replace('&', '&&')} · {scope}")

    def _signal_exclusions(self, key):
        return signal_exclusion_regions(self.blocks.exclusion_regions(), key)

    def _signal_coverage(self, key):
        if key not in self._sample_use:
            if self._window_bounds is None:
                try:
                    windows = self.blocks.windows()
                except ValueError:
                    windows = ()
                self._window_bounds = np.array([(w.start_sec, w.stop_sec) for w in windows]).reshape(-1, 2)
            signal = self.session.signals[key]
            regions = self._signal_exclusions(key)
            excluded = user_exclusion_mask(signal.x_time_sec, regions)
            eligible, used, empty = finapres_sample_use(signal, self._window_bounds, excluded, regions)
            # A long channel can have good coverage overall while an individual
            # block after an acquisition pause has no assessed observations.
            assessed = self._assessment(key)
            starts, stops = signal.x_time_sec.searchsorted(self._window_bounds).T
            prefix = np.r_[0, (assessed & used).cumsum()]
            unassessed = ~empty & (prefix[starts] == prefix[stops])
            partial = bool((used & ~assessed).any())
            alerts = []
            if signal.metadata.get("finapres_processing"):
                device, inverted, shifts, *_ = finapres_review_context(self.session.signals, signal, eligible)
                for mask, label in ((device, "Device flags"), (inverted, "Systolic ≤ diastolic"),
                                    (shifts, "Sustained pressure shift")):
                    if (mask & used).any():
                        alerts.append(label)
                if np.any(finapres_filled_mask(signal) & ~eligible & ~excluded):
                    alerts.append("Fill support excluded")
            self._sample_use[key] = eligible, used, empty, unassessed, partial, alerts
        return self._sample_use[key]

    def _layout_problem(self, project=False):
        wide_session = self.session_csv_layout != "long" and (not project or self.save_session_csvs.isChecked())
        wide_project = project and self.project_layout != "long"
        return self._wide_error if wide_session or wide_project else ""

    def _refresh_export_actions(self, *_):
        self._refresh_edit_action()
        pending = ""
        if self.review_tools.has_pending_selection():
            pending = "Apply or clear the trace selection before exporting."
        elif self.blocks.has_open_form():
            pending = "Save or cancel the open segment or exclusion form before exporting."
        blocker = pending or self._analysis_error
        layout_error = self._layout_problem(self.project_path is not None) if not blocker else ""
        active_error = blocker or layout_error
        session_error = blocker or self._layout_problem()
        self.export_button.setEnabled(not active_error)
        self.session_only_action.setEnabled(not session_error)
        if self.project_path is None:
            target = ("Save both means, time coverage, samples and manifest in a new folder. "
                      "Save a workspace to reopen your edits.")
        elif self.save_session_csvs.isChecked():
            target = "Update both project means and time coverage, and save a separate session export with samples."
        else:
            target = "Update both means and time coverage. Individual samples and corrections will not be archived."
        self.export_button.setToolTip(active_error or target)
        self.session_only_action.setStatusTip(session_error)
        # The regular summary already includes analysis errors and signal counts.
        self.readiness.setText(pending or layout_error or self._readiness_text)

    def _update_controls(self, *, refresh_preview=True):
        selected = self.checked_ids()
        self._update_trace_selection()
        self.workspace.setVisible(self.session is not None)
        self.save_workspace_button.setVisible(self.session is not None)
        self.autosave_workspace.setVisible(self.session is not None)
        self.landing.setVisible(self.session is None)
        self.readiness.setVisible(self.session is not None)
        self.export_button.setVisible(self.session is not None)
        self.project_button.setVisible(self.session is not None)
        self.participant.setVisible(self.session is not None and self.project_path is not None)
        self.participant_label.setVisible(self.session is not None and self.project_path is not None)
        self.disconnect_project_action.setEnabled(self.project_path is not None)
        self.process_button.setEnabled(bool(selected))
        self._history_label(self.undo_action, self._undo, "Undo")
        self._history_label(self.redo_action, self._redo, "Redo")
        error = self.presets.update_notice()
        self._wide_error = ""
        if not self.session:
            error = "Open a recording to begin."
        elif not selected:
            error = "Check at least one signal."
        elif not all(self._processed(k) for k in selected):
            error = "Apply MAD and fill to the checked signals before exporting."
        elif not error:
            try:
                windows = self.blocks.windows()
            except ValueError as exc:
                error = str(exc)
            else:
                try:
                    validate_wide_block_labels((row["name"], i) for i, row in enumerate(self.blocks.get_segments()))
                except ValueError as exc:
                    self._wide_error = str(exc)
        self._analysis_error = error
        destination = self.project_path.name if self.project_path else "session CSVs"
        details = [f"{len(selected)} selected"]
        missing = set()
        if self.presets.preset and self.session:
            expected = self.presets.preset["signals"]
            missing = self._missing_signals(selected)
            details.append(f"{len(expected) - len(missing)}/{len(expected)} preset signals")
        if not error:
            notices = []
            review = []
            empty_count = unassessed_count = unavailable_fills = 0
            for key in selected:
                _, _, empty_windows, unassessed, partial, alerts = self._signal_coverage(key)
                if alerts:
                    review.extend(alerts)
                    notices.append(f"{key} · {', '.join(alerts)}")
                empty_count += int(empty_windows.sum())
                if empty_windows.any():
                    notices.append(f"First empty window for {key} · {windows[int(empty_windows.argmax())].name}")
                unassessed_count += int(unassessed.sum())
                if unassessed.any():
                    notices.append(f"No used samples assessed for {key} · {windows[int(unassessed.argmax())].name}")
                elif partial:
                    notices.append(f"Some used samples had no MAD assessment for {key}. Check MAD used in Means.")
                signal = self.session.signals[key]
                failed = [i for i, decision in self.edits.get(key, {}).items()
                          if decision == "fill" and not signal.interpolation_eligible_mask[i]]
                if failed:
                    unavailable_fills += len(failed)
                    notices.append(f"Manual fill unavailable for {key} · sample {min(failed) + 1}")
            if empty_count:
                details.append(f"{empty_count} blank mean{'s' if empty_count != 1 else ''} · no usable samples in window")
            if unassessed_count:
                details.append(f"No MAD assessment of used samples in {unassessed_count} "
                               f"mean{'s' if unassessed_count != 1 else ''}")
            if unavailable_fills:
                details.append(f"{unavailable_fills} manual fill{'s' if unavailable_fills != 1 else ''} unavailable")
            if review:
                details.append("Review in Means · " + ", ".join(dict.fromkeys(review)))
            elif not missing and not (empty_count or unassessed_count or unavailable_fills):
                details.append("Ready to export")
                if notices:
                    details.append("Partial MAD coverage")
            self.readiness.setToolTip("\n".join(notices))
        else:
            self.readiness.setToolTip("")
        details.append(error or destination)
        self._readiness_text = " · ".join(details)
        self._refresh_export_actions()
        if not refresh_preview:
            return
        self._cancel_preview()
        if self.tabs.currentIndex() == 1:
            self.means_model.set_rows([])
            self.mean_details.setText(self._analysis_error or "Calculating means…")
            self._preview_timer.start(150)

    def _assessment(self, key):
        if key not in self._assessed:
            self._assessed[key] = finapres_mad_assessed_mask(self.session.signals[key])
        return self._assessed[key]

    def _missing_signals(self, selected):
        expected = (self.presets.preset or {}).get("signals", {})
        return {key for key, unit in expected.items() if key not in selected
                or finapres_signal_unit(self.session.signals[key]) != unit}

    def _preset_scope(self):
        preset = self.presets.preset
        if not preset:
            return {}
        return {
            "signals": list(preset["signals"]),
            "blocks": [b["name"] for b in preset["blocks"]],
            "bins": {b["name"]: b["bins"] for b in preset["blocks"] if b["bins"]},
        }

    def _confirm_project_scope(self, keys, windows):
        from nova_desktop.finapres_safety import (
            confirm_project_scope,
            missing_preset_windows,
        )
        from nova_services.segments import generated_bin_identity

        protocol = self._preset_scope()
        return confirm_project_scope(
            self, [key for key in keys if self._signal_coverage(key)[3].any()],
            empty=[key for key in keys if self._signal_coverage(key)[2].any()],
            missing_signals=self._missing_signals(keys),
            missing_blocks=missing_preset_windows(
                protocol, {canonical_block_label(row["name"]) for row in self.blocks.get_segments()},
                {(canonical_block_label(identity[0]), identity[1]) for w in windows
                 if (identity := generated_bin_identity(w))},
            ),
        )

    def _checks_changed(self):
        # Sorting existing items preserves the active channel and its plot.
        with QSignalBlocker(self.signals):
            self.signals.sortItems()
        self._selection_changed()

    def _selection_changed(self):
        self.workspaces.changed()
        self._update_controls()
        if self.session and self._current_id() in self.session.signals:
            self._refresh_review_counts()

    def _settings_changed(self):
        self._selection_changed()
        self._draw()

    def _blocks_changed(self):
        self._window_bounds = None
        self._sample_use.clear()
        self.means_model.set_rows([])
        if self._mark is not None:
            self.trace_tools.cancel_mark()
        windows = self._refresh_segment_bands()
        self.trace_tools.set_exclusion_regions(self._signal_exclusions(self._current_id()))
        if self._focus_window is not None:
            current = next((w for w in windows if w.id == self._focus_window.id), None)
            if current != self._focus_window:
                self._set_scope(current, focus=True)
                self._selection_changed()
                return
        if self.session and self._current_id() in self.session.signals:
            self._sync_sample_bounds()
            self._update_review_details()
        self._selection_changed()

    def _refresh_segment_bands(self):
        try:
            windows = self.blocks.windows()
        except ValueError:
            windows = ()
        self.trace_tools.set_analysis_windows(windows)
        if not self.coverage.isHidden():
            self._set_segment_coverage(windows)
        return windows

    def _toggle_segment_coverage(self, visible):
        if visible:
            self._refresh_segment_bands()
            self._align_segment_coverage()

    def _set_segment_coverage(self, windows):
        self.coverage.set_segments([
            {"start_sec": window.start_sec, "stop_sec": window.stop_sec, "label": window.name}
            for window in windows
        ], max((window.stop_sec for window in windows), default=1.0))

    def _align_segment_coverage(self, *_):
        if not self.coverage.isVisible():
            return
        box = self.plot.getViewBox()
        self.coverage.set_view_window(*box.viewRange()[0])
        bounds = box.sceneBoundingRect()
        chart = self.coverage.chart_widget()
        left = chart.mapFromGlobal(self.plot.mapToGlobal(self.plot.mapFromScene(bounds.topLeft()))).x()
        right = chart.mapFromGlobal(self.plot.mapToGlobal(self.plot.mapFromScene(bounds.topRight()))).x()
        self.coverage.set_data_area(left, right)

    def _select_coverage_segment(self, index):
        if self._mark is not None or index < 0:
            return
        try:
            window = self.blocks.windows()[index]
        except (IndexError, ValueError):
            return
        self._set_scope(window, focus=True)

    def _set_scope(self, window, *, focus):
        self._focus_window = window
        self.workspaces.view_changed()
        self.review_tools.clear_selection()
        self.scope_label.setText(
            f"{window.name} · [{window.start_sec:g}, {window.stop_sec:g}) s" if window else "Whole session"
        )
        self.reset_scope.setVisible(window is not None)
        self.trace_tools.set_segment(window, focus=focus)
        if window is None and focus:
            self.plot.enableAutoRange()
        if self._current_id() and self.session:
            self._sync_sample_bounds()
            self._update_review_details()

    def _focus_block(self, index):
        try:
            block = self.blocks.get_segments()[index]
            windows = self.blocks.windows()
        except (IndexError, ValueError) as exc:
            self.statusBar().showMessage(str(exc))
            return
        for window in windows:
            if (window.name, window.start_sec, window.stop_sec) == (
                block["name"], block["start_sec"], block["stop_sec"]
            ):
                self._set_scope(window, focus=True)
                return

    def _focus_mean_row(self, index):
        if not index.isValid() or index.row() >= len(self.means_model.rows):
            return
        row = self.means_model.rows[index.row()]
        window = next((w for w in self.blocks.windows() if w.id == row["segment_id"]), None)
        if window is not None:
            matches = self.signals.findItems(row["signal_id"], Qt.MatchFlag.MatchExactly)
            if matches:
                self.signals.setCurrentItem(matches[0])
                self._set_scope(window, focus=True)

    def _arm_mark(self, mode, index=None):
        if self.session is None:
            return
        if self.blocks.has_open_form():
            self.statusBar().showMessage("Save or cancel the open segment form before marking another interval.")
            return
        if not self.trace_tools.arm_mark(mode):
            return
        self._mark = (mode, index)
        self.review_tools.set_segment_marking(True)
        label = "an analysis exclusion" if mode == "exclusion" else "the segment"
        self.statusBar().showMessage(f"Drag on the time plot to mark {label}. Press Esc or right-click to cancel.")

    def _cancelled_mark(self):
        self._mark = None
        self.review_tools.set_segment_marking(False)
        self.statusBar().showMessage("Range selection cancelled.")

    def _range_marked(self, start, stop):
        target, self._mark = self._mark, None
        self.review_tools.set_segment_marking(False)
        if target is None:
            return
        mode, index = target
        self._view_analysis_segments.setChecked(True)
        self.tabs.setCurrentIndex(0)
        if mode == "new":
            self.blocks.begin_segment_from_mark(start, stop)
        elif mode == "exclusion":
            self.blocks.begin_exclusion_from_mark(start, stop)
        else:
            self.blocks.apply_segment_mark_update(index, start, stop)
        self.statusBar().showMessage("Review the marked times in Analysis Segments and save the interval.")

    def check_all(self, checked):
        with QSignalBlocker(self.signals):
            for i in range(self.signals.count()):
                self.signals.item(i).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._checks_changed()

    def _can_leave(self):
        if self._job or self._opening_workspace:
            self.statusBar().showMessage("Wait for the current operation to finish.")
            return False
        if self.session is None:
            return True
        if not self.workspaces.flush() or self.browser.block_draft():
            return False
        buttons = QMessageBox.StandardButton
        if self.review_tools.has_pending_selection():
            message = ("The trace selection has not been applied. Cancel to apply or clear it. "
                       "Discard this selection and any unsaved changes?")
        elif self.blocks.has_open_form():
            message = "A segment or exclusion form is open. Discard this draft and any unsaved changes?"
        else:
            participant_changed = (self.workspaces.path is None and self.project_path is not None
                                   and self.participant.text().strip() != self._shown_participant)
            if not self.dirty and not participant_changed:
                return True
            message = "The participant ID has changed. " if participant_changed else ""
            answer = QMessageBox.question(
                self, "Unsaved workspace", message + "Save changes to this workspace before leaving?",
                buttons.Save | buttons.Discard | buttons.Cancel, buttons.Cancel,
            )
            return answer == buttons.Discard or (answer == buttons.Save and self.workspaces.save())
        return QMessageBox.question(
            self, "Unsaved session changes", message,
            buttons.Discard | buttons.Cancel, buttons.Cancel,
        ) == buttons.Discard

    def open_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Open one Finapres NOVA session folder")
        if path:
            self.load_paths(path)

    def open_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select files from one Finapres session", "", "NOVA files (*.csv *.txt *.tsv)",
        )
        if paths:
            self.load_paths(paths)

    def load_paths(self, paths):
        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        if len(paths) == 1 and Path(paths[0]).suffix.lower() == SUFFIX:
            return self.workspaces.open(paths[0])
        if self._can_leave():
            project = self.project_path

            def load():
                session = load_finapres_session(paths)
                return session, *_read_project_participant(project, session)

            self._run("Loading Finapres files…", load,
                      lambda result: self._loaded(*result, sources=[str(p) for p in paths]))
            return self._job
        return None

    def _run(self, message, operation, success):
        if self._job:
            return
        self.statusBar().showMessage(message)
        self.centralWidget().setEnabled(False)
        self.menuBar().setEnabled(False)
        self._success = success
        self._job = FunctionWorker(operation, self)
        self._job.result.connect(self._received)
        self._job.error.connect(self._failed)
        self._job.finished.connect(self._finished)
        self._job.start()

    def _received(self, value):
        try:
            self._success(value)
        except (ValueError, OSError) as exc:
            self._failed(exc)

    def _failed(self, error):
        self.statusBar().showMessage(str(error))
        QMessageBox.warning(self, "Finapres session", str(error))

    def _finished(self):
        self._job.deleteLater()
        self._job = self._success = None
        self.centralWidget().setEnabled(True)
        self.menuBar().setEnabled(True)
        # Loading and processing refresh their data in the success callback.
        # Exporting or cancelling should leave the current Means table intact.
        self._update_controls(refresh_preview=False)
        if self._focus_notes_after_load:
            self._focus_notes_after_load = False
            self.session_notes.setFocus()
        if self._study_to_open is not None:
            path, self._study_to_open = self._study_to_open, None
            self._launch_workspace(path)

    def _loaded(self, session, project_participant=None, project_error="", *, sources=None, workspace=None, path=None,
                catalog_entry=None, catalog=()):
        keys = [k for k, s in session.signals.items() if is_finapres_measurement(s) and len(s.x_time_sec)]
        if not keys:
            raise ValueError("This recording contains no measurable Finapres channels.")
        if self.session is None:
            self.session_header.addWidget(self.open_actions)
        self.raw_session = session
        self._assessed.clear()
        self._window_bounds = None
        self._sample_use.clear()
        self.session = replace(session, signals=dict(session.signals))
        self.session._nova_source_hashes = source_hashes_from_session(session)
        self.edits = {}
        self.unexported_edits.clear()
        self._undo.clear()
        self._redo.clear()
        # Replacing the document also clears the previous recording's text undo history.
        with QSignalBlocker(self.session_notes):
            self.session_notes.setPlainText(workspace.session_notes if workspace else "")
        self.review_tools.reset_to_inspect()
        self.action.setCurrentIndex(self.action.findData("exclude"))
        self.trace_tools.cancel_mark()
        self._mark = None
        self._focus_window = None
        self.scope_label.setText("Whole session")
        with QSignalBlocker(self.poincare.segments_only):
            self.poincare.segments_only.setChecked(False)
        self.reset_scope.hide()
        self.trace_tools.set_session(session)
        self.title.setText(session.session_key)
        self.title.setToolTip(session.session_key)
        self._show_participant(project_participant)
        self.folder_button.setText("Open next folder…")
        self.workspace_action.setText("Continue in study workspace…")
        preferred = [k for k in keys if session.signals[k].name in
                     ("reSYS(mmHg)", "reDIA(mmHg)", "IBI(ms)", "HR AP(bpm)")]
        checked = set(preferred or [min(keys)])
        with QSignalBlocker(self.signals):
            self.signals.clear()
            for index, key in enumerate(keys):
                item = _SignalItem(key, index)
                item.setCheckState(Qt.CheckState.Checked if key in checked else Qt.CheckState.Unchecked)
                self.signals.addItem(item)
            self.signals.sortItems()
            self.signals.setCurrentRow(0)
        # Half-open bounds must include a final sample on an exact millisecond.
        last = max(float(session.signals[k].x_time_sec[-1]) for k in keys)
        stop_ms = math.floor(Decimal(str(last)) * 1000) + 1
        with QSignalBlocker(self.blocks):
            self.blocks.set_session(session, max(1., stop_ms / 1000))
        self._refresh_segment_bands()
        self.means_model.set_rows([])
        self.tabs.setCurrentIndex(0)
        self._signal_changed()
        # Start each recording with the bounds on. A saved workspace can
        # override this below, without hiding them in the next recording.
        self.mad_layer.setChecked(True)
        self.dirty = False
        diagnostics = get_ingest_diagnostics(session.metadata)
        files = session.metadata.get("source_files", {})
        skipped = session.metadata.get("skipped_files", [])
        markers = len(session.markers_df) if session.markers_df is not None else 0
        important = skipped or diagnostics.get("errors") or _priority_import_notes(diagnostics)
        self.notes_button.show()
        self.notes_button.setText("Review import notes" if important else "Import notes")
        overview = f"{len(files)} files · {len(keys)} measurement channels · {markers} markers"
        if skipped:
            overview += f" · {len(skipped)} skipped files"
        if not session.segment_regions:
            overview += " · Whole recording"
        self.notes_button.setToolTip(overview)
        if self._settings() != self._initial_settings and not self.presets.preset:
            overview += " · Previous MAD and fill settings retained"
        self.statusBar().showMessage(project_error or overview)
        if workspace is None:
            self._update_controls()
            self.presets.apply_current(new_session=True)
        else:
            apply_workspace(self, workspace)
            self._update_controls()
        self.browser.loaded(catalog_entry, catalog)
        self.workspaces.loaded(sources=sources, path=path, workspace=workspace)

    def show_notes(self):
        notes = get_ingest_diagnostics(self.session.metadata)
        errors, warnings = notes.get("errors", []), notes.get("warnings", [])
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Import notes")
        dialog.setIcon(QMessageBox.Icon.Warning if errors else QMessageBox.Icon.Information)
        dialog.setText(f"{len(errors)} error(s) and {len(warnings)} warning(s) while loading {self.session.session_key}.")
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        files = self.session.metadata.get("source_files", {})
        skipped = self.session.metadata.get("skipped_files", [])
        lines = ["Imported files", *sorted(files.values())]
        if skipped:
            lines.extend(["", "Skipped files", *skipped[:5]])
            if len(skipped) > 5:
                lines.append(f"{len(skipped) - 5} more in Details")
        priority = _priority_import_notes(notes)
        if priority:
            lines.extend(["", "Check before processing", priority[0]])
        dialog.setInformativeText("\n".join(lines))
        details = [*errors, *priority, *(w for w in warnings if w not in priority)]
        if len(skipped) > 5:
            details.extend(["", "Skipped files", *skipped])
        dialog.setDetailedText("\n".join(details))
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.exec()
        dialog.deleteLater()

    def _process(self, keys, edits, corrected=None, on_applied=None, *, settings=None, message=None,
                 requested_fill=None):
        if settings is None:
            settings = self._settings()
        # Reuse the applied detector envelope for edits. Each pass still
        # starts from y_original and reconstructs all decisions from edits.
        sources = {k: self.session.signals[k] for k in keys}

        def calculate():
            return {k: process_finapres_signal(sources[k], edits=edits.get(k), **settings) for k in keys}

        def applied(signals):
            if requested_fill is not None and not signals[corrected].interpolation_eligible_mask[requested_fill]:
                self.statusBar().showMessage(
                    f"Cannot fill sample {requested_fill + 1}. Check both neighboring values and the fill limits. "
                    "Previous decision kept."
                )
                return
            self.session.signals.update(signals)
            # A correction on one pressure can change both signals' order checks.
            self._sample_use.clear()
            for key in signals:
                self._assessed.pop(key, None)
            self.edits = edits
            if corrected is not None:
                self.unexported_edits.add(corrected)
            if on_applied is not None:
                on_applied()
            self.workspaces.changed()
            self._draw()
            self._update_controls()
            self.statusBar().showMessage(message or f"Processed {len(signals)} signal{'s' if len(signals) != 1 else ''}.")

        self._run("Applying MAD and filling eligible gaps…", calculate, applied)

    def process_selected(self):
        self._process(self.checked_ids(), dict(self.edits))

    def _refresh_edit_action(self):
        key = self._current_id()
        signal = self.session.signals.get(key) if self.session else None
        index = self.sample.value() - 1
        pending = self.review_tools.has_pending_selection()
        available = (signal is not None and self._sample_available and 0 <= index < len(signal)
                     and np.isfinite(signal.y_original[index])
                     and (signal.structural_missing_mask is None or not signal.structural_missing_mask[index]))
        self.correct.setEnabled(bool(available and not pending and self._processed(key)))
        self.correct.setToolTip("Apply or clear the trace selection first." if pending else
                                "Apply the chosen edit to the numbered sample.")

    def correct_sample(self):
        key = self._current_id()
        if not self.correct.isEnabled():
            return
        index = self.sample.value() - 1
        action = self.action.currentData()
        if action == "replace":
            previous = self.edits.get(key, {}).get(index)
            initial = previous if isinstance(previous, float) else self.raw_session.signals[key].y_original[index]
            value, ok = QInputDialog.getDouble(self, "Set sample value", self.session.signals[key].name,
                                               float(initial), -1e12, 1e12, 8)
            if not ok:
                return
            action = value
        self._correct_indices(key, [index], action)

    def _correct_indices(self, key, indices, action):
        if self._job or key != self._current_id() or not self._processed(key):
            return
        if self.review_tools.has_pending_selection():
            self.statusBar().showMessage("Apply or clear the trace selection before changing a correction.")
            return
        signal = self.session.signals[key]
        previous = self.edits.get(key, {})
        lo, hi = self._scope_bounds()
        patch = {}
        for index in indices:
            i = int(index)
            if (not lo <= i < hi or not np.isfinite(signal.y_original[i])
                    or (signal.structural_missing_mask is not None and signal.structural_missing_mask[i])):
                continue
            if action == "toggle":
                edit = "exclude" if np.isfinite(signal.y_cleaned[i]) else "restore"
            else:
                edit = None if action == "auto" else action
            if previous.get(i) != edit:
                patch[i] = (previous.get(i), edit)
        if patch:
            self._apply_correction(key, patch, "apply")
        else:
            self.statusBar().showMessage("No editable samples changed.")

    def _history_edit(self, *, undo):
        stack = self._undo if undo else self._redo
        if stack and not self._job:
            if self.review_tools.has_pending_selection():
                self.statusBar().showMessage("Apply or clear the trace selection before changing a correction.")
                return
            key, patch = stack[-1]
            self._apply_correction(key, patch, "undo" if undo else "redo")

    def _apply_correction(self, key, patch, operation):
        # History spans signals. Rebuild the target with its own last applied
        # settings even if other signals have since been reprocessed.
        processing = self.session.signals[key].metadata["finapres_processing"]
        settings = {name: processing[name] for name in self.fields}
        verb = {"undo": "Undid", "redo": "Redid", "apply": "Applied"}[operation]
        scope = f"sample {min(patch) + 1}" if len(patch) == 1 else f"{len(patch)} samples"
        message = f"{verb} correction on {key} · {scope}"
        changes = dict(self.edits.get(key, {}))
        for i, (before, after) in patch.items():
            value = before if operation == "undo" else after
            if value is None:
                changes.pop(i, None)
            else:
                changes[i] = value

        def remember():
            if operation == "undo":
                self._redo.append(self._undo.pop())
            elif operation == "redo":
                self._undo.append(self._redo.pop())
            else:
                self._undo.append((key, patch))
                self._redo.clear()
            if operation != "apply":
                for i in range(self.signals.count()):
                    if self.signals.item(i).data(Qt.ItemDataRole.UserRole) == key:
                        self.signals.setCurrentRow(i)
                        break
                self._select_native_sample(min(patch))

        requested_fill = next((i for i, (_, edit) in patch.items() if edit == "fill"), None)
        self._process([key], {**self.edits, key: changes}, corrected=key, on_applied=remember,
                      settings=settings, message=message,
                      requested_fill=requested_fill if operation == "apply" else None)

    def _signal_changed(self, *_):
        key = self._current_id()
        if not key or not self.session:
            return
        self._sync_sample_bounds(reset=True)
        if self._mark is not None:
            self.trace_tools.cancel_mark()
        self._draw()
        self.plot.enableAutoRange()
        if self._focus_window is not None:
            self.trace_tools.set_segment(self._focus_window, focus=True)
        self._refresh_edit_action()

    def _scope_bounds(self):
        times = self.session.signals[self._current_id()].x_time_sec
        if self._focus_window is None:
            return 0, len(times)
        return times.searchsorted([self._focus_window.start_sec, self._focus_window.stop_sec])

    def _sync_sample_bounds(self, *, reset=False):
        lo, hi = self._scope_bounds()
        self.review_tools.set_sample_bounds(lo, hi, segment=self._focus_window)
        if reset or (self._missed_sample is not None and self._missed_sample[1] != self._focus_window):
            self._missed_sample = None
        missed = self._missed_sample is not None
        self._sample_available = bool(hi > lo and not missed)
        with QSignalBlocker(self.sample):
            self.sample.setEnabled(bool(hi > lo))
            # While a jump has no hit, reserve the number below the first
            # one-based sample as a placeholder. The user can still type a beat.
            self.sample.setSpecialValueText("—" if missed else "")
            self.sample.setRange(int(lo if missed else lo + 1), int(max(hi, lo + 1)))
            if missed:
                self.sample.setValue(int(lo))
            elif reset:
                self.sample.setValue(int(lo + 1))
        self._refresh_edit_action()

    def _sample_missed(self, time):
        self._missed_sample = (time, self._focus_window)
        self.poincare.clear_selection()
        self._sync_sample_bounds()
        self._show_sample()

    def _select_native_sample(self, index):
        if self._focus_window is not None:
            lo, hi = self._scope_bounds()
            if not lo <= index < hi:
                self._set_scope(None, focus=False)
        if self.sample.value() == index + 1:
            self._show_sample()
        else:
            self.sample.setValue(index + 1)

    def _refresh_poincare(self):
        key = self._current_id()
        if self.session and key in self.session.signals:
            signal = self.session.signals[key]
            segments = None
            if self._focus_window is None and self.poincare.segments_only.isChecked():
                try:
                    segments = self.blocks.poincare_segments()
                except ValueError:
                    self.poincare.segments_only.setEnabled(True)
                    self.poincare.show_message(signal.name, "check analysis segments")
                    return
            self.poincare.set_signal(signal, self._focus_window, segments=segments,
                                     editable=self._processed(key), exclusion_regions=self.blocks.exclusion_regions())

    def _poincare_sample(self, key, index):
        if key == self._current_id() and 0 <= index < len(self.session.signals[key]):
            self.trace_tools.focus_sample(index)

    def _draw(self):
        key = self._current_id()
        if not key:
            return
        signal = self.session.signals[key]
        t, y = signal.x_time_sec, signal.y_original
        self.plot.setLabel("left", signal.name)
        self.trace_tools.set_signal(signal)
        self.review_tools.set_signal(signal, editable=self._processed(key))
        runs = self.trace_tools.run_starts
        self.original.setData(*build_plot_series_from_indices(t, y, None, run_starts=runs),
                              connect="finite", autoDownsample=True)
        if signal.y_cleaned is not None:
            self.cleaned.setData(*build_plot_series_from_indices(t, signal.y_cleaned, None, run_starts=runs),
                                 connect="finite", autoDownsample=True)
        else:
            self.cleaned.clear()
        mask = signal.detection_outlier_flags
        if mask is None:
            self.flags.clear()
        else:
            self.flags.setData(t[mask], y[mask])
        self.trace_tools.set_segment(self._focus_window, focus=False)
        self.trace_tools.set_exclusion_regions(self._signal_exclusions(key))
        self._refresh_mad_overlay()
        self._update_review_details()

    def _graph_layer_changed(self, label, visible):
        self.review_tools.refresh_layers()
        if label == "MAD envelope" and visible:
            self._refresh_mad_overlay()

    def _refresh_mad_overlay(self):
        if not self.trace_tools.layer_enabled("MAD envelope"):
            return
        key = self._current_id()
        if not self.session or key not in self.session.signals:
            return
        signal = self.session.signals[key]
        self.mad_overlay.set_bounds(signal.x_time_sec, finapres_mad_envelope(signal), self.trace_tools.run_starts)

    def _update_review_details(self):
        self._refresh_review_counts()
        self._refresh_poincare()
        self._show_sample()

    def _refresh_review_counts(self):
        key = self._current_id()
        signal = self.session.signals[key]
        lo, hi = self._scope_bounds()
        section = slice(lo, hi)
        mask = signal.detection_outlier_flags
        flagged = np.count_nonzero(mask[section]) if mask is not None else 0
        self.next_flag.setEnabled(bool(flagged))
        if signal.y_cleaned is None:
            summary = "Original recording"
        else:
            missing = ~np.isfinite(signal.y_original[section])
            if signal.structural_missing_mask is not None:
                missing |= signal.structural_missing_mask[section]
            eligible, used, *_ = self._signal_coverage(key)
            excluded = np.count_nonzero(~eligible[section] & ~missing)
            filled = np.count_nonzero(finapres_filled_mask(signal)[section] & eligible[section])
            assessed = int(self._assessment(key)[section].sum())
            coverage = f"{assessed} MAD assessed" if assessed else "No MAD assessment"
            summary = (f"{hi - lo} samples · {coverage} · {flagged} MAD flags · {filled} fills · "
                       f"{excluded} excluded · {eligible[section].sum()} eligible")
            if not self._processed(key):
                summary += " · Apply changed settings to update."
            elif key in self.checked_ids():
                summary += f" · {used[section].sum()} in export"
        self.review_summary.setText(summary)

    def _sample_number_changed(self, number):
        self._show_sample()
        if self._sample_available:
            self.trace_tools.reveal_sample(number - 1)

    def _show_sample(self, *_):
        key = self._current_id()
        if not self.session or not key:
            return
        signal = self.session.signals[key]
        if self._missed_sample is not None:
            if self.sample.value() == self.sample.minimum():
                self.cursor.hide()
                self.sample_text.setText(
                    f"No sample at {self._missed_sample[0]:g} s. Select a recorded beat before editing."
                )
                return
            self._missed_sample = None
            self._sync_sample_bounds()
        if not self._sample_available:
            self.cursor.hide()
            self.poincare.clear_selection()
            self.sample_text.setText("No samples from this signal in the selected window.")
            return
        index = self.sample.value() - 1
        if not 0 <= index < len(signal):
            return
        self._refresh_edit_action()
        self.poincare.sync_native_sample(index)
        t = signal.x_time_sec[index]
        original = signal.y_original[index]
        analysis = signal.y_cleaned[index] if signal.y_cleaned is not None else np.nan
        status = finapres_sample_status(signal, index) if signal.y_cleaned is not None else "unprocessed"
        if status == "Observed" and not self._assessment(key)[index]:
            status = "Observed · no MAD assessment"
        if user_exclusion_mask(np.asarray([t]), self._signal_exclusions(key))[0]:
            status += " · excluded by region"
        elif status in ("MAD fill", "Manual fill") and not self._signal_coverage(key)[0][index]:
            status += " · excluded because fill support was removed"
        def number(x):
            return f"{x:.8g}" if np.isfinite(x) else "—"
        self.sample_text.setText(f"{t:.6f} s   ·   Original {number(original)}   ·   "
                                 f"Processed {number(analysis)}   ·   {status}")
        self.cursor.setPos(t)
        self.cursor.show()
        self.trace_tools.set_sample(index)

    def _plot_clicked(self, event):
        if self.session and self._mark is None and self._current_id() and event.button() == Qt.MouseButton.LeftButton:
            legend = self.plot.plotItem.legend
            if legend is not None and legend.isVisible() and legend.sceneBoundingRect().contains(event.scenePos()):
                return
            if self.review_tools.handle_plot_clicked(event):
                return
            window = self.trace_tools.window_label_at(event.scenePos())
            if window is not None:
                self._set_scope(window, focus=True)
                return
            box = self.plot.getViewBox()
            if box.sceneBoundingRect().contains(event.scenePos()):
                time = box.mapSceneToView(event.scenePos()).x()
                self.trace_tools.select_time(time)

    def _next_flag(self):
        signal = self.session.signals[self._current_id()]
        lo, hi = self._scope_bounds()
        indices = lo + np.flatnonzero(signal.detection_outlier_flags[lo:hi])
        if len(indices):
            start = (signal.x_time_sec.searchsorted(self._missed_sample[0])
                     if self._missed_sample is not None else self.sample.value())
            i = indices[np.searchsorted(indices, start) % len(indices)]
            self.sample.setValue(int(i + 1))
            self.trace_tools.focus_sample(int(i))

    def _cancel_preview(self):
        self._preview_timer.stop()
        if self._pending_preview is not None:
            self._pending_preview.cancelled.set()
            self._pending_preview = None
            self.tabs.setTabText(1, "Means")

    def _preview(self, *_):
        self._cancel_preview()
        self.means_model.set_rows([])
        self.mean_details.setText(self._analysis_error or "Calculating means…")
        if self.tabs.currentIndex() != 1 or self._analysis_error or not self.session:
            return
        keys, windows = self.checked_ids(), self.blocks.windows()
        job = self._pending_preview = _MeansPreview(
            self.session, keys, windows, self.blocks.exclusion_regions(), self.blocks.block_notes(),
        )
        job.finished.connect(self._preview_ready)
        if len(keys) * len(windows) > 1000:
            self.tabs.setTabText(1, "Means …")
            QThreadPool.globalInstance().start(job.run)
        else:
            job.run()

    @Slot(object, object)
    def _preview_ready(self, job, rows):
        if job is not self._pending_preview:
            return
        self._pending_preview = None
        self.tabs.setTabText(1, "Means")
        if isinstance(rows, Exception):
            self._analysis_error = str(rows)
            self.mean_details.setText(self._analysis_error)
            self._readiness_text = self._analysis_error
            self._refresh_export_actions()
            return
        self.means_model.set_rows(rows)
        if rows:
            self.means.setCurrentIndex(self.means_model.index(0, 0))

    def _show_mean_details(self, index, *_):
        if not index.isValid():
            self.mean_details.clear()
            return
        row = self.means_model.rows[index.row()]
        used, assessed = row["n_used"], row["n_used_assessed"]
        fmt = self.means_model.format_value
        unit = f" {row['unit']}" if row["unit"] else ""
        duration = row["stop_sec"] - row["start_sec"]
        detail = (
            f"{row['segment']} · {row['signal_id']}\n"
            f"Beat / sample mean {fmt(row['mean'], unit)}\n"
            f"Time-weighted mean {fmt(row.get('time_weighted_mean'), unit)}\n"
            f"Covered {fmt(row.get('time_covered_sec'), ' s')} of {duration:.8g} s "
            f"({fmt(row.get('time_coverage_pct'), '%')})\n"
        )
        if row.get("original_mean") is not None:
            detail += f"Original mean {row['original_mean']:.8g} · {row['n_original']} measurements\n"
        if row.get("review_notes"):
            detail += f"Review · {row['review_notes']}\n"
        if used:
            detail += f"MAD assessed {assessed} of {used} used samples · {row['n_filled']} filled\n"
        elif row.get("time_weighted_mean") is not None:
            detail += "Only the line between neighboring samples falls inside this window.\n"
        detail += f"{row['n_excluded']} excluded · {row['n_missing']} missing\nDouble-click a row to inspect it."
        self.mean_details.setText(detail)

    def set_session_csv_layout(self, layout):
        for action in self.layout_actions.actions():
            if action.data() == layout:
                action.setChecked(True)
                if self.session_csv_layout != layout:
                    self.session_csv_layout = layout
                    self.workspaces.changed()
                if self.session is not None:
                    self._refresh_export_actions()
                return
        raise ValueError(f"Unknown session CSV layout: {layout}")

    def _show_participant(self, saved_id=None):
        if saved_id is None and self.raw_session is not None:
            saved_id = extract_session_identity(self.raw_session.metadata).get("participant_id")
        self._shown_participant = "" if saved_id is None else str(saved_id).strip()
        self.participant.setText(self._shown_participant)

    def choose_project(self):
        from nova_desktop.dialogs.finapres_project import choose_finapres_project_file

        target = choose_finapres_project_file(self, self.project_path, self.project_layout)
        if target is None:
            return
        self._set_project(*target)
        error = ""
        if self.participant.text().strip() == self._shown_participant:
            participant, error = _read_project_participant(self.project_path, self.raw_session)
            self._show_participant(participant)
        self.statusBar().showMessage(error or f"Project results will be saved in {self.project_path}")
        self._update_controls()

    def _set_project(self, path, layout):
        self.project_path = path
        self.project_layout = layout
        self.project_button.setText("Change project…" if path else "Choose project…")
        self.project_button.setToolTip(str(path) if path else "")
        self.export_button.setText("Update project" if path else "Export session…")
        self.workspaces.changed()

    def disconnect_project(self):
        self._set_project(None, "both")
        self._update_controls()

    def choose_session_directory(self):
        if not self._can_export(project=False):
            return
        directory = QFileDialog.getExistingDirectory(self, "Create session export in folder")
        if directory:
            self.export_to(directory)

    def choose_export(self):
        if self.project_path is None:
            self.choose_session_directory()
        else:
            self.export_to(self.project_path.parent, project_path=self.project_path)

    def _can_export(self, *, project):
        if self.review_tools.has_pending_selection():
            self.statusBar().showMessage("Apply or clear the trace selection before exporting.")
            return False
        if self.blocks.has_open_form():
            self._failed("Save or cancel the open segment or exclusion form before exporting.")
            return False
        if problem := self._layout_problem(project):
            self.statusBar().showMessage(problem)
            return False
        keys = self.checked_ids()
        if not self.session or not keys or not all(self._processed(key) for key in keys):
            return False
        if self._analysis_error:
            self._failed(self._analysis_error)
            return False
        return self._job is None

    def export_to(self, directory, *, project_path=None):
        if not self._can_export(project=project_path is not None):
            return
        keys = self.checked_ids()
        try:
            if problem := self.presets.update_notice():
                raise ValueError(problem)
            windows = self.blocks.windows()
        except ValueError as exc:
            self._failed(exc)
            return
        inputs = {
            "session": self.session, "signal_ids": keys, "segments": windows,
            "exclusion_regions": self.blocks.exclusion_regions(), "block_notes": self.blocks.block_notes(),
        }
        if project_path is None:
            operation = partial(export_finapres_session, Path(directory), layout=self.session_csv_layout, **inputs)
            self._run("Writing session CSVs…", operation, self._exported)
            return

        from nova_desktop.dialogs.finapres_project import ProjectUpdateOperation
        from nova_services.finapres_project_export import update_finapres_project

        if not self._confirm_project_scope(keys, windows):
            return
        save_samples = self.save_session_csvs.isChecked()
        participant = self.participant.text().strip()
        participant_override = participant if participant != self._shown_participant else None
        publish = partial(update_finapres_project, project_path, source_session=self.raw_session,
                          participant_id=participant_override,
                          layout=self.project_layout,
                          session_csv_layout=self.session_csv_layout if save_samples else None, **inputs)
        def exported(path):
            if path is None:
                self.statusBar().showMessage("Project update cancelled. Previous results are unchanged.")
                return
            if participant_override is not None:
                self._shown_participant = participant_override
            self._exported(path, samples_saved=save_samples)

        operation = ProjectUpdateOperation(self, publish)
        self._run("Updating project results…", operation, exported)
        operation.setParent(self._job)

    def _exported(self, path, *, samples_saved=True):
        if samples_saved:
            self.unexported_edits.difference_update(self.checked_ids())
        # An export can archive the samples but cannot reopen this workspace.
        self.workspaces.view_changed()
        message = f"Results exported to {path}."
        if not self.workspaces.path or self.dirty:
            message += " Save the workspace to reopen this review later."
        if self.unexported_edits:
            message += f" · {len(self.unexported_edits)} signal(s) still have unexported sample corrections."
        self.statusBar().showMessage(message)

    def _example_study(self):
        if self._job or self._opening_workspace or self.session is not None:
            return
        try:
            from nova_desktop.preview_study import create_example_study
            study = create_example_study()
        except Exception as exc:
            self._failed(exc)
            return
        self._launch_workspace(study)

    def _example_recording(self):
        if self._job or self._opening_workspace or self.session is not None:
            return
        try:
            from nova_desktop.preview_demo import create_demo
            from nova_desktop.preview_study import example_folder
            paths = create_demo(example_folder() / "recording")
        except Exception as exc:
            self._failed(exc)
            return
        return self.load_paths(paths)

    def open_study_workspace(self):
        if self._job or self._opening_workspace:
            return
        if self.review_tools.has_pending_selection():
            self.statusBar().showMessage("Apply or clear the trace selection before continuing.")
            return
        if self.session is None:
            self._launch_workspace(None)
            return
        from nova_desktop.finapres_handoff import create_finapres_study

        try:
            if self.blocks.has_open_form():
                raise ValueError("Save or cancel the open segment or exclusion form before continuing.")
            windows = self.blocks.windows() if self.blocks.get_segments() else ()
        except ValueError as exc:
            self._failed(exc)
            return
        if self.workspaces.path and not self._can_leave():
            return
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self.session.session_key).strip(" .")
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save this session as a study and continue", f"{label or 'Finapres'}.nova-study",
            "Physiogazing study (*.nova-study)", options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".nova-study":
            path = Path(f"{path}.nova-study")
        if path.exists():
            self._failed("A study already exists at that location. Choose a new name for this session.")
            return
        save = partial(
            create_finapres_study, path, session=self.session, source_session=self.raw_session,
            selected_ids=self.checked_ids(), active_signal=self._current_id(), segments=windows,
            block_notes=self.blocks.block_notes(), exclusion_regions=self.blocks.exclusion_regions(),
            session_notes=self.session_notes.toPlainText(),
            processing_settings=self._settings(),
            preset_scope=self._preset_scope(),
            segment_source_config=self.blocks.source_config(),
            participant_id=self.participant.text().strip() if self.project_path is not None else None,
        )
        self._run("Saving the current recording and review as a study…", save, self._study_saved)

    def _study_saved(self, path):
        # Wait for the save worker to finish before changing the active window.
        self._study_to_open = Path(path)

    def _launch_workspace(self, path):
        from nova_desktop.main_window import MainWindow

        self._opening_workspace = True
        self.centralWidget().setEnabled(False)
        self.menuBar().setEnabled(False)
        self.statusBar().showMessage("Opening the study workspace…")
        try:
            self._study_window = MainWindow()
            if path is not None:
                self._study_window.open_study(str(path))
                if self._study_window._study is None:
                    raise ValueError("The study workspace could not open the saved study.")
        except Exception as exc:
            self._workspace_failed(path, exc)
            return
        if path is not None:
            # Flush queued loader callbacks before checking the recording.
            after_worker_finished(
                self._study_window._active_worker,
                lambda: QTimer.singleShot(0, lambda: self._workspace_ready(path)),
            )
            return
        self._workspace_ready(None)

    def _workspace_failed(self, path, error):
        if self._study_window is not None:
            self._study_window.hide()
            self._study_window.deleteLater()
        self._study_window = None
        self._opening_workspace = False
        self.centralWidget().setEnabled(True)
        self.menuBar().setEnabled(True)
        self._failed(f"{error}\nStudy saved at {path}. Your session is still open here." if path else str(error))

    def _workspace_ready(self, path):
        workspace = self._study_window
        if path is not None:
            restored = workspace._state.native_session_signals
            if restored is None:
                self._workspace_failed(path, "The study workspace could not load the recording.")
                return
            for key, source in (self.session.signals.items() if self.session is not None else ()):
                if source.y_cleaned is None:
                    continue
                dest = restored.signals.get(key)
                if (dest is None or dest.y_cleaned is None
                        or not np.array_equal(source.y_cleaned, dest.y_cleaned, equal_nan=True)
                        or not np.array_equal(source.detection_outlier_flags, dest.detection_outlier_flags)
                        or not np.array_equal(source.outlier_flags, dest.outlier_flags)
                        or not np.array_equal(source.interpolation_eligible_mask, dest.interpolation_eligible_mask)):
                    self._workspace_failed(path, f"The full workspace could not restore the review for {key}.")
                    return
        workspace.show()
        if path is not None and self.session is not None:
            if self.project_path is not None:
                workspace._finapres_project_path = self.project_path
                workspace._finapres_project_layout = self.project_layout
            workspace.resume_finapres_review_position(
                self._current_id(), self._focus_window, self.plot.viewRange()[0],
                self.sample.value() - 1 if self._sample_available else None,
            )
            unapplied = any(
                sig.metadata.get("finapres_processing") and not self._processed(key)
                for key, sig in self.session.signals.items()
            )
            if unapplied:
                workspace.statusBar().showMessage("Reviewed signals opened with their last applied filter settings.")
        workspace.raise_()
        workspace.activateWindow()
        self._opening_workspace = False
        self.dirty = False
        self.session = self.raw_session = None
        self.edits.clear()
        self._undo.clear()
        self._redo.clear()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.close()

    def closeEvent(self, event):
        if self._can_leave():
            self.workspaces.timer.stop()
            self._cancel_preview()
            super().closeEvent(event)
        else:
            event.ignore()
