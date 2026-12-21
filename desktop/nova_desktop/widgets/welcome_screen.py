"""Welcome screen shown when no study is loaded."""
from __future__ import annotations

import os
from collections import Counter
from math import exp, sin
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QBoxLayout,
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from nova_services.app_metadata import APP_RESEARCH_PREVIEW_SHORT_NOTICE


def recent_study_entries(paths: list[str]) -> list[tuple[str, str]]:
    """Add the shortest distinguishing folder when recent studies share a name."""
    files = {}
    for path in paths:
        if path:
            files.setdefault(Path(path), path)
    counts = Counter(os.path.normcase(p.name) for p in files)
    entries = []
    for file, path in files.items():
        name = os.path.normcase(file.name)
        if counts[name] == 1:
            entries.append((path, file.name))
            continue
        peers = [p.parent for p in files if p != file and os.path.normcase(p.name) == name]
        parts = file.parent.parts
        folder = file.parent
        for depth in range(1, len(parts) + 1):
            folder = Path(*parts[-depth:])
            if all(Path(*p.parts[-depth:]) != folder for p in peers):
                break
        entries.append((path, f"{file.name} — {folder}"))
    return entries


_STEPS = (
    ("Import and align", "Ask how to match channel names, units and event times across devices."),
    ("Preprocess", "Compare detection settings and see which samples each method would flag."),
    ("Check quality", "Review flagged intervals and ask which other channels could explain a spike."),
    ("Review results", "Ask how excluding an interval would change a segment’s coverage and statistics."),
    ("Export for reuse", "Check for missing metadata and get a guide to the exported columns."),
)

_LOOPS = (
    ("Explain", "Ask what a control does or how a measurement is calculated."),
    ("Observe", "See which signals, settings and quality flags the assistant can inspect."),
    ("Act", "Review proposed changes and apply supported actions in the workspace."),
    ("Iterate", "Set limits for the experimental planner to check results and revise its next step."),
    ("Evolve", "Use local reports to improve tool guidance with developer review. Experimental."),
    ("Federate", "Exchange reviewed lessons with a trusted lab for independent testing. Experimental."),
)


class _Traces(QWidget):
    """Small illustrative traces drawn at the current display resolution."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(92)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMaximumWidth(408)

    def paintEvent(self, event):  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        painter.setPen(QPen(QColor("#1c3041"), 1))
        for x in range(width - 1, 0, -24):
            painter.drawLine(x, 6, x, 87)
        for y in (22, 50, 77):
            painter.drawLine(1, y, width, y)
        # Illustrative heartbeat, pulse and respiratory waveforms.
        for row, color in enumerate(("#56dace", "#72afff", "#baabff")):
            path = QPainterPath()
            for x in range(width):
                beat = (x - width) / 83
                phase = (beat + .42) % 1
                if row == 0:
                    y = 24 - sum(a * exp(-((phase - t) / w) ** 2) for t, w, a in (
                        (.13, .045, 3), (.26, .023, -4), (.30, .017, 20),
                        (.34, .021, -8), (.56, .075, 5),
                    ))
                elif row == 1:
                    y = 57 - 17 * exp(-((phase - .51) / (.07 if phase < .51 else .13)) ** 2)
                    y -= 6 * exp(-((phase - .73) / .12) ** 2)
                else:
                    y = 77 - 9 * sin(1.95 * beat) - 2 * sin(3.9 * beat)
                if x:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
            painter.setPen(QPen(QColor(color), 1.65))
            painter.drawPath(path)
        painter.end()


class WelcomeScreen(QScrollArea):
    """The study workspace's empty state. All entry points use the normal study lifecycle."""

    create_study_requested = Signal()
    open_study_requested = Signal()
    recent_study_selected = Signal(str)
    design_requested = Signal()
    example_requested = Signal()
    reviewer_requested = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("""
            QScrollArea, QWidget#canvas { background: #0c1621; border: 0; }
            QWidget#content, QLabel, QWidget#guidePage, QStackedWidget { background: transparent; }
            QLabel { color: #b7c9db; font-size: 14px; }
            QLabel#title { color: #f5f9ff; font-size: 35px; font-weight: 700; }
            QLabel#heading { color: #eef6ff; font-size: 21px; font-weight: 600; }
            QLabel#exploration { color: #83efe0; font-size: 18px; font-weight: 600; }
            QLabel#rowTitle { color: #e2edf8; font-size: 15px; font-weight: 600; }
            QLabel#step { color: #6de0d1; font-size: 14px; font-weight: 600; }
            QLabel#small { color: #a7bbce; font-size: 13px; }
            QLabel#welcomePreviewNotice { color: #cabb98; font-size: 12px; }
            QFrame#guide { background: #121f2e; border: 1px solid #293d51; border-radius: 14px; }
            QFrame#divider { background: #293d51; border: 0; }
            QPushButton {
                color: #e0ebf9; background: #192b3e; border: 1px solid #3b536b;
                border-radius: 7px; padding: 8px 15px; font-size: 14px; font-weight: 600;
            }
            QPushButton:hover { background: #203b52; border-color: #7ab3df; }
            QPushButton#new { background: #6de0d1; color: #092029; border-color: #6de0d1; }
            QPushButton#new:hover { background: #91eddf; }
            QPushButton#link {
                text-align: left; color: #98caff; background: transparent;
                border: 1px solid transparent; padding: 3px 4px; font-weight: 500;
            }
            QPushButton#link:hover { background: #182b3f; color: white; }
            QPushButton#tab { font-size: 13px; padding: 3px 12px; background: #101b28; color: #bbcee1; }
            QPushButton#tab:checked { background: #21414d; color: #83efe0; border-color: #438d8a; }
            QPushButton#tab:hover, QPushButton:focus, QPushButton#link:focus,
            QPushButton#new:focus, QPushButton#tab:focus { border-color: white; }
            QListWidget { background: #101e2c; border: 1px solid #293d51; border-radius: 6px; }
            QListWidget::item { padding: 5px 8px; color: #d7e8f7; }
            QListWidget::item:selected { background: #284864; }
        """)
        canvas = QWidget()
        canvas.setObjectName("canvas")
        outer = QVBoxLayout(canvas)
        outer.setContentsMargins(26, 14, 26, 14)
        outer.setSpacing(0)
        outer.addStretch()
        content = QWidget()
        content.setObjectName("content")
        content.setMaximumWidth(1100)
        content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(content, 1000)
        row.addStretch()
        outer.addLayout(row)
        outer.addStretch()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        top = QHBoxLayout()
        intro = QVBoxLayout()
        intro.setSpacing(6)
        intro.addStretch()
        intro.addWidget(self._label("Welcome to Physiogazing", "title"))
        intro.addWidget(self._label("Bring recordings together, review signals and prepare data for reuse.",
                                    "welcomeDescription"))
        intro.addStretch()
        top.addLayout(intro, 3)
        self._traces = _Traces()
        top.addWidget(self._traces, 2)
        layout.addLayout(top)
        layout.addWidget(self._divider())
        self._panels = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self._panels.setSpacing(36)
        self._panels.addLayout(self._studies(), 4)
        self._panels.addWidget(self._guide(), 7)
        layout.addLayout(self._panels)
        layout.addWidget(self._label(APP_RESEARCH_PREVIEW_SHORT_NOTICE, "welcomePreviewNotice"))
        self.setWidget(canvas)
        self.set_recent_studies([])

    @staticmethod
    def _label(text, style="body"):
        label = QLabel(text)
        label.setObjectName(style)
        label.setWordWrap(style not in ("step", "rowTitle"))
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        return label

    @staticmethod
    def _divider():
        line = QFrame()
        line.setObjectName("divider")
        line.setFixedHeight(1)
        return line

    @staticmethod
    def _button(text, signal, tip, style="link"):
        button = QPushButton(text)
        button.setObjectName(style)
        button.setToolTip(tip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(signal.emit)
        return button

    def _studies(self):
        layout = QVBoxLayout()
        layout.setSpacing(7)
        layout.addWidget(self._label("Study workspace", "heading"))
        layout.addWidget(self._label("Add recordings or pick up where you left off."))
        layout.addSpacing(3)
        self._btn_create = self._button("New study", self.create_study_requested,
                                        "Create an empty study (Ctrl+N)", "new")
        self._btn_open = self._button("Open study", self.open_study_requested,
                                      "Open a .nova-study file (Ctrl+O)", "open")
        layout.addWidget(self._btn_create)
        layout.addWidget(self._btn_open)
        self._btn_design = self._button("New study from design…", self.design_requested,
                                        "Define participants, sessions and expected recordings first.")
        layout.addWidget(self._btn_design)
        layout.addWidget(self._divider())
        self._btn_example = self._button("Explore synthetic study", self.example_requested,
                                         "Open a fresh, editable example with four phases.")
        self._btn_reviewer = self._button("Finapres reviewer", self.reviewer_requested,
                                          "Switch to the single-session reviewer or browse a catalog.")
        shortcuts = QHBoxLayout()
        shortcuts.addWidget(self._btn_example)
        shortcuts.addWidget(self._btn_reviewer)
        layout.addLayout(shortcuts)
        layout.addWidget(self._divider())
        layout.addWidget(self._label("AI Physiogazing", "exploration"))
        layout.addWidget(self._label(
            "What patterns might we never think to look for? Ask AI to explore how signals "
            "change together within one person and between people across situations."
        ))
        layout.addWidget(self._label("In a study, choose AI → Explore patterns…", "small"))
        self._recent_label = self._label("Recent studies", "rowTitle")
        layout.addWidget(self._recent_label)
        self._recent_list = QListWidget()
        self._recent_list.setAccessibleName("Recent studies")
        self._recent_list.setAccessibleDescription("Press Enter or double-click to open the selected study.")
        self._recent_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self._recent_list.setMinimumHeight(36)
        self._recent_list.itemActivated.connect(self._on_recent_clicked)
        layout.addWidget(self._recent_list)
        layout.addStretch()
        return layout

    def _guide(self):
        panel = QFrame()
        panel.setObjectName("guide")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(24, 15, 24, 15)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(self._label("AI in Every Loop", "heading"), 1)
        self._guide_pages = QStackedWidget()
        self._guide_tabs = QButtonGroup(self)
        for index, (title, items) in enumerate((("Study steps", _STEPS), ("Six loops", _LOOPS))):
            button = QPushButton(title)
            button.setObjectName("tab")
            button.setCheckable(True)
            button.setChecked(index == 0)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self._guide_tabs.addButton(button, index)
            header.addWidget(button)
            page = QWidget()
            page.setObjectName("guidePage")
            rows = QGridLayout(page)
            rows.setContentsMargins(0, 0, 0, 0)
            rows.setVerticalSpacing(3)
            rows.setHorizontalSpacing(14)
            for i, (name, summary) in enumerate(items):
                row = i * 3
                rows.addWidget(self._label(f"{i + 1:02d}", "step"), row, 0)
                rows.addWidget(self._label(name, "rowTitle"), row, 1)
                rows.addWidget(self._label(summary), row + 1, 1)
                if i < len(items) - 1:
                    rows.setRowMinimumHeight(row + 2, 4)
                    rows.setRowStretch(row + 2, 1)
            rows.setColumnStretch(1, 1)
            self._guide_pages.addWidget(page)
        self._guide_tabs.idClicked.connect(self._guide_pages.setCurrentIndex)
        layout.addLayout(header)
        layout.addWidget(self._divider())
        layout.addWidget(self._guide_pages)
        layout.addWidget(self._divider())
        layout.addWidget(self._label("Get AI Guidance (Ctrl+Shift+G) builds a prompt locally. "
                                     "AI Chat (Ctrl+Shift+A) uses a provider. Review the context before sending.", "small"))
        return panel

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.viewport().width() < 895
        self._traces.setVisible(not narrow)
        self._panels.setDirection(QBoxLayout.Direction.TopToBottom if narrow
                                  else QBoxLayout.Direction.LeftToRight)

    def _on_recent_clicked(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self.recent_study_selected.emit(path)

    def set_recent_studies(self, paths: list[str]) -> None:
        """Populate the recent studies list."""
        self._recent_list.clear()
        entries = recent_study_entries(paths)
        self._recent_label.setVisible(bool(entries))
        self._recent_list.setVisible(bool(entries))
        for path, display in entries:
            item = QListWidgetItem(display)
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self._recent_list.addItem(item)
        if entries:
            rows_height = sum(self._recent_list.sizeHintForRow(i) for i in range(len(entries)))
            self._recent_list.setMaximumHeight(min(112, rows_height + 4))
