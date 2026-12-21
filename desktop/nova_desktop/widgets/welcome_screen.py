"""Welcome screen shown when no study is loaded."""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from nova_services.app_metadata import APP_RESEARCH_PREVIEW_SHORT_NOTICE

_DESCRIPTION_WIDTH = 500
_PREVIEW_NOTICE_WIDTH = 560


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


class _ResponsiveWrappedLabel(QLabel):
    """Centered wrapped label with a width cap and a height that follows wrapping."""

    def __init__(self, text: str, *, max_width: int, style_sheet: str) -> None:
        super().__init__(text)
        self._max_width = max_width
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setStyleSheet(style_sheet)
        self.setMaximumWidth(max_width)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.setToolTip(text)
        self._sync_wrapped_height(max_width)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._sync_wrapped_height(self.width())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        hint = super().sizeHint()
        hint.setWidth(self._max_width)
        hint.setHeight(
            max(hint.height(), self.heightForWidth(max(1, self._max_width)))
        )
        return hint

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        hint = super().minimumSizeHint()
        hint.setWidth(0)
        return hint

    def _sync_wrapped_height(self, width: int) -> None:
        usable_width = max(1, min(width, self._max_width))
        self.setMinimumHeight(
            max(self.minimumSizeHint().height(), self.heightForWidth(usable_width))
        )


def _centered_wrapped_label(text: str, *, width: int, style_sheet: str) -> QLabel:
    """Create a centered wrapped label that cannot be clipped to one line."""

    return _ResponsiveWrappedLabel(text, max_width=width, style_sheet=style_sheet)


class WelcomeScreen(QWidget):
    """Landing page with Create/Open study buttons and recent list."""

    create_study_requested = Signal()
    open_study_requested = Signal()
    recent_study_selected = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(10)

        # Spacer to push content toward center
        layout.addStretch(2)

        # Title
        title = QLabel("Welcome to Physiogazing")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 24px; font-weight: bold; color: #e0e0e0;")
        layout.addWidget(title)

        # Brief description of what the app does
        description = _centered_wrapped_label(
            "Import beat-to-beat recordings, detect outliers, run quality checks, "
            "and export reviewable research statistics.",
            width=_DESCRIPTION_WIDTH,
            style_sheet="font-size: 13px; color: #c6c6c6;",
        )
        description.setObjectName("welcomeDescription")
        layout.addWidget(description, alignment=Qt.AlignmentFlag.AlignCenter)

        preview_notice = _centered_wrapped_label(
            APP_RESEARCH_PREVIEW_SHORT_NOTICE,
            width=_PREVIEW_NOTICE_WIDTH,
            style_sheet="font-size: 12px; color: #d4bb7a;",
        )
        preview_notice.setObjectName("welcomePreviewNotice")
        layout.addWidget(preview_notice, alignment=Qt.AlignmentFlag.AlignCenter)

        layout.addSpacing(6)

        # Center both buttons together and let large fonts set their width.
        self._btn_create = QPushButton("Create New Study")
        self._btn_create.setToolTip("Create a study (Ctrl+N)")
        self._btn_create.setMinimumWidth(260)
        self._btn_create.setMinimumHeight(36)
        self._btn_open = QPushButton("Open Existing Study")
        self._btn_open.setToolTip("Open a .nova-study file (Ctrl+O)")
        self._btn_open.setMinimumWidth(260)
        self._btn_open.setMinimumHeight(36)

        btn_layout = QVBoxLayout()
        btn_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_layout.setSpacing(10)
        btn_layout.addWidget(self._btn_create)
        btn_layout.addWidget(self._btn_open)
        layout.addLayout(btn_layout)

        layout.addSpacing(6)

        # Recent studies
        self._recent_label = QLabel("Recent studies")
        self._recent_label.setStyleSheet("color: #d0d0d0;")
        self._recent_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._recent_label)

        self._recent_list = QListWidget()
        self._recent_list.setAccessibleName("Recent studies")
        self._recent_list.setAccessibleDescription("Press Enter or double-click to open the selected study.")
        self._recent_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self._recent_list.setMaximumWidth(500)
        self._recent_list.setMaximumHeight(160)
        self._recent_list.setAlternatingRowColors(True)
        recent_row = QHBoxLayout()
        recent_row.addStretch(1)
        recent_row.addWidget(self._recent_list, 4)
        recent_row.addStretch(1)
        layout.addLayout(recent_row)

        layout.addStretch(3)

    def _connect_signals(self) -> None:
        self._btn_create.clicked.connect(self.create_study_requested.emit)
        self._btn_open.clicked.connect(self.open_study_requested.emit)
        self._recent_list.itemActivated.connect(self._on_recent_clicked)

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
            self._recent_list.setMaximumHeight(min(160, rows_height + 2 * self._recent_list.frameWidth()))
