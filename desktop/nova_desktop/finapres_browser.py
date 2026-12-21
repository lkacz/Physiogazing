"""Open a recording catalog and navigate NOVA reviews in the Finapres window."""

import json
import logging
from html import escape
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QAction, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.finapres_catalog import GROUPS, find_catalog, load_catalog, published_labchart_catalog

_NOTES_COLUMN = 7
_LAST_CATALOG = "recordings/last_catalog"
_CATALOG_FILTER = (
    "Recording catalogs (catalog.json inventory.json);;"
    "LabChart review (catalog.json);;Finapres NOVA (inventory.json)"
)
_LABCHART_WINDOWS = {}
logger = logging.getLogger(__name__)


def _show_labchart(path):
    """Keep one top-level editor per notes folder, even across a workspace handoff."""
    from nova_desktop.labchart_review import LabChartReview

    root = path.parent
    review = _LABCHART_WINDOWS.get(root)
    if review is None or not review.isVisible():
        review = LabChartReview(path)
        # LabChartReview.closeEvent flushes notes and vetoes closing on save failure.
        review.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        _LABCHART_WINDOWS[root] = review

        def forget():
            # A user can reopen before the previous window's deferred deletion.
            if _LABCHART_WINDOWS.get(root) is review:
                del _LABCHART_WINDOWS[root]

        review.destroyed.connect(forget)
    if review.isMinimized():
        review.showNormal()
    else:
        review.show()
    review.raise_()
    review.activateWindow()


def _label(entry):
    alias = f"  (NOVA {entry.pid})" if entry.pid != entry.study_id else ""
    return f"ID {entry.study_id:03} / {entry.visit}{alias}"


class FinapresBrowser(QWidget):
    def __init__(self, owner, pages, editor, menu, header, landing):
        super().__init__()
        self.owner, self.pages, self.editor = owner, pages, editor
        self.index = None
        self.entries = ()
        self.active = None
        self._active_entries = ()
        self.rows = {}
        self._steps = ()
        pages.addWidget(self)
        self.browse_action = QAction("Browse recordings…", owner)
        self.browse_action.triggered.connect(self.choose_catalog)
        menu.insertAction(owner.workspaces.open_action, self.browse_action)
        self.prepare_action = QAction("Prepare LabChart review…", owner)
        self.prepare_action.triggered.connect(self.prepare_reviews)
        menu.insertAction(owner.workspaces.open_action, self.prepare_action)
        self.landing_button = QPushButton(self.browse_action.text())
        self.landing_button.clicked.connect(self.browse_action.trigger)
        self.landing_button.setToolTip("Open a LabChart catalog.json or a Finapres inventory.json")
        landing.addWidget(self.landing_button, alignment=Qt.AlignmentFlag.AlignCenter)
        QShortcut(QKeySequence("Ctrl+L"), owner, activated=self.toggle)

        self.nav = QWidget()
        bar = QHBoxLayout(self.nav)
        bar.setContentsMargins(0, 0, 0, 0)
        self.list_button = QPushButton("Nagrania")
        self.list_button.setToolTip("Wróć do listy nagrań (Ctrl+L)")
        self.list_button.clicked.connect(self.toggle)
        bar.addWidget(self.list_button)
        self.previous = QPushButton("‹ Poprzednia")
        self.next = QPushButton("Następna ›")
        for button, step, key in ((self.previous, -1, "Alt+Left"), (self.next, 1, "Alt+Right")):
            button.setShortcut(QKeySequence(key))
            button.clicked.connect(lambda checked=False, delta=step: self.step(delta))
            bar.addWidget(button)
        header.addWidget(self.nav)
        self.nav.hide()
        self.status = QLabel()
        owner.statusBar().addPermanentWidget(self.status)
        self.status.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 16, 22, 12)
        layout.setSpacing(12)
        top = QHBoxLayout()
        title = QLabel("Nagrania NOVA")
        title.setStyleSheet("font-size:21px; font-weight:600")
        top.addWidget(title, 1)
        self.back = QPushButton()
        self.back.clicked.connect(self.resume)
        top.addWidget(self.back)
        layout.addLayout(top)
        search = QHBoxLayout()
        self.query = QLineEdit()
        self.query.setClearButtonEnabled(True)
        self.query.setPlaceholderText("Wyszukaj ID badania, numer NOVA lub datę")
        search.addWidget(self.query, 1)
        self.group = QComboBox()
        search.addWidget(self.group)
        self.count = QLabel()
        search.addWidget(self.count)
        layout.addLayout(search)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "ID / zapis", "Początek pomiaru", "Warunki w E-Prime", "Segmenty", "Sygnały", "Grupa", "Wersja sesji",
            "Notatki",
        ])
        self.table.horizontalHeaderItem(_NOTES_COLUMN).setToolTip("Kliknij dwukrotnie w tej kolumnie, aby edytować notatki.")
        self.table.verticalHeader().hide()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setStyleSheet(
            "QTableWidget {alternate-background-color:#323538; selection-background-color:#155e6c;"
            "selection-color:white; gridline-color:#42474d}"
            "QTableWidget::item {padding:2px 6px}"
            "QTableWidget::item:selected {background:#155e6c; color:white}"
        )
        header_view = self.table.horizontalHeader()
        header_view.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for col in (3, 4):
            header_view.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.table, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setTextFormat(Qt.TextFormat.PlainText)
        self.note.setMinimumHeight(44)
        layout.addWidget(self.note)
        actions = QHBoxLayout()
        hint = QLabel("Zatwierdzone zmiany zapisują się w folderze Korekty. Pliki początkowe pozostają bez zmian.")
        hint.setWordWrap(True)
        actions.addWidget(hint, 1)
        self.open_button = QPushButton("Otwórz w trybie Finapres")
        self.open_button.setStyleSheet(
            "QPushButton:enabled {background:#007569; color:white; padding:8px 18px; font-weight:600}"
            "QPushButton:hover {background:#008579}"
        )
        actions.addWidget(self.open_button)
        layout.addLayout(actions)
        self.query.textChanged.connect(self.filter)
        self.group.currentIndexChanged.connect(self.filter)
        self.table.currentCellChanged.connect(self.describe)
        self.table.cellActivated.connect(self.open_selected)
        self.open_button.clicked.connect(self.open_selected)
        self.query.returnPressed.connect(self.open_selected)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self.resume)

    def prepare_reviews(self):
        """Create a fresh, block-based review using the standard background worker."""
        w = self.owner
        if w._job or w._opening_workspace:
            return
        folder = QFileDialog.getExistingDirectory(w, "Select a folder of .adicht recordings")
        if not folder:
            return
        source = Path(folder).resolve()
        if not source.name:
            return w._failed("Choose a folder containing the recordings.")
        target = source.with_name(source.name + " review")
        if (target / "catalog.json").exists() or (target / "notes").exists():
            return w._failed(
                f"The review folder already exists at {target}.\n"
                "Use Browse recordings… to open its catalog.json or choose another source folder."
            )

        def prepare():
            from nova_services.labchart_catalog import prepare_folder

            prepare_folder(source, target)
            return target / "catalog.json"

        def prepared(path):
            self.open_catalog(path)
            w.statusBar().showMessage(f"Review saved to {path}")

        w._run("Preparing LabChart recordings and full-minute summaries…", prepare, prepared)

    def choose_catalog(self):
        w = self.owner
        if w._job or w._opening_workspace:
            return
        settings = w.workspaces.recent.settings
        try:
            previous = find_catalog(saved=settings.value(_LAST_CATALOG, ""))
        except (RuntimeError, OSError, TypeError, ValueError):
            previous = None
        name, _ = QFileDialog.getOpenFileName(
            w, "Open recording catalog", str(previous or self.index or ""), _CATALOG_FILTER
        )
        if not name:
            return
        self.open_catalog(name)

    def open_catalog(self, name):
        w = self.owner
        settings = w.workspaces.recent.settings
        try:
            path = Path(name).resolve(strict=True)
            if path.name.casefold() == "catalog.json":
                path = published_labchart_catalog(path)
                _show_labchart(path)
            elif path.name.casefold() == "inventory.json":
                if not self.show_list(path):
                    return
            else:
                raise ValueError("Choose a LabChart catalog.json or a Finapres inventory.json.")
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError, ImportError) as exc:
            w._failed(f"Could not open recording catalog.\n{exc}")
            return
        try:
            settings.setValue(_LAST_CATALOG, str(path))
            settings.sync()
        except (RuntimeError, OSError, TypeError, ValueError):
            logger.warning("Could not remember the recording catalog.", exc_info=True)

    def toggle(self):
        if self.pages.currentWidget() is self:
            self.resume()
        else:
            self.show_list()

    def resume(self):
        if self.active and self.entries is not self._active_entries:
            # Returning without opening a row in another inventory must leave
            # previous/next and autosave attached to the original recording.
            self._catalog(self.active.path.parent.parent / "inventory.json", self._active_entries)
            self._navigation()
        self.pages.setCurrentWidget(self.editor)

    def lookup(self, path):
        """Resolve an original or a working copy without changing the open session."""
        if path.parent.name not in GROUPS:
            return None, ()
        if path in self.rows:
            return self.entries[self.rows[path]], self.entries
        index = find_catalog(path)
        if not index:
            return None, ()
        entries = self.entries if index == self.index else load_catalog(index)
        entry = next((e for e in entries if path in (e.path, e.review_path)), None)
        return entry, entries

    def _catalog(self, index, entries):
        if self.entries is entries:
            return
        self.index, self.entries = index, entries
        self.rows = {e.review_path: i for i, e in enumerate(entries)}
        with QSignalBlocker(self.query), QSignalBlocker(self.group):
            self.query.clear()
            self.group.clear()
            self.group.addItem(f"Wszystkie nagrania ({len(entries)})", "")
            for key, name in GROUPS.items():
                count = sum(e.group == key for e in entries)
                if count:
                    self.group.addItem(f"{name} ({count})", key)

    def show_list(self, path=None):
        w = self.owner
        if w._job or w._opening_workspace:
            return
        if self.active and (not w.workspaces.flush() or self.block_draft()):
            return
        index = path or self.index
        if not index:
            self.choose_catalog()
            return
        try:
            index = Path(index).resolve()
            if index != self.index:
                self._catalog(index, load_catalog(index))
        except (ValueError, OSError) as exc:
            w._failed(exc)
            return
        self.back.setText("Wróć do sesji" if w.session else "Wróć do Finapres")
        # A previous ID search must not hide a session reached with Next.
        if self.active and not self.active.matches(self.query.text()):
            with QSignalBlocker(self.query):
                self.query.clear()
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.entries))
            for i, e in enumerate(self.entries):
                segments, signals, version, notes = self._review_summary(e)
                preview = " ".join(notes.split())
                fields = (_label(e), e.start, e.order or "—", segments, signals, GROUPS[e.group], version, preview or "—")
                for j, value in enumerate(fields):
                    cell = QTableWidgetItem(str(value))
                    if j == _NOTES_COLUMN:
                        tip = escape(notes[:500]).replace("\n", "<br>") + ("…" if len(notes) > 500 else "")
                        cell.setToolTip(f"<qt>{tip}</qt>" if preview else "Kliknij dwukrotnie, aby dodać notatkę.")
                    else:
                        cell.setToolTip(e.notes or str(e.review_path))
                    if j in (3, 4):
                        cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    if j == 5 and e.group != "01_Sesje":
                        cell.setForeground(QColor("#ffd187"))
                    if j == 6 and version in ("Otwarta", "Kopia robocza"):
                        cell.setForeground(QColor("#82daca"))
                    if j == 6 and version in ("Błąd kopii", "Brak pliku"):
                        cell.setForeground(QColor("#ffac9f"))
                    self.table.setItem(i, j, cell)
        self.filter()
        self.pages.setCurrentWidget(self)
        self.query.setFocus()
        self.query.selectAll()
        return True

    def _review_summary(self, entry):
        if entry == self.active:
            return (len(self.owner.blocks.get_segments()), len(self.owner.checked_ids()), "Otwarta",
                    self.owner.session_notes.toPlainText())
        path = entry.review_path
        try:
            if path.resolve() != path or path.is_symlink():
                return "—", "—", "Błąd kopii", ""
            if not path.exists():
                return entry.segments, entry.signals, "Początkowa" if entry.path.is_file() else "Brak pliku", ""
            data = json.loads(path.read_bytes())
            if data["recording"]["session_key"] == entry.session:
                notes = data.get("session_notes", "")
                if isinstance(notes, str):
                    return len(data["blocks"]["segments"]), len(data["checked"]), "Kopia robocza", notes
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            pass
        return "—", "—", "Błąd kopii", ""

    def filter(self):
        group, query = self.group.currentData(), self.query.text()
        visible = []
        for row, entry in enumerate(self.entries):
            show = (not group or entry.group == group) and entry.matches(query)
            self.table.setRowHidden(row, not show)
            if show:
                visible.append(row)
        self.count.setText(f"Widoczne {len(visible)} / {len(self.entries)}")
        manager = self.owner.workspaces
        current = self.rows.get(manager.path or manager.recent.last_workspace_in(self.rows))
        row = current if current in visible else next(iter(visible), -1)
        self.table.setCurrentCell(row, 0)
        if row >= 0:
            self.table.scrollToItem(self.table.item(row, 0))
        self.describe()

    def describe(self):
        row = self.table.currentRow()
        valid = row >= 0 and not self.table.isRowHidden(row)
        self.open_button.setEnabled(valid)
        if not valid:
            self.note.setText("Brak pasujących nagrań. Zmień filtr lub numer ID.")
            return
        entry = self.entries[row]
        self.note.setText(entry.notes or entry.path.name)
        if self.table.currentColumn() == _NOTES_COLUMN:
            self.open_button.setText("Otwórz notatki")
        else:
            self.open_button.setText("Wróć do sesji" if self.active == entry else "Otwórz w trybie Finapres")

    def open_selected(self):
        if self.open_button.isEnabled() and self.table.currentRow() >= 0:
            entry = self.entries[self.table.currentRow()]
            notes = self.table.currentColumn() == _NOTES_COLUMN
            if entry == self.active:
                self._navigation()
                self.resume()
                if notes:
                    self.owner.show_session_notes()
            else:
                self.owner.workspaces.open(entry.review_path, show_notes=notes)

    def loaded(self, entry=None, entries=()):
        """Publish the new position only after validation and replay have succeeded."""
        self.active = entry
        self._active_entries = entries
        self.nav.setVisible(entry is not None)
        self.status.setVisible(entry is not None)
        self.owner.open_actions.setVisible(entry is None)
        if entry:
            self._catalog(entry.path.parent.parent / "inventory.json", entries)
            self._navigation()
        self.resume()

    def _navigation(self):
        # A search jumps to an ID. Previous/next stay in the chosen group.
        group = self.group.currentData()
        if group and group != self.active.group:
            self.group.setCurrentIndex(0)
            group = ""
        self._steps = tuple(e for e in self.entries if not group or e.group == group)
        pos = self._steps.index(self.active)
        self.owner.title.setText(f"{_label(self.active)}   ·   {pos + 1}/{len(self._steps)}   ·   {GROUPS[self.active.group]}")
        self.owner.title.setToolTip(f"{self.active.start}  ·  {GROUPS[self.active.group]}\n{self.active.notes}")
        for button, delta, key in ((self.previous, -1, "Alt+←"), (self.next, 1, "Alt+→")):
            dest = pos + delta
            available = 0 <= dest < len(self._steps)
            button.setEnabled(available)
            button.setToolTip(f"{_label(self._steps[dest])}  ({key})" if available else "Koniec listy")

    def step(self, delta):
        if self.active:
            pos = self._steps.index(self.active) + delta
            if 0 <= pos < len(self._steps):
                self.owner.workspaces.open(self._steps[pos].review_path)

    def block_draft(self):
        if not self.active:
            return False
        if self.owner.blocks.has_open_form():
            message = "Zatwierdź lub anuluj edycję segmentu albo wykluczenia przed opuszczeniem sesji."
        elif self.owner.review_tools.has_pending_selection():
            message = "Zastosuj lub wyczyść zaznaczenie na wykresie przed opuszczeniem sesji."
        else:
            return False
        self.resume()
        self.owner._failed(message)
        return True

    def save_status(self):
        if self.active:
            self.status.setText("Niezapisane zmiany" if self.owner.dirty else "Zapisano w folderze Korekty")
            self.status.setToolTip(str(self.active.review_path))
