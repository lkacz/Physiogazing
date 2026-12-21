"""File menu, save prompts and autosave for the Finapres window."""

import hashlib
import re
from functools import partial
from pathlib import Path

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QFileDialog, QMessageBox

from nova_desktop.finapres_recent import RecentFiles
from nova_desktop.finapres_workspace import SUFFIX, read_catalog_review, read_workspace, write_workspace
from nova_services.app_metadata import APP_WINDOW_TITLE

_FILTER = f"Physiogazing Finapres workspace (*{SUFFIX})"


class FinapresWorkspaces:
    def __init__(self, window, menu, settings=None):
        self.window = window
        self.path = self._digest = None
        self._session = None
        self._pending_view = False
        self.timer = QTimer(window)
        self.timer.setInterval(2000)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._autosave)

        self.open_action = menu.addAction("Open workspace…", self.choose)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.recent = RecentFiles(window, menu, settings if settings is not None else QSettings())
        menu.addSeparator()
        self.save_action = menu.addAction("Save workspace", self.save)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_as_action = menu.addAction("Save workspace as…", self.save_as)
        self.save_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.autosave_action = menu.addAction("Autosave workspace")
        self.autosave_action.setCheckable(True)
        self.autosave_action.setToolTip(
            "Save committed changes to this workspace automatically. Keep the original recording files in place."
        )
        self.autosave_action.triggered.connect(self._toggle_autosave)
        self._enable(False)
        menu.addSeparator()

    def _enable(self, available):
        for action in (self.save_action, self.save_as_action, self.autosave_action):
            action.setEnabled(available)

    def watch(self):
        w = self.window
        w.participant.textChanged.connect(self.changed)
        w.session_notes.textChanged.connect(self.changed)
        w.save_session_csvs.toggled.connect(self.changed)
        w.blocks.source_changed.connect(self.changed)
        # A change in review position belongs in the next snapshot, but should
        # never prompt the user just for panning around a recording.
        for signal in (
            w.signals.currentRowChanged, w.sample.valueChanged, w.tabs.currentChanged,
            w.workspace.splitterMoved, w.poincare.parentWidget().splitterMoved, w.poincare.segments_only.toggled,
            w.trace_tools.layer_changed, w.plot.getViewBox().sigRangeChanged,
        ):
            signal.connect(self.view_changed)
        for menu in (w.view_menu, w.trace_tools.time_format.parent()):
            for action in menu.actions():
                if action.isCheckable():
                    action.toggled.connect(self.view_changed)

    def open(self, path, *, show_notes=False):
        w = self.window
        if w._can_leave():
            path = Path(path).absolute()
            try:
                entry, catalog = w.browser.lookup(path)
            except (OSError, ValueError) as exc:
                w._failed(exc)
                return None
            if entry:
                path = entry.review_path
            load = partial(read_catalog_review, entry) if entry else partial(read_workspace, path)

            def loaded(state):
                w._loaded(state.recording.raw_session, workspace=state, path=path,
                          catalog_entry=entry, catalog=catalog)
                if show_notes:
                    w.show_session_notes()

            w._run("Opening workspace and verifying recording files…", load, loaded)
            return w._job
        return None

    def choose(self):
        filename, _ = QFileDialog.getOpenFileName(self.window, "Open Finapres workspace", "", _FILTER)
        if filename:
            self.open(filename)

    def loaded(self, *, sources, path, workspace):
        """Only detach the previous path once the new recording has loaded."""
        self.timer.stop()
        self._session = self.window.raw_session
        self.path = path
        self._digest = workspace.digest if workspace else None
        self.window.dirty = False
        self._pending_view = False
        self._enable(True)
        enabled = self.window.browser.active is not None or (path is not None and self.recent.autosave_enabled(path))
        self.autosave_action.setChecked(enabled)
        if workspace:
            self.recent.record_workspace(path, enabled)
            self.window.statusBar().showMessage(f"Opened workspace {path.name}")
        elif sources:
            self.recent.record_sources(sources)
        self._title()

    def _title(self):
        self.window.browser.save_status()
        name = self.path.name if self.path else "Finapres session"
        self.window.setWindowTitle(f"{APP_WINDOW_TITLE} · {name}{' *' if self.window.dirty else ''}")
        self.save_action.setToolTip(f"Save changes to {self.path}" if self.path else
                                    "Save this review and link it to the original recording files.")

    def changed(self, *_):
        if self._session is None or self._session is not self.window.raw_session:
            return
        if not self.window.dirty:
            self.window.dirty = True
            self._title()
        self.view_changed()

    def view_changed(self, *_):
        if self.path and self._session is self.window.raw_session and self.autosave_action.isChecked():
            self._pending_view = True
            if not self.timer.isActive():
                self.timer.start()

    def _toggle_autosave(self, enabled):
        self.timer.stop()
        if enabled and (self.path is None or self.window.dirty):
            if not self.save():
                self.autosave_action.setChecked(False)
            return
        if self.path:
            self.recent.record_workspace(self.path, enabled)
            self.window.statusBar().showMessage(f"Autosave {'on' if enabled else 'off'} for {self.path.name}.")

    def _autosave(self):
        if self.window._job or self.window._opening_workspace:
            self.timer.start()
        else:
            self.flush()

    def flush(self):
        """Also called before close and before switching recordings."""
        self.timer.stop()
        if not (self.path and self.autosave_action.isChecked() and (self.window.dirty or self._pending_view)):
            return True
        return self._write(self.path, self._digest, automatic=True)

    def _ready(self):
        w = self.window
        if w._job or w._opening_workspace or w.session is None:
            return False
        if w.blocks.has_open_form() or w.review_tools.has_pending_selection():
            w._failed("Finish the open form or apply or clear the trace selection before saving the workspace.")
            return False
        return True

    def save(self):
        if not self.path:
            return self.save_as()
        return self._ready() and self._write(self.path, self._digest)

    def save_as(self):
        if not self._ready():
            return False
        # A nested file dialog runs the Qt event loop. Do not autosave the
        # original while the user is trying to branch into a separate file.
        pending = self.timer.isActive()
        self.timer.stop()
        try:
            return self._choose_destination()
        finally:
            if pending and (self.window.dirty or self._pending_view):
                self.timer.start()

    def _choose_destination(self):
        w = self.window
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", w.session.session_key).strip(" .")
        filename, _ = QFileDialog.getSaveFileName(
            w, "Save Finapres workspace", str(self.path or f"{label or 'Finapres'}{SUFFIX}"), _FILTER,
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if not filename:
            return False
        path = Path(filename).absolute()
        if path.suffix.lower() != SUFFIX:
            path = Path(f"{path}{SUFFIX}")
        if self.window.browser.active and any(
            path == e.path or (path == e.review_path and path != self.path)
            for e in self.window.browser.entries
        ):
            w._failed("Wybierz osobny plik poza nagraniami z katalogu.")
            return False
        expected = None
        if path.exists():
            try:
                expected = hashlib.sha256(path.read_bytes()).digest()
            except OSError as exc:
                w._failed(exc)
                return False
            buttons = QMessageBox.StandardButton
            if QMessageBox.question(w, "Replace workspace?", f"Replace the existing workspace at {path}?",
                                    buttons.Yes | buttons.Cancel, buttons.Cancel) != buttons.Yes:
                return False
        return self._write(path, expected)

    def _write(self, path, expected, *, automatic=False):
        self.timer.stop()
        try:
            digest = write_workspace(self.window, path, expected_digest=expected)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            if automatic:
                self.autosave_action.setChecked(False)
                self.recent.record_workspace(path, False)
                self.window.browser.resume()
            message = "Autosave stopped" if automatic else "Could not save workspace"
            self.window._failed(f"{message}. Your review is still open.\n{exc}")
            return False
        if path != self.path and self.window.browser.active:
            self.window.browser.loaded()
            self.window.title.setText(self.window.session.session_key)
        self.path, self._digest = path, digest
        self._pending_view = False
        self.window.dirty = False
        self._title()
        if not automatic:
            self.recent.record_workspace(path, self.autosave_action.isChecked())
        self.window.statusBar().showMessage(f"{'Autosaved' if automatic else 'Saved'} workspace {path.name}")
        return True
