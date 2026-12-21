"""Recent Finapres workspaces, recording folders and explicit file selections."""

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from PySide6.QtCore import Qt

from nova_desktop.widgets.welcome_screen import recent_study_entries

_KEY = "finapres/recent_files"
_LIMIT = 12
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Entry:
    paths: tuple[str, ...]
    workspace: bool
    autosave: bool = False

    @property
    def key(self):
        # A selection opened in another order is still the same recording.
        return self.workspace, frozenset(Path(path) for path in self.paths)


def _read_entries(settings):
    try:
        rows = json.loads(settings.value(_KEY, "[]"))
    except (ValueError, TypeError, RecursionError, RuntimeError, OSError):
        return []
    entries = []
    if not isinstance(rows, list):
        return entries
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        paths = row.get("paths")
        workspace = row.get("workspace")
        if (not isinstance(workspace, bool) or not isinstance(paths, list) or not paths
                or (workspace and len(paths) != 1)
                or not all(isinstance(p, str) and "\0" not in p and Path(p).is_absolute() for p in paths)):
            continue
        entry = _Entry(tuple(paths), workspace, workspace and row.get("autosave") is True)
        if entry.key not in seen:
            entries.append(entry)
            seen.add(entry.key)
        if len(entries) == _LIMIT:
            break
    return entries


class RecentFiles:
    def __init__(self, window, file_menu, settings):
        self.window = window
        self.settings = settings
        self.menu = file_menu.addMenu("Recent files")
        self.menu.setToolTipsVisible(True)
        self._entries = _read_entries(settings)
        self._rebuild()

    def record_workspace(self, path, autosave: bool):
        self._record(_Entry((os.path.abspath(path),), True, autosave))

    def autosave_enabled(self, path) -> bool:
        target = Path(os.path.abspath(path))
        return any(e.workspace and e.autosave and Path(e.paths[0]) == target for e in self._entries)

    def last_workspace_in(self, paths):
        for entry in self._entries:
            if entry.workspace and Path(entry.paths[0]) in paths:
                return Path(entry.paths[0])
        return None

    def record_sources(self, paths):
        if paths:
            self._record(_Entry(tuple(os.path.abspath(p) for p in paths), False))

    def _record(self, entry):
        if self._entries and self._entries[0] == entry:
            return
        self._entries = [entry, *(e for e in self._entries if e.key != entry.key)][:_LIMIT]
        self._save()

    def _clear(self):
        self._entries.clear()
        self._save()

    def _save(self):
        try:
            self.settings.setValue(_KEY, json.dumps([asdict(e) for e in self._entries]))
            self.settings.sync()
        except (RuntimeError, OSError, TypeError, ValueError):
            logger.warning("Could not save the recent Finapres files list.", exc_info=True)
        self._rebuild()

    def _rebuild(self):
        self.menu.clear()
        if not self._entries:
            self.menu.addAction("No recent files").setEnabled(False)
            return
        paths = [p for e in self._entries for p in e.paths]
        names = {Path(p): label for p, label in recent_study_entries(paths)}
        metrics = self.menu.fontMetrics()
        for entry in self._entries:
            count = len(entry.paths)
            kind = "Workspace" if entry.workspace else "Recording" if count == 1 else f"{count} files"
            label = ", ".join(names[Path(p)] for p in entry.paths)
            label = metrics.elidedText(label, Qt.TextElideMode.ElideMiddle, 72 * metrics.averageCharWidth())
            action = self.menu.addAction(f"{kind} · {label}".replace("&", "&&"))
            action.setToolTip("\n".join(entry.paths))
            action.setStatusTip(" · ".join(entry.paths))
            action.triggered.connect(lambda checked=False, paths=entry.paths: self.window.load_paths(list(paths)))
        self.menu.addSeparator()
        clear = self.menu.addAction("Clear recent files", self._clear)
        clear.setStatusTip("Remove entries from this list. Your files stay on disk.")
