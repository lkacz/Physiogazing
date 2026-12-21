"""Reopenable, source-linked snapshots for the single-recording window."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QIODevice, QSaveFile, QSignalBlocker, Qt

from nova_desktop.finapres_workspace_blocks import WorkspaceBlocks, capture_blocks, prepare_blocks, restore_blocks
from nova_desktop.finapres_workspace_data import (
    RestoredRecording,
    capture_recording,
    restore_recording,
    validate_settings,
)
from nova_desktop.finapres_workspace_view import capture_view, restore_view
from nova_services.app_metadata import APP_VERSION
from nova_services.finapres_processing import is_finapres_measurement

SUFFIX = ".nova-workspace"
_FORMAT = "supernova.finapres-workspace"
_LAYOUTS = ("both", "wide", "long")


@dataclass
class Workspace:
    recording: RestoredRecording
    blocks: WorkspaceBlocks
    checked: list[str]
    settings: dict
    export: dict
    view: dict
    digest: bytes
    session_notes: str = ""


def _snapshot(window):
    return {
        "format": _FORMAT,
        "version": 1,
        "app_version": APP_VERSION,
        "recording": capture_recording(
            window.raw_session, window.session, window.edits,
            window._undo, window._redo, window.unexported_edits,
        ),
        "checked": window.checked_ids(),
        "session_notes": window.session_notes.toPlainText(),
        "settings": window._settings(),
        "blocks": capture_blocks(window),
        "export": {
            "project": str(window.project_path.absolute()) if window.project_path else None,
            "project_layout": window.project_layout,
            "session_layout": window.session_csv_layout,
            "save_session_csvs": window.save_session_csvs.isChecked(),
            "participant": window.participant.text(),
            "shown_participant": window._shown_participant,
        },
        "view": capture_view(window),
    }


def write_workspace(window, path: Path, *, expected_digest: bytes | None) -> bytes:
    """Replace only the version we opened or explicitly agreed to replace."""
    data = json.dumps(_snapshot(window), ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")
    return _write_bytes(path, data, expected_digest=expected_digest)


def _write_bytes(path, data, *, expected_digest):
    if path.suffix.lower() != SUFFIX or path.is_symlink():
        raise ValueError(f"Choose a regular {SUFFIX} file.")
    digest = hashlib.sha256(data).digest()
    if expected_digest == digest and path.is_file() and hashlib.sha256(path.read_bytes()).digest() == digest:
        return digest
    target = QSaveFile(str(path))
    target.setDirectWriteFallback(False)
    if not target.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(target.errorString())
    try:
        if target.write(data) != len(data):
            raise OSError(target.errorString())
        current = hashlib.sha256(path.read_bytes()).digest() if path.exists() else None
        if current != expected_digest:
            raise ValueError("This workspace changed on disk. Use Save workspace as… to keep a separate copy.")
        if not target.commit():
            raise OSError(target.errorString())
    except Exception:
        target.cancelWriting()
        raise
    return digest


def read_catalog_review(entry) -> Workspace:
    """Keep the original catalog workspace and its audit hash intact, even on first review."""
    path = entry.review_path
    if path.resolve() != path or path.is_symlink():
        raise ValueError(f"Nieprawidłowa ścieżka kopii roboczej {path}.")
    source = path if path.exists() else entry.path
    state = read_workspace(source)
    if state.recording.raw_session.session_key != entry.session:
        raise ValueError(f"Nagranie w pliku {source.name} nie pasuje do katalogu.")
    if source != path:
        data = source.read_bytes()
        if hashlib.sha256(data).digest() != state.digest:
            raise ValueError(f"Plik {source.name} zmienił się podczas otwierania.")
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_bytes(path, data, expected_digest=None)
    return state


def _validate_export(export):
    if not isinstance(export, dict) or (
        export.get("project_layout") not in _LAYOUTS or export.get("session_layout") not in _LAYOUTS
        or not isinstance(export.get("save_session_csvs"), bool)
        or not all(isinstance(export.get(key), str) for key in ("participant", "shown_participant"))
    ):
        raise ValueError("Invalid workspace export settings.")
    project = export["project"]
    if project is not None and (
        not isinstance(project, str) or "\0" in project or not Path(project).is_absolute()
        or Path(project).suffix.lower() not in (".xlsx", ".csv")
    ):
        raise ValueError("Invalid workspace project file.")


def read_workspace(path: Path) -> Workspace:
    """Validate and replay on the loading worker before replacing the live review."""
    if path.suffix.lower() != SUFFIX:
        raise ValueError(f"Choose a {SUFFIX} file.")
    data = path.read_bytes()
    try:
        payload = json.loads(data)
        if (not isinstance(payload, dict) or payload.get("format") != _FORMAT
                or type(payload.get("version")) is not int or payload["version"] != 1):
            raise ValueError("Choose a supported Physiogazing Finapres workspace (version 1).")
        validate_settings(payload["settings"])
        _validate_export(payload["export"])
        session_notes = payload.get("session_notes", "")
        if not isinstance(session_notes, str):
            raise ValueError("Invalid Finapres session notes.")
        recording = restore_recording(payload["recording"])
        raw = recording.raw_session
        checked = payload["checked"]
        keys = {k for k, s in raw.signals.items() if is_finapres_measurement(s) and len(s.x_time_sec)}
        if (not keys or not isinstance(checked, list) or not all(isinstance(k, str) and k in keys for k in checked)
                or len(set(checked)) != len(checked)):
            raise ValueError("The saved signal selection does not match this recording.")
        blocks = prepare_blocks(payload["blocks"], raw)
        view = payload.get("view")
        return Workspace(recording, blocks, checked, payload["settings"], payload["export"],
                         view if isinstance(view, dict) else {}, hashlib.sha256(data).digest(), session_notes)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid or incomplete Finapres workspace: {path.name}.") from exc


def apply_workspace(window, workspace: Workspace):
    """Install a prepared review on top of its freshly loaded raw session."""
    recording = workspace.recording
    window.session.signals.update(recording.signals)
    window.edits = recording.edits
    window._undo = recording.undo
    window._redo = recording.redo
    window.unexported_edits = recording.unexported_edits
    with QSignalBlocker(window.signals):
        for i in range(window.signals.count()):
            item = window.signals.item(i)
            checked = item.data(Qt.ItemDataRole.UserRole) in workspace.checked
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        window.signals.sortItems()
    for key, value in workspace.settings.items():
        with QSignalBlocker(window.fields[key]):
            window.fields[key].setValue(value)
    export = workspace.export
    window._set_project(Path(export["project"]) if export["project"] else None, export["project_layout"])
    window._shown_participant = export["shown_participant"]
    window.participant.setText(export["participant"])
    window.set_session_csv_layout(export["session_layout"])
    window.save_session_csvs.setChecked(export["save_session_csvs"])
    restore_blocks(window, workspace.blocks)
    window._blocks_changed()
    restore_view(window, workspace.view)
