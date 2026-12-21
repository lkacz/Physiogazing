"""Use the same portable Finapres settings from the session or study workspace."""

import math
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QMessageBox

from nova_services.finapres_preset import (
    MARKER_SOURCES,
    WHOLE_RECORDING,
    create_finapres_preset,
    has_whole_recording_block,
    is_whole_recording_preset,
    read_finapres_preset,
    resolve_preset_blocks,
    write_finapres_preset,
)
from nova_services.finapres_processing import finapres_signal_unit
from nova_services.segments import SegmentDef, canonical_block_label, complete_bin_count

_FILTER = "Finapres preset (*.finapres-preset.json)"


def _save_dialog(parent, session, checked, settings, editor, source, csv_layout):
    if editor.has_open_form():
        raise ValueError("Save or cancel the open segment form before saving the preset.")
    rows = editor.get_segments()
    fixed = False
    if (not source or source.source_type not in MARKER_SOURCES) and any(
        row["name"] != WHOLE_RECORDING for row in rows
    ):
        options = ["Match labels in each recording", "Reuse these fixed times in unmarked recordings"]
        choice, accepted = QInputDialog.getItem(
            parent, "Preset block timing", "How should later recordings obtain their block boundaries?",
            options, 0, False,
        )
        if not accepted:
            return None
        fixed = choice == options[1]
    preset = create_finapres_preset(session, checked, settings, rows, source, fixed=fixed, csv_layout=csv_layout)
    path, _ = QFileDialog.getSaveFileName(
        parent, "Save Finapres preset", "Protocol.finapres-preset.json", _FILTER,
        options=QFileDialog.Option.DontConfirmOverwrite,
    )
    if not path:
        return None
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".finapres-preset.json")
    if path.exists() and QMessageBox.question(
        parent, "Replace Finapres preset", f"Replace the existing preset {path.name}?",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel,
    ) != QMessageBox.StandardButton.Yes:
        return None
    write_finapres_preset(path, preset)
    return path, preset


def study_finapres_settings(state, checked):
    """Translate a shared supported detection profile into the simple controls."""
    settings = None
    for key in checked:
        config = state.get_signal_settings(key, strict=True)
        if (config["method"] != "mad" or config["filter"] != "none" or config["window_unit"] != "time"
                or config.get("use_detrend") or config["interpolation"] not in {"none", "linear"}):
            raise ValueError(f"{key} uses a profile outside the simple Finapres controls. "
                             "Select MAD on a time window with no prefilter and linear or disabled fill.")
        filling = config["interpolation"] == "linear"
        translated = {"window_sec": config["window"], "threshold": config["threshold"],
                      "max_gap_sec": config["max_gap_sec"] if filling else 0,
                      "max_gap_beats": config["max_gap_beats"] if filling else 0}
        if settings is not None and settings != translated:
            raise ValueError("The selected channels have different detection settings. "
                             "Choose channels with one shared MAD and fill configuration for this preset.")
        settings = translated
    if not settings:
        raise ValueError("Select at least one Finapres signal to save a preset.")
    return settings


def save_study_finapres_preset(window):
    from nova_services.study_service import get_recording

    state = window._state
    rec = get_recording(window._study, state.active_recording) if window._study and state.active_recording else None
    try:
        if not rec or rec.format != "finapres_csv" or state.native_session_signals is None:
            raise ValueError("Open a Finapres recording in the study to save its processing preset.")
        if state.segment_processing_config.enabled:
            raise ValueError("The study uses segment-local processing. A simple Finapres preset requires "
                             "recording-wide MAD and fill settings.")
        if state.segment_source_config and any(state.segment_source_config.source_delays.values()):
            raise ValueError("The recording uses source time offsets. The simple Finapres view uses native clocks.")
        checked = state.selected_signals
        result = _save_dialog(window, state.native_session_signals, checked, study_finapres_settings(state, checked),
                              window._segment_editor_panel, state.segment_source_config, "both")
        if result:
            window.statusBar().showMessage(f"Saved Finapres preset to {result[0]}.")
    except (ValueError, OSError) as exc:
        QMessageBox.warning(window, "Finapres preset", str(exc))


class FinapresPresets:
    def __init__(self, window, file_menu):
        self.window = window
        self.path = None
        self.preset = None
        self._apply_error = ""
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.hide()
        self.menu = file_menu.addMenu("Session preset")
        self.save_action = self.menu.addAction("Save preset…", self.save)
        self.menu.addAction("Load preset…", self.load)
        self.reapply = self.menu.addAction("Reapply to current recording", self.apply_current)
        self.stop = self.menu.addAction("Stop using preset", self.clear)
        self.update_actions()

    def update_actions(self):
        self.save_action.setEnabled(self.window.session is not None)
        self.reapply.setEnabled(self.preset is not None and self.window.session is not None)
        self.stop.setEnabled(self.preset is not None)
        self.menu.setTitle(f"Session preset · {self.path.name}" if self.path else "Session preset")

    def clear(self):
        self.path = self.preset = None
        self._apply_error = ""
        self.window.blocks.set_preset_blocks([])
        self.window.workspaces.changed()
        self.update_actions()
        self.window._update_controls()
        self.window.statusBar().showMessage("Automatic preset application is off.")

    def update_notice(self):
        """Return the export blocker, while keeping partial matches visible in the sidebar."""
        w = self.window
        problems = []
        blocker = self._apply_error
        if self.preset and w.session is not None:
            expected = {b["name"]: b["bins"] for b in self.preset["blocks"]}
            rows = w.blocks.get_segments()
            local = {canonical_block_label(row["name"]) for row in rows}
            missing = expected.keys() - local
            if missing:
                problems.append("Preset blocks missing: " + ", ".join(sorted(missing)) + ".")
            if not blocker and expected and expected.keys().isdisjoint(local):
                blocker = "Define or import this recording’s matching labeled blocks, or stop using the preset."
            if blocker:
                problems.append(blocker)
            for row in rows:
                name = canonical_block_label(row["name"])
                widths = expected.get(name)
                if widths:
                    parent = SegmentDef.create(name, row["start_sec"], row["stop_sec"])
                    too_long = [f"{width:g} s" for width in widths
                                if math.isfinite(parent.duration_sec) and not complete_bin_count(parent, width)]
                    if too_long:
                        problems.append(f"Preset bins too long for {name}: {', '.join(too_long)}.")
            for key, unit in self.preset["signals"].items():
                signal = w.session.signals.get(key)
                if signal is None or finapres_signal_unit(signal) != unit:
                    problems.append(f"Preset signal unavailable: {key} ({unit}).")
        self.details.setText(" ".join(problems))
        self.details.setVisible(bool(problems))
        return blocker

    def save(self):
        w = self.window
        try:
            # Validate the current block and bin configuration before templating it.
            if w.blocks.get_segments():
                w.blocks.windows()
            result = _save_dialog(w, w.session, w.checked_ids(), w._settings(), w.blocks,
                                  w.blocks.source_config(), w.session_csv_layout)
            if result:
                self.path, self.preset = result
                self._apply_error = ""
                w.blocks.set_preset_blocks(self.preset["blocks"])
                w.workspaces.changed()
                self.update_actions()
                w._update_controls()
                w.statusBar().showMessage(f"Saved {self.path.name}. It will apply to the next recording.")
        except (ValueError, OSError) as exc:
            w._failed(exc)

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self.window, "Load Finapres preset", "", _FILTER + ";;JSON (*.json)")
        if not path:
            return
        try:
            preset = read_finapres_preset(path)
            self.activate(Path(path), preset)
        except (ValueError, OSError) as exc:
            self.window._failed(exc)

    def activate(self, path, preset, *, new_session=False):
        w = self.window
        notes = []
        if w.session is not None:
            if w.blocks.has_open_form():
                raise ValueError("Save or cancel the open segment form before applying a preset.")
            local = w.blocks.get_segments()
            source = w.blocks.source_config()
            duration = w.blocks._total_duration
            replace_local = False
            if not new_session and is_whole_recording_preset(preset) and local:
                if has_whole_recording_block(local, duration):
                    replace_local = (w.blocks.has_local_block_edits
                                     and local[0].get("bins", []) != preset["blocks"][0]["bins"])
                else:
                    replace_local = w.blocks.has_local_block_edits or source.source_type not in MARKER_SOURCES
            if replace_local:
                choice = QMessageBox.question(
                    w, "Use the whole recording?",
                    "Replace the current blocks, bins and notes with the Whole recording preset? "
                    "Sample corrections and analysis exclusions will be kept. "
                    "Choose No to keep the current setup.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
                )
                if choice != QMessageBox.StandardButton.Yes:
                    return
            source, rows, notes = resolve_preset_blocks(
                preset, w.session, local, source, duration,
                new_session=new_session, replace_local=replace_local,
            )
            # This validates all local intervals and bin limits before changing any controls.
            w.blocks._install_definitions(source, rows)
            with QSignalBlocker(w.signals):
                matched = set()
                for index in range(w.signals.count()):
                    item = w.signals.item(index)
                    key = item.data(Qt.ItemDataRole.UserRole)
                    if key in preset["signals"] and preset["signals"][key] == finapres_signal_unit(w.session.signals[key]):
                        matched.add(key)
                        item.setCheckState(Qt.CheckState.Checked)
                    else:
                        item.setCheckState(Qt.CheckState.Unchecked)
                w.signals.sortItems()
                if matched and w._current_id() not in matched:
                    w.signals.setCurrentRow(0)
            missing = preset["signals"].keys() - matched
            if missing:
                notes.append("Unavailable signals or units: " + ", ".join(sorted(missing)) + ".")
            for key, value in preset["settings"].items():
                with QSignalBlocker(w.fields[key]):
                    w.fields[key].setValue(value)
            w.set_session_csv_layout(preset.get("csv_layout", "both"))
            w._signal_changed()
            w.dirty = not new_session
        self.path, self.preset = path, preset
        self._apply_error = ""
        w.blocks.set_preset_blocks(preset["blocks"])
        self.update_actions()
        w._update_controls()
        message = f"Applied {path.name}." if w.session is not None else f"{path.name} will apply when a recording opens."
        w.statusBar().showMessage(" ".join([message, *notes]))

    def apply_current(self, *, new_session=False):
        if self.preset:
            try:
                self.activate(self.path, self.preset, new_session=new_session)
            except ValueError as exc:
                if new_session:
                    self._apply_error = f"Preset could not be applied. Fix its blocks and reapply, or stop using it. {exc}"
                    self.window._update_controls()
                self.window._failed(exc)
        self.update_actions()
