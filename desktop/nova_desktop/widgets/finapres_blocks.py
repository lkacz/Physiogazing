"""Use the study segment editor on the native clock of one NOVA recording."""

import json
import math
import re
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from nova_desktop.tooltips import apply_tooltip
from nova_desktop.widgets.segment_editor_panel import SegmentEditorPanel
from nova_research.segmenting.parsing import (
    normalize_bins,
    normalize_json_segment_rows,
    offset_time_seconds,
)
from nova_services.finapres_preset import WHOLE_RECORDING, has_whole_recording_block
from nova_services.segment_schedule import load_segment_schedule
from nova_services.segment_source import (
    SegmentSourceConfig,
    nova_point_marker_events,
    resolve_source_segments,
)
from nova_services.segments import (
    SegmentDef,
    canonical_block_label,
    complete_bin_count,
    expand_bins,
)

_MAX_WINDOWS = 100_000


def _block(definition):
    return SegmentDef.create(
        definition["name"], definition["start_sec"], definition["stop_sec"],
        source=definition.get("source", "manual"), segment_id=definition.get("id"),
    )


class FinapresBlocks(SegmentEditorPanel):
    changed = Signal()
    draft_changed = Signal()
    _FULL_RECORDING_NAME = WHOLE_RECORDING
    _SOURCE_LABELS = tuple(
        (key, label) for key, label in SegmentEditorPanel._SOURCE_LABELS if key != "labchart_comments"
    )

    def __init__(self):
        super().__init__()
        self.session_key = ""
        self._session = None
        self._windows = None
        self._preset_bins = {}
        self.has_local_block_edits = False
        self._active_source = SegmentSourceConfig()
        self.set_include_block_means(True)
        self.segments_changed.connect(self._edited)
        self.user_exclusion_regions_changed.connect(lambda _: self.changed.emit())
        self.import_requested.connect(self.import_json)
        self.source_changed.connect(self._choose_source)
        apply_tooltip(self._btn_import, "Replace the blocks and bins with one recording's definitions from JSON.",
                      simple="Analysis exclusions and sample edits stay in place.")
        apply_tooltip(self._btn_clear, "Remove all blocks, bins and their notes.",
                      simple="The sample correction history cannot restore deleted blocks.")
        apply_tooltip(self._btn_add_exclusion,
                      "Exclude a time range from means for all checked signals or just the current signal.",
                      simple="The long means show the affected sample count in n_region_excluded.")
        apply_tooltip(self._btn_full_recording, "Replace all blocks with Whole recording.",
                      simple="The interval starts at zero and includes the last recorded sample.")

    def _edited(self, _):
        self.has_local_block_edits = True
        # A bin or note edit keeps the marker rule available for the next recording.
        keep_markers = False
        if self._active_source.source_type in {"nova_region_markers", "nova_point_markers"} and self._session:
            marker_blocks = resolve_source_segments(self._active_source, self._session)
            marker_bounds = {(s.name, s.start_sec, s.stop_sec) for s in marker_blocks}
            current_bounds = [
                (row["name"], row["start_sec"], row["stop_sec"]) for row in self.get_segments()
            ]
            keep_markers = bool(current_bounds) and marker_bounds.issuperset(current_bounds)
        if not keep_markers:
            self._select_source("manual")
        self._windows = None
        self.changed.emit()

    def source_config(self):
        return self._active_source

    def set_preset_blocks(self, definitions):
        self._preset_bins = {b["name"]: b["bins"] for b in definitions}
        self.set_project_segments([{"name": name} for name in self._preset_bins])

    def _on_add_clicked(self):
        # Ignore the automatic Whole recording block and other stops that
        # leave less than a second available for a new segment.
        end = self._total_duration
        if not math.isfinite(end) or end < 1:
            super()._on_add_clicked()
            return
        start = max((row["stop_sec"] for row in self._segments
                     if row["stop_sec"] <= end - 1), default=0.)
        self._show_edit_form({"name": "", "start_sec": start,
                              "stop_sec": min(end, offset_time_seconds(start, 300.))})

    def _discard_draft(self, kind):
        buttons = QMessageBox.StandardButton
        return QMessageBox.question(
            self, "Unsaved changes", f"Discard the open {kind} draft and start another?",
            buttons.Discard | buttons.Cancel, buttons.Cancel,
        ) == buttons.Discard

    def _show_exclusion_form(self, region=None, is_new=True, *, editing_index=-1):
        if self._exclusion_form is not None and not self._discard_draft("exclusion"):
            return
        super()._show_exclusion_form(region, is_new, editing_index=editing_index)
        self.draft_changed.emit()

    def _close_exclusion_form(self):
        if self._exclusion_form is not None:
            super()._close_exclusion_form()
            self.draft_changed.emit()

    def _close_edit_form(self):
        if self._edit_form is not None:
            super()._close_edit_form()
            self.draft_changed.emit()

    def _show_edit_form(self, segment=None, is_new=True, *, editing_index=-1):
        if self._edit_form is not None and not self._discard_draft("segment"):
            return
        super()._show_edit_form(segment, is_new, editing_index=editing_index)
        self.draft_changed.emit()
        if not is_new or not self._preset_bins:
            return
        form = self._edit_form
        previous_label = None
        previous_defaults = []

        def suggest_bins():
            nonlocal previous_label, previous_defaults
            label = canonical_block_label(form._name_edit.text())
            if label == previous_label:
                return
            previous_label = label
            if form._bin_list.get_bins() != previous_defaults:
                return  # Keep widths entered by the user.
            previous_defaults = self._preset_bins.get(label, [])
            for entry in list(form._bin_list._rows):
                form._bin_list._remove_row(entry["widget"])
            for width in previous_defaults:
                form._bin_list._add_row(width)

        form._name_edit.editingFinished.connect(suggest_bins)

    def _select_source(self, source):
        self._active_source = source if isinstance(source, SegmentSourceConfig) else SegmentSourceConfig(source_type=source)
        self.set_source_config(self._active_source)

    def set_segments(self, segment_defs):
        self._windows = None
        self.has_local_block_edits = True
        super().set_segments(segment_defs)
        self.changed.emit()

    def clear(self):
        self._windows = None
        super().clear()
        self.changed.emit()

    def set_session(self, session, end_time):
        super().clear()
        self._session = session
        self.session_key = session.session_key
        self.set_total_duration(end_time)
        markers = session.markers_df
        points = []
        if markers is not None and "Time(sec)" in markers:
            labels = markers["Label"].fillna("") if "Label" in markers else [""] * len(markers)
            points = [(float(t), str(label)) for t, label in zip(markers["Time(sec)"], labels)
                      if math.isfinite(t)]
        self.set_markers(points)
        available = ["manual"]
        if points and "Label" in markers and nova_point_marker_events(session, SegmentSourceConfig()):
            available.append("nova_point_markers")
        if session.segment_regions:
            available.append("nova_region_markers")
        self.set_available_sources(available)
        if session.segment_regions:
            self._select_source("nova_region_markers")
            self.set_segments(resolve_source_segments(self._active_source, session))
        else:
            self._select_source("manual")
            self.set_segments([SegmentDef.create(WHOLE_RECORDING, 0.0, end_time)])
        self.has_local_block_edits = False

    def _full_recording_definition(self, duration):
        # The Finapres duration already includes the last beat in [0, duration).
        whole = SegmentDef.create(WHOLE_RECORDING, 0.0, duration)
        widths = [w for w in self._preset_bins.get(WHOLE_RECORDING, ()) if complete_bin_count(whole, w)]
        return {**whole.to_dict(), "bins": widths}

    def exclusion_regions(self):
        return [dict(region) for region in self._user_exclusion_regions]

    def set_user_exclusion_regions(self, regions):
        super().set_user_exclusion_regions(regions)
        self.changed.emit()

    def block_notes(self):
        return {_block(d).id: d["notes"] for d in self.get_segments() if d.get("notes")}

    def windows(self):
        if self._windows is None:
            self._windows = self._expand(self.get_segments())
        return self._windows

    def poincare_segments(self):
        """Use parent blocks, ignoring the whole-recording fallback alongside narrower blocks."""
        rows = self.get_segments()
        if not rows:
            return ()
        self.windows()  # Apply the same validation as the segment bands.
        return tuple(_block(row) for row in rows
                     if len(rows) == 1 or not has_whole_recording_block([row], self._total_duration))

    @staticmethod
    def _expand(definitions):
        if not definitions:
            raise ValueError("Add a block to calculate means.")
        windows = []
        ids = set()
        window_bounds = set()
        for row, definition in enumerate(definitions, 1):
            try:
                parent = _block(definition)
                parent.validate()
                children = []
                remaining = _MAX_WINDOWS - len(windows) - 1
                limit = f"At most {_MAX_WINDOWS:,} blocks and bins can be shown at once."
                if remaining < 0:
                    raise ValueError(limit)
                for size in normalize_bins(bins_val=definition.get("bins", [])):
                    count = complete_bin_count(parent, size)
                    if count > remaining:
                        raise ValueError(f"{limit} Increase the bin size or shorten the block.")
                    if not count:
                        raise ValueError(f"The {size:g} s bin must be at least one second and fit inside the block.")
                    children.extend(expand_bins(parent, [size]))
                    remaining -= count
                for window in (parent, *children):
                    identity = (window.name, window.start_sec, window.stop_sec)
                    if window.id in ids or identity in window_bounds:
                        raise ValueError(f"Repeated block or bin '{window.name}' with the same times. Rename one block.")
                    ids.add(window.id)
                    window_bounds.add(identity)
                    windows.append(window)
            except ValueError as exc:
                raise ValueError(f"Block {row}: {exc}") from exc
        return tuple(windows)

    def import_json(self):
        path, _ = QFileDialog.getOpenFileName(self, "Replace blocks from JSON", "", "Segments (*.json)")
        if path:
            try:
                data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                rows, warnings, errors = normalize_json_segment_rows(data)
                if errors or not rows:
                    raise ValueError("\n".join(errors) or "The file contains no blocks.")
                keys = list(dict.fromkeys(r["source_id"] for r in rows))
                key = self.session_key
                if key not in keys:
                    matches = [k for k in keys if re.fullmatch(rf"Participant_.+_Session_{re.escape(key)}", k)]
                    if len(matches) == 1:
                        key = matches[0]
                    else:
                        key, ok = QInputDialog.getItem(
                            self, "Select block definitions",
                            f"Use blocks from which entry for {self.session_key}?", keys,
                            keys.index(matches[0]) if matches else 0, False,
                        )
                        if not ok:
                            return
                definitions = [
                    {"name": r["name"], "start_sec": r["start_sec"], "stop_sec": r["stop_sec"],
                     "bins": r["bins"], "source": "json_import"}
                    for r in rows if r["source_id"] == key
                ]
                config = SegmentSourceConfig(source_type="json", json_path=path)
                if not self._install_definitions(config, definitions, confirm_replace=True):
                    return
                if warnings:
                    QMessageBox.information(self, "Segment import notes", "\n".join(warnings))
            except (OSError, ValueError, OverflowError) as exc:
                QMessageBox.warning(self, "Could not import blocks", str(exc))

    def _install_definitions(self, source, definitions, *, confirm_replace=False):
        windows = self._expand(definitions) if definitions else None
        if confirm_replace and (self._edit_form is not None or (self._segments and self.has_local_block_edits)):
            buttons = QMessageBox.StandardButton
            message = "Replace the current blocks, bins and notes?"
            if self._edit_form is not None:
                message += " This also discards the open segment draft."
            choice = QMessageBox.question(
                self, "Replace analysis segments", message + " Analysis exclusions and sample edits will be kept.",
                buttons.Yes | buttons.No, buttons.No,
            )
            if choice != buttons.Yes:
                return False
        self._select_source(source)
        super().set_segments(definitions)
        self._windows = windows
        if confirm_replace:
            self.has_local_block_edits = False
        self.changed.emit()
        return True

    def _choose_source(self, config):
        # A cancelled chooser or invalid file must keep the previous source
        # label and its definitions together.
        self.set_source_config(self._active_source)
        source = config.source_type
        if source == "manual":
            self._select_source(source)
            return
        if source == "json":
            self.import_json()
            return
        if self._session is None:
            return
        try:
            if source == "schedule":
                path, _ = QFileDialog.getOpenFileName(self, "Open segment schedule", "", "Schedule (*.json)")
                if not path:
                    return
                schedule = load_segment_schedule(path)
                if not isinstance(schedule.source_delays, dict) or any(
                    float(delay) != 0.0 for delay in schedule.source_delays.values()
                ):
                    raise ValueError(
                        "This schedule has source delays. Open it in the study workspace "
                        "to align the recording clocks before calculating means."
                    )
                config = SegmentSourceConfig(source_type=source, schedule_name=path)
                segments = schedule.segments
            else:
                # The shared editor has already collected the point-marker strategy.
                segments = resolve_source_segments(config, self._session)
            if not segments:
                raise ValueError("This source contains no usable analysis segments.")
            if source == "nova_point_markers" and config.marker_pair_pattern == "consecutive":
                events = nova_point_marker_events(self._session, config)
                unused = len(events) - 2 * len(segments)
                if unused:
                    buttons = QMessageBox.StandardButton
                    reply = QMessageBox.question(
                        self, "Unpaired point markers",
                        f"Pairing would use {len(events) - unused} of {len(events)} point markers. "
                        "A missing partner or an end at or before the start can change the intervals. "
                        "Use only the complete pairs?",
                        buttons.Yes | buttons.No, buttons.No,
                    )
                    if reply != buttons.Yes:
                        return
            self._install_definitions(config, [seg.to_dict() for seg in segments], confirm_replace=True)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
            QMessageBox.warning(self, "Could not load segment source", str(exc))
