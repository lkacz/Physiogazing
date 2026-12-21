"""
RecordingPanel — tree-based recording browser with review status.

Displays the study hierarchy (group / participant / session / recording) built
from the study model.  Each recording shows its review status (pending /
analyzed / approved / rejected).  Clicking a recording loads it for inspection.
"""

from __future__ import annotations

import os
import re
from typing import Optional

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.tooltips import apply_tooltip
from nova_services.study_model import is_unfilled_builder_slot

_COMMENT_ICON_EMPTY = "\U0001f4ad"   # 💭 (empty speech bubble)
_COMMENT_ICON_FILLED = "\U0001f4ac"  # 💬 (filled speech bubble)

_COL_STRUCTURE = 0
_COL_STATUS = 1
_COL_COMMENTS = 2

_PARTICIPANT_NUMBER_KEYS = (
    "participant_number",
    "participant_no",
    "participant_nr",
    "participant_num",
    "participant_id_number",
    "subject_number",
    "subject_no",
    "subject_nr",
    "subject_num",
    "subject_id",
    "id_number",
    "number",
    "nr",
)
_PARTICIPANT_NUMBER_KEY_TOKENS = {
    re.sub(r"[^a-z0-9]+", "", key.lower()) for key in _PARTICIPANT_NUMBER_KEYS
}
_DATE_FOLDER_RE = re.compile(r"^\s*\d{4}[-_]\d{2}[-_]\d{2}(?:[\s_.:-]\d{2})?")
_BARE_NUMBER_RE = re.compile(r"^\s*(\d+)\s*$")
_PREFIXED_NUMBER_RE = re.compile(
    r"\b(?:participant|subject|subj|sub|pid|p|nr|no)[\s_-]*(\d+)(?!\d)",
    re.IGNORECASE,
)

_ICONS = {
    "empty": "",
    "unfilled": "◌",   # dotted circle: declared slot, no files yet
    "pending": "\u25cb",   # ○
    "analyzed": "\u25d0",   # ◐
    "approved": "\u2713",   # ✓
    "rejected": "\u2717",   # ✗
}
_COLOURS = {
    "empty": QColor("#777777"),
    "unfilled": QColor("#777777"),
    "pending": QColor("#aaaaaa"),
    "analyzed": QColor("#2196f3"),
    "approved": QColor("#4caf50"),
    "rejected": QColor("#f44336"),
}


def participant_number_from_demographics(demographics: dict | None) -> str:
    """Return a manually stored participant number, if present."""
    if not demographics:
        return ""
    for key in _PARTICIPANT_NUMBER_KEYS:
        value = _participant_number_value_to_text(demographics.get(key))
        if value:
            return value
    for key, raw_value in demographics.items():
        key_token = re.sub(r"[^a-z0-9]+", "", str(key).lower())
        if key_token in _PARTICIPANT_NUMBER_KEY_TOKENS:
            value = _participant_number_value_to_text(raw_value)
            if value:
                return value
    return ""


def participant_number_for_display(
    participant_id: str,
    demographics: dict | None = None,
) -> str:
    """Return an explicit or conservatively inferred participant number."""
    explicit = participant_number_from_demographics(demographics)
    if explicit:
        return explicit
    text = (participant_id or "").strip()
    if not text:
        return ""
    if _DATE_FOLDER_RE.match(text):
        return ""
    bare_match = _BARE_NUMBER_RE.match(text)
    if bare_match:
        return bare_match.group(1)
    prefixed_match = _PREFIXED_NUMBER_RE.search(text)
    if prefixed_match:
        return prefixed_match.group(1)
    return ""


def participant_label_for_display(
    participant_id: str,
    demographics: dict | None = None,
) -> str:
    """Return a compact human label for the hierarchy column."""
    participant_number = participant_number_for_display(participant_id, demographics)
    if participant_number:
        label_number = participant_number
        if _BARE_NUMBER_RE.match(participant_number):
            label_number = str(int(participant_number))
        return f"Participant {label_number}"
    return participant_id


def _participant_number_value_to_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.lower() in {"", "none", "nan", "null"}:
        return ""
    return text


def _recording_display_name(rec) -> str:
    """Human-readable label for a recording."""
    format_labels = {
        "finapres_csv": "NOVA BP",
        "labchart_mat": "LabChart",
        "edf": "EDF",
        "generic_text": "Text/CSV",
    }
    label = rec.recording_label or format_labels.get(rec.format, rec.format)
    if rec.type == "nova_bundle" and len(rec.source_paths) > 1:
        label += f" ({len(rec.source_paths)} files)"
    elif rec.source_paths:
        label += f" ({os.path.basename(rec.source_paths[0])})"
    return label


def _normalise_status(status: str | None) -> str:
    text = str(status or "").strip().lower()
    return text if text in _ICONS else "pending"


def _recording_effective_status(study, rec, recording_status: dict[str, str]) -> str:
    """Status for one recording: ``unfilled`` for a builder slot (no files),
    otherwise the reviewed status from the map (default ``pending``)."""
    if is_unfilled_builder_slot(study, rec):
        return "unfilled"
    return _normalise_status(recording_status.get(rec.id, "pending"))


def _rollup_statuses(statuses: list[str]) -> str:
    """Return the aggregate status for a container (group/participant/session).

    An all-``unfilled`` container reads ``unfilled``.  Mixed real recordings and
    unfilled designed slots must not roll up to ``approved``: approved is only
    honest when every descendant is filled and approved.
    """
    statuses = [
        status
        for status in (_normalise_status(status) for status in statuses)
        if status != "empty"
    ]
    if not statuses:
        return "empty"
    status_set = set(statuses)
    if status_set == {"unfilled"}:
        return "unfilled"
    has_unfilled = "unfilled" in status_set
    real_statuses = status_set - {"unfilled"}
    if real_statuses == {"approved"}:
        return "analyzed" if has_unfilled else "approved"
    if "rejected" in real_statuses:
        return "rejected"
    if "analyzed" in real_statuses or "approved" in real_statuses:
        return "analyzed"
    return "pending"


class RecordingPanel(QWidget):
    """Recording list organised as a participant / session / recording tree."""

    recording_selected = Signal(str)
    files_dropped = Signal(list, str)  # (file_paths, participant_id_or_empty)
    add_file_requested = Signal()
    add_folder_requested = Signal()

    # Context-menu signals
    remove_participant_requested = Signal(str)         # participant_id
    edit_demographics_requested = Signal(str)          # participant_id
    edit_participant_number_requested = Signal(str)    # participant_id
    rename_participant_requested = Signal(str)         # participant_id
    remove_recording_requested = Signal(str)           # recording_id
    reconfigure_import_requested = Signal(str)         # recording_id
    view_file_path_requested = Signal(str)             # recording_id
    edit_recording_metadata_requested = Signal(str)    # recording_id
    edit_notes_requested = Signal(str)                 # recording_id
    move_recording_requested = Signal(str)             # recording_id
    rename_session_requested = Signal(str, str)        # participant_id, session_label

    # Structural-group signals (v3). Handlers wired in main_window (P3b).
    create_group_requested = Signal(str)               # parent_group_id ("" = top level)
    rename_group_requested = Signal(str)               # group_id
    remove_group_requested = Signal(str)               # group_id
    move_participant_to_group_requested = Signal(str)  # participant_id
    bind_file_to_slot_requested = Signal(list, str)    # (file_paths, recording_id)
    choose_source_for_slot_requested = Signal(str)     # recording_id

    _DROP_EXTENSIONS = {".mat", ".edf", ".bdf", ".csv", ".txt", ".tsv", ".adicht"}

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._study = None
        self._recording_status_map: dict[str, str] = {}
        self._total_recordings = 0
        self._build_ui()
        self._connect_signals()
        self.setAcceptDrops(True)

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        self._heading = QLabel("Recordings")
        self._heading.setStyleSheet("font-weight: bold; font-size: 12px;")
        layout.addWidget(self._heading)

        self._tree = QTreeWidget()
        self._tree.setAccessibleName("Study recordings")
        self._tree.setAccessibleDescription("Select a recording and press Enter to open it.")
        self._tree.installEventFilter(self)
        self._tree.setHeaderLabels(["Study structure", "Status", "Comments"])
        self._tree.setAlternatingRowColors(True)
        self._tree.setRootIsDecorated(True)
        self._tree.headerItem().setToolTip(
            _COL_STRUCTURE,
            "Hierarchy: group -> participant -> session -> recording.",
        )
        header = self._tree.header()
        header.setStretchLastSection(True)  # Comments column fills remaining space
        header.setSectionResizeMode(_COL_STRUCTURE, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(_COL_STATUS, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(_COL_COMMENTS, QHeaderView.ResizeMode.Stretch)
        self._tree.setColumnWidth(_COL_STRUCTURE, 250)
        self._tree.setAcceptDrops(True)
        self._tree.setDragDropMode(QTreeWidget.DragDropMode.DropOnly)
        layout.addWidget(self._tree)

        self._empty_hint = QWidget()
        empty_layout = QVBoxLayout(self._empty_hint)
        empty_layout.setContentsMargins(0, 4, 0, 4)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = QLabel("Drop recording files here.")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        empty_layout.addWidget(hint)
        add_file = QPushButton("Add recording file…")
        add_file.clicked.connect(self.add_file_requested.emit)
        empty_layout.addWidget(add_file, alignment=Qt.AlignmentFlag.AlignHCenter)
        add_folder = QPushButton("Add data folder…")
        add_folder.clicked.connect(self.add_folder_requested.emit)
        empty_layout.addWidget(add_folder, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._empty_hint)

        self._progress_label = QLabel("")
        self._progress_label.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._progress_label)

        self._apply_tooltips()

    def _apply_tooltips(self) -> None:
        apply_tooltip(self._heading, "Shows the total number of recordings in the study")
        apply_tooltip(self._tree, "Browse the study hierarchy",
                      "Click a recording to load it for inspection. For an empty designed slot, click the unfilled status cell, double-click the row, or right-click to choose its source file or folder. Participant numbers are inferred when possible and can be set from the context menu. The status column shows review progress (\u25cb pending, \u25d0 analyzed, \u2713 approved, \u2717 rejected).")
        apply_tooltip(self._progress_label, "Summarizes how many recordings are approved, rejected, or still pending")

    # ── signal wiring ───────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._tree.itemClicked.connect(self._on_item_clicked)
        self._tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._on_context_menu)

    # ── slots ───────────────────────────────────────────────────────

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt override
        if (watched is self._tree and event.type() == QEvent.Type.KeyPress
                and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            item = self._tree.currentItem()
            if item is not None:
                data = item.data(_COL_STRUCTURE, Qt.ItemDataRole.UserRole)
                if data and data.get("type") == "recording":
                    self._on_item_clicked(item, self._tree.currentColumn())
                    return True
        return super().eventFilter(watched, event)

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        if column == _COL_COMMENTS and data.get("type") == "recording":
            self.edit_notes_requested.emit(data["id"])
            return
        if data.get("type") == "recording":
            if data.get("unfilled") and column in (_COL_STRUCTURE, _COL_STATUS):
                self.choose_source_for_slot_requested.emit(data["id"])
                return
            self.recording_selected.emit(data["id"])

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        if column == _COL_COMMENTS and data.get("type") == "recording":
            self.edit_notes_requested.emit(data["id"])
            return
        if data.get("type") == "recording" and data.get("unfilled"):
            self.choose_source_for_slot_requested.emit(data["id"])

    def _on_context_menu(self, pos) -> None:
        item = self._tree.itemAt(pos)
        if item is None:
            return
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return

        menu = QMenu(self)
        item_type = data.get("type")

        if item_type == "participant":
            pid = data["id"]
            act_rename = menu.addAction("Rename Participant...")
            act_rename.triggered.connect(
                lambda _=False, p=pid: self.rename_participant_requested.emit(p)
            )
            act_edit = menu.addAction("Edit Demographics...")
            act_edit.triggered.connect(
                lambda _=False, p=pid: self.edit_demographics_requested.emit(p)
            )
            act_number = menu.addAction("Set Participant Number...")
            act_number.triggered.connect(
                lambda _=False, p=pid: self.edit_participant_number_requested.emit(p)
            )
            menu.addSeparator()
            act_newgroup_p = menu.addAction("New Group...")
            act_newgroup_p.triggered.connect(
                lambda _=False: self.create_group_requested.emit("")
            )
            if getattr(self._study, "groups", None):
                act_move_group = menu.addAction("Move to Group...")
                act_move_group.triggered.connect(
                    lambda _=False, p=pid: self.move_participant_to_group_requested.emit(p)
                )
            menu.addSeparator()
            act_remove = menu.addAction("Remove Participant")
            act_remove.triggered.connect(
                lambda _=False, p=pid: self.remove_participant_requested.emit(p)
            )

        elif item_type in ("group", "ungrouped"):
            if item_type == "group":
                gid = data["id"]
                act_subgroup = menu.addAction("New Subgroup...")
                act_subgroup.triggered.connect(
                    lambda _=False, g=gid: self.create_group_requested.emit(g)
                )
                act_grename = menu.addAction("Rename Group...")
                act_grename.triggered.connect(
                    lambda _=False, g=gid: self.rename_group_requested.emit(g)
                )
                menu.addSeparator()
                act_gremove = menu.addAction("Remove Group...")
                act_gremove.triggered.connect(
                    lambda _=False, g=gid: self.remove_group_requested.emit(g)
                )
            else:
                # "Ungrouped" container: only offers creating a new top-level group.
                act_newgroup = menu.addAction("New Group...")
                act_newgroup.triggered.connect(
                    lambda _=False: self.create_group_requested.emit("")
                )

        elif item_type == "session":
            pid = data.get("participant_id", "")
            slabel = data.get("session_label", "")
            if pid and slabel:
                act_rename = menu.addAction("Rename Session...")
                act_rename.triggered.connect(
                    lambda _=False, p=pid, s=slabel: self.rename_session_requested.emit(p, s)
                )
                act_number = menu.addAction("Set Participant Number...")
                act_number.triggered.connect(
                    lambda _=False, p=pid: self.edit_participant_number_requested.emit(p)
                )

        elif item_type == "recording":
            rid = data["id"]
            pid = data.get("participant_id", "")
            if data.get("unfilled"):
                act_choose = menu.addAction("Choose Source for Slot...")
                act_choose.triggered.connect(
                    lambda _=False, r=rid: self.choose_source_for_slot_requested.emit(r)
                )
                menu.addSeparator()
            else:
                act_view = menu.addAction("View File Path")
                act_view.triggered.connect(
                    lambda _=False, r=rid: self.view_file_path_requested.emit(r)
                )
            act_metadata = menu.addAction("Edit Recording Metadata...")
            act_metadata.triggered.connect(
                lambda _=False, r=rid: self.edit_recording_metadata_requested.emit(r)
            )
            if not data.get("unfilled") and not data.get("nova_bundle"):
                act_reconfig = menu.addAction("Re-configure Import...")
                act_reconfig.triggered.connect(
                    lambda _=False, r=rid: self.reconfigure_import_requested.emit(r)
                )
            act_notes = menu.addAction("Edit Notes...")
            act_notes.triggered.connect(
                lambda _=False, r=rid: self.edit_notes_requested.emit(r)
            )
            act_move = menu.addAction("Move to...")
            act_move.triggered.connect(
                lambda _=False, r=rid: self.move_recording_requested.emit(r)
            )
            if pid:
                act_number = menu.addAction("Set Participant Number...")
                act_number.triggered.connect(
                    lambda _=False, p=pid: self.edit_participant_number_requested.emit(p)
                )
            menu.addSeparator()
            act_remove = menu.addAction("Remove Recording")
            act_remove.triggered.connect(
                lambda _=False, r=rid: self.remove_recording_requested.emit(r)
            )

        else:
            return

        menu.exec(self._tree.viewport().mapToGlobal(pos))

    # ── drag-and-drop ────────────────────────────────────────────────

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if any(
                url.toLocalFile().lower().endswith(tuple(self._DROP_EXTENSIONS))
                for url in urls
            ):
                event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        if not event.mimeData().hasUrls():
            return

        raw_paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if url.toLocalFile()
        ]
        if not raw_paths:
            return
        # Ordinary imports only receive real paths. Slot binding receives the
        # original paths so MainWindow can show its existing missing-file warning.
        existing_paths = [p for p in raw_paths if os.path.exists(p)]

        # Check if dropped onto a participant item
        participant_id = ""
        drop_pos = event.position()
        if hasattr(drop_pos, "toPoint"):
            drop_pos = drop_pos.toPoint()
        item = self._tree.itemAt(self._tree.mapFrom(self, drop_pos))
        if item:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data:
                if data.get("type") == "participant":
                    participant_id = data.get("id", "")
                elif data.get("type") == "session":
                    parent = item.parent()
                    if parent:
                        pdata = parent.data(0, Qt.ItemDataRole.UserRole)
                        if pdata:
                            participant_id = pdata.get("id", "")
                elif data.get("type") == "recording":
                    if data.get("unfilled"):
                        self.bind_file_to_slot_requested.emit(
                            raw_paths, data.get("id", ""))
                        event.acceptProposedAction()
                        return
                    session_item = item.parent()
                    if session_item:
                        p_item = session_item.parent()
                        if p_item:
                            pdata = p_item.data(0, Qt.ItemDataRole.UserRole)
                            if pdata:
                                participant_id = pdata.get("id", "")

        if not existing_paths:
            return

        self.files_dropped.emit(existing_paths, participant_id)
        event.acceptProposedAction()

    # ── public API ──────────────────────────────────────────────────

    def populate_from_study(
        self,
        study,
        recording_status: dict[str, str] | None = None,
    ) -> None:
        """Populate the tree from a StudyFile.

        Parameters
        ----------
        study:
            A StudyFile instance with participants / sessions / recordings.
        recording_status:
            Optional mapping of recording_id -> "pending" | "analyzed" |
            "approved" | "rejected".
        """
        # Save expansion and selection state before clearing
        expanded_ids = self._get_expanded_ids()
        selected_rec_id = self._get_selected_recording_id()

        # Block signals during rebuild to prevent spurious emissions
        self._tree.blockSignals(True)
        try:
            self._tree.clear()
            status_map = {
                str(recording_id): _normalise_status(status)
                for recording_id, status in (recording_status or {}).items()
            }
            total_recordings = 0
            self._study = study
            self._recording_status_map = dict(status_map)

            groups = getattr(study, "groups", {}) or {}
            if groups:
                children_by_parent: dict[str | None, list[str]] = {}
                for group in groups.values():
                    parent_id = group.parent_id if group.parent_id in groups else None
                    children_by_parent.setdefault(parent_id, []).append(group.id)
                for child_ids in children_by_parent.values():
                    child_ids.sort(key=lambda gid: (groups[gid].label or gid).lower())

                # Group-rooted tree: participants nest under their group_id;
                # nested groups recurse; ungrouped participants collect under an
                # "Ungrouped" node (only shown when such participants exist).
                participants_by_group: dict[str | None, list[str]] = {}
                for pid in sorted(study.participants.keys()):
                    gid = getattr(study.participants[pid], "group_id", None)
                    if gid not in groups:
                        gid = None
                    participants_by_group.setdefault(gid, []).append(pid)

                top_gids = children_by_parent.get(None, [])
                for gid in top_gids:
                    g_item, g_count, _g_status = self._build_group_item(
                        gid,
                        study,
                        status_map,
                        participants_by_group,
                        children_by_parent,
                    )
                    self._tree.addTopLevelItem(g_item)
                    total_recordings += g_count

                ungrouped = participants_by_group.get(None, [])
                if ungrouped:
                    u_item = QTreeWidgetItem(["Ungrouped", "", ""])
                    u_item.setData(0, Qt.ItemDataRole.UserRole,
                                   {"type": "ungrouped", "id": "__ungrouped__"})
                    u_statuses: list[str] = []
                    for pid in ungrouped:
                        p_item, p_count, p_status = self._build_participant_item(
                            pid, study.participants[pid], study, status_map,
                        )
                        u_item.addChild(p_item)
                        total_recordings += p_count
                        u_statuses.append(p_status)
                    self._set_item_status(u_item, _rollup_statuses(u_statuses))
                    self._tree.addTopLevelItem(u_item)
            else:
                # Flat participant-rooted tree (unchanged minimum setup).
                for pid in sorted(study.participants.keys()):
                    p_item, p_count, _p_status = self._build_participant_item(
                        pid, study.participants[pid], study, status_map,
                    )
                    self._tree.addTopLevelItem(p_item)
                    total_recordings += p_count
            self._total_recordings = total_recordings
        finally:
            self._tree.blockSignals(False)

        # Restore expansion state (expand all if first load)
        self._restore_expanded_ids(expanded_ids)

        # Restore selection
        if selected_rec_id:
            self.select_recording(selected_rec_id, emit=False)

        self._empty_hint.setVisible(total_recordings == 0)
        self._tree.setVisible(self._tree.topLevelItemCount() > 0)
        self._progress_label.setVisible(total_recordings > 0)
        self._update_heading_from_study(study, total_recordings, status_map)

    # ── tree item builders ──────────────────────────────────────────

    def _build_recording_item(
        self, rec, pid: str, slabel: str,
        study, status_map: dict[str, str],
    ) -> QTreeWidgetItem:
        """Build a leaf recording item (status, comments, slot awareness)."""
        display = _recording_display_name(rec)
        status = _recording_effective_status(study, rec, status_map)
        unfilled = status == "unfilled"

        notes_text = (rec.notes or "").strip()
        comment_icon = _COMMENT_ICON_FILLED if notes_text else _COMMENT_ICON_EMPTY
        comment_display = comment_icon
        if notes_text:
            flat = notes_text.replace("\n", " ").replace("\r", "")
            comment_display = f"{comment_icon} {flat}"

        r_item = QTreeWidgetItem([display, "", comment_display])
        self._set_item_status(r_item, status)
        r_item.setForeground(_COL_COMMENTS, QColor("#999999"))
        if notes_text:
            r_item.setToolTip(_COL_COMMENTS, notes_text)
        r_item.setData(
            0,
            Qt.ItemDataRole.UserRole,
            {
                "type": "recording",
                "id": rec.id,
                "participant_id": pid,
                "session_label": slabel,
                "unfilled": unfilled,
                "nova_bundle": rec.type == "nova_bundle" or rec.format == "finapres_csv",
            },
        )
        if unfilled:
            hint = (
                "Empty designed slot. Click the unfilled status cell, "
                "double-click this row, or right-click and choose a source "
                "file or folder."
            )
            r_item.setToolTip(_COL_STRUCTURE, hint)
            r_item.setToolTip(_COL_STATUS, hint)
        return r_item

    def _build_participant_item(
        self, pid: str, participant, study, status_map: dict[str, str],
    ) -> tuple[QTreeWidgetItem, int, str]:
        """Build a participant item with its sessions/recordings.

        Returns the item, recording count, and participant roll-up status.
        """
        participant_number = participant_number_for_display(
            pid, getattr(participant, "demographics", None),
        )
        participant_label = participant_label_for_display(
            pid, getattr(participant, "demographics", None),
        )
        p_item = QTreeWidgetItem([participant_label, "", ""])
        p_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "participant", "id": pid})
        self._decorate_participant_item(p_item, pid, participant_number)

        count = 0
        participant_statuses: list[str] = []
        for slabel in sorted(participant.sessions.keys()):
            session = participant.sessions[slabel]
            s_item = QTreeWidgetItem([slabel, "", ""])
            s_item.setData(0, Qt.ItemDataRole.UserRole, {
                "type": "session", "id": f"{pid}/{slabel}",
                "participant_id": pid, "session_label": slabel,
            })
            session_statuses: list[str] = []
            for rec in session.recordings:
                s_item.addChild(self._build_recording_item(
                    rec, pid, slabel, study, status_map))
                session_statuses.append(
                    _recording_effective_status(study, rec, status_map)
                )
                count += 1
            session_status = _rollup_statuses(session_statuses)
            self._set_item_status(s_item, session_status)
            participant_statuses.append(session_status)
            p_item.addChild(s_item)

        participant_status = _rollup_statuses(participant_statuses)
        self._set_item_status(p_item, participant_status)
        return p_item, count, participant_status

    def _build_group_item(
        self, gid: str, study, status_map: dict[str, str],
        participants_by_group: dict[str | None, list[str]],
        children_by_parent: dict[str | None, list[str]],
    ) -> tuple[QTreeWidgetItem, int, str]:
        """Build a group node: nested subgroups + directly-attached participants."""
        groups = study.groups
        grp = groups[gid]
        label = grp.label or gid
        g_item = QTreeWidgetItem([label, "", ""])
        g_item.setData(0, Qt.ItemDataRole.UserRole, {"type": "group", "id": gid})

        count = 0
        group_statuses: list[str] = []
        for cgid in children_by_parent.get(gid, []):
            c_item, c_count, c_status = self._build_group_item(
                cgid,
                study,
                status_map,
                participants_by_group,
                children_by_parent,
            )
            g_item.addChild(c_item)
            count += c_count
            group_statuses.append(c_status)
        for pid in participants_by_group.get(gid, []):
            p_item, p_count, p_status = self._build_participant_item(
                pid, study.participants[pid], study, status_map)
            g_item.addChild(p_item)
            count += p_count
            group_statuses.append(p_status)

        group_status = _rollup_statuses(group_statuses)
        self._set_item_status(g_item, group_status)
        return g_item, count, group_status

    def update_recording_status(self, recording_id: str, status: str) -> None:
        """Update the status column for a single recording in the tree.
        """
        status = _normalise_status(status)
        self._recording_status_map[str(recording_id)] = status

        for i in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(i)
            if self._update_status_recursive(top, recording_id, status):
                self._refresh_group_statuses()
                if self._study is not None:
                    self._update_heading_from_study(
                        self._study,
                        self._total_recordings,
                        self._recording_status_map,
                    )
                return

    def _update_status_recursive(
        self, item: QTreeWidgetItem, recording_id: str, status: str,
    ) -> bool:
        """Recursively search children for a recording item to update."""
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data.get("type") == "recording" and data.get("id") == recording_id:
            if data.get("unfilled"):
                self._set_item_status(item, "unfilled")
                return True
            self._set_item_status(item, status)
            return True
        for j in range(item.childCount()):
            if self._update_status_recursive(item.child(j), recording_id, status):
                return True
        return False

    def select_recording(self, recording_id: str, *, emit: bool = True) -> bool:
        """Programmatically select a recording by ID and expand its parents.

        Parameters
        ----------
        recording_id : str
            The recording to select.
        emit : bool
            If True (default), emit ``recording_selected`` so the main
            window loads the recording.  Pass False for visual-only
            selection.

        Returns True if the item was found and selected, False otherwise.
        """
        for i in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(i)
            found = self._find_and_select_recursive(top, recording_id)
            if found:
                if emit:
                    self.recording_selected.emit(recording_id)
                return True
        return False

    def _find_and_select_recursive(
        self, item: QTreeWidgetItem, recording_id: str,
    ) -> bool:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data.get("type") == "recording" and data.get("id") == recording_id:
            # Expand all ancestors so the item is visible
            parent = item.parent()
            while parent is not None:
                self._tree.expandItem(parent)
                parent = parent.parent()
            self._tree.setCurrentItem(item)
            self._tree.scrollToItem(item)
            return True
        for j in range(item.childCount()):
            if self._find_and_select_recursive(item.child(j), recording_id):
                return True
        return False

    def expand_all_participants(self) -> None:
        """Expand all top-level (participant) items."""
        for i in range(self._tree.topLevelItemCount()):
            self._tree.topLevelItem(i).setExpanded(True)

    def clear(self) -> None:
        """Remove all items."""
        self._tree.clear()
        self._study = None
        self._recording_status_map = {}
        self._total_recordings = 0
        self._heading.setText("Recordings")
        self._progress_label.setText("")
        self._tree.hide()
        self._progress_label.hide()
        self._empty_hint.setVisible(True)

    # ── private helpers ──────────────────────────────────────────────

    def _set_item_status(self, item: QTreeWidgetItem, status: str) -> None:
        status = _normalise_status(status)
        if status == "empty":
            item.setText(_COL_STATUS, "")
            item.setToolTip(_COL_STATUS, "")
            return
        icon = _ICONS.get(status, _ICONS["pending"])
        item.setText(_COL_STATUS, f"{icon} {status}")
        item.setForeground(_COL_STATUS, _COLOURS.get(status, _COLOURS["pending"]))

    def _refresh_group_statuses(self) -> None:
        """Recompute container rollups bottom-up after a leaf status change.

        Works for arbitrary depth (group → subgroup → participant → session),
        so it is correct whether or not the study uses structural groups.
        """
        for i in range(self._tree.topLevelItemCount()):
            self._recompute_item_status(self._tree.topLevelItem(i))

    def _recompute_item_status(self, item: QTreeWidgetItem) -> str:
        """Return *item*'s effective status, recomputing containers from leaves."""
        data = item.data(0, Qt.ItemDataRole.UserRole) or {}
        if data.get("type") == "recording":
            if data.get("unfilled"):
                self._set_item_status(item, "unfilled")
                return "unfilled"
            return _normalise_status(
                self._recording_status_map.get(str(data.get("id", "")), "pending")
            )
        child_statuses = [
            self._recompute_item_status(item.child(j))
            for j in range(item.childCount())
        ]
        status = _rollup_statuses(child_statuses)
        self._set_item_status(item, status)
        return status

    def update_recording_notes_display(
        self, recording_id: str, notes: str,
    ) -> None:
        """Update the Comments column for a single recording after editing."""
        notes_text = (notes or "").strip()
        comment_icon = _COMMENT_ICON_FILLED if notes_text else _COMMENT_ICON_EMPTY
        comment_display = comment_icon
        if notes_text:
            flat = notes_text.replace("\n", " ").replace("\r", "")
            comment_display = f"{comment_icon} {flat}"

        for i in range(self._tree.topLevelItemCount()):
            top = self._tree.topLevelItem(i)
            if self._update_notes_recursive(top, recording_id, comment_display, notes_text):
                return

    def _update_notes_recursive(
        self, item: QTreeWidgetItem, recording_id: str,
        display: str, tooltip: str,
    ) -> bool:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if data and data.get("type") == "recording" and data.get("id") == recording_id:
            item.setText(_COL_COMMENTS, display)
            item.setToolTip(_COL_COMMENTS, tooltip)
            item.setForeground(_COL_COMMENTS, QColor("#999999"))
            return True
        for j in range(item.childCount()):
            if self._update_notes_recursive(item.child(j), recording_id, display, tooltip):
                return True
        return False

    def get_column_widths(self) -> list[int]:
        """Return current column widths for persistence."""
        header = self._tree.header()
        return [header.sectionSize(i) for i in range(header.count())]

    def set_column_widths(self, widths: list[int]) -> None:
        """Restore column widths from saved state."""
        if len(widths) == 4:
            widths = [widths[0], widths[2], widths[3]]
        header = self._tree.header()
        for i, w in enumerate(widths):
            if i < header.count() and w > 0:
                if header.sectionResizeMode(i) == QHeaderView.ResizeMode.Stretch:
                    continue  # skip stretch columns
                self._tree.setColumnWidth(i, w)

    def _decorate_participant_item(
        self,
        item: QTreeWidgetItem,
        participant_id: str,
        participant_number: str,
    ) -> None:
        tooltip = f"Participant ID: {participant_id}"
        if participant_number:
            tooltip += f"\nParticipant number: {participant_number}"
        tooltip += "\nRight-click to rename, edit demographics, or set participant number."
        item.setToolTip(_COL_STRUCTURE, tooltip)

    def _get_expanded_ids(self) -> set[str]:
        """Return IDs of expanded items for state preservation (any depth)."""
        expanded: set[str] = set()

        def _walk(item: QTreeWidgetItem) -> None:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data and item.isExpanded():
                expanded.add(data.get("id", ""))
            for j in range(item.childCount()):
                _walk(item.child(j))

        for i in range(self._tree.topLevelItemCount()):
            _walk(self._tree.topLevelItem(i))
        return expanded

    def _get_selected_recording_id(self) -> str | None:
        """Return the currently selected recording ID, or None."""
        item = self._tree.currentItem()
        if item:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data and data.get("type") == "recording":
                return data.get("id")
        return None

    def _restore_expanded_ids(self, expanded: set[str]) -> None:
        """Re-expand items that were previously expanded (any depth).

        If *expanded* is empty (first load), expands the whole tree so every
        group/participant is visible.
        """
        if not expanded:
            self._tree.expandAll()
            return

        def _walk(item: QTreeWidgetItem) -> None:
            data = item.data(0, Qt.ItemDataRole.UserRole)
            if data:
                item.setExpanded(data.get("id", "") in expanded)
            for j in range(item.childCount()):
                _walk(item.child(j))

        for i in range(self._tree.topLevelItemCount()):
            _walk(self._tree.topLevelItem(i))

    def _update_heading_from_study(
        self, study, total_recordings: int, status_map: dict[str, str],
    ) -> None:
        n_participants = len(study.participants)
        n_groups = len(getattr(study, "groups", {}) or {})

        current_statuses: list[str] = []
        for participant in study.participants.values():
            for session in participant.sessions.values():
                for rec in session.recordings:
                    current_statuses.append(
                        _recording_effective_status(study, rec, status_map)
                    )
        approved = sum(1 for status in current_statuses if status == "approved")
        analyzed = sum(1 for status in current_statuses if status == "analyzed")
        rejected = sum(1 for status in current_statuses if status == "rejected")
        pending = sum(1 for status in current_statuses if status == "pending")
        unfilled = sum(1 for status in current_statuses if status == "unfilled")

        heading = f"Participants ({n_participants})"
        if n_groups:
            heading = f"Groups ({n_groups}) \u00b7 " + heading
        # Make the count honest: flag unfilled slots inline so the prominent
        # "N recordings" number is never mistaken for N recordings *with data*
        # (export/AI count only the filled ones).
        noun = "recording" if total_recordings == 1 else "recordings"
        heading += f" \u00b7 {total_recordings} {noun}"
        if unfilled:
            heading += f" ({unfilled} unfilled)"
        self._heading.setText(heading)

        progress_parts: list[str] = []
        if getattr(study, "preserve_empty_structure", False) and total_recordings:
            filled = total_recordings - unfilled
            progress_parts.append(f"{filled}/{total_recordings} slots filled")
        progress_parts.append(
            f"{approved} approved \u00b7 {analyzed} analyzed \u00b7 "
            f"{rejected} rejected \u00b7 {pending} pending"
        )
        if unfilled:
            progress_parts.append(f"{unfilled} unfilled")
        self._progress_label.setText(" \u00b7 ".join(progress_parts))
