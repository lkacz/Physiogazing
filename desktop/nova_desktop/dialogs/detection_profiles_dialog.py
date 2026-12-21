"""
DetectionProfilesDialog — manage detection profiles and signal assignments.

Three-panel dialog:
  Left:   profile list with New / Copy / Delete / Rename buttons
  Center: SettingsPanel for the selected profile
  Right:  signal assignment checkboxes
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.check_state_text import CHECK_LABEL_ROLE, sync_checkable_item_text
from nova_desktop.tooltips import apply_tooltip
from nova_desktop.ui_sizing import fit_button_to_text
from nova_desktop.widgets.settings_panel import SettingsPanel
from nova_research.signal_identity import format_display_name
from nova_services.detection_profiles import (
    DEFAULT_PROFILE_NAME,
    DetectionProfile,
    create_default_profile,
    _ensure_complete_settings,
)

logger = logging.getLogger(__name__)

_UNASSIGNED_SIGNAL_FG = QColor("#ffb300")
_ASSIGNED_ELSEWHERE_FG = QColor("#aeb7c2")


class DetectionProfilesDialog(QDialog):
    """Modal dialog for managing detection profiles and signal assignments."""

    def __init__(
        self,
        profiles: Dict[str, DetectionProfile],
        signal_profile_map: Dict[str, str],
        all_signals: List[str],
        parent: Optional[QWidget] = None,
        initial_profile_name: Optional[str] = None,
        profile_selected_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Detection Profiles")
        self.setMinimumSize(820, 520)
        self.resize(900, 560)

        # Working copies (committed only on accept).
        self._profiles: Dict[str, DetectionProfile] = {
            name: DetectionProfile(name=p.name, settings=copy.deepcopy(p.settings))
            for name, p in profiles.items()
        }
        if DEFAULT_PROFILE_NAME not in self._profiles:
            self._profiles[DEFAULT_PROFILE_NAME] = create_default_profile()

        self._all_signals: List[str] = list(all_signals)
        visible_signal_set = set(self._all_signals)
        self._signal_map: Dict[str, str] = {
            signal: profile
            for signal, profile in dict(signal_profile_map).items()
            if signal in visible_signal_set
        }

        self._suppress_signal_checks = False
        self._initial_profile_name = str(initial_profile_name or "").strip() or None
        self._profile_selected_callback = profile_selected_callback

        self._build_ui()
        self._connect_signals()
        self._populate_profiles()

    # ── UI construction ─────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── Left: profile list ──────────────────────────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        left_layout.addWidget(QLabel("<b>Profiles</b>"))

        self._profile_list = QListWidget()
        self._profile_list.setMinimumWidth(160)
        left_layout.addWidget(self._profile_list, stretch=1)

        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(4)
        self._btn_new = QPushButton("New")
        self._btn_copy = QPushButton("Copy")
        btn_row1.addWidget(self._btn_new)
        btn_row1.addWidget(self._btn_copy)
        left_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(4)
        self._btn_rename = QPushButton("Rename")
        self._btn_delete = QPushButton("Delete")
        btn_row2.addWidget(self._btn_rename)
        btn_row2.addWidget(self._btn_delete)
        left_layout.addLayout(btn_row2)

        apply_tooltip(self._btn_new, "Create a new profile", "Adds a profile with default settings.")
        apply_tooltip(self._btn_copy, "Duplicate selected profile", "Creates a copy with a new name.")
        apply_tooltip(self._btn_rename, "Rename selected profile", "The Default profile cannot be renamed.")
        apply_tooltip(
            self._btn_delete,
            "Delete selected profile",
            "Signals assigned only to this profile become unassigned.",
        )

        splitter.addWidget(left)

        # ── Center: settings panel ──────────────────────────────────
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(4)

        self._settings_heading = QLabel("<b>Profile Settings</b>")
        center_layout.addWidget(self._settings_heading)

        self._settings_panel = SettingsPanel()
        self._settings_panel.apply_all_button.setVisible(False)
        center_layout.addWidget(self._settings_panel, stretch=1)

        splitter.addWidget(center)

        # ── Right: signal assignment ────────────────────────────────
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)

        right_layout.addWidget(QLabel("<b>Signal Assignment</b>"))
        self._assignment_summary = QLabel("")
        self._assignment_summary.setStyleSheet("color: #c4c8cc; font-size: 11px;")
        self._assignment_summary.setWordWrap(True)
        right_layout.addWidget(self._assignment_summary)

        self._signal_list = QListWidget()
        self._signal_list.setMinimumWidth(180)
        self._signal_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self._signal_list.setTextElideMode(Qt.TextElideMode.ElideNone)
        right_layout.addWidget(self._signal_list, stretch=1)

        assign_row = QHBoxLayout()
        assign_row.setSpacing(4)
        self._btn_assign_unassigned = QPushButton("Assign Unassigned")
        fit_button_to_text(self._btn_assign_unassigned)
        assign_row.addWidget(self._btn_assign_unassigned)
        assign_row.addStretch()
        right_layout.addLayout(assign_row)
        apply_tooltip(
            self._btn_assign_unassigned,
            "Assign unassigned signals to this profile",
            "Only currently unassigned selected signals are changed. Signals already assigned to another profile stay unchanged.",
        )

        hint = QLabel(
            "Only signals selected for the study are listed here. Checked "
            "signals are assigned to the selected profile. Unchecked signals "
            "stay assigned elsewhere or remain unassigned."
        )
        hint.setStyleSheet("color: gray; font-size: 11px;")
        hint.setWordWrap(True)
        right_layout.addWidget(hint)

        splitter.addWidget(right)

        # Stretch factors: profiles 2, settings 3, signals 2
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 2)

        outer.addWidget(splitter, stretch=1)

        # ── Dialog buttons ──────────────────────────────────────────
        self._btn_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        outer.addWidget(self._btn_box)

    # ── Signal wiring ───────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._profile_list.currentRowChanged.connect(self._on_profile_selected)
        self._btn_new.clicked.connect(self._on_new)
        self._btn_copy.clicked.connect(self._on_copy)
        self._btn_rename.clicked.connect(self._on_rename)
        self._btn_delete.clicked.connect(self._on_delete)
        self._btn_assign_unassigned.clicked.connect(self._on_assign_unassigned)
        self._signal_list.itemChanged.connect(self._on_signal_check_changed)
        self._settings_panel.settings_changed.connect(self._on_settings_edited)
        self._btn_box.accepted.connect(self._commit_and_accept)
        self._btn_box.rejected.connect(self.reject)

    # ── Populate / refresh ──────────────────────────────────────────

    def _populate_profiles(self, preferred_name: Optional[str] = None) -> None:
        """Rebuild the profile list widget."""
        self._profile_list.blockSignals(True)
        current_name = self._profile_selection_target(preferred_name)
        self._profile_list.clear()

        # Default first, then alphabetically.
        names = [DEFAULT_PROFILE_NAME] + sorted(
            n for n in self._profiles if n != DEFAULT_PROFILE_NAME
        )
        select_row = 0
        for i, name in enumerate(names):
            item = QListWidgetItem(name)
            if name == DEFAULT_PROFILE_NAME:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self._profile_list.addItem(item)
            if name == current_name:
                select_row = i

        self._profile_list.blockSignals(False)
        self._profile_list.setCurrentRow(select_row)

    def _refresh_signal_list(self) -> None:
        """Rebuild the signal assignment list for the selected profile."""
        self._suppress_signal_checks = True
        self._signal_list.clear()
        pname = self._selected_profile_name()

        for sig in self._all_signals:
            display = format_display_name(sig)
            assigned_to = self._signal_map.get(sig)

            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, sig)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)

            if assigned_to == pname:
                item.setCheckState(Qt.CheckState.Checked)
                text = display
            else:
                item.setCheckState(Qt.CheckState.Unchecked)
                if assigned_to is None:
                    text = f"{display}  (unassigned)"
                    item.setForeground(_UNASSIGNED_SIGNAL_FG)
                else:
                    text = f"{display}  ({assigned_to})"
                    item.setForeground(_ASSIGNED_ELSEWHERE_FG)
            item.setData(CHECK_LABEL_ROLE, text)
            sync_checkable_item_text(item)
            tooltip = item.text() if display == sig else f"{item.text()}\nSignal ID: {sig}"
            item.setToolTip(tooltip)

            self._signal_list.addItem(item)

        self._suppress_signal_checks = False
        self._update_assignment_summary()

    def _update_assignment_summary(self) -> None:
        pname = self._selected_profile_name()
        total = len(self._all_signals)
        current = sum(1 for sig in self._all_signals if self._signal_map.get(sig) == pname)
        elsewhere = sum(
            1
            for sig in self._all_signals
            if self._signal_map.get(sig) is not None and self._signal_map.get(sig) != pname
        )
        unassigned = max(total - current - elsewhere, 0)
        if total <= 0:
            self._assignment_summary.setText("No selected signals available for assignment.")
            self._btn_assign_unassigned.setEnabled(False)
            return
        parts = [f"{current} of {total} selected signal(s) assigned to {pname}"]
        if elsewhere:
            parts.append(f"{elsewhere} assigned elsewhere")
        if unassigned:
            parts.append(f"{unassigned} unassigned")
        self._assignment_summary.setText("; ".join(parts) + ".")
        self._btn_assign_unassigned.setEnabled(unassigned > 0)

    # ── Helpers ─────────────────────────────────────────────────────

    def _selected_profile_name(self) -> str:
        item = self._profile_list.currentItem()
        return item.text() if item else DEFAULT_PROFILE_NAME

    def _profile_selection_target(self, preferred_name: Optional[str] = None) -> str:
        candidates: list[str] = []
        if preferred_name:
            candidates.append(str(preferred_name))
        current_item = self._profile_list.currentItem()
        if current_item is not None:
            candidates.append(current_item.text())
        if self._initial_profile_name:
            candidates.append(self._initial_profile_name)
        candidates.append(DEFAULT_PROFILE_NAME)
        candidates.extend(sorted(self._profiles))
        for candidate in candidates:
            name = str(candidate or "").strip()
            if name in self._profiles:
                return name
        return DEFAULT_PROFILE_NAME

    def _remember_selected_profile(self, profile_name: str) -> None:
        if (
            self._profile_selected_callback is not None
            and profile_name in self._profiles
        ):
            self._profile_selected_callback(profile_name)

    def _unique_name(self, base: str) -> str:
        """Generate a unique profile name from *base*."""
        if base not in self._profiles:
            return base
        for i in range(2, 1000):
            candidate = f"{base} {i}"
            if candidate not in self._profiles:
                return candidate
        return f"{base} (copy)"

    # ── Slot handlers ───────────────────────────────────────────────

    def _on_profile_selected(self, row: int) -> None:
        pname = self._selected_profile_name()
        profile = self._profiles.get(pname)
        if profile:
            self._settings_panel.set_settings(profile.settings)
            self._remember_selected_profile(pname)
            self._settings_heading.setText(f"<b>Settings — {pname}</b>")
        is_default = pname == DEFAULT_PROFILE_NAME
        self._btn_rename.setEnabled(not is_default)
        self._btn_delete.setEnabled(not is_default)
        self._refresh_signal_list()

    def _on_new(self) -> None:
        name, ok = QInputDialog.getText(
            self, "New Profile", "Profile name:",
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self._profiles:
            QMessageBox.warning(self, "Duplicate Name", f"A profile named '{name}' already exists.")
            return
        self._profiles[name] = DetectionProfile(
            name=name,
            settings=_ensure_complete_settings({}),
        )
        self._populate_profiles(preferred_name=name)
        # Select the new profile.
        for i in range(self._profile_list.count()):
            if self._profile_list.item(i).text() == name:
                self._profile_list.setCurrentRow(i)
                break

    def _on_copy(self) -> None:
        source = self._selected_profile_name()
        if source not in self._profiles:
            return
        new_name = self._unique_name(f"{source} Copy")
        name, ok = QInputDialog.getText(
            self, "Copy Profile", "New profile name:", text=new_name,
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        if name in self._profiles:
            QMessageBox.warning(self, "Duplicate Name", f"A profile named '{name}' already exists.")
            return
        self._profiles[name] = self._profiles[source].copy(name)
        self._populate_profiles(preferred_name=name)
        for i in range(self._profile_list.count()):
            if self._profile_list.item(i).text() == name:
                self._profile_list.setCurrentRow(i)
                break

    def _on_rename(self) -> None:
        old_name = self._selected_profile_name()
        if old_name == DEFAULT_PROFILE_NAME:
            return
        new_name, ok = QInputDialog.getText(
            self, "Rename Profile", "New name:", text=old_name,
        )
        if not ok or not new_name.strip():
            return
        new_name = new_name.strip()
        if new_name == old_name:
            return
        if new_name in self._profiles:
            QMessageBox.warning(self, "Duplicate Name", f"A profile named '{new_name}' already exists.")
            return
        profile = self._profiles.pop(old_name)
        profile.name = new_name
        self._profiles[new_name] = profile
        for sig, pname in self._signal_map.items():
            if pname == old_name:
                self._signal_map[sig] = new_name
        self._populate_profiles(preferred_name=new_name)

    def _on_delete(self) -> None:
        pname = self._selected_profile_name()
        if pname == DEFAULT_PROFILE_NAME:
            return
        orphans = [s for s, p in self._signal_map.items() if p == pname]
        msg = f"Delete profile '{pname}'?"
        if orphans:
            msg += f"\n\n{len(orphans)} signal(s) will become unassigned."
        if QMessageBox.question(self, "Delete Profile", msg) != QMessageBox.StandardButton.Yes:
            return
        del self._profiles[pname]
        for sig in orphans:
            self._signal_map.pop(sig, None)
        self._populate_profiles()

    def _on_signal_check_changed(self, item: QListWidgetItem) -> None:
        if self._suppress_signal_checks:
            return
        sig = item.data(Qt.ItemDataRole.UserRole)
        pname = self._selected_profile_name()

        if item.checkState() == Qt.CheckState.Checked:
            # Assign this signal to the current profile.
            self._signal_map[sig] = pname
        else:
            # Unchecked means the signal is no longer assigned to this profile.
            if self._signal_map.get(sig) == pname:
                self._signal_map.pop(sig, None)

        self._refresh_signal_list()

    def _on_assign_unassigned(self) -> None:
        """Assign visible unassigned signals to the currently selected profile."""
        pname = self._selected_profile_name()
        changed = False
        for sig in self._all_signals:
            if self._signal_map.get(sig) is None:
                self._signal_map[sig] = pname
                changed = True
        if changed:
            self._refresh_signal_list()

    def _on_settings_edited(self, settings: dict) -> None:
        """Live-update the in-memory profile when the user tweaks a control."""
        pname = self._selected_profile_name()
        if pname in self._profiles:
            self._profiles[pname].settings = _ensure_complete_settings(settings)

    def _commit_and_accept(self) -> None:
        """Save the current settings panel state then accept."""
        pname = self._selected_profile_name()
        if pname in self._profiles:
            self._profiles[pname].settings = _ensure_complete_settings(
                self._settings_panel.get_settings()
            )
        self.accept()

    # ── Public API ──────────────────────────────────────────────────

    def get_profiles(self) -> Dict[str, DetectionProfile]:
        """Return the edited profiles dict."""
        return self._profiles

    def get_signal_profile_map(self) -> Dict[str, str]:
        """Return the edited signal-to-profile mapping."""
        return self._signal_map

    def selected_profile_name(self) -> str:
        """Return the profile currently selected in the dialog."""
        return self._selected_profile_name()
