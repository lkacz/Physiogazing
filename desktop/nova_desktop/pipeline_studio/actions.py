"""Shared Pipeline Studio owner-action labels and hints."""

from __future__ import annotations

from typing import Mapping


ACTION_TEXT: Mapping[str, tuple[str, str, str]] = {
    "new_study": (
        "Create New Study...",
        "File -> New Study (Ctrl+N)",
        "New Study",
    ),
    "open_study": (
        "Open Study...",
        "File -> Open Study (Ctrl+O)",
        "Open",
    ),
    "add_files": (
        "Add Files...",
        "File -> Add Files (Ctrl+I)",
        "Add Files",
    ),
    "add_folder": (
        "Add Data Folder...",
        "File -> Add Data Folder (Ctrl+D)",
        "Add Folder",
    ),
    "import_mapping": (
        "Review Import Mapping...",
        "Recordings -> Reconfigure Import",
        "Mapping",
    ),
    "signal_selection": (
        "Open Signal Selection...",
        "Analysis -> Signal Selection (Ctrl+L)",
        "Signals",
    ),
    "detection_profiles": (
        "Open Detection Profiles...",
        "Analysis -> Detection Profiles (Ctrl+Shift+P)",
        "Profiles",
    ),
    "run_detection": (
        "Run Detection",
        "Analysis -> Run Detection (F5)",
        "Detection",
    ),
    "run_qc": (
        "Run QC",
        "Analysis -> Run QC Pipeline (F6)",
        "QC",
    ),
    "compute_segments": (
        "Refresh Results",
        "Analysis -> Refresh Results (F7)",
        "Refresh",
    ),
    "tier1_settings": (
        "Open Tier 1 Settings...",
        "Analysis -> Tier 1 Settings",
        "Tier 1",
    ),
    "rerun_tier1": (
        "Re-run Tier 1",
        "Analysis -> Re-run Tier 1 Processing",
        "Rerun Tier 1",
    ),
    "tier1_panel": (
        "Show Tier 1 Panel",
        "right-side Tier 1 tab",
        "Tier 1 Panel",
    ),
    "segments": (
        "Show Segments",
        "right-side Segments tab",
        "Segments",
    ),
    "review": (
        "Show Review",
        "Signal Review panel",
        "Review",
    ),
    "export_parameters": (
        "Select Export Parameters...",
        "File -> Select Export Parameters (Ctrl+Shift+E)",
        "Metrics",
    ),
    "study_settings": (
        "Open Study Settings...",
        "File -> Study Settings",
        "Metadata",
    ),
    "export_preview": (
        "Open Validated Preview...",
        "File -> Export -> Show Preview",
        "Preview",
    ),
    "export": (
        "Open Export...",
        "File -> Export (Ctrl+E)",
        "Export",
    ),
    "recordings": (
        "Show Recordings",
        "Recordings panel",
        "Recording",
    ),
}
SUPPORTED_OWNER_ACTIONS = frozenset(ACTION_TEXT)


def button_text_for_action(action: str | None) -> str:
    item = ACTION_TEXT.get(action or "")
    return item[0] if item is not None else "Configure..."


def action_hint_for_action(action: str | None) -> str:
    item = ACTION_TEXT.get(action or "")
    return item[1] if item is not None else ""


def short_button_text_for_action(action: str | None) -> str:
    item = ACTION_TEXT.get(action or "")
    return item[2] if item is not None else "Action"
