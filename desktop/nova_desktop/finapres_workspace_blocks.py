"""Persist committed Finapres editor rows and the active preset with a workspace."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSignalBlocker

from nova_desktop.widgets.finapres_blocks import FinapresBlocks
from nova_services.finapres_preset import _validate as validate_preset
from nova_services.segment_source import SegmentSourceConfig
from nova_services.segments import SegmentDef
from nova_services.user_exclusions import normalise_user_exclusion_region


@dataclass(frozen=True)
class WorkspaceBlocks:
    segments: list[dict]
    windows: tuple[SegmentDef, ...]
    exclusions: list[dict]
    source: SegmentSourceConfig
    local_edits: bool
    preset: dict | None
    preset_path: Path | None
    preset_error: str


def capture_blocks(window) -> dict:
    """Detach committed definitions, including notes and the original bin widths."""
    editor, presets = window.blocks, window.presets
    rows = editor.get_segments()
    if rows:
        editor.windows()  # Never overwrite a good workspace with invalid block definitions.
    return deepcopy({
        "segments": rows,
        "exclusions": editor.exclusion_regions(),
        "source": editor.source_config().to_dict(),
        "local_edits": editor.has_local_block_edits,
        "preset": presets.preset,
        "preset_path": str(presets.path) if presets.path else None,
        "preset_error": presets._apply_error,
    })


def _validate_rows(rows, *, exclusions=False):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of analysis segments or exclusions.")
    for row in rows:
        if (not isinstance(row, dict)
                or any(type(row.get(k)) not in (int, float) for k in ("start_sec", "stop_sec"))
                or any(not isinstance(row.get(k, ""), str) for k in ("id", "source", "notes", "reason"))):
            raise ValueError("Invalid analysis segment or exclusion.")
        if exclusions:
            normalise_user_exclusion_region(row)
        else:
            bins = row.get("bins", [])
            if (not isinstance(row.get("name"), str) or not isinstance(bins, list)
                    or any(type(width) not in (float, int) for width in bins)):
                raise ValueError("Invalid analysis segment name or bin widths.")


def prepare_blocks(data, raw_session) -> WorkspaceBlocks:
    """Validate and expand the snapshot before replacing any part of the current review."""
    try:
        rows, exclusions = data["segments"], data["exclusions"]
        _validate_rows(rows)
        _validate_rows(exclusions, exclusions=True)
        windows = FinapresBlocks._expand(rows) if rows else ()
        source = SegmentSourceConfig(**data["source"])
        if ("source_type" not in data["source"] or source.source_type == "labchart_comments"
                or any(source.source_delays.values()) or not isinstance(source.reference_source_tag, str)
                or not isinstance(source.schedule_name, str)
                or (source.json_path is not None and not isinstance(source.json_path, str))):
            raise ValueError("Unsupported Finapres segment source.")
        if rows and source.source_type == "nova_region_markers" and not raw_session.segment_regions:
            raise ValueError("The recording has no region markers for the saved segments.")
        if rows and source.source_type == "nova_point_markers" and raw_session.markers_df is None:
            raise ValueError("The recording has no point markers for the saved segments.")
        local = data["local_edits"]
        preset, path, error = data["preset"], data["preset_path"], data["preset_error"]
        if not isinstance(local, bool) or not isinstance(error, str):
            raise ValueError("Invalid segment editor state.")
        if preset is not None:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("Missing Finapres preset name.")
            preset = validate_preset(deepcopy(preset))
            path = Path(path)
        elif path is not None or error:
            raise ValueError("Missing Finapres preset data.")
        return WorkspaceBlocks(rows, windows, exclusions, source, local, preset, path, error)
    except (AttributeError, KeyError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"Invalid workspace analysis segments or preset. {exc}") from exc


def restore_blocks(window, prepared: WorkspaceBlocks) -> None:
    """Restore the saved rows directly. Reapplying a preset could replace local edits."""
    editor, presets = window.blocks, window.presets
    with QSignalBlocker(editor):
        presets.path, presets.preset = prepared.preset_path, prepared.preset
        presets._apply_error = prepared.preset_error
        editor.set_preset_blocks(prepared.preset["blocks"] if prepared.preset else [])
        editor._select_source(prepared.source)
        editor.set_segments(prepared.segments)
        editor._windows = prepared.windows or None
        editor.has_local_block_edits = prepared.local_edits
        editor.set_user_exclusion_regions(prepared.exclusions)
    presets.update_actions()
