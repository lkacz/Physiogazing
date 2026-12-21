"""Locate Help documents in source, frozen, and installed layouts."""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path
from typing import Iterator


HELP_RESOURCE_FILENAMES = (
    "USER_GUIDE.html",
    "METHOD_CARDS.md",
    "SCIENTIFIC_GRADE_HARDENING_ROADMAP.md",
)
GUIDANCE_RESOURCE_FILENAMES = (
    "EXPORT_AND_SEGMENT_SPECIFICATION.md",
    "SEGMENT_JSON_TUTORIAL.md",
)


def _candidate_resource_paths(filename: str) -> Iterator[Path]:
    """Yield supported resource locations in precedence order."""
    relative = (
        Path(filename) if filename in GUIDANCE_RESOURCE_FILENAMES
        else Path("docs", filename)
    )
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            yield Path(bundle_root) / relative
        yield Path(sys.executable).resolve().parent / relative

    # A source checkout and an editable install both load this module from
    # ``<repo>/nova_desktop`` and keep the canonical documents in
    # ``<repo>/docs``.
    yield Path(__file__).resolve().parent.parent / relative

    # Regular wheels install these files through ``data-files``. Walking up
    # from the imported package handles virtual environments, user installs,
    # and ``pip --target`` layouts without assuming the interpreter prefix.
    module_dir = Path(__file__).resolve().parent
    for ancestor in module_dir.parents:
        yield ancestor / "share" / "physiogazing" / relative

    # Explicit data roots cover normal system installs and provide a final
    # fallback for layouts whose package path is linked from another tree.
    data_root = sysconfig.get_path("data")
    if data_root:
        yield Path(data_root) / "share" / "physiogazing" / relative
    yield Path(sys.prefix) / "share" / "physiogazing" / relative


def resolve_help_resource(filename: str) -> Path:
    """Return the existing path for one bundled Help document.

    Accept the Help menu documents and the references bundled for AI Guidance.
    ``FileNotFoundError`` includes every checked path so a damaged install is
    diagnosable without silently falling back to an unrelated file.
    """
    if filename not in HELP_RESOURCE_FILENAMES + GUIDANCE_RESOURCE_FILENAMES:
        raise ValueError(f"Unknown Help resource: {filename!r}")

    checked: list[Path] = []
    seen: set[Path] = set()
    for candidate in _candidate_resource_paths(filename):
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        checked.append(candidate)
        if candidate.is_file():
            return candidate

    locations = "\n".join(f"  - {path}" for path in checked)
    raise FileNotFoundError(
        f"Help resource {filename!r} was not found. Checked:\n{locations}"
    )
