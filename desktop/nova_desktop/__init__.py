"""
nova_desktop - PySide6 desktop shell for Physiogazing.

App state, main window, dialogs, workers, widgets, and stylesheet.
"""

from __future__ import annotations

from typing import Any

from nova_services.app_metadata import APP_VERSION

__version__ = APP_VERSION
__author__ = "NOVA Research Team"

__all__ = [
    "DesktopAppState",
    "DesktopStage",
    "ALLOWED_TRANSITIONS",
]


def __getattr__(name: str) -> Any:
    """Lazily expose app-state symbols without forcing Qt on package import."""

    if name in __all__:
        from nova_desktop.app_state import (
            ALLOWED_TRANSITIONS,
            DesktopAppState,
            DesktopStage,
        )

        exports = {
            "DesktopAppState": DesktopAppState,
            "DesktopStage": DesktopStage,
            "ALLOWED_TRANSITIONS": ALLOWED_TRANSITIONS,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
