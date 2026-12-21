"""Keep offline tests away from live settings, local reports and providers."""

import os
import socket
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def _offline(*args, **kwargs):
    raise AssertionError("Desktop tests must run offline")


def pytest_configure(config):
    # Configure the test profile before test collection. Several services bind
    # their report and override paths on first import.
    workspace = TemporaryDirectory(prefix="physiogazing-tests-")
    config.add_cleanup(workspace.cleanup)
    home = Path(workspace.name)
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    for key in tuple(os.environ):
        if key.startswith(("OPENAI_", "ANTHROPIC_", "PHYSIOGAZING_")):
            patch.delenv(key)
    for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME",
                "XDG_CACHE_HOME", "MPLCONFIGDIR"):
        patch.setenv(key, str(home))
    patch.setenv("PHYSIOGAZING_AI_REPORTS_DIR", str(home / ".physiogazing" / "reports"))
    patch.setenv("PHYSIOGAZING_QSETTINGS_DIR", str(home / "qt"))
    patch.setenv("PHYSIOGAZING_DISABLE_REPORT_ATEXIT", "1")
    patch.setenv("QT_QPA_PLATFORM", "offscreen")
    for method in ("connect", "connect_ex", "sendto"):
        patch.setattr(socket.socket, method, _offline)
    for method in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        patch.setattr(socket, method, _offline)

    from nova_desktop.main import _configure_settings_storage
    from nova_services import report_writer

    _configure_settings_storage()
    # The atexit callback runs after pytest restores the environment.
    report_writer._ATEXIT_FLUSH_ENABLED = False
