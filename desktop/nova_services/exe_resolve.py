"""Resolve external helper executables to absolute paths.

Launching a helper by bare name (``git``, ``npx``, ``codex``) is unsafe on
Windows: ``shutil.which`` prepends ``os.curdir`` to the search path, and
``CreateProcess`` searches the process working directory before ``PATH``.
A planted ``git.exe`` next to a user's study file would therefore win over
the real tool (binary planting).

Every external-executable launch in Physiogazing goes through
``resolve_executable``. It returns an absolute path or ``None`` — callers
must treat ``None`` as "tool unavailable" and surface that (explicit
"not run" reason, or raise). Never fall back to the bare name.
"""
from __future__ import annotations

import os
import shutil

__all__ = ["resolve_executable"]


def resolve_executable(name: str) -> str | None:
    """Return the absolute path of *name* on ``PATH``, or ``None``.

    The explicit ``path`` argument pins the search to ``PATH`` (no
    ``os.defpath`` / ``CS_PATH`` fallback when ``PATH`` is unset or empty),
    and the ``isabs`` reject discards both the ``os.curdir`` entry CPython
    prepends on Windows and any relative ``PATH`` entry.
    """
    if not name:
        return None
    found = shutil.which(name, path=os.environ.get("PATH", ""))
    if not found or not os.path.isabs(found):
        return None
    return found
