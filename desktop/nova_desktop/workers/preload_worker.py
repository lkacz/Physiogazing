"""
PreloadWorker — discover available signals from file types present in the study.

Uses the signal registry to determine which signals are available based
solely on which file types exist in each session.  No file I/O is
performed — only filename checks.
"""

from __future__ import annotations

import os
import logging
from typing import Any, Dict, Set

from nova_research.parsers import detect_file_type

from nova_research.signal_registry import (
    get_data_file_type_to_source_tag,
    get_known_signals_by_source,
)
from nova_research.signal_identity import build_signal_id

from nova_desktop.workers.base_worker import BaseWorker

logger = logging.getLogger(__name__)


class PreloadWorker(BaseWorker):
    """Discover signal names from file types present in the study.

    Checks which file types (basic, advanced, AT, etc.) exist in each
    session and returns the known signal IDs for those types.
    No files are opened or read.

    Parameters
    ----------
    sessions : dict[str, object]
        ``{session_key: session_files}`` from the study manifest.

    Returns (via result signal)
    ---------------------------
    set[str]
        Union of all signal IDs available across sessions.
    """

    def __init__(self, sessions: Dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._sessions = sessions

    def do_work(self) -> Set[str]:
        all_signal_ids: Set[str] = set()
        source_map = get_data_file_type_to_source_tag()
        known_signals = get_known_signals_by_source()

        for session_key, session_files in self._sessions.items():
            self.check_cancelled()

            for path in session_files.files.values():
                fname = os.path.basename(path)
                ftype = detect_file_type(fname)
                source = source_map.get(ftype)
                if source is None:
                    continue

                for col in known_signals.get(source, []):
                    all_signal_ids.add(build_signal_id(source, col))

        return all_signal_ids
