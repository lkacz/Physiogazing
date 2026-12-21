"""
PreprocessWorker — CSV loading, row coalescing, and SessionSignals build.
"""

from __future__ import annotations

import logging
from typing import Any, List, Tuple

from nova_services.io_service import (
    classify_nova_bundle_files,
    ensure_session_has_usable_signals,
    load_session_files,
)
from nova_services.signal_model import SessionSignals

from nova_desktop.workers.base_worker import BaseWorker, CancelledError
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


class PreprocessWorker(BaseWorker):
    """Background worker for loading and merging CSV files.

    Parameters
    ----------
    file_paths : list[str]
        One or more CSV file paths to load.

    Returns (via result signal)
    ---------------------------
    tuple[SessionSignals, list]
        ``(session_signals, metadata_lines)``
    """

    def __init__(
        self,
        file_paths: List[str],
        parent=None,
        *,
        cache_request: dict[str, Any] | None = None,
        provenance_scope: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._paths = file_paths
        self._cache_request = dict(cache_request) if cache_request else None
        self._provenance_scope = str(provenance_scope or "").strip() or None

    def _persist_parsed_cache(self, session_signals: SessionSignals) -> None:
        """Persist parsed-session cache on the worker thread when requested."""
        request = self._cache_request or {}
        recording_id = str(request.get("recording_id") or "").strip()
        study_path = request.get("study_path")
        if not recording_id or not study_path:
            return

        source_hashes = request.get("source_hashes")
        source_paths = request.get("source_paths") or []
        if not source_hashes and source_paths:
            self.check_cancelled()
            self.progress.emit(96, 100, "Hashing source files...")
            from nova_services.study_service import compute_source_hashes

            source_hashes = compute_source_hashes(list(source_paths))
        if source_hashes:
            setattr(session_signals, "_nova_source_hashes", dict(source_hashes))

        file_hashes = request.get("file_hashes") or source_hashes
        if not file_hashes:
            return

        try:
            self.check_cancelled()
            self.progress.emit(98, 100, "Saving parsed signal cache...")
            from nova_services.cache_service import save_parsed_session

            kwargs = {}
            parse_config_hash = request.get("parse_config_hash")
            if parse_config_hash:
                kwargs["parse_config_hash"] = parse_config_hash
            save_parsed_session(
                recording_id,
                session_signals,
                session_signals.session_metadata,
                dict(file_hashes),
                study_path,
                **kwargs,
            )
            diag.event(
                "worker.preprocess.cache_saved",
                {
                    "recording_id": recording_id,
                    "n_signals": len(session_signals.signals),
                    "n_raw_signals": len(session_signals.raw_signals or {}),
                },
            )
        except CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to write parsed cache for '%s': %s",
                recording_id,
                exc,
            )
            diag.event(
                "worker.preprocess.cache_save_failed",
                {"recording_id": recording_id, "error": str(exc)},
                level="warn",
            )

    def do_work(self) -> Tuple[SessionSignals, list]:
        diag.event("worker.preprocess.started", {
            "n_files": len(self._paths),
        })
        total = 2
        self.progress.emit(0, total, "Classifying files...")

        typed_paths = classify_nova_bundle_files(self._paths)

        self.progress.emit(1, total, "Loading and parsing...")

        # Build native SessionSignals (each signal on its own time axis)
        cache_recording_id = str(
            (getattr(self, "_cache_request", None) or {}).get(
                "recording_id",
                "",
            )
            or ""
        ).strip()
        effective_scope = (
            cache_recording_id
            or getattr(self, "_provenance_scope", None)
        )
        session_signals = ensure_session_has_usable_signals(
            load_session_files(
                typed_paths,
                provenance_scope=effective_scope,
            ),
            source_label="Selected files",
        )
        self.check_cancelled()
        persist_cache = getattr(self, "_persist_parsed_cache", None)
        if callable(persist_cache):
            persist_cache(session_signals)

        self.progress.emit(total, total, "Preprocessing complete")
        diag.event("worker.preprocess.completed", {
            "n_signals": len(session_signals.signals),
        })
        return session_signals, session_signals.session_metadata
