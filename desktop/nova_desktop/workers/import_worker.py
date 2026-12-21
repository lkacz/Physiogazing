"""Background worker for importing non-NOVA data files."""
from __future__ import annotations

import logging
from typing import Any

from nova_desktop.workers.base_worker import BaseWorker, CancelledError
from nova_services.diagnostic_recorder import diag
from nova_research.parsed_recording import ParsedRecording
from nova_services.import_profile import ColumnAssignment
from nova_services.io_service import (
    ensure_session_has_usable_signals,
    load_from_parsed_recording,
)
from nova_services.signal_model import SessionSignals

logger = logging.getLogger(__name__)


def build_session_signals_from_parsed(
    recording: ParsedRecording,
    mapping: dict[str, ColumnAssignment],
    *,
    progress_callback=None,
    provenance_scope: str | None = None,
) -> SessionSignals:
    """Build validated session signals from an already-parsed recording."""
    filename = recording.file_paths[0] if recording.file_paths else ""
    preview_hashes = getattr(recording, "source_hashes", None)
    if preview_hashes:
        from nova_services.study_service import compute_source_hashes

        if compute_source_hashes(recording.file_paths, use_cache=False) != preview_hashes:
            raise ValueError("The source changed after preview. Reopen the file and review it again.")
    session = ensure_session_has_usable_signals(
        load_from_parsed_recording(
            recording,
            mapping,
            filename=filename,
            progress_callback=progress_callback,
            provenance_scope=provenance_scope,
        ),
        source_label="Imported recording",
    )
    if preview_hashes:
        session._nova_source_hashes = dict(preview_hashes)
    return session


class ImportWorker(BaseWorker):
    """Parse an imported file and build SessionSignals in background.

    Parameters
    ----------
    recording : ParsedRecording
        Already-parsed recording from the import dialog.
    mapping : dict[str, ColumnAssignment]
        User-confirmed channel-to-category mapping.
    """

    def __init__(
        self,
        recording: ParsedRecording,
        mapping: dict[str, ColumnAssignment],
        parent: Any = None,
        *,
        cache_request: dict[str, Any] | None = None,
        provenance_scope: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._recording = recording
        self._mapping = mapping
        self._cache_request = dict(cache_request) if cache_request else None
        self._provenance_scope = str(provenance_scope or "").strip() or None

    def _persist_parsed_cache(self, session_signals: SessionSignals) -> None:
        """Persist parsed-session cache on the worker thread when requested."""
        request = self._cache_request or {}
        recording_id = str(request.get("recording_id") or "").strip()
        study_path = request.get("study_path")
        if not recording_id or not study_path:
            return

        source_hashes = getattr(session_signals, "_nova_source_hashes", None) or request.get("source_hashes")
        source_paths = request.get("source_paths") or []
        if not source_hashes and source_paths:
            self.check_cancelled()
            self.progress.emit(96, 100, "Hashing source files...")
            from nova_services.study_service import compute_source_hashes

            source_hashes = compute_source_hashes(list(source_paths))
        if not source_hashes:
            return
        setattr(session_signals, "_nova_source_hashes", dict(source_hashes))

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
                dict(source_hashes),
                study_path,
                **kwargs,
            )
            diag.event(
                "worker.import.cache_saved",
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
                "worker.import.cache_save_failed",
                {"recording_id": recording_id, "error": str(exc)},
                level="warn",
            )

    def do_work(self) -> SessionSignals:
        diag.event("worker.import.started", {
            "n_channels": len(getattr(self._recording, "channels", [])),
            "format": getattr(self._recording, "source_format", "unknown"),
        })
        self.progress.emit(0, 100, "Preparing signal build...")
        self.check_cancelled()

        def _progress(message: str, fraction: float) -> None:
            self.check_cancelled()
            bounded = max(0.0, min(1.0, float(fraction)))
            self.progress.emit(int(round(bounded * 95)), 100, message)

        session_signals = build_session_signals_from_parsed(
            self._recording,
            self._mapping,
            progress_callback=_progress,
            provenance_scope=str(
                (getattr(self, "_cache_request", None) or {}).get(
                    "recording_id",
                    "",
                )
                or ""
            ).strip() or getattr(self, "_provenance_scope", None),
        )
        self.check_cancelled()
        persist_cache = getattr(self, "_persist_parsed_cache", None)
        if callable(persist_cache):
            persist_cache(session_signals)

        self.progress.emit(100, 100, "Import complete")
        diag.event("worker.import.completed", {
            "n_signals": len(session_signals.signals),
            "n_raw_signals": len(session_signals.raw_signals),
        })
        return session_signals
