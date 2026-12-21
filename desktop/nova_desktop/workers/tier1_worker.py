"""
Tier1Worker — background QThread for raw signal processing (ECG peaks, accel/gyro epochs).
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from nova_research.tier1_config import Tier1Config
from nova_services.diagnostic_recorder import diag
from nova_services.signal_model import SessionSignals
from nova_services.tier1_orchestrator import Tier1Result, run_tier1

from nova_desktop.workers.base_worker import BaseWorker, CancelledError

logger = logging.getLogger(__name__)


class Tier1Worker(BaseWorker):
    """Background worker that runs the Tier 1 raw signal pipeline.

    Processes all raw channels in the session (ECG → IBI/HR, accel/gyro
    → epoch features) and injects derived beat-level signals into
    ``session.signals`` so the existing Tier 2 pipeline can proceed.

    Parameters
    ----------
    session : SessionSignals
        Session with populated ``raw_signals``.  The orchestrator
        mutates ``session.signals`` in-place.
    config : Tier1Config
        Processing configuration.
    edits : dict[str, Tier1EditsStore], optional
        Per-channel manual peak edits.  Deep-copied by the caller
        for thread safety.

    Returns (via result signal)
    ---------------------------
    Tier1Result
        Quality reports, ECG detection results, epoch features,
        and the count of derived signals injected.
    """

    def __init__(
        self,
        session: SessionSignals,
        config: Tier1Config,
        *,
        only_channels: set[str] | None = None,
        edits: dict[str, Any] | None = None,
        cache_request: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._config = copy.deepcopy(config)
        self._only_channels = set(only_channels) if only_channels else None
        self._edits = copy.deepcopy(edits) if edits else None
        self._cache_request = copy.deepcopy(cache_request) if cache_request else None
        # Set once the parsed-session cache has been written from the
        # already-mutated session, so a later cancel can invalidate it.
        self._parsed_cache_written = False

    def _persist_cache(self, result: Tier1Result) -> None:
        """Persist Tier 1 caches on the worker thread.

        Cache persistence is a performance optimization.  A failed cache write
        should not turn a successful Tier 1 run into a user-visible failure.
        """
        request = self._cache_request or {}
        recording_id = str(request.get("recording_id") or "").strip()
        source_hashes = request.get("source_hashes")
        study_path = request.get("study_path")
        if not recording_id or not source_hashes or not study_path:
            return

        setattr(result, "cache_save_attempted", True)
        try:
            from nova_services.cache_service import (
                save_parsed_session,
                save_tier1_result,
            )

            if bool(request.get("save_parsed", True)):
                self.check_cancelled()
                self.progress.emit(100, 100, "Saving parsed signal cache...")
                kwargs = {}
                parse_config_hash = request.get("parse_config_hash")
                if parse_config_hash:
                    kwargs["parse_config_hash"] = parse_config_hash
                save_parsed_session(
                    recording_id,
                    self._session,
                    self._session.session_metadata,
                    source_hashes,
                    study_path,
                    **kwargs,
                )
                self._parsed_cache_written = True

            self.check_cancelled()
            self.progress.emit(100, 100, "Saving Tier 1 cache...")
            config_hash = str(getattr(result, "config_hash", "") or "")
            if not config_hash and getattr(result, "config_used", None) is not None:
                config_hash = result.config_used.compute_hash()
            save_tier1_result(
                recording_id,
                result,
                source_hashes,
                study_path,
                raw_signals=self._session.raw_signals,
                edits=self._edits,
                config_hash=config_hash,
            )
            setattr(result, "cache_save_ok", True)
            diag.event(
                "tier1.cache_saved",
                {
                    "recording_id": recording_id,
                    "n_signals": len(self._session.signals),
                    "n_raw_signals": len(self._session.raw_signals or {}),
                    "save_parsed": bool(request.get("save_parsed", True)),
                    "config_hash": config_hash,
                    "worker_thread": True,
                },
            )
        except CancelledError:
            raise
        except Exception as exc:
            setattr(result, "cache_save_ok", False)
            logger.warning(
                "Failed to write Tier 1 cache for '%s': %s",
                recording_id,
                exc,
            )
            diag.event(
                "tier1.cache_save_failed",
                {"recording_id": recording_id, "error": str(exc)},
                level="warn",
            )
            # A logged warning is not a surfaced warning.  Push the failure
            # onto the result so the status bar and the Tier 1 panel tell
            # the user the recording will be fully reprocessed next time.
            warnings = getattr(result, "warnings", None)
            if isinstance(warnings, list):
                warnings.append(
                    f"Tier 1 cache could not be saved for '{recording_id}' "
                    f"({exc}). This recording will be fully reprocessed the "
                    "next time it is opened."
                )

    def _rollback_injected_signals(
        self, signals_before: dict[str, Any],
    ) -> None:
        """Undo the orchestrator's in-place derived-signal injection.

        ``run_tier1`` rebinds ``session.signals`` on the LIVE session object
        (the caller deliberately passes no copy).  When the run is cancelled
        after that rebind, ``MainWindow._on_tier1_done`` never runs, so the
        derived signals would stay in the session with no recorded
        ``Tier1SettingsProvenance`` and a stale signal inventory.
        """
        leaked = sorted(set(self._session.signals) - set(signals_before))
        if not leaked:
            return
        self._session.signals = dict(signals_before)
        logger.warning(
            "Tier 1 cancelled: discarded %d derived signal(s) injected "
            "before cancellation (%s).",
            len(leaked),
            ", ".join(leaked[:5]),
        )
        diag.event(
            "tier1.cancel_rollback",
            {
                "n_discarded": len(leaked),
                "discarded_signals": leaked[:20],
            },
            level="warn",
        )
        self._invalidate_rolled_back_parsed_cache(leaked)

    def _invalidate_rolled_back_parsed_cache(self, leaked: list[str]) -> None:
        """Drop a parsed cache that was written from the mutated session.

        ``_persist_cache`` writes the parsed-session cache before the Tier 1
        result cache, so a cancel between the two leaves the derived signals
        serialized on disk while no Tier 1 result, provenance, or signal
        inventory was recorded.  Restoring the in-memory dict alone would
        therefore reload the same unprovenanced signals on the next open.
        """
        if not self._parsed_cache_written:
            return
        request = self._cache_request or {}
        recording_id = str(request.get("recording_id") or "").strip()
        study_path = request.get("study_path")
        if not recording_id or not study_path:
            return

        from nova_services.cache_service import invalidate_parsed_session

        try:
            removed = invalidate_parsed_session(recording_id, study_path)
        except OSError as exc:
            logger.error(
                "Tier 1 cancelled: could not invalidate the parsed cache for "
                "'%s' (%s).  It still holds %d unprovenanced derived signal(s) "
                "and will be reloaded on the next open.",
                recording_id,
                exc,
                len(leaked),
            )
            diag.event(
                "tier1.cancel_cache_invalidate_failed",
                {"recording_id": recording_id, "error": str(exc)},
                level="error",
            )
            return

        self._parsed_cache_written = False
        logger.warning(
            "Tier 1 cancelled: invalidated the parsed cache for '%s' — it was "
            "written from the session before the rollback.  The recording will "
            "be re-parsed on the next open.",
            recording_id,
        )
        diag.event(
            "tier1.cancel_cache_invalidated",
            {
                "recording_id": recording_id,
                "removed": bool(removed),
                "n_discarded": len(leaked),
            },
            level="warn",
        )

    def do_work(self) -> Tier1Result:
        self.progress.emit(0, 100, "Starting Tier 1 processing...")

        def _progress(msg: str, frac: float) -> None:
            self.check_cancelled()
            self.progress.emit(int(frac * 100), 100, msg)

        signals_before = dict(self._session.signals)
        try:
            result = run_tier1(
                self._session,
                self._config,
                progress_callback=_progress,
                only_channels=self._only_channels,
                edits=self._edits,
            )

            self._persist_cache(result)
        except CancelledError:
            self._rollback_injected_signals(signals_before)
            raise

        if self.isInterruptionRequested():
            # BaseWorker.run discards the payload and emits ``cancelled``
            # in this case, so the live session must not keep the injected
            # signals either.
            self._rollback_injected_signals(signals_before)
            raise CancelledError("Worker cancelled")

        self.progress.emit(100, 100, "Tier 1 complete")
        return result
