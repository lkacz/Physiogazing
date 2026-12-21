"""Background worker for one-item study-batch recording prefetch."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from nova_desktop.workers.base_worker import BaseWorker, CancelledError
from nova_desktop.workers.import_worker import build_session_signals_from_parsed
from nova_desktop.workers.preprocess_worker import PreprocessWorker
from nova_research.parsed_recording import ParsedRecording
from nova_services.import_profile import ColumnAssignment
from nova_services.io_service import IngestBlockedError
from nova_services.study_model import Recording

logger = logging.getLogger(__name__)

_IMPORTED_RECORDING_FORMATS = {"labchart_mat", "edf", "generic_text", "adicht"}
_GENERIC_TEXT_CONFIG_KEYS = frozenset({
    "header_row",
    "data_start_row",
    "delimiter",
    "decimal_separator",
    "encoding",
    "time_column",
    "sampling_rate",
    "marker_column",
    "columns_to_import",
})
# Malformed-row policy used by the interactive import dialog
# (nova_desktop/dialogs/import_dialog.py). Reload must parse with the exact
# same policy, otherwise a file that imported cleanly raises pandas
# ParserError on every later open. The skipped rows are not silent: the
# parser records them in ParsedRecording.import_warnings /
# import_diagnostics, which load_from_parsed_recording turns into ingest
# warnings on this path too.
_GENERIC_TEXT_ON_ERROR = "nan"


def load_generic_text_config(recording: Recording):
    """Return the persisted GenericTextConfig for a generic-text recording.

    Raises
    ------
    ValueError
        If the recording is missing explicit persisted parse settings or
        those settings are malformed. Generic-text reload must not silently
        drift to auto-detected defaults.
    """
    if recording.format != "generic_text":
        return None

    from nova_research.parsers_generic import GenericTextConfig

    stored_cfg = (recording.column_mapping or {}).get("__text_config__")
    if not isinstance(stored_cfg, dict):
        raise ValueError(
            f"Recording '{recording.id}' is missing its persisted text parse "
            "configuration. Re-open Import Data, confirm the parsing "
            "settings, and save the study before reloading this recording."
        )

    missing_keys = sorted(
        key for key in _GENERIC_TEXT_CONFIG_KEYS if key not in stored_cfg
    )
    if missing_keys:
        raise ValueError(
            f"Recording '{recording.id}' has incomplete persisted text parse "
            f"configuration (missing: {', '.join(missing_keys)}). Re-open "
            "Import Data, confirm the parsing settings, and save the study "
            "before reloading this recording."
        )

    try:
        return GenericTextConfig.from_dict(stored_cfg)
    except Exception as exc:
        raise ValueError(
            f"Recording '{recording.id}' has invalid persisted text parse "
            f"configuration: {exc}"
        ) from exc


def parse_recording_for_import(recording: Recording) -> ParsedRecording:
    """Parse one imported study recording into ParsedRecording.

    Known limitation: the underlying nova_research parsers take no
    cancellation callback, so a single large MAT/EDF/generic-text parse
    runs to completion even after the calling worker is interrupted.
    Callers must therefore treat this call as an uninterruptible block and
    check cancellation on either side of it. Making the parse itself
    interruptible requires a cancellation hook inside the parsers.
    """
    if not recording.source_paths:
        raise ValueError(f"Recording '{recording.id}' has no source files.")

    if recording.format == "labchart_mat":
        from nova_research.parsers_mat import parse_mat

        return parse_mat(recording.source_paths[0])

    if recording.format == "edf":
        from nova_research.parsers_edf import parse_edf

        return parse_edf(recording.source_paths[0])

    if recording.format == "adicht":
        from nova_research.parsers_adicht import parse_adicht

        return parse_adicht(recording.source_paths[0])

    if recording.format == "generic_text":
        from nova_research.parsers_generic import parse_generic_text

        cfg = load_generic_text_config(recording)
        return parse_generic_text(
            recording.source_paths[0],
            cfg,
            on_error=_GENERIC_TEXT_ON_ERROR,
        )

    raise ValueError(
        f"Recording '{recording.id}' has unsupported format '{recording.format}'."
    )


def build_import_mapping(
    recording: Recording,
) -> dict[str, ColumnAssignment]:
    """Rebuild stored channel mapping for ImportWorker."""
    if not recording.column_mapping:
        raise ValueError(
            f"Recording '{recording.id}' has no column mapping configured."
        )

    mapping: dict[str, ColumnAssignment] = {}
    for channel_name, info in recording.column_mapping.items():
        if channel_name.startswith("__"):
            continue
        if not isinstance(info, dict):
            continue
        mapping[channel_name] = ColumnAssignment(
            category=info.get("category"),
            unit=info.get("unit", ""),
        )

    if not mapping:
        raise ValueError(
            f"Recording '{recording.id}' has no usable column mapping configured."
        )
    return mapping


@dataclass
class StudyBatchPrefetchPayload:
    recording_id: str
    status: str
    load_mode: str | None = None
    payload: object | None = None
    reason: str | None = None
    from_cache: bool = False


class MappedImportWorker(BaseWorker):
    """Load a previously configured imported recording off the UI thread."""

    def __init__(
        self,
        recording: Recording,
        parent=None,
        *,
        cache_request: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self._recording = recording
        self._cache_request = dict(cache_request) if cache_request else None

    def _persist_parsed_cache(self, session_signals) -> None:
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
            self.progress.emit(96, 100, f"Hashing source files for {recording_id}...")
            from nova_services.study_service import compute_source_hashes

            source_hashes = compute_source_hashes(list(source_paths))
        if not source_hashes:
            return
        setattr(session_signals, "_nova_source_hashes", dict(source_hashes))

        try:
            self.check_cancelled()
            self.progress.emit(98, 100, f"Saving parsed cache for {recording_id}...")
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
        except CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Failed to write parsed cache for '%s': %s",
                recording_id,
                exc,
            )

    def do_work(self):
        rec = self._recording
        if not rec.source_paths:
            raise ValueError(f"Recording '{rec.id}' has no source files.")

        self.progress.emit(0, 100, f"Preparing import for {rec.id}...")
        mapping = build_import_mapping(rec)
        if rec.format == "generic_text":
            load_generic_text_config(rec)
        self.check_cancelled()

        self.progress.emit(25, 100, f"Parsing {rec.id}...")
        parsed = parse_recording_for_import(rec)
        self.check_cancelled()

        self.progress.emit(50, 100, f"Building signals for {rec.id}...")

        def _progress(message: str, fraction: float) -> None:
            self.check_cancelled()
            bounded = max(0.0, min(1.0, float(fraction)))
            current = 50 + int(round(bounded * 45))
            self.progress.emit(current, 100, f"{message} ({rec.id})")

        session_signals = build_session_signals_from_parsed(
            parsed,
            mapping,
            progress_callback=_progress,
            provenance_scope=rec.id,
        )
        self.check_cancelled()
        self._persist_parsed_cache(session_signals)

        self.progress.emit(100, 100, f"Import complete for {rec.id}")
        return session_signals


class _PreprocessProgressRelay:
    """Stand-in for a Qt progress signal that forwards to a plain callable."""

    def __init__(self, callback) -> None:
        self._callback = callback

    def emit(self, current: int, total: int, message: str) -> None:
        self._callback(current, total, message)


class _PreprocessCallHost:
    """Run ``PreprocessWorker.do_work`` on an already-running worker thread.

    ``PreprocessWorker.do_work`` only reads ``_paths`` / ``_provenance_scope``
    / ``_cache_request`` and calls ``progress.emit`` and ``check_cancelled``,
    so the prefetch worker drives that body directly instead of constructing a
    second QThread. A nested QThread is never started, so its interruption
    flag is never set: its ``check_cancelled`` is dead and its ``progress``
    signal has no receiver, which means cancelling the prefetch would not stop
    the load. Re-implementing the file-classification rules here instead would
    let the two copies drift.
    """

    def __init__(
        self,
        paths,
        *,
        provenance_scope: str | None,
        progress_callback,
        should_cancel,
    ) -> None:
        self._paths = list(paths)
        self._provenance_scope = provenance_scope
        self._cache_request = None
        self._should_cancel = should_cancel
        self.progress = _PreprocessProgressRelay(progress_callback)

    def check_cancelled(self) -> None:
        self._should_cancel()


class StudyBatchPrefetchWorker(BaseWorker):
    """Prepare one recording ahead of the current batch item."""

    def __init__(self, recording: Recording, parent=None) -> None:
        super().__init__(parent)
        self._recording = recording

    def do_work(self) -> StudyBatchPrefetchPayload:
        rec = self._recording
        self.progress.emit(0, 3, f"Prefetching {rec.id}...")
        self.check_cancelled()

        if rec.format == "finapres_csv":
            if not rec.source_paths:
                return StudyBatchPrefetchPayload(
                    recording_id=rec.id,
                    status="blocked",
                    reason=f"Recording '{rec.id}' has no source files.",
                )

            def _relay_preprocess_progress(
                current: int,
                total: int,
                message: str,
            ) -> None:
                self.check_cancelled()
                self.progress.emit(1, 3, f"{message} ({rec.id})")

            try:
                payload = PreprocessWorker.do_work(
                    _PreprocessCallHost(
                        rec.source_paths,
                        provenance_scope=rec.id,
                        progress_callback=_relay_preprocess_progress,
                        should_cancel=self.check_cancelled,
                    )
                )
            except CancelledError:
                # Cancellation is not a load failure — let BaseWorker.run
                # emit `cancelled` instead of reporting a bogus payload.
                raise
            except IngestBlockedError as exc:
                return StudyBatchPrefetchPayload(
                    recording_id=rec.id,
                    status="blocked",
                    reason=str(exc),
                )
            except Exception as exc:
                logger.warning(
                    "Study-batch prefetch failed for '%s'",
                    rec.id,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
                return StudyBatchPrefetchPayload(
                    recording_id=rec.id,
                    status="failed",
                    reason=f"Recording '{rec.id}' could not be loaded: {exc}",
                )
            self.check_cancelled()
            self.progress.emit(3, 3, f"Prefetch ready for {rec.id}")
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="ready",
                load_mode="preprocess",
                payload=payload,
            )

        if rec.format not in _IMPORTED_RECORDING_FORMATS:
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="blocked",
                reason=(
                    f"Recording '{rec.id}' has unsupported format "
                    f"'{rec.format}'."
                ),
            )

        if not rec.source_paths:
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="blocked",
                reason=f"Recording '{rec.id}' has no source files.",
            )

        if not rec.column_mapping:
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="blocked",
                reason=(
                    f"Recording '{rec.id}' has no column mapping configured."
                ),
            )

        try:
            self.progress.emit(1, 3, f"Parsing {rec.id}...")
            parsed = parse_recording_for_import(rec)
            self.check_cancelled()
            mapping = build_import_mapping(rec)
            self.progress.emit(2, 3, f"Building signals for {rec.id}...")

            def _build_progress(message: str, fraction: float) -> None:
                self.check_cancelled()
                self.progress.emit(2, 3, f"{message} ({rec.id})")

            session_signals = build_session_signals_from_parsed(
                parsed,
                mapping,
                progress_callback=_build_progress,
                provenance_scope=rec.id,
            )
        except CancelledError:
            # Cancellation is not a parse failure — let BaseWorker.run emit
            # `cancelled` instead of reporting a bogus payload.
            raise
        except IngestBlockedError as exc:
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="blocked",
                reason=str(exc),
            )
        except ValueError as exc:
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="blocked",
                reason=str(exc),
            )
        except Exception as exc:
            logger.warning(
                "Study-batch prefetch failed for '%s'",
                rec.id,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            return StudyBatchPrefetchPayload(
                recording_id=rec.id,
                status="failed",
                reason=f"Recording '{rec.id}' could not be parsed: {exc}",
            )

        self.check_cancelled()
        self.progress.emit(3, 3, f"Prefetch ready for {rec.id}")
        return StudyBatchPrefetchPayload(
            recording_id=rec.id,
            status="ready",
            load_mode="import",
            payload=session_signals,
        )
