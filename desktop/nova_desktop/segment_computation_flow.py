"""Rehydration of stored segment results for the active recording.

Segment computation itself is launched by ``MainWindow._compute_segments``
and finalised by ``MainWindow._on_segments_done``; this module only restores
previously computed results.
"""

from __future__ import annotations

import logging

from nova_services.segment_result_persistence import (
    build_segment_results_context,
    deserialize_segment_results,
    validate_segment_results_context,
)

logger = logging.getLogger(__name__)


def restore_segment_results_for_recording(window, recording_id) -> bool:
    """Rehydrate the active recording's stored segment results into live state.

    Returns ``True`` when stored results were restored verbatim, ``False`` when
    there were none.  Display panels refresh via the ``segment_results_changed``
    signal emitted by the state setter.
    """
    study = getattr(window, "_study", None)
    key = str(recording_id or "").strip()
    if study is None or not key:
        window._state.segment_results = []
        return False

    analysis_state = getattr(study, "analysis_state", None)
    if not isinstance(analysis_state, dict):
        window._state.segment_results = []
        return False
    per_recording = analysis_state.get("per_recording")
    rec_state = per_recording.get(key) if isinstance(per_recording, dict) else None
    serialized = rec_state.get("segment_results") if isinstance(rec_state, dict) else None
    if not serialized:
        window._state.segment_results = []
        return False

    stored_context = (
        rec_state.get("segment_results_context")
        if isinstance(rec_state, dict)
        else None
    )
    try:
        current_context = build_segment_results_context(
            window._state,
            study,
            key,
            segment_results=serialized,
        )
    except Exception as exc:
        logger.warning(
            "Could not validate stored segment results for '%s': %s",
            key,
            exc,
        )
        window._state.segment_results = []
        return False
    context_valid, context_reason = validate_segment_results_context(
        stored_context,
        current_context,
    )
    if not context_valid:
        logger.warning(
            "Stored segment results for '%s' were invalidated because their "
            "source/configuration context is not reusable: %s.",
            key,
            context_reason,
        )
        window._state.segment_results = []
        return False

    try:
        results = deserialize_segment_results(
            serialized,
            window._state.segment_defs,
        )
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "Could not restore stored segment results for '%s': %s",
            key,
            exc,
        )
        try:
            from nova_services.diagnostic_recorder import diag

            diag.event(
                "segments.results_restore_failed",
                {
                    "recording_id": key,
                    "error": str(exc),
                    "error_class": type(exc).__name__,
                },
                level="error",
            )
        except Exception:
            logger.debug(
                "Could not record segment-results restore diagnostic",
                exc_info=True,
            )
        window._state.segment_results = []
        return False

    window._state.segment_results = results
    if results:
        try:
            from nova_services.diagnostic_recorder import diag
            from nova_services.segment_result_persistence import (
                record_segment_results_provenance,
            )

            record_segment_results_provenance(results, scope=key)

            from nova_services.provenance_payloads import (
                provenance_scope,
                segment_signal_payload,
            )

            restored_session = getattr(
                window._state,
                "native_session_signals",
                None,
            )
            restored_signals = getattr(restored_session, "signals", {}) or {}
            for signal_id, signal in restored_signals.items():
                signal_scope = provenance_scope(signal)
                if signal_scope and signal_scope != key:
                    raise RuntimeError(
                        "Restored segment results scope does not match signal "
                        f"scope: results={key!r}, signal={signal_scope!r}."
                    )
                signal._provenance_scope = key
                diag.provenance.record_output(
                    "segments",
                    signal_id,
                    segment_signal_payload(signal),
                    scope=key,
                )

            diag.event(
                "segments.results_restored_verbatim",
                {
                    "recording_id": key,
                    "n_segments": len(results),
                },
            )
        except Exception as exc:
            logger.error(
                "Validated segment results for '%s' could not be anchored "
                "to the runtime provenance chain: %s",
                key,
                exc,
                exc_info=True,
            )
            window._state.segment_results = []
            return False
    return bool(results)
