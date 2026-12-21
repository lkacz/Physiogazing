"""
Centralised factory for building AI chat contexts.

Every entry point that opens an AI Chat dialog should go through
:func:`build_chat_context` rather than assembling parameters ad-hoc.
This ensures consistent snapshot building, methods/provenance handling,
and system message construction across all integration points (main
chat, export review, correction sandbox, future additions).

No Qt imports — this module is pure logic.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


# ── context descriptor ──────────────────────────────────────────────

@dataclass
class AIChatContext:
    """Everything needed to create or refresh an AIChatDialog.

    Produced by :func:`build_chat_context`.  Consumed by
    ``MainWindow._on_open_ai_chat_from_context`` or by any caller
    that creates an ``AIChatDialog`` directly.
    """

    system_message: str
    snapshot_fn: Callable[..., Dict[str, Any]]
    snapshot_kwargs: Dict[str, Any] = field(default_factory=lambda: {"scope": "study", "mode": "forensic"})
    system_message_fn: Callable[..., str] | None = None
    artifacts_fn: Callable[[], tuple[str | None, str | None]] | None = None
    draft_message: str = ""
    methods_text: str | None = None
    provenance_text: str | None = None
    study_path: str | None = None
    study_name: str = ""
    app_state: Any = None
    main_window: Any = None
    enable_tools: bool = True
    reference_map: Any = None


# ── helpers ─────────────────────────────────────────────────────────

def _get_methods_and_provenance(
    app_state: Any,
    study: Any,
) -> tuple[str | None, str | None]:
    """Generate methods and provenance text from app state.

    Always regenerates from the current authoritative state so the AI
    artifacts do not drift behind the live snapshot. Returns
    ``(methods, provenance)``.
    """
    from nova_services.llm_state_snapshot import (
        generate_methods_for_prompt,
        generate_provenance_for_prompt,
    )

    methods = None
    if app_state is not None:
        methods = generate_methods_for_prompt(app_state, study)

    provenance = None
    if app_state is not None:
        provenance = generate_provenance_for_prompt(app_state, study)

    return methods, provenance


def _provider_safe_artifact_text(
    value: str | None,
    *,
    reference_map: Any = None,
    redact_paths: bool = True,
) -> str | None:
    """Redact registered identifiers and paths in provider-bound artifacts."""
    if value is None:
        return None
    text = str(value)
    if reference_map is not None:
        text = str(reference_map.redact_known(text))
    if redact_paths:
        from nova_services.support_bundle import sanitize_support_text

        text = sanitize_support_text(text)
    return text


def _make_artifacts_fn(
    app_state: Any,
    study_fn: Callable[[], Any],
    *,
    reference_map: Any = None,
    redact_paths: bool = True,
) -> Callable[[], tuple[str | None, str | None]]:
    """Return a closure that fetches fresh methods + provenance.

    ``study_fn`` is a zero-arg callable returning the current study
    object (e.g., ``lambda: self._study``).  This avoids capturing a
    stale reference when the study is replaced.
    """
    from nova_services.llm_state_snapshot import (
        generate_methods_for_prompt,
        generate_provenance_for_prompt,
    )

    def _refresh() -> tuple[str | None, str | None]:
        if app_state is None:
            return None, None
        study = study_fn()
        m = generate_methods_for_prompt(app_state, study)
        p = generate_provenance_for_prompt(app_state, study)
        return (
            _provider_safe_artifact_text(
                m,
                reference_map=reference_map,
                redact_paths=redact_paths,
            ),
            _provider_safe_artifact_text(
                p,
                reference_map=reference_map,
                redact_paths=redact_paths,
            ),
        )

    return _refresh


# ── context builders ────────────────────────────────────────────────

_SAFE_SNAPSHOT_DEFAULTS = {
    "redact_paths": True,
    "pseudonymize_ids": True,
    "omit_demographics": True,
}


def _provider_export_redaction_candidates(
    export_result: Dict[str, Any],
    study: Any,
    study_path: str | None,
) -> tuple[str, ...]:
    """Collect identifiers/path fragments that free-text export messages echo."""
    candidates: set[str] = set()

    def _add(value: Any, *, include_basename: bool = False) -> None:
        text = str(value or "").strip()
        if len(text) < 3:
            return
        candidates.add(text)
        if include_basename:
            basename = text.replace("\\", "/").rsplit("/", 1)[-1]
            if basename:
                candidates.add(basename)

    _add(study_path, include_basename=True)
    if isinstance(export_result, dict):
        _add(export_result.get("manifest_path"), include_basename=True)
        raw_paths = export_result.get("paths", []) or []
        if isinstance(raw_paths, (str, bytes)):
            raw_paths = [raw_paths]
        for path in raw_paths:
            _add(path, include_basename=True)

    if study is not None:
        _add(getattr(study, "study_name", ""))
        participants = getattr(study, "participants", {})
        if isinstance(participants, dict):
            for participant_key, participant in participants.items():
                _add(participant_key)
                _add(getattr(participant, "id", ""))
                sessions = getattr(participant, "sessions", {})
                if not isinstance(sessions, dict):
                    continue
                for session_key, session in sessions.items():
                    _add(session_key)
                    _add(getattr(session, "label", ""))
                    for recording in getattr(session, "recordings", []) or []:
                        _add(getattr(recording, "id", ""))
                        for source_path in (
                            getattr(recording, "source_paths", []) or []
                        ):
                            _add(source_path, include_basename=True)

    return tuple(sorted(candidates, key=len, reverse=True))


def _privacy_safe_snapshot_kwargs(
    snapshot_kwargs: Dict[str, Any] | None,
    *,
    scope: str,
    mode: str,
) -> Dict[str, Any]:
    """Return snapshot kwargs with safe privacy defaults for provider-bound AI."""
    kwargs = dict(snapshot_kwargs or {})
    kwargs.setdefault("scope", scope)
    kwargs.setdefault("mode", mode)
    for key, value in _SAFE_SNAPSHOT_DEFAULTS.items():
        kwargs.setdefault(key, value)
    return kwargs


def build_chat_context(
    *,
    snapshot_fn: Callable[..., Dict[str, Any]],
    snapshot_kwargs: Dict[str, Any] | None = None,
    snapshot: Dict[str, Any] | None = None,
    app_state: Any = None,
    main_window: Any = None,
    study_fn: Callable[[], Any] | None = None,
    study_path: str | None = None,
    study_name: str = "",
    draft_message: str = "",
    methods_text: str | None = None,
    provenance_text: str | None = None,
    enable_tools: bool = True,
    reference_map: Any = None,
) -> AIChatContext:
    """Build context for a regular AI chat session.

    This is the standard entry point used by ``Ctrl+Shift+A`` and by
    the Guidance→Chat handoff.

    Parameters
    ----------
    snapshot : dict, optional
        Pre-built snapshot (e.g., from the Guidance dialog).  When
        provided, ``snapshot_fn`` is NOT called for the initial system
        message — only for future refreshes.
    methods_text, provenance_text : str, optional
        Pre-built texts (e.g., from the Guidance dialog).  When
        provided, generation from ``app_state`` is skipped.
    """
    from nova_desktop.llm_prompt_builder import build_chat_system_message

    kwargs = _privacy_safe_snapshot_kwargs(
        snapshot_kwargs, scope="study", mode="forensic",
    )
    if reference_map is None:
        from nova_services.llm_state_snapshot import OpaqueReferenceMap

        reference_map = OpaqueReferenceMap()
    kwargs["reference_map"] = reference_map

    if snapshot is None:
        snapshot = snapshot_fn(**kwargs)
    study = study_fn() if study_fn else None
    methods = methods_text
    provenance = provenance_text
    if methods is None or provenance is None:
        gen_m, gen_p = _get_methods_and_provenance(app_state, study)
        if methods is None:
            methods = gen_m
        if provenance is None:
            provenance = gen_p
    methods = _provider_safe_artifact_text(
        methods,
        reference_map=reference_map,
        redact_paths=bool(kwargs.get("redact_paths", True)),
    )
    provenance = _provider_safe_artifact_text(
        provenance,
        reference_map=reference_map,
        redact_paths=bool(kwargs.get("redact_paths", True)),
    )

    system_message = build_chat_system_message(
        snapshot,
        methods_text=methods,
        provenance_text=provenance,
    )

    def _system_message_fn(
        snap: Dict[str, Any],
        *,
        methods_text: str | None = None,
        provenance_text: str | None = None,
        **_kw: Any,
    ) -> str:
        return build_chat_system_message(
            snap,
            methods_text=methods_text,
            provenance_text=provenance_text,
        )

    artifacts_fn = (
        _make_artifacts_fn(
            app_state,
            study_fn,
            reference_map=reference_map,
            redact_paths=bool(kwargs.get("redact_paths", True)),
        )
        if app_state is not None and study_fn is not None
        else None
    )

    return AIChatContext(
        system_message=system_message,
        snapshot_fn=snapshot_fn,
        snapshot_kwargs=kwargs,
        system_message_fn=_system_message_fn,
        artifacts_fn=artifacts_fn,
        draft_message=draft_message,
        methods_text=methods,
        provenance_text=provenance,
        study_path=study_path,
        study_name=study_name,
        app_state=app_state,
        main_window=main_window,
        enable_tools=enable_tools,
        reference_map=reference_map,
    )


def build_export_review_context(
    *,
    snapshot_fn: Callable[..., Dict[str, Any]],
    export_result: Dict[str, Any],
    app_state: Any = None,
    main_window: Any = None,
    study_fn: Callable[[], Any] | None = None,
    study_path: str | None = None,
    study_name: str = "",
) -> AIChatContext:
    """Build context for AI review of export results."""
    from nova_desktop.llm_prompt_builder import (
        build_chat_system_message,
        build_export_review_text,
    )

    kwargs = _privacy_safe_snapshot_kwargs(
        None, scope="export", mode="forensic",
    )
    from nova_services.llm_state_snapshot import OpaqueReferenceMap
    reference_map = OpaqueReferenceMap()
    kwargs["reference_map"] = reference_map
    snapshot = snapshot_fn(**kwargs)
    study = study_fn() if study_fn else None
    methods, provenance = _get_methods_and_provenance(app_state, study)
    methods = _provider_safe_artifact_text(
        methods, reference_map=reference_map, redact_paths=True,
    )
    provenance = _provider_safe_artifact_text(
        provenance, reference_map=reference_map, redact_paths=True,
    )
    # Export results are assembled from filesystem paths, imported metadata,
    # validator messages, and arbitrary issue/detail strings.  They cross the
    # provider boundary here, outside the already-redacted state snapshot, so
    # sanitize a copy recursively before rendering it into the system prompt.
    # Keep ``build_export_review_text`` itself unchanged for local-only uses.
    from nova_services.support_bundle import sanitize_support_payload

    extra_redactions = _provider_export_redaction_candidates(
        export_result,
        study,
        study_path,
    )
    sanitized_export_result = sanitize_support_payload(
        export_result,
        extra_redactions=extra_redactions,
    )
    if not isinstance(sanitized_export_result, dict):
        sanitized_export_result = {}
    export_review_text = build_export_review_text(sanitized_export_result)

    system_message = build_chat_system_message(
        snapshot,
        methods_text=methods,
        provenance_text=provenance,
        export_review_text=export_review_text,
    )

    # On refresh, regenerate with fresh export review text (captured
    # in the closure so the same export result is used each time).
    def _system_message_fn(
        snap: Dict[str, Any],
        *,
        methods_text: str | None = None,
        provenance_text: str | None = None,
        **_kw: Any,
    ) -> str:
        return build_chat_system_message(
            snap,
            methods_text=methods_text,
            provenance_text=provenance_text,
            export_review_text=export_review_text,
        )

    # Draft message based on export outcome
    blocked = export_result.get("blocked", False)
    issues = export_result.get("issues", [])
    warnings = export_result.get("warnings", [])
    if blocked:
        draft = (
            "My export was blocked. Review the export results above "
            "and tell me what went wrong and how to fix it."
        )
    elif issues or warnings:
        draft = (
            "My export completed with warnings. Review the export "
            "results above and let me know if any issues need attention."
        )
    else:
        draft = (
            "My export just completed. Review the results above and "
            "let me know if everything looks correct for publication."
        )

    artifacts_fn = (
        _make_artifacts_fn(
            app_state,
            study_fn,
            reference_map=reference_map,
            redact_paths=True,
        )
        if app_state is not None and study_fn is not None
        else None
    )

    return AIChatContext(
        system_message=system_message,
        snapshot_fn=snapshot_fn,
        snapshot_kwargs=kwargs,
        system_message_fn=_system_message_fn,
        artifacts_fn=artifacts_fn,
        draft_message=draft,
        methods_text=methods,
        provenance_text=provenance,
        study_path=study_path,
        study_name=study_name,
        app_state=app_state,
        main_window=main_window,
        enable_tools=True,
        reference_map=reference_map,
    )


def build_sandbox_context(
    *,
    snapshot_fn: Callable[..., Dict[str, Any]],
    sandbox_state_fn: Callable[[], Dict[str, Any]],
    signal_name: str,
    app_state: Any = None,
    main_window: Any = None,
    study_fn: Callable[[], Any] | None = None,
    study_path: str | None = None,
    study_name: str = "",
) -> AIChatContext:
    """Build context for an AI chat opened from the Correction Sandbox.

    ``sandbox_state_fn`` is a zero-arg callable that captures the
    current sandbox state (settings, burden, multiverse results).
    It is re-called on every context refresh so the AI always sees
    the latest sandbox state.
    """
    from nova_desktop.llm_prompt_builder import build_sandbox_chat_system_message

    kwargs = _privacy_safe_snapshot_kwargs(
        None, scope="study", mode="forensic",
    )
    from nova_services.llm_state_snapshot import OpaqueReferenceMap
    reference_map = OpaqueReferenceMap()
    kwargs["reference_map"] = reference_map
    snapshot = snapshot_fn(**kwargs)
    opaque_signal_name = reference_map.opaque("signal", signal_name)

    def _provider_sandbox_snapshot() -> Dict[str, Any]:
        """Redact the live sandbox state without mutating its local UI copy."""
        raw_snapshot = sandbox_state_fn()
        if not isinstance(raw_snapshot, dict):
            logger.warning("Correction Sandbox returned a non-object snapshot")
            return {"sandbox_state": "unavailable"}
        return reference_map.redact_known(raw_snapshot)

    sandbox_snapshot = _provider_sandbox_snapshot()
    study = study_fn() if study_fn else None
    methods, provenance = _get_methods_and_provenance(app_state, study)
    methods = _provider_safe_artifact_text(
        methods, reference_map=reference_map, redact_paths=True,
    )
    provenance = _provider_safe_artifact_text(
        provenance, reference_map=reference_map, redact_paths=True,
    )

    system_message = build_sandbox_chat_system_message(
        snapshot,
        sandbox_snapshot,
        methods_text=methods,
        provenance_text=provenance,
    )

    def _system_message_fn(
        snap: Dict[str, Any],
        *,
        methods_text: str | None = None,
        provenance_text: str | None = None,
        **_kw: Any,
    ) -> str:
        return build_sandbox_chat_system_message(
            snap,
            _provider_sandbox_snapshot(),
            methods_text=methods_text,
            provenance_text=provenance_text,
        )

    artifacts_fn = (
        _make_artifacts_fn(
            app_state,
            study_fn,
            reference_map=reference_map,
            redact_paths=True,
        )
        if app_state is not None and study_fn is not None
        else None
    )

    return AIChatContext(
        system_message=system_message,
        snapshot_fn=snapshot_fn,
        snapshot_kwargs=kwargs,
        system_message_fn=_system_message_fn,
        artifacts_fn=artifacts_fn,
        draft_message=(
            "I'm in the Correction Sandbox working on "
            f"{opaque_signal_name}. "
        ),
        methods_text=methods,
        provenance_text=provenance,
        study_path=study_path,
        study_name=study_name,
        app_state=app_state,
        main_window=main_window,
        reference_map=reference_map,
        enable_tools=False,  # Sandbox is isolated — no pipeline actions
    )


def build_autonomy_context(
    *,
    observation_fn: Callable[..., Dict[str, Any]],
    app_state: Any = None,
    main_window: Any = None,
    study_fn: Callable[[], Any] | None = None,
    study_path: str | None = None,
    study_name: str = "",
) -> AIChatContext:
    """Build context for the autonomy planner.

    Uses a compact recording-scope observation and the autonomy-specific
    system message (science reference + operating rules, no heavy
    reference docs).  Tools are enabled.
    """
    from nova_desktop.llm_prompt_builder import build_autonomy_system_message
    from nova_services.llm_state_snapshot import OpaqueReferenceMap

    reference_map = OpaqueReferenceMap()

    def _safe_observation_fn(**kwargs: Any) -> Dict[str, Any]:
        scope = str(kwargs.get("scope", "recording") or "recording")
        pseudonymize_ids = bool(kwargs.get("pseudonymize_ids", True))
        requested_reference_map = kwargs.get("reference_map", reference_map)
        call_kwargs: Dict[str, Any] = {}
        try:
            signature = inspect.signature(observation_fn)
        except (TypeError, ValueError):
            call_kwargs = {
                "scope": scope,
                "pseudonymize_ids": pseudonymize_ids,
                "reference_map": requested_reference_map,
            }
        else:
            params = signature.parameters
            accepts_kwargs = any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in params.values()
            )
            if accepts_kwargs or "scope" in params:
                call_kwargs["scope"] = scope
            if accepts_kwargs or "pseudonymize_ids" in params:
                call_kwargs["pseudonymize_ids"] = pseudonymize_ids
            if accepts_kwargs or "reference_map" in params:
                call_kwargs["reference_map"] = requested_reference_map
        return observation_fn(**call_kwargs)

    observation = _safe_observation_fn(
        scope="recording",
        pseudonymize_ids=True,
        reference_map=reference_map,
    )
    study = study_fn() if study_fn else None
    methods, provenance = _get_methods_and_provenance(app_state, study)
    methods = _provider_safe_artifact_text(
        methods, reference_map=reference_map, redact_paths=True,
    )
    provenance = _provider_safe_artifact_text(
        provenance, reference_map=reference_map, redact_paths=True,
    )

    system_message = build_autonomy_system_message(
        observation,
        methods_text=methods,
        provenance_text=provenance,
    )

    def _system_message_fn(
        snap: Dict[str, Any],
        *,
        methods_text: str | None = None,
        provenance_text: str | None = None,
        **_kw: Any,
    ) -> str:
        return build_autonomy_system_message(
            snap,
            methods_text=methods_text,
            provenance_text=provenance_text,
        )

    artifacts_fn = (
        _make_artifacts_fn(
            app_state,
            study_fn,
            reference_map=reference_map,
            redact_paths=True,
        )
        if app_state is not None and study_fn is not None
        else None
    )

    return AIChatContext(
        system_message=system_message,
        snapshot_fn=_safe_observation_fn,
        snapshot_kwargs={
            "scope": "recording",
            "pseudonymize_ids": True,
            "reference_map": reference_map,
        },
        system_message_fn=_system_message_fn,
        artifacts_fn=artifacts_fn,
        draft_message="",
        methods_text=methods,
        provenance_text=provenance,
        study_path=study_path,
        study_name=study_name,
        app_state=app_state,
        main_window=main_window,
        enable_tools=True,
        reference_map=reference_map,
    )
