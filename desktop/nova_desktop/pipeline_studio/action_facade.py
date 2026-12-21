"""Validated state mutations used by Pipeline Studio interactions.

The canvas is a visual orchestration layer.  Any direct edit affordance
added here must flow through the same application state methods as the
existing dialogs, with explicit validation and clear rejection messages.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import re
from typing import Any

from nova_desktop.pipeline_studio.tier1_presets import (
    raw_signal_categories,
    tier1_preset_by_id,
)
from nova_desktop.pipeline_studio.workflow_presets import workflow_preset_by_id


IBI_ONLY_METHODS = frozenset({"nk2_rr_fix"})


@dataclass(frozen=True)
class PipelineStudioActionResult:
    """Result object for constrained Pipeline Studio mutations."""

    ok: bool
    message: str
    changed: bool = False
    action: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)


def validate_detection_profile_assignment(
    state: Any,
    signal_name: str,
    profile_name: str,
    *,
    allowed_signals: Iterable[str] | None = None,
) -> PipelineStudioActionResult:
    """Validate assigning a detection profile to one analysis signal."""

    signal_key = str(signal_name or "").strip()
    profile_key = str(profile_name or "").strip()
    action = "assign_detection_profile"
    if not signal_key:
        return PipelineStudioActionResult(
            False,
            "Cannot assign a detection profile: no signal was provided.",
            action=action,
        )
    if not profile_key:
        return PipelineStudioActionResult(
            False,
            f"Cannot assign a detection profile to {signal_key!r}: no profile was provided.",
            action=action,
        )

    if allowed_signals is not None:
        allowed = _normalised_signal_set(allowed_signals)
        if signal_key not in allowed:
            return PipelineStudioActionResult(
                False,
                (
                    f"Cannot assign profile {profile_key!r} to {signal_key!r}: "
                    "the signal is not in the current Pipeline Studio scope."
                ),
                action=action,
                details={"signal": signal_key, "profile": profile_key},
            )

    profiles = _profiles_from_state(state)
    if profile_key not in profiles:
        return PipelineStudioActionResult(
            False,
            f"Cannot assign unknown detection profile {profile_key!r}.",
            action=action,
            details={"signal": signal_key, "profile": profile_key},
        )

    settings = _profile_settings(profiles[profile_key])
    method = str(settings.get("method", "") or "").strip().lower()
    if method in IBI_ONLY_METHODS and not _looks_like_ibi_signal(signal_key):
        return PipelineStudioActionResult(
            False,
            (
                f"Cannot assign profile {profile_key!r} to {signal_key!r}: "
                f"{method} is IBI-only."
            ),
            action=action,
            details={
                "signal": signal_key,
                "profile": profile_key,
                "method": method,
            },
        )

    return PipelineStudioActionResult(
        True,
        f"Profile {profile_key!r} can be assigned to {signal_key!r}.",
        action=action,
        details={
            "signal": signal_key,
            "profile": profile_key,
            "method": method,
        },
    )


def assign_detection_profile(
    state: Any,
    signal_name: str,
    profile_name: str,
    *,
    allowed_signals: Iterable[str] | None = None,
) -> PipelineStudioActionResult:
    """Assign *profile_name* to *signal_name* through ``DesktopAppState``."""

    validation = validate_detection_profile_assignment(
        state,
        signal_name,
        profile_name,
        allowed_signals=allowed_signals,
    )
    if not validation.ok:
        return validation

    signal_key = str(validation.details.get("signal", signal_name))
    profile_key = str(validation.details.get("profile", profile_name))
    current = _mapping_from_state(state, "signal_profile_map").get(signal_key)
    if current == profile_key:
        return PipelineStudioActionResult(
            True,
            f"{signal_key!r} already uses detection profile {profile_key!r}.",
            changed=False,
            action=validation.action,
            details=validation.details,
        )

    setter = getattr(state, "set_signal_profile", None)
    if not callable(setter):
        return PipelineStudioActionResult(
            False,
            "Cannot assign a detection profile: application state does not expose set_signal_profile().",
            action=validation.action,
            details=validation.details,
        )

    try:
        setter(signal_key, profile_key)
    except Exception as exc:  # pragma: no cover - defensive boundary
        return PipelineStudioActionResult(
            False,
            f"Could not assign detection profile: {exc}",
            action=validation.action,
            details=validation.details,
        )

    return PipelineStudioActionResult(
        True,
        f"Assigned detection profile {profile_key!r} to {signal_key!r}.",
        changed=True,
        action=validation.action,
        details=validation.details,
    )


def set_signal_selected(
    state: Any,
    signal_name: str,
    selected: bool,
    *,
    available_signals: Iterable[str] | None = None,
    current_session_signals: Iterable[str] | None = None,
) -> PipelineStudioActionResult:
    """Include or remove one signal from the study-wide analysis selection."""

    action = "set_signal_selected"
    signal_key = str(signal_name or "").strip()
    if not signal_key:
        return PipelineStudioActionResult(
            False,
            "Cannot update Signal Selection: no signal was provided.",
            action=action,
        )

    available = _available_signal_order(
        state,
        explicit=available_signals,
        fallback=current_session_signals,
    )
    if available and signal_key not in set(available):
        return PipelineStudioActionResult(
            False,
            (
                f"Cannot update Signal Selection for {signal_key!r}: "
                "the signal is not in the current study inventory."
            ),
            action=action,
            details={"signal": signal_key, "selected": bool(selected)},
        )

    current_study = _current_study_selection(state, available)
    current_set = set(current_study)
    if selected and signal_key in current_set:
        return PipelineStudioActionResult(
            True,
            f"{signal_key!r} is already selected for analysis.",
            changed=False,
            action=action,
            details={
                "signal": signal_key,
                "selected": True,
                "study_selected_signals": tuple(current_study),
            },
        )
    if not selected and signal_key not in current_set:
        return PipelineStudioActionResult(
            True,
            f"{signal_key!r} is already outside the analysis selection.",
            changed=False,
            action=action,
            details={
                "signal": signal_key,
                "selected": False,
                "study_selected_signals": tuple(current_study),
            },
        )

    if selected:
        updated_study = _ordered_unique(
            [*current_study, signal_key],
            reference_order=available,
        )
        added: tuple[str, ...] = (signal_key,)
        removed: tuple[str, ...] = ()
        message = f"Selected {signal_key!r} for analysis."
    else:
        updated_study = [name for name in current_study if name != signal_key]
        added = ()
        removed = (signal_key,)
        message = f"Removed {signal_key!r} from analysis selection."

    session_order = _current_session_signal_order(
        state,
        explicit=current_session_signals,
        fallback=available,
    )
    session_set = set(session_order)
    updated_session = [name for name in updated_study if name in session_set]

    try:
        setattr(state, "study_selected_signals", list(updated_study))
        setattr(state, "selected_signals", list(updated_session))
        active_signal = str(getattr(state, "active_signal", "") or "")
        if active_signal and active_signal not in updated_session:
            setattr(state, "active_signal", updated_session[0] if updated_session else "")
    except Exception as exc:  # pragma: no cover - defensive boundary
        return PipelineStudioActionResult(
            False,
            f"Could not update Signal Selection: {exc}",
            action=action,
            details={"signal": signal_key, "selected": bool(selected)},
        )

    _emit_signal_change_if_available(state, added, removed)
    return PipelineStudioActionResult(
        True,
        message,
        changed=True,
        action=action,
        details={
            "signal": signal_key,
            "selected": bool(selected),
            "study_selected_signals": tuple(updated_study),
            "selected_signals": tuple(updated_session),
            "added": added,
            "removed": removed,
        },
    )


def validate_tier1_preset_application(
    state: Any,
    preset_id: str,
    *,
    signal_id: str = "",
    available_raw_signals: Mapping[str, str] | None = None,
) -> PipelineStudioActionResult:
    """Validate applying a Tier 1 preset to a recording or raw channel."""

    action = "apply_tier1_preset"
    preset_key = str(preset_id or "").strip()
    preset = tier1_preset_by_id(preset_key)
    if preset is None:
        return PipelineStudioActionResult(
            False,
            f"Cannot apply unknown Tier 1 preset {preset_key!r}.",
            action=action,
            details={"preset": preset_key},
        )

    active_recording = str(getattr(state, "active_recording", "") or "").strip()
    if not active_recording:
        return PipelineStudioActionResult(
            False,
            "Cannot apply a Tier 1 preset until a recording is active.",
            action=action,
            details={"preset": preset_key, "category": preset.category},
        )

    raw_map = _raw_category_map(state, explicit=available_raw_signals)
    if not raw_map:
        return PipelineStudioActionResult(
            False,
            "Cannot apply a Tier 1 preset: no raw Tier 1 channels are loaded.",
            action=action,
            details={"preset": preset_key, "category": preset.category},
        )

    target_signal = str(signal_id or "").strip()
    if target_signal:
        target_category = raw_map.get(target_signal)
        if target_category is None:
            return PipelineStudioActionResult(
                False,
                f"Cannot apply Tier 1 preset {preset.title!r}: raw channel {target_signal!r} is not loaded.",
                action=action,
                details={"preset": preset_key, "signal_id": target_signal},
            )
        if target_category != preset.category:
            return PipelineStudioActionResult(
                False,
                (
                    f"Cannot apply {preset.title!r} to {target_signal!r}: "
                    f"preset is for {preset.category.upper()} but channel is {target_category.upper()}."
                ),
                action=action,
                details={
                    "preset": preset_key,
                    "signal_id": target_signal,
                    "preset_category": preset.category,
                    "target_category": target_category,
                },
            )
    elif preset.category not in set(raw_map.values()):
        return PipelineStudioActionResult(
            False,
            (
                f"Cannot apply {preset.title!r}: this recording has no "
                f"{preset.category.upper()} raw channel."
            ),
            action=action,
            details={"preset": preset_key, "category": preset.category},
        )

    return PipelineStudioActionResult(
        True,
        (
            f"Tier 1 preset {preset.title!r} can be applied "
            f"{'to ' + target_signal if target_signal else 'to the current recording defaults'}."
        ),
        action=action,
        details={
            "preset": preset_key,
            "preset_title": preset.title,
            "category": preset.category,
            "signal_id": target_signal,
            "recording_id": active_recording,
            "updates": dict(preset.updates),
        },
    )


def apply_tier1_preset(
    state: Any,
    preset_id: str,
    *,
    signal_id: str = "",
    main_window: Any = None,
    available_raw_signals: Mapping[str, str] | None = None,
) -> PipelineStudioActionResult:
    """Apply a constrained Tier 1 preset through the existing config model."""

    validation = validate_tier1_preset_application(
        state,
        preset_id,
        signal_id=signal_id,
        available_raw_signals=available_raw_signals,
    )
    if not validation.ok:
        return validation

    from nova_research.tier1_config import Tier1Config, framework_id_for, is_experimental

    preset = tier1_preset_by_id(str(validation.details.get("preset", preset_id)))
    if preset is None:  # pragma: no cover - guarded by validation
        return validation
    recording_id = str(validation.details.get("recording_id", "") or "")
    target_signal = str(validation.details.get("signal_id", "") or "")

    try:
        current_config = _copy_effective_tier1_config(state, recording_id)
        study_default = _copy_study_default_tier1_config(state)
    except Exception as exc:
        return PipelineStudioActionResult(
            False,
            f"Cannot apply Tier 1 preset: {exc}",
            action=validation.action,
            details=validation.details,
        )

    before_config = Tier1Config.from_dict(current_config.to_dict())
    before_override_payload = _recording_override_payload(state, recording_id)

    try:
        _apply_tier1_section_updates(
            current_config,
            preset.category,
            dict(preset.updates),
            signal_id=target_signal,
        )
        current_config.frameworks[preset.category] = framework_id_for(
            preset.category,
            current_config,
        )
        current_config.analysis_mode = (
            "experimental" if is_experimental(current_config) else "recommended"
        )
        current_config = Tier1Config.from_dict(current_config.to_dict())
    except Exception as exc:
        return PipelineStudioActionResult(
            False,
            f"Cannot apply Tier 1 preset {preset.title!r}: {exc}",
            action=validation.action,
            details=validation.details,
        )

    if current_config.to_dict() == before_config.to_dict():
        target = target_signal or f"{preset.category.upper()} defaults"
        return PipelineStudioActionResult(
            True,
            f"{target} already matches Tier 1 preset {preset.title!r}.",
            changed=False,
            action=validation.action,
            details=validation.details,
        )

    try:
        if current_config.diff_from(study_default):
            _call_required(
                state,
                "set_recording_tier1_config",
                recording_id,
                current_config,
            )
        else:
            clear = getattr(state, "clear_recording_tier1_config", None)
            if callable(clear):
                clear(recording_id)
    except Exception as exc:
        return PipelineStudioActionResult(
            False,
            f"Could not store Tier 1 preset {preset.title!r}: {exc}",
            action=validation.action,
            details=validation.details,
        )

    try:
        invalidated = _invalidate_tier1_outputs(main_window)
    except Exception as exc:
        _restore_recording_override_payload(state, recording_id, before_override_payload)
        return PipelineStudioActionResult(
            False,
            f"Could not invalidate stale Tier 1 outputs after applying preset: {exc}",
            action=validation.action,
            details=validation.details,
        )

    cleared_provenance = _clear_recording_tier1_provenance(state, recording_id)
    target = target_signal or f"{preset.category.upper()} defaults"
    suffix = (
        " Existing Tier 1-derived signals and downstream results were cleared."
        if invalidated
        else ""
    )
    if cleared_provenance:
        suffix += " Stored Tier 1 provenance was cleared until Tier 1 is rerun."
    suffix += " Re-run Tier 1 to apply the preset."

    return PipelineStudioActionResult(
        True,
        f"Applied Tier 1 preset {preset.title!r} to {target}.{suffix}",
        changed=True,
        action=validation.action,
        details={
            **dict(validation.details),
            "before_hash": before_config.compute_hash(),
            "after_hash": current_config.compute_hash(),
        },
    )


def preview_workflow_preset_application(
    state: Any,
    preset_id: str,
    *,
    matched_signals: Iterable[str] | None = None,
    matched_tier1_categories: Iterable[str] | None = None,
    available_signals: Iterable[str] | None = None,
    current_session_signals: Iterable[str] | None = None,
) -> PipelineStudioActionResult:
    """Build an exact, non-mutating plan for applying a workflow template."""

    action = "apply_workflow_preset"
    preset = workflow_preset_by_id(preset_id)
    if preset is None:
        return PipelineStudioActionResult(
            False,
            f"Cannot apply unknown workflow template {preset_id!r}.",
            action=action,
            details={"preset": str(preset_id or "")},
        )
    if not preset.direct_apply:
        manual_boundaries = _workflow_manual_boundaries(preset.preset_id)
        manual_steps = _workflow_manual_next_steps(preset.preset_id)
        execution_policy = _workflow_execution_policy(direct_apply=False)
        details: dict[str, Any] = {
            "preset": preset.preset_id,
            "preset_title": preset.title,
            "direct_apply": False,
            "operations": (),
            "preview_lines": (
                f"{preset.title} is guidance-only.",
                "Use Start Workflow Template only when the next step opens a "
                "safe owner dialog; run detection, QC, refresh, and export "
                "from their existing controls.",
                *(
                    f"Manual boundary: {boundary['summary']}"
                    for boundary in manual_boundaries
                ),
            ),
            "manual_next_steps": manual_steps,
            "manual_boundaries": manual_boundaries,
            "execution_policy": execution_policy,
        }
        details["runbook"] = workflow_runbook_from_plan(details)
        return PipelineStudioActionResult(
            False,
            (
                f"{preset.title} is guidance-only. Open "
                f"{preset.first_action.replace('_', ' ')} to choose signals and settings manually."
            ),
            action=action,
            details=details,
        )

    available = _available_signal_order(
        state,
        explicit=available_signals,
        fallback=current_session_signals,
    )
    available_set = set(available)
    candidate_signals = _ordered_unique(
        _ordered_signal_list(matched_signals or ()),
        reference_order=available,
    )
    if available_set:
        candidate_signals = [signal for signal in candidate_signals if signal in available_set]

    current_selection = _current_study_selection(state, available)
    current_selection_set = set(current_selection)
    operations: list[dict[str, Any]] = []
    warnings: list[str] = []
    preview_lines: list[str] = [f"Apply {preset.title}:"]

    to_select = [signal for signal in candidate_signals if signal not in current_selection_set]
    if to_select:
        operations.extend(
            {
                "type": "select_signal",
                "signal": signal,
                "selected": True,
            }
            for signal in to_select
        )
        preview_lines.append(_format_signal_operation("Select", to_select))
    elif candidate_signals:
        preview_lines.append("Signals: matching signals are already selected.")

    profile_name = str(preset.default_detection_profile or "").strip()
    if candidate_signals and profile_name:
        profiles = _profiles_from_state(state)
        if profile_name not in profiles:
            warnings.append(
                f"Detection profile {profile_name!r} is not available; profile assignments will be left unchanged."
            )
        else:
            current_profile_map = _mapping_from_state(state, "signal_profile_map")
            to_assign: list[str] = []
            for signal in candidate_signals:
                if str(current_profile_map.get(signal, "") or "").strip():
                    continue
                validation = validate_detection_profile_assignment(
                    state,
                    signal,
                    profile_name,
                    allowed_signals=available or candidate_signals,
                )
                if validation.ok:
                    to_assign.append(signal)
                else:
                    warnings.append(validation.message)
            if to_assign:
                operations.extend(
                    {
                        "type": "assign_detection_profile",
                        "signal": signal,
                        "profile": profile_name,
                    }
                    for signal in to_assign
                )
                preview_lines.append(
                    _format_signal_operation(
                        f"Assign detection profile {profile_name!r} to",
                        to_assign,
                    )
                )
            elif candidate_signals:
                preview_lines.append(
                    "Detection profiles: matching signals already have assignments."
                )

    export_parameter_preset = str(preset.export_parameter_preset or "").strip().lower()
    if export_parameter_preset == "all":
        current_export_parameters = getattr(state, "export_parameters", None)
        current_signal_parameters = getattr(state, "export_signal_parameters", None)
        if current_export_parameters is not None or current_signal_parameters is not None:
            operations.append(
                {
                    "type": "set_export_parameter_preset",
                    "preset": "all",
                    "export_parameters": None,
                    "export_signal_parameters": None,
                }
            )
            preview_lines.append(
                "Reset export parameters to all metrics and clear per-signal metric filters."
            )
        else:
            preview_lines.append("Export parameters: already set to all metrics.")
    elif export_parameter_preset:
        warnings.append(
            f"Export parameter preset {export_parameter_preset!r} is not supported; "
            "export parameter filters will be left unchanged."
        )
        preview_lines.append(
            f"Export parameters: unsupported preset {export_parameter_preset!r}; "
            "left unchanged."
        )

    tier1_preset_id = str(preset.recommended_tier1_preset or "").strip()
    tier1_categories = {
        str(category or "").strip().lower()
        for category in (matched_tier1_categories or ())
        if str(category or "").strip()
    }
    if tier1_preset_id and (tier1_categories or not preset.tier1_categories):
        validation = validate_tier1_preset_application(state, tier1_preset_id)
        if validation.ok:
            operations.append(
                {
                    "type": "apply_tier1_preset",
                    "preset": tier1_preset_id,
                    "signal_id": "",
                }
            )
            preview_lines.append(
                "Apply Tier 1 preset "
                f"{validation.details.get('preset_title', tier1_preset_id)!r} "
                "to the current recording defaults."
            )
        else:
            warnings.append(validation.message)

    if not operations:
        preview_lines.append("No direct state changes are needed from this template.")
    manual_steps = _workflow_manual_next_steps(preset.preset_id)
    preview_lines.extend(f"Next: {step}" for step in manual_steps)
    manual_boundaries = _workflow_manual_boundaries(preset.preset_id)
    execution_policy = _workflow_execution_policy(direct_apply=True)
    preview_lines.extend(
        f"Manual boundary: {boundary['summary']}" for boundary in manual_boundaries
    )

    details = {
        "preset": preset.preset_id,
        "preset_title": preset.title,
        "direct_apply": True,
        "operations": tuple(operations),
        "preview_lines": tuple(preview_lines),
        "warnings": tuple(warnings),
        "manual_next_steps": manual_steps,
        "manual_boundaries": manual_boundaries,
        "execution_policy": execution_policy,
        "matched_signals": tuple(candidate_signals),
    }
    details["runbook"] = workflow_runbook_from_plan(details)

    return PipelineStudioActionResult(
        True,
        f"{preset.title} workflow plan is ready.",
        changed=False,
        action=action,
        details=details,
    )


def apply_workflow_preset(
    state: Any,
    preset_id: str,
    *,
    matched_signals: Iterable[str] | None = None,
    matched_tier1_categories: Iterable[str] | None = None,
    available_signals: Iterable[str] | None = None,
    current_session_signals: Iterable[str] | None = None,
    main_window: Any = None,
) -> PipelineStudioActionResult:
    """Apply safe workflow-template mutations through existing facades."""

    preview = preview_workflow_preset_application(
        state,
        preset_id,
        matched_signals=matched_signals,
        matched_tier1_categories=matched_tier1_categories,
        available_signals=available_signals,
        current_session_signals=current_session_signals,
    )
    if not preview.ok:
        return preview

    operations = tuple(preview.details.get("operations", ()))
    order_error = _validate_workflow_operation_order(operations)
    if order_error:
        return PipelineStudioActionResult(
            False,
            order_error,
            action=preview.action,
            details={
                **dict(preview.details),
                "operation_order_valid": False,
                "operation_results": (),
            },
        )

    snapshot = _workflow_mutation_snapshot(state)
    changed = False
    results: list[Mapping[str, Any]] = []
    for operation in operations:
        op_type = str(operation.get("type", ""))
        if op_type == "select_signal":
            result = set_signal_selected(
                state,
                str(operation.get("signal", "")),
                bool(operation.get("selected", True)),
                available_signals=available_signals,
                current_session_signals=current_session_signals,
            )
        elif op_type == "assign_detection_profile":
            result = assign_detection_profile(
                state,
                str(operation.get("signal", "")),
                str(operation.get("profile", "")),
                allowed_signals=available_signals or matched_signals,
            )
        elif op_type == "apply_tier1_preset":
            result = apply_tier1_preset(
                state,
                str(operation.get("preset", "")),
                signal_id=str(operation.get("signal_id", "")),
                main_window=main_window,
            )
        elif op_type == "set_export_parameter_preset":
            result = _apply_export_parameter_preset(state, operation)
        else:
            result = PipelineStudioActionResult(
                False,
                f"Workflow template contains unsupported operation {op_type!r}.",
                action=preview.action,
            )
        results.append(
            {
                "ok": result.ok,
                "changed": result.changed,
                "action": result.action,
                "message": result.message,
            }
        )
        changed = changed or result.changed
        if not result.ok:
            rollback_error = _restore_workflow_mutation_snapshot(state, snapshot)
            rolled_back = rollback_error == ""
            message = f"Workflow template stopped: {result.message}"
            if rolled_back:
                message += " Previously applied setup changes were rolled back."
            else:
                message += f" Rollback failed: {rollback_error}"
            return PipelineStudioActionResult(
                False,
                message,
                changed=changed and not rolled_back,
                action=preview.action,
                details={
                    **dict(preview.details),
                    "operation_results": tuple(results),
                    "rolled_back": rolled_back,
                    "rollback_error": rollback_error,
                    "selected_signals": tuple(getattr(state, "selected_signals", []) or ()),
                },
            )

    preset_title = str(preview.details.get("preset_title", preset_id))
    preview_warnings = tuple(preview.details.get("warnings", ()) or ())
    message = (
        f"Applied workflow template {preset_title!r}."
        if changed
        else f"Workflow template {preset_title!r} was already aligned."
    )
    if preview_warnings:
        message += " Review plan warnings before proceeding."
    manual_steps = tuple(preview.details.get("manual_next_steps", ()))
    if manual_steps:
        message += " Next: " + manual_steps[0]
    return PipelineStudioActionResult(
        True,
        message,
        changed=changed,
        action=preview.action,
        details={
            **dict(preview.details),
            "operation_results": tuple(results),
            "selected_signals": tuple(getattr(state, "selected_signals", []) or ()),
            "study_selected_signals": tuple(getattr(state, "study_selected_signals", []) or ()),
        },
    )


def workflow_runbook_from_plan(plan: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Return an ordered, structured guide for a previewed workflow plan.

    The runbook is intentionally descriptive.  It does not add a second
    executor; actionable entries still point at existing owners or validated
    Pipeline Studio setup facades.
    """

    if not isinstance(plan, Mapping):
        return ()
    title = str(plan.get("preset_title") or plan.get("preset") or "Workflow")
    direct_apply = bool(plan.get("direct_apply", False))
    operations = _workflow_plan_mapping_tuple(plan.get("operations", ()))
    warnings = _workflow_plan_string_tuple(plan.get("warnings", ()))
    manual_steps = _workflow_plan_string_tuple(plan.get("manual_next_steps", ()))
    boundaries = _workflow_plan_mapping_tuple(plan.get("manual_boundaries", ()))

    entries: list[dict[str, Any]] = []

    def append_entry(entry: Mapping[str, Any]) -> None:
        entries.append({"index": len(entries) + 1, **dict(entry)})

    append_entry(
        {
            "phase": "review",
            "kind": "plan_confirmation",
            "status": "required",
            "description": f"Review the {title} workflow plan before applying or starting it.",
            "owner_action": "",
            "owner_actions": (),
            "direct_apply": False,
        }
    )
    if operations:
        append_entry(
            {
                "phase": "setup",
                "kind": "validated_setup_operations",
                "status": "ready" if direct_apply else "not_available",
                "description": (
                    f"Apply {len(operations)} previewed setup operation(s) "
                    "through Pipeline Studio's validated facades."
                ),
                "owner_action": "",
                "owner_actions": (),
                "direct_apply": direct_apply,
                "operation_count": len(operations),
                "operations": tuple(
                    _workflow_operation_runbook_entry(operation)
                    for operation in operations
                ),
            }
        )
    else:
        append_entry(
            {
                "phase": "setup",
                "kind": "validated_setup_operations",
                "status": "complete",
                "description": "No direct setup state changes are needed from this template.",
                "owner_action": "",
                "owner_actions": (),
                "direct_apply": False,
                "operation_count": 0,
                "operations": (),
            }
        )
    for warning in warnings:
        append_entry(
            {
                "phase": "warning",
                "kind": "plan_warning",
                "status": "attention",
                "description": warning,
                "owner_action": "",
                "owner_actions": (),
                "direct_apply": False,
            }
        )
    for step in manual_steps:
        owner_actions = _workflow_owner_actions_for_manual_step(step)
        append_entry(
            {
                "phase": "manual_action",
                "kind": "existing_owner_step",
                "status": "manual",
                "description": step,
                "owner_action": owner_actions[0] if owner_actions else "",
                "owner_actions": owner_actions,
                "direct_apply": False,
            }
        )
    for boundary in boundaries:
        owner_action = str(boundary.get("owner_action", "") or "").strip()
        append_entry(
            {
                "phase": "manual_boundary",
                "kind": "human_owned_input",
                "status": "manual",
                "area": str(boundary.get("area", "") or "").strip(),
                "description": str(boundary.get("summary", "") or "").strip(),
                "reason": str(boundary.get("reason", "") or "").strip(),
                "owner_action": owner_action,
                "owner_actions": (owner_action,) if owner_action else (),
                "direct_apply": False,
            }
        )
    return tuple(entries)


def _validate_workflow_operation_order(
    operations: Iterable[Mapping[str, Any]],
) -> str:
    """Return an error when a workflow plan violates setup ordering rules."""

    seen_tier1 = False
    for index, operation in enumerate(operations, start=1):
        op_type = str(operation.get("type", "") or "")
        if op_type == "apply_tier1_preset":
            seen_tier1 = True
            continue
        if seen_tier1:
            return (
                "Workflow template has an unsafe operation order: Tier 1 preset "
                "application must be the final setup mutation because it can "
                f"invalidate downstream provenance; operation {index} was {op_type!r}."
            )
    return ""


def _profiles_from_state(state: Any) -> Mapping[str, Any]:
    return _mapping_from_state(state, "detection_profiles")


def _workflow_mutation_snapshot(state: Any) -> dict[str, Any]:
    return {
        "study_selected_signals": copy.deepcopy(
            getattr(state, "study_selected_signals", []) or []
        ),
        "selected_signals": copy.deepcopy(getattr(state, "selected_signals", []) or []),
        "active_signal": copy.deepcopy(getattr(state, "active_signal", "")),
        "signal_profile_map": copy.deepcopy(_mapping_from_state(state, "signal_profile_map")),
        "implicit_default_profile_signals": copy.deepcopy(
            getattr(state, "_implicit_default_profile_signals", set()) or set()
        ),
        "export_parameters": copy.deepcopy(getattr(state, "export_parameters", None)),
        "export_signal_parameters": copy.deepcopy(
            getattr(state, "export_signal_parameters", None)
        ),
    }


def _restore_workflow_mutation_snapshot(
    state: Any,
    snapshot: Mapping[str, Any],
) -> str:
    try:
        setattr(
            state,
            "study_selected_signals",
            list(snapshot.get("study_selected_signals", []) or []),
        )
        setattr(
            state,
            "selected_signals",
            list(snapshot.get("selected_signals", []) or []),
        )
        if hasattr(state, "active_signal"):
            setattr(state, "active_signal", snapshot.get("active_signal", ""))

        profile_snapshot = dict(snapshot.get("signal_profile_map", {}) or {})
        implicit_default_snapshot = set(
            snapshot.get("implicit_default_profile_signals", set()) or set()
        )
        profile_restore_error = _restore_signal_profile_map_snapshot(
            state,
            profile_snapshot,
            implicit_default_snapshot,
        )
        if profile_restore_error:
            return profile_restore_error
        setattr(state, "export_parameters", snapshot.get("export_parameters"))
        setattr(state, "export_signal_parameters", snapshot.get("export_signal_parameters"))
    except Exception as exc:  # pragma: no cover - defensive boundary
        return str(exc)
    return ""


def _restore_signal_profile_map_snapshot(
    state: Any,
    profile_snapshot: Mapping[str, str],
    implicit_default_snapshot: set[str],
) -> str:
    """Restore profile assignments even when the public property returns a copy."""

    try:
        restored_map = dict(profile_snapshot)
        lock = getattr(state, "_lock", None)
        if hasattr(state, "_signal_profile_map"):
            if hasattr(lock, "__enter__") and hasattr(lock, "__exit__"):
                with lock:
                    setattr(state, "_signal_profile_map", restored_map)
                    if hasattr(state, "_implicit_default_profile_signals"):
                        setattr(
                            state,
                            "_implicit_default_profile_signals",
                            set(implicit_default_snapshot),
                        )
            else:
                setattr(state, "_signal_profile_map", restored_map)
                if hasattr(state, "_implicit_default_profile_signals"):
                    setattr(
                        state,
                        "_implicit_default_profile_signals",
                        set(implicit_default_snapshot),
                    )
        else:
            current_profile_map = getattr(state, "signal_profile_map", None)
            if isinstance(current_profile_map, dict):
                current_profile_map.clear()
                current_profile_map.update(restored_map)
            else:
                setattr(state, "signal_profile_map", restored_map)
        clear_warning_cache = getattr(state, "_clear_signal_settings_warning_cache", None)
        if callable(clear_warning_cache):
            clear_warning_cache()
    except Exception as exc:  # pragma: no cover - defensive boundary
        return str(exc)

    for signal_name in (
        "detection_profiles_changed",
        "settings_changed",
        "study_dirty",
    ):
        signal = getattr(state, signal_name, None)
        emit = getattr(signal, "emit", None)
        if callable(emit):
            try:
                emit()
            except TypeError:
                pass
    return ""


def _apply_export_parameter_preset(
    state: Any,
    operation: Mapping[str, Any],
) -> PipelineStudioActionResult:
    action = "set_export_parameter_preset"
    preset = str(operation.get("preset", "") or "").strip().lower()
    if preset != "all":
        return PipelineStudioActionResult(
            False,
            f"Unsupported export parameter preset {preset!r}.",
            action=action,
            details={"preset": preset},
        )

    before_global = getattr(state, "export_parameters", None)
    before_signal = getattr(state, "export_signal_parameters", None)
    if before_global is None and before_signal is None:
        return PipelineStudioActionResult(
            True,
            "Export parameters already include all metrics.",
            changed=False,
            action=action,
            details={"preset": "all"},
        )

    try:
        setattr(state, "export_parameters", None)
        setattr(state, "export_signal_parameters", None)
    except Exception as exc:  # pragma: no cover - defensive boundary
        return PipelineStudioActionResult(
            False,
            f"Could not apply export parameter preset: {exc}",
            action=action,
            details={"preset": "all"},
        )

    return PipelineStudioActionResult(
        True,
        "Reset export parameters to all metrics.",
        changed=True,
        action=action,
        details={
            "preset": "all",
            "before_export_parameters": _sorted_optional_set(before_global),
            "before_export_signal_parameter_count": len(before_signal or {}),
            "after_export_parameters": None,
            "after_export_signal_parameters": None,
        },
    )


def _raw_category_map(
    state: Any,
    *,
    explicit: Mapping[str, str] | None,
) -> dict[str, str]:
    if explicit is not None:
        return {
            str(signal_id): str(category).strip().lower()
            for signal_id, category in explicit.items()
            if str(signal_id or "").strip() and str(category or "").strip()
        }
    session = getattr(state, "native_session_signals", None)
    raw_signals = getattr(session, "raw_signals", None)
    return raw_signal_categories(raw_signals if isinstance(raw_signals, Mapping) else {})


def _copy_effective_tier1_config(state: Any, recording_id: str) -> Any:
    getter = getattr(state, "get_effective_tier1_config", None)
    if not callable(getter):
        raise RuntimeError("application state does not expose get_effective_tier1_config().")
    config = getter(recording_id)
    return _copy_tier1_config(config)


def _copy_study_default_tier1_config(state: Any) -> Any:
    getter = getattr(state, "_get_study_default_tier1_config", None)
    if callable(getter):
        return _copy_tier1_config(getter())
    from nova_research.tier1_config import Tier1Config

    return Tier1Config()


def _copy_tier1_config(config: Any) -> Any:
    from nova_research.tier1_config import Tier1Config

    if isinstance(config, Tier1Config):
        return Tier1Config.from_dict(config.to_dict())
    if isinstance(config, Mapping):
        return Tier1Config.from_dict(dict(config))
    raise RuntimeError(f"Tier 1 config has unsupported type {type(config).__name__}.")


def _recording_override_payload(state: Any, recording_id: str) -> Mapping[str, Any] | None:
    getter = getattr(state, "get_recording_tier1_override_payload", None)
    if callable(getter):
        payload = getter(recording_id)
        return copy.deepcopy(payload) if payload is not None else None
    overrides = getattr(state, "_per_recording_tier1_config", None)
    if isinstance(overrides, Mapping):
        payload = overrides.get(recording_id)
        return copy.deepcopy(payload) if payload is not None else None
    return None


def _restore_recording_override_payload(
    state: Any,
    recording_id: str,
    payload: Mapping[str, Any] | None,
) -> None:
    from nova_research.tier1_config import Tier1Config

    if payload is None:
        clear = getattr(state, "clear_recording_tier1_config", None)
        if callable(clear):
            clear(recording_id)
        return
    setter = getattr(state, "set_recording_tier1_config", None)
    if callable(setter):
        setter(recording_id, Tier1Config.from_dict(dict(payload)))


def _apply_tier1_section_updates(
    config: Any,
    category: str,
    updates: Mapping[str, Any],
    *,
    signal_id: str = "",
) -> None:
    section = getattr(config, category)
    target_signal = str(signal_id or "").strip()
    if target_signal:
        overrides = dict(config.per_signal_overrides.get(target_signal, {}))
        overrides.update(dict(updates))
        base_values = dataclasses.asdict(section)
        pruned = {
            key: value
            for key, value in overrides.items()
            if base_values.get(key) != value
        }
        if pruned:
            config.per_signal_overrides[target_signal] = pruned
        else:
            config.per_signal_overrides.pop(target_signal, None)
        return

    for key, value in updates.items():
        setattr(section, key, value)
    base_values = dataclasses.asdict(section)
    for override_signal_id, override_values in list(config.per_signal_overrides.items()):
        if not isinstance(override_values, Mapping):
            continue
        pruned = {
            key: value
            for key, value in override_values.items()
            if base_values.get(key) != value
        }
        if pruned:
            config.per_signal_overrides[override_signal_id] = pruned
        else:
            config.per_signal_overrides.pop(override_signal_id, None)


def _call_required(obj: Any, method_name: str, *args: Any) -> Any:
    method = getattr(obj, method_name, None)
    if not callable(method):
        raise RuntimeError(f"application state does not expose {method_name}().")
    return method(*args)


def _invalidate_tier1_outputs(main_window: Any) -> bool:
    if main_window is None:
        return False
    invalidator = getattr(
        main_window,
        "_invalidate_current_tier1_outputs_after_config_change",
        None,
    )
    if callable(invalidator):
        return bool(invalidator())
    return False


def _clear_recording_tier1_provenance(state: Any, recording_id: str) -> bool:
    clear = getattr(state, "clear_recording_tier1_provenance", None)
    if callable(clear):
        return bool(clear(recording_id))
    return False


def _available_signal_order(
    state: Any,
    *,
    explicit: Iterable[str] | None,
    fallback: Iterable[str] | None,
) -> list[str]:
    if explicit is not None:
        return _ordered_signal_list(explicit)
    all_study = getattr(state, "all_study_signals", None)
    if all_study:
        return _ordered_signal_list(all_study)
    if fallback is not None:
        return _ordered_signal_list(fallback)
    return _ordered_signal_list(_current_session_signal_order(state, explicit=None))


def _current_study_selection(state: Any, available: Iterable[str]) -> list[str]:
    selected = getattr(state, "study_selected_signals", None)
    if selected is None:
        selected = getattr(state, "selected_signals", []) or []
    available_list = _ordered_signal_list(available)
    if not selected and not available_list:
        return []
    allowed = set(available_list) if available_list else None
    return [
        name
        for name in _ordered_signal_list(selected)
        if allowed is None or name in allowed
    ]


def _current_session_signal_order(
    state: Any,
    *,
    explicit: Iterable[str] | None = None,
    fallback: Iterable[str] | None = None,
) -> list[str]:
    if explicit is not None:
        return _ordered_signal_list(explicit)
    session = getattr(state, "native_session_signals", None)
    signals = getattr(session, "signals", None)
    if isinstance(signals, Mapping):
        return _ordered_signal_list(signals.keys())
    if fallback is not None:
        return _ordered_signal_list(fallback)
    return _ordered_signal_list(getattr(state, "selected_signals", []) or [])


def _ordered_unique(values: Iterable[str], *, reference_order: Iterable[str]) -> list[str]:
    value_set = set(_ordered_signal_list(values))
    ordered = [name for name in _ordered_signal_list(reference_order) if name in value_set]
    for name in _ordered_signal_list(values):
        if name not in ordered:
            ordered.append(name)
    return ordered


def _ordered_signal_list(values: Iterable[str]) -> list[str]:
    if isinstance(values, str):
        values = (values,)
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        signal = str(value or "").strip()
        if not signal or signal in seen:
            continue
        ordered.append(signal)
        seen.add(signal)
    return ordered


def _emit_signal_change_if_available(
    state: Any,
    added: tuple[str, ...],
    removed: tuple[str, ...],
) -> None:
    signal = getattr(state, "study_signals_changed", None)
    emit = getattr(signal, "emit", None)
    if callable(emit):
        emit(list(added), list(removed))


def _mapping_from_state(state: Any, name: str) -> Mapping[str, Any]:
    value = getattr(state, name, {})
    if callable(value):
        value = value()
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _profile_settings(profile: Any) -> Mapping[str, Any]:
    if isinstance(profile, Mapping):
        settings = profile.get("settings", profile)
    else:
        settings = getattr(profile, "settings", {})
    if isinstance(settings, Mapping):
        return dict(settings)
    return {}


def _normalised_signal_set(signals: Iterable[str]) -> set[str]:
    if isinstance(signals, str):
        signals = (signals,)
    return {str(signal or "").strip() for signal in signals if str(signal or "").strip()}


def _looks_like_ibi_signal(signal_name: str) -> bool:
    normalised = re.sub(r"[^a-z0-9]+", "_", signal_name.lower()).strip("_")
    tokens = set(filter(None, normalised.split("_")))
    if tokens.intersection({"ibi", "rri", "rr", "nn"}):
        return True
    return any(
        phrase in normalised
        for phrase in (
            "inter_beat",
            "interbeat",
            "rr_interval",
            "nn_interval",
        )
    )


def _format_signal_operation(prefix: str, signals: Iterable[str]) -> str:
    signal_list = _ordered_signal_list(signals)
    visible = ", ".join(signal_list[:4])
    hidden = len(signal_list) - 4
    suffix = f" (+{hidden} more)" if hidden > 0 else ""
    return f"{prefix} {len(signal_list)} signal(s): {visible}{suffix}."


def _workflow_plan_mapping_tuple(value: Any) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, Mapping):
        return (value,)
    if not isinstance(value, (tuple, list, set)):
        return ()
    return tuple(item for item in value if isinstance(item, Mapping))


def _workflow_plan_string_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value else ()
    if not isinstance(value, (tuple, list, set)):
        return ()
    return tuple(str(item) for item in value if str(item))


def _workflow_operation_runbook_entry(operation: Mapping[str, Any]) -> dict[str, Any]:
    op_type = str(operation.get("type", "") or "").strip()
    entry: dict[str, Any] = {
        "type": op_type,
        "description": _workflow_operation_summary(operation),
    }
    for key in (
        "signal",
        "selected",
        "profile",
        "preset",
        "signal_id",
        "export_parameters",
        "export_signal_parameters",
    ):
        if key in operation:
            entry[key] = operation[key]
    return entry


def _workflow_operation_summary(operation: Mapping[str, Any]) -> str:
    op_type = str(operation.get("type", "") or "").strip()
    if op_type == "select_signal":
        signal = str(operation.get("signal", "") or "").strip()
        selected = bool(operation.get("selected", True))
        return f"{'Select' if selected else 'Deselect'} signal {signal}."
    if op_type == "assign_detection_profile":
        signal = str(operation.get("signal", "") or "").strip()
        profile = str(operation.get("profile", "") or "").strip()
        return f"Assign detection profile {profile!r} to {signal}."
    if op_type == "apply_tier1_preset":
        preset = str(operation.get("preset", "") or "").strip()
        signal_id = str(operation.get("signal_id", "") or "").strip()
        if signal_id:
            return f"Apply Tier 1 preset {preset!r} to raw channel {signal_id}."
        return f"Apply Tier 1 preset {preset!r} to the current recording defaults."
    if op_type == "set_export_parameter_preset":
        preset = str(operation.get("preset", "") or "").strip()
        return f"Set export parameter preset {preset!r}."
    return op_type or "Unknown workflow operation."


def _workflow_owner_actions_for_manual_step(step: str) -> tuple[str, ...]:
    normalized = step.lower()
    actions: list[str] = []
    if "tier 1" in normalized:
        actions.append("tier1_panel")
    if "detection" in normalized or "f5" in normalized:
        actions.append("run_detection")
    if "qc" in normalized or "f6" in normalized:
        actions.append("run_qc")
    if "segment" in normalized or "f7" in normalized:
        actions.append("segments")
    if "export" in normalized or "preflight" in normalized:
        actions.append("export")
    return tuple(dict.fromkeys(actions))


def _sorted_optional_set(values: Any) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, str):
        return (values,)
    try:
        return tuple(sorted(str(item) for item in values if str(item)))
    except TypeError:
        return (str(values),)


def _workflow_manual_next_steps(preset_id: str) -> tuple[str, ...]:
    if preset_id in {"ecg_hrv", "ppg_prv", "respiration"}:
        return (
            "Run or rerun Tier 1 and review events.",
            "Run Detection (F5), then Run QC Pipeline (F6).",
            "Define analysis segments, refresh results (F7), and export through the existing preflight.",
        )
    return (
        "Run Detection (F5), then Run QC Pipeline (F6).",
        "Review signals, define analysis segments, refresh results (F7), then export through preflight.",
    )


def _workflow_manual_boundaries(preset_id: str) -> tuple[dict[str, Any], ...]:
    """Describe areas workflow templates must not infer or mutate directly."""

    del preset_id
    return (
        {
            "area": "segments",
            "owner_action": "segments",
            "direct_apply": False,
            "summary": (
                "segment timing/source is not inferred by templates; define, import, "
                "or adopt segments in the existing Segments owner before F7."
            ),
            "reason": (
                "A workflow template does not know the protocol start/stop times, "
                "marker source, or whether overlapping windows are intended."
            ),
        },
        {
            "area": "bids_provenance_metadata",
            "owner_action": "study_settings",
            "direct_apply": False,
            "summary": (
                "BIDS/provenance metadata stays researcher-entered in Study Settings "
                "and export preflight."
            ),
            "reason": (
                "Dataset name, license, authors, task labels, and provenance text "
                "need researcher-owned values and must not be fabricated by a template."
            ),
        },
    )


def _workflow_execution_policy(*, direct_apply: bool) -> dict[str, Any]:
    """Document what workflow template actions are allowed to do."""

    mutates_only: tuple[str, ...]
    if direct_apply:
        mutates_only = (
            "study_signal_selection",
            "missing_default_detection_profile_assignments",
            "compatible_tier1_config_preset",
            "export_parameter_filters",
        )
        scope = "previewed_setup_only"
    else:
        mutates_only = ()
        scope = "navigation_and_guidance_only"
    return {
        "scope": scope,
        "uses_existing_owners": True,
        "requires_preview_confirmation": bool(direct_apply),
        "mutates_only": mutates_only,
        "does_not_run": (
            "tier1_processing",
            "detection",
            "qc_pipeline",
            "signal_review",
            "segment_definition",
            "segment_computation",
            "export_preflight",
            "export_writing",
            "methods_or_provenance_generation",
        ),
        "does_not_fabricate": (
            "segment_boundaries",
            "marker_intent",
            "bids_metadata",
            "provenance_text",
        ),
    }
