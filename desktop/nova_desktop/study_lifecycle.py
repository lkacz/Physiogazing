"""Helpers for MainWindow study open/save/recent-study orchestration."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nova_desktop.widgets.welcome_screen import recent_study_entries

from nova_desktop.app_state import (
    DesktopAppState,
    StudyStateLoadError,
    StudyStateSerializationError,
)
from nova_desktop.shutdown_lifecycle import (
    confirm_study_chats, release_study_chats, remember_study_baseline, save_before_study_change,
)
from nova_services.diagnostic_recorder import diag
from nova_services.app_metadata import APP_WINDOW_TITLE

logger = logging.getLogger(__name__)


def _prune_orphaned_per_recording_state(
    state: DesktopAppState,
    valid_ids: set[str],
) -> None:
    """Remove per-recording entries whose recording ID no longer exists.

    Called after study load to prevent orphaned state from accumulating
    across save/load cycles when recordings are deleted externally.
    """
    dicts_to_prune = [
        state._per_recording_qc,
        state._per_recording_burden_stats,
        state._per_recording_segments,
        state._per_recording_segment_source_config,
        state._per_recording_segment_notes,
        state._segment_signal_reviews,
        state._user_exclusion_regions,
        state._per_recording_active_signal,
        state._per_recording_view_ranges,
        state._per_recording_undo,
        state._per_recording_redo,
        state._per_recording_tier1_config,
        state._tier1_settings_provenance,
        state._tier1_edits,
        state._per_recording_signal_inventory,
        state._per_recording_tier1_signal_inventory,
        state._recording_review,
    ]
    pruned_count = 0
    for d in dicts_to_prune:
        orphaned = [k for k in d if k not in valid_ids]
        for k in orphaned:
            del d[k]
            pruned_count += 1

    # Dropping recordings can remove the last carrier of a study-wide signal;
    # rebuild the study signal inventory/selection/export filters so they do
    # not keep describing signals no recording provides any more.  Guarded on a
    # non-empty inventory because the sync derives its valid set from it.
    if state._per_recording_signal_inventory:
        (
            _added,
            removed_signals,
            selection_changed,
            export_changed,
            mapping_changed,
        ) = state._sync_study_signal_state_from_inventory()
        if removed_signals or selection_changed or export_changed or mapping_changed:
            pruned_count += len(removed_signals)
            logger.info(
                "Removed study signals no longer present in any recording: %s",
                ", ".join(removed_signals) or "(selection/export only)",
            )

    for s in (state._recordings_with_manual_edits, state._recordings_with_tier1_edits):
        orphaned_set = s - valid_ids
        s -= orphaned_set
        pruned_count += len(orphaned_set)

    # Prune stale tracking lists
    for ctx_key in ("stale_segment_recordings", "stale_qc_recordings"):
        stale_list = state._context.get(ctx_key, [])
        if stale_list:
            filtered = [r for r in stale_list if r in valid_ids]
            if len(filtered) != len(stale_list):
                pruned_count += len(stale_list) - len(filtered)
                state._context[ctx_key] = filtered

    if pruned_count:
        logger.info(
            "Pruned %d orphaned per-recording state entries from study.",
            pruned_count,
        )


def _externalize_cached_qc_beat_masks(
    analysis_state: dict[str, Any],
    *,
    study_root: str | None,
) -> dict[str, Any]:
    per_recording_qc = analysis_state.get("per_recording_qc")
    if not study_root or not isinstance(per_recording_qc, dict) or not per_recording_qc:
        return analysis_state

    from nova_services.cache_service import session_state_cache_exists

    changed = False
    pruned_qc: dict[str, Any] = {}
    for recording_id, qc_value in per_recording_qc.items():
        if (
            not isinstance(qc_value, dict)
            or (
                "flags" not in qc_value
                and "beat_masks" not in qc_value
                and "check_masks" not in qc_value
            )
            or not session_state_cache_exists(str(recording_id), study_root)
        ):
            pruned_qc[recording_id] = qc_value
            continue

        flags = qc_value.get("flags", {})
        pruned_entry = {
            "flags": dict(flags) if isinstance(flags, dict) else {},
        }
        # Keep the small alignment record with the flags even when the
        # per-sample arrays live in the compressed session cache.
        if isinstance(qc_value.get("no_beat_status"), dict):
            pruned_entry["no_beat_status"] = dict(qc_value["no_beat_status"])
        pruned_qc[recording_id] = pruned_entry
        if pruned_entry != qc_value:
            changed = True

    if not changed:
        return analysis_state

    pruned_state = dict(analysis_state)
    pruned_state["per_recording_qc"] = pruned_qc
    return pruned_state


def open_study_file(
    window,
    path: str,
    *,
    message_box_cls,
    settings_cls,
) -> None:
    """Load a study file into the main window."""
    diag.event("app.study_opened", {"study_path": path})
    cancel_active_worker = getattr(window, "_cancel_active_worker", None)
    if callable(cancel_active_worker):
        if not cancel_active_worker(next_action="open a study"):
            return
    cancel_prefetch = getattr(window, "_cancel_study_batch_prefetch", None)
    if callable(cancel_prefetch):
        cancel_prefetch()

    # ── Acquisition phase ────────────────────────────────────────────────
    # Parse and validate the incoming study BEFORE touching any live state.
    # A failed open must leave the currently open study fully intact —
    # otherwise the next save (autosave or close) would write the reset
    # default state over the previous study's file.
    from nova_services.study_service import StudyConflictError, load_study, restore_study_backup, study_write_guard

    recovery_path = None
    failed_revision = None
    try:
        study = load_study(path)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        failed_revision = getattr(exc, "study_disk_revision", None)
        # Check if a backup exists and offer recovery
        from pathlib import Path as _Path
        bak_path = _Path(str(path) + ".bak")
        if bak_path.is_file():
            from PySide6.QtWidgets import QMessageBox as _QMB
            reply = _QMB.question(
                window,
                "Study Load Failed",
                f"Cannot open study: {exc}\n\n"
                f"A backup file exists at:\n{bak_path}\n\n"
                "Would you like to restore from this backup?",
            )
            if reply == _QMB.StandardButton.Yes:
                try:
                    study = load_study(str(bak_path))
                    recovery_path = bak_path
                except Exception as bak_exc:
                    message_box_cls.critical(
                        window, "Backup Recovery Failed",
                        f"Could not restore from backup: {bak_exc}",
                    )
                    _remove_recent_study_path(window, path, settings_cls=settings_cls)
                    return
            else:
                _remove_recent_study_path(window, path, settings_cls=settings_cls)
                return
        else:
            message_box_cls.critical(window, "Error", f"Cannot open study: {exc}")
            _remove_recent_study_path(window, path, settings_cls=settings_cls)
            return
    except OSError as exc:
        message_box_cls.critical(window, "Study Load Failed", str(exc))
        return

    # Opening a study must leave neighbouring studies and pending writes intact.
    restore_warnings: list[str] = []
    try:
        # An empty object is the canonical "no analysis has been saved yet"
        # state for a newly created study.  A non-empty payload, however, is a
        # replay request and must satisfy every scientific-config contract.
        analysis_state = study.analysis_state
        is_empty_new_study_state = (
            isinstance(analysis_state, dict) and not analysis_state
        )
        if analysis_state is not None and not is_empty_new_study_state:
            restore_warnings = DesktopAppState.validate_study_dict(
                analysis_state
            )
    except StudyStateLoadError as exc:
        diag.event("study.restore_blocked", {
            "reason": str(exc),
        }, level="error")
        message_box_cls.critical(
            window,
            "Study Restore Blocked",
            "Study restore was blocked because the saved analysis state is invalid.\n\n"
            f"{exc}\n\n"
            "No study data was modified. Open the file with the Physiogazing "
            "version that created it and re-save a compatible analysis "
            "configuration, or restore a known-good backup before trying "
            "again.",
        )
        return

    # ── Destructive phase ────────────────────────────────────────────────
    # The incoming study is parsed and validated; only now is it safe to
    # discard the previous session.
    if recovery_path is not None:
        try:
            restore_study_backup(study, path, failed_revision)
        except OSError as exc:
            message_box_cls.critical(window, "Backup Recovery Failed", str(exc))
            return
        logger.info("Restored study from backup: %s", recovery_path)
    previous = getattr(window, "_study", None)
    if previous is not None:
        if not save_before_study_change(window):
            return
        # The acquisition read preceded the outgoing flush. Reopening the same
        # file must restore the version we just saved, including pending edits.
        if Path(previous.study_path).resolve() == Path(path).resolve():
            try:
                with study_write_guard(previous):
                    study = previous
            except StudyConflictError:
                try:
                    study = load_study(path)
                except (OSError, ValueError) as exc:
                    message_box_cls.critical(window, "Study Load Failed", str(exc))
                    return
    if not confirm_study_chats(window):
        return
    release_study_chats(window)
    diag.reset_for_new_study()
    if hasattr(window, "_session_load_generation"):
        window._session_load_generation += 1
    window._state.reset()
    clear_edit_history = getattr(window, "_clear_study_edit_history", None)
    if callable(clear_edit_history):
        clear_edit_history()
    dirty_sessions = getattr(window, "_session_persist_dirty", None)
    if isinstance(dirty_sessions, set):
        dirty_sessions.clear()
    window._recording_panel.clear()
    clear_active_session_ui = getattr(window, "_clear_active_session_ui", None)
    if callable(clear_active_session_ui):
        clear_active_session_ui()

    # Clear MainWindow performance caches from the previous study
    if callable(getattr(window, "invalidate_envelope_cache", None)):
        window.invalidate_envelope_cache()

    window._study = study
    window._study_path = path
    window._main_stack.setCurrentIndex(1)
    window._update_recent_studies(path)
    window.setWindowTitle(f"{APP_WINDOW_TITLE} - {window._study.study_name}")

    window._restoring_study_state = True
    ui_restore_warnings: list[str] = []
    try:
        if window._study.analysis_state:
            window._state.load_from_study_dict(window._study.analysis_state)
        if window._study.ui_state is not None:
            ui_restore_warnings = window._restore_ui_state(window._study.ui_state)
    finally:
        window._restoring_study_state = False

    combined_restore_warnings = restore_warnings + ui_restore_warnings
    if combined_restore_warnings:
        message_box_cls.warning(
            window,
            "Study Restore Warnings",
            "The study was loaded, but some saved analysis or UI settings were recovered, reset, or ignored during restore.\n\n"
            + "\n".join(
                f"- {warning}" for warning in combined_restore_warnings
            ),
        )

    # Collect all valid recording IDs from the study structure to prune
    # orphaned per-recording state that may have accumulated from deleted
    # recordings in previous sessions.
    valid_recording_ids: set[str] = set()
    participants = getattr(window._study, "participants", None)
    if isinstance(participants, dict):
        for participant in participants.values():
            for session in getattr(participant, "sessions", {}).values():
                for rec in getattr(session, "recordings", []):
                    rid = getattr(rec, "id", None)
                    if rid:
                        valid_recording_ids.add(rid)

    if valid_recording_ids:
        _prune_orphaned_per_recording_state(window._state, valid_recording_ids)

    # Validate the active recording still exists in the study
    active_recording = getattr(window._state, "active_recording", "")
    if active_recording and active_recording not in valid_recording_ids:
        logger.warning(
            "Saved active_recording '%s' no longer exists in the study; clearing.",
            active_recording,
        )
        window._state._active_recording = ""
        active_recording = ""

    window._populate_panel_from_study()

    from nova_services.study_service import (
        check_missing_sources,
        get_recording,
        relink_recording,
        save_study,
    )

    missing = check_missing_sources(window._study)
    if missing:
        from nova_desktop.dialogs.relink_dialog import RelinkDialog

        n_missing = sum(len(paths) for paths in missing.values())
        window._status_msg.setText(
            f"Study loaded: {window._study.study_name} "
            f"({n_missing} missing source file{'s' if n_missing != 1 else ''})"
        )
        dialog = RelinkDialog(window._study, missing, parent=window)
        if dialog.exec() == dialog.DialogCode.Accepted:
            relinked = dialog.get_relinked_paths()
            if relinked:
                try:
                    with study_write_guard(window._study):
                        for rec_id, new_paths in relinked.items():
                            rec = get_recording(window._study, rec_id)
                            if rec is None:
                                continue
                            expected = [(rec.source_hashes or {}).get(src) for src in rec.source_paths]
                            relink_recording(window._study, rec_id, new_paths, preserve_unchanged=True)
                            actual = [(rec.source_hashes or {}).get(src) for src in rec.source_paths]
                            if expected != actual:
                                window._invalidate_recording_import_results(rec_id)
                        save_study(window._study)
                except (OSError, ValueError) as exc:
                    message_box_cls.warning(window, "Relink Save Failed", str(exc))
                    return
                missing = check_missing_sources(window._study)
                window._status_msg.setText(
                    f"Study loaded: {window._study.study_name} "
                    f"({len(relinked)} recording(s) relinked)"
                )
    else:
        window._status_msg.setText(f"Study loaded: {window._study.study_name}")

    if active_recording and active_recording not in missing and hasattr(window._recording_panel, "select_recording"):
        suppress_ids = getattr(window, "_recording_load_suppress_ingest_dialog_ids", None)
        if not isinstance(suppress_ids, set):
            suppress_ids = set()
            window._recording_load_suppress_ingest_dialog_ids = suppress_ids
        suppress_ids.add(active_recording)
        window._recording_panel.select_recording(active_recording)
    remember_study_baseline(window)


def save_active_study(window, *, message_box_cls) -> bool:
    """Persist the active study and current UI state."""
    from nova_services.study_service import study_write_guard
    try:
        with study_write_guard(getattr(window, "_study", None)):
            saved = _save_active_study(window, message_box_cls=message_box_cls)
            if saved:
                remember_study_baseline(window)
            return saved
    except OSError as exc:
        message_box_cls.warning(window, "Save Failed", str(exc))
        return False


def _save_active_study(window, *, message_box_cls) -> bool:
    if not hasattr(window, "_study") or window._study is None:
        return False

    from nova_services.study_service import save_study

    try:
        analysis_state = window._state.to_study_dict()
    except StudyStateSerializationError as exc:
        logger.error("Study save blocked by invalid scientific state: %s", exc)
        diag.event("app.study_save_blocked", {
            "study": str(getattr(window._study, "name", "?")),
            "error": str(exc),
        }, level="error")
        message_box_cls.warning(
            window,
            "Save Blocked",
            f"Could not save study safely: {exc}\n\n"
            "No study data was modified. Correct the invalid scientific "
            "settings or restore a known-good study copy before saving.",
        )
        return False
    try:
        # Resolve the study cache root the same way the session persistence layer
        # does, so studies opened via File -> Open (which never carry an ingest
        # manifest) still flush and externalise their heavy QC arrays.
        resolve_root = getattr(window, "_resolve_study_cache_root", None)
        study_root = resolve_root() if callable(resolve_root) else None
        if study_root:
            from nova_services.cache_service import session_state_cache_exists

            active_recording = analysis_state.get("active_recording")
            dirty_sessions = getattr(window, "_session_persist_dirty", None)
            active_session_dirty = (
                isinstance(dirty_sessions, set)
                and bool(active_recording)
                and str(active_recording) in dirty_sessions
            )
            per_recording_qc = analysis_state.get("per_recording_qc", {})
            active_qc = (
                per_recording_qc.get(active_recording, {})
                if isinstance(per_recording_qc, dict) and active_recording
                else {}
            )
            needs_cache_seed = (
                bool(active_recording)
                and isinstance(active_qc, dict)
                and bool(active_qc.get("beat_masks"))
                and not session_state_cache_exists(str(active_recording), study_root)
            )
            edit_persist_timer = getattr(window, "_edit_persist_timer", None)
            needs_edit_flush = (
                edit_persist_timer is not None and edit_persist_timer.isActive()
            )
            if needs_cache_seed or needs_edit_flush or active_session_dirty:
                persist_session = getattr(window, "_persist_session_to_disk", None)
                if callable(persist_session):
                    if needs_edit_flush:
                        edit_persist_timer.stop()
                    persist_session(raise_on_error=True)

        analysis_state = _externalize_cached_qc_beat_masks(
            analysis_state,
            study_root=study_root,
        )
        window._study.analysis_state.update(analysis_state)
        window._study.ui_state = window._collect_ui_state()
        save_study(window._study)
        diag.event("app.study_saved", {
            "study": str(getattr(window._study, "name", "?")),
        })
    except (OSError, ValueError) as exc:
        logger.error("Failed to save study: %s", exc)
        diag.event("app.study_save_failed", {
            "study": str(getattr(window._study, "name", "?")),
            "error": str(exc),
        }, level="error")
        message_box_cls.warning(
            window,
            "Save Failed",
            f"Could not save study: {exc}\n\n"
            "Your work may not be persisted.",
        )
        return False
    return True


def update_recent_studies(window, path: str, *, settings_cls) -> None:
    """Add a study path to the recent-study settings list."""
    settings = settings_cls()
    recent = settings.value("recent_studies", [], type=list)
    recent = [p for p in recent if Path(p) != Path(path)]
    recent.insert(0, path)
    recent = recent[:10]
    settings.setValue("recent_studies", recent)
    settings.setValue("last_study", path)
    _sync_recent_studies(window, recent)


def rebuild_recent_menu(window, *, settings_cls) -> None:
    """Rebuild the Recent Studies menu from settings."""
    if not hasattr(window, "_recent_studies_menu"):
        return

    window._recent_studies_menu.clear()
    settings = settings_cls()
    recent = settings.value("recent_studies", [], type=list)
    if not recent:
        action = window._recent_studies_menu.addAction("(no recent studies)")
        action.setEnabled(False)
        return

    for path, display in recent_study_entries(recent):
        action = window._recent_studies_menu.addAction(display.replace("&", "&&"))
        action.setToolTip(path)
        action.triggered.connect(
            lambda checked=False, study_path=path: window._open_study_file(study_path)
        )


def _remove_recent_study_path(window, path: str, *, settings_cls) -> None:
    """Drop a stale study path from settings if it no longer opens."""
    settings = settings_cls()
    recent = settings.value("recent_studies", [], type=list)
    if path not in recent:
        return
    recent.remove(path)
    settings.setValue("recent_studies", recent)
    _sync_recent_studies(window, recent)


def _sync_recent_studies(window, recent: list[str]) -> None:
    """Keep the recent-studies menu and welcome screen aligned."""
    if hasattr(window, "_welcome_screen"):
        window._welcome_screen.set_recent_studies(recent)
    window._rebuild_recent_menu()
