"""Review the consequences of changing Finapres analyses before committing them."""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import QMessageBox

from nova_desktop.finapres_review_state import restored_finapres_signals
from nova_research.sources.finapres import FILE_TYPE_TO_SOURCE_TAG
from nova_services.segments import canonical_block_label
from nova_services.user_exclusions import signal_exclusion_regions, user_exclusion_mask


def _confirm(parent, title, message):
    buttons = QMessageBox.StandardButton
    return QMessageBox.question(
        parent, title, message, buttons.Yes | buttons.Cancel, buttons.Cancel,
    ) == buttons.Yes


def confirm_detection(parent, selected):
    """F5 discards the selected channels' reviewed samples and undo history."""
    recipes = restored_finapres_signals(getattr(parent, "_study", None), parent._state)
    if not recipes:
        return True
    changes = []
    for key in selected:
        recipe = recipes.get(key, {})
        indices = set(recipe.get("edits", {})) | set(recipe.get("study_edits", {}))
        if indices:
            changes.append(f"{key} ({len(indices)} edited samples)")
    if not changes:
        return True
    if getattr(parent, "_study_batch_auto_detect", False):
        parent._finalize_study_batch_item(
            "blocked", "Reviewed samples would be replaced. Run F5 on this recording to confirm.",
        )
        return False
    return _confirm(
        parent, "Replace reviewed samples?",
        "Running detection again will discard these corrections and their undo history. "
        "Unselected signals keep their reviews.\n\n" + "\n".join(changes)
        + "\n\nCancel to keep the current review, or choose Yes to replace these samples and run QC.",
    )


def is_finapres_session(session):
    return any(
        getattr(signal, "source", "") in FILE_TYPE_TO_SOURCE_TAG.values()
        or getattr(signal, "name", "") == "noBeatDetected(bool)"
        for signal in (getattr(session, "signals", {}) or {}).values()
    )


def qc_impact(state, payload):
    """Compare native recording-wide eligibility with and without the proposed masks."""
    status = payload.get("no_beat_status") if isinstance(payload, dict) else None
    if not isinstance(status, dict) or not status:
        return ""
    session = state.native_session_signals
    changing_policy = bool(getattr(session, "_nova_reviewed_segment_signals", ()))
    if not changing_policy and not is_finapres_session(session):
        return ""
    regions = state.get_user_exclusion_regions_for_recording()
    lines = []
    severe = False
    for key, coverage in status.items():
        signal = session.signals.get(key)
        if signal is None or signal.y_cleaned is None or coverage == "not_applicable":
            continue
        usable = np.isfinite(signal.y_cleaned)
        for mask in (signal.structural_missing_mask, signal.outlier_flags):
            if mask is not None:
                usable &= ~np.asarray(mask, dtype=bool)
        if regions:
            usable &= ~user_exclusion_mask(signal.x_time_sec, signal_exclusion_regions(regions, key))
        before = int(usable.sum())
        exclusions = payload["beat_masks"].get(key)
        if exclusions is not None:
            usable &= ~np.asarray(exclusions, dtype=bool)
        after = int(usable.sum())
        severe |= before > 0 and after * 10 <= before
        lines.append(f"{key}   {before:,} → {after:,}    noBeatDetected {coverage}")
    if not lines or not (severe or changing_policy):
        return ""
    notice = "Future F7 results will use study QC in addition to your sample corrections."
    if severe:
        notice = (
            "QC would exclude at least 90% of the usable samples on one or more signals. "
            "Check the device flags and timing before applying these results."
        )
    return notice + "\n\nWhole recording, before → after QC\n" + "\n".join(lines)


def confirm_qc(parent, payload):
    impact = qc_impact(parent._state, payload)
    if not impact:
        return True
    if getattr(parent, "_study_batch_auto_detect", False):
        parent._finish_worker("QC needs review.")
        parent._finalize_study_batch_item("blocked", reason=impact)
        return False
    if _confirm(parent, "Review Finapres QC exclusions", impact + "\n\nApply these QC masks?"):
        return True
    parent._finish_worker("New QC masks were not applied. Review the recording before rerunning QC.")
    return False


def missing_preset_windows(protocol, blocks, bins):
    """Include a requested bin width only when at least one such bin will be written."""
    labels = set(protocol.get("blocks", ())) - blocks
    for label, widths in protocol.get("bins", {}).items():
        if label in blocks:
            labels.update(f"{label} ({width:g} s bins)" for width in widths if (label, width) not in bins)
    return labels


def confirm_project_scope(parent, unassessed, *, empty=(), missing_signals=(), missing_blocks=()):
    warnings = []
    if missing_signals:
        warnings.append("Preset signals omitted — " + ", ".join(sorted(missing_signals)))
    if missing_blocks:
        warnings.append("Preset blocks or bins omitted — " + ", ".join(sorted(missing_blocks)))
    if empty:
        warnings.append("At least one window has no usable samples for " + ", ".join(sorted(empty))
                        + ". Its mean will be blank.")
    if unassessed:
        warnings.append("At least one mean has no MAD assessment of its contributing samples for "
                        + ", ".join(sorted(unassessed)) + ". Check the affected windows before continuing.")
    return not warnings or _confirm(
        parent, "Review project coverage",
        "\n\n".join(warnings) + "\n\nUpdate the project with this coverage?",
    )


def confirm_study_project_scope(parent, rows):
    """Only apply the MAD rule to rows using the transferred detector."""
    if not rows:
        return True
    unassessed = {
        row["signal_id"] for row in rows
        if row.get("n_used_assessed", row.get("n_assessed")) == 0 and row.get("n_used")
    }
    options = parent._saved_recording_options(parent._state.active_recording)
    protocol = options.get("finapres_preset_scope", {})
    return confirm_project_scope(
        parent, unassessed,
        empty={row["signal_id"] for row in rows if row.get("n_used") == 0},
        missing_signals=set(protocol.get("signals", ())) - {r["signal_id"] for r in rows},
        missing_blocks=missing_preset_windows(
            protocol, {canonical_block_label(r["block"]) for r in rows},
            {(canonical_block_label(r["block"]), r.get("bin_width_sec")) for r in rows},
        ),
    )
