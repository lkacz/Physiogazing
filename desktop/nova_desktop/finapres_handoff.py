"""Publish a single-session review as an ordinary, reopenable Physiogazing study."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from nova_desktop.app_state import DesktopAppState, DesktopStage
from nova_research.segmenting.contracts import SegmentDef
from nova_services.cache_service import invalidate_session_state
from nova_services.io_service import extract_session_identity
from nova_services.segment_source import SegmentSourceConfig
from nova_services.segments import INCLUDE_BLOCK_WITH_BINS
from nova_services.signal_model import SessionSignals
from nova_services.study_model import Recording, StudyFile
from nova_services.study_service import add_recording, save_study, verify_session_source_hashes


def create_finapres_study(
    path: str | Path, *, session: SessionSignals, source_session: SessionSignals,
    selected_ids: Sequence[str], active_signal: str | None,
    segments: Sequence[SegmentDef], block_notes: dict[str, str], exclusion_regions: list[dict],
    processing_settings: dict | None = None,
    segment_source_config: SegmentSourceConfig | None = None,
    participant_id: str | None = None,
    preset_scope: dict | None = None,
    session_notes: str = "",
) -> Path:
    """Write all review state before publishing the new study path."""
    from nova_desktop.finapres_review_state import seed_finapres_review_state

    dest = Path(path).absolute()
    if dest.suffix.lower() != ".nova-study":
        raise ValueError("Choose a filename ending in .nova-study.")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"A file already exists at {dest}. Choose a new study filename.")
    source_hashes = verify_session_source_hashes(source_session)
    if not source_hashes or session.session_key != source_session.session_key:
        raise ValueError("The reviewed session must be linked to its original Finapres files.")
    sources = list(source_hashes)
    if set(selected_ids) - session.signals.keys():
        raise ValueError("The signal selection contains a channel outside this recording.")
    selected_ids = list(dict.fromkeys(selected_ids))
    active_signal = active_signal if active_signal in selected_ids else next(iter(selected_ids), "")

    study = StudyFile(study_name=dest.stem, study_path=str(dest), created_at=datetime.now(UTC).isoformat(),
                      next_recording_id=2)
    # Give the transferred recording a fresh identity in the new study.
    rid = f"rec_{uuid4().hex}"
    rec = Recording(id=rid, type="nova_bundle", format="finapres_csv", source_paths=sources,
                    source_hashes=source_hashes, recording_label=session.session_key,
                    manufacturer="Finapres", manufacturer_model="NOVA", notes=session_notes)
    participant = participant_id or extract_session_identity(session.metadata).get("participant_id")
    participant = str(participant).strip() if participant is not None else ""
    add_recording(study, participant or "participant01", "ses01", rec)

    state = DesktopAppState()
    state.active_recording = rid
    state.set_recording_signal_inventory(rid, list(session.signals))
    state.study_selected_signals = selected_ids
    state.selected_signals = selected_ids
    state.active_signal = active_signal
    state.set_per_recording_active_signal(rid, active_signal)
    state.segment_defs = [
        replace(seg, tags=tuple(dict.fromkeys((*seg.tags, INCLUDE_BLOCK_WITH_BINS))))
        if seg.source != "batch" else seg for seg in segments
    ]
    for seg_id, note in block_notes.items():
        state.set_segment_note(seg_id, note)
    state.set_user_exclusion_regions_for_recording(rid, exclusion_regions)
    state.segment_source_config = segment_source_config
    state.stash_recording_ephemeral(rid)
    processed = any(s.y_cleaned is not None for s in session.signals.values())
    state.force_stage(DesktopStage.REVIEW if processed else DesktopStage.PREPROCESS)
    try:
        recipe = seed_finapres_review_state(state, rid, session, dest, source_hashes=source_hashes,
                                            selected_ids=selected_ids, active_signal=active_signal,
                                            processing_settings=processing_settings)
        study.analysis_state = state.to_study_dict()
        per_recording = study.analysis_state.setdefault("per_recording", {}).setdefault(rid, {})
        per_recording["finapres_session_key"] = source_session.session_key
        if preset_scope:
            per_recording["finapres_preset_scope"] = preset_scope
        if participant_id is not None:
            per_recording["finapres_project_participant_id"] = participant_id.strip()
        per_recording["include_block_with_bins"] = True
        if recipe:
            per_recording["finapres_review"] = recipe
        save_study(study, require_new_file=True)
    except Exception:
        if processed:
            invalidate_session_state(rid, dest)
        raise
    return dest
