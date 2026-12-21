# nova_services/study_model.py
"""Study data model — dataclasses for the .nova-study file."""
from __future__ import annotations

import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SignalSlot:
    """A declared signal expected from (or bound within) a recording.

    Lightweight design declaration — it does NOT hold signal arrays. The
    arrays remain runtime-derived (recipe/derive split). ``role`` is the
    user-facing label set at design time (e.g. ``"IBI"``); ``signal_id`` is
    the canonical ``"source:name"`` identifier, filled in once an imported
    file is matched to this slot.
    """
    role: str = ""
    signal_id: str = ""
    expected: bool = True
    bound: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.role, str):
            raise ValueError("SignalSlot.role must be a string")
        if not isinstance(self.signal_id, str):
            raise ValueError("SignalSlot.signal_id must be a string")
        if not self.role.strip() and not self.signal_id.strip():
            raise ValueError(
                "SignalSlot requires at least one of role / signal_id"
            )


@dataclass
class Recording:
    """One data source within a session."""
    id: str
    type: str                                      # "nova_bundle" | "single_file"
    format: str                                    # parser identifier
    source_paths: list[str] = field(default_factory=list)
    source_hashes: dict[str, str] | None = None
    import_profile: str | None = None
    column_mapping: dict[str, Any] | None = None
    sampling_frequency_hz: float | None = None
    start_time_sec: float = 0.0
    manufacturer: str = ""
    manufacturer_model: str = ""
    bids_datatype: str = "beh"
    bids_suffix: str = "physio"
    acq_label: str = ""
    run_index: str = ""
    recording_label: str = ""
    tracksys_label: str | None = None
    device_serial_number: str = ""
    notes: str = ""
    signals: list[SignalSlot] = field(default_factory=list)

    def is_unfilled_slot(self) -> bool:
        """True for a builder slot: declared structure but no bound files yet."""
        return not self.source_paths

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Recording.id must be a non-empty string")
        if self.type not in ("nova_bundle", "single_file"):
            raise ValueError(
                f"Recording.type must be 'nova_bundle' or 'single_file', got {self.type!r}"
            )
        if not isinstance(self.format, str) or not self.format.strip():
            raise ValueError("Recording.format must be a non-empty string")
        if self.sampling_frequency_hz is not None and self.sampling_frequency_hz <= 0:
            raise ValueError(
                f"Recording.sampling_frequency_hz must be positive, got {self.sampling_frequency_hz}"
            )


def _field_value(obj: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(field_name, default)
    return getattr(obj, field_name, default)


def is_unfilled_builder_slot(study: Any, recording: Any) -> bool:
    """True only for empty source slots in designed studies."""
    return bool(_field_value(study, "preserve_empty_structure", False)) and not bool(
        _field_value(recording, "source_paths", None)
    )


@dataclass
class Session:
    """One time point for a participant."""
    label: str
    task_label: str = ""
    recordings: list[Recording] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("Session.label must be a non-empty string")


@dataclass
class Participant:
    """One subject in the study.

    ``group_id`` is an optional reference into :attr:`StudyFile.groups` — the
    structural-container membership (couple, group-of-4, …). The
    experimental/control distinction is NOT modelled here; it lives in
    ``demographics`` (e.g. ``demographics["group"] = "control"``), which already
    flows to the BIDS ``group`` column.
    """
    id: str
    demographics: dict[str, Any] = field(default_factory=dict)
    sessions: dict[str, Session] = field(default_factory=dict)
    group_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Participant.id must be a non-empty string")
        if self.group_id is not None and (
            not isinstance(self.group_id, str) or not self.group_id.strip()
        ):
            raise ValueError("Participant.group_id must be None or a non-empty string")


@dataclass
class Group:
    """A structural container of participants (cohort / dyad / group-of-N).

    Membership is recorded on the participant via ``group_id``; this registry
    entry holds only group metadata. ``parent_id`` makes ``groups`` a
    parent-pointer forest, so nested designs (``four > pair1 > {p1, p2}``) are
    expressed as ``pair1.parent_id == "four"``. ``None`` = top-level.
    """
    id: str
    label: str = ""
    parent_id: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Group.id must be a non-empty string")
        if self.parent_id is not None and (
            not isinstance(self.parent_id, str) or not self.parent_id.strip()
        ):
            raise ValueError("Group.parent_id must be None or a non-empty string")
        if self.parent_id == self.id:
            raise ValueError(f"Group '{self.id}' cannot be its own parent")


@dataclass
class BIDSMetadata:
    """BIDS dataset-level metadata for future export."""
    dataset_name: str = ""
    bids_version: str = "1.11.1"
    dataset_type: str = "raw"
    license: str = ""
    authors: list[str] = field(default_factory=list)
    generated_by: list[dict[str, str]] = field(
        default_factory=lambda: [{"Name": "Physiogazing"}]
    )
    task_name: str = ""
    task_description: str = ""
    instructions: str = ""
    # Extended fields for shareable dataset export
    dataset_version: str = ""
    description: str = ""
    keywords: list[str] = field(default_factory=list)
    doi: str = ""
    how_to_cite: str = ""
    funding: list[str] = field(default_factory=list)
    acknowledgements: str = ""
    ethics_committee: str = ""
    ethics_approval: str = ""
    consent_statement: str = ""
    institution_name: str = ""
    institution_address: str = ""
    institution_department: str = ""
    repo_url: str = ""
    data_access: str = ""


@dataclass
class StudyFile:
    """Top-level study container."""
    schema_version: int = 3
    study_name: str = ""
    study_path: str = ""  # runtime only, not serialized
    created_at: str = ""
    updated_at: str = ""
    next_recording_id: int = 1
    next_group_id: int = 1

    bids_metadata: BIDSMetadata = field(default_factory=BIDSMetadata)
    groups: dict[str, Group] = field(default_factory=dict)
    participants: dict[str, Participant] = field(default_factory=dict)
    analysis_state: dict[str, Any] = field(default_factory=dict)
    ui_state: dict[str, Any] = field(default_factory=dict)
    # When True (set by the structure builder) emptied sessions/participants are
    # preserved rather than auto-collapsed, so a designed matrix keeps its cells.
    preserve_empty_structure: bool = False
    study_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    # Runtime only. Identifies the on-disk version this model was read from.
    _disk_revision: tuple[str, str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.schema_version <= 0:
            raise ValueError(
                f"StudyFile.schema_version must be > 0, got {self.schema_version}"
            )


def generate_recording_id(study: StudyFile) -> str:
    """Generate a unique recording ID and increment the counter."""
    rid = f"rec_{study.next_recording_id:04d}"
    study.next_recording_id += 1
    return rid


def generate_group_id(study: StudyFile) -> str:
    """Generate a unique group ID and increment the counter."""
    gid = f"grp_{study.next_group_id:04d}"
    study.next_group_id += 1
    return gid


def group_path(groups: dict[str, "Group"], group_id: str | None) -> list[str]:
    """Return the group labels from root → leaf for *group_id*'s chain.

    Uses each group's label, falling back to its id when the label is blank.
    Returns ``[]`` for ``None`` or a missing/unknown group. Cycle-safe (stops on
    a repeated id) so a malformed forest can never hang a caller.
    """
    if not group_id or group_id not in groups:
        return []
    chain: list[str] = []
    seen: set[str] = set()
    cursor: str | None = group_id
    while cursor is not None and cursor in groups and cursor not in seen:
        seen.add(cursor)
        grp = groups[cursor]
        chain.append(grp.label or grp.id)
        cursor = grp.parent_id
    chain.reverse()
    return chain


def study_to_dict(study: StudyFile) -> dict[str, Any]:
    """Serialize a StudyFile to a JSON-safe dict."""
    def _recording_to_dict(r: Recording) -> dict:
        return {
            "id": r.id, "type": r.type, "format": r.format,
            "source_paths": [str(PurePosixPath(p)) for p in r.source_paths],
            "source_hashes": r.source_hashes,
            "import_profile": r.import_profile,
            "column_mapping": r.column_mapping,
            "sampling_frequency_hz": r.sampling_frequency_hz,
            "start_time_sec": r.start_time_sec,
            "manufacturer": r.manufacturer,
            "manufacturer_model": r.manufacturer_model,
            "bids_datatype": r.bids_datatype,
            "bids_suffix": r.bids_suffix,
            "acq_label": r.acq_label,
            "run_index": r.run_index,
            "recording_label": r.recording_label,
            "tracksys_label": r.tracksys_label,
            "device_serial_number": r.device_serial_number,
            "notes": r.notes,
            "signals": [_signal_slot_to_dict(s) for s in r.signals],
        }

    def _signal_slot_to_dict(s: SignalSlot) -> dict:
        return {
            "role": s.role,
            "signal_id": s.signal_id,
            "expected": s.expected,
            "bound": s.bound,
            "notes": s.notes,
        }

    def _session_to_dict(s: Session) -> dict:
        return {
            "label": s.label,
            "task_label": s.task_label,
            "recordings": [_recording_to_dict(r) for r in s.recordings],
        }

    def _participant_to_dict(p: Participant) -> dict:
        return {
            "id": p.id,
            "demographics": p.demographics,
            "group_id": p.group_id,
            "sessions": {k: _session_to_dict(v) for k, v in p.sessions.items()},
        }

    def _group_to_dict(g: Group) -> dict:
        return {
            "id": g.id,
            "label": g.label,
            "parent_id": g.parent_id,
            "attributes": g.attributes,
            "notes": g.notes,
        }

    def _bids_to_dict(b: BIDSMetadata) -> dict:
        return {
            "dataset_name": b.dataset_name,
            "bids_version": b.bids_version,
            "dataset_type": b.dataset_type,
            "license": b.license,
            "authors": b.authors,
            "generated_by": b.generated_by,
            "task_name": b.task_name,
            "task_description": b.task_description,
            "instructions": b.instructions,
            "dataset_version": b.dataset_version,
            "description": b.description,
            "keywords": b.keywords,
            "doi": b.doi,
            "how_to_cite": b.how_to_cite,
            "funding": b.funding,
            "acknowledgements": b.acknowledgements,
            "ethics_committee": b.ethics_committee,
            "ethics_approval": b.ethics_approval,
            "consent_statement": b.consent_statement,
            "institution_name": b.institution_name,
            "institution_address": b.institution_address,
            "institution_department": b.institution_department,
            "repo_url": b.repo_url,
            "data_access": b.data_access,
        }

    # study_path is NOT serialized (derived at load time)
    return {
        "schema_version": study.schema_version,
        "study_id": study.study_id,
        "study_name": study.study_name,
        "created_at": study.created_at,
        "updated_at": study.updated_at,
        "next_recording_id": study.next_recording_id,
        "next_group_id": study.next_group_id,
        "bids_metadata": _bids_to_dict(study.bids_metadata),
        "groups": {k: _group_to_dict(v) for k, v in study.groups.items()},
        "participants": {
            k: _participant_to_dict(v) for k, v in study.participants.items()
        },
        "analysis_state": study.analysis_state,
        "ui_state": study.ui_state,
        "preserve_empty_structure": study.preserve_empty_structure,
    }


def study_from_dict(d: dict[str, Any]) -> StudyFile:
    """Deserialize a dict into a StudyFile."""
    def _recording_from_dict(rd: dict) -> Recording:
        signals_raw = rd.get("signals", [])
        if signals_raw is None:
            signals_raw = []
        elif not isinstance(signals_raw, list):
            logger.warning(
                "Recording %s has non-list signals payload %r; resetting to [].",
                rd.get("id"), type(signals_raw).__name__,
            )
            signals_raw = []
        signals: list[SignalSlot] = []
        for index, slot_raw in enumerate(signals_raw):
            slot = _signal_slot_from_dict(slot_raw, rd.get("id"), index)
            if slot is not None:
                signals.append(slot)
        rec = Recording(
            id=rd["id"], type=rd["type"], format=rd["format"],
            source_paths=[os.path.normpath(p) for p in rd.get("source_paths", [])],
            source_hashes=rd.get("source_hashes"),
            import_profile=rd.get("import_profile"),
            column_mapping=rd.get("column_mapping"),
            sampling_frequency_hz=rd.get("sampling_frequency_hz"),
            start_time_sec=rd.get("start_time_sec", 0.0),
            manufacturer=rd.get("manufacturer", ""),
            manufacturer_model=rd.get("manufacturer_model", ""),
            bids_datatype=rd.get("bids_datatype", "beh"),
            bids_suffix=rd.get("bids_suffix", "physio"),
            acq_label=rd.get("acq_label", ""),
            run_index=rd.get("run_index", ""),
            recording_label=rd.get("recording_label", ""),
            tracksys_label=rd.get("tracksys_label"),
            device_serial_number=rd.get("device_serial_number", ""),
            notes=rd.get("notes", ""),
            signals=signals,
        )
        # An empty source_paths list is an anomaly for a normal recording, but a
        # *valid* state for a builder slot (declared signal structure, not yet
        # bound to files). Only warn for the former.
        if not rec.source_paths and not rec.signals:
            logger.warning("Recording %s has empty source_paths", rec.id)
        # Preserve legacy/synthetic/imported IDs. New recordings generated by
        # Physiogazing use rec_NNNN, but loaded studies may already contain stable
        # non-canonical IDs such as synth_x1. Treat those as identity, not as a
        # warning-worthy integrity problem.
        rec_id = rec.id or ""
        if not rec_id:
            logger.warning("Recording has empty ID in study file")
        elif not re.match(r"^rec_\d{4,}$", rec_id):
            logger.debug(
                "Recording ID '%s' is non-canonical; preserving loaded identity.",
                rec_id,
            )
        return rec

    def _signal_slot_from_dict(
        sd: Any,
        recording_id: Any,
        index: int,
    ) -> SignalSlot | None:
        if not isinstance(sd, dict):
            logger.warning(
                "Recording %s signal slot %d has unexpected type %s; skipping it.",
                recording_id, index, type(sd).__name__,
            )
            return None
        try:
            return SignalSlot(
                role=sd.get("role", ""),
                signal_id=sd.get("signal_id", ""),
                expected=bool(sd.get("expected", True)),
                bound=bool(sd.get("bound", False)),
                notes=sd.get("notes", ""),
            )
        except ValueError as exc:
            logger.warning(
                "Recording %s signal slot %d is invalid: %s; skipping it.",
                recording_id, index, exc,
            )
            return None

    def _session_from_dict(sd: dict) -> Session:
        return Session(
            label=sd["label"],
            task_label=sd.get("task_label", ""),
            recordings=[_recording_from_dict(r) for r in sd.get("recordings", [])],
        )

    def _participant_from_dict(pd_: dict) -> Participant:
        group_id = pd_.get("group_id")
        if group_id is not None and (not isinstance(group_id, str) or not group_id.strip()):
            logger.warning(
                "Participant %s has invalid group_id %r; clearing it.",
                pd_.get("id"), group_id,
            )
            group_id = None
        return Participant(
            id=pd_["id"],
            demographics=pd_.get("demographics", {}),
            sessions={
                k: _session_from_dict(v)
                for k, v in pd_.get("sessions", {}).items()
            },
            group_id=group_id,
        )

    def _group_from_dict(key: Any, gd: Any) -> Group | None:
        if not isinstance(gd, dict):
            logger.warning(
                "Group entry %r has unexpected type %s; skipping it.",
                key, type(gd).__name__,
            )
            return None
        gid = gd.get("id")
        if not isinstance(gid, str) or not gid.strip():
            if isinstance(key, str) and key.strip():
                logger.warning(
                    "Group entry %r is missing a valid id; using map key as id.",
                    key,
                )
                gid = key
            else:
                logger.warning(
                    "Group entry %r is missing a valid id and cannot be repaired; "
                    "skipping it.",
                    key,
                )
                return None
        parent_id = gd.get("parent_id")
        if parent_id == gid:
            logger.warning(
                "Group %s references itself as parent; promoting to top-level.",
                gid,
            )
            parent_id = None
        try:
            return Group(
                id=gid,
                label=gd.get("label", ""),
                parent_id=parent_id,
                attributes=gd.get("attributes", {}) or {},
                notes=gd.get("notes", ""),
            )
        except ValueError as exc:
            logger.warning(
                "Group entry %r is invalid: %s; skipping it.",
                key, exc,
            )
            return None

    def _bids_from_dict(bd: dict) -> BIDSMetadata:
        return BIDSMetadata(
            dataset_name=bd.get("dataset_name", ""),
            bids_version=bd.get("bids_version", "1.11.1"),
            dataset_type=bd.get("dataset_type", "raw"),
            license=bd.get("license", ""),
            authors=bd.get("authors", []),
            generated_by=bd.get("generated_by", [{"Name": "Physiogazing"}]),
            task_name=bd.get("task_name", ""),
            task_description=bd.get("task_description", ""),
            instructions=bd.get("instructions", ""),
            dataset_version=bd.get("dataset_version", ""),
            description=bd.get("description", ""),
            keywords=bd.get("keywords", []),
            doi=bd.get("doi", ""),
            how_to_cite=bd.get("how_to_cite", ""),
            funding=bd.get("funding", []),
            acknowledgements=bd.get("acknowledgements", ""),
            ethics_committee=bd.get("ethics_committee", ""),
            ethics_approval=bd.get("ethics_approval", ""),
            consent_statement=bd.get("consent_statement", ""),
            institution_name=bd.get("institution_name", ""),
            institution_address=bd.get("institution_address", ""),
            institution_department=bd.get("institution_department", ""),
            repo_url=bd.get("repo_url", ""),
            data_access=bd.get("data_access", ""),
        )

    bids_raw = d.get("bids_metadata", {})
    participants_raw = d.get("participants", {})

    # Validate types of critical container fields — a non-dict value
    # here indicates file corruption and must fail loudly rather than
    # propagating a wrong type through downstream state readers.
    analysis_state = d.get("analysis_state", {})
    if analysis_state is not None and not isinstance(analysis_state, dict):
        logger.warning(
            "analysis_state has unexpected type %s; resetting to empty dict.",
            type(analysis_state).__name__,
        )
        analysis_state = {}
    if analysis_state is None:
        analysis_state = {}

    ui_state = d.get("ui_state", {})
    if ui_state is not None and not isinstance(ui_state, dict):
        logger.warning(
            "ui_state has unexpected type %s; resetting to empty dict.",
            type(ui_state).__name__,
        )
        ui_state = {}

    if participants_raw is not None and not isinstance(participants_raw, dict):
        raise ValueError(
            f"participants must be a dict, got {type(participants_raw).__name__}. "
            "The study file may be corrupted."
        )
    if participants_raw is None:
        participants_raw = {}

    if bids_raw is not None and not isinstance(bids_raw, dict):
        logger.warning(
            "bids_metadata has unexpected type %s; resetting to defaults.",
            type(bids_raw).__name__,
        )
        bids_raw = {}

    groups_raw = d.get("groups", {})
    if groups_raw is not None and not isinstance(groups_raw, dict):
        logger.warning(
            "groups has unexpected type %s; resetting to empty dict.",
            type(groups_raw).__name__,
        )
        groups_raw = {}
    if groups_raw is None:
        groups_raw = {}
    groups: dict[str, Group] = {}
    for k, v in groups_raw.items():
        group = _group_from_dict(k, v)
        if group is not None:
            groups[group.id] = group

    participants = {
        k: _participant_from_dict(v)
        for k, v in participants_raw.items()
    }

    # Deduplicate session labels within each participant
    for pid, part in participants.items():
        seen_labels: dict[str, int] = {}
        for key, sess in list(part.sessions.items()):
            if sess.label in seen_labels:
                seen_labels[sess.label] += 1
                new_label = f"{sess.label}_{seen_labels[sess.label]}"
                logger.warning(
                    "Duplicate session label %r in participant %s; renaming to %r",
                    sess.label, pid, new_label,
                )
                sess.label = new_label
            else:
                seen_labels[sess.label] = 0

    # Deduplicate recording IDs across all participants
    all_recordings: list[Recording] = []
    for part in participants.values():
        for sess in part.sessions.values():
            all_recordings.extend(sess.recordings)
    seen_ids: dict[str, int] = {}
    for rec in all_recordings:
        if rec.id in seen_ids:
            seen_ids[rec.id] += 1
            new_id = f"{rec.id}_dup{seen_ids[rec.id]}"
            logger.warning(
                "Duplicate recording ID %r; renaming to %r", rec.id, new_id,
            )
            rec.id = new_id
        else:
            seen_ids[rec.id] = 0

    # Validate group parent pointers: a parent must exist (else top-level) and
    # the chain must be acyclic. Break dangling/cyclic links loudly rather than
    # propagating an unresolvable forest into the UI.
    for gid, grp in groups.items():
        if grp.parent_id is not None and grp.parent_id not in groups:
            logger.warning(
                "Group %s references missing parent %r; promoting to top-level.",
                gid, grp.parent_id,
            )
            grp.parent_id = None
    for gid, grp in groups.items():
        seen: set[str] = set()
        cursor: str | None = grp.id
        while cursor is not None:
            if cursor in seen:
                logger.warning(
                    "Group parent chain for %s is cyclic at %r; breaking the link.",
                    gid, cursor,
                )
                groups[cursor].parent_id = None
                break
            seen.add(cursor)
            cursor = groups[cursor].parent_id

    # Validate participant group membership references an existing group.
    for pid, part in participants.items():
        if part.group_id is not None and part.group_id not in groups:
            logger.warning(
                "Participant %s references missing group %r; clearing membership.",
                pid, part.group_id,
            )
            part.group_id = None

    next_recording_id_raw = d.get("next_recording_id", 1)
    try:
        next_recording_id = int(next_recording_id_raw)
    except (TypeError, ValueError):
        logger.warning(
            "next_recording_id has unsupported value %r; repairing from recordings.",
            next_recording_id_raw,
        )
        next_recording_id = 1

    max_recording_number = 0
    for rec in all_recordings:
        # A session handoff uses a UUID, whose leading digits are unrelated
        # to the sequential rec_0001, rec_0002, ... allocator.
        match = re.fullmatch(r"rec_(\d+)", rec.id or "")
        if match:
            max_recording_number = max(
                max_recording_number,
                int(match.group(1)),
            )
    if next_recording_id <= max_recording_number:
        repaired = max_recording_number + 1
        logger.info(
            "next_recording_id %r is not ahead of existing recordings; "
            "repairing to %d.",
            next_recording_id,
            repaired,
        )
        next_recording_id = repaired

    next_group_id_raw = d.get("next_group_id", 1)
    try:
        next_group_id = int(next_group_id_raw)
    except (TypeError, ValueError):
        logger.warning(
            "next_group_id has unsupported value %r; repairing from groups.",
            next_group_id_raw,
        )
        next_group_id = 1
    else:
        if not isinstance(next_group_id_raw, int) or isinstance(next_group_id_raw, bool):
            logger.warning(
                "next_group_id has unsupported value %r; repairing from groups.",
                next_group_id_raw,
            )
            next_group_id = 1
    max_group_number = 0
    for gid in groups:
        match = re.match(r"^grp_(\d+)", gid or "")
        if match:
            max_group_number = max(max_group_number, int(match.group(1)))
    if next_group_id < 1:
        logger.warning(
            "next_group_id has non-positive value %r; repairing from groups.",
            next_group_id_raw,
        )
        next_group_id = 1
    if next_group_id <= max_group_number:
        next_group_id = max_group_number + 1

    study_id = d.get("study_id")
    if study_id is None:
        study_id = uuid.uuid4().hex
    if not isinstance(study_id, str) or not study_id.strip():
        raise ValueError("study_id must be a nonempty string.")
    return StudyFile(
        study_id=study_id,
        schema_version=d.get("schema_version", 3),
        study_name=d.get("study_name", ""),
        created_at=d.get("created_at", ""),
        updated_at=d.get("updated_at", ""),
        next_recording_id=next_recording_id,
        next_group_id=next_group_id,
        bids_metadata=_bids_from_dict(bids_raw),
        groups=groups,
        participants=participants,
        analysis_state=analysis_state,
        ui_state=ui_state,
        preserve_empty_structure=bool(d.get("preserve_empty_structure", False)),
    )
