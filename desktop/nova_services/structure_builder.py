# nova_services/structure_builder.py
"""Design-first study skeleton builder.

Turns a declarative :class:`StudyDesign` (groups × participants × sessions ×
recording-types × signal-roles) into an empty-but-shaped :class:`StudyFile` —
the "data structure builder" first step. Every recording is an *unfilled slot*
(no ``source_paths``) carrying its declared :class:`SignalSlot`s; the study is
marked ``preserve_empty_structure`` so emptied cells are never auto-collapsed.

This module is pure (no Qt, no disk): the wizard UI collects a ``StudyDesign``,
calls :func:`build_study_skeleton`, then sets ``study_path`` and saves.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

from nova_services.study_model import (
    Group,
    Participant,
    Recording,
    Session,
    SignalSlot,
    StudyFile,
    generate_group_id,
    generate_recording_id,
)


@dataclass
class RecordingSpec:
    """One recording-type slot to create in every session."""
    label: str                                  # recording_label (e.g. "NOVA folder")
    rec_type: str = "single_file"               # "nova_bundle" | "single_file"
    fmt: str = "generic_text"                   # parser/format identifier
    signal_roles: list[str] = field(default_factory=list)  # expected signal roles


@dataclass
class GroupSpec:
    """A structural group: direct participants and/or nested subgroups."""
    label: str
    n_participants: int = 0
    children: list["GroupSpec"] = field(default_factory=list)


@dataclass
class StudyDesign:
    """Declarative design for the structure builder."""
    study_name: str = ""
    groups: list[GroupSpec] = field(default_factory=list)
    ungrouped_participants: int = 0
    sessions: list[str] = field(default_factory=list)
    recordings: list[RecordingSpec] = field(default_factory=list)


def _validate(design: StudyDesign) -> None:
    if design.ungrouped_participants < 0:
        raise ValueError("ungrouped_participants must be >= 0")

    seen_session_labels: set[str] = set()
    for slabel in design.sessions:
        if not slabel or not slabel.strip():
            raise ValueError("Session labels must be non-empty")
        if slabel in seen_session_labels:
            raise ValueError(f"Duplicate session label in design: {slabel!r}")
        seen_session_labels.add(slabel)

    seen_rec_labels: set[str] = set()
    for rspec in design.recordings:
        if not rspec.label or not rspec.label.strip():
            raise ValueError("Recording labels must be non-empty")
        if rspec.label in seen_rec_labels:
            raise ValueError(f"Duplicate recording label in design: {rspec.label!r}")
        seen_rec_labels.add(rspec.label)

    def _check_group(spec: GroupSpec) -> None:
        if not spec.label or not spec.label.strip():
            raise ValueError("Group labels must be non-empty")
        if "/" in spec.label:
            raise ValueError(
                f"Group label {spec.label!r} contains '/', the cohort path "
                "separator; rename the group so exported cohort paths stay "
                "unambiguous."
            )
        control_chars = sorted(
            {ch for ch in spec.label if unicodedata.category(ch) == "Cc"}
        )
        if control_chars:
            chars = ", ".join(repr(ch) for ch in control_chars)
            raise ValueError(
                f"Group label {spec.label!r} contains control characters "
                f"({chars}); rename the group so exported cohort values are "
                "not rewritten."
            )
        if spec.n_participants < 0:
            raise ValueError(f"Group {spec.label!r}: n_participants must be >= 0")
        for child in spec.children:
            _check_group(child)

    def _label_key(label: str) -> str:
        return unicodedata.normalize("NFC", label.strip()).casefold()

    def _check_unique_siblings(specs: list[GroupSpec]) -> None:
        # Sibling labels must be unique so exported cohort paths are unambiguous
        # (matches the study_service add/rename/move_group constraint).
        seen: set[str] = set()
        for spec in specs:
            key = _label_key(spec.label)
            if key in seen:
                raise ValueError(
                    f"Duplicate sibling group label in design: {spec.label!r}"
                )
            seen.add(key)
            _check_unique_siblings(spec.children)

    for spec in design.groups:
        _check_group(spec)
    _check_unique_siblings(design.groups)


def build_study_skeleton(design: StudyDesign) -> StudyFile:
    """Build an empty-but-shaped StudyFile from *design*.

    Participants are auto-numbered ``P01``, ``P02``, … in creation order
    (groups depth-first, then ungrouped). Every recording is an unfilled slot.
    """
    _validate(design)
    study = StudyFile(study_name=design.study_name, preserve_empty_structure=True)
    counter = {"p": 0}

    def _new_participant(group_id: str | None) -> None:
        counter["p"] += 1
        pid = f"P{counter['p']:02d}"
        sessions: dict[str, Session] = {}
        for slabel in design.sessions:
            recordings: list[Recording] = []
            for rspec in design.recordings:
                recordings.append(Recording(
                    id=generate_recording_id(study),
                    type=rspec.rec_type,
                    format=rspec.fmt,
                    source_paths=[],
                    recording_label=rspec.label,
                    signals=[
                        SignalSlot(role=role, expected=True)
                        for role in rspec.signal_roles
                    ],
                ))
            sessions[slabel] = Session(label=slabel, recordings=recordings)
        study.participants[pid] = Participant(
            id=pid, group_id=group_id, sessions=sessions,
        )

    def _build_group(spec: GroupSpec, parent_id: str | None) -> None:
        gid = generate_group_id(study)
        study.groups[gid] = Group(id=gid, label=spec.label, parent_id=parent_id)
        for _ in range(spec.n_participants):
            _new_participant(gid)
        for child in spec.children:
            _build_group(child, gid)

    for spec in design.groups:
        _build_group(spec, None)
    for _ in range(design.ungrouped_participants):
        _new_participant(None)

    return study
