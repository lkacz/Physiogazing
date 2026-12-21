"""Rebuild a Finapres review from the original files without storing sample arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from nova_desktop.finapres_session import load_finapres_session
from nova_services.finapres_preset import SETTINGS
from nova_services.finapres_processing import is_finapres_measurement, process_finapres_signal
from nova_services.signal_model import SessionSignals, SignalSeries
from nova_services.state_cache_keys import source_hashes_from_session
from nova_services.study_service import compute_source_hashes

Decision = str | float
History = list[tuple[str, dict[int, tuple[Decision | None, Decision | None]]]]


@dataclass
class RestoredRecording:
    raw_session: SessionSignals
    signals: dict[str, SignalSeries]
    edits: dict[str, dict[int, Decision]]
    undo: History
    redo: History
    unexported_edits: set[str]


def validate_settings(settings) -> None:
    """Require the four settings to be representable by the Finapres controls."""
    if not isinstance(settings, dict) or set(settings) != set(SETTINGS):
        raise ValueError("The workspace needs all four MAD and fill settings.")
    for key, value in settings.items():
        minimum = 0 if key.startswith("max_gap") else 0.01
        if (type(value) not in (int, float) or not minimum <= value <= 100000
                or (key == "max_gap_beats" and type(value) is not int) or round(value, 2) != value):
            raise ValueError(f"Invalid Finapres workspace setting for {key}.")


def _sample(signal, key):
    if not isinstance(key, str) or not key.isascii() or not key.isdecimal():
        raise ValueError("Invalid sample index in the Finapres workspace.")
    index = int(key)
    if (str(index) != key or index >= len(signal) or not math.isfinite(signal.y_original[index])
            or (signal.structural_missing_mask is not None and signal.structural_missing_mask[index])):
        raise ValueError(f"Invalid or missing sample {key} in {signal.signal_id}.")
    return index


def _decision(value):
    if value in ("restore", "exclude", "ectopic", "fill"):
        return value
    if type(value) in (float, int):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError("Invalid manual sample correction in the Finapres workspace.")


def _history(stack, signals, edits, *, undo):
    if not isinstance(stack, list):
        raise ValueError("Invalid Finapres correction history.")
    # Check each stack from its next action back, independently from the live decisions.
    cursor = {key: changes.copy() for key, changes in edits.items()}
    history = []
    for entry in reversed(stack):
        if (not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[0], str)
                or entry[0] not in signals or not isinstance(entry[1], dict) or not entry[1]):
            raise ValueError("Invalid Finapres correction history entry.")
        key, changes = entry
        current = cursor.setdefault(key, {})
        patch = {}
        for sample, pair in changes.items():
            index = _sample(signals[key], sample)
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("A correction must have a previous and a new decision.")
            before, after = (None if item is None else _decision(item) for item in pair)
            if before == after or current.get(index) != (after if undo else before):
                raise ValueError("The correction history does not match the saved sample decisions.")
            current[index] = before if undo else after
            patch[index] = (before, after)
        history.append((key, patch))
    history.reverse()
    return history


def _review(data, raw):
    processing = data.get("processing")
    if not isinstance(processing, dict) or not processing.keys() <= raw.signals.keys():
        raise ValueError("The workspace refers to an unknown Finapres channel.")
    signals = {key: raw.signals[key] for key in processing}
    for key, settings in processing.items():
        if not is_finapres_measurement(signals[key]):
            raise ValueError(f"Cannot apply corrections to {key}.")
        validate_settings(settings)
    saved = data.get("edits")
    if not isinstance(saved, dict) or not saved.keys() <= signals.keys():
        raise ValueError("Invalid Finapres workspace corrections.")
    edits = {}
    for key, changes in saved.items():
        if not isinstance(changes, dict):
            raise ValueError(f"Invalid corrections for {key}.")
        edits[key] = {_sample(signals[key], i): _decision(value) for i, value in changes.items()}
    pending = data.get("unexported_edits")
    if (not isinstance(pending, list) or any(not isinstance(k, str) or k not in signals for k in pending)
            or len(pending) != len(set(pending))):
        raise ValueError("Invalid list of signals with unexported corrections.")
    return RestoredRecording(
        raw, {}, edits, _history(data.get("undo"), signals, edits, undo=True),
        _history(data.get("redo"), signals, edits, undo=False), set(pending),
    )


def capture_recording(raw_session, session, edits, undo, redo, unexported_edits) -> dict:
    """Capture applied settings separately from any pending control changes."""
    hashes = source_hashes_from_session(raw_session)
    reviewed = source_hashes_from_session(session)
    if (not hashes or (reviewed and reviewed != hashes) or session.session_key != raw_session.session_key
            or session.signals.keys() != raw_session.signals.keys()):
        raise ValueError("The review must be linked to the original Finapres recording.")
    processing = {}
    for key, signal in session.signals.items():
        applied = signal.metadata.get("finapres_processing")
        if (applied is None) != (signal.y_cleaned is None):
            raise ValueError(f"Cannot reconstruct the applied processing for {key}.")
        if applied is not None:
            if applied.get("edits") != edits.get(key, {}):
                raise ValueError(f"Corrections for {key} do not match the applied processing.")
            processing[key] = {field: applied.get(field) for field in SETTINGS}

    def history(stack):
        return [[key, {str(i): list(pair) for i, pair in patch.items()}] for key, patch in stack]

    data = {
        "session_key": raw_session.session_key, "source_hashes": hashes, "processing": processing,
        "edits": {key: {str(i): value for i, value in changes.items()} for key, changes in edits.items()},
        "undo": history(undo), "redo": history(redo), "unexported_edits": sorted(unexported_edits),
    }
    _review(data, raw_session)
    return data


def restore_recording(data) -> RestoredRecording:
    """Verify every selected file, including markers, before replaying corrections."""
    hashes = data.get("source_hashes") if isinstance(data, dict) else None
    if not isinstance(hashes, dict) or not hashes or not all(
        isinstance(path, str) and Path(path).is_absolute() and Path(path).suffix.lower() in {".csv", ".txt", ".tsv"}
        and isinstance(digest, str) and len(digest) == 64 for path, digest in hashes.items()
    ):
        raise ValueError("The workspace needs the original Finapres file paths and hashes.")
    paths = list(hashes)
    try:
        if not all(Path(path).is_file() for path in paths) or compute_source_hashes(paths, use_cache=False) != hashes:
            raise ValueError("A Finapres workspace source file has changed or is missing.")
        raw = load_finapres_session(paths)
    except OSError as exc:
        raise ValueError(f"Could not reopen the Finapres workspace sources. {exc}") from exc
    if source_hashes_from_session(raw) != hashes or data.get("session_key") != raw.session_key:
        raise ValueError("The recording does not match the saved Finapres workspace.")
    result = _review(data, raw)
    result.signals = {
        key: process_finapres_signal(raw.signals[key], edits=result.edits.get(key), **settings)
        for key, settings in data["processing"].items()
    }
    return result
