"""Open one Finapres NOVA export directly, without creating a study."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from nova_research.parsers import detect_file_type
from nova_research.sources.finapres import FILE_TYPE_TO_SOURCE_TAG, METADATA_FIELD_MAP
from nova_services.finapres_processing import is_finapres_measurement
from nova_services.io_service import (
    IngestBlockedError,
    apply_session_key_override,
    classify_nova_bundle_files,
    ensure_session_has_usable_signals,
    finapres_measurement_start,
    load_session_files,
    record_session_ingest_provenance,
)
from nova_services.signal_model import SessionSignals
from nova_services.study_service import (
    compute_source_hashes,
    nova_recording_timestamps,
    scan_data_folder,
)


def finapres_source_paths(session: SessionSignals) -> tuple[Path, ...]:
    """Source members actually parsed for this recording, including auxiliary files."""
    return tuple(Path(path) for path in getattr(session, "_nova_source_hashes", {}))


def _check_unlabelled_members(
    session: SessionSignals, sources: dict[str, str], stamps: dict[Path, list[str]], timestamp: str,
) -> None:
    # NOVA's export name and MeasurementStart are different clocks. A shared
    # filename stamp or validated measurement identity already ties files together.
    headers = session.metadata["_source_metadata"]
    labelled = [tag for tag, path in sources.items() if stamps[Path(path)]]

    def declared(tag: str, key: str) -> bool:
        return any(headers[tag].get(field) for field in METADATA_FIELD_MAP[key])

    for tag, path in sources.items():
        if tag in labelled or not declared(tag, "measurement_start"):
            continue
        if any(
            declared(tag, key) and any(declared(other, key) for other in labelled)
            for key in ("measurement_start", "measurement_id", "session_key")
        ):
            continue  # load_session_files already checked matching header values
        start = finapres_measurement_start(session.metadata["measurement_start"])
        if start is not None and start.strftime("%Y-%m-%d_%H.%M.%S") != timestamp:
            raise IngestBlockedError(
                f"Cannot verify that unlabelled '{Path(path).name}' belongs to this recording. "
                "Its MeasurementStart differs from the filename timestamp and no recording ID is shared. "
                "Choose matching files from one Finapres recording."
            )


def load_finapres_session(paths: str | Path | Sequence[str | Path]) -> SessionSignals:
    """Read a recording folder or an explicit selection of its source files."""
    selection = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not selection or any(not str(item).strip() for item in selection):
        raise IngestBlockedError("Choose a Finapres recording folder or its exported CSV files.")
    files = [Path(item).resolve(strict=True) for item in selection]
    root = files[0] if len(files) == 1 and files[0].is_dir() else None
    skipped: list[str] = []
    if root is not None:
        files = [
            Path(path).resolve(strict=True)
            for bundle in scan_data_folder(str(root), skipped_nova_members=skipped)
            if bundle.format == "finapres_csv"
            for path in bundle.source_paths
            if detect_file_type(Path(path).name) in FILE_TYPE_TO_SOURCE_TAG
        ]
    if not files:
        raise IngestBlockedError("This folder contains no recognized Finapres NOVA source files.")
    for path in files:
        if (
            not path.is_file()
            or path.suffix.lower() not in {".csv", ".txt", ".tsv"}
            or detect_file_type(path.name) not in FILE_TYPE_TO_SOURCE_TAG
        ):
            raise IngestBlockedError(f"Unrecognized Finapres NOVA source file: {path.name}")

    # Resolve each member identically, even when the folder picker starts
    # below a timestamped ancestor. Retain all stamps on an ambiguous name.
    files.sort(key=lambda path: str(path).casefold())
    stamps = {path: nova_recording_timestamps(path) for path in files}
    timestamps = {stamp for matches in stamps.values() for stamp in (matches or [None])}
    parents = {path.parent for path in files}
    if len(timestamps - {None}) > 1 or (None in timestamps and len(parents) > 1):
        raise IngestBlockedError(
            "The selection spans multiple recordings or folders with unlabelled files. "
            "Open the files for one Finapres recording at a time."
        )
    sources = classify_nova_bundle_files([str(path) for path in files])
    source_paths = list(sources.values())
    hashes = compute_source_hashes(source_paths)
    if set(hashes) != set(source_paths):
        raise IngestBlockedError("A Finapres source file could not be read.")
    session = load_session_files(sources, _record_provenance=False, skipped_nova_members=skipped)
    if compute_source_hashes(source_paths) != hashes:
        raise IngestBlockedError("A Finapres source file changed during import. Open the recording again.")
    session._nova_source_hashes = hashes
    ensure_session_has_usable_signals(session, source_label="The selected Finapres files")

    timestamp = next(iter(timestamps - {None}), None)
    if timestamp and None in timestamps:
        _check_unlabelled_members(session, sources, stamps, timestamp)
    measurements = [s for s in session.signals.values() if is_finapres_measurement(s)]
    if not any(np.isfinite(s.y_original).any() for s in measurements):
        raise IngestBlockedError(
            "The selection has no usable Finapres measurements. "
            "Include a measurement file with numeric values, such as Basic Nova."
        )
    if any(s.x_time_sec[0] < 0 for s in measurements):
        raise IngestBlockedError(
            "This recording has negative measurement timestamps. Blocks start at zero or later. "
            "Re-export all measurements and markers on the same timeline starting at zero."
        )
    label = timestamp or session.session_key
    if label == "unknown_session":
        label = files[0].parent.name or files[0].stem
    apply_session_key_override(session, label)
    session.metadata["source_files"] = {tag: Path(path).name for tag, path in sources.items()}
    return record_session_ingest_provenance(session)
