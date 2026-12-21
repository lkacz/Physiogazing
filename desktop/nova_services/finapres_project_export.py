"""Cumulative, label-aligned Finapres means for statistical analysis."""

from __future__ import annotations

import csv
import hashlib
import math
import re
import tempfile
from contextlib import closing, contextmanager, nullcontext
from numbers import Real
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

from nova_services.export_service import (
    _atomic_text_write,
    _csv_safe,
    _file_lock,
    _safe_replace,
)
from nova_services.finapres_means import FINAPRES_MEAN_METRICS, finapres_mean_rows, finapres_mean_table
from nova_services.io_service import extract_session_identity
from nova_services.state_cache_keys import source_hashes_from_session
from nova_services.study_service import verify_session_source_hashes

_PROJECT_TYPE = "SuperNova.Finapres.ProjectMeans.1"
_IDENTITY = ("session_uid", "participant_id", "session")
_LONG_FIELDS = {"block", "block_id", "segment_id", "window_type", "signal_id", "unit", "mean"}
_WIDE_PREFIXES = tuple(f"{metric} | " for metric in FINAPRES_MEAN_METRICS)
_DIGEST = re.compile(r"[0-9a-f]{64}")
_EXCEL_TEXT_LIMIT = 32_767
_WIDE_METADATA = {
    "export_revision", "manual_edit_count", "approved_count", "device_qc_applied", "segment_results_hash",
    "windows_to_review", "review_summary",
}


class ProjectChangeRequired(ValueError):
    """Request approval for a particular version of an existing recording."""

    def __init__(self, message, fingerprint):
        super().__init__(message)
        self.fingerprint = fingerprint


def finapres_project_recording_id(source_hashes: dict[str, str]) -> str:
    """Identify the imported recording by its file contents, independent of paths and review edits."""
    digests = sorted(str(value).lower() for value in source_hashes.values())
    if not digests or any(not _DIGEST.fullmatch(digest) for digest in digests):
        raise ValueError("Reopen the original Finapres files to identify this recording for project export.")
    return hashlib.sha256("".join(digests).encode("ascii")).hexdigest()


def _header_layout(header):
    if (not all(isinstance(key, str) and key for key in header)
            or len(set(header)) != len(header) or tuple(header[:3]) != _IDENTITY):
        raise ValueError("This file is not a Physiogazing cumulative project export. Choose a new project file.")
    if _LONG_FIELDS.issubset(header):
        return "long"
    columns = [key for key in header[3:] if key not in _WIDE_METADATA]
    if any(key.startswith("mean | ") for key in columns) and all(key.startswith(_WIDE_PREFIXES) for key in columns):
        return "wide"
    raise ValueError("Unrecognized cumulative project columns. Choose a Physiogazing project export.")


def _check_workbook(book):
    if book.properties.identifier != _PROJECT_TYPE or not {"Wide", "Long"}.issubset(book.sheetnames):
        raise ValueError("Choose a Physiogazing project workbook or a new .xlsx file.")


@contextmanager
def _read_project_file(path):
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        yield
    except (BadZipFile, InvalidFileException, csv.Error, UnicodeError, SyntaxError,
            EOFError, KeyError, TypeError) as exc:
        raise ValueError(f"Could not read the project file '{path.name}'. Check its format and contents.") from exc


def existing_finapres_project_layout(path: str | Path) -> str | None:
    """Return an existing project's layout so the picker can offer a matching update."""
    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".csv"):
        raise ValueError("Choose a .xlsx project workbook or a .csv project file.")
    if not path.exists():
        return None
    with _read_project_file(path):
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return _header_layout(next(csv.reader(handle, strict=True), []))
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True)
        try:
            _check_workbook(book)
            for title in ("Wide", "Long"):
                header = next(book[title].values, ())
                if _header_layout(header) != title.lower():
                    raise ValueError(f"The project worksheet {title} has an unexpected layout.")
        finally:
            book.close()
    return "both"


def finapres_project_participant(path: str | Path, session_uid: str) -> str | None:
    """Find a previously exported ID, including an explicit blank ID."""
    path = Path(path)
    if not path.exists():
        return None
    with _read_project_file(path):
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.reader(handle, strict=True)
                header = next(reader, [])
                _header_layout(header)
                for uid, participant, *_ in _project_data_rows(header, reader):
                    if uid == session_uid:
                        return participant
            return None
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True)
        try:
            _check_workbook(book)
            for uid, participant in book["Wide"].iter_rows(min_row=2, max_col=2, values_only=True):
                if uid == session_uid:
                    return str(participant) if participant is not None else ""
        finally:
            book.close()
    return None


def _session_identity(row):
    participant = row["participant_id"]
    return row["session"], "" if participant is None else participant


def _project_data_rows(header, values):
    """Skip blank spreadsheet rows while validating that actual records are complete."""
    for parts in values:
        if all(value in (None, "") for value in parts):
            continue
        if len(parts) != len(header):
            raise ValueError("A project row has a different number of values than its header.")
        yield parts


def _read_table(header, values, layout, *, csv_input=False):
    """Read managed rows by verified recording key; reject ragged or duplicate entries."""
    if _header_layout(header) != layout:
        raise ValueError("This project has a different layout. Use its existing layout or a new filename.")
    sessions = {}
    seen = set()
    for parts in _project_data_rows(header, values):
        # A previously exported Wide row may use only a few of the accumulated
        # columns. Keep missing cells implicit when preserving that row.
        if layout == "wide":
            row = dict(zip(_IDENTITY, parts[:len(_IDENTITY)]))
            row.update((key, value) for key, value in zip(header[3:], parts[3:]) if value not in (None, ""))
        else:
            row = dict(zip(header, parts))
            if row["unit"] is None:  # Excel reads an empty text cell as None.
                row["unit"] = ""
        uid = row["session_uid"]
        if not isinstance(uid, str) or not _DIGEST.fullmatch(uid) or not row["session"]:
            raise ValueError("A project row is missing its recording identity.")
        values_to_check = row.items() if layout == "wide" else ((k, row.get(k)) for k in FINAPRES_MEAN_METRICS)
        for field, value in values_to_check:
            if field in _IDENTITY or field in _WIDE_METADATA or value in (None, ""):
                continue
            try:
                numeric = float(value) if csv_input else value
            except ValueError:
                numeric = None
            if isinstance(numeric, bool) or not isinstance(numeric, Real) or not math.isfinite(numeric):
                raise ValueError(f"A stored mean in '{field[:80]}' must be numeric or empty. Check the project file.")
        key = uid if layout == "wide" else (uid, row["segment_id"], row["signal_id"])
        if key in seen:
            raise ValueError("The project contains duplicate rows for the same recording and measurement.")
        seen.add(key)
        rows = sessions.setdefault(uid, [])
        if rows and _session_identity(rows[0]) != _session_identity(row):
            raise ValueError("The project has conflicting labels or participant IDs for one recording.")
        rows.append(row)
    return sessions


def _edit_count(rows):
    # Counts in Long refer to a signal, repeated for each of its windows.
    return sum({row.get("signal_id"): int(row.get("manual_edit_count") or 0) for row in rows}.values())


def _check_replacement(prior, current, layout, approval):
    """Compare the locked file with the proposed rows before replacing anything.

    The desktop starts with an empty approval. Programmatic upserts retain
    their explicit replace semantics. Withdrawal always requires approval.
    """
    if not prior:
        if not current:
            raise ValueError("This recording has no results to withdraw from the selected project.")
        if approval:
            raise ValueError("This recording was removed while you reviewed the update. Check the project and retry.")
        return
    if approval is None and current:
        return

    def values(rows):
        if not rows:
            return {}
        if layout == "wide":
            grouped = {}
            for column, value in _filled_project_means(rows[0]).items():
                metric, _, measurement = column.partition(" | ")
                grouped.setdefault(measurement, {})[metric] = value
            return grouped
        # A legacy/F7 row can lack time statistics. Adding them preserves the
        # previous measurement. Replacing or dropping a stored value needs review.
        return {
            (r["segment_id"], r["signal_id"], r["unit"]): {
                k: r[k] for k in FINAPRES_MEAN_METRICS if k == "mean" or r.get(k) not in (None, "")
            } for r in rows
        }

    def equal(a, b):
        if a in (None, "") or b in (None, ""):
            return a in (None, "") and b in (None, "")
        return math.isclose(float(a), float(b), rel_tol=1e-14)

    old, new = values(prior), values(current)
    common = old.keys() & new.keys()
    changed = {
        key for key in common
        if any(not equal(value, new[key].get(metric)) for metric, value in old[key].items())
    }
    removed = old.keys() - new.keys()
    approvals = sum(r.get("review_status") == "approved" for r in prior) if layout == "long" else int(
        prior[0].get("approved_count") or 0
    )
    warnings = []
    if removed or changed:
        affected_keys = removed | changed
        if layout == "wide":
            affected = [key for key in old if key in affected_keys]
        else:
            affected = [
                f"{r['segment']} · {r['signal_id']}" for r in prior
                if (r["segment_id"], r["signal_id"], r["unit"]) in affected_keys
            ]
        examples = "\n".join(label[:140] for label in affected[:4])
        more = f"\n… and {len(affected) - 4} more" if len(affected) > 4 else ""
        warnings.append(f"Changed or removed measurements\n{examples}{more}")
    if current:
        if _session_identity(prior[0]) != _session_identity(current[0]):
            warnings.append("The participant ID or recording label will change.")
        if any(r.get("segment_results_hash") for r in prior) and not current[0].get("segment_results_hash"):
            warnings.append("This update replaces verified F7 results and their review status with session means.")
        if _edit_count(prior) > _edit_count(current):
            warnings.append("There are fewer manual corrections. Opening raw files does not restore prior edits.")
        elif changed and not _edit_count(current):
            warnings.append("No manual corrections are recorded in this update. Opening raw files does not restore prior edits.")
        old_qc = {str(r["device_qc_applied"]) for r in prior if r.get("device_qc_applied") not in (None, "")}
        new_qc = {str(r["device_qc_applied"]) for r in current if r.get("device_qc_applied") not in (None, "")}
        if old_qc and old_qc != new_qc:
            warnings.append(f"Device QC changes from {', '.join(sorted(old_qc))} to {', '.join(sorted(new_qc)) or 'unknown'}.")
        if layout == "long":
            approved = {(r["segment_id"], r["signal_id"]) for r in prior if r.get("review_status") == "approved"}
            still_approved = {(r["segment_id"], r["signal_id"]) for r in current if r.get("review_status") == "approved"}
            if approved - still_approved:
                warnings.append("Previously approved results will be removed or lose approval.")
        elif approvals > int(current[0].get("approved_count") or 0):
            warnings.append("The update includes fewer approved results.")
        if not (removed or changed or warnings):
            return
    else:
        warnings.append("No eligible measurements remain. Cancelling leaves the previous results in this project.")
    summary = (
        f"Recording {prior[0]['session']}\n"
        f"Measurements added: {len(new) - len(common)}, replaced: {len(common)} "
        f"({len(changed)} changed means or coverage), removed: {len(removed)}.\n"
        f"Previously approved: {approvals}. Prior session archives will be kept."
    )
    # Bind approval to both the stored recording and this specific proposal.
    # The newly generated revision is the only value that changes on retry.
    digest = hashlib.sha256()
    for row in prior:
        digest.update(repr(row).encode("utf-8"))
    for row in current:
        digest.update(repr({k: v for k, v in row.items() if k != "export_revision"}).encode("utf-8"))
    fingerprint = digest.hexdigest()
    if approval == fingerprint:
        return
    action = "Replace this recording’s project results?" if current else "Withdraw this recording’s project results?"
    raise ProjectChangeRequired("\n\n".join([summary, *warnings, action]), fingerprint)


def _replace_session(
    layout, mean_rows, uid, participant, old_headers, sessions, *, default_participant_id=None, csv_output=False,
    approval=None, check_change=True,
):
    prior = sessions.get(uid)
    if not mean_rows:
        if check_change or not prior:
            _check_replacement(prior, [], layout, approval)
        del sessions[uid]
        return list(old_headers), [row for rows in sessions.values() for row in rows]
    headers, current = finapres_mean_table(mean_rows, layout)
    if layout == "wide":
        policies = {r.get("device_qc_applied") for r in mean_rows}
        notes = [r["review_notes"] for r in mean_rows if r.get("review_notes")]
        current[0].update(
            windows_to_review=len(notes),
            review_summary=" · ".join(dict.fromkeys(notes)),
            export_revision=mean_rows[0]["export_revision"],
            manual_edit_count=_edit_count(mean_rows),
            approved_count=sum(r.get("review_status") == "approved" for r in mean_rows),
            device_qc_applied=next(iter(policies)) if len(policies) == 1 else "mixed",
            segment_results_hash=mean_rows[0].get("segment_results_hash"),
        )
    if participant is None:
        participant = prior[0]["participant_id"] if prior else default_participant_id
    participant = "" if participant is None else str(participant)
    current = [dict(row, participant_id=participant, session_uid=uid) for row in current]
    if csv_output:
        # Existing CSV rows are already serialized (including signed numbers).
        current = [{key: _csv_safe(value) for key, value in row.items()} for row in current]
    if check_change:
        _check_replacement(prior, current, layout, approval)
    sessions[uid] = current
    fields = dict.fromkeys((*_IDENTITY, *old_headers, *headers))
    for row in current:
        fields.update(dict.fromkeys(row))
    return list(fields), [row for rows in sessions.values() for row in rows]


def _update_csv(path, mean_rows, uid, participant, layout, default_participant_id, approval):
    header, sessions = [], {}
    if path.exists():
        with _read_project_file(path), path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            header = next(reader, [])
            sessions = _read_table(header, reader, layout, csv_input=True)
    fields, rows = _replace_session(
        layout, mean_rows, uid, participant, header, sessions,
        default_participant_id=default_participant_id, csv_output=True, approval=approval,
    )

    def write(handle):
        size_limit = csv.field_size_limit()
        for field in fields:
            if len(field) > size_limit:
                raise ValueError(f"A project column name exceeds the CSV field size limit: {field[:80]}.")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for field, value in row.items():
                if isinstance(value, str) and len(value) > size_limit:
                    raise ValueError(f"Text in '{field[:80]}' exceeds the CSV field size limit.")
            writer.writerow(row)

    _atomic_text_write(path, write, encoding="utf-8-sig", newline="")


def _write_sheet(sheet, fields, rows):
    from openpyxl.utils import get_column_letter
    from openpyxl.utils.exceptions import IllegalCharacterError

    if len(fields) > 16_384 or len(rows) + 1 > 1_048_576:
        raise ValueError("These results exceed the Excel worksheet limit. Choose a long project CSV.")
    indices = {key: index for index, key in enumerate(fields, 1)}

    def write_cell(number, key, value):
        if isinstance(value, str) and len(value) > _EXCEL_TEXT_LIMIT:
            raise ValueError(f"Text in '{key[:80]}' exceeds the Excel cell limit. Choose a project CSV.")
        try:
            cell = sheet.cell(number, indices[key], value)
        except IllegalCharacterError as exc:
            raise ValueError(f"Text in '{key[:80]}' cannot be written to Excel. Choose a project CSV.") from exc
        if isinstance(value, str):
            cell.data_type = "s"

    for key in fields:
        write_cell(1, key, key)
    for number, row in enumerate(rows, 2):
        for key, value in row.items():
            if value is not None:
                write_cell(number, key, value)
    sheet.freeze_panes = "D2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(fields))}{len(rows) + 1}"
    for index, key in enumerate(fields, 1):
        sheet.column_dimensions[get_column_letter(index)].width = min(55, max(14, len(key) + 2))


def _read_replaced_sheet(sheet, old_rows):
    """Clear previously populated cells while streaming prior values."""
    for row_number, values in enumerate(old_rows, 2):
        for column, value in enumerate(values, 1):
            if value is not None:
                sheet.cell(row_number, column).value = None
        yield values


def _filled_project_means(row):
    return {key: value for key, value in row.items() if key.startswith(_WIDE_PREFIXES) and value not in (None, "")}


def _update_workbook(path, mean_rows, uid, participant, default_participant_id, approval):
    from openpyxl import Workbook, load_workbook

    existing = path.exists()
    with _read_project_file(path):
        book = load_workbook(path) if existing else Workbook()
    try:
        if existing:
            _check_workbook(book)
        else:
            book.properties.identifier = _PROJECT_TYPE
            book.active.title = "Wide"
            book.create_sheet("Long")
        with _read_project_file(path):
            prior_context = closing(load_workbook(path, read_only=True)) if existing else nullcontext()
            with prior_context as prior:
                prior_metadata = None
                prior_wide_means = {}
                for title in ("Wide", "Long"):
                    sheet = book[title]
                    layout = title.lower()
                    fields, sessions = [], {}
                    if prior is not None:
                        # The writable iterator creates a Cell for every blank
                        # in a wide, sparse worksheet. Stream the old values.
                        values = iter(prior[title].values)
                        fields = next(values, ())
                        sessions = _read_table(fields, _read_replaced_sheet(sheet, values), layout)
                        metadata = {key: _session_identity(rows[0]) for key, rows in sessions.items()}
                        if prior_metadata is not None and prior_metadata.keys() != metadata.keys():
                            raise ValueError("The Wide and Long sheets contain different recordings. Check the project file.")
                        if prior_metadata is not None and prior_metadata != metadata:
                            raise ValueError("The Wide and Long sheets disagree on recording labels or participant IDs.")
                        prior_metadata = metadata
                        if layout == "wide":
                            prior_wide_means = {key: _filled_project_means(rows[0]) for key, rows in sessions.items()}
                        else:
                            for key, rows in sessions.items():
                                _, (expected,) = finapres_mean_table(rows, "wide")
                                if prior_wide_means[key] != _filled_project_means(expected):
                                    raise ValueError(
                                        "The Wide and Long sheets disagree on stored means. Check the project file."
                                    )
                    fields, rows = _replace_session(
                        layout, mean_rows, uid, participant, fields, sessions,
                        default_participant_id=default_participant_id,
                        approval=approval, check_change=layout == "long",
                    )
                    _write_sheet(sheet, fields, rows)

        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".finapres-project-") as temp:
            staged = Path(temp) / "project.xlsx"
            book.save(staged)
            _safe_replace(staged, path)
    finally:
        book.close()


def publish_finapres_project_rows(
    path, rows, *, session_uid, participant_id=None, default_participant_id=None, layout="both",
    export_revision=None, approval=None, withdraw=False,
) -> Path:
    """Insert or replace a recording's complete set of reviewed means in one project file."""
    path = Path(path).absolute()
    layout = "wide" if layout == "short" else layout
    if not ((path.suffix.lower() == ".xlsx" and layout == "both")
            or (path.suffix.lower() == ".csv" and layout in ("wide", "long"))):
        raise ValueError("Choose .xlsx for both layouts or .csv for one wide or long table.")
    if not isinstance(session_uid, str) or not _DIGEST.fullmatch(session_uid):
        raise ValueError("A valid Finapres recording fingerprint is required.")
    revision = export_revision or uuid4().hex
    rows = [dict(row, export_revision=revision) for row in rows]
    if withdraw:
        if rows or not path.is_file():
            raise ValueError("To withdraw a recording, choose an existing project and supply no measurements.")
    elif not rows or len({row.get("session") for row in rows}) != 1 or not rows[0].get("session"):
        raise ValueError("Provide the reviewed means of one identified Finapres recording.")
    if any(not _LONG_FIELDS.issubset(row) for row in rows):
        raise ValueError("Each project measurement needs its labeled block, segment, signal, unit and mean.")
    for row in rows:
        for field in FINAPRES_MEAN_METRICS:
            value = row.get(field)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)):
                raise ValueError(f"The {field} for '{row['signal_id']}' in '{row['block']}' must be finite or empty.")
    measurements = {(row["segment_id"], row["signal_id"]) for row in rows}
    if len(rows) != len(measurements):
        raise ValueError("The recording contains duplicate segment and signal measurements.")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Choose a regular file for the cumulative project export.")
    with _file_lock(path):
        if layout == "both":
            _update_workbook(path, rows, session_uid, participant_id, default_participant_id, approval)
        else:
            _update_csv(path, rows, session_uid, participant_id, layout, default_participant_id, approval)
    return path


def _project_source_id(session, source):
    if source.session_key != session.session_key:
        raise ValueError("The project export must use the source recording of the reviewed session.")
    uid = finapres_project_recording_id(verify_session_source_hashes(source))
    reviewed_hashes = source_hashes_from_session(session)
    if reviewed_hashes:
        if finapres_project_recording_id(reviewed_hashes) != uid:
            raise ValueError("The project export source files differ from those of the reviewed session.")
        return uid

    # A dataclass copy of SessionSignals does not retain its import worker's
    # file hashes. Verify the copied native evidence before using the raw ID.
    from numpy import array_equal

    if session.signals.keys() != source.signals.keys():
        raise ValueError("The project export source channels differ from those of the reviewed session.")
    for key, reviewed in session.signals.items():
        original = source.signals[key]
        if original is not reviewed and (
            original.name != reviewed.name
            or not array_equal(original.x_time_sec, reviewed.x_time_sec)
            or not array_equal(original.y_original, reviewed.y_original, equal_nan=True)
            or not array_equal(original.structural_missing_mask, reviewed.structural_missing_mask)
        ):
            raise ValueError(f"The source samples of '{key}' differ from those of the reviewed session.")
    return uid


def update_finapres_project(
    path, *, session, signal_ids, segments, source_session=None, layout="both",
    exclusion_regions=None, block_notes=None, participant_id=None, session_csv_layout=None, approval=None,
) -> Path:
    """Use exactly the reviewed block and bin means available in the session preview."""
    source = session if source_session is None else source_session
    uid = _project_source_id(session, source)
    default_participant_id = extract_session_identity(source.metadata).get("participant_id")
    rows = finapres_mean_rows(
        session, signal_ids, segments, exclusion_regions=exclusion_regions, block_notes=block_notes,
    )
    for row in rows:
        row["manual_edit_count"] = len(session.signals[row["signal_id"]].metadata["finapres_processing"]["edits"])
    if session_csv_layout not in (None, "long", "wide", "both"):
        raise ValueError("Choose long, wide or both for the individual session CSVs.")
    if layout == "long" and session_csv_layout in ("wide", "both"):
        # A long project can accept repeated labels that its requested wide CSV cannot represent.
        finapres_mean_table(rows, "wide")
    revision = uuid4().hex
    result = publish_finapres_project_rows(
        path, rows, session_uid=uid, participant_id=participant_id,
        default_participant_id=default_participant_id, layout=layout, export_revision=revision, approval=approval,
    )
    if session_csv_layout is not None:
        from nova_services.finapres_session_export import _publish_session_csvs

        archive = result.parent / f"{result.name}.sessions"
        try:
            archive.mkdir(exist_ok=True)
            _publish_session_csvs(
                archive, session, signal_ids, segments, exclusion_regions, session_csv_layout, rows,
                session_uid=uid, export_revision=revision,
            )
        except (ValueError, OSError) as exc:
            raise ValueError(
                f"Project results were saved to {result}. Individual session CSVs could not be saved: "
                f"{exc}. Retry Update project to save them."
            ) from exc
    return result
