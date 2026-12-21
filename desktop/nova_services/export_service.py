"""
Export pipeline — CSV, XLSX, SPSS (.sav), HTML, and Markdown export of
segment results.

Builds a wide-format row (one row per participant per measurement) and
writes it out in the requested format.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import html
import importlib
import importlib.util
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time as _time
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable

import numpy as np
import pandas as pd

from nova_research.signal_identity import SIGNAL_ALIAS_MAP, resolve_alias
from nova_research.segment_reports import (
    generate_segment_report,
    format_html_report,
    format_markdown_report,
)
from nova_research.segment_reports.report_utils import LITERATURE_REFERENCES
# format_float applies per-metric precision from schema.FLOAT_PRECISION_MAP
from nova_research.segment_reports.schema import SCHEMA_VERSION, format_float
from nova_research.segment_reports.csv_emitter import (
    LONG_QC_COLS,
    build_segment_labels,
    build_long_csv_header,
    emit_long_csv_row,
)
from nova_services.tier1_export_metadata import (
    build_tier1_export_context,
    build_tier1_generated_by_description,
)
from nova_services.app_metadata import APP_NAME, APP_VERSION
from nova_services.segment_review import (
    effective_segment_signal_status,
    segment_signal_is_exportable,
)
from nova_services.provenance_payloads import (
    provenance_scope,
    segment_signal_payload,
)
from nova_services.segment_result_persistence import (
    SEGMENT_RESULTS_PROVENANCE_SIGNAL_ID,
    segment_results_fingerprint,
    segment_results_provenance_payload,
)
from nova_services.study_model import is_unfilled_builder_slot

if TYPE_CHECKING:
    from nova_services.study_model import Recording, StudyFile

# Cache uses (file_size, mtime_ns) as signature — external modifications with identical size/mtime will not be detected
_CSV_APPEND_INDEX_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_XLSX_STREAMING_CELL_THRESHOLD = 200_000


def _reject_error_or_blank_export_rows(
    rows: list[dict[str, Any]],
    *,
    context: str,
) -> None:
    """Fail closed before a sentinel/blank payload can be written as data."""

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(
                f"{context} row {index} has type {type(row).__name__}; "
                "expected dict."
            )
        if row.get("status") == "export_error":
            raise ValueError(
                f"{context} row {index} is an export_error sentinel and "
                "must not be written as data."
            )
        if not row:
            raise ValueError(
                f"{context} row {index} is empty. Export was blocked rather "
                "than writing an all-blank data row."
            )


def _fsync_file_handle(handle: Any) -> None:
    """Flush and fsync an open export file before it is considered written."""

    handle.flush()
    os.fsync(handle.fileno())


def _fsync_file_path(path: str | Path) -> None:
    """fsync a closed export artifact without truncating it."""

    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())


def _replace_with_retry(src: str | Path, dst: str | Path) -> None:
    """Retry a transient Windows lock on a staged file or directory."""
    try:
        os.replace(src, dst)
    except PermissionError:
        if sys.platform == "win32":
            logging.getLogger(__name__).warning(
                "File locked, retrying os.replace: %s", dst)
            _time.sleep(0.5)
            os.replace(src, dst)
        else:
            raise


def _safe_replace(src: str | Path, dst: str | Path) -> None:
    """Durably replace an export artifact, retrying Windows file locks once."""
    _fsync_file_path(src)
    _replace_with_retry(src, dst)
    _fsync_file_path(dst)


def _atomic_text_write(
    filepath: str | Path,
    writer: Callable[[Any], None],
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> None:
    """Write a text artifact via temp file plus durable replacement."""

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent), suffix=".tmp", prefix=f"{path.stem}_",
    )
    open_kwargs: dict[str, Any] = {"encoding": encoding}
    if newline is not None:
        open_kwargs["newline"] = newline
    try:
        with os.fdopen(fd, "w", **open_kwargs) as handle:
            writer(handle)
        _safe_replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


def _csv_safe(value: Any) -> Any:
    """Sanitise a value before writing to CSV to prevent formula injection.

    Spreadsheet applications (Excel, LibreOffice Calc) interpret cell values
    starting with ``=``, ``+``, ``-``, ``@``, ``\\t``, or ``\\r`` as formulas.
    Prefixing with a single-quote neutralises this without corrupting data.
    """
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _is_float_scalar(value: Any) -> bool:
    return isinstance(value, (float, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _is_numpy_integer_scalar(value: Any) -> bool:
    return isinstance(value, np.integer) and not isinstance(value, np.bool_)


def _is_nonfinite_numeric_scalar(value: Any) -> bool:
    return _is_float_scalar(value) and not np.isfinite(float(value))


def _format_export_numeric_scalar(
    value: Any,
    column_name: str,
    precision: int | None = None,
) -> Any:
    """Format scalar numeric values without leaking NumPy scalar types."""

    if _is_float_scalar(value):
        return format_float(float(value), column_name, float_precision=precision)
    if _is_numpy_integer_scalar(value):
        return int(value)
    return value


def _normalise_xlsx_cell(value: Any) -> Any:
    if value is None:
        return None
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return _csv_safe(value)


def _normalise_xlsx_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return an XLSX-safe copy of *df* without trusting caller pre-sanitisation."""
    return df.apply(lambda column: column.map(_normalise_xlsx_cell))


def _formula_safe_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with string cells neutralised for spreadsheet consumers."""
    return df.apply(lambda column: column.map(_csv_safe))


def _dataframe_uses_xlsx_streaming(df: pd.DataFrame) -> bool:
    columns = max(len(df.columns), 1)
    return len(df.index) * columns >= _XLSX_STREAMING_CELL_THRESHOLD


def _write_dataframe_to_xlsx(df: pd.DataFrame, filepath: str | Path) -> None:
    """Write a dataframe to XLSX, streaming large exports to cap memory use."""
    if not _dataframe_uses_xlsx_streaming(df):
        df = _normalise_xlsx_dataframe(df)
        df.to_excel(filepath, index=False, engine="openpyxl")
        return

    from openpyxl import Workbook

    workbook = Workbook(write_only=True)
    worksheet = workbook.create_sheet("Sheet1")
    worksheet.append([str(column) for column in df.columns])
    for row in df.itertuples(index=False, name=None):
        worksheet.append([_normalise_xlsx_cell(value) for value in row])
    workbook.save(filepath)


def _read_xlsx_table(path: Path) -> tuple[pd.DataFrame, str]:
    """Locate the export sheet independently of the user's tab order."""
    with pd.ExcelFile(path, engine="openpyxl") as excel:
        sheets = excel.book.worksheets
        if len(sheets) == 1:
            sheet = sheets[0]
        else:
            keyed = [
                ws for ws in sheets
                if "row_key_unique" in next(ws.values, ())
            ]
            if len(keyed) == 1:
                sheet = keyed[0]
            else:
                raise ValueError("Cannot uniquely identify the Physiogazing data sheet in this workbook.")
        frame = pd.read_excel(excel, sheet_name=sheet.title, dtype=object, keep_default_na=False)
        return frame, sheet._worksheet_path


def _update_xlsx_table(
    path: Path, destination: str, sheet_path: str,
    previous: pd.DataFrame, current: pd.DataFrame,
) -> None:
    """Change only table cells in the existing OOXML package.

    Round-tripping an entire workbook through a spreadsheet library can discard
    unsupported drawings, cached formulas and reviewer extensions on other tabs.
    Keep those package parts intact, along with formatting on existing cells.
    """
    from bisect import bisect_right
    from datetime import date, time
    from itertools import zip_longest
    from numbers import Number
    from xml.dom import minidom
    from openpyxl.compat.strings import safe_string
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE, IllegalCharacterError
    from openpyxl.utils.cell import get_column_letter, range_boundaries
    from openpyxl.utils.datetime import to_ISO8601

    with zipfile.ZipFile(path) as source, zipfile.ZipFile(destination, "w") as target:
        target.comment = source.comment
        for entry in source.infolist():
            if entry.filename != sheet_path:
                with source.open(entry) as old, target.open(entry, "w") as new:
                    shutil.copyfileobj(old, new)
                continue
            doc = minidom.parseString(source.read(entry))
            ns = doc.documentElement.namespaceURI
            sheet_data = doc.getElementsByTagNameNS(ns, "sheetData")[0]
            def element(tag):
                prefix = sheet_data.prefix
                return doc.createElementNS(ns, f"{prefix}:{tag}" if prefix else tag)

            rows = {int(row.getAttribute("r")): row
                    for row in sheet_data.getElementsByTagNameNS(ns, "row")}
            row_numbers = sorted(rows)

            def table_rows(frame):
                yield tuple(frame.columns)
                yield from frame.itertuples(index=False, name=None)

            pairs = zip_longest(table_rows(previous), table_rows(current), fillvalue=())
            for i, (old_row, new_row) in enumerate(pairs):
                row = rows.get(i + 1)
                cells = None
                for j in range(max(len(old_row), len(new_row))):
                    old_value = old_row[j] if j < len(old_row) else None
                    value = _normalise_xlsx_cell(new_row[j]) if j < len(new_row) else None
                    column_name = current.columns[j] if j < len(current.columns) else None
                    if _canonical_export_cell_text(old_value, column_name=column_name) == (
                        _canonical_export_cell_text(value, column_name=column_name)
                    ):
                        continue
                    if row is None:
                        row = element("row")
                        row.setAttribute("r", str(i + 1))
                        pos = bisect_right(row_numbers, i + 1)
                        following = rows[row_numbers[pos]] if pos < len(row_numbers) else None
                        sheet_data.insertBefore(row, following)
                        rows[i + 1] = row
                    if cells is None:
                        cells = {
                            range_boundaries(cell.getAttribute("r"))[0]: cell
                            for cell in row.getElementsByTagNameNS(ns, "c")
                        }
                        column_numbers = sorted(cells)
                    ref = f"{get_column_letter(j + 1)}{i + 1}"
                    cell = cells.get(j + 1)
                    if cell is None:
                        cell = element("c")
                        cell.setAttribute("r", ref)
                        pos = bisect_right(column_numbers, j + 1)
                        following = cells[column_numbers[pos]] if pos < len(column_numbers) else None
                        row.insertBefore(cell, following)
                        cells[j + 1] = cell
                    for child in list(cell.childNodes):
                        if child.localName in {"v", "f", "is"}:
                            cell.removeChild(child)
                    if cell.hasAttribute("t"):
                        cell.removeAttribute("t")
                    if value is None or value == "":
                        continue
                    if isinstance(value, str):
                        if ILLEGAL_CHARACTERS_RE.search(value) or len(value) > 32767:
                            raise IllegalCharacterError(f"Text cannot be represented in Excel cell {ref}")
                        cell.setAttribute("t", "inlineStr")
                        inline = cell.appendChild(element("is"))
                        node = inline.appendChild(element("t"))
                        node.setAttribute("xml:space", "preserve")
                        node.appendChild(doc.createTextNode(value))
                        continue
                    if isinstance(value, (date, time)):
                        cell.setAttribute("t", "d")
                        text = to_ISO8601(value)
                    elif isinstance(value, Number):
                        if isinstance(value, bool):
                            cell.setAttribute("t", "b")
                        text = safe_string(value)
                    else:
                        raise ValueError(f"Unsupported XLSX cell value at {ref}: {type(value).__name__}")
                    cell.appendChild(element("v")).appendChild(doc.createTextNode(text))
            for dim in doc.getElementsByTagNameNS(ns, "dimension"):
                _, _, old_col, old_row = range_boundaries(dim.getAttribute("ref"))
                end_col = max(old_col, len(current.columns))
                end_row = max(old_row, len(current.index) + 1)
                dim.setAttribute("ref", f"A1:{get_column_letter(end_col)}{end_row}")
            target.writestr(entry, doc.toxml(encoding="utf-8").replace(b"\r", b"&#13;"))
            doc.unlink()


def _csv_append_cache_key(filepath: Path, delimiter: str) -> tuple[str, str]:
    return (str(filepath.resolve()), delimiter)


def _csv_file_signature(filepath: Path) -> tuple[int, int]:
    stat = filepath.stat()
    return stat.st_size, stat.st_mtime_ns


def _read_csv_sections(filepath: Path) -> tuple[list[str], list[str]]:
    """Only lines before the CSV header can be schema comments."""
    preamble = []
    with filepath.open("r", newline="", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.startswith("#"):
                preamble.append(line)
            elif line.strip():
                return preamble, [line, *handle]
    return preamble, []


def _read_existing_csv_rows(
    filepath: Path,
    delimiter: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    _, lines = _read_csv_sections(filepath)
    if not lines:
        return [], []
    reader = csv.DictReader(lines, delimiter=delimiter)
    return list(reader.fieldnames or []), list(reader)


def read_export_csv_rows(
    filepath: str | Path,
    *,
    delimiter: str | None = None,
) -> tuple[list[dict[str, Any]], str | None, str]:
    """Read a Physiogazing CSV, excluding schema comments.

    Returns ``(rows, embedded_data_hash, delimiter)``.  This is the canonical
    readback path used by manifest generation and post-export verification, so
    schema preambles can never be mistaken for headers or data rows.
    """
    path = Path(filepath)
    preamble, data_lines = _read_csv_sections(path)

    embedded_hash: str | None = None
    detected_delimiter = delimiter
    for line in preamble:
        match = re.match(r"^#\s*Data_Hash\s*([,;\t|])\s*(\S+)", line)
        if match:
            embedded_hash = match.group(2)
            if detected_delimiter is None:
                detected_delimiter = match.group(1)

    if not data_lines:
        return [], embedded_hash, detected_delimiter or ","
    if detected_delimiter is None:
        try:
            detected_delimiter = csv.Sniffer().sniff(
                data_lines[0],
                delimiters=",;\t|",
            ).delimiter
        except csv.Error:
            detected_delimiter = ","
    reader = csv.DictReader(data_lines, delimiter=detected_delimiter)
    if not reader.fieldnames:
        raise ValueError(f"CSV file '{path}' has no header row.")
    return list(reader), embedded_hash, detected_delimiter


def read_tabular_export_rows(
    filepath: str | Path,
    *,
    delimiter: str | None = None,
) -> list[dict[str, Any]]:
    """Read logical rows from a supported tabular export artifact."""
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        rows, _data_hash, _delimiter = read_export_csv_rows(
            path,
            delimiter=delimiter,
        )
        return rows
    if suffix == ".xlsx":
        frame, _ = _read_xlsx_table(path)
        return frame.to_dict(orient="records")
    if suffix == ".sav":
        import pyreadstat

        frame, metadata = pyreadstat.read_sav(str(path))
        return _restore_spss_column_names(frame, metadata).to_dict(
            orient="records",
        )
    raise ValueError(f"Unsupported tabular export format: {suffix or path.name}")


def _logical_rows_equal(
    left: dict[str, Any],
    right: dict[str, Any],
    fieldnames: Iterable[str] | None = None,
) -> bool:
    """Compare tabular rows independently of reader-inferred Python types."""
    columns = list(fieldnames or dict.fromkeys([*left.keys(), *right.keys()]))
    return all(
        _canonical_export_cell_text(left.get(column), column_name=column)
        == _canonical_export_cell_text(right.get(column), column_name=column)
        for column in columns
    )


def _csv_has_schema_header(filepath: Path) -> bool:
    try:
        with open(filepath, "r", newline="", encoding="utf-8-sig") as f:
            for line in f:
                stripped = line.lstrip("\ufeff").strip()
                if not stripped:
                    continue
                return stripped.startswith("# Schema_Version")
    except OSError:
        return False
    return False


def _read_csv_schema_version(filepath: Path) -> str | None:
    """Return the declared Physiogazing CSV schema version, if present."""
    try:
        with open(filepath, "r", newline="", encoding="utf-8-sig") as handle:
            for line in handle:
                stripped = line.lstrip("\ufeff").strip()
                if not stripped:
                    continue
                match = re.match(
                    r"^#\s*Schema_Version\s*[,;\t|]\s*([^\s,;\t|]+)",
                    stripped,
                )
                if match:
                    return match.group(1).strip()
                if not stripped.startswith("#"):
                    return None
    except OSError:
        return None
    return None


def _validate_csv_append_schema(filepath: Path) -> None:
    declared = _read_csv_schema_version(filepath)
    if declared is not None and declared != SCHEMA_VERSION:
        raise ValueError(
            f"Cannot append to CSV export '{filepath}': it declares schema "
            f"{declared}, but this exporter writes {SCHEMA_VERSION}. Export "
            "to a new target or run an explicit migration."
        )


def _load_csv_append_index(
    filepath: Path,
    delimiter: str,
) -> tuple[list[str], set[str]]:
    cache_key = _csv_append_cache_key(filepath, delimiter)
    signature = _csv_file_signature(filepath)
    cached = _CSV_APPEND_INDEX_CACHE.get(cache_key)
    if cached is not None and cached.get("signature") == signature:
        return list(cached["fieldnames"]), cached["row_keys"]

    fieldnames, rows = _read_existing_csv_rows(filepath, delimiter)
    row_keys: set[str] = set()
    if "row_key_unique" in fieldnames:
        for existing_row in rows:
            row_key = str(existing_row.get("row_key_unique", "")).strip()
            if row_key:
                row_keys.add(row_key)

    if not fieldnames:
        _CSV_APPEND_INDEX_CACHE.pop(cache_key, None)
        return [], set()

    _CSV_APPEND_INDEX_CACHE[cache_key] = {
        "signature": signature,
        "fieldnames": fieldnames,
        "row_keys": row_keys,
    }
    return list(fieldnames), row_keys


def _update_csv_append_index_cache(
    filepath: Path,
    delimiter: str,
    fieldnames: list[str],
    row_keys: set[str],
) -> None:
    _CSV_APPEND_INDEX_CACHE[_csv_append_cache_key(filepath, delimiter)] = {
        "signature": _csv_file_signature(filepath),
        "fieldnames": list(fieldnames),
        "row_keys": set(row_keys),
    }


def normalise_export_issue_list(
    issues: list[Any] | None,
) -> list[dict[str, Any]]:
    """Return export issues in a stable structured shape."""
    reserved_keys = {"severity", "category", "message", "session_key", "artifact"}
    normalised: list[dict[str, Any]] = []
    for issue in issues or []:
        if isinstance(issue, dict):
            message = str(issue.get("message", "")).strip()
            if not message:
                continue
            entry: dict[str, Any] = {
                "severity": str(issue.get("severity", "warning")).strip().lower() or "warning",
                "category": str(issue.get("category", "export")).strip() or "export",
                "message": message,
            }
            session_key = issue.get("session_key")
            if session_key not in (None, ""):
                entry["session_key"] = str(session_key)
            artifact = issue.get("artifact")
            if artifact not in (None, ""):
                entry["artifact"] = str(artifact)
            for key, value in issue.items():
                if key in reserved_keys:
                    continue
                entry[str(key)] = value
            normalised.append(entry)
            continue

        message = str(issue).strip()
        if not message:
            continue
        normalised.append(
            {
                "severity": "warning",
                "category": "export",
                "message": message,
            }
        )
    return normalised


def format_export_issue(issue: Any) -> str:
    """Return a readable one-line representation of one export issue."""
    normalised = normalise_export_issue_list([issue])
    if not normalised:
        return ""
    entry = normalised[0]
    severity = str(entry.get("severity", "warning")).upper()
    category = str(entry.get("category", "export"))
    message = str(entry.get("message", ""))
    scope_parts: list[str] = []
    if entry.get("session_key"):
        scope_parts.append(str(entry["session_key"]))
    if entry.get("artifact"):
        scope_parts.append(str(entry["artifact"]))
    if scope_parts:
        return f"[{severity}] {category} ({', '.join(scope_parts)}): {message}"
    return f"[{severity}] {category}: {message}"


def study_recording_data_availability_issues(
    study: Any,
    analysis_cache: dict[str, Any] | None,
    *,
    context_label: str = "Study export",
) -> list[dict[str, Any]]:
    """Return structured errors for recordings missing cached segment rows."""
    issues: list[dict[str, Any]] = []
    participants = getattr(study, "participants", {}) or {}
    cache = analysis_cache if isinstance(analysis_cache, dict) else {}
    for pid, participant in participants.items():
        sessions = getattr(participant, "sessions", {}) or {}
        for slabel, session in sessions.items():
            session_key = f"{pid}|{slabel}"
            for rec in getattr(session, "recordings", []) or []:
                rec_id = str(getattr(rec, "id", "") or "").strip()
                if not rec_id:
                    continue
                if is_unfilled_builder_slot(study, rec):
                    continue
                cached = cache.get(rec_id)
                segment_results = (
                    cached.get("segment_results")
                    if isinstance(cached, dict)
                    else None
                )
                if segment_results:
                    continue
                label = (
                    getattr(rec, "recording_label", "")
                    or getattr(rec, "format", "")
                    or rec_id
                )
                issues.append(
                    {
                        "severity": "error",
                        "category": "data_availability",
                        "artifact": rec_id,
                        "session_key": session_key,
                        "message": (
                            f"{context_label} cannot include recording "
                            f"{rec_id!r} ({label}) from session "
                            f"{session_key!r} because it is missing cached "
                            "segment_results. Run or refresh segment "
                            "computation before exporting."
                        ),
                    }
                )
    return issues


def study_session_export_coverage_issues(
    study: Any,
    long_rows: list[dict[str, Any]] | None,
    *,
    context_label: str = "Study export",
) -> list[dict[str, Any]]:
    """Return errors for study sessions with no exportable metric rows."""
    requested_session_scope: list[str] = []
    participants = getattr(study, "participants", {}) or {}
    for pid, participant in participants.items():
        sessions = getattr(participant, "sessions", {}) or {}
        for slabel, session in sessions.items():
            recordings = [
                rec for rec in (getattr(session, "recordings", []) or [])
                if not is_unfilled_builder_slot(study, rec)
            ]
            if not recordings:
                continue
            requested_session_scope.append(f"{pid}|{slabel}")

    included_seen = {
        f"{row.get('participant_id')}|{row.get('session')}"
        for row in (long_rows or [])
        if isinstance(row, dict)
        and str(row.get("participant_id", "")).strip()
        and str(row.get("session", "")).strip()
    }
    missing_sessions = [
        key for key in requested_session_scope if key not in included_seen
    ]
    return [
        {
            "severity": "error",
            "category": "data_availability",
            "session_key": session_key,
            "message": (
                f"{context_label} cannot include session {session_key!r} "
                "because no exportable metric rows were produced after "
                "applying export selection, segment review state, and signal "
                "filters. Adjust the export selection/review state or refresh "
                "segment computation before exporting."
            ),
        }
        for session_key in missing_sessions
    ]


_STUDY_CONTEXT_SUFFIXES = ("_review_status", *(f"_{name}" for name in LONG_QC_COLS))


def _study_metric_column(key: str) -> bool:
    """Review decisions and recording-wide QC counts are context, not signal results."""
    return not key.endswith(_STUDY_CONTEXT_SUFFIXES)


def study_recording_export_coverage_issues(
    study: Any,
    long_rows: list[dict[str, Any]] | None,
    *,
    context_label: str = "Study export",
) -> list[dict[str, Any]]:
    """Return errors for recordings with no exported metric columns."""
    rows = [row for row in (long_rows or []) if isinstance(row, dict)]
    issues: list[dict[str, Any]] = []
    participants = getattr(study, "participants", {}) or {}
    for pid, participant in participants.items():
        sessions = getattr(participant, "sessions", {}) or {}
        for slabel, session in sessions.items():
            session_key = f"{pid}|{slabel}"
            session_rows = [
                row for row in rows
                if str(row.get("participant_id", "")).strip() == str(pid)
                and str(row.get("session", "")).strip() == str(slabel)
            ]
            recordings = [
                rec for rec in (getattr(session, "recordings", []) or [])
                if not is_unfilled_builder_slot(study, rec)
            ]
            # A metric belonging to "ecg_aux" cannot prove coverage for "ecg".
            prefixes = sorted(
                (_recording_export_prefix(rec) for rec in recordings),
                key=len, reverse=True,
            )
            covered = set()
            demographics = getattr(participant, "demographics", {}) or {}
            for row in session_rows:
                for key in row:
                    if key in _STRUCTURAL_KEYS or key in demographics:
                        continue
                    if not _study_metric_column(str(key)):
                        continue
                    for prefix in prefixes:
                        if str(key).startswith(f"{prefix}_"):
                            covered.add(prefix)
                            break
            for rec in recordings:
                rec_id = str(getattr(rec, "id", "") or "").strip()
                if not rec_id:
                    continue
                prefix = _recording_export_prefix(rec)
                if prefix in covered:
                    continue
                label = (
                    getattr(rec, "recording_label", "")
                    or getattr(rec, "format", "")
                    or rec_id
                )
                issues.append({
                    "severity": "error",
                    "category": "data_availability",
                    "artifact": rec_id,
                    "session_key": session_key,
                    "recording_prefix": prefix,
                    "message": (
                        f"{context_label} cannot include recording {rec_id!r} "
                        f"({label}) from session {session_key!r} because no "
                        "metric columns were produced for its export prefix "
                        f"{prefix!r} after applying export selection, segment "
                        "review state, and signal filters. Adjust the export "
                        "selection/review state or refresh segment computation "
                        "before exporting."
                    ),
                })
    return issues


def normalise_export_gate(export_gate: dict[str, Any] | None) -> dict[str, Any]:
    """Return export-gate state in a stable, explicit shape."""
    gate = dict(export_gate or {})
    blocked = bool(gate.get("blocked"))
    blocking_errors = [
        str(item).strip()
        for item in (gate.get("blocking_errors", []) or [])
        if str(item).strip()
    ]
    if blocked and not blocking_errors:
        blocking_errors = ["The export was blocked by the export gate."]
    return {
        "blocked": blocked,
        "blocking_errors": blocking_errors,
    }


def _module_is_available(module_name: str) -> bool:
    """Return True when a dependency can be imported in the current env."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def preflight_export_formats(
    requested_formats: list[Any] | None,
) -> dict[str, Any]:
    """Resolve requested formats into writable formats plus explicit diagnostics."""
    ordered_formats: list[str] = []
    seen_formats: set[str] = set()
    for fmt in requested_formats or []:
        normalised = str(fmt).strip().lower()
        if not normalised or normalised in seen_formats:
            continue
        seen_formats.add(normalised)
        ordered_formats.append(normalised)

    issues: list[dict[str, Any]] = []
    writable_formats: list[str] = []

    def _add_issue(fmt: str, message: str) -> None:
        issues.append(
            {
                "severity": "warning",
                "category": "format_availability",
                "artifact": fmt,
                "message": message,
            }
        )

    for fmt in ordered_formats:
        if fmt == "xlsx" and not _module_is_available("openpyxl"):
            _add_issue(
                "xlsx",
                "XLSX export is unavailable on this system because openpyxl is not installed.",
            )
            continue
        if fmt == "sav" and not _module_is_available("pyreadstat"):
            _add_issue(
                "sav",
                "SPSS export is unavailable on this system because pyreadstat is not installed.",
            )
            continue
        if fmt == "parquet" and not (
            _module_is_available("pyarrow") or _module_is_available("fastparquet")
        ):
            _add_issue(
                "parquet",
                "Parquet export is unavailable on this system because neither pyarrow nor fastparquet is installed.",
            )
            continue
        writable_formats.append(fmt)

    blocked = bool(ordered_formats) and not bool(writable_formats)
    if blocked:
        for issue in issues:
            issue["severity"] = "error"

    warning_lines = [
        line for line in (format_export_issue(issue) for issue in issues) if line
    ]
    blocking_errors = [str(issue.get("message", "")).strip() for issue in issues if str(issue.get("message", "")).strip()] if blocked else []

    return {
        "requested_formats": ordered_formats,
        "write_formats": writable_formats,
        "issues": issues,
        "warnings": warning_lines,
        "export_gate": normalise_export_gate(
            {
                "blocked": blocked,
                "blocking_errors": blocking_errors,
            }
        ),
    }


def describe_export_save_mode(
    *,
    save_mode: str | None,
    issue_row_count: int | None = None,
    issue_only_report: bool = False,
) -> str | None:
    """Return a short user-facing label for the chosen export save mode."""
    if save_mode == "blocked":
        return "Blocked diagnostic artifacts"
    if issue_only_report or save_mode == "save_issue_report_only":
        return "Issue report only"
    if save_mode == "include_issue_rows":
        return "Data rows plus issue rows"
    if save_mode == "include_issue_row":
        return "Issue row where supported"
    if save_mode == "save_valid_rows_only":
        return "Valid data rows only"
    if save_mode == "save_data":
        return "Data export"
    if issue_row_count:
        return "Data rows plus issue rows"
    return None


def _requested_export_format_from_path(path: str | Path) -> str | None:
    """Infer one requested export format key from a written artifact path."""
    path_obj = Path(path)
    name = path_obj.name.lower()
    if name.endswith("__issues_only.csv"):
        return None
    if name.endswith("__export_issues_report.json"):
        return None
    if name.endswith("__failed_export_report.json"):
        return None
    suffix = path_obj.suffix.lower()
    if suffix == ".csv":
        return "long_csv" if path_obj.stem.lower().endswith("_long") else "csv"
    if suffix == ".tsv":
        return "tsv"
    if suffix == ".xlsx":
        return "xlsx"
    if suffix == ".sav":
        return "sav"
    if suffix == ".html":
        return "html"
    if suffix == ".md":
        return "markdown"
    if suffix == ".parquet":
        return "parquet"
    return None


def build_requested_format_outcomes(
    *,
    requested_formats: list[Any] | None,
    written_paths: list[str] | None = None,
    validation_issue_details: list[Any] | None = None,
    issue_only_report: bool = False,
    replacement_artifact_paths: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return per-format outcomes for requested export formats."""
    ordered_formats: list[str] = []
    seen_formats: set[str] = set()
    for fmt in requested_formats or []:
        normalised = str(fmt).strip().lower()
        if not normalised or normalised in seen_formats:
            continue
        seen_formats.add(normalised)
        ordered_formats.append(normalised)
    if not ordered_formats:
        return []

    written_by_format: dict[str, str] = {}
    for path_str in written_paths or []:
        fmt = _requested_export_format_from_path(path_str)
        if fmt in seen_formats and fmt not in written_by_format:
            written_by_format[fmt] = Path(path_str).name

    reasons_by_format: dict[str, str] = {}
    for issue in normalise_export_issue_list(validation_issue_details):
        artifact = str(issue.get("artifact", "")).strip().lower()
        message = str(issue.get("message", "")).strip()
        if artifact in seen_formats and message and artifact not in reasons_by_format:
            reasons_by_format[artifact] = message

    replacement_artifacts = [
        Path(path_str).name for path_str in (replacement_artifact_paths or [])
    ]
    can_resolve_missing_formats = written_paths is not None or issue_only_report

    outcomes: list[dict[str, Any]] = []
    for fmt in ordered_formats:
        if fmt in written_by_format:
            outcomes.append(
                {
                    "format": fmt,
                    "status": "written",
                    "artifact": written_by_format[fmt],
                }
            )
            continue
        if issue_only_report:
            entry: dict[str, Any] = {
                "format": fmt,
                "status": "replaced_by_issue_report",
                "reason": reasons_by_format.get(fmt)
                or "Requested format was replaced by issue-only export artifacts.",
            }
            if replacement_artifacts:
                entry["replacement_artifacts"] = list(replacement_artifacts)
            outcomes.append(entry)
            continue
        if fmt in reasons_by_format:
            outcomes.append(
                {
                    "format": fmt,
                    "status": "skipped",
                    "reason": reasons_by_format[fmt],
                }
            )
            continue
        if can_resolve_missing_formats:
            outcomes.append(
                {
                    "format": fmt,
                    "status": "requested_not_written",
                }
            )
    return outcomes


def describe_export_format_outcome(
    outcome: dict[str, Any] | None,
    *,
    predicted: bool = False,
) -> tuple[str, str] | None:
    """Return a display label/value pair for one requested format outcome."""
    if not isinstance(outcome, dict):
        return None
    fmt = str(outcome.get("format", "")).strip()
    if not fmt:
        return None
    label = f"Format: {fmt.upper().replace('_', ' ')}"
    status = str(outcome.get("status", "")).strip().lower()
    artifact = str(outcome.get("artifact", "")).strip()
    reason = str(outcome.get("reason", "")).strip()
    replacement_artifacts = [
        str(item).strip()
        for item in outcome.get("replacement_artifacts", []) or []
        if str(item).strip()
    ]
    if status == "written":
        if predicted:
            value = "Will be written"
        else:
            value = f"Written ({artifact})" if artifact else "Written"
    elif status == "skipped":
        prefix = "Will be skipped" if predicted else "Skipped"
        value = f"{prefix}: {reason}" if reason else prefix
    elif status == "replaced_by_issue_report":
        prefix = "Will be replaced by issue report" if predicted else "Replaced by issue report"
        if replacement_artifacts and not predicted:
            value = prefix + ": " + ", ".join(replacement_artifacts)
        else:
            value = prefix
    elif status == "requested_not_written":
        value = "May not be written" if predicted else "Requested but not written"
    else:
        value = status.replace("_", " ").title() if status else "Unknown"
        if reason:
            value = f"{value}: {reason}"
    return label, value


def summarise_export_format_outcomes(
    outcomes: list[Any] | None,
) -> str | None:
    """Return a compact summary like ``'2 written, 1 skipped'``."""
    counts: dict[str, int] = {}
    for outcome in outcomes or []:
        if not isinstance(outcome, dict):
            continue
        status = str(outcome.get("status", "")).strip().lower()
        if not status:
            continue
        counts[status] = counts.get(status, 0) + 1
    if not counts:
        return None

    labels = {
        "written": "written",
        "skipped": "skipped",
        "replaced_by_issue_report": "replaced",
        "requested_not_written": "not written",
    }
    ordered_statuses = [
        "written",
        "skipped",
        "replaced_by_issue_report",
        "requested_not_written",
    ]
    parts: list[str] = []
    for status in ordered_statuses:
        count = counts.get(status, 0)
        if count:
            parts.append(f"{count} {labels.get(status, status.replace('_', ' '))}")
    for status, count in counts.items():
        if status not in ordered_statuses and count:
            parts.append(f"{count} {status.replace('_', ' ')}")
    return ", ".join(parts) if parts else None


def predict_requested_format_outcomes(
    *,
    requested_formats: list[Any] | None,
    save_mode: str | None,
    validation_issue_details: list[Any] | None = None,
    issue_only_report: bool = False,
) -> list[dict[str, Any]]:
    """Return predicted per-format outcomes before files are written."""
    ordered_formats: list[str] = []
    seen_formats: set[str] = set()
    for fmt in requested_formats or []:
        normalised = str(fmt).strip().lower()
        if not normalised or normalised in seen_formats:
            continue
        seen_formats.add(normalised)
        ordered_formats.append(normalised)
    if not ordered_formats:
        return []

    reasons_by_format: dict[str, str] = {}
    for issue in normalise_export_issue_list(validation_issue_details):
        artifact = str(issue.get("artifact", "")).strip().lower()
        message = str(issue.get("message", "")).strip()
        if artifact in seen_formats and message and artifact not in reasons_by_format:
            reasons_by_format[artifact] = message

    mode = str(save_mode or "").strip().lower()
    if issue_only_report or mode == "save_issue_report_only":
        return [
            {
                "format": fmt,
                "status": "replaced_by_issue_report",
                "reason": reasons_by_format.get(fmt)
                or "Requested format will be replaced by issue-only export artifacts.",
            }
            for fmt in ordered_formats
        ]

    issue_row_supported = {"csv", "long_csv", "xlsx", "sav"}
    outcomes: list[dict[str, Any]] = []
    for fmt in ordered_formats:
        if fmt in reasons_by_format:
            outcomes.append(
                {
                    "format": fmt,
                    "status": "skipped",
                    "reason": reasons_by_format[fmt],
                }
            )
            continue
        if mode == "include_issue_row" and fmt not in issue_row_supported:
            outcomes.append(
                {
                    "format": fmt,
                    "status": "skipped",
                    "reason": (
                        f"{fmt.upper().replace('_', ' ')} output will be skipped because "
                        "issue rows are only supported in tabular formats."
                    ),
                }
            )
            continue
        outcomes.append(
            {
                "format": fmt,
                "status": "written",
            }
        )
    return outcomes


def enrich_validation_summary(
    validation_summary: dict[str, Any] | None,
    *,
    written_paths: list[str] | None = None,
    validation_issue_details: list[Any] | None = None,
    replacement_artifact_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Return validation summary with readable save-mode metadata."""
    summary = dict(validation_summary or {})
    requested_formats = [
        str(fmt).strip().lower()
        for fmt in summary.get("requested_formats", [])
        if str(fmt).strip()
    ]
    if requested_formats:
        summary["requested_formats"] = requested_formats
    effective_save_mode = str(
        summary.get("effective_save_mode")
        or summary.get("issue_mode")
        or summary.get("save_mode")
        or ""
    ).strip()
    issue_row_count_raw = (
        summary.get("issue_rows_included")
        if summary.get("issue_rows_included") is not None
        else summary.get("issue_row_count")
    )
    try:
        issue_row_count = int(issue_row_count_raw) if issue_row_count_raw is not None else None
    except (TypeError, ValueError):
        issue_row_count = None
    issue_only_report = bool(summary.get("issue_only_report", False))
    skipped_sessions_raw = summary.get("skipped_sessions")
    try:
        skipped_sessions = int(skipped_sessions_raw) if skipped_sessions_raw is not None else None
    except (TypeError, ValueError):
        skipped_sessions = None
    if (
        effective_save_mode == "save_valid_rows_only"
        and not issue_only_report
        and not issue_row_count
        and skipped_sessions == 0
    ):
        effective_save_mode = "save_data"
    save_mode_label = describe_export_save_mode(
        save_mode=effective_save_mode or None,
        issue_row_count=issue_row_count,
        issue_only_report=issue_only_report,
    )
    if effective_save_mode and "effective_save_mode" not in summary:
        summary["effective_save_mode"] = effective_save_mode
    if save_mode_label:
        summary["save_mode_label"] = save_mode_label
    if effective_save_mode == "blocked":
        summary["save_outcome"] = "blocked_diagnostic_artifacts"
    elif issue_only_report:
        summary["save_outcome"] = "issue_report_only"
    elif issue_row_count:
        summary["save_outcome"] = "issue_rows_included"
    elif effective_save_mode:
        summary["save_outcome"] = "data_export"
    if requested_formats:
        explicit_format_outcomes: list[dict[str, Any]] = []
        for outcome in summary.get("format_outcomes", []) or []:
            if not isinstance(outcome, dict):
                continue
            fmt = str(outcome.get("format", "")).strip().lower()
            status = str(outcome.get("status", "")).strip().lower()
            if not fmt or not status:
                continue
            entry = dict(outcome)
            entry["format"] = fmt
            entry["status"] = status
            explicit_format_outcomes.append(entry)
        inferred_format_outcomes = build_requested_format_outcomes(
            requested_formats=requested_formats,
            written_paths=written_paths,
            validation_issue_details=validation_issue_details,
            issue_only_report=issue_only_report,
            replacement_artifact_paths=replacement_artifact_paths,
        )
        if explicit_format_outcomes:
            explicit_by_format = {
                str(outcome.get("format", "")).strip().lower(): outcome
                for outcome in explicit_format_outcomes
            }
            inferred_by_format = {
                str(outcome.get("format", "")).strip().lower(): outcome
                for outcome in inferred_format_outcomes
            }
            merged_outcomes: list[dict[str, Any]] = []
            for fmt in requested_formats:
                if fmt in explicit_by_format:
                    entry = dict(inferred_by_format.get(fmt, {}))
                    entry.update(explicit_by_format[fmt])
                    merged_outcomes.append(entry)
                elif fmt in inferred_by_format:
                    merged_outcomes.append(inferred_by_format[fmt])
            for outcome in explicit_format_outcomes:
                fmt = str(outcome.get("format", "")).strip().lower()
                if fmt not in requested_formats:
                    merged_outcomes.append(outcome)
            summary["format_outcomes"] = merged_outcomes
        elif inferred_format_outcomes:
            summary["format_outcomes"] = inferred_format_outcomes
    return summary


_SESSION_IDENTITY_FIELDS = (
    "participant_id",
    "measurement_date",
    "measurement_id",
    "session_key",
    "age_yrs",
    "height_cm",
    "weight_kg",
    "sex",
    "reference",
    "source_filename",
    "source_relpath",
)


def _session_identity_columns(
    identity: dict[str, Any], selected: set[str] | None
) -> dict[str, Any]:
    return {
        key: identity.get("measurement_start" if key == "measurement_date" else key, "")
        for key in _SESSION_IDENTITY_FIELDS
        if selected is None or key in selected
    }


_WIDE_STRUCTURAL_EXACT_KEYS = {
    *_SESSION_IDENTITY_FIELDS,
    "analysis_mode",
    "analysis_fingerprint",
    "row_group_unique",
    "row_key_unique",
    "status",
    "error_message",
}
_WIDE_STRUCTURAL_PREFIXES = (
    "signal_source_",
    "segment_start_sec_",
    "segment_stop_sec_",
    "segment_duration_sec_",
    "segment_axis_mode_",
    "export_issue_",
)
_WIDE_STRUCTURAL_SUFFIXES = (
    "_review_status",
    "_detection_profile",
    "_detection_profile_origin",
    "_detection_method",
    "_detection_window",
    "_detection_window_unit",
    "_detection_threshold",
    "_detection_filter",
    "_interpolation",
    "_max_gap_sec",
    "_max_gap_beats",
)
_LONG_STRUCTURAL_EXACT_KEYS = {
    *_SESSION_IDENTITY_FIELDS,
    "session",
    "segment",
    "segment_id",
    "row_group_unique",
    "row_key_unique",
    "segment_name",
    "start_sec",
    "stop_sec",
    "duration_sec",
    "status",
    "analysis_mode",
    "analysis_fingerprint",
    "interpretation_notes",
    "n_total",
    "n_valid",
    "n_excluded",
    "n_missing_anchor",
    "n_user_excluded",
    "n_rows_missing_any",
    "n_rows_complete_case",
    "pct_valid",
    "pct_excluded",
    "pct_missing_anchor",
}
_LONG_STRUCTURAL_PREFIXES = ("export_issue_",)
_LONG_TIMING_SUFFIXES = ("_segment_delay_sec", "_effective_start_sec", "_effective_stop_sec")


def _resolve_signal_export_parameter_set(
    signal_id: str,
    signal_export_parameters: dict[str, set[str]] | None,
) -> set[str] | None:
    """Return explicit per-signal metric settings or fail deterministically."""
    if signal_export_parameters is None:
        return None
    sig_id = str(signal_id)
    signal_stats = signal_export_parameters.get(sig_id)
    if signal_stats is None:
        known = ", ".join(sorted(map(str, signal_export_parameters))) or "none"
        raise ValueError(
            "Per-signal export parameters were provided, but no metric "
            f"selection exists for signal {sig_id!r}. Add explicit metric "
            "settings for this signal or clear per-signal export settings. "
            f"Configured signals: {known}."
        )
    return set(signal_stats or set())


def wide_row_has_export_metrics(row: dict[str, Any] | None) -> bool:
    """Return True when a wide-format export row contains substantive data."""
    if not isinstance(row, dict) or not row:
        return False
    for key, value in row.items():
        key_text = str(key)
        if key in _WIDE_STRUCTURAL_EXACT_KEYS:
            continue
        if "_review_status" in key_text:
            continue
        if key_text.removeprefix("raw_").startswith(_WIDE_STRUCTURAL_PREFIXES):
            continue
        if any(key_text.endswith(suffix) for suffix in _WIDE_STRUCTURAL_SUFFIXES):
            continue
        if value is None:
            continue
        if _is_nonfinite_numeric_scalar(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return True
    return False


def long_rows_have_export_metrics(rows: list[dict[str, Any]] | None) -> bool:
    """Return True when at least one long-format row contains substantive data."""
    for row in rows or []:
        if not isinstance(row, dict) or not row:
            continue
        for key, value in row.items():
            key_text = str(key)
            if key_text.removeprefix("raw_") in _LONG_STRUCTURAL_EXACT_KEYS:
                continue
            if key_text.endswith(_LONG_TIMING_SUFFIXES) or key_text in LONG_QC_COLS:
                continue
            if "_review_status" in key_text:
                continue
            if any(key_text.startswith(prefix) for prefix in _LONG_STRUCTURAL_PREFIXES):
                continue
            if value is None:
                continue
            if _is_nonfinite_numeric_scalar(value):
                continue
            if isinstance(value, str) and not value.strip():
                continue
            return True
    return False


def _serialise_segment_definition_value(segment_defs: Any) -> Any:
    """Convert segment definitions to a JSON-safe structure."""
    if isinstance(segment_defs, dict):
        return {
            str(session_key): _serialise_segment_definition_value(defs)
            for session_key, defs in segment_defs.items()
        }
    if isinstance(segment_defs, (list, tuple)):
        return [
            {
                "name": getattr(seg, "name", str(seg)),
                "start_sec": getattr(seg, "start_sec", None),
                "stop_sec": getattr(seg, "stop_sec", None),
                "duration_sec": getattr(seg, "duration_sec", None),
                "source": getattr(seg, "source", None),
            }
            for seg in segment_defs
        ]
    return segment_defs


def _restore_spss_column_names(
    df: pd.DataFrame,
    meta: Any,
) -> pd.DataFrame:
    """Rename SPSS short column names back to their full labels when possible."""
    labels = getattr(meta, "column_names_to_labels", None) or {}
    if not isinstance(labels, dict):
        return df
    rename_map = {
        short: full_name
        for short, full_name in labels.items()
        if isinstance(full_name, str) and full_name
    }
    if rename_map:
        df = df.rename(columns=rename_map)
    return df
from nova_research.segment_reports.methods_emitter import (
    generate_methods_paragraph,
    generate_references_list,
)
from nova_research.segment_reports.provenance import (
    ProvenanceRecord,
    build_provenance_record,
    format_verification_warnings,
    format_provenance_json,
    format_provenance_text,
    verify_methods_against_provenance,
)
from nova_research.study_mode import (
    PARTICIPANT_COLUMNS,
    CONTEXT_COLUMNS,
    PASSTHROUGH_COLUMNS,
    order_study_columns,
    compute_analysis_fingerprint,
    strip_lineage_columns,
)

from nova_services.signal_model import SignalSeries
from nova_services.segments import (
    HeterogeneousSegmentResult,
    SegmentConfig,
    SegmentDef,
    compute_heterogeneous_segment_results,
)

logger = logging.getLogger(__name__)

from nova_services.diagnostic_recorder import diag

# Stat columns emitted per signal per segment
_STAT_KEYS = (
    "mean", "sd", "cv", "arv", "median", "min", "max",
    "n_valid", "n_total", "n_missing", "n_interpolated", "n_qc_excluded",
    "n_user_excluded",
    "pct_valid", "pct_missing", "pct_interpolated",
)
_ARV_DETAILS = ("arv_n_pairs", "arv_method", "arv_note")


def _selected_signal_metrics(
    stats: dict[str, Any],
    selected: set[str] | None,
    *,
    long: bool = False,
) -> list[str]:
    """Keep the preview, review warnings and metric emitters in agreement."""
    keys = [key for key in _STAT_KEYS if selected is None or key in selected]
    if "arv" in keys:
        keys.extend(key for key in _ARV_DETAILS if key in stats)
    for key, value in stats.items():
        if key in _STAT_KEYS or key in _ARV_DETAILS:
            continue
        if key in ("bootstrap_ci", "stationarity", "provenance"):
            continue
        if long and isinstance(value, (dict, list)):
            continue
        if selected is None or "extra_stats" in selected or key in selected:
            keys.append(key)
    return keys


# ------------------------------------------------------------------
# Wide-format row builder
# ------------------------------------------------------------------


def build_wide_format_row(
    segment_results: list[HeterogeneousSegmentResult],
    session_identity: dict[str, Any],
    signals: dict[str, SignalSeries],
    export_parameters: set[str] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    detection_profile_info: dict[str, dict[str, Any]] | None = None,
    segment_notes_map: dict[str, str] | None = None,
    segment_source_config: Any | None = None,
) -> dict[str, Any]:
    """Build a single wide-format row for export.

    The row contains one value per participant per measurement with
    columns organised as:

    - Session identity: ``participant_id``, ``measurement_date``,
      ``analysis_mode``, ``analysis_fingerprint``.
    - Per segment: ``{seg_name}_start``, ``{seg_name}_stop``,
      ``{seg_name}_duration``, ``{seg_name}_axis_mode``.
    - Per signal per segment: ``{seg_name}_{alias}_{stat}`` for each
      statistic in :data:`_STAT_KEYS`.
    - Signal lineage: ``signal_source_{alias}`` mapping alias to
      original column name.

    Parameters
    ----------
    segment_results : list[HeterogeneousSegmentResult]
        Computed segment results.
    session_identity : dict[str, Any]
        Session identity from :func:`extract_session_identity`.
    signals : dict[str, SignalSeries]
        All signals in the session (used for lineage mapping).
    export_parameters : set[str] | None
        If provided, only parameter keys present in this set are
        included in the output row.  ``None`` means include everything.
    signal_review : dict[str, str] | None
        Per-signal review status mapping ``{signal_name: status}``
        where *status* is ``"approved"``, ``"rejected"``, or
        ``"pending"``.  When provided and the ``"review_status"``
        export parameter is enabled, a ``{alias}_review_status``
        column is emitted for each signal.
    segment_signal_review : dict | None
        Optional segment-scoped review overrides for this recording.  Explicit
        segment/signal ``"rejected"`` and ``"not_applicable"`` entries remove
        that signal from that segment's metric columns while preserving the
        parent signal-level review fallback for all other segments.
    signal_export_parameters : dict[str, set[str]] | None
        Per-signal stat parameter selection.  Keys are signal names
        (matching keys in *signals*), values are sets of stat keys
        to include for that signal.  ``None`` means include all stat
        keys for every signal (governed by *export_parameters*).

    Returns
    -------
    dict[str, Any]
        Column-name -> value mapping for one export row.
    """
    # Defensive: normalise None to empty containers
    if segment_results is None:
        segment_results = []
    if session_identity is None:
        session_identity = {}
    if signals is None:
        signals = {}
    if signals:
        # ``signals`` is the export inclusion scope, not merely a lineage map.
        # Segment results may have been computed before a later signal-review
        # or selection narrowing step, so trim stale/unapproved signal stats
        # before building metric columns.
        segment_results = _filter_segment_results(segment_results, set(signals))
    if segment_signal_review or signal_review:
        segment_results = _filter_segment_results_by_segment_review(
            segment_results,
            segment_signal_review,
            signal_review=signal_review,
        )
    for index, result in enumerate(segment_results):
        if not isinstance(result, HeterogeneousSegmentResult):
            raise ValueError(
                "Wide export received an unsupported segment result at index "
                f"{index}: {type(result).__name__}. Recompute segment results "
                "before exporting."
            )
        _validated_heterogeneous_result_parts(
            result,
            context=f"Wide export result[{index}]",
        )

    def _want(key: str) -> bool:
        """Return True if *key* should be included in the export."""
        return export_parameters is None or key in export_parameters

    row = _session_identity_columns(session_identity, export_parameters)

    # Pre-compute unique alias columns to prevent silent overwrites
    alias_col_map = _build_unique_alias_map(signals, segment_results)

    # Pre-compute segment column labels using the spec-compliant label
    # system (duration tokens, sibling numbering, bin_XofY notation).
    from nova_research.segment_reports.csv_emitter import build_segment_labels
    seg_defs_for_labels = [sr.segment_def for sr in segment_results]
    seg_name_map = build_segment_labels(seg_defs_for_labels)

    # Analysis fingerprint
    analysis_mode = "inferential"
    if segment_results:
        analysis_mode = segment_results[0].metadata.get("analysis_mode", "inferential")
    if _want("analysis_mode"):
        row["analysis_mode"] = analysis_mode
    if _want("analysis_fingerprint"):
        row["analysis_fingerprint"] = _compute_fingerprint(segment_results)

    # Per-segment and per-signal-per-segment columns
    for seg_result in segment_results:
        seg_name = seg_name_map.get(
            seg_result.segment_def.id,
            _sanitise_column_name(seg_result.segment_def.name),
        )

        if _want("segment_start_sec"):
            row[f"segment_start_sec_{seg_name}"] = seg_result.segment_def.start_sec
        if _want("segment_stop_sec"):
            row[f"segment_stop_sec_{seg_name}"] = seg_result.segment_def.stop_sec
        if _want("segment_duration_sec"):
            row[f"segment_duration_sec_{seg_name}"] = seg_result.segment_def.duration_sec
        if _want("segment_axis_mode"):
            row[f"segment_axis_mode_{seg_name}"] = seg_result.axis_mode
        if _want("segment_notes") and segment_notes_map:
            seg_id = getattr(seg_result.segment_def, "id", "")
            notes_val = segment_notes_map.get(seg_id, "")
            if notes_val:
                row[f"segment_notes_{seg_name}"] = notes_val

        if _want("segment_review_status"):
            for sig_id in signals:
                alias_col = alias_col_map.get(
                    sig_id, _sanitise_column_name(sig_id),
                )
                row[f"{alias_col}_review_status_{seg_name}"] = (
                    effective_segment_signal_status(
                        segment_signal_review,
                        str(getattr(seg_result.segment_def, "id", "") or ""),
                        sig_id,
                        signal_review=signal_review,
                    )
                )

        for sig_id, stats in seg_result.signal_stats.items():
            alias_col = alias_col_map.get(
                sig_id, _sanitise_column_name(sig_id),
            )
            selected = _resolve_signal_export_parameter_set(sig_id, signal_export_parameters)
            if selected is None:
                selected = export_parameters
            for stat_key in _selected_signal_metrics(stats, selected):
                col_name = f"{alias_col}_{stat_key}_{seg_name}"
                value = stats.get(stat_key, "")
                row[col_name] = json.dumps(value) if isinstance(value, (dict, list)) else value

    # Per-signal review status columns
    if _want("review_status") and signal_review is not None:
        for sig_id in signals:
            alias_col = alias_col_map.get(
                sig_id, _sanitise_column_name(sig_id),
            )
            status = signal_review.get(sig_id, "pending")
            row[f"{alias_col}_review_status"] = "yes" if status == "approved" else "no"

    # Detection profile provenance columns (assignment + effective settings)
    if _want("detection_profile") and detection_profile_info is not None:
        _SETTINGS_TO_COL = {
            "profile_name": "detection_profile",
            "assignment_origin": "detection_profile_origin",
            "method": "detection_method",
            "window": "detection_window",
            "window_unit": "detection_window_unit",
            "threshold": "detection_threshold",
            "filter": "detection_filter",
            "interpolation": "interpolation",
            "max_gap_sec": "max_gap_sec",
            "max_gap_beats": "max_gap_beats",
        }
        for sig_id in signals:
            alias_col = alias_col_map.get(
                sig_id, _sanitise_column_name(sig_id),
            )
            info = detection_profile_info.get(sig_id, {})
            for settings_key, col_suffix in _SETTINGS_TO_COL.items():
                row[f"{alias_col}_{col_suffix}"] = info.get(settings_key, "")

    # Signal lineage columns
    if _want("signal_lineage"):
        for sig_id, signal in signals.items():
            alias_col = alias_col_map.get(
                sig_id, _sanitise_column_name(sig_id),
            )
            row[f"signal_source_{alias_col}"] = signal.name

    # Segment source provenance columns
    if segment_source_config is not None and _want("segment_source_provenance"):
        row["segment_source_type"] = segment_source_config.source_type
        row["segment_reference_source"] = segment_source_config.reference_source_tag
        delays = segment_source_config.source_delays
        if delays:
            for sig_id, signal in signals.items():
                alias_col = alias_col_map.get(
                    sig_id, _sanitise_column_name(sig_id),
                )
                row[f"{alias_col}_segment_delay_sec"] = delays.get(signal.source, 0.0)

    # Deterministic row key for deduplication in batch exports
    if any(
        str(session_identity.get(field, "") or "").strip()
        for field in (
            "recording_id", "measurement_id",
            "session_key", "source_relpath", "source_sha256", "source_hash",
        )
    ) or session_identity.get("source_hashes"):
        row["row_key_unique"] = _export_recording_identity_key(session_identity)
        row["row_group_unique"] = row["row_key_unique"]

    return row


# ------------------------------------------------------------------
# Raw features support
# ------------------------------------------------------------------


_IDENTITY_COLUMNS = {
    "participant_id", "measurement_date", "measurement_id",
    "session_key", "source_filename", "source_relpath",
    "age_yrs", "height_cm", "weight_kg", "sex", "reference",
    "analysis_mode", "analysis_fingerprint",
    "session", "session_index", "segment", "segment_id",
    "row_key_unique", "row_group_unique", "__demographic_keys__",
}

ROW_IDENTITY_SCHEMA = "nova-row-v2"


def _export_rows_identity_schema(rows: Iterable[dict[str, Any]]) -> str:
    """Classify row keys without guessing a migration mapping."""
    schemas: set[str] = set()
    for row in rows:
        raw = row.get("row_key_unique") if isinstance(row, dict) else None
        if raw is None or _is_nonfinite_numeric_scalar(raw):
            continue
        key = str(raw).strip()
        if not key:
            continue
        schemas.add(
            ROW_IDENTITY_SCHEMA
            if key.startswith(f"{ROW_IDENTITY_SCHEMA}|")
            else "legacy"
        )
    if len(schemas) > 1:
        return "mixed"
    return next(iter(schemas), "none")


def _validate_append_identity_compatibility(
    existing_rows: Iterable[dict[str, Any]],
    incoming_rows: Iterable[dict[str, Any]],
    *,
    filepath: str | Path,
) -> None:
    """Block append/replacement across incompatible identity generations."""
    existing_rows, incoming_rows = list(existing_rows), list(incoming_rows)
    existing = _export_rows_identity_schema(existing_rows)
    incoming = _export_rows_identity_schema(incoming_rows)
    if "mixed" in {existing, incoming}:
        raise ValueError(
            f"Cannot update export '{filepath}': it contains mixed legacy and "
            f"{ROW_IDENTITY_SCHEMA} row identities. Export to a new target "
            "and reconcile the old file explicitly."
        )
    if existing not in {"none", incoming} and incoming != "none":
        raise ValueError(
            f"Cannot update export '{filepath}': existing rows use {existing} "
            f"identities while incoming rows use {incoming}. Schema 3.0.0 "
            "does not append across this incompatible identity migration; "
            "export to a new target so duplicate measurements cannot be "
            "created silently."
        )
    if existing == incoming == ROW_IDENTITY_SCHEMA:
        def recording_scopes(rows: list[dict[str, Any]]) -> tuple[set[str], set[str]]:
            scoped, unscoped = set(), set()
            prefix = ROW_IDENTITY_SCHEMA + "|"
            for row in rows:
                key = str(row.get("row_key_unique") or "")
                if not key.startswith(prefix):
                    continue
                try:
                    payload, _ = json.JSONDecoder().raw_decode(key[len(prefix):])
                except ValueError:
                    continue
                if isinstance(payload, dict) and payload.get("recording_id"):
                    group = scoped if payload.get("study_id") else unscoped
                    group.add(payload["recording_id"])
            return scoped, unscoped

        old_scoped, old_unscoped = recording_scopes(existing_rows)
        new_scoped, new_unscoped = recording_scopes(incoming_rows)
        if (old_unscoped & new_scoped) or (old_scoped & new_unscoped):
            raise ValueError(
                f"Cannot update export '{filepath}': the same recording ID "
                "occurs with and without a study ID. Export to a new target "
                "and reconcile the earlier recording explicitly."
            )


def _export_recording_identity_key(
    session_identity: dict[str, Any],
) -> str:
    """Return a versioned collision-resistant recording identity."""
    participant_id = str(
        session_identity.get("participant_id")
        or session_identity.get("participant")
        or ""
    ).strip()
    recording_id = str(session_identity.get("recording_id") or "").strip()
    measurement_id = str(session_identity.get("measurement_id") or "").strip()
    session_key = str(session_identity.get("session_key") or "").strip()
    source_relpath = str(session_identity.get("source_relpath") or "").strip()
    source_fingerprint = str(
        session_identity.get("source_sha256")
        or session_identity.get("source_hash")
        or ""
    ).strip()
    source_hashes = session_identity.get("source_hashes")
    if not source_fingerprint and isinstance(source_hashes, dict) and source_hashes:
        canonical_hashes = json.dumps(
            source_hashes,
            sort_keys=True,
            default=str,
        )
        source_fingerprint = hashlib.sha256(
            canonical_hashes.encode("utf-8"),
        ).hexdigest()
    if not any((recording_id, measurement_id, session_key, source_fingerprint, source_relpath)):
        raise ValueError(
            "Export row identity requires recording_id, measurement_id, "
            "session_key, source_relpath, or a source hash."
        )
    # Use the strongest immutable identifier available.  Mutable descriptive
    # metadata (participant assignment, timestamp, source path) remains row
    # content, so correcting it replaces the existing row instead of creating
    # a second identity.  The weaker fallbacks are namespaced by participant
    # only when a globally stable recording id is unavailable.
    if recording_id:
        payload = {
            "version": 2,
            "identity_basis": "recording_id",
            "recording_id": recording_id,
        }
        study_id = session_identity.get("study_id")
        if isinstance(study_id, str) and study_id:
            payload.update(identity_basis="study_recording_id", study_id=study_id)
    elif measurement_id:
        payload = {
            "version": 2,
            "identity_basis": (
                "participant_measurement_id"
                if participant_id
                else "measurement_id"
            ),
            "participant_id": participant_id,
            "measurement_id": measurement_id,
        }
    elif session_key:
        payload = {
            "version": 2,
            "identity_basis": (
                "participant_session_key"
                if participant_id
                else "session_key"
            ),
            "participant_id": participant_id,
            "session_key": session_key,
        }
    elif source_fingerprint:
        payload = {
            "version": 2,
            "identity_basis": "source_fingerprint",
            "source_fingerprint": source_fingerprint,
        }
    else:
        payload = {
            "version": 2,
            "identity_basis": "participant_source_relpath",
            "participant_id": participant_id,
            "source_relpath": source_relpath,
        }
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(
        canonical_payload.encode("utf-8"),
    ).hexdigest()[:32]
    # Keep the canonical identity human-auditable while the digest makes any
    # delimiter/escaping edge case collision-resistant.
    return f"{ROW_IDENTITY_SCHEMA}|{canonical_payload}|sha256:{digest}"


def verify_export_signal_provenance(
    signals: dict[str, SignalSeries],
) -> None:
    """Verify and record the segment-to-export signal handoff."""
    for signal_id, signal in signals.items():
        # This public helper is also exercised by lightweight callers that
        # intentionally use duck-typed test/dry-run objects.  Only canonical
        # SignalSeries instances can carry a meaningful runtime hash chain;
        # attempting to serialise dynamic proxies can recurse without bound.
        if not isinstance(signal, SignalSeries):
            continue
        arrays = segment_signal_payload(signal)
        scope = provenance_scope(signal)
        latest_stage = diag.provenance.latest_output_stage(
            signal_id,
            scope=scope,
        )
        if latest_stage == "segments":
            diag.provenance.verify_input(
                "export",
                "segments",
                signal_id,
                arrays,
                scope=scope,
                raise_on_mismatch=scope is not None,
            )
        elif scope is not None:
            raise RuntimeError(
                f"Scoped export signal '{scope}::{signal_id}' has no "
                "verified segment-stage hand-off. Recompute or restore "
                "validated segment results before export."
            )
        diag.provenance.record_output(
            "export",
            signal_id,
            arrays,
            scope=scope,
        )


def record_export_logical_rows(
    rows: list[dict[str, Any]],
    *,
    float_precision: int | None = None,
    scope: str = "tabular",
) -> str:
    """Record the canonical logical-row hash at the export boundary."""
    data_hash = compute_export_rows_data_hash(
        rows,
        float_precision=float_precision,
    )
    diag.event(
        "export.logical_rows",
        {
            "scope": scope,
            "row_count": len(rows),
            "data_hash": data_hash,
            "hash_scope": "canonical_export_rows",
        },
        level="debug",
    )
    return data_hash


def _can_reuse_cleaned_for_raw(signals: dict[str, SignalSeries]) -> bool:
    """Legacy equality predicate retained for callers and diagnostics.

    Raw export deliberately does not use this predicate: equal value arrays
    can still have different statistics when exclusion masks are present.
    """
    for signal in signals.values():
        if signal.y_cleaned is None or signal.y_cleaned is signal.y_original:
            continue
        if not np.array_equal(
            np.asarray(signal.y_cleaned),
            np.asarray(signal.y_original),
            equal_nan=True,
        ):
            return False
    return True


def _merge_clean_and_raw_rows(
    cleaned_row: dict[str, Any],
    raw_row: dict[str, Any],
) -> dict[str, Any]:
    """Merge cleaned and raw wide-format rows.

    Identity/metadata columns are kept once.  All other raw columns are
    prefixed with ``raw_`` and appended after the cleaned columns.
    Duplicate column names are disambiguated with numeric suffixes.
    """
    merged: dict[str, Any] = dict(cleaned_row)

    for col, value in raw_row.items():
        if col in _IDENTITY_COLUMNS:
            # Keep identity columns from cleaned row; don't duplicate
            if col not in merged:
                merged[col] = value
            continue
        target = f"raw_{col}"
        if target in merged:
            suffix = 2
            while f"{target}_{suffix}" in merged:
                suffix += 1
            target = f"{target}_{suffix}"
        merged[target] = value

    return merged


def merge_clean_and_raw_export_rows(
    cleaned_rows: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge paired cleaned/raw export rows using deterministic row keys.

    This is used by study-wide exports where cleaned and raw rows are built
    through the same row-orientation engine.  A missing or duplicate
    ``row_key_unique`` is treated as an export-stopping data-integrity error
    rather than falling back to positional matching.
    """
    if len(cleaned_rows) != len(raw_rows):
        raise ValueError(
            "Raw-feature export produced a different number of rows than the "
            f"cleaned export ({len(raw_rows)} raw vs {len(cleaned_rows)} "
            "cleaned). Export was blocked because raw columns cannot be "
            "matched deterministically."
        )

    def _row_key(row: dict[str, Any], *, label: str, index: int) -> str:
        if not isinstance(row, dict):
            raise ValueError(
                f"{label} row {index} has type {type(row).__name__}, "
                "expected dict."
            )
        key = str(row.get("row_key_unique", "") or "").strip()
        if not key:
            raise ValueError(
                f"{label} row {index} is missing row_key_unique. Export was "
                "blocked because cleaned/raw rows cannot be matched "
                "deterministically."
            )
        return key

    raw_by_key: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(raw_rows):
        key = _row_key(row, label="Raw", index=index)
        if key in raw_by_key:
            raise ValueError(
                "Raw-feature export produced duplicate raw row_key_unique "
                f"{key!r}. Export was blocked because raw rows are ambiguous."
            )
        raw_by_key[key] = row

    merged: list[dict[str, Any]] = []
    seen_clean_keys: set[str] = set()
    for index, cleaned in enumerate(cleaned_rows):
        key = _row_key(cleaned, label="Cleaned", index=index)
        if key in seen_clean_keys:
            raise ValueError(
                "Raw-feature export encountered duplicate cleaned "
                f"row_key_unique {key!r}. Export was blocked because rows are "
                "ambiguous."
            )
        seen_clean_keys.add(key)
        raw = raw_by_key.get(key)
        if raw is None:
            raise ValueError(
                "Raw-feature export could not find a raw row for cleaned "
                f"row_key_unique {key!r}. Export was blocked before writing "
                "an incomplete raw-feature table."
            )
        merged.append(_merge_clean_and_raw_rows(cleaned, raw))

    extra_raw_keys = sorted(set(raw_by_key) - seen_clean_keys)
    if extra_raw_keys:
        preview = ", ".join(extra_raw_keys[:5])
        if len(extra_raw_keys) > 5:
            preview += f", +{len(extra_raw_keys) - 5} more"
        raise ValueError(
            "Raw-feature export produced raw rows that were not present in "
            f"the cleaned export: {preview}. Export was blocked because raw "
            "columns cannot be matched deterministically."
        )

    return merged


def build_raw_counterfactual_signals(
    signals: dict[str, SignalSeries],
) -> dict[str, SignalSeries]:
    """Return immutable-source signals with every exclusion mask removed."""
    raw_signals: dict[str, SignalSeries] = {}
    for signal_id, signal in signals.items():
        raw_copy = signal.copy()
        raw_copy.y_cleaned = np.asarray(signal.y_original, dtype=float).copy()
        raw_copy.outlier_flags = None
        raw_copy.detection_outlier_flags = None
        raw_copy.interpolation_eligible_mask = None
        raw_copy.structural_missing_mask = None
        raw_signals[str(signal_id)] = raw_copy
    return raw_signals


def compute_raw_counterfactual_segment_results(
    signals: dict[str, SignalSeries],
    segment_defs: list[SegmentDef],
    config: SegmentConfig,
    *,
    source_delays: dict[str, float] | None = None,
) -> tuple[dict[str, SignalSeries], list[HeterogeneousSegmentResult]]:
    """Compute truly raw statistics with no transformed/QC/user exclusions."""
    if config is None:
        raise ValueError(
            "Raw counterfactual computation requires an explicit SegmentConfig."
        )
    raw_signals = build_raw_counterfactual_signals(signals)
    results = compute_heterogeneous_segment_results(
        raw_signals,
        segment_defs,
        config,
        qc_flags=None,
        qc_check_masks=None,
        source_delays=source_delays,
        user_exclusion_regions=None,
        track_provenance=False,
    )
    return raw_signals, results


def build_wide_format_row_with_raw(
    segment_results: list[HeterogeneousSegmentResult],
    session_identity: dict[str, Any],
    signals: dict[str, SignalSeries],
    segment_defs: list[SegmentDef],
    config: SegmentConfig,
    export_parameters: set[str] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    detection_profile_info: dict[str, dict[str, Any]] | None = None,
    segment_notes_map: dict[str, str] | None = None,
    segment_source_config: Any | None = None,
    user_exclusion_regions: list[Any] | dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Build a wide-format export row with both cleaned and raw features.

    Computes segment statistics on the cleaned data (standard behaviour),
    then re-computes on the original (uncleaned) data and merges the raw
    columns with a ``raw_`` prefix.

    The raw pass is always recomputed because exclusion masks can change
    statistics even when cleaned and original value arrays are identical.

    Parameters
    ----------
    segment_results : list[HeterogeneousSegmentResult]
        Pre-computed segment results (cleaned data).
    session_identity : dict[str, Any]
        Session identity metadata.
    signals : dict[str, SignalSeries]
        All signals (with y_cleaned set after detection).
    segment_defs : list
        Segment definitions (needed to recompute on raw data).
    config : SegmentConfig
        Explicit segment analysis config. Silent fallback to defaults is
        not allowed for scientific export runs.
    export_parameters, signal_review, signal_export_parameters
        Passed through to :func:`build_wide_format_row`.
    segment_notes_map : dict[str, str] | None
        Per-segment notes forwarded to :func:`build_wide_format_row`.

    Returns
    -------
    dict[str, Any]
        Merged wide-format row with both cleaned and ``raw_`` columns.
    """
    if config is None:
        raise ValueError(
            "build_wide_format_row_with_raw requires an explicit "
            "SegmentConfig. Silent fallback to defaults is not allowed."
        )

    # Build cleaned row (from pre-computed results)
    cleaned_row = build_wide_format_row(
        segment_results, session_identity, signals,
        export_parameters=export_parameters,
        signal_review=signal_review,
        segment_signal_review=segment_signal_review,
        signal_export_parameters=signal_export_parameters,
        detection_profile_info=detection_profile_info,
        segment_notes_map=segment_notes_map,
        segment_source_config=segment_source_config,
    )

    # Always recompute from immutable source values.  Equal value arrays do
    # not imply equal results because cleaned calculations may also carry QC
    # or user-exclusion masks.
    _src_delays = (
        dict(segment_source_config.source_delays)
        if segment_source_config is not None
        and getattr(segment_source_config, "source_delays", None)
        else None
    )
    raw_signals, raw_results = compute_raw_counterfactual_segment_results(
        signals,
        segment_defs,
        config,
        source_delays=_src_delays,
    )
    raw_row = build_wide_format_row(
        raw_results, session_identity, raw_signals,
        export_parameters=export_parameters,
        signal_review=signal_review,
        segment_signal_review=segment_signal_review,
        signal_export_parameters=signal_export_parameters,
        segment_source_config=segment_source_config,
    )

    return _merge_clean_and_raw_rows(cleaned_row, raw_row)


# ------------------------------------------------------------------
# Export functions
# ------------------------------------------------------------------


@contextlib.contextmanager
def _file_lock(filepath: Path):
    """Acquire an exclusive lock on a sidecar .lock file.

    Uses msvcrt on Windows with fcntl fallback on Unix.
    Lock files are intentionally NOT deleted after use to prevent a
    race where another thread acquires a lock on a file that is then
    deleted by the first thread.
    """
    lock_path = filepath.parent / f".{filepath.name}.lock"
    lock_fh = open(lock_path, "a+b")
    try:
        # Write a byte so msvcrt.locking has something to lock, then seek
        # back to position 0 so lock/unlock operate on the same byte range.
        if os.fstat(lock_fh.fileno()).st_size == 0:
            lock_fh.write(b" ")
            lock_fh.flush()
        lock_fh.seek(0)
        try:
            import msvcrt
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_LOCK, 1)
        except ImportError:
            import fcntl
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                import msvcrt
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
            except ImportError:
                import fcntl
                fcntl.flock(lock_fh, fcntl.LOCK_UN)
            except OSError:
                logger.warning("Failed to release file lock on %s", lock_path, exc_info=True)
    finally:
        lock_fh.close()


def _write_wide_csv_rows_atomic(
    filepath: Path,
    *,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
    delimiter: str,
    include_schema_headers: bool,
) -> None:
    data_hash = _compute_wide_rows_data_hash(
        rows,
        float_precision=None,
        rows_already_formatted=True,
    )
    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix="nova_",
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            if include_schema_headers:
                f.write(f"# Schema_Version{delimiter}{SCHEMA_VERSION}\n")
                f.write(f"# Data_Hash{delimiter}{data_hash}\n")
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                delimiter=delimiter,
                quoting=csv.QUOTE_NONNUMERIC,
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        _safe_replace(tmp_path, filepath)
        _record_export_file_integrity(
            filepath,
            data_hash=data_hash,
            row_count=len(rows),
            artifact_format="csv",
        )
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _record_export_file_integrity(
    filepath: str | Path,
    *,
    data_hash: str,
    row_count: int,
    artifact_format: str,
    hash_scope: str = "canonical_artifact_rows",
) -> None:
    """Emit the logical and byte hashes for a completed export artifact."""
    path = Path(filepath)
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            sha.update(chunk)
    diag.event(
        "export.file_integrity",
        {
            "path": str(path),
            "format": artifact_format,
            "row_count": int(row_count),
            "data_hash": data_hash,
            "data_hash_scope": hash_scope,
            "file_sha256": sha.hexdigest(),
        },
        level="debug",
    )


def export_csv(
    wide_row: dict[str, Any],
    filepath: str | Path,
    delimiter: str = ",",
    precision: int | None = None,
    include_schema_headers: bool = False,
) -> str:
    """Write a wide-format row to a CSV file.

    If the file already exists, the row is appended; otherwise a new
    file with a header row is created.

    Parameters
    ----------
    wide_row : dict[str, Any]
        Column-name -> value mapping from :func:`build_wide_format_row`.
    filepath : str | Path
        Output file path.
    delimiter : str
        CSV delimiter (default comma).
    precision : int | None
        If set, round float values to this many decimal places.
    include_schema_headers : bool
        When true, write ``# Schema_Version`` and ``# Data_Hash`` comment
        headers and refresh the data hash on append.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    _reject_error_or_blank_export_rows([wide_row], context="CSV export")

    diag.event("export.started", {"format": "csv", "output_path": str(filepath)})
    diag.event("export.config", {
        "format": "csv",
        "output_path": str(filepath),
            "n_columns": len(wide_row),
            "delimiter": delimiter,
            "precision": precision,
            "include_schema_headers": include_schema_headers,
        })

    # Apply per-metric precision (consistent with batch CSV export).
    # Uses format_float for metric-aware rounding; falls back to global
    # precision for columns without a per-metric rule.
    row = {}
    for k, v in wide_row.items():
        if _is_float_scalar(v) or _is_numpy_integer_scalar(v):
            row[k] = _format_export_numeric_scalar(v, k, precision)
        else:
            row[k] = v

    # NaN/None convention by format:
    #   CSV  → empty string (human-readable, universal parser compat)
    #   XLSX → native NaN (Excel displays as blank, preserves numeric type)
    #   SPSS → system-missing (sysmis, handled by savReaderWriter)
    # Convert NaN/None to empty string for CSV, sanitise against formula injection
    for k, v in row.items():
        if v is None or _is_nonfinite_numeric_scalar(v):
            row[k] = ""
        else:
            row[k] = _csv_safe(v)

    fieldnames = list(row.keys())

    with _file_lock(filepath):
        # Check existence inside the lock to prevent TOCTOU races
        file_exists = filepath.exists() and filepath.stat().st_size > 0
        row_key = str(row.get("row_key_unique", "")).strip()

        if file_exists:
            _validate_csv_append_schema(filepath)
            existing_fields, existing_row_keys = _load_csv_append_index(
                filepath,
                delimiter,
            )
            _validate_append_identity_compatibility(
                [
                    {"row_key_unique": existing_key}
                    for existing_key in existing_row_keys
                ],
                [row],
                filepath=filepath,
            )
            if row_key and "row_key_unique" in existing_fields and row_key in existing_row_keys:
                _identity_fields, existing_rows = _read_existing_csv_rows(
                    filepath,
                    delimiter,
                )
                all_fields = list(existing_fields)
                all_fields.extend(
                    field for field in fieldnames if field not in all_fields
                )
                matching_rows = [
                    existing_row
                    for existing_row in existing_rows
                    if str(existing_row.get("row_key_unique", "")).strip()
                    == row_key
                ]
                if (
                    len(matching_rows) == 1
                    and _logical_rows_equal(matching_rows[0], row, all_fields)
                ):
                    logger.info(
                        "Idempotent CSV export for '%s': row_key_unique='%s' "
                        "already contains identical values.",
                        filepath.name,
                        row_key,
                    )
                    _record_export_file_integrity(
                        filepath,
                        data_hash=compute_serialized_export_rows_data_hash(
                            existing_rows,
                        ),
                        row_count=len(existing_rows),
                        artifact_format="csv",
                    )
                    return "unchanged"

                # Same identity with changed values is a replacement, not a
                # duplicate skip.  Rewrite atomically so a successful return
                # always means the file contains the values just exported.
                updated_rows = []
                inserted = False
                for existing_row in existing_rows:
                    if str(existing_row.get("row_key_unique", "")).strip() != row_key:
                        updated_rows.append(existing_row)
                    elif not inserted:
                        updated_rows.append(row)
                        inserted = True
                for candidate in updated_rows:
                    for field in all_fields:
                        candidate.setdefault(field, "")
                write_schema_headers = bool(
                    include_schema_headers or _csv_has_schema_header(filepath)
                )
                _write_wide_csv_rows_atomic(
                    filepath,
                    fieldnames=all_fields,
                    rows=updated_rows,
                    delimiter=delimiter,
                    include_schema_headers=write_schema_headers,
                )
                row_keys = {
                    str(candidate.get("row_key_unique", "")).strip()
                    for candidate in updated_rows
                    if str(candidate.get("row_key_unique", "")).strip()
                }
                _update_csv_append_index_cache(
                    filepath,
                    delimiter,
                    all_fields,
                    row_keys,
                )
                logger.info(
                    "Replaced changed CSV row in '%s': row_key_unique='%s'.",
                    filepath.name,
                    row_key,
                )
                return "replaced"

            if not existing_fields:
                raise ValueError(
                    f"Cannot append to CSV file '{filepath}': "
                    f"file exists but has no header row (may be corrupted). "
                    f"Remove the file and retry, or choose a different path."
                )

            new_columns = [fn for fn in fieldnames if fn not in existing_fields]
            has_schema_header = _csv_has_schema_header(filepath)
            write_schema_headers = bool(include_schema_headers or has_schema_header)
            if new_columns or write_schema_headers:
                # Schema evolution and schema-header hash refresh both require
                # an atomic rewrite of the compact wide CSV.
                logger.info(
                    "Rewriting %s for %s",
                    filepath.name,
                    (
                        f"{len(new_columns)} new column(s)"
                        if new_columns
                        else "schema-header data hash refresh"
                    ),
                )
                _identity_fields, existing_rows = _read_existing_csv_rows(
                    filepath,
                    delimiter,
                )
                all_fields = list(existing_fields) + new_columns
                fieldnames = all_fields
                for fn in fieldnames:
                    if fn not in row:
                        row[fn] = ""
                for existing_row in existing_rows:
                    for fn in fieldnames:
                        if fn not in existing_row:
                            existing_row[fn] = ""
                rows_to_write = [*existing_rows, row]
                _write_wide_csv_rows_atomic(
                    filepath,
                    fieldnames=fieldnames,
                    rows=rows_to_write,
                    delimiter=delimiter,
                    include_schema_headers=write_schema_headers,
                )
                row_keys = {
                    str(existing_row.get("row_key_unique", "")).strip()
                    for existing_row in existing_rows
                    if str(existing_row.get("row_key_unique", "")).strip()
                }
                if row_key:
                    row_keys.add(row_key)
                _update_csv_append_index_cache(
                    filepath,
                    delimiter,
                    fieldnames,
                    row_keys,
                )
            else:
                # No schema change — fast append (O(1) instead of O(n))
                fieldnames = list(existing_fields)
                for fn in fieldnames:
                    if fn not in row:
                        row[fn] = ""
                with open(filepath, "a", newline="", encoding="utf-8-sig") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter, quoting=csv.QUOTE_NONNUMERIC)
                    writer.writerow(row)
                    _fsync_file_handle(f)
                row_keys = set(existing_row_keys)
                if row_key:
                    row_keys.add(row_key)
                _update_csv_append_index_cache(
                    filepath,
                    delimiter,
                    fieldnames,
                    row_keys,
                )
                _record_export_file_integrity(
                    filepath,
                    data_hash=compute_serialized_export_rows_data_hash(
                        [row],
                    ),
                    row_count=1,
                    artifact_format="csv",
                    hash_scope="appended_logical_row",
                )
        else:
            # New file — write header + single row
            _write_wide_csv_rows_atomic(
                filepath,
                fieldnames=fieldnames,
                rows=[row],
                delimiter=delimiter,
                include_schema_headers=include_schema_headers,
            )
            row_keys = {row_key} if row_key and "row_key_unique" in fieldnames else set()
            _update_csv_append_index_cache(
                filepath,
                delimiter,
                fieldnames,
                row_keys,
            )

    logger.info("Exported CSV row to %s", filepath)
    return "written"


def wide_row_to_dataframe(
    wide_row: dict[str, Any],
    precision: int | None = None,
    *,
    spreadsheet_safe: bool = False,
) -> pd.DataFrame:
    """Convert a wide-format row dict to a single-row DataFrame.

    NaN/None values are preserved as ``np.nan`` so downstream writers
    (openpyxl, pyreadstat) can represent them natively.
    """
    _reject_error_or_blank_export_rows([wide_row], context="Wide dataframe export")
    row = _prepare_row(
        wide_row, precision, spreadsheet_safe=spreadsheet_safe,
    )
    return pd.DataFrame([row])


def wide_rows_to_dataframe(
    wide_rows: list[dict[str, Any]],
    precision: int | None = None,
    *,
    spreadsheet_safe: bool = False,
) -> pd.DataFrame:
    """Convert multiple wide-format row dicts to a DataFrame.

    NaN/None values are preserved as ``np.nan`` so downstream writers
    (openpyxl, pyreadstat) can represent them natively.
    """
    if wide_rows:
        _reject_error_or_blank_export_rows(
            wide_rows,
            context="Wide dataframe export",
        )
    processed = [
        _prepare_row(r, precision, spreadsheet_safe=spreadsheet_safe)
        for r in wide_rows
    ]
    return pd.DataFrame(processed)


def _prepare_row(
    wide_row: dict[str, Any],
    precision: int | None = None,
    *,
    spreadsheet_safe: bool = False,
) -> dict[str, Any]:
    """Normalise a single wide-format row dict for DataFrame insertion.

    Converts None, NaN, and empty-string values to ``np.nan`` so that
    downstream writers (openpyxl, pyreadstat) can represent them as
    native missing values (system-missing in SPSS, blank in XLSX).

    Uses :func:`format_float` for per-metric precision (consistent with
    CSV export paths).
    """
    row = {}
    for k, v in wide_row.items():
        if _is_nonfinite_numeric_scalar(v):
            row[k] = np.nan
        elif v is None or v == "":
            row[k] = np.nan
        elif _is_float_scalar(v) or _is_numpy_integer_scalar(v):
            formatted = _format_export_numeric_scalar(v, k, precision)
            row[k] = np.nan if formatted == "" else formatted
        else:
            row[k] = _csv_safe(v) if spreadsheet_safe else v
    return row


def _append_dataframe_with_row_key_dedup(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    filepath: Path,
) -> tuple[pd.DataFrame, str]:
    """Merge rows by identity, replacing changed content atomically upstream.

    Returns the merged frame and one of ``written``, ``replaced``, or
    ``unchanged``.  A matching key is idempotent only when every logical cell
    in the matching row group is identical.
    """
    _validate_append_identity_compatibility(
        existing_df.to_dict(orient="records"),
        new_df.to_dict(orient="records"),
        filepath=filepath,
    )
    if "row_key_unique" not in existing_df.columns or "row_key_unique" not in new_df.columns:
        return pd.concat([existing_df, new_df], ignore_index=True, sort=False), "written"

    identity_column = (
        "row_group_unique"
        if "row_group_unique" in existing_df.columns
        and "row_group_unique" in new_df.columns
        else "row_key_unique"
    )

    all_columns = list(existing_df.columns)
    all_columns.extend(column for column in new_df.columns if column not in all_columns)
    existing = existing_df.reindex(columns=all_columns)
    incoming = new_df.reindex(columns=all_columns)
    existing_key_series = existing[identity_column].map(
        _canonical_export_cell_text,
    )
    incoming_key_series = incoming[identity_column].map(
        _canonical_export_cell_text,
    )

    def _frame_rows(frame: pd.DataFrame) -> list[dict[str, Any]]:
        return frame.to_dict(orient="records")

    changed_keys: set[str] = set()
    identical_keys: set[str] = set()
    incoming_keys = [key for key in dict.fromkeys(incoming_key_series) if key]
    for key in incoming_keys:
        old_group = existing.loc[existing_key_series == key]
        new_group = incoming.loc[incoming_key_series == key]
        old_rows = _normalise_wide_rows_for_export_hash(
            _frame_rows(old_group),
            rows_already_formatted=True,
        )
        new_rows = _normalise_wide_rows_for_export_hash(
            _frame_rows(new_group),
            rows_already_formatted=True,
        )
        if old_rows and old_rows == new_rows:
            identical_keys.add(key)
        elif old_rows:
            changed_keys.add(key)

    append_mask = incoming_key_series.eq("") | ~incoming_key_series.isin(
        identical_keys,
    )
    remove_mask = existing_key_series.isin(changed_keys)
    combined = pd.concat(
        [existing.loc[~remove_mask], incoming.loc[append_mask]],
        ignore_index=True,
        sort=False,
    )
    if changed_keys:
        # Keep a corrected recording at its previous position. Review sheets
        # commonly refer to a specific participant's spreadsheet row.
        first_position = {}
        for index, key in enumerate(existing_key_series):
            first_position.setdefault(key, index)
        positions = list(np.flatnonzero(~remove_mask))
        positions.extend(
            first_position[key] if key in changed_keys else len(existing) + index
            for index, key in enumerate(incoming_key_series) if append_mask.iloc[index]
        )
        combined = combined.iloc[np.argsort(positions, kind="stable")].reset_index(drop=True)

    if identical_keys and not changed_keys and not bool(
        (incoming_key_series.eq("") | ~incoming_key_series.isin(identical_keys)).any()
    ):
        logger.info(
            "Idempotent export for '%s': all row identities already contain "
            "identical values.",
            filepath.name,
        )
        return existing_df, "unchanged"
    if changed_keys:
        logger.info(
            "Replaced %d changed %s group(s) in '%s'.",
            len(changed_keys),
            identity_column,
            filepath.name,
        )
        return combined, "replaced"
    return combined, "written"


def export_xlsx(
    wide_row: dict[str, Any],
    filepath: str | Path,
    precision: int | None = None,
    *,
    prepared_df: pd.DataFrame | None = None,
) -> str:
    """Write a wide-format row to an Excel ``.xlsx`` file.

    Uses ``openpyxl`` as the engine (listed in requirements).

    Parameters
    ----------
    wide_row : dict[str, Any]
        Column-name -> value mapping from :func:`build_wide_format_row`.
    filepath : str | Path
        Output file path (should end with ``.xlsx``).
    precision : int | None
        If set, round float values to this many decimal places.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = (
        prepared_df
        if prepared_df is not None
        else wide_row_to_dataframe(
            wide_row,
            precision=precision,
            spreadsheet_safe=True,
        )
    )
    outcome = "written"

    try:
        import openpyxl  # noqa: F401 — validates availability before pandas uses it
    except ImportError:
        raise ImportError(
            "openpyxl is required for Excel export. "
            "Install it with: pip install openpyxl"
        )

    # Atomic write: save to temp file, then rename
    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".xlsx", prefix="nova_",
    )
    os.close(fd)
    try:
        if filepath.exists():
            # Read existing data and concat so column sets are properly merged
            try:
                existing_df, sheet_path = _read_xlsx_table(filepath)
                df, outcome = _append_dataframe_with_row_key_dedup(
                    existing_df, df, filepath,
                )
                if outcome == "unchanged":
                    unchanged_rows = df.to_dict(orient="records")
                    _record_export_file_integrity(
                        filepath,
                        data_hash=compute_serialized_export_rows_data_hash(
                            unchanged_rows,
                        ),
                        row_count=len(unchanged_rows),
                        artifact_format="xlsx",
                    )
                    return outcome
                _update_xlsx_table(filepath, tmp_path, sheet_path, existing_df, df)
            except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
                raise RuntimeError(
                    f"Cannot read existing XLSX file '{filepath}': {exc}. "
                    "Check the data sheet or choose a new destination."
                ) from exc
        else:
            _write_dataframe_to_xlsx(df, tmp_path)
        _safe_replace(tmp_path, filepath)
    finally:
        with contextlib.suppress(OSError):
            Path(tmp_path).unlink(missing_ok=True)

    logger.info("Exported XLSX to %s", filepath)
    written_rows = df.to_dict(orient="records")
    _record_export_file_integrity(
        filepath,
        data_hash=compute_serialized_export_rows_data_hash(written_rows),
        row_count=len(written_rows),
        artifact_format="xlsx",
    )
    return outcome


def export_sav(
    wide_row: dict[str, Any],
    filepath: str | Path,
    precision: int | None = None,
    *,
    prepared_df: pd.DataFrame | None = None,
) -> str:
    """Write a wide-format row to an SPSS ``.sav`` file.

    Uses ``pyreadstat`` (listed in requirements).  SPSS variable names
    are truncated to 64 characters (SPSS limit).  Full names are stored
    in the variable labels so no information is lost.

    Parameters
    ----------
    wide_row : dict[str, Any]
        Column-name -> value mapping from :func:`build_wide_format_row`.
    filepath : str | Path
        Output file path (should end with ``.sav``).
    precision : int | None
        If set, round float values to this many decimal places.
    """
    try:
        import pyreadstat
    except ImportError:
        raise ImportError(
            "pyreadstat is required for SPSS export. "
            "Install it with: pip install pyreadstat"
        )

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = (
        prepared_df
        if prepared_df is not None
        else wide_row_to_dataframe(
            wide_row,
            precision=precision,
            spreadsheet_safe=True,
        )
    )
    outcome = "written"

    if filepath.exists():
        try:
            existing_df, meta = pyreadstat.read_sav(str(filepath))
            existing_df = _restore_spss_column_names(existing_df, meta)
            df, outcome = _append_dataframe_with_row_key_dedup(
                existing_df, df, filepath,
            )
            if outcome == "unchanged":
                unchanged_rows = df.to_dict(orient="records")
                _record_export_file_integrity(
                    filepath,
                    data_hash=compute_serialized_export_rows_data_hash(
                        unchanged_rows,
                    ),
                    row_count=len(unchanged_rows),
                    artifact_format="sav",
                )
                return outcome
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read existing SPSS file '{filepath}': {exc}.  "
                f"The file may be corrupted or locked.  Please remove "
                f"or rename the existing file and retry."
            ) from exc

    logical_rows = df.to_dict(orient="records")
    df = _formula_safe_dataframe(df)
    df, column_labels = _spss_prepare_dataframe(df)

    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".sav", prefix="nova_",
    )
    os.close(fd)
    try:
        pyreadstat.write_sav(df, tmp_path, column_labels=column_labels)
        _safe_replace(tmp_path, str(filepath))
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported SPSS .sav to %s", filepath)
    _record_export_file_integrity(
        filepath,
        data_hash=compute_serialized_export_rows_data_hash(logical_rows),
        row_count=len(logical_rows),
        artifact_format="sav",
    )
    return outcome


def export_html(
    segment_results: list[HeterogeneousSegmentResult],
    metadata: dict[str, Any],
    filepath: str | Path,
    *,
    approved_signals: set[str] | None = None,
    precision: int | None = None,
    signal_aliases: dict[str, str] | None = None,
    wide_row: dict[str, Any] | None = None,
) -> None:
    """Export segment results as an HTML report.

    Parameters
    ----------
    segment_results : list[HeterogeneousSegmentResult]
        Computed segment results.
    metadata : dict[str, Any]
        Session metadata for the report header.
    filepath : str | Path
        Output file path.
    approved_signals : set[str] | None
        If provided, only include these signal names in the report.
        ``None`` means include all signals.
    precision : int | None
        Decimal places for float values.  ``None`` uses legacy heuristic.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        filtered = _filter_segment_results(segment_results, approved_signals)
        filtered = validate_heterogeneous_segment_results(
            filtered,
            context="HTML export",
        )
        # Build per-segment stats list for nova_research report formatter
        report_data = _build_report_data(
            filtered, metadata, signal_aliases=signal_aliases, wide_row=wide_row,
        )
        # generate_segment_report sanitises a single stats dict;
        # format_html_report expects a list of sanitised dicts.
        segments_list = report_data.get("segments", [])
        sanitised_segments = [
            generate_segment_report(seg) for seg in segments_list
        ]
        report_metadata = report_data.get("metadata", metadata)
        html_content = format_html_report(
            sanitised_segments, metadata=report_metadata, precision=precision,
        )
    except (ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"HTML report generation failed: {exc}.  Cannot silently "
            f"substitute a fallback report in a scientific application."
        ) from exc

    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix=filepath.stem,
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(html_content)
        _safe_replace(tmp_path, filepath)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise

    logger.info("Exported HTML report to %s", filepath)


def export_markdown(
    segment_results: list[HeterogeneousSegmentResult],
    metadata: dict[str, Any],
    filepath: str | Path,
    *,
    approved_signals: set[str] | None = None,
    precision: int | None = None,
    signal_aliases: dict[str, str] | None = None,
    wide_row: dict[str, Any] | None = None,
) -> None:
    """Export segment results as a Markdown report.

    Parameters
    ----------
    segment_results : list[HeterogeneousSegmentResult]
        Computed segment results.
    metadata : dict[str, Any]
        Session metadata for the report header.
    filepath : str | Path
        Output file path.
    approved_signals : set[str] | None
        If provided, only include these signal names in the report.
        ``None`` means include all signals.
    precision : int | None
        Decimal places for float values.  ``None`` uses legacy heuristic.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        filtered = _filter_segment_results(segment_results, approved_signals)
        filtered = validate_heterogeneous_segment_results(
            filtered,
            context="Markdown export",
        )
        report_data = _build_report_data(
            filtered, metadata, signal_aliases=signal_aliases, wide_row=wide_row,
        )
        segments_list = report_data.get("segments", [])
        sanitised_segments = [
            generate_segment_report(seg) for seg in segments_list
        ]
        report_metadata = report_data.get("metadata", metadata)
        md_content = format_markdown_report(
            sanitised_segments, metadata=report_metadata, precision=precision,
        )
    except (ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Markdown report generation failed: {exc}.  Cannot silently "
            f"substitute a fallback report in a scientific application."
        ) from exc

    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix=filepath.stem,
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            f.write(md_content)
        _safe_replace(tmp_path, filepath)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise

    logger.info("Exported Markdown report to %s", filepath)


# ------------------------------------------------------------------
# Bulk export (multiple rows written at once)
# ------------------------------------------------------------------


def export_csv_bulk(
    wide_rows: list[dict[str, Any]],
    filepath: str | Path,
    delimiter: str = ",",
    precision: int | None = None,
) -> None:
    """Write multiple wide-format rows to a CSV file in one pass.

    Unlike :func:`export_csv` (which re-reads the file on each append),
    this writes all rows at once — O(n) instead of O(n²).
    """
    if not wide_rows:
        raise ValueError("No rows to export — cannot write an empty CSV file.")

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Collect the superset of all column names across rows
    all_fields: list[str] = []
    seen: set[str] = set()
    for row in wide_rows:
        for k in row:
            if k not in seen:
                all_fields.append(k)
                seen.add(k)

    # Prepare rows: apply per-metric precision and NaN → empty string.
    # Uses format_float for metric-aware rounding (consistent with
    # export_csv and _apply_metric_precision).
    prepared: list[dict[str, Any]] = []
    for raw in wide_rows:
        row: dict[str, Any] = {}
        for k in all_fields:
            v = raw.get(k)
            if v is None or _is_nonfinite_numeric_scalar(v):
                row[k] = ""
            elif _is_float_scalar(v) or _is_numpy_integer_scalar(v):
                row[k] = _format_export_numeric_scalar(v, k, precision)
            else:
                row[k] = _csv_safe(v)
        prepared.append(row)

    # Atomic write
    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix="nova_",
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=all_fields, delimiter=delimiter, quoting=csv.QUOTE_NONNUMERIC)
            writer.writeheader()
            for row in prepared:
                writer.writerow(row)
        _safe_replace(tmp_path, filepath)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported %d CSV rows to %s", len(prepared), filepath)
    _record_export_file_integrity(
        filepath,
        data_hash=compute_serialized_export_rows_data_hash(prepared),
        row_count=len(prepared),
        artifact_format="csv",
    )

    diag.event("export.file_written", {
        "path": str(filepath),
        "format": "csv",
        "n_rows": len(prepared),
        "n_columns": len(all_fields),
        "atomic_write_used": True,
    })
    diag.event("export.complete", {
        "format": "csv",
        "output_path": str(filepath),
        "n_rows": len(prepared),
    })


def export_xlsx_bulk(
    wide_rows: list[dict[str, Any]],
    filepath: str | Path,
    precision: int | None = None,
) -> None:
    """Write multiple wide-format rows to an Excel file in one pass."""
    if not wide_rows:
        raise ValueError("No rows to export — cannot write an empty Excel file.")

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    try:
        import openpyxl  # noqa: F401
    except ImportError:
        raise ImportError(
            "openpyxl is required for Excel export. "
            "Install it with: pip install openpyxl"
        )

    df = wide_rows_to_dataframe(
        wide_rows, precision=precision, spreadsheet_safe=True,
    )

    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".xlsx", prefix="nova_",
    )
    os.close(fd)
    try:
        _write_dataframe_to_xlsx(df, tmp_path)
        _safe_replace(tmp_path, filepath)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported %d XLSX rows to %s", len(wide_rows), filepath)
    xlsx_rows = df.to_dict(orient="records")
    _record_export_file_integrity(
        filepath,
        data_hash=compute_serialized_export_rows_data_hash(xlsx_rows),
        row_count=len(xlsx_rows),
        artifact_format="xlsx",
    )

    diag.event("export.file_written", {
        "path": str(filepath), "format": "xlsx",
        "n_rows": len(wide_rows), "atomic_write_used": True,
    })
    diag.event("export.complete", {
        "format": "xlsx", "output_path": str(filepath),
        "n_rows": len(wide_rows),
    })


def export_sav_bulk(
    wide_rows: list[dict[str, Any]],
    filepath: str | Path,
    precision: int | None = None,
) -> None:
    """Write multiple wide-format rows to an SPSS .sav file in one pass."""
    if not wide_rows:
        raise ValueError("No rows to export — cannot write an empty SPSS file.")

    try:
        import pyreadstat
    except ImportError:
        raise ImportError(
            "pyreadstat is required for SPSS export. "
            "Install it with: pip install pyreadstat"
        )

    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    df = wide_rows_to_dataframe(
        wide_rows,
        precision=precision,
        spreadsheet_safe=True,
    )
    logical_rows = df.to_dict(orient="records")
    df = _formula_safe_dataframe(df)
    df, column_labels = _spss_prepare_dataframe(df)

    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".sav", prefix="nova_",
    )
    os.close(fd)
    try:
        pyreadstat.write_sav(df, tmp_path, column_labels=column_labels)
        _safe_replace(tmp_path, str(filepath))
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported %d SPSS rows to %s", len(wide_rows), filepath)
    _record_export_file_integrity(
        filepath,
        data_hash=compute_serialized_export_rows_data_hash(logical_rows),
        row_count=len(logical_rows),
        artifact_format="sav",
    )

    diag.event("export.file_written", {
        "path": str(filepath), "format": "sav",
        "n_rows": len(wide_rows), "atomic_write_used": True,
    })
    diag.event("export.complete", {
        "format": "sav", "output_path": str(filepath),
        "n_rows": len(wide_rows),
    })


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _signal_alias(sig_id: str, signals: dict[str, SignalSeries]) -> str:
    """Resolve a signal_id to its display alias.

    Always uses :func:`resolve_alias` so that the result is lowercase,
    sanitised, and checked against PROTECTED_ALIASES — regardless of
    whether the signal is in the *signals* dict.
    """
    if sig_id in signals:
        name = getattr(signals[sig_id], "name", None)
        if name:
            try:
                return resolve_alias(name)
            except (KeyError, ValueError, TypeError):
                logger.debug("Could not resolve alias for signal '%s', falling back", sig_id)
            # Check SIGNAL_ALIAS_MAP directly
            if name in SIGNAL_ALIAS_MAP:
                return SIGNAL_ALIAS_MAP[name]
    # Strip source prefix then resolve through the same alias pipeline
    raw_name = sig_id.split(":", 1)[1] if ":" in sig_id else sig_id
    try:
        return resolve_alias(raw_name)
    except (KeyError, ValueError, TypeError):
        return raw_name


_RE_NON_ALNUM = re.compile(r"[^A-Za-z0-9_]+")
_RE_MULTI_UNDERSCORE = re.compile(r"_{2,}")


def _sanitise_column_name(name: str) -> str:
    """Make a string safe for use as a column name.

    Strips all characters except ASCII letters, digits, and underscores.
    Collapses consecutive underscores and strips leading/trailing ones.
    Returns ``"unnamed"`` if the result would be empty.
    """
    safe = _RE_NON_ALNUM.sub("_", name)
    safe = _RE_MULTI_UNDERSCORE.sub("_", safe)
    safe = safe.strip("_")
    return safe or "unnamed"


def _build_unique_alias_map(
    signals: dict[str, SignalSeries],
    segment_results: list[HeterogeneousSegmentResult],
) -> dict[str, str]:
    """Build a sig_id → unique sanitised alias column name mapping.

    If two signals resolve to the same sanitised alias, they are
    disambiguated with ``_1``, ``_2`` suffixes to prevent silent
    column overwrites.
    """
    # Collect every sig_id we'll encounter (from signals dict + segment stats)
    all_sig_ids: list[str] = list(signals.keys())
    seen_ids: set[str] = set(all_sig_ids)
    for sr in segment_results:
        signal_stats = getattr(sr, "signal_stats", None)
        if not isinstance(signal_stats, dict):
            continue
        for sid in signal_stats:
            if sid not in seen_ids:
                all_sig_ids.append(sid)
                seen_ids.add(sid)

    # First pass: compute raw alias_col per sig_id
    raw_map: dict[str, str] = {}
    col_groups: dict[str, list[str]] = {}  # alias_col → [sig_ids]
    for sig_id in all_sig_ids:
        alias = _signal_alias(sig_id, signals)
        alias_col = _sanitise_column_name(alias)
        raw_map[sig_id] = alias_col
        col_groups.setdefault(alias_col, []).append(sig_id)

    # Reserve natural names before assigning suffixed aliases; an independent
    # signal may, for example, already own "belt_a_1".
    occupied = set(col_groups)
    for alias_col, sig_ids in col_groups.items():
        if len(sig_ids) > 1:
            suffix = 1
            for sid in sorted(sig_ids):
                while f"{alias_col}_{suffix}" in occupied:
                    suffix += 1
                raw_map[sid] = f"{alias_col}_{suffix}"
                occupied.add(raw_map[sid])
                suffix += 1
            logger.warning(
                "Signal alias collision: %d signals resolved to '%s'. "
                "Disambiguating with numeric suffixes: %s",
                len(sig_ids),
                alias_col,
                ", ".join(
                    f"{sid!r} -> '{raw_map[sid]}'" for sid in sig_ids
                ),
            )

    return raw_map


_RE_SPSS_INVALID = re.compile(r"[^A-Za-z0-9_.$#@]")


def _spss_prepare_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Prepare a DataFrame for SPSS export.

    - Ensures variable names contain only SPSS-valid characters.
    - Prefixes names starting with a digit with ``V_``.
    - Truncates to 64 characters (SPSS limit).
    - Deduplicates truncated names.

    Returns ``(renamed_df, column_labels)`` where *column_labels*
    maps short SPSS names back to the original full names.
    """
    spss_max = 64
    column_labels: dict[str, str] = {}
    rename_map: dict[str, str] = {}
    seen: set[str] = set()

    for col in df.columns:
        full_name = str(col)

        # Replace SPSS-invalid characters
        short = _RE_SPSS_INVALID.sub("_", full_name)
        short = _RE_MULTI_UNDERSCORE.sub("_", short).strip("_")

        # Variable names must start with a letter or @
        if short and not (short[0].isalpha() or short[0] == "@"):
            short = f"V_{short}"

        if not short:
            short = "V_unnamed"

        # Truncate
        if len(short) > spss_max:
            logger.warning(
                "SPSS variable name truncated from %d to %d chars: "
                "'%s' -> '%s'.  Full name preserved in column labels.",
                len(short), spss_max, short, short[:spss_max],
            )
            short = short[:spss_max]

        # Deduplicate
        base = short
        counter = 1
        if short in seen:
            max_suffix_len = len(f"_{len(seen) + 99}")
            truncated_base = base[: spss_max - max_suffix_len]
            while short in seen:
                suffix = f"_{counter}"
                short = (truncated_base + suffix)[:spss_max]
                counter += 1
        seen.add(short)

        if short != full_name:
            rename_map[full_name] = short
        column_labels[short] = full_name

    if rename_map:
        df = df.rename(columns=rename_map)

    return df, column_labels


def _compute_fingerprint(segment_results: list[HeterogeneousSegmentResult]) -> str:
    """Compute a truncated prepared-result comparison label.

    The hash uses the canonical ``compute_analysis_fingerprint`` serializer,
    but its scope is the prepared segment-result payload, result metadata, and
    software/schema versions available to this writer. Only the first eight
    hexadecimal SHA-256 characters (32 bits) are returned, so collisions are
    possible. The label supports comparison; it is not a unique result ID, a
    full pipeline-configuration hash, or evidence of reproducibility.
    """
    # Build data hash from the segment results themselves
    parts: list[str] = []
    for sr in segment_results:
        parts.append(sr.segment_def.name)
        parts.append(str(sr.segment_def.start_sec))
        parts.append(str(sr.segment_def.stop_sec))
        for sig_id in sorted(sr.signal_stats.keys()):
            stats = sr.signal_stats[sig_id]
            parts.append(sig_id)
            for key in sorted(stats.keys()):
                parts.append(f"{key}={stats[key]}")
    data_hash = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    segments = [
        {"name": sr.segment_def.name, "start": sr.segment_def.start_sec, "stop": sr.segment_def.stop_sec}
        for sr in segment_results
    ]

    config: dict[str, Any] = {"fingerprint_scope": "export_result"}
    metadata_payload: list[dict[str, Any]] = []
    for sr in segment_results:
        metadata = getattr(sr, "metadata", None)
        if isinstance(metadata, dict):
            metadata_payload.append({
                key: value
                for key, value in metadata.items()
                if key not in {"qc_group_counts"}
            })
    if metadata_payload:
        config["segment_result_metadata"] = metadata_payload

    return compute_analysis_fingerprint(
        data_hash=data_hash,
        config=config,
        segments=segments,
        versions={
            "app": APP_VERSION,
            "schema": str(SCHEMA_VERSION),
        },
    )


def _filter_segment_results(
    segment_results: list[HeterogeneousSegmentResult],
    approved_signals: set[str] | None,
) -> list[HeterogeneousSegmentResult]:
    """Return segment results containing only approved signals.

    If *approved_signals* is ``None``, results are returned unchanged.
    """
    if approved_signals is None:
        return segment_results

    from dataclasses import replace as dc_replace

    filtered: list[HeterogeneousSegmentResult] = []
    for sr in segment_results:
        signal_stats = getattr(sr, "signal_stats", None)
        if not isinstance(signal_stats, dict):
            # Some export paths pass prepared payload sentinels or lightweight
            # test doubles through this helper. They do not carry per-signal
            # statistics and therefore cannot be scoped here.
            filtered.append(sr)
            continue
        kept = {k: v for k, v in signal_stats.items() if k in approved_signals}
        filtered.append(dc_replace(sr, signal_stats=kept))
    return filtered


def _filter_segment_results_by_segment_review(
    segment_results: list[HeterogeneousSegmentResult],
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None,
    *,
    signal_review: dict[str, str] | None = None,
) -> list[HeterogeneousSegmentResult]:
    """Withhold explicitly rejected/not-applicable signal metrics per segment.

    This keeps canonical segment computations intact and only changes export
    inclusion. ``pending`` remains exportable so users can export provisional
    work with explicit review-status metadata.
    """

    if not segment_signal_review and not signal_review:
        return list(segment_results or [])

    from dataclasses import replace as dc_replace

    filtered: list[HeterogeneousSegmentResult] = []
    for sr in segment_results or []:
        signal_stats = getattr(sr, "signal_stats", None)
        if not isinstance(signal_stats, dict):
            filtered.append(sr)
            continue
        segment_id = str(getattr(getattr(sr, "segment_def", None), "id", "") or "")
        kept: dict[str, dict[str, Any]] = {}
        for sig_id, stats in signal_stats.items():
            status = effective_segment_signal_status(
                segment_signal_review,
                segment_id,
                str(sig_id),
                signal_review=signal_review,
            )
            if segment_signal_is_exportable(status):
                kept[sig_id] = stats
        filtered.append(dc_replace(sr, signal_stats=kept))
    return filtered


def build_segment_review_withholding_issues(
    segment_results: list[HeterogeneousSegmentResult] | None,
    signals: dict[str, SignalSeries] | None,
    *,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    session_key: str = "",
    recording_id: str = "",
    export_parameters: set[str] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    requested_formats: list[str] | None = None,
    include_raw_features: bool = False,
    long_signal_prefixes: list[str] | None = None,
    row_format: str = "wide",
) -> list[dict[str, Any]]:
    """Return structured issues for metrics withheld by segment review.

    Segment-scoped review is an export-scope decision: canonical computed
    results remain intact, but rejected/not-applicable signal cells are omitted
    from wide exports and blanked in long exports.  This helper mirrors the
    column naming used by the emitters so preview dialogs, manifests, and run
    bundles can show exact drill-down details instead of a generic warning.
    """

    if not segment_signal_review and not signal_review:
        return []

    scoped_results: list[HeterogeneousSegmentResult] = []
    for result in segment_results or []:
        signal_stats = getattr(result, "signal_stats", None)
        if isinstance(signal_stats, dict):
            scoped_results.append(result)
    if not scoped_results:
        return []

    signals = dict(signals or {})
    if signals:
        scoped_results = _filter_segment_results(scoped_results, set(signals))
    alias_col_map = _build_unique_alias_map(signals, scoped_results)
    seg_name_map = build_segment_labels(
        [result.segment_def for result in scoped_results],
    )

    formats = [str(fmt) for fmt in (requested_formats or []) if str(fmt)]
    include_wide = row_format != "long" and (not formats or bool(set(formats) - {"long_csv"}))
    include_long = row_format == "long" or "long_csv" in formats

    def _want(key: str) -> bool:
        return export_parameters is None or key in export_parameters

    def _explicit_review(segment_id: str, signal_id: str) -> tuple[str | None, str]:
        segment_reviews = (segment_signal_review or {}).get(segment_id)
        if not isinstance(segment_reviews, dict):
            return None, ""
        review = segment_reviews.get(signal_id)
        if isinstance(review, dict):
            return (
                str(review.get("status", "") or "").strip() or None,
                str(review.get("reason", "") or "").strip(),
            )
        if review is None:
            return None, ""
        return str(review or "").strip() or None, ""

    def _long_prefix(signal_id: str) -> str:
        key = signal_id.split(":", 1)[-1] if ":" in signal_id else signal_id
        try:
            alias = resolve_alias(key)
        except (KeyError, ValueError, TypeError):
            alias = key
        unique_alias = alias_col_map.get(signal_id, _sanitise_column_name(alias))
        if long_signal_prefixes and alias not in long_signal_prefixes:
            if unique_alias in long_signal_prefixes:
                return unique_alias
            return signal_id if signal_id in long_signal_prefixes else unique_alias
        return unique_alias if unique_alias else alias

    issues: list[dict[str, Any]] = []
    for result in scoped_results:
        segment_def = getattr(result, "segment_def", None)
        segment_id = str(getattr(segment_def, "id", "") or "")
        if not segment_id:
            continue
        segment_name = str(getattr(segment_def, "name", "") or segment_id)
        segment_label = seg_name_map.get(segment_id, _sanitise_column_name(segment_name))
        signal_stats_map = getattr(result, "signal_stats", {})
        if not isinstance(signal_stats_map, dict):
            continue
        for signal_id_raw, stats in signal_stats_map.items():
            signal_id = str(signal_id_raw)
            if signals and signal_id not in signals:
                continue
            status = effective_segment_signal_status(
                segment_signal_review,
                segment_id,
                signal_id,
                signal_review=signal_review,
            )
            if segment_signal_is_exportable(status):
                continue
            explicit_status, reason = _explicit_review(segment_id, signal_id)
            review_source = "segment" if explicit_status else "signal"
            alias_col = alias_col_map.get(signal_id, _sanitise_column_name(signal_id))
            selected = _resolve_signal_export_parameter_set(signal_id, signal_export_parameters)
            if selected is None:
                selected = export_parameters
            metric_columns = []
            if include_wide:
                metric_columns = [
                    f"{alias_col}_{key}_{segment_label}"
                    for key in _selected_signal_metrics(stats, selected)
                ]
            long_columns = []
            if include_long:
                prefix = _long_prefix(signal_id)
                long_columns = [
                    f"{prefix}_{key}"
                    for key in _selected_signal_metrics(stats, selected, long=True)
                ]
            if include_raw_features:
                metric_columns += [f"raw_{column}" for column in metric_columns]
                long_columns += [f"raw_{column}" for column in long_columns]

            status_column = (
                f"{alias_col}_review_status_{segment_label}"
                if include_wide and _want("segment_review_status")
                else None
            )
            long_status_column = (
                f"{_long_prefix(signal_id)}_review_status"
                if include_long and _want("segment_review_status") else None
            )
            affected_columns = sorted(dict.fromkeys(metric_columns))
            affected_long_columns = sorted(dict.fromkeys(long_columns))
            action_bits: list[str] = []
            if affected_columns:
                action_bits.append("wide metric columns omitted")
            if affected_long_columns:
                action_bits.append("long metric values blanked")
            if not action_bits:
                action_bits.append("metric values withheld")
            message = (
                f"Signal '{signal_id}' is {status} for segment "
                f"'{segment_name}'; {', '.join(action_bits)}."
            )
            issue: dict[str, Any] = {
                "severity": "warning",
                "category": "segment_signal_review",
                "message": message,
                "segment_id": segment_id,
                "segment_name": segment_name,
                "segment_label": segment_label,
                "signal_id": signal_id,
                "status": status,
                "review_source": review_source,
                "withholding_policy": (
                    "wide_metric_columns_omitted_long_metric_values_blanked"
                ),
                "blanked_or_omitted": action_bits,
                "affected_columns": affected_columns,
                "affected_column_count": len(affected_columns),
                "affected_long_columns": affected_long_columns,
                "affected_long_column_count": len(affected_long_columns),
            }
            if session_key:
                issue["session_key"] = session_key
            if recording_id:
                issue["recording_id"] = recording_id
            if status_column:
                issue["status_column"] = status_column
            if long_status_column:
                issue["long_status_column"] = long_status_column
            if reason:
                issue["reason"] = reason
            issues.append(issue)
    return issues


def _report_set_stat(
    seg_info: dict[str, Any],
    flat_key: str,
    value: Any,
    sig_id: str,
    sr: HeterogeneousSegmentResult,
) -> None:
    """Write one flattened report stat, refusing to overwrite an existing key.

    A duplicate key means two signals collapsed onto the same report row,
    which would silently discard a scientific value.
    """
    if flat_key in seg_info:
        raise ValueError(
            f"Report export: duplicate flattened key {flat_key!r} for signal "
            f"{sig_id!r} in segment {sr.segment_def.name!r}; refusing to "
            f"silently overwrite a scientific value."
        )
    seg_info[flat_key] = value


def _build_report_data(
    segment_results: list[HeterogeneousSegmentResult],
    metadata: dict[str, Any],
    *,
    signal_aliases: dict[str, str] | None = None,
    wide_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the report data dict expected by nova_research.segment_reports.

    Flattens nested ``signal_stats`` into ``{alias}_{stat}`` keys so that
    report formatters (HTML, Markdown) render each stat as a separate row
    rather than dumping a raw dict.
    """
    if wide_row is not None:
        # Render only the selected cells. The unfiltered session metadata and
        # statistics can include identifiers and measures omitted in preview.
        labels = build_segment_labels([result.segment_def for result in segment_results])
        sections = {label: {} for label in labels.values()}
        suffixes = sorted(sections, key=len, reverse=True)
        session = {}
        for column, value in wide_row.items():
            if column in {"row_key_unique", "row_group_unique"}:
                continue
            for label in suffixes:
                if column.endswith(f"_{label}"):
                    sections[label][column] = value
                    break
            else:
                session[column] = value
        return {
            "metadata": session,
            "segments": [
                {"segment_label": label, **cells}
                for label, cells in sections.items() if cells
            ],
        }
    if not segment_results:
        return {"segments": [], "metadata": metadata}
    segments_data = []
    validated_results = validate_heterogeneous_segment_results(
        segment_results,
        context="Report export",
    )
    # Same alias identities as the tabular emitters: built once over every
    # result so colliding signals get stable _1/_2 suffixes instead of
    # overwriting each other (which would make the report disagree with the
    # CSV/XLSX/SAV written in the same export run).
    alias_map = (
        signal_aliases if signal_aliases is not None else _build_unique_alias_map({}, validated_results)
    )
    for sr in validated_results:
        seg_info: dict[str, Any] = {
            "segment_label": sr.segment_def.name,
            "start_sec": sr.segment_def.start_sec,
            "stop_sec": sr.segment_def.stop_sec,
            "duration_sec": sr.segment_def.duration_sec,
        }
        # Flatten signal_stats: {signal_id: {stat: val}} → {alias_stat: val}
        for sig_id, stats in sr.signal_stats.items():
            alias = alias_map.get(sig_id) or _sanitise_column_name(sig_id)
            for stat_key, val in stats.items():
                flat_key = f"{alias}_{stat_key}"
                if isinstance(val, dict):
                    # Flatten nested dicts (e.g. bootstrap_ci) into
                    # prefixed keys: alias_bootstrap_ci_SDNN_lo → value
                    for sub_key, sub_val in val.items():
                        _report_set_stat(
                            seg_info, f"{flat_key}_{sub_key}", sub_val, sig_id, sr
                        )
                else:
                    _report_set_stat(seg_info, flat_key, val, sig_id, sr)
        segments_data.append(seg_info)

    return {
        "metadata": metadata,
        "segments": segments_data,
    }


# ------------------------------------------------------------------
# Export manifest
# ------------------------------------------------------------------


def _json_safe_options(opts: dict[str, Any]) -> dict[str, Any]:
    """Convert export options dict to JSON-safe types."""
    safe: dict[str, Any] = {}
    for k, v in opts.items():
        if isinstance(v, set):
            safe[k] = sorted(v, key=str)
        elif isinstance(v, dict):
            safe[k] = _json_safe_options(v)
        elif isinstance(v, (str, int, float, bool, list, type(None))):
            safe[k] = v
        else:
            safe[k] = str(v)
    return safe


def _gather_library_versions() -> dict[str, str]:
    """Collect installed library versions for provenance."""
    import sys

    lib_versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "PySide6", "openpyxl", "pyreadstat"):
        try:
            mod = importlib.import_module(pkg)
            lib_versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            lib_versions[pkg] = "NOT_INSTALLED"
    try:
        from nova_services import __version__ as nova_version
        lib_versions["nova_services"] = nova_version
    except ImportError:
        lib_versions["nova_services"] = "NOT_INSTALLED"
    return lib_versions


def _compute_file_hashes(written_paths: list[str]) -> dict[str, str]:
    file_hashes: dict[str, str] = {}
    for fp in written_paths:
        try:
            sha = hashlib.sha256()
            with open(fp, "rb") as fh:
                for chunk in iter(lambda: fh.read(8192), b""):
                    sha.update(chunk)
            file_hashes[fp] = sha.hexdigest()
        except OSError:
            pass
    return file_hashes


def _compute_logical_file_hashes(written_paths: list[str]) -> dict[str, str]:
    """Compute canonical readback hashes for every tabular artifact."""
    logical_hashes: dict[str, str] = {}
    for filepath in written_paths:
        path = Path(filepath)
        if path.suffix.lower() not in {".csv", ".xlsx", ".sav"}:
            continue
        # Some preflight callers build a planned-artifact manifest before the
        # files exist.  Only claim a readback hash for an artifact that was
        # actually written; final inspection still rejects missing declared
        # artifacts in a published manifest.
        if not path.is_file():
            continue
        rows = read_tabular_export_rows(path)
        logical_hashes[str(filepath)] = (
            compute_serialized_export_rows_data_hash(rows)
        )
    return logical_hashes


def build_export_manifest(
    *,
    written_paths: list[str],
    wide_rows: list[dict[str, Any]] | None = None,
    session_keys: list[str] | None = None,
    export_options: dict[str, Any] | None = None,
    data_hash: str | None = None,
    qc_config: Any | None = None,
    segment_defs: list[Any] | None = None,
    segment_processing_scope: dict[str, Any] | None = None,
    validation_warnings: list[str] | None = None,
    validation_issue_details: list[dict[str, Any]] | None = None,
    provenance_record: ProvenanceRecord | None = None,
) -> dict[str, Any]:
    """Build a JSON-serialisable export manifest for audit and replay support.

    Parameters
    ----------
    written_paths : list[str]
        Paths to all files written during this export.
    wide_rows : list[dict] | None
        The exported rows (used to compute *data_hash* if not supplied).
    session_keys : list[str] | None
        Session keys included in this export.
    export_options : dict | None
        The options dict passed to the export worker.
    data_hash : str | None
        Pre-computed data hash.  When *None* and *wide_rows* is given,
        one is computed from the row data.
    qc_config : QCConfig | None
        QC configuration fields supplied to this builder. Their serialization
        supports settings comparison but is not sufficient for reproducibility.
    segment_defs : list[SegmentDef] | None
        Segment definitions — serialised into the manifest.
    provenance_record : ProvenanceRecord | None
        Processing provenance fields recorded by the exporter.

    Returns
    -------
    dict
        Manifest payload ready for ``json.dump``.
    """
    import datetime
    import platform

    # Compute data hash from rows if not provided
    if data_hash is None and wide_rows:
        data_hash = _compute_wide_rows_data_hash(
            wide_rows,
            float_precision=(export_options or {}).get("float_precision"),
        )

    lib_versions = _gather_library_versions()

    opts = dict(export_options or {})
    # Strip the path (it's in written_paths already)
    opts.pop("path", None)
    format_orientation = str(opts.get("format_orientation") or "").strip().lower()
    if format_orientation not in {"wide", "long"}:
        export_format = str(opts.get("export_format") or "").strip().lower()
        if export_format in {"wide", "long"}:
            format_orientation = export_format
        else:
            format_orientation = "wide"

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "export_schema_version": SCHEMA_VERSION,
        "row_identity_schema": ROW_IDENTITY_SCHEMA,
        "identity_migration": (
            "Schema 3.0.0 row keys are incompatible with legacy plaintext "
            "keys; append/update requires a new target or explicit migration."
        ),
        "platform": platform.platform(),
        "library_versions": lib_versions,
        "export_options": _json_safe_options(opts),
        "format_orientation": format_orientation,
        "session_count": len(session_keys) if session_keys else None,
        "session_keys": session_keys or [],
        "row_count": len(wide_rows) if wide_rows else 0,
        "data_hash": data_hash or "N/A",
        "data_hash_scope": "canonical_export_rows",
        "written_files": written_paths,
    }

    if isinstance(segment_processing_scope, dict):
        manifest["segment_processing_scope"] = segment_processing_scope

    issue_details = normalise_export_issue_list(validation_issue_details)
    warning_lines = [
        str(line).strip()
        for line in (validation_warnings or [])
        if str(line).strip()
    ]
    if not warning_lines and issue_details:
        warning_lines = [
            line for line in (format_export_issue(issue) for issue in issue_details)
            if line
        ]
    if warning_lines:
        manifest["validation_warnings"] = warning_lines
    if issue_details:
        manifest["validation_issue_details"] = issue_details

    # Per-file SHA-256 hashes so inspect_written_export_artifacts can
    # verify file integrity (the *data_hash* covers row JSON, not bytes).
    file_hashes = _compute_file_hashes(written_paths)
    if file_hashes:
        manifest["file_hashes"] = file_hashes
    logical_file_hashes = _compute_logical_file_hashes(written_paths)
    if logical_file_hashes:
        manifest["logical_data_hashes"] = logical_file_hashes

    # Enhanced reproducibility fields
    if qc_config is not None:
        try:
            manifest["qc_config"] = qc_config.to_dict()
            manifest["qc_config_hash"] = qc_config.compute_hash()[:16]
        except (AttributeError, TypeError):
            logger.warning(
                "Failed to serialise qc_config for export manifest",
                exc_info=True,
            )

    if segment_defs is not None:
        def _segment_manifest_entry(segment: Any) -> dict[str, Any]:
            if isinstance(segment, dict):
                name = (
                    segment.get("name")
                    or segment.get("segment_name")
                    or str(segment)
                )
                start = segment.get("start_sec")
                stop = (
                    segment.get("stop_sec")
                    if "stop_sec" in segment
                    else segment.get("end_sec")
                )
                duration = segment.get("duration_sec")
                source = segment.get("source")
            else:
                name = getattr(segment, "name", str(segment))
                start = getattr(segment, "start_sec", None)
                stop = getattr(segment, "stop_sec", None)
                duration = getattr(segment, "duration_sec", None)
                source = getattr(segment, "source", None)
            return {
                "name": name,
                "start_sec": start,
                "stop_sec": stop,
                "duration_sec": duration,
                "source": source,
            }

        manifest["segment_definitions"] = [
            _segment_manifest_entry(segment) for segment in segment_defs
        ]

    if provenance_record is not None:
        manifest["provenance"] = provenance_record.to_dict()

    return manifest


def write_export_manifest(
    manifest: dict[str, Any],
    base_path: str | Path,
) -> str:
    """Write the manifest dict next to *base_path*.

    If *base_path* already ends with ``.manifest.json``,
    ``_manifest.json``, or is named ``export_manifest.json``, it is used
    as-is; otherwise a ``_manifest.json`` suffix is appended to the stem.

    Returns the path to the written manifest file.
    """
    base = Path(base_path)
    if (
        base.name == "export_manifest.json"
        or base.name.endswith((".manifest.json", "_manifest.json"))
    ):
        manifest_path = base
    else:
        manifest_path = base.parent / f"{base.stem}_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_text_write(
        manifest_path,
        lambda handle: json.dump(
            manifest,
            handle,
            indent=2,
            default=str,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logger.info("Wrote export manifest to %s", manifest_path)
    return str(manifest_path)


# ------------------------------------------------------------------
# Session export payload builders (spec Section 2)
# ------------------------------------------------------------------


def build_session_export_payload(
    session_key: str,
    segment_results: list[HeterogeneousSegmentResult],
    session_identity: dict[str, Any],
    signals: dict[str, SignalSeries],
    config: SegmentConfig | None = None,
    include_raw_features: bool = False,
    export_parameters: set[str] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    detection_profile_info: dict[str, dict[str, Any]] | None = None,
    float_precision: int | None = None,
    segment_defs: list[SegmentDef] | None = None,
    segment_source_config: Any | None = None,
    user_exclusion_regions: list[Any] | dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Build a complete export payload for one session.

    Returns the standard payload shape::

        {
          "session_key": "participant|timestamp",
          "status": "ok",
          "row": { ... wide_export_columns ... },
          "warnings": [],
          "errors": []
        }
    """
    warnings: list[str] = []
    errors: list[str] = []

    try:
        effective_identity = dict(session_identity or {})
        # The explicit payload key is authoritative for this export scope.
        # Callers often pass identity metadata assembled before the current
        # session key is assigned, so always inject it into the copy used for
        # row construction.
        effective_identity["session_key"] = str(session_key)
        if segment_results:
            results_hash = segment_results_fingerprint(segment_results)
            expected_results_hash = str(
                effective_identity.get("segment_results_hash", "") or ""
            ).strip()
            if expected_results_hash and expected_results_hash != results_hash:
                raise ValueError(
                    "Segment-results fingerprint mismatch before export: "
                    f"expected {expected_results_hash}, got {results_hash}."
                )
            result_scopes = {
                str(provenance_scope(signal) or "").strip()
                for signal in signals.values()
            }
            result_scopes.discard("")
            if len(result_scopes) > 1:
                raise ValueError(
                    "Export signals span multiple provenance scopes: "
                    f"{sorted(result_scopes)}"
                )
            if result_scopes:
                result_scope = next(iter(result_scopes))
                runtime_hash = diag.provenance.get_output_hash(
                    "segment_results",
                    SEGMENT_RESULTS_PROVENANCE_SIGNAL_ID,
                    scope=result_scope,
                )
                if runtime_hash is None:
                    raise ValueError(
                        "Scoped segment results have no runtime provenance "
                        f"anchor for recording {result_scope!r}. Recompute or "
                        "restore the validated segment results before export."
                    )
                diag.provenance.verify_input(
                    "export",
                    "segment_results",
                    SEGMENT_RESULTS_PROVENANCE_SIGNAL_ID,
                    segment_results_provenance_payload(segment_results),
                    scope=result_scope,
                    raise_on_mismatch=True,
                )
            diag.event(
                "export.segment_results_integrity",
                {
                    "session_key": str(session_key),
                    "segment_count": len(segment_results),
                    "segment_results_hash": results_hash,
                    "verified_against_expected": bool(expected_results_hash),
                },
                level="debug",
            )
        if include_raw_features:
            if config is None:
                raise ValueError(
                    "build_session_export_payload requires an explicit "
                    "SegmentConfig when include_raw_features=True. "
                    "Silent fallback to defaults is not allowed."
                )
            row = build_wide_format_row_with_raw(
                segment_results=segment_results,
                session_identity=effective_identity,
                signals=signals,
                segment_defs=segment_defs or [sr.segment_def for sr in segment_results],
                config=config,
                export_parameters=export_parameters,
                signal_review=signal_review,
                segment_signal_review=segment_signal_review,
                signal_export_parameters=signal_export_parameters,
                detection_profile_info=detection_profile_info,
                segment_source_config=segment_source_config,
                user_exclusion_regions=user_exclusion_regions,
            )
        else:
            row = build_wide_format_row(
                segment_results=segment_results,
                session_identity=effective_identity,
                signals=signals,
                export_parameters=export_parameters,
                signal_review=signal_review,
                segment_signal_review=segment_signal_review,
                signal_export_parameters=signal_export_parameters,
                detection_profile_info=detection_profile_info,
                segment_source_config=segment_source_config,
            )

        # Apply per-metric precision formatting
        row = _apply_metric_precision(row, float_precision)

        # Strip lineage columns
        row = strip_lineage_columns(row)

        return {
            "session_key": session_key,
            "status": "ok",
            "row": row,
            "warnings": warnings,
            "errors": errors,
        }
    except Exception as exc:
        logger.error("Export payload failed for %s: %s", session_key, exc)
        issue = {
            "severity": "error",
            "category": "export_payload",
            "session_key": session_key,
            "message": (
                "Session export payload could not be built; no sentinel data "
                f"row was produced: {exc}"
            ),
        }
        return {
            "session_key": session_key,
            "status": "export_error",
            "row": {},
            "warnings": warnings,
            "errors": [str(exc)],
            "issues": [issue],
        }


def build_session_export_payload_for_signal_collection(
    session_key: str,
    signals: dict[str, SignalSeries],
    segment_defs: list[SegmentDef],
    session_identity: dict[str, Any],
    config: SegmentConfig,
    include_raw_features: bool = False,
    export_parameters: set[str] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    detection_profile_info: dict[str, dict[str, Any]] | None = None,
    float_precision: int | None = None,
    segment_source_config: Any | None = None,
    qc_flags: dict[str, "np.ndarray"] | None = None,
    qc_check_masks: dict[str, dict[str, Any]] | None = None,
    user_exclusion_regions: list[Any] | dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Build export payload from native SignalSeries (heterogeneous path).

    Computes segment results first, then delegates to
    :func:`build_session_export_payload`.

    Parameters
    ----------
    qc_flags : dict[str, np.ndarray] | None
        Per-signal QC flag arrays.  Keys are signal IDs, values are
        boolean arrays where ``True`` = exclude.  When provided, flagged
        beats are excluded from segment statistics.
    user_exclusion_regions : list | dict | None
        Optional user-defined analysis exclusion regions. These are masked
        from metrics and reported as ``n_user_excluded``.
    """
    if config is None:
        raise ValueError(
            "build_session_export_payload_for_signal_collection requires an "
            "explicit SegmentConfig. Silent fallback to defaults is not allowed."
        )

    _src_delays = (
        dict(segment_source_config.source_delays)
        if segment_source_config is not None
        and getattr(segment_source_config, "source_delays", None)
        else None
    )
    segment_results = compute_heterogeneous_segment_results(
        signals=signals,
        segment_defs=segment_defs,
        config=config,
        qc_flags=qc_flags,
        qc_check_masks=qc_check_masks,
        source_delays=_src_delays,
        user_exclusion_regions=user_exclusion_regions,
    )

    return build_session_export_payload(
        session_key=session_key,
        segment_results=segment_results,
        session_identity=session_identity,
        signals=signals,
        config=config,
        include_raw_features=include_raw_features,
        export_parameters=export_parameters,
        signal_review=signal_review,
        segment_signal_review=segment_signal_review,
        signal_export_parameters=signal_export_parameters,
        detection_profile_info=detection_profile_info,
        float_precision=float_precision,
        segment_defs=segment_defs,
        segment_source_config=segment_source_config,
        user_exclusion_regions=user_exclusion_regions,
    )


def _apply_metric_precision(
    row: dict[str, Any],
    float_precision: int | None = None,
) -> dict[str, Any]:
    """Apply per-metric decimal precision to a wide-format row."""
    formatted: dict[str, Any] = {}
    for col, val in row.items():
        formatted[col] = format_float(
            val, column_name=col, float_precision=float_precision,
        )
    return formatted


def _normalise_wide_rows_for_export_hash(
    wide_rows: list[dict[str, Any]],
    float_precision: int | None = None,
    *,
    rows_already_formatted: bool = False,
) -> list[dict[str, Any]]:
    """Normalise wide rows the same way tabular exports serialise them."""
    formatted_rows = (
        [dict(row) for row in wide_rows]
        if rows_already_formatted
        else [
            _apply_metric_precision(row, float_precision)
            for row in wide_rows
        ]
    )

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in formatted_rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)

    normalised_rows: list[dict[str, Any]] = []
    for row in formatted_rows:
        normalised: dict[str, Any] = {}
        for key in fieldnames:
            value = row.get(key)
            normalised[key] = _canonical_export_cell_value(
                value,
                column_name=key,
            )
        normalised_rows.append(normalised)

    return normalised_rows


def _canonical_export_cell_value(
    value: Any,
    *,
    column_name: str | None = None,
) -> Any:
    """Return the format-independent logical representation of one cell.

    CSV readers return strings while XLSX/SPSS readers commonly infer numeric
    dtypes.  Hashing those Python types directly made the same table hash
    differently depending on append history.  The canonical representation is
    Numeric scalar types are normalised to Python floats so CSV/XLSX/SPSS type
    inference cannot change the hash. Every missing/non-finite value is the
    empty string and textual values retain their spreadsheet-safe spelling.
    """
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        missing = False
    if isinstance(missing, (bool, np.bool_)) and bool(missing):
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "True":
            return True
        if stripped == "False":
            return False
        # Canonicalise reader-produced numeric text while preserving IDs such
        # as "001". The same rule is applied to source strings, so hash values
        # remain independent of CSV/XLSX dtype inference.
        if column_name not in _IDENTITY_COLUMNS and re.fullmatch(
            r"[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?",
            stripped,
        ) and not re.fullmatch(r"[+-]?0\d+", stripped):
            try:
                return float(stripped)
            except ValueError:
                pass
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return _csv_safe(value)


def _canonical_export_cell_text(
    value: Any,
    *,
    column_name: str | None = None,
) -> str:
    """Return a comparison-safe text form of a canonical cell value."""
    canonical = _canonical_export_cell_value(value, column_name=column_name)
    return canonical if isinstance(canonical, str) else str(canonical)


def _compute_wide_rows_data_hash(
    wide_rows: list[dict[str, Any]],
    float_precision: int | None = None,
    *,
    rows_already_formatted: bool = False,
) -> str:
    """Compute the canonical export data hash for wide rows."""
    normalised_rows = _normalise_wide_rows_for_export_hash(
        wide_rows,
        float_precision=float_precision,
        rows_already_formatted=rows_already_formatted,
    )
    canonical = json.dumps(normalised_rows, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_export_rows_data_hash(
    rows: list[dict[str, Any]],
    float_precision: int | None = None,
) -> str:
    """Compute the canonical export data hash for tabular export rows."""
    return _compute_wide_rows_data_hash(rows, float_precision=float_precision)


def compute_serialized_export_rows_data_hash(
    rows: list[dict[str, Any]],
) -> str:
    """Hash rows that have already been formatted/read from an artifact."""
    return _compute_wide_rows_data_hash(
        rows,
        rows_already_formatted=True,
    )


def _compute_long_rows_data_hash(
    long_rows: list[dict[str, Any]],
    float_precision: int | None = None,
) -> str:
    """Compute the canonical export data hash for long-format rows."""
    return _compute_wide_rows_data_hash(
        long_rows,
        float_precision=float_precision,
    )


def _validated_heterogeneous_result_parts(
    result: HeterogeneousSegmentResult,
    *,
    context: str,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    seg = getattr(result, "segment_def", None)
    if seg is None:
        raise ValueError(f"{context}: segment result has no segment_def.")
    seg_name = str(getattr(seg, "name", "") or "").strip()
    if not seg_name:
        raise ValueError(f"{context}: segment result has a blank segment name.")
    signal_stats = getattr(result, "signal_stats", None)
    if not isinstance(signal_stats, dict):
        raise ValueError(
            f"{context}: segment {seg_name!r} signal_stats has type "
            f"{type(signal_stats).__name__}, expected dict."
        )
    _validate_signal_stats_for_export(
        signal_stats,
        context=f"{context}: segment {seg_name!r}",
    )
    return seg, signal_stats


def _validate_signal_stats_for_export(
    signal_stats: dict[Any, Any],
    *,
    context: str,
) -> None:
    for sig_id, stats in signal_stats.items():
        sig_id_text = str(sig_id).strip()
        if not sig_id_text:
            raise ValueError(
                f"{context} contains a blank signal id."
            )
        if ":" in sig_id_text and not sig_id_text.rsplit(":", 1)[1].strip():
            raise ValueError(
                f"{context}, signal {sig_id_text!r}: signal id has no "
                "channel name after ':', so export columns would be "
                "ambiguous."
            )
        if not isinstance(stats, dict):
            raise ValueError(
                f"{context}, signal {str(sig_id)!r} "
                f"stats has type {type(stats).__name__}, expected dict."
            )
        for stat_key in stats:
            if not str(stat_key).strip():
                raise ValueError(
                    f"{context}, signal {sig_id_text!r} contains a blank "
                    "stat key."
                )


def validate_heterogeneous_segment_results(
    segment_results: list[Any] | None,
    *,
    context: str,
) -> list[HeterogeneousSegmentResult]:
    """Validate live segment results before any current-session export writes."""
    if segment_results is None:
        return []
    if not isinstance(segment_results, list):
        raise ValueError(
            f"{context}: segment_results must be a list, got "
            f"{type(segment_results).__name__}."
        )
    validated: list[HeterogeneousSegmentResult] = []
    for index, result in enumerate(segment_results):
        if not isinstance(result, HeterogeneousSegmentResult):
            raise ValueError(
                f"{context}: unsupported segment result at index {index}: "
                f"{type(result).__name__}. Recompute segment results before "
                "exporting."
            )
        _validated_heterogeneous_result_parts(
            result,
            context=f"{context} result[{index}]",
        )
        validated.append(result)
    return validated


# ------------------------------------------------------------------
# CSV with schema headers (spec Section 10)
# ------------------------------------------------------------------


def export_csv_with_headers(
    wide_rows: list[dict[str, Any]],
    filepath: str | Path,
    delimiter: str = ",",
    float_precision: int | None = None,
    data_hash: str | None = None,
) -> None:
    """Write wide-format rows to CSV with schema version and data hash headers.

    Output format::

        # Schema_Version,<current schema version>
        # Data_Hash,a1b2c3d4e5f6g7h8
        participant_id,measurement_date,...
        ...data rows...
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if not wide_rows:
        raise ValueError("No rows to export — cannot write an empty CSV file.")
    _reject_error_or_blank_export_rows(wide_rows, context="Wide CSV export")

    formatted_rows: list[dict[str, Any]] = []
    for source_row in wide_rows:
        formatted = _apply_metric_precision(source_row, float_precision)
        formatted_rows.append({
            key: (
                ""
                if value is None or _is_nonfinite_numeric_scalar(value)
                else _csv_safe(value)
            )
            for key, value in formatted.items()
        })

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in formatted_rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)

    if data_hash is None:
        data_hash = _compute_wide_rows_data_hash(
            wide_rows,
            float_precision=float_precision,
        )

    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix="nova_",
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            # Schema header lines
            f.write(f"# Schema_Version{delimiter}{SCHEMA_VERSION}\n")
            f.write(f"# Data_Hash{delimiter}{data_hash}\n")
            # Literature references
            for _tag, citation in LITERATURE_REFERENCES:
                f.write(f"# Reference{delimiter}{citation}\n")

            writer = csv.DictWriter(
                f, fieldnames=fieldnames, delimiter=delimiter,
                extrasaction="ignore", quoting=csv.QUOTE_NONNUMERIC,
            )
            writer.writeheader()
            for row in formatted_rows:
                writer.writerow(row)

        _safe_replace(tmp_path, filepath)
        _record_export_file_integrity(
            filepath,
            data_hash=data_hash,
            row_count=len(formatted_rows),
            artifact_format="csv",
        )
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported %d rows to %s (schema %s)", len(formatted_rows), filepath, SCHEMA_VERSION)


# ------------------------------------------------------------------
# Long CSV export (spec Section 11)
# ------------------------------------------------------------------

def segment_results_to_long_rows(
    segment_results: list,  # list[SegmentResult] or list[HeterogeneousSegmentResult]
    signal_prefixes: list[str],
    float_precision: int | None = None,
    *,
    signal_aliases: dict[str, str] | None = None,
    session_identity: dict[str, Any] | None = None,
    source_delays: dict[str, float] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    export_parameters: set[str] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    raw_feature_signals: dict[str, SignalSeries] | None = None,
    raw_config: SegmentConfig | None = None,
) -> list[dict[str, Any]]:
    """Convert segment results to long-format row dicts."""
    from nova_research.segmenting.contracts import SegmentResult

    validated_results: list[Any] = []
    for index, result in enumerate(segment_results):
        if isinstance(result, (SegmentResult, HeterogeneousSegmentResult)):
            validated_results.append(result)
            continue
        raise ValueError(
            "Long export received an unsupported segment result at index "
            f"{index}: {type(result).__name__}. Recompute segment results "
            "before exporting."
        )

    hetero_results = [
        result
        for result in validated_results
        if isinstance(result, HeterogeneousSegmentResult)
    ]
    if signal_aliases is None:
        signal_aliases = _build_unique_alias_map({}, hetero_results)
    session_fingerprint = (
        _compute_fingerprint(hetero_results)
        if hetero_results and len(hetero_results) == len(validated_results)
        else None
    )

    rows: list[dict[str, Any]] = []
    for result in validated_results:
        if isinstance(result, SegmentResult):
            row = emit_long_csv_row(result, signal_prefixes, float_precision)
        elif isinstance(result, HeterogeneousSegmentResult):
            row = _hetero_to_long_row(
                result, signal_prefixes, float_precision,
                signal_aliases=signal_aliases,
                source_delays=source_delays,
                signal_review=signal_review,
                segment_signal_review=segment_signal_review,
                export_parameters=export_parameters,
                signal_export_parameters=signal_export_parameters,
                analysis_fingerprint=session_fingerprint,
            )

        if session_fingerprint is not None and "analysis_fingerprint" in row:
            row["analysis_fingerprint"] = session_fingerprint

        if session_identity:
            row_group = _export_recording_identity_key(session_identity)
            segment_id = str(row.get("segment_id", "") or "").strip()
            segment_name = str(row.get("segment_name", "") or "").strip()
            if not segment_id:
                raise ValueError(
                    "Long export requires a stable segment_id for row "
                    "identity."
                )
            segment_identity = json.dumps(
                {"id": segment_id, "name": segment_name},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            row = {
                **_session_identity_columns(
                    session_identity,
                    export_parameters if export_parameters is not None
                    else {"participant_id", "measurement_date", "measurement_id"},
                ),
                "row_group_unique": row_group,
                "row_key_unique": f"{row_group}|segment:{segment_identity}",
                **row,
            }
        rows.append(row)

    if raw_feature_signals is not None:
        if not raw_feature_signals or not session_identity or raw_config is None:
            raise ValueError(
                "Raw features require source signals, a recording identity and "
                "the segment settings. Refresh results and try again."
            )
        if len(hetero_results) != len(validated_results):
            raise ValueError("Raw features require native signal segment results.")
        _, raw_results = compute_raw_counterfactual_segment_results(
            raw_feature_signals,
            [result.segment_def for result in hetero_results],
            raw_config,
            source_delays=source_delays,
        )
        raw_rows = segment_results_to_long_rows(
            raw_results,
            signal_prefixes,
            float_precision,
            signal_aliases=signal_aliases,
            session_identity=session_identity,
            source_delays=source_delays,
            signal_review=signal_review,
            segment_signal_review=segment_signal_review,
            export_parameters=export_parameters,
            signal_export_parameters=signal_export_parameters,
        )
        # Carry one set of window bounds, review decisions and QC annotations.
        # There are no QC checks in the uncleaned comparison.
        raw_metrics = [
            {
                key: value
                for key, value in raw.items()
                if key == "row_key_unique" or (
                    key not in _LONG_STRUCTURAL_EXACT_KEYS
                    and key not in LONG_QC_COLS
                    and not key.endswith((*_LONG_TIMING_SUFFIXES, "_review_status"))
                )
            }
            for raw in raw_rows
        ]
        return merge_clean_and_raw_export_rows(rows, raw_metrics)
    return rows


def long_rows_to_dataframe(
    long_rows: list[dict[str, Any]],
    precision: int | None = None,
    *,
    spreadsheet_safe: bool = False,
) -> pd.DataFrame:
    """Convert prebuilt long-format rows to a DataFrame."""
    if long_rows:
        _reject_error_or_blank_export_rows(
            long_rows,
            context="Long dataframe export",
        )
    processed = [
        _prepare_row(r, precision, spreadsheet_safe=spreadsheet_safe)
        for r in long_rows
    ]
    return pd.DataFrame(processed)


def export_long_rows_html(
    long_rows: list[dict[str, Any]],
    filepath: str | Path,
    *,
    float_precision: int | None = None,
) -> None:
    """Write prebuilt long-format rows as a standalone HTML table."""
    filepath = Path(filepath)
    df = long_rows_to_dataframe(
        long_rows,
        precision=float_precision,
        spreadsheet_safe=True,
    )
    if df.empty:
        logger.warning(
            "No exportable long-format rows found for HTML export to %s",
            filepath,
        )
        return

    def _writer(handle: Any) -> None:
        handle.write("<!doctype html>\n<html><head><meta charset=\"utf-8\">\n")
        handle.write("<title>Physiogazing long-format export</title>\n")
        handle.write(
            "<style>body{font-family:system-ui,sans-serif;margin:24px;}"
            "table{border-collapse:collapse;width:100%;font-size:12px;}"
            "th,td{border:1px solid #ccc;padding:4px 6px;text-align:left;}"
            "th{background:#f3f3f3;position:sticky;top:0;}</style>\n"
        )
        handle.write("</head><body>\n")
        handle.write("<h1>Physiogazing long-format export</h1>\n")
        handle.write(df.to_html(index=False, escape=True))
        handle.write("\n</body></html>\n")

    _atomic_text_write(filepath, _writer, encoding="utf-8")
    logger.info("Exported %d long-format HTML rows to %s", len(df.index), filepath)


def export_long_rows_markdown(
    long_rows: list[dict[str, Any]],
    filepath: str | Path,
    *,
    float_precision: int | None = None,
) -> None:
    """Write prebuilt long-format rows as a Markdown table."""
    filepath = Path(filepath)
    df = long_rows_to_dataframe(
        long_rows,
        precision=float_precision,
        spreadsheet_safe=True,
    )
    if df.empty:
        logger.warning(
            "No exportable long-format rows found for Markdown export to %s",
            filepath,
        )
        return

    columns = [str(column) for column in df.columns]

    def _markdown_cell(value: Any) -> str:
        if value is None:
            text = ""
        else:
            missing = pd.isna(value)
            if isinstance(missing, (bool, np.bool_)) and bool(missing):
                text = ""
            else:
                text = str(value)
        return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    def _writer(handle: Any) -> None:
        handle.write("# Physiogazing long-format export\n\n")
        handle.write("| " + " | ".join(_markdown_cell(col) for col in columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in df.itertuples(index=False, name=None):
            handle.write(
                "| " + " | ".join(_markdown_cell(value) for value in row) + " |\n"
            )

    _atomic_text_write(filepath, _writer, encoding="utf-8")
    logger.info("Exported %d long-format Markdown rows to %s", len(df.index), filepath)


def export_long_rows(
    long_rows: list[dict[str, Any]],
    filepath: str | Path,
    *,
    signal_prefixes: list[str],
    delimiter: str = ",",
    float_precision: int | None = None,
    data_hash: str | None = None,
    selected_columns_only: bool = False,
) -> None:
    """Write prebuilt long-format rows to CSV with canonical headers."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    if long_rows:
        _reject_error_or_blank_export_rows(long_rows, context="Long CSV export")
    rows = [
        _prepare_row(r, float_precision, spreadsheet_safe=True)
        for r in long_rows
    ]
    if not rows:
        logger.warning(
            "No exportable long-format rows found for export to %s",
            filepath,
        )
        return

    identity_cols = [
        col for col in (
            "participant_id",
            "measurement_date",
            "measurement_id",
            "row_group_unique",
            "row_key_unique",
        )
        if any(col in row for row in rows)
    ]
    # The canonical BPV/PRV header blocks are deliberately not requested: they
    # spell the metric names differently from the keys `_hetero_to_long_row`
    # produces (upper-cased prefix / `PRV_` prefix stripped upstream), so they
    # can never be populated and would emit permanently empty columns next to
    # the real values. The append pass below supplies those columns instead.
    header = identity_cols + build_long_csv_header(signal_prefixes)
    for row in rows:
        for key in row:
            if key not in header:
                header.append(key)

    # A canonical header column that no row can ever populate while a
    # sibling key differing only in case is written next to it means the
    # export would carry a permanently empty column beside the real values.
    # Refuse rather than ship the duplicated, half-blank spreadsheet.
    written_keys = {str(key) for row in rows for key in row}
    sibling_by_case: dict[str, str] = {}
    for key in sorted(written_keys):
        sibling_by_case.setdefault(key.lower(), key)
    case_collisions = [
        (col, sibling_by_case[col.lower()])
        for col in header
        if col not in written_keys and col.lower() in sibling_by_case
    ]
    if case_collisions:
        detail = ", ".join(
            f"{col!r} (written as {written!r})" for col, written in case_collisions
        )
        raise ValueError(
            f"Long CSV header advertises {len(case_collisions)} column(s) that "
            f"no row can populate because the written key differs only in "
            f"case: {detail}. Physiogazing will not emit permanently empty "
            f"columns beside the real values."
        )

    # The standalone long CSV retains its fixed schema. In the export dialog,
    # CSV must carry the same selected columns as the preview and workbook.
    if selected_columns_only:
        header = [column for column in header if column in written_keys]

    serializable_rows: list[dict[str, Any]] = []
    for row in rows:
        safe_row: dict[str, Any] = {}
        for col in header:
            value = row.get(col, "")
            try:
                missing = pd.isna(value)
            except (TypeError, ValueError):
                missing = False
            safe_row[col] = (
                ""
                if isinstance(missing, (bool, np.bool_)) and bool(missing)
                else value
            )
        serializable_rows.append(safe_row)

    if data_hash is None:
        data_hash = compute_serialized_export_rows_data_hash(
            serializable_rows,
        )

    fd, tmp_path = tempfile.mkstemp(
        dir=str(filepath.parent), suffix=".tmp", prefix="nova_",
    )
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
            f.write(f"# Schema_Version{delimiter}{SCHEMA_VERSION}\n")
            f.write(f"# Data_Hash{delimiter}{data_hash}\n")
            for _tag, citation in LITERATURE_REFERENCES:
                f.write(f"# Reference{delimiter}{citation}\n")

            writer = csv.DictWriter(
                f, fieldnames=header, delimiter=delimiter,
                extrasaction="ignore", quoting=csv.QUOTE_NONNUMERIC,
            )
            writer.writeheader()
            for safe_row in serializable_rows:
                writer.writerow(safe_row)

        _safe_replace(tmp_path, filepath)
        _record_export_file_integrity(
            filepath,
            data_hash=data_hash,
            row_count=len(rows),
            artifact_format="csv",
        )
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported %d long-format rows to %s", len(rows), filepath)


def export_long_csv(
    segment_results: list,  # list[SegmentResult] or list[HeterogeneousSegmentResult]
    filepath: str | Path,
    signal_prefixes: list[str],
    delimiter: str = ",",
    float_precision: int | None = None,
    *,
    signal_aliases: dict[str, str] | None = None,
    session_identity: dict[str, Any] | None = None,
    source_delays: dict[str, float] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    export_parameters: set[str] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
) -> None:
    """Write segment results in long CSV format (one row per segment).

    Parameters
    ----------
    segment_results : list
        Analysis results, one per segment.
    filepath : str | Path
        Output file path.
    signal_prefixes : list[str]
        Ordered signal name prefixes.
    delimiter : str
        CSV delimiter.
    float_precision : int | None
        Study-wide float precision override.
    source_delays : dict[str, float] | None
        Per-source timing delays.  When provided, per-signal effective
        boundary columns are emitted in the long CSV.
    """
    rows = segment_results_to_long_rows(
        segment_results,
        signal_prefixes,
        float_precision=float_precision,
        signal_aliases=signal_aliases,
        session_identity=session_identity,
        source_delays=source_delays,
        signal_review=signal_review,
        segment_signal_review=segment_signal_review,
        export_parameters=export_parameters,
        signal_export_parameters=signal_export_parameters,
    )
    export_long_rows(
        rows,
        filepath,
        signal_prefixes=signal_prefixes,
        delimiter=delimiter,
        float_precision=float_precision,
    )


def _hetero_to_long_row(
    result: HeterogeneousSegmentResult,
    signal_prefixes: list[str],
    float_precision: int | None,
    source_delays: dict[str, float] | None = None,
    signal_review: dict[str, str] | None = None,
    segment_signal_review: dict[str, dict[str, dict[str, Any]]] | None = None,
    export_parameters: set[str] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    analysis_fingerprint: str | None = None,
    signal_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a HeterogeneousSegmentResult to a long-CSV row dict.

    When *source_delays* is provided, emits per-signal shifted boundaries
    alongside the reference boundaries (per spec Section 9.2).
    """
    seg, signal_stats = _validated_heterogeneous_result_parts(
        result,
        context="Long export",
    )
    row: dict[str, Any] = {
        "segment_id": str(getattr(seg, "id", "") or "").strip(),
        "segment_name": seg.name,
        "start_sec": format_float(seg.start_sec, "start_sec", float_precision=float_precision),
        "stop_sec": format_float(seg.stop_sec, "stop_sec", float_precision=float_precision),
        "duration_sec": format_float(seg.duration_sec, "duration_sec", float_precision=float_precision),
    }
    if not row["segment_id"]:
        raise ValueError(
            f"Long export segment {seg.name!r} has no stable segment_id."
        )

    # Build reverse lookup: prefix → actual signal_stats key.
    # signal_stats keys may be raw signal IDs (e.g. "basic:reSYS(mmHg)")
    # while signal_prefixes are aliases (e.g. "sbp").
    _prefix_to_key: dict[str, str] = {}
    unique_prefix_map = (
        signal_aliases if signal_aliases is not None else _build_unique_alias_map({}, [result])
    )
    raw_alias_groups: dict[str, list[str]] = {}
    safe_alias_groups: dict[str, list[str]] = {}
    for raw_key in signal_stats:
        key = str(raw_key)
        raw_tail = key.split(":", 1)[-1] if ":" in key else key
        raw_tail_base = raw_tail.split("(", 1)[0].strip()
        safe_tail = _sanitise_column_name(raw_tail)
        safe_tail_base = _sanitise_column_name(raw_tail_base) if raw_tail_base else ""
        raw_alias = _signal_alias(key, {})
        safe_alias = _sanitise_column_name(raw_alias)
        raw_alias_groups.setdefault(raw_tail, []).append(key)
        if raw_tail_base:
            raw_alias_groups.setdefault(raw_tail_base, []).append(key)
        raw_alias_groups.setdefault(raw_alias, []).append(key)
        safe_alias_groups.setdefault(safe_tail, []).append(key)
        if safe_tail_base:
            safe_alias_groups.setdefault(safe_tail_base, []).append(key)
        safe_alias_groups.setdefault(safe_alias, []).append(key)
        unique_prefix = unique_prefix_map.get(key)
        if unique_prefix:
            _prefix_to_key[unique_prefix] = key
        _prefix_to_key[key] = key  # also allow direct signal-id prefixes
    for alias, keys in raw_alias_groups.items():
        if len(keys) == 1:
            _prefix_to_key.setdefault(alias, keys[0])
    for alias, keys in safe_alias_groups.items():
        if len(keys) == 1:
            _prefix_to_key.setdefault(alias, keys[0])
    # A signal can be absent in an individual segment but still have a
    # reserved column in the session. Its metrics must stay empty there.
    _prefix_to_key.update({alias: key for key, alias in unique_prefix_map.items()})

    def _want(key: str) -> bool:
        return export_parameters is None or key in export_parameters

    def _status_for_signal(signal_id: str) -> str | None:
        if signal_review is None and segment_signal_review is None:
            return None
        return effective_segment_signal_status(
            segment_signal_reviews=segment_signal_review,
            segment_id=str(getattr(seg, "id", "") or ""),
            signal_id=signal_id,
            signal_review=signal_review,
        )

    metadata = result.metadata if isinstance(result.metadata, dict) else {}
    qc_group_counts = metadata.get("qc_group_counts")
    if isinstance(qc_group_counts, dict):
        for col in LONG_QC_COLS:
            if _want(col):
                row[col] = int(qc_group_counts.get(col, 0) or 0)

    def _actual_key_for_prefix(prefix: str) -> str:
        actual_key = _prefix_to_key.get(prefix)
        if actual_key is None:
            known = ", ".join(sorted(_prefix_to_key)) or "none"
            raise ValueError(
                "Long export signal prefix "
                f"{prefix!r} does not map to any signal_stats key for "
                f"segment {str(getattr(seg, 'name', '') or '')!r}. "
                f"Known prefixes: {known}."
            )
        return actual_key

    def _exportable_stats_for_signal(signal_id: str) -> dict[str, Any]:
        stats = signal_stats.get(signal_id, {})
        status = _status_for_signal(signal_id)
        if status is not None and not segment_signal_is_exportable(status):
            return {}
        return stats

    # Compute the reference from the exported signals. The cached reference
    # can belong to a signal removed by selection or by a later review.
    available_stats = {
        key: stats
        for key in map(_actual_key_for_prefix, signal_prefixes)
        if (stats := _exportable_stats_for_signal(key))
    }
    reference_signal_id = min(
        available_stats,
        key=lambda key: (-int(available_stats[key].get("n_total") or 0), key),
        default=None,
    )
    reference_stats = available_stats.get(reference_signal_id, {})
    dominant_counts = {
        key: int(reference_stats.get(key) or 0)
        for key in ("n_total", "n_valid", "n_excluded", "n_missing_anchor", "n_user_excluded")
    }

    for prefix in signal_prefixes:
        actual_key = _actual_key_for_prefix(prefix)
        stats = _exportable_stats_for_signal(actual_key)
        status = _status_for_signal(actual_key)
        if status is not None and _want("segment_review_status"):
            row[f"{prefix}_review_status"] = status

        # Per-signal shifted boundaries when source_delays are active
        if source_delays and ":" in actual_key:
            from nova_services.segment_source import shift_segment_for_source, source_delay_seconds

            _src_tag = actual_key.split(":", 1)[0]
            _delay = source_delay_seconds(source_delays.get(_src_tag, 0.0))
            if _delay:
                shifted = shift_segment_for_source(seg, _src_tag, source_delays)
                row[f"{prefix}_effective_start_sec"] = format_float(
                    shifted.start_sec if shifted else None, "start_sec", float_precision=float_precision,
                )
                row[f"{prefix}_effective_stop_sec"] = format_float(
                    shifted.stop_sec if shifted else None, "stop_sec", float_precision=float_precision,
                )
                row[f"{prefix}_segment_delay_sec"] = format_float(
                    _delay, "segment_delay_sec", float_precision=float_precision,
                )

        selected = _resolve_signal_export_parameter_set(actual_key, signal_export_parameters)
        if selected is None:
            selected = export_parameters
        for key in _selected_signal_metrics(stats, selected, long=True):
            col = f"{prefix}_{key}"
            if key in _STAT_KEYS and key.startswith("n_"):
                row[col] = stats.get(key, "")
            else:
                row[col] = format_float(stats.get(key), col, float_precision=float_precision)

    if _want("n_total"):
        row["n_total"] = dominant_counts["n_total"]
    if _want("n_valid"):
        row["n_valid"] = dominant_counts["n_valid"]
    if _want("n_excluded"):
        row["n_excluded"] = dominant_counts["n_excluded"]
    if _want("n_missing_anchor"):
        row["n_missing_anchor"] = dominant_counts["n_missing_anchor"]
    if _want("n_user_excluded"):
        row["n_user_excluded"] = dominant_counts.get("n_user_excluded", 0)

    nt = dominant_counts["n_total"]
    for pct_key in ("pct_valid", "pct_excluded", "pct_missing_anchor"):
        if _want(pct_key):
            count = dominant_counts[pct_key.replace("pct_", "n_")]
            value = count / nt * 100 if nt > 0 else float("nan")
            row[pct_key] = format_float(value, pct_key, float_precision=float_precision)

    complete_case_status = metadata.get("complete_case_counts_status")
    for col in ["n_rows_missing_any", "n_rows_complete_case"]:
        if _want(col):
            if complete_case_status == "unavailable_heterogeneous_native_axes":
                row[col] = float("nan")
            else:
                row.setdefault(col, 0)

    # Analysis metadata
    row["analysis_mode"] = result.metadata.get("analysis_mode", "inferential")
    row["analysis_fingerprint"] = analysis_fingerprint or _compute_fingerprint([result])
    interpretation_notes: list[str] = []
    if "recording_intervals_detected" in reference_stats:
        from nova_services.tier1_annotations import coverage_text

        interpretation_notes.append(
            f"{reference_signal_id} · {coverage_text(reference_stats)} across the recording. "
            "Segment counts describe the resulting series."
        )
    for channel, channel_stats in available_stats.items():
        if channel_stats.get("recording_interval_review"):
            interpretation_notes.append(
                f"Review {channel} ({channel_stats['recording_interval_review']})."
            )
    if reference_signal_id is not None and (
        len(signal_stats) > 1
        or reference_signal_id != metadata.get("segment_count_reference_signal_id", reference_signal_id)
    ):
        interpretation_notes.append(
            "Segment-level n_total/n_valid/exclusion fields use reference "
            f"signal {reference_signal_id!r}, selected by largest n_total "
            "then lexical signal ID; they are not cross-signal row counts."
        )
    if complete_case_status == "unavailable_heterogeneous_native_axes":
        interpretation_notes.append(
            "Complete-case row counts are unavailable because signals retain "
            "heterogeneous native time axes."
        )
    if metadata.get("qc_group_counts_status") == "qc_check_masks_unavailable":
        interpretation_notes.append(
            "Retained QC count columns are zero because QC check masks were "
            "not available for this segment result."
        )
    row["interpretation_notes"] = (
        " ".join(interpretation_notes) if interpretation_notes else "none"
    )

    return row


# ------------------------------------------------------------------
# Enhanced export manifest (spec Section 24)
# ------------------------------------------------------------------


def build_enhanced_export_manifest(
    *,
    written_paths: list[str],
    extra_artifacts: list[dict[str, str]] | None = None,
    wide_rows: list[dict[str, Any]] | None = None,
    long_rows: list[dict[str, Any]] | None = None,
    session_keys: list[str] | None = None,
    failed_session_keys: list[str] | None = None,
    export_options: dict[str, Any] | None = None,
    data_hash: str | None = None,
    analysis_fingerprint: str | None = None,
    segment_source_mode: str | None = None,
    validation_summary: dict[str, Any] | None = None,
    validation_errors: list[str] | None = None,
    validation_warnings: list[str] | None = None,
    validation_issue_details: list[dict[str, Any]] | None = None,
    qc_summary: dict[str, Any] | None = None,
    export_gate: dict[str, Any] | None = None,
    settings_snapshot: dict[str, Any] | None = None,
    qc_config: Any | None = None,
    segment_config: Any | None = None,
    segment_defs: Any | None = None,
    override_map: dict[str, Any] | None = None,
    review_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an enhanced export manifest per spec Section 24.

    Includes the fields required by the export contract for artifact auditing
    and replay support. Their presence does not establish exact reproducibility.
    """
    import datetime
    import platform
    import sys

    # Compute data hash if not provided
    if data_hash is None and wide_rows:
        data_hash = _compute_wide_rows_data_hash(
            wide_rows,
            float_precision=(export_options or {}).get("float_precision"),
        )
    if data_hash is None and long_rows:
        data_hash = _compute_long_rows_data_hash(
            long_rows,
            float_precision=(export_options or {}).get("float_precision"),
        )

    # Recorded library versions for environment comparison.
    lib_versions: dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("numpy", "pandas", "scipy", "PySide6", "openpyxl",
                "pyreadstat", "neurokit2"):
        try:
            mod = importlib.import_module(pkg)
            lib_versions[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            lib_versions[pkg] = "NOT_INSTALLED"
    lib_versions["schema_version"] = SCHEMA_VERSION

    # Nova version
    nova_version = "unknown"
    try:
        from nova_services import __version__
        nova_version = __version__
    except ImportError:
        nova_version = "NOT_INSTALLED"

    # Settings hash
    settings_hash = None
    if settings_snapshot:
        canonical_settings = json.dumps(settings_snapshot, sort_keys=True, default=str)
        settings_hash = hashlib.sha256(canonical_settings.encode("utf-8")).hexdigest()[:16]

    # Override map hash
    override_map_hash = None
    if override_map:
        canonical_override = json.dumps(override_map, sort_keys=True, default=str)
        override_map_hash = hashlib.sha256(canonical_override.encode("utf-8")).hexdigest()[:16]

    opts = _json_safe_options(dict(export_options or {}))
    opts.pop("path", None)

    # Build artifacts list
    artifacts: list[dict[str, str]] = []
    for p in written_paths:
        path_obj = Path(p)
        ext = path_obj.suffix.lstrip(".")
        if path_obj.suffix == ".csv" and path_obj.stem.endswith("_long"):
            fmt = "long_csv"
        else:
            fmt = ext if ext else "unknown"
        artifacts.append({"path": Path(p).name, "format": fmt})
    artifacts.extend(extra_artifacts or [])

    analysis_mode = getattr(segment_config, "analysis_mode", "inferential")

    issue_details = normalise_export_issue_list(validation_issue_details)
    warning_lines = list(validation_warnings or [])
    if not warning_lines and issue_details:
        warning_lines = [
            line for line in (format_export_issue(issue) for issue in issue_details) if line
        ]
    enriched_validation_summary = enrich_validation_summary(
        validation_summary,
        written_paths=written_paths,
        validation_issue_details=validation_issue_details,
    )
    segment_processing_scope = None
    if isinstance(settings_snapshot, dict):
        candidate_scope = settings_snapshot.get("segment_processing_scope")
        if isinstance(candidate_scope, dict):
            segment_processing_scope = candidate_scope
    if segment_processing_scope is None and isinstance(review_artifacts, dict):
        candidate_scope = review_artifacts.get("segment_processing_scope")
        if isinstance(candidate_scope, dict):
            segment_processing_scope = candidate_scope

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "nova_version": nova_version,
        "segment_schema_version": SCHEMA_VERSION,
        "row_identity_schema": ROW_IDENTITY_SCHEMA,
        "identity_migration": (
            "Schema 3.0.0 row keys are incompatible with legacy plaintext "
            "keys; append/update requires a new target or explicit migration."
        ),
        "analysis_mode": analysis_mode,
        "replay_mode": False,
        "override_mode": None,
        "settings_hash": settings_hash,
        "override_map_hash": override_map_hash,
        "settings_snapshot": settings_snapshot,
        "state_fingerprint": analysis_fingerprint,
        "libraries_used": lib_versions,
        "computation_profile": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "data_hash": data_hash or "N/A",
        "data_hash_scope": "canonical_export_rows",
        "included_session_keys": session_keys or [],
        "failed_session_keys": failed_session_keys or [],
        "segment_source_mode": segment_source_mode,
        "validation_summary": enriched_validation_summary,
        "format_outcomes": list(enriched_validation_summary.get("format_outcomes", [])),
        "qc_summary": qc_summary or {},
        "segment_processing_scope": segment_processing_scope or {},
        "validation_errors": validation_errors or [],
        "validation_warnings": warning_lines,
        "validation_issue_details": issue_details,
        "override_map": override_map,
        "override_summary": None,
        "ica_diagnostic_evidence_preflight": None,
        "review_artifacts": review_artifacts or {},
        "artifact_warnings": [],
        "export_gate": export_gate or {"blocked": False, "blocking_errors": []},
        "artifacts": artifacts,
        # Core manifest contract consumed by the UI, prompt builder, and tests
        "export_options": opts,
        "session_count": len(session_keys) if session_keys else None,
        "row_count": len(wide_rows) if wide_rows else (len(long_rows) if long_rows else 0),
        "written_files": written_paths,
    }

    file_hashes = _compute_file_hashes(written_paths)
    if file_hashes:
        manifest["file_hashes"] = file_hashes
    logical_file_hashes = _compute_logical_file_hashes(written_paths)
    if logical_file_hashes:
        manifest["logical_data_hashes"] = logical_file_hashes

    if qc_config is not None:
        try:
            manifest["qc_config"] = qc_config.to_dict()
            manifest["qc_config_hash"] = qc_config.compute_hash()[:16]
        except (AttributeError, TypeError, ValueError):
            logger.warning(
                "Failed to serialise qc_config for enhanced export manifest",
                exc_info=True,
            )

    if segment_config is not None:
        try:
            manifest["segment_config"] = segment_config.to_dict()
            manifest["segment_config_hash"] = segment_config.compute_hash()[:16]
        except (AttributeError, TypeError, ValueError):
            logger.warning(
                "Failed to serialise segment_config for enhanced export manifest",
                exc_info=True,
            )

    if segment_defs is not None:
        manifest["segment_definitions"] = _serialise_segment_definition_value(
            segment_defs
        )

    return manifest


# ------------------------------------------------------------------
# Blocked export artifacts (spec Section 27)
# ------------------------------------------------------------------


def write_blocked_export_artifacts(
    filepath: str | Path,
    wide_rows: list[dict[str, Any]],
    export_report: dict[str, Any],
    delimiter: str = ",",
) -> list[str]:
    """Write diagnostic artifacts for a blocked export.

    NOT written: canonical CSV, manifest, run bundle.
    MAY be written:
      - ``<stem>__CORRUPTED_BLOCKED.csv``
      - ``<stem>__FAILED_EXPORT_REPORT.json``

    Returns list of written file paths.
    """
    filepath = Path(filepath)
    written: list[str] = []

    # Blocked CSV
    blocked_csv = filepath.parent / f"{filepath.stem}__CORRUPTED_BLOCKED.csv"
    try:
        if wide_rows:
            # Compute union of all keys to handle heterogeneous schemas
            seen: set[str] = set()
            fieldnames: list[str] = []
            for wr in wide_rows:
                for k in wr:
                    if k not in seen:
                        fieldnames.append(k)
                        seen.add(k)

            def _write_blocked_csv(handle: Any) -> None:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=fieldnames,
                    delimiter=delimiter,
                    extrasaction="ignore",
                    quoting=csv.QUOTE_NONNUMERIC,
                )
                writer.writeheader()
                for row in wide_rows:
                    safe_row = {}
                    for k in fieldnames:
                        v = row.get(k, "")
                        if v is None or _is_nonfinite_numeric_scalar(v):
                            safe_row[k] = ""
                        else:
                            safe_row[k] = _csv_safe(v)
                    writer.writerow(safe_row)

            _atomic_text_write(
                blocked_csv,
                _write_blocked_csv,
                encoding="utf-8-sig",
                newline="",
            )
            written.append(str(blocked_csv))
            logger.info("Wrote blocked diagnostic CSV: %s", blocked_csv)
    except (OSError, PermissionError, ValueError) as exc:
        logger.error("Failed to write blocked CSV: %s", exc)

    # Failed export report
    report_path = filepath.parent / f"{filepath.stem}__FAILED_EXPORT_REPORT.json"
    try:
        _atomic_text_write(
            report_path,
            lambda handle: json.dump(
                export_report,
                handle,
                indent=2,
                default=str,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        written.append(str(report_path))
        logger.info("Wrote failed export report: %s", report_path)
    except (OSError, PermissionError, ValueError) as exc:
        logger.error("Failed to write export report: %s", exc)

    return written


def write_issue_export_artifacts(
    filepath: str | Path,
    export_report: dict[str, Any],
    *,
    wide_rows: list[dict[str, Any]] | None = None,
    delimiter: str = ",",
) -> list[str]:
    """Write issue-only export artifacts without labeling the export as blocked.

    MAY be written:
      - ``<stem>__ISSUES_ONLY.csv`` when explicit issue rows are provided
      - ``<stem>__EXPORT_ISSUES_REPORT.json`` always
    """
    filepath = Path(filepath)
    written: list[str] = []

    issue_csv = filepath.parent / f"{filepath.stem}__ISSUES_ONLY.csv"
    try:
        rows = list(wide_rows or [])
        if rows:
            seen: set[str] = set()
            fieldnames: list[str] = []
            for row in rows:
                for key in row:
                    if key not in seen:
                        fieldnames.append(key)
                        seen.add(key)
            def _write_issue_csv(handle: Any) -> None:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=fieldnames,
                    delimiter=delimiter,
                    extrasaction="ignore",
                    quoting=csv.QUOTE_NONNUMERIC,
                )
                writer.writeheader()
                for row in rows:
                    safe_row = {}
                    for key in fieldnames:
                        value = row.get(key, "")
                        if value is None or _is_nonfinite_numeric_scalar(value):
                            safe_row[key] = ""
                        else:
                            safe_row[key] = _csv_safe(value)
                    writer.writerow(safe_row)

            _atomic_text_write(
                issue_csv,
                _write_issue_csv,
                encoding="utf-8-sig",
                newline="",
            )
            written.append(str(issue_csv))
            logger.info("Wrote issue-only diagnostic CSV: %s", issue_csv)
    except (OSError, PermissionError, ValueError) as exc:
        logger.error("Failed to write issue-only CSV: %s", exc)

    report_path = filepath.parent / f"{filepath.stem}__EXPORT_ISSUES_REPORT.json"
    try:
        enriched_validation_summary = enrich_validation_summary(
            export_report.get("validation_summary"),
            validation_issue_details=export_report.get("validation_issue_details"),
            replacement_artifact_paths=list(written) + [str(report_path)],
        )
        export_report["validation_summary"] = enriched_validation_summary
        export_report["format_outcomes"] = list(
            enriched_validation_summary.get("format_outcomes", [])
        )
        _atomic_text_write(
            report_path,
            lambda handle: json.dump(
                export_report,
                handle,
                indent=2,
                default=str,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        written.append(str(report_path))
        logger.info("Wrote export issues report: %s", report_path)
    except (OSError, PermissionError, ValueError) as exc:
        logger.error("Failed to write export issues report: %s", exc)

    return written


# ------------------------------------------------------------------
# Export validation report (spec Section 29)
# ------------------------------------------------------------------


def build_export_validation_report(
    *,
    rows: int,
    included_sessions: int,
    failed_sessions: int,
    cancelled: bool = False,
    note: str = "",
    delimiter: str = ",",
    float_precision: int | None = None,
    data_hash: str = "",
    written_paths: list[str] | None = None,
    validation_summary: dict[str, Any] | None = None,
    validation_errors: list[str] | None = None,
    validation_warnings: list[str] | None = None,
    validation_issue_details: list[dict[str, Any]] | None = None,
    failed_session_keys: list[str] | None = None,
    session_scope: list[str] | None = None,
    scope_label: str | None = None,
    session_warnings: dict[str, list[str]] | None = None,
    failure_details: dict[str, str] | None = None,
    export_gate_blocked: bool = False,
    blocking_errors: list[str] | None = None,
) -> dict[str, Any]:
    """Build the export validation report dict (spec Section 29)."""
    issue_details = normalise_export_issue_list(validation_issue_details)
    warning_lines = list(validation_warnings or [])
    if not warning_lines and issue_details:
        warning_lines = [
            line for line in (format_export_issue(issue) for issue in issue_details) if line
        ]
    error_lines = [str(line).strip() for line in (validation_errors or []) if str(line).strip()]
    enriched_validation_summary = enrich_validation_summary(
        validation_summary,
        written_paths=written_paths,
        validation_issue_details=validation_issue_details,
    )
    resolved_scope = [
        str(item).strip()
        for item in (
            session_scope
            if session_scope is not None
            else enriched_validation_summary.get("session_scope", [])
        )
        if str(item).strip()
    ]
    resolved_scope_label = str(
        scope_label
        if scope_label is not None
        else enriched_validation_summary.get("scope_label", "")
    ).strip() or None
    if resolved_scope and "session_scope" not in enriched_validation_summary:
        enriched_validation_summary["session_scope"] = list(resolved_scope)
    if resolved_scope_label and "scope_label" not in enriched_validation_summary:
        enriched_validation_summary["scope_label"] = resolved_scope_label

    return {
        "ok": not export_gate_blocked and failed_sessions == 0 and not error_lines,
        "rows": rows,
        "included_sessions": included_sessions,
        "failed_sessions": failed_sessions,
        "cancelled": cancelled,
        "note": note,
        "delimiter": delimiter,
        "float_precision": float_precision,
        "data_hash": data_hash,
        "session_scope": resolved_scope,
        "scope_label": resolved_scope_label,
        "validation_summary": enriched_validation_summary,
        "format_outcomes": list(enriched_validation_summary.get("format_outcomes", [])),
        "validation_errors": error_lines,
        "validation_warnings": warning_lines,
        "validation_issue_details": issue_details,
        "failed_session_keys": failed_session_keys or [],
        "session_warnings": session_warnings or {},
        "failure_details": failure_details or {},
        "export_gate": {
            "blocked": export_gate_blocked,
            "blocking_errors": blocking_errors or [],
        },
    }


# ------------------------------------------------------------------
# Open Science bundle export
# ------------------------------------------------------------------


def _build_open_science_readme(
    *,
    prefix: str,
    has_tier1_ecg: bool,
    has_tier1_resp: bool,
    has_tier1_ppg: bool,
    has_source_csv: bool,
) -> str:
    """Generate a README.md for the Open Science bundle.

    External archive consumers (Zenodo, OSF) often read the zip in
    isolation -- without the Physiogazing app open -- so the README
    has to carry enough narrative for a reviewer to understand the
    layout and the interpretation cautions for each artefact.
    """
    lines: list[str] = []
    lines.append(f"# {prefix} -- Physiogazing Open Science Bundle")
    lines.append("")
    lines.append(
        "This bundle contains the analysis artefacts written for one "
        "recording, structured to support archival review and re-analysis."
    )
    lines.append("")
    lines.append("## Layout")
    lines.append("")
    lines.append("```text")
    lines.append(f"{prefix}/")
    lines.append("├── README.md                     this file")
    lines.append("├── dataset_description.json      machine-readable metadata")
    lines.append("├── config/")
    lines.append("│   ├── qc_config.json")
    lines.append("│   └── tier1_settings_provenance.json")
    lines.append("├── results/")
    lines.append("│   ├── cleaned_wide.csv          primary wide-format output")
    lines.append("│   ├── segment_report.html       human-readable summary")
    if has_tier1_ecg:
        lines.append("│   ├── tier1_ecg_beats.csv       per-beat detail (Batch T columns)")
    if has_tier1_resp:
        lines.append("│   ├── tier1_resp_breaths.csv    per-breath detail (Batch T columns)")
    if has_tier1_ppg:
        lines.append("│   └── tier1_ppg_pulses.csv      per-pulse detail")
    lines.append("├── provenance/")
    lines.append("│   ├── provenance.json           recorded processing-step metadata")
    lines.append("│   ├── provenance.txt            human-readable summary")
    lines.append("│   ├── export_manifest.json      file listing + checksums")
    lines.append("│   ├── methods_paragraph.txt     draft requiring author review")
    lines.append("│   └── verification_warnings.txt")
    if has_source_csv:
        lines.append("└── source/                       raw input file copies")
    lines.append("```")
    lines.append("")
    lines.append("## Interpretation cautions")
    lines.append("")
    if has_tier1_resp:
        lines.append(
            "- **Sigh detection** (`is_sigh`, `sigh_amplitude_ratio_to_baseline`, "
            "`SighsPerWindow`) operates on RELATIVE belt EXCURSION, not "
            "calibrated tidal volume.  On a single-belt recording the "
            "amplitude is in arbitrary units (`amplitude_au` column).  The "
            "operational definition is amplitude ≥ `sigh_multiplier` × "
            "rolling baseline (Cherniack 1981 / Vlemincx 2013); thresholds "
            "and baseline mode are recorded in `processing_params`."
        )
        lines.append(
            "- **RVT** (`rvt_au_per_sec`, `window_rvt`) is the simplified "
            "Birn 2006 variant `amp / cycle_dur`; the full envelope-"
            "smoothed Birn formulation is NOT applied.  See "
            "`processing_params['rvt_method']` for the disclosure label."
        )
        lines.append(
            "- **Detection method** for respbelt is recorded in "
            "`processing_params['detection_method']`.  `slope_onsets` "
            "labels inspiratory-onset samples as 'troughs' (MacIntyre "
            "2020); they are not local minima."
        )
    if has_tier1_ecg:
        lines.append(
            "- **ECG R-peak times** (`tier1_ecg_beats.csv`) include "
            "edit-applied flags.  When `manual_edit_applied=1` for a "
            "recording, the per-beat list reflects user corrections "
            "layered on top of the algorithmic detection. The bundle does not "
            "guarantee a separate complete pre-edit peak list; preserve the "
            "original inputs, resolved configuration, caches, and edit "
            "provenance when pre-edit reconstruction is required."
        )
    if has_tier1_ecg or has_tier1_ppg:
        lines.append(
            "- Beat and pulse rows include every detected event. "
            "`tier1_interval_included` and `tier1_rate_included` describe the interval "
            "ending at each event, before segment selection and later QC. "
            "The first event has neither value. A numeric raw interval can be excluded."
        )
    if has_tier1_ppg:
        lines.append(
            "- **PPG pulse rate** can disagree with ECG heart rate, particularly "
            "during movement. Review the waveform, markers and retained interval counts."
        )
    lines.append(
        "- **Provenance** files (`provenance/*.json`, `*.txt`) carry "
        "the processing metadata supplied to this export, including recorded "
        "library versions, fallback information, and per-channel framework "
        "IDs. Coverage is limited to instrumented fields and should be checked "
        "against the artifacts. Review and edit `methods_paragraph.txt` before "
        "using it in a publication."
    )
    lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append(
        "The configuration and provenance fields written to `config/` and "
        "`provenance/` support settings review and attempted replay. A rerun "
        "can use the contents of "
        "`config/tier1_settings_provenance.json` and `config/qc_config.json` "
        "with a recording whose SHA-256 is listed in "
        "`provenance/export_manifest.json`. Exact reproduction is not "
        "guaranteed and additionally depends on complete input bytes, code and "
        "dependency versions, the numerical environment, execution path, and "
        "any external services."
    )
    lines.append("")
    return "\n".join(lines)


def export_open_science_bundle(
    *,
    bundle_path: str | Path,
    wide_rows: list[dict[str, Any]],
    segment_results: list[HeterogeneousSegmentResult],
    session_identity: dict[str, Any],
    signals: dict[str, SignalSeries],
    qc_config: Any,
    segment_defs: list[SegmentDef],
    source_file_paths: list[str] | None = None,
    source_file_hashes: dict[str, str] | None = None,
    detection_summary: dict[str, dict[str, Any]] | None = None,
    interpolation_summary: dict[str, dict[str, Any]] | None = None,
    stats_computed: set[str] | None = None,
    export_options: dict[str, Any] | None = None,
    float_precision: int | None = None,
    include_source_csv: bool = False,
    tier1_settings_report: dict[str, Any] | None = None,
    tier1_manual_edits: dict[str, Any] | None = None,
    tier1_ecg_results: dict[str, Any] | None = None,
    tier1_resp_results: dict[str, Any] | None = None,
    tier1_ppg_results: dict[str, Any] | None = None,
    default_detection_settings: dict[str, Any] | None = None,
    segment_config: Any | None = None,
) -> str:
    """Create an Open Science ZIP bundle with all analysis artifacts.

    The bundle follows a BIDS-inspired directory layout::

        {participant_id}_{date}/
        ├── dataset_description.json     # Machine-readable metadata
        ├── config/
        │   ├── qc_config.json           # Full QC configuration
        │   └── tier1_settings_provenance.json  # Per-recording Tier 1 settings
        ├── results/
        │   ├── cleaned_wide.csv         # Primary export (wide format)
        │   ├── tier1_ecg_beats.csv      # (when ECG Tier 1 ran) per-beat CSV
        │   ├── tier1_resp_breaths.csv   # (when resp Tier 1 ran) per-breath CSV
        │   ├── tier1_ppg_pulses.csv     # (when PPG Tier 1 ran) per-pulse CSV
        │   └── segment_report.html      # Human-readable report
        ├── provenance/
        │   ├── provenance.json          # Recorded processing-step metadata
        │   ├── provenance.txt           # Human-readable summary
        │   ├── export_manifest.json     # Audit manifest
        │   └── methods_paragraph.txt    # Provenance-based draft for author review
        └── source/                      # (optional) original CSV files
            └── *.csv

    Parameters
    ----------
    bundle_path : str | Path
        Output path for the ZIP file (should end with ``.zip``).
    wide_rows : list[dict]
        Exported wide-format rows.
    segment_results : list[HeterogeneousSegmentResult]
        Computed segment results.
    session_identity : dict
        Session identity metadata.
    signals : dict[str, SignalSeries]
        All signals in the session.
    qc_config : QCConfig
        The QC configuration used.
    segment_defs : list[SegmentDef]
        Segment definitions.
    source_file_paths : list[str], optional
        Paths to original source CSV files (included if *include_source_csv*).
    source_file_hashes : dict[str, str], optional
        Map of source file path → SHA-256 hash.
    detection_summary : dict, optional
        Per-signal detection summaries.
    interpolation_summary : dict, optional
        Per-signal interpolation summaries.
    stats_computed : set[str], optional
        Which statistic families were computed.
    export_options : dict, optional
        Export options for the manifest.
    float_precision : int | None
        Float precision override.
    include_source_csv : bool
        If True, include original source CSV files in the bundle.

    Returns
    -------
    str
        Absolute path to the written ZIP file.

    Raises
    ------
    RuntimeError
        If bundle creation fails.
    """
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    if source_file_hashes is None:
        source_file_hashes = {}
    if source_file_paths is None:
        source_file_paths = []
    if stats_computed is None:
        # The caller did not enumerate the exported metric families.  The
        # provenance record and the reference list document the full
        # catalogue, but ``stats_computed`` itself stays ``None`` for the
        # Methods emitter: handing it a fabricated catalogue would assert
        # families that were never computed, and the emitter raises when an
        # asserted family has no signal of the matching category.
        documented_families = {
            "time_domain", "bpv_frequency", "prv_time",
            "prv_frequency", "prv_nonlinear",
        }
    else:
        documented_families = set(stats_computed)

    # Derive bundle prefix from session identity
    pid = session_identity.get("participant_id", "unknown")
    date = session_identity.get("measurement_start", "unknown")
    # Sanitise for filesystem safety
    prefix = _sanitise_column_name(f"{pid}_{date}")

    # Collect signal aliases
    signal_aliases: list[str] = []
    for sig_id, sig in signals.items():
        try:
            alias = resolve_alias(sig.name)
        except (KeyError, ValueError, TypeError):
            alias = sig.name
        signal_aliases.append(alias)

    device_manufacturer = str(
        session_identity.get("manufacturer")
        or session_identity.get("device_manufacturer")
        or ""
    )
    device_model = str(
        session_identity.get("manufacturer_model")
        or session_identity.get("device_model")
        or session_identity.get("model")
        or ""
    )
    device_format = str(
        session_identity.get("format")
        or session_identity.get("source_format")
        or session_identity.get("import_format")
        or ""
    )
    if not device_manufacturer or not device_model:
        for sig in signals.values():
            meta = sig.metadata if isinstance(sig.metadata, dict) else {}
            device_manufacturer = str(
                device_manufacturer
                or meta.get("manufacturer")
                or meta.get("device_manufacturer")
                or ""
            )
            device_model = str(
                device_model
                or meta.get("manufacturer_model")
                or meta.get("device_model")
                or meta.get("model")
                or ""
            )
            device_format = str(
                device_format
                or meta.get("format")
                or meta.get("source_format")
                or meta.get("import_format")
                or ""
            )
            if device_manufacturer and device_model:
                break

    # Build software versions
    software_versions = _gather_library_versions()

    # Build source file entries for provenance
    source_file_entries = []
    for p in source_file_paths:
        entry: dict[str, str] = {"path": Path(p).name}
        if p in source_file_hashes:
            entry["hash"] = source_file_hashes[p]
        source_file_entries.append(entry)

    tier1_context = build_tier1_export_context(
        tier1_settings_report=tier1_settings_report,
        tier1_manual_edits=tier1_manual_edits,
    )
    executed_tier1_categories: set[str] = set()
    if tier1_ecg_results:
        executed_tier1_categories.add("ECG_RAW")
    if tier1_resp_results:
        executed_tier1_categories.add("RESPIRATORY")
    if tier1_ppg_results:
        executed_tier1_categories.add("PPG")

    # Build provenance record
    provenance = build_provenance_record(
        qc_config=qc_config,
        source_files=source_file_entries,
        signal_aliases=signal_aliases,
        segment_defs=segment_defs,
        device_manufacturer=device_manufacturer,
        device_format=device_format,
        detection_summary=detection_summary,
        interpolation_summary=interpolation_summary,
        stats_computed=documented_families,
        software_versions=software_versions,
        analysis_fingerprint=_compute_fingerprint(segment_results),
        tier1_settings_report=tier1_settings_report,
        tier1_edits_summary=tier1_context.manual_edit_summary,
    )

    # Build methods paragraph
    config_hash = None
    try:
        config_hash = qc_config.compute_hash()
    except (AttributeError, TypeError):
        logger.warning(
            "Failed to compute qc_config hash for methods paragraph",
            exc_info=True,
        )

    if default_detection_settings is None:
        raise ValueError(
            "export_open_science_bundle requires default_detection_settings. "
            "Physiogazing will not substitute fallback detection settings in the "
            "methods text because that would make the exported methods diverge "
            "from the analysis the user configured."
        )

    methods_text = generate_methods_paragraph(
        qc_config=qc_config,
        signal_aliases=signal_aliases,
        signal_categories=executed_tier1_categories or None,
        segment_defs=segment_defs,
        stats_computed=stats_computed,
        software_versions=software_versions,
        config_hash=config_hash,
        device_manufacturer=device_manufacturer,
        device_model=device_model,
        device_format=device_format,
        default_detection_settings=default_detection_settings,
        tier1_settings_report=tier1_settings_report,
        segment_config=segment_config,
    )

    try:
        verification_warnings = verify_methods_against_provenance(
            methods_text,
            provenance,
        )
    except Exception as exc:
        logger.warning(
            "Failed to verify methods text against provenance",
            exc_info=True,
        )
        verification_warnings = [
            "Verification could not be completed because the verifier raised "
            f"an internal error: {exc.__class__.__name__}: {exc}",
        ]

    reference_tags = set(documented_families)
    if "ECG_RAW" in executed_tier1_categories:
        reference_tags.add("tier1_ecg")
    if "RESPIRATORY" in executed_tier1_categories:
        reference_tags.add("tier1_resp")
    if "PPG" in executed_tier1_categories:
        reference_tags.add("tier1_ppg")
    reference_tags.add("bids_dataset")
    references_text = generate_references_list(stats_computed=reference_tags)

    # Build dataset description (BIDS-inspired)
    dataset_description = {
        "Name": f"NOVA analysis: {pid}",
        "BIDSVersion": "N/A (BIDS-inspired layout)",
        "GeneratedBy": {
            "Name": APP_NAME,
            "Version": software_versions.get("nova_services", APP_VERSION),
            "Description": build_tier1_generated_by_description(
                (
                    "Retained NB / physiologic-range / rhythm QC evidence, "
                    "artifact removal, and statistical analysis."
                ),
                tier1_settings_report=tier1_settings_report,
                tier1_manual_edits=tier1_manual_edits,
            ),
            "CodeURL": "",
        },
        "License": "",
        "DatasetType": "derivative",
        "participant_id": pid,
        "measurement_date": date,
        "signals_analysed": signal_aliases,
        "segments": [
            {
                "name": s.name,
                "start_sec": s.start_sec,
                "stop_sec": s.stop_sec,
                "duration_sec": s.duration_sec,
            }
            for s in segment_defs
        ],
        "qc_config_hash": config_hash[:16] if config_hash else "N/A",
        "analysis_fingerprint": provenance.analysis_fingerprint,
    }

    # Build manifest
    written_paths: list[str] = [str(bundle_path)]
    manifest = build_export_manifest(
        written_paths=written_paths,
        wide_rows=wide_rows,
        session_keys=[f"{pid}|{date}"],
        export_options=export_options,
        qc_config=qc_config,
        segment_defs=segment_defs,
        provenance_record=provenance,
    )

    # Build HTML report
    report_data = _build_report_data(
        segment_results, session_identity,
        signal_aliases=_build_unique_alias_map(signals, segment_results),
    )
    segments_list = report_data.get("segments", [])
    sanitised_segments = [
        generate_segment_report(seg) for seg in segments_list
    ]
    report_metadata = report_data.get("metadata", session_identity)
    html_report = format_html_report(
        sanitised_segments, metadata=report_metadata, precision=float_precision,
    )

    # Prepare CSV content in memory
    csv_fieldnames: list[str] = []
    csv_seen: set[str] = set()
    for row in wide_rows:
        for k in row:
            if k not in csv_seen:
                csv_fieldnames.append(k)
                csv_seen.add(k)

    import io
    csv_buffer = io.StringIO()
    csv_writer = csv.DictWriter(
        csv_buffer, fieldnames=csv_fieldnames, delimiter=",",
        quoting=csv.QUOTE_NONNUMERIC,
    )
    csv_writer.writeheader()
    for row in wide_rows:
        safe_row: dict[str, Any] = {}
        for k in csv_fieldnames:
            v = row.get(k)
            if v is None or _is_nonfinite_numeric_scalar(v):
                safe_row[k] = ""
            else:
                safe_row[k] = _csv_safe(v)
        csv_writer.writerow(safe_row)
    csv_content = csv_buffer.getvalue()

    # Write ZIP file atomically
    fd, tmp_path = tempfile.mkstemp(
        dir=str(bundle_path.parent), suffix=".zip", prefix="nova_",
    )
    os.close(fd)

    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
            # dataset_description.json
            zf.writestr(
                f"{prefix}/dataset_description.json",
                json.dumps(dataset_description, indent=2, default=str),
            )

            # config/qc_config.json
            try:
                config_dict = qc_config.to_dict()
                zf.writestr(
                    f"{prefix}/config/qc_config.json",
                    json.dumps(config_dict, indent=2, sort_keys=True),
                )
            except (AttributeError, TypeError):
                logger.warning(
                    "Failed to serialise qc_config for Open Science bundle",
                    exc_info=True,
                )

            # config/tier1_settings_provenance.json
            if tier1_settings_report:
                try:
                    zf.writestr(
                        f"{prefix}/config/tier1_settings_provenance.json",
                        json.dumps(tier1_settings_report, indent=2, sort_keys=True),
                    )
                except (TypeError, ValueError):
                    logger.warning(
                        "Failed to serialise tier1_settings_report for Open Science bundle",
                        exc_info=True,
                    )

            # config/tier1_manual_edits.json
            if tier1_manual_edits:
                try:
                    zf.writestr(
                        f"{prefix}/config/tier1_manual_edits.json",
                        json.dumps(tier1_manual_edits, indent=2, sort_keys=True),
                    )
                except (TypeError, ValueError):
                    logger.warning(
                        "Failed to serialise tier1_manual_edits for Open Science bundle",
                        exc_info=True,
                    )

            # results/cleaned_wide.csv
            zf.writestr(f"{prefix}/results/cleaned_wide.csv", csv_content)

            # results/tier1_*.csv -- per-beat / per-breath / per-pulse rows
            # so reviewers can inspect detections and independently recompute
            # selected summary statistics without rerunning Tier 1.
            if tier1_ecg_results or tier1_resp_results or tier1_ppg_results:
                try:
                    from nova_services.tier1_export import (
                        write_ecg_beats_csv,
                        write_resp_breaths_csv,
                        write_ppg_pulses_csv,
                    )
                    import tempfile as _tempfile
                    with _tempfile.TemporaryDirectory() as _tdir:
                        _tdir_p = Path(_tdir)
                        if tier1_ecg_results:
                            ecg_p = write_ecg_beats_csv(
                                _tdir_p / "tier1_ecg_beats.csv",
                                tier1_ecg_results,
                            )
                            zf.write(
                                str(ecg_p),
                                f"{prefix}/results/tier1_ecg_beats.csv",
                            )
                        if tier1_resp_results:
                            resp_p = write_resp_breaths_csv(
                                _tdir_p / "tier1_resp_breaths.csv",
                                tier1_resp_results,
                            )
                            zf.write(
                                str(resp_p),
                                f"{prefix}/results/tier1_resp_breaths.csv",
                            )
                        if tier1_ppg_results:
                            ppg_p = write_ppg_pulses_csv(
                                _tdir_p / "tier1_ppg_pulses.csv",
                                tier1_ppg_results,
                            )
                            zf.write(
                                str(ppg_p),
                                f"{prefix}/results/tier1_ppg_pulses.csv",
                            )
                except (ImportError, OSError, ValueError) as exc:
                    logger.warning(
                        "Failed to write Tier 1 beats/breaths CSVs to "
                        "Open Science bundle: %s", exc,
                    )

            # results/segment_report.html
            zf.writestr(f"{prefix}/results/segment_report.html", html_report)

            # provenance/provenance.json
            zf.writestr(
                f"{prefix}/provenance/provenance.json",
                format_provenance_json(provenance),
            )

            # provenance/provenance.txt
            zf.writestr(
                f"{prefix}/provenance/provenance.txt",
                format_provenance_text(provenance),
            )

            # provenance/export_manifest.json
            zf.writestr(
                f"{prefix}/provenance/export_manifest.json",
                json.dumps(manifest, indent=2, default=str),
            )

            # provenance/methods_paragraph.txt
            full_methods = (
                methods_text
                + "\n\n"
                + "--- References ---\n\n"
                + references_text
            )
            zf.writestr(
                f"{prefix}/provenance/methods_paragraph.txt",
                full_methods,
            )

            zf.writestr(
                f"{prefix}/provenance/verification_warnings.txt",
                format_verification_warnings(verification_warnings),
            )

            # README.md -- top-level narrative for archive consumers
            # (Zenodo/OSF) reading the bundle in isolation.  Includes
            # the layout map, tier1 artefact descriptions, and the
            # interpretation cautions reviewers need before drawing
            # conclusions from the per-breath/per-beat data (Batch Z).
            readme = _build_open_science_readme(
                prefix=prefix,
                has_tier1_ecg=bool(tier1_ecg_results),
                has_tier1_resp=bool(tier1_resp_results),
                has_tier1_ppg=bool(tier1_ppg_results),
                has_source_csv=bool(include_source_csv and source_file_paths),
            )
            zf.writestr(f"{prefix}/README.md", readme)

            # source/ (optional)
            if include_source_csv and source_file_paths:
                for src_path in source_file_paths:
                    src = Path(src_path)
                    if src.is_file():
                        zf.write(str(src), f"{prefix}/source/{src.name}")

        _safe_replace(tmp_path, bundle_path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    logger.info("Exported Open Science bundle to %s", bundle_path)
    return str(bundle_path)


# ---------------------------------------------------------------------------
# Merged cross-device study export
# ---------------------------------------------------------------------------

_VALID_STUDY_EXPORT_FORMATS = {"long", "wide"}
_VALID_LONG_ROW_ORGANIZATIONS = {"segment", "session", "participant"}
_LONG_ROW_ORGANIZATION_ALIASES = {
    "full_wide": "participant",
    "full-wide": "participant",
    "full wide": "participant",
    "wide": "participant",
    "participant_row": "participant",
    "participant row": "participant",
    "one_participant": "participant",
    "one participant": "participant",
    "one_session": "session",
    "one-session": "session",
    "one session": "session",
    "session_row": "session",
    "session row": "session",
    "one_segment": "segment",
    "one-segment": "segment",
    "one segment": "segment",
    "segment_row": "segment",
    "segment row": "segment",
}

# Structural columns that demographics must never overwrite.
_STRUCTURAL_KEYS = frozenset({
    "participant_id", "session", "session_index", "segment", "segment_id",
    "__demographic_keys__", "row_key_unique", "row_group_unique",
})
_STUDY_DEMOGRAPHIC_PARAMETERS = {
    "age": "age_yrs", "age_yrs": "age_yrs", "height_cm": "height_cm",
    "weight_kg": "weight_kg", "sex": "sex", "reference": "reference",
}


def _recording_export_prefix(recording: "Recording") -> str:
    """Return the merged-study export prefix for one recording.

    Sanitises the label so it is safe for use as a column name token
    (lowercase, alphanumeric + underscore only, no leading/trailing ``_``).
    """
    rec_id = str(getattr(recording, "id", "") or "").strip()
    for field_name in ("recording_label", "format", "id"):
        raw = str(getattr(recording, field_name, "") or "").strip()
        if not raw:
            continue
        if re.search(r"[A-Za-z0-9]", raw) is None:
            raise ValueError(
                "Recording "
                f"{rec_id or '<missing id>'!r} has {field_name}={raw!r}, "
                "which cannot produce a valid export column prefix after "
                "sanitisation. Rename the recording or choose a label with "
                "letters or numbers before exporting."
            )
        prefix = _sanitise_column_name(raw)
        if not prefix:
            raise ValueError(
                "Recording "
                f"{rec_id or '<missing id>'!r} has {field_name}={raw!r}, "
                "which cannot produce a valid export column prefix after "
                "sanitisation. Rename the recording or choose a label with "
                "letters or numbers before exporting."
            )
        return prefix
    raise ValueError(
        "Recording "
        f"{rec_id or '<missing id>'!r} has no recording_label, format, or id "
        "that can be used as an export column prefix."
    )


def normalise_study_long_row_organization(value: Any) -> str:
    """Return a validated All Sessions long-format row organization."""
    if value is None:
        raise ValueError(
            "Long-format row organization is required; expected one of "
            f"{sorted(_VALID_LONG_ROW_ORGANIZATIONS)}"
        )
    organization = str(value).strip().lower()
    organization = _LONG_ROW_ORGANIZATION_ALIASES.get(
        organization,
        organization,
    )
    if organization not in _VALID_LONG_ROW_ORGANIZATIONS:
        raise ValueError(
            f"Invalid long row organization {value!r}; expected one of "
            f"{sorted(_VALID_LONG_ROW_ORGANIZATIONS)}"
        )
    return organization


def build_study_export_rows(
    study: "StudyFile",
    analysis_cache: dict[str, Any],
    *,
    format: str = "long",  # "long" or "wide"
    long_row_organization: str = "segment",
    export_parameters: set[str] | None = None,
    signal_export_parameters: dict[str, set[str]] | None = None,
    require_complete_analysis: bool = False,
) -> list[dict[str, Any]]:
    """Build merged cross-device export rows from a study.

    Iterates all participants -> sessions -> recordings, collects metrics
    from every recording in each session. The base collection is
    participant/session/segment; the returned shape is controlled by
    *format* and *long_row_organization*.

    Parameters
    ----------
    study : StudyFile
        The study to export.
    analysis_cache : dict
        Maps recording_id → dict with keys ``"segment_results"``
        (list of dicts with ``"segment_name"`` and ``"signal_stats"``),
        ``"review_status"``, etc.
    format : str
        ``"long"`` uses *long_row_organization* to choose participant,
        session, or segment rows. ``"wide"`` emits one row per participant;
        session + segment become column prefixes.
    long_row_organization : str
        Applies only when *format* is ``"long"``: ``"segment"`` emits one
        row per participant/session/segment, ``"session"`` emits one row per
        participant/session with segment prefixes, and ``"participant"``
        emits full-wide rows with one participant per row and session +
        segment prefixes. Common aliases such as ``"full_wide"``,
        ``"one_session"``, and ``"one_segment"`` are accepted.
    export_parameters : set[str] | None
        Optional global metric/stat selection. ``None`` means include all.
    signal_export_parameters : dict[str, set[str]] | None
        Optional per-signal stat selection, keyed by signal id when available.
    require_complete_analysis : bool
        When true, every recording in the study must have cached
        ``segment_results``. This is used by real export entry points to block
        partial study exports before any data file is written.

    Returns
    -------
    list[dict[str, Any]]
        Rows ready for :func:`export_csv_bulk`.

    Raises
    ------
    ValueError
        If *format* or *long_row_organization* is not supported.
    """
    if format not in _VALID_STUDY_EXPORT_FORMATS:
        raise ValueError(
            f"Invalid export format {format!r}; "
            f"expected one of {sorted(_VALID_STUDY_EXPORT_FORMATS)}"
        )
    long_organization = normalise_study_long_row_organization(
        long_row_organization,
    )

    if analysis_cache is None:
        raise ValueError(
            "Study export analysis_cache is required. Pass an explicit empty "
            "dict only when no recordings have analysis results."
        )
    if not isinstance(analysis_cache, dict):
        raise ValueError(
            "Study export analysis_cache must be a dict mapping recording ids "
            f"to cached analysis data, got {type(analysis_cache).__name__}."
        )
    if export_parameters is not None:
        if not isinstance(export_parameters, (set, frozenset)):
            raise ValueError(
                "Study export export_parameters must be a set of metric keys "
                f"or None, got {type(export_parameters).__name__}."
            )
        invalid_export_parameters = [
            item for item in export_parameters if not isinstance(item, str)
        ]
        if invalid_export_parameters:
            raise ValueError(
                "Study export export_parameters must contain only string "
                f"metric keys, got {invalid_export_parameters!r}."
            )
    if signal_export_parameters is not None:
        if not isinstance(signal_export_parameters, dict):
            raise ValueError(
                "Study export signal_export_parameters must be a dict mapping "
                f"signal ids to metric-key sets, got "
                f"{type(signal_export_parameters).__name__}."
            )
        for sig_id, metric_keys in signal_export_parameters.items():
            if not str(sig_id).strip():
                raise ValueError(
                    "Study export signal_export_parameters contains a blank "
                    "signal id."
                )
            if not isinstance(metric_keys, (set, frozenset)):
                raise ValueError(
                    "Study export signal_export_parameters values must be "
                    f"sets of metric keys; signal {str(sig_id)!r} has "
                    f"{type(metric_keys).__name__}."
                )
            invalid_metric_keys = [
                item for item in metric_keys if not isinstance(item, str)
            ]
            if invalid_metric_keys:
                raise ValueError(
                    "Study export signal_export_parameters values must "
                    f"contain only string metric keys; signal {str(sig_id)!r} "
                    f"has {invalid_metric_keys!r}."
                )

    if require_complete_analysis:
        data_availability_issues = study_recording_data_availability_issues(
            study,
            analysis_cache,
            context_label="Study export",
        )
        if data_availability_issues:
            details = "; ".join(
                f"{issue.get('artifact')} ({issue.get('session_key')})"
                for issue in data_availability_issues[:10]
            )
            remainder = len(data_availability_issues) - 10
            if remainder > 0:
                details += f"; and {remainder} more"
            raise ValueError(
                "Study export requires cached segment_results for every "
                "recording in scope. "
                f"{len(data_availability_issues)} recording(s) are missing "
                f"cached segment_results: {details}. Run or refresh segment "
                "computation before exporting."
            )

    def _want(key: str) -> bool:
        return export_parameters is None or key in export_parameters

    def _want_signal_stat(sig_id: str, stat_key: str) -> bool:
        signal_stats = _resolve_signal_export_parameter_set(
            sig_id,
            signal_export_parameters,
        )
        if signal_stats is not None:
            return stat_key in signal_stats
        return _want(stat_key)

    def _segment_identity(seg_result: dict[str, Any]) -> tuple[str, str]:
        seg_name = str(seg_result.get("segment_name") or seg_result.get("name") or "").strip()
        seg_id = str(seg_result.get("segment_id") or "").strip()
        segment_def = seg_result.get("segment_def")
        if isinstance(segment_def, dict):
            seg_name = str(
                seg_name
                or segment_def.get("name")
                or ""
            ).strip()
            seg_id = seg_id or str(segment_def.get("id") or "").strip()
        elif segment_def is not None:
            raise ValueError(
                "segment_def must be a dict when present in cached segment "
                f"results, got {type(segment_def).__name__}."
            )
        if not seg_name:
            raise ValueError("segment_name is missing or blank.")
        safe_name = _sanitise_column_name(seg_name)
        if safe_name == "unnamed" and not re.search(r"[A-Za-z0-9]", seg_name):
            raise ValueError(
                f"segment_name {seg_name!r} does not contain any ASCII "
                "letters or digits, so it cannot form deterministic export "
                "columns."
            )
        return seg_name, seg_id

    def _segment_key(
        seg_result: dict[str, Any],
        occurrence_by_name: dict[str, int],
        duplicate_name_counts: dict[str, int] | None = None,
        *,
        names_requiring_stable_ids: set[str] | None = None,
    ) -> tuple[str, str]:
        seg_name, seg_id = _segment_identity(seg_result)
        occurrence_by_name[seg_name] = occurrence_by_name.get(seg_name, 0) + 1
        require_stable_id = (
            (duplicate_name_counts or {}).get(seg_name, 0) > 1
            or seg_name in (names_requiring_stable_ids or set())
        )
        if require_stable_id:
            if not seg_id:
                raise ValueError(
                    "Repeated or globally ambiguous same-name segments "
                    "require stable segment_id values for deterministic "
                    f"export mapping: {seg_name!r}."
                )
            return seg_name, f"__id_raw_{seg_id}"
        return seg_name, f"__occurrence_{occurrence_by_name[seg_name]}"

    def _segment_name_counts(seg_results: list[Any]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for seg_result in seg_results:
            seg_name, _seg_id = _segment_identity(seg_result)
            counts[seg_name] = counts.get(seg_name, 0) + 1
        return counts

    def _validated_segment_results(
        rec: Any,
        cached: dict[str, Any],
    ) -> list[dict[str, Any]]:
        rec_id = str(getattr(rec, "id", "") or "")
        seg_results = cached.get("segment_results")
        if seg_results is None:
            return []
        if not isinstance(seg_results, list):
            raise ValueError(
                "Study export cannot map segment results for recording "
                f"{rec_id!r}: segment_results has type "
                f"{type(seg_results).__name__}, expected list."
            )
        validated: list[dict[str, Any]] = []
        for index, seg_result in enumerate(seg_results):
            if not isinstance(seg_result, dict):
                raise ValueError(
                    "Study export cannot map segment results for recording "
                    f"{rec_id!r}: segment_results[{index}] has type "
                    f"{type(seg_result).__name__}, expected dict."
                )
            try:
                _segment_identity(seg_result)
            except ValueError as exc:
                raise ValueError(
                    "Study export cannot map segment results for recording "
                    f"{rec_id!r}, segment_results[{index}]: {exc}"
                ) from exc
            signal_stats = seg_result.get("signal_stats")
            if signal_stats is None:
                raise ValueError(
                    "Study export cannot map segment results for recording "
                    f"{rec_id!r}, segment_results[{index}]: signal_stats is "
                    "missing or None."
                )
            if not isinstance(signal_stats, dict):
                raise ValueError(
                    "Study export cannot map segment results for recording "
                    f"{rec_id!r}, segment_results[{index}]: signal_stats has "
                    f"type {type(signal_stats).__name__}, expected dict."
                )
            _validate_signal_stats_for_export(
                signal_stats,
                context=(
                    "Study export cannot map segment results for recording "
                    f"{rec_id!r}, segment_results[{index}]"
                ),
            )
            validated.append(seg_result)
        return validated

    def _optional_cached_dict(
        rec: Any,
        cached: dict[str, Any],
        key: str,
    ) -> dict[str, Any]:
        value = cached.get(key)
        if value is None:
            return {}
        if not isinstance(value, dict):
            rec_id = str(getattr(rec, "id", "") or "")
            raise ValueError(
                "Study export cannot map cached review state for recording "
                f"{rec_id!r}: {key} has type {type(value).__name__}, "
                "expected dict. Export was blocked because review state "
                "would otherwise be silently ignored."
            )
        return value

    def _study_segment_names_requiring_stable_ids() -> set[str]:
        """Find segment names that need id-based mapping anywhere in the study.

        If any recording has repeated same-name segments, a recording that has
        only one of those conditions must still use the stable segment_id. That
        prevents a lone "condition" segment from landing in a generic column
        when other participants have "condition_private"/"condition_public".
        """
        names: set[str] = set()
        participants = getattr(study, "participants", {}) or {}
        for participant in participants.values():
            sessions = getattr(participant, "sessions", {}) or {}
            for session in sessions.values():
                for rec in getattr(session, "recordings", []) or []:
                    if is_unfilled_builder_slot(study, rec):
                        continue
                    cached = analysis_cache.get(rec.id)
                    if cached is None:
                        continue
                    seg_results = _validated_segment_results(rec, cached)
                    for seg_name, count in _segment_name_counts(seg_results).items():
                        if count > 1:
                            names.add(seg_name)
        return names

    def _dedupe_label(base: str, used: set[str]) -> str:
        label = str(base if base is not None else "").strip()
        if not label:
            raise ValueError(
                "Cannot build deterministic study export columns from a "
                "blank segment or signal label."
            )
        candidate = label
        index = 2
        while candidate in used:
            candidate = f"{label}_{index}"
            index += 1
        used.add(candidate)
        return candidate

    def _build_segment_label_map(session: Any) -> dict[tuple[str, str], str]:
        ordered_keys: list[tuple[str, str]] = []
        name_counts: dict[str, int] = {}
        for rec in session.recordings:
            if is_unfilled_builder_slot(study, rec):
                continue
            cached = analysis_cache.get(rec.id)
            if cached is None:
                continue
            seg_results = _validated_segment_results(rec, cached)
            if not seg_results:
                continue
            occurrence_by_name: dict[str, int] = {}
            duplicate_name_counts = _segment_name_counts(seg_results)
            seen_recording_segment_keys: set[tuple[str, str]] = set()
            for seg_result in seg_results:
                key = _segment_key(
                    seg_result,
                    occurrence_by_name,
                    duplicate_name_counts,
                    names_requiring_stable_ids=segment_names_requiring_stable_ids,
                )
                if key in seen_recording_segment_keys:
                    raise ValueError(
                        "Duplicate segment identity within one recording "
                        f"would make export mapping ambiguous: {key!r}."
                    )
                seen_recording_segment_keys.add(key)
                if key not in ordered_keys:
                    ordered_keys.append(key)
                    name_counts[key[0]] = name_counts.get(key[0], 0) + 1

        used: set[str] = set()
        labels: dict[tuple[str, str], str] = {}
        for seg_name, seg_token in ordered_keys:
            base = seg_name
            if seg_token.startswith("__id_raw_") or name_counts.get(seg_name, 0) > 1:
                if seg_token.startswith("__occurrence_"):
                    suffix = seg_token.removeprefix("__occurrence_")
                elif seg_token.startswith("__id_raw_"):
                    raw_suffix = seg_token.removeprefix("__id_raw_")
                    suffix = _sanitise_column_name(raw_suffix)
                    if suffix == "unnamed" and not re.search(r"[A-Za-z0-9]", raw_suffix):
                        raise ValueError(
                            "Repeated segments with the same name require "
                            "segment_id values that can form deterministic "
                            f"export columns: {raw_suffix!r}."
                        )
                else:
                    suffix = seg_token
                base = f"{seg_name}_{suffix}"
                candidate = _sanitise_column_name(base)
                for existing_key, existing_label in labels.items():
                    if (
                        existing_key[0] == seg_name
                        and _sanitise_column_name(existing_label) == candidate
                    ):
                        raise ValueError(
                            "Repeated segments with the same name have "
                            "segment_id values that are not unique after "
                            f"sanitization: {seg_name!r}."
                        )
            labels[(seg_name, seg_token)] = _dedupe_label(base, used)
        return labels

    def _build_signal_column_map(seg_results: list[Any]) -> dict[str, str]:
        ordered: list[str] = []
        tails: dict[str, int] = {}
        for seg_result in seg_results:
            signal_stats = seg_result.get("signal_stats")
            for sig_id in signal_stats:
                sig_text = str(sig_id)
                if sig_text in ordered:
                    continue
                ordered.append(sig_text)
                tail = sig_text.split(":")[-1] if ":" in sig_text else sig_text
                tails[tail] = tails.get(tail, 0) + 1

        used: set[str] = set()
        mapping: dict[str, str] = {}
        for sig_id in ordered:
            tail = sig_id.split(":")[-1] if ":" in sig_id else sig_id
            if tails.get(tail, 0) > 1:
                base = _sanitise_column_name(sig_id.replace(":", "_"))
            else:
                base = tail
            mapping[sig_id] = _dedupe_label(base, used)
        return mapping

    long_rows: list[dict[str, Any]] = []
    segment_names_requiring_stable_ids = _study_segment_names_requiring_stable_ids()

    for pid, participant in study.participants.items():
        for session_index, (slabel, session) in enumerate(
            participant.sessions.items(),
            start=1,
        ):
            # Collect per-segment metrics merged across recordings
            # {segment_label: {col: value}}
            segments: dict[str, dict[str, Any]] = {}
            segment_ids: dict[str, str] = {}
            review_cols: dict[str, Any] = {}
            seen_prefixes: set[str] = set()
            segment_label_map = _build_segment_label_map(session)

            for rec in session.recordings:
                if is_unfilled_builder_slot(study, rec):
                    continue
                cached = analysis_cache.get(rec.id)
                if cached is None:
                    logger.warning(
                        "Recording %s has no cached analysis results — "
                        "skipping in merged export. This session will have "
                        "missing data.",
                        rec.id,
                    )
                    continue

                prefix = _recording_export_prefix(rec)

                if prefix in seen_prefixes:
                    raise ValueError(
                        "Duplicate merged-export recording prefix "
                        f"{prefix!r} in participant {pid!r}, session {slabel!r}. "
                        "Study export would overwrite columns across recordings. "
                        "Assign unique recording_label values before exporting."
                    )
                seen_prefixes.add(prefix)

                seg_results = _validated_segment_results(rec, cached)
                if not seg_results:
                    logger.warning(
                        "Recording %s has empty segment_results — "
                        "skipping in merged export.",
                        rec.id,
                    )
                    continue
                signal_col_map = _build_signal_column_map(seg_results)
                occurrence_by_name: dict[str, int] = {}
                duplicate_name_counts = _segment_name_counts(seg_results)
                seen_recording_segment_keys: set[tuple[str, str]] = set()
                for seg_result in seg_results:
                    seg_name, seg_id = _segment_identity(seg_result)
                    seg_key = _segment_key(
                        seg_result,
                        occurrence_by_name,
                        duplicate_name_counts,
                        names_requiring_stable_ids=segment_names_requiring_stable_ids,
                    )
                    if seg_key in seen_recording_segment_keys:
                        raise ValueError(
                            "Duplicate segment identity within one recording "
                            f"would make export mapping ambiguous: {seg_key!r}."
                        )
                    seen_recording_segment_keys.add(seg_key)
                    seg_label = segment_label_map.get(seg_key, seg_name)
                    if seg_label not in segments:
                        segments[seg_label] = {}
                        segment_ids[seg_label] = seg_id
                    elif seg_id and not segment_ids.get(seg_label):
                        segment_ids[seg_label] = seg_id

                    signal_stats = seg_result.get("signal_stats")
                    metadata = seg_result.get("metadata")
                    qc_group_counts = (
                        metadata.get("qc_group_counts")
                        if isinstance(metadata, dict)
                        else None
                    )
                    if isinstance(qc_group_counts, dict):
                        for qc_col in LONG_QC_COLS:
                            if not _want(qc_col):
                                continue
                            segments[seg_label][f"{prefix}_{qc_col}"] = int(
                                qc_group_counts.get(qc_col, 0) or 0
                            )
                    segment_signal_reviews = _optional_cached_dict(
                        rec,
                        cached,
                        "segment_signal_reviews",
                    )
                    signal_reviews = _optional_cached_dict(
                        rec,
                        cached,
                        "signal_reviews",
                    )
                    for sig_id, stats in signal_stats.items():
                        sig_id_text = str(sig_id)
                        sig_name = signal_col_map.get(sig_id_text, sig_id_text)
                        review_segment_id = seg_id
                        if (
                            (not review_segment_id or review_segment_id not in segment_signal_reviews)
                            and seg_name in segment_signal_reviews
                        ):
                            review_segment_id = seg_name
                        review_status = effective_segment_signal_status(
                            segment_signal_reviews,
                            review_segment_id,
                            sig_id_text,
                            signal_review=signal_reviews,
                        )
                        if _want("segment_review_status"):
                            segments[seg_label][
                                f"{prefix}_{sig_name}_review_status"
                            ] = review_status
                        if not segment_signal_is_exportable(review_status):
                            continue
                        for stat_key, stat_val in stats.items():
                            if stat_key in _ARV_DETAILS:
                                include_stat = _want_signal_stat(sig_id_text, "arv")
                            elif stat_key in _STAT_KEYS:
                                include_stat = _want_signal_stat(sig_id_text, stat_key)
                            else:
                                include_stat = (
                                    _want_signal_stat(sig_id_text, stat_key)
                                    or _want_signal_stat(sig_id_text, "extra_stats")
                                )
                            if not include_stat:
                                continue
                            col = f"{prefix}_{sig_name}_{stat_key}"
                            if col in segments[seg_label]:
                                raise ValueError(
                                    f"Two results would share column {col!r} in session "
                                    f"{pid!r}, {slabel!r}. Rename the recording or "
                                    "signal before exporting."
                                )
                            segments[seg_label][col] = stat_val

                review = cached.get("review_status")
                if review and _want("review_status"):
                    review_cols[f"{prefix}_review_status"] = review

            # Drop segments that ended up with no metric columns
            segments = {
                k: v for k, v in segments.items()
                if any(_study_metric_column(key) for key in v)
            }

            if not segments:
                continue

            # Build demographic dict, skipping keys that collide with
            # structural columns to prevent silent identity overwrites.
            demo_keys: set[str] = set()
            demo_values: dict[str, Any] = {}
            for dk, dv in participant.demographics.items():
                parameter = _STUDY_DEMOGRAPHIC_PARAMETERS.get(
                    str(dk).lower(), "other_study_demographics",
                )
                if not _want(parameter):
                    continue
                if dk in _STRUCTURAL_KEYS:
                    logger.warning(
                        "Demographic key %r for participant %s collides "
                        "with a structural column — skipping",
                        dk, pid,
                    )
                    continue
                if dk in review_cols or any(dk in values for values in segments.values()):
                    raise ValueError(
                        f"Demographic field {dk!r} conflicts with a result column for "
                        f"{pid!r}. Rename the field or deselect it before exporting."
                    )
                demo_values[dk] = dv
                demo_keys.add(dk)

            # Emit one row per segment
            for seg_name, metrics in segments.items():
                row: dict[str, Any] = {
                    "participant_id": pid,
                    "session": slabel,
                    "session_index": session_index,
                    "segment": seg_name,
                    "segment_id": segment_ids.get(seg_name, ""),
                    "row_group_unique": f"{pid}|{slabel}",
                    "row_key_unique": f"{pid}|{slabel}|{seg_name}",
                }
                row.update(demo_values)
                row["__demographic_keys__"] = sorted(demo_keys)
                row.update(metrics)
                row.update(review_cols)
                long_rows.append(row)

    if format == "wide":
        return _pivot_to_wide(long_rows)
    if long_organization == "participant":
        return _pivot_to_wide(long_rows)
    if long_organization == "session":
        return _pivot_to_session_rows(long_rows)
    for row in long_rows:
        row.pop("__demographic_keys__", None)
    return long_rows


def _resolve_unique_prefix_map(
    identities: list[tuple[Any, ...]],
    base_for_identity: Callable[[tuple[Any, ...]], str],
    *,
    suffix_index: int | None = None,
) -> dict[tuple[Any, ...], str]:
    ordered: list[tuple[Any, ...]] = []
    base_prefix_groups: dict[str, list[tuple[Any, ...]]] = {}
    for identity in identities:
        if identity in ordered:
            continue
        ordered.append(identity)
        raw_base = str(base_for_identity(identity) or "").strip()
        if not raw_base:
            raise ValueError(
                f"Cannot build deterministic export columns for empty identity {identity!r}."
            )
        base = _sanitise_column_name(raw_base)
        if base == "unnamed" and not re.search(r"[A-Za-z0-9]", raw_base):
            raise ValueError(
                "Cannot build deterministic export columns because identity "
                f"{identity!r} has no ASCII letters or digits."
            )
        base_prefix_groups.setdefault(base, []).append(identity)

    prefix_map: dict[tuple[Any, ...], str] = {}
    used = set(base_prefix_groups)
    for base, keys in base_prefix_groups.items():
        if len(keys) == 1:
            prefix_map[keys[0]] = base
            continue

        for ordinal, key in enumerate(keys, start=1):
            suffix = ""
            if suffix_index is not None and suffix_index < len(key):
                raw_suffix = str(key[suffix_index] or "").strip()
                if raw_suffix:
                    suffix = _sanitise_column_name(raw_suffix)
            candidate = f"{base}_{suffix}" if suffix else f"{base}_{ordinal}"
            if candidate in used:
                candidate = f"{base}_{ordinal}"
            while candidate in used:
                ordinal += 1
                candidate = f"{base}_{ordinal}"
            used.add(candidate)
            prefix_map[key] = candidate
    return prefix_map


def _required_long_row_text(
    row: dict[str, Any],
    key: str,
    *,
    context: str,
) -> str:
    if key not in row:
        raise ValueError(
            f"Cannot build {context}: long export row is missing required "
            f"{key!r}."
        )
    value = str(row.get(key) or "").strip()
    if not value:
        raise ValueError(
            f"Cannot build {context}: long export row has blank {key!r}."
        )
    return value


def _pivot_to_session_rows(long_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert segment rows to one row per participant/session."""
    segment_identities: list[tuple[str]] = []
    for row in long_rows:
        # ``segment`` is the resolved export label. Duplicate same-name
        # segments already have their stable id folded into this label, while
        # participant-specific ids for the same label should not split columns.
        segment_raw = _required_long_row_text(
            row,
            "segment",
            context="session-level long export",
        )
        segment_identities.append((segment_raw,))

    segment_prefix_map = _resolve_unique_prefix_map(
        segment_identities,
        lambda identity: str(identity[0]),
    )

    by_session: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in long_rows:
        pid = _required_long_row_text(
            row,
            "participant_id",
            context="session-level long export",
        )
        session_raw = _required_long_row_text(
            row,
            "session",
            context="session-level long export",
        )
        session_index = str(row.get("session_index", "") or "")
        group_key = (pid, session_raw, session_index)
        demo_keys = set(row.get("__demographic_keys__", []))
        if group_key not in by_session:
            session_row: dict[str, Any] = {
                "participant_id": pid,
                "session": session_raw,
                "row_group_unique": f"{pid}|{session_raw}",
                "row_key_unique": f"{pid}|{session_raw}",
            }
            if "session_index" in row:
                session_row["session_index"] = row.get("session_index")
            by_session[group_key] = session_row

        session_row = by_session[group_key]
        segment_raw = _required_long_row_text(
            row,
            "segment",
            context="session-level long export",
        )
        segment_prefix = segment_prefix_map[(segment_raw,)]
        for key, value in row.items():
            if key in _STRUCTURAL_KEYS:
                continue
            if key in demo_keys:
                existing = session_row.get(key)
                if key in session_row and existing != value:
                    raise ValueError(
                        "Conflicting demographic value while building session-level "
                        f"long export for participant {pid!r}, session "
                        f"{session_raw!r}, column {key!r}."
                    )
                session_row[key] = value
                continue
            output_key = f"{segment_prefix}_{key}"
            if output_key in session_row and session_row[output_key] != value:
                raise ValueError(
                    "Duplicate session-level export column would overwrite data: "
                    f"{output_key!r} for participant {pid!r}, session "
                    f"{session_raw!r}."
                )
            session_row[output_key] = value

    return list(by_session.values())


def _pivot_to_wide(long_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert long rows (per participant × session × segment) to wide.

    One row per participant.  Metric columns are prefixed with
    ``{session}_{segment}_``.
    """
    by_participant: dict[str, dict[str, Any]] = {}
    prefix_keys: list[tuple[str, str]] = []
    for row in long_rows:
        session_raw = _required_long_row_text(
            row,
            "session",
            context="participant-level wide export",
        )
        # Use the resolved export label, not raw segment_id, for the same
        # reason as _pivot_to_session_rows.
        segment_raw = _required_long_row_text(
            row,
            "segment",
            context="participant-level wide export",
        )
        key = (session_raw, segment_raw)
        if key in prefix_keys:
            continue
        prefix_keys.append(key)
    prefix_map = _resolve_unique_prefix_map(
        prefix_keys,
        lambda identity: f"{str(identity[0])}_{str(identity[1])}",
    )

    for row in long_rows:
        pid = _required_long_row_text(
            row,
            "participant_id",
            context="participant-level wide export",
        )
        session_raw = _required_long_row_text(
            row,
            "session",
            context="participant-level wide export",
        )
        segment_raw = _required_long_row_text(
            row,
            "segment",
            context="participant-level wide export",
        )
        wide_prefix = prefix_map[(session_raw, segment_raw)]
        demo_keys = set(row.get("__demographic_keys__", []))

        if pid not in by_participant:
            by_participant[pid] = {"participant_id": pid}

        for k, v in row.items():
            if k in _STRUCTURAL_KEYS:
                continue
            if k in demo_keys:
                existing = by_participant[pid].get(k)
                if k in by_participant[pid] and existing != v:
                    raise ValueError(
                        "Conflicting demographic value while building "
                        f"participant-level export for participant {pid!r}, "
                        f"column {k!r}."
                    )
                by_participant[pid][k] = v
            else:
                wide_key = f"{wide_prefix}_{k}"
                if wide_key in by_participant[pid] and by_participant[pid][wide_key] != v:
                    raise ValueError(
                        "Duplicate participant-level export column would "
                        f"overwrite data: {wide_key!r} for participant {pid!r}."
                    )
                by_participant[pid][wide_key] = v

    # Emit a per-participant row_key_unique for deduplication
    for pid, wide_row in by_participant.items():
        if "row_key_unique" not in wide_row:
            wide_row["row_key_unique"] = pid
        if "row_group_unique" not in wide_row:
            wide_row["row_group_unique"] = pid
    return list(by_participant.values())
