"""
CSV parsers for NOVA.

Handles the various CSV export formats produced by registered signal
sources.  File-type detection is delegated to the signal registry;
each source profile declares its own detection patterns.

Key complexities handled:
- Multi-encoding fallback (BOM, cp1250, latin-1)
- Metadata preamble before the header row
- Semicolon-delimited data with trailing delimiters
- Interleaved rows in Basic Nova (BP row + IBI/HR row ~13 ms apart)
- Comma-as-decimal-separator in some locales
"""

from __future__ import annotations

import csv
import logging
import os
from io import StringIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from nova_research.signal_registry import (
    get_all_file_type_detectors,
    get_file_type_detection_order,
    get_time_column,
)
from nova_research.sources.finapres import (
    ENCODING_CHAIN,
    IDENTITY_FIELDS,
    SIGNAL_DESCRIPTORS,
    canonical_nova_metadata_key,
)

logger = logging.getLogger(__name__)

# ── file-type detection (registry-backed) ───────────────────────────

# Detection order from registered sources (e.g. region_markers before markers).
_DETECTION_ORDER: List[str] = get_file_type_detection_order()


def detect_file_type(filename: str) -> str:
    """Detect the file type from its filename using registered source profiles.

    Parameters
    ----------
    filename : str
        Basename or full path of the CSV file.

    Returns
    -------
    str
        One of the registered file-type keys, or ``"unknown"``.
    """
    basename = os.path.basename(filename)
    detectors = get_all_file_type_detectors()
    # Use ordered detection to avoid false matches
    for type_name in _DETECTION_ORDER:
        detector = detectors.get(type_name)
        if detector is not None and detector(basename):
            return type_name
    # Try any remaining detectors not in the ordered list
    for type_name, detector in detectors.items():
        if type_name not in _DETECTION_ORDER and detector(basename):
            return type_name
    return "unknown"


# ── encoding fallback ───────────────────────────────────────────────

def read_with_encoding_fallback(
    filepath: str, *, encoding: str | None = None,
    diagnostics: list[dict[str, object]] | None = None,
) -> str:
    """Read a text file trying multiple encodings.

    Parameters
    ----------
    filepath : str
        Path to the file.
    encoding : str, optional
        Decode strictly with this encoding instead of trying the fallback chain.
    diagnostics : list, optional
        Record ambiguous legacy decoding for the import notes.

    Returns
    -------
    str
        Decoded file content.

    Raises
    ------
    UnicodeDecodeError
        If none of the encodings in ``ENCODING_CHAIN`` succeed.
    """
    _MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB
    file_size = os.path.getsize(filepath)
    if file_size > _MAX_FILE_SIZE:
        raise ValueError(
            f"File '{filepath}' is {file_size / (1024**3):.1f} GB, which "
            f"exceeds the maximum supported size of 2 GB."
        )

    last_err: Optional[Exception] = None
    tried: List[str] = []
    for enc in ([encoding] if encoding else ENCODING_CHAIN):
        try:
            with open(filepath, "r", encoding=enc) as fh:
                text = fh.read()
            if "\x00" in text[:1000]:
                raise ValueError(
                    f"File '{filepath}' appears to be binary (contains null bytes)."
                )
            if not encoding and diagnostics is not None and not enc.startswith("utf-8"):
                diagnostics.append({
                    "severity": "warning",
                    "code": "legacy_text_encoding",
                    "encoding": enc,
                    "message": (
                        f"Decoded {os.path.basename(filepath)} as {enc}. Check participant and marker text. "
                        "If characters look wrong, save a copy as UTF-8 in the source application and reopen it."
                    ),
                })
            return text
        except (UnicodeDecodeError, UnicodeError) as exc:
            if encoding:
                raise
            tried.append(enc)
            last_err = exc
    raise UnicodeDecodeError(
        "multi-encoding",
        b"",
        0,
        0,
        f"Failed to decode '{filepath}' with any of the tried encodings "
        f"({', '.join(tried)}).  The file may use an unsupported encoding.  "
        f"Please re-save the file as UTF-8 and try again.  "
        f"Last error: {last_err}",
    )


# ── header detection ────────────────────────────────────────────────

def find_header_row(text_lines: List[str], time_column: str | None = None) -> int:
    """Find the 0-based line index containing the time-column header.

    Parameters
    ----------
    text_lines : list[str]
        Lines of the CSV file.
    time_column : str, optional
        Name of the time column to search for.  Defaults to the
        registered source's time column (typically ``"Time(sec)"``).

    Returns
    -------
    int
        Index of the header line.

    Raises
    ------
    ValueError
        If no header row is found.
    """
    if time_column is None:
        time_column = get_time_column()
    for idx, line in enumerate(text_lines):
        if time_column in line:
            return idx
    raise ValueError(f"No header row containing '{time_column}' found in file")


# ── metadata parser ─────────────────────────────────────────────────

def parse_metadata(text_lines: List[str], header_row: int) -> Dict[str, str]:
    """Extract metadata key-value pairs from lines before the header.

    Finapres metadata format (lines 0..header_row-1):
    - Line 0: ``NOVAScope : <firmware>``
    - Line 1: ``Serial number : <serial>``
    - Line 2: ``Hardware config : <config>``
    - Line 3: (blank)
    - Line 4: semicolon-separated field names
    - Line 5: semicolon-separated field values
    - Line 6: (blank)

    Parameters
    ----------
    text_lines : list[str]
        All lines of the file.
    header_row : int
        0-based index of the header line.

    Returns
    -------
    dict[str, str]
        Metadata dictionary.
    """
    meta: Dict[str, str] = {}

    # Marker exports may also declare identity. Only consume values from
    # the preamble, never the first line of the actual data table.
    preamble = iter(text_lines[:header_row])
    for raw in preamble:
        line = raw.strip()
        if not line:
            continue
        key, colon, value = line.partition(":")
        key = canonical_nova_metadata_key(key)
        if colon and key in IDENTITY_FIELDS:
            # Some re-exporters pad a one-cell identity line to the width
            # of the data table. A trailing delimiter does not erase it.
            value = value.strip().rstrip(";\t, ").strip()
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1].replace('""', '"')
            keys, vals = [key], [value]
        elif colon and " : " in line and ";" not in line:
            keys, vals = [key], [value]
        else:
            delimiter = detect_delimiter(line)
            fields = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))
            keys = [canonical_nova_metadata_key(field) for field in fields]
            if IDENTITY_FIELDS.isdisjoint(keys):
                continue
            vals = next(csv.reader([next(preamble, "")], delimiter=delimiter, skipinitialspace=True))
        for k, v in zip(keys, vals):
            v = v.strip()
            if k in IDENTITY_FIELDS and v and meta.get(k) and v != meta[k]:
                raise ValueError(f"Conflicting {k} fields in a Finapres source header.")
            if k:
                meta[k] = v or meta.get(k, "")

    return meta


# ── delimiter detection ─────────────────────────────────────────────

def detect_delimiter(header_line: str) -> str:
    """Detect whether the header uses semicolons or commas.

    Parameters
    ----------
    header_line : str
        The header line of the CSV.

    Returns
    -------
    str
        ``";"`` or ``","``.
    """
    n_semi = header_line.count(";")
    n_comma = header_line.count(",")
    n_tab = header_line.count("\t")
    # Priority tiebreaker: comma > semicolon > tab
    counts = [
        (n_comma, 0, ","),
        (n_semi, 1, ";"),
        (n_tab, 2, "\t"),
    ]
    # Sort by count descending, then by priority ascending (lower = preferred)
    counts.sort(key=lambda x: (-x[0], x[1]))
    return counts[0][2] if counts[0][0] > 0 else ","


# ── lightweight header-only column discovery ─────────────────────────

def _column_names(header_line: str, delimiter: str, filepath: str) -> list[str]:
    """Validate original names before pandas can invent '.1' or 'Unnamed' channels."""
    reader = csv.reader([header_line], delimiter=delimiter, skipinitialspace=True)
    header = [field.strip() for field in next(reader)]
    # NOVA commonly adds delimiters after the final named field. The full
    # parser still rejects any nonempty data fields beyond this width.
    while header and not header[-1]:
        header.pop()
    seen: set[str] = set()
    for position, field in enumerate(header, start=1):
        if not field:
            raise ValueError(f"Blank column header at position {position} in '{filepath}'.")
        if field.casefold() in seen:
            raise ValueError(f"Duplicate column header '{field}' in '{filepath}'.")
        seen.add(field.casefold())
    return header


def read_signal_columns(filepath: str, time_column: str | None = None) -> List[str]:
    """Return column names from a CSV without loading any data.

    Reads only enough lines to find the header row, then splits it.
    Excludes the time column.  This is orders-of-magnitude
    faster than a full :func:`parse_csv` call.
    """
    if time_column is None:
        time_column = get_time_column()
    MAX_LINES = 100  # header is always within first ~20 lines
    last_err: Optional[Exception] = None
    tried: List[str] = []
    raw_lines: List[str] = []
    for enc in ENCODING_CHAIN:
        try:
            with open(filepath, "r", encoding=enc) as fh:
                raw_lines = [fh.readline() for _ in range(MAX_LINES)]
            break
        except (UnicodeDecodeError, UnicodeError) as exc:
            tried.append(enc)
            last_err = exc
    if not raw_lines:
        raise UnicodeDecodeError(
            "multi-encoding",
            b"",
            0,
            0,
            f"Failed to decode header of '{filepath}' with any of the tried "
            f"encodings ({', '.join(tried)}).  Please re-save the file as "
            f"UTF-8 and try again.  Last error: {last_err}",
        )

    # Strip trailing newlines
    text_lines = [ln.rstrip("\n\r") for ln in raw_lines if ln]
    header_idx = find_header_row(text_lines, time_column)
    header_line = text_lines[header_idx]
    delimiter = detect_delimiter(header_line)
    columns = _column_names(header_line, delimiter, filepath)
    return [c for c in columns if c != time_column]


# ── numeric coercion (comma decimals) ───────────────────────────────

def coerce_numeric_with_comma(series: pd.Series) -> pd.Series:
    """Convert a Series to numeric, handling comma-as-decimal-separator.

    First tries standard ``pd.to_numeric``.  If every value is NaN and
    commas are present in the raw strings, replaces commas with dots and
    retries.

    Parameters
    ----------
    series : pd.Series
        Raw string or mixed-type Series.

    Returns
    -------
    pd.Series
        Numeric Series (float64), with unconvertible values as NaN.
    """
    result = pd.to_numeric(series, errors="coerce")
    n_total = len(series)
    n_nan = int(result.isna().sum())
    str_vals = series.astype(str)
    has_commas = str_vals.str.contains(",").any()

    if has_commas and n_nan > 0:
        # Try comma-to-dot replacement on the NaN entries to rescue
        # comma-decimal values that pd.to_numeric missed.
        replaced = str_vals.str.replace(",", ".", regex=False)
        result_replaced = pd.to_numeric(replaced, errors="coerce")
        n_nan_replaced = int(result_replaced.isna().sum())

        if n_nan_replaced < n_nan:
            # Comma replacement rescued some values — use the replaced result.
            # Warn so the user knows locale normalization was applied.
            rescued = n_nan - n_nan_replaced
            logger.warning(
                "Detected %d comma-decimal value(s) in column of %d values. "
                "Replaced commas with dots to parse numeric data. "
                "Ensure consistent decimal separators in source files.",
                rescued, n_total,
            )
            result = result_replaced
        elif n_nan_replaced == n_total:
            logger.warning(
                "Comma-to-dot replacement still yielded all-NaN for column; "
                "values may not be numeric."
            )
    return result


# ── main parser ─────────────────────────────────────────────────────

def _validate_time_values(
    df: pd.DataFrame,
    *,
    time_col: str,
    filepath: str,
) -> None:
    if time_col not in df.columns:
        raise ValueError(f"Required time column {time_col!r} is missing from {filepath!r}")

    # Keep timestamps as text until this conversion. Pandas' numeric
    # inference can turn True/False into 1/0 and round a beat across a
    # half-open segment boundary before validation.
    def seconds(token: object) -> float:
        text = str(token).replace(",", ".")
        try:
            return float(text) if "_" not in text else np.nan
        except ValueError:
            return np.nan

    values = np.fromiter(map(seconds, df[time_col]), dtype=np.float64, count=len(df))
    if not np.isfinite(values).all():
        bad_count = int((~np.isfinite(values)).sum())
        raise ValueError(
            f"Time column {time_col!r} in {filepath!r} contains {bad_count} "
            "non-numeric or non-finite value(s)."
        )
    if len(values) > 1 and np.any(np.diff(values) < 0.0):
        raise ValueError(
            f"Time column {time_col!r} in {filepath!r} moves backwards."
        )
    df[time_col] = values


_MARKER_COLUMNS = ("Label", "RecordingMarker", "Marker", "Region")


def _basic_absence_masks(
    df: pd.DataFrame, blank: pd.DataFrame, time_col: str, diagnostics: list[dict[str, object]],
) -> dict[str, list[bool]]:
    """Distinguish a missing value on a beat from a row on the other clock."""
    measurements = [c for c in blank if c != time_col and c not in _MARKER_COLUMNS]
    timing = [c for c in measurements if c in ("IBI(ms)", "HR AP(bpm)")]
    known = {d.column_name for d in SIGNAL_DESCRIPTORS if d.source_type == "basic"}
    pressure = [c for c in measurements if c in known and c not in timing]
    groups = [cols for cols in (pressure, timing) if cols]
    # Custom columns have no registered clock. Keep each on its original axis.
    groups.extend([c] for c in measurements if c not in known)
    clock_only = blank.drop(columns=time_col).all(axis=1)
    if len(groups) > 1 and clock_only.any():
        count = int(clock_only.sum())
        diagnostics.append({
            "severity": "warning",
            "code": "unassigned_basic_timestamps",
            "message": (
                f"Basic Nova contains {count} timestamp-only row(s) without measurement data. "
                "These rows cannot be assigned to a signal clock and were omitted."
            ),
            "count": count,
        })
    masks = {}
    for cols in groups:
        # A partial row still belongs to each channel on its native clock.
        # A single-clock file also has an unambiguous time for empty rows.
        absent = blank[cols].all(axis=1)
        if len(groups) == 1:
            absent &= ~clock_only
        for col in cols:
            if col not in df:
                continue
            omit = absent
            missing = blank[col] & ~absent
            if missing.any():
                # Another row at this exact time can contain the real value.
                omit = absent | (missing & df[time_col].isin(df.loc[~blank[col], time_col]))
            masks[col] = omit.astype(bool).tolist()
    return masks


def _validate_marker_labels(
    df: pd.DataFrame, filepath: str, diagnostics: list[dict[str, object]],
) -> None:
    """Keep labelled events distinct from blanks, even with multiple aliases."""
    columns = [c for c in _MARKER_COLUMNS if c in df]
    if df.empty:
        return
    labels = pd.Series("", index=df.index, dtype=str)
    for column in columns:
        values = df[column].fillna("").astype(str).str.strip()
        disagree = labels.ne("") & values.ne("") & labels.ne(values)
        if disagree.any():
            raise ValueError(
                f"Conflicting marker labels in '{filepath}'. "
                "Keep one marker label per event before importing."
            )
        labels = labels.where(labels.ne(""), values)
    df[columns[0] if len(columns) == 1 else "Label"] = labels
    count = int(labels.eq("").sum())
    if count:
        diagnostics.append({
            "severity": "warning",
            "code": "unlabelled_marker_events",
            "message": (
                f"{os.path.basename(filepath)} contains {count} marker(s) with no label. "
                "Their timestamps are preserved. Check labels before pairing events."
            ),
            "count": count,
        })


def _attach_parse_diagnostics(
    df: pd.DataFrame,
    diagnostics: list[dict[str, object]],
) -> None:
    df.attrs["import_diagnostics"] = diagnostics
    df.attrs["import_warnings"] = [
        str(item["message"])
        for item in diagnostics
        if item.get("severity") == "warning"
    ]


def parse_csv(
    filepath: str,
    *,
    on_error: str = "raise",
    encoding: str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, str], str]:
    """Parse a CSV export into a DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    encoding : str, optional
        Force a known source encoding for ambiguous legacy exports.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, str], str]
        - DataFrame with numeric columns coerced
        - Metadata dictionary
        - Detected file type string
    """
    filepath = str(filepath)
    if on_error not in {"raise", "skip"}:
        raise ValueError("on_error must be 'raise' or 'skip'")
    diagnostics: list[dict[str, object]] = []
    file_type = detect_file_type(filepath)
    time_col = get_time_column()
    raw_text = read_with_encoding_fallback(filepath, encoding=encoding, diagnostics=diagnostics)
    text_lines = raw_text.splitlines()

    marker_file = file_type in {"markers", "region_markers"}
    try:
        header_row = find_header_row(text_lines, time_col)
    except ValueError as exc:
        raise ValueError(f"{exc} '{os.path.basename(filepath)}'.") from exc
    metadata = parse_metadata(text_lines, header_row)
    delimiter = detect_delimiter(text_lines[header_row])
    header = _column_names(text_lines[header_row], delimiter, filepath)
    source = StringIO("\n".join(text_lines[header_row + 1:]))
    reader = csv.reader(source, delimiter=delimiter, skipinitialspace=True)
    if marker_file and set(_MARKER_COLUMNS).isdisjoint(header):
        raise ValueError(
            f"Missing marker label column in '{filepath}'. "
            "Expected Label, RecordingMarker, Marker or Region."
        )
    # Pandas can silently use the first field as an index when a row has a
    # surplus delimiter, shifting every named channel. Align rows explicitly.
    normalized = StringIO()
    writer = csv.writer(normalized, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    width = len(header)
    skipped_count = 0
    short_count = 0
    previous_line = 0
    for fields in reader:
        if reader.line_num != previous_line + 1:
            # A legal quoted label can span lines. Check only those records
            # strictly because inline NOVA annotations can contain non-CSV
            # quote sequences on otherwise well-formed single lines.
            start = header_row + 1 + previous_line
            record = "\n".join(text_lines[start:header_row + 1 + reader.line_num])
            try:
                next(csv.reader([record], delimiter=delimiter, skipinitialspace=True, strict=True))
            except csv.Error as exc:
                raise ValueError(
                    f"Malformed quoted field at source line {start + 1} in '{filepath}'. "
                    "Check for an unclosed quote."
                ) from exc
        previous_line = reader.line_num
        if not any(field.strip() for field in fields):
            continue
        if len(fields) < width:
            short_count += 1
        if any(field.strip() for field in fields[width:]):
            if on_error == "raise":
                raise ValueError(
                    f"Row ending at source line {header_row + 1 + reader.line_num} "
                    f"in '{filepath}' has more fields than the header. "
                    "Check for populated fields beyond the header or a blank column header."
                )
            skipped_count += 1
            continue
        writer.writerow(fields[:width])
    normalized.seek(0)
    df = pd.read_csv(
        normalized, sep=delimiter, engine="python", skip_blank_lines=False,
        # NA and NULL can be literal protocol labels in a marker file.
        keep_default_na=False, na_values=[""] if marker_file else None,
        dtype={name: str for name in (time_col, *_MARKER_COLUMNS)},
    )
    if short_count:
        diagnostics.append({
            "severity": "warning",
            "code": "short_csv_rows",
            "message": (
                f"{os.path.basename(filepath)} contains {short_count} row(s) with fewer fields than "
                "the header. Trailing fields were treated as blank. Check the source column alignment."
            ),
            "count": short_count,
        })
    if skipped_count:
        diagnostics.append({
            "severity": "warning",
            "code": "malformed_rows_skipped",
            "message": (
                f"Skipped {skipped_count} structurally malformed row(s) "
                f"while parsing {filepath!r}."
            ),
            "count": skipped_count,
        })

    if marker_file:
        df = df.dropna(axis=0, how="all")
        if not df.empty:
            df = df.dropna(axis=1, how="all")
        _validate_time_values(df, time_col=time_col, filepath=filepath)
        _validate_marker_labels(df, filepath, diagnostics)
        _attach_parse_diagnostics(df, diagnostics)
        return df, metadata, file_type

    # ``keep_default_na=False`` preserves the distinction between a blank
    # multiplexed cell and an explicit invalid token such as ``NaN``.  Remove
    # only truly blank trailing columns/rows here.
    blank_cells = df.apply(
        lambda series: series.isna()
        | series.astype("string").str.strip().eq("")
    )
    df = df.loc[~blank_cells.all(axis=1)]
    blank_cells = blank_cells.loc[df.index].reset_index(drop=True)
    df = df.reset_index(drop=True)
    _validate_time_values(df, time_col=time_col, filepath=filepath)
    # Keep the declared schema when NOVA exports a table with no samples.
    if not df.empty:
        empty_columns = blank_cells.all(axis=0)
        omitted = [c for c in df if empty_columns[c] and c not in _MARKER_COLUMNS]
        if omitted:
            diagnostics.append({
                "severity": "warning",
                "code": "empty_signal_columns",
                "message": (
                    f"Skipped channels with only blank values in {os.path.basename(filepath)} "
                    f"({', '.join(omitted)})."
                ),
                "columns": omitted,
            })
        df = df.loc[:, ~empty_columns]

    structural_absence_masks = (
        _basic_absence_masks(df, blank_cells, time_col, diagnostics)
        if file_type == "basic_nova" and not df.empty else {}
    )

    # Coerce numeric columns (handles comma decimals)
    failed_columns: list[str] = []
    for col in df.columns:
        if col == time_col or col in _MARKER_COLUMNS:
            continue
        raw_values = df[col]
        raw_text_values = raw_values.astype("string").str.strip().str.lower()
        absent_mask = raw_values.isna() | raw_text_values.isin(
            ["", "na", "n/a", "nan", "none", "null"]
        )
        original_all_nan = bool(absent_mask.all())
        if col.lower().endswith("(bool)") and raw_text_values.isin(["true", "false"]).any():
            flag_values = raw_text_values.replace({"true": "1", "false": "0"})
            coerced = coerce_numeric_with_comma(flag_values).astype(float)
        elif pd.api.types.is_bool_dtype(raw_values):
            raise ValueError(f"Boolean values in measurement column '{col}' in '{filepath}'.")
        else:
            coerced = coerce_numeric_with_comma(raw_values)
        bad_mask = (~absent_mask).to_numpy() & ~np.isfinite(
            coerced.to_numpy(dtype=np.float64)
        )
        bad_count = int(bad_mask.sum())
        if bad_count:
            coerced.iloc[np.flatnonzero(bad_mask)] = np.nan
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "invalid_signal_values_preserved_as_nan",
                    "message": (
                        f"Column {col!r} preserves {bad_count} non-numeric or "
                        "non-finite source value(s) as NaN."
                    ),
                    "column": str(col),
                    "count": bad_count,
                }
            )
        if coerced.isna().all() and not original_all_nan:
            failed_columns.append(col)
        df[col] = coerced

    if failed_columns:
        raise ValueError(
            f"Numeric coercion failed for column(s) {failed_columns} in "
            f"'{filepath}' — all values became NaN.  These columns appear "
            f"to contain non-numeric text.  Please verify the CSV format "
            f"or remove non-numeric columns before importing."
        )

    _attach_parse_diagnostics(df, diagnostics)
    if structural_absence_masks:
        df.attrs["structural_absence_masks"] = structural_absence_masks
    return df, metadata, file_type
