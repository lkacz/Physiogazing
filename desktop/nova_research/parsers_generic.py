"""
Generic text/CSV parser for arbitrary delimited files.

Handles user-configurable layout including:
- Arbitrary delimiters (comma, tab, semicolon, auto-detect)
- Comma-as-decimal-separator (European locale)
- Sparse / interleaved data (smartphone sensor files where each row
  only fills one sensor group)
- Optional marker column extraction
- No-header mode with auto-generated column names
- Encoding fallback chain
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd

from nova_research.parsed_recording import (
    MarkerEvent,
    ParsedChannel,
    ParsedRecording,
)

logger = logging.getLogger(__name__)

# Encoding fallback chain (defined locally, not imported from parsers.py)
_ENCODING_CHAIN: list[str] = ["utf-8-sig", "utf-8", "cp1252", "cp1250", "latin-1"]


@dataclass
class GenericTextConfig:
    """Configuration for the generic text/CSV parser.

    Attributes
    ----------
    header_row : int | None
        0-based row index of the header.  ``None`` means no header
        (auto-generate ``Col_0, Col_1, ...``).
    data_start_row : int
        0-based row index where data begins (after header/metadata).
    delimiter : str
        Column delimiter.  Use ``"auto"`` for auto-detection.
    decimal_separator : str
        Decimal separator character.  ``","`` triggers comma-to-dot
        replacement on numeric columns.
    encoding : str
        File encoding, or ``"auto"`` for fallback chain.
    time_column : str | None
        Name of the column containing timestamps (seconds).
        ``None`` means no time column — use ``sampling_rate`` instead.
    sampling_rate : float | None
        Uniform sampling rate (Hz).  Used when there is no time column.
    marker_column : str | None
        Name of a column containing event markers / annotations.
    columns_to_import : list[str]
        If non-empty, only import these signal columns (plus time/marker).
    """

    header_row: int | None = 0
    data_start_row: int = 1
    delimiter: str = ","
    decimal_separator: str = "."
    encoding: str = "auto"
    time_column: str | None = None
    sampling_rate: float | None = None
    marker_column: str | None = None
    columns_to_import: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "header_row": self.header_row,
            "data_start_row": self.data_start_row,
            "delimiter": self.delimiter,
            "decimal_separator": self.decimal_separator,
            "encoding": self.encoding,
            "time_column": self.time_column,
            "sampling_rate": self.sampling_rate,
            "marker_column": self.marker_column,
            "columns_to_import": list(self.columns_to_import),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GenericTextConfig:
        """Deserialize from a plain dictionary.

        Missing keys fall back to dataclass defaults.
        """
        defaults = cls()
        return cls(
            header_row=d.get("header_row", defaults.header_row),
            data_start_row=d.get("data_start_row", defaults.data_start_row),
            delimiter=d.get("delimiter", defaults.delimiter),
            decimal_separator=d.get("decimal_separator", defaults.decimal_separator),
            encoding=d.get("encoding", defaults.encoding),
            time_column=d.get("time_column", defaults.time_column),
            sampling_rate=d.get("sampling_rate", defaults.sampling_rate),
            marker_column=d.get("marker_column", defaults.marker_column),
            columns_to_import=list(
                d.get("columns_to_import", defaults.columns_to_import)
            ),
        )


# ── internal helpers ─────────────────────────────────────────────────


def _read_file(file_path: str, encoding: str) -> str:
    """Read file contents, with encoding fallback when encoding='auto'."""
    # Guard against extremely large files (>2 GB) to prevent OOM
    _MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024  # 2 GB
    file_size = os.path.getsize(file_path)
    if file_size > _MAX_FILE_SIZE:
        raise ValueError(
            f"File '{file_path}' is {file_size / (1024**3):.1f} GB, which "
            f"exceeds the maximum supported size of 2 GB."
        )

    if encoding != "auto":
        with open(file_path, "r", encoding=encoding) as fh:
            return fh.read()

    last_err: Exception | None = None
    tried: list[str] = []
    for enc in _ENCODING_CHAIN:
        try:
            with open(file_path, "r", encoding=enc) as fh:
                return fh.read()
        except (UnicodeDecodeError, UnicodeError) as exc:
            tried.append(enc)
            last_err = exc

    raise UnicodeDecodeError(
        "multi-encoding",
        b"",
        0,
        0,
        f"Failed to decode '{file_path}' with any of the tried encodings "
        f"({', '.join(tried)}).  Last error: {last_err}",
    )


def _auto_detect_delimiter(line: str) -> str:
    """Detect delimiter from a header/data line.

    Checks tab, semicolon, and comma — returns whichever appears most.
    """
    candidates = [("\t", line.count("\t")),
                  (";", line.count(";")),
                  (",", line.count(","))]
    # Sort by count descending; break ties by preferring tab > semicolon > comma
    candidates.sort(key=lambda x: x[1], reverse=True)
    if candidates[0][1] > 0:
        return candidates[0][0]
    # Fallback: comma
    return ","


def _split_delimited_line(line: str, delimiter: str) -> list[str]:
    """Split one delimited line using standard CSV quote semantics."""
    try:
        return next(csv.reader([line], delimiter=delimiter, strict=True))
    except csv.Error as exc:
        raise ValueError(f"Check the header quotes and delimiter ({exc}).") from exc


def _numeric_values(series: pd.Series) -> pd.Series:
    """Use the original decimal strings for a round-trip float64 conversion."""
    valid = pd.to_numeric(series, errors="coerce").notna()
    return series.where(valid, np.nan).astype(np.float64)


def _is_marker_null(val: str) -> bool:
    """Return True if a marker value should be treated as absent."""
    v = val.strip().lower()
    return v in ("", "nan", "none", "null", "na", "n/a")


# ── main parser ──────────────────────────────────────────────────────


def parse_generic_text(
    file_path: str,
    config: GenericTextConfig,
    *,
    on_error: str = "raise",
) -> ParsedRecording:
    """Parse a generic delimited text file into a ParsedRecording.

    Parameters
    ----------
    file_path : str
        Path to the text/CSV file.
    config : GenericTextConfig
        User-defined layout configuration.

    Returns
    -------
    ParsedRecording
        Parsed channels, markers, and metadata.

    Raises
    ------
    ValueError
        If no numeric signal columns are found after parsing.
    """
    file_path = str(file_path)
    if on_error not in {"raise", "skip", "nan"}:
        raise ValueError("on_error must be one of 'raise', 'skip', or 'nan'")
    for field_name, value in (
        ("header_row", config.header_row),
        ("data_start_row", config.data_start_row),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError(f"{field_name} must be a non-negative integer or None")
    if config.data_start_row is None or (
        config.header_row is not None and config.header_row >= config.data_start_row
    ):
        raise ValueError("The first data row must follow the header row.")
    if config.marker_column is not None and config.marker_column == config.time_column:
        raise ValueError("Choose different columns for time and markers.")
    if config.delimiter != "auto" and len(config.delimiter) != 1:
        raise ValueError("delimiter must be one character or 'auto'")
    if config.decimal_separator not in {".", ","}:
        raise ValueError("decimal_separator must be '.' or ','")
    if config.time_column is None:
        if config.sampling_rate is None:
            configured_rate = None
        else:
            try:
                configured_rate = float(config.sampling_rate)
            except (TypeError, ValueError) as exc:
                raise ValueError("sampling_rate must be numeric") from exc
            if not np.isfinite(configured_rate) or configured_rate <= 0.0:
                raise ValueError("sampling_rate must be finite and greater than zero")
    else:
        configured_rate = None

    raw_text = _read_file(file_path, config.encoding)
    lines = raw_text.splitlines()
    if config.header_row is not None and config.header_row >= len(lines):
        raise ValueError(
            f"header_row {config.header_row} is outside the {len(lines)}-row file"
        )

    # ── resolve delimiter ────────────────────────────────────────────
    delimiter = config.delimiter
    if delimiter == "auto":
        # Use the header line (or first data line) for detection
        detect_line_idx = (
            config.header_row if config.header_row is not None else config.data_start_row
        )
        if detect_line_idx < len(lines):
            delimiter = _auto_detect_delimiter(lines[detect_line_idx])
        else:
            delimiter = ","

    # ── build data block ─────────────────────────────────────────────
    data_lines = lines[config.data_start_row:]
    data_text = "\n".join(data_lines)

    if not data_text.strip():
        raise ValueError(
            f"No data rows found in '{file_path}' starting from row "
            f"{config.data_start_row}."
        )

    import_warnings: list[str] = []
    import_diagnostics: list[dict[str, Any]] = []
    bad_rows: list[list[str]] = []

    # A missing closing quote can swallow all subsequent sample rows.
    reader = csv.reader(StringIO(data_text), delimiter=delimiter, strict=True)
    split_data_rows = []
    blank_row = None
    try:
        for row in reader:
            if not row or (len(row) == 1 and row[0].isspace()):
                blank_row = config.data_start_row + reader.line_num - 1
                continue
            if blank_row is not None and configured_rate is not None:
                raise ValueError(
                    f"At a fixed sample rate, blank row {blank_row} makes later times "
                    "ambiguous. Use NA for a missing sample or remove spacing rows."
                )
            split_data_rows.append(row)
    except csv.Error as exc:
        raise ValueError(
            f"Check the quotes and delimiter near row "
            f"{config.data_start_row + reader.line_num - 1} ({exc})."
        ) from exc
    row_widths = [len(row) for row in split_data_rows]
    min_data_width = min(row_widths, default=0)
    max_data_width = max(row_widths, default=0)

    # ── determine column names ───────────────────────────────────────
    if config.header_row is not None:
        header_line = lines[config.header_row]
        col_names = [
            c.strip() for c in _split_delimited_line(header_line, delimiter)
        ]
    else:
        # No header — size from the first data row.  Rows that are wider than
        # that stay detectable as structurally malformed lines.
        n_cols = len(split_data_rows[0]) if split_data_rows else 0
        col_names = [f"Col_{i}" for i in range(n_cols)]

    # Uniformly-wider data is a header/data width mismatch, not a set of bad
    # rows.  A trailing delimiter is the common, harmless form of it: the
    # surplus column is entirely empty and is dropped further down once pandas
    # has parsed it into an all-NaN column.  Surplus fields that carry actual
    # values mean the header cannot describe the file, which is never safe to
    # guess through.
    if col_names and min_data_width > len(col_names):
        surplus_carries_data = any(
            field.strip()
            for row in split_data_rows
            for field in row[len(col_names):]
        )
        if surplus_carries_data:
            message = (
                f"'{file_path}' has {max_data_width} data field(s) but the "
                f"header defines {len(col_names)} column(s); the surplus "
                f"field(s) carry data that cannot be aligned to a column name."
            )
            if on_error == "raise":
                raise ValueError(message)
            import_warnings.append(message)
            import_diagnostics.append(
                {
                    "severity": "warning",
                    "code": "column_count_mismatch",
                    "message": message,
                    "header_columns": len(col_names),
                    "data_columns": max_data_width,
                }
            )
        col_names = col_names + [
            f"Unnamed_{index}"
            for index in range(len(col_names), max_data_width)
        ]

    # Name any blank header cell so it survives as a real column instead of
    # colliding with another blank name, which pandas rejects outright.
    col_names = [
        name if name else f"Unnamed_{index}"
        for index, name in enumerate(col_names)
    ]

    if len(set(col_names)) != len(col_names):
        raise ValueError("Duplicate column names are not supported")

    # Do not let a dataframe parser infer an index from surplus fields.
    # Normalize every record against its header before assigning column names.
    width = len(col_names)
    rows = []
    for fields in split_data_rows:
        if config.time_column is not None and not any(field.strip() for field in fields):
            continue
        if len(fields) == width:
            rows.append(fields)
        elif len(fields) < width:
            rows.append(fields + [None] * (width - len(fields)))
        elif any(field.strip() for field in fields[width:]):
            if on_error == "raise":
                raise ValueError(
                    f"A row in '{file_path}' has {len(fields)} data fields but "
                    f"the header defines {width}; surplus values cannot be "
                    "aligned to a column name."
                )
            bad_rows.append(fields)
            if configured_rate is not None:
                rows.append([None] * width)
        else:
            rows.append(fields[:width])
    df = pd.DataFrame(rows, columns=col_names)
    if bad_rows:
        message = (
            f"Skipped {len(bad_rows)} structurally malformed row(s) of "
            f"{len(data_lines)} source row(s) while parsing '{file_path}'."
        )
        if configured_rate is not None:
            message += " Their fixed-rate sample slots are preserved as missing."
        import_warnings.append(message)
        import_diagnostics.append(
            {
                "severity": "warning",
                "code": "malformed_rows_skipped",
                "message": message,
                "count": len(bad_rows),
                "source_row_count": len(data_lines),
                "mode": on_error,
            }
        )

    # Drop unnamed trailing columns that are all-NaN
    for col in list(df.columns):
        if str(col).startswith("Unnamed") and df[col].fillna("").str.strip().eq("").all():
            df.drop(columns=[col], inplace=True)

    # ── handle comma-as-decimal-separator ────────────────────────────
    if config.decimal_separator == ",":
        for col in df.columns:
            if col != config.marker_column:
                # Only replace commas if the column looks numeric after replacement
                replaced = df[col].astype(str).str.replace(",", ".", regex=False)
                converted = pd.to_numeric(replaced, errors="coerce")
                # If replacement rescued at least some values, use it
                if converted.notna().sum() > pd.to_numeric(df[col], errors="coerce").notna().sum():
                    df[col] = replaced

    # ── identify special columns ─────────────────────────────────────
    time_col = config.time_column
    marker_col = config.marker_column
    if time_col is not None and time_col not in df.columns:
        raise ValueError(
            f"Configured time column '{time_col}' is missing from '{file_path}'."
        )
    if marker_col is not None and marker_col not in df.columns:
        raise ValueError(
            f"Configured marker column '{marker_col}' is missing from '{file_path}'."
        )

    # ── extract time array ───────────────────────────────────────────
    time_array: np.ndarray | None = None
    if time_col is not None:
        time_series = _numeric_values(df[time_col])
        time_array = time_series.to_numpy(dtype=np.float64)
        n_nan_time = int(np.isnan(time_array).sum())
        if n_nan_time > 0:
            raise ValueError(
                f"Time column '{time_col}' contains {n_nan_time} non-numeric "
                f"entries.  Please ensure all time values are numeric."
            )
        n_inf_time = int(np.isinf(time_array).sum())
        if n_inf_time > 0:
            raise ValueError(
                f"Time column '{time_col}' contains {n_inf_time} infinite "
                f"values.  Please ensure all time values are finite."
            )

    # ── determine signal columns ─────────────────────────────────────
    exclude_cols: set[str] = set()
    if time_col is not None:
        exclude_cols.add(time_col)
    if marker_col is not None:
        exclude_cols.add(marker_col)

    signal_cols = [c for c in df.columns if c not in exclude_cols]

    # Apply columns_to_import filter
    if config.columns_to_import:
        import_set = set(config.columns_to_import)
        missing_requested = sorted(import_set - set(df.columns))
        if missing_requested:
            raise ValueError(
                f"Configured signal column(s) are missing from '{file_path}': "
                f"{missing_requested}."
            )
        signal_cols = [c for c in signal_cols if c in import_set]

    # ── coerce signal columns to numeric ─────────────────────────────
    numeric_cols: list[str] = []
    for col in signal_cols:
        raw_series = df[col]
        raw_text_values = raw_series.astype("string").str.strip().str.lower()
        absent_mask = raw_series.isna() | raw_text_values.isin(
            ["", "na", "n/a", "nan", "none", "null"]
        )
        presence_mask = ~absent_mask
        coerced = _numeric_values(raw_series)
        missing_count = int(absent_mask.sum())
        if missing_count:
            message = (
                f"Channel {col!r} preserves {missing_count} explicit missing "
                "source value(s) as NaN."
            )
            import_warnings.append(message)
            import_diagnostics.append(
                {
                    "severity": "warning",
                    "code": "missing_signal_values_preserved_as_nan",
                    "message": message,
                    "channel": str(col),
                    "count": missing_count,
                }
            )
        nonfinite_mask = pd.Series(
            presence_mask.to_numpy()
            & ~np.isfinite(coerced.to_numpy(dtype=np.float64)),
            index=coerced.index,
        )
        bad_count = int(nonfinite_mask.sum())
        if bad_count:
            coerced.loc[nonfinite_mask] = np.nan
            message = (
                f"Channel {col!r} preserves {bad_count} non-numeric or "
                "non-finite source value(s) as NaN."
            )
            import_warnings.append(message)
            import_diagnostics.append(
                {
                    "severity": "warning",
                    "code": "invalid_signal_values_preserved_as_nan",
                    "message": message,
                    "channel": str(col),
                    "count": bad_count,
                }
            )
        if np.isfinite(coerced.to_numpy(dtype=np.float64)).any():
            df[col] = coerced
            numeric_cols.append(col)
        else:
            message = f"Column {col!r} contains no finite numeric values and was skipped."
            logger.warning(message)
            import_warnings.append(message)
            import_diagnostics.append(
                {
                    "severity": "warning",
                    "code": "non_numeric_signal_column_skipped",
                    "message": message,
                    "channel": str(col),
                }
            )

    if not numeric_cols:
        raise ValueError(
            f"No numeric signal columns found in '{file_path}'.  "
            f"All columns contained non-numeric data after parsing."
        )

    # ── build channels ───────────────────────────────────────────────
    channels: list[ParsedChannel] = []

    for col in numeric_cols:
        series = df[col]
        # Every source row belongs to the channel's time geometry.  Missing
        # cells remain NaN rather than compressing the axis and changing
        # completeness denominators or cross-channel alignment.
        samples = series.to_numpy(dtype=np.float64)

        if time_array is not None:
            # Use per-sample timestamps from the time column
            ts = time_array.copy()
            if len(ts) > 1 and np.any(np.diff(ts) <= 0.0):
                raise ValueError(
                    f"Time values for channel '{col}' must be strictly increasing."
                )
            channels.append(
                ParsedChannel(
                    name=col,
                    samples=samples,
                    timestamps=ts,
                )
            )
        elif configured_rate is not None:
            channels.append(
                ParsedChannel(
                    name=col,
                    samples=samples,
                    sampling_rate=configured_rate,
                )
            )
        else:
            raise ValueError(
                "Neither time_column nor sampling_rate is configured.  "
                "Please specify a time column or a fixed sampling rate."
            )

    # ── extract markers ──────────────────────────────────────────────
    markers: list[MarkerEvent] = []
    if marker_col is not None:
        _marker_vals = df[marker_col].astype(str).str.strip().to_numpy()
        _marker_indices = np.arange(len(_marker_vals))
        for _i in _marker_indices:
            raw_marker = _marker_vals[_i]
            if _is_marker_null(raw_marker):
                continue
            if time_array is not None:
                t = float(time_array[_i])
            elif configured_rate is not None:
                t = float(_i) / configured_rate
            else:
                t = 0.0
            markers.append(MarkerEvent(time_sec=t, label=raw_marker))

    # ── assemble result ──────────────────────────────────────────────
    return ParsedRecording(
        channels=channels,
        markers=markers,
        metadata={
            "generic_text_config": config.to_dict(),
            "resolved_delimiter": delimiter,
            "source_data_rows": len(data_lines),
            "parsed_data_rows": len(df),
            "skipped_malformed_rows": len(bad_rows),
        },
        source_format="generic_text",
        file_paths=[file_path],
        import_warnings=import_warnings,
        import_diagnostics=import_diagnostics,
    )
