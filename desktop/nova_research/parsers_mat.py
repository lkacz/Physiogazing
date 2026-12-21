"""Integrity-preserving LabChart ``.mat`` parser."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import scipy.io

from nova_research.parsed_recording import MarkerEvent, ParsedChannel, ParsedRecording

logger = logging.getLogger(__name__)

_REQUIRED_KEYS = {"titles", "data", "samplerate", "datastart", "dataend"}
_MATLAB_DAY_SEC = 86400.0


def _decode_scalar_text(value: Any, *, field: str) -> str:
    """Decode one MATLAB string/cell value without exposing ndarray reprs."""

    arr = np.asarray(value)
    if arr.dtype.kind == "O":
        if arr.size != 1:
            raise ValueError(
                f"LabChart .mat {field} cell contains {arr.size} values; "
                "expected one string."
            )
        return _decode_scalar_text(arr.ravel()[0], field=field)
    if arr.dtype.kind in "US":
        values = arr.ravel().tolist()
        decoded: list[str] = []
        for item in values:
            if isinstance(item, bytes):
                try:
                    decoded.append(item.decode("utf-8"))
                except UnicodeDecodeError:
                    decoded.append(item.decode("latin-1"))
            else:
                decoded.append(str(item))
        # A MATLAB char vector is stored as one character per element.  scipy
        # also produces a scalar/one-element array for an already-decoded row.
        text = "".join(decoded) if all(len(item) <= 1 for item in decoded) else decoded[0]
        return text.replace("\x00", "").strip()
    if arr.dtype.kind in "iu":
        codepoints = arr.ravel().astype(np.int64)
        if np.any((codepoints < 0) | (codepoints > 0x10FFFF)):
            raise ValueError(f"LabChart .mat {field} contains invalid character codes")
        return "".join(chr(int(code)) for code in codepoints if code).strip()
    raise ValueError(f"LabChart .mat {field} is not a supported string array")


def _decode_matlab_strings(raw: Any, *, field: str) -> list[str]:
    """Decode MATLAB char matrices, string vectors, and cell arrays."""

    arr = np.asarray(raw)
    if arr.ndim == 0:
        return [_decode_scalar_text(arr, field=field)]
    if arr.dtype.kind == "O":
        return [_decode_scalar_text(value, field=field) for value in arr.ravel()]
    if arr.dtype.kind in "US" and arr.ndim == 2:
        flattened = arr.ravel().tolist()
        char_matrix = all(len(str(value)) <= 1 for value in flattened)
        if char_matrix:
            return [
                _decode_scalar_text(arr[row, :], field=field)
                for row in range(arr.shape[0])
            ]
    if arr.dtype.kind in "iu" and arr.ndim == 2:
        return [
            _decode_scalar_text(arr[row, :], field=field)
            for row in range(arr.shape[0])
        ]
    if arr.dtype.kind not in "US":
        raise ValueError(f"LabChart .mat {field} is not a supported string array")
    return [_decode_scalar_text(value, field=field) for value in arr.ravel()]


def _as_real_numeric(name: str, raw: Any) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"LabChart .mat {name} must contain real numeric values")
    return arr.astype(np.float64, copy=False)


def _as_integer_array(name: str, raw: Any) -> np.ndarray:
    arr = _as_real_numeric(name, raw)
    if not np.isfinite(arr).all():
        raise ValueError(f"LabChart .mat {name} contains non-finite values")
    rounded = np.rint(arr)
    if not np.array_equal(arr, rounded):
        raise ValueError(f"LabChart .mat {name} must contain integer values")
    return rounded.astype(np.int64)


def _normalise_channel_block_matrix(
    name: str,
    raw: Any,
    n_channels: int,
) -> np.ndarray:
    """Return a channel x block matrix without guessing ambiguous shapes."""

    arr = np.asarray(raw)
    if arr.ndim == 0:
        if n_channels == 1:
            return arr.reshape(1, 1)
        raise ValueError(f"LabChart .mat {name} must be a channel/block matrix")
    if arr.ndim == 1:
        if n_channels == 1:
            return arr.reshape(1, -1)
        if arr.size == n_channels:
            return arr.reshape(n_channels, 1)
        raise ValueError(
            f"LabChart .mat {name} has {arr.size} values for "
            f"{n_channels} channel(s); cannot map channel ranges."
        )
    if arr.ndim == 2:
        if arr.shape[0] == n_channels:
            return arr
        if arr.shape[1] == n_channels:
            return arr.T
        raise ValueError(
            f"LabChart .mat {name} shape {arr.shape} does not match "
            f"{n_channels} channel(s)."
        )
    raise ValueError(
        f"LabChart .mat {name} must be one- or two-dimensional; "
        f"got shape {arr.shape}."
    )


def _normalise_parameter_matrix(
    name: str,
    raw: Any,
    *,
    n_channels: int,
    n_blocks: int,
    integer: bool = False,
) -> np.ndarray:
    """Normalize scalar/per-channel/channel-by-block LabChart metadata."""

    raw_arr = np.asarray(raw)
    if raw_arr.size == 1:
        matrix = np.full((n_channels, n_blocks), raw_arr.ravel()[0])
    else:
        matrix = _normalise_channel_block_matrix(name, raw_arr, n_channels)
        if matrix.shape[1] == 1 and n_blocks > 1:
            matrix = np.repeat(matrix, n_blocks, axis=1)
        if matrix.shape != (n_channels, n_blocks):
            raise ValueError(
                f"LabChart .mat {name} shape {matrix.shape} does not match "
                f"channel/block shape {(n_channels, n_blocks)}."
            )
    return (
        _as_integer_array(name, matrix)
        if integer
        else _as_real_numeric(name, matrix)
    )


def _normalise_block_vector(
    name: str,
    raw: Any,
    *,
    n_blocks: int,
    allow_scalar_broadcast: bool,
) -> np.ndarray:
    arr = _as_real_numeric(name, raw).ravel()
    if arr.size == 1 and n_blocks > 1 and allow_scalar_broadcast:
        arr = np.repeat(arr, n_blocks)
    if arr.size != n_blocks:
        raise ValueError(
            f"LabChart .mat {name} has {arr.size} value(s) for "
            f"{n_blocks} block(s)."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"LabChart .mat {name} contains non-finite values")
    return arr


def _matlab_datenum_to_datetime(value: float) -> datetime:
    return (
        datetime.fromordinal(int(value))
        + timedelta(days=value % 1)
        - timedelta(days=366)
    )


def parse_mat(file_path: str) -> ParsedRecording:
    """Parse a LabChart MATLAB export without collapsing record geometry."""

    try:
        mat = scipy.io.loadmat(file_path, squeeze_me=False, struct_as_record=True)
    except Exception as exc:
        raise ValueError(f"Cannot read .mat file: {exc}") from exc

    missing = _REQUIRED_KEYS - set(mat.keys())
    if missing:
        raise ValueError(
            "Not a LabChart .mat export: missing "
            f"{', '.join(repr(key) for key in sorted(missing))}"
        )

    titles = _decode_matlab_strings(mat["titles"], field="titles")
    if not titles or any(not title for title in titles):
        raise ValueError("LabChart .mat titles contains an empty channel name")
    n_channels = len(titles)

    raw_data = np.asarray(mat["data"])
    if raw_data.dtype.kind not in "biuf":
        raise ValueError("LabChart .mat data must contain real numeric values")
    if raw_data.ndim > 2 or (
        raw_data.ndim == 2 and raw_data.shape[0] > 1 and raw_data.shape[1] > 1
    ):
        raise ValueError(
            "LabChart .mat data must be a flat vector stored as a row or "
            "column. Refusing to flatten a multi-dimensional data matrix "
            f"with shape {raw_data.shape}; channel ranges would be ambiguous."
        )
    data_is_integer = raw_data.dtype.kind in "biu"
    data = raw_data.ravel()

    datastart = _normalise_channel_block_matrix(
        "datastart", mat["datastart"], n_channels
    )
    dataend = _normalise_channel_block_matrix(
        "dataend", mat["dataend"], n_channels
    )
    datastart = _as_integer_array("datastart", datastart)
    dataend = _as_integer_array("dataend", dataend)
    if datastart.shape != dataend.shape:
        raise ValueError(
            "LabChart .mat datastart and dataend shapes differ: "
            f"{datastart.shape} vs {dataend.shape}."
        )
    n_blocks = datastart.shape[1]
    if n_blocks < 1:
        raise ValueError("LabChart .mat declares no recording blocks")

    samplerates = _normalise_parameter_matrix(
        "samplerate",
        mat["samplerate"],
        n_channels=n_channels,
        n_blocks=n_blocks,
    )

    scaling_present = "scaleoffset" in mat or "scaleunits" in mat
    if ("scaleoffset" in mat) != ("scaleunits" in mat):
        raise ValueError(
            "LabChart .mat 16-bit calibration is incomplete: scaleoffset and "
            "scaleunits must either both be present or both be absent."
        )
    scaleoffset: np.ndarray | None = None
    scaleunits: np.ndarray | None = None
    if scaling_present:
        scaleoffset = _normalise_parameter_matrix(
            "scaleoffset", mat["scaleoffset"],
            n_channels=n_channels, n_blocks=n_blocks,
        )
        scaleunits = _normalise_parameter_matrix(
            "scaleunits", mat["scaleunits"],
            n_channels=n_channels, n_blocks=n_blocks,
        )
        if not np.isfinite(scaleoffset).all() or not np.isfinite(scaleunits).all():
            raise ValueError("LabChart .mat calibration contains non-finite values")
        if np.any(scaleunits == 0.0):
            raise ValueError("LabChart .mat scaleunits contains a zero multiplier")
    elif data_is_integer:
        raise ValueError(
            "LabChart .mat contains integer sample data without scaleoffset/"
            "scaleunits calibration; refusing to export ADC counts as physical units."
        )

    unit_labels = (
        _decode_matlab_strings(mat["unittext"], field="unittext")
        if "unittext" in mat
        else []
    )
    if "unittextmap" in mat:
        if not unit_labels:
            raise ValueError("LabChart .mat has unittextmap but no unittext labels")
        unit_map = _normalise_parameter_matrix(
            "unittextmap", mat["unittextmap"],
            n_channels=n_channels, n_blocks=n_blocks, integer=True,
        )
    elif not unit_labels:
        unit_map = np.full((n_channels, n_blocks), -1, dtype=np.int64)
    elif len(unit_labels) == 1:
        unit_map = np.ones((n_channels, n_blocks), dtype=np.int64)
    elif len(unit_labels) == n_channels:
        unit_map = np.repeat(
            np.arange(1, n_channels + 1, dtype=np.int64)[:, None],
            n_blocks,
            axis=1,
        )
    else:
        raise ValueError(
            "LabChart .mat unittext labels cannot be mapped unambiguously "
            "without unittextmap."
        )

    if n_blocks > 1 and "blocktimes" not in mat:
        raise ValueError(
            "LabChart .mat has multiple blocks but no blocktimes vector; "
            "record gaps cannot be reconstructed safely."
        )
    if "blocktimes" in mat:
        blocktimes = _normalise_block_vector(
            "blocktimes", mat["blocktimes"], n_blocks=n_blocks,
            allow_scalar_broadcast=False,
        )
        if np.any(np.diff(blocktimes) <= 0.0):
            raise ValueError("LabChart .mat blocktimes must be strictly increasing")
        block_starts_sec = (blocktimes - blocktimes[0]) * _MATLAB_DAY_SEC
    else:
        blocktimes = None
        block_starts_sec = np.zeros(1, dtype=np.float64)

    tickrates = _normalise_block_vector(
        "tickrate", mat.get("tickrate", np.array([[1.0]])),
        n_blocks=n_blocks, allow_scalar_broadcast=True,
    )
    if np.any(tickrates <= 0.0):
        raise ValueError("LabChart .mat tickrate must be greater than zero")

    if "firstsampleoffset" in mat:
        first_sample_offsets = _normalise_parameter_matrix(
            "firstsampleoffset", mat["firstsampleoffset"],
            n_channels=n_channels, n_blocks=n_blocks,
        )
        if not np.isfinite(first_sample_offsets).all():
            raise ValueError("LabChart .mat firstsampleoffset contains non-finite values")
        if np.any(first_sample_offsets != 0.0):
            raise ValueError(
                "LabChart .mat contains non-zero firstsampleoffset values. "
                "Their time base is not defined by the standard export metadata, "
                "so importing them would risk a shifted signal."
            )

    channels: list[ParsedChannel] = []
    diagnostics: list[dict[str, Any]] = []
    block_durations = np.zeros(n_blocks, dtype=np.float64)
    for channel_idx, name in enumerate(titles):
        block_samples: list[np.ndarray] = []
        block_timestamps: list[np.ndarray] = []
        active_units: list[str] = []
        active_blocks: list[int] = []
        rates: list[float] = []
        previous_end = -np.inf

        for block_idx in range(n_blocks):
            start_one_based = int(datastart[channel_idx, block_idx])
            end_one_based = int(dataend[channel_idx, block_idx])
            if start_one_based <= 0 or end_one_based <= 0:
                if not (start_one_based <= 0 and end_one_based <= 0):
                    raise ValueError(
                        f"LabChart .mat channel {name!r} block {block_idx + 1} "
                        "has only one inactive data bound."
                    )
                continue

            rate = float(samplerates[channel_idx, block_idx])
            if not np.isfinite(rate) or rate <= 0.0:
                raise ValueError(
                    f"LabChart .mat channel {name!r} block {block_idx + 1} "
                    f"has data bounds but invalid samplerate {rate!r}."
                )
            start_idx = start_one_based - 1
            if start_idx < 0 or end_one_based > data.size or start_idx >= end_one_based:
                raise ValueError(
                    f"LabChart .mat channel {name!r} block {block_idx + 1} "
                    f"has invalid data range {start_one_based}:{end_one_based} "
                    f"for {data.size} samples."
                )

            values = data[start_idx:end_one_based].astype(np.float64)
            if scaling_present:
                assert scaleoffset is not None and scaleunits is not None
                values = (
                    values + scaleoffset[channel_idx, block_idx]
                ) * scaleunits[channel_idx, block_idx]
            if np.isinf(values).any():
                raise ValueError(
                    f"LabChart .mat channel {name!r} block {block_idx + 1} "
                    "contains infinite calibrated sample values."
                )

            unit_index = int(unit_map[channel_idx, block_idx])
            if unit_index == -1:
                unit = ""
            elif 1 <= unit_index <= len(unit_labels):
                unit = unit_labels[unit_index - 1]
            else:
                raise ValueError(
                    f"LabChart .mat channel {name!r} block {block_idx + 1} "
                    f"references unittext index {unit_index}, but only "
                    f"{len(unit_labels)} unit label(s) are present."
                )

            start_sec = float(block_starts_sec[block_idx])
            duration = len(values) / rate
            if start_sec < previous_end - max(1e-6, 1.0 / rate * 1e-6):
                raise ValueError(
                    f"LabChart .mat channel {name!r} block {block_idx + 1} "
                    "overlaps the preceding block in time."
                )
            previous_end = start_sec + duration
            block_durations[block_idx] = max(block_durations[block_idx], duration)
            block_samples.append(values)
            block_timestamps.append(start_sec + np.arange(len(values)) / rate)
            active_units.append(unit)
            active_blocks.append(block_idx + 1)
            rates.append(rate)

        if not block_samples:
            diagnostics.append(
                {
                    "severity": "info",
                    "code": "empty_channel_skipped",
                    "message": f"Channel {name!r} has no declared samples.",
                    "channel": name,
                }
            )
            continue
        if len(set(active_units)) != 1:
            raise ValueError(
                f"LabChart .mat channel {name!r} changes physical unit across "
                f"blocks {active_blocks}: {active_units}."
            )

        samples = np.concatenate(block_samples)
        if n_blocks == 1:
            channel = ParsedChannel(
                name=name,
                unit=active_units[0],
                samples=samples,
                sampling_rate=rates[0],
            )
        else:
            channel = ParsedChannel(
                name=name,
                unit=active_units[0],
                samples=samples,
                timestamps=np.concatenate(block_timestamps),
            )
        channels.append(channel)

    if not channels:
        raise ValueError("LabChart .mat contains no importable signal channels")

    markers: list[MarkerEvent] = []
    marker_details: list[dict[str, Any]] = []
    has_comments = "comtext" in mat or "com" in mat
    if ("comtext" in mat) != ("com" in mat):
        raise ValueError("LabChart .mat comments require both comtext and com arrays")
    if has_comments:
        comment_texts = _decode_matlab_strings(mat["comtext"], field="comtext")
        comments = _as_real_numeric("com", mat["com"])
        if comments.ndim != 2 or comments.shape[1] < 5:
            raise ValueError(
                "LabChart .mat com must be a rows-by-5 comment mapping matrix"
            )
        for row_idx, row in enumerate(comments):
            integer_columns = row[[0, 1, 3, 4]]
            if not np.isfinite(integer_columns).all() or not np.array_equal(
                integer_columns, np.rint(integer_columns)
            ):
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} has a non-integer "
                    "channel/block/type/text mapping."
                )
            channel_ref, block_ref, comment_type, text_ref = (
                int(row[0]), int(row[1]), int(row[3]), int(row[4])
            )
            tick = float(row[2])
            if channel_ref != -1 and not 1 <= channel_ref <= n_channels:
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} references "
                    f"invalid channel {channel_ref}."
                )
            if not 1 <= block_ref <= n_blocks:
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} references "
                    f"invalid block {block_ref}."
                )
            if not 1 <= text_ref <= len(comment_texts):
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} references "
                    f"invalid comtext index {text_ref}."
                )
            if not np.isfinite(tick) or tick < 0.0:
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} has invalid tick {tick!r}."
                )
            if tick and "tickrate" not in mat:
                raise ValueError(
                    "LabChart .mat has no tickrate for timed comments. "
                    "Re-export with tickrate to locate markers in seconds."
                )
            relative_sec = tick / tickrates[block_ref - 1]
            block_duration = block_durations[block_ref - 1]
            if block_duration > 0.0 and relative_sec > block_duration + 1e-6:
                raise ValueError(
                    f"LabChart .mat comment row {row_idx + 1} lies beyond "
                    f"block {block_ref} duration."
                )
            label = comment_texts[text_ref - 1]
            if not label:
                diagnostics.append(
                    {
                        "severity": "warning",
                        "code": "empty_comment_skipped",
                        "message": f"Comment row {row_idx + 1} has an empty label.",
                        "row": row_idx + 1,
                    }
                )
                continue
            time_sec = float(block_starts_sec[block_ref - 1] + relative_sec)
            markers.append(MarkerEvent(time_sec=time_sec, label=label))
            marker_details.append(
                {
                    "time_sec": time_sec,
                    "channel": channel_ref,
                    "block": block_ref,
                    "comment_type": comment_type,
                    "text_index": text_ref,
                }
            )

    metadata: dict[str, Any] = {
        "calibration_applied": bool(scaling_present),
        "block_count": n_blocks,
        "block_start_offsets_sec": block_starts_sec.tolist(),
        "block_durations_sec": block_durations.tolist(),
    }
    if blocktimes is not None:
        try:
            metadata["start_datetime"] = _matlab_datenum_to_datetime(
                float(blocktimes[0])
            ).isoformat()
        except (ValueError, OverflowError) as exc:
            raise ValueError(
                "LabChart .mat blocktimes contains an invalid MATLAB datenum"
            ) from exc
        metadata["block_datetimes"] = [
            _matlab_datenum_to_datetime(float(value)).isoformat()
            for value in blocktimes
        ]
    if marker_details:
        metadata["marker_details"] = marker_details

    warning_messages = [
        str(diag["message"])
        for diag in diagnostics
        if diag.get("severity") == "warning"
    ]
    return ParsedRecording(
        channels=channels,
        markers=markers,
        metadata=metadata,
        source_format="labchart_mat",
        file_paths=[file_path],
        import_warnings=warning_messages,
        import_diagnostics=diagnostics,
    )
