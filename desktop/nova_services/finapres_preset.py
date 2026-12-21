"""Portable settings for reviewing another Finapres recording."""

from __future__ import annotations

import json
import math
from pathlib import Path

from nova_research.segmenting.contracts import MIN_SEGMENT_DURATION_SEC
from nova_research.segmenting.parsing import normalize_bins
from nova_services.export_service import _atomic_text_write
from nova_services.finapres_processing import (
    finapres_signal_unit,
    is_finapres_measurement,
)
from nova_services.segment_source import (
    SegmentSourceConfig,
    nova_point_marker_events,
    resolve_source_segments,
)
from nova_services.segments import SegmentDef, canonical_block_label, complete_bin_count

MARKER_SOURCES = {"nova_point_markers", "nova_region_markers"}
SETTINGS = ("window_sec", "threshold", "max_gap_sec", "max_gap_beats")
WHOLE_RECORDING = "Whole recording"


def _number(value, *, minimum=0.0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError(f"Expected a finite number, received {value!r}.")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Preset value {value} is outside the supported range.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"Expected a finite number, received {value!r}.")
    return value


def _validate(data):
    if (not isinstance(data, dict) or data.get("format") != "supernova.finapres-preset"
            or type(data.get("version")) is not int or data["version"] != 1):
        raise ValueError("Choose a Physiogazing Finapres preset (version 1).")
    settings = data.get("settings")
    if not isinstance(settings, dict) or set(settings) != set(SETTINGS):
        raise ValueError("The preset needs all four MAD and fill settings.")
    for key in SETTINGS:
        value = _number(settings[key], minimum=0 if key.startswith("max_gap") else 0.01, maximum=100000)
        if key == "max_gap_beats" and not isinstance(value, int):
            raise ValueError("The fill limit in samples must be an integer.")
        if round(value, 2) != value:
            raise ValueError(f"The Finapres control for {key} supports two decimal places.")
    channels = data.get("signals")
    if not isinstance(channels, dict) or not channels or not all(
        isinstance(k, str) and k.strip() and isinstance(v, str) for k, v in channels.items()
    ):
        raise ValueError("The preset needs at least one source-qualified signal with its unit.")
    rows = data.get("blocks")
    if not isinstance(rows, list):
        raise TypeError("Invalid preset block definitions.")
    source = data.setdefault("marker_source", {})
    if not isinstance(source, dict) or set(source) - {
        "source_type", "marker_pair_pattern", "point_marker_duration_sec", "reference_source_tag", "point_end_labels",
    }:
        raise ValueError("Invalid preset marker settings.")
    if source:
        if not isinstance(source.get("source_type"), str) or source["source_type"] not in MARKER_SOURCES:
            raise ValueError("Unknown Finapres marker source.")
        _number(source.get("point_marker_duration_sec", 0))
        if not isinstance(source.get("reference_source_tag", ""), str):
            raise ValueError("Invalid reference source for NOVA markers.")
        config = _marker_config(source)
        if (config.source_type == "nova_point_markers" and config.marker_pair_pattern != "consecutive"
                and config.point_marker_duration_sec <= 0):
            raise ValueError("The NOVA point-marker duration must be positive.")
        if "point_end_labels" in source:
            rules = source["point_end_labels"]
            if (config.source_type != "nova_point_markers" or config.marker_pair_pattern != "consecutive"
                    or not isinstance(rules, dict) or not rules
                    or not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in rules.items())):
                raise ValueError("Invalid ending labels for NOVA point pairs.")
    if data.get("timing") not in ("labels", "fixed") or (source and data["timing"] == "fixed"):
        raise ValueError("Invalid preset block timing mode.")
    if data.get("csv_layout", "both") not in ("both", "wide", "long"):
        raise ValueError("Unknown session CSV layout.")
    labels = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise TypeError("Every preset block needs a label.")
        name = canonical_block_label(row["name"])
        if not name or name in labels:
            raise ValueError(f"Give each preset block a unique label. Repeated or empty label: {name!r}.")
        row["name"] = name
        labels.add(name)
        widths = row.get("bins", [])
        if not isinstance(widths, list):
            raise TypeError(f"The bin widths for {name} must be a list of seconds.")
        row["bins"] = sorted({_number(width, minimum=MIN_SEGMENT_DURATION_SEC) for width in widths})
        has_times = "start_sec" in row or "stop_sec" in row
        if has_times or data["timing"] == "fixed":
            if data["timing"] != "fixed" or not {"start_sec", "stop_sec"} <= row.keys():
                raise ValueError(f"Unexpected or missing fixed times for {name}.")
            lo, hi = _number(row["start_sec"]), _number(row["stop_sec"])
            parent = SegmentDef.create(name, lo, hi)
            parent.validate()
            if any(not complete_bin_count(parent, width) for width in row["bins"]):
                raise ValueError(f"Each bin width for the fixed block {name} must fit inside the block.")
    if "point_end_labels" in source and set(source["point_end_labels"]) != labels:
        raise ValueError("Each preset block needs one verified NOVA ending label.")
    return data


def _marker_config(source):
    settings = dict(source)
    if "point_end_labels" in settings:
        settings["metadata"] = {"point_end_labels": settings.pop("point_end_labels")}
    return SegmentSourceConfig.from_dict(settings)


def _point_end_labels(session, definitions, source):
    endings = {}
    events = {}
    for time, label in nova_point_marker_events(session, source):
        events.setdefault(time, set()).add(canonical_block_label(label))
    for definition in definitions:
        label = canonical_block_label(definition["name"])
        start, stop = definition["start_sec"], definition["stop_sec"]
        end = events.get(stop, set())
        if label not in events.get(start, ()) or len(end) != 1 or "" in end:
            raise ValueError(f"Give the point markers for {label} identifiable starting and ending labels.")
        end_label = next(iter(end))
        if endings.setdefault(label, end_label) != end_label:
            raise ValueError(f"Use one consistent ending label for point-marker block {label}.")
    return endings


def create_finapres_preset(session, selected_ids, settings, definitions, source, *, fixed=False, csv_layout="both"):
    signals = {}
    for key in selected_ids:
        sig = session.signals.get(key)
        if sig is None or not is_finapres_measurement(sig):
            raise ValueError(f"Select native Finapres measurements to save a preset. Unsupported signal: {key}.")
        signals[key] = finapres_signal_unit(sig)
    rows = []
    label_bins = {}
    for definition in definitions:
        name = canonical_block_label(definition["name"])
        bins = normalize_bins(bins_val=definition.get("bins", []))
        if not fixed and label_bins.get(name) == bins:
            continue  # Repeated occurrences can share one labeled bin rule.
        label_bins[name] = bins
        row = {"name": name, "bins": bins}
        if fixed:
            row.update(start_sec=definition["start_sec"], stop_sec=definition["stop_sec"])
        rows.append(row)
    markers = {}
    if source and source.source_type in MARKER_SOURCES:
        markers = {"source_type": source.source_type, "marker_pair_pattern": source.marker_pair_pattern,
                   "point_marker_duration_sec": source.point_marker_duration_sec,
                   "reference_source_tag": source.reference_source_tag}
        if rows and source.source_type == "nova_point_markers" and source.marker_pair_pattern == "consecutive":
            markers["point_end_labels"] = _point_end_labels(session, definitions, source)
    return _validate({"format": "supernova.finapres-preset", "version": 1, "settings": dict(settings),
                      "signals": signals, "blocks": rows, "timing": "fixed" if fixed else "labels",
                      "marker_source": markers, "csv_layout": csv_layout})


def write_finapres_preset(path, preset):
    payload = json.dumps(_validate(preset), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    _atomic_text_write(path, lambda handle: handle.write(payload))


def read_finapres_preset(path):
    def reject_duplicate_keys(pairs):
        record = {}
        for key, value in pairs:
            if key in record:
                raise ValueError(f"Finapres preset contains the duplicate key {key!r}.")
            record[key] = value
        return record

    try:
        return _validate(json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicate_keys))
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid Finapres preset value: {exc}") from exc


def is_whole_recording_preset(preset):
    return (preset["timing"] == "labels" and not preset["marker_source"]
            and [row["name"] for row in preset["blocks"]] == [WHOLE_RECORDING])


def has_whole_recording_block(rows, duration):
    return (len(rows) == 1 and rows[0]["name"] == WHOLE_RECORDING
            and rows[0]["start_sec"] == 0 and math.isclose(rows[0]["stop_sec"], duration))


def resolve_preset_blocks(preset, session, definitions, source, duration, *, new_session=False,
                          replace_local=False):
    """Keep local boundaries and attach bin widths by condition label."""
    notes = []
    rows = [dict(d) for d in definitions]
    whole_only = has_whole_recording_block(rows, duration)
    labels = {row["name"]: row for row in preset["blocks"]}
    marker_source = preset["marker_source"]
    automatic = not rows or whole_only or source.source_type in MARKER_SOURCES
    if is_whole_recording_preset(preset) and (automatic or replace_local):
        if not whole_only:
            rows = [SegmentDef.create(WHOLE_RECORDING, 0.0, duration).to_dict()]
        source = SegmentSourceConfig()
    elif marker_source and automatic:
        config = _marker_config(marker_source)
        if (config.source_type == "nova_point_markers" and config.marker_pair_pattern == "consecutive"
                and "point_end_labels" not in marker_source):
            notes.append("This preset has no ending labels for NOVA point pairs. Verify this recording’s blocks manually.")
        else:
            markers = resolve_source_segments(config, session)
            if markers or "point_end_labels" in marker_source:
                # Preserve local annotations for markers already displayed in the editor.
                local = {(d["name"], d["start_sec"], d["stop_sec"]): d for d in rows}
                rows = [local.get((s.name, s.start_sec, s.stop_sec), s.to_dict()) for s in markers]
                source = config
    elif preset["timing"] == "fixed" and (whole_only or not rows):
        has_markers = bool(session.segment_regions) or (
            session.markers_df is not None and not session.markers_df.empty
        )
        if has_markers:
            notes.append("This recording has markers. Select its labeled blocks in Analysis Segments.")
        elif any(row["stop_sec"] > duration for row in labels.values()):
            notes.append("Fixed preset intervals exceed this recording. Define its local blocks.")
        else:
            rows = [{**row, "source": "manual"} for row in labels.values()]
            source = SegmentSourceConfig()
    if (new_session and source.source_type in MARKER_SOURCES and labels
            and any(canonical_block_label(row["name"]) in labels for row in rows)):
        rows = [row for row in rows if canonical_block_label(row["name"]) in labels]
    missing = set(labels)
    for row in rows:
        name = canonical_block_label(row["name"])
        if name not in labels:
            continue
        missing.discard(name)
        parent = SegmentDef.create(name, row["start_sec"], row["stop_sec"])
        widths = []
        for width in labels[name]["bins"]:
            if complete_bin_count(parent, width):
                widths.append(width)
            else:
                notes.append(f"{name}: {width:g} s bins do not fit its local interval.")
        row["bins"] = widths
    if missing:
        notes.append("Define or import local blocks, then reapply the preset: " + ", ".join(sorted(missing)) + ".")
    return source, rows, notes
