"""Prepare portable LabChart review catalogs using Physiogazing's reader and Tier 1.

A study can supply identities, phase definitions and a reference comparison.
The default uses file stems and acquisition blocks or a SegmentSchedule.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

from nova_research.auto_mapping import suggest_category
from nova_research.parsers_adicht import AdichtReader
from nova_research.signal_registry import SignalCategory
from nova_services.tier1_model import RawSignalSeries


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_bytes(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


def publish_bytes(path: Path, payload: bytes) -> None:
    """Atomically publish a new file created with the destination folder's ACL."""
    staged = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    stream = staged.open("xb")
    try:
        with stream:
            stream.write(payload)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)


def channel_role(name, mapping):
    """Use explicit name -> role mappings first and the app's classifier otherwise."""
    if mapping is not None:
        return mapping.get(name.casefold(), "other:" + name)
    category = suggest_category(name)
    if category == SignalCategory.ECG_RAW:
        return "ecg"
    if category == SignalCategory.RESPIRATORY:
        return "resp"
    if category == SignalCategory.ACCELEROMETRY:
        axis = name.casefold().strip()[-1:]
        if axis in {"x", "y"}:
            return axis
    return "other:" + name


def _native_markers(record):
    return [
        dict(
            record=record.record,
            label=c.label.strip(),
            time_sec=c.time_sec,
            channel=c.channel,
        )
        for c in record.comments
    ]


def validated_timeline(entry, records):
    """Check cached file-clock times against freshly opened native recording blocks.

    Acquisition blocks and explicit schedules carry a segment_id. Other phase
    boundaries must coincide with native comments in their own block. The one
    exception is a terminal fragment, bounded by the end of acquisition.
    """
    tolerance = 1e-6

    def require(ok, detail):
        if not ok:
            raise ValueError(
                f"Stale LabChart catalog. {detail}. Prepare the catalog again."
            )

    def number(x):
        return type(x) in (float, int) and np.isfinite(x)

    def same(x, y):
        return number(x) and abs(x - y) <= tolerance

    require(isinstance(entry, dict), "Invalid recording entry")
    blocks = entry.get("records")
    require(
        isinstance(blocks, list) and len(blocks) == len(records) > 0,
        "Record count mismatch",
    )
    markers = []
    for block, rec in zip(blocks, records):
        started = rec.started.isoformat() if rec.started else None
        require(
            isinstance(block, dict)
            and type(block.get("record")) is int
            and block["record"] == rec.record
            and same(block.get("offset"), rec.offset)
            and same(block.get("duration"), rec.duration)
            and block.get("started", started) == started,
            f"Record {rec.record} clock mismatch",
        )
        markers.extend(_native_markers(rec))

    stored = entry.get("comments")
    require(
        isinstance(stored, list) and len(stored) == len(markers),
        "Comment count mismatch",
    )
    for index, (old, marker) in enumerate(zip(stored, markers), 1):
        require(
            isinstance(old, dict)
            and type(old.get("record")) is int
            and all(old.get(k) == marker[k] for k in ("record", "channel", "label"))
            and same(old.get("time_sec"), marker["time_sec"]),
            f"Comment {index} disagrees with native recording",
        )

    def bounds(row, kind):
        require(isinstance(row, dict), f"Invalid {kind}")
        rid, a, b = row.get("record"), row.get("start_sec"), row.get("stop_sec")
        require(type(rid) is int and 1 <= rid <= len(records), f"Unknown {kind} record")
        rec = records[rid - 1]
        lo, hi = rec.offset - tolerance, rec.offset + rec.duration + tolerance
        require(
            number(a) and number(b) and lo <= a < b <= hi,
            f"Invalid {kind} bounds in record {rid}",
        )
        for field, value in (
            ("record_start_sec", a - rec.offset),
            ("record_stop_sec", b - rec.offset),
            ("duration_sec", b - a),
        ):
            require(
                field not in row or same(row[field], value),
                f"Inconsistent {kind} {field}",
            )
        return rec, a, b

    def identity(row):
        return tuple(
            row.get(k) for k in ("record", "session_id", "phase_id", "segment_id")
        )

    declared = entry.get("phases", [])
    require(isinstance(declared, list), "Invalid phase list")
    fragment = entry.get("fragment")
    phases = list(declared)
    if fragment is not None:
        phases.append(fragment)
    for index, phase in enumerate(phases):
        rec, a, b = bounds(phase, "phase")
        partial = index == len(declared)
        require(
            phase.get("incomplete_phase", partial) is partial,
            "Invalid phase completion flag",
        )
        if partial:
            require(
                rec is records[-1] and same(b, rec.offset + rec.duration),
                "Fragment must end at the final recording boundary",
            )
        phases[index] = phase.copy()
        if not phase.get("segment_id"):
            for field in ("start_sec",) if partial else ("start_sec", "stop_sec"):
                t = phase[field]
                matches = {c.time_sec for c in rec.comments if same(t, c.time_sec)}
                require(
                    len(matches) == 1,
                    f"Phase boundary {t} lacks a native comment in record {rec.record}",
                )
                phases[index][field] = matches.pop()
        if partial:
            phases[index]["incomplete_phase"] = True
            phases[index]["stop_sec"] = rec.offset + rec.duration

    for table, kind in (("minutes", "minute"), ("phase_results", "phase result")):
        rows = entry.get(table, [])
        require(isinstance(rows, list), f"Invalid {kind} list")
        seen = set()
        for row in rows:
            _, a, b = bounds(row, kind)
            minute = row.get("minute_in_phase")
            if table == "minutes":
                require(
                    type(minute) is int and minute > 0 and same(b - a, 60),
                    "Invalid minute index or duration",
                )
            else:
                require(minute is None, "Unexpected minute in phase result")
            if "phases" not in entry and fragment is None:
                continue  # Older minute-only catalogs have no declared phase anchors.
            matches = [i for i, p in enumerate(phases) if identity(p) == identity(row)]
            require(len(matches) == 1, f"Missing or ambiguous phase for {kind}")
            key = matches[0], minute
            require(key not in seen, f"Duplicate {kind} in phase")
            seen.add(key)
            phase = phases[matches[0]]
            partial = bool(phase.get("incomplete_phase"))
            expected_start = phase["start_sec"] + (60 * (minute - 1) if minute else 0)
            require(
                same(a, expected_start)
                and b <= phase["stop_sec"] + tolerance
                and (minute is not None or (not partial and same(b, phase["stop_sec"])))
                and row.get("incomplete_phase", partial) is partial
                and (
                    "period" not in row
                    or "period" not in phase
                    or row["period"] == phase["period"]
                ),
                f"Inconsistent {kind} relative to declared phase",
            )
    return markers, phases


def inspect_file(path, *, person_id, mapping=None):
    entry = dict(
        file=path.name,
        person_id=person_id,
        bytes=path.stat().st_size,
        sha256=file_hash(path),
    )
    try:
        records, markers, empty = [], [], []
        with AdichtReader(path) as reader:
            for rec in reader.records:
                channels = {}
                for ch in rec.channels:
                    if ch.n == 0:
                        empty.append([rec.record, ch.name])
                        continue
                    key = channel_role(ch.name, mapping)
                    if key in channels:
                        raise ValueError(
                            f"Duplicate active channel {key}. Specify channel mapping."
                        )
                    if ch.n is None:
                        data = reader.read(rec.record, ch.index)
                        count, digest = len(data), hashlib.sha256(data).hexdigest()
                    else:
                        count, digest = ch.n, reader.digest(rec.record, ch.index)
                    if count / ch.fs > rec.duration + 1 / ch.fs + 1e-6:
                        raise ValueError(f"{ch.name} exceeds declared block")
                    channels[key] = dict(
                        index=ch.index,
                        name=ch.name,
                        fs=ch.fs,
                        unit=ch.unit,
                        n=count,
                        digest=digest,
                    )
                records.append(
                    dict(
                        record=rec.record,
                        offset=rec.offset,
                        duration=rec.duration,
                        started=rec.started.isoformat() if rec.started else None,
                        channels=channels,
                    )
                )
                markers.extend(_native_markers(rec))
        entry.update(
            records=records,
            comments=markers,
            inactive=empty,
            signature=signature(records, markers),
        )
    except Exception as exc:
        entry["error"] = f"{type(exc).__name__} {exc}"
    return entry


def signature(records, markers):
    normalized = []
    for r in records:
        channels = {
            k: [c[p] for p in ("fs", "n", "unit", "digest")]
            for k, c in r["channels"].items()
        }
        normalized.append({**r, "channels": channels})
    return hashlib.sha256(json_bytes([normalized, markers])).hexdigest()


def select(entries):
    groups = {}
    for e in entries:
        if e.get("error"):
            continue
        groups.setdefault((e["person_id"], e["signature"]), []).append(e)
    items = []
    for (pid, sig), versions in sorted(groups.items()):
        # Prefer an unedited original when exported samples are identical.
        ordered = sorted(versions, key=lambda a: (len(a["file"]), a["file"].lower()))
        item = dict(
            ordered[0],
            copies=[x["file"] for x in ordered[1:]],
            key=f"{identity_key(pid)}_{sig[:16]}",
            conflict=sum(k[0] == pid for k in groups) > 1,
        )
        items.append(item)
    return items


def identity_key(pid):
    if isinstance(pid, int):
        return f"{pid:03d}"
    return "f" + hashlib.sha256(str(pid).encode()).hexdigest()[:16]


def windows(phase):
    """Complete observed minutes on the file clock, never across acquisition gaps."""
    a, b = phase["start_sec"], phase["stop_sec"]
    if not phase.get("incomplete_phase"):
        yield dict(phase, minute_in_phase=None)
    for i in range(int((b - a + 1e-8) // 60)):
        yield dict(
            phase,
            minute_in_phase=i + 1,
            start_sec=a + 60 * i,
            stop_sec=a + 60 * (i + 1),
        )


def read_raw(reader, block, key):
    ch = block["channels"][key]
    return reader.read(block["record"], ch["index"], expected=ch)


def _raw_series(reader, block, key):
    ch = block["channels"][key]
    data = read_raw(reader, block, key)
    return RawSignalSeries(
        f"adicht:{block['record']}:{ch['index']}",
        ch["name"],
        "adicht",
        ch["fs"],
        len(data),
        data,
        metadata={"unit": ch["unit"]},
    )


def _process(job):
    from nova_services.tier1_pipeline import analyze_review_block

    item, segments, source, output, motion_limits_mv = job
    path = source / item["file"]
    if path.resolve().parent != source or file_hash(path) != item["sha256"]:
        raise ValueError(f"{path.name} changed after inventory")
    rows, arrays = [], {}
    with AdichtReader(path) as reader:
        for block in item["records"]:
            rid = block["record"]
            signals = {
                k: _raw_series(reader, block, k)
                for k in ("ecg", "resp", "x", "y")
                if k in block["channels"]
            }
            if not signals:
                raise ValueError(
                    f"{path.name}, record {rid} needs a supported signal mapping"
                )
            analysis = analyze_review_block(
                **signals, motion_limits_mv=motion_limits_mv
            )
            block["processing_params"] = analysis.processing_params
            del signals
            for key in (
                "beat_sec",
                "beat_valid",
                "hr_bpm",
                "breath_sec",
                "breath_valid",
                "resp_bpm",
                "resp_depth",
                "motion_sec",
                "motion_mv",
                "motion_x_mv",
                "motion_y_mv",
                "motion_issues",
            ):
                if key in analysis.arrays:
                    arrays[f"{rid}_{key}"] = np.asarray(analysis.arrays[key])
            for w in segments:
                if w["record"] != rid:
                    continue
                a, b = w["start_sec"] - block["offset"], w["stop_sec"] - block["offset"]
                if a < -1e-7 or b > block["duration"] + 1e-7 or not a < b:
                    raise ValueError("Segment exceeds record")
                row = dict(
                    person_id=item["person_id"],
                    recording=item["key"],
                    source_file=item["file"],
                    sequence=item.get("order"),
                    **w,
                    duration_sec=b - a,
                )
                row.setdefault("incomplete_phase", False)
                row.update(analysis.summary(a, b))
                row["record_start_sec"], row["record_stop_sec"] = a, b
                row["protocol_flags"] = ";".join(item["flags"])
                for key, value in list(row.items()):
                    if isinstance(value, np.generic):
                        row[key] = value.item()
                    if isinstance(row[key], float) and not np.isfinite(row[key]):
                        row[key] = None
                rows.append(row)
    if len(rows) != len(segments):
        raise ValueError("A segment refers to a missing acquisition block")
    dest = output / (item["key"] + ".npz")
    np.savez(dest, **arrays)
    item["cache_sha256"] = file_hash(dest)
    return item, rows


def build_catalog(
    source,
    target,
    entries,
    items,
    *,
    workers=1,
    window_factory=windows,
    motion_limits_mv=None,
    presentation=None,
    compare=None,
    study_files=(),
):
    """Publish a verified run. Study callbacks execute in the parent process."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if not items:
        raise ValueError("No readable candidates")
    if target.parent != source.parent or target == source:
        raise ValueError("Use a separate review folder alongside the source folder")
    target.mkdir(exist_ok=True, parents=True)
    from nova_research import adicht_reader, belt_motion, ecg_rate
    from nova_services import tier1_pipeline
    from respbelt import config, preprocessing, utils

    paths = [
        Path(m.__file__) for m in (
            adicht_reader, belt_motion, ecg_rate, tier1_pipeline, config, preprocessing, utils
        )
    ]
    paths.append(Path(__file__))
    if getattr(sys, "frozen", False):
        # A PyInstaller build embeds the module bytecode in its executable.
        paths = [Path(sys.executable)]
    paths.extend(study_files)
    versions = {p: version(p) for p in ("scipy", "numpy", "adi-reader")}
    sources = {p.name: file_hash(p) for p in paths}
    tag = hashlib.sha256(
        json_bytes([sources, versions, items, motion_limits_mv])
    ).hexdigest()[:16]
    # This directory persists across accounts. On Windows mkdtemp sets a
    # private ACL that prevents other users of the review folder reading it.
    output = target / f"run_{tag}_{uuid4().hex[:12]}"
    output.mkdir(mode=0o777 if os.name == "nt" else 0o700)
    jobs = []
    for item in items:
        phases = list(item["phases"])
        if item.get("fragment"):
            phases.append(item["fragment"])
        segments = [w for phase in phases for w in window_factory(phase)]
        jobs.append((item, segments, source, output, motion_limits_mv))
    rows = []

    def collect(results):
        for i, (item, batch) in enumerate(results):
            items[i] = item
            rows.extend(batch)
            if (i + 1) % 10 == 0:
                print(i + 1, "recordings processed", flush=True)

    if workers == 1:
        collect(map(_process, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            collect(pool.map(_process, jobs))
    minutes = [r for r in rows if r["minute_in_phase"] is not None]
    phases = [r for r in rows if r["minute_in_phase"] is None]
    if compare is not None:
        write_rows(output / "pulse_check.csv", compare(minutes))
    write_rows(output / "minutes.csv", minutes)
    write_rows(output / "phases.csv", phases)
    for it in items:
        it["minutes"] = [r for r in minutes if r["recording"] == it["key"]]
        it["phase_results"] = [r for r in phases if r["recording"] == it["key"]]
    write_rows(
        output / "sources.csv",
        [
            dict(
                person_id=e.get("person_id"),
                file=e["file"],
                bytes=e["bytes"],
                sha256=e["sha256"],
                status=e.get("error")
                or (
                    "review"
                    if any(it["file"] == e["file"] for it in items)
                    else "identical active signals, markers and timing"
                ),
                signature=e.get("signature"),
            )
            for e in entries
        ],
    )
    (output / "sources.json").write_bytes(json_bytes(entries))
    if any(file_hash(p) != sources[p.name] for p in paths):
        raise RuntimeError(
            "The analysis code changed during batch processing. Rerun before review."
        )
    index = dict(
        schema=1,
        run=output.name,
        algorithms=sources,
        dependencies=versions,
        items=items,
        source_folder=source.name,
        presentation=presentation or {},
        engine="nova_services.tier1_pipeline.analyze_review_block",
        motion_limits_mv=motion_limits_mv,
    )
    payload = json_bytes(index)
    (output / "catalog.json").write_bytes(payload)
    publish_bytes(target / "catalog.json", payload)
    print(
        output, len(items), "recordings", len(phases), "phases", len(minutes), "minutes"
    )
    return output


def _phases(records, schedule):
    if schedule is None:
        return [
            dict(
                record=b["record"],
                start_sec=b["offset"],
                stop_sec=b["offset"] + b["duration"],
                session_id=f"Block {b['record']}",
                phase_id="Recording",
                segment_id=f"block-{b['record']}",
            )
            for b in records
        ]
    from nova_services.segment_schedule import resolve_segments_for_source

    phases = []
    for segment in resolve_segments_for_source(schedule, "adicht"):
        blocks = [
            b
            for b in records
            if b["offset"] <= segment.start_sec
            and segment.stop_sec <= b["offset"] + b["duration"] + 1e-7
        ]
        if len(blocks) != 1:
            raise ValueError(f"{segment.name} must fit inside one acquisition block")
        rid = blocks[0]["record"]
        # Time changes must never attach an existing minute note to another window.
        identity = [rid, segment.id, segment.start_sec, segment.stop_sec]
        uid = hashlib.sha256(json_bytes(identity)).hexdigest()[:16]
        phases.append(
            dict(
                record=rid,
                start_sec=segment.start_sec,
                stop_sec=segment.stop_sec,
                session_id=f"Block {rid}",
                phase_id=segment.name,
                segment_id=uid,
            )
        )
    if not phases or len({p["segment_id"] for p in phases}) != len(phases):
        raise ValueError("Expected distinct scheduled segments")
    return phases


def prepare_folder(source, target, *, mapping=None, schedule=None, workers=1):
    """Build a review from arbitrary file stems without assuming a study protocol."""
    source = Path(source).resolve()
    paths = sorted(
        p for p in source.iterdir() if p.suffix.lower() == ".adicht" and p.is_file()
    )
    if not paths:
        raise ValueError("No .adicht files in source directory")
    entries = [inspect_file(p, person_id=p.stem, mapping=mapping) for p in paths]
    for e in entries:
        if e.get("error"):
            raise ValueError(f"{e['file']}: {e['error']}")
    items = select(entries)
    for it in items:
        it.update(order="", flags=[], phases=_phases(it["records"], schedule))
    return build_catalog(source, target, entries, items, workers=workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "target", type=Path, help="Review folder alongside the source folder"
    )
    parser.add_argument(
        "--channel", action="append", help="Explicit role=name, repeat for each channel"
    )
    parser.add_argument(
        "--schedule", type=Path, help="Physiogazing SegmentSchedule on the file clock"
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    mapping = {}
    for pair in args.channel or ():
        key, _, name = pair.partition("=")
        if (
            key not in {"ecg", "resp", "x", "y", "pressure"}
            or not name.strip()
            or name.strip().casefold() in mapping
        ):
            parser.error("Use a distinct channel name for ecg, resp, x, y or pressure.")
        mapping[name.strip().casefold()] = key
    schedule = None
    if args.schedule:
        from nova_services.segment_schedule import load_segment_schedule

        schedule = load_segment_schedule(args.schedule)
    prepare_folder(
        args.source,
        args.target,
        mapping=mapping or None,
        schedule=schedule,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
