"""Publish the reviewed samples and their block/bin means as one session export."""

from __future__ import annotations

import csv
import json
import re
import tempfile
import time
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from uuid import uuid4

import numpy as np

from nova_research.segmenting.contracts import SegmentDef
from nova_services.app_metadata import APP_NAME, APP_RELEASE_STAGE, APP_VERSION
from nova_services.export_service import _csv_safe
from nova_services.finapres_means import (
    finapres_mean_rows,
    finapres_sample_use,
    finapres_time_intervals,
    write_finapres_mean_rows,
)
from nova_services.finapres_processing import (
    finapres_filled_mask,
    finapres_mad_assessed_mask,
    finapres_sample_status,
)
from nova_services.finapres_project_export import finapres_project_recording_id
from nova_services.interpolation import fill_support, unsupported_fill_mask
from nova_services.signal_model import SessionSignals
from nova_services.study_service import verify_session_source_hashes
from nova_services.user_exclusions import (
    normalise_user_exclusion_regions,
    signal_exclusion_regions,
    user_exclusion_mask,
)


def _write_samples(
    path: Path, session: SessionSignals, signal_ids: Sequence[str], segments: Sequence[SegmentDef],
    exclusion_regions: list[dict] | None = None,
) -> None:
    """Keep native sample membership separate from time support between observations."""
    bounds = np.array([(s.start_sec, s.stop_sec) for s in segments])
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((
            "session", "signal_id", "sample_index", "time_sec", "original_value", "analysis_value",
            "mad_flag", "filled", "manual_action", "structural_missing", "region_excluded", "region_reasons",
            "used", "status", "mad_assessed", "sample_number",
            "left_anchor_index", "right_anchor_index", "excluded_fill_support", "time_interval_to_next",
        ))
        for signal_id in signal_ids:
            signal = session.signals[signal_id]
            regions = signal_exclusion_regions(exclusion_regions, signal_id)
            times = signal.x_time_sec
            filled = finapres_filled_mask(signal)
            assessed = finapres_mad_assessed_mask(signal)
            edits = signal.metadata["finapres_processing"]["edits"]
            region_excluded = user_exclusion_mask(times, regions)
            unsupported = unsupported_fill_mask(signal, region_excluded, regions) & ~region_excluded
            indices, left, right = fill_support(signal)
            anchors = dict(zip(indices, zip(left, right)))
            eligible, used, _ = finapres_sample_use(signal, bounds, region_excluded, regions)
            intervals = finapres_time_intervals(signal, eligible, regions)
            reasons = np.full(len(times), "", dtype=object)
            for region in regions:
                if region.reason:
                    start, stop = times.searchsorted([region.start_sec, region.stop_sec])
                    prior = reasons[start:stop]
                    reasons[start:stop] = np.where(prior == "", region.reason, prior + " | " + region.reason)
            missing = signal.structural_missing_mask
            session_name, signal_name = _csv_safe(session.session_key), _csv_safe(signal_id)
            for index, (time, original, cleaned) in enumerate(zip(times, signal.y_original, signal.y_cleaned)):
                writer.writerow((
                    session_name, signal_name, index, time,
                    original if np.isfinite(original) else None,
                    cleaned if np.isfinite(cleaned) else None,
                    int(signal.detection_outlier_flags[index]), int(filled[index]),
                    edits.get(index), int(missing is not None and missing[index]), int(region_excluded[index]),
                    _csv_safe(reasons[index]), int(used[index]),
                    "Fill support excluded" if unsupported[index] else finapres_sample_status(signal, index),
                    int(assessed[index]), index + 1,
                    *anchors.get(index, (None, None)), int(unsupported[index]),
                    int(index < len(intervals) and intervals[index]),
                ))


def export_finapres_session(
    directory: Path | str,
    *,
    session: SessionSignals,
    signal_ids: Sequence[str],
    segments: Sequence[SegmentDef],
    exclusion_regions: list[dict] | None = None,
    block_notes: dict[str, str] | None = None,
    layout: str = "long",
) -> Path:
    """Publish the selected means layout(s) and native samples in a fresh directory."""
    hashes = verify_session_source_hashes(session)
    rows = finapres_mean_rows(session, signal_ids, segments, exclusion_regions=exclusion_regions,
                             block_notes=block_notes)
    return _publish_session_csvs(
        directory, session, signal_ids, segments, exclusion_regions, layout, rows,
        session_uid=finapres_project_recording_id(hashes) if hashes else None,
        export_revision=uuid4().hex,
    )


def _rename_session_export(stage: Path, target: Path) -> None:
    """Windows can briefly lock a newly written bundle. Never replace a competing export."""
    for attempt in range(3):
        try:
            stage.rename(target)
            return
        except PermissionError as exc:
            if (getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 2
                    or target.exists() or target.is_symlink()):
                raise
            time.sleep(0.1 * (attempt + 1))


def _publish_session_csvs(
    directory, session, signal_ids, segments, exclusion_regions, layout, rows, *, session_uid, export_revision,
):
    """Write the reviewed means and their source sample table as one bundle."""
    if layout not in ("long", "wide", "short", "both"):
        raise ValueError("Choose long, wide or both means layouts.")
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", session.session_key).strip(" .")[:80]
    with tempfile.TemporaryDirectory(dir=root, prefix=".finapres-export-") as temp:
        stage = Path(temp) / "session"
        stage.mkdir()
        if layout in ("long", "both"):
            write_finapres_mean_rows(stage / "means.csv", rows)
        if layout != "long":
            write_finapres_mean_rows(stage / "means_wide.csv", rows, layout="wide")
        _write_samples(stage / "samples.csv", session, signal_ids, segments, exclusion_regions)
        # Preserve timing, notes and exclusions even in a wide-only export or
        # when an exclusion lies entirely between native samples. Keep source
        # paths and participant names out of the portable manifest.
        windows = {}
        for row in rows:
            if row["segment_id"] not in windows:
                windows[row["segment_id"]] = {key: row[key] for key in (
                    "window_type", "block", "block_id", "block_notes", "segment", "segment_id",
                    "bin_width_sec", "bin_index", "start_sec", "stop_sec",
                )}
        manifest = {
            "format": "supernova.finapres-session", "version": 1,
            "software": {"name": APP_NAME, "version": APP_VERSION, "release_stage": APP_RELEASE_STAGE},
            "sample_policy": rows[0]["sample_policy"], "device_qc_applied": False,
            "mean": "Arithmetic mean of used samples, including fills, with start <= time < stop.",
            "used": "The sample contributes to the arithmetic mean in at least one exported window.",
            "time_weighted_mean": (
                "Integrate linear segments between consecutive eligible samples, including accepted fills. "
                "Clip each trapezoid to the window and divide the area by time_covered_sec. "
                "Endpoints can lie outside the window. No extrapolation. Empty when coverage is zero."
            ),
            "time_interval_to_next": (
                "1 marks an eligible interval from this sample to the next in the same signal, before clipping. "
                "Skip exclusions, missing or rejected samples, recording breaks and intervals longer than "
                "six times the median positive sample interval. The last sample has no next interval."
            ),
            "time_covered_sec": "Sum of eligible interval durations inside the window, in seconds.",
            "time_coverage_pct": "100 times time_covered_sec divided by the full window duration.",
            "fill_policy": "A region covering either anchor or crossing the filled run excludes the fill from means. Anchor indices are zero-based.",
            "session": session.session_key, "session_uid": session_uid, "export_revision": export_revision,
            "layout": layout, "windows": list(windows.values()),
            "original_mean": "Finite source measurements outside exclusion regions, before filtering and manual edits.",
            "review": [
                {key: row[key] for key in ("signal_id", "segment_id", "review_notes", "original_mean",
                                           "n_used", "n_used_assessed", "n_used_device_flagged",
                                           "n_pressure_order_conflicts", "n_fill_support_excluded")}
                for row in rows if row.get("review_notes")
            ],
            "exclusion_regions": [r.to_dict() for r in normalise_user_exclusion_regions(exclusion_regions)],
            "signals": {key: session.signals[key].metadata["finapres_processing"] for key in signal_ids},
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
        )
        for number in count(1):
            target = root / f"Finapres-{label or 'session'}-{number:03d}"
            if target.exists() or target.is_symlink():
                continue
            try:
                _rename_session_export(stage, target)
            except OSError:
                # Another export can publish its completed directory first.
                if target.exists() or target.is_symlink():
                    continue
                raise
            return target
