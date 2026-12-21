"""Single-session block and bin means on the native Finapres sample axes."""
from __future__ import annotations

import csv
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from nova_research.segmenting.contracts import SegmentDef
from nova_services.app_metadata import APP_RELEASE_STAGE, APP_VERSION
from nova_services.export_service import _atomic_text_write, _csv_safe
from nova_services.interpolation import compute_run_break_after_mask, unsupported_fill_mask
from nova_services.finapres_processing import (
    finapres_filled_mask,
    finapres_mad_assessed_mask,
    finapres_signal_unit,
    finapres_review_context,
    finapres_window_review,
)
from nova_services.segments import (
    canonical_block_label,
    compute_segment_masks,
    generated_bin_identity,
)
from nova_services.signal_model import SessionSignals, SignalSeries, source_interval_indices
from nova_services.user_exclusions import signal_exclusion_regions

FINAPRES_SAMPLE_POLICY = "MAD, linear interpolation, manual corrections"
FINAPRES_MEAN_METRICS = ("mean", "time_weighted_mean", "time_covered_sec", "time_coverage_pct")


def finapres_time_intervals(
    signal: SignalSeries, eligible: np.ndarray, exclusion_regions=None,
) -> np.ndarray:
    """Return one flag per native interval, before clipping against any windows.

    Never join observations across a rejected or missing sample. Use the
    dense-clock gap limit even on sparse channels such as BRS, where allowing
    the longer run-break tolerance for detection could give a pause high weight.
    """
    t = signal.x_time_sec
    usable = eligible[:-1] & eligible[1:] & ~compute_run_break_after_mask(t, gap_factor=6.0)
    positions = source_interval_indices(signal)
    if positions is not None:
        usable &= np.diff(positions) == 1
    # Even a sub-beat exclusion can cut an otherwise intact interval.
    for region in signal_exclusion_regions(exclusion_regions, signal.signal_id):
        usable &= ~((t[:-1] < region.stop_sec) & (t[1:] >= region.start_sec))
    return usable


def finapres_time_mean(
    signal: SignalSeries, intervals: np.ndarray, window: SegmentDef,
) -> tuple[float | None, float, float]:
    """Integrate the piecewise-linear trace over its support inside the window.

    A valid interval can straddle a boundary even in a bin with no native
    sample. Clip the line itself, never extend the first or last observation.
    Return the time mean, covered seconds and percentage of the requested span.
    """
    t = signal.x_time_sec
    start, stop = window.start_sec, window.stop_sec
    lo, hi = t.searchsorted((start, stop))
    first = max(0, lo - 1)
    ix = first + np.flatnonzero(intervals[first:hi])
    if not ix.size:
        return None, 0.0, 0.0
    a, b = t[ix], t[ix + 1]
    left, right = np.maximum(start, a), np.minimum(stop, b)
    duration = right - left
    covered = float(np.sum(duration))
    if covered <= 0:
        return None, 0.0, 0.0
    # For a straight line the midpoint value is the exact trapezoid mean.
    fraction = ((left - a) + duration * 0.5) / (b - a)
    y = signal.y_cleaned
    mid = y[ix] * (1.0 - fraction) + y[ix + 1] * fraction
    value = float(np.sum(mid * duration) / covered)
    span = stop - start
    covered = min(span, covered)
    return value, covered, 100.0 * (covered / span)


def finapres_sample_use(signal, bounds: np.ndarray, region_excluded: np.ndarray, regions=None):
    """Return eligible samples, unique exported samples and empty windows.

    All native intervals are half-open. Accumulate starts and stops so a
    parent, its bins and overlapping blocks can share the same sample.
    """
    eligible = np.isfinite(signal.y_cleaned) & ~region_excluded
    eligible &= ~unsupported_fill_mask(signal, region_excluded, regions)
    for mask in (signal.structural_missing_mask, signal.outlier_flags):
        if mask is not None:
            eligible &= ~mask
    starts, stops = signal.x_time_sec.searchsorted(bounds).T
    n = len(eligible) + 1
    changes = np.bincount(starts, minlength=n) - np.bincount(stops, minlength=n)
    used = eligible & (changes[:-1].cumsum() > 0)
    counts = np.r_[0, eligible.cumsum()]
    return eligible, used, counts[starts] == counts[stops]


def validate_wide_block_labels(blocks):
    """Require a single block identity per label before building wide columns."""
    block_ids = {}
    for label, block_id in blocks:
        block = canonical_block_label(label)
        if block_ids.setdefault(block, block_id) != block_id:
            raise ValueError(
                f"Multiple blocks are labeled '{block}'. Give each occurrence a distinct label "
                "before exporting wide means, or choose long format to retain both block IDs."
            )


def finapres_window_fields(segments, block_notes=None):
    """Resolve each window's labeled parent and protocol-relative bin coordinates."""
    parents = {}
    identities = [generated_bin_identity(window) for window in segments]
    for window, identity in zip(segments, identities):
        if identity is None:
            parents.setdefault(window.name, []).append(window)
    current = None
    fields = {}
    for window, identity in zip(segments, identities):
        window.validate()
        if identity is None:
            current = window
        elif not (current and current.name == identity[0] and current.start_sec <= window.start_sec
                  and current.stop_sec >= window.stop_sec):
            matches = [p for p in parents.get(identity[0], ())
                       if p.start_sec <= window.start_sec and p.stop_sec >= window.stop_sec]
            if len(matches) != 1:
                raise ValueError(f"Place the generated bin '{window.name}' after its parent block.")
            current = matches[0]
        fields[window.id] = {
            "window_type": "bin" if identity else "block", "block": current.name, "block_id": current.id,
            "block_notes": (block_notes or {}).get(current.id, ""), "segment": window.name, "segment_id": window.id,
            "bin_width_sec": identity[1] if identity else None, "bin_index": identity[2] if identity else None,
            "start_sec": window.start_sec, "stop_sec": window.stop_sec,
        }
    return fields


def finapres_mean_rows(
    session: SessionSignals,
    signal_ids: Sequence[str],
    segments: Sequence[SegmentDef],
    *,
    exclusion_regions: list[dict] | None = None,
    block_notes: dict[str, str] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Return native sample and time-weighted means for each signal and window.

    The complete editor definitions include each block followed by its generated bins.
    The full block therefore includes any remainder beyond the last complete
    bin. Each mean stays empty when it has no support of its own.
    """
    if not signal_ids or not segments:
        raise ValueError("Select at least one processed signal and define a segment.")
    if len(set(signal_ids)) != len(signal_ids):
        raise ValueError("Each selected signal must appear once.")
    if len({s.id for s in segments}) != len(segments):
        raise ValueError("Each analysis window must have a unique segment ID.")
    window_fields = finapres_window_fields(segments, block_notes)

    bounds = np.array([(s.start_sec, s.stop_sec) for s in segments])
    rows_by_window = [[] for _ in segments]
    for signal_id in signal_ids:
        signal = session.signals.get(signal_id)
        settings = signal.metadata.get("finapres_processing") if signal is not None else None
        if signal is None or signal.y_cleaned is None or not settings:
            raise ValueError(f"Run MAD processing for {signal_id} before exporting means.")
        unit = finapres_signal_unit(signal)
        # A reviewed sample has the same eligibility in every window. Native
        # times are strictly increasing, so each half-open interval is a slice.
        # Screen for sustained shifts once on the entire recording, even
        # when only a short bin inside the shift was requested.
        span = SegmentDef("full", "Full recording", float(signal.x_time_sec[0]),
                          float(np.nextafter(signal.x_time_sec[-1], np.inf)))
        masks = compute_segment_masks(signal, span, user_exclusion_regions=exclusion_regions)
        used = masks["valid_mask"]
        intervals = finapres_time_intervals(signal, used, exclusion_regions)
        assessed = finapres_mad_assessed_mask(signal)
        used_assessed = used & assessed
        filled = finapres_filled_mask(signal) & used
        context = finapres_review_context(session.signals, signal, used)
        indices = signal.x_time_sec.searchsorted(bounds)
        for i, (window, rows, (lo, hi)) in enumerate(zip(segments, rows_by_window, indices)):
            if cancelled is not None and i % 256 == 0 and cancelled():
                return []
            part = slice(lo, hi)
            values = signal.y_cleaned[part][used[part]]
            time_mean, covered_sec, coverage_pct = finapres_time_mean(signal, intervals, window)
            n_assessed = int(np.count_nonzero(used_assessed[part]))
            rows.append({
                "session": session.session_key,
                **window_fields[window.id],
                "signal_id": signal_id,
                "unit": unit,
                "n_total": int(hi - lo),
                "n_assessed": int(np.count_nonzero(assessed[part])),
                "n_used_assessed": n_assessed,
                "n_used": values.size,
                "n_filled": int(np.count_nonzero(filled[part])),
                "n_excluded": int(np.count_nonzero(masks["excluded_mask"][part])),
                "n_region_excluded": int(np.count_nonzero(masks["user_excluded_mask"][part])),
                "n_qc_excluded": 0,
                "n_missing": int(np.count_nonzero(masks["missing_anchor_mask"][part])),
                "mean": float(np.mean(values)) if values.size else None,
                "time_weighted_mean": time_mean,
                "time_covered_sec": covered_sec,
                "time_coverage_pct": coverage_pct,
                **finapres_window_review(signal, masks, part, context, n_assessed),
                "sample_policy": FINAPRES_SAMPLE_POLICY,
                "device_qc_applied": False,
                "mad_window_sec": settings["window_sec"],
                "mad_threshold": settings["threshold"],
                "max_gap_sec": settings["max_gap_sec"],
                "max_gap_beats": settings["max_gap_beats"],
                "app_version": APP_VERSION,
                "release_stage": APP_RELEASE_STAGE,
            })
    return [row for window_rows in rows_by_window for row in window_rows]


def finapres_mean_table(
    mean_rows: Sequence[dict[str, Any]], layout: str = "long",
) -> tuple[list[str], list[dict[str, Any]]]:
    """Render one session's reviewed means using the same labels in every export."""
    if not mean_rows:
        raise ValueError("No reviewed segment means to export.")
    if layout == "long":
        return list(mean_rows[0]), list(mean_rows)
    if layout not in ("wide", "short"):
        raise ValueError(f"Unknown means layout {layout!r}. Choose long or wide.")

    session = mean_rows[0]["session"]
    validate_wide_block_labels((row["block"], row["block_id"]) for row in mean_rows)
    values = {}
    for row in mean_rows:
        if row["session"] != session:
            raise ValueError("Build a separate wide row for each session.")
        block = canonical_block_label(row["block"])
        is_bin = row["window_type"] == "bin"
        # Identity uses a bin's requested width and ordinal within the labeled
        # block. Absolute times and generated IDs are specific to one session.
        width = float(row["bin_width_sec"]) if is_bin else 0.0
        part = int(row["bin_index"]) if is_bin else 0
        key = (block, is_bin, width, part, row["signal_id"], row["unit"])
        if key in values:
            raise ValueError(f"Repeated measurement for '{row['signal_id']}' in '{row['segment']}'.")
        values[key] = row

    wide = {"session": session}
    for (block, is_bin, width, part, signal, unit), result in sorted(values.items()):
        scope = f"bin {str(width).removesuffix('.0')} s part {part}" if is_bin else "block"
        # Escape the delimiter and its escape character so user labels and
        # native signal IDs can contain either without creating a collision.
        parts = [s.replace("\\", "\\\\").replace("|", "\\|") for s in (block, scope, signal, unit)]
        # Older results and the full study workflow can provide a sample mean only.
        for field in FINAPRES_MEAN_METRICS:
            if field in result:
                wide[field + " | " + " | ".join(parts)] = result[field]
    return list(wide), [wide]


def write_finapres_mean_rows(
    path: str | Path, mean_rows: Sequence[dict[str, Any]], *, layout: str = "long",
) -> int:
    headers, rows = finapres_mean_table(mean_rows, layout)

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_safe(value) for key, value in row.items()})

    _atomic_text_write(path, write, encoding="utf-8-sig", newline="")
    return len(rows)


def export_finapres_means(
    path: str | Path,
    *,
    session: SessionSignals,
    signal_ids: Sequence[str],
    segments: Sequence[SegmentDef],
    exclusion_regions: list[dict] | None = None,
    block_notes: dict[str, str] | None = None,
    layout: str = "long",
) -> int:
    """Atomically write the same values shown in the means preview."""
    rows = finapres_mean_rows(session, signal_ids, segments, exclusion_regions=exclusion_regions,
                              block_notes=block_notes)

    return write_finapres_mean_rows(path, rows, layout=layout)
