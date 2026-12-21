"""Segment-scoped QC evidence summaries.

These helpers summarize existing full-recording QC masks inside explicit
analysis segments without changing any cleaned signal values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from nova_research.segmenting.contracts import SegmentDef
from nova_services.qc_review_policy import RETAINED_QC_CHECK_NAMES
from nova_services.segment_source import shift_segments_for_source
from nova_services.user_exclusions import signal_exclusion_regions


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        if key in obj:
            return obj.get(key, default)
        if key == "stop_sec" and "end_sec" in obj:
            return obj.get("end_sec", default)
    return getattr(obj, key, default)


def segment_mask_overlap(
    mask: Any,
    x_time_sec: Any,
    seg_defs: Sequence[Any],
    *,
    check_masks: Any = None,
    source_tag: str = "",
    source_delays: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Count aggregate flags and individual rule hits on a native time axis."""
    if mask is None or x_time_sec is None or not seg_defs:
        return {}
    try:
        excluded = np.asarray(mask)
        times = np.asarray(x_time_sec, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return {}
    if times.ndim != 1 or excluded.shape != times.shape or excluded.dtype.kind != "b":
        return {}

    valid_checks = {}
    if isinstance(check_masks, dict):
        for check, values in check_masks.items():
            if check not in RETAINED_QC_CHECK_NAMES:
                continue
            try:
                samples = np.asarray(values)
            except (TypeError, ValueError):
                continue
            if samples.shape == times.shape and samples.dtype.kind == "b":
                valid_checks[check] = samples

    overlap: dict[str, Any] = {}
    if source_delays and source_delays.get(source_tag):
        definitions = [SegmentDef.from_dict(s) for s in _normalise_segments(seg_defs)]
        seg_defs = shift_segments_for_source(definitions, source_tag, source_delays)
    for segment in seg_defs:
        try:
            start = float(_attr(segment, "start_sec"))
            stop = float(_attr(segment, "stop_sec"))
        except (TypeError, ValueError):
            continue
        name = str(_attr(segment, "name", "unnamed") or "unnamed")
        in_segment = (times >= start) & (times < stop)
        n_total = int(np.count_nonzero(in_segment))
        if n_total:
            n_flagged = int(np.count_nonzero(excluded & in_segment))
            overlap[name] = {
                "n_total": n_total,
                "n_flagged": n_flagged,
                "pct_flagged": round(n_flagged / n_total * 100, 3),
            }
            if valid_checks:
                overlap[name]["flagged_by_check"] = {
                    check: int(np.count_nonzero(samples & in_segment))
                    for check, samples in valid_checks.items()
                }
    return overlap


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _signal_map(signals: Any) -> Mapping[str, Any]:
    mapped = getattr(signals, "signals", signals)
    return mapped if isinstance(mapped, Mapping) else {}


def _looks_like_exclusion_region(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return any(
        key in value
        for key in (
            "start_sec",
            "start",
            "stop_sec",
            "stop",
            "end_sec",
            "end",
            "duration_sec",
            "duration",
        )
    )


def _exclusions_for_signal(
    user_exclusion_regions: Any,
    signal_id: str,
    delay: float,
) -> list[Any]:
    if not user_exclusion_regions:
        return []
    if _looks_like_exclusion_region(user_exclusion_regions):
        user_exclusion_regions = [user_exclusion_regions]
    try:
        return signal_exclusion_regions(user_exclusion_regions, signal_id, delay)
    except (TypeError, ValueError):
        return []


def _is_user_excluded(time_sec: float, regions: Sequence[Any]) -> bool:
    for region in regions:
        if float(region.start_sec) <= time_sec < float(region.stop_sec):
            return True
    return False


def _normalise_segments(segments: Sequence[Any] | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not segments:
        return out
    for index, segment in enumerate(segments):
        try:
            start = float(_attr(segment, "start_sec"))
            stop = float(_attr(segment, "stop_sec"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
            continue
        name = str(_attr(segment, "name", "") or f"segment_{index + 1}")
        segment_id = str(_attr(segment, "id", "") or name)
        out.append({
            "index": index,
            "id": segment_id,
            "name": name,
            "start_sec": start,
            "stop_sec": stop,
            "duration_sec": stop - start,
        })
    return out


def _summarize_signal_segment(
    signal: Any,
    mask: Any,
    start_sec: float,
    stop_sec: float,
    user_exclusion_regions: Sequence[Any] | None = None,
) -> dict[str, Any]:
    times = _as_list(getattr(signal, "x_time_sec", None))
    values = _as_list(
        getattr(signal, "y_cleaned", None)
        if getattr(signal, "y_cleaned", None) is not None
        else getattr(signal, "y_original", None)
    )
    # A partial mask has no verified row correspondence. Preserve the native
    # sample count while withholding any percentages derived from that mask.
    try:
        mask_values = np.asarray(mask)
    except (TypeError, ValueError):
        mask_values = np.asarray(None)
    has_mask = (
        mask_values.dtype.kind == "b" and mask_values.shape == (len(times),)
        and len(times) == len(values)
    )
    aligned_len = min(len(times), len(values))
    outliers = getattr(signal, "outlier_flags", None)
    missing = getattr(signal, "structural_missing_mask", None)

    n_samples = 0
    n_finite = 0
    n_flagged = 0
    n_user_excluded = 0
    n_valid_after_qc = 0
    longest_run = 0
    current_run = 0
    first_flag_time: float | None = None
    last_flag_time: float | None = None

    for idx in range(aligned_len):
        try:
            time_sec = float(times[idx])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(time_sec) and start_sec <= time_sec < stop_sec):
            current_run = 0
            continue
        n_samples += 1
        finite = _finite(values[idx])
        if finite:
            n_finite += 1
        flagged = bool(mask_values[idx]) if has_mask else False
        outlier = outliers is not None and outliers[idx]
        structural = missing is not None and missing[idx]
        # Match compute_segment_masks. Exclusion reasons can overlap on a
        # cleared sample, but structural gaps always count as missing.
        has_observation = not structural and (finite or flagged or outlier)
        user_excluded = has_observation and _is_user_excluded(
            time_sec,
            user_exclusion_regions or [],
        )
        if user_excluded:
            n_user_excluded += 1
        if flagged:
            n_flagged += 1
            current_run += 1
            longest_run = max(longest_run, current_run)
            if first_flag_time is None:
                first_flag_time = time_sec
            last_flag_time = time_sec
        else:
            current_run = 0
            if finite and has_mask and not user_excluded and not outlier and not structural:
                n_valid_after_qc += 1

    return {
        "qc_coverage": "present" if has_mask else "missing",
        "n_segment_samples": n_samples,
        "n_finite_after_detection": n_finite,
        "n_qc_flagged": n_flagged if has_mask else None,
        "pct_qc_flagged": (
            round(n_flagged / n_samples * 100.0, 3)
            if has_mask and n_samples
            else None
        ),
        "n_user_excluded": n_user_excluded,
        "pct_user_excluded": (
            round(n_user_excluded / n_samples * 100.0, 3)
            if n_samples
            else None
        ),
        "n_valid_after_qc": n_valid_after_qc if has_mask else None,
        "pct_valid_after_qc": (
            round(n_valid_after_qc / n_samples * 100.0, 3)
            if has_mask and n_samples
            else None
        ),
        "longest_qc_run": longest_run if has_mask else None,
        "first_flag_time_sec": first_flag_time,
        "last_flag_time_sec": last_flag_time,
        "aligned_sample_count": aligned_len,
        "time_value_length_mismatch": len(times) != len(values),
        "mask_length_mismatch": mask is not None and mask_values.shape != (len(times),),
    }


def summarize_segment_qc_evidence(
    *,
    signals: Any,
    selected_signals: Sequence[str] | None,
    segments: Sequence[Any] | None,
    beat_masks: Mapping[str, Any] | None,
    user_exclusion_regions: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
    source_delays: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Summarize existing QC masks within exact analysis segments.

    Counts are signal-native samples, not shared rows, because Physiogazing keeps
    each signal on its native time axis.
    """

    signal_lookup = _signal_map(signals)
    selected = [str(signal) for signal in (selected_signals or []) if str(signal)]
    if not selected:
        selected = [str(signal) for signal in signal_lookup.keys()]
    segment_defs = _normalise_segments(segments)
    masks = beat_masks if isinstance(beat_masks, Mapping) else {}
    delays = source_delays or {}
    if not signal_lookup or not segment_defs:
        return {}

    summary = {
        "axis_mode": "per_signal_native_time",
        "counts_are_signal_native_samples": True,
        "segment_count": len(segment_defs),
        "selected_signal_count": len(selected),
        "signals_with_qc": 0,
        "signals_missing_qc": [],
        "n_signal_segment_samples": 0,
        "n_qc_covered_signal_segment_samples": 0,
        "n_qc_flagged": 0,
        "n_user_excluded": 0,
        "n_valid_after_qc": 0,
    }
    segments_payload: list[dict[str, Any]] = []
    signals_seen_with_qc: set[str] = set()
    signals_missing_qc: set[str] = set()

    for segment in segment_defs:
        definition = SegmentDef.from_dict(segment)
        segment_totals = {
            "n_signals": 0,
            "n_signals_with_qc": 0,
            "n_signal_segment_samples": 0,
            "n_qc_covered_signal_segment_samples": 0,
            "n_qc_flagged": 0,
            "n_user_excluded": 0,
            "n_valid_after_qc": 0,
        }
        signal_payload: dict[str, Any] = {}
        for signal_id in selected:
            signal = signal_lookup.get(signal_id)
            if signal is None:
                continue
            source = _attr(signal, "source", "")
            windows = shift_segments_for_source([definition], source, delays)
            window = windows[0] if windows else None
            signal_summary = _summarize_signal_segment(
                signal,
                masks.get(signal_id),
                window.start_sec if window else 0.0,
                window.stop_sec if window else 0.0,
                _exclusions_for_signal(user_exclusion_regions, signal_id, delays.get(source, 0.0)),
            )
            segment_totals["n_signals"] += 1
            segment_totals["n_signal_segment_samples"] += int(
                signal_summary["n_segment_samples"] or 0
            )
            segment_totals["n_user_excluded"] += int(
                signal_summary["n_user_excluded"] or 0
            )
            if signal_summary["qc_coverage"] == "present":
                segment_totals["n_signals_with_qc"] += 1
                signals_seen_with_qc.add(signal_id)
                segment_totals["n_qc_covered_signal_segment_samples"] += int(
                    signal_summary["n_segment_samples"] or 0
                )
                segment_totals["n_qc_flagged"] += int(
                    signal_summary["n_qc_flagged"] or 0
                )
                segment_totals["n_valid_after_qc"] += int(
                    signal_summary["n_valid_after_qc"] or 0
                )
            else:
                signals_missing_qc.add(signal_id)
            signal_payload[signal_id] = signal_summary

        samples = int(
            segment_totals["n_qc_covered_signal_segment_samples"] or 0
        )
        segment_totals["pct_qc_flagged"] = (
            round(segment_totals["n_qc_flagged"] / samples * 100.0, 3)
            if samples
            else None
        )
        segment_totals["pct_valid_after_qc"] = (
            round(segment_totals["n_valid_after_qc"] / samples * 100.0, 3)
            if samples
            else None
        )
        all_segment_samples = int(segment_totals["n_signal_segment_samples"] or 0)
        segment_totals["pct_user_excluded"] = (
            round(segment_totals["n_user_excluded"] / all_segment_samples * 100.0, 3)
            if all_segment_samples
            else None
        )
        summary["n_signal_segment_samples"] += int(
            segment_totals["n_signal_segment_samples"] or 0
        )
        summary["n_qc_covered_signal_segment_samples"] += samples
        summary["n_qc_flagged"] += int(segment_totals["n_qc_flagged"] or 0)
        summary["n_user_excluded"] += int(segment_totals["n_user_excluded"] or 0)
        summary["n_valid_after_qc"] += int(segment_totals["n_valid_after_qc"] or 0)
        if not segment_totals["n_signals_with_qc"]:
            segment_totals["n_qc_flagged"] = None
            segment_totals["n_valid_after_qc"] = None
        segments_payload.append({
            **segment,
            "summary": segment_totals,
            "signals": signal_payload,
        })

    total_samples = int(summary["n_qc_covered_signal_segment_samples"] or 0)
    summary["signals_with_qc"] = len(signals_seen_with_qc)
    summary["signals_missing_qc"] = sorted(signals_missing_qc)
    if not signals_seen_with_qc:
        summary["n_qc_flagged"] = None
        summary["n_valid_after_qc"] = None
    summary["pct_qc_flagged"] = (
        round(int(summary["n_qc_flagged"] or 0) / total_samples * 100.0, 3)
        if total_samples
        else None
    )
    all_samples = int(summary["n_signal_segment_samples"] or 0)
    summary["pct_user_excluded"] = (
        round(int(summary["n_user_excluded"] or 0) / all_samples * 100.0, 3)
        if all_samples
        else None
    )
    summary["pct_valid_after_qc"] = (
        round(int(summary["n_valid_after_qc"] or 0) / total_samples * 100.0, 3)
        if total_samples
        else None
    )
    return {
        "summary": summary,
        "segments": segments_payload,
        "interpretation": (
            "This summarizes existing full-recording QC masks inside exact "
            "analysis segment intervals and subtracts user analysis-exclusion "
            "regions from valid-after-QC counts. It does not change detection, "
            "interpolation, or cleaned signal values."
        ),
    }
