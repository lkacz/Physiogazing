"""Helpers for reporting Tier 1 ECG/IBI plausibility ranges."""

from __future__ import annotations

import math
from typing import Any

from nova_research.pipeline_constants import IBI_MAX_MS, IBI_MIN_MS

IbiRange = tuple[float, float]
DEFAULT_IBI_RANGE_MS: IbiRange = (float(IBI_MIN_MS), float(IBI_MAX_MS))


def _finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _valid_range(min_value: Any, max_value: Any) -> IbiRange | None:
    lower = _finite_float(min_value)
    upper = _finite_float(max_value)
    if lower is None or upper is None or lower <= 0 or lower >= upper:
        return None
    return (lower, upper)


def _ecg_mapping(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    ecg = payload.get("ecg")
    if isinstance(ecg, dict):
        return ecg
    return payload


def _range_from_ecg_mapping(payload: Any) -> IbiRange | None:
    ecg = _ecg_mapping(payload)
    return _valid_range(ecg.get("min_rr_ms"), ecg.get("max_rr_ms"))


def _range_from_config(config: Any) -> IbiRange | None:
    ecg = getattr(config, "ecg", None)
    if ecg is None:
        return None
    return _valid_range(
        getattr(ecg, "min_rr_ms", None),
        getattr(ecg, "max_rr_ms", None),
    )


def _method_from_ecg_mapping(payload: Any, default: str = "neurokit") -> str:
    ecg = _ecg_mapping(payload)
    method = ecg.get("peak_method", default)
    return str(method or default)


def _method_from_config(config: Any, default: str = "neurokit") -> str:
    ecg = getattr(config, "ecg", None)
    if ecg is None:
        return default
    return str(getattr(ecg, "peak_method", default) or default)


def _report_defaults(report: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {}
    payload = report.get("study_default")
    return payload if isinstance(payload, dict) else {}


def _report_recordings(report: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(report, dict):
        return []
    recordings = report.get("recordings", [])
    if not isinstance(recordings, list):
        return []
    return [entry for entry in recordings if isinstance(entry, dict)]


def _merge_ecg_fields(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    if isinstance(overrides, dict):
        merged.update({k: v for k, v in overrides.items() if v is not None})
    return merged


def _entry_base_ecg(
    entry: dict[str, Any],
    study_default: dict[str, Any],
) -> dict[str, Any]:
    effective = entry.get("effective_config")
    if isinstance(effective, dict):
        ecg = effective.get("ecg")
        if isinstance(ecg, dict):
            return _merge_ecg_fields(_ecg_mapping(study_default), ecg)

    diff = entry.get("diff_from_default", {})
    if isinstance(diff, dict):
        ecg_diff = diff.get("ecg", {})
        if isinstance(ecg_diff, dict):
            return _merge_ecg_fields(_ecg_mapping(study_default), ecg_diff)

    return dict(_ecg_mapping(study_default))


def _entry_overrides(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    used = entry.get("per_signal_overrides_used")
    if isinstance(used, dict):
        return {
            str(signal_id): dict(overrides)
            for signal_id, overrides in used.items()
            if isinstance(overrides, dict) and overrides
        }

    candidates: list[Any] = []
    effective = entry.get("effective_config")
    if isinstance(effective, dict):
        candidates.append(effective.get("per_signal_overrides"))
    diff = entry.get("diff_from_default")
    if isinstance(diff, dict):
        candidates.append(diff.get("per_signal_overrides"))

    merged: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        for signal_id, overrides in candidate.items():
            if isinstance(overrides, dict) and overrides:
                merged[str(signal_id)] = dict(overrides)
    return merged


def _add_unique_range(ranges: list[IbiRange], ibi_range: IbiRange | None) -> None:
    if ibi_range is None:
        return
    if ibi_range not in ranges:
        ranges.append(ibi_range)


def collect_tier1_ibi_ranges(
    *,
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
) -> list[IbiRange]:
    """Return unique ECG/IBI plausibility ranges used by Tier 1."""
    ranges: list[IbiRange] = []

    cfg_range = _range_from_config(tier1_config)
    if cfg_range is not None:
        _add_unique_range(ranges, cfg_range)
        overrides = getattr(tier1_config, "per_signal_overrides", {}) or {}
        base_min, base_max = cfg_range
        for override in overrides.values():
            if not isinstance(override, dict):
                continue
            if "min_rr_ms" not in override and "max_rr_ms" not in override:
                continue
            _add_unique_range(
                ranges,
                _valid_range(
                    override.get("min_rr_ms", base_min),
                    override.get("max_rr_ms", base_max),
                ),
            )

    default_payload = _report_defaults(tier1_settings_report)
    default_range = _range_from_ecg_mapping(default_payload)
    _add_unique_range(ranges, default_range)

    for entry in _report_recordings(tier1_settings_report):
        base_ecg = _entry_base_ecg(entry, default_payload)
        base_range = _range_from_ecg_mapping(base_ecg)
        _add_unique_range(ranges, base_range)
        if base_range is None:
            continue
        base_min, base_max = base_range
        for override in _entry_overrides(entry).values():
            if "min_rr_ms" not in override and "max_rr_ms" not in override:
                continue
            _add_unique_range(
                ranges,
                _valid_range(
                    override.get("min_rr_ms", base_min),
                    override.get("max_rr_ms", base_max),
                ),
            )

    if not ranges:
        ranges.append(DEFAULT_IBI_RANGE_MS)
    return ranges


def collect_channel_ecg_overrides(
    *,
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
) -> list[str]:
    """Return concise per-channel ECG override descriptions for Methods text."""
    descriptions: list[str] = []

    cfg_range = _range_from_config(tier1_config) or DEFAULT_IBI_RANGE_MS
    cfg_method = _method_from_config(tier1_config)
    cfg_overrides = getattr(tier1_config, "per_signal_overrides", {}) or {}
    for signal_id, override in sorted(cfg_overrides.items()):
        if not isinstance(override, dict) or not override:
            continue
        description = _describe_override(
            signal_id=str(signal_id),
            override=override,
            base_method=cfg_method,
            base_range=cfg_range,
        )
        if description:
            descriptions.append(description)

    default_payload = _report_defaults(tier1_settings_report)
    for entry in _report_recordings(tier1_settings_report):
        base_ecg = _entry_base_ecg(entry, default_payload)
        base_range = _range_from_ecg_mapping(base_ecg) or DEFAULT_IBI_RANGE_MS
        base_method = _method_from_ecg_mapping(base_ecg)
        recording_id = str(entry.get("recording_id", "")).strip()
        prefix = f"{recording_id}/" if recording_id else ""
        for signal_id, override in sorted(_entry_overrides(entry).items()):
            description = _describe_override(
                signal_id=f"{prefix}{signal_id}",
                override=override,
                base_method=base_method,
                base_range=base_range,
            )
            if description:
                descriptions.append(description)

    unique: list[str] = []
    for description in descriptions:
        if description not in unique:
            unique.append(description)
    return unique


def _describe_override(
    *,
    signal_id: str,
    override: dict[str, Any],
    base_method: str,
    base_range: IbiRange,
) -> str:
    relevant = {"peak_method", "min_rr_ms", "max_rr_ms"}
    if not any(key in override for key in relevant):
        return ""
    method = str(override.get("peak_method", base_method) or base_method)
    lower, upper = base_range
    ibi_range = _valid_range(
        override.get("min_rr_ms", lower),
        override.get("max_rr_ms", upper),
    )
    if ibi_range is None:
        ibi_range = base_range
    return (
        f"{signal_id}: algorithm \"{method}\", "
        f"RR {format_ibi_range_ms(ibi_range)}"
    )


def format_ibi_range_ms(ibi_range: IbiRange) -> str:
    """Format one IBI range with its implied heart-rate range."""
    lower, upper = ibi_range
    return (
        f"{lower:.0f}-{upper:.0f} ms "
        f"({60000 / upper:.0f}-{60000 / lower:.0f} bpm)"
    )
