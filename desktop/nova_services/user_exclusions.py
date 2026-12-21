"""User-defined analysis exclusion regions.

These regions are intentional analysis masks for all signals or one signal. They are not
outlier-detection results and should remain visible as ``n_user_excluded`` in
segment outputs and exports.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from nova_research.segmenting.parsing import offset_time_seconds
from nova_services.segment_source import source_delay_seconds


@dataclass(frozen=True)
class UserExclusionRegion:
    """A half-open time interval [start_sec, stop_sec) excluded from metrics."""

    start_sec: float
    stop_sec: float
    reason: str = ""
    source: str = "manual"
    id: str = ""
    signal_id: str | None = None

    @property
    def duration_sec(self) -> float:
        return float(self.stop_sec - self.start_sec)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "start_sec": float(self.start_sec),
            "stop_sec": float(self.stop_sec),
            "duration_sec": float(self.duration_sec),
            "source": self.source or "manual",
        }
        if self.reason:
            payload["reason"] = self.reason
        if self.signal_id is not None:
            payload["signal_id"] = self.signal_id
        return payload


def _stable_region_id(
    start_sec: float,
    stop_sec: float,
    *,
    reason: str = "",
    source: str = "manual",
    signal_id: str | None = None,
) -> str:
    payload = f"{start_sec:.9f}|{stop_sec:.9f}|{source}|{reason}"
    if signal_id is not None:
        payload = f"signal:{len(signal_id)}:{signal_id}|{payload}"
    # Stable region identifier only, never a security claim.
    # ``usedforsecurity=False`` keeps this working on FIPS-mode hosts.
    digest = hashlib.sha1(
        payload.encode("utf-8"), usedforsecurity=False
    ).hexdigest()[:12]
    return f"ux_{digest}"


def _coerce_finite_float(value: Any, *, field_name: str) -> float:
    if value is None:
        raise ValueError(f"{field_name} is required")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name} must be numeric")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be numeric") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite")
    return out


def normalise_user_exclusion_region(value: Any) -> UserExclusionRegion:
    """Return a validated :class:`UserExclusionRegion`.

    Accepted inputs are existing ``UserExclusionRegion`` instances, mappings
    using ``start_sec``/``stop_sec`` or ``start``/``stop`` keys, and 2-item
    ``(start, stop)`` sequences.  Durations are accepted for mapping inputs
    as ``duration_sec`` or ``duration`` when no stop value is present.
    """
    if isinstance(value, UserExclusionRegion):
        region = value
    elif isinstance(value, dict):
        start_raw = value.get("start_sec", value.get("start"))
        stop_raw = value.get(
            "stop_sec",
            value.get("stop", value.get("end_sec", value.get("end"))),
        )
        start_sec = _coerce_finite_float(start_raw, field_name="start_sec")
        if stop_raw is None:
            duration_raw = value.get("duration_sec", value.get("duration"))
            duration_sec = _coerce_finite_float(
                duration_raw,
                field_name="duration_sec",
            )
            stop_sec = offset_time_seconds(start_sec, duration_sec)
        else:
            stop_sec = _coerce_finite_float(stop_raw, field_name="stop_sec")
        reason = str(value.get("reason", value.get("note", "")) or "").strip()
        source = str(value.get("source", "manual") or "manual").strip() or "manual"
        region_id = str(value.get("id", value.get("region_id", "")) or "").strip()
        region = UserExclusionRegion(
            start_sec=start_sec,
            stop_sec=stop_sec,
            reason=reason,
            source=source,
            id=region_id,
            signal_id=value.get("signal_id"),
        )
    elif isinstance(value, (tuple, list)) and len(value) >= 2:
        start_sec = _coerce_finite_float(value[0], field_name="start_sec")
        stop_sec = _coerce_finite_float(value[1], field_name="stop_sec")
        region = UserExclusionRegion(start_sec=start_sec, stop_sec=stop_sec)
    else:
        raise ValueError(
            "user exclusion region must be a mapping, a 2-item sequence, "
            "or UserExclusionRegion"
        )

    start_sec = _coerce_finite_float(region.start_sec, field_name="start_sec")
    stop_sec = _coerce_finite_float(region.stop_sec, field_name="stop_sec")
    if stop_sec <= start_sec:
        raise ValueError("stop_sec must be greater than start_sec")
    if region.signal_id is not None and (
        not isinstance(region.signal_id, str) or not region.signal_id.strip()
    ):
        raise ValueError("signal_id must be a non-empty string")

    region_id = region.id or _stable_region_id(
        start_sec,
        stop_sec,
        reason=region.reason,
        source=region.source,
        signal_id=region.signal_id,
    )
    return UserExclusionRegion(
        start_sec=start_sec,
        stop_sec=stop_sec,
        reason=str(region.reason or "").strip(),
        source=str(region.source or "manual").strip() or "manual",
        id=region_id,
        signal_id=region.signal_id,
    )


def normalise_user_exclusion_regions(
    regions: Iterable[Any] | None,
) -> list[UserExclusionRegion]:
    """Normalise a sequence of region-like objects.

    Raises ``ValueError`` for invalid rows.  UI/state restore code can use the
    recording-scoped helper below when it needs warnings instead of exceptions.
    """
    if regions is None:
        return []
    return [normalise_user_exclusion_region(region) for region in regions]


def signal_exclusion_regions(
    regions: Any, signal_id: str, source_delay: float = 0.0,
) -> list[UserExclusionRegion]:
    """Select applicable recording regions and convert them to the signal clock.

    Editor rows always use recording time, even with a signal_id. Entries
    in a mapping keyed by signal ID already use native time.
    """
    if isinstance(regions, Mapping):
        shared = regions.get("__all__")
        local = regions.get(signal_id)
    else:
        shared, local = regions, None
    result = [
        r for r in normalise_user_exclusion_regions(shared)
        if r.signal_id is None or r.signal_id == signal_id
    ]
    source_delay = source_delay_seconds(source_delay)
    if source_delay:
        result = [
            replace(
                r, start_sec=offset_time_seconds(r.start_sec, -source_delay),
                stop_sec=offset_time_seconds(r.stop_sec, -source_delay),
            )
            for r in result
        ]
    result.extend(
        r for r in normalise_user_exclusion_regions(local)
        if r.signal_id is None or r.signal_id == signal_id
    )
    return result


def user_exclusion_mask(times: np.ndarray, regions: Iterable[Any] | None) -> np.ndarray:
    """Return membership in any half-open analysis exclusion on the given clock."""
    mask = np.zeros(len(times), dtype=bool)
    for region in normalise_user_exclusion_regions(regions):
        mask |= (times >= region.start_sec) & (times < region.stop_sec)
    return mask


def normalise_recording_user_exclusion_regions(
    value: Any,
    *,
    field_name: str = "user_exclusion_regions",
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Normalise persisted recording-scoped exclusion-region state."""
    warnings: list[str] = []
    if value in (None, ""):
        return {}, warnings
    if not isinstance(value, dict):
        return {}, [
            f"Saved {field_name} is not an object. User exclusion regions were reset during restore."
        ]

    restored: dict[str, list[dict[str, Any]]] = {}
    for recording_id, raw_regions in value.items():
        rid = str(recording_id or "").strip()
        if not rid:
            warnings.append(f"Saved {field_name} contains an empty recording key.")
            continue
        if raw_regions in (None, ""):
            continue
        if not isinstance(raw_regions, list):
            warnings.append(
                f"Saved {field_name}[{rid!r}] is not a list and was skipped."
            )
            continue
        restored_regions: list[dict[str, Any]] = []
        for idx, raw_region in enumerate(raw_regions):
            try:
                restored_regions.append(
                    normalise_user_exclusion_region(raw_region).to_dict()
                )
            except ValueError as exc:
                warnings.append(
                    f"Saved {field_name}[{rid!r}][{idx}] is invalid and "
                    f"was skipped during restore: {exc}."
                )
        if restored_regions:
            restored[rid] = restored_regions
    return restored, warnings


def serialise_recording_user_exclusion_regions(
    value: dict[str, list[Any]] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Return a JSON-safe recording-scoped exclusion-region payload."""
    if not value:
        return {}
    serialised: dict[str, list[dict[str, Any]]] = {}
    for recording_id, regions in value.items():
        rid = str(recording_id or "").strip()
        if not rid:
            continue
        normalised = [
            region.to_dict()
            for region in normalise_user_exclusion_regions(regions or [])
        ]
        if normalised:
            serialised[rid] = normalised
    return serialised
