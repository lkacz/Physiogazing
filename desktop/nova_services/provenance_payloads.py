"""Canonical array payloads for runtime provenance hand-offs.

Every producer and consumer of a pipeline stage must hash the same named
arrays.  Keeping the payload construction here prevents a stage from
silently "verifying" only a subset of the data it actually consumes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def provenance_scope(signal: Any) -> str | None:
    """Return the recording scope attached at the canonical ingest boundary."""
    attached = getattr(signal, "_provenance_scope", None)
    if isinstance(attached, str) and attached.strip():
        return attached.strip()
    metadata = getattr(signal, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get("_provenance_scope")
    return value.strip() if isinstance(value, str) and value.strip() else None


def signal_processing_contract_payload(signal: Any) -> np.ndarray:
    """Encode all non-array inputs that can change numerical processing.

    Signal metadata is deliberately included in full.  The registry snapshot
    captures category/unit dispatch that may otherwise change without an
    array mutation.  Returning the stable SHA-256 text as bytes keeps this
    contract compatible with the array-only runtime provenance tracker.
    """
    from nova_services.state_cache_keys import stable_config_hash

    descriptor_payload: dict[str, Any] | None = None
    try:
        from nova_research.signal_registry import get_descriptor_by_column

        descriptor = get_descriptor_by_column(str(signal.name))
        if descriptor is not None:
            descriptor_payload = {
                "column_name": descriptor.column_name,
                "canonical_alias": descriptor.canonical_alias,
                "category": descriptor.category.name,
                "unit": descriptor.unit,
                "source_type": descriptor.source_type,
                "is_beat_derived": descriptor.is_beat_derived,
            }
    except Exception:
        # Metadata still carries the canonical category/unit for imported
        # signals.  Registry lookup is supplementary and must not make direct
        # library use depend on global registry availability.
        descriptor_payload = None

    metadata = getattr(signal, "metadata", {})
    if not isinstance(metadata, Mapping):
        raise TypeError(
            "Signal processing provenance requires mapping metadata; got "
            f"{type(metadata).__name__}."
        )
    digest = stable_config_hash({
        "signal_id": str(signal.signal_id),
        "name": str(signal.name),
        "source": str(signal.source),
        "metadata": dict(metadata),
        "resolved_descriptor": descriptor_payload,
    })
    return np.frombuffer(digest.encode("ascii"), dtype=np.uint8).copy()


def raw_signal_payload(signal: Any) -> dict[str, np.ndarray | None]:
    """Return the canonical ingest-stage payload for a signal."""
    return {
        "y_original": signal.y_original,
        "x_time_sec": signal.x_time_sec,
        "structural_missing_mask": signal.structural_missing_mask,
        "processing_contract": signal_processing_contract_payload(signal),
    }


def raw_waveform_payload(signal: Any) -> dict[str, np.ndarray | None]:
    """Return the canonical raw-waveform ingest/Tier-1 payload.

    Uniform signals intentionally retain ``x_time_sec=None`` but include the
    sampling rate explicitly, which completely defines their implicit time
    grid.  A missing quality mask means every sample is usable and is encoded
    as an explicit all-true mask so producer and consumer semantics agree.
    """
    quality_mask = signal.quality_mask
    if quality_mask is None:
        quality_mask = np.ones(int(signal.n_samples), dtype=bool)
    return {
        "x_time_sec": signal.x_time_sec,
        "sampling_rate_hz": np.asarray(
            [float(signal.sampling_rate_hz)],
            dtype=np.float64,
        ),
        "y_values": signal.y_values,
        "quality_mask": quality_mask,
        "processing_contract": signal_processing_contract_payload(signal),
    }


def transformed_signal_payload(signal: Any) -> dict[str, np.ndarray | None]:
    """Return the canonical detection/interpolation-stage payload."""
    return {
        "x_time_sec": signal.x_time_sec,
        "y_cleaned": signal.y_cleaned,
        "outlier_flags": signal.outlier_flags,
        "detection_outlier_flags": signal.detection_outlier_flags,
        "interpolation_eligible_mask": signal.interpolation_eligible_mask,
        "structural_missing_mask": signal.structural_missing_mask,
        "processing_contract": signal_processing_contract_payload(signal),
    }


def qc_signal_payload(
    signal: Any,
    beat_mask: Any = None,
    check_masks: Mapping[str, Any] | None = None,
) -> dict[str, np.ndarray | None]:
    """Return the complete QC output consumed by segment computation.

    A missing aggregate mask means that QC excluded no samples, so it is
    represented by an explicit all-false mask.  Per-check masks are included
    under deterministic names; this makes changes to any individual check
    visible in the chain-of-custody hash.
    """
    if signal.y_cleaned is not None and signal.outlier_flags is not None:
        payload = transformed_signal_payload(signal)
    else:
        payload = raw_signal_payload(signal)

    n_samples = len(signal.x_time_sec)
    if beat_mask is None:
        canonical_beat_mask = np.zeros(n_samples, dtype=bool)
    else:
        canonical_beat_mask = np.asarray(beat_mask, dtype=bool)
    payload["qc_beat_mask"] = canonical_beat_mask

    if isinstance(check_masks, Mapping):
        for check_name in sorted(str(name) for name in check_masks):
            mask = check_masks.get(check_name)
            if mask is not None:
                payload[f"qc_check_mask:{check_name}"] = np.asarray(
                    mask,
                    dtype=bool,
                )
    return payload


def segment_signal_payload(signal: Any) -> dict[str, np.ndarray | None]:
    """Return the canonical per-signal output of segment computation."""
    return {
        "analysis_values": (
            signal.y_cleaned
            if signal.y_cleaned is not None
            else signal.y_original
        ),
        "x_time_sec": signal.x_time_sec,
        "outlier_flags": signal.outlier_flags,
        "interpolation_eligible_mask": signal.interpolation_eligible_mask,
        "structural_missing_mask": signal.structural_missing_mask,
        "processing_contract": signal_processing_contract_payload(signal),
    }
