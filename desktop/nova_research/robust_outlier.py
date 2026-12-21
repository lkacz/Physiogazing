"""Shared robust-outlier edge-case helpers."""

from __future__ import annotations

import numpy as np


def zero_variability_deviation_floor(
    reference_values: np.ndarray,
    threshold: float,
) -> float:
    """Return a deterministic floor for zero-MAD/zero-STD decisions.

    A local window with MAD/STD equal to zero has no data-derived amplitude
    scale. Flagging every non-zero deviation creates false positives on
    quantized, near-flat physiological stretches. This floor preserves clear
    isolated spikes while treating small same-level/quantization steps as
    no-decision local variability.
    """
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid outlier detection threshold {threshold!r}: must be a "
            "finite number. Refusing to silently substitute the default and "
            "change detection sensitivity."
        ) from exc
    sensitivity = max(threshold_value, 1e-12) / 3.0

    values = np.asarray(reference_values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 1e-12

    abs_finite = np.abs(finite)
    magnitude = float(np.nanmedian(abs_finite))
    if not np.isfinite(magnitude) or magnitude <= 0.0:
        positive = abs_finite[abs_finite > 0.0]
        magnitude = float(np.nanpercentile(positive, 75)) if positive.size else 0.0
    relative_floor = 0.02 * magnitude if magnitude > 0.0 else 0.0

    resolution_floor = 0.0
    unique = np.unique(finite)
    if unique.size >= 5:
        diffs = np.diff(unique)
        positive_diffs = diffs[diffs > max(np.nanmax(abs_finite), 1.0) * 1e-12]
        if positive_diffs.size >= 3:
            resolution_floor = 3.0 * float(np.nanpercentile(positive_diffs, 10))

    floor = max(1e-12, relative_floor, resolution_floor)
    return float(floor * sensitivity)
