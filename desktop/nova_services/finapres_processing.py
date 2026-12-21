"""MAD filtering and reviewed linear fills on each Finapres signal's native clock."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from numbers import Integral, Real

import numpy as np

from nova_research.config import MAD_CONSISTENCY_CONSTANT
from nova_research.robust_outlier import zero_variability_deviation_floor
from nova_research.signal_registry import SignalCategory, get_category_for_signal
from nova_services.detection import compute_detection_envelope
from nova_services.interpolation import (
    eligible_signal_gaps, interpolate_linear, reviewed_interpolation_mask, signal_clock_breaks,
)
from nova_services.signal_model import SignalSeries


def finapres_signal_unit(signal: SignalSeries) -> str:
    """Read the recorded unit from metadata or from a NOVA channel name."""
    unit = signal.metadata.get("unit") or signal.metadata.get("units")
    if unit:
        return str(unit).strip()
    return signal.name.partition("(")[2][:-1].strip() if signal.name.endswith(")") else ""


def is_finapres_measurement(signal: SignalSeries) -> bool:
    """Device status channels are context, not numeric outcomes for MAD/averaging."""
    category = signal.metadata.get("signal_category") or signal.metadata.get("category")
    return (
        len(signal) > 0
        and category not in ("DEVICE_FLAG", SignalCategory.DEVICE_FLAG)
        and get_category_for_signal(signal.name) != SignalCategory.DEVICE_FLAG
        and not signal.name.lower().endswith("(bool)")
    )


def _mad_source(signal):
    missing = ~np.isfinite(signal.y_original)
    if signal.structural_missing_mask is not None:
        missing |= signal.structural_missing_mask
    measured = np.where(missing, np.nan, signal.y_original)
    source = replace(signal, y_original=measured)
    source._detection_envelope_cache.update(signal._detection_envelope_cache)
    return source, missing


def _mad_settings(window_sec, threshold):
    return {
        "method": "mad", "filter": "none", "window_unit": "time",
        "window": window_sec, "threshold": threshold,
    }


def finapres_mad_envelope(signal: SignalSeries, *, detector_settings=None) -> dict[str, np.ndarray] | None:
    """Return the bounds of the applied detector, before any manual decisions."""
    settings = getattr(signal, "metadata", {}).get("finapres_processing")
    if not settings or signal.detection_outlier_flags is None:
        return None
    applied = _mad_settings(settings["window_sec"], settings["threshold"])
    if detector_settings is not None and (
        detector_settings.get("use_detrend")
        or any(detector_settings.get(key) != value for key, value in applied.items())
    ):
        return None
    source, missing = _mad_source(signal)
    if np.count_nonzero(~missing) < 2:
        return None
    envelope = compute_detection_envelope(source, applied)
    if np.array_equal(envelope["mask"], signal.detection_outlier_flags):
        return envelope
    return None


def finapres_mad_assessed_mask(signal: SignalSeries) -> np.ndarray:
    """Samples for which the applied detector had both a value and finite bounds."""
    envelope = finapres_mad_envelope(signal)
    if envelope is None:
        return np.zeros(len(signal), dtype=bool)
    assessed = np.isfinite(signal.y_original)
    if signal.structural_missing_mask is not None:
        assessed &= ~signal.structural_missing_mask
    return assessed & np.isfinite(envelope["lower"]) & np.isfinite(envelope["upper"])


def process_finapres_signal(
    signal: SignalSeries,
    *,
    window_sec: float = 100.0,
    threshold: float = 3.0,
    max_gap_sec: float = 2.0,
    max_gap_beats: int = 3,
    edits: Mapping[int, str | float] | None = None,
) -> SignalSeries:
    """Rebuild the analysis values from source measurements and current manual edits.

    An edit can exclude a sample, request a bounded fill, restore its original
    value, or replace it with a finite numeric value. Restored and replaced
    samples support neighboring fills. Missing measurements and manually
    excluded points break interpolation support. Inputs remain unmodified.
    """
    if not is_finapres_measurement(signal):
        raise ValueError(f"{signal.name} is not a processable measurement channel.")
    if not np.isfinite(window_sec) or window_sec <= 0:
        raise ValueError("MAD window must be a positive, finite number of seconds.")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("MAD threshold must be positive and finite.")
    if not np.isfinite(max_gap_sec) or max_gap_sec < 0:
        raise ValueError("Maximum gap duration must be finite and non-negative.")
    if isinstance(max_gap_beats, bool) or not isinstance(max_gap_beats, Integral) or max_gap_beats < 0:
        raise ValueError("Maximum gap length must be a non-negative whole number of samples.")

    source, missing = _mad_source(signal)
    values = source.y_original
    mad = np.zeros(len(signal), dtype=bool)
    if np.count_nonzero(~missing) >= 2:
        mad = compute_detection_envelope(source, _mad_settings(window_sec, threshold))["mask"].copy()
    effective_edits: dict[int, str | float] = {}
    candidates = mad & ~missing
    barriers = missing.copy()
    for index, edit in (edits or {}).items():
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(signal):
            raise ValueError(f"Unknown sample index {index!r} in {signal.name}.")
        if missing[index]:
            raise ValueError(f"Sample {index} is missing in the source recording.")
        if isinstance(edit, str):
            if edit not in ("restore", "exclude", "ectopic", "fill"):
                raise ValueError(f"Unrecognized manual sample edit {edit!r}.")
            candidates[index] = edit == "fill"
            barriers[index] = edit in ("exclude", "ectopic")
        elif isinstance(edit, Real) and not isinstance(edit, bool) and np.isfinite(edit):
            edit = float(edit)
            candidates[index] = False
            values[index] = edit
        else:
            raise ValueError("Replacement values must be finite numbers.")
        effective_edits[int(index)] = edit
    values[candidates | barriers] = np.nan
    filled, _ = eligible_signal_gaps(signal, candidates, barriers, max_gap_sec, max_gap_beats)
    if np.any(filled):
        # Every eligible run has a finite support sample on each side on the
        # same acquisition run. np.interp therefore uses only local anchors.
        values = interpolate_linear(values, filled, signal.x_time_sec)
    result = signal.copy()
    result._detection_envelope_cache = source._detection_envelope_cache
    result.detection_outlier_flags = mad
    result.interpolation_eligible_mask = filled
    result.y_cleaned = values
    result.outlier_flags = ~missing & ~np.isfinite(values)
    result.metadata["finapres_processing"] = {
        "method": "mad", "window_sec": float(window_sec), "threshold": float(threshold),
        "interpolation": "linear", "max_gap_sec": float(max_gap_sec),
        "max_gap_beats": int(max_gap_beats), "edits": effective_edits,
    }
    return result


def finapres_filled_mask(signal: SignalSeries) -> np.ndarray:
    """Identify the successful fills used in Finapres means and sample exports."""
    return reviewed_interpolation_mask(signal)


def finapres_sample_status(signal: SignalSeries, index: int) -> str:
    """Describe the inclusion decision for one native sample in Review and CSV."""
    if not np.isfinite(signal.y_original[index]) or (
        signal.structural_missing_mask is not None and signal.structural_missing_mask[index]
    ):
        return "Missing"
    edit = signal.metadata.get("finapres_processing", {}).get("edits", {}).get(index)
    if edit == "exclude":
        return "Manual exclusion"
    if edit == "ectopic":
        return "Marked ectopic"
    if edit == "restore":
        return "Original restored"
    if isinstance(edit, Real):
        return "Manual replacement"
    filled = (
        signal.interpolation_eligible_mask is not None and signal.interpolation_eligible_mask[index]
        and signal.y_cleaned is not None and np.isfinite(signal.y_cleaned[index])
    )
    if edit == "fill":
        return "Manual fill" if filled else "Manual fill unavailable"
    if filled:
        return "MAD fill"
    if signal.outlier_flags is not None and signal.outlier_flags[index]:
        return "MAD exclusion"
    return "Observed"


def finapres_review_context(signals, signal, used):
    """Screen for conflicts without classifying genuine pressure responses as artifacts."""
    settings = signal.metadata["finapres_processing"]
    device = np.zeros(len(signal), dtype=bool)
    reversed_pair = np.zeros_like(device)
    device_checked = np.zeros_like(device)
    pair_checked = np.zeros_like(device)
    shift = np.zeros_like(device)
    name = signal.name.partition("(")[0]
    paired_names = {"reSYS": "reDIA", "fiSYS": "fiDIA", "SYS Arm": "DIA Arm"}
    paired_names.update({v: k for k, v in paired_names.items()})
    for other in signals.values():
        is_device = other.name in ("noBeatDetected(bool)", "PhysioCalActive(bool)")
        is_pair = (
            other.name.partition("(")[0] == paired_names.get(name)
            and finapres_signal_unit(other) == finapres_signal_unit(signal)
            and other.source == signal.source
        )
        if not (is_device or is_pair):
            continue
        # Never stretch a device flag over a gap or compare different beats.
        if np.array_equal(signal.x_time_sec, other.x_time_sec):
            i = j = slice(None)
        else:
            _, i, j = np.intersect1d(signal.x_time_sec, other.x_time_sec, assume_unique=True,
                                     return_indices=True)
        if is_device:
            present = np.isfinite(other.y_original[j])
            if other.structural_missing_mask is not None:
                present &= ~other.structural_missing_mask[j]
            device_checked[i] |= present
            device[i] |= present & (other.y_original[j] != 0)
        else:
            partner = other.y_cleaned if other.y_cleaned is not None else other.y_original
            a, b = signal.y_cleaned[i], partner[j]
            systolic, diastolic = (a, b) if "SYS" in name else (b, a)
            present = np.isfinite(systolic) & np.isfinite(diastolic)
            if other.structural_missing_mask is not None:
                present &= ~other.structural_missing_mask[j]
            pair_checked[i] |= present
            reversed_pair[i] |= present & (systolic <= diastolic)
    if (name in paired_names or name in {"reMAP", "fiMAP", "MAP Arm"}) and used.any():
        # The local detector can adapt to a sustained step. Compare with
        # the whole recording as a review cue only, retaining the study's
        # selected sensitivity and the same zero-variability floor.
        values = signal.y_cleaned
        finite = values[used]
        center = np.median(finite)
        scale = np.median(np.abs(finite - center)) * MAD_CONSISTENCY_CONSTANT
        bound = (settings["threshold"] * scale if scale > 1e-12
                 else zero_variability_deviation_floor(finite, settings["threshold"]))
        breaks = np.flatnonzero(signal_clock_breaks(signal)) + 1
        for side in (-1, 1):
            far = used & (side * (values - center) > bound)
            edges = np.flatnonzero(np.diff(far, prepend=False, append=False))
            limits = np.union1d(edges, breaks) if breaks.size else edges
            for start, stop in zip(limits, limits[1:]):
                if far[start] and stop - start > max(1, settings["max_gap_beats"]):
                    shift[start:stop] = True
    return device, reversed_pair, shift, device_checked, pair_checked


def finapres_window_review(signal, masks, part, context, n_assessed):
    """Report source-vs-processed evidence for the same half-open native window."""
    device, inverted, shifts, device_checked, pair_checked = context
    used = masks["valid_mask"][part]
    n_used = int(used.sum())
    raw = np.isfinite(signal.y_original[part]) & ~masks["user_excluded_mask"][part]
    if signal.structural_missing_mask is not None:
        raw &= ~signal.structural_missing_mask[part]
    original = signal.y_original[part][raw]
    n_device = int((device[part] & used).sum())
    n_inverted = int((inverted[part] & used).sum())
    lost_support = int(masks["unsupported_fill_mask"][part].sum())
    review = []
    if original.size and not n_used:
        review.append("All original values excluded")
    if n_used and not n_assessed:
        review.append("No used samples assessed by MAD")
    if lost_support:
        review.append(f"{lost_support} fills lost support")
    if n_device:
        review.append(f"{n_device} used samples with device flags")
    if n_inverted:
        review.append(f"Systolic ≤ diastolic at {n_inverted} samples")
    if (shifts[part] & used).any():
        review.append("Sustained pressure shift")
    return {
        "original_mean": float(original.mean()) if original.size else None,
        "n_original": int(original.size),
        "n_fill_support_excluded": lost_support,
        "n_used_device_flagged": n_device,
        "n_used_device_matched": int((device_checked[part] & used).sum()),
        "n_pressure_order_conflicts": n_inverted,
        "n_pressure_pairs_matched": int((pair_checked[part] & used).sum()),
        "review_notes": " · ".join(review),
    }
