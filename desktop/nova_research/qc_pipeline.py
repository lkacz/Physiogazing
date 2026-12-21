"""
QC pipeline for beat-to-beat hemodynamic data.

Each check runs on the signal's native time axis — no cross-signal
alignment is performed.  Results include both session-level boolean
flags and per-signal per-beat exclusion masks.

Default review checks
---------------------
- noBeatDetected device evidence
- Physiologic plausibility range checks (adapted from Li et al. 2009)
- Rhythm evidence: IBI plausibility and beat-to-beat delta checks

The default app review policy is limited to no-beat, physiologic range, and
rhythm evidence. Detection owns statistical outlier exclusion; signal approval
is the user's one-step QC decision.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from nova_services.diagnostic_recorder import diag
from nova_services.interpolation import signal_clock_breaks
from nova_services.provenance_payloads import (
    provenance_scope,
    qc_signal_payload,
    raw_signal_payload,
    transformed_signal_payload,
)
from nova_research.config import QCConfig
from nova_research.pipeline_constants import BP_CROSS_CHANNEL_TOLERANCE_MMHG
from nova_services.signal_model import SessionSignals, SignalSeries

from nova_research.signal_registry import (
    SignalCategory,
    get_descriptor_by_column,
    is_signal_beat_derived,
)

logger = logging.getLogger(__name__)


@dataclass
class QCResult:
    """Result of the retained QC evidence pipeline.

    Attributes
    ----------
    flags : dict[str, bool]
        Session-level pass/fail per check (e.g. ``PHYSIO_RANGE_SBP: True``).
        Includes ``"ANY"`` meta-flag (union of all).
    beat_masks : dict[str, np.ndarray]
        Per-signal boolean arrays where ``True`` = beat excluded by QC.
        Keyed by signal_id (matching ``SessionSignals.signals`` keys).
        Each mask is the OR-union of all applicable per-beat checks.
    check_masks : dict[str, dict[str, np.ndarray]]
        Per-signal, per-check boolean arrays where ``True`` means the
        specific QC check flagged that sample. These masks let downstream
        UI and export code summarize QC inside analysis segments without
        falling back to full-recording session flags.
    warnings : list[str]
        User-visible warnings for checks that could not run deterministically.
    no_beat_status : dict[str, str]
        Per-signal device check coverage: applied, partial, unavailable,
        unaligned or not_applicable. An absent mask alone cannot distinguish
        an unassessed clock from an assessed clock without any flags.
    """
    flags: Dict[str, bool] = field(default_factory=dict)
    beat_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    check_masks: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    no_beat_status: dict[str, str] = field(default_factory=dict)

# ── QC flag constants ────────────────────────────────────────────────
# Retained no-beat device evidence
DEV_NO_BEAT = "DEV_NO_BEAT"

# Retained physiologic plausibility evidence
PHYSIO_RANGE = "PHYSIO_RANGE"
PHYSIO_RANGE_SBP = "PHYSIO_RANGE_SBP"
PHYSIO_RANGE_DBP = "PHYSIO_RANGE_DBP"
PHYSIO_RANGE_MAP = "PHYSIO_RANGE_MAP"
PHYSIO_RANGE_PP = "PHYSIO_RANGE_PP"
PHYSIO_RANGE_HR = "PHYSIO_RANGE_HR"
PHYSIO_CONSISTENCY = "PHYSIO_CONSISTENCY"

# Retained rhythm evidence
RHYTHM_IBI_RANGE = "RHYTHM_IBI_RANGE"
RHYTHM_DELTA_SBP = "RHYTHM_DELTA_SBP"
RHYTHM_DELTA_DBP = "RHYTHM_DELTA_DBP"
RHYTHM_DELTA_T = "RHYTHM_DELTA_T"

# Retained minimum-beat-count evidence
BEAT_COUNT_INSUFFICIENT = "BEAT_COUNT_INSUFFICIENT"

# Cross-signal cardiovascular categories for mask propagation
_CARDIOVASCULAR_CATEGORIES = frozenset({
    SignalCategory.BP_SYSTOLIC,
    SignalCategory.BP_DIASTOLIC,
    SignalCategory.BP_MEAN,
    SignalCategory.PULSE_PRESSURE,
    SignalCategory.HEART_RATE,
    SignalCategory.IBI,
})
_CV_AXIS_ATOL_SEC = 1e-7


# ── Helpers ──────────────────────────────────────────────────────────


def _find_signal(
    session: SessionSignals, *names: str,
) -> Optional[SignalSeries]:
    """Return the first signal whose column name matches *names*."""
    expected = {str(name) for name in names}
    for sig in session.signals.values():
        for candidate in _signal_name_candidates(sig):
            if candidate in expected:
                return sig
    return None


def _source_stripped_name(name: Any) -> str:
    text = str(name or "")
    return text.split(":", 1)[1] if ":" in text else text


def _signal_name_candidates(sig: SignalSeries) -> tuple[str, ...]:
    """Return exact and source-stripped names for registry matching."""

    candidates: list[str] = []
    for value in (getattr(sig, "name", ""), getattr(sig, "signal_id", "")):
        text = str(value or "")
        if text and text not in candidates:
            candidates.append(text)
        stripped = _source_stripped_name(text)
        if stripped and stripped not in candidates:
            candidates.append(stripped)
    return tuple(candidates)


def _descriptor_for_signal(sig: SignalSeries):
    for candidate in _signal_name_candidates(sig):
        desc = get_descriptor_by_column(candidate)
        if desc is not None:
            return desc
    return None


def _is_beat_series(sig: SignalSeries) -> bool:
    descriptor = _descriptor_for_signal(sig)
    if descriptor is not None:
        return bool(descriptor.is_beat_derived)
    return is_signal_beat_derived(_source_stripped_name(sig.name))


def _resolve_category_from_metadata(
    sig: SignalSeries,
) -> Optional[SignalCategory]:
    """Resolve a SignalCategory from ``signal.metadata['signal_category']``.

    Tier 1 derived signals (IBI_EKG, HR_EKG, …) get suffixed column
    names that the static signal registry doesn't know about, but the
    Tier 1 bridge attaches ``metadata['signal_category']`` so we can
    still dispatch QC layers correctly. Returns ``None`` if no metadata
    is present or if the value isn't a known category.
    """
    metadata = getattr(sig, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("signal_category")
    if not raw:
        return None
    if isinstance(raw, SignalCategory):
        return raw
    name = str(raw).strip().upper().replace(" ", "_").replace("-", "_")
    if not name:
        return None
    try:
        return SignalCategory[name]
    except KeyError:
        message = (
            f"Signal '{sig.name}' has unrecognized metadata['signal_category'] "
            f"value {raw!r}; this signal will not receive category-based QC."
        )
        logger.warning(message)
        diag.event("qc.unresolved_metadata_category", {
            "signal_id": sig.signal_id,
            "signal_name": sig.name,
            "raw_category": str(raw),
        }, level="warn")
        return None


def _resolve_category_for_signal(
    sig: SignalSeries,
) -> tuple[Optional[SignalCategory], Optional[str]]:
    """Return ``(category, alias)`` for *sig*, or ``(None, None)``.

    Primary source is the registered descriptor; falls back to
    ``signal.metadata['signal_category']`` for derived signals that
    aren't in the registry. The alias is used to deterministically
    pick a single signal per category when multiple match.
    """
    desc = _descriptor_for_signal(sig)
    if desc is not None:
        return desc.category, desc.canonical_alias
    cat = _resolve_category_from_metadata(sig)
    if cat is not None:
        # Use the column name as the tie-breaker alias so picks are
        # deterministic and stable across runs.
        return cat, _source_stripped_name(sig.name)
    return None, None


def _build_category_index(
    session: SessionSignals,
    warnings: list[str] | None = None,
) -> Dict[SignalCategory, SignalSeries]:
    """Build a ``category → best signal`` index for the session.

    Called once at the start of the QC pipeline so that individual
    layers use O(1) lookups instead of O(signals) linear scans.
    Prefers reconstructed over finger signals (lower canonical alias
    sorts first). Tier 1 derived signals are resolved via their
    ``metadata['signal_category']`` so they participate in QC dispatch.
    """
    # Collect all (alias, sig) pairs per category
    by_cat: Dict[SignalCategory, list[tuple[str, SignalSeries]]] = {}
    unresolved: list[str] = []
    for sig in session.signals.values():
        cat, alias = _resolve_category_for_signal(sig)
        if cat is not None:
            by_cat.setdefault(cat, []).append((alias or sig.name, sig))
        else:
            unresolved.append(sig.name)
    if unresolved:
        msg = (
            "QC could not resolve a signal category for "
            f"{len(unresolved)} signal(s): {unresolved}. These signals did "
            "not receive category-based QC. Add a registry entry or "
            "metadata['signal_category'] before treating the QC run/export as "
            "complete."
        )
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        # Truly source-less signals (RespSQI, accel_rms, etc.) — log
        # at DEBUG so this isn't noisy during review.
        logger.debug(
            "QC category index: %d signal(s) not in registry and lacking "
            "metadata['signal_category'] — invisible to category-based QC "
            "checks: %s",
            len(unresolved), unresolved,
        )
        diag.event("qc.unresolved_signals", {
            "count": len(unresolved),
            "signal_names": unresolved,
        }, level="info")
    # Surface the silent-bypass case: zero categorized signals means
    # every category-based layer (B/D/E) will pass with no work done,
    # which is misleading. Treat it as a session-level warning so
    # callers can flag the run rather than reporting "all clear".
    if not by_cat and session.signals:
        msg = (
            "QC dispatch found zero signals matching any category. Either the "
            "recording has no analysable signals, or the signal registry / "
            "metadata is missing entries for the loaded columns. 'All flags "
            "clear' for this session is not informative."
        )
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        diag.event("qc.no_signals_dispatched", {
            "n_signals": len(session.signals),
            "n_unresolved": len(unresolved),
            "fix_hint": (
                "QC dispatch found zero signals matching any category. "
                "Either the recording has no analysable signals, or the "
                "signal registry is missing entries / metadata for the "
                "loaded columns. 'All flags clear' for this session is "
                "NOT informative."
            ),
        }, level="warn")
    # Pick the best (lowest alias) per category
    index: Dict[SignalCategory, SignalSeries] = {}
    for cat, matches in by_cat.items():
        matches.sort(key=lambda x: x[0])
        index[cat] = matches[0][1]
    return index


def _find_signal_by_category(
    session: SessionSignals,
    category: SignalCategory,
    _index: Optional[Dict[SignalCategory, SignalSeries]] = None,
) -> Optional[SignalSeries]:
    """Return the first signal whose column name belongs to *category*.

    When *_index* is provided (pre-built via ``_build_category_index``),
    uses O(1) lookup.  Otherwise falls back to O(signals) scan. Honors
    ``metadata['signal_category']`` for derived signals not in the
    static registry.
    """
    if _index is not None:
        return _index.get(category)
    matches = []
    for sig in session.signals.values():
        cat, alias = _resolve_category_for_signal(sig)
        if cat == category:
            matches.append((alias or sig.name, sig))
    if not matches:
        return None
    matches.sort(key=lambda x: x[0])
    return matches[0][1]


def _find_all_signals_by_category(
    session: SessionSignals,
    category: SignalCategory,
) -> list[SignalSeries]:
    """Return all signals in session matching a category.

    Honors ``metadata['signal_category']`` for derived signals not in
    the static registry.
    """
    result = []
    for sig in session.signals.values():
        cat, _alias = _resolve_category_for_signal(sig)
        if cat == category:
            result.append(sig)
    return result


def _signal_axis(sig: SignalSeries) -> tuple[int, np.ndarray] | None:
    """Return ``(length, time_axis)`` for signals with a usable native axis."""

    try:
        n = len(getattr(sig, "y_original"))
        time_axis = np.asarray(sig.x_time_sec, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, AttributeError):
        return None
    if n == 0 or time_axis.shape != (n,):
        return None
    if np.any(~np.isfinite(time_axis)):
        return None
    return n, time_axis


def _time_axis_matches(
    time_axis: np.ndarray,
    group: dict[str, Any],
) -> bool:
    return (
        int(group["n"]) == len(time_axis)
        and np.allclose(
            time_axis,
            group["time_axis"],
            rtol=0.0,
            atol=_CV_AXIS_ATOL_SEC,
        )
    )


def _bp_pairing_family(sig: SignalSeries) -> str:
    """Return the BP family used for same-axis SBP/DBP/MAP pair checks."""

    name = _source_stripped_name(getattr(sig, "name", "")).lower()
    if name.startswith("fi"):
        return "finger"
    if name.startswith("re"):
        return "reconstructed"
    if " arm" in name:
        return "arm"
    desc = _descriptor_for_signal(sig)
    if desc is not None:
        alias = str(desc.canonical_alias or "").lower()
        if alias.endswith("_finger"):
            return "finger"
        if alias.endswith("_arm"):
            return "arm"
        if alias in {"sbp", "dbp", "map"}:
            return "reconstructed"
        return alias
    source = str(getattr(sig, "source", "") or "").strip().lower()
    return source or "unknown"


def _bp_axis_family_groups(session: SessionSignals) -> list[dict[str, Any]]:
    """Group BP signals by native time axis and measurement family."""

    groups: list[dict[str, Any]] = []
    for category in (
        SignalCategory.BP_SYSTOLIC,
        SignalCategory.BP_DIASTOLIC,
        SignalCategory.BP_MEAN,
    ):
        for sig in _find_all_signals_by_category(session, category):
            axis = _signal_axis(sig)
            if axis is None:
                continue
            n, time_axis = axis
            family = _bp_pairing_family(sig)
            for group in groups:
                if group["family"] == family and _time_axis_matches(time_axis, group):
                    group["signals"].append(sig.signal_id)
                    group["by_category"].setdefault(category, []).append(sig)
                    break
            else:
                groups.append({
                    "family": family,
                    "n": n,
                    "time_axis": time_axis.copy(),
                    "signals": [sig.signal_id],
                    "by_category": {category: [sig]},
                })
    return groups


def _cardiovascular_axis_groups(session: SessionSignals) -> list[dict[str, Any]]:
    """Group all cardiovascular category members by native time axis."""

    groups: list[dict[str, Any]] = []
    seen: set[str] = set()
    for category in _CARDIOVASCULAR_CATEGORIES:
        for sig in _find_all_signals_by_category(session, category):
            sid = sig.signal_id
            if sid in seen:
                continue
            seen.add(sid)
            axis = _signal_axis(sig)
            if axis is None:
                continue
            n, time_axis = axis
            first_t, last_t = float(time_axis[0]), float(time_axis[-1])
            for group in groups:
                if _time_axis_matches(time_axis, group):
                    group["sids"].append(sid)
                    group["first_times"].append(first_t)
                    group["last_times"].append(last_t)
                    break
            else:
                groups.append({
                    "n": n,
                    "time_axis": time_axis.copy(),
                    "first_t": first_t,
                    "last_t": last_t,
                    "first_times": [first_t],
                    "last_times": [last_t],
                    "sids": [sid],
                })
    return groups


def _native_values(sig: Optional[SignalSeries]) -> Optional[np.ndarray]:
    """Return the corrected analysis values as float64, or ``None``.

    Retained physiologic and rhythm checks evaluate the same value stream
    that segment statistics and exports consume. Device-state columns are
    handled separately and intentionally read ``y_original`` because those
    columns are acquisition status indicators rather than corrected physiology.
    """
    if sig is None or len(sig) == 0:
        return None
    values = sig.y_cleaned if getattr(sig, "y_cleaned", None) is not None else sig.y_original
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    original = np.asarray(sig.y_original, dtype=np.float64).reshape(-1)
    if arr.shape != original.shape:
        raise ValueError(
            "QC analysis values must have the same length as y_original for "
            f"signal '{getattr(sig, 'signal_id', getattr(sig, 'name', '<unknown>'))}'. "
            f"Got corrected length {arr.size} and original length {original.size}."
        )
    time_axis = np.asarray(sig.x_time_sec, dtype=np.float64).reshape(-1)
    if time_axis.shape != original.shape:
        raise ValueError(
            "QC time axis must have the same length as y_original for "
            f"signal '{getattr(sig, 'signal_id', getattr(sig, 'name', '<unknown>'))}'. "
            f"Got time length {time_axis.size} and original length {original.size}."
        )
    if np.any(~np.isfinite(time_axis)):
        raise ValueError(
            "QC time axis contains NaN or Inf for "
            f"signal '{getattr(sig, 'signal_id', getattr(sig, 'name', '<unknown>'))}'."
        )
    return arr


def _out_of_range_mask(
    values: Optional[np.ndarray], lo: float, hi: float,
) -> Optional[np.ndarray]:
    """Per-beat boolean mask: True where value is outside [lo, hi] or non-finite (inf/-inf)."""
    if values is None:
        return None
    # NaN is structural missingness and is counted downstream as missing
    # anchor data. +/-Inf is physiologically implausible and remains a PR flag.
    return np.isinf(values) | ((values < lo) | (values > hi))


def _any_out_of_range(
    values: Optional[np.ndarray], lo: float, hi: float,
) -> bool:
    """True if any finite value falls outside [lo, hi]."""
    mask = _out_of_range_mask(values, lo, hi)
    if mask is None:
        return False
    return bool(np.any(mask))


def _rhythm_delta_masks(session: SessionSignals, config: QCConfig):
    """Flag both ends of a large change between adjacent beats in one acquisition run."""
    rules = config.bp_rules
    for category, check, limit in (
        (SignalCategory.BP_SYSTOLIC, RHYTHM_DELTA_SBP, rules.delta_sbp_max),
        (SignalCategory.BP_DIASTOLIC, RHYTHM_DELTA_DBP, rules.delta_dbp_max),
        (SignalCategory.IBI, RHYTHM_DELTA_T, rules.delta_t_max),
    ):
        for signal in _find_all_signals_by_category(session, category):
            if len(signal) < 2 or not _is_beat_series(signal):
                continue
            values = _native_values(signal)
            if category == SignalCategory.IBI:
                values = values / 1000.0  # Interval duration, in seconds.
            with np.errstate(invalid="ignore"):
                differences = np.abs(np.diff(values))
            pairs = np.isfinite(differences) & (differences > limit) & ~signal_clock_breaks(signal)
            missing = signal.structural_missing_mask
            if missing is not None:
                pairs &= ~(missing[:-1] | missing[1:])
            flagged = np.zeros(len(signal), dtype=bool)
            flagged[:-1] |= pairs
            flagged[1:] |= pairs
            yield signal.signal_id, check, flagged


def _valid_device_samples(signal: SignalSeries) -> np.ndarray:
    valid = np.isfinite(signal.y_original)
    missing = getattr(signal, "structural_missing_mask", None)
    if missing is not None:
        valid &= ~missing
    return valid


def _default_no_beat_device_state(
    session: SessionSignals,
    config: QCConfig,
) -> Dict[str, bool]:
    """Default app device-state checks: noBeatDetected plus beat count.

    PhysioCal is intentionally not evaluated in the default review policy.
    """
    flags: Dict[str, bool] = {}

    nb_sig = _find_signal(session, "noBeatDetected(bool)")
    nb_flagged = False
    if nb_sig is not None:
        vals = nb_sig.y_original
        finite_vals = vals[_valid_device_samples(nb_sig)]
        if len(finite_vals) == 0 and len(vals) > 0:
            logger.warning(
                "noBeatDetected(bool) signal has %d samples but ALL are "
                "NaN - device state is indeterminate. Flagging as active "
                "for safety.",
                len(vals),
            )
            nb_flagged = True
        else:
            nb_flagged = bool(np.any(finite_vals > 0.5))
    flags[DEV_NO_BEAT] = nb_flagged

    min_beats = config.bp_rules.min_beat_count
    insufficient = False
    for sig in session.signals.values():
        category, _alias = _resolve_category_for_signal(sig)
        if category not in _CARDIOVASCULAR_CATEGORIES:
            continue
        if not _is_beat_series(sig):
            continue
        analysis_values = (
            sig.y_cleaned
            if sig.y_cleaned is not None
            else sig.y_original
        )
        usable_mask = np.isfinite(np.asarray(analysis_values, dtype=float))
        if sig.structural_missing_mask is not None:
            usable_mask &= ~sig.structural_missing_mask
        if sig.outlier_flags is not None:
            outlier_flags = np.asarray(sig.outlier_flags, dtype=bool)
            if outlier_flags.size != usable_mask.size:
                raise ValueError(
                    f"outlier flag length ({outlier_flags.size}) does not "
                    f"match signal '{sig.signal_id}' length "
                    f"({usable_mask.size})"
                )
            usable_mask &= ~outlier_flags
        n_beats = int(np.count_nonzero(usable_mask))
        if n_beats < min_beats:
            insufficient = True
            logger.warning(
                "Signal %s has only %d finite, retained beats (minimum %d) - flagging "
                "BEAT_COUNT_INSUFFICIENT.",
                sig.signal_id, n_beats, min_beats,
            )
            diag.event("qc.beat_count_insufficient", {
                "signal_id": sig.signal_id,
                "n_usable_beats": n_beats,
                "n_rows": int(len(sig.y_original)),
                "min_beat_count": min_beats,
            })
    flags[BEAT_COUNT_INSUFFICIENT] = insufficient
    return flags


# Retained physiologic plausibility evidence

def physiologic_plausibility_qc(
    session: SessionSignals,
    config: QCConfig,
) -> Dict[str, bool]:
    """Range-check BP, HR, and pulse pressure.

    Applicable limits come from Li et al. (2009), Table 1; the SBP lower,
    DBP upper, and pulse-pressure upper limits are local Physiogazing
    adaptations documented in :class:`BPRulesConfig`, not validated
    Finapres-specific limits.
    """
    rules = config.bp_rules
    flags: Dict[str, bool] = {}

    flags[PHYSIO_RANGE_SBP] = any(
        _any_out_of_range(_native_values(sig), rules.sbp_min, rules.sbp_max)
        for sig in _find_all_signals_by_category(
            session,
            SignalCategory.BP_SYSTOLIC,
        )
    )
    flags[PHYSIO_RANGE_DBP] = any(
        _any_out_of_range(_native_values(sig), rules.dbp_min, rules.dbp_max)
        for sig in _find_all_signals_by_category(
            session,
            SignalCategory.BP_DIASTOLIC,
        )
    )
    flags[PHYSIO_RANGE_MAP] = any(
        _any_out_of_range(_native_values(sig), rules.map_min, rules.map_max)
        for sig in _find_all_signals_by_category(
            session,
            SignalCategory.BP_MEAN,
        )
    )

    # Pulse pressure is evaluated within native-axis BP families only.
    pp_flagged = False
    bp_groups = _bp_axis_family_groups(session)
    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp = _native_values(sbp_sig)
            if sbp is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp = _native_values(dbp_sig)
                if dbp is None or len(sbp) != len(dbp):
                    continue
                if _any_out_of_range(sbp - dbp, rules.pp_min, rules.pp_max):
                    pp_flagged = True
                    break
            if pp_flagged:
                break
        if pp_flagged:
            break
    flags[PHYSIO_RANGE_PP] = pp_flagged

    flags[PHYSIO_RANGE_HR] = any(
        _any_out_of_range(_native_values(sig), rules.hr_min, rules.hr_max)
        for sig in _find_all_signals_by_category(
            session,
            SignalCategory.HEART_RATE,
        )
    )

    # Consistency: DBP <= MAP <= SBP (BP_CROSS_CHANNEL_TOLERANCE_MMHG
    # tolerance), same BP family.
    consistency_flagged = False
    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp = _native_values(sbp_sig)
            if sbp is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp = _native_values(dbp_sig)
                if dbp is None or len(sbp) != len(dbp):
                    continue
                for map_sig in by_cat.get(SignalCategory.BP_MEAN, []):
                    map_v = _native_values(map_sig)
                    if map_v is None or len(sbp) != len(map_v):
                        continue
                    valid = ~np.isnan(sbp) & ~np.isnan(dbp) & ~np.isnan(map_v)
                    consistency_flagged = bool(np.any(
                        valid & (
                            (dbp > map_v + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                            | (map_v > sbp + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                        )
                    ))
                    if consistency_flagged:
                        break
                if consistency_flagged:
                    break
            if consistency_flagged:
                break
        if consistency_flagged:
            break
    flags[PHYSIO_CONSISTENCY] = consistency_flagged

    flags[PHYSIO_RANGE] = any([
        flags[PHYSIO_RANGE_SBP], flags[PHYSIO_RANGE_DBP],
        flags[PHYSIO_RANGE_MAP], flags[PHYSIO_RANGE_PP],
        flags[PHYSIO_RANGE_HR], flags[PHYSIO_CONSISTENCY],
    ])

    return flags


def rhythm_qc(
    session: SessionSignals,
    config: QCConfig,
) -> Dict[str, bool]:
    """Check IBI range and beat-to-beat deltas on native axes."""
    rules = config.bp_rules
    flags: Dict[str, bool] = {}

    # IBI range from QCConfig (adult default 300-2000 ms).
    ibi_signals = _find_all_signals_by_category(session, SignalCategory.IBI)
    flags[RHYTHM_IBI_RANGE] = any(
        _any_out_of_range(
            _native_values(sig),
            rules.ibi_min_ms,
            rules.ibi_max_ms,
        )
        for sig in ibi_signals
    )

    flags.update(dict.fromkeys((RHYTHM_DELTA_SBP, RHYTHM_DELTA_DBP, RHYTHM_DELTA_T), False))
    for _, check, mask in _rhythm_delta_masks(session, config):
        flags[check] |= bool(mask.any())

    return flags


def _or_into(beat_masks: Dict[str, np.ndarray], sig_id: str, mask: np.ndarray) -> None:
    """OR *mask* into the per-signal beat mask, creating it if absent."""
    if sig_id in beat_masks:
        beat_masks[sig_id] |= mask
    else:
        beat_masks[sig_id] = mask.copy()


def _or_check_into(
    check_masks: Dict[str, Dict[str, np.ndarray]],
    sig_id: str,
    check_name: str,
    mask: np.ndarray,
) -> None:
    """OR *mask* into the per-signal, per-check mask map."""
    signal_masks = check_masks.setdefault(sig_id, {})
    if check_name in signal_masks:
        signal_masks[check_name] |= mask
    else:
        signal_masks[check_name] = mask.copy()


def _no_beat_alignment_problem(
    nb_axis: tuple[int, np.ndarray] | None,
    sig: SignalSeries,
) -> str:
    """Require one-to-one beat correspondence, including inside Basic NOVA.

    Interleaved HR/IBI rows may be ~13 ms from device rows. Blanks are
    removed per column during ingest, so a shared source or sample count
    cannot establish correspondence. Do not guess indices across a dropout.
    """
    sig_axis = _signal_axis(sig)
    if nb_axis is None or sig_axis is None:
        return "missing or invalid timestamps"
    if nb_axis[0] != sig_axis[0]:
        return f"{nb_axis[0]} device samples and {sig_axis[0]} signal samples"
    device, target = nb_axis[1], sig_axis[1]
    device_dt, target_dt = np.diff(device), np.diff(target)
    if np.any(device_dt <= 0) or np.any(target_dt <= 0):
        return "timestamps must be strictly increasing"
    if np.array_equal(device, target):
        return ""
    if not device_dt.size:
        return "different timestamps with no beat interval to compare"
    # Bound offsets by half a typical beat and require mutual, unambiguous
    # nearest neighbours even when adjacent intervals are unusually short.
    delta = np.abs(device - target)
    if np.any(delta >= 0.5 * min(np.median(device_dt), np.median(target_dt))):
        return "timestamps differ by at least half a beat interval"
    adjacent = np.minimum(np.abs(device[1:] - target[:-1]), np.abs(target[1:] - device[:-1]))
    if np.any(adjacent <= np.maximum(delta[:-1], delta[1:])):
        return "a neighbouring beat is as close or closer in time"
    return ""


def _apply_no_beat_masks(
    session: SessionSignals,
    beat_masks: dict[str, np.ndarray],
    check_masks: dict[str, dict[str, np.ndarray]],
    warnings: list[str],
) -> dict[str, str]:
    """Apply the device check once, on verified native clocks only."""
    device = _find_signal(session, "noBeatDetected(bool)")
    status = {}
    axis = _signal_axis(device) if device is not None else None
    available = 0
    if device is not None:
        valid = _valid_device_samples(device)
        mask = valid & (device.y_original > 0.5)
        available = int(np.count_nonzero(valid))
    for key, sig in session.signals.items():
        if not _is_beat_series(sig):
            status[key] = "not_applicable"
        elif device is None or not available:
            status[key] = "unavailable"
        elif problem := _no_beat_alignment_problem(axis, sig):
            status[key] = "unaligned"
            message = f"noBeatDetected mask not propagated to {key} ({problem})."
            warnings.append(message)
            logger.warning("%s", message)
            diag.event("qc.no_beat_propagation_axis_mismatch", {
                "nobeat_signal_id": device.signal_id,
                "candidate_signal_id": key,
                "reason": problem,
                "n": len(sig),
                "device_samples": len(device),
            }, level="warn")
        else:
            status[key] = "applied" if available == len(device) else "partial"
            if status[key] == "partial":
                warnings.append(f"noBeatDetected available for {available} of {len(device)} samples in {key}.")
            _or_check_into(check_masks, key, DEV_NO_BEAT, mask)
            _or_into(beat_masks, key, mask)
    return status


def _collect_check_masks(
    session: SessionSignals,
    config: QCConfig,
    _index: Optional[Dict[SignalCategory, SignalSeries]] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Build per-signal masks for each concrete QC check.

    Unlike the session-level ``flags`` dict, these masks preserve which
    check flagged which sample. The review UI uses them to summarize QC only
    inside user-defined analysis segments.
    """
    check_masks: Dict[str, Dict[str, np.ndarray]] = {}
    rules = config.bp_rules

    for category, lo, hi, check_name in [
        (
            SignalCategory.BP_SYSTOLIC,
            rules.sbp_min,
            rules.sbp_max,
            PHYSIO_RANGE_SBP,
        ),
        (
            SignalCategory.BP_DIASTOLIC,
            rules.dbp_min,
            rules.dbp_max,
            PHYSIO_RANGE_DBP,
        ),
        (
            SignalCategory.BP_MEAN,
            rules.map_min,
            rules.map_max,
            PHYSIO_RANGE_MAP,
        ),
        (
            SignalCategory.HEART_RATE,
            rules.hr_min,
            rules.hr_max,
            PHYSIO_RANGE_HR,
        ),
    ]:
        for sig in _find_all_signals_by_category(session, category):
            mask = _out_of_range_mask(_native_values(sig), lo, hi)
            if mask is not None:
                _or_check_into(
                    check_masks,
                    sig.signal_id,
                    check_name,
                    mask,
                )

    bp_groups = _bp_axis_family_groups(session)
    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp_vals = _native_values(sbp_sig)
            if sbp_vals is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp_vals = _native_values(dbp_sig)
                if dbp_vals is None or len(sbp_vals) != len(dbp_vals):
                    continue
                pp_mask = _out_of_range_mask(
                    sbp_vals - dbp_vals,
                    rules.pp_min,
                    rules.pp_max,
                )
                if pp_mask is not None and np.any(pp_mask):
                    _or_check_into(
                        check_masks,
                        sbp_sig.signal_id,
                        PHYSIO_RANGE_PP,
                        pp_mask,
                    )
                    _or_check_into(
                        check_masks,
                        dbp_sig.signal_id,
                        PHYSIO_RANGE_PP,
                        pp_mask,
                    )

    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp_v = _native_values(sbp_sig)
            if sbp_v is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp_v = _native_values(dbp_sig)
                if dbp_v is None or len(sbp_v) != len(dbp_v):
                    continue
                for map_sig in by_cat.get(SignalCategory.BP_MEAN, []):
                    map_v = _native_values(map_sig)
                    if map_v is None or len(sbp_v) != len(map_v):
                        continue
                    valid = ~np.isnan(sbp_v) & ~np.isnan(dbp_v) & ~np.isnan(map_v)
                    cons_mask = valid & (
                        (dbp_v > map_v + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                        | (map_v > sbp_v + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                    )
                    if np.any(cons_mask):
                        _or_check_into(
                            check_masks,
                            sbp_sig.signal_id,
                            PHYSIO_CONSISTENCY,
                            cons_mask,
                        )
                        _or_check_into(
                            check_masks,
                            dbp_sig.signal_id,
                            PHYSIO_CONSISTENCY,
                            cons_mask,
                        )
                        _or_check_into(
                            check_masks,
                            map_sig.signal_id,
                            PHYSIO_CONSISTENCY,
                            cons_mask,
                        )

    ibi_signals = _find_all_signals_by_category(session, SignalCategory.IBI)
    for ibi_sig in ibi_signals:
        ibi_vals = _native_values(ibi_sig)
        if ibi_vals is not None:
            mask = _out_of_range_mask(
                ibi_vals,
                config.bp_rules.ibi_min_ms,
                config.bp_rules.ibi_max_ms,
            )
            if mask is not None:
                _or_check_into(
                    check_masks,
                    ibi_sig.signal_id,
                    RHYTHM_IBI_RANGE,
                    mask,
                )

    for signal_id, check, mask in _rhythm_delta_masks(session, config):
        if check != RHYTHM_DELTA_T or mask.any():
            _or_check_into(check_masks, signal_id, check, mask)

    return check_masks


def _collect_beat_masks(
    session: SessionSignals,
    config: QCConfig,
    _index: Optional[Dict[SignalCategory, SignalSeries]] = None,
) -> Dict[str, np.ndarray]:
    """Build physiologic range and rhythm masks before device checks."""
    beat_masks: Dict[str, np.ndarray] = {}
    rules = config.bp_rules

    # Retained physiologic range evidence (per-beat).
    for category, lo, hi in [
        (SignalCategory.BP_SYSTOLIC, rules.sbp_min, rules.sbp_max),
        (SignalCategory.BP_DIASTOLIC, rules.dbp_min, rules.dbp_max),
        (SignalCategory.BP_MEAN, rules.map_min, rules.map_max),
        (SignalCategory.HEART_RATE, rules.hr_min, rules.hr_max),
    ]:
        for sig in _find_all_signals_by_category(session, category):
            mask = _out_of_range_mask(_native_values(sig), lo, hi)
            if mask is not None:
                _or_into(beat_masks, sig.signal_id, mask)

    # Pulse pressure per-beat mask — PP = SBP - DBP; flag beats on
    # BOTH SBP and DBP signals where PP is out of range.
    bp_groups = _bp_axis_family_groups(session)
    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp_vals = _native_values(sbp_sig)
            if sbp_vals is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp_vals = _native_values(dbp_sig)
                if dbp_vals is None or len(sbp_vals) != len(dbp_vals):
                    continue
                pp = sbp_vals - dbp_vals
                pp_mask = _out_of_range_mask(pp, rules.pp_min, rules.pp_max)
                if pp_mask is not None and np.any(pp_mask):
                    _or_into(beat_masks, sbp_sig.signal_id, pp_mask)
                    _or_into(beat_masks, dbp_sig.signal_id, pp_mask)

    # Blood-pressure consistency per beat: DBP <= MAP <= SBP
    # (BP_CROSS_CHANNEL_TOLERANCE_MMHG tolerance).
    for group in bp_groups:
        by_cat = group["by_category"]
        for sbp_sig in by_cat.get(SignalCategory.BP_SYSTOLIC, []):
            sbp_v = _native_values(sbp_sig)
            if sbp_v is None:
                continue
            for dbp_sig in by_cat.get(SignalCategory.BP_DIASTOLIC, []):
                dbp_v = _native_values(dbp_sig)
                if dbp_v is None or len(sbp_v) != len(dbp_v):
                    continue
                for map_sig in by_cat.get(SignalCategory.BP_MEAN, []):
                    map_v = _native_values(map_sig)
                    if map_v is None or len(sbp_v) != len(map_v):
                        continue
                    valid = ~np.isnan(sbp_v) & ~np.isnan(dbp_v) & ~np.isnan(map_v)
                    cons_mask = valid & (
                        (dbp_v > map_v + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                        | (map_v > sbp_v + BP_CROSS_CHANNEL_TOLERANCE_MMHG)
                    )
                    if np.any(cons_mask):
                        _or_into(beat_masks, sbp_sig.signal_id, cons_mask)
                        _or_into(beat_masks, dbp_sig.signal_id, cons_mask)
                        _or_into(beat_masks, map_sig.signal_id, cons_mask)

    # Retained rhythm evidence (per-beat).
    # IBI range from QCConfig (adult default 300-2000 ms).
    ibi_signals = _find_all_signals_by_category(session, SignalCategory.IBI)
    for ibi_sig in ibi_signals:
        ibi_vals = _native_values(ibi_sig)
        if ibi_vals is not None:
            mask = _out_of_range_mask(
                ibi_vals,
                config.bp_rules.ibi_min_ms,
                config.bp_rules.ibi_max_ms,
            )
            if mask is not None:
                _or_into(beat_masks, ibi_sig.signal_id, mask)

    for signal_id, check, mask in _rhythm_delta_masks(session, config):
        if check != RHYTHM_DELTA_T or mask.any():
            _or_into(beat_masks, signal_id, mask)

    return beat_masks


def run_qc_pipeline(
    session: SessionSignals,
    config: QCConfig,
) -> QCResult:
    """Run the default retained QC checks and return flags + per-beat masks.

    Parameters
    ----------
    session : SessionSignals
        Native session signals (each signal on its own time axis).
    config : QCConfig
        Explicit pipeline configuration. Silent fallback to defaults is not
        allowed for scientific runs.

    Returns
    -------
    QCResult
        ``.flags``: session-level ``dict[str, bool]`` (includes ``"ANY"``).
        ``.beat_masks``: per-signal ``dict[str, np.ndarray]`` where
        ``True`` = beat excluded by QC.
        ``.check_masks``: per-signal, per-check masks used to localize QC
        evidence to analysis segments in the UI/export audit trail.
    """
    diag.event("qc.started", {"session_key": session.session_key})
    qc_warnings: list[str] = []

    if config is None:
        raise ValueError(
            "run_qc_pipeline requires an explicit QCConfig. Silent fallback "
            "to defaults is not allowed."
        )

    if not session.signals:
        return QCResult(flags={"ANY": False}, beat_masks={})

    enabled_checks = [
        "no_beat",
        "physiologic_plausibility",
        "rhythm",
    ]
    diag.event("qc.config", {
        "enabled_checks": enabled_checks,
        "n_signals": len(session.signals),
        "signal_ids": list(session.signals.keys()),
    })

    # Provenance: verify the complete input from the latest upstream stage for
    # this signal.  Detection workers may apply interpolation before QC, so
    # checking only against detection would falsely report a mismatch.
    # Detection workers may apply interpolation before QC, so checking only
    # against detection would falsely report a chain-of-custody mismatch.
    for sig_id, sig in session.signals.items():
        from_stage = diag.provenance.latest_output_stage(
            sig_id,
            ("ingest", "detection", "interpolation", "sample_review"),
            scope=provenance_scope(sig),
        )
        if from_stage is not None:
            arrays = (
                raw_signal_payload(sig)
                if from_stage == "ingest"
                else transformed_signal_payload(sig)
            )
            diag.provenance.verify_input(
                "qc",
                from_stage,
                sig_id,
                arrays,
                scope=provenance_scope(sig),
                raise_on_mismatch=provenance_scope(sig) is not None,
            )

    # Pre-build category→signal index (O(signals) once, O(1) per lookup)
    cat_index = _build_category_index(session, warnings=qc_warnings)

    # Report which QC-relevant categories are present vs missing so that
    # silent check-skips are visible in the diagnostic log.
    _QC_RELEVANT_CATEGORIES = {
        SignalCategory.BP_SYSTOLIC, SignalCategory.BP_DIASTOLIC,
        SignalCategory.BP_MEAN, SignalCategory.HEART_RATE,
        SignalCategory.IBI, SignalCategory.PULSE_PRESSURE,
    }
    resolved_cats = set(cat_index.keys())
    missing_cats = _QC_RELEVANT_CATEGORIES - resolved_cats
    if missing_cats:
        missing_names = sorted(c.name for c in missing_cats)
        diag.event("qc.missing_categories", {
            "missing": missing_names,
            "resolved": sorted(c.name for c in resolved_cats),
        }, level="info")

    all_flags: Dict[str, bool] = {}

    no_beat_flags = _default_no_beat_device_state(session, config)
    all_flags.update(no_beat_flags)
    diag.event("qc.check_group_complete", {
        "group": "no_beat",
        "flags_raised": [k for k, v in no_beat_flags.items() if v],
    })
    physio_flags = physiologic_plausibility_qc(session, config)
    all_flags.update(physio_flags)
    diag.event("qc.check_group_complete", {
        "group": "physiologic_plausibility",
        "flags_raised": [k for k, v in physio_flags.items() if v],
    })
    rhythm_flags = rhythm_qc(session, config)
    all_flags.update(rhythm_flags)
    diag.event("qc.check_group_complete", {
        "group": "rhythm",
        "flags_raised": [k for k, v in rhythm_flags.items() if v],
    })

    all_flags["ANY"] = any(all_flags.values())

    # Build per-check masks for segment-scoped display/provenance, plus
    # the historical OR-union masks used by downstream segment statistics.
    check_masks = _collect_check_masks(
        session, config, _index=cat_index,
    )

    # Build per-signal per-beat masks from the retained checks.
    beat_masks = _collect_beat_masks(
        session, config, _index=cat_index,
    )

    # ── Cross-signal cardiovascular mask propagation ────────────
    # Group cardiovascular signals that share the SAME time axis, then
    # OR-merge masks so a beat flagged on any cardiovascular
    # signal is flagged on all co-temporal ones.
    cv_axis_groups = _cardiovascular_axis_groups(session)

    cv_sids_by_axis: Dict[tuple, list[str]] = {
        (
            group["n"],
            group["first_t"],
            group["last_t"],
            idx,
        ): list(group["sids"])
        for idx, group in enumerate(cv_axis_groups)
    }
    groups_by_n: dict[int, list[dict[str, Any]]] = {}
    for group in cv_axis_groups:
        groups_by_n.setdefault(int(group["n"]), []).append(group)
    axis_splits = {
        str(n): [
            {
                "signals": list(group["sids"]),
                "first_time_min": min(group["first_times"]),
                "first_time_max": max(group["first_times"]),
                "last_time_min": min(group["last_times"]),
                "last_time_max": max(group["last_times"]),
            }
            for group in groups
        ]
        for n, groups in groups_by_n.items()
        if len(groups) > 1
    }
    if axis_splits:
        logger.warning(
            "Cardiovascular QC mask propagation split same-length signals "
            "across different time-axis groups: %s",
            axis_splits,
        )
        diag.event("qc.cardiovascular_mask_propagation_axis_split", {
            "axis_tolerance_sec": _CV_AXIS_ATOL_SEC,
            "groups": axis_splits,
        }, level="warn")

    propagated_extra = 0
    propagated_check_extra = 0
    for axis_key, sids in cv_sids_by_axis.items():
        if len(sids) < 2:
            continue
        length = axis_key[0]
        # Compute the union mask across all CV signals in this group
        union_mask = np.zeros(length, dtype=bool)
        for sid in sids:
            if sid in beat_masks:
                union_mask |= beat_masks[sid]
        # Only propagate if the union actually has flags
        if not np.any(union_mask):
            continue
        # Propagate back: count new flags per signal, then apply
        for sid in sids:
            if sid not in beat_masks:
                beat_masks[sid] = np.zeros(length, dtype=bool)
            before = int(np.sum(beat_masks[sid]))
            beat_masks[sid] |= union_mask
            after = int(np.sum(beat_masks[sid]))
            propagated_extra += after - before

        union_check_masks: Dict[str, np.ndarray] = {}
        for sid in sids:
            for check_name, check_mask in check_masks.get(sid, {}).items():
                if check_mask is None or len(check_mask) != length:
                    continue
                existing = union_check_masks.setdefault(
                    check_name,
                    np.zeros(length, dtype=bool),
                )
                existing |= np.asarray(check_mask, dtype=bool)
        for sid in sids:
            signal_check_masks = check_masks.setdefault(sid, {})
            for check_name, union_check_mask in union_check_masks.items():
                if not np.any(union_check_mask):
                    continue
                if check_name not in signal_check_masks:
                    signal_check_masks[check_name] = np.zeros(length, dtype=bool)
                before = int(np.sum(signal_check_masks[check_name]))
                signal_check_masks[check_name] |= union_check_mask
                after = int(np.sum(signal_check_masks[check_name]))
                propagated_check_extra += after - before

    if propagated_extra > 0:
        diag.event("qc.cardiovascular_mask_propagation", {
            "extra_beats_flagged": propagated_extra,
            "extra_check_mask_beats_flagged": propagated_check_extra,
            "cv_groups": {str(k): v for k, v in cv_sids_by_axis.items()},
        })

    # A cardiovascular group may contain signals ineligible for device QC.
    # Apply device evidence after the group union to keep this gate intact.
    no_beat_status = _apply_no_beat_masks(session, beat_masks, check_masks, qc_warnings)
    total_flags = sum(1 for v in all_flags.values() if v)
    total_masked_beats = sum(
        int(np.sum(m)) for m in beat_masks.values() if m is not None)
    diag.event("qc.pipeline_complete", {
        "total_flags": total_flags,
        "flags": {k: v for k, v in all_flags.items()},
        "total_masked_beats": total_masked_beats,
        "beat_masks_signals": list(beat_masks.keys()),
        "check_masks_signals": list(check_masks.keys()),
    })

    # Provenance: validate masks, then record the complete signal + aggregate
    # and per-check QC payload.  Segment computation reconstructs this exact
    # payload, so changing any QC decision breaks the hand-off hash.
    for sig_id, sig in session.signals.items():
        mask = beat_masks.get(sig_id)
        if mask is not None:
            diag.invariants.check_mask_shape(
                sig_id, len(sig.y_original), len(mask), "beat_masks")
            if len(mask) != len(sig.y_original):
                raise RuntimeError(
                    f"beat_masks length ({len(mask)}) != signal length "
                    f"({len(sig.y_original)}) for '{sig_id}'"
                )
        for check_name, check_mask in check_masks.get(sig_id, {}).items():
            if check_mask is None:
                continue
            diag.invariants.check_mask_shape(
                sig_id,
                len(sig.y_original),
                len(check_mask),
                f"check_masks.{check_name}",
            )
            if len(check_mask) != len(sig.y_original):
                raise RuntimeError(
                    f"check_masks[{check_name!r}] length ({len(check_mask)}) "
                    f"!= signal length ({len(sig.y_original)}) for "
                    f"'{sig_id}'"
                )
        diag.provenance.record_output(
            "qc",
            sig_id,
            qc_signal_payload(
                sig,
                mask,
                check_masks.get(sig_id),
            ),
            scope=provenance_scope(sig),
        )
        if sig.y_cleaned is not None:
            diag.checkpoint("data.nan_inf_audit", {
                "stage": "qc", "signal_id": sig_id,
                "n_nan": int(np.sum(np.isnan(sig.y_cleaned))),
                "n_inf": int(np.sum(np.isinf(sig.y_cleaned))),
            })
            n_masked = int(np.sum(mask)) if mask is not None else 0
            total = len(sig.y_original)
            if total > 0:
                diag.anomalies.check_qc_masking(
                    sig_id, n_masked / total * 100)

    return QCResult(
        flags=all_flags,
        beat_masks=beat_masks,
        check_masks=check_masks,
        warnings=qc_warnings,
        no_beat_status=no_beat_status,
    )
