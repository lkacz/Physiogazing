"""
Tier 1 → Tier 2 bridge — convert raw signal processing outputs to SignalSeries.

Derived beat-level signals (IBI, HR from ECG) become standard
SignalSeries objects that the existing Tier 2 pipeline (detection,
QC, segments, export) processes without modification.

Epoch-level features (accelerometry RMS, vector magnitude) become
SignalSeries on an epoch-center time axis — the heterogeneous
segment system handles them automatically.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nova_research.signal_identity import build_signal_id
from nova_research.tier1_config import PPGProcessingConfig
from nova_services.signal_model import SignalSeries
from nova_services.diagnostic_recorder import diag
from nova_services.provenance_payloads import raw_signal_payload
from nova_services.tier1_edits import Tier1EditsStore
from nova_services.tier1_annotations import interval_coverage, interval_valid_mask
from nova_services.tier1_model import (
    ECGDetectionResult,
    EpochFeatureResult,
    RespiratoryResult,
    PPGDetectionResult,
)


_DERIVED_SOURCE = "derived"
_RESPIRATORY_DERIVED_METADATA = {"signal_category": "RESPIRATORY"}


def _tier1_parent_metadata(result: Any) -> tuple[dict[str, Any], str | None]:
    """Build exported raw-parent lineage and the internal recording scope."""
    params = (
        result.processing_params
        if isinstance(getattr(result, "processing_params", None), dict)
        else {}
    )
    metadata: dict[str, Any] = {}
    for key in (
        "parent_raw_signal_id",
        "parent_raw_stage",
        "parent_raw_hash",
    ):
        if key in params:
            metadata[key] = params[key]

    scope_value = str(params.get("_provenance_scope", "") or "").strip()
    parent_axes = params.get("parent_raw_lineage")
    if isinstance(parent_axes, dict):
        canonical_axes = {
            str(axis): dict(lineage)
            for axis, lineage in sorted(
                parent_axes.items(),
                key=lambda item: str(item[0]),
            )
            if isinstance(lineage, dict)
        }
        metadata["parent_raw_lineage"] = canonical_axes
        axis_scopes = {
            str(lineage.get("_provenance_scope", "") or "").strip()
            for lineage in canonical_axes.values()
        }
        axis_scopes.discard("")
        if not scope_value and len(axis_scopes) == 1:
            scope_value = next(iter(axis_scopes))

    if scope_value:
        metadata["parent_raw_scope"] = scope_value
    return metadata, scope_value or None


def _attach_tier1_parent_metadata(
    signals: dict[str, SignalSeries],
    result: Any,
) -> dict[str, SignalSeries]:
    """Propagate raw parent hash and recording scope to bridge outputs."""
    parent_metadata, scope = _tier1_parent_metadata(result)
    for signal in signals.values():
        signal.metadata.update(parent_metadata)
        if isinstance(result, (ECGDetectionResult, PPGDetectionResult)):
            positions = signal.metadata["source_interval_index"]
            signal.metadata["tier1_coverage"] = interval_coverage(result, positions)
        signal._provenance_scope = scope
        if scope:
            parent_hashes = []
            parent_hash = parent_metadata.get("parent_raw_hash")
            if parent_hash:
                parent_hashes.append(str(parent_hash))
            parent_axes = parent_metadata.get("parent_raw_lineage")
            if isinstance(parent_axes, dict):
                parent_hashes.extend(
                    str(lineage.get("parent_raw_hash"))
                    for lineage in parent_axes.values()
                    if isinstance(lineage, dict)
                    and lineage.get("parent_raw_hash")
                )
            if not parent_hashes:
                raise RuntimeError(
                    "Scoped Tier 1 bridge output has no verified raw parent "
                    f"hash: {scope}::{signal.signal_id}"
                )
            output_hash = diag.provenance.record_output(
                "tier1",
                signal.signal_id,
                raw_signal_payload(signal),
                scope=scope,
            )
            diag.event("provenance.parent_child", {
                "scope": scope,
                "parent_stage": "raw_ingest",
                "parent_signal_id": parent_metadata.get(
                    "parent_raw_signal_id"
                ),
                "parent_hashes": sorted(set(parent_hashes)),
                "child_stage": "tier1",
                "child_signal_id": signal.signal_id,
                "child_hash": output_hash,
            }, level="debug")
    return signals


def ecg_result_to_signal_series(
    result: ECGDetectionResult,
    edits_store: Tier1EditsStore | None = None,
) -> dict[str, SignalSeries]:
    """Convert ECG detection results to beat-level SignalSeries.

    Produces IBI(ms) and HR(bpm) signals.  If the source ECG has a
    channel suffix (e.g. ``"adi_ecg:ECG_II"``), it is incorporated
    into the derived signal ID to avoid collisions when multiple ECG
    channels are processed.

    If *edits_store* is provided and has edits, the algorithmic result
    is corrected before conversion.
    """
    if edits_store and edits_store.has_edits:
        result = edits_store.apply_to_ecg_result(result)

    signals: dict[str, SignalSeries] = {}

    if len(result.ibi_ms) == 0:
        return signals

    # Derive a suffix from the source channel to disambiguate multi-lead ECG.
    # "adi_ecg:ECG_II" → "_ECG_II";  single-channel → "" (no suffix).
    _src_name = result.signal_id.split(":", 1)[1] if ":" in result.signal_id else ""
    _suffix = f"_{_src_name}" if _src_name else ""

    # IBI series: aligned to the second beat of each pair
    ibi_times = result.r_peak_times_sec[1:]  # n_peaks - 1
    ibi_values = result.ibi_ms

    # Filter out artifact AND ectopic beats (Batch MM).  An IBI is
    # derived from two consecutive R-peaks, so BOTH beats must be
    # neither artifact nor ectopic.  Empirical end-to-end research
    # (scripts/research_hrv_endtoend.py) found that including
    # ectopic-adjacent IBIs in HRV computation over-estimated SDNN /
    # RMSSD by 10x on low-variance signals.  The standard HRV
    # practice (Task Force 1996; Kubios HRV) drops both 'A' and 'E'
    # IBIs from time-domain HRV.  This change matches that
    # convention.
    annot_first = result.beat_annotations[:-1]   # first beat of each pair
    annot_second = result.beat_annotations[1:]   # second beat of each pair
    valid = interval_valid_mask(result.beat_annotations)
    if not np.any(valid):
        return signals

    ibi_name = f"IBI{_suffix}(ms)" if _suffix else "IBI(ms)"
    ibi_id = build_signal_id(_DERIVED_SOURCE, ibi_name)
    # Batch OO: attach signal_category so segments.py can compute PRV on
    # derived IBI columns regardless of name (IBI_ECG_II, PPI, etc.).
    # Pre-fix segments.py looked up get_descriptor_by_column(name) which
    # only matched the Finapres registry entry for exact "IBI(ms)" --
    # so ADI ECG derived IBIs got no SDNN/RMSSD/LF/HF.
    n_ibi_dropped_ectopic = int(
        np.sum((annot_first == "E") | (annot_second == "E"))
    )
    _lead_selection_metadata = {
        key: result.processing_params[key]
        for key in (
            "is_primary_ecg_lead",
            "primary_ecg_signal_id",
            "ecg_lead_selection_rank",
            "ecg_lead_selection_basis",
        )
        if key in result.processing_params
    }
    # Position of each retained interval in the ORIGINAL interval sequence.
    # Compacting the arrays makes dropped ectopic/artifact intervals invisible
    # to the successive-pair rule downstream, so RMSSD/pNN/SD1 and the
    # entropy/DFA contiguous-run logic would silently bridge across them.
    source_interval_index = np.flatnonzero(valid).astype(np.int64)
    signals[ibi_id] = SignalSeries(
        signal_id=ibi_id,
        name=ibi_name,
        source=_DERIVED_SOURCE,
        x_time_sec=ibi_times[valid].copy(),
        y_original=ibi_values[valid].copy(),
        metadata=_edit_metadata(
            {
                "original_column": ibi_name,
                "source_file_type": _DERIVED_SOURCE,
                "derived_from": result.signal_id,
                "peak_method": result.processing_params.get("peak_method", ""),
                "prv_ibi_min_ms": result.processing_params.get("min_rr_ms"),
                "prv_ibi_max_ms": result.processing_params.get("max_rr_ms"),
                "n_ectopic": result.n_ectopic,
                "n_artifact": result.n_artifact,
                "n_ibi_dropped_ectopic": n_ibi_dropped_ectopic,
                "source_interval_index": source_interval_index,
                "n_restart_after_invalid": int(
                    np.sum(result.beat_annotations == "S")
                ),
                "signal_category": "IBI",
                **_lead_selection_metadata,
            },
            edits_store,
        ),
    )

    # HR series: same time axis as IBI
    hr_values = result.hr_bpm
    hr_valid = valid & np.isfinite(hr_values)
    if np.any(hr_valid):
        hr_name = f"HR{_suffix}(bpm)" if _suffix else "HR(bpm)"
        hr_id = build_signal_id(_DERIVED_SOURCE, hr_name)
        signals[hr_id] = SignalSeries(
            signal_id=hr_id,
            name=hr_name,
            source=_DERIVED_SOURCE,
            x_time_sec=ibi_times[hr_valid].copy(),
            y_original=hr_values[hr_valid].copy(),
            metadata=_edit_metadata(
                {
                    "original_column": hr_name,
                    "source_interval_index": np.flatnonzero(hr_valid),
                    "source_file_type": _DERIVED_SOURCE,
                    "derived_from": result.signal_id,
                    "signal_category": "HEART_RATE",
                    **_lead_selection_metadata,
                },
                edits_store,
            ),
        )

    return _attach_tier1_parent_metadata(signals, result)


def epoch_result_to_signal_series(
    result: EpochFeatureResult,
) -> dict[str, SignalSeries]:
    """Convert epoch features to SignalSeries on epoch-center time axis.

    Produces one SignalSeries per feature:
    - ``derived:accel_rms_x``, ``derived:accel_rms_y``, ``derived:accel_rms_z``
    - ``derived:accel_vm`` (vector magnitude)
    - ``derived:accel_counts`` (activity counts)
    - (or ``gyro_rms_x`` etc. for gyroscopy)
    """
    signals: dict[str, SignalSeries] = {}

    label = result.source_label  # "accel" or "gyro"
    t = result.epoch_center_sec

    if len(t) == 0:
        return signals

    # Determine unit: use source-specific defaults for accel/gyro,
    # fall back to the unit stored in processing_params for generic signals.
    if label == "accel":
        _unit = "g"
    elif label == "gyro":
        _unit = "deg/s"
    else:
        _unit = result.processing_params.get("unit", "")

    _source_metadata = _epoch_provenance_metadata(result)

    for axis, values in result.rms_per_axis.items():
        name = f"{label}_rms_{axis}"
        sig_id = build_signal_id(_DERIVED_SOURCE, name)
        valid = np.isfinite(values)
        if not np.any(valid):
            continue
        signals[sig_id] = SignalSeries(
            signal_id=sig_id,
            name=name,
            source=_DERIVED_SOURCE,
            x_time_sec=t[valid].copy(),
            y_original=values[valid].copy(),
            metadata={
                "original_column": name,
                "source_file_type": _DERIVED_SOURCE,
                "epoch_duration_sec": result.epoch_duration_sec,
                "unit": _unit,
                **_source_metadata,
            },
        )

    if result.vector_magnitude is not None:
        name = f"{label}_vm"
        sig_id = build_signal_id(_DERIVED_SOURCE, name)
        valid = np.isfinite(result.vector_magnitude)
        if np.any(valid):
            signals[sig_id] = SignalSeries(
                signal_id=sig_id,
                name=name,
                source=_DERIVED_SOURCE,
                x_time_sec=t[valid].copy(),
                y_original=result.vector_magnitude[valid].copy(),
                metadata={
                    "original_column": name,
                    "source_file_type": _DERIVED_SOURCE,
                    "epoch_duration_sec": result.epoch_duration_sec,
                    "unit": _unit,
                    **_source_metadata,
                },
            )

    if result.activity_counts is not None:
        name = f"{label}_counts"
        sig_id = build_signal_id(_DERIVED_SOURCE, name)
        valid = np.isfinite(result.activity_counts)
        if np.any(valid):
            signals[sig_id] = SignalSeries(
                signal_id=sig_id,
                name=name,
                source=_DERIVED_SOURCE,
                x_time_sec=t[valid].copy(),
                y_original=result.activity_counts[valid].copy(),
                metadata={
                    "original_column": name,
                    "source_file_type": _DERIVED_SOURCE,
                    "epoch_duration_sec": result.epoch_duration_sec,
                    "unit": "counts",
                    **_source_metadata,
                },
            )

    return _attach_tier1_parent_metadata(signals, result)


def _epoch_provenance_metadata(result: EpochFeatureResult) -> dict[str, Any]:
    """Return raw-channel provenance for epoch-derived signals."""
    params = (
        result.processing_params
        if isinstance(result.processing_params, dict)
        else {}
    )

    axis_signal_ids: dict[str, str] = {}
    raw_axis_ids = params.get("axis_signal_ids")
    if isinstance(raw_axis_ids, dict):
        for axis, signal_id in sorted(
            raw_axis_ids.items(),
            key=lambda item: str(item[0]),
        ):
            clean_signal_id = str(signal_id or "").strip()
            clean_axis = str(axis or "").strip()
            if clean_axis and clean_signal_id:
                axis_signal_ids[clean_axis] = clean_signal_id

    source_ids = _clean_signal_id_list(params.get("derived_from_signal_ids"))
    if not source_ids and axis_signal_ids:
        source_ids = list(dict.fromkeys(axis_signal_ids.values()))

    metadata: dict[str, Any] = {}
    if source_ids:
        metadata["derived_from_signal_ids"] = source_ids
        if len(source_ids) == 1:
            metadata["derived_from"] = source_ids[0]
    if axis_signal_ids:
        metadata["derived_from_axes"] = axis_signal_ids
    return metadata


def _clean_signal_id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    else:
        try:
            candidates = list(value)
        except TypeError:
            candidates = [value]

    cleaned: list[str] = []
    for candidate in candidates:
        signal_id = str(candidate or "").strip()
        if signal_id and signal_id not in cleaned:
            cleaned.append(signal_id)
    return cleaned


def respiratory_result_to_signal_series(
    result: RespiratoryResult,
    edits_store: Tier1EditsStore | None = None,
) -> dict[str, SignalSeries]:
    """Convert respiratory detection results to beat-level SignalSeries.

    Produces BreathRate(bpm) and BreathInterval(sec) signals.
    """
    if edits_store and edits_store.has_edits:
        result = edits_store.apply_to_respiratory_result(result)

    signals: dict[str, SignalSeries] = {}

    # Every per-breath derivative must honor the same acquisition-quality
    # boundary.  Artifact breaths may carry finite placeholder amplitudes,
    # SQI, RVT, or sigh values; finiteness alone is not evidence of validity.
    peak_times_full = result.breath_peak_times_sec
    peak_quality_valid = (
        np.isfinite(peak_times_full)
        & (np.asarray(result.breath_annotations) != "A")
    )

    # Derive suffix from source channel
    _src_name = result.signal_id.split(":", 1)[1] if ":" in result.signal_id else ""
    _suffix = f"_{_src_name}" if _src_name else ""

    if len(result.breath_intervals_sec) > 0:
        # Breath interval series: aligned to the right boundary (second peak)
        # of each inter-breath interval.
        bi_times = result.breath_peak_times_sec[1:]
        bi_values = result.breath_intervals_sec

        # Filter artifact-annotated breaths.  An interval spans two peaks;
        # both must be non-artifact.
        annot_first = result.breath_annotations[:-1]
        annot_second = result.breath_annotations[1:]
        valid = np.isfinite(bi_values) & (annot_first != "A") & (annot_second != "A")

        if np.any(valid):
            bi_name = f"BreathInterval{_suffix}(sec)" if _suffix else "BreathInterval(sec)"
            bi_id = build_signal_id(_DERIVED_SOURCE, bi_name)
            signals[bi_id] = SignalSeries(
                signal_id=bi_id,
                name=bi_name,
                source=_DERIVED_SOURCE,
                x_time_sec=bi_times[valid].copy(),
                y_original=bi_values[valid].copy(),
                metadata=_edit_metadata(
                    {
                        "original_column": bi_name,
                        "source_file_type": _DERIVED_SOURCE,
                        "derived_from": result.signal_id,
                        **_RESPIRATORY_DERIVED_METADATA,
                    },
                    edits_store,
                ),
            )

            # Breath rate series
            br_values = result.breath_rate_bpm
            br_valid = valid & np.isfinite(br_values)
            if np.any(br_valid):
                br_name = f"BreathRate{_suffix}(bpm)" if _suffix else "BreathRate(bpm)"
                br_id = build_signal_id(_DERIVED_SOURCE, br_name)
                signals[br_id] = SignalSeries(
                    signal_id=br_id,
                    name=br_name,
                    source=_DERIVED_SOURCE,
                    x_time_sec=bi_times[br_valid].copy(),
                    y_original=br_values[br_valid].copy(),
                    metadata=_edit_metadata(
                        {
                            "original_column": br_name,
                            "source_file_type": _DERIVED_SOURCE,
                            "derived_from": result.signal_id,
                            **_RESPIRATORY_DERIVED_METADATA,
                        },
                        edits_store,
                    ),
                )

    # ── respbelt-derived windowed signals ──────────────────────────
    if result.window_times_sec is not None and result.window_sqi is not None:
        _rb_window_signals = {
            "RR_Fused": (result.window_rr_fused_bpm, "bpm"),
            "RespDepth_Rel": (result.window_depth_rel, "AU"),
            "RespSQI": (result.window_sqi, ""),
            "RespConfidence": (result.window_confidence, ""),
        }
        if result.window_rvt is not None:
            _rb_window_signals["RVT"] = (result.window_rvt, "AU/s")

        for metric_name, (values, unit) in _rb_window_signals.items():
            if values is None:
                continue
            metric_times, metric_values, clipped = _align_time_value_pair(
                result.window_times_sec,
                values,
            )
            valid_mask = np.isfinite(metric_times) & np.isfinite(metric_values)
            if not np.any(valid_mask):
                continue
            full_name = f"{metric_name}{_suffix}({unit})" if unit else f"{metric_name}{_suffix}"
            sid = build_signal_id(_DERIVED_SOURCE, full_name)
            metadata = {
                "original_column": full_name,
                "source_file_type": _DERIVED_SOURCE,
                "derived_from": result.signal_id,
                "respbelt": True,
                **_RESPIRATORY_DERIVED_METADATA,
            }
            if clipped:
                metadata["respbelt_length_clipped"] = True
            signals[sid] = SignalSeries(
                signal_id=sid,
                name=full_name,
                source=_DERIVED_SOURCE,
                x_time_sec=metric_times[valid_mask].copy(),
                y_original=metric_values[valid_mask].copy(),
                metadata=_edit_metadata(metadata, edits_store),
            )

    # ── per-breath amplitudes ────────────────────────────────────
    if result.breath_amplitudes is not None and len(result.breath_amplitudes) > 0:
        amp_times, amp_values, clipped = _align_time_value_pair(
            result.breath_peak_times_sec,
            result.breath_amplitudes,
        )
        amp_valid = (
            np.isfinite(amp_times)
            & np.isfinite(amp_values)
            & peak_quality_valid[:len(amp_times)]
        )
        if np.any(amp_valid):
            # Align to peak times (same length as breath_peak_times_sec)
            amp_name = f"BreathAmplitude{_suffix}(AU)"
            amp_id = build_signal_id(_DERIVED_SOURCE, amp_name)
            metadata = {
                "original_column": amp_name,
                "source_file_type": _DERIVED_SOURCE,
                "derived_from": result.signal_id,
                "respbelt": True,
                **_RESPIRATORY_DERIVED_METADATA,
            }
            if clipped:
                metadata["respbelt_length_clipped"] = True
            signals[amp_id] = SignalSeries(
                signal_id=amp_id,
                name=amp_name,
                source=_DERIVED_SOURCE,
                x_time_sec=amp_times[amp_valid].copy(),
                y_original=amp_values[amp_valid].copy(),
                metadata=_edit_metadata(metadata, edits_store),
            )

    # ── Batch QQ: per-breath SQI / RVT derived signals ────────────
    # Previously these fields existed on RespiratoryResult and reached
    # the CSV per-breath export, but never became SignalSeries, so the
    # segment_stats layer could not compute per-segment aggregates
    # (mean SQI per segment, median RVT per segment).  Now wired so
    # SegmentResult.per_signal_stats gets BreathSQI_mean etc.
    for arr_attr, signal_suffix, units, description in (
        ("breath_sqi", "BreathSQI", None,
         "Per-breath local amplitude-consistency SQI (0-1)."),
        ("breath_rvt", "BreathRVT", "AU/s",
         "Per-breath simplified Birn-2006 RVT (amp/cycle_dur)."),
    ):
        vals = getattr(result, arr_attr, None)
        if (
            vals is not None and len(vals) == len(peak_times_full)
            and len(peak_times_full) > 0
        ):
            pv_times, pv_values, clipped = _align_time_value_pair(
                peak_times_full, np.asarray(vals, dtype=np.float64),
            )
            pv_valid = (
                np.isfinite(pv_times)
                & np.isfinite(pv_values)
                & peak_quality_valid[:len(pv_times)]
            )
            if np.any(pv_valid):
                full = f"{signal_suffix}{_suffix}"
                if units:
                    full = f"{full}({units})"
                sid = build_signal_id(_DERIVED_SOURCE, full)
                metadata = {
                    "original_column": full,
                    "source_file_type": _DERIVED_SOURCE,
                    "derived_from": result.signal_id,
                    "respbelt": True,
                    "description": description,
                    **_RESPIRATORY_DERIVED_METADATA,
                }
                if units:
                    metadata["units"] = units
                if clipped:
                    metadata["respbelt_length_clipped"] = True
                if arr_attr == "breath_rvt":
                    # Honest disclosure of simplified variant.
                    metadata["rvt_method"] = (
                        "amp_over_cycle_birn2006_simplified"
                    )
                signals[sid] = SignalSeries(
                    signal_id=sid, name=full,
                    source=_DERIVED_SOURCE,
                    x_time_sec=pv_times[pv_valid].copy(),
                    y_original=pv_values[pv_valid].copy(),
                    metadata=_edit_metadata(metadata, edits_store),
                )
    # Context label is categorical, not numeric -- don't emit as
    # SignalSeries (the generic aggregators would NaN-ify it).  It
    # remains in the per-breath CSV column only.

    # ── per-breath sigh flags + amplitude ratios ─────────────────
    # Expose sighs as first-class derived signals so they flow through
    # the same wide-format exports as BreathRate and BreathAmplitude.
    # Sighs are RELATIVE-EXCURSION events on a single-belt recording;
    # NEVER interpreted as absolute tidal-volume events.
    sigh_flags = getattr(result, "is_sigh", None)
    sigh_ratios = getattr(result, "sigh_amplitude_ratios", None)
    if (
        sigh_flags is not None and len(sigh_flags) == len(peak_times_full)
        and len(peak_times_full) > 0
    ):
        sigh_name = f"BreathIsSigh{_suffix}"
        sigh_id = build_signal_id(_DERIVED_SOURCE, sigh_name)
        sigh_y = sigh_flags.astype(np.float64)
        sigh_valid = peak_quality_valid.copy()
        if np.any(sigh_valid):
            signals[sigh_id] = SignalSeries(
                signal_id=sigh_id,
                name=sigh_name,
                source=_DERIVED_SOURCE,
                x_time_sec=peak_times_full[sigh_valid].copy(),
                y_original=sigh_y[sigh_valid].copy(),
                metadata=_edit_metadata(
                    {
                        "original_column": sigh_name,
                        "source_file_type": _DERIVED_SOURCE,
                        "derived_from": result.signal_id,
                        "respbelt": True,
                        "sigh_interpretation": "relative_excursion_not_tidal_volume",
                        "encoding": "binary_0_1",
                        **_RESPIRATORY_DERIVED_METADATA,
                    },
                    edits_store,
                ),
            )
    if (
        sigh_ratios is not None and len(sigh_ratios) == len(peak_times_full)
        and len(peak_times_full) > 0
    ):
        ratio_name = f"BreathSighRatio{_suffix}"
        ratio_id = build_signal_id(_DERIVED_SOURCE, ratio_name)
        ratio_valid = peak_quality_valid & np.isfinite(sigh_ratios)
        if np.any(ratio_valid):
            signals[ratio_id] = SignalSeries(
                signal_id=ratio_id,
                name=ratio_name,
                source=_DERIVED_SOURCE,
                x_time_sec=peak_times_full[ratio_valid].copy(),
                y_original=sigh_ratios[ratio_valid].copy(),
                metadata=_edit_metadata(
                    {
                        "original_column": ratio_name,
                        "source_file_type": _DERIVED_SOURCE,
                        "derived_from": result.signal_id,
                        "respbelt": True,
                        "units": "ratio_to_local_baseline",
                        **_RESPIRATORY_DERIVED_METADATA,
                    },
                    edits_store,
                ),
            )

    # ── per-window sigh count ────────────────────────────────────
    window_n_sighs = getattr(result, "window_n_sighs", None)
    if (
        window_n_sighs is not None
        and result.window_times_sec is not None
        and len(window_n_sighs) > 0
    ):
        n_sighs_name = f"SighsPerWindow{_suffix}"
        n_sighs_id = build_signal_id(_DERIVED_SOURCE, n_sighs_name)
        ws_times, ws_values, _clipped = _align_time_value_pair(
            result.window_times_sec,
            np.asarray(window_n_sighs, dtype=np.float64),
        )
        ws_valid = np.isfinite(ws_times) & np.isfinite(ws_values)
        if np.any(ws_valid):
            signals[n_sighs_id] = SignalSeries(
                signal_id=n_sighs_id,
                name=n_sighs_name,
                source=_DERIVED_SOURCE,
                x_time_sec=ws_times[ws_valid].copy(),
                y_original=ws_values[ws_valid].copy(),
                metadata=_edit_metadata(
                    {
                        "original_column": n_sighs_name,
                        "source_file_type": _DERIVED_SOURCE,
                        "derived_from": result.signal_id,
                        "respbelt": True,
                        "units": "count_per_window",
                        **_RESPIRATORY_DERIVED_METADATA,
                        # Honesty disclosure (parity with BreathIsSigh /
                        # BreathSighRatio metadata): sigh classification
                        # is on RELATIVE excursion, not calibrated tidal
                        # volume.  Reviewers reading this signal in
                        # isolation see the disclaimer in metadata.
                        "sigh_interpretation": (
                            "relative_excursion_not_tidal_volume"
                        ),
                    },
                    edits_store,
                ),
            )

    return _attach_tier1_parent_metadata(signals, result)


def ppg_result_to_signal_series(
    result: PPGDetectionResult,
    edits_store: Tier1EditsStore | None = None,
) -> dict[str, SignalSeries]:
    """Convert PPG detection results to beat-level SignalSeries.

    Produces PPI(ms) and HR_PPG(bpm) signals.  The HR signal is named
    ``HR_PPG`` to avoid collision with ECG-derived ``HR``.
    """
    if edits_store and edits_store.has_edits:
        result = edits_store.apply_to_ppg_result(result)

    signals: dict[str, SignalSeries] = {}

    if len(result.ppi_ms) == 0:
        return signals

    _src_name = result.signal_id.split(":", 1)[1] if ":" in result.signal_id else ""
    _suffix = f"_{_src_name}" if _src_name else ""

    ppi_times = result.pulse_peak_times_sec[1:]
    ppi_values = result.ppi_ms

    # Filter artifact AND ectopic beats (Batch MM, parity with ECG bridge).
    # A PPI is derived from two consecutive peaks; both must be neither
    # artifact nor ectopic.  Standard HRV practice (Task Force 1996;
    # Kubios HRV) drops both 'A' and 'E' beats from time-domain HRV
    # to avoid the variance inflation surfaced by the empirical
    # research at scripts/research_hrv_endtoend.py.
    annot_first = result.beat_annotations[:-1]
    annot_second = result.beat_annotations[1:]
    valid = np.isfinite(ppi_values) & interval_valid_mask(result.beat_annotations)
    if not np.any(valid):
        return signals

    ppi_name = f"PPI{_suffix}(ms)" if _suffix else "PPI(ms)"
    ppi_id = build_signal_id(_DERIVED_SOURCE, ppi_name)
    # Batch OO: tag signal_category so segments.py computes PRV on PPI.
    n_ppi_dropped_ectopic = int(
        np.sum((annot_first == "E") | (annot_second == "E"))
    )
    # See the ECG bridge: the pre-compaction interval index is what keeps the
    # successive-pair rule from bridging across dropped ectopic/artifact PPIs.
    source_interval_index = np.flatnonzero(valid).astype(np.int64)
    signals[ppi_id] = SignalSeries(
        signal_id=ppi_id,
        name=ppi_name,
        source=_DERIVED_SOURCE,
        x_time_sec=ppi_times[valid].copy(),
        y_original=ppi_values[valid].copy(),
        metadata=_edit_metadata(
            {
                "source_interval_index": source_interval_index,
                "original_column": ppi_name,
                "source_file_type": _DERIVED_SOURCE,
                "derived_from": result.signal_id,
                "prv_ibi_min_ms": (
                    result.processing_params.get(
                        "min_peak_distance_sec", PPGProcessingConfig.min_peak_distance_sec,
                    )
                    * 1000.0
                ),
                "prv_ibi_max_ms": (
                    result.processing_params.get(
                        "max_peak_distance_sec", PPGProcessingConfig.max_peak_distance_sec,
                    )
                    * 1000.0
                ),
                "n_ibi_dropped_ectopic": n_ppi_dropped_ectopic,
                "n_restart_after_invalid": int(
                    np.sum(result.beat_annotations == "S")
                ),
                "signal_category": "IBI",
            },
            edits_store,
        ),
    )

    hr_values = result.hr_bpm
    hr_valid = valid & np.isfinite(hr_values)
    if np.any(hr_valid):
        hr_name = f"HR_PPG{_suffix}(bpm)" if _suffix else "HR_PPG(bpm)"
        hr_id = build_signal_id(_DERIVED_SOURCE, hr_name)
        signals[hr_id] = SignalSeries(
            signal_id=hr_id,
            name=hr_name,
            source=_DERIVED_SOURCE,
            x_time_sec=ppi_times[hr_valid].copy(),
            y_original=hr_values[hr_valid].copy(),
            metadata=_edit_metadata(
                {
                    "original_column": hr_name,
                    "source_interval_index": np.flatnonzero(hr_valid),
                    "source_file_type": _DERIVED_SOURCE,
                    "derived_from": result.signal_id,
                    "signal_category": "HEART_RATE",
                },
                edits_store,
            ),
        )

    return _attach_tier1_parent_metadata(signals, result)


def _edit_metadata(
    base: dict[str, Any],
    edits_store: Tier1EditsStore | None,
) -> dict[str, Any]:
    """Merge edit provenance into signal metadata."""
    if edits_store and edits_store.has_edits:
        base["tier1_manual_edits_applied"] = True
        base["tier1_manual_edit_count"] = edits_store.edit_count
    return base


def _align_time_value_pair(
    times: np.ndarray | None,
    values: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return aligned 1D time/value arrays clipped to their shared length."""
    if times is None or values is None:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            False,
        )
    times_arr = np.asarray(times, dtype=np.float64).reshape(-1)
    values_arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = min(len(times_arr), len(values_arr))
    clipped = len(times_arr) != len(values_arr)
    if n == 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            clipped,
        )
    return times_arr[:n], values_arr[:n], clipped
