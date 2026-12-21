"""
Tier 1 orchestrator — run the full raw signal processing pipeline.

Takes a SessionSignals with populated ``raw_signals``, processes them
(quality assessment → peak detection → epoch features → bridge to
SignalSeries), and injects the derived beat-level signals back into
``session.signals`` so the existing Tier 2 pipeline can proceed.

Supported signal categories:
- ECG_RAW → R-peak detection → IBI / HR
- ACCELEROMETRY → epoch RMS / vector magnitude / activity counts
- GYROSCOPY → epoch RMS / magnitude
- RESPIRATORY → breath peak detection → BreathRate / BreathInterval
- PPG → pulse peak detection → PPI / HR_PPG
- All other raw signals → generic epoch RMS

Usage::

    from nova_services.tier1_orchestrator import run_tier1
    from nova_research.tier1_config import Tier1Config

    session = load_session_files(file_paths)
    if session.raw_signals:
        result = run_tier1(session, Tier1Config())
        # session.signals now includes derived:IBI(ms), derived:HR(bpm), etc.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from nova_research.auto_mapping import suggest_category
from nova_research.signal_registry import SignalCategory, get_descriptor_by_column
from nova_research.tier1_config import Tier1Config, Tier1SettingsProvenance
from nova_services.signal_model import SessionSignals
from nova_services.tier1_model import (
    RawSignalSeries,
    SignalQualityReport,
    ECGDetectionResult,
    RespiratoryResult,
    PPGDetectionResult,
    EpochFeatureResult,
)
from nova_services.tier1_pipeline import (
    assess_signal_quality,
    detect_ecg_peaks,
    compute_accel_epoch_features,
    compute_gyro_epoch_features,
    detect_respiratory_peaks,
    detect_ppg_peaks,
    compute_generic_epoch_features,
)
from nova_services.tier1_annotations import coverage_text
from nova_services.tier1_bridge import (
    ecg_result_to_signal_series,
    epoch_result_to_signal_series,
    respiratory_result_to_signal_series,
    ppg_result_to_signal_series,
)
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


def _record_interval_warnings(
    warnings: list[str], channel: str, derived: dict[str, Any],
) -> None:
    if not derived:
        warnings.append(f"{channel} produced no usable intervals. Review the waveform and markers.")
        return
    coverage = next(iter(derived.values())).metadata.get("tier1_coverage", {})
    reason = coverage.get("recording_interval_review")
    if reason:
        warnings.append(f"{channel} · {coverage_text(coverage)}. Review markers before using rates ({reason}).")


def refresh_interval_warnings(result: Any, signals: dict[str, Any]) -> None:
    """Replace only the coverage warnings after rebuilding edited signals."""
    channels = [*getattr(result, "ecg_results", {}), *getattr(result, "ppg_results", {})]
    if not channels or not isinstance(getattr(result, "warnings", None), list):
        return
    coverage_sources = {channel: {} for channel in channels}
    for key, signal in signals.items():
        metadata = getattr(signal, "metadata", {}) or {}
        channel = metadata.get("derived_from")
        if metadata.get("signal_category") == "IBI" and channel in coverage_sources:
            coverage_sources[channel][key] = signal
    # These messages are persisted as plain text alongside detector, quality
    # and cache warnings. Preserve the latter even for the same channel.
    prefixes = tuple(
        channel + suffix for channel in channels
        for suffix in (" · Tier 1 retained ", " produced no usable intervals.")
    )
    result.warnings[:] = [w for w in result.warnings if not w.startswith(prefixes)]
    for channel, derived in coverage_sources.items():
        _record_interval_warnings(result.warnings, channel, derived)


_RAW_CATEGORY_ALIASES: dict[str, SignalCategory] = {
    "ecg": SignalCategory.ECG_RAW,
    "ekg": SignalCategory.ECG_RAW,
    "ecg_raw": SignalCategory.ECG_RAW,
    "resp": SignalCategory.RESPIRATORY,
    "respiratory": SignalCategory.RESPIRATORY,
    "ppg": SignalCategory.PPG,
    "accelerometer": SignalCategory.ACCELEROMETRY,
    "accelerometry": SignalCategory.ACCELEROMETRY,
    "accel": SignalCategory.ACCELEROMETRY,
    "gyro": SignalCategory.GYROSCOPY,
    "gyroscope": SignalCategory.GYROSCOPY,
    "gyroscopy": SignalCategory.GYROSCOPY,
}


def _normalise_category_key(value: Any) -> str:
    return str(getattr(value, "name", value) or "").strip().replace(" ", "_").replace("-", "_")


def _resolve_raw_signal_category(raw: RawSignalSeries) -> SignalCategory | None:
    """Resolve a raw channel to a Tier 1 processing category.

    Uses the dynamic registry first, then persisted metadata, then the
    importer's channel-name heuristics.  The last two fallbacks keep
    older caches and common aliases such as EKG from silently becoming
    generic RMS channels.
    """
    desc = get_descriptor_by_column(raw.name)
    if desc is not None:
        return desc.category

    meta_cat = raw.metadata.get("signal_category", "")
    if isinstance(meta_cat, SignalCategory):
        return meta_cat

    meta_key = _normalise_category_key(meta_cat)
    enum_key = meta_key.upper()
    if enum_key in SignalCategory.__members__:
        return SignalCategory[enum_key]
    alias = _RAW_CATEGORY_ALIASES.get(meta_key.lower())
    if alias is not None:
        return alias
    if meta_key:
        return None

    for candidate in (raw.name, raw.signal_id):
        guessed = suggest_category(str(candidate))
        if guessed in {
            SignalCategory.ECG_RAW,
            SignalCategory.ACCELEROMETRY,
            SignalCategory.GYROSCOPY,
            SignalCategory.RESPIRATORY,
            SignalCategory.PPG,
        }:
            return guessed
    return None


def _resolved_axis_configs(
    config: Tier1Config,
    category: str,
    axes: dict[str, RawSignalSeries],
) -> tuple[Any, dict[str, Any]]:
    """Return the group config plus per-axis resolved configs."""
    if category == "accel":
        base_config = config.accel
        resolver = config.resolve_accel_config
    elif category == "gyro":
        base_config = config.gyro
        resolver = config.resolve_gyro_config
    else:
        raise ValueError(f"Unsupported axis category: {category!r}")

    axis_configs = {
        axis_label: resolver(raw_signal.signal_id)
        for axis_label, raw_signal in axes.items()
    }
    if not axis_configs:
        return base_config, axis_configs

    resolved_values = list(axis_configs.values())
    first_config = resolved_values[0]
    if len(resolved_values) == 1 or all(
        axis_config == first_config for axis_config in resolved_values
    ):
        base_config = first_config
    return base_config, axis_configs


def _resolve_motion_axis(raw: RawSignalSeries, label: str) -> str:
    """Return an explicit x/y/z axis label or raise a blocking error."""
    metadata = raw.metadata if isinstance(raw.metadata, dict) else {}
    if "axis" in metadata:
        raw_axis = metadata.get("axis")
        axis = str(raw_axis).strip().lower() if raw_axis is not None else ""
        if axis not in {"x", "y", "z"}:
            raise ValueError(
                f"{label} channel '{raw.signal_id}' has invalid axis metadata "
                f"{raw_axis!r}. Expected one of 'x', 'y', or 'z'. Fix the "
                "channel axis mapping before running Tier 1."
            )
        return axis
    return _infer_axis(raw.name)


def _warn_mixed_epoch_overrides(
    label: str,
    base_config: Any,
    axis_configs: dict[str, Any],
    warnings: list[str],
) -> None:
    """Warn when per-axis epoch grids cannot be mixed in one group result."""
    mismatched_axes = [
        axis_label
        for axis_label, axis_config in axis_configs.items()
        if (
            getattr(axis_config, "epoch_duration_sec", None)
            != getattr(base_config, "epoch_duration_sec", None)
            or getattr(axis_config, "epoch_overlap_sec", None)
            != getattr(base_config, "epoch_overlap_sec", None)
        )
    ]
    if not mismatched_axes:
        return
    warnings.append(
        f"{label} per-signal epoch-window override(s) for axis/axes "
        f"{sorted(mismatched_axes)} cannot be mixed inside one shared "
        f"multi-axis epoch feature result; the category epoch grid was used "
        f"for shared {label.lower()} epoch timing."
    )


def _ecg_quality_rank(value: str) -> int:
    return {"bad": 0, "marginal": 1, "good": 2}.get(str(value).lower(), -1)


def _ecg_lead_sort_key(item: tuple[str, ECGDetectionResult]) -> tuple[object, ...]:
    signal_id, ecg_result = item
    quality = ecg_result.quality_report
    n_beats = max(ecg_result.n_beats, 0)
    n_artifact = max(ecg_result.n_artifact, 0)
    n_ectopic = max(ecg_result.n_ectopic, 0)
    usable_beats = max(0, n_beats - n_artifact - n_ectopic)
    artifact_fraction = (n_artifact + n_ectopic) / max(n_beats, 1)
    snr = float(quality.snr_db)
    if not math.isfinite(snr):
        snr = -math.inf
    baseline = float(quality.baseline_wander_amplitude)
    if not math.isfinite(baseline):
        baseline = math.inf
    return (
        -_ecg_quality_rank(quality.overall_quality),
        bool(quality.lead_off_detected),
        -usable_beats,
        artifact_fraction,
        -snr,
        baseline,
        signal_id,
    )


def _annotate_primary_ecg_lead(
    ecg_results: dict[str, ECGDetectionResult],
    warnings: list[str],
) -> None:
    if len(ecg_results) < 2:
        for signal_id, ecg_result in ecg_results.items():
            ecg_result.processing_params["is_primary_ecg_lead"] = True
            ecg_result.processing_params["primary_ecg_signal_id"] = signal_id
        return

    ranked = sorted(ecg_results.items(), key=_ecg_lead_sort_key)
    primary_signal_id = ranked[0][0]
    for rank, (signal_id, ecg_result) in enumerate(ranked, start=1):
        ecg_result.processing_params["is_primary_ecg_lead"] = (
            signal_id == primary_signal_id
        )
        ecg_result.processing_params["primary_ecg_signal_id"] = primary_signal_id
        ecg_result.processing_params["ecg_lead_selection_rank"] = rank
        ecg_result.processing_params["ecg_lead_selection_basis"] = (
            "quality, lead-off status, usable beat count, artifact fraction, "
            "SNR, baseline wander, then signal_id"
        )

    msg = (
        f"Multiple ECG leads were processed; '{primary_signal_id}' was selected "
        "as the primary ECG lead for review/export provenance. All ECG leads "
        "remain available with channel-specific derived IBI/HR signals."
    )
    warnings.append(msg)
    diag.event("tier1.ecg.primary_lead_selected", {
        "primary_signal_id": primary_signal_id,
        "ranked_signal_ids": [signal_id for signal_id, _ in ranked],
    })


@dataclass
class Tier1Result:
    """Aggregated results from Tier 1 processing.

    Attributes
    ----------
    quality_reports : dict[str, SignalQualityReport]
        Per-channel quality assessment, keyed by signal_id.
    ecg_results : dict[str, ECGDetectionResult]
        Per-ECG-channel detection results.
    resp_results : dict[str, RespiratoryResult]
        Per-respiratory-channel detection results.
    ppg_results : dict[str, PPGDetectionResult]
        Per-PPG-channel detection results.
    accel_result : EpochFeatureResult | None
        Accelerometry epoch features (if accel channels present).
    gyro_result : EpochFeatureResult | None
        Gyroscopy epoch features (if gyro channels present).
    generic_results : dict[str, EpochFeatureResult]
        Epoch features for unrecognised raw signals.
    n_derived_signals : int
        Number of derived SignalSeries injected into the session.
    warnings : list[str]
        All warnings from all processing stages.
    """

    quality_reports: dict[str, SignalQualityReport] = field(default_factory=dict)
    ecg_results: dict[str, ECGDetectionResult] = field(default_factory=dict)
    resp_results: dict[str, RespiratoryResult] = field(default_factory=dict)
    ppg_results: dict[str, PPGDetectionResult] = field(default_factory=dict)
    accel_result: EpochFeatureResult | None = None
    gyro_result: EpochFeatureResult | None = None
    generic_results: dict[str, EpochFeatureResult] = field(default_factory=dict)
    n_derived_signals: int = 0
    warnings: list[str] = field(default_factory=list)
    config_used: Tier1Config | None = None
    """Snapshot of the Tier1Config that was used for this run.
    Stored for provenance — enables downstream code to build
    :class:`Tier1SettingsProvenance` by comparing against the study default."""
    config_hash: str = ""
    """SHA-256 hash of ``config_used`` for quick equality checks."""


def _make_per_signal_view(
    config: Tier1Config,
    *,
    ecg: Any = None,
    resp: Any = None,
    ppg: Any = None,
) -> Tier1Config:
    """Build a shallow Tier1Config view with overridden sub-configs.

    Used to pass per-signal sub-configs through ``framework_id_for``
    without mutating the parent Tier1Config.  Cheap dataclasses.replace
    keeps the rest of the config intact.
    """
    import dataclasses as _dc
    overrides: dict[str, Any] = {}
    if ecg is not None:
        overrides["ecg"] = ecg
    if resp is not None:
        overrides["resp"] = resp
    if ppg is not None:
        overrides["ppg"] = ppg
    return _dc.replace(config, **overrides) if overrides else config


def run_tier1(
    session: SessionSignals,
    config: Tier1Config,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
    only_channels: set[str] | None = None,
    edits: dict[str, Any] | None = None,
) -> Tier1Result:
    """Run the full Tier 1 pipeline on a session's raw signals.

    Processes all raw channels in ``session.raw_signals``, injects
    derived beat-level and epoch-level signals into ``session.signals``.

    Parameters
    ----------
    session : SessionSignals
        Session with populated ``raw_signals``.
    config : Tier1Config
        Processing configuration.
    progress_callback : callable, optional
        Called with ``(stage_description, fraction_complete)`` for
        progress reporting (e.g. from a QThread worker).
    only_channels : set of str, optional
        When set, only process channels whose signal IDs are in this
        set.  ``None`` means process all channels (default behaviour).
        Multi-axis groups (accel/gyro) are included if *any* axis
        signal_id is in the set.
    edits : dict[str, Tier1EditsStore], optional
        Per-channel manual peak edits to apply after algorithmic
        detection.  Keys are raw signal IDs.  Edits are passed to
        the bridge functions which apply them before conversion to
        SignalSeries.

    Returns
    -------
    Tier1Result
    """
    from nova_research.tier1_config import (
        framework_id_for,
        is_experimental,
        tier1_framework_summary,
    )
    _framework_summary = tier1_framework_summary(config)
    _experimental = is_experimental(config)

    diag.event("tier1.config", {
        "n_raw_signals": len(session.raw_signals) if session.raw_signals else 0,
        "session_key": session.session_key,
        "only_channels": sorted(only_channels) if only_channels else None,
        "config_hash": config.compute_hash(),
        "analysis_mode": config.analysis_mode,
        "frameworks": _framework_summary,
        "experimental": _experimental,
        "per_signal_override_ids": sorted(config.per_signal_overrides.keys()),
        "ecg_default": {
            "peak_method": config.ecg.peak_method,
            "bandpass_hz": [config.ecg.bandpass_low_hz, config.ecg.bandpass_high_hz],
            "powerline_notch": bool(config.ecg.powerline_notch),
            "powerline_freq_hz": config.ecg.powerline_freq_hz,
        },
        "resp_default": {
            "cleaning_method": config.resp.cleaning_method,
            "respbelt_enabled": bool(config.resp.respbelt_enabled),
            "belt_kind": config.resp.belt_kind,
        },
        "ppg_default": {
            "cleaning_method": config.ppg.cleaning_method,
        },
        "chunked": {
            "max_memory_mb": config.chunked.max_memory_mb,
            "max_ecg_load_mb": config.chunked.max_ecg_load_mb,
        },
    })

    # Thread the ECG memory cap into the SignalQualityConfig instance so
    # detect_ecg_peaks (which currently does not receive a chunked-config)
    # can read it without a wider signature change.
    try:
        setattr(
            config.signal_quality, "_ecg_load_cap_mb",
            float(config.chunked.max_ecg_load_mb),
        )
    except (AttributeError, TypeError) as exc:
        logger.warning(
            "Configured ECG memory cap (%r MB) could not be threaded into "
            "the signal-quality config; chunked ECG loading will use the "
            "built-in default cap instead",
            config.chunked.max_ecg_load_mb,
        )
        diag.event(
            "decision.fallback_used",
            {
                "site": "tier1_orchestrator.ecg_load_cap",
                "behavior": "default_cap_used",
                "configured_cap_mb": str(config.chunked.max_ecg_load_mb),
                "error": str(exc),
            },
            level="warn",
        )

    if _experimental:
        _exp_frameworks = {
            k: v for k, v in _framework_summary.items() if "experimental" in v
        }
        logger.warning(
            "Tier 1 running with experimental settings for session %s — "
            "analysis_mode=%r, experimental_frameworks=%s",
            session.session_key,
            config.analysis_mode,
            _exp_frameworks if _exp_frameworks else "(analysis_mode flag only)",
        )

    if not session.raw_signals:
        logger.info("No raw signals in session %s; Tier 1 skipped.", session.session_key)
        diag.event("tier1.complete", {
            "session_key": session.session_key,
            "n_derived_signals": 0, "n_warnings": 0,
            "early_return": "no_raw_signals",
        })
        return Tier1Result()

    stale_override_ids = sorted(
        set(config.per_signal_overrides.keys()) - set(session.raw_signals.keys())
    )
    if stale_override_ids:
        raise ValueError(
            "Tier 1 per-signal override(s) refer to raw signal ID(s) that are "
            f"not present in this session: {stale_override_ids}. This usually "
            "means a channel was renamed or re-imported. Rebind or remove the "
            "override(s) before running Tier 1 so defaults are not applied "
            "silently."
        )

    if only_channels is not None and not only_channels:
        logger.warning(
            "only_channels is an empty set — no channels will be processed "
            "for session %s. This is likely a caller bug.",
            session.session_key,
        )
        diag.event("tier1.complete", {
            "session_key": session.session_key,
            "n_derived_signals": 0, "n_warnings": 0,
            "early_return": "empty_only_channels",
        })
        return Tier1Result(config_used=config, config_hash=config.compute_hash())

    # Normalise only_channels and warn on missing channels so a typo
    # in the caller's filter does not silently skip every signal.
    if only_channels is not None:
        available_ids = set(session.raw_signals.keys())
        missing = set(only_channels) - available_ids
        if missing:
            msg = (
                f"only_channels included {len(missing)} ID(s) not in "
                f"session.raw_signals: {sorted(missing)[:8]}.  "
                f"Available: {sorted(available_ids)[:8]}.  "
                "Check for typos / case mismatch."
            )
            logger.warning(msg)
            diag.event("tier1.only_channels_missing", {
                "session_key": session.session_key,
                "n_missing": len(missing),
                "missing_ids": sorted(missing),
                "n_available": len(available_ids),
            }, level="warn")
        if not (only_channels & available_ids):
            # No requested channel actually exists — early-return so the
            # caller can see the issue instead of an empty Tier1Result.
            diag.event("tier1.complete", {
                "session_key": session.session_key,
                "n_derived_signals": 0, "n_warnings": 1,
                "early_return": "only_channels_no_match",
            }, level="warn")
            return Tier1Result(
                config_used=config,
                config_hash=config.compute_hash(),
                warnings=[msg] if missing else [],
            )

    result = Tier1Result(
        config_used=config,
        config_hash=config.compute_hash(),
    )

    def _progress(msg: str, frac: float) -> None:
        if progress_callback is not None:
            progress_callback(msg, frac)

    # ── Group raw channels by category ────────────────────────────
    ecg_channels: dict[str, RawSignalSeries] = {}
    accel_axes: dict[str, RawSignalSeries] = {}
    gyro_axes: dict[str, RawSignalSeries] = {}
    resp_channels: dict[str, RawSignalSeries] = {}
    ppg_channels: dict[str, RawSignalSeries] = {}
    generic_channels: dict[str, RawSignalSeries] = {}

    selected_channels: set[str] | None = None
    if only_channels is not None:
        selected_channels = set(only_channels) & set(session.raw_signals.keys())
        selected_axis_categories: set[SignalCategory] = set()
        for sig_id in selected_channels:
            category = _resolve_raw_signal_category(session.raw_signals[sig_id])
            if category in {
                SignalCategory.ACCELEROMETRY,
                SignalCategory.GYROSCOPY,
            }:
                selected_axis_categories.add(category)
        if selected_axis_categories:
            for sig_id, raw in session.raw_signals.items():
                category = _resolve_raw_signal_category(raw)
                if category in selected_axis_categories:
                    selected_channels.add(sig_id)

    for sig_id, raw in session.raw_signals.items():
        if selected_channels is not None and sig_id not in selected_channels:
            continue

        category = _resolve_raw_signal_category(raw)
        meta_cat = raw.metadata.get("signal_category", "")
        if category is None and meta_cat:
            msg = (
                f"Signal '{sig_id}' has unrecognised signal_category "
                f"'{meta_cat}' in its metadata.  It will be processed "
                f"as a generic raw signal (RMS only).  "
                f"Valid categories: {sorted(SignalCategory.__members__)}."
            )
            logger.warning(msg)
            result.warnings.append(msg)

        if category == SignalCategory.ECG_RAW:
            ecg_channels[sig_id] = raw
        elif category == SignalCategory.ACCELEROMETRY:
            axis = _resolve_motion_axis(raw, "Accelerometry")
            if axis in accel_axes:
                raise ValueError(
                    f"Accelerometry axis '{axis}' already assigned to "
                    f"{accel_axes[axis].signal_id}; duplicate channel "
                    f"{raw.signal_id}. Set 'axis' in signal metadata to "
                    f"disambiguate."
                )
            else:
                accel_axes[axis] = raw
        elif category == SignalCategory.GYROSCOPY:
            axis = _resolve_motion_axis(raw, "Gyroscopy")
            if axis in gyro_axes:
                raise ValueError(
                    f"Gyroscopy axis '{axis}' already assigned to "
                    f"{gyro_axes[axis].signal_id}; duplicate channel "
                    f"{raw.signal_id}. Set 'axis' in signal metadata to "
                    f"disambiguate."
                )
            else:
                gyro_axes[axis] = raw
        elif category == SignalCategory.RESPIRATORY:
            resp_channels[sig_id] = raw
        elif category == SignalCategory.PPG:
            ppg_channels[sig_id] = raw
        else:
            # Catch-all: unknown category or no descriptor — still in
            # raw_signals so the routing layer decided it was raw.
            generic_channels[sig_id] = raw

    # Validate multi-axis groups
    if accel_axes:
        _validate_axes(accel_axes, "Accelerometry", result.warnings)
    if gyro_axes:
        _validate_axes(gyro_axes, "Gyroscopy", result.warnings)

    total_steps = (
        len(ecg_channels)
        + (1 if accel_axes else 0)
        + (1 if gyro_axes else 0)
        + len(resp_channels)
        + len(ppg_channels)
        + len(generic_channels)
    )
    if total_steps == 0:
        logger.info("No processable raw channels found in session %s.", session.session_key)
        diag.event("tier1.complete", {
            "session_key": session.session_key,
            "n_derived_signals": 0, "n_warnings": len(result.warnings),
            "early_return": "no_processable_channels",
        })
        return result

    step = 0
    derived_count = 0
    all_derived: dict = {}  # accumulated; injected into session.signals at the end


    for sig_id, ecg_raw in ecg_channels.items():
        step += 1
        _progress(f"ECG quality: {ecg_raw.name}", step / total_steps * 0.5)

        # Quality assessment
        qr = assess_signal_quality(ecg_raw, config.signal_quality, signal_type="ecg")
        result.quality_reports[sig_id] = qr
        result.warnings.extend(f"{sig_id} · {w}" for w in qr.warnings)

        if not qr.is_acceptable():
            msg = (
                f"ECG channel '{sig_id}' quality is '{qr.overall_quality}' - "
                "peak detection will still run, but markers should be reviewed. "
                f"Warnings: {'; '.join(qr.warnings)}"
            )
            logger.warning(msg)
            result.warnings.append(msg)

        _progress(f"ECG peaks: {ecg_raw.name}", step / total_steps * 0.8)

        # Peak detection (per-signal config resolution)
        ecg_cfg = config.resolve_ecg_config(sig_id)
        _ecg_fw = framework_id_for("ecg", _make_per_signal_view(config, ecg=ecg_cfg))
        diag.event("tier1.framework", {
            "category": "ecg",
            "signal_id": sig_id,
            "framework_id": _ecg_fw,
            "analysis_mode": "experimental" if "experimental" in _ecg_fw else "recommended",
            "peak_method": ecg_cfg.peak_method,
        })
        diag.event("tier1.ecg_channel_started", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "peak_method": ecg_cfg.peak_method,
            "edge_guard_frequency_hz": ecg_cfg.bandpass_low_hz,
            "powerline_notch": ecg_cfg.peak_method == "neurokit" and bool(ecg_cfg.powerline_notch),
        })
        try:
            ecg_result = detect_ecg_peaks(
                ecg_raw, ecg_cfg, config.signal_quality,
                quality_report=qr,
            )
        except (ValueError, RuntimeError, ImportError, MemoryError) as exc:
            msg = f"ECG peak detection failed for '{sig_id}': {exc}"
            logger.error(msg)
            result.warnings.append(msg)
            diag.event("tier1.ecg.channel_failed", {
                "signal_id": sig_id,
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="error")
            continue

        result.ecg_results[sig_id] = ecg_result
        logger.info(
            "ECG '%s': %d beats detected (%d ectopic, %d artifact)",
            sig_id, ecg_result.n_beats,
            ecg_result.n_ectopic, ecg_result.n_artifact,
        )
        diag.event("tier1.ecg_channel_completed", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "n_beats": ecg_result.n_beats,
            "n_ectopic": ecg_result.n_ectopic,
            "n_artifact": ecg_result.n_artifact,
        })

    _annotate_primary_ecg_lead(result.ecg_results, result.warnings)
    for sig_id, ecg_result in result.ecg_results.items():
        # Bridge: convert to SignalSeries (accumulated, injected after loop)
        ecg_edits = edits.get(sig_id) if edits else None
        derived = ecg_result_to_signal_series(ecg_result, edits_store=ecg_edits)
        _record_interval_warnings(result.warnings, sig_id, derived)
        additions = ecg_result.processing_params.get("raw_qrs_supplemented_samples")
        added = (len(additions) if additions is not None
                 else ecg_result.processing_params.get("n_raw_qrs_supplemented", 0))
        moved = ecg_result.processing_params.get("n_competing_candidates_relocated", 0)
        removed = ecg_result.processing_params.get("n_weak_candidates_removed", 0)
        if added or moved or removed:
            result.warnings.append(
                f"{sig_id} · Automatic ECG marker review retained {added} additions from gaps, "
                f"moved {moved} markers and removed {removed} weak candidates. Check the original trace."
            )
        all_derived.update(derived)
        derived_count += len(derived)

    # ── Accelerometry processing ──────────────────────────────────
    if accel_axes:
        step += 1
        _progress("Accelerometry epochs", step / total_steps)

        # Quality on each axis
        for axis_label, ax_raw in accel_axes.items():
            qr = assess_signal_quality(ax_raw, config.signal_quality, signal_type="accel")
            result.quality_reports[ax_raw.signal_id] = qr
            result.warnings.extend(f"{ax_raw.signal_id} · {w}" for w in qr.warnings)

        try:
            accel_config, accel_axis_configs = _resolved_axis_configs(
                config, "accel", accel_axes,
            )
            _warn_mixed_epoch_overrides(
                "Accelerometry",
                accel_config,
                accel_axis_configs,
                result.warnings,
            )
            accel_axis_overrides = {
                axis_label: axis_config
                for axis_label, axis_config in accel_axis_configs.items()
                if axis_config != accel_config
            }
            accel_result = compute_accel_epoch_features(
                accel_axes,
                accel_config,
                config_by_axis=accel_axis_overrides or None,
            )
            result.accel_result = accel_result

            derived = epoch_result_to_signal_series(accel_result)
            all_derived.update(derived)
            derived_count += len(derived)

            logger.info(
                "Accelerometry: %d epochs (%.1fs each), %d features",
                accel_result.n_epochs,
                accel_result.epoch_duration_sec,
                len(derived),
            )
        except (ValueError, RuntimeError) as exc:
            msg = f"Accelerometry processing failed: {exc}"
            logger.error(msg)
            result.warnings.append(msg)

    # ── Gyroscopy processing ──────────────────────────────────────
    if gyro_axes:
        step += 1
        _progress("Gyroscopy epochs", step / total_steps)

        for axis_label, ax_raw in gyro_axes.items():
            qr = assess_signal_quality(ax_raw, config.signal_quality, signal_type="gyro")
            result.quality_reports[ax_raw.signal_id] = qr
            result.warnings.extend(f"{ax_raw.signal_id} · {w}" for w in qr.warnings)

        try:
            gyro_config, gyro_axis_configs = _resolved_axis_configs(
                config, "gyro", gyro_axes,
            )
            _warn_mixed_epoch_overrides(
                "Gyroscopy",
                gyro_config,
                gyro_axis_configs,
                result.warnings,
            )
            gyro_axis_overrides = {
                axis_label: axis_config
                for axis_label, axis_config in gyro_axis_configs.items()
                if axis_config != gyro_config
            }
            gyro_result = compute_gyro_epoch_features(
                gyro_axes,
                gyro_config,
                config_by_axis=gyro_axis_overrides or None,
            )
            result.gyro_result = gyro_result
            for warning_msg in gyro_result.processing_params.get("warnings", []) or []:
                result.warnings.append(str(warning_msg))

            derived = epoch_result_to_signal_series(gyro_result)
            all_derived.update(derived)
            derived_count += len(derived)

            logger.info(
                "Gyroscopy: %d epochs (%.1fs each), %d features",
                gyro_result.n_epochs,
                gyro_result.epoch_duration_sec,
                len(derived),
            )
        except (ValueError, RuntimeError) as exc:
            msg = f"Gyroscopy processing failed: {exc}"
            logger.error(msg)
            result.warnings.append(msg)

    # ── Respiratory processing ────────────────────────────────────
    for sig_id, resp_raw in resp_channels.items():
        step_start = step / total_steps
        step += 1
        step_end = step / total_steps
        step_span = step_end - step_start

        # Bind loop-local values into the closure explicitly so a
        # delayed callback from a previous iteration (e.g. queued in a
        # Qt event loop or a future threaded executor) cannot
        # reference the wrong channel via the loop variable.
        def _resp_progress(
            message: str, fraction: float,
            *, _label=resp_raw.name,
            _step_start=step_start, _step_span=step_span,
        ) -> None:
            clamped = max(0.0, min(1.0, fraction))
            _progress(
                f"Respiratory: {_label} - {message}",
                _step_start + _step_span * clamped,
            )

        _resp_progress("assessing signal quality", 0.03)
        qr = assess_signal_quality(resp_raw, config.signal_quality, signal_type="resp")
        result.quality_reports[sig_id] = qr
        result.warnings.extend(f"{sig_id} · {w}" for w in qr.warnings)

        resp_cfg = config.resolve_resp_config(sig_id)
        _resp_fw = framework_id_for("resp", _make_per_signal_view(config, resp=resp_cfg))
        diag.event("tier1.framework", {
            "category": "resp",
            "signal_id": sig_id,
            "framework_id": _resp_fw,
            "analysis_mode": "experimental" if "experimental" in _resp_fw else "recommended",
            "cleaning_method": resp_cfg.cleaning_method,
            "respbelt_enabled": bool(resp_cfg.respbelt_enabled),
        })
        diag.event("tier1.resp_channel_started", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "cleaning_method": resp_cfg.cleaning_method,
            "respbelt_enabled": bool(resp_cfg.respbelt_enabled),
            "belt_kind": resp_cfg.belt_kind,
            "analysis_mode": resp_cfg.analysis_mode,
            "bandpass_hz": [
                resp_cfg.bandpass_low_hz,
                resp_cfg.bandpass_high_hz,
            ],
            "min_breath_interval_sec": resp_cfg.min_breath_interval_sec,
            "max_breath_interval_sec": resp_cfg.max_breath_interval_sec,
            "peak_prominence_fraction": resp_cfg.peak_prominence_fraction,
        })
        try:
            resp_result = detect_respiratory_peaks(
                resp_raw, resp_cfg, config.signal_quality,
                quality_report=qr,
                progress_callback=_resp_progress,
            )
        except (ValueError, RuntimeError, ImportError, MemoryError) as exc:
            # Parity with ECG loop (lines ~493-510): catch ImportError
            # (missing neurokit2/respbelt wheel) and MemoryError (long
            # recordings) so one bad channel doesn't kill the whole run.
            msg = f"Respiratory processing failed for '{sig_id}': {exc}"
            logger.error(msg)
            result.warnings.append(msg)
            diag.event("tier1.resp.channel_failed", {
                "session_key": session.session_key,
                "signal_id": sig_id,
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="error")
            _resp_progress("failed", 1.0)
            continue

        # Surface any filter or enrichment failures as explicit user-visible
        # warnings — no silent fallbacks.
        filter_warning = resp_result.processing_params.get("filter_warning")
        if filter_warning:
            logger.warning(filter_warning)
            result.warnings.append(filter_warning)

        enrichment_error = resp_result.processing_params.get("respbelt_enrichment_error")
        if enrichment_error:
            msg = (
                f"respbelt advanced analysis failed for '{sig_id}': "
                f"{enrichment_error}.  "
                f"Basic detection (BreathRate, BreathInterval) was preserved "
                f"but advanced outputs (fused RR, SQI, relative depth, RVT) "
                f"are not available for this signal."
            )
            logger.error(msg)
            result.warnings.append(msg)

        for rb_warning in resp_result.processing_params.get("respbelt_warnings", []) or []:
            msg = f"respbelt advanced analysis warning for '{sig_id}': {rb_warning}"
            logger.warning(msg)
            result.warnings.append(msg)

        result.resp_results[sig_id] = resp_result
        logger.info(
            "Respiratory '%s': %d breaths detected",
            sig_id, resp_result.n_breaths,
        )
        # Detection completed without raising but produced no breaths —
        # this is a scientific failure dressed as success. Surface it as
        # a session-level warning so the Signals table can flag the run
        # rather than reporting "no warnings" for an unusable channel.
        if int(resp_result.n_breaths) == 0:
            import math
            quality_status = str(getattr(qr, "overall_quality", "") or "")
            snr_db_val = getattr(qr, "snr_db", None)
            try:
                snr_db_finite = (
                    float(snr_db_val)
                    if snr_db_val is not None
                    else None
                )
                if snr_db_finite is not None and not math.isfinite(snr_db_finite):
                    snr_db_finite = None
            except (TypeError, ValueError):
                snr_db_finite = None
            snr_db_str = (
                f"{snr_db_finite:.1f} dB"
                if snr_db_finite is not None
                else "n/a"
            )
            no_breath_msg = (
                f"Respiratory channel '{sig_id}' completed detection but "
                f"found 0 breaths (quality='{quality_status}', "
                f"SNR={snr_db_str}). The channel is unusable for "
                f"breath-level analysis. Review the waveform polarity, "
                f"belt placement, and bandpass / prominence settings."
            )
            logger.warning(no_breath_msg)
            result.warnings.append(no_breath_msg)
            diag.event("tier1.resp.no_breaths_detected", {
                "session_key": session.session_key,
                "signal_id": sig_id,
                "n_breaths": 0,
                "quality_status": quality_status,
                "snr_db": snr_db_finite,
                "respbelt_enabled": bool(resp_cfg.respbelt_enabled),
                "belt_kind": resp_cfg.belt_kind,
                "fix_hint": (
                    "Check waveform polarity, belt placement, and the "
                    "bandpass / prominence settings for this channel."
                ),
            }, level="warn")
        diag.event("tier1.resp_channel_completed", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "n_breaths": int(resp_result.n_breaths),
            "detection_source": resp_result.processing_params.get(
                "detection_source",
                "fallback_basic",
            ),
            "respbelt_enabled": bool(resp_cfg.respbelt_enabled),
            "n_warnings": len(
                resp_result.processing_params.get("respbelt_warnings", []) or []
            ),
        })

        _resp_progress("bridging respiratory outputs", 0.99)
        resp_edits = edits.get(sig_id) if edits else None
        derived = respiratory_result_to_signal_series(resp_result, edits_store=resp_edits)
        all_derived.update(derived)
        derived_count += len(derived)
        _resp_progress("complete", 1.0)

    # ── PPG processing ────────────────────────────────────────────
    for sig_id, ppg_raw in ppg_channels.items():
        step += 1
        _progress(f"PPG: {ppg_raw.name}", step / total_steps)

        qr = assess_signal_quality(ppg_raw, config.signal_quality, signal_type="ppg")
        result.quality_reports[sig_id] = qr
        result.warnings.extend(f"{sig_id} · {w}" for w in qr.warnings)

        if not qr.is_acceptable():
            msg = f"PPG peak detection skipped for '{sig_id}' due to {qr.overall_quality} waveform quality."
            result.warnings.append(msg)
            logger.warning(msg)
            diag.event("tier1.ppg_channel_skipped", {
                "session_key": session.session_key,
                "signal_id": sig_id,
                "reason": "quality_unacceptable",
                "overall_quality": qr.overall_quality,
            }, level="warn")
            continue

        ppg_cfg = config.resolve_ppg_config(sig_id)
        _ppg_fw = framework_id_for("ppg", _make_per_signal_view(config, ppg=ppg_cfg))
        diag.event("tier1.framework", {
            "category": "ppg",
            "signal_id": sig_id,
            "framework_id": _ppg_fw,
            "analysis_mode": "experimental" if "experimental" in _ppg_fw else "recommended",
            "cleaning_method": ppg_cfg.cleaning_method,
        })
        diag.event("tier1.ppg_channel_started", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "cleaning_method": ppg_cfg.cleaning_method,
        })
        try:
            ppg_result = detect_ppg_peaks(
                ppg_raw, ppg_cfg, config.signal_quality,
                quality_report=qr,
            )
        except (ValueError, RuntimeError, ImportError, MemoryError) as exc:
            msg = f"PPG processing failed for '{sig_id}': {exc}"
            logger.error(msg)
            result.warnings.append(msg)
            diag.event("tier1.ppg.channel_failed", {
                "session_key": session.session_key,
                "signal_id": sig_id,
                "exc_type": type(exc).__name__,
                "error": str(exc),
            }, level="error")
            continue

        result.ppg_results[sig_id] = ppg_result
        logger.info(
            "PPG '%s': %d pulses detected",
            sig_id, ppg_result.n_pulses,
        )

        # A skipped bandpass changes the declared processing path, so it has
        # to reach the user, not just the log — no silent fallbacks.
        filter_warning = ppg_result.processing_params.get("filter_warning")
        if filter_warning:
            logger.warning(filter_warning)
            result.warnings.append(filter_warning)

        diag.event("tier1.ppg_channel_completed", {
            "session_key": session.session_key,
            "signal_id": sig_id,
            "n_pulses": int(ppg_result.n_pulses),
            "cleaning_method": ppg_cfg.cleaning_method,
        })

        ppg_edits = edits.get(sig_id) if edits else None
        derived = ppg_result_to_signal_series(ppg_result, edits_store=ppg_edits)
        _record_interval_warnings(result.warnings, sig_id, derived)
        all_derived.update(derived)
        derived_count += len(derived)

    # ── Generic raw signal processing ─────────────────────────────
    for sig_id, gen_raw in generic_channels.items():
        step += 1
        _progress(f"Generic raw: {gen_raw.name}", step / total_steps)

        qr = assess_signal_quality(gen_raw, config.signal_quality, signal_type="generic")
        result.quality_reports[sig_id] = qr
        result.warnings.extend(f"{sig_id} · {w}" for w in qr.warnings)

        try:
            gen_result = compute_generic_epoch_features(
                gen_raw, config.generic_raw,
                source_label=f"raw_{gen_raw.source}_{gen_raw.name.lower().replace(' ', '_')}",
            )
            result.generic_results[sig_id] = gen_result

            derived = epoch_result_to_signal_series(gen_result)
            all_derived.update(derived)
            derived_count += len(derived)

            logger.info(
                "Generic raw '%s': %d epochs (%.1fs each)",
                sig_id, gen_result.n_epochs, gen_result.epoch_duration_sec,
            )
        except (ValueError, RuntimeError) as exc:
            msg = f"Generic raw processing failed for '{sig_id}': {exc}"
            logger.error(msg)
            result.warnings.append(msg)

    # Inject all derived signals into the session in one batch
    # (avoids partial updates visible to concurrent UI reads).
    if all_derived:
        new_signals = dict(session.signals)
        new_signals.update(all_derived)
        session.signals = new_signals

    result.n_derived_signals = derived_count
    _progress("Tier 1 complete", 1.0)

    logger.info(
        "Tier 1 complete for session %s: %d derived signals injected, %d warnings",
        session.session_key, derived_count, len(result.warnings),
    )

    diag.event("tier1.complete", {
        "session_key": session.session_key,
        "n_derived_signals": derived_count,
        "n_warnings": len(result.warnings),
        "signals_processed": list(all_derived.keys())[:30] if all_derived else [],
    })

    return result


def _infer_axis(name: str) -> str:
    """Guess axis label from a column name (e.g. 'AccelX' → 'x').

    Strategies (checked in order):
    1. Separator + axis letter:  ``Accel_X``, ``gyro-y``, ``acc z``
    2. Known prefix immediately followed by axis letter: ``AccelX``, ``gyroz``
    3. Standalone axis label: ``x``, ``y``, ``z``
    4. Trailing digit mapped to axis:  ``Accel0`` → x, ``Accel1`` → y, ``Accel2`` → z

    Raises ValueError when no strategy matches. Axis identity controls
    vector-magnitude grouping, so falling back to the column name would make
    the run appear successful while using a different axis schema.
    """
    low = name.lower().strip()

    # Strategy 1: separator + axis letter at end  (Accel_X, acc-y, gyro z)
    m = re.search(r'[_\-\s]([xyz])$', low)
    if m:
        return m.group(1)

    # Strategy 2: known prefix immediately followed by axis letter
    for prefix in ('accel', 'acc', 'gyro', 'gyr', 'mag'):
        if low.startswith(prefix) and len(low) > len(prefix) and low[-1] in 'xyz':
            return low[-1]

    # Strategy 3: standalone axis label
    if low in ('x', 'y', 'z'):
        return low

    # Strategy 4: trailing digit (0→x, 1→y, 2→z)
    m = re.search(r'(\d)$', low)
    if m:
        idx = int(m.group(1))
        if idx < 3:
            return 'xyz'[idx]

    raise ValueError(
        f"Cannot infer x/y/z axis from column name {name!r}. Set explicit "
        "'axis' metadata ('x', 'y', or 'z') for this motion channel before "
        "running Tier 1."
    )


def _validate_axes(
    axes: dict[str, RawSignalSeries],
    label: str,
    warnings: list[str],
) -> None:
    """Validate that a multi-axis group has consistent, complete axes."""
    known = {'x', 'y', 'z'}
    present = set(axes.keys())

    missing = known - present
    if missing and present.issubset(known):
        msg = (
            f"{label}: missing axis(es) {sorted(missing)}. "
            f"Processing will proceed with available axes."
        )
        logger.warning(msg)
        warnings.append(msg)

    unexpected = present - known
    if unexpected:
        raise ValueError(
            f"{label}: unexpected axis label(s) {sorted(unexpected)}. "
            f"Expected x, y, z. Set 'axis' in signal metadata to fix."
        )

    # Cross-device check: all axes should come from the same source.
    # Mixing axes from different sensors produces meaningless vector
    # magnitudes (different calibration, orientation, timing).
    sources = {sig.source for sig in axes.values()}
    if len(sources) > 1:
        msg = (
            f"{label}: axes come from multiple sources {sorted(sources)}. "
            f"Vector magnitude across mixed devices is not meaningful."
        )
        logger.warning(msg)
        warnings.append(msg)
