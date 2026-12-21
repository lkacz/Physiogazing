"""
Main processing pipeline for respiratory belt analysis.

This is the central orchestration module that ties all respbelt
sub-modules together into a coherent pipeline:

    Input validation -> Preprocessing -> Detection -> Breath records
    -> Windowed analysis -> (Dual RIP) -> (Calibration) -> Result

The two public entry points are:

- :class:`RespiratoryBeltProcessor` -- configurable, reusable processor.
- :func:`process_resp_belt` -- high-level one-call convenience API.

Design principles:

- **Honest missingness**: NaN when confidence is inadequate, never a
  forced number.
- **No silent fallbacks**: warnings are collected and surfaced, never
  swallowed.
- **Structured outputs**: every result field is typed and documented.
"""

from __future__ import annotations

import copy
import warnings as _warnings
from typing import Callable, List, Optional

import numpy as np
from scipy.signal import hilbert

from respbelt.calibration import (
    CalibrationModel,
    apply_calibration,
    fit_calibration,
    validate_calibration_request,
)
from respbelt.config import (
    AnalysisMode,
    BeltKind,
    BeltLocation,
    DepthNormalization,
    RespBeltConfig,
    SensorLayout,
    _config_as_dict,
    make_config,
)
from respbelt.detectors import (
    detect_frequency_peak,
    detect_peaks_troughs,
    detect_xcorr_period,
)
from respbelt.estimators import (
    compute_window_estimates,
    estimate_breath_depths,
    estimate_envelope,
)
from respbelt.fusion import fuse_rr_estimates
from respbelt.models import (
    ArtifactFlags,
    BreathRecord,
    CalibrationStatus,
    DiagnosticsBundle,
    DualRIPPhaseRecord,
    RespBeltResult,
    WindowRecord,
    breath_records_to_dataframe,
    phase_records_to_dataframe,
    window_records_to_dataframe,
)
from respbelt.preprocessing import preprocess_signal
from respbelt.quality import compute_quality
from respbelt.utils import (
    safe_nanmean,
    safe_nanmedian,
    safe_nanstd,
    seconds_to_samples,
    validate_signal,
    window_indices,
)


# ---------------------------------------------------------------------------
# Processor class
# ---------------------------------------------------------------------------


class RespiratoryBeltProcessor:
    """Configurable, reusable respiratory belt processor.

    Parameters
    ----------
    config : RespBeltConfig
        Full processing configuration.  Use :func:`~respbelt.config.make_config`
        to build one from presets or pass a hand-tuned instance.

    Examples
    --------
    >>> from respbelt.config import make_config
    >>> cfg = make_config("rip", "rest", location="abdomen")
    >>> proc = RespiratoryBeltProcessor(cfg)
    >>> result = proc.process(signal, fs=100.0)
    >>> print(result.summary_rr_bpm)
    """

    def __init__(self, config: RespBeltConfig) -> None:
        if not isinstance(config, RespBeltConfig):
            raise TypeError(
                f"config must be a RespBeltConfig instance; got {type(config).__name__}."
            )
        self._config = config

    @property
    def config(self) -> RespBeltConfig:
        """The active processing configuration (read-only copy)."""
        return copy.deepcopy(self._config)

    # -----------------------------------------------------------------
    # Main entry point
    # -----------------------------------------------------------------

    def process(
        self,
        signal: np.ndarray,
        fs: float,
        *,
        thorax_signal: Optional[np.ndarray] = None,
        abdomen_signal: Optional[np.ndarray] = None,
        reference_signal: Optional[np.ndarray] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> RespBeltResult:
        """Run the full processing pipeline on a respiratory belt signal.

        Parameters
        ----------
        signal : np.ndarray
            Primary 1-D respiratory belt signal.  For single-belt setups
            this is the only required signal.  For dual RIP, this may be
            the pre-summed channel or ignored in favour of *thorax_signal*
            and *abdomen_signal*.
        fs : float
            Sampling rate of all input signals (Hz).
        thorax_signal : np.ndarray, optional
            Thorax channel for dual-RIP analysis.
        abdomen_signal : np.ndarray, optional
            Abdomen channel for dual-RIP analysis.
        reference_signal : np.ndarray, optional
            Reference volume signal (e.g. spirometer) for calibration.
        progress_callback : callable, optional
            Called with ``(message, fraction_complete)`` while long-running
            processing stages advance.  Fractions are in ``[0, 1]``.

        Returns
        -------
        RespBeltResult
            Structured result containing breath table, window table,
            summary statistics, diagnostics, and warnings.

        Raises
        ------
        TypeError
            If *signal* is None.
        ValueError
            If inputs are incompatible with the configuration (e.g.
            dual RIP without both channels, calibration without
            reference).
        """
        cfg = self._config
        result_warnings: List[str] = []

        def _progress(message: str, fraction: float) -> None:
            if progress_callback is not None:
                progress_callback(message, float(np.clip(fraction, 0.0, 1.0)))

        def _emit_diag(action: str, data: dict, level: str = "info") -> None:
            """Emit a structured telemetry event when the host wired in
            a diag_emit callable on the config.  Silently no-ops when
            respbelt runs standalone (e.g. in notebooks/tests)."""
            emit = getattr(cfg, "diag_emit", None)
            if emit is None:
                return
            try:
                emit(action, data, level=level)
            except (TypeError, ValueError):
                # Never let instrumentation errors break scientific flow.
                pass

        # ================================================================
        # Stage 1: Input validation
        # ================================================================
        _progress("validating respiratory input", 0.02)
        validate_signal(signal, fs, name="primary signal")

        if cfg.sensor_layout == SensorLayout.DUAL_RIP:
            if thorax_signal is None or abdomen_signal is None:
                raise ValueError(
                    "sensor_layout is DUAL_RIP but thorax_signal and/or "
                    "abdomen_signal was not provided.  Both channels are "
                    "required for dual-RIP analysis."
                )
            validate_signal(thorax_signal, fs, name="thorax signal")
            validate_signal(abdomen_signal, fs, name="abdomen signal")

        if cfg.calibration_enabled:
            validate_calibration_request(cfg.calibration_enabled, reference_signal)

        # ================================================================
        # Stage 2: Preprocessing
        # ================================================================
        _progress("preprocessing respiratory belt", 0.08)
        pp = preprocess_signal(signal, fs, cfg)
        cleaned = pp.signal
        analysis_fs = pp.fs

        # Optional companion signal for AMPLITUDE extraction only -- a
        # lighter-filter path that preserves excursion shape better than
        # the rate/detection bandpass.  Peak/trough indices still come
        # from `cleaned`; the depth signal just supplies amplitude
        # values at those indices.
        cleaned_for_depth: Optional[np.ndarray] = None
        if getattr(cfg, "use_separate_depth_signal", False):
            from respbelt.preprocessing import preprocess_signal_for_depth
            try:
                cleaned_for_depth = preprocess_signal_for_depth(signal, fs, cfg)
                if cleaned_for_depth.size != cleaned.size:
                    result_warnings.append(
                        "Depth-signal preprocessing produced a different "
                        "length than the rate signal; depth path disabled "
                        "for this run.  Verify resample settings are "
                        "consistent."
                    )
                    _emit_diag("respbelt.depth_signal.length_mismatch", {
                        "rate_len": int(cleaned.size),
                        "depth_len": int(cleaned_for_depth.size),
                    }, level="warn")
                    cleaned_for_depth = None
                else:
                    _emit_diag("respbelt.depth_signal.enabled", {
                        "depth_low_hz": float(getattr(cfg, "depth_filter_low_hz", 0.0)),
                        "depth_high_hz": float(getattr(cfg, "depth_filter_high_hz", 1.5)),
                        "depth_hampel_enabled": bool(getattr(cfg, "depth_hampel_enabled", False)),
                    })
            except (ValueError, RuntimeError) as exc:
                result_warnings.append(
                    f"Depth-signal preprocessing failed: {exc}.  "
                    f"Amplitudes fell back to the rate signal."
                )
                _emit_diag("respbelt.depth_signal.failed", {
                    "exc_type": type(exc).__name__,
                    "error": str(exc),
                }, level="warn")
                cleaned_for_depth = None

        if pp.n_nan_replaced > 0:
            result_warnings.append(
                f"Replaced {pp.n_nan_replaced} NaN/Inf sample(s) by "
                f"interpolation in the primary signal."
            )
        if pp.n_spikes_suppressed > 0:
            result_warnings.append(
                f"Hampel filter suppressed {pp.n_spikes_suppressed} spike(s) "
                f"in the primary signal."
            )

        # Session variance for flatline detection (computed from the full
        # cleaned signal before windowing).
        session_variance = float(np.var(cleaned))
        if session_variance < 1e-15:
            result_warnings.append(
                "Session variance is near zero; the signal may be a flatline."
            )
            _emit_diag("respbelt.session.flatline_suspected", {
                "session_variance": session_variance,
                "n_samples": int(cleaned.size),
            }, level="warn")

        # Ambulatory-mode disclosure: the motion score is now a
        # SIGNAL-DERIVED proxy from belt-signal high-frequency energy
        # (Batch BB).  This is NOT a true accelerometer measurement.
        # Mechanical motion produces broadband HF content above the
        # respiratory band; the proxy correlates well in practice but
        # cannot distinguish e.g. swallow-related motion from running
        # cadence. Wire in an accelerometer feed as an external motion
        # reference when available.
        if cfg.mode == AnalysisMode.AMBULATORY:
            result_warnings.append(
                "Ambulatory mode selected.  Motion sub-score is a "
                "SIGNAL-DERIVED proxy from belt-signal HF energy (not "
                "true accelerometer data); high HF fraction => low "
                "motion score => SQI penalty. Wire in an accelerometer "
                "as an external motion reference when available."
            )

        duration_sec = len(cleaned) / analysis_fs

        # ================================================================
        # Stage 3: Full-signal detection
        # ================================================================
        _progress("detecting breath peaks and troughs", 0.18)
        detection_method = getattr(cfg, "detection_method", "peaks_troughs")
        _emit_diag("respbelt.detection.method_chosen", {
            "detection_method": detection_method,
            "analysis_fs": float(analysis_fs),
            "n_samples": int(cleaned.size),
        })
        if detection_method == "slope_onsets":
            from respbelt.detectors import detect_slope_onsets
            detection = detect_slope_onsets(cleaned, analysis_fs, cfg)
            result_warnings.append(
                "Using slope-based inhalation onset detection "
                "(selected by the configured research preset).  "
                "Troughs represent inspiration onsets; peaks are local "
                "maxima between consecutive onsets."
            )
        else:
            detection = detect_peaks_troughs(cleaned, analysis_fs, cfg, unfiltered=pp.detrended)

        # A filter can ring into a long constant source run. Reject peaks
        # there before constructing either breath records or window summaries.
        # Short quantized or clipped maxima still have support on either side.
        n_flat_peaks = 0
        if detection.n_peaks:
            boundaries = np.r_[0, np.flatnonzero(np.diff(pp.raw_signal) != 0) + 1, len(pp.raw_signal)]
            flat = np.flatnonzero(np.diff(boundaries) >= cfg.max_breath_duration_sec * fs)
            if flat.size:
                indices = np.rint(detection.peak_times_sec * fs).astype(np.intp)
                run_ids = np.searchsorted(boundaries, indices, side="right") - 1
                keep = ~np.isin(run_ids, flat)
                n_flat_peaks = int(np.count_nonzero(~keep))
                detection.peak_indices = detection.peak_indices[keep]
                detection.peak_times_sec = detection.peak_times_sec[keep]
                detection.n_peaks = len(detection.peak_indices)
                result_warnings.append(
                    f"Constant input for at least {cfg.max_breath_duration_sec:g} s. "
                    f"Removed {n_flat_peaks} candidate peak(s) inside constant runs. "
                    "Review the original signal."
                )
        if detection.n_secondary_peaks:
            result_warnings.append(
                f"Removed {detection.n_secondary_peaks} low-prominence secondary peak(s) "
                "between stronger peaks. Check for genuine shallow breaths."
            )

        if detection.n_peaks == 0:
            result_warnings.append(
                "No breath peaks detected in the full signal.  All outputs "
                "will be NaN / empty."
            )
            _emit_diag("respbelt.detection.no_peaks", {
                "detection_method": detection_method,
                "n_samples": int(cleaned.size),
                "session_variance": session_variance,
            }, level="warn")
        if detection.n_troughs == 0:
            result_warnings.append(
                "No breath troughs detected in the full signal."
            )
            _emit_diag("respbelt.detection.no_troughs", {
                "detection_method": detection_method,
                "n_samples": int(cleaned.size),
            }, level="warn")

        # ================================================================
        # Stage 4: Build breath records
        # ================================================================
        _progress("building breath records", 0.28)
        breath_records = _build_breath_records(
            cleaned, analysis_fs, detection, cfg, result_warnings,
            signal_for_depth=cleaned_for_depth,
        )

        # Heuristic sigh-candidate rule: label each valid breath whose amplitude
        # exceeds sigh_multiplier * local baseline amplitude.  Runs AFTER
        # breath records are built so the rolling baseline sees real
        # per-breath amplitudes.  See respbelt/sigh.py for the rule.
        from respbelt.sigh import classify_sighs
        breath_records = classify_sighs(breath_records, cfg)
        n_sighs_session = sum(1 for b in breath_records if b.is_sigh)
        if cfg.sigh_detection_enabled:
            _emit_diag("respbelt.sigh.session_summary", {
                "n_sighs": int(n_sighs_session),
                "n_breaths_total": int(len(breath_records)),
                "sigh_multiplier": float(cfg.sigh_multiplier),
                "sigh_baseline_breaths": int(cfg.sigh_baseline_breaths),
                "sigh_baseline_mode": cfg.sigh_baseline_mode,
                "sigh_min_quality": float(cfg.sigh_min_quality),
                "sigh_separate_context_baselines": bool(
                    cfg.sigh_separate_context_baselines
                ),
                "interpretation": "relative_excursion_not_tidal_volume",
            })
        if n_sighs_session > 0 and cfg.sigh_detection_enabled:
            result_warnings.append(
                f"Flagged {n_sighs_session} heuristic sigh candidate(s) "
                f"(breath relative excursion >= "
                f"{cfg.sigh_multiplier}x local baseline).  Reported as "
                f"RELATIVE EXCURSION; not interpretable as absolute "
                f"tidal volume on a single-belt recording."
            )

        total_breaths = len(breath_records)
        valid_breaths = sum(1 for b in breath_records if b.valid)

        # ================================================================
        # Stage 5: Windowed analysis
        # ================================================================
        _progress("analyzing respiratory windows", 0.35)

        def _window_progress(message: str, fraction: float) -> None:
            _progress(message, 0.35 + 0.50 * fraction)

        window_records = _build_window_records(
            cleaned,
            analysis_fs,
            detection,
            cfg,
            session_variance,
            pp.n_nan_replaced,
            result_warnings,
            progress_callback=_window_progress,
            signal_for_depth=cleaned_for_depth,
            # Batch Y: pass classified breath records so morphology
            # score can exclude configured sigh candidates from CV.
            breath_records=breath_records,
            # Batch Y: per-window cancel checkpoint -- without this
            # cancel latency was multi-second on long recordings.
            cancel_check=cancel_check,
            # Batch EE: per-window NaN attribution -- pre-replacement
            # mask resampled to analysis_fs by preprocess_signal.
            original_nan_mask=getattr(pp, "original_nan_mask", None),
        )

        # Attach per-window heuristic sigh-candidate counts from the records above.
        if cfg.sigh_detection_enabled and window_records:
            from respbelt.sigh import count_sighs_per_window
            for wr in window_records:
                wr.n_sighs = count_sighs_per_window(
                    breath_records, wr.time_start_sec, wr.time_end_sec,
                )

        # ================================================================
        # Stage 6: Dual RIP (optional)
        # ================================================================
        dual_rip_records: Optional[List[DualRIPPhaseRecord]] = None
        cleaned_thorax: Optional[np.ndarray] = None
        cleaned_abdomen: Optional[np.ndarray] = None

        if cfg.sensor_layout == SensorLayout.DUAL_RIP:
            _progress("analyzing dual-RIP phase", 0.88)
            # Pass the INPUT fs (not analysis_fs) -- the thorax/abdomen
            # arrays are the raw inputs, and preprocess_signal will run
            # its own resample decision.  Passing analysis_fs here while
            # the arrays are still at the input rate was a silent fs
            # mislabel: resample was bypassed AND all downstream
            # sample-to-second conversions (Hilbert phase, windows,
            # RMS) were off by the ratio input_fs/analysis_fs.
            (
                dual_rip_records,
                cleaned_thorax,
                cleaned_abdomen,
            ) = _process_dual_rip(
                thorax_signal,  # type: ignore[arg-type]  -- validated above
                abdomen_signal,  # type: ignore[arg-type]
                fs,
                cfg,
                result_warnings,
            )

        # ================================================================
        # Stage 7: Calibration (optional)
        # ================================================================
        calibration_status = CalibrationStatus.UNCALIBRATED
        calibration_model: Optional[CalibrationModel] = None

        if cfg.calibration_enabled and reference_signal is not None:
            _progress("running respiratory calibration", 0.92)
            calibration_status, calibration_model = _run_calibration(
                cleaned, detection, analysis_fs, cfg,
                reference_signal, window_records, result_warnings,
                signal_for_depth=cleaned_for_depth,
            )
            _emit_diag("respbelt.calibration.completed", {
                "status": str(calibration_status.value),
                "slope": (
                    float(calibration_model.slope)
                    if calibration_model is not None
                    and getattr(calibration_model, "slope", None) is not None
                    else None
                ),
                "r_squared": (
                    float(calibration_model.r_squared)
                    if calibration_model is not None
                    and getattr(calibration_model, "r_squared", None) is not None
                    else None
                ),
                "n_samples": (
                    int(calibration_model.n_calibration_samples)
                    if calibration_model is not None
                    and getattr(
                        calibration_model, "n_calibration_samples", None,
                    ) is not None
                    else None
                ),
                "signal_for_depth_used": cleaned_for_depth is not None,
            }, level="info" if calibration_status == CalibrationStatus.CALIBRATED else "warn")

        # ================================================================
        # Stage 8: Build result
        # ================================================================
        _progress("building respiratory result", 0.95)
        # Summary statistics from valid windows
        summary_rr_bpm = np.nan
        summary_rr_std_bpm = np.nan
        summary_depth_rel_median = np.nan
        summary_mean_sqi = np.nan
        summary_valid_window_frac = np.nan

        if window_records:
            rr_fused_arr = np.array(
                [w.rr_fused_bpm for w in window_records], dtype=np.float64,
            )
            depth_arr = np.array(
                [w.depth_rel for w in window_records], dtype=np.float64,
            )
            sqi_arr = np.array(
                [w.sqi for w in window_records], dtype=np.float64,
            )
            conf_arr = np.array(
                [w.confidence for w in window_records], dtype=np.float64,
            )

            summary_rr_bpm = safe_nanmedian(rr_fused_arr)
            summary_rr_std_bpm = safe_nanstd(rr_fused_arr)
            summary_depth_rel_median = safe_nanmedian(depth_arr)
            summary_mean_sqi = safe_nanmean(sqi_arr)

            n_valid_windows = int(np.count_nonzero(np.isfinite(rr_fused_arr)))
            n_windows = len(window_records)
            summary_valid_window_frac = n_valid_windows / n_windows
            # Windowed summary -- avoids per-window ring-buffer pressure
            # while still surfacing rejection rates and SQI health to
            # self_improve.  Flag when more than half the windows are
            # gated out.
            failed_confidence = ~(conf_arr >= cfg.confidence_threshold)
            failed_sqi = ~(sqi_arr >= cfg.sqi_threshold)
            n_gated = int(np.count_nonzero(failed_confidence | failed_sqi))
            _emit_diag("respbelt.windows.summary", {
                "n_windows": int(n_windows),
                "n_gated_low_confidence": int(np.count_nonzero(failed_confidence)),
                "n_gated_low_sqi": int(np.count_nonzero(failed_sqi)),
                "n_without_fused_rr": n_windows - n_valid_windows,
                "fraction_gated": n_gated / n_windows,
                "confidence_threshold": float(cfg.confidence_threshold),
                "sqi_threshold": float(cfg.sqi_threshold),
                "median_sqi": float(safe_nanmedian(sqi_arr)),
                "median_rr_bpm": float(summary_rr_bpm),
            }, level="warn" if n_gated / n_windows > 0.5 else "info")

        # Diagnostics bundle
        diagnostics: Optional[DiagnosticsBundle] = None
        if cfg.return_diagnostics:
            freq_result = detect_frequency_peak(cleaned, analysis_fs, cfg)
            diagnostics = DiagnosticsBundle(
                raw_signal=pp.raw_signal,
                detrended_signal=pp.detrended,
                filtered_signal=cleaned.copy(),
                peak_indices=detection.peak_indices.copy(),
                trough_indices=detection.trough_indices.copy(),
                analytic_envelope=(
                    estimate_envelope(cleaned, analysis_fs)
                    if len(cleaned) >= 2
                    else None
                ),
                welch_freqs=freq_result.freqs,
                welch_psd=freq_result.psd,
                thorax_filtered=cleaned_thorax,
                abdomen_filtered=cleaned_abdomen,
                sum_signal=(
                    (cleaned_thorax + cleaned_abdomen)
                    if cfg.dual_compute_sum
                    and cleaned_thorax is not None
                    and cleaned_abdomen is not None
                    else None
                ),
            )

        # Build tables
        breath_table = None
        if cfg.return_breath_table and breath_records:
            breath_table = breath_records_to_dataframe(breath_records)

        window_table = None
        if cfg.return_window_table and window_records:
            window_table = window_records_to_dataframe(window_records)

        dual_rip_phase_table = None
        if dual_rip_records:
            dual_rip_phase_table = phase_records_to_dataframe(dual_rip_records)

        result = RespBeltResult(
            metadata={
                "config": _config_as_dict(cfg),
                "input_fs": fs,
                "analysis_fs": analysis_fs,
                "input_samples": len(signal),
                "cleaned_samples": len(cleaned),
                "session_variance": session_variance,
                "was_resampled": pp.was_resampled,
                "n_secondary_peaks_removed": detection.n_secondary_peaks,
                "n_flat_peaks_removed": n_flat_peaks,
                "used_separate_depth_signal": cleaned_for_depth is not None,
            },
            config_used=cfg,
            warnings=result_warnings,
            calibration_status=calibration_status,
            cleaned_signal=cleaned,
            cleaned_thorax_signal=cleaned_thorax,
            cleaned_abdomen_signal=cleaned_abdomen,
            analysis_fs=analysis_fs,
            breath_table=breath_table,
            window_table=window_table,
            dual_rip_phase_table=dual_rip_phase_table,
            breath_records=breath_records if cfg.return_breath_table else None,
            window_records=window_records if cfg.return_window_table else None,
            dual_rip_phase_records=dual_rip_records,
            diagnostics=diagnostics,
            summary_rr_bpm=summary_rr_bpm,
            summary_rr_std_bpm=summary_rr_std_bpm,
            summary_depth_rel_median=summary_depth_rel_median,
            summary_mean_sqi=summary_mean_sqi,
            summary_valid_window_frac=summary_valid_window_frac,
            total_breaths=total_breaths,
            valid_breaths=valid_breaths,
            duration_sec=duration_sec,
            n_sighs=sum(1 for b in breath_records if b.is_sigh),
            sigh_rate_per_min=(
                sum(1 for b in breath_records if b.is_sigh) / duration_sec * 60.0
                if duration_sec > 0 else float("nan")
            ),
        )
        _progress("respiratory analysis complete", 1.0)
        return result


# ---------------------------------------------------------------------------
# Stage helpers (private)
# ---------------------------------------------------------------------------


def _build_breath_records(
    cleaned: np.ndarray,
    fs: float,
    detection,
    cfg: RespBeltConfig,
    warnings_list: List[str],
    *,
    signal_for_depth: Optional[np.ndarray] = None,
) -> List[BreathRecord]:
    """Pair each peak with its preceding trough to build BreathRecord objects.

    Per-breath quality is computed from local amplitude consistency
    relative to the running median of nearby breath amplitudes.

    When ``signal_for_depth`` is provided it is used to sample
    amplitudes at the peak/trough sample indices; timing stays on
    ``cleaned``.  See :func:`preprocess_signal_for_depth`.
    """
    peaks = detection.peak_indices
    troughs = detection.trough_indices

    if peaks.size == 0 or troughs.size == 0:
        return []

    # Compute per-breath depths for quality scoring
    depth_result = estimate_breath_depths(
        cleaned, peaks, troughs, fs, cfg,
        signal_for_amplitude=signal_for_depth,
    )

    # Running median of amplitudes for local quality
    all_amps = depth_result.amplitudes
    if all_amps.size > 0 and np.any(np.isfinite(all_amps)):
        session_med_amp = float(np.nanmedian(all_amps[all_amps > 0]))
    else:
        session_med_amp = np.nan

    # Amplitude source: `depth_result` is the single source of truth for
    # per-breath amplitude.  It was built from the same peaks/troughs and
    # the same `signal_for_depth` (Batch K opt-in), and it is the only
    # place that honours `cfg.amplitude_method`.  Recomputing the
    # excursion here produced a second, disagreeing estimand: the
    # per-breath table said "standard" while the session amplitude
    # median, the window depth_rel/RVT columns, and the methods paragraph
    # said "prepost".  Look the value up instead of re-deriving it.
    amp_by_peak = {
        int(p): float(a)
        for p, a in zip(depth_result.peak_indices_used, depth_result.amplitudes)
    }

    records: List[BreathRecord] = []
    breath_idx = 0

    for i, pk in enumerate(peaks):
        # Find nearest preceding trough
        preceding = troughs[troughs < pk]
        if preceding.size == 0:
            continue

        tr_before = preceding[-1]

        # Inspiratory phase: trough -> peak
        insp_onset_idx = int(tr_before)
        insp_onset_sec = float(tr_before) / fs
        peak_idx = int(pk)
        peak_sec = float(pk) / fs
        insp_duration = (pk - tr_before) / fs

        # Expiratory onset is the peak itself (start of expiration)
        exp_onset_idx = int(pk)
        exp_onset_sec = float(pk) / fs

        # Find next trough after this peak for expiration endpoint
        following = troughs[troughs > pk]
        if following.size > 0:
            tr_after = following[0]
            trough_idx = int(tr_after)
            trough_sec = float(tr_after) / fs
            exp_duration = (tr_after - pk) / fs
            cycle_duration = (tr_after - tr_before) / fs
        else:
            trough_idx = -1  # sentinel: no trailing trough in this record
            trough_sec = np.nan
            exp_duration = np.nan
            cycle_duration = np.nan

        amplitude = amp_by_peak.get(int(pk))
        if amplitude is None:
            # The two loops apply the identical "peak needs a preceding
            # trough" skip rule, so a missing entry means the depth pass
            # and this pass disagree -- never guess an amplitude.
            raise ValueError(
                f"No depth-pass amplitude for peak index {int(pk)}; "
                f"estimate_breath_depths and _build_breath_records "
                f"disagree on the peak/trough pairing."
            )

        # IE ratio
        if np.isfinite(exp_duration) and exp_duration > 0:
            ie_ratio = float(insp_duration / exp_duration)
        else:
            ie_ratio = np.nan

        # Local quality: amplitude consistency relative to session median.
        # ASYMMETRIC penalty (Batch II): SHALLOW breaths (amp_ratio < 1)
        # likely indicate a missed peak / shallow noise event and ARE
        # downweighted; above-median candidate excursions (amp_ratio >= 1)
        # are not downweighted because doing so would mechanically suppress
        # the configured relative-excursion candidate rule.
        #
        # Empirical research (scripts/research_respiration_methods.py)
        # found that the previous symmetric formula gave a 2.5×-baseline
        # candidate local_quality=0.0, which the default sigh_min_quality=0.5
        # gate then rejected -- preventing the configured candidate rule from
        # being evaluated under the factory-default configuration.
        if np.isfinite(session_med_amp) and session_med_amp > 0 and amplitude > 0:
            amp_ratio = amplitude / session_med_amp
            if amp_ratio >= 1.0:
                # Above-median amplitude: this component contributes full
                # heuristic quality so the candidate rule is not circularly
                # suppressed by excursion magnitude.
                local_quality = 1.0
            else:
                # Below-median amplitude: penalise as before (likely
                # shallow / missed peak).  shallow = (1 - ratio) /
                # 0.7; ratio=0.3 -> quality 0.0, ratio=1.0 -> 1.0.
                deviation = 1.0 - amp_ratio
                local_quality = float(np.clip(1.0 - deviation / 0.7, 0.0, 1.0))
        else:
            local_quality = 0.0

        # Validity: amplitude positive, durations positive and finite,
        # rate within physiological bounds
        is_valid = (
            amplitude > 0
            and np.isfinite(insp_duration) and insp_duration > 0
            and np.isfinite(exp_duration) and exp_duration > 0
            and np.isfinite(cycle_duration) and cycle_duration > 0
        )
        if is_valid:
            breath_rate = 60.0 / cycle_duration
            if breath_rate < cfg.rr_min_bpm or breath_rate > cfg.rr_max_bpm:
                is_valid = False

        records.append(BreathRecord(
            breath_index=breath_idx,
            insp_onset_idx=insp_onset_idx,
            insp_onset_sec=insp_onset_sec,
            peak_idx=peak_idx,
            peak_sec=peak_sec,
            exp_onset_idx=exp_onset_idx,
            exp_onset_sec=exp_onset_sec,
            trough_idx=trough_idx,
            trough_sec=trough_sec,
            cycle_duration_sec=float(cycle_duration),
            insp_duration_sec=float(insp_duration),
            exp_duration_sec=float(exp_duration),
            amplitude=amplitude,
            ie_ratio=ie_ratio,
            local_quality=local_quality,
            valid=is_valid,
        ))
        breath_idx += 1

    return records


def _build_window_records(
    cleaned: np.ndarray,
    fs: float,
    detection,
    cfg: RespBeltConfig,
    session_variance: float,
    n_nan_replaced: int,
    warnings_list: List[str],
    *,
    progress_callback: Optional[Callable[[str, float], None]] = None,
    signal_for_depth: Optional[np.ndarray] = None,
    breath_records: Optional[List[BreathRecord]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    original_nan_mask: Optional[np.ndarray] = None,
) -> List[WindowRecord]:
    """Slide windows across the signal and compute per-window estimates.

    When ``breath_records`` is supplied the per-peak heuristic ``is_sigh`` flag
    is propagated to ``compute_quality`` so the morphology score
    excludes candidates from its CV computation -- otherwise candidate-rich
    windows score low on morphology and the SQI gate nullifies
    the same windows the candidate rule is configured to retain.
    """
    window_samples = seconds_to_samples(cfg.window_sec, fs)
    step_samples = seconds_to_samples(cfg.step_sec, fs)

    if window_samples < 1 or step_samples < 1:
        warnings_list.append(
            f"Window ({cfg.window_sec}s) or step ({cfg.step_sec}s) too short "
            f"at analysis_fs={fs} Hz.  No windows produced."
        )
        return []

    win_pairs = window_indices(len(cleaned), window_samples, step_samples)

    if not win_pairs:
        warnings_list.append(
            f"Signal too short ({len(cleaned)} samples) for even one "
            f"analysis window ({window_samples} samples).  No windows produced."
        )
        return []

    all_peaks = detection.peak_indices
    all_troughs = detection.trough_indices
    records: List[WindowRecord] = []
    total_windows = len(win_pairs)
    progress_stride = max(1, total_windows // 50)

    if progress_callback is not None:
        progress_callback(f"analyzing respiratory windows 0/{total_windows}", 0.0)

    # Slice the depth signal into matching windows when provided.
    depth_window_available = (
        signal_for_depth is not None
        and len(signal_for_depth) == len(cleaned)
    )

    nan_mask_available = (
        original_nan_mask is not None
        and len(original_nan_mask) == len(cleaned)
    )

    for win_idx, (start, end) in enumerate(win_pairs):
        # Batch Y: per-window cancellation checkpoint.  Without this
        # the worker's cooperative cancel only fired at the throttled
        # progress_callback cadence (every total_windows//50 windows),
        # giving multi-second cancel latency on long recordings.
        if cancel_check is not None:
            cancel_check()
        sig_window = cleaned[start:end]
        depth_window = (
            signal_for_depth[start:end] if depth_window_available else None
        )
        time_start = float(start) / fs
        time_end = float(end) / fs

        # Per-window NaN attribution. Count missing samples from the
        # pre-replacement mask and pair that numerator with this window's
        # length. If a legacy caller cannot provide a mask, fall back to a
        # consistently scoped session numerator and denominator.
        if nan_mask_available:
            window_nan_count = int(np.sum(original_nan_mask[start:end]))
        else:
            window_nan_count = 0

        # Extract peaks and troughs falling within this window
        pk_mask = (all_peaks >= start) & (all_peaks < end)
        tr_mask = (all_troughs >= start) & (all_troughs < end)
        peaks_in_win = all_peaks[pk_mask] - start  # relative to window
        troughs_in_win = all_troughs[tr_mask] - start

        # Build per-window sigh mask for the morphology score (Batch Y).
        # Aligned to peaks_in_win order so quality.py:_morphology_score
        # can exclude configured sigh candidates from the CV calculation.
        sigh_mask_win: Optional[np.ndarray] = None
        if breath_records:
            # Index breath_records by peak_idx for O(1) lookup.
            sigh_by_idx = {
                int(br.peak_idx): bool(br.is_sigh)
                for br in breath_records
            }
            absolute_peaks = all_peaks[pk_mask]
            sigh_mask_win = np.array(
                [sigh_by_idx.get(int(pk), False) for pk in absolute_peaks],
                dtype=bool,
            )

        # --- Estimators ---
        estimates = compute_window_estimates(
            sig_window, fs, peaks_in_win, troughs_in_win, cfg,
            signal_window_for_depth=depth_window,
        )

        # --- Spectral concentration and acorr peak for fusion ---
        spectral_concentration = estimates.spectral_concentration
        if np.isnan(spectral_concentration):
            spectral_concentration = 0.0

        acorr_peak = estimates.acorr_peak
        if np.isnan(acorr_peak):
            acorr_peak = 0.0

        # --- Quality ---
        sqi, confidence, artifact_flags, quality_components = compute_quality(
            sig_window,
            fs,
            cfg,
            peak_indices=peaks_in_win,
            trough_indices=troughs_in_win,
            rr_td=estimates.rr_td_bpm,
            rr_fd=estimates.rr_fd_bpm,
            rr_xcorr=estimates.rr_xcorr_bpm,
            n_breaths=estimates.n_breaths,
            session_variance=session_variance,
            # Per-window NaN count from the plumbed mask, paired with the
            # same window's sample count as its denominator. Falls back to
            # a session-level fraction when no mask was provided.
            n_nan_replaced=(
                window_nan_count if nan_mask_available else n_nan_replaced
            ),
            missingness_total_samples=(
                int(len(sig_window)) if nan_mask_available else int(len(cleaned))
            ),
            # Batch Y: per-window heuristic sigh-candidate mask. The configured
            # morphology estimator excludes these candidates from its CV, so
            # the exported SQI must be interpreted with that conditioning.
            sigh_mask=sigh_mask_win,
        )

        # Template-match SQI (NK2 rsp_quality method='templatematch'
        # analogue): mean correlation of each breath waveform against
        # the per-window mean-breath template.  Reported alongside the
        # composite SQI so users can distinguish shape-consistency from
        # rate-plausibility / morphology-cv components.
        templatematch_sqi = _compute_templatematch_sqi(
            sig_window, peaks_in_win, troughs_in_win,
        )

        # --- Fusion ---
        morphology_score = quality_components.morphology_score
        rr_fused = fuse_rr_estimates(
            estimates.rr_td_bpm,
            estimates.rr_fd_bpm,
            estimates.rr_xcorr_bpm,
            morphology_score=morphology_score,
            spectral_concentration=spectral_concentration,
            acorr_peak=acorr_peak,
            config=cfg,
            # Batch V: include trough-based TD (NK2 primary).  Was
            # computed in Batch J but never fed into fusion -- the
            # methods text claimed 4-estimator fusion while only 3
            # actually contributed.
            rr_td_trough=estimates.rr_td_trough_bpm,
        )

        # --- Confidence + SQI gating ---
        # Two independent quality gates: confidence (fusion agreement) and
        # SQI (signal quality index).  Either failing produces NaN outputs
        # so downstream aggregators cannot use a low-quality window.
        depth_rel = estimates.depth_rel
        rvt = estimates.rvt

        if not (confidence >= cfg.confidence_threshold and sqi >= cfg.sqi_threshold):
            rr_fused = np.nan
            depth_rel = np.nan
            rvt = np.nan

        records.append(WindowRecord(
            window_index=win_idx,
            time_start_sec=time_start,
            time_end_sec=time_end,
            rr_td_bpm=estimates.rr_td_bpm,
            rr_fd_bpm=estimates.rr_fd_bpm,
            rr_xcorr_bpm=estimates.rr_xcorr_bpm,
            rr_fused_bpm=rr_fused,
            depth_rel=depth_rel,
            rvt=rvt,
            sqi=sqi,
            confidence=confidence,
            artifact_flags=artifact_flags,
            n_breaths=estimates.n_breaths,
            n_valid_breaths=estimates.n_valid_breaths,
            rr_td_trough_bpm=estimates.rr_td_trough_bpm,
            templatematch_sqi=templatematch_sqi,
        ))

        completed = win_idx + 1
        if (
            progress_callback is not None
            and (
                completed == 1
                or completed % progress_stride == 0
                or completed == total_windows
            )
        ):
            progress_callback(
                f"analyzing respiratory windows {completed}/{total_windows}",
                completed / total_windows,
            )

    return records


def _compute_templatematch_sqi(
    sig_window: np.ndarray,
    peak_indices: np.ndarray,
    trough_indices: np.ndarray,
) -> float:
    """Mean correlation of each breath against the per-window template.

    Inspired by NeuroKit2's ``rsp_quality(method='templatematch')`` and
    the Charlton 2016 template-match SQI for respiration.  For each
    breath cycle defined by (preceding_trough, peak, next_trough), we
    extract a fixed-length segment around the peak, resample all
    segments to a common length, build an average template, then
    correlate each segment with the template.  The reported SQI is the
    mean per-breath correlation in [0, 1].

    Returns NaN when fewer than 3 breaths are available (cannot build
    a meaningful template).
    """
    peaks = np.asarray(peak_indices, dtype=np.intp)
    troughs = np.asarray(trough_indices, dtype=np.intp)
    if peaks.size < 3 or troughs.size < 2:
        return float("nan")
    n_samples = len(sig_window)
    if n_samples < 10:
        return float("nan")

    # For each peak, find preceding and succeeding trough -- extract
    # the breath segment from preceding trough to succeeding trough.
    segments: list[np.ndarray] = []
    for pk in peaks:
        pre = troughs[troughs < pk]
        post = troughs[troughs > pk]
        if pre.size == 0 or post.size == 0:
            continue
        tr_before = int(pre[-1])
        tr_after = int(post[0])
        if tr_after - tr_before < 4 or tr_after >= n_samples:
            continue
        segments.append(sig_window[tr_before:tr_after].astype(np.float64))

    if len(segments) < 3:
        return float("nan")

    # Resample all segments to a common length (median of segment lengths)
    target_len = int(np.median([len(s) for s in segments]))
    if target_len < 4:
        return float("nan")
    resampled: list[np.ndarray] = []
    for seg in segments:
        if len(seg) == target_len:
            resampled.append(seg)
            continue
        # Linear resample: cheap, preserves shape for SQI purposes
        xp = np.linspace(0.0, 1.0, num=len(seg))
        xq = np.linspace(0.0, 1.0, num=target_len)
        resampled.append(np.interp(xq, xp, seg))

    # Normalise each segment to zero mean / unit variance so correlations
    # reflect shape similarity, not amplitude scaling
    norm_segments: list[np.ndarray] = []
    for seg in resampled:
        mu = float(np.mean(seg))
        sd = float(np.std(seg))
        if sd < 1e-12:
            continue
        norm_segments.append((seg - mu) / sd)

    if len(norm_segments) < 3:
        return float("nan")

    template = np.mean(np.stack(norm_segments, axis=0), axis=0)
    tmpl_sd = float(np.std(template))
    if tmpl_sd < 1e-12:
        return float("nan")

    # True Pearson correlation across breaths.  Earlier versions
    # computed mean(seg * template) and reported it as Pearson r --
    # because seg is zero-mean/unit-var but the template's variance
    # SHRINKS toward 1/N as breath shapes diverge, the result was
    # Cov(seg, template) = ρ × σ_template, biased low and varying
    # inversely with breath-shape diversity (the opposite of what a
    # template-match SQI should do per Charlton 2016).  Dividing by
    # template std restores true Pearson r.
    correlations: list[float] = []
    for seg in norm_segments:
        # cov / (sd_seg * sd_tmpl); seg already has sd=1.
        corr = float(np.mean(seg * template) / tmpl_sd)
        # Clip to [-1, 1] to guard against numerical overshoot; map to
        # [0, 1] by treating anti-correlation as quality-zero.
        corr = max(-1.0, min(1.0, corr))
        correlations.append(max(0.0, corr))
    return float(np.mean(correlations))


def _process_dual_rip(
    thorax_signal: np.ndarray,
    abdomen_signal: np.ndarray,
    input_fs: float,
    cfg: RespBeltConfig,
    warnings_list: List[str],
) -> tuple[
    List[DualRIPPhaseRecord],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Process dual-RIP thorax and abdomen channels.

    Computes the per-window phase angle, coherence, paradoxical
    breathing flags, and compartmental contributions.  The whole
    windowed phase block is conditional on ``cfg.dual_compute_phase``;
    when it is False an empty record list is returned (and a warning is
    appended so the omission is explicit) while the cleaned channels are
    still produced, because ``process()`` publishes them regardless.

    Parameters
    ----------
    input_fs : float
        The sampling rate of the RAW thorax/abdomen arrays.  Must be
        the input rate, not ``analysis_fs`` -- preprocess_signal
        decides whether to resample internally based on the gap
        between input_fs and cfg.analysis_fs.

    Returns
    -------
    phase_records : list of DualRIPPhaseRecord
    cleaned_thorax : np.ndarray
    cleaned_abdomen : np.ndarray
    """
    # Preprocess each channel independently.  The analysis_fs output
    # from preprocess_signal is what the cleaned arrays are actually at.
    pp_thorax = preprocess_signal(thorax_signal, input_fs, cfg)
    pp_abdomen = preprocess_signal(abdomen_signal, input_fs, cfg)
    cleaned_thorax = pp_thorax.signal
    cleaned_abdomen = pp_abdomen.signal
    analysis_fs = pp_thorax.fs

    if pp_thorax.n_nan_replaced > 0:
        warnings_list.append(
            f"Replaced {pp_thorax.n_nan_replaced} NaN/Inf sample(s) in "
            f"thorax signal."
        )
    if pp_abdomen.n_nan_replaced > 0:
        warnings_list.append(
            f"Replaced {pp_abdomen.n_nan_replaced} NaN/Inf sample(s) in "
            f"abdomen signal."
        )

    # Ensure equal lengths (truncate to shorter)
    min_len = min(len(cleaned_thorax), len(cleaned_abdomen))
    if len(cleaned_thorax) != len(cleaned_abdomen):
        warnings_list.append(
            f"Thorax ({len(cleaned_thorax)}) and abdomen "
            f"({len(cleaned_abdomen)}) signal lengths differ after "
            f"preprocessing; truncating to {min_len} samples."
        )
        cleaned_thorax = cleaned_thorax[:min_len]
        cleaned_abdomen = cleaned_abdomen[:min_len]

    phase_records: List[DualRIPPhaseRecord] = []

    if not cfg.dual_compute_phase:
        warnings_list.append(
            "Thoracoabdominal phase computation disabled by config "
            "(dual_compute_phase=False); phase table omitted."
        )
        return phase_records, cleaned_thorax, cleaned_abdomen

    # Windowed phase analysis
    window_samples = seconds_to_samples(cfg.window_sec, analysis_fs)
    step_samples = seconds_to_samples(cfg.step_sec, analysis_fs)
    win_pairs = window_indices(min_len, window_samples, step_samples)

    for win_idx, (start, end) in enumerate(win_pairs):
        thor_win = cleaned_thorax[start:end]
        abd_win = cleaned_abdomen[start:end]
        time_start = float(start) / analysis_fs
        time_end = float(end) / analysis_fs

        # Phase-angle method dispatch (Batch HH).  Hilbert is the fast
        # default.  The Konno-Mead option uses Lissajous intercept
        # geometry with explicit quadrant resolution; both remain
        # research-preview estimators rather than clinical diagnostics.
        if getattr(cfg, "phase_angle_method", "hilbert") == "konno_mead":
            phase_angle_deg, phase_coherence = _compute_phase_angle_konno_mead(
                thor_win, abd_win, analysis_fs,
            )
        else:
            phase_angle_deg, phase_coherence = _compute_phase_angle(
                thor_win, abd_win, analysis_fs,
            )

        # Paradoxical breathing flag: |phase_angle| > 90° AND
        # phase_coherence > 0.5.  The coherence gate (Batch BB) was
        # added because for noisy windows the broadband-Hilbert phase
        # wraps near ±180° and produces false positives -- the
        # circular mean is unstable when the phase difference itself
        # is uniformly distributed.  For the Konno-Mead option this
        # field is also a circular phase-consistency measure, not the
        # linearity of the Lissajous plot: a stable anti-phase signal
        # is necessarily non-synchronous but should have high phase
        # consistency.  This remains a screening-level flag.
        paradoxical = (
            np.isfinite(phase_angle_deg)
            and abs(phase_angle_deg) > 90.0
            and np.isfinite(phase_coherence)
            and phase_coherence > 0.5
        )

        # Compartmental contributions: RMS ratio
        thor_rms = float(np.sqrt(np.mean(thor_win ** 2)))
        abd_rms = float(np.sqrt(np.mean(abd_win ** 2)))
        total_rms = thor_rms + abd_rms

        if total_rms > 1e-15:
            thorax_frac = thor_rms / total_rms
            abdomen_frac = abd_rms / total_rms
        else:
            thorax_frac = np.nan
            abdomen_frac = np.nan

        phase_records.append(DualRIPPhaseRecord(
            window_index=win_idx,
            time_start_sec=time_start,
            time_end_sec=time_end,
            phase_angle_deg=phase_angle_deg,
            phase_coherence=phase_coherence,
            paradoxical=paradoxical,
            thorax_contribution_frac=thorax_frac,
            abdomen_contribution_frac=abdomen_frac,
        ))

    if any(r.paradoxical for r in phase_records):
        n_para = sum(1 for r in phase_records if r.paradoxical)
        warnings_list.append(
            f"Paradoxical breathing detected in {n_para}/{len(phase_records)} "
            f"windows (thoracoabdominal phase angle > 90 degrees)."
        )

    return phase_records, cleaned_thorax, cleaned_abdomen


def _compute_phase_angle(
    thorax: np.ndarray,
    abdomen: np.ndarray,
    fs: float,
) -> tuple[float, float]:
    """Compute phase angle between thorax and abdomen using Hilbert transform.

    NOTE: This is the broadband Hilbert-derived instantaneous phase
    difference, NOT the Konno-Mead Lissajous phase angle.  For
    non-sinusoidal waveforms (including respiratory waveforms with harmonics) the
    two estimators diverge.  See Konno & Mead 1967; Sackner et al.;
    Motamedi-Fakhr 2017.  The output is useful for detecting gross
    synchrony / paradoxical breathing, not for absolute thoraco-
    abdominal asynchrony metrics.

    Returns
    -------
    phase_angle_deg : float
        Mean phase difference in degrees (-180 to 180).  NaN if
        computation fails or if the input is too short.
    coherence : float
        Mean resultant length of the instantaneous phase difference
        (0 to 1, 1 = perfectly synchronous).
    """
    if len(thorax) < 4 or len(abdomen) < 4:
        return np.nan, np.nan

    # Do not wrap scipy/numpy in a bare except — a truly exceptional
    # failure here indicates a bug, not a quality issue.  Let it raise.
    analytic_thor = hilbert(thorax)
    analytic_abd = hilbert(abdomen)

    phase_thor = np.angle(analytic_thor)
    phase_abd = np.angle(analytic_abd)

    # Instantaneous phase difference
    phase_diff = phase_thor - phase_abd

    # Circular mean via unit vector averaging
    unit_vectors = np.exp(1j * phase_diff)
    mean_vector = np.mean(unit_vectors)

    coherence = float(np.abs(mean_vector))
    phase_angle_deg = float(np.degrees(np.angle(mean_vector)))

    if not np.isfinite(phase_angle_deg):
        return np.nan, np.nan
    if not np.isfinite(coherence):
        coherence = np.nan

    return phase_angle_deg, coherence


def _compute_phase_angle_konno_mead(
    thorax: np.ndarray,
    abdomen: np.ndarray,
    fs: float,
) -> tuple[float, float]:
    """Estimate full-range Konno-Mead-style Lissajous phase angle.

    The classical construction plots abdomen horizontally and thorax
    vertically, measures the abdomen-axis separation ``m`` between the
    two crossings at mid-thorax excursion, and divides by the full
    abdomen excursion ``s`` (Konno & Mead 1967): ``sin(phi) = m / s``.
    A bare ``arcsin(m / s)`` is mathematically ambiguous because it
    cannot distinguish ``phi`` from ``180° - phi`` and can therefore
    never report a paradoxical angle above 90 degrees.

    This implementation resolves that ambiguity using the sign of the
    thorax/abdomen correlation (the Lissajous major-axis slope): a
    negative slope selects the 90--180 degree quadrant.  Loop traversal
    direction supplies the sign, with positive values defined as thorax
    leading abdomen.  The two branch intercepts are aggregated by their
    medians across the analysis window, so the geometric ratio is not
    spuriously multiplied by the number of breath cycles.

    ``coherence`` is the mean resultant length of the analytic-signal
    phase difference.  It measures within-window phase consistency,
    not plot linearity: stable 0-degree and 180-degree relationships
    both have coherence near 1 under this definition. This estimator assumes a
    reasonably periodic, preprocessed respiratory waveform.  Its output
    is an unvalidated research-preview algorithm output, not a screening
    test or clinical diagnosis.

    Parameters
    ----------
    thorax, abdomen : np.ndarray
        Thorax and abdomen window signals (post-bandpass).  Must be
        the same length.
    fs : float
        Sampling rate (Hz) of both signals.  Retained for API symmetry;
        the geometric construction and phase-consistency statistic do
        not depend explicitly on the sample interval.

    Returns
    -------
    phase_angle_deg : float
        Quadrant-resolved phase angle in degrees, range [-180, 180].
        NaN when amplitudes or loop crossings are inadequate.
    coherence : float
        Circular phase consistency in [0, 1].  NaN on degenerate input.
    """
    # fs intentionally unused: these statistics are sample-rate invariant.
    del fs
    if len(thorax) < 8 or len(abdomen) < 8 or len(thorax) != len(abdomen):
        return np.nan, np.nan

    thor = np.asarray(thorax, dtype=np.float64)
    abd = np.asarray(abdomen, dtype=np.float64)
    if not np.all(np.isfinite(thor)) or not np.all(np.isfinite(abd)):
        return np.nan, np.nan

    # Detrend (remove DC) so the loop is centred at the origin.
    thor = thor - np.mean(thor)
    abd = abd - np.mean(abd)

    thor_amp = float(np.ptp(thor))
    abd_amp = float(np.ptp(abd))
    if thor_amp < 1e-12 or abd_amp < 1e-12:
        return np.nan, np.nan

    # Interpolate abdomen values where the thorax trace crosses its
    # mid-excursion level.  The half-open inequalities ensure that a
    # crossing which lands exactly on a sample is counted only once.
    thor_mid = 0.5 * (float(np.min(thor)) + float(np.max(thor)))
    upward_abd: list[float] = []
    downward_abd: list[float] = []
    for idx in range(thor.size - 1):
        thor_0 = float(thor[idx])
        thor_1 = float(thor[idx + 1])
        delta_thor = thor_1 - thor_0
        if delta_thor > 0.0 and thor_0 <= thor_mid < thor_1:
            fraction = (thor_mid - thor_0) / delta_thor
            upward_abd.append(
                float(abd[idx] + fraction * (abd[idx + 1] - abd[idx]))
            )
        elif delta_thor < 0.0 and thor_0 >= thor_mid > thor_1:
            fraction = (thor_mid - thor_0) / delta_thor
            downward_abd.append(
                float(abd[idx] + fraction * (abd[idx + 1] - abd[idx]))
            )

    if not upward_abd or not downward_abd:
        return np.nan, np.nan

    # For thor(t) = sin(wt + phi), abd(t) = sin(wt), the downward
    # minus upward branch separation has sign(sin(phi)).  Thus its
    # sign is also the loop traversal direction under the documented
    # convention that positive phi means thorax leads abdomen.
    signed_sine = (
        float(np.median(downward_abd)) - float(np.median(upward_abd))
    ) / abd_amp
    signed_sine = float(np.clip(signed_sine, -1.0, 1.0))
    acute_angle = float(np.degrees(np.arcsin(abs(signed_sine))))

    # The sign of correlation distinguishes the positive-slope
    # (0--90 degree) and negative-slope (90--180 degree) ellipses.
    norm_product = float(np.sqrt(np.sum(thor ** 2) * np.sum(abd ** 2)))
    if norm_product < 1e-15:
        return np.nan, np.nan
    correlation = float(np.clip(np.sum(thor * abd) / norm_product, -1.0, 1.0))
    magnitude = 180.0 - acute_angle if correlation < 0.0 else acute_angle

    # At exact synchrony or anti-phase, loop traversal has no defined
    # direction.  Return the conventional non-negative endpoint.
    if abs(signed_sine) <= 1e-12:
        phase_angle_deg = 180.0 if correlation < 0.0 else 0.0
    else:
        phase_angle_deg = float(np.copysign(magnitude, signed_sine))

    # Phase-locking value (mean resultant length).  Unlike regression
    # R², this remains high for a stable 90--180 degree relationship.
    analytic_cross = hilbert(thor) * np.conj(hilbert(abd))
    cross_magnitude = np.abs(analytic_cross)
    max_cross = float(np.max(cross_magnitude))
    valid_phase = cross_magnitude > max_cross * 1e-12
    if max_cross <= 0.0 or not np.any(valid_phase):
        coherence = np.nan
    else:
        phase_vectors = (
            analytic_cross[valid_phase] / cross_magnitude[valid_phase]
        )
        coherence = float(np.clip(np.abs(np.mean(phase_vectors)), 0.0, 1.0))

    return phase_angle_deg, coherence


def _run_calibration(
    cleaned: np.ndarray,
    detection,
    fs: float,
    cfg: RespBeltConfig,
    reference_signal: np.ndarray,
    window_records: List[WindowRecord],
    warnings_list: List[str],
    *,
    signal_for_depth: Optional[np.ndarray] = None,
) -> tuple[CalibrationStatus, Optional[CalibrationModel]]:
    """Fit and apply a calibration model.

    Uses per-breath belt excursion amplitudes paired with per-breath
    reference excursions (``ref[peak] - ref[preceding_trough]``) so the
    two sides are the same physical quantity (tidal-volume excursion).
    Pairing ``ref[peak]`` (an instantaneous sample) with belt excursion
    (peak-minus-trough) is dimensionally wrong and produces a
    mis-scaled/mis-offset slope; that was the historical bug.

    When ``signal_for_depth`` is provided (Batch K opt-in), belt
    amplitudes are sampled from it so the calibration is fit in the
    same amplitude space the model is later applied to (window
    ``depth_rel`` is computed from ``cleaned_for_depth``).  Fitting in
    the rate-band space and applying to the depth-band space was a
    separate historical bug.

    Returns
    -------
    status : CalibrationStatus
    model : CalibrationModel or None
    """
    peaks = detection.peak_indices
    troughs = detection.trough_indices

    if peaks.size < 5 or troughs.size < 5:
        warnings_list.append(
            "Too few detected breaths for calibration fitting "
            f"({peaks.size} peaks, {troughs.size} troughs).  "
            "Calibration skipped."
        )
        return CalibrationStatus.FAILED, None

    # Compute belt breath amplitudes.  Use the depth-band companion
    # signal when available so fit-space matches apply-space.
    depth_result = estimate_breath_depths(
        cleaned, peaks, troughs, fs, cfg,
        signal_for_amplitude=signal_for_depth,
    )
    belt_amps = depth_result.amplitudes
    valid = depth_result.valid_mask

    if valid.sum() < 10:
        warnings_list.append(
            f"Only {int(valid.sum())} valid breath amplitudes for "
            f"calibration (need >= 10).  Calibration skipped."
        )
        return CalibrationStatus.FAILED, None

    # Pair belt excursion with reference excursion at each breath.
    # estimate_breath_depths skips unpaired peaks (no preceding trough);
    # peak_indices_used / trough_indices_used carry the surviving pair.
    ref = np.asarray(reference_signal, dtype=np.float64).ravel()
    used_peaks = depth_result.peak_indices_used
    used_troughs = depth_result.trough_indices_used

    ref_values = []
    belt_values = []
    for i, pk in enumerate(used_peaks):
        if not valid[i]:
            continue
        tr = int(used_troughs[i]) if i < len(used_troughs) else -1
        if 0 <= tr < len(ref) and 0 <= pk < len(ref):
            ref_excursion = float(ref[pk] - ref[tr])
            if (
                np.isfinite(ref_excursion)
                and np.isfinite(belt_amps[i])
                and ref_excursion > 0
            ):
                ref_values.append(ref_excursion)
                belt_values.append(belt_amps[i])

    if len(belt_values) < 10:
        warnings_list.append(
            f"Only {len(belt_values)} paired belt-reference samples for "
            f"calibration (need >= 10).  Calibration skipped."
        )
        return CalibrationStatus.FAILED, None

    belt_arr = np.array(belt_values, dtype=np.float64)
    ref_arr = np.array(ref_values, dtype=np.float64)

    model = fit_calibration(belt_arr, ref_arr, min_samples=10)

    if model.status == CalibrationStatus.CALIBRATED:
        # Apply calibration to window depth values
        for wr in window_records:
            if np.isfinite(wr.depth_rel):
                wr.depth_rel = float(apply_calibration(
                    np.array([wr.depth_rel]), model,
                )[0])

        warnings_list.append(
            f"Calibration applied: slope={model.slope:.4f}, "
            f"intercept={model.intercept:.4f}, R²={model.r_squared:.3f} "
            f"({model.n_calibration_samples} samples)."
        )
        return CalibrationStatus.CALIBRATED, model
    else:
        warnings_list.append(
            f"Calibration fitting failed "
            f"({model.n_calibration_samples} usable samples).  "
            f"Outputs remain in relative units."
        )
        return CalibrationStatus.FAILED, model


# ---------------------------------------------------------------------------
# High-level convenience function
# ---------------------------------------------------------------------------


def process_resp_belt(
    signal: np.ndarray,
    fs: float,
    belt_kind: str = "unknown",
    sensor_type: str = "single_belt",
    location: str = "unknown",
    mode: str = "general",
    config: Optional[RespBeltConfig] = None,
    thorax_signal: Optional[np.ndarray] = None,
    abdomen_signal: Optional[np.ndarray] = None,
    reference_signal: Optional[np.ndarray] = None,
    return_breath_table: Optional[bool] = None,
    return_window_table: Optional[bool] = None,
    return_diagnostics: Optional[bool] = None,
) -> RespBeltResult:
    """High-level one-call API for respiratory belt processing.

    Builds a configuration from the provided parameters (or uses the
    given *config*), constructs a :class:`RespiratoryBeltProcessor`,
    and runs the full pipeline.

    Parameters
    ----------
    signal : np.ndarray
        Primary 1-D respiratory belt signal.
    fs : float
        Sampling rate (Hz).
    belt_kind : str
        Sensor technology: ``"rip"``, ``"piezo"``, ``"pvdf"``, or
        ``"unknown"``.
    sensor_type : str
        Sensor arrangement: ``"single_belt"`` or ``"dual_rip"``.
    location : str
        Belt placement: ``"abdomen"``, ``"thorax"``, ``"sum"``, or
        ``"unknown"``.
    mode : str
        Analysis context: ``"general"``, ``"rest"``, ``"sleep"``,
        ``"speech"``, or ``"ambulatory"``.
    config : RespBeltConfig, optional
        Pre-built configuration.  If provided, *belt_kind*, *sensor_type*,
        *location*, and *mode* are ignored.
    thorax_signal : np.ndarray, optional
        Thorax channel for dual-RIP analysis.
    abdomen_signal : np.ndarray, optional
        Abdomen channel for dual-RIP analysis.
    reference_signal : np.ndarray, optional
        Reference volume signal for calibration.
    return_breath_table : bool, optional
        Include per-breath table in the result.  Leave ``None`` to follow
        *config* when one is supplied; True when it is not.
    return_window_table : bool, optional
        Include per-window table in the result.  Same precedence as
        *return_breath_table*.
    return_diagnostics : bool, optional
        Attach intermediate arrays for debugging.  Same precedence as
        *return_breath_table*.

    Returns
    -------
    RespBeltResult
        Full structured result.

    Raises
    ------
    TypeError
        If *signal* is None.
    ValueError
        If inputs are incompatible with the configuration.

    Examples
    --------
    >>> import numpy as np
    >>> fs = 50.0
    >>> t = np.arange(0, 120, 1.0 / fs)
    >>> signal = np.sin(2 * np.pi * 0.25 * t)  # 15 bpm
    >>> result = process_resp_belt(signal, fs, belt_kind="rip", mode="rest")
    >>> print(f"RR = {result.summary_rr_bpm:.1f} bpm")
    """
    if config is None:
        # Determine if calibration should be enabled
        calibration_enabled = reference_signal is not None

        overrides = {
            "return_breath_table": True if return_breath_table is None else return_breath_table,
            "return_window_table": True if return_window_table is None else return_window_table,
            "return_diagnostics": True if return_diagnostics is None else return_diagnostics,
            "calibration_enabled": calibration_enabled,
        }

        # Enable RVT computation for richer output
        overrides["compute_rvt"] = True

        config = make_config(
            belt_kind=belt_kind,
            mode=mode,
            sensor_layout=sensor_type,
            location=location,
            overrides=overrides,
        )
    else:
        # Honour explicitly-passed output flags, but never the keyword
        # defaults -- those used to silently re-enable tables/diagnostics
        # a caller had turned off.  Copy first so the caller's config
        # object is not modified for its subsequent uses.
        config = copy.deepcopy(config)
        if return_breath_table is not None:
            config.return_breath_table = return_breath_table
        if return_window_table is not None:
            config.return_window_table = return_window_table
        if return_diagnostics is not None:
            config.return_diagnostics = return_diagnostics

    processor = RespiratoryBeltProcessor(config)
    return processor.process(
        signal,
        fs,
        thorax_signal=thorax_signal,
        abdomen_signal=abdomen_signal,
        reference_signal=reference_signal,
    )
