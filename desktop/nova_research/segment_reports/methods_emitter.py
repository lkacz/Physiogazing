"""
Auto-generated methods paragraph for journal manuscripts.

Produces a provenance-aware draft description of the configured processing
pipeline, parameter values, and literature citations for a given analysis.
Researchers must review the draft together with per-recording branch
provenance and verification warnings before manuscript use.

**Design principle**: configurable numeric parameters are read from the
provided config/provenance objects and fixed algorithm constants are imported
from the processing modules.  Runtime fallbacks and missing provenance remain
explicit verification concerns; text generation alone does not prove complete
correspondence with execution.

**Style**: APA "we" form throughout.

Usage::

    from nova_research.segment_reports.methods_emitter import (
        generate_full_methods_snippet,
    )

    text = generate_full_methods_snippet(
        qc_config=config,
        tier1_config=tier1_cfg,
        signal_aliases=["sbp", "dbp", "hr", "ibi"],
        signal_categories={"ECG_RAW", "RESPIRATORY"},
        segment_defs=segment_defs,
        device_manufacturer="Finapres Medical Systems",
        device_model="NOVA",
    )
"""

from __future__ import annotations

import math
import logging
from typing import Any, Sequence

from nova_research.config import QCConfig
from nova_research.pipeline_constants import (
    CO_MIN_LPM, CO_MAX_LPM,
    SVR_MIN, SVR_MAX,
    BP_CROSS_CHANNEL_TOLERANCE_MMHG,
    ECTOPIC_ROLLING_WINDOW, ECTOPIC_MIN_PERIODS,
    RESP_SUSPECT_THRESHOLD,
    PPG_DICROTIC_NOTCH_SEC, PPG_POLARITY_FACTOR,
    WELCH_NPERSEG, WELCH_NOVERLAP, FS_RESAMPLE_HZ,
    FREQ_CAUTION_DURATION_SEC,
    PRV_VLF_BAND_HZ, BPV_VLF_BAND_HZ, LF_BAND_HZ,
    HF_BAND_HZ, BPV_HF_BAND_HZ,
    SPECTRAL_MIN_COVERAGE_PCT, SPECTRAL_MAX_INTERPOLATION_GAP_SEC,
    PRV_ENTROPY_MIN_INTERVALS,
    DFA_ALPHA1_MIN, DFA_ALPHA1_MAX,
    DFA_ALPHA2_MIN, DFA_ALPHA2_MAX,
)
from nova_research.segmenting.contracts import SegmentDef
from nova_research.segment_reports.report_utils import LITERATURE_REFERENCES
from nova_research.segment_reports.signal_context import (
    applicable_qc_evidence_steps,
    categorise_signal_aliases,
    is_finapres_device,
    is_finapres_format,
)
from nova_research.segment_reports.tier1_ranges import (
    collect_channel_ecg_overrides,
    collect_tier1_ibi_ranges,
    format_ibi_range_ms,
)

_TIER1_METHOD_CATEGORIES = {
    "ECG_RAW",
    "RESPIRATORY",
    "PPG",
    "ACCELEROMETRY",
    "GYROSCOPY",
    "LIGHT",
}

logger = logging.getLogger(__name__)
_T1_FALLBACK_WARNED: set[tuple[str, str, str]] = set()


# ── Signal grouping helpers ──────────────────────────────────────────

def _english_list(items: Sequence[str], conjunction: str = "and") -> str:
    """Join items into an English list with Oxford comma."""
    items = list(items)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conjunction} {items[1]}"
    return ", ".join(items[:-1]) + f", {conjunction} {items[-1]}"


_ALIAS_DISPLAY = {
    "sbp": "systolic blood pressure (SBP)",
    "dbp": "diastolic blood pressure (DBP)",
    "map": "mean arterial pressure (MAP)",
    "sbp_finger": "finger systolic blood pressure",
    "dbp_finger": "finger diastolic blood pressure",
    "map_finger": "finger mean arterial pressure",
    "sbp_arm": "arm-cuff systolic blood pressure",
    "dbp_arm": "arm-cuff diastolic blood pressure",
    "map_arm": "arm-cuff mean arterial pressure",
    "hr": "heart rate (HR)",
    "hr_arm": "arm-cuff heart rate",
    "ibi": "inter-beat interval (IBI)",
    "sv": "stroke volume (SV)",
    "co": "cardiac output (CO)",
    "ci": "cardiac index (CI)",
    "svr": "systemic vascular resistance (SVR)",
    "svri": "SVR index (SVRI)",
    "lvet": "left ventricular ejection time (LVET)",
    "dpdt": "dP/dt",
    "brs": "baroreflex sensitivity (BRS)",
}


def _display_alias(alias: str) -> str:
    return _ALIAS_DISPLAY.get(alias.lower(), alias.upper())


# ── Citation helpers ─────────────────────────────────────────────────

_CITATION_MAP: dict[str, str] = {}
for _tag, _full in LITERATURE_REFERENCES:
    _CITATION_MAP[_tag] = _tag


def _cite(tag: str) -> str:
    """Return an inline citation like (Li et al., 2009)."""
    _SHORT = {
        "Li2009": "Li et al., 2009",
        "TaskForce1996": "Task Force, 1996",
        "Maestri2005": "Maestri et al., 2005",
        "Mena2005": "Mena et al., 2005",
        "Brennan2001": "Brennan et al., 2001",
        "Richman2000": "Richman & Moorman, 2000",
        "Yentes2013": "Yentes et al., 2013",
        "StaussRarick2011": "Stauss & Rarick, 2011",
        "Lipponen2019": "Lipponen & Tarvainen, 2019",
        "Shaffer2017": "Shaffer & Ginsberg, 2017",
        "Schaefer2013": "Schäfer & Vagedes, 2013",
        "Tarvainen2002": "Tarvainen et al., 2002",
        "Schwert1989": "Schwert, 1989",
        "PolitisRomano1992": "Politis & Romano, 1992",
        "Makowski2021": "Makowski et al., 2021",
        "Khodadad2018": "Khodadad et al., 2018",
        "Elgendi2013": "Elgendi et al., 2013",
        "Birn2006": "Birn et al., 2006",
        "MacIntyre2023": "MacIntyre & Werner, 2023",
        "Cherniack1981": "Cherniack et al., 1981",
        "Vlemincx2013": "Vlemincx et al., 2013",
        "Gorgolewski2016": "Gorgolewski et al., 2016",
        "JeuneBEP029": "Jeung et al., 2024",
    }
    return f"({_SHORT.get(tag, tag)})"


# ── Config helpers ──────────────────────────────────────────────────

def _warn_tier1_default(section: str, field: str, reason: str) -> None:
    key = (section, field, reason)
    if key in _T1_FALLBACK_WARNED:
        return
    _T1_FALLBACK_WARNED.add(key)
    logger.warning(
        "Methods text used default Tier 1 parameter for %s.%s because %s.",
        section,
        field,
        reason,
    )


def _t1(config: Any, section: str, field: str, default: Any) -> Any:
    """Read a Tier1Config field and warn if methods text needs a default."""
    if config is None:
        _warn_tier1_default(section, field, "tier1_config is unavailable")
        return default
    sub = getattr(config, section, None)
    if sub is None:
        _warn_tier1_default(
            section,
            field,
            f"section {section!r} is unavailable",
        )
        return default
    if not hasattr(sub, field):
        _warn_tier1_default(
            section,
            field,
            f"field {field!r} is unavailable",
        )
        return default
    return getattr(sub, field)


def _tier1_config_from_report(
    tier1_settings_report: dict[str, Any] | None,
) -> Any | None:
    """Return the study-default Tier 1 config embedded in an export report."""
    if not isinstance(tier1_settings_report, dict):
        return None
    payload = tier1_settings_report.get("study_default")
    if not isinstance(payload, dict):
        return None
    try:
        from nova_research.tier1_config import Tier1Config
        return Tier1Config.from_dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "Could not load Tier 1 configuration embedded in methods report: %s",
            exc,
        )
        return None


# ── Public API ───────────────────────────────────────────────────────


def _format_tier1_ibi_ranges(
    *,
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
) -> str:
    ranges = collect_tier1_ibi_ranges(
        tier1_config=tier1_config,
        tier1_settings_report=tier1_settings_report,
    )
    return _english_list([format_ibi_range_ms(ibi_range) for ibi_range in ranges])


def generate_methods_paragraph(
    *,
    qc_config: QCConfig,
    signal_aliases: Sequence[str],
    segment_defs: Sequence[SegmentDef],
    tier1_config: Any | None = None,
    signal_categories: set[str] | None = None,
    stats_computed: set[str] | None = None,
    software_versions: dict[str, str] | None = None,
    config_hash: str | None = None,
    device_manufacturer: str = "",
    device_model: str = "",
    device_format: str = "",
    n_participants: int = 0,
    n_sessions: int = 0,
    n_recordings: int = 0,
    bids_version: str = "1.11.1",
    has_derivatives: bool = True,
    default_detection_settings: dict[str, Any] | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
    segment_config: Any | None = None,
    segment_results_computed: bool = True,
) -> str:
    """Generate a comprehensive Methods + Data Records draft in APA form.

    The returned text is structured with Markdown headings so the
    researcher can adapt relevant parts after reviewing runtime provenance
    and verification warnings. Configurable values are read from the supplied
    config/provenance objects.
    """
    _T1_FALLBACK_WARNED.clear()
    sections: list[str] = []

    # ── Section 1: Data Acquisition ─────────────────────────────────
    sections.append(_emit_data_acquisition(
        signal_aliases, device_manufacturer, device_model,
    ))

    # ── Section 2: Tier 1 Raw Signal Processing ─────────────────────
    effective_tier1_config = (
        tier1_config
        if tier1_config is not None
        else _tier1_config_from_report(tier1_settings_report)
    )
    t1 = _emit_tier1(
        effective_tier1_config,
        signal_categories,
        tier1_settings_report=tier1_settings_report,
    )
    if t1:
        sections.append(t1)

    # ── Section 2b: Per-Recording Tier 1 Settings Provenance ───────
    t1_prov = _emit_tier1_provenance(tier1_settings_report)
    if t1_prov:
        sections.append(t1_prov)

    # ── Section 3: Beat-Level Artifact Detection ─────────────────────
    det = _emit_detection(default_detection_settings)
    if det:
        sections.append(det)

    # ── Section 4: Quality Control ──────────────────────────────────
    sections.append(_emit_qc(
        qc_config,
        signal_aliases=signal_aliases,
        device_manufacturer=device_manufacturer,
        device_format=device_format,
        tier1_config=effective_tier1_config,
        tier1_settings_report=tier1_settings_report,
    ))

    # ── Section 5: Artifact Interpolation ───────────────────────────
    sections.append(_emit_imputation(qc_config, default_detection_settings))

    # ── Section 5: Segmentation ─────────────────────────────────────
    sections.append(_emit_segmentation(
        segment_defs,
        segment_results_computed=segment_results_computed,
    ))

    # ── Section 6: Statistical Analyses ─────────────────────────────
    stats = _emit_statistics(
        categorise_signal_aliases(signal_aliases),
        stats_computed,
        tier1_config=effective_tier1_config,
        tier1_settings_report=tier1_settings_report,
        segment_config=segment_config,
    )
    if stats:
        sections.append(stats)

    # ── Section 7: Data Records (BIDS) ──────────────────────────────
    sections.append(_emit_data_records(
        n_participants, n_sessions, n_recordings,
        signal_categories, bids_version, has_derivatives,
    ))

    # ── Section 8: Software & Reproducibility ───────────────────────
    sections.append(_emit_reproducibility(
        software_versions, config_hash,
    ))

    return "\n\n".join(s for s in sections if s)


# ── Section emitters (private) ──────────────────────────────────────


def _emit_data_acquisition(
    signal_aliases: Sequence[str],
    manufacturer: str,
    model: str,
) -> str:
    all_display = [_display_alias(a) for a in signal_aliases]
    if manufacturer and model:
        device = f"the {model} system ({manufacturer})"
    elif manufacturer:
        device = f"a {manufacturer} device"
    elif model:
        device = f"the {model} system"
    else:
        device = "a continuous physiological monitoring system"
    return (
        "## Data Acquisition\n\n"
        f"We obtained continuous beat-to-beat physiological recordings "
        f"using {device}. "
        f"We extracted the following signals: {_english_list(all_display)}. "
        f"We analysed each signal on its native time axis without "
        f"cross-signal resampling; no cross-channel sample synchrony is "
        f"implied beyond the recorded timebase metadata."
    )


def _emit_tier1(
    cfg: Any | None,
    signal_categories: set[str] | None,
    *,
    tier1_settings_report: dict[str, Any] | None = None,
) -> str:
    cats = {c.upper() for c in (signal_categories or set())}
    if cfg is None and not cats:
        return ""
    if not (cats & _TIER1_METHOD_CATEGORIES):
        return ""
    parts: list[str] = []

    # ── Signal quality assessment (always present if Tier 1 ran) ────
    sq_window = _t1(cfg, "signal_quality", "snr_window_sec", 10.0)
    sq_min = _t1(cfg, "signal_quality", "min_snr_db", 10.0)
    sq_marginal = _t1(cfg, "signal_quality", "marginal_snr_db", 15.0)
    sq_sat = _t1(cfg, "signal_quality", "saturation_threshold_pct", 99.5)
    sq_bw = _t1(cfg, "signal_quality", "baseline_wander_max_mv", 0.5)
    sq_lo = _t1(cfg, "signal_quality", "lead_off_min_amplitude_mv", 0.05)
    sq_fl = _t1(cfg, "signal_quality", "flatline_max_sec", 0.5)

    # Per-type SNR overrides
    resp_min = _t1(cfg, "signal_quality", "resp_min_snr_db", None)
    resp_marg = _t1(cfg, "signal_quality", "resp_marginal_snr_db", None)
    ppg_min = _t1(cfg, "signal_quality", "ppg_min_snr_db", None)
    ppg_marg = _t1(cfg, "signal_quality", "ppg_marginal_snr_db", None)

    # Build per-type override sentence
    overrides: list[str] = []
    if resp_min is not None or resp_marg is not None:
        eff_min = resp_min if resp_min is not None else sq_min
        eff_marg = resp_marg if resp_marg is not None else sq_marginal
        overrides.append(
            f"respiratory ({eff_min}/{eff_marg} dB)"
        )
    if ppg_min is not None or ppg_marg is not None:
        eff_min = ppg_min if ppg_min is not None else sq_min
        eff_marg = ppg_marg if ppg_marg is not None else sq_marginal
        overrides.append(
            f"PPG ({eff_min}/{eff_marg} dB)"
        )
    override_str = ""
    if overrides:
        override_str = (
            f" Signal-type-specific SNR thresholds (bad/marginal) were "
            f"applied for {_english_list(overrides)}, reflecting the "
            f"different spectral profiles of these modalities."
        )

    parts.append(
        f"Prior to beat-level analysis, we applied automated Tier 1 "
        f"signal processing to all raw continuous waveforms. "
        f"We assessed signal quality per channel in non-overlapping "
        f"{sq_window}-s windows. Per-window signal-to-noise ratio (SNR) "
        f"was estimated by comparing total signal variance to high-frequency "
        f"residual variance after low-pass filtering. "
        f"We classified windows as good (SNR \u2265 {sq_marginal} dB), "
        f"marginal ({sq_min}\u2013{sq_marginal} dB), or bad "
        f"(< {sq_min} dB).{override_str} We additionally detected ADC saturation "
        f"(samples within the top or bottom {100 - sq_sat:.1f}% of the "
        f"per-window range), baseline wander exceeding {sq_bw} mV, "
        f"lead-off (signal amplitude < {sq_lo} mV), and flat-line "
        f"segments (\u2265 {sq_fl} s of identical consecutive samples). "
        f"These ratings describe waveform quality. Peak detection can still "
        f"run on a channel rated bad. Review detector flags and retained "
        f"interval coverage separately."
    )

    # ── ECG ─────────────────────────────────────────────────────────
    if "ECG_RAW" in cats:
        bp_low = _t1(cfg, "ecg", "bandpass_low_hz", 0.5)
        method = _t1(cfg, "ecg", "peak_method", "neurokit")
        notch_on = _t1(cfg, "ecg", "powerline_notch", True)
        notch_freq = _t1(cfg, "ecg", "powerline_freq_hz", 50.0)
        min_rr = _t1(cfg, "ecg", "min_rr_ms", 300.0)
        max_rr = _t1(cfg, "ecg", "max_rr_ms", 2000.0)
        ectopic = _t1(cfg, "ecg", "ectopic_threshold", 0.20)

        competition = ""
        if method == "neurokit":
            cleaning = (
                f"nk.ecg_clean with method='neurokit' and {notch_freq:g}-Hz powerline filtering"
                if notch_on else "nk.signal_filter with powerline filtering disabled"
            )
            cleaning_sentence = (
                f"We used NeuroKit2 {_cite('Makowski2021')} {cleaning} "
                f"(0.5-Hz high-pass Butterworth)."
            )
            competition = (
                "The NeuroKit path also checked strong QRS candidates inside prolonged "
                "intervals. A recurrence rule compared local voltage swing and slope "
                "to relocate early triggers to stronger deflections and remove weak "
                "intermediate candidates. These heuristic corrections require review. "
            )
        else:
            cleaning_sentence = (
                f"We passed raw ECG waveforms (with NaN gaps linearly "
                f"interpolated) directly to NeuroKit2 "
                f"{_cite('Makowski2021')} nk.ecg_peaks with "
                f"method='{method}' without additional Physiogazing prefiltering."
            )

        parts.append(
            f"{cleaning_sentence} "
            f"We detected R-peaks with the NeuroKit2 library, "
            f"algorithm \u201c{method}\u201d. "
            f"We initially guarded the recording edges for one period at {bp_low:g} Hz "
            f"up to a quarter of the recording. Physiogazing refined candidate locations "
            f"on raw waveform extrema and searched for missed QRS complexes in gaps, "
            f"including at the edges. {competition}"
            f"We computed inter-beat intervals (IBI, ms) as the time "
            f"difference between consecutive R-peaks, and instantaneous "
            f"heart rate (HR, bpm) as 60\u2009000 / IBI. "
            f"Beat labels comprised normal (N), possible ectopy (E), artifact (A) "
            f"and interval restart (S). Artifact checks included low raw prominence, "
            f"intervals crossing invalid samples and IBIs outside the "
            f"{min_rr:.0f}\u2013{max_rr:.0f}-ms physiologic "
            f"range (corresponding to {60000/max_rr:.0f}\u2013"
            f"{60000/min_rr:.0f} bpm). Ectopic beats were those "
            f"not flagged as artifact but whose IBI deviated by more "
            f"than {ectopic*100:.0f}% from the rolling median IBI "
            f"(centered window of up to {ECTOPIC_ROLLING_WINDOW} beats, minimum {ECTOPIC_MIN_PERIODS}). "
            f"The compensatory-pause heuristic cleared the second ectopic flag "
            f"in a short-then-long pair. Derived IBI and HR series excluded both "
            f"intervals touching any beat labelled A or E."
        )
        channel_overrides = collect_channel_ecg_overrides(
            tier1_config=cfg,
            tier1_settings_report=tier1_settings_report,
        )
        if channel_overrides:
            displayed = channel_overrides[:5]
            more = len(channel_overrides) - len(displayed)
            more_text = f"; and {more} additional channel(s)" if more > 0 else ""
            parts.append(
                "Channel-specific ECG Tier 1 overrides superseded the "
                "study-default ECG settings for affected channels: "
                f"{'; '.join(displayed)}{more_text}."
            )

    # ── Respiratory ─────────────────────────────────────────────────
    if "RESPIRATORY" in cats:
        min_bi = _t1(cfg, "resp", "min_breath_interval_sec", 1.0)
        max_bi = _t1(cfg, "resp", "max_breath_interval_sec", 15.0)
        resp_method = _t1(cfg, "resp", "cleaning_method", "neurokit2_khodadad2018")
        respbelt_enabled = _t1(cfg, "resp", "respbelt_enabled", True)
        sigh_enabled = _t1(cfg, "resp", "sigh_detection_enabled", True)
        sigh_mult = _t1(cfg, "resp", "sigh_multiplier", 2.0)
        sigh_baseline_n = _t1(cfg, "resp", "sigh_baseline_breaths", 10)
        belt_kind = _t1(cfg, "resp", "belt_kind", "unknown")

        if respbelt_enabled:
            from nova_research.tier1_config import RespiratoryProcessingConfig
            from nova_services.tier1_pipeline import _make_respbelt_config

            try:
                # Resolve the same belt and mode presets as the processing path.
                rb = _make_respbelt_config(getattr(cfg, "resp", None) or RespiratoryProcessingConfig())
            except (ValueError, AttributeError) as exc:
                parts.append(
                    f"The requested RespBelt settings could not be resolved ({exc}). "
                    "Check the per-recording processing parameters for the actual detector."
                )
                respbelt_enabled = False

        if respbelt_enabled:
            amp_method = rb.amplitude_method
            analysis_mode = _t1(cfg, "resp", "analysis_mode", "general")
            detection_method = rb.detection_method
            use_depth_signal = _t1(cfg, "resp", "use_separate_depth_signal", False)
            depth_low = _t1(cfg, "resp", "depth_filter_low_hz", 0.0)
            depth_high = _t1(cfg, "resp", "depth_filter_high_hz", 1.5)
            phase_angle_method = _t1(cfg, "resp", "phase_angle_method", "hilbert")
            compute_rvt = _t1(cfg, "resp", "compute_rvt", True)
            hampel_enabled = bool(_t1(cfg, "resp", "hampel_enabled", True))
            hampel_window_sec = _t1(cfg, "resp", "hampel_window_sec", 0.5)
            hampel_threshold = _t1(cfg, "resp", "hampel_threshold", 3.0)
            hampel_sentence = (
                "Hampel spike suppression "
                f"(half-window {hampel_window_sec} s, threshold "
                f"{hampel_threshold} scaled MAD, preprocessing only, not a "
                "user-facing NB/PR/Rh QC gate)"
                if hampel_enabled
                else "Hampel spike suppression disabled"
            )
            if amp_method == "prepost":
                amp_description = (
                    "the mean of peak-to-preceding-trough and "
                    "peak-to-succeeding-trough excursions (prepost variant; "
                    "a distinct relative-excursion estimand)"
                )
            else:
                amp_description = "peak minus the preceding trough (standard variant)"
            if detection_method == "slope_onsets":
                detection_description = (
                    "positive-going first-derivative zero crossings, each "
                    "snapped to a local waveform minimum; the maximum between "
                    "successive onsets supplied the paired peak "
                    f"{_cite('MacIntyre2023')}"
                )
            else:
                detection_description = (
                    "peaks and troughs with minimum spacing and an interquartile "
                    f"prominence fraction of {rb.peak_prominence_fraction:g}. "
                    "The same fraction screened weak secondary peaks against both "
                    "neighbors using filtered prominence and prefilter excursion "
                    "within the maximum cycle duration. This can suppress genuine shallow breaths"
                )
            parts.append(
                f"The study configuration requested the in-tree respbelt "
                f"multi-estimator pipeline for respiratory waveforms "
                f"(belt_kind={belt_kind!r}, "
                f"analysis_mode={analysis_mode!r}). The resolved settings specify "
                f"{hampel_sentence} before a zero-phase Butterworth bandpass "
                f"({rb.filter_low_hz}\u2013{rb.filter_high_hz} Hz, order {rb.filter_order}, SOS form). "
                f"RespBelt identifies breaths using {detection_description}. "
                f"It excludes candidate peaks in constant input runs lasting at least "
                f"{max_bi} s. Per-window respiratory "
                f"rate was computed by fusing "
                f"four estimators: peak-based and trough-based time-domain "
                f"intervals, frequency-domain Welch peak, and cross-correlation "
                f"period.  In SPEECH mode the configured fusion gives additional "
                f"weight to the cross-correlation estimator; this weighting is "
                f"a Physiogazing heuristic without external validation.  Window "
                f"signal quality was "
                f"assessed with a composite SQI plus a template-matching "
                f"index (mean per-breath correlation against a session-local "
                f"mean breath template).  These SQIs are software quality "
                f"heuristics, not validated clinical quality scores.  Per-breath "
                f"amplitude was defined as {amp_description}. **Because a "
                f"single piezoelectric-style belt cannot resolve absolute "
                f"tidal volume, breath amplitude is reported as RELATIVE "
                f"EXCURSION only (not calibrated tidal volume or minute "
                f"ventilation).**  Per-recording branch provenance must be "
                f"consulted because short or failed channels can use a fallback "
                f"detector. The configured cycle bounds were {min_bi}\u2013{max_bi} s. "
                f"Intervals exceeding {max_bi} s receive a long-interval flag."
            )
            # Batch PP: disclose detection method, RVT formula variant,
            # depth-signal path, and dual-RIP phase-angle method when
            # the user's configuration actually activates them.  These
            # choices affect numerical outputs and deserve named
            # citations, not just a processing_params key.
            if detection_method == "slope_onsets":
                parts.append(
                    f"The slope-onset configuration is motivated by published "
                    f"speech-breathing slope analysis {_cite('MacIntyre2023')}, "
                    f"but the cited ten-speaker dual-RIP evaluation does not "
                    f"validate Physiogazing's implementation, parameter defaults, "
                    f"or other belt types."
                )
            if use_depth_signal:
                depth_filter = (
                    f"bandpass {depth_low}\u2013{depth_high} Hz" if depth_low > 0 else f"low-pass {depth_high} Hz"
                )
                parts.append(
                    f"A separate depth-signal preprocessing path "
                    f"({depth_filter}) was "
                    f"configured to extract per-breath amplitude, while "
                    f"breath timing was still derived from the tighter "
                    f"rate-band signal.  This design is intended to reduce "
                    f"filter-induced attenuation of relative excursion; it is "
                    f"not a calibrated volume-recovery method."
                )
            if compute_rvt:
                parts.append(
                    f"Respiratory volume-per-time (RVT) was computed as "
                    f"a SIMPLIFIED Birn 2006 variant: RVT = amplitude / "
                    f"cycle-duration per breath {_cite('Birn2006')}.  The full Birn "
                    f"envelope-smoothing variant is NOT applied; the "
                    f"column label reflects this ('rvt_au_per_sec').  It is "
                    f"not a validated drop-in fMRI nuisance regressor."
                )
            if phase_angle_method == "konno_mead":
                parts.append(
                    f"The configuration selected the experimental "
                    f"'konno_mead' phase estimator.  The current Tier 1 "
                    f"orchestrator does not pair thorax and abdomen channels "
                    f"into the standalone dual-RIP API, so this selection does "
                    f"not establish that a thoracoabdominal phase result was "
                    f"computed."
                )
            if sigh_enabled:
                baseline = rb.sigh_baseline_mode.replace("_", " ")
                parts.append(
                    f"Sigh candidates required local quality of at least {rb.sigh_min_quality} "
                    f"and relative inspiratory excursion of at least {sigh_mult}x the "
                    f"local baseline excursion.  The multiplier was motivated "
                    f"by augmented-breath and sigh literature "
                    f"{_cite('Cherniack1981')} {_cite('Vlemincx2013')}.  The "
                    f"baseline was a {baseline} over "
                    f"the {sigh_baseline_n} most recent valid preceding "
                    f"breaths meeting the quality threshold, excluding flagged candidates. "
                    f"Because each belt was processed separately, "
                    f"these are unvalidated RELATIVE-excursion candidates, not "
                    f"absolute tidal-volume measurements or clinical sigh "
                    f"classifications.  The cited studies do not validate this "
                    f"rolling-baseline classifier."
                )

        if resp_method == "neurokit2_khodadad2018" and not respbelt_enabled:
            # Recommended path: NeuroKit2 Khodadad 2018
            parts.append(
                f"The configured basic detector uses the NeuroKit2 library "
                f"{_cite('Makowski2021')} with the Khodadad 2018 cleaning algorithm "
                f"{_cite('Khodadad2018')} (nk.rsp_clean, method='khodadad2018'), which "
                f"uses library-defined filtering. Physiogazing refines nk.rsp_findpeaks "
                f"locations to a local raw maximum within half the configured "
                f"minimum breath interval ({min_bi} s) on each side. Check per-recording "
                f"provenance for the library version and any SciPy fallback. "
                f"We computed breath-to-breath intervals (s) and instantaneous "
                f"breath rate (breaths/min). "
                f"We annotated each breath as normal (N), suspect (S; interval "
                f"deviating >{RESP_SUSPECT_THRESHOLD*100:.0f}% from the rolling median of up to "
                f"{ECTOPIC_ROLLING_WINDOW} intervals), long (L; >{max_bi} s, potential apnoea), "
                f"or artifact (A; peak within 0.5 s of a missing-data boundary). "
                f"Artifact-annotated intervals were excluded from derived signals."
            )
        elif not respbelt_enabled:
            # Experimental legacy path: scipy bandpass + find_peaks
            bp_low = _t1(cfg, "resp", "bandpass_low_hz", 0.05)
            bp_high = _t1(cfg, "resp", "bandpass_high_hz", 1.0)
            bp_order = _t1(cfg, "resp", "bandpass_order", 4)
            prom = _t1(cfg, "resp", "peak_prominence_fraction", 0.2)
            scale = (
                "interquartile range (full range if the interquartile range is negligible)"
                if _t1(cfg, "resp", "use_iqr_prominence", True) else "full range"
            )
            parts.append(
                f"The experimental SciPy respiratory path requests a "
                f"{bp_low}\u2013{bp_high} Hz Butterworth bandpass (order {bp_order}, SOS form). "
                f"See per-recording parameters for the applied filter. "
                f"We detected breath peaks using scipy.signal.find_peaks with "
                f"a minimum prominence of {prom*100:g}% of the {scale}, with a floor "
                f"of two standard deviations, and a minimum inter-peak distance of {min_bi} s. "
                f"We computed breath-to-breath intervals (s) and instantaneous "
                f"breath rate (breaths/min). "
                f"We annotated each breath as normal (N), suspect (S; "
                f">{RESP_SUSPECT_THRESHOLD*100:.0f}% deviation from rolling median of up to "
                f"{ECTOPIC_ROLLING_WINDOW} intervals), long (L; >{max_bi} s), "
                f"or artifact (A). These experimental results should be interpreted "
                f"with caution."
            )

    # ── PPG ─────────────────────────────────────────────────────────
    if "PPG" in cats:
        min_dist = _t1(cfg, "ppg", "min_peak_distance_sec", 0.25)
        max_dist = _t1(cfg, "ppg", "max_peak_distance_sec", 2.0)
        ect = _t1(cfg, "ppg", "ectopic_threshold", 0.20)
        dicrotic_min = _t1(
            cfg,
            "ppg",
            "dicrotic_notch_min_sec",
            PPG_DICROTIC_NOTCH_SEC,
        )
        max_bpm = 60.0 / min_dist if min_dist > 0 else 240
        ppg_method = _t1(cfg, "ppg", "cleaning_method", "neurokit2_elgendi")

        _ppg_polarity_text = (
            f"We first applied automatic polarity detection by comparing the "
            f"number of positive versus negative peaks in the raw signal; if "
            f"negative peaks outnumbered positive peaks by a factor of "
            f"{PPG_POLARITY_FACTOR} or more, we inverted the waveform. "
        )
        _ppg_annotation_text = (
            f"We computed pulse-to-pulse intervals (PPI, ms) and "
            f"PPG-derived heart rate (HR_PPG, bpm). We annotated each "
            f"pulse as normal (N), ectopic (E; PPI deviating > "
            f"{ect*100:.0f}% from the rolling median), or artifact "
            f"(A; PPI outside {min_dist*1000:.0f}\u2013"
            f"{max_dist*1000:.0f} ms). Both artifact- AND ectopic-"
            f"annotated PPIs were excluded from derived signals as an "
            f"explicit Physiogazing processing rule. The compensatory-"
            f"pause heuristic flags only the ectopic pulse itself when "
            f"a SHORT-then-LONG PPI pair is observed. "
            f"PPG pulse intervals and PRV are not assumed interchangeable "
            f"with ECG RR intervals or HRV: agreement and bias depend on "
            f"sensor, site, motion, algorithm, population, and protocol "
            f"{_cite('Schaefer2013')}. The derived rate is therefore labelled "
            f"HR_PPG."
        )

        if ppg_method == "neurokit2_elgendi":
            parts.append(
                f"We processed photoplethysmography (PPG) waveforms using the "
                f"NeuroKit2 library {_cite('Makowski2021')} with the Elgendi 2013 "
                f"algorithm {_cite('Elgendi2013')} (nk.ppg_clean + nk.ppg_findpeaks, "
                f"method='elgendi'). "
                + _ppg_polarity_text +
                f"NeuroKit2's Elgendi path applies a second-order 0.5\u20138 Hz "
                f"Butterworth bandpass and an event-related moving-average peak "
                f"detector with a minimum-delay rule. Below 50 Hz we linearly "
                f"interpolated the cleaned PPG to at least 100 Hz for peak "
                f"search when waveform quality was good or the peak normalized "
                f"autocorrelation at configured pulse lags reached 0.5. We "
                f"mapped detected positions back to native samples. Otherwise "
                f"we searched the cleaned native samples. We additionally enforced "
                f"the configured minimum inter-peak distance of "
                f"{min_dist} s (\u2264 {max_bpm:.0f} bpm) and refined each peak to the "
                f"nearest local maximum in the raw signal within the smaller of "
                f"\u00b1120 ms or half that minimum distance. "
                + _ppg_annotation_text
            )
        else:
            # scipy legacy path
            bp_low = _t1(cfg, "ppg", "bandpass_low_hz", 0.5)
            bp_high = _t1(cfg, "ppg", "bandpass_high_hz", 5.0)
            bp_order = _t1(cfg, "ppg", "bandpass_order", 4)
            prom = _t1(cfg, "ppg", "peak_prominence_fraction", 0.2)
            parts.append(
                f"\u26a0 Experimental: PPG waveforms were processed with a custom "
                f"scipy legacy pipeline rather than the software-default NeuroKit2 path. "
                + _ppg_polarity_text +
                f"We bandpass-filtered at {bp_low}\u2013{bp_high} Hz "
                f"({bp_order}th-order Butterworth, SOS form). "
                f"We detected all candidate peaks with a minimum prominence of "
                f"{prom*100:.0f}% of the filtered signal range, applied dicrotic notch "
                f"rejection (merging peaks <{dicrotic_min*1000:.0f} ms apart), and "
                f"enforced a minimum inter-peak distance of {min_dist} s "
                f"(\u2264 {max_bpm:.0f} bpm). "
                + _ppg_annotation_text
            )

    # ── Accelerometry ───────────────────────────────────────────────
    if "ACCELEROMETRY" in cats:
        hp = _t1(cfg, "accel", "high_pass_hz", 0.5)
        hp_ord = _t1(cfg, "accel", "high_pass_order", 4)
        epoch = _t1(cfg, "accel", "epoch_duration_sec", 5.0)
        overlap = _t1(cfg, "accel", "epoch_overlap_sec", 0.0)
        thr = _t1(cfg, "accel", "activity_threshold_g", 0.05)
        vm = _t1(cfg, "accel", "compute_vector_magnitude", True)

        vm_str = (
            f" We additionally computed the Euclidean vector magnitude "
            f"(\u221a(x\u00b2 + y\u00b2 + z\u00b2)) as the per-sample "
            f"norm averaged across the epoch."
            if vm else ""
        )
        ov_str = f", {overlap}-s overlap" if overlap > 0 else ""
        parts.append(
            f"We removed the gravitational component from accelerometry "
            f"data using a {hp}-Hz high-pass filter ({hp_ord}th-order "
            f"Butterworth, SOS form), applied once to the entire "
            f"recording for each axis to avoid filter transients at "
            f"epoch boundaries. We then segmented the filtered signal "
            f"into non-overlapping {epoch}-s epochs{ov_str} and computed "
            f"root-mean-square (RMS) acceleration per axis (g).{vm_str} "
            f"We computed activity counts as the number of samples per "
            f"epoch where any available accelerometer axis exceeded {thr} g "
            f"in runs of at least 0.5 s. Before processing, we validated "
            f"that all axes originated from the same sensor device and "
            f"flagged any sessions with missing or unexpected axis labels."
        )

    # ── Gyroscopy ───────────────────────────────────────────────────
    if "GYROSCOPY" in cats:
        epoch = _t1(cfg, "gyro", "epoch_duration_sec", 5.0)
        overlap = _t1(cfg, "gyro", "epoch_overlap_sec", 0.0)
        hp = _t1(cfg, "gyro", "high_pass_hz", 0.0)
        hp_ord = _t1(cfg, "gyro", "high_pass_order", 4)
        ov_str = f", {overlap}-s overlap" if overlap > 0 else ""

        if hp > 0:
            drift_str = (
                f"We removed MEMS bias drift from gyroscopy data using a "
                f"{hp}-Hz high-pass filter ({hp_ord}th-order Butterworth, "
                f"SOS form), applied once to the entire recording per axis. "
                f"We then segmented"
            )
        else:
            drift_str = (
                f"We did not apply high-pass filtering to gyroscopy "
                f"channels, as there is no gravitational offset in "
                f"angular-rate sensors. We segmented"
            )

        parts.append(
            f"{drift_str} the data into {epoch}-s epochs{ov_str} "
            f"and computed per-axis RMS angular velocity (deg/s)."
        )

    # ── Generic / light ─────────────────────────────────────────────
    if any(c in cats for c in ("LIGHT", "OTHER")):
        epoch = _t1(cfg, "generic_raw", "epoch_duration_sec", 10.0)
        parts.append(
            f"We processed additional raw sensor channels (e.g., ambient "
            f"light) using epoch-based ({epoch}-s) RMS feature extraction, "
            f"preserving the original measurement units from the source file."
        )

    if len(parts) <= 1 and signal_categories:
        return ""  # only the quality header, no actual Tier 1 signals

    return "## Tier 1 Signal Processing\n\n" + "\n\n".join(parts)


# ── Per-recording Tier 1 provenance ──────────────────────────────────

_SECTION_DISPLAY: dict[str, str] = {
    "ecg": "ECG",
    "resp": "respiratory",
    "ppg": "PPG",
    "accel": "accelerometry",
    "gyro": "gyroscopy",
    "signal_quality": "signal quality",
    "generic_raw": "generic raw",
    "chunked": "chunked processing",
    "analysis_mode": "analysis mode",
    "frameworks": "processing frameworks",
}


def _format_diff_fields(diff: dict[str, Any]) -> str:
    """Format a Tier1Config diff into a human-readable description.

    Handles three value shapes:
    - ``dict[str, value]`` — category sections (ecg, resp, accel, …)
    - ``dict[str, dict]`` — per_signal_overrides (nested per-channel diffs)
    - scalar (str, int, …) — top-level fields like ``analysis_mode``
    """
    parts: list[str] = []
    for section, fields in sorted(diff.items()):
        if section == "per_signal_overrides" and isinstance(fields, dict):
            for sig_id, overrides in sorted(fields.items()):
                if isinstance(overrides, dict):
                    field_strs = [
                        f"{k} = {v}" for k, v in sorted(overrides.items())
                    ]
                    parts.append(
                        f"local per-signal [{sig_id}] override: "
                        f"{', '.join(field_strs)}"
                    )
            continue
        if not isinstance(fields, dict):
            # Top-level scalar fields: analysis_mode, etc.
            section_name = _SECTION_DISPLAY.get(section, section)
            parts.append(f"{section_name}: {fields}")
            continue
        section_name = _SECTION_DISPLAY.get(section, section)
        field_strs = [f"{k} = {v}" for k, v in sorted(fields.items())]
        parts.append(f"{section_name}: {', '.join(field_strs)}")
    return "; ".join(parts)


def _emit_tier1_provenance(
    report: dict[str, Any] | None,
) -> str:
    """Emit the per-recording Tier 1 settings provenance section.

    Reports which recordings used the study-wide default Tier 1
    settings and which had manually adjusted parameters, including
    the specific adjustments made.
    """
    if not report:
        return ""

    recordings = report.get("recordings", [])
    if not isinstance(recordings, list):
        recordings = []
    missing_provenance_entries = report.get("recordings_missing_provenance", [])
    if not isinstance(missing_provenance_entries, list):
        missing_provenance_entries = []
    missing_provenance_ids = [
        str(entry.get("recording_id", "")).strip()
        for entry in missing_provenance_entries
        if isinstance(entry, dict)
        and str(entry.get("recording_id", "")).strip()
    ]
    if not recordings and not missing_provenance_ids:
        return ""

    default_recs: list[str] = []
    custom_recs: list[tuple[str, dict]] = []

    for entry in recordings:
        rid = entry.get("recording_id", "unknown")
        if entry.get("uses_default", True):
            default_recs.append(rid)
        else:
            custom_recs.append((rid, entry.get("diff_from_default", {})))

    # If all recordings used defaults, no provenance section needed
    if not custom_recs and not missing_provenance_ids:
        return ""

    parts: list[str] = []

    total = len(default_recs) + len(custom_recs)
    if default_recs:
        n_default = len(default_recs)
        parts.append(
            f"Of the {total} recording(s) processed, {n_default} used the "
            f"study-wide default Tier 1 settings described above."
        )

    for rid, diff in custom_recs:
        if diff:
            desc = _format_diff_fields(diff)
            local_note = (
                " Per-signal overrides listed here were local to that "
                "recording and did not change the study-wide Tier 1 "
                "defaults."
                if isinstance(diff, dict) and "per_signal_overrides" in diff
                else ""
            )
            parts.append(
                f"Recording {rid} used manually adjusted Tier 1 settings "
                f"that differed from the study default in the following "
                f"parameters: {desc}.{local_note}"
            )
        else:
            parts.append(
                f"Recording {rid} used manually adjusted Tier 1 settings."
            )

    if missing_provenance_ids:
        parts.append(
            "Current Tier 1 settings provenance was unavailable for "
            f"{len(missing_provenance_ids)} raw-signal recording(s) "
            f"({', '.join(missing_provenance_ids[:5])}). These recordings are "
            "explicitly flagged in the exported provenance metadata rather "
            "than being silently treated as current."
        )

    parts.append(
        "The per-recording Tier 1 configuration fields supplied to this "
        "export (including SHA-256 hashes for serialized-configuration "
        "integrity and comparison) are archived in the exported provenance "
        "metadata. Equal hashes do not by themselves establish completeness "
        "or reproducibility across software or hardware."
    )

    # Manual peak edits summary
    edit_parts = _emit_tier1_edit_summary(recordings)
    if edit_parts:
        parts.append("")  # blank line before edit section
        parts.extend(edit_parts)

    return (
        "### Per-Recording Tier 1 Settings\n\n" + " ".join(parts)
    )


def _emit_tier1_edit_summary(
    recordings: list[dict[str, Any]],
) -> list[str]:
    """Build sentences describing manual peak corrections.

    Returns an empty list if no recordings have edits.
    """
    recs_with_edits: list[tuple[str, dict[str, dict[str, int]]]] = []
    total_added = total_removed = total_reclass = 0

    for entry in recordings:
        edits = entry.get("manual_peak_edits")
        if not edits:
            continue
        rid = entry.get("recording_id", "unknown")
        recs_with_edits.append((rid, edits))
        for sig_summary in edits.values():
            total_added += sig_summary.get("peaks_added", 0)
            total_removed += sig_summary.get("peaks_removed", 0)
            total_reclass += sig_summary.get("reclassified", 0)

    if not recs_with_edits:
        return []

    total_edits = total_added + total_removed + total_reclass
    n_recs = len(recs_with_edits)
    parts_list = []
    parts_list.append(
        f"Manual peak corrections were applied to {n_recs} "
        f"recording(s) ({total_edits} total edits: "
        f"{total_added} peaks added, {total_removed} removed, "
        f"{total_reclass} reclassified)."
    )
    return parts_list


# ── Detection method descriptions ──────────────────────────────────

_DETECTION_METHOD_DESC: dict[str, str] = {
    "mad": (
        "median absolute deviation (MAD) filter, which computes the "
        "local median and MAD of each signal in a sliding window and "
        "flags values deviating by more than a configurable number of "
        "MAD-scaled standard deviations; when local MAD collapses to zero, "
        "a deterministic signal-scale floor is used so small quantized "
        "same-level steps are not treated as amplitude artifacts"
    ),
    "hampel": (
        "Hampel filter, which computes the local median and MAD of each "
        "signal in a sliding window and flags values deviating by more than "
        "a configurable number of MAD-scaled standard deviations; when local "
        "MAD collapses to zero, a deterministic signal-scale floor is used "
        "so small quantized same-level steps are not treated as amplitude "
        "artifacts"
    ),
    "zscore": (
        "z-score filter, which flags values whose z-score within a "
        "sliding window exceeds a configurable threshold; zero-variance "
        "windows use the same signal-scale floor as MAD"
    ),
    "iqr": (
        "interquartile range (IQR) filter, which flags values falling "
        "outside the IQR-scaled fences within a sliding window"
    ),
    "boxplot": (
        "interquartile range (IQR) filter, which flags values falling "
        "outside the IQR-scaled fences within a sliding window"
    ),
}


_DETECTION_SETTING_KEYS = (
    "method",
    "window",
    "threshold",
    "filter",
    "window_unit",
    "interpolation",
    "max_gap_sec",
    "max_gap_beats",
)


def _format_method_number(value: Any, *, trailing_for_int: bool = False) -> str:
    """Format configuration numbers without binary floating-point noise."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return str(value)
    if abs(number - round(number)) < 1e-9:
        if trailing_for_int:
            return f"{number:.1f}"
        return str(int(round(number)))
    return f"{number:.6g}"


def _segment_config_value(config: Any | None, key: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _frequency_resample_label(config: Any | None) -> str:
    method = str(
        _segment_config_value(config, "freq_resample_method", "pchip") or "pchip"
    ).strip().lower()
    if method == "monotone_cubic":
        method = "pchip"
    if method == "pchip":
        return "PCHIP (monotone cubic Hermite)"
    if method == "linear":
        return "linear"
    if method == "cubic":
        return "cubic-spline"
    return method


def _window_clause(window: Any, window_unit: Any) -> str:
    unit = str(window_unit or "samples").strip().lower()
    value = _format_method_number(window)
    if unit in {"time", "second", "seconds", "sec", "s"}:
        return f"a {value} s sliding window"
    if unit in {"beat", "beats"}:
        return f"a {value}-beat sliding window"
    if unit in {"sample", "samples"}:
        return f"a {value}-sample sliding window"
    return f"a {value} {window_unit} sliding window"


def _settings_signature(settings: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (key, repr(settings.get(key)))
        for key in _DETECTION_SETTING_KEYS
        if key in settings
    )


def _coerce_settings_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return dict(value)
    raw_settings = getattr(value, "settings", None)
    if isinstance(raw_settings, dict):
        return dict(raw_settings)
    return None


def _detection_setting_groups(
    settings: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Return grouped active detection settings.

    ``settings`` can be either the historical single-settings dict or the
    richer prompt payload with per-signal ``selected_signal_settings``.
    """
    if not isinstance(settings, dict):
        return []

    selected = settings.get("selected_signal_settings")
    if isinstance(selected, dict):
        assignments = settings.get("signal_assignments")
        if not isinstance(assignments, dict):
            assignments = {}
        grouped: dict[tuple[str, tuple[tuple[str, str], ...]], dict[str, Any]] = {}
        for signal_name, raw_settings in selected.items():
            signal_settings = _coerce_settings_dict(raw_settings)
            if not signal_settings:
                continue
            profile_name = str(assignments.get(signal_name) or "").strip()
            key = (profile_name, _settings_signature(signal_settings))
            group = grouped.setdefault(
                key,
                {
                    "profile": profile_name,
                    "signals": [],
                    "settings": signal_settings,
                },
            )
            group["signals"].append(str(signal_name))
        return list(grouped.values())

    if any(key in settings for key in _DETECTION_SETTING_KEYS):
        return [{"profile": "", "signals": [], "settings": dict(settings)}]
    return []


def _detection_target_phrase(group: dict[str, Any]) -> str:
    profile = str(group.get("profile") or "").strip()
    signals = [str(signal) for signal in group.get("signals", []) if str(signal)]
    if profile and signals:
        return f"Profile {profile}, assigned to {_english_list(signals)}"
    if profile:
        return f"Profile {profile}"
    if signals:
        return _english_list(signals)
    return "the active detection settings"


def _describe_detection_group(group: dict[str, Any]) -> str:
    settings = group.get("settings") or {}
    method = str(settings.get("method", "mad"))
    window = settings.get("window", 100)
    threshold = settings.get("threshold", 3.0)
    window_unit = settings.get("window_unit", "samples")
    pre_filter = str(settings.get("filter", "none") or "none")

    target = _detection_target_phrase(group)
    if method == "nk2_sd":
        return (
            f"{target} used NeuroKit2 nk.find_outliers on the raw supplied "
            f"series with method='sd', robust=True, and a fixed cutoff of 3; "
            f"infinities were explicitly flagged and NaNs remained missing. "
            f"The stored window, threshold, pre-filter, window-unit, and "
            f"detrending settings did not alter this detector."
        )
    if method == "nk2_rr_fix":
        return (
            f"{target} used one non-iterative NeuroKit2 Kubios-style "
            f"signal_fixpeaks classification pass on each contiguous run of "
            f"finite, physiologic IBI values. N intervals were reconstructed "
            f"as N+1 peak locations; missing or out-of-range rows split runs. "
            f"The output was mapped back to interval flags rather than using "
            f"NeuroKit2's corrected peak array. The stored window, threshold, "
            f"pre-filter, window-unit, and detrending settings did not alter "
            f"this detector."
        )

    method_desc = _DETECTION_METHOD_DESC.get(
        method, f"the \"{method}\" detection algorithm",
    )
    threshold_text = _format_method_number(threshold, trailing_for_int=True)
    description = (
        f"{target} used a {method_desc} with "
        f"{_window_clause(window, window_unit)} and a threshold of "
        f"{threshold_text} deviations"
    )
    if pre_filter and pre_filter != "none":
        description += f", after a {pre_filter} pre-filter"
    return description + "."


def _emit_detection(
    settings: dict[str, Any] | None,
) -> str:
    """Emit the beat-level artifact detection section."""
    groups = _detection_setting_groups(settings)
    if not groups:
        return ""

    if len(groups) == 1:
        settings_text = _describe_detection_group(groups[0])
        intro = (
            "We screened each beat-level signal for outliers using the "
            "configured detection profile assigned to that signal. "
        )
    else:
        settings_text = " ".join(_describe_detection_group(group) for group in groups)
        intro = (
            "We screened each beat-level signal for outliers using the "
            "configured detection profile assigned to that signal. The active "
            "profile groups were as follows: "
        )

    return (
        "## Beat-Level Artifact Detection\n\n"
        f"{intro}{settings_text} "
        f"Per-signal detection parameters are configurable and the "
        f"values used for each signal are recorded in "
        f"code/qc_config.json."
    )


def _emit_qc(
    qc: QCConfig,
    signal_aliases: Sequence[str] = (),
    device_manufacturer: str = "",
    device_format: str = "",
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
) -> str:
    bp = qc.bp_rules
    cats = categorise_signal_aliases(signal_aliases)

    has_bp = bool(cats["blood_pressure"])
    has_hr = bool(cats["heart_rate"])
    qc_steps = set(
        applicable_qc_evidence_steps(
            signal_aliases,
            device_manufacturer,
            device_format=device_format,
        )
    )

    layers: list[str] = []

    if "qc_no_beat" in qc_steps:
        layers.append(
            "For retained no-beat QC evidence, we flagged beats where the "
            "device reported no detected pulse. An all-missing no-beat channel "
            "was treated as indeterminate and raised a conservative review "
            "flag; it was not interpreted as proof that every beat failed."
        )

    if "qc_physio_range" in qc_steps:
        range_sentences: list[str] = []
        if has_bp:
            range_sentences.append(
                f"SBP {bp.sbp_min}\u2013{bp.sbp_max} mmHg, "
                f"DBP {bp.dbp_min}\u2013{bp.dbp_max} mmHg, "
                f"MAP {bp.map_min}\u2013{bp.map_max} mmHg, and "
                f"pulse pressure {bp.pp_min}\u2013{bp.pp_max} mmHg"
            )
        if has_hr:
            range_sentences.append(f"HR {bp.hr_min}\u2013{bp.hr_max} bpm")
        consistency_text = ""
        if has_bp:
            consistency_text = (
                " We enforced cross-channel consistency "
                f"(DBP \u2264 MAP \u2264 SBP, "
                f"\u00b1{BP_CROSS_CHANNEL_TOLERANCE_MMHG:.0f}-mmHg tolerance)."
            )
        layers.append(
            "For retained physiologic-plausibility review evidence, we applied "
            f"the configured operational bounds: "
            f"{_english_list(range_sentences)}.{consistency_text} Applicable "
            f"outer limits are drawn from Li et al.'s arterial-pressure "
            f"artifact model {_cite('Li2009')}; the SBP lower, DBP upper, "
            f"pulse-pressure upper, and cross-channel tolerance are local "
            f"Physiogazing adaptations, not universal clinical limits."
        )

    if "qc_rhythm_ibi" in qc_steps:
        ibi_range_text = _format_tier1_ibi_ranges(
            tier1_config=tier1_config,
            tier1_settings_report=tier1_settings_report,
        )
        layers.append(
            f"For retained IBI rhythm QC evidence, we flagged IBI values outside "
            f"the configured Tier 1 physiologic range(s): "
            f"{ibi_range_text}. "
        )

    if "qc_rhythm_bp_delta" in qc_steps:
        layers.append(
            f"For retained blood-pressure rhythm QC evidence, we flagged "
            f"successive beat-to-beat changes exceeding "
            f"\u0394SBP = {bp.delta_sbp_max} mmHg, "
            f"\u0394DBP = {bp.delta_dbp_max} mmHg, "
            f"or \u0394IBI = {bp.delta_t_max:.3f} s. These are review flags, "
            f"not adjudicated rhythm diagnoses or confirmed artefacts."
        )

    header = (
        "We applied automated quality-control (QC) evidence checks retained "
        "for signal review: NB (no-beat evidence), PR (physiologic range "
        "evidence), and Rh (rhythm evidence). Statistical outlier detection "
        "was handled by the configured detection profile and was not "
        "duplicated as a separate QC gate."
    )

    return "## Quality Control\n\n" + header + "\n\n" + "\n\n".join(layers)


def _emit_imputation(
    qc: QCConfig,
    detection_settings: dict[str, Any] | None = None,
) -> str:
    imp = qc.imputation
    interpolation_groups = [
        group
        for group in _detection_setting_groups(detection_settings)
        if str((group.get("settings") or {}).get("interpolation", "none")).lower()
        not in {"", "none", "false", "0"}
    ]
    if interpolation_groups:
        descriptions: list[str] = []
        for group in interpolation_groups:
            settings = group.get("settings") or {}
            method = str(settings.get("interpolation", "none")).upper()
            max_gap_sec = _format_method_number(settings.get("max_gap_sec", 2.0))
            max_gap_beats = _format_method_number(settings.get("max_gap_beats", 3))
            descriptions.append(
                f"{_detection_target_phrase(group)} used {method} interpolation "
                f"for gaps spanning <= {max_gap_sec} s and <= {max_gap_beats} "
                f"consecutive excluded beats"
            )
        return (
            "## Artifact Interpolation\n\n"
            "The beat-level detection stage was configured to fill eligible "
            "gaps created by artifact removal. "
            f"{' '.join(desc + '.' for desc in descriptions)} "
            "These thresholds are configurable per signal and the values used "
            "are recorded in code/qc_config.json. We never applied "
            "interpolation across structural run breaks (non-monotonic "
            "timestamp transitions or large temporal gaps). Structurally "
            "missing data (values absent in the source file) were preserved "
            "as missing and never interpolated."
        )

    if imp.enabled:
        # Extract default gap thresholds from detection settings
        max_gap_sec = 2.0
        max_gap_beats = 3
        groups = _detection_setting_groups(detection_settings)
        if groups:
            settings = groups[0].get("settings") or {}
            max_gap_sec = settings.get("max_gap_sec", 2.0)
            max_gap_beats = settings.get("max_gap_beats", 3)

        return (
            "## Artifact Interpolation\n\n"
            f"We filled gaps created by artifact removal using "
            f"{imp.method.upper()} interpolation. Gap eligibility was "
            f"determined per signal: by default, gaps were interpolated "
            f"only if they spanned \u2264 {_format_method_number(max_gap_sec)} s and "
            f"\u2264 {_format_method_number(max_gap_beats)} consecutive excluded beats. "
            f"These thresholds are configurable per signal "
            f"and the values used are recorded in code/qc_config.json. "
            f"We never applied interpolation across structural run breaks "
            f"(non-monotonic timestamp transitions or large temporal gaps). "
            f"Structurally missing data (values absent in the source file) "
            f"were preserved as missing and never interpolated."
        )
    return (
        "## Artifact Interpolation\n\n"
        "We did not interpolate gaps created by artifact removal; "
        "excluded beats were treated as missing in all subsequent "
        "analyses. Structurally missing data (values absent in the "
        "source file) were preserved as missing."
    )


def _emit_segmentation(
    segment_defs: Sequence[SegmentDef],
    segment_source_config: Any | None = None,
    *,
    segment_results_computed: bool = True,
) -> str:
    descs = []
    for sd in segment_defs:
        dur = (
            f"{int(sd.duration_sec)} s"
            if sd.duration_sec == int(sd.duration_sec)
            else f"{sd.duration_sec:.1f} s"
        )
        descs.append(f"{sd.name} ({dur})")
    if not segment_defs:
        text = (
            "## Segmentation\n\n"
            "No analysis segments were defined at the time this methods "
            "text was generated. Segment-level statistics therefore had "
            "not been computed."
        )
    elif segment_results_computed:
        text = (
            "## Segmentation\n\n"
            f"We divided each recording into {len(segment_defs)} analysis "
            f"segment(s): {_english_list(descs)}. "
            f"We computed all statistics separately per segment."
        )
    else:
        text = (
            "## Segmentation\n\n"
            f"{len(segment_defs)} analysis segment(s) were defined: "
            f"{_english_list(descs)}. Segment statistics had not yet "
            "been computed at the time this methods text was generated."
        )

    # Add source provenance when cross-device alignment was used
    if segment_source_config is not None:
        src_type = getattr(segment_source_config, "source_type", None)
        ref_tag = getattr(segment_source_config, "reference_source_tag", "")
        delays = getattr(segment_source_config, "source_delays", {})
        if src_type and src_type != "manual":
            text += (
                f" Segment boundaries originated from {src_type} markers"
                f" on the {ref_tag} device."
            )
        if delays:
            delay_strs = [
                f"{tag}: {d:+.3f} s" for tag, d in sorted(delays.items())
            ]
            text += (
                f" Per-device timing offsets were applied: "
                f"{', '.join(delay_strs)}."
            )

    return text


def _require_signal_category(
    cats: dict[str, list[str]],
    category: str,
    family: str,
    *,
    families_asserted: bool,
) -> bool:
    """Return True when the Methods paragraph for *family* must be emitted.

    An explicit ``stats_computed`` set asserts that *family* is present in
    the exported columns, so a signal of *category* must exist.  When the
    alias classifier failed to place any signal there we raise instead of
    dropping the paragraph: Methods text that omits a metric family the
    export contains describes a different analysis than the one on disk.
    """
    if cats[category]:
        return True
    if not families_asserted:
        return False
    raise ValueError(
        f"Methods text cannot describe the computed '{family}' statistics "
        f"because no signal was classified as '{category}'. The exported "
        f"columns contain this metric family, so its description must not "
        f"be omitted. Uncategorised signal aliases: "
        f"{sorted(cats['other']) or 'none'}."
    )


def _emit_statistics(
    cats: dict[str, list[str]],
    stats_computed: set[str] | None,
    *,
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
    segment_config: Any | None = None,
) -> str:
    # ``None`` means the caller could not enumerate the exported families,
    # so the full catalogue is documented and no family/signal cross-check
    # is possible.  An explicit set is an assertion about the exported
    # columns and is cross-checked against the signal categorisation.
    families_asserted = stats_computed is not None
    if stats_computed is None:
        stats_computed = {
            "time_domain", "bpv_frequency", "prv_time",
            "prv_frequency", "prv_nonlinear", "bootstrap_ci",
            "stationarity",
        }

    parts: list[str] = []
    freq_resample_label = _frequency_resample_label(segment_config)
    raw_freq_min = _segment_config_value(
        segment_config,
        "min_freq_duration_sec",
        FREQ_CAUTION_DURATION_SEC,
    )
    try:
        freq_min_duration = float(raw_freq_min)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "segment_config.min_freq_duration_sec must be a positive finite number"
        ) from exc
    if not math.isfinite(freq_min_duration) or freq_min_duration <= 0:
        raise ValueError(
            "segment_config.min_freq_duration_sec must be a positive finite number"
        )
    duration_caution = (
        f" Eligible records shorter than {FREQ_CAUTION_DURATION_SEC:g} s "
        f"received a short-record caution."
        if freq_min_duration < FREQ_CAUTION_DURATION_SEC
        else ""
    )
    spectral_continuity = (
        f" Effective native-time coverage was the minimum of retained-row "
        f"coverage and retained-time-span coverage against the supplied "
        f"reference axis; without a reference axis it was set to 100% because "
        f"omissions cannot be inferred from irregular event timestamps alone. "
        f"Cadence-derived coverage was retained as a "
        f"descriptive diagnostic only because physiologic event axes are "
        f"irregular. Effective coverage below {SPECTRAL_MIN_COVERAGE_PCT:g}% "
        f"or a maximum native-time gap longer than the configured "
        f"{SPECTRAL_MAX_INTERPOLATION_GAP_SEC:g} s limit made the spectrum "
        f"ineligible rather than permitting interpolation across that outage."
    )

    if "time_domain" in stats_computed:
        time_domain_text = (
            f"We computed time-domain statistics including the mean, "
            f"standard deviation (SD), median, minimum, maximum, and range. "
            f"Coefficient of variation (CV = 100 × SD/mean) was reported only "
            f"when the signal category or explicit signal metadata established "
            f"a ratio scale with a meaningful zero, all retained values were "
            f"nonnegative, and the retained mean was strictly positive. The "
            f"fields cv_eligible and cv_eligibility_source recorded the "
            f"ratio-scale decision; cv_note recorded why CV was unavailable "
            f"when applicable."
        )
        if cats["blood_pressure"]:
            time_domain_text += (
                f" For beat-to-beat blood-pressure signals we also computed "
                f"Average Real Variability (ARV; {_cite('Mena2005')}) from "
                f"the set of gap-eligible adjacent observations without "
                f"accepting reversed or duplicate time anchors. If K pairs "
                f"were eligible, ARV was the sum of their absolute successive "
                f"differences divided by K; arv_n_pairs recorded K."
            )
        if cats["heart_rate"] or cats["ibi"] or cats["hemodynamic"] or cats["other"]:
            time_domain_text += (
                " For non-BP signals, mean absolute successive difference was "
                "named separately and treated as sampling-rate-dependent, not "
                "as Mena BPV ARV."
            )
        parts.append(
            time_domain_text
        )

    if "bpv_frequency" in stats_computed and _require_signal_category(
        cats, "blood_pressure", "bpv_frequency",
        families_asserted=families_asserted,
    ):
        parts.append(
            f"We assessed blood-pressure variability (BPV) via Welch "
            f"periodogram (Hann window, up to {WELCH_NPERSEG} samples per "
            f"Welch segment, configured "
            f"{WELCH_NOVERLAP/WELCH_NPERSEG*100:.0f}% overlap scaled when "
            f"the record was shorter) after {freq_resample_label} resampling "
            f"at a nominal {FS_RESAMPLE_HZ:g} Hz. We integrated spectral "
            f"power over the explicit short-term Finometer-oriented bands "
            f"VLF ({BPV_VLF_BAND_HZ[0]:g}\u2013{BPV_VLF_BAND_HZ[1]:g} Hz), "
            f"LF ({LF_BAND_HZ[0]:g}\u2013{LF_BAND_HZ[1]:g} Hz), and HF "
            f"({BPV_HF_BAND_HZ[0]:g}\u2013{BPV_HF_BAND_HZ[1]:g} Hz) "
            f"{_cite('Maestri2005')} using trapezoidal integration with "
            f"linear interpolation at the band edges. LF and HF "
            f"normalised percentages were calculated descriptively as "
            f"LF/(LF+HF) and HF/(LF+HF); no autonomic interpretation is "
            f"implied. Records shorter than the configured "
            f"{freq_min_duration:g} s minimum were ineligible."
            f"{duration_caution}{spectral_continuity}"
        )

    if "prv_time" in stats_computed and _require_signal_category(
        cats, "ibi", "prv_time", families_asserted=families_asserted,
    ):
        ibi_range_text = _format_tier1_ibi_ranges(
            tier1_config=tier1_config,
            tier1_settings_report=tier1_settings_report,
        )
        parts.append(
            f"We computed pulse-rate variability (PRV) time-domain "
            f"metrics: MeanRR, MeanHR, mean instantaneous pulse rate, SDNN, "
            f"RMSSD, pNN50, and pNN20 "
            f"using HRV definitions adapted to pulse intervals "
            f"{_cite('TaskForce1996')}. We filtered IBI values to the "
            f"configured Tier 1 physiologic range(s): {ibi_range_text} "
            f"before computation. MeanHR was 60000 divided by the mean "
            f"retained IBI (the rate over accumulated retained interval "
            f"duration); the distinct mean instantaneous pulse rate was the "
            f"arithmetic mean of 60000/IBI for each retained interval "
            f"{_cite('StaussRarick2011')}. RMSSD and the pNN numerators used only "
            f"adjacent retained IBI pairs; pairs spanning excluded, missing, "
            f"or out-of-range rows were not bridged. Each pNN percentage used "
            f"that same set of eligible genuine successive pairs as its "
            f"denominator (K), with differences required to be strictly "
            f"greater than the stated threshold. Differences within floating-point "
            f"roundoff of the threshold were treated as ties. Pair counts describe "
            f"available pairs even when too few intervals supported an estimate."
        )

    if "prv_frequency" in stats_computed and _require_signal_category(
        cats, "ibi", "prv_frequency", families_asserted=families_asserted,
    ):
        parts.append(
            f"We computed PRV frequency-domain power using the same "
            f"Welch/{freq_resample_label} resampling pipeline and the "
            f"short-recording bands VLF ({PRV_VLF_BAND_HZ[0]:g}\u2013"
            f"{PRV_VLF_BAND_HZ[1]:g} Hz), LF ({LF_BAND_HZ[0]:g}\u2013"
            f"{LF_BAND_HZ[1]:g} Hz), and HF ({HF_BAND_HZ[0]:g}\u2013"
            f"{HF_BAND_HZ[1]:g} Hz). We used trapezoidal integration with "
            f"linear interpolation at the band edges. Records shorter than the configured "
            f"{freq_min_duration:g} s minimum were ineligible. VLF estimated "
            f"from records of five minutes or less is explicitly treated as "
            f"dubious and receives no physiological interpretation "
            f"{_cite('TaskForce1996')}. We report LF power and the LF/HF ratio "
            f"as descriptive spectral quantities. LF interval variability is "
            f"influenced by mixed autonomic and baroreflex mechanisms, and "
            f"neither LF nor LF/HF is interpreted as a direct measure of "
            f"sympathetic activity or sympathovagal balance "
            f"{_cite('Shaffer2017')}. PRV is not presumed interchangeable "
            f"with ECG HRV {_cite('Schaefer2013')}."
            f"{spectral_continuity}"
        )

    if "prv_nonlinear" in stats_computed and _require_signal_category(
        cats, "ibi", "prv_nonlinear", families_asserted=families_asserted,
    ):
        parts.append(
            f"We computed nonlinear PRV indices: Poincar\u00e9 plot "
            f"descriptors SD1 and SD2 {_cite('Brennan2001')}, "
            f"approximate entropy (ApEn), sample entropy (SampEn; "
            f"{_cite('Richman2000')}), and detrended fluctuation "
            f"analysis yielding short-term scaling exponent \u03b11 "
            f"({DFA_ALPHA1_MIN}\u2013{DFA_ALPHA1_MAX} beats) and long-term exponent \u03b12 "
            f"({DFA_ALPHA2_MIN}\u2013{DFA_ALPHA2_MAX} beats). Poincar\u00e9 "
            f"SD1/SD2 were the sample dispersions perpendicular and parallel "
            f"to the identity line in the directly rotated cloud of valid, "
            f"non-bridging adjacent IBI pairs. Entropy used dimension 2 and "
            f"NeuroKit2's SD-scaled tolerance (0.2 times the run SD), and was "
            f"eligible only at {PRV_ENTROPY_MIN_INTERVALS} or more contiguous "
            f"retained intervals. This is a conservative software gate, not "
            f"a claim of population-level sufficiency {_cite('Yentes2013')}. "
            f"Entropy and DFA were computed only on the longest contiguous "
            f"retained run, so excluded rows were not compressed into "
            f"artificial adjacency."
        )

    if "stationarity" in stats_computed:
        parts.append(
            f"We tested the unit-root null hypothesis using the augmented "
            f"Dickey\u2013Fuller test {_cite('Schwert1989')}. "
            f"The test used the earliest longest contiguous finite run rather "
            f"than compressing exclusions into artificial adjacency. "
            f"Rejection at the configured alpha supported a stationary label "
            f"under this test specification; failure to reject was reported "
            f"as inconclusive, not as evidence of nonstationarity. A constant "
            f"series was labelled stationary by a separate mathematical "
            f"special-case rule, while unavailable or failed tests remained "
            f"inconclusive."
        )

    if "bootstrap_ci" in stats_computed:
        parts.append(
            f"We estimated 95% confidence intervals for segment means "
            f"via circular block bootstrap with block length "
            f"max(2, min(\u230an/2\u230b, \u230an^{{1/3}}\u230b)) "
            f"{_cite('PolitisRomano1992')}. Non-finite or excluded rows "
            f"partitioned independent contiguous runs; each run retained its "
            f"observed sample count and circular blocks never crossed a gap. "
            f"This preserves within-block dependence but does not guarantee "
            f"that the heuristic block length captures the complete dependence "
            f"structure."
        )

    if not parts:
        return ""
    return "## Statistical Analyses\n\n" + "\n\n".join(parts)


def _emit_data_records(
    n_part: int,
    n_sess: int,
    n_rec: int,
    signal_categories: set[str] | None,
    bids_ver: str,
    has_deriv: bool,
) -> str:
    cats = {c.upper() for c in (signal_categories or set())}
    parts: list[str] = []

    p = (
        f"We organized the dataset to target Brain Imaging Data Structure "
        f"(BIDS) v{bids_ver} "
        f"{_cite('Gorgolewski2016')}."
    )
    if n_part:
        p += (
            f" The dataset contains data from {n_part} participant(s) "
            f"across {n_sess} session(s) and {n_rec} recording(s)."
        )
    p += (
        f" Each participant\u2019s data is stored in a dedicated "
        f"sub-<label>/ses-<label>/ directory with BIDS-structured "
        f"filenames and JSON sidecar metadata. Export completion alone does "
        f"not establish compliance; the official-validator report, when run, "
        f"must be reviewed separately."
    )
    parts.append(p)

    dtypes: list[str] = []
    if cats & {"ECG_RAW", "RESPIRATORY", "PPG", "LIGHT", "BP_SYSTOLIC",
               "HEART_RATE", "IBI", "OTHER"}:
        dtypes.append(
            "Physiological recordings (blood pressure, cardiac, respiratory, "
            "and/or PPG signals) are stored as headerless, tab-separated, "
            "gzip-compressed files (*_physio.tsv.gz) in the beh/ directory, "
            "accompanied by JSON sidecars specifying sampling frequency, "
            "start time, column names, and PhysioType (cardiac, respiratory, "
            "or generic)"
        )
    if cats & {"ACCELEROMETRY", "GYROSCOPY"}:
        dtypes.append(
            "Motion data (accelerometry and/or gyroscopy) are stored as "
            "headerless, tab-separated files (*_motion.tsv) in the motion/ "
            f"directory per the Motion-BIDS extension {_cite('JeuneBEP029')}. "
            "Each motion recording includes a *_channels.tsv describing "
            "channel names, BIDS channel types (ACCEL, GYRO), axis "
            "components (x, y, z), tracked point, and physical units"
        )
    if dtypes:
        parts.append(". ".join(dtypes) + ".")

    if has_deriv:
        parts.append(
            "Processed data are stored in derivatives/supernova/, "
            "including cleaned signal statistics per analysis segment "
            "(CSV and/or XLSX), a machine-readable codebook "
            "(codebook.json and codebook.tsv) describing all output "
            "variables with their units, data types, and valid ranges, "
            "and recorded provenance metadata (processing configuration hash, "
            "library versions, and a truncated prepared-result comparison "
            "label called the analysis fingerprint)."
        )

    parts.append(
        "When source preservation is enabled, original source files are copied "
        "in their native format to the BIDS-targeted sourcedata/ layout. Their "
        "presence and hashes must be confirmed in the exported artifacts before "
        "claiming source-to-output traceability. Dataset-level BIDS compliance "
        "requires a clean official-validator result."
    )

    parts.append(
        "The targeted root-level artifact set includes "
        "dataset_description.json (BIDS metadata "
        "with GeneratedBy provenance), participants.tsv (demographics), "
        "README.md, CITATION.cff (machine-readable citation), LICENSE, "
        "and CHANGES; optional metadata-dependent files can be absent. The QC "
        "and Tier 1 configuration fields supplied to export are archived in "
        "code/qc_config.json to support settings review and replay; "
        "identical results additionally depend on inputs, software versions, "
        "dependencies, numerical environment, and execution path."
    )

    return "## Data Records\n\n" + "\n\n".join(parts)


def _emit_reproducibility(
    versions: dict[str, str] | None,
    config_hash: str | None,
) -> str:
    parts: list[str] = ["We performed all analyses using Physiogazing"]
    if versions:
        v = versions.get("nova_services", "")
        py = versions.get("python", "")
        if v:
            parts.append(f"(version {v})")
        if py:
            parts.append(f"running on Python {py}")
    line = " ".join(parts) + ". "
    line += (
        "We serialised the complete QC and Tier 1 configuration and hashed "
        "the serialization using SHA-256 for integrity and comparison"
    )
    if config_hash:
        line += f" (config hash: {config_hash[:16]})"
    line += (
        ". Each dataset export includes a machine-readable manifest "
        "with library versions, source-file hashes, and a deterministic "
        "analysis fingerprint. These artifacts support audit and replay but "
        "do not prove complete provenance capture, independent verification, "
        "or exact reproducibility."
    )
    return "## Software and Reproducibility\n\n" + line


# ── Backward-compatible wrappers that the dataset_export calls ──────

def generate_bids_data_records(**kw: Any) -> str:
    return _emit_data_records(
        kw.get("n_participants", 0),
        kw.get("n_sessions", 0),
        kw.get("n_recordings", 0),
        kw.get("signal_categories"),
        kw.get("bids_version", "1.11.1"),
        kw.get("has_derivatives", True),
    )


def generate_references_list(
    stats_computed: set[str] | None = None,
) -> str:
    """Generate a formatted APA-style reference list.

    Returns only citations relevant to the statistics and signal types
    that were actually used, in alphabetical order.
    """
    if stats_computed is None:
        tags_needed = {tag for tag, _ in LITERATURE_REFERENCES}
    else:
        tags_needed: set[str] = set()
        tags_needed.add("Li2009")

        if "time_domain" in stats_computed:
            tags_needed.add("Mena2005")
        if "bpv_frequency" in stats_computed:
            tags_needed.add("Maestri2005")
        if "prv_time" in stats_computed:
            tags_needed.add("TaskForce1996")
            tags_needed.add("Schaefer2013")
            tags_needed.add("StaussRarick2011")
        if "prv_frequency" in stats_computed:
            tags_needed.update(
                {"TaskForce1996", "Shaffer2017", "Schaefer2013"}
            )
        if "prv_nonlinear" in stats_computed:
            tags_needed.update(
                {"Brennan2001", "Richman2000", "Yentes2013", "Schaefer2013"}
            )
        if "stationarity" in stats_computed:
            tags_needed.add("Schwert1989")
        if "bootstrap_ci" in stats_computed:
            tags_needed.add("PolitisRomano1992")
        if "tier1_ecg" in stats_computed:
            tags_needed.add("Makowski2021")
        if "tier1_ppg" in stats_computed:
            tags_needed.update(
                {
                    "Makowski2021",
                    "Elgendi2013",
                    "Schaefer2013",
                }
            )
        if "tier1_resp" in stats_computed:
            tags_needed.update(
                {
                    "Makowski2021",
                    "Khodadad2018",
                    "Birn2006",
                    "MacIntyre2023",
                    "Cherniack1981",
                    "Vlemincx2013",
                }
            )
        if "bids_dataset" in stats_computed:
            tags_needed.update({"Gorgolewski2016", "JeuneBEP029"})

    refs = [
        (tag, full)
        for tag, full in LITERATURE_REFERENCES
        if tag in tags_needed
    ]
    refs.sort(key=lambda t: t[0])

    lines: list[str] = []
    for idx, (tag, full) in enumerate(refs, 1):
        lines.append(f"[{idx}] {full}")

    return "\n".join(lines)
