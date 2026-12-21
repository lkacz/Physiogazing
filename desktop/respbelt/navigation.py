"""
Navigation layer --- guides users to the right analysis path.

This is a first-class component, not an afterthought.  It evaluates the
user's hardware, desired outputs, and context and returns a structured
recommendation with warnings and tuning priorities.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from respbelt.config import (
    AnalysisMode,
    BeltKind,
    BeltLocation,
    DepthNormalization,
    FusionPolicy,
    RespBeltConfig,
    SensorLayout,
    make_config,
)
from respbelt.models import AnalysisRecommendation


# ---------------------------------------------------------------------------
# Desired-output vocabulary
# ---------------------------------------------------------------------------

VALID_OUTPUTS = frozenset({
    "rr",
    "relative_depth",
    "rvt",
    "breath_timing",
    "calibrated_volume",
    "dual_rip_phase",
    "dual_rip_asynchrony",
    "paradoxical_flag",
    "apnea_candidates",
    "sqi",
    "confidence",
    "artifact_flags",
})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend_analysis_path(
    belt_kind: str | BeltKind,
    n_belts: int = 1,
    location: str | BeltLocation = "unknown",
    desired_outputs: Optional[Sequence[str]] = None,
    context: str | AnalysisMode = "general",
    *,
    calibration_available: bool = False,
    motion_proxy_available: bool = False,
) -> AnalysisRecommendation:
    """Recommend an analysis flow, config, and allowed outputs.

    Parameters
    ----------
    belt_kind : str or BeltKind
        ``"rip"``, ``"piezo"``, ``"pvdf"``, or ``"unknown"``.
    n_belts : int
        Number of belts (1 or 2).
    location : str or BeltLocation
        ``"abdomen"``, ``"thorax"``, ``"sum"``, or ``"unknown"``.
    desired_outputs : sequence of str, optional
        What the user wants.  See :data:`VALID_OUTPUTS` for vocabulary.
        Default is ``["rr", "relative_depth", "sqi"]``.
    context : str or AnalysisMode
        Recording context / preset.
    calibration_available : bool
        Whether a reference signal / calibration procedure is available.
    motion_proxy_available : bool
        Whether an accelerometer or motion proxy is available.

    Returns
    -------
    AnalysisRecommendation
        Structured recommendation with config, warnings, and explanation.
    """
    belt_kind_e = BeltKind(belt_kind) if isinstance(belt_kind, str) else belt_kind
    mode_e = AnalysisMode(context) if isinstance(context, str) else context
    loc_e = BeltLocation(location) if isinstance(location, str) else location

    if desired_outputs is None:
        desired_outputs = ["rr", "relative_depth", "sqi"]
    desired = set(desired_outputs)

    unknown = desired - VALID_OUTPUTS
    if unknown:
        raise ValueError(
            f"Unknown desired outputs: {unknown}.  "
            f"Valid: {sorted(VALID_OUTPUTS)}"
        )

    warnings: List[str] = []
    tuning: List[str] = []
    explanation_parts: List[str] = []

    # --- A. Hardware selection -----------------------------------------------
    if belt_kind_e in (BeltKind.RIP,):
        flow = "rip"
        explanation_parts.append(
            "RIP/inductance belt detected --- using the RIP parameter "
            "profile.  Depth remains relative unless a calibration "
            "reference is supplied."
        )
    elif belt_kind_e in (BeltKind.PIEZO, BeltKind.PVDF):
        flow = "piezo"
        explanation_parts.append(
            "Piezo/PVDF belt detected --- using the piezo/PVDF parameter "
            "profile.  Depth outputs are relative and depend on the sensor, "
            "placement, coupling, and processing settings."
        )
    else:
        flow = "piezo"
        warnings.append(
            "Belt type is unknown.  Reusing the piezo/PVDF parameter profile "
            "as an explicit fallback; this does not establish that the "
            "profile is optimal or safest for the unidentified sensor.  "
            "Specify the hardware type when known."
        )
        explanation_parts.append(
            "Unknown belt type --- using the documented piezo/PVDF fallback "
            "profile."
        )

    # Dual-RIP
    sensor_layout = SensorLayout.SINGLE_BELT
    if n_belts == 2:
        if belt_kind_e == BeltKind.RIP:
            sensor_layout = SensorLayout.DUAL_RIP
            explanation_parts.append(
                "Dual RIP belts detected --- thorax/abdomen channels will be "
                "preserved separately; sum, phase, and asynchrony analysis enabled."
            )
        else:
            warnings.append(
                "Dual-belt analysis is only supported for RIP/inductance belts.  "
                "Processing as single-belt (primary channel)."
            )
    elif n_belts < 1 or n_belts > 2:
        raise ValueError(f"n_belts must be 1 or 2; got {n_belts}.")

    # --- B. Desired outputs --------------------------------------------------
    allowed: List[str] = ["rr", "relative_depth", "sqi", "confidence", "artifact_flags"]

    if "breath_timing" in desired:
        allowed.append("breath_timing")

    if "rvt" in desired:
        allowed.append("rvt")
        explanation_parts.append(
            "RVT (respiratory volume per time) will be computed as amplitude / "
            "cycle duration.  This is a relative measure."
        )

    if "calibrated_volume" in desired:
        if not calibration_available:
            warnings.append(
                "Calibrated volume was requested but no calibration reference "
                "is available.  Downgrading to relative depth.  To enable "
                "calibrated output, provide a reference signal and set "
                "calibration_available=True."
            )
        else:
            allowed.append("calibrated_volume")
            explanation_parts.append(
                "Calibration reference is available --- the calibration branch "
                "will be enabled.  Calibrated estimates are clearly marked."
            )

    # Dual-RIP outputs
    for out in ("dual_rip_phase", "dual_rip_asynchrony", "paradoxical_flag"):
        if out in desired:
            if sensor_layout != SensorLayout.DUAL_RIP:
                warnings.append(
                    f"'{out}' requires dual RIP belts.  Not available with "
                    f"current setup ({sensor_layout.value})."
                )
            else:
                allowed.append(out)

    # Apnea candidates
    if "apnea_candidates" in desired:
        allowed.append("apnea_candidates")
        warnings.append(
            "Apnea candidates are unvalidated exploratory algorithm events, "
            "not a screening test or clinical diagnosis."
        )

    # --- C. Context ----------------------------------------------------------
    if mode_e == AnalysisMode.SLEEP:
        tuning.append("Longer windows (60s) for stable low-rate estimation.")
        tuning.append("Lower frequency band to capture slow breathing.")
        tuning.append("Apnea-aware logic is active; prolonged pauses are flagged.")
    elif mode_e == AnalysisMode.SPEECH:
        tuning.append("Irregular timing is tolerated; waveform asymmetry expected.")
        tuning.append("Slope-based onset detection is prioritized.")
        tuning.append("Amplitude interpretation should be cautious during speech.")
    elif mode_e == AnalysisMode.AMBULATORY:
        tuning.append("Stricter SQI thresholds to reject motion-contaminated windows.")
        tuning.append("Stronger motion rejection; consider providing a motion proxy.")
        if motion_proxy_available:
            tuning.append("Motion proxy is available and will be used for artifact rejection.")
    elif mode_e == AnalysisMode.REST:
        tuning.append("Moderate windows; lower noise expected at rest.")
        tuning.append("Conservative filter band suitable for quiet breathing.")

    # --- D. Calibration ------------------------------------------------------
    compute_rvt = "rvt" in desired
    calib_enabled = calibration_available and "calibrated_volume" in desired

    # --- Build config --------------------------------------------------------
    overrides = {
        "compute_rvt": compute_rvt,
        "calibration_enabled": calib_enabled,
        "return_breath_table": True,
        "return_window_table": True,
        "return_diagnostics": True,
    }
    if sensor_layout == SensorLayout.DUAL_RIP:
        overrides["dual_compute_sum"] = True
        overrides["dual_compute_phase"] = True

    cfg = make_config(
        belt_kind=belt_kind_e,
        mode=mode_e,
        sensor_layout=sensor_layout,
        location=loc_e,
        overrides=overrides,
    )

    explanation = "  ".join(explanation_parts)

    return AnalysisRecommendation(
        recommended_flow=flow,
        recommended_config=cfg,
        allowed_outputs=sorted(set(allowed)),
        warnings=warnings,
        tuning_priorities=tuning,
        explanation=explanation,
    )
