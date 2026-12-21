"""
Confidence-aware fusion of respiratory rate estimates.

Combines time-domain, frequency-domain, and autocorrelation-based RR
estimates into a single fused value, guided by per-estimator quality
signals and the configured fusion policy.

The fusion logic is NOT a fixed-weight average.  It adapts to signal
conditions:

- Trust time-domain when morphology is good (clear peaks/troughs).
- Trust frequency-domain when morphology is poor but spectral
  concentration is strong.
- Incorporate autocorrelation when it corroborates the other estimators.
- Downweight or reject windows with large inter-estimator disagreement.
"""

from __future__ import annotations

import numpy as np

from respbelt.config import FusionPolicy, RespBeltConfig


def fuse_rr_estimates(
    rr_td: float,
    rr_fd: float,
    rr_xcorr: float,
    *,
    morphology_score: float,
    spectral_concentration: float,
    acorr_peak: float,
    config: RespBeltConfig,
    rr_td_trough: float = float("nan"),
) -> float:
    """Fuse RR estimates into a single value.

    Parameters
    ----------
    rr_td, rr_fd, rr_xcorr : float
        Per-estimator respiratory rates (breaths/min).  NaN if unavailable.
    rr_td_trough : float, optional
        Trough-based time-domain RR (NK2 ``rsp_rate(method='trough')``
        equivalent). When finite and sufficiently concordant, it is averaged
        with rr_td to form the configured combined TD estimate. Default NaN
        preserves the legacy behaviour
        for callers that haven't been updated.
    morphology_score : float
        Waveform regularity score from quality module (0--1, 1 = good).
    spectral_concentration : float
        Fraction of PSD in the dominant peak neighbourhood (0--1).
    acorr_peak : float
        Autocorrelation peak value (0--1).
    config : RespBeltConfig
        Processing configuration.

    Returns
    -------
    float
        Fused RR in breaths/min, or NaN if no reliable estimate is
        available.
    """
    policy = config.fusion_policy
    max_disagree = config.estimator_disagreement_bpm

    # Combine peak-based and trough-based TD using an explicit software
    # heuristic. If only one is finite, use that one; if both
    # are finite and agree within max_disagree, average; if they
    # disagree sharply, prefer the trough estimate. This choice has not
    # been externally validated as generally superior.
    if np.isfinite(rr_td) and np.isfinite(rr_td_trough):
        if abs(rr_td - rr_td_trough) <= max_disagree:
            rr_td_combined = 0.5 * (rr_td + rr_td_trough)
        else:
            rr_td_combined = rr_td_trough
    elif np.isfinite(rr_td_trough):
        rr_td_combined = rr_td_trough
    else:
        rr_td_combined = rr_td

    estimates = {"td": rr_td_combined, "fd": rr_fd, "xcorr": rr_xcorr}
    valid = {k: v for k, v in estimates.items() if np.isfinite(v)}

    if len(valid) == 0:
        return float("nan")

    if len(valid) == 1:
        return next(iter(valid.values()))

    # Check disagreement
    vals = np.array(list(valid.values()))
    spread = float(np.ptp(vals))

    if spread > max_disagree * 2.5:
        # Severe disagreement --- pick the single most trustworthy
        return _pick_most_trusted(valid, morphology_score, spectral_concentration, acorr_peak, policy)

    # --- Policy-specific fusion ---

    if policy == FusionPolicy.TD_PREFERRED:
        return _td_preferred(valid, morphology_score, spectral_concentration, acorr_peak, max_disagree)

    if policy == FusionPolicy.FD_PREFERRED:
        return _fd_preferred(valid, morphology_score, spectral_concentration, acorr_peak, max_disagree)

    if policy == FusionPolicy.XCORR_PREFERRED:
        return _xcorr_preferred(valid, morphology_score, spectral_concentration, acorr_peak, max_disagree)

    if policy == FusionPolicy.MEDIAN:
        return float(np.median(vals))

    # Default: CONFIDENCE_WEIGHTED
    return _confidence_weighted(valid, morphology_score, spectral_concentration, acorr_peak)


# ---------------------------------------------------------------------------
# Internal strategies
# ---------------------------------------------------------------------------

def _td_preferred(
    valid: dict[str, float],
    morph: float,
    spectral: float,
    acorr: float,
    max_disagree: float,
) -> float:
    """Trust TD when morphology is good; fall back to FD otherwise."""
    if "td" in valid and morph >= 0.4:
        anchor = valid["td"]
        # If FD agrees, average them for stability
        if "fd" in valid and abs(valid["fd"] - anchor) < max_disagree:
            w_td = 0.6 + 0.2 * morph
            w_fd = 1.0 - w_td
            return w_td * anchor + w_fd * valid["fd"]
        return anchor
    # Morphology poor --- fall back to FD
    if "fd" in valid and spectral >= 0.2:
        return valid["fd"]
    # Last resort
    return float(np.median(list(valid.values())))


def _fd_preferred(
    valid: dict[str, float],
    morph: float,
    spectral: float,
    acorr: float,
    max_disagree: float,
) -> float:
    """Trust FD when spectral concentration is good; fall back to TD."""
    if "fd" in valid and spectral >= 0.2:
        anchor = valid["fd"]
        if "td" in valid and abs(valid["td"] - anchor) < max_disagree:
            w_fd = 0.6 + 0.2 * spectral
            w_td = 1.0 - w_fd
            return w_fd * anchor + w_td * valid["td"]
        return anchor
    if "td" in valid and morph >= 0.3:
        return valid["td"]
    return float(np.median(list(valid.values())))


def _xcorr_preferred(
    valid: dict[str, float],
    morph: float,
    spectral: float,
    acorr: float,
    max_disagree: float,
) -> float:
    """Prioritize xcorr under the SPEECH preset, then fall back to FD
    and TD. This ordering is a Physiogazing research heuristic."""
    if "xcorr" in valid and acorr >= 0.3:
        anchor = valid["xcorr"]
        # If FD agrees, average them for stability
        if "fd" in valid and abs(valid["fd"] - anchor) < max_disagree:
            w_xc = 0.6 + 0.2 * acorr
            w_fd = 1.0 - w_xc
            return w_xc * anchor + w_fd * valid["fd"]
        return anchor
    # Xcorr not strong enough -- fall back to FD if spectrally concentrated
    if "fd" in valid and spectral >= 0.2:
        return valid["fd"]
    # Last resort: TD
    if "td" in valid and morph >= 0.3:
        return valid["td"]
    return float(np.median(list(valid.values())))


def _confidence_weighted(
    valid: dict[str, float],
    morph: float,
    spectral: float,
    acorr: float,
) -> float:
    """Weight each estimator by its confidence proxy."""
    weights: dict[str, float] = {}
    if "td" in valid:
        weights["td"] = 0.3 + 0.5 * morph  # 0.3 base + morphology bonus
    if "fd" in valid:
        weights["fd"] = 0.3 + 0.5 * spectral
    if "xcorr" in valid:
        weights["xcorr"] = 0.2 + 0.4 * acorr

    total_w = sum(weights.values())
    if total_w < 1e-10:
        return float(np.median(list(valid.values())))

    fused = sum(valid[k] * weights[k] for k in weights) / total_w
    return float(fused)


def _pick_most_trusted(
    valid: dict[str, float],
    morph: float,
    spectral: float,
    acorr: float,
    policy: FusionPolicy,
) -> float:
    """Under severe disagreement, pick the single most trustworthy estimate."""
    trust: dict[str, float] = {}
    if "td" in valid:
        trust["td"] = morph
    if "fd" in valid:
        trust["fd"] = spectral
    if "xcorr" in valid:
        trust["xcorr"] = acorr

    # Bias toward the policy-preferred estimator
    if policy == FusionPolicy.TD_PREFERRED and "td" in trust:
        trust["td"] += 0.1
    elif policy == FusionPolicy.FD_PREFERRED and "fd" in trust:
        trust["fd"] += 0.1
    elif policy == FusionPolicy.XCORR_PREFERRED and "xcorr" in trust:
        trust["xcorr"] += 0.1

    best_key = max(trust, key=trust.get)  # type: ignore[arg-type]
    return valid[best_key]
