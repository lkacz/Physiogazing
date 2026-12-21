"""
Calibration module for respbelt.

Calibration is **optional, never silent**.  It requires an explicit
reference signal or calibration procedure.  Without calibration, the
package reports relative depth / excursion only and refuses to claim
calibrated volume.

Calibrated outputs are clearly separated from default relative outputs.
The calibration model stores metadata indicating its status and provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from respbelt.models import CalibrationStatus


# ---------------------------------------------------------------------------
# Calibration model
# ---------------------------------------------------------------------------

@dataclass
class CalibrationModel:
    """Fitted calibration mapping from belt excursion to volume.

    This is a simple linear model (``volume = slope * belt + intercept``)
    by default.  The design allows extension to polynomial or nonlinear
    models, but the current implementation is deliberately simple.

    Attributes
    ----------
    status : CalibrationStatus
        Whether this model was successfully fitted.
    slope : float
        Gain (volume units / belt units).
    intercept : float
        Offset.
    r_squared : float
        Coefficient of determination from the calibration fit.
    n_calibration_samples : int
        Number of paired samples used for fitting.
    belt_unit : str
        Unit of the belt signal (e.g. ``"V"``, ``"AU"``).
    reference_unit : str
        Unit of the reference signal (e.g. ``"mL"``, ``"L"``).
    metadata : dict
        Arbitrary provenance metadata.
    """

    status: CalibrationStatus = CalibrationStatus.UNCALIBRATED
    slope: float = float("nan")
    intercept: float = float("nan")
    r_squared: float = float("nan")
    n_calibration_samples: int = 0
    belt_unit: str = "AU"
    reference_unit: str = "mL"
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

def fit_calibration(
    belt_signal: np.ndarray,
    reference_signal: np.ndarray,
    *,
    belt_unit: str = "AU",
    reference_unit: str = "mL",
    min_samples: int = 30,
    metadata: Optional[Dict[str, Any]] = None,
) -> CalibrationModel:
    """Fit a linear calibration model from belt excursion to reference volume.

    Parameters
    ----------
    belt_signal : ndarray
        Belt excursion signal (or per-breath amplitudes).
    reference_signal : ndarray
        Corresponding reference volume signal (e.g. spirometer).
    belt_unit, reference_unit : str
        Unit labels stored in the model for traceability.
    min_samples : int
        Minimum number of finite paired samples required.
    metadata : dict, optional
        Extra provenance information.

    Returns
    -------
    CalibrationModel
        Fitted model with ``status == CALIBRATED`` on success,
        ``FAILED`` on failure.

    Raises
    ------
    TypeError
        If inputs are not array-like.
    ValueError
        If arrays have different lengths or fewer than *min_samples*
        paired finite values.
    """
    if belt_signal is None or reference_signal is None:
        raise TypeError(
            "Both belt_signal and reference_signal must be provided "
            "for calibration."
        )

    belt = np.asarray(belt_signal, dtype=np.float64).ravel()
    ref = np.asarray(reference_signal, dtype=np.float64).ravel()

    if belt.shape != ref.shape:
        raise ValueError(
            f"belt_signal length ({len(belt)}) != reference_signal length "
            f"({len(ref)})."
        )

    # Keep only paired finite values
    mask = np.isfinite(belt) & np.isfinite(ref)
    n_valid = int(mask.sum())

    if n_valid < min_samples:
        return CalibrationModel(
            status=CalibrationStatus.FAILED,
            n_calibration_samples=n_valid,
            belt_unit=belt_unit,
            reference_unit=reference_unit,
            metadata=metadata or {},
        )

    x = belt[mask]
    y = ref[mask]

    # Ordinary least squares
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    ss_xx = float(np.sum((x - x_mean) ** 2))
    if ss_xx < 1e-30:
        return CalibrationModel(
            status=CalibrationStatus.FAILED,
            n_calibration_samples=n_valid,
            belt_unit=belt_unit,
            reference_unit=reference_unit,
            metadata={"reason": "zero variance in belt signal"},
        )

    slope = float(np.sum((x - x_mean) * (y - y_mean)) / ss_xx)
    intercept = y_mean - slope * x_mean

    # R-squared
    y_pred = slope * x + intercept
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r_sq = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else float("nan")

    return CalibrationModel(
        status=CalibrationStatus.CALIBRATED,
        slope=slope,
        intercept=intercept,
        r_squared=r_sq,
        n_calibration_samples=n_valid,
        belt_unit=belt_unit,
        reference_unit=reference_unit,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------

def apply_calibration(
    belt_signal: np.ndarray,
    model: CalibrationModel,
) -> np.ndarray:
    """Apply a fitted calibration model to transform belt signal to volume.

    Parameters
    ----------
    belt_signal : ndarray
        Raw or amplitude values from the belt.
    model : CalibrationModel
        Previously fitted calibration model.

    Returns
    -------
    ndarray
        Calibrated volume values.

    Raises
    ------
    ValueError
        If the model was not successfully calibrated.
    """
    if model.status != CalibrationStatus.CALIBRATED:
        raise ValueError(
            f"Cannot apply calibration: model status is {model.status.value!r}.  "
            f"A successfully fitted calibration model is required."
        )
    arr = np.asarray(belt_signal, dtype=np.float64)
    return model.slope * arr + model.intercept


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def validate_calibration_request(
    calibration_enabled: bool,
    reference_signal: Optional[np.ndarray],
) -> None:
    """Raise if calibration is requested without a reference.

    Called early in the processing pipeline to fail fast.
    """
    if calibration_enabled and reference_signal is None:
        raise ValueError(
            "calibration_enabled=True but no reference_signal was provided.  "
            "Calibrated volume outputs require a reference signal (e.g. "
            "spirometer) or explicit calibration model."
        )
