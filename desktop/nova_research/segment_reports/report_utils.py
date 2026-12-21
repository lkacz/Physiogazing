"""
Shared utilities for segment report emitters (HTML, Markdown).

Consolidates _json_safe, _sanitise_stats, _format_value, and the
canonical LITERATURE_REFERENCES list so that all emitters share a
single implementation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import math

import numpy as np


# ── Literature references ────────────────────────────────────────────
# Ordered list of (tag, full_citation) tuples.  Tags are short keys
# used in inline comments; full_citation is the APA-style reference.

LITERATURE_REFERENCES: List[Tuple[str, str]] = [
    (
        "TaskForce1996",
        "Task Force of the European Society of Cardiology and the North American "
        "Society of Pacing and Electrophysiology (1996). Heart rate variability: "
        "standards of measurement, physiological interpretation and clinical use. "
        "Circulation, 93(5), 1043-1065. doi:10.1161/01.CIR.93.5.1043",
    ),
    (
        "Maestri2005",
        "Maestri, R., Pinna, G. D., Robbi, E., Capomolla, S., & La Rovere, "
        "M. T. (2005). Noninvasive measurement of blood pressure variability: "
        "accuracy of the Finometer monitor and comparison with the Finapres "
        "device. Physiological Measurement, 26(6), 1125-1136. "
        "doi:10.1088/0967-3334/26/6/021",
    ),
    (
        "Mena2005",
        "Mena, L., Pintos, S., Queipo, N. V., Aizpurua, J. A., Maestre, G., & "
        "Sulbaran, T. (2005). A reliable index for the prognostic significance of "
        "blood pressure variability. Journal of Hypertension, 23(3), 505-511. "
        "doi:10.1097/01.hjh.0000160205.81652.5a",
    ),
    (
        "Brennan2001",
        "Brennan, M., Palaniswami, M., & Kamen, P. (2001). Do existing measures "
        "of Poincare plot geometry reflect nonlinear features of heart rate "
        "variability? IEEE Transactions on Biomedical Engineering, 48(11), "
        "1342-1347. doi:10.1109/10.959330",
    ),
    (
        "Richman2000",
        "Richman, J. S., & Moorman, J. R. (2000). Physiological time-series "
        "analysis using approximate entropy and sample entropy. American Journal "
        "of Physiology-Heart and Circulatory Physiology, 278(6), H2039-H2049. "
        "doi:10.1152/ajpheart.2000.278.6.H2039",
    ),
    (
        "Yentes2013",
        "Yentes, J. M., Hunt, N., Schmid, K. K., Kaipust, J. P., McGrath, "
        "D., & Stergiou, N. (2013). The appropriate use of approximate "
        "entropy and sample entropy with short data sets. Annals of "
        "Biomedical Engineering, 41(2), 349-365. "
        "doi:10.1007/s10439-012-0668-3",
    ),
    (
        "StaussRarick2011",
        "Stauss, H. M., & Rarick, K. R. (2011). Overestimation of mean heart "
        "rate by the arithmetic average of beat-by-beat sampled heart rate "
        "values. The Open Hypertension Journal, 4, 33-40. "
        "doi:10.2174/1876526201104010033",
    ),
    (
        "Lipponen2019",
        "Lipponen, J. A., & Tarvainen, M. P. (2019). A robust algorithm for "
        "heart rate variability time series artefact correction using novel "
        "beat classification. Journal of Medical Engineering & Technology, "
        "43(3), 173-181. doi:10.1080/03091902.2019.1640306",
    ),
    (
        "Li2009",
        "Li, Q., Mark, R. G., & Clifford, G. D. (2009). Artificial arterial "
        "blood pressure artifact models and an evaluation of a robust blood "
        "pressure and heart rate estimator. BioMedical Engineering OnLine, 8, 13. "
        "doi:10.1186/1475-925X-8-13",
    ),
    (
        "Shaffer2017",
        "Shaffer, F., & Ginsberg, J. P. (2017). An overview of heart rate "
        "variability metrics and norms. Frontiers in Public Health, 5, 258. "
        "doi:10.3389/fpubh.2017.00258",
    ),
    (
        "Schaefer2013",
        "Schäfer, A., & Vagedes, J. (2013). How accurate is pulse rate "
        "variability as an estimate of heart rate variability? A review on "
        "studies comparing photoplethysmographic technology with an "
        "electrocardiogram. International Journal of Cardiology, 166(1), "
        "15-29. doi:10.1016/j.ijcard.2012.03.119",
    ),
    (
        "Tarvainen2002",
        "Tarvainen, M. P., Ranta-aho, P. O., & Karjalainen, P. A. (2002). An "
        "advanced detrending method with application to HRV analysis. IEEE "
        "Transactions on Biomedical Engineering, 49(2), 172-175. "
        "doi:10.1109/10.979357",
    ),
    (
        "Schwert1989",
        "Schwert, G. W. (1989). Tests for unit roots: a Monte Carlo "
        "investigation. Journal of Business & Economic Statistics, 7(2), 147-159. "
        "doi:10.1080/07350015.1989.10509723",
    ),
    (
        "PolitisRomano1992",
        "Politis, D. N., & Romano, J. P. (1992). A circular block resampling "
        "procedure for stationary data. In R. LePage & L. Billard (Eds.), "
        "Exploring the Limits of Bootstrap (pp. 263-270). Wiley.",
    ),
    (
        "Makowski2021",
        "Makowski, D., Pham, T., Lau, Z. J., Brammer, J. C., Lespinasse, F., "
        "Pham, H., Sch\u00f6lzel, C., & Chen, S. H. A. (2021). NeuroKit2: "
        "A Python toolbox for neurophysiological signal processing. Behavior "
        "Research Methods, 53, 1689-1696. doi:10.3758/s13428-020-01516-y",
    ),
    (
        "Khodadad2018",
        "Khodadad, D., Nordebo, S., Müller, B., Waldmann, A., Yerworth, R., "
        "Becher, T., et al. (2018). Optimized breath detection algorithm in "
        "electrical impedance tomography. Physiological Measurement, 39(9), "
        "094001. doi:10.1088/1361-6579/aad7e6",
    ),
    (
        "Elgendi2013",
        "Elgendi, M., Norton, I., Brearley, M., Abbott, D., & Schuurmans, D. "
        "(2013). Systolic peak detection in acceleration photoplethysmograms "
        "measured from emergency responders in tropical conditions. PLOS ONE, "
        "8(10), e76585. doi:10.1371/journal.pone.0076585",
    ),
    (
        "Birn2006",
        "Birn, R. M., Diamond, J. B., Smith, M. A., & Bandettini, P. A. "
        "(2006). Separating respiratory-variation-related fluctuations from "
        "neuronal-activity-related fluctuations in fMRI. NeuroImage, 31(4), "
        "1536-1548. doi:10.1016/j.neuroimage.2006.02.048",
    ),
    (
        "MacIntyre2023",
        "MacIntyre, A. D., & Werner, R. (2023). An automatic method for speech "
        "breathing annotation. Proceedings of the 34th Conference on "
        "Electronic Speech Signal Processing, 103-110. "
        "doi:10.17863/CAM.101454",
    ),
    (
        "Cherniack1981",
        "Cherniack, N. S., von Euler, C., Głogowska, M., & Homma, I. (1981). "
        "Characteristics and rate of occurrence of spontaneous and provoked "
        "augmented breaths. Acta Physiologica Scandinavica, 111(3), 349-360. "
        "doi:10.1111/j.1748-1716.1981.tb06747.x",
    ),
    (
        "Vlemincx2013",
        "Vlemincx, E., Abelson, J. L., Lehrer, P. M., Davenport, P. W., Van "
        "Diest, I., & Van den Bergh, O. (2013). Respiratory variability and "
        "sighing: a psychophysiological reset model. Biological Psychology, "
        "93(1), 24-32. doi:10.1016/j.biopsycho.2012.12.001",
    ),
    (
        "Tamura2014",
        "Tamura, T., Maeda, Y., Sekine, M., & Yoshida, M. (2014). Wearable "
        "photoplethysmographic sensors\u2014past and present. Electronics, 3(2), "
        "282-302. doi:10.3390/electronics3020282",
    ),
    (
        "Gorgolewski2016",
        "Gorgolewski, K. J., Auer, T., Calhoun, V. D., Craddock, R. C., Das, "
        "S., Duff, E. P., ... & Poldrack, R. A. (2016). The brain imaging "
        "data structure, a format for organizing and describing outputs of "
        "neuroimaging experiments. Scientific Data, 3, 160044. "
        "doi:10.1038/sdata.2016.44",
    ),
    (
        "JeuneBEP029",
        "Jeung, S., Cockx, H., Appelhoff, S., Berg, T., Gramann, K., "
        "Grothkopp, S., ... & Welzel, J. (2024). Motion-BIDS: an extension "
        "to the brain imaging data structure to organize motion data for "
        "reproducible research. Scientific Data, 11, 716. "
        "doi:10.1038/s41597-024-03559-8",
    ),
]


def json_safe(value: Any) -> Any:
    """Convert numpy types, NaN, and Inf to JSON-safe Python types.

    Both ``NaN`` and ``Inf``/``-Inf`` are mapped to ``None`` because
    they are not valid JSON values (``json.dumps`` emits the non-standard
    tokens ``NaN`` / ``Infinity`` which most parsers reject).
    """
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        v = float(value)
        if not math.isfinite(v):
            return None
        return v
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sanitise_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Make a stats dict JSON-safe by converting numpy types."""
    return {k: json_safe(v) for k, v in stats.items()}


def format_value(
    val: Any,
    precision: int | None = None,
    key: str | None = None,
) -> str:
    """Format a value for display.

    Parameters
    ----------
    val : Any
        The value to format.
    precision : int | None
        Study-wide precision override for floats.
    key : str | None
        Metric key name (e.g. ``"sbp_mean"``).  When provided and
        *precision* is ``None``, per-metric precision from the schema
        is used instead of the legacy heuristic.
    """
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "N/A"
        if precision is not None:
            return f"{val:.{precision}f}"
        # Per-metric precision from schema (consistent with CSV/XLSX)
        if key is not None:
            from nova_research.segment_reports.schema import _resolve_precision
            resolved = _resolve_precision(key)
            if resolved is not None:
                if resolved == 0:
                    return str(int(round(val)))
                return f"{val:.{resolved}f}"
        # Fallback: 3 decimal places (schema default)
        return f"{val:.3f}"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    return str(val)
