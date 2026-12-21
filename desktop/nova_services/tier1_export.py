"""Tier 1 beats / breaths CSV exporter.

Pre-audit (2026-04-13) the Tier 1 primary artefacts -- R-peak times,
beat annotations (N/E/A), breath peak times, breath amplitudes -- only
lived inside the binary `.tier1.npz` cache.  The exported CSV/XLSX
contained the DERIVED IBI/HR series with artifact-flagged beats already
filtered out, so a reviewer could not reproduce the IBI statistics from
the raw ECG without rerunning the pipeline.

This module emits a small, documented per-recording CSV alongside the
existing wide export so reviewers / external scripts can verify the
beat-level provenance.
"""

from __future__ import annotations

import csv
import io
import logging
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from nova_services.tier1_annotations import interval_valid_mask
from nova_services.tier1_model import (
    ECGDetectionResult,
    PPGDetectionResult,
    RespiratoryResult,
)

logger = logging.getLogger(__name__)


def _csv_sanitise(value: Any) -> str:
    """Defend against CSV formula injection (CVE-class = / + / - / @ prefix).

    Any free-text field written to CSV must be prefixed with a single
    quote when it begins with one of these characters; otherwise
    Excel/LibreOffice interpret the cell as a formula and may exfil
    data when opened.  Mirrors nova_services.export_service._csv_safe.
    """
    if value is None:
        return ""
    s = str(value)
    if s and s[0] in ("=", "+", "-", "@"):
        return "'" + s
    return s


def _atomic_write_csv(path: Path, rows: list[list[Any]], header: tuple[str, ...]) -> int:
    """Write CSV atomically via temp-file + os.replace.

    Prevents partial-file corruption when the process is killed mid-
    write (Windows network shares, user-initiated cancel).  Returns
    the number of DATA rows (excluding header).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
            writer.writerow(header)
            for row in rows:
                writer.writerow(row)
        os.replace(tmp, path)
        return len(rows)
    except OSError:
        # Best-effort tmp cleanup on failure.
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


_ECG_BEATS_HEADER = (
    "signal_id",
    "beat_index",
    "sample_index",
    "time_sec",
    "ibi_ms",
    "hr_bpm",
    "annotation",
    "manual_edit_applied",
    "tier1_interval_included",
    "tier1_rate_included",
)

_RESP_BREATHS_HEADER = (
    "signal_id",
    "breath_index",
    "sample_index",
    "time_sec",
    "insp_onset_sec",
    "trough_sec",
    "interval_sec",
    "rate_bpm",
    "annotation",
    "amplitude_au",
    "sqi",
    "rvt_au_per_sec",
    "context_label",
    "is_sigh",
    "sigh_amplitude_ratio_to_baseline",
    "manual_edit_applied",
)

_PPG_PULSES_HEADER = (
    "signal_id",
    "pulse_index",
    "sample_index",
    "time_sec",
    "ppi_ms",
    "hr_bpm",
    "annotation",
    "manual_edit_applied",
    "tier1_interval_included",
    "tier1_rate_included",
)


def _opt_float(value: Any) -> str:
    """Format a possibly-NaN float for CSV; empty for NaN/missing."""
    if value is None:
        return ""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(v):
        return ""
    return repr(v) if abs(v) < 1e-3 or abs(v) >= 1e7 else f"{v:.6f}"


def _safe_int(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return ""


def write_ecg_beats_csv(
    path: str | Path,
    results: dict[str, ECGDetectionResult],
) -> Path:
    """Write per-channel R-peak rows for every ECG result in *results*.

    One row per detected beat across all channels, sorted by signal_id
    then beat_index.  Empty results contribute zero rows but are still
    valid input.

    Returns the resolved output path.  Creates parent directories.
    """
    out = Path(path)
    rows: list[list[Any]] = []
    for sig_id in sorted(results.keys()):
        r = results[sig_id]
        n = int(getattr(r, "n_beats", len(r.r_peak_indices)))
        if n == 0:
            continue
        params = r.processing_params or {}
        edits_applied = bool(params.get("manual_edits_applied", False))
        ibi = r.ibi_ms
        hr = r.hr_bpm
        annots = r.beat_annotations
        included = interval_valid_mask(annots)
        for i in range(n):
            # IBI/HR are aligned to the SECOND beat of each pair: row
            # i references the IBI ending at beat i (so beat 0 has
            # no IBI).  This matches the convention used elsewhere
            # in the pipeline and is documented in the header.
            if i == 0:
                ibi_val = ""
                hr_val = ""
            else:
                ibi_val = _opt_float(ibi[i - 1] if (i - 1) < len(ibi) else None)
                hr_val = _opt_float(hr[i - 1] if (i - 1) < len(hr) else None)
            rows.append([
                sig_id,
                str(i),
                _safe_int(r.r_peak_indices[i]),
                _opt_float(r.r_peak_times_sec[i]),
                ibi_val,
                hr_val,
                _csv_sanitise(annots[i]) if i < len(annots) else "",
                "1" if edits_applied else "0",
                str(int(included[i - 1])) if i else "",
                str(int(included[i - 1] and np.isfinite(hr[i - 1]))) if i else "",
            ])
    n_rows = _atomic_write_csv(out, rows, _ECG_BEATS_HEADER)
    logger.info("Wrote %d ECG beat rows to %s", n_rows, out)
    return out


def write_resp_breaths_csv(
    path: str | Path,
    results: dict[str, RespiratoryResult],
) -> Path:
    """Write per-channel breath peak rows for every respiratory result.

    Writes atomically (temp + os.replace) so an interrupted run never
    leaves a half-written file.  Free-text context_label is passed
    through ``_csv_sanitise`` to defend against formula injection.

    Columns include the Batch T extended per-breath detail (sqi,
    rvt_au_per_sec, insp_onset_sec, trough_sec, context_label) that
    reviewers need to reproduce sigh amplitudes and validate the SQI
    gate.  All amplitude / RVT columns are explicitly labelled ``_au``
    (arbitrary units) to make clear they are not calibrated tidal
    volume on single-belt recordings.
    """
    out = Path(path)
    rows: list[list[Any]] = []
    for sig_id in sorted(results.keys()):
        r = results[sig_id]
        n = int(getattr(r, "n_breaths", len(r.breath_peak_indices)))
        if n == 0:
            continue
        params = r.processing_params or {}
        edits_applied = bool(params.get("manual_edits_applied", False))
        intervals = r.breath_intervals_sec
        rates = r.breath_rate_bpm
        annots = r.breath_annotations
        amps = r.breath_amplitudes
        has_amps = amps is not None and len(amps) >= n
        # Batch T extended per-breath detail.
        insp_onset = getattr(r, "breath_insp_onset_sec", None)
        trough_t = getattr(r, "breath_trough_sec", None)
        sqi_vals = getattr(r, "breath_sqi", None)
        rvt_vals = getattr(r, "breath_rvt", None)
        ctx_labels = getattr(r, "breath_context_label", None)
        has_insp = insp_onset is not None and len(insp_onset) >= n
        has_trough = trough_t is not None and len(trough_t) >= n
        has_sqi = sqi_vals is not None and len(sqi_vals) >= n
        has_rvt = rvt_vals is not None and len(rvt_vals) >= n
        has_ctx = ctx_labels is not None and len(ctx_labels) >= n
        # Sigh flags and amplitude ratios (respbelt primary path only;
        # NeuroKit2 / scipy_legacy paths leave these as None).
        sigh_flags = getattr(r, "is_sigh", None)
        sigh_ratios = getattr(r, "sigh_amplitude_ratios", None)
        has_sigh = (
            sigh_flags is not None and len(sigh_flags) >= n
            and sigh_ratios is not None and len(sigh_ratios) >= n
        )
        for i in range(n):
            if i == 0:
                iv = ""
                rv = ""
            else:
                iv = _opt_float(intervals[i - 1] if (i - 1) < len(intervals) else None)
                rv = _opt_float(rates[i - 1] if (i - 1) < len(rates) else None)
            if has_sigh:
                is_sigh_str = "1" if bool(sigh_flags[i]) else "0"
                sigh_ratio_str = _opt_float(sigh_ratios[i])
            else:
                is_sigh_str = ""
                sigh_ratio_str = ""
            rows.append([
                sig_id,
                str(i),
                _safe_int(r.breath_peak_indices[i]),
                _opt_float(r.breath_peak_times_sec[i]),
                _opt_float(insp_onset[i]) if has_insp else "",
                _opt_float(trough_t[i]) if has_trough else "",
                iv,
                rv,
                _csv_sanitise(annots[i]) if i < len(annots) else "",
                _opt_float(amps[i]) if has_amps else "",
                _opt_float(sqi_vals[i]) if has_sqi else "",
                _opt_float(rvt_vals[i]) if has_rvt else "",
                _csv_sanitise(ctx_labels[i]) if has_ctx else "",
                is_sigh_str,
                sigh_ratio_str,
                "1" if edits_applied else "0",
            ])
    n_rows = _atomic_write_csv(out, rows, _RESP_BREATHS_HEADER)
    logger.info("Wrote %d respiratory breath rows to %s", n_rows, out)
    return out


def write_ppg_pulses_csv(
    path: str | Path,
    results: dict[str, PPGDetectionResult],
) -> Path:
    """Write per-channel pulse peak rows for every PPG result."""
    out = Path(path)
    rows: list[list[Any]] = []
    for sig_id in sorted(results.keys()):
        r = results[sig_id]
        n = int(getattr(r, "n_pulses", len(r.pulse_peak_indices)))
        if n == 0:
            continue
        params = r.processing_params or {}
        edits_applied = bool(params.get("manual_edits_applied", False))
        ppi = r.ppi_ms
        hr = r.hr_bpm
        annots = r.beat_annotations
        included = interval_valid_mask(annots) & np.isfinite(ppi)
        for i in range(n):
            if i == 0:
                pv = ""
                hv = ""
            else:
                pv = _opt_float(ppi[i - 1] if (i - 1) < len(ppi) else None)
                hv = _opt_float(hr[i - 1] if (i - 1) < len(hr) else None)
            rows.append([
                sig_id,
                str(i),
                _safe_int(r.pulse_peak_indices[i]),
                _opt_float(r.pulse_peak_times_sec[i]),
                pv,
                hv,
                _csv_sanitise(annots[i]) if i < len(annots) else "",
                "1" if edits_applied else "0",
                str(int(included[i - 1])) if i else "",
                str(int(included[i - 1] and np.isfinite(hr[i - 1]))) if i else "",
            ])
    n_rows = _atomic_write_csv(out, rows, _PPG_PULSES_HEADER)
    logger.info("Wrote %d PPG pulse rows to %s", n_rows, out)
    return out


def _csv_to_xlsx(csv_path: Path, xlsx_path: Path) -> Path:
    """Convert an existing per-recording CSV into an XLSX file with the
    same rows.  Uses pandas + openpyxl (already required project deps).

    SPSS / Stata workflows that import .xlsx see a fully-typed sheet
    instead of having to coerce the text CSV.  Writes atomically
    (temp + replace).  Empty CSV produces an XLSX with only the
    header row.
    """
    import pandas as pd
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    tmp = xlsx_path.with_suffix(xlsx_path.suffix + ".tmp")
    try:
        with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="rows")
        os.replace(tmp, xlsx_path)
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return xlsx_path


def write_tier1_artefacts(
    output_dir: str | Path,
    *,
    ecg_results: dict[str, ECGDetectionResult] | None = None,
    resp_results: dict[str, RespiratoryResult] | None = None,
    ppg_results: dict[str, PPGDetectionResult] | None = None,
    write_xlsx: bool = False,
) -> dict[str, Path]:
    """Write all available Tier 1 artefacts as separate CSVs.

    When ``write_xlsx=True`` an XLSX sibling of each CSV is also
    emitted (Batch Z).  SPSS/Stata users prefer .xlsx imports because
    column types are preserved without manual coercion.

    Returns a dict mapping artefact name to the written file path.
    Empty / None category dicts are skipped.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    if ecg_results:
        written["ecg_beats"] = write_ecg_beats_csv(
            out_dir / "tier1_ecg_beats.csv", ecg_results,
        )
        if write_xlsx:
            written["ecg_beats_xlsx"] = _csv_to_xlsx(
                written["ecg_beats"], out_dir / "tier1_ecg_beats.xlsx",
            )
    if resp_results:
        written["resp_breaths"] = write_resp_breaths_csv(
            out_dir / "tier1_resp_breaths.csv", resp_results,
        )
        if write_xlsx:
            written["resp_breaths_xlsx"] = _csv_to_xlsx(
                written["resp_breaths"], out_dir / "tier1_resp_breaths.xlsx",
            )
    if ppg_results:
        written["ppg_pulses"] = write_ppg_pulses_csv(
            out_dir / "tier1_ppg_pulses.csv", ppg_results,
        )
        if write_xlsx:
            written["ppg_pulses_xlsx"] = _csv_to_xlsx(
                written["ppg_pulses"], out_dir / "tier1_ppg_pulses.xlsx",
            )
    return written
