"""
Diagnostic plotting utilities for respbelt.

All plots are optional (require matplotlib).  They are functional tools
for validation and debugging, not publication figures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np

if TYPE_CHECKING:
    import matplotlib.figure
    from respbelt.models import RespBeltResult


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualization.  "
            "Install it with: pip install matplotlib"
        )


def _analysis_fs(result: "RespBeltResult") -> float:
    fs = float(getattr(result, "analysis_fs", float("nan")))
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"analysis_fs must be positive and finite, got {fs!r}.")
    return fs


def _input_fs(result: "RespBeltResult") -> float:
    """Sampling rate of the RAW signal stored in the diagnostics bundle.

    ``DiagnosticsBundle.raw_signal`` is captured before the optional
    resample to ``analysis_fs``, so plotting it on the analysis time
    axis stretches or squeezes it.  Raise rather than fall back to
    ``analysis_fs`` -- that fallback IS the wrong axis.
    """
    metadata = getattr(result, "metadata", None) or {}
    if "input_fs" not in metadata:
        raise ValueError(
            "result.metadata['input_fs'] is required to plot the raw signal "
            "on a correct time axis (raw_signal is stored at the input rate, "
            "before resampling to analysis_fs)."
        )
    fs = float(metadata["input_fs"])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"input_fs must be positive and finite, got {fs!r}.")
    return fs


def _time_axis(values: np.ndarray, fs: float) -> np.ndarray:
    return np.arange(len(values), dtype=np.float64) / fs


def _valid_indices(indices: object, n: int) -> np.ndarray:
    if indices is None or n <= 0:
        return np.array([], dtype=int)
    try:
        arr = np.asarray(indices, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=int)
    finite = np.isfinite(arr)
    if not bool(np.any(finite)):
        return np.array([], dtype=int)
    integer_like = np.zeros_like(finite, dtype=bool)
    integer_like[finite] = arr[finite] == np.floor(arr[finite])
    valid = finite & integer_like
    if not bool(np.any(valid)):
        return np.array([], dtype=int)
    idx = arr[valid].astype(int)
    return idx[(idx >= 0) & (idx < n)]


def _safe_int_index(value: Any, default: int = -1) -> int:
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(scalar) or not scalar.is_integer():
        return default
    return int(scalar)


def _safe_duration_samples(value: Any, fs: float) -> int:
    try:
        duration = float(value)
    except (TypeError, ValueError):
        return 0
    if not np.isfinite(duration) or duration <= 0:
        return 0
    return int(duration * fs)


def _aligned_finite_xy(
    x_values: np.ndarray,
    y_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_values, dtype=np.float64).reshape(-1)
    y = np.asarray(y_values, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    if n == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    x = x[:n]
    y = y[:n]
    finite = np.isfinite(x) & np.isfinite(y)
    return x[finite], y[finite]


def _window_midpoint_mask(
    table: Any,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    missing = [
        col
        for col in ("time_start_sec", "time_end_sec")
        if not hasattr(table, "columns") or col not in table.columns
    ]
    if missing:
        raise ValueError(
            f"{context} requires window table column(s): {', '.join(missing)}."
        )

    start = np.asarray(table["time_start_sec"], dtype=np.float64).reshape(-1)
    end = np.asarray(table["time_end_sec"], dtype=np.float64).reshape(-1)
    n = min(len(start), len(end))
    if n == 0:
        raise ValueError(f"{context} has no window rows to plot.")

    t_mid = (start[:n] + end[:n]) / 2.0
    valid = np.isfinite(t_mid)
    if not bool(np.any(valid)):
        raise ValueError(f"{context} has no finite window midpoints to plot.")
    return t_mid[valid], valid, n


def _window_column_values(
    table: Any,
    column: str,
    valid: np.ndarray,
    n: int,
    *,
    context: str,
) -> np.ndarray:
    if not hasattr(table, "columns") or column not in table.columns:
        raise ValueError(f"{context} requires window table column '{column}'.")
    values = np.asarray(table[column], dtype=np.float64).reshape(-1)
    if len(values) < n:
        padded = np.full(n, np.nan, dtype=np.float64)
        padded[:len(values)] = values
        values = padded
    else:
        values = values[:n]
    return values[valid]


def _optional_window_column_values(
    table: Any,
    column: str,
    valid: np.ndarray,
    n: int,
) -> np.ndarray | None:
    if not hasattr(table, "columns") or column not in table.columns:
        return None
    values = np.asarray(table[column], dtype=np.float64).reshape(-1)
    if len(values) < n:
        padded = np.full(n, np.nan, dtype=np.float64)
        padded[:len(values)] = values
        values = padded
    else:
        values = values[:n]
    return values[valid]


def _coerce_bool_values(values: Any, n: int) -> np.ndarray:
    out = np.zeros(max(n, 0), dtype=bool)
    if values is None or n <= 0:
        return out
    try:
        arr = np.asarray(values).reshape(-1)
    except (TypeError, ValueError):
        return out
    take = min(len(arr), n)
    if take == 0:
        return out
    if np.issubdtype(arr.dtype, np.number):
        numeric = np.asarray(arr[:take], dtype=np.float64)
        out[:take] = np.isfinite(numeric) & (numeric != 0)
    else:
        out[:take] = np.asarray(arr[:take], dtype=bool)
    return out


def _heatmap_extent(t_mid: np.ndarray, n_rows: int) -> list[float]:
    x0 = float(np.min(t_mid))
    x1 = float(np.max(t_mid))
    if x0 == x1:
        x0 -= 0.5
        x1 += 0.5
    return [x0, x1, n_rows - 0.5, -0.5]


# ---------------------------------------------------------------------------
# Raw vs cleaned
# ---------------------------------------------------------------------------

def plot_raw_vs_cleaned(
    result: RespBeltResult,
    *,
    time_range: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (14, 5),
) -> "matplotlib.figure.Figure":
    """Overlay raw and cleaned (filtered) signals.

    Parameters
    ----------
    result : RespBeltResult
        Processing result (must have diagnostics with raw_signal).
    time_range : tuple of float, optional
        (start_sec, end_sec) to zoom in.
    figsize : tuple
        Figure size.
    """
    plt = _require_matplotlib()
    diag = result.diagnostics
    if diag is None or diag.raw_signal is None:
        raise ValueError("Diagnostics with raw_signal not available.  "
                         "Re-run with return_diagnostics=True.")

    fs = _analysis_fs(result)
    raw_fs = _input_fs(result)
    raw = np.asarray(diag.raw_signal, dtype=np.float64).reshape(-1)
    cleaned = np.asarray(result.cleaned_signal, dtype=np.float64).reshape(-1)

    # The raw trace lives on the INPUT sample grid; only the cleaned
    # trace is at analysis_fs.  Sharing one axis stretched the raw
    # panel by input_fs/analysis_fs (4x for a 200 Hz belt at the
    # 50 Hz default), so events lined up with the wrong time.
    t_raw = _time_axis(raw, raw_fs)
    t_clean = _time_axis(cleaned, fs)

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    axes[0].plot(t_raw, raw, linewidth=0.5, color="gray", label=f"Raw ({raw_fs:g} Hz)")
    axes[0].set_ylabel("Raw amplitude")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Raw vs Cleaned Signal")

    axes[1].plot(
        t_clean, cleaned, linewidth=0.5, color="steelblue",
        label=f"Cleaned ({fs:g} Hz)",
    )
    axes[1].set_ylabel("Filtered amplitude")
    axes[1].set_xlabel("Time (s)")
    axes[1].legend(loc="upper right")

    if time_range:
        axes[1].set_xlim(time_range)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Peaks and troughs
# ---------------------------------------------------------------------------

def plot_peaks_troughs(
    result: RespBeltResult,
    *,
    time_range: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (14, 4),
) -> "matplotlib.figure.Figure":
    """Show detected peaks and troughs on the cleaned signal."""
    plt = _require_matplotlib()
    diag = result.diagnostics
    if diag is None:
        raise ValueError("Diagnostics not available.")

    fs = _analysis_fs(result)
    sig = np.asarray(result.cleaned_signal, dtype=np.float64).reshape(-1)
    t = _time_axis(sig, fs)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, sig, linewidth=0.5, color="steelblue", label="Cleaned")

    peak_idx = _valid_indices(diag.peak_indices, len(sig))
    if len(peak_idx) > 0:
        ax.plot(
            peak_idx / fs,
            sig[peak_idx],
            "rv", markersize=5, label="Peaks",
        )
    trough_idx = _valid_indices(diag.trough_indices, len(sig))
    if len(trough_idx) > 0:
        ax.plot(
            trough_idx / fs,
            sig[trough_idx],
            "g^", markersize=5, label="Troughs",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Detected Peaks and Troughs")
    ax.legend(loc="upper right")

    if time_range:
        ax.set_xlim(time_range)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Breath segmentation
# ---------------------------------------------------------------------------

def plot_breath_segmentation(
    result: RespBeltResult,
    *,
    max_breaths: int = 20,
    figsize: tuple[float, float] = (14, 4),
) -> "matplotlib.figure.Figure":
    """Colour-coded breath segmentation on the signal."""
    plt = _require_matplotlib()
    import matplotlib.colors as mcolors

    if result.breath_records is None or len(result.breath_records) == 0:
        raise ValueError("No breath records available.")

    fs = _analysis_fs(result)
    sig = np.asarray(result.cleaned_signal, dtype=np.float64).reshape(-1)
    t = _time_axis(sig, fs)

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(t, sig, linewidth=0.5, color="gray", alpha=0.5)

    colors = list(mcolors.TABLEAU_COLORS.values())
    breaths = result.breath_records[:max_breaths]
    for i, br in enumerate(breaths):
        if len(sig) == 0:
            break
        c = colors[i % len(colors)]
        # trough_idx == -1 sentinel means this breath has no trailing trough
        # (last peak in recording).  Use insp_onset_idx as a fallback span.
        peak_idx = _safe_int_index(getattr(br, "peak_idx", -1))
        trough_idx = _safe_int_index(getattr(br, "trough_idx", -1))
        onset_idx = _safe_int_index(getattr(br, "insp_onset_idx", peak_idx), peak_idx)
        if trough_idx < 0:
            start = onset_idx
            end = peak_idx
        else:
            start = trough_idx
            end = trough_idx + _safe_duration_samples(
                getattr(br, "cycle_duration_sec", 0.0), fs,
            )
        start = int(np.clip(start, 0, max(len(sig) - 1, 0)))
        end = min(max(end, start + 1), len(sig) - 1)
        ax.axvspan(start / fs, end / fs, alpha=0.15, color=c)
        if br.valid:
            if 0 <= peak_idx < len(sig):
                ax.plot(peak_idx / fs, sig[peak_idx], "rv", markersize=4)
            if 0 <= trough_idx < len(sig):
                ax.plot(trough_idx / fs, sig[trough_idx], "g^", markersize=4)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(f"Breath Segmentation (first {len(breaths)} breaths)")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# RR over time
# ---------------------------------------------------------------------------

def plot_rr_over_time(
    result: RespBeltResult,
    *,
    show_components: bool = True,
    figsize: tuple[float, float] = (14, 4),
) -> "matplotlib.figure.Figure":
    """Respiratory rate estimates over time."""
    plt = _require_matplotlib()
    wt = result.window_table
    if wt is None or wt.empty:
        raise ValueError("Window table not available.")

    fig, ax = plt.subplots(figsize=figsize)
    t_mid, valid_rows, n_rows = _window_midpoint_mask(
        wt, context="Respiratory rate plot",
    )
    rr_fused = _window_column_values(
        wt, "rr_fused_bpm", valid_rows, n_rows,
        context="Respiratory rate plot",
    )

    ax.plot(t_mid, rr_fused, "k-o", markersize=3, linewidth=1.5, label="Fused RR")

    if show_components:
        components = [
            ("rr_td_bpm", "b--", "TD"),
            ("rr_fd_bpm", "r--", "FD"),
            ("rr_xcorr_bpm", "g--", "XCorr"),
        ]
        for column, style, label in components:
            values = _optional_window_column_values(wt, column, valid_rows, n_rows)
            if values is not None:
                ax.plot(t_mid, values, style, alpha=0.5, linewidth=0.8, label=label)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Respiratory Rate (breaths/min)")
    ax.set_title("Respiratory Rate Over Time")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# SQI / confidence
# ---------------------------------------------------------------------------

def plot_quality_over_time(
    result: RespBeltResult,
    *,
    figsize: tuple[float, float] = (14, 5),
) -> "matplotlib.figure.Figure":
    """SQI, confidence, and artifact flags over time."""
    plt = _require_matplotlib()
    wt = result.window_table
    if wt is None or wt.empty:
        raise ValueError("Window table not available.")

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    t_mid, valid_rows, n_rows = _window_midpoint_mask(
        wt, context="Quality plot",
    )
    sqi = _window_column_values(
        wt, "sqi", valid_rows, n_rows, context="Quality plot",
    )
    confidence = _window_column_values(
        wt, "confidence", valid_rows, n_rows, context="Quality plot",
    )

    # SQI + confidence
    axes[0].plot(t_mid, sqi, "b-o", markersize=2, label="SQI")
    axes[0].plot(t_mid, confidence, "g-s", markersize=2, label="Confidence")
    axes[0].axhline(0.3, color="red", linestyle="--", alpha=0.5, label="Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend(loc="lower right")
    axes[0].set_title("Signal Quality and Confidence")

    # Artifact flags heatmap
    flag_cols = [c for c in wt.columns if c.startswith("artifact_")]
    if flag_cols:
        flag_data = np.vstack(
            [
                _coerce_bool_values(wt[col], n_rows)[valid_rows].astype(float)
                for col in flag_cols
            ]
        )
        axes[1].imshow(
            flag_data,
            aspect="auto",
            cmap="Reds",
            interpolation="nearest",
            extent=_heatmap_extent(t_mid, len(flag_cols)),
        )
        axes[1].set_yticks(range(len(flag_cols)))
        axes[1].set_yticklabels([c.replace("artifact_", "") for c in flag_cols], fontsize=7)
        axes[1].set_title("Artifact Flags")
    else:
        axes[1].set_yticks([])
        axes[1].set_title("Artifact Flags")
    axes[1].set_xlabel("Time (s)")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Dual-RIP phase
# ---------------------------------------------------------------------------

def plot_dual_rip(
    result: RespBeltResult,
    *,
    time_range: Optional[tuple[float, float]] = None,
    figsize: tuple[float, float] = (14, 7),
) -> "matplotlib.figure.Figure":
    """Thorax vs abdomen signals and phase relationship (dual RIP)."""
    plt = _require_matplotlib()
    diag = result.diagnostics

    if result.cleaned_thorax_signal is None or result.cleaned_abdomen_signal is None:
        raise ValueError("Dual-RIP signals not available.")

    fs = _analysis_fs(result)
    thor = np.asarray(result.cleaned_thorax_signal, dtype=np.float64).reshape(-1)
    abd = np.asarray(result.cleaned_abdomen_signal, dtype=np.float64).reshape(-1)
    t_thor = _time_axis(thor, fs)
    t_abd = _time_axis(abd, fs)

    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    axes[0].plot(t_thor, thor, "b-", linewidth=0.5, label="Thorax")
    axes[0].plot(t_abd, abd, "r-", linewidth=0.5, label="Abdomen")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")
    axes[0].set_title("Dual RIP: Thorax vs Abdomen")

    if diag is not None and diag.sum_signal is not None:
        sum_signal = np.asarray(diag.sum_signal, dtype=np.float64).reshape(-1)
        t_sum = _time_axis(sum_signal, fs)
        axes[1].plot(t_sum, sum_signal, "k-", linewidth=0.5, label="Sum")
        axes[1].set_ylabel("Sum amplitude")
        axes[1].legend(loc="upper right")

    pt = result.dual_rip_phase_table
    if pt is not None and not pt.empty:
        t_mid, valid_rows, n_rows = _window_midpoint_mask(
            pt, context="Dual-RIP phase plot",
        )
        phase = _window_column_values(
            pt, "phase_angle_deg", valid_rows, n_rows,
            context="Dual-RIP phase plot",
        )
        axes[2].plot(t_mid, phase, "ko-", markersize=3)
        axes[2].axhline(90, color="orange", linestyle="--", alpha=0.5, label="Paradoxical threshold")
        axes[2].axhline(-90, color="orange", linestyle="--", alpha=0.5)
        if hasattr(pt, "columns") and "paradoxical" in pt.columns:
            paradox_mask = _coerce_bool_values(pt["paradoxical"], n_rows)[valid_rows]
        else:
            paradox_mask = np.zeros(len(t_mid), dtype=bool)
        marker_mask = paradox_mask & np.isfinite(phase)
        if bool(np.any(marker_mask)):
            axes[2].scatter(
                t_mid[marker_mask],
                phase[marker_mask],
                color="red", zorder=5, s=30, label="Paradoxical",
            )
        axes[2].set_ylabel("Phase angle (deg)")
        axes[2].set_xlabel("Time (s)")
        axes[2].legend(loc="upper right")

    if time_range:
        axes[-1].set_xlim(time_range)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Calibration fit
# ---------------------------------------------------------------------------

def plot_calibration_fit(
    belt_amplitudes: np.ndarray,
    reference_volumes: np.ndarray,
    model: object,
    *,
    figsize: tuple[float, float] = (7, 6),
) -> "matplotlib.figure.Figure":
    """Scatter plot of calibration fit: belt amplitude vs reference volume."""
    plt = _require_matplotlib()
    from respbelt.calibration import CalibrationModel

    if not isinstance(model, CalibrationModel):
        raise TypeError("model must be a CalibrationModel.")

    belt, reference = _aligned_finite_xy(belt_amplitudes, reference_volumes)
    if len(belt) == 0:
        raise ValueError("No finite paired calibration samples to plot.")

    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(belt, reference, alpha=0.5, s=15, label="Data")

    if np.isfinite(model.slope) and np.isfinite(model.intercept):
        x_line = np.linspace(
            float(np.min(belt)),
            float(np.max(belt)),
            100,
        )
        y_line = model.slope * x_line + model.intercept
        ax.plot(x_line, y_line, "r-", linewidth=2, label=f"Fit (R²={model.r_squared:.3f})")

    ax.set_xlabel(f"Belt amplitude ({model.belt_unit})")
    ax.set_ylabel(f"Reference volume ({model.reference_unit})")
    ax.set_title("Calibration Fit")
    ax.legend()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Summary dashboard
# ---------------------------------------------------------------------------

def plot_summary_dashboard(
    result: RespBeltResult,
    *,
    figsize: tuple[float, float] = (16, 10),
) -> "matplotlib.figure.Figure":
    """4-panel summary: signal + peaks, RR, depth, quality."""
    plt = _require_matplotlib()
    fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)

    fs = _analysis_fs(result)
    sig = np.asarray(result.cleaned_signal, dtype=np.float64).reshape(-1)
    t = _time_axis(sig, fs)
    diag = result.diagnostics

    # Panel 1: cleaned signal + peaks
    axes[0].plot(t, sig, linewidth=0.4, color="steelblue")
    if diag is not None and diag.peak_indices is not None:
        pk = _valid_indices(diag.peak_indices, len(sig))
        axes[0].plot(pk / fs, sig[pk], "rv", markersize=3)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Respiratory Belt Analysis Summary")

    wt = result.window_table
    if wt is not None and not wt.empty:
        t_mid, valid_rows, n_rows = _window_midpoint_mask(
            wt, context="Summary dashboard",
        )

        # Panel 2: RR
        rr_fused = _optional_window_column_values(
            wt, "rr_fused_bpm", valid_rows, n_rows,
        )
        if rr_fused is not None:
            axes[1].plot(t_mid, rr_fused, "k-o", markersize=2, linewidth=1)
        axes[1].set_ylabel("RR (bpm)")

        # Panel 3: relative depth
        depth_rel = _optional_window_column_values(
            wt, "depth_rel", valid_rows, n_rows,
        )
        if depth_rel is not None:
            axes[2].plot(t_mid, depth_rel, "m-s", markersize=2, linewidth=1)
        axes[2].set_ylabel("Relative depth")

        # Panel 4: SQI
        sqi = _optional_window_column_values(wt, "sqi", valid_rows, n_rows)
        confidence = _optional_window_column_values(
            wt, "confidence", valid_rows, n_rows,
        )
        if sqi is not None:
            axes[3].plot(t_mid, sqi, "b-", linewidth=1, label="SQI")
        if confidence is not None:
            axes[3].plot(t_mid, confidence, "g--", linewidth=1, label="Confidence")
        axes[3].axhline(0.3, color="red", linestyle=":", alpha=0.5)
        axes[3].set_ylabel("Score")
        axes[3].set_ylim(-0.05, 1.05)
        if sqi is not None or confidence is not None:
            axes[3].legend(loc="lower right", fontsize=8)

    axes[3].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig
