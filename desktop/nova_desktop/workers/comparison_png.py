"""
Comparison PNG artifact generation.

Creates per-session, per-signal waveform comparison plots (raw vs corrected)
and a ``comparison_plots_manifest.json``.

Directory::

    <saved_csv_stem>_session_signal_comparison_png/

File naming::

    participant_<token>__session_<token>__signal_<token>__raw_vs_corrected.png
    participant_<token>__session_<token>__signal_<token>__segments_only_raw_vs_corrected.png
    participant_<token>__session_<token>__invalid_export_payload.png
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

from nova_services.diagnostic_recorder import diag


class ComparisonPngRealityError(RuntimeError):
    """Raised when a PNG cannot be drawn to match the exported statistics.

    Never swallowed: rendering a plot that disagrees with the exported CSV
    is a dual reality, so the whole comparison-PNG step aborts instead.
    """


def _sanitize_token(value: str) -> str:
    """Sanitize a value for use in a filename token."""
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value)).strip("_")


def _seg_boundary(seg: Any, attr: str) -> float:
    """Extract a segment boundary (start_sec or stop_sec) without fallback.

    Raises
    ------
    ValueError
        If the boundary attribute is missing or None.
    """
    if hasattr(seg, attr):
        val = getattr(seg, attr)
    elif isinstance(seg, dict):
        val = seg.get(attr)
    else:
        val = None

    if val is None:
        raise ValueError(
            f"Segment {seg!r} is missing required boundary '{attr}'.  "
            f"All segments must have both 'start_sec' and 'stop_sec'."
        )
    return float(val)


def _coerce_bool_mask(
    mask: Any,
    n: int,
    *,
    name: str,
) -> np.ndarray | None:
    if mask is None:
        return None
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    if arr.size == n:
        return arr.copy()

    logger.warning(
        "Comparison PNG %s mask length (%d) does not match signal length (%d); "
        "using the overlapping prefix.",
        name,
        arr.size,
        n,
    )
    out = np.zeros(n, dtype=bool)
    count = min(n, arr.size)
    if count > 0:
        out[:count] = arr[:count]
    return out


def _aligned_signal_arrays(signal: Any) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    bool,
]:
    t = np.asarray(getattr(signal, "x_time_sec", []), dtype=float).reshape(-1)
    y_orig = np.asarray(getattr(signal, "y_original", []), dtype=float).reshape(-1)
    raw_clean = getattr(signal, "y_cleaned", None)
    has_cleaned = raw_clean is not None
    y_clean = (
        np.asarray(raw_clean, dtype=float).reshape(-1)
        if has_cleaned
        else y_orig
    )

    n = min(t.size, y_orig.size, y_clean.size)
    if n == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
            has_cleaned,
        )
    if t.size != n or y_orig.size != n or y_clean.size != n:
        logger.warning(
            "Comparison PNG signal array lengths differ for %s: "
            "time=%d raw=%d cleaned=%d; plotting overlapping prefix.",
            getattr(signal, "signal_id", "unknown"),
            t.size,
            y_orig.size,
            y_clean.size,
        )
    return t[:n], y_orig[:n], y_clean[:n], has_cleaned


def _segments_for_signal_clock(
    segments: list[Any],
    signal: Any,
    source_delays: dict[str, float] | None,
) -> list[Any]:
    if not source_delays:
        return list(segments or [])
    from nova_services.segment_source import shift_segment_for_source

    shifted: list[Any] = []
    source_tag = getattr(signal, "source", "")
    for seg in segments or []:
        try:
            effective = shift_segment_for_source(seg, source_tag, source_delays)
        except Exception as exc:
            raise ComparisonPngRealityError(
                "Failed to shift a segment to the source clock for the "
                f"comparison PNG (source={source_tag!r}). Refusing to draw "
                "unshifted segment boundaries that would diverge from the "
                "exported CSV statistics."
            ) from exc
        if effective is not None:
            shifted.append(effective)
    return shifted


def _user_exclusion_mask(
    t: np.ndarray,
    user_exclusion_regions: list[Any] | None,
    signal_id: str = "",
    source_delay: float = 0.0,
) -> np.ndarray:
    mask = np.zeros(len(t), dtype=bool)
    if len(t) == 0 or not user_exclusion_regions:
        return mask
    from nova_services.user_exclusions import signal_exclusion_regions

    try:
        regions = signal_exclusion_regions(user_exclusion_regions, signal_id, source_delay)
    except Exception as exc:
        raise ComparisonPngRealityError(
            "Failed to normalise user exclusion regions for the comparison "
            "PNG. Refusing to render excluded data as included; the PNG "
            "would diverge from the exported CSV statistics."
        ) from exc
    for region in regions:
        mask |= (t >= float(region.start_sec)) & (t < float(region.stop_sec))
    return mask


def generate_comparison_pngs(
    base_path: str | Path,
    payloads: list[dict[str, Any]],
    signals_by_session: dict[str, dict[str, Any]],
    segment_defs_by_session: dict[str, list] | None = None,
    qc_beat_masks_by_session: dict[str, dict[str, Any]] | None = None,
    user_exclusions_by_session: dict[str, list[Any]] | None = None,
    source_delays_by_session: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Generate comparison PNG plots for all sessions.

    Parameters
    ----------
    base_path : str | Path
        Path to the primary export CSV (used for directory naming).
    payloads : list[dict]
        Session export payloads (from build_session_export_payload).
    signals_by_session : dict[str, dict[str, SignalSeries]]
        Map from session_key to dict of signal_id -> SignalSeries.
    segment_defs_by_session : dict[str, list[SegmentDef]] | None
        Optional segment definitions per session.
    qc_beat_masks_by_session : dict[str, dict[str, np.ndarray]] | None
        Optional per-signal QC beat masks per session.  Same masks that
        were applied to the export statistics, so the PNG can visualise
        which beats were excluded by QC.
    user_exclusions_by_session : dict[str, list] | None
        Optional per-recording user analysis-exclusion regions.
    source_delays_by_session : dict[str, dict[str, float]] | None
        Optional per-recording source delays used to shift segment windows
        onto each signal's clock.

    Returns
    -------
    dict
        The comparison_plots_manifest.json payload.
    """
    base = Path(base_path)
    png_dir = base.parent / f"{base.stem}_session_signal_comparison_png"
    png_dir.mkdir(parents=True, exist_ok=True)

    files_generated: list[dict[str, Any]] = []
    files_failed: list[dict[str, Any]] = []
    sessions_generated = 0
    generated_signal_keys: set[tuple[str, str]] = set()
    invalid_sessions = 0

    # Expected plot counts, so the caller can reconcile what was written
    # against what was requested without re-deriving the arithmetic.
    expected_files = 0
    expected_signals = 0
    for payload in payloads:
        if payload.get("status", "ok") != "ok":
            continue
        expected_key = payload.get("session_key", "unknown")
        signal_map = (signals_by_session or {}).get(expected_key, {})
        n_signals = len(signal_map or {})
        n_views = 2 if (segment_defs_by_session or {}).get(expected_key) else 1
        expected_files += n_signals * n_views
        expected_signals += n_signals

    for payload in payloads:
        session_key = payload.get("session_key", "unknown")
        status = payload.get("status", "ok")
        row = payload.get("row", {})

        participant = _sanitize_token(
            row.get("participant_id", session_key.split("|")[0] if "|" in session_key else session_key)
        )
        session_token = _sanitize_token(
            row.get("measurement_date", session_key.split("|")[1] if "|" in session_key else session_key)
        )

        if status != "ok":
            # Invalid session placeholder
            filename = f"participant_{participant}__session_{session_token}__invalid_export_payload.png"
            try:
                _write_invalid_placeholder(png_dir / filename, session_key, payload.get("errors", []))
                files_generated.append({
                    "file_name": filename,
                    "session_key": session_key,
                    "signal": None,
                    "view": "invalid_session",
                    "status": "error",
                    "details": str(payload.get("errors", [])),
                })
                invalid_sessions += 1
            except Exception as exc:
                logger.warning("Failed to write invalid placeholder for %s: %s", session_key, exc)
                files_failed.append({
                    "file_name": filename,
                    "session_key": session_key,
                    "signal": None,
                    "view": "invalid_session",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                })
            continue

        signals = signals_by_session.get(session_key, {})
        if not signals:
            continue

        sessions_generated += 1
        segments = (segment_defs_by_session or {}).get(session_key, [])
        qc_masks = (qc_beat_masks_by_session or {}).get(session_key, {})
        user_exclusions = (user_exclusions_by_session or {}).get(session_key, [])
        source_delays = (source_delays_by_session or {}).get(session_key, {})

        for sig_id, signal in signals.items():
            signal_token = _sanitize_token(sig_id)
            sig_qc = qc_masks.get(sig_id)
            signal_file_written = False

            # Full-session comparison
            full_name = (
                f"participant_{participant}__session_{session_token}"
                f"__signal_{signal_token}__raw_vs_corrected.png"
            )
            try:
                _write_comparison_plot(
                    png_dir / full_name, signal, segments,
                    view="full_session", qc_flags=sig_qc,
                    user_exclusion_regions=user_exclusions,
                    source_delays=source_delays,
                )
                if (png_dir / full_name).exists():
                    files_generated.append({
                        "file_name": full_name,
                        "session_key": session_key,
                        "signal": sig_id,
                        "view": "full_session",
                    })
                    signal_file_written = True
            except ComparisonPngRealityError:
                raise
            except Exception as exc:
                logger.warning("Failed to write PNG %s: %s", full_name, exc)
                files_failed.append({
                    "file_name": full_name,
                    "session_key": session_key,
                    "signal": sig_id,
                    "view": "full_session",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                })

            # Segments-only comparison
            if segments:
                seg_name = (
                    f"participant_{participant}__session_{session_token}"
                    f"__signal_{signal_token}__segments_only_raw_vs_corrected.png"
                )
                try:
                    _write_comparison_plot(
                        png_dir / seg_name, signal, segments,
                        view="segments_only", qc_flags=sig_qc,
                        user_exclusion_regions=user_exclusions,
                        source_delays=source_delays,
                    )
                    if (png_dir / seg_name).exists():
                        files_generated.append({
                            "file_name": seg_name,
                            "session_key": session_key,
                            "signal": sig_id,
                            "view": "segments_only",
                        })
                        signal_file_written = True
                except ComparisonPngRealityError:
                    raise
                except Exception as exc:
                    logger.warning("Failed to write segments PNG %s: %s", seg_name, exc)
                    files_failed.append({
                        "file_name": seg_name,
                        "session_key": session_key,
                        "signal": sig_id,
                        "view": "segments_only",
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    })
            if signal_file_written:
                generated_signal_keys.add((str(session_key), str(sig_id)))

    # Write manifest
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_export_csv": str(base),
        "output_dir": str(png_dir),
        "files_generated": len(files_generated),
        "plots_generated": len(files_generated) - invalid_sessions,
        "expected_files": expected_files,
        "expected_signals": expected_signals,
        "sessions_generated": sessions_generated,
        "signals_generated": len(generated_signal_keys),
        "invalid_sessions_generated": invalid_sessions,
        "files_failed": len(files_failed),
        "files": files_generated,
        "failures": files_failed,
    }

    manifest_path = png_dir / "comparison_plots_manifest.json"
    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str, ensure_ascii=False)
    except Exception as exc:
        logger.warning("Failed to write comparison manifest: %s", exc)
        # The manifest cannot record its own failure, so it must reach the
        # caller through the returned dict instead.
        files_failed.append({
            "file_name": manifest_path.name,
            "session_key": None,
            "signal": None,
            "view": "manifest",
            "error": str(exc),
            "error_type": type(exc).__name__,
        })
        manifest["files_failed"] = len(files_failed)

    logger.info(
        "Generated %d comparison PNGs in %s",
        len(files_generated), png_dir,
    )
    return manifest


def _write_comparison_plot(
    filepath: Path,
    signal: Any,
    segments: list,
    view: str = "full_session",
    qc_flags: np.ndarray | None = None,
    user_exclusion_regions: list[Any] | None = None,
    source_delays: dict[str, float] | None = None,
) -> None:
    """Write a raw vs corrected comparison plot to PNG.

    The segment boundary convention matches the statistics code exactly:
    half-open interval ``[start_sec, stop_sec)`` — so the PNG shows
    precisely the data points that were included in the exported metrics.

    Parameters
    ----------
    qc_flags : np.ndarray | None
        Per-beat QC exclusion mask (True = excluded by QC).  Same array
        that was passed to ``compute_heterogeneous_segment_results`` so
        the PNG visualises exactly which beats were excluded from stats.
    user_exclusion_regions : list | None
        User-defined analysis-exclusion regions applied to segment metrics.
    source_delays : dict[str, float] | None
        Source-delay map used to shift segment windows for this signal.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for comparison PNG generation but is "
            "not installed.  Install it with:  pip install matplotlib"
        )

    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    try:
        t, y_orig, y_clean, has_cleaned = _aligned_signal_arrays(signal)
        plot_segments = _segments_for_signal_clock(
            segments,
            signal,
            source_delays,
        )

        if view == "segments_only" and plot_segments:
            # Mask to segment regions only — half-open [start, stop) to
            # match compute_segment_masks() in segments.py.
            mask = np.zeros(len(t), dtype=bool)
            for seg in plot_segments:
                s = _seg_boundary(seg, "start_sec")
                e = _seg_boundary(seg, "stop_sec")
                mask |= (t >= s) & (t < e)
            t_plot = t[mask]
            y_orig_plot = y_orig[mask]
            y_clean_plot = y_clean[mask]
        else:
            t_plot = t
            y_orig_plot = y_orig
            y_clean_plot = y_clean

        # Guard: empty data after masking
        if len(t_plot) == 0:
            axes[0].text(
                0.5, 0.5, "No data points within segment boundaries",
                ha="center", va="center", fontsize=12, color="gray",
                transform=axes[0].transAxes,
            )
            axes[0].set_title(f"{getattr(signal, 'name', 'Signal')} — Raw vs Corrected")
            axes[1].text(
                0.5, 0.5, "No data points within segment boundaries",
                ha="center", va="center", fontsize=12, color="gray",
                transform=axes[1].transAxes,
            )
            plt.tight_layout()
            fig.savefig(str(filepath), dpi=150, bbox_inches="tight")
            return

        # Dual-reality tracking: log data used for display (after empty guard)
        diag.reality("display", "comparison_png", {
            "signal_id": getattr(signal, "signal_id", "unknown"),
            "view": view,
            "boundary_convention": "half_open_[start,stop)",
            "n_points_included": len(t_plot),
        }, data_array=y_clean_plot)

        # Raw
        axes[0].plot(t_plot, y_orig_plot, color="#2196F3", linewidth=0.5, alpha=0.8)
        axes[0].set_ylabel("Raw")
        axes[0].set_title(f"{getattr(signal, 'name', 'Signal')} — Raw vs Corrected")

        # Corrected
        axes[1].plot(t_plot, y_clean_plot, color="#4CAF50", linewidth=0.5, alpha=0.8)
        corrected_label = "Corrected" if has_cleaned else "Corrected (no cleaning applied)"
        axes[1].set_ylabel(corrected_label)
        axes[1].set_xlabel("Time (sec)")

        # Mark segments
        for seg in plot_segments:
            s = _seg_boundary(seg, "start_sec")
            e = _seg_boundary(seg, "stop_sec")
            for ax in axes:
                ax.axvspan(s, e, alpha=0.1, color="orange")

        # Build segment mask for filtering markers to segment-only view.
        # Uses the same half-open convention as the data mask above.
        seg_mask = None
        if view == "segments_only" and plot_segments:
            seg_mask = np.zeros(len(t), dtype=bool)
            for seg in plot_segments:
                s = _seg_boundary(seg, "start_sec")
                e = _seg_boundary(seg, "stop_sec")
                seg_mask |= (t >= s) & (t < e)

        # ── Exclusion markers ──────────────────────────────────────
        # The statistics code (compute_segment_masks) classifies each
        # in-segment point into exactly one bucket:
        #   valid | excluded (outlier+QC) | missing_anchor (structural)
        # We mark each exclusion type with a distinct symbol on the raw
        # panel so the PNG shows the same reality as the CSV counts.

        struct_mask = _coerce_bool_mask(
            getattr(signal, "structural_missing_mask", None),
            len(t),
            name="structural_missing",
        )
        outlier_flags = _coerce_bool_mask(
            getattr(signal, "outlier_flags", None),
            len(t),
            name="outlier",
        )
        qc_flags = _coerce_bool_mask(qc_flags, len(t), name="qc")
        user_excluded = _user_exclusion_mask(
            t, user_exclusion_regions, getattr(signal, "signal_id", ""),
            (source_delays or {}).get(getattr(signal, "source", ""), 0.0),
        )
        if seg_mask is not None:
            user_excluded = user_excluded & seg_mask

        # Mark structural missing (gray X) — device gaps / NaN anchors
        # excluded from stats as n_missing_anchor.  Drawn first (lowest
        # priority) because outlier/QC markers take precedence visually.
        if struct_mask is not None:
            sm = struct_mask.copy()
            if seg_mask is not None:
                sm = sm & seg_mask
            # Only mark positions where y_orig is finite (NaN already
            # shows as a gap in the line, no marker needed).
            finite_sm = sm & np.isfinite(y_orig)
            if finite_sm.any():
                axes[0].scatter(
                    t[finite_sm], y_orig[finite_sm],
                    color="gray", marker="x", s=12, alpha=0.6,
                    zorder=3, label="Structural gap",
                )

        # Mark outliers (red circles) — detection-flagged, excluded from
        # stats as part of n_excluded.
        if outlier_flags is not None:
            outlier_mask = outlier_flags.copy()
            if seg_mask is not None:
                outlier_mask = outlier_mask & seg_mask
            # Exclude QC and structural positions to avoid double-marking.
            if qc_flags is not None:
                outlier_mask = outlier_mask & ~qc_flags
            if struct_mask is not None:
                outlier_mask = outlier_mask & ~struct_mask
            outlier_mask = outlier_mask & np.isfinite(y_orig)
            outlier_t = t[outlier_mask]
            outlier_y = y_orig[outlier_mask]
            if len(outlier_t) > 0:
                axes[0].scatter(
                    outlier_t, outlier_y,
                    color="red", s=8, alpha=0.6, zorder=5, label="Outliers",
                )

        # Mark QC-excluded (orange diamonds) — excluded from stats as
        # part of n_excluded, distinct from detection outliers.
        if qc_flags is not None:
            qc_mask = qc_flags.copy()
            if seg_mask is not None:
                qc_mask = qc_mask & seg_mask
            # Exclude structural positions to avoid double-marking.
            if struct_mask is not None:
                qc_mask = qc_mask & ~struct_mask
            qc_mask = qc_mask & np.isfinite(y_orig)
            qc_t = t[qc_mask]
            qc_y = y_orig[qc_mask]
            if len(qc_t) > 0:
                axes[0].scatter(
                    qc_t, qc_y,
                    color="#FF9800", marker="D", s=10, alpha=0.7,
                    zorder=4, label="QC excluded",
                )

        user_excluded = user_excluded & np.isfinite(y_orig)
        if struct_mask is not None:
            user_excluded = user_excluded & ~struct_mask
        if user_excluded.any():
            axes[0].scatter(
                t[user_excluded], y_orig[user_excluded],
                color="#7E57C2", marker="v", s=18, alpha=0.8,
                zorder=6, label="User excluded",
            )

        # Add legend if there are markers
        handles, labels = axes[0].get_legend_handles_labels()
        if labels:
            axes[0].legend(loc="upper right", fontsize=8, framealpha=0.7)

        plt.tight_layout()
        fig.savefig(str(filepath), dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def _write_invalid_placeholder(
    filepath: Path,
    session_key: str,
    errors: list[str],
) -> None:
    """Write a placeholder PNG for an invalid/failed session."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for comparison PNG generation but is "
            "not installed.  Install it with:  pip install matplotlib"
        )

    fig, ax = plt.subplots(figsize=(8, 4))
    try:
        ax.text(
            0.5, 0.5,
            f"Export failed for session:\n{session_key}\n\n" + "\n".join(errors[:3]),
            ha="center", va="center", fontsize=12,
            color="red", transform=ax.transAxes,
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        fig.savefig(str(filepath), dpi=100, bbox_inches="tight")
    finally:
        plt.close(fig)
