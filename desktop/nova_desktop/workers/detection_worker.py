"""
Detection workers — outlier detection on native SignalSeries.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from nova_services.detection import (
    SignalSeriesDetectionResult,
    detect_signal_series,
)
from nova_services.interpolation import interpolate_signal
from nova_services.signal_model import SessionSignals, SignalSeries

from nova_desktop.workers.base_worker import BaseWorker


class SignalSeriesDetectionWorker(BaseWorker):
    """Single native-time signal detection.

    Parameters
    ----------
    signal : SignalSeries
        The signal to process.
    settings : dict
        Detection settings for this signal.
    """

    def __init__(
        self,
        signal: SignalSeries,
        settings: Dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._signal = signal
        self._settings = settings

    def do_work(self) -> SignalSeriesDetectionResult:
        self.progress.emit(0, 1, f"Detecting: {self._signal.name}")
        result = detect_signal_series(self._signal, self._settings)

        # Apply interpolation if requested
        interp_method = self._settings.get("interpolation", "none")
        if interp_method != "none" and result.signal.y_cleaned is not None:
            if "max_gap_sec" not in self._settings:
                raise ValueError(
                    f"Interpolation requested (method='{interp_method}') "
                    f"for signal '{self._signal.name}' but 'max_gap_sec' "
                    f"is missing from settings.  All interpolation "
                    f"parameters must be supplied explicitly."
                )
            if "max_gap_beats" not in self._settings:
                raise ValueError(
                    f"Interpolation requested (method='{interp_method}') "
                    f"for signal '{self._signal.name}' but 'max_gap_beats' "
                    f"is missing from settings.  All interpolation "
                    f"parameters must be supplied explicitly."
                )
            result.signal = interpolate_signal(
                result.signal,
                method=interp_method,
                max_gap_sec=float(self._settings["max_gap_sec"]),
                max_gap_beats=int(self._settings["max_gap_beats"]),
            )

        self.progress.emit(1, 1, "Done")
        return result


class NativeSessionDetectionWorker(BaseWorker):
    """Multi-signal native-time detection with per-signal progress.

    Parameters
    ----------
    session_signals : SessionSignals
        The session to process.
    selected : list[str]
        Signal names to detect.
    settings : dict[str, dict]
        Per-signal detection settings.
    """

    def __init__(
        self,
        session_signals: SessionSignals,
        selected: List[str],
        settings: Dict[str, Dict[str, Any]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._session = session_signals
        self._selected = selected
        self._settings = settings

    def do_work(self) -> Dict[str, SignalSeriesDetectionResult]:
        total = len(self._selected)
        if total == 0:
            raise ValueError("No signals were selected for detection.")

        results: Dict[str, SignalSeriesDetectionResult] = {}
        missing: List[str] = []
        epoch_skipped: List[str] = []

        for idx, sig_name in enumerate(self._selected):
            self.check_cancelled()
            self.progress.emit(idx, total, f"Detecting: {sig_name}")

            signal = self._session.signals.get(sig_name)
            if signal is None:
                missing.append(sig_name)
                continue
            # Skip epoch-level aggregates (accel/gyro RMS, counts) —
            # detection is meaningless on pre-aggregated statistics.
            # DO detect derived beat-level signals (IBI, HR from ECG).
            if "epoch_duration_sec" in signal.metadata:
                epoch_skipped.append(sig_name)
                continue

            # Settings MUST come from the caller (already resolved by
            # app_state.get_signal_settings).  Do NOT fall back to
            # FALLBACK_SETTINGS here — that would bypass the user-facing
            # warning added in app_state.
            cfg = self._settings.get(sig_name)
            if cfg is None:
                raise ValueError(
                    f"No detection settings provided for signal "
                    f"'{sig_name}'.  The caller must supply per-signal "
                    f"settings — silent fallback to defaults is not "
                    f"allowed."
                )
            cfg = dict(cfg)

            result = detect_signal_series(signal, cfg)

            # Apply interpolation if requested
            interp_method = cfg.get("interpolation", "none")
            if interp_method != "none" and result.signal.y_cleaned is not None:
                if "max_gap_sec" not in cfg:
                    raise ValueError(
                        f"Interpolation requested (method='{interp_method}') "
                        f"for signal '{sig_name}' but 'max_gap_sec' is "
                        f"missing from settings."
                    )
                if "max_gap_beats" not in cfg:
                    raise ValueError(
                        f"Interpolation requested (method='{interp_method}') "
                        f"for signal '{sig_name}' but 'max_gap_beats' is "
                        f"missing from settings."
                    )
                result.signal = interpolate_signal(
                    result.signal,
                    method=interp_method,
                    max_gap_sec=float(cfg["max_gap_sec"]),
                    max_gap_beats=int(cfg["max_gap_beats"]),
                )

            results[sig_name] = result

        if not results:
            details: List[str] = []
            if missing:
                sample = ", ".join(missing[:5])
                suffix = "" if len(missing) <= 5 else f", +{len(missing) - 5} more"
                details.append(f"not found in the loaded session: {sample}{suffix}")
            if epoch_skipped:
                sample = ", ".join(epoch_skipped[:5])
                suffix = "" if len(epoch_skipped) <= 5 else f", +{len(epoch_skipped) - 5} more"
                details.append(f"epoch-level aggregate signals skipped: {sample}{suffix}")
            if not details:
                details.append("no processable selected signals")
            raise ValueError(
                "Detection did not process any selected signals; "
                + "; ".join(details)
                + "."
            )

        self.progress.emit(total, total, "Detection complete")
        return results
