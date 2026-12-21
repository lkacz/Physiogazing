"""Derived and active segment-local processing helpers.

Recording-scope processing remains the default.  When an explicit
``SegmentProcessingConfig(mode="segment_local")`` is supplied, this module
creates independently owned signal slices for each padded processing window,
runs detection/interpolation on those slices, and computes statistics only in
the exact half-open metric interval.  Canonical recording arrays are never
replaced or mutated by the segment-local path.
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import asdict, dataclass, fields
from statistics import median
from typing import Any, Mapping, Sequence

import numpy as np

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


TIME_WINDOW_UNITS = {"time", "second", "seconds", "sec", "s"}
SAMPLE_WINDOW_UNITS = {"sample", "samples"}
BEAT_WINDOW_UNITS = {"beat", "beats"}
ROLLING_WINDOW_METHODS = {"mad", "hampel", "zscore", "z-score", "boxplot"}
INTERNAL_WINDOW_METHODS = {"nk2_sd", "nk2_rr_fix"}

SEGMENT_PROCESSING_MODES = {"recording", "segment_local"}
SEGMENT_CONTEXT_POLICIES = {"detector_declared_padding"}
SEGMENT_METRIC_POLICIES = {"exact_half_open"}
SEGMENT_OVERLAP_POLICIES = {"independent"}
SEGMENT_QC_MASK_POLICIES = {"slice_recording_masks"}


@dataclass(frozen=True)
class SegmentProcessingConfig:
    """Validated switch and scientific policies for processing scope.

    The verbose fixed-policy fields are intentional.  They make a persisted
    opt-in self-describing and cause replay to fail closed if a future build
    cannot honour the exact context, metric, overlap, or QC-mask semantics.
    """

    mode: str = "recording"
    context_policy: str = "detector_declared_padding"
    metric_policy: str = "exact_half_open"
    overlap_policy: str = "independent"
    qc_mask_policy: str = "slice_recording_masks"

    def __post_init__(self) -> None:
        allowed_by_field = {
            "mode": SEGMENT_PROCESSING_MODES,
            "context_policy": SEGMENT_CONTEXT_POLICIES,
            "metric_policy": SEGMENT_METRIC_POLICIES,
            "overlap_policy": SEGMENT_OVERLAP_POLICIES,
            "qc_mask_policy": SEGMENT_QC_MASK_POLICIES,
        }
        for field_name, allowed in allowed_by_field.items():
            value = getattr(self, field_name)
            if not isinstance(value, str) or value not in allowed:
                raise ValueError(
                    f"{field_name} must be one of {sorted(allowed)}, got "
                    f"{value!r}."
                )

    @property
    def enabled(self) -> bool:
        return self.mode == "segment_local"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SegmentProcessingConfig":
        if not isinstance(payload, Mapping):
            raise ValueError("SegmentProcessingConfig payload must be an object")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ValueError(
                "SegmentProcessingConfig contains unknown field(s): "
                f"{unknown}. Replay is blocked because their effect is unknown."
            )
        missing = sorted(known - set(payload))
        if missing:
            raise ValueError(
                "SegmentProcessingConfig is missing required field(s): "
                f"{missing}. Replay is blocked rather than defaulting a "
                "scientific processing policy."
            )
        return cls(**{name: payload[name] for name in known})

    def compute_hash(self) -> str:
        from nova_services.state_cache_keys import stable_config_hash

        return stable_config_hash(self.to_dict())


@dataclass(frozen=True)
class SegmentProcessingScope:
    """Metric interval plus the derived context window for processing."""

    segment_id: str
    name: str
    metric_start_sec: float
    metric_end_sec: float
    process_start_sec: float
    process_end_sec: float
    padding_before_sec: float
    padding_after_sec: float
    padding_source: str
    active: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _segment_attr(segment: Any, key: str, default: Any = None) -> Any:
    if isinstance(segment, Mapping):
        return segment.get(key, default)
    return getattr(segment, key, default)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _median_positive_dt_sec(time_values: Any) -> float | None:
    try:
        values = [float(value) for value in time_values]
    except TypeError:
        return None
    diffs = [
        b - a
        for a, b in zip(values, values[1:])
        if math.isfinite(a) and math.isfinite(b) and b > a
    ]
    if not diffs:
        return None
    return float(median(diffs))


def padding_seconds_for_detection_settings(
    settings: Mapping[str, Any] | None,
    *,
    time_values: Any = None,
) -> tuple[float, str]:
    """Return context padding implied by one detection settings payload.

    The return value is ``(padding_sec, reason_code)``.  For time-window
    methods, padding is half the configured rolling window.  For sample windows
    and legacy ``window_unit='beats'`` beat-row windows, padding is estimated
    from the signal median row interval when a native time axis is available.
    """

    if not isinstance(settings, Mapping):
        return 0.0, "settings_missing"
    method = str(settings.get("method", "") or "").strip().lower()
    if method in INTERNAL_WINDOW_METHODS:
        return 0.0, "method_uses_internal_context"
    if method and method not in ROLLING_WINDOW_METHODS:
        return 0.0, "method_has_no_declared_rolling_context"

    window = _finite_float(settings.get("window"), 0.0)
    unit = str(settings.get("window_unit", "time") or "time").strip().lower()
    if window <= 0:
        detector_padding = 0.0
        detector_source = "window_missing"
    elif unit in TIME_WINDOW_UNITS:
        detector_padding = max(0.0, window / 2.0)
        detector_source = "half_time_window"
    elif unit in SAMPLE_WINDOW_UNITS or unit in BEAT_WINDOW_UNITS:
        median_dt = _median_positive_dt_sec(time_values)
        if median_dt is None:
            detector_padding = 0.0
            detector_source = f"{unit}_window_without_time_axis"
        else:
            detector_padding = max(0.0, (window * median_dt) / 2.0)
            detector_source = f"half_{unit}_window"
    else:
        detector_padding = 0.0
        detector_source = "unknown_window_unit"

    # Interpolation needs a support point on both sides of an eligible gap.
    # A max-gap duration larger than the detector half-window therefore owns
    # the context requirement.  Beat-only limits are already bounded by the
    # declared max_gap_sec in the validated interpolation contract.
    interpolation = str(
        settings.get("interpolation", "none") or "none"
    ).strip().lower()
    interpolation_padding = 0.0
    if interpolation != "none":
        interpolation_padding = _finite_float(
            settings.get("max_gap_sec"),
            0.0,
        )
        interpolation_padding = max(0.0, interpolation_padding)
    if interpolation_padding > detector_padding:
        return interpolation_padding, "interpolation_max_gap_sec"
    return detector_padding, detector_source


def build_segment_processing_scopes(
    segments: Sequence[Any],
    settings_by_signal: Mapping[str, Mapping[str, Any]] | None,
    *,
    time_values_by_signal: Mapping[str, Any] | None = None,
    recording_duration_sec: float | None = None,
    active: bool = False,
) -> list[dict[str, Any]]:
    """Build processing-scope records for each segment.

    The largest selected-signal padding is used for each segment so every
    selected rolling detector would have its requested context.  Returned
    scopes are metadata/provenance only unless ``active=True`` is passed by a
    future segment-local processing engine.
    """

    if not segments:
        diag.event("segments.scope.empty", {
            "reason": "no_segments",
            "settings_signal_count": len(settings_by_signal or {}),
            "active": bool(active),
        }, level="warn")
        return []
    settings_by_signal = settings_by_signal or {}
    time_values_by_signal = time_values_by_signal or {}

    padding_candidates: list[tuple[float, str, str]] = []
    for signal_id, settings in settings_by_signal.items():
        padding_sec, source = padding_seconds_for_detection_settings(
            settings,
            time_values=time_values_by_signal.get(str(signal_id)),
        )
        padding_candidates.append((padding_sec, source, str(signal_id)))
    if padding_candidates:
        padding_sec, source, signal_id = max(
            padding_candidates,
            key=lambda item: (item[0], item[2]),
        )
        padding_source = f"{source}:{signal_id}" if signal_id else source
    else:
        padding_sec = 0.0
        padding_source = "no_selected_detection_settings"
        diag.event("segments.scope.no_detection_settings", {
            "segment_count": len(segments),
            "active": bool(active),
        }, level="warn")

    duration_limit = None
    if recording_duration_sec is not None:
        try:
            candidate_duration = float(recording_duration_sec)
        except (TypeError, ValueError):
            candidate_duration = math.nan
        if math.isfinite(candidate_duration) and candidate_duration >= 0:
            duration_limit = candidate_duration

    scopes: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        segment_id = str(_segment_attr(segment, "id", "") or "").strip()
        if not segment_id:
            raise ValueError(
                "Segment processing scope requires every segment to have a "
                f"stable non-blank id; segment at index {index} is missing id."
            )
        name = str(_segment_attr(segment, "name", "") or "").strip()
        if not name:
            raise ValueError(
                "Segment processing scope requires every segment to have a "
                f"non-blank name; segment {segment_id!r} is missing name."
            )
        try:
            start_sec = float(_segment_attr(segment, "start_sec"))
            stop_sec = float(_segment_attr(segment, "stop_sec"))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Segment processing scope requires numeric start_sec and "
                f"stop_sec for segment {segment_id!r}."
            ) from exc
        if not (
            math.isfinite(start_sec)
            and math.isfinite(stop_sec)
            and stop_sec > start_sec
        ):
            raise ValueError(
                "Segment processing scope requires finite segment bounds with "
                f"stop_sec > start_sec for segment {segment_id!r}; got "
                f"start_sec={start_sec!r}, stop_sec={stop_sec!r}."
            )
        process_start = max(0.0, start_sec - padding_sec)
        process_end = stop_sec + padding_sec
        if duration_limit is not None:
            process_end = min(duration_limit, process_end)
        scope = SegmentProcessingScope(
            segment_id=segment_id,
            name=name,
            metric_start_sec=start_sec,
            metric_end_sec=stop_sec,
            process_start_sec=process_start,
            process_end_sec=process_end,
            padding_before_sec=max(0.0, start_sec - process_start),
            padding_after_sec=max(0.0, process_end - stop_sec),
            padding_source=padding_source,
            active=bool(active),
        )
        scopes.append(scope.to_dict())
    diag.event("segments.scope.derived", {
        "segment_count": len(scopes),
        "settings_signal_count": len(settings_by_signal),
        "padding_source": padding_source,
        "padding_sec": padding_sec,
        "recording_duration_sec": duration_limit,
        "active": bool(active),
    })
    return scopes


def _signal_time_values(signal: Any) -> Any:
    for attr_name in ("x_time_sec", "time_sec", "times", "x"):
        values = getattr(signal, attr_name, None)
        if values is not None:
            return values
    metadata = getattr(signal, "metadata", None)
    if isinstance(metadata, Mapping):
        for key in ("x_time_sec", "time_sec", "times", "x"):
            values = metadata.get(key)
            if values is not None:
                return values
    return None


def _max_finite_time_sec(values: Any) -> float | None:
    try:
        iterator = iter(values)
    except TypeError:
        return None
    max_value: float | None = None
    for value in iterator:
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(candidate):
            continue
        max_value = candidate if max_value is None else max(max_value, candidate)
    return max_value


def _recording_duration_from_signals(signals: Mapping[str, Any] | None) -> float | None:
    max_time: float | None = None
    for signal in (signals or {}).values():
        signal_max = _max_finite_time_sec(_signal_time_values(signal))
        if signal_max is None:
            continue
        max_time = signal_max if max_time is None else max(max_time, signal_max)
    return max_time


def build_segment_processing_scope_payload(
    segments: Sequence[Any],
    settings_by_signal: Mapping[str, Mapping[str, Any]] | None,
    *,
    signals: Mapping[str, Any] | None = None,
    recording_duration_sec: float | None = None,
    active: bool = False,
) -> dict[str, Any]:
    """Build the canonical export/report payload for processing scope.

    The payload is intentionally explicit that current numeric outputs still
    use recording-level cleaned arrays.  It preserves the padded processing
    windows implied by the configured detector so future segment-local
    processing can be enabled without changing the meaning of exported metric
    boundaries.
    """

    time_values_by_signal = {
        str(signal_id): _signal_time_values(signal)
        for signal_id, signal in (signals or {}).items()
    }
    duration_limit = recording_duration_sec
    if duration_limit is None:
        duration_limit = _recording_duration_from_signals(signals)
    scopes = build_segment_processing_scopes(
        segments,
        settings_by_signal,
        time_values_by_signal=time_values_by_signal,
        recording_duration_sec=duration_limit,
        active=active,
    )
    payload = {
        "schema_version": "supernova_segment_processing_scope.v1",
        "status": "active" if active else "informational_not_applied",
        "active": bool(active),
        "numeric_behavior": (
            "segment_local_processing"
            if active
            else "canonical_full_recording_cleaned_arrays"
        ),
        "metric_rule": (
            "Exported metrics use the exact segment interval "
            "(metric_start_sec to metric_end_sec)."
        ),
        "cleaning_rule": (
            "Current cleaning uses canonical full-recording cleaned arrays; "
            "processing scopes document the rolling-window context needed for "
            "future segment-local processing."
            if not active
            else (
                "Segment-local processing may use process_start_sec to "
                "process_end_sec, but exported metrics still use the exact "
                "metric interval."
            )
        ),
        "selected_signal_count": len(settings_by_signal or {}),
        "segment_count": len(scopes),
        "scopes": scopes,
    }
    diag.event("segments.scope.payload_built", {
        "status": payload["status"],
        "numeric_behavior": payload["numeric_behavior"],
        "selected_signal_count": payload["selected_signal_count"],
        "segment_count": payload["segment_count"],
        "active": bool(active),
    })
    return payload


def validate_segment_local_processing_request(
    signals: Mapping[str, Any],
    segments: Sequence[Any],
    settings_by_signal: Mapping[str, Mapping[str, Any]],
    config: SegmentProcessingConfig,
    *,
    source_delays: Mapping[str, Any] | None = None,
) -> None:
    """Fail closed when active segment-local semantics cannot be honoured."""

    if not isinstance(config, SegmentProcessingConfig):
        raise TypeError(
            "Segment-local processing requires a validated "
            "SegmentProcessingConfig instance."
        )
    if not config.enabled:
        raise ValueError(
            "Segment-local processing was requested without explicitly "
            "setting SegmentProcessingConfig(mode='segment_local')."
        )
    if not isinstance(signals, Mapping) or not signals:
        raise ValueError("Segment-local processing requires signal data.")
    if not segments:
        raise ValueError("Segment-local processing requires analysis segments.")
    if not isinstance(settings_by_signal, Mapping) or not settings_by_signal:
        raise ValueError(
            "Segment-local processing requires explicit detection settings "
            "for every selected signal."
        )

    nonzero_delays: dict[str, float] = {}
    for source, raw_delay in (source_delays or {}).items():
        delay = _finite_float(raw_delay, math.nan)
        if not math.isfinite(delay):
            raise ValueError(
                f"Source delay for {source!r} must be finite, got "
                f"{raw_delay!r}."
            )
        if abs(delay) > 1e-12:
            nonzero_delays[str(source)] = delay
    if nonzero_delays:
        raise ValueError(
            "Segment-local processing does not yet support analysis-time "
            "source delays because one common padded window cannot prove "
            "per-source shifted context. Remove the non-zero delays or use "
            f"recording-scope processing. Conflicts: {nonzero_delays}."
        )

    segment_ids: list[str] = []
    for index, segment in enumerate(segments):
        segment_id = str(_segment_attr(segment, "id", "") or "").strip()
        if not segment_id:
            raise ValueError(
                "Segment-local processing requires a stable non-blank id for "
                f"every segment; segment at index {index} is missing id."
            )
        segment_ids.append(segment_id)
    duplicate_ids = sorted({item for item in segment_ids if segment_ids.count(item) > 1})
    if duplicate_ids:
        raise ValueError(
            "Segment-local processing requires unique segment ids; duplicate "
            f"ids: {duplicate_ids}."
        )

    from nova_services.signal_selection import is_epoch_level_signal

    missing_signals = sorted(
        str(signal_id)
        for signal_id in settings_by_signal
        if str(signal_id) not in signals
    )
    if missing_signals:
        raise ValueError(
            "Segment-local detection settings reference signal(s) absent "
            f"from the recording: {missing_signals}."
        )

    for signal_id, raw_settings in settings_by_signal.items():
        signal_key = str(signal_id)
        signal = signals[signal_key]
        if is_epoch_level_signal(signal):
            # Epoch aggregates are already analysis-level values.  They are
            # sliced to the exact segment but are deliberately not detected.
            continue
        if not isinstance(raw_settings, Mapping):
            raise ValueError(
                f"Detection settings for {signal_key!r} must be an object."
            )
        missing = [
            key
            for key in ("method", "window", "threshold", "filter", "window_unit")
            if key not in raw_settings
        ]
        if missing:
            raise ValueError(
                f"Detection settings for {signal_key!r} are missing required "
                f"keys: {missing}."
            )
        method = str(raw_settings.get("method", "") or "").strip().lower()
        if method in INTERNAL_WINDOW_METHODS:
            raise ValueError(
                f"Detection method {method!r} for {signal_key!r} uses internal "
                "unbounded recording context and is not supported in active "
                "segment-local mode. Choose a bounded rolling method or use "
                "recording-scope processing."
            )
        if method not in ROLLING_WINDOW_METHODS:
            raise ValueError(
                f"Detection method {method!r} for {signal_key!r} has no "
                "validated bounded-context contract for segment-local mode."
            )
        filter_name = raw_settings.get("filter")
        if filter_name not in (None, "none"):
            raise ValueError(
                f"Detection pre-filter {filter_name!r} for {signal_key!r} is "
                "not supported in active segment-local mode because its "
                "boundary context is not declared by the processing-scope "
                "contract. Set filter='none' or use recording scope."
            )
        if bool(raw_settings.get("use_detrend", False)):
            raise ValueError(
                f"Detrending for {signal_key!r} is not supported in active "
                "segment-local mode because its additional boundary context "
                "is not represented by the current scope contract."
            )
        window = _finite_float(raw_settings.get("window"), math.nan)
        if not math.isfinite(window) or window <= 0:
            raise ValueError(
                f"Detection window for {signal_key!r} must be finite and > 0."
            )
        unit = str(raw_settings.get("window_unit", "") or "").strip().lower()
        if unit not in TIME_WINDOW_UNITS | SAMPLE_WINDOW_UNITS | BEAT_WINDOW_UNITS:
            raise ValueError(
                f"Detection window_unit {unit!r} for {signal_key!r} is not "
                "supported in active segment-local mode."
            )
        interpolation = str(
            raw_settings.get("interpolation", "none") or "none"
        ).strip().lower()
        if interpolation != "none":
            missing_interp = [
                key
                for key in ("max_gap_sec", "max_gap_beats")
                if key not in raw_settings
            ]
            if missing_interp:
                raise ValueError(
                    f"Interpolation for {signal_key!r} is missing required "
                    f"settings: {missing_interp}."
                )
            max_gap_sec = _finite_float(raw_settings.get("max_gap_sec"), math.nan)
            max_gap_beats = _finite_float(
                raw_settings.get("max_gap_beats"),
                math.nan,
            )
            if not math.isfinite(max_gap_sec) or max_gap_sec < 0:
                raise ValueError(
                    f"max_gap_sec for {signal_key!r} must be finite and >= 0."
                )
            if (
                not math.isfinite(max_gap_beats)
                or max_gap_beats < 0
                or float(int(max_gap_beats)) != max_gap_beats
            ):
                raise ValueError(
                    f"max_gap_beats for {signal_key!r} must be an integer >= 0."
                )


def _segment_local_scope_name(recording_scope: str, segment_id: str) -> str:
    return f"{recording_scope}::segment:{segment_id}"


def _slice_signal_for_processing_scope(
    signal: Any,
    scope: Mapping[str, Any],
    *,
    provenance_scope_name: str,
) -> tuple[Any, np.ndarray]:
    """Return an independent raw-only signal slice and its canonical mask."""

    from nova_services.signal_model import SignalSeries, source_interval_indices

    time_axis = np.asarray(signal.x_time_sec, dtype=np.float64)
    process_start = float(scope["process_start_sec"])
    process_end = float(scope["process_end_sec"])
    # Processing context is closed at the right edge so a support sample at
    # exactly process_end is available.  Metric computation remains strictly
    # half-open [metric_start, metric_end).
    canonical_mask = (time_axis >= process_start) & (time_axis <= process_end)
    metadata = copy.deepcopy(getattr(signal, "metadata", {}) or {})
    # The local ingest anchor must match the raw input to fresh detection.
    # Recording-level edits describe a previous cleaned array.
    metadata.pop("finapres_processing", None)
    interval_indices = source_interval_indices(signal)
    if interval_indices is not None:
        metadata["source_interval_index"] = interval_indices[canonical_mask]
    metadata["segment_local_context"] = {
        "segment_id": str(scope["segment_id"]),
        "metric_start_sec": float(scope["metric_start_sec"]),
        "metric_end_sec": float(scope["metric_end_sec"]),
        "process_start_sec": process_start,
        "process_end_sec": process_end,
        "boundary_rule": "processing_closed;metric_half_open",
    }
    metadata["_provenance_scope"] = provenance_scope_name
    structural = getattr(signal, "structural_missing_mask", None)
    local = SignalSeries(
        signal_id=str(signal.signal_id),
        name=str(signal.name),
        source=str(signal.source),
        x_time_sec=time_axis[canonical_mask].copy(),
        y_original=np.asarray(signal.y_original, dtype=np.float64)[canonical_mask].copy(),
        structural_missing_mask=(
            np.asarray(structural, dtype=bool)[canonical_mask].copy()
            if structural is not None
            else None
        ),
        metadata=metadata,
    )
    local._provenance_scope = provenance_scope_name
    return local, canonical_mask


def _slice_qc_masks(
    masks_by_signal: Mapping[str, Any] | None,
    signal_id: str,
    canonical_mask: np.ndarray,
    *,
    label: str,
) -> np.ndarray | None:
    if not isinstance(masks_by_signal, Mapping):
        return None
    values = masks_by_signal.get(signal_id)
    if values is None:
        return None
    values_array = np.asarray(values)
    if values_array.ndim != 1 or values_array.dtype.kind != "b":
        raise ValueError(
            f"{label} for {signal_id!r} must be a one-dimensional boolean mask."
        )
    if len(values_array) != len(canonical_mask):
        raise ValueError(
            f"{label} for {signal_id!r} has length {len(values_array)} but "
            f"the canonical signal has length {len(canonical_mask)}."
        )
    return np.asarray(values_array[canonical_mask], dtype=bool).copy()


def _slice_qc_check_masks(
    check_masks: Mapping[str, Mapping[str, Any]] | None,
    signal_id: str,
    canonical_mask: np.ndarray,
) -> dict[str, np.ndarray] | None:
    if not isinstance(check_masks, Mapping):
        return None
    per_check = check_masks.get(signal_id)
    if per_check is None:
        return None
    if not isinstance(per_check, Mapping):
        raise ValueError(
            f"QC check masks for {signal_id!r} must be an object."
        )
    sliced: dict[str, np.ndarray] = {}
    for check_name, values in per_check.items():
        sliced_mask = _slice_qc_masks(
            {signal_id: values},
            signal_id,
            canonical_mask,
            label=f"QC check mask {check_name!r}",
        )
        if sliced_mask is not None:
            sliced[str(check_name)] = sliced_mask
    return sliced


def compute_segment_local_results(
    signals: Mapping[str, Any],
    segment_defs: Sequence[Any],
    segment_config: Any,
    settings_by_signal: Mapping[str, Mapping[str, Any]],
    processing_config: SegmentProcessingConfig,
    *,
    qc_flags: Mapping[str, Any] | None = None,
    qc_check_masks: Mapping[str, Mapping[str, Any]] | None = None,
    source_delays: Mapping[str, Any] | None = None,
    user_exclusion_regions: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
    recording_scope: str | None = None,
) -> list[Any]:
    """Compute exact-window metrics from independently cleaned local slices.

    Only signals present in ``settings_by_signal`` participate.  This keeps
    active segment-local analysis aligned with the explicit analysis-signal
    selection and prevents an unconfigured signal from silently receiving a
    default detector.
    """

    from nova_services.detection import detect_signal_series
    from nova_services.diagnostic_recorder import diag
    from nova_services.interpolation import interpolate_signal
    from nova_services.provenance_payloads import (
        provenance_scope,
        raw_signal_payload,
        transformed_signal_payload,
    )
    from nova_services.segment_result_persistence import (
        record_segment_results_provenance,
    )
    from nova_services.segments import (
        _MAX_SEGMENT_OVERLAP_DETAILS_PER_SEGMENT,
        _format_segment_overlap,
        _summarize_segment_overlaps,
        analysis_segment_defs,
        compute_heterogeneous_segment_results,
    )
    from nova_services.signal_selection import is_epoch_level_signal
    from nova_services.state_cache_keys import stable_config_hash

    analysis_defs = list(analysis_segment_defs(list(segment_defs)))

    # Segment-local processing calls the segment engine once per segment, so
    # the engine's own overlap analysis (which is derived from the whole list)
    # always sees a single segment and reports none.  Overlaps therefore went
    # unwarned and were recorded as absent in every result's metadata.  Compute
    # the whole-set summary here and surface it exactly as the engine does.
    overlap_summary = _summarize_segment_overlaps(analysis_defs)
    if overlap_summary.total_pair_count:
        overlap_details = "; ".join(
            _format_segment_overlap(a, b)
            for a, b in overlap_summary.diagnostic_examples
        )
        if (
            overlap_summary.total_pair_count
            > len(overlap_summary.diagnostic_examples)
        ):
            overlap_details += (
                f"; +{overlap_summary.total_pair_count - len(overlap_summary.diagnostic_examples)} "
                "more overlap(s)"
            )
        diag.event("segments.overlap_allowed", {
            "n_overlaps": overlap_summary.total_pair_count,
            "policy": "allowed_independent_analysis_windows",
            "scope": "segment_local_processing",
            "examples": [
                _format_segment_overlap(a, b)
                for a, b in overlap_summary.diagnostic_examples
            ],
        }, level="warn")
        logger.warning(
            "Analysis segments overlap and will be computed as independent "
            "windows; overlapping samples can contribute to more than one "
            "result. Verify that this is intentional. Overlaps: %s",
            overlap_details,
        )

    validate_segment_local_processing_request(
        signals,
        analysis_defs,
        settings_by_signal,
        processing_config,
        source_delays=source_delays,
    )
    selected_signals = {
        str(signal_id): signals[str(signal_id)]
        for signal_id in settings_by_signal
    }
    attached_scopes = {
        str(provenance_scope(signal) or "").strip()
        for signal in selected_signals.values()
        if str(provenance_scope(signal) or "").strip()
    }
    explicit_scope = str(recording_scope or "").strip()
    if len(attached_scopes) > 1:
        raise ValueError(
            "Segment-local processing received signals from multiple "
            f"recording provenance scopes: {sorted(attached_scopes)}."
        )
    if attached_scopes:
        attached_scope = next(iter(attached_scopes))
        if explicit_scope and not (
            attached_scope == explicit_scope
            or attached_scope.startswith(f"{explicit_scope}::")
        ):
            raise ValueError(
                "Segment-local processing received signals whose provenance "
                f"scope {attached_scope!r} conflicts with logical "
                f"recording_scope={explicit_scope!r}."
            )
        # Preserve the canonical ingest scope (which includes content hash and
        # load generation) so segment-local provenance cannot collide across
        # reloads of the same logical recording id.
        base_scope = attached_scope
    elif explicit_scope:
        base_scope = explicit_scope
    else:
        raise ValueError(
            "Segment-local processing requires a non-blank recording_scope or "
            "signals carrying one common canonical provenance scope."
        )

    scopes = build_segment_processing_scopes(
        analysis_defs,
        settings_by_signal,
        time_values_by_signal={
            signal_id: signal.x_time_sec
            for signal_id, signal in selected_signals.items()
        },
        recording_duration_sec=_recording_duration_from_signals(selected_signals),
        active=True,
    )
    scope_by_segment = {str(item["segment_id"]): item for item in scopes}
    config_hash = processing_config.compute_hash()
    settings_hash_by_signal = {
        signal_id: stable_config_hash(dict(settings_by_signal[signal_id]))
        for signal_id in sorted(selected_signals)
    }
    results: list[Any] = []

    diag.event("segments.local_processing.started", {
        "recording_scope": base_scope,
        "segment_count": len(analysis_defs),
        "signal_count": len(selected_signals),
        "processing_config_hash": config_hash,
    })
    for segment_index, segment_def in enumerate(analysis_defs):
        segment_id = str(getattr(segment_def, "id", "") or "").strip()
        scope = dict(scope_by_segment[segment_id])
        local_scope = _segment_local_scope_name(base_scope, segment_id)
        local_signals: dict[str, Any] = {}
        local_qc_flags: dict[str, np.ndarray] = {}
        local_qc_checks: dict[str, dict[str, np.ndarray]] = {}
        artifacts: dict[str, dict[str, Any]] = {}

        for signal_id, canonical_signal in selected_signals.items():
            local_signal, canonical_mask = _slice_signal_for_processing_scope(
                canonical_signal,
                scope,
                provenance_scope_name=local_scope,
            )
            diag.provenance.record_output(
                "ingest",
                signal_id,
                raw_signal_payload(local_signal),
                scope=local_scope,
            )
            settings = dict(settings_by_signal[signal_id])
            burden: dict[str, Any] | None = None
            detector_applied = not is_epoch_level_signal(canonical_signal)
            if detector_applied and len(local_signal) == 0:
                local_signal.y_cleaned = local_signal.y_original.copy()
                local_signal.detection_outlier_flags = np.zeros(0, dtype=bool)
                local_signal.outlier_flags = np.zeros(0, dtype=bool)
                local_signal.interpolation_eligible_mask = np.zeros(0, dtype=bool)
                burden = {
                    "pct_removed": 0.0,
                    "pct_interpolated": 0.0,
                    "max_gap_sec": 0.0,
                    "max_gap_beats": 0,
                }
                diag.provenance.record_output(
                    "detection",
                    signal_id,
                    transformed_signal_payload(local_signal),
                    scope=local_scope,
                )
            elif detector_applied:
                try:
                    detection_result = detect_signal_series(local_signal, settings)
                    local_signal = detection_result.signal
                    burden = dict(detection_result.burden)
                    interpolation = str(
                        settings.get("interpolation", "none") or "none"
                    ).strip().lower()
                    if interpolation != "none":
                        local_signal = interpolate_signal(
                            local_signal,
                            method=interpolation,
                            max_gap_sec=float(settings["max_gap_sec"]),
                            max_gap_beats=int(settings["max_gap_beats"]),
                        )
                except Exception as exc:
                    raise RuntimeError(
                        "Segment-local detection/cleaning failed for segment "
                        f"{segment_id!r}, signal {signal_id!r}: {exc}"
                    ) from exc

            local_signals[signal_id] = local_signal
            sliced_qc = _slice_qc_masks(
                qc_flags,
                signal_id,
                canonical_mask,
                label="QC beat mask",
            )
            if sliced_qc is not None:
                local_qc_flags[signal_id] = sliced_qc
            sliced_checks = _slice_qc_check_masks(
                qc_check_masks,
                signal_id,
                canonical_mask,
            )
            if sliced_checks is not None:
                local_qc_checks[signal_id] = sliced_checks
            metric_count = int(np.sum(
                (local_signal.x_time_sec >= float(scope["metric_start_sec"]))
                & (local_signal.x_time_sec < float(scope["metric_end_sec"]))
            ))
            artifacts[signal_id] = {
                "provenance_scope": local_scope,
                "settings_hash": settings_hash_by_signal[signal_id],
                "detector_applied": detector_applied,
                "process_point_count": len(local_signal),
                "metric_point_count": metric_count,
                "burden": burden,
            }

        segment_results = compute_heterogeneous_segment_results(
            local_signals,
            [segment_def],
            segment_config,
            qc_flags=local_qc_flags or None,
            qc_check_masks=local_qc_checks or None,
            source_delays=None,
            user_exclusion_regions=user_exclusion_regions,
            track_provenance=True,
        )
        if len(segment_results) != 1:
            raise RuntimeError(
                "Segment-local computation expected exactly one result for "
                f"segment {segment_id!r}, got {len(segment_results)}."
            )
        result = segment_results[0]
        # The engine computed this result from a single-element list, so its
        # overlap metadata describes a set of one.  Replace it with the facts
        # from the whole analysis set, otherwise every exported result would
        # claim there are no overlapping analysis windows.
        segment_overlap_pairs = list(
            overlap_summary.pair_details_by_segment_index.get(
                segment_index, (),
            )
        )
        segment_overlap_pair_count = (
            overlap_summary.pair_count_by_segment_index.get(segment_index, 0)
        )
        omitted_overlap_pair_details = max(
            segment_overlap_pair_count - len(segment_overlap_pairs), 0,
        )
        result.metadata.update({
            "segment_overlap_policy": "allowed_independent_analysis_windows",
            "segment_overlap_total_pair_count": (
                overlap_summary.total_pair_count
            ),
            "segment_overlap_pair_count": segment_overlap_pair_count,
            "segment_overlap_pairs": segment_overlap_pairs,
            "segment_overlap_pair_details_limit": (
                _MAX_SEGMENT_OVERLAP_DETAILS_PER_SEGMENT
            ),
            "segment_overlap_pair_details_omitted_count": (
                omitted_overlap_pair_details
            ),
            "segment_overlap_pair_details_truncated": bool(
                omitted_overlap_pair_details
            ),
            "segment_has_overlap": bool(segment_overlap_pair_count),
        })
        result.metadata["segment_processing_scope"] = scope
        result.metadata["segment_processing_config"] = processing_config.to_dict()
        result.metadata["segment_processing_config_hash"] = config_hash
        result.metadata["segment_local_processing"] = {
            "schema_version": "supernova_segment_local_result.v1",
            "recording_scope": base_scope,
            "segment_id": segment_id,
            "provenance_scope": local_scope,
            "canonical_recording_arrays_mutated": False,
            "metric_boundary_rule": "exact_half_open_[start,stop)",
            "processing_boundary_rule": "padded_closed_[start,end]",
            "qc_mask_policy": processing_config.qc_mask_policy,
            "settings_hash_by_signal": dict(settings_hash_by_signal),
            "signal_artifacts": artifacts,
        }
        results.append(result)
        diag.event("segments.local_processing.segment_complete", {
            "recording_scope": base_scope,
            "segment_id": segment_id,
            "provenance_scope": local_scope,
            "signal_count": len(local_signals),
            "metric_start_sec": scope["metric_start_sec"],
            "metric_end_sec": scope["metric_end_sec"],
            "process_start_sec": scope["process_start_sec"],
            "process_end_sec": scope["process_end_sec"],
        })

    if results:
        record_segment_results_provenance(results, scope=base_scope)
    diag.event("segments.local_processing.completed", {
        "recording_scope": base_scope,
        "result_count": len(results),
        "processing_config_hash": config_hash,
    })
    return results


def processing_scope_payload_from_results(
    segment_results: Sequence[Any] | None,
) -> dict[str, Any] | None:
    """Return canonical active-scope export metadata from computed results.

    A partially active or internally conflicting result set is rejected rather
    than being mislabeled as recording-scope output.
    """

    if not segment_results:
        return None
    active_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
    missing_count = 0
    for result in segment_results:
        metadata = (
            result.get("metadata")
            if isinstance(result, Mapping)
            else getattr(result, "metadata", None)
        )
        if not isinstance(metadata, Mapping):
            missing_count += 1
            continue
        scope = metadata.get("segment_processing_scope")
        local = metadata.get("segment_local_processing")
        if isinstance(scope, Mapping) and isinstance(local, Mapping):
            if not bool(scope.get("active")):
                raise ValueError(
                    "Segment result carries local-processing provenance but "
                    "its processing scope is not marked active."
                )
            if isinstance(result, Mapping):
                expected_segment_id = str(
                    result.get("segment_id", "") or ""
                ).strip()
                expected_start = result.get("start_sec")
                expected_stop = result.get("stop_sec")
            else:
                segment_def = getattr(result, "segment_def", None)
                expected_segment_id = str(
                    getattr(segment_def, "id", "") or ""
                ).strip()
                expected_start = getattr(segment_def, "start_sec", None)
                expected_stop = getattr(segment_def, "stop_sec", None)
            scope_segment_id = str(scope.get("segment_id", "") or "").strip()
            local_segment_id = str(local.get("segment_id", "") or "").strip()
            if (
                not local_segment_id
                or (
                    expected_segment_id
                    and (
                        scope_segment_id != expected_segment_id
                        or local_segment_id != expected_segment_id
                    )
                )
            ):
                raise ValueError(
                    "Segment-local result identity conflicts with its "
                    "processing-scope metadata."
                )
            try:
                boundaries_match = (
                    expected_start is None
                    or expected_stop is None
                    or (
                        math.isclose(
                            float(scope.get("metric_start_sec")),
                            float(expected_start),
                            rel_tol=0.0,
                            abs_tol=1e-9,
                        )
                        and math.isclose(
                            float(scope.get("metric_end_sec")),
                            float(expected_stop),
                            rel_tol=0.0,
                            abs_tol=1e-9,
                        )
                    )
                )
            except (TypeError, ValueError, OverflowError):
                boundaries_match = False
            if not boundaries_match:
                raise ValueError(
                    "Segment-local result boundaries conflict with its "
                    "processing-scope metadata."
                )
            active_entries.append((dict(scope), dict(local)))
        else:
            missing_count += 1
    if not active_entries:
        return None
    if missing_count:
        raise ValueError(
            "Segment results mix active segment-local and recording-scope "
            "outputs. Recompute all current segments under one processing "
            "configuration before export."
        )

    segment_ids = [str(scope.get("segment_id", "")) for scope, _ in active_entries]
    if any(not segment_id for segment_id in segment_ids):
        raise ValueError("Active segment-local result is missing segment_id.")
    if len(set(segment_ids)) != len(segment_ids):
        raise ValueError(
            "Active segment-local results contain duplicate segment ids."
        )
    recording_scopes = {
        str(local.get("recording_scope", "") or "").strip()
        for _, local in active_entries
    }
    if len(recording_scopes) != 1 or "" in recording_scopes:
        raise ValueError(
            "Active segment-local results have conflicting or missing "
            f"recording provenance scopes: {sorted(recording_scopes)}."
        )
    config_hashes = {
        str(
            (
                result.get("metadata", {})
                if isinstance(result, Mapping)
                else getattr(result, "metadata", {})
            ).get("segment_processing_config_hash", "")
            or ""
        ).strip()
        for result in segment_results
    }
    if len(config_hashes) != 1 or "" in config_hashes:
        raise ValueError(
            "Active segment-local results have conflicting or missing "
            "processing-config hashes."
        )
    selected_signal_ids = sorted({
        str(signal_id)
        for _, local in active_entries
        for signal_id in (
            local.get("settings_hash_by_signal", {})
            if isinstance(local.get("settings_hash_by_signal"), Mapping)
            else {}
        )
    })
    settings_hash_maps = {
        tuple(sorted(
            (str(signal_id), str(settings_hash))
            for signal_id, settings_hash in local.get(
                "settings_hash_by_signal",
                {},
            ).items()
        ))
        for _, local in active_entries
        if isinstance(local.get("settings_hash_by_signal"), Mapping)
    }
    if len(settings_hash_maps) != 1 or not next(iter(settings_hash_maps), ()):
        raise ValueError(
            "Active segment-local results have conflicting detection-settings "
            "hashes across segments."
        )
    payload = {
        "schema_version": "supernova_segment_processing_scope.v1",
        "status": "active",
        "active": True,
        "numeric_behavior": "segment_local_processing",
        "metric_rule": (
            "Exported metrics use the exact half-open segment interval "
            "(metric_start_sec <= t < metric_end_sec)."
        ),
        "cleaning_rule": (
            "Detection and interpolation use independently owned padded "
            "segment contexts; canonical recording arrays remain unchanged."
        ),
        "recording_scope": next(iter(recording_scopes)),
        "processing_config_hash": next(iter(config_hashes)),
        "selected_signal_count": len(selected_signal_ids),
        "selected_signal_ids": selected_signal_ids,
        "segment_count": len(active_entries),
        "scopes": [scope for scope, _ in active_entries],
    }
    diag.event("segments.scope.payload_from_results", {
        "status": "active",
        "recording_scope": payload["recording_scope"],
        "segment_count": payload["segment_count"],
        "selected_signal_count": payload["selected_signal_count"],
        "processing_config_hash": payload["processing_config_hash"],
    })
    return payload
