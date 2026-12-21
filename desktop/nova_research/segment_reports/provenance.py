"""Processing provenance records and methods/provenance verification."""

from __future__ import annotations

import json
import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence

from nova_research.config import QCConfig
from nova_research.segmenting.contracts import SegmentDef
from nova_research.segment_reports.report_utils import json_safe
from nova_research.segment_reports.signal_context import (
    applicable_qc_evidence_steps,
    categorise_signal_aliases,
)
from nova_research.segment_reports.tier1_ranges import (
    collect_tier1_ibi_ranges,
)


@dataclass
class ProvenanceStep:
    """One recorded step in the exported processing sequence."""

    id: str
    label: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceRecord:
    """Provenance fields recorded for one analysis-session export.

    The record reflects metadata supplied to :func:`build_provenance_record`;
    it is not proof that every runtime dependency, branch, or external action
    was captured.
    """

    schema_version: str = "1.1.0"
    generated_at_utc: str = ""
    software_versions: dict[str, str] = field(default_factory=dict)
    config_hash: str = ""
    config_hashes: dict[str, str] = field(default_factory=dict)
    source_files: list[dict[str, str]] = field(default_factory=list)
    lineage_availability: dict[str, Any] = field(default_factory=dict)
    raw_parent_lineage: dict[str, Any] = field(default_factory=dict)
    steps: list[ProvenanceStep] = field(default_factory=list)
    segment_definitions: list[dict[str, Any]] = field(default_factory=list)
    analysis_fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serialisable dict."""
        payload = asdict(self)
        return json.loads(json.dumps(payload, default=_safe_serialize))


def _safe_serialize(obj: Any) -> Any:
    """JSON default handler for non-standard types."""
    return json_safe(obj)


def _chain_steps(steps: list[ProvenanceStep]) -> list[ProvenanceStep]:
    """Populate linear inputs/outputs for an ordered list of steps."""
    for idx, step in enumerate(steps):
        step.inputs = [steps[idx - 1].id] if idx > 0 else []
        step.outputs = [steps[idx + 1].id] if idx < len(steps) - 1 else []
    return steps


def _step_payload(step: ProvenanceStep | dict[str, Any]) -> dict[str, Any]:
    """Normalise a provenance step to a plain dict."""
    if isinstance(step, ProvenanceStep):
        return {
            "id": step.id,
            "label": step.label,
            "description": step.description,
            "parameters": step.parameters,
            "inputs": step.inputs,
            "outputs": step.outputs,
            "summary": step.summary,
        }
    return {
        "id": step.get("id", ""),
        "label": step.get("label", ""),
        "description": step.get("description", ""),
        "parameters": step.get("parameters") or {},
        "inputs": step.get("inputs") or [],
        "outputs": step.get("outputs") or [],
        "summary": step.get("summary") or {},
    }


def _step_lookup(
    provenance: ProvenanceRecord | dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build a step-id -> step-payload mapping."""
    steps = provenance.steps if isinstance(provenance, ProvenanceRecord) else provenance.get("steps", [])
    lookup: dict[str, dict[str, Any]] = {}
    for step in steps:
        payload = _step_payload(step)
        step_id = str(payload.get("id", "")).strip()
        if step_id:
            lookup[step_id] = payload
    return lookup


def _text_has_number(text: str, value: Any) -> bool:
    """Return True when a numeric value appears in the text."""
    if value is None:
        return False
    haystack = text.lower()
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return str(value) in haystack
    if isinstance(value, float):
        variants = [f"{value}", f"{value:.0f}", f"{value:.1f}", f"{value:.2f}", f"{value:.3f}"]
        return any(v.lower() in haystack for v in variants)
    return str(value).lower() in haystack


def _tier1_report_defaults(
    tier1_settings_report: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(tier1_settings_report, dict):
        return {}
    payload = tier1_settings_report.get("study_default")
    if not isinstance(payload, dict):
        return {}
    return payload


def _tier1_report_recordings(
    tier1_settings_report: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(tier1_settings_report, dict):
        return []
    recordings = tier1_settings_report.get("recordings", [])
    if not isinstance(recordings, list):
        return []
    return [entry for entry in recordings if isinstance(entry, dict)]


def _tier1_report_summary(
    tier1_settings_report: dict[str, Any] | None,
) -> tuple[list[str], list[str], int]:
    custom_recordings: list[str] = []
    edited_recordings: list[str] = []
    total_manual_edits = 0
    for entry in _tier1_report_recordings(tier1_settings_report):
        recording_id = str(entry.get("recording_id", "")).strip()
        if not recording_id:
            continue
        if not bool(entry.get("uses_default", True)):
            custom_recordings.append(recording_id)
        edits = entry.get("manual_peak_edits")
        if not isinstance(edits, dict) or not edits:
            continue
        edited_recordings.append(recording_id)
        for counts in edits.values():
            if not isinstance(counts, dict):
                continue
            total_manual_edits += sum(
                int(counts.get(key, 0) or 0)
                for key in ("peaks_added", "peaks_removed", "reclassified")
            )
    return custom_recordings, edited_recordings, total_manual_edits


def _tier1_report_missing_provenance(
    tier1_settings_report: dict[str, Any] | None,
) -> list[str]:
    if not isinstance(tier1_settings_report, dict):
        return []
    entries = tier1_settings_report.get("recordings_missing_provenance", [])
    if not isinstance(entries, list):
        return []
    missing_ids: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        recording_id = str(entry.get("recording_id", "")).strip()
        if recording_id:
            missing_ids.append(recording_id)
    return missing_ids


def build_provenance_record(
    *,
    qc_config: QCConfig,
    source_files: list[dict[str, str]],
    signal_aliases: Sequence[str],
    segment_defs: Sequence[SegmentDef],
    device_manufacturer: str = "",
    device_format: str = "",
    detection_summary: dict[str, dict[str, Any]] | None = None,
    interpolation_summary: dict[str, dict[str, Any]] | None = None,
    stats_computed: set[str] | None = None,
    software_versions: dict[str, str] | None = None,
    analysis_fingerprint: str = "",
    tier1_config: Any | None = None,
    tier1_settings_report: dict[str, Any] | None = None,
    tier1_edits_summary: dict[str, dict[str, Any]] | None = None,
    tier1_n_derived: int = 0,
    segment_config: Any | None = None,
    segment_source_config: dict[str, Any] | None = None,
    segment_results_computed: bool = True,
    export_status: str = "completed",
    export_reason: str = "",
    lineage_availability: dict[str, Any] | None = None,
    raw_parent_lineage: dict[str, Any] | None = None,
) -> ProvenanceRecord:
    """Build a provenance record from analysis metadata."""
    if detection_summary is None:
        detection_summary = {}
    if interpolation_summary is None:
        interpolation_summary = {}
    if stats_computed is None:
        stats_computed = set()
    if software_versions is None:
        software_versions = {}
    if lineage_availability is None:
        lineage_availability = {}
    else:
        lineage_availability = dict(lineage_availability)
    raw_parent_lineage = dict(raw_parent_lineage or {})
    lineage_availability.setdefault(
        "raw_parent_lineage",
        "available" if raw_parent_lineage else "not_applicable_or_unavailable",
    )
    if isinstance(tier1_config, dict):
        from nova_research.tier1_config import Tier1Config

        tier1_config = Tier1Config.from_dict(tier1_config)
    elif tier1_config is not None and not hasattr(tier1_config, "compute_hash"):
        raise TypeError(
            "tier1_config must be a Tier1Config or its serialized dict; got "
            f"{type(tier1_config).__name__}."
        )
    if segment_source_config is not None and not isinstance(
        segment_source_config,
        dict,
    ):
        if hasattr(segment_source_config, "to_dict"):
            segment_source_config = segment_source_config.to_dict()
        else:
            segment_source_config = {
                "source_type": getattr(segment_source_config, "source_type", None),
                "reference_source_tag": getattr(
                    segment_source_config,
                    "reference_source_tag",
                    None,
                ),
                "source_delays": dict(
                    getattr(segment_source_config, "source_delays", {}) or {},
                ),
            }
    if segment_config is not None and not isinstance(segment_config, dict):
        if callable(getattr(segment_config, "to_dict", None)):
            segment_config = segment_config.to_dict()
        else:
            segment_config = json_safe(segment_config)

    lineage_availability.setdefault(
        "detection",
        "runtime_summary" if detection_summary else "unavailable",
    )
    lineage_availability.setdefault(
        "interpolation",
        "runtime_summary" if interpolation_summary else "unavailable",
    )
    lineage_availability.setdefault(
        "segment_config",
        "available" if segment_config else "unavailable",
    )
    lineage_availability.setdefault(
        "segment_source",
        "available" if segment_source_config else "unavailable",
    )

    bp = qc_config.bp_rules
    imp = qc_config.imputation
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

    steps: list[ProvenanceStep] = [
        ProvenanceStep(
            id="parse",
            label="File parsing",
            description="Parse source files, detect delimiter/decimal conventions, and extract metadata headers.",
            parameters={
                "n_files": len(source_files),
                "file_types": sorted({f.get("type", "unknown") for f in source_files}),
            },
            summary={
                "signals_extracted": list(signal_aliases),
            },
        ),
    ]

    # Tier 1: raw signal processing (only for import-path recordings)
    tier1_defaults = _tier1_report_defaults(tier1_settings_report)
    tier1_recordings = _tier1_report_recordings(tier1_settings_report)
    custom_recordings, edited_recordings, total_manual_edits = _tier1_report_summary(
        tier1_settings_report,
    )
    missing_provenance_recordings = _tier1_report_missing_provenance(
        tier1_settings_report,
    )

    if tier1_config is not None or tier1_defaults or tier1_recordings:
        tier1_parameters: dict[str, Any] = {}
        tier1_ibi_ranges = collect_tier1_ibi_ranges(
            tier1_config=tier1_config,
            tier1_settings_report=tier1_settings_report,
        )
        if tier1_config is not None:
            tier1_parameters.update({
                "ecg_method": tier1_config.ecg.peak_method,
                "ecg_ibi_range_ms": [
                    tier1_config.ecg.min_rr_ms,
                    tier1_config.ecg.max_rr_ms,
                ],
                "ecg_bandpass_hz": [
                    tier1_config.ecg.bandpass_low_hz,
                    tier1_config.ecg.bandpass_high_hz,
                ],
                "resp_bandpass_hz": [
                    tier1_config.resp.bandpass_low_hz,
                    tier1_config.resp.bandpass_high_hz,
                ],
                "per_signal_overrides": (
                    tier1_config.per_signal_overrides or {}
                ),
                "config_hash": tier1_config.compute_hash(),
            })
        elif tier1_defaults:
            ecg_defaults = tier1_defaults.get("ecg", {})
            resp_defaults = tier1_defaults.get("resp", {})
            if isinstance(ecg_defaults, dict):
                tier1_parameters["default_ecg_method"] = ecg_defaults.get(
                    "peak_method",
                )
                tier1_parameters["default_ecg_ibi_range_ms"] = [
                    ecg_defaults.get("min_rr_ms"),
                    ecg_defaults.get("max_rr_ms"),
                ]
                tier1_parameters["default_ecg_bandpass_hz"] = [
                    ecg_defaults.get("bandpass_low_hz"),
                    ecg_defaults.get("bandpass_high_hz"),
                ]
            if isinstance(resp_defaults, dict):
                tier1_parameters["default_resp_bandpass_hz"] = [
                    resp_defaults.get("bandpass_low_hz"),
                    resp_defaults.get("bandpass_high_hz"),
                ]
            signal_quality = tier1_defaults.get("signal_quality", {})
            if isinstance(signal_quality, dict):
                tier1_parameters["default_snr_window_sec"] = signal_quality.get(
                    "snr_window_sec",
                )
            if tier1_settings_report and tier1_settings_report.get("study_default_hash"):
                tier1_parameters["study_default_config_hash"] = (
                    tier1_settings_report.get("study_default_hash")
                )
        if tier1_recordings:
            tier1_parameters["recording_count"] = len(tier1_recordings)
        if tier1_ibi_ranges:
            tier1_parameters["ecg_ibi_ranges_ms"] = [
                [lower, upper] for lower, upper in tier1_ibi_ranges
            ]

        tier1_summary: dict[str, Any] = {
            "n_derived_signals": tier1_n_derived,
        }
        if custom_recordings:
            tier1_summary["recordings_with_custom_settings"] = custom_recordings
        if edited_recordings:
            tier1_summary["recordings_with_manual_peak_edits"] = edited_recordings
            tier1_summary["total_manual_peak_edits"] = total_manual_edits
        if missing_provenance_recordings:
            tier1_summary["recordings_missing_settings_provenance"] = (
                missing_provenance_recordings
            )

        steps.append(ProvenanceStep(
            id="tier1_processing",
            label="Tier 1: Raw signal processing",
            description=(
                "Detect physiological events (R-peaks, breaths, pulses) "
                "from raw waveforms and derive beat-level signals. "
                "When multiple recordings used per-recording adjustments, "
                "the study-default Tier 1 configuration is recorded here "
                "and the recorded per-recording deviations are archived in the "
                "Tier 1 settings provenance artifact."
            ),
            parameters=tier1_parameters,
            summary=tier1_summary,
        ))

    # Tier 1: manual peak corrections (only if edits exist)
    if tier1_edits_summary:
        steps.append(ProvenanceStep(
            id="tier1_peak_correction",
            label="Tier 1: Manual peak corrections",
            description=(
                "Researcher-applied corrections to algorithmic peak "
                "detection (added, removed, or reclassified peaks)."
            ),
            summary=dict(tier1_edits_summary),
        ))

    steps += [
        ProvenanceStep(
            id="merge",
            label="Native timebase handling",
            description=(
                "Retain each signal on its native timestamp axis. Cross-signal "
                "sample alignment or resampling is not performed; configured "
                "source delays are applied only when selecting segment windows."
            ),
            parameters={
                "axis_policy": "native_per_signal",
                "cross_signal_resampling": False,
            },
        ),
    ]

    if detection_summary:
        steps.append(ProvenanceStep(
            id="detection",
            label="Beat-level artifact detection",
            description=(
                "Apply the configured per-signal detection profiles and "
                "record the resulting artifact burden."
            ),
            summary={
                alias: {
                    key: json_safe(value)
                    for key, value in info.items()
                }
                for alias, info in detection_summary.items()
                if isinstance(info, dict)
            },
        ))

    if "qc_no_beat" in qc_steps:
        steps.append(ProvenanceStep(
            id="qc_no_beat",
            label="Retained QC: No-beat evidence",
            description=(
                "Flag beats where the device reported no detected pulse."
            ),
            parameters={"no_beat_detected_threshold": 0.5},
        ))

    if "qc_physio_range" in qc_steps:
        physio_params: dict[str, Any] = {}
        physio_parts: list[str] = []
        if has_bp:
            physio_params.update({
                "sbp_range": [bp.sbp_min, bp.sbp_max],
                "dbp_range": [bp.dbp_min, bp.dbp_max],
                "map_range": [bp.map_min, bp.map_max],
                "pp_range": [bp.pp_min, bp.pp_max],
                "bp_cross_channel_consistency": "DBP <= MAP <= SBP",
            })
            physio_parts.append(
                "BP ranges and cross-channel consistency (DBP <= MAP <= SBP)"
            )
        if has_hr:
            physio_params["hr_range"] = [bp.hr_min, bp.hr_max]
            physio_parts.append("HR range")
        steps.append(ProvenanceStep(
            id="qc_physio_range",
            label="Retained QC: Physiologic plausibility",
            description=(
                "Flag beats outside physiologic plausibility evidence checks: "
                + ", ".join(physio_parts)
                + "."
            ),
            parameters=physio_params,
        ))

    if "qc_rhythm_ibi" in qc_steps:
        ibi_ranges = collect_tier1_ibi_ranges(
            tier1_config=tier1_config,
            tier1_settings_report=tier1_settings_report,
        )
        rhythm_params: dict[str, Any]
        if len(ibi_ranges) == 1:
            rhythm_params = {
                "ibi_range_ms": list(ibi_ranges[0]),
            }
        else:
            rhythm_params = {
                "ibi_ranges_ms": [[lower, upper] for lower, upper in ibi_ranges],
            }
        steps.append(ProvenanceStep(
            id="qc_rhythm_ibi",
            label="Retained QC: IBI rhythm plausibility",
            description="Flag IBI outside configured Tier 1 physiologic limits.",
            parameters=rhythm_params,
        ))

    if "qc_rhythm_bp_delta" in qc_steps:
        steps.append(ProvenanceStep(
            id="qc_rhythm_bp_delta",
            label="Retained QC: Blood-pressure rhythm continuity",
            description="Flag successive BP/time deltas exceeding thresholds.",
            parameters={
                "delta_sbp_max": bp.delta_sbp_max,
                "delta_dbp_max": bp.delta_dbp_max,
                "delta_t_max": bp.delta_t_max,
            },
        ))

    if imp.enabled or interpolation_summary:
        interpolation_methods = sorted(
            {
                str(info.get("method", "")).strip()
                for info in interpolation_summary.values()
                if isinstance(info, dict) and str(info.get("method", "")).strip()
            }
        )
        method = imp.method
        if not imp.enabled and len(interpolation_methods) == 1:
            method = interpolation_methods[0]
        parameters: dict[str, Any] = {
            "method": method,
        }
        if interpolation_methods:
            parameters["methods"] = interpolation_methods
        steps.append(ProvenanceStep(
            id="interpolation",
            label="Gap interpolation",
            description="Fill eligible gaps created by artifact removal.",
            parameters=parameters,
            summary={
                alias: {
                    key: json_safe(value)
                    for key, value in info.items()
                }
                for alias, info in interpolation_summary.items()
            },
        ))

    if segment_results_computed:
        statistics_description = (
            "Compute time-domain, frequency-domain, and nonlinear metrics "
            "per segment per signal."
        )
        statistics_status = "computed"
    else:
        statistics_description = (
            "Segment statistics had not been computed at provenance "
            "generation time."
        )
        statistics_status = "not_computed"

    export_status_clean = str(export_status or "completed").strip().lower()
    export_parameters: dict[str, Any] = {"status": export_status_clean}
    if export_reason:
        export_parameters["reason"] = export_reason
    if export_status_clean in {"completed", "ok", "done"}:
        export_description = "Write results to output files with an audit manifest."
    elif export_status_clean == "blocked":
        export_description = (
            "Export was blocked at provenance generation time; no "
            "canonical export artifact had been written."
        )
    else:
        export_description = (
            "Export had not been run at provenance generation time."
        )

    steps.extend([
        ProvenanceStep(
            id="segmentation",
            label="Segment extraction",
            description="Extract analysis windows from the recording.",
            parameters={
                "n_segments": len(segment_defs),
                "segment_names": [s.name for s in segment_defs],
                **({"source_type": segment_source_config.get("source_type"),
                    "reference_source": segment_source_config.get("reference_source_tag"),
                    "source_delays": segment_source_config.get("source_delays", {}),
                    "per_recording": segment_source_config.get("per_recording", {}),
                    } if segment_source_config else {}),
            },
            summary={
                "segments": [
                    {
                        "name": s.name,
                        "start_sec": s.start_sec,
                        "stop_sec": s.stop_sec,
                        "duration_sec": s.duration_sec,
                    }
                    for s in segment_defs
                ],
            },
        ),
        ProvenanceStep(
            id="statistics",
            label="Segment statistics",
            description=statistics_description,
            parameters={
                "status": statistics_status,
                "families": sorted(stats_computed),
            },
        ),
        ProvenanceStep(
            id="export",
            label="Data export",
            description=export_description,
            parameters=export_parameters,
        ),
    ])

    def _payload_hash(payload: Any) -> str:
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=_safe_serialize,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    config_hashes = {"qc": qc_config.compute_hash()[:16]}
    if tier1_config is not None and hasattr(tier1_config, "compute_hash"):
        config_hashes["tier1"] = str(tier1_config.compute_hash())[:16]
    else:
        config_hashes["tier1"] = "unavailable"
    config_hashes["detection"] = (
        _payload_hash(detection_summary)
        if detection_summary
        else "unavailable"
    )
    interpolation_object = getattr(qc_config, "imputation", None)
    interpolation_config = (
        asdict(interpolation_object)
        if hasattr(interpolation_object, "__dataclass_fields__")
        else json_safe(interpolation_object)
    )
    config_hashes["interpolation"] = _payload_hash({
        "config": interpolation_config,
        "runtime_summary": interpolation_summary,
    })
    config_hashes["segment"] = (
        _payload_hash(segment_config)
        if segment_config
        else "unavailable"
    )
    if segment_source_config:
        config_hashes["segment_source"] = _payload_hash(segment_source_config)
    else:
        config_hashes["segment_source"] = "unavailable"

    record = ProvenanceRecord(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        software_versions=software_versions,
        config_hash=config_hashes["qc"],
        config_hashes=config_hashes,
        source_files=source_files,
        lineage_availability=dict(lineage_availability),
        raw_parent_lineage=raw_parent_lineage,
        steps=_chain_steps(steps),
        segment_definitions=[
            {
                "name": s.name,
                "start_sec": s.start_sec,
                "stop_sec": s.stop_sec,
                "duration_sec": s.duration_sec,
                "source": s.source,
            }
            for s in segment_defs
        ],
        analysis_fingerprint=analysis_fingerprint,
    )
    return record


def format_provenance_json(record: ProvenanceRecord, indent: int = 2) -> str:
    """Serialise a provenance record to indented JSON."""
    return json.dumps(record.to_dict(), indent=indent, default=_safe_serialize)


def format_provenance_text(record: ProvenanceRecord) -> str:
    """Render a human-readable text summary of the provenance record."""
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("NOVA PROCESSING PROVENANCE RECORD")
    lines.append("=" * 72)
    lines.append("")

    lines.append(f"Generated: {record.generated_at_utc}")
    if record.config_hash:
        lines.append(f"Config hash: {record.config_hash}")
    if record.analysis_fingerprint:
        lines.append(
            "Prepared-result comparison label (analysis_fingerprint, "
            f"truncated): {record.analysis_fingerprint}"
        )
    lines.append(
        "Scope note: this record contains exporter-supplied metadata; it does "
        "not establish complete lineage or exact reproducibility."
    )
    lines.append("")

    if record.software_versions:
        lines.append("Software versions:")
        for pkg, ver in sorted(record.software_versions.items()):
            lines.append(f"  {pkg}: {ver}")
        lines.append("")

    if record.source_files:
        lines.append("Source files:")
        for source in record.source_files:
            digest = source.get("hash", "N/A")
            lines.append(f"  {source.get('path', 'unknown')}  [{digest[:12]}...]")
        lines.append("")

    lines.append("-" * 72)
    lines.append("PROCESSING PIPELINE")
    lines.append("-" * 72)
    lines.append("")

    for idx, step in enumerate(record.steps, 1):
        step_status = str(step.parameters.get("status", "") or "").lower()
        if step.id == "export" and step_status not in {
            "",
            "completed",
            "ok",
            "done",
        }:
            arrow = "STATUS"
            target = step_status.upper().replace("_", " ")
        else:
            arrow = "->" if step.outputs else "OK"
            target = ", ".join(step.outputs) or "DONE"
        lines.append(f"  [{idx}] {step.label}  {arrow}  {target}")
        lines.append(f"      {step.description}")

        if step.parameters:
            params_str = ", ".join(
                f"{key}={value}" for key, value in step.parameters.items()
                if not isinstance(value, (list, dict)) or len(str(value)) < 60
            )
            if params_str:
                lines.append(f"      Parameters: {params_str}")

        if step.summary:
            for key, value in step.summary.items():
                if isinstance(value, dict):
                    lines.append(f"      {key}: {json.dumps(value, default=str)}")
                elif isinstance(value, list) and len(value) <= 5:
                    lines.append(f"      {key}: {value}")
                elif isinstance(value, list):
                    lines.append(f"      {key}: [{len(value)} items]")
                else:
                    lines.append(f"      {key}: {value}")

        lines.append("")

    if record.segment_definitions:
        lines.append("-" * 72)
        lines.append("SEGMENT DEFINITIONS")
        lines.append("-" * 72)
        lines.append("")
        for seg in record.segment_definitions:
            lines.append(
                f"  {seg['name']:20s}  "
                f"{seg['start_sec']:8.2f}s - {seg['stop_sec']:8.2f}s  "
                f"(duration: {seg['duration_sec']:.1f}s)"
            )
        lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)


def verify_methods_against_provenance(
    text: str,
    provenance: ProvenanceRecord | dict[str, Any],
) -> list[str]:
    """Return warnings where methods text diverges from provenance."""
    warnings: list[str] = []
    lowered = text.lower()
    steps = _step_lookup(provenance)

    qc_labels = {
        "qc_no_beat": ("no-beat QC evidence", "no-beat qc evidence"),
        "qc_physio_range": (
            "physiologic-plausibility review evidence",
            "physiologic-plausibility review evidence",
        ),
        "qc_rhythm_ibi": ("IBI rhythm QC evidence", "ibi rhythm qc evidence"),
        "qc_rhythm_bp_delta": (
            "blood-pressure rhythm QC evidence",
            "blood-pressure rhythm qc evidence",
        ),
    }

    has_retained_qc_steps = any(step_id.startswith("qc_") for step_id in steps)
    if (
        has_retained_qc_steps
        and "automated quality-control (qc) evidence checks" not in lowered
    ):
        warnings.append(
            "Methods text omits the retained QC evidence header, but provenance "
            "contains QC evidence steps."
        )

    legacy_layer_markers = {
        "qc_no_beat": ("device-state QC layer", "in layer a"),
        "qc_physio_range": ("physiologic plausibility QC layer", "in layer b"),
        "qc_rhythm_ibi": ("rhythm QC layer", "in layer d"),
        "qc_rhythm_bp_delta": ("rhythm QC layer", "in layer d"),
    }
    for step_id, (legacy_label, marker) in legacy_layer_markers.items():
        if marker in lowered:
            warnings.append(
                f"Methods text uses legacy {legacy_label} wording; retained QC evidence should be named directly."
            )

    for step_id, (label, marker) in qc_labels.items():
        in_text = marker in lowered
        in_provenance = step_id in steps
        if in_provenance and not in_text:
            warnings.append(
                f"Methods text omits {label}, but provenance includes step '{step_id}'."
            )
        if in_text and not in_provenance:
            warnings.append(
                f"Methods text describes {label}, but provenance does not include step '{step_id}'."
            )

    qc_rhythm_ibi = steps.get("qc_rhythm_ibi")
    if qc_rhythm_ibi:
        params = qc_rhythm_ibi["parameters"]
        ranges: list[Any] = []
        single_range = params.get("ibi_range_ms")
        if isinstance(single_range, list) and single_range:
            ranges.append(single_range)
        multi_ranges = params.get("ibi_ranges_ms")
        if isinstance(multi_ranges, list):
            ranges.extend(item for item in multi_ranges if isinstance(item, list))
        if ranges and not all(
            all(_text_has_number(text, value) for value in ibi_range)
            for ibi_range in ranges
        ):
            warnings.append("Methods text does not match the IBI physiologic range in provenance.")

    interpolation = steps.get("interpolation")
    if interpolation:
        method = interpolation["parameters"].get("method")
        if "did not interpolate" in lowered:
            warnings.append(
                "Methods text says interpolation was disabled, but provenance includes an interpolation step."
            )
        if method and str(method).lower() not in lowered:
            warnings.append(
                f"Methods text does not mention interpolation method '{method}' from provenance."
            )
    else:
        if "did not interpolate" not in lowered and "filled gaps created by artifact removal" in lowered:
            warnings.append(
                "Methods text describes interpolation, but provenance has no interpolation step."
            )

    tier1_processing = steps.get("tier1_processing")
    tier1_in_text = (
        "## tier 1 signal processing" in lowered
        or "prior to beat-level analysis, we applied automated tier 1" in lowered
    )
    if tier1_processing and not tier1_in_text:
        warnings.append(
            "Methods text omits Tier 1 raw signal processing, but provenance includes step 'tier1_processing'."
        )
    if tier1_in_text and not tier1_processing:
        warnings.append(
            "Methods text describes Tier 1 raw signal processing, but provenance does not include step 'tier1_processing'."
        )

    manual_peak_correction = steps.get("tier1_peak_correction")
    manual_edits_in_text = "manual peak corrections were applied" in lowered
    if manual_peak_correction and not manual_edits_in_text:
        warnings.append(
            "Methods text omits manual peak corrections, but provenance includes step 'tier1_peak_correction'."
        )
    if manual_edits_in_text and not manual_peak_correction:
        warnings.append(
            "Methods text describes manual peak corrections, but provenance does not include step 'tier1_peak_correction'."
        )

    return warnings


def format_verification_warnings(warnings: Sequence[str]) -> str:
    """Render verification warnings as a text artifact."""
    if not warnings:
        return "No verification warnings.\n"

    lines = [
        "METHODS / PROVENANCE VERIFICATION WARNINGS",
        "=" * 40,
        "",
    ]
    for idx, warning in enumerate(warnings, 1):
        lines.append(f"{idx}. {warning}")
    lines.append("")
    return "\n".join(lines)
