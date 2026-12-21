"""Pure graph model for the Pipeline Studio view.

The model deliberately reads from existing application state and does not
mutate it.  The Qt canvas can rebuild this graph whenever AppState changes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

from nova_desktop.pipeline_studio.tier1_presets import (
    iter_tier1_presets,
    raw_signal_categories,
)
from nova_desktop.pipeline_studio.workflow_presets import (
    evaluate_workflow_presets,
    first_applicable_workflow,
)


STATUS_NOT_AVAILABLE = "not_available"
STATUS_NOT_CONFIGURED = "not_configured"
STATUS_READY = "ready"
STATUS_RUNNING = "running"
STATUS_COMPLETE = "complete"
STATUS_STALE = "stale"
STATUS_WARNING = "warning"
STATUS_BLOCKED = "blocked"
STATUS_FAILED = "failed"
MAX_SIGNAL_LANES = 12
MAX_WORKFLOW_CATALOG_MATCHES = 24
_GUIDED_REVISION_ATTR = "_guided_first_study_revision"
_GUIDED_PREVIEW_ATTR = "_guided_first_study_preview_marker"
_RESERVED_QC_RESULT_KEYS = frozenset(
    {
        "flags",
        "beat_masks",
        "config",
        "summary",
        "summaries",
        "metadata",
        "version",
        "warnings",
        "errors",
    }
)
ATTENTION_STATUSES = frozenset(
    {
        STATUS_NOT_CONFIGURED,
        STATUS_STALE,
        STATUS_WARNING,
        STATUS_BLOCKED,
        STATUS_FAILED,
    }
)
ACTIONABLE_STATUSES = frozenset(
    {
        STATUS_NOT_CONFIGURED,
        STATUS_READY,
        STATUS_STALE,
        STATUS_WARNING,
        STATUS_BLOCKED,
        STATUS_FAILED,
    }
)


def advance_guided_first_study_revision(state: Any) -> int:
    """Invalidate a prior guided export preview after authoritative state changes."""

    try:
        revision = int(getattr(state, _GUIDED_REVISION_ATTR, 0) or 0) + 1
    except (TypeError, ValueError):
        revision = 1
    setattr(state, _GUIDED_REVISION_ATTR, revision)
    return revision


def mark_guided_first_study_previewed(state: Any) -> tuple[str, int]:
    """Mark the active recording's current revision as visibly previewed."""

    recording_id = str(getattr(state, "active_recording", "") or "")
    try:
        revision = int(getattr(state, _GUIDED_REVISION_ATTR, 0) or 0)
    except (TypeError, ValueError):
        revision = 0
    marker = (recording_id, revision)
    setattr(state, _GUIDED_PREVIEW_ATTR, marker)
    return marker


def guided_first_study_preview_is_current(state: Any) -> bool:
    """Return whether the active recording was previewed at its current revision."""

    recording_id = str(getattr(state, "active_recording", "") or "")
    if not recording_id:
        return False
    try:
        revision = int(getattr(state, _GUIDED_REVISION_ATTR, 0) or 0)
    except (TypeError, ValueError):
        revision = 0
    marker = getattr(state, _GUIDED_PREVIEW_ATTR, None)
    return isinstance(marker, (tuple, list)) and tuple(marker) == (
        recording_id,
        revision,
    )

_PORTS_BY_STAGE_TYPE: Mapping[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "input": ((), ("recording", "native_signals", "raw_signals")),
    "import_mapping": (("recording",), ("mapped_signals", "signal_inventory")),
    "inventory": (("native_signals", "raw_signals"), ("signal_inventory",)),
    "workflow_preset": (
        ("recording", "signal_inventory", "raw_signals"),
        ("workflow_guidance",),
    ),
    "add_signals": (("signal_inventory",), ("selected_signals",)),
    "selection": (("signal_inventory",), ("selected_signals",)),
    "signal_selection": (("signal_inventory",), ("selected_signal",)),
    "unselected_signals": (("signal_inventory",), ("inactive_signal",)),
    "unselected_signal": (("signal_inventory",), ("inactive_signal",)),
    "clean_signals": (("selected_signals", "raw_signals"), ("cleaned_signals",)),
    "tier1_processing": (("raw_signals",), ("tier1_events", "derived_signals")),
    "tier1_raw_channel": (("raw_signals",), ("tier1_channel_events",)),
    "tier1_preset": (("preset_catalog",), ("tier1_config_update",)),
    "tier1_manual_edits": (("tier1_events",), ("corrected_tier1_events",)),
    "derived_signal": (("corrected_tier1_events",), ("derived_signals",)),
    "detection_profile": (("selected_signals",), ("assigned_profiles",)),
    "signal_profile": (("selected_signal",), ("assigned_profile",)),
    "detection_run": (("selected_signals", "assigned_profiles"), ("cleaned_signals",)),
    "signal_detection": (("selected_signal", "assigned_profile"), ("cleaned_signal",)),
    "qc_inputs": (("retained_qc_inputs",), ("qc_masks",)),
    "qc": (("cleaned_signals", "device_flags"), ("qc_masks",)),
    "signal_qc": (("cleaned_signal", "qc_masks"), ("qc_signal_mask",)),
    "review": (("qc_masks", "cleaned_signals"), ("reviewed_signals",)),
    "signal_review": (("qc_signal_mask", "cleaned_signal"), ("reviewed_signal",)),
    "segments": (("selected_signals", "reviewed_signals"), ("segment_definitions",)),
    "segment_compute": (
        ("segment_definitions", "reviewed_signals", "qc_masks"),
        ("segment_results",),
    ),
    "metrics": (("segment_results",), ("metric_table",)),
    "study_metadata": (("metric_table", "segment_results"), ("metadata_ready",)),
    "export_preview": (
        ("metric_table", "segment_results", "metadata_ready"),
        ("validated_preview",),
    ),
    "export": (
        ("metric_table", "segment_results", "metadata_ready", "validated_preview"),
        ("export_artifacts",),
    ),
    "signal_lane_summary": (("selected_signals",), ("summarized_signal_lanes",)),
}


@dataclass(frozen=True)
class PipelineNode:
    """One visual workflow node."""

    id: str
    stage_type: str
    title: str
    subtitle: str = ""
    status: str = STATUS_NOT_AVAILABLE
    owner_action: str | None = None
    detail_lines: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    lane: str = "workflow"
    input_ports: tuple[str, ...] = ()
    output_ports: tuple[str, ...] = ()
    compatibility: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineEdge:
    """Directed relationship between two workflow nodes."""

    source_id: str
    target_id: str
    edge_type: str = "data_flow"
    label: str = ""
    source_port: str = ""
    target_port: str = ""
    compatibility: str = ""


@dataclass(frozen=True)
class PipelineGraph:
    """Deterministic graph description consumed by the Qt view."""

    nodes: tuple[PipelineNode, ...]
    edges: tuple[PipelineEdge, ...]
    mode: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        nodes = tuple(_node_with_port_defaults(node) for node in self.nodes)
        object.__setattr__(
            self,
            "nodes",
            nodes,
        )
        nodes_by_id = {node.id: node for node in nodes}
        object.__setattr__(
            self,
            "edges",
            tuple(_edge_with_port_defaults(edge, nodes_by_id) for edge in self.edges),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def node_by_id(self, node_id: str) -> PipelineNode | None:
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None

    def owner_actions(self) -> tuple[str, ...]:
        """Return distinct owner actions emitted by the graph, in graph order."""
        actions: list[str] = []
        seen: set[str] = set()
        for node in self.nodes:
            action = node.owner_action
            if not action or action in seen:
                continue
            actions.append(action)
            seen.add(action)
        return tuple(actions)

    def status_counts(self) -> dict[str, int]:
        """Return node counts keyed by status."""
        counts: dict[str, int] = {}
        for node in self.nodes:
            counts[node.status] = counts.get(node.status, 0) + 1
        return counts

    def running_node(self) -> PipelineNode | None:
        """Return the active running node, preferring the main workflow lane."""
        for node in self.nodes:
            if node.lane == "workflow" and node.status == STATUS_RUNNING:
                return node
        for node in self.nodes:
            if node.status == STATUS_RUNNING:
                return node
        return None

    def attention_nodes(self) -> tuple[PipelineNode, ...]:
        """Return nodes that should be surfaced in the issue workflow."""
        return tuple(
            node
            for node in self.nodes
            if not bool(node.metadata.get("canvas_hidden", False))
            and (node.status in ATTENTION_STATUSES or bool(node.warnings))
        )

    def next_action_node(self) -> PipelineNode | None:
        """Return the first workflow node whose existing owner action can advance state."""
        if self.running_node() is not None:
            return None
        for node in self.nodes:
            if node.lane != "workflow":
                continue
            if node.status not in ACTIONABLE_STATUSES:
                continue
            if not node.owner_action:
                continue
            return node
        return None


def build_pipeline_graph(
    state: Any,
    *,
    study: Any | None = None,
    mode: str = "beginner",
    active_worker: Any | None = None,
    include_available: bool = False,
) -> PipelineGraph:
    """Convenience wrapper around :class:`PipelineGraphModel`."""

    return PipelineGraphModel(state, study=study, active_worker=active_worker).build(
        mode=mode,
        include_available=include_available,
    )


def build_pipeline_ai_trace(
    state: Any,
    *,
    study: Any | None = None,
    mode: str = "advanced",
    active_worker: Any | None = None,
    include_available: bool = False,
    max_attention_nodes: int = 8,
    max_invalidation_edges: int = 8,
) -> dict[str, Any]:
    """Return a bounded Pipeline Studio trace for AI guidance/autonomy.

    The trace is deliberately view-oriented: it exposes the same workflow
    status and owner-action hints as Pipeline Studio, but it is not an
    authoritative analysis artifact and never replaces export/provenance truth.
    """

    graph = build_pipeline_graph(
        state,
        study=study,
        mode=mode,
        active_worker=active_worker,
        include_available=include_available,
    )
    next_node = graph.next_action_node()
    running_node = graph.running_node()
    attention_nodes = graph.attention_nodes()
    invalidation_edges = tuple(
        edge for edge in graph.edges if edge.edge_type == "invalidates"
    )
    metadata = dict(graph.metadata)
    attention_limit = _ai_trace_limit(max_attention_nodes, 8)
    invalidation_limit = _ai_trace_limit(max_invalidation_edges, 8)
    qc_missing_coverage = tuple(metadata.get("qc_missing_coverage") or ())
    qc_missing_preview = qc_missing_coverage[:8]

    return {
        "schema_version": "pipeline_studio_ai_trace.v1",
        "snapshot_role": "explanatory_workflow_trace",
        "is_authoritative_analysis_record": False,
        "mode": graph.mode,
        "source": "PipelineGraphModel",
        "status_counts": graph.status_counts(),
        "stage_statuses": dict(
            metadata.get("statuses", {})
            if isinstance(metadata.get("statuses"), Mapping)
            else {}
        ),
        "visual_scope": _ai_trace_visual_scope_payload(metadata),
        "owner_actions": list(graph.owner_actions()),
        "running_node": (
            _ai_trace_node_payload(running_node) if running_node is not None else None
        ),
        "next_action": _ai_trace_next_action_payload(next_node),
        "attention_count": len(attention_nodes),
        "attention_nodes": [
            _ai_trace_node_payload(node)
            for node in attention_nodes[:attention_limit]
        ],
        "hidden_attention_count": max(0, len(attention_nodes) - attention_limit),
        "invalidation_edges": [
            _ai_trace_edge_payload(edge, graph)
            for edge in invalidation_edges[:invalidation_limit]
        ],
        "hidden_invalidation_edge_count": max(
            0,
            len(invalidation_edges) - invalidation_limit,
        ),
        "readiness": {
            "segment_count": int(metadata.get("segment_count") or 0),
            "segment_result_count": int(metadata.get("segment_result_count") or 0),
            "segment_stale": bool(metadata.get("segment_stale")),
            "selected_count": int(metadata.get("selected_count") or 0),
            "study_selected_count": int(metadata.get("study_selected_count") or 0),
            "study_selected_missing_count": int(
                metadata.get("study_selected_missing_count") or 0
            ),
            "unassigned_count": int(metadata.get("unassigned_count") or 0),
            "detection_complete_count": int(
                metadata.get("detection_complete_count") or 0
            ),
            "qc_has_results": bool(metadata.get("qc_has_results")),
            "qc_covered_signal_count": int(metadata.get("qc_covered_count") or 0),
            "qc_missing_coverage_count": len(qc_missing_coverage),
            "qc_missing_coverage": list(qc_missing_preview),
            "qc_missing_coverage_hidden_count": max(
                0,
                len(qc_missing_coverage) - len(qc_missing_preview),
            ),
            "bids_required_missing_count": int(
                metadata.get("bids_required_missing_count") or 0
            ),
            "bids_sampling_frequency_issue_count": int(
                metadata.get("bids_sampling_frequency_issue_count") or 0
            ),
            "bids_task_label_fallback_count": int(
                metadata.get("bids_task_label_fallback_count") or 0
            ),
        },
        "authority_boundary": {
            "conflict_policy": (
                "If this Pipeline Studio trace disagrees with methods, "
                "provenance, export manifests, or worker outputs, surface the "
                "mismatch and treat those authoritative artifacts as higher "
                "priority."
            ),
            "delegates_to_existing_owners": True,
            "direct_scientific_computation": False,
        },
    }


def _ai_trace_limit(value: Any, default: int) -> int:
    """Return a safe non-negative item limit for bounded AI trace payloads."""

    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = default
    return max(0, limit)


def _ai_trace_visual_scope_payload(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact description of what the trace intentionally hides/shows."""

    visibility_scope = str(metadata.get("visibility_scope") or "in_use")
    shows_available = visibility_scope == "all_available"
    available_hidden_count = int(metadata.get("available_hidden_count") or 0)
    shown_counts = {
        "selected_signal_lanes": int(metadata.get("selected_shown_count") or 0),
        "unselected_signal_lanes": int(metadata.get("unselected_shown_count") or 0),
        "raw_tier1_lanes": int(metadata.get("raw_shown_count") or 0),
    }
    hidden_counts = {
        "selected_signal_lanes": int(metadata.get("selected_hidden_count") or 0),
        "unselected_signal_lanes": (
            int(metadata.get("unselected_hidden_count") or 0) if shows_available else 0
        ),
        "raw_tier1_lanes": int(metadata.get("raw_hidden_count") or 0),
    }
    filtered_counts = {
        "available_only_items": available_hidden_count,
        "unselected_signal_lanes": (
            0 if shows_available else int(metadata.get("unselected_hidden_count") or 0)
        ),
        "workflow_templates": 0
        if shows_available
        else int(metadata.get("workflow_preset_count") or 0),
        "tier1_presets": 0
        if shows_available
        else int(metadata.get("tier1_preset_count") or 0),
    }
    return {
        "visibility_scope": visibility_scope,
        "shows_available_only_items": shows_available,
        "shows_active_pipeline_only": not shows_available,
        "is_truncated": any(count > 0 for count in hidden_counts.values()),
        "has_filtered_available_items": available_hidden_count > 0,
        "shown_counts": shown_counts,
        "hidden_counts": hidden_counts,
        "filtered_counts": filtered_counts,
        "available_only_items_filtered": available_hidden_count,
        "selected_signal_lanes_shown": shown_counts["selected_signal_lanes"],
        "selected_signal_lanes_hidden": hidden_counts["selected_signal_lanes"],
        "unselected_signal_lanes_shown": shown_counts["unselected_signal_lanes"],
        "unselected_signal_lanes_hidden": hidden_counts["unselected_signal_lanes"],
        "raw_tier1_lanes_shown": shown_counts["raw_tier1_lanes"],
        "raw_tier1_lanes_hidden": hidden_counts["raw_tier1_lanes"],
        "note": (
            "In Use scope hides available-only signals/templates/presets so the "
            "trace mirrors the active pipeline. Use include_available=True for "
            "exploratory inventory/template context."
        ),
    }


def _ai_trace_node_payload(node: PipelineNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "stage_type": node.stage_type,
        "title": node.title,
        "status": node.status,
        "owner_action": node.owner_action or "",
        "lane": node.lane,
        "subtitle": node.subtitle,
        "warnings": list(node.warnings),
        "details": list(node.detail_lines[:4]),
        "metrics": list(node.metrics[:4]),
    }


def _ai_trace_next_action_payload(node: PipelineNode | None) -> dict[str, Any]:
    if node is None:
        return {
            "available": False,
            "disabled_reason": "pipeline_current_or_operation_running",
        }
    return {
        "available": bool(node.owner_action),
        "node": _ai_trace_node_payload(node),
        "owner_action": node.owner_action or "",
        "reason": _ai_trace_next_action_reason(node),
    }


def _ai_trace_next_action_reason(node: PipelineNode) -> str:
    if node.status == STATUS_STALE:
        return f"{node.title} is stale and should be refreshed through its owner."
    if node.status == STATUS_NOT_CONFIGURED:
        return f"{node.title} needs configuration through its owner."
    if node.status == STATUS_BLOCKED:
        return f"{node.title} is blocked; inspect warnings/details first."
    if node.status == STATUS_WARNING:
        return f"{node.title} has warnings and needs review."
    if node.status == STATUS_FAILED:
        return f"{node.title} failed on the last attempt."
    if node.status == STATUS_READY:
        return f"{node.title} is ready to run."
    return f"{node.title} is the next actionable Pipeline Studio node."


def _ai_trace_edge_payload(
    edge: PipelineEdge,
    graph: PipelineGraph,
) -> dict[str, Any]:
    source = graph.node_by_id(edge.source_id)
    target = graph.node_by_id(edge.target_id)
    return {
        "source_id": edge.source_id,
        "source_title": source.title if source is not None else edge.source_id,
        "target_id": edge.target_id,
        "target_title": target.title if target is not None else edge.target_id,
        "edge_type": edge.edge_type,
        "label": edge.label,
        "compatibility": edge.compatibility,
    }


def _node_with_port_defaults(node: PipelineNode) -> PipelineNode:
    default_inputs, default_outputs = _PORTS_BY_STAGE_TYPE.get(node.stage_type, ((), ()))
    return replace(
        node,
        input_ports=node.input_ports or default_inputs,
        output_ports=node.output_ports or default_outputs,
        compatibility=node.compatibility or _compatibility_from_status(node.status),
    )


def _edge_with_port_defaults(
    edge: PipelineEdge,
    nodes_by_id: Mapping[str, PipelineNode],
) -> PipelineEdge:
    source = nodes_by_id.get(edge.source_id)
    target = nodes_by_id.get(edge.target_id)
    if source is None or target is None:
        return replace(edge, compatibility=edge.compatibility or "unresolved")
    source_port = edge.source_port
    target_port = edge.target_port
    if not source_port or not target_port:
        inferred_source, inferred_target = _infer_edge_ports(edge.edge_type, source, target)
        source_port = source_port or inferred_source
        target_port = target_port or inferred_target
    return replace(
        edge,
        source_port=source_port,
        target_port=target_port,
        compatibility=edge.compatibility
        or _edge_compatibility(edge.edge_type, source_port, target_port),
    )


def _infer_edge_ports(
    edge_type: str,
    source: PipelineNode,
    target: PipelineNode,
) -> tuple[str, str]:
    if edge_type == "invalidates":
        return "configuration", "downstream_result"
    if edge_type == "config_applies":
        return "configuration", _first_port(target.input_ports)
    if edge_type == "qc_masks":
        target_port = (
            "device_flags"
            if "device_flags" in target.input_ports
            else _first_port(target.input_ports)
        )
        return _first_port(source.output_ports), target_port
    common = _first_common_port(source.output_ports, target.input_ports)
    if common:
        return common, common
    return _first_port(source.output_ports), _first_port(target.input_ports)


def _edge_compatibility(edge_type: str, source_port: str, target_port: str) -> str:
    if edge_type == "invalidates":
        return "invalidation"
    if not source_port or not target_port:
        return "not_typed"
    if source_port == target_port:
        return "compatible"
    if edge_type in {"config_applies", "qc_masks", "derives", "export_includes"}:
        return "compatible_checked"
    return "compatible_fallback"


def _first_common_port(source_ports: Sequence[str], target_ports: Sequence[str]) -> str:
    target_set = set(target_ports)
    for port in source_ports:
        if port in target_set:
            return port
    return ""


def _first_port(ports: Sequence[str]) -> str:
    return str(ports[0]) if ports else ""


def _compatibility_from_status(status: str) -> str:
    if status == STATUS_NOT_AVAILABLE:
        return "not_applicable"
    if status == STATUS_NOT_CONFIGURED:
        return "missing_configuration"
    if status == STATUS_BLOCKED:
        return "missing_prerequisite"
    if status == STATUS_FAILED:
        return "failed"
    if status == STATUS_STALE:
        return "compatible_stale"
    return "compatible"


class PipelineGraphModel:
    """Build a non-mutating workflow graph from current Physiogazing state."""

    def __init__(
        self,
        state: Any,
        *,
        study: Any | None = None,
        active_worker: Any | None = None,
    ) -> None:
        self._state = state
        self._study = study
        self._active_worker = active_worker

    def build(
        self,
        *,
        mode: str = "beginner",
        include_available: bool = False,
    ) -> PipelineGraph:
        normalized = "advanced" if str(mode).lower() == "advanced" else "beginner"
        facts = self._collect_facts()
        facts["include_available"] = bool(include_available)
        if normalized == "advanced":
            nodes, edges = self._build_advanced(facts)
        else:
            nodes, edges = self._build_beginner(facts)
        return PipelineGraph(
            nodes=tuple(nodes),
            edges=tuple(edges),
            mode=normalized,
            metadata=_graph_metadata(facts),
        )

    # ------------------------------------------------------------------
    # Graph shapes
    # ------------------------------------------------------------------

    def _build_beginner(self, facts: dict[str, Any]) -> tuple[list[PipelineNode], list[PipelineEdge]]:
        workflow_nodes = [
            self._input_node(facts),
            self._import_mapping_node(facts),
            PipelineNode(
                id="beginner:selection",
                stage_type="selection",
                title="Select Signals",
                subtitle=self._selection_subtitle(facts),
                status=facts["selection_status"],
                owner_action="signal_selection",
                detail_lines=(
                    f"{facts['selected_count']} selected in current recording",
                    f"{facts['study_selected_count']} selected study-wide",
                    f"{facts['inventory_count']} available",
                    f"{facts['study_selected_missing_count']} study-wide unavailable here",
                ),
                warnings=facts["selection_warnings"],
            ),
            PipelineNode(
                id="beginner:clean",
                stage_type="clean_signals",
                title="Clean Signals",
                subtitle=self._clean_subtitle(facts),
                status=facts["clean_status"],
                owner_action=self._clean_owner_action(facts),
                detail_lines=(
                    self._tier1_summary(facts),
                    self._detection_summary(facts),
                    self._profile_summary(facts),
                ),
                metrics=tuple(facts["detection_metrics"]),
                warnings=facts["detection_warnings"],
            ),
            self._qc_node(facts, node_id="beginner:qc"),
            self._review_node(facts, node_id="beginner:review"),
            PipelineNode(
                id="beginner:segments",
                stage_type="segments",
                title="Analysis Segments",
                subtitle=self._segments_subtitle(facts),
                status=facts["segment_def_status"],
                owner_action="segments",
                detail_lines=tuple(facts["segment_def_details"]),
                metrics=tuple(facts["segment_metrics"]),
                warnings=facts["segment_def_warnings"],
            ),
            PipelineNode(
                id="beginner:results",
                stage_type="segment_compute",
                title="Refresh Results",
                subtitle=f"{facts['segment_result_count']} result object(s)",
                status=(
                    facts["segment_compute_status"]
                    if facts["segment_count"]
                    else STATUS_NOT_AVAILABLE
                ),
                owner_action=(
                    "compute_segments" if facts["segment_count"] else None
                ),
                detail_lines=(
                    f"{facts['segment_result_count']} result object(s)",
                )
                + (
                    tuple(facts["segment_compute_details"])
                    if facts["segment_count"]
                    else ("Define analysis segments before refreshing results.",)
                ),
                metrics=tuple(facts["segment_metrics"]),
                warnings=(
                    facts["segment_compute_warnings"]
                    if facts["segment_count"]
                    else ()
                ),
            ),
            self._study_metadata_node(facts, node_id="beginner:metadata"),
            self._export_preview_node(facts),
            replace(
                self._export_node(facts, node_id="beginner:export"),
                status=facts["guided_export_status"],
                warnings=tuple(facts["guided_export_warnings"]),
            ),
        ]
        guided_total = len(workflow_nodes)
        workflow_nodes = [
            replace(
                node,
                metadata={
                    **dict(node.metadata),
                    "guided_step": index,
                    "guided_total": guided_total,
                    "guided_first_study": True,
                },
            )
            for index, node in enumerate(workflow_nodes, start=1)
        ]
        guide = self._workflow_guide_node(facts)
        nodes = workflow_nodes + [guide]
        edges = _chain_edges([node.id for node in workflow_nodes])
        edges.append(
            PipelineEdge(
                "input",
                guide.id,
                "guides",
                "workflow template matched to current recording",
            )
        )
        target = _beginner_workflow_preset_target_node_id(guide)
        if target:
            edges.append(
                PipelineEdge(
                    guide.id,
                    target,
                    "guides",
                    "start opens the existing owner for the first step",
                )
            )
        return nodes, edges

    def _build_advanced(self, facts: dict[str, Any]) -> tuple[list[PipelineNode], list[PipelineEdge]]:
        stage_nodes = [
            self._input_node(facts),
            PipelineNode(
                id="inventory",
                stage_type="inventory",
                title="Signal Inventory",
                subtitle=f"{facts['inventory_count']} discovered signal(s)",
                status=facts["inventory_status"],
                owner_action="signal_selection",
                detail_lines=(
                    f"{facts['session_signal_count']} current-session signal(s)",
                    f"{facts['study_signal_count']} study signal(s)",
                    f"{facts['raw_count']} raw Tier 1 channel(s)",
                ),
            ),
            PipelineNode(
                id="tier1",
                stage_type="tier1_processing",
                title="Tier 1 Raw Processing",
                subtitle=self._tier1_summary(facts),
                status=facts["tier1_status"],
                owner_action=self._tier1_owner_action(facts),
                detail_lines=tuple(facts["tier1_details"]),
                metrics=tuple(facts["tier1_metrics"]),
                warnings=tuple(facts["tier1_warnings"]),
            ),
            PipelineNode(
                id="tier1_edits",
                stage_type="tier1_manual_edits",
                title="Tier 1 Peak Edits",
                subtitle=self._tier1_edit_subtitle(facts),
                status=facts["tier1_edit_status"],
                owner_action="tier1_panel",
                detail_lines=tuple(facts["tier1_edit_details"]),
            ),
            PipelineNode(
                id="derived_signals",
                stage_type="derived_signal",
                title="Derived Signals",
                subtitle=f"{facts['derived_count']} derived signal(s)",
                status=facts["derived_status"],
                owner_action="signal_selection",
                detail_lines=tuple(facts["derived_details"]),
            ),
            PipelineNode(
                id="selection",
                stage_type="selection",
                title="Signal Selection",
                subtitle=self._selection_subtitle(facts),
                status=facts["selection_status"],
                owner_action="signal_selection",
                detail_lines=(
                    f"{facts['selected_count']} selected in current recording",
                    f"{facts['study_selected_count']} selected study-wide",
                    f"{facts['study_selected_missing_count']} study-wide unavailable here",
                ),
                warnings=facts["selection_warnings"],
            ),
            PipelineNode(
                id="segment_defs",
                stage_type="segments",
                title="Analysis Segments",
                subtitle=self._segments_subtitle(facts),
                status=facts["segment_def_status"],
                owner_action="segments",
                detail_lines=tuple(facts["segment_def_details"]),
                metrics=tuple(facts["segment_metrics"]),
                warnings=facts["segment_def_warnings"],
            ),
            PipelineNode(
                id="profiles",
                stage_type="detection_profile",
                title="Detection Profiles",
                subtitle=self._profile_summary(facts),
                status=facts["profile_status"],
                owner_action="detection_profiles",
                detail_lines=tuple(facts["profile_details"]),
                warnings=facts["profile_warnings"],
            ),
            PipelineNode(
                id="detection",
                stage_type="detection_run",
                title="Run Detection",
                subtitle=self._detection_summary(facts),
                status=facts["detection_status"],
                owner_action="run_detection",
                detail_lines=tuple(facts["detection_details"]),
                metrics=tuple(facts["detection_metrics"]),
                warnings=facts["detection_warnings"],
            ),
            self._qc_node(facts, node_id="qc"),
            self._review_node(facts, node_id="review"),
            PipelineNode(
                id="segment_compute",
                stage_type="segment_compute",
                title="Refresh Results",
                subtitle=f"{facts['segment_result_count']} result object(s)",
                status=(
                    facts["segment_compute_status"]
                    if facts["segment_count"]
                    else STATUS_NOT_AVAILABLE
                ),
                owner_action=(
                    "compute_segments" if facts["segment_count"] else None
                ),
                detail_lines=(
                    tuple(facts["segment_compute_details"])
                    if facts["segment_count"]
                    else ("Define analysis segments before refreshing results.",)
                ),
                metrics=tuple(facts["segment_metrics"]),
                warnings=(
                    facts["segment_compute_warnings"]
                    if facts["segment_count"]
                    else ()
                ),
            ),
            PipelineNode(
                id="metrics",
                stage_type="metrics",
                title="Metrics Selection",
                subtitle=facts["metrics_subtitle"],
                status=facts["metrics_status"],
                owner_action="export_parameters",
                detail_lines=tuple(facts["metrics_details"]),
            ),
            self._study_metadata_node(facts, node_id="study_metadata"),
            self._export_node(facts, node_id="export"),
        ]
        include_available = bool(facts.get("include_available", False))
        sidecar_nodes: list[PipelineNode] = []
        if include_available:
            for index, match in enumerate(facts.get("workflow_presets", ())):
                preset = match.preset
                workflow_next_action = _workflow_next_action(match, facts)
                workflow_start_action = _workflow_template_start_owner_action(
                    workflow_next_action,
                )
                sidecar_nodes.append(
                    PipelineNode(
                        id=f"workflow_preset:{preset.preset_id}",
                        stage_type="workflow_preset",
                        title=preset.title,
                        subtitle="Workflow template",
                        status=STATUS_READY if match.applicable else STATUS_NOT_AVAILABLE,
                        owner_action=workflow_start_action,
                        detail_lines=(
                            f"Next existing step: {_workflow_action_label(workflow_next_action)}.",
                        )
                        + match.detail_lines(),
                        metrics=(
                            f"{len(match.matched_signals)} matching signal(s)",
                            (
                                "Raw categories: "
                                + ", ".join(
                                    category.upper()
                                    for category in match.matched_tier1_categories
                                )
                            )
                            if match.matched_tier1_categories
                            else "No raw Tier 1 category required",
                        ),
                        warnings=tuple(match.missing_requirements),
                        lane=f"workflow_preset:{index:02d}",
                        metadata={
                            "workflow_preset": preset.preset_id,
                            "first_action": preset.first_action,
                            "next_action": workflow_next_action,
                            "start_action": workflow_start_action or "",
                            "steps": preset.steps,
                            "direct_apply": preset.direct_apply,
                            "recommended_tier1_preset": preset.recommended_tier1_preset,
                            "default_detection_profile": preset.default_detection_profile,
                            "export_parameter_preset": preset.export_parameter_preset,
                            "applicable": match.applicable,
                            "matched_signals": match.matched_signals,
                            "matched_tier1_categories": match.matched_tier1_categories,
                            "missing_requirements": match.missing_requirements,
                        },
                    )
                )
        if include_available and facts["unselected_count"]:
            sidecar_nodes.append(
                PipelineNode(
                    id="unselected_signals",
                    stage_type="unselected_signals",
                    title="Unselected Signals",
                    subtitle=f"{facts['unselected_count']} available but inactive",
                    status=STATUS_NOT_CONFIGURED,
                    owner_action="signal_selection",
                    detail_lines=tuple(facts["unselected_details"]),
                    metrics=("Inactive in detection, QC, review, segment metrics, and export",),
                    lane="sidecar",
                )
            )
            for index, signal_name in enumerate(facts["unselected_signals"][:MAX_SIGNAL_LANES]):
                token = _signal_node_token(signal_name)
                sidecar_nodes.append(
                    PipelineNode(
                        id=f"unselected:{index:02d}:{token}",
                        stage_type="unselected_signal",
                        title=_short_signal_title(signal_name),
                        subtitle="Available, not selected",
                        status=STATUS_NOT_CONFIGURED,
                        owner_action="signal_selection",
                        detail_lines=(
                            f"Signal ID: {signal_name}",
                            "Inactive in detection, QC, review, segment metrics, and export.",
                        ),
                        metrics=("Drag onto Signal Selection to include.",),
                        lane=f"unselected:{index:02d}",
                        metadata={"signal": signal_name},
                    )
                )
            hidden_unselected = facts["unselected_hidden_count"]
            if hidden_unselected > 0:
                sidecar_nodes.append(
                    PipelineNode(
                        id="unselected_overflow",
                        stage_type="unselected_signal",
                        title="More Unselected Signals",
                        subtitle=f"{hidden_unselected} inactive signal(s) hidden",
                        status=STATUS_WARNING,
                        owner_action="signal_selection",
                        detail_lines=(
                            f"Pipeline Studio shows the first {MAX_SIGNAL_LANES} inactive signals.",
                            "Open Signal Selection for the full study inventory.",
                        ),
                        metrics=("Inactive signals are not processed or exported.",),
                        lane=f"unselected:{MAX_SIGNAL_LANES:02d}",
                        metadata={"hidden_unselected_count": hidden_unselected},
                    )
                )
        elif facts["unselected_count"]:
            sidecar_nodes.append(
                PipelineNode(
                    id="add_signals",
                    stage_type="add_signals",
                    title="Add Signals",
                    subtitle=f"{facts['unselected_count']} available outside pipeline",
                    status=STATUS_READY,
                    owner_action="signal_selection",
                    detail_lines=(
                        f"{facts['unselected_count']} signal(s) exist but are not selected.",
                        "In Use view hides inactive signal lanes so the graph shows the active pipeline.",
                        "Switch Scope to All Available to inspect unused signals and templates.",
                    ),
                    metrics=("Only selected signals flow through detection, QC, review, segments, and export.",),
                    lane="sidecar",
                    metadata={"hidden_available_signals": facts["unselected_count"]},
                )
            )
        raw_categories = _safe_mapping(facts.get("raw_signal_categories", {}))
        raw_signal_names = [
            str(name)
            for name in raw_categories
            if str(name or "").strip()
        ]
        for index, raw_signal_name in enumerate(raw_signal_names[:MAX_SIGNAL_LANES]):
            category = str(raw_categories.get(raw_signal_name, "raw") or "raw")
            token = _signal_node_token(raw_signal_name)
            sidecar_nodes.append(
                PipelineNode(
                    id=f"tier1_raw:{index:02d}:{token}",
                    stage_type="tier1_raw_channel",
                    title=_short_signal_title(raw_signal_name),
                    subtitle=f"Raw {category.upper()} channel",
                    status=facts["tier1_status"],
                    owner_action="tier1_panel",
                    detail_lines=(
                        f"Signal ID: {raw_signal_name}",
                        f"Tier 1 category: {category}",
                    ),
                    metrics=("Drop a compatible Tier 1 preset here.",)
                    if category in {"ecg", "resp", "ppg"}
                    else ("Configure in Tier 1 Settings.",),
                    warnings=tuple(facts["tier1_warnings"][:2]),
                    lane=f"tier1_raw:{index:02d}",
                    metadata={
                        "raw_signal": raw_signal_name,
                        "tier1_category": category,
                    },
                )
            )
        hidden_raw = len(raw_signal_names) - min(len(raw_signal_names), MAX_SIGNAL_LANES)
        if hidden_raw > 0:
            sidecar_nodes.append(
                PipelineNode(
                    id="tier1_raw_overflow",
                    stage_type="tier1_raw_channel",
                    title="More Raw Channels",
                    subtitle=f"{hidden_raw} raw channel(s) hidden",
                    status=STATUS_WARNING,
                    owner_action="tier1_settings",
                    detail_lines=(
                        f"Pipeline Studio shows the first {MAX_SIGNAL_LANES} raw channels.",
                        "Open Tier 1 Settings for the full raw inventory.",
                    ),
                    lane=f"tier1_raw:{MAX_SIGNAL_LANES:02d}",
                )
            )
        if include_available:
            for index, preset in enumerate(facts.get("tier1_presets", ())):
                sidecar_nodes.append(
                    PipelineNode(
                        id=f"tier1_preset:{preset.preset_id}",
                        stage_type="tier1_preset",
                        title=preset.title,
                        subtitle=f"{preset.category.upper()} preset",
                        status=STATUS_READY,
                        owner_action="tier1_settings",
                        detail_lines=preset.detail_lines(),
                        metrics=("Drag onto Tier 1 or a compatible raw channel.",),
                        warnings=(
                            ("Experimental preset; review detected events after applying.",)
                            if preset.experimental
                            else ()
                        ),
                        lane=f"tier1_preset:{index:02d}",
                        metadata={
                            "tier1_preset": preset.preset_id,
                            "tier1_category": preset.category,
                            "updates": dict(preset.updates),
                        },
                    )
                )
        if facts["retained_qc_input_count"]:
            sidecar_nodes.append(
                PipelineNode(
                    id="qc_inputs",
                    stage_type="qc_inputs",
                    title="QC Inputs",
                    subtitle=f"{facts['retained_qc_input_count']} retained input channel(s)",
                    status=STATUS_COMPLETE,
                    owner_action="run_qc",
                    detail_lines=tuple(facts["retained_qc_input_details"]),
                    metrics=("No-beat evidence supports retained QC",),
                )
            )
        signal_nodes, signal_edges = self._build_signal_lane_nodes(facts)
        nodes = stage_nodes + sidecar_nodes + signal_nodes
        edges = _chain_edges([node.id for node in stage_nodes])
        edges.extend(
            [
                PipelineEdge(
                    "tier1",
                    "detection",
                    "invalidates",
                    _invalidation_label(
                        "Tier 1 changes invalidate detection",
                        facts["detection_status"],
                    ),
                    compatibility=_invalidation_compatibility(facts["detection_status"]),
                ),
                PipelineEdge(
                    "detection",
                    "qc",
                    "invalidates",
                    _invalidation_label(
                        "Detection changes invalidate QC",
                        facts["qc_status"],
                    ),
                    compatibility=_invalidation_compatibility(facts["qc_status"]),
                ),
                PipelineEdge(
                    "qc",
                    "segment_compute",
                    "invalidates",
                    _invalidation_label(
                        "QC masks invalidate segment results",
                        facts["segment_compute_status"],
                    ),
                    compatibility=_invalidation_compatibility(facts["segment_compute_status"]),
                ),
            ]
        )
        if sidecar_nodes:
            if include_available and facts["unselected_count"]:
                edges.append(
                    PipelineEdge(
                        "inventory",
                        "unselected_signals",
                        "config_applies",
                        "available signals not selected for analysis",
                    )
                )
                edges.append(
                    PipelineEdge(
                        "unselected_signals",
                        "selection",
                        "config_applies",
                        "Signal Selection controls active analysis signals",
                    )
                )
                for node in sidecar_nodes:
                    if node.stage_type != "unselected_signal":
                        continue
                    edges.append(
                        PipelineEdge(
                            "unselected_signals",
                            node.id,
                            "config_applies",
                            _node_signal_name_for_edge(node),
                        )
                    )
            elif facts["unselected_count"]:
                edges.append(
                    PipelineEdge(
                        "inventory",
                        "add_signals",
                        "config_applies",
                        "unused signals hidden in In Use scope",
                    )
                )
                edges.append(
                    PipelineEdge(
                        "add_signals",
                        "selection",
                        "config_applies",
                        "open Signal Selection to add signals",
                    )
                )
            if facts["retained_qc_input_count"]:
                edges.append(PipelineEdge("qc_inputs", "qc", "qc_masks", "no-beat evidence feeds retained QC"))
            for node in sidecar_nodes:
                if node.stage_type == "workflow_preset":
                    target = _workflow_preset_target_node_id(node)
                    edges.append(
                        PipelineEdge(
                            "input",
                            node.id,
                            "guides",
                            "workflow template matched to current recording",
                        )
                    )
                    if target:
                        edges.append(
                            PipelineEdge(
                                node.id,
                                target,
                                "guides",
                                "start opens the existing owner for the first step",
                            )
                        )
                    continue
                if node.stage_type == "tier1_raw_channel" and node.id != "tier1_raw_overflow":
                    edges.append(
                        PipelineEdge(
                            "inventory",
                            node.id,
                            "data_flow",
                            _node_signal_name_for_edge(node),
                        )
                    )
                    edges.append(
                        PipelineEdge(
                            node.id,
                            "tier1",
                            "data_flow",
                            "raw channel enters Tier 1",
                        )
                    )
                elif node.stage_type == "tier1_preset":
                    edges.append(
                        PipelineEdge(
                            node.id,
                            "tier1",
                            "config_applies",
                            "preset applies through Tier 1 config",
                        )
                    )
        edges.extend(signal_edges)
        return nodes, edges

    def _build_signal_lane_nodes(
        self,
        facts: dict[str, Any],
    ) -> tuple[list[PipelineNode], list[PipelineEdge]]:
        nodes: list[PipelineNode] = []
        edges: list[PipelineEdge] = []
        signal_rows = list(facts["signal_rows"])
        shown_rows = signal_rows[:MAX_SIGNAL_LANES]
        for row_index, row in enumerate(shown_rows):
            signal_name = row["signal"]
            token = _signal_node_token(signal_name)
            lane = f"signal:{row_index:02d}"
            ids = {
                "selected": f"{lane}:selected:{token}",
                "profile": f"{lane}:profile:{token}",
                "detection": f"{lane}:detection:{token}",
                "qc": f"{lane}:qc:{token}",
                "review": f"{lane}:review:{token}",
            }
            nodes.extend(
                [
                    PipelineNode(
                        id=ids["selected"],
                        stage_type="signal_selection",
                        title=_short_signal_title(signal_name),
                        subtitle="Selected analysis signal",
                        status=row["signal_status"],
                        owner_action="signal_selection",
                        detail_lines=tuple(row["signal_details"])
                        + (
                            f"Profile: {row['profile_name']}",
                            f"Detection: {row['detection_subtitle']}",
                            f"QC: {row['qc_subtitle']}",
                            f"Review: {row['review_subtitle']}",
                        ),
                        metrics=tuple(row["detection_metrics"][:3]),
                        warnings=tuple(
                            dict.fromkeys(
                                tuple(row["signal_warnings"])
                                + tuple(row["profile_warnings"])
                                + tuple(row["detection_warnings"])
                            )
                        ),
                        lane=lane,
                        metadata={
                            "signal": signal_name,
                            "profile": row["profile_name"],
                            "assignment_origin": row["profile_origin"],
                            "sparkline": row["sparkline"],
                        },
                    ),
                    PipelineNode(
                        id=ids["profile"],
                        stage_type="signal_profile",
                        title="Profile",
                        subtitle=row["profile_subtitle"],
                        status=row["profile_status"],
                        owner_action="detection_profiles",
                        detail_lines=tuple(row["profile_details"]),
                        metrics=tuple(row["profile_metrics"]),
                        warnings=tuple(row["profile_warnings"]),
                        lane=lane,
                        metadata={
                            "signal": signal_name,
                            "profile": row["profile_name"],
                            "assignment_origin": row["profile_origin"],
                            "canvas_hidden": True,
                            "structural_parent": "profiles",
                        },
                    ),
                    PipelineNode(
                        id=ids["detection"],
                        stage_type="signal_detection",
                        title="Detection",
                        subtitle=row["detection_subtitle"],
                        status=row["detection_status"],
                        owner_action="run_detection",
                        detail_lines=tuple(row["detection_details"]),
                        metrics=tuple(row["detection_metrics"]),
                        warnings=tuple(row["detection_warnings"]),
                        lane=lane,
                        metadata={
                            "signal": signal_name,
                            "sparkline": row["sparkline"],
                            "canvas_hidden": True,
                            "structural_parent": "detection",
                        },
                    ),
                    PipelineNode(
                        id=ids["qc"],
                        stage_type="signal_qc",
                        title="QC",
                        subtitle=row["qc_subtitle"],
                        status=row["qc_status"],
                        owner_action="run_qc",
                        detail_lines=tuple(row["qc_details"]),
                        metrics=tuple(row["qc_metrics"]),
                        warnings=tuple(row["qc_warnings"]),
                        lane=lane,
                    ),
                    PipelineNode(
                        id=ids["review"],
                        stage_type="signal_review",
                        title="Review",
                        subtitle=row["review_subtitle"],
                        status=row["review_status"],
                        owner_action="review",
                        detail_lines=tuple(row["review_details"]),
                        lane=lane,
                    ),
                ]
            )
            edges.append(PipelineEdge("selection", ids["selected"], "data_flow", signal_name))
            edges.append(
                PipelineEdge(
                    ids["selected"],
                    "profiles",
                    "config_applies",
                    f"{_short_signal_title(signal_name)} profile assignment",
                )
            )
            edges.extend(_chain_edges(list(ids.values())))
            edges.append(
                PipelineEdge(
                    "segment_defs",
                    ids["review"],
                    "data_flow",
                    "segment scope constrains signal review",
                )
            )

        hidden = len(signal_rows) - len(shown_rows)
        if hidden > 0:
            nodes.append(
                PipelineNode(
                    id="signal_lanes_overflow",
                    stage_type="signal_lane_summary",
                    title="More Signals",
                    subtitle=f"{hidden} selected signal lane(s) hidden",
                    status=STATUS_WARNING,
                    owner_action="signal_selection",
                    detail_lines=(
                        "Pipeline Studio shows the first "
                        f"{MAX_SIGNAL_LANES} selected signal lanes.",
                        "Use Signal Selection to review the full selection.",
                    ),
                    warnings=(
                        "Large selections are summarized to keep the canvas responsive.",
                    ),
                    lane=f"signal:{MAX_SIGNAL_LANES:02d}",
                )
            )
            edges.append(PipelineEdge("selection", "signal_lanes_overflow", "data_flow"))
        return nodes, edges

    # ------------------------------------------------------------------
    # Node helpers
    # ------------------------------------------------------------------

    def _input_node(self, facts: dict[str, Any]) -> PipelineNode:
        return PipelineNode(
            id="input",
            stage_type="input",
            title="Input Recording",
            subtitle=facts["input_subtitle"],
            status=facts["input_status"],
            owner_action=facts["input_owner_action"],
            detail_lines=tuple(facts["input_details"]),
            warnings=tuple(facts["input_warnings"]),
            metadata={
                "secondary_owner_actions": _input_secondary_owner_actions(
                    session=facts["session"],
                    inventory=facts["inventory"],
                    study_loaded=facts["study_loaded"],
                    study_recording_count=facts["study_recording_count"],
                    primary_action=facts["input_owner_action"],
                ),
            },
        )

    def _import_mapping_node(self, facts: dict[str, Any]) -> PipelineNode:
        return PipelineNode(
            id="beginner:mapping",
            stage_type="import_mapping",
            title="Review Import Mapping",
            subtitle=facts["mapping_subtitle"],
            status=facts["mapping_status"],
            owner_action=facts["mapping_owner_action"],
            detail_lines=tuple(facts["mapping_details"]),
            warnings=tuple(facts["mapping_warnings"]),
        )

    def _export_preview_node(self, facts: dict[str, Any]) -> PipelineNode:
        return PipelineNode(
            id="beginner:preview",
            stage_type="export_preview",
            title="Validate Export Preview",
            subtitle=facts["preview_subtitle"],
            status=facts["preview_status"],
            owner_action="export_preview",
            detail_lines=tuple(facts["preview_details"]),
            warnings=tuple(facts["preview_warnings"]),
        )

    def _workflow_guide_node(self, facts: dict[str, Any]) -> PipelineNode:
        match = facts.get("recommended_workflow_preset")
        if match is None:
            status = STATUS_BLOCKED if facts["inventory_count"] == 0 else STATUS_WARNING
            return PipelineNode(
                id="beginner:workflow",
                stage_type="workflow_preset",
                title="Workflow Guide",
                subtitle="No matching template yet",
                status=status,
                owner_action="signal_selection",
                detail_lines=(
                    "Load a recording, then choose a workflow template.",
                    "Templates open the existing owner dialogs; they do not bypass validation.",
                ),
                warnings=("No workflow template matches the current recording inventory.",),
                metrics=(f"{facts['workflow_preset_count']} template(s) available",),
                lane="guide",
                metadata={
                    "workflow_preset": "",
                    "first_action": "signal_selection",
                    "direct_apply": False,
                    "applicable": False,
                },
            )
        preset = match.preset
        workflow_next_action = _workflow_next_action(match, facts)
        workflow_start_action = _workflow_template_start_owner_action(
            workflow_next_action,
        )
        return PipelineNode(
            id="beginner:workflow",
            stage_type="workflow_preset",
            title="Workflow Guide",
            subtitle=f"Best match: {preset.title}",
            status=STATUS_READY,
            owner_action=workflow_start_action,
            detail_lines=(
                f"Next existing step: {_workflow_action_label(workflow_next_action)}.",
            )
            + match.detail_lines(),
            metrics=(
                f"{facts['workflow_applicable_count']} applicable template(s)",
                "Start opens the existing owner dialog for the first step.",
            ),
            warnings=tuple(match.missing_requirements),
            lane="guide",
            metadata={
                "workflow_preset": preset.preset_id,
                "first_action": preset.first_action,
                "next_action": workflow_next_action,
                "start_action": workflow_start_action or "",
                "steps": preset.steps,
                "direct_apply": preset.direct_apply,
                "recommended_tier1_preset": preset.recommended_tier1_preset,
                "default_detection_profile": preset.default_detection_profile,
                "export_parameter_preset": preset.export_parameter_preset,
                "applicable": match.applicable,
                "matched_signals": match.matched_signals,
                "matched_tier1_categories": match.matched_tier1_categories,
                "missing_requirements": match.missing_requirements,
            },
        )

    def _qc_node(self, facts: dict[str, Any], *, node_id: str) -> PipelineNode:
        return PipelineNode(
            id=node_id,
            stage_type="qc",
            title="QC Pipeline",
            subtitle=facts["qc_subtitle"],
            status=facts["qc_status"],
            owner_action="run_qc",
            detail_lines=tuple(facts["qc_details"]),
            metrics=tuple(facts["qc_metrics"]),
            warnings=facts["qc_warnings"],
        )

    def _review_node(self, facts: dict[str, Any], *, node_id: str) -> PipelineNode:
        return PipelineNode(
            id=node_id,
            stage_type="review",
            title="Review",
            subtitle=facts["review_subtitle"],
            status=facts["review_status"],
            owner_action="review",
            detail_lines=tuple(facts["review_details"]),
            metrics=tuple(facts["review_metrics"]),
            warnings=tuple(facts["review_warnings"]),
        )

    def _export_node(self, facts: dict[str, Any], *, node_id: str) -> PipelineNode:
        return PipelineNode(
            id=node_id,
            stage_type="export",
            title="Export",
            subtitle=facts["export_subtitle"],
            status=facts["export_status"],
            owner_action="export",
            detail_lines=tuple(facts["export_details"]),
            metrics=tuple(facts["export_metrics"]),
            warnings=facts["export_warnings"],
            metadata={
                "bids_required_missing": facts["bids_required_missing"],
                "bids_recording_readiness": facts["bids_recording_readiness"],
                "study_export_preflight": facts["study_export_preflight"],
                "tier1_export_readiness": facts["tier1_export_readiness"],
            },
        )

    def _study_metadata_node(self, facts: dict[str, Any], *, node_id: str) -> PipelineNode:
        return PipelineNode(
            id=node_id,
            stage_type="study_metadata",
            title="Study Metadata",
            subtitle=facts["study_metadata_subtitle"],
            status=facts["study_metadata_status"],
            owner_action="study_settings",
            detail_lines=tuple(facts["study_metadata_details"]),
            metrics=tuple(facts["study_metadata_metrics"]),
            warnings=tuple(facts["study_metadata_warnings"]),
            metadata={
                "bids_required_missing": facts["bids_required_missing"],
                "bids_recording_readiness": facts["bids_recording_readiness"],
                "has_study_metadata": bool(facts["has_study_metadata"]),
            },
        )

    @staticmethod
    def _selection_subtitle(facts: dict[str, Any]) -> str:
        study_count = facts["study_selected_count"]
        current_count = facts["selected_count"]
        if study_count and study_count != current_count:
            return f"{study_count} study-wide; {current_count} available here"
        if current_count:
            return f"{facts['selected_count']} selected for analysis"
        return "No analysis signals selected"

    @staticmethod
    def _clean_subtitle(facts: dict[str, Any]) -> str:
        if facts["unassigned_count"]:
            return "Assign detection profiles first"
        if facts["detection_complete_count"]:
            return f"{facts['detection_complete_count']} signal(s) detected"
        if facts["selected_available_count"]:
            return "Ready to run detection"
        if facts["selected_count"]:
            return "Selected signal unavailable here"
        return "Select signals first"

    @staticmethod
    def _tier1_summary(facts: dict[str, Any]) -> str:
        if facts["raw_count"] == 0:
            return "Tier 1 not needed for current recording"
        if facts["tier1_has_provenance"]:
            return f"{facts['raw_count']} raw channel(s), provenance current"
        return f"{facts['raw_count']} raw channel(s), run/apply Tier 1 as needed"

    @staticmethod
    def _tier1_owner_action(facts: dict[str, Any]) -> str:
        if facts["raw_count"] and facts["tier1_has_provenance"]:
            return "rerun_tier1"
        return "tier1_settings"

    @staticmethod
    def _tier1_edit_subtitle(facts: dict[str, Any]) -> str:
        edit_count = facts["tier1_edit_count"]
        if edit_count:
            return f"{edit_count} manual peak edit(s)"
        return "No manual peak edits"

    @staticmethod
    def _detection_summary(facts: dict[str, Any]) -> str:
        if facts["selected_count"] == 0:
            return "No selected signals"
        available_count = facts["selected_available_count"]
        if available_count == 0:
            return "Selected signal unavailable here"
        if facts["unassigned_count"]:
            return "Detection blocked until profiles are assigned"
        if facts["detection_complete_count"] == available_count:
            if facts["selected_missing_count"]:
                return "Detection complete for available selected signals"
            return "Detection complete for selected signals"
        if facts["detection_complete_count"]:
            return (
                f"{facts['detection_complete_count']} of "
                f"{available_count} available selected signal(s) detected"
            )
        return "Detection not run"

    @staticmethod
    def _clean_owner_action(facts: dict[str, Any]) -> str:
        if facts["selected_count"] == 0:
            return "signal_selection"
        if facts["selected_available_count"] == 0:
            return "signal_selection"
        if facts["unassigned_count"]:
            return "detection_profiles"
        if facts["selected_derived_count"] and not facts["tier1_has_provenance"]:
            return "tier1_settings"
        return "run_detection"

    @staticmethod
    def _profile_summary(facts: dict[str, Any]) -> str:
        unassigned = facts["unassigned_count"]
        if unassigned:
            return f"{unassigned} available selected signal(s) unassigned"
        return f"{facts['profile_count']} profile(s), all selected assigned"

    @staticmethod
    def _segments_subtitle(facts: dict[str, Any]) -> str:
        if facts["segment_count"] == 0:
            return "No segments defined"
        if facts["segment_stale"]:
            return f"{facts['segment_count']} segment(s), results stale"
        return f"{facts['segment_count']} segment(s)"

    # ------------------------------------------------------------------
    # Fact collection
    # ------------------------------------------------------------------

    def _collect_facts(self) -> dict[str, Any]:
        state = self._state
        session = _safe_get(state, "native_session_signals")
        active_recording = str(_safe_get(state, "active_recording", "") or "")
        active_worker = self._active_worker
        context = _safe_mapping(_safe_get(state, "context", {}))
        study_loaded = self._study is not None
        study_recording_count = len(_study_recordings(self._study)) if study_loaded else 0
        mapping_facts = _import_mapping_facts(
            self._study,
            active_recording=active_recording,
            session=session,
        )

        session_signals = _mapping_keys(_safe_get(session, "signals", {}))
        raw_signals = _mapping_keys(_safe_get(session, "raw_signals", {}))
        raw_signal_map = _safe_mapping(_safe_get(session, "raw_signals", {}))
        raw_signal_categories_map = raw_signal_categories(raw_signal_map)
        present_tier1_categories = sorted(
            {
                category
                for category in raw_signal_categories_map.values()
                if category in {"ecg", "resp", "ppg", "accel", "gyro"}
            }
        )
        all_study_signals = _safe_list(_safe_get(state, "all_study_signals", []))
        inventory = session_signals or all_study_signals
        workflow_matches = evaluate_workflow_presets(
            inventory,
            present_tier1_categories,
        )
        recommended_workflow = first_applicable_workflow(workflow_matches)
        study_selected = _safe_list(_safe_get(state, "study_selected_signals", []))
        selected = _safe_list(_safe_get(state, "selected_signals", []))

        profiles = _safe_mapping(_safe_get(state, "detection_profiles", {}))
        signal_profile_map = _safe_mapping(_safe_get(state, "signal_profile_map", {}))
        current_signal_inventory = set(session_signals) if session is not None else None
        selected_missing = [
            str(name)
            for name in selected
            if current_signal_inventory is not None and str(name) not in current_signal_inventory
        ]
        selected_missing_set = set(selected_missing)
        selected_available = [
            str(name) for name in selected if str(name) not in selected_missing_set
        ]
        study_selected_missing = [
            str(name)
            for name in study_selected
            if current_signal_inventory is not None and str(name) not in current_signal_inventory
        ]

        origins = _assignment_origins(state, selected)
        unassigned = [
            name for name in selected_available if origins.get(name) == "unassigned"
        ]
        burden_stats = _safe_mapping(_safe_get(state, "burden_stats", {}))
        outlier_flags = _safe_mapping(_safe_get(state, "outlier_flags", {}))
        detected = _detected_selected_signals(
            session,
            selected_available,
            burden_stats,
            outlier_flags,
        )
        signals_map = _safe_mapping(_safe_get(session, "signals", {}))

        qc_results = _safe_mapping(_safe_get(state, "qc_results", {}))
        qc_covered_count = len(_qc_covered_signal_ids(qc_results))
        qc_missing_coverage = _qc_missing_selected_signal_ids(
            state,
            selected_available,
            qc_results,
        )
        segment_defs = _safe_list(_safe_get(state, "segment_defs", []))
        segment_results = _safe_list(_safe_get(state, "segment_results", []))
        signal_review = _safe_mapping(_safe_get(state, "signal_review", {}))
        recording_review_status = _active_recording_review_status(
            state,
            self._study,
            active_recording,
        )
        selected_review = {
            str(name): _normalise_review_status(signal_review.get(name, "pending"))
            for name in selected
        }
        approved = [
            name for name, status in selected_review.items() if status == "approved"
        ]
        pending = [
            name for name, status in selected_review.items() if status == "pending"
        ]
        rejected = [
            name for name, status in selected_review.items() if status == "rejected"
        ]
        unselected_review_count = len(
            [
                name
                for name in signal_review
                if str(name) not in {str(selected_name) for selected_name in selected}
            ]
        )

        stale_qc = active_recording in _safe_str_set(context.get("stale_qc_recordings", []))
        stale_segments = active_recording in _safe_str_set(
            context.get("stale_segment_recordings", [])
        )
        study_export_preflight = _study_export_preflight(
            state,
            self._study,
            active_recording=active_recording,
        )
        tier1_export_readiness = _study_tier1_export_readiness(state, self._study)
        bids_recording_readiness = _study_bids_recording_readiness(self._study)
        bids_required_missing = _bids_required_missing(self._study)
        study_metadata_status = _study_metadata_status(
            self._study,
            bids_required_missing,
            bids_recording_readiness=bids_recording_readiness,
        )

        tier1_snapshot = _tier1_snapshot(state, active_recording)
        tier1_has_provenance = bool(tier1_snapshot.get("has_settings_provenance"))
        tier1_warnings = []
        for key in ("fallbacks", "study_default_fallbacks"):
            for item in _safe_list(tier1_snapshot.get(key, [])):
                tier1_warnings.append(str(item))
        invalid_reason = tier1_snapshot.get("settings_provenance_invalid_reason")
        if invalid_reason:
            tier1_warnings.append(f"Tier 1 provenance is not current: {invalid_reason}")
        tier1_edit_summary = _safe_mapping(
            tier1_snapshot.get("manual_peak_edit_summary", {})
        )
        tier1_edit_count = _count_tier1_edits(tier1_edit_summary)
        tier1_result_summary = _tier1_result_summary(
            tier1_snapshot,
            context.get("tier1_result"),
        )
        tier1_warnings.extend(
            str(item)
            for item in _safe_list(tier1_result_summary.get("warnings", []))
            if str(item)
        )

        derived_signals = [
            name
            for name in inventory
            if _is_derived_signal(name, _safe_get(session, "signals", {}))
        ]
        device_flag_signals = [
            name
            for name in inventory
            if _is_device_flag_signal(name, signals_map.get(name))
        ]
        retained_qc_input_signals = [
            name
            for name in inventory
            if _is_retained_qc_input_signal(name, signals_map.get(name))
        ]
        selected_set = {str(name) for name in selected}
        device_flag_set = {str(name) for name in device_flag_signals}
        unselected_signals = [
            str(name)
            for name in inventory
            if str(name) not in selected_set and str(name) not in device_flag_set
        ]
        selected_derived_signals = [
            name
            for name in selected
            if _is_derived_signal(name, _safe_get(session, "signals", {}))
        ]

        input_status = STATUS_COMPLETE if session is not None or inventory else STATUS_BLOCKED
        inventory_status = STATUS_COMPLETE if inventory else STATUS_BLOCKED
        selection_status = (
            STATUS_WARNING
            if selected_missing or study_selected_missing
            else STATUS_COMPLETE
            if selected
            else STATUS_NOT_CONFIGURED
        )
        profile_status = (
            STATUS_BLOCKED
            if unassigned
            else STATUS_COMPLETE
            if selected
            else STATUS_NOT_CONFIGURED
        )
        detection_status = _detection_status(
            selected,
            detected,
            unassigned,
            missing=selected_missing,
        )
        tier1_status = _tier1_status(raw_signals, tier1_has_provenance)
        tier1_edit_status = (
            STATUS_NOT_AVAILABLE
            if not raw_signals
            else STATUS_WARNING
            if tier1_edit_count
            else STATUS_COMPLETE
        )
        derived_status = (
            STATUS_NOT_AVAILABLE
            if not raw_signals and not derived_signals
            else STATUS_COMPLETE
            if derived_signals
            else STATUS_READY
        )
        clean_status = _combine_clean_status(
            selected=selected,
            detection_status=detection_status,
            tier1_status=tier1_status,
            raw_count=len(raw_signals),
        )
        qc_status = _qc_status(
            qc_results,
            detection_status,
            stale_qc,
            qc_missing_coverage,
        )
        review_status = _review_status(
            signal_review,
            selected,
            recording_review_status=recording_review_status,
        )
        segment_def_status = STATUS_COMPLETE if segment_defs else STATUS_NOT_CONFIGURED
        segment_compute_status = _segment_compute_status(
            segment_defs=segment_defs,
            segment_results=segment_results,
            stale=stale_segments,
            qc_status=qc_status,
        )
        metrics_status = (
            STATUS_STALE
            if segment_results and stale_segments
            else
            STATUS_COMPLETE
            if segment_results and not stale_segments
            else STATUS_BLOCKED
            if not segment_defs
            else STATUS_READY
        )
        export_status, export_warnings = _export_status(
            segment_results=segment_results,
            stale_segments=stale_segments,
            approved_count=len(approved),
            study=self._study,
            study_export_preflight=study_export_preflight,
            tier1_export_readiness=tier1_export_readiness,
            bids_recording_readiness=bids_recording_readiness,
        )
        preview_current = guided_first_study_preview_is_current(state)
        preview_status, preview_subtitle, preview_warnings = _guided_preview_status(
            session=session,
            segment_results=segment_results,
            stale_segments=stale_segments,
            review_status=review_status,
            preview_current=preview_current,
        )
        guided_export_status = export_status
        guided_export_warnings = list(export_warnings)
        if preview_status != STATUS_COMPLETE and export_status != STATUS_RUNNING:
            guided_export_status = STATUS_BLOCKED
            guided_export_warnings.insert(
                0,
                "Review the validated export preview before writing files.",
            )
        elif export_status == STATUS_COMPLETE:
            # Export readiness is not evidence that the researcher wrote files.
            # Keep the final guided owner action visible after preview validation.
            guided_export_status = STATUS_READY
        worker_stage = _active_worker_stage(active_worker)
        worker_cancellation_pending = _worker_cancellation_pending(active_worker)
        if worker_stage == "input":
            input_status = inventory_status = STATUS_RUNNING
        elif worker_stage == "tier1":
            tier1_status = derived_status = STATUS_RUNNING
        elif worker_stage == "detection":
            detection_status = clean_status = STATUS_RUNNING
        elif worker_stage == "qc":
            qc_status = STATUS_RUNNING
        elif worker_stage == "segments":
            segment_compute_status = metrics_status = STATUS_RUNNING
        elif worker_stage == "export":
            export_status = guided_export_status = STATUS_RUNNING
        signal_rows = _build_signal_rows(
            selected=selected,
            signals_map=signals_map,
            signal_profile_map=signal_profile_map,
            profiles=profiles,
            origins=origins,
            missing_signals=selected_missing,
            detected=detected,
            burden_stats=burden_stats,
            qc_results=qc_results,
            stale_qc=stale_qc,
            qc_missing_coverage=qc_missing_coverage,
            signal_review=signal_review,
            global_detection_status=detection_status,
            global_qc_status=qc_status,
        )

        detection_warnings = []
        if unassigned:
            detection_warnings.append(
                f"{len(unassigned)} selected signal(s) need a detection profile."
            )
        if selected_missing:
            detection_warnings.append(
                f"{len(selected_missing)} selected signal(s) are not present in this recording."
            )
        if stale_qc:
            detection_warnings.append("Downstream QC is stale after an upstream change.")
        segment_def_warnings = list(_segment_overlap_warnings(segment_defs))
        segment_compute_warnings = []
        if stale_segments:
            segment_compute_warnings.append(
                "Segment results are stale; recompute with F7."
            )
        segment_compute_warnings.extend(segment_def_warnings)
        segment_compute_warnings.extend(
            _segment_prerequisite_warnings(
                qc_status=qc_status,
                review_status=review_status,
                recording_review_status=recording_review_status,
            )
        )
        qc_warnings = []
        if stale_qc:
            qc_warnings.append("QC results are stale; rerun QC with F6.")
        if qc_missing_coverage:
            preview = ", ".join(qc_missing_coverage[:5])
            suffix = (
                ""
                if len(qc_missing_coverage) <= 5
                else f", +{len(qc_missing_coverage) - 5} more"
            )
            qc_warnings.append(
                "QC results do not cover the selected signal(s); rerun QC with "
                f"F6. Missing: {preview}{suffix}."
            )
        input_warnings = _input_warnings(
            session=session,
            study_loaded=study_loaded,
            study_recording_count=study_recording_count,
        )
        if worker_cancellation_pending and worker_stage:
            cancellation_warning = (
                "Cancellation requested; waiting for the current worker to reach "
                "a safe checkpoint."
            )
            if worker_stage == "input":
                input_warnings.append(cancellation_warning)
            elif worker_stage == "tier1":
                tier1_warnings.append(cancellation_warning)
            elif worker_stage == "detection":
                detection_warnings.append(cancellation_warning)
            elif worker_stage == "qc":
                qc_warnings.append(cancellation_warning)
            elif worker_stage == "segments":
                segment_compute_warnings.append(cancellation_warning)
            elif worker_stage == "export":
                export_warnings.append(cancellation_warning)
                guided_export_warnings.append(cancellation_warning)

        return {
            "session": session,
            "active_recording": active_recording,
            "worker_stage": worker_stage or "",
            "worker_cancellation_pending": worker_cancellation_pending,
            "input_status": input_status,
            "input_subtitle": active_recording or "No active recording",
            "input_details": _input_details(
                session,
                active_recording,
                study_loaded=study_loaded,
                study_recording_count=study_recording_count,
            ),
            "input_warnings": tuple(input_warnings),
            "input_owner_action": _input_owner_action(
                session=session,
                inventory=inventory,
                study_loaded=study_loaded,
                study_recording_count=study_recording_count,
            ),
            "mapping_status": mapping_facts["status"],
            "mapping_subtitle": mapping_facts["subtitle"],
            "mapping_owner_action": mapping_facts["owner_action"],
            "mapping_details": mapping_facts["details"],
            "mapping_warnings": mapping_facts["warnings"],
            "study_loaded": study_loaded,
            "study_recording_count": study_recording_count,
            "inventory": inventory,
            "inventory_count": len(inventory),
            "inventory_status": inventory_status,
            "session_signal_count": len(session_signals),
            "study_signal_count": len(all_study_signals),
            "raw_count": len(raw_signals),
            "raw_shown_count": min(len(raw_signals), MAX_SIGNAL_LANES),
            "raw_hidden_count": max(0, len(raw_signals) - MAX_SIGNAL_LANES),
            "raw_signal_categories": raw_signal_categories_map,
            "present_tier1_categories": tuple(present_tier1_categories),
            "tier1_presets": tuple(iter_tier1_presets(present_tier1_categories)),
            "workflow_presets": tuple(workflow_matches),
            "workflow_preset_count": len(workflow_matches),
            "workflow_applicable_count": sum(1 for item in workflow_matches if item.applicable),
            "recommended_workflow_preset": recommended_workflow,
            "selected": selected,
            "selected_count": len(selected),
            "selected_available": tuple(selected_available),
            "selected_available_count": len(selected_available),
            "selected_shown_count": min(len(signal_rows), MAX_SIGNAL_LANES),
            "selected_hidden_count": max(0, len(signal_rows) - MAX_SIGNAL_LANES),
            "selected_missing_count": len(selected_missing),
            "study_selected_missing_count": len(study_selected_missing),
            "study_selected_missing": tuple(study_selected_missing),
            "selected_derived_count": len(selected_derived_signals),
            "study_selected_count": len(study_selected),
            "unselected_count": len(unselected_signals),
            "unselected_shown_count": min(len(unselected_signals), MAX_SIGNAL_LANES),
            "unselected_hidden_count": max(0, len(unselected_signals) - MAX_SIGNAL_LANES),
            "unselected_signals": tuple(unselected_signals),
            "unselected_details": _unselected_signal_details(unselected_signals),
            "signal_rows": tuple(signal_rows),
            "selection_status": selection_status,
            "selection_warnings": _selection_warnings(
                selected,
                selected_missing,
                study_selected=study_selected,
                study_selected_missing=study_selected_missing,
            ),
            "profile_count": len(profiles),
            "profile_status": profile_status,
            "profile_details": _profile_details(selected, signal_profile_map),
            "profile_warnings": tuple(detection_warnings),
            "unassigned_count": len(unassigned),
            "unassigned_signals": tuple(unassigned),
            "detection_complete_count": len(detected),
            "detected_signals": tuple(sorted(detected)),
            "detection_status": detection_status,
            "detection_details": _detection_details(selected, detected, burden_stats),
            "detection_metrics": _detection_metrics(
                selected_available,
                detected,
                burden_stats,
                selected_total=len(selected),
                selected_missing=len(selected_missing),
            ),
            "detection_warnings": tuple(detection_warnings),
            "clean_status": clean_status,
            "qc_status": qc_status,
            "qc_has_results": bool(qc_results),
            "qc_covered_count": qc_covered_count,
            "qc_missing_coverage": tuple(qc_missing_coverage),
            "qc_subtitle": _qc_subtitle(
                qc_results,
                qc_status,
                qc_missing_coverage,
            ),
            "qc_details": _qc_details(
                qc_results,
                stale_qc,
                qc_missing_coverage,
            ),
            "qc_metrics": _qc_metrics(qc_results),
            "qc_warnings": tuple(qc_warnings),
            "recording_review_status": recording_review_status,
            "review_status": review_status,
            "review_subtitle": _review_subtitle(
                signal_review,
                selected,
                recording_review_status=recording_review_status,
            ),
            "review_details": _review_details(
                approved=approved,
                pending=pending,
                rejected=rejected,
                recording_review_status=recording_review_status,
                unselected_review_count=unselected_review_count,
            ),
            "review_metrics": _review_metrics(
                selected=selected,
                approved=approved,
                pending=pending,
                rejected=rejected,
                recording_review_status=recording_review_status,
            ),
            "review_warnings": _review_warnings(
                recording_review_status,
                review_status=review_status,
            ),
            "unselected_review_count": unselected_review_count,
            "segment_count": len(segment_defs),
            "segment_result_count": len(segment_results),
            "segment_stale": stale_segments,
            "segment_def_status": segment_def_status,
            "segment_compute_status": segment_compute_status,
            "segment_def_details": _segment_def_details(segment_defs),
            "segment_metrics": _segment_metrics(segment_defs, segment_results),
            "segment_def_warnings": tuple(segment_def_warnings),
            "segment_compute_warnings": tuple(segment_compute_warnings),
            "preview_status": preview_status,
            "preview_subtitle": preview_subtitle,
            "preview_details": (
                "Uses the existing Export dialog and its read-only Show Preview path.",
                "Preview refreshes safe stale or missing results through existing validation.",
            ),
            "preview_warnings": tuple(preview_warnings),
            "guided_export_status": guided_export_status,
            "guided_export_warnings": tuple(guided_export_warnings),
            "segment_compute_details": _segment_compute_details(
                segment_results,
                stale_segments,
                qc_status,
                review_status=review_status,
                recording_review_status=recording_review_status,
            ),
            "segment_warnings": tuple(segment_compute_warnings),
            "metrics_status": metrics_status,
            "metrics_subtitle": _metrics_subtitle(state),
            "metrics_details": _metrics_details(
                state,
                segment_results,
                stale_segments=stale_segments,
                segment_compute_status=segment_compute_status,
            ),
            "has_study_metadata": _safe_get(self._study, "bids_metadata", None) is not None,
            "study_metadata_status": study_metadata_status,
            "study_metadata_subtitle": _study_metadata_subtitle(
                self._study,
                bids_required_missing,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "study_metadata_details": _study_metadata_details(
                self._study,
                bids_required_missing,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "study_metadata_metrics": _study_metadata_metrics(
                self._study,
                bids_required_missing,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "study_metadata_warnings": _study_metadata_warnings(
                self._study,
                bids_required_missing,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "export_status": export_status,
            "export_subtitle": _export_subtitle(export_status),
            "export_details": _export_details(
                stale_segments,
                len(approved),
                self._study,
                study_export_preflight=study_export_preflight,
                tier1_export_readiness=tier1_export_readiness,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "export_metrics": _export_metrics(
                segment_results=segment_results,
                stale_segments=stale_segments,
                approved_count=len(approved),
                study=self._study,
                study_export_preflight=study_export_preflight,
                tier1_export_readiness=tier1_export_readiness,
                bids_recording_readiness=bids_recording_readiness,
            ),
            "export_warnings": tuple(export_warnings),
            "bids_required_missing": bids_required_missing,
            "bids_recording_readiness": bids_recording_readiness,
            "study_export_preflight": study_export_preflight,
            "tier1_export_readiness": tier1_export_readiness,
            "tier1_status": tier1_status,
            "tier1_has_provenance": tier1_has_provenance,
            "tier1_details": _tier1_details(raw_signals, tier1_snapshot),
            "tier1_metrics": _tier1_metrics(tier1_result_summary),
            "tier1_warnings": tuple(tier1_warnings),
            "tier1_edit_count": tier1_edit_count,
            "tier1_edit_status": tier1_edit_status,
            "tier1_edit_details": _tier1_edit_details(tier1_edit_summary),
            "derived_count": len(derived_signals),
            "derived_status": derived_status,
            "derived_details": tuple(derived_signals[:8])
            or ("No derived Tier 1 signals in the current inventory.",),
            "device_flag_count": len(device_flag_signals),
            "retained_qc_input_count": len(retained_qc_input_signals),
            "retained_qc_input_details": _retained_qc_input_details(
                retained_qc_input_signals,
                device_flag_signals,
            ),
        }


def _chain_edges(node_ids: Sequence[str]) -> list[PipelineEdge]:
    return [
        PipelineEdge(source_id=a, target_id=b)
        for a, b in zip(node_ids, node_ids[1:])
    ]


def _node_signal_name_for_edge(node: PipelineNode) -> str:
    signal = str(node.metadata.get("signal", "") if node.metadata else "").strip()
    return signal or node.title


def _workflow_next_action(match: Any, facts: Mapping[str, Any]) -> str:
    """Return the next existing owner action for a workflow template."""

    preset = match.preset
    if not bool(getattr(match, "applicable", False)):
        return preset.first_action

    if str(facts.get("mapping_status", "")) != STATUS_COMPLETE:
        return "import_mapping"

    matched_signals = tuple(str(item) for item in getattr(match, "matched_signals", ()) if str(item))
    matched_tier1_categories = tuple(
        str(item)
        for item in getattr(match, "matched_tier1_categories", ())
        if str(item)
    )
    selected = set(str(item) for item in _safe_list(facts.get("selected", ())))
    unassigned = set(str(item) for item in _safe_list(facts.get("unassigned_signals", ())))
    detected = set(str(item) for item in _safe_list(facts.get("detected_signals", ())))

    if preset.recommended_tier1_preset and matched_tier1_categories:
        if not bool(facts.get("tier1_has_provenance")):
            return "tier1_settings"

    if matched_signals:
        if any(signal not in selected for signal in matched_signals):
            return "signal_selection"
        selected_matches = [signal for signal in matched_signals if signal in selected]
        if any(signal in unassigned for signal in selected_matches):
            return "detection_profiles"
        if selected_matches and any(signal not in detected for signal in selected_matches):
            return "run_detection"
    elif not selected:
        return preset.first_action

    qc_status = str(facts.get("qc_status", ""))
    if qc_status in {STATUS_READY, STATUS_STALE}:
        return "run_qc"

    review_status = str(facts.get("review_status", ""))
    if review_status in {STATUS_READY, STATUS_WARNING, STATUS_STALE}:
        return "review"

    if int(facts.get("segment_count") or 0) == 0:
        return "segments"

    segment_compute_status = str(facts.get("segment_compute_status", ""))
    if segment_compute_status in {STATUS_READY, STATUS_STALE}:
        return "compute_segments"

    study_metadata_status = str(facts.get("study_metadata_status", ""))
    if study_metadata_status == STATUS_WARNING:
        return "study_settings"

    if str(facts.get("preview_status", "")) != STATUS_COMPLETE:
        return "export_preview"

    return "export"


def _workflow_template_start_owner_action(next_action: str) -> str | None:
    """Return a workflow-template owner action only when it cannot run analysis."""

    action = str(next_action or "").strip()
    safe_navigation_actions = {
        "import_mapping",
        "signal_selection",
        "detection_profiles",
        "tier1_settings",
        "tier1_panel",
        "segments",
        "review",
        "export_parameters",
        "study_settings",
        "export_preview",
        "recordings",
    }
    return action if action in safe_navigation_actions else None


def _workflow_action_label(action: str) -> str:
    return {
        "import_mapping": "review the import mapping",
        "signal_selection": "select signals",
        "tier1_settings": "configure Tier 1",
        "rerun_tier1": "rerun Tier 1",
        "detection_profiles": "assign detection profiles",
        "run_detection": "run detection",
        "run_qc": "run QC",
        "review": "review signals",
        "segments": "define segments",
        "compute_segments": "refresh results",
        "study_settings": "complete study metadata",
        "export_preview": "validate the export preview",
        "export": "open export",
    }.get(action, action.replace("_", " "))


def _workflow_preset_target_node_id(node: PipelineNode) -> str:
    metadata = node.metadata or {}
    action = str(metadata.get("next_action", "") or metadata.get("first_action", ""))
    return {
        "import_mapping": "input",
        "signal_selection": "selection",
        "tier1_settings": "tier1",
        "rerun_tier1": "tier1",
        "detection_profiles": "profiles",
        "run_detection": "detection",
        "run_qc": "qc",
        "review": "review",
        "segments": "segment_defs",
        "compute_segments": "segment_compute",
        "export_parameters": "metrics",
        "study_settings": "study_metadata",
        "export_preview": "export",
        "export": "export",
    }.get(action, "")


def _beginner_workflow_preset_target_node_id(node: PipelineNode) -> str:
    metadata = node.metadata or {}
    action = str(metadata.get("next_action", "") or metadata.get("first_action", ""))
    return {
        "import_mapping": "beginner:mapping",
        "signal_selection": "beginner:selection",
        "tier1_settings": "beginner:clean",
        "rerun_tier1": "beginner:clean",
        "detection_profiles": "beginner:clean",
        "run_detection": "beginner:clean",
        "run_qc": "beginner:qc",
        "review": "beginner:review",
        "segments": "beginner:segments",
        "compute_segments": "beginner:results",
        "export_parameters": "beginner:preview",
        "study_settings": "beginner:metadata",
        "export_preview": "beginner:preview",
        "export": "beginner:export",
    }.get(action, "")


def _graph_metadata(facts: Mapping[str, Any]) -> dict[str, Any]:
    """Return bounded summary metadata for copy/status diagnostics."""

    keys = (
        "active_recording",
        "worker_stage",
        "worker_cancellation_pending",
        "include_available",
        "inventory_count",
        "session_signal_count",
        "study_signal_count",
        "raw_count",
        "raw_shown_count",
        "raw_hidden_count",
        "selected_count",
        "selected_shown_count",
        "selected_hidden_count",
        "study_selected_count",
        "selected_missing_count",
        "study_selected_missing_count",
        "unselected_count",
        "unselected_shown_count",
        "unselected_hidden_count",
        "device_flag_count",
        "retained_qc_input_count",
        "derived_count",
        "selected_derived_count",
        "recording_review_status",
        "unselected_review_count",
        "profile_count",
        "unassigned_count",
        "detection_complete_count",
        "qc_has_results",
        "qc_covered_count",
        "qc_missing_coverage",
        "segment_count",
        "segment_result_count",
        "segment_stale",
        "workflow_preset_count",
        "workflow_applicable_count",
    )
    metadata = {key: facts.get(key) for key in keys}
    include_available = bool(facts.get("include_available", False))
    metadata["visibility_scope"] = "all_available" if include_available else "in_use"
    if not include_available:
        metadata["unselected_shown_count"] = 0
        metadata["unselected_hidden_count"] = int(facts.get("unselected_count") or 0)
    metadata["workflow_preset_visible_count"] = (
        int(facts.get("workflow_preset_count") or 0) if include_available else 0
    )
    metadata["tier1_preset_visible_count"] = (
        len(facts.get("tier1_presets", ())) if include_available else 0
    )
    metadata["available_hidden_count"] = (
        0
        if include_available
        else int(facts.get("unselected_count") or 0)
        + int(facts.get("workflow_preset_count") or 0)
        + len(facts.get("tier1_presets", ()))
    )
    metadata["tier1_categories"] = tuple(facts.get("present_tier1_categories", ()))
    metadata["tier1_preset_count"] = len(facts.get("tier1_presets", ()))
    preflight = _safe_mapping(facts.get("study_export_preflight", {}))
    if preflight:
        metadata["study_export_preflight"] = {
            key: preflight.get(key)
            for key in (
                "total",
                "approved",
                "analyzed",
                "qc_run",
                "segments_stale_count",
                "qc_stale_count",
                "import_warning_count",
                "issue_count",
                "stale_qc_recordings",
            )
        }
    tier1_export_readiness = _safe_mapping(facts.get("tier1_export_readiness", {}))
    if tier1_export_readiness:
        metadata["tier1_export_readiness"] = {
            key: tier1_export_readiness.get(key)
            for key in (
                "status",
                "detail",
                "blocked",
                "tier1_import_recordings_total",
                "tier1_recordings_total",
                "tier1_recordings_with_provenance",
                "tier1_recordings_missing_provenance_count",
            )
        }
        metadata["tier1_export_blocking_error_count"] = len(
            _safe_list(tier1_export_readiness.get("blocking_errors", ()))
        )
    bids_missing = tuple(facts.get("bids_required_missing", ()) or ())
    metadata["bids_required_missing_count"] = len(bids_missing)
    metadata["bids_required_missing"] = bids_missing
    bids_readiness = _safe_mapping(facts.get("bids_recording_readiness", {}))
    if bids_readiness:
        metadata["bids_recording_readiness"] = {
            key: bids_readiness.get(key)
            for key in (
                "available",
                "total_recordings",
                "sampling_frequency_complete",
                "sampling_frequency_present_count",
                "sampling_frequency_issue_count",
                "task_label_fallback_count",
                "filename_warning_count",
                "blocking_issue_count",
            )
        }
        metadata["bids_sampling_frequency_issue_count"] = int(
            bids_readiness.get("sampling_frequency_issue_count") or 0
        )
        metadata["bids_task_label_fallback_count"] = int(
            bids_readiness.get("task_label_fallback_count") or 0
        )
    else:
        metadata["bids_sampling_frequency_issue_count"] = 0
        metadata["bids_task_label_fallback_count"] = 0
    recommended = facts.get("recommended_workflow_preset")
    metadata["recommended_workflow_preset"] = (
        recommended.preset.preset_id if recommended is not None else ""
    )
    metadata["workflow_template_catalog"] = _workflow_template_catalog(
        facts.get("workflow_presets", ())
    )
    metadata["statuses"] = {
        "input": facts.get("input_status"),
        "import_mapping": facts.get("mapping_status"),
        "inventory": facts.get("inventory_status"),
        "selection": facts.get("selection_status"),
        "tier1": facts.get("tier1_status"),
        "detection_profiles": facts.get("profile_status"),
        "detection": facts.get("detection_status"),
        "qc": facts.get("qc_status"),
        "review": facts.get("review_status"),
        "segments": facts.get("segment_def_status"),
        "segment_compute": facts.get("segment_compute_status"),
        "metrics": facts.get("metrics_status"),
        "study_metadata": facts.get("study_metadata_status"),
        "export_preview": facts.get("preview_status"),
        "export": facts.get("guided_export_status", facts.get("export_status")),
    }
    return metadata


def _workflow_template_catalog(matches: Sequence[Any]) -> tuple[dict[str, Any], ...]:
    catalog: list[dict[str, Any]] = []
    for match in matches:
        preset = getattr(match, "preset", None)
        if preset is None:
            continue
        matched_signals = tuple(
            str(item)
            for item in _safe_list(getattr(match, "matched_signals", ()))
            if str(item)
        )
        shown_matched_signals = matched_signals[:MAX_WORKFLOW_CATALOG_MATCHES]
        catalog.append(
            {
                "preset": str(getattr(preset, "preset_id", "") or ""),
                "title": str(getattr(preset, "title", "") or ""),
                "summary": str(getattr(preset, "summary", "") or ""),
                "applicable": bool(getattr(match, "applicable", False)),
                "direct_apply": bool(getattr(preset, "direct_apply", False)),
                "first_action": str(getattr(preset, "first_action", "") or ""),
                "matched_signals": shown_matched_signals,
                "matched_signal_count": len(matched_signals),
                "matched_signals_hidden_count": max(
                    0,
                    len(matched_signals) - len(shown_matched_signals),
                ),
                "matched_signals_limit": MAX_WORKFLOW_CATALOG_MATCHES,
                "matched_tier1_categories": tuple(
                    str(item)
                    for item in _safe_list(getattr(match, "matched_tier1_categories", ()))
                    if str(item)
                ),
                "missing_requirements": tuple(
                    str(item)
                    for item in _safe_list(getattr(match, "missing_requirements", ()))
                    if str(item)
                ),
                "recommended_tier1_preset": str(
                    getattr(preset, "recommended_tier1_preset", "") or ""
                ),
                "default_detection_profile": str(
                    getattr(preset, "default_detection_profile", "") or ""
                ),
                "export_parameter_preset": str(
                    getattr(preset, "export_parameter_preset", "") or ""
                ),
            }
        )
    return tuple(catalog)


def _invalidation_label(base: str, target_status: str) -> str:
    if target_status == STATUS_STALE:
        return base + " (target stale)"
    return base


def _invalidation_compatibility(target_status: str) -> str:
    if target_status == STATUS_STALE:
        return "compatible_stale"
    return "invalidation"


def _build_signal_rows(
    *,
    selected: Sequence[str],
    signals_map: Mapping[str, Any],
    signal_profile_map: Mapping[str, Any],
    profiles: Mapping[str, Any],
    origins: Mapping[str, str],
    missing_signals: Sequence[str],
    detected: set[str],
    burden_stats: Mapping[str, Any],
    qc_results: Mapping[str, Any],
    stale_qc: bool,
    qc_missing_coverage: Sequence[str],
    signal_review: Mapping[str, Any],
    global_detection_status: str,
    global_qc_status: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    missing_set = {str(name) for name in missing_signals}
    missing_qc_coverage_set = {str(name) for name in qc_missing_coverage}
    for signal_name in selected:
        signal_missing = str(signal_name) in missing_set
        series = signals_map.get(signal_name)
        profile_name = str(signal_profile_map.get(signal_name, "unassigned"))
        origin = origins.get(signal_name, "unassigned")
        profile = profiles.get(profile_name)
        settings = _safe_mapping(_safe_get(profile, "settings", {}))
        stats = _safe_mapping(burden_stats.get(signal_name, {}))
        review = str(signal_review.get(signal_name, "pending"))

        profile_warnings: list[str] = []
        if origin == "unassigned":
            profile_status = STATUS_BLOCKED
            profile_subtitle = "Unassigned"
            profile_warnings.append("Assign a detection profile before running detection.")
        elif profile is None:
            profile_status = STATUS_BLOCKED
            profile_subtitle = f"{profile_name} missing"
            profile_warnings.append(f"Profile '{profile_name}' is not available.")
        else:
            profile_status = STATUS_COMPLETE
            profile_subtitle = profile_name

        signal_detected = signal_name in detected
        signal_missing_qc_coverage = str(signal_name) in missing_qc_coverage_set
        if signal_missing:
            signal_detection_status = STATUS_BLOCKED
        elif profile_status == STATUS_BLOCKED:
            signal_detection_status = STATUS_BLOCKED
        elif signal_detected:
            signal_detection_status = STATUS_COMPLETE
        elif global_detection_status == STATUS_RUNNING:
            signal_detection_status = STATUS_RUNNING
        else:
            signal_detection_status = STATUS_READY

        qc_warnings: list[str] = []
        if stale_qc and qc_results:
            signal_qc_status = STATUS_STALE
            qc_warnings.append("QC result is stale for this recording.")
        elif signal_missing_qc_coverage:
            signal_qc_status = STATUS_STALE
            qc_warnings.append(
                "QC results do not include this selected signal; rerun QC."
            )
        elif qc_results:
            signal_qc_status = STATUS_COMPLETE
        elif signal_detection_status == STATUS_COMPLETE:
            signal_qc_status = STATUS_READY
        elif global_qc_status == STATUS_RUNNING:
            signal_qc_status = STATUS_RUNNING
        else:
            signal_qc_status = STATUS_BLOCKED

        if review in {"approved", "rejected"}:
            review_status = STATUS_COMPLETE
        elif review == "pending":
            review_status = STATUS_READY
        else:
            review_status = STATUS_WARNING

        rows.append(
            {
                "signal": signal_name,
                "sparkline": _sparkline_preview(series),
                "signal_status": STATUS_WARNING if signal_missing else STATUS_COMPLETE,
                "signal_details": _signal_lane_details(signal_name, series, missing=signal_missing),
                "signal_warnings": (
                    ("This selected signal is not present in the current recording.",)
                    if signal_missing
                    else ()
                ),
                "profile_subtitle": profile_subtitle,
                "profile_status": profile_status,
                "profile_name": profile_name,
                "profile_origin": origin,
                "profile_details": _signal_profile_details(profile_name, settings, origin),
                "profile_metrics": _signal_profile_metrics(settings, profile_name, origin),
                "profile_warnings": tuple(profile_warnings),
                "detection_subtitle": (
                    "Unavailable in this recording"
                    if signal_missing
                    else "Detection complete"
                    if signal_detected
                    else "Detection not run"
                ),
                "detection_status": signal_detection_status,
                "detection_details": _signal_detection_details(
                    stats,
                    signal_detected,
                    missing=signal_missing,
                ),
                "detection_metrics": _signal_detection_metrics(
                    stats,
                    signal_detected,
                    missing=signal_missing,
                ),
                "detection_warnings": (
                    ("Signal is unavailable in this recording.",) if signal_missing else ()
                ),
                "qc_subtitle": _signal_qc_subtitle(signal_qc_status),
                "qc_status": signal_qc_status,
                "qc_details": _signal_qc_details(qc_results, stale_qc),
                "qc_metrics": _signal_qc_metrics(qc_results, signal_name),
                "qc_warnings": tuple(qc_warnings),
                "review_subtitle": review.title(),
                "review_status": review_status,
                "review_details": (
                    f"Signal review status: {review}",
                    "Approve or reject this signal in the review panel.",
                ),
            }
        )
    return rows


def _signal_node_token(signal_name: str) -> str:
    token = re.sub(r"[^a-zA-Z0-9]+", "_", str(signal_name).strip().lower()).strip("_")
    return token or "signal"


def _short_signal_title(signal_name: str) -> str:
    text = str(signal_name)
    if ":" in text:
        text = text.split(":", 1)[1]
    return text


def _signal_lane_details(
    signal_name: str,
    series: Any,
    *,
    missing: bool = False,
) -> tuple[str, ...]:
    source = str(_safe_get(series, "source", "") or "")
    details = [f"Signal ID: {signal_name}"]
    if missing:
        details.append("Availability: not present in current recording")
    if source:
        details.append(f"Source: {source}")
    unit = _safe_mapping(_safe_get(series, "metadata", {})).get("unit")
    if unit:
        details.append(f"Unit: {unit}")
    return tuple(details)


def _sparkline_preview(series: Any, *, max_points: int = 48) -> tuple[float, ...]:
    """Return a bounded normalized preview for canvas drawing."""

    if series is None or max_points < 2:
        return ()
    for attr in ("y_cleaned", "y_original", "y", "values"):
        values = _safe_get(series, attr, None)
        preview = _normalised_sparkline_values(values, max_points=max_points)
        if preview:
            return preview
    return ()


def _normalised_sparkline_values(
    values: Any,
    *,
    max_points: int,
) -> tuple[float, ...]:
    if values is None:
        return ()
    try:
        count = len(values)
    except TypeError:
        return ()
    if count < 2:
        return ()
    step = max(1, math.ceil(count / max_points))
    sampled: list[float] = []
    for index in range(0, count, step):
        if len(sampled) >= max_points:
            break
        try:
            value = float(values[index])
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        if math.isfinite(value):
            sampled.append(value)
    if len(sampled) < 2:
        return ()
    low = min(sampled)
    high = max(sampled)
    if not math.isfinite(low) or not math.isfinite(high):
        return ()
    if abs(high - low) < 1e-12:
        return tuple(0.5 for _ in sampled)
    scale = high - low
    return tuple(round((value - low) / scale, 4) for value in sampled)


def _signal_profile_details(
    profile_name: str,
    settings: Mapping[str, Any],
    origin: str,
) -> tuple[str, ...]:
    if not settings:
        return (f"Profile: {profile_name}", f"Assignment: {origin}")
    method = settings.get("method", "unknown")
    window = settings.get("window", "?")
    unit = settings.get("window_unit", "samples")
    threshold = settings.get("threshold", "?")
    interpolation = settings.get("interpolation", "none")
    return (
        f"Profile: {profile_name}",
        f"Assignment: {origin}",
        f"{method}, window {window} {unit}, threshold {threshold}",
        f"Interpolation: {interpolation}",
    )


def _signal_profile_metrics(
    settings: Mapping[str, Any],
    profile_name: str,
    origin: str,
) -> tuple[str, ...]:
    if not settings:
        return (f"Profile: {profile_name}", f"Assignment: {origin}")
    method = settings.get("method", "unknown")
    window = settings.get("window", "?")
    unit = settings.get("window_unit", "samples")
    threshold = settings.get("threshold", "?")
    interpolation = settings.get("interpolation", "none")
    return (
        f"Method: {method}",
        f"Window: {window} {unit}",
        f"Threshold: {threshold}",
        f"Interpolation: {interpolation}",
    )


def _signal_detection_details(
    stats: Mapping[str, Any],
    detected: bool,
    *,
    missing: bool = False,
) -> tuple[str, ...]:
    if missing:
        return (
            "Signal unavailable in this recording; select a recording that contains it "
            "or adjust Signal Selection.",
        )
    if not detected:
        return ("Run Detection (F5) for this signal.",)
    lines = ["Detection results present."]
    for key, label in (
        ("n_removed", "Detection removed"),
        ("pct_removed", "Detection removed (%)"),
        ("n_interpolated", "Interpolated"),
        ("pct_interpolated", "Interpolated (%)"),
        ("max_gap_sec", "Max gap (s)"),
    ):
        if key in stats:
            lines.append(f"{label}: {stats[key]}")
    return tuple(lines)


def _signal_detection_metrics(
    stats: Mapping[str, Any],
    detected: bool,
    *,
    missing: bool = False,
) -> tuple[str, ...]:
    if missing or not detected:
        return ()
    lines: list[str] = []
    n_removed = _finite_int(stats.get("n_removed"))
    pct_removed = _finite_float(stats.get("pct_removed"))
    if n_removed is not None and pct_removed is not None:
        lines.append(f"Removed: {n_removed} ({_format_percent(pct_removed)})")
    elif pct_removed is not None:
        lines.append(f"Removed: {_format_percent(pct_removed)}")
    elif n_removed is not None:
        lines.append(f"Removed: {n_removed}")

    n_interpolated = _finite_int(stats.get("n_interpolated"))
    pct_interpolated = _finite_float(stats.get("pct_interpolated"))
    if n_interpolated is not None and pct_interpolated is not None:
        lines.append(f"Interpolated: {n_interpolated} ({_format_percent(pct_interpolated)})")
    elif pct_interpolated is not None:
        lines.append(f"Interpolated: {_format_percent(pct_interpolated)}")
    elif n_interpolated is not None:
        lines.append(f"Interpolated: {n_interpolated}")

    max_gap_sec = _finite_float(stats.get("max_gap_sec"))
    if max_gap_sec is not None:
        lines.append(f"Max gap: {_format_seconds(max_gap_sec)}")
    return tuple(lines[:3])


def _signal_qc_subtitle(status: str) -> str:
    if status == STATUS_STALE:
        return "QC stale"
    if status == STATUS_COMPLETE:
        return "QC current"
    if status == STATUS_READY:
        return "Ready for QC"
    if status == STATUS_RUNNING:
        return "QC running"
    return "QC blocked"


def _signal_qc_details(qc_results: Mapping[str, Any], stale: bool) -> tuple[str, ...]:
    if not qc_results:
        return ("Run QC Pipeline (F6) after detection.",)
    flags = _safe_mapping(qc_results.get("flags", qc_results))
    flagged_count = sum(1 for value in flags.values() if _qc_flag_activity(value)[0])
    lines = [f"{flagged_count} session flag group(s) active"]
    if stale:
        lines.append("Stale: upstream state changed after QC.")
    return tuple(lines)


def _signal_qc_metrics(qc_results: Mapping[str, Any], signal_name: str) -> tuple[str, ...]:
    if not qc_results:
        return ()
    flags = _safe_mapping(qc_results.get("flags", qc_results))
    if signal_name not in flags:
        return ()
    signal_flags = _safe_mapping(flags.get(signal_name, {}))
    if not signal_flags:
        return ()
    active_count = 0
    known_total = 0
    known_flagged = 0
    for value in signal_flags.values():
        active, flagged_values, total_values = _qc_flag_activity(value)
        if active:
            active_count += 1
        if flagged_values is not None:
            known_flagged += flagged_values
            known_total += int(total_values or 0)
    lines = [f"QC checks flagged: {active_count}/{len(signal_flags)}"]
    if known_total:
        lines.append(f"Flagged QC values counted: {known_flagged}/{known_total}")
    return tuple(lines)


def _safe_get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    try:
        return getattr(obj, name)
    except Exception:
        return default


def _safe_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _safe_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [str(value)]
    try:
        return list(value)
    except TypeError:
        return []


def _safe_str_set(value: Any) -> set[str]:
    return {str(item) for item in _safe_list(value) if str(item)}


def _active_worker_stage(active_worker: Any | None) -> str | None:
    """Return the Pipeline Studio stage most closely represented by a worker."""
    if active_worker is None:
        return None
    name = " ".join(
        part
        for part in (
            type(active_worker).__name__,
            str(_safe_get(active_worker, "operation_type", "") or ""),
            str(_safe_get(active_worker, "progress_text", "") or ""),
            _worker_object_name(active_worker),
        )
        if part
    ).lower()
    if "tier1" in name:
        return "tier1"
    if "detection" in name:
        return "detection"
    if "qc" in name:
        return "qc"
    if "segment" in name:
        return "segments"
    if "export" in name or "bids" in name or "dataset" in name:
        return "export"
    if (
        "import" in name
        or "scan" in name
        or "preload" in name
        or "prefetch" in name
        or "preprocess" in name
    ):
        return "input"
    return None


def _worker_object_name(active_worker: Any) -> str:
    object_name = getattr(active_worker, "objectName", None)
    if callable(object_name):
        try:
            return str(object_name() or "")
        except RuntimeError:
            return ""
    return ""


def _worker_cancellation_pending(active_worker: Any | None) -> bool:
    if active_worker is None:
        return False
    for attr in (
        "cancellation_requested",
        "cancellation_pending",
        "cancel_requested",
        "_cancellation_requested",
    ):
        value = _safe_get(active_worker, attr, None)
        if value is not None:
            return bool(value)
    fn = getattr(active_worker, "isInterruptionRequested", None)
    if callable(fn):
        try:
            return bool(fn())
        except RuntimeError:
            return False
    return False


def _mapping_keys(value: Any) -> list[str]:
    if isinstance(value, Mapping):
        return [str(key) for key in value.keys()]
    return []


def _assignment_origins(state: Any, selected: Iterable[str]) -> dict[str, str]:
    fn = getattr(state, "build_signal_profile_assignment_origins", None)
    if callable(fn):
        try:
            return {
                str(k): str(v)
                for k, v in fn(selected, include_unassigned=True).items()
            }
        except Exception:
            pass
    signal_map = _safe_mapping(_safe_get(state, "signal_profile_map", {}))
    return {
        signal: "explicit" if signal in signal_map else "unassigned"
        for signal in selected
    }


def _detected_selected_signals(
    session: Any,
    selected: Sequence[str],
    burden_stats: Mapping[str, Any],
    outlier_flags: Mapping[str, Any],
) -> set[str]:
    signals = _safe_mapping(_safe_get(session, "signals", {}))
    detected: set[str] = set()
    for signal_name in selected:
        series = signals.get(signal_name)
        if signal_name in burden_stats:
            detected.add(signal_name)
            continue
        if outlier_flags.get(signal_name) is not None:
            detected.add(signal_name)
            continue
        if series is not None and _safe_get(series, "y_cleaned") is not None:
            detected.add(signal_name)
            continue
        if series is not None and _safe_get(series, "outlier_flags") is not None:
            detected.add(signal_name)
    return detected


def _tier1_snapshot(state: Any, active_recording: str) -> dict[str, Any]:
    fn = getattr(state, "build_tier1_processing_snapshot", None)
    if callable(fn):
        try:
            return _safe_mapping(fn(active_recording or None))
        except Exception as exc:
            return {"settings_provenance_invalid_reason": str(exc)}
    return {}


def _count_tier1_edits(summary: Mapping[str, Any]) -> int:
    total = 0
    for value in summary.values():
        if isinstance(value, Mapping):
            try:
                total += int(value.get("total_edits", 0) or 0)
            except (TypeError, ValueError):
                pass
    return total


def _is_derived_signal(signal_name: str, signals: Any) -> bool:
    signal_map = _safe_mapping(signals)
    series = signal_map.get(signal_name)
    source = str(_safe_get(series, "source", "") or "").lower()
    if source == "derived":
        return True
    lower = signal_name.lower()
    return lower.startswith("derived:") or "_ekg" in lower or "_ecg" in lower


def _is_device_flag_signal(signal_name: str, series: Any) -> bool:
    metadata = _safe_mapping(_safe_get(series, "metadata", {}))
    category = str(metadata.get("category", "") or _safe_get(series, "category", "")).upper()
    if category == "DEVICE_FLAG":
        return True
    lower = str(signal_name).lower()
    return (
        "physiocalactive" in lower
        or "physiocal" in lower
        or "nobeatdetected" in lower
        or "no_beat" in lower
        or "nobeat" in lower
    )


def _is_retained_qc_input_signal(signal_name: str, series: Any) -> bool:
    metadata = _safe_mapping(_safe_get(series, "metadata", {}))
    category = str(metadata.get("category", "") or _safe_get(series, "category", "")).upper()
    lower = str(signal_name).lower()
    if "nobeatdetected" in lower or "no_beat" in lower or "nobeat" in lower:
        return True
    return category == "DEVICE_FLAG" and "beat" in lower


def _retained_qc_input_details(
    retained_inputs: Sequence[str],
    all_device_flags: Sequence[str],
) -> tuple[str, ...]:
    if not retained_inputs:
        return ("No retained QC input channels are present.",)
    lines = [
        "noBeatDetected channels support the retained no-beat QC evidence.",
        "Other device flags remain device context and are not reviewed outcome signals.",
    ]
    lines.extend(str(name) for name in retained_inputs[:6])
    extra_context_count = max(0, len(all_device_flags) - len(retained_inputs))
    if extra_context_count:
        lines.append(f"{extra_context_count} other device flag channel(s) kept as context.")
    if len(retained_inputs) > 6:
        lines.append(f"+{len(retained_inputs) - 6} more retained input channel(s)")
    return tuple(lines)


def _detection_status(
    selected: Sequence[str],
    detected: set[str],
    unassigned: Sequence[str],
    *,
    missing: Sequence[str] = (),
) -> str:
    if not selected:
        return STATUS_NOT_CONFIGURED
    processable_count = max(0, len(selected) - len(missing))
    if processable_count == 0:
        return STATUS_BLOCKED
    if unassigned:
        return STATUS_BLOCKED
    if len(detected) >= processable_count:
        return STATUS_COMPLETE
    if detected:
        return STATUS_WARNING
    return STATUS_READY


def _qc_covered_signal_ids(qc_results: Mapping[str, Any]) -> set[str]:
    """Return signal IDs that have explicit per-signal QC coverage."""

    if not qc_results:
        return set()

    beat_masks = qc_results.get("beat_masks")
    if isinstance(beat_masks, Mapping) and beat_masks:
        return {str(name) for name in beat_masks if str(name)}

    flags = qc_results.get("flags")
    if isinstance(flags, Mapping) and flags:
        legacy_signal_keys = {
            str(name)
            for name, value in flags.items()
            if str(name) and isinstance(value, Mapping)
        }
        if legacy_signal_keys:
            return legacy_signal_keys

    # Older tests and recovered states can have a top-level signal-keyed QC
    # map instead of the current {"flags": ..., "beat_masks": ...} shape.
    return {
        str(name)
        for name, value in qc_results.items()
        if str(name)
        and str(name) not in _RESERVED_QC_RESULT_KEYS
        and isinstance(value, Mapping)
    }


def _qc_missing_selected_signal_ids(
    state: Any,
    selected: Sequence[str],
    qc_results: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return selected signals absent from per-signal QC coverage."""

    if not selected or not qc_results:
        return ()
    covered = _qc_covered_signal_ids(qc_results)
    selected_ids = [str(name) for name in selected if str(name)]
    expected = _selected_qc_expected_signal_ids_for_graph(state, selected_ids)
    covered_categories = {
        category
        for signal_name in covered
        for category in [_signal_qc_category_for_graph(state, signal_name)]
        if category is not None
    }
    if expected:
        return tuple(
            signal_name
            for signal_name in expected
            if signal_name not in covered
            and _signal_qc_category_for_graph(state, signal_name) not in covered_categories
        )
    if not _graph_can_resolve_signal_categories(state, selected_ids):
        if not covered:
            return tuple(selected_ids)
        return tuple(name for name in selected_ids if name not in covered)
    return ()


def _selected_qc_expected_signal_ids_for_graph(
    state: Any,
    selected: Sequence[str],
) -> tuple[str, ...]:
    relevant = _qc_relevant_categories_for_graph()
    expected: list[str] = []
    for name in selected:
        category = _signal_qc_category_for_graph(state, name)
        if category is None or category in relevant:
            expected.append(name)
    return tuple(expected)


def _graph_can_resolve_signal_categories(
    state: Any,
    selected: Sequence[str],
) -> bool:
    return all(_signal_qc_category_for_graph(state, name) is not None for name in selected)


def _qc_relevant_categories_for_graph() -> set[Any]:
    try:
        from nova_research.signal_registry import SignalCategory
    except Exception:
        return set()
    return {
        SignalCategory.BP_SYSTOLIC,
        SignalCategory.BP_DIASTOLIC,
        SignalCategory.BP_MEAN,
        SignalCategory.PULSE_PRESSURE,
        SignalCategory.HEART_RATE,
        SignalCategory.IBI,
    }


def _signal_qc_category_for_graph(state: Any, signal_id: str) -> Any:
    session = _safe_get(state, "native_session_signals", None)
    signals = _safe_mapping(_safe_get(session, "signals", {}))
    sig = signals.get(signal_id)
    try:
        from nova_research.signal_registry import (
            SignalCategory,
            get_descriptor_by_column_or_alias,
        )
    except Exception:
        return None
    signal_name = _safe_get(sig, "name", "") if sig is not None else ""
    desc = get_descriptor_by_column_or_alias(str(signal_name or signal_id))
    if desc is not None:
        return desc.category
    metadata = _safe_mapping(_safe_get(sig, "metadata", {}))
    raw = metadata.get("signal_category")
    if isinstance(raw, SignalCategory):
        return raw
    if raw:
        key = str(raw).strip().upper().replace(" ", "_").replace("-", "_")
        try:
            return SignalCategory[key]
        except KeyError:
            return None
    return None


def _tier1_status(raw_signals: Sequence[str], has_provenance: bool) -> str:
    if not raw_signals:
        return STATUS_NOT_AVAILABLE
    return STATUS_COMPLETE if has_provenance else STATUS_READY


def _combine_clean_status(
    *,
    selected: Sequence[str],
    detection_status: str,
    tier1_status: str,
    raw_count: int,
) -> str:
    if not selected:
        return STATUS_NOT_CONFIGURED
    if detection_status in {STATUS_BLOCKED, STATUS_WARNING, STATUS_COMPLETE, STATUS_RUNNING}:
        return detection_status
    if raw_count and tier1_status == STATUS_READY:
        return STATUS_READY
    return detection_status


def _qc_status(
    qc_results: Mapping[str, Any],
    detection_status: str,
    stale: bool,
    missing_coverage: Sequence[str] = (),
) -> str:
    if qc_results and stale:
        return STATUS_STALE
    if qc_results and missing_coverage:
        return STATUS_STALE
    if qc_results:
        return STATUS_COMPLETE
    if detection_status == STATUS_COMPLETE:
        return STATUS_READY
    if detection_status in {STATUS_READY, STATUS_WARNING}:
        return STATUS_BLOCKED
    return STATUS_NOT_CONFIGURED


def _active_recording_review_status(
    state: Any,
    study: Any | None,
    active_recording: str,
) -> str:
    recording_id = str(active_recording or "").strip()
    if not recording_id:
        return ""

    state_review = _safe_mapping(_safe_get(state, "recording_review", {}))
    value = state_review.get(recording_id)
    if value:
        return _normalise_review_status(value)

    analysis = _safe_mapping(_safe_get(study, "analysis_state", {}))
    study_review = _safe_mapping(analysis.get("recording_review", {}))
    value = study_review.get(recording_id)
    if value:
        return _normalise_review_status(value)

    per_recording = _safe_mapping(analysis.get("per_recording", {}))
    rec_state = _safe_mapping(per_recording.get(recording_id, {}))
    value = rec_state.get("review_status")
    if value:
        return _normalise_review_status(value)

    return "pending"


def _normalise_review_status(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"approved", "rejected", "pending", "analyzed"}:
        return text
    if text in {"analysed"}:
        return "analyzed"
    return text or "pending"


def _review_status(
    signal_review: Mapping[str, Any],
    selected: Sequence[str],
    *,
    recording_review_status: str = "",
) -> str:
    if not selected:
        return STATUS_NOT_CONFIGURED
    if not signal_review:
        return STATUS_NOT_CONFIGURED
    statuses = [str(signal_review.get(name, "pending")) for name in selected]
    if statuses and all(status in {"approved", "rejected"} for status in statuses):
        if recording_review_status in {"pending", "analyzed", "rejected"}:
            return STATUS_WARNING
        return STATUS_COMPLETE
    if any(status == "approved" for status in statuses):
        return STATUS_WARNING
    return STATUS_READY


def _review_details(
    *,
    approved: Sequence[str],
    pending: Sequence[str],
    rejected: Sequence[str],
    recording_review_status: str,
    unselected_review_count: int = 0,
) -> tuple[str, ...]:
    lines = [
        f"{len(approved)} selected approved",
        f"{len(pending)} selected pending",
        f"{len(rejected)} selected rejected",
    ]
    if unselected_review_count:
        lines.append(
            f"{unselected_review_count} unselected review row(s) not counted"
        )
    if recording_review_status:
        lines.append(f"Recording review status: {recording_review_status}")
    return tuple(lines)


def _review_metrics(
    *,
    selected: Sequence[str],
    approved: Sequence[str],
    pending: Sequence[str],
    rejected: Sequence[str],
    recording_review_status: str = "",
) -> tuple[str, ...]:
    if not selected:
        return ()
    reviewed_count = len(approved) + len(rejected)
    lines = [
        f"Reviewed signals: {reviewed_count}/{len(selected)}",
        f"Selected approved for export: {len(approved)}",
    ]
    if pending:
        lines.append(f"Pending review: {len(pending)}")
    if rejected:
        lines.append(f"Rejected: {len(rejected)}")
    if recording_review_status:
        lines.append(f"Recording review: {recording_review_status}")
    return tuple(lines)


def _review_warnings(
    recording_review_status: str,
    *,
    review_status: str,
) -> tuple[str, ...]:
    if review_status != STATUS_WARNING:
        return ()
    if recording_review_status == "pending":
        return ("Active recording has not been approved yet.",)
    if recording_review_status == "analyzed":
        return ("Active recording is analyzed but not approved yet.",)
    if recording_review_status == "rejected":
        return ("Active recording is marked rejected.",)
    return ()


def _segment_compute_status(
    *,
    segment_defs: Sequence[Any],
    segment_results: Sequence[Any],
    stale: bool,
    qc_status: str,
) -> str:
    if not segment_defs:
        return STATUS_NOT_CONFIGURED
    if segment_results and stale:
        return STATUS_STALE
    if segment_results:
        return STATUS_COMPLETE
    if qc_status in {STATUS_COMPLETE, STATUS_WARNING, STATUS_STALE, STATUS_READY}:
        return STATUS_READY
    return STATUS_BLOCKED


def _export_status(
    *,
    segment_results: Sequence[Any],
    stale_segments: bool,
    approved_count: int,
    study: Any | None,
    study_export_preflight: Mapping[str, Any] | None = None,
    tier1_export_readiness: Mapping[str, Any] | None = None,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, list[str]]:
    warnings: list[str] = []
    tier1_readiness = _safe_mapping(tier1_export_readiness or {})
    tier1_blockers = [
        str(item).strip()
        for item in _safe_list(tier1_readiness.get("blocking_errors", ()))
        if str(item).strip()
    ]
    if tier1_blockers or bool(tier1_readiness.get("blocked")):
        if not tier1_blockers:
            tier1_blockers = [
                str(tier1_readiness.get("detail") or "Tier 1 export readiness is blocked.")
            ]
        return STATUS_BLOCKED, tier1_blockers
    if not segment_results:
        return STATUS_BLOCKED, ["Compute segment results before export."]
    if stale_segments:
        return STATUS_BLOCKED, ["Segment results are stale; recompute with F7."]
    if approved_count == 0:
        warnings.append(
            "No selected signals approved; export fallback stays within the "
            "selected analysis signal scope."
        )
    preflight_warning = _study_export_preflight_warning(study_export_preflight)
    if preflight_warning:
        warnings.append(preflight_warning)
    missing = _bids_required_missing(study)
    if missing:
        warnings.append("BIDS metadata missing: " + ", ".join(missing))
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        warnings.append(
            "BIDS recording metadata issue: "
            f"{sampling_issue_count} recording(s) missing valid SamplingFrequency."
        )
    task_fallback_count = _finite_int(
        bids_readiness.get("task_label_fallback_count")
    ) or 0
    if task_fallback_count:
        warnings.append(
            f"BIDS task label fallback: {task_fallback_count} recording(s) "
            "will use task-unknown."
        )
    return (STATUS_WARNING if warnings else STATUS_COMPLETE), warnings


def _study_export_preflight(
    state: Any,
    study: Any | None,
    *,
    active_recording: str,
) -> dict[str, Any]:
    """Return a bounded read-only mirror of study export preflight state."""

    recordings = _study_recordings(study)
    if not recordings:
        return {}
    analysis = _safe_mapping(_safe_get(study, "analysis_state", {}))
    per_recording = _safe_mapping(analysis.get("per_recording", {}))
    recording_review = _safe_mapping(analysis.get("recording_review", {}))
    ingest_diagnostics = _safe_mapping(analysis.get("ingest_diagnostics", {}))
    context = _safe_mapping(_safe_get(state, "context", {}))
    stale_recordings = _safe_str_set(context.get("stale_segment_recordings", []))
    stale_qc_recordings = _safe_str_set(context.get("stale_qc_recordings", []))
    active_recording = str(active_recording or "").strip()

    analyzed_ids: list[str] = []
    qc_ids: list[str] = []
    approved_ids: list[str] = []
    missing_analysis_ids: list[str] = []
    missing_qc_ids: list[str] = []
    pending_review_ids: list[str] = []
    stale_ids: list[str] = []
    stale_qc_ids: list[str] = []
    import_warning_ids: list[str] = []
    issue_ids: list[str] = []

    for recording in recordings:
        recording_id = str(_safe_get(recording, "id", "") or "").strip()
        if not recording_id:
            continue
        rec_state = _safe_mapping(per_recording.get(recording_id, {}))
        rec_diag = _safe_mapping(ingest_diagnostics.get(recording_id, {}))
        has_analysis = bool(rec_state.get("segment_results"))
        has_qc = bool(rec_state.get("qc_results"))
        review_status = str(
            recording_review.get(recording_id)
            or rec_state.get("review_status")
            or "pending"
        )

        if recording_id == active_recording:
            has_analysis = has_analysis or bool(_safe_list(_safe_get(state, "segment_results", [])))
            has_qc = has_qc or bool(_safe_mapping(_safe_get(state, "qc_results", {})))
            active_review = _safe_mapping(_safe_get(state, "recording_review", {})).get(
                recording_id
            )
            if active_review:
                review_status = str(active_review)

        has_import_warnings = bool(rec_diag.get("warnings") or rec_diag.get("errors"))
        stale = recording_id in stale_recordings
        qc_stale = recording_id in stale_qc_recordings
        if qc_stale:
            has_qc = False

        if has_analysis:
            analyzed_ids.append(recording_id)
        else:
            missing_analysis_ids.append(recording_id)
        if has_qc:
            qc_ids.append(recording_id)
        else:
            missing_qc_ids.append(recording_id)
        if review_status == "approved":
            approved_ids.append(recording_id)
        else:
            pending_review_ids.append(recording_id)
        if stale:
            stale_ids.append(recording_id)
        if qc_stale:
            stale_qc_ids.append(recording_id)
        if has_import_warnings:
            import_warning_ids.append(recording_id)

        if (
            not has_analysis
            or not has_qc
            or review_status != "approved"
            or stale
            or qc_stale
            or has_import_warnings
        ):
            issue_ids.append(recording_id)

    return {
        "total": len(recordings),
        "approved": len(approved_ids),
        "analyzed": len(analyzed_ids),
        "qc_run": len(qc_ids),
        "segments_stale_count": len(stale_ids),
        "qc_stale_count": len(stale_qc_ids),
        "import_warning_count": len(import_warning_ids),
        "pending_review_count": len(pending_review_ids),
        "issue_count": len(issue_ids),
        "missing_analysis_recordings": tuple(missing_analysis_ids[:12]),
        "missing_qc_recordings": tuple(missing_qc_ids[:12]),
        "pending_review_recordings": tuple(pending_review_ids[:12]),
        "stale_segment_recordings": tuple(stale_ids[:12]),
        "stale_qc_recordings": tuple(stale_qc_ids[:12]),
        "import_warning_recordings": tuple(import_warning_ids[:12]),
        "issue_recordings": tuple(issue_ids[:12]),
    }


def _study_tier1_export_readiness(state: Any, study: Any | None) -> dict[str, Any]:
    """Return shared study-wide Tier 1 export readiness without mutating state."""

    if study is None:
        return {}
    try:
        from nova_services.tier1_export_metadata import (
            build_tier1_study_export_readiness,
        )
    except Exception as exc:  # pragma: no cover - defensive import boundary
        return {
            "status": "fail",
            "detail": f"Tier 1 export readiness service unavailable: {exc}",
            "blocked": True,
            "blocking_errors": (
                f"Tier 1 export readiness service unavailable: {exc}",
            ),
        }

    recording_ids = [
        str(_safe_get(recording, "id", "") or "").strip()
        for recording in _study_recordings(study)
    ]
    recording_ids = [recording_id for recording_id in recording_ids if recording_id]

    tier1_settings_report = None
    report_builder = getattr(state, "build_tier1_settings_report", None)
    if callable(report_builder):
        try:
            tier1_settings_report = report_builder(recording_ids=recording_ids)
        except TypeError:
            try:
                tier1_settings_report = report_builder()
            except Exception as exc:  # pragma: no cover - defensive boundary
                tier1_settings_report = {
                    "pipeline_studio_error": str(exc),
                }
        except Exception as exc:  # pragma: no cover - defensive boundary
            tier1_settings_report = {
                "pipeline_studio_error": str(exc),
            }

    tier1_signal_inventory = None
    inventory_getter = getattr(state, "get_all_recording_tier1_signal_inventory", None)
    if callable(inventory_getter):
        try:
            tier1_signal_inventory = inventory_getter()
        except Exception:
            tier1_signal_inventory = None

    try:
        readiness = build_tier1_study_export_readiness(
            study=study,
            tier1_settings_report=tier1_settings_report,
            tier1_signal_inventory=tier1_signal_inventory,
            analysis_state=_safe_get(study, "analysis_state", None),
        )
    except Exception as exc:  # pragma: no cover - defensive boundary
        return {
            "status": "fail",
            "detail": f"Tier 1 export readiness could not be resolved: {exc}",
            "blocked": True,
            "blocking_errors": (
                f"Tier 1 export readiness could not be resolved: {exc}",
            ),
        }
    return _bounded_tier1_export_readiness(readiness)


def _bounded_tier1_export_readiness(readiness: Any) -> dict[str, Any]:
    payload = _safe_mapping(readiness)
    if not payload:
        return {}
    bounded = {
        key: payload.get(key)
        for key in (
            "tier1_import_recordings_total",
            "tier1_recordings_total",
            "tier1_recordings_with_provenance",
            "tier1_recordings_missing_provenance_count",
            "status",
            "detail",
            "blocked",
        )
    }
    bounded["tier1_recordings_missing_provenance"] = tuple(
        str(item)
        for item in _safe_list(payload.get("tier1_recordings_missing_provenance", ()))[:12]
    )
    bounded["tier1_recordings_missing_inventory"] = tuple(
        str(item)
        for item in _safe_list(payload.get("tier1_recordings_missing_inventory", ()))[:12]
    )
    bounded["blocking_errors"] = tuple(
        str(item)
        for item in _safe_list(payload.get("blocking_errors", ()))[:6]
        if str(item)
    )
    return bounded


def _study_bids_recording_readiness(study: Any | None) -> dict[str, Any]:
    """Return bounded per-recording BIDS readiness for Pipeline Studio."""

    recordings = _study_recordings(study)
    if not recordings:
        return {}
    # Real Physiogazing Recording objects always expose this field. Older tests or
    # lightweight stubs may not; avoid turning absent stub attributes into noisy
    # BIDS warnings.
    if not any(hasattr(recording, "sampling_frequency_hz") for recording in recordings):
        return {}
    try:
        from nova_services.bids_readiness import collect_bids_recording_readiness

        readiness = collect_bids_recording_readiness(study)
    except Exception as exc:  # pragma: no cover - defensive service boundary
        return {
            "available": False,
            "error": str(exc),
            "blocking_issue_count": 0,
            "sampling_frequency_issue_count": 0,
            "task_label_fallback_count": 0,
        }
    bounded = {
        "available": True,
        "total_recordings": int(readiness.get("total_recordings", 0) or 0),
        "sampling_frequency_complete": bool(
            readiness.get("sampling_frequency_complete", True)
        ),
        "sampling_frequency_present_count": int(
            readiness.get("sampling_frequency_present_count", 0) or 0
        ),
        "sampling_frequency_issue_count": int(
            readiness.get("sampling_frequency_issue_count", 0) or 0
        ),
        "task_label_fallback_count": int(
            readiness.get("task_label_fallback_count", 0) or 0
        ),
        "filename_warning_count": int(
            readiness.get("filename_warning_count", 0) or 0
        ),
        "blocking_issue_count": int(readiness.get("blocking_issue_count", 0) or 0),
    }
    bounded["sampling_frequency_issues"] = tuple(
        _bounded_bids_issue(issue)
        for issue in _safe_list(readiness.get("sampling_frequency_issues", ()))[:6]
        if isinstance(issue, Mapping)
    )
    bounded["task_label_fallbacks"] = tuple(
        _bounded_bids_issue(issue)
        for issue in _safe_list(readiness.get("task_label_fallbacks", ()))[:6]
        if isinstance(issue, Mapping)
    )
    bounded["blocking_issues"] = tuple(
        _bounded_bids_issue(issue)
        for issue in _safe_list(readiness.get("blocking_issues", ()))[:6]
        if isinstance(issue, Mapping)
    )
    return bounded


def _bounded_bids_issue(issue: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact BIDS readiness issue safe for graph metadata."""

    return {
        "recording_id": str(issue.get("recording_id", "") or ""),
        "display_label": str(issue.get("display_label", "") or ""),
        "field": str(issue.get("field", "") or ""),
        "status": str(issue.get("status", "") or ""),
        "severity": str(issue.get("severity", "") or ""),
        "location": str(issue.get("location", "") or ""),
        "message": str(issue.get("message", "") or ""),
    }


def _study_recordings(study: Any | None) -> list[Any]:
    if study is None:
        return []
    try:
        from nova_services.study_service import get_all_recordings
        from nova_services.study_model import is_unfilled_builder_slot

        recordings = list(get_all_recordings(study))
        recordings = [
            recording
            for recording in recordings
            if not is_unfilled_builder_slot(study, recording)
        ]
        return recordings
    except Exception:
        pass
    from nova_services.study_model import is_unfilled_builder_slot

    participants = _safe_mapping(_safe_get(study, "participants", {}))
    recordings: list[Any] = []
    for participant in participants.values():
        sessions = _safe_mapping(_safe_get(participant, "sessions", {}))
        for session in sessions.values():
            for recording in _safe_list(_safe_get(session, "recordings", [])):
                if is_unfilled_builder_slot(study, recording):
                    continue
                recordings.append(recording)
    return recordings


def _import_mapping_facts(
    study: Any | None,
    *,
    active_recording: str,
    session: Any,
) -> dict[str, Any]:
    """Describe the active recording's authoritative persisted import mapping."""

    recording_id = str(active_recording or "").strip()
    recordings = _study_recordings(study)
    recording = next(
        (
            item
            for item in recordings
            if str(_safe_get(item, "id", "") or "") == recording_id
        ),
        None,
    )
    if not recording_id:
        return {
            "status": STATUS_BLOCKED,
            "subtitle": "No active recording",
            "owner_action": "recordings",
            "details": ("Select and load a recording before reviewing its import mapping.",),
            "warnings": ("Import mapping review needs an active recording.",),
        }
    if recording is None:
        if session is not None:
            return {
                "status": STATUS_COMPLETE,
                "subtitle": "Validated by the active import session",
                "owner_action": None,
                "details": (
                    "The in-memory recording was parsed through the existing import path.",
                    "Persist the recording in a study to make its mapping reconfigurable.",
                ),
                "warnings": (),
            }
        return {
            "status": STATUS_BLOCKED,
            "subtitle": "Recording is not available in the study",
            "owner_action": "recordings",
            "details": (f"Recording: {recording_id}",),
            "warnings": ("Reload this recording from the Recordings panel.",),
        }

    recording_format = str(_safe_get(recording, "format", "") or "unknown")
    if recording_format == "finapres_csv" or _safe_get(recording, "type") == "nova_bundle":
        return {
            "status": STATUS_COMPLETE,
            "subtitle": "Automatic NOVA mapping",
            "owner_action": None,
            "details": (
                f"Recording: {recording_id}",
                "Physiogazing reads the channels from the NOVA bundle automatically.",
            ),
            "warnings": (),
        }

    mapping = _safe_mapping(_safe_get(recording, "column_mapping", {}))
    mapped_columns = [key for key in mapping if not str(key).startswith("__")]
    details = (
        f"Recording: {recording_id}",
        f"Format: {recording_format}; {len(mapped_columns)} mapped column(s)",
    )
    if mapped_columns:
        return {
            "status": STATUS_COMPLETE,
            "subtitle": f"{len(mapped_columns)} mapped column(s)",
            "owner_action": "import_mapping",
            "details": details,
            "warnings": (),
        }
    return {
        "status": STATUS_NOT_CONFIGURED,
        "subtitle": "No persisted column mapping",
        "owner_action": "import_mapping",
        "details": details,
        "warnings": (
            "Review and confirm the source columns before running detection.",
        ),
    }


def _guided_preview_status(
    *,
    session: Any,
    segment_results: Sequence[Any],
    stale_segments: bool,
    review_status: str,
    preview_current: bool,
) -> tuple[str, str, tuple[str, ...]]:
    if session is None:
        return (
            STATUS_BLOCKED,
            "Load a recording before previewing",
            ("A session export preview requires an active recording.",),
        )
    if not segment_results:
        return (
            STATUS_BLOCKED,
            "Results are not ready",
            ("Refresh segment results before opening the export preview.",),
        )
    if stale_segments:
        return (
            STATUS_BLOCKED,
            "Results need refresh",
            ("Refresh stale segment results before opening the export preview.",),
        )
    if review_status != STATUS_COMPLETE:
        return (
            STATUS_BLOCKED,
            "Review decisions are incomplete",
            ("Complete signal and recording review before previewing export data.",),
        )
    if preview_current:
        return STATUS_COMPLETE, "Current results were previewed", ()
    return (
        STATUS_READY,
        "Ready for read-only validation",
        (
            "Inspect the read-only preview before continuing to file export.",
        ),
    )


def _study_export_preflight_line(preflight: Mapping[str, Any]) -> str:
    total = _finite_int(preflight.get("total")) or 0
    analyzed = _finite_int(preflight.get("analyzed")) or 0
    qc_run = _finite_int(preflight.get("qc_run")) or 0
    approved = _finite_int(preflight.get("approved")) or 0
    return (
        "Study preflight: "
        f"{analyzed}/{total} analyzed, {qc_run}/{total} QC run, "
        f"{approved}/{total} approved"
    )


def _study_export_preflight_warning(
    preflight: Mapping[str, Any] | None,
) -> str:
    preflight = _safe_mapping(preflight or {})
    if not preflight:
        return ""
    total = _finite_int(preflight.get("total")) or 0
    if total <= 0:
        return ""
    analyzed = _finite_int(preflight.get("analyzed")) or 0
    qc_run = _finite_int(preflight.get("qc_run")) or 0
    approved = _finite_int(preflight.get("approved")) or 0
    stale_count = _finite_int(preflight.get("segments_stale_count")) or 0
    stale_qc_count = _finite_int(preflight.get("qc_stale_count")) or 0
    import_warning_count = _finite_int(preflight.get("import_warning_count")) or 0
    issue_count = _finite_int(preflight.get("issue_count")) or 0
    if (
        analyzed >= total
        and qc_run >= total
        and approved >= total
        and stale_count == 0
        and stale_qc_count == 0
        and import_warning_count == 0
    ):
        return ""
    parts = [
        f"{analyzed}/{total} analyzed",
        f"{qc_run}/{total} QC run",
        f"{approved}/{total} approved",
    ]
    if stale_count:
        parts.append(f"{stale_count} stale segment result")
    if stale_qc_count:
        parts.append(f"{stale_qc_count} stale QC result")
    if import_warning_count:
        parts.append(f"{import_warning_count} import warning")
    if issue_count:
        parts.append(f"{issue_count} recording issue")
    return "Study export preflight has warnings: " + ", ".join(parts) + "."


def _input_owner_action(
    *,
    session: Any,
    inventory: Sequence[str],
    study_loaded: bool,
    study_recording_count: int,
) -> str:
    if session is not None or inventory:
        return "recordings"
    if not study_loaded:
        return "new_study"
    if study_recording_count <= 0:
        return "add_files"
    return "recordings"


def _input_secondary_owner_actions(
    *,
    session: Any,
    inventory: Sequence[str],
    study_loaded: bool,
    study_recording_count: int,
    primary_action: str,
) -> tuple[str, ...]:
    if not study_loaded:
        candidates = ("open_study",)
    elif session is not None or inventory:
        candidates = ("recordings", "add_files", "add_folder", "open_study")
    elif study_recording_count <= 0:
        candidates = ("add_folder", "open_study", "new_study")
    else:
        candidates = ("recordings", "add_files", "add_folder", "open_study")
    return tuple(action for action in candidates if action != primary_action)


def _input_warnings(
    *,
    session: Any,
    study_loaded: bool,
    study_recording_count: int,
) -> list[str]:
    if session is not None:
        return []
    if not study_loaded:
        return ["Create or open a study first."]
    if study_recording_count <= 0:
        return ["Add files or a data folder to this study first."]
    return ["Select or load a recording first."]


def _input_details(
    session: Any,
    active_recording: str,
    *,
    study_loaded: bool = True,
    study_recording_count: int = 0,
) -> tuple[str, ...]:
    if session is None:
        if not study_loaded:
            return ("No study is open.",)
        if study_recording_count <= 0:
            return ("Study is open, but no recordings have been added.",)
        return ("No active session signals are loaded.",)
    metadata = _safe_mapping(_safe_get(session, "metadata", {}))
    details = []
    if active_recording:
        details.append(f"Recording: {active_recording}")
    session_key = str(_safe_get(session, "session_key", "") or "")
    if session_key:
        details.append(f"Session key: {session_key}")
    for key in ("participant", "session", "format"):
        value = metadata.get(key)
        if value:
            details.append(f"{key}: {value}")
    return tuple(details) or ("Active recording loaded.",)


def _profile_details(selected: Sequence[str], signal_profile_map: Mapping[str, Any]) -> tuple[str, ...]:
    if not selected:
        return ("No selected signals to assign.",)
    lines = []
    for signal_name in selected[:8]:
        profile = signal_profile_map.get(signal_name, "unassigned")
        lines.append(f"{signal_name}: {profile}")
    if len(selected) > 8:
        lines.append(f"+{len(selected) - 8} more selected signal(s)")
    return tuple(lines)


def _selection_warnings(
    selected: Sequence[str],
    missing: Sequence[str],
    *,
    study_selected: Sequence[str] = (),
    study_selected_missing: Sequence[str] = (),
) -> tuple[str, ...]:
    warnings = []
    if missing:
        warnings.append(
            f"{len(missing)} selected signal(s) are not present in the current recording.",
        )
    if study_selected_missing:
        if selected:
            warnings.append(
                f"{len(study_selected_missing)} study-wide selected signal(s) "
                "are not available in this recording."
            )
        else:
            warnings.append(
                "Study-wide signal selection is configured, but none of those "
                "signals are available in this recording."
            )
    if not selected and not study_selected:
        warnings.append("Choose analysis signals before detection.")
    return tuple(warnings)


def _unselected_signal_details(signals: Sequence[str]) -> tuple[str, ...]:
    if not signals:
        return ("All available analysis signals are selected.",)
    lines = [
        "Available in the recording/study inventory but not selected for analysis.",
        "Open Signal Selection to include them.",
    ]
    lines.extend(str(name) for name in signals[:8])
    if len(signals) > 8:
        lines.append(f"+{len(signals) - 8} more unselected signal(s)")
    return tuple(lines)


def _detection_details(
    selected: Sequence[str],
    detected: set[str],
    burden_stats: Mapping[str, Any],
) -> tuple[str, ...]:
    if not selected:
        return ("No selected signals.",)
    lines = []
    for signal_name in selected[:8]:
        state = "detected" if signal_name in detected else "not run"
        stats = _safe_mapping(burden_stats.get(signal_name, {}))
        removed = stats.get("pct_removed")
        if removed is not None:
            state += f", removed {removed}%"
        lines.append(f"{signal_name}: {state}")
    if len(selected) > 8:
        lines.append(f"+{len(selected) - 8} more selected signal(s)")
    return tuple(lines)


def _detection_metrics(
    selected: Sequence[str],
    detected: set[str],
    burden_stats: Mapping[str, Any],
    *,
    selected_total: int | None = None,
    selected_missing: int = 0,
) -> tuple[str, ...]:
    if not selected:
        if selected_total and selected_missing:
            return (f"Detected signals: 0/0 runnable ({selected_missing} unavailable)",)
        return ()
    denominator = len(selected)
    if selected_total is not None and selected_missing:
        lines = [
            f"Detected signals: {len(detected)}/{denominator} runnable "
            f"({selected_missing} unavailable)",
        ]
    else:
        lines = [f"Detected signals: {len(detected)}/{denominator}"]
    removed = _burden_values(selected, burden_stats, "pct_removed")
    interpolated = _burden_values(selected, burden_stats, "pct_interpolated")
    max_gap_sec = _burden_values(selected, burden_stats, "max_gap_sec")
    if removed:
        lines.append(f"Mean removed: {_format_percent(_mean_value(removed))}")
        max_signal, max_value = max(removed, key=lambda item: item[1])
        if len(removed) > 1:
            lines.append(
                f"Max removed: {_short_signal_title(max_signal)} {_format_percent(max_value)}"
            )
    elif detected:
        lines.append("Removed burden: unavailable")
    if interpolated:
        lines.append(f"Mean interpolated: {_format_percent(_mean_value(interpolated))}")
    if max_gap_sec:
        max_signal, max_value = max(max_gap_sec, key=lambda item: item[1])
        lines.append(f"Max gap: {_short_signal_title(max_signal)} {_format_seconds(max_value)}")
    return tuple(lines[:5])


def _burden_values(
    selected: Sequence[str],
    burden_stats: Mapping[str, Any],
    key: str,
) -> list[tuple[str, float]]:
    values: list[tuple[str, float]] = []
    for signal_name in selected:
        stats = _safe_mapping(burden_stats.get(signal_name, {}))
        value = _finite_float(stats.get(key))
        if value is not None:
            values.append((str(signal_name), value))
    return values


def _mean_value(values: Sequence[tuple[str, float]]) -> float:
    return sum(value for _name, value in values) / len(values)


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _finite_int(value: Any) -> int | None:
    result = _finite_float(value)
    if result is None:
        return None
    return int(result)


def _format_percent(value: float) -> str:
    if math.isclose(value, round(value), abs_tol=1e-9):
        return f"{int(round(value))}%"
    return f"{value:.2f}".rstrip("0").rstrip(".") + "%"


def _status_label_text(status: str) -> str:
    return str(status or "").replace("_", " ")


def _qc_subtitle(
    qc_results: Mapping[str, Any],
    qc_status: str,
    missing_coverage: Sequence[str] = (),
) -> str:
    if qc_results and missing_coverage:
        return "QC missing selected-signal coverage"
    if qc_status == STATUS_STALE:
        return "QC results stale"
    if qc_results:
        return "QC results available"
    return "QC not run"


def _qc_details(
    qc_results: Mapping[str, Any],
    stale: bool,
    missing_coverage: Sequence[str] = (),
) -> tuple[str, ...]:
    if not qc_results:
        return ("Run QC Pipeline (F6) after detection.",)
    flags = _safe_mapping(qc_results.get("flags", qc_results))
    flagged_count = sum(1 for value in flags.values() if _qc_flag_activity(value)[0])
    lines = [f"{flagged_count} flag group(s) active"]
    if stale:
        lines.append("Stale: upstream state changed after QC.")
    if missing_coverage:
        preview = ", ".join(str(name) for name in missing_coverage[:5])
        suffix = (
            ""
            if len(missing_coverage) <= 5
            else f", +{len(missing_coverage) - 5} more"
        )
        lines.append(f"Missing selected-signal QC coverage: {preview}{suffix}.")
    return tuple(lines)


def _qc_metrics(qc_results: Mapping[str, Any]) -> tuple[str, ...]:
    if not qc_results:
        return ()
    flags = _safe_mapping(qc_results.get("flags", qc_results))
    if not flags:
        return ("QC flag groups: 0",)
    active_count = 0
    known_total = 0
    counted_groups: list[tuple[str, int]] = []
    for name, value in flags.items():
        active, flagged_values, _total_values = _qc_flag_activity(value)
        if active:
            active_count += 1
        if flagged_values is not None:
            known_total += flagged_values
            counted_groups.append((str(name), flagged_values))
    lines = [f"QC flag groups: {active_count}/{len(flags)} active"]
    if counted_groups:
        lines.append(f"Flagged values counted: {known_total}")
        max_name, max_count = max(counted_groups, key=lambda item: item[1])
        if max_count:
            lines.append(f"Largest flag group: {max_name} {max_count}")
    return tuple(lines[:4])


def _qc_flag_activity(value: Any) -> tuple[bool, int | None, int | None]:
    if isinstance(value, Mapping):
        nested = [_qc_flag_activity(item) for item in value.values()]
        if not nested:
            return False, 0, 0
        active = any(item[0] for item in nested)
        known_counts = [item for item in nested if item[1] is not None]
        if not known_counts:
            return active, None, None
        flagged = sum(int(item[1] or 0) for item in known_counts)
        total = sum(int(item[2] or 0) for item in known_counts)
        return active, flagged, total
    if isinstance(value, (str, bytes)):
        text = str(value).strip().lower()
        if text in {"", "pass", "passed", "ok", "n/a", "na", "none", "not_applicable", "not applicable"}:
            return False, 0, 1
        if text in {"flagged", "flag", "fail", "failed", "warning", "warn", "blocked", "stale", "error", "true", "yes", "1"}:
            return True, 1, 1
        if "flagged" in text or text.startswith(("fail", "warn", "error")):
            return True, 1, 1
        return False, None, None
    if isinstance(value, Iterable):
        try:
            values = list(value)
        except TypeError:
            values = []
        if values:
            flagged = sum(1 for item in values if bool(item))
            return flagged > 0, flagged, len(values)
    try:
        active = bool(value)
    except ValueError:
        try:
            flagged = int(value.sum())
            total = int(value.size)
        except (AttributeError, TypeError, ValueError):
            return False, None, None
        return flagged > 0, flagged, total
    return active, None, None


def _review_subtitle(
    signal_review: Mapping[str, Any],
    selected: Sequence[str],
    *,
    recording_review_status: str = "",
) -> str:
    if not selected:
        return "No selected signals"
    if not signal_review:
        return "Review not started"
    pending = sum(1 for name in selected if signal_review.get(name, "pending") == "pending")
    if pending:
        return f"{pending} selected signal(s) pending"
    if recording_review_status in {"pending", "analyzed"}:
        return f"Recording {recording_review_status}"
    if recording_review_status == "rejected":
        return "Recording rejected"
    return "Selected signals reviewed"


def _segment_def_details(segment_defs: Sequence[Any]) -> tuple[str, ...]:
    if not segment_defs:
        return ("Define segments before computing metrics.",)
    lines = []
    for segment in segment_defs[:8]:
        name = str(_safe_get(segment, "name", "") or "segment")
        start = _safe_get(segment, "start_sec", None)
        end = _safe_get(segment, "end_sec", _safe_get(segment, "stop_sec", None))
        if start is not None and end is not None:
            lines.append(f"{name}: {start:g}-{end:g} s")
        else:
            lines.append(name)
    if len(segment_defs) > 8:
        lines.append(f"+{len(segment_defs) - 8} more segment(s)")
    return tuple(lines)


def _segment_metrics(
    segment_defs: Sequence[Any],
    segment_results: Sequence[Any],
) -> tuple[str, ...]:
    if not segment_defs:
        return ()
    intervals = [bounds for segment in segment_defs if (bounds := _segment_bounds(segment))]
    total_duration = sum(end - start for _name, start, end in intervals)
    overlap_count = len(_segment_overlaps(intervals))
    lines = [
        f"Defined duration: {_format_seconds(total_duration)}"
        + (" (overlaps counted)" if overlap_count else ""),
        f"Computed result objects: {len(segment_results)}",
    ]
    if intervals:
        shortest = min(intervals, key=lambda item: item[2] - item[1])
        longest = max(intervals, key=lambda item: item[2] - item[1])
        shortest_duration = shortest[2] - shortest[1]
        longest_duration = longest[2] - longest[1]
        lines.append(f"Shortest segment: {shortest[0]} {_format_seconds(shortest_duration)}")
        if not math.isclose(shortest_duration, longest_duration, abs_tol=1e-9):
            lines.append(f"Longest segment: {longest[0]} {_format_seconds(longest_duration)}")
    if overlap_count:
        lines.append(f"Overlap pairs: {overlap_count}")
    return tuple(lines)


def _segment_overlap_warnings(segment_defs: Sequence[Any]) -> tuple[str, ...]:
    intervals = [bounds for segment in segment_defs if (bounds := _segment_bounds(segment))]
    overlaps = _segment_overlaps(intervals)
    if not overlaps:
        return ()
    lines = [
        f"{len(overlaps)} overlapping segment pair(s); overlaps are allowed, "
        "but verify they are intentional.",
    ]
    for name_a, name_b, overlap_sec in overlaps[:3]:
        lines.append(f"{name_a} overlaps {name_b} by {_format_seconds(overlap_sec)}.")
    hidden = len(overlaps) - 3
    if hidden > 0:
        lines.append(f"+{hidden} more overlapping pair(s)")
    return tuple(lines)


def _segment_prerequisite_warnings(
    *,
    qc_status: str,
    review_status: str,
    recording_review_status: str,
) -> tuple[str, ...]:
    lines: list[str] = []
    if qc_status == STATUS_STALE:
        lines.append("QC masks are stale; rerun QC before relying on segments.")
    elif qc_status in {STATUS_BLOCKED, STATUS_NOT_CONFIGURED}:
        lines.append("Run QC before treating segment results as final.")

    if review_status == STATUS_READY:
        lines.append("Signal review is still pending.")
    elif review_status == STATUS_WARNING:
        if recording_review_status in {"pending", "analyzed", "rejected"}:
            lines.append(f"Recording review is {recording_review_status}.")
        else:
            lines.append("Signal review is incomplete or mixed.")
    return tuple(lines)


def _segment_overlaps(
    intervals: Sequence[tuple[str, float, float]],
) -> list[tuple[str, str, float]]:
    overlaps: list[tuple[str, str, float]] = []
    for index, (name_a, start_a, end_a) in enumerate(intervals):
        for name_b, start_b, end_b in intervals[index + 1 :]:
            overlap = min(end_a, end_b) - max(start_a, start_b)
            if overlap > 0:
                overlaps.append((name_a, name_b, overlap))
    return overlaps


def _segment_bounds(segment: Any) -> tuple[str, float, float] | None:
    start_raw = _safe_get(segment, "start_sec", None)
    end_raw = _safe_get(segment, "end_sec", _safe_get(segment, "stop_sec", None))
    try:
        start = float(start_raw)
        end = float(end_raw)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
        return None
    name = str(_safe_get(segment, "name", "") or "segment")
    return name, start, end


def _format_seconds(value: float) -> str:
    if math.isclose(value, round(value), abs_tol=1e-9):
        return f"{int(round(value))} s"
    number = f"{value:.3f}".rstrip("0").rstrip(".")
    return f"{number} s"


def _segment_compute_details(
    segment_results: Sequence[Any],
    stale: bool,
    qc_status: str,
    *,
    review_status: str,
    recording_review_status: str,
) -> tuple[str, ...]:
    if not segment_results:
        prereqs = _segment_prerequisite_detail_lines(
            qc_status=qc_status,
            review_status=review_status,
            recording_review_status=recording_review_status,
        )
        if qc_status in {STATUS_BLOCKED, STATUS_NOT_CONFIGURED}:
            return ("Run detection and QC before refreshing results.",) + prereqs
        return ("Press F7 to refresh segment results.",) + prereqs
    lines = [f"{len(segment_results)} result object(s) available"]
    if stale:
        lines.append("Stale: recompute before interpreting/exporting.")
    lines.extend(
        _segment_prerequisite_detail_lines(
            qc_status=qc_status,
            review_status=review_status,
            recording_review_status=recording_review_status,
        )
    )
    return tuple(lines)


def _segment_prerequisite_detail_lines(
    *,
    qc_status: str,
    review_status: str,
    recording_review_status: str,
) -> tuple[str, ...]:
    lines = [
        "QC evidence: "
        + _qc_evidence_detail(qc_status=qc_status),
        "Review readiness: "
        + (
            "complete"
            if review_status == STATUS_COMPLETE
            else _status_label_text(review_status)
        ),
    ]
    if recording_review_status:
        lines.append(f"Recording review: {recording_review_status}")
    return tuple(lines)


def _qc_evidence_detail(*, qc_status: str) -> str:
    if qc_status in {STATUS_COMPLETE, STATUS_WARNING}:
        return "current for signal review"
    if qc_status == STATUS_STALE:
        return "stale QC evidence"
    return _status_label_text(qc_status)


def _metrics_subtitle(state: Any) -> str:
    params = _safe_get(state, "export_parameters", None)
    if params is None:
        return "All metrics selected"
    count = len(_safe_list(params))
    return f"{count} metric parameter(s) selected"


def _metrics_details(
    state: Any,
    segment_results: Sequence[Any],
    *,
    stale_segments: bool,
    segment_compute_status: str,
) -> tuple[str, ...]:
    signal_params = _safe_get(state, "export_signal_parameters", None)
    lines = [f"{len(segment_results)} computed result object(s)"]
    if stale_segments:
        lines.append("Metric inputs are stale because segment results are stale.")
    elif not segment_results and segment_compute_status in {STATUS_BLOCKED, STATUS_NOT_CONFIGURED}:
        lines.append("Compute segment results before metric tables are available.")
    if signal_params:
        lines.append(f"{len(_safe_mapping(signal_params))} signal-specific override(s)")
    else:
        lines.append("No signal-specific export overrides")
    return tuple(lines)


def _study_metadata_status(
    study: Any | None,
    bids_required_missing: Sequence[str],
    *,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> str:
    if _safe_get(study, "bids_metadata", None) is None:
        return STATUS_NOT_AVAILABLE
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    if bids_required_missing or _finite_int(
        bids_readiness.get("blocking_issue_count")
    ):
        return STATUS_WARNING
    return STATUS_COMPLETE


def _study_metadata_subtitle(
    study: Any | None,
    bids_required_missing: Sequence[str],
    *,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> str:
    if _safe_get(study, "bids_metadata", None) is None:
        return "No study metadata loaded"
    if bids_required_missing:
        return f"{len(bids_required_missing)} BIDS required field(s) missing"
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        return f"{sampling_issue_count} BIDS recording metadata issue(s)"
    return "BIDS required metadata complete"


def _study_metadata_details(
    study: Any | None,
    bids_required_missing: Sequence[str],
    *,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    metadata = _safe_get(study, "bids_metadata", None)
    if metadata is None:
        return ("Open or create a study before editing BIDS metadata.",)
    dataset_name = str(_safe_get(metadata, "dataset_name", "") or "").strip()
    task_name = str(_safe_get(metadata, "task_name", "") or "").strip()
    authors = _safe_list(_safe_get(metadata, "authors", []))
    lines = [
        "Required fields: "
        + (
            "complete"
            if not bids_required_missing
            else "missing " + ", ".join(str(item) for item in bids_required_missing)
        ),
        "Dataset name: " + (dataset_name or "(missing)"),
        f"Authors: {len(authors)}",
        "Task label: " + (task_name or "(not set; export may use fallback task label)"),
    ]
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        lines.append(
            f"Recording metadata: {sampling_issue_count} SamplingFrequency "
            "issue(s). Set it from Recording browser -> right-click recording "
            "-> Edit Recording Metadata."
        )
    task_fallback_count = _finite_int(
        bids_readiness.get("task_label_fallback_count")
    ) or 0
    if task_fallback_count:
        lines.append(
            f"Task labels: {task_fallback_count} recording(s) will use task-unknown."
        )
    return tuple(lines)


def _study_metadata_metrics(
    study: Any | None,
    bids_required_missing: Sequence[str],
    *,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    metadata = _safe_get(study, "bids_metadata", None)
    if metadata is None:
        return ("Study metadata unavailable",)
    authors = _safe_list(_safe_get(metadata, "authors", []))
    lines = [
        f"BIDS required missing: {len(bids_required_missing)}",
        f"Authors: {len(authors)}",
    ]
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        lines.append(f"BIDS SamplingFrequency issues: {sampling_issue_count}")
    task_fallback_count = _finite_int(
        bids_readiness.get("task_label_fallback_count")
    ) or 0
    if task_fallback_count:
        lines.append(f"BIDS task fallback: {task_fallback_count}")
    return tuple(lines)


def _study_metadata_warnings(
    study: Any | None,
    bids_required_missing: Sequence[str],
    *,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    if _safe_get(study, "bids_metadata", None) is None:
        return ()
    warnings: list[str] = []
    if bids_required_missing:
        warnings.append(
            "BIDS required metadata missing: "
            + ", ".join(str(item) for item in bids_required_missing)
        )
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        warnings.append(
            "BIDS SamplingFrequency missing or invalid for "
            f"{sampling_issue_count} recording(s)."
        )
    return tuple(warnings)


def _export_subtitle(status: str) -> str:
    if status == STATUS_BLOCKED:
        return "Export blocked"
    if status == STATUS_WARNING:
        return "Export has warnings"
    return "Export ready"


def _export_details(
    stale_segments: bool,
    approved_count: int,
    study: Any | None,
    *,
    study_export_preflight: Mapping[str, Any] | None = None,
    tier1_export_readiness: Mapping[str, Any] | None = None,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    lines = [f"{approved_count} selected approved signal(s)"]
    if stale_segments:
        lines.append("Segment results stale")
    preflight = _safe_mapping(study_export_preflight or {})
    if preflight:
        lines.append(_study_export_preflight_line(preflight))
        issue_count = _finite_int(preflight.get("issue_count")) or 0
        if issue_count:
            lines.append(f"Study preflight issue(s): {issue_count}")
    tier1_readiness = _safe_mapping(tier1_export_readiness or {})
    if tier1_readiness:
        status = str(tier1_readiness.get("status", "") or "unknown")
        detail = str(tier1_readiness.get("detail", "") or "").strip()
        if detail:
            lines.append(f"Tier 1 export readiness: {status} - {detail}")
        else:
            lines.append(f"Tier 1 export readiness: {status}")
    if _safe_get(study, "bids_metadata", None) is not None:
        missing = _bids_required_missing(study)
        lines.append("BIDS required metadata complete" if not missing else "BIDS required metadata incomplete")
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        lines.append(
            f"Raw BIDS blocker: {sampling_issue_count} recording(s) missing "
            "valid SamplingFrequency."
        )
    task_fallback_count = _finite_int(
        bids_readiness.get("task_label_fallback_count")
    ) or 0
    if task_fallback_count:
        lines.append(
            f"BIDS filename fallback: {task_fallback_count} recording(s) will "
            "use task-unknown."
        )
    return tuple(lines)


def _export_metrics(
    *,
    segment_results: Sequence[Any],
    stale_segments: bool,
    approved_count: int,
    study: Any | None,
    study_export_preflight: Mapping[str, Any] | None = None,
    tier1_export_readiness: Mapping[str, Any] | None = None,
    bids_recording_readiness: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    lines = [
        f"Segment result objects: {len(segment_results)}",
        f"Approved signals: {approved_count}",
    ]
    if stale_segments:
        lines.append("Export blocked: stale segment results")
    preflight = _safe_mapping(study_export_preflight or {})
    if preflight:
        lines.append(_study_export_preflight_line(preflight))
        stale_count = _finite_int(preflight.get("segments_stale_count")) or 0
        import_warning_count = _finite_int(preflight.get("import_warning_count")) or 0
        if stale_count:
            lines.append(f"Stale recording segments: {stale_count}")
        if import_warning_count:
            lines.append(f"Recordings with import warnings: {import_warning_count}")
    tier1_readiness = _safe_mapping(tier1_export_readiness or {})
    if tier1_readiness:
        status = str(tier1_readiness.get("status", "") or "unknown")
        lines.append(f"Tier 1 readiness: {status}")
        detail = str(tier1_readiness.get("detail", "") or "").strip()
        if detail:
            lines.append("Tier 1 detail: " + detail)
    missing = _bids_required_missing(study)
    if missing:
        lines.append(f"BIDS required missing: {len(missing)}")
        lines.append("BIDS missing: " + ", ".join(missing[:4]))
    elif _safe_get(study, "bids_metadata", None) is not None:
        lines.append("BIDS required metadata complete")
    bids_readiness = _safe_mapping(bids_recording_readiness or {})
    sampling_issue_count = _finite_int(
        bids_readiness.get("sampling_frequency_issue_count")
    ) or 0
    if sampling_issue_count:
        lines.append(f"BIDS SamplingFrequency issues: {sampling_issue_count}")
    task_fallback_count = _finite_int(
        bids_readiness.get("task_label_fallback_count")
    ) or 0
    if task_fallback_count:
        lines.append(f"BIDS task fallback: {task_fallback_count}")
    return tuple(lines)


def _bids_required_missing(study: Any | None) -> tuple[str, ...]:
    metadata = _safe_get(study, "bids_metadata", None)
    if metadata is None:
        return ()
    missing = [
        key
        for key in ("dataset_name", "description", "license", "authors")
        if not _metadata_value(metadata, key)
    ]
    return tuple(missing)


def _tier1_details(raw_signals: Sequence[str], snapshot: Mapping[str, Any]) -> tuple[str, ...]:
    if not raw_signals:
        return ("Current recording has no Tier 1 raw channel inventory.",)
    lines = [f"{len(raw_signals)} raw channel(s): " + ", ".join(raw_signals[:4])]
    if len(raw_signals) > 4:
        lines.append(f"+{len(raw_signals) - 4} more raw channel(s)")
    origin = snapshot.get("config_origin")
    if origin:
        lines.append(f"Config origin: {origin}")
    if snapshot.get("has_settings_provenance"):
        lines.append("Settings provenance is current.")
    else:
        lines.append("No current Tier 1 settings provenance for this recording.")
    return tuple(lines)


def _tier1_result_summary(
    snapshot: Mapping[str, Any],
    tier1_result: Any,
) -> Mapping[str, Any]:
    summary = _safe_mapping(snapshot.get("tier1_result_summary", {}))
    if summary:
        return summary
    if tier1_result is None:
        return {}
    if isinstance(tier1_result, Mapping):
        return _safe_mapping(tier1_result)

    channels: dict[str, dict[str, Any]] = {}
    for signal_id, report in _safe_mapping(_safe_get(tier1_result, "quality_reports", {})).items():
        quality = str(_safe_get(report, "overall_quality", "") or "")
        if quality:
            channels.setdefault(str(signal_id), {})["quality"] = quality
    for attr_name, kind, count_key in (
        ("ecg_results", "ecg", "n_beats"),
        ("resp_results", "resp", "n_breaths"),
        ("ppg_results", "ppg", "n_pulses"),
    ):
        for signal_id, result in _safe_mapping(_safe_get(tier1_result, attr_name, {})).items():
            entry = channels.setdefault(str(signal_id), {})
            entry["signal_kind"] = kind
            entry[count_key] = int(_safe_get(result, count_key, 0) or 0)
            if kind in {"ecg", "ppg"}:
                entry["n_ectopic"] = int(_safe_get(result, "n_ectopic", 0) or 0)
            entry["n_artifact"] = int(_safe_get(result, "n_artifact", 0) or 0)

    warnings = [str(item) for item in _safe_list(_safe_get(tier1_result, "warnings", [])) if str(item)]
    result_summary: dict[str, Any] = {
        "n_derived_signals": int(_safe_get(tier1_result, "n_derived_signals", 0) or 0),
        "warning_count": len(warnings),
    }
    if warnings:
        result_summary["warnings"] = warnings
    if channels:
        result_summary["channels"] = channels
    return result_summary


def _tier1_metrics(summary: Mapping[str, Any]) -> tuple[str, ...]:
    summary = _safe_mapping(summary)
    if not summary:
        return ()
    lines: list[str] = []
    derived = _finite_int(summary.get("n_derived_signals"))
    if derived is not None:
        lines.append(f"Derived signals: {derived}")
    warning_count = _finite_int(summary.get("warning_count"))
    if warning_count is not None:
        lines.append(f"Tier 1 warnings: {warning_count}")

    channels = _safe_mapping(summary.get("channels", {}))
    if channels:
        lines.append(f"Channels processed: {len(channels)}")
        ecg_beats = _sum_channel_count(channels, "ecg", "n_beats")
        resp_breaths = _sum_channel_count(channels, "resp", "n_breaths")
        ppg_pulses = _sum_channel_count(channels, "ppg", "n_pulses")
        if ecg_beats is not None:
            lines.append(_event_count_line("ECG beats", ecg_beats, channels, "ecg"))
        if resp_breaths is not None:
            lines.append(_event_count_line("Resp breaths", resp_breaths, channels, "resp"))
        if ppg_pulses is not None:
            lines.append(_event_count_line("PPG pulses", ppg_pulses, channels, "ppg"))
        quality_counts: dict[str, int] = {}
        for entry in channels.values():
            quality = str(_safe_mapping(entry).get("quality", "") or "")
            if quality:
                quality_counts[quality] = quality_counts.get(quality, 0) + 1
        if quality_counts:
            lines.append(
                "Quality: "
                + ", ".join(
                    f"{quality} {count}"
                    for quality, count in sorted(quality_counts.items())
                )
            )
    return tuple(lines[:6])


def _sum_channel_count(
    channels: Mapping[str, Any],
    kind: str,
    count_key: str,
) -> int | None:
    total = 0
    found = False
    for entry_raw in channels.values():
        entry = _safe_mapping(entry_raw)
        if str(entry.get("signal_kind", "")) != kind:
            continue
        count = _finite_int(entry.get(count_key))
        if count is None:
            continue
        found = True
        total += count
    return total if found else None


def _event_count_line(
    label: str,
    count: int,
    channels: Mapping[str, Any],
    kind: str,
) -> str:
    ectopic = _sum_channel_count(channels, kind, "n_ectopic") or 0
    artifact = _sum_channel_count(channels, kind, "n_artifact") or 0
    suffix: list[str] = []
    if ectopic:
        suffix.append(f"{ectopic} ectopic")
    if artifact:
        suffix.append(f"{artifact} artifact")
    if suffix:
        return f"{label}: {count} ({', '.join(suffix)})"
    return f"{label}: {count}"


def _tier1_edit_details(summary: Mapping[str, Any]) -> tuple[str, ...]:
    if not summary:
        return ("No manual peak edit summary.",)
    lines = []
    for signal_id, item in summary.items():
        row = _safe_mapping(item)
        lines.append(f"{signal_id}: {row.get('total_edits', 0)} edit(s)")
    return tuple(lines[:8])


def _metadata_value(metadata: Any, key: str) -> Any:
    if isinstance(metadata, Mapping):
        return metadata.get(key)
    return getattr(metadata, key, None)
