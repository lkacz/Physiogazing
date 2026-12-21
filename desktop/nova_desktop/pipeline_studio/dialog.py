"""Qt dialog for the constrained Pipeline Studio canvas."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import (
    QLineF,
    QMimeData,
    QPointF,
    QRect,
    QRectF,
    QSize,
    QSettings,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QCursor,
    QDrag,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
)
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsItem,
    QGraphicsObject,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QSplitter,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
    QApplication,
)
from PySide6.QtSvg import QSvgGenerator

try:
    from shiboken6 import isValid as _qt_object_is_valid
except Exception:  # pragma: no cover - PySide6 runtime supplies shiboken6.
    def _qt_object_is_valid(_obj: Any) -> bool:
        return True

from nova_desktop.pipeline_studio.action_facade import (
    PipelineStudioActionResult,
    apply_workflow_preset,
    apply_tier1_preset,
    assign_detection_profile,
    preview_workflow_preset_application,
    set_signal_selected,
)
from nova_desktop.pipeline_studio.actions import (
    SUPPORTED_OWNER_ACTIONS as _SUPPORTED_OWNER_ACTIONS,
    action_hint_for_action as _action_hint_for_action,
    button_text_for_action as _button_text_for_action,
    short_button_text_for_action as _short_button_text_for_action,
)
from nova_desktop.pipeline_studio.graph_model import (
    ATTENTION_STATUSES,
    MAX_SIGNAL_LANES,
    STATUS_BLOCKED,
    STATUS_COMPLETE,
    STATUS_FAILED,
    STATUS_NOT_AVAILABLE,
    STATUS_NOT_CONFIGURED,
    STATUS_READY,
    STATUS_RUNNING,
    STATUS_STALE,
    STATUS_WARNING,
    PipelineEdge,
    PipelineGraph,
    PipelineNode,
    build_pipeline_graph,
)
from nova_desktop.pipeline_studio.tier1_presets import iter_tier1_presets


_NODE_WIDTH = 230
_NODE_HEIGHT = 154
_COLUMN_GAP = 48
_ROW_GAP = 64
_NODE_COLLISION_GAP = 24
_EDGE_LABEL_WIDTH = 168
_EDGE_LABEL_HEIGHT = 22
_EDGE_LABEL_MAX_HEIGHT = 58
_EDGE_HIT_WIDTH = 14
_PROFILE_MIME = "application/x-supernova-pipeline-profile"
_SIGNAL_MIME = "application/x-supernova-pipeline-signal"
_TIER1_PRESET_MIME = "application/x-supernova-pipeline-tier1-preset"
_GRAPH_STATUS_SCHEMA_VERSION = "pipeline_studio_graph_status.v1"
_LANE_SIGNAL_ORDER_ATTR = "pipeline_studio_lane_signal_order"
_NODE_POSITIONS_ATTR = "pipeline_studio_node_positions"
_SETTINGS_PREFIX = "pipeline_studio"


def _set_clipboard_text(text: str, *, attempts: int = 5) -> bool:
    """Copy text with a short retry loop for transient Windows clipboard locks."""
    clipboard = QApplication.clipboard()
    if clipboard is None:
        return False
    for attempt in range(max(1, attempts)):
        clipboard.setText(text)
        QApplication.processEvents()
        if clipboard.text() == text:
            return True
        if attempt < attempts - 1:
            time.sleep(0.03)
            QApplication.processEvents()
    return False
_ADVANCED_COLUMNS = {
    "input": 0,
    "import_mapping": 1,
    "workflow_preset": 0,
    "inventory": 1,
    "tier1_processing": 2,
    "tier1_manual_edits": 3,
    "derived_signal": 4,
    "selection": 5,
    "add_signals": 5,
    "signal_selection": 5,
    "unselected_signals": 5,
    "unselected_signal": 4,
    "tier1_raw_channel": 2,
    "tier1_preset": 1,
    "segments": 6,
    "detection_profile": 7,
    "signal_profile": 7,
    "detection_run": 8,
    "signal_detection": 8,
    "qc_inputs": 9,
    "qc": 9,
    "signal_qc": 9,
    "review": 10,
    "signal_review": 10,
    "segment_compute": 11,
    "metrics": 12,
    "study_metadata": 13,
    "export_preview": 14,
    "export": 14,
    "signal_lane_summary": 7,
}

_BEGINNER_TO_ADVANCED_FALLBACKS = {
    "input": "input",
    "beginner:mapping": "input",
    "beginner:workflow": "workflow_preset:finapres_hemodynamics",
    "beginner:selection": "selection",
    "beginner:clean": "detection",
    "beginner:qc": "qc",
    "beginner:review": "review",
    "beginner:segments": "segment_defs",
    "beginner:results": "segment_compute",
    "beginner:metadata": "study_metadata",
    "beginner:preview": "export",
    "beginner:export": "export",
}

_ADVANCED_TO_BEGINNER_STAGE_TYPES = {
    "input": "input",
    "import_mapping": "beginner:mapping",
    "workflow_preset": "beginner:workflow",
    "inventory": "beginner:selection",
    "selection": "beginner:selection",
    "add_signals": "beginner:selection",
    "signal_selection": "beginner:selection",
    "unselected_signals": "beginner:selection",
    "tier1_processing": "beginner:clean",
    "tier1_raw_channel": "beginner:clean",
    "tier1_preset": "beginner:clean",
    "tier1_manual_edits": "beginner:clean",
    "derived_signal": "beginner:clean",
    "detection_profile": "beginner:clean",
    "signal_profile": "beginner:clean",
    "detection_run": "beginner:clean",
    "signal_detection": "beginner:clean",
    "qc_inputs": "beginner:qc",
    "qc": "beginner:qc",
    "signal_qc": "beginner:qc",
    "review": "beginner:review",
    "signal_review": "beginner:review",
    "segments": "beginner:segments",
    "segment_compute": "beginner:results",
    "metrics": "beginner:export",
    "study_metadata": "beginner:metadata",
    "export_preview": "beginner:preview",
    "export": "beginner:export",
}

_STATUS_LABELS = {
    STATUS_NOT_AVAILABLE: "Not available",
    STATUS_NOT_CONFIGURED: "Not configured",
    STATUS_READY: "Ready",
    STATUS_RUNNING: "Running",
    STATUS_COMPLETE: "Complete",
    STATUS_STALE: "Stale",
    STATUS_WARNING: "Warning",
    STATUS_BLOCKED: "Blocked",
    STATUS_FAILED: "Failed",
}

_STATUS_ORDER = (
    STATUS_COMPLETE,
    STATUS_READY,
    STATUS_RUNNING,
    STATUS_WARNING,
    STATUS_STALE,
    STATUS_BLOCKED,
    STATUS_FAILED,
    STATUS_NOT_CONFIGURED,
    STATUS_NOT_AVAILABLE,
)

_STATUS_COLORS = {
    STATUS_NOT_AVAILABLE: QColor("#777777"),
    STATUS_NOT_CONFIGURED: QColor("#8a8a8a"),
    STATUS_READY: QColor("#4a9eff"),
    STATUS_RUNNING: QColor("#64b5f6"),
    STATUS_COMPLETE: QColor("#4caf50"),
    STATUS_STALE: QColor("#d8aa4c"),
    STATUS_WARNING: QColor("#ff9800"),
    STATUS_BLOCKED: QColor("#ef5350"),
    STATUS_FAILED: QColor("#c62828"),
}
_ATTENTION_STATUSES = ATTENTION_STATUSES

_DEFAULT_NEXT_ACTION_PROFILE = {
    "action_kind": "open_existing_owner",
    "expected_effects": (
        "Opens or focuses the existing owner control for this workflow area.",
    ),
    "guardrails": (
        "Pipeline Studio delegates to the existing owner action.",
        "Existing validators, dialogs, workers, and export gates remain authoritative.",
    ),
    "will_not": (
        "Does not create an alternate Pipeline Studio state store.",
        "Does not bypass scientific or export validation.",
    ),
}

_NEXT_ACTION_PROFILES: Mapping[str, Mapping[str, tuple[str, ...] | str]] = {
    "new_study": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Opens the existing New Study flow so the workspace has an authoritative study file.",
        ),
        "guardrails": (
            "Uses the same File -> New Study dialog and save path validation.",
        ),
        "will_not": (
            "Does not create a separate Pipeline Studio project model.",
        ),
    },
    "open_study": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Opens the existing study chooser and loads the selected .nova-study file.",
        ),
        "guardrails": (
            "Uses the same restore, cache, and warning handling as File -> Open Study.",
        ),
        "will_not": (
            "Does not bypass study restore validation.",
        ),
    },
    "add_files": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Opens the existing Add Files/import flow for adding recordings to the current study.",
        ),
        "guardrails": (
            "Uses the same import dialog, participant/session metadata, and ingest diagnostics.",
        ),
        "will_not": (
            "Does not parse or add recordings directly from the canvas.",
        ),
    },
    "add_folder": {
        "action_kind": "run_existing_worker",
        "expected_effects": (
            "Starts the existing Add Data Folder scan flow for adding recordings in bulk.",
        ),
        "guardrails": (
            "Uses the existing folder scanner, confirmation dialog, and import validators.",
        ),
        "will_not": (
            "Does not silently add discovered recordings without confirmation.",
        ),
    },
    "import_mapping": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Reopens the existing import dialog for the active recording's source file.",
            "Lets the researcher verify source columns, categories, units, and parsing options.",
        ),
        "guardrails": (
            "Uses the same persisted mapping validation as Recordings -> Reconfigure Import.",
            "A changed mapping invalidates analysis derived from the previous mapping.",
        ),
        "will_not": (
            "Does not infer or save a replacement mapping without dialog confirmation.",
        ),
    },
    "run_detection": {
        "action_kind": "run_existing_worker",
        "expected_effects": (
            "Runs Tier 2 detection through the existing F5 owner path.",
            "Refreshes cleaned-signal state and detection burden statistics when successful.",
        ),
        "guardrails": (
            "Uses the existing detection worker and cancellation behavior.",
            "Downstream QC and segment results must be treated as needing refresh.",
        ),
        "will_not": (
            "Does not run QC, segment computation, export, or provenance generation automatically.",
        ),
    },
    "run_qc": {
        "action_kind": "run_existing_worker",
        "expected_effects": (
            "Runs the QC pipeline through the existing F6 owner path.",
            "Refreshes QC masks and layer summaries when successful.",
        ),
        "guardrails": (
            "Uses the existing QC worker and QC configuration.",
            "Signal approval/rejection is the one-click QC review decision after QC finishes.",
        ),
        "will_not": (
            "Does not change signal review decisions, refresh results, or export automatically.",
        ),
    },
    "export_preview": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Opens the existing Export dialog with Show Preview focused.",
            "Builds the preview through the same format preflight and result validation used by export.",
        ),
        "guardrails": (
            "The preview is read-only and keeps export validation authoritative.",
            "The guided checkpoint becomes stale after authoritative study state changes.",
        ),
        "will_not": (
            "Does not write export files or bypass export preflight.",
        ),
    },
    "compute_segments": {
        "action_kind": "run_existing_worker",
        "expected_effects": (
            "Runs segment computation through the existing F7 owner path.",
            "Refreshes segment result objects when successful.",
        ),
        "guardrails": (
            "Uses existing segment definitions and segment validators.",
            "Stale upstream detection/QC/review state remains visible in readiness warnings.",
        ),
        "will_not": (
            "Does not invent segment boundaries or change BIDS/provenance metadata.",
        ),
    },
    "segments": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Focuses the existing Segments panel so analysis windows can be defined.",
        ),
        "guardrails": (
            "Uses the persisted segment editor and validation rules.",
            "Segment definitions set the analysis scope but do not compute statistics.",
        ),
        "will_not": (
            "Does not run detection, QC, refresh results, or export automatically.",
        ),
    },
    "rerun_tier1": {
        "action_kind": "run_existing_worker",
        "expected_effects": (
            "Re-runs Tier 1 processing through the existing owner path.",
            "May refresh derived IBI/HR/PPI/breath signals depending on raw-channel type.",
        ),
        "guardrails": (
            "Uses the existing Tier 1 configuration and invalidation path.",
            "Downstream Tier 2 detection, QC, review, and segment state may become stale.",
        ),
        "will_not": (
            "Does not run Tier 2 detection, QC, segment computation, or export automatically.",
        ),
    },
    "export": {
        "action_kind": "open_existing_owner",
        "expected_effects": (
            "Opens the existing export/preflight flow.",
        ),
        "guardrails": (
            "Export readiness and artifact writing remain owned by existing export gates.",
        ),
        "will_not": (
            "Does not write export artifacts directly from Pipeline Studio.",
        ),
    },
}


class PipelineEdgeLabelItem(QGraphicsObject):
    """Small visible label for important graph relationships."""

    selected = Signal(str, str, str)
    source_requested = Signal(str)
    target_requested = Signal(str)
    copy_requested = Signal(str, str, str)

    def __init__(
        self,
        text: str,
        *,
        edge_type: str,
        compatibility: str = "",
        tooltip: str | None = None,
        parent: QGraphicsItem | None = None,
    ) -> None:
        super().__init__(parent)
        self._text = text
        self._edge_type = edge_type
        self._compatibility = compatibility
        self._highlighted = False
        self._search_match = False
        self._font = QFont()
        self._font.setPointSize(7)
        self._rect = self._calculate_bounding_rect()
        self.setToolTip(tooltip or text)
        self.setData(0, "pipeline_edge_label")
        self.setData(1, text)

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt override
        return self._rect

    def _calculate_bounding_rect(self) -> QRectF:
        metrics = QFontMetrics(self._font)
        text_rect = metrics.boundingRect(
            QRect(0, 0, _EDGE_LABEL_WIDTH - 14, 1000),
            int(Qt.TextFlag.TextWordWrap),
            self._text,
        )
        height = min(
            _EDGE_LABEL_MAX_HEIGHT,
            max(_EDGE_LABEL_HEIGHT, text_rect.height() + 8),
        )
        return QRectF(0, 0, _EDGE_LABEL_WIDTH, float(height))

    def set_highlighted(self, highlighted: bool) -> None:
        if self._highlighted == highlighted:
            return
        self._highlighted = highlighted
        self.update()

    def set_search_match(self, matched: bool) -> None:
        if self._search_match == matched:
            return
        self._search_match = matched
        self.update()

    def paint(self, painter: QPainter, option: Any, widget: QWidget | None = None) -> None:
        del option, widget
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        accent = _edge_label_color(self._edge_type, compatibility=self._compatibility)
        if self._highlighted:
            pen_color = accent
            pen_width = 2
            alpha = 245
            text_color = QColor("#ffffff")
        elif self._search_match:
            pen_color = QColor("#d8aa4c")
            pen_width = 2
            alpha = 238
            text_color = QColor("#ffffff")
        else:
            pen_color = accent
            pen_width = 1
            alpha = 225
            text_color = QColor("#d7d7d7")
        painter.setPen(QPen(pen_color, pen_width))
        painter.setBrush(QBrush(QColor(34, 34, 34, alpha)))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 4, 4)

        painter.setFont(self._font)
        painter.setPen(text_color)
        painter.drawText(
            rect.adjusted(7, 4, -7, -4),
            Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap,
            self._text,
        )

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self.selected.emit(
            str(self.data(2) or ""),
            str(self.data(3) or ""),
            str(self.data(4) or ""),
        )
        event.accept()

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        source_id = str(self.data(2) or "")
        target_id = str(self.data(3) or "")
        edge_type = str(self.data(4) or "")
        self.selected.emit(source_id, target_id, edge_type)
        menu = QMenu()
        source_action = menu.addAction("Select Source Node")
        target_action = menu.addAction("Select Target Node")
        copy_action = menu.addAction("Copy Flow Status")
        chosen = menu.exec(event.screenPos())
        if chosen == source_action:
            self.source_requested.emit(source_id)
        elif chosen == target_action:
            self.target_requested.emit(target_id)
        elif chosen == copy_action:
            self.copy_requested.emit(source_id, target_id, edge_type)
        event.accept()


class PipelineEdgeItem(QGraphicsPathItem):
    """Clickable canvas edge that can populate the inspector."""

    def __init__(
        self,
        path: QPainterPath,
        edge: PipelineEdge,
        selected_callback: Callable[[str, str, str], None],
        source_selected_callback: Callable[[str], None],
        target_selected_callback: Callable[[str], None],
        copy_callback: Callable[[str, str, str], None],
    ) -> None:
        super().__init__(path)
        self._edge = edge
        self._selected_callback = selected_callback
        self._source_selected_callback = source_selected_callback
        self._target_selected_callback = target_selected_callback
        self._copy_callback = copy_callback

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt override
        rect = super().boundingRect()
        arrowhead = self._arrowhead_path()
        if not arrowhead.isEmpty():
            rect = rect.united(arrowhead.boundingRect())
        return rect.adjusted(-1, -1, 1, 1)

    def paint(self, painter: QPainter, option: Any, widget: QWidget | None = None) -> None:
        del option, widget
        pen = self.pen()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())
        arrowhead = self._arrowhead_path()
        if not arrowhead.isEmpty():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(pen.color()))
            painter.drawPath(arrowhead)

    def shape(self) -> QPainterPath:  # noqa: N802 - Qt override
        stroker = QPainterPathStroker()
        stroker.setWidth(_EDGE_HIT_WIDTH)
        shape = stroker.createStroke(self.path())
        arrowhead = self._arrowhead_path()
        if not arrowhead.isEmpty():
            shape.addPath(arrowhead)
        return shape

    def _arrowhead_path(self) -> QPainterPath:
        return _edge_arrowhead_path(self.path(), size=_edge_arrowhead_size_for_pen(self.pen()))

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._selected_callback(
            self._edge.source_id,
            self._edge.target_id,
            self._edge.edge_type,
        )
        event.accept()

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._selected_callback(
            self._edge.source_id,
            self._edge.target_id,
            self._edge.edge_type,
        )
        menu = QMenu()
        source_action = menu.addAction("Select Source Node")
        target_action = menu.addAction("Select Target Node")
        copy_action = menu.addAction("Copy Flow Status")
        chosen = menu.exec(event.screenPos())
        if chosen == source_action:
            self._source_selected_callback(self._edge.source_id)
        elif chosen == target_action:
            self._target_selected_callback(self._edge.target_id)
        elif chosen == copy_action:
            self._copy_callback(
                self._edge.source_id,
                self._edge.target_id,
                self._edge.edge_type,
            )
        event.accept()


class PipelineNodeItem(QGraphicsObject):
    """Compact node item rendered inside the canvas."""

    selected = Signal(str)
    configure_requested = Signal(str)
    copy_requested = Signal(str)
    profile_drop_requested = Signal(str, str)
    signal_drop_requested = Signal(str, bool)
    tier1_preset_drop_requested = Signal(str, str)
    workflow_apply_requested = Signal(str)
    node_position_changed = Signal(str, QPointF)
    node_moved = Signal(str, QPointF)

    def __init__(self, node: PipelineNode, parent: QGraphicsItem | None = None) -> None:
        super().__init__(parent)
        self.node = node
        self._arrange_mode = False
        self._selected = False
        self._search_match = False
        self._flow_related = False
        self._next_needed = False
        self._workflow_apply_available = _node_workflow_apply_enabled(node)
        self._drag_start_scene_pos = QPointF()
        self._press_item_pos = QPointF()
        self.setAcceptHoverEvents(True)
        self.setAcceptDrops(_node_accepts_drop(node))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsFocusable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, False)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setToolTip(_node_tooltip(node))

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt override
        return QRectF(0, 0, _NODE_WIDTH, _NODE_HEIGHT)

    def set_selected_visual(self, selected: bool) -> None:
        if self._selected == selected:
            return
        self._selected = selected
        self.setZValue(30 if selected else 0)
        self.update()

    def set_search_match(self, matched: bool) -> None:
        if self._search_match == matched:
            return
        self._search_match = matched
        self.update()

    def set_flow_related(self, related: bool) -> None:
        if self._flow_related == related:
            return
        self._flow_related = related
        self.update()

    def set_next_needed_visual(self, next_needed: bool) -> None:
        if self._next_needed == next_needed:
            return
        self._next_needed = next_needed
        self.update()

    def set_workflow_apply_available(self, available: bool) -> None:
        self._workflow_apply_available = bool(available)

    def set_arrange_mode(self, enabled: bool) -> None:
        self._arrange_mode = bool(enabled)
        self.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable,
            self._arrange_mode,
        )
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._arrange_mode else Qt.CursorShape.ArrowCursor)

    def itemChange(self, change: Any, value: Any) -> Any:  # noqa: N802 - Qt override
        result = super().itemChange(change, value)
        if (
            change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged
            and self._arrange_mode
        ):
            self.node_position_changed.emit(self.node.id, QPointF(self.pos()))
        return result

    def paint(self, painter: QPainter, option: Any, widget: QWidget | None = None) -> None:
        del option, widget
        rect = self.boundingRect()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        border_color = QColor("#4a9eff") if self._selected else QColor("#555555")
        if self._next_needed and not self._selected:
            border_color = QColor("#8ec5ff")
        bg_color = QColor("#303030")
        header_color = QColor("#262626")
        painter.setPen(QPen(border_color, 2 if self._selected or self._next_needed else 1))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 6, 6)
        if self._flow_related and not self._selected:
            painter.setPen(QPen(QColor("#6aa6ff"), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(3.5, 3.5, -3.5, -3.5), 5, 5)
        if self._search_match and not self._selected:
            painter.setPen(QPen(QColor("#d8aa4c"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            inset = 6.5 if self._flow_related else 3.5
            painter.drawRoundedRect(rect.adjusted(inset, inset, -inset, -inset), 5, 5)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(header_color))
        painter.drawRoundedRect(QRectF(1, 1, _NODE_WIDTH - 2, 32), 5, 5)
        painter.drawRect(QRectF(1, 20, _NODE_WIDTH - 2, 13))

        status_color = _STATUS_COLORS.get(self.node.status, QColor("#8a8a8a"))
        painter.setBrush(QBrush(status_color))
        painter.drawEllipse(QRectF(12, 12, 10, 10))

        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSize(9)
        body_font = QFont()
        body_font.setPointSize(8)
        small_font = QFont()
        small_font.setPointSize(7)

        painter.setPen(QColor("#f3f3f3"))
        painter.setFont(title_font)
        title_width = _NODE_WIDTH - (104 if self._next_needed else 50)
        _draw_text_line_block(
            painter,
            QRectF(30, 4, title_width + 8, 26),
            self.node.title,
            max_lines=2,
            vertical_align="center",
        )
        if self._next_needed:
            badge = QRectF(_NODE_WIDTH - 66, 7, 52, 18)
            painter.setPen(QPen(QColor("#8ec5ff"), 1))
            painter.setBrush(QBrush(QColor(74, 158, 255, 42)))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setFont(small_font)
            painter.setPen(QColor("#d6eaff"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "NEXT")

        painter.setFont(body_font)
        text_width = _NODE_WIDTH - 24
        body_entries: list[tuple[str, QColor, int]] = []
        if str(self.node.subtitle or "").strip():
            body_entries.append((str(self.node.subtitle), QColor("#d7d7d7"), 3))
        detail_lines: list[tuple[str, QColor, int]] = [
            (str(line), QColor("#ababab"), 2)
            for line in self.node.detail_lines[:2]
            if str(line).strip()
        ]
        sparkline = _node_sparkline(self.node)
        if sparkline:
            detail_lines = detail_lines[:1]
        if self.node.metrics:
            detail_lines = detail_lines[:1]
            detail_lines.append((str(self.node.metrics[0]), QColor("#9fc3ff"), 1))
        body_entries.extend(detail_lines)

        body_top = 40
        body_bottom = _NODE_HEIGHT - (44 if sparkline else 30)
        body_metrics = painter.fontMetrics()
        line_height = max(14, body_metrics.lineSpacing())
        max_body_lines = max(1, int((body_bottom - body_top) // line_height))
        drawn_lines = 0
        detail_y = float(body_top)
        for text, color, entry_max_lines in body_entries:
            if drawn_lines >= max_body_lines:
                break
            remaining = max_body_lines - drawn_lines
            lines = _wrapped_text_lines(
                str(text),
                body_metrics,
                text_width,
                max_lines=min(entry_max_lines, remaining),
            )
            if not lines:
                continue
            painter.setPen(color)
            for line in lines:
                painter.drawText(
                    QRectF(12, detail_y, text_width, line_height),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    line,
                )
                detail_y += line_height
                drawn_lines += 1
                if drawn_lines >= max_body_lines:
                    break
            detail_y += 1

        if sparkline:
            _draw_sparkline(
                painter,
                QRectF(12, _NODE_HEIGHT - 38, _NODE_WIDTH - 24, 12),
                sparkline,
                QColor("#7fb2ff"),
            )

        painter.setFont(small_font)
        painter.setPen(status_color)
        status = _STATUS_LABELS.get(self.node.status, self.node.status)
        warning_suffix = f" | {len(self.node.warnings)} warning(s)" if self.node.warnings else ""
        _draw_wrapped_text(
            painter,
            QRectF(12, _NODE_HEIGHT - 24, _NODE_WIDTH - 24, 16),
            status + warning_suffix,
            Qt.AlignmentFlag.AlignVCenter,
        )

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._drag_start_scene_pos = event.scenePos()
        self._press_item_pos = QPointF(self.pos())
        self.selected.emit(self.node.id)
        self.setFocus()
        if self._arrange_mode:
            super().mousePressEvent(event)
            return
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if self._arrange_mode:
            super().mouseMoveEvent(event)
            return
        tier1_preset_id = _node_drag_tier1_preset_id(self.node)
        profile_name = _node_drag_profile_name(self.node)
        if not tier1_preset_id and not profile_name:
            signal_name = _node_drag_signal_name(self.node)
            if not signal_name:
                super().mouseMoveEvent(event)
                return
        delta = event.scenePos() - self._drag_start_scene_pos
        if abs(delta.x()) + abs(delta.y()) < QApplication.startDragDistance():
            super().mouseMoveEvent(event)
            return

        source_widget = event.widget() or QApplication.activeWindow()
        if source_widget is None:
            super().mouseMoveEvent(event)
            return
        mime = QMimeData()
        if tier1_preset_id:
            payload: dict[str, Any] = {
                "preset": tier1_preset_id,
                "category": str(self.node.metadata.get("tier1_category", "")),
                "source_node_id": self.node.id,
            }
            mime.setData(
                _TIER1_PRESET_MIME,
                json.dumps(payload, sort_keys=True).encode("utf-8"),
            )
        elif profile_name:
            payload = {
                "profile": profile_name,
                "source_signal": _node_signal_name(self.node),
                "source_node_id": self.node.id,
            }
            mime.setData(_PROFILE_MIME, json.dumps(payload, sort_keys=True).encode("utf-8"))
        else:
            payload = {
                "signal": signal_name,
                "selected": self.node.stage_type == "signal_selection",
                "source_node_id": self.node.id,
            }
            mime.setData(_SIGNAL_MIME, json.dumps(payload, sort_keys=True).encode("utf-8"))
        drag = QDrag(source_widget)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)
        event.accept()

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if self._arrange_mode:
            super().mouseReleaseEvent(event)
            delta = self.pos() - self._press_item_pos
            if abs(delta.x()) + abs(delta.y()) >= 1.0:
                self.node_moved.emit(self.node.id, QPointF(self.pos()))
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if not _qt_object_is_valid(self):
            return
        node = getattr(self, "node", None)
        if node is None:
            return
        if _owner_action_supported(node.owner_action):
            self.configure_requested.emit(node.owner_action)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self.selected.emit(self.node.id)
        menu = QMenu()
        configure_action = menu.addAction(_button_text_for_action(self.node.owner_action))
        if configure_action is not None:
            configure_action.setEnabled(_owner_action_supported(self.node.owner_action))
        secondary_action_items: list[tuple[Any, str]] = []
        for action_name in _node_secondary_owner_actions(self.node):
            if action_name == self.node.owner_action:
                continue
            item = menu.addAction(_button_text_for_action(action_name))
            item.setEnabled(_owner_action_supported(action_name))
            secondary_action_items.append((item, action_name))
        signal_name = _node_drag_signal_name(self.node)
        if signal_name and self.node.stage_type == "unselected_signal":
            selection_action = menu.addAction("Select for Analysis")
        elif signal_name and self.node.stage_type == "signal_selection":
            selection_action = menu.addAction("Remove from Analysis")
        else:
            selection_action = None
        tier1_preset_id = _node_drag_tier1_preset_id(self.node)
        tier1_preset_action = (
            menu.addAction("Apply Preset to Recording Defaults")
            if tier1_preset_id
            else None
        )
        workflow_action_name = _node_workflow_start_action(self.node)
        workflow_action = (
            menu.addAction("Start Workflow Template")
            if workflow_action_name
            else None
        )
        if workflow_action is not None:
            workflow_action.setEnabled(_owner_action_supported(workflow_action_name))
        workflow_apply_action = (
            menu.addAction("Apply Workflow Plan")
            if self._workflow_apply_available
            else None
        )
        copy_action = menu.addAction("Copy Node Status")
        chosen = menu.exec(event.screenPos())
        if chosen == configure_action and _owner_action_supported(self.node.owner_action):
            self.configure_requested.emit(self.node.owner_action)
            event.accept()
            return
        elif any(chosen == item for item, _action_name in secondary_action_items):
            for item, action_name in secondary_action_items:
                if chosen == item and _owner_action_supported(action_name):
                    self.configure_requested.emit(action_name)
                    event.accept()
                    return
        elif chosen == selection_action and signal_name:
            self.signal_drop_requested.emit(
                signal_name,
                self.node.stage_type == "unselected_signal",
            )
            event.accept()
            return
        elif chosen == tier1_preset_action and tier1_preset_id:
            self.tier1_preset_drop_requested.emit(tier1_preset_id, "")
            event.accept()
            return
        elif chosen == workflow_action and _owner_action_supported(workflow_action_name):
            self.configure_requested.emit(workflow_action_name)
            event.accept()
            return
        elif chosen == workflow_apply_action:
            self.workflow_apply_requested.emit(self.node.id)
            event.accept()
            return
        elif chosen == copy_action:
            self.copy_requested.emit(self.node.id)
            event.accept()
            return
        event.accept()

    def dragEnterEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if _tier1_preset_payload_from_mime(event.mimeData()) and _node_tier1_preset_drop_target(self.node) is not None:
            event.acceptProposedAction()
            return
        if _profile_payload_from_mime(event.mimeData()) and _node_profile_drop_target(self.node):
            event.acceptProposedAction()
            return
        if _signal_payload_from_mime(event.mimeData()) and _node_signal_drop_target(self.node) is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dragMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if _tier1_preset_payload_from_mime(event.mimeData()) and _node_tier1_preset_drop_target(self.node) is not None:
            event.acceptProposedAction()
            return
        if _profile_payload_from_mime(event.mimeData()) and _node_profile_drop_target(self.node):
            event.acceptProposedAction()
            return
        if _signal_payload_from_mime(event.mimeData()) and _node_signal_drop_target(self.node) is not None:
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        preset_payload = _tier1_preset_payload_from_mime(event.mimeData())
        target_raw_signal = _node_tier1_preset_drop_target(self.node)
        preset_id = str(preset_payload.get("preset", "") if preset_payload else "").strip()
        if preset_id and target_raw_signal is not None:
            self.tier1_preset_drop_requested.emit(preset_id, target_raw_signal)
            event.acceptProposedAction()
            return
        payload = _profile_payload_from_mime(event.mimeData())
        target_signal = _node_profile_drop_target(self.node)
        profile_name = str(payload.get("profile", "") if payload else "").strip()
        if profile_name and target_signal:
            self.profile_drop_requested.emit(profile_name, target_signal)
            event.acceptProposedAction()
            return
        signal_payload = _signal_payload_from_mime(event.mimeData())
        target_selected = _node_signal_drop_target(self.node)
        signal_name = str(signal_payload.get("signal", "") if signal_payload else "").strip()
        if signal_name and target_selected is not None:
            self.signal_drop_requested.emit(signal_name, target_selected)
            event.acceptProposedAction()
            return
        event.ignore()


class PipelineCanvasView(QGraphicsView):
    """Canvas view with node-pipeline zoom shortcuts."""

    fit_requested = Signal()
    selection_navigation_requested = Signal(str)
    view_changed = Signal()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        self.view_changed.emit()

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self.view_changed.emit()

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802 - Qt override
        super().scrollContentsBy(dx, dy)
        self.view_changed.emit()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if event.key() == Qt.Key.Key_0 and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.fit_requested.emit()
            return
        directions = {
            Qt.Key.Key_Left: "left",
            Qt.Key.Key_Right: "right",
            Qt.Key.Key_Up: "up",
            Qt.Key.Key_Down: "down",
        }
        direction = directions.get(event.key())
        if direction:
            self.selection_navigation_requested.emit(direction)
            return
        super().keyPressEvent(event)


class PipelineMiniMapView(QGraphicsView):
    """Passive overview of the pipeline canvas with a viewport rectangle."""

    def __init__(self, scene: QGraphicsScene, main_view: QGraphicsView, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self._main_view = main_view
        self.setInteractive(False)
        self.setFixedSize(204, 124)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setStyleSheet(
            "QGraphicsView { background: rgba(24, 24, 24, 220); border: 1px solid #4a4a4a; }"
        )
        self.setAccessibleName("Pipeline Studio minimap")
        self.setAccessibleDescription("Read-only overview showing the current canvas viewport.")

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._center_main_view_on(self.mapToScene(_event_position(event)))
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._center_main_view_on(self.mapToScene(_event_position(event)))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def _center_main_view_on(self, scene_pos: QPointF) -> None:
        self._main_view.centerOn(scene_pos)
        self._main_view.viewport().update()
        self.refresh()

    def refresh(self) -> None:
        rect = self.scene().itemsBoundingRect()
        if rect.isValid() and not rect.isEmpty():
            self.fitInView(rect.adjusted(-60, -60, 60, 60), Qt.AspectRatioMode.KeepAspectRatio)
        self.viewport().update()

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 - Qt override
        del rect
        if self._main_view is None:
            return
        visible = self._main_view.mapToScene(self._main_view.viewport().rect()).boundingRect()
        if not visible.isValid() or visible.isEmpty():
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor("#9fc3ff"), 2))
        painter.setBrush(QBrush(QColor(74, 158, 255, 32)))
        painter.drawRoundedRect(visible, 10, 10)


def _event_position(event: Any) -> Any:
    position = getattr(event, "position", None)
    if callable(position):
        pos = position()
        to_point = getattr(pos, "toPoint", None)
        return to_point() if callable(to_point) else pos
    return event.pos()


class PipelineStudioDialog(QDialog):
    """Visual map over the current Physiogazing workflow."""

    configure_requested = Signal(str)
    signal_selection_changed = Signal(tuple)

    def __init__(
        self,
        state: Any,
        *,
        study_provider: Callable[[], Any | None] | None = None,
        active_worker_provider: Callable[[], Any | None] | None = None,
        persist_ui: bool = False,
        embedded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._state = state
        self._study_provider = study_provider or (lambda: None)
        self._active_worker_provider = active_worker_provider or (lambda: None)
        self._persist_ui = bool(persist_ui)
        self._embedded = bool(embedded)
        self._graph: PipelineGraph | None = None
        self._node_items: dict[str, PipelineNodeItem] = {}
        self._edge_items: dict[tuple[str, str, str], PipelineEdgeItem] = {}
        self._edge_label_items: dict[tuple[str, str, str], PipelineEdgeLabelItem] = {}
        self._selected_node_id: str | None = None
        self._selected_edge_key: tuple[str, str, str] | None = None
        self._lane_order: list[str] = []
        self._viewport_states: dict[str, dict[str, Any]] = {}
        self._suspend_viewport_persistence = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh)

        self.setWindowTitle("Pipeline Studio")
        if self._embedded:
            self.setWindowFlags(Qt.WindowType.Widget)
            self.setMinimumSize(520, 380)
        else:
            self.setWindowFlags(
                Qt.WindowType.Window
                | Qt.WindowType.WindowTitleHint
                | Qt.WindowType.WindowSystemMenuHint
                | Qt.WindowType.WindowMinimizeButtonHint
                | Qt.WindowType.WindowMaximizeButtonHint
                | Qt.WindowType.WindowCloseButtonHint
            )
            self.setMinimumSize(980, 620)
            self.resize(1180, 720)
        self._build_ui()
        self._restore_ui_preferences()
        self.refresh()

    def schedule_refresh(self, delay_ms: int = 40) -> None:
        """Coalesce bursty app-state changes into one canvas refresh."""

        self._refresh_timer.start(max(0, int(delay_ms)))

    def _settings(self) -> QSettings:
        return QSettings()

    def _restore_ui_preferences(self) -> None:
        if not self._persist_ui:
            return
        settings = self._settings()
        mode = str(settings.value(f"{_SETTINGS_PREFIX}/view_mode", "beginner") or "beginner")
        if mode in {"beginner", "advanced"}:
            index = self._mode_combo.findData(mode)
            if index >= 0:
                self._mode_combo.blockSignals(True)
                self._mode_combo.setCurrentIndex(index)
                self._mode_combo.blockSignals(False)

        visibility_scope = str(
            settings.value(f"{_SETTINGS_PREFIX}/visibility_scope", "in_use") or "in_use"
        )
        if visibility_scope in {"in_use", "all_available"}:
            index = self._scope_combo.findData(visibility_scope)
            if index >= 0:
                self._scope_combo.blockSignals(True)
                self._scope_combo.setCurrentIndex(index)
                self._scope_combo.blockSignals(False)

        self._btn_edge_labels.blockSignals(True)
        self._btn_edge_labels.setChecked(
            _settings_bool(settings.value(f"{_SETTINGS_PREFIX}/edge_labels", True), True)
        )
        self._btn_edge_labels.blockSignals(False)
        self._btn_auto_center.blockSignals(True)
        self._btn_auto_center.setChecked(
            _settings_bool(settings.value(f"{_SETTINGS_PREFIX}/auto_center", False), False)
        )
        self._btn_auto_center.blockSignals(False)
        self._btn_minimap.blockSignals(True)
        self._btn_minimap.setChecked(
            _settings_bool(settings.value(f"{_SETTINGS_PREFIX}/minimap", True), True)
        )
        self._btn_minimap.blockSignals(False)
        self._set_minimap_visible(self._btn_minimap.isChecked())
        self._btn_arrange.blockSignals(True)
        self._btn_arrange.setChecked(
            _settings_bool(settings.value(f"{_SETTINGS_PREFIX}/arrange_cards", True), True)
        )
        self._btn_arrange.blockSignals(False)
        self._btn_attention.blockSignals(True)
        self._btn_attention.setChecked(
            _settings_bool(settings.value(f"{_SETTINGS_PREFIX}/issue_focus", False), False)
        )
        self._btn_attention.blockSignals(False)
        lane_order = _decode_lane_order_json(
            settings.value(f"{_SETTINGS_PREFIX}/lane_signal_order_json", "")
        )
        if lane_order:
            setattr(self._state, _LANE_SIGNAL_ORDER_ATTR, lane_order)
        node_positions = _decode_node_positions_json(
            settings.value(f"{_SETTINGS_PREFIX}/node_positions_json", "")
        )
        if node_positions:
            setattr(self._state, _NODE_POSITIONS_ATTR, node_positions)
        self._viewport_states = _decode_viewport_states_json(
            settings.value(f"{_SETTINGS_PREFIX}/viewport_states_json", "")
        )
        splitter_sizes = _decode_int_list_json(
            settings.value(f"{_SETTINGS_PREFIX}/splitter_sizes_json", "")
        )
        splitter = getattr(self, "_splitter", None)
        if splitter_sizes and splitter is not None and len(splitter_sizes) == splitter.count():
            splitter.setSizes(splitter_sizes)
        if not self._embedded:
            geometry = settings.value(f"{_SETTINGS_PREFIX}/window_geometry", None)
            if geometry:
                try:
                    self.restoreGeometry(geometry)
                except Exception:
                    pass
        self._sync_toolbar_actions_from_buttons()

    def _save_ui_preference(self, key: str, value: Any) -> None:
        if not self._persist_ui:
            return
        try:
            self._settings().setValue(f"{_SETTINGS_PREFIX}/{key}", value)
        except Exception:
            return

    def _on_mode_changed(self, _index: int) -> None:
        self._save_ui_preference("view_mode", str(self._mode_combo.currentData() or "beginner"))
        self.refresh()

    def _on_scope_changed(self, _index: int) -> None:
        self._save_ui_preference(
            "visibility_scope",
            str(self._scope_combo.currentData() or "in_use"),
        )
        self.refresh()

    def _on_edge_labels_toggled(self, checked: bool) -> None:
        self._save_ui_preference("edge_labels", bool(checked))
        self._rebuild_canvas_only()

    def _on_auto_center_toggled(self, checked: bool) -> None:
        self._save_ui_preference("auto_center", bool(checked))

    def _on_arrange_mode_toggled(self, checked: bool) -> None:
        self._save_ui_preference("arrange_cards", bool(checked))
        for item in self._node_items.values():
            item.set_arrange_mode(bool(checked))
        self._status.setText(
            "Arrange mode on: drag cards to reposition them."
            if checked
            else "Arrange mode off: card positions are locked."
        )

    def _save_window_geometry(self) -> None:
        if self._embedded:
            return
        self._save_ui_preference("window_geometry", self.saveGeometry())

    def _save_splitter_sizes(self) -> None:
        splitter = getattr(self, "_splitter", None)
        if splitter is None:
            return
        self._save_ui_preference(
            "splitter_sizes_json",
            _encode_int_list_json(splitter.sizes()),
        )

    def _on_canvas_view_changed(self) -> None:
        self._update_minimap()
        self._save_viewport_state()

    def _save_viewport_state(self) -> None:
        if self._suspend_viewport_persistence or self._graph is None:
            return
        scene_rect = self._scene.itemsBoundingRect()
        if not scene_rect.isValid() or scene_rect.isEmpty():
            return
        view = getattr(self, "_view", None)
        map_to_scene = getattr(view, "mapToScene", None)
        viewport_getter = getattr(view, "viewport", None)
        transform_getter = getattr(view, "transform", None)
        if not (
            callable(map_to_scene)
            and callable(viewport_getter)
            and callable(transform_getter)
        ):
            return
        viewport = viewport_getter()
        viewport_rect = viewport.rect() if hasattr(viewport, "rect") else None
        if viewport_rect is None:
            return
        transform = transform_getter()
        m11 = getattr(transform, "m11", None)
        if not callable(m11):
            return
        center = map_to_scene(viewport_rect.center())
        scale = float(m11())
        if not math.isfinite(scale) or scale <= 0:
            return
        storage_key = _node_position_storage_key(self._graph)
        states = dict(getattr(self, "_viewport_states", {}) or {})
        states[storage_key] = {
            "center": [round(float(center.x()), 1), round(float(center.y()), 1)],
            "scale": round(scale, 4),
        }
        self._viewport_states = states
        self._save_ui_preference("viewport_states_json", _encode_viewport_states_json(states))

    def _restore_viewport_state(self) -> bool:
        if self._graph is None:
            return False
        raw_state = self._viewport_states.get(_node_position_storage_key(self._graph), {})
        if not isinstance(raw_state, Mapping):
            return False
        center_values = raw_state.get("center")
        if not isinstance(center_values, (list, tuple)) or len(center_values) != 2:
            return False
        try:
            center = QPointF(float(center_values[0]), float(center_values[1]))
            scale = float(raw_state.get("scale", 0))
        except (TypeError, ValueError, OverflowError):
            return False
        if not (math.isfinite(center.x()) and math.isfinite(center.y()) and math.isfinite(scale)):
            return False
        if not 0.05 <= scale <= 8.0:
            return False
        scene_rect = self._scene.itemsBoundingRect().adjusted(-250, -250, 250, 250)
        if not scene_rect.contains(center):
            return False
        previous_suspend = self._suspend_viewport_persistence
        self._suspend_viewport_persistence = True
        try:
            view = getattr(self, "_view", None)
            reset_transform = getattr(view, "resetTransform", None)
            scale_view = getattr(view, "scale", None)
            center_on = getattr(view, "centerOn", None)
            if not (callable(reset_transform) and callable(scale_view) and callable(center_on)):
                return False
            reset_transform()
            scale_view(scale, scale)
            center_on(center)
        finally:
            self._suspend_viewport_persistence = previous_suspend
        self._update_minimap()
        return True

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        self._save_viewport_state()
        self._save_window_geometry()
        self._save_splitter_sizes()
        super().closeEvent(event)

    def refresh(self) -> None:
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
        previous_node = self._selected_node()
        previous_edge = self._selected_edge()
        mode = str(self._mode_combo.currentData() or "beginner")
        include_available = str(self._scope_combo.currentData() or "in_use") == "all_available"
        self._graph = build_pipeline_graph(
            self._state,
            study=self._study_provider(),
            mode=mode,
            active_worker=self._active_worker_provider(),
            include_available=include_available,
        )
        self._rebuild_scene()
        if previous_edge is not None and self._edge_by_key(_edge_key(previous_edge)) is not None:
            source_id, target_id, edge_type = _edge_key(previous_edge)
            self._select_edge(source_id, target_id, edge_type)
            return
        replacement = self._replacement_node_id(previous_node)
        if replacement:
            self._select_node(replacement)
        elif self._graph.nodes:
            self._select_node(self._graph.nodes[0].id)
        else:
            self._select_node(None)

    def _toolbar_group(self, title: str, *widgets: QWidget, stretch_last: bool = False) -> QFrame:
        group = QFrame()
        group.setFrameShape(QFrame.Shape.StyledPanel)
        group.setStyleSheet(
            "QFrame { background: #303030; border: 1px solid #474747; border-radius: 5px; }"
            "QLabel { background: transparent; border: none; color: #9aa0a6; }"
        )
        layout = QHBoxLayout(group)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(6)
        label = QLabel(title)
        label.setToolTip(f"{title} controls")
        layout.addWidget(label)
        for index, widget in enumerate(widgets):
            stretch = 1 if stretch_last and index == len(widgets) - 1 else 0
            layout.addWidget(widget, stretch=stretch)
        return group

    def _toolbar_menu_button(
        self,
        text: str,
        tooltip: str,
        accessible_name: str,
        menu: QMenu,
    ) -> QToolButton:
        button = QToolButton(self)
        button.setText(text)
        button.setToolTip(tooltip)
        button.setAccessibleName(accessible_name)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setMenu(menu)
        return button

    def _add_menu_action(
        self,
        menu: QMenu,
        text: str,
        callback: Callable[[], None],
        *,
        tooltip: str = "",
    ) -> QAction:
        action = QAction(text, self)
        if tooltip:
            action.setToolTip(tooltip)
        action.triggered.connect(lambda _checked=False, fn=callback: fn())
        menu.addAction(action)
        return action

    def _add_check_menu_action(
        self,
        menu: QMenu,
        text: str,
        button: QToolButton,
        *,
        tooltip: str = "",
    ) -> QAction:
        action = QAction(text, self)
        action.setCheckable(True)
        action.setChecked(button.isChecked())
        if tooltip:
            action.setToolTip(tooltip)
        action.triggered.connect(lambda checked, linked=button: linked.setChecked(bool(checked)))
        button.toggled.connect(lambda checked, linked=action: linked.setChecked(bool(checked)))
        menu.addAction(action)
        return action

    def _sync_toolbar_actions_from_buttons(self) -> None:
        pairs = (
            ("_act_follow_selection", "_btn_auto_center"),
            ("_act_edge_labels", "_btn_edge_labels"),
            ("_act_minimap", "_btn_minimap"),
            ("_act_arrange_cards", "_btn_arrange"),
        )
        for action_name, button_name in pairs:
            action = getattr(self, action_name, None)
            button = getattr(self, button_name, None)
            if action is None or button is None:
                continue
            action.blockSignals(True)
            action.setChecked(button.isChecked())
            action.blockSignals(False)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("First Study", "beginner")
        self._mode_combo.addItem("Advanced", "advanced")
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._mode_combo.setAccessibleName("Pipeline Studio view mode")
        self._mode_combo.setAccessibleDescription(
            "Switch between the guided first-study and advanced workflow maps without "
            "changing analysis state."
        )
        self._scope_combo = QComboBox()
        self._scope_combo.addItem("In Use", "in_use")
        self._scope_combo.addItem("All Available", "all_available")
        self._scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        self._scope_combo.setAccessibleName("Pipeline Studio visibility scope")
        self._scope_combo.setAccessibleDescription(
            "Choose whether the graph shows only active pipeline elements or also "
            "unused signals, workflow templates, and presets."
        )
        self._scope_combo.setToolTip(
            "In Use shows the active pipeline by default. All Available adds unused "
            "signals, workflow templates, and presets for exploration."
        )
        toolbar.addWidget(self._toolbar_group("Mode", self._mode_combo, self._scope_combo))

        self._btn_fit = QToolButton()
        self._btn_fit.setText("Fit")
        self._btn_fit.setToolTip("Fit the full pipeline canvas in view (Ctrl+0).")
        self._btn_fit.setAccessibleName("Fit pipeline canvas")
        self._btn_fit.clicked.connect(lambda _checked=False: self._fit_view())

        self._btn_auto_center = QToolButton()
        self._btn_auto_center.setText("Follow")
        self._btn_auto_center.setCheckable(True)
        self._btn_auto_center.setChecked(False)
        self._btn_auto_center.setToolTip(
            "When enabled, selecting a node recenters the canvas on that node. "
            "Off by default so clicks do not move the viewport."
        )
        self._btn_auto_center.setAccessibleName("Auto-center selected Pipeline Studio node")
        self._btn_auto_center.toggled.connect(self._on_auto_center_toggled)

        self._btn_arrange = QToolButton()
        self._btn_arrange.setText("Arrange")
        self._btn_arrange.setCheckable(True)
        self._btn_arrange.setChecked(True)
        self._btn_arrange.setToolTip(
            "Enable visual layout editing. In Arrange mode, drag cards to reposition "
            "them without changing the scientific pipeline."
        )
        self._btn_arrange.setAccessibleName("Arrange Pipeline Studio cards")
        self._btn_arrange.toggled.connect(self._on_arrange_mode_toggled)

        self._btn_reset_layout = QToolButton()
        self._btn_reset_layout.setText("Reset Layout")
        self._btn_reset_layout.setToolTip(
            "Restore the default Pipeline Studio organization for this recording and view."
        )
        self._btn_reset_layout.setAccessibleName("Reset Pipeline Studio layout")
        self._btn_reset_layout.clicked.connect(self._reset_layout)

        self._btn_edge_labels = QToolButton()
        self._btn_edge_labels.setText("Labels")
        self._btn_edge_labels.setCheckable(True)
        self._btn_edge_labels.setChecked(True)
        self._btn_edge_labels.setToolTip("Show concise labels on important canvas edges.")
        self._btn_edge_labels.setAccessibleName("Show edge labels")
        self._btn_edge_labels.toggled.connect(self._on_edge_labels_toggled)

        self._btn_minimap = QToolButton()
        self._btn_minimap.setText("Minimap")
        self._btn_minimap.setCheckable(True)
        self._btn_minimap.setChecked(True)
        self._btn_minimap.setToolTip("Show the bottom-right canvas overview minimap.")
        self._btn_minimap.setAccessibleName("Show Pipeline Studio minimap")
        self._btn_minimap.toggled.connect(self._set_minimap_visible)

        self._btn_refresh = QToolButton()
        self._btn_refresh.setText("Refresh")
        self._btn_refresh.setToolTip("Refresh Pipeline Studio from current application state.")
        self._btn_refresh.setAccessibleName("Refresh Pipeline Studio")
        self._btn_refresh.clicked.connect(self.refresh)

        canvas_menu = QMenu("Canvas", self)
        self._add_menu_action(
            canvas_menu,
            "Fit to Graph",
            self._btn_fit.click,
            tooltip=self._btn_fit.toolTip(),
        )
        self._act_follow_selection = self._add_check_menu_action(
            canvas_menu,
            "Follow Selection",
            self._btn_auto_center,
            tooltip=self._btn_auto_center.toolTip(),
        )
        canvas_menu.addSeparator()
        self._act_edge_labels = self._add_check_menu_action(
            canvas_menu,
            "Show Flow Labels",
            self._btn_edge_labels,
            tooltip=self._btn_edge_labels.toolTip(),
        )
        self._act_minimap = self._add_check_menu_action(
            canvas_menu,
            "Show Minimap",
            self._btn_minimap,
            tooltip=self._btn_minimap.toolTip(),
        )
        canvas_menu.addSeparator()
        self._add_menu_action(
            canvas_menu,
            "Refresh from App State",
            self._btn_refresh.click,
            tooltip=self._btn_refresh.toolTip(),
        )
        self._btn_canvas_menu = self._toolbar_menu_button(
            "Canvas",
            "Canvas display options: fit, follow selection, labels, minimap, and refresh.",
            "Pipeline Studio canvas options",
            canvas_menu,
        )
        toolbar.addWidget(self._toolbar_group("View", self._btn_canvas_menu))

        layout_menu = QMenu("Layout", self)
        self._act_arrange_cards = self._add_check_menu_action(
            layout_menu,
            "Arrange Cards",
            self._btn_arrange,
            tooltip=self._btn_arrange.toolTip(),
        )
        self._add_menu_action(
            layout_menu,
            "Reset Organization",
            self._btn_reset_layout.click,
            tooltip=self._btn_reset_layout.toolTip(),
        )
        self._btn_layout_menu = self._toolbar_menu_button(
            "Layout",
            "Layout options for arranging or restoring the visual organization.",
            "Pipeline Studio layout options",
            layout_menu,
        )
        toolbar.addWidget(self._toolbar_group("Organize", self._btn_layout_menu))

        self._btn_attention = QToolButton()
        self._btn_attention.setText("Issues")
        self._btn_attention.setCheckable(True)
        self._btn_attention.setToolTip(
            "Dim current/complete workflow items so warnings, stale results, and blocked steps stand out."
        )
        self._btn_attention.setAccessibleName("Focus Pipeline Studio issues")
        self._btn_attention.toggled.connect(self._set_attention_focus)

        self._btn_next_issue = QToolButton()
        self._btn_next_issue.setText("Next Issue")
        self._btn_next_issue.setToolTip(
            "Jump to the next Pipeline Studio node that needs attention (Ctrl+J)."
        )
        self._btn_next_issue.setAccessibleName("Jump to next Pipeline Studio issue")
        self._btn_next_issue.clicked.connect(self._select_next_attention_node)

        self._issue_combo = QComboBox()
        self._issue_combo.setMinimumWidth(150)
        self._issue_combo.setMaximumWidth(240)
        self._issue_combo.setToolTip("Select a Pipeline Studio issue to jump directly to it.")
        self._issue_combo.setAccessibleName("Pipeline Studio issue selector")
        self._issue_combo.currentIndexChanged.connect(self._select_attention_node_from_combo)
        toolbar.addWidget(
            self._toolbar_group(
                "Issues",
                self._btn_attention,
                self._btn_next_issue,
                self._issue_combo,
            )
        )

        self._btn_copy_graph = QToolButton()
        self._btn_copy_graph.setText("Copy Graph")
        self._btn_copy_graph.setToolTip(
            "Copy the full Pipeline Studio status as JSON (Ctrl+Shift+C)."
        )
        self._btn_copy_graph.setAccessibleName("Copy graph status")
        self._btn_copy_graph.clicked.connect(self._copy_graph_status)

        self._btn_save_graph_json = QToolButton()
        self._btn_save_graph_json.setText("Save JSON")
        self._btn_save_graph_json.setToolTip(
            "Save the full Pipeline Studio status as a JSON file."
        )
        self._btn_save_graph_json.setAccessibleName("Save graph status JSON")
        self._btn_save_graph_json.clicked.connect(self._save_graph_status_dialog)

        self._btn_copy_image = QToolButton()
        self._btn_copy_image.setText("Copy Image")
        self._btn_copy_image.setToolTip(
            "Copy the visible Pipeline Studio graph as a raster image."
        )
        self._btn_copy_image.setAccessibleName("Copy pipeline graph image")
        self._btn_copy_image.clicked.connect(self._copy_graph_image)

        self._btn_save_image = QToolButton()
        self._btn_save_image.setText("Save Image")
        self._btn_save_image.setToolTip(
            "Save the current Pipeline Studio graph as a PNG or SVG image."
        )
        self._btn_save_image.setAccessibleName("Save pipeline graph image")
        self._btn_save_image.clicked.connect(self._save_graph_image_dialog)

        self._btn_save_snapshot = QToolButton()
        self._btn_save_snapshot.setText("Save Snapshot")
        self._btn_save_snapshot.setToolTip(
            "Save the Pipeline Studio graph as PNG or SVG plus a matching JSON status sidecar."
        )
        self._btn_save_snapshot.setAccessibleName("Save pipeline graph snapshot")
        self._btn_save_snapshot.clicked.connect(self._save_graph_snapshot_dialog)

        share_menu = QMenu("Share", self)
        self._add_menu_action(
            share_menu,
            "Copy Graph JSON",
            self._btn_copy_graph.click,
            tooltip=self._btn_copy_graph.toolTip(),
        )
        self._add_menu_action(
            share_menu,
            "Save Graph JSON...",
            self._btn_save_graph_json.click,
            tooltip=self._btn_save_graph_json.toolTip(),
        )
        share_menu.addSeparator()
        self._add_menu_action(
            share_menu,
            "Copy Image",
            self._btn_copy_image.click,
            tooltip=self._btn_copy_image.toolTip(),
        )
        self._add_menu_action(
            share_menu,
            "Save Image...",
            self._btn_save_image.click,
            tooltip=self._btn_save_image.toolTip(),
        )
        self._add_menu_action(
            share_menu,
            "Save Snapshot...",
            self._btn_save_snapshot.click,
            tooltip=self._btn_save_snapshot.toolTip(),
        )
        self._btn_share_menu = self._toolbar_menu_button(
            "Share",
            "Copy or save Pipeline Studio graph status and images.",
            "Pipeline Studio share and export options",
            share_menu,
        )

        self._btn_next = QPushButton("Next Step")
        self._btn_next.setMinimumWidth(132)
        self._btn_next.setToolTip("Run or open the next actionable pipeline step (Ctrl+Enter).")
        self._btn_next.setAccessibleName("Run next needed pipeline step")
        self._btn_next.clicked.connect(self._run_next_needed_step)
        self._btn_next.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._btn_next.customContextMenuRequested.connect(self._show_next_step_menu)
        toolbar.addWidget(self._toolbar_group("Action", self._btn_next))
        toolbar.addWidget(self._toolbar_group("Output", self._btn_share_menu))

        self._search = QLineEdit()
        self._search.setPlaceholderText("signal, stage, flow, status, warning")
        self._search.setToolTip(
            "Search pipeline nodes and flows by signal, stage, port, status, or warning (Ctrl+F)."
        )
        self._search.setAccessibleName("Search Pipeline Studio")
        self._search.returnPressed.connect(self._search_next)
        self._btn_search_prev = QToolButton()
        self._btn_search_prev.setText("Prev")
        self._btn_search_prev.setEnabled(False)
        self._btn_search_prev.setToolTip("Jump to the previous search match.")
        self._btn_search_prev.setAccessibleName("Previous search result")
        self._btn_search_prev.clicked.connect(self._search_previous)
        self._btn_search_next = QToolButton()
        self._btn_search_next.setText("Next")
        self._btn_search_next.setEnabled(False)
        self._btn_search_next.setToolTip("Jump to the next search match.")
        self._btn_search_next.setAccessibleName("Next search result")
        self._btn_search_next.clicked.connect(self._search_next)
        toolbar.addWidget(
            self._toolbar_group(
                "Search",
                self._search,
                self._btn_search_prev,
                self._btn_search_next,
                stretch_last=False,
            ),
            stretch=1,
        )
        self._search.textChanged.connect(self._apply_search_highlights)
        if self._embedded:
            self._configure_embedded_toolbar()
        outer.addLayout(toolbar)

        self._guided_progress_frame = QFrame()
        self._guided_progress_frame.setFrameShape(QFrame.Shape.StyledPanel)
        self._guided_progress_frame.setStyleSheet(
            "QFrame { background: #263442; border: 1px solid #41627f; border-radius: 6px; }"
            "QLabel { background: transparent; border: none; }"
            "QProgressBar { border: 1px solid #55728c; border-radius: 4px; text-align: center; }"
            "QProgressBar::chunk { background: #4a9eff; }"
        )
        guided_layout = QHBoxLayout(self._guided_progress_frame)
        guided_layout.setContentsMargins(10, 7, 10, 7)
        guided_layout.setSpacing(10)
        guided_title = QLabel("First Study Walkthrough")
        guided_title.setStyleSheet("font-weight: 700; color: #e8f3ff;")
        guided_layout.addWidget(guided_title)
        self._guided_progress = QProgressBar()
        self._guided_progress.setRange(0, 1)
        self._guided_progress.setValue(0)
        self._guided_progress.setMinimumWidth(150)
        self._guided_progress.setMaximumWidth(220)
        self._guided_progress.setAccessibleName("First study walkthrough progress")
        guided_layout.addWidget(self._guided_progress)
        self._guided_progress_summary = QLabel()
        self._guided_progress_summary.setWordWrap(True)
        self._guided_progress_summary.setStyleSheet("color: #d7e9f8;")
        self._guided_progress_summary.setAccessibleName(
            "Current first study walkthrough step"
        )
        guided_layout.addWidget(self._guided_progress_summary, stretch=1)
        outer.addWidget(self._guided_progress_frame)

        self._status_legend = QLabel(_status_legend_html())
        self._status_legend.setTextFormat(Qt.TextFormat.RichText)
        self._status_legend.setWordWrap(True)
        self._status_legend.setToolTip(_status_legend_tooltip())
        self._status_legend.setStyleSheet("color: #b8b8b8;")
        outer.addWidget(self._status_legend)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter = self._splitter
        splitter.splitterMoved.connect(lambda *_args: self._save_splitter_sizes())
        self._scene = QGraphicsScene(self)
        self._view = PipelineCanvasView(self._scene)
        self._view.setAccessibleName("Pipeline Studio canvas")
        self._view.setAccessibleDescription(
            "Visual workflow map. Use arrow keys to move between nodes and Enter to open the selected node owner."
        )
        self._view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self._view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self._view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self._view.fit_requested.connect(self._fit_view)
        self._view.selection_navigation_requested.connect(self._navigate_selection)
        self._view.view_changed.connect(self._on_canvas_view_changed)

        canvas_panel = QFrame()
        canvas_panel.setFrameShape(QFrame.Shape.NoFrame)
        canvas_layout = QGridLayout(canvas_panel)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self._view, 0, 0)
        self._minimap = PipelineMiniMapView(self._scene, self._view)
        self._minimap.setToolTip(
            "Pipeline overview. The blue rectangle shows the area currently visible in the canvas."
        )
        self._minimap.setVisible(self._btn_minimap.isChecked())
        canvas_layout.addWidget(
            self._minimap,
            0,
            0,
            alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom,
        )
        splitter.addWidget(canvas_panel)

        inspector = self._build_inspector()
        splitter.addWidget(inspector)
        splitter.setSizes([780, 340])
        outer.addWidget(splitter, stretch=1)

        self._status = QLabel("")
        self._status.setStyleSheet("color: #9aa0a6;")
        outer.addWidget(self._status)

    def _configure_embedded_toolbar(self) -> None:
        """Keep the docked toolbar usable in narrow main-window layouts."""

        self._mode_combo.setMaximumWidth(92)
        self._mode_combo.setToolTip(
            "Switch view mode. The dock uses compact toolbar labels; open the full "
            "Pipeline Studio dialog for the expanded toolbar."
        )
        self._scope_combo.setMaximumWidth(112)
        self._scope_combo.setToolTip(
            "Choose active pipeline only or include available unused items."
        )
        compact_buttons = (
            (self._btn_canvas_menu, "View"),
            (self._btn_layout_menu, "Layout"),
            (self._btn_attention, "Focus"),
            (self._btn_next_issue, "Issue"),
            (self._btn_share_menu, "Share"),
            (self._btn_search_prev, "<"),
            (self._btn_search_next, ">"),
        )
        for button, text in compact_buttons:
            button.setText(text)
            button.setMinimumWidth(46)
            button.setMaximumWidth(58)
        self._btn_next.setText("Next")
        self._btn_next.setMinimumWidth(64)
        self._btn_next.setMaximumWidth(78)
        self._issue_combo.setVisible(False)
        self._search.setMaximumWidth(150)

    def _build_inspector(self) -> QWidget:
        panel = QFrame()
        panel.setFrameShape(QFrame.Shape.StyledPanel)
        panel.setMinimumWidth(300)
        panel.setMaximumWidth(420)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        self._inspector_title = QLabel("Select a node")
        title_font = self._inspector_title.font()
        title_font.setPointSize(12)
        title_font.setBold(True)
        self._inspector_title.setFont(title_font)
        layout.addWidget(self._inspector_title)

        self._inspector_status = QLabel("")
        self._inspector_status.setWordWrap(True)
        layout.addWidget(self._inspector_status)

        self._inspector_details = QTextEdit()
        self._inspector_details.setReadOnly(True)
        self._inspector_details.setFrameShape(QFrame.Shape.NoFrame)
        self._inspector_details.setStyleSheet(
            "QTextEdit { background: transparent; color: #d7d7d7; }"
        )
        layout.addWidget(self._inspector_details, stretch=1)

        self._btn_configure = QPushButton("Configure...")
        self._btn_configure.setAccessibleName("Open selected node owner")
        self._btn_configure.clicked.connect(self._configure_selected_node)
        layout.addWidget(self._btn_configure)

        self._secondary_actions_frame = QFrame()
        self._secondary_actions_frame.setFrameShape(QFrame.Shape.NoFrame)
        self._secondary_actions_layout = QGridLayout(self._secondary_actions_frame)
        self._secondary_actions_layout.setContentsMargins(0, 0, 0, 0)
        self._secondary_actions_layout.setSpacing(6)
        self._secondary_action_buttons: list[QPushButton] = []
        for index in range(4):
            button = QPushButton("")
            button.setAccessibleName(f"Pipeline Studio secondary action {index + 1}")
            button.clicked.connect(
                lambda _checked=False, button_index=index: (
                    self._run_secondary_owner_action(button_index)
                )
            )
            self._secondary_actions_layout.addWidget(button, index // 2, index % 2)
            self._secondary_action_buttons.append(button)
        self._secondary_actions_frame.setVisible(False)
        layout.addWidget(self._secondary_actions_frame)

        self._btn_copy_next_step = QPushButton("Copy Next Step Preview")
        self._btn_copy_next_step.setAccessibleName("Copy selected next step preview")
        self._btn_copy_next_step.clicked.connect(self._copy_selected_next_step_preview)
        self._btn_copy_next_step.setVisible(False)
        layout.addWidget(self._btn_copy_next_step)

        self._btn_start_workflow = QPushButton("Start Workflow Template")
        self._btn_start_workflow.setAccessibleName("Start selected workflow template")
        self._btn_start_workflow.clicked.connect(self._start_selected_workflow_preset)
        self._btn_start_workflow.setVisible(False)
        layout.addWidget(self._btn_start_workflow)

        workflow_template_row = QHBoxLayout()
        workflow_template_row.setSpacing(6)
        self._workflow_template_combo_label = QLabel("Template:")
        workflow_template_row.addWidget(self._workflow_template_combo_label)
        self._workflow_template_combo = QComboBox()
        self._workflow_template_combo.setAccessibleName("Select workflow template")
        self._workflow_template_combo.setToolTip(
            "Jump to a workflow template in Advanced view without changing analysis state."
        )
        self._workflow_template_combo.currentIndexChanged[int].connect(
            self._select_workflow_template_from_combo
        )
        workflow_template_row.addWidget(self._workflow_template_combo, stretch=1)
        layout.addLayout(workflow_template_row)
        self._workflow_template_combo_label.setVisible(False)
        self._workflow_template_combo.setVisible(False)

        self._btn_apply_workflow = QPushButton("Apply Workflow Plan")
        self._btn_apply_workflow.setAccessibleName("Apply selected workflow template plan")
        self._btn_apply_workflow.clicked.connect(self._apply_selected_workflow_preset)
        self._btn_apply_workflow.setVisible(False)
        layout.addWidget(self._btn_apply_workflow)

        self._btn_copy_workflow_plan = QPushButton("Copy Workflow Plan")
        self._btn_copy_workflow_plan.setAccessibleName("Copy selected workflow plan")
        self._btn_copy_workflow_plan.clicked.connect(self._copy_selected_workflow_plan)
        self._btn_copy_workflow_plan.setVisible(False)
        layout.addWidget(self._btn_copy_workflow_plan)

        boundary_nav = QHBoxLayout()
        boundary_nav.setSpacing(6)
        self._btn_workflow_segments = QPushButton("Segments")
        self._btn_workflow_segments.setAccessibleName("Open workflow segment boundary owner")
        self._btn_workflow_segments.clicked.connect(
            lambda: self._open_workflow_boundary_owner("segments")
        )
        self._btn_workflow_segments.setVisible(False)
        boundary_nav.addWidget(self._btn_workflow_segments)
        self._btn_workflow_metadata = QPushButton("Metadata")
        self._btn_workflow_metadata.setAccessibleName("Open workflow metadata boundary owner")
        self._btn_workflow_metadata.clicked.connect(
            lambda: self._open_workflow_boundary_owner("study_settings")
        )
        self._btn_workflow_metadata.setVisible(False)
        boundary_nav.addWidget(self._btn_workflow_metadata)
        layout.addLayout(boundary_nav)

        edge_nav = QHBoxLayout()
        edge_nav.setSpacing(6)
        self._btn_edge_source = QPushButton("Source")
        self._btn_edge_source.setAccessibleName("Select source node for selected flow")
        self._btn_edge_source.clicked.connect(self._select_selected_edge_source)
        edge_nav.addWidget(self._btn_edge_source)
        self._btn_edge_target = QPushButton("Target")
        self._btn_edge_target.setAccessibleName("Select target node for selected flow")
        self._btn_edge_target.clicked.connect(self._select_selected_edge_target)
        edge_nav.addWidget(self._btn_edge_target)
        layout.addLayout(edge_nav)

        lane_nav = QHBoxLayout()
        lane_nav.setSpacing(6)
        self._btn_lane_up = QPushButton("Move Lane Up")
        self._btn_lane_up.setAccessibleName("Move selected signal lane up")
        self._btn_lane_up.setToolTip(
            "Move the selected signal lane upward for this Pipeline Studio session (Alt+Up)."
        )
        self._btn_lane_up.clicked.connect(lambda: self._move_selected_lane(-1))
        lane_nav.addWidget(self._btn_lane_up)
        self._btn_lane_down = QPushButton("Move Lane Down")
        self._btn_lane_down.setAccessibleName("Move selected signal lane down")
        self._btn_lane_down.setToolTip(
            "Move the selected signal lane downward for this Pipeline Studio session (Alt+Down)."
        )
        self._btn_lane_down.clicked.connect(lambda: self._move_selected_lane(1))
        lane_nav.addWidget(self._btn_lane_down)
        layout.addLayout(lane_nav)

        self._btn_lane_reset = QPushButton("Reset Lane Order")
        self._btn_lane_reset.setAccessibleName("Reset Pipeline Studio signal lane order")
        self._btn_lane_reset.setToolTip("Restore the natural signal lane order.")
        self._btn_lane_reset.clicked.connect(self._reset_lane_order)
        layout.addWidget(self._btn_lane_reset)

        profile_row = QHBoxLayout()
        profile_row.setSpacing(6)
        self._profile_combo_label = QLabel("Detection Profile:")
        profile_row.addWidget(self._profile_combo_label)
        self._profile_combo = QComboBox()
        self._profile_combo.setAccessibleName("Assign detection profile to selected signal")
        self._profile_combo.setToolTip(
            "Assign a detection profile to the selected signal through the same validated path as drag/drop."
        )
        self._profile_combo.currentIndexChanged.connect(self._assign_profile_from_combo)
        profile_row.addWidget(self._profile_combo, stretch=1)
        layout.addLayout(profile_row)

        tier1_preset_row = QHBoxLayout()
        tier1_preset_row.setSpacing(6)
        self._tier1_preset_combo_label = QLabel("Tier 1 Preset:")
        tier1_preset_row.addWidget(self._tier1_preset_combo_label)
        self._tier1_preset_combo = QComboBox()
        self._tier1_preset_combo.setAccessibleName("Apply Tier 1 preset")
        self._tier1_preset_combo.setToolTip(
            "Choose a compatible Tier 1 preset for the selected raw channel or recording defaults."
        )
        tier1_preset_row.addWidget(self._tier1_preset_combo, stretch=1)
        layout.addLayout(tier1_preset_row)

        self._btn_apply_tier1_preset = QPushButton("Apply Tier 1 Preset")
        self._btn_apply_tier1_preset.setAccessibleName("Apply selected Tier 1 preset")
        self._btn_apply_tier1_preset.clicked.connect(self._apply_tier1_preset_from_inspector)
        layout.addWidget(self._btn_apply_tier1_preset)

        self._btn_copy_status = QPushButton("Copy Node Status")
        self._btn_copy_status.setToolTip("Copy the selected node status as JSON (Ctrl+C).")
        self._btn_copy_status.setAccessibleName("Copy selected node status")
        self._btn_copy_status.clicked.connect(self._copy_selected_node_status)
        layout.addWidget(self._btn_copy_status)
        return panel

    def _rebuild_scene(self) -> None:
        previous_viewport_suspend = self._suspend_viewport_persistence
        self._suspend_viewport_persistence = True
        self._scene.clear()
        self._node_items.clear()
        self._edge_items.clear()
        self._edge_label_items.clear()
        if self._graph is None:
            self._refresh_guided_progress()
            self._suspend_viewport_persistence = previous_viewport_suspend
            return

        positions = self._layout_positions(self._graph)
        for edge in self._graph.edges:
            source_node = self._graph.node_by_id(edge.source_id)
            target_node = self._graph.node_by_id(edge.target_id)
            if _node_canvas_hidden(source_node) or _node_canvas_hidden(target_node):
                continue
            source_pos = positions.get(edge.source_id)
            target_pos = positions.get(edge.target_id)
            if source_pos is None or target_pos is None:
                continue
            path, start, end = _edge_path_between_node_positions(source_pos, target_pos)
            item = PipelineEdgeItem(
                path,
                edge,
                self._select_edge,
                self._select_node,
                self._select_node,
                self._copy_edge_status_by_key,
            )
            item.setZValue(-10)
            item.setData(0, "pipeline_edge")
            item.setData(1, edge.source_id)
            item.setData(2, edge.target_id)
            item.setData(3, edge.edge_type)
            item.setData(4, edge.compatibility)
            item.setPen(_edge_pen(edge.edge_type, compatibility=edge.compatibility, highlighted=False))
            edge_tooltip = _edge_tooltip(edge)
            item.setToolTip(edge_tooltip)
            self._scene.addItem(item)
            edge_key = _edge_key(edge)
            self._edge_items[edge_key] = item
            label_text = _visible_edge_label(edge)
            if self._btn_edge_labels.isChecked() and label_text:
                label = PipelineEdgeLabelItem(
                    label_text,
                    edge_type=edge.edge_type,
                    compatibility=edge.compatibility,
                    tooltip=edge_tooltip,
                )
                label.setZValue(-5)
                label.setData(2, edge.source_id)
                label.setData(3, edge.target_id)
                label.setData(4, edge.edge_type)
                label.setData(5, edge.compatibility)
                label.selected.connect(self._select_edge)
                label.source_requested.connect(self._select_node)
                label.target_requested.connect(self._select_node)
                label.copy_requested.connect(self._copy_edge_status_by_key)
                label_rect = label.boundingRect()
                label.setPos(_edge_label_position(edge, start, end, label_rect))
                self._scene.addItem(label)
                self._edge_label_items[edge_key] = label

        for node in self._graph.nodes:
            if _node_canvas_hidden(node):
                continue
            node_item = PipelineNodeItem(node)
            node_item.set_workflow_apply_available(
                _workflow_plan_apply_enabled(node, self._workflow_plan_payload(node))
            )
            node_item.setPos(positions[node.id])
            node_item.selected.connect(self._select_node)
            node_item.configure_requested.connect(self.configure_requested)
            node_item.copy_requested.connect(self._copy_node_status)
            node_item.profile_drop_requested.connect(self._assign_detection_profile_from_canvas)
            node_item.signal_drop_requested.connect(self._set_signal_selected_from_canvas)
            node_item.tier1_preset_drop_requested.connect(self._apply_tier1_preset_from_canvas)
            node_item.workflow_apply_requested.connect(self._apply_workflow_preset_from_node_item)
            node_item.node_position_changed.connect(self._on_node_position_changed)
            node_item.node_moved.connect(self._store_node_position)
            node_item.set_arrange_mode(self._btn_arrange.isChecked())
            self._scene.addItem(node_item)
            self._node_items[node.id] = node_item

        self._apply_search_highlights(update_status=False)
        self._scene.setSceneRect(self._scene.itemsBoundingRect().adjusted(-28, -28, 28, 28))
        viewport_states = dict(self._viewport_states)
        previous_suspend = self._suspend_viewport_persistence
        self._suspend_viewport_persistence = True
        try:
            self._fit_view(persist=False)
            self._viewport_states = viewport_states
            self._restore_viewport_state()
        finally:
            self._suspend_viewport_persistence = previous_suspend
        self._refresh_next_button()
        self._refresh_attention_button()
        self._refresh_guided_progress()
        self._update_status_summary()
        self._suspend_viewport_persistence = previous_viewport_suspend

    def _rebuild_canvas_only(self) -> None:
        selected_node_id = self._selected_node_id
        selected_edge_key = self._selected_edge_key
        self._rebuild_scene()
        if selected_node_id and self._graph and self._graph.node_by_id(selected_node_id):
            self._select_node(selected_node_id)
        elif selected_edge_key and self._edge_by_key(selected_edge_key) is not None:
            source_id, target_id, edge_type = selected_edge_key
            self._select_edge(source_id, target_id, edge_type)

    def _layout_positions(self, graph: PipelineGraph) -> dict[str, QPointF]:
        positions: dict[str, QPointF] = {}
        if graph.mode == "beginner":
            for col, node in enumerate(graph.nodes):
                positions[node.id] = QPointF(col * (_NODE_WIDTH + _COLUMN_GAP), 0)
        else:
            self._sync_lane_order(graph)
            for fallback_col, node in enumerate(graph.nodes):
                col = _ADVANCED_COLUMNS.get(node.stage_type, fallback_col)
                row = _advanced_row_for_node(node, self._lane_order)
                positions[node.id] = QPointF(
                    col * (_NODE_WIDTH + _COLUMN_GAP),
                    row * (_NODE_HEIGHT + _ROW_GAP),
                )
        for node_id, position in _stored_node_positions_for_graph(self._state, graph).items():
            if node_id in positions:
                positions[node_id] = position
        visible_ids = [
            node.id
            for node in graph.nodes
            if node.id in positions and not _node_canvas_hidden(node)
        ]
        return _resolve_node_position_collisions(positions, visible_ids)

    def _sync_lane_order(self, graph: PipelineGraph) -> None:
        lanes = _reorderable_signal_lanes(graph)
        if not lanes:
            self._lane_order = []
            return
        if not self._lane_order:
            self._lane_order = _stored_lane_order_for_graph(self._state, graph)
        ordered = [lane for lane in self._lane_order if lane in lanes]
        ordered.extend(lane for lane in lanes if lane not in ordered)
        self._lane_order = ordered

    def _selected_signal_lane(self) -> str | None:
        node = self._selected_node()
        if node is None or not node.lane.startswith("signal:"):
            return None
        if node.stage_type == "signal_lane_summary":
            return None
        return node.lane if node.lane in self._lane_order else None

    def _update_lane_buttons(self, node: PipelineNode | None) -> None:
        lane = node.lane if node is not None and node.lane.startswith("signal:") else None
        natural_order = (
            _reorderable_signal_lanes(self._graph) if self._graph is not None else []
        )
        custom_order = bool(natural_order and self._lane_order != natural_order)
        enabled = bool(
            self._graph is not None
            and self._graph.mode == "advanced"
            and lane
            and lane in self._lane_order
            and node is not None
            and node.stage_type != "signal_lane_summary"
        )
        index = self._lane_order.index(lane) if enabled and lane is not None else -1
        self._btn_lane_up.setEnabled(enabled and index > 0)
        self._btn_lane_down.setEnabled(enabled and 0 <= index < len(self._lane_order) - 1)
        if enabled and lane is not None:
            title = _lane_display_title(self._graph, lane)
            self._btn_lane_up.setToolTip(f"Move signal lane '{title}' upward (Alt+Up).")
            self._btn_lane_down.setToolTip(f"Move signal lane '{title}' downward (Alt+Down).")
        else:
            self._btn_lane_up.setToolTip(
                "Select a signal lane in Advanced view to move it upward (Alt+Up)."
            )
            self._btn_lane_down.setToolTip(
                "Select a signal lane in Advanced view to move it downward (Alt+Down)."
            )
        self._btn_lane_reset.setEnabled(
            bool(
                self._graph is not None
                and self._graph.mode == "advanced"
                and custom_order
            )
        )
        self._btn_lane_reset.setToolTip(
            "Restore the natural signal lane order for this recording."
            if custom_order
            else "Signal lanes are already in the natural order."
        )

    def _move_selected_lane(self, delta: int) -> None:
        lane = self._selected_signal_lane()
        if lane is None:
            self._status.setText("Select a signal lane in Advanced view before moving lanes.")
            self._update_lane_buttons(None)
            return
        index = self._lane_order.index(lane)
        target = index + delta
        if target < 0 or target >= len(self._lane_order):
            self._update_lane_buttons(self._selected_node())
            return
        self._lane_order[index], self._lane_order[target] = (
            self._lane_order[target],
            self._lane_order[index],
        )
        self._store_lane_order()
        title = _lane_display_title(self._graph, lane)
        selected_node_id = self._selected_node_id
        self._rebuild_canvas_only()
        if selected_node_id:
            self._select_node(selected_node_id)
        self._status.setText(f"Moved signal lane '{title}' for this Pipeline Studio session.")

    def _store_lane_order(self) -> None:
        if self._graph is None:
            return
        _store_lane_order_for_graph(self._state, self._graph, self._lane_order)
        self._save_ui_preference(
            "lane_signal_order_json",
            _encode_lane_order_json(
                getattr(self._state, _LANE_SIGNAL_ORDER_ATTR, None)
            ),
        )

    def _reset_lane_order(self) -> None:
        if self._graph is None or self._graph.mode != "advanced":
            self._status.setText("Lane order reset is available in Advanced view.")
            self._update_lane_buttons(self._selected_node())
            return
        natural_order = _reorderable_signal_lanes(self._graph)
        if not natural_order or self._lane_order == natural_order:
            self._status.setText("Signal lanes are already in the natural order.")
            self._update_lane_buttons(self._selected_node())
            return
        self._lane_order = list(natural_order)
        _clear_lane_order_for_graph(self._state, self._graph)
        self._save_ui_preference(
            "lane_signal_order_json",
            _encode_lane_order_json(
                getattr(self._state, _LANE_SIGNAL_ORDER_ATTR, None)
            ),
        )
        selected_node_id = self._selected_node_id
        self._rebuild_canvas_only()
        if selected_node_id:
            self._select_node(selected_node_id)
        self._status.setText("Reset Pipeline Studio signal lane order.")

    def _store_node_position(self, node_id: str, position: QPointF) -> None:
        if self._graph is None or not node_id:
            return
        requested_position = QPointF(position)
        position = self._non_overlapping_node_position(node_id, position)
        node_item = self._node_items.get(node_id)
        if node_item is not None and node_item.pos() != position:
            node_item.setPos(position)
        self._refresh_connected_edge_geometry(node_id)
        _store_node_position_for_graph(self._state, self._graph, node_id, position)
        self._save_ui_preference(
            "node_positions_json",
            _encode_node_positions_json(
                getattr(self._state, _NODE_POSITIONS_ATTR, None)
            ),
        )
        self._update_minimap()
        if position != requested_position:
            self._status.setText(
                "Saved custom Pipeline Studio layout and separated overlapping cards."
            )
        else:
            self._status.setText("Saved custom Pipeline Studio layout.")

    def _non_overlapping_node_position(self, node_id: str, position: QPointF) -> QPointF:
        if self._graph is None or node_id not in self._node_items:
            return QPointF(position)
        positions = {
            item_id: QPointF(item.pos())
            for item_id, item in self._node_items.items()
        }
        positions[node_id] = QPointF(position)
        ordered_ids = [item_id for item_id in positions if item_id != node_id]
        ordered_ids.append(node_id)
        resolved = _resolve_node_position_collisions(positions, ordered_ids)
        return QPointF(resolved.get(node_id, QPointF(position)))

    def _on_node_position_changed(self, node_id: str, _position: QPointF) -> None:
        self._refresh_connected_edge_geometry(node_id)
        self._update_minimap()

    def _refresh_connected_edge_geometry(self, node_id: str | None = None) -> None:
        if self._graph is None:
            return
        for edge in self._graph.edges:
            if node_id and node_id not in {edge.source_id, edge.target_id}:
                continue
            edge_key = _edge_key(edge)
            edge_item = self._edge_items.get(edge_key)
            source_item = self._node_items.get(edge.source_id)
            target_item = self._node_items.get(edge.target_id)
            if edge_item is None or source_item is None or target_item is None:
                continue
            path, start, end = _edge_path_between_node_positions(
                QPointF(source_item.pos()),
                QPointF(target_item.pos()),
            )
            edge_item.setPath(path)
            label = self._edge_label_items.get(edge_key)
            if label is not None:
                label_rect = label.boundingRect()
                label.setPos(_edge_label_position(edge, start, end, label_rect))

    def _reset_layout(self) -> None:
        if self._graph is None:
            self._status.setText("No Pipeline Studio graph is loaded.")
            return
        had_node_positions = _clear_node_positions_for_graph(self._state, self._graph)
        had_lane_order = _clear_lane_order_for_graph(self._state, self._graph)
        self._lane_order = []
        self._save_ui_preference(
            "node_positions_json",
            _encode_node_positions_json(
                getattr(self._state, _NODE_POSITIONS_ATTR, None)
            ),
        )
        self._save_ui_preference(
            "lane_signal_order_json",
            _encode_lane_order_json(
                getattr(self._state, _LANE_SIGNAL_ORDER_ATTR, None)
            ),
        )
        selected_node_id = self._selected_node_id
        self._rebuild_canvas_only()
        if selected_node_id:
            self._select_node(selected_node_id)
        if had_node_positions or had_lane_order:
            self._status.setText("Reset Pipeline Studio layout to the default organization.")
        else:
            self._status.setText("Pipeline Studio layout is already at the default organization.")

    def _update_profile_combo(self, node: PipelineNode | None) -> None:
        target_signal = _node_profile_drop_target(node) if node is not None else ""
        profiles = _profile_names_from_state(self._state)
        self._profile_combo.blockSignals(True)
        self._profile_combo.clear()
        self._profile_combo.setProperty("target_signal", target_signal)
        if not target_signal:
            self._profile_combo.addItem("Select a signal", "")
            self._profile_combo.setEnabled(False)
            self._profile_combo_label.setEnabled(False)
            self._profile_combo.blockSignals(False)
            return
        if not profiles:
            self._profile_combo.addItem("No profiles available", "")
            self._profile_combo.setEnabled(False)
            self._profile_combo_label.setEnabled(False)
            self._profile_combo.blockSignals(False)
            return

        current = _current_profile_for_signal(self._state, target_signal)
        if current not in profiles:
            self._profile_combo.addItem("Unassigned", "")
        for profile_name in profiles:
            self._profile_combo.addItem(profile_name, profile_name)
        index = self._profile_combo.findData(current)
        if index >= 0:
            self._profile_combo.setCurrentIndex(index)
        self._profile_combo.setEnabled(True)
        self._profile_combo_label.setEnabled(True)
        self._profile_combo.setToolTip(
            f"Assign a detection profile to {target_signal}. "
            "Changes use the same validated path as profile drag/drop."
        )
        self._profile_combo.blockSignals(False)

    def _assign_profile_from_combo(self, _index: int) -> None:
        target_signal = str(self._profile_combo.property("target_signal") or "")
        profile_name = str(self._profile_combo.currentData() or "")
        if not target_signal or not profile_name:
            return
        if _current_profile_for_signal(self._state, target_signal) == profile_name:
            return
        self._assign_detection_profile_from_canvas(profile_name, target_signal)

    def _update_tier1_preset_controls(self, node: PipelineNode | None) -> None:
        target_signal = (
            _node_tier1_preset_drop_target(node) if node is not None else None
        )
        self._tier1_preset_combo.blockSignals(True)
        self._tier1_preset_combo.clear()
        self._tier1_preset_combo.setProperty("target_signal", target_signal or "")
        categories = _tier1_preset_categories_for_node(self._graph, node)
        presets = iter_tier1_presets(categories)
        if target_signal is None or not presets:
            self._tier1_preset_combo.addItem("Select Tier 1 or raw channel", "")
            self._tier1_preset_combo.setEnabled(False)
            self._tier1_preset_combo_label.setEnabled(False)
            self._btn_apply_tier1_preset.setEnabled(False)
            self._btn_apply_tier1_preset.setToolTip(
                "Select a Tier 1 node or raw channel in Advanced view."
            )
            self._tier1_preset_combo.blockSignals(False)
            return
        for preset in presets:
            label = preset.title + (" (experimental)" if preset.experimental else "")
            self._tier1_preset_combo.addItem(label, preset.preset_id)
        if node is not None and node.stage_type == "tier1_preset":
            preset_id = str(node.metadata.get("tier1_preset", ""))
            index = self._tier1_preset_combo.findData(preset_id)
            if index >= 0:
                self._tier1_preset_combo.setCurrentIndex(index)
        self._tier1_preset_combo.setEnabled(True)
        self._tier1_preset_combo_label.setEnabled(True)
        self._btn_apply_tier1_preset.setEnabled(True)
        target_label = target_signal or "the current recording defaults"
        self._tier1_preset_combo.setToolTip(
            f"Choose a compatible Tier 1 preset for {target_label}."
        )
        self._btn_apply_tier1_preset.setToolTip(
            f"Apply the selected Tier 1 preset to {target_label}. "
            "This updates the existing Tier1Config and clears stale downstream state."
        )
        self._tier1_preset_combo.blockSignals(False)

    def _apply_tier1_preset_from_inspector(self) -> None:
        preset_id = str(self._tier1_preset_combo.currentData() or "")
        target_signal = str(self._tier1_preset_combo.property("target_signal") or "")
        if not preset_id:
            return
        self._apply_tier1_preset_from_canvas(preset_id, target_signal)

    def _update_workflow_preset_controls(self, node: PipelineNode | None) -> None:
        action = _node_workflow_start_action(node)
        action_supported = action in _SUPPORTED_OWNER_ACTIONS
        enabled = bool(action) and action_supported
        visible = node is not None and node.stage_type == "workflow_preset"
        plan = self._workflow_plan_payload(node)
        apply_enabled = _workflow_plan_apply_enabled(node, plan)
        boundary_actions = _workflow_boundary_actions(plan)
        self._btn_start_workflow.setVisible(visible)
        self._btn_start_workflow.setEnabled(enabled)
        self._btn_apply_workflow.setVisible(visible)
        self._btn_apply_workflow.setEnabled(apply_enabled)
        self._btn_copy_workflow_plan.setVisible(visible)
        self._btn_copy_workflow_plan.setEnabled(bool(plan))
        self._update_workflow_template_combo(node)
        self._btn_workflow_segments.setVisible(visible and "segments" in boundary_actions)
        self._btn_workflow_segments.setEnabled("segments" in _SUPPORTED_OWNER_ACTIONS)
        self._btn_workflow_metadata.setVisible(
            visible and "study_settings" in boundary_actions
        )
        self._btn_workflow_metadata.setEnabled("study_settings" in _SUPPORTED_OWNER_ACTIONS)
        if action and not action_supported:
            self._btn_start_workflow.setToolTip(
                f"Cannot start this workflow template: owner action {action!r} is not registered."
            )
        elif enabled and node is not None:
            self._btn_start_workflow.setToolTip(
                f"Start '{node.title}' by opening {_button_text_for_action(action)}. "
                "This uses the existing owner dialog and does not bypass validation."
            )
        elif visible and node is not None and _workflow_start_blocked_message(node):
            self._btn_start_workflow.setToolTip(_workflow_start_blocked_message(node))
        else:
            self._btn_start_workflow.setToolTip(
                "Select an applicable workflow template to start from the existing owner dialog."
            )
        if apply_enabled and node is not None:
            self._btn_apply_workflow.setToolTip(
                f"Preview and apply the safe setup plan for '{node.title}'. "
                "This can select matching signals, fill missing Default profile assignments, "
                "reset export metric filters to all metrics, and apply a compatible Tier 1 "
                "preset. It does not run analysis stages."
            )
        elif visible and plan and not bool(plan.get("ok", False)):
            self._btn_apply_workflow.setToolTip(
                f"Cannot apply this workflow template: {plan.get('message', 'plan preview failed')}"
            )
        elif visible:
            self._btn_apply_workflow.setToolTip(
                "This workflow template is guidance-only or not applicable; use Start Workflow Template."
            )
        else:
            self._btn_apply_workflow.setToolTip(
                "Select an applicable workflow template to preview setup changes."
            )
        self._btn_workflow_segments.setToolTip(
            "Open the existing Segments owner for the workflow plan's manual segment boundary. "
            "Templates do not infer protocol timing, marker source, or overlap intent."
        )
        self._btn_workflow_metadata.setToolTip(
            "Open Study Settings for the workflow plan's manual metadata boundary. "
            "Templates do not fabricate dataset, license, author, task, or provenance values."
        )
        self._btn_copy_workflow_plan.setToolTip(
            "Copy this workflow template plan as readable text for notes, methods discussion, "
            "or support. Use Copy Node Status for the machine-readable JSON."
        )

    def _update_workflow_template_combo(self, node: PipelineNode | None) -> None:
        catalog = _workflow_template_catalog_from_graph(self._graph)
        visible = node is not None and node.stage_type == "workflow_preset" and bool(catalog)
        self._workflow_template_combo_label.setVisible(visible)
        self._workflow_template_combo.setVisible(visible)
        self._workflow_template_combo.blockSignals(True)
        self._workflow_template_combo.setProperty("updating", True)
        try:
            self._workflow_template_combo.clear()
            recommended_preset = (
                str(self._graph.metadata.get("recommended_workflow_preset", "") or "")
                if self._graph is not None
                else ""
            )
            for item in catalog:
                preset_id = str(item.get("preset", "") or "")
                title = str(item.get("title", "") or preset_id or "Workflow")
                applicable = bool(item.get("applicable", False))
                marker = ""
                if preset_id == recommended_preset:
                    marker = "recommended"
                label = f"{title} ({'applicable' if applicable else 'not applicable'})"
                if marker:
                    label += f" - {marker}"
                self._workflow_template_combo.addItem(label, preset_id)
                item_index = self._workflow_template_combo.count() - 1
                self._workflow_template_combo.setItemData(
                    item_index,
                    _workflow_template_item_tooltip(item),
                    Qt.ItemDataRole.ToolTipRole,
                )
            selected = str(node.metadata.get("workflow_preset", "") if node and node.metadata else "")
            index = self._workflow_template_combo.findData(selected)
            if index >= 0:
                self._workflow_template_combo.setCurrentIndex(index)
            elif self._workflow_template_combo.count():
                self._workflow_template_combo.setCurrentIndex(0)
        finally:
            self._workflow_template_combo.setProperty("updating", False)
            self._workflow_template_combo.blockSignals(False)
        selected_tooltip = str(
            self._workflow_template_combo.itemData(
                self._workflow_template_combo.currentIndex(),
                Qt.ItemDataRole.ToolTipRole,
            )
            or ""
        )
        base_tooltip = (
            "Choose a workflow template to inspect in Advanced view. "
            "This is navigation only; use Apply Workflow Plan for previewed setup changes."
        )
        self._workflow_template_combo.setToolTip(
            base_tooltip + ("\n\n" + selected_tooltip if selected_tooltip else "")
        )

    def _select_workflow_template_from_combo(self, index: int) -> None:
        if self._workflow_template_combo.property("updating"):
            return
        preset_id = str(self._workflow_template_combo.itemData(index) or "").strip()
        if not preset_id:
            return
        selected_tooltip = str(
            self._workflow_template_combo.itemData(index, Qt.ItemDataRole.ToolTipRole)
            or ""
        )
        if selected_tooltip:
            self._workflow_template_combo.setToolTip(selected_tooltip)
        target_id = f"workflow_preset:{preset_id}"
        if str(self._scope_combo.currentData() or "") != "all_available":
            scope_index = self._scope_combo.findData("all_available")
            if scope_index >= 0:
                self._scope_combo.setCurrentIndex(scope_index)
        if str(self._mode_combo.currentData() or "") != "advanced":
            advanced_index = self._mode_combo.findData("advanced")
            if advanced_index >= 0:
                self._mode_combo.setCurrentIndex(advanced_index)
        target = self._graph.node_by_id(target_id) if self._graph is not None else None
        if target is None:
            self._status.setText(f"Workflow template node {preset_id!r} is not available.")
            return
        self._select_node(target_id)
        self._status.setText(f"Selected workflow template: {target.title}.")

    def _open_workflow_boundary_owner(self, action: str) -> None:
        if action not in _SUPPORTED_OWNER_ACTIONS:
            self._status.setText(f"Workflow boundary action {action!r} is not registered.")
            return
        label = _button_text_for_action(action)
        self._status.setText(f"Opening workflow manual boundary: {label}.")
        self.configure_requested.emit(action)

    def _copy_selected_workflow_plan(self) -> None:
        if self._graph is None or not self._selected_node_id:
            return
        node = self._graph.node_by_id(self._selected_node_id)
        plan = self._workflow_plan_payload(node)
        if not plan:
            self._status.setText("No workflow plan is available for the selected node.")
            return
        text = _workflow_plan_text(plan)
        if not _set_clipboard_text(text):
            self._status.setText("Could not access the system clipboard. Try again.")
            return
        title = str(plan.get("preset_title", "workflow"))
        self._status.setText(f"Copied workflow plan for {title}.")

    def _start_selected_workflow_preset(self) -> None:
        if self._graph is None or not self._selected_node_id:
            return
        node = self._graph.node_by_id(self._selected_node_id)
        action = _node_workflow_start_action(node)
        if not action or node is None:
            blocked = _workflow_start_blocked_message(node)
            self._status.setText(
                blocked or "Select an applicable workflow template first."
            )
            return
        if action not in _SUPPORTED_OWNER_ACTIONS:
            self._status.setText(
                f"Cannot start workflow template: owner action {action!r} is not registered."
            )
            return
        self._status.setText(
            f"Starting workflow template '{node.title}' with {_button_text_for_action(action)}."
        )
        self.configure_requested.emit(action)

    def _apply_selected_workflow_preset(self) -> None:
        if self._graph is None or not self._selected_node_id:
            return
        node = self._graph.node_by_id(self._selected_node_id)
        plan = self._workflow_plan_payload(node)
        if node is None or not _workflow_plan_apply_enabled(node, plan):
            self._status.setText(
                str(
                    plan.get("message")
                    or "Select an applicable workflow template with a direct setup plan first."
                )
            )
            return
        preset_id = str(node.metadata.get("workflow_preset", "") if node.metadata else "")
        preview = preview_workflow_preset_application(
            self._state,
            preset_id,
            matched_signals=_metadata_tuple(node, "matched_signals"),
            matched_tier1_categories=_metadata_tuple(node, "matched_tier1_categories"),
            available_signals=self._signal_selection_inventory_scope(),
        )
        if not preview.ok:
            self._status.setText(preview.message)
            if self.isVisible():
                QToolTip.showText(QCursor.pos(), preview.message, self, QRectF().toRect(), 4500)
            return
        preview_lines = list(preview.details.get("preview_lines", ()))
        warnings = list(preview.details.get("warnings", ()))
        message_lines = preview_lines[:]
        if warnings:
            message_lines.append("")
            message_lines.append("Warnings:")
            message_lines.extend(f"- {warning}" for warning in warnings)
        message_lines.append("")
        message_lines.append("No detection, QC, segment computation, or export will be run.")
        response = QMessageBox.question(
            self,
            "Apply Workflow Plan",
            "\n".join(message_lines),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if response != QMessageBox.StandardButton.Yes:
            self._status.setText("Workflow template setup was cancelled.")
            return

        result = apply_workflow_preset(
            self._state,
            preset_id,
            matched_signals=_metadata_tuple(node, "matched_signals"),
            matched_tier1_categories=_metadata_tuple(node, "matched_tier1_categories"),
            available_signals=self._signal_selection_inventory_scope(),
            main_window=self._owner_window(),
        )
        if result.changed or bool(result.details.get("rolled_back")):
            self.refresh()
            self.signal_selection_changed.emit(
                tuple(result.details.get("selected_signals", ()))
            )
        self._status.setText(result.message)
        if self.isVisible():
            QToolTip.showText(QCursor.pos(), result.message, self, QRectF().toRect(), 5000)

    def _apply_workflow_preset_from_node_item(self, node_id: str) -> None:
        self._select_node(node_id)
        self._apply_selected_workflow_preset()

    def _select_node(self, node_id: str | None, *, center: bool | None = None) -> None:
        if self._graph is None:
            return
        self._selected_node_id = node_id
        self._selected_edge_key = None
        for item_id, item in self._node_items.items():
            item.set_selected_visual(item_id == node_id)
        self._refresh_flow_highlights(node_id=node_id)
        node = self._graph.node_by_id(node_id) if node_id else None
        self._populate_inspector(node)
        self._update_status_summary()
        self._sync_issue_combo_selection()
        selected_item = self._node_items.get(node_id or "")
        if selected_item is not None and self._should_center_selection(center):
            self._view.centerOn(selected_item)

    def _should_center_selection(self, center: bool | None) -> bool:
        if center is not None:
            return bool(center)
        button = getattr(self, "_btn_auto_center", None)
        return bool(button is not None and button.isChecked())

    def _select_edge(self, source_id: str, target_id: str, edge_type: str) -> None:
        if self._graph is None:
            return
        edge = self._edge_by_key((source_id, target_id, edge_type))
        if edge is None:
            return
        self._selected_node_id = None
        self._selected_edge_key = _edge_key(edge)
        for item in self._node_items.values():
            item.set_selected_visual(False)
        self._refresh_flow_highlights(edge_key=self._selected_edge_key)
        self._populate_edge_inspector(edge)
        self._update_status_summary()
        self._sync_issue_combo_selection()

    def _selected_node(self) -> PipelineNode | None:
        if self._graph is None or not self._selected_node_id:
            return None
        return self._graph.node_by_id(self._selected_node_id)

    def _selected_edge(self) -> PipelineEdge | None:
        if self._graph is None or self._selected_edge_key is None:
            return None
        return self._edge_by_key(self._selected_edge_key)

    def _edge_by_key(self, key: tuple[str, str, str]) -> PipelineEdge | None:
        if self._graph is None:
            return None
        for edge in self._graph.edges:
            if _edge_key(edge) == key:
                return edge
        return None

    def _replacement_node_id(self, previous: PipelineNode | None) -> str | None:
        if self._graph is None or previous is None:
            return None
        if self._graph.node_by_id(previous.id) is not None:
            return previous.id
        if self._graph.mode == "advanced":
            mapped = _BEGINNER_TO_ADVANCED_FALLBACKS.get(previous.id)
            if mapped and self._graph.node_by_id(mapped) is not None:
                return mapped
        else:
            mapped = _ADVANCED_TO_BEGINNER_STAGE_TYPES.get(previous.stage_type)
            if mapped and self._graph.node_by_id(mapped) is not None:
                return mapped
        return self._first_node_id_by_action(previous.owner_action)

    def _first_node_id_by_action(self, action: str | None) -> str | None:
        if self._graph is None or not action:
            return None
        for node in self._graph.nodes:
            if node.lane == "workflow" and node.owner_action == action:
                return node.id
        for node in self._graph.nodes:
            if node.owner_action == action:
                return node.id
        return None

    def _populate_inspector(self, node: PipelineNode | None) -> None:
        if node is None:
            self._inspector_title.setText("Select a node")
            self._inspector_status.setText("")
            self._inspector_details.setHtml("")
            self._btn_configure.setEnabled(False)
            self._btn_configure.setToolTip("Select a Pipeline Studio node first.")
            self._update_secondary_action_buttons(None)
            self._update_next_step_preview_control(None)
            self._update_workflow_preset_controls(None)
            self._set_edge_nav_enabled(False)
            self._update_lane_buttons(None)
            self._update_profile_combo(None)
            self._update_tier1_preset_controls(None)
            self._btn_copy_status.setEnabled(False)
            self._btn_copy_status.setText("Copy Node Status")
            return

        status = _STATUS_LABELS.get(node.status, node.status)
        color = _STATUS_COLORS.get(node.status, QColor("#8a8a8a")).name()
        self._inspector_title.setText(node.title)
        self._inspector_status.setText(
            f"<span style='color:{color}; font-weight:bold'>{status}</span><br>{node.subtitle}"
        )
        self._inspector_details.setHtml(
            _inspector_html(
                node,
                self._graph,
                include_issue_list=self._btn_attention.isChecked(),
                workflow_plan_lines=self._workflow_plan_lines(node),
                next_step_reason=(
                    _next_step_reason(node)
                    if (next_node := self._next_needed_node()) is not None
                    and next_node.id == node.id
                    else ""
                ),
            )
        )
        self._btn_configure.setEnabled(_owner_action_supported(node.owner_action))
        self._btn_configure.setText(_button_text_for_action(node.owner_action))
        self._btn_configure.setToolTip(_configure_button_tooltip(node.owner_action))
        self._update_secondary_action_buttons(node)
        self._update_next_step_preview_control(node)
        self._update_workflow_preset_controls(node)
        self._set_edge_nav_enabled(False)
        self._update_lane_buttons(node)
        self._update_profile_combo(node)
        self._update_tier1_preset_controls(node)
        self._btn_copy_status.setEnabled(True)
        self._btn_copy_status.setText("Copy Node Status")

    def _populate_edge_inspector(self, edge: PipelineEdge) -> None:
        source = self._graph.node_by_id(edge.source_id) if self._graph else None
        target = self._graph.node_by_id(edge.target_id) if self._graph else None
        self._inspector_title.setText(
            f"Flow: {_node_title_or_id(source, edge.source_id)} -> "
            f"{_node_title_or_id(target, edge.target_id)}"
        )
        accent = _edge_label_color(edge.edge_type).name()
        self._inspector_status.setText(
            f"<span style='color:{accent}; font-weight:bold'>{edge.edge_type}</span><br>"
            f"{_edge_relation_text(edge)}"
        )
        self._inspector_details.setHtml(_edge_inspector_html(edge, source, target))
        self._btn_configure.setEnabled(False)
        self._btn_configure.setText("Select Node to Configure")
        self._btn_configure.setToolTip(
            "This flow edge is informational. Press Enter to select the downstream node, "
            "or use arrow keys to select either endpoint."
        )
        self._update_secondary_action_buttons(None)
        self._update_next_step_preview_control(None)
        self._update_workflow_preset_controls(None)
        self._update_lane_buttons(None)
        self._update_profile_combo(None)
        self._update_tier1_preset_controls(None)
        self._set_edge_nav_enabled(
            True,
            source_title=_node_title_or_id(source, edge.source_id),
            target_title=_node_title_or_id(target, edge.target_id),
        )
        self._btn_copy_status.setEnabled(True)
        self._btn_copy_status.setText("Copy Flow Status")

    def _update_secondary_action_buttons(self, node: PipelineNode | None) -> None:
        actions = []
        if node is not None:
            actions = [
                action
                for action in _node_secondary_owner_actions(node)
                if action != node.owner_action
            ][: len(self._secondary_action_buttons)]
        self._secondary_actions_frame.setVisible(bool(actions))
        for index, button in enumerate(self._secondary_action_buttons):
            action = actions[index] if index < len(actions) else ""
            if not action:
                button.setVisible(False)
                button.setEnabled(False)
                button.setProperty("owner_action", "")
                button.setText("")
                button.setToolTip("")
                continue
            button.setProperty("owner_action", action)
            button.setText(_short_button_text_for_action(action))
            button.setEnabled(_owner_action_supported(action))
            button.setVisible(True)
            button.setAccessibleName(
                f"Pipeline Studio secondary action: {_button_text_for_action(action)}"
            )
            tooltip = _configure_button_tooltip(action)
            if tooltip:
                tooltip += "\n"
            tooltip += "Secondary action for the selected Pipeline Studio node."
            button.setToolTip(tooltip)

    def _run_secondary_owner_action(self, index: int) -> None:
        if index < 0 or index >= len(self._secondary_action_buttons):
            return
        button = self._secondary_action_buttons[index]
        action = str(button.property("owner_action") or "").strip()
        if not _owner_action_supported(action):
            self._status.setText("Secondary action is not available for this node.")
            return
        self._status.setText(f"Opening {_button_text_for_action(action)}...")
        self.configure_requested.emit(action)

    def _update_next_step_preview_control(self, node: PipelineNode | None) -> None:
        next_node = self._next_needed_node()
        visible = (
            node is not None
            and next_node is not None
            and node.id == next_node.id
            and _owner_action_supported(node.owner_action)
        )
        self._btn_copy_next_step.setVisible(visible)
        self._btn_copy_next_step.setEnabled(visible)
        self._btn_copy_next_step.setToolTip(
            "Copy the guided Next Step preview as readable text."
            if visible
            else "Select the current Next Step node to copy its guided preview."
        )

    def _set_edge_nav_enabled(
        self,
        enabled: bool,
        *,
        source_title: str = "source node",
        target_title: str = "target node",
    ) -> None:
        self._btn_edge_source.setEnabled(enabled)
        self._btn_edge_target.setEnabled(enabled)
        self._btn_edge_source.setToolTip(
            f"Select the flow source node: {source_title}."
            if enabled
            else "Select a Pipeline Studio flow first."
        )
        self._btn_edge_target.setToolTip(
            f"Select the flow target node: {target_title}."
            if enabled
            else "Select a Pipeline Studio flow first."
        )

    def _assign_detection_profile_from_canvas(
        self,
        profile_name: str,
        target_signal: str,
    ) -> None:
        owner = self._owner_window()
        recording_ids = None
        if _current_profile_for_signal(self._state, target_signal) != profile_name:
            collect_recording_ids = getattr(
                owner,
                "_collect_detection_invalidation_recording_ids",
                None,
            )
            if callable(collect_recording_ids):
                try:
                    recording_ids = collect_recording_ids()
                except Exception as exc:
                    message = (
                        "Detection profile was not changed because stale "
                        f"detection results could not be scoped for clearing: {exc}"
                    )
                    self._status.setText(message)
                    if self.isVisible():
                        QToolTip.showText(
                            QCursor.pos(),
                            message,
                            self,
                            QRectF().toRect(),
                            4500,
                        )
                    return
        result = assign_detection_profile(
            self._state,
            target_signal,
            profile_name,
            allowed_signals=self._profile_assignment_scope(),
        )
        if result.changed:
            invalidate = getattr(
                owner,
                "_invalidate_detection_outputs_after_profile_change",
                None,
            )
            if callable(invalidate):
                try:
                    invalidate(recording_ids=recording_ids)
                except Exception as exc:
                    result = PipelineStudioActionResult(
                        False,
                        (
                            f"{result.message} However, stale detection outputs "
                            f"could not be cleared: {exc}"
                        ),
                        changed=True,
                        action=result.action,
                        details=result.details,
                    )
            else:
                result = PipelineStudioActionResult(
                    result.ok,
                    (
                        f"{result.message} Re-run Detection (F5) before trusting "
                        "existing detection, QC, or segment results."
                    ),
                    changed=result.changed,
                    action=result.action,
                    details=result.details,
                )
            self.refresh()
        self._status.setText(result.message)
        if self.isVisible():
            QToolTip.showText(QCursor.pos(), result.message, self, QRectF().toRect(), 3500)

    def _apply_tier1_preset_from_canvas(
        self,
        preset_id: str,
        target_signal: str,
    ) -> None:
        result = apply_tier1_preset(
            self._state,
            preset_id,
            signal_id=target_signal,
            main_window=self._owner_window(),
        )
        if result.changed:
            self.refresh()
        self._status.setText(result.message)
        if self.isVisible():
            QToolTip.showText(QCursor.pos(), result.message, self, QRectF().toRect(), 4500)

    def _owner_window(self) -> Any:
        """Return the nearest parent that owns backend invalidation actions."""

        parent_widget_getter = getattr(self, "parentWidget", None)
        current = parent_widget_getter() if callable(parent_widget_getter) else None
        if current is None:
            parent_getter = getattr(self, "parent", None)
            current = parent_getter() if callable(parent_getter) else None
        while current is not None:
            if any(
                hasattr(current, attr)
                for attr in (
                    "_invalidate_detection_outputs_after_profile_change",
                    "_invalidate_current_tier1_outputs_after_config_change",
                    "_refresh_pipeline_studio",
                )
            ):
                return current
            next_parent_widget_getter = getattr(current, "parentWidget", None)
            next_parent = (
                next_parent_widget_getter()
                if callable(next_parent_widget_getter)
                else None
            )
            if next_parent is None:
                next_parent_getter = getattr(current, "parent", None)
                next_parent = next_parent_getter() if callable(next_parent_getter) else None
            current = next_parent
        return None

    def _set_signal_selected_from_canvas(
        self,
        signal_name: str,
        selected: bool,
    ) -> None:
        result = set_signal_selected(
            self._state,
            signal_name,
            selected,
            available_signals=self._signal_selection_inventory_scope(),
        )
        if result.changed:
            self.refresh()
            self.signal_selection_changed.emit(
                tuple(result.details.get("selected_signals", ()))
            )
        self._status.setText(result.message)
        if self.isVisible():
            QToolTip.showText(QCursor.pos(), result.message, self, QRectF().toRect(), 3500)

    def _profile_assignment_scope(self) -> tuple[str, ...]:
        if self._graph is None:
            return ()
        signals: list[str] = []
        seen: set[str] = set()
        for node in self._graph.nodes:
            if node.stage_type not in {"signal_profile", "signal_selection"}:
                continue
            signal = _node_signal_name(node)
            if signal and signal not in seen:
                seen.add(signal)
                signals.append(signal)
        return tuple(signals)

    def _signal_selection_inventory_scope(self) -> tuple[str, ...]:
        state_inventory = getattr(self._state, "all_study_signals", None)
        if state_inventory:
            return tuple(str(item) for item in state_inventory if str(item))
        if self._graph is None:
            return ()
        signals: list[str] = []
        seen: set[str] = set()
        for node in self._graph.nodes:
            if node.stage_type not in {
                "signal_selection",
                "unselected_signal",
                "unselected_signals",
            }:
                continue
            signal = _node_signal_name(node)
            if signal and signal not in seen:
                seen.add(signal)
                signals.append(signal)
        return tuple(signals)

    def _configure_selected_node(self) -> None:
        if self._graph is None:
            return
        if self._selected_edge_key is not None:
            _source_id, target_id, _edge_type = self._selected_edge_key
            if target_id in self._node_items:
                self._select_node(target_id)
            return
        if not self._selected_node_id:
            return
        node = self._graph.node_by_id(self._selected_node_id)
        if node is None or not node.owner_action:
            return
        if not _owner_action_supported(node.owner_action):
            self._status.setText(
                f"Configure is blocked: unsupported owner action {node.owner_action!r}."
            )
            return
        if node is not None and node.owner_action:
            self.configure_requested.emit(node.owner_action)

    def _select_selected_edge_source(self) -> None:
        edge = self._selected_edge()
        if edge is None:
            return
        self._select_node(edge.source_id)

    def _select_selected_edge_target(self) -> None:
        edge = self._selected_edge()
        if edge is None:
            return
        self._select_node(edge.target_id)

    def _copy_selected_node_status(self) -> None:
        if self._selected_edge_key is not None:
            self._copy_selected_edge_status()
            return
        self._copy_node_status(self._selected_node_id)

    def _copy_selected_next_step_preview(self) -> None:
        if self._graph is None or not self._selected_node_id:
            return
        node = self._graph.node_by_id(self._selected_node_id)
        next_node = self._next_needed_node()
        if (
            node is None
            or next_node is None
            or node.id != next_node.id
            or not _owner_action_supported(node.owner_action)
        ):
            self._status.setText("Select the current Next Step node to copy its preview.")
            return
        self._copy_next_step_preview_for_node(node)

    def _copy_current_next_step_preview(self) -> None:
        node = self._next_needed_node()
        if node is None or not _owner_action_supported(node.owner_action):
            self._status.setText("No copyable Next Step preview is currently available.")
            return
        self._copy_next_step_preview_for_node(node)

    def _select_current_next_step(self) -> None:
        node = self._next_needed_node()
        if node is None:
            self._status.setText("No actionable Next Step is currently available.")
            return
        self._select_node(node.id)
        self._status.setText(f"Selected Next Step: {node.title}.")

    def _copy_next_step_preview_for_node(self, node: PipelineNode) -> None:
        if self._graph is None:
            return
        text = _next_action_preview_text(self._graph, node)
        if not _set_clipboard_text(text):
            self._status.setText("Could not access the system clipboard. Try again.")
            return
        self._status.setText(f"Copied Next Step preview for {node.title}.")

    def _show_next_step_menu(self, position: Any) -> None:
        menu = QMenu(self)
        select_action = menu.addAction("Select Next Step Node")
        copy_action = menu.addAction("Copy Next Step Preview")
        if select_action is None or copy_action is None:
            return
        node = self._next_needed_node()
        has_next = node is not None
        select_action.setEnabled(has_next)
        copy_action.setEnabled(has_next and _owner_action_supported(node.owner_action))
        triggered = menu.exec(self._btn_next.mapToGlobal(position))
        if triggered == select_action:
            self._select_current_next_step()
        elif triggered == copy_action:
            self._copy_current_next_step_preview()

    def _copy_selected_edge_status(self) -> None:
        edge = self._selected_edge()
        if edge is None:
            return
        self._copy_edge_status(edge)

    def _copy_edge_status_by_key(self, source_id: str, target_id: str, edge_type: str) -> None:
        edge = self._edge_by_key((source_id, target_id, edge_type))
        if edge is None:
            return
        self._select_edge(source_id, target_id, edge_type)
        self._copy_edge_status(edge)

    def _copy_edge_status(self, edge: PipelineEdge) -> None:
        text = json.dumps(_edge_status_payload(edge, self._graph), indent=2, ensure_ascii=False)
        if not _set_clipboard_text(text):
            self._status.setText("Could not access the system clipboard. Try again.")
            return
        self._status.setText(
            f"Copied Pipeline Studio flow from {edge.source_id} to {edge.target_id}."
        )

    def _copy_node_status(self, node_id: str | None) -> None:
        if self._graph is None:
            return
        target_id = node_id or self._selected_node_id
        if not target_id:
            return
        node = self._graph.node_by_id(target_id)
        if node is None:
            return
        self._select_node(node.id)
        payload = self._node_status_payload(node)
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if not _set_clipboard_text(text):
            self._status.setText("Could not access the system clipboard. Try again.")
            return
        self._status.setText(f"Copied Pipeline Studio status for {node.title}.")

    def _copy_graph_status(self) -> None:
        if self._graph is None:
            return
        payload = self._graph_status_payload()
        text = json.dumps(payload, indent=2, ensure_ascii=False)
        if not _set_clipboard_text(text):
            self._status.setText("Could not access the system clipboard. Try again.")
            return
        self._status.setText(
            f"Copied Pipeline Studio graph status with {len(self._graph.nodes)} node(s)."
        )

    def _copy_graph_image(self) -> None:
        image = self._render_graph_image()
        if image.isNull():
            self._status.setText("Pipeline Studio graph image was empty.")
            return
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        clipboard.setImage(image)
        self._status.setText(
            f"Copied Pipeline Studio graph image ({image.width()} x {image.height()} px)."
        )

    def _save_graph_image_dialog(self) -> None:
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Pipeline Studio Image",
            "pipeline_studio.png",
            "PNG image (*.png);;SVG vector image (*.svg)",
        )
        if not path:
            return
        self.save_graph_visual(
            _normalise_visual_export_path(path, _selected_filter, default_suffix=".png")
        )

    def _save_graph_status_dialog(self) -> None:
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Pipeline Studio Status",
            "pipeline_studio.json",
            "JSON file (*.json)",
        )
        if not path:
            return
        if not str(path).lower().endswith(".json"):
            path = str(path) + ".json"
        self.save_graph_status(path)

    def _save_graph_snapshot_dialog(self) -> None:
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Pipeline Studio Snapshot",
            "pipeline_studio.png",
            "PNG image (*.png);;SVG vector image (*.svg)",
        )
        if not path:
            return
        self.save_graph_snapshot(
            _normalise_visual_export_path(path, _selected_filter, default_suffix=".png")
        )

    def save_graph_visual(self, path: str) -> bool:
        if str(path).lower().endswith(".svg"):
            return self.save_graph_svg(path)
        return self.save_graph_image(path)

    def save_graph_image(self, path: str) -> bool:
        image = self._render_graph_image()
        if image.isNull():
            self._status.setText("Pipeline Studio graph image was empty.")
            return False
        ok = bool(image.save(path))
        if ok:
            self._status.setText(f"Saved Pipeline Studio graph image: {path}")
        else:
            self._status.setText(f"Could not save Pipeline Studio graph image: {path}")
        return ok

    def save_graph_svg(self, path: str, *, max_side_px: int = 4096) -> bool:
        geometry = self._graph_render_geometry(max_side_px=max_side_px)
        if geometry is None:
            self._status.setText("Pipeline Studio graph SVG was empty.")
            return False
        rect, output_width, output_height = geometry
        generator = QSvgGenerator()
        generator.setFileName(str(path))
        generator.setTitle("Pipeline Studio graph")
        generator.setDescription(
            "Explanatory Pipeline Studio workflow snapshot. "
            "Authoritative analysis truth remains in export/provenance artifacts."
        )
        generator.setSize(QSize(output_width, output_height))
        generator.setViewBox(QRect(0, 0, output_width, output_height))
        painter = QPainter(generator)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.fillRect(QRectF(0, 0, output_width, output_height), QColor("#202020"))
            self._scene.render(
                painter,
                QRectF(0, 0, output_width, output_height),
                rect,
            )
        finally:
            painter.end()
        ok = Path(path).exists() and Path(path).stat().st_size > 0
        if ok:
            self._status.setText(f"Saved Pipeline Studio graph SVG: {path}")
        else:
            self._status.setText(f"Could not save Pipeline Studio graph SVG: {path}")
        return ok

    def save_graph_status(
        self,
        path: str,
        *,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        if self._graph is None:
            return False
        payload = self._graph_status_payload()
        if extra_metadata:
            metadata = dict(payload.get("metadata", {}))
            metadata.update(extra_metadata)
            payload["metadata"] = metadata
        try:
            Path(path).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as exc:
            self._status.setText(f"Could not save Pipeline Studio graph status: {exc}")
            return False
        self._status.setText(f"Saved Pipeline Studio graph status: {path}")
        return True

    def save_graph_snapshot(self, image_path: str) -> bool:
        image_target = Path(image_path)
        status_target = image_target.with_suffix(".json")
        image_ok = self.save_graph_visual(str(image_target))
        if not image_ok:
            return False
        status_ok = self.save_graph_status(
            str(status_target),
            extra_metadata={
                "snapshot_image": str(image_target),
                "snapshot_format": image_target.suffix.lower().lstrip(".") or "png",
                "snapshot_status_json": str(status_target),
            },
        )
        if status_ok:
            self._status.setText(
                "Saved Pipeline Studio snapshot: "
                f"{image_target} and {status_target.name}"
            )
        return status_ok

    def _graph_status_payload(self) -> dict[str, Any]:
        if self._graph is None:
            return {}
        payload = _graph_status_payload(
            self._graph,
            selected_node_id=self._selected_node_id,
            selected_edge=self._selected_edge(),
            next_node=self._next_needed_node(),
            running_node=self._running_node(),
        )
        metadata = dict(payload.get("metadata", {}))
        metadata["visual_lane_order"] = list(self._lane_order)
        metadata["visual_lane_signal_order"] = _lane_signal_order(
            self._graph,
            self._lane_order,
        )
        metadata["visual_lane_order_custom"] = (
            self._lane_order != _reorderable_signal_lanes(self._graph)
        )
        node_positions = _stored_node_positions_for_graph(self._state, self._graph)
        metadata["visual_node_positions"] = {
            node_id: [position.x(), position.y()]
            for node_id, position in node_positions.items()
        }
        metadata["visual_node_position_count"] = len(node_positions)
        metadata["visual_layout_custom"] = bool(
            metadata["visual_lane_order_custom"] or node_positions
        )
        payload["metadata"] = metadata
        workflow_plans = {
            node.id: plan
            for node in self._graph.nodes
            if (plan := self._workflow_plan_payload(node))
        }
        if workflow_plans:
            payload["workflow_plan_previews"] = workflow_plans
            if payload.get("selected_node_id") in workflow_plans:
                selected_node = self._graph.node_by_id(payload["selected_node_id"])
                selected = dict(payload.get("selected_node") or {})
                selected_plan = workflow_plans[payload["selected_node_id"]]
                selected["workflow_plan_preview"] = selected_plan
                selected["workflow_direct_apply"] = _workflow_plan_apply_enabled(
                    selected_node,
                    selected_plan,
                )
                payload["selected_node"] = selected
            nodes = []
            for node_payload in payload.get("nodes", []):
                node_id = node_payload.get("id")
                if node_id in workflow_plans:
                    node = self._graph.node_by_id(str(node_id))
                    plan = workflow_plans[node_id]
                    node_payload = dict(node_payload)
                    node_payload["workflow_plan_preview"] = plan
                    node_payload["workflow_direct_apply"] = _workflow_plan_apply_enabled(
                        node,
                        plan,
                    )
                nodes.append(node_payload)
            payload["nodes"] = nodes
        return payload

    def _node_status_payload(self, node: PipelineNode) -> dict[str, Any]:
        payload = _node_status_payload_with_next_preview(
            node,
            self._graph,
            next_node=self._next_needed_node(),
        )
        plan = self._workflow_plan_payload(node)
        if plan:
            payload["workflow_plan_preview"] = plan
            payload["workflow_direct_apply"] = _workflow_plan_apply_enabled(node, plan)
        return payload

    def _workflow_plan_lines(self, node: PipelineNode | None) -> tuple[str, ...]:
        payload = self._workflow_plan_payload(node)
        if not payload:
            return ()
        lines = list(payload.get("preview_lines", ()))
        warnings = list(payload.get("warnings", ()))
        if warnings:
            lines.append("Warnings:")
            lines.extend(warnings)
        return tuple(lines)

    def _workflow_plan_payload(self, node: PipelineNode | None) -> dict[str, Any]:
        if node is None or node.stage_type != "workflow_preset":
            return {}
        preset_id = str(node.metadata.get("workflow_preset", "") if node.metadata else "")
        if not preset_id:
            return {}
        result = preview_workflow_preset_application(
            self._state,
            preset_id,
            matched_signals=_metadata_tuple(node, "matched_signals"),
            matched_tier1_categories=_metadata_tuple(node, "matched_tier1_categories"),
            available_signals=self._signal_selection_inventory_scope(),
        )
        details = dict(result.details)
        return {
            "ok": result.ok,
            "message": result.message,
            "preset": details.get("preset", preset_id),
            "preset_title": details.get("preset_title", node.title),
            "direct_apply": bool(details.get("direct_apply", False)),
            "operation_count": len(tuple(details.get("operations", ()))),
            "operations": [dict(item) for item in tuple(details.get("operations", ()))],
            "preview_lines": list(details.get("preview_lines", ())),
            "warnings": list(details.get("warnings", ())),
            "manual_next_steps": list(details.get("manual_next_steps", ())),
            "manual_boundaries": [
                dict(item) for item in tuple(details.get("manual_boundaries", ()))
            ],
            "execution_policy": dict(details.get("execution_policy", {}) or {}),
            "runbook": [
                _workflow_runbook_payload(item)
                for item in tuple(details.get("runbook", ()))
                if isinstance(item, Mapping)
            ],
        }

    def _render_graph_image(self, *, max_side_px: int = 4096) -> QImage:
        geometry = self._graph_render_geometry(max_side_px=max_side_px)
        if geometry is None:
            return QImage()
        rect, image_width, image_height = geometry
        image = QImage(
            image_width,
            image_height,
            QImage.Format.Format_ARGB32_Premultiplied,
        )
        image.fill(QColor("#202020"))
        painter = QPainter(image)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            self._scene.render(
                painter,
                QRectF(0, 0, image_width, image_height),
                rect,
            )
        finally:
            painter.end()
        return image

    def _graph_render_geometry(self, *, max_side_px: int = 4096) -> tuple[QRectF, int, int] | None:
        rect = self._scene.itemsBoundingRect().adjusted(-28, -28, 28, 28)
        if not rect.isValid() or rect.isEmpty():
            return None
        width = max(1.0, rect.width())
        height = max(1.0, rect.height())
        scale = min(1.0, max_side_px / max(width, height))
        output_width = max(1, int(width * scale))
        output_height = max(1, int(height * scale))
        return rect, output_width, output_height

    def _run_next_needed_step(self) -> None:
        node = self._next_needed_node()
        if node is None or not node.owner_action:
            return
        if node.owner_action not in _SUPPORTED_OWNER_ACTIONS:
            self._select_node(node.id)
            self._status.setText(
                "Next Step is blocked: unsupported owner action "
                f"'{node.owner_action}'."
            )
            return
        self._select_node(node.id)
        self.configure_requested.emit(node.owner_action)

    def _running_node(self) -> PipelineNode | None:
        if self._graph is None:
            return None
        return self._graph.running_node()

    def _next_needed_node(self) -> PipelineNode | None:
        if self._graph is None:
            return None
        return self._graph.next_action_node()

    def _refresh_next_button(self) -> None:
        running = self._running_node()
        if running is not None:
            self._set_next_needed_visual(None)
            self._btn_next.setEnabled(False)
            self._btn_next.setText("Busy" if self._embedded else "Operation Running")
            running_lines = [
                f"{running.title}: {_STATUS_LABELS.get(running.status, running.status)}",
                running.subtitle,
            ]
            running_lines.extend(f"Warning: {warning}" for warning in running.warnings[:3])
            hidden = len(running.warnings) - 3
            if hidden > 0:
                running_lines.append(f"+{hidden} more warning(s)")
            running_lines.append("Ctrl+Enter is disabled while an operation is running.")
            self._btn_next.setToolTip("\n".join(line for line in running_lines if line))
            return
        node = self._next_needed_node()
        if node is None:
            self._set_next_needed_visual(None)
            self._btn_next.setEnabled(False)
            self._btn_next.setText("Current" if self._embedded else "Pipeline Current")
            self._btn_next.setToolTip(
                "No incomplete workflow step is currently actionable. Ctrl+Enter has no action."
            )
            return
        self._set_next_needed_visual(node.id)
        supported = node.owner_action in _SUPPORTED_OWNER_ACTIONS
        self._btn_next.setEnabled(supported)
        if self._embedded:
            self._btn_next.setText("Next" if supported else "N/A")
        else:
            self._btn_next.setText(
                "Next: " + _short_button_text_for_action(node.owner_action)
                if supported
                else "Next Unsupported"
            )
        self._btn_next.setToolTip(_next_button_tooltip(node))

    def _refresh_guided_progress(self) -> None:
        frame = getattr(self, "_guided_progress_frame", None)
        if frame is None:
            return
        graph = self._graph
        visible = graph is not None and graph.mode == "beginner"
        frame.setVisible(visible)
        if not visible or graph is None:
            return
        steps = sorted(
            (
                node
                for node in graph.nodes
                if bool(node.metadata.get("guided_first_study", False))
            ),
            key=lambda node: int(node.metadata.get("guided_step", 0) or 0),
        )
        total = len(steps)
        completed = sum(node.status == STATUS_COMPLETE for node in steps)
        self._guided_progress.setRange(0, max(1, total))
        self._guided_progress.setValue(completed)
        self._guided_progress.setFormat(f"{completed}/{total} complete")
        current = graph.running_node() or graph.next_action_node()
        if current is None:
            summary = (
                "All guided checkpoints are current. Use the existing owners to "
                "inspect or repeat any step."
            )
        else:
            step = int(current.metadata.get("guided_step", 0) or 0)
            step_text = f"Step {step} of {total}: " if step else "Next: "
            running = current.status == STATUS_RUNNING
            instruction = (
                "The existing owner is running; validation remains authoritative."
                if running
                else "Choose Next or press Ctrl+Enter to open the existing validated owner."
            )
            summary = f"{step_text}{current.title}. {current.subtitle}. {instruction}"
        self._guided_progress_summary.setText(summary)
        self._guided_progress_summary.setToolTip(summary)

    def _set_next_needed_visual(self, node_id: str | None) -> None:
        for item_id, item in self._node_items.items():
            item.set_next_needed_visual(item_id == node_id)

    def _refresh_attention_button(self) -> None:
        nodes = self._attention_nodes()
        count = len(nodes)
        if self._embedded:
            self._btn_attention.setText("Focus")
        else:
            self._btn_attention.setText(f"Issues ({count})" if count else "Issues")
        self._btn_next_issue.setEnabled(count > 0)
        if self._embedded:
            self._btn_next_issue.setText("Issue" if count else "OK")
        else:
            self._btn_next_issue.setText(f"Next Issue ({count})" if count else "No Issues")
        self._btn_next_issue.setToolTip(
            f"Jump through {count} node(s) with warnings, stale results, blocked steps, "
            "or missing configuration (Ctrl+J)."
            if count
            else "No Pipeline Studio nodes currently need attention. Ctrl+J has no action."
        )
        self._issue_combo.blockSignals(True)
        self._issue_combo.clear()
        if not nodes:
            self._issue_combo.addItem("No issues", None)
            self._issue_combo.setEnabled(False)
        else:
            self._issue_combo.addItem("Jump to issue...", None)
            for index, node in enumerate(nodes, start=1):
                reason = _node_attention_reasons(node)
                reason_text = reason[0].replace("Status: ", "") if reason else node.status
                self._issue_combo.addItem(f"{index}. {node.title} - {reason_text}", node.id)
            self._issue_combo.setEnabled(True)
        self._issue_combo.blockSignals(False)
        self._sync_issue_combo_selection()

    def _set_attention_focus(self, _checked: bool) -> None:
        self._save_ui_preference("issue_focus", bool(self._btn_attention.isChecked()))
        self._refresh_flow_highlights(
            node_id=self._selected_node_id,
            edge_key=self._selected_edge_key,
        )
        if self._selected_node_id:
            self._populate_inspector(self._selected_node())
        elif self._selected_edge_key:
            selected_edge = self._selected_edge()
            if selected_edge is not None:
                self._populate_edge_inspector(selected_edge)
        self._update_status_summary()

    def _attention_nodes(self) -> tuple[PipelineNode, ...]:
        if self._graph is None:
            return ()
        return self._graph.attention_nodes()

    def _select_attention_node_from_combo(self, index: int) -> None:
        node_id = self._issue_combo.itemData(index)
        if isinstance(node_id, str) and node_id:
            self._select_node(node_id, center=True)

    def _sync_issue_combo_selection(self) -> None:
        if not hasattr(self, "_issue_combo"):
            return
        selected_id = self._selected_node_id
        target_index = 0
        if selected_id:
            for index in range(self._issue_combo.count()):
                if self._issue_combo.itemData(index) == selected_id:
                    target_index = index
                    break
        self._issue_combo.blockSignals(True)
        if self._issue_combo.count():
            self._issue_combo.setCurrentIndex(target_index)
        self._issue_combo.blockSignals(False)

    def _select_next_attention_node(self) -> None:
        nodes = self._attention_nodes()
        if not nodes:
            return
        node_ids = [node.id for node in nodes]
        if self._selected_node_id in node_ids:
            index = (node_ids.index(str(self._selected_node_id)) + 1) % len(nodes)
        else:
            index = 0
        node = nodes[index]
        self._select_node(node.id, center=True)
        self._status.setText(f"Issue {index + 1} of {len(nodes)}: {node.title}.")

    def _update_status_summary(self) -> None:
        if self._graph is None:
            self._status.setText("")
            return
        counts = _status_counts(self._graph)
        active_bits: list[str] = []
        for status in (STATUS_RUNNING, STATUS_BLOCKED, STATUS_STALE, STATUS_WARNING, STATUS_READY):
            count = counts.get(status, 0)
            if count:
                active_bits.append(f"{count} {_STATUS_LABELS.get(status, status).lower()}")
        issue_count = len(self._attention_nodes())
        if issue_count:
            active_bits.append(f"{issue_count} issue(s)")
        if self._graph.metadata.get("worker_cancellation_pending"):
            active_bits.append("cancellation pending")
        running = self._running_node()
        next_node = self._next_needed_node()
        if running is not None:
            next_text = f"Running: {running.title}"
        else:
            next_text = (
                f"Next: {_short_button_text_for_action(next_node.owner_action)}"
                if next_node is not None
                else "Pipeline current"
            )
        selected_node = self._selected_node()
        selected_edge = self._selected_edge()
        if selected_node is not None:
            selected_text = f"Selected: {selected_node.title}"
        elif selected_edge is not None:
            selected_text = (
                "Selected flow: "
                f"{selected_edge.source_id} -> {selected_edge.target_id}"
            )
        else:
            selected_text = "Selected: none"
        visible_count = _visible_node_count(self._graph)
        hidden_count = max(0, len(self._graph.nodes) - visible_count)
        summary = f"{visible_count} visible node(s)"
        if hidden_count:
            summary += f" ({hidden_count} hidden implementation node(s))"
        if active_bits:
            summary += " | " + " | ".join(active_bits)
        summary += f" | {selected_text} | {next_text}"
        self._status.setText(summary)

    def _search_next(self) -> None:
        self._search_step(1)

    def _search_previous(self) -> None:
        self._search_step(-1)

    def _search_step(self, direction: int) -> None:
        if self._graph is None:
            return
        query = self._search.text().strip().lower()
        if not query:
            self._apply_search_highlights()
            return
        matches = _search_matches(self._graph, query)
        if matches:
            match_keys = [_search_match_key(kind, item) for kind, item in matches]
            current_key = self._current_search_match_key()
            if current_key in match_keys:
                current = match_keys.index(current_key)
                target_index = (current + direction) % len(matches)
            else:
                target_index = 0 if direction >= 0 else len(matches) - 1
            kind, item = matches[target_index]
            title = self._select_search_match(kind, item)
            self._status.setText(
                f"Search result {target_index + 1} of {len(matches)}: {title}."
            )
            return
        self._status.setText(f"No Pipeline Studio item matched '{query}'.")

    def _current_search_match_key(self) -> tuple[Any, ...] | None:
        if self._selected_node_id:
            return ("node", self._selected_node_id)
        if self._selected_edge_key:
            return ("edge", *self._selected_edge_key)
        return None

    def _select_search_match(self, kind: str, item: PipelineNode | PipelineEdge) -> str:
        if kind == "node" and isinstance(item, PipelineNode):
            self._select_node(item.id, center=True)
            return item.title
        if kind == "edge" and isinstance(item, PipelineEdge):
            self._select_edge(item.source_id, item.target_id, item.edge_type)
            self._center_on_edge(item)
            return _edge_relation_text(item)
        return "unknown match"

    def _center_on_edge(self, edge: PipelineEdge) -> None:
        key = _edge_key(edge)
        for item in self._scene.items():
            if (
                item.data(0) == "pipeline_edge"
                and (
                    str(item.data(1) or ""),
                    str(item.data(2) or ""),
                    str(item.data(3) or ""),
                )
                == key
                and isinstance(item, QGraphicsPathItem)
            ):
                self._view.centerOn(item.path().boundingRect().center())
                return

    def _navigate_selection(self, direction: str) -> None:
        if self._graph is None or not self._node_items:
            return
        if self._selected_edge_key is not None:
            source_id, target_id, _edge_type = self._selected_edge_key
            target_node_id = source_id if direction in {"left", "up"} else target_id
            if target_node_id in self._node_items:
                self._select_node(target_node_id)
            return
        if not self._selected_node_id or self._selected_node_id not in self._node_items:
            self._select_node(self._graph.nodes[0].id)
            return

        current = self._node_items[self._selected_node_id]
        current_center = current.sceneBoundingRect().center()
        candidates: list[tuple[float, float, str]] = []
        for node_id, item in self._node_items.items():
            if node_id == self._selected_node_id:
                continue
            center = item.sceneBoundingRect().center()
            dx = center.x() - current_center.x()
            dy = center.y() - current_center.y()
            if direction == "left" and dx < -1:
                candidates.append((abs(dy), abs(dx), node_id))
            elif direction == "right" and dx > 1:
                candidates.append((abs(dy), abs(dx), node_id))
            elif direction == "up" and dy < -1:
                candidates.append((abs(dx), abs(dy), node_id))
            elif direction == "down" and dy > 1:
                candidates.append((abs(dx), abs(dy), node_id))

        if not candidates:
            return
        _cross_axis_distance, _primary_axis_distance, node_id = min(candidates)
        self._select_node(node_id)

    def _refresh_flow_highlights(
        self,
        *,
        node_id: str | None = None,
        edge_key: tuple[str, str, str] | None = None,
    ) -> None:
        related_node_ids: set[str] = set()
        search_edge_keys = self._matching_edge_keys_for_current_query()
        attention_enabled = getattr(self, "_btn_attention", None) is not None and self._btn_attention.isChecked()
        attention_node_ids = self._attention_node_ids() if attention_enabled else set()
        for item in self._scene.items():
            kind = item.data(0)
            if kind == "pipeline_edge":
                edge_type = str(item.data(3) or "")
                compatibility = str(item.data(4) or "")
                source_id = str(item.data(1) or "")
                target_id = str(item.data(2) or "")
                current_key = (source_id, target_id, edge_type)
                edge_selected = edge_key == current_key
                search_matched = current_key in search_edge_keys
                connected = edge_selected or bool(node_id and node_id in {source_id, target_id})
                if connected:
                    related_node_ids.update({source_id, target_id})
                if isinstance(item, QGraphicsPathItem):
                    item.setPen(
                        _edge_pen(
                            edge_type,
                            compatibility=compatibility,
                            highlighted=connected,
                            search_match=search_matched,
                        )
                    )
                    edge_attended = (
                        compatibility == "compatible_stale"
                        or source_id in attention_node_ids
                        or target_id in attention_node_ids
                    )
                    item.setOpacity(
                        1.0
                        if not attention_enabled or connected or search_matched or edge_attended
                        else 0.18
                    )
                    item.setZValue(-4 if connected else (-6 if search_matched else -10))
            elif kind == "pipeline_edge_label":
                edge_type = str(item.data(4) or "")
                compatibility = str(item.data(5) or "")
                source_id = str(item.data(2) or "")
                target_id = str(item.data(3) or "")
                current_key = (source_id, target_id, edge_type)
                edge_selected = edge_key == current_key
                search_matched = current_key in search_edge_keys
                connected = edge_selected or bool(node_id and node_id in {source_id, target_id})
                if isinstance(item, PipelineEdgeLabelItem):
                    item.set_highlighted(connected)
                    item.set_search_match(search_matched)
                    edge_attended = (
                        compatibility == "compatible_stale"
                        or source_id in attention_node_ids
                        or target_id in attention_node_ids
                    )
                    item.setOpacity(
                        1.0
                        if not attention_enabled or connected or search_matched or edge_attended
                        else 0.28
                    )
                    item.setZValue(-3 if connected else -5)
        related_node_ids.discard(str(node_id or ""))
        for item_id, item in self._node_items.items():
            item.set_flow_related(item_id in related_node_ids)
            attended = item_id in attention_node_ids
            selected = item_id == node_id
            related = item_id in related_node_ids
            item.setOpacity(1.0 if not attention_enabled or attended or selected or related else 0.35)

    def _attention_node_ids(self) -> set[str]:
        if self._graph is None:
            return set()
        return {node.id for node in self._graph.attention_nodes()}

    def _matching_edge_keys_for_current_query(self) -> set[tuple[str, str, str]]:
        if self._graph is None:
            return set()
        query = self._search.text().strip().lower()
        if not query:
            return set()
        return {
            _edge_key(edge)
            for kind, edge in _search_matches(self._graph, query)
            if kind == "edge" and isinstance(edge, PipelineEdge)
        }

    def _apply_search_highlights(self, *_args: Any, update_status: bool = True) -> None:
        if self._graph is None:
            return
        query = self._search.text().strip().lower()
        matches = _search_matches(self._graph, query) if query else []
        matched_node_ids = {
            item.id for kind, item in matches if kind == "node" and isinstance(item, PipelineNode)
        }
        for node in self._graph.nodes:
            item = self._node_items.get(node.id)
            if item is not None:
                item.set_search_match(node.id in matched_node_ids)
        self._refresh_flow_highlights(
            node_id=self._selected_node_id,
            edge_key=self._selected_edge_key,
        )
        count = len(matches)
        self._btn_search_prev.setEnabled(count > 0)
        self._btn_search_next.setEnabled(count > 0)
        if not update_status:
            return
        if not query:
            self._update_status_summary()
        elif count:
            self._status.setText(
                f"Search matched {count} Pipeline Studio item(s). Use Prev/Next or Enter to jump."
            )
        else:
            self._status.setText(f"No Pipeline Studio item matched '{query}'.")

    def _fit_view(self, *, persist: bool = True) -> None:
        rect = self._scene.itemsBoundingRect()
        if rect.isValid() and not rect.isEmpty():
            previous_suspend = self._suspend_viewport_persistence
            self._suspend_viewport_persistence = True
            try:
                self._view.fitInView(
                    rect.adjusted(-20, -20, 20, 20),
                    Qt.AspectRatioMode.KeepAspectRatio,
                )
            finally:
                self._suspend_viewport_persistence = previous_suspend
            if persist:
                self._save_viewport_state()
        self._update_minimap()

    def _update_minimap(self) -> None:
        minimap = getattr(self, "_minimap", None)
        if minimap is not None and not minimap.isHidden():
            minimap.refresh()

    def _set_minimap_visible(self, visible: bool) -> None:
        self._save_ui_preference("minimap", bool(visible))
        minimap = getattr(self, "_minimap", None)
        if minimap is None:
            return
        minimap.setVisible(visible)
        if visible:
            minimap.refresh()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        if (
            event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self._run_next_needed_step()
            return
        if event.key() == Qt.Key.Key_F and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._search.setFocus()
            self._search.selectAll()
            return
        if event.key() == Qt.Key.Key_J and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._select_next_attention_node()
            return
        if event.key() == Qt.Key.Key_0 and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._fit_view()
            return
        if event.key() == Qt.Key.Key_C and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                self._copy_graph_status()
                return
            self._copy_selected_node_status()
            return
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            if event.key() == Qt.Key.Key_Up:
                self._move_selected_lane(-1)
                return
            if event.key() == Qt.Key.Key_Down:
                self._move_selected_lane(1)
                return
        directions = {
            Qt.Key.Key_Left: "left",
            Qt.Key.Key_Right: "right",
            Qt.Key.Key_Up: "up",
            Qt.Key.Key_Down: "down",
        }
        direction = directions.get(event.key())
        if direction:
            self._navigate_selection(direction)
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._configure_selected_node()
            return
        if event.key() == Qt.Key.Key_Escape and self._search.text():
            self._search.clear()
            self._view.setFocus()
            return
        super().keyPressEvent(event)


def _node_tooltip(node: PipelineNode) -> str:
    lines = [
        node.title,
        _STATUS_LABELS.get(node.status, node.status),
        node.subtitle,
    ]
    if node.owner_action:
        lines.append("")
        lines.append(f"Action: {_button_text_for_action(node.owner_action)}")
        hint = _action_hint_for_action(node.owner_action)
        if hint:
            lines.append(f"Owner: {hint}")
        lines.append("Shortcut: Enter")
    if node.detail_lines:
        lines.append("")
        lines.extend(str(line) for line in node.detail_lines)
    if node.metrics:
        lines.append("")
        lines.extend(f"Metric: {metric}" for metric in node.metrics)
    attention_reasons = _node_attention_reasons(node)
    if attention_reasons:
        lines.append("")
        lines.append("Attention:")
        lines.extend(str(reason) for reason in attention_reasons)
    if node.warnings:
        lines.append("")
        lines.extend(f"Warning: {warning}" for warning in node.warnings)
    drag_profile = _node_drag_profile_name(node)
    if drag_profile:
        lines.append("")
        lines.append(
            f"Drag profile '{drag_profile}' onto another signal profile node to assign it."
        )
    drag_signal = _node_drag_signal_name(node)
    if drag_signal:
        lines.append("")
        if node.stage_type == "unselected_signal":
            lines.append("Drag this signal onto Signal Selection to include it.")
        else:
            lines.append("Drag this signal onto Unselected Signals to remove it.")
    drop_signal = _node_profile_drop_target(node)
    if drop_signal:
        lines.append("")
        lines.append(f"Drop a detection profile here to assign it to {drop_signal}.")
    signal_drop = _node_signal_drop_target(node)
    if signal_drop is True:
        lines.append("")
        lines.append("Drop an inactive signal here to select it for analysis.")
    elif signal_drop is False:
        lines.append("")
        lines.append("Drop a selected signal here to remove it from analysis.")
    return "\n".join(line for line in lines if line is not None)


def _node_signal_name(node: PipelineNode) -> str:
    return str(node.metadata.get("signal", "") if node.metadata else "").strip()


def _metadata_tuple(node: PipelineNode | None, key: str) -> tuple[str, ...]:
    if node is None or not node.metadata:
        return ()
    value = node.metadata.get(key, ())
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (tuple, list, set)):
        return tuple(str(item) for item in value if str(item))
    return ()


def _workflow_boundary_actions(plan: Mapping[str, Any]) -> frozenset[str]:
    actions: set[str] = set()
    boundaries = plan.get("manual_boundaries", ()) if isinstance(plan, Mapping) else ()
    if isinstance(boundaries, Mapping):
        boundaries = (boundaries,)
    if not isinstance(boundaries, (tuple, list, set)):
        return frozenset()
    for item in boundaries:
        if not isinstance(item, Mapping):
            continue
        action = str(item.get("owner_action", "") or "").strip()
        if action:
            actions.add(action)
    return frozenset(actions)


def _workflow_plan_text(plan: Mapping[str, Any]) -> str:
    title = str(plan.get("preset_title") or plan.get("preset") or "Workflow")
    direct_apply = bool(plan.get("direct_apply", False))
    operations = plan.get("operations", ())
    if isinstance(operations, Mapping):
        operations = (operations,)
    operations = tuple(item for item in operations if isinstance(item, Mapping))
    warnings = tuple(str(item) for item in plan.get("warnings", ()) if str(item))
    next_steps = tuple(str(item) for item in plan.get("manual_next_steps", ()) if str(item))
    boundaries = plan.get("manual_boundaries", ())
    if isinstance(boundaries, Mapping):
        boundaries = (boundaries,)
    boundaries = tuple(item for item in boundaries if isinstance(item, Mapping))

    lines = [
        f"Workflow Plan: {title}",
        f"Direct setup available: {'yes' if direct_apply else 'no'}",
        f"Planned setup operations: {len(operations)}",
    ]
    execution_policy = plan.get("execution_policy", {})
    if isinstance(execution_policy, Mapping):
        scope = str(execution_policy.get("scope", "") or "").replace("_", " ")
        does_not_run = _string_tuple(execution_policy.get("does_not_run", ()))
        mutates_only = _string_tuple(execution_policy.get("mutates_only", ()))
        does_not_fabricate = _string_tuple(
            execution_policy.get("does_not_fabricate", ())
        )
        lines.append("")
        lines.append("Execution Boundary")
        if scope:
            lines.append(f"- Scope: {scope}")
        if mutates_only:
            lines.append(
                "- May mutate only: "
                + ", ".join(item.replace("_", " ") for item in mutates_only)
            )
        if does_not_run:
            lines.append(
                "- Does not run: "
                + ", ".join(item.replace("_", " ") for item in does_not_run)
            )
        if does_not_fabricate:
            lines.append(
                "- Does not fabricate: "
                + ", ".join(item.replace("_", " ") for item in does_not_fabricate)
            )
    if operations:
        lines.append("")
        lines.append("Operations")
        for index, operation in enumerate(operations, start=1):
            lines.append(f"{index}. {_workflow_operation_text(operation)}")
    runbook_lines = _workflow_runbook_text_lines(plan.get("runbook", ()))
    if runbook_lines:
        lines.append("")
        lines.append("Runbook")
        lines.extend(runbook_lines)
    preview_lines = tuple(str(item) for item in plan.get("preview_lines", ()) if str(item))
    if preview_lines:
        lines.append("")
        lines.append("Preview")
        lines.extend(f"- {line}" for line in preview_lines)
    if warnings:
        lines.append("")
        lines.append("Warnings")
        lines.extend(f"- {warning}" for warning in warnings)
    if next_steps:
        lines.append("")
        lines.append("Next Steps")
        lines.extend(f"{index}. {step}" for index, step in enumerate(next_steps, start=1))
    if boundaries:
        lines.append("")
        lines.append("Manual Boundaries")
        for boundary in boundaries:
            owner = str(boundary.get("owner_action", "") or "").strip()
            owner_text = _button_text_for_action(owner) if owner else "existing owner"
            summary = str(boundary.get("summary", "") or "").strip()
            reason = str(boundary.get("reason", "") or "").strip()
            lines.append(f"- {owner_text}: {summary}")
            if reason:
                lines.append(f"  Reason: {reason}")
    return "\n".join(lines)


def _workflow_runbook_text_lines(runbook: Any) -> tuple[str, ...]:
    if isinstance(runbook, Mapping):
        runbook = (runbook,)
    if not isinstance(runbook, (tuple, list)):
        return ()
    lines: list[str] = []
    for item in runbook:
        if not isinstance(item, Mapping):
            continue
        index = item.get("index", len(lines) + 1)
        phase = str(item.get("phase", "") or "").replace("_", " ")
        description = str(item.get("description", "") or "").strip()
        owner_actions = _string_tuple(item.get("owner_actions", ()))
        owner = ", ".join(_button_text_for_action(action) for action in owner_actions)
        label = f"{index}. "
        if phase:
            label += f"{phase}: "
        label += description or str(item.get("kind", "") or "Workflow step")
        if owner:
            label += f" [{owner}]"
        lines.append(label)
    return tuple(lines)


def _workflow_runbook_payload(entry: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(entry)
    operations = payload.get("operations", ())
    if isinstance(operations, Mapping):
        operations = (operations,)
    if isinstance(operations, (tuple, list)):
        payload["operations"] = [
            dict(operation)
            for operation in operations
            if isinstance(operation, Mapping)
        ]
    owner_actions = payload.get("owner_actions", ())
    if isinstance(owner_actions, str):
        payload["owner_actions"] = [owner_actions] if owner_actions else []
    elif isinstance(owner_actions, (tuple, list, set)):
        payload["owner_actions"] = [str(action) for action in owner_actions if str(action)]
    return payload


def _workflow_template_catalog_lines(
    node: PipelineNode,
    graph: PipelineGraph | None,
) -> tuple[str, ...]:
    if graph is None or node.stage_type != "workflow_preset":
        return ()
    catalog = _workflow_template_catalog_from_graph(graph)
    selected = str(node.metadata.get("workflow_preset", "") if node.metadata else "")
    recommended = str(graph.metadata.get("recommended_workflow_preset", "") or "")
    lines: list[str] = []
    if recommended:
        lines.append(f"Recommended: {recommended}")
    shown = 0
    for item in catalog:
        if not isinstance(item, Mapping):
            continue
        preset_id = str(item.get("preset", "") or "")
        title = str(item.get("title", "") or preset_id or "Workflow")
        applicable = bool(item.get("applicable", False))
        marker = "selected" if preset_id and preset_id == selected else (
            "recommended" if preset_id and preset_id == recommended else ""
        )
        status = "applicable" if applicable else "not applicable"
        suffix = f" ({marker})" if marker else ""
        lines.append(f"{title}: {status}{suffix}.")
        if applicable:
            matched_signals = _string_tuple(item.get("matched_signals", ()))
            matched_categories = _string_tuple(item.get("matched_tier1_categories", ()))
            if matched_signals:
                hidden = _hidden_match_count(item, inline_limit=3)
                lines.append(
                    "  Signals: "
                    + ", ".join(matched_signals[:3])
                    + (f", +{hidden} more" if hidden > 0 else "")
                )
            if matched_categories:
                lines.append(
                    "  Raw: "
                    + ", ".join(category.upper() for category in matched_categories)
                )
        else:
            missing = _string_tuple(item.get("missing_requirements", ()))
            if missing:
                lines.append("  Missing: " + "; ".join(missing[:2]))
        shown += 1
        if shown >= 6:
            hidden = len(catalog) - shown
            if hidden > 0:
                lines.append(f"+{hidden} more template(s)")
            break
    return tuple(lines)


def _workflow_template_item_tooltip(item: Mapping[str, Any]) -> str:
    title = str(item.get("title", "") or item.get("preset", "") or "Workflow")
    summary = str(item.get("summary", "") or "").strip()
    applicable = bool(item.get("applicable", False))
    direct_apply = bool(item.get("direct_apply", False))
    first_action = str(item.get("first_action", "") or "").strip()
    lines = [
        title,
        f"Status: {'applicable' if applicable else 'not applicable'}",
        f"Direct setup plan: {'available' if direct_apply and applicable else 'not available'}",
    ]
    if summary:
        lines.append(summary)
    if first_action:
        lines.append(f"First owner: {_button_text_for_action(first_action)}")
    matched_signals = _string_tuple(item.get("matched_signals", ()))
    if matched_signals:
        hidden = _hidden_match_count(item, inline_limit=5)
        lines.append(
            "Matching signals: "
            + ", ".join(matched_signals[:5])
            + (f", +{hidden} more" if hidden > 0 else "")
        )
    matched_categories = _string_tuple(item.get("matched_tier1_categories", ()))
    if matched_categories:
        lines.append(
            "Raw Tier 1 categories: "
            + ", ".join(category.upper() for category in matched_categories)
        )
    missing = _string_tuple(item.get("missing_requirements", ()))
    if missing:
        lines.append("Missing requirements:")
        lines.extend(f"- {entry}" for entry in missing[:4])
    lines.append("Choosing this item only navigates to the template node.")
    return "\n".join(lines)


def _hidden_match_count(item: Mapping[str, Any], *, inline_limit: int) -> int:
    matched_signals = _string_tuple(item.get("matched_signals", ()))
    count = item.get("matched_signal_count")
    if count is None:
        total = len(matched_signals)
    else:
        try:
            total = int(count)
        except (TypeError, ValueError):
            total = len(matched_signals)
    return max(0, total - min(inline_limit, len(matched_signals)))


def _workflow_template_catalog_from_graph(
    graph: PipelineGraph | None,
) -> tuple[Mapping[str, Any], ...]:
    if graph is None:
        return ()
    catalog = graph.metadata.get("workflow_template_catalog", ())
    if isinstance(catalog, Mapping):
        catalog = (catalog,)
    if not isinstance(catalog, (tuple, list)):
        return ()
    return tuple(item for item in catalog if isinstance(item, Mapping))


def _workflow_operation_text(operation: Mapping[str, Any]) -> str:
    op_type = str(operation.get("type", "") or "").strip()
    if op_type == "select_signal":
        signal = str(operation.get("signal", "") or "").strip()
        selected = bool(operation.get("selected", True))
        return f"{'Select' if selected else 'Remove'} signal {signal!r}"
    if op_type == "assign_detection_profile":
        signal = str(operation.get("signal", "") or "").strip()
        profile = str(operation.get("profile", "") or "").strip()
        return f"Assign detection profile {profile!r} to {signal!r}"
    if op_type == "apply_tier1_preset":
        preset = str(operation.get("preset", "") or "").strip()
        signal = str(operation.get("signal_id", "") or "").strip()
        target = signal or "current recording defaults"
        return f"Apply Tier 1 preset {preset!r} to {target}"
    if op_type == "set_export_parameter_preset":
        preset = str(operation.get("preset", "") or "").strip()
        return f"Set export parameter preset to {preset!r}"
    return op_type or "Unknown workflow operation"


def _node_sparkline(node: PipelineNode) -> tuple[float, ...]:
    raw = node.metadata.get("sparkline", ()) if node.metadata else ()
    values: list[float] = []
    for item in raw:
        try:
            value = float(item)
        except (TypeError, ValueError, OverflowError):
            continue
        if 0.0 <= value <= 1.0:
            values.append(value)
    return tuple(values)


def _draw_sparkline(
    painter: QPainter,
    rect: QRectF,
    values: Sequence[float],
    color: QColor,
) -> None:
    if len(values) < 2:
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QPen(QColor(255, 255, 255, 32), 1))
    painter.drawLine(
        QLineF(rect.left(), rect.center().y(), rect.right(), rect.center().y())
    )
    path = QPainterPath()
    width = max(rect.width(), 1.0)
    height = max(rect.height(), 1.0)
    for index, value in enumerate(values):
        x = rect.left() + width * (index / (len(values) - 1))
        y = rect.bottom() - height * value
        if index == 0:
            path.moveTo(x, y)
        else:
            path.lineTo(x, y)
    painter.setPen(QPen(color, 1.2))
    painter.drawPath(path)
    painter.restore()


def _node_drag_profile_name(node: PipelineNode) -> str:
    if node.stage_type != "signal_profile":
        return ""
    profile_name = str(node.metadata.get("profile", "") if node.metadata else "").strip()
    if not profile_name or profile_name == "unassigned":
        return ""
    return profile_name


def _node_drag_tier1_preset_id(node: PipelineNode) -> str:
    if node.stage_type != "tier1_preset":
        return ""
    return str(node.metadata.get("tier1_preset", "") if node.metadata else "").strip()


def _node_drag_signal_name(node: PipelineNode) -> str:
    if node.stage_type not in {"signal_selection", "unselected_signal"}:
        return ""
    return _node_signal_name(node)


def _node_workflow_start_action(node: PipelineNode | None) -> str:
    if node is None or node.stage_type != "workflow_preset":
        return ""
    applicable = bool(node.metadata.get("applicable", True)) if node.metadata else True
    if not applicable:
        return ""
    metadata = node.metadata or {}
    action = str(metadata.get("start_action", "")).strip()
    if not action:
        action = str(metadata.get("next_action", "")).strip()
    if action and not _workflow_start_action_is_safe(action):
        return ""
    if not action:
        action = str(metadata.get("first_action", "")).strip()
    if action and not _workflow_start_action_is_safe(action):
        return ""
    if action:
        return action
    fallback = str(node.owner_action or "").strip()
    return fallback if _workflow_start_action_is_safe(fallback) else ""


def _workflow_start_action_is_safe(action: str) -> bool:
    return action in {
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


def _workflow_start_blocked_message(node: PipelineNode | None) -> str:
    if node is None or node.stage_type != "workflow_preset":
        return ""
    metadata = node.metadata or {}
    next_action = str(metadata.get("next_action", "") or "").strip()
    if next_action and next_action not in _SUPPORTED_OWNER_ACTIONS:
        return (
            "Cannot start this workflow template: owner action "
            f"{next_action!r} is not registered."
        )
    if next_action and not _workflow_start_action_is_safe(next_action):
        return (
            "Workflow template start will not run "
            f"{_button_text_for_action(next_action)}. Use the existing "
            "control or shortcut for that manual action."
        )
    return ""


def _node_workflow_apply_enabled(node: PipelineNode | None) -> bool:
    if node is None or node.stage_type != "workflow_preset":
        return False
    metadata = node.metadata or {}
    if not bool(metadata.get("applicable", True)):
        return False
    return bool(metadata.get("direct_apply", False)) and bool(
        str(metadata.get("workflow_preset", "") or "").strip()
    )


def _workflow_plan_apply_enabled(
    node: PipelineNode | None,
    plan: Mapping[str, Any],
) -> bool:
    if not _node_workflow_apply_enabled(node):
        return False
    return bool(plan) and bool(plan.get("ok", False)) and bool(
        plan.get("direct_apply", False)
    )


def _node_profile_drop_target(node: PipelineNode) -> str:
    if node.stage_type not in {"signal_profile", "signal_selection"}:
        return ""
    return _node_signal_name(node)


def _node_signal_drop_target(node: PipelineNode) -> bool | None:
    if node.stage_type == "selection":
        return True
    if node.stage_type in {"unselected_signals", "unselected_signal"}:
        return False
    return None


def _node_tier1_preset_drop_target(node: PipelineNode | None) -> str | None:
    if node is None:
        return None
    if node.stage_type == "tier1_processing":
        return ""
    if node.stage_type == "tier1_raw_channel":
        signal = str(node.metadata.get("raw_signal", "") if node.metadata else "").strip()
        return signal if signal else None
    return None


def _node_accepts_drop(node: PipelineNode) -> bool:
    return (
        bool(_node_profile_drop_target(node))
        or _node_signal_drop_target(node) is not None
        or _node_tier1_preset_drop_target(node) is not None
    )


def _profile_payload_from_mime(mime: Any) -> dict[str, Any]:
    if mime is None or not mime.hasFormat(_PROFILE_MIME):
        return {}
    try:
        raw = bytes(mime.data(_PROFILE_MIME)).decode("utf-8")
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _signal_payload_from_mime(mime: Any) -> dict[str, Any]:
    if mime is None or not mime.hasFormat(_SIGNAL_MIME):
        return {}
    try:
        raw = bytes(mime.data(_SIGNAL_MIME)).decode("utf-8")
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _tier1_preset_payload_from_mime(mime: Any) -> dict[str, Any]:
    if mime is None or not mime.hasFormat(_TIER1_PRESET_MIME):
        return {}
    try:
        raw = bytes(mime.data(_TIER1_PRESET_MIME)).decode("utf-8")
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _node_attention_reasons(node: PipelineNode) -> tuple[str, ...]:
    lines: list[str] = []
    if node.status in _ATTENTION_STATUSES:
        lines.append(f"Status: {_STATUS_LABELS.get(node.status, node.status)}")
    if node.warnings:
        lines.extend(f"Warning: {warning}" for warning in node.warnings[:4])
        extra_count = len(node.warnings) - 4
        if extra_count > 0:
            lines.append(f"+{extra_count} more warning(s)")
    return tuple(lines)


def _node_needs_attention(node: PipelineNode) -> bool:
    return bool(_node_attention_reasons(node))


def _search_matches(
    graph: PipelineGraph,
    query: str,
) -> list[tuple[str, PipelineNode | PipelineEdge]]:
    if not query:
        return []
    matches: list[tuple[str, PipelineNode | PipelineEdge]] = [
        ("node", node)
        for node in graph.nodes
        if not _node_canvas_hidden(node) and _node_matches_query(node, query)
    ]
    matches.extend(
        ("edge", edge)
        for edge in graph.edges
        if not _edge_has_canvas_hidden_endpoint(edge, graph)
        and _edge_matches_query(edge, query, graph)
    )
    return matches


def _edge_has_canvas_hidden_endpoint(edge: PipelineEdge, graph: PipelineGraph) -> bool:
    return _node_canvas_hidden(graph.node_by_id(edge.source_id)) or _node_canvas_hidden(
        graph.node_by_id(edge.target_id)
    )


def _search_match_key(kind: str, item: PipelineNode | PipelineEdge) -> tuple[Any, ...]:
    if kind == "node" and isinstance(item, PipelineNode):
        return ("node", item.id)
    if kind == "edge" and isinstance(item, PipelineEdge):
        return ("edge", *(_edge_key(item)))
    return (kind,)


def _node_matches_query(node: PipelineNode, query: str) -> bool:
    if not query:
        return False
    haystack = " ".join(
        [
            node.id,
            node.stage_type,
            node.title,
            node.subtitle,
            node.status,
            _STATUS_LABELS.get(node.status, node.status),
            node.owner_action or "",
            _action_search_text(node.owner_action),
            node.lane,
            node.compatibility,
            " ".join(str(port) for port in node.input_ports),
            " ".join(str(port) for port in node.output_ports),
            " ".join(str(line) for line in node.detail_lines),
            " ".join(str(line) for line in node.metrics),
            " ".join(str(line) for line in node.warnings),
            " ".join(str(value) for value in node.metadata.values()),
            "drag drop profile assignment" if _node_profile_drop_target(node) else "",
            "drag drop signal selection" if _node_drag_signal_name(node) or _node_signal_drop_target(node) is not None else "",
            "workflow template preset onboarding" if node.stage_type == "workflow_preset" else "",
            "apply workflow plan" if _node_workflow_apply_enabled(node) else "",
            "issue attention needs_attention" if _node_needs_attention(node) else "",
        ]
    ).lower()
    return query in haystack


def _edge_matches_query(
    edge: PipelineEdge,
    query: str,
    graph: PipelineGraph | None = None,
) -> bool:
    if not query:
        return False
    source = graph.node_by_id(edge.source_id) if graph is not None else None
    target = graph.node_by_id(edge.target_id) if graph is not None else None
    haystack = " ".join(
        [
            edge.source_id,
            edge.target_id,
            _node_title_or_id(source, edge.source_id),
            _node_title_or_id(target, edge.target_id),
            source.stage_type if source is not None else "",
            target.stage_type if target is not None else "",
            source.status if source is not None else "",
            target.status if target is not None else "",
            _action_search_text(source.owner_action if source is not None else None),
            _action_search_text(target.owner_action if target is not None else None),
            edge.edge_type,
            edge.label,
            _edge_relation_text(edge),
            edge.source_port,
            edge.target_port,
            edge.compatibility,
        ]
    ).lower()
    return query in haystack


def _normalise_visual_export_path(
    path: str,
    selected_filter: str,
    *,
    default_suffix: str,
) -> str:
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix in {".png", ".svg"}:
        return str(target)
    selected_suffix = ".svg" if "svg" in selected_filter.lower() else default_suffix
    if suffix:
        return str(target) + selected_suffix
    return str(target.with_suffix(selected_suffix))


def _edge_status_payload(
    edge: PipelineEdge,
    graph: PipelineGraph | None = None,
) -> dict[str, Any]:
    source = graph.node_by_id(edge.source_id) if graph is not None else None
    target = graph.node_by_id(edge.target_id) if graph is not None else None
    return {
        "source_id": edge.source_id,
        "target_id": edge.target_id,
        "source_title": _node_title_or_id(source, edge.source_id),
        "target_title": _node_title_or_id(target, edge.target_id),
        "source_stage_type": source.stage_type if source is not None else "",
        "target_stage_type": target.stage_type if target is not None else "",
        "source_status": source.status if source is not None else "",
        "target_status": target.status if target is not None else "",
        "source_owner_action": source.owner_action if source is not None else None,
        "target_owner_action": target.owner_action if target is not None else None,
        "edge_type": edge.edge_type,
        "label": edge.label,
        "relation": _edge_relation_text(edge),
        "source_port": edge.source_port,
        "target_port": edge.target_port,
        "compatibility": edge.compatibility,
    }


def _edge_key(edge: PipelineEdge) -> tuple[str, str, str]:
    return (edge.source_id, edge.target_id, edge.edge_type)


def _edge_path_between_node_positions(
    source_pos: QPointF,
    target_pos: QPointF,
) -> tuple[QPainterPath, QPointF, QPointF]:
    start, end, orientation = _edge_anchor_points(source_pos, target_pos)
    path = QPainterPath(start)
    if orientation == "vertical":
        direction = 1 if end.y() >= start.y() else -1
        dy = max(abs(end.y() - start.y()) * 0.5, 36)
        path.cubicTo(
            start + QPointF(0, direction * dy),
            end - QPointF(0, direction * dy),
            end,
        )
    else:
        direction = 1 if end.x() >= start.x() else -1
        dx = max(abs(end.x() - start.x()) * 0.5, 36)
        path.cubicTo(
            start + QPointF(direction * dx, 0),
            end - QPointF(direction * dx, 0),
            end,
        )
    return path, start, end


def _edge_arrowhead_path(path: QPainterPath, *, size: float = 8.0) -> QPainterPath:
    arrow = QPainterPath()
    if path.isEmpty():
        return arrow
    end = path.pointAtPercent(1.0)
    previous = path.pointAtPercent(0.97)
    dx = end.x() - previous.x()
    dy = end.y() - previous.y()
    length = math.hypot(dx, dy)
    if length < 0.001:
        previous = path.pointAtPercent(0.9)
        dx = end.x() - previous.x()
        dy = end.y() - previous.y()
        length = math.hypot(dx, dy)
    if length < 0.001:
        return arrow
    ux = dx / length
    uy = dy / length
    base = QPointF(end.x() - ux * size, end.y() - uy * size)
    normal = QPointF(-uy, ux)
    half_width = size * 0.48
    arrow.moveTo(end)
    arrow.lineTo(base + normal * half_width)
    arrow.lineTo(base - normal * half_width)
    arrow.closeSubpath()
    return arrow


def _edge_arrowhead_size_for_pen(pen: QPen) -> float:
    return max(8.0, pen.widthF() * 3.4)


def _edge_anchor_points(
    source_pos: QPointF,
    target_pos: QPointF,
) -> tuple[QPointF, QPointF, str]:
    source_center = QPointF(source_pos.x() + _NODE_WIDTH / 2, source_pos.y() + _NODE_HEIGHT / 2)
    target_center = QPointF(target_pos.x() + _NODE_WIDTH / 2, target_pos.y() + _NODE_HEIGHT / 2)
    center_dx = target_center.x() - source_center.x()
    center_dy = target_center.y() - source_center.y()
    source_bottom = source_pos.y() + _NODE_HEIGHT
    target_bottom = target_pos.y() + _NODE_HEIGHT
    horizontal_overlap = (
        min(source_pos.x() + _NODE_WIDTH, target_pos.x() + _NODE_WIDTH)
        - max(source_pos.x(), target_pos.x())
    )
    separated_vertically = (
        target_pos.y() >= source_pos.y() + _NODE_HEIGHT * 0.45
        or source_pos.y() >= target_pos.y() + _NODE_HEIGHT * 0.45
    )
    vertical_relationship = (
        separated_vertically
        and (
            horizontal_overlap >= _NODE_WIDTH * 0.25
            or abs(center_dy) > abs(center_dx) * 0.9
        )
    )
    if vertical_relationship:
        if target_center.y() >= source_center.y():
            return (
                QPointF(source_center.x(), source_bottom),
                QPointF(target_center.x(), target_pos.y()),
                "vertical",
            )
        return (
            QPointF(source_center.x(), source_pos.y()),
            QPointF(target_center.x(), target_bottom),
            "vertical",
        )

    if target_center.x() >= source_center.x():
        return (
            QPointF(source_pos.x() + _NODE_WIDTH, source_center.y()),
            QPointF(target_pos.x(), target_center.y()),
            "horizontal",
        )
    return (
        QPointF(source_pos.x(), source_center.y()),
        QPointF(target_pos.x() + _NODE_WIDTH, target_center.y()),
        "horizontal",
    )


def _node_status_payload(
    node: PipelineNode,
    graph: PipelineGraph | None = None,
) -> dict[str, Any]:
    raw_needs_attention = _node_needs_attention(node)
    canvas_hidden = _node_canvas_hidden(node)
    payload: dict[str, Any] = {
        "id": node.id,
        "stage_type": node.stage_type,
        "title": node.title,
        "status": node.status,
        "status_label": _STATUS_LABELS.get(node.status, node.status),
        "subtitle": node.subtitle,
        "owner_action": node.owner_action,
        "owner_action_text": _button_text_for_action(node.owner_action),
        "owner_action_hint": _action_hint_for_action(node.owner_action),
        "lane": node.lane,
        "details": list(node.detail_lines),
        "metrics": list(node.metrics),
        "warnings": list(node.warnings),
        "input_ports": list(node.input_ports),
        "output_ports": list(node.output_ports),
        "compatibility": node.compatibility,
        "metadata": dict(node.metadata),
        "profile_drag_source": _node_drag_profile_name(node),
        "profile_drop_target": _node_profile_drop_target(node),
        "signal_drag_source": _node_drag_signal_name(node),
        "signal_drop_target": _node_signal_drop_target(node),
        "workflow_start_action": _node_workflow_start_action(node),
        "workflow_direct_apply": _node_workflow_apply_enabled(node),
        "canvas_hidden": canvas_hidden,
        "needs_attention": raw_needs_attention and not canvas_hidden,
        "raw_needs_attention": raw_needs_attention,
        "attention_reasons": list(_node_attention_reasons(node)),
    }
    if graph is not None:
        payload["incoming_edges"] = [
            _edge_status_payload(edge, graph) for edge in graph.edges if edge.target_id == node.id
        ]
        payload["outgoing_edges"] = [
            _edge_status_payload(edge, graph) for edge in graph.edges if edge.source_id == node.id
        ]
    return payload


def _node_status_payload_with_next_preview(
    node: PipelineNode,
    graph: PipelineGraph | None,
    *,
    next_node: PipelineNode | None,
) -> dict[str, Any]:
    payload = _node_status_payload(node, graph)
    if (
        graph is not None
        and next_node is not None
        and next_node.id == node.id
        and _owner_action_supported(node.owner_action)
    ):
        payload["next_step_execution_preview"] = _next_action_execution_payload(graph, node)
        payload["next_step_preview_text"] = _next_action_preview_text(graph, node)
    return payload


def _graph_status_payload(
    graph: PipelineGraph,
    *,
    selected_node_id: str | None,
    next_node: PipelineNode | None,
    selected_edge: PipelineEdge | None = None,
    running_node: PipelineNode | None = None,
) -> dict[str, Any]:
    selected_node = graph.node_by_id(selected_node_id) if selected_node_id else None
    attention_nodes = list(graph.attention_nodes())
    owner_actions = graph.owner_actions()
    unsupported_owner_actions = [
        action for action in owner_actions if action not in _SUPPORTED_OWNER_ACTIONS
    ]
    return {
        "schema_version": _GRAPH_STATUS_SCHEMA_VERSION,
        "generated_at_utc": _utc_timestamp(),
        "mode": graph.mode,
        "authority_boundary": _graph_authority_boundary_payload(),
        "visual_scope": _graph_visual_scope_payload(graph),
        "metadata": dict(graph.metadata),
        "owner_actions": list(owner_actions),
        "unsupported_owner_actions": unsupported_owner_actions,
        "selected_node_id": selected_node_id,
        "selected_node": (
            _node_status_payload_with_next_preview(
                selected_node,
                graph,
                next_node=next_node,
            )
            if selected_node is not None
            else None
        ),
        "selected_edge_key": list(_edge_key(selected_edge)) if selected_edge is not None else None,
        "selected_edge": (
            _edge_status_payload(selected_edge, graph) if selected_edge is not None else None
        ),
        "next_node": (
            _node_status_payload_with_next_preview(next_node, graph, next_node=next_node)
            if next_node is not None
            else None
        ),
        "next_node_reason": _next_step_reason(next_node) if next_node is not None else "",
        "running_node": (
            _node_status_payload(running_node, graph) if running_node is not None else None
        ),
        "next_action": _graph_next_action_payload(
            graph,
            next_node=next_node,
            running_node=running_node,
        ),
        "qc_readiness": _graph_qc_readiness_payload(graph),
        "review_readiness": _graph_review_readiness_payload(graph),
        "segment_readiness": _graph_segment_readiness_payload(graph),
        "metrics_readiness": _graph_metrics_readiness_payload(graph),
        "study_metadata_readiness": _graph_study_metadata_readiness_payload(graph),
        "export_readiness": _graph_export_readiness_payload(graph),
        "status_counts": _status_counts(graph),
        "raw_status_counts": _raw_status_counts(graph),
        "visible_node_count": _visible_node_count(graph),
        "hidden_implementation_node_count": max(
            0,
            len(graph.nodes) - _visible_node_count(graph),
        ),
        "attention_count": len(attention_nodes),
        "attention_node_ids": [node.id for node in attention_nodes],
        "attention_nodes": [
            {
                "id": node.id,
                "title": node.title,
                "status": node.status,
                "status_label": _STATUS_LABELS.get(node.status, node.status),
                "reasons": list(_node_attention_reasons(node)),
            }
            for node in attention_nodes
        ],
        "nodes": [_node_status_payload(node) for node in graph.nodes],
        "edges": [_edge_status_payload(edge, graph) for edge in graph.edges],
    }


def _graph_authority_boundary_payload() -> dict[str, Any]:
    return {
        "snapshot_role": "explanatory_ui_snapshot",
        "is_authoritative_analysis_record": False,
        "authoritative_sources": [
            "export_manifest",
            "methods_text",
            "provenance_artifacts",
            "persisted_study_state",
            "worker_service_outputs",
        ],
        "conflict_policy": (
            "If this Pipeline Studio snapshot disagrees with export/provenance "
            "artifacts, surface and investigate the mismatch; do not treat the "
            "snapshot as overriding authoritative artifacts."
        ),
    }


def _graph_qc_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    qc_nodes = [
        node for node in graph.nodes if node.stage_type == "qc" and node.lane == "workflow"
    ]
    if not qc_nodes:
        qc_nodes = [node for node in graph.nodes if node.stage_type == "qc"]
    if not qc_nodes:
        return {}
    primary = qc_nodes[0]
    missing_coverage = _string_tuple(graph.metadata.get("qc_missing_coverage", ()))
    missing_preview = missing_coverage[:8]
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "has_qc_results": bool(graph.metadata.get("qc_has_results")),
        "covered_signal_count": int(graph.metadata.get("qc_covered_count") or 0),
        "selected_missing_coverage_count": len(missing_coverage),
        "selected_missing_coverage": list(missing_preview),
        "selected_missing_coverage_hidden_count": max(
            0,
            len(missing_coverage) - len(missing_preview),
        ),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _graph_visual_scope_payload(graph: PipelineGraph) -> dict[str, Any]:
    metadata = dict(graph.metadata)
    visibility_scope = str(metadata.get("visibility_scope") or "in_use")
    available_only_items = int(metadata.get("available_hidden_count") or 0)
    bounded_unselected_hidden = (
        int(metadata.get("unselected_hidden_count") or 0)
        if visibility_scope == "all_available"
        else 0
    )
    hidden_counts = {
        "selected_signal_lanes": int(metadata.get("selected_hidden_count") or 0),
        "unselected_signal_lanes": bounded_unselected_hidden,
        "raw_tier1_lanes": int(metadata.get("raw_hidden_count") or 0),
    }
    shown_counts = {
        "selected_signal_lanes": int(metadata.get("selected_shown_count") or 0),
        "unselected_signal_lanes": int(metadata.get("unselected_shown_count") or 0),
        "raw_tier1_lanes": int(metadata.get("raw_shown_count") or 0),
    }
    return {
        "visual_role": "bounded_canvas_summary",
        "visibility_scope": visibility_scope,
        "max_lane_nodes_per_family": MAX_SIGNAL_LANES,
        "is_truncated": any(count > 0 for count in hidden_counts.values()),
        "has_filtered_available_items": available_only_items > 0,
        "shown_counts": shown_counts,
        "hidden_counts": hidden_counts,
        "filtered_counts": {
            "available_only_items": available_only_items,
        },
        "truncation_policy": (
            "In Use scope shows active pipeline elements and hides available-only "
            "signals, workflow templates, and presets behind compact add/explore "
            "actions. All Available scope shows the bounded available inventory with "
            "overflow nodes when needed."
        ),
    }


def _graph_next_action_payload(
    graph: PipelineGraph,
    *,
    next_node: PipelineNode | None,
    running_node: PipelineNode | None,
) -> dict[str, Any]:
    if running_node is not None:
        return {
            "available": False,
            "disabled_reason": "operation_running",
            "running_node_id": running_node.id,
            "running_node_title": running_node.title,
        }
    if next_node is None:
        return {
            "available": False,
            "disabled_reason": "pipeline_current",
        }
    action = str(next_node.owner_action or "")
    supported = action in _SUPPORTED_OWNER_ACTIONS
    return {
        "available": supported,
        "disabled_reason": "" if supported else "unsupported_owner_action",
        "node_id": next_node.id,
        "title": next_node.title,
        "stage_type": next_node.stage_type,
        "status": next_node.status,
        "status_label": _STATUS_LABELS.get(next_node.status, next_node.status),
        "reason": _next_step_reason(next_node),
        "owner_action": action,
        "owner_action_supported": supported,
        "owner_action_text": _button_text_for_action(action),
        "owner_action_hint": _action_hint_for_action(action),
        "execution_preview": _next_action_execution_payload(graph, next_node),
        "warnings": list(next_node.warnings),
        "incoming_edge_count": sum(1 for edge in graph.edges if edge.target_id == next_node.id),
        "outgoing_edge_count": sum(1 for edge in graph.edges if edge.source_id == next_node.id),
    }


def _next_action_execution_payload(
    graph: PipelineGraph,
    node: PipelineNode,
) -> dict[str, Any]:
    action = str(node.owner_action or "")
    supported = action in _SUPPORTED_OWNER_ACTIONS
    profile = _NEXT_ACTION_PROFILES.get(action, _DEFAULT_NEXT_ACTION_PROFILE)
    downstream_edges = tuple(
        edge
        for edge in graph.edges
        if edge.source_id == node.id
        and edge.edge_type
        in {"invalidates", "data_flow", "qc_masks", "derives", "export_includes"}
    )
    return {
        "mode": "delegate_existing_owner",
        "will_delegate": supported,
        "pipeline_studio_mutates_directly": False,
        "action_kind": str(profile.get("action_kind", "open_existing_owner")),
        "owner_action": action,
        "owner_action_text": _button_text_for_action(action),
        "owner_action_hint": _action_hint_for_action(action),
        "expected_effects": list(_string_tuple(profile.get("expected_effects", ()))),
        "guardrails": list(_string_tuple(profile.get("guardrails", ()))),
        "will_not": list(_string_tuple(profile.get("will_not", ()))),
        "downstream_review": [
            {
                "target_id": edge.target_id,
                "target_title": _node_title_or_id(graph.node_by_id(edge.target_id), edge.target_id),
                "edge_type": edge.edge_type,
                "relation": _edge_relation_text(edge),
                "compatibility": edge.compatibility,
            }
            for edge in downstream_edges[:8]
        ],
        "downstream_review_hidden_count": max(0, len(downstream_edges) - 8),
    }


def _graph_metrics_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    metrics_nodes = [
        node for node in graph.nodes if node.stage_type == "metrics" and node.lane == "workflow"
    ]
    if not metrics_nodes:
        metrics_nodes = [node for node in graph.nodes if node.stage_type == "metrics"]
    if not metrics_nodes:
        return {}
    primary = metrics_nodes[0]
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "segment_result_count": int(graph.metadata.get("segment_result_count") or 0),
        "segment_stale": bool(graph.metadata.get("segment_stale")),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _graph_segment_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    segment_nodes = [
        node
        for node in graph.nodes
        if node.stage_type in {"segments", "segment_compute"} and node.lane == "workflow"
    ]
    if not segment_nodes:
        segment_nodes = [
            node for node in graph.nodes if node.stage_type in {"segments", "segment_compute"}
        ]
    if not segment_nodes:
        return {}
    primary = segment_nodes[-1]
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "segment_count": int(graph.metadata.get("segment_count") or 0),
        "segment_result_count": int(graph.metadata.get("segment_result_count") or 0),
        "segment_stale": bool(graph.metadata.get("segment_stale")),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _graph_review_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    review_nodes = [
        node for node in graph.nodes if node.stage_type == "review" and node.lane == "workflow"
    ]
    if not review_nodes:
        review_nodes = [node for node in graph.nodes if node.stage_type == "review"]
    if not review_nodes:
        return {}
    primary = review_nodes[0]
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "recording_review_status": str(
            graph.metadata.get("recording_review_status") or ""
        ),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _graph_study_metadata_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    metadata_nodes = [
        node
        for node in graph.nodes
        if node.stage_type == "study_metadata" and node.lane == "workflow"
    ]
    if not metadata_nodes:
        metadata_nodes = [node for node in graph.nodes if node.stage_type == "study_metadata"]
    if not metadata_nodes:
        return {}
    primary = metadata_nodes[0]
    metadata = dict(primary.metadata)
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "has_study_metadata": bool(metadata.get("has_study_metadata")),
        "bids_required_missing": list(
            _string_tuple(metadata.get("bids_required_missing", ()))
        ),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _graph_export_readiness_payload(graph: PipelineGraph) -> dict[str, Any]:
    export_nodes = [node for node in graph.nodes if node.stage_type == "export"]
    if not export_nodes:
        return {}
    primary = export_nodes[0]
    metadata = primary.metadata or {}
    return {
        "node_id": primary.id,
        "status": primary.status,
        "status_label": _STATUS_LABELS.get(primary.status, primary.status),
        "subtitle": primary.subtitle,
        "warnings": list(primary.warnings),
        "details": list(primary.detail_lines),
        "metrics": list(primary.metrics),
        "bids_required_missing": list(
            _string_tuple(metadata.get("bids_required_missing", ()))
        ),
        "study_export_preflight": dict(
            metadata.get("study_export_preflight", {})
            if isinstance(metadata.get("study_export_preflight"), Mapping)
            else {}
        ),
        "tier1_export_readiness": dict(
            metadata.get("tier1_export_readiness", {})
            if isinstance(metadata.get("tier1_export_readiness"), Mapping)
            else {}
        ),
        "attention_reasons": list(_node_attention_reasons(primary)),
    }


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _inspector_html(
    node: PipelineNode,
    graph: PipelineGraph | None,
    *,
    include_issue_list: bool = False,
    workflow_plan_lines: Sequence[str] = (),
    next_step_reason: str = "",
) -> str:
    sections = [
        _html_section("Action", _action_lines(node)),
        _html_section("Canvas", _canvas_interaction_lines(node)),
        _html_section(
            "Context",
            (
                f"Node ID: {node.id}",
                f"Stage type: {node.stage_type}",
                f"Lane: {node.lane}",
            ),
        ),
    ]
    if next_step_reason:
        sections.append(_html_section("Next Step", (next_step_reason, "Run with Ctrl+Enter.")))
        preview_lines = _next_action_preview_lines(node, graph)
        if preview_lines:
            sections.append(_html_section("Next Step Preview", preview_lines))
    if workflow_plan_lines:
        sections.append(_html_section("Workflow Plan", workflow_plan_lines))
    workflow_catalog_lines = _workflow_template_catalog_lines(node, graph)
    if workflow_catalog_lines:
        sections.append(_html_section("Workflow Templates", workflow_catalog_lines))
    readiness_lines = _readiness_lines(node, graph)
    if readiness_lines:
        sections.append(_html_section("Readiness", readiness_lines))
    export_readiness = _export_readiness_lines(node)
    if export_readiness:
        sections.append(_html_section("Export Readiness", export_readiness))
    if node.detail_lines:
        sections.append(_html_section("Details", node.detail_lines))
    if node.metrics:
        sections.append(_html_section("Metrics", node.metrics))
    attention_reasons = _node_attention_reasons(node)
    if attention_reasons:
        sections.append(_html_section("Attention", attention_reasons))
    ports = _port_lines(node)
    if ports:
        sections.append(_html_section("Ports", ports))
    if node.warnings:
        sections.append(_warning_section(node.warnings))
    flow = _flow_lines(node, graph)
    if flow:
        sections.append(_html_section("Flow", flow))
    if include_issue_list and graph is not None:
        issue_lines = _issue_list_lines(graph, selected_node_id=node.id)
        if issue_lines:
            sections.append(_html_section("Issues", issue_lines))
    return "<div style='line-height: 1.35;'>" + "".join(sections) + "</div>"


def _next_action_preview_lines(
    node: PipelineNode,
    graph: PipelineGraph | None,
) -> tuple[str, ...]:
    if graph is None or node.owner_action not in _SUPPORTED_OWNER_ACTIONS:
        return ()
    preview = _next_action_execution_payload(graph, node)
    lines = [
        f"Delegates to: {preview['owner_action_hint'] or preview['owner_action_text']}",
        f"Action kind: {str(preview['action_kind']).replace('_', ' ')}",
        "Pipeline Studio direct mutation: no",
    ]
    effects = _string_tuple(preview.get("expected_effects", ()))
    if effects:
        lines.append("Expected: " + effects[0])
    guardrails = _string_tuple(preview.get("guardrails", ()))
    if guardrails:
        lines.append("Guardrail: " + guardrails[0])
    will_not = _string_tuple(preview.get("will_not", ()))
    if will_not:
        lines.append("Will not: " + will_not[0])
    downstream = preview.get("downstream_review", ())
    if isinstance(downstream, Sequence) and downstream:
        targets = [
            str(item.get("target_title", ""))
            for item in downstream
            if isinstance(item, Mapping) and str(item.get("target_title", ""))
        ]
        if targets:
            lines.append("Downstream to review: " + ", ".join(targets[:4]))
    return tuple(lines)


def _next_action_preview_text(graph: PipelineGraph, node: PipelineNode) -> str:
    preview = _next_action_execution_payload(graph, node)
    lines = [
        "Pipeline Studio Next Step Preview",
        f"Node: {node.title}",
        f"Status: {_STATUS_LABELS.get(node.status, node.status)}",
        f"Why next: {_next_step_reason(node)}",
        "",
        "Owner Action",
        f"- Action: {preview['owner_action_text']}",
        f"- Owner: {preview['owner_action_hint'] or 'existing owner'}",
        f"- Kind: {str(preview['action_kind']).replace('_', ' ')}",
        f"- Pipeline Studio direct mutation: {'yes' if preview['pipeline_studio_mutates_directly'] else 'no'}",
        "",
        "Expected Effects",
    ]
    effects = _string_tuple(preview.get("expected_effects", ()))
    lines.extend(f"- {item}" for item in effects)
    if not effects:
        lines.append("- Opens or focuses the existing owner control.")
    guardrails = _string_tuple(preview.get("guardrails", ()))
    if guardrails:
        lines.append("")
        lines.append("Guardrails")
        lines.extend(f"- {item}" for item in guardrails)
    will_not = _string_tuple(preview.get("will_not", ()))
    if will_not:
        lines.append("")
        lines.append("Will Not")
        lines.extend(f"- {item}" for item in will_not)
    downstream = preview.get("downstream_review", ())
    if isinstance(downstream, Sequence) and downstream:
        lines.append("")
        lines.append("Downstream Review")
        for item in downstream:
            if not isinstance(item, Mapping):
                continue
            title = str(item.get("target_title", "") or item.get("target_id", "downstream"))
            relation = str(item.get("relation", "") or item.get("edge_type", "flow"))
            lines.append(f"- {title}: {relation}")
        hidden = int(preview.get("downstream_review_hidden_count") or 0)
        if hidden > 0:
            lines.append(f"- +{hidden} more downstream relationship(s)")
    warnings = tuple(str(item) for item in node.warnings if str(item))
    if warnings:
        lines.append("")
        lines.append("Warnings")
        lines.extend(f"- {warning}" for warning in warnings[:8])
        if len(warnings) > 8:
            lines.append(f"- +{len(warnings) - 8} more warning(s)")
    lines.append("")
    lines.append(
        "Authority: export manifests, methods text, provenance artifacts, persisted study "
        "state, and worker/service outputs remain authoritative."
    )
    return "\n".join(lines)


def _readiness_lines(
    node: PipelineNode,
    graph: PipelineGraph | None,
) -> tuple[str, ...]:
    if node.stage_type not in {
        "review",
        "segments",
        "segment_compute",
        "metrics",
        "study_metadata",
    }:
        return ()
    lines = [
        f"Status: {_STATUS_LABELS.get(node.status, node.status)}",
    ]
    if node.subtitle:
        lines.append(node.subtitle)

    metadata = dict(graph.metadata) if graph is not None else {}
    if node.stage_type == "review":
        recording_review = str(metadata.get("recording_review_status") or "").strip()
        if recording_review:
            lines.append(f"Recording review: {recording_review}")
        for item in node.metrics:
            text = str(item)
            if text.startswith(
                (
                    "Reviewed signals:",
                    "Selected approved for export:",
                    "Approved for export:",
                    "Pending review:",
                    "Rejected:",
                )
            ):
                lines.append(text)
    elif node.stage_type in {"segments", "segment_compute", "metrics"}:
        if "segment_count" in metadata:
            lines.append(f"Segment definitions: {int(metadata.get('segment_count') or 0)}")
        if "segment_result_count" in metadata:
            lines.append(f"Segment results: {int(metadata.get('segment_result_count') or 0)}")
        if "segment_stale" in metadata:
            lines.append(
                "Segment results stale: "
                + ("yes" if bool(metadata.get("segment_stale")) else "no")
            )
        for item in node.detail_lines:
            text = str(item)
            if text.startswith(("QC evidence:", "Review readiness:", "Recording review:", "Metric inputs")):
                lines.append(text)
    elif node.stage_type == "study_metadata":
        bids_missing = _string_tuple(node.metadata.get("bids_required_missing", ()))
        lines.append(
            "BIDS required fields: "
            + ("complete" if not bids_missing else "missing " + ", ".join(bids_missing))
        )
        for item in node.metrics:
            text = str(item)
            if text.startswith(("BIDS required missing:", "Authors:")):
                lines.append(text)
    return tuple(dict.fromkeys(lines))


def _issue_list_lines(
    graph: PipelineGraph,
    *,
    selected_node_id: str | None = None,
) -> tuple[str, ...]:
    lines: list[str] = []
    for index, item in enumerate(
        (node for node in graph.nodes if _node_needs_attention(node)),
        start=1,
    ):
        reasons = _node_attention_reasons(item)
        primary_reason = reasons[0] if reasons else _STATUS_LABELS.get(item.status, item.status)
        selected_marker = "selected - " if item.id == selected_node_id else ""
        lines.append(f"{index}. {selected_marker}{item.title}: {primary_reason}")
    if lines:
        lines.append("Use Next Issue (Ctrl+J) to walk through these nodes.")
    return tuple(lines)


def _edge_inspector_html(
    edge: PipelineEdge,
    source: PipelineNode | None,
    target: PipelineNode | None,
) -> str:
    sections = [
        _html_section(
            "Relation",
            (
                _edge_relation_text(edge),
                f"Edge type: {edge.edge_type}",
                f"Label: {edge.label}" if edge.label else "",
            ),
        ),
        _html_section(
            "Endpoints",
            (
                f"From: {_node_title_or_id(source, edge.source_id)} ({edge.source_id})",
                f"To: {_node_title_or_id(target, edge.target_id)} ({edge.target_id})",
            ),
        ),
    ]
    port_lines = []
    if edge.source_port or edge.target_port:
        port_lines.append(f"Ports: {edge.source_port or '?'} -> {edge.target_port or '?'}")
    if edge.compatibility:
        port_lines.append(f"Compatibility: {edge.compatibility.replace('_', ' ')}")
    if port_lines:
        sections.append(_html_section("Ports", port_lines))
    sections.append(
        _html_section(
            "Action",
            (
                "Press Enter to select the downstream node.",
                "Use left/up for the source node or right/down for the target node.",
            ),
        )
    )
    return "<div style='line-height: 1.35;'>" + "".join(sections) + "</div>"


def _node_title_or_id(node: PipelineNode | None, fallback: str) -> str:
    return node.title if node is not None else fallback


def _html_section(title: str, lines: Sequence[Any]) -> str:
    body = "<br>".join(_escape_line(line) for line in lines if str(line))
    if not body:
        return ""
    return f"<p><b>{_escape_line(title)}</b><br>{body}</p>"


def _export_readiness_lines(node: PipelineNode) -> tuple[str, ...]:
    if node.stage_type != "export":
        return ()
    metadata = node.metadata or {}
    lines: list[str] = []

    preflight = metadata.get("study_export_preflight")
    if isinstance(preflight, Mapping) and preflight:
        total = preflight.get("total", 0)
        analyzed = preflight.get("analyzed", 0)
        qc_run = preflight.get("qc_run", 0)
        approved = preflight.get("approved", 0)
        lines.append(
            "Study preflight: "
            f"{analyzed}/{total} analyzed, {qc_run}/{total} QC run, "
            f"{approved}/{total} approved."
        )
        issue_recordings = _string_tuple(preflight.get("issue_recordings", ()))
        if issue_recordings:
            lines.append("Issue recordings: " + ", ".join(issue_recordings[:6]))
        stale_count = preflight.get("segments_stale_count", 0)
        stale_qc_count = preflight.get("qc_stale_count", 0)
        import_warning_count = preflight.get("import_warning_count", 0)
        if stale_count:
            lines.append(f"Stale segment recording(s): {stale_count}")
        if stale_qc_count:
            lines.append(f"Stale QC recording(s): {stale_qc_count}")
        if import_warning_count:
            lines.append(f"Import-warning recording(s): {import_warning_count}")

    tier1 = metadata.get("tier1_export_readiness")
    if isinstance(tier1, Mapping) and tier1:
        status = str(tier1.get("status", "") or "unknown")
        detail = str(tier1.get("detail", "") or "").strip()
        lines.append(
            "Tier 1 readiness: " + status + (f" - {detail}" if detail else "")
        )
        missing_inventory = _string_tuple(
            tier1.get("tier1_recordings_missing_inventory", ())
        )
        missing_provenance = _string_tuple(
            tier1.get("tier1_recordings_missing_provenance", ())
        )
        if missing_inventory:
            lines.append("Tier 1 inventory missing: " + ", ".join(missing_inventory[:6]))
        if missing_provenance:
            lines.append(
                "Tier 1 provenance missing: " + ", ".join(missing_provenance[:6])
            )
        blockers = _string_tuple(tier1.get("blocking_errors", ()))
        if blockers:
            lines.append("Tier 1 blocker: " + blockers[0])

    bids_missing = _string_tuple(metadata.get("bids_required_missing", ()))
    if bids_missing:
        lines.append("BIDS required missing: " + ", ".join(bids_missing))
    elif "bids_required_missing" in metadata:
        lines.append("BIDS required metadata complete.")

    return tuple(lines)


def _string_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,) if value else ()
    try:
        return tuple(str(item) for item in value if str(item))
    except TypeError:
        return ()


def _node_secondary_owner_actions(node: PipelineNode) -> tuple[str, ...]:
    metadata = node.metadata if isinstance(node.metadata, Mapping) else {}
    actions = _string_tuple(metadata.get("secondary_owner_actions", ()))
    return tuple(dict.fromkeys(actions))


def _node_canvas_hidden(node: PipelineNode | None) -> bool:
    if node is None:
        return False
    metadata = node.metadata if isinstance(node.metadata, Mapping) else {}
    return bool(metadata.get("canvas_hidden", False))


def _warning_section(lines: Sequence[Any]) -> str:
    body = "<br>".join(
        f"<span style='color:#d8aa4c'>{_escape_line(line)}</span>"
        for line in lines
        if str(line)
    )
    if not body:
        return ""
    return f"<p><b>Warnings</b><br>{body}</p>"


def _port_lines(node: PipelineNode) -> tuple[str, ...]:
    lines: list[str] = []
    if node.input_ports:
        lines.append("Inputs: " + ", ".join(node.input_ports))
    if node.output_ports:
        lines.append("Outputs: " + ", ".join(node.output_ports))
    if node.compatibility:
        lines.append("Compatibility: " + node.compatibility.replace("_", " "))
    return tuple(lines)


def _action_lines(node: PipelineNode) -> tuple[str, ...]:
    if not node.owner_action:
        return ("No direct action. Use the connected workflow nodes or existing panels.",)
    hint = _action_hint_for_action(node.owner_action)
    lines = [
        _button_text_for_action(node.owner_action),
        f"Existing owner action: {node.owner_action}",
    ]
    if hint:
        lines.append(f"Menu/shortcut: {hint}")
    return tuple(lines)


def _canvas_interaction_lines(node: PipelineNode) -> tuple[str, ...]:
    lines: list[str] = []
    drag_profile = _node_drag_profile_name(node)
    if drag_profile:
        lines.append(
            f"Drag profile '{drag_profile}' onto another selected signal to assign it."
        )
    drop_signal = _node_profile_drop_target(node)
    if drop_signal:
        lines.append(
            f"Drop a detection profile here to assign it to {drop_signal}."
        )
    drag_signal = _node_drag_signal_name(node)
    if drag_signal:
        if node.stage_type == "unselected_signal":
            lines.append("Drag this inactive signal onto Signal Selection to include it.")
        else:
            lines.append("Drag this selected signal onto Unselected Signals to remove it.")
    signal_drop = _node_signal_drop_target(node)
    if signal_drop is True:
        lines.append("Drop an inactive signal here to add it to analysis.")
    elif signal_drop is False:
        lines.append("Drop a selected signal here to remove it from analysis.")
    workflow_action = _node_workflow_start_action(node)
    if workflow_action:
        lines.append(
            "Start this workflow template to open the existing owner dialog for "
            f"{_button_text_for_action(workflow_action)}."
        )
    if _node_workflow_apply_enabled(node):
        lines.append(
            "Apply Workflow Plan previews and applies only safe setup changes: "
            "signal selection, missing Default profile assignments, and compatible Tier 1 presets."
        )
    if lines:
        lines.append("Canvas edits use the same AppState mutation paths as existing controls.")
    return tuple(lines)


def _flow_lines(node: PipelineNode, graph: PipelineGraph | None) -> tuple[str, ...]:
    if graph is None:
        return ()
    nodes_by_id = {item.id: item for item in graph.nodes}
    incoming = [edge for edge in graph.edges if edge.target_id == node.id]
    outgoing = [edge for edge in graph.edges if edge.source_id == node.id]
    lines: list[str] = []
    if incoming:
        lines.append("Inputs")
        lines.extend(_edge_lines(incoming, nodes_by_id, incoming=True))
    else:
        lines.append("Inputs: none")
    if outgoing:
        lines.append("Outputs")
        lines.extend(_edge_lines(outgoing, nodes_by_id, incoming=False))
    else:
        lines.append("Outputs: none")
    return tuple(lines)


def _edge_lines(
    edges: Sequence[PipelineEdge],
    nodes_by_id: Mapping[str, PipelineNode],
    *,
    incoming: bool,
) -> tuple[str, ...]:
    lines: list[str] = []
    shown = list(edges[:4])
    for edge in shown:
        other_id = edge.source_id if incoming else edge.target_id
        other = nodes_by_id.get(other_id)
        other_title = other.title if other is not None else other_id
        relation = _edge_relation_text(edge)
        port_text = _edge_port_text(edge)
        prefix = "From" if incoming else "To"
        lines.append(f"{prefix} {other_title}: {relation}{port_text}")
    hidden = len(edges) - len(shown)
    if hidden > 0:
        lines.append(f"+{hidden} more connection(s)")
    return tuple(lines)


def _edge_port_text(edge: PipelineEdge) -> str:
    parts: list[str] = []
    if edge.source_port or edge.target_port:
        parts.append(
            f"{edge.source_port or '?'} -> {edge.target_port or '?'}"
        )
    if edge.compatibility:
        parts.append(edge.compatibility.replace("_", " "))
    if not parts:
        return ""
    return " [" + "; ".join(parts) + "]"


def _edge_tooltip(edge: PipelineEdge) -> str:
    lines = [
        _edge_relation_text(edge),
        f"From: {edge.source_id}",
        f"To: {edge.target_id}",
    ]
    if edge.source_port or edge.target_port:
        lines.append(f"Ports: {edge.source_port or '?'} -> {edge.target_port or '?'}")
    if edge.compatibility:
        lines.append(f"Compatibility: {edge.compatibility.replace('_', ' ')}")
    return "\n".join(lines)


def _edge_relation_text(edge: PipelineEdge) -> str:
    if edge.label:
        return edge.label
    labels = {
        "data_flow": "data flow",
        "derives": "derives",
        "config_applies": "configuration applies",
        "guides": "workflow guide",
        "qc_masks": "QC masks",
        "invalidates": "can invalidate downstream results",
        "export_includes": "export includes",
    }
    return labels.get(edge.edge_type, edge.edge_type)


def _visible_edge_label(edge: PipelineEdge) -> str:
    if edge.edge_type == "data_flow":
        if ":selected:" in edge.target_id or edge.target_id == "signal_lanes_overflow":
            return edge.label
        return ""
    if edge.edge_type in {"invalidates", "config_applies", "guides", "qc_masks", "derives", "export_includes"}:
        return _edge_relation_text(edge)
    return edge.label


def _edge_label_y_offset(edge: PipelineEdge, label_height: float = _EDGE_LABEL_HEIGHT) -> float:
    if edge.edge_type == "invalidates":
        return -label_height - 4
    if edge.edge_type == "qc_masks":
        return 8
    if edge.edge_type == "config_applies":
        return 8
    return -label_height / 2


def _edge_label_position(
    edge: PipelineEdge,
    start: QPointF,
    end: QPointF,
    label_rect: QRectF,
) -> QPointF:
    mid_x = (start.x() + end.x()) / 2
    mid_y = (start.y() + end.y()) / 2
    vertical = abs(end.y() - start.y()) > abs(end.x() - start.x()) * 1.15
    if vertical:
        side = 1 if end.x() >= start.x() else -1
        x = mid_x + 12 if side >= 0 else mid_x - label_rect.width() - 12
        return QPointF(x, mid_y - label_rect.height() / 2)
    return QPointF(
        mid_x - label_rect.width() / 2,
        mid_y + _edge_label_y_offset(edge, label_rect.height()),
    )


def _edge_label_color(edge_type: str, *, compatibility: str = "") -> QColor:
    if compatibility == "compatible_stale":
        return QColor("#ffb74d")
    colors = {
        "invalidates": QColor("#d8aa4c"),
        "config_applies": QColor("#4a9eff"),
        "guides": QColor("#8ec5ff"),
        "qc_masks": QColor("#ff9800"),
        "derives": QColor("#4caf50"),
        "export_includes": QColor("#4caf50"),
    }
    return colors.get(edge_type, QColor("#6b6b6b"))


def _edge_pen(
    edge_type: str,
    *,
    compatibility: str = "",
    highlighted: bool,
    search_match: bool = False,
) -> QPen:
    if highlighted:
        color = _edge_label_color(edge_type, compatibility=compatibility)
        if color == QColor("#6b6b6b"):
            color = QColor("#4a9eff")
        width = 3
    elif search_match:
        color = QColor("#d8aa4c")
        width = 3
    elif compatibility == "compatible_stale":
        color = QColor("#c98528")
        width = 2
    elif edge_type == "invalidates":
        color = QColor("#8a6a2b")
        width = 1
    else:
        color = QColor("#6b6b6b")
        width = 2
    style = Qt.PenStyle.DashLine if edge_type == "invalidates" else Qt.PenStyle.SolidLine
    return QPen(color, width, style)


def _status_legend_html() -> str:
    parts = ["<span style='color:#9aa0a6;'>Status:</span>"]
    for status in _STATUS_ORDER:
        label = _STATUS_LABELS[status]
        color = _STATUS_COLORS[status].name()
        parts.append(
            f"<span style='white-space:nowrap;'>"
            f"<span style='color:{color}; font-weight:bold;'>&#9679;</span> "
            f"{_escape_line(label)}</span>"
        )
    return "&nbsp;&nbsp;".join(parts)


def _status_legend_tooltip() -> str:
    meanings = {
        STATUS_COMPLETE: "Results exist and are current.",
        STATUS_READY: "Prerequisites are met; the action can run.",
        STATUS_RUNNING: "A background worker is active.",
        STATUS_WARNING: "Usable, but needs attention.",
        STATUS_STALE: "Results exist, but upstream state changed.",
        STATUS_BLOCKED: "Cannot proceed until a required issue is fixed.",
        STATUS_FAILED: "The last action failed.",
        STATUS_NOT_CONFIGURED: "A required user choice is missing.",
        STATUS_NOT_AVAILABLE: "This stage does not apply to the current recording.",
    }
    return "\n".join(
        f"{_STATUS_LABELS[status]}: {meanings[status]}" for status in _STATUS_ORDER
    )


def _status_counts(graph: PipelineGraph) -> dict[str, int]:
    counts = {status: 0 for status in _STATUS_LABELS}
    for node in graph.nodes:
        if _node_canvas_hidden(node):
            continue
        counts[node.status] = counts.get(node.status, 0) + 1
    return counts


def _raw_status_counts(graph: PipelineGraph) -> dict[str, int]:
    counts = {status: 0 for status in _STATUS_LABELS}
    counts.update(graph.status_counts())
    return counts


def _visible_node_count(graph: PipelineGraph) -> int:
    return sum(1 for node in graph.nodes if not _node_canvas_hidden(node))


def _node_rect_at(position: QPointF) -> QRectF:
    return QRectF(float(position.x()), float(position.y()), _NODE_WIDTH, _NODE_HEIGHT)


def _node_rects_overlap(candidate: QRectF, occupied: QRectF) -> bool:
    return candidate.adjusted(
        -_NODE_COLLISION_GAP / 2,
        -_NODE_COLLISION_GAP / 2,
        _NODE_COLLISION_GAP / 2,
        _NODE_COLLISION_GAP / 2,
    ).intersects(occupied)


def _resolve_node_position_collisions(
    positions: Mapping[str, QPointF],
    ordered_node_ids: Sequence[str],
) -> dict[str, QPointF]:
    """Return positions where visible node cards cannot hide each other.

    Pipeline Studio supports user-arranged cards and persisted layouts.  A stale
    or hand-edited layout can place two cards at the same coordinates; resolving
    here keeps the canvas honest without changing the scientific graph.
    """

    resolved = {str(node_id): QPointF(position) for node_id, position in positions.items()}
    occupied: list[QRectF] = []
    for node_id in ordered_node_ids:
        if node_id not in resolved:
            continue
        position = QPointF(resolved[node_id])
        original = QPointF(position)
        column_shift = 0
        for attempt in range(max(16, len(occupied) * 3 + 8)):
            candidate = _node_rect_at(position)
            conflicts = [rect for rect in occupied if _node_rects_overlap(candidate, rect)]
            if not conflicts:
                break
            if attempt and attempt % max(4, len(occupied) + 1) == 0:
                column_shift += 1
                position = QPointF(
                    original.x() + column_shift * (_NODE_WIDTH + _COLUMN_GAP),
                    original.y(),
                )
                continue
            position = QPointF(
                position.x(),
                max(rect.bottom() + _NODE_COLLISION_GAP for rect in conflicts),
            )
        resolved[node_id] = position
        occupied.append(_node_rect_at(position))
    return resolved


def _advanced_row_for_node(node: PipelineNode, lane_order: Sequence[str] = ()) -> int:
    if node.lane.startswith("signal:"):
        if node.lane in lane_order:
            return 2 + list(lane_order).index(node.lane)
        return 2 + _lane_numeric_suffix(node.lane)
    if node.lane.startswith("unselected:"):
        return 2 + _lane_numeric_suffix(node.lane)
    if node.lane.startswith("tier1_raw:"):
        return 2 + _lane_numeric_suffix(node.lane)
    if node.lane.startswith("tier1_preset:"):
        return 2 + _lane_numeric_suffix(node.lane)
    if node.lane.startswith("workflow_preset:"):
        return 2 + _lane_numeric_suffix(node.lane)
    if node.id in {"tier1", "tier1_edits", "derived_signals"}:
        return 1
    if node.id == "unselected_signals":
        return 1
    if node.id == "qc_inputs":
        return 1
    return 0


def _lane_numeric_suffix(lane: str) -> int:
    suffix = lane.split(":", 1)[1] if ":" in lane else "0"
    try:
        return int(suffix)
    except ValueError:
        return 0


def _reorderable_signal_lanes(graph: PipelineGraph) -> list[str]:
    lanes: list[str] = []
    seen: set[str] = set()
    for node in graph.nodes:
        if not node.lane.startswith("signal:"):
            continue
        if node.stage_type == "signal_lane_summary":
            continue
        if node.lane in seen:
            continue
        lanes.append(node.lane)
        seen.add(node.lane)
    return lanes


def _lane_display_title(graph: PipelineGraph | None, lane: str) -> str:
    if graph is None:
        return lane
    for node in graph.nodes:
        if node.lane != lane:
            continue
        signal = str(node.metadata.get("signal", "")).strip()
        if signal:
            return signal
        if node.stage_type == "signal_selection":
            return node.title
    return lane


def _lane_signal_order(graph: PipelineGraph, lane_order: Sequence[str]) -> list[str]:
    lane_to_signal = _lane_signal_map(graph)
    return [lane_to_signal[lane] for lane in lane_order if lane in lane_to_signal]


def _lane_signal_map(graph: PipelineGraph) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for node in graph.nodes:
        if not node.lane.startswith("signal:"):
            continue
        signal = str(node.metadata.get("signal", "")).strip()
        if signal and node.lane not in mapping:
            mapping[node.lane] = signal
    return mapping


def _lane_storage_key(graph: PipelineGraph) -> str:
    return str(graph.metadata.get("active_recording") or "__global__")


def _stored_lane_order_for_graph(state: Any, graph: PipelineGraph) -> list[str]:
    raw = getattr(state, _LANE_SIGNAL_ORDER_ATTR, None)
    if not raw:
        return []
    storage_key = _lane_storage_key(graph)
    if isinstance(raw, Mapping):
        stored_signals = raw.get(storage_key, ())
    else:
        stored_signals = raw
    if isinstance(stored_signals, str):
        stored_signals = (stored_signals,)
    if not isinstance(stored_signals, (list, tuple, set)):
        return []

    lane_by_signal = {signal: lane for lane, signal in _lane_signal_map(graph).items()}
    ordered: list[str] = []
    for value in stored_signals:
        signal = str(value or "").strip()
        lane = lane_by_signal.get(signal)
        if lane and lane not in ordered:
            ordered.append(lane)
    return ordered


def _store_lane_order_for_graph(
    state: Any,
    graph: PipelineGraph,
    lane_order: Sequence[str],
) -> None:
    signal_order = _lane_signal_order(graph, lane_order)
    storage_key = _lane_storage_key(graph)
    raw = getattr(state, _LANE_SIGNAL_ORDER_ATTR, None)
    if isinstance(raw, Mapping):
        stored = dict(raw)
    else:
        stored = {}
    stored[storage_key] = signal_order
    try:
        setattr(state, _LANE_SIGNAL_ORDER_ATTR, stored)
    except Exception:
        return


def _clear_lane_order_for_graph(state: Any, graph: PipelineGraph) -> bool:
    raw = getattr(state, _LANE_SIGNAL_ORDER_ATTR, None)
    if not isinstance(raw, Mapping):
        return False
    storage_key = _lane_storage_key(graph)
    stored = dict(raw)
    removed = storage_key in stored
    stored.pop(storage_key, None)
    try:
        setattr(state, _LANE_SIGNAL_ORDER_ATTR, stored)
    except Exception:
        return False
    return removed


def _encode_lane_order_json(value: Any) -> str:
    if not isinstance(value, Mapping):
        value = {}
    clean: dict[str, list[str]] = {}
    for key, signals in value.items():
        if isinstance(signals, str):
            signals = (signals,)
        if not isinstance(signals, (list, tuple, set)):
            continue
        ordered = [str(signal) for signal in signals if str(signal)]
        if ordered:
            clean[str(key)] = ordered
    return json.dumps(clean, sort_keys=True)


def _decode_lane_order_json(value: Any) -> dict[str, list[str]]:
    if not value:
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, ValueError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    clean: dict[str, list[str]] = {}
    for key, signals in payload.items():
        if isinstance(signals, str):
            signals = (signals,)
        if not isinstance(signals, (list, tuple, set)):
            continue
        ordered = [str(signal) for signal in signals if str(signal)]
        if ordered:
            clean[str(key)] = ordered
    return clean


def _node_position_storage_key(graph: PipelineGraph) -> str:
    return f"{_lane_storage_key(graph)}|{graph.mode}"


def _stored_node_positions_for_graph(
    state: Any,
    graph: PipelineGraph,
) -> dict[str, QPointF]:
    raw = getattr(state, _NODE_POSITIONS_ATTR, None)
    if not isinstance(raw, Mapping):
        return {}
    positions = raw.get(_node_position_storage_key(graph), {})
    if not isinstance(positions, Mapping):
        return {}
    clean: dict[str, QPointF] = {}
    for node_id, value in positions.items():
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            continue
        try:
            x = float(value[0])
            y = float(value[1])
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            clean[str(node_id)] = QPointF(x, y)
    return clean


def _store_node_position_for_graph(
    state: Any,
    graph: PipelineGraph,
    node_id: str,
    position: QPointF,
) -> None:
    storage_key = _node_position_storage_key(graph)
    raw = getattr(state, _NODE_POSITIONS_ATTR, None)
    stored = dict(raw) if isinstance(raw, Mapping) else {}
    graph_positions = dict(stored.get(storage_key, {}))
    graph_positions[str(node_id)] = [
        round(float(position.x()), 1),
        round(float(position.y()), 1),
    ]
    stored[storage_key] = graph_positions
    try:
        setattr(state, _NODE_POSITIONS_ATTR, stored)
    except Exception:
        return


def _clear_node_positions_for_graph(state: Any, graph: PipelineGraph) -> bool:
    raw = getattr(state, _NODE_POSITIONS_ATTR, None)
    if not isinstance(raw, Mapping):
        return False
    storage_key = _node_position_storage_key(graph)
    stored = dict(raw)
    removed = storage_key in stored
    stored.pop(storage_key, None)
    try:
        setattr(state, _NODE_POSITIONS_ATTR, stored)
    except Exception:
        return False
    return removed


def _encode_node_positions_json(value: Any) -> str:
    if not isinstance(value, Mapping):
        value = {}
    clean: dict[str, dict[str, list[float]]] = {}
    for key, positions in value.items():
        if not isinstance(positions, Mapping):
            continue
        node_positions: dict[str, list[float]] = {}
        for node_id, coords in positions.items():
            if not isinstance(coords, (list, tuple)) or len(coords) != 2:
                continue
            try:
                x = float(coords[0])
                y = float(coords[1])
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                node_positions[str(node_id)] = [round(x, 1), round(y, 1)]
        if node_positions:
            clean[str(key)] = node_positions
    return json.dumps(clean, sort_keys=True)


def _decode_node_positions_json(value: Any) -> dict[str, dict[str, list[float]]]:
    if not value:
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, ValueError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    clean: dict[str, dict[str, list[float]]] = {}
    for key, positions in payload.items():
        if not isinstance(positions, Mapping):
            continue
        node_positions: dict[str, list[float]] = {}
        for node_id, coords in positions.items():
            if not isinstance(coords, (list, tuple)) or len(coords) != 2:
                continue
            try:
                x = float(coords[0])
                y = float(coords[1])
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                node_positions[str(node_id)] = [round(x, 1), round(y, 1)]
        if node_positions:
            clean[str(key)] = node_positions
    return clean


def _encode_int_list_json(value: Any) -> str:
    if not isinstance(value, (list, tuple)):
        value = []
    clean: list[int] = []
    for item in value:
        try:
            number = int(item)
        except (TypeError, ValueError, OverflowError):
            continue
        if number >= 0:
            clean.append(number)
    return json.dumps(clean)


def _decode_int_list_json(value: Any) -> list[int]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        payload = value
    else:
        try:
            payload = json.loads(str(value))
        except (TypeError, ValueError):
            return []
    if not isinstance(payload, (list, tuple)):
        return []
    clean: list[int] = []
    for item in payload:
        try:
            number = int(item)
        except (TypeError, ValueError, OverflowError):
            return []
        if number < 0:
            return []
        clean.append(number)
    return clean


def _encode_viewport_states_json(value: Any) -> str:
    if not isinstance(value, Mapping):
        value = {}
    clean: dict[str, dict[str, Any]] = {}
    for key, state in value.items():
        if not isinstance(state, Mapping):
            continue
        center = state.get("center")
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            continue
        try:
            x = float(center[0])
            y = float(center[1])
            scale = float(state.get("scale", 0))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(scale) and scale > 0:
            clean[str(key)] = {
                "center": [round(x, 1), round(y, 1)],
                "scale": round(scale, 4),
            }
    return json.dumps(clean, sort_keys=True)


def _decode_viewport_states_json(value: Any) -> dict[str, dict[str, Any]]:
    if not value:
        return {}
    try:
        payload = json.loads(str(value))
    except (TypeError, ValueError):
        return {}
    if not isinstance(payload, Mapping):
        return {}
    clean: dict[str, dict[str, Any]] = {}
    for key, state in payload.items():
        if not isinstance(state, Mapping):
            continue
        center = state.get("center")
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            continue
        try:
            x = float(center[0])
            y = float(center[1])
            scale = float(state.get("scale", 0))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(scale) and scale > 0:
            clean[str(key)] = {
                "center": [round(x, 1), round(y, 1)],
                "scale": round(scale, 4),
            }
    return clean


def _settings_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    if value is None:
        return default
    return bool(value)


def _profile_names_from_state(state: Any) -> list[str]:
    profiles = getattr(state, "detection_profiles", {}) or {}
    if callable(profiles):
        profiles = profiles()
    if isinstance(profiles, Mapping):
        return [str(name) for name in profiles.keys() if str(name)]
    return []


def _tier1_preset_categories_for_node(
    graph: PipelineGraph | None,
    node: PipelineNode | None,
) -> tuple[str, ...]:
    if node is None:
        return ()
    if node.stage_type == "tier1_raw_channel":
        category = str(node.metadata.get("tier1_category", "")).strip().lower()
        return (category,) if category else ()
    if node.stage_type == "tier1_preset":
        category = str(node.metadata.get("tier1_category", "")).strip().lower()
        return (category,) if category else ()
    if node.stage_type == "tier1_processing":
        categories = []
        if graph is not None:
            raw = graph.metadata.get("tier1_categories", ())
            if isinstance(raw, str):
                raw = (raw,)
            if isinstance(raw, (list, tuple, set)):
                categories = [str(item).strip().lower() for item in raw if str(item).strip()]
        return tuple(categories)
    return ()


def _current_profile_for_signal(state: Any, signal_name: str) -> str:
    profile_map = getattr(state, "signal_profile_map", {}) or {}
    if callable(profile_map):
        profile_map = profile_map()
    if isinstance(profile_map, Mapping):
        return str(profile_map.get(signal_name, "") or "")
    return ""


def _configure_button_tooltip(action: str | None) -> str:
    if not action:
        return "No direct action is available for this node."
    lines = [
        _button_text_for_action(action),
        "Shortcut: Enter",
    ]
    if not _owner_action_supported(action):
        lines.append("Blocked: this owner action is not registered in Pipeline Studio.")
    hint = _action_hint_for_action(action)
    if hint:
        lines.append(f"Owner: {hint}")
    return "\n".join(lines)


def _owner_action_supported(action: str | None) -> bool:
    return bool(action) and action in _SUPPORTED_OWNER_ACTIONS


def _next_step_reason(node: PipelineNode | None) -> str:
    if node is None:
        return ""
    status = _STATUS_LABELS.get(node.status, node.status)
    if node.status == STATUS_READY:
        return f"{node.title} is the first ready workflow step with an owner action."
    if node.status == STATUS_STALE:
        return f"{node.title} is stale; rerun its owner action to refresh downstream state."
    if node.status == STATUS_NOT_CONFIGURED:
        return f"{node.title} needs configuration before the pipeline can continue."
    if node.status == STATUS_WARNING:
        return f"{node.title} has warnings and is the first workflow step needing review."
    if node.status == STATUS_BLOCKED:
        return f"{node.title} is blocked and is the first workflow step that can resolve the block."
    if node.status == STATUS_FAILED:
        return f"{node.title} failed last time and is the first workflow step that can be retried."
    return f"{node.title} is the first actionable workflow step with status {status}."


def _next_button_tooltip(node: PipelineNode) -> str:
    status = _STATUS_LABELS.get(node.status, node.status)
    lines = [
        f"{node.title}: {status}",
        node.subtitle,
        f"Why next: {_next_step_reason(node)}",
        f"Action: {_button_text_for_action(node.owner_action)}",
    ]
    if node.owner_action not in _SUPPORTED_OWNER_ACTIONS:
        lines.append(
            "Blocked: this owner action is not registered in Pipeline Studio."
        )
    hint = _action_hint_for_action(node.owner_action)
    if hint:
        lines.append(f"Owner: {hint}")
    if node.owner_action in _SUPPORTED_OWNER_ACTIONS:
        profile = _NEXT_ACTION_PROFILES.get(node.owner_action, _DEFAULT_NEXT_ACTION_PROFILE)
        effects = _string_tuple(profile.get("expected_effects", ()))
        if effects:
            lines.append(f"Preview: {effects[0]}")
        lines.append("Pipeline Studio delegates; it does not bypass existing owners.")
    for warning in node.warnings[:3]:
        lines.append(f"Warning: {warning}")
    hidden = len(node.warnings) - 3
    if hidden > 0:
        lines.append(f"+{hidden} more warning(s)")
    lines.append("Shortcut: Ctrl+Enter")
    return "\n".join(str(line) for line in lines if str(line))


def _action_search_text(action: str | None) -> str:
    if not action:
        return ""
    return " ".join(
        part
        for part in (
            action,
            _button_text_for_action(action),
            _action_hint_for_action(action),
            _short_button_text_for_action(action),
        )
        if part
    )



def _escape_line(line: Any) -> str:
    text = str(line)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _draw_wrapped_text(
    painter: QPainter,
    rect: QRectF,
    text: Any,
    alignment: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignLeft,
) -> None:
    painter.drawText(
        rect,
        alignment | Qt.TextFlag.TextWordWrap,
        str(text),
    )


def _wrapped_text_lines(
    text: Any,
    metrics: QFontMetrics,
    width: float,
    *,
    max_lines: int,
) -> list[str]:
    """Return whole wrapped lines that fit the given width.

    ``QPainter.drawText(..., TextWordWrap)`` clips partial lines when the
    rectangle is too short. Node cards need a stronger guarantee: draw only
    complete lines inside the fixed card, and leave the full text in the node
    tooltip/inspector.
    """

    limit = max(0, int(max_lines))
    if limit <= 0:
        return []
    max_width = max(24, int(width))
    lines: list[str] = []
    for raw_part in str(text or "").splitlines() or [""]:
        words = raw_part.strip().split()
        if not words:
            continue
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if current and metrics.horizontalAdvance(candidate) > max_width:
                lines.append(current)
                if len(lines) >= limit:
                    return lines
                current = _fit_single_word(word, metrics, max_width)
            else:
                current = candidate
        if current:
            lines.append(current)
            if len(lines) >= limit:
                return lines
    return lines[:limit]


def _fit_single_word(word: str, metrics: QFontMetrics, max_width: int) -> str:
    """Fit a long unbreakable token into one line as a last resort."""

    if metrics.horizontalAdvance(word) <= max_width:
        return word
    return metrics.elidedText(word, Qt.TextElideMode.ElideRight, max_width)


def _draw_text_line_block(
    painter: QPainter,
    rect: QRectF,
    text: Any,
    *,
    max_lines: int,
    vertical_align: str = "top",
) -> None:
    """Draw wrapped text as full visible lines without rectangular clipping."""

    metrics = painter.fontMetrics()
    lines = _wrapped_text_lines(
        text,
        metrics,
        rect.width(),
        max_lines=max_lines,
    )
    if not lines:
        return
    line_height = max(1, metrics.lineSpacing())
    total_height = line_height * len(lines)
    y = rect.y()
    if vertical_align == "center":
        y += max(0.0, (rect.height() - total_height) / 2.0)
    for line in lines:
        painter.drawText(
            QRectF(rect.x(), y, rect.width(), line_height),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            line,
        )
        y += line_height
