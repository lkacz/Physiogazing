"""Use the study Poincaré plot on one Finapres signal's native sampling clock."""

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QToolTip

from nova_desktop.widgets.poincare_panel import (
    PoincarePanel,
    poincare_skip_reason,
    prv_ibi_bounds_for_signal,
)
from nova_research.segmenting.contracts import SegmentDef
from nova_research.signal_registry import SignalCategory
from nova_services.poincare import native_poincare_data
from nova_services.segments import _classify_signal
from nova_services.signal_model import SignalSeries


class FinapresPoincarePanel(PoincarePanel):
    native_sample_selected = Signal(str, int)
    corrections_requested = Signal(str, object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.segments_only = QCheckBox("Segments only")
        self.segments_only.setToolTip(
            "Show only consecutive pairs with both beats in the same analysis segment. "
            "Overlapping segments count each pair once. A focused segment or bin takes priority. "
            "Choose Show whole session to change this filter."
        )
        footer = QHBoxLayout()
        self.layout().removeWidget(self._flag_summary_label)
        footer.addWidget(self.segments_only)
        footer.addWidget(self._flag_summary_label, 1)
        self.layout().addLayout(footer)
        self._native_indices = np.array([], dtype=int)
        self._linked_sample = None
        self._editable = False
        self.point_selected.connect(self._select_native_sample)
        self.selection_action_requested.connect(self._request_native_edits)
        self._plot_widget.getViewBox().sigRangeChanged.connect(self._cancel_drag_on_zoom)

    def _cancel_drag_on_zoom(self, *_):
        if self._lasso_start_pos is not None:
            self._clear_lasso()

    def clear(self):
        super().clear()
        self._native_indices = np.array([], dtype=int)
        self._editable = False

    def set_signal(
        self,
        signal: SignalSeries | None,
        segment: SegmentDef | None = None,
        *,
        segments: tuple[SegmentDef, ...] | None = None,
        editable: bool = True,
        exclusion_regions=(),
    ) -> None:
        self.segments_only.setEnabled(segment is None)
        if signal is None:
            self.clear()
            return
        skip = poincare_skip_reason(signal, signal_id=signal.signal_id)
        if skip:
            self.show_message(signal.name, skip)
            return

        if segment is not None:
            scope = f"segment: {segment.name}"
            segments = (segment,)
        elif segments is None:
            scope = "whole recording"
        elif not segments:
            self.show_message(signal.name, "no analysis segments")
            return
        else:
            scope = f"{len(segments)} segment{'s' if len(segments) != 1 else ''}"
        data = native_poincare_data(
            signal, segments=segments, exclusion_regions=exclusion_regions,
        )
        values, excluded = data.values, data.excluded
        if len(values) < 2:
            self.show_message(signal.name, f"fewer than two samples in {scope}")
            return

        finite = np.isfinite(values)
        if not (finite[1:] & finite[:-1]).any():
            self.show_message(signal.name, f"no adjacent measured samples in {scope}")
            return

        summary = f"{np.count_nonzero(excluded)} excluded samples"
        if data.region_excluded.any():
            summary += f" ({np.count_nonzero(data.region_excluded)} in excluded time ranges)"
        if signal.y_cleaned is None:
            summary += ". Showing original values"
        self._native_indices = data.indices
        self._editable = editable and signal.y_cleaned is not None
        self.update_data(
            values,
            signal_name=signal.name,
            signal_id=signal.signal_id,
            outlier_mask=excluded,
            scope_label=scope,
            flag_summary=summary + ".",
            backend_metric_mode="prv_ms" if _classify_signal(signal) == SignalCategory.IBI else None,
            prv_ibi_bounds=prv_ibi_bounds_for_signal(signal),
        )

    def _select_native_sample(self, index):
        if 0 <= index < len(self._native_indices):
            native = self._native_indices[index]
            if native >= 0:
                self._linked_sample = int(native)
                self.native_sample_selected.emit(self._signal_id, int(native))

    def sync_native_sample(self, index):
        """Retire the pair highlight if the user moved to a different beat."""
        if self._selected_pair_index is not None and index != self._linked_sample:
            self.clear_selection(emit=False)

    def _lasso_pair_positions(self, polygon):
        # Match click navigation on decimated recordings. Statistical
        # calculations still use the full set of eligible pairs.
        inside = self._points_in_polygon(self._display_pair_x, self._display_pair_y, polygon)
        return self._display_pair_positions[inside]

    def _lasso_selection_label(self, payload):
        pairs = len(payload["pair_indices"])
        samples = len(payload["signal_indices"])
        return (f"{samples} sample{'s' if samples != 1 else ''} "
                f"from {pairs} displayed pair{'s' if pairs != 1 else ''}")

    def _prompt_lasso_action(self, selection_label, view_pos):
        if not self._editable:
            QToolTip.showText(QCursor.pos(), "Apply MAD and fill to enable sample corrections.", self)
            return None
        return super()._prompt_lasso_action(selection_label, view_pos)

    def _request_native_edits(self, payload):
        if not self._editable or payload["signal_id"] != self._signal_id:
            return
        indices = np.asarray(payload["signal_indices"], dtype=int)
        indices = indices[(indices >= 0) & (indices < len(self._native_indices))]
        native = self._native_indices[indices]
        native = np.unique(native[native >= 0])
        action = {"normal": "restore", "exclude": "exclude", "ectopic": "ectopic"}.get(payload["action"])
        if action and native.size:
            self.corrections_requested.emit(self._signal_id, native, action)
