"""Read-only sample inputs for a selected recording-wide segment mean."""

import csv
import io

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDialogButtonBox, QHeaderView, QLabel,
    QTableView, QVBoxLayout,
)

from nova_services.interpolation import reviewed_interpolation_mask
from nova_services.qc_review_policy import qc_check_display_name
from nova_services.segment_source import shift_segment_for_source
from nova_services.segments import compute_segment_masks, mean_input_sha256
from nova_services.user_exclusions import signal_exclusion_regions


class SegmentSamplesModel(QAbstractTableModel):
    headers = ("Signal time (s)", "Original value", "Analysis value", "Used in mean", "Evidence")

    def __init__(self, signal, result, qc_mask, check_masks, exclusions, source_delays):
        super().__init__()
        if "segment_local_processing" in result.metadata:
            raise ValueError("This result used a separately processed segment.")
        signal_id = signal.signal_id
        segment = shift_segment_for_source(result.segment_def, signal.source, source_delays)
        if segment is None:
            raise ValueError("The segment has no overlap with this signal.")
        segment.validate()

        def boolean_mask(values):
            mask = np.asarray(values)
            if mask.shape != signal.x_time_sec.shape or mask.dtype.kind != "b":
                raise ValueError("A QC mask does not match the signal time axis.")
            return mask

        qc = boolean_mask(qc_mask) if qc_mask is not None else None
        native_exclusions = signal_exclusion_regions(
            exclusions, signal_id, (source_delays or {}).get(signal.source, 0.0),
        )
        masks = compute_segment_masks(signal, segment, qc, native_exclusions)
        scope = masks["in_segment"]
        values = signal.y_original if signal.y_cleaned is None else signal.y_cleaned
        self.times = signal.x_time_sec[scope]
        self.original = signal.y_original[scope]
        self.values = values[scope]
        self.used = masks["valid_mask"][scope]
        self.used_rows = np.flatnonzero(self.used)
        self.included_only = False

        included = self.values[self.used]
        fingerprint = mean_input_sha256(self.times[self.used], included)
        stored = result.metadata.get("mean_input_sha256_by_signal", {}).get(signal_id)
        stats = result.signal_stats[signal_id]
        self.mean = float(np.mean(included)) if included.size else None
        stored_mean = stats.get("mean")
        same_mean = (
            self.mean == stored_mean if included.size
            else stored_mean is None or np.isnan(stored_mean)
        )
        count_keys = ("n_total", "n_valid", "n_excluded", "n_missing_anchor")
        if (stored != fingerprint or not same_mean
                or any(stats.get(key) != masks[key] for key in count_keys)):
            raise ValueError("The current samples differ from the saved result. Refresh results (F7).")

        self.reasons = {"Missing": masks["missing_anchor_mask"][scope]}
        if signal.outlier_flags is not None:
            self.reasons["Detection or manual flag"] = signal.outlier_flags[scope]
        self.reasons["User exclusion region"] = masks["user_excluded_mask"][scope]
        if qc is not None:
            unattributed = qc[scope]
            for name, mask in check_masks.items():
                flags = boolean_mask(mask)[scope]
                if np.any(flags):
                    self.reasons[qc_check_display_name(name)] = flags
                    unattributed &= ~flags
            if np.any(unattributed):
                self.reasons["QC flag (rule unavailable)"] = unattributed
        if signal.interpolation_eligible_mask is not None:
            self.reasons["Interpolated value"] = reviewed_interpolation_mask(signal)[scope] & self.used

    def set_included_only(self, enabled):
        self.beginResetModel()
        self.included_only = enabled
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0
        return len(self.used_rows) if self.included_only else len(self.times)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def _value(self, row, column):
        index = self.used_rows[row] if self.included_only else row
        if column < 3:
            number = (self.times, self.original, self.values)[column][index]
            return str(float(number)) if np.isfinite(number) else ""
        if column == 3:
            return "Yes" if self.used[index] else "No"
        return ", ".join(label for label, flags in self.reasons.items() if flags[index])

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role == Qt.ItemDataRole.DisplayRole:
            return self._value(index.row(), index.column())
        return None

    def copy_shown_rows(self):
        output = io.StringIO(newline="")
        writer = csv.writer(output, dialect="excel-tab")
        writer.writerow(self.headers)
        for row in range(self.rowCount()):
            writer.writerow(self._value(row, column) for column in range(len(self.headers)))
        QApplication.clipboard().setText(output.getvalue())


class SegmentSamplesDialog(QDialog):
    def __init__(self, model, segment_name, signal_id, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"{segment_name} · {signal_id} · Segment samples")
        self.resize(860, 480)
        model.setParent(self)
        layout = QVBoxLayout(self)
        mean = str(model.mean) if model.mean is not None else "unavailable"
        label = QLabel(f"{len(model.used_rows):,} of {len(model.times):,} samples used in mean · Mean {mean}")
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(label)
        included = QCheckBox("Show included samples only")
        included.toggled.connect(model.set_included_only)
        layout.addWidget(included)
        table = QTableView()
        table.setModel(model)
        table.horizontalHeader().setStretchLastSection(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table.setColumnWidth(0, 130)
        layout.addWidget(table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        copy = buttons.addButton("Copy shown rows", QDialogButtonBox.ButtonRole.ActionRole)
        copy.clicked.connect(model.copy_shown_rows)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
