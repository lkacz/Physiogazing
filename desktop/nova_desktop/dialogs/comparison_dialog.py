"""
Multi-Recording Comparison Dialog.

Three-tab view for comparing statistics across all recordings in a study:
1. Statistics Table — sortable, with outlier highlighting
2. Box Plots — matplotlib-based distribution view
3. Trend View — pyqtgraph line plot across recording index
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.color_contrast import (
    apply_table_item_background,
    install_contrast_aware_table_delegate,
)

logger = logging.getLogger(__name__)

_OUTLIER_BG = QColor("#4a2020")  # dark red tint for outlier cells


class _NumericTableItem(QTableWidgetItem):
    """QTableWidgetItem that sorts numerically, not lexicographically."""

    def __lt__(self, other: QTableWidgetItem) -> bool:
        try:
            return float(self.text()) < float(other.text())
        except (TypeError, ValueError):
            return super().__lt__(other)


class ComparisonDialog(QDialog):
    """Cross-recording comparison view.

    Parameters
    ----------
    study : StudyFile
    analysis_state : dict
    signals : list[str]
        Available signal IDs (from study_selected_signals or all_study_signals).
    stale_recordings : set[str]
        Recording IDs with stale segment results.
    current_recording_id : str
        The currently-loaded recording (highlighted in charts).
    """

    def __init__(
        self,
        study: Any,
        analysis_state: dict[str, Any],
        signals: list[str],
        stale_recordings: set[str] | None = None,
        current_recording_id: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Compare Recordings")
        self.setMinimumSize(800, 500)
        self._study = study
        self._analysis_state = analysis_state
        self._signals = signals
        self._stale = stale_recordings or set()
        self._current_rec = current_recording_id
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Segment selector
        from nova_services.comparison_service import (
            collect_available_segment_names,
        )
        seg_names = collect_available_segment_names(
            self._study, self._analysis_state,
        )

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Segment:"))
        self._seg_combo = QComboBox()
        self._seg_combo.addItems(seg_names if seg_names else ["(none)"])
        self._seg_combo.currentTextChanged.connect(self._on_segment_changed)
        self._seg_combo.setToolTip(
            "Segment whose statistics are compared across every recording in the study.\n"
            "\n"
            "In simple words: pick the time window (e.g. baseline, task, recovery) you want "
            "to compare across participants.\n"
            "\n"
            "Only segments that exist in at least one recording appear in this list. If a "
            "recording does not define this segment, its row shows N/A for all signal values. "
            "Segments marked with the stale ⚠ indicator in the table have out-of-date "
            "computed metrics — refresh results on those recordings to update them."
        )
        selector_row.addWidget(self._seg_combo)

        selector_row.addWidget(QLabel("Metric:"))
        self._metric_combo = QComboBox()
        self._metric_combo.addItems(["mean", "sd", "cv", "median", "arv"])
        self._metric_combo.currentTextChanged.connect(self._on_metric_changed)
        self._metric_combo.setToolTip(
            "Which per-segment summary statistic is shown for each signal.\n"
            "\n"
            "In simple words: pick what number to compare — the average, the spread, or the "
            "typical middle value.\n"
            "\n"
            "• mean   — arithmetic mean of valid (post-QC) values in the segment.\n"
            "• sd     — sample standard deviation (SD).\n"
            "• cv     — 100 × SD / mean (%), available only for a documented ratio-scale "
            "signal with nonnegative retained values and a positive mean. It is not "
            "automatically comparable across different measurement constructs.\n"
            "• median — 50th percentile; robust to outliers.\n"
            "• arv    — Mena Average Real Variability for beat-to-beat blood pressure; "
            "other signals use a separately named mean absolute successive difference. "
            "Both depend on the declared gap-handling rule."
        )
        selector_row.addWidget(self._metric_combo)

        selector_row.addStretch()
        layout.addLayout(selector_row)

        # Tabs
        self._tabs = QTabWidget()
        self._table_tab = QWidget()
        self._box_tab = QWidget()
        self._trend_tab = QWidget()
        self._tabs.addTab(self._table_tab, "Statistics Table")
        self._tabs.addTab(self._box_tab, "Box Plots")
        self._tabs.addTab(self._trend_tab, "Trend View")
        self._tabs.setTabToolTip(
            0,
            "Sortable numeric table — one row per recording, one column per signal.\n"
            "Click a column header to sort. Cells flagged as outliers (|z-score| > 2 within "
            "that signal's column) are tinted dark red. N/A = metric could not be computed "
            "for that recording/segment/signal combination.",
        )
        self._tabs.setTabToolTip(
            1,
            "Box-plot distribution of the selected metric across all recordings for each "
            "signal. Uses matplotlib's default whiskers (1.5 × IQR). Points beyond the "
            "|z-score| > 2 threshold are marked individually. Good for spotting outlier "
            "participants at a glance.",
        )
        self._tabs.setTabToolTip(
            2,
            "Line view of the selected metric across recordings in study-ordered sequence "
            "(useful for time-ordered or dose-response studies). Each line is one signal; "
            "the x-axis is recording index, not calendar time.",
        )
        layout.addWidget(self._tabs)

        # Build table tab layout
        self._table_layout = QVBoxLayout(self._table_tab)
        self._table_widget = QTableWidget()
        install_contrast_aware_table_delegate(self._table_widget)
        self._table_widget.setToolTip(
            "Per-recording statistics for the selected Segment × Metric.\n"
            "Rows are recordings (Label + Participant columns identify each); subsequent "
            "columns are one per signal. Review column shows approval status; Stale ⚠ marks "
            "recordings whose segment results are out of date — refresh results there "
            "to update them. Outlier cells (|z| > 2 within the column) are tinted dark red."
        )
        self._table_layout.addWidget(self._table_widget)

        # Build box plot tab
        self._box_layout = QVBoxLayout(self._box_tab)

        # Build trend tab
        self._trend_layout = QVBoxLayout(self._trend_tab)

        # Initial populate
        if seg_names:
            self._refresh_data()

    def _on_segment_changed(self, _text: str) -> None:
        self._refresh_data()

    def _on_metric_changed(self, _text: str) -> None:
        self._refresh_data()

    def _refresh_data(self) -> None:
        segment_name = self._seg_combo.currentText()
        metric = self._metric_combo.currentText()
        if not segment_name or segment_name == "(none)":
            return

        from nova_services.comparison_service import (
            collect_cross_recording_stats,
        )
        df = collect_cross_recording_stats(
            self._study,
            self._analysis_state,
            self._signals,
            segment_name,
            metric,
        )
        self._populate_table(df, metric)
        self._populate_box_plot(df, metric)
        self._populate_trend(df, metric)

    # ── Table ──────────────────────────────────────────────────────

    def _populate_table(self, df: pd.DataFrame, metric: str) -> None:
        meta_cols = ["recording_id", "participant", "session", "label",
                     "_stale", "_review_status"]
        sig_cols = [c for c in df.columns if c not in meta_cols]

        self._table_widget.setSortingEnabled(False)
        self._table_widget.clear()
        self._table_widget.setRowCount(len(df))
        display_cols = ["Label", "Participant", "Review", "Stale"] + sig_cols
        self._table_widget.setColumnCount(len(display_cols))
        self._table_widget.setHorizontalHeaderLabels(display_cols)

        # Compute per-signal mean and SD for outlier highlighting
        sig_means = {}
        sig_stds = {}
        for col in sig_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            sig_means[col] = vals.mean()
            sig_stds[col] = vals.std()

        for row_idx in range(len(df)):
            row = df.iloc[row_idx]

            # Label
            item = QTableWidgetItem(str(row.get("label", "")))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table_widget.setItem(row_idx, 0, item)

            # Participant
            item = QTableWidgetItem(str(row.get("participant", "")))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table_widget.setItem(row_idx, 1, item)

            # Review
            item = QTableWidgetItem(str(row.get("_review_status", "")))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table_widget.setItem(row_idx, 2, item)

            # Stale — use the passed-in stale set (comparison_service
            # cannot access transient app_state context).
            rec_id = str(row.get("recording_id", ""))
            stale_val = "\u26a0" if (row.get("_stale") or rec_id in self._stale) else ""
            item = QTableWidgetItem(stale_val)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table_widget.setItem(row_idx, 3, item)

            # Signal values — use numeric sort item
            for col_idx, col in enumerate(sig_cols, start=4):
                val = row.get(col)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    text = "N/A"
                else:
                    try:
                        text = f"{float(val):.4f}"
                    except (TypeError, ValueError):
                        text = str(val)
                item = _NumericTableItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                # Outlier highlighting (>2 SD from mean)
                try:
                    numeric_val = float(val) if val is not None else np.nan
                except (TypeError, ValueError):
                    numeric_val = np.nan
                if (
                    np.isfinite(numeric_val)
                    and col in sig_means
                    and np.isfinite(sig_means[col])
                    and sig_stds.get(col, 0) > 0
                ):
                    z = abs(numeric_val - sig_means[col]) / sig_stds[col]
                    if z > 2.0:
                        apply_table_item_background(item, _OUTLIER_BG)
                self._table_widget.setItem(row_idx, col_idx, item)

        self._table_widget.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self._table_widget.setSortingEnabled(True)

    # ── Box Plots ──────────────────────────────────────────────────

    def _populate_box_plot(self, df: pd.DataFrame, metric: str) -> None:
        # Clear existing — close matplotlib figures to prevent leaks
        import matplotlib.pyplot as _plt
        while self._box_layout.count():
            child = self._box_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                fig = getattr(w, "figure", None)
                if fig is not None:
                    _plt.close(fig)
                w.deleteLater()

        meta_cols = {"recording_id", "participant", "session", "label",
                     "_stale", "_review_status"}
        sig_cols = [c for c in df.columns if c not in meta_cols]
        if not sig_cols:
            self._box_layout.addWidget(QLabel("No signal data available"))
            return

        try:
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=(8, 4), dpi=100)
            fig.patch.set_facecolor("#2b2b2b")
            ax = fig.add_subplot(111)
            ax.set_facecolor("#333333")

            data = []
            labels = []
            for col in sig_cols:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().values
                if len(vals) > 0:
                    data.append(vals)
                    labels.append(col)

            if data:
                # Use z-score > 2 as outlier criterion (consistent with
                # table highlighting).  The default matplotlib IQR rule
                # flags different points, creating a dual reality.
                def _z_flier_range(d: np.ndarray) -> tuple[float, float]:
                    m = float(np.mean(d))
                    if len(d) < 2:
                        return (m - 1.0, m + 1.0)
                    s = float(np.std(d, ddof=1))
                    if not np.isfinite(s) or s <= 0:
                        return (m - 1.0, m + 1.0)
                    return (m - 2.0 * s, m + 2.0 * s)

                whisker_ranges = [_z_flier_range(d) for d in data]
                boxplot_kwargs = {
                    "patch_artist": True,
                    "whis": (0, 100),  # disable IQR-based whiskers
                    "boxprops": dict(facecolor="#4a9eff", color="#aaa"),
                    "whiskerprops": dict(color="#aaa"),
                    "capprops": dict(color="#aaa"),
                    "medianprops": dict(color="#ff9800"),
                    "flierprops": dict(
                        marker="o",
                        markerfacecolor="#f44336",
                        markersize=4,
                    ),
                }
                try:
                    ax.boxplot(data, tick_labels=labels, **boxplot_kwargs)
                except TypeError as exc:
                    if "tick_labels" not in str(exc):
                        raise
                    ax.boxplot(data, labels=labels, **boxplot_kwargs)
                # Manually add z-score outlier markers
                for i_d, d in enumerate(data):
                    lo, hi = whisker_ranges[i_d]
                    outliers = d[(d < lo) | (d > hi)]
                    if len(outliers) > 0:
                        ax.plot(
                            [i_d + 1] * len(outliers), outliers,
                            "o", color="#f44336", markersize=4,
                        )
                ax.tick_params(colors="#ccc")
                ax.set_ylabel(metric, color="#ccc")
                ax.set_title(f"{metric.upper()} by Signal", color="#e0e0e0")
                for spine in ax.spines.values():
                    spine.set_color("#555")

            fig.tight_layout()
            canvas = FigureCanvasQTAgg(fig)
            self._box_layout.addWidget(canvas)
        except ImportError:
            self._box_layout.addWidget(
                QLabel("matplotlib not available for box plots")
            )

    # ── Trend View ─────────────────────────────────────────────────

    def _populate_trend(self, df: pd.DataFrame, metric: str) -> None:
        while self._trend_layout.count():
            child = self._trend_layout.takeAt(0)
            w = child.widget()
            if w is not None:
                close = getattr(w, "close", None)
                if callable(close):
                    close()
                w.deleteLater()

        meta_cols = {"recording_id", "participant", "session", "label",
                     "_stale", "_review_status"}
        sig_cols = [c for c in df.columns if c not in meta_cols]
        if not sig_cols:
            self._trend_layout.addWidget(QLabel("No signal data available"))
            return

        try:
            import pyqtgraph as pg

            plot_widget = pg.PlotWidget()
            plot_widget.setBackground("#2b2b2b")
            plot_widget.setLabel("bottom", "Recording Index")
            plot_widget.setLabel("left", metric)
            plot_widget.addLegend()

            colors = ["#4a9eff", "#4caf50", "#ff9800", "#f44336",
                      "#9c27b0", "#00bcd4", "#ffeb3b", "#e91e63"]
            x = np.arange(len(df))

            for i, col in enumerate(sig_cols):
                vals = pd.to_numeric(df[col], errors="coerce").values
                if not np.isfinite(vals).any():
                    continue
                color = colors[i % len(colors)]
                pen = pg.mkPen(color, width=2)
                plot_widget.plot(
                    x, vals, pen=pen, symbol="o", symbolSize=6,
                    symbolBrush=color, name=col, connect="finite",
                )

            self._trend_layout.addWidget(plot_widget)
        except ImportError:
            self._trend_layout.addWidget(
                QLabel("pyqtgraph not available for trend view")
            )
