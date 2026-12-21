"""Review a prepared LabChart catalog. Raw samples are read from the original ADI file."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QIODevice, QSaveFile, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from nova_desktop.widgets.segment_coverage_panel import SegmentOverview
from nova_desktop.widgets.trace_annotations import TraceAnnotations
from nova_research import belt_motion
from nova_research.parsers_adicht import AdichtReader
from nova_research.segmenting.contracts import SegmentDef
from nova_services.labchart_catalog import validated_timeline

STATUS = ("Unreviewed", "In review", "Check", "Reviewed", "Exclude")
TURQUOISE, AMBER, BLUE, PINK = "#54e2c4", "#ffbd67", "#83bdff", "#ff9199"


def _atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    file = QSaveFile(str(path))
    if not file.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    if file.write(content) != len(content) or not file.commit():
        raise OSError(file.errorString())


def _checked(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"{path.name} changed. Prepare the catalog again before reviewing."
            )


def _child(root, name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid catalog path")
    path = (root / name).resolve()
    if path.parent != root.resolve():
        raise ValueError("Unexpected catalog path")
    return path


def _note_path(root, item):
    key = item["key"]
    if not re.fullmatch(r"(?:\d+|f[0-9a-f]{16})_[0-9a-f]{16}", key):
        raise ValueError("Unexpected recording key")
    return root / "notes" / (key + ".json")


def load_note(root, item):
    path = _note_path(root, item)
    if not path.exists():
        return dict(
            signature=item["signature"],
            person_id=item["person_id"],
            status=STATUS[0],
            note="",
            minutes={},
        )
    payload = json.loads(path.read_bytes())
    if (
        payload.get("signature") != item["signature"]
        or payload.get("person_id") != item["person_id"]
        or payload.get("status") not in STATUS
        or not isinstance(payload.get("note"), str)
        or not isinstance(payload.get("minutes"), dict)
        or not all(isinstance(s, str) for s in payload["minutes"].values())
    ):
        raise ValueError(
            f"Cannot safely open notes in {path.name}. Check the saved file."
        )
    return payload


def save_note(root, item, note):
    if note["signature"] != item["signature"] or note["person_id"] != item["person_id"]:
        raise ValueError("These notes belong to another recording")
    payload = dict(
        note, source=item["file"], saved_utc=datetime.now(timezone.utc).isoformat()
    )
    _atomic(
        _note_path(root, item),
        json.dumps(payload, ensure_ascii=False, indent=2).encode(),
    )


def minute_key(row):
    if row.get("segment_id"):
        return f"{row['segment_id']}/{row['minute_in_phase']}"
    return f"{row['session_id']}/{row['phase_id']}/{row['minute_in_phase']}"


def issues(row):
    labels = []
    if row.get("ecg_flags"):
        labels.append("ECG")
    if row.get("motion_flags"):
        labels.append("XY")
    if row.get("resp_flags") and row["resp_flags"] != "irregular":
        labels.append("Belt")
    if abs(row.get("ecg_minus_pulse_bpm") or 0) > 5:
        labels.append("Pulse")
    return " ".join(labels)


def marker_label(row):
    if row.get("minute_label"):
        return row["minute_label"]
    if "game_minute" in row:  # Older catalogs predate display labels.
        counter = (
            f"{row['game_minute']:02d}"
            if row["game_minute"]
            else f"B{row['minute_in_phase']}"
        )
        return f"{row['session_id'][0].upper()} {counter}"
    return f"{row['phase_id']} {row['minute_in_phase']}"


def person_label(item):
    pid = item["person_id"]
    return f"{pid:03d}" if isinstance(pid, int) else str(pid)


def fmt(a, places=1):
    return "–" if a is None else f"{a:.{places}f}"


def phase_name(row):
    session = row["session_id"].replace("_", " ").title()
    phase = re.sub(r"(?<=[a-zA-Z])(?=\d)", " ", row["phase_id"].replace("_", " "))
    return f"{session} · {phase[:1].upper()}{phase[1:]}" + (
        " (incomplete)" if row.get("incomplete_phase") else ""
    )


def _windows(phases, minutes, rid):
    """Keep global row numbers when rendering a single acquisition block."""
    result = []
    summary = []
    for i, p in enumerate(phases):
        if p["record"] != rid:
            continue
        a, b = p["start_sec"], p["stop_sec"]
        name = phase_name(p)
        source = "api" if p.get("segment_id") else "markers"
        result.append(SegmentDef(f"phase-{i}", name, a, b, source))
        short = p["phase_id"].replace("_", " ")
        bins = [
            m
            for m in minutes
            if m["record"] == rid
            and m.get("minute_label")
            and m["session_id"] == p["session_id"]
            and m["phase_id"] == p["phase_id"]
            and a - 1e-6 <= m["start_sec"] < b
        ]
        if bins:
            first, last = (marker_label(m) for m in (bins[0], bins[-1]))
            short = first if first == last else f"{first}–{last.split()[-1]}"
            # A short run of numbered bins with a letter prefix can show
            # that prefix even when its full range would be elided.
            tag = re.sub(r"\d+$", "", first)
            if tag and tag[-1].isalpha() and last.startswith(tag) and first != last:
                short = tag
        summary.append(
            dict(
                start_sec=a,
                stop_sec=b,
                label=short,
                tooltip=f"{name}   {a:.6f}–{b:.6f} s",
            )
        )
    for j, m in enumerate(minutes):
        if m["record"] == rid:
            result.append(
                SegmentDef(
                    f"minute-{j}",
                    marker_label(m),
                    m["start_sec"],
                    m["stop_sec"],
                    "batch",
                )
            )
    return result, summary


def _rate_steps(data, offset):
    """The rate at the end of a detected cycle applies to that interval only."""
    t = data["breath_sec"]
    valid = data["breath_valid"][1:]
    intervals = np.diff(t)
    rates = np.full(intervals.size, np.nan)
    if "resp_bpm" in data:
        rates[valid] = data["resp_bpm"][1:][valid]
    else:
        np.divide(60.0, intervals, where=valid & (intervals > 0), out=rates)
    return np.repeat(t + offset, 2)[1:-1], np.repeat(rates, 2)


def _depth_values(raw, block, data):
    """Keep the original breath clock when opening a catalog made before depth."""
    if "resp" not in raw or "breath_sec" not in data:
        return None
    depth = data.get("resp_depth")
    if depth is None:
        depth = belt_motion.respiratory_depth(
            raw["resp"],
            block["channels"]["resp"]["fs"],
            data["breath_sec"],
            data["breath_valid"],
        )
    supported = data["breath_valid"] & np.isfinite(depth) & (depth > 0)
    return np.where(supported, depth, np.nan)


def _envelope(values, a, b, fs, offset, pixels):
    """Preserve both extrema in temporal order at overview scale."""
    stride = max(1, (b - a) // max(1, pixels))
    if stride < 3 or not np.isfinite(values[a:b]).all():
        return np.arange(a, b) / fs + offset, values[a:b]
    end = a + ((b - a) // stride) * stride
    data = values[a:end].reshape(-1, stride)
    origin = np.arange(a, end, stride)
    indices = np.stack([origin + data.argmin(axis=1), origin + data.argmax(axis=1)])
    indices = np.r_[np.sort(indices, axis=0).T.ravel(), np.arange(end, b)]
    return indices / fs + offset, values[indices]


class Traces(QWidget):
    """Synchronized views for one contiguous recording block at a time."""

    phase_clicked = Signal(int)
    minute_clicked = Signal(int)

    def __init__(self):
        super().__init__()
        self.raw = {}
        self.plots = {}
        self.curves = {}
        self.dots = {}
        self._linking = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        timeline = QHBoxLayout()
        timeline.setSpacing(0)
        self.overview = SegmentOverview()
        self.overview.segment_clicked.connect(self._choose_phase)
        title = QLabel("Full block")
        title.setFixedWidth(78)
        title.setStyleSheet("color:#b4cad8;")
        title.setToolTip("Click a coloured segment to fit its recorded time range.")
        timeline.addWidget(title)
        timeline.addWidget(self.overview, 1)
        layout.addLayout(timeline)
        for key, title, size in [
            ("ecg", "ECG • mV", 14),
            ("pressure", "AP • mmHg", 11),
            ("hr", "HR • bpm", 9),
            ("resp", "Belt • mV", 12),
            ("rate", "Resp/min", 9),
            ("depth", "Depth", 9),
            ("x", "X / Y • mV", 9),
            ("motion", "XY • mV", 9),
        ]:
            plot = pg.PlotWidget(background="#131d28")
            # Keep the rotated labels and bottom time axis legible with seven traces.
            plot.setMinimumHeight({"depth": 65, "motion": 82}.get(key, 54))
            plot.setLabel("left", title, color="#dbe8f3")
            plot.getAxis("left").setWidth(78)
            plot.getAxis("left").enableAutoSIPrefix(False)
            plot.getAxis("bottom").enableAutoSIPrefix(False)
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.setMouseEnabled(x=True, y=False)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.disableAutoRange()
            if key != "motion":
                plot.hideAxis("bottom")
            else:
                plot.setLabel("bottom", "LabChart elapsed time  •  seconds")

            self.plots[key] = plot
            layout.addWidget(plot, size)
            color = dict(
                ecg="#cbe1ef",
                pressure=AMBER,
                hr=PINK,
                resp="#96d7ff",
                rate="#c7a6ff",
                depth="#b6e482",
                x=BLUE,
                motion=TURQUOISE,
            )[key]
            self.curves[key] = plot.plot(
                pen=pg.mkPen(color, width=1.15), connect="finite"
            )
            if key == "x":
                self.curves["y"] = plot.plot(
                    pen=pg.mkPen(AMBER, width=1), connect="finite"
                )
            if key in ("ecg", "resp"):
                for valid, col in [(True, TURQUOISE), (False, AMBER)]:
                    self.dots[key, valid] = plot.plot(
                        pen=None,
                        symbol="o" if valid else "x",
                        symbolSize=6,
                        symbolBrush=col,
                        symbolPen=col,
                    )
        self.refresh = QTimer(self, singleShot=True, interval=28)
        self.refresh.timeout.connect(self.draw)
        self.annotations = TraceAnnotations(tuple(self.plots.values()))
        self.plots["rate"].getAxis("left").setToolTip(
            "Respiration rate in breaths per minute from accepted belt cycles."
        )
        self.plots["depth"].getAxis("left").setToolTip(
            "Relative belt excursion per accepted breath, in the recorded signal unit. "
            "Speech, posture and belt fit affect amplitude. No volume calibration."
        )
        for plot in self.plots.values():
            plot.getViewBox().sigXRangeChanged.connect(self._sync_time)
            plot.getViewBox().sigResized.connect(lambda *_: self.refresh.start())
            plot.scene().sigMouseClicked.connect(lambda ev, p=plot: self._click(p, ev))
        self.available = set(self.plots)
        self.focus(0)

    def _choose_phase(self, index):
        self.phase_clicked.emit(self.phase_indices[index])

    def _click(self, plot, event):
        if (
            event.button() != Qt.MouseButton.LeftButton
            or plot is not self.annotations.lead
        ):
            return
        window = self.annotations.label_at(event.scenePos())
        if window is not None:
            event.accept()
            signal = (
                self.minute_clicked if window.source == "batch" else self.phase_clicked
            )
            signal.emit(int(window.id.split("-")[-1]))

    def _sync_time(self, source, bounds):
        # Pixel-linked ViewBoxes can offset a hidden master when switching focus.
        # Always propagate elapsed seconds, even to currently hidden channels.
        if self._linking:
            return
        self._linking = True
        try:
            for plot in self.plots.values():
                if plot.getViewBox() is not source:
                    plot.setXRange(*bounds, padding=0)
        finally:
            self._linking = False
        self.refresh.start()

    def focus(self, mode):
        self.mode = mode
        visible = [
            ["ecg", "hr", "resp", "rate", "depth", "x", "motion"],
            ["ecg", "hr"],
            ["ecg", "pressure", "hr"],
            ["resp", "rate", "depth"],
            ["x", "motion"],
        ][mode]
        visible = [k for k in visible if k in self.available]
        if not visible:
            visible = [k for k in self.plots if k in self.available]
        for key, plot in self.plots.items():
            plot.setVisible(key in visible)
            plot.showAxis("bottom", key == visible[-1])
            if key == visible[-1]:
                plot.setLabel("bottom", "LabChart elapsed time  •  seconds")
        self.refresh.start()

    def load(self, raw, block, derived, markers, phases=(), minutes=()):
        self.depth = _depth_values(raw, block, derived)
        self.raw = raw
        self.block = block
        self.data = derived
        self.offset = block["offset"]
        self.duration = block["duration"]
        self.available = set(raw)
        self.cycle_curves = {}
        if "beat_sec" in derived:
            self.available.add("hr")
        if "breath_sec" in derived:
            self.cycle_times, self.cycle_curves["rate"] = _rate_steps(
                derived, self.offset
            )
            if self.depth is not None and np.isfinite(self.depth[1:]).any():
                self.cycle_curves["depth"] = np.repeat(self.depth[1:], 2)
            self.available.update(self.cycle_curves)
        if "motion_sec" in derived:
            self.available.add("motion")
        for key, curve in self.curves.items():
            curve.clear()
        for dots in self.dots.values():
            dots.clear()
        for key, label in (
            ("ecg", "ECG"),
            ("resp", "Belt"),
            ("pressure", "AP"),
            ("x", "X / Y"),
        ):
            if key in raw:
                unit = block["channels"][key].get("unit") or "a.u."
                self.plots[key].setLabel("left", f"{label} • {unit}", color="#dbe8f3")
                if key == "resp":
                    self.plots["depth"].setLabel(
                        "left", f"Depth • {unit}", color="#dbe8f3"
                    )
        self.focus(self.mode)
        rid = block["record"]
        windows, summary = _windows(phases, minutes, rid)
        self.annotations.load([m for m in markers if m["record"] == rid], windows)
        self.phase_indices = [i for i, p in enumerate(phases) if p["record"] == rid]
        self.overview.set_overview(summary, self.offset, self.duration)
        self._linking = True
        try:
            for plot in self.plots.values():
                plot.setLimits(
                    xMin=self.offset,
                    xMax=self.offset + self.duration,
                    minXRange=min(1.0, self.duration),
                    maxXRange=self.duration,
                )
        finally:
            self._linking = False

    def select(self, key):
        self.annotations.selection = next(
            (w for w in self.annotations.windows if w.id == key), None
        )

    def view(self, start, duration):
        if not self.raw:
            return
        duration = min(duration, self.duration)
        start = min(max(self.offset, start), self.offset + self.duration - duration)
        self._sync_time(None, (start, start + duration))
        self.refresh.stop()
        self.draw()

    def span(self):
        return self.plots["ecg"].viewRange()[0]

    def zoom(self, width):
        lo, hi = self.span()
        self.view((lo + hi - width) / 2, width)

    def step(self, direction):
        lo, hi = self.span()
        self.view(lo + direction * (hi - lo) * 0.85, hi - lo)

    def draw(self):
        if not self.raw:
            return
        lo, hi = self.span()
        left, right = lo - self.offset, hi - self.offset
        ranges = {}
        for key, raw in self.raw.items():
            fs = self.block["channels"][key]["fs"]
            a, b = (
                min(len(raw), max(0, int(left * fs))),
                min(len(raw), int(right * fs) + 1),
            )
            t, y = _envelope(raw, a, b, fs, self.offset, self.width())
            self.curves[key].setData(t, y)
            ranges.setdefault("x" if key == "y" else key, []).append(y)
            if key in ("ecg", "resp"):
                prefix = "beat" if key == "ecg" else "breath"
                sec = self.data[prefix + "_sec"]
                i, j = np.searchsorted(sec, [left, right])
                show = hi - lo <= (120 if key == "ecg" else 360)
                for valid in (False, True):
                    times = (
                        sec[i:j][self.data[prefix + "_valid"][i:j] == valid]
                        if show
                        else np.empty(0)
                    )
                    samples = np.rint(times * fs).astype(int).clip(0, len(raw) - 1)
                    self.dots[key, valid].setData(times + self.offset, raw[samples])
        if self.cycle_curves:
            # Include the cycle crossing either edge, and do not bridge rejected breaths.
            i, j = np.searchsorted(self.cycle_times, [lo, hi])
            sl = slice(max(0, i - 1), j + 1)
            for key, steps in self.cycle_curves.items():
                values = steps[sl]
                self.curves[key].setData(self.cycle_times[sl], values, connect="finite")
                ranges[key] = [values]
        for key, clock, field in [
            ("hr", "beat_sec", "hr_bpm"),
            ("motion", "motion_sec", "motion_mv"),
        ]:
            if clock not in self.data:
                continue
            sec = self.data[clock]
            i, j = np.searchsorted(sec, [left, right])
            sl = slice(max(0, i - 1), j + 1)
            values = self.data[field][sl]
            self.curves[key].setData(sec[sl] + self.offset, values)
            ranges[key] = [values]
        for key, sets in ranges.items():
            y = np.concatenate(sets)
            y = y[np.isfinite(y)]
            small, large = (float(y.min()), float(y.max())) if len(y) else (0.0, 1.0)
            if key == "depth":
                small = 0.0
            self.plots[key].setYRange(
                small, large if large > small else small + 1, padding=0.1
            )
        self.overview.set_viewport(lo, hi)
        self.annotations.refresh()


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(24)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.horizontalHeader().setSectionResizeMode(
        QHeaderView.ResizeMode.ResizeToContents
    )
    table.horizontalHeader().setStretchLastSection(True)
    table.setAlternatingRowColors(True)
    return table


def _add(table, idx, values, hint=""):
    for j, value in enumerate(values):
        item = QTableWidgetItem(str(value))
        item.setToolTip(hint or str(value))
        table.setItem(idx, j, item)


def button(text, call):
    b = QPushButton(text)
    b.clicked.connect(lambda _: call())
    return b


class LabChartReview(QMainWindow):
    """The catalog and original measurements remain immutable throughout review."""

    def __init__(self, path):
        super().__init__()
        self.root = Path(path).resolve().parent
        catalog = json.loads(Path(path).read_bytes())
        if catalog["schema"] != 1 or not catalog["items"]:
            raise ValueError("Unsupported or empty LabChart catalog")
        self.run = _child(self.root, catalog["run"])
        self.source = _child(self.root.parent, catalog.get("source_folder", "LabChart"))
        profile = catalog.get("presentation", {})
        self.legend = profile.get("legend", "Select a block, segment or minute")
        notes_label = profile.get("notes_label", "Linked notes")
        self.items = catalog["items"]
        self.notes = [load_note(self.root, it) for it in self.items]
        self.current = self.minute = -1
        self.current_block = None
        self.events, self.phases = [], []
        self.dirty = False
        self.timer = QTimer(self, singleShot=True, interval=450)
        self.timer.timeout.connect(self.save)
        self.setWindowTitle("Physiogazing   •   LabChart review")
        self.resize(1500, 935)
        split = QSplitter()
        self.setCentralWidget(split)
        left = QWidget()
        left.setMinimumWidth(295)
        bar = QVBoxLayout(left)
        bar.setContentsMargins(9, 8, 2, 8)
        self.title = QLabel()
        self.title.setStyleSheet("font-weight:600; color:#61dfcf; font-size:15px;")
        bar.addWidget(self.title)
        search = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Find ID or note")
        self.filter = QComboBox()
        self.filter.addItems(["All recordings", "To review", "With QC flags", *STATUS])
        search.addWidget(self.search, 1)
        search.addWidget(self.filter)
        bar.addLayout(search)
        self.people = _table(["ID", "First", "QC", "Status", "Notes"])
        self.people.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.ResizeMode.Stretch
        )
        self.people.setRowCount(len(self.items))
        for i, item in enumerate(self.items):
            count = sum(bool(issues(r)) for r in item["minutes"])
            info = [
                f"{person_label(item)}",
                (item["order"] or "?").split("_")[0].title(),
                str(count) + (" !" if item["flags"] else ""),
                self.notes[i]["status"],
                "",
            ]
            _add(self.people, i, info, item["file"] + "\n" + "\n".join(item["flags"]))
            if count or item["flags"]:
                self.people.item(i, 2).setForeground(QColor(AMBER))
            self._update_person(i)
        bar.addWidget(self.people, 5)
        self.orderinfo = QLabel(self.legend)
        self.orderinfo.setStyleSheet("color:#b4cad8;")
        bar.addWidget(self.orderinfo)
        self.windows = _table(["Min", "HR", "Resp/min", "XY", "QC / note"])
        bar.addWidget(self.windows, 6)
        actions = QHBoxLayout()
        actions.addWidget(button("Next flag", self.next_flag))
        actions.addWidget(button("Export notes", self.export))
        bar.addLayout(actions)
        split.addWidget(left)
        right = QWidget()
        zone = QVBoxLayout(right)
        zone.setContentsMargins(5, 8, 10, 8)
        self.heading = QLabel()
        self.heading.setWordWrap(True)
        self.heading.setTextFormat(Qt.TextFormat.PlainText)
        self.heading.setStyleSheet("font-size:16px; font-weight:600;")
        zone.addWidget(self.heading)
        nav = QHBoxLayout()
        self.block = QComboBox()
        self.markers = QComboBox()
        nav.addWidget(self.block)
        self.segments = QComboBox()
        for picker in (self.markers, self.segments):
            picker.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            picker.setMinimumContentsLength(8)
            picker.view().setMinimumWidth(355)
            nav.addWidget(picker, 1)
        self.segments.setToolTip("Fit a segment at its measured boundaries")
        self.markers.setToolTip("Go to an event at its native LabChart time")
        self.focus_mode = QComboBox()
        self.focus_mode.addItems(
            ["All traces", "ECG + HR", "ECG + pulse", "Belt + rate + depth", "Motion"]
        )
        nav.addWidget(self.focus_mode)
        nav.addWidget(button("‹ Pan", lambda: self.trace.step(-1)))
        nav.addWidget(button("Pan ›", lambda: self.trace.step(1)))
        for s in [8, 20, 60, 300]:
            nav.addWidget(button(str(s) + " s", lambda x=s: self.trace.zoom(x)))
        nav.addWidget(button("Block", self.full))
        zone.addLayout(nav)
        self.stats = QLabel()
        self.stats.setTextFormat(Qt.TextFormat.PlainText)
        self.stats.setWordWrap(True)
        self.stats.setStyleSheet("background:#1b3341; color:#ddf0fa; padding:5px;")
        zone.addWidget(self.stats)
        self.trace = Traces()
        self.focus_mode.currentIndexChanged.connect(self.trace.focus)
        self.trace.plots["ecg"].sigXRangeChanged.connect(self._guard_minute_note)
        self.trace.phase_clicked.connect(self.jump_phase)
        self.trace.minute_clicked.connect(self._choose_minute)
        zone.addWidget(self.trace, 1)
        hint = QLabel(
            "Green dots  accepted   •   Amber crosses  rejected / unchecked   "
            "•   Resp/min  breaths per minute   •   Depth  relative belt excursion   •   X blue, Y amber"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#b1c6d6;")
        zone.addWidget(hint)
        edit = QHBoxLayout()
        self.status = QComboBox()
        self.status.addItems(STATUS)
        edit.addWidget(QLabel("LabChart review"))
        edit.addWidget(self.status)
        self.saved = QLabel("Local notes")
        self.saved.setWordWrap(True)
        edit.addWidget(self.saved, 1)
        edit.addWidget(button("Stamp view", self.stamp))
        edit.addWidget(button("Go to selected minute", self.jump))
        edit.addWidget(button("Next recording", self.next_person))
        zone.addLayout(edit)
        self.tabs = QTabWidget()
        self.tabs.setMaximumHeight(155)
        self.tabs.setMinimumHeight(100)
        self.general = QPlainTextEdit()
        self.general.setPlaceholderText("Recording notes • saved automatically")
        self.local = QPlainTextEdit()
        self.previous = QPlainTextEdit()
        self.previous.setReadOnly(True)
        self.info = QPlainTextEdit()
        self.info.setReadOnly(True)
        for w, name in [
            (self.general, "Recording note"),
            (self.local, "Minute note"),
            (self.previous, notes_label + " • read only"),
            (self.info, "Source and markers"),
        ]:
            self.tabs.addTab(w, name)
        zone.addWidget(self.tabs)
        self.review_panel = right
        split.addWidget(right)
        split.setSizes([355, 1145])
        split.setStretchFactor(1, 1)
        self.search.textChanged.connect(self.filter_people)
        self.filter.currentIndexChanged.connect(self.filter_people)
        self.people.currentCellChanged.connect(self.change_person)
        self.windows.currentCellChanged.connect(self.change_minute)
        self.general.textChanged.connect(self.edited)
        self.local.textChanged.connect(self.edited)
        self.status.currentIndexChanged.connect(self.edited)
        self.markers.activated.connect(self.jump_marker)
        self.segments.activated.connect(lambda i: self.jump_phase(i - 1))
        self.block.activated.connect(self.change_block)
        self.people.selectRow(0)

    def stamp(self):
        if self.current < 0:
            return
        lo, hi = self.trace.span()
        self.tabs.setCurrentWidget(self.general)
        self.general.appendPlainText(
            f"[Block {self.current_block[1]}  •  {lo:.3f}–{hi:.3f} s] "
        )
        self.general.setFocus()

    def _update_person(self, i):
        d = self.notes[i]
        self.people.item(i, 3).setText(d["status"])
        self.people.item(i, 4).setText(" ".join(d["note"].split()))
        self.people.item(i, 4).setToolTip(d["note"])
        count = sum(x["status"] in ("Reviewed", "Exclude") for x in self.notes)
        self.title.setText(
            f"LabChart   •   {len(self.items)} recordings    /    {count} done"
        )

    def filter_people(self, *_):
        query = self.search.text().lower().strip()
        choice = self.filter.currentText()
        for i, entry in enumerate(self.items):
            note = self.notes[i]
            match = (
                query
                in f"{person_label(entry)} {entry['file']} {note['note']} {' '.join(note['minutes'].values())}".lower()
            )
            if choice == "To review":
                match &= note["status"] not in ("Reviewed", "Exclude")
            elif choice == "With QC flags":
                match &= self.people.item(i, 2).text() != "0"
            elif choice in STATUS:
                match &= choice == note["status"]
            self.people.setRowHidden(i, not match)
        if self.current >= 0 and self.people.isRowHidden(self.current):
            self.next_person()
        visible = self.current >= 0 and not self.people.isRowHidden(self.current)
        self.review_panel.setEnabled(visible)
        self.windows.setEnabled(visible)
        self.orderinfo.setText(
            self.legend if visible else "No match • change the filter to resume"
        )

    def next_person(self):
        for offset in range(1, len(self.items) + 1):
            i = (self.current + offset) % len(self.items)
            if not self.people.isRowHidden(i):
                self.people.selectRow(i)
                return

    def _load(self, entry, rid):
        if self.current_block == (entry["key"], rid):
            return
        path = _child(self.source, entry["file"])
        cache = _child(self.run, entry["key"] + ".npz")
        _checked(path, entry["sha256"])
        _checked(cache, entry["cache_sha256"])
        block = entry["records"][rid - 1]
        with AdichtReader(path) as reader:
            events, phases = validated_timeline(entry, reader.records)
            record = reader.record(rid)
            block = dict(block, offset=record.offset, duration=record.duration)
            raw = {
                key: reader.read(rid, ch["index"], expected=ch)
                for key, ch in block["channels"].items()
                if key in {"ecg", "resp", "pressure", "x", "y"}
            }
        with np.load(cache, allow_pickle=False) as archive:
            arrays = {
                key.split("_", 1)[1]: archive[key]
                for key in archive.files
                if key.startswith(f"{rid}_")
            }
        enabled = [
            True,
            "ecg" in raw,
            "ecg" in raw and "pressure" in raw,
            "resp" in raw,
            "x" in raw,
        ]
        for i, allowed in enumerate(enabled):
            self.focus_mode.model().item(i).setEnabled(allowed)
        if not enabled[self.focus_mode.currentIndex()]:
            self.focus_mode.setCurrentIndex(0)
        self.trace.load(raw, block, arrays, events, phases, entry["minutes"])
        self.events, self.phases = events, phases
        self.current_block = (entry["key"], rid)
        self.block.setCurrentIndex(rid - 1)

    def change_person(self, i, *_):
        if i < 0 or i == self.current:
            return
        item = self.items[i]
        try:
            if not self.save():
                raise RuntimeError("Save the current recording before switching.")
            rid = item["minutes"][0]["record"] if item["minutes"] else 1
            self._load(item, rid)
        except Exception as exc:
            with QSignalBlocker(self.people):
                self.people.setCurrentCell(self.current, 0)
            if self.current == -1:
                self.heading.setText("Recording unavailable • choose another row")
                self.tabs.setEnabled(False)
                self.status.setEnabled(False)
            QMessageBox.warning(self, "Cannot open recording", str(exc))
            return
        self.tabs.setEnabled(True)
        self.status.setEnabled(True)
        self.current = i
        self.minute = -1
        self.review_panel.setEnabled(True)
        self.windows.setEnabled(True)
        self.item = item
        note = self.notes[i]
        with (
            QSignalBlocker(self.status),
            QSignalBlocker(self.general),
            QSignalBlocker(self.local),
        ):
            self.general.setPlainText(note["note"])
            self.status.setCurrentText(note["status"])
            self.local.clear()
        self.previous.setPlainText(
            item.get("linked_notes") or item.get("notes_nova") or "No linked notes."
        )
        self.saved.setText("Local notes • autosave")
        self.block.clear()
        self.block.addItems(
            [f"Block {r['record']}  ·  {r['duration']:.0f} s" for r in item["records"]]
        )
        self.block.setCurrentIndex(rid - 1)
        self.markers.clear()
        self.markers.addItem("Markers…")
        for m in self.events:
            self.markers.addItem(
                f"{m['label']}    {m['time_sec']:.6f} s", m["time_sec"]
            )
        self.markers.setEnabled(bool(self.events))
        self.segments.clear()
        self.segments.addItem("Fit segment…")
        for p in self.phases:
            self.segments.addItem(phase_name(p))
            self.segments.setItemData(
                self.segments.count() - 1,
                f"{phase_name(p)}    {p['start_sec']:.6f}–{p['stop_sec']:.6f} s",
                Qt.ItemDataRole.ToolTipRole,
            )
        self.segments.setEnabled(bool(self.phases))
        self.heading.setText(
            f"ID {person_label(item)}    /    {item['file']}"
            + ("    •    " + item["order"].replace("_", " ") if item["order"] else "")
            + ("    •    " + ", ".join(item["flags"]) if item["flags"] else "")
        )
        self.info.setPlainText(
            "\n".join(
                [
                    f"File    {item['file']}",
                    f"SHA-256    {item['sha256']}",
                    "Matching samples and markers    "
                    + (", ".join(item["copies"]) or "Single version"),
                    "Protocol flags    " + (", ".join(item["flags"]) or "None"),
                    *[
                        f"Block {r['record']}    {r['started']}    +{r['offset']:.6f} s"
                        for r in item["records"]
                    ],
                    *[f"{m['time_sec']:.6f}    {m['label']}" for m in self.events],
                    *[
                        f"{p['start_sec']:.6f}–{p['stop_sec']:.6f}    {phase_name(p)}"
                        for p in self.phases
                    ],
                ]
            )
        )
        with QSignalBlocker(self.windows):
            self.windows.clearContents()
            self.windows.setCurrentCell(-1, -1)
            self.windows.setRowCount(len(item["minutes"]))
            for j, row in enumerate(item["minutes"]):
                details = self._details(row)
                _add(
                    self.windows,
                    j,
                    [
                        marker_label(row),
                        fmt(row.get("hr_bpm")),
                        fmt(row.get("resp_bpm")),
                        fmt(row.get("motion_mv"), 2),
                        "",
                    ],
                    details,
                )
                self._minute_label(j)
        if item["minutes"]:
            self.windows.selectRow(0)
        else:
            self._no_minute()
            self.full()

    def _minute_label(self, j):
        row = self.item["minutes"][j]
        flag = issues(row)
        prompt = flag or ("Irreg." if row.get("resp_flags") else "")
        cell = self.windows.item(j, 4)
        note = self.notes[self.current]["minutes"].get(minute_key(row), "")
        cell.setText(("◆ " if note else "") + prompt)
        if flag:
            cell.setForeground(QColor(AMBER))
        elif prompt:
            cell.setForeground(QColor(BLUE))
        cell.setToolTip(self._details(row) + "\n" + note)

    def _depth_detail(self, row):
        rid = row["record"]
        channel = self.item["records"][rid - 1]["channels"].get("resp")
        if channel is None:
            return ""
        if "resp_depth" in row:
            value = row["resp_depth"]
            support = row.get("resp_depth_support_pct")
        elif (
            self.current_block == (self.item["key"], rid)
            and self.trace.depth is not None
        ):
            value, _, support = belt_motion.depth_stats(
                self.trace.data["breath_sec"],
                self.trace.depth,
                row["start_sec"] - self.trace.offset,
                row["stop_sec"] - self.trace.offset,
            )
        else:
            return ""
        quality = f" ({support:.0f}% support)" if support is not None else ""
        if value is None:
            return f"Relative belt depth unavailable{quality}"
        unit = channel.get("unit") or "a.u."
        return f"Median relative belt depth {value:.3g} {unit}{quality}"

    def _details(self, r):
        depth = self._depth_detail(r)
        return "  •  ".join(
            [
                f"{r['session_id'].title()}  {r['phase_id'].replace('_', ' ')}   {r['start_sec']:.3f}–{r['stop_sec']:.3f} s",
                *(
                    [f"HR {fmt(r['hr_bpm'])} bpm ({r['ecg_coverage']:.0%})"]
                    if "hr_bpm" in r
                    else []
                ),
                *(
                    [
                        f"Belt rate {fmt(r['resp_bpm'])} br/min ({r['resp_cycle_support_pct']:.0f}%)"
                    ]
                    if "resp_bpm" in r
                    else []
                ),
                *([depth] if depth else []),
                *([f"XY {fmt(r['motion_mv'], 2)} mV"] if "motion_mv" in r else []),
                *(
                    [f"NOVA pulse {fmt(r['nova_hr_bpm'])} bpm"]
                    if r.get("ecg_minus_pulse_bpm") is not None
                    else []
                ),
                *([r["context"]] if r.get("context") else []),
                *(
                    ["Incomplete phase • recording ends early"]
                    if r.get("incomplete_phase")
                    else []
                ),
                *[
                    str(r[k]).replace("_", " ")
                    for k in ("ecg_flags", "resp_flags", "motion_flags")
                    if r.get(k)
                ],
            ]
        )

    def change_minute(self, j, *_):
        if j < 0 or self.current < 0:
            return
        row = self.item["minutes"][j]
        try:
            self._load(self.item, row["record"])
        except Exception as exc:
            with QSignalBlocker(self.windows):
                self.windows.setCurrentCell(self.minute, 0)
            QMessageBox.warning(self, "Cannot load block", str(exc))
            return
        self.minute = j
        self.markers.setCurrentIndex(0)
        self.segments.setCurrentIndex(0)
        self.trace.select(f"minute-{j}")
        self.local.setEnabled(True)
        with QSignalBlocker(self.local):
            self.local.setPlainText(
                self.notes[self.current]["minutes"].get(minute_key(row), "")
            )
        self.stats.setText("Selected    " + self._details(row))
        self.jump()

    def _guard_minute_note(self, *_):
        """Panning across a boundary must not silently retarget or mislabel notes."""
        if self.minute < 0:
            return
        row = self.item["minutes"][self.minute]
        lo, hi = self.trace.span()
        inside = row["start_sec"] <= (lo + hi) / 2 < row["stop_sec"]
        self.local.setReadOnly(not inside)
        suffix = "" if inside else "  ·  outside view centre, read only"
        self.tabs.setTabText(1, f"Minute note  ·  {marker_label(row)}{suffix}")

    def jump(self):
        if self.minute >= 0:
            self.trace.view(self.item["minutes"][self.minute]["start_sec"], 60)
            self._guard_minute_note()

    def _choose_minute(self, index):
        if self.minute == index:
            self.jump()
        else:
            self.windows.selectRow(index)

    def next_flag(self):
        if self.current < 0:
            return
        rows = self.item["minutes"]
        for step in range(1, len(rows) + 1):
            j = (self.minute + step) % len(rows)
            if issues(rows[j]):
                self._choose_minute(j)
                return
        self.saved.setText("No priority flags in this recording")

    def _no_minute(self):
        self.minute = -1
        self.trace.select(None)
        self.markers.setCurrentIndex(0)
        self.segments.setCurrentIndex(0)
        with QSignalBlocker(self.windows), QSignalBlocker(self.local):
            self.windows.setCurrentCell(-1, -1)
            self.local.clear()
        self.local.setEnabled(False)
        self.tabs.setTabText(1, "Minute note")
        self.stats.setText(
            "Viewing original recording time. Select a minute in the list to see its summary."
        )

    def _show_record(self, rid):
        try:
            self._load(self.item, rid)
        except Exception as exc:
            self.block.setCurrentIndex(self.current_block[1] - 1)
            self.markers.setCurrentIndex(0)
            self.segments.setCurrentIndex(0)
            QMessageBox.warning(self, "Cannot load block", str(exc))
            return False
        self._no_minute()
        return True

    def change_block(self, index):
        if self.current >= 0 and index >= 0 and self._show_record(index + 1):
            self.trace.view(self.trace.offset, self.trace.duration)

    def full(self):
        if self.current >= 0:
            self._no_minute()
            self.trace.view(self.trace.offset, self.trace.duration)

    def jump_phase(self, index):
        if self.current < 0 or not 0 <= index < len(self.phases):
            return
        phase = self.phases[index]
        if self._show_record(phase["record"]):
            self.segments.setCurrentIndex(index + 1)
            self.trace.select(f"phase-{index}")
            a, b = phase["start_sec"], phase["stop_sec"]
            names = [
                e["label"]
                for e in self.events
                if e["record"] == phase["record"] and e["time_sec"] in (a, b)
            ]
            if phase.get("incomplete_phase"):
                names.append("End of recording")
            text = (
                f"{phase_name(phase)}    •    {a:.6f}–{b:.6f} s    •    {b - a:.3f} s"
            )
            if names:
                text += "    •    " + " → ".join(names)
            depth = self._depth_detail(phase)
            if depth:
                text += "    •    " + depth
            self.stats.setText(text)
            self.trace.view(a, b - a)

    def jump_marker(self, index):
        if self.current >= 0 and index > 0:
            m = self.events[index - 1]
            if self._show_record(m["record"]):
                self.markers.setCurrentIndex(index)
                self.stats.setText(
                    f"LabChart event    •    {m['label']}    •    {m['time_sec']:.6f} s    •    Block {m['record']}"
                )
                self.trace.view(m["time_sec"] - 10, 30)

    def edited(self, *_):
        if self.current < 0:
            return
        state = self.notes[self.current]
        state.update(note=self.general.toPlainText(), status=self.status.currentText())
        if self.minute >= 0:
            key = minute_key(self.item["minutes"][self.minute])
            text = self.local.toPlainText()
            if text:
                state["minutes"][key] = text
            else:
                state["minutes"].pop(key, None)
            self._minute_label(self.minute)
        self.dirty = True
        self.saved.setText("Saving…")
        self.timer.start()

    def save(self):
        if self.current < 0 or not self.dirty:
            return True
        self.timer.stop()
        try:
            save_note(self.root, self.item, self.notes[self.current])
        except OSError as exc:
            self.saved.setText("Not saved • " + str(exc))
            return False
        self.dirty = False
        self.saved.setText("Saved locally")
        self._update_person(self.current)
        return True

    def closeEvent(self, event):
        if not self.save():
            QMessageBox.warning(
                self,
                "Unsaved review",
                "Cannot save your notes. Check access to the notes folder.",
            )
            event.ignore()
            return
        super().closeEvent(event)

    def export(self):
        if not self.save():
            return
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(
            [
                "person_id",
                "recording",
                "source",
                "status",
                "recording_note",
                "minute_key",
                "minute_note",
            ]
        )
        for entry, d in zip(self.items, self.notes):
            for key, text in (d["minutes"] or {"": ""}).items():
                writer.writerow(
                    [
                        entry["person_id"],
                        entry["key"],
                        entry["file"],
                        d["status"],
                        d["note"],
                        key,
                        text,
                    ]
                )
        path = self.root / (
            "notes_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".csv"
        )
        try:
            _atomic(path, buf.getvalue().encode("utf-8-sig"))
            self.saved.setText(f"Saved {path.name}")
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
