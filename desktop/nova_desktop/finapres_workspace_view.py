"""Review position and display preferences for a Finapres workspace."""

import math

from PySide6.QtCore import QSignalBlocker, Qt


def _toggles(menu):
    # Keep mutually exclusive mouse modes separate from visibility toggles.
    return {action.text(): action for action in menu.actions()
            if action.isCheckable() and action.actionGroup() is None}


def _display_actions(window):
    return {
        "panels": _toggles(window.view_menu),
        "graph": _toggles(window.trace_tools.time_format.parent()),
        "layers": window.trace_tools._layer_actions,
    }


def capture_view(window):
    """Keep automatic axes adaptive to the screen size on the next open."""
    box = window.plot.getViewBox()
    bounds = box.viewRange()
    auto_x, auto_y = box.autoRangeEnabled()
    return {
        "signal": window._current_id(),
        "segment_id": window._focus_window.id if window._focus_window else None,
        "poincare_segments_only": window.poincare.segments_only.isChecked(),
        "sample": window.sample.value() if window._sample_available else None,
        "missed_time": float(window._missed_sample[0]) if window._missed_sample else None,
        "x_range": None if auto_x else list(map(float, bounds[0])),
        "y_range": None if auto_y else list(map(float, bounds[1])),
        "drag_to_zoom": box.state["mouseMode"] == box.RectMode,
        "tab": window.tabs.currentIndex(),
        "pane_sizes": window.workspace.sizes(),
        "plot_sizes": window.poincare.parentWidget().sizes(),
        **{group: {label: action.isChecked() for label, action in actions.items()}
           for group, actions in _display_actions(window).items()},
    }


def _finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _restore_sizes(splitter, sizes):
    if (isinstance(sizes, list) and len(sizes) == splitter.count() and any(sizes)
            and all(type(size) is int and 0 <= size <= 16777215 for size in sizes)):
        splitter.setSizes(sizes)


def restore_view(window, data):
    """Redraw restored data first, then resume a valid native review position."""
    if not isinstance(data, dict):
        data = {}
    with QSignalBlocker(window.poincare.segments_only):
        window.poincare.segments_only.setChecked(data.get("poincare_segments_only") is True)
    key = data.get("signal")
    exact = Qt.MatchFlag.MatchExactly | Qt.MatchFlag.MatchCaseSensitive
    matches = window.signals.findItems(key, exact) if isinstance(key, str) else []
    if matches and key != window._current_id():
        window.signals.setCurrentItem(matches[0])
    else:
        # The initial signal can now have replayed edits even if its ID hasn't changed.
        window._signal_changed()

    for group, actions in _display_actions(window).items():
        values = data.get(group)
        if isinstance(values, dict):
            for label, action in actions.items():
                value = values.get(label)
                if action is window._view_analysis_segments and label not in values:
                    value = values.get("Analysis Segments and Means")
                if isinstance(value, bool):
                    action.setChecked(value)
    _restore_sizes(window.workspace, data.get("pane_sizes"))
    _restore_sizes(window.poincare.parentWidget(), data.get("plot_sizes"))
    tab = data.get("tab")
    if type(tab) is int and 0 <= tab < window.tabs.count():
        window.tabs.setCurrentIndex(tab)
    box = window.plot.getViewBox()
    if isinstance(data.get("drag_to_zoom"), bool):
        box.setMouseMode(box.RectMode if data["drag_to_zoom"] else box.PanMode)

    if not matches:
        return
    segment_id = data.get("segment_id")
    segment = None
    if isinstance(segment_id, str) and window.blocks.get_segments():
        segment = next((w for w in window.blocks.windows() if w.id == segment_id), None)
    if segment != window._focus_window:
        window._set_scope(segment, focus=False)
    sample = data.get("sample")
    if type(sample) is int and window._sample_available and window.sample.minimum() <= sample <= window.sample.maximum():
        window.sample.setValue(sample)
    elif _finite(data.get("missed_time")):
        window._sample_missed(data["missed_time"])

    # Selecting a sample can pan the graph. Apply the saved view last.
    for axis, name in enumerate(("x_range", "y_range")):
        limits = data.get(name)
        if limits is None:
            box.enableAutoRange(axis)
        elif (isinstance(limits, list) and len(limits) == 2 and all(map(_finite, limits))
              and limits[0] < limits[1] and _finite(limits[1] - limits[0])):
            set_range = box.setXRange if axis == 0 else box.setYRange
            set_range(*limits, padding=0)
