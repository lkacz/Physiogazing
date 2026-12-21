"""Helpers for collecting and restoring MainWindow UI state."""

from __future__ import annotations

from typing import Any


_PANEL_VISIBILITY_KEYS = (
    "recordings",
    "signal_review",
    "stats",
    "poincare",
    "segment_editor",
)
_EDIT_MODES = ("point", "range", "lasso", "tier1_peak")


def collect_ui_state(window) -> dict[str, Any]:
    """Collect persistable UI state from the main window."""
    geo = window.geometry()
    return {
        "window_geometry": {
            "x": geo.x(),
            "y": geo.y(),
            "w": geo.width(),
            "h": geo.height(),
        },
        "panel_visibility": {
            "recordings": window._act_toggle_recordings.isChecked(),
            "signal_review": window._act_toggle_signals.isChecked(),
            "stats": window._act_toggle_stats.isChecked(),
            "poincare": window._act_toggle_poincare.isChecked(),
            "segment_editor": window._act_toggle_segment_editor.isChecked(),
        },
        "edit_mode": window._edit_mode,
        "time_format_hms": window._plot_time_hms,
        "splitter_main": window._main_splitter.sizes(),
        "splitter_left": window._left_splitter.sizes(),
        "splitter_plot_tachograph": (
            (
                list(getattr(window, "_plot_splitter_last_sizes", []))
                or window._plot_splitter.sizes()
            )
            if hasattr(window, "_plot_splitter") else []
        ),
        "recording_panel_col_widths": (
            window._recording_panel.get_column_widths()
            if hasattr(window, "_recording_panel") else []
        ),
        "signal_panel_col_widths": (
            window._signal_review_panel.get_column_widths()
            if hasattr(window, "_signal_review_panel") else []
        ),
        "signal_panel_column_layout": (
            window._signal_review_panel.get_column_layout()
            if hasattr(window, "_signal_review_panel") else {}
        ),
    }


def prepare_ui_state_for_restore(
    ui_data: Any,
) -> tuple[dict[str, Any], list[str]]:
    """Sanitize saved UI state and collect restore warnings."""
    if ui_data is None:
        return {}, []
    if not isinstance(ui_data, dict):
        return {}, [
            "Saved UI state is not an object. UI layout preferences were reset during restore."
        ]

    warnings: list[str] = []
    restored: dict[str, Any] = {}

    geo = ui_data.get("window_geometry")
    if geo is not None:
        if not isinstance(geo, dict):
            warnings.append(
                "Saved window_geometry is not an object. Window position and size were reset during restore."
            )
        else:
            valid_geo = True
            for key in ("x", "y", "w", "h"):
                value = geo.get(key)
                if not isinstance(value, int):
                    valid_geo = False
                    break
            if not valid_geo or geo["w"] <= 0 or geo["h"] <= 0:
                warnings.append(
                    "Saved window_geometry is invalid. Window position and size were reset during restore."
                )
            else:
                restored["window_geometry"] = {
                    "x": geo["x"],
                    "y": geo["y"],
                    "w": geo["w"],
                    "h": geo["h"],
                }

    vis = ui_data.get("panel_visibility")
    if vis is not None:
        if not isinstance(vis, dict):
            warnings.append(
                "Saved panel_visibility is not an object. Panel visibility preferences were reset during restore."
            )
        else:
            restored_vis: dict[str, bool] = {}
            if "qa_flags" in vis:
                from nova_services.diagnostic_recorder import diag

                diag.event("ui.restore_legacy_panel_discarded", {
                    "key": "panel_visibility.qa_flags",
                    "replacement": "signal_review",
                }, level="warn")
                warnings.append(
                    "Saved panel_visibility['qa_flags'] is no longer used "
                    "because QC evidence is reviewed in the Signals table."
                )
            for key in _PANEL_VISIBILITY_KEYS:
                if key not in vis:
                    continue
                value = vis[key]
                if isinstance(value, bool):
                    restored_vis[key] = value
                else:
                    warnings.append(
                        f"Saved panel_visibility[{key!r}] is invalid and was ignored during restore."
                    )
            if restored_vis:
                restored["panel_visibility"] = restored_vis

    if "time_format_hms" in ui_data:
        time_format_hms = ui_data.get("time_format_hms")
        if isinstance(time_format_hms, bool):
            restored["time_format_hms"] = time_format_hms
        else:
            warnings.append(
                "Saved time_format_hms is invalid. The time-axis format preference was reset during restore."
            )

    min_splitter_parts = {
        "splitter_main": 2,
        "splitter_left": 2,
        "splitter_plot_tachograph": 2,
    }
    for key in ("splitter_main", "splitter_left", "splitter_plot_tachograph"):
        if key not in ui_data:
            continue
        sizes = ui_data.get(key)
        if (
            isinstance(sizes, (list, tuple))
            and len(sizes) >= min_splitter_parts[key]
            and all(isinstance(size, int) and size >= 0 for size in sizes)
            and sum(sizes) > 0
        ):
            restored[key] = list(sizes)
        else:
            warnings.append(
                f"Saved {key} is invalid. Splitter sizes were reset during restore."
            )

    if "edit_mode" in ui_data:
        edit_mode = ui_data.get("edit_mode")
        if edit_mode is None or edit_mode == "" or edit_mode in _EDIT_MODES:
            restored["edit_mode"] = edit_mode
        else:
            warnings.append(
                "Saved edit_mode is invalid. The edit tool selection was reset during restore."
            )

    for key in ("recording_panel_col_widths", "signal_panel_col_widths"):
        if key not in ui_data:
            continue
        widths = ui_data.get(key)
        if (
            isinstance(widths, (list, tuple))
            and widths
            and all(isinstance(w, int) and w >= 0 for w in widths)
        ):
            restored[key] = list(widths)

    if "signal_panel_column_layout" in ui_data:
        layout = ui_data.get("signal_panel_column_layout")
        if isinstance(layout, dict):
            order = layout.get("order", [])
            widths = layout.get("widths", {})
            if isinstance(order, (list, tuple)) and isinstance(widths, dict):
                restored["signal_panel_column_layout"] = {
                    "order": [str(item) for item in order],
                    "widths": {
                        str(key): int(value)
                        for key, value in widths.items()
                        if isinstance(value, int) and value >= 0
                    },
                }
            else:
                warnings.append(
                    "Saved signal_panel_column_layout is invalid. Signal column order was reset during restore."
                )
        else:
            warnings.append(
                "Saved signal_panel_column_layout is invalid. Signal column order was reset during restore."
            )

    return restored, warnings


def restore_ui_state(window, ui_data: dict[str, Any]) -> list[str]:
    """Restore saved UI state to the main window."""
    prepared_ui, warnings = prepare_ui_state_for_restore(ui_data)

    geo = prepared_ui.get("window_geometry")
    if geo:
        from PySide6.QtGui import QGuiApplication

        target_x = geo.get("x", 100)
        target_y = geo.get("y", 100)
        target_w = geo.get("w", 1400)
        target_h = geo.get("h", 900)
        on_screen = False
        for screen in QGuiApplication.screens():
            sg = screen.availableGeometry()
            if (
                target_x < sg.x() + sg.width()
                and target_x + target_w > sg.x()
                and target_y < sg.y() + sg.height()
                and target_y + target_h > sg.y()
            ):
                on_screen = True
                break
        if on_screen:
            window.setGeometry(target_x, target_y, target_w, target_h)

    vis = prepared_ui.get("panel_visibility", {})
    if "recordings" in vis:
        window._act_toggle_recordings.setChecked(vis["recordings"])
    if "signal_review" in vis:
        window._act_toggle_signals.setChecked(vis["signal_review"])
    if "stats" in vis:
        window._act_toggle_stats.setChecked(vis["stats"])
    if "poincare" in vis:
        window._act_toggle_poincare.setChecked(vis["poincare"])
    if "segment_editor" in vis:
        window._act_toggle_segment_editor.setChecked(vis["segment_editor"])

    if "time_format_hms" in prepared_ui:
        window._btn_time_fmt.setChecked(prepared_ui["time_format_hms"])

    for attr, key in (
        ("_main_splitter", "splitter_main"),
        ("_left_splitter", "splitter_left"),
        ("_plot_splitter", "splitter_plot_tachograph"),
    ):
        sizes = prepared_ui.get(key)
        if sizes and all(isinstance(size, int) for size in sizes) and hasattr(window, attr):
            getattr(window, attr).setSizes(sizes)
            if key == "splitter_plot_tachograph" and len(sizes) >= 2:
                window._plot_splitter_last_sizes = list(sizes[:2])

    edit_mode = prepared_ui.get("edit_mode")
    if edit_mode in _EDIT_MODES:
        window._edit_mode = edit_mode
        mode_actions = {
            "point": getattr(window, "_act_mode_point", None),
            "range": getattr(window, "_act_mode_range", None),
            "lasso": getattr(window, "_act_mode_lasso", None),
            "tier1_peak": getattr(window, "_act_mode_tier1_peak", None),
        }
        action = mode_actions.get(edit_mode)
        if action is not None:
            action.setChecked(True)

    rec_widths = prepared_ui.get("recording_panel_col_widths")
    if rec_widths and hasattr(window, "_recording_panel"):
        window._recording_panel.set_column_widths(rec_widths)

    sig_layout = prepared_ui.get("signal_panel_column_layout")
    sig_widths = prepared_ui.get("signal_panel_col_widths")
    if sig_layout and hasattr(window, "_signal_review_panel"):
        window._signal_review_panel.set_column_layout(sig_layout)
    elif sig_widths and hasattr(window, "_signal_review_panel"):
        window._signal_review_panel.set_column_widths(sig_widths)

    return warnings
