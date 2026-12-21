"""
Entry point for the Physiogazing desktop application.

Usage
-----
    python -m nova_desktop.main [SESSION_FOLDER | SESSION_FILE ... | REVIEW.nova-workspace | STUDY.nova-study]
    python -m nova_desktop.main [--study-workspace | --open-study STUDY.nova-study | --finapres]
    python -m nova_desktop.main --finapres-catalog PATH/TO/inventory.json
    python -m nova_desktop.main --labchart-catalog PATH/TO/catalog.json

Crash reports are written to ``~/.physiogazing/physiogazing_crash.log`` when possible.
"""

from __future__ import annotations

import argparse
import faulthandler
import logging
import logging.handlers
import os
import re
import sys
import tempfile
import threading
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO

from nova_services.windows_faults import (
    suppress_windows_fault_dialog as _suppress_windows_fault_dialog,
)

_suppress_windows_fault_dialog()

from PySide6.QtCore import QSettings, Qt, QThread, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QMessageBox

from nova_desktop.checkbox_style import install_readable_checkbox_style
from nova_desktop.stylesheet import build_stylesheet
from nova_services.app_metadata import APP_NAME, APP_ORGANIZATION, profile_directory

_SCREENSHOT_SIZE_RE = re.compile(r"^\s*(\d{3,5})\s*x\s*(\d{3,5})\s*$")
_TRANSIENT_STUDY_DIR_PREFIXES = (
    "physiogazing-headless-export-",
    "physiogazing-store-screenshot-",
)
_SETTINGS_DIR_ENV = "PHYSIOGAZING_QSETTINGS_DIR"


def _configure_settings_storage(*, settings_cls=QSettings) -> Path | None:
    """Route QSettings to an explicit directory when automation requests it.

    On Windows, changing ``USERPROFILE`` does not isolate native QSettings
    because Qt stores them in the current user's registry hive. Screenshot and
    startup-smoke helpers set ``PHYSIOGAZING_QSETTINGS_DIR`` so those processes do
    not read or mutate the researcher's normal recent-study history or UI
    preferences.
    """

    raw_path = os.environ.get(_SETTINGS_DIR_ENV, "").strip()
    if not raw_path:
        return None

    settings_dir = Path(raw_path).expanduser().resolve()
    settings_dir.mkdir(parents=True, exist_ok=True)
    ini_format = settings_cls.Format.IniFormat
    settings_cls.setDefaultFormat(ini_format)
    settings_cls.setPath(
        ini_format,
        settings_cls.Scope.UserScope,
        str(settings_dir),
    )
    return settings_dir


# ── crash logger ────────────────────────────────────────────────────

def _crash_log_path() -> Path:
    """Return a writable path for the crash log.

    Tries the user's home directory first, falls back to CWD with a
    warning printed to stderr so the user is aware.
    """
    home = profile_directory()
    try:
        home.mkdir(parents=True, exist_ok=True)
        return home / "physiogazing_crash.log"
    except OSError as exc:
        fallback = Path("physiogazing_crash.log")
        print(
            f"WARNING: Could not create crash log directory {home} ({exc}).  "
            f"Crash log will be written to {fallback.resolve()} instead.",
            file=sys.stderr,
        )
        return fallback


_CRASH_LOG = _crash_log_path()
_CRASH_HANDLER_INSTALLED = False
_THREAD_CRASH_HANDLER_INSTALLED = False
_NATIVE_FAULT_LOG_FH: IO[str] | None = None


def _append_crash_entry(entry: str) -> None:
    try:
        with open(_CRASH_LOG, "a", encoding="utf-8") as fh:
            fh.write(entry)
    except OSError:
        # If the log file is not writable, dump to stderr as a last resort.
        sys.stderr.write(entry)


def _install_native_fault_diagnostics() -> None:
    """Enable all-thread Python tracebacks for native crashes."""
    global _NATIVE_FAULT_LOG_FH

    _suppress_windows_fault_dialog()
    if _NATIVE_FAULT_LOG_FH is not None:
        return
    try:
        _CRASH_LOG.parent.mkdir(parents=True, exist_ok=True)
        _NATIVE_FAULT_LOG_FH = open(_CRASH_LOG, "a", encoding="utf-8")
        faulthandler.enable(file=_NATIVE_FAULT_LOG_FH, all_threads=True)
    except Exception:
        _NATIVE_FAULT_LOG_FH = None
        logging.getLogger(__name__).debug(
            "Could not enable native fault diagnostics", exc_info=True
        )


def _format_exception_entry(
    heading: str,
    exc_type,
    exc_value,
    exc_tb,
) -> str:
    stamp = datetime.now().isoformat(sep=" ", timespec="seconds")
    return (
        f"\n{'=' * 72}\n"
        f"{heading} - {stamp}\n"
        f"{'=' * 72}\n"
        + "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    )


def _install_crash_handler() -> None:
    """Install Python and native crash logging hooks."""
    global _CRASH_HANDLER_INSTALLED, _THREAD_CRASH_HANDLER_INSTALLED

    _install_native_fault_diagnostics()
    if _CRASH_HANDLER_INSTALLED:
        return

    original_hook = sys.excepthook

    def _crash_hook(exc_type, exc_value, exc_tb):
        entry = _format_exception_entry(
            "NOVA CRASH",
            exc_type,
            exc_value,
            exc_tb,
        )
        _append_crash_entry(entry)
        original_hook(exc_type, exc_value, exc_tb)

    sys.excepthook = _crash_hook
    _CRASH_HANDLER_INSTALLED = True

    if not _THREAD_CRASH_HANDLER_INSTALLED:
        original_thread_hook = threading.excepthook

        def _thread_crash_hook(args: threading.ExceptHookArgs) -> None:
            if args.exc_type is not SystemExit:
                entry = _format_exception_entry(
                    f"NOVA THREAD CRASH ({getattr(args.thread, 'name', 'unknown')})",
                    args.exc_type,
                    args.exc_value,
                    args.exc_traceback,
                )
                _append_crash_entry(entry)
            original_thread_hook(args)

        threading.excepthook = _thread_crash_hook
        _THREAD_CRASH_HANDLER_INSTALLED = True


# ── single-instance lock ────────────────────────────────────────────

_APP_LOCK_FH: IO[str] | None = None  # kept open for the process lifetime


def _acquire_app_lock() -> bool:
    """Try to acquire an exclusive process-wide lock.

    Returns True if this is the first instance.  Returns False (without
    raising) if another instance already holds the lock.

    The lock is a 1-byte exclusive file lock on ``~/.physiogazing/app.lock``.
    It is released automatically when the process exits (file handle
    closed by the OS), so no explicit cleanup is needed.
    """
    global _APP_LOCK_FH
    lock_path = profile_directory() / "app.lock"
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh: IO[str] = open(lock_path, "w", encoding="utf-8")  # noqa: SIM115
        fh.write(str(os.getpid()))
        fh.flush()
        fh.seek(0)
        try:
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except ImportError:
            import fcntl  # type: ignore[import-not-found]
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _APP_LOCK_FH = fh  # keep reference alive → lock stays held
        return True
    except OSError:
        return False


# ── CLI argument parser ─────────────────────────────────────────────

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="physiogazing",
        description="Physiogazing research preview for multimodal signal analysis",
    )
    parser.add_argument("--demo", action="store_true", help="Create and explore a synthetic study")
    parser.add_argument(
        "paths", nargs="*", metavar="PATH",
        help="A Finapres folder, its source files, a .nova-workspace file, or a .nova-study file",
    )
    parser.add_argument(
        "--open-study",
        metavar="STUDY",
        default=None,
        help="Open a .nova-study file on startup",
    )
    parser.add_argument(
        "--study-workspace", action="store_true",
        help="Resume the last study if available. With no arguments the workspace shows Welcome.",
    )
    parser.add_argument(
        "--finapres", action="store_true",
        help="Open the single-session Finapres reviewer",
    )
    parser.add_argument(
        "--finapres-catalog", metavar="INDEX",
        help="Open a prepared recording catalog in the Finapres window",
    )
    parser.add_argument(
        "--labchart-catalog", metavar="INDEX",
        help="Inspect prepared LabChart recordings and their local review notes",
    )
    parser.add_argument(
        "--no-restore-last-study",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--smoke-startup-ms",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--store-screenshot",
        metavar="PNG",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--store-screenshot-size",
        default="1366x768",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--store-screenshot-ms",
        type=int,
        default=1500,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--store-screenshot-scenario",
        default="",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    if args.finapres and (args.demo or args.study_workspace or args.paths or args.open_study
                          or args.labchart_catalog or args.finapres_catalog or args.store_screenshot_scenario):
        parser.error("Use --finapres on its own to open the single-session reviewer.")
    if args.demo and (args.paths or args.open_study or args.study_workspace
                      or args.labchart_catalog or args.finapres_catalog or args.store_screenshot_scenario):
        parser.error("Choose either --demo or an existing recording, catalog or study.")
    if args.labchart_catalog and (
        args.finapres_catalog or args.paths or args.open_study or args.study_workspace
        or args.store_screenshot_scenario
    ):
        parser.error("Choose either a LabChart catalog or another startup target.")
    if args.finapres_catalog and (args.paths or args.open_study or args.study_workspace or args.store_screenshot_scenario):
        parser.error("Choose either a Finapres catalog or a startup recording or study.")
    if args.paths:
        if args.open_study:
            parser.error("Choose one startup recording or study.")
        if any(Path(path).suffix.lower() == ".nova-study" for path in args.paths):
            if len(args.paths) != 1:
                parser.error("Open one .nova-study file at a time.")
            args.open_study = args.paths.pop()
        elif args.study_workspace or args.store_screenshot_scenario:
            parser.error("Open Finapres recording paths in the single-session workspace.")
        elif len(args.paths) > 1 and any(Path(path).suffix.lower() == ".nova-workspace" for path in args.paths):
            parser.error("Open one .nova-workspace file at a time.")
    return args


def _startup_target(args: argparse.Namespace) -> str:
    """Paths to studies have already been normalized into open_study."""
    if args.labchart_catalog:
        return "labchart"
    if args.finapres or args.finapres_catalog or args.paths:
        return "finapres"
    return "study"


def _parse_screenshot_size(value: str) -> tuple[int, int]:
    match = _SCREENSHOT_SIZE_RE.match(value)
    if match is None:
        raise ValueError(
            f"Screenshot size must use WIDTHxHEIGHT format, got {value!r}"
        )
    width = int(match.group(1))
    height = int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError("Screenshot width and height must be positive")
    return width, height


def _normalize_application_font(app: QApplication) -> None:
    """Ensure Qt starts with a point-sized font, not a pixel-only font.

    Some Windows/Qt combinations can expose the default UI font as pixel-sized,
    where ``QFont.pointSize()`` is ``-1``.  A few Qt paths still copy that value
    back through ``setPointSize()``, which produces noisy startup warnings.
    """
    font = QFont(app.font())
    if font.pointSize() > 0:
        return

    point_size = 10
    point_size_f = font.pointSizeF()
    if point_size_f > 0:
        point_size = int(round(point_size_f))
    elif font.pixelSize() > 0:
        point_size = int(round(font.pixelSize() * 0.75))
    font.setPointSize(max(1, point_size))
    app.setFont(font)


def _is_transient_autorestore_path(path: Path) -> bool:
    """Return True for generated temp studies that must not auto-restore."""

    try:
        resolved = path.resolve(strict=False)
        temp_root = Path(tempfile.gettempdir()).resolve(strict=False)
    except OSError:
        return False
    if resolved == temp_root or temp_root not in resolved.parents:
        return False
    return any(
        part.startswith(_TRANSIENT_STUDY_DIR_PREFIXES)
        for part in resolved.parts
    )


def _schedule_store_screenshot(
    *,
    app: QApplication,
    window,
    output_path: Path,
    delay_ms: int,
    logger: logging.Logger,
    scenario: str = "",
) -> None:
    def _capture() -> None:
        try:
            _apply_store_screenshot_scenario(window, scenario)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            pixmap = window.grab()
            if pixmap.isNull():
                raise RuntimeError("Captured screenshot pixmap was empty")
            if not pixmap.save(str(output_path), "PNG"):
                raise RuntimeError(f"Could not save screenshot to {output_path}")
            logger.info("Store screenshot written to %s", output_path)
            app.exit(0)
        except Exception:
            logger.exception("Store screenshot capture failed")
            app.exit(2)

    QTimer.singleShot(max(0, delay_ms), _capture)


# ── main ────────────────────────────────────────────────────────────
# Store screenshot view presets.
def _set_action_checked(window, attr: str, checked: bool) -> None:
    action = getattr(window, attr, None)
    if action is not None and hasattr(action, "setChecked"):
        action.setChecked(checked)


def _apply_store_screenshot_scenario(window, scenario: str) -> None:
    """Apply a non-interactive view preset just before screenshot capture."""
    key = (scenario or "").strip().lower().replace("_", "-")
    if not key or key == "default":
        return

    if key == "study-focus":
        _set_action_checked(window, "_act_toggle_recordings", True)
        _set_action_checked(window, "_act_toggle_signals", True)
        _set_action_checked(window, "_act_toggle_stats", True)
        _set_action_checked(window, "_act_toggle_poincare", True)
        _set_action_checked(window, "_act_toggle_segment_editor", True)
    elif key == "signal-review":
        _set_action_checked(window, "_act_toggle_recordings", False)
        _set_action_checked(window, "_act_toggle_signals", True)
        _set_action_checked(window, "_act_toggle_stats", True)
        _set_action_checked(window, "_act_toggle_poincare", False)
        _set_action_checked(window, "_act_toggle_segment_editor", True)
    elif key == "segments":
        _set_action_checked(window, "_act_toggle_recordings", True)
        _set_action_checked(window, "_act_toggle_signals", False)
        _set_action_checked(window, "_act_toggle_stats", False)
        _set_action_checked(window, "_act_toggle_poincare", False)
        _set_action_checked(window, "_act_toggle_segment_editor", True)
        right_tabs = getattr(window, "_right_tabs", None)
        segment_editor = getattr(window, "_segment_editor_panel", None)
        if right_tabs is not None and segment_editor is not None:
            right_tabs.setCurrentWidget(segment_editor)
    elif key in {"pipeline-studio", "pipeline"}:
        _set_action_checked(window, "_act_toggle_recordings", True)
        _set_action_checked(window, "_act_toggle_signals", True)
        toggle_pipeline = getattr(window, "_toggle_pipeline_studio_panel", None)
        if callable(toggle_pipeline):
            toggle_pipeline(True)
        panel = getattr(window, "_pipeline_studio_dock_panel", None)
        if panel is not None:
            mode_combo = getattr(panel, "_mode_combo", None)
            if mode_combo is not None and hasattr(mode_combo, "findData"):
                index = mode_combo.findData("advanced")
                if index >= 0 and hasattr(mode_combo, "setCurrentIndex"):
                    mode_combo.setCurrentIndex(index)
            refresh = getattr(panel, "refresh", None)
            if callable(refresh):
                refresh()
            fit = getattr(panel, "_fit_in_view", None)
            if callable(fit):
                fit()


def _after_startup_load(job: QThread | None, action: Callable[[], None]) -> None:
    """Schedule automation after a positional recording has finished loading."""
    from nova_desktop.workers.base_worker import after_worker_finished

    after_worker_finished(job, action)


def main(argv: list[str] | None = None) -> int:
    """Launch the NOVA desktop application and return the exit code."""

    _install_crash_handler()
    args = _parse_args(argv)
    _configure_settings_storage()

    # Reject a second instance before any heavy initialisation.
    # A minimal QApplication is required to show the error dialog.
    if not _acquire_app_lock():
        if args.smoke_startup_ms > 0 or args.store_screenshot:
            print(f"{APP_NAME} is already running.", file=sys.stderr)
            return 1
        _app = QApplication.instance() or QApplication(sys.argv)
        _normalize_application_font(_app)
        while True:
            msg = QMessageBox()
            msg.setWindowTitle(APP_NAME)
            msg.setIcon(QMessageBox.Icon.Warning)
            msg.setText(f"{APP_NAME} is already running.")
            msg.setInformativeText(
                f"Only one instance of {APP_NAME} may run at a time to prevent data corruption.\n"
                "Please use the existing window, or close it and click Retry."
            )
            retry_btn = msg.addButton("Retry", QMessageBox.ButtonRole.AcceptRole)
            msg.addButton(QMessageBox.StandardButton.Ok)
            msg.exec()
            if msg.clickedButton() is retry_btn and _acquire_app_lock():
                break
            if msg.clickedButton() is not retry_btn:
                return 1

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    log_dir = profile_directory()
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / "physiogazing.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.getLogger().addHandler(file_handler)

    logger = logging.getLogger("nova_desktop")

    # Start diagnostic flight recorder before anything else
    from nova_services.diagnostic_recorder import diag
    diag.start_session()

    # Initialize persistent reports for vibe-coding feedback
    from nova_services.report_writer import (
        update_diagnostic_link, write_report_index, reset_llm_log,
    )
    if diag.current_log_path:
        update_diagnostic_link(diag.current_log_path)
    reset_llm_log()
    write_report_index()

    # Enable clean fractional scaling on HiDPI displays (125%, 150%, 200%).
    # Round avoids 1px misalignment artefacts on Windows at non-integer ratios.
    # Must be called BEFORE QApplication construction — has no effect on an
    # already-existing instance.
    existing_app = QApplication.instance()
    if existing_app is None:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.Round
        )

    app = existing_app or QApplication(sys.argv)
    _normalize_application_font(app)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_ORGANIZATION)
    install_readable_checkbox_style(app)
    app.setStyleSheet(build_stylesheet())
    _normalize_application_font(app)
    from nova_desktop.file_dialog_memory import install_file_dialog_memory
    install_file_dialog_memory()

    # Shut down diagnostic recorder on app close
    def _on_quit():
        import time as _time
        event_counts = (
            dict(diag._summary.event_counts)
            if hasattr(diag, "_summary") and hasattr(diag._summary, "event_counts")
            else {}
        )
        diag.event("app.shutdown", {
            "elapsed_s": round(_time.time() - diag._session_start, 2),
            "event_counts": event_counts,
        })
        diag.close_session()
    app.aboutToQuit.connect(_on_quit)

    if args.demo:
        from nova_desktop.preview_study import create_example_study
        try:
            args.open_study = str(create_example_study())
        except Exception as exc:
            logger.exception("Could not create the synthetic study")
            if not args.smoke_startup_ms:
                QMessageBox.warning(None, APP_NAME, f"Could not create the synthetic study. {exc}")
            return 1
    target = _startup_target(args)
    if target == "labchart":
        from nova_desktop.finapres_catalog import published_labchart_catalog
        from nova_desktop.labchart_review import LabChartReview
        try:
            window = LabChartReview(published_labchart_catalog(Path(args.labchart_catalog).resolve()))
        except Exception as exc:
            logger.exception("Could not open the LabChart review catalog")
            if not (args.smoke_startup_ms or args.store_screenshot):
                QMessageBox.critical(None, "LabChart review", str(exc))
            return 1
    elif target == "study":
        from nova_desktop.main_window import MainWindow
        window = MainWindow()
    else:
        from nova_desktop.finapres_window import FinapresWindow
        window = FinapresWindow()
    store_screenshot_path = (
        Path(args.store_screenshot).resolve() if args.store_screenshot else None
    )
    if store_screenshot_path is not None:
        try:
            screenshot_width, screenshot_height = _parse_screenshot_size(
                args.store_screenshot_size
            )
        except ValueError as exc:
            logger.error("%s", exc)
            return 2
        window.resize(screenshot_width, screenshot_height)
        window.move(0, 0)
    window.show()

    # Handle CLI shortcuts
    startup_job = None
    if args.open_study:
        path = Path(args.open_study).resolve()
        if path.is_file():
            logger.info("Opening study from CLI: %s", path)
            window.open_study(str(path))
            startup_job = window._active_worker
        else:
            logger.warning("Study file not found: %s", path)

    elif args.finapres_catalog:
        window.browser.show_list(args.finapres_catalog)
    elif args.paths:
        startup_job = window.load_paths(args.paths)
    elif (
        args.study_workspace and not args.no_restore_last_study
        and store_screenshot_path is None
        and args.smoke_startup_ms <= 0
    ):
        # Auto-restore last study
        try:
            settings = QSettings()
            last_study = settings.value("last_study", "")
            if last_study:
                last_study_path = Path(last_study)
                if _is_transient_autorestore_path(last_study_path):
                    logger.warning(
                        "Skipping auto-restore for transient generated study: %s",
                        last_study,
                    )
                    settings.remove("last_study")
                elif last_study_path.is_file():
                    logger.info("Auto-restoring last study: %s", last_study)
                    window.open_study(str(last_study))
        except Exception:
            logger.warning("Could not auto-restore last study from settings", exc_info=True)

    if store_screenshot_path is not None:
        logger.info(
            "Store screenshot mode will capture %s after %d ms.",
            store_screenshot_path,
            args.store_screenshot_ms,
        )

        def capture() -> None:
            _schedule_store_screenshot(
                app=app,
                window=window,
                output_path=store_screenshot_path,
                delay_ms=args.store_screenshot_ms,
                logger=logger,
                scenario=args.store_screenshot_scenario,
            )

        _after_startup_load(startup_job, capture)
    elif args.smoke_startup_ms > 0:
        logger.info("Smoke startup mode will quit after %d ms.", args.smoke_startup_ms)
        _after_startup_load(startup_job, lambda: QTimer.singleShot(args.smoke_startup_ms, app.quit))

    from nova_desktop.worker_lifecycle import collect_plot_cycles_on_gui_thread

    with collect_plot_cycles_on_gui_thread():
        return app.exec()


if __name__ == "__main__":
    sys.exit(main())
