"""Remember the last directory used by native file dialogs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog

_SETTINGS_KEY = "file_dialogs/last_directory"


def _valid_directory(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        path = Path(text)
    except (OSError, ValueError):
        return ""
    return str(path) if path.is_dir() else ""


def _remembered_directory(settings_factory: Callable[[], QSettings]) -> str:
    try:
        return _valid_directory(settings_factory().value(_SETTINGS_KEY, ""))
    except Exception:
        return ""


def _initial_path_with_memory(
    initial: Any,
    *,
    settings_factory: Callable[[], QSettings] = QSettings,
) -> str:
    """Return an initial dialog path rooted in the remembered directory.

    Empty dialog directories and relative default filenames should open from
    the last directory the user actually chose. Explicit absolute paths are
    left alone so caller-provided paths still work as intended.
    """

    remembered = _remembered_directory(settings_factory)
    text = str(initial or "").strip()
    if not remembered:
        return text
    if not text:
        return remembered

    try:
        path = Path(text)
    except (OSError, ValueError):
        return remembered
    if path.is_absolute():
        return text
    return str(Path(remembered) / path)


def _store_last_directory(
    selected: Any,
    *,
    selected_is_directory: bool = False,
    settings_factory: Callable[[], QSettings] = QSettings,
) -> None:
    text = str(selected or "").strip()
    if not text:
        return
    try:
        path = Path(text)
    except (OSError, ValueError):
        return
    directory = path if selected_is_directory else path.parent
    if not str(directory):
        return
    try:
        settings_factory().setValue(_SETTINGS_KEY, str(directory))
    except Exception:
        return


def _replace_dir_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    settings_factory: Callable[[], QSettings],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    prepared_args = list(args)
    prepared_kwargs = dict(kwargs)
    if "dir" in prepared_kwargs:
        prepared_kwargs["dir"] = _initial_path_with_memory(
            prepared_kwargs.get("dir", ""),
            settings_factory=settings_factory,
        )
    elif len(prepared_args) >= 3:
        prepared_args[2] = _initial_path_with_memory(
            prepared_args[2],
            settings_factory=settings_factory,
        )
    return tuple(prepared_args), prepared_kwargs


def install_file_dialog_memory(
    *,
    settings_factory: Callable[[], QSettings] = QSettings,
) -> None:
    """Patch QFileDialog convenience functions to remember the last directory."""

    if getattr(QFileDialog, "_nova_file_dialog_memory_installed", False):
        return

    original_open_file = QFileDialog.getOpenFileName
    original_open_files = QFileDialog.getOpenFileNames
    original_save_file = QFileDialog.getSaveFileName
    original_existing_directory = QFileDialog.getExistingDirectory

    def get_open_file_name(*args: Any, **kwargs: Any):
        call_args, call_kwargs = _replace_dir_arg(
            args,
            kwargs,
            settings_factory=settings_factory,
        )
        result = original_open_file(*call_args, **call_kwargs)
        if result and result[0]:
            _store_last_directory(result[0], settings_factory=settings_factory)
        return result

    def get_open_file_names(*args: Any, **kwargs: Any):
        call_args, call_kwargs = _replace_dir_arg(
            args,
            kwargs,
            settings_factory=settings_factory,
        )
        result = original_open_files(*call_args, **call_kwargs)
        if result and result[0]:
            selected = list(result[0])
            if selected:
                _store_last_directory(selected[0], settings_factory=settings_factory)
        return result

    def get_save_file_name(*args: Any, **kwargs: Any):
        call_args, call_kwargs = _replace_dir_arg(
            args,
            kwargs,
            settings_factory=settings_factory,
        )
        result = original_save_file(*call_args, **call_kwargs)
        if result and result[0]:
            _store_last_directory(result[0], settings_factory=settings_factory)
        return result

    def get_existing_directory(*args: Any, **kwargs: Any):
        call_args, call_kwargs = _replace_dir_arg(
            args,
            kwargs,
            settings_factory=settings_factory,
        )
        result = original_existing_directory(*call_args, **call_kwargs)
        if result:
            _store_last_directory(
                result,
                selected_is_directory=True,
                settings_factory=settings_factory,
            )
        return result

    QFileDialog.getOpenFileName = staticmethod(get_open_file_name)
    QFileDialog.getOpenFileNames = staticmethod(get_open_file_names)
    QFileDialog.getSaveFileName = staticmethod(get_save_file_name)
    QFileDialog.getExistingDirectory = staticmethod(get_existing_directory)
    QFileDialog._nova_file_dialog_memory_installed = True
