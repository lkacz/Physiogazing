"""Windows native-fault dialog suppression helpers.

The desktop app and the pytest harness both need this before native libraries
have a chance to crash. Keep it independent of Qt so it can run very early.
"""

from __future__ import annotations

import logging
import os

WINDOWS_FAULT_DIALOG_ERROR_MODE = 0x0001 | 0x0002 | 0x8000
WER_FAULT_REPORTING_NO_UI = 0x20


def suppress_windows_fault_dialog() -> None:
    """Avoid modal Windows debugger dialogs after native access violations.

    Native faults bypass Python exception hooks. This asks Windows not to open
    blocking fault/debugger UI for the current process while preserving an
    explicit opt-in for native debugging.
    """
    if os.name != "nt" or os.environ.get("PHYSIOGAZING_SHOW_WINDOWS_CRASH_DIALOG"):
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        previous = kernel32.SetErrorMode(WINDOWS_FAULT_DIALOG_ERROR_MODE)
        kernel32.SetErrorMode(previous | WINDOWS_FAULT_DIALOG_ERROR_MODE)

        set_thread_error_mode = getattr(kernel32, "SetThreadErrorMode", None)
        if callable(set_thread_error_mode):
            set_thread_error_mode(WINDOWS_FAULT_DIALOG_ERROR_MODE, None)

        wer = getattr(ctypes.windll, "wer", None)
        wer_set_flags = (
            getattr(wer, "WerSetFlags", None) if wer is not None else None
        )
        if callable(wer_set_flags):
            wer_set_flags(WER_FAULT_REPORTING_NO_UI)
    except Exception:
        logging.getLogger(__name__).debug(
            "Could not suppress Windows native fault dialog", exc_info=True
        )
