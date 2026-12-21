"""
nova_desktop.dialogs — Modal / modeless dialogs for the NOVA application.
"""

from nova_desktop.dialogs.correction_sandbox import CorrectionSandboxDialog
from nova_desktop.dialogs.export_dialog import ExportDialog
from nova_desktop.dialogs.export_parameters_dialog import ExportParametersDialog
from nova_desktop.dialogs.signal_selection_dialog import SignalSelectionDialog

__all__ = [
    "CorrectionSandboxDialog",
    "ExportDialog",
    "ExportParametersDialog",
    "SignalSelectionDialog",
]
