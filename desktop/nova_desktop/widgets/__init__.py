"""
nova_desktop.widgets — Reusable UI panels for the NOVA main window.
"""

from nova_desktop.widgets.recording_panel import RecordingPanel
from nova_desktop.widgets.signal_selector import SignalSelectorWidget
from nova_desktop.widgets.settings_panel import SettingsPanel
from nova_desktop.widgets.stats_panel import StatsPanel
from nova_desktop.widgets.segment_coverage_panel import SegmentCoveragePanel
from nova_desktop.widgets.poincare_panel import PoincarePanel
from nova_desktop.widgets.segment_editor_panel import SegmentEditorPanel

__all__ = [
    "RecordingPanel",
    "SignalSelectorWidget",
    "SettingsPanel",
    "StatsPanel",
    "SegmentCoveragePanel",
    "PoincarePanel",
    "SegmentEditorPanel",
]
