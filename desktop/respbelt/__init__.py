"""
respbelt - Respiratory belt signal analysis package.

Estimates respiratory rate and relative respiratory depth from respiratory
belt signals (RIP/inductance and piezo/PVDF), with confidence-aware outputs
and structured quality assessment.

Key functions
-------------
process_resp_belt : High-level one-call API.
recommend_analysis_path : Navigation helper for choosing the right analysis mode.

Key classes
-----------
RespiratoryBeltProcessor : Object-oriented processing API.
RespBeltConfig : Full processing configuration.
RespBeltResult : Structured result container.

Scientific position
-------------------
Single-belt respiratory "depth" is a **relative** measure.  This package
never presents single-belt amplitude as absolute tidal volume.  Calibrated
volume estimates require an explicit calibration pathway with a suitable
reference signal.
"""

from respbelt.config import (
    RespBeltConfig,
    make_config,
    MODE_PRESETS,
)
from respbelt.models import (
    RespBeltResult,
    BreathRecord,
    WindowRecord,
    ArtifactFlags,
    CalibrationStatus,
)
from respbelt.navigation import recommend_analysis_path
from respbelt.processor import (
    RespiratoryBeltProcessor,
    process_resp_belt,
)

__version__ = "0.1.0"

__all__ = [
    "process_resp_belt",
    "recommend_analysis_path",
    "RespiratoryBeltProcessor",
    "RespBeltConfig",
    "RespBeltResult",
    "BreathRecord",
    "WindowRecord",
    "ArtifactFlags",
    "CalibrationStatus",
    "make_config",
    "MODE_PRESETS",
    "__version__",
]
