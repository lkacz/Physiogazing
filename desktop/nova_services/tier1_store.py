"""Raw-signal memory-release helpers for Tier 1.

Raw-signal persistence lives in :mod:`nova_services.cache_service`
(``save_parsed_session`` / ``load_parsed_session``, driven by
``nova_desktop/workers/tier1_worker.py``).  This module only holds the helper
that drops in-memory references to memory-mapped raw arrays.
"""

from __future__ import annotations

import logging
from typing import Any

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


def release_raw_signal_memmaps(raw_signals: dict[str, Any]) -> int:
    """Drop memmap-backed array references held by each RawSignalSeries.

    Returns the number of channels released.  On Windows the file handle for
    a numpy memmap is held until the array reference is released and gc runs,
    so the backing file stays locked until this is called.

    Call this when switching active recordings or closing a study.

    WARNING: this zeroes ``y_values``/``n_samples``.  For an in-RAM recording
    that destroys live data rather than unlocking a file, so callers on
    cancel/error paths must pass only genuinely memmap-backed channels (see
    ``MainWindow._release_active_session_memmaps(memmap_only=True)``).
    """
    if not raw_signals:
        return 0
    import numpy as _np
    _empty = _np.array([], dtype=_np.float64)
    n_released = 0
    failed: list[str] = []
    for key, ch in raw_signals.items():
        try:
            ch.y_values = _empty
            ch.x_time_sec = None
            ch.quality_mask = None
            ch.n_samples = 0
            n_released += 1
        except (AttributeError, TypeError) as exc:
            # A channel that cannot be released is exactly the case this
            # helper exists to prevent: on Windows its backing file stays
            # locked for the rest of the process.  Never swallow it.
            failed.append(str(key))
            logger.warning(
                "Could not release raw signal memmap for channel '%s' "
                "(%s: %s).  Its backing file may stay locked until the "
                "process exits.",
                key,
                type(exc).__name__,
                exc,
            )
    if failed:
        diag.event(
            "tier1.memmap_release_failed",
            {
                "n_failed": len(failed),
                "n_released": n_released,
                "channels": failed[:20],
            },
            level="warn",
        )
    if n_released:
        diag.event(
            "tier1.memmaps_released",
            {"n_released": n_released, "n_channels": len(raw_signals)},
        )
        logger.debug(
            "Released %d raw signal memmap reference(s).", n_released,
        )
    return n_released
