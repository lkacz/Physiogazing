"""Heuristic sigh-candidate labelling for respiratory belt recordings.

The implemented multiplier rule is a Physiogazing operational heuristic.
Cherniack et al. (1981) and Vlemincx et al. (2013) provide physiological
context for augmented breaths and sighing but do not validate this exact
single-belt classifier. The input is relative excursion, not tidal volume.

Classification rule
-------------------
A breath is labelled a sigh candidate when ALL of the following hold:

1. ``breath.valid`` is True
2. ``breath.local_quality >= config.sigh_min_quality``
3. ``breath.amplitude >= config.sigh_multiplier * local_baseline``

where ``local_baseline`` is derived from the last
``config.sigh_baseline_breaths`` valid breaths that preceded the
candidate -- optionally filtered to the same ``context_label`` when
``config.sigh_separate_context_baselines`` is True.

References
----------
- Cherniack NS, von Euler C, Głogowska M, Homma I (1981).
  "Characteristics and rate of occurrence of spontaneous and provoked
  augmented breaths." Acta Physiologica Scandinavica 111(3):349-360.
  doi:10.1111/j.1748-1716.1981.tb06747.x.
- Vlemincx E, Abelson JL, Lehrer PM, Davenport PW, Van Diest I,
  Van den Bergh O (2013). "Respiratory variability and sighing: a
  psychophysiological reset model." Biological Psychology 93(1):24-32.
  doi:10.1016/j.biopsycho.2012.12.001.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from respbelt.config import RespBeltConfig
from respbelt.models import BreathRecord


def _compute_baseline(
    amplitudes: Sequence[float],
    mode: str,
) -> float:
    """Compute a baseline amplitude from a sequence of recent amplitudes.

    Returns NaN if the input is empty or contains no finite values.
    """
    arr = np.asarray(list(amplitudes), dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float("nan")
    if mode == "rolling_trimmed_mean":
        # 20% trimmed mean -- drop the top/bottom 10% of values
        n = finite.size
        if n < 5:
            return float(np.median(finite))
        sorted_vals = np.sort(finite)
        k = max(1, int(0.1 * n))
        return float(np.mean(sorted_vals[k : n - k]))
    # Default: rolling_median
    return float(np.median(finite))


def classify_sighs(
    breaths: List[BreathRecord],
    config: RespBeltConfig,
) -> List[BreathRecord]:
    """Populate ``is_sigh`` and ``sigh_amplitude_ratio`` on each breath.

    Modifies the records in place AND returns the list for convenience.
    A no-op when ``config.sigh_detection_enabled`` is False.

    Baseline policy:
      - Only VALID breaths contribute to the baseline (invalid amplitude
        is meaningless).
      - Baseline is built from the most recent
        ``config.sigh_baseline_breaths`` qualifying breaths that
        PRECEDE the candidate in time.
      - With ``separate_context_baselines``, only breaths whose
        ``context_label`` matches the candidate's contribute.
      - If fewer than 3 qualifying breaths are available, the candidate
        cannot be classified (ratio stays NaN, is_sigh stays False).

    Quality gate:
      - Candidates with ``local_quality < config.sigh_min_quality`` are
        skipped (ratio stays NaN). This is an internal software gate, not a
        calibrated probability or validated noise discriminator.
    """
    if not config.sigh_detection_enabled:
        return breaths
    if not breaths:
        return breaths

    n_baseline = int(config.sigh_baseline_breaths)
    multiplier = float(config.sigh_multiplier)
    min_q = float(config.sigh_min_quality)
    separate_ctx = bool(config.sigh_separate_context_baselines)
    mode = config.sigh_baseline_mode

    # Running per-context pool of recent valid amplitudes.  Keep last
    # n_baseline qualifying amplitudes for each context (or the empty
    # string when no context).
    pools: dict[str, list[float]] = {}

    # Floor for first classification: at least 3 qualifying breaths
    # (irreducible -- a 2-breath median is not a baseline) but never
    # less than the configured n_baseline_breaths once n_baseline >= 3.
    # Previously the gate was hard-coded to 3 regardless of config, so
    # users who configured n_baseline=10 saw classification fire after
    # only 3 priors -- silent semantic mismatch with user intent.
    classify_min_pool = max(3, n_baseline)

    for br in breaths:
        # context_label MUST be a string per BreathRecord dataclass
        # default; defensive validation guards against direct
        # construction bypasses.
        ctx_raw = getattr(br, "context_label", "") or ""
        if not isinstance(ctx_raw, str):
            ctx_raw = ""
        ctx = ctx_raw if (separate_ctx and ctx_raw) else ""

        # Look up the pool that governs this breath.
        pool = pools.setdefault(ctx, [])
        baseline = (
            _compute_baseline(pool, mode=mode)
            if len(pool) >= classify_min_pool
            else float("nan")
        )

        # Quality / validity gates.
        if not br.valid or not np.isfinite(br.amplitude) or br.amplitude <= 0:
            continue
        if not np.isfinite(br.local_quality) or br.local_quality < min_q:
            continue

        # Classification against the PRECEDING baseline.
        is_sigh_now = False
        if np.isfinite(baseline) and baseline > 0:
            ratio = float(br.amplitude) / float(baseline)
            br.sigh_amplitude_ratio = ratio
            is_sigh_now = bool(ratio >= multiplier)
            br.is_sigh = is_sigh_now

        # Update the pool AFTER classification.  Exclude classified
        # sighs from the baseline pool: Vlemincx 2013 documents that
        # sighs cluster in pairs/triples within ~30 s, and including
        # them in the rolling baseline pulled the median upward
        # enough to mask subsequent sighs in the cluster.  Real
        # breaths still update the pool so the baseline tracks
        # session-wide drift.
        if not is_sigh_now:
            pool.append(float(br.amplitude))
            if len(pool) > n_baseline:
                pool.pop(0)

    return breaths


def count_sighs_per_window(
    breaths: List[BreathRecord],
    window_start_sec: float,
    window_end_sec: float,
) -> int:
    """Count sighs whose peak_sec falls within [window_start, window_end)."""
    if not breaths:
        return 0
    return sum(
        1 for br in breaths
        if br.is_sigh and window_start_sec <= br.peak_sec < window_end_sec
    )
