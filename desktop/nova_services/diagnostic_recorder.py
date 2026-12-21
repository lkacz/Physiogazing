"""
Singleton flight recorder for structured diagnostic events.

Usage anywhere in the codebase::

    from nova_services.diagnostic_recorder import diag

    # Simple event
    diag.event("detection.started", {
        "signal_id": sig.signal_id,
        "method": settings["method"],
    })

    # Timed operation (wall_ms auto-recorded)
    with diag.measure("detection.rolling_stats", {"signal_id": sig.signal_id}):
        result = compute_rolling_mad(...)

    # Data integrity checkpoint
    diag.checkpoint("data.shape_check", {
        "signal_id": sig.signal_id,
        "array_name": "y_cleaned",
        "shape": list(sig.y_cleaned.shape),
    })

    # Decision branch
    diag.branch("detection.profile_lookup", {
        "signal_id": sig.signal_id,
        "branch": "fallback_to_defaults",
        "reason": "No profile mapped",
    })

    # Data snapshot with hash for provenance
    diag.snapshot("provenance.stage_output", {
        "stage": "detection",
        "signal_id": sig.signal_id,
    }, arrays={"y_cleaned": sig.y_cleaned, "outlier_flags": sig.outlier_flags})

    # Dual-reality tracking
    diag.reality("display", "comparison_png", {
        "signal_id": sig.signal_id,
        "segment": "Baseline",
    }, data_array=display_data)
"""

from __future__ import annotations

import atexit
import hashlib
import json
import math
import logging
import os
import platform
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

from nova_services.app_metadata import profile_directory

import numpy as np


logger = logging.getLogger(__name__)

_DIAGNOSTICS_DIR: Path | None = None

# Level ranks for cheap min-level comparisons. Higher rank = higher severity.
_LEVEL_RANK: dict[str, int] = {
    "debug": 10,
    "info": 20,
    "warn": 30,
    "error": 40,
    "fatal": 50,
}

# ---------------------------------------------------------------------------
# Utility: numpy-safe JSON serialization
# ---------------------------------------------------------------------------

def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    tmp_path = Path(tmp)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        tmp_path.replace(path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _diagnostics_dir() -> Path:
    if _DIAGNOSTICS_DIR is not None:
        return Path(_DIAGNOSTICS_DIR)
    return profile_directory() / "diagnostics"


def _atomic_update_latest_symlink(latest: Path, target: Path) -> None:
    tmp = latest.with_name(f".{latest.name}.tmp")
    try:
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        tmp.symlink_to(target)
        os.replace(tmp, latest)
    except BaseException:
        try:
            if tmp.exists() or tmp.is_symlink():
                tmp.unlink()
        except OSError:
            pass
        raise


def _scrub_user_path(path: Path) -> str:
    """Render paths under the user's home directory without leaking the name."""
    try:
        home = Path.home().expanduser().resolve(strict=False)
        resolved = path.expanduser().resolve(strict=False)
        relative = resolved.relative_to(home)
        return str(Path("~") / relative)
    except (OSError, RuntimeError, ValueError):
        return str(path)


def _json_default(obj: Any) -> Any:
    """Handle numpy types and other non-serializable objects."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v):
            return None
        if np.isinf(v):
            return str(v)  # "+inf" / "-inf"
        return v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        # tolist() copies data; acceptable for diagnostic events which
        # contain small arrays.  For large-array hot paths, consider
        # orjson (native ndarray support, zero-copy) if profiling shows
        # this as a bottleneck.
        return obj.tolist()
    if isinstance(obj, (np.datetime64, np.timedelta64)):
        return str(obj)
    if isinstance(obj, (np.complexfloating,)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, (set, frozenset)):
        return sorted(str(x) for x in obj)
    if isinstance(obj, Path):
        return _scrub_user_path(obj)
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, datetime):
        return obj.isoformat(timespec="milliseconds")
    return str(obj)  # last resort — never raise


# ---------------------------------------------------------------------------
# Utility: Array fingerprinting
# ---------------------------------------------------------------------------

def _fingerprint_array_legacy(arr: np.ndarray | None) -> dict:
    """Create a compact fingerprint of an array for provenance tracking.

    Returns a dict with hash, shape, dtype, statistics, and NaN/Inf counts.
    Does NOT log raw values (privacy/size). Logs representative samples.
    Handles 0-d, 1-d, multi-d, boolean, integer, and float arrays.
    """
    if arr is None:
        return {"present": False}

    # 0-d scalar arrays: wrap in 1-d for uniform handling
    if arr.ndim == 0:
        arr = arr.reshape(1)

    # Flatten multi-dimensional arrays for statistics
    flat = arr.ravel()

    try:
        c_arr = np.ascontiguousarray(arr)
        hasher = hashlib.sha256()
        byte_view = memoryview(c_arr).cast("B")
        hash_chunk_bytes = 8 * 1024 * 1024
        for offset in range(0, len(byte_view), hash_chunk_bytes):
            hasher.update(byte_view[offset:offset + hash_chunk_bytes])
        h = hasher.hexdigest()[:16]
    except Exception:
        h = "hash_error"

    # Convert non-float dtypes for stats computation
    if np.issubdtype(arr.dtype, np.bool_):
        stats_arr = flat.astype(np.float64)
    elif np.issubdtype(arr.dtype, np.integer):
        stats_arr = flat.astype(np.float64)
    elif np.issubdtype(arr.dtype, np.floating):
        stats_arr = flat
    else:
        # Complex, string, object, etc. — hash only, no stats
        return {
            "present": True,
            "hash": h,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "n_elements": int(arr.size),
            "object_id": id(arr),
        }

    n = len(flat)
    sample_indices = np.linspace(0, n - 1, min(5, n), dtype=int) if n > 0 else []
    sample_values = [float(stats_arr[i]) for i in sample_indices] if n > 0 else []

    # Avoid allocating multi-gigabyte temporary masks/copies for raw memmaps.
    # Hashing above remains exact; only diagnostic percentiles use a
    # deterministic sample when the array is large.
    large_stats_threshold = 1_000_000
    stats_are_sampled = n > large_stats_threshold
    if not stats_are_sampled:
        finite_mask = np.isfinite(stats_arr)
        finite_vals = (
            stats_arr[finite_mask]
            if finite_mask.any()
            else np.array([])
        )
        n_nan = int(np.sum(np.isnan(stats_arr)))
        n_inf = int(np.sum(np.isinf(stats_arr)))
        n_negative = int(np.sum(finite_vals < 0))
        finite_count = int(finite_vals.size)
        finite_min = float(np.min(finite_vals)) if finite_count else None
        finite_max = float(np.max(finite_vals)) if finite_count else None
        finite_mean = float(np.mean(finite_vals)) if finite_count else None
        finite_std = float(np.std(finite_vals)) if finite_count else None
        percentile_values = finite_vals
    else:
        chunk_elements = 1_000_000
        n_nan = 0
        n_inf = 0
        n_negative = 0
        finite_count = 0
        finite_min = math.inf
        finite_max = -math.inf
        finite_sum = 0.0
        finite_sum_squares = 0.0
        for offset in range(0, n, chunk_elements):
            chunk = np.asarray(
                stats_arr[offset:offset + chunk_elements],
                dtype=np.float64,
            )
            n_nan += int(np.sum(np.isnan(chunk)))
            n_inf += int(np.sum(np.isinf(chunk)))
            finite_chunk = chunk[np.isfinite(chunk)]
            if not finite_chunk.size:
                continue
            finite_count += int(finite_chunk.size)
            n_negative += int(np.sum(finite_chunk < 0))
            finite_min = min(finite_min, float(np.min(finite_chunk)))
            finite_max = max(finite_max, float(np.max(finite_chunk)))
            finite_sum += float(np.sum(finite_chunk, dtype=np.float64))
            finite_sum_squares += float(
                np.sum(finite_chunk * finite_chunk, dtype=np.float64)
            )
        if finite_count:
            finite_mean = finite_sum / finite_count
            variance = max(
                0.0,
                finite_sum_squares / finite_count - finite_mean ** 2,
            )
            finite_std = math.sqrt(variance)
            percentile_indices = np.linspace(
                0,
                n - 1,
                min(10_001, n),
                dtype=np.int64,
            )
            percentile_sample = np.asarray(
                stats_arr[percentile_indices],
                dtype=np.float64,
            )
            percentile_values = percentile_sample[
                np.isfinite(percentile_sample)
            ]
        else:
            finite_min = None
            finite_max = None
            finite_mean = None
            finite_std = None
            percentile_values = np.array([])

    result: dict[str, Any] = {
        "present": True,
        "hash": h,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "object_id": id(arr),
        "statistics_sampled": stats_are_sampled,
    }
    if finite_count > 0:
        result.update({
            "n_negative": n_negative,
            "min": finite_min,
            "max": finite_max,
            "mean": finite_mean,
            "std": finite_std,
            "p5": float(np.percentile(percentile_values, 5)),
            "p50": float(np.percentile(percentile_values, 50)),
            "p95": float(np.percentile(percentile_values, 95)),
        })
    else:
        result.update({
            "n_negative": 0,
            "min": None, "max": None, "mean": None, "std": None,
            "p5": None, "p50": None, "p95": None,
        })
    result["sample_values"] = sample_values
    return result


def fingerprint_array(arr: np.ndarray | None) -> dict:
    """Hash an array exactly without materialising a full contiguous copy."""
    if arr is None:
        return {"present": False}
    arr = np.asarray(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)

    size = int(arr.size)
    itemsize = max(int(getattr(arr.dtype, "itemsize", 1) or 1), 1)
    hash_chunk_elements = max((8 * 1024 * 1024) // itemsize, 1)

    def _chunk(start: int, stop: int) -> np.ndarray:
        if arr.flags.c_contiguous:
            return arr.reshape(-1)[start:stop]
        return np.asarray(arr.flat[start:stop])

    try:
        hasher = hashlib.sha256()
        # Shape and dtype are part of value identity; equal byte streams with
        # different interpretations must not share a provenance hash.
        hasher.update(str(arr.dtype).encode("ascii", errors="replace"))
        hasher.update(repr(tuple(arr.shape)).encode("ascii"))
        if arr.dtype.hasobject:
            for offset in range(0, size, hash_chunk_elements):
                values = _chunk(
                    offset,
                    min(offset + hash_chunk_elements, size),
                )
                for value in values:
                    encoded = repr(value).encode(
                        "utf-8",
                        errors="backslashreplace",
                    )
                    hasher.update(len(encoded).to_bytes(8, "big"))
                    hasher.update(encoded)
        elif arr.flags.c_contiguous:
            byte_view = memoryview(arr).cast("B")
            for offset in range(0, len(byte_view), 8 * 1024 * 1024):
                hasher.update(byte_view[offset:offset + 8 * 1024 * 1024])
        else:
            for offset in range(0, size, hash_chunk_elements):
                values = np.ascontiguousarray(
                    _chunk(
                        offset,
                        min(offset + hash_chunk_elements, size),
                    )
                )
                hasher.update(memoryview(values).cast("B"))
        digest = hasher.hexdigest()[:16]
    except Exception:
        digest = "hash_error"

    result: dict[str, Any] = {
        "present": True,
        "hash": digest,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "n_elements": size,
        "object_id": id(arr),
    }
    numeric = any(
        np.issubdtype(arr.dtype, kind)
        for kind in (np.bool_, np.integer, np.floating)
    )
    if not numeric:
        return result

    sample_indices = (
        np.linspace(0, size - 1, min(5, size), dtype=np.int64)
        if size
        else np.array([], dtype=np.int64)
    )
    result["sample_values"] = [
        float(arr.flat[int(index)]) for index in sample_indices
    ]
    sampled = size > 1_000_000
    result["statistics_sampled"] = sampled

    n_nan = n_inf = n_negative = finite_count = 0
    finite_min = math.inf
    finite_max = -math.inf
    finite_sum = 0.0
    finite_sum_squares = 0.0
    stats_chunk_elements = 1_000_000 if sampled else max(size, 1)
    for offset in range(0, size, stats_chunk_elements):
        values = np.asarray(
            _chunk(offset, min(offset + stats_chunk_elements, size)),
            dtype=np.float64,
        )
        n_nan += int(np.sum(np.isnan(values)))
        n_inf += int(np.sum(np.isinf(values)))
        finite = values[np.isfinite(values)]
        if not finite.size:
            continue
        finite_count += int(finite.size)
        n_negative += int(np.sum(finite < 0))
        finite_min = min(finite_min, float(np.min(finite)))
        finite_max = max(finite_max, float(np.max(finite)))
        finite_sum += float(np.sum(finite, dtype=np.float64))
        finite_sum_squares += float(np.dot(finite, finite))

    result.update({"n_nan": n_nan, "n_inf": n_inf})
    if finite_count:
        finite_mean = finite_sum / finite_count
        finite_std = math.sqrt(max(
            0.0,
            finite_sum_squares / finite_count - finite_mean ** 2,
        ))
        percentile_indices = np.linspace(
            0,
            size - 1,
            min(10_001, size),
            dtype=np.int64,
        )
        percentile_sample = np.asarray(
            [arr.flat[int(index)] for index in percentile_indices],
            dtype=np.float64,
        )
        percentile_values = percentile_sample[np.isfinite(percentile_sample)]
        if not percentile_values.size:
            percentile_values = np.asarray(
                [finite_min, finite_max],
                dtype=np.float64,
            )
        result.update({
            "n_negative": n_negative,
            "min": finite_min,
            "max": finite_max,
            "mean": finite_mean,
            "std": finite_std,
            "p5": float(np.percentile(percentile_values, 5)),
            "p50": float(np.percentile(percentile_values, 50)),
            "p95": float(np.percentile(percentile_values, 95)),
        })
    else:
        result.update({
            "n_negative": 0,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "p5": None,
            "p50": None,
            "p95": None,
        })
    return result


def rich_array_sample(arr: np.ndarray, n: int = 50) -> dict:
    """Create a rich sample of array values for 1M-context analysis."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"empty": True, "n": len(arr),
                "n_nan": int(np.sum(np.isnan(arr))),
                "n_inf": int(np.sum(np.isinf(arr)))}

    indices = np.linspace(0, len(arr) - 1, min(n, len(arr)), dtype=int)
    samples = [(int(i), float(arr[i])) for i in indices]

    pcts = [0, 1, 2.5, 5, 10, 25, 50, 75, 90, 95, 97.5, 99, 100]
    # Use finite values for percentiles to avoid Inf contamination
    percentiles = {f"p{p}": float(np.percentile(finite, p)) for p in pcts}

    counts, bin_edges = np.histogram(finite, bins=10)
    histogram = [{"bin": f"{bin_edges[i]:.2f}-{bin_edges[i + 1]:.2f}",
                  "count": int(counts[i])} for i in range(len(counts))]

    result: dict[str, Any] = {
        "n": len(arr),
        "samples": samples,
        "percentiles": percentiles,
        "histogram": histogram,
        "n_nan": int(np.sum(np.isnan(arr))),
        "n_inf": int(np.sum(np.isinf(arr))),
        "n_negative": int(np.sum(finite < 0)),
        "n_zero": int(np.sum(finite == 0)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
    }
    try:
        from scipy.stats import skew, kurtosis
        if finite.size > 2:
            result["skewness"] = float(skew(finite))
            result["kurtosis"] = float(kurtosis(finite))
    except ImportError:
        pass
    return result


# ---------------------------------------------------------------------------
# ProvenanceTracker
# ---------------------------------------------------------------------------

class ProvenanceTracker:
    """Track data hashes across pipeline stages for chain-of-custody."""

    def __init__(self, recorder: DiagnosticRecorder):
        self._rec = recorder
        self._outputs: dict[str, dict[str, str]] = {}
        self._last_stage_by_signal: dict[str, str] = {}

    @staticmethod
    def _signal_key(signal_id: str, scope: str | None = None) -> str:
        """Build the internal recording-scoped signal identity."""
        normalized_scope = str(scope or "").strip()
        return (
            f"{normalized_scope}::{signal_id}"
            if normalized_scope
            else str(signal_id)
        )

    @staticmethod
    def _hash_fingerprints(fp: dict) -> str:
        """Compute a deterministic composite hash from fingerprints.

        Excludes non-deterministic fields (object_id) and rounds
        floats to avoid precision drift.
        """
        hashable = {}
        for name, fprint in fp.items():
            if isinstance(fprint, dict):
                # Exclude object_id (non-deterministic) from hash
                hashable[name] = fprint.get("hash", "")
            else:
                hashable[name] = str(fprint)
        return hashlib.sha256(
            json.dumps(hashable, sort_keys=True).encode()
        ).hexdigest()[:16]

    def record_output(self, stage: str, signal_id: str,
                      arrays: dict[str, np.ndarray | None], *,
                      scope: str | None = None) -> str:
        """Record output hash for a stage. Called after stage completes."""
        fp = {name: fingerprint_array(arr) for name, arr in arrays.items()}
        composite_hash = self._hash_fingerprints(fp)
        signal_key = self._signal_key(signal_id, scope)
        self._outputs.setdefault(stage, {})[signal_key] = composite_hash
        self._last_stage_by_signal[signal_key] = stage
        self._rec.event("provenance.stage_output", {
            "stage": stage, "signal_id": signal_id,
            "scope": scope,
            "provenance_key": signal_key,
            "output_hash": composite_hash,
            "fingerprints": fp,
        }, level="debug")
        return composite_hash

    def verify_input(self, stage: str, from_stage: str,
                     signal_id: str,
                     arrays: dict[str, np.ndarray | None], *,
                     scope: str | None = None,
                     raise_on_mismatch: bool = False) -> str:
        """Verify input matches previous stage's output."""
        fp = {name: fingerprint_array(arr) for name, arr in arrays.items()}
        composite_hash = self._hash_fingerprints(fp)
        signal_key = self._signal_key(signal_id, scope)
        expected = self._outputs.get(from_stage, {}).get(signal_key)
        self._rec.event("provenance.stage_input", {
            "stage": stage, "from_stage": from_stage,
            "signal_id": signal_id,
            "scope": scope,
            "provenance_key": signal_key,
            "input_hash": composite_hash,
            "expected_hash": expected,
            "match": composite_hash == expected if expected else None,
            "fingerprints": fp,
        }, level="debug")
        if expected and composite_hash != expected:
            self._rec.event("provenance.mismatch", {
                "from_stage": from_stage, "to_stage": stage,
                "signal_id": signal_id,
                "scope": scope,
                "provenance_key": signal_key,
                "expected_hash": expected,
                "actual_hash": composite_hash,
            }, level="error")
            if raise_on_mismatch:
                raise RuntimeError(
                    "Provenance hand-off mismatch for "
                    f"{signal_key!r}: stage {from_stage!r} recorded "
                    f"{expected}, but stage {stage!r} received "
                    f"{composite_hash}. Processing was blocked to prevent "
                    "corrupted values from reaching export."
                )
        return composite_hash

    def latest_output_stage(
        self,
        signal_id: str,
        allowed_stages: tuple[str, ...] | list[str] | None = None,
        *,
        scope: str | None = None,
    ) -> str | None:
        """Return the most recent recorded output stage for *signal_id*.

        ``_outputs`` keeps historical stage hashes for summary reporting, so
        callers that need to verify a stage handoff must use this recency
        index instead of guessing from whether an older stage hash exists.
        """
        stage = self._last_stage_by_signal.get(
            self._signal_key(signal_id, scope),
        )
        if stage is None:
            return None
        if allowed_stages is not None and stage not in allowed_stages:
            return None
        return stage

    def get_chain(
        self,
        signal_id: str,
        *,
        scope: str | None = None,
    ) -> dict:
        """Get the full provenance chain for a signal (for summary)."""
        signal_key = self._signal_key(signal_id, scope)
        chain: dict[str, str] = {}
        for stage, signals in self._outputs.items():
            if signal_key in signals:
                chain[stage] = signals[signal_key]
        return chain

    def get_output_hash(
        self,
        stage: str,
        signal_id: str,
        *,
        scope: str | None = None,
    ) -> str | None:
        """Return a previously recorded output hash without exposing storage."""
        return self._outputs.get(stage, {}).get(
            self._signal_key(signal_id, scope),
        )

    def get_all_chains(self) -> dict[str, dict[str, str]]:
        """Get provenance chains for all tracked signals."""
        all_signals: set[str] = set()
        for signals in self._outputs.values():
            all_signals.update(signals.keys())
        return {sig: self.get_chain(sig) for sig in sorted(all_signals)}

    def reset(self) -> None:
        """Reset provenance state (e.g., on new study)."""
        self._outputs.clear()
        self._last_stage_by_signal.clear()


# ---------------------------------------------------------------------------
# AnomalyChecker
# ---------------------------------------------------------------------------

class AnomalyChecker:
    """Run inline anomaly checks and emit diagnostic events."""

    def __init__(self, recorder: DiagnosticRecorder):
        self._rec = recorder

    def check_detection(
        self,
        signal_id: str,
        n_points: int,
        n_outliers: int,
    ) -> None:
        """Flag extreme removal burden without inferring latent artifacts.

        Zero detected candidates is not itself anomalous: a variable signal
        may be artifact-free, and relative SD/CV is not meaningful for every
        measurement scale. Detection performance requires labelled reference
        data rather than a dispersion heuristic.
        """
        pct = n_outliers / n_points * 100 if n_points > 0 else 0
        if pct > 50:
            self._rec.event("detection.anomaly", {
                "signal_id": signal_id, "issue": ">50%_removed",
                "outlier_pct": round(pct, 2),
            }, level="warn")

    def check_array_integrity(self, stage: str, signal_id: str,
                              arr: np.ndarray, name: str) -> None:
        n_inf = int(np.sum(np.isinf(arr)))
        if n_inf > 0:
            self._rec.event("data.anomaly", {
                "stage": stage, "signal_id": signal_id,
                "array": name, "issue": "inf_present",
                "n_inf": n_inf,
            }, level="error")

    def check_provenance(self, from_stage: str, to_stage: str,
                         signal_id: str, expected_hash: str,
                         actual_hash: str) -> None:
        if expected_hash != actual_hash:
            self._rec.event("provenance.anomaly", {
                "from_stage": from_stage, "to_stage": to_stage,
                "signal_id": signal_id,
                "expected_hash": expected_hash,
                "actual_hash": actual_hash,
                "issue": "data_changed_between_stages",
            }, level="error")

    def check_mask_algebra(self, signal_id: str, n_total: int,
                           n_valid: int, n_excluded: int,
                           n_missing: int) -> None:
        if n_valid + n_excluded + n_missing != n_total:
            self._rec.event("data.anomaly", {
                "signal_id": signal_id,
                "issue": "mask_algebra_violation",
                "n_total": n_total, "n_valid": n_valid,
                "n_excluded": n_excluded, "n_missing": n_missing,
                "sum": n_valid + n_excluded + n_missing,
            }, level="error")

    def check_dual_reality(self, signal_id: str, segment: str,
                           display_hash: str, compute_hash: str,
                           display_n: int, compute_n: int) -> None:
        if display_hash != compute_hash:
            self._rec.event("dual_reality.anomaly", {
                "signal_id": signal_id, "segment": segment,
                "display_hash": display_hash, "compute_hash": compute_hash,
                "display_n": display_n, "compute_n": compute_n,
                "issue": "visualization_differs_from_computation",
            }, level="error")

    def check_segment_validity(self, segment_name: str, signal_id: str,
                               n_valid: int, metric_name: str,
                               value: float) -> None:
        if n_valid < 30:
            self._rec.event("segments.anomaly", {
                "segment": segment_name, "signal_id": signal_id,
                "issue": "<30_valid_beats", "n_valid": n_valid,
            }, level="warn")
        if np.isinf(value):
            self._rec.event("segments.anomaly", {
                "segment": segment_name, "signal_id": signal_id,
                "metric": metric_name, "issue": "inf_in_metric",
                "value": float(value),
            }, level="error")

    def check_qc_masking(self, signal_id: str,
                         total_masked_pct: float) -> None:
        if total_masked_pct > 30:
            self._rec.event("qc.anomaly", {
                "signal_id": signal_id,
                "issue": ">30%_masked",
                "masked_pct": round(total_masked_pct, 2),
            }, level="warn")

    def check_interpolation_range(self, signal_id: str,
                                  original_min: float, original_max: float,
                                  interp_min: float,
                                  interp_max: float) -> None:
        if np.isfinite(interp_min) and interp_min < original_min:
            self._rec.event("interpolation.anomaly", {
                "signal_id": signal_id,
                "issue": "value_below_original_range",
                "original_min": original_min,
                "interpolated_min": interp_min,
            }, level="warn")
        if np.isfinite(interp_max) and interp_max > original_max:
            self._rec.event("interpolation.anomaly", {
                "signal_id": signal_id,
                "issue": "value_above_original_range",
                "original_max": original_max,
                "interpolated_max": interp_max,
            }, level="warn")

    def check_spectral(self, signal_id: str, segment: str,
                       lf_power: float, hf_power: float,
                       vlf_power: float, total_power: float) -> None:
        band_sum = lf_power + hf_power + vlf_power
        if (np.isfinite(band_sum) and np.isfinite(total_power)
                and total_power > 0
                and band_sum > total_power * 1.01):
            self._rec.event("segments.anomaly", {
                "signal_id": signal_id, "segment": segment,
                "issue": "parseval_violation",
                "band_sum": band_sum, "total_power": total_power,
                "ratio": band_sum / total_power,
            }, level="error")

    def check_performance(self, operation: str, wall_ms: float,
                          threshold_ms: float = 10_000) -> None:
        if wall_ms > threshold_ms:
            self._rec.event("perf.anomaly", {
                "issue": "slow_operation",
                "operation": operation,
                "wall_ms": round(wall_ms, 1),
                "threshold_ms": threshold_ms,
            }, level="warn")

    def check_memory(self, rss_mb: float,
                     threshold_mb: float = 2048) -> None:
        if rss_mb > threshold_mb:
            self._rec.event("perf.anomaly", {
                "issue": "high_memory",
                "rss_mb": round(rss_mb, 1),
                "threshold_mb": threshold_mb,
            }, level="warn")


# ---------------------------------------------------------------------------
# InvariantChecker
# ---------------------------------------------------------------------------

class InvariantChecker:
    """Hard invariants - violations are always bugs, never edge cases."""

    def __init__(self, recorder: DiagnosticRecorder):
        self._rec = recorder

    def check_conservation(self, signal_id: str, stage: str,
                           n_total: int, n_valid: int,
                           n_excluded: int, n_missing: int) -> None:
        """Points must be conserved: valid + excluded + missing == total."""
        if n_valid + n_excluded + n_missing != n_total:
            self._rec.event("invariant.violation", {
                "invariant": "point_conservation",
                "signal_id": signal_id, "stage": stage,
                "n_total": n_total,
                "sum": n_valid + n_excluded + n_missing,
                "n_valid": n_valid, "n_excluded": n_excluded,
                "n_missing": n_missing,
                "fix_hint": "Check mask algebra in segments.py - a mask "
                            "is being applied but not counted",
            }, level="error")

    def check_no_inf(self, stage: str, signal_id: str,
                     arr: np.ndarray, name: str) -> None:
        """Inf must never appear in any array at any stage."""
        n_inf = int(np.sum(np.isinf(arr)))
        if n_inf > 0:
            positions = np.where(np.isinf(arr))[0][:10]
            self._rec.event("invariant.violation", {
                "invariant": "no_inf_values",
                "stage": stage, "signal_id": signal_id,
                "array": name, "n_inf": n_inf,
                "positions": positions.tolist(),
                "values_at_positions": [float(arr[i]) for i in positions],
                "fix_hint": f"Replace ~np.isnan() with np.isfinite() at "
                            f"the {stage} stage. Inf comes from division "
                            "by zero or log(0)",
            }, level="error")

    def check_monotonic_time(self, signal_id: str,
                             time_array: np.ndarray) -> None:
        """Time axis must be monotonically increasing."""
        diffs = np.diff(time_array)
        violations = np.where(diffs <= 0)[0]
        if len(violations) > 0:
            self._rec.event("invariant.violation", {
                "invariant": "monotonic_time",
                "signal_id": signal_id,
                "n_violations": len(violations),
                "first_violation_index": int(violations[0]),
                "first_violation_values": [
                    float(time_array[violations[0]]),
                    float(time_array[violations[0] + 1]),
                ],
                "fix_hint": "Duplicate or backward timestamps - check "
                            "parser or multi-file merge logic",
            }, level="error")

    def check_cleaned_within_original_range(
            self, signal_id: str,
            y_original: np.ndarray,
            y_cleaned: np.ndarray) -> None:
        """Cleaned signal should stay within original range."""
        orig_finite = y_original[np.isfinite(y_original)]
        clean_finite = y_cleaned[np.isfinite(y_cleaned)]
        if orig_finite.size == 0 or clean_finite.size == 0:
            return
        margin = (orig_finite.max() - orig_finite.min()) * 0.05
        if clean_finite.min() < orig_finite.min() - margin:
            self._rec.event("invariant.violation", {
                "invariant": "interpolation_range",
                "signal_id": signal_id,
                "direction": "below",
                "original_min": float(orig_finite.min()),
                "cleaned_min": float(clean_finite.min()),
                "fix_hint": "Interpolation created values below the "
                            "original signal range",
            }, level="warn")
        if clean_finite.max() > orig_finite.max() + margin:
            self._rec.event("invariant.violation", {
                "invariant": "interpolation_range",
                "signal_id": signal_id,
                "direction": "above",
                "original_max": float(orig_finite.max()),
                "cleaned_max": float(clean_finite.max()),
                "fix_hint": "Interpolation created values above the "
                            "original signal range",
            }, level="warn")

    def check_output_length(self, function_name: str,
                            n_input: int, n_output: int) -> None:
        """Non-resampling ops must preserve array length."""
        if n_input != n_output:
            self._rec.event("invariant.violation", {
                "invariant": "length_preservation",
                "function": function_name,
                "n_input": n_input, "n_output": n_output,
                "fix_hint": f"{function_name} changed array length - "
                            "this should only happen in explicit "
                            "resampling, not filtering or masking",
            }, level="error")

    def check_mask_shape(self, signal_id: str, signal_len: int,
                         mask_len: int, mask_name: str) -> None:
        """Mask length must equal signal length."""
        if signal_len != mask_len:
            self._rec.event("invariant.violation", {
                "invariant": "mask_signal_shape",
                "signal_id": signal_id,
                "signal_len": signal_len, "mask_len": mask_len,
                "mask_name": mask_name,
                "fix_hint": f"Mask '{mask_name}' has length {mask_len} "
                            f"but signal has {signal_len} points",
            }, level="error")

    def check_bootstrap_ci(self, signal_id: str, segment: str,
                           metric: str, ci_lower: float,
                           point_estimate: float,
                           ci_upper: float) -> None:
        """Bootstrap CI must bracket the point estimate."""
        if (np.isfinite(ci_lower) and np.isfinite(point_estimate)
                and np.isfinite(ci_upper)):
            if not (ci_lower <= point_estimate <= ci_upper):
                self._rec.event("invariant.violation", {
                    "invariant": "bootstrap_ci_order",
                    "signal_id": signal_id, "segment": segment,
                    "metric": metric,
                    "ci_lower": ci_lower,
                    "point_estimate": point_estimate,
                    "ci_upper": ci_upper,
                    "fix_hint": "Bootstrap CI does not bracket the point "
                                "estimate - check bootstrap logic",
                }, level="error")

    def check_deep_copy(self, label: str, source_id: int,
                        copy_id: int) -> None:
        """Worker input must be deep-copied (different object id)."""
        if source_id == copy_id:
            self._rec.event("invariant.violation", {
                "invariant": "deep_copy",
                "label": label,
                "object_id": source_id,
                "fix_hint": "Worker received a reference to main-thread "
                            "data instead of a deep copy - "
                            "shared mutable state bug",
            }, level="error")


# ---------------------------------------------------------------------------
# CrossReferenceChecker
# ---------------------------------------------------------------------------

class CrossReferenceChecker:
    """Verify values computed in different places agree."""

    def __init__(self, recorder: DiagnosticRecorder):
        self._rec = recorder
        self._values: dict[str, tuple[float, str]] = {}

    def register(self, key: str, value: float, source: str) -> None:
        """Register a value. If same key was already registered from
        a different source, compare them."""
        if key in self._values:
            prev_value, prev_source = self._values[key]
            if not np.isclose(prev_value, value, rtol=1e-10, equal_nan=True):
                self._rec.event("crossref.mismatch", {
                    "key": key,
                    "source_a": prev_source, "value_a": prev_value,
                    "source_b": source, "value_b": value,
                    "diff": abs(value - prev_value),
                    "fix_hint": f"The same value '{key}' is computed "
                                f"differently in {prev_source} vs {source}",
                }, level="error")
        self._values[key] = (value, source)

    def reset(self) -> None:
        """Reset cross-reference state (e.g., on new study)."""
        self._values.clear()


# ---------------------------------------------------------------------------
# SummaryCollector
# ---------------------------------------------------------------------------

class SummaryCollector:
    """Collects running statistics from events for session summary."""

    def __init__(self) -> None:
        self.event_counts: dict[str, int] = {
            "debug": 0, "info": 0, "warn": 0, "error": 0, "fatal": 0,
        }
        self.anomalies: list[dict] = []
        self.decisions: list[dict] = []
        self.worker_runs: dict[str, list[dict]] = {}
        self.detection_results: dict[str, dict] = {}
        self.qc_results: dict[str, Any] = {}
        self.segment_results: dict[str, dict] = {}
        self.export_results: list[dict] = []
        self.ai_chat_stats: dict[str, Any] = {
            "messages_sent": 0, "total_input_tokens": 0,
            "total_output_tokens": 0, "tools_called": [],
            "empty_responses": 0, "errors": 0,
        }
        self.ai_autonomy_runs: list[dict] = []
        self.ui_actions: dict[str, int] = {
            "undo_count": 0, "redo_count": 0,
            "detection_reruns": 0, "manual_edits": 0,
            "pipeline_reversals": 0, "retries": 0,
        }
        self.stage_transitions: list[dict] = []
        self.peak_memory_mb: float = 0.0
        self.invariant_violations: list[dict] = []
        self.crossref_mismatches: list[dict] = []
        self.coverage_fired: set[str] = set()

    def on_event(self, entry: dict) -> None:
        """Called for every event. Updates running aggregates."""
        level = entry.get("level", "info")
        self.event_counts[level] = self.event_counts.get(level, 0) + 1
        cat = entry.get("category", "")
        action = entry.get("action", "")
        self.coverage_fired.add(f"{cat}.{action}")
        data = entry.get("data", {})

        # Integrity mismatches are anomalies even when their action name is
        # ``mismatch`` (for example ``provenance.mismatch``).  Treating only
        # action=="anomaly" made a broken provenance chain report intact.
        _MAX_COLLECTED = 1000
        is_integrity_mismatch = (
            action == "mismatch"
            and cat in {"provenance", "dual_reality", "crossref"}
        )
        if (
            (action == "anomaly" or is_integrity_mismatch)
            and len(self.anomalies) < _MAX_COLLECTED
        ):
            self.anomalies.append({
                "category": cat,
                "level": level,
                **data,
                "issue": (
                    "data_changed_between_stages"
                    if cat == "provenance" and action == "mismatch"
                    else data.get("issue", action)
                ),
            })
        if (cat == "decision" or cat.startswith("decision.")
                ) and len(self.decisions) < _MAX_COLLECTED:
            self.decisions.append(data)
        if cat == "worker":
            wc = data.get("worker_class", "unknown")
            self.worker_runs.setdefault(wc, []).append(data)
        if cat == "detection" and action == "pass_complete":
            sid = data.get("signal_id", "unknown")
            if sid in self.detection_results:
                # Same signal detected again — counts as a rerun
                self.ui_actions["detection_reruns"] = (
                    self.ui_actions.get("detection_reruns", 0) + 1)
            self.detection_results[sid] = data
        if cat == "qc" and action == "pipeline_complete":
            self.qc_results = data
        if cat == "segments" and action == "complete":
            self.segment_results = data
        if cat == "export" and action == "complete":
            self.export_results.append(data)
        if cat == "perf" and action == "memory":
            self.peak_memory_mb = max(
                self.peak_memory_mb, data.get("rss_mb", 0)
            )
        if cat == "invariant":
            self.invariant_violations.append(data)
        if cat == "crossref" and action == "mismatch":
            self.crossref_mismatches.append(data)
        if cat == "app" and action == "stage_changed":
            self.stage_transitions.append(data)
            # Track pipeline reversals
            from_s = data.get("from_stage", "")
            to_s = data.get("to_stage", "")
            _stage_order = ["UPLOAD", "PREPROCESS", "QC", "REVIEW", "EXPORT"]
            try:
                if (_stage_order.index(to_s) < _stage_order.index(from_s)):
                    self.ui_actions["pipeline_reversals"] = (
                        self.ui_actions.get("pipeline_reversals", 0) + 1)
            except ValueError:
                pass
        if cat == "ui":
            if action == "undo":
                self.ui_actions["undo_count"] += 1
            elif action == "redo":
                self.ui_actions["redo_count"] += 1
            elif action == "retry":
                self.ui_actions["retries"] += 1
            elif action == "manual_edit":
                self.ui_actions["manual_edits"] += 1
        # AI chat stats
        if cat == "ai.chat" and action == "message_sent":
            self.ai_chat_stats["messages_sent"] += 1
        if cat == "ai.chat" and action == "response_received":
            self.ai_chat_stats["total_input_tokens"] += data.get(
                "input_tokens", 0)
            self.ai_chat_stats["total_output_tokens"] += data.get(
                "output_tokens", 0)
            # Track tools called
            tools = data.get("tools_called")
            if tools:
                self.ai_chat_stats["tools_called"].extend(tools)
        if cat == "ai.chat" and action == "empty_response":
            self.ai_chat_stats["empty_responses"] += 1
        if cat == "ai.chat" and action == "error":
            self.ai_chat_stats["errors"] += 1
        # AI autonomy stats
        if cat == "ai.autonomy" and action == "completed":
            self.ai_autonomy_runs.append(data)

    def build_summary(self, session_duration_sec: float,
                      provenance_tracker: ProvenanceTracker | None,
                      dropped_count: int = 0,
                      ) -> dict:
        """Build the final session summary dict."""
        chains = provenance_tracker.get_all_chains() if provenance_tracker else {}
        # Check chain integrity by looking for mismatch events
        broken_signals = {
            e.get("provenance_key") or e.get("signal_id")
            for e in self.anomalies
            if e.get("issue") == "data_changed_between_stages"
        } | {
            m.get("signal_id", "") for m in self.crossref_mismatches
        }
        provenance_chain: dict[str, Any] = {}
        for sig, chain in chains.items():
            provenance_chain[sig] = {
                **{f"{s}_output": h for s, h in chain.items()},
                "chain_intact": sig not in broken_signals,
            }

        stages_visited = [t.get("to_stage", "") for t in self.stage_transitions]
        reversals = []
        for t in self.stage_transitions:
            from_s = t.get("from_stage", "")
            to_s = t.get("to_stage", "")
            if from_s and to_s:
                stage_order = ["UPLOAD", "PREPROCESS", "QC", "REVIEW", "EXPORT"]
                try:
                    if stage_order.index(to_s) < stage_order.index(from_s):
                        reversals.append(f"{from_s}->{to_s}")
                except ValueError:
                    pass

        worker_summary: dict[str, dict] = {}
        for wc, runs in self.worker_runs.items():
            times = [r.get("wall_ms", 0) for r in runs
                     if r.get("wall_ms") is not None]
            errors = sum(1 for r in runs if r.get("exception_type"))
            worker_summary[wc] = {
                "runs": len(runs),
                "avg_ms": round(sum(times) / len(times), 1) if times else 0,
                "errors": errors,
            }

        return {
            "session_duration_sec": round(session_duration_sec, 1),
            "peak_memory_mb": round(self.peak_memory_mb, 1),
            "dropped_events": dropped_count,
            "event_counts": dict(self.event_counts),
            "anomalies": {
                "count": len(self.anomalies),
                "by_level": {
                    "warn": sum(1 for a in self.anomalies
                                if "warn" in str(a.get("level", ""))),
                    "error": sum(1 for a in self.anomalies
                                 if "error" in str(a.get("level", ""))),
                },
                "details": self.anomalies[:50],
            },
            "invariant_violations": self.invariant_violations[:50],
            "crossref_mismatches": self.crossref_mismatches[:50],
            "provenance_chain": provenance_chain,
            "pipeline_stages_visited": stages_visited,
            "pipeline_regressions": reversals,
            "detection_summary": {
                sid: {
                    "method": d.get("method"),
                    "outlier_pct": d.get("outlier_pct"),
                    "profile_source": d.get("profile_source"),
                }
                for sid, d in self.detection_results.items()
            },
            "qc_summary": self.qc_results,
            "segment_summary": self.segment_results,
            "export_summary": self.export_results,
            "decisions_log": self.decisions[:50],
            "worker_summary": worker_summary,
            "user_behavior": dict(self.ui_actions),
            "ai_summary": {
                "chat": dict(self.ai_chat_stats),
                "autonomy": {
                    "runs": len(self.ai_autonomy_runs),
                    "run_details": self.ai_autonomy_runs[:10],
                },
            },
        }


# ---------------------------------------------------------------------------
# Analysis manual (embedded in JSONL preamble)
# ---------------------------------------------------------------------------

_ANALYSIS_MANUAL = """\
# Physiogazing Diagnostic Log Analysis Manual

You are analyzing a diagnostic log from Physiogazing, a scientific HRV/hemodynamic
analysis desktop application. The log is in JSONL format (one JSON object per
line). You have a 1M token context window - the entire log fits easily.

## About the App

Physiogazing processes beat-to-beat physiological signals (SBP, DBP, MAP, HR, IBI,
CO, SVR, PPG, ECG) through a pipeline: **ingest -> detection -> interpolation ->
QC -> segments -> export**. It has an AI assistant (chat + autonomous agent) for
automated analysis.

## Analysis Protocol (follow this order)

### Phase 1: Executive Summary
1. Read the LAST entry - `app.session_summary` - for the overview
2. Read `anomalies.count` - if 0, the session may be clean
3. Read `invariant_violations` - these are ALWAYS bugs, zero tolerance
4. Read `provenance_chain` - check `chain_intact` for each signal

### Phase 2: Hard Errors
5. Find all `"level": "error"` entries
6. Find all `invariant.violation` entries - definite bugs
7. Find all `provenance.mismatch` entries - data lost between stages
8. Find all `dual_reality.mismatch` entries - display != computation
9. Find all `crossref.mismatch` entries - value computed differently

### Phase 3: Silent Failures
10. Find all `decision.fallback_used` entries
11. Find all `decision.exception_handled` where `handler_action` is "swallowed"
12. Find all `decision.early_return` entries
13. Check `detection.config` for `profile_source: "fallback"`
14. Check `ai.chat.empty_response`
15. Check `ai.autonomy.escalation_suppressed`

### Phase 4: Scientific Accuracy
16. For each `segments.metric_computed`, verify intermediate_values
17. Check `segments.frequency_detail` - verify Parseval
18. Check `data.nan_inf_audit` - Inf should NEVER appear
19. Check `qc.mask_algebra` - verify conservation
20. Check exported values against segment computations

### Phase 5: Data Flow Integrity
21. Trace provenance chain for each signal
22. Verify array shapes (`data.shape_check`)
23. Check `worker.started` for `is_deep_copy: true`
24. Verify object_id differs between worker and main thread
25. Check state_snapshot at each stage transition

### Phase 6: AI Quality (if autonomy was used)
26. Read full autonomy conversation
27. Evaluate plan quality, critic accuracy, token economics
28. Check for hallucinated targets, rule violations

### Phase 7: Performance & UX
29. Check `perf.slow_operation` and `perf.memory`
30. Check `ui.retry`, undo counts, pipeline reversals

## Known Bug Patterns
1. nansum masking partial NaN data as valid
2. ~np.isnan() letting Inf through (use np.isfinite)
3. Shallow copy to worker (shared mutable state)
4. QC mask not propagated to downstream stages
5. Silent fallback to default detection settings
6. Boundary convention mismatch (display vs computation)
7. State not reset when opening new study
8. Empty segment returns 0 instead of NaN
9. Band boundary double-counting at 0.04 Hz
10. Formula injection in CSV export

## Invariants (violations are ALWAYS bugs)
- Point conservation: n_valid + n_excluded + n_missing == n_total
- Parseval: sum(band_powers) <= total_power * 1.01
- No Inf in any array at any stage
- Monotonic time within a signal run
- Interpolated values within original range +/- 5%
- Array length preserved by non-resampling operations
- Mask length == signal length
- Bootstrap CI: lower < point_estimate < upper
- Worker input object_id != main thread object_id (deep copy)
"""


# ---------------------------------------------------------------------------
# Expected categories for coverage tracking
# ---------------------------------------------------------------------------

EXPECTED_CATEGORIES = [
    "app.start", "app.shutdown",
    "ingest.session_built",
    "detection.pass_complete",
    "interpolation.complete",
    "qc.pipeline_complete",
    "segments.complete",
    "export.complete",
    "provenance.stage_output", "provenance.stage_input",
    "data.shape_check", "data.nan_inf_audit",
    "decision.branch_taken",
    "worker.started", "worker.completed",
]

HEADLESS_EXPECTED_CATEGORIES = [
    "app.start",
    "headless.session_started",
    "detection.pass_complete",
    "qc.pipeline_complete",
    "segments.complete",
    "provenance.stage_output",
    "provenance.stage_input",
    "data.nan_inf_audit",
]


# ---------------------------------------------------------------------------
# DiagnosticRecorder (singleton)
# ---------------------------------------------------------------------------

class DiagnosticRecorder:
    """Thread-safe singleton flight recorder."""

    _instance: DiagnosticRecorder | None = None
    _lock = threading.Lock()

    def __new__(cls) -> DiagnosticRecorder:
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True

        self._buffer: deque[dict] = deque(maxlen=50_000)
        self._buffer_lock = threading.Lock()
        self._session_start: float = time.time()
        self._session_start_dt: datetime = datetime.now()
        self._log_path: Path | None = None
        self._flush_thread: threading.Thread | None = None
        self._flush_stop = threading.Event()
        self._flush_interval: float = 2.0  # seconds
        self._dropped_count: int = 0
        self._suppressed_count: int = 0
        self._ring_buffer_eviction_count: int = 0
        self._ring_buffer_overflow_emitted: bool = False
        self._session_active: bool = False
        self._disk_error_logged: bool = False

        # Minimum level to record. Events below this level are dropped
        # before payload work. Read once at construction from
        # PHYSIOGAZING_DIAG_LEVEL (debug|info|warn|error|fatal). Default "debug"
        # preserves existing full-fidelity behavior; set to "info" in
        # production runs to skip debug-only payload construction in
        # hot paths (e.g. segment_stats.py).
        raw_env = os.environ.get("PHYSIOGAZING_DIAG_LEVEL")
        if raw_env is None:
            env_level = "debug"
        else:
            env_level = raw_env.strip().lower()
            if env_level not in _LEVEL_RANK:
                # No silent fallback: surface the misconfiguration.
                logger.warning(
                    "PHYSIOGAZING_DIAG_LEVEL=%r is invalid (expected one of %s); "
                    "falling back to 'debug'. Fix the env var to silence "
                    "this warning.",
                    raw_env, sorted(_LEVEL_RANK),
                )
                env_level = "debug"
        self._min_level: str = env_level
        self._min_level_rank: int = _LEVEL_RANK[env_level]
        self._debug_enabled: bool = self._min_level_rank <= _LEVEL_RANK["debug"]
        # Track unknown levels seen at event() so we warn once per level.
        self._unknown_level_seen: set[str] = set()
        # Track event-recorder failures so the first failure for each event
        # type is visible without flooding the application log.
        self._event_exception_warning_seen: set[tuple[str, str]] = set()

        self._provenance = ProvenanceTracker(self)
        self._anomalies = AnomalyChecker(self)
        self._invariants = InvariantChecker(self)
        self._crossrefs = CrossReferenceChecker(self)
        self._summary = SummaryCollector()

    # -- Properties --

    @property
    def provenance(self) -> ProvenanceTracker:
        return self._provenance

    @property
    def anomalies(self) -> AnomalyChecker:
        return self._anomalies

    @property
    def invariants(self) -> InvariantChecker:
        return self._invariants

    @property
    def crossrefs(self) -> CrossReferenceChecker:
        return self._crossrefs

    @property
    def current_log_path(self) -> Path | None:
        return self._log_path

    @property
    def session_active(self) -> bool:
        return self._session_active

    @property
    def min_level(self) -> str:
        return self._min_level

    @property
    def debug_enabled(self) -> bool:
        """Fast pre-check for hot paths that build expensive debug payloads.

        Use ``if diag.debug_enabled:`` before constructing the payload dict
        for a ``diag.event(..., level="debug")`` call to avoid the dict /
        f-string cost when debug is filtered out.
        """
        return self._debug_enabled

    @property
    def event_counts(self) -> dict[str, int]:
        """Backward-compatible view of summary event counts."""
        summary = getattr(self, "_summary", None)
        counts = getattr(summary, "event_counts", None)
        return dict(counts) if isinstance(counts, dict) else {}

    def is_enabled(self, level: str) -> bool:
        """Return True if events at *level* would be recorded."""
        return _LEVEL_RANK.get(level, 0) >= self._min_level_rank

    def set_min_level(self, level: str) -> None:
        """Override the minimum level (test hook + programmatic control)."""
        if level not in _LEVEL_RANK:
            raise ValueError(
                f"Unknown diagnostic level {level!r}; "
                f"expected one of {sorted(_LEVEL_RANK)}"
            )
        self._min_level = level
        self._min_level_rank = _LEVEL_RANK[level]
        self._debug_enabled = self._min_level_rank <= _LEVEL_RANK["debug"]

    # -- Session lifecycle --

    def start_session(self) -> None:
        """Called once at app startup. Creates log file + flush thread."""
        # Guard against double-start: close existing session first
        if self._session_active:
            self.close_session()
        self._session_start = time.time()
        self._session_start_dt = datetime.now()
        self._session_active = True
        self._dropped_count = 0
        self._suppressed_count = 0
        self._ring_buffer_eviction_count = 0
        self._ring_buffer_overflow_emitted = False
        self._unknown_level_seen = set()
        self._event_exception_warning_seen = set()
        self._disk_error_logged = False
        self._summary = SummaryCollector()
        self._provenance.reset()
        self._crossrefs.reset()

        # Create diagnostics directory
        diag_dir = _diagnostics_dir()
        try:
            diag_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Cannot create diagnostics dir %s: %s",
                           diag_dir, exc)
            return

        # Create session log file
        ts = self._session_start_dt.strftime("%Y-%m-%d_%H-%M-%S")
        self._log_path = diag_dir / f"{ts}.jsonl"

        # Update latest pointer.
        # On Unix, create a symlink so latest.jsonl IS the log file.
        # On Windows, symlinks require admin; write a redirect file
        # (latest.txt) containing the real path. Tools should read
        # latest.txt to discover the actual log path, then read that.
        try:
            if sys.platform == "win32":
                redirect = diag_dir / "latest.txt"
                _atomic_write_text(redirect, str(self._log_path))
            else:
                latest = diag_dir / "latest.jsonl"
                _atomic_update_latest_symlink(latest, self._log_path)
        except OSError as exc:
            logger.warning(
                "Cannot update latest diagnostic pointer in %s: %s",
                diag_dir,
                exc,
            )

        # Start flush thread
        self._flush_stop.clear()
        self._flush_thread = threading.Thread(
            target=self._flush_loop, daemon=True, name="DiagFlush")
        self._flush_thread.start()

        # Write preamble
        self._write_preamble()

        # Emit start event (forced through filter — needed by JSONL consumers).
        self.event("app.start", self._collect_environment(), force=True)

    def close_session(self) -> None:
        """Flush remaining events, write summary, stop flush thread."""
        if not self._session_active:
            return

        duration = time.time() - self._session_start

        # Stop flush thread first so it doesn't clear the buffer mid-write
        self._flush_stop.set()
        if self._flush_thread and self._flush_thread.is_alive():
            self._flush_thread.join(timeout=5.0)

        # Flush any buffered events before writing final entries
        self._flush_to_disk()

        # Write final events (coverage + summary) while session is still active
        self._write_coverage_report()
        summary = self._summary.build_summary(
            duration, self._provenance, self._dropped_count)
        # Surface filter-suppression count so users who set PHYSIOGAZING_DIAG_LEVEL
        # can see how many events were skipped.
        summary["suppressed_events"] = self._suppressed_count
        summary["min_level"] = self._min_level
        # Forced through filter — session_summary is the canonical end-of-run
        # marker and JSONL analysers expect it as the last entry.
        self.event("app.session_summary", summary, force=True)

        # Final flush to write the summary and coverage report
        self._flush_to_disk()

        self._session_active = False

        # Clean up old logs (>30 days)
        self._cleanup_old_logs()

    def reset_for_new_study(self) -> None:
        """Reset provenance and cross-ref state for a new study."""
        self._provenance.reset()
        self._crossrefs.reset()

    # -- Core event methods --

    def event(self, category_action: str, data: dict | None = None,
              level: str = "info", *, force: bool = False) -> None:
        """Record a point-in-time event.

        ``force=True`` bypasses the min_level filter. Reserved for
        session-lifecycle / meta events (preamble, app.start,
        app.session_summary, coverage report) that downstream JSONL
        consumers rely on regardless of verbosity setting.
        """
        try:
            self._event_impl(category_action, data, level, force)
        except Exception as exc:
            self._dropped_count += 1
            event_key = (category_action, type(exc).__name__)
            seen = getattr(self, "_event_exception_warning_seen", set())
            if event_key not in seen:
                seen.add(event_key)
                self._event_exception_warning_seen = seen
                logger.warning(
                    "Diagnostic event dropped for %r after %s: %s",
                    category_action,
                    type(exc).__name__,
                    exc,
                    exc_info=True,
                )
            elif self._dropped_count <= 5:
                logger.debug("Diagnostic event dropped: %s", category_action,
                             exc_info=True)

    def _build_event_entry(
        self,
        category_action: str,
        data: dict | None,
        level: str,
    ) -> dict[str, Any]:
        parts = category_action.rsplit(".", 1)
        category = parts[0] if len(parts) > 1 else ""
        action = parts[-1]

        now = time.time()
        return {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "elapsed_ms": round((now - self._session_start) * 1000),
            "thread": threading.current_thread().name,
            "category": category,
            "action": action,
            "level": level,
            "data": data or {},
        }

    def _append_entry_locked(self, entry: dict[str, Any]) -> None:
        maxlen = self._buffer.maxlen
        would_evict = maxlen is not None and len(self._buffer) >= maxlen
        if would_evict:
            self._ring_buffer_eviction_count = (
                getattr(self, "_ring_buffer_eviction_count", 0) + 1
            )
            self._dropped_count += 1
        self._buffer.append(entry)

    def _emit_ring_buffer_overflow_locked(self, current_entry: dict[str, Any]) -> None:
        if getattr(self, "_ring_buffer_overflow_emitted", False):
            return
        self._ring_buffer_overflow_emitted = True
        overflow_entry = self._build_event_entry(
            "diagnostic.ring_buffer_overflow",
            {
                "maxlen": self._buffer.maxlen,
                "evicted_event_count": getattr(
                    self, "_ring_buffer_eviction_count", 0,
                ),
                "current_event": (
                    f"{current_entry.get('category', '')}."
                    f"{current_entry.get('action', '')}"
                ),
                "message": (
                    "Diagnostic ring buffer reached capacity; older "
                    "events have been evicted before flush."
                ),
            },
            "warn",
        )
        self._append_entry_locked(overflow_entry)
        self._summary.on_event(overflow_entry)

    def _event_impl(self, category_action: str,
                    data: dict | None, level: str,
                    force: bool = False) -> None:
        # Filter below min_level. Done before any further work so dropped
        # events cost ~one dict lookup. Note: the call site has already
        # paid for `data` construction; pair this with diag.debug_enabled
        # guards in hot paths to avoid that cost.
        rank = _LEVEL_RANK.get(level)
        if rank is None:
            # Unknown level: never silently drop. Warn once per offender,
            # treat as "info" so the event is still recorded with its
            # original level string preserved on the entry.
            #
            # Membership-check + add is racy across threads; worst case is
            # a duplicate warning which is harmless.
            if level not in self._unknown_level_seen:
                self._unknown_level_seen.add(level)
                logger.warning(
                    "diag.event got unknown level=%r for %r; "
                    "recording as info. Fix the call site.",
                    level, category_action,
                )
            rank = _LEVEL_RANK["info"]
        if not force and rank < self._min_level_rank:
            self._suppressed_count += 1
            return

        entry = self._build_event_entry(category_action, data, level)

        with self._buffer_lock:
            would_evict = (
                self._buffer.maxlen is not None
                and len(self._buffer) >= self._buffer.maxlen
            )
            self._append_entry_locked(entry)
            if would_evict:
                self._emit_ring_buffer_overflow_locked(entry)
            self._summary.on_event(entry)

    @contextmanager
    def measure(self, category_action: str,
                data: dict | None = None) -> Generator[dict, None, None]:
        """Context manager that auto-records wall_ms."""
        payload = dict(data) if data else {}
        t0 = time.perf_counter()
        try:
            yield payload
        finally:
            wall_ms = (time.perf_counter() - t0) * 1000
            payload["wall_ms"] = round(wall_ms, 2)
            self.event(category_action, payload)

    def checkpoint(self, category_action: str, data: dict) -> None:
        """Record a data integrity checkpoint (always level=debug)."""
        try:
            self.event(category_action, data, level="debug")
        except Exception:
            self._dropped_count += 1

    def snapshot(self, category_action: str, data: dict,
                 arrays: dict[str, np.ndarray | None] | None = None) -> None:
        """Record a data snapshot with array fingerprints for provenance."""
        try:
            payload = dict(data)
            if arrays:
                for name, arr in arrays.items():
                    payload[name] = fingerprint_array(arr)
            self.event(category_action, payload, level="debug")
        except Exception:
            self._dropped_count += 1

    def branch(self, category_action: str, data: dict) -> None:
        """Record a decision branch (always level=info)."""
        try:
            self.event(category_action, data, level="info")
        except Exception:
            self._dropped_count += 1

    def reality(self, consumer_type: str, consumer_name: str,
                data: dict,
                data_array: np.ndarray | None = None) -> None:
        """Record a dual-reality tracking event (display vs compute)."""
        try:
            payload = dict(data)
            payload["consumer"] = consumer_name
            if data_array is not None:
                fp = fingerprint_array(data_array)
                payload["data_hash"] = fp.get("hash")
                payload["n_points"] = fp.get("shape", [0])[0] if fp.get(
                    "shape") else 0
            cat = "dual_reality"
            action = ("data_used_for_display" if consumer_type == "display"
                      else "data_used_for_computation")
            self.event(f"{cat}.{action}", payload)
        except Exception:
            self._dropped_count += 1

    def mark_golden(self, data_hash: str) -> None:
        """Save current session summary as a golden baseline."""
        if not self._log_path:
            return
        golden_dir = self._log_path.parent / "golden"
        try:
            golden_dir.mkdir(parents=True, exist_ok=True)
            summary = self._summary.build_summary(
                time.time() - self._session_start, self._provenance)
            golden_path = golden_dir / f"{data_hash}.json"
            golden_path.write_text(
                json.dumps(summary, indent=2, default=_json_default),
                encoding="utf-8")
            self.event("app.golden_marked", {
                "data_hash": data_hash,
                "golden_path": str(golden_path),
            })
        except Exception as exc:
            logger.warning("Failed to save golden baseline: %s", exc)

    def compare_to_golden(self, data_hash: str) -> None:
        """Compare current session to a golden baseline and emit diffs.

        If a golden baseline exists for the given data hash, emits a
        ``regression.session_diff`` event with metric changes.
        """
        if not self._log_path:
            return
        golden_path = self._log_path.parent / "golden" / f"{data_hash}.json"
        if not golden_path.exists():
            return
        try:
            golden = json.loads(golden_path.read_text(encoding="utf-8"))
            current = self._summary.build_summary(
                time.time() - self._session_start, self._provenance,
                self._dropped_count)

            metric_diffs = []
            # Compare detection summaries
            g_det = golden.get("detection_summary", {})
            c_det = current.get("detection_summary", {})
            for sig_id in sorted(set(g_det) | set(c_det)):
                g_pct = (g_det.get(sig_id, {}) or {}).get("outlier_pct")
                c_pct = (c_det.get(sig_id, {}) or {}).get("outlier_pct")
                if g_pct is not None and c_pct is not None:
                    change = c_pct - g_pct
                    if abs(change) > 5:
                        metric_diffs.append({
                            "signal_id": sig_id,
                            "metric": "outlier_pct",
                            "baseline_value": g_pct,
                            "current_value": c_pct,
                            "change_pct": round(change, 2),
                            "significant": abs(change) > 10,
                        })

            # Compare anomaly counts
            g_anom = golden.get("anomalies", {}).get("count", 0)
            c_anom = current.get("anomalies", {}).get("count", 0)
            new_anomalies = []
            if c_anom > g_anom:
                new_anomalies = current.get("anomalies", {}).get(
                    "details", [])[g_anom:]

            self.event("regression.session_diff", {
                "baseline_session": str(golden_path.stem),
                "data_hash": data_hash,
                "metric_diffs": metric_diffs,
                "baseline_anomaly_count": g_anom,
                "current_anomaly_count": c_anom,
                "new_anomalies": new_anomalies[:20],
                "detection_diffs": metric_diffs,
            })
        except Exception as exc:
            logger.warning("Golden comparison failed: %s", exc)

    def get_recent_events(self, n: int = 1000,
                          category_filter: str | None = None,
                          level_filter: str | None = None,
                          ) -> list[dict]:
        """Get recent events from the ring buffer."""
        with self._buffer_lock:
            events = list(self._buffer)
        if category_filter:
            events = [e for e in events
                      if e.get("category", "").startswith(category_filter)]
        if level_filter and level_filter != "all":
            events = [e for e in events if e.get("level") == level_filter]
        return events[-n:]

    def build_live_summary(self) -> dict:
        """Build a live summary from current session data."""
        with self._buffer_lock:
            return self._summary.build_summary(
                time.time() - self._session_start, self._provenance)

    # -- Internal methods --

    def _write_preamble(self) -> None:
        """Write the analysis manual and instructions as first entries.

        Forced through the level filter: these are documentation entries
        that JSONL readers rely on regardless of PHYSIOGAZING_DIAG_LEVEL.
        """
        self.event("meta.analysis_manual", {"manual": _ANALYSIS_MANUAL},
                   force=True)
        self.event("meta.analysis_instructions", {
            "app": "Physiogazing",
            "app_description": (
                "Scientific HRV analysis desktop app (PySide6). "
                "Processes beat-to-beat hemodynamic signals through: "
                "ingest -> detection -> interpolation -> QC -> "
                "segments -> export."),
            "analysis_protocol": [
                "1. Read the LAST entry (session_summary) first",
                "2. Check anomalies.count",
                "3. Check invariant.violation events",
                "4. Check provenance_chain",
                "5. Check decisions_log for fallbacks",
                "6. Check dual_reality events",
                "7. Check regression.session_diff if exists",
                "8. Scan level:error events",
                "9. Scan level:warn events",
                "10. Check worker_summary",
                "11. Check user_behavior",
                "12. Trace backward through provenance for root cause",
                "13. Report: bugs, likely bugs, perf issues, UX issues",
            ],
            "key_invariants": [
                "Inf must never appear in any array",
                "Point conservation: n_valid + n_excluded + n_missing == n_total",
                "Parseval: sum(band_powers) <= total_power",
                "No silent fallbacks",
                "Workers must deep-copy input data",
                "Display data must match computation data",
                "Empty segments must return NaN, never 0.0",
                "Boundary convention is half-open [start, stop) everywhere",
            ],
            "known_bug_patterns": [
                "nansum masking partial NaN data as valid",
                "~np.isnan() letting Inf leak through",
                "Shallow copy of SessionSignals to workers",
                "QC beat_masks not propagated downstream",
                "Silent fallback to default detection settings",
                "Boundary convention mismatch display vs computation",
                "State not reset when opening new study",
            ],
            "source_structure": {
                "nova_desktop": "GUI layer (PySide6), workers, dialogs, state",
                "nova_services": "Business logic - detection, interpolation, "
                                 "export, AI, study model",
                "nova_research": "Scientific algorithms - QC, parsers, "
                                 "signal registry, segment stats",
            },
        }, force=True)

    def _collect_environment(self) -> dict:
        """Collect environment information for app.start event."""
        env: dict[str, Any] = {
            "python_version": sys.version.split()[0],
            "platform": sys.platform,
            "os_version": platform.platform(),
        }
        try:
            import numpy
            env["numpy_version"] = numpy.__version__
        except ImportError:
            pass
        try:
            import scipy
            env["scipy_version"] = scipy.__version__
        except ImportError:
            pass
        try:
            from PySide6.QtCore import qVersion
            env["qt_version"] = qVersion()
        except ImportError:
            pass
        try:
            import pandas
            env["pandas_version"] = pandas.__version__
        except ImportError:
            pass
        try:
            import psutil
            mem = psutil.virtual_memory()
            env["available_memory_gb"] = round(mem.total / (1024 ** 3), 1)
            env["cpu_cores"] = psutil.cpu_count()
        except ImportError:
            pass
        # Do not inspect the caller’s working tree or parent repositories.
        return env

    def _write_coverage_report(self) -> None:
        """Write coverage report comparing fired vs expected categories.

        Forced through the level filter so the all-clear / all-missing
        marker is always present at session close, regardless of
        PHYSIOGAZING_DIAG_LEVEL.
        """
        fired = self._summary.coverage_fired
        if any(category.startswith("headless.") for category in fired):
            expected = HEADLESS_EXPECTED_CATEGORIES
            profile = "headless"
        else:
            expected = EXPECTED_CATEGORIES
            profile = "desktop"
        missing = [c for c in expected if c not in fired]
        if missing:
            self.event("meta.coverage_report", {
                "profile": profile,
                "expected_categories": expected,
                "actually_fired": sorted(fired & set(expected)),
                "missing": missing,
                "diagnosis": (
                    f"{len(missing)} expected event categories never fired. "
                    "Either the corresponding operations were not run this "
                    "session, or instrumentation was removed."
                ),
            }, level="warn", force=True)
        else:
            self.event("meta.coverage_report", {
                "profile": profile,
                "expected_categories": expected,
                "actually_fired": sorted(fired & set(expected)),
                "missing": [],
                "all_expected_present": True,
            }, force=True)

    def _flush_loop(self) -> None:
        """Background thread: periodically flush buffer to disk + perf snapshots."""
        perf_interval = 15  # emit perf snapshot every N flushes (~30s)
        flush_count = 0
        while not self._flush_stop.wait(self._flush_interval):
            self._flush_to_disk()
            flush_count += 1
            if flush_count % perf_interval == 0:
                self._emit_perf_snapshot()

    def _emit_perf_snapshot(self) -> None:
        """Emit a periodic performance/memory snapshot."""
        try:
            import psutil
            proc = psutil.Process()
            mem = proc.memory_info()
            self.event("perf.memory", {
                "rss_mb": round(mem.rss / (1024 ** 2), 1),
                "vms_mb": round(mem.vms / (1024 ** 2), 1),
            }, level="debug")
            self._anomalies.check_memory(mem.rss / (1024 ** 2))
        except ImportError:
            pass  # psutil not available
        except Exception as exc:
            # Log but never crash the flush thread
            try:
                self.event("diagnostic.flush_error", {"error": str(exc)}, level="error")
            except Exception:
                pass

    def _flush_to_disk(self) -> None:
        """Write buffered events to the JSONL file."""
        if not self._log_path:
            return
        with self._buffer_lock:
            events = list(self._buffer)
            self._buffer.clear()
        if not events:
            return
        try:
            with open(self._log_path, "a", encoding="utf-8") as f:
                for entry in events:
                    line = json.dumps(entry, default=_json_default,
                                      ensure_ascii=False)
                    f.write(line + "\n")
            self._disk_error_logged = False
        except OSError as exc:
            if not self._disk_error_logged:
                logger.warning("Diagnostic flush failed: %s", exc)
                self._disk_error_logged = True
            # Put events back (they'll be overwritten if buffer is full)
            with self._buffer_lock:
                for entry in reversed(events):
                    self._buffer.appendleft(entry)

    def _cleanup_old_logs(self, max_age_days: int = 30) -> None:
        """Delete diagnostic logs older than max_age_days."""
        if not self._log_path:
            return
        diag_dir = self._log_path.parent
        cutoff = time.time() - max_age_days * 86400
        try:
            for f in diag_dir.glob("*.jsonl"):
                if f.name == "latest.jsonl":
                    continue
                try:
                    if f.stat().st_mtime < cutoff:
                        f.unlink()
                except OSError:
                    pass
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

diag = DiagnosticRecorder()
atexit.register(diag.close_session)
