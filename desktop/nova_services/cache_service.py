"""
Session caching — atomic read/write of processed session payloads.

Caches are stored in a ``.physiogazing-study-cache/`` directory relative to the
study path. Each cached session includes a schema version and file hash
for invalidation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import uuid
import zipfile
from contextlib import suppress
from pathlib import Path
from typing import Any

from nova_services.diagnostic_recorder import diag
from nova_services.qc_review_policy import (
    RETAINED_QC_CHECK_NAMES,
    is_retained_qc_check_name,
    legacy_finapres_device_qc,
    split_retained_qc_flags,
)

logger = logging.getLogger(__name__)


def _cache_diag_warn(event: str, payload: dict[str, Any]) -> None:
    """Mirror cache warnings into diagnostic JSONL for headless audits."""

    try:
        diag.event(event, payload, level="warn")
    except Exception:
        logger.debug("Could not emit diagnostic cache event %s", event, exc_info=True)

SESSION_PAYLOAD_CACHE_SCHEMA_VERSION = 2
"""Schema version for the session payload cache format."""

NATIVE_SIGNAL_MODEL_SCHEMA_VERSION = 6
"""Schema version for the native signal model serialisation.

v2: signals use native per-column timestamps instead of a coalesced layout.
v3: source rows with invalid values are retained as explicit missing samples;
    imported unit-sensitive values are stored in canonical scientific units.
v4: cached values and markers use the corrected CSV alignment and clock.
v5: imported channels retain individual assignments, calibration and indexed units.
v6: refresh imported values, channel roles and timing after parser corrections.
"""

_CACHE_DIR_NAME = ".physiogazing-study-cache"

_RETAINED_QC_CHECK_NAMES = RETAINED_QC_CHECK_NAMES


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------


def get_cache_dir(study_path: str | Path) -> Path:
    """Return a cache directory, creating it if needed.

    Saved studies use ``.physiogazing-study-cache/<normalized study filename>/``
    beside the study file. Folder-only imports use ``.physiogazing-study-cache/``
    inside the supplied directory. A saved study never incorporates that
    shared folder-only cache, whose ownership cannot be established.
    """
    sp = Path(study_path).expanduser().resolve()
    if sp.is_file() or sp.suffix.lower() == ".nova-study":
        cache_dir = sp.parent / _CACHE_DIR_NAME / os.path.normcase(sp.name)
    else:
        # Folder-only ingest sessions have no persisted study identity.
        cache_dir = sp / _CACHE_DIR_NAME
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def cache_session(
    session_key: str,
    payload: dict[str, Any],
    study_path: str | Path,
) -> None:
    """Write a session payload to the cache (atomic via tmp + rename).

    The cache file is a JSON document containing:

    - ``schema_version``: :data:`SESSION_PAYLOAD_CACHE_SCHEMA_VERSION`
    - ``signal_model_version``: :data:`NATIVE_SIGNAL_MODEL_SCHEMA_VERSION`
    - ``session_key``: the session key
    - ``file_hash``: hash of the source files (from the payload)
    - ``data``: the serialisable portion of the payload

    Parameters
    ----------
    session_key : str
        Session identifier.
    payload : dict[str, Any]
        The payload to cache.  Must contain a ``"file_hash"`` key and
        a JSON-serialisable ``"data"`` key.
    study_path : str | Path
        Root path of the NOVA study.
    """
    cache_dir = get_cache_dir(study_path)
    cache_file = cache_dir / f"{_safe_filename(session_key)}.json"

    file_hash = payload.get("file_hash", "")
    if not file_hash:
        logger.warning(
            "Caching session '%s' without a file_hash — cache entry will "
            "always be treated as stale on next load.",
            session_key,
        )

    envelope = {
        "schema_version": SESSION_PAYLOAD_CACHE_SCHEMA_VERSION,
        "signal_model_version": NATIVE_SIGNAL_MODEL_SCHEMA_VERSION,
        "session_key": session_key,
        "file_hash": file_hash,
        "data": payload.get("data", payload),
    }

    # Atomic write: write to temp file then rename
    fd, tmp_path = tempfile.mkstemp(
        dir=str(cache_dir), suffix=".tmp", prefix=".cache_"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(envelope, f, default=json_default)
        os.replace(tmp_path, str(cache_file))
        logger.info("Cached session '%s' to %s", session_key, cache_file)
    except (OSError, TypeError, ValueError):
        # Clean up temp file on failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_cached_session(
    session_key: str,
    study_path: str | Path,
) -> dict[str, Any] | None:
    """Load a cached session payload, or return ``None`` if invalid/absent.

    Validates the schema version and returns the full envelope dict
    (including ``"file_hash"`` and ``"data"``).

    Parameters
    ----------
    session_key : str
        Session identifier.
    study_path : str | Path
        Root path of the NOVA study.

    Returns
    -------
    dict[str, Any] | None
        The cached envelope, or ``None`` if the cache is missing, corrupt,
        or has an incompatible schema version.
    """
    cache_dir = get_cache_dir(study_path)
    cache_file = cache_dir / f"{_safe_filename(session_key)}.json"

    if not cache_file.exists():
        logger.info("Cache invalid for %s — full re-parse required", session_key)
        return None

    try:
        with open(cache_file, "r", encoding="utf-8") as f:
            envelope = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cache file corrupt for '%s': %s", session_key, exc)
        return None

    # Schema version check
    cached_version = envelope.get("schema_version", 0)
    if cached_version != SESSION_PAYLOAD_CACHE_SCHEMA_VERSION:
        logger.warning(
            "Cache schema version mismatch for '%s': expected %d, got %d. "
            "Cache invalidated — session will be re-parsed from source files.",
            session_key,
            SESSION_PAYLOAD_CACHE_SCHEMA_VERSION,
            cached_version,
        )
        return None

    # Signal model version check
    cached_signal_version = envelope.get("signal_model_version", 0)
    if cached_signal_version != NATIVE_SIGNAL_MODEL_SCHEMA_VERSION:
        logger.warning(
            "Signal model version mismatch for '%s': expected %d, got %d. "
            "Cache invalidated — session will be re-parsed from source files.",
            session_key,
            NATIVE_SIGNAL_MODEL_SCHEMA_VERSION,
            cached_signal_version,
        )
        return None

    return envelope


def invalidate_cache(
    session_key: str,
    study_path: str | Path,
) -> None:
    """Remove the cached payload for a session.

    Parameters
    ----------
    session_key : str
        Session identifier.
    study_path : str | Path
        Root path of the NOVA study.
    """
    cache_dir = get_cache_dir(study_path)
    cache_file = cache_dir / f"{_safe_filename(session_key)}.json"

    if cache_file.exists():
        try:
            cache_file.unlink()
        except OSError as exc:
            logger.error(
                "Failed to invalidate cache for '%s': %s. "
                "Stale cached data may be reloaded on next session switch.",
                session_key,
                exc,
            )
            return
        logger.info("Invalidated cache for '%s'", session_key)


_cache_publication_lock = threading.Lock()


def _generation_path(meta_path: Path, meta: dict) -> Path:
    # Older folder-only caches have a fixed NPZ name. New caches publish a
    # unique immutable NPZ by atomically switching the JSON sidecar.
    generation = meta.get("array_generation")
    if generation is None:
        return meta_path.with_suffix(".npz")
    if not isinstance(generation, str) or not re.fullmatch(r"[a-f0-9]{32}", generation):
        raise ValueError("Invalid cache array generation")
    base, kind = meta_path.stem.rsplit(".", 1)
    return meta_path.with_name(f"{base}.{generation}.{kind}.npz")


def _current_array_path(meta_path: Path) -> Path | None:
    try:
        with meta_path.open(encoding="utf-8") as handle:
            return _generation_path(meta_path, json.load(handle))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _write_array_cache(meta_path: Path, arrays: dict, metadata: dict) -> None:
    import numpy as np

    metadata["array_generation"] = uuid.uuid4().hex
    array_path = _generation_path(meta_path, metadata)
    tmp_meta = None
    committed = False
    try:
        with array_path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=meta_path.parent, delete=False,
        ) as handle:
            tmp_meta = Path(handle.name)
            json.dump(metadata, handle, indent=2, default=json_default)
        with _cache_publication_lock:
            previous = _current_array_path(meta_path)
            os.replace(tmp_meta, meta_path)
            committed = True
            if previous is not None:
                with suppress(OSError):
                    previous.unlink()
    finally:
        if tmp_meta is not None:
            with suppress(OSError):
                tmp_meta.unlink()
        if not committed:
            # Handle an interruption immediately after the pointer was switched.
            if _current_array_path(meta_path) != array_path:
                with suppress(OSError):
                    array_path.unlink()


def _invalidate_array_cache(session_key: str, study_path: str | Path, kind: str) -> bool:
    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta = cache_dir / f"{base}.{kind}.json"
    removed = False
    with _cache_publication_lock:
        active = _current_array_path(meta)
        for path in (meta, active or meta.with_suffix(".npz")):
            try:
                path.unlink()
                removed = True
            except FileNotFoundError:
                pass
            except OSError:
                logger.error("Failed to remove cache file %s", path, exc_info=True)
    return removed


def invalidate_session_state(session_key: str, study_path: str | Path) -> bool:
    return _invalidate_array_cache(session_key, study_path, "state")


def invalidate_parsed_session(session_key: str, study_path: str | Path) -> bool:
    return _invalidate_array_cache(session_key, study_path, "parsed")


def invalidate_tier1_result_cache(session_key: str, study_path: str | Path) -> bool:
    return _invalidate_array_cache(session_key, study_path, "tier1")


def is_cache_valid(
    session_key: str,
    file_hash: str,
    study_path: str | Path,
) -> bool:
    """Check whether a cached session is still valid.

    The cache is valid if:

    1. The cache file exists and is parseable.
    2. The schema version matches :data:`SESSION_PAYLOAD_CACHE_SCHEMA_VERSION`.
    3. The stored ``file_hash`` matches the provided *file_hash*.

    Parameters
    ----------
    session_key : str
        Session identifier.
    file_hash : str
        Current SHA-256 hash of the session's source files.
    study_path : str | Path
        Root path of the NOVA study.

    Returns
    -------
    bool
    """
    envelope = load_cached_session(session_key, study_path)
    if envelope is None:
        return False

    cached_hash = envelope.get("file_hash", "")
    if cached_hash != file_hash:
        logger.info(
            "Cache hash mismatch for '%s': expected %s, got %s",
            session_key,
            file_hash[:12],
            cached_hash[:12],
        )
        return False

    return True


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------


def _safe_filename(session_key: str) -> str:
    """Convert a session key to a safe filename component.

    Uses os.path.basename after sanitization to prevent path traversal.
    Appends a short hash of the original key to avoid collisions when
    different keys map to the same sanitized string (e.g. "foo/bar"
    and "foo_bar" both sanitize to "foo_bar").
    """
    safe = session_key.replace(" ", "_").replace(":", ".").replace("/", "_")
    safe = safe.replace("\\", "_")
    # Strip any remaining path components to prevent traversal
    safe = os.path.basename(safe)
    # Append hash suffix to prevent collisions from sanitization
    key_hash = hashlib.sha256(session_key.encode()).hexdigest()[:8]
    safe = f"{safe}_{key_hash}" if safe else key_hash
    # Ensure it is not too long
    if len(safe) > 200:
        suffix = hashlib.sha256(session_key.encode()).hexdigest()[:12]
        safe = safe[:188] + "_" + suffix
    return safe


def _signal_array_id(signal_id: str) -> str:
    """Keep distinct channel names distinct, including ':' versus literal '__'."""
    return signal_id.encode("utf-8").hex()


def _signal_input_digest(signal) -> str:
    """Bind edits to the exact original sample values and clock."""
    import numpy as np

    digest = hashlib.sha256()
    for arr in (signal.x_time_sec, signal.y_original):
        digest.update(np.ascontiguousarray(arr, dtype="<f8"))
    return digest.hexdigest()


SESSION_STATE_SCHEMA_VERSION = 5
"""Schema version for the .npz session state format.

v2: signal arrays use native per-column lengths.
v3: invalidates detection/edit state produced before missing-row retention and
    canonical imported-unit conversion.
v4: invalidates sample-indexed masks from before the CSV column/time-axis
    corrections. The source hash alone cannot identify a changed sample axis.
v5: channel keys are unambiguous and each restored series is checked against
    its original samples. Unambiguous v4 edits are still readable.

Undo/redo edit history and QC flag arrays are stored as optional
additive fields — their absence in older cache files is handled
gracefully (empty lists/dicts).
"""
TIER1_RESULT_CACHE_SCHEMA_VERSION = 6
"""Schema version for the Tier 1 result cache (.tier1.npz/.tier1.json).

Version 3 added the sigh / extended per-breath respbelt arrays.  Version-2
caches are truncated (no is_sigh / breath_sqi / breath_rvt / context labels)
and are rejected rather than restored, so a cache hit can never emit fewer
derived signals than a fresh Tier 1 run.
Version 4 requires corrected respiratory landmarks, window missingness and RVT.
Version 5 binds results to the raw samples, timestamps and quality masks.
Version 6 refreshes peak detection, interval timing and processing provenance.
"""


def save_session_state(
    session_key: str,
    session_signals,  # SessionSignals
    outlier_flags: dict[str, Any],
    burden_stats: dict[str, Any],
    study_path: str | Path,
    *,
    undo_stack: list[dict[str, Any]] | None = None,
    redo_stack: list[dict[str, Any]] | None = None,
    qc_results: dict[str, Any] | None = None,
    detection_config_hash: str | None = None,
    qc_config_hash: str | None = None,
    source_hashes: dict[str, str] | None = None,
) -> None:
    """Persist per-signal arrays (y_cleaned, outlier_flags, etc.) to disk.

    Stores numpy arrays in ``.npz`` format for compact, fast I/O, plus a
    JSON sidecar with scalar metadata (burden stats, schema version).

    Parameters
    ----------
    session_key : str
        Session identifier.
    session_signals : SessionSignals
        The session with detection/edit results applied.
    outlier_flags : dict[str, Any]
        Per-signal outlier flag arrays.
    burden_stats : dict[str, Any]
        Per-signal burden statistics dicts.
    study_path : str | Path
        Root path of the NOVA study.
    undo_stack : list[dict] | None
        Manual edit undo records (each has ``before``, ``after``, ``indices``
        numpy arrays plus scalar metadata).
    redo_stack : list[dict] | None
        Manual edit redo records (same structure as *undo_stack*).
    qc_results : dict[str, Any] | None
        QC pipeline flag arrays ``{flag_name: np.ndarray}``.
    source_hashes : dict[str, str] | None
        Source file content hashes used to reject stale state after a recording
        is re-parsed from changed files with compatible signal lengths.
    """
    import numpy as np

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.state.json"

    # Collect arrays keyed as "sigid__field"
    arrays: dict[str, np.ndarray] = {}
    sig_manifest: dict[str, list[str]] = {}  # sig_id -> list of stored fields

    for sig_id, signal in session_signals.signals.items():
        fields: list[str] = []
        safe_id = _signal_array_id(sig_id)

        if signal.y_cleaned is not None:
            arrays[f"{safe_id}__y_cleaned"] = signal.y_cleaned
            fields.append("y_cleaned")
        if signal.outlier_flags is not None:
            arrays[f"{safe_id}__outlier_flags"] = signal.outlier_flags
            fields.append("outlier_flags")
        detector_flags = getattr(signal, "detection_outlier_flags", None)
        if detector_flags is not None:
            arrays[f"{safe_id}__detection_outlier_flags"] = detector_flags
            fields.append("detection_outlier_flags")
        if signal.interpolation_eligible_mask is not None:
            arrays[f"{safe_id}__interp_mask"] = signal.interpolation_eligible_mask
            fields.append("interp_mask")
        if signal.structural_missing_mask is not None:
            arrays[f"{safe_id}__struct_missing"] = signal.structural_missing_mask
            fields.append("struct_missing")

        if fields:
            sig_manifest[sig_id] = fields

    if not arrays:
        return  # nothing to persist

    # ── Undo / redo edit history arrays ────────────────────────────
    edit_history_meta: list[dict[str, Any]] = []
    for stack_name, stack in [("undo", undo_stack or []), ("redo", redo_stack or [])]:
        for idx, rec in enumerate(stack):
            prefix = f"_edit_{stack_name}_{idx}"
            entry: dict[str, Any] = {
                "stack": stack_name,
                "index": idx,
                "timestamp": rec.get("timestamp", ""),
                "signal_name": rec.get("signal_name", ""),
                "edit_type": rec.get("edit_type", ""),
            }
            for arr_field in ("before", "after", "indices"):
                arr = rec.get(arr_field)
                if arr is not None:
                    arr = np.asarray(arr)
                    arrays[f"{prefix}_{arr_field}"] = arr
                    entry[arr_field] = True
                else:
                    entry[arr_field] = False
            for field in ("before_finapres_decisions", "after_finapres_decisions"):
                if field in rec:
                    entry[field] = {str(idx): decision for idx, decision in rec[field].items()}
            if "before_finapres_legacy_recipe" in rec:
                entry["before_finapres_legacy_recipe"] = rec["before_finapres_legacy_recipe"]
            edit_history_meta.append(entry)

    # ── QC results (session flags + per-beat masks) ────────────────
    # Format: {"flags": {str: bool}, "beat_masks": {sig_id: ndarray},
    #          "check_masks": {sig_id: {check_name: ndarray}}}
    qc_bools: dict[str, bool] = {}
    qc_beat_mask_manifest: list[str] = []
    qc_check_mask_manifest: list[dict[str, str]] = []
    if qc_results:
        if "flags" not in qc_results:
            raise ValueError(
                "QC results are not in the expected "
                "{'flags': ..., 'beat_masks': ...} shape. Re-run QC before "
                "saving the session state."
            )
        qc_flags_dict = qc_results.get("flags")
        if isinstance(qc_flags_dict, dict):
            qc_bools, skipped_flags = split_retained_qc_flags(qc_flags_dict)
            for flag_name in skipped_flags:
                logger.warning(
                    "Skipping persisted QC flag '%s' because it is not part "
                    "of the retained NB/PR/Rh review policy.",
                    flag_name,
                )
        # Persist beat_masks as numpy arrays in the .npz
        beat_masks = qc_results.get("beat_masks", {})
        if isinstance(beat_masks, dict):
            for sig_id, mask_arr in beat_masks.items():
                mask_arr = np.asarray(mask_arr)
                safe_id = _signal_array_id(sig_id)
                key = f"_qc_beat_{safe_id}"
                arrays[key] = mask_arr
                qc_beat_mask_manifest.append(sig_id)
        check_masks = qc_results.get("check_masks", {})
        if isinstance(check_masks, dict):
            for sig_id, per_check in check_masks.items():
                if not isinstance(per_check, dict):
                    continue
                safe_id = _signal_array_id(str(sig_id))
                for check_name, mask_arr in per_check.items():
                    check_name = str(check_name)
                    if not is_retained_qc_check_name(check_name):
                        logger.warning(
                            "Skipping persisted QC check mask '%s' for signal "
                            "'%s' because it is not part of the retained "
                            "NB/PR/Rh review policy.",
                            check_name,
                            sig_id,
                        )
                        continue
                    mask_arr = np.asarray(mask_arr)
                    safe_check = check_name.replace(":", "__")
                    key = f"_qc_check_{safe_id}__{safe_check}"
                    arrays[key] = mask_arr
                    qc_check_mask_manifest.append({
                        "signal": str(sig_id),
                        "check": check_name,
                    })

    meta_envelope = {
        "schema_version": SESSION_STATE_SCHEMA_VERSION,
        "session_key": session_key,
        "signal_manifest": sig_manifest,
        "signal_input_sha256": {
            sid: _signal_input_digest(signal)
            for sid, signal in session_signals.signals.items()
        },
        "burden_stats": burden_stats,
        "detection_config_hash": str(detection_config_hash or ""),
        "qc_config_hash": str(qc_config_hash or ""),
        "source_hashes": {
            str(key): str(value)
            for key, value in (source_hashes or {}).items()
            if key is not None and value is not None and str(key) and str(value)
        },
        "edit_history": edit_history_meta,
        "qc_results": qc_bools,
        "no_beat_status": (qc_results or {}).get("no_beat_status"),
        "qc_beat_mask_manifest": qc_beat_mask_manifest,
        "qc_check_mask_manifest": qc_check_mask_manifest,
    }
    _write_array_cache(meta_path, arrays, meta_envelope)

    logger.info("Saved session state for '%s' (%d arrays)", session_key, len(arrays))


def session_state_cache_exists(
    session_key: str,
    study_path: str | Path,
) -> bool:
    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.state.json"
    active = _current_array_path(meta_path)
    return active is not None and active.is_file()


def load_session_state(
    session_key: str,
    session_signals,  # SessionSignals — mutated only after a full restore
    study_path: str | Path,
    *,
    expected_detection_config_hash: str | None = None,
    expected_qc_config_hash: str | None = None,
    expected_source_hashes: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Restore per-signal arrays, burden stats, edit history, and QC from disk.

    The restore is all-or-nothing: cached ``y_cleaned``, ``outlier_flags``,
    etc. are staged while the cache is validated and only overlaid onto
    *session_signals* once every array, the edit history and every QC mask
    have been accepted. Any raise therefore leaves the freshly parsed
    session bit-identical to its pre-call state.

    Parameters
    ----------
    session_key : str
        Session identifier.
    session_signals : SessionSignals
        Freshly parsed session (pre-detection).
    study_path : str | Path
        Root path of the NOVA study.

    Returns
    -------
    dict[str, Any] | None
        Dict with ``"outlier_flags"``, ``"burden_stats"``,
        ``"undo_stack"``, ``"redo_stack"``, and ``"qc_results"`` keys,
        or ``None`` if no cached state exists or it is incompatible.
    """
    import numpy as np

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.state.json"

    # Load and validate sidecar (no separate existence check — avoids TOCTOU)
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except FileNotFoundError:
        # A new study has no saved processing state until its first review.
        logger.debug("No session state cache yet for '%s'", session_key)
        return None
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Session state meta unavailable for '%s': %s", session_key, exc)
        return None

    version = meta.get("schema_version", 0)
    if version not in (4, SESSION_STATE_SCHEMA_VERSION):
        logger.info("Session state schema mismatch for '%s'", session_key)
        return None

    def array_id(sid: str) -> str:
        return sid.replace(":", "__") if version == 4 else _signal_array_id(sid)

    if version == 4:
        ids = set(session_signals.signals) | set(meta.get("signal_manifest", {}))
        ids.update(meta.get("qc_beat_mask_manifest", []))
        ids.update(entry["signal"] for entry in meta.get("qc_check_mask_manifest", []))
        if len({array_id(sid) for sid in ids}) != len(ids):
            raise ValueError("Ambiguous channel names in older session cache. Recheck edits and rerun QC.")

    expected_detection_config_hash = str(expected_detection_config_hash or "")
    if (
        expected_detection_config_hash
        and meta.get("detection_config_hash", "") != expected_detection_config_hash
    ):
        logger.info("Session state detection config mismatch for '%s'", session_key)
        return None

    expected_qc_config_hash = str(expected_qc_config_hash or "")
    if (
        expected_qc_config_hash
        and meta.get("qc_config_hash", "") != expected_qc_config_hash
    ):
        logger.info("Session state QC config mismatch for '%s'", session_key)
        return None

    # Load arrays (no separate existence check — avoids TOCTOU)
    expected_source_hashes = {
        str(key): str(value)
        for key, value in (expected_source_hashes or {}).items()
        if key is not None and value is not None and str(key) and str(value)
    }
    if expected_source_hashes:
        cached_source_hashes = meta.get("source_hashes")
        if not isinstance(cached_source_hashes, dict):
            logger.info("Session state source hashes missing for '%s'", session_key)
            return None
        cached_source_hashes = {
            str(key): str(value)
            for key, value in cached_source_hashes.items()
            if key is not None and value is not None and str(key) and str(value)
        }
        same_mapping = cached_source_hashes == expected_source_hashes
        same_content = sorted(cached_source_hashes.values()) == sorted(
            expected_source_hashes.values()
        )
        if not same_mapping and not same_content:
            logger.info("Session state source hash mismatch for '%s'", session_key)
            return None

    try:
        npz = np.load(str(_generation_path(meta_path, meta)), allow_pickle=False)
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning("Session state npz unavailable for '%s': %s", session_key, exc)
        return None

    sig_manifest = meta.get("signal_manifest", {})
    restored_flags: dict[str, Any] = {}
    # Staged restores, keyed by signal id then attribute name. Nothing is
    # written onto the live signals until every array, the edit history and
    # every QC mask below has validated — a raise part-way through must leave
    # the caller's freshly parsed session untouched rather than half-detected.
    staged: dict[str, dict[str, Any]] = {}

    try:
        for sig_id, fields in sig_manifest.items():
            signal = session_signals.signals.get(sig_id)
            if signal is None:
                continue  # signal no longer in session (removed from CSV)

            safe_id = array_id(sig_id)
            n = len(signal)

            # Expected dtypes for each cached field (used for validation)
            _expected_dtypes: dict[str, str] = {
                "y_cleaned": "floating",
                "outlier_flags": "bool",
                "detection_outlier_flags": "bool",
                "interp_mask": "bool",
                "struct_missing": "bool",
            }

            def _restore_array(field_name: str, npz_suffix: str):
                """Load a cached array or raise on corrupt/incompatible data."""
                key = f"{safe_id}__{npz_suffix}"
                if key not in npz:
                    logger.warning(
                        "Cache for '%s' lists '%s' but array key '%s' is "
                        "missing from the .npz file — skipping (cache may be corrupt).",
                        sig_id, field_name, key,
                    )
                    _cache_diag_warn("cache.session_array_missing", {
                        "session_key": session_key,
                        "signal": sig_id,
                        "field": field_name,
                        "array_key": key,
                    })
                    raise ValueError(
                        f"Session state cache for {session_key!r} lists "
                        f"{field_name!r} for signal {sig_id!r}, but array key "
                        f"{key!r} is missing. Rerun detection before using "
                        "cached analysis state."
                    )
                arr = npz[key]
                if arr.ndim != 1:
                    logger.warning(
                        "Cache array '%s'.%s has unexpected shape %s "
                        "(expected 1-D) — skipping.",
                        sig_id, field_name, arr.shape,
                    )
                    _cache_diag_warn("cache.session_array_shape_mismatch", {
                        "session_key": session_key,
                        "signal": sig_id,
                        "field": field_name,
                        "shape": list(arr.shape),
                    })
                    raise ValueError(
                        f"Session state cache for {session_key!r} has {field_name!r} "
                        f"for signal {sig_id!r} with shape {arr.shape}; expected "
                        "a 1-D array matching the current signal length."
                    )
                if len(arr) != n:
                    logger.warning(
                        "Cache length mismatch for '%s'.%s: signal has %d "
                        "samples but cache has %d — skipping.",
                        sig_id, field_name, n, len(arr),
                    )
                    _cache_diag_warn("cache.session_array_length_mismatch", {
                        "session_key": session_key,
                        "signal": sig_id,
                        "field": field_name,
                        "signal_length": n,
                        "cache_length": len(arr),
                    })
                    raise ValueError(
                        f"Session state cache for {session_key!r} has {field_name!r} "
                        f"for signal {sig_id!r} with length {len(arr)}, but the "
                        f"current signal has length {n}. Rerun detection before "
                        "using cached analysis state."
                    )
                # Validate dtype family
                expected = _expected_dtypes.get(npz_suffix)
                if expected == "bool" and arr.dtype.kind != "b":
                    logger.warning(
                        "Cache dtype mismatch for '%s'.%s: expected bool "
                        "but got %s — casting.",
                        sig_id, field_name, arr.dtype,
                    )
                    _cache_diag_warn("cache.session_array_dtype_mismatch", {
                        "session_key": session_key,
                        "signal": sig_id,
                        "field": field_name,
                        "expected": "bool",
                        "actual": str(arr.dtype),
                    })
                    arr = arr.astype(bool)
                elif expected == "floating" and arr.dtype.kind not in ("f", "c"):
                    logger.warning(
                        "Cache dtype mismatch for '%s'.%s: expected float "
                        "but got %s — casting.",
                        sig_id, field_name, arr.dtype,
                    )
                    _cache_diag_warn("cache.session_array_dtype_mismatch", {
                        "session_key": session_key,
                        "signal": sig_id,
                        "field": field_name,
                        "expected": "floating",
                        "actual": str(arr.dtype),
                    })
                    arr = arr.astype(np.float64)
                return arr.copy()

            restored_fields: list[str] = []
            pending: dict[str, Any] = {}
            staged[sig_id] = pending

            if "y_cleaned" in fields:
                arr = _restore_array("y_cleaned", "y_cleaned")
                if arr is not None:
                    pending["y_cleaned"] = arr
                    restored_fields.append("y_cleaned")

            if "outlier_flags" in fields:
                arr = _restore_array("outlier_flags", "outlier_flags")
                if arr is not None:
                    pending["outlier_flags"] = arr
                    restored_flags[sig_id] = arr
                    restored_fields.append("outlier_flags")

            if "detection_outlier_flags" in fields:
                arr = _restore_array(
                    "detection_outlier_flags",
                    "detection_outlier_flags",
                )
                if arr is not None:
                    pending["detection_outlier_flags"] = arr
                    restored_fields.append("detection_outlier_flags")

            if "interp_mask" in fields:
                arr = _restore_array(
                    "interpolation_eligible_mask", "interp_mask",
                )
                if arr is not None:
                    pending["interpolation_eligible_mask"] = arr
                    restored_fields.append("interp_mask")

            if "struct_missing" in fields:
                arr = _restore_array(
                    "structural_missing_mask", "struct_missing",
                )
                if arr is not None:
                    pending["structural_missing_mask"] = arr
                    restored_fields.append("struct_missing")

            if "y_cleaned" in restored_fields and "outlier_flags" not in restored_fields:
                logger.warning(
                    "Partial cache restoration for '%s' — y_cleaned restored "
                    "but outlier_flags missing; clearing y_cleaned to avoid "
                    "inconsistent state.",
                    sig_id,
                )
                _cache_diag_warn("cache.session_partial_restore_rejected", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "reason": "y_cleaned_without_outlier_flags",
                })
                pending["y_cleaned"] = None
                pending["detection_outlier_flags"] = None

            if (
                "detection_outlier_flags" in restored_fields
                and "y_cleaned" not in restored_fields
            ):
                logger.warning(
                    "Partial cache restoration for '%s' - detector provenance "
                    "restored without y_cleaned; clearing detector provenance to "
                    "avoid inconsistent state.",
                    sig_id,
                )
                _cache_diag_warn("cache.session_partial_restore_rejected", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "reason": "detector_provenance_without_y_cleaned",
                })
                pending["detection_outlier_flags"] = None

        # ── Restore undo / redo edit history ──────────────────────────
        undo_stack: list[dict[str, Any]] = []
        redo_stack: list[dict[str, Any]] = []
        try:
            for entry in meta.get("edit_history", []):
                prefix = f"_edit_{entry['stack']}_{entry['index']}"
                rec: dict[str, Any] = {
                    "timestamp": entry.get("timestamp", ""),
                    "signal_name": entry.get("signal_name", ""),
                    "edit_type": entry.get("edit_type", ""),
                }
                for arr_field in ("before", "after", "indices"):
                    key = f"{prefix}_{arr_field}"
                    if entry.get(arr_field, False):
                        if key not in npz:
                            logger.warning(
                                "Edit history references array '%s' missing from "
                                ".npz — discarding edit history.", key,
                            )
                            _cache_diag_warn("cache.edit_history_array_missing", {
                                "session_key": session_key,
                                "array_key": key,
                            })
                            raise KeyError(key)
                        rec[arr_field] = npz[key].copy()
                    else:
                        rec[arr_field] = None
                for field in ("before_finapres_decisions", "after_finapres_decisions"):
                    if field in entry:
                        if not isinstance(entry[field], dict) or rec["indices"] is None:
                            raise ValueError(f"Invalid {field} in the edit history cache.")
                        decisions = {int(idx): decision for idx, decision in entry[field].items()}
                        if set(decisions) != set(rec["indices"].tolist()):
                            raise ValueError(f"Cached {field} does not match the edited sample indices.")
                        rec[field] = decisions
                if "before_finapres_legacy_recipe" in entry:
                    legacy_recipe = entry["before_finapres_legacy_recipe"]
                    if not isinstance(legacy_recipe, dict):
                        raise ValueError("Invalid Finapres legacy recipe in the edit history cache.")
                    rec["before_finapres_legacy_recipe"] = legacy_recipe
                target = undo_stack if entry["stack"] == "undo" else redo_stack
                target.append(rec)
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Could not restore edit history from cache: %s", exc)
            _cache_diag_warn("cache.edit_history_restore_failed", {
                "session_key": session_key,
                "error": str(exc),
                "error_class": type(exc).__name__,
            })
            edit_history_discarded = True
            undo_stack = []
            redo_stack = []
        else:
            edit_history_discarded = False

        # ── Restore QC results (session flags + per-beat masks) ────────
        qc_flags_raw = meta.get("qc_results", {})
        qc_checks = meta.get("qc_check_mask_manifest", [])
        qc_masks = meta.get("qc_beat_mask_manifest", [])
        qc_recompute_required = _has_finapres_source(
            getattr(signal, "source", "") for signal in session_signals.signals.values()
        ) and legacy_finapres_device_qc(
            qc_flags_raw, meta.get("no_beat_status"),
            device_masks=any(
                isinstance(item, dict) and item.get("check") == "DEV_NO_BEAT" for item in qc_checks
            ),
        )
        if qc_recompute_required:
            # Keep the reviewed arrays and history even if old device masks
            # are incomplete or no longer fit the newly parsed signal clocks.
            qc_flags_raw, qc_masks, qc_checks = {}, [], []
            logger.warning("Legacy Finapres QC for %s needs a new beat alignment check (F6).", session_key)
            _cache_diag_warn("cache.finapres_qc_alignment_outdated", {"session_key": session_key})
        qc_flags_bools: dict[str, bool] = {}
        if isinstance(qc_flags_raw, dict):
            qc_flags_bools, skipped_flags = split_retained_qc_flags(qc_flags_raw)
            for flag_name in skipped_flags:
                logger.warning(
                    "Ignored cached QC flag '%s' because it is not part of the "
                    "retained NB/PR/Rh review policy.",
                    flag_name,
                )
                _cache_diag_warn("cache.qc_flag_ignored", {
                    "session_key": session_key,
                    "flag": flag_name,
                    "reason": "not_retained_review_policy",
                })
        elif qc_flags_raw:
            logger.warning(
                "Ignored cached qc_results metadata for '%s' because it is not "
                "a dictionary.",
                session_key,
            )
            _cache_diag_warn("cache.qc_metadata_ignored", {
                "session_key": session_key,
                "reason": "qc_results_not_dict",
                "actual_type": type(qc_flags_raw).__name__,
            })
        qc_beat_masks: dict[str, np.ndarray] = {}

        def _restore_qc_mask_array(
            *,
            key: str,
            sig_id: str,
            check_name: str | None = None,
        ) -> np.ndarray:
            arr = npz[key].copy()
            if arr.ndim != 1:
                label = (
                    f"QC check mask {check_name!r}"
                    if check_name
                    else "QC beat mask"
                )
                _cache_diag_warn("cache.qc_mask_shape_mismatch", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                    "shape": list(arr.shape),
                })
                raise ValueError(
                    f"{label} for signal {sig_id!r} in cache for "
                    f"{session_key!r} has shape {arr.shape}; expected a 1-D "
                    "mask matching the current signal length."
                )
            signal = session_signals.signals.get(sig_id)
            if signal is None:
                _cache_diag_warn("cache.qc_mask_signal_missing", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                })
                raise ValueError(
                    f"QC mask for signal {sig_id!r} exists in cache for "
                    f"{session_key!r}, but that signal is not present in the "
                    "current recording."
                )
            expected_len = len(signal)
            if len(arr) != expected_len:
                _cache_diag_warn("cache.qc_mask_length_mismatch", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                    "expected_len": expected_len,
                    "actual_len": len(arr),
                })
                label = (
                    f"QC check mask {check_name!r}"
                    if check_name
                    else "QC beat mask"
                )
                raise ValueError(
                    f"{label} for signal {sig_id!r} in cache for "
                    f"{session_key!r} has length {len(arr)} but the current "
                    f"signal has length {expected_len}. Rerun QC before using "
                    "segment-scoped review/export."
                )
            if arr.dtype != np.bool_:
                _cache_diag_warn("cache.qc_mask_dtype_mismatch", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                    "dtype": str(arr.dtype),
                })
                raise ValueError(
                    f"QC mask for signal {sig_id!r} in cache for {session_key!r} "
                    f"has dtype {arr.dtype}; expected bool."
                )
            return arr

        for sig_id in qc_masks:
            safe_id = array_id(sig_id)
            key = f"_qc_beat_{safe_id}"
            if key in npz:
                qc_beat_masks[sig_id] = _restore_qc_mask_array(
                    key=key,
                    sig_id=sig_id,
                )
            else:
                message = (
                    "QC beat mask for signal '%s' listed in manifest but "
                    "missing from .npz cache for '%s'; quality decisions "
                    "for this signal would be incomplete."
                )
                logger.warning(
                    message,
                    sig_id,
                    session_key,
                )
                _cache_diag_warn("cache.qc_beat_mask_missing", {
                    "session_key": session_key,
                    "signal": sig_id,
                })
                raise ValueError(message % (sig_id, session_key))
        qc_check_masks: dict[str, dict[str, np.ndarray]] = {}
        for entry in qc_checks:
            if not isinstance(entry, dict):
                continue
            sig_id = str(entry.get("signal", "") or "")
            check_name = str(entry.get("check", "") or "")
            if not sig_id or not check_name:
                continue
            if not is_retained_qc_check_name(check_name):
                logger.warning(
                    "Ignored cached QC check mask '%s' for signal '%s' because "
                    "it is not part of the retained NB/PR/Rh review policy.",
                    check_name,
                    sig_id,
                )
                _cache_diag_warn("cache.qc_check_mask_ignored", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                    "reason": "not_retained_review_policy",
                })
                continue
            safe_id = array_id(sig_id)
            safe_check = check_name.replace(":", "__")
            key = f"_qc_check_{safe_id}__{safe_check}"
            if key in npz:
                qc_check_masks.setdefault(sig_id, {})[check_name] = (
                    _restore_qc_mask_array(
                        key=key,
                        sig_id=sig_id,
                        check_name=check_name,
                    )
                )
            else:
                message = (
                    "QC check mask for signal '%s' check '%s' listed in "
                    "manifest but missing from .npz cache for '%s'; "
                    "segment-scoped quality display for this check will be "
                    "incomplete."
                )
                logger.warning(
                    message,
                    sig_id,
                    check_name,
                    session_key,
                )
                _cache_diag_warn("cache.qc_check_mask_missing", {
                    "session_key": session_key,
                    "signal": sig_id,
                    "check": check_name,
                })
                raise ValueError(message % (sig_id, check_name, session_key))
        qc_results: dict[str, Any] = {}
        if qc_flags_bools or qc_beat_masks or qc_check_masks:
            qc_results = {
                "flags": qc_flags_bools,
                "beat_masks": qc_beat_masks,
                "check_masks": qc_check_masks,
            }
            if isinstance(meta.get("no_beat_status"), dict):
                qc_results["no_beat_status"] = dict(meta["no_beat_status"])

        # ── Commit barrier ────────────────────────────────────────────
        if version != 4:
            inputs = meta.get("signal_input_sha256", {})
            for sid in set(staged) | set(qc_beat_masks) | set(qc_check_masks):
                current = session_signals.signals.get(sid)
                if current is not None and inputs.get(sid) != _signal_input_digest(current):
                    raise ValueError(
                        f"Original samples or timing changed for {sid!r}. "
                        "Recheck edits and rerun detection and QC."
                    )

        # Everything validated; only now overlay the staged arrays onto
        # the live signals.
        for sig_id, pending in staged.items():
            signal = session_signals.signals.get(sig_id)
            if signal is None:
                continue  # signal no longer in session (removed from CSV)
            for attr_name, value in pending.items():
                setattr(signal, attr_name, value)
    finally:
        npz.close()

    logger.info("Restored session state for '%s'", session_key)
    return {
        "outlier_flags": restored_flags,
        "burden_stats": meta.get("burden_stats", {}),
        "undo_stack": undo_stack,
        "redo_stack": redo_stack,
        "qc_results": qc_results,
        "qc_recompute_required": qc_recompute_required,
        "edit_history_discarded": edit_history_discarded,
    }


def _tier1_edits_digest(edits: dict[str, Any] | None) -> str:
    """Return a stable digest for the current Tier 1 edit stores."""

    if not edits:
        payload: dict[str, Any] = {}
    else:
        payload = {}
        for signal_id, store in sorted(edits.items(), key=lambda item: item[0]):
            if hasattr(store, "to_dict"):
                payload[signal_id] = store.to_dict()
            elif isinstance(store, dict):
                payload[signal_id] = store
            else:
                payload[signal_id] = repr(store)
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=True,
        default=json_default,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _tier1_array_digest(values: Any) -> str | None:
    """Hash a raw channel in sample order, including strided and mapped arrays."""
    if values is None:
        return None

    import numpy as np

    array = np.asarray(values)
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode("ascii"))
    # Bound temporary copies for non-contiguous channels to about 1 MiB.
    block_size = max(1, (1 << 20) // array.itemsize)
    for start in range(0, len(array), block_size):
        digest.update(np.ascontiguousarray(array[start:start + block_size]))
    return digest.hexdigest()


def _tier1_raw_inventory(raw_signals: dict[str, Any] | None) -> dict[str, Any]:
    """Return the raw-channel fields that make a Tier 1 result reusable."""

    inventory: dict[str, Any] = {}
    for signal_id, raw in sorted((raw_signals or {}).items()):
        metadata = getattr(raw, "metadata", {}) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        raw_fs = getattr(raw, "sampling_rate_hz", None)
        raw_n_samples = getattr(raw, "n_samples", None)
        meta_category = metadata.get("signal_category", "")
        meta_axis = metadata.get("axis", "")
        meta_unit = metadata.get("unit", "")
        inventory[str(signal_id)] = {
            "name": "" if getattr(raw, "name", None) is None else str(getattr(raw, "name")),
            "source": "" if getattr(raw, "source", None) is None else str(getattr(raw, "source")),
            "sampling_rate_hz": float(0.0 if raw_fs is None else raw_fs),
            "n_samples": int(0 if raw_n_samples is None else raw_n_samples),
            "values_sha256": _tier1_array_digest(raw.y_values),
            "time_sha256": _tier1_array_digest(raw.x_time_sec),
            "quality_sha256": _tier1_array_digest(raw.quality_mask),
            "signal_category": "" if meta_category is None else str(meta_category),
            "axis": "" if meta_axis is None else str(meta_axis),
            "unit": "" if meta_unit is None else str(meta_unit),
        }
    return inventory


def _tier1_array_key(prefix: str, signal_id: str, field_name: str) -> str:
    # Key derivation only, never a security claim.  ``usedforsecurity=False``
    # keeps this working on FIPS-mode hosts, where a bare sha1() raises.
    signal_digest = hashlib.sha1(
        str(signal_id).encode("utf-8"), usedforsecurity=False
    ).hexdigest()[:16]
    return f"{prefix}_{signal_digest}__{field_name}"


def _put_tier1_array(
    arrays: dict[str, Any],
    key: str,
    value: Any,
) -> None:
    if value is not None:
        import numpy as np

        arrays[key] = np.asarray(value)


def _save_epoch_result_payload(
    arrays: dict[str, Any],
    prefix: str,
    epoch_result: Any,
) -> dict[str, Any]:
    meta = {
        "source_label": epoch_result.source_label,
        "epoch_duration_sec": float(epoch_result.epoch_duration_sec),
        "rms_axes": sorted(epoch_result.rms_per_axis.keys()),
        "has_vector_magnitude": epoch_result.vector_magnitude is not None,
        "has_activity_counts": epoch_result.activity_counts is not None,
        "processing_params": epoch_result.processing_params,
    }
    _put_tier1_array(arrays, f"{prefix}__epoch_center_sec", epoch_result.epoch_center_sec)
    _put_tier1_array(arrays, f"{prefix}__epoch_start_sec", epoch_result.epoch_start_sec)
    _put_tier1_array(arrays, f"{prefix}__epoch_stop_sec", epoch_result.epoch_stop_sec)
    for axis, values in epoch_result.rms_per_axis.items():
        _put_tier1_array(arrays, f"{prefix}__rms_{axis}", values)
    _put_tier1_array(arrays, f"{prefix}__vector_magnitude", epoch_result.vector_magnitude)
    _put_tier1_array(arrays, f"{prefix}__activity_counts", epoch_result.activity_counts)
    return meta


def save_tier1_result(
    session_key: str,
    tier1_result: Any,
    file_hashes: dict[str, str],
    study_path: str | Path,
    *,
    raw_signals: dict[str, Any] | None = None,
    edits: dict[str, Any] | None = None,
    config_hash: str | None = None,
) -> None:
    """Persist Tier 1 detection results for fast cross-restart restore.

    The cache is validated against source-file hashes, the effective Tier 1
    config hash, raw-channel inventory, and the current manual peak edits.
    """

    if tier1_result is None:
        return

    import numpy as np

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.tier1.json"

    arrays: dict[str, Any] = {}
    meta_quality: dict[str, Any] = {}
    meta_ecg: dict[str, Any] = {}
    meta_resp: dict[str, Any] = {}
    meta_ppg: dict[str, Any] = {}
    meta_generic: dict[str, Any] = {}

    for signal_id, quality in getattr(tier1_result, "quality_reports", {}).items():
        meta_quality[signal_id] = {
            "snr_db": float(quality.snr_db),
            "baseline_wander_amplitude": float(quality.baseline_wander_amplitude),
            "saturation_fraction": float(quality.saturation_fraction),
            "lead_off_detected": bool(quality.lead_off_detected),
            "overall_quality": str(quality.overall_quality),
            "warnings": list(quality.warnings),
        }
        _put_tier1_array(
            arrays,
            _tier1_array_key("quality", signal_id, "per_window_snr"),
            quality.per_window_snr,
        )
        _put_tier1_array(
            arrays,
            _tier1_array_key("quality", signal_id, "per_window_quality"),
            quality.per_window_quality,
        )

    for signal_id, result in getattr(tier1_result, "ecg_results", {}).items():
        meta_ecg[signal_id] = {
            "processing_params": result.processing_params,
        }
        for field_name in (
            "r_peak_indices",
            "r_peak_times_sec",
            "ibi_ms",
            "hr_bpm",
            "beat_annotations",
        ):
            _put_tier1_array(
                arrays,
                _tier1_array_key("ecg", signal_id, field_name),
                getattr(result, field_name),
            )

    for signal_id, result in getattr(tier1_result, "resp_results", {}).items():
        optional_fields = [
            field_name
            for field_name in (
                "breath_amplitudes",
                "window_times_sec",
                "window_rr_fused_bpm",
                "window_depth_rel",
                "window_rvt",
                "window_sqi",
                "window_confidence",
                # Sigh / extended per-breath respbelt detail.  Omitting these
                # made a cache hit silently drop the BreathSQI / BreathRVT /
                # BreathIsSigh / BreathSighRatio / SighsPerWindow derived
                # signals, so byte-identical input produced different exports
                # depending on whether a cache file existed.
                "is_sigh",
                "sigh_amplitude_ratios",
                "window_n_sighs",
                "breath_insp_onset_sec",
                "breath_trough_sec",
                "breath_sqi",
                "breath_rvt",
            )
            if getattr(result, field_name) is not None
        ]
        meta_resp[signal_id] = {
            "processing_params": result.processing_params,
            "optional_fields": optional_fields,
            "respbelt_summary_rr_bpm": float(result.respbelt_summary_rr_bpm),
            "respbelt_summary_depth_rel": float(result.respbelt_summary_depth_rel),
            "respbelt_summary_sqi": float(result.respbelt_summary_sqi),
            "respbelt_summary_n_sighs": int(result.respbelt_summary_n_sighs),
            "respbelt_summary_sigh_rate_per_min": float(
                result.respbelt_summary_sigh_rate_per_min,
            ),
            # Context labels are strings -- stored with an explicit unicode
            # dtype because the npz is loaded with allow_pickle=False.
            "has_context_label": result.breath_context_label is not None,
        }
        for field_name in (
            "breath_peak_indices",
            "breath_peak_times_sec",
            "breath_intervals_sec",
            "breath_rate_bpm",
            "breath_annotations",
        ):
            _put_tier1_array(
                arrays,
                _tier1_array_key("resp", signal_id, field_name),
                getattr(result, field_name),
            )
        for field_name in optional_fields:
            _put_tier1_array(
                arrays,
                _tier1_array_key("resp", signal_id, field_name),
                getattr(result, field_name),
            )
        if result.breath_context_label is not None:
            arrays[_tier1_array_key("resp", signal_id, "breath_context_label")] = (
                np.asarray(result.breath_context_label, dtype="U32")
            )

    for signal_id, result in getattr(tier1_result, "ppg_results", {}).items():
        meta_ppg[signal_id] = {
            "processing_params": result.processing_params,
        }
        for field_name in (
            "pulse_peak_indices",
            "pulse_peak_times_sec",
            "ppi_ms",
            "hr_bpm",
            "beat_annotations",
        ):
            _put_tier1_array(
                arrays,
                _tier1_array_key("ppg", signal_id, field_name),
                getattr(result, field_name),
            )

    accel_meta = None
    accel_result = getattr(tier1_result, "accel_result", None)
    if accel_result is not None:
        accel_meta = _save_epoch_result_payload(arrays, "epoch_accel", accel_result)

    gyro_meta = None
    gyro_result = getattr(tier1_result, "gyro_result", None)
    if gyro_result is not None:
        gyro_meta = _save_epoch_result_payload(arrays, "epoch_gyro", gyro_result)

    for signal_id, result in getattr(tier1_result, "generic_results", {}).items():
        prefix = _tier1_array_key("epoch_generic", signal_id, "result")
        meta_generic[signal_id] = _save_epoch_result_payload(arrays, prefix, result)

    config_used = getattr(tier1_result, "config_used", None)
    effective_config_hash = (
        str(config_hash or "")
        or str(getattr(tier1_result, "config_hash", "") or "")
        or (
            config_used.compute_hash()
            if config_used is not None and hasattr(config_used, "compute_hash")
            else ""
        )
    )
    config_payload = (
        config_used.to_dict()
        if config_used is not None and hasattr(config_used, "to_dict")
        else None
    )

    meta_envelope = {
        "schema_version": TIER1_RESULT_CACHE_SCHEMA_VERSION,
        "session_key": session_key,
        "file_hashes": file_hashes,
        "config_hash": effective_config_hash,
        "config_used": config_payload,
        "raw_inventory": _tier1_raw_inventory(raw_signals),
        "edits_digest": _tier1_edits_digest(edits),
        "quality_reports": meta_quality,
        "ecg_results": meta_ecg,
        "resp_results": meta_resp,
        "ppg_results": meta_ppg,
        "accel_result": accel_meta,
        "gyro_result": gyro_meta,
        "generic_results": meta_generic,
        "n_derived_signals": int(getattr(tier1_result, "n_derived_signals", 0) or 0),
        "warnings": list(getattr(tier1_result, "warnings", []) or []),
    }

    _write_array_cache(meta_path, arrays, meta_envelope)

    logger.info(
        "Saved Tier 1 result cache for '%s' (%d ECG, %d RESP, %d PPG)",
        session_key,
        len(meta_ecg),
        len(meta_resp),
        len(meta_ppg),
    )


def _load_required_tier1_array(npz: Any, key: str) -> Any:
    if key not in npz:
        raise KeyError(key)
    return npz[key].copy()


def _load_epoch_result_payload(npz: Any, prefix: str, info: dict[str, Any]) -> Any:
    from nova_services.tier1_model import EpochFeatureResult

    rms_per_axis: dict[str, Any] = {}
    for axis in info.get("rms_axes", []):
        rms_per_axis[axis] = _load_required_tier1_array(
            npz,
            f"{prefix}__rms_{axis}",
        )
    return EpochFeatureResult(
        source_label=str(info.get("source_label", "")),
        epoch_center_sec=_load_required_tier1_array(
            npz, f"{prefix}__epoch_center_sec",
        ),
        epoch_start_sec=_load_required_tier1_array(
            npz, f"{prefix}__epoch_start_sec",
        ),
        epoch_stop_sec=_load_required_tier1_array(
            npz, f"{prefix}__epoch_stop_sec",
        ),
        epoch_duration_sec=float(info.get("epoch_duration_sec", 0.0)),
        rms_per_axis=rms_per_axis,
        vector_magnitude=(
            _load_required_tier1_array(npz, f"{prefix}__vector_magnitude")
            if info.get("has_vector_magnitude")
            else None
        ),
        activity_counts=(
            _load_required_tier1_array(npz, f"{prefix}__activity_counts")
            if info.get("has_activity_counts")
            else None
        ),
        processing_params=dict(info.get("processing_params", {}) or {}),
    )


def load_tier1_result(
    session_key: str,
    file_hashes: dict[str, str],
    study_path: str | Path,
    *,
    raw_signals: dict[str, Any] | None = None,
    edits: dict[str, Any] | None = None,
    expected_config_hash: str | None = None,
) -> Any | None:
    """Load a validated Tier 1 result cache, or ``None`` if stale/missing."""

    import numpy as np
    from nova_research.tier1_config import Tier1Config
    from nova_services.tier1_model import (
        ECGDetectionResult,
        PPGDetectionResult,
        RespiratoryResult,
        SignalQualityReport,
    )
    from nova_services.tier1_orchestrator import Tier1Result

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.tier1.json"

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        logger.info("Tier 1 cache meta unavailable for '%s': %s", session_key, exc)
        return None

    if meta.get("schema_version", 0) != TIER1_RESULT_CACHE_SCHEMA_VERSION:
        logger.info("Tier 1 cache schema mismatch for '%s'", session_key)
        return None

    cached_hashes = meta.get("file_hashes", {})
    for file_type, expected_hash in file_hashes.items():
        cached_hash = cached_hashes.get(file_type, "")
        if cached_hash != expected_hash:
            logger.info(
                "Tier 1 cache hash mismatch for '%s' (%s): expected %s, got %s",
                session_key,
                file_type,
                expected_hash[:12],
                cached_hash[:12],
            )
            return None
    for file_type in cached_hashes:
        if file_type not in file_hashes:
            logger.info(
                "Tier 1 cache has extra file type '%s' for '%s'; invalidating",
                file_type,
                session_key,
            )
            return None

    expected_config_hash = str(expected_config_hash or "")
    if expected_config_hash and meta.get("config_hash", "") != expected_config_hash:
        logger.info("Tier 1 cache config mismatch for '%s'", session_key)
        return None

    if meta.get("raw_inventory") != _tier1_raw_inventory(raw_signals):
        logger.info("Tier 1 cache raw inventory mismatch for '%s'", session_key)
        return None

    if meta.get("edits_digest", "") != _tier1_edits_digest(edits):
        logger.info("Tier 1 cache manual edit digest mismatch for '%s'", session_key)
        return None

    try:
        npz = np.load(str(_generation_path(meta_path, meta)), allow_pickle=False)
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning("Tier 1 cache npz unavailable for '%s': %s", session_key, exc)
        return None

    try:
        quality_reports: dict[str, Any] = {}
        for signal_id, info in meta.get("quality_reports", {}).items():
            quality_reports[signal_id] = SignalQualityReport(
                signal_id=signal_id,
                snr_db=float(info.get("snr_db", float("nan"))),
                baseline_wander_amplitude=float(
                    info.get("baseline_wander_amplitude", float("nan")),
                ),
                saturation_fraction=float(
                    info.get("saturation_fraction", float("nan")),
                ),
                lead_off_detected=bool(info.get("lead_off_detected", False)),
                per_window_snr=_load_required_tier1_array(
                    npz,
                    _tier1_array_key(
                        "quality", signal_id, "per_window_snr",
                    ),
                ),
                per_window_quality=np.asarray(
                    _load_required_tier1_array(
                        npz,
                        _tier1_array_key(
                            "quality", signal_id, "per_window_quality",
                        ),
                    ),
                    dtype="U16",
                ),
                overall_quality=str(info.get("overall_quality", "bad")),
                warnings=list(info.get("warnings", []) or []),
            )

        result = Tier1Result(
            quality_reports=quality_reports,
            n_derived_signals=int(meta.get("n_derived_signals", 0) or 0),
            warnings=list(meta.get("warnings", []) or []),
            config_hash=str(meta.get("config_hash", "") or ""),
        )

        config_payload = meta.get("config_used")
        if isinstance(config_payload, dict):
            result.config_used = Tier1Config.from_dict(config_payload)

        for signal_id, info in meta.get("ecg_results", {}).items():
            quality = quality_reports[signal_id]
            result.ecg_results[signal_id] = ECGDetectionResult(
                signal_id=signal_id,
                r_peak_indices=_load_required_tier1_array(
                    npz, _tier1_array_key("ecg", signal_id, "r_peak_indices"),
                ),
                r_peak_times_sec=_load_required_tier1_array(
                    npz, _tier1_array_key("ecg", signal_id, "r_peak_times_sec"),
                ),
                ibi_ms=_load_required_tier1_array(
                    npz, _tier1_array_key("ecg", signal_id, "ibi_ms"),
                ),
                hr_bpm=_load_required_tier1_array(
                    npz, _tier1_array_key("ecg", signal_id, "hr_bpm"),
                ),
                beat_annotations=np.asarray(
                    _load_required_tier1_array(
                        npz,
                        _tier1_array_key("ecg", signal_id, "beat_annotations"),
                    ),
                    dtype="U1",
                ),
                quality_report=quality,
                processing_params=dict(info.get("processing_params", {}) or {}),
            )

        for signal_id, info in meta.get("resp_results", {}).items():
            quality = quality_reports[signal_id]
            optional = {
                field_name: _load_required_tier1_array(
                    npz,
                    _tier1_array_key("resp", signal_id, field_name),
                )
                for field_name in info.get("optional_fields", [])
            }
            cached_is_sigh = optional.get("is_sigh")
            cached_context = None
            if info.get("has_context_label"):
                cached_context = np.asarray(
                    _load_required_tier1_array(
                        npz,
                        _tier1_array_key("resp", signal_id, "breath_context_label"),
                    ),
                    dtype="U32",
                )
            result.resp_results[signal_id] = RespiratoryResult(
                signal_id=signal_id,
                breath_peak_indices=_load_required_tier1_array(
                    npz, _tier1_array_key("resp", signal_id, "breath_peak_indices"),
                ),
                breath_peak_times_sec=_load_required_tier1_array(
                    npz, _tier1_array_key("resp", signal_id, "breath_peak_times_sec"),
                ),
                breath_intervals_sec=_load_required_tier1_array(
                    npz, _tier1_array_key("resp", signal_id, "breath_intervals_sec"),
                ),
                breath_rate_bpm=_load_required_tier1_array(
                    npz, _tier1_array_key("resp", signal_id, "breath_rate_bpm"),
                ),
                breath_annotations=np.asarray(
                    _load_required_tier1_array(
                        npz,
                        _tier1_array_key("resp", signal_id, "breath_annotations"),
                    ),
                    dtype="U1",
                ),
                quality_report=quality,
                processing_params=dict(info.get("processing_params", {}) or {}),
                breath_amplitudes=optional.get("breath_amplitudes"),
                window_times_sec=optional.get("window_times_sec"),
                window_rr_fused_bpm=optional.get("window_rr_fused_bpm"),
                window_depth_rel=optional.get("window_depth_rel"),
                window_rvt=optional.get("window_rvt"),
                window_sqi=optional.get("window_sqi"),
                window_confidence=optional.get("window_confidence"),
                respbelt_summary_rr_bpm=float(
                    info.get("respbelt_summary_rr_bpm", float("nan")),
                ),
                respbelt_summary_depth_rel=float(
                    info.get("respbelt_summary_depth_rel", float("nan")),
                ),
                respbelt_summary_sqi=float(
                    info.get("respbelt_summary_sqi", float("nan")),
                ),
                respbelt_summary_n_sighs=int(
                    info.get("respbelt_summary_n_sighs", 0) or 0,
                ),
                respbelt_summary_sigh_rate_per_min=float(
                    info.get("respbelt_summary_sigh_rate_per_min", float("nan")),
                ),
                is_sigh=(
                    None if cached_is_sigh is None
                    else np.asarray(cached_is_sigh, dtype=bool)
                ),
                sigh_amplitude_ratios=optional.get("sigh_amplitude_ratios"),
                window_n_sighs=optional.get("window_n_sighs"),
                breath_insp_onset_sec=optional.get("breath_insp_onset_sec"),
                breath_trough_sec=optional.get("breath_trough_sec"),
                breath_sqi=optional.get("breath_sqi"),
                breath_rvt=optional.get("breath_rvt"),
                breath_context_label=cached_context,
            )

        for signal_id, info in meta.get("ppg_results", {}).items():
            quality = quality_reports[signal_id]
            result.ppg_results[signal_id] = PPGDetectionResult(
                signal_id=signal_id,
                pulse_peak_indices=_load_required_tier1_array(
                    npz, _tier1_array_key("ppg", signal_id, "pulse_peak_indices"),
                ),
                pulse_peak_times_sec=_load_required_tier1_array(
                    npz, _tier1_array_key("ppg", signal_id, "pulse_peak_times_sec"),
                ),
                ppi_ms=_load_required_tier1_array(
                    npz, _tier1_array_key("ppg", signal_id, "ppi_ms"),
                ),
                hr_bpm=_load_required_tier1_array(
                    npz, _tier1_array_key("ppg", signal_id, "hr_bpm"),
                ),
                beat_annotations=np.asarray(
                    _load_required_tier1_array(
                        npz,
                        _tier1_array_key("ppg", signal_id, "beat_annotations"),
                    ),
                    dtype="U1",
                ),
                quality_report=quality,
                processing_params=dict(info.get("processing_params", {}) or {}),
            )

        if isinstance(meta.get("accel_result"), dict):
            result.accel_result = _load_epoch_result_payload(
                npz, "epoch_accel", meta["accel_result"],
            )
        if isinstance(meta.get("gyro_result"), dict):
            result.gyro_result = _load_epoch_result_payload(
                npz, "epoch_gyro", meta["gyro_result"],
            )
        for signal_id, info in meta.get("generic_results", {}).items():
            prefix = _tier1_array_key("epoch_generic", signal_id, "result")
            result.generic_results[signal_id] = _load_epoch_result_payload(
                npz, prefix, info,
            )
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("Tier 1 cache for '%s' is corrupt: %s", session_key, exc)
        return None
    finally:
        npz.close()

    logger.info(
        "Loaded Tier 1 result cache for '%s' (%d ECG, %d RESP, %d PPG)",
        session_key,
        len(result.ecg_results),
        len(result.resp_results),
        len(result.ppg_results),
    )
    return result


PARSED_CACHE_SCHEMA_VERSION = 7
"""Schema version for the pre-parsed CSV cache (.parsed.npz).

Version history:
  1 — beat-level signals only (x_time_sec, y_original)
  2 — adds raw_signals (Tier 1 continuous: y_values, sampling_rate_hz,
      n_samples, optional x_time_sec, optional quality_mask)
  4 - retains beat missing-row masks and canonical imported units; earlier
      parsed caches are deliberately invalidated.
  5 - preserves CSV column identity, fixed-rate sample slots and marker text.
  6 - keeps duplicate imported channels distinct and corrects resistance index units.
  7 - preserves literal channel delimiters, checks all stored arrays and refreshes
      data after parser precision, mapping and clock corrections.
"""

# Source identity, channel headers and marker pairing are validated during
# NOVA parsing. Old data must pass through these checks again.
_FINAPRES_PARSE_VERSION = 3


def _has_finapres_source(sources) -> bool:
    from nova_research.sources.finapres import FILE_TYPE_TO_SOURCE_TAG

    return not set(FILE_TYPE_TO_SOURCE_TAG.values()).isdisjoint(sources)


def save_parsed_session(
    session_key: str,
    session_signals,  # SessionSignals
    metadata_lines: list,
    file_hashes: dict[str, str],
    study_path: str | Path,
    *,
    parse_config_hash: str | None = None,
) -> None:
    """Persist pre-parsed CSV data (raw signals) to disk for fast reload.

    Stores the original time axes and y_original arrays in compressed
    ``.npz`` format with a JSON sidecar containing metadata, session
    identity, and the SHA-256 hashes of the source CSV files for
    validation.
    """
    import numpy as np

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.parsed.json"

    arrays: dict[str, np.ndarray] = {}
    sig_manifest: dict[str, dict[str, Any]] = {}

    for sig_id, signal in session_signals.signals.items():
        safe_id = _signal_array_id(sig_id)
        arrays[f"{safe_id}__x_time_sec"] = signal.x_time_sec
        arrays[f"{safe_id}__y_original"] = signal.y_original
        if signal.structural_missing_mask is not None:
            arrays[f"{safe_id}__structural_missing_mask"] = np.asarray(
                signal.structural_missing_mask,
                dtype=bool,
            )
        sig_manifest[sig_id] = {
            "name": signal.name,
            "source": signal.source,
        }
        if signal.metadata:
            sig_manifest[sig_id]["metadata"] = signal.metadata

    # Persist Tier 1 raw signals (RawSignalSeries)
    raw_manifest: dict[str, dict[str, Any]] = {}
    for sig_id, raw_sig in (session_signals.raw_signals or {}).items():
        safe_id = _signal_array_id(sig_id)
        # np.array(..., copy=True) ensures memmap-backed arrays are
        # materialized into RAM before savez_compressed writes them.
        arrays[f"{safe_id}__raw_y_values"] = np.array(raw_sig.y_values)
        if raw_sig.x_time_sec is not None:
            arrays[f"{safe_id}__raw_x_time_sec"] = np.array(raw_sig.x_time_sec)
        if raw_sig.quality_mask is not None:
            arrays[f"{safe_id}__raw_quality_mask"] = np.array(raw_sig.quality_mask)
        raw_manifest[sig_id] = {
            "name": raw_sig.name,
            "source": raw_sig.source,
            "sampling_rate_hz": float(raw_sig.sampling_rate_hz),
            "n_samples": int(raw_sig.n_samples),
        }
        if raw_sig.metadata:
            raw_manifest[sig_id]["metadata"] = raw_sig.metadata

    if not arrays:
        return

    # Sidecar JSON
    # Serialise markers_df to a list of dicts for JSON storage
    markers_records = []
    if session_signals.markers_df is not None and not session_signals.markers_df.empty:
        markers_records = session_signals.markers_df.to_dict(orient="records")

    meta_envelope = {
        "schema_version": PARSED_CACHE_SCHEMA_VERSION,
        "session_key": session_key,
        "file_hashes": file_hashes,
        "parse_config_hash": str(parse_config_hash or ""),
        "array_keys": sorted(arrays),
        "signal_manifest": sig_manifest,
        "raw_signal_manifest": raw_manifest,
        "session_metadata": list(metadata_lines) if metadata_lines else [],
        "markers": markers_records,
        "segment_regions": session_signals.segment_regions or [],
        "metadata": session_signals.metadata or {},
    }
    if _has_finapres_source(entry["source"] for entry in sig_manifest.values()):
        meta_envelope["finapres_parse_version"] = _FINAPRES_PARSE_VERSION

    _write_array_cache(meta_path, arrays, meta_envelope)

    logger.info(
        "Saved parsed cache for '%s' (%d signals, %d raw)",
        session_key, len(sig_manifest), len(raw_manifest),
    )


def load_parsed_session(
    session_key: str,
    file_hashes: dict[str, str],
    study_path: str | Path,
    *,
    expected_parse_config_hash: str | None = None,
):
    """Load pre-parsed CSV data from disk, validating against source file hashes.

    Returns ``(SessionSignals, metadata_lines)`` if the cache is valid,
    or ``None`` if the cache is missing, corrupt, or stale (hash mismatch).
    """
    import numpy as np
    import pandas as pd
    from nova_services.signal_model import SignalSeries, SessionSignals

    cache_dir = get_cache_dir(study_path)
    base = _safe_filename(session_key)
    meta_path = cache_dir / f"{base}.parsed.json"

    # Load and validate sidecar (no separate existence check — avoids TOCTOU)
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        logger.warning("Parsed cache meta unavailable for '%s': %s", session_key, exc)
        return None

    if not isinstance(meta, dict) or meta.get("schema_version") != PARSED_CACHE_SCHEMA_VERSION:
        logger.info("Parsed cache schema mismatch for '%s'", session_key)
        return None
    if meta.get("session_key") != session_key or not all(
        isinstance(meta.get(key), dict)
        for key in ("signal_manifest", "raw_signal_manifest", "file_hashes")
    ) or not all(
        isinstance(entry, dict) and isinstance(entry.get("source"), str)
        for key in ("signal_manifest", "raw_signal_manifest")
        for entry in meta[key].values()
    ):
        logger.warning("Invalid parsed cache metadata for '%s'", session_key)
        return None

    if (
        meta.get("finapres_parse_version") != _FINAPRES_PARSE_VERSION
        and _has_finapres_source(
            entry.get("source") for entry in meta.get("signal_manifest", {}).values()
            if isinstance(entry, dict)
        )
    ):
        logger.info("Finapres headers and marker text require a fresh import for '%s'", session_key)
        return None

    expected_parse_config_hash = str(expected_parse_config_hash or "")
    if (
        expected_parse_config_hash
        and meta.get("parse_config_hash", "") != expected_parse_config_hash
    ):
        logger.info("Parsed cache import-mapping mismatch for '%s'", session_key)
        return None

    # Validate file hashes — every source CSV must match
    cached_hashes = meta.get("file_hashes", {})
    for file_type, expected_hash in file_hashes.items():
        cached_hash = cached_hashes.get(file_type, "")
        if cached_hash != expected_hash:
            logger.info(
                "Parsed cache hash mismatch for '%s' (%s): expected %s, got %s",
                session_key, file_type, expected_hash[:12], cached_hash[:12],
            )
            return None
    # Also reject if cached has file types not in current hashes (file removed)
    for file_type in cached_hashes:
        if file_type not in file_hashes:
            logger.info(
                "Parsed cache has extra file type '%s' for '%s'; invalidating",
                file_type, session_key,
            )
            return None

    # Load arrays
    try:
        npz = np.load(str(_generation_path(meta_path, meta)), allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        logger.warning("Parsed cache npz unavailable for '%s': %s", session_key, exc)
        return None
    if not isinstance(npz, np.lib.npyio.NpzFile):
        return None

    sig_manifest = meta.get("signal_manifest", {})
    signals: dict[str, SignalSeries] = {}
    raw_signals: dict[str, Any] = {}

    try:
        if sorted(npz.files) != meta.get("array_keys"):
            logger.warning("Incomplete parsed cache for '%s'. Reloading source.", session_key)
            return None
        for sig_id, info in sig_manifest.items():
            safe_id = _signal_array_id(sig_id)
            x_key = f"{safe_id}__x_time_sec"
            y_key = f"{safe_id}__y_original"
            structural_key = f"{safe_id}__structural_missing_mask"

            if x_key not in npz or y_key not in npz:
                logger.warning(
                    "Parsed cache for '%s' is missing arrays for signal "
                    "'%s' (expected keys: %s, %s).  This signal will be "
                    "re-parsed from CSV.  The cache file may be corrupted.",
                    session_key, sig_id, x_key, y_key,
                )
                return None

            sig_meta = info.get("metadata", {})
            if isinstance(sig_meta, str):
                sig_meta = {}

            signals[sig_id] = SignalSeries(
                signal_id=sig_id,
                name=info["name"],
                source=info["source"],
                x_time_sec=npz[x_key].copy(),
                y_original=npz[y_key].copy(),
                structural_missing_mask=(
                    npz[structural_key].copy()
                    if structural_key in npz
                    else None
                ),
                metadata=sig_meta,
            )

        # Reconstruct Tier 1 raw signals
        from nova_services.tier1_model import RawSignalSeries
        raw_manifest = meta.get("raw_signal_manifest", {})
        if (
            len(sig_manifest) != sum(k.endswith("__y_original") for k in npz.files)
            or len(raw_manifest) != sum(k.endswith("__raw_y_values") for k in npz.files)
        ):
            logger.warning("Incomplete parsed channel list for '%s'", session_key)
            return None

        for sig_id, info in raw_manifest.items():
            safe_id = _signal_array_id(sig_id)
            y_key = f"{safe_id}__raw_y_values"

            if y_key not in npz:
                logger.warning(
                    "Parsed cache for '%s' is missing raw array for signal "
                    "'%s' (expected key: %s).  The cache file may be corrupted.",
                    session_key, sig_id, y_key,
                )
                return None

            x_key = f"{safe_id}__raw_x_time_sec"
            qm_key = f"{safe_id}__raw_quality_mask"

            raw_meta = info.get("metadata", {})
            if isinstance(raw_meta, str):
                raw_meta = {}

            raw_signals[sig_id] = RawSignalSeries(
                signal_id=sig_id,
                name=info["name"],
                source=info["source"],
                sampling_rate_hz=float(info["sampling_rate_hz"]),
                n_samples=int(info["n_samples"]),
                y_values=npz[y_key].copy(),
                x_time_sec=npz[x_key].copy() if x_key in npz else None,
                quality_mask=npz[qm_key].copy() if qm_key in npz else None,
                metadata=raw_meta,
            )
    except (KeyError, TypeError, ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        logger.warning("Corrupt parsed cache for '%s': %s", session_key, exc)
        return None
    finally:
        npz.close()

    # Reconstruct markers DataFrame
    markers_records = meta.get("markers", [])
    if markers_records:
        markers_df = pd.DataFrame(markers_records)
    else:
        markers_df = pd.DataFrame(columns=["Time(sec)", "Label"])

    has_usable_beat = any(
        len(signal.y_original) > 0
        and bool(np.any(np.isfinite(signal.y_original)))
        for signal in signals.values()
    )
    has_usable_raw = any(
        signal.n_samples > 0
        and bool(np.any(np.isfinite(np.asarray(signal.y_values))))
        for signal in raw_signals.values()
    )
    if not has_usable_beat and not has_usable_raw:
        logger.warning(
            "Parsed cache for '%s' has no usable signals; treating as corrupt",
            session_key,
        )
        return None

    session_signals = SessionSignals(
        session_key=session_key,
        signals=signals,
        session_metadata=meta.get("session_metadata", []),
        markers_df=markers_df,
        segment_regions=meta.get("segment_regions", []),
        metadata=meta.get("metadata", {}),
        raw_signals=raw_signals,
    )
    from nova_services.io_service import record_session_ingest_provenance

    record_session_ingest_provenance(
        session_signals,
        scope=session_key,
    )
    setattr(session_signals, "_nova_source_hashes", dict(file_hashes))

    metadata_lines = meta.get("session_metadata", [])
    logger.info(
        "Loaded parsed cache for '%s' (%d signals, %d raw)",
        session_key, len(signals), len(raw_signals),
    )
    return (session_signals, metadata_lines)


def json_default(obj: Any) -> Any:
    """JSON serialisation fallback for numpy types and other non-standard objects."""
    import numpy as np

    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        if isinstance(obj, np.memmap):
            raise TypeError(
                f"Refusing to JSON-serialize a memmap array "
                f"(shape={obj.shape}, dtype={obj.dtype}).  "
                f"Memmap-backed raw signals should not be passed to "
                f"JSON serialization — use the binary cache instead."
            )
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
