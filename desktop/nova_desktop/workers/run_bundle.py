"""
Run bundle creation for export auditing and reproducibility.

A run bundle is a timestamped directory containing all configuration,
input/output manifests, verification snapshots, and logs from one
export operation.

Directory naming::

    <saved_csv_stem>_run_bundle_<YYYYMMDDTHHMMSSZ>

If the directory already exists, numeric suffixes are appended.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def create_run_bundle(
    base_path: str | Path,
    *,
    publish_parent: Path | None = None,
    resolved_config: dict[str, Any] | None = None,
    verification_snapshot: dict[str, Any] | None = None,
    review_artifacts_manifest: dict[str, Any] | None = None,
    input_manifest: dict[str, Any] | None = None,
    output_manifest: dict[str, Any] | None = None,
    override_map: dict[str, Any] | None = None,
    qc_report: dict[str, Any] | None = None,
    logs: dict[str, Any] | None = None,
    export_report: dict[str, Any] | None = None,
    session_scope: list[str] | None = None,
    scope_label: str | None = None,
) -> str:
    """Create a run bundle directory with all export artifacts.

    Parameters
    ----------
    base_path : str | Path
        Path to the primary export CSV (used for naming).

    Returns
    -------
    str
        Path to the created bundle directory.

    Raises
    ------
    RuntimeError
        If the bundle directory or any file within it cannot be created.
    """
    base = Path(base_path)
    now_utc = datetime.now(timezone.utc)
    timestamp = now_utc.strftime("%Y%m%dT%H%M%SZ")

    bundle_name = f"{base.stem}_run_bundle_{timestamp}"
    bundle_dir = base.parent / bundle_name

    # A staged export must also preserve runs already in the final folder.
    counter = 2
    while bundle_dir.exists() or (
        publish_parent is not None and (publish_parent / bundle_dir.name).exists()
    ):
        bundle_dir = base.parent / f"{bundle_name}_{counter}"
        counter += 1

    try:
        bundle_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise RuntimeError(
            f"Failed to create run bundle directory '{bundle_dir}': {exc}"
        ) from exc

    written_refs: dict[str, str] = {}

    # Write each JSON payload
    payloads = {
        "resolved_config.json": resolved_config,
        "verification_snapshot.json": verification_snapshot,
        "review_artifacts_manifest.json": review_artifacts_manifest,
        "input_manifest.json": input_manifest,
        "output_manifest.json": output_manifest,
        "override_map.json": override_map,
        "qc_report.json": qc_report,
        "logs.json": logs,
        "export_report.json": export_report,
    }

    for filename, data in payloads.items():
        if data is None:
            continue  # Skip payloads that were not provided
        filepath = bundle_dir / filename
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str, ensure_ascii=False)
            written_refs[filename] = str(filepath)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to write run bundle file '{filename}': {exc}"
            ) from exc

    # Build and write run_bundle_manifest.json
    manifest = _build_bundle_manifest(
        bundle_dir=bundle_dir,
        timestamp_utc=now_utc,
        session_scope=session_scope or [],
        scope_label=scope_label,
        refs=written_refs,
        base_csv=str(base),
    )

    manifest_path = bundle_dir / "run_bundle_manifest.json"
    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str, ensure_ascii=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to write run_bundle_manifest.json: {exc}"
        ) from exc

    logger.info("Created run bundle: %s", bundle_dir)
    return str(bundle_dir)


def _build_bundle_manifest(
    bundle_dir: Path,
    timestamp_utc: datetime,
    session_scope: list[str],
    scope_label: str | None,
    refs: dict[str, str],
    base_csv: str,
) -> dict[str, Any]:
    """Build the run_bundle_manifest.json payload."""
    from nova_research.segment_reports.schema import SCHEMA_VERSION

    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_type": "nova_study_export_run_bundle",
        "generated_at_utc": timestamp_utc.isoformat(),
        "bundle_root": str(bundle_dir),
        "session_scope": session_scope,
        "scope_label": str(scope_label or "").strip() or None,
        "hash_links": {},
        "external_refs": {
            "primary_csv": base_csv,
        },
        "refs": refs,
    }


def build_input_manifest(
    session_entries: list[dict[str, Any]],
    *,
    session_scope: list[str] | None = None,
    scope_label: str | None = None,
) -> dict[str, Any]:
    """Build the input_manifest.json payload.

    Parameters
    ----------
    session_entries : list[dict]
        Per-session entry dicts with session metadata and file records.
    """
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sessions": session_entries,
        "session_count": len(session_entries),
        "session_scope": list(session_scope or []),
        "scope_label": str(scope_label or "").strip() or None,
    }


def build_output_manifest(
    artifacts: list[dict[str, Any]],
    *,
    session_scope: list[str] | None = None,
    scope_label: str | None = None,
) -> dict[str, Any]:
    """Build the output_manifest.json payload.

    Parameters
    ----------
    artifacts : list[dict]
        Per-artifact entries with label, format, path, exists, sha256.
    """
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": artifacts,
        "artifact_count": len(artifacts),
        "session_scope": list(session_scope or []),
        "scope_label": str(scope_label or "").strip() or None,
    }


def compute_file_sha256(filepath: str | Path) -> str:
    """Compute SHA-256 hash of a file.

    Raises
    ------
    OSError
        If the file cannot be read.
    """
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()
