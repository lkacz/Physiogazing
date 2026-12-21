"""
ExportWorker — wide-row DataFrame build and multi-format file export.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from nova_research.config import QCConfig
from nova_services.export_service import (
    _build_unique_alias_map,
    _replace_with_retry,
    build_enhanced_export_manifest,
    build_export_validation_report,
    build_segment_review_withholding_issues,
    build_wide_format_row,
    build_wide_format_row_with_raw,
    compute_serialized_export_rows_data_hash,
    export_csv,
    export_long_rows,
    export_long_rows_html,
    export_long_rows_markdown,
    export_xlsx,
    export_sav,
    export_html,
    export_markdown,
    format_export_issue,
    _filter_segment_results,
    _filter_segment_results_by_segment_review,
    long_rows_have_export_metrics,
    long_rows_to_dataframe,
    normalise_export_gate,
    normalise_export_issue_list,
    read_tabular_export_rows,
    record_export_logical_rows,
    segment_results_to_long_rows,
    validate_heterogeneous_segment_results,
    verify_export_signal_provenance,
    write_blocked_export_artifacts,
    wide_row_has_export_metrics,
    write_issue_export_artifacts,
    write_export_manifest,
)
from nova_services.segments import HeterogeneousSegmentResult, SegmentConfig, SegmentDef
from nova_services.segment_processing_scope import (
    build_segment_processing_scope_payload,
    processing_scope_payload_from_results,
)
from nova_services.segment_review import effective_segment_signal_status
from nova_services.signal_model import SignalSeries
from nova_desktop.workers.run_bundle import (
    build_input_manifest,
    build_output_manifest,
    compute_file_sha256,
    create_run_bundle,
)

from nova_desktop.workers.base_worker import BaseWorker
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)


class ExportWorker(BaseWorker):
    """Background worker for building and writing export file(s).

    Supports exporting to multiple formats in a single run.

    Parameters
    ----------
    segment_results : list[HeterogeneousSegmentResult]
        Computed segment statistics.
    session_identity : dict
        Session identity metadata (participant, date, etc.).
    export_options : dict
        Export settings returned by :class:`ExportDialog`.
        Must contain ``"formats"`` (list of format keys) and ``"path"``.
        May contain ``"export_parameters"`` — a set of parameter keys
        to include (``None`` means include all).
    signals : dict[str, SignalSeries]
        All signals in the session (used for lineage mapping).
    segment_defs : list[SegmentDef] | None
        Segment definitions (required when *include_raw_features* is True
        so that statistics can be recomputed on original data).
    qc_beat_masks : dict[str, Any] | None
        Optional active-session QC masks for comparison PNG generation.

    Returns (via result signal)
    ---------------------------
    dict
        ``{"paths": [...], "manifest_path": str|None, "row_count": int,
        "data_hash": str|None, "warnings": list[str]}``.
    """

    #: Set once the export transaction has been published.  After that
    #: point the artifacts are on disk and there is nothing left to cancel.
    _result_is_committed: bool = False

    def isInterruptionRequested(self) -> bool:  # noqa: N802 (Qt naming)
        """Report no pending interruption once the export is committed.

        ``BaseWorker.run`` discards the payload and emits ``cancelled``
        while an interruption is pending.  Once the transaction has been
        published, reporting "Cancelled" would hide a completed export:
        no summary dialog, no data hash, no stage transition — while the
        previous export on disk has already been replaced.
        """
        if self._result_is_committed:
            return False
        return super().isInterruptionRequested()

    def __init__(
        self,
        segment_results: List[HeterogeneousSegmentResult],
        session_identity: Dict[str, Any],
        export_options: Dict[str, Any],
        signals: Optional[Dict[str, SignalSeries]] = None,
        signal_review: Optional[Dict[str, str]] = None,
        segment_signal_review: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
        segment_defs: Optional[List[SegmentDef]] = None,
        qc_beat_masks: Optional[Dict[str, Any]] = None,
        detection_profile_info: Optional[Dict[str, Dict[str, Any]]] = None,
        analysis_settings_snapshot: Optional[Dict[str, Any]] = None,
        qc_config: Optional[QCConfig] = None,
        segment_config: Optional[SegmentConfig] = None,
        segment_source_config: Any = None,
        user_exclusion_regions: Optional[List[Any] | Dict[str, List[Any]]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if segment_config is None:
            raise ValueError(
                "ExportWorker requires an explicit SegmentConfig. "
                "Silent fallback to defaults is not allowed."
            )
        self._results = list(segment_results) if segment_results else []
        self._identity = dict(session_identity) if session_identity else {}
        self._options = dict(export_options) if export_options else {}
        self._signals = signals or {}  # SignalSeries already copied via readonly_copy
        if self._signals:
            self._results = _filter_segment_results(
                self._results,
                set(self._signals),
            )
        self._signal_review = dict(signal_review) if signal_review else None
        self._segment_signal_review = (
            dict(segment_signal_review) if segment_signal_review else None
        )
        self._segment_defs = list(segment_defs) if segment_defs else []
        self._qc_beat_masks = dict(qc_beat_masks) if qc_beat_masks else {}
        self._detection_profile_info = dict(detection_profile_info) if detection_profile_info else None
        self._analysis_settings_snapshot = dict(analysis_settings_snapshot or {})
        self._qc_config = copy.deepcopy(qc_config)
        self._segment_config = copy.deepcopy(segment_config)
        self._segment_source_config = copy.deepcopy(segment_source_config)
        if isinstance(user_exclusion_regions, dict):
            self._user_exclusion_regions = {
                str(key): list(value)
                for key, value in user_exclusion_regions.items()
            }
        else:
            self._user_exclusion_regions = (
                list(user_exclusion_regions) if user_exclusion_regions else None
            )

    def _effective_analysis_settings_snapshot(self) -> Dict[str, Any]:
        """Return the exact settings snapshot that should be hashed/exported."""
        snapshot_override = getattr(self, "_analysis_settings_snapshot", {})
        if snapshot_override:
            snapshot = dict(snapshot_override)
            resolved_scope = ExportWorker._build_segment_processing_scope_artifact(
                self
            )
            if resolved_scope.get("active"):
                # Computed-result provenance is authoritative.  A caller may
                # have built its settings snapshot before local results were
                # refreshed; retaining that stale informational payload would
                # mislabel the numeric export.
                snapshot["segment_processing_scope"] = resolved_scope
            else:
                snapshot.setdefault("segment_processing_scope", resolved_scope)
            return snapshot
        snapshot: Dict[str, Any] = {
            "detection_profiles": dict(getattr(self, "_detection_profile_info", {}) or {}),
            "segment_config": self._segment_config.to_dict(),
            "segment_signal_reviews": ExportWorker._filtered_segment_signal_review(self),
            "segment_processing_scope": (
                ExportWorker._build_segment_processing_scope_artifact(self)
            ),
        }
        qc_config = getattr(self, "_qc_config", None)
        if qc_config is not None:
            snapshot["qc_config"] = qc_config.to_dict()
        return snapshot

    @staticmethod
    def _transaction_remap(value: Any, stage_root: Path, target_parent: Path) -> Any:
        if isinstance(value, str):
            return value.replace(str(stage_root), str(target_parent)).replace(
                stage_root.as_posix(),
                target_parent.as_posix(),
            )
        if isinstance(value, list):
            return [
                ExportWorker._transaction_remap(item, stage_root, target_parent)
                for item in value
            ]
        if isinstance(value, dict):
            return {
                ExportWorker._transaction_remap(key, stage_root, target_parent):
                ExportWorker._transaction_remap(item, stage_root, target_parent)
                for key, item in value.items()
            }
        return value

    @staticmethod
    def _rewrite_transaction_json_paths(
        stage_root: Path,
        target_parent: Path,
    ) -> None:
        for path in stage_root.rglob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rewritten = ExportWorker._transaction_remap(
                payload,
                stage_root,
                target_parent,
            )
            if rewritten != payload:
                path.write_text(
                    json.dumps(
                        rewritten,
                        indent=2,
                        default=str,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
        from nova_services.bids_export import _refresh_staged_manifest_hashes

        _refresh_staged_manifest_hashes(stage_root, target_parent)

    @staticmethod
    def _publish_transaction_entries(
        stage_root: Path,
        target_parent: Path,
    ) -> None:
        """Publish every top-level staged artifact with full rollback."""
        entries = sorted(stage_root.iterdir(), key=lambda item: item.name)
        if not entries:
            raise RuntimeError("Export transaction produced no artifacts.")
        transaction_root = Path(tempfile.mkdtemp(
            prefix=".nova-export-publish-",
            dir=str(target_parent),
        ))
        backup_root = transaction_root / "previous"
        backup_root.mkdir()
        published: list[Path] = []
        backed_up: list[tuple[Path, Path]] = []
        preserve_backup = False
        try:
            for entry in entries:
                destination = target_parent / entry.name
                if destination.exists():
                    backup = backup_root / entry.name
                    _replace_with_retry(destination, backup)
                    backed_up.append((backup, destination))
            for entry in entries:
                destination = target_parent / entry.name
                _replace_with_retry(entry, destination)
                published.append(destination)
        except BaseException:
            for destination in reversed(published):
                if destination.is_dir():
                    shutil.rmtree(destination, ignore_errors=True)
                else:
                    try:
                        destination.unlink()
                    except OSError:
                        pass
            for backup, destination in reversed(backed_up):
                if backup.exists():
                    try:
                        _replace_with_retry(backup, destination)
                    except OSError:
                        preserve_backup = True
                        logger.exception("Could not restore export backup %s", backup)
            if preserve_backup:
                raise RuntimeError(
                    f"Export failed. Some previous files could not be restored. "
                    f"Recover them from {backup_root}."
                )
            raise
        finally:
            if not preserve_backup:
                shutil.rmtree(transaction_root, ignore_errors=True)

    def _seed_transaction_existing_formats(
        self,
        original_base: Path,
        staged_base: Path,
    ) -> None:
        options = ExportWorker._filtered_export_options(self)
        formats = list(
            options.get("write_formats", options.get("formats", [])) or []
        )
        ext_map = {
            "csv": ".csv",
            "long_csv": "_long.csv",
            "xlsx": ".xlsx",
            "sav": ".sav",
            "html": ".html",
            "markdown": ".md",
        }
        for fmt in formats:
            if fmt not in ext_map:
                continue
            source = ExportWorker._resolve_output_path(
                original_base,
                fmt,
                ext_map,
            )
            destination = ExportWorker._resolve_output_path(
                staged_base,
                fmt,
                ext_map,
            )
            if source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

    def _write_transaction_failure_report(
        self,
        original_base: Path,
        result: dict[str, Any],
    ) -> str:
        report = original_base.parent / (
            f"{original_base.stem}__FAILED_EXPORT_REPORT.json"
        )
        fd, temporary = tempfile.mkstemp(
            prefix=f".{report.name}.",
            suffix=".tmp",
            dir=str(report.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(
                    {"published": False, "target": str(original_base), "result": result},
                    handle,
                    indent=2,
                    default=str,
                    ensure_ascii=False,
                )
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, report)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return str(report)

    def do_work(self) -> Any:
        """Execute the complete artifact set in a private transaction."""
        raw_path = self._options.get("path")
        if not raw_path:
            return self._do_work_in_place()
        original_base = Path(raw_path).expanduser().resolve()
        original_base.parent.mkdir(parents=True, exist_ok=True)
        stage_root = Path(tempfile.mkdtemp(
            prefix=f".{original_base.stem}.export-stage-",
            dir=str(original_base.parent),
        ))
        staged_base = stage_root / original_base.name
        previous_path = self._options.get("path")
        try:
            self._seed_transaction_existing_formats(original_base, staged_base)
            self._options["path"] = str(staged_base)
            result = self._do_work_in_place(publish_parent=original_base.parent)
        except BaseException:
            self._options["path"] = previous_path
            shutil.rmtree(stage_root, ignore_errors=True)
            raise
        finally:
            self._options["path"] = previous_path

        remapped = ExportWorker._transaction_remap(
            result,
            stage_root,
            original_base.parent,
        )
        diagnostic_only = bool(
            result.get("issue_only_report") or result.get("blocked")
        )
        if diagnostic_only:
            staged_diagnostics = [
                Path(path)
                for path in (result.get("paths") or [])
            ]
            complete = bool(staged_diagnostics) and all(
                path.is_file() and path.stat().st_size > 0
                for path in staged_diagnostics
            )
            remapped["analytical_artifacts_published"] = False
        else:
            complete = bool(result.get("success"))
            complete = complete and int(
                result.get("non_written_format_count", 0) or 0
            ) == 0
            complete = complete and bool(result.get("manifest_path"))
            complete = complete and bool(result.get("bundle_path"))
        if complete and not diagnostic_only:
            try:
                from nova_services.workflow_actions import (
                    inspect_written_export_artifacts,
                )

                inspected = inspect_written_export_artifacts(
                    str(stage_root),
                    allowed_roots=[str(stage_root)],
                )
                if not inspected.success:
                    complete = False
                    remapped.setdefault("issues", []).append({
                        "severity": "error",
                        "category": "artifact_integrity",
                        "artifact": "transaction",
                        "message": (
                            "Staged artifact integrity verification failed: "
                            + "; ".join(inspected.issues)
                        ),
                    })
            except Exception as exc:
                complete = False
                remapped.setdefault("issues", []).append({
                    "severity": "error",
                    "category": "artifact_integrity",
                    "artifact": "transaction",
                    "message": f"Staged artifact verification failed: {exc}",
                })

        if not complete:
            remapped["success"] = False
            remapped["published"] = False
            if not remapped.get("error"):
                remapped["error"] = (
                    "Export transaction was not published because the full "
                    "requested artifact set did not verify successfully."
                )
            remapped["paths"] = []
            remapped["manifest_path"] = None
            remapped["bundle_path"] = None
            remapped["failure_report_path"] = (
                self._write_transaction_failure_report(original_base, remapped)
            )
            shutil.rmtree(stage_root, ignore_errors=True)
            return remapped

        try:
            # Last point at which cancelling is still free: nothing has been
            # moved out of the staging directory yet.
            self.check_cancelled()
            ExportWorker._rewrite_transaction_json_paths(
                stage_root,
                original_base.parent,
            )
            ExportWorker._publish_transaction_entries(
                stage_root,
                original_base.parent,
            )
        except BaseException:
            shutil.rmtree(stage_root, ignore_errors=True)
            raise
        remapped["published"] = True
        # Past the commit point: the artifacts have replaced the target
        # files, so the run must report its result even if Cancel was
        # pressed while the transaction was being published.
        self._result_is_committed = True
        shutil.rmtree(stage_root, ignore_errors=True)
        return remapped

    def _do_work_in_place(self, *, publish_parent: Path | None = None) -> Any:
        resolved_export_options = ExportWorker._filtered_export_options(self)
        diag.event("worker.export.started", {
            "formats": list(resolved_export_options.get("write_formats") or resolved_export_options.get("formats") or []),
            "n_signals": len(self._signals),
            "n_segments": len(self._results),
        })
        filtered_signal_review = ExportWorker._filtered_signal_review(self)
        filtered_segment_signal_review = ExportWorker._filtered_segment_signal_review(self)
        requested_formats: List[str] = list(
            resolved_export_options.get(
                "requested_formats",
                resolved_export_options.get("formats", []),
            )
        )
        write_formats: List[str] = list(
            resolved_export_options.get(
                "write_formats",
                resolved_export_options.get("formats", []),
            )
        )

        base_path = Path(resolved_export_options["path"])
        precision: Optional[int]
        raw_precision = resolved_export_options.get("float_precision")
        if raw_precision in (None, "", "per_metric"):
            precision = None
        else:
            precision = int(raw_precision)
        export_params: Optional[Set[str]] = resolved_export_options.get("export_parameters")
        signal_export_params: Optional[Dict] = resolved_export_options.get(
            "export_signal_parameters",
        )
        delimiter: str = resolved_export_options.get("delimiter", ",")
        include_raw: bool = bool(resolved_export_options.get("include_raw_features", False))
        generate_comparison: bool = bool(
            resolved_export_options.get("generate_comparison_pngs", False)
        )
        session_key = str(self._identity.get("session_key", "") or "")
        issue_entries = normalise_export_issue_list(
            resolved_export_options.get("validation_issues", [])
        )
        validation_warnings = [
            str(item).strip()
            for item in resolved_export_options.get("validation_warnings", [])
            if str(item).strip()
        ]
        if not validation_warnings and issue_entries:
            validation_warnings = [
                line for line in (format_export_issue(issue) for issue in issue_entries) if line
            ]

        row_format = str(resolved_export_options.get("row_format", "") or "").strip().lower()
        if row_format not in {"wide", "long"}:
            row_format = "wide"
        wants_long_rows = row_format == "long" or "long_csv" in requested_formats
        needs_row = row_format == "wide" and bool(
            {"csv", "xlsx", "sav", "html", "markdown"} & set(requested_formats)
        )
        explicit_save_mode = (
            str(resolved_export_options.get("export_issue_mode")).strip()
            if "export_issue_mode" in resolved_export_options
            and resolved_export_options.get("export_issue_mode") is not None
            else None
        )
        raw_prepared_payload = resolved_export_options.get("prepared_export_payload")
        if raw_prepared_payload is None:
            prepared_payload: Dict[str, Any] = {}
        elif isinstance(raw_prepared_payload, dict):
            prepared_payload = dict(raw_prepared_payload)
        else:
            raise ValueError(
                "prepared_export_payload must be a dict when provided; got "
                f"{type(raw_prepared_payload).__name__}."
            )
        prepared_spreadsheet_safe_wide_frame = prepared_payload.get(
            "spreadsheet_safe_wide_frame",
        )
        total_steps = len(write_formats) + 1 + (1 if needs_row or wants_long_rows else 0) + (1 if generate_comparison else 0)
        step = 0

        initial_export_gate = normalise_export_gate(
            resolved_export_options.get("export_gate"),
        )
        if not bool(initial_export_gate.get("blocked")):
            verify_export_signal_provenance(self._signals)

        # All wide tables and reports share the previewed row.
        row = prepared_payload.get("row") if needs_row else None
        if row is not None and not isinstance(row, dict):
            raise ValueError(
                "prepared_export_payload['row'] must be a dict when provided; "
                f"got {type(row).__name__}."
            )
        if needs_row:
            if row is None:
                self.progress.emit(step, total_steps, "Building wide-format row...")
                if include_raw:
                    row = build_wide_format_row_with_raw(
                        self._results, self._identity, self._signals,
                        segment_defs=self._segment_defs,
                        config=self._segment_config,
                        export_parameters=export_params,
                        signal_review=filtered_signal_review,
                        segment_signal_review=filtered_segment_signal_review,
                        signal_export_parameters=signal_export_params,
                        detection_profile_info=self._detection_profile_info,
                        segment_source_config=self._segment_source_config,
                        user_exclusion_regions=self._user_exclusion_regions,
                    )
                else:
                    row = build_wide_format_row(
                        self._results, self._identity, self._signals,
                        export_parameters=export_params,
                        signal_review=filtered_signal_review,
                        segment_signal_review=filtered_segment_signal_review,
                        signal_export_parameters=signal_export_params,
                        detection_profile_info=self._detection_profile_info,
                        segment_source_config=self._segment_source_config,
                    )
        step += 1
        raw_long_signal_prefixes = prepared_payload.get("long_signal_prefixes")
        if raw_long_signal_prefixes is None:
            long_signal_prefixes: List[str] = []
        elif isinstance(raw_long_signal_prefixes, (list, tuple)):
            long_signal_prefixes = []
            for index, item in enumerate(raw_long_signal_prefixes):
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(
                        "prepared_export_payload['long_signal_prefixes'] must "
                        f"contain non-blank strings; item {index} is "
                        f"{item!r}."
                    )
                long_signal_prefixes.append(item)
        else:
            raise ValueError(
                "prepared_export_payload['long_signal_prefixes'] must be a "
                f"list of strings when provided; got "
                f"{type(raw_long_signal_prefixes).__name__}."
            )
        signal_aliases = _build_unique_alias_map(self._signals, self._results)
        if not long_signal_prefixes:
            long_signal_prefixes = list(signal_aliases.values())
        raw_long_rows = prepared_payload.get("long_rows")
        if raw_long_rows is None:
            long_rows_payload: List[Dict[str, Any]] = []
        elif isinstance(raw_long_rows, list):
            long_rows_payload = []
            for index, item in enumerate(raw_long_rows):
                if not isinstance(item, dict):
                    raise ValueError(
                        "prepared_export_payload['long_rows'] must contain "
                        f"dict rows; item {index} has type "
                        f"{type(item).__name__}."
                    )
                long_rows_payload.append(dict(item))
        else:
            raise ValueError(
                "prepared_export_payload['long_rows'] must be a list of dicts "
                f"when provided; got {type(raw_long_rows).__name__}."
            )
        if wants_long_rows:
            if not long_rows_payload:
                self.progress.emit(step, total_steps, "Building long-format rows...")
                _src_delays = (
                    dict(self._segment_source_config.source_delays)
                    if self._segment_source_config is not None
                    and getattr(self._segment_source_config, "source_delays", None)
                    else None
                )
                long_rows_payload = segment_results_to_long_rows(
                    self._results,
                    long_signal_prefixes,
                    float_precision=precision,
                    signal_aliases=signal_aliases,
                    session_identity=self._identity,
                    source_delays=_src_delays,
                    signal_review=filtered_signal_review,
                    segment_signal_review=filtered_segment_signal_review,
                    raw_feature_signals=self._signals if include_raw else None,
                    raw_config=self._segment_config if include_raw else None,
                    export_parameters=export_params,
                    signal_export_parameters=(
                        signal_export_params
                        if isinstance(signal_export_params, dict)
                        else None
                    ),
                )
        long_rows_frame = None
        if wants_long_rows and long_rows_payload:
            long_rows_frame = long_rows_to_dataframe(
                long_rows_payload,
                precision=precision,
                spreadsheet_safe=True,
            )

        ext_map = {
            "csv": ".csv", "long_csv": "_long.csv",
            "xlsx": ".xlsx", "sav": ".sav",
            "html": ".html", "markdown": ".md",
        }
        unknown_formats = [fmt for fmt in requested_formats if fmt not in ext_map]
        if unknown_formats:
            raise ValueError(f"Unknown export format: {unknown_formats[0]}")
        if needs_row and row is None:
            raise ValueError("No data to export (row is empty).")

        report_only_formats = {"html", "markdown"}
        wants_report_formats = (
            row_format == "wide" and bool(report_only_formats & set(requested_formats))
        )
        report_results_payload: List[HeterogeneousSegmentResult] = []
        if wants_report_formats:
            report_results_payload = _filter_segment_results_by_segment_review(
                self._results,
                filtered_segment_signal_review,
                signal_review=filtered_signal_review,
            )
            report_results_payload = validate_heterogeneous_segment_results(
                report_results_payload,
                context="Current session report export",
            )

        written: List[str] = []
        warnings: List[str] = list(validation_warnings)
        issues: List[Dict[str, Any]] = list(issue_entries)
        segment_review_issues = build_segment_review_withholding_issues(
            self._results,
            self._signals,
            signal_review=filtered_signal_review,
            segment_signal_review=filtered_segment_signal_review,
            session_key=session_key,
            recording_id=str(resolved_export_options.get("recording_id", "") or ""),
            export_parameters=export_params,
            signal_export_parameters=(
                signal_export_params if isinstance(signal_export_params, dict) else None
            ),
            requested_formats=requested_formats,
            include_raw_features=include_raw,
            long_signal_prefixes=long_signal_prefixes if wants_long_rows else None,
            row_format=row_format,
        )
        existing_segment_issue_keys = {
            (
                issue.get("category"),
                issue.get("segment_id"),
                issue.get("signal_id"),
                issue.get("status"),
            ): index
            for index, issue in enumerate(issues)
        }
        for issue in segment_review_issues:
            issue_key = (
                issue.get("category"),
                issue.get("segment_id"),
                issue.get("signal_id"),
                issue.get("status"),
            )
            existing_index = existing_segment_issue_keys.get(issue_key)
            if existing_index is None:
                issues.append(issue)
                existing_segment_issue_keys[issue_key] = len(issues) - 1
            else:
                enriched = dict(issues[existing_index])
                enriched.update(issue)
                issues[existing_index] = enriched
        for issue in segment_review_issues:
            warning_line = format_export_issue(issue)
            if warning_line and warning_line not in warnings:
                warnings.append(warning_line)
        has_valid_wide = wide_row_has_export_metrics(row)
        has_valid_long = long_rows_have_export_metrics(long_rows_payload)
        has_valid_data = has_valid_wide or has_valid_long
        issue_mode = str(
            resolved_export_options.get("export_issue_mode", "save_data") or "save_data"
        ).strip().lower()
        if issue_mode not in {"save_data", "save_issue_report_only", "include_issue_row"}:
            raise ValueError(
                "Unsupported export_issue_mode: "
                f"{resolved_export_options.get('export_issue_mode')!r}"
            )
        export_gate = normalise_export_gate(resolved_export_options.get("export_gate"))
        gate_blocked = bool(export_gate.get("blocked"))
        blocking_errors = list(export_gate.get("blocking_errors", []))
        if not has_valid_data:
            data_issue = {
                "severity": "warning",
                "category": "data_availability",
                "message": (
                    "No substantive signal or segment metrics are available for this "
                    "export selection."
                ),
                "session_key": session_key,
            }
            if data_issue["message"] not in {issue.get("message") for issue in issues}:
                issues.append(data_issue)
            warning_line = format_export_issue(data_issue)
            if warning_line and warning_line not in warnings:
                warnings.append(warning_line)
        if not has_valid_data and issue_mode == "save_data":
            issue_mode = "save_issue_report_only"
        long_row_count = len(long_rows_payload)

        if not gate_blocked:
            if row is not None:
                record_export_logical_rows(
                    [row],
                    float_precision=precision,
                    scope="current_session_wide",
                )
            if long_rows_payload:
                record_export_logical_rows(
                    long_rows_payload,
                    float_precision=precision,
                    scope="current_session_long",
                )

        if gate_blocked:
            gate_issues = [
                {
                    "severity": "error",
                    "category": "export_gate",
                    "message": message,
                    "session_key": session_key,
                }
                for message in blocking_errors
            ]
            combined_issues = list(gate_issues) + list(issues)
            combined_warnings = list(blocking_errors) + list(warnings)
            validation_summary = {
                "requested_sessions": 1 if session_key else 0,
                "included_sessions": 1 if session_key else 0,
                "skipped_sessions": 0,
                "written_rows": 1 if row else 0,
                "written_long_rows": long_row_count,
                "requested_formats": list(requested_formats),
                "scope_label": "Current session",
                "save_mode": "blocked",
            }
            export_report = build_export_validation_report(
                rows=1 if row else 0,
                included_sessions=1 if session_key else 0,
                failed_sessions=0,
                note=(
                    "The export was blocked by the export gate. "
                    "Diagnostic artifacts were saved instead of export output."
                ),
                delimiter=delimiter,
                float_precision=precision,
                validation_summary=validation_summary,
                validation_errors=blocking_errors,
                validation_warnings=combined_warnings,
                validation_issue_details=combined_issues,
                session_scope=[session_key] if session_key else [],
                scope_label="Current session",
                session_warnings=(
                    {session_key: blocking_errors} if session_key and blocking_errors else {}
                ),
                export_gate_blocked=True,
                blocking_errors=blocking_errors,
            )
            blocked_rows = [row] if row else []
            blocked_paths = write_blocked_export_artifacts(
                base_path,
                blocked_rows,
                export_report,
                delimiter=delimiter,
            )
            self.progress.emit(total_steps, total_steps, "Export blocked")
            return {
                "success": False,
                "error": "Export was blocked by the export gate.",
                "paths": blocked_paths,
                "manifest_path": None,
                "bundle_path": None,
                "row_count": len(blocked_rows),
                "session_count": 1 if session_key else 0,
                "save_mode": "blocked",
                "issue_row_count": 0,
                "issue_only_report": False,
                "format_outcomes": list(export_report.get("format_outcomes", [])),
                "data_hash": None,
                "blocked": True,
                "warnings": combined_warnings,
                "issues": combined_issues,
                "scope_label": "Current session",
            }

        if not has_valid_data:
            issue_row = ExportWorker._build_issue_row(
                self,
                session_key=session_key,
                issues=issues,
            )
            issue_long_rows = ExportWorker._build_issue_long_rows(
                self,
                issue_row=issue_row,
            )
            long_issue_formats = {"csv", "xlsx", "sav", "html", "markdown"} if row_format == "long" else set()
            supports_issue_row = bool(
                {"csv", "long_csv", "xlsx", "sav"} & set(write_formats)
                or long_issue_formats & set(write_formats)
            )
            if issue_mode == "include_issue_row" and not supports_issue_row:
                issue_mode = "save_issue_report_only"
            validation_summary = {
                "requested_sessions": 1 if session_key else 0,
                "included_sessions": 0,
                "skipped_sessions": 1 if session_key else 0,
                "written_rows": 1 if issue_mode == "include_issue_row" and supports_issue_row else 0,
                "written_long_rows": (
                    1
                    if issue_mode == "include_issue_row"
                    and (row_format == "long" or "long_csv" in write_formats)
                    else 0
                ),
                "requested_formats": list(requested_formats),
                "scope_label": "Current session",
                "issue_mode": issue_mode,
                "issue_rows_included": 1 if issue_mode == "include_issue_row" and supports_issue_row else 0,
                "issue_only_report": issue_mode == "save_issue_report_only" or not supports_issue_row,
            }
            qc_summary = ExportWorker._build_qc_summary(self, session_key)
            review_artifacts = ExportWorker._build_review_artifacts_manifest(
                self,
                comparison_summary=None,
                comparison_dir_path=None,
                comparison_manifest_path=None,
                session_key=session_key,
            )
            export_report = build_export_validation_report(
                rows=0,
                included_sessions=0,
                failed_sessions=0,
                note=(
                    "No substantive export data were available. "
                    "Issue artifacts were saved instead of analytical output."
                ),
                delimiter=delimiter,
                float_precision=precision,
                validation_summary=validation_summary,
                validation_errors=[
                    "No valid rows were available for data export.",
                ],
                validation_warnings=warnings,
                validation_issue_details=issues,
                session_scope=[session_key] if session_key else [],
                session_warnings=(
                    {session_key: [issue.get("message", "") for issue in issues if issue.get("message")]}
                    if session_key else {}
                ),
            )
            if issue_mode == "include_issue_row" and supports_issue_row:
                (
                    written,
                    manifest_path,
                    data_hash,
                    format_outcomes,
                    artifact_generation_failed,
                ) = ExportWorker._write_issue_row_export(
                    self,
                    base_path=base_path,
                    formats=write_formats,
                    delimiter=delimiter,
                    precision=precision,
                    issue_row=issue_row,
                    issue_long_rows=issue_long_rows,
                    long_signal_prefixes=long_signal_prefixes,
                    warnings=warnings,
                    issues=issues,
                    validation_summary=validation_summary,
                    qc_summary=qc_summary,
                    review_artifacts=review_artifacts,
                    session_keys=[session_key] if session_key else [],
                    row_format=row_format,
                )
                export_report = build_export_validation_report(
                    rows=1,
                    included_sessions=0,
                    failed_sessions=0,
                    note=(
                        "No substantive export data were available. "
                        "An explicit issue row was saved in supported output "
                        "formats."
                    ),
                    delimiter=delimiter,
                    float_precision=precision,
                    data_hash=data_hash if data_hash is not None else "UNAVAILABLE",
                    written_paths=written,
                    validation_summary=validation_summary,
                    validation_errors=[
                        "No valid rows were available for data export.",
                    ],
                    validation_warnings=warnings,
                    validation_issue_details=issues,
                    session_scope=[session_key] if session_key else [],
                    scope_label="Current session",
                    session_warnings=(
                        {
                            session_key: [
                                issue.get("message", "")
                                for issue in issues
                                if issue.get("message")
                            ]
                        }
                        if session_key else {}
                    ),
                )
                output_artifacts = ExportWorker._build_output_artifacts(
                    self,
                    written=written,
                    manifest_path=manifest_path,
                    comparison_dir_path=None,
                    comparison_manifest_path=None,
                )
                bundle_path = None
                try:
                    bundle_path = create_run_bundle(
                        base_path,
                        publish_parent=publish_parent,
                        resolved_config=resolved_export_options,
                        verification_snapshot={
                            "row_count": 1,
                            "long_row_count": len(issue_long_rows),
                            "written_files": [Path(p).name for p in written],
                            "data_hash": data_hash,
                            "manifest_path": manifest_path,
                            "comparison_requested": False,
                            "comparison_manifest_path": None,
                            "warning_count": len(warnings),
                            "issue_mode": issue_mode,
                            "issue_row_count": 1,
                            "manifest_written": bool(manifest_path),
                            "session_scope": [session_key] if session_key else [],
                            "scope_label": "Current session",
                            "segment_processing_scope": (
                                ExportWorker._build_segment_processing_scope_artifact(self)
                            ),
                        },
                        review_artifacts_manifest=review_artifacts,
                        input_manifest=build_input_manifest([
                            ExportWorker._build_input_manifest_entry(self, session_key)
                        ],
                            session_scope=[session_key] if session_key else [],
                            scope_label="Current session",
                        ),
                        output_manifest=build_output_manifest(
                            output_artifacts,
                            session_scope=[session_key] if session_key else [],
                            scope_label="Current session",
                        ),
                        override_map=dict(resolved_export_options.get("override_map") or {}),
                        qc_report={
                            "session_count": 1 if session_key else 0,
                            "sessions": [ExportWorker._build_qc_session_report(self, session_key)],
                            "summary": qc_summary,
                            "session_scope": [session_key] if session_key else [],
                            "scope_label": "Current session",
                        },
                        export_report=export_report,
                        session_scope=[session_key] if session_key else [],
                        scope_label="Current session",
                    )
                except Exception as exc:
                    artifact_generation_failed = True
                    issue = {
                        "severity": "error",
                        "category": "artifact_generation",
                        "artifact": "run_bundle",
                        "message": (
                            "Run bundle creation failed after issue-row export "
                            f"files were written: {exc}"
                        ),
                        "session_key": session_key,
                    }
                    issues.append(issue)
                    warning_line = format_export_issue(issue)
                    if warning_line and warning_line not in warnings:
                        warnings.append(warning_line)
                artifact_error = ExportWorker._artifact_generation_error(issues)
                self.progress.emit(total_steps, total_steps, "Export complete")
                return {
                    "success": artifact_error is None,
                    "error": artifact_error,
                    "paths": written,
                    "manifest_path": manifest_path,
                    "bundle_path": bundle_path,
                    "row_count": 1,
                    "session_count": 0,
                    "session_scope": [session_key] if session_key else [],
                    "scope_label": "Current session",
                    "save_mode": issue_mode,
                    "issue_row_count": 1,
                    "issue_only_report": False,
                    "format_outcomes": format_outcomes,
                    "data_hash": data_hash,
                    "artifact_generation_failed": artifact_generation_failed,
                    "warnings": warnings,
                    "issues": issues,
                }

            written_issue_artifacts = write_issue_export_artifacts(
                base_path,
                export_report,
                delimiter=delimiter,
            )
            artifact_generation_failed = False
            issue_report_written = any(
                str(path).endswith("__EXPORT_ISSUES_REPORT.json")
                for path in written_issue_artifacts
            )
            if not issue_report_written:
                artifact_generation_failed = True
                issue = {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "export_issue_report",
                    "message": (
                        "Issue-report-only export could not write the JSON "
                        "issue report artifact."
                    ),
                    "session_key": session_key,
                }
                issues.append(issue)
                warning_line = format_export_issue(issue)
                if warning_line and warning_line not in warnings:
                    warnings.append(warning_line)
                export_report = build_export_validation_report(
                    rows=0,
                    included_sessions=0,
                    failed_sessions=0,
                    note=(
                        "No substantive export data were available. "
                        "Issue artifacts were requested, but the JSON issue "
                        "report was not written."
                    ),
                    delimiter=delimiter,
                    float_precision=precision,
                    validation_summary=validation_summary,
                    validation_errors=[
                        "No valid rows were available for data export.",
                    ],
                    validation_warnings=warnings,
                    validation_issue_details=issues,
                    session_scope=[session_key] if session_key else [],
                    session_warnings=(
                        {
                            session_key: [
                                issue.get("message", "")
                                for issue in issues
                                if issue.get("message")
                            ]
                        }
                        if session_key else {}
                    ),
                )
            if not written_issue_artifacts:
                raise ValueError(
                    "Issue-report-only export failed before any diagnostic "
                    "artifact could be written."
                )
            bundle_path = None
            try:
                bundle_path = create_run_bundle(
                    base_path,
                    publish_parent=publish_parent,
                    resolved_config=resolved_export_options,
                    verification_snapshot={
                        "row_count": 0,
                        "long_row_count": 0,
                        "written_files": [Path(p).name for p in written_issue_artifacts],
                        "data_hash": None,
                        "manifest_path": None,
                        "comparison_requested": False,
                        "comparison_manifest_path": None,
                        "warning_count": len(warnings),
                        "issue_mode": issue_mode,
                        "issue_row_count": 0,
                        "issue_only_report": True,
                        "issue_report_written": issue_report_written,
                        "session_scope": [session_key] if session_key else [],
                        "scope_label": "Current session",
                        "segment_processing_scope": (
                            ExportWorker._build_segment_processing_scope_artifact(self)
                        ),
                    },
                    review_artifacts_manifest=review_artifacts,
                    input_manifest=build_input_manifest([
                        ExportWorker._build_input_manifest_entry(self, session_key)
                    ],
                        session_scope=[session_key] if session_key else [],
                        scope_label="Current session",
                    ),
                    output_manifest=build_output_manifest(
                        ExportWorker._build_issue_output_artifacts(
                            self,
                            written_issue_artifacts,
                        ),
                        session_scope=[session_key] if session_key else [],
                        scope_label="Current session",
                    ),
                    override_map=dict(resolved_export_options.get("override_map") or {}),
                    qc_report={
                        "session_count": 1 if session_key else 0,
                        "sessions": [ExportWorker._build_qc_session_report(self, session_key)],
                        "summary": qc_summary,
                        "session_scope": [session_key] if session_key else [],
                        "scope_label": "Current session",
                    },
                    export_report=export_report,
                    session_scope=[session_key] if session_key else [],
                    scope_label="Current session",
                )
            except Exception as exc:
                artifact_generation_failed = True
                issue = {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "run_bundle",
                    "message": (
                        "Run bundle creation failed after issue-report artifacts "
                        f"were written: {exc}"
                    ),
                    "session_key": session_key,
                }
                issues.append(issue)
                warning_line = format_export_issue(issue)
                if warning_line and warning_line not in warnings:
                    warnings.append(warning_line)
            artifact_error = ExportWorker._artifact_generation_error(issues)
            self.progress.emit(total_steps, total_steps, "Export complete")
            return {
                "success": artifact_error is None,
                "error": artifact_error,
                "paths": written_issue_artifacts,
                "manifest_path": None,
                "bundle_path": bundle_path,
                "row_count": 0,
                "session_count": 0,
                "session_scope": [session_key] if session_key else [],
                "scope_label": "Current session",
                "save_mode": issue_mode,
                "issue_row_count": 0,
                "issue_only_report": True,
                "format_outcomes": list(export_report.get("format_outcomes", [])),
                "data_hash": None,
                "artifact_generation_failed": artifact_generation_failed,
                "warnings": warnings,
                "issues": issues,
            }

        comparison_key_for_png: str | None = None
        if generate_comparison:
            if row:
                comparison_key_for_png = str(
                    row.get("row_key_unique")
                    or row.get("session_key")
                    or self._identity.get("session_key", "")
                ).strip()
            else:
                comparison_key_for_png = str(
                    self._identity.get("session_key", "")
                ).strip()
            if not comparison_key_for_png:
                raise ValueError(
                    "Comparison PNG generation requires a non-blank "
                    "row_key_unique or session_key. Export was stopped before "
                    "writing data because no deterministic comparison artifact "
                    "identity was available."
                )

        format_outcomes: List[Dict[str, Any]] = []
        for fmt in write_formats:
            self.check_cancelled()
            out_path = ExportWorker._resolve_output_path(base_path, fmt, ext_map)
            write_status = "written"
            try:
                if fmt == "csv":
                    self.progress.emit(step, total_steps, "Writing CSV...")
                    if row_format == "long":
                        export_long_rows(
                            long_rows_payload,
                            out_path,
                            signal_prefixes=long_signal_prefixes,
                            delimiter=delimiter,
                            float_precision=precision,
                            selected_columns_only=True,
                        )
                    else:
                        if not row:
                            raise ValueError("No data to export (row is empty).")
                        write_status = export_csv(
                            row,
                            out_path,
                            delimiter=delimiter,
                            precision=precision,
                            include_schema_headers=True,
                        )
                elif fmt == "long_csv":
                    self.progress.emit(step, total_steps, "Writing Long CSV...")
                    export_long_rows(
                        long_rows_payload,
                        out_path,
                        signal_prefixes=long_signal_prefixes,
                        delimiter=delimiter,
                        float_precision=precision,
                    )
                elif fmt == "xlsx":
                    self.progress.emit(step, total_steps, "Writing Excel...")
                    if row_format == "long":
                        if long_rows_frame is None:
                            raise ValueError("No long-format rows to export.")
                        write_status = export_xlsx(
                            long_rows_payload[0] if long_rows_payload else {},
                            out_path,
                            precision=precision,
                            prepared_df=long_rows_frame,
                        )
                    else:
                        if not row:
                            raise ValueError("No data to export (row is empty).")
                        write_status = export_xlsx(
                            row,
                            out_path,
                            precision=precision,
                            prepared_df=prepared_spreadsheet_safe_wide_frame,
                        )
                elif fmt == "sav":
                    self.progress.emit(step, total_steps, "Writing SPSS...")
                    if row_format == "long":
                        if long_rows_frame is None:
                            raise ValueError("No long-format rows to export.")
                        write_status = export_sav(
                            long_rows_payload[0] if long_rows_payload else {},
                            out_path,
                            precision=precision,
                            prepared_df=long_rows_frame,
                        )
                    else:
                        if not row:
                            raise ValueError("No data to export (row is empty).")
                        write_status = export_sav(
                            row,
                            out_path,
                            precision=precision,
                            prepared_df=prepared_spreadsheet_safe_wide_frame,
                        )
                elif fmt == "html":
                    self.progress.emit(step, total_steps, "Writing HTML...")
                    if row_format == "long":
                        export_long_rows_html(
                            long_rows_payload,
                            out_path,
                            float_precision=precision,
                        )
                    else:
                        approved = set(self._signals.keys()) if self._signals else None
                        export_html(report_results_payload, {}, out_path, wide_row=row,
                                    approved_signals=approved,
                                    signal_aliases=signal_aliases,
                                    precision=precision)
                elif fmt == "markdown":
                    self.progress.emit(step, total_steps, "Writing Markdown...")
                    if row_format == "long":
                        export_long_rows_markdown(
                            long_rows_payload,
                            out_path,
                            float_precision=precision,
                        )
                    else:
                        approved = set(self._signals.keys()) if self._signals else None
                        export_markdown(report_results_payload, {}, out_path, wide_row=row,
                                        approved_signals=approved,
                                        signal_aliases=signal_aliases,
                                        precision=precision)
                else:
                    raise ValueError(f"Unknown export format: {fmt}")
            except Exception as exc:
                message = f"Current session export did not write {fmt.upper()} output: {exc}"
                issue = {
                    "severity": "error",
                    "category": "format_failure",
                    "artifact": fmt,
                    "message": message,
                    "session_key": session_key,
                    "format": fmt,
                    "status": "failed",
                }
                issues.append(issue)
                warning_line = format_export_issue(issue)
                if warning_line and warning_line not in warnings:
                    warnings.append(warning_line)
                format_outcomes.append({
                    "format": fmt,
                    "status": "failed",
                    "error": str(exc),
                })
            else:
                written.append(out_path.as_posix())
                outcome: Dict[str, Any] = {
                    "format": fmt,
                    "status": write_status,
                    "artifact": out_path.name,
                }
                if row_format == "long" and fmt in {
                    "csv", "xlsx", "sav", "html", "markdown",
                }:
                    outcome["row_count"] = long_row_count
                elif fmt == "long_csv":
                    outcome["row_count"] = long_row_count
                elif fmt in {"csv", "xlsx", "sav"}:
                    outcome["row_count"] = 1
                format_outcomes.append(outcome)
            finally:
                step += 1

        if not written:
            failed_formats = [
                f"{str(outcome.get('format', '')).upper()}: "
                f"{outcome.get('error', 'not written')}"
                for outcome in format_outcomes
                if str(outcome.get("status", "")).lower() == "failed"
            ]
            if failed_formats:
                raise ValueError(
                    "Export failed before any requested file could be written. "
                    + "; ".join(failed_formats)
                )

        # Coarse checkpoint: everything written so far is still staged, so
        # cancelling here discards the staging directory and publishes
        # nothing.
        self.check_cancelled()

        comparison_summary = None
        comparison_dir_path: Path | None = None
        comparison_manifest_path: Path | None = None
        if written and generate_comparison:
            self.progress.emit(step, total_steps, "Generating comparison PNGs...")
            comparison_key = str(comparison_key_for_png or "").strip()

            png_row = dict(row) if row else {
                "participant_id": self._identity.get(
                    "participant_id",
                    self._identity.get("participant", ""),
                ),
                "measurement_date": self._identity.get(
                    "measurement_date",
                    self._identity.get("measurement_start", ""),
                ),
            }
            png_payloads = [{
                "session_key": comparison_key,
                "status": "ok",
                "row": png_row,
            }]
            try:
                from nova_desktop.workers.comparison_png import generate_comparison_pngs

                comparison_summary = generate_comparison_pngs(
                    base_path,
                    png_payloads,
                    {comparison_key: self._signals},
                    segment_defs_by_session={comparison_key: self._segment_defs},
                    qc_beat_masks_by_session={
                        comparison_key: ExportWorker._filtered_qc_beat_masks(self)
                    },
                    user_exclusions_by_session={
                        comparison_key: self._user_exclusion_regions or []
                    },
                    source_delays_by_session={
                        comparison_key: (
                            dict(self._segment_source_config.source_delays)
                            if self._segment_source_config is not None
                            and getattr(
                                self._segment_source_config,
                                "source_delays",
                                None,
                            )
                            else {}
                        )
                    },
                )
                output_dir = comparison_summary.get("output_dir") if comparison_summary else None
                if output_dir:
                    comparison_dir_path = Path(output_dir)
                    comparison_manifest_path = comparison_dir_path / "comparison_plots_manifest.json"
                # Reconcile requested vs written review artifacts — a
                # partially generated PNG set must not be published as a
                # complete export.
                summary_map = comparison_summary or {}
                expected_png_files = int(summary_map.get("expected_files", 0) or 0)
                plots_generated = int(summary_map.get("plots_generated", 0) or 0)
                png_failures = list(summary_map.get("failures", []) or [])
                if plots_generated < expected_png_files or png_failures:
                    failed_names = ", ".join(
                        str(failure.get("file_name", "?"))
                        for failure in png_failures
                    )
                    msg = (
                        "Export wrote data files, but comparison PNG "
                        f"generation produced {plots_generated} of "
                        f"{expected_png_files} expected file(s)."
                    )
                    if failed_names:
                        msg = f"{msg} Failed artifacts: {failed_names}."
                    issue = {
                        "severity": "error",
                        "category": "artifact_generation",
                        "artifact": "comparison_png",
                        "message": msg,
                        "session_key": session_key,
                    }
                    issues.append(issue)
                    warning_line = format_export_issue(issue)
                    if warning_line and warning_line not in warnings:
                        warnings.append(warning_line)
            except Exception as exc:
                msg = f"Comparison PNG generation failed: {exc}"
                logger.error(msg, exc_info=True)
                warnings.append(msg)
                issues.append(
                    {
                        "severity": "error",
                        "category": "artifact_generation",
                        "artifact": "comparison_png",
                        "message": msg,
                        "session_key": session_key,
                    }
                )
            step += 1

        self.check_cancelled()

        # Write manifest sidecar
        manifest: Dict[str, Any] = {}
        manifest_path = None
        data_hash = None
        session_keys = [session_key] if session_key else []
        review_artifacts = ExportWorker._build_review_artifacts_manifest(
            self,
            comparison_summary=comparison_summary,
            comparison_dir_path=comparison_dir_path,
            comparison_manifest_path=comparison_manifest_path,
            session_key=session_key,
        )
        qc_summary = ExportWorker._build_qc_summary(self, session_key)
        extra_artifacts = ExportWorker._comparison_artifacts(
            self,
            comparison_dir_path, comparison_manifest_path,
        )
        if written:
            written_format_count = sum(
                1
                for outcome in format_outcomes
                if str(outcome.get("status", "")).lower()
                in {"written", "replaced", "unchanged"}
            )
            non_written_format_count = max(
                len(requested_formats) - written_format_count,
                0,
            )
            validation_summary = {
                "requested_sessions": 1 if session_key else 0,
                "included_sessions": 1 if session_key else 0,
                "skipped_sessions": 0,
                "written_rows": 1 if row else (long_row_count if row_format == "long" else 0),
                "written_long_rows": long_row_count,
                "requested_formats": list(requested_formats),
                "write_formats": list(write_formats),
                "row_format": row_format,
                "scope_label": "Current session",
                "save_mode": explicit_save_mode or "save_data",
                "issue_rows_included": 0,
                "issue_only_report": False,
                "format_outcomes": list(format_outcomes),
                "all_requested_formats_written": non_written_format_count == 0,
                "non_written_format_count": non_written_format_count,
                "manifest_written": True,
            }
            wide_rows = [row] if row else None
            manifest_long_rows = long_rows_payload if row is None else None
            try:
                logical_hashes: dict[str, str] = {}
                readback_rows: list[dict[str, Any]] | None = None
                for artifact_path in written:
                    artifact = Path(artifact_path)
                    suffix = artifact.suffix.lower()
                    if suffix not in {".csv", ".xlsx", ".sav"}:
                        continue
                    if row is not None and artifact.stem.endswith("_long"):
                        # A companion long table is a different logical
                        # orientation, so it has its own embedded data hash.
                        continue
                    artifact_rows = read_tabular_export_rows(
                        artifact_path,
                        delimiter=delimiter if suffix == ".csv" else None,
                    )
                    logical_hashes[artifact_path] = (
                        compute_serialized_export_rows_data_hash(
                            artifact_rows,
                        )
                    )
                    if readback_rows is None:
                        readback_rows = artifact_rows
                if len(set(logical_hashes.values())) > 1:
                    raise RuntimeError(
                        "Requested tabular formats contain different logical "
                        f"row sets after write: {logical_hashes}"
                    )
                manifest_data_hash = (
                    next(iter(logical_hashes.values()))
                    if logical_hashes
                    else None
                )
                if readback_rows is not None:
                    if row is not None:
                        wide_rows = readback_rows
                    else:
                        manifest_long_rows = readback_rows
                manifest = build_enhanced_export_manifest(
                    written_paths=written,
                    extra_artifacts=extra_artifacts,
                    wide_rows=wide_rows,
                    long_rows=manifest_long_rows,
                    data_hash=manifest_data_hash,
                    session_keys=session_keys,
                    export_options=resolved_export_options,
                    validation_summary=validation_summary,
                    validation_issue_details=issues,
                    validation_warnings=warnings,
                    qc_summary=qc_summary,
                    override_map=dict(resolved_export_options.get("override_map") or {}),
                    review_artifacts=review_artifacts,
                    settings_snapshot=ExportWorker._effective_analysis_settings_snapshot(self),
                    qc_config=getattr(self, "_qc_config", None),
                    segment_config=getattr(self, "_segment_config", None),
                    segment_defs=self._segment_defs,
                )
                data_hash = manifest.get("data_hash")
                manifest_path = write_export_manifest(manifest, base_path)
                validation_summary["manifest_written"] = True
            except Exception as exc:
                msg = (
                    "Export manifest generation failed after data files were "
                    f"written: {exc}"
                )
                logger.error(msg, exc_info=True)
                issue = {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "export_manifest",
                    "message": msg,
                    "session_key": session_key,
                }
                issues.append(issue)
                validation_summary["manifest_written"] = False
                warning_line = format_export_issue(issue)
                if warning_line and warning_line not in warnings:
                    warnings.append(warning_line)

        bundle_path = None
        if written:
            export_report = build_export_validation_report(
                rows=1 if row else long_row_count,
                included_sessions=1 if session_key else 0,
                failed_sessions=0,
                delimiter=delimiter,
                float_precision=precision,
                data_hash=data_hash if data_hash is not None else "UNAVAILABLE",
                written_paths=written,
                validation_summary=validation_summary,
                validation_issue_details=issues,
                validation_warnings=warnings,
                session_scope=session_keys,
                scope_label="Current session",
            )
            self.progress.emit(step, total_steps, "Creating run bundle...")
            output_artifacts = ExportWorker._build_output_artifacts(
                self,
                written=written,
                manifest_path=manifest_path,
                comparison_dir_path=comparison_dir_path,
                comparison_manifest_path=comparison_manifest_path,
            )
            try:
                bundle_path = create_run_bundle(
                    base_path,
                    publish_parent=publish_parent,
                    resolved_config=resolved_export_options,
                    verification_snapshot={
                        "row_count": 1 if row else 0,
                        "long_row_count": long_row_count,
                        "row_format": row_format,
                        "written_files": [Path(p).name for p in written],
                        "data_hash": data_hash,
                        "manifest_path": manifest_path,
                        "comparison_requested": generate_comparison,
                        "comparison_manifest_path": (
                            str(comparison_manifest_path) if comparison_manifest_path else None
                        ),
                        "warning_count": len(warnings),
                        "all_requested_formats_written": (
                            non_written_format_count == 0
                        ),
                        "non_written_format_count": non_written_format_count,
                        "manifest_written": bool(manifest_path),
                        "session_scope": session_keys,
                        "scope_label": "Current session",
                        "segment_processing_scope": (
                            ExportWorker._build_segment_processing_scope_artifact(self)
                        ),
                    },
                    review_artifacts_manifest=review_artifacts,
                    input_manifest=build_input_manifest([
                        ExportWorker._build_input_manifest_entry(self, session_key)
                    ],
                        session_scope=session_keys,
                        scope_label="Current session",
                    ),
                    output_manifest=build_output_manifest(
                        output_artifacts,
                        session_scope=session_keys,
                        scope_label="Current session",
                    ),
                    override_map=dict(resolved_export_options.get("override_map") or {}),
                    qc_report={
                        "session_count": 1,
                        "sessions": [ExportWorker._build_qc_session_report(self, session_key)],
                        "summary": qc_summary,
                        "session_scope": session_keys,
                        "scope_label": "Current session",
                    },
                    export_report=export_report,
                    session_scope=session_keys,
                    scope_label="Current session",
                )
            except Exception as exc:
                msg = (
                    "Run bundle creation failed after data files were written: "
                    f"{exc}"
                )
                logger.error(msg, exc_info=True)
                issue = {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "run_bundle",
                    "message": msg,
                    "session_key": session_key,
                }
                issues.append(issue)
                warning_line = format_export_issue(issue)
                if warning_line and warning_line not in warnings:
                    warnings.append(warning_line)
            step += 1

        self.progress.emit(total_steps, total_steps, "Export complete")
        diag.event("worker.export.completed", {
            "files_written": [Path(p).name for p in written],
            "n_rows": 1 if row else long_row_count,
        })
        artifact_error = ExportWorker._artifact_generation_error(issues)
        return {
            "success": artifact_error is None,
            "error": artifact_error,
            "paths": written,
            "manifest_path": manifest_path,
            "bundle_path": bundle_path,
            "row_count": 1 if row else long_row_count,
            "session_count": 1 if session_key else 0,
            "session_scope": session_keys,
            "scope_label": "Current session",
            "save_mode": explicit_save_mode or "save_data",
            "issue_row_count": 0,
            "issue_only_report": False,
            "format_outcomes": (
                list(manifest.get("format_outcomes", []))
                if manifest else list(format_outcomes)
            ),
            "all_requested_formats_written": (
                non_written_format_count == 0 if written else False
            ),
            "non_written_format_count": (
                non_written_format_count if written else len(requested_formats)
            ),
            "artifact_generation_failed": bool(
                any(
                    issue.get("category") == "artifact_generation"
                    and issue.get("severity") == "error"
                    for issue in issues
                )
            ),
            "data_hash": data_hash,
            "warnings": warnings,
            "issues": issues,
        }

    @staticmethod
    def _artifact_generation_error(issues: List[Dict[str, Any]]) -> str | None:
        for issue in issues:
            if (
                str(issue.get("category", "")).lower() == "artifact_generation"
                and str(issue.get("severity", "")).lower() == "error"
            ):
                message = str(issue.get("message", "") or "").strip()
                artifact = str(issue.get("artifact", "") or "").strip()
                if message:
                    return message
                if artifact:
                    return f"Required export artifact was not written: {artifact}."
                return "A required export artifact was not written."
        return None

    @staticmethod
    def _resolve_output_path(
        base_path: Path,
        fmt: str,
        ext_map: Dict[str, str],
    ) -> Path:
        ext = ext_map.get(fmt, f".{fmt}")
        if ext.startswith("_"):
            return base_path.with_name(f"{base_path.stem}{ext}")
        return base_path.with_suffix(ext)

    def _in_scope_signal_ids(self) -> set[str]:
        return {
            str(signal_id).strip()
            for signal_id in (self._signals or {}).keys()
            if str(signal_id).strip()
        }

    def _filtered_signal_review(self) -> Dict[str, str]:
        in_scope = ExportWorker._in_scope_signal_ids(self)
        return {
            signal_id: str(status)
            for signal_id, status in dict(self._signal_review or {}).items()
            if signal_id in in_scope
        }

    def _segment_scope_ids(self) -> set[str]:
        segment_ids: set[str] = set()
        for result in self._results or []:
            segment_def = getattr(result, "segment_def", None)
            segment_id = str(getattr(segment_def, "id", "") or "").strip()
            if segment_id:
                segment_ids.add(segment_id)
        for segment_def in self._segment_defs or []:
            segment_id = str(getattr(segment_def, "id", "") or "").strip()
            if segment_id:
                segment_ids.add(segment_id)
        return segment_ids

    def _filtered_segment_signal_review(
        self,
    ) -> Dict[str, Dict[str, Any]]:
        raw_reviews = dict(self._segment_signal_review or {})
        if not raw_reviews:
            return {}
        in_scope_signals = ExportWorker._in_scope_signal_ids(self)
        in_scope_segments = ExportWorker._segment_scope_ids(self)
        filtered: Dict[str, Dict[str, Any]] = {}
        for segment_id_raw, signal_reviews_raw in raw_reviews.items():
            segment_id = str(segment_id_raw).strip()
            if not segment_id:
                continue
            if in_scope_segments and segment_id not in in_scope_segments:
                continue
            if not isinstance(signal_reviews_raw, dict):
                continue
            signal_reviews: Dict[str, Any] = {}
            for signal_id_raw, review in signal_reviews_raw.items():
                signal_id = str(signal_id_raw).strip()
                if signal_id not in in_scope_signals:
                    continue
                signal_reviews[signal_id] = (
                    dict(review) if isinstance(review, dict) else review
                )
            if signal_reviews:
                filtered[segment_id] = signal_reviews
        return filtered

    def _build_segment_review_summary(
        self,
        segment_signal_reviews: Dict[str, Dict[str, Any]],
        signal_review: Dict[str, str],
    ) -> Dict[str, Any]:
        statuses = ("approved", "rejected", "pending", "not_applicable")
        counts = {status: 0 for status in statuses}
        by_segment: Dict[str, Dict[str, int]] = {}
        segment_ids = sorted(
            ExportWorker._segment_scope_ids(self) or set(segment_signal_reviews)
        )
        signal_ids = sorted(ExportWorker._in_scope_signal_ids(self))
        for segment_id in segment_ids:
            segment_counts = {status: 0 for status in statuses}
            for signal_id in signal_ids:
                status = effective_segment_signal_status(
                    segment_signal_reviews,
                    segment_id,
                    signal_id,
                    signal_review=signal_review,
                )
                if status not in counts:
                    status = "pending"
                counts[status] += 1
                segment_counts[status] += 1
            if signal_ids:
                by_segment[segment_id] = segment_counts
        withheld = counts["rejected"] + counts["not_applicable"]
        return {
            "cell_count": sum(counts.values()),
            "counts": counts,
            "by_segment": by_segment,
            "withheld_cell_count": withheld,
        }

    def _filtered_qc_beat_masks(self) -> Dict[str, Any]:
        in_scope = ExportWorker._in_scope_signal_ids(self)
        return {
            signal_id: mask
            for signal_id, mask in dict(self._qc_beat_masks or {}).items()
            if signal_id in in_scope
        }

    def _filtered_export_signal_parameters(
        self,
        signal_export_parameters: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if signal_export_parameters is None:
            return None
        in_scope = ExportWorker._in_scope_signal_ids(self)
        return {
            str(signal_id).strip(): values
            for signal_id, values in signal_export_parameters.items()
            if str(signal_id).strip() in in_scope
        }

    def _filtered_export_options(self) -> Dict[str, Any]:
        resolved = dict(self._options)
        resolved["export_signal_parameters"] = (
            ExportWorker._filtered_export_signal_parameters(
                self,
                resolved.get("export_signal_parameters"),
            )
        )
        return resolved

    def _build_qc_summary(self, session_key: str) -> Dict[str, Any]:
        qc_masks = ExportWorker._filtered_qc_beat_masks(self)
        flagged_signals = sum(
            1 for mask in qc_masks.values()
            if getattr(mask, "any", lambda: False)()
        )
        return {
            "session_count": 1 if session_key else 0,
            "sessions_with_qc": 1 if qc_masks else 0,
            "qc_signal_count": len(qc_masks),
            "flagged_signal_count": flagged_signals,
        }

    def _build_qc_session_report(self, session_key: str) -> Dict[str, Any]:
        qc_masks = ExportWorker._filtered_qc_beat_masks(self)
        status_counts = {"approved": 0, "rejected": 0, "pending": 0}
        for status in ExportWorker._filtered_signal_review(self).values():
            if status in status_counts:
                status_counts[status] += 1
        return {
            "session_key": session_key,
            "has_qc_results": bool(qc_masks),
            "qc_signal_count": len(qc_masks),
            "flagged_signal_count": sum(
                1 for mask in qc_masks.values()
                if getattr(mask, "any", lambda: False)()
            ),
            "signal_review_counts": status_counts,
        }

    def _build_review_artifacts_manifest(
        self,
        *,
        comparison_summary: Dict[str, Any] | None,
        comparison_dir_path: Path | None,
        comparison_manifest_path: Path | None,
        session_key: str,
    ) -> Dict[str, Any]:
        filtered_signal_review = ExportWorker._filtered_signal_review(self)
        filtered_segment_reviews = ExportWorker._filtered_segment_signal_review(self)
        segment_review_summary = ExportWorker._build_segment_review_summary(
            self,
            filtered_segment_reviews,
            filtered_signal_review,
        )
        segment_review_hash = hashlib.sha256(
            json.dumps(
                {
                    "segment_signal_reviews": filtered_segment_reviews,
                    "summary": segment_review_summary,
                },
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()[:16]
        status_counts = {"approved": 0, "rejected": 0, "pending": 0}
        for status in filtered_signal_review.values():
            if status in status_counts:
                status_counts[status] += 1
        return {
            "session_scope": [session_key] if session_key else [],
            "scope_label": "Current session",
            "segment_processing_scope": (
                ExportWorker._build_segment_processing_scope_artifact(self)
            ),
            "comparison_png_requested": bool(
                self._options.get("generate_comparison_pngs", False)
            ),
            "comparison_png_output_dir": (
                comparison_dir_path.name if comparison_dir_path else None
            ),
            "comparison_png_manifest": (
                comparison_manifest_path.name if comparison_manifest_path else None
            ),
            "comparison_summary": comparison_summary or {},
            "signal_review_counts": status_counts,
            "signal_reviews": filtered_signal_review,
            "segment_signal_reviews": filtered_segment_reviews,
            "segment_signal_review_hash": segment_review_hash,
            "segment_signal_review_counts": segment_review_summary["counts"],
            "segment_signal_review_counts_by_segment": (
                segment_review_summary["by_segment"]
            ),
            "segment_signal_review_cell_count": segment_review_summary["cell_count"],
            "withheld_signal_segment_count": (
                segment_review_summary["withheld_cell_count"]
            ),
            "signal_segment_withholding_policy": (
                "Metrics are withheld for explicit segment-scoped "
                "'rejected' and 'not_applicable' decisions; pending metrics "
                "remain exportable with review-status metadata."
            ),
        }

    def _segment_defs_for_processing_scope(self) -> List[Any]:
        if self._segment_defs:
            return list(self._segment_defs)
        segments: List[Any] = []
        seen: set[str] = set()
        for result in self._results:
            segment = getattr(result, "segment_def", None)
            if segment is None:
                continue
            segment_id = str(getattr(segment, "id", "") or "")
            fallback_key = (
                f"{getattr(segment, 'name', '')}:"
                f"{getattr(segment, 'start_sec', '')}:"
                f"{getattr(segment, 'stop_sec', '')}"
            )
            key = segment_id or fallback_key
            if key in seen:
                continue
            seen.add(key)
            segments.append(segment)
        return segments

    def _build_segment_processing_scope_artifact(self) -> Dict[str, Any]:
        active_payload = processing_scope_payload_from_results(self._results)
        if active_payload is not None:
            return active_payload
        settings_by_signal = dict(getattr(self, "_detection_profile_info", {}) or {})
        if not settings_by_signal:
            snapshot = getattr(self, "_analysis_settings_snapshot", {}) or {}
            profiles = snapshot.get("detection_profiles") if isinstance(snapshot, dict) else None
            if isinstance(profiles, dict):
                settings_by_signal = dict(profiles)
        recording_duration_sec = self._identity.get("recording_duration_sec")
        return build_segment_processing_scope_payload(
            ExportWorker._segment_defs_for_processing_scope(self),
            settings_by_signal,
            signals=self._signals,
            recording_duration_sec=recording_duration_sec,
            active=False,
        )

    def _comparison_artifacts(
        self,
        comparison_dir_path: Path | None,
        comparison_manifest_path: Path | None,
    ) -> List[Dict[str, str]]:
        artifacts: List[Dict[str, str]] = []
        if comparison_dir_path:
            artifacts.append({
                "path": comparison_dir_path.name,
                "format": "comparison_png_dir",
            })
        if comparison_manifest_path and comparison_manifest_path.exists():
            artifacts.append({
                "path": comparison_manifest_path.name,
                "format": "comparison_png_manifest",
            })
        return artifacts

    def _build_output_artifacts(
        self,
        *,
        written: List[str],
        manifest_path: str | None,
        comparison_dir_path: Path | None,
        comparison_manifest_path: Path | None,
    ) -> List[Dict[str, Any]]:
        artifacts: List[Dict[str, Any]] = []
        for path_str in written:
            path_obj = Path(path_str)
            fmt = "long_csv" if path_obj.suffix == ".csv" and path_obj.stem.endswith("_long") else path_obj.suffix.lstrip(".")
            artifacts.append({
                "label": "session_export_long_csv" if fmt == "long_csv" else f"session_export_{fmt}",
                "format": fmt,
                "path": path_obj.name,
                "exists": path_obj.exists(),
                "sha256": compute_file_sha256(path_obj) if path_obj.exists() else "",
            })
        if manifest_path:
            manifest_obj = Path(manifest_path)
            artifacts.append({
                "label": "export_manifest",
                "format": "json",
                "path": manifest_obj.name,
                "exists": manifest_obj.exists(),
                "sha256": (
                    compute_file_sha256(manifest_obj)
                    if manifest_obj.exists() else ""
                ),
            })
        if comparison_manifest_path and comparison_manifest_path.exists():
            artifacts.append({
                "label": "comparison_png_manifest",
                "format": "json",
                "path": comparison_manifest_path.name,
                "exists": True,
                "sha256": compute_file_sha256(comparison_manifest_path),
            })
        if comparison_dir_path:
            artifacts.append({
                "label": "comparison_png_dir",
                "format": "directory",
                "path": comparison_dir_path.name,
                "exists": comparison_dir_path.exists(),
                "sha256": "",
            })
        return artifacts

    def _build_issue_output_artifacts(
        self,
        written_paths: List[str],
    ) -> List[Dict[str, Any]]:
        artifacts: List[Dict[str, Any]] = []
        for path_str in written_paths:
            path_obj = Path(path_str)
            name = path_obj.name
            if name.endswith("__EXPORT_ISSUES_REPORT.json"):
                label = "export_issue_report"
                fmt = "json"
            elif name.endswith("__ISSUES_ONLY.csv"):
                label = "export_issue_rows"
                fmt = "csv"
            else:
                fmt = (
                    "long_csv"
                    if path_obj.suffix == ".csv" and path_obj.stem.endswith("_long")
                    else path_obj.suffix.lstrip(".")
                )
                label = (
                    "session_export_long_csv"
                    if fmt == "long_csv"
                    else f"session_export_{fmt or 'issue_artifact'}"
                )
            artifacts.append({
                "label": label,
                "format": fmt or "artifact",
                "path": name,
                "exists": path_obj.exists(),
                "sha256": compute_file_sha256(path_obj) if path_obj.exists() else "",
            })
        return artifacts

    def _build_issue_row(
        self,
        *,
        session_key: str,
        issues: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        primary_issue = next(
            (
                issue for issue in issues
                if issue.get("category") == "data_availability"
            ),
            issues[0] if issues else {},
        )
        return {
            "participant_id": self._identity.get("participant_id", ""),
            "measurement_date": self._identity.get(
                "measurement_date",
                self._identity.get("measurement_start", ""),
            ),
            "measurement_id": self._identity.get("measurement_id", ""),
            "session_key": session_key,
            "row_key_unique": f"{session_key or 'session'}__export_issue__",
            "status": "export_issue",
            "export_issue_severity": str(primary_issue.get("severity", "warning")),
            "export_issue_category": str(
                primary_issue.get("category", "data_availability")
            ),
            "export_issue_message": str(
                primary_issue.get(
                    "message",
                    "No substantive export data were available.",
                )
            ),
        }

    def _build_issue_long_rows(
        self,
        *,
        issue_row: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        return [
            {
                "participant_id": issue_row.get("participant_id", ""),
                "measurement_date": issue_row.get("measurement_date", ""),
                "measurement_id": issue_row.get("measurement_id", ""),
                "session_key": issue_row.get("session_key", ""),
                "row_key_unique": issue_row.get("row_key_unique", ""),
                "segment_name": "__export_issue__",
                "status": "export_issue",
                "export_issue_severity": issue_row.get(
                    "export_issue_severity",
                    "warning",
                ),
                "export_issue_category": issue_row.get(
                    "export_issue_category",
                    "data_availability",
                ),
                "export_issue_message": issue_row.get(
                    "export_issue_message",
                    "",
                ),
            }
        ]

    def _write_issue_row_export(
        self,
        *,
        base_path: Path,
        formats: List[str],
        delimiter: str,
        precision: int,
        issue_row: Dict[str, Any],
        issue_long_rows: List[Dict[str, Any]],
        long_signal_prefixes: List[str],
        warnings: List[str],
        issues: List[Dict[str, Any]],
        validation_summary: Dict[str, Any],
        qc_summary: Dict[str, Any],
        review_artifacts: Dict[str, Any],
        session_keys: List[str],
        row_format: str = "wide",
    ) -> tuple[List[str], str | None, str | None, List[Dict[str, Any]], bool]:
        ext_map = {
            "csv": ".csv",
            "long_csv": "_long.csv",
            "xlsx": ".xlsx",
            "sav": ".sav",
            "html": ".html",
            "markdown": ".md",
        }
        written: List[str] = []
        format_outcomes: List[Dict[str, Any]] = []
        for fmt in formats:
            out_path = ExportWorker._resolve_output_path(base_path, fmt, ext_map)
            if fmt not in {"csv", "long_csv", "xlsx", "sav"} and not (
                row_format == "long" and fmt in {"html", "markdown"}
            ):
                msg = (
                    f"{fmt.upper()} export was skipped because issue-row output is "
                    "only available for tabular formats."
                )
                issue = {
                    "severity": "warning",
                    "category": "format_scope",
                    "artifact": fmt,
                    "message": msg,
                    "session_key": issue_row.get("session_key", ""),
                }
                issues.append(issue)
                line = format_export_issue(issue)
                if line:
                    warnings.append(line)
                format_outcomes.append({
                    "format": fmt,
                    "status": "skipped",
                    "reason": msg,
                })
                continue
            try:
                if fmt == "csv":
                    if row_format == "long":
                        export_long_rows(
                            issue_long_rows,
                            out_path,
                            signal_prefixes=long_signal_prefixes,
                            delimiter=delimiter,
                            float_precision=precision,
                        )
                        row_count = len(issue_long_rows)
                    else:
                        export_csv(
                            issue_row,
                            out_path,
                            delimiter=delimiter,
                            precision=precision,
                            include_schema_headers=True,
                        )
                        row_count = 1
                elif fmt == "long_csv":
                    export_long_rows(
                        issue_long_rows,
                        out_path,
                        signal_prefixes=long_signal_prefixes,
                        delimiter=delimiter,
                        float_precision=precision,
                    )
                    row_count = len(issue_long_rows)
                elif fmt == "xlsx":
                    if row_format == "long":
                        export_xlsx(
                            issue_long_rows[0] if issue_long_rows else {},
                            out_path,
                            precision=precision,
                            prepared_df=long_rows_to_dataframe(
                                issue_long_rows,
                                precision=precision,
                                spreadsheet_safe=True,
                            ),
                        )
                        row_count = len(issue_long_rows)
                    else:
                        export_xlsx(issue_row, out_path, precision=precision)
                        row_count = 1
                elif fmt == "sav":
                    if row_format == "long":
                        export_sav(
                            issue_long_rows[0] if issue_long_rows else {},
                            out_path,
                            precision=precision,
                            prepared_df=long_rows_to_dataframe(
                                issue_long_rows,
                                precision=precision,
                                spreadsheet_safe=True,
                            ),
                        )
                        row_count = len(issue_long_rows)
                    else:
                        export_sav(issue_row, out_path, precision=precision)
                        row_count = 1
                elif fmt == "html":
                    export_long_rows_html(
                        issue_long_rows,
                        out_path,
                        float_precision=precision,
                    )
                    row_count = len(issue_long_rows)
                elif fmt == "markdown":
                    export_long_rows_markdown(
                        issue_long_rows,
                        out_path,
                        float_precision=precision,
                    )
                    row_count = len(issue_long_rows)
            except Exception as exc:
                msg = (
                    f"Current session issue-row export did not write "
                    f"{fmt.upper()} output: {exc}"
                )
                issue = {
                    "severity": "error",
                    "category": "format_failure",
                    "artifact": fmt,
                    "message": msg,
                    "session_key": issue_row.get("session_key", ""),
                    "format": fmt,
                    "status": "failed",
                }
                issues.append(issue)
                line = format_export_issue(issue)
                if line and line not in warnings:
                    warnings.append(line)
                format_outcomes.append({
                    "format": fmt,
                    "status": "failed",
                    "error": str(exc),
                })
            else:
                written.append(out_path.as_posix())
                format_outcomes.append({
                    "format": fmt,
                    "status": "written",
                    "artifact": out_path.name,
                    "row_count": row_count,
                })

        if not written and any(
            str(outcome.get("status", "")).lower() == "failed"
            for outcome in format_outcomes
        ):
            failed_formats = [
                f"{str(outcome.get('format', '')).upper()}: "
                f"{outcome.get('error', 'not written')}"
                for outcome in format_outcomes
                if str(outcome.get("status", "")).lower() == "failed"
            ]
            raise ValueError(
                "Issue-row export failed before any requested issue-row file "
                "could be written. "
                + "; ".join(failed_formats)
            )
        manifest_path = None
        data_hash = None
        artifact_generation_failed = False
        validation_summary["format_outcomes"] = list(format_outcomes)
        validation_summary["all_requested_formats_written"] = not any(
            str(outcome.get("status", "")).lower() != "written"
            for outcome in format_outcomes
        )
        validation_summary["non_written_format_count"] = sum(
            1
            for outcome in format_outcomes
            if str(outcome.get("status", "")).lower() != "written"
        )
        validation_summary["manifest_written"] = True
        if written:
            try:
                manifest = build_enhanced_export_manifest(
                    written_paths=written,
                    extra_artifacts=[],
                    wide_rows=None if row_format == "long" else [issue_row],
                    long_rows=issue_long_rows if row_format == "long" else None,
                    session_keys=session_keys,
                    export_options=ExportWorker._filtered_export_options(self),
                    validation_issue_details=issues,
                    validation_warnings=warnings,
                    validation_summary=validation_summary,
                    qc_summary=qc_summary,
                    override_map=dict(self._options.get("override_map") or {}),
                    review_artifacts=review_artifacts,
                    settings_snapshot=ExportWorker._effective_analysis_settings_snapshot(self),
                    qc_config=getattr(self, "_qc_config", None),
                    segment_config=getattr(self, "_segment_config", None),
                    segment_defs=self._segment_defs,
                )
                data_hash = manifest.get("data_hash")
                format_outcomes = list(manifest.get("format_outcomes", []))
                manifest_path = write_export_manifest(manifest, base_path)
                validation_summary["manifest_written"] = True
            except Exception as exc:
                artifact_generation_failed = True
                validation_summary["manifest_written"] = False
                msg = (
                    "Export manifest generation failed after issue-row export "
                    f"files were written: {exc}"
                )
                issue = {
                    "severity": "error",
                    "category": "artifact_generation",
                    "artifact": "export_manifest",
                    "message": msg,
                    "session_key": issue_row.get("session_key", ""),
                }
                issues.append(issue)
                line = format_export_issue(issue)
                if line and line not in warnings:
                    warnings.append(line)
        return (
            written,
            manifest_path,
            data_hash,
            format_outcomes,
            artifact_generation_failed,
        )

    def _build_input_manifest_entry(self, session_key: str) -> Dict[str, Any]:
        signals = self._signals or {}
        source_relpath = self._identity.get("source_relpath", "")
        source_filename = self._identity.get("source_filename", "")
        files = []
        if source_relpath or source_filename:
            files.append({
                "path": source_relpath or source_filename,
                "name": source_filename or Path(source_relpath).name,
                "exists": False,
                "sha256": None,
            })
        return {
            "session_key": session_key,
            "participant_id": self._identity.get("participant_id", ""),
            "measurement_date": (
                self._identity.get("measurement_date")
                or self._identity.get("measurement_start", "")
            ),
            "measurement_id": self._identity.get("measurement_id", ""),
            "row_count": max((len(sig) for sig in signals.values()), default=0),
            "column_count": len(signals),
            "native_summary_cached": False,
            "native_signal_catalog_count": len(signals),
            "native_catalog_signal_names": sorted(signals.keys()),
            "native_sources_present": sorted({sig.source for sig in signals.values()}),
            "native_marker_count": 0,
            "native_annotation_count": len(self._segment_defs),
            "native_annotation_kinds_present": sorted({seg.name for seg in self._segment_defs}),
            "files": files,
        }
