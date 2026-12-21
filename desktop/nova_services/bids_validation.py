"""Run the official BIDS validator over an exported dataset.

This is *opportunistic and advisory*. It uses whatever validator runtime is
available on the host — the current Deno/Node ``@bids/validator`` or the
legacy ``bids-validator`` — and never raises and never blocks an export.

Per the project's no-silent-fallback rule, when no validator runtime is
available the result records an explicit "not run" reason (and a
``VALIDATION_NOT_RUN.txt`` notice is written into the dataset's ``code/``
directory) rather than silently pretending the dataset was validated.

The product default is to run this automatically after a BIDS / shareable
export (see the export workers). It can be disabled per-run via the
``enabled`` argument or globally via the ``PHYSIOGAZING_DISABLE_BIDS_VALIDATION``
environment variable.
"""
from __future__ import annotations

import json
import logging
import ntpath
import os
import posixpath
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from nova_services.exe_resolve import resolve_executable

logger = logging.getLogger(__name__)

# npx downloads the validator on first run, so the timeout is generous. The
# call runs on a background worker thread, never the UI thread.
DEFAULT_TIMEOUT_SEC = 600

# Global off-switch (truthy value disables auto-validation).
_DISABLE_ENV = "PHYSIOGAZING_DISABLE_BIDS_VALIDATION"

# The manual command surfaced to the user when validation could not be run.
# The current validator ships on JSR (run via Deno); the legacy validator is
# the npm package ``bids-validator`` (``@bids/validator`` is NOT on npm).
MANUAL_VALIDATE_HINT = (
    "deno run -A jsr:@bids/validator <dir>  (or: npx bids-validator <dir>)"
)

CodeRunner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class _ValidatorCommand:
    runtime: str
    argv: list[str]


@dataclass
class BIDSValidationResult:
    """Outcome of an attempt to validate a BIDS dataset."""

    ran: bool
    runtime: str | None = None
    validator_version: str | None = None
    command: list[str] = field(default_factory=list)
    exit_code: int | None = None
    error_count: int | None = None
    warning_count: int | None = None
    summary: str = ""
    raw_output: str = ""
    parsed_json: Any = None
    reason_not_run: str | None = None
    report_path: str | None = None

    @property
    def has_errors(self) -> bool:
        return bool(self.error_count)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran": self.ran,
            "runtime": self.runtime,
            "validator_version": self.validator_version,
            "command": list(self.command),
            "exit_code": self.exit_code,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "summary": self.summary,
            "reason_not_run": self.reason_not_run,
            "report_path": self.report_path,
        }


def _env_disabled() -> bool:
    value = str(os.environ.get(_DISABLE_ENV, "") or "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


def _candidate_commands(output_dir: str) -> list[_ValidatorCommand]:
    """Return validator invocations to try, in priority order.

    Priority: a native ``deno`` runtime, then a globally installed
    ``bids-validator`` CLI, then ``npx`` for the current and legacy
    packages.  The first candidate that produces recognizable validator
    output wins.

    Every runtime is resolved to an absolute path via
    ``resolve_executable`` so a binary planted in the process working
    directory can never be spawned. A runtime that only resolves that way
    is simply not offered as a candidate, which flows into the existing
    "not run" reason rather than silently running the wrong tool.
    """
    candidates: list[_ValidatorCommand] = []
    deno = resolve_executable("deno")
    if deno:
        candidates.append(_ValidatorCommand(
            runtime="deno @bids/validator",
            argv=[
                # -A (allow-all) rather than the documented -ERWN. Verified by
                # real runs (Deno 2.8.1 + @bids/validator): the validator needs
                # env/read/write/net PLUS --allow-run (it spawns `deno` for its
                # schema-check task) PLUS --allow-sys (os.release on Windows).
                # The exact permission set drifts across validator versions, so
                # chasing individual flags is fragile. This is a user-initiated,
                # local-only check of the user's own dataset, so allow-all is
                # the robust, version-stable choice.
                deno, "run", "-A", "jsr:@bids/validator",
                output_dir, "--json",
            ],
        ))
    cli = resolve_executable("bids-validator")
    if cli:
        candidates.append(_ValidatorCommand(
            runtime="bids-validator (CLI)",
            argv=[cli, output_dir, "--json"],
        ))
    # NOTE: ``@bids/validator`` is published on JSR (Deno), not npm, so there is
    # deliberately no ``npx @bids/validator`` candidate (it 404s). The npm
    # package is the legacy ``bids-validator``.
    npx = resolve_executable("npx")
    if npx:
        candidates.append(_ValidatorCommand(
            runtime="npx bids-validator (legacy)",
            argv=[npx, "--yes", "bids-validator", output_dir, "--json"],
        ))
    return candidates


def _default_runner(argv: list[str], *, timeout: int):
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _try_parse_json(text: str) -> Any:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        # Some validators print a log preamble before the JSON object; try to
        # recover the outermost JSON object/array.
        for opener, closer in (("{", "}"), ("[", "]")):
            start = text.find(opener)
            end = text.rfind(closer)
            if 0 <= start < end:
                try:
                    return json.loads(text[start:end + 1])
                except (ValueError, TypeError):
                    continue
    return None


def _count_issues(parsed: Any) -> tuple[int | None, int | None]:
    """Best-effort error/warning counts across validator output schemas.

    Handles the legacy v1 shape (``issues.errors`` / ``issues.warnings`` as
    lists) and the v2 shape (``issues`` as a list of objects each carrying a
    ``severity``), plus a couple of defensive fallbacks. Returns
    ``(None, None)`` when the structure is unrecognized so callers do not
    report a fabricated "0 errors".
    """
    if not isinstance(parsed, dict):
        return None, None

    def _severity_counts(items: Any) -> tuple[int, int] | None:
        if not isinstance(items, list):
            return None
        errs = 0
        warns = 0
        for item in items:
            if not isinstance(item, dict):
                return None
            sev = str(item.get("severity", "")).strip().lower()
            if sev == "error":
                errs += 1
            elif sev == "warning":
                warns += 1
        return errs, warns

    issues = parsed.get("issues")
    # Legacy v1: {"issues": {"errors": [...], "warnings": [...]}}
    if isinstance(issues, dict):
        errors = issues.get("errors")
        warnings = issues.get("warnings")
        if isinstance(errors, list) or isinstance(warnings, list):
            return (
                len(errors) if isinstance(errors, list) else None,
                len(warnings) if isinstance(warnings, list) else None,
            )
        # v2 sometimes nests the list under issues.issues
        nested = _severity_counts(issues.get("issues"))
        if nested is not None:
            return nested
    # v2: {"issues": [ {severity: ...}, ... ]}
    by_sev = _severity_counts(issues)
    if by_sev is not None:
        return by_sev
    # Defensive: top-level lists
    if isinstance(parsed.get("errors"), list) or isinstance(
        parsed.get("warnings"), list
    ):
        errors = parsed.get("errors")
        warnings = parsed.get("warnings")
        return (
            len(errors) if isinstance(errors, list) else None,
            len(warnings) if isinstance(warnings, list) else None,
        )
    return None, None


def _extract_validator_version(parsed: Any) -> str | None:
    """Best-effort validator version from the JSON output.

    The deno ``@bids/validator`` reports its version under a few possible
    keys depending on version; check the common ones. Returns ``None`` when
    not present rather than guessing.
    """
    if not isinstance(parsed, dict):
        return None
    # Direct top-level keys seen across validator versions.
    for key in ("validatorMetadata", "validator_metadata"):
        meta = parsed.get(key)
        if isinstance(meta, dict):
            version = meta.get("version") or meta.get("validatorVersion")
            if version:
                return str(version)
    summary = parsed.get("summary")
    if isinstance(summary, dict):
        for key in ("validatorVersion", "validator_version"):
            version = summary.get(key)
            if version:
                return str(version)
    for key in ("validatorVersion", "version"):
        version = parsed.get(key)
        if isinstance(version, str) and version:
            return version
    return None


def _looks_like_validator_output(parsed: Any) -> bool:
    # Every candidate is invoked with --json. A package-manager error can
    # mention "bids-validator" even if the validator never started.
    return isinstance(parsed, dict) and (
        isinstance(parsed.get("issues"), (list, dict))
        or isinstance(parsed.get("summary"), dict)
        or isinstance(parsed.get("errors"), list)
        or isinstance(parsed.get("warnings"), list)
    )


def run_bids_validation(
    output_dir: str,
    *,
    enabled: bool = True,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    runner: CodeRunner | None = None,
) -> BIDSValidationResult:
    """Validate *output_dir* with the first available validator runtime.

    Never raises. Returns a :class:`BIDSValidationResult` describing whether
    validation ran, and if so the error/warning counts and raw report.
    """
    if not enabled:
        return BIDSValidationResult(
            ran=False,
            reason_not_run="validation disabled for this export",
        )
    if _env_disabled():
        return BIDSValidationResult(
            ran=False,
            reason_not_run=(
                f"validation disabled via {_DISABLE_ENV} environment variable"
            ),
        )
    if not os.path.isdir(output_dir):
        return BIDSValidationResult(
            ran=False,
            reason_not_run=f"output directory does not exist: {output_dir}",
        )

    candidates = _candidate_commands(output_dir)
    if not candidates:
        return BIDSValidationResult(
            ran=False,
            reason_not_run=(
                "no BIDS validator runtime found on PATH (need 'deno', "
                "'bids-validator', or Node.js 'npx'). Install one, then run "
                f"'{MANUAL_VALIDATE_HINT}'."
            ),
        )

    run = runner or _default_runner
    attempt_errors: list[str] = []
    for cmd in candidates:
        try:
            proc = run(cmd.argv, timeout=timeout)
        except FileNotFoundError:
            attempt_errors.append(f"{cmd.runtime}: runtime not found")
            continue
        except subprocess.TimeoutExpired:
            return BIDSValidationResult(
                ran=False,
                runtime=cmd.runtime,
                command=list(cmd.argv),
                reason_not_run=(
                    f"validator '{cmd.runtime}' timed out after {timeout}s"
                ),
            )
        except OSError as exc:
            attempt_errors.append(f"{cmd.runtime}: {exc}")
            continue

        stdout = getattr(proc, "stdout", "") or ""
        stderr = getattr(proc, "stderr", "") or ""
        exit_code = getattr(proc, "returncode", None)
        for output in (stdout, stderr):
            parsed = _try_parse_json(output)
            if not _looks_like_validator_output(parsed):
                continue
            errs, warns = _count_issues(parsed)
            if errs is None and warns is None:
                summary = (
                    f"BIDS validation ran via {cmd.runtime} "
                    f"(exit code {exit_code}); see the saved report for details."
                )
            else:
                summary = (
                    f"BIDS validation: {errs if errs is not None else '?'} "
                    f"error(s), {warns if warns is not None else '?'} "
                    f"warning(s) (via {cmd.runtime})."
                )
            return BIDSValidationResult(
                ran=True,
                runtime=cmd.runtime,
                validator_version=_extract_validator_version(parsed),
                command=list(cmd.argv),
                exit_code=exit_code,
                error_count=errs,
                warning_count=warns,
                summary=summary,
                raw_output=output,
                parsed_json=parsed,
            )
        attempt_errors.append(
            f"{cmd.runtime}: exit {exit_code}, no recognizable validator output"
        )
        logger.debug(
            "BIDS validator candidate %s produced no usable output (exit %s)",
            cmd.runtime, exit_code,
        )

    return BIDSValidationResult(
        ran=False,
        reason_not_run=(
            "a validator runtime was found but no candidate produced usable "
            "output (" + "; ".join(attempt_errors) + "). Run "
            f"'{MANUAL_VALIDATE_HINT}' manually."
        ),
    )


def _portable_basename(path: str) -> str:
    """Return a basename for either Windows or POSIX path syntax."""
    return ntpath.basename(posixpath.basename(str(path)))


def _is_portable_absolute_path(path: str) -> bool:
    """Recognise absolute Windows and POSIX paths on every host OS."""
    value = str(path)
    return ntpath.isabs(value) or posixpath.isabs(value)


def _sanitize_command_for_report(command: list[str], output_dir: str) -> str:
    """Render the validator command without leaking absolute local paths.

    The runtime executable (e.g. a full path to ``deno.exe`` under the user's
    profile) is reduced to its basename, and the dataset path is shown as
    ``<dataset>`` rather than an absolute path that embeds the username/site.
    This keeps the report safe to share alongside the dataset.
    """
    try:
        out_abs = os.path.abspath(output_dir)
    except (OSError, ValueError):
        out_abs = output_dir
    parts: list[str] = []
    for index, token in enumerate(command):
        token_str = str(token)
        if index == 0:
            # Argv[0] is the runtime executable path -> basename only.
            parts.append(_portable_basename(token_str) or token_str)
            continue
        try:
            same = os.path.abspath(token_str) == out_abs
        except (OSError, ValueError):
            same = False
        if same or token_str == output_dir:
            parts.append("<dataset>")
        elif _is_portable_absolute_path(token_str):
            parts.append(_portable_basename(token_str) or "<path>")
        else:
            parts.append(token_str)
    return " ".join(parts)


def _scrub_output_dir_paths(text: str, output_dir: str) -> str:
    """Replace the absolute dataset path (and its parent) with placeholders.

    The validator echoes the dataset path it was given; written verbatim into
    a shared report that leaks the user's home/profile path. We replace the
    absolute output dir with ``<dataset>`` and its parent directory with
    ``<path>`` so the report is safe to distribute. Both forward- and
    back-slash spellings are covered (Windows validators may emit either).
    """
    if not text:
        return text
    try:
        out_abs = os.path.abspath(output_dir)
    except (OSError, ValueError):
        out_abs = output_dir
    candidates: list[tuple[str, str]] = []
    if out_abs:
        candidates.append((out_abs, "<dataset>"))
        parent = os.path.dirname(out_abs)
        if parent and parent != out_abs:
            candidates.append((parent, "<path>"))
    # Replace longer paths first so the dataset path isn't pre-empted by its
    # parent. Cover both separator spellings for each candidate.
    for raw_path, placeholder in sorted(
        candidates, key=lambda item: len(item[0]), reverse=True
    ):
        for variant in {raw_path, raw_path.replace("\\", "/"), raw_path.replace("/", "\\")}:
            if variant:
                text = text.replace(variant, placeholder)
    return text


def _write_report(
    output_dir: str,
    result: BIDSValidationResult,
    *,
    code_subdir: str = "code",
) -> str | None:
    """Persist the validation outcome into ``<output_dir>/<code_subdir>/``."""
    code_dir = os.path.join(output_dir, code_subdir)
    try:
        os.makedirs(code_dir, exist_ok=True)
    except OSError as exc:
        logger.warning("Could not create %s for validation report: %s", code_dir, exc)
        return None

    generated = datetime.now(timezone.utc).isoformat()
    if result.ran:
        txt_path = os.path.join(code_dir, "bids_validator_report.txt")
        safe_command = _sanitize_command_for_report(result.command, output_dir)
        version_line = (
            f"Validator version: {result.validator_version}\n"
            if result.validator_version
            else ""
        )
        header = (
            "Physiogazing automatic BIDS validation\n"
            f"Generated (UTC): {generated}\n"
            f"Runtime: {result.runtime}\n"
            f"{version_line}"
            f"Command: {safe_command}\n"
            f"Exit code: {result.exit_code}\n"
            f"{result.summary}\n"
            + ("-" * 60) + "\n"
        )
        raw_text = _scrub_output_dir_paths(
            result.raw_output or "(validator produced no text output)\n",
            output_dir,
        )
        try:
            with open(txt_path, "w", encoding="utf-8") as fh:
                fh.write(header)
                fh.write(raw_text)
        except OSError as exc:
            logger.warning("Could not write %s: %s", txt_path, exc)
            return None
        if result.parsed_json is not None:
            json_path = os.path.join(code_dir, "bids_validator_report.json")
            try:
                scrubbed_json = _scrub_output_dir_paths(
                    json.dumps(result.parsed_json, indent=2, default=str),
                    output_dir,
                )
                with open(json_path, "w", encoding="utf-8") as fh:
                    fh.write(scrubbed_json)
            except OSError as exc:
                logger.warning("Could not write %s: %s", json_path, exc)
        return txt_path

    notice_path = os.path.join(code_dir, "VALIDATION_NOT_RUN.txt")
    try:
        with open(notice_path, "w", encoding="utf-8") as fh:
            fh.write(
                "Physiogazing automatic BIDS validation\n"
                f"Generated (UTC): {generated}\n\n"
                "Automatic BIDS validation was NOT run for this dataset.\n"
                f"Reason: {result.reason_not_run}\n\n"
                "This dataset has NOT been checked against the official BIDS "
                "validator. Before sharing or publishing, validate it yourself:\n"
                f"    {MANUAL_VALIDATE_HINT}\n"
                "(replace <dir> with this dataset's root folder).\n"
            )
    except OSError as exc:
        logger.warning("Could not write %s: %s", notice_path, exc)
        return None
    return notice_path


def validate_and_record(
    output_dir: str,
    *,
    enabled: bool = True,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    runner: CodeRunner | None = None,
    code_subdir: str = "code",
) -> dict[str, Any]:
    """Run validation, persist a report, and return a serializable summary."""
    result = run_bids_validation(
        output_dir,
        enabled=enabled,
        timeout=timeout,
        runner=runner,
    )
    result.report_path = _write_report(
        output_dir,
        result,
        code_subdir=code_subdir,
    )
    return result.to_dict()
