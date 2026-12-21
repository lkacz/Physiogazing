"""Export sanitized work logs that researchers can share.

Produces a ``.nova-worklog.zip`` archive containing pseudonymized LLM
interaction logs, researcher-vs-agent correction gaps, and outcome
summaries.  All participant identifiers, file-system paths, and API keys
are stripped before packaging.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nova_services.app_metadata import profile_directory

from nova_services.ai_chat_service import sanitize_error_text
from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Report paths (mirrors report_writer.py constants)
# ---------------------------------------------------------------------------
_REPORTS_DIR = profile_directory() / "reports"
_LLM_LOG_PATH = _REPORTS_DIR / "latest_llm_prompts.jsonl"
_DIAGNOSTIC_POINTER = _REPORTS_DIR / "latest_diagnostic.txt"

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------
# Matches Windows drive and UNC paths, including spaces.
# Greedy match; a replacement function trims trailing prose.
_WIN_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]|\\\\[A-Za-z0-9_.-]+[/\\])[^\r\n\"'<>|]*"
)
_TRAIL_CLEAN_RE = re.compile(r"[\s,;)\]]+$")
# UNC paths with a single backslash prefix (e.g. after Python repr or partial
# escaping): \server\share\... — at least two path components.
_UNC_SINGLE_RE = re.compile(
    r"(?<![\\A-Za-z0-9])\\[A-Za-z0-9_.-]+(?:\\[A-Za-z0-9_.@ -]+)+"
)
# Matches Unix absolute paths (at least two components)
_UNIX_PATH_RE = re.compile(r"(?<!\w)/(?:[A-Za-z0-9_.@-]+/)+[A-Za-z0-9_.@-]*")
# Email addresses
_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)
# IPv4 addresses (four octets, not inside a longer number)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d?\d)\b"
)
# Phone numbers: international (+1-...) and US/common formats
_PHONE_RE = re.compile(
    r"(?<!\d)"
    r"(?:\+\d{1,3}[-.\s]?)?"               # optional country code
    r"(?:\(?\d{3}\)?[-.\s]?)"               # area code
    r"\d{3}[-.\s]?\d{4}"                    # local number
    r"(?!\d)"
)
# SSN-like patterns (XXX-XX-XXXX)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Short API keys that the upstream _GENERIC_SECRET_RE misses (sk- with < 20
# chars after the prefix, but still clearly a key when preceded by '=')
_SHORT_API_KEY_RE = re.compile(
    r"(?<==)\s*(?:sk-[A-Za-z0-9_-]{6,})\b"
)
# Participant-like identifiers — require 3+ trailing digits to avoid matching
# scientific abbreviations like DFA12, SDNN01, ECG12, RMSSD5, etc.
# Also match common prefixed formats (sub-XXX, participant-XXX, subject-XXX).
_KNOWN_SCIENTIFIC_ABBREVS = frozenset({
    "DFA", "SDNN", "RMSSD", "ECG", "EMG", "EEG", "HRV", "BPM", "PRV",
    "AVNN", "IBI", "NN", "RR", "HR", "BP", "SpO", "SBP", "DBP",
    "LF", "HF", "VLF", "ULF", "TP",
})
_PARTICIPANT_ID_RE = re.compile(
    r"\b(?:sub|participant|subject)[-_]\w+\b"
    r"|\b[A-Z]{1,6}\d{3,}\b"
)
# Medical record numbers: "MRN" (or "MRN:") followed by digits
_MRN_RE = re.compile(r"\bMRN\s*:?\s*\d{5,}\b", re.IGNORECASE)
# NIH / federal grant numbers: e.g. 5U01CA123456-02, R01-HL123456
_GRANT_RE = re.compile(
    r"\b\d*[A-Z]\d{2}[A-Z]{2}\d{5,}-?\d*\b"
)
# Fully-qualified hostnames (e.g. lab.stanford.edu, hospital.internal.org)
# Must have at least 3 dot-separated components to avoid matching scientific
# abbreviations like "HRV.analysis" or version strings like "v1.2".
_HOSTNAME_RE = re.compile(
    r"(?<![A-Za-z0-9.-])"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.){2,}"
    r"[A-Za-z]{2,63}"
    r"(?![A-Za-z0-9.-])"
)
# Known safe "hostnames" that are actually version strings or scientific notation
_SAFE_HOSTNAME_SUFFIXES = frozenset({
    "csv", "txt", "json", "jsonl", "xml", "xlsx", "sav", "pdf",
    "png", "jpg", "svg", "zip", "gz", "tar",
})

_FORMAT_VERSION = 1

# Maximum decompressed size for a single file inside a worklog zip (50 MB).
# Prevents zip-bomb attacks where a small archive decompresses to gigabytes.
_MAX_ZIP_ENTRY_BYTES = 50 * 1024 * 1024
# Maximum total decompressed size across all entries (100 MB).
_MAX_ZIP_TOTAL_BYTES = 100 * 1024 * 1024

# Maximum line length before splitting for regex sanitization.
# _EMAIL_RE and _HOSTNAME_RE have O(n^2) backtracking on adversarial
# lines with many dot-separated tokens.  Capping chunk length to 2000
# chars keeps worst-case at ~10 ms per chunk (quadratic cost is bounded).
_MAX_LINE_LEN_FOR_REGEX = 2_000


def _redact_win_path(m: re.Match) -> str:
    """Replace a Windows/UNC path match, trimming over-captured trailing prose."""
    raw = m.group(0)
    last_sep = max(raw.rfind("\\"), raw.rfind("/"))
    if last_sep < 0:
        return "[path-redacted]"
    after_sep = raw[last_sep + 1:]
    # If there's a file extension, trim after it
    dot_pos = after_sep.rfind(".")
    if dot_pos >= 0:
        ext_and_rest = after_sep[dot_pos + 1:]
        ext_match = re.match(r"[\w-]+", ext_and_rest)
        if ext_match:
            end_of_ext = dot_pos + 1 + ext_match.end()
            trailing = after_sep[end_of_ext:]
            return "[path-redacted]" + trailing
        return "[path-redacted]"
    # No extension — trim at first space followed by a lowercase letter
    prose = re.search(r"\s+(?=[a-z])", after_sep)
    if prose:
        return "[path-redacted]" + after_sep[prose.start():]
    cleaned = _TRAIL_CLEAN_RE.sub("", raw)
    trailing = raw[len(cleaned):]
    return "[path-redacted]" + trailing


# ── 1. sanitize_text ──────────────────────────────────────────────────

def sanitize_text(text: str, id_map: dict[str, str]) -> str:
    """Strip paths, participant IDs, and mapped identifiers from *text*.

    Parameters
    ----------
    text : str
        Raw text that may contain sensitive information.
    id_map : dict[str, str]
        Mapping of original identifiers to their pseudonymized forms
        (e.g. ``{"SUBJ01": "P001", "baseline": "S001"}``).

    Returns
    -------
    str
        Sanitized copy of *text*.  Returns the empty string unchanged.

    Raises
    ------
    TypeError
        If *text* is ``None``.
    """
    if text is None:
        raise TypeError("sanitize_text requires str, got None")
    if not text:
        return text

    # 1. Replace mapped identifiers (longest first to avoid partial matches)
    result = text
    for original, replacement in sorted(
        id_map.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if original:
            result = result.replace(original, replacement)

    # 2. Redact API keys via the existing helper
    result = sanitize_error_text(result)

    # 2b. Catch short API keys after '=' (e.g. PHYSIOGAZING_OPENAI_API_KEY=sk-short)
    result = _SHORT_API_KEY_RE.sub("[redacted]", result)

    # 3. Redact absolute paths
    result = _WIN_PATH_RE.sub(_redact_win_path, result)
    result = _UNC_SINGLE_RE.sub("[path-redacted]", result)
    result = _UNIX_PATH_RE.sub("[path-redacted]", result)

    # 4–11. Apply regex-based redactions per-line to cap backtracking cost.
    # _EMAIL_RE and _HOSTNAME_RE exhibit O(n^2) behaviour on adversarial
    # lines (many dot-separated tokens).  Processing line-by-line with a
    # length cap keeps worst-case bounded.
    result = _apply_line_safe_regexes(result)

    return result


def _replace_hostname(m: re.Match) -> str:
    """Callback for _HOSTNAME_RE substitution."""
    host = m.group(0)
    suffix = host.rsplit(".", 1)[-1].lower()
    if suffix in _SAFE_HOSTNAME_SUFFIXES:
        return host
    return "[hostname-redacted]"


def _replace_participant(m: re.Match) -> str:
    """Callback for _PARTICIPANT_ID_RE substitution."""
    token = m.group(0)
    prefix = re.match(r"[A-Za-z]+", token)
    if prefix and prefix.group(0).upper() in _KNOWN_SCIENTIFIC_ABBREVS:
        return token
    return "[participant]"


def _apply_line_safe_regexes(text: str) -> str:
    """Apply email / hostname / PII regexes line-by-line with length cap.

    Lines longer than ``_MAX_LINE_LEN_FOR_REGEX`` are split into chunks
    before regex application to prevent ReDoS on adversarial input.
    """
    lines = text.splitlines()
    out_lines: list[str] = []
    for line in lines:
        if len(line) <= _MAX_LINE_LEN_FOR_REGEX:
            out_lines.append(_redact_line(line))
        else:
            # Process in safe-sized chunks along natural boundaries
            chunks: list[str] = []
            pos = 0
            while pos < len(line):
                end = min(pos + _MAX_LINE_LEN_FOR_REGEX, len(line))
                chunks.append(_redact_line(line[pos:end]))
                pos = end
            out_lines.append("".join(chunks))
    return "\n".join(out_lines)


def _redact_line(segment: str) -> str:
    """Apply all PII regex redactions to a single bounded-length segment."""
    segment = _EMAIL_RE.sub("[email-redacted]", segment)
    segment = _IPV4_RE.sub("[ip-redacted]", segment)
    segment = _PHONE_RE.sub("[phone-redacted]", segment)
    segment = _SSN_RE.sub("[ssn-redacted]", segment)
    segment = _MRN_RE.sub("[mrn-redacted]", segment)
    segment = _GRANT_RE.sub("[grant-redacted]", segment)
    segment = _HOSTNAME_RE.sub(_replace_hostname, segment)
    segment = _PARTICIPANT_ID_RE.sub(_replace_participant, segment)
    return segment


# ── 2. sanitize_llm_log ──────────────────────────────────────────────

def sanitize_llm_log(
    llm_jsonl_path: Path,
    id_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Read an LLM JSONL log and return sanitized entries.

    Sanitizes ``system_message``, ``response_text``, message content
    strings, and string parameters inside ``tool_calls``.  Preserves
    tool names, token usage, and timing.

    Parameters
    ----------
    llm_jsonl_path : Path
        Path to the JSONL file containing LLM interaction logs.
    id_map : dict[str, str]
        Pseudonymization mapping (see :func:`build_id_map`).

    Returns
    -------
    list[dict[str, Any]]
        Sanitized log entries.  Corrupt JSONL lines are skipped with a
        warning (not included in the result).

    Raises
    ------
    FileNotFoundError
        If *llm_jsonl_path* does not exist.
    """
    llm_jsonl_path = Path(llm_jsonl_path)
    if not llm_jsonl_path.exists():
        raise FileNotFoundError(
            f"LLM log not found: {llm_jsonl_path}"
        )

    entries: list[dict[str, Any]] = []
    raw_text = llm_jsonl_path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping corrupt LLM JSONL line: %s", exc)
            continue

        # Sanitize top-level text fields
        if "system_message" in entry:
            entry["system_message"] = sanitize_text(
                entry["system_message"], id_map
            )
        if "response_text" in entry:
            entry["response_text"] = sanitize_text(
                entry["response_text"], id_map
            )

        # Sanitize messages
        messages = entry.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content")
                if isinstance(content, str):
                    msg["content"] = sanitize_text(content, id_map)
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict):
                            _sanitize_dict_strings(block, id_map)

        # Sanitize tool_calls — redact string parameters only
        tool_calls = entry.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                args = tc.get("arguments") or tc.get("function", {}).get("arguments")
                if isinstance(args, dict):
                    _sanitize_dict_strings(args, id_map)
                elif isinstance(args, str):
                    # Sometimes arguments are JSON-encoded strings
                    tc_key = (
                        "arguments"
                        if "arguments" in tc
                        else "function"
                    )
                    sanitized = sanitize_text(args, id_map)
                    if tc_key == "function" and isinstance(tc.get("function"), dict):
                        tc["function"]["arguments"] = sanitized
                    else:
                        tc["arguments"] = sanitized

        # Sanitize error field
        if isinstance(entry.get("error"), str):
            entry["error"] = sanitize_text(entry["error"], id_map)

        entries.append(entry)

    return entries


def _sanitize_dict_strings(obj: dict | list, id_map: dict[str, str]) -> None:
    """Recursively sanitize string values inside *obj* in-place.

    Only ``dict`` and ``list`` containers are traversed; other types
    are left unchanged.
    """
    if isinstance(obj, dict):
        for key in list(obj.keys()):
            val = obj[key]
            if isinstance(val, str):
                obj[key] = sanitize_text(val, id_map)
            elif isinstance(val, (dict, list)):
                _sanitize_dict_strings(val, id_map)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, str):
                obj[i] = sanitize_text(item, id_map)
            elif isinstance(item, (dict, list)):
                _sanitize_dict_strings(item, id_map)


# ── 3. extract_corrections ───────────────────────────────────────────

def extract_corrections(
    diagnostic_jsonl_path: Path,
    id_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Extract correction gaps between agent decisions and researcher edits.

    Parses ``ai.autonomy.*`` events and ``manual_edit`` / ``undo`` /
    ``redo`` events from the diagnostic JSONL to identify where the
    researcher overrode or corrected the AI agent.

    Parameters
    ----------
    diagnostic_jsonl_path : Path
        Path to the diagnostic JSONL session log.
    id_map : dict[str, str]
        Pseudonymization mapping (see :func:`build_id_map`).

    Returns
    -------
    list[dict[str, Any]]
        Each entry contains ``ts``, ``correction_type``, ``category``,
        ``data`` (sanitized), and optionally ``preceded_by_agent_action``.

    Raises
    ------
    FileNotFoundError
        If *diagnostic_jsonl_path* does not exist.
    """
    diagnostic_jsonl_path = Path(diagnostic_jsonl_path)
    if not diagnostic_jsonl_path.exists():
        raise FileNotFoundError(
            f"Diagnostic log not found: {diagnostic_jsonl_path}"
        )

    corrections: list[dict[str, Any]] = []
    agent_actions: list[dict[str, Any]] = []

    raw_text = diagnostic_jsonl_path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping corrupt diagnostic JSONL line: %s", exc)
            continue

        category = event.get("category", "")
        action = event.get("action", "")

        # Track agent decisions
        if category.startswith("ai.autonomy"):
            agent_actions.append({
                "ts": event.get("ts"),
                "action": action,
                "category": category,
                "data": _sanitize_event_data(event.get("data", {}), id_map),
            })

        # Detect researcher corrections
        if action in ("manual_edit", "undo", "redo"):
            correction = {
                "ts": event.get("ts"),
                "correction_type": action,
                "category": category,
                "data": _sanitize_event_data(event.get("data", {}), id_map),
            }
            # Link to most recent agent action if available
            if agent_actions:
                last_agent = agent_actions[-1]
                correction["preceded_by_agent_action"] = {
                    "ts": last_agent["ts"],
                    "action": last_agent["action"],
                    "category": last_agent["category"],
                }
            corrections.append(correction)

    return corrections


def _sanitize_event_data(
    data: Any,
    id_map: dict[str, str],
) -> Any:
    """Return a sanitized deep copy of event data."""
    if isinstance(data, str):
        return sanitize_text(data, id_map)
    if isinstance(data, dict):
        return {
            k: _sanitize_event_data(v, id_map)
            for k, v in data.items()
        }
    if isinstance(data, list):
        return [_sanitize_event_data(item, id_map) for item in data]
    return data


# ── 4. build_id_map ──────────────────────────────────────────────────

def build_id_map(study: Any) -> dict[str, str]:
    """Build a pseudonymization map from the study model.

    Maps participant IDs to ``P001``, ``P002``, etc.; session labels to
    ``S001``, ``S002``; real recording IDs to ``R001``, ``R002``; and unfilled
    designed slot IDs to ``U001``, ``U002`` so they are redacted without
    inflating recording or session counts.

    Parameters
    ----------
    study : StudyFile
        The study model instance.

    Returns
    -------
    dict[str, str]
        Mapping of original identifiers to pseudonyms.
    """
    id_map: dict[str, str] = {}

    p_idx = 0
    s_idx = 0
    r_idx = 0
    slot_idx = 0
    from nova_services.study_model import is_unfilled_builder_slot

    participants = getattr(study, "participants", {})
    for pid, participant in participants.items():
        # Map participant ID
        if pid and pid not in id_map:
            p_idx += 1
            id_map[pid] = f"P{p_idx:03d}"
        # Also map the .id attribute if different from the dict key
        part_id = getattr(participant, "id", None)
        if part_id and part_id not in id_map:
            p_idx += 1
            id_map[part_id] = f"P{p_idx:03d}"

        sessions = getattr(participant, "sessions", {})
        for slabel, session in sessions.items():
            if slabel and slabel not in id_map:
                s_idx += 1
                id_map[slabel] = f"S{s_idx:03d}"

            recordings = getattr(session, "recordings", [])
            for rec in recordings:
                rec_id = getattr(rec, "id", None)
                if rec_id and rec_id not in id_map:
                    is_unfilled = bool(is_unfilled_builder_slot(study, rec))
                    if is_unfilled:
                        slot_idx += 1
                        id_map[rec_id] = f"U{slot_idx:03d}"
                    else:
                        r_idx += 1
                        id_map[rec_id] = f"R{r_idx:03d}"

    return id_map


# ── 5. export_worklog ────────────────────────────────────────────────

def export_worklog(
    study: Any,
    app_state: Any,
    output_path: str | Path,
    *,
    researcher_acknowledged: bool = False,
) -> Path:
    """Build a ``.nova-worklog.zip`` with sanitized data for sharing.

    Parameters
    ----------
    study : StudyFile
        The loaded study model.
    app_state : AppState
        Current application state (used for outcome summaries).
    output_path : str | Path
        Destination path for the zip file.
    researcher_acknowledged : bool
        Must be ``True`` to confirm the researcher reviewed the preview
        and consents to sharing.

    Returns
    -------
    Path
        The final path of the written zip file.

    Raises
    ------
    ValueError
        If *researcher_acknowledged* is ``False``.
    FileNotFoundError
        If required report files are missing.
    """
    try:
        diag.event("ai.worklog.export_started")
    except Exception:
        pass

    if not researcher_acknowledged:
        raise ValueError(
            "Researcher must review the worklog preview and acknowledge "
            "before exporting.  Set researcher_acknowledged=True after "
            "the preview dialog is confirmed."
        )

    output_path = Path(output_path)
    id_map = build_id_map(study)

    # ── Sanitize LLM log ──
    if not _LLM_LOG_PATH.exists():
        raise FileNotFoundError(
            f"LLM log not found at {_LLM_LOG_PATH}. "
            "Run at least one AI session before exporting."
        )
    sanitized_llm = sanitize_llm_log(_LLM_LOG_PATH, id_map)

    # ── Extract corrections from diagnostic log ──
    diagnostic_path = _resolve_diagnostic_path()
    corrections = extract_corrections(diagnostic_path, id_map)

    # ── Build outcome summaries (no raw signal values) ──
    outcomes = _build_outcomes(app_state, id_map)

    # ── Acknowledgement record ──
    acknowledgement = {
        "acknowledged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "researcher_confirmed_review": True,
        "note": (
            "The researcher confirmed they reviewed the worklog preview "
            "and consented to sharing this sanitized data."
        ),
    }

    # ── Extract decision events from diagnostic log ──
    decision_events = _extract_decision_events(diagnostic_path, id_map)

    # ── Manifest ──
    manifest = {
        "format": "nova-worklog",
        "format_version": _FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_name": sanitize_text(
            getattr(study, "study_name", ""), id_map
        ),
        "llm_entries_count": len(sanitized_llm),
        "corrections_count": len(corrections),
        "decision_events_count": len(decision_events),
    }

    # ── Package into zip (atomic write via temp file) ──
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        suffix=".tmp", dir=output_dir,
    )
    os.close(fd)
    try:
        with zipfile.ZipFile(
            tmp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zf:
            zf.writestr(
                "manifest.json",
                json.dumps(manifest, indent=2, ensure_ascii=False),
            )
            zf.writestr(
                "acknowledgement.json",
                json.dumps(acknowledgement, indent=2, ensure_ascii=False),
            )
            zf.writestr(
                "llm_interactions.jsonl",
                "\n".join(
                    json.dumps(e, ensure_ascii=False) for e in sanitized_llm
                )
                + "\n"
                if sanitized_llm
                else "",
            )
            zf.writestr(
                "corrections.json",
                json.dumps(corrections, indent=2, ensure_ascii=False),
            )
            zf.writestr(
                "outcomes.json",
                json.dumps(outcomes, indent=2, ensure_ascii=False),
            )
            zf.writestr(
                "decisions.jsonl",
                "\n".join(
                    json.dumps(e, ensure_ascii=False) for e in decision_events
                )
                + "\n"
                if decision_events
                else "",
            )
        os.replace(tmp_path, output_path)
    except BaseException:
        # Clean up partial temp file on any failure
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    try:
        diag.event("ai.worklog.export_complete", {
            "llm_count": len(sanitized_llm),
            "corrections_count": len(corrections),
        })
    except Exception:
        pass

    logger.info("Worklog exported to %s", output_path)
    return output_path


# ── 6. import_worklog ────────────────────────────────────────────────

def import_worklog(
    worklog_path: str | Path,
    memory_store: Any,
) -> int:
    """Import a shared worklog into repository memory.

    Reads corrections from the archive and promotes them to repository
    memory entries via ``memory_store.promote_to_repository()``.

    Parameters
    ----------
    worklog_path : str | Path
        Path to a ``.nova-worklog.zip`` file.
    memory_store : AutonomyMemory
        The memory store to write into.

    Returns
    -------
    int
        Number of memory entries created or updated.

    Raises
    ------
    FileNotFoundError
        If *worklog_path* does not exist.
    ValueError
        If the zip is not a valid worklog archive.
    """
    try:
        diag.event("ai.worklog.import_started")
    except Exception:
        pass

    worklog_path = Path(worklog_path)
    if not worklog_path.exists():
        raise FileNotFoundError(f"Worklog not found: {worklog_path}")

    with zipfile.ZipFile(worklog_path, "r") as zf:
        names = zf.namelist()

        # ── Zip bomb guard: validate decompressed sizes before reading ──
        total_uncompressed = 0
        for info in zf.infolist():
            if info.file_size > _MAX_ZIP_ENTRY_BYTES:
                raise ValueError(
                    f"Worklog entry {info.filename!r} exceeds maximum "
                    f"decompressed size ({info.file_size:,} bytes > "
                    f"{_MAX_ZIP_ENTRY_BYTES:,} bytes)"
                )
            total_uncompressed += info.file_size
        if total_uncompressed > _MAX_ZIP_TOTAL_BYTES:
            raise ValueError(
                f"Worklog total decompressed size exceeds limit "
                f"({total_uncompressed:,} bytes > "
                f"{_MAX_ZIP_TOTAL_BYTES:,} bytes)"
            )

        if "manifest.json" not in names:
            raise ValueError(
                f"Invalid worklog archive: missing manifest.json in {worklog_path}"
            )

        # Validate researcher acknowledgement
        if "acknowledgement.json" not in names:
            raise ValueError("Worklog missing researcher acknowledgement")
        ack = json.loads(zf.read("acknowledgement.json").decode("utf-8"))
        if "acknowledged_at" not in ack:
            raise ValueError("Worklog missing researcher acknowledgement")

        manifest = json.loads(
            zf.read("manifest.json").decode("utf-8")
        )
        if manifest.get("format") != "nova-worklog":
            raise ValueError(
                f"Invalid worklog format: expected 'nova-worklog', "
                f"got {manifest.get('format')!r}"
            )

        if "corrections.json" in names:
            corrections_raw = zf.read("corrections.json").decode("utf-8")
            corrections = json.loads(corrections_raw)
        else:
            corrections = []

    # ── Sanitize and validate correction fields before storing ──
    # Only allow known correction_type values to prevent prompt injection
    # via crafted correction metadata that ends up in agent memory.
    _ALLOWED_CORRECTION_TYPES = frozenset({
        "manual_edit", "undo", "redo", "unknown",
    })
    _MAX_FIELD_LEN = 200  # Truncate long values to prevent injection payloads

    promoted = 0
    correction_groups: dict[str, dict[str, Any]] = {}
    archive_ref = hashlib.sha256(
        str(worklog_path.resolve()).encode("utf-8", "replace")
    ).hexdigest()[:16]
    for correction_index, correction in enumerate(corrections):
        raw_type = correction.get("correction_type") or "unknown"
        raw_type = str(raw_type)
        # Sanitize: only allow known types, otherwise map to "unknown"
        correction_type = (
            raw_type if raw_type in _ALLOWED_CORRECTION_TYPES else "unknown"
        )

        preceded_by = correction.get("preceded_by_agent_action", {})
        if not isinstance(preceded_by, dict):
            preceded_by = {}
        raw_action = str(preceded_by.get("action", "unknown"))
        # Truncate and strip control characters from action field
        agent_action = re.sub(
            r"[^\x20-\x7E]", "", raw_action[:_MAX_FIELD_LEN]
        )

        raw_category = str(correction.get("category", "unknown"))
        category = re.sub(
            r"[^\x20-\x7E]", "", raw_category[:_MAX_FIELD_LEN]
        )

        base_key = f"worklog_correction_{correction_type}_{agent_action}"
        group = correction_groups.setdefault(base_key, {
            "correction_type": correction_type,
            "agent_action": agent_action,
            "categories": set(),
            "refs": [],
        })
        group["categories"].add(category)
        group["refs"].append(
            f"worklog:{archive_ref}:correction:{correction_index}"
        )

    for key, group in correction_groups.items():
        refs = list(group["refs"])
        if len(refs) < 2:
            continue
        categories = sorted(str(item) for item in group["categories"])
        content = (
            f"Researcher corrections followed agent action "
            f"'{group['agent_action']}' on {len(refs)} occasions. "
            f"Categories observed: {', '.join(categories[:10])}."
        )
        memory_store.promote_to_repository(
            key=key,
            content=content,
            tags=["worklog", "correction", group["correction_type"]],
            source_run=f"worklog_import_{worklog_path.stem}",
            evidence_refs=refs,
            limitations=(
                "Local repeated worklog observations only; not independent "
                "scientific validation and may be study-specific."
            ),
        )
        promoted += 1

    # ── Import LLM interaction patterns ──
    promoted += _import_llm_patterns(worklog_path, memory_store)

    # ── Import decision patterns ──
    promoted += _import_decision_patterns(worklog_path, memory_store)

    try:
        diag.event("ai.worklog.import_complete", {
            "entries_promoted": promoted,
        })
    except Exception:
        pass

    logger.info(
        "Imported %d total memory entries from worklog %s",
        promoted, worklog_path.name,
    )
    return promoted


# ── 6b. LLM and decision pattern helpers for import_worklog ──────────


def _import_llm_patterns(
    worklog_path: Path,
    memory_store: Any,
) -> int:
    """Extract tool usage patterns from llm_interactions.jsonl and store them.

    Counts how often each tool was called and how often it resulted in an
    error, then creates one aggregated repository memory entry per tool
    that was used more than once.

    Returns the number of memory entries created.
    """
    worklog_path = Path(worklog_path)
    with zipfile.ZipFile(worklog_path, "r") as zf:
        if "llm_interactions.jsonl" not in zf.namelist():
            return 0
        raw = zf.read("llm_interactions.jsonl").decode("utf-8")

    # Aggregate: tool_name -> {calls, errors}
    tool_stats: dict[str, dict[str, int]] = {}
    corrupt_lines = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            corrupt_lines += 1
            continue
        for tc in entry.get("tool_calls", []):
            if not isinstance(tc, dict):
                continue
            name = tc.get("name") or tc.get("function", {}).get("name", "")
            if not name:
                continue
            stats = tool_stats.setdefault(name, {"calls": 0, "errors": 0})
            stats["calls"] += 1
        # Count errors at the interaction level
        if entry.get("error"):
            # Attribute to the last tool called in this interaction, if any
            tcs = entry.get("tool_calls", [])
            if tcs and isinstance(tcs[-1], dict):
                last_name = (
                    tcs[-1].get("name")
                    or tcs[-1].get("function", {}).get("name", "")
                )
                if last_name and last_name in tool_stats:
                    tool_stats[last_name]["errors"] += 1

    if corrupt_lines:
        logger.warning(
            "Skipped %d corrupt line(s) in llm_interactions.jsonl from %s; "
            "tool-effectiveness counts are undercounted.",
            corrupt_lines,
            worklog_path,
        )

    promoted = 0
    for tool_name, stats in tool_stats.items():
        if stats["calls"] < 2:
            continue
        error_rate = stats["errors"] / stats["calls"] if stats["calls"] else 0
        effectiveness = "reliable" if error_rate < 0.1 else (
            "sometimes fails" if error_rate < 0.5 else "frequently fails"
        )
        key = f"worklog_tool_effectiveness_{tool_name}"
        content = (
            f"Tool '{tool_name}' was called {stats['calls']} times "
            f"with {stats['errors']} errors ({effectiveness})."
        )
        memory_store.promote_to_repository(
            key=key,
            content=content,
            tags=["worklog", "tool_effectiveness", tool_name],
            source_run=f"worklog_import_{worklog_path.stem}",
            evidence_refs=[
                "worklog:"
                + hashlib.sha256(
                    str(worklog_path.resolve()).encode("utf-8", "replace")
                ).hexdigest()[:16]
                + f":tool:{tool_name}:{index}"
                for index in range(min(stats["calls"], 50))
            ],
            limitations=(
                "Observed call/error metadata from one local worklog archive; "
                "does not establish tool correctness or general reliability."
            ),
        )
        promoted += 1

    return promoted


def _import_decision_patterns(
    worklog_path: Path,
    memory_store: Any,
) -> int:
    """Extract decision patterns from decisions.jsonl and store them.

    Counts occurrences of each (action, level) pair and creates one
    aggregated repository memory entry per recurring pattern (2+ occurrences).

    Returns the number of memory entries created.
    """
    worklog_path = Path(worklog_path)
    with zipfile.ZipFile(worklog_path, "r") as zf:
        if "decisions.jsonl" not in zf.namelist():
            return 0
        raw = zf.read("decisions.jsonl").decode("utf-8")

    # Aggregate: (action, level) -> count
    pattern_counts: dict[tuple[str, str], int] = {}
    corrupt_lines = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            corrupt_lines += 1
            continue
        action = event.get("action", "unknown")
        level = event.get("level", "info")
        pattern_counts[(action, level)] = pattern_counts.get(
            (action, level), 0
        ) + 1

    if corrupt_lines:
        logger.warning(
            "Skipped %d corrupt line(s) in decisions.jsonl from %s; "
            "decision-pattern counts are undercounted.",
            corrupt_lines,
            worklog_path,
        )

    promoted = 0
    for (action, level), count in pattern_counts.items():
        if count < 2:
            continue
        # Sanitize action for use as key
        safe_action = re.sub(r"[^\w]", "_", action)[:100]
        key = f"worklog_decision_pattern_{safe_action}_{level}"
        content = (
            f"Decision '{action}' (level={level}) occurred {count} times. "
            f"This is a recurring pattern that may warrant a standing rule."
        )
        memory_store.promote_to_repository(
            key=key,
            content=content,
            tags=["worklog", "decision_pattern", action],
            source_run=f"worklog_import_{worklog_path.stem}",
            evidence_refs=[
                "worklog:"
                + hashlib.sha256(
                    str(worklog_path.resolve()).encode("utf-8", "replace")
                ).hexdigest()[:16]
                + f":decision:{safe_action}:{index}"
                for index in range(min(count, 50))
            ],
            limitations=(
                "Repeated local decision-log occurrences are observational "
                "and may reflect one study or workflow configuration."
            ),
        )
        promoted += 1

    return promoted


# ── 7. preview_worklog ───────────────────────────────────────────────

def preview_worklog(study: Any, app_state: Any) -> dict[str, Any]:
    """Generate a preview of what would be exported, without creating a zip.

    Parameters
    ----------
    study : StudyFile
        The loaded study model.
    app_state : AppState
        Current application state.

    Returns
    -------
    dict[str, Any]
        Preview information including counts and sample entries.

    Raises
    ------
    FileNotFoundError
        If required report files are missing.
    """
    id_map = build_id_map(study)

    # LLM log summary
    llm_summary: dict[str, Any] = {"available": False, "entry_count": 0}
    if _LLM_LOG_PATH.exists():
        sanitized_llm = sanitize_llm_log(_LLM_LOG_PATH, id_map)
        llm_summary["available"] = True
        llm_summary["entry_count"] = len(sanitized_llm)
        if sanitized_llm:
            # Include first entry as a sample
            sample = sanitized_llm[0].copy()
            # Truncate long fields for preview
            if isinstance(sample.get("system_message"), str):
                sm = sample["system_message"]
                if len(sm) > 200:
                    sample["system_message"] = sm[:200] + "..."
            if isinstance(sample.get("response_text"), str):
                rt = sample["response_text"]
                if len(rt) > 200:
                    sample["response_text"] = rt[:200] + "..."
            llm_summary["sample_entry"] = sample

    # Corrections summary
    corrections_summary: dict[str, Any] = {
        "available": False,
        "correction_count": 0,
    }
    try:
        diagnostic_path = _resolve_diagnostic_path()
        corrections = extract_corrections(diagnostic_path, id_map)
        corrections_summary["available"] = True
        corrections_summary["correction_count"] = len(corrections)
        # Summarize correction types
        type_counts: dict[str, int] = {}
        for c in corrections:
            ct = c.get("correction_type", "unknown")
            type_counts[ct] = type_counts.get(ct, 0) + 1
        corrections_summary["by_type"] = type_counts
    except FileNotFoundError:
        corrections_summary["error"] = "Diagnostic log not available"

    # Outcomes summary
    outcomes = _build_outcomes(app_state, id_map)

    # ID map summary (show what gets pseudonymized)
    id_map_summary = {
        "participant_count": sum(
            1 for v in id_map.values() if v.startswith("P")
        ),
        "session_count": sum(
            1 for v in id_map.values() if v.startswith("S")
        ),
        "recording_count": sum(
            1 for v in id_map.values() if v.startswith("R")
        ),
    }

    return {
        "llm_interactions": llm_summary,
        "corrections": corrections_summary,
        "outcomes": outcomes,
        "pseudonymization": id_map_summary,
    }


# ── Internal helpers ─────────────────────────────────────────────────

def _resolve_diagnostic_path() -> Path:
    """Read the diagnostic pointer file and return the JSONL path.

    Raises
    ------
    FileNotFoundError
        If the pointer file or the referenced JSONL does not exist.
    """
    if not _DIAGNOSTIC_POINTER.exists():
        raise FileNotFoundError(
            f"Diagnostic pointer not found at {_DIAGNOSTIC_POINTER}. "
            "No diagnostic session has been recorded yet."
        )
    diagnostic_path = Path(
        _DIAGNOSTIC_POINTER.read_text(encoding="utf-8").strip()
    )
    if not diagnostic_path.exists():
        raise FileNotFoundError(
            f"Diagnostic JSONL not found at {diagnostic_path} "
            f"(referenced by {_DIAGNOSTIC_POINTER})."
        )
    return diagnostic_path


def _build_outcomes(
    app_state: Any,
    id_map: dict[str, str],
) -> dict[str, Any]:
    """Build outcome summaries from app state (no raw signal values)."""
    outcomes: dict[str, Any] = {}

    # Signal categories
    signal_registry = getattr(app_state, "signal_registry", None)
    if signal_registry is not None:
        categories = getattr(signal_registry, "categories", None)
        if callable(categories):
            try:
                outcomes["signal_categories"] = categories()
            except Exception as exc:
                logger.warning("Failed to retrieve signal categories: %s", exc)
                outcomes["signal_categories"] = []
        elif isinstance(categories, (list, dict)):
            outcomes["signal_categories"] = categories

    # Reviews / QC summary
    qc_state = getattr(app_state, "qc_state", None)
    if qc_state is not None:
        reviews = getattr(qc_state, "reviews", None)
        if isinstance(reviews, dict):
            outcomes["qc_review_count"] = len(reviews)
        flags = getattr(qc_state, "flags", None)
        if flags is not None:
            try:
                import numpy as np

                if hasattr(flags, "__len__"):
                    total = len(flags)
                    flagged = int(np.count_nonzero(flags)) if total > 0 else 0
                    outcomes["qc_flags"] = {
                        "total_points": total,
                        "flagged_points": flagged,
                        "flag_rate": round(flagged / total, 4) if total > 0 else 0.0,
                    }
            except ImportError:
                logger.warning("numpy not available — QC flag summary omitted from outcomes")

    # Burden statistics (segment counts, not values)
    segments = getattr(app_state, "segments", None)
    if isinstance(segments, list):
        outcomes["segment_count"] = len(segments)
    elif isinstance(segments, dict):
        outcomes["segment_count"] = len(segments)

    # Detection summary
    detection = getattr(app_state, "detection_result", None)
    if detection is not None:
        outlier_count = getattr(detection, "outlier_count", None)
        if outlier_count is not None:
            outcomes["outliers_detected"] = outlier_count
        total = getattr(detection, "total_count", None)
        if total is not None:
            outcomes["total_points"] = total

    return outcomes


def _extract_decision_events(
    diagnostic_jsonl_path: Path,
    id_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Extract decision.* events from the diagnostic log."""
    events: list[dict[str, Any]] = []

    raw_text = diagnostic_jsonl_path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.warning("Skipping corrupt decision JSONL line: %s", exc)
            continue

        category = event.get("category", "")
        if category.startswith("decision"):
            events.append({
                "ts": event.get("ts"),
                "action": event.get("action", ""),
                "level": event.get("level", ""),
                "data": _sanitize_event_data(event.get("data", {}), id_map),
            })

    return events
