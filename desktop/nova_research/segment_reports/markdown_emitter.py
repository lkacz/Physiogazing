"""
Markdown report generation for segment analysis results.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from nova_research.segment_reports.report_utils import (
    LITERATURE_REFERENCES,
    format_value as _format_value,
    json_safe as _json_safe,
    sanitise_stats as _sanitise_stats,
)


def _md_escape(text: str) -> str:
    """Escape characters that break Markdown table structure."""
    return text.replace("|", "\\|").replace("*", "\\*")


def _md_escape_notes(text: str) -> str:
    """Escape characters in free-text notes for safe markdown rendering.

    More aggressive than :func:`_md_escape` — also escapes brackets,
    backticks, hashes, and underscores that could break inline formatting.
    """
    for ch in ("|", "*", "[", "]", "`", "#", "_"):
        text = text.replace(ch, f"\\{ch}")
    return text


_SEGMENT_META_KEYS = frozenset({
    "segment_label",
    "start_sec",
    "stop_sec",
    "duration_sec",
})


def _single_segment_markdown(stats: Dict[str, Any], precision: int | None = None) -> str:
    """Render one segment as a Markdown table.

    Segment metadata keys (``segment_label``, ``start_sec``, etc.) are
    excluded because they are rendered in a dedicated header line.
    """
    lines = ["| Metric | Value |", "|--------|-------|"]
    for key, val in stats.items():
        if key in _SEGMENT_META_KEYS:
            continue
        display = _format_value(val, precision=precision, key=key)
        lines.append(f"| {_md_escape(str(key))} | {_md_escape(str(display))} |")
    return "\n".join(lines)


def generate_segment_report(
    segment_stats: Dict[str, Any],
    format: str = "dict",
) -> Dict[str, Any] | str:
    """Generate a single-segment report.

    Parameters
    ----------
    segment_stats : dict
        Statistics dictionary.
    format : str
        ``"dict"``, ``"json"``, ``"markdown"``, or ``"html"``.
    """
    safe = _sanitise_stats(segment_stats)

    if format == "dict":
        return safe
    if format == "json":
        return json.dumps(safe, indent=2, ensure_ascii=False)
    if format == "markdown":
        return _single_segment_markdown(safe)
    if format == "html":
        from nova_research.segment_reports.html_emitter import format_html_report
        return format_html_report([segment_stats])

    raise ValueError(f"Unsupported format: {format!r}")


def format_markdown_report(
    stats_list: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    *,
    precision: int | None = None,
) -> str:
    """Generate a Markdown report spanning multiple segments."""
    if metadata is None:
        metadata = {}

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = ["# NOVA Segment Report", ""]

    if metadata:
        for k, v in metadata.items():
            lines.append(f"- **{_md_escape(str(k))}**: {_md_escape(str(v))}")
        lines.append("")

    for idx, stats in enumerate(stats_list):
        safe = _sanitise_stats(stats)
        seg_label = safe.get("segment_label", f"Segment {idx + 1}")
        lines.append(f"## {seg_label}")
        lines.append("")

        # Render segment boundary metadata in a compact line before the
        # stats table.
        start = safe.get("start_sec")
        stop = safe.get("stop_sec")
        dur = safe.get("duration_sec")
        if start is not None or stop is not None or dur is not None:
            meta_parts: list[str] = []
            if start is not None:
                meta_parts.append(f"Start: {_format_value(start, precision=precision, key='start_sec')}s")
            if stop is not None:
                meta_parts.append(f"Stop: {_format_value(stop, precision=precision, key='stop_sec')}s")
            if dur is not None:
                meta_parts.append(f"Duration: {_format_value(dur, precision=precision, key='duration_sec')}s")
            lines.append(f"*{' — '.join(meta_parts)}*")
            lines.append("")

        lines.append(_single_segment_markdown(safe, precision=precision))
        lines.append("")

    # Literature references
    lines.append("## References")
    lines.append("")
    for idx, (_tag, citation) in enumerate(LITERATURE_REFERENCES, 1):
        lines.append(f"{idx}. {citation}")
    lines.append("")

    lines.append(f"---\n*Generated: {timestamp}*")
    return "\n".join(lines)
