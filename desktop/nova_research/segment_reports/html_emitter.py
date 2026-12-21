"""
HTML report generation for segment analysis results.

Styled with embedded CSS, segment cards with stat boxes,
color-coded quality metrics (green >90%, yellow 80-90%, red <80%).

Precision rules
---------------
When *precision* is ``None`` (the default), per-metric precision from
``schema.FLOAT_PRECISION_MAP`` is used so that the HTML report matches
the CSV/XLSX export exactly.  When *precision* is an integer, all floats
use that many decimal places (study-wide override).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from nova_research.segment_reports.report_utils import (
    LITERATURE_REFERENCES,
    sanitise_stats as _sanitise_stats,
)
from nova_research.segment_reports.schema import _resolve_precision


def _html_escape(text: str) -> str:
    """HTML escaping for data values embedded in reports."""
    return (
        text
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


# Keys that carry segment identity metadata, not scientific statistics.
# These are rendered in a dedicated header block and excluded from the
# per-metric stats table to avoid redundancy and confusion.
_SEGMENT_META_KEYS = frozenset({
    "segment_label",
    "start_sec",
    "stop_sec",
    "duration_sec",
})


# Unit label extraction from metric key suffixes
_UNIT_SUFFIXES = {
    "_ms2": "ms\u00b2", "_mmHg2": "mmHg\u00b2",
    "_l_min": "L/min",
    "_ms": "ms", "_Hz": "Hz", "_mmHg": "mmHg",
    "_bpm": "bpm", "_pct": "%", "_ml": "ml",
}


def _extract_unit(key: str) -> str:
    """Return the unit label for *key* based on its suffix, or ``""``."""
    for suffix, unit in _UNIT_SUFFIXES.items():
        if key.endswith(suffix):
            return unit
    return ""


def _strip_unit_suffix(key: str) -> str:
    """Remove the unit-encoding suffix from *key* for cleaner display.

    Example: ``PRV_RMSSD_ms`` -> ``PRV_RMSSD``.
    Returns *key* unchanged when no suffix matches.
    """
    for suffix in _UNIT_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def _format_metric_label(key: str) -> str:
    """Build a human-friendly metric label with unit in parentheses.

    The unit-encoding suffix is stripped from the key name so that the
    unit is shown only once in parentheses (e.g. ``PRV_RMSSD (ms)``
    instead of the redundant ``PRV_RMSSD_ms (ms)``).
    """
    unit = _extract_unit(key)
    if unit:
        return f"{_strip_unit_suffix(key)} ({unit})"
    return key


def _quality_css_class(value: float) -> str:
    """Return a CSS quality class based on a percentage value.

    Thresholds (percentage of valid data):
        >=90% -> quality-good  (green)
        80-90% -> quality-warn (yellow)
        <80%  -> quality-bad   (red)
    """
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return ""
    if value >= 90.0:
        return "quality-good"
    if value >= 80.0:
        return "quality-warn"
    return "quality-bad"


def _format_stat_value(
    key: str,
    val: Any,
    precision: int | None,
) -> str:
    """Format a statistic value using per-metric precision from the schema.

    When *precision* is not ``None`` it acts as a study-wide override.
    Otherwise the per-metric rules in ``schema.FLOAT_PRECISION_MAP`` are
    used, keeping HTML output consistent with CSV/XLSX exports.
    """
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "N/A"
        # Resolve decimal places from the schema so that the HTML report
        # uses the same precision as the CSV/XLSX export.
        if precision is not None:
            prec = precision
        else:
            resolved = _resolve_precision(key)
            prec = resolved if resolved is not None else 3  # default 3dp
        if prec == 0:
            return str(int(round(val)))
        return f"{val:.{prec}f}"
    return str(val)


def _single_segment_html(
    stats: Dict[str, Any],
    precision: int | None = None,
) -> str:
    """Render one segment as an HTML table.

    Segment metadata keys (``segment_label``, ``start_sec``, etc.) are
    excluded because they are rendered in a dedicated header block.
    Percentage metrics receive quality color-coding CSS classes.
    """
    rows = []
    for key, val in stats.items():
        if key in _SEGMENT_META_KEYS:
            continue
        display = _format_stat_value(key, val, precision)
        label = _format_metric_label(key)
        # Apply quality color class to pct_valid (the primary quality indicator)
        css = ""
        if key == "pct_valid" or key.endswith("_pct_valid"):
            css_class = _quality_css_class(val if isinstance(val, (int, float)) else 0)
            if css_class:
                css = f' class="{css_class}"'
        rows.append(
            f"  <tr><td>{_html_escape(label)}</td>"
            f"<td{css}>{_html_escape(display)}</td></tr>"
        )
    table_body = "\n".join(rows)
    return (
        "<table>\n"
        "  <thead><tr><th>Metric</th><th>Value</th></tr></thead>\n"
        "  <tbody>\n"
        f"{table_body}\n"
        "  </tbody>\n"
        "</table>"
    )


def format_html_report(
    stats_list: List[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]] = None,
    *,
    precision: int | None = None,
) -> str:
    """Generate an HTML report spanning multiple segments.

    Parameters
    ----------
    stats_list : list[dict]
        One stats dict per segment.
    metadata : dict, optional
        Top-level metadata (patient, measurement start, etc.).
    precision : int | None
        Decimal places for float values.  ``None`` uses per-metric
        precision from ``schema.FLOAT_PRECISION_MAP`` (matching CSV/XLSX).

    Returns
    -------
    str
        Complete HTML document string.
    """
    if metadata is None:
        metadata = {}

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"en\">",
        "<head>",
        "  <meta charset=\"utf-8\">",
        "  <title>NOVA Segment Report</title>",
        "  <style>",
        "    body { font-family: 'Segoe UI', Arial, sans-serif; margin: 2em; color: #333; }",
        "    h1 { color: #2c5282; }",
        "    h2 { color: #2b6cb0; margin-top: 1.5em; }",
        "    table { border-collapse: collapse; width: 100%; margin-bottom: 1.5em; }",
        "    th, td { border: 1px solid #cbd5e0; padding: 6px 12px; text-align: left; }",
        "    th { background-color: #edf2f7; font-weight: 600; }",
        "    tr:nth-child(even) { background-color: #f7fafc; }",
        "    .meta { background: #ebf8ff; padding: 1em; border-radius: 6px; margin-bottom: 1.5em; }",
        "    .meta dt { font-weight: 600; display: inline; }",
        "    .meta dd { display: inline; margin-left: 0.5em; margin-right: 1.5em; }",
        "    .quality-good { color: #38a169; }",
        "    .quality-warn { color: #d69e2e; }",
        "    .quality-bad { color: #e53e3e; }",
        "    .footer { margin-top: 2em; font-size: 0.85em; color: #718096; }",
        "  </style>",
        "</head>",
        "<body>",
        "  <h1>NOVA Segment Report</h1>",
    ]

    if metadata:
        parts.append("  <div class=\"meta\">")
        parts.append("    <dl>")
        for k, v in metadata.items():
            parts.append(f"      <dt>{_html_escape(str(k))}:</dt><dd>{_html_escape(str(v))}</dd>")
        parts.append("    </dl>")
        parts.append("  </div>")

    for idx, stats in enumerate(stats_list):
        safe = _sanitise_stats(stats)
        seg_label = safe.get("segment_label", f"Segment {idx + 1}")
        parts.append(f"  <h2>{_html_escape(str(seg_label))}</h2>")

        # Render segment boundary metadata in a compact block before
        # the stats table, so that start/stop/duration are visible but
        # do not pollute the scientific metrics table.
        start = safe.get("start_sec")
        stop = safe.get("stop_sec")
        dur = safe.get("duration_sec")
        if start is not None or stop is not None or dur is not None:
            meta_parts: list[str] = []
            if start is not None:
                meta_parts.append(f"Start: {_format_stat_value('start_sec', start, precision)}s")
            if stop is not None:
                meta_parts.append(f"Stop: {_format_stat_value('stop_sec', stop, precision)}s")
            if dur is not None:
                meta_parts.append(f"Duration: {_format_stat_value('duration_sec', dur, precision)}s")
            parts.append(
                f"  <p style=\"color:#4a5568;font-size:0.9em\">"
                f"{' &mdash; '.join(meta_parts)}</p>"
            )

        parts.append(_single_segment_html(safe, precision=precision))

    # Literature references
    parts.append("  <h2>References</h2>")
    parts.append("  <ol>")
    for _tag, citation in LITERATURE_REFERENCES:
        parts.append(f"    <li>{_html_escape(citation)}</li>")
    parts.append("  </ol>")

    parts.extend([
        f"  <div class=\"footer\">Generated: {timestamp}</div>",
        "</body>",
        "</html>",
    ])

    return "\n".join(parts)
