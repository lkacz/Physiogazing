"""
Persistent self-improvement insights store.

Accumulates empirical findings across self-improvement runs so that:
1. The coding agent has context from prior iterations
2. The autonomy LLM can retrieve previously observed local strategies
3. Users see actionable recommendations in reports and UI

Repeated titles are local observations, not independent replication or
scientific verification.

Insights are stored at ~/.physiogazing/reports/INSIGHTS.md (human-readable)
and ~/.physiogazing/reports/insights.json (structured, for programmatic use).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from nova_services.app_metadata import profile_directory

from nova_services.diagnostic_recorder import diag

logger = logging.getLogger(__name__)

_NOVA_DIR = profile_directory()
_REPORTS_DIR = _NOVA_DIR / "reports"
_INSIGHTS_MD = _REPORTS_DIR / "INSIGHTS.md"
_INSIGHTS_JSON = _REPORTS_DIR / "insights.json"

_LEGACY_CLAUDE_AUTH_TITLE = "Use OAuth (Claude CLI) instead of API keys"
_LOCAL_AGENT_AUTH_TITLE = (
    "Use local agent CLI auth instead of API keys when available"
)
_LOCAL_AGENT_AUTH_RECOMMENDATION = (
    "For OpenAI/Codex autonomy runs, prefer `--provider codex-cli` so the "
    "planner uses the local Codex/ChatGPT sign-in without a Platform API key. "
    "For direct OpenAI API runs, configure PHYSIOGAZING_OPENAI_API_KEY. For Anthropic API "
    "runs, configure PHYSIOGAZING_ANTHROPIC_API_KEY; Claude Code consumer OAuth credentials "
    "are not Claude Messages API credentials."
)


def _display_insight(insight: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an insight with obsolete wording normalized."""
    display = _migrate_observation_fields(insight)
    if display.get("title") == _LEGACY_CLAUDE_AUTH_TITLE:
        display["title"] = _LOCAL_AGENT_AUTH_TITLE
        display["description"] = (
            "Local agent CLI authentication avoids requiring Physiogazing to "
            "store a Platform key for Codex CLI headless runs. Direct OpenAI "
            "and Anthropic API transports remain API-key-only; Claude Code "
            "consumer OAuth is not reused by Physiogazing."
        )
        display["recommendation"] = _LOCAL_AGENT_AUTH_RECOMMENDATION
    return display


def _migrate_observation_fields(insight: dict[str, Any]) -> dict[str, Any]:
    """Map legacy verification labels to honest local-observation fields.

    The old counter incremented on title deduplication and carried no
    installation, run, study, or independent-evidence identity. It therefore
    cannot support a verification claim.
    """
    migrated = dict(insight)
    if "observation_count" not in migrated:
        try:
            legacy_repeats = max(0, int(migrated.get("verification_count", 0)))
        except (TypeError, ValueError, OverflowError):
            legacy_repeats = 0
        migrated["observation_count"] = legacy_repeats + 1
    if "last_observed_at" not in migrated:
        migrated["last_observed_at"] = (
            migrated.get("verified_at") or migrated.get("found_at")
        )
    migrated.pop("verification_count", None)
    migrated.pop("verified_at", None)
    return migrated


def _load_insights() -> list[dict[str, Any]]:
    """Load existing insights from disk."""
    if not _INSIGHTS_JSON.exists():
        return []
    try:
        data = json.loads(_INSIGHTS_JSON.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [
                _migrate_observation_fields(item)
                for item in data
                if isinstance(item, dict)
            ]
        logger.warning(
            "Insights file %s contains %s instead of a list — treating as empty",
            _INSIGHTS_JSON, type(data).__name__,
        )
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load insights from %s: %s", _INSIGHTS_JSON, exc)
    return []


def _save_insights(insights: list[dict[str, Any]]) -> None:
    """Persist insights to disk (JSON + markdown), atomically."""
    from nova_services.report_writer import atomic_write_text

    _REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        _INSIGHTS_JSON,
        json.dumps(insights, indent=2, default=str) + "\n",
    )
    _write_markdown(insights)


def _write_markdown(insights: list[dict[str, Any]]) -> None:
    """Write human-readable insights markdown."""
    lines = [
        "# Self-Improvement Insights",
        "",
        "Automatically generated local observations from self-improvement runs.",
        "Repeated titles do not establish independent replication, causal",
        "effectiveness, or scientific verification.",
        "",
    ]

    for i, raw_insight in enumerate(insights, 1):
        insight = _display_insight(raw_insight)
        severity = insight.get("severity", "INFO")
        lines.append(f"## {i}. {insight['title']}")
        lines.append("")
        lines.append(f"**Severity**: {severity}  ")
        lines.append(f"**Category**: {insight.get('category', '?')}  ")
        lines.append(f"**Found**: {insight.get('found_at', '?')}  ")
        if insight.get("last_observed_at"):
            lines.append(f"**Last observed**: {insight['last_observed_at']}  ")
        lines.append(
            f"**Local observation count**: {insight.get('observation_count', 1)}  "
        )
        lines.append("")
        lines.append(insight.get("description", ""))
        lines.append("")

        evidence = insight.get("evidence", {})
        if evidence:
            lines.append("**Evidence:**")
            for k, v in evidence.items():
                lines.append(f"- {k}: {v}")
            lines.append("")

        rec = insight.get("recommendation", "")
        if rec:
            lines.append(f"**Recommendation**: {rec}")
            lines.append("")

        lines.append("---")
        lines.append("")

    from nova_services.report_writer import atomic_write_text

    atomic_write_text(_INSIGHTS_MD, "\n".join(lines))


def add_insight(
    title: str,
    description: str,
    *,
    category: str = "general",
    severity: str = "INFO",
    evidence: dict[str, Any] | None = None,
    recommendation: str = "",
    tags: list[str] | None = None,
) -> None:
    """Add a new insight to the persistent store.

    Deduplicates by title -- if an insight with the same title already
    exists, the existing entry's evidence, recommendation, and
    local observation timestamp/count are updated instead of creating a
    duplicate. Title repetition does not establish independent confirmation.

    Parameters
    ----------
    title : str
        Short title used for deduplication.
    description : str
        Detailed description of the insight.
    category : str
        Classification (e.g. ``"general"``, ``"corpus_review"``).
    severity : str
        One of ``"INFO"``, ``"RECOMMENDED"``, ``"IMPORTANT"``.
    evidence : dict[str, Any] | None
        Supporting data (replaces existing evidence on update).
    recommendation : str
        Actionable recommendation text.
    tags : list[str] | None
        Searchable tags.
    """
    insights = _load_insights()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Check for existing insight with same title
    for existing in insights:
        if existing.get("title") == title:
            existing["last_observed_at"] = now
            existing["observation_count"] = max(
                1,
                int(existing.get("observation_count", 1)),
            ) + 1
            if evidence:
                existing["evidence"] = evidence
            if recommendation:
                existing["recommendation"] = recommendation
            _save_insights(insights)
            logger.info("Updated existing insight: %s", title)
            return

    insight = {
        "title": title,
        "description": description,
        "category": category,
        "severity": severity,
        "evidence": evidence or {},
        "recommendation": recommendation,
        "tags": tags or [],
        "found_at": now,
        "last_observed_at": now,
        "observation_count": 1,
    }
    insights.append(insight)
    _save_insights(insights)
    logger.info("Added new insight: %s", title)


def get_insights(
    *,
    category: str | None = None,
    min_severity: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve insights, optionally filtered."""
    insights = _load_insights()
    if category:
        insights = [i for i in insights if i.get("category") == category]
    if min_severity:
        severity_order = {"INFO": 0, "RECOMMENDED": 1, "IMPORTANT": 2}
        min_level = severity_order.get(min_severity, 0)
        insights = [
            i for i in insights
            if severity_order.get(i.get("severity", "INFO"), 0) >= min_level
        ]
    return insights


def get_insights_summary() -> str:
    """Get a compact summary for embedding in system prompts or reports."""
    insights = _load_insights()
    if not insights:
        return ""
    lines = [
        "## Local Insights from Self-Improvement",
        "",
        "Counts below are title-matched local observations, not independent verification.",
        "",
    ]
    for raw_insight in insights:
        insight = _display_insight(raw_insight)
        rec = insight.get("recommendation", "")
        title = insight.get("title", "")
        observed = insight.get("observation_count", 1)
        badge = f" (observed locally {observed}x)"
        lines.append(f"- **{title}**{badge}: {rec}")
    return "\n".join(lines)


def format_insights_for_report() -> str:
    """Format insights for inclusion in self-improve analysis output."""
    insights = _load_insights()
    if not insights:
        return ""
    lines = [
        "",
        "## Local Observed Insights",
        "",
        "Automatically generated findings from prior local runs; repetition "
        "does not establish independence or scientific verification:",
        "",
    ]
    for raw_insight in insights:
        insight = _display_insight(raw_insight)
        severity = insight.get("severity", "INFO")
        title = insight.get("title", "")
        rec = insight.get("recommendation", "")
        observed = insight.get("observation_count", 1)
        lines.append(f"- **[{severity}]** {title}")
        if rec:
            lines.append(f"  {rec}")
        lines.append(f"  *(observed locally {observed}x)*")
    lines.append("")
    return "\n".join(lines)


# ── Corpus review scheduling (Layer 2.3) ─────────────────────────────

_SCIENCE_REFS_DIR = Path(__file__).resolve().parent.parent / "nova_desktop" / "science_refs"
_REVIEW_INTERVAL_DAYS = 180


def check_corpus_review_due() -> bool:
    """Check whether the science reference corpus is due for review.

    Reads ``nova_desktop/science_refs/latest`` to determine the current
    corpus version, then reads the corresponding ``.meta.json`` file to
    check whether ``last_reviewed`` is more than 180 days ago.

    Returns
    -------
    bool
        ``True`` if a review is due (or if the metadata cannot be read).
    """
    latest_file = _SCIENCE_REFS_DIR / "latest"
    if not latest_file.exists():
        logger.warning("science_refs/latest not found — corpus review due")
        return True

    try:
        version = latest_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("Cannot read science_refs/latest: %s", exc)
        return True

    meta_file = _SCIENCE_REFS_DIR / f"{version}.meta.json"
    if not meta_file.exists():
        logger.warning("Meta file %s not found — corpus review due", meta_file.name)
        return True

    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot parse %s: %s", meta_file.name, exc)
        return True

    last_reviewed_str = meta.get("last_reviewed")
    if not last_reviewed_str:
        logger.warning("No last_reviewed in %s — corpus review due", meta_file.name)
        return True

    try:
        last_reviewed = datetime.fromisoformat(last_reviewed_str)
    except ValueError:
        # Might be date-only string (YYYY-MM-DD) — parse as date
        try:
            last_reviewed = datetime.strptime(last_reviewed_str, "%Y-%m-%d")
        except ValueError as exc:
            logger.warning(
                "Cannot parse last_reviewed %r in %s: %s",
                last_reviewed_str, meta_file.name, exc,
            )
            return True

    # Make naive datetime comparable
    if last_reviewed.tzinfo is not None:
        now = datetime.now(timezone.utc)
    else:
        now = datetime.now()

    return (now - last_reviewed) > timedelta(days=_REVIEW_INTERVAL_DAYS)


def record_corpus_review(version: str, changes: str) -> None:
    """Record that a corpus review was performed.

    Updates the ``.meta.json`` for *version* with the current timestamp
    in the ``last_reviewed`` field and adds an insight recording the review.

    Parameters
    ----------
    version : str
        The corpus version that was reviewed (e.g. ``"v1.0.0"``).
    changes : str
        Human-readable summary of what changed or was confirmed.

    Raises
    ------
    FileNotFoundError
        If the meta file for *version* does not exist or cannot be read.
    ValueError
        If the meta file contains corrupt (non-JSON) content.
    """
    meta_file = _SCIENCE_REFS_DIR / f"{version}.meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(
            f"Meta file not found: {meta_file}. "
            f"Cannot record review for version {version!r}."
        )

    try:
        raw = meta_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(
            f"Cannot read meta file {meta_file}: {exc}"
        ) from exc
    try:
        meta = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Corrupt JSON in meta file {meta_file}: {exc}"
        ) from exc

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    meta["last_reviewed"] = now_str
    from nova_services.report_writer import atomic_write_text

    atomic_write_text(meta_file, json.dumps(meta, indent=2) + "\n")
    logger.info("Updated last_reviewed in %s to %s", meta_file.name, now_str)

    try:
        diag.event("ai.self_improve.corpus_review_recorded", {
            "version": version,
        })
    except Exception:
        pass

    add_insight(
        title=f"Corpus review completed: {version}",
        description=(
            f"Science reference corpus version {version} was reviewed. "
            f"Changes: {changes}"
        ),
        category="corpus_review",
        severity="INFO",
        evidence={"version": version, "reviewed_at": now_str},
        recommendation="Next review due in 180 days.",
        tags=["corpus", "review", version],
    )
