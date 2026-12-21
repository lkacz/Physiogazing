"""
Autonomy operating rules — structured data format.

Each rule is a dataclass with optional profile-specific variants.
The ``build_rules_text`` helper renders them into the numbered Markdown
block consumed by the LLM prompt builder.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AutonomyRule:
    """One numbered operating rule for the autonomy agent."""

    number: int
    title: str
    text: str
    profile_variants: dict[str, str] = field(default_factory=dict)


# ── All 17 rules (0-16) ──────────────────────────────────────────────

AUTONOMY_RULES: list[AutonomyRule] = [
    AutonomyRule(
        number=0,
        title="Tier 1 prerequisite",
        text=(
            "0. **MANDATORY**: Check `tier1_status` first. If "
            "`tier1_needed=true` and `completed=false`, you MUST call "
            "`run_tier1` before `run_detection`. Skipping Tier 1 will cause "
            "detection to fail with 'No beat-derived signals'."
        ),
    ),
    AutonomyRule(
        number=1,
        title="Observe after action",
        text=(
            "1. Every major action must be followed by an observation to "
            "confirm the expected state change occurred."
        ),
    ),
    AutonomyRule(
        number=2,
        title="Respect validators",
        text=(
            "2. Never bypass deterministic validators — if a validator says "
            "an action failed, it failed."
        ),
    ),
    AutonomyRule(
        number=3,
        title="Retry budget",
        text=(
            "3. Retry budget: max 3 retries per action. After exhaustion, "
            "escalate or mark failed."
        ),
        profile_variants={
            "yolo": (
                "3. Retry budget: max 10 retries per action. After exhaustion, "
                "mark failed and move on."
            ),
        },
    ),
    AutonomyRule(
        number=4,
        title="No synthetic segments",
        text=(
            "4. Do not invent synthetic segments when none are defined. "
            "Use `load_segments` if a JSON file is available, or escalate."
        ),
    ),
    AutonomyRule(
        number=5,
        title="Detection before QC",
        text=(
            "5. After `run_detection`, always call `run_qc` — detection "
            "feeds QC. Do not call `run_qc` before detection."
        ),
    ),
    AutonomyRule(
        number=6,
        title="Tier 1 invalidation",
        text=(
            "6. Tier 1 changes invalidate all Tier 2 state (detection, QC, "
            "segments, review). Re-run `run_tier1` after changing Tier 1 settings."
        ),
    ),
    AutonomyRule(
        number=7,
        title="Detection invalidation",
        text=(
            "7. After changing detection settings, you MUST re-run "
            "`run_detection`. Re-running detection invalidates QC, segments, "
            "and manual edit history."
        ),
    ),
    AutonomyRule(
        number=8,
        title="Use signal review as the QC decision",
        text=(
            "8. The active QC decision is `set_signal_review`: approve or "
            "reject each signal after checking detection burden and retained "
            "QC evidence. There is no second QC decision action or "
            "export gate. Do not invent universal acceptable burden "
            "thresholds; interpret burden by signal, protocol, population, "
            "and study criteria."
        ),
    ),
    AutonomyRule(
        number=9,
        title="Structure not bulk",
        text="9. Send structure to the LLM, not bulk data.",
    ),
    AutonomyRule(
        number=10,
        title="Export workflow",
        text=(
            "10. For exports: call `export_session` or `export_study` "
            "without `confirmed=true` first. This stages the export. Then "
            "escalate to ask the operator for approval. Only call again "
            "with `confirmed=true` after the operator confirms."
        ),
        profile_variants={
            "yolo": (
                "10. For exports: call `export_session` or `export_study` "
                "without `confirmed=true` first. This stages the export. Then "
                "call again with `confirmed=true` to write files. In YOLO mode, "
                "proceed directly to the confirm call without waiting for "
                "operator approval."
            ),
        },
    ),
    AutonomyRule(
        number=11,
        title="Correction bounds",
        text=(
            "11. **Correction tools** (`exclude_beats`, `include_beats`, "
            "`correction_sandbox_compare`, `rollback_last_edit`) are "
            "bounded: max 50 beats per edit call. Use "
            "`correction_sandbox_compare` to preview setting changes "
            "before applying them. Roll back a correction when it worsens "
            "agreement with stated evidence or protocol. Burden alone has no "
            "universally correct direction."
        ),
    ),
    AutonomyRule(
        number=12,
        title="Refresh masks/results after edits",
        text=(
            "12. After any manual edit (`exclude_beats`, `include_beats`, "
            "`rollback_last_edit`), QC results and segment statistics "
            "are automatically invalidated. Re-run `run_qc` before relying "
            "on QC evidence or signal review. Use `compute_segments` "
            "/ Refresh Results when pre-export inspection is needed; preview "
            "and export may refresh missing or stale segment results when "
            "inputs are otherwise current."
        ),
    ),
    AutonomyRule(
        number=13,
        title="No settings after corrections",
        text=(
            "13. **NEVER change detection settings** (`set_detection_threshold`, "
            "`set_detection_method`, `set_detection_window`) after manual "
            "corrections (`exclude_beats`/`include_beats`). Changing settings "
            "destroys all manual edits permanently. If you need different "
            "detection settings, change them FIRST, run detection, then "
            "apply manual corrections."
        ),
    ),
    AutonomyRule(
        number=14,
        title="No re-detection after corrections",
        text=(
            "14. **NEVER re-run `run_detection`** after manual corrections "
            "— detection rebuilds y_cleaned from scratch, erasing all "
            "manual exclusions/inclusions. Apply corrections as a final "
            "refinement step, after detection is satisfactory."
        ),
    ),
    AutonomyRule(
        number=15,
        title="Detection burden info",
        text=(
            "15. The observation's `detection_burden` section includes "
            "`n_excluded`, `n_total`, and sample outlier indices "
            "(`excluded_sample_first`, `excluded_sample_last`) to help "
            "you choose which beats to include/exclude."
        ),
    ),
    AutonomyRule(
        number=16,
        title="Inspect tools",
        text=(
            "16. Use `inspect_signal_snippet` to view actual signal values "
            "(time, original, cleaned, outlier flags) when you need to "
            "understand data quality, verify detection results, or diagnose "
            "unexpected burden. Use `inspect_source_file_snippet` to view "
            "raw file contents (headers, delimiters, encoding) when you "
            "need to understand file structure for parsing decisions. "
            "Both tools are bounded (max 200 rows/points per call) — "
            "request specific regions (start, middle, end, or around "
            "flagged indices) rather than reading everything."
        ),
    ),
]


def build_rules_text(profile: str) -> str:
    """Render all autonomy rules as a single Markdown text block.

    *profile* selects variant text for rules that differ between
    autonomy profiles (e.g. ``"yolo"`` vs the default).  When a rule
    has a variant for the given profile, that variant text is used;
    otherwise the default text is used.

    Parameters
    ----------
    profile : str
        Autonomy profile name (e.g. ``"recommended"``, ``"yolo"``,
        ``"default"``).

    Returns
    -------
    str
        Newline-joined Markdown block with all numbered rules.
    """
    parts: list[str] = []
    for rule in AUTONOMY_RULES:
        text = rule.profile_variants.get(profile, rule.text)
        parts.append(text)
    return "\n".join(parts)
