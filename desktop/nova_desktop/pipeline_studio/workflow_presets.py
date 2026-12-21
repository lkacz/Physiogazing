"""Workflow template catalog for Pipeline Studio onboarding.

These templates are intentionally view-oriented.  They do not own scientific
configuration and they do not execute the pipeline.  Pipeline Studio uses them
to explain which existing owner action a user should open first for common
analysis paths.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class WorkflowPreset:
    """A constrained, high-level analysis workflow template."""

    preset_id: str
    title: str
    summary: str
    first_action: str
    steps: tuple[str, ...]
    signal_patterns: tuple[str, ...] = ()
    tier1_categories: tuple[str, ...] = ()
    recommended_tier1_preset: str = ""
    default_detection_profile: str = "Default"
    export_parameter_preset: str = "all"
    direct_apply: bool = True
    notes: tuple[str, ...] = ()

    def detail_lines(self) -> tuple[str, ...]:
        lines = [self.summary]
        lines.extend(self.steps[:4])
        return tuple(lines)


@dataclass(frozen=True)
class WorkflowPresetMatch:
    """Applicability result for one workflow template."""

    preset: WorkflowPreset
    applicable: bool
    matched_signals: tuple[str, ...] = ()
    matched_tier1_categories: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()

    def detail_lines(self) -> tuple[str, ...]:
        lines = list(self.preset.detail_lines())
        if self.matched_signals:
            lines.append(f"Matching signals: {', '.join(self.matched_signals[:4])}")
            hidden = len(self.matched_signals) - 4
            if hidden > 0:
                lines.append(f"+{hidden} more matching signal(s)")
        if self.matched_tier1_categories:
            lines.append(
                "Raw Tier 1 channels: "
                + ", ".join(category.upper() for category in self.matched_tier1_categories)
            )
        if self.missing_requirements:
            lines.extend(self.missing_requirements)
        lines.extend(self.preset.notes[:2])
        return tuple(lines)


WORKFLOW_PRESETS: tuple[WorkflowPreset, ...] = (
    WorkflowPreset(
        preset_id="finapres_hemodynamics",
        title="Finapres Hemodynamics",
        summary="Vendor beat-to-beat BP, HR/IBI, CO/SV cleanup, QC, segments, and export.",
        first_action="signal_selection",
        signal_patterns=(
            r"\bibi\b|ibi\(",
            r"hr\s*ap|basic:hr\s*ap|hr ap\(bpm\)",
            r"(?:fi|re)(?:sys|dia|map)",
            r"\bco\(l/min\)|advanced:co|sv\(ml\)|svr",
        ),
        steps=(
            "Select the vendor beat-derived signals to analyze.",
            "Assign detection profiles with explicit window units.",
            "Run detection, then QC, then approve/reject signals.",
            "Define segments and export with provenance.",
        ),
    ),
    WorkflowPreset(
        preset_id="ecg_hrv",
        title="ECG-Derived HRV/IBI",
        summary="Raw ECG to R peaks, editable events, derived IBI/HR, QC, segments, and export.",
        first_action="tier1_settings",
        signal_patterns=(
            r"derived:.*(?:ibi|hr).*(?:ecg|ekg)",
            r"(?:ibi|hr)[_\s-]*(?:ecg|ekg)",
            r"(?:ecg|ekg)[_\s-]*(?:ibi|hr)",
        ),
        tier1_categories=("ecg",),
        recommended_tier1_preset="ecg_recommended",
        steps=(
            "Choose and run an ECG Tier 1 detector.",
            "Review R peaks and manual peak edits before downstream cleaning.",
            "Select the derived IBI/HR outputs for Tier 2 detection.",
            "Run detection, QC, segments, and export.",
        ),
        notes=("Tier 1 edits invalidate downstream detection, QC, and segment results.",),
    ),
    WorkflowPreset(
        preset_id="ppg_prv",
        title="PPG Pulse-Rate Workflow",
        summary="Raw PPG to pulse peaks, PPI/HR_PPG derivation, Tier 2 cleaning, and export.",
        first_action="tier1_settings",
        signal_patterns=(
            r"\bppi\b|ppi\(",
            r"hr[_\s-]*ppg|ppg[_\s-]*hr",
            r"derived:.*(?:ppi|ppg.*hr|hr.*ppg)",
        ),
        tier1_categories=("ppg",),
        recommended_tier1_preset="ppg_recommended",
        steps=(
            "Choose and run a PPG Tier 1 detector.",
            "Review pulse peaks and artifact annotations.",
            "Select derived PPI/HR_PPG outputs for Tier 2 detection.",
            "Compute PRV-compatible segments only when duration and beat counts allow it.",
        ),
    ),
    WorkflowPreset(
        preset_id="respiration",
        title="Respiration Workflow",
        summary="Raw respiratory waveform to breath events/rate with review and segmented export.",
        first_action="tier1_settings",
        signal_patterns=(
            r"breath(?:interval|rate)?",
            r"resp(?:iration|iratory)?[_\s-]*(?:rate|interval)",
            r"derived:.*(?:breath|resp)",
        ),
        tier1_categories=("resp",),
        recommended_tier1_preset="resp_rest",
        steps=(
            "Choose a respiratory Tier 1 preset matched to the protocol.",
            "Review breath events and long/short/artifact labels.",
            "Select derived BreathInterval or BreathRate outputs.",
            "Run downstream QC, segments, and export.",
        ),
    ),
    WorkflowPreset(
        preset_id="generic_native_signals",
        title="Generic Native-Time Signals",
        summary="Generic imported signals using study-wide selection, Tier 2 cleaning, QC, and export.",
        first_action="signal_selection",
        signal_patterns=(r".",),
        steps=(
            "Select the physiological signals that should enter analysis.",
            "Assign detection profiles signal-by-signal.",
            "Run detection and QC on each signal's native time axis.",
            "Define segments and export only current computed results.",
        ),
        direct_apply=False,
        notes=("Use this when no domain-specific template matches the imported recording.",),
    ),
)


def evaluate_workflow_presets(
    signals: Iterable[str] | None,
    tier1_categories: Iterable[str] | None = None,
) -> tuple[WorkflowPresetMatch, ...]:
    """Return workflow templates annotated for the current recording."""

    signal_list = tuple(str(signal) for signal in (signals or ()) if str(signal).strip())
    category_set = {
        str(category or "").strip().lower()
        for category in (tier1_categories or ())
        if str(category or "").strip()
    }
    matches: list[WorkflowPresetMatch] = []
    for preset in WORKFLOW_PRESETS:
        matched_signals = _matched_signals(signal_list, preset.signal_patterns)
        matched_categories = tuple(
            category for category in preset.tier1_categories if category in category_set
        )
        missing: list[str] = []
        if preset.signal_patterns and not matched_signals and not matched_categories:
            missing.append("No current signal matches this workflow template.")
        if preset.tier1_categories and not matched_categories:
            wanted = ", ".join(category.upper() for category in preset.tier1_categories)
            missing.append(f"Requires raw Tier 1 channel category: {wanted}.")
        matches.append(
            WorkflowPresetMatch(
                preset=preset,
                applicable=not missing,
                matched_signals=matched_signals,
                matched_tier1_categories=matched_categories,
                missing_requirements=tuple(missing),
            )
        )
    return tuple(matches)


def first_applicable_workflow(
    matches: Iterable[WorkflowPresetMatch],
) -> WorkflowPresetMatch | None:
    """Return the first applicable template in catalog order."""

    for match in matches:
        if match.applicable:
            return match
    return None


def workflow_preset_by_id(preset_id: str) -> WorkflowPreset | None:
    key = str(preset_id or "").strip()
    for preset in WORKFLOW_PRESETS:
        if preset.preset_id == key:
            return preset
    return None


def _matched_signals(
    signals: tuple[str, ...],
    patterns: tuple[str, ...],
) -> tuple[str, ...]:
    if not patterns:
        return ()
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    matched: list[str] = []
    for signal in signals:
        if any(pattern.search(signal) for pattern in compiled):
            matched.append(signal)
    return tuple(matched)
