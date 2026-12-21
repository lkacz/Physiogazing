"""Shared signal-context helpers for report emitters and provenance."""

from __future__ import annotations

from typing import Sequence

from nova_research.signal_identity import format_display_name, resolve_alias


_BP_ALIASES = frozenset({
    "sbp", "dbp", "map", "sbp_finger", "dbp_finger", "map_finger",
    "sbp_arm", "dbp_arm", "map_arm",
})
_HR_ALIASES = frozenset({"hr", "hr_arm"})
# ``ppi`` covers Tier 1 PPG-derived pulse intervals, which carry
# ``signal_category == IBI`` and therefore get PRV statistics.
_IBI_ALIASES = frozenset({"ibi", "ppi"})
_HEMODYNAMIC_SIGNAL_ALIASES = frozenset(
    {"sv", "co", "ci", "svr", "svri", "lvet", "dpdt"}
)
_BRS_ALIASES = frozenset({"brs"})

_CATEGORY_BY_ALIAS: dict[str, str] = {
    **{a: "blood_pressure" for a in _BP_ALIASES},
    **{a: "heart_rate" for a in _HR_ALIASES},
    **{a: "ibi" for a in _IBI_ALIASES},
    **{a: "hemodynamic" for a in _HEMODYNAMIC_SIGNAL_ALIASES},
    **{a: "brs" for a in _BRS_ALIASES},
}


def _match_alias_prefix(token: str) -> str | None:
    """Match an underscore-token prefix of *token* against the alias map.

    Tier 1 derived channels are always named with a source suffix
    (``IBI_ECG_II(ms)`` -> ``ibi_ecg_ii_ms``), so exact-token matching
    alone drops every derived IBI/PPI and BP channel.  The longest
    leading token run wins so ``sbp_finger`` beats ``sbp``.
    """
    parts = token.split("_")
    for cut in range(len(parts), 0, -1):
        category = _CATEGORY_BY_ALIAS.get("_".join(parts[:cut]))
        if category is not None:
            return category
    return None


def category_of_signal_alias(alias: str) -> str:
    """Return the methodological category for one alias, ID, or column name.

    Accepts canonical aliases (``"ibi"``), signal IDs
    (``"derived:IBI_ECG_II(ms)"``), and raw column headers
    (``"SBP(mmHg)"``).  Returns ``"other"`` when nothing matches.
    """
    name = format_display_name(str(alias)).strip()
    category = _match_alias_prefix(name.lower())
    if category is not None:
        return category
    resolved = resolve_alias(name)
    if resolved.startswith("raw_"):
        # resolve_alias() prefixes sanitised names that collide with a
        # protected alias; the collision is exactly the match we want.
        resolved = resolved[len("raw_"):]
    category = _match_alias_prefix(resolved)
    return category if category is not None else "other"


def categorise_signal_aliases(
    aliases: Sequence[str],
) -> dict[str, list[str]]:
    """Group signal aliases/IDs into broad methodological categories."""
    categories: dict[str, list[str]] = {
        "blood_pressure": [],
        "heart_rate": [],
        "ibi": [],
        "hemodynamic": [],
        "brs": [],
        "other": [],
    }
    for alias in aliases:
        categories[category_of_signal_alias(alias)].append(alias)
    return categories


def is_finapres_device(manufacturer: str) -> bool:
    """Return True when a device/source descriptor indicates Finapres."""
    return "finapres" in (manufacturer or "").lower()


def is_finapres_format(source_format: str) -> bool:
    """Return True when an import format is known to be Finapres-derived."""
    token = (source_format or "").strip().lower()
    return token in {"finapres_csv", "finapres"} or "finapres" in token


def applicable_qc_evidence_steps(
    signal_aliases: Sequence[str],
    device_manufacturer: str = "",
    device_format: str = "",
) -> list[str]:
    """Return retained QC evidence step IDs applicable for this dataset."""
    cats = categorise_signal_aliases(signal_aliases)
    steps: list[str] = []

    if is_finapres_device(device_manufacturer) or is_finapres_format(device_format):
        steps.append("qc_no_beat")
    if cats["blood_pressure"] or cats["heart_rate"]:
        steps.append("qc_physio_range")

    if cats["ibi"]:
        steps.append("qc_rhythm_ibi")
    if cats["blood_pressure"]:
        steps.append("qc_rhythm_bp_delta")

    return steps
