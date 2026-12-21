"""
Signal alias registry — source-agnostic column-name resolution.

Maps raw CSV column headers to short canonical aliases used throughout
the pipeline.  The ``PROTECTED_ALIASES`` set prevents user-defined
columns from accidentally shadowing built-in signal names.

All known aliases are derived from the signal registry.
"""

from __future__ import annotations

import re
from typing import Dict, Set

from nova_research.signal_registry import (
    get_alias_map,
    get_protected_aliases,
)

# ── canonical alias map (derived from registry) ─────────────────────
SIGNAL_ALIAS_MAP: Dict[str, str] = get_alias_map()

PROTECTED_ALIASES: Set[str] = get_protected_aliases()

# Pre-compiled regex for sanitising unknown column names
_SANITISE_RE = re.compile(r"[^a-z0-9]+")


def format_display_name(signal_id: str) -> str:
    """Return a human-readable label for a signal identifier.

    Strips the ``"source:"`` prefix (e.g. ``"basic:"``, ``"advanced:"``,
    ``"at:"``) and returns just the measurement name.

    Examples
    --------
    >>> format_display_name("basic:fiSYS(mmHg)")
    'fiSYS(mmHg)'
    >>> format_display_name("advanced:SV(ml)")
    'SV(ml)'
    >>> format_display_name("IBI(ms)")
    'IBI(ms)'
    """
    if ":" in signal_id:
        return signal_id.split(":", 1)[1]
    return signal_id


def build_signal_id(source: str, name: str) -> str:
    """Build a globally unique signal identifier.

    Parameters
    ----------
    source : str
        Source file type, e.g. ``"basic"``, ``"advanced"``, ``"at"``.
    name : str
        Canonical alias or sanitised column name.

    Returns
    -------
    str
        ``"source:name"``, e.g. ``"basic:IBI(ms)"``.
    """
    return f"{source}:{name}"


def resolve_alias(column_name: str) -> str:
    """Map a raw CSV column header to its canonical short alias.

    If the column is not in :data:`SIGNAL_ALIAS_MAP`, a sanitised
    lower-case version is returned.  If that sanitised name would collide
    with a protected alias, the result is prefixed with ``raw_``.

    Parameters
    ----------
    column_name : str
        Exact column header from the CSV file.

    Returns
    -------
    str
        Canonical alias string.
    """
    if column_name in SIGNAL_ALIAS_MAP:
        return SIGNAL_ALIAS_MAP[column_name]

    # Sanitise: lower-case, replace non-alnum runs with underscore, strip edges
    sanitised = _SANITISE_RE.sub("_", column_name.lower()).strip("_")
    if not sanitised:
        sanitised = "unknown"

    # Avoid collisions with protected aliases
    if sanitised in PROTECTED_ALIASES:
        sanitised = f"raw_{sanitised}"

    return sanitised


# ── source priority (higher = higher priority) ──────────────────────
# Spec: basic < advanced < at < derived < legacy
_SOURCE_PRIORITY: Dict[str, int] = {
    "basic": 0,
    "advanced": 1,
    "at": 2,
    "derived": 3,
    "legacy": 4,
}


def get_source_priority(source: str) -> int:
    """Return numeric priority for a source type (higher is higher priority).

    Ordering follows the spec: basic < advanced < at < derived < legacy.

    Parameters
    ----------
    source : str
        One of ``basic``, ``advanced``, ``at``,
        ``derived``, ``legacy``.

    Returns
    -------
    int
        Priority value; defaults to -1 for unknown sources.
    """
    return _SOURCE_PRIORITY.get(source, -1)
