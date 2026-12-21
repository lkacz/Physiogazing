"""Shared helpers for consistent multi-layer desktop tooltips."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


_BASE_TOOLTIP_PROPERTY = "_nova_base_tooltip"


def _simple_words_text(plain: str) -> str:
    """Build a very simple explanation without adding facts beyond the base text."""
    text = str(plain or "").strip()
    if not text:
        return ""
    if "In simple words:" in text or text.startswith("Right now:"):
        return ""
    text = re.sub(r"\s*\[[^\]]+\]\s*", "", text).strip()
    text = re.sub(r"\s+", " ", text).rstrip(". ")
    if not text:
        return ""
    lowered = text[0].lower() + text[1:] if len(text) > 1 else text.lower()
    action_prefixes = (
        "open ",
        "load ",
        "save ",
        "clear ",
        "reopen ",
        "run ",
        "start ",
        "stop ",
        "select ",
        "deselect ",
        "choose ",
        "pick ",
        "copy ",
        "approve ",
        "export ",
        "import ",
        "add ",
        "remove ",
        "restore ",
        "disable ",
        "enable ",
        "jump ",
        "leave ",
        "fit ",
        "zoom ",
        "pan ",
        "sync ",
        "focus ",
        "keep ",
        "hide ",
        "reveal ",
        "filter ",
        "apply ",
        "commit ",
        "record ",
        "read ",
        "inspect ",
        "mark ",
        "check ",
        "uncheck ",
        "browse ",
        "cancel ",
        "undo ",
        "redo ",
        "reject ",
        "compute ",
        "configure ",
        "set ",
        "toggle ",
    )
    readout_prefixes = (
        "shows ",
        "show ",
        "summarizes ",
        "summarize ",
        "explains ",
        "explain ",
        "labels ",
        "label ",
        "counts ",
        "count ",
        "lists ",
        "list ",
        "tracks ",
        "track ",
        "reflects ",
        "reflect ",
        "displays ",
        "display ",
    )
    if lowered.startswith(readout_prefixes):
        return (
            f"Think of this as the part of the app that {lowered}. "
            "It is there to help you see what the app has already found, changed, or is waiting for."
        )
    if lowered.startswith(action_prefixes):
        return (
            f"Use this when you want to {lowered}. "
            "It is the direct control for that step, so the rest of the workflow updates after you use it."
        )
    return f"Think of this as the control or readout that helps you {lowered}."


def tooltip_text(
    plain: str,
    detail: str = "",
    *,
    include_simple: bool = True,
    simple: str = "",
) -> str:
    """Build a tooltip with a brief summary, a simple bridge, and optional technical detail."""
    plain_text = str(plain or "").strip()
    detail_text = str(detail or "").strip()
    simple_text = str(simple or "").strip() if include_simple else ""
    if include_simple and not simple_text:
        simple_text = _simple_words_text(plain_text)
    parts = [text for text in (plain_text, f"In simple words: {simple_text}" if simple_text else "", detail_text) if text]
    return "\n\n".join(parts)


def _set_tooltip_text(widget: Any, text: str) -> str:
    if not text or widget is None:
        return text
    setter = getattr(widget, "setToolTip", None)
    if callable(setter):
        setter(text)
    status_setter = getattr(widget, "setStatusTip", None)
    if callable(status_setter):
        status_setter(text)
    return text


def base_tooltip(widget: Any) -> str:
    """Return the persisted baseline tooltip for a widget when available."""
    if widget is None:
        return ""
    property_getter = getattr(widget, "property", None)
    if callable(property_getter):
        value = property_getter(_BASE_TOOLTIP_PROPERTY)
        text = str(value or "").strip()
        if text:
            return text
    tooltip_getter = getattr(widget, "toolTip", None)
    if callable(tooltip_getter):
        return str(tooltip_getter() or "").strip()
    return ""


def apply_tooltip(widget: Any, plain: str, detail: str = "", *, simple: str = "") -> str:
    """Apply the same tooltip and status tip when supported."""
    text = tooltip_text(plain, detail, simple=simple)
    if not text or widget is None:
        return text
    property_setter = getattr(widget, "setProperty", None)
    if callable(property_setter):
        property_setter(_BASE_TOOLTIP_PROPERTY, text)
    else:
        try:
            setattr(widget, _BASE_TOOLTIP_PROPERTY, text)
        except (AttributeError, TypeError):
            pass
    return _set_tooltip_text(widget, text)


def apply_contextual_tooltip(widget: Any, plain: str = "", detail: str = "") -> str:
    """Append transient state information to a widget's baseline tooltip."""
    base_text = base_tooltip(widget)
    context_text = tooltip_text(f"Right now: {plain}" if plain else "", detail, include_simple=False)
    if base_text and context_text:
        return _set_tooltip_text(widget, f"{base_text}\n\n{context_text}")
    if context_text:
        return _set_tooltip_text(widget, context_text)
    return _set_tooltip_text(widget, base_text)


def apply_tooltip_to_many(widgets: Sequence[Any], plain: str, detail: str = "", *, simple: str = "") -> str:
    """Apply one tooltip to multiple widgets."""
    text = tooltip_text(plain, detail, simple=simple)
    for widget in widgets:
        apply_tooltip(widget, plain, detail, simple=simple)
    return text


def set_table_header_tooltips(table: Any, tooltips: Mapping[int, str] | Sequence[str]) -> None:
    """Set tooltip text on existing header items for a QTableWidget-like object."""
    if table is None:
        return
    if isinstance(tooltips, Mapping):
        pairs = tooltips.items()
    else:
        pairs = enumerate(tooltips)
    for column, text in pairs:
        try:
            index = int(column)
        except (TypeError, ValueError):
            continue
        item_getter = getattr(table, "horizontalHeaderItem", None)
        if not callable(item_getter):
            continue
        item = item_getter(index)
        if item is None:
            continue
        item.setToolTip(tooltip_text(str(text or "").strip()))
