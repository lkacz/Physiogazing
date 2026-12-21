"""Small UI sizing helpers for stable desktop controls."""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton, QSizePolicy


def fit_button_to_text(
    button: QPushButton,
    *,
    horizontal_padding: int = 36,
    min_width: int = 0,
    text_options: tuple[str, ...] = (),
) -> None:
    """Give a text button enough width for its current or possible labels."""
    labels = (button.text(), *text_options)
    text_width = max(
        button.fontMetrics().horizontalAdvance(label)
        for label in labels
    )
    width = max(button.minimumSizeHint().width(), text_width + horizontal_padding)
    if min_width:
        width = max(width, min_width)
    button.setMinimumWidth(width)
    button.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
