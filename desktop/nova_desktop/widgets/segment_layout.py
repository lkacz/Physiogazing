"""Time-based row placement shared by the coverage strip and waveform plots."""

from __future__ import annotations

from collections.abc import Sequence
from heapq import heappop, heappush
from math import isfinite


def segment_rows(bounds: Sequence[tuple[float, float]]) -> list[tuple[int, int]]:
    """Return (row from top, rows in overlap group) in the original order.

    Start longer windows first on ties so a parent sits above its bins.
    Endpoints are half-open, so adjacent bins can reuse the same row.
    """
    ordered = sorted(
        (start, -stop, index)
        for index, (start, stop) in enumerate(bounds)
        if isfinite(start) and isfinite(stop) and start < stop
    )
    rows = [(0, 0)] * len(bounds)
    depths = [1]
    active = []
    free = []
    for start, negative_stop, index in ordered:
        while active and active[0][0] <= start:
            _, row = heappop(active)
            heappush(free, row)
        if not active:
            free.clear()
            depths.append(0)
        row = heappop(free) if free else depths[-1]
        depths[-1] = max(depths[-1], row + 1)
        rows[index] = row, len(depths) - 1
        heappush(active, (-negative_stop, row))
    return [(row, depths[group]) for row, group in rows]


def segment_spans(
    bounds: Sequence[tuple[float, float]],
    rows: Sequence[tuple[int, int]] | None = None,
) -> list[list[tuple[float, float, float, float]]]:
    """Split plot height only where segments coincide, in coverage row order.

    Each section is (start, stop, lower, upper) with heights measured from
    the bottom of the view. Merge consecutive sections of equal height so
    a parent spanning many adjacent bins still draws as a single rectangle.
    """
    if rows is None:
        rows = segment_rows(bounds)
    sections = [[] for _ in bounds]
    events = []
    for index, (start, stop) in enumerate(bounds):
        if isfinite(start) and isfinite(stop) and start < stop:
            events.extend(((start, True, index), (stop, False, index)))
    active = {}
    previous = None
    for time, starting, index in sorted(events):
        if active and time != previous:
            count = len(active)
            for rank, row in enumerate(sorted(active)):
                span = ((count - rank - 1) / count, (count - rank) / count)
                parts = sections[active[row]]
                start = previous
                if parts and parts[-1][2:] == span:
                    start = parts.pop()[0]
                parts.append((start, time, *span))
        row = rows[index][0]
        if starting:
            active[row] = index
        else:
            del active[row]
        previous = time
    return sections
