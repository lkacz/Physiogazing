"""Native sample hit-testing for the study and Finapres review plots."""

import numpy as np


def nearest_trace_sample(time, values, candidates, x, y, view):
    """Find a visible-scale hit among the eligible native samples."""
    indices = np.flatnonzero(candidates)
    if not indices.size:
        return None
    dx = (time[indices] - x) / max(view[0][1] - view[0][0], 1e-10)
    dy = (values[indices] - y) / max(view[1][1] - view[1][0], 1e-10)
    distance = dx ** 2 + dy ** 2
    i = int(np.argmin(distance))
    return int(indices[i]) if distance[i] <= 0.05 ** 2 else None


def trace_range_indices(time, candidates, start, stop):
    """Return editable samples between the two displayed handles, inclusive."""
    return np.flatnonzero(candidates & (time >= start) & (time <= stop))


def points_in_polygon(x, y, polygon_x, polygon_y):
    """Vectorized ray-casting test shared by both trace lasso tools."""
    inside = np.zeros(len(x), dtype=bool)
    j = len(polygon_x) - 1
    for i, current_y in enumerate(polygon_y):
        previous_y = polygon_y[j]
        if abs(previous_y - current_y) >= 1e-30:
            crosses = (current_y > y) != (previous_y > y)
            intersect = (polygon_x[j] - polygon_x[i]) * (
                y - current_y
            ) / (previous_y - current_y) + polygon_x[i]
            inside ^= crosses & (x < intersect)
        j = i
    return inside
