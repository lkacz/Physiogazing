"""Segment-scoped signal review helpers.

This module keeps the persistence format and export-facing semantics for
segment-level review in one place.  A segment-scoped review is an override
on top of the normal per-signal review decision: when no override exists,
the signal-level status remains the effective status for every segment.
"""

from __future__ import annotations

from typing import Any, Mapping


SEGMENT_REVIEW_STATUSES = frozenset(
    {"pending", "approved", "rejected", "not_applicable"}
)
SEGMENT_REVIEW_WITHHOLD_STATUSES = frozenset({"rejected", "not_applicable"})


def _clean_key(value: Any) -> str:
    return str(value or "").strip()


def _normalise_status(value: Any) -> str | None:
    status = str(value or "").strip()
    return status if status in SEGMENT_REVIEW_STATUSES else None


def normalise_segment_signal_reviews(
    value: Any,
    *,
    field_name: str = "segment_signal_reviews",
) -> tuple[dict[str, dict[str, dict[str, dict[str, Any]]]], list[str]]:
    """Return a validated recording->segment->signal review map.

    Persisted leaves may be either a status string or an object containing a
    ``status`` key.  The object form is canonical and leaves room for reason
    text or provenance without another schema change.
    """

    if value is None:
        return {}, []
    if not isinstance(value, Mapping):
        return {}, [
            f"Saved {field_name} is not an object. Segment-scoped reviews were reset during restore."
        ]

    restored: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    warnings: list[str] = []
    for raw_recording_id, raw_segments in value.items():
        recording_id = _clean_key(raw_recording_id)
        if not recording_id:
            warnings.append(f"Saved {field_name} contains an empty recording id and was skipped.")
            continue
        if not isinstance(raw_segments, Mapping):
            warnings.append(
                f"Saved {field_name}[{raw_recording_id!r}] is not an object and was skipped during restore."
            )
            continue
        recording_reviews: dict[str, dict[str, dict[str, Any]]] = {}
        for raw_segment_id, raw_signals in raw_segments.items():
            segment_id = _clean_key(raw_segment_id)
            if not segment_id:
                warnings.append(
                    f"Saved {field_name}[{raw_recording_id!r}] contains an empty segment id and was skipped."
                )
                continue
            if not isinstance(raw_signals, Mapping):
                warnings.append(
                    f"Saved {field_name}[{raw_recording_id!r}][{raw_segment_id!r}] is not an object and was skipped during restore."
                )
                continue
            segment_reviews: dict[str, dict[str, Any]] = {}
            for raw_signal_id, raw_review in raw_signals.items():
                signal_id = _clean_key(raw_signal_id)
                if not signal_id:
                    warnings.append(
                        f"Saved {field_name}[{raw_recording_id!r}][{raw_segment_id!r}] contains an empty signal id and was skipped."
                    )
                    continue
                if isinstance(raw_review, Mapping):
                    status = _normalise_status(raw_review.get("status"))
                    if status is None:
                        warnings.append(
                            f"Saved {field_name}[{raw_recording_id!r}][{raw_segment_id!r}][{raw_signal_id!r}] had invalid status {raw_review.get('status')!r}. It was reset to pending during restore."
                        )
                        status = "pending"
                    review: dict[str, Any] = {"status": status}
                    reason = str(raw_review.get("reason", "") or "").strip()
                    if reason:
                        review["reason"] = reason
                    inherited = raw_review.get("inherited_from_signal")
                    if isinstance(inherited, bool):
                        review["inherited_from_signal"] = inherited
                else:
                    status = _normalise_status(raw_review)
                    if status is None:
                        warnings.append(
                            f"Saved {field_name}[{raw_recording_id!r}][{raw_segment_id!r}][{raw_signal_id!r}] had invalid status {raw_review!r}. It was reset to pending during restore."
                        )
                        status = "pending"
                    review = {"status": status}
                segment_reviews[signal_id] = review
            if segment_reviews:
                recording_reviews[segment_id] = segment_reviews
        if recording_reviews:
            restored[recording_id] = recording_reviews
    return restored, warnings


def serialise_segment_signal_reviews(
    value: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> dict[str, dict[str, dict[str, dict[str, Any]]]]:
    """Return the canonical JSON-safe segment-scoped review payload."""

    restored, _warnings = normalise_segment_signal_reviews(value or {})
    return restored


def effective_segment_signal_status(
    segment_signal_reviews: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
    segment_id: str,
    signal_id: str,
    *,
    signal_review: Mapping[str, str] | None = None,
) -> str:
    """Return the effective review status for one signal inside one segment."""

    signal_status = str((signal_review or {}).get(signal_id, "pending") or "pending")
    if signal_status not in SEGMENT_REVIEW_STATUSES:
        signal_status = "pending"
    if not isinstance(segment_signal_reviews, Mapping):
        return signal_status
    segment_reviews = segment_signal_reviews.get(segment_id)
    if not isinstance(segment_reviews, Mapping):
        return signal_status
    review = segment_reviews.get(signal_id)
    if isinstance(review, Mapping):
        status = _normalise_status(review.get("status"))
        return status or signal_status
    status = _normalise_status(review)
    return status or signal_status


def segment_signal_is_exportable(status: Any) -> bool:
    """Return whether metrics with *status* should be emitted.

    ``pending`` is intentionally exportable: it records uncertainty without
    hiding data. Explicit ``rejected`` and ``not_applicable`` decisions withhold
    metrics for the signal in that segment.
    """

    normalised = _normalise_status(status) or "pending"
    return normalised not in SEGMENT_REVIEW_WITHHOLD_STATUSES


def segment_review_summary(
    recording_reviews: Mapping[str, Mapping[str, Mapping[str, Any]]] | None,
) -> dict[str, Any]:
    """Return compact counts for AI snapshots and manifests."""

    counts = {status: 0 for status in sorted(SEGMENT_REVIEW_STATUSES)}
    segment_count = 0
    signal_count = 0
    if isinstance(recording_reviews, Mapping):
        segment_count = len(recording_reviews)
        for segment_reviews in recording_reviews.values():
            if not isinstance(segment_reviews, Mapping):
                continue
            for review in segment_reviews.values():
                signal_count += 1
                if isinstance(review, Mapping):
                    status = _normalise_status(review.get("status")) or "pending"
                else:
                    status = _normalise_status(review) or "pending"
                counts[status] = counts.get(status, 0) + 1
    return {
        "segment_count": segment_count,
        "signal_review_count": signal_count,
        "status_counts": counts,
    }
