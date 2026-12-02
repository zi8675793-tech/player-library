"""Independent-witness counting for L2 identity admission.

The old rule counted distinct ``video_id`` values.  That made every same-clip
GTA sub-segment a single witness, even when the two sides are minutes apart and
cannot possibly be the same appearance at the same time.  L2 counts temporal
witnesses instead: every clip contributes one witness per non-overlapping time
block, and a gap of at least ``min_gap_s`` starts a new block.  Overlapping
segments in one clip still count once, so the physical cannot-link guarantee is
unchanged.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Protocol


class _TimedSegment(Protocol):
    video_id: str
    start_time_s: float
    end_time_s: float


def independent_witness_count(segments: Iterable[_TimedSegment], *, min_gap_s: float = 3.0) -> int:
    """Count independent temporal witnesses across all clips.

    Cross-clip observations always count separately.  Within a clip, intervals
    that overlap (or are closer than ``min_gap_s``) are one witness; a larger
    gap starts another.  A single segment therefore yields 1, and two disjoint
    sub-segments of one track can yield 2.
    """
    if min_gap_s < 0:
        raise ValueError("min_gap_s must be non-negative")
    by_video: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for segment in segments:
        start = float(segment.start_time_s)
        end = float(segment.end_time_s)
        if end < start:
            raise ValueError("segment end_time_s precedes start_time_s")
        by_video[str(segment.video_id)].append((start, end))
    total = 0
    for intervals in by_video.values():
        intervals.sort()
        block_end: float | None = None
        for start, end in intervals:
            if block_end is None or start - block_end >= min_gap_s:
                total += 1
                block_end = end
            else:
                block_end = max(block_end, end)
    return total
