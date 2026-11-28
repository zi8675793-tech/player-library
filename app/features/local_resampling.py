"""Bounded, opt-in filling of temporal gaps in machine-selected split samples.

Only existing decoded, quality-qualified track crops are considered. This module
never uses identity labels and does not decide whether a track should be split.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def select_gap_samples(
    initial_frames: Sequence[int],
    candidates: Sequence[tuple[float, int, Any, Any, int]],
    *,
    min_gap: int = 24,
    max_extra: int = 24,
    midpoint_radius: int = 3,
) -> tuple[list[tuple[float, int, Any, Any, int]], list[dict[str, int]]]:
    """Fill the widest observed sampling gap first, with a fixed per-track budget.

    Sampling gaps are between existing detection frames, not gaps in the source
    trajectory. Selection is deterministic: near the midpoint prefer quality,
    then the frame closest to the midpoint and finally the earlier frame.
    """
    if min_gap < 2 or max_extra < 0 or midpoint_radius < 0:
        raise ValueError("Invalid gap-sampling limits")
    selected = set(initial_frames)
    pool = {item[1]: item for item in candidates if item[0] > 0 and item[1] not in selected}
    added = []
    triggers = []
    while len(added) < max_extra and pool:
        frames = sorted(selected)
        gaps = sorted(
            ((right - left, left, right) for left, right in zip(frames, frames[1:])),
            key=lambda gap: (-gap[0], gap[1]),
        )
        choice = None
        for width, left, right in gaps:
            if width < min_gap:
                break
            inside = [item for frame, item in pool.items() if left < frame < right]
            if not inside:
                continue
            midpoint = (left + right) / 2
            closest = min(abs(item[1] - midpoint) for item in inside)
            near = [item for item in inside if abs(item[1] - midpoint) <= closest + midpoint_radius]
            choice = min(near, key=lambda item: (-item[0], abs(item[1] - midpoint), item[1]))
            triggers.append({"left": left, "right": right, "selected": choice[1]})
            break
        if choice is None:
            break
        added.append(choice)
        selected.add(choice[1])
        del pool[choice[1]]
    return added, triggers
