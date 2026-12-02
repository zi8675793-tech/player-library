"""Track-level identity-integrity admission checks (opt-in, default off).

R3 oscillation deferral: a single machine track whose confident OCR timeline
alternates between two incompatible jersey numbers at least twice is evidence
of an identity ping-pong (the tracker bouncing between two players), not of a
noisy reader on one player. Such a track cannot be repaired by a single split
point, so the whole track is deferred (kept out of the gallery) instead of
being archived under either number.

Calibrated by the 30-clip stratified shadow scan
(`docs/r3-shadow-scan-20261129.md`, `var/r3-shadow-scan/run-20261128T174500Z/`):
the loose arm (conf >= 0.80) costs 7.32% of observations, above the
pre-registered 6% budget; the strict arm (conf >= 0.85) with glyph-confusable
pairs excluded costs 1.15% and keeps only multi-transition, non-confusable
evidence. Production therefore defaults to the strict, glyph-excluding form,
and the rule itself stays opt-in until a frozen replay gates it.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

# Digit pairs PARSeq demonstrably confuses on the same body (shadow-scan
# diagnostic: e.g. clip 60 t4/t6 read 2<->7 with appearance d_cross < 0.20).
GLYPH_CONFUSABLE_PAIRS: frozenset[frozenset[int]] = frozenset(
    frozenset(pair) for pair in ((1, 7), (2, 7), (3, 8), (6, 8), (5, 6), (0, 8), (1, 4), (5, 9))
)


def detect_identity_oscillation(
    reads: Iterable[tuple[int, int | None, float]],
    *,
    conf_min: float = 0.85,
    min_occurrences: int = 2,
    min_transitions: int = 2,
    exclude_glyph_confusable: bool = True,
) -> dict | None:
    """Return oscillation evidence for one track, or None when it passes.

    Args:
        reads: Ordered or unordered ``(frame_idx, number, confidence)`` OCR
            reads along the track. ``number is None`` marks an unreadable crop.
        conf_min: Minimum per-crop confidence for a read to count as strong.
        min_occurrences: Each of the two numbers must be read strongly at
            least this many times (one-off reads cannot condemn a track).
        min_transitions: The two-number subsequence must alternate at least
            this many times (a single clean switch is R2 territory, not R3).
        exclude_glyph_confusable: Drop the verdict when the strongest pair is
            a known OCR-confusable digit pair (same-body misreads).

    Returns:
        ``None`` when the track passes, else an evidence dict with the pair,
        per-number counts, transitions, frames and the glyph flag.
    """
    strong = sorted(
        (int(frame), int(number), float(conf))
        for frame, number, conf in reads
        if number is not None and float(conf) >= conf_min
    )
    by_number: dict[int, list[int]] = defaultdict(list)
    for frame, number, _conf in strong:
        by_number[number].append(frame)

    numbers = sorted(n for n, frames in by_number.items() if len(frames) >= min_occurrences)
    best: dict | None = None
    for i, a in enumerate(numbers):
        for b in numbers[i + 1 :]:
            seq = [(f, n) for f, n, _c in strong if n in (a, b)]
            transitions = sum(1 for x, y in zip(seq, seq[1:]) if x[1] != y[1])
            if transitions < min_transitions:
                continue
            candidate = {
                "pair": [a, b],
                "a_count": len(by_number[a]),
                "b_count": len(by_number[b]),
                "transitions": transitions,
                "frames": [f for f, _ in seq],
                "numbers": [n for _, n in seq],
            }
            if best is None or (
                candidate["transitions"],
                candidate["a_count"] + candidate["b_count"],
            ) > (best["transitions"], best["a_count"] + best["b_count"]):
                best = candidate

    if best is None:
        return None
    best["glyph_confusable"] = frozenset(best["pair"]) in GLYPH_CONFUSABLE_PAIRS
    if exclude_glyph_confusable and best["glyph_confusable"]:
        return None
    return best


def track_oscillation_reads(
    detection_crops: Sequence[tuple[int, object, float]],
    jersey_extractor,
) -> list[tuple[int, int | None, float]]:
    """Collect per-crop OCR reads for change-point detection crops.

    ``detection_crops`` items are ``(frame_idx, bgr_crop, quality)`` as built
    by the batch pipeline; the extractor cache is expected to be warm, so this
    adds no model work. Import kept local to avoid a hard cv2 dependency in
    unit tests of the pure rule above.
    """
    import cv2

    reads: list[tuple[int, int | None, float]] = []
    for f_idx, bgr, _quality in sorted(detection_crops, key=lambda c: c[0]):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prediction = jersey_extractor.extract(rgb)
        reads.append((f_idx, prediction.number, prediction.confidence))
    return reads
