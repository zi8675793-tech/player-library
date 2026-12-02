"""Unit tests for the PARSeq precision-parity summarizer."""

from __future__ import annotations

from app.features.jersey_number import JerseyNumberPrediction
from scripts.parseq_precision_parity import parse_crop_path, summarize_pairs


def _pred(number: int | None, conf: float, legible: bool = True, raw: str | None = None):
    return JerseyNumberPrediction(number, conf, legible, {}, raw)


def test_summarize_counts_number_mismatches_both_directions() -> None:
    pairs = [
        (_pred(27, 0.90), _pred(27, 0.89)),
        (_pred(27, 0.90), _pred(None, 0.10)),
        (_pred(None, 0.10), _pred(15, 0.88)),
    ]
    summary = summarize_pairs(pairs)
    assert summary["images"] == 3
    assert summary["number_mismatch"] == 2
    assert summary["mismatch_fp32_number_fp16_none"] == 1
    assert summary["mismatch_fp32_none_fp16_number"] == 1
    assert summary["confidence_max_abs_delta"] > 0.79


def test_summarize_identical_predictions_is_clean() -> None:
    pairs = [(_pred(23, 0.95, raw="23"), _pred(23, 0.95, raw="23")) for _ in range(5)]
    summary = summarize_pairs(pairs)
    assert summary["number_mismatch"] == 0
    assert summary["raw_text_mismatch"] == 0
    assert summary["confidence_max_abs_delta"] == 0.0


def test_parse_crop_path_extracts_clip_track_frame() -> None:
    from pathlib import Path

    parsed = parse_crop_path(Path("/tmp/crops/38/samples/T00003-F000493.png"))
    assert parsed == ("38", 3, 493)
    assert parse_crop_path(Path("/tmp/crops/38/samples/other.png")) is None


def test_shard_keys_partitions_population() -> None:
    from scripts.parseq_precision_parity import shard_keys

    keys = [(str(i), i) for i in range(10)]
    shards = [shard_keys(keys, i, 3) for i in range(3)]
    assert sorted(k for shard in shards for k in shard) == keys
    assert len(shards[0]) == 4 and len(shards[1]) == 3 and len(shards[2]) == 3
    assert shard_keys(keys, 0, 1) == keys


def test_aggregate_tracks_tolerates_duplicate_frames() -> None:
    from scripts.parseq_precision_parity import aggregate_tracks

    grouped = {("38", 3): [(490, _pred(27, 0.9)), (490, _pred(27, 0.8)), (495, _pred(27, 0.9))]}
    tracks = aggregate_tracks(
        grouped, min_support_frames=2, min_track_confidence=0.78, min_vote_margin=0.15
    )
    assert tracks[("38", 3)].number == 27
