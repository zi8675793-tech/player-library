"""L1a sampling and missing-crop behavior; no matcher parameters involved."""

from __future__ import annotations

from app.features.l1a_semantics import (
    collect_descriptors,
    crop_path,
    predict_l1a,
    sample_observations,
)


def _segment(segment_id="1_7_0", count=20):
    return {
        "segment_id": segment_id,
        "video_id": "1",
        "local_track_id": 7,
        "start_time_s": 0.0,
        "end_time_s": count / 30.0,
        "observations": [
            {"frame_idx": frame, "bbox_xyxy": [0.0, 0.0, 10.0, 20.0]} for frame in range(count)
        ],
    }


def test_sample_observations_spreads_across_segment():
    observations = sample_observations(_segment(count=100), 6)
    frames = [item["frame_idx"] for item in observations]
    assert len(frames) == 6
    assert frames[0] == 0
    assert frames[-1] == 99
    assert frames == sorted(frames)


def test_crop_path_matches_stored_naming():
    path = crop_path("/crops", "12", 7, 14)
    assert str(path) == "/crops/12/samples/T00007-F000014.png"


def test_missing_crops_are_counted_not_fabricated():
    segments = {"1_7_0": _segment()}
    descriptors, missing = collect_descriptors(
        segments, "/crops", samples_per_segment=4, read_image=lambda path: None
    )
    assert descriptors == {"1_7_0": []}
    assert missing == 4


def test_predict_l1a_without_images_stays_unknown():
    result = predict_l1a(
        {"1_7_0": _segment()},
        "/crops",
        samples_per_segment=4,
        read_image=lambda path: None,
    )
    prediction = result.predictions["1_7_0"]
    assert prediction.role == "unknown_role"
    assert prediction.team == "unknown"
    assert result.palette is None
    assert result.missing_crops == 4
