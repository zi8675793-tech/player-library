"""Offline, label-free tracking drift. RGB inputs and scores follow observation order.

SAMURAI API: https://github.com/yangchris11/samurai (scripts/demo.py).
Ordinary crops are pasted back into original box coordinates, never recentered
as a pseudo-video. Prefer FrameCrop(full_rgb_frame, observation.bbox_xyxy) on
the GPU: this retains evidence outside the upstream tracker's box. The score is
1 - IoU(propagated foreground mask, upstream rectangle), not a calibrated
identity posterior. A box prompt alone does not prove that a mask is a person.
No model imports, downloads or GPU allocation occur at module import/init.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import numpy as np
from PIL import Image

from app.features.dual_stream import TrackletSegment

ImageInput = str | Path | np.ndarray
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FrameCrop:
    """Image with an explicit target rectangle in that image's pixel coordinates."""

    image: ImageInput
    box_xyxy: Box


CropInput = ImageInput | FrameCrop


class DriftScorer(Protocol):
    """One finite drift confidence in [0, 1] per segment observation, in order."""

    def score(
        self, segment: TrackletSegment, crops: Mapping[int, CropInput]
    ) -> tuple[float, ...]: ...


def validate_frames(segment: TrackletSegment, crops: Mapping[int, CropInput]) -> list[int]:
    frames = [o.frame_idx for o in segment.observations]
    if not frames or frames != sorted(set(frames)):
        raise ValueError("Segment frames must be nonempty, unique and sorted")
    if (segment.start_frame, segment.end_frame, segment.observation_count) != (
        frames[0],
        frames[-1],
        len(frames),
    ):
        raise ValueError("Segment boundaries/count disagree with observation frames")
    if set(crops) != set(frames):
        raise ValueError("Crop frame keys must exactly match segment observation frames")
    return frames


def confidence(value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("drift confidence must be finite and in [0, 1]")
    return value


class StubDriftScorer:
    """Explicit deterministic scores for tests; never selected as a fallback."""

    def __init__(self, scores: Sequence[float] | Mapping[int, float]) -> None:
        self.scores = scores

    def score(self, segment: TrackletSegment, crops: Mapping[int, CropInput]) -> tuple[float, ...]:
        frames = validate_frames(segment, crops)
        if isinstance(self.scores, Mapping):
            if not set(frames) <= set(self.scores):
                raise ValueError("Missing stub frame scores")
            values = [self.scores[f] for f in frames]
        else:
            values = list(self.scores)
        if len(values) != len(frames):
            raise ValueError("Stub score count must equal observation count")
        return tuple(confidence(value) for value in values)


def _rgb(value: ImageInput) -> np.ndarray:
    if isinstance(value, (str, Path)):
        with Image.open(value) as image:
            result = np.array(image.convert("RGB"))
    else:
        result = np.asarray(value)
    if result.ndim != 3 or result.shape[2] != 3 or result.dtype != np.uint8 or not result.size:
        raise ValueError("Drift images must be nonempty uint8 RGB arrays")
    return result


def pixel_box(box: Box, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("Invalid target box")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]):
        raise ValueError("Target box must lie inside image coordinates")
    return math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)


class SamuraiDriftScorer:
    """Lazy SAMURAI predictor, seeded inside the segment and run toward both ends.

    Each direction is a separate forward video starting at its anchor. This
    avoids SAMURAI's forward-only motion-memory assumptions in reverse mode.
    ``anchor_frame`` selects a machine-observed interior anchor; default is the
    middle observation. An unreliable anchor can invalidate the whole window.
    ``predictor_factory`` is an injectable adapter seam for CPU tests.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model_config: str = "configs/samurai/sam2.1_hiera_l.yaml",
        device: str = "cuda:0",
        anchor_frame: int | None = None,
        predictor_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.model_config = model_config
        self.device = device
        self.anchor_frame = anchor_frame
        self._factory = predictor_factory
        self._predictor: Any = None
        self.last_masks: dict[int, np.ndarray] = {}
        self.last_boxes: dict[int, Box] = {}

    def _load(self) -> Any:
        if self._predictor is None:
            try:
                factory = self._factory
                if factory is None:
                    if not Path(self.checkpoint).is_file():
                        raise FileNotFoundError(self.checkpoint)
                    from sam2.build_sam import build_sam2_video_predictor

                    factory = build_sam2_video_predictor
                predictor = factory(self.model_config, self.checkpoint, device=self.device)
                if getattr(predictor, "samurai_mode", False) is not True:
                    raise RuntimeError("Predictor must have SAMURAI mode enabled")
                self._predictor = predictor
            except Exception as exc:
                raise RuntimeError(f"SAMURAI load failed (SAMURAI mode required): {exc}") from exc
        return self._predictor

    def score(self, segment: TrackletSegment, crops: Mapping[int, CropInput]) -> tuple[float, ...]:
        frames = validate_frames(segment, crops)
        self.last_masks = {}
        self.last_boxes = {}
        anchor = self.anchor_frame if self.anchor_frame is not None else frames[len(frames) // 2]
        if anchor not in frames:
            raise ValueError("anchor_frame must be an observation frame")
        # Preserve a common coordinate system, even for differently sized crops.
        images = {f: _rgb(c.image if isinstance(c, FrameCrop) else c) for f, c in crops.items()}
        explicit = [isinstance(c, FrameCrop) for c in crops.values()]
        if any(explicit) and not all(explicit):
            raise ValueError("Cannot mix explicit-frame and ordinary crop coordinates")
        if all(explicit):
            shape = images[frames[0]].shape
            if any(image.shape != shape for image in images.values()):
                raise ValueError("Full frames must share one canvas size")
            boxes = {f: crops[f].box_xyxy for f in frames}
        else:
            boxes = {o.frame_idx: o.bbox_xyxy for o in segment.observations}
            shape = (
                math.ceil(max(b[3] for b in boxes.values())),
                math.ceil(max(b[2] for b in boxes.values())),
                3,
            )
        for frame, box in boxes.items():
            pixel_box(box, shape)
        predictor = self._load()
        masks: dict[int, np.ndarray] = {}
        index = frames.index(anchor)
        directions = [frames[index:]]
        if index:
            directions.append(list(reversed(frames[: index + 1])))
        try:
            with ExitStack() as stack:
                if self._factory is None:
                    import torch

                    stack.enter_context(torch.inference_mode())
                    if self.device.startswith("cuda"):
                        stack.enter_context(torch.autocast("cuda", dtype=torch.bfloat16))
                for order in directions:
                    # Motion state lives on the predictor, outside init_state().
                    predictor.kf_mean = predictor.kf_covariance = None
                    predictor.stable_frames = predictor.frame_cnt = 0
                    predictor.history = {}
                    with TemporaryDirectory(prefix="samurai-drift-") as directory:
                        for i, frame in enumerate(order):
                            image = images[frame]
                            if not all(explicit):
                                x1, y1, x2, y2 = pixel_box(boxes[frame], shape)
                                canvas = np.zeros(shape, np.uint8)
                                canvas[y1:y2, x1:x2] = np.asarray(
                                    Image.fromarray(image).resize((x2 - x1, y2 - y1))
                                )
                                image = canvas
                            Image.fromarray(image).save(Path(directory) / f"{i:06d}.jpg")
                        state = predictor.init_state(directory, offload_video_to_cpu=True)
                        try:
                            predictor.add_new_points_or_box(
                                state,
                                box=np.asarray(boxes[anchor], np.float32),
                                frame_idx=0,
                                obj_id=1,
                            )
                            seen = set()
                            for i, ids, logits in predictor.propagate_in_video(state):
                                if not 0 <= i < len(order) or i in seen:
                                    raise ValueError("Invalid/duplicate propagated frame index")
                                seen.add(i)
                                ids = [int(obj_id) for obj_id in ids]
                                mask = np.zeros(shape[:2], bool)
                                if 1 in ids:
                                    raw = logits[ids.index(1)]
                                    if hasattr(raw, "detach"):
                                        raw = raw.detach().cpu().numpy()
                                    raw = np.asarray(raw).reshape(shape[:2])
                                    if not np.isfinite(raw).all():
                                        raise ValueError("Nonfinite mask logits")
                                    mask = raw > 0
                                masks.setdefault(order[i], mask)
                            if seen != set(range(len(order))):
                                raise ValueError("SAMURAI omitted observation frames")
                        finally:
                            if hasattr(predictor, "reset_state"):
                                predictor.reset_state(state)
        except Exception as exc:
            raise RuntimeError(f"SAMURAI inference failed for {segment.segment_id}: {exc}") from exc
        scores = []
        for frame in frames:
            mask = masks[frame]
            x1, y1, x2, y2 = pixel_box(boxes[frame], mask.shape)
            intersection = int(mask[y1:y2, x1:x2].sum())
            union = int(mask.sum()) + (x2 - x1) * (y2 - y1) - intersection
            scores.append(confidence(1 - intersection / union))
        self.last_masks = masks
        self.last_boxes = boxes
        return tuple(scores)


def _remote_main() -> None:
    """Selected DB boundary windows only; read-only DB, new output directory."""
    import argparse
    import hashlib
    import json
    import sqlite3
    from dataclasses import asdict, replace

    import cv2

    from app.features.dual_stream import TrackObservation
    from app.features.segment_trim import human_validity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--segments", nargs="+", required=True)
    parser.add_argument("--window-frames", type=int, default=90)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", default="configs/samurai/sam2.1_hiera_l.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.window_frames < 2:
        parser.error("--window-frames must be >= 2")
    if not args.db.is_file() or not args.checkpoint.is_file():
        parser.error("DB and SAMURAI checkpoint must already exist")

    def digest(path):
        result = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(block)
        return result.hexdigest()

    records = []
    # Do not call connect()/migrate() against an experiment's immutable DB.
    with closing(sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        conn.execute("BEGIN")
        for sid in dict.fromkeys(args.segments):
            row = conn.execute(
                "SELECT segment_json FROM dual_stream_segments WHERE match_id=? AND segment_id=?",
                (args.match_id, sid),
            ).fetchone()
            if row is None:
                raise ValueError(f"Selected segment is absent from DB: {sid}")
            data = json.loads(row[0])
            observations = tuple(
                TrackObservation(**{**obs, "bbox_xyxy": tuple(obs["bbox_xyxy"])})
                for obs in data.pop("observations")
            )
            records.append(TrackletSegment(**data, observations=observations))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    scorer = SamuraiDriftScorer(args.checkpoint, model_config=args.model_config, device=args.device)
    result = {
        "schema": "samurai-drift-v1",
        "match_id": args.match_id,
        "db": str(args.db.resolve()),
        "db_sha256": digest(args.db),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": digest(args.checkpoint),
        "model_config": args.model_config,
        "window_frames": args.window_frames,
        "score_definition": "1 - IoU(propagated foreground mask, upstream box)",
        "segments": [],
        "labels_read": False,
    }
    try:
        video_hashes = {}
        for segment in records:
            if Path(segment.video_id).name != segment.video_id:
                raise ValueError("Unsafe video_id path component")
            path = args.video_root / f"{segment.video_id}.mp4"
            if not path.is_file():
                raise FileNotFoundError(path)
            if segment.video_id not in video_hashes:
                video_hashes[segment.video_id] = digest(path)
            head = tuple(
                o
                for o in segment.observations
                if o.frame_idx < segment.start_frame + args.window_frames
            )
            tail = tuple(
                o
                for o in segment.observations
                if o.frame_idx > segment.end_frame - args.window_frames
            )
            windows = [("head", head, head[-1].frame_idx), ("tail", tail, tail[0].frame_idx)]
            if head[-1].frame_idx >= tail[0].frame_idx:
                windows = [
                    (
                        "both",
                        segment.observations,
                        segment.observations[len(segment.observations) // 2].frame_idx,
                    )
                ]
            output = {
                "segment_id": segment.segment_id,
                "video_id": segment.video_id,
                "local_track_id": segment.local_track_id,
                "source_bounds": [segment.start_frame, segment.end_frame],
                "video_sha256": video_hashes[segment.video_id],
                "windows": [],
                "frames": [],
            }
            capture = cv2.VideoCapture(str(path))
            try:
                for side, observations, anchor in windows:
                    selected = replace(
                        segment,
                        segment_id=f"{segment.video_id}_{segment.local_track_id}_"
                        f"{observations[0].frame_idx}",
                        start_frame=observations[0].frame_idx,
                        end_frame=observations[-1].frame_idx,
                        start_time_s=observations[0].timestamp_s,
                        end_time_s=observations[-1].timestamp_s,
                        observation_count=len(observations),
                        observations=observations,
                    )
                    crops = {}
                    for obs in observations:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, obs.frame_idx)
                        ok, bgr = capture.read()
                        if not ok:
                            raise RuntimeError(f"Cannot decode {path}, frame {obs.frame_idx}")
                        crops[obs.frame_idx] = FrameCrop(
                            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), obs.bbox_xyxy
                        )
                    scorer.anchor_frame = anchor
                    scores = scorer.score(selected, crops)
                    validity = human_validity(selected, scorer.last_masks, boxes=scorer.last_boxes)
                    output["windows"].append(
                        {
                            "side": side,
                            "anchor_frame": anchor,
                            "bounds": [selected.start_frame, selected.end_frame],
                        }
                    )
                    for obs, score, valid in zip(observations, scores, validity, strict=True):
                        output["frames"].append(
                            {
                                "frame_idx": obs.frame_idx,
                                "timestamp_s": obs.timestamp_s,
                                "bbox_xyxy": obs.bbox_xyxy,
                                "drift": score,
                                "validity": asdict(valid),
                            }
                        )
            finally:
                capture.release()
            result["segments"].append(output)
        if digest(args.db) != result["db_sha256"]:
            raise RuntimeError("Source DB changed during scoring; discard this run")
        (args.out_dir / "drift-scores.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        (args.out_dir / "handoff.txt").write_text(
            "SAMURAI boundary scoring completed; source DB was read-only.\n"
            "Activate on a NEW batch run: PLAYER_LIBRARY_SEGMENT_TRIM_SCORES="
            f"{(args.out_dir / 'drift-scores.json').resolve()}\n"
            "Only accepted-cut child segments consume these scores. Unscored frames stop trim.\n"
            "Paired purity/coverage evaluation remains required; no acceptance claim.\n"
        )
    except Exception as exc:
        (args.out_dir / "handoff.txt").write_text(f"FAILED; no usable score JSON: {exc}\n")
        raise


if __name__ == "__main__":
    _remote_main()
