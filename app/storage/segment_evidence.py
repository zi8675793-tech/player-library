"""Immutable persistence for the L0 ``SegmentEvidence`` ledger.

The ledger is deliberately separate from ``dual_stream_segments``: the latter is
the single-view incremental workflow table, while this one stores both the 768
semantic and 512 metric views for the same segment revision.  No decision-layer
code may rewrite a stored packet; a new contradiction creates a new revision.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.features.segment_evidence import (
    ScoredLabel,
    SegmentEvidence,
    State,
    unknown_label,
)
from app.storage.repositories import StorageConflict

FEATURE_VERSION = "dual-v1"
APPEARANCE_DIMS = (768, 512)


def _vector_bytes(vector: Any, dim: int, name: str) -> bytes:
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (dim,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite ({dim},) float32 vector")
    return array.astype("<f4", copy=False).tobytes(order="C")


def _label_payload(label: ScoredLabel) -> dict[str, Any]:
    return {
        "label": label.label,
        "p": float(label.p),
        "state": label.state.value,
        "support": int(label.support),
        "reason": label.reason,
    }


def _label_from(data: Mapping[str, Any]) -> ScoredLabel:
    return ScoredLabel(
        label=str(data["label"]),
        p=float(data["p"]),
        state=State(data["state"]),
        support=int(data.get("support", 0)),
        reason=str(data.get("reason", "")),
    )


def evidence_json(evidence: SegmentEvidence) -> str:
    """Serialize the non-vector part of a packet deterministically."""
    payload = {
        "role": [_label_payload(label) for label in evidence.role],
        "team": [_label_payload(label) for label in evidence.team],
        "on_court": _label_payload(evidence.on_court),
        "jersey_votes": {str(key): float(value) for key, value in evidence.jersey_votes.items()},
        "palette": {str(key): float(value) for key, value in evidence.palette.items()},
        "track": {str(key): float(value) for key, value in evidence.track.items()},
        "meta": dict(evidence.meta),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _payload(
    evidence: SegmentEvidence,
    *,
    feature_version: str,
    created_revision: int,
) -> tuple[Any, ...]:
    if feature_version != FEATURE_VERSION:
        raise ValueError(f"unsupported feature_version: {feature_version}")
    return (
        evidence.video_id,
        float(evidence.t0),
        float(evidence.t1),
        _vector_bytes(evidence.appearance_768, 768, "appearance_768"),
        _vector_bytes(evidence.appearance_512, 512, "appearance_512"),
        float(evidence.quality),
        int(evidence.n_crops),
        evidence.jersey_number,
        float(evidence.jersey_conf),
        evidence_json(evidence),
        feature_version,
        int(created_revision),
    )


def put_segment_evidence(
    connection: sqlite3.Connection,
    match_id: str,
    evidence: SegmentEvidence,
    *,
    revision: int,
    feature_version: str = FEATURE_VERSION,
    created_revision: int | None = None,
) -> bool:
    """Insert one packet; identical rows are idempotent, different ones conflict.

    Returns ``True`` only when a row was inserted.  The caller owns the
    transaction so a batch either lands whole or not at all.
    """
    if not connection.in_transaction:
        raise RuntimeError("segment evidence writes require an explicit transaction")
    if type(revision) is not int or revision <= 0:
        raise ValueError("revision must be a positive integer")
    created = revision if created_revision is None else int(created_revision)
    if created <= 0:
        raise ValueError("created_revision must be positive")
    payload = _payload(evidence, feature_version=feature_version, created_revision=created)
    row = connection.execute(
        "SELECT video_id,t0,t1,appearance_768,appearance_512,quality,n_crops,"
        "jersey_number,jersey_conf,evidence_json,feature_version,created_revision "
        "FROM segment_evidence WHERE match_id=? AND segment_id=? AND revision=?",
        (match_id, evidence.segment_id, revision),
    ).fetchone()
    if row is not None:
        if tuple(row) != payload:
            raise StorageConflict(
                f"segment evidence for {match_id}/{evidence.segment_id}@{revision} differs"
            )
        return False
    connection.execute(
        "INSERT INTO segment_evidence(match_id,segment_id,revision,video_id,t0,t1,"
        "appearance_768,appearance_512,quality,n_crops,jersey_number,jersey_conf,"
        "evidence_json,feature_version,created_revision) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (match_id, evidence.segment_id, revision, *payload),
    )
    return True


def put_segment_evidence_batch(
    connection: sqlite3.Connection,
    match_id: str,
    packets: Iterable[SegmentEvidence],
    *,
    revision: int,
    feature_version: str = FEATURE_VERSION,
) -> int:
    """Insert many packets in the caller's transaction; returns inserted count."""
    inserted = 0
    for evidence in packets:
        inserted += int(
            put_segment_evidence(
                connection,
                match_id,
                evidence,
                revision=revision,
                feature_version=feature_version,
            )
        )
    return inserted


def _evidence_from_row(row: Sequence[Any]) -> tuple[SegmentEvidence, str]:
    (
        segment_id,
        video_id,
        t0,
        t1,
        blob_768,
        blob_512,
        quality,
        n_crops,
        jersey_number,
        jersey_conf,
        payload,
        feature_version,
        _created_revision,
    ) = row
    data = json.loads(payload)
    appearance_768 = np.frombuffer(blob_768, dtype="<f4").astype(np.float32, copy=True)
    appearance_512 = np.frombuffer(blob_512, dtype="<f4").astype(np.float32, copy=True)
    if appearance_768.shape != (768,) or appearance_512.shape != (512,):
        raise ValueError("segment evidence vector shape mismatch")
    appearance_768.setflags(write=False)
    appearance_512.setflags(write=False)
    jersey_votes = {int(key): float(value) for key, value in data.get("jersey_votes", {}).items()}
    evidence = SegmentEvidence(
        segment_id=segment_id,
        video_id=video_id,
        t0=float(t0),
        t1=float(t1),
        appearance_768=appearance_768,
        appearance_512=appearance_512,
        quality=float(quality),
        n_crops=int(n_crops),
        jersey_votes=jersey_votes,
        jersey_number=jersey_number,
        jersey_conf=float(jersey_conf),
        role=tuple(_label_from(item) for item in data.get("role", ())),
        team=tuple(_label_from(item) for item in data.get("team", ())),
        on_court=_label_from(data["on_court"])
        if data.get("on_court")
        else unknown_label("on_court"),
        palette={str(key): float(value) for key, value in data.get("palette", {}).items()},
        track={str(key): float(value) for key, value in data.get("track", {}).items()},
        meta=dict(data.get("meta", {})),
    )
    return evidence, feature_version


def read_segment_evidence(
    connection: sqlite3.Connection,
    match_id: str,
    *,
    revision: int | None = None,
    segment_id: str | None = None,
) -> dict[str, SegmentEvidence]:
    """Read one evidence revision (latest by default) keyed by segment ID."""
    where = "match_id=?"
    params: list[Any] = [match_id]
    if segment_id is not None:
        where += " AND segment_id=?"
        params.append(segment_id)
    if revision is None:
        row = connection.execute(
            f"SELECT MAX(revision) FROM segment_evidence WHERE {where}", params
        ).fetchone()
        if row is None or row[0] is None:
            return {}
        revision = int(row[0])
    params.append(int(revision))
    result: dict[str, SegmentEvidence] = {}
    for row in connection.execute(
        "SELECT segment_id,video_id,t0,t1,appearance_768,appearance_512,quality,n_crops,"
        "jersey_number,jersey_conf,evidence_json,feature_version,created_revision "
        f"FROM segment_evidence WHERE {where} AND revision=? ORDER BY segment_id",
        params,
    ):
        evidence, _ = _evidence_from_row(row)
        result[evidence.segment_id] = evidence
    return result


@dataclass(frozen=True)
class SegmentEvidenceStats:
    segments: int
    videos: int
    revision: int
    feature_versions: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "segments": self.segments,
            "videos": self.videos,
            "revision": self.revision,
            "feature_versions": list(self.feature_versions),
        }


def segment_evidence_stats(
    connection: sqlite3.Connection, match_id: str, *, revision: int | None = None
) -> SegmentEvidenceStats:
    if revision is None:
        row = connection.execute(
            "SELECT MAX(revision) FROM segment_evidence WHERE match_id=?", (match_id,)
        ).fetchone()
        revision = int(row[0]) if row and row[0] is not None else 0
    count = connection.execute(
        "SELECT COUNT(*), COUNT(DISTINCT video_id) FROM segment_evidence "
        "WHERE match_id=? AND revision=?",
        (match_id, revision),
    ).fetchone()
    versions = tuple(
        row[0]
        for row in connection.execute(
            "SELECT DISTINCT feature_version FROM segment_evidence "
            "WHERE match_id=? AND revision=? ORDER BY feature_version",
            (match_id, revision),
        )
    )
    return SegmentEvidenceStats(
        segments=int(count[0]), videos=int(count[1]), revision=revision, feature_versions=versions
    )
