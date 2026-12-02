-- Migration 017: L0 immutable evidence ledger.
--
-- One row per segment revision, holding both appearance views (768 semantic /
-- 512 metric) plus the evidence packet that every decision layer reads.  The
-- existing dual_stream_segments table stays single-view and unchanged so the
-- incremental workflow remains backward compatible.

CREATE TABLE IF NOT EXISTS segment_evidence (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    segment_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    video_id TEXT NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    appearance_768 BLOB NOT NULL CHECK (length(appearance_768) = 3072),
    appearance_512 BLOB NOT NULL CHECK (length(appearance_512) = 2048),
    quality REAL NOT NULL CHECK (quality >= 0 AND quality <= 1),
    n_crops INTEGER NOT NULL CHECK (n_crops >= 0),
    jersey_number INTEGER CHECK (jersey_number IS NULL OR (jersey_number >= 0 AND jersey_number <= 99)),
    jersey_conf REAL NOT NULL CHECK (jersey_conf >= 0 AND jersey_conf <= 1),
    evidence_json TEXT NOT NULL CHECK (json_valid(evidence_json)),
    feature_version TEXT NOT NULL,
    created_revision INTEGER NOT NULL CHECK (created_revision > 0),
    PRIMARY KEY (match_id, segment_id, revision),
    CHECK (t1 >= t0),
    FOREIGN KEY (match_id, segment_id) REFERENCES dual_stream_segments(match_id, segment_id)
);

CREATE INDEX IF NOT EXISTS segment_evidence_video
    ON segment_evidence(match_id, video_id, revision);

CREATE TRIGGER IF NOT EXISTS segment_evidence_no_update
    BEFORE UPDATE ON segment_evidence BEGIN
    SELECT RAISE(ABORT, 'segment evidence is immutable'); END;

CREATE TRIGGER IF NOT EXISTS segment_evidence_no_delete
    BEFORE DELETE ON segment_evidence BEGIN
    SELECT RAISE(ABORT, 'segment evidence is immutable'); END;
