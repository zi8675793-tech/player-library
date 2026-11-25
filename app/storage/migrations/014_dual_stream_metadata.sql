-- Migration 014: Persistent segment metadata (roles, teams, transitions) and revision configs.

CREATE TABLE IF NOT EXISTS dual_stream_segment_metadata (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    segment_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    role TEXT NOT NULL DEFAULT 'unknown',
    team TEXT NOT NULL DEFAULT 'UNKNOWN',
    is_transition INTEGER NOT NULL DEFAULT 0 CHECK (is_transition IN (0, 1)),
    json TEXT NOT NULL DEFAULT '{}' CHECK (json_valid(json)),
    PRIMARY KEY (match_id, segment_id, revision),
    FOREIGN KEY (match_id, segment_id) REFERENCES dual_stream_segments(match_id, segment_id)
);

CREATE INDEX IF NOT EXISTS idx_segment_metadata_lookup
    ON dual_stream_segment_metadata(match_id, segment_id, revision);

CREATE TABLE IF NOT EXISTS dual_stream_revision_configs (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    revision INTEGER NOT NULL CHECK (revision >= 0),
    strategy_version TEXT NOT NULL DEFAULT 'v1',
    distance_threshold REAL NOT NULL,
    competitive_margin REAL NOT NULL,
    min_quality REAL NOT NULL,
    min_prototype_weight REAL NOT NULL,
    max_prototypes INTEGER NOT NULL,
    high_confidence_distance REAL NOT NULL,
    high_confidence_margin REAL NOT NULL,
    require_dual_witness INTEGER NOT NULL DEFAULT 0 CHECK (require_dual_witness IN (0, 1)),
    config_json TEXT NOT NULL CHECK (json_valid(config_json)),
    PRIMARY KEY (match_id, revision)
);

CREATE TRIGGER IF NOT EXISTS dual_stream_segment_metadata_no_update
    BEFORE UPDATE ON dual_stream_segment_metadata BEGIN
    SELECT RAISE(ABORT, 'dual-stream segment metadata is immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_segment_metadata_no_delete
    BEFORE DELETE ON dual_stream_segment_metadata BEGIN
    SELECT RAISE(ABORT, 'dual-stream segment metadata is immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_revision_configs_no_update
    BEFORE UPDATE ON dual_stream_revision_configs BEGIN
    SELECT RAISE(ABORT, 'dual-stream revision config is immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_revision_configs_no_delete
    BEFORE DELETE ON dual_stream_revision_configs BEGIN
    SELECT RAISE(ABORT, 'dual-stream revision config is immutable'); END;
