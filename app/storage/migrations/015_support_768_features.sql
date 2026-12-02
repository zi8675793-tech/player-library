-- Migration 015: Relax dual_stream_segments vector constraints to support native 768-dim ViT
-- embeddings (3072 bytes) while maintaining backward compatibility with 512-dim (2048 bytes).

CREATE TEMP TABLE _mig015_dual_stream_segments AS
SELECT match_id, segment_id, input_hash, created_revision, segment_json,
       feature_json, dtype, shape_json, byte_order, vector_blob
FROM dual_stream_segments;

CREATE TEMP TABLE _mig015_prototypes AS
SELECT match_id, prototype_id, player_id, legacy_player_id, segment_id,
       created_at_revision, json
FROM prototypes;

CREATE TEMP TABLE _mig015_dual_stream_decisions AS
SELECT match_id, segment_id, revision, json
FROM dual_stream_decisions;

CREATE TEMP TABLE _mig015_dual_stream_segment_metadata AS
SELECT match_id, segment_id, revision, role, team, is_transition, json
FROM dual_stream_segment_metadata;

DROP TABLE dual_stream_segment_metadata;
DROP TABLE dual_stream_decisions;
DROP TABLE prototypes;
DROP TABLE dual_stream_segments;

CREATE TABLE dual_stream_segments (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    segment_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    created_revision INTEGER NOT NULL CHECK (created_revision > 0),
    segment_json TEXT NOT NULL CHECK (json_valid(segment_json)),
    feature_json TEXT NOT NULL CHECK (json_valid(feature_json)),
    dtype TEXT NOT NULL CHECK (dtype = 'float32'),
    shape_json TEXT NOT NULL CHECK (shape_json IN ('[512]', '[768]')),
    byte_order TEXT NOT NULL CHECK (byte_order = 'little'),
    vector_blob BLOB NOT NULL CHECK (length(vector_blob) IN (2048, 3072)),
    PRIMARY KEY (match_id, segment_id),
    FOREIGN KEY (match_id, segment_id) REFERENCES segments(match_id, segment_id)
);

CREATE TABLE prototypes (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    prototype_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    legacy_player_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    created_at_revision INTEGER NOT NULL CHECK (created_at_revision > 0),
    json TEXT NOT NULL CHECK (json_valid(json)),
    PRIMARY KEY (match_id, prototype_id),
    FOREIGN KEY (match_id, legacy_player_id) REFERENCES players(match_id, player_id),
    FOREIGN KEY (match_id, segment_id) REFERENCES dual_stream_segments(match_id, segment_id)
);
CREATE INDEX IF NOT EXISTS prototypes_player ON prototypes(match_id, player_id);
CREATE INDEX IF NOT EXISTS prototypes_segment ON prototypes(match_id, segment_id);

CREATE TABLE dual_stream_decisions (
    match_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK (revision > 0),
    json TEXT NOT NULL CHECK (json_valid(json)),
    PRIMARY KEY (match_id, segment_id, revision),
    FOREIGN KEY (match_id, segment_id) REFERENCES dual_stream_segments(match_id, segment_id)
);

CREATE TABLE dual_stream_segment_metadata (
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

INSERT INTO dual_stream_segments (
    match_id, segment_id, input_hash, created_revision, segment_json,
    feature_json, dtype, shape_json, byte_order, vector_blob
)
SELECT match_id, segment_id, input_hash, created_revision, segment_json,
       feature_json, dtype, shape_json, byte_order, vector_blob
FROM temp._mig015_dual_stream_segments;

INSERT INTO prototypes (
    match_id, prototype_id, player_id, legacy_player_id, segment_id,
    created_at_revision, json
)
SELECT match_id, prototype_id, player_id, legacy_player_id, segment_id,
       created_at_revision, json
FROM temp._mig015_prototypes;

INSERT INTO dual_stream_decisions (
    match_id, segment_id, revision, json
)
SELECT match_id, segment_id, revision, json
FROM temp._mig015_dual_stream_decisions;

INSERT INTO dual_stream_segment_metadata (
    match_id, segment_id, revision, role, team, is_transition, json
)
SELECT match_id, segment_id, revision, role, team, is_transition, json
FROM temp._mig015_dual_stream_segment_metadata;

DROP TABLE temp._mig015_dual_stream_segment_metadata;
DROP TABLE temp._mig015_dual_stream_decisions;
DROP TABLE temp._mig015_prototypes;
DROP TABLE temp._mig015_dual_stream_segments;

CREATE TRIGGER IF NOT EXISTS dual_stream_segments_no_update
    BEFORE UPDATE ON dual_stream_segments BEGIN
    SELECT RAISE(ABORT, 'dual-stream evidence is immutable'); END;
CREATE TRIGGER IF NOT EXISTS dual_stream_segments_no_delete
    BEFORE DELETE ON dual_stream_segments BEGIN
    SELECT RAISE(ABORT, 'dual-stream evidence is immutable'); END;

CREATE TRIGGER IF NOT EXISTS prototypes_no_update
    BEFORE UPDATE ON prototypes BEGIN
    SELECT RAISE(ABORT, 'dual-stream prototypes are immutable'); END;
CREATE TRIGGER IF NOT EXISTS prototypes_no_delete
    BEFORE DELETE ON prototypes BEGIN
    SELECT RAISE(ABORT, 'dual-stream prototypes are immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_decisions_no_update
    BEFORE UPDATE ON dual_stream_decisions BEGIN
    SELECT RAISE(ABORT, 'dual-stream decision history is immutable'); END;
CREATE TRIGGER IF NOT EXISTS dual_stream_decisions_no_delete
    BEFORE DELETE ON dual_stream_decisions BEGIN
    SELECT RAISE(ABORT, 'dual-stream decision history is immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_segment_metadata_no_update
    BEFORE UPDATE ON dual_stream_segment_metadata BEGIN
    SELECT RAISE(ABORT, 'dual-stream segment metadata is immutable'); END;
CREATE TRIGGER IF NOT EXISTS dual_stream_segment_metadata_no_delete
    BEFORE DELETE ON dual_stream_segment_metadata BEGIN
    SELECT RAISE(ABORT, 'dual-stream segment metadata is immutable'); END;
