-- Migration 016: per-match jersey team model snapshots (relative TEAM_A/TEAM_B).

CREATE TABLE IF NOT EXISTS dual_stream_match_team_model (
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    revision INTEGER NOT NULL CHECK (revision >= 0),
    model_json TEXT NOT NULL CHECK (json_valid(model_json)),
    PRIMARY KEY (match_id, revision)
);

CREATE TRIGGER IF NOT EXISTS dual_stream_match_team_model_no_update
    BEFORE UPDATE ON dual_stream_match_team_model BEGIN
    SELECT RAISE(ABORT, 'dual-stream team model is immutable'); END;

CREATE TRIGGER IF NOT EXISTS dual_stream_match_team_model_no_delete
    BEFORE DELETE ON dual_stream_match_team_model BEGIN
    SELECT RAISE(ABORT, 'dual-stream team model is immutable'); END;
