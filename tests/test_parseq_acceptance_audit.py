import hashlib
import json

import pytest

from scripts.audit_parseq_acceptance import (
    audit_manifests,
    clean_training_path,
    copy_machine_sources,
    segment_confirmation,
    summarize_ocr_records,
    verify_frozen,
)


def manifests(tmp_path, *, val_sequence="ebard_gameB_s1", val_game="gameB"):
    paths = []
    for split, seq, game in (("train", "ebard_gameA_s1", "gameA"), ("val", val_sequence, val_game)):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(
            json.dumps(
                {
                    "source": "ebard",
                    "label": "27",
                    "split": split,
                    "seq_id": seq,
                    "game_id": game,
                    "image_path": str(tmp_path / f"{split}.jpg"),
                }
            )
            + "\n"
        )
        paths.append(path)
    return paths


def test_manifest_audit_reports_missing_bytes_without_claiming_pixel_isolation(tmp_path):
    report = audit_manifests(*manifests(tmp_path))
    assert report["sequence_overlap"] == report["game_overlap"] == 0
    assert report["splits"]["val"]["rows"] == 1
    assert report["splits"]["train"]["image_files_present"] == 0
    assert not report["pixel_leakage_certified"]


def test_shared_game_is_rejected_even_for_different_sequences(tmp_path):
    with pytest.raises(ValueError, match="games overlap"):
        audit_manifests(*manifests(tmp_path, val_sequence="ebard_gameA_s2", val_game="gameA"))


def test_shared_sequence_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="sequences overlap"):
        audit_manifests(*manifests(tmp_path, val_sequence="ebard_gameA_s1", val_game="gameA"))


def test_symlink_alias_cannot_import_evaluation_images(tmp_path):
    target = tmp_path / "test" / "track" / "frame.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"eval")
    alias = tmp_path / "innocent.png"
    alias.symlink_to(target)
    with pytest.raises(ValueError, match="Evaluation path"):
        clean_training_path(alias)


def test_blind_source_copy_excludes_review_labels_and_keeps_python_sql(tmp_path):
    source = tmp_path / "source"
    (source / "scripts").mkdir(parents=True)
    (source / "app").mkdir()
    (source / "app/model.py").write_text("pass\n")
    (source / "app/schema.sql").write_text("SELECT 1;\n")
    (source / "scripts/target_scope_review_v2.json").write_text('{"truth": 27}')
    (source / "scripts/unexpected_answers.json").write_text('{"truth": 15}')
    target = tmp_path / "machine"
    hashes = copy_machine_sources(source, target)
    assert set(hashes) == {"app/model.py", "app/schema.sql"}
    assert not list(target.rglob("*.json"))
    with pytest.raises(FileExistsError):
        copy_machine_sources(source, target)


def test_blind_source_copy_refuses_symlink_to_external_labels(tmp_path):
    source = tmp_path / "source"
    (source / "scripts").mkdir(parents=True)
    answer = tmp_path / "answers.py"
    answer.write_text("TRUTH = 27\n")
    (source / "scripts/innocent.py").symlink_to(answer)
    with pytest.raises(ValueError, match="Source symlink escapes"):
        copy_machine_sources(source, tmp_path / "machine")


def test_phase_a_snapshot_uses_machine_whitelist_and_cannot_overwrite(tmp_path):
    from scripts.eval_lal_min_162_task4 import snapshot_code

    source = tmp_path / "source"
    (source / "scripts").mkdir(parents=True)
    (source / "scripts/inference.py").write_text("pass\n")
    (source / "scripts/target_scope_review_v2.json").write_text('{"truth": 27}')
    out = tmp_path / "run"
    hashes = snapshot_code(source, out)
    assert set(hashes) == {"source-snapshot/scripts/inference.py"}
    with pytest.raises(FileExistsError):
        snapshot_code(source, out)
    assert (out / "source-snapshot/scripts/inference.py").read_text() == "pass\n"


def test_negative_source_must_have_empty_label(tmp_path):
    train, val = manifests(tmp_path)
    row = json.loads(val.read_text())
    row["source"] = "ebard_neg"
    val.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Negative source"):
        audit_manifests(train, val)


def test_frozen_digest_and_payload_are_both_required(tmp_path):
    payload = tmp_path / "prediction.json"
    payload.write_text("frozen")
    manifest = tmp_path / "artifact-hashes.json"
    manifest.write_text(
        json.dumps({payload.name: hashlib.sha256(payload.read_bytes()).hexdigest()})
    )
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert verify_frozen(tmp_path, digest)["verified_files"] == 1
    payload.write_text("changed")
    with pytest.raises(ValueError, match="Frozen file mismatch"):
        verify_frozen(tmp_path, digest)
    with pytest.raises(ValueError, match="External freeze"):
        verify_frozen(tmp_path, "0" * 64)


def test_confirmation_does_not_drop_abstentions_or_transitions():
    rows = [
        {"role": "player", "team": "dark", "is_transition": False, "number": 27},
        {"role": "player", "team": "dark", "is_transition": False, "number": None},
        {"role": "player", "team": "light", "is_transition": True, "number": 15},
    ]
    report = segment_confirmation(rows)
    assert report["all_segments"]["denominator"] == 3
    assert report["nontransition"]["denominator"] == 2
    assert report["predicted_player_team:dark"]["rate"] == 0.5


def test_ocr_precision_counts_wrong_positive_reads_and_negative_acceptances():
    rows = [
        {"truth": "27", "number": 27},
        {"truth": "10", "number": 1},
        {"truth": "15", "number": None},
        {"truth": "", "number": 8},
        {"truth": "", "number": None},
    ]
    report = summarize_ocr_records(rows)
    assert report["precision"] == pytest.approx(1 / 3)
    assert report["recall"] == pytest.approx(1 / 3)
    assert report["negative_fpr"] == 0.5
    assert report["two_to_one_rate"] == pytest.approx(1 / 3)
    assert summarize_ocr_records([])["precision"] is None
