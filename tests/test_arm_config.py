"""Arms are complete, generated manifests are real, and hand-written switches are gone.

Every arm under ``configs/arms`` must list the complete set of behaviour flags of
both entries, pin the canonical profile, and produce a manifest whose
``switches`` block is exactly what ``manifest_switches`` generates from the
parsed namespace.  Unknown keys, unknown flags, unregistered boolean switches
and gated command-line overrides are refused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

import run_real_batches as batches
import scripts.ingest_lal_min_162 as ingest
from app.features.arm_config import (
    ARM_DIR,
    ArmConfigError,
    available_arms,
    build_arm_manifest,
    effective_environ,
    generated_switches,
    load_arm,
    parse_args_with_arm,
    resolve_arm,
)
from app.features.switch_registry import (
    manifest_switches,
    validate_manifest_switches,
)

SOURCE = {"commit": "test", "tree_status_clean": True}
SCRIPTS = ("scripts/ingest_lal_min_162.py", "run_real_batches.py")
RUNTIME = {
    "scripts/ingest_lal_min_162.py": ["--data", "x", "--videos", "x", "--out", "x"],
    "run_real_batches.py": [],
}

# The complete behaviour surface of each entry.  A new gated flag must be added
# to every arm before this test passes again.
INGEST_FLAGS = {
    "--appearance-backend",
    "--ocr-backend",
    "--defer-identity-oscillation",
    "--strict-switch-policy",
    "--consistency-gate",
    "--cross-clip-team-model",
    "--stitch-after-l1a",
    "--number-timeline-rescue",
    "--state-aware-team-rules",
}
BATCHES_FLAGS = {
    "--appearance-backend",
    "--ocr-backend",
    "--defer-identity-oscillation",
    "--gta-split",
    "--local-resampling",
    "--strict-switch-policy",
    "--promote-pending-boundaries",
    "--consistency-gate",
    "--no-role-team-admission",
    "--state-aware-team-rules",
}
EXPECTED_FLAGS = {
    "scripts/ingest_lal_min_162.py": INGEST_FLAGS,
    "run_real_batches.py": BATCHES_FLAGS,
}

BEHAVIOUR_DESTS = {
    "appearance_backend",
    "ocr_backend",
    "defer_identity_oscillation",
    "gta_split",
    "local_resampling",
    "strict_switch_policy",
    "promote_pending_boundaries",
    "consistency_gate",
    "cross_clip_team_model",
    "stitch_after_l1a",
    "number_timeline_rescue",
    "no_role_team_admission",
    "state_aware_team_rules",
}


def _parser(script: str) -> argparse.ArgumentParser:
    return (
        ingest.build_parser()
        if script == "scripts/ingest_lal_min_162.py"
        else batches.build_parser()
    )


def _write_arm(tmp_path: Path, name: str, payload: dict) -> Path:
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return tmp_path


def _arm_payload(name: str = "arm0") -> dict:
    raw = yaml.safe_load((ARM_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return raw


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("arm", available_arms(), ids=available_arms())
def test_every_arm_lists_the_complete_flag_set(arm: str, script: str) -> None:
    assert set(load_arm(arm).flags_for(script)) == EXPECTED_FLAGS[script]


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("arm", available_arms(), ids=available_arms())
def test_manifest_switches_are_generated_from_the_parsed_namespace(arm: str, script: str) -> None:
    parser = _parser(script)
    manifest = build_arm_manifest(arm, script, parser=parser, environ={}, source=SOURCE)
    config = load_arm(arm)
    _, namespace, _ = resolve_arm(arm, parser, script, argv=RUNTIME[script], environ={})
    expected = manifest_switches(script, vars(namespace), effective_environ(config, {}))
    assert manifest["switches"] == expected
    assert validate_manifest_switches(manifest["switches"], entry=script) == []


@pytest.mark.parametrize("arm", available_arms(), ids=available_arms())
def test_arm_files_never_carry_a_handwritten_switches_block(arm: str) -> None:
    raw = _arm_payload(arm)
    assert "switches" not in raw
    text = (ARM_DIR / f"{arm}.yaml").read_text(encoding="utf-8")
    assert "\nswitches:" not in text


@pytest.mark.parametrize("script", SCRIPTS)
def test_arm0_parses_to_the_current_entry_defaults(script: str) -> None:
    parser = _parser(script)
    default = vars(parser.parse_args(RUNTIME[script]))
    _, namespace, _ = resolve_arm("arm0", parser, script, argv=RUNTIME[script], environ={})
    parsed = vars(namespace)
    diffs = {
        dest: (parsed[dest], default[dest])
        for dest in BEHAVIOUR_DESTS & set(parsed) & set(default)
        if parsed[dest] != default[dest]
    }
    assert diffs == {}


@pytest.mark.parametrize("script", SCRIPTS)
def test_arm1_sets_exactly_the_strict_consistency_stack(script: str) -> None:
    _, namespace, manifest = resolve_arm(
        "arm1-fixed", _parser(script), script, argv=RUNTIME[script], environ={}
    )
    assert namespace.strict_switch_policy is True
    assert namespace.consistency_gate is True
    if script.endswith("ingest_lal_min_162.py"):
        assert namespace.cross_clip_team_model is True
        assert namespace.stitch_after_l1a is True
    assert manifest["switches"]["strict_switch_policy"] is True
    assert manifest["switches"]["consistency_gate"] is True


def test_arm2_is_the_gate_ablation_of_arm1() -> None:
    script = "scripts/ingest_lal_min_162.py"
    parser = _parser(script)
    _, arm1, _ = resolve_arm("arm1-fixed", parser, script, argv=RUNTIME[script], environ={})
    _, arm2, _ = resolve_arm("arm2-explore", parser, script, argv=RUNTIME[script], environ={})
    assert arm1.consistency_gate is True
    assert arm2.consistency_gate is False
    assert arm2.strict_switch_policy is True
    assert arm2.cross_clip_team_model is True
    assert arm2.stitch_after_l1a is True


def test_manifest_is_deterministic_and_carries_no_nan() -> None:
    script = "scripts/ingest_lal_min_162.py"
    parser = _parser(script)
    first = build_arm_manifest("arm1-fixed", script, parser=parser, environ={}, source=SOURCE)
    second = build_arm_manifest("arm1-fixed", script, parser=parser, environ={}, source=SOURCE)
    assert first == second
    assert first["schema"] == "arm-manifest-v2"
    assert first["profile"]["name"] == "canonical-d"


def test_arm_environment_wins_and_null_unsets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAYER_LIBRARY_SEGMENT_TRIM_SCORES", "/tmp/drift.json")
    monkeypatch.setenv("PLAYER_LIBRARY_DECISION_MODE", "unified")
    parser = _parser("scripts/ingest_lal_min_162.py")
    namespace, manifest = parse_args_with_arm(
        parser,
        ["--arm", "arm0", *RUNTIME["scripts/ingest_lal_min_162.py"]],
        "scripts/ingest_lal_min_162.py",
    )
    import os

    assert "PLAYER_LIBRARY_SEGMENT_TRIM_SCORES" not in os.environ
    assert os.environ["PLAYER_LIBRARY_DECISION_MODE"] == "legacy"
    assert manifest["env"]["PLAYER_LIBRARY_SEGMENT_TRIM_SCORES"] is None
    assert manifest["env"]["PLAYER_LIBRARY_DECISION_MODE"] == "legacy"
    assert namespace.strict_switch_policy is False


def test_legacy_command_line_is_unchanged() -> None:
    parser = _parser("scripts/ingest_lal_min_162.py")
    argv = [*RUNTIME["scripts/ingest_lal_min_162.py"], "--strict-switch-policy"]
    legacy = parser.parse_args(argv)
    parsed, manifest = parse_args_with_arm(parser, argv, "scripts/ingest_lal_min_162.py")
    assert manifest is None
    assert vars(parsed) == vars(legacy)


def test_gated_flag_cannot_accompany_arm() -> None:
    parser = _parser("scripts/ingest_lal_min_162.py")
    with pytest.raises(ArmConfigError, match="owns the gated switch"):
        parse_args_with_arm(
            parser,
            [
                "--arm",
                "arm0",
                *RUNTIME["scripts/ingest_lal_min_162.py"],
                "--strict-switch-policy",
            ],
            "scripts/ingest_lal_min_162.py",
        )


def test_arm_defined_value_cannot_be_overridden_on_the_command_line() -> None:
    parser = _parser("scripts/ingest_lal_min_162.py")
    with pytest.raises(ArmConfigError, match="already defines"):
        parse_args_with_arm(
            parser,
            [
                "--arm",
                "arm1-fixed",
                *RUNTIME["scripts/ingest_lal_min_162.py"],
                "--appearance-backend",
                "osnet",
            ],
            "scripts/ingest_lal_min_162.py",
        )


def test_arm_pins_clips() -> None:
    parser = _parser("scripts/ingest_lal_min_162.py")
    with pytest.raises(ArmConfigError, match="pins clips"):
        parse_args_with_arm(
            parser,
            ["--arm", "arm0", *RUNTIME["scripts/ingest_lal_min_162.py"], "--clips", "3"],
            "scripts/ingest_lal_min_162.py",
        )


def test_unknown_arm_is_refused() -> None:
    with pytest.raises(ArmConfigError, match="unknown arm"):
        load_arm("arm-does-not-exist")


def test_unknown_top_level_key_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["extra"] = 1
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="unknown key"):
        load_arm("arm0", directory)


def test_handwritten_switches_block_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["switches"] = {"strict_switch_policy": True}
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="switches are generated"):
        load_arm("arm0", directory)


def test_unknown_entry_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["entries"]["scripts/other.py"] = {"flags": {"--strict-switch-policy": True}}
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="unknown entry"):
        load_arm("arm0", directory)


def test_unknown_flag_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["entries"]["scripts/ingest_lal_min_162.py"]["flags"]["--not-a-parameter"] = True
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="no parameter"):
        resolve_arm(
            "arm0",
            _parser("scripts/ingest_lal_min_162.py"),
            "scripts/ingest_lal_min_162.py",
            argv=RUNTIME["scripts/ingest_lal_min_162.py"],
            directory=directory,
        )


def test_switch_registered_for_another_entry_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["entries"]["run_real_batches.py"]["flags"]["--cross-clip-team-model"] = False
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="no parameter"):
        resolve_arm(
            "arm0",
            _parser("run_real_batches.py"),
            "run_real_batches.py",
            argv=RUNTIME["run_real_batches.py"],
            directory=directory,
        )


def test_unregistered_boolean_flag_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["entries"] = {"run_real_batches.py": {"flags": {"--loose-flag": True}}}
    payload["env"] = {}
    directory = _write_arm(tmp_path, "arm0", payload)
    parser = argparse.ArgumentParser()
    parser.add_argument("--loose-flag", action="store_true")
    with pytest.raises(ArmConfigError, match="not registered"):
        resolve_arm("arm0", parser, "run_real_batches.py", directory=directory)


def test_profile_mismatch_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["profile"]["sha256"] = "0" * 64
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="pins profile"):
        resolve_arm(
            "arm0",
            _parser("scripts/ingest_lal_min_162.py"),
            "scripts/ingest_lal_min_162.py",
            argv=RUNTIME["scripts/ingest_lal_min_162.py"],
            directory=directory,
        )


def test_unregistered_env_variable_is_refused(tmp_path: Path) -> None:
    payload = _arm_payload()
    payload["env"]["SOME_OTHER_FLAG"] = "1"
    directory = _write_arm(tmp_path, "arm0", payload)
    with pytest.raises(ArmConfigError, match="not a registered environment switch"):
        load_arm("arm0", directory)


def test_generated_switches_reject_a_hand_injected_unexposed_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from app.features import switch_registry

    hidden = replace(
        switch_registry.BY_NAME["state_aware_team_rules"],
        exposed=False,
        blocked_by="test-only",
    )
    monkeypatch.setitem(switch_registry.BY_MANIFEST_KEY, "state_aware_team_rules", hidden)
    parser = _parser("run_real_batches.py")
    namespace = parser.parse_args([])
    switches = generated_switches("run_real_batches.py", namespace, {})
    assert switches["state_aware_team_rules"] is False
    errors = validate_manifest_switches({**switches, "state_aware_team_rules": True})
    assert errors and "state_aware_team_rules" in errors[0]


def test_exposed_state_aware_switch_is_generated_and_accepted() -> None:
    parser = _parser("run_real_batches.py")
    namespace = parser.parse_args(["--state-aware-team-rules"])
    switches = generated_switches("run_real_batches.py", namespace, {})
    assert switches["state_aware_team_rules"] is True
    assert validate_manifest_switches(switches, entry="run_real_batches.py") == []


def test_arm1_turns_state_aware_on_and_l2g_baseline_pins_it_off() -> None:
    parser = _parser("run_real_batches.py")
    _, arm1, arm1_manifest = resolve_arm(
        "arm1-fixed", parser, "run_real_batches.py", argv=RUNTIME["run_real_batches.py"], environ={}
    )
    _, baseline, baseline_manifest = resolve_arm(
        "arm-l2g-baseline",
        parser,
        "run_real_batches.py",
        argv=RUNTIME["run_real_batches.py"],
        environ={},
    )
    assert arm1.state_aware_team_rules is True
    assert arm1_manifest["switches"]["state_aware_team_rules"] is True
    assert baseline.state_aware_team_rules is False
    assert baseline_manifest["switches"]["state_aware_team_rules"] is False
