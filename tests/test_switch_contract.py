"""Contract tests for ``app.features.switch_registry``.

Three properties per registered switch, enforced without importing the heavy
entry points:

1. the engine consumption point exists and the module actually reads the
   parameter (declared in the symbol and referenced again elsewhere);
2. every declared entry really exposes the flag (reflected from the
   ``parser.add_argument`` calls in the entry source) and the flag's
   effective default matches the registry;
3. with no flag and no env var, the engine's own default object reports the
   registered off value.

A fourth, reverse check stops a new boolean flag from bypassing the registry:
every boolean entry flag must be registered.  Adding a switch without a
default reader fails ``test_every_registered_switch_has_a_default_reader``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from app.features.switch_registry import (
    SWITCHES,
    manifest_switches,
    validate_manifest_switches,
)

ROOT = Path(__file__).resolve().parents[1]
ENTRY_FILES = ("run_real_batches.py", "scripts/ingest_lal_min_162.py")
NON_SWITCH_BOOLEAN_FLAGS = {"--allow-download"}
ENV_VARS = sorted(
    {entry.env for spec in SWITCHES for entry in spec.entries if entry.env is not None}
)


def _tree(rel: str) -> ast.Module:
    return ast.parse((ROOT / rel).read_text(encoding="utf-8"))


def _module_tree(module_name: str) -> ast.Module:
    return _tree(module_name.replace(".", "/") + ".py")


def _find_symbol(tree: ast.Module, name: str) -> ast.AST | None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return node
    return None


def _parameters(node: ast.AST) -> set[str]:
    """Parameter names of a function, or of a class's ``__init__``/fields."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        return {arg.arg for arg in args}
    if isinstance(node, ast.ClassDef):
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                args = [*item.args.posonlyargs, *item.args.args, *item.args.kwonlyargs]
                return {arg.arg for arg in args}
        return {
            target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            for target in [item.target]
        }
    return set()


def _name_mentions(tree: ast.Module, name: str) -> int:
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == name:
            count += 1
        elif isinstance(node, ast.Attribute) and node.attr == name:
            count += 1
    return count


def _literal(node: ast.AST | None) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    return _UNKNOWN


_UNKNOWN = object()


def _ast_defaults(rel: str, function: str) -> dict[str, Any]:
    node = _find_symbol(_tree(rel), function)
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)), function
    args = node.args
    defaults: dict[str, Any] = {}
    positional = [*args.posonlyargs, *args.args]
    if args.defaults:
        for arg, default in zip(positional[-len(args.defaults) :], args.defaults, strict=True):
            defaults[arg.arg] = _literal(default)
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if default is not None:
            defaults[arg.arg] = _literal(default)
    return defaults


def _boolean_actions(rel: str) -> dict[str, bool]:
    """Flag -> effective switch value when the flag is passed.

    Only boolean argparse actions are returned; ``--no-*`` flags invert the
    stored action default, which is why the caller compares the registry's
    ``default`` against ``not action_default`` for them.
    """
    actions: dict[str, bool] = {}
    for node in ast.walk(_tree(rel)):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        flag = node.args[0].value
        if not isinstance(flag, str) or not flag.startswith("--"):
            continue
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        action = keywords.get("action")
        is_boolean = (
            isinstance(action, ast.Constant) and action.value in ("store_true", "store_false")
        ) or (isinstance(action, ast.Attribute) and action.attr == "BooleanOptionalAction")
        if not is_boolean:
            continue
        default = keywords.get("default")
        actions[flag] = bool(default.value) if isinstance(default, ast.Constant) else False
    return actions


@pytest.fixture(autouse=True)
def _no_ambient_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _default_readers() -> dict[str, Any]:
    import os

    from app.features.appearance import current_track_aggregation
    from app.features.segment_trim import TrimContext
    from app.identity.decision_policy import current_policy
    from app.identity.matching import IncrementalMatcher

    load_clip = _ast_defaults("run_real_batches.py", "load_clip")
    batches = _ast_defaults("run_real_batches.py", "run_inference_batches")
    return {
        "strict_switch_policy": lambda: batches["strict_switch_policy"],
        "defer_identity_oscillation": lambda: load_clip["defer_identity_oscillation"],
        "gta_split": lambda: batches["gta_split"],
        "local_resampling": lambda: batches["local_resampling"],
        "promote_pending_boundaries": lambda: batches["promote_pending_boundaries"],
        "role_team_admission": lambda: batches["role_team_admission"],
        "cross_clip_team_model": lambda: load_clip["collect_semantics"],
        "stitch_after_l1a": lambda: load_clip["stitch_after_l1a"],
        "number_timeline_rescue": lambda: load_clip["number_timeline_extractor"] is not None,
        "consistency_gate": lambda: load_clip["consistency_gate"],
        "state_aware_team_rules": lambda: IncrementalMatcher().state_aware_team_rules,
        "segment_trim": lambda: None if TrimContext.from_environment([]) is None else "configured",
        "decision_mode": lambda: current_policy().mode.value,
        "appearance_aggregation": lambda: current_track_aggregation().value,
        "appearance_batch": lambda: (
            None if os.environ.get("PLAYER_LIBRARY_APPEARANCE_BATCH") is None else "configured"
        ),
    }


@pytest.mark.parametrize("spec", SWITCHES, ids=[spec.name for spec in SWITCHES])
def test_engine_consumption_point_is_real(spec) -> None:
    tree = _module_tree(spec.engine_module)
    symbol = _find_symbol(tree, spec.engine_symbol)
    assert symbol is not None, f"{spec.engine_module}.{spec.engine_symbol} is missing"
    if spec.kind == "env":
        assert spec.engine_param in (
            ROOT / (spec.engine_module.replace(".", "/") + ".py")
        ).read_text(encoding="utf-8"), f"{spec.engine_module} never reads {spec.engine_param}"
    else:
        assert spec.engine_param in _parameters(symbol), (
            f"{spec.engine_symbol} does not accept {spec.engine_param}"
        )
        assert _name_mentions(tree, spec.engine_param) >= 1, (
            f"{spec.engine_param} is accepted but never read in {spec.engine_module}"
        )


@pytest.mark.parametrize("spec", SWITCHES, ids=[spec.name for spec in SWITCHES])
def test_entry_flags_are_real_and_defaults_match(spec) -> None:
    for entry in spec.entries:
        if entry.flag is None:
            continue
        actions = _boolean_actions(entry.script)
        assert entry.flag in actions, f"{entry.script} has no boolean {entry.flag}"
        action_default = actions[entry.flag]
        expected_default = not action_default if entry.flag.startswith("--no-") else action_default
        assert entry.default == expected_default, (
            f"{entry.script} {entry.flag}: effective default {expected_default} "
            f"but registry says {entry.default}"
        )
        assert entry.flag_value == (not entry.flag.startswith("--no-"))
        if entry.env is not None:
            assert entry.env == spec.engine_param, (
                f"{entry.script} declares {entry.env} but the engine reads {spec.engine_param}"
            )


def test_every_registered_switch_has_a_default_reader() -> None:
    readers = _default_readers()
    assert {spec.name for spec in SWITCHES} == set(readers), (
        "register a default reader for every new switch: "
        f"missing {sorted({spec.name for spec in SWITCHES} - set(readers))}, "
        f"stale {sorted(set(readers) - {spec.name for spec in SWITCHES})}"
    )


@pytest.mark.parametrize("spec", SWITCHES, ids=[spec.name for spec in SWITCHES])
def test_default_value_is_the_engine_default(spec) -> None:
    value = _default_readers()[spec.name]()
    assert value == spec.default, (
        f"{spec.name} defaults to {value!r} in the engine but the registry says {spec.default!r}"
    )


def test_every_boolean_entry_flag_is_registered() -> None:
    registered = {entry.flag for spec in SWITCHES for entry in spec.entries if entry.flag}
    for rel in ENTRY_FILES:
        for flag in _boolean_actions(rel):
            if flag in NON_SWITCH_BOOLEAN_FLAGS:
                continue
            assert flag in registered, f"{rel}: {flag} is a gated behaviour but not registered"


def _consumed_args(tree: ast.Module, dest: str) -> bool:
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == dest
        and isinstance(node.value, ast.Name)
        and node.value.id == "args"
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize("spec", SWITCHES, ids=[spec.name for spec in SWITCHES])
def test_entry_flags_are_consumed_by_the_entry(spec) -> None:
    """A flag that is parsed but never read is a dead switch, not wiring."""
    for entry in spec.entries:
        if entry.flag is None:
            continue
        dest = entry.flag.removeprefix("--").replace("-", "_")
        assert _consumed_args(_tree(entry.script), dest), (
            f"{entry.script} parses {entry.flag} but never reads args.{dest}"
        )


def test_run_real_batches_forwards_every_engine_switch() -> None:
    """Parsed, read, and handed to run_inference_batches -- all three."""
    forwarded = set()
    for node in ast.walk(_find_symbol(_tree("run_real_batches.py"), "main")):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_inference_batches"
        ):
            forwarded |= {keyword.arg for keyword in node.keywords if keyword.arg}
    for spec in SWITCHES:
        entry = spec.entry_for("run_real_batches.py")
        if entry is None or entry.flag is None:
            continue
        assert spec.engine_param in forwarded, (
            f"run_real_batches accepts {entry.flag} but does not pass "
            f"{spec.engine_param} to run_inference_batches"
        )


def test_exposed_cli_switches_have_an_entry() -> None:
    for spec in SWITCHES:
        if spec.kind == "cli" and spec.exposed:
            assert any(entry.flag for entry in spec.entries), spec.name


def test_manifest_keys_are_unique() -> None:
    keys = [key for spec in SWITCHES for key in spec.keys()]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize(
    "reference",
    [proof for spec in SWITCHES for proof in spec.proofs],
    ids=[proof for spec in SWITCHES for proof in spec.proofs],
)
def test_named_equivalence_proof_exists(reference: str) -> None:
    rel, _, function = reference.partition("::")
    path = ROOT / rel
    assert path.is_file(), f"missing proof file {rel}"
    if not function:
        return
    names = {
        node.name
        for node in ast.walk(_tree(rel))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert function in names, f"{rel} has no {function}"


# Switch blocks copied from the two phase-1 arm manifests (2026-12-02).
ARM0_SWITCHES = {
    "PLAYER_LIBRARY_SEGMENT_TRIM_SCORES": None,
    "consistency_gate": False,
    "state_aware_team_rules": False,
    "cross_clip_team_model": True,
    "strict_switch_policy": True,
    "stitch_after_l1a": True,
}
ARM1_SWITCHES = {
    **ARM0_SWITCHES,
    "PLAYER_LIBRARY_SEGMENT_TRIM_SCORES": "/dev/shm/phase1/drift/drift-scores.json",
    "consistency_gate": True,
}


def test_exposed_manifest_for_ingest_is_accepted() -> None:
    assert validate_manifest_switches(ARM1_SWITCHES, entry="scripts/ingest_lal_min_162.py") == []


def test_off_manifest_is_accepted() -> None:
    assert validate_manifest_switches(ARM0_SWITCHES) == []


def test_manifest_cannot_claim_an_unexposed_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from app.features import switch_registry

    hidden = replace(
        switch_registry.BY_NAME["state_aware_team_rules"],
        exposed=False,
        blocked_by="test-only",
    )
    monkeypatch.setitem(switch_registry.BY_MANIFEST_KEY, "state_aware_team_rules", hidden)
    manifest = {**ARM0_SWITCHES, "state_aware_team_rules": True}
    errors = validate_manifest_switches(manifest)
    assert len(errors) == 1
    assert "state_aware_team_rules" in errors[0]
    assert "no entry can set it" in errors[0]


def test_exposed_state_aware_switch_is_settable_from_both_entries() -> None:
    for entry in ENTRY_FILES:
        switches = manifest_switches(entry, {"state_aware_team_rules": True}, {})
        assert switches["state_aware_team_rules"] is True
        assert validate_manifest_switches(switches, entry=entry) == []


def test_manifest_cannot_claim_a_switch_from_an_entry_that_lacks_it() -> None:
    # ingest has no role_team_admission flag; only run_real_batches does.
    manifest = {**ARM0_SWITCHES, "role_team_admission": True}
    errors = validate_manifest_switches(manifest, entry="scripts/ingest_lal_min_162.py")
    assert len(errors) == 1
    assert "role_team_admission" in errors[0]


def test_manifest_rejects_unknown_keys_even_when_false() -> None:
    errors = validate_manifest_switches({"consistency_gte": False})
    assert len(errors) == 1
    assert "unknown switch" in errors[0]


def test_manifest_switches_are_generated_from_entry_values() -> None:
    switches = manifest_switches(
        "run_real_batches.py",
        {
            "gta_split": False,
            "strict_switch_policy": True,
            "consistency_gate": True,
            "no_role_team_admission": False,
        },
        {},
    )
    assert switches["gta_split"] is False
    assert switches["strict_switch_policy"] is True
    assert switches["consistency_gate"] is True
    assert switches["role_team_admission"] is True
    assert switches["segment_trim"] is None
    assert switches["decision_mode"] == "legacy"
    assert set(switches) == {
        spec.name for spec in SWITCHES if spec.entry_for("run_real_batches.py")
    }
    assert validate_manifest_switches(switches, entry="run_real_batches.py") == []


def test_manifest_switches_negate_the_no_flag() -> None:
    switches = manifest_switches("run_real_batches.py", {"no_role_team_admission": True}, {})
    assert switches["role_team_admission"] is False


def test_manifest_switches_cover_the_ingest_entry() -> None:
    switches = manifest_switches(
        "scripts/ingest_lal_min_162.py",
        {
            "strict_switch_policy": True,
            "cross_clip_team_model": True,
            "stitch_after_l1a": False,
        },
        {"PLAYER_LIBRARY_SEGMENT_TRIM_SCORES": "/tmp/scores.json"},
    )
    assert switches["strict_switch_policy"] is True
    assert switches["cross_clip_team_model"] is True
    assert switches["stitch_after_l1a"] is False
    assert switches["segment_trim"] == "/tmp/scores.json"
    assert "gta_split" not in switches
    assert validate_manifest_switches(switches, entry="scripts/ingest_lal_min_162.py") == []
