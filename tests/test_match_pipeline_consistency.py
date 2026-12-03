"""CPU-only checks of the actual eval/rebuild constructor and receipt call sites."""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from app.features.jersey_team import MatchTeamModel, TeamPrototype, low_luminance_team_labels
from app.features.run_profile import canonical_profile
from scripts import eval_lal_min_162_task4 as task4
from scripts import rebuild_and_audit_full_162 as rebuild

PIPELINES = (task4, rebuild)


@pytest.fixture
def team_model() -> MatchTeamModel:
    return MatchTeamModel(
        labels=("TEAM_B", "TEAM_A"),
        prototypes=(
            (TeamPrototype((25.0, 0.0), 10, 1.0),),
            (TeamPrototype((40.0, 0.0), 10, 1.0),),
        ),
        inter_team_distance=50.0,
        reliability=0.9,
        collapsed=False,
        reasons=(),
        sample_count=20,
        team_counts=(10, 10),
        accept_radius=80.0,
        min_margin=8.0,
    )


def entry_matcher(
    module: ModuleType, run_dir: Path, model: MatchTeamModel | None
) -> tuple[dict[str, Any], Any]:
    # Execute the real two construction statements from main(), without the
    # unrelated 162-clip crop extraction or post-freeze gold scoring phases.
    tree = ast.parse(inspect.getsource(module.main))
    statements = {
        node.targets[0].id: node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"matcher_kwargs", "matcher"}
    }
    assert set(statements) == {"matcher_kwargs", "matcher"}
    namespace = {
        **vars(module),
        "source": run_dir,
        "source_run": run_dir,
        "profile": canonical_profile(),
        "team_model": model,
        "transitions": {"segment-z", "segment-a"},
        "transition_sids": {"segment-z", "segment-a"},
        "roles": {"segment-a": "player"},
        "teams": {"segment-a": "TEAM_A"},
    }
    code = ast.Module(
        body=[statements[key] for key in ("matcher_kwargs", "matcher")], type_ignores=[]
    )
    exec(compile(code, module.__file__, "exec"), namespace)
    return namespace["matcher_kwargs"], namespace["matcher"]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("config_name", ["run-config.json", "arm-manifest.json", "both"])
def test_pipeline_kwargs_agree_for_same_run_config(tmp_path, team_model, enabled, config_name):
    if config_name in {"run-config.json", "both"}:
        (tmp_path / "run-config.json").write_text(json.dumps({"state_aware_team_rules": enabled}))
    if config_name in {"arm-manifest.json", "both"}:
        (tmp_path / "arm-manifest.json").write_text(
            json.dumps({"switches": {"state_aware_team_rules": enabled}})
        )
    task_kwargs, task_matcher = entry_matcher(task4, tmp_path, team_model)
    rebuild_kwargs, rebuild_matcher = entry_matcher(rebuild, tmp_path, team_model)
    assert task_kwargs == rebuild_kwargs
    for matcher in (task_matcher, rebuild_matcher):
        assert matcher.state_aware_team_rules is enabled
        assert matcher.team_model is team_model
        assert matcher.low_luminance_teams == set(low_luminance_team_labels(team_model))


@pytest.mark.parametrize("module", PIPELINES)
@pytest.mark.parametrize("empty_receipts", [False, True])
def test_missing_switch_defaults_to_false(tmp_path, module, empty_receipts):
    if empty_receipts:
        for name in ("run-config.json", "arm-manifest.json"):
            (tmp_path / name).write_text("{}")
    kwargs, matcher = entry_matcher(module, tmp_path, None)
    assert kwargs["state_aware_team_rules"] is False
    assert matcher.state_aware_team_rules is False
    assert kwargs["low_luminance_teams"] == matcher.low_luminance_teams == set()
    assert {key: kwargs[key] for key in canonical_profile().matcher_kwargs()} == (
        canonical_profile().matcher_kwargs()
    )


@pytest.mark.parametrize("module", PIPELINES)
def test_low_luminance_comes_only_from_model(tmp_path, module, team_model):
    kwargs, _ = entry_matcher(module, tmp_path, team_model)
    assert kwargs["low_luminance_teams"] == {"TEAM_A", "TEAM_B"}
    bright = team_model.to_dict()
    for prototypes in bright["prototypes"]:
        prototypes[0]["centroid"][0] = 150.0
    kwargs, _ = entry_matcher(module, tmp_path, MatchTeamModel.from_dict(bright))
    assert kwargs["low_luminance_teams"] == set()


@pytest.mark.parametrize("module", PIPELINES)
@pytest.mark.parametrize("value", [None, 0, 1, "false", "true", [], {}])
@pytest.mark.parametrize("config_name", ["run-config.json", "arm-manifest.json"])
def test_non_bool_switch_is_rejected(tmp_path, module, value, config_name):
    config = {"state_aware_team_rules": value}
    if config_name == "arm-manifest.json":
        config = {"switches": config}
    (tmp_path / config_name).write_text(json.dumps(config))
    with pytest.raises(ValueError, match="state_aware_team_rules must be bool"):
        entry_matcher(module, tmp_path, None)


@pytest.mark.parametrize("module", PIPELINES)
def test_conflicting_receipts_are_rejected(tmp_path, module):
    (tmp_path / "run-config.json").write_text('{"state_aware_team_rules": false}')
    (tmp_path / "arm-manifest.json").write_text('{"switches": {"state_aware_team_rules": true}}')
    with pytest.raises(ValueError, match="Conflicting state_aware_team_rules"):
        entry_matcher(module, tmp_path, None)


@pytest.mark.parametrize("module", PIPELINES)
def test_summary_and_run_config_record_actual_kwargs(tmp_path, module, team_model):
    source = tmp_path / "source"
    source.mkdir()
    (source / "run-config.json").write_text('{"state_aware_team_rules": true}')
    kwargs, _ = entry_matcher(module, source, team_model)
    out = tmp_path / "out"
    out.mkdir()
    (out / "run-config.json").write_text('{"existing_metadata": "preserved"}')
    summary = {"segments": 2, "run_profile": canonical_profile().to_dict()}

    # Exercise the real summary write call, including its selected kwargs and
    # source directory. This catches a pipeline omitting the audit integration.
    writer = task4.export_gallery if module is task4 else rebuild.main
    calls = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(writer)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "write_matcher_receipts"
    ]
    assert len(calls) == 1
    namespace = {
        **vars(module),
        "out": out,
        "delivery_run_dir": out,
        "summary": summary,
        "summary_payload": summary,
        "matcher_kwargs": kwargs,
        "source": source,
        "source_run": source,
    }
    eval(compile(ast.Expression(calls[0]), module.__file__, "eval"), namespace)
    recorded = json.loads((out / "summary.json").read_text())
    config = json.loads((out / "run-config.json").read_text())
    assert recorded["segments"] == 2
    assert recorded["state_aware_team_rules"] is True
    assert recorded["low_luminance_teams"] == ["TEAM_A", "TEAM_B"]
    assert recorded["matcher_kwargs"] == config["matcher_kwargs"]
    assert config["state_aware_team_rules"] is True
    assert config["existing_metadata"] == "preserved"
    assert config["source_run"] == str(source)
    expected = {
        **kwargs,
        "low_luminance_teams": ["TEAM_A", "TEAM_B"],
        "transition_segments": ["segment-a", "segment-z"],
        "team_model": team_model.to_dict(),
    }
    assert recorded["matcher_kwargs"] == expected
    assert (source / "run-config.json").read_text() == '{"state_aware_team_rules": true}'


@pytest.mark.parametrize("present", [False, True])
def test_task4_loads_model_from_source_run(tmp_path, team_model, present):
    model_path = tmp_path / "team-model.json"
    if present:
        model_path.write_text(json.dumps(team_model.to_dict()))
    statements = [
        node
        for node in ast.walk(ast.parse(inspect.getsource(task4.main)))
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "team_model"
    ]
    assert len(statements) == 1
    namespace = {**vars(task4), "model_path": model_path}
    exec(compile(ast.Module(body=statements, type_ignores=[]), task4.__file__, "exec"), namespace)
    assert namespace["team_model"] == (team_model if present else None)
