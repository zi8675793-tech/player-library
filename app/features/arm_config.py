"""Pinned experiment arms: one name selects one complete flag combination.

The 2026-12-02 phase-1 manifests were written by hand, so a manifest could claim
``consistency_gate: true`` while the entry that produced it never passed the
switch to the engine (see docs/non-reproducible-artifacts.md).  An arm removes
that gap in both directions:

1. ``configs/arms/<name>.yaml`` lists **every** behaviour flag of an entry, the
   environment the run expects, the clips, and the run profile by name + SHA.
   Unknown keys, unknown entries, unregistered flags and a profile mismatch are
   refused before anything runs.
2. The manifest's ``switches`` block is never written by hand: it is produced by
   :func:`app.features.switch_registry.manifest_switches` from the parsed
   namespace and the effective environment, then checked by
   :func:`app.features.switch_registry.validate_manifest_switches` against the
   entry.  A non-empty result aborts the run.

Entries accept ``--arm <name>``.  The YAML is expanded into real argparse
arguments and parsed by the entry's own ``build_parser()``, so the arm cannot
name anything the entry does not accept.  Gated switches may not be passed
alongside ``--arm``; the arm is the only source.  Runtime paths (``--data``,
``--out``, ``--device`` ...) still come from the command line because they are
deployment-specific, and none of them changes behaviour.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.features.run_profile import canonical_profile
from app.features.switch_registry import (
    SWITCHES,
    manifest_switches,
    validate_manifest_switches,
)

ROOT = Path(__file__).resolve().parents[2]
ARM_DIR = ROOT / "configs" / "arms"
CONFIG_SCHEMA = "arm-config-v1"
MANIFEST_SCHEMA = "arm-manifest-v2"
ENTRY_SCRIPTS = ("run_real_batches.py", "scripts/ingest_lal_min_162.py")

_TOP_KEYS = frozenset(
    {"schema", "name", "description", "clips", "env", "profile", "entries", "expected_blocks"}
)
_ENTRY_KEYS = frozenset({"flags"})
_PROFILE_KEYS = frozenset({"name", "sha256"})
_BLOCK_KEYS = frozenset(
    {
        "status",
        "segments",
        "assigned_segments",
        "active_profiles",
        "active_prototypes",
        "transition_segments",
        "source",
        "note",
    }
)
_BLOCK_STATUSES = frozenset({"current-baseline", "pending-remeasure", "exploratory"})
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class ArmConfigError(ValueError):
    """An arm definition, its expansion, or its generated switches are not real."""


@dataclass(frozen=True)
class ArmConfig:
    name: str
    description: str
    clips: tuple[str, ...]
    env: dict[str, str | None]
    profile: dict[str, str]
    entries: dict[str, dict[str, Any]]
    expected_blocks: dict[str, Any]
    path: Path

    def flags_for(self, script: str) -> dict[str, Any]:
        for candidate, section in self.entries.items():
            if candidate == script or candidate.endswith(f"/{script}"):
                return dict(section["flags"])
        raise ArmConfigError(f"arm {self.name!r} has no flags for entry {script!r}")


def _reject_unknown(mapping: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        hint = ""
        if "switches" in unknown:
            hint = " (switches are generated from the parsed namespace; delete the block)"
        raise ArmConfigError(f"{where}: unknown key(s) {unknown}{hint}")


def _registered_env_vars() -> frozenset[str]:
    return frozenset(
        entry.env for spec in SWITCHES for entry in spec.entries if entry.env is not None
    )


def available_arms(directory: Path = ARM_DIR) -> tuple[str, ...]:
    if not directory.is_dir():
        return ()
    return tuple(sorted(path.stem for path in directory.glob("*.yaml")))


def load_arm(name: str, directory: Path = ARM_DIR) -> ArmConfig:
    """Read and structurally validate one arm; nothing is executed."""
    if not _NAME.match(name):
        raise ArmConfigError(f"invalid arm name {name!r}: use lowercase letters, digits and '-'")
    path = directory / f"{name}.yaml"
    if not path.is_file():
        raise ArmConfigError(
            f"unknown arm {name!r}: expected {path} (available: {', '.join(available_arms(directory)) or 'none'})"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ArmConfigError(f"{path}: top level must be a mapping")

    _reject_unknown(raw, _TOP_KEYS, str(path))
    missing = sorted(_TOP_KEYS - set(raw))
    if missing:
        raise ArmConfigError(f"{path}: missing key(s) {missing}")
    if raw["schema"] != CONFIG_SCHEMA:
        raise ArmConfigError(f"{path}: schema must be {CONFIG_SCHEMA!r}, got {raw['schema']!r}")
    if raw["name"] != name:
        raise ArmConfigError(f"{path}: name must match the file name {name!r}, got {raw['name']!r}")

    clips = raw["clips"]
    if not isinstance(clips, list) or not clips or any(isinstance(clip, bool) for clip in clips):
        raise ArmConfigError(f"{path}: clips must be a non-empty list")
    clips = tuple(str(clip) for clip in clips)
    if len(set(clips)) != len(clips) or any(not clip.isdecimal() for clip in clips):
        raise ArmConfigError(f"{path}: clips must be unique decimal clip ids")

    env = raw["env"]
    if not isinstance(env, dict):
        raise ArmConfigError(f"{path}: env must be a mapping")
    registered = _registered_env_vars()
    for key, value in env.items():
        if key not in registered:
            raise ArmConfigError(
                f"{path}: env {key!r} is not a registered environment switch "
                f"({', '.join(sorted(registered))})"
            )
        if value is not None and not isinstance(value, str):
            raise ArmConfigError(f"{path}: env {key!r} must be a string or null")

    profile = raw["profile"]
    if not isinstance(profile, dict):
        raise ArmConfigError(f"{path}: profile must be a mapping")
    _reject_unknown(profile, _PROFILE_KEYS, f"{path}: profile")
    if set(profile) != _PROFILE_KEYS or not all(
        isinstance(profile[key], str) for key in _PROFILE_KEYS
    ):
        raise ArmConfigError(f"{path}: profile needs exactly name and sha256 strings")

    entries = raw["entries"]
    if not isinstance(entries, dict) or not entries:
        raise ArmConfigError(f"{path}: entries must be a non-empty mapping")
    normalised_entries: dict[str, dict[str, Any]] = {}
    known = {script for script in ENTRY_SCRIPTS}
    for script, section in entries.items():
        if script not in known:
            raise ArmConfigError(
                f"{path}: unknown entry {script!r} (known: {', '.join(sorted(known))})"
            )
        if not isinstance(section, dict):
            raise ArmConfigError(f"{path}: entry {script} must be a mapping")
        _reject_unknown(section, _ENTRY_KEYS, f"{path}: entry {script}")
        flags = section.get("flags")
        if not isinstance(flags, dict) or not flags:
            raise ArmConfigError(f"{path}: entry {script} needs a non-empty flags mapping")
        normalised_entries[script] = {"flags": dict(flags)}

    blocks = raw["expected_blocks"]
    if not isinstance(blocks, dict):
        raise ArmConfigError(f"{path}: expected_blocks must be a mapping")
    _reject_unknown(blocks, _BLOCK_KEYS, f"{path}: expected_blocks")
    if blocks.get("status") not in _BLOCK_STATUSES:
        raise ArmConfigError(
            f"{path}: expected_blocks.status must be one of {sorted(_BLOCK_STATUSES)}"
        )

    return ArmConfig(
        name=name,
        description=str(raw["description"]),
        clips=clips,
        env=dict(env),
        profile=dict(profile),
        entries=normalised_entries,
        expected_blocks=dict(blocks),
        path=path,
    )


def verify_profile(arm: ArmConfig) -> None:
    """An arm may only run on the profile it pins, by name and by SHA."""
    profile = canonical_profile()
    if arm.profile["name"] != profile.name or arm.profile["sha256"] != profile.sha256():
        raise ArmConfigError(
            f"arm {arm.name!r} pins profile {arm.profile['name']} "
            f"({arm.profile['sha256'][:12]}...) but canonical_profile() is "
            f"{profile.name} ({profile.sha256()[:12]}...)"
        )


def _flag_actions(parser: argparse.ArgumentParser) -> dict[str, argparse.Action]:
    actions: dict[str, argparse.Action] = {}
    for action in parser._actions:  # noqa: SLF001 - argparse exposes no public view
        for flag in action.option_strings:
            actions[flag] = action
    return actions


def _is_boolean(action: argparse.Action) -> bool:
    if isinstance(action, argparse.BooleanOptionalAction):
        return True
    return action.nargs == 0 and isinstance(getattr(action, "const", None), bool)


def _gated_flags(script: str) -> set[str]:
    return {
        entry.flag
        for spec in SWITCHES
        for entry in spec.entries
        if entry.flag is not None
        and (entry.script == script or entry.script.endswith(f"/{script}"))
    }


def _expanded_argv(arm: ArmConfig, script: str, parser: argparse.ArgumentParser) -> list[str]:
    """Turn the arm's flag map into real argparse tokens, refusing anything unreal."""
    actions = _flag_actions(parser)
    gated = _gated_flags(script)
    argv: list[str] = []
    for flag, value in arm.flags_for(script).items():
        action = actions.get(flag)
        if action is None:
            raise ArmConfigError(
                f"arm {arm.name!r}: {script} has no parameter {flag!r} "
                "(unknown parameters are refused)"
            )
        if _is_boolean(action):
            if flag not in gated:
                raise ArmConfigError(
                    f"arm {arm.name!r}: {flag!r} is a boolean switch not registered in "
                    "switch_registry; register it before an arm can set it"
                )
            if not isinstance(value, bool):
                raise ArmConfigError(f"arm {arm.name!r}: {flag} must be true or false")
            if isinstance(action, argparse.BooleanOptionalAction):
                negated = next(
                    (name for name in action.option_strings if name.startswith("--no-")),
                    None,
                )
                if value:
                    argv.append(flag)
                elif negated is not None:
                    argv.append(negated)
                else:
                    raise ArmConfigError(f"arm {arm.name!r}: {flag} cannot be negated")
            elif isinstance(action, argparse._StoreTrueAction):  # noqa: SLF001
                if value:
                    argv.append(flag)
            else:  # store_false
                if not value:
                    argv.append(flag)
            continue
        if isinstance(value, bool):
            raise ArmConfigError(
                f"arm {arm.name!r}: {flag} takes a value, not a boolean; "
                "boolean switches must be registered"
            )
        argv.extend([flag, str(value)])
    return argv


def _placeholder_argv(parser: argparse.ArgumentParser, present: Sequence[str] = ()) -> list[str]:
    """Satisfy required runtime arguments when only a manifest is being built.

    Entry runs pass the real paths; a standalone builder passes none and gets
    ``unused``, because every required option on these entries is a path.
    """
    supplied = {token.split("=", 1)[0] for token in present if token.startswith("--")}
    argv: list[str] = []
    for action in parser._actions:
        if not action.required or not action.option_strings:
            continue
        if any(name in supplied for name in action.option_strings):
            continue
        value = "0" if action.type is int else "unused"
        argv.extend([action.option_strings[0], value])
    return argv


def _extract_arm(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    name: str | None = None
    rest: list[str] = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--arm":
            if index + 1 >= len(argv):
                raise ArmConfigError("--arm needs a name")
            if name is not None:
                raise ArmConfigError("--arm given more than once")
            name = argv[index + 1]
            index += 2
            continue
        if token.startswith("--arm="):
            if name is not None:
                raise ArmConfigError("--arm given more than once")
            name = token.split("=", 1)[1]
            index += 1
            continue
        rest.append(token)
        index += 1
    return name, rest


def _check_companions(
    arm: ArmConfig, script: str, parser: argparse.ArgumentParser, argv: Sequence[str]
) -> None:
    """With ``--arm`` the arm owns every behaviour flag; only paths may accompany it."""
    actions = _flag_actions(parser)
    gated = _gated_flags(script)
    arm_flags = set(arm.flags_for(script))
    for token in argv:
        if not token.startswith("--") or token == "--":
            continue
        flag = token.split("=", 1)[0]
        action = actions.get(flag)
        if action is None:
            continue  # argparse reports the unknown argument itself
        if flag in gated or any(name in gated for name in action.option_strings):
            raise ArmConfigError(
                f"--arm {arm.name!r} owns the gated switch {flag!r}; "
                "do not pass it on the command line"
            )
        if flag in arm_flags:
            raise ArmConfigError(f"--arm {arm.name!r} already defines {flag!r}; do not override it")
        if flag == "--clips":
            raise ArmConfigError(f"--arm {arm.name!r} pins clips; do not pass --clips")


def effective_environ(
    arm: ArmConfig | None, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The environment the run will see: the arm's values win, null unsets."""
    merged = dict(os.environ if environ is None else environ)
    if arm is not None:
        for key, value in arm.env.items():
            if value is None:
                merged.pop(key, None)
            else:
                merged[key] = value
    return merged


def generated_switches(
    script: str, namespace: argparse.Namespace, environ: Mapping[str, str]
) -> dict[str, Any]:
    """Build and validate the manifest ``switches`` block; never hand-written."""
    switches = manifest_switches(script, vars(namespace), environ)
    errors = validate_manifest_switches(switches, entry=script)
    if errors:
        raise ArmConfigError("generated switches do not match the entry: " + "; ".join(errors))
    return switches


def resolve_arm(
    name: str,
    parser: argparse.ArgumentParser,
    script: str,
    *,
    argv: Sequence[str] = (),
    directory: Path = ARM_DIR,
    environ: Mapping[str, str] | None = None,
) -> tuple[ArmConfig, argparse.Namespace, dict[str, Any]]:
    """Load ``name``, expand it to real arguments, and parse with ``parser``.

    ``argv`` carries deployment-specific runtime arguments (paths, device); every
    gated switch must come from the arm.
    """
    arm = load_arm(name, directory)
    verify_profile(arm)
    _check_companions(arm, script, parser, argv)
    argv = [*_expanded_argv(arm, script, parser), *_placeholder_argv(parser, argv), *argv]
    namespace = parser.parse_args(list(argv))
    namespace.arm = arm.name
    namespace.arm_name = arm.name
    namespace.arm_clips = list(arm.clips)
    manifest = build_manifest(arm, script, namespace, environ=environ)
    return arm, namespace, manifest


def build_manifest(
    arm: ArmConfig,
    script: str,
    namespace: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One manifest whose ``switches`` are generated from the parsed namespace."""
    merged = effective_environ(arm, environ)
    switches = generated_switches(script, namespace, merged)
    registered_env = sorted(
        entry.env
        for spec in SWITCHES
        for entry in spec.entries
        if entry.env is not None and (entry.script == script or entry.script.endswith(f"/{script}"))
    )
    return {
        "schema": MANIFEST_SCHEMA,
        "arm": arm.name,
        "entry": script,
        "clips": list(arm.clips),
        "source": dict(source) if source is not None else source_state(ROOT),
        "profile": dict(arm.profile),
        "env": {key: merged.get(key) for key in registered_env},
        "switches": switches,
        "expected_blocks": dict(arm.expected_blocks),
    }


def build_arm_manifest(
    name: str,
    script: str,
    *,
    parser: argparse.ArgumentParser,
    directory: Path = ARM_DIR,
    environ: Mapping[str, str] | None = None,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Standalone builder: parse the arm with placeholder runtime arguments."""
    arm = load_arm(name, directory)
    verify_profile(arm)
    argv = [*_expanded_argv(arm, script, parser), *_placeholder_argv(parser)]
    namespace = parser.parse_args(argv)
    return build_manifest(arm, script, namespace, environ=environ, source=source)


def source_state(repo_root: Path = ROOT) -> dict[str, Any]:
    """Commit identity and whether tracked files were dirty when the arm ran."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "uncommitted", "tree_status_clean": False}
    return {"commit": commit, "tree_status_clean": not status.strip()}


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    """Write once; an existing manifest with different content aborts the run."""
    import json

    text = json.dumps(dict(manifest), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ArmConfigError(f"existing arm manifest differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def parse_args_with_arm(
    parser: argparse.ArgumentParser,
    argv: Sequence[str],
    script: str,
    *,
    directory: Path = ARM_DIR,
    environ: Mapping[str, str] | None = None,
) -> tuple[argparse.Namespace, dict[str, Any] | None]:
    """Entry-point seam: ``--arm NAME`` expands the YAML; otherwise parse as before.

    Without ``--arm`` the result is exactly ``parser.parse_args(argv)`` — the
    legacy command lines keep working unchanged.
    """
    name, rest = _extract_arm(argv)
    if name is None:
        return parser.parse_args(list(argv)), None
    arm, namespace, manifest = resolve_arm(
        name, parser, script, argv=rest, directory=directory, environ=environ
    )
    for key, value in arm.env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    namespace.arm_manifest = manifest
    return namespace, manifest
