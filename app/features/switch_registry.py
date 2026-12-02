"""The single registry of gated behaviours and how each entry can turn them on.

A run manifest may only claim switches that are registered here.  For every
switch the contract test (``tests/test_switch_contract.py``) proves three
things:

1. the engine consumption point exists and actually reads the name
   (``engine_module`` / ``engine_symbol`` / ``engine_param``);
2. every declared entry can really set it (a boolean ``add_argument`` flag
   reflected from the entry source, or an environment variable the engine
   reads);
3. the value in force with no flag and no env var is the registered default
   (the engine's own default object is read, not a copied constant).

``exposed=False`` means the engine has the switch but no entry can set it yet.
``validate_manifest_switches`` rejects any manifest that turns such a switch
on, and rejects unknown keys outright.  The 2026-12-02 phase-1 arm1 manifest
showed why that matters: it claimed ``consistency_gate`` and
``prefer_consistency_split`` while the standard ingest constructed
``SwitchPolicy()`` and never passed ``consistency_gate``; only an unmerged
remote patch made them effective (see docs/non-reproducible-artifacts.md).
Those two switches are exposed here only because the entry wiring now exists
in this tree; remove the entry and the contract test goes red again.

Adding a switch: add a ``SwitchSpec`` here, keep the entry flag and the engine
parameter in sync, and add a default reader to the contract test (the test
fails when a registered switch has no reader).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EntrySwitch:
    """One way one entry point can turn a switch on.

    ``flag`` is the CLI option string as reflected from the entry's parser.
    ``env`` is an environment variable the shared pipeline reads.  ``default``
    is the value in force when neither flag nor env is present; for a
    ``--no-*`` flag it is the switch's value, not the action's default.
    ``flag_value`` is the switch's value when the flag is passed.
    """

    script: str
    flag: str | None = None
    env: str | None = None
    default: bool | str | None = False
    flag_value: bool = True


@dataclass(frozen=True)
class SwitchSpec:
    name: str
    description: str
    kind: str  # "cli" or "env"
    default: bool | str | None
    engine_module: str
    engine_symbol: str
    engine_param: str
    entries: tuple[EntrySwitch, ...] = ()
    manifest_keys: tuple[str, ...] = ()
    off_values: tuple[str, ...] = ()
    exposed: bool = True
    blocked_by: str = ""
    proofs: tuple[str, ...] = ()

    def keys(self) -> tuple[str, ...]:
        return self.manifest_keys or (self.name,)

    def entry_for(self, script: str) -> EntrySwitch | None:
        for entry in self.entries:
            if entry.script == script or entry.script.endswith(f"/{script}"):
                return entry
        return None


SWITCHES: tuple[SwitchSpec, ...] = (
    # -- CLI switches on run_real_batches.py ---------------------------------
    SwitchSpec(
        name="strict_switch_policy",
        description="Route split candidates through SwitchPolicy before writing segments.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="run_inference_batches",
        engine_param="strict_switch_policy",
        entries=(
            EntrySwitch("run_real_batches.py", flag="--strict-switch-policy"),
            EntrySwitch("scripts/ingest_lal_min_162.py", flag="--strict-switch-policy"),
        ),
        proofs=("tests/test_switch_arbiter.py::test_policy_sha_is_stable_and_changes_with_policy",),
    ),
    SwitchSpec(
        name="defer_identity_oscillation",
        description="R3 admission: defer whole tracks whose strong OCR timeline alternates.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="load_clip",
        engine_param="defer_identity_oscillation",
        entries=(
            EntrySwitch("run_real_batches.py", flag="--defer-identity-oscillation"),
            EntrySwitch("scripts/ingest_lal_min_162.py", flag="--defer-identity-oscillation"),
        ),
        proofs=("tests/test_track_integrity.py::test_load_clip_default_off_is_unchanged",),
    ),
    SwitchSpec(
        name="gta_split",
        description="GTA single-track switch splitter; default on, --no-gta-split is the rollback.",
        kind="cli",
        default=True,
        engine_module="run_real_batches",
        engine_symbol="run_inference_batches",
        engine_param="gta_split",
        entries=(EntrySwitch("run_real_batches.py", flag="--gta-split", default=True),),
        proofs=(
            "tests/test_gta_split.py::test_load_clip_default_is_enabled",
            "tests/test_gta_split.py::test_load_clip_explicit_off_keeps_single_segment",
        ),
    ),
    SwitchSpec(
        name="local_resampling",
        description="Bounded gap sampling for split detection; pilot kept it off.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="run_inference_batches",
        engine_param="local_resampling",
        entries=(EntrySwitch("run_real_batches.py", flag="--local-resampling"),),
    ),
    SwitchSpec(
        name="promote_pending_boundaries",
        description="Keep high-score pending cuts as isolated transition segments.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="run_inference_batches",
        engine_param="promote_pending_boundaries",
        entries=(EntrySwitch("run_real_batches.py", flag="--promote-pending-boundaries"),),
        proofs=(
            "tests/test_pending_boundary_promotion.py::test_buffer_pending_change_point_keeps_a_pending_band",
        ),
    ),
    SwitchSpec(
        name="role_team_admission",
        description="Per-match team learning and segment role/team admission; default on.",
        kind="cli",
        default=True,
        engine_module="run_real_batches",
        engine_symbol="run_inference_batches",
        engine_param="role_team_admission",
        entries=(
            EntrySwitch(
                "run_real_batches.py",
                flag="--no-role-team-admission",
                default=True,
                flag_value=False,
            ),
        ),
        proofs=("tests/test_team_admission_wiring.py",),
    ),
    # -- CLI switches on scripts/ingest_lal_min_162.py -----------------------
    SwitchSpec(
        name="cross_clip_team_model",
        description="Learn one match team model across clips and feed later clips.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="load_clip",
        engine_param="collect_semantics",
        entries=(EntrySwitch("scripts/ingest_lal_min_162.py", flag="--cross-clip-team-model"),),
    ),
    SwitchSpec(
        name="stitch_after_l1a",
        description="Re-arbitrate standalone short tracks after L1a segment semantics.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="load_clip",
        engine_param="stitch_after_l1a",
        entries=(EntrySwitch("scripts/ingest_lal_min_162.py", flag="--stitch-after-l1a"),),
    ),
    SwitchSpec(
        name="number_timeline_rescue",
        description="Run an independent PARSeq number timeline when a long track yields no cut.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="load_clip",
        engine_param="number_timeline_extractor",
        entries=(EntrySwitch("scripts/ingest_lal_min_162.py", flag="--number-timeline-rescue"),),
        proofs=(
            "tests/test_switch_arbiter.py::test_same_team_number_timeline_rescue_stays_pending",
        ),
    ),
    # -- Engine-only switches: registered so a manifest cannot pretend ------
    SwitchSpec(
        name="consistency_gate",
        description="Within-segment consistency proposals via ConsistencyContext.",
        kind="cli",
        default=False,
        engine_module="run_real_batches",
        engine_symbol="load_clip",
        engine_param="consistency_gate",
        entries=(
            EntrySwitch("run_real_batches.py", flag="--consistency-gate"),
            EntrySwitch("scripts/ingest_lal_min_162.py", flag="--consistency-gate"),
        ),
        proofs=(
            "tests/test_segment_consistency.py::test_default_off_never_reads_context_and_is_byte_identical",
        ),
    ),
    SwitchSpec(
        name="prefer_consistency_split",
        description="SwitchPolicy field preferring a supported interior consistency split.",
        kind="cli",
        default=False,
        engine_module="app.features.switch_arbiter",
        engine_symbol="SwitchPolicy",
        engine_param="prefer_consistency_split",
        entries=(
            EntrySwitch("run_real_batches.py", flag="--prefer-consistency-split"),
            EntrySwitch("scripts/ingest_lal_min_162.py", flag="--prefer-consistency-split"),
        ),
        proofs=(
            "tests/test_consistency_split_preference.py::test_supported_internal_colour_run_splits_without_drift_or_ocr_and_conserves_rows",
        ),
    ),
    SwitchSpec(
        name="state_aware_team_rules",
        description="State-aware team hard rules consuming L0 State/reliability.",
        kind="cli",
        default=False,
        engine_module="app.identity.matching",
        engine_symbol="IncrementalMatcher",
        engine_param="state_aware_team_rules",
        exposed=False,
        blocked_by="canonical profile does not pass state_aware_team_rules to IncrementalMatcher.",
        proofs=(
            "tests/test_state_aware_team_rules.py::test_disabled_switch_is_byte_equivalent_to_legacy_on_score_details",
        ),
    ),
    # -- Environment switches (process-wide, read by the shared pipeline) ---
    SwitchSpec(
        name="segment_trim",
        description="Replay remote drift scores to trim rejected segment edges.",
        kind="env",
        default=None,
        engine_module="app.features.segment_trim",
        engine_symbol="TrimContext",
        engine_param="PLAYER_LIBRARY_SEGMENT_TRIM_SCORES",
        manifest_keys=("segment_trim", "PLAYER_LIBRARY_SEGMENT_TRIM_SCORES"),
        entries=(
            EntrySwitch("run_real_batches.py", env="PLAYER_LIBRARY_SEGMENT_TRIM_SCORES"),
            EntrySwitch("scripts/ingest_lal_min_162.py", env="PLAYER_LIBRARY_SEGMENT_TRIM_SCORES"),
        ),
        proofs=("tests/test_segment_trim.py::test_environment_replay_rejects_stale_geometry",),
    ),
    SwitchSpec(
        name="decision_mode",
        description="Unified decision layer rollback switch; legacy is the default.",
        kind="env",
        default="legacy",
        engine_module="app.identity.decision_policy",
        engine_symbol="current_policy",
        engine_param="PLAYER_LIBRARY_DECISION_MODE",
        manifest_keys=("decision_mode", "PLAYER_LIBRARY_DECISION_MODE"),
        off_values=("legacy",),
        entries=(
            EntrySwitch(
                "run_real_batches.py",
                env="PLAYER_LIBRARY_DECISION_MODE",
                default="legacy",
            ),
            EntrySwitch(
                "scripts/ingest_lal_min_162.py",
                env="PLAYER_LIBRARY_DECISION_MODE",
                default="legacy",
            ),
        ),
        proofs=(
            "tests/test_decision_invariants.py::test_policy_defaults_to_legacy_and_rejects_appearance_only_accept",
        ),
    ),
    SwitchSpec(
        name="appearance_aggregation",
        description="Track aggregation rollback: medoid is the default, mean is opt-in.",
        kind="env",
        default="medoid",
        engine_module="app.features.appearance",
        engine_symbol="current_track_aggregation",
        engine_param="PLAYER_LIBRARY_APPEARANCE_AGGREGATION",
        manifest_keys=("appearance_aggregation", "PLAYER_LIBRARY_APPEARANCE_AGGREGATION"),
        off_values=("medoid", "legacy"),
        entries=(
            EntrySwitch(
                "run_real_batches.py",
                env="PLAYER_LIBRARY_APPEARANCE_AGGREGATION",
                default="medoid",
            ),
            EntrySwitch(
                "scripts/ingest_lal_min_162.py",
                env="PLAYER_LIBRARY_APPEARANCE_AGGREGATION",
                default="medoid",
            ),
        ),
        proofs=("tests/test_appearance_aggregation.py::test_default_is_legacy_medoid",),
    ),
    SwitchSpec(
        name="appearance_batch",
        description="Appearance encoder mini-batch size; unset keeps the default 32, env pins it for reproducibility.",
        kind="env",
        default=None,
        engine_module="app.features.appearance",
        engine_symbol="AppearanceExtractor",
        engine_param="PLAYER_LIBRARY_APPEARANCE_BATCH",
        manifest_keys=("appearance_batch", "PLAYER_LIBRARY_APPEARANCE_BATCH"),
        entries=(
            EntrySwitch("run_real_batches.py", env="PLAYER_LIBRARY_APPEARANCE_BATCH"),
            EntrySwitch("scripts/ingest_lal_min_162.py", env="PLAYER_LIBRARY_APPEARANCE_BATCH"),
        ),
        proofs=("tests/test_appearance_batch_env.py::test_env_pins_batch_size",),
    ),
)

BY_NAME: dict[str, SwitchSpec] = {spec.name: spec for spec in SWITCHES}
BY_MANIFEST_KEY: dict[str, SwitchSpec] = {key: spec for spec in SWITCHES for key in spec.keys()}


def is_on(spec: SwitchSpec, value: Any) -> bool:
    """Whether a manifest value claims the switch is active."""
    if value is None or value is False or value == "":
        return False
    if spec.kind == "env" and isinstance(value, str):
        return value.strip().lower() not in spec.off_values
    return bool(value)


def manifest_switches(
    script: str,
    values: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build an entry's manifest ``switches`` block from parsed values.

    ``values`` maps argparse destinations to what the parser produced for this
    run; ``environ`` is the process environment the run will see.  Nothing is
    copied from a previous manifest, so a hand-written ``true`` cannot survive.
    Pass the result to :func:`validate_manifest_switches` before writing it.
    """
    environ = environ or {}
    result: dict[str, Any] = {}
    for spec in SWITCHES:
        entry = spec.entry_for(script)
        if entry is None:
            continue
        if entry.flag is not None:
            dest = entry.flag.removeprefix("--").replace("-", "_")
            passed = bool(values.get(dest, False))
            result[spec.name] = passed if entry.flag_value else not passed
        elif entry.env is not None:
            result[spec.name] = environ.get(entry.env) or spec.default
    return result


def validate_manifest_switches(
    switches: Mapping[str, Any], *, entry: str | None = None
) -> list[str]:
    """Return one message per reason a manifest's ``switches`` block is not real.

    An unknown key is an error even when its value is false: a typo must not
    silently record a switch that no code reads.  A switch that is on must be
    exposed, and, when ``entry`` is given, must be settable from that entry.
    """
    errors: list[str] = []
    for key, value in switches.items():
        spec = BY_MANIFEST_KEY.get(key)
        if spec is None:
            errors.append(f"unknown switch {key!r}: register it in switch_registry")
            continue
        if not is_on(spec, value):
            continue
        if not spec.exposed:
            errors.append(
                f"{spec.name}: declared {value!r} but no entry can set it "
                f"({spec.blocked_by or 'not wired'})"
            )
            continue
        if spec.kind == "cli" and entry is not None and spec.entry_for(entry) is None:
            errors.append(f"{spec.name}: {entry} has no way to set this switch")
    return errors
