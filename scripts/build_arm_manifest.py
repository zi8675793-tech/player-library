"""Build arm manifests without running inference or touching labels.

The ``switches`` block is generated from the arm's parsed namespace by
``app.features.switch_registry.manifest_switches`` and validated against the
entry; a mismatch aborts. Nothing is copied from a previous manifest.

Examples:
  # every arm for the ingest entry, written next to a run directory
  uv run python scripts/build_arm_manifest.py --entry ingest --out-dir var/arms-20261202

  # one arm, JSON on stdout
  uv run python scripts/build_arm_manifest.py --entry ingest --arm arm1-fixed

  # validate the arm files only
  uv run python scripts/build_arm_manifest.py --check
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features.arm_config import (  # noqa: E402
    CONFIG_SCHEMA,
    MANIFEST_SCHEMA,
    available_arms,
    build_arm_manifest,
    write_manifest,
)
from app.features.switch_registry import BY_NAME, is_on  # noqa: E402

ENTRIES = {
    "ingest": "scripts/ingest_lal_min_162.py",
    "batches": "run_real_batches.py",
}


def _parser_for(entry: str) -> argparse.ArgumentParser:
    module = importlib.import_module(
        "scripts.ingest_lal_min_162" if entry == "ingest" else "run_real_batches"
    )
    return module.build_parser()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", choices=sorted(ENTRIES), default="ingest")
    parser.add_argument("--arm", action="append", default=None, help="repeatable; default all")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--check", action="store_true", help="validate arms and print a summary; write nothing"
    )
    args = parser.parse_args()

    script = ENTRIES[args.entry]
    names = args.arm or list(available_arms())
    if not names:
        raise SystemExit("no arms found under configs/arms")
    parser_for_arm = _parser_for(args.entry)

    manifests: dict[str, Any] = {}
    for name in names:
        manifest = build_arm_manifest(name, script, parser=parser_for_arm)
        assert manifest["schema"] == MANIFEST_SCHEMA
        manifest["config_schema"] = CONFIG_SCHEMA
        manifests[name] = manifest

    if args.check:
        for name, manifest in manifests.items():
            on = sorted(
                key for key, value in manifest["switches"].items() if is_on(BY_NAME[key], value)
            )
            print(f"{name}: ok, switches on {on or 'none'}")
        return

    if args.out_dir is None:
        print(json.dumps(manifests, ensure_ascii=False, indent=2, allow_nan=False))
        return

    for name, manifest in manifests.items():
        path = args.out_dir / f"{name}-manifest.json"
        write_manifest(path, manifest)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
