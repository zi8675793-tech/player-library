#!/usr/bin/env python3
"""Hash both local OKC sets, query remote hashes, emit missing-only commands.

No upload is performed unless --execute is explicitly supplied. Run this on the
local machine while the remote queue runs; OKC is the last GPU stage.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from verify_remote_queue import sha, write_new


def inventory(directory: Path) -> dict[str, dict]:
    result = {}
    for path in sorted(directory.glob("*.mp4")):
        clip = path.stem.split("_", 1)[0]
        if not clip.isdecimal() or clip in result:
            raise ValueError(f"ambiguous clip: {path}")
        result[clip] = {"name": path.name, "sha256": sha(path), "bytes": path.stat().st_size}
    return result


def plan_sync(first: dict, second: dict, remote: dict) -> dict:
    if set(first) != set(second):
        raise ValueError("local clip inventories differ")
    if not set(remote) <= set(first):
        raise ValueError("remote contains unexpected clips")
    missing, conflicts = [], []
    for clip in sorted(first, key=int):
        if first[clip]["sha256"] != second[clip]["sha256"]:
            raise ValueError(f"local copies differ: {clip}")
        if clip not in remote:
            missing.append(first[clip]["name"])
        elif first[clip]["sha256"] != remote[clip]["sha256"]:
            conflicts.append(clip)
    return {"missing": missing, "conflicts": conflicts, "identical": len(remote) - len(conflicts)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--compression-input",
        type=Path,
        default=Path("var/pl-nba-okc-den/run-20261126T091312Z/compression-input"),
    )
    p.add_argument("--downloads", type=Path, default=Path.home() / "Downloads/20250506_OKC_DEN")
    p.add_argument("--remote", default="root@connect.bjb1.seetacloud.com")
    p.add_argument("--port", type=int, default=18002)
    p.add_argument("--hostname", help="Optional real IP; original host key remains pinned")
    p.add_argument(
        "--remote-dir",
        default="/root/autodl-tmp/player-library/var/pl-nba-okc-den/run-20261126T091312Z/video",
    )
    p.add_argument(
        "--remote-inventory",
        type=Path,
        help="Use previously captured remote-inventory.manifest.json",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    first, second = inventory(args.compression_input), inventory(args.downloads)
    if len(first) != 224:
        p.error(f"expected 224 videos, found {len(first)}")
    transport = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", str(args.port)]
    if args.hostname:
        host = args.remote.split("@")[-1]
        transport += ["-o", f"Hostname={args.hostname}", "-o", f"HostKeyAlias=[{host}]:{args.port}"]
    if args.remote_inventory:
        from verify_remote_queue import manifest_at

        captured = manifest_at(args.remote_inventory)
        remote = {x["name"].split(".")[0]: x for x in captured["okc"]}
    else:
        code = (
            "import pathlib,hashlib,json; "
            f"p=pathlib.Path({args.remote_dir!r}); "
            "print(json.dumps({x.stem:{'name':x.name,'sha256':hashlib.file_digest(x.open('rb'),'sha256').hexdigest()} "
            "for x in p.glob('*.mp4')}))"
        )
        # file_digest is Python 3.11-only; stream hashes on the remote Python 3.10 host.
        code = code.replace(
            "hashlib.file_digest(x.open('rb'),'sha256').hexdigest()", "hash_file(x)"
        )
        code = (
            "import hashlib\ndef hash_file(p):\n h=hashlib.sha256()\n with p.open('rb') as f:\n"
            "  for b in iter(lambda:f.read(4194304),b''):h.update(b)\n return h.hexdigest()\n"
        ) + code
        r = subprocess.run(
            [*transport, args.remote, "/root/miniconda3/bin/python -"],
            input=code,
            capture_output=True,
            text=True,
            check=True,
        )
        remote = json.loads(r.stdout)
    plan = plan_sync(first, second, remote)
    args.out.mkdir(parents=True, exist_ok=False)
    files = args.out / "okc-missing.manifest.txt"
    files.write_text("".join(name + "\n" for name in plan["missing"]))
    source = str(args.compression_input.resolve()) + "/"
    destination = f"{args.remote}:{args.remote_dir}/"
    command = [
        "rsync",
        "-avL",
        "--ignore-existing",
        "--partial",
        "--files-from",
        str(files.resolve()),
        "-e",
        shlex.join(transport),
        source,
        destination,
    ]
    value = {
        "schema": "okc-sync-manifest-v2",
        "local_counts": [len(first), len(second)],
        "remote_count": len(remote),
        "first": first,
        "second": second,
        "remote": remote,
        **plan,
        "rsync_argv": command,
        "rsync_command": shlex.join(command),
        "execute": args.execute,
        "note": "Conflicts are never overwritten; remote queue rehashes all 224.",
    }
    write_new(args.out / "okc-sync.manifest.json", value)
    print(json.dumps(value, indent=2))
    if plan["conflicts"]:
        return 1
    if args.execute:
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
