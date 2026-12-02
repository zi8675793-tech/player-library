"""Check (and optionally fix) links in project Markdown docs.

Usage:
    uv run python scripts/check_docs_links.py           # report only
    uv run python scripts/check_docs_links.py --fix-var # turn ../var/ links into plain provenance text

Why `../var/` links are converted instead of repaired: `var/**` is gitignored, so
those artifacts never exist for anyone who clones the repo. Keeping them as
clickable links guarantees 404s; keeping the path as inline code preserves
provenance without pretending the file is downloadable.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SKIP_PREFIX = ("http://", "https://", "mailto:", "#")


def iter_docs() -> list[Path]:
    return sorted(p for p in ROOT.rglob("*.md") if ".venv" not in p.parts and "var" not in p.parts)


def is_broken(doc: Path, target: str) -> bool:
    if target.startswith(SKIP_PREFIX):
        return False
    path_part = unquote(target.split("#", 1)[0])
    if not path_part:
        return False
    resolved = (doc.parent / path_part).resolve()
    return not resolved.exists()


def fix_var_links(doc: Path, text: str) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        label, target = match.group(1), match.group(2)
        if not target.startswith("../var/") and "/var/" not in target:
            return match.group(0)
        nonlocal count
        count += 1
        return f"{label}（`{target}`）"

    return LINK_RE.sub(repl, text), count


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix-var", action="store_true")
    args = parser.parse_args()

    broken: list[tuple[Path, str]] = []
    fixed_total = 0
    for doc in iter_docs():
        text = doc.read_text(encoding="utf-8")
        if args.fix_var:
            new_text, n = fix_var_links(doc, text)
            if n:
                doc.write_text(new_text, encoding="utf-8")
                fixed_total += n
                text = new_text
        for match in LINK_RE.finditer(text):
            target = match.group(2)
            if is_broken(doc, target):
                broken.append((doc.relative_to(ROOT), target))

    if args.fix_var:
        print(f"converted ../var/ links: {fixed_total}")
    print(f"broken links: {len(broken)}")
    for doc, target in broken:
        print(f"  {doc} -> {target}")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
