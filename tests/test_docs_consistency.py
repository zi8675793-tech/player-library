"""Docs must stay in sync with code and must not contain broken links.

Two cheap gates, run on every `uv run pytest`:

1. `docs/current-defaults.md` is generated from code constants; if a threshold or
   default changed without regenerating, this fails instead of silently drifting.
2. Every relative Markdown link in the repo resolves to an existing file.

Both scripts are also usable standalone (see docs/README.md §9).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_defaults_match_code() -> None:
    generator = _load("generate_current_defaults", "scripts/generate_current_defaults.py")
    expected = generator.render()
    actual = generator.OUT.read_text(encoding="utf-8")
    assert actual == expected, (
        "docs/current-defaults.md 与代码常量不一致："
        "运行 uv run python scripts/generate_current_defaults.py 重新生成"
    )


def test_no_broken_doc_links() -> None:
    checker = _load("check_docs_links", "scripts/check_docs_links.py")
    broken: list[str] = []
    for doc in checker.iter_docs():
        text = doc.read_text(encoding="utf-8")
        for match in checker.LINK_RE.finditer(text):
            target = match.group(2)
            if checker.is_broken(doc, target):
                broken.append(f"{doc.relative_to(ROOT)} -> {target}")
    assert not broken, "坏链（前 10 条）：\n" + "\n".join(broken[:10])
