"""Generate docs/current-defaults.md from code constants.

The document is the single source of truth for "what the system currently runs
with". It is generated so that code and docs cannot drift: run

    uv run python scripts/generate_current_defaults.py --check

in CI (or before a delivery) and it exits non-zero when the doc is stale.

Values that are learned per match (team model radius, thresholds inside the
role heuristics) are not constants; they are listed as "not constantized" debt
instead of being silently hardcoded here.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "current-defaults.md"


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:g}"
    return f"`{value}`" if isinstance(value, str) else str(value)


def _module_constants(module: object, names: list[str], rel: str) -> list[tuple[str, str, str]]:
    rows = []
    for name in names:
        if hasattr(module, name):
            rows.append((name, _fmt(getattr(module, name)), rel))
    return rows


def _gta_names(module: object) -> list[str]:
    names = [n for n in vars(module) if n.startswith("_DEFAULT_")]
    names += [
        "_ASSIGN_MARGIN",
        "_ASSIGN_MAX_DISTANCE",
        "_OCR_CONF",
        "_OCR_SUPPORT",
        "_OCR_DOMINANCE",
    ]
    return [n for n in names if hasattr(module, n)]


def _matcher_defaults() -> list[tuple[str, str, str]]:
    from app.identity.matching import IncrementalMatcher

    rows = []
    for name, param in inspect.signature(IncrementalMatcher.__init__).parameters.items():
        if name == "self" or param.default is inspect.Parameter.empty:
            continue
        rows.append((name, _fmt(param.default), "app/identity/matching.py"))
    return rows


def _canonical_rows() -> list[tuple[str, str, str]]:
    """Every field of the one run profile, plus the sha that pins it."""
    from app.features.run_profile import canonical_profile

    profile = canonical_profile()
    rows = [
        (name, _fmt(value), "app/features/run_profile.py")
        for name, value in profile.to_dict().items()
    ]
    rows.append(("profile_sha256", f"`{profile.sha256()}`", "app/features/run_profile.py"))
    return rows


def _switch_policy_rows() -> list[tuple[str, str, str]]:
    from app.features.switch_arbiter import SwitchPolicy

    policy = SwitchPolicy()
    rows = [
        (name, _fmt(value), "app/features/switch_arbiter.py")
        for name, value in policy.to_dict().items()
    ]
    rows.append(("policy_sha256", f"`{policy.sha256()}`", "app/features/switch_arbiter.py"))
    return rows


def _entry_toggles() -> list[tuple[str, str, str]]:
    import run_real_batches

    fn = getattr(run_real_batches, "run_inference_batches", None)
    if fn is None:
        return []
    rows = []
    for name, param in inspect.signature(fn).parameters.items():
        if param.default is inspect.Parameter.empty:
            continue
        if name in {"gta_split", "role_team_admission"}:
            rows.append((name, _fmt(param.default), "run_real_batches.py"))
    return rows


def _migrations() -> list[tuple[str, str, str]]:
    files = sorted((ROOT / "app" / "storage" / "migrations").glob("*.sql"))
    if not files:
        return []
    latest = files[-1]
    return [
        ("迁移文件数", f"`{len(files)}`", "app/storage/migrations"),
        ("最新迁移", f"`{latest.name}`", "app/storage/migrations"),
    ]


def _table(rows: list[tuple[str, str, str]]) -> str:
    if not rows:
        return "_（无可内省常量）_\n"
    out = ["| 参数 | 当前值 | 来源 |", "|---|---|---|"]
    out += [f"| `{name}` | {value} | `{src}` |" for name, value, src in rows]
    return "\n".join(out) + "\n"


def render() -> str:
    import app.features.backend_defaults as backends
    import app.features.gta_split as gta
    import app.features.split as split

    backend_rows = [
        ("外观后端", _fmt(backends.DEFAULT_APPEARANCE_BACKEND), "app/features/backend_defaults.py"),
        ("OCR 后端", _fmt(backends.DEFAULT_OCR_BACKEND), "app/features/backend_defaults.py"),
        ("外观向量维度", "`768`", "app/features/appearance.py (ViTAppearanceExtractor)"),
    ]
    split_rows = _module_constants(
        split,
        [
            "_SAT_WIN_SHIFT",
            "_SAT_LOC_SHIFT",
            "_APPEARANCE_CROSS",
            "_APPEARANCE_MARGIN",
            "_APPEARANCE_STEP",
            "_APPEARANCE_COMPACT",
            "_OCR_STRONG_CONFIDENCE",
            "_OCR_WINDOW",
            "_OCR_SUPPORT",
            "_GAP_MIN_FRAMES",
            "_GAP_MIN_JUMP_DIST",
            "_GAP_MIN_NORM_DIST",
            "_GAP_MAX_IOU",
            "_GAP_APPEARANCE_DIST",
            "_GAP_SAT_DIFF",
        ],
        "app/features/split.py",
    )
    gta_rows = _module_constants(gta, _gta_names(gta), "app/features/gta_split.py")

    return f"""# 当前默认值（自动生成）

> 状态：**active**｜**勿手改**。由 `scripts/generate_current_defaults.py` 从代码常量生成。
> 校验：`uv run python scripts/generate_current_defaults.py --check`（不一致时退出码 1）。
> 文档里任何与本文冲突的数字，以本文为准；本文与代码冲突，说明代码改了没重新生成。

---

## 1. 特征后端

{_table(backend_rows)}

## 2. 基础切分（`detect_change_points`）

{_table(split_rows)}

## 3. GTA 单轨换人切分

{_table(gta_rows)}

## 4. 匹配器类默认

{_table(_matcher_defaults())}

## 5. 唯一运行档案（canonical profile）

> 所有新跑批、ingest、评测、重建都只认这一份；`profile_sha256` 是它的指纹。

{_table(_canonical_rows() + _entry_toggles())}

注意：类默认仍是 `max_prototypes=6`、`high_confidence_margin=0.01`、`require_dual_witness=False`，只用于显式构造 `IncrementalMatcher()` 的单元测试；**所有真实入口必须使用第 5 节的 canonical profile**，不得再各自覆盖。

## 6. L2 切换仲裁策略（`SwitchPolicy`）

> 切分/GTA/stitch 只产候选；只有 `SwitchArbiter` 能给出 accepted 切点或并轨。

{_table(_switch_policy_rows())}

## 7. 存储

{_table(_migrations())}

## 8. 尚未常量化（技术债）

以下阈值仍内联在函数体里，无法自动生成，修改时必须同步本文件并升版：

- `app/features/role_team.py`：角色/队别判定的躯干与下肢比例、饱和度、条纹分、`0.42` 可见度、`38.0` 队色距离、`6.0` margin。
- `app/features/jersey_team.py`：队服模型的 `accept_radius` / `min_margin` 由每场学习得到，不是常量；`detect_corpus_team_collapse` 的 20 / 10% / 90%。
- `app/identity/matching.py`：`matching.py:1995-2115` 的特例阈值（0.025 / 0.045 / 0.012 / 0.11 / 0.06）仍为内联常量，决策层 P4 会统一下线。
- `app/identity/consolidation.py`：合并 margin 仍为内联常量，P5 会改为执行全局解。
"""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只校验，不写文件")
    args = parser.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"STALE: {OUT.relative_to(ROOT)} 与代码常量不一致，请重新生成")
            return 1
        print(f"OK: {OUT.relative_to(ROOT)} 与代码常量一致")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"WROTE: {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
