# 存储清理留痕（2026-11-30）

**背景**：数据盘占用 204G / 228G，可用仅 1.8G。本次仅清理缓存与已过时实验产物，未改动 `app/`、`tests/`、`test/`、`models/` 及任何黄金数据。

清理后可用空间：**65G**（`/System/Volumes/Data` 69%）。

## 已删除内容

| 路径 | 大小 | 判定依据 |
| :--- | ---: | :--- |
| `~/.cache/uv` | 6.9G | uv 包缓存，可重下载 |
| `~/.cache/pip` | 173M | pip 包缓存 |
| 项目内 `__pycache__` / `.pytest_cache` / `.ruff_cache` / `*.pyc` | 约 0.5M | 构建缓存 |
| `var/pl-stage123-eval/run-20261126T095700Z/lal_min_162_{v2,v3,final}` | 3.0G | 同一 run 的中间迭代，全项目零引用；保留 `lal_min_162` 与 `lal_min_162_verified`（时间线最后、文档引用） |
| `var/pl-stage123-eval/run-20261126T095700Z/okc_den_224_{v2,final}` | 2.6G | 同上；保留 `okc_den_224` 与 `okc_den_224_verified` |
| `var/runs/run-20261125T091200Z-matching-retest`、`run-step2-local-test`、`run-20261125T125416-260142`、`run-20261126T150451-453212`、`run-20261125-v3-audit` | 2.7G | 零引用历史子 run |
| `var/parseq-triple-bench` | 378M | 零引用 |
| `~/Documents/agc/fast-eval` | 17G | 2026-11-26 参数扫描（cfg0~cfg4、gen_bal_w* 等）SQLite 副本，结论已落到文档 |
| `~/Documents/agc/fast-eval-v4` | 16G | 同上 |
| `var/pl-stage123-eval` | 5.0G | 2026-11-26 阶段 1-3 评测，已被后续五场重建与 v3.3 结论取代 |
| `var/parseq-acceptance` | 6.9G | 2026-11-27 PARSeq 验收，最新结论已并入 `docs/vit-parseq-jersey-discount-experiment-20261128.md` 等 |
| `var/vit-parseq-remediation-plan` | 6.7G | 2026-11-28 修复计划回放，同上 |

合计回收约 **62G**（含被删中间版本与缓存）。

## 断链提示

以下文档中的 `var/` 路径已失效，结论文字仍有效：
`vit-parseq-remediation-plan-20261128.md`、`parseq-precision-parity-20261128.md`、`parseq-frame-gate-20261128.md`、`lal-parseq-stratified-audit-20261128.md`、`ebqwen-*`、`vit768-three-dataset-comparison-20261127.md`。

如需复算，按对应文档的脚本与命令重新生成 run 目录。

## 仍可选的回收项（本次未动）

- `~/Documents/agc` 其余 2.4G（含历史 benchmark 备份）
- `var/three-dataset-rebuild` 3.0G、`var/vit-triple-bench` 2.8G、`var/lal-min-recovery` 2.0G、`var/pl-nba-okc-den` 1.5G
- `~/.cache/huggingface` 3.8G（模型缓存，删除后首次加载需重下载）
- `~/Downloads` 34G（用户自有文件，未介入）
