# 文档索引

> 状态：**active**｜更新：2026-12-02｜维护规则：新增文档必须在本页登记状态；状态变化改本页，不改原文。

`docs/` 现有 34 份文档（含本页），另有 `docs/history/` 下 9 份归档，按四类管理：**active**（现行规范/方案，读它并按它做）、**evidence**（一次实验的证据，可引用不可当规范）、**historical**（已被新结论覆盖的历史记录，仅追溯用）、**superseded**（方案被取代，保留背景）。

## 1. 新 agent / 新成员阅读顺序

1. `../AGENTS.md` — 协作总则与铁律
2. [current-state.md](current-state.md) — 现在是什么：基准、默认、主线任务、口径
3. [current-defaults.md](current-defaults.md) — 当前默认值（代码生成，勿手改）
4. [decision-layer-unification-20261130.md](decision-layer-unification-20261130.md) — 当前主线方案 P0–P6
5. [architecture.md](architecture.md) → [pipeline.md](pipeline.md) — 分层与端到端流程
6. [data-contracts.md](data-contracts.md) → [storage.md](storage.md) — 冻结契约与库结构
7. [evaluation-harness.md](evaluation-harness.md) — 怎么算过、怎么防作弊

只读这 7 份即可开工；其余文档按需查阅。

## 2. Active（现行）

| 文档 | 日期 | 作用 |
|---|---|---|
| [current-state.md](current-state.md) | 2026-12-02 | **SSOT**：基准数字、当前默认、主线任务、口径与作废声明 |
| [current-defaults.md](current-defaults.md) | 自动生成 | **默认值唯一来源**；`scripts/generate_current_defaults.py --check` 校验 |
| [non-reproducible-artifacts.md](non-reproducible-artifacts.md) | 2026-12-02 | **不可复现产物登记**：来自未回传 patch 的产物清单与 provisional 引用纪律 |
| [decision-layer-unification-20261130.md](decision-layer-unification-20261130.md) | 2026-11-30 | **当前总体方案**：四铁律、五段流水线、P0–P6 验收门 |
| [field-aligned-remediation-plan-20261202.md](field-aligned-remediation-plan-20261202.md) | 2026-12-02 | **P3 之后的执行细化**：领域对照、P0–P4 整改顺序与评测口径（分层/铁律以总体方案为准） |
| [decision-layer-adr-20261130.md](decision-layer-adr-20261130.md) | 2026-11-30 | 决策记录：D1–D6 与理由；与总体方案冲突时以总体方案为准 |
| [architecture.md](architecture.md) | 2026-11-30 | 五层架构与各层职责 |
| [pipeline.md](pipeline.md) | 2026-12-02 | 端到端 8 阶段流程 + 阶段 0 preflight 跑批硬门 + 已知流程缺陷 |
| [data-contracts.md](data-contracts.md) | 冻结 | 数据结构契约（字段不许擅自改） |
| [storage.md](storage.md) | 2026-11-30 | SQLite 表、迁移 001–016、Revision R |
| [evaluation-harness.md](evaluation-harness.md) | 2026-11-30 | 防作弊防火墙、四数据集口径、匹配层指标 |

## 3. Evidence（证据，可引用）

**决策层与基准**

[GSW–HOU 十片段独立试跑](gswhou-pilot-20261202.md)（evidence，2026-12-02）：跨比赛独立输入、固定臂、顺序摄入与回传记录。

| 文档 | 日期 | 结论要点 |
|---|---|---|
| [four-dataset-rebuild-20261130.md](four-dataset-rebuild-20261130.md) | 2026-11-30 | 四数据集复跑：LAL 33.8%、test10 53.9%、MuPNIT 37.5%、OKC 缺视频 |
| [five-game-rebuild-validation-20261129.md](five-game-rebuild-validation-20261129.md) | 2026-11-29 | 五场重建：归人 1140、档案 66、物理冲突 0 |
| [five-game-post-split-visual-audit-20261129.md](five-game-post-split-visual-audit-20261129.md) | 2026-11-29 | 逐档视觉复核：23/66 档案检出混人 |
| [gta-split-calibration-20261129.md](gta-split-calibration-20261129.md) | 2026-11-29 | GTA eps=0.21 的唯一标定依据：召回 6/16、误切 0/51 |
| [gta-split-adapter-20261129.md](gta-split-adapter-20261129.md) | 2026-11-29 | GTA 接入建档入口，默认开启 |
| [team-jersey-admission.md](team-jersey-admission.md) | 2026-11-29 | 每场队服学习 + 段级角色/队别准入的实现与限制 |
| [team-collapse-graceful-degradation-20261129.md](team-collapse-graceful-degradation-20261129.md) | 2026-11-29 | 队服模型塌缩后的降级行为（含跨队约束失效风险） |
| [r3-shadow-scan-20261129.md](r3-shadow-scan-20261129.md) | 2026-11-29 | R3 回摆延期 30 片段预注册扫描 |
| [r3-admission-replay-20261129.md](r3-admission-replay-20261129.md) | 2026-11-29 | R3 严格准入的生产落地与单变量重放 |
| [fault-chain-shadow-cp-20261128.md](fault-chain-shadow-cp-20261128.md) | 2026-11-28 | 切分阴影账本：a1 根因与同片段扩展扫描 |
| [storage-cleanup-20261130.md](storage-cleanup-20261130.md) | 2026-11-30 | 磁盘清理留痕（未动代码与黄金数据） |

**外观 / OCR 模型**

| 文档 | 日期 | 结论要点 |
|---|---|---|
| [vit768-three-dataset-comparison-20261127.md](vit768-three-dataset-comparison-20261127.md) | 2026-11-27 | ViT-768 vs OSNet-512 三场冻结对比 |
| [ebqwen-vit-default.md](ebqwen-vit-default.md) | 2026-11-28 | EBQwen+ViT-768 设为默认（质量未放行） |
| [ebqwen-pilot-20261128.md](ebqwen-pilot-20261128.md) | 2026-11-28 | EBQwen 首次 test10 对照：混入 30 号，未过线 |
| [ebqwen-score-calibration.md](ebqwen-score-calibration.md) | 2026-11-29 | EBQwen 分数按位数校准，恢复 P(读对) 语义 |
| [parseq-frame-gate-20261128.md](parseq-frame-gate-20261128.md) | 2026-11-28 | 逐帧 OCR 门槛 0.70 vs 0.85 对照 |
| [parseq-precision-parity-20261128.md](parseq-precision-parity-20261128.md) | 2026-11-28 | PARSeq 精度对齐核验 |
| [lal-parseq-stratified-audit-20261128.md](lal-parseq-stratified-audit-20261128.md) | 2026-11-29 | LAL 120 原轨盲抽：PARSeq 低于 ViT+EasyOCR 4.6–7.0pp |
| [vit-parseq-jersey-discount-experiment-20261128.md](history/vit-parseq-jersey-discount-experiment-20261128.md) | 2026-11-28 | 号码折扣实验（未成为默认） |
| [local-resampling-pilot-20261128.md](local-resampling-pilot-20261128.md) | 2026-11-28 | 局部补采样三片段试验：未达扩大条件，保持关闭 |

## 4. Historical（历史记录，仅追溯）

| 文档 | 日期 | 说明 |
|---|---|---|
| [mupnit-human-benchmark-20261127.md](mupnit-human-benchmark-20261127.md) | 2026-11-27 | MuPNIT 14 序列人工真值与三模型建档对比（非五场完整比赛） |
| [lal-min-gold-gemini-handoff.md](history/lal-min-gold-gemini-handoff.md) | 2026-11-24 | LAL 12 片段金标注的字段与口径说明；产物已在 `var/`，链接已失效 |
| [lal-min-quality-review.md](history/lal-min-quality-review.md) | 2026-11-25 | LAL v3 场边人员占用球员档案的复核 |
| [lal-min-remediation-dossier.md](history/lal-min-remediation-dossier.md) | 2026-11-25 | LAL v3 整改档案全集 |
| [lal-min-retest-2026-11-24.md](history/lal-min-retest-2026-11-24.md) | 2026-11-24 | LAL 金标注复测 |
| [vit-parseq-remediation-plan-20261128.md](history/vit-parseq-remediation-plan-20261128.md) | 2026-11-28 | ViT+PARSeq 整改验收计划（动作已完成） |
| [vit-parseq-pilot-handoff-20261128.md](history/vit-parseq-pilot-handoff-20261128.md) | 2026-11-28 | ViT+PARSeq 试点交接 |

## 5. Superseded（已被取代，仅作背景）

| 文档 | 日期 | 被谁取代 |
|---|---|---|
| [implementation-plan.md](implementation-plan.md) | 旧 | [决策层总体方案](decision-layer-unification-20261130.md)（T1–T4 → P0–P6） |
| [delivery.md](history/delivery.md) | 2026-11-17 | 当时"建议冻结交付"的判断已被后续复测推翻，见 [current-state.md](current-state.md) §4 |

## 6. 历史归档

`docs/history/` 收纳两类内容：

1. **冻结的全文存档**：不再更新，只追加。
2. **一次性历史报告**：§4 / §5 中标注为 historical / superseded 的 8 份已物理移入，避免与现行规范混在同一层。

| 路径 | 内容 |
|---|---|
| [history/current-state-archive-2026-11.md](history/current-state-archive-2026-11.md) | 旧 SSOT 全文（1559 行、77 节）归档，2026-11-30 冻结，只追加不改写 |
| `history/` 其余 8 份 | delivery、LAL 4 份、vit-parseq 3 份，见 §4 / §5 |

## 7. 生命周期与维护规则

每份 active 文档抬头写一行：`> 状态：active｜更新：YYYY-MM-DD`。evidence 文档写实验日期与一句话结论。

**改了什么，就更新哪里**（这是本索引存在的主要目的）：

| 改动 | 必须更新 |
|---|---|
| 默认后端 / 阈值 / 开关 | 改代码 → `uv run python scripts/generate_current_defaults.py` 重新生成 `current-defaults.md` |
| 新增受门控开关 / 入口布尔参数 | `app/features/switch_registry.py` 登记 + `tests/test_switch_contract.py`（不登记即红） |
| 新增/修改实验臂 | `configs/arms/*.yaml` 必须列全两个入口的 flag、env、clips、profile sha、expected blocks；`tests/test_arm_config.py` 会拒绝未知键/未登记开关，并校验 manifest 的 `switches` 由入口生成 |
| 远程跑批或 bundle 同步 | [pipeline.md](pipeline.md) §4 + `scripts/bundle_remote.py`；产物落 `var/<task-id>/` 并在 handoff 写明 bundle commit |
| 新增/修改跑批前检查 | [pipeline.md](pipeline.md) §2 阶段 0 / §3 + `scripts/preflight_run.py`；五道检查任一失败不写 `preflight.json`，`scripts/run_with_preflight.py` 无回执拒绝开跑 |
| 新基准数字、任务进度 | [current-state.md](current-state.md) §1 / §3 / §7 |
| 新增不可复现产物，或引用其数字 | [non-reproducible-artifacts.md](non-reproducible-artifacts.md)（引用必须带 `provisional`） |
| 新评测协议或口径 | [evaluation-harness.md](evaluation-harness.md) |
| 新迁移 / 表结构 | [storage.md](storage.md) |
| 契约字段 | [data-contracts.md](data-contracts.md)（冻结，需明确决策） |
| 方案变更 | [decision-layer-unification-20261130.md](decision-layer-unification-20261130.md)，理由进 [ADR](decision-layer-adr-20261130.md) |
| 新增一次性实验报告 | 建文件 + 本页 §3 登记 `evidence` |

**远程执行铁律**（`AGENTS.md` 是 skip-worktree，规则以本节为准）：

0. **每次跑批先过 preflight**：`scripts/preflight_run.py` 的五道检查（树身份 / 树清洁 / 开关可达 / 资产 / run-root）任一失败即退出 1，且不写 `preflight.json`；没有 `<run_root>/preflight.json` 时 `scripts/run_with_preflight.py` 以退出码 3 拒绝开跑。不得用放宽阈值、跳过检查或手改/伪造回执换绿。
1. 远程机器**只执行**，不写代码、不打补丁、不改阈值。
2. 任何代码改动必须走 **本地 commit → bundle → sync**：`uv run python scripts/bundle_remote.py make` 在 tracked tree 有未提交改动时拒绝打包；bundle 由 `git archive HEAD` 生成，收据记录 commit 与 sha256。
3. 远程解包后先核对 bundle 的 sha256，在解包树上跑 preflight，再运行 `--arm <name>`；臂的 flag 只能来自 `configs/arms/<name>.yaml`，manifest 的 `switches` 由入口生成，不接受手写。
4. 远程产物回传后引用前先查 [non-reproducible-artifacts.md](non-reproducible-artifacts.md)；bundle commit 不在本地历史的产物按 `provisional` 处理。

## 8. 链接策略（重要）

- **不要链接 `../var/` 下的产物**。`var/**` 已 gitignore，对任何 clone 都不存在。需要留痕时写成行内代码路径，例如 `` `../var/runs/run-xxx/summary.json` ``。2026-11-30 已把 118 条此类链接批量转为行内代码。
- **不要写 `file:///Users/...` 绝对路径**，已全部转为行内代码。
- 文档间用相对路径：`docs/` 内互相引用写 `xxx.md`，引用仓库根写 `../README.md`，`docs/history/` 内引用上级写 `../xxx.md`。
- 不在规范文档里复制默认值数字，指向 [current-defaults.md](current-defaults.md)。

## 9. 校验命令

```bash
# 默认值文档与代码是否一致（不一致退出码 1，可接 CI）
uv run python scripts/generate_current_defaults.py --check

# 全仓 Markdown 死链检查（退出码 1 表示有坏链）
uv run python scripts/check_docs_links.py
```
