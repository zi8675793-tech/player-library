# ViT-768＋PARSeq 同号折扣准入实验（2026-11-28）

本页记录修复计划第 1 项（无变化对照锁基线）与第 2 项（同号准入单变量实验）的执行结果。
运行目录：`var/vit-parseq-remediation-plan/run-20261128T151036Z/`。所有重放复用冻结机器特征，
纯本地 CPU，推理阶段零标签；人工身份只在独立评分防火墙冻结后打开。

## 交付的代码与工具

- `app/identity/matching.py`：新增两个匹配器旋钮，**默认关闭，基线逐段不变**。
  - `jersey_discount_raw_cap`（默认 0.35）：享受同号折扣的原始余弦距离上限。
  - `require_team_for_jersey_discount`（默认 False）：折扣前要求双方独立、跨时点稳定且一致的队别证据。
  - 六处折扣点（`_pair_distance`、`_best_distance`、见证候选、待定邻近图、全局 2-opt、残差聚类）统一受这两个旋钮约束。
- `scripts/replay_frozen_gallery.py`：拷贝冻结库→清空图库状态→按冻结配置＋单变量覆盖冷启动重算→导出预测/摘要/指纹。`role-team.json` 可选，缺失时回退库内段元数据。
- `scripts/score_replay_arms.py`：两阶段防火墙。`prepare` 把各臂归档身份重映射到原 MuPNIT 战役的精确机器几何（`PREPARED.pin` 哈希锁定），不开答案；`score` 独立进程验指纹后才开 truth-vault。
- `scripts/export_t3_replay.py`：把 test10 重放导出为可验证 T3 运行，供金标准 A/B 评分。
- `scripts/regression_gate.py`：第 1 项回归门禁。双裁决（相对基线有无退步／绝对试用线是否达到），指纹不符或缺件判 `unverified` 并阻止晋级。
- `tests/test_jersey_discount_admission.py`：7 项机制测试（异队同号不折扣、同人跨镜头同号仍合档、队别不明保留普通外观路径、单帧队别不算稳定、默认关闭保留旧行为、上限拦截/保留）。

## 第 1 项：无变化对照已锁住

- MuPNIT 五场：重放划分与冻结预测**逐段一致**（0 差异），独立评分与旧冻结分数**逐项一致**（0 mismatch）。
- test10：重放划分与冻结一致（仅冷启动 UUID 重命名），A 口径 42/70、38.27 秒，B 口径 27 号 42/70、15 号 45/48，与冻结基线完全相同。

## 第 2 项：五个臂的 MuPNIT 结果（IoU 0.5，all_profiles，整数分子）

| 臂 | 正确覆盖 | 混入观测 | 混入率 | 最差场混入 | 最差场正确覆盖 | 多余碎档 |
| --- | --- | --- | --- | --- | --- | --- |
| baseline（折扣 0.35，无门控） | 67.73% | 5,046 | 2.52% | 3,320 | 43.61% | 261 |
| team-gate（队别门控） | 67.55% | 4,858 | 2.43% | 3,319 | 43.61% | 250 |
| cap025（上限 0.25） | 67.40% | 4,543 | 2.29% | 3,275 | 43.56% | 236 |
| cap020（上限 0.20） | 68.56% | 4,808 | 2.38% | **3,536↑** | 49.32% | 240 |
| cap000-diagnostic（关闭折扣） | **67.85%↑** | **2,350** | **1.19%** | **1,025** | **46.31%↑** | **223** |

test10 五臂**完全一致**：27 号 42/70、38.27 秒，15 号 45/48，0 已知混入、0 物理冲突。
折扣收紧对 test10 无任何影响——其 27 号缺口是 OCR 投票问题（计划第 4 项），不是折扣。

## 关键诊断：最差场错并的真正桥边

`0021600457` 的 52/129 错并（格林/詹姆斯，均读 23、均被判 TEAM_A 0.99）：

- 两队侧最近原始距离 **0.2469**（`1_2_0`↔`17_14_180`），**低于普通门槛 0.25**。
- 因此任何 ≥0.25 的上限都保留这条桥边的折扣；队别门控因分类器塌缩（双方都稳定判同队）而失效。
- 只有关闭折扣（cap000）才拆开该错并：最差场混入 3,320→1,025（-69%），单档 2,312 次混入消失。
- 这正命中计划预见的 fallback：「双方仍被稳定却错误地分到同队」→需队别可靠性实验或「同号归属再需一份干净外观见证」。

## 面板回归：LAL–MIN / OKC–DEN 十臂（2026-11-29 远程批次）

两场比赛都改为远程重提特征后重放（OKC 冻结库原为空文件）。面板锚点固定：LAL 96 锚点／83 分母、
OKC 96 锚点／90 分母；prepare 阶段零标签，评分进程验指纹后才开 truth。

| 面板 | 臂 | 正确/分母 | 待定 | 误合并 | 分裂 | mAP |
| --- | --- | --- | --- | --- | --- | --- |
| LAL–MIN | baseline | 66/83 | 17 | 0 | 0 | 0.9162 |
| LAL–MIN | team-gate | 66/83 | 17 | 0 | 0 | 0.9162 |
| LAL–MIN | cap025 | **68/83** | 15 | 0 | 0 | 0.9162 |
| LAL–MIN | cap020 | **68/83** | 15 | 0 | 0 | 0.9162 |
| LAL–MIN | cap000 | 63/83 | 20 | 0 | 0 | 0.9162 |
| OKC–DEN | baseline | 71/90 | 18 | 0 | 1 | 0.9462 |
| OKC–DEN | team-gate | 71/90 | 18 | 0 | 1 | 0.9462 |
| OKC–DEN | cap025 | **72/90** | 18 | 0 | 0 | 0.9462 |
| OKC–DEN | cap020 | **72/90** | 18 | 0 | 0 | 0.9462 |
| OKC–DEN | cap000 | 68/90 | 22 | 0 | 0 | 0.9462 |

- **基线重放与冻结结果逐项一致**：OKC 71/90（0 误合并、1 分裂）、LAL 66/83（0 分裂）——第 1 项的
  基线锁定现在不仅覆盖 MuPNIT/test10，也覆盖两场真实比赛面板。
- **收紧折扣（0.25/0.20）在两面板上都提升覆盖**：LAL +2、OKC +1，且不产生误合并，OKC 的 1 个分裂消失。
  两档结果相同，说明触发边界在 0.25 以下。
- **关闭折扣（cap000）在两面板上同向退步 3 个锚点**：LAL 66→63/83（待定 17→20）、OKC 71→68/90
  （待定 18→22），与 MuPNIT「关闭折扣降低归档覆盖」一致；两场同向说明这不是单场噪声。
- **队别门控在两个面板上完全无影响**（与 MuPNIT 分类器塌缩诊断一致）。
- **与 MuPNIT 的冲突仍在**：MuPNIT 聚合上 cap025 正确覆盖 67.40% < 基线 67.73%，而面板是提升。
  因此仍**不切换默认配置**；差别提示需要按比赛隔离的留出验证来判定哪类比赛受益。
- 耗时说明：重放是单进程 CPU 图计算，多臂并发会互相抢核（历史条目 425–1,333 秒不等）；
  cap000 关闭折扣后待定段更多、未决集合更大，单臂就需约 2,174 秒（OKC）。
- 机器可读汇总（含逐臂重放秒数）：`var/vit-parseq-remediation-plan/run-20261128T151036Z/item4/panel-final/panel-table.{md,json}`。

## 回归门禁裁决

- **cap000**：`no_regression=True`（正确覆盖↑、混入↓、最差场混入↓、碎档↓），`absolute_trial_line=False`。
  唯一未达项是 test10 27 号 42/70<57、曝光 38.27s<50s——**基线同样未达**，属 OCR 缺口，非匹配改动可修。
- **team-gate**：`no_regression=False`（正确覆盖 67.73→67.55 退步）。按计划停止条件撤回。
- **cap025**：正确覆盖退步（67.40<67.73），撤回。
- **cap020**：最差场混入反升（3,320→3,536），拒绝。

## 本轮结论与默认配置决定

1. 计划规定的两个单变量候选（队别门控、上限 0.25）在冻结证据上**均不能干净修复最差场**，且轻微退步正确覆盖；按停止条件保留失败回执并撤回。
2. **关闭同号折扣**在 MuPNIT 上无退步（混入减半、最差场错并拆开、碎档减少），但会降低归档覆盖
   （70.81→69.78，更多待定），且 **LAL/OKC 面板各退步 3 个锚点**——两场同向，不能作为默认。
3. **收紧折扣到 0.25/0.20** 是面板上唯一双赢的改动（LAL +2、OKC +1，0 误合并，OKC 分裂清零），
   但在 MuPNIT 聚合上覆盖略退（67.40% vs 67.73%），两者冲突，**暂不切换默认**。
4. test10 的 27 号恢复必须走第 4 项（PARSeq 投票/命名），匹配改动无效；第 4 项实验显示规则可
   +4~5 个锚点，但会拖入污染轨迹的他人帧，同样默认关闭。
5. **本轮不切换任何默认配置。** 三个旋钮（两个折扣旋钮 + `vote_mass_dominance`）均以默认关闭/
   原值落地，基线逐段不变，作为可复现实验工具。其余前置条件（面板回归）已完成；仍缺：
   按比赛隔离的留出盲验、队别可靠性或「干净外观见证」实验、轨迹切分。

## 第 4 项：投票优势（vote-mass dominance）实验

代码：`app/features/jersey_number.py` 在 `_aggregate_track_predictions` 增加一条可选的
确认分支——同一号码出现在 ≥3 帧、平均置信度 ≥ `min_track_confidence`、且票量与次优号码
之比 ≥2 时，即使均值裕度不足 `min_vote_margin` 也确认。该分支由新旋钮
`vote_mass_dominance`（默认 **False**）控制；`JerseyNumberExtractor` 与
`JerseyNumberParseqExtractor` 均可开启，默认行为与基线逐段一致。测试
`tests/test_dual_stream_features.py` 覆盖默认关闭、开启确认、置信度下限、3 帧下限四种情形。

冻结特征实验（`item4/patch_dominance.py`，只改 `feature_json` 已存投票，不重提特征；
冻结特征不含单帧冲突标记，故为规则效果的上界）：

- **test10**：仅 3 个片段满足规则（`3_6_511`→27、`3_9_99`→30、`43_2_0`→7）。重放后分配段 161→163。
  - A 口径：27 号 **42→47/70**，曝光 38.27→**42.73 秒**；15 号 45/48 不变；碎片 1、身份数 2 不变。
  - B 口径：27 号 **42→46/70**，曝光 38.27→42.02 秒；15 号 45/48 不变。
  - **代价**：B 口径出现 1 个已知他人样本混入（`jersey:30`，20 帧观测，来自 `3_6_511` 本身），
    物理冲突 0。单段消融（只补 `3_6_511`）结果完全相同，说明增益与污染都来自该段。
  - 根因：`3_6_511` 是**混入两名球员的污染轨迹**（同段 frame 511 人工审查为 30 号），
    整段延期掩盖了它；规则把整段并入 27 号，救回真实 27 号帧的同时拖入 30 号帧。
- **MuPNIT 五场**（63 个片段被补号）：

  | 指标 | 基线 | 投票优势 | 变化 |
  | --- | --- | --- | --- |
  | 正确覆盖 | 67.73% | **69.59%** | +1.86pt |
  | 混入观测 | 5,046 | 5,217 | +171（率 2.52→2.53%） |
  | 最差场混入（0021600457） | 3,320 | 3,469 | +149 |
  | 最差场覆盖 | 43.61% | 43.93% | +0.32pt |
  | 多余碎档 | 261 | 273 | +12 |

**裁决**（`item4/gate-dominance.json`）：`no_regression=False`、`absolute_trial_line=False`。
覆盖全面上升，但混入、最差场混入、碎档、test10 已知污染四项安全指标同时退步。
按项目"已知污染必须为零"的铁律与第 2 项先例，**规则以默认关闭落地**，不切换默认；
其收益依赖轨迹切分（把混人轨迹拆开）后才能安全兑现，属后续工作。

同时确认：test10 27 号其余缺口不是投票规则可修——`68_13_1114`、`50_7_318` 是真实 OCR 误读为 23，
`43_9_199` 只有 3 帧单帧读数，需要更多采样帧与模型侧改进（远程重提特征）。

## 缺口与后续

- 面板回归本轮已全部完成（远程重提 OKC–DEN 特征 + LAL 全臂重放，共 10 臂）。cap000 在两面板同向退步，
  确认「关闭折扣降覆盖」不是单场噪声；但它仍不构成默认候选，采纳条件是 MuPNIT 与两面板同时不退化。
- **尚未验证**：按比赛隔离的留出盲验（判断"哪类比赛受益于收紧折扣"）；队别可靠性或
  「同号归属再需一份干净外观见证」；污染轨迹切分（投票优势规则安全兑现的前提）。
- 本轮匹配/面板重放与评分**不需要 GPU**；仅 PARSeq FP16/FP32 精度对齐、以及任何重提切片/特征
  （新比赛盲验）需要远程算力。
- 远程面板臂是单进程 CPU 图计算：多臂并发会互相抢核，且 cap000 关闭折扣后未决集合更大、
  单臂可到 2,174 秒。后续面板重放应串行或限制 BLAS 线程数。

## 复现

```
.venv/bin/python scripts/replay_frozen_gallery.py --gallery <冻结库> --match-id <id> --out <新目录> [--jersey-discount-cap X | --require-team-for-jersey-discount]
.venv/bin/python scripts/score_replay_arms.py prepare --root var/mupnit-model-comparison/run-20261128T000607Z --arms <重放根> --out <prepared>
.venv/bin/python scripts/score_replay_arms.py score --prepared <prepared> --freeze-sha256 <hash> --vault <truth-vault> --out <scores>
.venv/bin/python scripts/regression_gate.py --run <运行目录> --candidate-arm <臂> --out <gate.json>
.venv/bin/pytest -q tests/test_jersey_discount_admission.py
# 第 4 项：冻结特征上补投票优势号码 → 重放 → T3 导出 → A/B 评分
.venv/bin/python var/vit-parseq-remediation-plan/run-20261128T151036Z/item4/patch_dominance.py <库副本>
.venv/bin/python scripts/export_t3_replay.py --replay <重放> --reference <冻结T3> --match-id t3-real-basketball --out <T3>
.venv/bin/python -m app.evaluation.prepare_benchmark --run-dir <T3> --test-data ../test --out-dir <geometry>
.venv/bin/python -m app.evaluation.score_benchmark --geometry-dir <geometry> --annotations ../annotations.csv --target-root ../test/target --out-dir <score> --expected-freeze-sha256 <hash>
.venv/bin/python scripts/audit_target_scopes.py --test-data ../test --annotations ../annotations.csv --frozen-run <T3> --geometry-dir <geometry> --expected-freeze-sha256 <hash> --review scripts/target_scope_review_v2.json --out-dir <audit-B>
# 面板回归
.venv/bin/python scripts/lal_min_gold_benchmark.py prepare --panel <lal|okc> --gallery <库> --expected-gallery-hash <sha> --out <prepared>
.venv/bin/python -m scripts.lal_min_gold_benchmark score --prepared <prepared> --out <score>
.venv/bin/pytest -q tests/test_dual_stream_features.py
```