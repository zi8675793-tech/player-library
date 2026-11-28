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

## 回归门禁裁决

- **cap000**：`no_regression=True`（正确覆盖↑、混入↓、最差场混入↓、碎档↓），`absolute_trial_line=False`。
  唯一未达项是 test10 27 号 42/70<57、曝光 38.27s<50s——**基线同样未达**，属 OCR 缺口，非匹配改动可修。
- **team-gate**：`no_regression=False`（正确覆盖 67.73→67.55 退步）。按计划停止条件撤回。
- **cap025**：正确覆盖退步（67.40<67.73），撤回。
- **cap020**：最差场混入反升（3,320→3,536），拒绝。

## 本轮结论与默认配置决定

1. 计划规定的两个单变量候选（队别门控、上限 0.25）在冻结证据上**均不能干净修复最差场**，且轻微退步正确覆盖；按停止条件保留失败回执并撤回。
2. **关闭同号折扣**是唯一在 MuPNIT 上无退步的改善（混入减半、最差场错并拆开、正确覆盖不降反升、碎档减少），但它超出本轮单变量范围，且会降低归档覆盖（70.81→69.78，更多待定），并**尚未通过 LAL–MIN / OKC–DEN 面板回归**。
3. test10 的 27 号恢复必须走第 4 项（PARSeq 投票/命名），匹配改动无效。
4. **本轮不切换任何默认配置。** 两个旋钮以默认关闭落地（基线逐段不变），作为可复现实验工具。是否采纳「关闭/收紧折扣」须先补：LAL–MIN 与 OKC–DEN 面板回归、队别可靠性或干净外观见证实验、按比赛隔离的留出盲验。

## 缺口与远程算力

- **OKC–DEN 冻结库为空文件（0 字节）**，本地无特征可重放；其 71/90 面板回归需远程重提特征后才能对匹配改动复测。
- **LAL–MIN**（6,162 段，1.1GB 库）冷启动重放较慢，baseline/team-gate 正在本地 CPU 后台运行；cap 臂待补。
- 本轮匹配重放与评分**不需要 GPU**。仅第 4 项 PARSeq FP16/FP32 精度对齐、以及任何重提切片/特征（含 OKC 回归、新比赛盲验）需要远程算力。

## 复现

```
.venv/bin/python scripts/replay_frozen_gallery.py --gallery <冻结库> --match-id <id> --out <新目录> [--jersey-discount-cap X | --require-team-for-jersey-discount]
.venv/bin/python scripts/score_replay_arms.py prepare --root var/mupnit-model-comparison/run-20261128T000607Z --arms <重放根> --out <prepared>
.venv/bin/python scripts/score_replay_arms.py score --prepared <prepared> --freeze-sha256 <hash> --vault <truth-vault> --out <scores>
.venv/bin/python scripts/regression_gate.py --run <运行目录> --candidate-arm <臂> --out <gate.json>
.venv/bin/pytest -q tests/test_jersey_discount_admission.py
```