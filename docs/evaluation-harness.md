# 独立评测防火墙与黄金基准规范 (Evaluation Harness)

本文档定义系统如何进行**可审计、防作弊、客观公正的独立基准评分**。

---

## 1. 评测防火墙核心原则 (Firewall Principles)

1. **绝对防作弊隔离 (Zero Ground-Truth Leakage)**：
   - 算法推理全流程（特征提取、图库维护、增量匹配、存储提交）**物理隔离**于任何人工标签。
   - `test/annotations.csv`、`test/target/` 仅在评测阶段被独立读取，用于考卷核对。
2. **两阶段门禁（先冻结，后出卷）**：
   - 第一阶段（`prepare`）：固化推理产物、轨迹几何账本与代码指纹，生成 `artifact-hashes.json`；
   - 第二阶段（`score`）：校验指纹未篡改后，打开考卷，打出分数。若指纹不匹配，程序直接崩溃拒绝评分。
3. **固定 70 分母（严禁挑选有利样本）**：
   - 27 号球员在 10 个测试片段中固定有 **70 个评测样本点**。
   - 任何由于漏检、未处理、歧义、拆档或错误分配导致的损失，**一律留在 70 分母中作为惩罚**，绝对不允许缩小分母。

---

## 2. 评测指标定义与合格线

| 指标项 | 计算方式 | 合格底线 (Pass Line) | 优秀目标 (Target) |
| :--- | :--- | :---: | :---: |
| **27 号正确样本覆盖** | $\frac{\text{归入 27 号全局档案的正确样本数}}{70}$ | **$\ge 57 / 70$ (81.4%)** | $\ge 62 / 70$ (88.6%) |
| **已知异人混入数** | 绿衣 10 号、15 号等被错误归入 27 号档案的样本数 | **0 项**（零容忍） | 0 项 |
| **空间分离物理冲突** | 同一视频源同一真实帧内，两个物理空间分离的人体被同时标为 27 号 | **0 项**（物理不可能） | 0 项 |
| **碎片化拆档数量** | 70 个 27 号样本被撕裂归入的不同多余档案数 | $\le 2$ 个碎档 | 0 碎档 |
| **真实有效观测时长** | 27 号档案在真实视频帧中的有效曝光秒数之和 | $\ge 50.0$ 秒 | $\ge 55.0$ 秒 |

---

## 3. 一键统一端到端评测闭环 (推荐)

开发者只需执行一行命令，即可从原始轨迹出发，完整跑通：摄入 → 抽取 → 纯自动冷启动匹配 → SQLite 提交 → 产物固化 → 独立子进程防火墙打分 的全链路闭环：

```bash
# 全流程无作弊一键评测（默认运行全量 10 个片段并生成带时间戳账本与控制台报表）
uv run python run_e2e_benchmark.py

# 或对既有已冻结推理产物进行快速独立打分
uv run python run_e2e_benchmark.py --run-dir var/runs/run-20261115T033000-bug7
```

---

## 4. 独立评分分步命令与流水

评测工具统一位于 `app/evaluation/`，各步骤亦可分步单独调用：

```bash
# 步骤 1: 冻结产物核验与几何对齐 (不读标注)
uv run python -m app.evaluation.prepare_benchmark \
  --run-dir var/runs/latest \
  --test-data ../test \
  --out-dir var/benchmarks/latest/geometry

# 步骤 2: 打开标准答案独立评分
uv run python -m app.evaluation.score_benchmark \
  --geometry-dir var/benchmarks/latest/geometry \
  --annotations ../test/annotations.csv \
  --out-dir var/benchmarks/latest/scoring
```

运行后自动输出：
- `scoring_summary.json`：汇总指标卡；
- `confusion_matrix.csv`：多球员混档矩阵；
- `audit_failure_cases.jsonl`：逐个样本失败归因（漏检、误判、排他阻断）。

## 5. 目标球员整场跟踪验收

当前验收核对选定球员在完整片段范围内的跟踪质量。先固定目标球员和纳入的片段。湖人对森林狼 162 片段可先选森林狼 27 号。固定 70 样本、12 镜头面板和全场轨迹盲抽继续用于检验图库质量。

- **覆盖率**用正确跟到目标的秒数除以目标球员可见的总秒数。目标可见但上游漏检、没有档案或归错的时间保留在分母。
- **混人**报告输出到目标名下的异人秒数，以及它占已复核输出时长的比例。正确轨迹和异人轨迹同时输出的一帧仍计混人，无法复核的输出时长单列。
- **漏跟**报告目标可见但未正确跟到的秒数，保留所有应计帧。使用原始 162 个片段时，按各片段帧率换算片段可见时长。需要按整场视频时间去除重放或重叠时，先将两份账本映射到同一套无重叠的视频帧坐标。

报告保留原始秒数和比率。目标可见区间真值缺失时，报 `待测`。分母为零时评分输出 `null`。发布合格线随验收方案在评分前锁定。

### 5.1 冻结输入与运行方法

评分入口 `app.evaluation.player_timeline` 默认运行单人跟踪验收。它接收评测用 JSON 和各自独立保存的 SHA-256。

- 两份文件均含 `match_id`、`target` 和 `clips`。`clips` 按片段 ID 列出 `fps`、`frame_count`，两份范围须一致。`target` 是评分前已选定的目标。
- 机器文件含 `observations`。每项存 `clip_id`、`frame_idx`、`track_id`，记录实际输出给目标球员的观测帧。片段 ID 和轨迹 ID 用字符串，帧号用整数。
- 真值文件含 `visibility`、可选 `unreviewable`。`visibility` 每项写 `clip_id`、`start_frame`、`end_frame` 和实际对应的 `track_ids`，区间含首帧、排除尾帧。球员可见但上游未给可用轨迹时，`track_ids` 为空。`unreviewable` 使用相同的半开区间表示身份无法确认的帧。评测范围内的其余帧视为已复核的不可见帧。

```bash
uv run python -m app.evaluation.player_timeline \
  --predictions path/to/frozen-output.json --prediction-sha256 "$prediction_sha" \
  --truth path/to/frozen-review.json --truth-sha256 "$truth_sha" \
  --out var/player-timeline-acceptance/run-<timestamp>/report.json
```

评分器先核对机器文件指纹，再读真值，最后写入新的报告。v3 的整场单人可见区间真值待补齐。

Phase A 冻结图库可以用 `app.evaluation.prepare_player_tracking` 生成机器文件。提前确定要查看的机器档案 ID 和目标。导出逐帧观察时校验图库与上游文件指纹，并按原片帧号和人物框恢复短轨回接前的原始轨迹编号。

```bash
uv run python -m app.evaluation.prepare_player_tracking \
  --gallery "$frozen_gallery" --gallery-sha256 "$gallery_sha" \
  --track-root ../data_lal_min/track --profile-id "$selected_profile" --target MIN:27 \
  --out "$run_dir/predictions.json"
```

第 45 节已导出 v3 的 162 片段机器文件。缺少完整可见区间时，固定诊断窗外的帧应标为 `unreviewable`。此时报告的覆盖率只对应已复核范围。

### 5.2 建议并入最终发布检查

- **连续性和可追溯性。** 记录目标被拆成几个档案、最长连续漏跟和混人的区间，并能从片段、帧号和轨迹编号回查原画面。
- **独立难例。** 在未用于调参的另一场比赛复验。单列同队无可读号码、遮挡后换人、短轨和裁判或场边人员等容易混人的情况，报告目标的漏跟秒数和混人秒数。
- **实际交付流程。** 分批乱序到达、重复导入、断点续跑后，检查同一目标的最终跟踪输出能否复现。证据不足的片段保留待定和可回查的来源。

### 5.3 结构化事件接入后的验收

有可用的结构化事件和比赛时钟对应后，可用 `--with-events` 加测主体轨迹和最终时间线。目标、事件类型范围与时间容差提前固定。主体绑定覆盖率以目标球员的真实事件总数为分母，缺事件或缺主体均留在分母。最终时间线要求主体、事件类型和比赛时间吻合，一次真实事件最多记对一次。报告覆盖率、正确率、漏记、异人事件、错时间、重复和倒序。

机器文件增加 `time_tolerance_ms` 和 `events`。机器事件字段为 `event_key`、`event_type`、`game_time_ms`、`subject` 和 `on_timeline`，按实际输出顺序保留。真值文件增加 `events`，使用同样的事件键、类型、时钟和主体引用，以 `belongs_to_target` 记录是否属于目标。`subject` 使用观察引用，允许 `null`。`game_time_ms` 按跨节递增的比赛已进行时间换算。同一事件的不同镜头和回放共用稳定 `event_key`。机器事件缺少对应时用 `null`，事件对应先于身份评分冻结。
