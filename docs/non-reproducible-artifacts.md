# 不可复现产物登记

> 状态：**active**｜更新：2026-12-02｜维护规则：只登记"无法从本仓库某个 commit 重建"的产物；能重建的不登记。

## 1. 为什么需要这份登记

`var/` 下的跑批产物默认被当作证据引用。但只要产物来自"远程树上一次性补丁 / 手工改动 / 未回传的 commit"，它就无法用本仓库任何 commit 重建。把这类数字混进基准表，会让后来的判断建立在不可复核的树上。本页是唯一登记处：**引用前先查本页；在表内就带 `provisional` 标签。**

## 2. 当前登记（全部为 provisional）

| ID | 产物路径 | 日期 | 为什么不可复现 | 现存物证 | 替代证据 |
|---|---|---|---|---|---|
| `phase1-arm1-quick` | `var/remote-queue-20261202/phase1/arm1-manifest.json`、`arm1-ev/`、`arm1-task4/` | 2026-12-02 | 远程源树 = `91ffa0f` + 未回传补丁，远程 commit `1d53522` 不在本仓库历史；本地 main 的 `SwitchPolicy()` 与 `load_clip()` 当时都不接受 `consistency_gate` / `prefer_consistency_split`。manifest 的 `switches` 是手写的，不是入口解析结果。 | `phase1-preregistered-patch1.diff`（同目录，补丁全文）；`phase1/diagnosis.md` 记录了 policy sha 重算；manifest 的 `source.commit` 与 `base_commit` | 同轮 `phase1-arm0`（源 commit `59e3b7e`，本地可达）；四元组 234 / 87 / 21 / 81、覆盖率 66.40% 可用 |
| `phase1-arm1-scope` | 同上 manifest 的 `note` 字段 | 2026-12-02 | 该臂自述 "targeted drift scores only, not full arm1"：只覆盖定向 drift 评分，不是完整 arm1 定义 | manifest `note`、`drift_scores.sha256` | 无；不得当作完整 arm1 的结果 |

`phase1-arm1-quick` 可引用的数字只有下面这些，且必须写成"provisional"：

- 四元组 **235 段 / 83 归人段 / 20 profiles / 78 prototypes**，transition 12；
- 观测覆盖 **45,796 / 74,390 = 61.56%**（arm0 同口径 66.40%）；
- policy `config_sha256 = 9bbc574a…92673`（= `SwitchPolicy(prefer_consistency_split=True)` 在补丁树上重算）。

`phase1/diagnosis.md` 对 `3_6_0`、`68_8_0`、`11_8_0`、`6_9_3`、`30_16_696` 的逐段归因同样是 **provisional diagnosis**：它依赖补丁树的审计字段，本地树当时并不产生这些字段。可以当作"下一步要验证的假设"，不可以当作已完成结论。

**不属于本登记表的**：`phase1-arm0`（本地 commit `59e3b7e` 可重建）、`phase1-d` 的 preflight 产物（bundle HEAD `aa45cbb` 在本地历史中）、`var/l2-20261201`、`var/l2-20261202` 等由本地 commit 产出的运行。

## 3. 引用纪律

1. 任何报告、handoff、`current-state.md` 引用本表产物时，数字旁必须写 `provisional`（中英文均可，但必须出现该词）。
2. 不得把本表产物用于：基线表、验收门、正负样本配对（McNemar / 配对审计）、训练或校准输入。
3. 不得把本表产物的 manifest sha 当作"树身份已证明"；手写 manifest 与入口脱钩正是本页存在的原因。
4. 需要引用同轮对照时，优先用 arm0 或重跑结果；只在说明"当时外部实测过什么"时引用本表。

## 4. 解除条件

一个条目只有同时满足以下条件才能移出本表：

1. 用本仓库某个 commit（记录完整 sha）重跑同一臂；
2. 产物目录里带 `preflight.json`（入口可达性、树身份、资产 sha 全通过）；
3. manifest 的 `switches` 由入口解析结果生成，且通过 `validate_manifest_switches`；
4. 新旧产物在段集合与四元组上的差异写清楚（"复现一致"或"差异及原因"）。

解除时保留本表历史行，标注 `resolved by <commit>`，不要删除。

## 5. 相关机制

- `app/features/switch_registry.py`：受门控行为登记表；`validate_manifest_switches` 拒绝"声称打开但入口设不了"的开关，也拒绝未知键。
- `tests/test_switch_contract.py`：每个开关必须有引擎消费点、入口可达、默认值来自引擎本身；新增布尔开关没登记会让测试变红。
- `scripts/preflight_run.py` / `scripts/run_with_preflight.py`：树身份、树清洁、开关可达、资产与 run root 的硬门；本页解除条件第 2 条的 `preflight.json` 由它生成，检查未通过时不写回执，包装脚本无回执拒绝开跑。

## 6. 变更记录

- **2026-12-02** 建档；登记 `phase1-arm1-quick` 与 `phase1-arm1-scope`。同日 `switch_registry` / 契约测试落地，防止手写 manifest 再声称不可达开关。
- **2026-12-02** 跑批 preflight 落地：解除条件第 2 条（`preflight.json`）自此有自动证据——树身份、清洁度、开关可达、资产与 run root 五项全过才写回执，失败树不再留下可被误用的回执。
