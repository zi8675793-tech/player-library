# 项目当前状态

> 状态：**active**｜更新：2026-12-03｜维护规则：只写"现在是什么"；历史进 [history/](history/current-state-archive-2026-11.md)，不改写。
> 文档总入口：[docs/README.md](README.md)。默认值以 [current-defaults.md](current-defaults.md) 为唯一来源。

---

## 0. 一句话

自动归人**未达 70% 试用线**（当前配置 test10 约 54%、LAL 34%、MuPNIT 37%），且已建档档案仍有约三分之一可检出混人。当前主线是**决策层重构**，方案已定稿，P0 已开工、P1 进行中：P0 的四组合 TAR 表与 397 条人工盲标复核已完成（LAL-96 旧 0.75 系标签装载 bug，修正为 0.93）；扩到第二对手 OKC-DEN 后 222 条干净轨迹 / 46 身份，base512 均值聚合 ΔAUC +1.78pp、95% CI [+0.07, +3.85]，首次跨 0。证据台账已落代码，`decision_mode` 等开关仍待接线。

## 1. 当前基准（机器覆盖，非纯度）

| 数据集 | 段数 | 归人段 | 归人率 | 非空档案 | 说明 |
|---|---:|---:|---:|---:|---|
| test10 | 321 | 173 | 53.9% | 25 | 旧基线 311/196/63.0%/22，回退 9.1pp |
| LAL-MIN 162 | 6231 | 2103 | 33.8% | 24 | 旧 6020/1827/30.4%/34，回升 3.4pp |
| MuPNIT 五场 | 3153 | 1181 | 37.5% | 75 | 旧 2873/1140/39.7%/66，归人 +3.6%、碎档 +13.6% |
| OKC-DEN 224 | — | — | — | — | **未完成**：缺 144 个视频 |

质量侧：五场同输入回归归人段 1599→1140（**-28.7%**）、档案 87→66（-24.1%）；66 个有内容档案盲抽**检出混人 23/66 = 34.8%**；同帧物理冲突 0、integrity ok、外键 0。

### 1.1 LAL-162 同段视图 A/B（7147 段，单变量）

固定同一批段、同一套 OCR/切分/matcher、同一 mean 聚合，只替换外观向量：

| 指标 | 768 语义视图 | 512 度量视图 |
|---|---:|---:|
| 段级归人 | 2356/7147 = 33.0% | 1848/7147 = 25.9% |
| **轨迹秒数归人** | **71.5%** | **67.4%** |
| 仅 player 角色（秒） | 75.6% | 71.4% |
| 标注纯度 | 85.7% | **95.8%** |
| 同档异人错误对 | 80（27.4%） | **18（7.1%）** |
| 同人异档拆分对 | 987 | **180** |
| 多出档案 | 20 | **8** |

结论：512 明显更抗混人，代价是召回约 -7pp；整轨一致归人 57 vs 56，几乎打平。**512 保留为度量视图，不替换 768**；768 继续供 P2 角色/队别语义，双视图是方案要求。

注意口径：段级 26% 主要由 **4097 条 1 秒以下碎段** 拉低（仅归 552/249 条），已归段平均 6.08/7.31 秒，未归段 1.19/1.23 秒；按轨迹秒数是 67%–71%，不是“只有五分之一时间”。单 clip 归人时长占比中位数 72.9%/68.6%，P10 58.9%/53.2%。旧四数据集基线 94.3% 纯度是另一套切分 + `margin=0.0005`，与同段表不可直接比。

## 2. 当前默认配置

外观 `vit`（DINOv3 ViT-B/16，768 维）；OCR `ebqwen`；`gta_split=True`；`role_team_admission=True`；**唯一运行档案 `canonical-d`**：`max_prototypes=12`、`high_confidence_margin=0.0005`、`require_dual_witness=True`、`witness_min_gap_s=3.0`、`require_team_for_jersey_discount=True`、`recover_short_overlaps=True`、`state_aware_team_rules=False`，sha256 `29c3b252526865cd7d9a52524aa445582cd907b823c6eda53131b07e8b2de389`；`run_real_batches`、`ingest_lal_min_162`、`eval_lal_min_162_task4`、`rebuild_and_audit_full_162`、`evaluate_permutations` 与 workflow fallback 均已接线，类默认只留给显式构造的单元测试；存储迁移至 017。

完整清单（含代码位置与生成校验）见 [current-defaults.md](current-defaults.md)。文档里与它冲突的数字一律以它为准。

## 3. 当前主线任务

**决策层重构**，已定稿待开工：

| 阶段 | 内容 | 状态 |
|---|---|---|
| P0 | 证据台账 + `decision_mode` 开关 + 四组合 TAR@FAR 表 | **L0 证据层完成**：迁移 017 新增不可变 `segment_evidence`，LAL-162 7147 段同段落库 768+512 双视图、号码票与轨迹统计，read-back 0 mismatch；TAR 表与 231 条人工复核已完成；`decision_mode` 开关已落代码、待接线 |
| P1 | 表示层：均值聚合 + 512 度量视图 | 进行中：均值聚合已接线；512 投影可视 `--appearance-backend vit512` 产出；同段 A/B 结论为 **512 抗混人强、召回低约 7pp，保留为度量视图而不替换 768** |
| P2 | 语义层：聚类提议 + 角色/队别后验 + unknown 中性 | **L1 收口（近似版）**：L1a 7147 段、0 missing crop、162/162 clip 两队齐全，裁判 208 段/91 clip；L1b v4 队别 unknown **4.87% 时长**，TEAM_A/B 10203.6/8736.5s（balance 1.17），player 6908 / referee 208 / unknown 31 段，centroid agreement 89.8%；`on_court` 用位置+运动弱启发式（6255 on / 6 off / 886 unknown），非球场几何；L1 标签已写回 L0 **revision 164**。裁判身份数 3±1、单帧球员数、场边脚点三项仍无法按现有数据自检；裁判仍有少量白/绿球衣误报，见 `var/l1-final-20261201/` |
| P3 | 切换层：候选/仲裁 + stitch 后置 + 见证重定义 | **L2a–L2e 已落；物理分支过门，strict 仍 opt-in**：test10 strict 基线 483 → L2d **271**（-43.9%）；16/55 扫描 AUC 0.622，外观-only 无安全阈值；同队弱标签 ReID 诊断无增益，暂停训练；L2c 物理分支 8/16、0/55；L2d 号码需重复支持后 strict 10/16；召回审计把 6 个漏检拆成 **5 个零候选 + 1 个边界候选**，并修正 gate 边界判分后为 **0/55**（旧 1/55 是 `38_2_0` 真实边界换人被误计），真实段内误切 0；L2e 号码时间线 rescue 端到端接 `number_timeline_extractor`，test10 跑 `--number-timeline-rescue` 与不跑都是 **277**，救援路径 0 个新增 accepted 切点；`--cross-clip-team-model` 可稳定学出跨 clip 队伍模型（reliability 1.0），但单独打开 271→315；`--stitch-after-l1a` 在 L1a 后用 `SwitchArbiter` merge 重仲裁 standalone 短轨，315→**277**，收回 73 条短轨。strict/team-model/stitch/rescue 四个开关仍 opt-in；队伍模型新增的 16 个 appearance 切点已做独立门：确认球员换人 0（裁判 10、角色漂移 4、遮挡 2）；L2f 把“只有队伍变化、无号码/物理”的 appearance 切点改为 pending，test10 **256**，16 条全部留在 pending，16/54 门仍 **10/16、0/54**。strict 仍未切默认。L2f 全量 LAL-162 已完成：**7147→4099 段（-42.6%）**，162/162 clip，accepted 508（号码 170、外观 151、teleport 112、gap 75），pending 1703、team-only pending 272；DB integrity ok / FK 0。全量 diff 只证明段集合变化，不证明归人提升；**正式 16/51 门已跑：10/16 正控、0/55 误切（0/51 子集必然 0）**；test10 受控冷启动 A/B（**不是生产 321/173 口径**）：基线 384 段/98 归人/57.7% 观测覆盖 → L2f 256 段/87 归人/59.9%，段数 -33.3%、段级归人率 +8.5pp、profiles 22→20，但 clip50 -7.3pp、clip11 -2.5pp，改善不均匀且无纯度证据。**strict 仍 opt-in，不切默认**。L2g 最终：号码来源约束移到切分层（不破坏冻结契约），号码冲突需双侧 source≥0.5 + support≥2；player↔referee 单独记 `role_separation`。test10 冷启动 **234 段 / 87 归人 / 49,403 观测（65.7%）/ 21 profiles / 81 prototypes**，比 L2f 段数再 -8.6%、观测覆盖 +5.8pp；clip20 86.6%、clip30 76.3%、clip68 66.3%，clip50 回到 61.4%，clip11 仍 57.9%，clip43 回退到 66.1%。正式门仍 **10/16、0/55**，硬冲突 0；全量 **1473 passed, 17 skipped**。**12-02 盲抽 40 段：L2g 任意污染 17/40=42.5%、硬混人 7/40=17.5%；基线 15/40=37.5%、5/40=12.5%，未达“少混人/不高于基线”，L2g 只算工程交付，不算效果验收** |
| P4 | 评分层：log-odds 统一评分 | **影子校准完成，未接生产**：真实 witness 与 `new` 建档证据门槛已接；test10 234 段 legacy matched 保留 61/87，26 条降 pending、0 条错判 new；legacy insufficient 4 条提升 matched、143 条 pending、0 条 new；4 条提升段抽检倾向真实召回；`decision_mode` 默认仍 legacy |
| P5 | 全局层：整场 MILP + 号码唯一 + 名单先验 | 未开工 |
| P6 | 四数据集消融 + 盲抽 + 默认切换 | 未开工 |

目标：LAL ≥45%、MuPNIT ≥45%、test10 ≥65%，难负对混人 ≤ 基线，物理/号码冲突恒为 0。

方案与验收门见 [决策层总体方案](decision-layer-unification-20261130.md)；决策理由见 [ADR](decision-layer-adr-20261130.md)。

## 4. 结论口径与作废声明

同一目录下会同时出现多组"命中率"，**必须先看口径再看数**：

| 结论 | 口径 | 日期 | 状态 |
|---|---|---|---|
| 62/70 | 冻结预测 · 单场交付集 | 2026-11-17 | 已归档，不代表当前 |
| 67/70（95.7%） | 全片回放 · 70 分母 · 旧分割 | 2026-11-16 | 已被 v3 FAIL 取代 |
| 24/70 | 10 片段回归 · 当前配置 | 2026-11-27 | 历史节点 |
| 12/70 | 端到端冷启动无作弊基准 | 2026-11-14 | 历史节点 |
| 173/321（54%） | test10 全量 · 当前代码 | 2026-11-30 | **当前** |

另有两条硬约束：`test10` 已进入 ReID 训练集，**70 分母正式评分不得使用该权重**（需另训 no-leak 版）；五场聚合含 val/test 两场，逐场数字必须分开报。

## 5. 不可违反的纪律

1. 推理阶段不读 `annotations.csv` / `test/target/`；预测冻结后才由独立评分打开。
2. `test/` 与 `repository-review/` 只读。
3. 冻结契约字段不随算法改动；新增存储走迁移，不改 001–015。
4. 覆盖与混人**成对报**，单指标提升不算过。
5. 任何"达标"结论必须写明口径、日期、数据集。

## 6. 文档地图

完整索引与状态见 [docs/README.md](README.md)。速查：

- **规范**：[data-contracts](data-contracts.md)、[storage](storage.md)、[evaluation-harness](evaluation-harness.md)
- **架构**：[architecture](architecture.md)、[pipeline](pipeline.md)
- **现状**：本页、[current-defaults](current-defaults.md)
- **方案**：[决策层总体方案](decision-layer-unification-20261130.md)、[ADR](decision-layer-adr-20261130.md)
- **最近验证**：[四数据集复跑](four-dataset-rebuild-20261130.md)、[五场重建](five-game-rebuild-validation-20261129.md)、[视觉复核](five-game-post-split-visual-audit-20261129.md)、[GTA 校准](gta-split-calibration-20261129.md)
- **历史**：[history/](history/)

## 7. 最近变更

- **12-03 队色塌缩软降级开关接入 canonical profile 与两入口**：`RunProfile` 新增 `state_aware_team_rules=False`（profile 升版 `2026-12-03`，sha256 `29c3b252…2de389`），`matcher_kwargs()` 透传；`run_real_batches.py` 与 `scripts/ingest_lal_min_162.py` 新增 `--state-aware-team-rules`（默认关），前者覆盖 profile 后传入 `IncrementalMatcher`，后者只产机器证据故把开关写入 `run-config.json`。`app/workflows/incremental.py` 的 `_dual_stream_reassess` 继续携带开关与 `team_model`，三处快照队别合并改走 `register_teams` 以保留 raw 证据（默认关时与旧行为逐字节相同）。`switch_registry` 将 `state_aware_team_rules` 改为 exposed，manifest 由真实解析参数生成；五臂同步新 sha，arm1-fixed/arm2-explore/gswhou-arm1-fixed 开、arm0/arm-l2g-baseline 显式关。默认关等价：对 `var/l2-20261202/remote-task4/{baseline,l2g2}` 两冻结库用当前树复放，predictions/decisions/assignments 与改动前 `pre`、`post` 两套复放逐字节相同（baseline 384 段/100 归人/21 档，l2g2 234/88/21）。开关开复放 `0021600457` 冻结库：794 段归人 185→**121**、档案 13→**11**；跨队同号 23 合并档拆开（Green `2_4_0` 留 GT52 档 11 段，LeBron `5_4_0` 转 pending），GT119 的 18 个 TEAM_A pending 释放 **0**，硬冲突 **0**（物理/号码/角色/队别/过渡段），与 12-02 单变量实验逐项一致。全量 **1940 passed, 17 skipped**；未跑 GPU、未 commit；产物与复现命令：`var/team-soft-degrade-20261203/handoff.txt`、`analysis-0021600457.json`、`equiv.json`。
- **12-03 段内一致性门恢复为只检验、只审计**：`--consistency-gate` 只计算逐帧 drift/队别/号码证据、冲突帧数、最长连续冲突与报告触发项；不再生成候选、切段、登记 pending 或改变 matcher 资格。删除 `prefer_consistency_split`、其仲裁分支、号码单调性/预筛/cap/链式切分路径和两入口 flag；全部实验臂同步删除该 flag。`split_track_observations` 先取得 gate-off 的源子段（沿用原 trim），逐段分析后原样返回；审计经 `bind_consistency_audits` 写入不可变 `workflow_operations`。缺 context、分析/审计挂载点或审计丢失均报错。冻结 test10-L2g2 234 段、MuPNIT `0021600457` 696 段各做双库 CPU 审计重放，segments/assignments/decisions 等表原始值逐字节相同，只分别增加 234/696 条审计；这是行为等价证明，不是模型重推或纯度验收。全量 **1881 passed, 17 skipped**；未跑 GPU，首次交付后按用户要求提交。产物与复现命令：`var/consistency-report-only/run-20261203T050826Z/handoff.txt`。本条取代下方 12-02 日志中一致性切分的现行语义，历史记录保留。

- **12-02** **GSW–HOU 独立试跑运行中，效果待回传**：冻结 10 段（文件事件侧两队各 5，141 秒），独立数据目录；新增 `gswhou-arm1-fixed`（算法开关与 `arm1-fixed` 一致，只换片段清单），远程原生 MOTIP 10/10 完成、六项 preflight PASS；已启动单进程顺序摄入，随后统一 Phase A 建图库。查看器支持数据库路径与比赛 ID、只读打开、修复三态统计。用户要求一小时后自动拉回，新增独立远程顺序执行脚本与本机回传脚本，首次自动回传及 SQLite 在线备份已验证；完整结果须由 `returned/return-verification.json` 确认，不把运行准备当效果验收。见 [试跑记录](gswhou-pilot-20261202.md)。

- **12-02** **车道 C 跑批前 preflight 落地**：新增 `scripts/preflight_run.py`，六道硬门——树身份（expected-source-fingerprints 逐文件 sha256，必须覆盖 `app/**`、`run_real_batches.py`、`scripts/ingest_lal_min_162.py`）、树清洁（scope 内无清单外文件、`git status --porcelain` 为空、HEAD 等于声明 commit）、开关可达（`validate_manifest_switches(switches, entry=...)`，未知键与"入口设不了"都失败）、批次钉死（`check_batch_pin` 构造真实编码器断言 appearance/ViT/EBQwen 均为 batch 1，防止子类默认值遮蔽环境变量）、资产（videos/tracks/video_meta/model_weights/drift_scores 五类存在且带 sha256）、run_root（可写、剩余 ≥10 GiB、df 前后快照）；任一失败退出 1 且不写 `preflight.json`。新增 `scripts/run_with_preflight.py`：无回执、回执非 PASS、六项有 FAIL、`self_sha256` 不符或 run root 不符时退出 3 拒绝开跑，通过后原样执行命令。`--arm` 从 `configs/arms/<name>.yaml` 推导 switches（接车道 E），`--emit-fingerprints` 冻结当前树。实测：干净快照 + arm0 五项全 PASS 并写出回执、wrapper 放行；当前共享树因未提交改动 `tree_clean` FAIL（4 PASS + 1 FAIL、退出 1、无回执），wrapper 无回执退出 3。新增 `tests/test_preflight_run.py` 38 条；无默认值变化。
- **12-02** **实验臂配置 + 入口生成 manifest（车道 E）**：新增 `configs/arms/{arm0,arm1-fixed,arm2-explore}.yaml`，每臂对两个入口都写死完整 flag 组合（含所有关闭项）、`env`、`clips`、`canonical-d` profile sha 与 `expected_blocks`；未知顶层键/未知入口/未知参数/未登记布尔开关/未登记的 env 变量/profile sha 不符一律拒绝，`switches:` 块在臂文件里被明确拒绝。两个入口的 parser 抽成 `build_parser()`，新增 `--arm NAME`：YAML 展开成真实 argparse 参数后用同一个 parser 解析，门控开关不能再和 `--arm` 同时出现，运行路径（`--data`/`--out`/`--device`）仍由命令行给；不带 `--arm` 的老命令行逐字节不变（`tests/test_consistency_entry_wiring.py` 继续绿）。manifest 的 `switches` 只由 `manifest_switches(script, vars(namespace), os.environ)` 生成并经 `validate_manifest_switches(..., entry=...)` 校验，非空即 raise；`--arm` 运行会把 `arm-manifest.json` 写入运行目录，独立构建用 `scripts/build_arm_manifest.py`。arm0 = 当前 canonical 行为（321/173/25 仅作对照），arm1-fixed = strict + cross_clip_team_model + stitch_after_l1a + consistency_gate + prefer_consistency_split（四元组待本仓库 commit 重测，不沿用 provisional 数字），arm2-explore = arm1-fixed 去掉 consistency_gate 的单变量消融。新增 `scripts/bundle_remote.py`：dirty tracked tree 拒绝打包，bundle 由 `git archive HEAD` 生成并带 sha256 收据，远程只解包执行。无默认值变化；新增测试 `tests/test_arm_config.py`、`tests/test_bundle_remote.py`。
- **12-02** **开关契约与不可复现产物登记落地**：新增 `app/features/switch_registry.py` 与 `tests/test_switch_contract.py`，登记 15 个受门控开关（`strict_switch_policy`、`consistency_gate`、`prefer_consistency_split`、`segment_trim`、`state_aware_team_rules` 等）。每个开关强制三件事：引擎消费点真实读取、入口 flag 可从源码反射到且默认值一致、默认值直接读引擎对象；新增布尔入口参数未登记即红。`validate_manifest_switches` 拒绝未知键和"声称打开但入口设不了"的开关。新增 [non-reproducible-artifacts](non-reproducible-artifacts.md)，把 `phase1-arm1-quick`（远程 `1d53522` 未回传）登记为 **provisional**，同轮 arm0 不受影响。无默认值变化。
- **12-02** **P4 影子完成真实 witness 与建档门槛**：`decide()` 新增 `AdmissionEvidence`，`new` 需高置信号码或“外观质量≥0.55 + crop≥3 + 时长≥0.5s”；影子脚本改从 `(video, track)` 的真实子段调用 `independent_witness_count(min_gap_s=3.0)`，不再固定 `witnesses=2`。test10 234 段 witness 全为 1，legacy matched 保留 61/87，26 条降 pending、0 条 new；legacy insufficient 147 条中 4 条提升 matched、143 条 pending、0 条 new。4 条提升段 `11_9_17`、`3_1_345`、`3_9_99`、`50_1_0` 抽帧复核 4/4 与档案同队同色，倾向真实召回；`50_1_0` 尾帧有裁判拖尾，未升级为逐帧验收。`decision_mode` 继续默认 legacy。全量 **1476 passed, 17 skipped**。详见 `var/p4-shadow-20261202/report.md`、`test10-shadow-realwitness.json`。
- **12-02** **L2g 盲抽混人审计：42.5% 任意污染，未通过“少混人”**：每臂 40 段固定 seed 分层抽样，L2g 任意污染 **17/40=42.5%**（identity_switch 5、track_lost 2、double_bbox 10），基线 **15/40=37.5%**（identity_switch 5、track_lost 0、double_bbox 10）；硬混人 L2g 7/40=17.5% vs 基线 5/40=12.5%。点估计方向变差，95% CI 重叠，但按“不得高于基线”的保守口径 FAIL。典型：`11_4_0` 黄27→绿队、`43_2_0` 黄7→绿队、`50_0_0` 档案24但框到23、`3_6_0` 绿10→湖人替补席、`11_6_0` 尾帧替补席、`30_2_0` 绿5+黄77双人框。结论：L2g 工程交付保留，效果验收不通过；不调 L2 阈值，下一步只做段头尾修剪、双人框单人化、逐帧一致性门。详见 `var/l2-20261202/l2g-blind-audit.md`、`var/l2-blind-audit-20261202/verdicts.json`。
- **12-02** **L2g 交付快照：号码来源约束进切分层，test10 观测覆盖 65.7%**：`JerseyNumberPrediction` 保持冻结契约，来源判断改到 `app/features/split.py` 的 `_number_center_source()`：号码非空时对 crop 中央 10%–90% 躯干再读一次，同号才给 `source=1.0`；`ChangePoint` 带 `left_number_source/right_number_source`，`SwitchArbiter` 要求号码冲突双侧 source≥0.5、support≥2 且非截断后缀才接受。player↔referee 双侧角色变化单独接受为 `role_separation`。`EBQWEN_BATCH_LIMIT` 支持 env 覆盖。test10 受控冷启动（非生产 321/173）：基线 384/98/57.7% → L2f 256/87/59.9% → **L2g 234/87/65.7%**，profiles 21、prototypes 81；accepted 23（number 5、role_separation 8、gap 5、teleport 5），pending 108。逐 clip：3 54.3、6 59.3、11 57.9、20 86.6、30 76.3、37 79.2、43 66.1、50 61.4、63 58.9、68 66.3。`machine-checks.json` 物理/号码/角色/队别冲突全 0、`all_passed=true`；正式门仍 **10/16、0/55**。全量 **1473 passed, 17 skipped**，docs defaults 已重生成。结论：**L2g 可作 strict 候选交付，strict 仍 opt-in；混人率未盲抽，不能宣称“少混人”已验收**。详见 `var/l2-20261202/l2g2-delivery.md`、`handoff.json`、`l2g2-per-clip.csv`。
- **12-01** **L2f 正式 16/51 门 + test10 端到端归人 A/B**：用 `var/gta-calibration/run-20261129T073000Z/manifest.json`（16 正控 / 55 负样本）跑冻结门，结果 **10/16、0/55**；55 条负样本全跑且 0 误切，正式 51 子集必然 **0/51**，不再需要恢复被排除的 4 条。6 个漏检为 `17_9_0`、`41_8_0`、`66_3_0`、`102_3_0`（零候选）和 `52_1_168`、`123_1_11`（贴边 pending），与召回审计一致。test10 两侧同 task4 phase A 冷启动 A/B（受控口径，**不是生产 test10 321/173**）：基线 **384 段 / 98 归人 / 42,914 已归人观测（57.7%）/ 22 profiles / 88 prototypes**，L2f **256 段 / 87 归人 / 44,588（59.9%）/ 20 profiles / 80 prototypes**；段数 **-33.3%**，段级归人率 **25.5%→34.0%**，观测覆盖 **+2.2pp**。逐 clip 改善不均匀：clip37 +16.7pp，但 **clip50 -7.3pp**、clip11 -2.5pp，clip68 归人段 15→10；没有纯度标签，不能证明合并后没混人。结论：**正式安全门通过，L2f 可作为 strict 候选基线；strict 仍 opt-in，不切默认**，先复核 clip50/clip11。候选 test10 有 47 个 crop 属于被 L2f 删掉的 segment，task4 新增 `--allow-orphan-crops` 只放行这类 orphan，不放松哈希校验。详见 `var/l2-20261201/test10-ab-gate-20261201.md`、`var/l2-20261201/test10-ab/per-clip.csv`。
- **12-01** **L2f：team-only appearance 必须补号码/物理**：16 条队伍模型新增切点全部只靠“队伍变化 + 外观”，没有号码或物理证据；独立门复核确认球员换人 0。`SwitchArbiter` 改为：`role_change` 的 appearance 仍可作为角色分离接受；只有 `team_change`、无号码无物理的 appearance 一律 **pending / insufficient_confirmation**。16/54 门不变 **10/16、0/54**；test10 全开（strict + team-model + stitch + rescue）**277→256**，逐 clip 37、21、14、11、22、15、19、20、35、62；accepted 35（号码 19、teleport 4、role-appearance 8、gap 4），pending 95（16 条 team-only + 1 条 rescue + 78 条原有）。策略 `2026-12-01-l2f`，`policy_sha256=e1eb504b…01179`。全量 **1469 passed, 17 skipped**。详见 `var/l2-20261201/l2f-team-only-gate-20261201.md`。
- **12-01** **队伍模型 16 个新增 `appearance_semantics` 切点独立门**：post-L1a 277 比 strict 271 多出的 16 条切点逐条做 contact sheet；结果 **确认球员换人 0**：裁判 10、球员→裁判/场边漂移 4、遮挡同人 2。`68_T41` 是同一绿/白球员从 Laker 23 身后走出，`68_T59` 的号码冲突来自邻人黄色 23/25 被 OCR 读进同 track。结论：**277 不能判定优于 271**，队伍模型新增切点没有球员换人正证据；`--cross-clip-team-model` / `--stitch-after-l1a` 继续 opt-in，先补“两侧 role=player”硬门和号码来源约束。详见 `var/l2-20261201/team-cut-gate-20261201.md`、`var/l2-20261201/team-cut-review/review.json`。
- **12-01** **`40_8_0` 正式标签审计**：`0021800938 / 40_8_0` 原在冻结 negatives（55 条）。逐帧复核 F128/F136 红框在勇士蓝 9，F140–144 落到白色球衣对手，F152–160 仍是白球衣且 incoming 号码不可读；判定为**真实跨队换人，但不能当干净负样本，也不能直接升为正样本**。正式记录 `var/l2-20261201/recall-audit/label-audit-40.json`：`status=invalid_as_negative`、`action=exclude_from_negative_set`、`relabel_as_positive=false`。审计集变为 **16 正控 / 54 干净段**；冻结 manifest 未改，仍 16/55。号码时间线 `9→8` 只确认 outgoing 9，incoming 8 是 OCR 读数，未获视觉确认，候选 74–163 边界也过宽。
- **12-01** **L2e 号码时间线 rescue 端到端（opt-in）**：`detect_track_change_points(number_timeline_extractor=...)` 在无 gap/外观候选时用独立 PARSeq 跑整轨号码时间线；`run_real_batches.load_clip` 透传，`ingest_lal_min_162.py` 新增 `--number-timeline-rescue`。首次 test10 复跑 277→**284（+7）**，4 条 rescue 切点全部落在裁判/场边轨迹：`43_T5` 3→0、`68_T1` 22→0、`6_T1` 28→20、`37_T18` 23→28；逐帧 contact sheet 确认红框是裁判或场边人员，不是球员。修复两条硬约束：号码 `0` 不再是合法读数；rescue 双侧 `min_support=3`。修复后 284→279，只剩 `37_T18` 22→28（support 3/5）仍强切。最终在 `SwitchArbiter` 加同队守卫：`timeline_rescue` 且无物理证据、无跨队变化时只给 **pending / insufficient_confirmation**，不拆段；再跑 test10 **277**，与不开 rescue 完全一致，0 个新增 accepted 切点。策略版本 `2026-12-01-l2e`，`policy_sha256=4723e644…047b12`。全量 **1467 passed, 17 skipped**。详见 `var/l2-20261201/number-timeline-rescue-20261201.md`。
- **12-01** **号码时间线候选生成器（离线原型，不接默认）**：新增 `app/features/number_timeline.py`，从逐帧号码读数切稳定 run，单帧噪声和 support<2 的短 run 不成切点；17→7 这类“单数字是两位数后缀”的截断读数被守卫拒绝。冻结 16 正控 / 55 干净段离线评测（PARSeq + OSNet），appearance≥0.25 时 **2/16、1/55**：真正新召回是 `17_9_0`（2→4，75–147，app 0.3215），`52_1_168` 的 14→25（247–263）正好命中 manifest `pair=[14,25]`，是真实 TP；段首 156–168 的 25→14 只是生成边界的切换；唯一 FP 是 `40_8_0`（9→8，app 0.3032）；原视频复核确认 track 8 在 F138–144 从勇士蓝 9 切到白色球衣对手，是**真实换人**，负样本标签错误。冻结 gate 仍记 2/16、1/55；按审计标签（40 从干净段剔除）实跑 **2/16、0/54**。`41_8_0`/`66_3_0`/`102_3_0` 仍未被召回，PARSeq 没读出标签号码。结论：**净增量是 +2 明确召回、0 真实干净段误切，不是“14/16、0/55”**；离线用 PARSeq、生产用 EBQwen。已实测生产 EBQwen：默认置信度守卫下 4 个零候选全 0；放开到 0 后 `17_9_0` 可召回，但 `102_3_0` 出错误 11→2，55 干净段出 **10 FP**。EBQwen 的校准置信度大量压成 0.0，不能直接当时间线票数；继续 opt-in。全量 **1467 passed, 17 skipped**。详见 `var/l2-20261201/number-timeline-20261201.md`。
- **12-01** **L2 召回审计：6 个漏检归因**：逐例查 `track_splits`、原始 `tracks.jsonl` 和 crop。5 个漏检是**零候选**——`17_9_0`（酒红 2→4）、`41_8_0`（蓝 23→35）、`66_3_0`（青 10/黄 15）、`102_3_0`（白 17→11）、`52_1_168`（黄 14→青 25，manifest `pair=[14,25]`，标签切换在段内 247）在冻结 input 里根本没有 `track_splits` 条目或段内 `change_points`，L2 仲裁器从未看到候选；`17_9_0` 逐帧确认同一条连续 track 从 2 号跟到 4 号，无 gap、无 teleport；`52_1_168` 的段首 CP 156–168 只是生成边界的 25→14，不是标签目标。另 1 个是**边界候选**——`123_1_11` CP 50–52 正好压在段尾 50，是生成该边界的切换，不是段内漏切。结论：**L2 召回的主要瓶颈在上游候选生成，不在阈值**；同队无号码、无跳变保持 `insufficient_evidence` 不变。gate 脚本改为非对称判分（正控保留贴边 CP，负控只算段内 CP），边界 margin 15 时 **10/16、0/55**；旧 1/55 是 `38_2_0` 边界换人被误计。详见 `var/l2-20261201/recall-audit-20261201.md`。
- **12-01** **stitch 后置到 L1a 之后（opt-in）**：`run_real_batches.py` 新增 `_post_l1a_stitch_standalone()`，`ingest_lal_min_162.py` 新增 `--stitch-after-l1a`。短轨先保留为 standalone segment，等 segment 级 role/team 证据出来后，再用 `SwitchArbiter` 的 merge 分支重仲裁；通过后合入目标 segment 并删除短段。2-clip 冒烟：clip3 无队伍模型不合并 37 段，clip6 合并 1 条 22→21。10-clip 同时开 `--cross-clip-team-model --stitch-after-l1a`：**315→277**，逐 clip 37、21、18、11、26、18、19、23、37、67；post-L1a 共 accepted 73 条短轨（clip68 56 条，standalone 50→28）。决策 129 个：号码 19、外观/角色 24、teleport 4、gap 4、pending 78。最终比 L2d 的 271 多 6 段，对应 16 个新增 `appearance_semantics` 切点，仍需独立门。详见 `var/l2-20261201/post-l1a-stitch-20261201.md`。
- **12-01** **跨 clip 队伍模型接线（opt-in）**：`scripts/ingest_lal_min_162.py` 新增 `--cross-clip-team-model`，逐 clip 累积 `segment_semantics`，用 `update_match_team_model()` 学同一个 `MatchTeamModel` 并传给后续 clip；模型写入 `team-model.json`。10 个 test10 clip 全部 `collapsed=false`、`reliability=1.0`（样本 306→2430）。但打开后段数 **271→315（+44）**：约 28 个新 `appearance_semantics` 切点，clip68 另多 16 个 standalone 短轨（stitch 116→100，standalone 34→50）。原因是队伍模型同时进入 L1a 前的 short-track stitch 验证和 duplicate long-track suppression，不只是队别切分。结论：开关保持 opt-in、不接默认，先做 stitch 后置，再让队伍模型只在 segment 级 L1a 之后参与 merge 仲裁。报告 `var/l2-20261201/cross-clip-team-model-20261201.md`。
- **12-01** **L2d 号码重复支持守卫 + strict 复跑**：`ChangePoint` 新增 `ocr_support`，本地窗口取两侧窗口票数较小值，全轨 OCR 取两侧支持数较小值，gap 单帧冲突记为 1；`SwitchPolicy.min_number_support=2`，单帧号码误读不再单独成切点。逐帧复核 3 个 L2c 边界误切：`38_2_0` 是真实换人（F196 白 17 → F212 蓝 11），`92_2_77` 红框在球场地板 logo/球架、不是球员，`99_4_18` 是库里面部特写的号码误读。L2d 冻结 16/55 门为 **10/16、1/55**，唯一 FP 是 `38_2_0` 的真实边界换人，真实干净段误切 **0**；未改 frozen label。test10 strict 483→**271**（-43.9%），逐 clip：3 37、6 22、11 14、20 11、30 30、37 15、43 19、50 21、63 35、68 67；129 个候选里 `number_timeline` 19、`appearance_semantics` 8、`physical_teleport` 4、`physical_gap` 4、pending 94。策略版本 `2026-12-01-l2d`，`policy_sha256=eb7f6ada…47700d`。详见 `var/l2-20261201/test10-strict-l2d-vs-baseline.md`、`var/l2-20261201/physical-split-gate-20261201.md`。
- **12-01** **L2c strict 复跑（test10 子集）**：`SwitchPolicy.version=2026-12-01-l2c`、`policy_sha256=dffc3f3e…f36f76`，10/10 clip 完成，段数 483→**281**（-41.8%），比 L2b 的 274 多 7 段。129 个候选里 `number_timeline` 28、`appearance_semantics` 6、`physical_teleport` 4、`physical_gap` 3、pending 88；物理分支正好把 7 个原 pending 转 accepted，没有改动号码/外观的 accepted 集合。strict 仍比基线少 202 段，继续保持 opt-in。详见 `var/l2-20261201/test10-strict-l2c-vs-baseline.md`。
- **12-01** **L2c 物理切分门**：`SwitchArbiter` 新增 `physical_teleport` / `physical_gap`，只收“帧间隔 0–2、距离 240–420px、IoU≤0.05”的 teleport，和“gap 30–60、距离 180–300px、IoU≤0.05”的 gap；距离过小或过大都保持 pending，两侧号码相同则物理分支被否决。`ChangePoint` 新增 `physical_kind/gap/distance/iou` 字段。用 16 正控 / 55 干净段离线跑真实仲裁器：**物理分支 8/16、0/55**；strict 全量 10/16、3/55，3 个误切全是 `number_timeline` 落在段首/段尾边界（`38_2_0`、`92_2_77`、`99_4_18`），不是物理分支。结论：**物理分支过门，strict 全量仍未过，继续保持 opt-in**；下一轮单独处理号码边界误切。策略版本 `2026-12-01-l2c`，`policy_sha256=dffc3f3e…f36f76`。报告 `var/l2-20261201/physical-split-gate-20261201.md`。
- **12-01** **同队外观可分性诊断**：用 11-30 已有的 `team|jersey` 弱标签 ArcFace 实验做 held-out 诊断。raw ViT-768 vs 训练 full-512 的同队 AUC：`0022100735` 0.860→0.867，`0042200115` 0.742→0.735；TAR@FAR=1% 分别 0.621→0.558、0.281→0.275。AUC 变化在噪声内，关键低 FPR 召回还下降；全 tracklet AUC 也没有提升（0.99398→0.99391、0.95020→0.94403）。结论：**当前弱标签微调没有增加同队身份信息，暂停 ReID 训练路线**，`best_full.pt` 不接默认。报告 `var/reid-train-20261130/same-team-diagnostic-20261201.md`。
- **12-01** **L2 外观阈值扫描（16 正控 / 55 干净段）**：结论是**没有安全的外观-only 阈值**。冻结全轨 CP 口径 AUC 0.622；阈值 0.65 时 16 正控只抓到 6 个，却在 55 干净段误切 14 个；0.50 时 8/16、误切 20。原始相邻窗口最大 cosine AUC 0.530，两组都集中在 0.8-0.99。正控 CP 里 10 个是 `teleport_split`、2 个 `gap_split`，真正 `appearance_shift` 只有 1 个；干净段反而有 11 个 `appearance_shift`。说明同队无号码换人不能靠当前外观阈值硬救，L2 应显式承认 teleport/gap 物理证据，其余保持 `insufficient_evidence`。报告 `var/l2-20261201/appearance-threshold-scan-20261201.md`，脚本 `scripts/scan_l2_frozen_cp_thresholds.py`。
- **12-01** **L2b strict 复跑（test10 子集）**：`SwitchPolicy.version=2026-12-01-l2b`、`policy_sha256=5b7bd405…048ae`，10/10 clip 完成，`profile_sha256=08d1717d…0136`。段数 483→274（**-43.3%**），比 L2a 的 268 只多 6 段：3 37、6 23、11 14、20 11、30 29、37 14、43 21、50 21、63 34、68 70。129 个候选里 28 个 `number_timeline`、6 个 `appearance_semantics`、95 个 pending；6 个 role 切点全是 player↔referee，34 个 accepted 切点里 team 已知 0 个（`ingest_lal_min_162.py` 未跨 clip 传 `MatchTeamModel`）。95 个 pending 的 `app_cosine` 中位数 0.587，≥0.7 有 27 个。结论：**L2b 代码生效但 test10 上 strict 仍过严；同队无号码换人必须靠强外观或号码；16/51 门尚未复跑**。详见 `var/l2-20261201/test10-strict-l2b-vs-baseline.md`。
- **12-01** **L2b 双侧 role/team 证据补全**：`app/features/split.py` 的 `ChangePoint` 新增 `left_role/right_role/left_team/right_team` 及各自置信度；新增 `_attach_side_semantics()`，在每个切点左侧取 `frame <= transition_start` 的最高质量 crop 做 L1a 角色读数，右侧取 `frame >= transition_end` 的最高质量 crop，另一侧用最近/最早 3 张裁剪做相对队别后验（有 `team_model` 时）。三个返回路径（两个 early gap return 与最终 `filtered`）都已接线；GTA 计划追加的切点也先用 `attach_side_semantics()` 补双侧证据再 `merge_gta_change_point()`，避免 strict 只保留基础切点。`detect_track_change_points(..., team_model=...)` 由 `run_real_batches.load_clip()` 传入。`SwitchArbiter` 的 split 接受规则改为“外观≥0.30 且双侧 role 或 team 变化”，unknown/unknown_role/unknown_team 不算变化；`SwitchPolicy.version` 升为 `2026-12-01-l2b`，`policy_sha256=5b7bd405…048ae`，避免旧 strict 结果和政策混用。证据里同时保留 `left_team/right_team`。本地全量 **1440 passed, 17 skipped**，`ruff check`/`ruff format --check` 通过。strict 复跑见下条。
- **12-01** **L2a strict 首测（test10 子集）**：远程 4090 D 跑 10 个 test10 clip，10/10 完成，`profile_sha256=08d1717d…0136`。与 revision 164 同段集基线相比，段数 483→268（**-44.5%**）：3 59→37、6 37→21、11 21→14、20 11→11、30 50→28、37 22→14、43 25→20、50 37→21、63 56→32、68 165→70。根因是 `ChangePoint` 只带号码和 reason、没有双侧 role 标签，`SwitchArbiter` 的“外观+角色变化”分支几乎不命中，大量 appearance-only 切点被降为 pending。结论：**strict 不切默认，L2 门未通过**；stderr 无异常，产物在 `/root/autodl-tmp/l2-test10-strict/`，对比表 `var/l2-20261201/test10-strict-vs-baseline.md`。
- **12-01** **L2a 切换层骨架**：新增 `app/features/switch_arbiter.py`，`SwitchCandidate`/`SwitchPolicy`/`SwitchArbiter` 成为 split、GTA、stitch 候选的唯一仲裁出口；默认 split 需号码时序冲突或“外观≥0.30 + 双侧角色变化”，merge 遇 CONFIRMED 队别/号码冲突直接拒绝、无 L1a 队别语义时保持 pending。新增 `app/identity/witness.py`，见证从“不同 clip 数”改为“时间块数”：同 clip 内 gap≥3s 的不重叠子段可算 2 个见证，重叠仍算 1；`IncrementalMatcher` 新增 `witness_min_gap_s=3.0`，canonical profile sha 更新为 `08d1717d…0136`。stitch 后置与 L2 评测门（换人召回≥6/16、干净段误切 0/51）尚未做。

- **12-01** **参数收敛为唯一 canonical profile**：新增 `app/features/run_profile.py`，冻结原 D 档（768 + `recover_short_overlaps=True` + margin 0.0005 + dual witness + 12 prototypes + team-gated jersey discount），`profile_sha256=2f483757…7d73`；`run_real_batches`/`ingest_lal_min_162`/`eval_lal_min_162_task4`/`rebuild_and_audit_full_162`/`evaluate_permutations` 全部改为 `canonical_profile().matcher_kwargs()`，workflow fallback 也从 canonical 起算并只叠加快照旧配置；`recover_numbered_gallery` 以 canonical 为底、快照阈值覆盖。`generate_current_defaults.py` 新增第 5 节输出完整 profile 与 sha。全量 **1420 passed, 17 skipped**；ruff 通过。

- **12-01** **L1 语义收口（近似版）**：L1a 加“露小腿=球员”裁判守卫后重跑，7147 段、0 missing crop、162/162 clip 两队齐全；裁判从 335 段降到 **208 段/91 clip**。L1b v4 保留混合 track 上的裁判候选（降 p、不提升 CONFIRMED），队别 unknown **4.87% 时长**，TEAM_A/B 10203.6/8736.5s（balance 1.17），player 6908 / referee 208 / unknown 31 段，centroid agreement 89.8%。`on_court` 接入位置+运动弱启发式：6255 on / 6 off / 886 unknown，**不是球场几何**。新增 `audit_l1_semantics.py` 自检与 `write_l1_labels.py` 写回，L1 标签已落 `segment_evidence` **revision 164**（base 162；163 为中间版）。人工抽检 12 个裁判样本仍有少量白/绿球衣误报；裁判身份数 3±1、单帧球员数、场边脚点三项无法按现有数据自检。产物 `var/l1a-20261201-v2/`、`var/l1b-20261201-v4/`、`var/l1-audit-20261201-v4/`、`var/l1-final-20261201/`。
- **12-01** L1b 段级融合第一版：以 L1a 为 prior、768 视图算两队质心（agreement 89.9%，cosine separation 0.0625），按 track 平滑角色；7147 段队别 unknown 从 14.8% 降到 **5.09% 时长**，TEAM_A/B 10158.5/8738.3s（balance 1.16）；player 6758 / referee 167 / unknown 222 段。高置信 L1a 队别 0 段被 768 推翻，768 只补 unknown/低置信。`on_court` 仍全 UNKNOWN（无球场几何），裁判召回仍待复核。产物 `var/l1b-20261201/`。
- **12-01** L1a 粗语义全量：7147/7147 段、0 missing crop、162/162 clip 同时出现两队；两队 Lab 色心间距 92.28，TEAM_A/TEAM_B 时长 9395.0/8460.0s（balance 1.11）；player 6812 段 / referee 335 段，队别 unknown 2055.2s（14.8%）；裁判只覆盖 117/162 clip，召回偏低待复核。48 worker 约 15s，128 worker 反而 33s（I/O 受限），结果逐字节一致。产物 `var/l1a-20261201/`。这是 crop 调色板第一版，不是 768 HDBSCAN 定稿。
- **12-01** **L0 证据层完成**：迁移 017 新增不可变 `segment_evidence`（768+512 双视图 + 号码票 + 角色/队别/场内标签 + 轨迹统计 + feature_version）；新增 `segment_evidence_builder` 与 `scripts/build_segment_evidence.py`，从同段 768/512 两个证据库按 `segment_id`、`input_hash` 对齐物化。LAL-162 **7147/7147 段落库**，162 clip，号码票 1533 段，quality 均值 0.762，`verify-only` 0 mismatch；4 条新单测 + 31 条回归通过。角色/队别字段当前全 UNKNOWN，等 L1a/L1b 填后验，不在 L0 伪造。
- **12-01** LAL-162 同段视图 A/B 定稿：7147 段只换视图，768 归人 2356（33.0%）/ 轨迹秒 71.5% / 纯度 85.7% / 混对 80；512 归人 1848（25.9%）/ 67.4% / 纯度 95.8% / 混对 18。结论：512 保留为度量视图，不替换 768；768 继续供 P2 语义。段级归人低是 4097 条 <1s 碎段造成，按轨迹秒数 67%–71%，不是“只有五分之一时间”。旧基线 94.3% 是另一套切分 + margin，不与同段表混比。
- **12-01** P1 512 度量视图落地：`ViTAppearanceExtractor(projection="fc512")` 用冻结 backbone + checkpoint 的 `fc.0/fc.1` 输出 512，和 P0 `base512` 同图余弦 0.99999999；新增 `--appearance-backend vit512`（`backend_defaults`、`run_real_batches`、`ingest_lal_min_162` 均已接线），存储迁移 015 原生支持 512。4 条投影单测 + 113 条外观/存储回归通过。默认仍为 `vit`(768)，未切生产默认。
- **12-01** P1 表示层首块落地：`AppearanceExtractor` 增加 `TrackAggregation`（medoid/mean）与 `aggregate_track_vectors`，`legacy` 默认走原 medoid、`unified` 自动切质量加权均值，显式 `PLAYER_LIBRARY_APPEARANCE_AGGREGATION` 可覆盖；9 条聚合单测 + 95 条 dual-stream 回归通过。第二对手 OKC-DEN 盲标 166 条（110 条单一身份、17 身份，与 96 条人工锚点可比 73 条全部一致、0 冲突），合并 LAL 222 轨迹/46 身份后 base512 ΔAUC +1.78pp（CI +0.07～+3.85，P(Δ≤0)=0.022），OKC 单源 TAR@1e-2 0.32→0.44。明细 `var/calibration/summary.md`。- **11-30** P0 表示层门完成人工复核（231 条新盲标 + LAL-96 更正）：旧“LAL-96 AUC 0.75”是 13 条未识别轨迹共用空 `person_gt_id` 造出的 78 个假正对，修正后干净集（83 轨迹/16 身份）raw768 0.929→0.944、base512 0.941→0.954（mean 相对 medoid）。ΔAUC +1.5～2.0pp，400 次身份 bootstrap CI 仍跨 0；高召回端 FAR@TAR0.95 从 0.47 降到 0.18。test10 因进过训练 AUC 0.996+，不作证据。结论：采用均值聚合但不宣称显著收益；P1 重点转向候选 top-k 与号码证据，不再把聚合当主杠杆。明细 `var/calibration/summary.md`。
- **11-30** 文档系统治理：SSOT 瘦身并归档旧全文（1559 行）、新增代码生成的 `current-defaults.md` 与两套校验脚本、建 `docs/README.md` 索引、8 份一次性报告移入 `history/`，死链 153→0；两套校验已接入 pytest。
- **11-30** 决策层定稿：ViT 收敛为提议权、外观封顶 1.10、双视图与均值聚合、七阶段计划。
- **11-30** 四数据集复跑：LAL 回升、test10 回退、MuPNIT 碎档增加、OKC 缺视频。
- **11-30** 核查 ReID 微调权重：tracklet 0.950→0.961（只训 512 头），解冻 backbone 反而 0.944。
- **11-29** 五场重建与逐档视觉复核：检出混人 34.8%，队服塌缩 3/5 场。
- **11-29** GTA 五场阈值校准：eps 0.21，召回 6/16、干净段误切 0/51。
