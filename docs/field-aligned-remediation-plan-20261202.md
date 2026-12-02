# 领域对齐整改计划（2026-12-02 定稿）

状态：**active**｜依据：2026-12-02 五方向领域调研（同队 ReID／体育 MOT 与轨迹修复／全局关联与增量图库／球衣 OCR 与基础模型／身份评测方法论）＋本项目代码与实测审计。
定位：**不取代** [decision-layer-unification-20261130.md](decision-layer-unification-20261130.md) 的 P0–P6 分层与验收门；本文是"P3 之后到可应用"的**执行细化与整改顺序**，两者冲突时：分层与铁律以总体方案为准，整改顺序与评测口径以本文为准。

---

## 0. 一句话

架构不动（L0–L5、不可变台账、零作弊、多原型图库全保留），按学界共识修**五处已被本项目自己实测打中的缺陷**、把评测从"40 段非配对盲抽"换成"**总体指标优先 + 配对检验**"、把四数据集的门建齐、最后单入口化；全程小步 commit，双栈合一放在最后一步。

---

## 1. 依据：学界共识 × 本项目现状 × 差距

带 * 的 arXiv ID 本次联网受限未逐条核验，以标题+会议为准。

| # | 学界共识（来源） | 本项目现状 | 差距去向 |
|---|---|---|---|
| C1 | 聚合：occlusion/quality-aware attention pooling > 质量加权均值 > medoid（video-ReID 综述 2024–25） | 冻在质量加权均值（ΔAUC +1.78pp，CI 刚跨 0） | P2-d |
| C2 | kit-invariant 单嵌入；"一个正确的视图胜过两个其中一个是假的"（2023–25 kit-invariance 线） | 假双视图：同一 768 塞进 `appearance_768/512` 两槽（`shadow_unified_scoring.py:114-115`） | P2-a |
| C3 | SAM2 mask crops 替代 bbox crops（SAM2, arXiv:2408.00714*） | bbox crops，25% 双人框污染，两臂相同 | P1-c |
| C4 | 逐帧 drift/termination 置信 + 事后轨迹一致性是默认；SAMURAI 的逐帧 mask-IoU vs box 是零训练 drift 信号（SAMURAI, arXiv:2411.11922*） | 切分只看 change point，段内无一致性门；盲审 track_lost 2 例全在段尾 | P1-a |
| C5 | 链接是全局的：AFLink 全局 tail-head 链接（StrongSORT, arXiv:2202.13514）、OC-SORT virtual-trajectory residual（arXiv:2203.14360） | stitch 两两仲裁 + 标量外推误差；`consolidation.py` 贪心 while 循环 | P2-e / P3-a |
| C6 | number-aware ReID 把号码**软融合**，因 OCR 不可靠（2022–24 线） | 号码不一致 `+inf` 一票否决，配 37% 帧级 OCR | P1-b |
| C7 | 同队同帧外观近乎无信息（SportsMOT, arXiv:2304.05170）；跨片段外观强（本项目 tracklet AUC 0.95–0.96） | 统一评分对同 clip/跨 clip 只差 0.1/0.2 context bonus | P2-c |
| C8 | 置信度在 tracklet 级校准（conformal/温度）+ 弃权，报风险-覆盖曲线；VLM 自报分已知校准差 | EBQwen 校准分直接当时间线票，实测塌缩到 0.0 | P2-b |
| C9 | 先选"号码真可读的帧"再读（keyframe legibility gating, MMSports'23, arXiv:2309.06285）；per-digit 置信是截断读数的天然检测器（MMSports'21, arXiv:2108.07848） | 每帧都读再投票 | P2-b |
| C10 | 每场 label-free 队色：palette 聚类或 CLIP zero-shot（CLIP, arXiv:2103.00020*） | `role_team.py` 硬编码 LAL/MIN HSV 级联 | P2-f |
| C11 | 组合优化后端在 10³–10⁴ 节点仍是标准，但已发表 MILP 全为 batch-offline；带硬 cannot-link 的约束凝聚是 scipy 级、每 revision 可重跑的更稳默认 | per-clip Hungarian + 贪心 consolidation；MILP 仅在方案 | P3-a |
| C12 | lifelong/online ReID：抄图库机制（原型预算、merge/retire、replay），不抄分类头蒸馏 | 有原型预算与 consolidation，无 retire/replay 语义 | P3-c |
| C13 | 评测：总体指标优先（pairwise precision / B-cubed / IDF1 / HOTA）；A/B 用配对 McNemar(mid-p)；双标报 κ；身份错在 switch 帧计数；召回拆候选/仲裁两级（HOTA IJCV'21 arXiv:2009.07736；IDF1 ECCVW'16 arXiv:1609.01775；McNemar mid-p BMC Med Res Methodol'13；B³ Inf Retr'09） | n=40 非配对盲抽当 pass/fail 门；均匀 6 帧；单标注人；gate 只测仲裁层 | P0 |
| C14 | 版本化可回退身份决策、名单/号码唯一整场约束：**无已发表对应物，本项目超前** | 已实现/已规划 | 保持，不抄文献 |

---

## 2. 阶段、交付与验收门

估时单位：人日（本地）；`REMOTE` = 需远程 4090D；`HUMAN` = 需人眼。

### P-1 存盘（0.5d，前置硬条件）

- 当前工作树自 2026-11-28 起未 commit（177 文件，含迁移 015–017 与全部 L2 模块）。**任何整改开始前先按语义分批 commit**，恢复 §3.5 的回滚能力。
- 顺手清红：`ruff check` 3 错、`ruff format --check` 17 文件。

### P0 评测重建（不改算法；6–9d 本地 + 2d HUMAN）

目标：把"40 段猜测"换成总体指标，把门换成能判的门。顺序 0.2 → 0.1 → 0.3 → 0.4。

- **0.2 定量纯度/覆盖汇总器**（先做，零新标注零远程）：封装 `scripts/eval_gallery_purity.py` + `app/evaluation/mupnit.py:score_clusters()` + 硬冲突检查，吃任意 `player-library.sqlite3`/`segments.csv` 与本地标签（`test/annotations.csv`、`data_lal_min/annotations.csv`、`var/okc-den-gold/`、MuPNIT truth-vault），一次输出四元组：**覆盖率（轨迹秒）+ 纯度/混对（pairwise 与 B-cubed）+ 碎档 + 硬冲突=0**。MuPNIT 走 `score_clusters()`（N≈28 万观测，零抽样误差）。
- **0.1 MuPNIT 通用评分器 + 两级召回门**：`scripts/mupnit_evaluation.py` 解除旧三模型写死，接任意 L2g/P4 产物，逐场+汇总；`scripts/eval_l2_physical_gate.py` 拆 **① 候选生成召回**（标签窗口内有无任一 producer 出候选）× **② 仲裁接受召回**，分两级报（现有 6 漏检中 5 个零候选，当前 gate 看不见）。
- **0.3 配对盲抽升级**：`scripts/build_l2_blind_audit.py` 改 (clip, track, 重叠时间窗) 配对、盲序出图；帧采样改 6 均匀 + 头尾 5–10% 窗各 2–3 帧；verdict 拆 **身份纯度门（identity_switch+track_lost）** 与 **上游 bbox 指标（double_bbox）** 两列；分层键加"接受规则"（number_timeline / role_separation / physical_gap / physical_teleport）；内置 20% 双标 + Cohen's κ；判定用 mid-p McNemar。
- **0.4 总控报告 CLI**：按"数据集/口径/日期/代码与产物 sha256"出统一验收矩阵，缺项显式 `BLOCKED/PENDING`，不混报。
- **P0 数据完整性子项**（本地，1d）：`revision_states.TABLES` 与 `_restore.py` 纳入 `dual_stream_*` 与 `segment_evidence`（回滚后不再静默分叉）；`put_dual_stream_metadata` 的 `ON CONFLICT DO UPDATE` 改 insert-or-`StorageConflict`（现与不可变触发器冲突，复用即崩）；审计 payload 补记 `profile_sha256()` 与缺失的 6 个 matcher 旋钮；`typing_extensions` 进 `[project] dependencies`。

**门**：四数据集各出四元组（缺数据者标 BLOCKED）；L2g vs 基线给 McNemar p 与 κ；召回门两级报表各数据集可用。

**样本量规格（写进门定义，不再口头约定）**：配对 McNemar 分辨 Δ=5pp 需约 280–470 对（不一致率 9–15%）、Δ=10pp 约 160 对；非配对需 1533/臂（5pp）、387/臂（10pp）；仅估点±5pp 需 385、±7pp 需 196；正控清单 N≥50 才把召回 CI 收到 ±7pp。**n=40 的非配对盲抽自此只作监测，不作验收门。**

### P1 已证实缺陷三刀（5–8d，含 2–3d REMOTE）

- **1-a 段头尾修剪**：SAMURAI 离线逐帧 mask-IoU vs box drift 置信 + **新造**人体/场内有效性判据（不复用自认弱启发式的 `on_court`）；首尾帧落到替补席/观众/地板/跨队即 trim。只跑被选段与边界窗，不全量。
- **1-b 号码否决软化**：`matching.py` 的 `jersey_conflict` 硬 `+inf` 改为消费 L0 词汇表——`State.CONTRADICTED`（带支持证据）才硬拒，否则按 `jersey_conf` 软扣分；与 `scoring.py` 的 `number_other=-6.0` 语义对齐。
- **1-c bbox 单人化**：SAM2 离线 mask crops 预 pass，替换被污染 bbox 的 crop 来源（上游 L0 抽取期）。

**门**：同配对盲抽重跑，身份纯度门对基线 McNemar 不劣（方向必须非负）；double_bbox 单列不进门；test10 观测覆盖回退 ≤2pp；硬冲突恒 0；`policy_sha256`/`profile_sha256` 升版。
**纪律**：1-b 可能抬混人、1-a/1-c 可能掉覆盖，三者**同批报**（覆盖与混人成对）。

### P2 泛化与表示（8–12d，含 3–4d REMOTE）

- **2-a 真双视图或塌缩**：test10/OKC/MuPNIT 物化 `segment_evidence` 双视图（或显式塌缩单视图并改文档）；`shadow_unified_scoring.py` 改读 L0；σ 改用**该档案全部已归入段**的距离分布重估（废弃"原型自身散布 + max(σ,0.02)"）。
- **2-b OCR 与置信度**：keyframe legibility gating + per-digit 置信做截断检测；track 级 conformal/温度校准 + 风险-覆盖曲线 + 弃权阈值；停止把 VLM 自报分当票。
- **2-c 外观权重上下文化**：同 clip 同队 z_app 权重→近零，跨 clip 全额（保留 ADR D2 的跨片段强项）。
- **2-d 注意力池化**：遮挡/质量降权的 attention pooling 替代 mean；停止 medoid/mean A/B。
- **2-e stitch 分数**：OC-SORT virtual-trajectory residual 替代标量外推误差；低置信观测二次关联做对照实验（ByteTrack 反 gating）。
- **2-f 队色去硬编码**：删除 `role_team.py` LAL/MIN HSV 级联，改每场 palette（已有）+ CLIP zero-shot 双路对照，暗色队 fallback 保留 palette。

**门**：DEN_LAC 或 OKC 零样本队色准确率 ≥ LAL 同口径；四数据集四元组齐；P4 影子在真 512 + 新 σ 上重跑，`new` 分支可达且档案数不爆炸（对照 witness=2 时 141/234 变 NEW 的旧病）；统一评分对 legacy 的 matched 降级率 ≤10%。

### P3 全局与单入口（6–10d）

- **3-a** 约束凝聚（硬 cannot-link、每 revision 可重跑）替代贪心 `consolidation.py`；MILP 保留为对照实验而非默认；删除 consolidation 的内联 margin。
- **3-b** 单入口：`run_real_batches.py:load_clip`（787–1767）拆出，`SwitchArbiter` 与 L0/L1 进 `app/workflows/`，CLI 可达；删除死代码（`split_candidate_from_gta_plan` 接回或删、`_crop_role_and_team` 删）。
- **3-c** 图库机制对齐 lifelong ReID：merge/retire/replay 语义 + `SwitchCandidate.evidence` 换 typed dataclass + producer 侧分数常量收进 `SwitchPolicy`（让 sha256 覆盖真实决策函数）。

**门**：单入口跑通四数据集；删 consolidation 后四元组不劣；revision 回退回归测试绿（含 P0 数据完整性子项）。

### P4（可选，应用形态）assist 模式

高置信子集（号码双侧确认 + 见证达标 + 无边界延伸嫌疑）自动接受，其余进复核队列；验收门换为"自动子集错误率 + 队列长度"。**前置：硬混人 <5% 且该子集精度单独测过。** 在此之前 `PLAYER_LIBRARY_DECISION_MODE` 保持 `legacy`、strict 保持 opt-in。

---

## 3. 文件级改动（按阶段）

| 阶段 | 文件 | 改动 |
|---|---|---|
| P0 | `scripts/eval_gallery_purity.py`、`app/evaluation/mupnit.py`、`scripts/mupnit_evaluation.py` | 通用入口 + 四元组矩阵 |
| P0 | `scripts/eval_l2_physical_gate.py` | 召回拆两级 |
| P0 | `scripts/build_l2_blind_audit.py` | 配对/边界帧/κ/规则分层/verdict 拆列/McNemar |
| P0 | `app/storage/revision_states.py`、`app/workflows/_restore.py`、`app/storage/dual_stream.py`、`app/workflows/incremental.py`（审计段）、`pyproject.toml` | 数据完整性子项 |
| P1 | 新 `app/features/track_drift.py`（SAMURAI 封装）、`app/features/split.py`（trim 接线） | 1-a |
| P1 | `app/identity/matching.py`（veto 段）、`app/features/segment_evidence.py`（消费点） | 1-b |
| P1 | 新 `app/features/mask_crops.py`（SAM2 预 pass）、`app/features/dual_stream.py` | 1-c |
| P2 | `scripts/build_segment_evidence.py`、`scripts/shadow_unified_scoring.py`、`app/identity/scoring.py` | 2-a |
| P2 | `app/features/jersey_number.py`、`app/features/ocr_calibration.py`、`app/features/number_timeline.py` | 2-b |
| P2 | `app/identity/scoring.py`、`app/identity/decision_policy.py` | 2-c |
| P2 | `app/features/appearance.py` | 2-d |
| P2 | `app/features/stitch.py`、`app/features/switch_arbiter.py` | 2-e |
| P2 | `app/features/role_team.py`（删 HSV）、`app/features/jersey_team.py`、`app/features/l1a_semantics.py` | 2-f |
| P3 | `app/identity/consolidation.py`（删）、新 `app/identity/global_assign.py`、`app/workflows/*`、`run_real_batches.py`、`app/features/switch_arbiter.py` | 3-a/b/c |

---

## 4. 不做清单

- 不微调 backbone（已实测解冻 0.944 < 0.950）；不接 ArcFace logits；不用单帧判决。
- 不抄 GCN/GNN 边精炼与 MTMCT transformer（需千级标注关联或伪标签训练，违反零作弊）。
- 不把 DEN_LAC 计入"四数据集"（`evaluation-harness.md` 定义的四套不含它）；它只作第五个泛化加赛。
- 不在硬混人 <5% 前接 P4 生产、不切 strict 默认。
- 不做"边改边删"的双栈合一；旧栈只在新栈成为唯一入口后删。
- 不再做 medoid/mean A/B、不再调 L2 号码/物理阈值换覆盖率。

---

## 5. 风险与回退

- 每阶段独立 commit；`policy_sha256`/`profile_sha256` 升版；任何门不过即回滚到上一 sha（§3.5）。
- 1-b 软否决可能抬混人、1-a/1-c 可能掉覆盖 → 同批成对报，单指标提升不算过。
- SAM2/SAMURAI 只做离线预 pass 且只跑被选段/边界窗，控制远程算力。
- CLIP zero-shot 队色在暗色队上可能弱于 palette → 双路对照，palette 作 fallback，不单押。
- P0 之前的一切历史数字继续有效（点估计+CI），**作废的只是 n=40 门的判定权**，不回溯改结论。

---

## 6. 算力与人力边界

- **本地可完成**：P0 全部、1-b、2-b/2-c/2-f 代码、3 全部代码、文档与门。
- **REMOTE（4090D）**：1-a/1-c 推理、2-a 512 重抽与四数据集 L2g 重跑、OKC 144 视频同步（本地 `compression-input/` 与 `Downloads/20250506_OKC_DEN/` 已有完整 224 副本，只需上传）。
- **HUMAN**：配对盲抽双标、16/55 清单扩到 ≥50（跨数据集）。
