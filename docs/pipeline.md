# 业务流水线与生命周期规范 (Pipeline Specification)

> 状态：active｜更新：2026-11-30｜已知与代码不一致的流程见文末「已知流程缺陷」。

本文档规范 `player-library` 端到端处理数据流的 8 个闭环阶段，明确各阶段的输入输出契约与执行逻辑。

---

## 1. 端到端执行流水线全景

```mermaid
sequenceDiagram
    autonumber
    participant App as 驱动流水线 (Workflow Runner)
    participant Adapt as 上游适配器 (Adapter)
    participant Feat as 双流特征提取器 (Dual-Stream Extractor)
    participant Engine as 增量匹配引擎 (Incremental Engine)
    participant DB as SQLite 仓储 (Storage Engine)
    participant Eval as 独立评分防火墙 (Eval Firewall)

    Note over App,Adapt: 阶段 1: 上游数据受控摄入
    App->>Adapt: 读取 test/track/ 下的 tracks.jsonl 与 samples/*.png
    Adapt-->>App: 返回标准 TrackletSegments 清单 (不读任何标注)

    Note over App,Feat: 阶段 2: 双流特征提取与时序聚合
    App->>Feat: 批量传入切片图像与时序轨迹
    Feat->>Feat: OCR 提取球衣号码 (时序投票) + 深度外观提取
    Feat-->>App: 返回 List[DualStreamFeature]

    Note over App,Engine: 阶段 3: 时空约束图构建
    App->>Engine: 构建 SpatioTemporalConstraintEngine (同帧 Cannot-Link 边)

    Note over App,DB: 阶段 4: 读取 Revision R 图库快照
    App->>DB: BEGIN IMMEDIATE 排他写事务
    App->>DB: 读取当前活跃多原型图库 (Revision R Snapshot)

    Note over App,Engine: 阶段 5: 增量三态决策执行
    App->>Engine: 执行联合比对 (号码排他/通过 -> 原型匹配 -> 待定池聚类)
    Engine-->>App: 生成 IncrementalPlan (matched / created / insufficient)

    Note over App,DB: 阶段 6: 原子事务持久化与留一法重估
    App->>DB: 写入新球员、归属变更、多原型更新与操作审计
    App->>DB: 原子递增版本至 Revision R+1
    App->>DB: COMMIT 事务提交

    Note over App,Eval: 阶段 7 & 8: 产物哈希固化与独立评测
    App->>Eval: 冻结当前批次输出，写入 artifact-hashes.json
    Eval->>Eval: 独立打开 test/annotations.csv，比对 70 分母出具基准报告
```

---

## 2. 流水线阶段详解

### 阶段 1：受控机器输入摄入 (`Ingestion`)
* **输入源**：
  * `test/track/<clip_id>/tracks.jsonl`：包含每一帧的检测框与置信度。
  * `test/track/<clip_id>/samples/*.png`：上游跟踪器导出的原尺寸高清人物抠图。
  * `test/track/<clip_id>/video_meta.json`：帧率、分辨率等机器元数据。
* **处理逻辑**：
  * 过滤帧数 $< 3$ 或曝光时长 $< 0.1s$ 的短碎片；
  * 构建标准内存对象 `TrackletSegment`。
* **铁律**：严禁打开任何 `annotations.csv`。

### 阶段 2：双流特征提取与时序投票 (`Dual-Stream Extraction`)
* **并行执行两路处理**：
  1. **OCR 号码流**：
     * 遍历轨迹内各帧切片，计算图像清晰度（Laplacian 方差与边缘清晰度）；
     * 筛选出高清晰度切片输入数字检测网络；
     * 对检测到的数字做字符置信度解码；
     * 轨迹内进行**时序置信度投票**（Temporal Voting）：若一条轨迹在多个关键帧高置信度命中同一号码（如 27，总置信度 $> 0.85$），赋予该轨迹确定性号码属性；否则标记为 `None`。
  2. **外观流**：
     * 计算单帧外观 Embedding（默认 768 维 ViT-B/16，L2 归一化；旧 OSNet 512 维兼容）；
     * 当前用质量加权 medoid 选单帧代表整段；实测 tracklet 级同队 AUC 0.950 来自多帧均值而非 medoid，P1 将改为质量加权均值（见决策层方案 D6）。
* **产出**：`DualStreamFeature`，携带强物理号码先验与深度表征。

### 阶段 2.5：每场队服学习与段级角色/队别 (`Role & Team Admission`)
* 从本场原片质量较好的球员躯干与短裤衣物区域提取 Lab 色、纹理与覆盖率，按比赛学习相对 `TEAM_A/TEAM_B`（队内多原型，不预设俱乐部颜色）。
* 段级先判 `player/referee/unknown_role`，仅球员判队；队色或角色反复冲突的段标记 `needs_resplit` 并进入待定隔离，不强行多数投票。
* 每批用本批样本更新模型后复核全部已见段；只登记置信 ≥0.55 的球员队别，模型塌缩时清空队别并降置信。
* 模型快照按 revision 写入 `dual_stream_match_team_model`，同批重放与跨批续跑的 A/B 语义保持稳定。

### 阶段 3：构建时空排他约束网络 (`Cannot-Link Engine`)
* **核心定理**：$\forall \text{track}_A, \text{track}_B \in \text{Clip}_k$，若 $\exists \text{frame}_t$ 满足两者在同一视频源同一物理帧中同时存在，且空间边界框无完全重叠，则：
  $$\text{Dist}(\text{track}_A, \text{track}_B) = +\infty \quad (\text{Cannot-Link})$$
* **产出**：`SpatioTemporalConstraintEngine` 内存查找表，支持 $O(1)$ 查询任意两段轨迹的排他关系。

### 阶段 4：读取图库快照 (Revision R Snapshot)
* 为防止并发串联污染与批次内错误级联，当前批次的所有匹配决策**完全基于批次开始时刻的固定图库快照（Revision $R$）**。
* 加载已有球员的活跃多原型（`template_prototypes`）及其确认号码。

### 阶段 5：增量三态决策执行 (`Incremental Matching`)
对当前批次的每一段候选轨迹执行级联判定：
1. **号码强排他门槛**：若候选段的预测号码与已有球员的确认号码相冲突（如候选是 10 号，已有球员是 27 号），直接拒绝匹配；
2. **时空排他门槛**：若候选段与已有球员名下的任何历史轨迹存在时空重叠，直接拒绝匹配；
3. **多原型相容比对**：
   * 计算候选段与已有球员各原型的最小/最优距离；
   * 若距离 $\le \tau$ 且与第二名候选球员存在安全竞争边距（$\Delta \ge 0.04$），决策为 `matched_existing`；
4. **未分配池与最大相容团挖掘 (`Clique Mining`)**：
   * 无法匹配已有球员的轨迹，进入待分配池（Pending Pool）；
   * 在池内构建基于特征相容度与 Cannot-Link 硬排他的相容图（Compatibility Graph）；
   * 采用贪心种子法挖掘**最大相容团 (Maximal Compatible Clique)**：以最高质量节点为 Seed，按 `(跨视频优先, 距种子距离升序, 质量得分降序, 字典序)` 贪心扩充与团内所有成员相互相容的候选节点；
   * **独立跨片段门槛**：只有当相容团包含跨至少 2 个独立片段的相互见证（`len(videos) >= 2`）时，才决策为 `created_new_identity`（建立新档案）；
   * 单次孤立出现、证据不足或无法满足跨视频见证的碎片，仅将种子移出标记为 `insufficient_evidence` 保持待定延期，**严禁级联剔除整个连通分支**。

### 阶段 6：原子事务持久化与留一法重估 (`Persistence & Reassessment`)
* **事务边界**：开启 SQLite `BEGIN IMMEDIATE` 排他写事务；
* **持久化操作**：
  * 写入新增球员（`players`）；
  * 写入新归属记录（`assignments`），标记为 `proposed/automatic`；
  * 更新多原型图库（`template_prototypes`）；
  * 记录操作审计流水（`incremental_operations`）；
* **留一法重估 (Leave-one-out)**：
  * 对历史批次建立的机器暂定归属，排除自身特征后重新匹配；
  * 发现更优归属时产生版本化重分配，防止早期误判固化；
* **原子推进**：核验版本无冲突后，递增至 Revision $R+1$ 并 `COMMIT`。

### 阶段 7 & 8：产物哈希固化与独立评分 (`Evaluation Harness`)
* 预测完成并关闭数据库连接后，生成全套产物的 SHA256 指纹清单（`artifact-hashes.json`）；
* 独立评分进程启动，验证产物指纹未变后，加载 `test/annotations.csv`；
* 按同源同帧几何位置映射，在冻结口径上计算命中数、纯度与失败归因；覆盖与混人必须成对报。口径矩阵（test10 / LAL-MIN 162 / MuPNIT 五场 / OKC-DEN 224）见 [evaluation-harness.md](evaluation-harness.md)。

### 已知流程缺陷（与代码不一致处）

以下是当前实现与本规范不一致、且已纳入决策层改造的点，读文档的人不要按规范假设它们已经生效：

1. **短轨 stitch 早于队服学习**：LAL 入口 `recover_short_overlaps=True` 默认仍不传 `team_model`，先拼接后学队服，拼错不可逆。`--cross-clip-team-model` 可把跨 clip 队伍模型带进 stitch 验证，但单独打开会把 test10 271 段抬到 315。`--stitch-after-l1a` 已实现后置：短轨先保留为 standalone segment，等 segment 级 role/team 出来后由 `SwitchArbiter` merge 分支重仲裁，10-clip 上 **315→277**，post-L1a 收回 73 条短轨；两开关仍 opt-in，新增的 16 个队伍外观切点还没有独立门。
2. **GTA 切出的同 clip 子段无法新建身份**：`_discover` 原来要求跨 ≥2 个不同 `video_id` 见证，同 clip 内切分天然不满足，导致无号码同队换人只能 `insufficient`。**L2a 已改**：`app/identity/witness.py` 按时间块计数，同 clip 内 gap≥3s 的不重叠子段可算 2 个见证，重叠仍算 1；`witness_min_gap_s=3.0` 已进 canonical profile。**L2b 已补双侧证据**：`ChangePoint` 现在带 `left_role/right_role/left_team/right_team`，`SwitchArbiter` 的 split 规则用“外观 + role/team 变化”而不是只靠号码。**L2c 已加物理分支**：`physical_teleport` / `physical_gap` 只收中等距离、低 IoU 的跳变，距离过小/过大或两侧同号仍 pending；16 正控 / 55 干净段上物理分支 8/16、0 误切。但 strict 全量 10/16、3 误切，3 个全是 `number_timeline` 落在复核段首/段尾边界。**L2d 已加号码重复支持**：`ChangePoint.ocr_support` + `min_number_support=2`，单帧号码误读不再单独成切点；`92_2_77`（地板 logo 非球员）和 `99_4_18`（面部特写误读）被挡掉，`38_2_0` 逐帧确认是真实边界换人，冻结门为 10/16、1/55，真实干净段误切 0。team 证据已可通过 `--cross-clip-team-model` 跨 clip 学习并回传，但默认关闭，且它会在 L1a 前改变 stitch；stitch 后置仍待完成。**L2e 已加号码时间线 rescue**：`detect_track_change_points(number_timeline_extractor=...)` 在无 gap/外观候选时用独立 PARSeq 跑整轨号码时间线，`--number-timeline-rescue` opt-in；号码 `0` 视为未解码，rescue 双侧需 `min_support=3`；同队且无物理/跨队证据时只落 `pending / insufficient_confirmation`，不拆段。test10 开关前后都是 277 段，只多 1 个 pending（clip37/T18 22→28）。
3. **`unknown_role` 被直接当非球员隔离**：入口把 `unknown_role` 全量塞进 `non_player`，而角色判定是固定几何启发式，框不完整就误杀。修复见方案 P2（unknown 中性、按后验加权）。
