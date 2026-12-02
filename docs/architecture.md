# 系统总体架构设计 (System Architecture)

本项目是专为**篮球比赛多片段、分批次输入**场景设计的球员身份建库、增量更新与事件追踪系统。系统采用**分层解耦、契约先行、数据隔离**的现代化软件架构。

---

## 1. 架构拓扑全景图

```mermaid
flowchart TD
    subgraph L1["1. 上游输入适配层 (Ingestion & Adapters)"]
        V_IN["原始视频 (video/*.mp4)"] 
        T_IN["人物轨迹与切片 (track/*/tracks.jsonl, samples/*.png)"]
        ADAPT["受控机器适配器 (app/adapters/machine.py)"]
        V_IN --> ADAPT
        T_IN --> ADAPT
    end

    subgraph L2["2. 双流特征抽取层 (Dual-Stream Feature Layer)"]
        ADAPT --> F_OCR["强物理特征流: 球衣号码 OCR (app/features/jersey_number.py)<br>清晰度初筛 -> 数字检测 -> 字符识别 -> 时序轨迹投票"]
        ADAPT --> F_APP["视觉外观特征流: 运动 ReID (app/features/appearance.py)<br>质量评估加权 -> 768 维深度外观表征 (ViT-B/16)"]
        F_OCR & F_APP --> DUAL_FEAT["双流联合特征 (DualStreamFeature)<br>[强号码先验 + 外观高维向量]"]
    end

    subgraph L3["3. 约束与增量决策核心 (Identity Core)"]
        DUAL_FEAT --> STCE["时空排他引擎 (SpatioTemporalConstraintEngine)<br>同帧物理不可能定理: Cannot-Link 边权重 = +inf"]
        DUAL_FEAT --> PROTO["多原型动态图库 (Multi-Prototype Gallery)<br>每个球员独立维护正面/背面(带号)/侧面高质量原型"]
        
        STCE & PROTO --> DECIDER["增量三态决策器 (IncrementalDecider)<br>1. matched_existing: 关联已有球员<br>2. created_new_identity: 跨片见证建新档<br>3. insufficient_evidence: 证据不足保持待定"]
    end

    subgraph L4["4. 工作流与版本化存储 (Workflow & Storage)"]
        DECIDER --> WORKFLOW["Revision R 原子工作流 (app/workflows/incremental.py)"]
        WORKFLOW --> DB[("SQLite 强事务存储 (app/storage/)<br>players, assignments, template_prototypes, operations")]
    end

    subgraph L5["5. 独立评分防火墙 (Evaluation Firewall)"]
        DB -.->|"产物与状态冻结"| FREEZE["产物哈希固化 (artifact-hashes.json)"]
        FREEZE --> HARNESS["独立评分工具 (app/evaluation/)<br>在隔离进程中读取 test/annotations.csv，按冻结口径打分（见 evaluation-harness.md）"]
    end
```

---

## 2. 核心分层设计与职责

### 第一层：上游输入适配层 (`app/adapters/`)
- **定位**：严格规范输入白名单。
- **职责**：
  - 读取 `test/track/<clip_id>/` 下的逐帧轨迹框与时间戳（`tracks.jsonl`）。
  - 读取对应的原分辨率人物抠图（`samples/*.png`）。
  - **安全隔离屏障**：严格禁止以任何方式读取 `test/annotations.csv` 或 `test/target/`，从源头杜绝作弊。

### 第二层：双流特征抽取层 (`app/features/`)
针对篮球场景下“同队球衣全同色”的致命痛点，采用双流异构特征：
1. **球衣号码强证据流 (Jersey Number OCR Stream)**：
   - **Legibility Gating**：剔除背光、严重遮挡或身体背对镜头看不到球衣正反面的低质帧。
   - **Number Recognizer**：利用轻量场景文本模型识别胸前/后背的 1~2 位数字。
   - **Temporal Tracklet Voting**：单段轨迹内多帧结果投票，聚合出整条轨迹的置信号码（如 `predicted_number=27, conf=0.95`）。
2. **视觉外观特征流 (Visual Appearance Stream)**：
   - 默认提取 768 维深度特征向量（SRITrack DINOv3 ViT-B/16 backbone，L2 归一化）；旧 OSNet 512 维路径保留兼容，存储层两种形状均可（迁移 015）。
   - 保留身体比例、肤色、球鞋与姿态微特征。
   - 实测约束：外观在 test 场 image 级同帧难负对 AUC 仅 0.812、TAR@FAR=1e-2 仅 0.275，**不能单独判决身份**，只能产生候选（见决策层方案 D3）。
3. **每场队服相对标签 (`app/features/jersey_team.py`)**：
   - 只从本场原片质量较好的球员上身与短裤衣物区域学习；特征为躯干/短裤 Lab 色 + 纹理 + 衣物覆盖率，不预设任何球队固定色。
   - 首次拟合固定 `TEAM_A/TEAM_B` 语义，队内保留最多 3 个原型（正反面/光照/主客场）；后续批次只更新原型，不交换标签。
   - 单簇占比过低、类间不可分或大量样本无法解释时标记模型失效；段级角色先判、队别后判，队色/角色冲突段送待定切分而不多数投票。
4. **双流融合逻辑**：
   - **一票否决**：若两段轨迹均明确识别出不同号码（如 10 vs 27），两者距离直接置为 $+\infty$。
   - **一票通过（强先验）**：若号码完全相同且外观颜色空间高度相容，赋予极高匹配加权。
   - **退化降级**：若任意一方号码不可读（未见号码），平滑回退至外观特征比对。

### 第三层：时空硬约束与增量决策核心 (`app/identity/`)
1. **时空排他约束引擎 (Spatio-Temporal Constraint Engine)**：
   - **Cannot-Link 原则**：在同一视频源的同一帧（或极短时间窗口内空间分离）中，两个目标绝不可能为同一人。
   - 构筑排他图矩阵，在聚类和图库比对时作为硬性阻断，彻底消除同机位混人。
2. **多原型动态图库 (Multi-Prototype Gallery)**：
   - 绝不采用单中心均值（Mean Centroid）表示球员。
   - 每个球员档案保留最多 $K$ 个典型视角原型（如：正面特写、背面清晰带号、侧身运球）。
   - 新样本只有在不降低图库纯度且通过质量门控时，才被接纳为新原型。
3. **角色/队别硬约束**：
   - 段级可信角色与相对队别登记给匹配器：球员 vs 裁判、跨队组合一律 `+∞` 否决。
   - 同号优惠必须有查询段与档案段各自时间稳定且同队；队别未知不享受号码加权。
   - 模型塌缩时清空队别登记并降低置信，避免把单一 `TEAM_A` 高置信当强证据。
4. **增量决策三态机**：
   - `matched_existing`：通过全部门槛、无时空冲突、且比次优候选有明显竞争边距（$\Delta \ge 0.04$）。
   - `created_new_identity`：无法匹配已有球员，但在未分配候选池中通过**带 Cannot-Link 互斥约束的最大相容团（Maximal Compatible Clique）启发式挖掘**成团，且跨至少 2 个片段获得独立见证（`len(videos) >= 2`），且与现有所有人充分分离。
   - `insufficient_evidence`：单次孤立出现、距离模糊、存在歧义或无法满足跨 2 个独立片段见证的段，一律标记为待定（`unassigned`），存入延期提案池，**绝不贸然新建碎片档案，且避免连通分支级联误杀**。

### 第四层：工作流与版本化存储 (`app/workflows/`, `app/storage/`)
- **Revision R 原子递增机制**：每次分批输入作为一个独立批次，匹配和规划完全基于静态快照（Revision $R$），执行完成后原子递增至 $R+1$。
- **留一法重估 (Leave-one-out Reassessment)**：对于机器暂定归属（`proposed/automatic`），在新批次到达后，从图库中排除该段自身样本，重新复核其归属，发现更好匹配时支持版本化重分配，防止早期误判固化。
- **幂等性与中断恢复**：支持全链路中断续跑与重复重放，保障数据库状态一致。

### 第五层：独立评分防火墙 (`app/evaluation/`)
- 评分模块与推理代码物理隔离。
- 只有在推理完成、数据库提交并生成哈希校验码（`artifact-hashes.json`）后，评测进程才启动并读取标准答案进行客观比对。

### 第六层：无监督变点切分与规范收敛重算引擎 (`app/features/split.py`, `app/identity/matching.py`)
针对篮球视频长轨迹混人与分批到达时序敏感性两大核心挑战，架构在阶段二和阶段三引入了两大高精度防御机制：
1. **无监督色差与外观双变点切分器 (`app/features/split.py`)**：
   - 针对上游检测与跟踪算法中的 ID Switch（如 Clip 68 中 Track 8 在中途混入黄衣对手球员），结合跨全局窗口与局部窗口的 HSV 饱和度阶跃（$\Delta S \ge 50$），以及外观变点判据（跨窗距离 $d_{\text{cross}} \ge 0.44$、裕度 $\ge 0.20$、阶跃 $d_{\text{step}} \ge 0.34$、段内紧致 $\le 0.25$），在低虚警前提下切断异人长轨迹，并在突变点前后插入安全待定缓冲期（Pending Safety Buffer），剥离毒性污染原型、解除伪 Cannot-Link 阻塞。阈值以 [current-defaults.md](current-defaults.md) 为准，本节不复制数值来源。
2. **确定性规范收敛引擎 (`recompute_canonical` & `reconcile_canonical_revision`)**：
   - 针对视频分批到达次序引起的局部极值漂移，构建全局自然时空序视图 `(numeric_clip_id, start_frame, local_track_id, segment_id)`；
   - 在图库冻结前调用 `reconcile_canonical_revision` 执行全局规范重算与身份投影重排，实现数学意义上的全局同构（100 组伪随机排列压力测试 Exact Partition Match 达 100.0%，成对 Jaccard 与 NMI 方差 $\sigma^2 = 0$）。

