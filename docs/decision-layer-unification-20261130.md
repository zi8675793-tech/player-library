# 决策层总体方案（2026-11-30 定稿）

状态：**已定稿；P0/P1/P2 与 L2a/L2b/L2c/L2d 已落代码并复跑，物理分支过门，L2d strict 冻结门 10/16、1/55（唯一 FP 为真实边界换人），外观-only 扫描无安全点，同队弱标签 ReID 诊断无增益，P4-P6 未完成**。本文是决策层的唯一总方案；决策理由与备选方案的否决记录见 [决策层 ADR](decision-layer-adr-20261130.md)，两者如有出入以本文为准。

当前基线（机器覆盖，非纯度）：test10 321 段 / 173 归人 / 25 档；LAL-162 6231 / 2103 / 24；MuPNIT 五场 3153 / 1181 / 75；OKC 缺 144 个视频。五场回归 -28.7% 归人段，已建档盲抽检出混人 34.8%。

---

## 0. 一句话

现在的决策层是**五套独立二值门串成的单向流水线**，且每一层都把"不知道"当成"不是"。要一致，只能换成：**一份连续证据、一个切换仲裁、一个统一评分、一次整场求解，再加一条可回退的定点循环。**

---

## 1. 病根

| # | 现象 | 位置 | 真正原因 |
|---|---|---|---|
| 1 | stitch 在队服模型之前，拼错拆不回 | `ingest_lal_min_162.py:251`、`run_real_batches.py:652` | 顺序错 + 不可逆 |
| 2 | GTA 同队碎片无法建档 | `matching.py:3041`（distinct video 2/3/4/6） | 见证定义错：同 clip 时间不重叠不算 |
| 3 | `unknown_role` 永久隔离 | `run_real_batches.py:1784` | 未知当否定 |
| 4 | 队服塌缩 → 跨队约束与号码折扣同时失效 | `constraints.py:490`、`jersey_team.py` | 未知当否定（第二次） |
| 5 | 档案数能到 24 也能碎到 75 | 全局缺失 | 逐段贪心，无整场约束 |

同一个"是不是同一个人"，现在被 `split.py` 的 0.44/0.34/0.25、`gta_split.py` 的 eps 0.21、`matching.py` 的 0.25/0.18/0.04/0.0005、`matching.py:1995-2115` 的 0.025/0.045/0.012/0.11/0.06、`consolidation.py` 的 margin **分别回答了一次**。这就是"混乱"的准确含义。

---

## 2. 四条铁律

> **R1 未知中性**：`UNKNOWN` 权重 0，不触发延期、隔离、清空。
> **R2 硬否决可复核**：只有 `CONTRADICTED` 能硬拒，且必须带证据对（两段 ID + 读数 + 规则名）。
> **R3 决定可回退**：切、并、归人都版本化，新矛盾可推翻，走定点复核。
> **R4 全局优于局部**：号码唯一、同帧排他、名单规模在整场求解。

四条都要有属性测试（`tests/test_decision_invariants.py`），不是注释。

---

## 3. 总架构

```
L0 证据      SegmentEvidence：一段一份，不可变，按 revision 存
             双视图（768 语义 / 512 度量）+ 号码票 + 角色后验 + 队别后验 + 场内几何
   │
L1a 粗语义   只用未切分轨迹采样 → 两队调色板 + 角色粗分（不进图库）
   │
L2 切换      候选（split / stitch / GTA）→ SwitchArbiter → 唯一 ChangePoint 列表
   │
L1b 细语义   切分后的段级后验（角色 / 队别 / 场内）
   │
L3 评分      每个 (段, 档案) 的 log-odds 分 S + 三项分解
   │
L4 全局      整场 MILP：号码唯一、同帧排他、名单规模
   │
L5 定点      新段或新矛盾 → 回 L2 重切 / L3 重评，≤3 轮，单调收敛
```

语义跑两遍不是冗余：L1a 让"切"和"并"能用上队服色（治 stitch 在队服之前的顺序病），L1b 才是正式后验。两遍共用同一套代码，只是输入粒度不同。

**单向流水线 → 定点求解**，是"每层把上层错误硬化"的解：上层错了，下层有权退回。

---

## 4. 各层规格

### 4.1 L0 证据

```python
class State(str, Enum):
    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    UNKNOWN = "unknown"
    CONTRADICTED = "contradicted"


@dataclass(frozen=True)
class ScoredLabel:
    label: str
    p: float
    state: State
    support: int
    reason: str


@dataclass(frozen=True)
class SegmentEvidence:
    segment_id: str
    video_id: str
    t0: float
    t1: float
    appearance_768: np.ndarray  # 语义视图
    appearance_512: np.ndarray  # 度量视图（fc0+bn 投影）
    quality: float
    n_crops: int
    jersey_votes: dict[int, float]
    jersey_number: int | None
    jersey_conf: float
    role: tuple[ScoredLabel, ...]  # player / referee / sideline / unknown
    team: tuple[ScoredLabel, ...]  # TEAM_A / TEAM_B / unknown
    on_court: ScoredLabel
    palette: dict[str, float]
    track: dict[str, float]  # obs, span, gap_ratio, bbox_stability
```

**表示方式（D6）**：段向量从"质量加权余弦 medoid（单帧）"改为"质量加权截尾均值（多帧，重新归一化）"。同一模型实测 image 级同队 AUC 0.742、tracklet 级 0.950，差的就是聚合。n<3 的短段仍退回 medoid。medoid 保留在 evidence 里作展示与复核。

**双视图（D4）**：768 走语义（角色/队别聚类），512 走度量（身份比较、跨片段关联、切分核验）。理由：512 是用同队负样本训出来的 ReID 投影，它被显式要求"忽略队友共有的球衣颜色"，而这恰好是角色/队别需要的信号；768 保留这些信息。

存储：冻结契约不动，迁移 014 给 `dual_stream_segments` 加 `appearance_512` 列与 `feature_version`；旧数据按版本区分，不混用。

### 4.2 L1 语义（ViT 提议，规则确认）

整场段的 768 向量做 HDBSCAN（cosine，`min_cluster_size = max(8, 0.02·N)`）：

- 两队 = 两个大簇（8–15 人、palette 可分）
- 裁判 = 低 chroma + 低饱和 + 条纹分高 + 总时长最长
- 场边 = 长尾 + 脚点不在场内 + 簇内分散

段级后验 = 簇先验 + kNN 到簇心 + 规则分。**排除权不归聚类**：一个簇要判成裁判并被隔离，必须"聚类紧致 + 条纹/低 chroma + 总时长最长 + 身份数 3±1"里至少两条独立信号同时成立。

无标签自检（任一不过即回滚）：裁判身份数 3±1；任一帧 CONFIRMED 球员 ≤10；裁判总时长 > 任一球员；场边脚点在场内 <5%。

### 4.3 L2 切换

`split.py` / `gta_split.py` / 短轨重叠**只产候选**，`SwitchArbiter` 是唯一出口：

```python
@dataclass(frozen=True)
class SwitchCandidate:
    track_key: tuple[str, int]
    left_frame: int
    right_frame: int
    kind: Literal["split", "merge"]
    sources: tuple[str, ...]
    z: dict[str, float]  # z_app(512), z_num, z_pal, z_role, z_gap
    score: float
```

- 切：号码时序冲突（同色同队）为主证据；ViT 只在两侧 512 余弦 ≥0.30 时提议，且需号码或双侧角色变化确认。
- 并：时间重叠 + 空间连续；队别 CONFIRMED 冲突或号码冲突则不许并。
- **stitch 后置**：`recover_short_overlaps` 从入口参数变成共用 `SwitchPolicy`，先跑 L1a 粗调色板，再允许并。所有入口用同一份 policy，禁止两个数据集从源头就不同。
- 见证重定义：`independent_witnesses = 不同 clip 数`，或同 clip 内时间不重叠且 gap ≥3s 记 2；Track B 要 2 见证（新建）/3（已有图库），Track A（号码）要 1 见证 + 号码未占用。

**实现边界（2026-12-03 恢复）**：段内一致性门只计算和记录逐帧冲突审计，不产候选、不新增切分、不把段送 pending，也不改归属决策。它不能成为第二个切换出口；`prefer_consistency_split` 及单调性/cap/链式切分路径已删除。冲突报告供后续复核使用，报告本身无权改变推理结果。

### 4.4 L3 评分

$$
S=1.0\cdot\mathrm{clip}(z_{app},-2,+1.10)+1.0\,\ell_{num}+0.6\,\ell_{team}+0.4\,\ell_{role}+0.3\,c_{ctx}
$$

- $z_{app}=-(d_{\min}-\mu_P)/\sigma_P$，用 **512 视图**，相对档案自身松紧度，不是绝对距离。
- $\ell_{num}$：同号高置信 +3.0 / 可读异号 −6.0 / 不可读 0。
- $\ell_{team}$：CONFIRMED 同意 +0.8 / PROBABLE 同意 $+0.4r$ / UNKNOWN 0 / PROBABLE 冲突 $-0.8r$ / CONFIRMED 冲突 −3.0。
- $\ell_{role}$：CONFIRMED 裁判 vs 球员 = 硬否决；其余 ±0.3。
- $c_{ctx}$：同 clip +0.1 / 跨 clip +0.2 / gap>30s −0.2 / 时长<0.3s −0.5（号码命中免）。

判决：`matched` 若 $S\ge1.5$ 且 $S-S_2\ge0.7$；`new` 若所有 $S\le-0.5$ 且见证达标；其余 `pending`（每 revision 重评）。

**封顶 1.10 的实际效果**：外观最好 +1.10，加同 clip 上下文 +0.1 = 1.20 < 1.5。要归人，必须有号码、队别、跨片段上下文中的至少一项——"外观单独不能归人"写进了算术。

**"归入已有"与"新建"规则不同**：往已知档案贴必须带语义副证；从零起簇允许外观主导，条件是 ≥2 见证且簇内 max 距离 ≤ 同人 p95。风险结构不同，规则不能相同。

### 4.5 L4 全局

把 per-clip Hungarian 扩成整场（按 `video_id` 连通分量）的 MILP（`scipy.optimize.milp`，HiGHS，无新依赖）：

```
max  Σ S(s,p)·x[s,p] + Σ S_new(s)·y[s] − λ·Σ y[s]
s.t. Σ_p x[s,p] + y[s] ≤ 1
     x[s,p] + x[t,p] ≤ 1   if conflict(s,t)
     x[s,p] + x[t,q] ≤ 1   if num(p)=num(q) 且同队且两者均高支持
     n_team ∈ [5,15]（硬）；[8,12]（软，带松弛惩罚）
```

号码唯一只在高支持（conf≥0.9 且 support≥3）时做硬约束，否则 −5 强惩罚，避免一次 OCR 读错逼出错误合并。`consolidation.py` 改为执行全局解，删除自带 margin。单分量 >5s 退回贪心解。

### 4.6 L5 定点

新段到达或出现新矛盾 → 只对受影响的连通分量重跑 L2/L3/L4，最多 3 轮；每轮必须减少矛盾数（物理冲突、号码冲突、同档双人），否则停在上一轮。停止状态写入 revision，可重放。

---

## 5. ViT 的岗位与禁区

**只有提议权，没有判决权。** 三层权利：提议（recall 优先）/ 确认（precision 优先）/ 否决。

| 提议 | 由谁确认 | 确认失败 |
|---|---|---|
| 某簇是裁判/场边 | 条纹+chroma、总时长、身份数 3±1 | 降 PROBABLE，只降权不隔离 |
| 两段是同一人（跨 clip） | 号码、队别、跨片段上下文 | 候选边权重清零 |
| 两处之间换人 | 号码时序、双侧角色变化 | 不切 |
| 某段是离群 | 相对档案 $\mu+4\sigma$ | 只否决，不新建 |

工作点：候选生成 **recall-first**，每段 top-k（k=10），阈值定在 tracklet TAR ≥ 0.95，precision 交给评分。不用 FAR=1e-3 卡候选。

实测边界（test 场 0042200115）：

| 口径 | 数值 | 用法 |
|---|---:|---|
| image 级同队 AUC | 0.742 | 单帧永不判决 |
| image TAR@1e-2 / 1e-3 | 0.275 / 0.004 | 候选只在 tracklet 级生成 |
| tracklet 同队 AUC（raw768） | 0.950 | 可做候选 |
| tracklet 同队 AUC（只训 512 头） | 0.961 | 度量视图用它 |
| tracklet 同队 AUC（解冻 4 block） | 0.944 | **不采用**，小数据过拟合 |

**不用 ArcFace logits 参与匹配**（50 类伪标签、`unknown|N` 把跨队同号并类）。**不微调 backbone**，只保留"只训 512 头"的权重。**角色/队别聚类用 768，不用 512**（512 被训练成忽略队友共有的球衣颜色）。

两个协议问题先修：`test10` 进了训练集，70 分母正式评分不得使用该权重（另训 no-leak 版）；训练标签要按 conf≥0.9 / support≥3 / 视觉干净档案过滤。

---

## 6. 降级（一处定义）

| 情形 | 旧 | 新 |
|---|---|---|
| 队服塌缩 | 全场 unknown，两类约束同时关闭 | CONFIRMED→PROBABLE，权重乘 reliability，约束与折扣按概率缩放 |
| 角色 unknown | 永久非球员 | 低先验球员：可被动归入，不能建档 |
| 号码不可读 | 不参与 | 权重 0 |
| 队别未知 | 匹配延期 | 权重 0 |
| 外观离群 | 绝对阈值硬拒 | $\mu+4\sigma$ 才拒 |

---

## 7. 阶段与验收门

| 阶段 | 交付 | 门（不过即回滚） | 估时 |
|---|---|---|---|
| P0 | 证据台账 + `decision_mode` 开关 + `medoid/mean × 768/512` 的 tracklet TAR@FAR 表 | legacy 四套产物逐字节一致；四组合 TAR 有数 | 2–3d |
| P1 | 表示层：均值聚合、512 视图、迁移 014 | 同队 AUC 不低于 0.95；混人不升 | 2–3d |
| P2 | 语义层：聚类 + 角色/队别后验 + 塌缩降权 + unknown 中性 | 裁判 3±1；同帧球员 ≤10；unknown_role 减半 | 4–5d |
| P3 | 切换层：候选/仲裁、stitch 后置、见证重定义 | 换人召回 ≥6/16 且干净段误切 0/51；LAL 与 test10 段集合可 diff | 4–5d |
| P4 | 评分层：S + 三态切点，旧分支逐个下线 | LAL ≥45%、MuPNIT ≥45%、test10 ≥65%；难负对混人 ≤ 基线 | 4–6d |
| P5 | 全局层：MILP + 号码唯一 + 名单先验 | 每队档案 ∈[5,15]；号码冲突 0；物理冲突 0 | 4–5d |
| P6 | 四数据集 × 2⁴ 消融 + 盲抽复核 + 默认切换 | 任一指标提升不得以另一指标回退为代价 | 3–5d |

P1 提前到语义层之前：均值聚合是最大且最便宜的一笔（0.74 → 0.95 量级），且它决定后面所有校准的分母——表示没定，校准就是白做。

---

## 8. 评测矩阵

每个配置必须同时报：归人段/率、每队档案数、物理冲突（0）、号码冲突（0）、盲抽检出混人率（固定抽样+哈希）、裁判身份数、同帧球员上限、tracklet TAR@FAR、运行时长。

四套固定输入：test10 / LAL-162 / MuPNIT 五场 / OKC-224（待补 144 视频）。OKC 不齐前不给四套齐平结论。

纪律：覆盖与混人成对报；`annotations.csv` 只在冻结预测后由独立评分打开；`test10` 既不进训练也不能用训练过它的权重评 70 分母。

---

## 9. 文件级改动

| 文件 | 改动 |
|---|---|
| `app/features/segment_evidence.py`（新，已落） | 证据结构 + 状态机 |
| `app/features/role_cluster.py`（新，L1 以 `role_team.py` + L1b 实现） | 整场聚类 + 簇级语义 + 段级后验 |
| `app/features/switch_arbiter.py`（新，L2a 已落） | 候选合并 + 统一核验 + 唯一出口 |
| `app/identity/witness.py`（新，L2a 已落） | 时间块见证计数，替代“不同 clip 数” |
| `app/identity/scoring.py`（新） | S 与分解、三态切点 |
| `app/identity/assign.py`（新） | MILP |
| `app/features/appearance.py` | `extract_track` 加质量加权均值；输出 512 |
| `app/features/split.py`（L2b/L2c 已落双侧证据与物理字段） | 只产候选；`ChangePoint` 带双侧 role/team、置信度、`physical_kind/gap/distance/iou` 与 `ocr_support` |
| `app/features/gta_split.py` | 只产候选，V3 粗提议 |
| `app/features/role_team.py` | 规则降为种子/兜底，输出 `ScoredLabel` |
| `app/identity/matching.py` | `decision_mode` 切新评分，旧分支保留不默认 |
| `app/identity/constraints.py` | 按 State 判，CONTRADICTED 才 conflict |
| `app/identity/consolidation.py` | 执行全局解，删 margin |
| `scripts/ingest_lal_min_162.py` | 去掉入口级 `recover_short_overlaps` |
| `run_real_batches.py` | 非球员三态；塌缩降权 |
| `app/storage/migrations` | 014：`appearance_512` + `feature_version` |

---

## 10. 不做与风险

不做：改冻结契约字段、改评测防火墙、用标注调参、继续微调 backbone、用 ArcFace logits、用单帧判决、保留两套合并 margin。

风险：
- P2 单独上线会短时抬混人，必须和 P4 一起看。
- 均值聚合让漏切段变成"谁都不像"，会更常 pending（precision 友好，覆盖要靠 P3/P5 补）。
- 聚类 `min_cluster_size` 对 test10（321 段）偏大，需按段数自适应。
- MILP 超大连通分量要时间预算与贪心回退。
- 本文数值是起点，P4 校准后回写并升版本号。
