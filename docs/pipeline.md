# 业务流水线与生命周期规范 (Pipeline Specification)

> 状态：active｜更新：2026-12-03｜已知与代码不一致的流程见文末「已知流程缺陷」。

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

    Note over App: 阶段 0: 跑批前预检（树身份/清洁/开关/资产/run-root）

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

### 阶段 0：跑批前预检 (`preflight`)

跑批的第一道硬门，在**将要运行的那棵树**上执行（本地 checkout，或远程解包 bundle 后的树）：

```bash
uv run python scripts/preflight_run.py \
    --arm configs/arms/arm0.yaml \
    --manifest var/<task>/run-<timestamp>/run.manifest.json \
    --run-root var/<task>/run-<timestamp>/
```

五道检查，任一失败即退出码 1，且**不写** `preflight.json`（不让失败留下可被误用的回执）：

1. `tree_identity`：按 expected-source-fingerprints 逐文件 sha256 比对，且清单必须覆盖 `app/**`、`run_real_batches.py`、`scripts/ingest_lal_min_162.py`；声明文件缺失、被改、是符号链接都失败。
2. `tree_clean`：声明 scope 内不得出现清单外文件（手工补丁即失败）；`git status --porcelain` 必须为空；manifest 声明了 `source.commit` 时必须等于 HEAD。
3. `switches`：读 `switches` 块并调用 `validate_manifest_switches(switches, entry=<入口>)`，非空即失败；未知键、"声称打开但入口设不了"都算失败。`--arm` 时 switches 由臂的 flags/env 推导，不接受手写。
4. `assets`：`videos` / `tracks` / `video_meta` / `model_weights` / `drift_scores` 五类都必须存在且带 sha256；manifest 里写了 `sha256` 的必须一致，缺任何一类都失败。
5. `run_root`：候选路径可写，剩余空间 ≥ `--min-free-gib`（默认 10 GiB），并记录 `df` 前后快照。

通过时写 `<run_root>/preflight.json`：schema、时间、host、逐项 PASS/FAIL 与证据、自身 canonical `self_sha256`。
`--emit-fingerprints <path>` 从当前树冻结清单，应在 bundle 时生成并随包携带，远程只比对。
只给 `--switches`（没有 manifest / `--expected-fingerprints` / 资产清单）时，第 1、4 道无法证明，整体判 FAIL——这是检查，不是可跳过的分支。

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

### 阶段 2.6：段内一致性审计（report-only）

`--consistency-gate` 是报告开关。`split_track_observations` 先按已有候选/仲裁结果和 trim 设置取得源子段，再对每段调用 `ConsistencyContext.analyze()`。保留逐帧 drift、队别后验及距离、号码冲突、冲突帧数与最长连续统计；返回的 children 与不开门时一致，不生成新候选、不切段、不登记 pending、不改变角色或匹配资格。

两个入口收集 `context.audits`，通过 `bind_consistency_audits` 与该批机器证据在同一事务中写入 `workflow_operations`，沿用 trim 的不可变审计机制：同内容重放幂等、不同内容拒绝覆盖。批次入口由 `ConsistencyAuditExtractor` 在首次提取时绑定，摄入入口在证据写入事务中直接绑定。缺少 context、`analyze`/`audits` 挂载点或源段审计时立即报错，manifest 丢失审计也拒绝持久化。

`prefer_consistency_split` 及其 CLI flag 已删除，旧键不能用于新的 arm/manifest。报告格式为 `segment-consistency-v2-report-only`，不含切分候选或仲裁 decisions；历史审计保持不可变。报告开关默认值见 [current-defaults.md](current-defaults.md)，切换仍遵守总体方案 §4.3 的号码时序主证据及 `SwitchArbiter` 唯一出口。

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

---

## 3. 跑批步骤（远程与本地通用）

0. **preflight（第 0 步，硬门）**：在将要运行的树上跑 `scripts/preflight_run.py`（见阶段 0）。
   - 通过后必须存在 `<run_root>/preflight.json`；没有回执、回执非 PASS、五项有任一 FAIL、`self_sha256` 对不上、或回执里的 run root 不是本次目录，`scripts/run_with_preflight.py` 一律以退出码 3 拒绝开跑。
   - 预检失败时**不得**用放宽阈值（`--min-free-gib`）、跳过检查、手改/伪造回执的方式换绿；先修树、补资产或换 run root。
   - 远程流程：核对 bundle sha256 → 解包 → 在解包树上跑 preflight；**不要**在远程改代码后重跑 preflight 当作通过。
1. **bundle / sync（仅远程）**：按 [README](README.md) §7「远程执行铁律」与 `scripts/bundle_remote.py` 从本地 commit 生成 bundle，远程只解包执行。
2. **启动跑批**（包装脚本强制带回执）：
   ```bash
   uv run python scripts/run_with_preflight.py --run-root var/<task>/run-<timestamp>/ -- \
       uv run python scripts/ingest_lal_min_162.py --arm arm0 --data ... --videos ... --out ...
   ```
   行为开关只来自 `--arm <name>`；包装脚本只校验回执并原样执行命令，不改任何算法行为。
3. **回传与引用**：产物落 `var/<task>/run-<timestamp>/` 并随包带 `preflight.json`；引用任何数字前先查 [non-reproducible-artifacts.md](non-reproducible-artifacts.md)，bundle commit 不在本地历史的按 `provisional` 处理。


---

## 4. 实验臂（arm）与远程执行

跑批的"这一组开关"不再由命令行临时组合，也不由 manifest 手写：它是一份命名的臂文件。

### 3.1 臂文件

`configs/arms/<name>.yaml`（schema `arm-config-v1`）对一个臂写死下列内容：

| 字段 | 含义 |
|---|---|
| `clips` | 本臂使用的 clip id 列表 |
| `env` | 本臂要求的进程环境；登记过的 env 开关必须逐个列出，`null` 表示显式取消 |
| `profile` | `canonical-d` 的 `name` + `sha256`；运行代码的 profile 指纹不符即拒绝 |
| `entries` | 每个入口（`scripts/ingest_lal_min_162.py`、`run_real_batches.py`）的**完整** flag 映射，包括所有关闭项 |
| `expected_blocks` | 预期四元组/段数，`status` 为 `current-baseline` / `pending-remeasure` / `exploratory`，可为 `null` |

当前三臂：`arm0`（canonical 行为）、`arm1-fixed`（strict + cross-clip 队伍模型 + post-L1a stitch + report-only consistency gate）、`arm2-explore`（`arm1-fixed` 关闭报告开关；要证明仅该变量等价，还须冻结同一输入与 trim 设置）。

未知顶层键、未知入口、未知参数、未在 `app/features/switch_registry.py` 登记的布尔开关、未登记的 env 变量、profile sha 不符都会在解析前报错；臂文件里出现 `switches:` 块会被明确拒绝。

### 3.2 入口：`--arm NAME`

两个入口都用 `build_parser()` 提供参数表，并接受 `--arm <name>`：

1. 读取 `configs/arms/<name>.yaml`，按入口取出 flag 映射并展开成真实 argparse 参数；
2. 用**同一个** `build_parser()` 解析，因此臂无法命名入口不认识的参数；
3. 门控开关不能与 `--arm` 同时出现在命令行（臂是唯一来源），臂已定义的参数也不能被命令行覆盖；只有部署路径（`--data`、`--videos`、`--out`、`--run-dir`、`--input-dir`、`--device` 等）随命令行给；
4. 臂的 `env` 在解析后写入进程环境（`null` 会 unset），clips 取臂文件。

不带 `--arm` 时行为与改造前逐字节一致（旧的显式 flag 仍可用，供单元测试与单点排查）。

### 3.3 manifest 由入口生成

`--arm` 运行会在输出目录写 `arm-manifest.json`（schema `arm-manifest-v2`）：`arm`、`entry`、`clips`、`source`（commit + 工作树是否干净）、`profile`、`env`、`switches`、`expected_blocks`。

`switches` 的唯一来源是：

```python
manifest_switches(script, vars(namespace), os.environ)
validate_manifest_switches(switches, entry=script)  # 非空即 raise
```

因此"manifest 说 true、入口设不了"不再可能：生成值来自入口真实解析结果，未登记键与"声称打开但入口设不了"的开关都会被拒。离线生成/校验：

```bash
uv run python scripts/build_arm_manifest.py --entry ingest --check
uv run python scripts/build_arm_manifest.py --entry ingest --arm arm1-fixed --out-dir var/arms-20261202
```

### 3.4 远程只执行

远程机器不写代码。流程固定为 **本地 commit → bundle → sync → 远程执行**：

```bash
uv run python scripts/bundle_remote.py make          # 仅从 HEAD 打包；tracked tree 有改动即拒绝
uv run python scripts/bundle_remote.py verify var/bundles/player-library-<sha>.tar.gz
uv run python scripts/bundle_remote.py sync var/bundles/player-library-<sha>.tar.gz \
    --remote <user@host>:/root/autodl-tmp/bundles
```

远程核对 sha256 后解包到全新目录，用 `--arm <name>` 启动；臂文件、manifest、switches 都随 bundle 到达。回传产物引用前先查 [non-reproducible-artifacts.md](non-reproducible-artifacts.md)。
