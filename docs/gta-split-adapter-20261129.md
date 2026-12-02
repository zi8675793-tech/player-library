# GTA 单轨换人检测接入（已校准，默认开启）

2026-11-29。范围：把 GTA 的单轨换人检测适配到 `run_real_batches.load_clip` 的建档入口，
按“发现疑点 → 补看定位 → 隔离不确定画面 → 分别核验两侧 → 控制后续归档与再合并”实现。
阈值在五场 MuPNIT 已复核数据上扫过，`--gta-split` 现为**默认开启**，可用
`--no-gta-split` 关闭。

校准过程、样本和逐场结果见 `docs/gta-split-calibration-20261129.md`。

## 接入位置

- 新模块：`app/features/gta_split.py`（移植 GTA `refine_tracklets.py::detect_id_switch`
  的“单轨逐框嵌入 + 余弦 DBSCAN”疑点检测，MIT，见 `third_party/gta-link/`）。
- 入口：`run_real_batches.load_clip(..., gta_split=True)`，在现有
  `detect_track_change_points` 之后、`_refine_wide_transitions` 之前运行。
- 对**全部长轨**（跨度 ≥60 帧）运行；原切分器的切点全部保留，GTA 只追加与已有
  切点不重叠（起止各 ±24 帧外）的 `verified_*` 切点。
- 原切分器已切的轨，GTA 的 `deferred_*` 只记账不改变切分；原本无切点的轨才整轨延期。
  这样尾帧误切（如 `66/5` 在 288 帧的 teleport 切）不会挡住前段真实换人的补切。
- CLI：`--gta-split/--no-gta-split`，默认开启。`real-run-config.json` 记录参数与
  `calibrated: true`。

## 五阶段

1. **发现疑点**：单轨检测切片逐框提 ViT/OSNet 嵌入，余弦 DBSCAN
   （校准后 `eps=0.21`、`min_samples=4`、最多 3 簇）。只保留最大的簇作为两侧候选，
   小簇与 DBSCAN 噪声保持待定。
2. **补看定位**：在疑似边界 ±18 帧内从原始视频补解最多 16 帧，逐帧算嵌入并按到两侧
   质心的距离重新分侧；不采用上游“噪声强制归最近簇”。
3. **隔离不确定画面**：距两侧质心都不够近（margin < 0.04 或距离 > 0.35）的采样保持
   `uncertain`；边界区间作为 transition buffer 输出，`split_track_observations`
   会把区间内观测单独成段。
4. **分别核验两侧**：每侧独立计算外观内聚/跨侧分离，以及强 OCR 共识
   （conf ≥ 0.80、单号 ≥2 次、占该侧强读 ≥60%）。判据：
   - 两侧强号不同 → `verified_ocr`；
   - 两侧强号相同且两侧强读各 ≥3、外观仍内聚（d_cross < 0.26×0.75）→
     `same_identity`，整轨不切；同号不再是一票保持，同号但外观明显分离时按
     `verified_appearance` 切；
   - 无号但外观分离通过（校准后 d_cross ≥ 0.26、margin ≥ 0.08、内聚 ≤ 0.22）
     → `verified_appearance`；
   - 都不满足 → `deferred_ambiguous`。
5. **控制归档与再合并**：只有 `verified_*` 生成 `ChangePoint`。单次切换先切，再对
   两侧递归复查；一条轨有多次换人时，先按时间 run 的最强边界二分，再分别递归，
   不再整轨 `deferred_oscillation`。只有递归也找不到可用边界的轨才延期。原本没有
   切点的轨在 `deferred_*` 时整轨延期、不建档，并在 `skipped_tracks` 留痕；已有切点
   的轨只记账。切分后的 transition 段已被现有 `SpatioTemporalConstraintEngine`
   转成 `transition_split_exclusion` cannot-link，两侧不能在同一图库档案里重新合并。

## 校准结论（2026-11-29）

- 数据：五场 MuPNIT（0021600457 / 0021800938 / 0022100735 / 0042100404 / 0042200115）
  已冻结视觉复核中的 16 个轨内换人段 + 51 个 `not_seen` 干净段参与扫描；另 1 段
  经条带目视补判为真换人。
- 选点：`eps=0.21`、`min_samples=4`、`verify_min_cross=0.26`、`margin=0.08`。
  `eps 0.20–0.215` 是平台，结果一致，选 0.21 避免贴边。
- 结果：**6 个真换人段被切出，0 个干净段被误切，0 个干净段被延期**（干净段 FPR 0）。
- 捕获的是外观/角色明显变化的轨内切换（白 17→11、黄 14→青 25、青 10→黄 15、
  裁判 39→场边人员、黑 30→白 42、青 3→另一青衣）。漏掉的主要是同队同色且
  号码需 OCR 的切换、以及换人发生在段末 <20 帧、切出来也没有可用右侧的段；
  前者仍由原切分器的号码时序负责。
- 这组样本只用于机制阈值，不等于全量混人率；校准细节和限制见
  `docs/gta-split-calibration-20261129.md`。

## 验证

- 本地 `tests/test_gta_split.py`：12 项，覆盖 OCR 冲突切分、同号不再一票否决、
  多切换递归二分、无异常不触发、样本不足、显式关闭不变、默认开启生效、入口回摆
  递归切分；全绿。另加 `test_team_admission_wiring.py` 非球员隔离测试。
- 相关回归：`test_gta_split.py` 12 项 + `test_team_admission_wiring.py` 6 项
  + `test_jersey_team_model.py` + `test_track_integrity.py`
  + `test_role_and_team_constraints.py` = **61 passed**（2026-11-29 最终态）。
- 真实链路（远程 RTX 4090 D，ViT-768 + EBQwen BF16）：
  - clip 6 建档：28 段、4 档、0 物理冲突、integrity ok、Revision 1→2；该片段无换人，
    GTA 台账为空，未误切。
  - 正控 clip 66（G3）：轨 5 在 62–100 帧换人，原切分器只在 288 帧切尾；GTA 判
    `verified_appearance` 78–81 并追加，最终 0–78 / 79–80 transition / 81–288 /
    289–299，36 段、6 档、0 冲突、Revision 1→2，见
    `var/gta-split-smoke/positive-66-merge2/`。
  - 递归/门禁 smoke（2026-11-29）：G5 clip 106 与 clip 125 单片段各跑一次，
    integrity ok、0 物理冲突、Revision 1→2；clip 125 的
    `team-admission-125.json` 隔离 8 个非球员/角色冲突段，其中包含
    `125_11_153`（裁判）。

## 限制

- 校准样本 16 正 / 51 负，量小；G1、G2 没有通过支撑筛选的中段外观正控，逐场召回
  不均衡，不能外推为总体召回。
- 同队同色的强号码切换主要由原 OCR 时序负责；GTA 只补外观/角色变化的漏切。
- 递归切分依赖轨内采样密度；补看仍只围绕第一次疑似边界，子区间样本不足时会
  退回延期，不会强行切。
- 段末 <20 帧的换人不建议切：右侧过短会制造碎档，当前 `min_side_samples=3` 会主动放弃。
- 补看上限 16 帧、半径 18 帧；密集遮挡/长转播切换需要另设预算。
- 只处理单轨，不接 GTA connector，不改变跨轨合并。
- 段末 289–299 的 11 帧段来自原切分器的 teleport 切分，不是 GTA；碎尾合并属于短轨
  缝合策略，另案处理。
