# 每场队服学习与段级角色/队别准入（2026-11-29）

本页记录“每场比赛单独学队服、角色与队别分开判、可信证据接入归档”的实现、默认开关、证据与限制。所有结论来自真实视频推理，不读取人工标注。

## 1. 问题

- 旧入口 `run_real_batches.load_clip` 只给匹配器几何与号码，未登记段级角色/队别；`classify_team_from_crop` 又固定识别 LAL/MIN 两种颜色，不能推广到其他比赛。
- 同号优惠在队别未知时仍可能生效；跨队同号、球员与裁判混档缺少统一拦截。
- 整场如果两队样本都挤进一个颜色中心，旧方法仍会输出高置信单队标签。

## 2. 模型（`app/features/jersey_team.py`）

- **输入只取原片质量较好的球员上身与短裤区域**：`extract_garment_observation` 去掉底部记分牌后，取躯干 `[0.15,0.50]h × [0.22,0.78]w` 与短裤 `[0.55,0.75]h × [0.24,0.76]w`，用 YCrCb 肤色掩码剔除皮肤，要求躯干衣物覆盖率 ≥0.30、短裤 ≥0.18。
- **颜色 + 纹理 + 衣服区域**：躯干/短裤各取 Lab 中位色，叠加衣物区域的梯度能量与列标准差作为纹理；不包含任何球队固定色相先验。
- **两支相对标签**：首次拟合用确定性最远点初始化的二均值，按质心字典序固定 `TEAM_A/TEAM_B`；后续批次只更新原型，不交换标签。
- **每队多原型**：队内最远点分裂 + 支撑数/类内散度收益剪枝，最多 3 个原型，容纳正反面、主客场与光照变化。
- **失效检测**：最少 8 个干净样本；单簇占比 <12%、类间距离 <28（缩放空间）或新增样本 15% 以上无法解释时标记 `collapsed`，可靠性压到 ≤0.30。

## 3. 段级判定（角色与队别分开）

- 先按每个时点判 `player / referee / unknown_role`； referee ≥55% 判裁判，player ≥55% 判球员。
- 裁判≥2 且球员≥2（各占 ≥28%）判 `role_conflict`，整段 `unknown_role` 并标记 `needs_resplit`。
- 只有 `player` 段才判队。每个时点对两队取最近原型距离，要求最近距离 ≤ `accept_radius` 且两队差距 ≥ `min_margin` 才投票；队内两队票都 ≥2 且少数派 ≥25% 判 `team_conflict`，同样 `needs_resplit`，不做多数投票。
- 获胜队需票数 ≥2（短段 ≥1）且占已决票 ≥66%，置信度再乘原型可靠性；低于 0.55 记为 `unknown`。

## 4. 接入归档路径

- **`run_real_batches.run_inference_batches`（默认开启，`--no-role-team-admission` 可关）**：
  - `load_clip(collect_semantics=True)` 在选帧时同步产出每个段的角色票与衣物描述子，写入 `input-<clip>.json` 的 `segment_semantics`；
  - 每个批次先用本批球员样本更新队服模型，再对**全部已见段**重新判队：旧段队别变化写入 `reviewed_previous_teams`，更新后的标签随本批 revision 写入 `dual_stream_segment_metadata`，最终 `reconcile_canonical_revision` 用最新标签重算，实现“模型更新后复核先前归档”；
  - 只把 `player` 且队别置信 ≥0.55 的标签登记给匹配器；`unknown` 不登记。`needs_resplit` 段登记为待定（与过渡段同一隔离通道），不强行归档；
  - 匹配器启用 `require_team_for_jersey_discount=True`：同号优惠必须有查询段与至少两个档案段各自时间稳定且同队；队别未知不享受优惠；
  - 模型塌缩时清空所有队别登记、可靠性降到 ≤0.25，仅保留角色，号码优惠自然失效，避免把 `TEAM_A 0.99` 当强证据；
  - 模型快照写 `team-model.json` 并落库 `dual_stream_match_team_model`（迁移 016，按 revision 不可变）。
- **`scripts/rebuild_and_audit_full_162.py`**：162 片段重放改为同一套每场模型、塌缩检测和同队优惠要求。
- **短轨拼接/重复长轨抑制**：三处写死的 `LAL/MIN` 队别判断改为 `_team_model_conflict`（模型不可用时不做队别否决），角色冲突仍直接拒绝。
- **深色队阈值**：`IncrementalMatcher.low_luminance_teams` 只由每场模型躯干亮度给出（`MatchTeamModel.low_luminance_labels()` / `low_luminance_team_labels()`）；未提供模型时为空集，即“无暗队特例”，不再有任何俱乐部字面量兜底。`numbered_recovery`、canonical 补扫与冻结库复放共用同一集合，准入 ledger（`team-admission-<clip>.json`）与 `real-run-summary.json` 记录实际传入的标签。
- **旧俱乐部分类器下线**：`classify_team_from_crop` / `classify_role_and_team_from_crops` / `extract_segment_role_and_team` 仅保留在 `scripts/legacy_lal_min_role_team.py` 供历史评测脚本使用；`run_real_batches.py` 不再导入它们，`app/**/*.py` 不得出现任何俱乐部名称（`tests/test_no_club_literals.py` 扫描字符串与注释、零豁免）。
- **裁判档保护**：登记了角色后，裁判档案不再接收 `unknown_role` 查询段（`role_conflict`），修掉“unknown 渗入裁判档”的泄漏路径。

## 5. 验证

- 新增 `tests/test_jersey_team_model.py`（8 项）与 `tests/test_team_admission_wiring.py`（5 项）：无颜色先验分队、单队多原型、塌缩识别、整场单标签塌缩、队色/角色冲突送切分、批次更新标签稳定、深色队标签、跨队/裁判硬拦截、队别未知无同号优惠、模型 SQLite 往返、准入轮登记与待定。
- 全仓 `uv run pytest tests/ --ignore=tests/audit -q`：1,358 passed、12 skipped；唯一失败 `tests/test_score_anchor_calibration.py` 属于工作树中未跟踪的 OCR 校准改动，与本轮无关。
- 远程 RTX 4090 D、EBQwen BF16 + ViT-768，最小两片段（20、3）真实链路：48 段、11 档、19 段归人、0 同帧物理冲突、0 跨队档案；队服模型 481 个干净样本、`TEAM_A` 深色（Lab≈46,138,122，293 样本，3 原型）、`TEAM_B` 亮金（Lab≈179,133,196，188 样本，3 原型），类间距离 111.0、可靠性 1.0、未塌缩；同号 28 在 `TEAM_A` 与 `TEAM_B` 各自保留独立档案，未被同号优惠合并。产物留痕：远程 `/root/autodl-tmp/team-model-min-run/`，本地 `var/team-jersey-admission/run-20261129-team-model-min/`。

## 6. 限制

- 只用两片段做冒烟，不构成覆盖率/纯度验收；test10 业务评分仍需预测冻结后由独立防火墙执行。
- 单段内两人重叠但颜色相近时，队别票可能一致，仍依赖切分与号码时序；本轮只把冲突段送待定，没有自动重切。
- 队服模型依赖衣物区域可见；遮挡严重、只露头肩的切片会被丢弃，可能造成某队样本暂时不足而进入 `collapsed`，后续批次可恢复。
