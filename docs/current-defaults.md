# 当前默认值（自动生成）

> 状态：**active**｜**勿手改**。由 `scripts/generate_current_defaults.py` 从代码常量生成。
> 校验：`uv run python scripts/generate_current_defaults.py --check`（不一致时退出码 1）。
> 文档里任何与本文冲突的数字，以本文为准；本文与代码冲突，说明代码改了没重新生成。

---

## 1. 特征后端

| 参数 | 当前值 | 来源 |
|---|---|---|
| `外观后端` | `vit` | `app/features/backend_defaults.py` |
| `OCR 后端` | `ebqwen` | `app/features/backend_defaults.py` |
| `外观向量维度` | `768` | `app/features/appearance.py (ViTAppearanceExtractor)` |


## 2. 基础切分（`detect_change_points`）

| 参数 | 当前值 | 来源 |
|---|---|---|
| `_SAT_WIN_SHIFT` | 50 | `app/features/split.py` |
| `_SAT_LOC_SHIFT` | 50 | `app/features/split.py` |
| `_APPEARANCE_CROSS` | 0.44 | `app/features/split.py` |
| `_APPEARANCE_MARGIN` | 0.2 | `app/features/split.py` |
| `_APPEARANCE_STEP` | 0.34 | `app/features/split.py` |
| `_APPEARANCE_COMPACT` | 0.25 | `app/features/split.py` |
| `_OCR_STRONG_CONFIDENCE` | 0.8 | `app/features/split.py` |
| `_OCR_WINDOW` | 4 | `app/features/split.py` |
| `_OCR_SUPPORT` | 2 | `app/features/split.py` |
| `_GAP_MIN_FRAMES` | 30 | `app/features/split.py` |
| `_GAP_MIN_JUMP_DIST` | 80 | `app/features/split.py` |
| `_GAP_MIN_NORM_DIST` | 0.5 | `app/features/split.py` |
| `_GAP_MAX_IOU` | 0.15 | `app/features/split.py` |
| `_GAP_APPEARANCE_DIST` | 0.32 | `app/features/split.py` |
| `_GAP_SAT_DIFF` | 30 | `app/features/split.py` |


## 3. GTA 单轨换人切分

| 参数 | 当前值 | 来源 |
|---|---|---|
| `_DEFAULT_EPS` | 0.21 | `app/features/gta_split.py` |
| `_DEFAULT_MIN_SAMPLES` | 4 | `app/features/gta_split.py` |
| `_DEFAULT_MAX_CLUSTERS` | 3 | `app/features/gta_split.py` |
| `_DEFAULT_MIN_TRACK_SAMPLES` | 12 | `app/features/gta_split.py` |
| `_DEFAULT_MIN_SIDE_SAMPLES` | 3 | `app/features/gta_split.py` |
| `_DEFAULT_MIN_SIDE_SPAN` | 12 | `app/features/gta_split.py` |
| `_DEFAULT_MIN_SWITCH_SEPARATION` | 0.2 | `app/features/gta_split.py` |
| `_DEFAULT_REFINE_RADIUS` | 18 | `app/features/gta_split.py` |
| `_DEFAULT_MAX_REFINE_SAMPLES` | 16 | `app/features/gta_split.py` |
| `_DEFAULT_VERIFY_MIN_CROSS` | 0.26 | `app/features/gta_split.py` |
| `_DEFAULT_VERIFY_MIN_MARGIN` | 0.08 | `app/features/gta_split.py` |
| `_DEFAULT_VERIFY_MAX_INTRA` | 0.22 | `app/features/gta_split.py` |
| `_DEFAULT_OCR_CONF` | 0.8 | `app/features/gta_split.py` |
| `_DEFAULT_OCR_SUPPORT` | 2 | `app/features/gta_split.py` |
| `_DEFAULT_OCR_DOMINANCE` | 0.6 | `app/features/gta_split.py` |
| `_ASSIGN_MARGIN` | 0.04 | `app/features/gta_split.py` |
| `_ASSIGN_MAX_DISTANCE` | 0.35 | `app/features/gta_split.py` |


## 4. 匹配器类默认

| 参数 | 当前值 | 来源 |
|---|---|---|
| `distance_threshold` | 0.25 | `app/identity/matching.py` |
| `competitive_margin` | 0.04 | `app/identity/matching.py` |
| `min_quality` | 0.5 | `app/identity/matching.py` |
| `min_prototype_weight` | 0.1 | `app/identity/matching.py` |
| `max_prototypes` | 6 | `app/identity/matching.py` |
| `high_confidence_distance` | 0.18 | `app/identity/matching.py` |
| `high_confidence_margin` | 0.01 | `app/identity/matching.py` |
| `transition_segments` | None | `app/identity/matching.py` |
| `roles` | None | `app/identity/matching.py` |
| `teams` | None | `app/identity/matching.py` |
| `require_dual_witness` | False | `app/identity/matching.py` |
| `witness_min_gap_s` | 3 | `app/identity/matching.py` |
| `min_track_a_videos` | None | `app/identity/matching.py` |
| `jersey_discount_raw_cap` | 0.35 | `app/identity/matching.py` |
| `require_team_for_jersey_discount` | False | `app/identity/matching.py` |
| `low_luminance_teams` | None | `app/identity/matching.py` |
| `soft_jersey_veto` | False | `app/identity/matching.py` |
| `state_aware_team_rules` | False | `app/identity/matching.py` |
| `team_model` | None | `app/identity/matching.py` |
| `include_block_reasons` | False | `app/identity/matching.py` |


## 5. 唯一运行档案（canonical profile）

> 所有新跑批、ingest、评测、重建都只认这一份；`profile_sha256` 是它的指纹。

| 参数 | 当前值 | 来源 |
|---|---|---|
| `name` | `canonical-d` | `app/features/run_profile.py` |
| `version` | `2026-12-01` | `app/features/run_profile.py` |
| `appearance_backend` | `vit` | `app/features/run_profile.py` |
| `ocr_backend` | `ebqwen` | `app/features/run_profile.py` |
| `gta_split` | True | `app/features/run_profile.py` |
| `role_team_admission` | True | `app/features/run_profile.py` |
| `recover_short_overlaps` | True | `app/features/run_profile.py` |
| `distance_threshold` | 0.25 | `app/features/run_profile.py` |
| `competitive_margin` | 0.04 | `app/features/run_profile.py` |
| `min_quality` | 0.5 | `app/features/run_profile.py` |
| `min_prototype_weight` | 0.1 | `app/features/run_profile.py` |
| `max_prototypes` | 12 | `app/features/run_profile.py` |
| `high_confidence_distance` | 0.18 | `app/features/run_profile.py` |
| `high_confidence_margin` | 0.0005 | `app/features/run_profile.py` |
| `require_dual_witness` | True | `app/features/run_profile.py` |
| `witness_min_gap_s` | 3 | `app/features/run_profile.py` |
| `require_team_for_jersey_discount` | True | `app/features/run_profile.py` |
| `profile_sha256` | `08d1717df2b719f31d6ccdd514c7213584acc262a7a047724cbf90543c370136` | `app/features/run_profile.py` |
| `gta_split` | True | `run_real_batches.py` |
| `role_team_admission` | True | `run_real_batches.py` |


注意：类默认仍是 `max_prototypes=6`、`high_confidence_margin=0.01`、`require_dual_witness=False`，只用于显式构造 `IncrementalMatcher()` 的单元测试；**所有真实入口必须使用第 5 节的 canonical profile**，不得再各自覆盖。

## 6. L2 切换仲裁策略（`SwitchPolicy`）

> 切分/GTA/stitch 只产候选；只有 `SwitchArbiter` 能给出 accepted 切点或并轨。

| 参数 | 当前值 | 来源 |
|---|---|---|
| `name` | `l2-canonical` | `app/features/switch_arbiter.py` |
| `version` | `2026-12-02-number-evidence-hardening` | `app/features/switch_arbiter.py` |
| `min_split_score` | 1 | `app/features/switch_arbiter.py` |
| `min_merge_score` | 0.8 | `app/features/switch_arbiter.py` |
| `min_side_appearance_cosine` | 0.3 | `app/features/switch_arbiter.py` |
| `min_number_support` | 2 | `app/features/switch_arbiter.py` |
| `min_number_source` | 0.5 | `app/features/switch_arbiter.py` |
| `min_consistency_support` | 2 | `app/features/switch_arbiter.py` |
| `prefer_consistency_split` | False | `app/features/switch_arbiter.py` |
| `min_side_semantic_support` | 2 | `app/features/switch_arbiter.py` |
| `min_side_number_support` | 3 | `app/features/switch_arbiter.py` |
| `consistency_min_conflict_frames` | 2 | `app/features/switch_arbiter.py` |
| `consistency_min_conflict_fraction` | 0.3 | `app/features/switch_arbiter.py` |
| `consistency_drift_threshold` | 0.75 | `app/features/switch_arbiter.py` |
| `consistency_max_team_distance` | 0.5 | `app/features/switch_arbiter.py` |
| `consistency_min_number_confidence` | 0.8 | `app/features/switch_arbiter.py` |
| `consistency_min_dominant_support` | 2 | `app/features/switch_arbiter.py` |
| `min_cut_spacing_frames` | 200 | `app/features/switch_arbiter.py` |
| `physical_teleport_max_gap_frames` | 2 | `app/features/switch_arbiter.py` |
| `physical_teleport_min_distance_px` | 240 | `app/features/switch_arbiter.py` |
| `physical_teleport_max_distance_px` | 420 | `app/features/switch_arbiter.py` |
| `physical_gap_min_frames` | 30 | `app/features/switch_arbiter.py` |
| `physical_gap_max_frames` | 60 | `app/features/switch_arbiter.py` |
| `physical_gap_min_distance_px` | 180 | `app/features/switch_arbiter.py` |
| `physical_gap_max_distance_px` | 300 | `app/features/switch_arbiter.py` |
| `physical_max_iou` | 0.05 | `app/features/switch_arbiter.py` |
| `witness_min_gap_s` | 3 | `app/features/switch_arbiter.py` |
| `allow_appearance_only_split` | False | `app/features/switch_arbiter.py` |
| `allow_stitch_without_team` | False | `app/features/switch_arbiter.py` |
| `policy_sha256` | `a05752500459b5ed24f89076ec1dd2e1d9e9916cca868dde0e45e42d86bfdf4c` | `app/features/switch_arbiter.py` |


## 7. 存储

| 参数 | 当前值 | 来源 |
|---|---|---|
| `迁移文件数` | `17` | `app/storage/migrations` |
| `最新迁移` | `017_segment_evidence.sql` | `app/storage/migrations` |


## 8. 尚未常量化（技术债）

以下阈值仍内联在函数体里，无法自动生成，修改时必须同步本文件并升版：

- `app/features/role_team.py`：角色/队别判定的躯干与下肢比例、饱和度、条纹分、`0.42` 可见度、`38.0` 队色距离、`6.0` margin。
- `app/features/jersey_team.py`：队服模型的 `accept_radius` / `min_margin` 由每场学习得到，不是常量；`detect_corpus_team_collapse` 的 20 / 10% / 90%。
- `app/identity/matching.py`：`matching.py:1995-2115` 的特例阈值（0.025 / 0.045 / 0.012 / 0.11 / 0.06）仍为内联常量，决策层 P4 会统一下线。
- `app/identity/consolidation.py`：合并 margin 仍为内联常量，P5 会改为执行全局解。
