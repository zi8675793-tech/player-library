# R3 严格准入阀门：生产落地与单变量真实重放（2026-11-29）

先于重放写入。上游依据：`docs/r3-shadow-scan-20261129.md`（30 片段阴影扫描）。

## 改动内容（唯一变量）

新增**默认关闭**的轨迹级准入规则 R3-strict：同一轨迹的强 OCR 时间线（conf ≥ 0.85）中，两个**非易混字形**号码各出现 ≥ 2 次且交替 ≥ 2 次 → 整轨判待定（不生成段、不入图库），写入 `skipped_tracks`（reason `oscillating_identity_deferred`）与 `oscillation_deferred_tracks` 审计账本。

- 判据实现：`app/features/track_integrity.py`（`detect_identity_oscillation`，与阴影扫描器 `r3_verdict` 同语义：最优对按切换数选，glyph 排除作用于最优对）。
- 读数来源：生产切点检测的稠密采样切片（每桶 top-3 质量），OCR 缓存已预热，零额外模型计算。
- 入口：`run_real_batches.py --defer-identity-oscillation`、`scripts/ingest_lal_min_162.py --defer-identity-oscillation`；配置记录仅在开启时写入 run-config（关闭时产物字节不变）。
- 与扫描口径的差异（须如实报告）：扫描用均匀 41 样本/轨；生产用稠密桶采样，读数集合不同，触发集合允许不同——这正是本重放要量的。

## 可证伪假设

H1：在 7 个真实片段（阳性 5：60/74/72/114/22；阴性 2：123/106）上，开启阀门后被延期轨迹数 ≤ 阴影扫描严格臂预测（4 条非 glyph 触发：74 t4、72 t13、114 t7、22 t9；60 t4 为 glyph 对应被排除），且阴性片段 0 延期。若生产稠密采样触发远超预测（> 8 条）或阴性片段出现延期，假设证伪，撤回改动。

H0（保护装置）：关闭阀门时，7 个片段的 `input-<clip>.json` 与冻结 manifest（`var/parseq-acceptance/run-20261127T153340Z/remote/lal_manifests/`）语义一致（segments、track_splits、derived_crops 路径与指纹逐项相同）。任何差异 = 装置漂移，实验作废。

## 指标

- 主指标：开/关两臂的段数、观测数差；每条延期轨的号码对、切换数、采样帧证据。
- 保护指标：关闭臂与冻结 manifest 逐项一致；阴性片段两臂完全一致；开启臂除被延期轨外其余轨的段与切片指纹不变。
- 代价口径：被延期轨观测数 / 该 7 片段全部合格轨观测数（对照阴影扫描严格臂 1.66%、去 glyph 1.15%）。

## 停止条件

- 关闭臂与冻结不一致 → 停，先修装置。
- 阴性片段出现延期，或阳性片段延期轨与扫描证据完全对不上（号码对不同）→ 停，判据在稠密采样下不稳定，撤回。
- 本实验**不评身份正确率**（无冻结评分协议覆盖此 7 片段子集）；正确率影响留给后续面板/盲抽重放，不得以本实验宣称收益。

## 运行

远程 `autodl-gpu`，串行两臂（避免 CPU 图计算抢核），`OMP_NUM_THREADS=8`：

```
scripts/ingest_lal_min_162.py --data /root/autodl-tmp/data_lal_min \
  --videos /root/autodl-tmp/data/20250501_LAL_MIN \
  --out /root/autodl-tmp/pl-batch/r3-admission-{off,on} --device cuda \
  --clips 60 74 72 114 22 123 106 [--defer-identity-oscillation]
```

产物回拉至 `var/r3-admission-replay/run-<timestamp>/`。推理零标签：只读 tracks.jsonl 与视频。

## 已完成的验证

- `tests/test_track_integrity.py` 11 项（机制 9 + load_clip 集成 2：默认关不变、开启延期并留审计）。
- 全仓 pytest 1,313 passed / 17 skipped；ruff check/format 通过。
