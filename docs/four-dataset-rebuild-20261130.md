# 四数据集全量复跑（2026-11-30）

## 结论

远程项目原先不是最新代码：`jersey_team.py` 和 `run_real_batches.py` 落后本地，`scripts/score_anchor_calibration.py` 缺失。已按本地工作树同步，关键代码哈希与本地一致。

本轮不是只跑五场 MuPNIT，而是按四套输入分别重建：

| 数据集 | 状态 | 片段 | 段数 | 非空档案 | 归人段 | 归人/段 |
|---|---|---:|---:|---:|---:|---:|
| test10 | 完成 | 10 | 321 | 25 | 173 | 53.89% |
| LAL-MIN 162 | 完成 | 162 | 6231 | 24 | 2103 | 33.75% |
| OKC-DEN 224 | **未完成：缺 144 个视频** | 224 | — | — | — | — |
| MuPNIT 五场 | 完成 | 126 | 3153 | 75 | 1181 | 37.46% |

同口径旧基线：

| 数据集 | 段数 | 非空档案 | 归人段 | 归人/段 |
|---|---:|---:|---:|---:|
| test10 | 311 | 22 | 196 | 63.02% |
| LAL-MIN 162 | 6020 | 34 | 1827 | 30.35% |
| OKC-DEN 224 | 5525 | 35 | 2600 | 47.06% |
| MuPNIT 五场 | 2873 | 66 | 1140 | 39.68% |

## 变化解读

- **LAL 是明显正向**：归人段 1827→2103（+15.1%），归人率 30.35%→33.75%（+3.4pp），非空档案 34→24。档案变少不一定是坏事，但这批没有做混人复核，不能把“少 10 档”直接解释为合并正确。
- **MuPNIT 五场基本收回上一轮的部分覆盖损失**：归人段 1140→1181（+3.6%），但段数 2873→3153（+9.7%），非空档案 66→75（+13.6%），归人率反而 39.68%→37.46%（-2.2pp）。更准确的说法是“归人段增加、碎档也增加”，不是覆盖率整体改善。
- **test10 回退**：归人段 196→173（-11.7%），归人率 63.02%→53.89%（-9.1pp），非空档案 22→25。非球员硬门禁和递归切分在这 10 段上偏 precision-first，牺牲了覆盖。
- **GTA 递归确实在切**：LAL 追加 120 个切点、延期 201 条；MuPNIT 追加 176 个切点、延期 99 条；test10 追加 8 个切点、延期 15 条。`same_identity` 在三套里都只剩 1 条，说明 `same_number` 的“一票保持”已基本不再吞掉边界。

## 代码与测试

- 本地全量：`1367 passed, 17 skipped`，`ruff check` 与 `ruff format --check` 全绿。
- 首次全量测试暴露 `tests/test_score_anchor_calibration.py` 失败：`coverage/precision` 把负样本算进了分母。已修 `scripts/score_anchor_calibration.py` 的指标分母，测试恢复。
- 远程 G2（`0021800938`）Phase A 首次失败是 `merge_and_freeze.py` 的 `PRAGMA integrity_check` 拿 `sqlite3.Row` 和 tuple 比较，已修为取 `[0]`；重跑后冻结成功。

## OKC 阻塞

`var/pl-nba-okc-den/run-20261126T091312Z` 里 `track` 有 224 个片段，但 `video` 只剩 80 个 mp4，缺 144 个；7 个 shard 全部在 `ingest_lal_min_162` 报 `missing input video`。旧 224 片段的 `gallery-recovered` 还在，但不能用它冒充新代码结果。要跑完整 OKC，需要先把 144 个视频补回同一路径。

## 产物

- 本地汇总：`var/four-bench-20261130T143500Z/summary.json`
- 本地日志：同目录 `scheduler.log`、`scheduler-errors.json`、`test10-retry.log`、`lal_min-phase-a.log`
- 远端完整图库：`/root/autodl-tmp/player-library/var/four-bench-20261130T143500Z/galleries/`
- 远端运行目录：`/dev/shm/four-bench-20261130T143500Z`（重启即失，图库已复制到上面的磁盘路径）

## 限制

- 以上是**机器覆盖指标**，不是纯度/混人率；没有重跑人工视觉复核。
- test10 没有做 70 分母的官方评分；LAL/OKC 的面板分数也没有重算。
- OKC 数据不完整，不能给四套齐平的结论。
