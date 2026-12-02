# GSW–HOU 十片段独立试跑

> 状态：evidence｜日期：2026-12-02｜远程六项预检 PASS，顺序摄入中；后台回传已启动，效果未验收。

## 输入与固定配置

源目录为本机 `~/Downloads/20250429_GSW_HOU/`，共 195 个视频。只依据文件中的主客队、事件类型、时间顺序及原视频画面取样，不读取身份标签。片段清单、原文件名、SHA-256、帧率、分辨率与帧数冻结在 `var/gswhou-pilot/run-20261202T204747Z/selection.json`。

| 文件标签 | 片段 | 类型 |
|---|---|---|
| away / white | 1、37、110、148、178 | 两分进攻、三分进攻、罚球、暂停、进攻失败 |
| home / black | 2、62、104、138、179 | 三分进攻、罚球、两分进攻、造犯规、三分进攻 |

合计 10 段、141 秒、8,460 帧，323,743,169 字节。两队各半是文件的事件侧标签分层，不是人工球员身份标签。

`configs/arms/gswhou-arm1-fixed.yaml` 与 `arm1-fixed` 的 `entries`、`env`、`profile` 完全一致，只替换本场 clips、名称和实验说明。`arm-l2g-baseline` 不在当前仓库的可用臂中，不把它当作别名。默认值仍以 [current-defaults.md](current-defaults.md) 为准。

## 执行与审计

1. 视频原样上传到独立目录 `/root/autodl-tmp/data/20250429_GSW_HOU/`，上传后逐文件核对 SHA-256。
2. 使用上游 `basket_cut` commit `a7fb52ffbd92b22c2dc5d02f4e8376ca5c6b6880` 的原生 `cli.tracking` 与 MOTIP SportsMOT 导出完整逐帧轨迹，不打开人工标签。保留上游命令、配置、权重指纹和日志。
3. 本地测试、commit、bundle 后远程解包执行；执行树过六项 preflight，再通过 `run_with_preflight` 启动。远程已有作业不修改、不终止。数据盘准备时余量低于硬门，故执行目录放在 `/dev/shm/gswhou-pilot/var/run-20261202T204747Z/`，结束前回传并归档到持久目录；不降低磁盘阈值。
4. `EBQWEN_BATCH_LIMIT=1`、`PLAYER_LIBRARY_APPEARANCE_BATCH=1`。10 段在**同一原生摄入进程**按数字顺序处理，跨 clip 队服模型连续更新，不用每 clip 冷启动的 worker。
5. 摄入只生成 `machine-evidence.sqlite3`。随后用 `scripts.eval_lal_min_162_task4 --phase-a-only --match-id 20250429_GSW_HOU --adaptive-palette --allow-orphan-crops` 建立全体 10 段的统一图库并冻结产物；不启动旧比赛的 Phase B。
6. preflight 要求 drift 资产。用原始轨迹的确定性最长轨生成原生 SAMURAI 短边界窗证据并单独留痕；本次不设置 `PLAYER_LIBRARY_SEGMENT_TRIM_SCORES`，不把局部 drift 说成全轨覆盖，不启用额外修剪实验。

正确模块入口（远程 Python 3.10 使用仓库 shim）：

```bash
python run_py310_module.py scripts.ingest_lal_min_162 \
  --arm gswhou-arm1-fixed --data "$DATA" --videos "$DATA" \
  --match-id 20250429_GSW_HOU --out "$RUN/evidence" --device cuda \
  --weights-path /root/autodl-tmp/player-library/models/model.pth.tar-60 \
  --ocr-weights-path /root/autodl-tmp/models/EBQwen2.5-VL-3B
python run_py310_module.py scripts.eval_lal_min_162_task4 \
  --match-id 20250429_GSW_HOU --source-run "$RUN/evidence" \
  --out-dir "$RUN/gallery" --phase-a-only --adaptive-palette --allow-orphan-crops
python run_py310_module.py show_gallery \
  --database "$RUN/gallery/player-library.sqlite3" --match-id 20250429_GSW_HOU
```

第一条摄入命令须由同目录的 `scripts.run_with_preflight` 包装，完整调用与 preflight 回执存入运行目录。查看器兼容旧目录位置参数，单比赛自动选中；多比赛必须显式选 ID。查看使用只读连接，不迁移、不改变冻结数据库；三态统计读取实际 `decision.outcome`。

## 无人值守回传

用户要求在一小时后自动拉回。`scripts/run_gswhou_pilot_remote.sh` 顺序调用原生预检、摄入、统一图库构建和查看器，各阶段归档；失败也归档并留下 `stage.txt=failed`。`scripts/gswhou_auto_pull.py` 由本机 LaunchAgent 启动，聊天结束后仍执行：每两分钟尝试回传，完成后先校验冻结文件指纹、SQLite integrity/FK，再保留一小时末的补拉。未完成的数据库不直接同步为正式产物，而是使用 SQLite 在线备份单独留在 `checkpoints/`。本机须开机联网。

回传入口为 `var/gswhou-pilot/run-20261202T204747Z/returned/`（实际存放在本机 `~/.local/share/gswhou-pilot/run-20261202T204747Z/`，避免后台解释器在 Documents 的虚拟环境启动阻塞），状态为 `auto-pull-status.json`，成功凭证为 `return-verification.json`，交接为 `handoff.txt`。没有成功凭证时不得把半成品当作完整图库。无需 GPT 继续轮询。

## 交付口径

本场没有独立身份真值，不报身份准确率或目标可见时长覆盖。交付保留机器归人覆盖、档案数、物理/号码冲突、固定抽样画面复核与未复核范围；局部抽样无法证明整个图库纯净。最终数字、完整 commit、测试结果、回传清单与续跑入口以运行目录的 `handoff.txt` 及本页追加记录为准。

## 已验证交接

远程推理 bundle commit `0349990a6e057b2ce370f954e40d46c5bbe9e007`，10/10 跟踪完成，视频指纹核对、六项 preflight 全 PASS。单进程原生摄入已启动，尚未产出完整图库。针对测试 **94 passed**，ruff、默认值校验、文档链接和远程脚本语法校验通过。回传进程由本机独立 LaunchAgent 启动，2026-12-02 21:02:08 UTC 起运行一小时；首次自动取回 preflight 和一致性 SQLite 在线备份已实测成功。未完成的效果不计入当前基准。
