# PARSeq FP16/FP32 精度对齐（2026-11-28）

修复计划第 4 项的前置问题：生产用 CUDA FP16 推理，所有离线数字必须先证明不是精度损失造成的。
本页记录同一 checkpoint、同一冻结切片在 FP32 与 FP16 下的逐图与逐轨差异。

运行目录：`var/parseq-precision-parity/run-20261128T171435Z/`。只读切片，不写库、不读标签。

## 方法

- checkpoint：`models/parseq_basketball_digits.pt`，本地与远端 SHA-256 前 16 位一致 `ff095cafe6cfa6a7`。
- 切片：LAL–MIN 与 OKC–DEN 冻结证据目录，确定性抽 1,200 条轨迹（交错 8 分片），实际命中 1,101 轨、
  23,176 张（每轨 8–12 张，与生产采样一致）。
- 两次推理只改精度（`use_fp16=False/True`），预处理、质量门、ROI 裁剪完全一致；随后用生产默认
  （支持 2 帧、置信度 0.78、票差 0.15）聚合到轨迹。

## 结果

| 指标 | 数值 |
| --- | --- |
| 轨迹 / 切片 | 1,101 / 23,176 |
| 逐图号码不一致 | 13（0.056%） |
| 其中 FP32 有号、FP16 无号 | 6 |
| 其中 FP32 无号、FP16 有号 | 7 |
| 两侧都无号（不可读） | 15,009（64.8%） |
| raw_text 不一致 | 40（0.17%） |
| 置信度平均绝对差 | 0.00047 |
| 置信度最大绝对差 | 0.743 |
| **轨迹级号码翻转** | **1 / 1,101（0.09%）** |

唯一翻转：clip 7 track 14，FP32 判 `None`（最高候选 0.9137），FP16 判 `0`（0.9136）。

机制很集中：13 张逐图不一致全部发生在 `min_ocr_confidence = 0.70` 门限两侧（如 FP32 0.7013 过、
FP16 0.7000 不过），模型给出的号码与 `raw_text` 相同，差别只在过不过门。也就是说 **FP16/FP32 的
置信度差约 1e-3–2e-3，只在阈值附近才改变决策**。

## 可重复性（运行级噪声）

"差异是精度造成的"需要先排除"差异是随机跑出来的"。分片 3（138 轨 / 2,644 张）原始跑完后，
在同一台机器、同一 GPU 上顺序重跑两次（`rep3-a.json`、`rep3-b.json`），与原始 `parity-shard-3.json`
做严格比较：

```
a == original: True   b == original: True   a == b: True
exact floats identical: True
```

三次输出的每次汇总值（含 `confidence_max_abs_delta = 0.7014015316963196` 这类长浮点）逐位相同。
即该负载在本机 cuDNN 下本次运行级噪声为 0，上面的 13 张逐图差异 / 1 条轨迹翻转可归因于精度，
不是抽样抖动。

这不等于"任意环境逐位一致"：换 GPU 架构、换 cuDNN 版本、改 batch size 后要重新复核，
也不能把单次 run 的 confidence 当金标准做 `==` 断言（回归比较一律用容差）。

## 结论

1. 轨迹级漂移 0.09%、逐图 0.056%，离线 FP32 结果可以代表生产 FP16 的决策。
2. **任何阈值不能设在 0.70 ± 0.01 之内**；命名阈值校准（第 4 项剩余工作）要留 ≥0.02 的余量，否则
   数字会被精度噪声左右。
3. 迁移到其他 GPU 架构时同样要复核这一条，尤其是置信度门与 0 号特例（clip 7 的翻转正是 0 号）。

## 限制

- 抽样覆盖 LAL/OKC 两场冻结切片，不是全部 162 片段。按 Clopper-Pearson 精确区间：轨迹翻转 1/1,101 的
  95% 上界为 0.43%，逐图不一致 13/23,176 的 95% 上界为 0.09%。
- `0` 号在聚合里走特例分支（最低支持帧/置信度不同），该轨道的翻转需要单独看真值，不能当"精度问题"处理。
- 本轮不涉及 ViT 特征侧，仅 OCR。

## 复现

```
# 8 分片并发（远端）
for i in 0 1 2 3 4 5 6 7; do
  PYTHONPATH=. python scripts/parseq_precision_parity.py \
    --crops-root <evidence>/crops --crops-root <evidence2>/crops \
    --weights models/parseq_basketball_digits.pt \
    --max-tracks 1200 --shard-index $i --shard-count 8 \
    --out parity-shard-$i.json &
done
# 本地合并：var/parseq-precision-parity/run-20261128T171435Z/shards/*.json → parity-merged.json
```
