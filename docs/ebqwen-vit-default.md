# EBQwen BF16＋ViT-768 后端

2026-11-28。按用户新指示，真实视频建档、分批摄入和从头运行评测的默认 OCR 切换为 EBQwen2.5-VL-3B BF16，外观继续使用 ViT-768。PARSeq 可通过 `--ocr-backend parseq` 显式选用。模型切换与质量放行分别判断：完整 test10 首次验证未通过：视觉复核口径虽达到 27 号 61/70、54.35 秒，但混入 30 号 20 次观测，15 号仅 30/48。四套回归及独立业务盲验尚待完成。[详细结果](ebqwen-pilot-20261128.md)

发布者用 BARD 和 E-BARD 微调模型，在多图球衣号码任务上报告 F1 0.7339（排除不可读 NaN）。本项目以单张躯干切片为独立输入，再用现有时序投票聚合，同一批可以并行读取多张切片。报告的 F1 不能作为此接法的单帧准确率或混人率。模型训练包含 2024–25 赛季 NBA 视频，本项目三个原有数据集要核对比赛重叠后才可用作独立验收。[模型卡和权重](https://huggingface.co/GabrieleGiudici/EBQwen2.5-VL-3B/tree/c6a93cbb325f9d20236f85bcaba7827a2808443e) · [发布者的 E-BARD 说明](https://github.com/GabrieleGiudic/E-BARD/)

## 在有 BF16 GPU 的机器上准备

使用项目的 Python 3.11 环境和与 GPU 驱动匹配的 PyTorch、TorchVision。单独安装 EBQwen 依赖，然后在项目根目录下载固定修订的安全张量权重、配置和分词资源。两个分片共约 7.51 GB，运行还需要容纳模型缓存、ViT 和中间张量。

```bash
uv pip install -r requirements-ebqwen.txt
.venv/bin/huggingface-cli download GabrieleGiudici/EBQwen2.5-VL-3B \
  --revision c6a93cbb325f9d20236f85bcaba7827a2808443e \
  --local-dir models/EBQwen2.5-VL-3B \
  --include 'model-*.safetensors' 'model.safetensors.index.json' \
  'config.json' 'generation_config.json' 'chat_template.json' 'preprocessor_config.json' \
  'tokenizer_config.json' 'vocab.json' 'merges.txt' 'added_tokens.json' 'special_tokens_map.json'
```

装好既有 ViT 权重 `models/model.pth.tar-60` 后运行真实片段的盲建档入口。模型在本机目录按 BF16 加载，两份 EBQwen 分片经过 SHA-256 核验。权重缺失或不匹配时停止并给出原因。换存放位置可用 `--ocr-weights-path` 指定目录，`--weights-path` 指定 ViT 文件。[模型加载与校验](../app/features/models/ebqwen.py)

```bash
uv run python run_real_batches.py --device cuda --appearance-backend vit --ocr-backend ebqwen
```

## 当前验证和质量口径

适配沿用画质、记分牌遮挡、球衣躯干裁剪及轨迹投票。解码只接收完整输出的 0 至 99，拒绝不可读、非纯数字或尚未结束的输出。现有号码契约用整数，`00` 保留为待定以免写成 `0`。每个号码需至少三个支持帧。

单帧和轨迹门槛不再直接比较生成序列分数，而是比较**校准后的 P(读对)**：按答案位数分组的 Platt 映射把原始分数转成概率，单帧门槛 0.90、轨迹平均门槛 0.90、支持帧 ≥3。该映射的拟合数据、外部验证、门槛扫描与限制见 [EBQwen 分数校准](ebqwen-score-calibration.md)。校准不能修复模型的多帧系统性混淆（如把 30 号读成 27 号），此类问题应在分段与身份准入层处理。原有距离、margin 和同号建档规则随已有匹配配置运行。

正式权重在远程通过 SHA-256 校验，也用真实切片完成了 BF16 试跑。此前四套建档和同切片对照未完成最终评分；本轮试验另行记录。历史基线以相应的冻结评分报告为准。[独立评分规则](evaluation-harness.md)
