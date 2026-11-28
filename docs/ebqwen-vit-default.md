# 默认球员建档模型 EBQwen BF16＋ViT-768

2026-11-28。真实视频建档、分批摄入和从头运行评测的入口默认使用 **EBQwen2.5-VL-3B BF16** 读取球衣号码，使用 **SRITrack DINOv3 ViT-B/16** 提取 768 维外观特征。复评既有冻结图库时直接读取对应预测。旧对照可显式传 `--appearance-backend vit --ocr-backend parseq` 或 `--ocr-backend easyocr`。历史号码和身份成绩只归属于当时的组合。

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
uv run python run_real_batches.py --device cuda
```

## 当前验证和质量口径

适配沿用画质、记分牌遮挡、球衣躯干裁剪及轨迹投票。解码只接收完整输出的 0 至 99，拒绝不可读、非纯数字或尚未结束的输出。现有号码契约用整数，`00` 保留为待定以免写成 `0`。每个号码需至少三个支持帧。初始门槛为单帧 0.85、轨迹平均 0.90。它们基于生成序列分数，是未校准的启动配置，不能当作读对概率。原有距离、margin 和同号建档规则随已有匹配配置运行。

本机跑了真实 Transformers BF16 宿主路径，使用发布者的处理器、分词资源和小型随机权重，单张和批量均完成生成。正式 3B 权重的号码质量、吞吐和图库质量仍待 GPU 实测。先在同切片上与 PARSeq 比较正确、错号和待定，再用同一批机器轨迹重建图库，逐场比较混入、正确覆盖、碎档及最严重档。新增训练重叠核查后，再为 EBQwen 校准拒识、确认与命名门槛。四套冻结数据中的旧分数仍可作为回归比较，后续继续使用同样的预测冻结与独立评分流程。[已有改进计划](vit-parseq-remediation-plan-20261128.md) · [独立评分规则](evaluation-harness.md)
