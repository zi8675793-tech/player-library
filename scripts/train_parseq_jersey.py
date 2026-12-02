"""Fine-tune PARSeq on multi-source basketball jersey, SVHN, synthetic, and hard-negative data.

Runs on CUDA with AMP FP16, CosineAnnealingLR + linear warmup, permutation LM loss,
and early stopping. Tracks digit exact-match accuracy, dark-jersey recall, 2-to-1
truncation rate, hard-negative FPR, and outputs calibrated confidence thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from app.features.models.parseq import (
    BASKETBALL_DIGIT_CHARSET,
    DigitTokenizer,
    PARSeq,
    build_parseq,
)


class JerseyManifestDataset(Dataset):
    """Dataset reading JSONL rows `{image_path, label, source, style, seq_id}`."""

    def __init__(
        self,
        manifest_path: Path,
        *,
        img_size: tuple[int, int] = (32, 128),
        augment: bool = False,
        root_dir: Path | None = None,
    ) -> None:
        self.rows: list[dict[str, Any]] = []
        base_dir = root_dir or manifest_path.parent
        with manifest_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                img_path = Path(row["image_path"])
                if not img_path.is_absolute():
                    img_path = base_dir / img_path
                row["resolved_path"] = str(img_path)
                self.rows.append(row)
        self.augment = augment
        if augment:
            self.transform = T.Compose(
                [
                    T.RandomApply(
                        [T.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.05)],
                        p=0.75,
                    ),
                    T.RandomApply(
                        [
                            T.RandomAffine(
                                degrees=8.0,
                                translate=(0.04, 0.04),
                                scale=(0.88, 1.08),
                                shear=6.0,
                            )
                        ],
                        p=0.65,
                    ),
                    T.Resize(img_size, T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(0.5, 0.5),
                ]
            )
        else:
            self.transform = T.Compose(
                [
                    T.Resize(img_size, T.InterpolationMode.BICUBIC),
                    T.ToTensor(),
                    T.Normalize(0.5, 0.5),
                ]
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[Tensor, str, dict[str, Any]]:
        row = self.rows[idx]
        with Image.open(row["resolved_path"]) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            brightness = float(arr.mean())
            tensor = self.transform(rgb)
        meta = {
            "source": row.get("source", "unknown"),
            "style": row.get("style", "unknown"),
            "brightness": brightness,
        }
        return tensor, str(row.get("label", "")), meta


def _collate(batch: list[tuple[Tensor, str, dict[str, Any]]]):
    images = torch.stack([b[0] for b in batch], dim=0)
    labels = [b[1] for b in batch]
    metas = [b[2] for b in batch]
    return images, labels, metas


def gen_tgt_perms(
    tgt: Tensor,
    *,
    rng: np.random.Generator,
    perm_num: int = 6,
    perm_forward: bool = True,
    perm_mirrored: bool = True,
) -> Tensor:
    """Generate PARSeq permutation orderings safely handling 0-char and 1-char batches."""
    device = tgt.device
    max_num_chars = tgt.shape[1] - 2
    if max_num_chars <= 0:
        return torch.arange(2, device=device).unsqueeze(0)
    if max_num_chars == 1:
        return torch.arange(3, device=device).unsqueeze(0)

    max_gen_perms = perm_num // 2 if perm_mirrored else perm_num
    perms = [torch.arange(max_num_chars, device=device)] if perm_forward else []
    max_perms = math.factorial(max_num_chars)
    if perm_mirrored:
        max_perms //= 2
    num_gen_perms = min(max_gen_perms, max_perms)

    if max_num_chars < 5:
        if max_num_chars == 4 and perm_mirrored:
            selector = [0, 3, 4, 6, 9, 10, 12, 16, 17, 18, 19, 21]
        else:
            selector = list(range(max_perms))
        perm_pool = torch.as_tensor(
            list(permutations(range(max_num_chars), max_num_chars)),
            device=device,
        )[selector]
        if perm_forward:
            perm_pool = perm_pool[1:]
        perms_t = torch.stack(perms)
        if len(perm_pool) and num_gen_perms > len(perms_t):
            chosen = rng.choice(len(perm_pool), size=num_gen_perms - len(perms_t), replace=False)
            perms_t = torch.cat([perms_t, perm_pool[chosen]])
    else:
        perms.extend(
            [
                torch.randperm(max_num_chars, device=device)
                for _ in range(num_gen_perms - len(perms))
            ]
        )
        perms_t = torch.stack(perms)

    if perm_mirrored:
        comp = perms_t.flip(-1)
        perms_t = torch.stack([perms_t, comp]).transpose(0, 1).reshape(-1, max_num_chars)

    bos_idx = perms_t.new_zeros((len(perms_t), 1))
    eos_idx = perms_t.new_full((len(perms_t), 1), max_num_chars + 1)
    perms_t = torch.cat([bos_idx, perms_t + 1, eos_idx], dim=1)
    if len(perms_t) > 1:
        perms_t[1, 1:] = max_num_chars + 1 - torch.arange(max_num_chars + 1, device=device)
    return perms_t


def generate_attn_masks(perm: Tensor) -> tuple[Tensor, Tensor]:
    sz = perm.shape[0]
    mask = torch.zeros((sz, sz), dtype=torch.bool, device=perm.device)
    for i in range(sz):
        query_idx = perm[i]
        masked_keys = perm[i + 1 :]
        mask[query_idx, masked_keys] = True
    content_mask = mask[:-1, :-1].clone()
    mask[torch.eye(sz, dtype=torch.bool, device=perm.device)] = True
    query_mask = mask[1:, :-1]
    return content_mask, query_mask


def compute_plm_loss(
    model: PARSeq,
    tokenizer: DigitTokenizer,
    images: Tensor,
    labels: list[str],
    *,
    rng: np.random.Generator,
    label_smoothing: float = 0.05,
) -> Tensor:
    tgt = tokenizer.encode(labels, images.device)
    memory = model.encode(images)
    tgt_perms = gen_tgt_perms(tgt, rng=rng)
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    tgt_padding_mask = (tgt_in == tokenizer.pad_id) | (tgt_in == tokenizer.eos_id)

    total_loss = torch.zeros((), device=images.device, dtype=torch.float32)
    loss_numel = 0
    n = int((tgt_out != tokenizer.pad_id).sum().item())
    for i, perm in enumerate(tgt_perms):
        tgt_mask, query_mask = generate_attn_masks(perm)
        out = model.decode(tgt_in, memory, tgt_mask, tgt_padding_mask, tgt_query_mask=query_mask)
        logits = model.head(out).flatten(end_dim=1)
        ce = F.cross_entropy(
            logits.float(),
            tgt_out.flatten(),
            ignore_index=tokenizer.pad_id,
            label_smoothing=label_smoothing,
        )
        total_loss = total_loss + n * ce
        loss_numel += n
        if i == 1:
            tgt_out = torch.where(tgt_out == tokenizer.eos_id, tokenizer.pad_id, tgt_out)
            n = int((tgt_out != tokenizer.pad_id).sum().item())
            if n == 0:
                break
    return total_loss / max(loss_numel, 1)


@torch.inference_mode()
def evaluate_validation(
    model: PARSeq,
    tokenizer: DigitTokenizer,
    loader: DataLoader,
    device: str,
    *,
    use_amp: bool = True,
    conf_thresh: float = 0.72,
) -> tuple[dict[str, Any], list[tuple[str, str, float, float, dict[str, Any]]]]:
    model.eval()
    records: list[tuple[str, str, float, float, dict[str, Any]]] = []
    for images, labels, metas in loader:
        images = images.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp and device.startswith("cuda")):
            logits = model(tokenizer, images, max_length=4, early_stop=True)
        probs = logits.float().softmax(-1)
        preds, token_probs = tokenizer.decode(probs)
        eos0_list = probs[:, 0, tokenizer.eos_id].cpu().tolist()
        for gt, pred, t_probs, eos0, meta in zip(
            labels, preds, token_probs, eos0_list, metas, strict=True
        ):
            seq_conf = 0.0 if (not pred or float(eos0) >= 0.5) else float(t_probs.prod().item())
            records.append((gt, pred, seq_conf, float(eos0), meta))
    metrics = summarize_records(records, conf_thresh=conf_thresh)
    return metrics, records


def summarize_records(
    records: list[tuple[str, str, float, float, dict[str, Any]]],
    *,
    conf_thresh: float = 0.72,
) -> dict[str, Any]:
    pos = [r for r in records if r[0] != ""]
    neg = [r for r in records if r[0] == ""]

    def accept_pred(pred: str, conf: float) -> str:
        if not pred or len(pred) > 2 or conf < conf_thresh:
            return ""
        return pred

    pos_correct = sum(accept_pred(p, c) == gt for gt, p, c, _, _ in pos)
    pos_accepted = sum(accept_pred(p, c) != "" for _, p, c, _, _ in pos)
    neg_fp = sum(accept_pred(p, c) != "" for _, p, c, _, _ in neg)

    two_digit_pos = [r for r in pos if len(r[0]) == 2]
    two_to_one = sum(
        len(accept_pred(p, c)) == 1 and accept_pred(p, c) in gt for gt, p, c, _, _ in two_digit_pos
    )

    by_bucket: dict[str, list[tuple[str, str, float, float, dict[str, Any]]]] = defaultdict(list)
    for rec in records:
        gt, _, _, _, meta = rec
        src = meta["source"]
        style = meta["style"]
        if gt == "":
            by_bucket[f"neg:{src}"].append(rec)
        else:
            by_bucket[f"pos:{src}"].append(rec)
            if style != "unknown":
                by_bucket[f"style:{style}"].append(rec)
            if src == "ebard" and meta["brightness"] < 95.0:
                by_bucket["ebard_dark"].append(rec)
            elif src == "ebard":
                by_bucket["ebard_light"].append(rec)

    precision = pos_correct / max(pos_accepted + neg_fp, 1)
    recall = pos_correct / max(len(pos), 1)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    neg_fpr = neg_fp / max(len(neg), 1)
    trunc_rate = two_to_one / max(len(two_digit_pos), 1)

    bucket_acc = {}
    for name, items in sorted(by_bucket.items()):
        if name.startswith("neg:"):
            fp_cnt = sum(accept_pred(p, c) != "" for _, p, c, _, _ in items)
            bucket_acc[name] = {
                "count": len(items),
                "fpr": round(fp_cnt / max(len(items), 1), 4),
            }
        else:
            ok_cnt = sum(accept_pred(p, c) == gt for gt, p, c, _, _ in items)
            bucket_acc[name] = {
                "count": len(items),
                "acc": round(ok_cnt / max(len(items), 1), 4),
            }

    return {
        "conf_thresh": conf_thresh,
        "pos_count": len(pos),
        "neg_count": len(neg),
        "pos_exact_acc": round(pos_correct / max(len(pos), 1), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "neg_fpr": round(neg_fpr, 4),
        "two_to_one_trunc_rate": round(trunc_rate, 4),
        "buckets": bucket_acc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = JerseyManifestDataset(args.train_manifest, augment=True)
    val_ds = JerseyManifestDataset(args.val_manifest, augment=False)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.startswith("cuda"),
        collate_fn=_collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(2, args.workers // 2),
        pin_memory=device.startswith("cuda"),
        collate_fn=_collate,
    )

    model, tokenizer = build_parseq(weights_path=args.pretrained, charset=BASKETBALL_DIGIT_CHARSET)
    model.to(device)

    total_steps = args.epochs * max(len(train_loader), 1)
    warmup_steps = max(1, int(0.08 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda"))
    rng = np.random.default_rng(args.seed)

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, Any]] = []
    best_weights_path = args.out_dir / "parseq_basketball_digits.pt"

    print(
        f"Starting PARSeq fine-tuning: train={len(train_ds)}, val={len(val_ds)}, "
        f"device={device}, epochs={args.epochs}, batch={args.batch_size}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        model.train()
        running_loss = 0.0
        steps = 0
        for images, labels, _metas in train_loader:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.startswith("cuda")):
                loss = compute_plm_loss(model, tokenizer, images, labels, rng=rng)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running_loss += float(loss.item())
            steps += 1

        val_metrics, val_records = evaluate_validation(
            model, tokenizer, val_loader, device, use_amp=True, conf_thresh=0.72
        )
        # Composite score prioritizes precision/F1, dark-jersey recall, and penalizes FPR & truncation.
        dark_rec = (
            val_metrics["buckets"].get("style:dark_hollow", {}).get("acc", val_metrics["recall"])
        )
        ebard_acc = val_metrics["buckets"].get("pos:ebard", {}).get("acc", val_metrics["recall"])
        composite = (
            0.40 * val_metrics["f1"]
            + 0.25 * ebard_acc
            + 0.25 * dark_rec
            - 0.50 * val_metrics["neg_fpr"]
            - 0.20 * val_metrics["two_to_one_trunc_rate"]
        )
        epoch_row = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(steps, 1), 4),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "composite_score": round(composite, 5),
            **val_metrics,
        }
        history.append(epoch_row)
        print(json.dumps(epoch_row, ensure_ascii=False), flush=True)

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            no_improve = 0
            clean_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "state_dict": clean_sd,
                    "charset": BASKETBALL_DIGIT_CHARSET,
                    "img_size": [32, 128],
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                best_weights_path,
            )
            # Confidence calibration sweep on the best model's validation records
            sweep = [
                summarize_records(val_records, conf_thresh=round(th, 2))
                for th in np.arange(0.50, 0.93, 0.05)
            ]
            (args.out_dir / "calibration.json").write_text(
                json.dumps({"best_epoch": epoch, "sweep": sweep}, indent=2),
                encoding="utf-8",
            )
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(
                    f"Early stopping at epoch {epoch} (best epoch {best_epoch}, score={best_score:.5f})",
                    flush=True,
                )
                break

    (args.out_dir / "training_history.json").write_text(
        json.dumps(
            {"best_epoch": best_epoch, "best_score": best_score, "history": history}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"Done. Best weights saved to {best_weights_path} (epoch {best_epoch})", flush=True)


if __name__ == "__main__":
    main()
