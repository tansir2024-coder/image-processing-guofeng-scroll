"""
Fine-tune SegFormer-B5 (ADE20K 640x640 pretrained backbone, 84.7M params) on CLPD
(Chinese Landscape Painting Semantic Perception Parsing Dataset, 2,206 Palace Museum paintings).

Features:
  - Differential LR (backbone 6e-5, decode_head 4e-4) + AdamW + Warmup + Cosine Annealing
  - Class-Balanced CrossEntropy + Multi-Class Soft Dice Loss (boosts rare pavilions, bridges, boats, trees)
  - Guofeng silk/paper color jitter + random scale/crop/flip augmentations
  - RTX 4060 8GB friendly FP16 AMP + gradient accumulation (effective batch=8, peak VRAM ~5.2GB)
  - Saves best checkpoint to models/clpd-segformer-b5/ + training_metrics.json (loss & per-class IoU)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CLPD_DIR = ROOT / "datasets" / "clpd" / "clp2k"
BACKBONE_DIR = ROOT / "models" / "segformer-b5-ade"
OUT_DIR = ROOT / "models" / "clpd-segformer-b5"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def discover_pairs(split: str) -> List[Tuple[Path, Path]]:
    img_dir = CLPD_DIR / "images" / split
    ann_dir = CLPD_DIR / "annotations" / split
    if not img_dir.exists() or not ann_dir.exists():
        raise FileNotFoundError(f"Missing CLPD split dirs: {img_dir} / {ann_dir}")
    ann_map = {p.stem: p for p in ann_dir.glob("*.png")}
    pairs = []
    for img_p in sorted(img_dir.iterdir()):
        if img_p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and img_p.stem in ann_map:
            pairs.append((img_p, ann_map[img_p.stem]))
    return pairs


def compute_class_stats(pairs: List[Tuple[Path, Path]]) -> Tuple[int, np.ndarray]:
    """Scan training masks to discover exact num_classes and inverse-log class weights."""
    counts = np.zeros(32, dtype=np.int64)
    max_id = 0
    for _, ann_p in pairs:
        mask = np.array(Image.open(ann_p).convert("L"), dtype=np.int32)
        u, c = np.unique(mask, return_counts=True)
        for ui, ci in zip(u, c):
            if 0 <= ui < 32:
                counts[ui] += ci
                max_id = max(max_id, int(ui))
    num_classes = max_id + 1
    counts = counts[:num_classes]
    freq = counts / max(1, counts.sum())
    # Inverse-log weighting: boosts rare fine structures (houses, bridges, boats) smoothly without instability
    weights = np.where(counts > 0, 1.0 / np.log(1.06 + freq * 10.0), 0.1).astype(np.float32)
    weights = weights / np.mean(weights[counts > 0])
    return num_classes, weights


class CLPDDataset(Dataset):
    def __init__(self, pairs: List[Tuple[Path, Path]], crop_size: int = 512, augment: bool = True):
        self.pairs = pairs
        self.crop_size = crop_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_p, ann_p = self.pairs[idx]
        rgb = np.array(Image.open(img_p).convert("RGB"))
        mask = np.array(Image.open(ann_p).convert("L"), dtype=np.int64)

        if self.augment:
            # Random horizontal flip
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])

            # Random multi-scale resize + crop (0.8x..1.3x)
            scale = random.uniform(0.80, 1.30)
            nh = max(self.crop_size, int(round(rgb.shape[0] * scale)))
            nw = max(self.crop_size, int(round(rgb.shape[1] * scale)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(np.int64)

            y0 = random.randint(0, nh - self.crop_size)
            x0 = random.randint(0, nw - self.crop_size)
            rgb = rgb[y0 : y0 + self.crop_size, x0 : x0 + self.crop_size]
            mask = mask[y0 : y0 + self.crop_size, x0 : x0 + self.crop_size]

            # Subtle silk/paper warmth & brightness jitter (generalizes across Song silk & Ming paper)
            if random.random() < 0.65:
                gain = np.array(
                    [random.uniform(0.90, 1.10), random.uniform(0.92, 1.08), random.uniform(0.88, 1.12)],
                    dtype=np.float32,
                )
                bias = random.uniform(-10.0, 10.0)
                rgb = np.clip(rgb.astype(np.float32) * gain[None, None, :] + bias, 0, 255).astype(np.uint8)
        else:
            if rgb.shape[0] != self.crop_size or rgb.shape[1] != self.crop_size:
                rgb = cv2.resize(rgb, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask.astype(np.uint8), (self.crop_size, self.crop_size), interpolation=cv2.INTER_NEAREST).astype(np.int64)

        x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x_t = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        y_t = torch.from_numpy(mask).long().contiguous()
        return x_t, y_t


def multiclass_dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dims)
    denom = probs.sum(dims) + one_hot.sum(dims)
    present = one_hot.sum(dims) > 0
    dice = (2.0 * inter + 1e-5) / (denom + 1e-5)
    return 1.0 - dice[present].mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, num_classes: int, device: str) -> Dict:
    model.eval()
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(pixel_values=x).logits
            out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
        preds = out.argmax(dim=1).cpu().numpy().reshape(-1)
        gt = y.numpy().reshape(-1)
        valid = (gt >= 0) & (gt < num_classes)
        conf += np.bincount(gt[valid] * num_classes + preds[valid], minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )

    tp = np.diag(conf)
    fp = conf.sum(axis=0) - tp
    fn = conf.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    miou = float(np.nanmean(iou))
    pix_acc = float(tp.sum() / max(1, conf.sum()))
    return {
        "mIoU": round(miou, 4),
        "pixelAcc": round(pix_acc, 4),
        "perClassIoU": {str(i): (None if math.isnan(v) else round(float(v), 4)) for i, v in enumerate(iou)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune SegFormer-B5 on CLPD.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-backbone", type=float, default=6e-5)
    parser.add_argument("--lr-head", type=float, default=4e-4)
    parser.add_argument("--crop-size", type=int, default=512)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_pairs = discover_pairs("training")
    val_pairs = discover_pairs("validation")
    logger.info("CLPD loaded: %d train pairs, %d val pairs", len(train_pairs), len(val_pairs))

    num_classes, class_weights = compute_class_stats(train_pairs)
    logger.info("Detected %d classes (0..%d). Weights: %s", num_classes, num_classes - 1, np.round(class_weights, 2))

    train_ds = CLPDDataset(train_pairs, crop_size=args.crop_size, augment=True)
    val_ds = CLPDDataset(val_pairs, crop_size=args.crop_size, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True
    )

    backbone_src = str(BACKBONE_DIR) if (BACKBONE_DIR / "config.json").exists() else "nvidia/segformer-b5-finetuned-ade-640-640"
    clpd_names = [
        "background", "river", "mountain", "trees", "clouds", "building",
        "animals", "birds", "boat", "person", "sky", "bridge", "waterfall", "rock", "grass",
    ]
    id2label = {i: (clpd_names[i] if i < len(clpd_names) else f"class_{i}") for i in range(num_classes)}
    label2id = {v: k for k, v in id2label.items()}
    logger.info("Loading SegFormer-B5 ADE20K backbone from %s ...", backbone_src)
    model = SegformerForSemanticSegmentation.from_pretrained(
        backbone_src,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    # Differential learning rate: gently adapt MiT-B5 backbone, train decode_head faster
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "decode_head" in name:
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": head_params, "lr": args.lr_head},
        ],
        weight_decay=1e-2,
    )
    total_steps = args.epochs * math.ceil(len(train_loader) / args.grad_accum)
    warmup_steps = max(20, int(total_steps * 0.08))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ce_loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        e_t0 = time.perf_counter()

        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = model(pixel_values=x).logits
                # Supervise at native 1/4 SegFormer stride (standard MMSeg/HF SegFormer recipe: 3x faster & lower VRAM)
                y_ds = F.interpolate(y.unsqueeze(1).float(), size=logits.shape[-2:], mode="nearest").squeeze(1).long()
                loss_ce = ce_loss_fn(logits, y_ds)
                loss_dice = multiclass_dice_loss(logits, y_ds, num_classes)
                loss = (0.65 * loss_ce + 0.35 * loss_dice) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if step % 125 == 0 or step == len(train_loader):
                logger.info(
                    "  Epoch %02d/%02d | step %d/%d | avg_loss=%.4f | %.1fs",
                    epoch, args.epochs, step, len(train_loader), running_loss / step, time.perf_counter() - e_t0,
                )

        avg_loss = running_loss / max(1, len(train_loader))
        val_metrics = evaluate(model, val_loader, num_classes, device)
        e_sec = round(time.perf_counter() - e_t0, 1)

        rec = {
            "epoch": epoch,
            "trainLoss": round(avg_loss, 4),
            "valMIoU": val_metrics["mIoU"],
            "valPixelAcc": val_metrics["pixelAcc"],
            "epochSec": e_sec,
        }
        history.append(rec)
        logger.info(
            "Epoch %02d/%02d | loss=%.4f | val mIoU=%.4f | pixAcc=%.4f | %.1fs",
            epoch, args.epochs, avg_loss, val_metrics["mIoU"], val_metrics["pixelAcc"], e_sec,
        )

        if val_metrics["mIoU"] > best_miou:
            best_miou = val_metrics["mIoU"]
            model.save_pretrained(OUT_DIR)
            try:
                SegformerImageProcessor.from_pretrained(backbone_src).save_pretrained(OUT_DIR)
            except Exception:
                pass
            summary = {
                "backbone": "nvidia/segformer-b5-finetuned-ade-640-640",
                "dataset": "Rane7/CLP_dataset (CLPD 2,206 paintings)",
                "numClasses": num_classes,
                "bestEpoch": epoch,
                "bestMIoU": best_miou,
                "bestPixelAcc": val_metrics["pixelAcc"],
                "perClassIoU": val_metrics["perClassIoU"],
                "totalTrainSec": round(time.perf_counter() - t_start, 1),
                "history": history,
            }
            (OUT_DIR / "training_metrics.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            logger.info("  -> Saved new best checkpoint to %s (mIoU=%.4f)", OUT_DIR, best_miou)

    logger.info("Training complete! Best mIoU = %.4f in %.1fs", best_miou, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
