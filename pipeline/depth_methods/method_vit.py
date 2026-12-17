from __future__ import annotations

import gc
import logging
import time
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ..config import PipelineConfig
from .common import (
    DepthResult,
    _box_filter,
    align_affine,
    cosine_window_1d,
    cosine_window_2d,
    normalize_robust,
    optimize_guofeng_depth,
)

logger = logging.getLogger(__name__)


def _load_vit_model(config: PipelineConfig):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    local_large = config.models_dir / "depth-anything-v2-large"
    local_base = config.models_dir / "depth-anything-v2-base"
    candidates = []
    if (local_large / "model.safetensors").exists() and (local_large / "model.safetensors").stat().st_size > 1_000_000_000:
        candidates.append((str(local_large), "Depth-Anything-V2-Large"))
    if (local_base / "model.safetensors").exists():
        candidates.append((str(local_base), "Depth-Anything-V2-Base"))
    candidates.append((config.depth_model_id, config.depth_model_id))
    for fb in config.depth_fallback_models:
        candidates.append((fb, fb))

    for model_id, display_name in candidates:
        try:
            logger.info("[Method 1 · ViT] Loading %s on %s", display_name, config.device)
            proc = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForDepthEstimation.from_pretrained(model_id).to(config.device).eval()
            return proc, model, display_name
        except Exception as exc:
            logger.warning("[Method 1 · ViT] Failed loading %s: %s", model_id, exc)
    return None, None, "fallback"


def _infer_single(rgb: np.ndarray, proc, model, config: PipelineConfig) -> np.ndarray:
    h, w, _ = rgb.shape
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {k: v.to(config.device) for k, v in inputs.items()}
    with torch.no_grad():
        if config.device == "cuda" and config.fp16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                pred = model(**inputs).predicted_depth
        else:
            pred = model(**inputs).predicted_depth
        out = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
    return normalize_robust(out, 1.0, 99.0)


def _infer_macro(rgb: np.ndarray, proc, model, config: PipelineConfig) -> Tuple[np.ndarray, int]:
    h, w, _ = rgb.shape
    aspect = w / float(h)
    if 0.62 <= aspect <= 1.85:
        return _infer_single(rgb, proc, model, config), 1

    if aspect > 1.85:
        win_w = min(w, int(round(h * 1.35)))
        stride = max(64, int(round(win_w * 0.55)))
        starts = list(range(0, max(1, w - win_w), stride))
        if not starts or starts[-1] + win_w < w:
            starts.append(w - win_w)
        acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        prev_x1 = 0
        for idx, x0 in enumerate(starts):
            x1 = x0 + win_w
            tile_d = _infer_single(rgb[:, x0:x1], proc, model, config)
            if idx > 0 and x0 < prev_x1:
                ov_w = prev_x1 - x0
                ref_slice = acc[:, x0:prev_x1] / np.maximum(w_acc[:, x0:prev_x1], 1e-5)
                a, b = align_affine(tile_d[:, :ov_w], ref_slice)
                tile_d = tile_d * a + b
            fl = int(win_w * 0.25) if idx > 0 else 0
            fr = int(win_w * 0.25) if idx < len(starts) - 1 else 0
            win_1d = cosine_window_1d(win_w, fl, fr)[None, :]
            acc[:, x0:x1] += tile_d * win_1d
            w_acc[:, x0:x1] += win_1d
            prev_x1 = x1
        return (acc / np.maximum(w_acc, 1e-5)).astype(np.float32), len(starts)

    win_h = min(h, int(round(w * 1.25)))
    stride = max(64, int(round(win_h * 0.55)))
    starts = list(range(0, max(1, h - win_h), stride))
    if not starts or starts[-1] + win_h < h:
        starts.append(h - win_h)
    global_d = _infer_single(rgb, proc, model, config)
    acc = np.zeros((h, w), dtype=np.float32)
    w_acc = np.zeros((h, w), dtype=np.float32)
    for idx, y0 in enumerate(starts):
        y1 = y0 + win_h
        tile_d = _infer_single(rgb[y0:y1, :], proc, model, config)
        a, b = align_affine(tile_d, global_d[y0:y1, :])
        tile_d = tile_d * a + b
        ft = int(win_h * 0.25) if idx > 0 else 0
        fb = int(win_h * 0.25) if idx < len(starts) - 1 else 0
        win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
        acc[y0:y1, :] += tile_d * win_1d
        w_acc[y0:y1, :] += win_1d
    return (0.65 * (acc / np.maximum(w_acc, 1e-5)) + 0.35 * global_d).astype(np.float32), len(starts)


def _infer_fine_hp(rgb: np.ndarray, proc, model, config: PipelineConfig) -> Tuple[np.ndarray, int]:
    h, w, _ = rgb.shape
    ps = min(config.fine_patch_size, max(320, min(h, w) - 16))
    if h <= ps + 48 and w <= ps + 48:
        return np.zeros((h, w), dtype=np.float32), 0

    stride = max(128, int(round(ps * 0.58)))
    xs = list(range(0, max(1, w - ps), stride))
    if not xs or xs[-1] + ps < w:
        xs.append(max(0, w - ps))
    ys = list(range(0, max(1, h - ps), stride))
    if not ys or ys[-1] + ps < h:
        ys.append(max(0, h - ps))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    tex_energy = _box_filter(np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)), 9)
    tex_gate = np.clip((tex_energy - 0.025) / 0.08, 0.0, 1.0).astype(np.float32)

    acc = np.zeros((h, w), dtype=np.float32)
    w_acc = np.zeros((h, w), dtype=np.float32)
    sigma_lp = max(18.0, ps * 0.14)
    count = 0
    for yi, y0 in enumerate(ys):
        y1 = min(h, y0 + ps)
        ph = y1 - y0
        for xi, x0 in enumerate(xs):
            x1 = min(w, x0 + ps)
            pw = x1 - x0
            if float(tex_gate[y0:y1, x0:x1].mean()) < 0.04:
                continue
            patch_d = _infer_single(rgb[y0:y1, x0:x1], proc, model, config)
            hp = patch_d - cv2.GaussianBlur(patch_d, (0, 0), sigmaX=sigma_lp)
            win2d = cosine_window_2d(
                ph, pw,
                int(pw * 0.25) if xi > 0 else 0,
                int(pw * 0.25) if xi < len(xs) - 1 else 0,
                int(ph * 0.25) if yi > 0 else 0,
                int(ph * 0.25) if yi < len(ys) - 1 else 0,
            )
            acc[y0:y1, x0:x1] += hp * win2d
            w_acc[y0:y1, x0:x1] += win2d
            count += 1
    fine_hp = np.where(w_acc > 1e-4, acc / np.maximum(w_acc, 1e-4), 0.0) * tex_gate
    return fine_hp.astype(np.float32), count


def estimate_depth_vit_patchfusion(
    rgb: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> DepthResult:
    """
    Method 1 (Decoupled Functional API):
    Depth-Anything-V2-Large Dual-Scale PatchFusion (Macro sliding windows + 560px fine detail transfer).
    """
    t0 = time.perf_counter()
    proc, model, name = _load_vit_model(config)
    try:
        if model is None:
            h, w = rgb.shape[:2]
            raw = np.repeat(np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None], w, axis=1)
            tag = "fallback"
        else:
            macro_d, n_macro = _infer_macro(rgb, proc, model, config)
            if config.enable_patch_fusion:
                fine_hp, n_fine = _infer_fine_hp(rgb, proc, model, config)
                raw = normalize_robust(macro_d) + float(config.fine_detail_weight) * fine_hp
                tag = f"{name} (PatchFusion {n_macro}+{n_fine})"
            else:
                raw = macro_d
                tag = f"{name} ({n_macro}-tile)"
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    depth_opt, _, top_sky = optimize_guofeng_depth(rgb, raw, config, layout=layout)
    return DepthResult(
        method_id="m1_vit",
        label="方法1 · ViT双尺度 (Depth-Anything-V2-Large)",
        depth=depth_opt,
        raw_depth=normalize_robust(raw),
        top_sky_mask=top_sky,
        model_name=tag,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
