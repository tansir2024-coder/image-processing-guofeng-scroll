from __future__ import annotations

import gc
import logging
import time
from typing import Tuple

import numpy as np
from PIL import Image
import torch

from ..config import PipelineConfig
from .common import (
    DepthResult,
    align_affine,
    cosine_window_1d,
    normalize_robust,
    optimize_guofeng_depth,
)

logger = logging.getLogger(__name__)


def _load_depthpro(config: PipelineConfig):
    from transformers import AutoImageProcessor, DepthProForDepthEstimation

    local_dp = config.models_dir / "depth-pro"
    candidates = []
    if (local_dp / "model.safetensors").exists() and (local_dp / "model.safetensors").stat().st_size > 1_500_000_000:
        candidates.append((str(local_dp), "Apple-DepthPro"))
    candidates.append(("apple/DepthPro-hf", "Apple-DepthPro"))

    for model_id, display_name in candidates:
        try:
            logger.info("[Method 2 · DepthPro] Loading %s on %s", display_name, config.device)
            proc = AutoImageProcessor.from_pretrained(model_id)
            dtype = torch.float16 if (config.device == "cuda" and config.fp16) else torch.float32
            model = DepthProForDepthEstimation.from_pretrained(model_id, torch_dtype=dtype).to(config.device).eval()
            return proc, model, display_name
        except Exception as exc:
            logger.warning("[Method 2 · DepthPro] Failed loading %s: %s", model_id, exc)
    return None, None, "depthpro-unavailable"


def _infer_single_depthpro(rgb: np.ndarray, proc, model, config: PipelineConfig) -> np.ndarray:
    """
    Run Apple Depth Pro at native high resolution (1536x1536 multi-scale ViT).
    Converts metric depth (meters, smaller=nearer) -> inverse depth disparity (1=nearer, 0=farther).
    """
    h, w, _ = rgb.shape
    dtype = torch.float16 if (config.device == "cuda" and config.fp16) else torch.float32
    inputs = proc(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {k: (v.to(config.device, dtype=dtype) if v.is_floating_point() else v.to(config.device)) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        # Prefer post_process_depth_estimation if available; fallback to interpolate
        if hasattr(proc, "post_process_depth_estimation"):
            post = proc.post_process_depth_estimation(outputs, target_sizes=[(h, w)])
            metric_d = post[0]["predicted_depth"].float().cpu().numpy()
        else:
            pred = outputs.predicted_depth
            metric_d = torch.nn.functional.interpolate(
                pred.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy()

    # Metric depth -> inverse depth (disparity), preserving crisp near & mid/far micro-boundaries!
    # Robust floor prevents division explosions on near rocks/pines
    safe_d = np.clip(metric_d, np.percentile(metric_d, 0.5) * 0.5 + 1e-3, np.percentile(metric_d, 99.5) * 2.0 + 1.0)
    disp = 1.0 / np.maximum(safe_d, 1e-3)
    return normalize_robust(disp, 1.0, 99.0)


def _infer_tiled_depthpro(rgb: np.ndarray, proc, model, config: PipelineConfig) -> Tuple[np.ndarray, int]:
    """Sliding-window Depth Pro fusion across long horizontal or tall vertical scrolls."""
    h, w, _ = rgb.shape
    aspect = w / float(h)
    if 0.62 <= aspect <= 1.75:
        return _infer_single_depthpro(rgb, proc, model, config), 1

    if aspect > 1.75:
        win_w = min(w, int(round(h * 1.25)))
        stride = max(64, int(round(win_w * 0.60)))
        starts = list(range(0, max(1, w - win_w), stride))
        if not starts or starts[-1] + win_w < w:
            starts.append(w - win_w)

        acc = np.zeros((h, w), dtype=np.float32)
        w_acc = np.zeros((h, w), dtype=np.float32)
        prev_x1 = 0
        for idx, x0 in enumerate(starts):
            x1 = x0 + win_w
            tile_d = _infer_single_depthpro(rgb[:, x0:x1], proc, model, config)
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

    # Tall vertical scroll
    win_h = min(h, int(round(w * 1.25)))
    stride = max(64, int(round(win_h * 0.60)))
    starts = list(range(0, max(1, h - win_h), stride))
    if not starts or starts[-1] + win_h < h:
        starts.append(h - win_h)

    global_d = _infer_single_depthpro(rgb, proc, model, config)
    acc = np.zeros((h, w), dtype=np.float32)
    w_acc = np.zeros((h, w), dtype=np.float32)
    for idx, y0 in enumerate(starts):
        y1 = y0 + win_h
        tile_d = _infer_single_depthpro(rgb[y0:y1, :], proc, model, config)
        a, b = align_affine(tile_d, global_d[y0:y1, :])
        tile_d = tile_d * a + b
        ft = int(win_h * 0.25) if idx > 0 else 0
        fb = int(win_h * 0.25) if idx < len(starts) - 1 else 0
        win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
        acc[y0:y1, :] += tile_d * win_1d
        w_acc[y0:y1, :] += win_1d
    return (0.68 * (acc / np.maximum(w_acc, 1e-5)) + 0.32 * global_d).astype(np.float32), len(starts)


def estimate_depth_depthpro(
    rgb: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> DepthResult:
    """
    Method 2 (Route 1 — High-Frequency Metric Geometry Paradigm):
    Apple Depth Pro native 1536px multi-scale ViT, excelling at ultra-sharp boundaries
    around distant houses, roof eaves, bridges, tree branches, and mountain crags.
    """
    t0 = time.perf_counter()
    proc, model, name = _load_depthpro(config)
    try:
        if model is None:
            h, w = rgb.shape[:2]
            raw = np.repeat(np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None], w, axis=1)
            tag = "depthpro-unavailable"
        else:
            raw, n_tiles = _infer_tiled_depthpro(rgb, proc, model, config)
            tag = f"{name} ({n_tiles}-tile 1536px)"
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Keep Depth Pro's ultra-sharp edges intact (lighter macro blending)
    depth_opt, _, top_sky = optimize_guofeng_depth(
        rgb, raw, config, layout=layout, macro_weight_override=0.18 if layout == "tall-scroll" else 0.11
    )
    return DepthResult(
        method_id="m2_depthpro",
        label="方法2 · 高频锐边新范式 (Apple Depth Pro)",
        depth=depth_opt,
        raw_depth=normalize_robust(raw),
        top_sky_mask=top_sky,
        model_name=tag,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
