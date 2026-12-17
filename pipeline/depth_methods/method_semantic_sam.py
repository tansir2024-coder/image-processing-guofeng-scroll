from __future__ import annotations

import gc
import logging
import time
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from ..config import PipelineConfig
from .common import (
    DepthResult,
    _box_filter,
    cosine_window_1d,
    detect_silk_or_paper_mask,
    guided_filter,
    normalize_robust,
)

logger = logging.getLogger(__name__)


def _load_sam(config: PipelineConfig):
    from transformers import SamModel, SamProcessor

    local_sam = config.models_dir / "sam-vit-base"
    candidates = []
    if (local_sam / "model.safetensors").exists() and (local_sam / "model.safetensors").stat().st_size > 300_000_000:
        candidates.append((str(local_sam), "SAM-ViT-Base"))
    candidates.append(("facebook/sam-vit-base", "SAM-ViT-Base"))

    for model_id, display_name in candidates:
        try:
            logger.info("[Method 3 · SAM Semantic] Loading %s on %s", display_name, config.device)
            proc = SamProcessor.from_pretrained(model_id)
            dtype = torch.float16 if (config.device == "cuda" and config.fp16) else torch.float32
            model = SamModel.from_pretrained(model_id, torch_dtype=dtype).to(config.device).eval()
            return proc, model, display_name
        except Exception as exc:
            logger.warning("[Method 3 · SAM Semantic] Failed loading %s: %s", model_id, exc)
    return None, None, "sam-unavailable"


def _sam_refine_window(
    rgb_win: np.ndarray,
    depth_win: np.ndarray,
    sky_win: np.ndarray,
    proc,
    model,
    config: PipelineConfig,
) -> Tuple[np.ndarray, int]:
    """
    Run batched grid-prompted SAM on a local painting window (1 image encoder pass + fast
    batched mask decoder passes) to stratify mountain peaks, villages, pavilions, bridges,
    and tree clusters into crisp, object-coherent 3D depth planes!
    """
    h, w, _ = rgb_win.shape
    dtype = torch.float16 if (config.device == "cuda" and config.fp16) else torch.float32

    # Compute local painted structure energy to focus prompts on peaks, houses, bridges & trees
    gray = cv2.cvtColor(rgb_win, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    grad_smooth = _box_filter(grad, 7)

    # Adaptive grid of point prompts (skipping empty sky)
    nx, ny = 14, 11
    xs = np.linspace(w * 0.04, w * 0.96, nx)
    ys = np.linspace(h * 0.06, h * 0.96, ny)
    points: List[List[float]] = []
    for py in ys:
        for px in xs:
            ix, iy = int(px), int(py)
            if sky_win[iy, ix] > 0:
                continue
            points.append([float(px), float(py)])

    if not points:
        return depth_win.copy(), 0

    pil_win = Image.fromarray(rgb_win)
    # Encode image ONCE on CUDA
    base_inputs = proc(images=pil_win, return_tensors="pt")
    pixel_values = base_inputs["pixel_values"].to(config.device, dtype=dtype)
    original_sizes = base_inputs["original_sizes"]
    reshaped_input_sizes = base_inputs["reshaped_input_sizes"]

    with torch.no_grad():
        image_embeddings = model.get_image_embeddings(pixel_values)

    # Decode masks in fast chunks (24 points per forward call)
    masks_collected: List[Tuple[int, float, np.ndarray]] = []
    win_area = float(h * w)
    chunk_size = 24

    for start in range(0, len(points), chunk_size):
        chunk = points[start : start + chunk_size]
        # Shape: [1, num_prompts, 1, 2] -> each prompt predicts 3 multi-scale masks
        pts_nested = [[[pt] for pt in chunk]]
        pt_inputs = proc(images=pil_win, input_points=pts_nested, return_tensors="pt")
        input_points = pt_inputs["input_points"].to(config.device, dtype=dtype)

        with torch.no_grad():
            outputs = model(
                image_embeddings=image_embeddings,
                input_points=input_points,
                multimask_output=True,
            )
            post_masks = proc.image_processor.post_process_masks(
                outputs.pred_masks.cpu(),
                original_sizes,
                reshaped_input_sizes,
            )[0]  # shape: [num_prompts, 3, H, W]
            iou_scores = outputs.iou_scores[0].float().cpu().numpy()  # [num_prompts, 3]

        for pi in range(len(chunk)):
            # Pick highest-IoU mask per point (also accept crisp small sub-object masks for houses/pavilions!)
            for mi in range(3):
                score = float(iou_scores[pi, mi])
                if score < 0.76:
                    continue
                m_bool = post_masks[pi, mi].numpy().astype(bool)
                area = int(m_bool.sum())
                area_ratio = area / win_area
                # Keep cohesive instances: tiny houses/pavilions (0.035%) up to large mountain masses (24%)
                if area_ratio < 0.00035 or area_ratio > 0.24:
                    continue
                # Skip masks dominated by sky
                if float(sky_win[m_bool].mean()) > 0.45:
                    continue
                masks_collected.append((area, score, m_bool))

    if not masks_collected:
        return depth_win.copy(), 0

    # Deduplicate overlapping masks (fast greedy IoU NMS) and sort large -> small
    # so broad mountains settle first, then compact pavilions/houses/bridges/trees stand cleanly in front!
    masks_collected.sort(key=lambda x: x[0], reverse=True)
    kept: List[Tuple[int, float, np.ndarray]] = []
    for area, score, m_bool in masks_collected:
        duplicate = False
        for k_area, _, k_mask in kept:
            # Quick area ratio pre-filter
            if min(area, k_area) / max(area, k_area) < 0.65:
                continue
            inter = int(np.logical_and(m_bool, k_mask).sum())
            if inter / float(area + k_area - inter + 1e-6) > 0.72:
                duplicate = True
                break
        if not duplicate:
            kept.append((area, score, m_bool))

    out_d = depth_win.copy().astype(np.float32)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    for area, score, m_bool in kept:
        area_ratio = area / win_area
        inst_vals = out_d[m_bool]
        inst_med = float(np.median(inst_vals))
        inst_grad = float(grad_smooth[m_bool].mean())

        if area_ratio >= 0.014:
            # Macro mountain / cliff mass: unify internal depth smoothly while preserving ~45% curved relief
            blended = 0.52 * inst_med + 0.48 * inst_vals
            out_d[m_bool] = blended
        else:
            # Compact high-detail instance (distant house, village, pavilion, bridge, pine canopy, boat!):
            # Compare against immediate surrounding ring so small structures pop cleanly off background slopes!
            m_u8 = m_bool.astype(np.uint8)
            ring = (cv2.dilate(m_u8, ring_kernel) > 0) & (~m_bool) & (sky_win == 0)
            if np.any(ring):
                ring_med = float(np.median(out_d[ring]))
                # Boost prominence for structured architectural/tree objects sitting on slopes
                prominence = 0.065 if inst_grad > 0.055 else 0.032
                target_level = max(inst_med, ring_med + prominence)
                # Blend coherently while retaining subtle internal shading
                out_d[m_bool] = 0.65 * target_level + 0.35 * (inst_vals - inst_med + target_level)

    # Final tiny-radius ink guided pass so SAM instance edges sit pixel-perfect on brushstrokes
    out_d = 0.80 * guided_filter(gray, out_d, radius=3, eps=3e-4) + 0.20 * out_d
    out_d = np.where(sky_win > 0, np.minimum(out_d, depth_win), out_d)
    return np.clip(out_d, 0.0, 1.0).astype(np.float32), len(kept)


def estimate_depth_semantic_sam(
    rgb: np.ndarray,
    reference_depth: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> DepthResult:
    """
    Method 3 (Route 3a — Semantic Instance-Guided Depth Stratification):
    Uses SAM (facebook/sam-vit-base) on overlapping local windows to segment mountain peaks,
    distant villages, pavilions, bridges, and pine canopies into crisp object instances,
    unifying intra-object depth and boosting prominence of fine distant structures!
    """
    t0 = time.perf_counter()
    h, w, _ = rgb.shape
    _, top_sky = detect_silk_or_paper_mask(rgb)
    proc, model, name = _load_sam(config)

    total_instances = 0
    try:
        if model is None:
            refined = reference_depth.copy()
            tag = "sam-unavailable"
        else:
            aspect = w / float(h)
            if 0.62 <= aspect <= 1.75:
                refined, total_instances = _sam_refine_window(rgb, reference_depth, top_sky, proc, model, config)
                tag = f"{name} ({total_instances} instances)"
            elif aspect > 1.75:
                win_w = min(w, int(round(h * 1.25)))
                stride = max(64, int(round(win_w * 0.68)))
                starts = list(range(0, max(1, w - win_w), stride))
                if not starts or starts[-1] + win_w < w:
                    starts.append(w - win_w)

                acc = np.zeros((h, w), dtype=np.float32)
                w_acc = np.zeros((h, w), dtype=np.float32)
                for idx, x0 in enumerate(starts):
                    x1 = x0 + win_w
                    r_win, n_inst = _sam_refine_window(
                        rgb[:, x0:x1], reference_depth[:, x0:x1], top_sky[:, x0:x1], proc, model, config
                    )
                    total_instances += n_inst
                    fl = int(win_w * 0.20) if idx > 0 else 0
                    fr = int(win_w * 0.20) if idx < len(starts) - 1 else 0
                    win_1d = cosine_window_1d(win_w, fl, fr)[None, :]
                    acc[:, x0:x1] += r_win * win_1d
                    w_acc[:, x0:x1] += win_1d
                refined = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
                tag = f"{name} ({len(starts)}-tile, {total_instances} instances)"
            else:
                win_h = min(h, int(round(w * 1.25)))
                stride = max(64, int(round(win_h * 0.68)))
                starts = list(range(0, max(1, h - win_h), stride))
                if not starts or starts[-1] + win_h < h:
                    starts.append(h - win_h)

                acc = np.zeros((h, w), dtype=np.float32)
                w_acc = np.zeros((h, w), dtype=np.float32)
                for idx, y0 in enumerate(starts):
                    y1 = y0 + win_h
                    r_win, n_inst = _sam_refine_window(
                        rgb[y0:y1, :], reference_depth[y0:y1, :], top_sky[y0:y1, :], proc, model, config
                    )
                    total_instances += n_inst
                    ft = int(win_h * 0.20) if idx > 0 else 0
                    fb = int(win_h * 0.20) if idx < len(starts) - 1 else 0
                    win_1d = cosine_window_1d(win_h, ft, fb)[:, None]
                    acc[y0:y1, :] += r_win * win_1d
                    w_acc[y0:y1, :] += win_1d
                refined = (acc / np.maximum(w_acc, 1e-5)).astype(np.float32)
                tag = f"{name} ({len(starts)}-tile, {total_instances} instances)"
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    refined = normalize_robust(refined, 0.5, 99.5)
    return DepthResult(
        method_id="m3_semantic",
        label="方法3 · 语义实例引导 (SAM 实例分层)",
        depth=refined,
        raw_depth=refined,
        top_sky_mask=top_sky,
        model_name=tag,
        elapsed_s=round(time.perf_counter() - t0, 3),
        meta={"instances": total_instances},
    )
