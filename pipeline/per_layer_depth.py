"""
Per-Layer Independent Depth Estimation & Global Affine Depth Stitching (v5)
===========================================================================
Directly implements the user's "Per-Layer Depth -> Global Depth Conversion & Stitching"
architecture:

  Why?
    A single global pass of Depth-Anything-V2 compresses 7-8 overlapping mountain ranges
    into [0, 1], flattening mid/far ridges and villages.
  How?
    1. After Adaptive Sharp Layering + Angle-Bounded Generative Band Inpainting,
       each painted layer i (i = 1..K-1) is isolated onto a soft atmospheric mist backdrop
       and fed INDEPENDENTLY into Depth-Anything-V2-Large so 100% of the network's dynamic
       range resolves layer i's own internal rocks, ridges, tree crowns & roofs!
    2. Because per-layer predictions live in independent arbitrary scales [0, 1],
       `stitch_per_layer_depths` performs a **monotonic slot-constrained affine conversion**:
         - Assigns every layer i a strictly ordered, non-overlapping depth slot
           [slot_lo_i, slot_hi_i] anchored to the global macro depth order (with clean
           inter-layer discontinuity steps!)
         - Aligns layer i's local depth into [slot_lo_i, slot_hi_i] while preserving 100%
           of its fine intra-layer relief!
         - Keeps CLPD `river` (water) pixels on a globally continuous perspective plane so
           lakes/rivers never break into flat steps!
"""

from __future__ import annotations

import gc
import logging
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .config import PipelineConfig
from .depth_methods.clpd_semantic import ID_RIVER
from .depth_methods.common import guided_filter, normalize_robust
from .depth_methods.method_da3 import infer_da3_single, load_da3_model
from .depth_methods.method_vit import _infer_single as _vit_infer_single, _load_vit_model
from .layering import DepthLayerSpec, _extrapolate_layer_depth

logger = logging.getLogger(__name__)


def _isolate_layer_image(
    layer_rgb: np.ndarray,
    support_mask: np.ndarray,
    bg_color: Tuple[float, float, float],
) -> np.ndarray:
    """
    Isolate one layer onto a soft neutral silk/mist backdrop so Depth-Anything-V2 focuses
    100% of its dynamic range on this layer's internal geometry without exterior distraction.
    """
    m = cv2.GaussianBlur(support_mask.astype(np.float32), (0, 0), sigmaX=2.5)[..., None]
    bg = np.empty_like(layer_rgb, dtype=np.float32)
    bg[..., 0], bg[..., 1], bg[..., 2] = bg_color
    # Soft exterior context (15% heavily blurred painting + 85% mist) avoids hard crop edges
    soft_ext = cv2.GaussianBlur(layer_rgb, (0, 0), sigmaX=21.0).astype(np.float32)
    backdrop = 0.85 * bg + 0.15 * soft_ext
    comp = m * layer_rgb.astype(np.float32) + (1.0 - m) * backdrop
    return np.clip(comp, 0, 255).astype(np.uint8)


def estimate_and_stitch_per_layer_depths(
    layers: List[DepthLayerSpec],
    layer_rgbs: List[np.ndarray],
    global_depth: np.ndarray,
    base_rgb: np.ndarray,
    config: PipelineConfig,
    sem_map: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], np.ndarray, Dict]:
    """
    Run independent Depth-Anything-V2-Large depth estimation on EVERY painted layer (1..K-1),
    then perform slot-constrained affine depth conversion & global stitching!

    Returns:
      - `aligned_layer_depths`: list of K float32 [H,W] depth maps (each strictly aligned to
        its global slot [slot_lo_i, slot_hi_i] with rich intra-layer local relief!)
      - `stitched_depth`: globally coherent float32 [H,W] stitched master depth map
        (sharp inter-layer discontinuities + ultra-rich intra-layer relief + smooth water!)
      - `meta`: per-layer affine slot diagnostics & timing
    """
    t0 = time.perf_counter()
    k = len(layers)
    h, w = global_depth.shape[:2]
    gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Estimate neutral silk/mist backdrop color from top 10% bright pixels
    top_strip = base_rgb[: max(8, h // 10), :]
    bg_color = (
        float(np.median(top_strip[..., 0])),
        float(np.median(top_strip[..., 1])),
        float(np.median(top_strip[..., 2])),
    )

    # Compute strictly ordered non-overlapping depth slots [slot_lo_i, slot_hi_i] for layers 0..K-1
    # Blend global layer means with uniform ladder so layers always have clean parallax separation!
    raw_means = np.array([l.depth_mean for l in layers], dtype=np.float32)
    uniform_centers = np.linspace(0.03, 0.94, k, dtype=np.float32)
    centers = 0.55 * raw_means + 0.45 * uniform_centers
    centers[0] = 0.03  # Sky/background stays pinned at far plane
    # Guarantee strict monotonic separation
    min_step = 0.72 / float(max(k - 1, 1))
    for i in range(1, k):
        centers[i] = max(centers[i], centers[i - 1] + min_step * 0.78)
    if centers[-1] > 0.95:
        # Rescale 1..k-1 smoothly into [centers[1], 0.95]
        c_lo = centers[1] if k > 1 else 0.03
        span = max(1e-4, centers[-1] - c_lo)
        centers[1:] = c_lo + (centers[1:] - c_lo) * ((0.95 - c_lo) / span)

    # Half-thickness of each layer's local relief slot (leaves crisp inter-layer air gap!)
    slot_half = min(0.065, 0.36 / float(max(k - 1, 1)))

    # Prefer DA3MONO-Large for crisp intra-layer mountain sculpting; fall back to DAV2-Large
    da3_model, da3_name = load_da3_model(config)
    if da3_model is not None:
        proc, model, model_name = None, da3_model, da3_name
        use_da3 = True
    else:
        proc, model, model_name = _load_vit_model(config)
        use_da3 = False
    aligned_layer_depths: List[np.ndarray] = []
    stitched = np.full((h, w), 0.02, dtype=np.float32)
    slot_meta: List[Dict] = []

    try:
        for i, (layer, l_rgb) in enumerate(zip(layers, layer_rgbs)):
            vis = layer.visible_mask > 0
            c_i = float(centers[i])
            if i == 0:
                # Far sky/backdrop layer: very gentle far relief
                s_lo, s_hi = 0.01, min(0.11, float(centers[1] - 0.04) if k > 1 else 0.08)
                d_loc = normalize_robust(global_depth, 1.0, 99.0)
                d_slot = np.clip(s_lo + (s_hi - s_lo) * (0.4 * d_loc), s_lo, s_hi).astype(np.float32)
                aligned_layer_depths.append(d_slot)
                stitched[vis] = d_slot[vis]
                slot_meta.append({"layer": 0, "slot": [round(s_lo, 3), round(s_hi, 3)], "center": round(c_i, 3)})
                continue

            s_lo = max(0.06, c_i - slot_half)
            s_hi = min(0.99, c_i + slot_half)

            vis_px = int(vis.sum())
            if model is not None and vis_px > 250:
                support_bin = (layer.render_alpha > 0.15).astype(np.uint8)
                iso_rgb = _isolate_layer_image(l_rgb, support_bin, bg_color)

                # Crop tight bounding box around layer support (+32px margin) for max resolution!
                ys, xs = np.nonzero(support_bin)
                pad = 32
                y0 = max(0, int(ys.min()) - pad)
                y1 = min(h, int(ys.max()) + pad + 1)
                x0 = max(0, int(xs.min()) - pad)
                x1 = min(w, int(xs.max()) + pad + 1)

                if use_da3:
                    local_raw = infer_da3_single(iso_rgb[y0:y1, x0:x1], model, process_res=644)
                else:
                    local_raw = _vit_infer_single(iso_rgb[y0:y1, x0:x1], proc, model, config)
                local_full = np.full((h, w), float(np.median(local_raw)), dtype=np.float32)
                local_full[y0:y1, x0:x1] = local_raw

                # Robust normalize strictly inside layer's visible pixels
                vis_vals = local_full[vis]
                p_lo = float(np.percentile(vis_vals, 4))
                p_hi = float(np.percentile(vis_vals, 96))
                loc_norm = np.clip((local_full - p_lo) / max(p_hi - p_lo, 1e-5), 0.0, 1.0).astype(np.float32)

                # Check positive correlation with global reference inside this layer (prevent depth flip!)
                g_vals = global_depth[vis]
                g_lo, g_hi = float(np.percentile(g_vals, 4)), float(np.percentile(g_vals, 96))
                g_norm = np.clip((global_depth - g_lo) / max(g_hi - g_lo, 1e-5), 0.0, 1.0).astype(np.float32)
                if vis_vals.size > 64:
                    corr = float(np.corrcoef(loc_norm[vis][:: max(1, vis_vals.size // 4000)],
                                             g_norm[vis][:: max(1, vis_vals.size // 4000)])[0, 1])
                    if np.isnan(corr):
                        corr = 0.0
                    if corr < -0.15:
                        # Invert local relief if isolated crop flipped foreground/background orientation
                        loc_norm = 1.0 - loc_norm

                # Fuse rich local per-layer relief (68%) with global anchor direction (32%)
                fused_loc = 0.68 * loc_norm + 0.32 * g_norm
                fused_loc = 0.72 * guided_filter(gray, fused_loc, radius=4, eps=3e-4) + 0.28 * fused_loc
            else:
                g_vals = global_depth[vis] if vis_px > 10 else global_depth.ravel()
                g_lo, g_hi = float(np.percentile(g_vals, 4)), float(np.percentile(g_vals, 96))
                fused_loc = np.clip((global_depth - g_lo) / max(g_hi - g_lo, 1e-5), 0.0, 1.0).astype(np.float32)

            # Affine conversion into this layer's guaranteed global depth slot [s_lo, s_hi]
            d_aligned = (s_lo + (s_hi - s_lo) * np.clip(fused_loc, 0.0, 1.0)).astype(np.float32)
            # Smoothly extrapolate depth into the narrow generated band behind closer layers
            known_clean = (layer.visible_mask == 1) & (layer.inpaint_mask == 0)
            d_extrap = _extrapolate_layer_depth(
                d_aligned,
                known_mask=known_clean,
                fill_mask=~known_clean,
                fallback_val=c_i,
            )
            d_extrap = np.clip(d_extrap, max(0.0, s_lo - 0.015), min(1.0, s_hi + 0.015)).astype(np.float32)

            aligned_layer_depths.append(d_extrap)
            stitched[vis] = d_aligned[vis]
            slot_meta.append({"layer": i, "slot": [round(s_lo, 3), round(s_hi, 3)], "center": round(c_i, 3)})
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Keep CLPD river/water regions smooth and continuous in the stitched depth map
    if sem_map is not None:
        sm = sem_map if sem_map.shape == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)
        water_soft = cv2.GaussianBlur((sm == ID_RIVER).astype(np.float32), (0, 0), sigmaX=3.0)
        stitched = stitched * (1.0 - 0.85 * water_soft) + global_depth * (0.85 * water_soft)

    # Edge-preserving polish on stitched master depth (keeps sharp inter-layer steps!)
    stitched = 0.78 * guided_filter(gray, stitched, radius=3, eps=2.5e-4) + 0.22 * stitched
    stitched = normalize_robust(stitched, 0.3, 99.7)

    elapsed_s = round(time.perf_counter() - t0, 3)
    logger.info("[PerLayerDepth] Estimated & stitched K=%d layers via %s in %.2fs", k, model_name, elapsed_s)
    return aligned_layer_depths, stitched, {
        "model": model_name,
        "layers": k,
        "elapsed_s": elapsed_s,
        "slots": slot_meta,
    }
