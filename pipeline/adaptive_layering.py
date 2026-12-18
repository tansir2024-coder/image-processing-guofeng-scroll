"""
Adaptive Sharp Semantic-Instance Layering (v5)
==============================================
Implements the user's "Adaptive K-Layering (3-9 layers) + Razor-Sharp Silhouette +
Angle-Bounded Visibility Band" algorithm:

  1. `estimate_adaptive_layer_count`:
     Fits 1D Gaussian Mixture Models (EM) over non-sky depth distributions for
     K_paint in [3..7] (total K = 1 sky + K_paint in [4..8]), selecting the optimal
     layer count via BIC + multimodal depth-valley prominence + composition complexity.
     - Simple compositions (e.g. Shen Zhou Pavilion) -> 4-5 layers naturally
     - Dense multi-ridge scrolls (e.g. Qianli Jiangshan) -> 7-8 layers naturally

  2. `segment_adaptive_sharp_layers`:
     - Locks CLPD `sky` (ID 10) + top-connected aged silk cleanly to Layer 0.
     - Extracts connected object instances for CLPD `trees` (3), `building` (5),
       `bridge` (11), `boat` (8), `person` (9); each cohesive object votes as a single
       atomic unit by its bottom-20% ground contact depth -> ZERO torn trees/pavilions!
     - Snaps mountain/rock/cloud cuts to sharpest ink & Lab-chroma silhouettes.
     - Produces RAZOR-SHARP 1px anti-aliased `crisp_visible` exterior silhouettes
       combined with strictly angle-bounded occluded visibility rings (`band_px`) behind
       closer layers (so generative inpainting ONLY synthesizes what ±24° rotation can reveal!).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage

from .config import PipelineConfig
from .depth_methods.clpd_semantic import (
    ID_BOAT,
    ID_BRIDGE,
    ID_BUILDING,
    ID_PERSON,
    ID_RIVER,
    ID_SKY,
    ID_TREES,
)
from .depth_methods.common import guided_filter
from .layering import DepthLayerSpec, _extrapolate_layer_depth, _remove_tiny_islands

logger = logging.getLogger(__name__)


def _fit_1d_gmm_bic(samples: np.ndarray, k: int, n_iters: int = 24) -> Tuple[float, np.ndarray, np.ndarray]:
    """Lightweight pure-NumPy 1D EM Gaussian Mixture Model returning (BIC, sorted_means, weights)."""
    x = samples.astype(np.float64)
    n = x.size
    qs = np.linspace(0.08, 0.92, k)
    means = np.quantile(x, qs)
    vars_ = np.full(k, max(1e-3, float(np.var(x)) / max(k, 1)), dtype=np.float64)
    weights = np.full(k, 1.0 / k, dtype=np.float64)

    for _ in range(n_iters):
        # E-step
        diff = x[:, None] - means[None, :]
        std = np.sqrt(np.maximum(vars_, 1e-4))
        log_p = -0.5 * (diff / std[None, :]) ** 2 - np.log(std[None, :] * math.sqrt(2.0 * math.pi)) + np.log(
            np.maximum(weights[None, :], 1e-8)
        )
        max_lp = np.max(log_p, axis=1, keepdims=True)
        resp = np.exp(log_p - max_lp)
        resp_sum = np.sum(resp, axis=1, keepdims=True) + 1e-12
        resp /= resp_sum

        # M-step
        nk = np.sum(resp, axis=0) + 1e-8
        weights = nk / n
        means = np.sum(resp * x[:, None], axis=0) / nk
        vars_ = np.sum(resp * (x[:, None] - means[None, :]) ** 2, axis=0) / nk + 4e-4

    # Final log-likelihood & BIC
    diff = x[:, None] - means[None, :]
    std = np.sqrt(np.maximum(vars_, 1e-4))
    log_p = -0.5 * (diff / std[None, :]) ** 2 - np.log(std[None, :] * math.sqrt(2.0 * math.pi)) + np.log(
        np.maximum(weights[None, :], 1e-8)
    )
    max_lp = np.max(log_p, axis=1, keepdims=True)
    ll = float(np.sum(max_lp[:, 0] + np.log(np.sum(np.exp(log_p - max_lp), axis=1) + 1e-12)))
    num_params = 3 * k - 1
    bic = -2.0 * ll + num_params * math.log(max(n, 2))

    order = np.argsort(means)
    return bic, means[order].astype(np.float32), weights[order].astype(np.float32)


def estimate_adaptive_layer_count(
    depth: np.ndarray,
    top_sky_mask: Optional[np.ndarray] = None,
    sem_map: Optional[np.ndarray] = None,
    layout: str = "standard",
    min_layers: int = 4,
    max_layers: int = 8,
) -> Tuple[int, List[float], Dict]:
    """
    Adaptively determine the optimal layer count K in [min_layers, max_layers] and globally
    consistent sharp depth thresholds using 1D GMM-BIC + depth-gradient valley snapping:
      - Layer 0 is reserved for sky / far silk backdrop.
      - Non-sky painted regions are clustered into K_paint = K - 1 cohesive depth bands.
    """
    if top_sky_mask is not None and np.any(top_sky_mask == 0):
        valid = depth[top_sky_mask == 0].astype(np.float32)
    else:
        valid = depth.reshape(-1).astype(np.float32)

    valid = valid[valid > 0.04]
    if valid.size < 500:
        valid = depth.reshape(-1).astype(np.float32)

    step = max(1, valid.size // 24000)
    samples = valid[::step]

    # Measure structural depth complexity (gradient density + semantic class richness)
    gx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_complexity = float(np.mean(grad_mag > 0.018))

    sem_classes_present = 0
    if sem_map is not None:
        for cid in (ID_RIVER, 2, ID_TREES, 4, ID_BUILDING, ID_BOAT, ID_BRIDGE, 13):
            if float((sem_map == cid).mean()) > 0.004:
                sem_classes_present += 1

    # Evaluate candidate K_paint via BIC + minimum-separation validity
    best_k = min_layers
    best_score = float("inf")
    best_means = None
    bic_table: Dict[int, float] = {}

    k_lo = max(3, min_layers)
    k_hi = max(k_lo, min(9, max_layers))

    for k_total in range(k_lo, k_hi + 1):
        k_paint = k_total - 1
        bic, means, weights = _fit_1d_gmm_bic(samples, k_paint)
        # Reject degenerate clusters (too close or tiny weight)
        gaps = np.diff(means) if len(means) > 1 else np.array([1.0])
        min_gap_found = float(gaps.min())
        min_w_found = float(weights.min())
        penalty = 0.0
        if min_gap_found < 0.075:
            penalty += 12000.0 * (0.075 - min_gap_found)
        if min_w_found < 0.045:
            penalty += 9000.0 * (0.045 - min_w_found)

        # Mild complexity prior: encourage 6-8 layers on rich wide scrolls, 4-5 on minimalist scenes
        target_hint = 7.0 if layout == "wide-scroll" else (5.5 if layout == "tall-scroll" else 5.0)
        if sem_classes_present >= 6 or edge_complexity > 0.16:
            target_hint += 1.0
        elif sem_classes_present <= 4 and edge_complexity < 0.09:
            target_hint -= 0.7
        complexity_reg = 180.0 * ((k_total - target_hint) ** 2)

        score = bic + penalty + complexity_reg
        bic_table[k_total] = round(score, 1)
        if score < best_score:
            best_score = score
            best_k = k_total
            best_means = means

    # Build sharp valley-snapped thresholds for best_k layers:
    # Layer 0 = [0.0, sky_cut], Layers 1..best_k-1 split painted regions along GMM midpoints snapped to gradient peaks!
    sky_cut = max(0.055, min(0.14, float(np.quantile(samples, 0.06))))
    raw_cuts = [sky_cut]
    if best_means is not None and len(best_means) > 1:
        gmm_mids = 0.5 * (best_means[:-1] + best_means[1:])
        q_mids = np.quantile(samples, np.linspace(0.0, 1.0, best_k)[1:-1])
        blended = 0.65 * gmm_mids + 0.35 * q_mids
        raw_cuts.extend([float(v) for v in blended])

    hist, bin_edges = np.histogram(valid, bins=128, range=(0.0, 1.0))
    grad_hist, _ = np.histogram(depth, bins=128, range=(0.0, 1.0), weights=grad_mag)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    valley_score = (grad_hist / (grad_hist.max() + 1e-6)) - 0.35 * (hist / (hist.max() + 1e-6))

    thresholds = [0.0]
    for idx, t in enumerate(raw_cuts):
        if idx == 0:
            thresholds.append(float(t))
            continue
        win = np.abs(bin_centers - t) <= 0.038
        if np.any(win):
            best_bin = int(np.argmax(np.where(win, valley_score, -1e9)))
            thresholds.append(float(bin_centers[best_bin]))
        else:
            thresholds.append(float(t))
    thresholds.append(1.0001)

    min_sep = 0.048 if best_k >= 7 else 0.060
    for i in range(1, len(thresholds) - 1):
        thresholds[i] = max(thresholds[i], thresholds[i - 1] + min_sep)
        thresholds[i] = min(thresholds[i], thresholds[-1] - min_sep * (len(thresholds) - 1 - i))

    meta = {
        "adaptiveK": best_k,
        "layout": layout,
        "edgeComplexity": round(edge_complexity, 4),
        "semanticRichness": sem_classes_present,
        "bicScores": bic_table,
        "thresholds": [round(t, 4) for t in thresholds],
    }
    logger.info(
        "[AdaptiveLayering] Selected K=%d layers (layout=%s, edgeComplex=%.3f, semClasses=%d) -> %s",
        best_k, layout, edge_complexity, sem_classes_present, meta["thresholds"],
    )
    return best_k, thresholds, meta


def _sharp_edge_snapped_depth(depth: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """
    Multi-scale Lab + ink edge-preserving filtering so layer cuts snap strictly onto
    mountain ridges, tree silhouettes, and pavilion roofs (never muddy mid-slope bands).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide = (0.58 * gray + 0.42 * np.clip(np.abs(lab[..., 2] - 128.0) / 52.0, 0.0, 1.0)).astype(np.float32)
    seg_d = depth.astype(np.float32).copy()
    for r, eps in ((10, 1.0e-3), (6, 4.0e-4), (3, 1.5e-4)):
        seg_d = guided_filter(guide, seg_d, radius=r, eps=eps)
    return np.clip(seg_d, 0.0, 1.0).astype(np.float32)


def _apply_atomic_object_voting(
    label_map: np.ndarray,
    depth: np.ndarray,
    sem_map: Optional[np.ndarray],
    thresholds: List[float],
    num_layers: int,
) -> np.ndarray:
    """
    Semantic-instance cohesive voting:
    Every connected tree cluster, building/pavilion, bridge, boat, or human figure votes
    by its bottom-20% ground contact depth so the ENTIRE object lands cleanly in ONE layer
    (zero split trees or sheared pavilions!).
    """
    if sem_map is None:
        return label_map
    h, w = label_map.shape
    sem = sem_map if sem_map.shape == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)
    out = label_map.copy()

    # Force CLPD sky (ID 10) into Layer 0
    out[sem == ID_SKY] = 0

    atomic_classes = [
        (ID_TREES, 48, 0.22),
        (ID_BUILDING, 24, 0.30),
        (ID_BRIDGE, 32, 0.30),
        (ID_BOAT, 20, 0.40),
        (ID_PERSON, 16, 0.40),
    ]
    for cid, min_px, root_frac in atomic_classes:
        mask = (sem == cid).astype(np.uint8)
        if mask.sum() < min_px:
            continue
        if cid == ID_TREES:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for comp_id in range(1, num_cc):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            # Don't merge gigantic spanning forest strips into one flat layer
            if cid == ID_TREES and area > int(0.18 * h * w):
                continue
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

            inst = cc_labels[y : y + bh, x : x + bw] == comp_id
            # Contact depth from bottom root_frac of the instance
            rh = max(2, int(round(bh * root_frac)))
            root_m = np.zeros_like(inst, dtype=bool)
            root_m[bh - rh :, :] = inst[bh - rh :, :]
            if root_m.sum() < 6:
                root_m = inst
            contact_d = float(np.percentile(depth[y : y + bh, x : x + bw][root_m], 72))

            # Map contact_d into layer index 1..num_layers-1
            assigned_layer = 1
            for li in range(1, num_layers):
                if contact_d >= thresholds[li]:
                    assigned_layer = li
            patch = out[y : y + bh, x : x + bw]
            patch[inst] = assigned_layer

    return out


def segment_adaptive_sharp_layers(
    depth: np.ndarray,
    rgb: np.ndarray,
    config: PipelineConfig,
    thresholds: List[float],
    num_layers: int,
    top_sky_mask: Optional[np.ndarray] = None,
    sem_map: Optional[np.ndarray] = None,
    max_angle_deg: float = 24.0,
) -> Tuple[List[DepthLayerSpec], np.ndarray]:
    """
    Sharp v5 Adaptive Layer Segmentation:
      1. Cuts layers along razor-sharp ink & Lab-chroma silhouettes + atomic CLPD object voting
      2. Computes angle-bounded narrow visibility rings (`band_px` sized strictly to max_angle_deg)
         so generative inpainting ONLY synthesizes pixels that can actually become visible!
      3. Builds TWO exact alphas:
         - `crisp_visible`: 1-pixel razor-sharp ink cutout silhouette (used on ALL visible exterior
           edges facing farther layers in Apple Cutout & 2.5D Hybrid modes!)
         - `render_alpha`: razor-sharp on exterior edges facing farther layers (`i-1`), seamlessly
           extended ONLY under closer occluders (`i+1`) for zero-hole ±24° parallax!
    """
    h, w = depth.shape
    seg_depth = _sharp_edge_snapped_depth(depth, rgb)

    label_map = np.zeros((h, w), dtype=np.int32)
    for i in range(num_layers):
        lo, hi = thresholds[i], thresholds[i + 1]
        label_map[(seg_depth >= lo) & (seg_depth < hi)] = i
    label_map[seg_depth >= thresholds[-2]] = num_layers - 1

    # Apply atomic semantic object cohesion (whole trees/pavilions/bridges/boats stay intact!)
    label_map = _apply_atomic_object_voting(label_map, depth, sem_map, thresholds, num_layers)

    if top_sky_mask is not None:
        label_map[top_sky_mask > 0] = 0

    min_pixels = max(64, int(h * w * min(config.min_component_ratio, 0.0012)))
    label_map = _remove_tiny_islands(label_map, num_layers, min_pixels)

    # Exact angle-bounded narrow visibility ring width (px) for ±max_angle_deg rotation!
    # At max yaw 24 deg with depthScale=0.46, max relative shift per layer band is ~34-46px at 1024px
    scale_ref = max(h, w) / 1024.0
    angle_factor = math.tan(math.radians(max_angle_deg)) / math.tan(math.radians(24.0))
    band_r = int(np.clip(round(40.0 * angle_factor * scale_ref), 22, 54))
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1))
    seam_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    sharp_guide = (0.65 * gray + 0.35 * np.clip(np.abs(lab[..., 2] - 128.0) / 56.0, 0.0, 1.0)).astype(np.float32)

    layers: List[DepthLayerSpec] = []
    for i in range(num_layers):
        visible = (label_map == i).astype(np.uint8)
        closer = (label_map > i).astype(np.uint8)

        # Strict angle-bounded narrow occlusion ring behind closer layers
        visible_dilated = cv2.dilate(visible, band_kernel, iterations=1)
        narrow_band = (visible_dilated & closer).astype(np.uint8)

        if i == 0:
            # Layer 0 covers full canvas (so Exploded View has complete backdrop),
            # while generative SD detail focuses on the narrow visibility ring!
            support = np.ones((h, w), dtype=np.uint8)
            inpaint_mask = cv2.dilate(closer, small_kernel, iterations=1)
        else:
            support = np.clip(visible | narrow_band, 0, 1).astype(np.uint8)
            inpaint_mask = cv2.dilate(narrow_band, small_kernel, iterations=1) & support
            seam = cv2.dilate(closer, seam_kernel)
            inpaint_mask = np.where((visible == 1) & (seam == 0), 0, inpaint_mask).astype(np.uint8)

        if i == 0:
            render_alpha = np.ones((h, w), dtype=np.float32)
            crisp_visible = np.ones((h, w), dtype=np.float32)
            silhouette_rim = np.zeros((h, w), dtype=np.float32)
        else:
            # 1. RAZOR-SHARP 1px ink-snapped cutout silhouette for ALL exterior edges facing farther layers!
            vis_f = visible.astype(np.float32)
            vis_matted = guided_filter(sharp_guide, vis_f, radius=2, eps=1.5e-4)
            # Steep contrast ramp -> crisp 1-2px ink-sharp edge, ZERO fuzzy halo!
            crisp_visible = np.clip((vis_matted - 0.34) / 0.32, 0.0, 1.0).astype(np.float32)

            # 2. Render alpha: razor-sharp on exterior silhouette facing Layer i-1,
            #    while seamlessly extending ONLY into the narrow hidden band underneath Layer i+1!
            band_f = cv2.GaussianBlur(narrow_band.astype(np.float32), (0, 0), sigmaX=1.2)
            render_alpha = np.clip(np.maximum(crisp_visible, band_f), 0.0, 1.0).astype(np.float32)
            # Ensure solid interior pixels stay 100% opaque
            core_vis = cv2.erode(visible, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            render_alpha = np.maximum(render_alpha, core_vis.astype(np.float32))

            # Crisp 1-2px gold rim highlight for Exploded View / paper-cut contour
            vis_bin = (crisp_visible > 0.50).astype(np.uint8)
            rim = cv2.morphologyEx(vis_bin, cv2.MORPH_GRADIENT, rim_kernel).astype(np.float32)
            silhouette_rim = np.clip(cv2.GaussianBlur(rim, (0, 0), sigmaX=0.6), 0.0, 1.0).astype(np.float32)

        if np.any(visible):
            d_vals = depth[visible == 1]
            d_min, d_max, d_mean = float(d_vals.min()), float(d_vals.max()), float(d_vals.mean())
        else:
            d_min = float(thresholds[i])
            d_max = float(min(1.0, thresholds[i + 1]))
            d_mean = 0.5 * (d_min + d_max)

        known_clean = (visible == 1) & (inpaint_mask == 0)
        layer_depth = _extrapolate_layer_depth(
            depth,
            known_mask=known_clean,
            fill_mask=~known_clean,
            fallback_val=d_mean,
        )
        margin = 0.030
        layer_depth = np.clip(layer_depth, max(0.0, d_min - margin), min(1.0, d_max + margin))

        # Store narrow_band mask in synthesized_mask (highlights exact angle-bounded generated band!)
        synth_src = narrow_band if i > 0 else inpaint_mask
        synthesized_mask = cv2.GaussianBlur(synth_src.astype(np.float32), (0, 0), sigmaX=1.2)

        layers.append(
            DepthLayerSpec(
                index=i,
                depth_min=d_min,
                depth_max=d_max,
                depth_mean=d_mean,
                visible_mask=visible,
                crisp_visible=crisp_visible,
                silhouette_rim=silhouette_rim,
                render_alpha=render_alpha,
                inpaint_mask=inpaint_mask,
                synthesized_mask=np.clip(synthesized_mask, 0.0, 1.0),
                layer_depth=layer_depth,
            )
        )

    return layers, label_map
