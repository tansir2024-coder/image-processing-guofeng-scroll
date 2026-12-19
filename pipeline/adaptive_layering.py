"""
Solid Sculptural Adaptive Layering (v6 — Best of CLPD Fine-Tuned Semantics + Teammate Cohesive Layering)
========================================================================================================
Addresses all visual audit findings across Qianli Jiangshan, Xishan, Zaochun, and Shen Zhou Pavilion:

  1. `estimate_adaptive_layer_count`:
     Selects K in [3, 5] clean sculptural strata via 1D GMM-BIC + depth-valley snapping
     (eliminates thin 7-8 layer onion-ring spaghetti fragmentation!).
       - Minimalist / vertical compositions -> 3-4 clean strata
       - Dense wide scrolls (Qianli Jiangshan) -> 5 clean strata

  2. `build_cohesive_global_label_map`:
     Computed ONCE globally across the full scroll (eliminating vertical multi-zone seams!):
       - Locks CLPD `sky` (ID 10), top silk, and flat canvas mounting borders cleanly to Layer 0.
       - Atomic CLPD object voting: whole trees, pavilions/buildings, bridges, boats, people
         vote by bottom ground-contact depth so ZERO objects tear across layers.
       - Cohesive SLIC rock/mountain voting (inspired by teammate `ink_layers`): mountain masses
         stay solid sculptural slabs instead of horizontal slices.
       - Anti-confetti cleanup (min_area >= 0.50%) + small enclosed interior hole filling (< 2.2%)
         so every layer cutout is solid and clean (zero floating specks, zero Swiss-cheese holes!).

  3. `segment_adaptive_sharp_layers`:
     - Uses an 8px foreground-ink bleed-guard dilation along closer boundaries BEFORE LaMa/SD
       inpainting -> ZERO dark willow/cliff ghost smears when rotating +/-22 deg!
     - Wide 56px angle-bounded visibility band sized for smooth +/-22 deg parallax.
     - Razor-sharp 1px `crisp_visible` exterior silhouettes.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import PipelineConfig
from .depth_methods.clpd_semantic import (
    ID_BOAT,
    ID_BRIDGE,
    ID_BUILDING,
    ID_CLOUDS,
    ID_MOUNTAIN,
    ID_PERSON,
    ID_RIVER,
    ID_ROCK,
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
        diff = x[:, None] - means[None, :]
        std = np.sqrt(np.maximum(vars_, 1e-4))
        log_p = (
            -0.5 * (diff / std[None, :]) ** 2
            - np.log(std[None, :] * math.sqrt(2.0 * math.pi))
            + np.log(np.maximum(weights[None, :], 1e-8))
        )
        max_lp = np.max(log_p, axis=1, keepdims=True)
        resp = np.exp(log_p - max_lp)
        resp /= np.sum(resp, axis=1, keepdims=True) + 1e-12

        nk = np.sum(resp, axis=0) + 1e-8
        weights = nk / n
        means = np.sum(resp * x[:, None], axis=0) / nk
        vars_ = np.sum(resp * (x[:, None] - means[None, :]) ** 2, axis=0) / nk + 4e-4

    diff = x[:, None] - means[None, :]
    std = np.sqrt(np.maximum(vars_, 1e-4))
    log_p = (
        -0.5 * (diff / std[None, :]) ** 2
        - np.log(std[None, :] * math.sqrt(2.0 * math.pi))
        + np.log(np.maximum(weights[None, :], 1e-8))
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
    min_layers: int = 3,
    max_layers: int = 5,
) -> Tuple[int, List[float], Dict]:
    """
    Adaptively determine the optimal sculptural layer count K in [3, 5] and globally
    consistent sharp depth thresholds using 1D GMM-BIC + depth-gradient valley snapping:
      - Layer 0: sky / far backdrop / mounting frame
      - Layers 1..K-1: 2..4 cohesive solid foreground/midground sculptural strata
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

    gx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_complexity = float(np.mean(grad_mag > 0.018))

    sem_classes_present = 0
    if sem_map is not None:
        for cid in (ID_RIVER, ID_MOUNTAIN, ID_TREES, 4, ID_BUILDING, ID_BOAT, ID_BRIDGE, ID_ROCK):
            if float((sem_map == cid).mean()) > 0.004:
                sem_classes_present += 1

    best_k = min_layers
    best_score = float("inf")
    best_means = None
    bic_table: Dict[int, float] = {}

    k_lo = max(3, min_layers)
    k_hi = max(k_lo, min(6, max_layers))

    for k_total in range(k_lo, k_hi + 1):
        k_paint = max(2, k_total - 1)
        bic, means, weights = _fit_1d_gmm_bic(samples, k_paint)
        gaps = np.diff(means) if len(means) > 1 else np.array([1.0])
        min_gap_found = float(gaps.min())
        min_w_found = float(weights.min())
        penalty = 0.0
        if min_gap_found < 0.11:
            penalty += 14000.0 * (0.11 - min_gap_found)
        if min_w_found < 0.075:
            penalty += 10000.0 * (0.075 - min_w_found)

        # Sweet spot: 5 layers on dense wide scrolls (Qianli Jiangshan), 4 on rich scrolls/pavilions
        target_hint = 5.0 if layout == "wide-scroll" else 4.0
        if sem_classes_present <= 3 and edge_complexity < 0.08:
            target_hint = max(3.0, target_hint - 0.8)
        complexity_reg = 450.0 * ((k_total - target_hint) ** 2)

        score = bic + penalty + complexity_reg
        bic_table[k_total] = round(score, 1)
        if score < best_score:
            best_score = score
            best_k = k_total
            best_means = means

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
        win = np.abs(bin_centers - t) <= 0.045
        if np.any(win):
            best_bin = int(np.argmax(np.where(win, valley_score, -1e9)))
            thresholds.append(float(bin_centers[best_bin]))
        else:
            thresholds.append(float(t))
    thresholds.append(1.0001)

    min_sep = 0.095 if best_k <= 4 else 0.078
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
        "[AdaptiveLayering] Selected cohesive K=%d layers (layout=%s, edgeComplex=%.3f, semClasses=%d) -> %s",
        best_k, layout, edge_complexity, sem_classes_present, meta["thresholds"],
    )
    return best_k, thresholds, meta


def _detect_canvas_frame_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Detect flat mounting borders (cream/paper frames around museum scans like Shen Zhou Pavilion)
    touching the outer 3.5% rim so borders lock cleanly to Layer 0 instead of jutting forward.
    """
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    rim_w = max(4, int(round(min(h, w) * 0.032)))
    rim = np.zeros((h, w), dtype=np.uint8)
    rim[:rim_w, :] = 1
    rim[-rim_w:, :] = 1
    rim[:, :rim_w] = 1
    rim[:, -rim_w:] = 1

    # Flat bright paper/silk strips strictly inside the outer rim
    flat_bright = ((grad < 0.055) & (gray > 0.52) & (rim > 0)).astype(np.uint8)
    # Only keep pixels connected to the absolute 1px outer image border
    seed = np.zeros((h, w), dtype=np.uint8)
    seed[0, :] = flat_bright[0, :]
    seed[-1, :] = flat_bright[-1, :]
    seed[:, 0] = flat_bright[:, 0]
    seed[:, -1] = flat_bright[:, -1]

    num_cc, cc = cv2.connectedComponents(flat_bright, connectivity=4)
    border_ids = set(np.unique(cc[seed > 0]).tolist()) - {0}
    if not border_ids:
        return np.zeros((h, w), dtype=np.uint8)
    frame = np.isin(cc, list(border_ids)).astype(np.uint8)
    return frame


def _sharp_edge_snapped_depth(depth: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide = (0.58 * gray + 0.42 * np.clip(np.abs(lab[..., 2] - 128.0) / 52.0, 0.0, 1.0)).astype(np.float32)
    seg_d = depth.astype(np.float32).copy()
    for r, eps in ((12, 1.2e-3), (6, 4.0e-4), (3, 1.5e-4)):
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
    Every connected tree cluster, building/pavilion, bridge, boat, or person votes by its
    bottom ground-contact depth so the ENTIRE object lands cleanly in ONE layer.
    """
    if sem_map is None:
        return label_map
    h, w = label_map.shape
    sem = sem_map if sem_map.shape == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)
    out = label_map.copy()
    # Lock CLPD sky AND any CLPD clouds connected to sky / upper half to Layer 0!
    sky_or_cloud = ((sem == ID_SKY) | (sem == ID_CLOUDS)).astype(np.uint8)
    _, sc_cc = cv2.connectedComponents(sky_or_cloud, connectivity=8)
    top_sc_ids = set(np.unique(sc_cc[0, :]).tolist()) - {0}
    sky_connected = np.isin(sc_cc, list(top_sc_ids)) if top_sc_ids else (sem == ID_SKY)
    out[(sem == ID_SKY) | sky_connected] = 0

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
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for comp_id in range(1, num_cc):
            area = int(stats[comp_id, cv2.CC_STAT_AREA])
            if area < min_px:
                continue
            if cid == ID_TREES and area > int(0.22 * h * w):
                continue
            x = int(stats[comp_id, cv2.CC_STAT_LEFT])
            y = int(stats[comp_id, cv2.CC_STAT_TOP])
            bw = int(stats[comp_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[comp_id, cv2.CC_STAT_HEIGHT])

            inst = cc_labels[y : y + bh, x : x + bw] == comp_id
            rh = max(2, int(round(bh * root_frac)))
            root_m = np.zeros_like(inst, dtype=bool)
            root_m[bh - rh :, :] = inst[bh - rh :, :]
            if root_m.sum() < 6:
                root_m = inst
            contact_d = float(np.percentile(depth[y : y + bh, x : x + bw][root_m], 72))

            assigned_layer = 1
            for li in range(1, num_layers):
                if contact_d >= thresholds[li]:
                    assigned_layer = li
            patch = out[y : y + bh, x : x + bw]
            patch[inst] = assigned_layer

    return out


def _apply_slic_cohesive_voting(
    label_map: np.ndarray,
    slic_labels: Optional[np.ndarray],
    sem_map: Optional[np.ndarray],
    num_layers: int,
) -> np.ndarray:
    """
    Teammate-inspired cohesive rock/mountain slab voting:
    For non-sky, non-water SLIC regions that are reasonably localized (< 14% of canvas),
    if a single layer owns >= 55% of the region, unify the minor fragments inside that
    SLIC region so mountain ridges & boulders stay solid slabs instead of ragged stripes.
    """
    if slic_labels is None:
        return label_map
    h, w = label_map.shape
    slic = (
        slic_labels
        if slic_labels.shape == (h, w)
        else cv2.resize(slic_labels.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
    )
    sem = None
    if sem_map is not None:
        sem = sem_map if sem_map.shape == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)

    out = label_map.copy()
    max_region_px = int(h * w * 0.14)
    min_region_px = max(120, int(h * w * 0.0015))

    for rid in np.unique(slic):
        if rid <= 0:
            continue
        rm = slic == rid
        area = int(rm.sum())
        if area < min_region_px or area > max_region_px:
            continue
        # Don't override pure sky or water regions
        if sem is not None:
            if float(((sem == ID_SKY) | (sem == ID_RIVER))[rm].mean()) > 0.55:
                continue
        vals = out[rm]
        counts = np.bincount(vals, minlength=num_layers)
        major = int(np.argmax(counts))
        if major > 0 and counts[major] / float(area) >= 0.56:
            # Preserve atomic buildings/bridges/boats inside the region
            if sem is not None:
                protected = np.isin(sem, [ID_BUILDING, ID_BRIDGE, ID_BOAT, ID_PERSON, ID_SKY])
                out[rm & (~protected)] = major
            else:
                out[rm] = major
    return out


def _fill_enclosed_layer_holes(
    label_map: np.ndarray,
    num_layers: int,
    max_hole_ratio: float = 0.022,
) -> np.ndarray:
    """
    Teammate-inspired solid cutout refinement:
    Fills small enclosed interior holes (< 2.2% of canvas) inside foreground/midground
    layers so layers never look like hollow Swiss-cheese lace when exploded or rotated.
    """
    h, w = label_map.shape
    max_hole_px = max(200, int(h * w * max_hole_ratio))
    out = label_map.copy()

    # Work from nearest to farthest so closer objects stay intact while filling holes behind/within
    for li in range(num_layers - 1, 0, -1):
        # Pixels belonging to layer li OR closer (solid front silhouette)
        solid = (out >= li).astype(np.uint8)
        inv = (1 - solid).astype(np.uint8)
        num_cc, cc, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        for cid in range(1, num_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area > max_hole_px:
                continue
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            # Only fill truly enclosed interior holes (not touching the canvas exterior)
            if x == 0 or y == 0 or (x + bw) >= w or (y + bh) >= h:
                continue
            hole_mask = cc == cid
            out[hole_mask] = li

    # Smooth jagged 1-2px staircase contours per layer via morphological opening+closing
    k_smooth = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for li in range(num_layers - 1, 0, -1):
        m = (out == li).astype(np.uint8)
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_smooth)
        # Only adopt closed pixels that were farther (never steal from closer layers)
        adopt = (closed == 1) & (out < li)
        out[adopt] = li
    return out


def build_cohesive_global_label_map(
    depth: np.ndarray,
    rgb: np.ndarray,
    thresholds: List[float],
    num_layers: int,
    top_sky_mask: Optional[np.ndarray] = None,
    sem_map: Optional[np.ndarray] = None,
    slic_labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build ONE globally consistent, solid, anti-confetti label map across the entire painting.
    Slicing this global map per zone guarantees ZERO vertical seams across partitioned scrolls!
    """
    h, w = depth.shape
    seg_depth = _sharp_edge_snapped_depth(depth, rgb)

    label_map = np.zeros((h, w), dtype=np.int32)
    for i in range(num_layers):
        lo, hi = thresholds[i], thresholds[i + 1]
        label_map[(seg_depth >= lo) & (seg_depth < hi)] = i
    label_map[seg_depth >= thresholds[-2]] = num_layers - 1

    # 1. Cohesive SLIC mountain/rock slab voting
    label_map = _apply_slic_cohesive_voting(label_map, slic_labels, sem_map, num_layers)

    # 2. Atomic CLPD object voting (trees, pavilions, bridges, boats, people stay 100% intact!)
    label_map = _apply_atomic_object_voting(label_map, depth, sem_map, thresholds, num_layers)

    # 3. Lock sky, sky-connected CLPD clouds/haze & museum mounting frame borders cleanly to Layer 0
    sky_lock = np.zeros((h, w), dtype=np.uint8)
    if top_sky_mask is not None:
        sky_lock |= (top_sky_mask > 0).astype(np.uint8)
    if sem_map is not None:
        sm = sem_map if sem_map.shape == (h, w) else cv2.resize(sem_map, (w, h), interpolation=cv2.INTER_NEAREST)
        sky_cloud = ((sm == ID_SKY) | (sm == ID_CLOUDS) | (sky_lock > 0)).astype(np.uint8)
        _, sc_cc = cv2.connectedComponents(sky_cloud, connectivity=8)
        top_ids = set(np.unique(sc_cc[0, :]).tolist()) - {0}
        if top_ids:
            sky_lock |= np.isin(sc_cc, list(top_ids)).astype(np.uint8)
        sky_lock |= (sm == ID_SKY).astype(np.uint8)
    if sky_lock.any():
        # Fill enclosed collector seals & imperial poem inscriptions completely surrounded by sky!
        from scipy import ndimage as _ndi
        sky_filled = _ndi.binary_fill_holes(sky_lock > 0).astype(np.uint8)
        # Only adopt filled interior islands (< 1.5% canvas) so real mountain peaks aren't touched
        diff_holes = (sky_filled == 1) & (sky_lock == 0)
        if diff_holes.any():
            n_hc, hc_map, hc_stats, _ = cv2.connectedComponentsWithStats(diff_holes.astype(np.uint8), connectivity=8)
            max_seal_px = int(h * w * 0.015)
            for hid in range(1, n_hc):
                if int(hc_stats[hid, cv2.CC_STAT_AREA]) <= max_seal_px:
                    sky_lock[hc_map == hid] = 1
        label_map[sky_lock > 0] = 0
    frame_mask = _detect_canvas_frame_mask(rgb)
    if frame_mask.any():
        label_map[frame_mask > 0] = 0

    # 4. Aggressive anti-confetti cleanup (merge floating specks < 0.50% into surrounding layer!)
    min_pixels = max(280, int(h * w * 0.0050))
    label_map = _remove_tiny_islands(label_map, num_layers, min_pixels)

    # 5. Fill enclosed interior holes (< 6.5% of canvas, e.g. dark rocky gorges inside tall scrolls
    #    like Zaochun Tu) so solid mountain masses NEVER have giant holes punched straight to Layer 0!
    label_map = _fill_enclosed_layer_holes(label_map, num_layers, max_hole_ratio=0.065)

    # Re-enforce sky/cloud/frame locks after hole filling
    if sky_lock.any():
        label_map[sky_lock > 0] = 0
    if frame_mask.any():
        label_map[frame_mask > 0] = 0

    return label_map


def segment_adaptive_sharp_layers(
    depth: np.ndarray,
    rgb: np.ndarray,
    config: PipelineConfig,
    thresholds: List[float],
    num_layers: int,
    top_sky_mask: Optional[np.ndarray] = None,
    sem_map: Optional[np.ndarray] = None,
    slic_labels: Optional[np.ndarray] = None,
    precomputed_label_map: Optional[np.ndarray] = None,
    max_angle_deg: float = 24.0,
) -> Tuple[List[DepthLayerSpec], np.ndarray]:
    """
    Sharp v6 Solid Sculptural Layer Segmentation:
      1. Uses globally consistent cohesive `label_map` (zero zone boundary seams!).
      2. Expands `inpaint_mask` with an 8px foreground-ink bleed-guard around `closer`
         so LaMa / SD NEVER samples dark willow/cliff foreground edges (zero ghost smears!).
      3. Wide 56px angle-bounded visibility band sized for clean +/-24 deg rotation.
      4. Razor-sharp 1px ink-snapped `crisp_visible` exterior silhouettes.
    """
    h, w = depth.shape
    if precomputed_label_map is not None:
        label_map = (
            precomputed_label_map.astype(np.int32)
            if precomputed_label_map.shape == (h, w)
            else cv2.resize(precomputed_label_map.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST)
        )
    else:
        label_map = build_cohesive_global_label_map(
            depth=depth,
            rgb=rgb,
            thresholds=thresholds,
            num_layers=num_layers,
            top_sky_mask=top_sky_mask,
            sem_map=sem_map,
            slic_labels=slic_labels,
        )

    scale_ref = max(h, w) / 1024.0
    angle_factor = math.tan(math.radians(max_angle_deg)) / math.tan(math.radians(24.0))
    # Generous angle-bounded narrow band (52..66px) so steep +/-22 deg yaw never hits band edge
    band_r = int(np.clip(round(56.0 * angle_factor * scale_ref), 34, 68))
    band_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1))

    # CRITICAL: 8px foreground-ink bleed-guard dilation around `closer` so LaMa/SD NEVER
    # samples dark foreground willow/rock halo pixels along the silhouette edge!
    bleed_r = max(6, int(round(8.0 * scale_ref)))
    bleed_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bleed_r + 1, 2 * bleed_r + 1))
    rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    sharp_guide = (0.65 * gray + 0.35 * np.clip(np.abs(lab[..., 2] - 128.0) / 56.0, 0.0, 1.0)).astype(np.float32)

    layers: List[DepthLayerSpec] = []
    for i in range(num_layers):
        visible = (label_map == i).astype(np.uint8)
        closer = (label_map > i).astype(np.uint8)

        visible_dilated = cv2.dilate(visible, band_kernel, iterations=1)
        narrow_band = (visible_dilated & closer).astype(np.uint8)
        closer_bleed = cv2.dilate(closer, bleed_kernel, iterations=1)

        if i == 0:
            support = np.ones((h, w), dtype=np.uint8)
            inpaint_mask = closer_bleed
        else:
            support = np.clip(visible | narrow_band, 0, 1).astype(np.uint8)
            # Inpaint narrow_band PLUS the 8px exterior bleed-guard strip directly touching closer!
            inpaint_mask = (closer_bleed & support).astype(np.uint8)

        if i == 0:
            render_alpha = np.ones((h, w), dtype=np.float32)
            crisp_visible = np.ones((h, w), dtype=np.float32)
            silhouette_rim = np.zeros((h, w), dtype=np.float32)
        else:
            vis_f = visible.astype(np.float32)
            vis_matted = guided_filter(sharp_guide, vis_f, radius=2, eps=1.5e-4)
            crisp_visible = np.clip((vis_matted - 0.36) / 0.28, 0.0, 1.0).astype(np.float32)

            # CRITICAL FIX (v7): compute render_alpha on unified `support = visible | narrow_band`
            # instead of max(blur(visible), blur(narrow_band)), which created a 1px alpha=0.5 crack
            # right along the seam between visible pixels and the occluded narrow band!
            sup_matted = guided_filter(sharp_guide, support.astype(np.float32), radius=2, eps=1.5e-4)
            sup_soft = cv2.GaussianBlur(support.astype(np.float32), (0, 0), sigmaX=1.0)
            render_alpha = np.clip(np.where(narrow_band > 0, sup_soft, (sup_matted - 0.34) / 0.30), 0.0, 1.0).astype(np.float32)
            core_sup = cv2.erode(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            render_alpha = np.maximum(render_alpha, core_sup.astype(np.float32))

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
