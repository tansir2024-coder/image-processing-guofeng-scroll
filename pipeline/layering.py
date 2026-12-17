from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from scipy import ndimage

from .config import PipelineConfig


@dataclass
class DepthLayerSpec:
    """Single depth layer (ordered 0=farthest background ... N-1=nearest foreground)."""

    index: int
    depth_min: float
    depth_max: float
    depth_mean: float
    # Binary visible pixels owned by this layer (uint8 0/1)
    visible_mask: np.ndarray
    # Soft alpha mask for rendering (float32 0..1), includes expanded support under closer occluders
    render_alpha: np.ndarray
    # Pixels occluded by closer layers (uint8 0/1) that require color+depth inpainting
    inpaint_mask: np.ndarray
    # Exact newly synthesized region (float32 0..1) for exploded-view "growth reveal" & highlight
    synthesized_mask: np.ndarray
    # Continuous 3D depth map for this layer (float32 0..1), before inpainting
    layer_depth: np.ndarray


def _find_depth_thresholds(depth: np.ndarray, num_layers: int) -> List[float]:
    """
    Find natural depth split thresholds aligned with depth histogram valleys and
    depth-discontinuity gradients so mountain layers split cleanly at silhouettes.
    """
    if num_layers <= 1:
        return [0.0, 1.0]

    # Compute 1D K-means on depth values weighted slightly by gradient boundaries
    flat = depth.reshape(-1).astype(np.float32)
    sample_step = max(1, flat.size // 60000)
    samples = flat[::sample_step].reshape(-1, 1)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    _, _, centers = cv2.kmeans(
        samples,
        num_layers,
        None,
        criteria,
        attempts=5,
        flags=cv2.KMEANS_PP_CENTERS,
    )
    centers = np.sort(centers.reshape(-1))

    # Blend K-means midpoints with quantile bounds so no layer is starving
    quantiles = np.linspace(0.0, 1.0, num_layers + 1)[1:-1]
    q_thresh = np.quantile(samples, quantiles)
    k_thresh = 0.5 * (centers[:-1] + centers[1:])
    raw_thresh = 0.65 * k_thresh + 0.35 * q_thresh

    # Refine each threshold locally toward the strongest depth-gradient valley
    grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)
    hist, bin_edges = np.histogram(depth, bins=128, range=(0.0, 1.0))
    grad_hist, _ = np.histogram(depth, bins=128, range=(0.0, 1.0), weights=grad_mag)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    # Score = high gradient edges & low histogram valley
    score = (grad_hist / (grad_hist.max() + 1e-6)) - 0.35 * (hist / (hist.max() + 1e-6))

    refined = [0.0]
    for t in raw_thresh:
        window = np.abs(bin_centers - t) <= 0.045
        if np.any(window):
            best_idx = np.argmax(np.where(window, score, -1e9))
            refined.append(float(bin_centers[best_idx]))
        else:
            refined.append(float(t))
    refined.append(1.0001)

    # Guarantee strictly increasing thresholds
    for i in range(1, len(refined) - 1):
        refined[i] = max(refined[i], refined[i - 1] + 0.05)
        refined[i] = min(refined[i], refined[-1] - 0.05 * (len(refined) - 1 - i))
    return refined


def _remove_tiny_islands(label_map: np.ndarray, num_layers: int, min_pixels: int) -> np.ndarray:
    """Clean tiny isolated speckles by reassigning them to nearest neighboring layer."""
    cleaned = label_map.copy()
    for layer_idx in range(num_layers):
        mask = (cleaned == layer_idx).astype(np.uint8)
        num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        small = np.zeros_like(mask, dtype=bool)
        for cid in range(1, num_labels):
            if stats[cid, cv2.CC_STAT_AREA] < min_pixels:
                small |= (comp_map == cid)
        if np.any(small):
            # Reassign to adjacent layer via dilation voting
            fallback = np.clip(layer_idx - 1, 0, num_layers - 1) if layer_idx > 0 else 1
            cleaned[small] = fallback
    return cleaned


def _extrapolate_layer_depth(
    layer_depth: np.ndarray,
    known_mask: np.ndarray,
    fill_mask: np.ndarray,
    fallback_val: float,
) -> np.ndarray:
    """
    Continue a layer's own 3D curved topography seamlessly behind occluding foreground layers.
    Uses nearest-known distance transform + smooth diffusion so background slopes stay curved,
    never flattening into cardboard sheets or inheriting foreground depth spikes.
    """
    out = layer_depth.copy().astype(np.float32)
    known = known_mask.astype(bool)
    fill = fill_mask.astype(bool)
    if not np.any(fill):
        return out
    if not np.any(known):
        out[fill] = fallback_val
        return out

    # Nearest-neighbor seed from this layer's own visible surface
    _, nearest_indices = ndimage.distance_transform_edt(~known, return_indices=True)
    nearest_vals = layer_depth[nearest_indices[0], nearest_indices[1]]
    out[fill] = nearest_vals[fill]

    # Smooth only the extrapolated hidden region while clamping visible pixels
    smooth = out.copy()
    for sigma in (15.0, 7.0, 3.0):
        blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=sigma)
        smooth = np.where(known, layer_depth, blurred)
    return np.clip(smooth, 0.0, 1.0).astype(np.float32)


def segment_depth_layers(
    depth: np.ndarray,
    config: PipelineConfig,
) -> Tuple[List[DepthLayerSpec], List[float], np.ndarray]:
    """
    Split a depth map into N continuous curved layers (0=farthest ... N-1=nearest),
    building dilated occlusion inpaint masks so large-angle parallax never exposes holes.
    """
    h, w = depth.shape
    num_layers = max(2, config.num_layers)
    thresholds = _find_depth_thresholds(depth, num_layers)

    label_map = np.zeros((h, w), dtype=np.int32)
    for i in range(num_layers):
        lo, hi = thresholds[i], thresholds[i + 1]
        label_map[(depth >= lo) & (depth < hi)] = i
    label_map[depth >= thresholds[-2]] = num_layers - 1

    min_pixels = max(64, int(h * w * config.min_component_ratio))
    label_map = _remove_tiny_islands(label_map, num_layers, min_pixels)

    # Scale dilation proportionally to resolution
    scale_ref = max(h, w) / 1024.0
    dilate_r = max(20, int(round(config.dilation_px * scale_ref)))
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilate_r + 1, 2 * dilate_r + 1)
    )
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    feather_sigma = max(1.0, config.feather_px * 0.75)

    layers: List[DepthLayerSpec] = []
    for i in range(num_layers):
        visible = (label_map == i).astype(np.uint8)
        closer = (label_map > i).astype(np.uint8)

        # Background layer (i == 0) spans the full canvas so no void ever appears behind anything
        if i == 0:
            support = np.ones((h, w), dtype=np.uint8)
            # Inpaint everything occluded by closer layers (slightly expanded at boundary to prevent color bleed)
            inpaint_mask = cv2.dilate(closer, small_kernel, iterations=1)
        else:
            # Expand layer support behind closer occluders by `dilate_r` for large-angle rotation
            visible_dilated = cv2.dilate(visible, dilate_kernel, iterations=1)
            occluded_band = (visible_dilated & closer).astype(np.uint8)
            support = np.clip(visible | occluded_band, 0, 1).astype(np.uint8)
            # Slightly expand inpaint mask into the 2-3px seam so foreground halo doesn't bleed into background
            inpaint_mask = cv2.dilate(occluded_band, small_kernel, iterations=1) & support
            # Do not overwrite interior visible pixels of this layer except 2px seam next to closer objects
            seam = cv2.dilate(closer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            inpaint_mask = np.where((visible == 1) & (seam == 0), 0, inpaint_mask).astype(np.uint8)

        # Soft feathered alpha for smooth anti-aliased silhouettes in Three.js
        if i == 0:
            render_alpha = np.ones((h, w), dtype=np.float32)
        else:
            # Keep crisp silhouette at exposed edges, extended support under closer layers
            alpha_f = cv2.GaussianBlur(support.astype(np.float32), (0, 0), sigmaX=feather_sigma)
            # Ensure core visible region is fully opaque
            render_alpha = np.maximum(alpha_f, visible.astype(np.float32))
            render_alpha = np.clip(render_alpha, 0.0, 1.0)

        # Layer depth statistics
        if np.any(visible):
            d_vals = depth[visible == 1]
            d_min, d_max, d_mean = float(d_vals.min()), float(d_vals.max()), float(d_vals.mean())
        else:
            d_min = float(thresholds[i])
            d_max = float(min(1.0, thresholds[i + 1]))
            d_mean = 0.5 * (d_min + d_max)

        # Continuous curved depth for this layer (extrapolated smoothly into occluded regions)
        known_clean = (visible == 1) & (inpaint_mask == 0)
        layer_depth = _extrapolate_layer_depth(
            depth,
            known_mask=known_clean,
            fill_mask=~known_clean,
            fallback_val=d_mean,
        )
        # Clamp extrapolated depth within a natural margin of this layer's own range
        # so hidden background never pokes in front of closer layers
        margin = 0.04
        layer_depth = np.clip(layer_depth, max(0.0, d_min - margin), min(1.0, d_max + margin))

        synthesized_mask = cv2.GaussianBlur(inpaint_mask.astype(np.float32), (0, 0), sigmaX=2.0)

        layers.append(
            DepthLayerSpec(
                index=i,
                depth_min=d_min,
                depth_max=d_max,
                depth_mean=d_mean,
                visible_mask=visible,
                render_alpha=render_alpha,
                inpaint_mask=inpaint_mask,
                synthesized_mask=np.clip(synthesized_mask, 0.0, 1.0),
                layer_depth=layer_depth,
            )
        )

    return layers, thresholds, label_map
