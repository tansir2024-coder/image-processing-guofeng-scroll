from __future__ import annotations

import gc
import logging
from typing import Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from .config import PipelineConfig

logger = logging.getLogger(__name__)


def _box_filter(img: np.ndarray, radius: int) -> np.ndarray:
    ksize = 2 * radius + 1
    return cv2.boxFilter(img, ddepth=-1, ksize=(ksize, ksize), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 16, eps: float = 1e-3) -> np.ndarray:
    """Fast O(N) edge-preserving guided filter to snap depth/alpha boundaries onto ink strokes."""
    guide = guide.astype(np.float32)
    src = src.astype(np.float32)

    mean_I = _box_filter(guide, radius)
    mean_p = _box_filter(src, radius)
    corr_I = _box_filter(guide * guide, radius)
    corr_Ip = _box_filter(guide * src, radius)

    var_I = np.maximum(corr_I - mean_I * mean_I, 0.0)
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = _box_filter(a, radius)
    mean_b = _box_filter(b, radius)
    return (mean_a * guide + mean_b).astype(np.float32)


def detect_silk_or_paper_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Adaptive silk/xuan-paper blank-space detector (自适应古绢/宣纸留白与云雾识别).
    Works on aged brown-gold Song silk (千里江山图 / 溪山行旅图) AND pale Xuan paper (早春图)
    by learning the canvas color distribution from smooth pixels in the upper sky band.
    """
    h, w, _ = rgb.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Local texture gradient energy (silk/paper/mist is smooth compared to mountain cunfa strokes)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    grad_smooth = _box_filter(grad, max(5, min(h, w) // 140))

    # Sample smooth pixels in top 12% sky band to learn actual silk/paper Lab color
    top_h = max(16, int(h * 0.12))
    top_lab = lab[:top_h]
    top_grad = grad_smooth[:top_h]
    grad_thresh = np.percentile(top_grad, 55)
    # Exclude red seal stamps (high 'a' channel in Lab) and dark calligraphy
    seal_reject = top_lab[..., 1] < 146.0
    sky_candidates = (top_grad <= grad_thresh) & seal_reject
    if np.sum(sky_candidates) > 64:
        ref_lab = np.median(top_lab[sky_candidates], axis=0)
    else:
        ref_lab = np.median(top_lab.reshape(-1, 3), axis=0)

    # Color distance in Lab from learned silk/paper tone (weight chroma slightly higher)
    dL = (lab[..., 0] - ref_lab[0]) * 0.75
    da = (lab[..., 1] - ref_lab[1]) * 1.45
    db = (lab[..., 2] - ref_lab[2]) * 1.15
    color_dist = np.sqrt(dL * dL + da * da + db * db)

    color_sim = np.clip((26.0 - color_dist) / 18.0, 0.0, 1.0)
    smooth_sim = np.clip((0.095 - grad_smooth) / 0.065, 0.0, 1.0)

    # Elevation weight: upper/mid silk & mist valleys are background, while bottom calm areas may be foreground rocks/water
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    elev_w = np.clip(1.15 - 0.65 * y_norm, 0.35, 1.0)

    mask = color_sim * smooth_sim * elev_w
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigmaX=5.0)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def detect_water_mask(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Detect calm water basins (江面/烟波) in Chinese paintings for subtle GLSL ripple reflections.
    """
    h, w = depth.shape
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Smoothness
    mean_g = _box_filter(gray, 7)
    mean_g2 = _box_filter(gray * gray, 7)
    std_g = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))
    smooth = np.clip((0.052 - std_g) / 0.036, 0.0, 1.0)

    # Water lies in middle-to-lower region (not upper sky)
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    water_band = np.clip((y_norm - 0.36) / 0.18, 0.0, 1.0)

    # Compare against learned silk/paper OR slightly cooler greenish-grey river tone
    silk_mask = detect_silk_or_paper_mask(rgb)
    # In blue-green scrolls like 千里江山图, water is muted green-grey (low a, low-mid b)
    cool_muted = np.clip((132.0 - lab[..., 1]) / 16.0, 0.0, 1.0) * np.clip((145.0 - lab[..., 2]) / 24.0, 0.0, 1.0)
    tone = np.maximum(silk_mask * 0.9, cool_muted * 0.85)

    # Flat local depth gradient
    dx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    flat_d = np.clip((0.055 - np.hypot(dx, dy)) / 0.04, 0.0, 1.0)

    water = smooth * water_band * tone * flat_d
    binary = (water > 0.30).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    out = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), sigmaX=5.0) * np.clip(water * 1.5, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def optimize_guofeng_depth(
    rgb: np.ndarray,
    raw_depth: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Chinese landscape painting depth optimization tailored to scatter perspective (散点透视 & 三远法):
      1. Robust percentile normalization -> [0, 1] (1=near, 0=far)
      2. Silk/paper sky & mist void anchoring (古绢/留白稳锚远景)
      3. Soft vertical three-distances macro prior (三远法近低远高空间秩序矫正)
      4. Multi-scale luminance + pigment edge-aware guided filter
    """
    h, w = raw_depth.shape
    d = raw_depth.astype(np.float32)
    p_lo, p_hi = np.percentile(d, [1.5, 98.5])
    d = np.clip((d - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)

    # 1. Bilateral denoise on initial depth
    d = cv2.bilateralFilter(d, d=9, sigmaColor=0.09, sigmaSpace=9)

    # 2. Adaptive silk/paper blank-space & mist mask
    blank_mask = detect_silk_or_paper_mask(rgb)

    # 3. Three-distances ("三远法") vertical macro prior:
    # In classical Chinese scrolls, bottom elements (foreground pines, rocks, bridges, caravans)
    # sit closer than upper distant peaks and sky silk, while preserving strong local relief.
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    y_prior = np.power(y_norm, 1.15)  # smooth bottom-near -> top-far gradient

    # Pigment richness / ink darkness cue (far peaks are paler/more hazy; near rocks/pines richer)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    structure_cue = np.clip((1.0 - gray) * 0.65 + sat * 0.35, 0.0, 1.0)
    structure_cue = cv2.GaussianBlur(structure_cue, (0, 0), sigmaX=max(5.0, min(h, w) / 90.0))

    # Stronger macro vertical anchor on monumental tall scrolls (溪山行旅图 / 早春图)
    # where Depth Anything tends to pull the huge upper background peak forward!
    macro_weight = 0.34 if layout == "tall-scroll" else 0.24
    macro_prior = np.clip(0.78 * y_prior + 0.22 * structure_cue, 0.0, 1.0)
    d = (1.0 - macro_weight) * d + macro_weight * macro_prior

    # 4. Anchor silk sky & mist valleys softly into far background
    # Upper sky silk goes straight to smooth far depth (removes ancient vertical silk fold noise!)
    sky_target = np.clip(0.02 + 0.30 * np.power(y_norm, 1.85), 0.02, 0.32)
    pull_strength = np.where(y_norm < 0.32, 0.94, np.where(y_norm < 0.58, 0.72, 0.28)).astype(np.float32)
    pull = np.clip(blank_mask * pull_strength, 0.0, 0.96)
    d = d * (1.0 - pull) + np.minimum(d, sky_target) * pull

    # 5. Edge-preserving guided filter snapped to ink contours + pigment contrast
    # Combine luminance & chroma-contrast guide so blue-green mountain ridges snap crisply
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    guide = (0.65 * gray + 0.35 * np.clip(np.abs(lab[..., 2] - 128.0) / 64.0, 0.0, 1.0)).astype(np.float32)
    r_big = max(8, min(config.guided_radius, min(h, w) // 40))
    d = 0.75 * guided_filter(guide, d, radius=r_big, eps=config.guided_eps) + 0.25 * d
    d = guided_filter(gray, d, radius=max(4, r_big // 2), eps=config.guided_eps * 0.4)

    # Final robust normalization
    p_lo2, p_hi2 = np.percentile(d, [0.5, 99.5])
    d = np.clip((d - float(p_lo2)) / max(float(p_hi2 - p_lo2), 1e-6), 0.0, 1.0).astype(np.float32)
    return d, blank_mask


def compute_normal_map(depth: np.ndarray, strength: float = 4.2) -> np.ndarray:
    """Compute tangent-space RGB normal map (uint8) from depth [0, 1]."""
    d_smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), sigmaX=1.2)
    dx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3) * strength

    nx = -dx
    ny = dy
    nz = np.ones_like(d_smooth, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    normal_rgb = np.stack(
        [(nx / norm * 0.5 + 0.5) * 255.0, (ny / norm * 0.5 + 0.5) * 255.0, (nz / norm * 0.5 + 0.5) * 255.0],
        axis=-1,
    )
    return np.clip(normal_rgb, 0, 255).astype(np.uint8)


def render_ink_depth(depth: np.ndarray) -> np.ndarray:
    """Render an ink-wash (水墨宣纸) style grayscale depth visualization."""
    paper = np.array([236.0, 228.0, 211.0], dtype=np.float32)
    ink = np.array([26.0, 31.0, 36.0], dtype=np.float32)
    d_curve = np.power(np.clip(depth, 0.0, 1.0), 0.92)[..., None]
    return np.clip(paper * (1.0 - d_curve) + ink * d_curve, 0, 255).astype(np.uint8)


def render_colormap_depth(depth: np.ndarray) -> np.ndarray:
    """Render a high-contrast pseudo-color depth visualization (RGB)."""
    u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def _cosine_window_1d(length: int, fade_left: int, fade_right: int) -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if fade_left > 0:
        t = np.linspace(0.0, np.pi, fade_left, dtype=np.float32)
        w[:fade_left] = 0.5 * (1.0 - np.cos(t))
    if fade_right > 0:
        t = np.linspace(0.0, np.pi, fade_right, dtype=np.float32)
        w[-fade_right:] = 0.5 * (1.0 + np.cos(t))
    return np.maximum(w, 1e-3)


def _align_affine(src: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    """Robust least-squares affine fit: a * src + b ~= ref on overlapping region."""
    s = src.reshape(-1).astype(np.float64)
    r = ref.reshape(-1).astype(np.float64)
    s_mean, r_mean = s.mean(), r.mean()
    s_std, r_std = s.std(), r.std()
    if s_std < 1e-6 or r_std < 1e-6:
        return 1.0, float(r_mean - s_mean)
    # Clamp scale ratio so noisy overlap regions never blow up
    a = np.clip(r_std / s_std, 0.55, 1.85)
    b = r_mean - a * s_mean
    return float(a), float(b)


class DepthEstimator:
    """
    Depth Anything V2 monocular depth estimator with sliding-window multi-scale
    tiled fusion for ultra-wide horizontal scrolls and ultra-tall vertical scrolls.
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.model = None
        self.processor = None
        self.active_model_name = "heuristic-fallback"

    def _load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        local_base = self.config.models_dir / "depth-anything-v2-base"
        candidates = []
        if (local_base / "model.safetensors").exists():
            candidates.append(str(local_base))
        candidates.append(self.config.depth_model_id)
        candidates.extend(self.config.depth_fallback_models)

        for model_id in candidates:
            try:
                logger.info("Loading depth model: %s on %s", model_id, self.config.device)
                processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForDepthEstimation.from_pretrained(model_id)
                model.to(self.config.device)
                model.eval()
                self.processor = processor
                self.model = model
                self.active_model_name = (
                    "Depth-Anything-V2-Base" if "depth-anything-v2-base" in model_id.lower() else model_id
                )
                return
            except Exception as exc:
                logger.warning("Failed to load %s: %s", model_id, exc)

    def _predict_single(self, rgb: np.ndarray) -> np.ndarray:
        h, w, _ = rgb.shape
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}
        with torch.no_grad():
            if self.config.device == "cuda" and self.config.fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            pred = outputs.predicted_depth
            out = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy()
        p_lo, p_hi = np.percentile(out, [1.0, 99.0])
        return np.clip((out - float(p_lo)) / max(float(p_hi - p_lo), 1e-6), 0.0, 1.0).astype(np.float32)

    def predict(self, rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        """
        Predict high-detail depth map. For ultra-wide (aspect > 1.85) or ultra-tall
        (aspect < 0.62) scrolls, uses overlapping sliding windows aligned via affine
        matching so every section of a long scroll gets crisp local depth detail.
        """
        h, w, _ = rgb.shape
        self._load()
        if self.model is None or self.processor is None:
            # Simple fallback if totally offline
            y_grad = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None]
            return np.repeat(y_grad, w, axis=1), self.active_model_name

        aspect = w / float(h)
        if 0.62 <= aspect <= 1.85:
            return self._predict_single(rgb), self.active_model_name

        # Sliding-window tiled depth fusion along the long axis
        if aspect > 1.85:
            # Horizontal long scroll (e.g. 千里江山图)
            win_w = min(w, int(round(h * 1.35)))
            stride = max(64, int(round(win_w * 0.55)))
            starts = list(range(0, max(1, w - win_w), stride))
            if not starts or starts[-1] + win_w < w:
                starts.append(w - win_w)

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            prev_aligned = None
            prev_x1 = 0

            for idx, x0 in enumerate(starts):
                x1 = x0 + win_w
                tile_d = self._predict_single(rgb[:, x0:x1])
                if prev_aligned is not None and x0 < prev_x1:
                    ov_w = prev_x1 - x0
                    ref_slice = acc[:, x0:prev_x1] / np.maximum(w_acc[:, x0:prev_x1], 1e-5)
                    a, b = _align_affine(tile_d[:, :ov_w], ref_slice)
                    tile_d = tile_d * a + b

                fade_l = int(win_w * 0.25) if idx > 0 else 0
                fade_r = int(win_w * 0.25) if idx < len(starts) - 1 else 0
                win_1d = _cosine_window_1d(win_w, fade_l, fade_r)[None, :]
                acc[:, x0:x1] += tile_d * win_1d
                w_acc[:, x0:x1] += win_1d
                prev_aligned = tile_d
                prev_x1 = x1

            fused = acc / np.maximum(w_acc, 1e-5)
            return fused.astype(np.float32), f"{self.active_model_name} ({len(starts)}-tile)"

        else:
            # Vertical tall scroll (e.g. 溪山行旅图 / 早春图)
            win_h = min(h, int(round(w * 1.25)))
            stride = max(64, int(round(win_h * 0.55)))
            starts = list(range(0, max(1, h - win_h), stride))
            if not starts or starts[-1] + win_h < h:
                starts.append(h - win_h)

            # Global coarse pass provides macro vertical structure for tall scrolls
            global_d = self._predict_single(rgb)

            acc = np.zeros((h, w), dtype=np.float32)
            w_acc = np.zeros((h, w), dtype=np.float32)
            for idx, y0 in enumerate(starts):
                y1 = y0 + win_h
                tile_d = self._predict_single(rgb[y0:y1, :])
                # Align each local window to global coarse depth to avoid vertical drift
                a, b = _align_affine(tile_d, global_d[y0:y1, :])
                tile_d = tile_d * a + b

                fade_t = int(win_h * 0.25) if idx > 0 else 0
                fade_b = int(win_h * 0.25) if idx < len(starts) - 1 else 0
                win_1d = _cosine_window_1d(win_h, fade_t, fade_b)[:, None]
                acc[y0:y1, :] += tile_d * win_1d
                w_acc[y0:y1, :] += win_1d

            fused = 0.65 * (acc / np.maximum(w_acc, 1e-5)) + 0.35 * global_d
            return fused.astype(np.float32), f"{self.active_model_name} ({len(starts)}-tile)"

    def release(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
