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
    """Fast O(N) edge-preserving guided filter to snap depth boundaries onto ink strokes."""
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
    return mean_a * guide + mean_b


def detect_blank_space_mask(rgb: np.ndarray) -> np.ndarray:
    """
    Detect unpainted xuan-paper / mist / sky blank spaces (留白) in Chinese paintings.
    Returns a soft probability mask in [0, 1].
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Local texture variance (blank paper & mist are smooth)
    mean_g = _box_filter(gray, 9)
    mean_g2 = _box_filter(gray * gray, 9)
    std_g = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))

    # Bright, low-saturation, smooth regions
    bright_score = np.clip((val - 0.56) / 0.28, 0.0, 1.0)
    low_sat_score = np.clip((0.36 - sat) / 0.24, 0.0, 1.0)
    smooth_score = np.clip((0.055 - std_g) / 0.04, 0.0, 1.0)

    raw_mask = bright_score * low_sat_score * smooth_score

    # Spatial elevation weight: upper/middle blank regions are sky/mist;
    # suppress tiny bright spots near bottom foreground (white roofs/rocks)
    h, w = gray.shape
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    elevation_weight = np.clip(1.15 - 0.55 * y_norm, 0.45, 1.0)

    mask = raw_mask * elevation_weight
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=7.0)
    return np.clip(mask, 0.0, 1.0)


def detect_water_mask(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """
    Detect calm water regions in Chinese landscape paintings for subtle GLSL ripple reflections.
    """
    h, w = depth.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0]  # [0, 180]
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    mean_g = _box_filter(gray, 7)
    mean_g2 = _box_filter(gray * gray, 7)
    std_g = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))

    # Water is typically smooth, mid-to-high brightness, lower-to-mid composition,
    # either warm paper blank water or muted cyan/celadon water.
    smooth = np.clip((0.048 - std_g) / 0.032, 0.0, 1.0)
    bright = np.clip((val - 0.42) / 0.28, 0.0, 1.0)
    # Exclude dark foliage or saturated red/ochre mountain peaks
    water_hue = ((hue >= 75) & (hue <= 125)).astype(np.float32)
    water_color = np.maximum(np.clip((0.32 - sat) / 0.22, 0.0, 1.0), water_hue * np.clip((0.55 - sat) / 0.35, 0.0, 1.0))

    # Vertical prior: water rarely sits at the very top sky band
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    lower_prior = np.clip((y_norm - 0.28) / 0.25, 0.0, 1.0)

    # Flat depth horizontal gradient prior
    dx = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(depth.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    flat_depth = np.clip((0.06 - np.hypot(dx, dy)) / 0.045, 0.0, 1.0)

    water = smooth * bright * water_color * lower_prior * flat_depth
    # Morphological cleanup so only coherent water basins remain
    binary = (water > 0.35).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    water_clean = cv2.GaussianBlur(binary.astype(np.float32), (0, 0), sigmaX=6.0) * np.clip(water * 1.4, 0.0, 1.0)
    return np.clip(water_clean, 0.0, 1.0)


def optimize_guofeng_depth(
    rgb: np.ndarray,
    raw_depth: np.ndarray,
    config: PipelineConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Chinese landscape painting priors to monocular depth:
      1. Percentile robust normalization -> [0, 1] (1=near, 0=far)
      2. Edge-aware guided filter aligned to ink strokes
      3. Blank-space / mist prior correction (留白矫正)
      4. Bilateral micro-noise cleanup preserving sharp mountain ridges
    Returns (optimized_depth_float32, blank_space_mask_float32).
    """
    d = raw_depth.astype(np.float32)
    p_low, p_high = np.percentile(d, [1.0, 99.0])
    d = np.clip((d - float(p_low)) / max(float(p_high - p_low), 1e-6), 0.0, 1.0).astype(np.float32)

    # 1. Bilateral denoise on initial depth
    d = cv2.bilateralFilter(d, d=9, sigmaColor=0.08, sigmaSpace=9)

    # 2. Guided filter using luminance + ink stroke contrast
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    d_guided = guided_filter(gray, d, radius=config.guided_radius, eps=config.guided_eps)
    d = 0.72 * d_guided + 0.28 * d

    # 3. Blank-space (留白/云雾) prior: push mist/sky softly toward background depth
    blank_mask = detect_blank_space_mask(rgb)
    # Estimate target mist depth from smooth upper-quantile background
    h, w = d.shape
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    mist_target = np.clip(0.04 + 0.24 * y_norm, 0.04, 0.28)
    # Only push pixels whose current depth isn't strongly foreground (protect foreground paper scrolls/roofs)
    non_extreme_fg = np.clip((0.82 - d) / 0.35, 0.0, 1.0)
    pull = config.blank_space_strength * blank_mask * non_extreme_fg
    d = d * (1.0 - pull) + np.minimum(d, mist_target) * pull

    # 4. Final guided refinement + contrast expansion for rich 3D parallax
    d = guided_filter(gray, d, radius=max(6, config.guided_radius // 2), eps=config.guided_eps * 0.5)
    p_low2, p_high2 = np.percentile(d, [0.5, 99.5])
    d = np.clip((d - p_low2) / max(p_high2 - p_low2, 1e-6), 0.0, 1.0)
    return d.astype(np.float32), blank_mask.astype(np.float32)


def compute_normal_map(depth: np.ndarray, strength: float = 4.2) -> np.ndarray:
    """Compute tangent-space RGB normal map (uint8) from depth [0, 1]."""
    d_smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), sigmaX=1.2)
    dx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3) * strength
    dy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3) * strength

    nx = -dx
    ny = dy
    nz = np.ones_like(d_smooth, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm
    ny /= norm
    nz /= norm

    normal_rgb = np.stack(
        [
            (nx * 0.5 + 0.5) * 255.0,
            (ny * 0.5 + 0.5) * 255.0,
            (nz * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return np.clip(normal_rgb, 0, 255).astype(np.uint8)


def render_ink_depth(depth: np.ndarray) -> np.ndarray:
    """Render an ink-wash (水墨宣纸) style grayscale depth visualization."""
    # Far (0) -> warm xuan paper (#ece4d3), Near (1) -> deep pine ink (#1d2124)
    paper = np.array([236.0, 228.0, 211.0], dtype=np.float32)
    ink = np.array([28.0, 33.0, 38.0], dtype=np.float32)
    d = np.clip(depth, 0.0, 1.0)[..., None]
    # Gentle S-curve for rich ink tones
    d_curve = np.power(d, 0.92)
    img = paper * (1.0 - d_curve) + ink * d_curve
    return np.clip(img, 0, 255).astype(np.uint8)


def render_colormap_depth(depth: np.ndarray) -> np.ndarray:
    """Render a high-contrast pseudo-color depth visualization (RGB)."""
    u8 = np.clip(depth * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _heuristic_guofeng_depth(rgb: np.ndarray) -> np.ndarray:
    """Offline fallback depth estimator using vertical perspective + ink density + aerial haze."""
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0

    # Vertical perspective (lower = nearer)
    y_grad = np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None]
    y_map = np.repeat(y_grad, w, axis=1)

    # Ink darkness & pigment richness (richer / darker strokes tend to be closer)
    ink = 1.0 - gray
    local_contrast = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 15.0))
    detail = cv2.GaussianBlur(local_contrast, (0, 0), 11.0)
    detail = detail / (detail.max() + 1e-6)

    raw = 0.52 * y_map + 0.28 * ink + 0.12 * sat + 0.08 * detail
    raw = cv2.GaussianBlur(raw, (0, 0), 9.0)
    return raw.astype(np.float32)


class DepthEstimator:
    """Depth Anything V2 monocular depth estimator with automatic CUDA/fallback handling."""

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
        last_err = None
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
                last_err = exc
        logger.warning("Falling back to heuristic Guofeng depth estimator (%s)", last_err)

    def predict(self, rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        """Predict raw depth map matching rgb (H, W) shape, where larger = closer."""
        h, w, _ = rgb.shape
        self._load()
        if self.model is None or self.processor is None:
            return _heuristic_guofeng_depth(rgb), self.active_model_name

        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.config.device) for k, v in inputs.items()}

        with torch.no_grad():
            if self.config.device == "cuda" and self.config.fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self.model(**inputs)
            else:
                outputs = self.model(**inputs)
            predicted = outputs.predicted_depth
            prediction = torch.nn.functional.interpolate(
                predicted.unsqueeze(1),
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            ).squeeze().float().cpu().numpy()

        # Depth Anything V2 outputs relative inverse depth (larger = nearer)
        return prediction.astype(np.float32), self.active_model_name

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
