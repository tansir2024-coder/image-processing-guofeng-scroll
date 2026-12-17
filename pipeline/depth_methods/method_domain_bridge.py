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
    align_affine,
    cosine_window_1d,
    normalize_robust,
    optimize_guofeng_depth,
)
from .method_vit import _infer_single as _vit_infer_single, _load_vit_model

logger = logging.getLogger(__name__)


def _extract_guofeng_lineart(rgb: np.ndarray) -> Image.Image:
    """
    Extract crisp multi-scale ink & pigment structural edges from a Chinese painting
    for ControlNet-Lineart conditioning (locks every mountain crest, house, bridge & tree!).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Multi-scale Difference-of-Gaussians + Sobel captures both fine ink strokes & broad ridges
    blur1 = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    blur2 = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.8)
    dog = np.clip((blur2 - blur1) * 4.5, 0, 255)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel = np.hypot(gx, gy)
    sobel = np.clip(sobel / (np.percentile(sobel, 98.5) + 1e-5) * 255.0, 0, 255)

    # ControlNet-Lineart expects white lines on black background (0..255)
    lines = np.clip(0.55 * sobel + 0.45 * dog, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(lines[..., None], 3, axis=-1))


def _load_domain_bridge_pipe(config: PipelineConfig):
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler

    sd_dir = config.models_dir / "sd15"
    cn_dir = config.models_dir / "controlnet-lineart"
    if not (sd_dir / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists():
        logger.warning("[Method 5 · DomainBridge] SD 1.5 weights not found in %s", sd_dir)
        return None
    if not (cn_dir / "diffusion_pytorch_model.fp16.safetensors").exists():
        logger.warning("[Method 5 · DomainBridge] ControlNet-Lineart weights not found in %s", cn_dir)
        return None

    dtype = torch.float16 if config.device == "cuda" else torch.float32
    logger.info("[Method 5 · DomainBridge] Loading SD 1.5 + ControlNet-Lineart on %s", config.device)
    controlnet = ControlNetModel.from_pretrained(str(cn_dir), torch_dtype=dtype, variant="fp16")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        str(sd_dir),
        controlnet=controlnet,
        torch_dtype=dtype,
        variant="fp16",
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(config.device)
    if config.device == "cuda":
        pipe.enable_attention_slicing()
    return pipe


def _translate_window_to_photo(rgb_win: np.ndarray, pipe, seed: int = 42) -> np.ndarray:
    """
    Structure-preserving Painting-to-Photo translation (arXiv:2403.03408 inspired):
    Translates aged silk sky -> real sky, calm blank river -> reflective water,
    and ink houses/trees/mountains -> photorealistic 3D counterparts while locking exact geometry.
    """
    h, w, _ = rgb_win.shape
    # Work at 768px long side (fast ~1.8s on RTX 4060, crisp detail)
    scale = min(1.0, 768.0 / float(max(h, w)))
    tw = max(256, (int(round(w * scale)) // 8) * 8)
    th = max(256, (int(round(h * scale)) // 8) * 8)

    resized = cv2.resize(rgb_win, (tw, th), interpolation=cv2.INTER_AREA)
    init_pil = Image.fromarray(resized)
    ctrl_pil = _extract_guofeng_lineart(resized)

    prompt = (
        "ultra realistic national geographic landscape photograph of misty green mountains, "
        "clear reflective river water, bright natural sky with soft clouds, traditional wooden pavilion, "
        "wooden bridge, lush pine trees, crisp natural daylight, realistic atmospheric depth, 8k DSLR"
    )
    neg_prompt = (
        "painting, watercolor, ink wash, drawing, illustration, flat, paper texture, scroll, text, stamp, blurry, deformed"
    )
    gen = torch.Generator(device=pipe.device).manual_seed(seed)

    with torch.no_grad():
        out_pil = pipe(
            prompt=prompt,
            negative_prompt=neg_prompt,
            image=init_pil,
            control_image=ctrl_pil,
            strength=0.78,
            controlnet_conditioning_scale=0.92,
            guidance_scale=7.5,
            num_inference_steps=18,
            generator=gen,
        ).images[0]

    photo_np = np.array(out_pil.convert("RGB"))
    return cv2.resize(photo_np, (w, h), interpolation=cv2.INTER_LINEAR)


def estimate_depth_domain_bridge(
    rgb: np.ndarray,
    config: PipelineConfig,
    layout: str = "standard",
) -> Tuple[DepthResult, np.ndarray]:
    """
    Method 5 (Route B — arXiv:2403.03408 Structure-Preserving Painting-to-Photo Domain Bridge):
      1. Translates the Chinese landscape painting into a structurally-locked realistic photograph
         via SD 1.5 + ControlNet-Lineart (bridging the artistic domain gap!).
      2. Runs Depth-Anything-V2-Large on the photorealistic bridged image (where sky, reflective water,
         3D pine trees, bridges, and mountain peaks match natural photography priors!).
      3. Maps the resulting depth back onto the original painting via ink-guided refinement.
    Returns (DepthResult, bridged_photo_rgb).
    """
    t0 = time.perf_counter()
    h, w, _ = rgb.shape
    pipe = _load_domain_bridge_pipe(config)

    if pipe is None:
        raw = np.repeat(np.linspace(0.05, 0.95, h, dtype=np.float32)[:, None], w, axis=1)
        depth_opt, _, top_sky = optimize_guofeng_depth(rgb, raw, config, layout=layout)
        res = DepthResult(
            method_id="m5_bridge",
            label="方法5 · 古画写实域桥接 (arXiv:2403.03408)",
            depth=depth_opt,
            raw_depth=raw,
            top_sky_mask=top_sky,
            model_name="domain-bridge-unavailable",
            elapsed_s=round(time.perf_counter() - t0, 3),
        )
        return res, rgb.copy()

    # Step 1: Translate overlapping windows into photorealistic scenes, then release SD VRAM
    aspect = w / float(h)
    photo_acc = np.zeros((h, w, 3), dtype=np.float32)
    w_acc = np.zeros((h, w, 1), dtype=np.float32)
    windows: list[Tuple[int, int, int, int]] = []

    if 0.62 <= aspect <= 1.75:
        windows.append((0, 0, w, h))
        photo_rgb = _translate_window_to_photo(rgb, pipe)
    elif aspect > 1.75:
        win_w = min(w, int(round(h * 1.35)))
        stride = max(64, int(round(win_w * 0.65)))
        starts = list(range(0, max(1, w - win_w), stride))
        if not starts or starts[-1] + win_w < w:
            starts.append(w - win_w)
        for idx, x0 in enumerate(starts):
            x1 = x0 + win_w
            windows.append((x0, 0, x1, h))
            p_win = _translate_window_to_photo(rgb[:, x0:x1], pipe, seed=42 + idx)
            fl = int(win_w * 0.22) if idx > 0 else 0
            fr = int(win_w * 0.22) if idx < len(starts) - 1 else 0
            w1d = cosine_window_1d(win_w, fl, fr)[None, :, None]
            photo_acc[:, x0:x1] += p_win.astype(np.float32) * w1d
            w_acc[:, x0:x1] += w1d
        photo_rgb = np.clip(photo_acc / np.maximum(w_acc, 1e-5), 0, 255).astype(np.uint8)
    else:
        win_h = min(h, int(round(w * 1.25)))
        stride = max(64, int(round(win_h * 0.65)))
        starts = list(range(0, max(1, h - win_h), stride))
        if not starts or starts[-1] + win_h < h:
            starts.append(h - win_h)
        for idx, y0 in enumerate(starts):
            y1 = y0 + win_h
            windows.append((0, y0, w, y1))
            p_win = _translate_window_to_photo(rgb[y0:y1, :], pipe, seed=42 + idx)
            ft = int(win_h * 0.22) if idx > 0 else 0
            fb = int(win_h * 0.22) if idx < len(starts) - 1 else 0
            w1d = cosine_window_1d(win_h, ft, fb)[:, None, None]
            photo_acc[y0:y1, :] += p_win.astype(np.float32) * w1d
            w_acc[y0:y1, :] += w1d
        photo_rgb = np.clip(photo_acc / np.maximum(w_acc, 1e-5), 0, 255).astype(np.uint8)

    # Free SD 1.5 + ControlNet VRAM cleanly before running Depth-Anything-V2-Large!
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Step 2: Estimate depth on the photorealistic bridged image with Depth-Anything-V2-Large
    proc, model, vit_name = _load_vit_model(config)
    try:
        if len(windows) == 1:
            raw = _vit_infer_single(photo_rgb, proc, model, config)
        elif aspect > 1.75:
            acc = np.zeros((h, w), dtype=np.float32)
            dw_acc = np.zeros((h, w), dtype=np.float32)
            prev_x1 = 0
            for idx, (x0, _, x1, _) in enumerate(windows):
                tile_d = _vit_infer_single(photo_rgb[:, x0:x1], proc, model, config)
                if idx > 0 and x0 < prev_x1:
                    ov_w = prev_x1 - x0
                    ref_s = acc[:, x0:prev_x1] / np.maximum(dw_acc[:, x0:prev_x1], 1e-5)
                    a, b = align_affine(tile_d[:, :ov_w], ref_s)
                    tile_d = tile_d * a + b
                fl = int((x1 - x0) * 0.22) if idx > 0 else 0
                fr = int((x1 - x0) * 0.22) if idx < len(windows) - 1 else 0
                w1d = cosine_window_1d(x1 - x0, fl, fr)[None, :]
                acc[:, x0:x1] += tile_d * w1d
                dw_acc[:, x0:x1] += w1d
                prev_x1 = x1
            raw = (acc / np.maximum(dw_acc, 1e-5)).astype(np.float32)
        else:
            global_d = _vit_infer_single(photo_rgb, proc, model, config)
            acc = np.zeros((h, w), dtype=np.float32)
            dw_acc = np.zeros((h, w), dtype=np.float32)
            for idx, (_, y0, _, y1) in enumerate(windows):
                tile_d = _vit_infer_single(photo_rgb[y0:y1, :], proc, model, config)
                a, b = align_affine(tile_d, global_d[y0:y1, :])
                tile_d = tile_d * a + b
                ft = int((y1 - y0) * 0.22) if idx > 0 else 0
                fb = int((y1 - y0) * 0.22) if idx < len(windows) - 1 else 0
                w1d = cosine_window_1d(y1 - y0, ft, fb)[:, None]
                acc[y0:y1, :] += tile_d * w1d
                dw_acc[y0:y1, :] += w1d
            raw = (0.65 * (acc / np.maximum(dw_acc, 1e-5)) + 0.35 * global_d).astype(np.float32)
    finally:
        if model is not None:
            del model
        if proc is not None:
            del proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Map back onto original painting contours with fine ink-guided refinement
    depth_opt, _, top_sky = optimize_guofeng_depth(
        rgb, raw, config, layout=layout, macro_weight_override=0.14 if layout == "tall-scroll" else 0.10
    )
    res = DepthResult(
        method_id="m5_bridge",
        label="方法5 · 古画写实域桥接 (ControlNet+SD1.5)",
        depth=depth_opt,
        raw_depth=normalize_robust(raw),
        top_sky_mask=top_sky,
        model_name=f"ControlNet-Lineart+SD1.5 -> {vit_name} ({len(windows)}-tile)",
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
    return res, photo_rgb
